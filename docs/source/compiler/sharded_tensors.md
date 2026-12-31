# Sharded Tensors

Sharding gives a Spyre tensor *one storage that is physically split
across the accelerator's cores*, while the tensor itself keeps its global
logical shape. A sharded tensor is created with
`torch.spyre.to_sharded(x, Shard(dim))`, copied back with
`.to("cpu")` / `.cpu()`, and consumed by compiled kernels that address
each core's own
shard directly. Everything that cannot honor that storage model fails
closed — it raises instead of silently reading part of the tensor.

This page describes the design for contributors: the user-facing contract,
the module boundaries, the runtime data structures, the compiler changes,
and the invariants the tests pin. It covers the whole vertical slice; the
per-file detail lives in the source, linked throughout.

## Scope

The Spyre 1p5 memory architecture gives each core its own addressable
allocation. Sharded tensors are the smallest faithful implementation of that model:

* **Equal split.** The sharded dimension divides into exactly `num_shards`
  (8 or 16) equal, non-empty shards.
* **Identity slot-to-core map.** Shard *i* lives in placement slot *i*, and
  slot *i* backs core *i*. There is no placement freedom yet; the extension
  points for a non-identity map exist but are pinned to identity (see
  [Roadmap extension points](#roadmap-extension-points)).
* **Pointwise ops compiled end-to-end.** Any same-shape pointwise op runs
  as a sharded kernel (`add` is the one the test suite pins), and so does a
  pointwise op whose sharded operands share one placement while one of them
  broadcasts to the op's shape along a non-shard dim (a `[T, 1]` `Shard(0)`
  column operand, or a `[1, 64·n]` `Shard(1)` row operand), or that reads an
  in-graph `unsqueeze`/`squeeze` of an interior non-shard dim or an in-graph
  slice of non-shard dims in whole sticks (`x[:, 64:128]`); a chain of
  them compiles as one graph, and chaining also works across compiled
  calls. Everything else that would touch sharded storage is rejected at
  compile time with a message saying why.
* **Matmuls on sharded tensors.** torch-spyre lowers
  `mm`/`bmm` to one two-loader reduction, so every matmul shape the
  planner admits is a shard-local reduction with the same contract:
  exactly one pinned split, one core per shard, and a result whose
  placement the planner records. Six shapes are admitted today:
  *batch-sharded bmm* (#6174): both operands `Shard(0)` with the same
  shard count, core *c* multiplies shard *c* of each, result `Shard(0)`
  — and one operand may instead be `Replicate()`d and walk the shard dim
  (the 3-D MoE dispatch form: a batched routing matrix `A_b` `[E, T, F]`
  `Replicate()`d against expert-major activations `y_e` `[E, F, d]`
  `Shard(0)`; a replica is one unified copy with no per-core shard
  boundaries, so each core slicing its batch slice of it is ordinary
  unified addressing — a plain operand walking the shard dim stays
  rejected);
  *row-sharded mm* (#6177): `x` `[T, d]` `Shard(0)` with a plain weight
  every core reads whole, result `Shard(0)`; *column-parallel mm*
  (#6176): `W` `[K, N]` `Shard(1)` with `x` `[M, K]` a plain or
  `Replicate()`d graph input — core *c* reads all of `x`, multiplies it
  by its own columns of `W`, and writes its own columns of the result,
  so no data crosses cores and the result is sharded on its last dim
  with `W`'s count (the first-MLP-layer / QKV-projection pattern); and
  *row-parallel mm* (#6175): both operands sharded on the contraction
  dim — `x` `[M, K]` `Shard(1)` with `w` `[K, N]` `Shard(0)` — core *c*
  multiplies its own slices into a partial result, the partials are
  combined across cores (as for split-K of an ordinary matmul), and the
  result is an ordinary unsharded tensor (see the placement rules below
  for the weight-storage caveat) — and the other operand may instead be
  `Replicate()`d (the MoE routing-matrix form: a host-built 0/1 routing
  matrix `A` `[T, F]` `Replicate()`d against `y_e` `[F, d]` `Shard(0)`;
  core *c* multiplies its K slice against its slice of the one unified
  replica copy and the ring combines the partials, so the result is
  ordinary). The
  gate admits the output's last dim for 2-D, 3-D batched, and 4-D
  operands (measured: plain `x` `[B, T, d]` with `W` `[B, d, out]`
  `Shard(2)`, and the 4-D equivalent, both bit-exact); higher ranks are
  untested and unsupported, and fail closed earlier, at the per-read
  check (`_reduced_input_dims`: Inductor flattens a higher-rank matmul's
  batch dims into a 3-D bmm, so the sharded operand is read through a
  merged-batch reshape that is not a plain walk). The output-rank gate
  (`_check_mixed_matmul_output_rank` in `sharded_hbm.py`) names the
  2-D-through-4-D boundary explicitly, as defense in depth behind it.
  A 3-D `x` against a 2-D sharded `W` (an activation read through a
  leading batch dim) or a transposed weight (`F.linear`'s `[out, in]`
  `Shard(0)` read through `.t()`) is rejected at the shard-dim remap
  check (#6998), and a per-core output slice must be whole sticks. The
  sharded result feeds later compiled pointwise ops unchanged.
* **Host copies and fills.** Sharded tensors copy to and from the CPU
  (whole-tensor; copies to the CPU may change the dtype, copies to the
  device may not), and eager `fill_`/`zero_` fill each shard's own
  allocation. Device-to-device copies are rejected because they take a
  single device address. Copies work for **any** `shard_dim`, including
  axes the compiled-op layout rules reject — the stick-split rule
  constrains kernels, not copies: a `(32, 32)` fp16 `Shard(1)` tensor
  copies fine even though compiling an op over it fails closed. Copy
  semantics are whole-tensor, CPU-only and same-dtype (into the device);
  a copy of a `Shard(d>0)` tensor pays one strided host pass to
  gather/scatter the shards (see `copy_sharded` below).

Beyond the op set, the compiled path admits only a narrow shape regime;
everything outside it fails at compile time with a specific message:

* Every sharded operand must share one placement and either have the op's
  exact shape or broadcast to it along non-shard dims only, with the shard
  dim's extent matching the op's — each core's shard then broadcasts
  locally. The one view admitted is an `unsqueeze` or `squeeze` of an
  *interior* non-shard dim built inside the compiled function, such as
  `x.unsqueeze(1)` of a `[T, 128]` `Shard(0)` input: the operand then differs
  from the op's shape only by that size-1 dim, its default device layout
  addresses the same bytes, and the result is sharded on the op dim the
  input's shard dim lands on (`Shard(1)` of `[4, 8·n, 128]` becomes
  `Shard(2)` of `[4, 1, 8·n, 128]`). A leading size-1 dim (`unsqueeze(0)`)
  or one after the stick dim changes the default layout's order, so each
  shard would need a relayout; it is rejected. The other view admitted is a
  *box*: a unit-step slice built inside the compiled function, of non-shard
  dims only, and in whole sticks of the last dim, such as `x[:, 64:128]` of
  a `[T, 256]` `Shard(0)` input or `x[1:3]` of a `[4, 64·n]` `Shard(1)` one.
  Each core reads its part of the box from its own chunk, starting at the
  box's offset into the shard (taken in the shard's own layout:
  `shard_box_offset_bytes` in `sharded_hbm.py`), and the result is a
  sharded tensor of the box's shape. A slice of the shard dim would read
  other cores' chunks, and one that cuts sticks would need each stick
  repacked; both are rejected. Other views, strided slices, reshapes
  and reindexing are rejected, and so are views built in eager mode and
  passed in (most views of sharded storage are rejected at construction;
  box views are allowed there but only for copies to the CPU; see
  [Runtime](#runtime-storage-and-addressing-c)). A broadcast along the
  shard dim itself (an operand of extent 1 there would have to sit on every
  core) is not a `Shard` operand: tag it `Replicate()` —
  `to_sharded(x, Replicate())` gives every core one unified copy that is
  read as a replica (see the placement table below). Operands
  sharded differently (`Shard(0)` with `Shard(1)`) are rejected with both
  placements named: combining them needs data movement between shards.
  The one exception is the row-parallel matmul (#6175): both operands sharded on
  their own contraction dim (a matched contraction pair, keyed structurally),
  same shard count, equal shard extents — `x [M, K]` `Shard(1)` with the weight
  `w [K, N]` `Shard(0)`, passed to `torch.mm`. The contraction symbol is
  pinned to `num_shards`; each core multiplies its own slices into a partial
  result, the backend combines the partials across cores (as for split-K of an
  ordinary matmul), and the result is an ordinary unsharded tensor. The
  same-dim rules above still govern every other op family.
  The weight must be stored `[K, N]` and passed to `torch.mm`. `F.linear`'s
  `[N, K]` convention is not supported on sharded operands: it reads the
  weight through an in-graph transpose, and a transposed layout of sharded
  storage is not chunk-addressable, so it fails closed (tracked in #7017).
  Transpose the weight on the host (for example
  `w_cpu.t().contiguous()`) before `to_sharded`.
* **Unsharded operands are read-only replicas.** A pointwise op on a sharded
  tensor may also read a scalar (a replicated constant) or a plain unified
  graph input of the op's shape or broadcast to it, such as a bias along the
  non-shard dims. Every core reads it with ordinary unified addressing;
  the result takes the sharded operand's placement. An unsharded operand
  computed inside the graph is rejected — the matmul family above is the
  one reduction class that may read one (row-sharded mm's weight,
  column-parallel's input); a non-matmul reduction *node* that reads an
  unsharded operand fails closed at the reduction-family gate
  (`_check_reduction_family` in `sharded_hbm.py`) — and so is
  one mutated in place from a sharded value (`plan_sharded_hbm` has an
  explicit guard: replicas are read-only, and writing sharded data into one
  has no defined semantics yet). The
  one-dtype rule below applies to replicas too, so an fp16 sharded tensor
  times an fp32 scale (including a 0-d one) is rejected: cast the scale to
  fp16 first.
  `to_sharded(x, Replicate())` declares such an operand explicitly: one
  unified copy, tagged `Replicate()` on its storage (see
  [`to_sharded`](#to_sharded)). For pointwise ops a plain `.to("spyre")`
  tensor is accepted the same way; the matmul forms whose other operand
  walks the shard dim are the exception — the routing-matrix `mm` and the
  batch-sharded `bmm` with a `Replicate()`d batched operand require the
  explicit tag, and a plain tensor there is rejected at compile time with
  a message naming the `Replicate()`d form. Placements combine in a
  pointwise op as follows:

  | Operands | Result |
  | --- | --- |
  | `Shard(d)` with `Shard(d)` (same dim and shard count) | `Shard(d)` |
  | `Shard(d)` with `Replicate()`, a plain tensor, or a scalar | `Shard(d)` |
  | `Shard(d)` with a per-core or per-HBM-group `Replicate()` read whole | `Shard(d)`; core *c* reads the whole operand from copy `core_to_replica[c]` |
  | `Replicate()` with `Replicate()`, a plain tensor, or a scalar | an ordinary unified tensor; no sharded kernel is involved |
  | `Shard(d1)` with `Shard(d2)` | rejected, naming both placements: it needs data movement between shards |
  | `Shard(d)` with a localized replica whose core map has another core count | rejected: some core has no copy to read |

  `combine_placements` (`_inductor/sharded_hbm.py`) is the single place this
  table is implemented; a plain tensor or scalar is `None` there. The compiler
  builds a `ReplicatedPlacement` from the real graph input's placement
  receipt (`replication_info`), not from a storage tag. A localized replica
  is addressed like a shard (`nonUnifiedAllocInHBM_`): core *c* starts at the
  first byte of its own copy, resolved at launch
  (`SymbolicArgKind.kReplicaAddress`, checked against the copy count and
  size the kernel was compiled for). So each core must read all of it: the
  operand's index must not walk the shard dim (shard such an operand
  instead), it must be a whole tensor, not a view, and it may only be an
  input. In a kernel with no sharded operand it is an ordinary unified
  tensor, read through copy 0.
* **Reductions of one sharded operand are admitted** (`sum`, `mean`,
  `amax`/`amin`). Reducing only non-shard dims is *shard-local*: each core
  reduces its own shard and the result stays sharded. Reducing the shard
  dim is *cross-shard*: the shard dim is split across cores on the shard
  boundaries and the backend combines the per-core partials, so the result
  is an ordinary unsharded tensor. Other reduced dims may accompany the
  shard dim — including a full reduction — they reduce locally inside each
  core (only the shard dim is split). `mean` divides once by the global
  reduced-element count — the whole tensor's element count for a full
  reduction. Limits: the shard dim itself must not be the stick dim,
  and a shard-local reduction over the stick dim is rejected (it would
  change each shard's device layout); a reduction reading more than the
  one sharded operand is the matmul family only.
* Each shard must be a whole device dim of whole sticks: the shard keeps
  the global device layout's dim structure, the shard boundary falls on
  whole sticks for a last-dim shard (a stick cannot be split between
  chunks — a 32×32 fp16 `Shard(1)` tensor fails for that reason), and
  exactly one (the shard) dim may be divided. Shard-local strides may
  differ from the global ones: the backend addresses each core's tile with
  the shard-local layout. Two guards make this safe: `_check_shard_layout`
  in `sharded_hbm.py` checks the sharding itself (whole device dims, whole
  sticks), and `verify_non_unified_split` in `sharded_hbm.py` checks that
  the committed work split lands on the shard dim, so core *c* works
  exactly on shard *c*.
* Static shapes only (`dynamic=False`), one dtype across operands and
  output, and `BUNDLE_SYMBOLIC_ARGS=1` (each core's start address is a
  bundle `input_arg`).
* Each sharded input must be a base tensor (`check_sharded_input` in
  `sharded_hbm.py`) whose kernel-argument layout is the shard-local
  `SpyreTensorLayout`. The committed device layout depends on who reads
  the buffer (`_non_unified_shard_bytes` in `spyre_kernel.py`): a buffer
  that leaves the graph — a graph output or input, a mutation alias, or
  an extern reader's operand — must carry the default layout itself, up
  to size-1 device dims, because the host and extern readers see the
  default layout's bytes; an internal intermediate whose every reader is
  a kernel in the same graph may instead commit a *permutation* of the
  default (the same device dims, sizes, strides and valid-element
  groups, reordered — what `nonstick_dim_order`'s matmul perf reorder
  produces). A restickified or otherwise relaid tensor — device dims
  that are not the default's, reordered — cannot use chunk addressing
  under either rule.
* In-place writes into sharded storage are rejected, and so are in-place
  writes of sharded data into an unsharded tensor (`b.add_(x_sharded)` with
  `b` a replica): replicas are read-only.

`num_shards` must equal the active core count (`SENCORES`), so the storage
and the kernels that consume it agree on how many cores participate.

## User-facing API

```python
import torch
from torch.distributed.tensor import Shard

y = torch.spyre.to_sharded(x, Shard(0))                # CPU -> sharded spyre
z = y + y                                              # compiled sharded add
x_back = y.cpu()                                       # gather every shard

torch.spyre.is_sharded(y)                              # True
info = torch.spyre.sharding_info(y)
info.placement, info.num_shards, info.receipt          # Shard(0), 8, entries
```

The API reuses the Tensor Parallel *vocabulary* — the `Shard(dim)` placement
type and its single-element list idiom — but deliberately avoids the
`torch.distributed.tensor` entry-point names: `distribute_tensor` returns a
DTensor there and a plain `torch.Tensor` here, and sharing the name would
invite that confusion. `to_sharded` instead follows the `to_sparse` /
`to_mkldnn` family — a plain tensor with a different storage layout — and the
docstrings state the divergence at the point of use: no DTensor, no mesh, no
collectives, no autograd, equal shards only, with every wrong expectation
failing loudly rather than silently.

### `to_sharded`

```python
torch.spyre.to_sharded(tensor, placement, *, num_shards=None)
    -> torch.Tensor
```

Copies a CPU tensor into a sharded Spyre tensor. Arguments:

* **`tensor`** — the source, a CPU `torch.Tensor` or `torch.nn.Parameter`
  (gradient-free): contiguous, base-like, compact-storage, non-scalar, of a
  supported dtype (`bool`, `uint8`, `int32`, `float16`, `bfloat16`,
  `float32`). Its shape and dtype become the global shape and dtype of the
  result.
* **`placement`** — a `torch.distributed.tensor.Shard(dim)` naming the
  dimension to split, or the single-element list `[Shard(dim)]`. Exactly one
  placement is admitted (there is no multi-dimensional mesh); `dim` may be
  negative. `Replicate()` (or `[Replicate()]`) is also accepted; see below.
  The named dimension must divide into `num_shards` equal,
  non-empty shards: its size must be a multiple of `num_shards`. The shard
  count is never reduced to fit; an unshardable dimension is rejected before
  any allocation, and the error lists the dimensions that would divide.
  For example, `Shard(0)` on a `[3, 32, 64]` tensor with 8 shards is rejected
  (3 elements cannot split into 8 shards) and suggests dims 1 and 2.
* **`num_shards`** — keyword-only. Must be 8 or 16 and must equal the active
  core count (`SENCORES`), so storage and the kernels that consume it agree
  on how many cores participate. Omitted, it defaults to the active core
  count; since the default `SENCORES` is 32, a default environment must set
  `SENCORES` to 8 or 16 first.

Returns a plain `torch.Tensor` on the `spyre` device carrying the global
shape; its storage holds `num_shards` placement slots with shard *i*
(the *i*-th equal slice along `placement`'s dimension) in slot *i*, bound
to core *i*.

**`Replicate()`.** `to_sharded(x, Replicate())` returns one unified copy that
every core reads, with a `Replicate()` placement recorded on its storage. The
tensor keeps its ordinary layout and addressing, so no extra device memory is
used and a kernel compiled for a plain unified operand is unchanged. The
placement is part of the compile guards and cache key (address-free), so a
replicated tensor never shares a compiled entry with a plain or sharded one.
It takes no `num_shards` (that raises `ValueError`), needs no divisible
dimension, and is not sharded: `is_sharded` is `False` and `sharding_info`
raises `TypeError`. Use `torch.spyre.is_replicated(tensor)` to query it and
`torch.spyre.replication_info(tensor)` to read its placement receipt. Its
compile signature is `("replicate", locality, copies, core_to_replica)`,
`("replicate", "unified", 1, None)` here, so a replica with another copy
topology can never share a compiled entry with it.

**Localized replicas.** `to_sharded(x, Replicate(), locality=...)` keeps
whole-tensor copies placed by the core-to-domain map (see
[Core-to-domain map](#core-to-domain-map)). Core *c*'s *home domain* is
`home(c)`, the domain its shard lives in:

| `locality` | Copies | Core *c* reads | Copy *k* lives in memory domain |
| --- | --- | --- | --- |
| `"unified"` (default) | 1 | copy 0, through ordinary unified addressing | wherever Flex places it |
| `"hbm_group"` | one per home domain of the active cores | the copy in `home(c)` | the *k*-th home domain |
| `"core"` | one per active core (`SENCORES`, 8 or 16) | copy `c` | `home(c)` |

So with either localized layout core *c* reads a copy in the domain of its own
shard, and that domain lists core *c* in the table. On the 1p5 table
`home(c)` is `c // 2`: `"hbm_group"` keeps 4 copies at `SENCORES=8` (cores 0-7
only touch domains 0-3) and 8 at `SENCORES=16`, and core *c* reads copy
`c // 2`. The copies cost that many (or `SENCORES`) times the tensor's device
bytes: use them for small operands read by every core (biases, scales,
replicated weights). Localized replicas are opt-in; no speedup over unified
has been measured yet. The receipt (`replication_info`) records the locality,
the copy count and the core map, and all three are part of the compile
signature, so the three layouts never share a compiled entry, even on a
one-domain backend. In a sharded kernel each core reads its own copy (see the
placement table above).

Reads of a localized replica see copy 0, an ordinary unified tensor
(`.cpu()` and eager reads are unchanged). Writes must reach every copy:
`copy_` from the CPU and `fill_` of the whole tensor write all of them;
anything else that would write one copy (a copy from the device or into a
view, a fill of a view, `resize_`, in-place writes in a compiled graph, and
a `copy_kv_page_raw` reload into it) fails closed. Collectives
(`dist.broadcast`, `dist.all_reduce` and the rest) also reach copy 0 only,
so they reject a localized replica as input or output, read-only uses
included; native collective support is not provided yet. A `copy_` or
`fill_` that fails partway (an allocation
or transfer error) may already have written some copies: after it, the
replica's contents are undefined, and the whole tensor must be written again
before it is read or launched. `locality` with a `Shard` placement raises
`ValueError`.

`set_` follows the sharded rule. Onto replicated storage it is allowed only at
the storage's exact recorded geometry (offset 0, the recorded shape,
contiguous strides, the recorded dtype), as a metadata-only rebind: the tensor
then reads that storage's copies, with its locality, copy count and core map,
and every write path still checks the storage. A localized replica set onto
any other storage, and any sharded tensor set onto replicated storage, fail
closed, because they would silently change the storage kind.

The tag costs compiles today: the same bias used once as a plain tensor and
once as `Replicate()` compiles twice, to a bit-identical kernel. That
separation has no behavioral benefit now. It is kept deliberately, as
forward-compatibility, so that localized replicas can never hit a cache
entry compiled for the one-copy path. The placement marks the storage, not
the tensor, so it is only applied to a whole, contiguous base tensor.

The whole request is validated before the runtime is touched: the placement
must be exactly `torch.distributed.tensor.Shard` or `Replicate` (or a
single-element list of one), a `Shard` request's shard count must be 8 or 16
and match `SENCORES`, and the
source must be a contiguous, base-like, gradient-free CPU tensor of a
supported dtype with compact storage. Degenerate shapes and out-of-range
placement dims are rejected by the planner before allocation. If validation
passes but allocation or any shard copy fails, no tensor is returned — the
result is dropped and freed; nothing falls back to unified storage.

### Core-to-domain map

Shards and localized replicas are placed by one table, `core_affinity`: memory
domain id → the cores local to it, in the shape of Flex's
`MemoryDomain::core_affinity`. On 1p5 the domains overlap (domain 0 = cores
0-2, 1 = 2-4, 2 = 4-6, 3 = 6-7, 4 = 8-10, 5 = 10-12, 6 = 12-14, 7 = 14-15), so
a core at the edge of a domain is local to two of them. Each active core gets
one home domain: of the domains listing it, the one that is home to the fewest
lower-numbered cores so far (ties to the lowest id), which spreads the cores
evenly. `torch_spyre._C.core_affinity()` returns the table and
`torch_spyre._C.core_domain_map(num_cores, core_affinity=None)` the resulting
map, for any table, with no runtime.

**What torch-spyre owns, and what it does not.** torch-spyre owns the
placement policy: the home domain of each core, the copy counts and which core
reads which copy. The table is Flex's: it is the real 1p5 table of
`Device1p5MemoryTopology::populate`, and Flex is where it belongs. The copy in
[core_domain_map.cpp](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/csrc/core_domain_map.cpp)
is a **temporary bridge**, not a second source of truth to evolve. It exists
because Flex cannot report that table on the emulated and VF devices:

* `EMUL1p5` reports 4 synthetic, disjoint domains and a VF reports one, so
  reading Flex's topology there would give different home domains and copy
  counts than on hardware, and the overlapping-domain behaviour could not be
  exercised without a device.
* Flex's `Bind` places an allocation only into the pre-allocated regions of
  the domain it names, so a domain the device lacks cannot be bound.
* Flex cannot simply report 8 domains in emulation. `EMUL1p5` runs on 1p0
  addressing, which has 5 usable tensor segments, and a region past that
  ceiling is never handed out. Eight backed domains do not fit.

Because the table can have more domains than the device, the map's domain ids
are logical. On a device with fewer Flex domains (*F*) the allocator folds
them onto Flex's, logical domain `d` going to Flex domain `d % F` (the
identity on native 1p5, where *F* = 8). The placement logic therefore runs
the same in emulation and on a VF; only where the bytes physically sit
differs. With *F* = 1 every copy and shard is in the one domain, and the
layouts differ in the receipt and the compile signature only.

**Native 1p5.** On native 1p5 (#5830) Flex already reports the real table, so
`core_affinity()` reads it from Flex's topology and the fold is the identity.
The table in `core_domain_map.cpp` and the fold (`flex_domain`, `fold_domain`)
are only needed for the emulated and VF devices, and they are the only two
places that change; each says so where it is defined. The map builder and
everything above it stay.

Whether `locality="core"` is worth keeping next to `"hbm_group"` is not
settled: it only wins if cores of one domain collide on the same bytes. The
emulator cannot show that, so it is verified in testing, from a timing run on a
real device (`tests/sharding/bench_replica_locality.py compare`, #7361). Both
stay until that run shows whether `"core"` beats `"hbm_group"`.

### `is_replicated`

```python
torch.spyre.is_replicated(tensor) -> bool
```

Returns whether `tensor` carries the `Replicate()` tag from
`to_sharded(x, Replicate())` — `False` for any other value, including
non-Spyre tensors and sharded tensors; never raises.

### `replication_info`

```python
torch.spyre.replication_info(tensor) -> ReplicatedTensorInfo
```

Returns the read-only `Replicate()` record of a replicated Spyre tensor: the
`placement` (`Replicate()`), its `locality`, `num_copies`,
`copy_device_bytes`, and `receipt`. The receipt (`ReplicatedReceipt` in
`torch_spyre/sharding.py`) is the source of truth for the placement: its
locality, copy count, and `core_to_replica` (which copy each core reads;
`None` for one unified copy that every core reads). Each entry carries
`(replica_ordinal, byte_length)` plus an opaque physical mapping for
inspection. Raises `TypeError` for anything that is not a replicated Spyre
tensor and `NotImplementedError` for a view of one.

### `is_sharded`

```python
torch.spyre.is_sharded(tensor) -> bool
```

Returns whether `tensor` is a sharded Spyre tensor — `False` for any other
value, including non-Spyre tensors; never raises.

### `sharding_info`

```python
torch.spyre.sharding_info(tensor) -> ShardedTensorInfo
```

Returns the read-only sharding record of a sharded Spyre tensor: the
`placement` (`Shard(dim)`), `num_shards`, `shard_device_bytes`, and
`receipt`. The receipt's entries carry `(shard_ordinal, core_id,
byte_length)` plus an opaque physical mapping for inspection; the receipt is
*generation-neutral*: it asserts identity, core binding, and equal shard
extents, and never exposes backend-specific placement as part of the
tensor's semantic identity. Raises `TypeError` for anything that is not a
sharded Spyre tensor.

The public functions live in
[_sharded_api.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_sharded_api.py)
and are exported onto the `torch.spyre` namespace during device autoload.

## Module boundaries

The Python side is three modules with a strict dependency direction:

```
_sharded_api.py  ──►  _native_placement.py  ──►  sharding.py
     (public API)         (generation-aware          (neutral semantics)
                           adapter)
```

* [sharding.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/sharding.py)
  is **decision- and generation-independent**. It defines the
  `SpyreShardingSpec` (placement + shard count), the equal-shard planner
  (`plan_equal_shards`, backed by `compute_shard_range` and PyTorch's
  `Shard.local_shard_size_and_offset` helper), the `ShardRange` value type,
  and the neutral receipt contract (`ShardedReceipt`,
  `ShardPlacementEntry`, `validate_sharded_receipt`). Nothing in it knows
  how the backend physically places a shard.
* [_native_placement.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_native_placement.py)
  is the **single generation-aware adapter**. It is the only module that
  knows 1p0-emulation facts: each logical chunk is placed into one of the
  six dispatchable Tensor segments (1–6), logical chunk identity is
  distinct from physical segment identity, and extents must be 128-byte
  aligned. `sharded_receipt_from_native` validates the native per-chunk
  records, proves the per-segment extents disjoint (the native allocator
  does not), and builds the neutral receipt. Moving this adapter into Flex
  is planned; when that happens, this file is deleted and the
  import in `_sharded_api` is retargeted.
* [_sharded_api.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_sharded_api.py)
  is the **public surface**. It validates a transfer request, plans it,
  initializes the runtime, allocates, validates the receipt of the real
  allocation, and copies. The extension (`torch_spyre._C`) is imported
  lazily inside the functions, so importing the module has no side
  effects — pinned by a subprocess test.

The split is load-bearing: `_native_placement` imports the neutral types
from `sharding`, and the API module consumes both, so the API cannot fold
into `sharding` without creating a cycle.

## Runtime: storage and addressing (C++)

The sharded storage lives in the Spyre allocator,
[spyre_allocator.cpp](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/csrc/spyre_allocator.cpp):

* `allocateShardedStorage(shard_dim, num_shards, shard_device_bytes)`
  allocates **one owning plain allocation per shard** and returns a `DataPtr`
  whose context is a `SharedOwnerCtx`.
* `SharedOwnerCtx` carries the per-shard allocations in `shard_addrs`
  (indexed by shard ordinal: shard *i* backs core *i*) and a hand-built,
  **non-owning** `composite_addr` spanning all shards' chunks, so the
  whole-storage view reports a total size without ever freeing anything in
  its destructor. A `sharding` record (`ShardedStorageInfo`: shard dim,
  shard count, per-shard bytes, the global shape the storage was allocated
  for) marks the storage as sharded; a `shard_view`
  back-pointer lets a view's `DataPtr` deleter free its enclosing
  `ShardViewCtx`. Each shard's allocation is bound to a Flex memory domain
  by the core-to-domain map: shard *i* goes to core *i*'s home domain,
  folded onto the device's domains (`num_memory_domains()`); see
  [Core-to-domain map](#core-to-domain-map).

On top of that,
[spyre_mem.cpp](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/csrc/spyre_mem.cpp)
implements:

* `spyre_empty_sharded` — builds the tensor with the global shape, the
  shard-local `SpyreTensorLayout`, and contiguous global strides.
* `copy_sharded` — host↔device copy, one shard at a time through
  `spyre_shard_view`, a single-chunk view of one shard's allocation that
  keeps the parent storage alive. Copies are blocking by contract. A
  whole-tensor copy avoids waiting on each shard in turn:
  host-to-device, every shard's DMA is enqueued before one synchronize;
  for each shard whose host slice needs repacking, the strided gather
  runs on the calling thread into a flex-owned buffer, so shard *i+1*'s
  repack overlaps shard *i*'s in-flight DMA. The exception is the first
  shard of a contiguous `Shard(0)` host tensor: it is dense at storage
  offset 0, so its DMA reads the user's pages directly — safe only
  because of the trailing synchronize. Each shard's repacked source is
  held until its DMA completes, so peak H2D staging is bounded only by
  DMA progress, up to the whole tensor — unlike the two shard-sized D2H
  buffers described below. A non-dense host source — an expanded
  (stride-0) or gapped layout the DCI cannot describe — is materialized
  once as a whole-tensor host copy before the scatter (the extra host
  memory a caller pays for such a source); a transposed
  (permuted-contiguous) source keeps its strides in the DCI.
  Device-to-host, the shards land in two shard-sized staging tensors and
  each is written into the host tensor while the next shard's DMA is in
  flight (a strided host slice cannot be a DMA destination, and a
  contiguous one at a storage offset would be clobbered by the
  conversion's zero-fill of the bytes before its offset). A box
  view (below) is copied to the CPU from only the shards it overlaps, and
  of each only the part inside the box: the part is copied as a view of
  the shard, so the DMA covers only the sticks it spans where the transfer
  can be narrowed, and the whole shard where it cannot. A part that starts
  inside a stick and crosses into the next is copied by staging its shard
  whole, once, and taking the part from it on the CPU. Copies into a box
  view are rejected.
* `fill_sharded` — eager `fill_`/`zero_`, one shard at a time through
  `spyre_shard_view`; it accepts only the whole tensor, so fills of box
  views are rejected.
* `shard_device_address` — the launch-time resolver: given a sharded
  tensor and a shard index, returns the device address of that shard's
  allocation. It cross-checks the tensor's actual shard count and
  per-shard bytes against what the kernel was compiled for, so a stale
  kernel or a differently-sharded tensor fails at launch, not silently. It
  also requires the whole tensor: a box view starts elsewhere in the shards.
* `resize_` / `set_` semantics (#5825): `resize_` to the same shape is a
  no-op. Any other shape reallocates as sharded storage with the same
  placement (shard dim and count) and a recomputed shard-local layout,
  provided the new shape keeps the tensor's rank, has no zero-sized dim,
  still divides into non-empty shards along the shard dim, and the tensor
  is the whole base (not a view). Two deviations
  from PyTorch's `resize_` contract, deliberate: contents are undefined
  (PyTorch preserves existing elements in flat order and keeps the
  storage when shrinking; per-shard allocations cannot honor either),
  and only the resized tensor moves to the new storage — aliases keep
  the old storage and stay valid on it. The tensor never silently
  becomes unified storage. `set_` onto sharded storage is
  allowed only at the storage's exact recorded geometry (offset 0, the
  global shape, contiguous strides — an omitted stride means contiguous —
  the recorded dtype); setting
  non-sharded storage onto a sharded tensor stays rejected. The rules are
  documented next to `ShardedStorageInfo` in
  [spyre_allocator.h](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/csrc/spyre_allocator.h).
* Fail-closed guards: the view constructors and
  in-place `as_strided_` reject any view of sharded storage that keeps no
  mapping from its elements onto the shards (`check_sharded_view` in
  [spyre_views.cpp](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/csrc/spyre_views.cpp)).
  Three kinds of view are allowed: identity views such as `detach`, empty
  views, and box views. *Empty views*, such as `x[64:]`, `x[:, 5:5]` or
  `x[3, 0:0]`, address no element, so the mapping holds trivially; their
  consumers see `numel() == 0` (copies return at once; fills raise "cannot
  fill empty tensor", a current limitation for every Spyre tensor, #6268).
  *Box views* are any view,
  with no more dimensions than the base, whose elements map onto a block of
  the base in the base's order (`sharded_box` in spyre_mem.cpp works this
  out from the recorded `global_shape`). Each view dimension of extent
  greater than 1 is a base dimension with unit step, in the base's order;
  dimensions of extent 1 may be dropped or added. So `x[8:16]`,
  `x[:, 64:128]`, selects such as `x[3]`, `logits[:, -1]` and the scalar
  `x[3, 5]` are box views, and so are other ways to write the row `x[3]`:
  `x[3:4].squeeze(0)`, `x[3:4].t()`, `x[3].unsqueeze(0)` and
  `x[3:4].reshape(64)`. What is accepted depends on where the elements are,
  not on which op made the view. Views that reorder or interleave elements
  (a transpose of more than one row, a strided slice, a flattened slice, a
  broadcast) or that have more dimensions than the base stay rejected. Box
  views can only be copied to the CPU (and printed, at any size: printing
  formats a CPU copy) so far: kernels, fills, copies into them and
  `sharding_info` reject them (#5817);
  [spyre_composite_address.cpp](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/csrc/spyre_composite_address.cpp)
  rejects sharded storage anywhere a single `CompositeAddress` is
  consumed (kernels, fills, device copies).

Addresses are **resolved per launch and never baked into compiled
artifacts** — a compiled kernel names its sharded arguments symbolically
and the runner resolves them against the actual tensor at call time.

The pybind surface (`_spyre_empty_sharded`, `_spyre_is_sharded`,
`_spyre_sharding_info`, `num_memory_domains`, `core_affinity`,
`core_domain_map`) is declared in
[module.cpp](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/csrc/module.cpp)
and mirrored in
[_C.pyi](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_C.pyi).

## Compiler: planning and codegen

The Inductor side is led by
[sharded_hbm.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/sharded_hbm.py),
whose `plan_sharded_hbm` admits a graph for sharded compilation or raises
`Unsupported`. Its checks, in order:

1. Pointwise ops, and the reduction shapes in the Scope bullets above
   (single-sharded-operand reductions and the matmul family, planned by
   `_plan_shard_local_reduction`), are admitted; pointwise ops run over
   sharded operands of the op's shape or broadcast to it along non-shard
   dims (the op-kind check is generic — not limited to `add`); mixed
   dtypes, dynamic shapes, and views of sharded inputs other than a box
   (above) are rejected with specific messages. Each sharded read must be
   the plain contiguous walk of its own shape, or of a box of it
   (`_box_pointwise_index`), with the write's own iteration symbols
   (`_require_sharded_pointwise_read`):
   a flipped, permuted or relaid read can send a core outside its shard,
   so it fails closed even when its symbols look right.
2. Every sharded input must agree with the others on placement (shard dim,
   count) — an operand-vs-operand check; each operand's own storage was
   already validated against its receipt when the tensor was created.
   Operand placements combine through `combine_placements` (the table
   above). Unsharded operands of a pointwise op are admitted when they are a
   scalar constant or a graph input (`_require_replica_source`) of the op's shape
   or broadcast to it (`_require_replica_read`); they keep ordinary unified
   addressing, and only the sharded arguments get per-core shard addresses
   (`verify_mixed_args`).
3. Only pinned ops may read sharded storage, including
   non-`ComputedBuffer` consumers (fallback kernels), which a separate
   loop catches.

Downstream, the sharding plan pins work division — a sharded op's core
split is fixed by its shard plan (the scratchpad allocator's "shard plan"
branch), never renegotiated by the work-division passes — and codegen
emits **one SDSC (kernel invocation) per op, with the non-unified
`nonUnifiedAllocInHBM_` form and one `input_arg` per (sharded kernel
argument, core) pair** — every core executes the same kernel on its own
shard:

* [bundle.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/codegen/bundle.py)
  introduces the `kShardAddress` symbol kind: a sharded kernel argument
  is emitted as N symbolic shard-address args (one per core), deduplicated
  by `(arg_index, core)`. Ordinary kernel args are deduplicated in the
  same pass.
* [compute_ops.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/codegen/compute_ops.py)
  builds the non-unified kernel form for sharded consumption and verifies
  (via `verify_non_unified_split` in `sharded_hbm.py`) that each core's
  slice is exactly one shard of every sharded argument. A box read
  (`TensorArg.non_unified_offset_bytes`, non-zero) starts each core at that
  offset into its chunk: a derived address on top of the core's
  shard-address arg, which `bundle.py` emits as an `arith.addi`.
* [kernel_runner.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/execution/kernel_runner.py)
  resolves each shard-address symbol at launch with
  `shard_device_address`, passing the compiled `num_shards` down as a
  cross-check.
* [_monkey_patch.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_monkey_patch.py)
  folds sharding into the compiled-artifact cache key, so sharded and
  unsharded tensors of the same shape never share a kernel.

A sharded intermediate keeps its placement, so the ops that read it are
pinned to the same split. Kept inside one bundle (in the HBM pool or LX),
it is ordinary unified storage, not chunks: core *c* reads back exactly
the slice it wrote, because every op of the chain has the same split.
Otherwise the wrapper allocates it as sharded storage, like a graph output.

## Invariants the tests pin

The sharding suite lives in `tests/sharding/`; every file there exercises
production code (there are no self-referential reference models). The
load-bearing contracts, and where they are pinned:

* **Validation precedes runtime.** Every rejection in `to_sharded`
  happens before the runtime is initialized
  (`tests/sharding/test_to_sharded_api.py`, via a fixture that fails the
  test if the runtime is touched).
* **Importing the API has no side effects** — no extension load, no
  `torch.distributed`, no device registration (subprocess test in the
  same file).
* **The planner is fail-closed against a misbehaving helper.**
  `compute_shard_range` re-proves the geometry PyTorch's
  `Shard.local_shard_size_and_offset` returns: negative, out-of-range, or
  non-covering geometry is rejected
  (`tests/sharding/test_shard_planning.py` monkeypatches the helper).
* **The adapter proves disjointness.** Per-segment extent overlap is
  rejected in `sharded_receipt_from_native` — the only place it is
  checked (`tests/sharding/test_segment_emulated_receipt.py`).
* **The neutral receipt contract holds for every backend**
  (`tests/sharding/test_sharding_spec.py`).
* **The compiled path is correct and isolated**: one shard per core,
  each core writes only its own shard, a sharded and an unsharded tensor
  of the same shape never share a cache entry, sharded operands mix with
  unsharded read-only replicas, a pointwise chain compiles as one graph, and
  unsupported ops/shardings fail at compile with
  stable messages (`tests/sharding/test_sharded_add.py`).

`test_sharded_add.py` needs a device or the emulation shape (`SENCORES`
in (8, 16) and a Flex device mode that admits sharded allocations —
`FLEX_DEVICE=EMUL1p5` — at process start);
`test_device_suite_in_emulation_shape` re-runs the file in each shape via
a child pytest. The mode opens the card through the VF PCI path, so the
wrapper probes it in a throwaway process first and skips with
the underlying error on a host that cannot back it. Each test file must be
listed in a config under `tests/configs/torch_spyre_tests/sharding/` (see
`tests/scripts/check_test_coverage.sh`).

When adding or changing behavior, follow the repo test rules in
`AGENTS.md`: a deliberate rejection is an assertion (`pytest.raises` with
a message fragment), not an xfail; a bug's xfail cites an open issue and
is removed by the PR that fixes it.

## Roadmap extension points

The current implementation keeps several extension points deliberately
pinned to identity or unused, for the multi-domain memory compiler
milestone 1:

* `ShardPlacementEntry.physical` — the opaque per-entry physical mapping
  (today: domain, region, segment, offset, filled from the live region
  map at allocation time; shards are placed by the core-to-domain map).
  Non-identity *placement policies* would land here.
* `SpyreShardingSpec.bindings()` / `ShardChunkBinding` — binds each
  semantic shard to a placement slot and core. Today the map is identity;
  a non-identity slot-to-core map lands here without changing the public
  API.
* `validate_sharded_receipt` — the neutral invariants every backend must
  uphold for a receipt; the adapter's own checks are stricter today, so
  this is the contract a future backend is held to.
* Moving the generation-aware adapter into Flex — the end-state that
  deletes the adapter file.
