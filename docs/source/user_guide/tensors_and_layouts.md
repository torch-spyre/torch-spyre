# Tensor Layouts

Although tensors appear as multidimensional arrays, computer memory is inherently
one-dimensional. A **tensor layout** defines how multidimensional tensor indices
map to positions in linear memory.

PyTorch tensors use _size_ and _stride_ vectors to describe this mapping. However,
these are not sufficient to express the tiled layouts required by the Spyre
architecture. Torch-Spyre therefore introduces Spyre tensor layouts, which extend
the PyTorch representation with additional device-specific structure.

This document complements the
[Tiled Tensor RFC](https://github.com/torch-spyre/rfcs/blob/main/0047-TiledTensors/0047-TiledTensorsRFC.md)
by describing the specific device memory layouts and related APIs used for tensors
in Torch-Spyre.

## Conceptual Overview

```
PyTorch tensor            Spyre tensor layout            Device memory
(size + stride)    →    (device_size + stride_map)   →    (sticks in DDR)
```

PyTorch tensors describe logical tensor structure using size and stride vectors.
Spyre tensor layouts extend this model with additional device dimensions that
represent the tiling and padding required by the hardware.

## PyTorch Tensor Layouts

A PyTorch tensor is a multidimensional array stored in linear memory.

### Rank and Dimensions

The _rank_ of a tensor is the number of dimensions it has. The _dimensions_ of a
PyTorch tensor are indexed by integers in `range(rank)`.

For example, a tensor with shape `(4, 6)` has rank 2, with dim 0 (rows) and
dim 1 (columns).

### Size and Stride

The _size_ vector specifies the number of elements along each dimension. The
_stride_ vector specifies how many memory positions we advance when stepping one
element along a given dimension.

For a tensor with shape `(4, 6)` stored in row-major order:

```
size   = [4, 6]
stride = [6, 1]
```

This means:
- Moving one column (dim 1) advances the memory offset by **1**
- Moving one row (dim 0) advances the memory offset by **6** (one full row)

### Mapping Tensor Coordinates to Memory

The stride vector maps a tuple of tensor coordinates to a linear memory offset:

```
offset = lambda coordinates : np.dot(coordinates, stride)
```

The following example illustrates how this mapping works for a tensor with
shape (4, 6) and stride (6, 1). Each cell shows the linear memory offset for
that coordinate.

:::{figure} ../_static/images/pytorch-tensor-concept.svg
:alt: PyTorch tensor rank, size, and stride
:width: 680px
:align: center

A 2D PyTorch tensor with shape (4, 6) and stride (6, 1). Each cell shows its linear memory offset. The stride vector maps multidimensional indices to a flat address: `offset(i, j) = i × stride[0] + j × stride[1]`. For element (1, 2): offset = 1×6 + 2×1 = 8 (highlighted). stride[0]=6 means stepping one row advances 6 positions in memory; stride[1]=1 means stepping one column advances 1 position.
:::

:::{figure} ../_static/images/tensor-host-layout.png
:alt: PyTorch tensor host memory layout
:width: 680px
:align: center

Host (CPU) memory layout of a 2D PyTorch tensor: elements are stored in row-major order, with rows of each colour placed consecutively in a flat 1D address space. *Source: [Tiled Tensor RFC](https://github.com/torch-spyre/rfcs/blob/main/0047-TiledTensors/0047-TiledTensorsRFC.md).*
:::

In PyTorch, the combination of the size vector and stride vector fully determines
how tensor elements are arranged in memory.

## Motivation for Spyre Tensor Layouts

While PyTorch layouts are flexible enough to represent many memory arrangements,
they have a key limitation: a PyTorch tensor has only one stride per dimension and
therefore cannot directly represent tiled memory layouts, which are required for
efficient execution on Spyre.

To address this, Torch-Spyre introduces Spyre tensor layouts with higher ranks than
their PyTorch counterparts. Intuitively, PyTorch tensor dimensions are split into
smaller pieces to construct tiles. These tiles are then arranged into a higher-rank
device tensor layout.

While strides make it possible to express padding in PyTorch tensor layouts,
because Spyre tensor layouts have more dimensions, we need more dimensions of
padding. Therefore, we introduce padded sizes in Spyre tensor layouts maintained
separately from Pytorch sizes. Since PyTorch already maintains sizes, we only
include padded sizes in a Spyre tensor layout. While we could work with strides
instead, we find it easier to reason about padded sizes and order of dimensions
separately rather than combining them into strides.

PyTorch often removes dimensions of size 1 because they do not affect the memory
layout. For instance, `(size=[512, 1, 256], stride=[256, 256, 1])` becomes
`(size=[512, 256], stride=[256, 1])`. After careful consideration we concluded
that dimensions of size 1 must not contribute to the Spyre layout of a tensor.
For this reason, we say a PyTorch tensor layout is in _canonical form_ if it has
no dimension of size 1 and canonicalize PyTorch tensor layouts before reasoning
about them. To be clear, this does not preclude selecting a different layout on
Spyre for a tensor of size `[512, 1]` vs. a tensor of size `[512]` but this will
require explicitly specifying the desired Spyre layout as the default is the same
for both.

A number of operations on Spyre produce _sparse_ tensors, i.e., tensors with a
single element per _stick_. A **stick** is a 128-byte aligned, 128-byte contiguous
block of tensor elements in device memory. The per-stick element count for a
data type is computed by `elems_per_stick()` in [`spyre_tensor_impl.cpp`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/csrc/spyre_tensor_impl.cpp) and used throughout the runtime, compiler, and tensor-layout code. At fp16 it works out to 64 elements per stick. The size lines up with the natural granularity of transfers between LPDDR5 device memory and the per-core LX scratchpad, so the hardware can pull in a full stick of contiguous elements in a single transfer.

In order to describe sparse tensor layouts we permit Spyre tensor layouts to
optionally include a single synthetic dimension that does not correspond to any
dimension of the PyTorch layout. This synthetic inner dimension associated with
a size equal to the maximal number of elements per stick for the tensor data
type will ensure that the sparse tensor has a single element of the
corresponding PyTorch tensor per stick.

### Per-operation stick and padding constraints

Most Spyre operations place constraints on how their operand tensors must
be sticked, and on which dimensions need to be padded to a full stick.
Two common cases:

- **Pointwise (`C = A + B`).** Every operand and the result must share
  the same stick dimension: `stick(A) = stick(B) = stick(C)`. Partial
  sticks are padded out to a full stick (for example, 150 fp16 values
  pad to 192).
- **Matrix multiply (`C[m, n] = A[m, k] @ B[k, n]`).** `A` is sticked on
  the `k` dimension, while `B` and `C` are both sticked on the `n`
  dimension. `B`'s `k` dimension must be padded to full sticks as well,
  and the padded entries on the reduction side have to be set to a
  neutral value (zero) before the op runs so they do not perturb the
  sum.

The compiler enforces these constraints during layout propagation and
inserts `restickify` operations or padding nodes (`insert_padding` in
`CustomPostPasses`) wherever an operand's natural layout would not
satisfy them.

## Spyre Tensor Layouts

A Spyre tensor layout extends the PyTorch layout by introducing additional
dimensions that represent tiling and padding required by the hardware.

:::{figure} ../_static/images/tensor-logical-view.png
:alt: Spyre tiled tensor logical view
:width: 680px
:align: center

Logical (2D) view of a Spyre tiled tensor. Each row is a distinct colour; each cell represents a stick-sized chunk of 64 elements. The device layout breaks the flat PyTorch tensor into a 2D grid of tiles. *Source: [Tiled Tensor RFC](https://github.com/torch-spyre/rfcs/blob/main/0047-TiledTensors/0047-TiledTensorsRFC.md).*
:::

A Spyre tensor has a Spyre tensor layout in addition to a PyTorch tensor layout.

A Spyre tensor layout consists of a _device\_size_ vector and a _stride\_map_
vector with the same number of elements called _device\_rank_.

The device_rank is always greater than or equal to the rank of the
(canonicalized) PyTorch tensor layout.

In combination with a PyTorch tensor layout, a Spyre tensor layout makes it
possible to represent tiled tensors, sparse tensors, and padded tensors.

In contrast with a PyTorch tensor layout, a Spyre tensor has no explicit stride
vector. A Spyre tensor layout is always in row-major format, i.e., the strides
in the implicit stride vector are always decreasing obtained by formula:

```
stride[i] = math.prod(size[i+1:device_rank])
```

For now, a Spyre tensor layout has a unique _stick dimension_, which is always
dimension device_rank-1. Elements in an 128-byte-aligned 128-byte _stick_ of
tensor data (in a 128-byte-aligned tensor) share the same coordinates for
dimensions 0 to device_rank-2. The device_size of the stick dimension is always
the maximal number of element per stick for the tensor data type.

The stride_map vector maps each device dimension to a host stride: the number
of PyTorch elements to advance in host memory when stepping one position along
that device dimension. The elements of this vector are integers where a value
of `0` indicates a synthetic, padded, or broadcast dimension with no
corresponding host stride (e.g. the stick dimension when the tensor size is
a multiple of the stick size, or a broadcast/gap expansion dimension).

For example, for a 3d PyTorch tensor of size `[128, 256, 512]` with
stride `[131072, 512, 1]` and a device_size `[256, 8, 128, 64]`:
- device dim 0 maps to PyTorch dim 1 (stride 512)
- device dim 1 maps to the tile-index part of PyTorch dim 2 (stride 64)
- device dim 2 maps to PyTorch dim 0 (stride 131072)
- device dim 3 maps to the within-stick part of PyTorch dim 2 (stride 1)

The corresponding stride_map is `[512, 64, 131072, 1]`.

The stride_map is used together with device_size to derive DMA loop nests
that transfer elements between host and device memory.

The relationship between PyTorch addressing and device addressing comes
out as a single identity. PyTorch computes a host offset as
`offset = dot(coordinates, stride)`, the device computes its own offset
as `device_offset = dot(device_coordinates, device_stride)`, and the two
are related through:

```
offset = dot(device_coordinates, stride_map)
```

In other words, the stride_map is precisely what lets you walk a tensor
in device-coordinate order and still land on the right host element.

### Why the layout uses stride_map

The layout records one host stride per device dimension, with `0`
reserved for synthetic, fully-padded, or broadcast dims that have no
effective host counterpart. A stride is an integer count of how many host elements to
step by, and that count stays meaningful through padding, split
dimensions, fused dimensions, synthetic dims, and views. That is why
the layout carries strides directly rather than a per-dimension index
back into the PyTorch shape.

Padding is the first case a stride handles cleanly. When the compiler
rounds 150 fp16 values up to 192, or pads the k-dim of a matmul operand
to a full stick, a device dimension no longer corresponds to a single
PyTorch dimension. The stride still counts host elements correctly
across the padded region, so no pass needs a sentinel branch.

Fused and split dimensions are the second case. A `flatten` collapses
two PyTorch dims into one and a `reshape` can split one into two. The
stride for each device dimension continues to record the host step, so
work division, scratchpad planning, and codegen read it without special
handling.

Sparse Spyre layouts add a synthetic inner dimension that has no
corresponding PyTorch dim; its stride is `0`. Views without copies are
handled the same way. When the compiler implements `transpose`,
`flatten`, or `permute` as a different read pattern over the same
storage, the device strides describe that read pattern directly, with
no translation at each boundary.

Code that walks the device-coordinate space recovers the host offset
with the identity `offset = dot(device_coordinates, stride_map)`. Tensor
strides remain robust across padding, splits, fuses, synthetic dims, and
views, which is why the layout represents them directly.

:::{figure} ../_static/images/spyre-stride-map.png
:alt: From PyTorch shape to Spyre device shape: logical view, physical view, stride_map identity
:width: 95%
:align: center

A worked end-to-end example. The same data shows up two ways: PyTorch sees a 3D tensor of size `[50, 10, 200]`, Spyre stores it as `device_size [10, 4, 50, 64]`. Each `stride_map` entry counts the host elements you advance when you step `+1` along the matching `device_size` dimension, and the identity `offset = dot(device_coordinates, stride_map)` ties the two coordinate systems together.
:::

:::{figure} ../_static/images/tensor-device-layout.png
:alt: Spyre tensor device memory layout
:width: 680px
:align: center

Device (DDR) memory layout of the same tiled tensor. Sticks are stored in device-rank row-major order: all sticks from the first tile row appear before sticks from the second, enabling efficient DMA transfers of contiguous tile slices. *Source: [Tiled Tensor RFC](https://github.com/torch-spyre/rfcs/blob/main/0047-TiledTensors/0047-TiledTensorsRFC.md).*
:::

Dimensions in device_size may be padded. For example a Spyre tensor layout with
stride_map `[512, 64, 131072, 1]` and device_size `[256, 8, 128, 64]` may also
be used for a PyTorch tensor of size `[100, 200, 500]` in which case device
positions that do not map to valid host coordinates represent padding.

## DMA Encoding

To transfer a tensor between host (CPU) memory and device (DDR) memory,
the runtime needs a precise mapping between the two layouts. This mapping
is encoded as three tuples of `N+k` integers, where `N` is the PyTorch
rank and `k` is the number of tiling dimensions:

| Tuple | Description |
|-------|-------------|
| **loop ranges** | The size of each loop in the DMA nest |
| **host strides** | Stride in host memory for each loop index |
| **device strides** | Stride in device memory for each loop index |

By convention, tuples are ordered in decreasing device-stride order.

As a concrete example, a 2D row-major `float16` tensor of size `(1024, 256)`:
- Each stick holds 64 `float16` values (128 bytes)
- The 256-element rows tile into 4 sticks
- Host strides: `(256, 1)`; device strides: `(64, 1)` within tiles

The DMA specification for this tensor is:
`((4, 1024, 64), (65536, 64, 1), (64, 256, 1))`, corresponding to:

```
for i in range(4):       # 4 tiles per row
  for j in range(1024):  # 1024 rows
    for k in range(64):  # 64 elements per stick
      device[i*65536 + j*64 + k] = host[j*256 + i*64 + k]
```

These DCI (Data Conversion Information) specs are generated automatically by
the compiler from the `SpyreTensorLayout` stored in `SpyreTensorImpl`.

## Access Patterns

Each Spyre core processes a **tile** — a contiguous slice of device
memory. The compiler divides tensor access across cores in SPMD
(Single Program, Multiple Data) fashion: all cores run the same program
but on different tile ranges identified by their core ID.

Key access pattern properties:
- Sticks belonging to the same tile are **stored contiguously** in
  device memory, so a tile can be staged into the scratchpad as one
  bulk read instead of many scattered ones
- Memory access requests are limited in Spyre, so contiguous stick
  layout is required for full bandwidth utilization
- The work division pass (see
  [Work Division Planning](../compiler/work_division_planning.md))
  determines the tile-to-core assignment

## Default Layouts and Controlling Layouts

Spyre tensors are created using two fundamental PyTorch APIs.
- The `to()` method is used to transfer all elements of an existing
   (host) tensor to a newly allocated device tensor; the result of `to`
   is the device tensor object.
- The `new_empty()`, `new_empty_strided()`, etc. methods are used
   to create an uninitialized device tensor; the result of the method
   is the device tensor object.
Both of these APIs can be invoked either with or without providing an
explicit `SpyreTensorLayout`.  When a `SpyreTensorLayout` is provided, it
specifies precisely how the device tensor will be laid out. When the APIs are
invoked without providing a `SpyreTensorLayout` the device tensor
is created using a default layout. Conceptually the default layout
(a) designates the last dimension as the stick dimension, (b) tiles
along the first dimension, and (c) pads the size of the stick dimension
to make it evenly divisible into sticks.

### Default Layout Example
The layout metadata is encoded by the runtime C++ class `SpyreTensorLayout` (see [spyre_tensor_impl.h](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/csrc/spyre_tensor_impl.h)).
An instance of this class is embedded as a field in the `SpyreTensorImpl` class.
It can be accessed in Python via an added Tensor method `device_tensor_layout()`.
The key elements of metadata are:
- `device_size`: analogous to PyTorch's `size` but with padded values and extra dimensions for tiling.
- `stride_map`: a vector of the same length as `device_size` giving the host stride for each device dimension (0 for synthetic, padded, or broadcast dimensions).
- `device_dtype`: the datatype of the Tensor.
- `element_arrangement`: how elements are packed within a stick. Defaults to `STANDARD` and appears in the `repr` only when it is non-standard.
- `valid_elements`: a map from each group of device dimensions to its valid (non-padded) element count, so padded dimensions carry their true logical extent. It is always shown in the `repr`.

As a concrete example, run the following program:

```
import torch
x = torch.rand(5, 100, 150, dtype=torch.float16)
y = x.to("spyre")
stl = y.device_tensor_layout()
print(stl)
```

You should see something like:

```
SpyreTensorLayout(device_size=[100, 3, 5, 64], stride_map =[150, 64, 15000, 1], device_dtype=DataFormats.SEN169_FP16, valid_elements={...})
```

The 3-D tensor has a 4-D `device_size`.
A float16 is two bytes, therefore each stick contains 64 data values.
The stick dimension of `150` has been padded to `192` and broken into two device dimensions of (`3` and `64`).
The `valid_elements` map, elided as `{...}` above, records the valid
(non-padded) element count for each group of device dimensions, which is how
the padded stick dimension keeps its logical extent of `150`.

### Specifiying Alternate Layouts

The minimal constructor for a `SpyreTensorLayout` takes a `size` and `dtype` and
builds a instance that encodes the default layout.  This constructor
is what is used behind the scenes when the user does not specify a layout.

As an example, we can explictly request the default layout in a `to` by doing:

```
import torch
from torch_spyre._C import SpyreTensorLayout
x = torch.rand(5, 100, 150, dtype=torch.float16)
stl = SpyreTensorLayout((5, 100, 150), torch.float16)
y = x.to("spyre",device_layout=stl)
print(y.device_tensor_layout())
```

You should see exactly the same output as before:

```
SpyreTensorLayout(device_size=[100, 3, 5, 64], stride_map =[150, 64, 15000, 1], device_dtype=DataFormats.SEN169_FP16, valid_elements={...})
```

A second constructor of `SpyreTensorLayout` enables finer-grained control.
It takes the explicit `host_strides` and an additional `dim_order`, allowing
the programmer to fine-tune the layout based on their knowledge of how the
Tensor will be used in computation. (The minimal constructor computes the
default contiguous strides for you; this one requires them explicitly.)

For example, changing the constructor in the above program to

```
stl = SpyreTensorLayout((5, 100, 150), (15000, 150, 1), torch.float16, [1,0,2])
```

yields a tensor with the tiling inverted:

```
SpyreTensorLayout(device_size=[5, 3, 100, 64], stride_map =[15000, 64, 150, 1], device_dtype=DataFormats.SEN169_FP16, valid_elements={...})
```

See the [tensor layout example](https://github.com/torch-spyre/torch-spyre/blob/main/docs/source/user_guide/examples/tensor_layout.py) for a runnable
script that builds a `SpyreTensorLayout` with an explicit `dim_order` and
moves a tensor to the device with `.to(device_layout=...)`.

### Pinning the Layout of a Constant

A constant made with `torch.full` has no stick orientation of its own, so the layout optimizer is free to give it whichever layout is cheapest for its consumers. Pass `device_layout=` to pin it instead, for example when you want a constant to match the layout of a transposed operand so the add needs no restickify:

```python
import torch
from torch_spyre._C import SpyreTensorLayout

S = 128
# The layout of x.t() for a [S, S] fp16 tensor: stickified along dim 0.
layout = SpyreTensorLayout([S, S], [S, 1], torch.float16, [1, 0])


@torch.compile
def fn(x):
    c = torch.full((S, S), 0.5, dtype=torch.float16, device=x.device, device_layout=layout)
    return c + x.t()  # no restickify
```

`device_layout=` takes a `SpyreTensorLayout`, built the same way as for `torch.empty(device_layout=)` and `Tensor.to(device_layout=)`. The layout is a constant of the compiled graph, so a different layout compiles a different graph.

- `dtype=` can be any dtype the identity op handles: `torch.float16`, `torch.bfloat16`, `torch.float32`, `torch.int32`, `torch.int64` or `torch.bool`. Under `torch.compile`, `torch.int64` and `torch.bool` are rejected for now, because the constant fill has no device kernel for them. `dtype` defaults to `torch.float16` rather than being inferred from `fill_value`, so pass `dtype=torch.float32` for a float32 constant.
- The layout's device data format must be the one `dtype` uses. A mismatch raises `TypeError` (reported as a `TorchRuntimeError` under `torch.compile`).
- `device=` defaults to `spyre` when `device_layout=` is given, unlike `torch.full`, which defaults to the CPU. On the CPU the layout is ignored and an ordinary CPU tensor is returned, so a CPU reference run of the same function works.
- `fill_value` must be a Python `bool`, `int` or `float`, not a tensor.
- The layout must describe the shape you ask for: a layout built for a different host shape raises `TypeError`. The check compares the non-unit host extents (those other than 1) with the layout's `valid_elements`, ignoring their order and the strides, so a layout for `[1, 64]` passes for size `[64]`.
- A `device_layout=` that is not a `SpyreTensorLayout` raises `TypeError`, as do `out=`, `requires_grad=True`, `pin_memory=True`, `names=` and a non-strided `layout=`, which `device_layout=` does not support.

### Reserving Memory for a Dynamic Dimension

By default `to()` allocates exactly the memory the tensor needs, and the device
layout is derived from the tensor's current shape. If one dimension changes size
at run time (for example the number of tokens in a batch), every new size would
need a new allocation and a new layout, and a compiled graph would see a layout
change and recompile.

The `dynamic=` argument of `to()` avoids this by reserving the device buffer at
the **maximum** size of one dimension, up front. This is the allocation
half of dynamic-shape support: it keeps the buffer and the device layout fixed
across sizes. The compile half is a `for_each_tile` loop over the declared
dimension, which is built once for the whole range and runs for the current size
(see "Compiled graphs over a declared dimension" below, and
[Dynamic Shapes](dynamic_shapes.md) for the rules of writing such a function).

```
import torch
x = torch.rand(560, 1024, dtype=torch.float16)
y = x.to("spyre", dynamic={0: {"min": 70, "max": 630, "granularity": 70}})
print(y.shape)  # torch.Size([560, 1024])
```

The argument maps the dimension (any one but the innermost) to its declaration:

- `max` (required): the largest size the dimension may ever have. The buffer and
  the device layout are sized for it.
- `min` (required): the smallest size the dimension may have.
- `granularity` (optional, default 1): every legal size is a multiple of this.
  `max` must be a multiple of it too.

The call allocates the buffer and device layout for `max` and copies the real
data into the buffer. The tensor still reports its real shape
(`560` above, not `630`), and `torch._dynamo.mark_dynamic` is applied to the
dimension, so `torch.compile` treats it as symbolic from the first trace. The
`min`/`max` range itself is not passed to Dynamo; it is enforced when the tensor
is resized.

#### Resizing

A reserved tensor is resized in place with `resize_`:

```
y.resize_((140, 1024))  # fine: within [70, 630] and a multiple of 70
y.resize_((630, 1024))  # fine: growing back up to max
y.resize_((700, 1024))  # RuntimeError: outside the reservation
y.resize_((141, 1024))  # RuntimeError: not a multiple of granularity
```

A resize within the reservation never reallocates, and the
`SpyreTensorLayout` stays identical for every size in range, whether it was
derived from `max` or given explicitly (next section). This is what keeps the
layout part of a compiled graph's guards from changing as the size changes.
Only the reserved dimension may change; the rank and every other dimension must
stay the same, otherwise `resize_` raises.

#### Declaring with an explicit device layout

`dynamic=` can be combined with `device_layout=`. Only dimension 0 can be
declared this way. The layout then describes the
reserved buffer, so it is the layout of the tensor at `max`, not at its current
size:

```python
from torch_spyre._C import get_device_dtype, SpyreTensorLayout

# 12 rows of 32 page ids today, up to 16 rows over the tensor's life.
ids = torch.arange(12 * 32, dtype=torch.int32).reshape(12, 32, 1)
# The layout of the buffer at max: one int32 id per 128-byte stick (32 int32
# slots per stick, one of them holding data), 16 rows.
layout = SpyreTensorLayout(
    device_size=[16, 1, 32, 32],  # rows at max, 1, ids per row, slots per stick
    stride_map=[32, 0, 1, 0],  # the host stride each device dim walks, 0 = none
    device_dtype=get_device_dtype(torch.int32),
    valid_elements={(0,): 16, (2,): 32, (1, 3): 1},  # data-holding extents
)
spec = {0: {"min": 8, "max": 16, "granularity": 1}}
d = ids.to("spyre", device_layout=layout, dynamic=spec)
d.resize_((9, 32, 1))  # exact, the layout stays the one given
```

`stride_map` names, for each device dimension, the host stride it walks: 32 is
host dimension 0 (the rows), 1 is host dimension 1 (the ids), and 0 marks a
device dimension that carries no host dimension. `valid_elements` maps a group
of device dimensions to how many of its elements hold data, so `(1, 3): 1` says
that of the 32 slots in each stick one is an id.

The reserved host dimension must occupy exactly one device dimension of the
layout, whole: the device dimension whose `stride_map` entry is the host stride
of the reserved dimension. That dimension's extent must be `max`, and it cannot
be the stick-elements dimension. A layout that folds the reserved dimension
into another, splits it across the stick, or sizes it for anything but `max`
is refused before anything is allocated, with a `RuntimeError` from the native
allocation that names the rule. The layout's other dimensions are checked only
as a whole: the layout must hold at least the bytes of the host shape at `max`,
and beyond that sizing them for the tensor is the caller's responsibility, the
same contract as `device_layout=` without `dynamic=`. The derived layout
satisfies these rules by construction, so giving
`SpyreTensorLayout(max_shape, dtype)` explicitly gives the same layout and
contract as the call without `device_layout=`.

#### Fast partial transfers

In the derived layout the reserved dimension sits inside the other outer
device dimensions: `(n, 512, 128)` fp16 with `max=256` is laid out as
`[512, 2, 256, 64]`. A transfer of fewer than `max` rows leaves a gap at each of
the 1024 outer positions, and the runtime sends one DMA per position: about
15 to 17 ms whatever the row count, against about 1.7 ms for a plain `.to()` of
the same rows. Reading fewer than `max` rows back costs the same.

This is a workaround, and a runtime change that sends a gapped prefix as one DMA
would make it unnecessary. Until then, a tensor of rank 3, or of rank 4 and up
whose last dimension is a whole number of sticks (a multiple of 64 at fp16), can
request a layout with the reserved dimension outermost by giving the dim order
`[1, 0, 2, ...]`. The first rows are then one contiguous block of the buffer,
and a partial transfer goes over in one DMA:

```python
from torch_spyre._C import SpyreTensorLayout

masks = torch.rand(9, 512, 128, dtype=torch.float16)
spec = {0: {"min": 8, "max": 256, "granularity": 1}}
# The buffer at max, with host dim 0 placed outermost.
layout = SpyreTensorLayout(
    (256, 512, 128), (512 * 128, 128, 1), torch.float16, [1, 0, 2]
)
d = masks.to("spyre", device_layout=layout, dynamic=spec)  # [256, 2, 512, 64]
```

In a measurement of 9 of 256 rows, this took about 1.8 ms each way, against
about 15 ms with the derived layout.

- A rank-2 tensor cannot be given this layout: no dim order places dimension 0
  outside the stick-count dimension.
- With a rank of 4 or more and a last dimension that is not a whole number of
  sticks, the transfer is still slow, because the remainder stick adds a second
  set of ranges that the runtime does not merge.
- The source tensor must be contiguous, because the layout is built from
  contiguous strides. Call `.contiguous()` on a strided source before `.to()`.
  A `copy_` from a strided source into a tensor that already has this layout
  works.
- Only tensors transferred with this layout benefit. A compiled output over a
  declared dimension gets its layout from the compiler, and reading it back at
  fewer than `max` rows is still slow
  ([#6026](https://github.com/torch-spyre/torch-spyre/issues/6026)).

#### Restrictions

- `dynamic=` applies only to an eager, CPU to `"spyre"` call of `to()`. Make the
  call before compiling, not inside a compiled function. `device_layout=` may be
  given with it, as a layout for the tensor at `max` (see "Declaring with an
  explicit device layout"). `dtype=` is honoured (the conversion happens on the
  host before the transfer); a non-default `memory_format` is rejected.
  `non_blocking=True` returns before the transfer completes (see "Non-blocking
  host-to-device copies" in the runtime docs).
- Only one dimension per tensor can be reserved, and not the innermost (stick)
  one, so a 1-D tensor cannot be declared. Negative dimensions are accepted.
- Reserving a dimension other than 0 makes the layout disagree with the tensor's
  strides below `max`, for every dimension outside it. For `[B, L, H]` with `L`
  declared, the layout's `stride_map` has `max * H` for `B` at every size, while
  `y.stride(0)` is `L * H`.
  `torch_spyre._C.get_layout_in_current_strides(y)` returns the layout in the
  tensor's current strides. Two things are refused for such a tensor: an
  explicit `device_layout=`, and a copy from the host into a view of it (copy
  the whole tensor instead). A copy out of a view goes through the whole tensor.
  `resize_` keeps each row at its `(b, l)` position, not in flat order.
- The declaration must be valid: `min`, `max` and `granularity` are positive
  integers, `min <= max`, and `max` is a multiple of `granularity`.
- `min` must be at least `min_reserved_dim_size` (default 8), and
  `max / granularity` (the number of buckets) must not exceed `max_buckets`
  (default 256, enough for a 32K context at 128 tokens per page with
  granularity 1). Both live in `torch_spyre/_inductor/config.py` and are
  process-wide: a consumer may set them through the `MIN_RESERVED_DIM_SIZE`
  and `MAX_BUCKETS` environment variables, or on that module before its
  first declaration. The floor protects a consumer whose compiled code
  branches on a small row count, so lower it only for tensors that take no
  such branch, page tables for example. The cap is the number of candidate
  iterations of a loop over the declared dimension, one correction slot
  each. The host fills every slot on each launch and, where the runtime
  guide's conditions on program correction hold (among them a correction of
  at most 1 MiB and no other loop around the declared one), the upload is
  cut to the slots the launch runs, so a launch at a small count pays the
  host fill of the cap and the upload of its own count. The compiled
  program carries one slot per bucket, so compile work grows with the
  count. Runs at 128 and 256 buckets compiled and ran (#6432).
- The tensor's current size in the reserved dimension must itself be within
  `[min, max]` and a multiple of `granularity`.
- A declared dimension reaches a compiled graph only as a `for_each_tile` loop
  over it. An op whose own iteration space depends on the declared dimension
  outside any loop is refused at compile time, see the next section.
- Eager ops (`x.clone()`, `x + 1`, `x.copy_(...)`, ...) work on a declared tensor
  but do not use the declaration: each one runs a fixed-size kernel, compiled
  once for every distinct size, and returns a regular tensor of the current
  size. The dimension is dynamic only inside a `torch.compile` function that you
  write yourself (see the next section). Which results keep the declaration is
  listed in [Dynamic Shapes](dynamic_shapes.md#which-operations-keep-the-declaration).

#### Compiled graphs over a declared dimension

A compiled function sees one declared tensor at every size in its range as one
graph and one kernel, provided the declared dimension is consumed by a
`for_each_tile` loop over it. The loop's geometry is built once at the declared
maximum and the number of iterations is bound at every launch from the tensor's
current size, so the same binary is right at every legal size and never reads
the reserved rows above it.

The recipe, for a tensor declared on dimension 0 with granularity `G`:

```
def tiled_gelu(x):
    rows = x.shape[0]
    torch._check(rows >= MIN)      # the declared range, restated in the trace
    torch._check(rows <= MAX)
    torch._check(rows % G == 0)

    def body(_carry, tiles):
        (tile,) = tiles
        return None, torch.nn.functional.gelu(tile)

    _carry, out = for_each_tile(body, (x,), dims=(0,), tile_size=G, out_dim=0)
    return out

compiled = torch.compile(tiled_gelu, fullgraph=True)
y = x.to("spyre", dynamic={0: {"min": MIN, "max": MAX, "granularity": G}})
compiled(y)                       # compiles once
y.resize_((MIN, x.shape[1]))
compiled(y)                       # same graph, same kernel, right values
```

The three `torch._check` lines restate the declared range inside the traced
function. They are what give the compiler a finite range in the trace today and
have to be written by hand.

Code in the compiled function can still split the range without an error: a
branch such as `if rows > 256` makes the sizes above 256 compile a second
program. Two checks report this, both warning by default:

- After each compile, a guard that rejects some declared sizes is reported with
  the sizes and the source line, for example
  `guard s0 <= 256 causes a recompile for dim values [320, 384, 448, 512]`.
  Set `TORCH_SPYRE_NARROWING_CHECK` to `error` or `off` to change this.
- A recompile while a declared input has one of its declared sizes is reported
  with PyTorch's reason. Set `TORCH_SPYRE_RECOMPILE_CHECK` to `error`, `all` or
  `off` to change this.

What is refused, with an error naming `for_each_tile`:

- A plain op over the declared dimension outside a loop, such as
  `torch.nn.functional.gelu(y)` or `y.sum(dim=0)` on the reserved tensor
  itself. Such a kernel can only be built for one size, so instead of running
  and returning wrong values at every other size it does not compile. Tile it
  with `for_each_tile` as above.
- A start position computed from the declared size, such as
  `y.narrow(0, y.shape[0] - 64, 64)` or `y[-1]`, inside a loop body or not. The
  binary is built once, so the start would stay where it was at the compile
  size and read the wrong rows at every other size; instead it does not
  compile. Reach that part of the tensor through a `for_each_tile` over the
  declared dimension and carry what you need out of the loop. For example, a
  body that returns `carry * 0 + tile` as its carry ends holding the last
  tile. An `inf` in an earlier tile turns that result into NaN, because
  `inf * 0` is NaN.
- A `for_each_tile` loop over a dimension that only `torch._dynamo.mark_dynamic`
  made dynamic, with no `dynamic=` declaration. Without the reservation each
  size is a new allocation and a new layout, so there is no one binary to build,
  and the loop is refused with the declaration named as the fix.

What changed: before the compile half landed (PR #6066), a compiled graph over a
reserved tensor was built for the size it was first compiled at and could return
wrong values after a `resize_`, which the documentation warned about. Now a
`for_each_tile` loop is right at every size, and the plain-op case that used to
compile and be silently wrong raises `Unsupported` at compile time. Code that
compiled a plain op over a reserved tensor has to tile it, or move the op out of
the compiled region.

A `for_each_tile` body may also gather rows out of a pool that was itself moved
with `dynamic=`, as in `pool.index_select(0, idx)`. The pool's length is
resolved to its declared maximum at compile time. It never becomes a trip count
or a bundle parameter, it only bounds the values the index may take, and the
loop's own trip count still follows the walked tensor as above. Only a
declaration counts for that bound: a pool made dynamic with
`torch._dynamo.mark_dynamic` or bounded with `torch._check`, but not declared,
is refused with an error naming the symbol. The declaration bounds the index
values by the maximum, not by the pool's current size, so an index at or past
the current size reads whatever the reserved rows hold at that moment and no
error is raised. Keeping every index below the current size is the caller's
contract. A pool can have one declared dimension, and it has to be dimension 0:
a pool declared on another dimension has not been tested.

#### A trip count read on the device: `active_count`

Some loops run fewer trips than their static count, and only the device knows
how many: the experts a batch picked in a mixture-of-experts layer, or how many
tiles of tokens one expert received. `for_each_tile(..., active_count=cnt)`
makes the loop read its trip count from the tensor `cnt` on the device, right
before the loop, so the host never waits for the value:

```
def fn(x, routing):
    cnt = routing_count(routing)      # [1, 32] float32, written on the device

    def body(_carry, tiles):
        (tile,) = tiles
        return None, tile + 1.0

    _carry, out = for_each_tile(
        body, (x,), dims=(0,), tile_size=G, out_dim=0, active_count=cnt
    )
    return out
```

- The loop runs the first `cnt[0, 0]` tiles, at least one and at most its
  static trip count; a larger value runs every tile, a value below one runs one,
  since the device loop tests its count only after the first trip. A walk that
  may run no trip at all needs a statically empty operand instead.
- The loop is still written for its static trip count, which is what runs on
  CPU and in eager mode. Trips past the count must therefore be harmless: read a
  pad row and write to a row nobody reads. With `out=`, use `out_dim=Gather`
  and send those trips to a sink row; an int `out_dim` is refused, because on
  CPU it would write them into `out`.
- In a nested loop the count may move with the outer loops: each outer trip can
  read its own row, as in `for_each_tile(outer, (x, cnt), dims=(0, Slice(0, 1)),
  ...)` with an inner loop passed `active_count=` the outer tile of `cnt`.

The count must be:

- a float32 tensor on the same device as the operands, and not one of the
  operands the loop tiles;
- one 128-byte stick per row (32 float32 values, the count in the first), in
  standard element order and the default device layout for its shape;
- written by a Spyre op in the same compiled kernel as the loop. A count passed
  in straight from the host is not supported yet; compute it with one device op,
  for example `active_count=cnt.abs()`.

The loop must have a static trip count (it may not walk a dimension declared
with `dynamic=`) and `reverse=False`, and it may not hold a collective such as
`all_reduce`: under tensor parallelism each rank reads its own count, so the
ranks could run different numbers of trips around it. Reduce once before or
after the loop instead. Each of these is refused at compile time with an error
naming the count.

The count's value is only read at run time, so it is not checked: keeping it a
whole number is the producer's job. A fractional value rounds up, so 2.5 runs
three trips.

Runnable examples, run by hand on a card (pytest does not run them), are in
[tests/dynamic_shapes/dynamic_data_dependent_loop_count](https://github.com/torch-spyre/torch-spyre/blob/main/tests/dynamic_shapes/dynamic_data_dependent_loop_count/):
`decode_small.py` and `decode_real_size.py` (one loop over the experts a batch
picked), `prefill_small.py` and `prefill_real_size.py` (an expert loop with an
inner loop over each expert's own tile count).

#### Data Semantics

- **Round trip:** `.to("cpu")` (or `.cpu()`) copies only the tensor's current
  size, never the reserved space beyond it.
- **Stale tail:** the space between the current size and `max` is never
  zeroed. Right after `to()`, that space is not initialized. After shrinking with
  `resize_`, the rows that fell outside the new size keep whatever they held,
  and growing back does not restore or clear them. Treat any element above the
  current size as undefined, and write it before reading it.
- **Memory:** the tensor holds `max` worth of device memory for as long as it
  lives, however small its current size is.

#### Views and In-place Reshapes

The reservation describes a specific dimension of a specific tensor, so it does
not follow a reshaped view. A tensor keeps it while its storage offset, sizes
and strides still match the allocation. `detach()` of the full tensor does, and
so does a `view()`, `alias()` or `as_strided()` that reproduces the tensor's own
size and strides. A view that changes any of them (`t()`, a `view()` to another
shape, a slice such as `x[1:]`) has no valid reservation: `get_reserved_dims`
returns `None`. If a reserved tensor is reshaped in place (`t_()`, `squeeze_()`,
`unsqueeze_()`, `as_strided_()`), or you call `resize_` on a view that changed
the geometry (`x[1:].resize_(...)`, `x.view(280, 2048).resize_(...)`,
`x.unfold(0, 70, 70).resize_(...)`), its reservation is no longer valid:
`resize_` raises an error instead of resizing the wrong axis.

A view in a different device layout (`as_strided_with_layout` or
`reinterpret_tensor_with_layout` with a layout other than the tensor's own)
reads the same bytes through another layout, so it cannot show a reserved
tensor's data. Creating one from a reserved tensor raises an error, and so does
replacing a reserved tensor's layout with `set_spyre_tensor_layout`. For the
same reason, `torch.compile` refuses a graph that would have to change the
layout of a reserved input (for example, an in-place write into it that starts
mid-stick, such as `x[..., 32:96].copy_(y)`). It refuses at compile time, before
any kernel writes to the tensor. This applies to the declared tensor and to any
`detach()` or view of it.

A view or `detach()` result is a new tensor object, so it does not carry the
`torch._dynamo.mark_dynamic` that `to(dynamic=...)` placed on the original.
Without that mark, the first compile treats the tensor as static, even though
it keeps its reservation; the next distinct size recompiles with the dimension
dynamic and picks up the declared range. Call `torch._dynamo.mark_dynamic` on
it yourself to skip that first compile.

To inspect a tensor's reservation, use `get_reserved_dims` (it returns `None`
when there is no valid reservation):

```
from torch_spyre._C import get_reserved_dims
print(get_reserved_dims(y))  # {0: {'min': 70, 'max': 630, 'granularity': 70}}
```

## Layout Compatibility

Spyre operations impose **hard constraints** on the memory layout of
their inputs and outputs. The compiler enforces these during the
stickification pass:

- Operations such as dot product require both inputs to have **identical
  memory layouts**.
- Reduction operations along the stick dimension produce **sparse
  tensors** — outputs containing a single element per stick.
- The compiler performs a topological traversal of the scheduler graph,
  propagating layout constraints from inputs outward and raising a
  compile-time error if an infeasible layout is detected.

Layouts for computed tensors (`ComputedBuffers`) are derived via
`FixedTiledLayout` — a Torch-Spyre extension to Inductor's
`FixedLayout` that adds a `device_layout` field containing the
`SpyreTensorLayout`. This allows Inductor's memory planner and code
generator to use accurate on-device sizes when allocating intermediate
buffers and generating host code.

The stickification pass inserts `restickify` operations where needed to
reconcile incompatible layouts between adjacent operations.

## Generating DCIs and SuperDSCs

For each `torch.compile`d function, the front-end compiler generates:

1. **DCI (Data Conversion Information)** — host-side descriptors for DMA transfers that
   move tensor tiles between host memory and device DDR. These are
   derived directly from the `SpyreTensorLayout` of each graph input
   and output.

2. **SuperDSC JSON** — the per-kernel specification passed to the
   DeepTools back-end compiler. Each SuperDSC encodes the op name,
   input/output tensor layouts (device sizes, stride maps, dtypes), work
   division, and scratchpad allocations.

The code generator uses `FixedTiledLayout` to determine accurate device
tensor sizes for memory allocation calls in the host code, and to
generate optimized kernel loop nests that match the device's tiled
access pattern.

## Future Extensions

- Gaps
- Multiple stick dimensions
- Reserving a dynamic dimension other than dimension 0, more than one dynamic
  dimension, or the stick dimension
- Multiple memory spaces
- RoPE
