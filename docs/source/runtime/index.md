# Runtime

The Torch-Spyre runtime layer manages device lifecycle, memory
allocation, and kernel execution at inference time. This section
covers the device-registration plumbing, the C++ tensor and allocator
machinery, eager-mode dispatch, streams, and multi-card support.

## Responsibilities

- **Device registration**: registering `spyre` as a PyTorch device type
- **Tensor memory management**: allocating and freeing device DRAM (DDR)
  for `SpyreTensorImpl` objects
- **DMA transfers**: moving tensor data between host (CPU) memory and
  device (DDR) memory via the `to()` / `from_device()` APIs
- **Kernel dispatch**: loading compiled program binaries and
  orchestrating their execution across Spyre cores

:::{figure} ../_static/images/pytorch-dispatcher.png
:alt: PyTorch Dispatcher routing a Spyre tensor operation through the dispatch table
:width: 45%
:align: center

The PyTorch Dispatcher routes each operation to the correct device implementation. When a `torch.add` call carries Spyre tensors, the Dispatcher looks up `SPYRE` in its dispatch table and calls the registered `spyre__add_Tensor` kernel. Torch-Spyre registers all its eager runtime kernels in this table via `TORCH_LIBRARY_IMPL`.
:::

## Device Registration

Torch-Spyre registers `spyre` as a PyTorch device using the
`PrivateUse1` mechanism, the standard PyTorch pathway for out-of-tree
accelerators. Registration happens in `torch_spyre/__init__.py`'s
`_autoload_impl()`, invoked by the run-once `_autoload()` entry point:

```python
torch.utils.rename_privateuse1_backend("spyre")
torch._register_device_module("spyre", make_spyre_module())
```

This gives the device a human-readable name (`"spyre"`) without
requiring any upstream PyTorch changes. A custom
`SpyreGuardImpl` implements `c10::impl::DeviceGuardImplInterface`
to handle device management and synchronization.

### Device Enumeration

`torch.spyre.device_count()` is handled by the PrivateUse1 hooks registered in `csrc/module.cpp`, which look up the visible-device set from a small group of environment variables read in `csrc/spyre_device_enum.cpp`:

| Variable | Effect |
|---|---|
| `AIU_WORLD_SIZE` | Overrides the visible device count. |
| `SPYRE_DEVICES` | Comma-separated list of device indices to expose. |
| `FLEX_DEVICE` | Selects the underlying flex runtime mode (`PF`, `VF`, or `MOCK`). |

The count itself comes from `flex::getNumDevices`.

## Key C++ Components

| File | Responsibility |
|------|---------------|
| `csrc/module.cpp` | pybind11 entry point for the `_C` extension module. Device registration itself happens in `torch_spyre/__init__.py::_autoload_impl()`. |
| `csrc/spyre_tensor_impl.cpp` | `SpyreTensorImpl`, the device tensor backing store. |
| `csrc/spyre_mem.cpp` | Device tensor factory ops (`spyre_empty*`, `resize_`) and host↔device copy: builds the `DataConversionInfo` (DCI) descriptors via `generate_dci` that drive `copyAsync` transfers between host memory and LPDDR5. |
| `csrc/spyre_allocator.cpp` | `SpyreAllocator`, which bridges PyTorch's `c10::Allocator` to `flex::FlexAllocator`. |
| `csrc/spyre_storage_impl.cpp` | `SpyreStorageImpl`, the storage object backing `SpyreTensorImpl`. |
| `csrc/spyre_views.cpp` | Tensor view and striding support on device, including `_reshape_alias`. |
| `csrc/spyre_guard.cpp` | `SpyreGuardImpl`, device guard and synchronization. |
| `csrc/spyre_stream.cpp` | Stream management for asynchronous execution. |
| `csrc/spyre_device_enum.cpp` | Visible-device enumeration. Reads `AIU_WORLD_SIZE`, `SPYRE_DEVICES`, `FLEX_DEVICE`. |
| `csrc/logging.cpp` | C++ debug logging, gated on `TORCH_SPYRE_DEBUG`. |
| `csrc/profiler/` | PyTorch Profiler (PrivateUse1) integration. |
| `csrc/attn_utils.cpp` | SDPA dispatch. Routes `scaled_dot_product_attention` to the Spyre backend, with GQA support. |

## Python Entry Point

`torch_spyre/__init__.py` is loaded automatically by PyTorch via the
`torch.backends` entry point declared in `pyproject.toml`. This triggers
device and backend registration without requiring an explicit import.

:::{figure} ../_static/images/spyre-device-allocator.png
:alt: Spyre device allocator call chain from torch.empty through SpyreAllocator to flex::FlexAllocator::allocate
:width: 40%
:align: center

The Spyre device allocator call chain. A `torch.empty(..., device="spyre")` call flows through `spyre_empty_strided` into `SpyreAllocator::allocate`, which calls `flex_alloc->allocate(nbytes, directive)` ([`spyre_allocator.cpp:167`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/csrc/spyre_allocator.cpp#L167)).
:::

## Memory Model

Spyre tensors live in off-chip LPDDR5. Before any kernel runs, the compiler stages the tiles it needs into a much smaller on-core LX scratchpad and the kernel reads from there. The runtime, though, only deals with the LPDDR5 side. Everything below is about how a Spyre tensor in Python turns into a real LPDDR5 allocation, and how that allocation eventually finds its way back to the pool.

:::{figure} ../_static/images/spyre-memory-hierarchy.svg
:alt: Spyre memory hierarchy showing host CPU, LPDDR5 device memory, and LX scratchpad
:width: 75%
:align: center

The two levels of memory the device sees. Full tensors stay in LPDDR5. The compiler emits load/store instructions that stage active tiles into the per-core LX scratchpad just in time for each kernel. The runtime owns the LPDDR5 allocation that backs every Spyre tensor.
:::

For the layout that lets the runtime actually walk one of those tensors, see [Tensors and Layouts](../user_guide/tensors_and_layouts.md). The next two sections cover what the C++ side of that looks like and how the lifetime ends.

### SpyreTensorImpl

A standard PyTorch `(size, stride)` pair cannot describe a tiled device tensor, so Torch-Spyre defines `SpyreTensorImpl` as a subclass of `TensorImpl`. The subclass adds a `SpyreTensorLayout` (`spyre_layout`). Its `valid_elements` records how many elements each device dimension moves, and its `stride_map` records the host stride of each device dimension. Together they capture everything the runtime needs.

The `SpyreTensorLayout` holds:

- `device_size`: the tensor's shape on device, including the extra tiling and padding dims.
- `stride_map`: the host stride for each device dim. A `0` here means the dim is synthetic, fully padded, or broadcast.
- `device_dtype`: the on-device data format, for example `SEN169_FP16`.
- `element_arrangement`: how elements are packed within a stick (defaults to `STANDARD`).
- `valid_elements`: the count of valid (non-padded) elements for each group of device dims, either a single dim or a stick pair (outer, inner). It is excluded from layout equality and hashing.

`SpyreTensorImpl` keeps no separate DMA descriptor. When a tensor or view is copied to or from the host, `generate_dci()` in `spyre_mem.cpp` derives the transfer descriptors from the layout's `valid_elements` and `stride_map`, capped to the extent the view covers. They drive `copyAsync()` in `spyre_stream.cpp`.

Note that the handles returned to Python never carry a raw device pointer. That is a hard requirement on IBM Z.

:::{figure} ../_static/images/spyre-tensor-impl-anatomy.png
:alt: Nested boxes showing at::Tensor wrapping TensorImpl wrapping SpyreTensorImpl wrapping SpyreTensorLayout
:width: 80%
:align: center

What is behind a Spyre tensor, drawn as a stack of layers. Python only ever sees the outermost `at::Tensor` handle. Underneath, `c10::TensorImpl` carries the standard tensor metadata, and the Spyre subclass adds a `SpyreTensorLayout` (device shape, `stride_map`, device dtype, `element_arrangement`, and `valid_elements`).
:::

### SpyreAllocator

`SpyreAllocator` (`csrc/spyre_allocator.cpp`) is a thin bridge between PyTorch's `c10::Allocator` and `flex::FlexAllocator`. Every `allocate(nbytes)` call passes straight through to `flex_alloc->allocate(nbytes)` and returns a `c10::DataPtr` with a `ReportAndDelete` callback installed as its deleter. When the tensor's storage refcount hits zero, that deleter runs, updates the `DeviceStats` counters, and hands the allocation back to flex. The trigger is PyTorch's own refcount: Python's garbage collector is not in this loop at all.

What `flex_alloc->allocate(nbytes)` returns is a `flex::CompositeAddress`, a handle that can describe contiguous *or* discontiguous (interleaved) device-memory regions as an ordered list of chunks. `SpyreAllocator` wraps it in a `SharedOwnerCtx` (declared in `csrc/spyre_allocator.h`) so the `ReportAndDelete` deleter can recover the original handle when freeing. The `at::DataPtr` Python sees never carries a raw pointer. Ownership stays on the C++ side through the shared owner.

:::{figure} ../_static/images/spyre-tensor-lifetime.png
:alt: Five-step flowchart showing how a Python tensor going out of scope frees a Spyre allocation
:width: 75%
:align: center

What happens between a Python tensor going out of scope and the device allocation returning to the flex pool. The piece that connects the two ends is the `ReportAndDelete` callback that `SpyreAllocator` installs on every `c10::DataPtr` it hands out.
:::

When the allocator runs out of memory regions it invokes a registered
memory-pressure callback. The torch-spyre callback releases the allocator mutex,
calls `PyGC_Collect()` to free Python cyclic garbage, and re-acquires the mutex
before returning, allowing the allocation to be retried. See
[Memory Pressure and Python GC](memory_pressure_gc.md) for the full GIL
interaction and lock-ordering details.

Physical-frame (PF) and virtual-frame (VF) execution are *not* allocator strategies inside `SpyreAllocator`. The mode is picked by the `FLEX_DEVICE` environment variable, which configures the underlying flex runtime (see `csrc/spyre_device_enum.cpp`):

| Mode | Selection | Description |
|------|-----------|-------------|
| PF (Physical Frame) | `FLEX_DEVICE=PF` | Direct hardware execution path. |
| VF (Virtual Frame) | `FLEX_DEVICE=VF` | Virtualized hardware, used in multi-tenant deployments. |
| MOCK | `FLEX_DEVICE=MOCK` | Software simulation with no hardware; device count comes from `AIU_WORLD_SIZE`. |

### Pinned host memory

The backend registers a host pinned-memory allocator through the PrivateUse1
hooks interface (`getPinnedMemoryAllocator` and `isPinnedPtr` in
`csrc/module.cpp`), backed by `SpyrePinnedAllocator` in
`csrc/spyre_pinned_allocator.cpp`. This makes host pinned buffers available to
PyTorch, so `pin_memory=True` host tensors and DataLoader pinning work with the
Spyre backend, which speeds up host-to-LPDDR5 transfers.

Pinning applies to host buffers only. A device tensor cannot be pinned: a
`device="spyre"` allocation with `pin_memory=True` is rejected in
`spyre_mem.cpp`.

### Non-blocking host-to-device copies

`copy_(src, non_blocking=True)` and `.to("spyre", non_blocking=True)`, also with
`device_layout=` or `dynamic=`, return before the DMA completes. Work queued
later on the same stream sees the copied data. As on CUDA, a pageable source
may be modified or freed as soon as the call returns: a converting copy converts
it on the calling thread, and a same-format copy first copies it into a pinned
staging buffer. A pinned source is read by the DMA itself, so leave it unchanged
until the stream is synchronized.

Staging buffers come from the pinned pool, which keeps idle buffers for reuse.
`torch.accelerator.empty_host_cache()` releases them, and
`torch.accelerator.host_memory_stats()` does not report the pool yet
([#5753](https://github.com/torch-spyre/torch-spyre/issues/5753)). If the pool
cannot supply a staging buffer, the copy converts the source on the calling
thread instead, as a converting copy does, and only the first such fallback in
a process warns. The source is still safe to modify once the call returns, and
the call still returns before the DMA completes, but it costs more host time.

## Eager Operations

Eager kernels reach the Spyre dispatch key from two Python sources.

The first is manual registrations in [`torch_spyre/ops/eager.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/ops/eager.py), which use `register_torch_compile_kernel` to register the 45+ ops in `COMPILED_OPS` (arithmetic, comparison, reduction, activation, and view ops) for the PrivateUse1 dispatch key.

In-place variants are *derived* from that same list by `register_inplace_kernels`, not listed separately: each `foo_` overload whose signature matches its functional `foo` sibling gets a kernel that computes functionally and writes back with `self.copy_()`. In-place ops must never be added to `COMPILED_OPS` directly: a standalone-compiled in-place kernel bakes its write-destination address at trace time and can clobber an unrelated live buffer, whereas `copy_` is addressed at runtime.

The match requires the same overload name *and* an identical argument signature modulo the `(a!)` write-alias, so a same-named pair with different operand order is rejected rather than mis-paired: `pow_.Scalar(Tensor self, Scalar exponent)` versus `pow.Scalar(Scalar self, Tensor exponent)` would otherwise yield a kernel computing `other ** self`. The kernel also enforces PyTorch's in-place dtype contract, raising if the promoted result cannot be cast back to `self`.

The second is CPU fallbacks in [`torch_spyre/ops/fallbacks.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/ops/fallbacks.py), registered through `@register_fallback` (or the `register_fallback_default` helper for plain pass-throughs). These cover the long tail: `arange`, `embedding`, `tril`, `isin`, `bitwise_xor`/`bitwise_or`, `argmax`, and similar.

Inductor decompositions registered through `register_spyre_decomposition` also dispatch eagerly when the underlying ATen op does not already have a PrivateUse1 kernel. See the [supported operations table](../user_guide/supported_operations.md) for the full list.

C++ kernels can still be registered through the usual `TORCH_LIBRARY_IMPL` block, but most of the public eager surface today comes from the Python sources above.

## Streams

Torch-Spyre supports stream-based asynchronous execution, following the
same API pattern as `torch.cuda` streams:

| API | Description |
|-----|-------------|
| `torch.spyre.Stream()` | Create a new Spyre stream |
| `torch.spyre.stream(s)` | Pass-through helper used inside `with` blocks; the current-stream swap is performed by `Stream.__enter__/__exit__` |
| `torch.spyre.current_stream()` | Get the current stream for the device |
| `torch.spyre.default_stream()` | Get the default stream for the device |
| `torch.spyre.synchronize()` | Wait for all operations on all streams to complete |

Streams are implemented in `torch_spyre/streams.py` (Python) and
`csrc/spyre_stream.cpp` (C++).

### Stream Pool

Each device keeps a fixed pool of streams (see `csrc/spyre_stream.cpp`). Stream `0` is the default. Streams `1` through `32` form the low-priority pool (`priority == 0`); streams `33` through `64` form the high-priority pool (any non-zero priority). Each pool holds 32 streams per device and allocates round-robin. Stream IDs `65` and above are reserved for the host-compute pool that program correction runs on; its size is set by `TORCH_SPYRE_NUM_HOST_COMPUTE_STREAMS` (default 4, maximum 8).

On input, `priority` is a binary switch: `0` selects the low-priority pool and any non-zero value selects the high-priority pool. The `Stream.priority` getter does not echo the constructor value back. It reports `0` for low-priority streams and `-1` for high-priority streams, matching `torch.cuda.Stream.priority`. The asymmetry is implemented in `csrc/spyre_stream.cpp` `SpyreStream::priority`.

### SpyreStream internals

For ownership, synchronization, and locking details see:

```{toctree}
ownership_model_spyrestream
```

## SpyreCode and JobPlan

A compiled artifact reaches the runtime as a **SpyreCode** directory: a JSON-based
manifest plus binary blobs produced by the deeptools backend. `prepareKernel`
in `csrc/prepare_kernel.{h,cpp}` translates that directory into a `JobPlan`,
the runtime's executable container for a single launch.

:::{figure} ../_static/images/runtime/spyrecode-flow.svg
:alt: SpyreCode directory flowing through prepareKernel into a JobPlan, then queued on a stream by SpyreStream::launch
:width: 90%
:align: center

The SpyreCode directory is the compile-time handoff. `prepareKernel` translates it into a `JobPlan` of ordered `JobPlanStep` instances, and `SpyreStream::launch` queues the corresponding `RuntimeOperation`s on the stream in FIFO order.
:::

### JobPlan structure

A `JobPlan` (declared in `csrc/job_plan.h`) holds an ordered list of
`JobPlanStep` instances. At launch time, each step constructs a
`flex::RuntimeOperation` via its `construct(LaunchContext&)` method and the
runtime queues those operations on the stream in order. The four step types
cover every operation a launch needs:

| Step type | Purpose |
|---|---|
| `JobPlanStepH2D` | Host-to-device DMA transfer |
| `JobPlanStepD2H` | Device-to-host DMA transfer |
| `JobPlanStepCompute` | Kernel execution on the device |
| `JobPlanStepHostCompute` | Host-side computation (used for program correction) |

`SpyreStream::launch(plan, args)` walks the steps, builds the
`RuntimeOperation` for each one, and submits them to the underlying
`flex::RuntimeStream`. FIFO ordering on the stream is what makes the step
sequence safe: each step completes before the next one starts.

### Program correction

Compiled binaries arrive with symbolic placeholders for tensor addresses that
are only known at launch (allocator output, padding, batch shape). The runtime
patches them in three ordered steps:

:::{figure} ../_static/images/runtime/program-correction.svg
:alt: HostCompute step writes a correction buffer, H2D copies it to the device, Compute runs the patched kernel
:width: 90%
:align: center

Three ordered `RuntimeOperation`s on a stream: a CPU callback computes the corrections into a pinned host buffer, an H2D step DMAs the buffer into the program region, and the kernel runs after reading the corrections. The same pinned buffer cycles across iterations.
:::

1. **`JobPlanStepHostCompute`** runs on the host. It calls into deeptools'
   `processComputeOnHostCommand` with compiler-supplied metadata (`Hcm`) and
   writes a small correction blob into a pinned host buffer. The closure
   captures the metadata, the destination CompositeAddresses, and the buffer
   pointer. In `JobPlanStepHostCompute::construct` (`csrc/job_plan.cpp`), each
   tensor's `kAddress` symbolic argument is populated by calling
   `get_composite_address()` on the corresponding context tensor, and the
   resulting `flex::CompositeAddress` values are passed to
   `flex::createHostComputeParams()` as the host-compute argument list.
   torch-spyre passes these composite addresses rather than resolving them in
   `construct()`; flex resolves each `kAddress` slot to a concrete device
   address when it builds the correction, following the
   `SymbolicArgKind::kAddress` contract (`compositeAddressToDeviceAddress()` in
   `csrc/job_plan.h`). The correction blob therefore carries the resolved
   addresses regardless of where the allocator placed each tensor.
2. **`JobPlanStepH2D`** copies that buffer into the program region on the device.
3. **`JobPlanStepCompute`** then runs the kernel. The device-side prologue
   reads the corrections, patches the symbolic operands, and starts execution.

Under a symbolic loop count (a `for_each_tile` loop over a dimension declared
with `dynamic=`), the loop's correction holds one copy of the body's flits per
candidate iteration, the declared maximum over the tile size of them, and the
device reads copy `k` at iteration `k` only. The host still fills every copy
on each launch, but the upload is cut to the address table plus the first `n`
copies for the `n` iterations the launch runs, staged through the pinned
allocator so the DMA reads pre-mapped memory instead of a shadow copy of the
raw host buffer. The step recognises the loop's correction from the
compiler's metadata (its symbol definitions read the loop dimension input and
the blob divides into stick-aligned copies) and uploads every other
correction whole, as before. These also upload whole:

- a launch at the maximum, which runs every copy
- a loop correction above 1 MiB, because a partial upload of a larger region
  measured slower than the whole one
- a kernel whose loops walk more than one declared dimension
- a declared loop with another loop around it, a static one or one whose
  count is read from device memory. When the backend keeps the outer loop,
  its trips sit outermost in the same correction and the first `n` copies are
  not the ones the launch reads. The compiler marks a loop dimension only
  when no loop encloses its loops, and the cut needs that mark. A loop inside
  the declared loop does not matter
- a correction the stream batches with its compute launch
- any launch when no pinned staging buffer is available

`torch_spyre._C._correction_upload_stats()` reports the host-compute steps,
the cut uploads and the bytes held and sent.

The pinned host buffer is allocated once during `prepareKernel` and reused
across launches. For tiled execution the same buffer cycles through every
iteration. FIFO ordering guarantees each iteration's H2D consumes the buffer
before the next iteration's HostCompute overwrites it.

## Multi-card and distributed execution

Ensembles of up to 8 Spyre cards deliver up to 1 TB of aggregate device memory.
Cross-card collective communication is exposed through the standard PyTorch
`ProcessGroup` API.

### The `spyreccl` backend

Torch-Spyre registers a `c10d::Backend` named `spyreccl`. The class is
`SpyreCCLBackend` in `csrc/distributed/spyre_ccl.{cpp,hpp}`, registered with the
process-group machinery via `createSpyreCCLBackend`, wired up in
`_create_spyre_ccl_backend` in `torch_spyre/__init__.py` when the user invokes
`init_process_group(backend="spyreccl")`. The constant
`DISTRIBUTED_BACKEND_NAME = "spyreccl"` is defined in `torch_spyre/constants.py`.

Standard usage looks like any other PyTorch distributed setup:

```python
import torch
import torch.distributed as dist

dist.init_process_group(backend="cpu:gloo,spyre:spyreccl")

x = torch.zeros(1024, dtype=torch.float16, device="spyre")
dist.broadcast(x, src=0)
```

Internally, `SpyreCCLBackend` forwards each tensor to the closed-source
`spyre_comms` library, which handles the wire-level transport between cards.
The torch-spyre adapter is open. The transport library is not.

:::{figure} ../_static/images/runtime/distributed-stack.svg
:alt: User code calling dist.broadcast flows through torch.distributed, SpyreCCLBackend, and the closed-source spyre_comms library to reach the device
:width: 70%
:align: center

The layers between user code and the device. Green boxes are in-tree (Apache-2.0). The transport library is closed source.
:::

### Supported collectives

The following collectives are implemented:

| Collective | Status |
|---|---|
| `send`, `recv` | Implemented |
| `broadcast` | Implemented |
| `barrier` | Implemented |
| `gather` | Implemented |
| `allgather` | Implemented |
| `reduce` | Implemented |
| `allreduce` | Implemented |

`broadcast`, `gather`, `allgather`, `reduce`, and `allreduce` also support
`async_op=True`; wait for completion with the returned work handle's `wait()`.
The remaining process-group entries (`scatter`, `reduce_scatter`, `alltoall`,
`alltoall_base`, `_allgather_base`, `allreduce_coalesced`) raise
`SpyreCCLNotSupportedException`. These entries describe the eager process
group only: under `torch.compile`, `_c10d_functional.reduce_scatter_tensor`
and the coalesced allreduce and all-gather ops lower directly to spyre-comms.
`recvAnysource` is intentionally
unsupported: the protocol overhead is high and call sites are rare.

### BF16 collective tensors

`torch.bfloat16` Spyre tensors use DL16 (`SEN169_FP16`) device storage by
default. Eager broadcast, gather, allgather, SUM reduce, and SUM allreduce communicate
that storage directly, preserving the public BF16 dtype. Compiled broadcast,
allgather, and SUM allreduce use the same device format. No intermediate
conversion through `torch.float16` is required.

As with other BF16 Spyre operations, computation uses DL16 arithmetic.
Explicit tensor layouts containing native BF16 device storage are rejected;
their bytes cannot be interpreted as DL16. This storage check runs when a
tensor is submitted, since compile-time plans contain scalar metadata only.
Both eager and compiled collective plans include the device allocation's
padding, including padding introduced by a producer operation before a
compiled collective. The storage-extent guard compares `numel()` with the
layout's valid element count, which counts logical elements, not the padded
`device_size`. Ordinary allocated tensors therefore pass this guard even
when their physical storage includes stick padding.

Collectives require contiguous inputs with zero storage offset and a device
storage descriptor covering the input's own elements. Eager allgather also accepts
contiguous zero-offset input prefixes with larger base descriptors. When the input
and outputs have linear DL16 storage without lazy value transforms, it borrows
the input and limits the transfer to the output allocation, including the final
stick's padding. Single-row logits prefixes take this path with no extra tensor
allocation or device copy on repeated calls. This contract applies to every
eligible FP16/BF16 prefix: output padding may contain values from the source
beyond the logical prefix, and downstream operations must ignore that padding.
Logical tensor elements remain unchanged. Tiled prefixes are materialized
into their own allocation. The work handle
retains the borrowed or materialized input through asynchronous completion.
Other eager collectives and allgather outputs reject these views. A compiled collective buffer
must have a finalized device layout describing its own size, stride, offset,
and dtype; missing or incompatible metadata is rejected instead
of planning from an unpadded logical element count. Compiled broadcast,
allgather, and allreduce materialize view inputs into their own allocation
before planning. Compiled broadcast and allgather preserve that finalized layout
in their receive buffers, including padding beyond the default stick layout.
Compiled allgather retains both its input and receive buffers until communication
completes. In-place compiled allreduce copies the full completed result
back to the original view even when waiting on a slice or reshape of the
collective result. Reshapes or other stride-changing views before a wait require
the original target to cover its full allocation; a stride-changing wait on a
partial-allocation target raises an explicit error.
Repeated waits reuse the current target, preserving mutations made after the first wait.
Dtype-changing views of an outstanding in-place collective result are rejected;
wait before changing the view's dtype.
Eager callers must materialize other unsupported views explicitly before submission.

**Compatibility note:** eager collectives now diagnose nonzero storage offsets
and descriptors that still cover a larger base allocation. Contiguity was
already required. Eager allgather borrows compatible linear zero-offset prefixes
and materializes other zero-offset input views, while
compiled broadcast, allgather, and allreduce materialize view inputs automatically.
Materialize other unsupported views before submission.

Zero-dimensional FP16/BF16 broadcast and SUM allreduce retain scalar shape.
A scalar has one logical element (an empty shape has a product of
one, and its layout's valid count is one), while its DL16 allocation occupies a full 64-element stick. Collective
plans communicate that physical allocation, just as they do for padded
multidimensional tensors; the host result remains a single scalar.

### One device per process

`SpyreCCLBackend` follows the one-device-per-process model. Each rank attaches
to a single Spyre device (typically `torch.device(f"spyre:{os.getenv('RANK', '0')}")`
in the user code). The backend reuses the rank's existing flex runtime instance
and default stream. It does not own a separate runtime context.

### Compiled collectives and streams

In compiled graphs, `wait_tensor` blocks the host until the collective
finishes. Set `TORCH_SPYRE_DIST_ENFORCE_WAIT=1` to enforce that wait;
when unset the wait is skipped and ordering relies on the
default stream, where `spyre_comms` runs every collective.

## More in This Section

```{toctree}
:maxdepth: 1

memory_pressure_gc
```
