/*
 * Copyright 2025 The Torch-Spyre Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <ATen/ATen.h>
#include <c10/util/intrusive_ptr.h>

#include <flex/flex.hpp>
#include <map>
#include <optional>
#include <vector>

#include "module.h"
#include "spyre_allocator.h"
#include "spyre_tensor_impl.h"

namespace spyre {

at::Tensor spyre_empty_strided(c10::IntArrayRef size, c10::IntArrayRef stride,
                               std::optional<c10::ScalarType> dtype_opt,
                               std::optional<c10::Layout> layout_opt,
                               std::optional<c10::Device> device_opt,
                               std::optional<bool> pin_memory_opt);

at::Tensor spyre_copy_from(const at::Tensor& self, const at::Tensor& dst,
                           bool non_blocking);

void copy_kv_page_raw(const at::Tensor& cache, size_t block_id,
                      const flex::SharedPool& pool, size_t slot_id,
                      bool to_device);

/**
 * Uses flex::RuntimeStream::fillAsync() to perform the fill entirely
 * on-device without allocating a host buffer or performing an H2D DMA.
 *
 * @param self The spyre tensor to fill (in-place)
 * @param value The fill value as a double (converted to the correct hardware
 *              pattern based on the tensor's dtype)
 * @return The filled tensor (same as self)
 */
at::Tensor spyre_fill_tensor(const at::Tensor& self, double value);

class SpyreTensorLayout;
at::Tensor spyre_empty_with_layout(
    c10::IntArrayRef size, c10::IntArrayRef stride, c10::ScalarType dtype,
    SpyreTensorLayout device_layout,
    std::optional<c10::Device> device_opt = std::nullopt,
    std::optional<std::map<int64_t, ReservedDimInfo>> reserved_dims =
        std::nullopt);

/**
 * Allocate a Spyre tensor whose logical size/stride are `size`/`stride`
 * (i.e. what PyTorch sees) but whose physical layout and storage are sized
 * as if dimension `dim` were `max_size`. Only `dim == 0` is supported (and
 * never the innermost/stick dimension): padding any other dimension changes
 * the host stride of the dimensions outside it. This lets a single allocation
 * absorb any later in-place resize of `dim` up to `max_size` (see
 * spyre_resize_) without reallocating or changing the SpyreTensorLayout
 * that recompile guards compare against. `min_size`/`granularity` are
 * stored on the resulting tensor (SpyreTensorImpl::reserved_dims) for the
 * runtime guard to check on every later resize_; they do not affect the
 * allocation itself, which is always sized for `max_size`. They are also
 * validated at this boundary (range, positivity, `max_size % granularity
 * == 0`), so this function does not purely trust its caller even though
 * Python's `dynamic=` parsing re-checks the same rules for a better
 * message. Backs `tensor.to("spyre", dynamic={dim: {min, max,
 * granularity}})`.
 */
at::Tensor spyre_empty_reserved(c10::IntArrayRef size, c10::IntArrayRef stride,
                                c10::ScalarType dtype, int64_t dim,
                                int64_t min_size, int64_t max_size,
                                int64_t granularity);

/**
 * spyre_empty_reserved with the device layout given instead of derived.
 * `device_layout` describes the buffer at `max_size` along `dim`, so the
 * reserved host dimension must occupy one whole device dimension (never the
 * stick-elements dimension) whose extent is `max_size`: that is the dimension
 * the transfer and resize_ move along, and a dimension folded into another or
 * split across the stick could not be resized in place. The same reservation
 * rules as spyre_empty_reserved apply (dim 0 only, min/max/granularity
 * checked), the layout is stored as given, and the contract is stamped on the
 * tensor. Backs `tensor.to("spyre", dynamic={dim: {...}}, device_layout=...)`.
 */
at::Tensor spyre_empty_reserved_with_layout(
    c10::IntArrayRef size, c10::IntArrayRef stride, c10::ScalarType dtype,
    SpyreTensorLayout device_layout, int64_t dim, int64_t min_size,
    int64_t max_size, int64_t granularity);

at::Tensor empty_with_layout(
    c10::IntArrayRef size, SpyreTensorLayout device_layout,
    std::optional<c10::ScalarType> dtype_opt,
    std::optional<c10::Layout> layout_opt,
    std::optional<c10::Device> device_opt, std::optional<bool> pin_memory_opt,
    std::optional<c10::MemoryFormat> memory_format_opt);

at::Tensor py_empty_with_layout(
    c10::IntArrayRef size, SpyreTensorLayout device_layout,
    std::optional<c10::ScalarType> dtype_opt,
    std::optional<c10::Device> device_opt, std::optional<bool> pin_memory_opt,
    std::optional<c10::MemoryFormat> memory_format_opt);

// Sharded tensors. A sharded tensor has the global logical shape, and
// its storage holds num_shards plain per-shard allocations (shard i, the
// i-th equal slice along shard_dim, backs core i), encoded in the
// shard-local default SpyreTensorLayout.
at::Tensor spyre_empty_sharded(c10::IntArrayRef size, c10::ScalarType dtype,
                               int64_t shard_dim, int64_t num_shards,
                               std::optional<c10::Device> device_opt);

// Whether `tensor`'s storage is sharded storage.
bool spyre_is_sharded(const at::Tensor& tensor);

// A box view of a sharded tensor's base, in the base's (full) rank.
struct ShardedBox {
  std::vector<int64_t> start;  // first index in each dimension of the base
  std::vector<int64_t> sizes;  // extent in each dimension (1 if dropped)
  std::vector<int64_t> dims;   // the view dimension of each base dimension,
                               // or -1 for one the view drops or has as size 1
};

// Where a view with `sizes`, `strides` and `storage_offset` sits in the base
// tensor of `sharded`'s storage, if it is a box view: a non-empty block of
// the base in the same dimension order (unit steps, the base's strides). The
// view may drop dimensions of the block that have extent 1, so rank-reducing
// selects such as x[3] (the box x[3:4]) and x[:, -1] are box views too.
// Returns nullopt for any other view. The whole tensor is the box that
// starts at zero. `sharded` must be a sharded tensor.
std::optional<ShardedBox> sharded_box(const at::Tensor& sharded,
                                      c10::IntArrayRef sizes,
                                      c10::IntArrayRef strides,
                                      int64_t storage_offset);

// Replicate() placement. A unified replica is ordinary unified storage with a
// placement record: one copy that every core reads. The record marks the
// storage, not the tensor, so marking fails closed unless `tensor` is a
// contiguous whole base (zero storage offset) of plain unified storage (not
// sharded, not a shard view).
void spyre_mark_replicated(const at::Tensor& tensor);

// Whether `tensor`'s storage carries a Replicate() placement.
bool spyre_is_replicated(const at::Tensor& tensor);

// The Replicate() placement record of `tensor`'s storage, or nullptr when it
// has none. Address-free; the placement receipt is built from it.
const ReplicatedStorageInfo* replication_of(const at::Tensor& tensor);

// Whether `tensor`'s storage is a per-core or per-HBM-group replica: one
// whole-tensor copy per core or per home memory domain.
bool spyre_is_localized_replica(const at::Tensor& tensor);

// A per-core or per-HBM-group replica of `size`: one whole-tensor copy per
// core (kCore) or home memory domain (kHbmGroup), each in the default layout of
// `size`. Reads see copy 0; writes must reach every copy (copy_ from the CPU
// and fill_ do, other writes fail closed).
at::Tensor spyre_empty_replicated(c10::IntArrayRef size, c10::ScalarType dtype,
                                  ReplicaLocality locality, int64_t num_cores,
                                  std::optional<c10::Device> device_opt);

// A single-chunk, non-owning view of copy `replica_index` of a localized
// replica, with the replica's global shape and layout. It keeps the parent
// storage alive. Used to write every copy and to read one back. It carries no
// replication record, so it must stay internal to C++: a write through it
// reaches one copy alone (_spyre_replica_to_cpu is the Python readback).
at::Tensor spyre_replica_view(const at::Tensor& replicated,
                              int64_t replica_index);

// Device address of shard `shard_index` of a sharded tensor: the start of
// that shard's own allocation. Resolved per launch for
// non-unified kernels; never baked into compiled artifacts. Fails unless the
// tensor has the shard count and per-shard bytes the kernel was compiled for.
uint64_t shard_device_address(const at::Tensor& sharded, int64_t shard_index,
                              int64_t expected_num_shards,
                              int64_t expected_shard_bytes);

// Device address of copy `replica_index` of a per-core or per-HBM-group
// replica: the start of that copy's own allocation. Resolved per launch for
// non-unified kernels; never baked into compiled artifacts. Fails unless the
// tensor is the whole replica, with the copy count and per-copy bytes the
// kernel was compiled for.
uint64_t replica_device_address(const at::Tensor& replicated,
                                int64_t replica_index,
                                int64_t expected_num_copies,
                                int64_t expected_copy_bytes);

auto generate_dci(const at::Tensor* cpu_tensor, const at::Tensor* dev_tensor,
                  SpyreTensorLayout stl, bool host2device)
    -> DataConversionInfo;

// True when the DCI describes a dense same-format copy (a pure memcpy); the
// caller can then submit the DMA without a DCI and skip host-side conversion.
bool dci_is_identity_copy(const DataConversionInfo& dci);
}  // namespace spyre
