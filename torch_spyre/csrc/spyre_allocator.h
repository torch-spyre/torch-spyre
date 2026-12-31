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

#include <c10/core/CachingDeviceAllocator.h>
#include <c10/core/Device.h>
#include <c10/core/ScalarType.h>
#include <c10/core/Stream.h>

#include <flex/flex.hpp>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace spyre {

// Defined in spyre_mem.cpp: a single-shard view whose DataPtr context is the
// SharedOwnerCtx below. Forward-declared so the ctx can point back at it.
struct ShardViewCtx;

// Sharding of a tensor's storage: shard i lives in that shard's own
// allocation, following PyTorch Shard (torch.chunk) semantics along
// shard_dim: equal chunks, last non-empty shard possibly smaller, trailing
// shards empty. Per-shard geometry lives in the vectors below, indexed by
// shard ordinal (shard i backs core i). Device and logical sizes are kept
// apart: shard_device_bytes is the device-layout size (stick padded; 0 for
// an empty shard), shard_alloc_bytes the allocated chunk (device aligned,
// nonzero even for an empty shard), and shard_valid_bytes the logical bytes
// of valid elements. Address-free.
//
// resize_ / set_ semantics for sharded storage (#5825), enforced against
// these fields:
//
// - resize_ to the same shape is a no-op. Any other shape reallocates as
//   sharded storage with the same shard_dim and num_shards and a
//   recomputed shard-local layout, provided the new shape keeps the
//   tensor's rank, has no zero-sized dim, still divides into non-empty
//   shards along shard_dim, and the tensor is the whole base (offset 0,
//   the recorded global shape -- not a view). Two
//   deliberate deviations from PyTorch's resize_ contract: contents are
//   UNDEFINED (PyTorch preserves existing elements in flat order and
//   keeps the storage when shrinking; per-shard allocations cannot honor
//   either), and only the resized tensor moves to the new storage
//   (aliases of it keep the old storage and stay valid on it, where
//   PyTorch's in-place storage growth would carry them along). A sharded
//   tensor never silently becomes unified storage. Shape admissibility
//   beyond divisibility (whole sticks, one divided device dim) is the
//   compiler's check, which fails closed at compile time.
// - set_ of sharded storage is allowed only onto the storage's exact
//   recorded geometry: offset 0, sizes == global_shape, contiguous
//   strides (an omitted stride means contiguous), and the recorded dtype.
//   Anything else fails closed, as does
//   setting non-sharded storage onto a sharded tensor (a silent
//   conversion to unified storage).
//
// The shard table, not chunk position in some composite, defines shard
// identity: shard i backs core i. Nothing may treat sharded storage as
// one linear pointer or embed live addresses in compiled artifacts.
struct ShardedStorageInfo {
  int64_t shard_dim = 0;
  uint32_t num_shards = 0;
  // Per shard, indexed by shard ordinal.
  std::vector<int64_t> shard_offsets;        // logical offset along shard_dim
  std::vector<int64_t> shard_extents;        // logical extent along shard_dim
  std::vector<uint64_t> shard_device_bytes;  // device-layout bytes (0 if empty)
  std::vector<uint64_t> shard_alloc_bytes;   // allocated chunk bytes
  std::vector<uint64_t> shard_valid_bytes;   // logical element bytes
  // Shape and dtype the storage was allocated for; the copy path checks
  // tensor metadata against them. Filled in by spyre_empty_sharded; the
  // dtype default makes a future caller that forgets to set it fail the
  // copy check instead of reading an indeterminate value.
  std::vector<int64_t> global_shape;
  c10::ScalarType dtype = c10::ScalarType::Undefined;

  // Device bytes of the largest shard allocation (the common value when
  // shards are equal).
  uint64_t max_alloc_bytes() const {
    uint64_t largest = 0;
    for (uint64_t bytes : shard_alloc_bytes) {
      if (bytes > largest) largest = bytes;
    }
    return largest;
  }
};

struct SharedOwnerCtx {
  // Non-sharded storage: the owning allocation. Sharded storage: a non-owning
  // whole-storage view over the shards' chunks (hand-built, so its destructor
  // never frees); the owning per-shard allocations live in shard_addrs.
  flex::CompositeAddress composite_addr;
  // Sharded storage only: one owning plain allocation per shard, indexed by
  // shard ordinal (shard i backs core i). Empty for non-sharded storage.
  std::vector<flex::CompositeAddress> shard_addrs;
  signed char device_id;
  flex::MemoryType memory_type;
  // Set only for sharded storage.
  std::optional<ShardedStorageInfo> sharding;
  // Declared Replicate() placement: ordinary unified storage (one copy that
  // every core reads) that the user asked to be treated as replicated. A
  // placement tag only; it changes neither the layout nor the addressing, and
  // it is never set together with `sharding`.
  bool replicated = false;
  // Set only on the SharedOwnerCtx embedded in a ShardViewCtx: points back
  // at the enclosing view so the view's DataPtr deleter can free it.
  ShardViewCtx* shard_view = nullptr;

  SharedOwnerCtx(flex::CompositeAddress addr, signed char dev_id,
                 flex::MemoryType mem_type)
      : composite_addr(std::move(addr)),
        device_id(dev_id),
        memory_type(mem_type) {}
};

// A custom allocator for our custom device, which returns a handle to the
// allocated memory, not the actual pointer.
struct SpyreAllocator final : public c10::DeviceAllocator {
 private:
  SpyreAllocator();
  static c10::CachingDeviceAllocator::DeviceStats stats_;
  static c10::CachingDeviceAllocator::StatTypes
      stat_types;  // {AGGREGATE, SMALL_POOL, LARGE_POOL}
  static std::mutex stats_mutex_;

  static std::shared_ptr<flex::FlexAllocator> getFlexAllocator();

  // Memory pressure callback for FlexAllocator
  // Invoked when allocator exhausts all regions
  // Releases mutex, triggers Python GC, re-acquires mutex
  static void memoryPressureCallback(std::unique_lock<std::mutex>& lock);

 public:
  static SpyreAllocator& instance();
  bool initialized() override;

  void emptyCache(c10::MempoolId_t mempool_id) override;

  void recordStream(const c10::DataPtr& ptr, c10::Stream stream) override;

  c10::CachingDeviceAllocator::DeviceStats getDeviceStats(
      c10::DeviceIndex device) override;

  std::pair<size_t, size_t> getMemoryInfo(c10::DeviceIndex device) override;

  void resetAccumulatedStats(c10::DeviceIndex device) override;

  void resetPeakStats(c10::DeviceIndex device) override;

  void recordAlloc(size_t nbytes, void* data, int device,
                   flex::MemoryType memory_type);

  void recordRelease(size_t nbytes, void* data, int device,
                     flex::MemoryType memory_type);

  c10::DataPtr allocate(size_t nbytes) override;

  c10::DataPtr allocate(size_t nbytes,
                        const flex::AllocationDirective& directive);

  // Allocate sharded storage: one plain allocation per shard, sized by
  // info.shard_alloc_bytes, shard i bound to Flex memory domain
  // i % num_memory_domains, tagged with the sharding record. The returned
  // DataPtr owns them through a SharedOwnerCtx.
  static c10::DataPtr allocateShardedStorage(const ShardedStorageInfo& info);

  static void ReportAndDelete(void* ctx_void);

  c10::DeleterFnPtr raw_deleter() const override;

  void copy_data(void* dest, const void* src, std::size_t count) const final;

  uint64_t compositeAddressToDeviceAddress(
      const flex::CompositeAddress& addr) const;
};

}  // namespace spyre
