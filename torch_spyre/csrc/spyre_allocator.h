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

// The core counts sharded and localized-replica storage is allocated for.
// Mirrors SUPPORTED_SHARD_COUNTS in torch_spyre/sharding.py: change both.
inline bool is_supported_shard_count(int64_t count) {
  return count == 8 || count == 16;
}

// Defined in spyre_mem.cpp: a single-shard view whose DataPtr context is the
// SharedOwnerCtx below. Forward-declared so the ctx can point back at it.
struct ShardViewCtx;

// Sharding of a tensor's storage: shard i (the i-th equal slice along
// shard_dim) lives in that shard's own allocation, encoded in the
// shard-local device layout (shard_device_bytes). Address-free.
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
//   conversion to unified storage). Localized replicated storage follows
//   the same rule against ReplicatedStorageInfo (offset 0, global_shape,
//   contiguous strides, dtype); a replicated tensor set onto other storage,
//   or a sharded tensor set onto replicated storage, fails closed too.
//
// The shard table, not chunk position in some composite, defines shard
// identity: shard i backs core i. Nothing may treat sharded storage as
// one linear pointer or embed live addresses in compiled artifacts.
struct ShardedStorageInfo {
  int64_t shard_dim;
  uint32_t num_shards;
  uint64_t shard_device_bytes;
  // Shape and dtype the storage was allocated for; the copy path checks
  // tensor metadata against them. Filled in by spyre_empty_sharded; the
  // dtype default makes a future caller that forgets to set it fail the
  // copy check instead of reading an indeterminate value.
  std::vector<int64_t> global_shape;
  c10::ScalarType dtype = c10::ScalarType::Undefined;
};

// Where the copies of a Replicate() tensor live. Values match the Python
// ReplicaLocality strings returned by _spyre_replication_info.
enum class ReplicaLocality : uint8_t {
  kUnified = 0,   // one copy that every core reads (ordinary unified storage)
  kHbmGroup = 1,  // one copy per home memory domain of the active cores
  kCore = 2,      // one copy per core
};

// Replicate() placement of a tensor's storage. Address-free. A unified
// replica is ordinary unified storage: one copy, no core map, any core count.
struct ReplicatedStorageInfo {
  ReplicaLocality locality = ReplicaLocality::kUnified;
  uint32_t num_copies = 1;
  // Device bytes of one copy: the default layout of global_shape.
  uint64_t copy_device_bytes = 0;
  // Localized replicas only: core c reads copy core_to_replica[c]. Empty for
  // kUnified.
  std::vector<uint32_t> core_to_replica;
  std::vector<int64_t> global_shape;
  c10::ScalarType dtype = c10::ScalarType::Undefined;
};

const char* replica_locality_name(ReplicaLocality locality);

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
  // Localized replicas only (kHbmGroup, kCore): one owning plain allocation
  // per copy, indexed by replica ordinal. Empty otherwise. composite_addr is
  // then a non-owning single-chunk view of copy 0, so every unified read
  // path sees one whole, correct tensor.
  std::vector<flex::CompositeAddress> replica_addrs;
  // Declared Replicate() placement, the record the placement receipt is
  // built from. Never set together with `sharding`. A kUnified replica is
  // ordinary unified storage that the user asked to be treated as
  // replicated: the record changes neither its layout nor its addressing.
  std::optional<ReplicatedStorageInfo> replication;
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

  // Allocate sharded storage: num_shards plain per-shard allocations of
  // shard_device_bytes, shard i bound to core i's home domain from the
  // core-to-domain map (core_domain_map.h), tagged with the sharding record.
  // The returned DataPtr owns them through a SharedOwnerCtx.
  static c10::DataPtr allocateShardedStorage(int64_t shard_dim,
                                             uint32_t logical_chunks,
                                             uint64_t shard_device_bytes);

  // Allocate localized replica storage: one plain allocation of
  // copy_device_bytes per copy, tagged with the replication record. kCore
  // keeps num_cores copies, copy c bound to core c's home domain (the domain
  // of shard c); kHbmGroup keeps one copy per home domain, copy j bound to
  // the j-th of them, and core c reads the copy in its own home domain. Home
  // domains come from the core-to-domain map (core_domain_map.h). The
  // returned DataPtr owns the copies through a SharedOwnerCtx.
  static c10::DataPtr allocateReplicatedStorage(ReplicaLocality locality,
                                                uint32_t num_cores,
                                                uint64_t copy_device_bytes);

  static void ReportAndDelete(void* ctx_void);

  c10::DeleterFnPtr raw_deleter() const override;

  void copy_data(void* dest, const void* src, std::size_t count) const final;

  uint64_t compositeAddressToDeviceAddress(
      const flex::CompositeAddress& addr) const;
};

}  // namespace spyre
