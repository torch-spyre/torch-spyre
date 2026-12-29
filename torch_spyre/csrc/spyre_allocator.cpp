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
#include "spyre_allocator.h"

#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "core_domain_map.h"
#include "logging.h"
#include "module.h"
#include "spyre_mem.h"
#include "spyre_tensor_impl.h"

namespace spyre {

SpyreAllocator::SpyreAllocator() {
  // Callback registration is deferred until first allocation
  // to avoid accessing RuntimeContext during static initialization
}

c10::CachingDeviceAllocator::DeviceStats SpyreAllocator::stats_;
c10::CachingDeviceAllocator::StatTypes SpyreAllocator::stat_types = {
    true, false, false};  // {AGGREGATE, SMALL_POOL, LARGE_POOL}
std::mutex SpyreAllocator::stats_mutex_;

std::shared_ptr<flex::FlexAllocator> SpyreAllocator::getFlexAllocator() {
  // FlexAllocator is owned by RuntimeContext (one per device per process).
  // RuntimeContext::getAllocator() returns shared_ptr<FlexAllocator>;
  auto flex_alloc = flex::RuntimeContext::getInstance()->getAllocator();

  // Register memory pressure callback on first access (lazy initialization)
  static std::once_flag callback_registered;
  std::call_once(callback_registered, [&flex_alloc]() {
    if (flex_alloc) {
      flex_alloc->registerMemoryPressureCallback(
          &SpyreAllocator::memoryPressureCallback);
      SPYRE_RUNTIME_DEBUG()
          << "(getFlexAllocator) registered memory pressure callback with "
             "FlexAllocator";
    }
  });

  return flex_alloc;
}

SpyreAllocator& SpyreAllocator::instance() {
  static SpyreAllocator allocator;
  return allocator;
}

bool SpyreAllocator::initialized() {
  return true;
}

void SpyreAllocator::emptyCache(c10::MempoolId_t mempool_id) {}

void SpyreAllocator::recordStream(const c10::DataPtr& ptr, c10::Stream stream) {
}

c10::CachingDeviceAllocator::DeviceStats SpyreAllocator::getDeviceStats(
    c10::DeviceIndex device) {
  std::lock_guard<std::mutex> lock(stats_mutex_);
  return stats_;
}

std::pair<size_t, size_t> SpyreAllocator::getMemoryInfo(
    c10::DeviceIndex device) {
  int64_t active_device_id =
      flex::RuntimeContext::getInstance()->getDeviceIndex();
  TORCH_CHECK(static_cast<int64_t>(device) == active_device_id,
              "SpyreAllocator::getMemoryInfo: requested device index ", device,
              " does not match the active device (", active_device_id, ")");
  auto flex_alloc = getFlexAllocator();
  flex::MemoryStats mem_stats =
      flex_alloc->getMemoryStats(flex::MemoryType::Tensor);
  return {mem_stats.free_bytes, mem_stats.total_bytes};
}

void SpyreAllocator::resetAccumulatedStats(c10::DeviceIndex device) {
  std::lock_guard<std::mutex> lock(stats_mutex_);
  c10::CachingAllocator::for_each_selected_stat_type(
      stat_types, [&](size_t stat_type) {
        stats_.allocated_bytes[stat_type].reset_accumulated();
        stats_.reserved_bytes[stat_type].reset_accumulated();
        stats_.allocation[stat_type].reset_accumulated();
      });
}

void SpyreAllocator::resetPeakStats(c10::DeviceIndex device) {
  std::lock_guard<std::mutex> lock(stats_mutex_);
  c10::CachingAllocator::for_each_selected_stat_type(
      stat_types, [&](size_t stat_type) {
        stats_.allocated_bytes[stat_type].reset_peak();
        stats_.reserved_bytes[stat_type].reset_peak();
        stats_.allocation[stat_type].reset_peak();
      });
}

void SpyreAllocator::recordAlloc(size_t nbytes, void* data, int device_id,
                                 flex::MemoryType memory_type) {
  // User-visible accounting (stats and profiler) is Tensor-only.
  // Program and other non-Tensor allocations must not appear in user-visible
  // memory stats: on release the CompositeAddress has already been moved out,
  // so nbytes would be 0 and would leave an unmatched +N in the profiler.
  if (memory_type != flex::MemoryType::Tensor) {
    return;
  }
  int64_t total_allocated;
  int64_t total_reserved;
  {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    c10::CachingAllocator::for_each_selected_stat_type(
        stat_types, [&](size_t stat_type) {
          stats_.allocation[stat_type].increase(1);
          stats_.allocated_bytes[stat_type].increase(nbytes);
          stats_.reserved_bytes[stat_type].increase(nbytes);
        });
    total_allocated = stats_
                          .allocated_bytes[static_cast<size_t>(
                              c10::CachingAllocator::StatType::AGGREGATE)]
                          .current;
    total_reserved = stats_
                         .reserved_bytes[static_cast<size_t>(
                             c10::CachingAllocator::StatType::AGGREGATE)]
                         .current;
  }
  c10::Device curr_device =
      c10::Device(c10::DeviceType::PrivateUse1, device_id);
  c10::reportMemoryUsageToProfiler(data,
                                   nbytes,           // alloc_size
                                   total_allocated,  // total_allocated
                                   total_reserved,   // total_reserved
                                   curr_device);
}

void SpyreAllocator::recordRelease(size_t nbytes, void* data, int device_id,
                                   flex::MemoryType memory_type) {
  // User-visible accounting (stats and profiler) is Tensor-only.
  // Program and other non-Tensor allocations must not appear in user-visible
  // memory stats: on release the CompositeAddress has already been moved out,
  // so nbytes would be 0 and would leave an unmatched +N in the profiler.
  if (memory_type != flex::MemoryType::Tensor) {
    return;
  }
  int64_t total_allocated;
  int64_t total_reserved;
  {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    c10::CachingAllocator::for_each_selected_stat_type(
        stat_types, [&](size_t stat_type) {
          stats_.allocation[stat_type].decrease(1);
          stats_.allocated_bytes[stat_type].decrease(nbytes);
          stats_.reserved_bytes[stat_type].decrease(nbytes);
        });
    total_allocated = stats_
                          .allocated_bytes[static_cast<size_t>(
                              c10::CachingAllocator::StatType::AGGREGATE)]
                          .current;
    total_reserved = stats_
                         .reserved_bytes[static_cast<size_t>(
                             c10::CachingAllocator::StatType::AGGREGATE)]
                         .current;
  }
  c10::Device curr_device =
      c10::Device(c10::DeviceType::PrivateUse1, device_id);
  c10::reportMemoryUsageToProfiler(data,
                                   -static_cast<int64_t>(nbytes),  // alloc_size
                                   total_allocated,  // total_allocated
                                   total_reserved,   // total_reserved
                                   curr_device);
}

c10::DataPtr SpyreAllocator::allocate(size_t nbytes) {
  flex::AllocationDirective directive(flex::PlacementPolicy::Bind, {0},
                                      std::nullopt, flex::MemoryType::Tensor);
  return SpyreAllocator::allocate(nbytes, directive);
}

c10::DataPtr SpyreAllocator::allocate(
    size_t nbytes, const flex::AllocationDirective& directive) {
  c10::Device curr_device =
      c10::impl::getDeviceGuardImpl(c10::DeviceType::PrivateUse1)->getDevice();

  auto device_id = curr_device.index();

  SPYRE_RUNTIME_DEBUG() << "allocating " << nbytes << " (bytes) on Spyre"
                        << curr_device;
  if (nbytes == 0) {
    return {nullptr, nullptr, &ReportAndDelete, curr_device};
  }
  // Get shared_ptr to keep FlexAllocator alive during operations
  auto flex_alloc = getFlexAllocator();

  // Allocate first-class raw storage via CompositeAddress.
  flex::CompositeAddress composite_addr =
      flex_alloc->allocate(nbytes, directive);

  SPYRE_RUNTIME_DEBUG() << "allocated " << composite_addr;
  // FlexAllocator rounds up to DEVICE_ALIGNMENT (128 bytes), so the actual
  // allocation may be larger than the requested nbytes. Use total_size() for
  // accurate memory profiling.
  size_t actual_nbytes = composite_addr.total_size();

  auto* ctx = new SharedOwnerCtx(std::move(composite_addr), device_id,
                                 directive.memory_type);
  void* ctx_void = static_cast<void*>(ctx);

  // Use the SharedOwnerCtx pointer as the unique data handle for c10::DataPtr.
  // This pointer is never dereferenced — it serves only as a unique token for
  // memory profiling (recordAlloc/recordRelease).
  void* data_void = static_cast<void*>(ctx);
  recordAlloc(actual_nbytes, data_void, device_id, directive.memory_type);

  auto data_ptr_result =
      at::DataPtr(data_void, ctx_void, &ReportAndDelete, curr_device);

  return data_ptr_result;
}

namespace {

// One plain single-chunk allocation of entry_device_bytes per entry, entry i
// bound to Flex memory domain domain_of(i). The table behind sharded storage
// (one entry per shard) and localized replica storage (one entry per copy).
std::vector<flex::CompositeAddress> allocatePlainTable(
    const std::shared_ptr<flex::FlexAllocator>& flex_alloc,
    uint64_t entry_device_bytes, uint32_t count,
    const std::function<uint32_t(uint32_t)>& domain_of, const char* what) {
  std::vector<flex::CompositeAddress> entries;
  entries.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    flex::AllocationDirective directive(flex::PlacementPolicy::Bind,
                                        {domain_of(i)}, std::nullopt,
                                        flex::MemoryType::Tensor);
    flex::CompositeAddress entry = flex_alloc->allocate(
        static_cast<size_t>(entry_device_bytes), directive);
    TORCH_CHECK(entry.num_chunks() == 1, "plain per-", what, " allocation ", i,
                " is not single-chunk");
    TORCH_CHECK(entry.chunks()[0].size == entry_device_bytes, "plain per-",
                what, " allocation ", i, " covers ", entry.chunks()[0].size,
                " bytes, expected ", entry_device_bytes);
    entries.push_back(std::move(entry));
  }
  return entries;
}

// Backing for sharded storage on plain Flex (no allocator-side sharding API):
// one ordinary allocation per shard, indexed by shard ordinal. The shard table
// is torch-spyre-owned — shard i backs core i — and each shard names its Flex
// memory domain explicitly: shard i is bound to core i's home domain from the
// core-to-domain map (core_domain_map.h), folded onto the domains Flex has. On
// native 1p5 that is the domain the hardware lists the core in; under
// emulation (4 synthetic domains) and on a VF (1) several logical domains
// share one Flex domain, which still spreads the shards so the per-domain
// region bookkeeping, multi-chunk scheduler, and DMA paths are exercised. The
// domain is an allocation-time fact only — it enters no guard, cache key, or
// kernel, and the region/segment/offset placement within the domain remains
// the Flex allocator's choice. Device sizes are stick-multiples, so each
// shard's chunk is exactly shard_device_bytes.
std::vector<flex::CompositeAddress> allocateShardTable(
    const std::shared_ptr<flex::FlexAllocator>& flex_alloc,
    uint64_t shard_device_bytes, uint32_t logical_chunks) {
  const uint32_t num_domains =
      static_cast<uint32_t>(flex_alloc->topology().numDomains());
  const CoreDomainMap map = core_domain_map(logical_chunks);
  return allocatePlainTable(
      flex_alloc, shard_device_bytes, logical_chunks,
      [&map, num_domains](uint32_t i) {
        return flex_domain(map.core_to_domain[i], num_domains);
      },
      "shard");
}

// Non-owning whole-storage view over the shard table's chunks, in shard order.
// Hand-built, so its destructor never frees; the shard table owns the memory.
flex::CompositeAddress wholeStorageView(
    const std::vector<flex::CompositeAddress>& shards) {
  std::vector<flex::Chunk> chunks;
  chunks.reserve(shards.size());
  for (const auto& shard : shards) {
    chunks.push_back(shard.chunks()[0]);
  }
  return flex::CompositeAddress(chunks);
}

}  // namespace

c10::DataPtr SpyreAllocator::allocateShardedStorage(
    int64_t shard_dim, uint32_t logical_chunks, uint64_t shard_device_bytes) {
  TORCH_CHECK(shard_device_bytes != 0,
              "sharded storage requires nonzero shard bytes");
  TORCH_CHECK(is_supported_shard_count(logical_chunks),
              "sharded storage supports 8 or 16 shards, got ", logical_chunks);
  TORCH_CHECK(shard_device_bytes % 128 == 0,
              "sharded storage requires device-aligned shard bytes, got ",
              shard_device_bytes);
  TORCH_CHECK(
      shard_device_bytes <= std::numeric_limits<size_t>::max() / logical_chunks,
      "sharded storage size overflows");

  c10::Device curr_device =
      c10::impl::getDeviceGuardImpl(c10::DeviceType::PrivateUse1)->getDevice();
  auto flex_alloc = getFlexAllocator();
  TORCH_CHECK(flex_alloc != nullptr, "Flex allocator is not available");

  // Each shard is its own aligned plain allocation; shard i backs core i by
  // the torch-spyre-owned shard table (Flex places it within the named
  // domain — see allocateShardTable).
  std::vector<flex::CompositeAddress> shards =
      allocateShardTable(flex_alloc, shard_device_bytes, logical_chunks);

  const size_t actual_nbytes =
      static_cast<size_t>(shard_device_bytes) * logical_chunks;
  auto device_id = curr_device.index();
  auto* ctx = new SharedOwnerCtx(wholeStorageView(shards), device_id,
                                 flex::MemoryType::Tensor);
  ctx->shard_addrs = std::move(shards);
  ctx->sharding =
      ShardedStorageInfo{shard_dim, logical_chunks, shard_device_bytes};
  void* ctx_void = static_cast<void*>(ctx);
  SpyreAllocator::instance().recordAlloc(actual_nbytes, ctx_void, device_id,
                                         flex::MemoryType::Tensor);
  return c10::DataPtr(ctx_void, ctx_void, &ReportAndDelete, curr_device);
}

c10::DataPtr SpyreAllocator::allocateReplicatedStorage(
    ReplicaLocality locality, uint32_t num_cores, uint64_t copy_device_bytes) {
  TORCH_CHECK(locality != ReplicaLocality::kUnified,
              "unified replicas are ordinary unified storage");
  TORCH_CHECK(is_supported_shard_count(num_cores),
              "localized replicas are read by 8 or 16 cores, got ", num_cores);
  TORCH_CHECK(copy_device_bytes != 0 && copy_device_bytes % 128 == 0,
              "replica copies need nonzero device-aligned bytes, got ",
              copy_device_bytes);

  c10::Device curr_device =
      c10::impl::getDeviceGuardImpl(c10::DeviceType::PrivateUse1)->getDevice();
  auto flex_alloc = getFlexAllocator();
  TORCH_CHECK(flex_alloc != nullptr, "Flex allocator is not available");
  const uint32_t num_domains =
      static_cast<uint32_t>(flex_alloc->topology().numDomains());
  TORCH_CHECK(num_domains > 0, "Flex topology has no memory domains");

  // Which copy each core reads, and which logical domain each copy lives in,
  // from the core-to-domain map: a core reads a copy in its own home domain,
  // the domain its shard is placed in (allocateShardTable). kCore keeps one
  // copy per core, copy c in core c's home domain. kHbmGroup keeps one copy
  // per home domain (so every copy has a reader), copy j in the j-th of them;
  // domains that are no active core's home get none (cores 0-7 of 1p5 only
  // touch domains 0-3).
  const CoreDomainMap map = core_domain_map(num_cores);
  const bool per_core = locality == ReplicaLocality::kCore;
  const uint32_t num_copies =
      per_core ? num_cores : static_cast<uint32_t>(map.domains.size());
  TORCH_CHECK(
      copy_device_bytes <= std::numeric_limits<size_t>::max() / num_copies,
      "replica storage size overflows");
  std::vector<uint32_t> core_to_replica(num_cores);
  for (uint32_t c = 0; c < num_cores; ++c) {
    core_to_replica[c] = per_core ? c : map.core_to_group[c];
  }
  std::vector<flex::CompositeAddress> copies = allocatePlainTable(
      flex_alloc, copy_device_bytes, num_copies,
      [&map, per_core, num_domains](uint32_t k) {
        return flex_domain(per_core ? map.core_to_domain[k] : map.domains[k],
                           num_domains);
      },
      "replica");

  const size_t actual_nbytes =
      static_cast<size_t>(copy_device_bytes) * num_copies;
  auto device_id = curr_device.index();
  // composite_addr: a non-owning view of copy 0 (hand-built, so its
  // destructor never frees); the copies are owned by replica_addrs.
  auto* ctx = new SharedOwnerCtx(flex::CompositeAddress(copies[0].chunks()[0]),
                                 device_id, flex::MemoryType::Tensor);
  ctx->replica_addrs = std::move(copies);
  ReplicatedStorageInfo info;
  info.locality = locality;
  info.num_copies = num_copies;
  info.copy_device_bytes = copy_device_bytes;
  info.core_to_replica = std::move(core_to_replica);
  ctx->replication = std::move(info);
  void* ctx_void = static_cast<void*>(ctx);
  SpyreAllocator::instance().recordAlloc(actual_nbytes, ctx_void, device_id,
                                         flex::MemoryType::Tensor);
  return c10::DataPtr(ctx_void, ctx_void, &ReportAndDelete, curr_device);
}

const char* replica_locality_name(ReplicaLocality locality) {
  switch (locality) {
    case ReplicaLocality::kUnified:
      return "unified";
    case ReplicaLocality::kHbmGroup:
      return "hbm_group";
    case ReplicaLocality::kCore:
      return "core";
  }
  TORCH_CHECK(false, "unknown replica locality ", static_cast<int>(locality));
  return "";  // unreachable
}

void SpyreAllocator::ReportAndDelete(void* ctx_void) {
  if (!ctx_void) {
    return;
  }
  auto* ctx = static_cast<SharedOwnerCtx*>(ctx_void);
  // What allocate*() recorded: a localized replica's composite_addr views
  // only copy 0, so count its copies instead.
  size_t nbytes = ctx->composite_addr.total_size();
  if (!ctx->replica_addrs.empty()) {
    nbytes = 0;
    for (const auto& copy : ctx->replica_addrs) nbytes += copy.total_size();
  }

  SpyreAllocator::instance().recordRelease(nbytes, static_cast<void*>(ctx),
                                           ctx->device_id, ctx->memory_type);
  delete ctx;
}

// The raw deleter only gets passed the data ptr, no context, so
// it would not work right now. To implement this, we first need to
// create a runtime interface that can correctly free an allocation
// only based on the data ptr, without the allocation idx from the
// context
c10::DeleterFnPtr SpyreAllocator::raw_deleter() const {
  return nullptr;
}

void SpyreAllocator::copy_data(void* dest, const void* src,
                               std::size_t count) const {
  py::gil_scoped_acquire acquire;
  SPYRE_RUNTIME_DEBUG() << "called";
  // do nothing -- look into when this is called
  // spyre_copy_from(reinterpret_cast<spyre_ptr_t>(dest),
  // reinterpret_cast<spyre_ptr_t>(src));
}

uint64_t SpyreAllocator::compositeAddressToDeviceAddress(
    const flex::CompositeAddress& addr) const {
  return flex::compositeAddressToDeviceAddress(
      addr, getFlexAllocator()->getIdToRegionMap());
}

void SpyreAllocator::memoryPressureCallback(
    std::unique_lock<std::mutex>& lock) {
  // This callback is invoked by FlexAllocator while holding allocator_mutex
  // (via a unique_lock). We must:
  // 1. Release the allocator mutex
  // 2. Acquire the Python GIL
  // 3. Call PyGC_Collect()
  // 4. Release the GIL
  // 5. Re-acquire the allocator mutex
  //
  // Lock ordering: allocator_mutex -> (release) -> GIL -> (release) ->
  // allocator_mutex. This prevents deadlock with Python threads that hold GIL
  // before calling allocate().
  //
  // Exception safety: the caller holds a unique_lock whose destructor will
  // handle the mutex correctly if this callback throws, so no catch-to-relock
  // pattern is needed here.

  SPYRE_RUNTIME_DEBUG() << "releasing allocator mutex";

  // Step 1: Release allocator mutex
  lock.unlock();

  // Step 2: Acquire Python GIL
  // PyGILState_Ensure() is safe to call from any thread, even if the thread
  // was not created by Python. It returns the previous GIL state.
  SPYRE_RUNTIME_DEBUG() << "acquiring Python GIL for garbage collection";
  PyGILState_STATE gstate = PyGILState_Ensure();

  // Step 3: Trigger Python garbage collection
  // PyGC_Collect() runs a full collection cycle and returns the number of
  // unreachable objects found (or -1 on error)
  SPYRE_RUNTIME_DEBUG() << "calling PyGC_Collect()";
  Py_ssize_t collected = PyGC_Collect();

  if (collected >= 0) {
    SPYRE_RUNTIME_DEBUG() << "PyGC_Collect() completed, collected " << collected
                          << " objects";
  } else {
    SPYRE_RUNTIME_DEBUG() << "PyGC_Collect() returned error";
  }

  // Step 4: Release Python GIL
  SPYRE_RUNTIME_DEBUG() << "releasing Python GIL";
  PyGILState_Release(gstate);

  // Step 5: Re-acquire allocator mutex before returning to FlexAllocator
  SPYRE_RUNTIME_DEBUG() << "re-acquiring allocator mutex";
  lock.lock();
  SPYRE_RUNTIME_DEBUG() << "memory pressure callback complete";
}

// Register our custom allocator
REGISTER_ALLOCATOR(c10::DeviceType::PrivateUse1, &SpyreAllocator::instance());

}  // namespace spyre
