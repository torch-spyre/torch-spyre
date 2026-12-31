/*
 * Copyright 2026 The Torch-Spyre Authors.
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

// What a compiled graph baked in about a Spyre input beyond the sizes and
// strides TENSOR_MATCH compares: its SpyreTensorLayout, storage offset
// (#3770), sharding or Replicate() placement and dynamic= reservation.
// Dynamo evaluates the guard for every guarded Spyre tensor, weights
// included, on every call of a compiled function, so the guard manager calls
// this object directly: no Python code runs.

#include "layout_guard.h"

#include <ATen/ATen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

#include "module.h"
#include "spyre_allocator.h"
#include "spyre_mem.h"
#include "spyre_tensor_impl.h"

namespace spyre {
namespace {

// _sharding_key's tuple: ("replicate", 1) for a Replicate()-tagged tensor,
// which is never sharded, else the shard dim, shard count and per-shard
// geometry (logical extents, device byte lengths and logical valid byte
// lengths), so uneven shardings are distinguished too.
struct ShardingKey {
  // num_shards is 8 or 16; fixed arrays keep the hot guard path allocation
  // free.
  static constexpr size_t kMaxShards = 16;
  bool replicated = false;
  int64_t shard_dim = 0;
  uint32_t num_shards = 0;
  std::array<int64_t, kMaxShards> shard_extents{};
  std::array<uint64_t, kMaxShards> shard_device_bytes{};
  std::array<uint64_t, kMaxShards> shard_valid_bytes{};
  bool operator==(const ShardingKey&) const = default;
};

using ReservedDims = std::optional<std::map<int64_t, ReservedDimInfo>>;

const SpyreTensorImpl* spyre_impl(const at::Tensor& tensor) {
  if (!tensor.is_privateuseone()) {
    return nullptr;
  }
  return dynamic_cast<const SpyreTensorImpl*>(tensor.unsafeGetTensorImpl());
}

std::optional<ShardingKey> sharding_key(const at::Tensor& tensor) {
  if (spyre_is_replicated(tensor)) {
    return ShardingKey{.replicated = true};
  }
  if (!spyre_is_sharded(tensor)) {
    return std::nullopt;
  }
  const auto* ctx = static_cast<const SharedOwnerCtx*>(
      tensor.storage().data_ptr().get_context());
  const auto& info = *ctx->sharding;
  ShardingKey key;
  key.shard_dim = info.shard_dim;
  key.num_shards = info.num_shards;
  TORCH_CHECK(info.shard_extents.size() <= ShardingKey::kMaxShards &&
                  info.shard_extents.size() == info.shard_device_bytes.size() &&
                  info.shard_extents.size() == info.shard_valid_bytes.size(),
              "malformed sharded storage geometry");
  for (size_t i = 0; i < info.shard_extents.size(); ++i) {
    key.shard_extents[i] = info.shard_extents[i];
    key.shard_device_bytes[i] = info.shard_device_bytes[i];
    key.shard_valid_bytes[i] = info.shard_valid_bytes[i];
  }
  return key;
}

class LayoutGuard {
 public:
  // None for a tensor not on Spyre. A Spyre tensor without a SpyreTensorLayout,
  // a fake one included, raises as get_spyre_tensor_layout does.
  static std::optional<LayoutGuard> of(const at::Tensor& tensor) {
    if (!tensor.is_privateuseone()) {
      return std::nullopt;
    }
    return LayoutGuard(get_spyre_tensor_layout(tensor), tensor.storage_offset(),
                       sharding_key(tensor), get_reserved_dims(tensor));
  }

  // A tensor that is not on Spyre passes: TENSOR_MATCH already compares the
  // device.
  bool operator()(const at::Tensor& tensor) const {
    if (!tensor.is_privateuseone()) {
      return true;
    }
    const SpyreTensorImpl* impl = spyre_impl(tensor);
    return impl != nullptr && impl->spyre_layout == layout_ &&
           tensor.storage_offset() == storage_offset_ &&
           sharding_key(tensor) == sharding_ && same_reservation(*impl);
  }

  // The text the Python lambda's verbose code part used to carry.
  std::string repr() const {
    std::ostringstream out;
    out << layout_.toString() << " and storage_offset == " << storage_offset_
        << " and sharding == ";
    if (sharding_.has_value() && sharding_->replicated) {
      out << "('replicate', 1)";
    } else if (sharding_.has_value()) {
      const size_t n = sharding_->num_shards;
      out << "(" << sharding_->shard_dim << ", " << sharding_->num_shards
          << ", extents=[";
      for (size_t i = 0; i < n; ++i) {
        if (i) out << ", ";
        out << sharding_->shard_extents[i];
      }
      out << "], device_bytes=[";
      for (size_t i = 0; i < n; ++i) {
        if (i) out << ", ";
        out << sharding_->shard_device_bytes[i];
      }
      out << "], valid_bytes=[";
      for (size_t i = 0; i < n; ++i) {
        if (i) out << ", ";
        out << sharding_->shard_valid_bytes[i];
      }
      out << "])";
    } else {
      out << "None";
    }
    out << " and reserved_dims == ";
    if (reserved_.has_value()) {
      const char* sep = "";
      out << "(";
      for (const auto& [dim, info] : *reserved_) {
        out << sep << "(" << dim << ", " << info.min << ", " << info.max << ", "
            << info.granularity << ")";
        sep = ", ";
      }
      out << ")";
    } else {
      out << "None";
    }
    return out.str();
  }

 private:
  LayoutGuard(SpyreTensorLayout layout, int64_t storage_offset,
              std::optional<ShardingKey> sharding, ReservedDims reserved)
      : layout_(std::move(layout)),
        storage_offset_(storage_offset),
        sharding_(sharding),
        reserved_(std::move(reserved)) {}

  // get_reserved_dims's verdict without its copy of the map.
  bool same_reservation(const SpyreTensorImpl& impl) const {
    if (!impl.has_intact_reservation()) {
      return !reserved_.has_value();
    }
    return reserved_.has_value() && impl.reserved_dims == *reserved_;
  }

  SpyreTensorLayout layout_;
  int64_t storage_offset_;
  std::optional<ShardingKey> sharding_;
  ReservedDims reserved_;
};

}  // namespace

void register_layout_guard(pybind11::module_& m) {
  pybind11::class_<LayoutGuard>(m, "_SpyreLayoutGuard")
      .def("__call__", &LayoutGuard::operator(), pybind11::arg("tensor"))
      .def("__repr__", &LayoutGuard::repr);
  m.def("_spyre_layout_guard", &LayoutGuard::of, pybind11::arg("tensor"),
        "The layout, storage offset, sharding and dynamic= reservation of a "
        "Spyre tensor, as a callable that is True for a tensor that matches "
        "them (or is not on Spyre). None for a tensor not on Spyre; raises "
        "for a Spyre tensor without a SpyreTensorLayout, a fake one included.");
}

}  // namespace spyre
