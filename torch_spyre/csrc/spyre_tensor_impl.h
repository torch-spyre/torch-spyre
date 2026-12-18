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
#include <c10/util/safe_numerics.h>
#include <util/sendefs/sendefs.h>

#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "spyre_storage_impl.h"

namespace spyre {

int64_t elems_per_stick(const deeptools::DataFormats& df);
std::vector<int32_t> generic_stick_dim_order(int32_t num_dims);
/* Describes how device coordinates are arranged in memory.
 * Certain on-device type conversions result in non-sequential device
 * coordinates and some stick reduction operations (e.g., exx2) result in
 * multiple values in the stick.
 */
// Explicit numeric values are assigned so that the integer encoding used by the
// SpyreTensorLayout pickle in module.cpp is stable regardless of source order.
// Never renumber an existing value; only append new ones with the next integer.
enum class ElementArrangement {
  STANDARD = 0,      // sequential element order (default)
  DL16_TO_FP32 = 1,  // non-sequential order produced by dl16->fp32 on-device
                     // conversions
  QFP8CH = 2,        // non-sequential order produced by on-device fp8 channel
                     // quantization (qfp8ch)
  EXX2 = 3,          // reduction mode: two values per stick (vs. one for
                     // standard reductions)
  FP32_TO_DL16 = 4,  // non-sequential order produced by fp32->dl16 on-device
                     // conversions
  QFP8WT = 5,        // 2D stick layout for FP8 weight tensors
};

/**
 * Per-dim bounds for a reserved (max-strided) dimension: the runtime-legal
 * range [min, max] and the step size (granularity) within it. Every legal
 * runtime size at that dim is a multiple of granularity, min <= size <= max.
 * granularity == 1 means "any size in [min, max]" (no step restriction).
 *
 * `max` is required to be a multiple of `granularity` (enforced in
 * spyre_empty_reserved); `min` is not, and is not symmetric with `max`
 * here. `min` is only a floor on which steps count as legal, not itself
 * a value anything needs to land on -- if `min` is not a multiple of
 * `granularity`, the smallest actually-legal runtime size is the next
 * multiple of `granularity` at or above `min`, not `min` itself.
 */
struct ReservedDimInfo {
  int64_t min;
  int64_t max;
  int64_t granularity;
  bool operator==(const ReservedDimInfo&) const = default;
};

inline std::string elementArrangementToString(ElementArrangement ea) {
  switch (ea) {
    case ElementArrangement::STANDARD:
      return "STANDARD";
    case ElementArrangement::DL16_TO_FP32:
      return "DL16_TO_FP32";
    case ElementArrangement::QFP8CH:
      return "QFP8CH";
    case ElementArrangement::QFP8WT:
      return "QFP8WT";
    case ElementArrangement::EXX2:
      return "EXX2";
    case ElementArrangement::FP32_TO_DL16:
      return "FP32_TO_DL16";
    default:
      DT_ERROR("Invalid ElementArrangement");
  }
}

// Explicit numeric values are assigned so that the integer encoding used by the
// SpyreTensorLayout pickle in module.cpp is stable regardless of source order.
enum class PADDING {
  UNINITIALIZED = 0,  // padding elements may hold any value
  CONSTANT = 1,       // every padding element holds padding_value
};

inline std::string paddingToString(PADDING p) {
  switch (p) {
    case PADDING::UNINITIALIZED:
      return "UNINITIALIZED";
    case PADDING::CONSTANT:
      return "CONSTANT";
    default:
      DT_ERROR("Invalid PADDING");
  }
}

class SpyreTensorLayout {
 public:
  /**
   * The on-device size array for the (Tiled) tensor.
   * The dimensions are in decreasing stride order with the stick dimension(s)
   * last.
   */
  std::vector<int64_t> device_size;

  /**
   * Record the mapping from device dimensions to host strides.
   * It has len(device_size) entries whose values are offsets in the host tensor
   * memory.
   */
  std::vector<int64_t> stride_map;

  deeptools::DataFormats device_dtype;

  ElementArrangement element_arrangement = ElementArrangement::STANDARD;

  /**
   * Maps groups of device dimensions to their valid (non-padded) element
   * count. This field maps disjoint ordered lists of device dimensions to
   * sizes.
   */
  std::map<std::vector<int64_t>, int64_t> valid_elements;

  /**
   * Whether every padding element holds one known value. A record only: it
   * describes the padding a kernel or a DMA left, for the padding analysis of
   * later graphs. A DMA that fills the padding from it must also handle the
   * element arrangement, which places the padding lanes.
   */
  PADDING padding = PADDING::UNINITIALIZED;

  /**
   * The value every padding element holds, when padding is
   * PADDING::CONSTANT; 0 otherwise. Stored as a value, not as device bytes,
   * so any device_dtype and element arrangement can record one (for example
   * an interleaved fp8 padding that is still one constant).
   */
  double padding_value = 0.0;

  SpyreTensorLayout() = default;
  ~SpyreTensorLayout() = default;

  /**
   * Construct a SpyreTensorLayout for the argument host_size with a row
   * major order of dimensions using the default device memory layout.
   * See docs/SpyreTensors.md for a precise definition of this layout.
   */
  SpyreTensorLayout(std::vector<int64_t> host_size, c10::ScalarType dtype) {
    init(host_size, dtype);
  }

  /**
   * Construct a SpyreTensorLayout for the argument host_size and host_strides
   * with the given order of dimensions in decreasing stride order
   * using the default device memory layout.
   * See docs/SpyreTensors.md for a precise definition of this layout.
   */
  SpyreTensorLayout(
      std::vector<int64_t> host_size, std::vector<int64_t> host_strides,
      c10::ScalarType dtype, std::vector<int32_t> dim_order,
      ElementArrangement element_arrangement = ElementArrangement::STANDARD) {
    init(host_size, host_strides, dtype, dim_order);
    this->element_arrangement = element_arrangement;
  }

  /**
   * Construct a SpyreTensorLayout with the specified device_size, stride_map,
   * and valid_elements. This constructor is intended for use only by the
   * compiler or the expert programmer. It enables complete control over the
   * device memory layout, but callers are responsible for ensuring that all
   * device layout invariants are satisfied. valid_elements is required so
   * callers supply accurate padding information; pass {} when the valid
   * extents are unknown. The host copy reads it to tell a padding dim from a
   * dim of data; a consumer must not treat {} as "every device element is
   * valid".
   */
  SpyreTensorLayout(
      std::vector<int64_t> device_size, std::vector<int64_t> stride_map,
      deeptools::DataFormats device_dtype,
      std::map<std::vector<int64_t>, int64_t> valid_elements,
      ElementArrangement element_arrangement = ElementArrangement::STANDARD)
      : device_size(device_size),
        stride_map(stride_map),
        device_dtype(device_dtype),
        element_arrangement(element_arrangement),
        valid_elements(std::move(valid_elements)) {
    normalize_stride_map();
    validate_shape();
  }

  /**
   * Normalize a legacy -1 ("synthetic") stride_map entry to 0 and reject
   * anything below -1. Every constructor taking a stride_map must call this.
   */
  void normalize_stride_map() {
    for (auto& s : stride_map) {
      TORCH_CHECK(s >= -1, "Invalid SpyreTensorLayout: stride_map entry ", s,
                  " is not a valid stride (must be >= -1)");
      if (s == -1) s = 0;
    }
  }

  /**
   * Reject a device layout that cannot describe any tensor: every device
   * dimension must be non-negative and stride_map must have one entry per
   * device dimension. Validating in the constructor means no producer can
   * hand such a layout downstream.
   *
   * A size-0 device dimension is deliberately accepted: it is how an empty
   * tensor is laid out (an empty host dim maps to a zero device extent, and a
   * zero-element host stick dim maps to zero sticks), and every consumer
   * already handles that geometry. The size-0 dim that reached
   * get_device_stride_infos and terminated the process with SIGFPE (issue
   * #3604) came from flooring an inexact stick rescale on a non-empty tensor;
   * rescale_stl_for_dtype now rejects that upstream of the constructor, and
   * get_device_stride_infos checks every divisor before use.
   *
   * stride_map entries are deliberately not range-checked here: -1 marks a
   * size-1 or sparse dimension and 0 a broadcast dimension, both legitimate.
   * Consistency between stride_map and the host strides is only knowable at
   * use time and is checked in get_device_stride_infos.
   *
   * valid_elements is validated here, too: keys are disjoint, strictly
   * increasing, in-range dimension tuples, and each count is between 0 and the
   * product of the group's device extents. This is vacuously true for {}.
   */
  void validate_shape() const {
    TORCH_CHECK(!device_size.empty(),
                "Invalid SpyreTensorLayout: device_size is empty");
    TORCH_CHECK(stride_map.size() == device_size.size(),
                "Invalid SpyreTensorLayout: stride_map has ", stride_map.size(),
                " entries for ", device_size.size(), " device dimensions");
    for (size_t i = 0; i < device_size.size(); i++) {
      TORCH_CHECK(device_size[i] >= 0,
                  "Invalid SpyreTensorLayout: device dimension ", i,
                  " has negative size ", device_size[i],
                  "; every device dimension must be non-negative (device_size=",
                  c10::ArrayRef<int64_t>(device_size), ")");
    }
    std::vector<uint8_t> seen(device_size.size());
    for (const auto& [device_dim_indices, element_count] : valid_elements) {
      TORCH_CHECK(!device_dim_indices.empty(),
                  "Invalid SpyreTensorLayout: valid_elements contains an empty "
                  "device dimension tuple");

      for (size_t i = 0; i + 1 < device_dim_indices.size(); ++i) {
        TORCH_CHECK(device_dim_indices[i] < device_dim_indices[i + 1],
                    "Invalid SpyreTensorLayout: valid_elements entry has key "
                    "that is not strictly increasing (key=",
                    c10::ArrayRef<int64_t>(device_dim_indices), ")");
      }

      int64_t device_space = 1;
      for (int64_t device_dim_index : device_dim_indices) {
        TORCH_CHECK(device_dim_index >= 0,
                    "Invalid SpyreTensorLayout: keys in valid_elements must "
                    "consist of nonnegative integers, but encountered ",
                    device_dim_index, " (the full key is ",
                    c10::ArrayRef<int64_t>(device_dim_indices), ")");
        TORCH_CHECK(
            device_dim_index < static_cast<int64_t>(device_size.size()),
            "Invalid SpyreTensorLayout: keys in valid_elements must "
            "consist of integers less than len(device_size) == ",
            device_size.size(), ", but encountered ", device_dim_index,
            " (the full key is ", c10::ArrayRef<int64_t>(device_dim_indices),
            " and device_size=", c10::ArrayRef<int64_t>(device_size), ")");

        TORCH_CHECK(seen[device_dim_index] == 0,
                    "Invalid SpyreTensorLayout: multiple keys in "
                    "valid_elements contain the device dimension index ",
                    device_dim_index);
        seen[device_dim_index] = 1;

        // On overflow the true product exceeds any int64 count, so saturate.
        if (c10::mul_overflows(device_space, device_size[device_dim_index],
                               &device_space)) {
          device_space = std::numeric_limits<int64_t>::max();
        }
      }

      TORCH_CHECK(element_count >= 0,
                  "Invalid SpyreTensorLayout: valid_elements' values must be "
                  "nonnegative integers, but found value ",
                  element_count);
      TORCH_CHECK(element_count <= device_space,
                  "Invalid SpyreTensorLayout: valid_elements[",
                  c10::ArrayRef<int64_t>(device_dim_indices),
                  "] = ", element_count, " exceeds the ", device_space,
                  " positions of those device dimensions (device_size=",
                  c10::ArrayRef<int64_t>(device_size), ")");
    }
  }

  /**
   * Return a copy of this layout with element_arrangement overridden.
   */
  SpyreTensorLayout with_element_arrangement(ElementArrangement ea) const {
    SpyreTensorLayout copy = *this;
    copy.element_arrangement = ea;
    return copy;
  }

  /**
   * Set padding to PADDING::CONSTANT and padding_value to value. Any
   * device_dtype and element arrangement is accepted. For SEN169_FP16 and
   * IEEE_FP32 value is rounded to device_dtype; other formats store it as
   * given.
   */
  void set_constant_padding(double value);

  /**
   * padding_value, or std::nullopt when padding is not PADDING::CONSTANT.
   */
  std::optional<double> constant_padding_value() const;

  /**
   * Reset padding to PADDING::UNINITIALIZED and clear padding_value.
   */
  void clear_padding() {
    padding = PADDING::UNINITIALIZED;
    padding_value = 0.0;
  }

  /**
   * Return a copy of this layout with the padding reset to UNINITIALIZED.
   *
   * For a tensor that aliases another's storage (a view or a detached
   * tensor): the runtime records padding on the tensor it writes, so an
   * alias's copy would go stale after a write through the other tensor.
   */
  SpyreTensorLayout without_padding() const {
    SpyreTensorLayout copy = *this;
    copy.clear_padding();
    return copy;
  }

  void init(std::vector<int64_t> host_size, c10::ScalarType dtype);

  void init(std::vector<int64_t> host_size, std::vector<int64_t> host_strides,
            c10::ScalarType dtype, std::vector<int32_t> dim_order);

  std::string toString() const;

  int64_t elems_per_stick() const {
    return spyre::elems_per_stick(this->device_dtype);
  }

  /**
   * Full equality, valid_elements included, matching std::hash below. An
   * unknown map ({}) does not equal a populated one: unknown extents are not
   * known to match. The padding state is not compared yet; see the TODO.
   */
  bool operator==(const SpyreTensorLayout& other) const {
    // TODO(mbayser): Compare padding and padding_value too (and update
    // std::hash to match). The Dynamo recompile guard in _monkey_patch.py
    // compares layouts with ==, so including the padding state makes a compiled
    // graph recompile whenever an input's recorded padding changes (for
    // example, after an in-place op clears it). That is correct, since the
    // padding analysis of the graph trusts the recorded padding of its inputs,
    // but the extra recompilations affect users and have to be introduced
    // carefully. Until then a graph compiled for one padding state can be
    // reused for another.
    return equals_ignoring_valid_elements(other) &&
           this->valid_elements == other.valid_elements;
    //     && this->padding == other.padding &&
    //     this->padding_value == other.padding_value;
  }

  /**
   * Equality of device geometry alone: device_size, stride_map, device_dtype
   * and element_arrangement, but neither valid_elements nor the padding
   * state. Use it where the question is where the elements are, not which of
   * them are meaningful or what the padding holds (for example, whether a
   * view can reuse its parent's DMA description).
   */
  bool equals_ignoring_valid_elements(const SpyreTensorLayout& other) const {
    return this->device_size == other.device_size &&
           this->stride_map == other.stride_map &&
           this->device_dtype == other.device_dtype &&
           this->element_arrangement == other.element_arrangement;
  }
};

/**
 * A SpyreTensorImpl extends TensorImpl by adding a SpyreTensorLayout
 * that encapsulates the on-device layout of the Tensor.
 */
class SpyreTensorImpl : public at::TensorImpl {
 public:
  SpyreTensorImpl() = delete;
  ~SpyreTensorImpl() = default;

  SpyreTensorLayout spyre_layout;
  std::vector<int64_t> dma_sizes;
  std::vector<int64_t> dma_strides;

  /**
   * Maps each reserved dim to its [min, max, granularity]. An empty map
   * means no reservation; there is deliberately no second, optional-
   * wrapped way to say that. This tensor's physical allocation
   * (spyre_layout/storage) is sized for host_size[dim] ==
   * reserved_dims.at(dim).max for every key `dim` rather than the
   * tensor's current logical size at that dim. Used to support
   * `tensor.to("spyre", dynamic={dim: {min, max, granularity}})`: the
   * buffer is allocated once for the declared ceiling so later in-place
   * resizes to a smaller/larger (but still within [min, max] and a
   * multiple of granularity) concrete shape never require reallocation
   * or invalidate the compiled graph's layout guard. Scope today: at most
   * one entry (dim 0). This field and spyre_resize_()'s guard already
   * loop per-dim and are ready for more; spyre_empty_reserved() still
   * takes a single scalar `dim`, so adding a second reserved dim needs a
   * signature change there, not here. See spyre_empty_reserved() and
   * spyre_resize_() in spyre_mem.cpp.
   */
  std::map<int64_t, ReservedDimInfo> reserved_dims;

  /**
   * True if this tensor has a reservation AND is still the tensor it was
   * allocated as. reserved_dims keys are absolute dim indices, so they only
   * mean something while the axes are unchanged. dma_sizes/dma_strides are
   * set at allocation and on every spyre_resize_, but in-place metadata ops
   * (t_, transpose_, squeeze_, unsqueeze_, as_strided_) change
   * sizes()/strides() without touching them. A mismatch therefore means the
   * map is stale, and callers must not trust it.
   */
  bool has_intact_reservation() const;

  SpyreTensorImpl(c10::Storage&& storage, c10::DispatchKeySet key_set,
                  const caffe2::TypeMeta& dtype);

  SpyreTensorImpl(at::TensorImpl::ImplType unused, c10::Storage&& storage,
                  c10::DispatchKeySet key_set,
                  const caffe2::TypeMeta data_type);

  SpyreTensorImpl(c10::Storage storage, c10::DispatchKeySet key_set,
                  const caffe2::TypeMeta& dtype, SpyreTensorLayout stl);
  const at::Storage& storage() const override;

  c10::intrusive_ptr<at::TensorImpl> shallow_copy_and_detach(
      const c10::VariableVersion& version_counter,
      bool allow_tensor_metadata_change) const override;

  c10::intrusive_ptr<at::TensorImpl> shallow_copy_and_detach(
      c10::VariableVersion&& version_counter,
      bool allow_tensor_metadata_change) const override;

  template <typename VariableVersion>
  c10::intrusive_ptr<TensorImpl> shallow_copy_and_detach_core(
      const VariableVersion& version_counter,
      bool allow_tensor_metadata_change) const;

  void shallow_copy_from(
      const c10::intrusive_ptr<at::TensorImpl>& impl) override;
};

uint64_t get_device_size_in_bytes(const SpyreTensorLayout& stl);
uint64_t get_device_size_in_bytes(const std::vector<int64_t>& device_size,
                                  const deeptools::DataFormats& device_dtype);
SpyreTensorLayout get_spyre_tensor_layout(const at::Tensor& tensor);

// The SpyreTensorImpl behind a Spyre tensor, or an error for a tensor without
// one. A view(dtype) of a Spyre tensor (t.view(torch.uint8)) shares the
// storage but not the device layout: it is not a tracked view and its
// TensorImpl is a plain TensorImpl, so a static_cast would read past it.
// `op` names the operation ("a copy", "a view", "fill_/zero_") and `advice`
// ends the message with what to do instead.
SpyreTensorImpl* spyre_impl_or_reject(c10::TensorImpl* impl, const char* op,
                                      const char* advice);
SpyreTensorImpl* spyre_impl_or_reject(const at::TensorBase& tensor,
                                      const char* op, const char* advice);
void set_spyre_tensor_layout(const at::Tensor& tensor,
                             const SpyreTensorLayout& stl);
/**
 * Record the padding a write left in tensor: a constant value, or
 * UNINITIALIZED when value is nullopt. When tensor is a view the base is
 * reset to UNINITIALIZED, since its storage was written too.
 */
void set_tensor_padding_value(const at::Tensor& tensor,
                              std::optional<double> value);
/**
 * When tensor is a view, reset the padding of its base to UNINITIALIZED: a
 * write through the view changes the base's storage too, so the base's
 * recorded padding is no longer known. A no-op for a tensor that is not a
 * view, or whose base has no SpyreTensorImpl.
 */
void clear_view_base_padding(const at::Tensor& tensor);
std::vector<int64_t> get_spyre_tensor_sizes(const at::Tensor& tensor);
std::vector<int64_t> get_spyre_tensor_strides(const at::Tensor& tensor);

/**
 * Read back a tensor's reservation contract (see reserved_dims above),
 * or nullopt if the tensor has no reservation. Returns the typed struct
 * directly, not a Python-friendly dict -- a C++ caller gets compile-time
 * field checking instead of string lookups; the pybind binding in
 * module.cpp does the dict-of-strings conversion for the Python side.
 *
 * Unlike the accessors above, this never throws: it returns nullopt for a
 * non-Spyre tensor instead of requiring the caller to check first. It has no
 * caller in the compiler yet. It is written to be safe to call from a pass
 * that visits every graph input of every compile, Spyre or not, where a throw
 * would turn an ordinary CPU input into a compile crash.
 */
std::optional<std::map<int64_t, ReservedDimInfo>> get_reserved_dims(
    const at::Tensor& tensor);

}  // namespace spyre

// Must be in namespace std so std::unordered_map/set find it automatically.
namespace std {
template <>
struct hash<spyre::SpyreTensorLayout> {
  size_t operator()(const spyre::SpyreTensorLayout& layout) const noexcept {
    size_t seed = 0;
    for (int64_t v : layout.device_size)
      seed = c10::hash_combine(seed, std::hash<int64_t>{}(v));
    for (int64_t v : layout.stride_map)
      seed = c10::hash_combine(seed, std::hash<int64_t>{}(v));
    seed = c10::hash_combine(
        seed, std::hash<size_t>{}(static_cast<size_t>(layout.device_dtype)));
    seed = c10::hash_combine(
        seed, std::hash<int>{}(static_cast<int>(layout.element_arrangement)));
    for (const auto& [dims, count] : layout.valid_elements) {
      seed = c10::hash_combine(seed, std::hash<size_t>{}(dims.size()));
      for (int64_t d : dims)
        seed = c10::hash_combine(seed, std::hash<int64_t>{}(d));
      seed = c10::hash_combine(seed, std::hash<int64_t>{}(count));
    }
    // TODO(mbayser): Hash padding and padding_value once operator== compares
    // them; see the TODO there. The hash must not depend on fields equality
    // ignores.
    //
    // seed = c10::hash_combine(
    //     seed, std::hash<int>{}(static_cast<int>(layout.padding)));
    // seed = c10::hash_combine(seed,
    //                          std::hash<double>{}(layout.padding_value));
    return seed;
  }
};
}  // namespace std
