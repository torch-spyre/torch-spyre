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

#include "spyre_tensor_impl.h"

#include <c10/core/DispatchKey.h>
#include <c10/core/DispatchKeySet.h>
#include <c10/util/safe_numerics.h>
#include <util/sendefs/dataType.h>
#include <util/sendefs/numeric_convert.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "logging.h"
#include "types_mapping.h"

namespace spyre {

int64_t elems_per_stick(const deeptools::DataFormats& df) {
  // TODO(dgrove-oss): DeepTools dataFormatToStickSize map is incomplete!
  auto it = deeptools::dataFormatToStickSize.find(df);
  if (it != deeptools::dataFormatToStickSize.end() && it->second > 0) {
    return static_cast<int64_t>(it->second);
  }
  // DCI already accepts these storage formats, missing from the map above.
  // Complete their geometry without enabling unmapped compute formats.
  if (df == deeptools::DataFormats::IEEE_INT32 ||
      df == deeptools::DataFormats::IEEE_INT64 ||
      df == deeptools::DataFormats::BOOL ||
      df == deeptools::DataFormats::BFLOAT16) {
    return deeptools::getNumElemsInStick(df);
  }
  // Capability queries use zero for unsupported geometry; storage sizing below
  // rejects it rather than allocating an unknown format.
  return 0;
}

std::vector<int32_t> generic_stick_dim_order(int32_t num_dims) {
  std::vector<int32_t> dim_order;
  for (int32_t i = 0; i < num_dims; i++) {
    dim_order.push_back(i);
  }
  return dim_order;
}

static std::vector<int64_t> compute_host_stride(
    const std::vector<int64_t>& host_size) {
  int n = host_size.size();
  std::vector<int64_t> host_stride(n);
  int64_t stride = 1;
  for (int i = n - 1; i >= 0; --i) {
    host_stride[i] = stride;
    stride *= host_size[i];
  }
  return host_stride;
}

void SpyreTensorLayout::init(std::vector<int64_t> host_size,
                             c10::ScalarType dtype) {
  int host_dims = static_cast<int32_t>(host_size.size());
  auto host_strides = compute_host_stride(host_size);
  auto dim_order = generic_stick_dim_order(host_dims);
  init(host_size, host_strides, dtype, dim_order);
}

void SpyreTensorLayout::init(std::vector<int64_t> host_size,
                             std::vector<int64_t> host_strides,
                             c10::ScalarType dtype,
                             std::vector<int32_t> dim_order) {
  TORCH_CHECK(host_size.size() == host_strides.size(),
              "Incompatible host_size and host_strides");
  TORCH_CHECK((host_size.size() == dim_order.size()) ||
                  (((host_size.size() + 1) == dim_order.size()) &&
                   dim_order.back() == -1),
              "Incompatible host_size and dim_order");

  auto str_type = torchScalarToString[dtype];
  const auto [sen_dtype_cpu, sen_dtype_dev] =
      stringToDTDataFormatPair(str_type);
  this->device_dtype = sen_dtype_dev;
  TORCH_CHECK(this->device_dtype != deeptools::DataFormats::INVALID,
              "Spyre backend does not support dtype ", dtype);
  TORCH_CHECK(this->elems_per_stick() > 0,
              "No stick size mapping for device data format ",
              this->device_dtype,
              " (deeptools dataFormatToStickSize is incomplete)");

  if (host_size.size() == 0) {
    // Degenerate case of 0-dimension tensor (ie, a scalar)
    this->device_size.resize(2);
    this->device_size[0] = 1;
    this->device_size[1] = this->elems_per_stick();
    this->stride_map.resize(2);
    this->stride_map[0] = 0;
    this->stride_map[1] = 0;
    this->valid_elements[{0, 1}] = 1;
    return;
  }

  int host_rank = static_cast<int>(dim_order.size());
  int dev_rank = host_rank + 1;
  bool sparse = dim_order.back() == -1;
  int32_t stick_dim = dim_order[host_rank - 1];
  int64_t stick_size = sparse ? 1 : this->elems_per_stick();

  auto compute_extent = [&](int32_t host_dim) -> int64_t {
    if (host_dim == -1) return 1;
    if (host_dim == stick_dim) {
      return sparse ? 1 : (host_size[host_dim] + stick_size - 1) / stick_size;
    }
    return host_size[host_dim];
  };

  this->device_size.resize(dev_rank);
  for (int i = 1; i < host_rank; ++i) {
    this->device_size[i - 1] = compute_extent(dim_order[i]);
  }
  this->device_size[host_rank - 1] = compute_extent(dim_order[0]);
  this->device_size[host_rank] = this->elems_per_stick();

  this->stride_map.assign(dev_rank, 0);
  std::vector<int64_t> last_stride(host_size.size(), -1);

  auto update_stride = [&](int32_t host_dim, int dev_idx) {
    if (host_dim == -1 || host_size[host_dim] == 1) return;
    this->stride_map[dev_idx] = last_stride[host_dim] == -1
                                    ? host_strides[host_dim]
                                    : last_stride[host_dim];
    last_stride[host_dim] =
        std::min(this->stride_map[dev_idx] * this->device_size[dev_idx],
                 host_strides[host_dim] * host_size[host_dim]);
  };

  std::map<int32_t, std::vector<int64_t>> groups;
  auto update_valid_elements = [&](int32_t host_dim, int dev_idx) {
    groups[host_dim].push_back(static_cast<int64_t>(dev_idx));
  };

  update_stride(stick_dim, host_rank);
  update_valid_elements(stick_dim, host_rank);

  for (int i = host_rank - 1; i >= 0; --i) {
    int32_t host_dim = dim_order[i];
    int dev_idx = (i == 0) ? (host_rank - 1) : (i - 1);
    update_stride(host_dim, dev_idx);
    update_valid_elements(host_dim, dev_idx);
  }

  for (auto& [h, key] : groups) {
    std::sort(key.begin(), key.end());
    this->valid_elements[key] = (sparse && h == stick_dim) ? 1 : host_size[h];
  }
}

std::string SpyreTensorLayout::toString() const {
  std::stringstream ss;
  ss << "SpyreTensorLayout(";
  ss << "device_size=[";
  for (size_t i = 0; i < this->device_size.size(); i++) {
    ss << this->device_size[i];
    if (i < this->device_size.size() - 1) {
      ss << ", ";
    }
  }
  ss << "], stride_map =[";
  for (size_t i = 0; i < this->stride_map.size(); i++) {
    ss << this->stride_map[i];
    if (i < this->stride_map.size() - 1) {
      ss << ", ";
    }
  }
  ss << "], device_dtype=DataFormats.";
  ss << deeptools::EnumsConversion::dataFormatsToString(this->device_dtype);
  if (this->element_arrangement != ElementArrangement::STANDARD) {
    ss << ", element_arrangement=ElementArrangement.";
    ss << spyre::elementArrangementToString(this->element_arrangement);
  }
  ss << ", valid_elements={";
  bool first = true;
  for (const auto& [dims, size] : this->valid_elements) {
    if (!first) ss << ", ";
    first = false;
    ss << "(";
    for (size_t i = 0; i < dims.size(); i++) {
      ss << dims[i];
      if (i + 1 < dims.size()) ss << ", ";
    }
    if (dims.size() == 1) ss << ",";
    ss << "): " << size;
  }
  ss << "}";
  // Emitted as a constructor keyword so that repr() round-trips through eval()
  // in generated wrapper code.
  if (auto value = this->constant_padding_value(); value.has_value()) {
    ss << ", padding_value=";
    if (std::isnan(*value)) {
      ss << "float('nan')";
    } else if (std::isinf(*value)) {
      ss << (*value > 0 ? "float('inf')" : "float('-inf')");
    } else {
      ss << std::setprecision(std::numeric_limits<double>::max_digits10)
         << *value;
    }
  }
  ss << ")";
  return ss.str();
}

void SpyreTensorLayout::set_constant_padding(double value) {
  // Any element arrangement and device_dtype can record a constant: every
  // padding lane holds the same value, so neither the lane order nor the
  // element encoding changes it. Ops that change the arrangement (dl16->fp32)
  // forward the padding as it is.
  switch (this->device_dtype) {
    case deeptools::DataFormats::SEN169_FP16:
      value = deeptools::Fp16BinToFloat(
          deeptools::FloatToFp16Bin(static_cast<float>(value)));
      break;
    case deeptools::DataFormats::IEEE_FP32:
      value = static_cast<float>(value);
      break;
    default:
      break;
  }
  this->padding = PADDING::CONSTANT;
  this->padding_value = value;
}

std::optional<double> SpyreTensorLayout::constant_padding_value() const {
  if (this->padding != PADDING::CONSTANT) {
    return std::nullopt;
  }
  return this->padding_value;
}

SpyreTensorImpl::SpyreTensorImpl(c10::Storage&& storage,
                                 c10::DispatchKeySet key_set,
                                 const caffe2::TypeMeta& dtype)
    : TensorImpl(std::move(storage), key_set, dtype) {
  set_custom_sizes_strides(c10::TensorImpl::SizesStridesPolicy::Default);
}

SpyreTensorImpl::SpyreTensorImpl(at::TensorImpl::ImplType unused,
                                 c10::Storage&& storage,
                                 c10::DispatchKeySet key_set,
                                 const caffe2::TypeMeta data_type)
    : TensorImpl(unused, std::move(storage), key_set, data_type) {
  set_custom_sizes_strides(c10::TensorImpl::SizesStridesPolicy::Default);
}

SpyreTensorImpl::SpyreTensorImpl(c10::Storage storage,
                                 c10::DispatchKeySet key_set,
                                 const caffe2::TypeMeta& dtype,
                                 SpyreTensorLayout stl)
    : TensorImpl(std::move(storage), key_set, dtype) {
  set_custom_sizes_strides(c10::TensorImpl::SizesStridesPolicy::Default);
  this->spyre_layout = stl;
}

// FIXME: This is currently returning cpu storage as other methods use it, but
// will return Spyre storage in a later PR
const at::Storage& SpyreTensorImpl::storage() const {
  return storage_;
}

template <typename VariableVersion>
c10::intrusive_ptr<c10::TensorImpl>
SpyreTensorImpl::shallow_copy_and_detach_core(
    const VariableVersion& version_counter,
    bool allow_tensor_metadata_change) const {
  if (key_set_.has(c10::DispatchKey::Python) &&
      !c10::impl::tls_is_dispatch_key_excluded(c10::DispatchKey::Python)) {
    auto r = (*c10::impl::getGlobalPyInterpreter())->detach(this);
    if (r) {
      r->set_version_counter(version_counter);
      r->set_allow_tensor_metadata_change(allow_tensor_metadata_change);
      return r;
    }
  }
  // A detached tensor aliases this storage: see without_padding().
  auto impl = c10::make_intrusive<SpyreTensorImpl>(
      storage_, key_set_, data_type_, spyre_layout.without_padding());
  impl->dma_sizes = this->dma_sizes;
  impl->dma_strides = this->dma_strides;
  impl->reserved_dims = this->reserved_dims;
  copy_tensor_metadata(
      /*src_impl=*/this,
      /*dest_impl=*/impl.get(),
      /*version_counter=*/version_counter,
      /*allow_tensor_metadata_change=*/allow_tensor_metadata_change);

  return impl;
}

c10::intrusive_ptr<c10::TensorImpl> SpyreTensorImpl::shallow_copy_and_detach(
    const c10::VariableVersion& version_counter,
    bool allow_tensor_metadata_change) const {
  return shallow_copy_and_detach_core(version_counter,
                                      allow_tensor_metadata_change);
}

at::intrusive_ptr<c10::TensorImpl> SpyreTensorImpl::shallow_copy_and_detach(
    c10::VariableVersion&& version_counter,
    bool allow_tensor_metadata_change) const {
  return shallow_copy_and_detach_core(std::move(version_counter),
                                      allow_tensor_metadata_change);
}

// See spyre_tensor_impl.h. A static_cast in its callers segfaulted on
// p.view(torch.uint8).cpu() and .zero_() (spyre-inference#1684), and on views,
// resize_ and .data = of such a tensor (#6751).
SpyreTensorImpl* spyre_impl_or_reject(c10::TensorImpl* impl, const char* op,
                                      const char* advice) {
  TORCH_CHECK(impl->device_type() == c10::DeviceType::PrivateUse1,
              "spyre_impl_or_reject(", op,
              "): expected a Spyre tensor, got one on ", impl->device_type());
  auto* spyre_impl = dynamic_cast<SpyreTensorImpl*>(impl);
  TORCH_CHECK(spyre_impl != nullptr, op,
              " of a Spyre tensor without a device layout is not supported: "
              "this is usually a dtype view such as t.view(torch.uint8), "
              "which shares the storage but not the layout. ",
              advice);
  return spyre_impl;
}

SpyreTensorImpl* spyre_impl_or_reject(const at::TensorBase& tensor,
                                      const char* op, const char* advice) {
  return spyre_impl_or_reject(tensor.unsafeGetTensorImpl(), op, advice);
}

// FIXME: This is a temporary implementation to get the Spyre Tensor with CPU
// storage basic operation (view) to work
void SpyreTensorImpl::shallow_copy_from(
    const at::intrusive_ptr<at::TensorImpl>& impl) {
  // t.data = v runs here, with v's TensorImpl; read its layout only if it
  // has one.
  auto* spyre_impl = spyre_impl_or_reject(
      impl.get(), "a .data assignment",
      "Assign the original tensor, or a copy of it, instead.");
  at::TensorImpl::shallow_copy_from(impl);
  this->dma_sizes = spyre_impl->dma_sizes;
  this->dma_strides = spyre_impl->dma_strides;
  this->spyre_layout = spyre_impl->spyre_layout;
  this->reserved_dims = spyre_impl->reserved_dims;
}

uint64_t get_device_size_in_bytes(const SpyreTensorLayout& stl) {
  return get_device_size_in_bytes(stl.device_size, stl.device_dtype);
}

uint64_t get_device_size_in_bytes(const std::vector<int64_t>& device_size,
                                  const deeptools::DataFormats& device_dtype) {
  // Size complete device sticks, including padding and sparse positions. The
  // trailing extent may expose fewer values, but does not shorten a stick.
  // A compute format without storage geometry must not be sized by bit width.
  const auto elems = elems_per_stick(device_dtype);
  TORCH_CHECK(elems > 0, "No device stick geometry for data format ",
              static_cast<int>(device_dtype));
  const auto bits = deeptools::getSizeInBits(device_dtype);
  TORCH_CHECK(bits > 0, "No device element width for data format ",
              static_cast<int>(device_dtype));
  uint64_t size_bytes = (elems * bits + 7) / 8;
  for (int i = static_cast<int>(device_size.size()) - 2; i >= 0; i--) {
    // A wrapped product would size an allocation far smaller than the shape
    // it must hold, so fail instead of returning it.
    TORCH_CHECK(
        device_size[i] >= 0 &&
            !c10::mul_overflows(
                size_bytes, static_cast<uint64_t>(device_size[i]), &size_bytes),
        "Device size calculation overflowed for device_size=", device_size);
  }
  return size_bytes;
}
namespace {
constexpr const char* kLayoutAdvice = "Use the original tensor instead.";
}  // namespace

SpyreTensorLayout get_spyre_tensor_layout(const at::Tensor& tensor) {
  return spyre_impl_or_reject(tensor, "get_spyre_tensor_layout", kLayoutAdvice)
      ->spyre_layout;
}

void set_spyre_tensor_layout(const at::Tensor& tensor,
                             const SpyreTensorLayout& stl) {
  spyre_impl_or_reject(tensor, "set_spyre_tensor_layout", kLayoutAdvice)
      ->spyre_layout = stl;
}

void clear_view_base_padding(const at::Tensor& tensor) {
  if (!tensor.is_view()) return;
  // Not every PrivateUse1 tensor has a SpyreTensorImpl: a view made by a
  // generic aten kernel (not one in spyre_views.cpp) gets a plain TensorImpl,
  // and so may its base. Such a tensor carries no layout, so there is no
  // padding state to clear.
  const at::TensorBase& base = tensor._base();
  if (!base.defined() || !base.is_privateuseone()) return;
  if (auto* base_impl =
          dynamic_cast<SpyreTensorImpl*>(base.unsafeGetTensorImpl())) {
    base_impl->spyre_layout.clear_padding();
  }
}

void set_tensor_padding_value(const at::Tensor& tensor,
                              std::optional<double> value) {
  TORCH_CHECK(tensor.is_privateuseone(),
              "set_tensor_padding_value: expected a Spyre tensor, got one on ",
              tensor.device());
  auto* impl = dynamic_cast<SpyreTensorImpl*>(tensor.unsafeGetTensorImpl());
  TORCH_CHECK(impl != nullptr,
              "set_tensor_padding_value: device tensor has no SpyreTensorImpl");
  clear_view_base_padding(tensor);
  if (value.has_value()) {
    impl->spyre_layout.set_constant_padding(*value);
  } else {
    impl->spyre_layout.clear_padding();
  }
}

std::vector<int64_t> get_spyre_tensor_sizes(const at::Tensor& tensor) {
  return spyre_impl_or_reject(tensor, "get_spyre_tensor_sizes", kLayoutAdvice)
      ->dma_sizes;
}

std::vector<int64_t> get_spyre_tensor_strides(const at::Tensor& tensor) {
  return spyre_impl_or_reject(tensor, "get_spyre_tensor_strides", kLayoutAdvice)
      ->dma_strides;
}

bool SpyreTensorImpl::has_intact_reservation() const {
  return !reserved_dims.empty() && storage_offset() == 0 &&
         sizes() == c10::IntArrayRef(dma_sizes) &&
         strides() == c10::IntArrayRef(dma_strides);
}

std::optional<std::map<int64_t, ReservedDimInfo>> get_reserved_dims(
    const at::Tensor& tensor) {
  if (!tensor.is_privateuseone()) {
    return std::nullopt;
  }
  auto* impl = dynamic_cast<SpyreTensorImpl*>(tensor.unsafeGetTensorImpl());
  if (impl == nullptr || !impl->has_intact_reservation()) {
    return std::nullopt;
  }
  return impl->reserved_dims;
}

};  // namespace spyre
