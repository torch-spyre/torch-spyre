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

#include "spyre_views.h"

#include <ATen/EmptyTensor.h>
#include <ATen/InferSize.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <ATen/native/Resize.h>
#include <ATen/ops/as_strided_cpu_dispatch.h>
#include <ATen/ops/as_strided_native.h>
#include <c10/core/MemoryFormat.h>
#include <c10/core/TensorOptions.h>
#include <c10/util/ArrayRef.h>
#include <spyrecode-host-functions/sendataconvert/sen_data_convert.h>
#include <torch/csrc/inductor/inductor_ops.h>
#include <torch/library.h>

#include <vector>

#include "spyre_mem.h"
#include "spyre_tensor_impl.h"

namespace spyre {

namespace {
constexpr const char* kViewAdvice =
    "Take the view of the original tensor, or of a CPU copy, instead.";
}  // namespace

// Whether a view of sharded storage is a box view (see sharded_box).
// Symbolic sizes, strides or offsets are never a box: sharded tensors are
// static-shape only.
template <typename SizeVec, typename StrideVec>
static bool is_sharded_box(const at::Tensor& self, const SizeVec& sizes,
                           const StrideVec& strides,
                           const c10::SymInt& storage_offset) {
  std::vector<int64_t> int_sizes, int_strides;
  for (const auto& s : sizes) {
    auto v = c10::SymInt(s).maybe_as_int();
    if (!v) return false;
    int_sizes.push_back(*v);
  }
  for (const auto& s : strides) {
    auto v = c10::SymInt(s).maybe_as_int();
    if (!v) return false;
    int_strides.push_back(*v);
  }
  auto offset = storage_offset.maybe_as_int();
  return offset.has_value() &&
         sharded_box(self, int_sizes, int_strides, *offset).has_value();
}

// A view over sharded storage must keep a mapping from its elements onto the
// shards. The storage's DataPtr context carries the sharding record of the
// base tensor, and the sharded copy path maps view elements onto shards
// through that record. Three kinds of view keep it:
// - identity views (alias, detach, as_strided of the tensor itself);
// - empty views, such as x[64:] or x[:, 5:5]: they address no element
//   (see the check below);
// - box views: a block of the base in the same dimension order (unit steps,
//   the base's strides), such as x[8:16] or x[:, 64:128], possibly dropping
//   dimensions of extent 1, such as x[3] or x[:, -1]. See sharded_box.
//   Only copies to the CPU accept a box view so far;
//   kernels, fills and the other consumers still reject it.
// Any other view (a transpose, a strided slice, a flattened slice, a
// broadcast) is rejected here, before it can reach a consumer.
//
// Templated over both int64_t and SymInt element types so the symbolic
// alias path is guarded too; the identity comparisons stay symbolic and are
// guarded by expect_true, and only concrete views are checked for a box.
//
// In-place as_strided_ passes allow_box = false: it rewrites the tensor
// itself, so a sharded tensor must keep its whole shape.
template <typename SizeVec, typename StrideVec>
static void check_sharded_view(const at::Tensor& self, const SizeVec& sizes,
                               const StrideVec& strides,
                               const c10::SymInt& storage_offset,
                               bool allow_box = true) {
  if (!spyre_is_sharded(self)) return;
  // An empty view, such as x[64:] or x[:, 5:5], addresses no element, so it
  // keeps the mapping trivially. Its consumers see numel() == 0: copies
  // return at once; fills reject empty tensors, a current limitation for
  // every Spyre tensor (#6268).
  if (allow_box) {
    for (const auto& s : sizes) {
      auto v = c10::SymInt(s).maybe_as_int();
      if (v && *v == 0) return;
    }
  }
  if (allow_box && is_sharded_box(self, sizes, strides, storage_offset)) {
    return;
  }
  // Rank mismatch must fail before the comparison loop: SymBool's operator&
  // does not short-circuit, so folding the rank check into the chain below
  // would let a rank-increasing view (e.g. unsqueeze) index past the base
  // tensor's sizes/strides, and SymIntArrayRef::operator[] is unchecked in
  // release builds.
  const bool same_rank = static_cast<int64_t>(sizes.size()) == self.dim() &&
                         static_cast<int64_t>(strides.size()) == self.dim();
  c10::SymBool identity = storage_offset == self.sym_storage_offset();
  if (same_rank) {
    for (const auto i : c10::irange(self.dim())) {
      identity = identity & (c10::SymInt(sizes[i]) == self.sym_sizes()[i]) &
                 (c10::SymInt(strides[i]) == self.sym_strides()[i]);
    }
  }
  TORCH_CHECK(same_rank && identity.expect_true(__FILE__, __LINE__),
              "views of sharded Spyre tensors are not supported: only views "
              "that reproduce the base tensor exactly, or a block of it in "
              "the same dimension order (unit-step slices such as x[8:16] or "
              "x[:, 64:128], or selects such as x[3] or x[:, -1]), keep the "
              "element-to-shard mapping. Copy the "
              "tensor to the CPU and take the view there instead.");
}

// A view in another device layout reads the same bytes through a different
// mapping, so it cannot show a reserved tensor's data, nor keep its
// reservation: has_intact_reservation() would accept the view's own
// dma_sizes/dma_strides, and without the map resize_ takes the unreserved
// path (#6513). Inductor never builds one over a reserved tensor: buffer reuse
// skips graph inputs, and reserved outputs live to the end of the graph.
// Called from the branch that does not inherit the map, so it refuses exactly
// what that branch's layout comparison sends there.
static void check_layout_change_of_reserved(
    const SpyreTensorImpl* orig_impl, const SpyreTensorLayout& device_layout) {
  TORCH_CHECK(orig_impl->reserved_dims.empty(),
              "a view in a different device layout of a Spyre tensor declared "
              "with to(\"spyre\", dynamic=...) is not supported: it would read "
              "the reserved buffer through another layout. tensor layout=",
              orig_impl->spyre_layout.toString(),
              ", requested layout=", device_layout.toString());
}

//
// templated for ArrayRef<int64_t> and SmallVector<int64_t> use cases
//
template <typename Vec>
static at::Tensor spyre_alias_with_sizes_and_strides(const at::Tensor& self,
                                                     const Vec& sizes,
                                                     const Vec& strides) {
  // caller should make sure that sizes and strides are valid for self
  // (storage is sufficient, strides are non-negative, strides and sizes array
  // size is the same)
  check_sharded_view(self, sizes, strides, self.storage_offset());
  auto orig_impl = spyre_impl_or_reject(self, "a view", kViewAdvice);
  SpyreTensorLayout stl = orig_impl->spyre_layout;
  at::Tensor self_;
  self_ = at::detail::make_tensor<SpyreTensorImpl>(
      c10::TensorImpl::VIEW, c10::Storage(self.storage()), self.key_set(),
      self.dtype());
  auto spyre_tensor_impl_ =
      static_cast<SpyreTensorImpl*>(self_.unsafeGetTensorImpl());
  spyre_tensor_impl_->set_storage_offset(self.storage_offset());
  spyre_tensor_impl_->set_sizes_and_strides(sizes, strides);
  spyre_tensor_impl_->spyre_layout = stl;
  spyre_tensor_impl_->dma_sizes = orig_impl->dma_sizes;
  spyre_tensor_impl_->dma_strides = orig_impl->dma_strides;
  // Same as shallow_copy_and_detach_core. A view that changed the geometry
  // carries the map too; has_intact_reservation() is what then rejects it:
  // get_reserved_dims() returns nullopt and resize_ raises (spyre_resize_
  // checks the raw map first, then has_intact_reservation()).
  spyre_tensor_impl_->reserved_dims = orig_impl->reserved_dims;
  return self_;
}

// specialization for symbolic shapes and strides.
// SymIntArrayRef/ArrayRef<c10::SymInt> and
// SmallVector<c10::SymInt>/SymDimVector
template <template <typename...> typename Container>
static at::Tensor spyre_alias_with_sizes_and_strides(
    const at::Tensor& self, const Container<c10::SymInt>& sizes,
    const Container<c10::SymInt>& strides) {
  // caller should make sure that sizes and strides are valid for self
  // (storage is sufficient, strides are non-negative, strides and sizes array
  // size is the same)
  check_sharded_view(self, sizes, strides, self.sym_storage_offset());
  auto orig_impl = spyre_impl_or_reject(self, "a view", kViewAdvice);
  SpyreTensorLayout stl = orig_impl->spyre_layout;
  at::Tensor self_;
  self_ = at::detail::make_tensor<SpyreTensorImpl>(
      c10::TensorImpl::VIEW, c10::Storage(self.storage()), self.key_set(),
      self.dtype());
  auto spyre_tensor_impl_ =
      static_cast<SpyreTensorImpl*>(self_.unsafeGetTensorImpl());
  spyre_tensor_impl_->set_sizes_and_strides(sizes, strides,
                                            self.sym_storage_offset());
  spyre_tensor_impl_->spyre_layout = stl;
  spyre_tensor_impl_->dma_sizes = orig_impl->dma_sizes;
  spyre_tensor_impl_->dma_strides = orig_impl->dma_strides;
  spyre_tensor_impl_->reserved_dims = orig_impl->reserved_dims;
  return self_;
}

static inline at::Tensor spyre_view_impl(const at::Tensor& self,
                                         c10::IntArrayRef size) {
  c10::DimVector inferred_size = at::infer_size_dv(size, self.numel());
  auto stride =
      at::detail::computeStride(self.sizes(), self.strides(), inferred_size);
  TORCH_CHECK(
      stride.has_value(),
      "view size is "
      "not compatible with input tensor's size and stride (at least one "
      "dimension"
      " spans across two contiguous subspaces). Use .reshape(...) instead.");
  return spyre_alias_with_sizes_and_strides(self, inferred_size, *stride);
}

at::Tensor spyre_view(const at::Tensor& self, c10::IntArrayRef size) {
  return spyre_view_impl(self, size);
}

at::Tensor spyre__unsafe_view(const at::Tensor& self, c10::IntArrayRef size) {
  return spyre_view_impl(self, size);
}

at::Tensor spyre_reshape_alias(const at::Tensor& self, c10::IntArrayRef sizes,
                               c10::IntArrayRef strides) {
  return spyre_alias_with_sizes_and_strides(self, sizes, strides);
}

at::Tensor spyre_as_strided(const at::Tensor& self, c10::IntArrayRef size,
                            c10::IntArrayRef stride,
                            std::optional<int64_t> storage_offset_) {
  SpyreTensorLayout stl =
      spyre_impl_or_reject(self, "a view", kViewAdvice)->spyre_layout;
  return as_strided_with_layout(self, size, stride, storage_offset_, stl);
}

// In-place as_strided_ changes tensor metadata without going through the
// view constructors, so it needs its own guard; the copy path additionally
// validates the tensor against the recorded allocation shape.
const at::Tensor& spyre_as_strided_(
    const at::Tensor& self, c10::SymIntArrayRef size,
    c10::SymIntArrayRef stride, std::optional<c10::SymInt> storage_offset_) {
  check_sharded_view(self, size, stride,
                     storage_offset_.value_or(self.sym_storage_offset()),
                     /*allow_box=*/false);
  return at::native::as_strided__symint(self, size, stride, storage_offset_);
}

at::Tensor as_strided_with_layout(const at::Tensor& self, c10::IntArrayRef size,
                                  c10::IntArrayRef stride,
                                  std::optional<int64_t> storage_offset_,
                                  SpyreTensorLayout device_layout) {
  auto orig_impl = spyre_impl_or_reject(self, "a view", kViewAdvice);
  auto storage_offset = storage_offset_.value_or(self.storage_offset());
  check_sharded_view(self, size, stride, storage_offset);
  auto result = at::detail::make_tensor<SpyreTensorImpl>(
      c10::TensorImpl::VIEW, c10::Storage(self.storage()), self.key_set(),
      self.dtype());
  at::native::setStrided(result, size, stride, storage_offset);
  auto spyre_impl = static_cast<SpyreTensorImpl*>(result.unsafeGetTensorImpl());
  spyre_impl->spyre_layout = device_layout;
  if (device_layout.equals_ignoring_valid_elements(orig_impl->spyre_layout)) {
    spyre_impl->dma_sizes = orig_impl->dma_sizes;
    spyre_impl->dma_strides = orig_impl->dma_strides;
    // Only here: dma_sizes/dma_strides still describe the original allocation,
    // so has_intact_reservation() stays meaningful. The else branch refuses a
    // reserved tensor (check_layout_change_of_reserved).
    spyre_impl->reserved_dims = orig_impl->reserved_dims;
  } else {
    check_layout_change_of_reserved(orig_impl, device_layout);
    spyre_impl->dma_sizes = size.vec();
    spyre_impl->dma_strides = stride.vec();
  }

  return result;
}

// Similar to as_strided with the following differences
// - offset is added to the existing offset (rather than replacing it)
// - view tracking is disabled similar to unsafe_view
at::Tensor reinterpret_tensor(const at::Tensor& self, c10::IntArrayRef size,
                              c10::IntArrayRef stride,
                              int64_t offset_increment) {
  // For in-tree devices (e.g. CPU tensors carried by FallbackKernels), there is
  // no SpyreTensorImpl to reinterpret, so defer to the stock Inductor helper.
  if (self.device().type() != c10::DeviceType::PrivateUse1) {
    return torch::inductor::_reinterpret_tensor(self, size, stride,
                                                offset_increment);
  }
  auto orig_impl = spyre_impl_or_reject(self, "a view", kViewAdvice);
  SpyreTensorLayout stl = orig_impl->spyre_layout;
  return reinterpret_tensor_with_layout(self, size, stride, offset_increment,
                                        stl);
}

at::Tensor reinterpret_tensor_with_layout(const at::Tensor& self,
                                          c10::IntArrayRef size,
                                          c10::IntArrayRef stride,
                                          int64_t offset_increment,
                                          SpyreTensorLayout stl) {
  // Purely defensive: If a non-Spyre tensor ever arrives, fall back to the
  // stock Inductor helper.
  if (self.device().type() != c10::DeviceType::PrivateUse1) {
    return torch::inductor::_reinterpret_tensor(self, size, stride,
                                                offset_increment);
  }
  auto orig_impl = spyre_impl_or_reject(self, "a view", kViewAdvice);
  SpyreTensorLayout orig_stl = orig_impl->spyre_layout;
  check_sharded_view(self, size, stride,
                     self.sym_storage_offset() + offset_increment);
  at::Tensor self_ = at::detail::make_tensor<SpyreTensorImpl>(
      c10::Storage(self.storage()), self.key_set(), self.dtype());
  auto* spyre_tensor_impl_ =
      static_cast<SpyreTensorImpl*>(self_.unsafeGetTensorImpl());
  spyre_tensor_impl_->set_storage_offset(self.storage_offset() +
                                         offset_increment);
  spyre_tensor_impl_->set_sizes_and_strides(size, stride);
  spyre_tensor_impl_->spyre_layout = stl;
  if (stl.equals_ignoring_valid_elements(orig_stl)) {
    spyre_tensor_impl_->dma_sizes = orig_impl->dma_sizes;
    spyre_tensor_impl_->dma_strides = orig_impl->dma_strides;
    // As in as_strided_with_layout: only here do dma_sizes/dma_strides still
    // describe the original allocation, so the intact check stays meaningful.
    // The else branch refuses a reserved tensor.
    spyre_tensor_impl_->reserved_dims = orig_impl->reserved_dims;
  } else {
    check_layout_change_of_reserved(orig_impl, stl);
    spyre_tensor_impl_->dma_sizes = size.vec();
    spyre_tensor_impl_->dma_strides = stride.vec();
  }
  return self_;
}

at::Tensor spyre_alias(const at::Tensor& self) {
  return spyre_alias_with_sizes_and_strides(self, self.sym_sizes(),
                                            self.sym_strides());
}

at::Tensor spyre_unfold(const at::Tensor& self, int64_t dimension, int64_t size,
                        int64_t step) {
  // Normalize negative dimension
  auto ndim = self.dim();
  dimension = c10::maybe_wrap_dim(dimension, ndim);

  // Validate parameters
  auto dim_size = self.size(dimension);
  TORCH_CHECK(size > 0, "unfold: size must be positive, got ", size);
  TORCH_CHECK(step > 0, "unfold: step must be positive, got ", step);
  TORCH_CHECK(size <= dim_size, "unfold: maximum size for tensor at dimension ",
              dimension, " is ", dim_size, " but size is ", size);

  // Compute new sizes
  std::vector<int64_t> new_sizes(self.sizes().begin(), self.sizes().end());
  int64_t num_slices = (dim_size - size) / step + 1;
  new_sizes[dimension] = num_slices;
  new_sizes.push_back(size);

  // Compute new strides
  std::vector<int64_t> new_strides(self.strides().begin(),
                                   self.strides().end());
  int64_t original_stride = self.stride(dimension);
  new_strides[dimension] = original_stride * step;
  new_strides.push_back(original_stride);

  auto orig_impl = spyre_impl_or_reject(self, "a view", kViewAdvice);
  check_sharded_view(self, new_sizes, new_strides, self.storage_offset());
  at::Tensor result = at::detail::make_tensor<SpyreTensorImpl>(
      c10::TensorImpl::VIEW, c10::Storage(self.storage()), self.key_set(),
      self.dtype());
  at::native::setStrided(result, c10::IntArrayRef(new_sizes),
                         c10::IntArrayRef(new_strides), self.storage_offset());

  auto* result_impl =
      static_cast<SpyreTensorImpl*>(result.unsafeGetTensorImpl());
  result_impl->spyre_layout = orig_impl->spyre_layout;
  result_impl->dma_sizes = orig_impl->dma_sizes;
  result_impl->dma_strides = orig_impl->dma_strides;
  // As in spyre_alias_with_sizes_and_strides. unfold always adds a dim, so the
  // view is never intact: get_reserved_dims() returns nullopt and resize_
  // raises instead of taking the unreserved path (#6513).
  result_impl->reserved_dims = orig_impl->reserved_dims;

  return result;
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("view", TORCH_FN(spyre_view));
  m.impl("_unsafe_view", TORCH_FN(spyre__unsafe_view));
  m.impl("_reshape_alias", TORCH_FN(spyre_reshape_alias));
  m.impl("alias", TORCH_FN(spyre_alias));
  m.impl("as_strided", TORCH_FN(spyre_as_strided));
  m.impl("as_strided_", TORCH_FN(spyre_as_strided_));
  m.impl("unfold", TORCH_FN(spyre_unfold));
}

}  // namespace spyre
