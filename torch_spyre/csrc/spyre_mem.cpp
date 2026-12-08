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

#include "spyre_mem.h"

#include <ATen/EmptyTensor.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <ATen/native/Resize.h>
#include <ATen/ops/set_cpu_dispatch.h>
#include <c10/core/MemoryFormat.h>
#include <c10/core/TensorOptions.h>
#include <c10/util/ArrayRef.h>
#include <pybind11/pybind11.h>
#include <torch/library.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "logging.h"
#include "module.h"
#include "spyre_allocator.h"
#include "spyre_composite_address.h"
#include "spyre_storage_impl.h"
#include "spyre_stream.h"
#include "spyre_tensor_impl.h"
#include "types_mapping.h"

namespace py = pybind11;

namespace spyre {

namespace {

// Contiguous (row-major) element strides over the device sizes.
std::vector<int64_t> contiguous_device_strides(const SpyreTensorLayout& stl) {
  std::vector<int64_t> strides(stl.device_size.size(), 1);
  int64_t running = 1;
  for (int i = static_cast<int>(strides.size()) - 1; i >= 0; i--) {
    strides[i] = running;
    running *= stl.device_size[i];
  }
  return strides;
}

auto is_ea_staggered(const ElementArrangement ea) -> bool {
  return ea == ElementArrangement::DL16_TO_FP32 ||
         ea == ElementArrangement::FP32_TO_DL16 ||
         ea == ElementArrangement::QFP8CH;
}

/**
 * DL16_TO_FP32: host col = pair*64 + group*8 + stick_in_pair*4 + elem.
 *
 * Fills the logical split of the stick dim coordinate (sub_elems, innermost
 * first) and the stride of each piece in the device column space (sub_stride).
 */
void ea_shuffle_fp16tofp32(int64_t elems_per_stick, int64_t sticks,
                           int64_t elems_per_group, int64_t sticks_per_pair,
                           std::vector<int64_t>& sub_elems,
                           std::vector<int64_t>& sub_stride) {
  sub_elems = {elems_per_group, sticks_per_pair,
               elems_per_stick / elems_per_group, sticks / sticks_per_pair};
  sub_stride = {1, elems_per_stick, elems_per_group,
                sticks_per_pair * elems_per_stick};
}

/**
 * FP32_TO_DL16: host col = stick*64 + half*32 + group*4 + elem.
 * QFP8CH:       host col = stick*128 + half*64 + group*8 + elem.
 *
 * Inside a stick the groups of the two halves alternate: device col =
 * stick*eps + group*(2*elems_per_group) + half*elems_per_group + elem. QFP8CH
 * is the same interleave with 8-element groups, because quantizing two fp16
 * sticks of 64 elements into one fp8 stick of 128 alternates 8-element chunks
 * of the two.
 *
 * Same outputs as ea_shuffle_fp16tofp32.
 */
void ea_shuffle_fp32tofp16(int64_t elems_per_stick, int64_t sticks,
                           int64_t elems_per_group, int64_t halves_per_stick,
                           std::vector<int64_t>& sub_elems,
                           std::vector<int64_t>& sub_stride) {
  const int64_t groups_per_half =
      elems_per_stick / elems_per_group / halves_per_stick;
  sub_elems = {elems_per_group, groups_per_half, halves_per_stick, sticks};
  sub_stride = {1, halves_per_stick * elems_per_group, elems_per_group,
                elems_per_stick};
}

/**
 * Describes the boundary adjustment needed when the host's valid width
 * doesn't fill a whole number of stick *pairs* (DL16_TO_FP32 only). The
 * shuffle must run at `padded_width`; `boundary_dcsi` moves data between
 * that padded extent and the host's real `valid_width`.
 *   - D2H (restore): boundary_dcsi slices padded -> valid  (post_slice_dcsi_)
 *   - H2D (apply):    boundary_dcsi expands valid -> padded (pre_expand_dcsi_,
 *                     zero-filling the pad region)
 */
struct EaPairBoundary {
  bool needed = false;
  int64_t valid_width = 0;
  int64_t padded_width = 0;
  int stick_host_dim = -1;  // index into the (PyTorch ordered) host sizes
  DataConversionStrideInfo boundary_dcsi;
};

auto make_width_boundary_dcsi(int64_t outer_count, int64_t padded_width,
                              int64_t valid_width, bool padded_is_src)
    -> DataConversionStrideInfo {
  DataConversionStrideInfo dcsi;
  dcsi.size_ = {valid_width, outer_count};  // innermost first
  dcsi.offset_src_ = 0;
  dcsi.offset_dst_ = 0;
  dcsi.stride_src_ = {1, padded_is_src ? padded_width : valid_width};
  dcsi.stride_dst_ = {1, padded_is_src ? valid_width : padded_width};
  return dcsi;
}

/**
 * Inverts a shuffle given as (sub_elems, sub_stride). The strides must be the
 * place values of some ordering of the pieces (true for both staggers).
 * Sorting the pieces by stride gives the radix order of the staggered
 * coordinate, and the old place values become the new strides.
 */
void ea_invert_shuffle(std::vector<int64_t>& sub_elems,
                       std::vector<int64_t>& sub_stride) {
  const size_t n = sub_elems.size();
  std::vector<int64_t> place(n, 1);
  for (size_t m = 1; m < n; m++) place[m] = place[m - 1] * sub_elems[m - 1];

  std::vector<size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return sub_stride[a] < sub_stride[b];
  });

  std::vector<int64_t> inv_elems(n), inv_stride(n);
  for (size_t k = 0; k < n; k++) {
    inv_elems[k] = sub_elems[order[k]];
    inv_stride[k] = place[order[k]];
  }
  sub_elems = std::move(inv_elems);
  sub_stride = std::move(inv_stride);
}

/**
 * Fills `dim` (the stick dim) with the permutation between the STANDARD
 * element arrangement and the staggered one of `stl`, for Dimwise_ea
 * (DataConvertOpFuncs::GENERAL_SHUFFLE). Let c be the standard (host order)
 * coordinate and p(c) = sum(digit_m(c) * subStride_[m]), digits taken in mixed
 * radix over subElems_ (innermost first). p(c) is the staggered coordinate.
 *
 *   - D2H (restore): the entry goes to input_dimwise_ea_ and the engine
 *     computes out[layout(c)] = in[layout(p(c))].
 *   - H2D (apply): the entry goes to output_dimwise_ea_ and the engine
 *     computes out[layout(p(c))] = in[layout(c)].
 *
 * The entry itself does not depend on the copy direction. The DCSIs are not
 * touched.
 *
 * The permutation covers the allocated (padded) extent of the stick dim, so a
 * partial last stick needs no special case. If `stl` is DL16_TO_FP32 and
 * `host_valid_width` needs an odd number of sticks, the last pair straddles
 * real data and padding: the shuffle is built at the padded (even-pair)
 * extent, and `boundary` is filled with the slice/expand needed to reconcile
 * that with the host's real width. The caller must splice
 * `boundary.boundary_dcsi` into post_slice_dcsi_ (D2H) or pre_expand_dcsi_
 * (H2D), and use `boundary.padded_width` (not host_valid_width) when sizing
 * the main dcsi_'s walk over this dim.
 *
 * @param stl SpyreTensorLayout describing the element arrangement.
 * @param device_elem_stride Device stride of one element inside a stick.
 * @param device_stick_stride Device stride between two sticks.
 * @param allocated_sticks Number of sticks allocated along the stick dim.
 * @param host_valid_width Real (unpadded) element width of the stick host dim.
 * @param outer_count Product of the host sizes outside the stick host dim.
 * @param dim Entry of the stick dim, filled by this function.
 * @param invert True for H2D (apply), false for D2H (restore).
 * @param boundary Pair-straddle adjustment, filled by this function.
 */
void ea_shuffle(const SpyreTensorLayout& stl, int64_t device_elem_stride,
                int64_t device_stick_stride, int64_t allocated_sticks,
                int64_t host_valid_width, int64_t outer_count,
                perdim_element_arrangement& dim, bool invert,
                EaPairBoundary& boundary) {
  constexpr int64_t kSticksPerPair = 2;
  constexpr int64_t kHalvesPerStick = 2;

  const ElementArrangement ea = stl.element_arrangement;
  TORCH_CHECK(is_ea_staggered(ea),
              "Element arrangement expected DL16_TO_FP32, FP32_TO_DL16 or "
              "QFP8CH, got: ",
              elementArrangementToString(ea));
  const int64_t kElemsPerGroup = ea == ElementArrangement::QFP8CH ? 8 : 4;

  const int64_t elems_per_stick = stl.elems_per_stick();
  TORCH_CHECK(elems_per_stick > 0 &&
                  elems_per_stick % (kSticksPerPair * kElemsPerGroup) == 0,
              "Unsupported stick size ", elems_per_stick,
              " for element arrangement ", elementArrangementToString(ea));
  TORCH_CHECK(allocated_sticks > 0, "No sticks allocated for ",
              elementArrangementToString(ea), " element arrangement");

  boundary = EaPairBoundary{};
  if (ea == ElementArrangement::DL16_TO_FP32) {
    TORCH_CHECK(allocated_sticks % kSticksPerPair == 0,
                "DL16_TO_FP32 element arrangement requires whole stick pairs "
                "along the stick dimension, but ",
                allocated_sticks, " sticks are allocated");
    const int64_t valid_sticks =
        (host_valid_width + elems_per_stick - 1) / elems_per_stick;
    // Only an odd valid-stick count makes a pair straddle real data and pure
    // padding. A partial last stick with an even valid-stick count (e.g. 44,
    // 63, 100) stays inside whole pairs and needs no boundary.
    if (valid_sticks % kSticksPerPair != 0) {
      TORCH_CHECK(allocated_sticks == valid_sticks + 1,
                  "Unexpected padding for DL16_TO_FP32: valid_sticks=",
                  valid_sticks, " allocated_sticks=", allocated_sticks);
      const int64_t padded_width = allocated_sticks * elems_per_stick;
      boundary.needed = true;
      boundary.valid_width = host_valid_width;
      boundary.padded_width = padded_width;
      // D2H restore (!invert): the shuffle output is padded, the host wants the
      //   valid width, so slice with the padded side as the source.
      // H2D apply (invert): the host input is valid, the shuffle wants padded,
      //   so expand with the padded side as the destination.
      boundary.boundary_dcsi =
          make_width_boundary_dcsi(outer_count, padded_width, host_valid_width,
                                   /*padded_is_src=*/!invert);
    }
  }

  dim.dimShape_ = allocated_sticks * elems_per_stick;
  dim.cumElemsBefore_ = {1, elems_per_stick};
  dim.cumOffset_ = {device_elem_stride, device_stick_stride};

  if (ea == ElementArrangement::DL16_TO_FP32) {
    ea_shuffle_fp16tofp32(elems_per_stick, allocated_sticks, kElemsPerGroup,
                          kSticksPerPair, dim.subElems_, dim.subStride_);
  } else {
    // FP32_TO_DL16 and QFP8CH: the halves of each stick interleave.
    ea_shuffle_fp32tofp16(elems_per_stick, allocated_sticks, kElemsPerGroup,
                          kHalvesPerStick, dim.subElems_, dim.subStride_);
  }

  if (invert) {
    ea_invert_shuffle(dim.subElems_, dim.subStride_);
  }
}

/**
 * Entry that leaves the coordinate of a host dim unchanged and lays it out over
 * the device dims `tiles` (innermost first, as stored in the tile map).
 * Device dims of size 1 are skipped.
 */
auto identity_dim_ea(const std::vector<int>& tiles,
                     const std::vector<int64_t>& device_size,
                     const std::vector<int64_t>& device_strides)
    -> perdim_element_arrangement {
  perdim_element_arrangement dim;
  dim.dimShape_ = 1;
  for (const int tile : tiles) {
    if (device_size[tile] == 1) continue;
    dim.cumElemsBefore_.push_back(dim.dimShape_);
    dim.cumOffset_.push_back(device_strides[tile]);
    dim.dimShape_ *= device_size[tile];
  }
  dim.subElems_ = {dim.dimShape_};
  dim.subStride_ = {1};
  return dim;
}

/*
 * Fills out size and strides for each device dimension of the layout.
 *
 * The number of elements moved along each device dim comes from
 * stl.valid_elements:
 *   - singleton {j}: min(count, device_size[j]);
 *   - stick pair {outer, inner} holding V elements: inner moves
 *     min(V, inner_size) and outer moves V / inner_size full rows. When
 *     V % inner_size != 0 the last, partial row is a second descriptor.
 * A dim with stride_map == 0 (a broadcast or a size-1/sparse dim) is capped by
 * its key like any other: its count says how many of its elements exist. A
 * layout that needs the whole broadcast extent moved must say so with a count
 * equal to that extent.
 *
 * A staggered element arrangement (DL16_TO_FP32, FP32_TO_DL16) does not change
 * these descriptors. It is described by dimwise_ea, with one entry per device
 * dim, outermost first. The stick pair's shuffle covers both of its dims, so
 * it sits on the entry of the inner dim; the entry of the outer dim is empty.
 *
 * @param cpu_offset: storage offset of the CPU tensor
 * @param device_offset: storage offset of the dev tensor
 * @param stl: SpyreTensorLayout of dev tensor
 * @param host2device: direction of data conversion
 * @param dimwise_ea: receives the element arrangement permutation, one entry
 *                    per device dim (outermost first). The caller puts it on
 *                    the input side for D2H (restore) and on the output side
 *                    for H2D (apply). Left empty unless the layout is
 *                    staggered.
 * @return description of data conversion
 */
auto get_device_stride_infos(
    int64_t cpu_offset, int64_t device_offset, const SpyreTensorLayout& stl,
    bool host2device, std::vector<perdim_element_arrangement>& dimwise_ea,
    EaPairBoundary& boundary) -> std::vector<DataConversionStrideInfo> {
  for (const int64_t size : stl.device_size) {
    TORCH_CHECK(size >= 0, "Invalid device size ", size);
  }
  const int device_rank = static_cast<int>(stl.device_size.size());
  const std::vector<int64_t> device_strides = contiguous_device_strides(stl);
  // Every stride is non-negative after construction. A zero stride is a
  // broadcast or a size-1 dim.
  std::vector<int64_t> host_strides = stl.stride_map;
  std::vector<int64_t> sizes = stl.device_size;
  boundary = EaPairBoundary{};

  for (const auto& [dims, count] : stl.valid_elements) {
    if (dims.size() != 1) continue;
    const int64_t j = dims[0];
    // This includes stride-0 dims (a broadcast or a size-1/sparse dim): only
    // the valid count says how many of their elements exist.
    sizes[j] = std::min(count, stl.device_size[j]);
  }

  // The first stick pair with a partial last row, if any: that row covers one
  // outer index and `count % inner_size` inner elements, after the full rows.
  const std::vector<StickPair> pairs = stick_pairs(stl);
  std::optional<StickPair> partial_pair;
  for (const StickPair& pair : pairs) {
    const int64_t inner_size = stl.device_size[pair.inner];
    TORCH_CHECK(inner_size > 0, "Invalid device size ", inner_size,
                " for device dimension ", pair.inner);
    sizes[pair.inner] = std::min(pair.valid_count, inner_size);
    sizes[pair.outer] = pair.valid_count / inner_size;
    if (pair.valid_count % inner_size != 0) {
      TORCH_CHECK(!partial_pair.has_value(),
                  "valid_elements has more than one partial stick row");
      partial_pair = pair;
    }
  }

  // EA shuffle: one entry per device dim, outermost first.
  dimwise_ea.clear();
  if (is_ea_staggered(stl.element_arrangement)) {
    TORCH_CHECK(stl.device_dtype == DataFormats::IEEE_FP32 ||
                    stl.device_dtype == DataFormats::IEEE_FP16 ||
                    stl.device_dtype == DataFormats::IEEE_INT64 ||
                    stl.device_dtype == DataFormats::IEEE_INT32 ||
                    stl.device_dtype == DataFormats::SEN169_FP16 ||
                    stl.device_dtype == DataFormats::SEN143_FP8 ||
                    stl.device_dtype == DataFormats::SEN152_FP8,
                "EA shuffle unsupported dtype, got: ", stl.device_dtype,
                " (element arrangement: ",
                elementArrangementToString(stl.element_arrangement), ")");

    constexpr int64_t kSticksPerPair = 2;
    const int64_t elems_per_stick = stl.elems_per_stick();
    const bool is_dl16_to_fp32 =
        stl.element_arrangement == ElementArrangement::DL16_TO_FP32;
    const int64_t align_elems =
        is_dl16_to_fp32 ? kSticksPerPair * elems_per_stick : elems_per_stick;
    TORCH_CHECK(
        cpu_offset % align_elems == 0,
        "Staggered EA does not support a host storage offset that is not "
        "aligned to a stick ",
        is_dl16_to_fp32 ? "pair " : "", "boundary (got cpu_offset=", cpu_offset,
        ", alignment=", align_elems, ")");

    // The stick is the inner dim of the stick pair. A single stick with no
    // count dim has no pair; its element count is the inner singleton.
    const int stick_elem_dim = device_rank - 1;
    const auto stick_pair = std::find_if(
        pairs.begin(), pairs.end(),
        [&](const StickPair& p) { return p.inner == stick_elem_dim; });
    const bool has_stick_count = stick_pair != pairs.end();
    const int stick_count_dim = has_stick_count ? stick_pair->outer : -1;
    const int64_t valid_width =
        has_stick_count ? stick_pair->valid_count : sizes[stick_elem_dim];
    const int64_t allocated_sticks =
        has_stick_count ? stl.device_size[stick_count_dim] : 1;

    for (int k = 0; k < device_rank; k++) {
      const std::vector<int> tiles =
          k == stick_count_dim ? std::vector<int>{} : std::vector<int>{k};
      dimwise_ea.push_back(
          identity_dim_ea(tiles, stl.device_size, device_strides));
    }

    // The rows the stick pair is repeated over: the valid counts of the other
    // singleton keys.
    int64_t outer_count = 1;
    for (const auto& [dims, count] : stl.valid_elements) {
      if (dims.size() == 1 && dims[0] != stick_elem_dim &&
          dims[0] != stick_count_dim) {
        outer_count *= count;
      }
    }

    ea_shuffle(stl, device_strides[stick_elem_dim],
               has_stick_count ? device_strides[stick_count_dim] : 0,
               allocated_sticks, valid_width, outer_count,
               dimwise_ea[stick_elem_dim], host2device, boundary);
    if (boundary.needed) {
      // An odd number of valid sticks: walk whole stick pairs of the padded
      // extent. The caller splices the boundary DCI that slices (D2H) or
      // zero-pads (H2D) between the padded and the valid widths.
      TORCH_CHECK(has_stick_count,
                  "Staggered layout with padding needs a stick count dim");
      sizes[stick_elem_dim] = stl.device_size[stick_elem_dim];
      sizes[stick_count_dim] =
          boundary.padded_width / stl.device_size[stick_elem_dim];
      partial_pair.reset();
      // Non-stick dims whose stride steps over a whole valid row move to the
      // padded row length, so the padded buffer is addressed consistently.
      for (int k = 0; k < device_rank; k++) {
        if (k == stick_count_dim || k == stick_elem_dim) continue;
        const int64_t stride = stl.stride_map[k];
        if (stride < valid_width) continue;
        TORCH_CHECK(stride % valid_width == 0, "Cannot rescale stride ", stride,
                    " to the padded stick width ", boundary.padded_width);
        host_strides[k] = stride / valid_width * boundary.padded_width;
      }
    }
  }

  // Builds one descriptor. The descriptors list the innermost device dim
  // first, the reverse of PyTorch ordering.
  const auto make_info = [&](std::vector<int64_t> info_sizes,
                             int64_t host_offset, int64_t device_off) {
    DataConversionStrideInfo info;
    info.size_ = std::move(info_sizes);
    info.stride_src_ = host2device ? host_strides : device_strides;
    info.stride_dst_ = host2device ? device_strides : host_strides;
    info.offset_src_ = host2device ? host_offset : device_off;
    info.offset_dst_ = host2device ? device_off : host_offset;
    std::reverse(info.size_.begin(), info.size_.end());
    std::reverse(info.stride_src_.begin(), info.stride_src_.end());
    std::reverse(info.stride_dst_.begin(), info.stride_dst_.end());
    return info;
  };

  std::vector<DataConversionStrideInfo> stride_infos;
  // With no full row (valid count below one stick) only the partial row moves.
  const bool has_full_rows = std::none_of(sizes.begin(), sizes.end(),
                                          [](int64_t s) { return s == 0; });
  if (has_full_rows) {
    stride_infos.push_back(make_info(sizes, cpu_offset, device_offset));
  }

  if (partial_pair) {
    const int64_t full_rows = sizes[partial_pair->outer];
    std::vector<int64_t> partial_sizes = sizes;
    partial_sizes[partial_pair->inner] =
        partial_pair->valid_count % stl.device_size[partial_pair->inner];
    partial_sizes[partial_pair->outer] = 1;
    stride_infos.push_back(make_info(
        std::move(partial_sizes),
        cpu_offset + full_rows * host_strides[partial_pair->outer],
        device_offset + full_rows * device_strides[partial_pair->outer]));
  }
  return stride_infos;
}

// Element offset into the device_size coordinate space for a tensor whose
// storage offset is `storage_offset` elements.
int64_t device_offset_for_storage_offset(const SpyreTensorLayout& stl,
                                         int64_t storage_offset) {
  const int device_rank = static_cast<int>(stl.stride_map.size());
  const std::vector<int64_t> device_strides = contiguous_device_strides(stl);
  const int64_t device_elements = c10::multiply_integers(stl.device_size);

  // Walk the device dims from the coarsest host stride down, peeling off whole
  // multiples of each stride. Size-1 and non-positive-stride dims carry no
  // offset; of two dims sharing a stride only the stick (last) dim may be > 1.
  std::map<int64_t, int, std::greater<int64_t>> stride_map_to_j;
  for (int i = 0; i < device_rank; i++) {
    if (stl.stride_map[i] <= 0 || stl.device_size[i] <= 1) continue;
    if (stride_map_to_j.contains(stl.stride_map[i])) {
      TORCH_CHECK(i == (device_rank - 1),
                  "Invalid device sizes and stride map. Expected only 1 non-1 ",
                  "device_size value for stride_map value ", stl.stride_map[i],
                  ", got: ", stl.device_size[i], " and ",
                  stl.device_size[stride_map_to_j[stl.stride_map[i]]]);
      continue;
    }
    stride_map_to_j.insert({stl.stride_map[i], i});
  }

  int64_t device_offset = 0;
  int64_t remaining = storage_offset;
  for (const auto& [stride, index] : stride_map_to_j) {
    if (stride > remaining) continue;
    const int64_t slice = remaining / stride;
    device_offset += slice * device_strides[index];
    remaining -= slice * stride;
    if (remaining <= 0) break;
  }

  TORCH_CHECK(remaining == 0, "Invalid device tensor storage offset");
  TORCH_CHECK(device_offset < device_elements, "Invalid device storage offset");
  return device_offset;
}

// Device extent at each positive host stride of `stl`: the largest device_size
// among the device dims sharing that stride.
std::map<int64_t, int64_t> device_extent_by_stride(
    const SpyreTensorLayout& stl) {
  std::map<int64_t, int64_t> extent;
  for (size_t k = 0; k < stl.stride_map.size(); k++) {
    const int64_t stride = stl.stride_map[k];
    if (stride <= 0) continue;
    auto [it, inserted] = extent.emplace(stride, stl.device_size[k]);
    if (!inserted) it->second = std::max(it->second, stl.device_size[k]);
  }
  return extent;
}

// Layout stride -> number of elements the view takes at that stride, for the
// view dims that line up with the layout. Equal strides keep the larger size,
// since unsqueeze(-1) repeats the inner stride on a size-1 dim. A view dim
// above a stride the layout does not have (b.view(64, 8, 512) adds stride 4096
// over layout stride 512) leaves the layout's count, recorded as no cap.
std::map<int64_t, int64_t> view_size_at_stride(
    const std::map<int64_t, int64_t>& layout_extent,
    const std::vector<int64_t>& view_sizes,
    const std::vector<int64_t>& view_strides) {
  std::map<int64_t, int64_t> size_at_stride;
  for (size_t i = 0; i < view_sizes.size(); i++) {
    const int64_t stride = view_strides[i];
    // A size-1 view dim indexes nothing. Its stride can equal a layout stride
    // by coincidence (a batch dim of stride 2 * heads), so it must not cap the
    // layout dim at that stride.
    if (view_sizes[i] == 1) continue;
    if (stride <= 0 || !layout_extent.contains(stride)) continue;
    // A view dim above this stride that the layout lacks is foreign; size-1
    // view dims index nothing and never count as foreign.
    bool foreign_dim_above = false;
    for (size_t j = 0; j < view_strides.size(); j++) {
      if (view_sizes[j] != 1 && view_strides[j] > stride &&
          !layout_extent.contains(view_strides[j])) {
        foreign_dim_above = true;
      }
    }
    const int64_t size =
        foreign_dim_above ? std::numeric_limits<int64_t>::max() : view_sizes[i];
    auto [it, inserted] = size_at_stride.emplace(stride, size);
    if (!inserted) it->second = std::max(it->second, size);
  }
  return size_at_stride;
}

// True when the view holds every layout stride at its full device extent, so
// it is the whole allocation and no valid element lies outside it.
bool view_covers_layout(const std::map<int64_t, int64_t>& layout_extent,
                        const std::vector<int64_t>& view_sizes,
                        const std::vector<int64_t>& view_strides) {
  return std::ranges::all_of(layout_extent, [&](const auto& stride_extent) {
    for (size_t i = 0; i < view_sizes.size(); i++) {
      if (view_strides[i] == stride_extent.first &&
          view_sizes[i] == stride_extent.second) {
        return true;
      }
    }
    return false;
  });
}

// The count a valid_elements key keeps in the view. `finest` is the key's
// finest positive stride_map value (for a stick pair, the host stick stride).
int64_t capped_count(int64_t count, int64_t finest,
                     const std::map<int64_t, int64_t>& size_at_stride,
                     const std::vector<int64_t>& view_sizes,
                     const std::vector<int64_t>& view_strides) {
  // A view dim at this stride limits the count to its size.
  const auto size = size_at_stride.find(finest);
  if (size != size_at_stride.end()) return std::min(count, size->second);
  // The view has no dim at this stride. A stick key (finest stride 1) is then
  // indexed away. Any other key is still covered only when the view dims below
  // this stride hold the count * finest host elements it spans (a flattened
  // view walks through them); the view's other dims, such as an index dim
  // removed by unbind, do not extend the key. Otherwise one element (or row)
  // remains.
  int64_t inner_numel = 1;
  for (size_t i = 0; i < view_sizes.size(); i++) {
    if (view_sizes[i] > 1 && view_strides[i] > 0 && view_strides[i] < finest) {
      inner_numel *= view_sizes[i];
    }
  }
  if (finest == 1 || inner_numel < count * finest) return 1;
  return count;
}

// Caps each valid_elements count of `stl` to what the view (view_sizes,
// view_strides) covers: a slice, or a view into a padded allocation, moves
// fewer elements than the layout describes. A key is matched to a view dim
// through its finest positive stride_map value.
void cap_valid_elements_to_view(SpyreTensorLayout& stl,
                                const std::vector<int64_t>& view_sizes,
                                const std::vector<int64_t>& view_strides) {
  const std::map<int64_t, int64_t> layout_extent = device_extent_by_stride(stl);
  if (view_covers_layout(layout_extent, view_sizes, view_strides)) return;
  const std::map<int64_t, int64_t> size_at_stride =
      view_size_at_stride(layout_extent, view_sizes, view_strides);

  for (auto& [dims, count] : stl.valid_elements) {
    // A stick pair {outer, inner} counts rows of the stick: the count is the
    // rows the view takes along the outer dim times the stick. Capping it as a
    // single stride would reduce it to the stick's own extent, one row.
    if (dims.size() == 2) {
      const int64_t outer_stride = stl.stride_map[dims[0]];
      const int64_t inner_stride = stl.stride_map[dims[1]];
      const auto rows = size_at_stride.find(outer_stride);
      const auto stick = size_at_stride.find(inner_stride);
      // Rows times the stick only when the view takes whole sticks; a view that
      // takes part of a stick (or none of it) falls through to the rule below.
      if (outer_stride > 0 && rows != size_at_stride.end() &&
          rows->second != std::numeric_limits<int64_t>::max() &&
          stick != size_at_stride.end() &&
          stick->second == stl.device_size[dims[1]]) {
        count = std::min(count, rows->second * stl.device_size[dims[1]]);
        continue;
      }
      // No view dim at the outer stride (a flattened view covers the rows
      // through its stick-stride dim): the single-stride rule below applies.
    }
    std::optional<int64_t> finest;
    for (const int64_t d : dims) {
      const int64_t stride = stl.stride_map[d];
      if (stride > 0 && (!finest || stride < *finest)) finest = stride;
    }
    if (finest)
      count = capped_count(count, *finest, size_at_stride, view_sizes,
                           view_strides);
  }
}

// Maps each device stride that equals a view stride to the host stride of that
// view dim (the smaller of the two). Dims of size 1 and sparse or broadcast
// dims are left alone. Shared by the H2D and D2H descriptor paths.
void rebase_view_strides(std::vector<int64_t>& stride_map,
                         const SpyreTensorLayout& stl,
                         const std::vector<int64_t>& cpu_strides,
                         const std::vector<int64_t>& view_strides) {
  for (size_t i = 0; i < stride_map.size(); i++) {
    if (stl.stride_map[i] < 1 || stl.device_size[i] == 1) continue;
    for (size_t k = 0; k < view_strides.size(); k++) {
      if (view_strides[k] == stl.stride_map[i] && cpu_strides[k] > 0) {
        stride_map[i] = std::min(stl.stride_map[i], cpu_strides[k]);
        break;
      }
    }
  }
}

// Returns stl.stride_map re-expressed in the strides of a host source tensor
// that differs from the device view by expansion or slicing.
//
// A device dim j tiled from host dim i has
//   stride_map[j] = step * view_strides[i],
// where step is how many elements of dim i one index of j covers. The same
// step on the host is step * cpu_strides[i]. Converting each entry this way
// handles a sliced host dim of any width and a dense one alike (scaling by the
// ratio of whole rows truncated a non-whole ratio, issue 6326). An expanded
// host dim converts to 0.
std::vector<int64_t> stride_map_for_host_strides(
    const SpyreTensorLayout& stl, const std::vector<int64_t>& view_sizes,
    const std::vector<int64_t>& cpu_strides,
    const std::vector<int64_t>& view_strides) {
  std::vector<int64_t> stride_map = stl.stride_map;
  for (size_t j = 0; j < stride_map.size(); j++) {
    const int64_t device_stride = stl.stride_map[j];
    // Broadcast and size-1 device dims carry no host stride to convert.
    if (device_stride <= 0 || stl.device_size[j] == 1) continue;
    // The host dim tiled into device dim j is the one with the largest view
    // stride not above the device stride. Size-1 and expanded dims are skipped.
    int64_t host_dim = -1;
    for (size_t i = 0; i < view_strides.size(); i++) {
      if (view_sizes[i] == 1 || view_strides[i] <= 0) continue;
      if (view_strides[i] > device_stride) continue;
      if (host_dim < 0 || view_strides[i] > view_strides[host_dim]) {
        host_dim = static_cast<int64_t>(i);
      }
    }
    if (host_dim < 0) continue;
    const int64_t view_stride = view_strides[host_dim];
    TORCH_CHECK(device_stride % view_stride == 0, "Invalid stride map entry ",
                device_stride, " for device dimension ", j,
                ": not a multiple of host dimension ", host_dim,
                "'s device stride ", view_stride);
    stride_map[j] = device_stride / view_stride * cpu_strides[host_dim];
  }
  return stride_map;
}

// Descriptor for the FP8 [2, 64]-stick layout (QFP8WT), whose stick is
// interleaved in a way the generic stride description cannot express. Fills
// the DCI's descriptors and shapes.
//
// The tensor is [K, N], or [..., K, N] with up to two leading batch dims (a
// paged KV cache); one descriptor is emitted per [K, N] matrix. Host element
// addresses come from the host tensor's own strides, so transposed or
// otherwise non-contiguous host views are read and written in logical order.
// The device side must be a whole allocation: a view into a batched QFP8WT
// tensor is rejected, because the allocation's batch geometry (which fixes the
// strip stride) is not recorded.
void fill_qfp8wt_dci(DataConversionInfo& dci, int64_t elems_per_stick,
                     const at::Tensor& cpu_tensor, const at::Tensor& dev_tensor,
                     std::vector<int64_t> device_sizes, int64_t cpu_offset,
                     bool host2device) {
  const std::vector<int64_t> host_tensor_sizes = cpu_tensor.sizes().vec();
  const std::vector<int64_t> host_tensor_strides = cpu_tensor.strides().vec();
  const size_t full_rank = host_tensor_sizes.size();
  TORCH_CHECK(full_rank >= 2 && full_rank <= 4,
              "QFP8WT host transfers support tensors of rank 2 to 4, got ",
              full_rank);
  // Reverse PyTorch ordering: cpu_sizes = [N, K, batch...].
  std::vector<int64_t> cpu_sizes = host_tensor_sizes;
  std::reverse(cpu_sizes.begin(), cpu_sizes.end());
  std::reverse(device_sizes.begin(), device_sizes.end());

  const int64_t si = 2;
  const int64_t so = elems_per_stick / si;
  const int64_t N = cpu_sizes[0];
  const int64_t K = cpu_sizes[1];

  // Expanded device shape per [K, N] matrix: [si, so, K/si, N/so]
  TORCH_CHECK(K % si == 0, "QFP8WT K=", K, " must be divisible by si=", si);
  TORCH_CHECK(N % so == 0, "QFP8WT N=", N, " must be divisible by so=", so);
  const int64_t dim2 = K / si;
  const int64_t dim3 = N / so;

  // Element [k, n] with k = d2*si + a, n = d3*so + b sits at host offset
  // a*sK + b*sN + d2*(si*sK) + d3*(so*sN), where sK, sN are the host strides
  // of K and N.
  const int64_t sK = host_tensor_strides[full_rank - 2];
  const int64_t sN = host_tensor_strides[full_rank - 1];
  const std::vector<int64_t> host_strides = {sK, sN, si * sK, so * sN};

  // The device interleaves the matrices of a batched tensor with their
  // N-strips, in this order (outermost first):
  //   [outer batch dims] [N-strip] [last batch dim] [K/si] [stick]
  // ignoring batch dims of extent 1, so one [K, N] matrix is not contiguous:
  // consecutive N-strips of it are dst3 apart.
  const int64_t matrix_stride = dim2 * elems_per_stick;
  int64_t last_batch_extent = 1;
  for (size_t d = 0; d + 2 < full_rank; ++d) {
    if (host_tensor_sizes[d] > 1) last_batch_extent = host_tensor_sizes[d];
  }
  const int64_t dst3 = last_batch_extent * matrix_stride;
  const std::vector<int64_t> device_strides = {1, si, elems_per_stick, dst3};

  TORCH_CHECK(dev_tensor.storage_offset() == 0,
              "QFP8WT host transfers must cover a whole allocation, got "
              "storage offset ",
              dev_tensor.storage_offset());

  const size_t batch_rank = full_rank - 2;
  int64_t batch = 1;
  for (size_t d = 0; d < batch_rank; ++d) batch *= host_tensor_sizes[d];

  // One DataConversionStrideInfo per batch element so each independent
  // [K, N] matrix is transferred with the correct 2D-stick interleave.
  dci.dcsi_.reserve(static_cast<size_t>(batch));
  for (int64_t b = 0; b < batch; ++b) {
    // Unravel b over the batch dims (row-major) to get the host element
    // offset and the matrix's index in the allocation.
    int64_t host_batch_offset = 0;
    int64_t dev_matrix_index = 0;
    int64_t matrix_weight = 1;
    int64_t rem = b;
    for (size_t d = batch_rank; d-- > 0;) {
      const int64_t idx = rem % host_tensor_sizes[d];
      host_batch_offset += idx * host_tensor_strides[d];
      dev_matrix_index += idx * matrix_weight;
      matrix_weight *= host_tensor_sizes[d];
      rem /= host_tensor_sizes[d];
    }
    const int64_t outer = dev_matrix_index / last_batch_extent;
    const int64_t last = dev_matrix_index % last_batch_extent;
    const int64_t device_matrix_offset =
        outer * dim3 * dst3 + last * matrix_stride;
    DataConversionStrideInfo dcsi;
    dcsi.size_ = {si, so, dim2, dim3};
    dcsi.stride_src_ = host2device ? host_strides : device_strides;
    dcsi.stride_dst_ = host2device ? device_strides : host_strides;
    dcsi.offset_src_ =
        host2device ? cpu_offset + host_batch_offset : device_matrix_offset;
    dcsi.offset_dst_ =
        host2device ? device_matrix_offset : cpu_offset + host_batch_offset;
    dci.dcsi_.push_back(dcsi);
  }

  // H2D produces the expanded device shape including the batch dims; D2H
  // produces the host shape (all dims reversed).
  std::vector<int64_t> expanded_dev_shape = {si, so, dim2, dim3};
  for (size_t i = 2; i < cpu_sizes.size(); ++i)
    expanded_dev_shape.push_back(cpu_sizes[i]);
  dci.output_shape_ = host2device ? expanded_dev_shape : cpu_sizes;
  dci.input_shape_ = host2device ? cpu_sizes : device_sizes;
}

}  // namespace

// Validates the dtypes of a transfer and fills the source and destination
// data formats of `dci`. Refuses any combination the backend cannot convert.
void set_dtype_formats(DataConversionInfo& dci, const at::Tensor& cpu_tensor,
                       const at::Tensor& dev_tensor,
                       const SpyreTensorLayout& stl, bool host2device) {
  const auto cpu_str_type = torchScalarToString[cpu_tensor.scalar_type()];
  const auto dev_str_type = torchScalarToString[dev_tensor.scalar_type()];
  const auto [cpu_format_host, cpu_format_dev] =
      stringToDTDataFormatPair(cpu_str_type);
  TORCH_CHECK(cpu_format_host != DataFormats::INVALID &&
                  cpu_format_dev != DataFormats::INVALID,
              "Unsupported CPU tensor dtype for DMA transfer: ", cpu_str_type);

  // stl.device_dtype is the authoritative on-device element format.  For bool
  // tensors it may differ from the type-map default (SEN169_FP16): an fp32
  // comparison result is physically stored as IEEE_FP32 (32 elems/stick).
  //
  // IEEE_FP32 bool tensors are on-device intermediates produced by the
  // compiler; they are always read D2H and never written H2D.  Guard against
  // that assumption being violated so a future regression fails loudly rather
  // than silently transferring data with the wrong element size.
  TORCH_CHECK(
      !(host2device && dev_tensor.scalar_type() == c10::ScalarType::Bool &&
        stl.device_dtype == DataFormats::IEEE_FP32),
      "Unexpected H2D transfer to a bool tensor with IEEE_FP32 device format; "
      "fp32-format bool tensors are on-device intermediates and should never "
      "be H2D transfer destinations");
  dci.dci_dsName_ = "DCI-Tensor-0";
  dci.isHostToSen_ = host2device;
  dci.dataformat_src_ = host2device ? cpu_format_host : stl.device_dtype;
  dci.dataformat_dst_ = host2device ? stl.device_dtype : cpu_format_host;
  // deeptools reads/writes the host buffer as storage_bytes /
  // hostFormatBytes(cpu_format_host). When that width disagrees with PyTorch's
  // element size the access is out of bounds, and the resulting ConvertData
  // throw lands on the stream worker and shuts the stream down. Refuse up
  // front. quint8 still trips this: SENUINT32 claims 4 bytes for a 1-byte
  // buffer. Allocation is untouched: torch.distributed allocates uint8.
  const size_t host_bytes = hostFormatBytes(cpu_format_host);
  const size_t torch_bytes = c10::elementSize(cpu_tensor.scalar_type());
  TORCH_CHECK(host_bytes == 0 || host_bytes == torch_bytes,
              "Spyre backend does not support dtype ", cpu_tensor.scalar_type(),
              " for host transfers: its host data format declares ", host_bytes,
              " byte(s) per element but PyTorch stores ", torch_bytes,
              ". See https://github.com/torch-spyre/torch-spyre/issues/1588");
  TORCH_CHECK(
      isDCIConversionSupported(dci.dataformat_src_, dci.dataformat_dst_),
      "Unsupported DCI data format conversion: src=",
      static_cast<int>(dci.dataformat_src_),
      " dst=", static_cast<int>(dci.dataformat_dst_),
      " (cpu_type=", cpu_str_type, ", dev_type=", dev_str_type, ")");
}

namespace {
constexpr const char* kCopyAdvice =
    "Copy the original tensor, and take the dtype view on the CPU instead.";
constexpr const char* kSetAdvice =
    "set_ a Spyre tensor of the geometry you need instead.";

constexpr const char* kResizeAdvice = "Resize the original tensor instead.";
}  // namespace

/*
 * Generate description of data conversion for a tensor.
 *
 * @param cpu_tensor: CPU-side tensor (source for H2D, destination for D2H)
 * @param dev_tensor: device-side tensor (destination for H2D, source for D2H)
 * @param stl: SpyreTensorLayout of the device tensor
 * @param host2device: direction of the transfer
 * @return data conversion information
 */
auto generate_dci(const at::Tensor* cpu_tensor, const at::Tensor* dev_tensor,
                  SpyreTensorLayout stl, bool host2device)
    -> DataConversionInfo {
  DataConversionInfo dci{};
  set_dtype_formats(dci, *cpu_tensor, *dev_tensor, stl, host2device);

  const std::vector<int64_t> cpu_sizes = cpu_tensor->sizes().vec();
  const std::vector<int64_t> cpu_strides = cpu_tensor->strides().vec();
  const std::vector<int64_t> view_sizes = dev_tensor->sizes().vec();
  const std::vector<int64_t> view_strides = dev_tensor->strides().vec();

  // The logic below assumes the host and device tensors have the same sizes;
  // only their strides may differ (non-dense or overlapping source).
  TORCH_CHECK(cpu_sizes == view_sizes,
              "Invalid device sizes for host sizes. Expected: ", cpu_sizes,
              ", got: ", view_sizes);

  const int64_t cpu_offset = cpu_tensor->storage_offset();
  const int64_t device_offset =
      device_offset_for_storage_offset(stl, dev_tensor->storage_offset());

  // The device tensor is a slice when it starts mid-allocation or does not
  // hold every layout stride at its full device extent.
  const bool dev_sliced = dev_tensor->storage_offset() != 0 ||
                          !view_covers_layout(device_extent_by_stride(stl),
                                              view_sizes, view_strides);

  // Slices of an EA-shuffled tensor. dimwise_ea describes the whole device
  // tensor, not the slice: for a slice, flex packs the sticks the copy touches
  // into a compact staging buffer and rebases the DCSIs onto it, but not
  // dimwise_ea, which ConvertData then applies to the packed buffer as if it
  // were the whole tensor. Only some slices survive that; see
  // docs/source/compiler/element_arrangement.md. The checks below reject only
  // copies that fail without them. TODO(maxdebayser): support slices in the EA
  // shuffle, then drop them.
  if (dev_sliced && is_ea_staggered(stl.element_arrangement)) {
    // QFP8CH: every H2D copy into a slice tried either fails in the data
    // conversion (leaving the stream in an error state) or overwrites the rest
    // of the stick.
    TORCH_CHECK(
        !host2device || stl.element_arrangement != ElementArrangement::QFP8CH,
        "Copying into a slice of a device tensor with element arrangement "
        "QFP8CH is not supported; copy the whole tensor instead");

    // DL16_TO_FP32 staggers across a pair of sticks, so a D2H copy of a slice
    // of the stick dim must touch whole pairs, or the packed buffer pairs the
    // wrong sticks and the copy returns wrong values.
    if (!host2device &&
        stl.element_arrangement == ElementArrangement::DL16_TO_FP32) {
      const std::map<int64_t, int64_t> extent = device_extent_by_stride(stl);
      int64_t stick_extent = 0;
      bool only_stick_dim_sliced = true;
      for (size_t i = 0; i < view_sizes.size(); i++) {
        if (view_sizes[i] == 1) continue;
        const auto it = extent.find(view_strides[i]);
        if (view_strides[i] == 1) {
          stick_extent = view_sizes[i];
        } else if (it == extent.end() || it->second != view_sizes[i]) {
          only_stick_dim_sliced = false;
        }
      }
      if (only_stick_dim_sliced && stick_extent > 0) {
        // Only the stick dim is sliced, so the storage offset is where the
        // slice starts along it.
        const int64_t eps = stl.elems_per_stick();
        const int64_t start = dev_tensor->storage_offset();
        const int64_t end = start + stick_extent;
        const int64_t first_stick = start / eps;
        const int64_t end_stick = (end + eps - 1) / eps;
        TORCH_CHECK(first_stick % 2 == 0 && end_stick % 2 == 0,
                    "Copying from a slice of a device tensor with element "
                    "arrangement DL16_TO_FP32 is not supported unless the "
                    "sticks it touches are whole stick pairs (columns ",
                    start, " to ", end, " touch sticks ", first_stick, " to ",
                    end_stick - 1, "); copy the whole tensor instead");
      }
    }
  }

  // `stl` is this call's copy; the tensor's own layout is untouched.
  cap_valid_elements_to_view(stl, view_sizes, view_strides);
  if (cpu_strides != view_strides) {
    if (host2device) {
      stl.stride_map = stride_map_for_host_strides(stl, view_sizes, cpu_strides,
                                                   view_strides);
    } else {
      // D2H applies only the view-stride rebase: the staged buffer is the
      // stored allocation, so the expand and slice rescaling is not needed.
      rebase_view_strides(stl.stride_map, stl, cpu_strides, view_strides);
    }
  }

  if (stl.element_arrangement == ElementArrangement::QFP8WT) {
    fill_qfp8wt_dci(dci, stl.elems_per_stick(), *cpu_tensor, *dev_tensor,
                    stl.device_size, cpu_offset, host2device);
  } else {
    // EA shuffle: dimwise_ea is filled only for copies of staggered layouts.
    std::vector<perdim_element_arrangement> dimwise_ea;
    EaPairBoundary boundary;
    dci.dcsi_ = get_device_stride_infos(cpu_offset, device_offset, stl,
                                        host2device, dimwise_ea, boundary);
    // A D2H copy of a slice can build dimwise_ea entries whose device offsets
    // reach past the coordinate space they describe (a host dim of the slice
    // that no longer maps to its device dim, e.g. y[1] of a 3D tensor). The
    // data conversion then fails its index check and leaves the stream in an
    // error state, so raise here instead.
    if (!dimwise_ea.empty() && dev_sliced && !host2device) {
      int64_t extent = 1;
      int64_t max_offset = 0;
      for (const auto& dim : dimwise_ea) {
        extent *= dim.dimShape_;
        int64_t dim_max = 0;
        for (int64_t c = 0; c < dim.dimShape_; c++) {
          int64_t rest = c;
          int64_t offset = 0;
          for (int64_t k = static_cast<int64_t>(dim.cumElemsBefore_.size()) - 1;
               k >= 0; k--) {
            offset += rest / dim.cumElemsBefore_[k] * dim.cumOffset_[k];
            rest %= dim.cumElemsBefore_[k];
          }
          dim_max = std::max(dim_max, offset);
        }
        max_offset += dim_max;
      }
      TORCH_CHECK(max_offset < extent,
                  "Copying from this slice of a device tensor with element "
                  "arrangement ",
                  elementArrangementToString(stl.element_arrangement),
                  " is not supported: its element arrangement reaches device "
                  "element ",
                  max_offset, " of ", extent,
                  "; copy the whole tensor instead");
    }

    if (!dimwise_ea.empty()) {
      // The shapes list the innermost dim first, so the per-dim EA does too.
      std::reverse(dimwise_ea.begin(), dimwise_ea.end());
      // The device side carries the arrangement: the input of a D2H copy
      // (restore STANDARD) or the output of a H2D copy (apply staggered).
      if (host2device) {
        dci.output_dimwise_ea_ = std::move(dimwise_ea);
      } else {
        dci.input_dimwise_ea_ = std::move(dimwise_ea);
      }
    }

    // Shapes list the innermost dim first (reverse of PyTorch ordering).
    const std::vector<int64_t> cpu_shape(cpu_sizes.rbegin(), cpu_sizes.rend());
    const std::vector<int64_t> device_shape(stl.device_size.rbegin(),
                                            stl.device_size.rend());
    if (!boundary.needed) {
      dci.input_shape_ = host2device ? cpu_shape : device_shape;
      dci.output_shape_ = host2device ? device_shape : cpu_shape;
    } else {
      // The stick host dim is the last one; its padded extent replaces the
      // valid width in the intermediate buffer.
      TORCH_CHECK(cpu_sizes.back() == boundary.valid_width,
                  "Padded staggered copy expects the stick to be the last dim");
      std::vector<int64_t> padded_sizes = cpu_sizes;
      padded_sizes.back() = boundary.padded_width;
      const std::vector<int64_t> padded_shape(padded_sizes.rbegin(),
                                              padded_sizes.rend());
      if (host2device) {
        // The walk reads the zero-padded intermediate (offset 0); the host
        // values are expanded from the real width first.
        for (auto& dcsi : dci.dcsi_) dcsi.offset_src_ -= cpu_offset;
        boundary.boundary_dcsi.offset_src_ = cpu_offset;
        dci.pre_expand_dcsi_ = {boundary.boundary_dcsi};
        dci.pre_input_shape_ = cpu_shape;
        dci.usePadVal_ = true;
        dci.inputPadVal_ = 0.0;
        dci.input_shape_ = padded_shape;
        dci.output_shape_ = device_shape;
      } else {
        // The walk writes the padded intermediate (offset 0); the valid width
        // is sliced out to the host afterwards.
        for (auto& dcsi : dci.dcsi_) dcsi.offset_dst_ -= cpu_offset;
        boundary.boundary_dcsi.offset_dst_ = cpu_offset;
        dci.post_slice_dcsi_ = {boundary.boundary_dcsi};
        dci.post_output_shape_ = cpu_shape;
        dci.input_shape_ = device_shape;
        dci.output_shape_ = padded_shape;
      }
    }
  }
  if (SPYRE_LOG_ENABLED("spyre.runtime",
                        torch_spyre::logging::LogLevel::DEBUG)) {
    std::stringstream s;
    dci.exportJson(s);
    SPYRE_RUNTIME_DEBUG() << "DataConversionInfo: " << s.str();
  }
  return dci;
}

/*
 * True when a DCI describes a pure memcpy: same source and destination
 * element format, a single descriptor, identical src/dst strides and zero
 * offsets, and strides that densely cover the element range (each
 * non-degenerate dimension sits exactly at the running element count, so
 * there are no gaps and no stick padding). Such a conversion moves the same
 * bytes a raw DMA would, so the caller can submit the copy without a DCI and
 * skip flex's host-side staging (deeptools::ConvertData) entirely.
 *
 * Anything else -- dtype conversion, strided/sliced views (non-zero offsets),
 * stickified or padded device layouts, specialized ops -- keeps the DCI.
 */
bool dci_is_identity_copy(const DataConversionInfo& dci) {
  if (dci.dataformat_src_ != dci.dataformat_dst_) return false;
  if (dci.dcOpName_ != DataConvertOpFuncs::GENERAL_SHUFFLE) return false;
  if (!dci.pre_input_shape_.empty() || !dci.post_output_shape_.empty())
    return false;
  if (!dci.pre_expand_dcsi_.empty() || !dci.post_slice_dcsi_.empty())
    return false;
  if (!dci.input_dimwise_ea_.empty() || !dci.output_dimwise_ea_.empty())
    return false;
  if (dci.useSpi_ || dci.usePca_ || dci.usePadVal_ || dci.useWli_) return false;
  if (dci.dcsi_.size() != 1) return false;

  const auto& dcsi = dci.dcsi_[0];
  // Non-zero (even if equal) offsets mean positions before the offset are
  // zero-filled by ConvertData but would hold stale bytes after a raw DMA;
  // keep the DCI for views with a storage offset.
  if (dcsi.offset_src_ != 0 || dcsi.offset_dst_ != 0) return false;
  if (dcsi.stride_src_ != dcsi.stride_dst_) return false;

  const auto& sizes = dcsi.size_;
  const auto& strides = dcsi.stride_src_;
  const size_t rank = sizes.size();
  if (rank == 0 || strides.size() != rank) return false;

  // Densely covering: ordered from the innermost (smallest) stride outward,
  // every non-degenerate dimension must start exactly where the inner
  // dimensions end. A padding gap or a broadcast stride fails this and keeps
  // the DCI.
  std::vector<std::pair<int64_t, int64_t>> dims;
  dims.reserve(rank);
  for (size_t i = 0; i < rank; i++) dims.emplace_back(strides[i], sizes[i]);
  std::sort(dims.begin(), dims.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });

  int64_t numel = 1;
  for (const auto& [stride, size] : dims) {
    if (size < 1) return false;
    if (size == 1) continue;
    if (stride != numel) return false;
    numel *= size;
  }

  // The covered elements must be the whole tensor, not a dense slice of it.
  int64_t volume = 1;
  for (const auto& dim : dci.output_shape_) volume *= dim;
  return volume == numel;
}

// Empty op needs C++ code and cannot be handled by python side fallback
// Bytes of allocation storage needed for a tensor of `size` and `dtype` on
// device: the larger of the device-layout bytes and the contiguous host bytes.
// The host bytes are overflow-checked; a huge shape throws instead of wrapping.
size_t allocation_bytes(const SpyreTensorLayout& device_layout,
                        c10::IntArrayRef size, c10::ScalarType dtype) {
  const size_t device_size_bytes = get_device_size_in_bytes(device_layout);
  const size_t cpu_size_bytes =
      at::detail::computeStorageNbytesContiguous(size, c10::elementSize(dtype));
  return std::max(device_size_bytes, cpu_size_bytes);
}

at::Tensor spyre_empty(c10::IntArrayRef size,
                       std::optional<c10::ScalarType> dtype_opt,
                       std::optional<c10::Layout> layout_opt,
                       std::optional<c10::Device> device_opt,
                       std::optional<bool> pin_memory_opt,
                       std::optional<c10::MemoryFormat> memory_format_opt) {
  c10::Device device = device_opt.value_or(
      c10::impl::VirtualGuardImpl{c10::DeviceType::PrivateUse1}.getDevice());
  SPYRE_RUNTIME_DEBUG() << "shape=" << size << " on Spyre " << device;
  const auto dtype = c10::dtype_or_default(dtype_opt);
  TORCH_CHECK(device.is_privateuseone());
  TORCH_CHECK(c10::layout_or_default(layout_opt) == c10::Layout::Strided,
              "Non strided layout not supported");
  TORCH_CHECK(!c10::pinned_memory_or_default(pin_memory_opt),
              "Pin memory can only be on CPU");
  TORCH_CHECK(spyre::is_supported_dtype(dtype),
              "Spyre backend does not support dtype ", dtype);
  const auto memory_format =
      memory_format_opt.value_or(c10::MemoryFormat::Contiguous);
  TORCH_CHECK(memory_format == c10::MemoryFormat::Contiguous ||
                  memory_format == c10::MemoryFormat::Preserve,
              "Spyre backend only supports contiguous memory format, got: ",
              memory_format);
  const c10::DeviceGuard device_guard(device);

  auto device_layout = SpyreTensorLayout(size.vec(), dtype);
  size_t size_bytes = allocation_bytes(device_layout, size, dtype);
  constexpr c10::DispatchKeySet pu1_dks(c10::DispatchKey::PrivateUse1);
  auto tensor = at::detail::make_tensor_base<SpyreTensorImpl>(
      c10::Storage(c10::make_intrusive<SpyreStorageImpl>(
          c10::StorageImpl::use_byte_size_t(), size_bytes,
          &SpyreAllocator::instance(),
          /*resizeable=*/true)),
      pu1_dks, c10::scalarTypeToTypeMeta(dtype));

  auto spyre_tensor_impl =
      static_cast<SpyreTensorImpl*>(tensor.unsafeGetTensorImpl());
  spyre_tensor_impl->set_sizes_contiguous(size);
  spyre_tensor_impl->spyre_layout = device_layout;
  SPYRE_RUNTIME_DEBUG() << "SpyreTensorLayout: " << device_layout.toString();
  return tensor;
}

/**
 * This method will determine the size of the tensor on Spyre, then allocate
 * that space on the Spyre and and set the handle for the tensor to that of the
 * memory in the Spyre. For now, it allocates a CPU tensor with the correct
 * size, as the actual storage will stay on CPU until the rest of the stack is
 * ready to filter out the allocation and deallocation of memory from the graph
 * processing.
 */
at::Tensor spyre_empty_strided(c10::IntArrayRef size, c10::IntArrayRef stride,
                               std::optional<c10::ScalarType> dtype_opt,
                               std::optional<c10::Layout> layout_opt,
                               std::optional<c10::Device> device_opt,
                               std::optional<bool> pin_memory_opt) {
  // SETUP FOR Spyre TENSOR
  at::detail::check_size_nonnegative(size);
  const auto scalar_type = c10::dtype_or_default(dtype_opt);
  TORCH_CHECK(spyre::is_supported_dtype(scalar_type),
              "Spyre backend does not support dtype ", scalar_type);
  caffe2::TypeMeta dtype = c10::scalarTypeToTypeMeta(scalar_type);
  c10::Device device = device_opt.value_or(
      c10::impl::VirtualGuardImpl{c10::DeviceType::PrivateUse1}.getDevice());
  SPYRE_RUNTIME_DEBUG() << "Tensor info on CPU (Size:" << size
                        << ", Stride: " << stride << ", dtype: " << dtype
                        << ") to be mapped onto device " << device;
  auto device_layout = SpyreTensorLayout(size.vec(), stride.vec(), scalar_type,
                                         generic_stick_dim_order(size.size()));
  size_t size_bytes = allocation_bytes(device_layout, size, scalar_type);

  auto spyre_storage_impl = c10::make_intrusive<SpyreStorageImpl>(
      c10::StorageImpl::use_byte_size_t(), size_bytes,
      &SpyreAllocator::instance(),
      /*resizeable=*/true);
  auto spyre_storage = c10::Storage(spyre_storage_impl);

  // Create the Spyre Tensor
  const c10::DeviceGuard device_guard(device);
  constexpr c10::DispatchKeySet pu1_dks(c10::DispatchKey::PrivateUse1);
  auto tensor = at::detail::make_tensor_base<SpyreTensorImpl>(
      std::move(spyre_storage), pu1_dks, dtype);

  auto spyre_tensor_impl =
      static_cast<SpyreTensorImpl*>(tensor.unsafeGetTensorImpl());
  spyre_tensor_impl->set_sizes_and_strides(size, stride);

  spyre_tensor_impl->spyre_layout = device_layout;

  SPYRE_RUNTIME_DEBUG() << "SpyreTensorLayout: " << device_layout.toString();
  return tensor;
}

namespace {

// The reservation rules shared by spyre_empty_reserved and
// spyre_empty_reserved_with_layout: the declaration itself (positivity, range,
// max a multiple of granularity), today's size inside it, and dim 0 only.
void check_reservation_args(c10::IntArrayRef size, c10::ScalarType dtype,
                            int64_t dim, int64_t min_size, int64_t max_size,
                            int64_t granularity) {
  at::detail::check_size_nonnegative(size);
  TORCH_CHECK(spyre::is_supported_dtype(dtype),
              "Spyre backend does not support dtype ", dtype);
  TORCH_CHECK(dim >= 0 && dim < static_cast<int64_t>(size.size()),
              "reserved dim ", dim, " out of range for tensor of rank ",
              size.size());
  TORCH_CHECK(granularity >= 1, "granularity must be >= 1, got ", granularity);
  TORCH_CHECK(min_size <= max_size, "min=", min_size,
              " must be <= max=", max_size, " at dim ", dim);
  TORCH_CHECK(max_size % granularity == 0, "max=", max_size,
              " is not a multiple of granularity=", granularity, " at dim ",
              dim,
              "; an unreachable ceiling would make every resize_ to max "
              "fail the per-resize granularity check");
  TORCH_CHECK(min_size <= size[dim] && size[dim] <= max_size, "current size ",
              size[dim], " at dim ", dim, " is not within [min=", min_size,
              ", max=", max_size, "]");
  TORCH_CHECK(size[dim] % granularity == 0, "current size ", size[dim],
              " at dim ", dim,
              " is not a multiple of granularity=", granularity);
  TORCH_CHECK(dim != static_cast<int64_t>(size.size()) - 1,
              "tensor.to(\"spyre\", dynamic={dim: {...}}) does not yet "
              "support reserving the innermost (stick) dimension ",
              dim,
              ": padding a stick dimension changes stride_map for every "
              "outer dimension, unlike a batch/outer dimension, so the "
              "DMA/guard logic implemented here does not apply");
  TORCH_CHECK(dim == 0,
              "tensor.to(\"spyre\", dynamic={dim: {...}}) does not yet "
              "support reserving dim ",
              dim,
              ": only dim 0 (the outermost dimension) is supported. Padding "
              "any other dimension changes the host stride of every "
              "dimension outside it, which the host-to-device copy does not "
              "handle");
}

}  // namespace

/**
 * Allocate a Spyre tensor sized/laid out for a ceiling (`max_size`) at
 * `dim` rather than for `size[dim]` itself. `size`/`stride` remain the
 * tensor's logical (PyTorch-visible) shape; only the SpyreTensorLayout and
 * the underlying storage are computed against the padded shape. Because
 * padding dim 0 (the outermost dimension) does not change stride_map (see
 * SpyreTensorLayout::init), the layout's valid_elements for `dim` is set to
 * `max_size`, so the layout is the same at every size in the declared range.
 * Only the real data is transferred, into the front of the larger buffer.
 *
 * Only dim 0 is supported. Padding any other non-stick dimension changes the
 * host stride of every dimension outside it, so stride_map (built from the
 * padded shape) would disagree with the real host strides and the
 * host-to-device copy would place data at the wrong offsets and can write
 * past the buffer. spyre_empty_reserved() rejects such a `dim`.
 */
at::Tensor spyre_empty_reserved(c10::IntArrayRef size, c10::IntArrayRef stride,
                                c10::ScalarType dtype, int64_t dim,
                                int64_t min_size, int64_t max_size,
                                int64_t granularity) {
  check_reservation_args(size, dtype, dim, min_size, max_size, granularity);

  auto padded_size = size.vec();
  padded_size[dim] = max_size;
  auto device_layout = SpyreTensorLayout(padded_size, dtype);

  size_t device_size_bytes = get_device_size_in_bytes(device_layout);
  // Overflow-checked (throws), unlike a bare accumulate: a huge `max` must
  // not wrap size_bytes small and undersize the reservation.
  size_t cpu_size_bytes =
      at::detail::computeStorageNbytesContiguous(size, c10::elementSize(dtype));
  size_t size_bytes = std::max(device_size_bytes, cpu_size_bytes);

  c10::Device device =
      c10::impl::VirtualGuardImpl{c10::DeviceType::PrivateUse1}.getDevice();
  const c10::DeviceGuard device_guard(device);
  constexpr c10::DispatchKeySet pu1_dks(c10::DispatchKey::PrivateUse1);
  auto tensor = at::detail::make_tensor_base<SpyreTensorImpl>(
      c10::Storage(c10::make_intrusive<SpyreStorageImpl>(
          c10::StorageImpl::use_byte_size_t(), size_bytes,
          &SpyreAllocator::instance(),
          /*resizeable=*/true)),
      pu1_dks, c10::scalarTypeToTypeMeta(dtype));

  auto spyre_tensor_impl =
      static_cast<SpyreTensorImpl*>(tensor.unsafeGetTensorImpl());
  spyre_tensor_impl->set_sizes_and_strides(size, stride);
  spyre_tensor_impl->spyre_layout = device_layout;
  spyre_tensor_impl->reserved_dims = {
      {dim, ReservedDimInfo{min_size, max_size, granularity}}};
  SPYRE_RUNTIME_DEBUG() << "SpyreTensorLayout (reserved dim=" << dim
                        << " min=" << min_size << " max=" << max_size
                        << " granularity=" << granularity
                        << " reserved_bytes=" << size_bytes
                        << "): " << device_layout.toString();
  return tensor;
}

at::Tensor spyre_empty_reserved_with_layout(
    c10::IntArrayRef size, c10::IntArrayRef stride, c10::ScalarType dtype,
    SpyreTensorLayout device_layout, int64_t dim, int64_t min_size,
    int64_t max_size, int64_t granularity) {
  check_reservation_args(size, dtype, dim, min_size, max_size, granularity);
  const auto& device_size = device_layout.device_size;
  const auto& stride_map = device_layout.stride_map;
  TORCH_CHECK(!device_size.empty() && stride_map.size() == device_size.size(),
              "device_layout with a reservation: the layout has no usable "
              "device dimensions");
  TORCH_CHECK(device_layout.device_dtype == get_device_dtype(dtype),
              "device_layout with a reservation: the layout's device dtype "
              "does not match tensor dtype ",
              dtype);

  // The layout describes the buffer at max_size. The reserved host dimension
  // must therefore occupy exactly one device dimension, whole (its stride-map
  // entry is the host stride of `dim`), never the stick-elements dimension,
  // and that dimension's extent must be max_size. Those are the dimension the
  // transfer at the current size and every later resize_ move along; a
  // reserved dimension folded into another or split across the stick could
  // not be resized in place.
  const int64_t host_stride = stride[dim];
  int64_t carrier = -1;
  int64_t carriers = 0;
  for (size_t d = 0; d < device_size.size(); ++d) {
    if (stride_map[d] == host_stride && device_size[d] > 1) {
      carrier = static_cast<int64_t>(d);
      ++carriers;
    }
  }
  TORCH_CHECK(carriers == 1,
              "device_layout with a reservation: the reserved "
              "host dimension ",
              dim, " (host stride ", host_stride,
              ") must occupy exactly one device dimension of the layout, "
              "found ",
              carriers, " in ", device_layout.toString(),
              carriers > 1
                  ? ". More than one device dimension walks that host "
                    "stride (another host dimension with the same stride, "
                    "or a layout that repeats it), so the reserved rows "
                    "have no single device dimension to resize along: "
                    "give the reserved dimension a device dimension of "
                    "its own"
                  : "");
  TORCH_CHECK(carrier != static_cast<int64_t>(device_size.size()) - 1,
              "device_layout with a reservation: the reserved host dimension ",
              dim,
              " lands on the stick-elements dimension of the layout, which "
              "cannot be resized");
  TORCH_CHECK(device_size[carrier] == max_size,
              "device_layout with a reservation: the layout describes the "
              "buffer at the declared max, so device dimension ",
              carrier, " (the reserved host dimension ", dim,
              ") must have extent max=", max_size, ", got ",
              device_size[carrier]);
  const auto carrier_valid = device_layout.valid_elements.find({carrier});
  TORCH_CHECK(carrier_valid != device_layout.valid_elements.end() &&
                  carrier_valid->second == max_size,
              "device_layout with a reservation: the layout's valid count for "
              "the reserved host dimension ",
              dim, " must be the declared max=", max_size,
              " on its own singleton device dimension ", carrier, ", got ",
              device_layout.toString());

  // The layout must also hold the host shape at max_size as a whole. The
  // storage below is sized from the layout, so a layout too small in another
  // dimension would let today's transfer run and the first resize_ past the
  // host bytes fail inside the reservation invariant, with a message that
  // does not name the layout. Overflow-checked like spyre_empty_reserved.
  auto padded_size = size.vec();
  padded_size[dim] = max_size;
  const size_t layout_bytes = get_device_size_in_bytes(device_layout);
  const size_t host_bytes_at_max = at::detail::computeStorageNbytesContiguous(
      padded_size, c10::elementSize(dtype));
  TORCH_CHECK(layout_bytes >= host_bytes_at_max,
              "device_layout with a reservation: the layout holds ",
              layout_bytes, " bytes, fewer than the ", host_bytes_at_max,
              " bytes of the host shape at max=", max_size,
              " (every dimension of the layout must cover the host shape at "
              "the declared maximum): ",
              device_layout.toString());

  // From here on exactly spyre_empty_with_layout, plus the contract. Storage
  // is sized from the layout, which is at max_size by the check above, and the
  // real shape is carried by the layout's valid_elements, as for
  // spyre_empty_reserved.
  auto tensor =
      spyre_empty_with_layout(size, stride, dtype, device_layout, std::nullopt);
  auto spyre_tensor_impl =
      static_cast<SpyreTensorImpl*>(tensor.unsafeGetTensorImpl());
  spyre_tensor_impl->reserved_dims = {
      {dim, ReservedDimInfo{min_size, max_size, granularity}}};
  SPYRE_RUNTIME_DEBUG() << "SpyreTensorLayout (explicit, reserved dim=" << dim
                        << " min=" << min_size << " max=" << max_size
                        << " granularity=" << granularity
                        << "): " << device_layout.toString();
  return tensor;
}

at::Tensor spyre_empty_with_layout(
    c10::IntArrayRef size, c10::IntArrayRef stride, c10::ScalarType dtype,
    SpyreTensorLayout device_layout, std::optional<c10::Device> device_opt,
    std::optional<std::map<int64_t, ReservedDimInfo>> reserved_dims) {
  at::detail::check_size_nonnegative(size);
  c10::Device device = device_opt.value_or(
      c10::impl::VirtualGuardImpl{c10::DeviceType::PrivateUse1}.getDevice());
  TORCH_CHECK(device.is_privateuseone(),
              "spyre_empty_with_layout expected a Spyre device, got ", device);
  const c10::DeviceGuard device_guard(device);

  size_t size_bytes = allocation_bytes(device_layout, size, dtype);
  auto spyre_storage_impl = c10::make_intrusive<SpyreStorageImpl>(
      c10::StorageImpl::use_byte_size_t(), size_bytes,
      &SpyreAllocator::instance(),
      /*resizeable=*/true);
  auto spyre_storage = c10::Storage(spyre_storage_impl);

  // Create the Spyre Tensor
  constexpr c10::DispatchKeySet pu1_dks(c10::DispatchKey::PrivateUse1);
  auto tensor = at::detail::make_tensor_base<SpyreTensorImpl>(
      std::move(spyre_storage), pu1_dks, c10::scalarTypeToTypeMeta(dtype));

  auto spyre_tensor_impl =
      static_cast<SpyreTensorImpl*>(tensor.unsafeGetTensorImpl());
  spyre_tensor_impl->set_sizes_and_strides(size, stride);
  spyre_tensor_impl->spyre_layout = device_layout;
  if (reserved_dims.has_value()) {
    // The compiled wrapper passes a graph output's [min, max, granularity]
    // here so that a later compile can read it back with get_reserved_dims.
    // Unlike spyre_empty_reserved this does not pad the layout: the compiler
    // has already sized device_layout for the declared max.
    for (const auto& [rdim, info] : *reserved_dims) {
      TORCH_CHECK(rdim >= 0 && rdim < static_cast<int64_t>(size.size()),
                  "reserved dim ", rdim, " out of range for tensor of rank ",
                  size.size());
      TORCH_CHECK(info.granularity >= 1, "granularity must be >= 1, got ",
                  info.granularity);
      TORCH_CHECK(info.min <= info.max, "min=", info.min,
                  " must be <= max=", info.max, " at dim ", rdim);
    }
    spyre_tensor_impl->reserved_dims = std::move(*reserved_dims);
  }
  SPYRE_RUNTIME_DEBUG() << "SpyreTensorLayout: " << device_layout.toString();
  return tensor;
}

// A shard view's DataPtr context must be a SharedOwnerCtx* (the copy and
// compute paths read it through get_context()). The view owns a
// single-chunk CompositeAddress for one shard and a reference to the parent
// storage, which keeps the multi-chunk allocation alive. The SharedOwnerCtx
// points back at its enclosing view so the DataPtr deleter can free it.
struct ShardViewCtx {
  SharedOwnerCtx owner;
  c10::Storage parent;
  ShardViewCtx(flex::CompositeAddress addr, signed char device_id,
               c10::Storage parent_storage)
      : owner(std::move(addr), device_id, flex::MemoryType::Tensor),
        parent(std::move(parent_storage)) {}
};

namespace {

// The owner of a sharded tensor's storage: the DataPtr context with the
// sharding record present. Callers read ->sharding for the record itself.
SharedOwnerCtx* sharding_of(const at::Tensor& tensor) {
  TORCH_CHECK(tensor.is_privateuseone(), "expected a Spyre tensor");
  auto* ctx =
      static_cast<SharedOwnerCtx*>(tensor.storage().data_ptr().get_context());
  TORCH_CHECK(ctx != nullptr && ctx->sharding.has_value(),
              "expected a sharded Spyre tensor");
  return ctx;
}

void delete_shard_view(void* owner_ctx) {
  auto* owner = static_cast<SharedOwnerCtx*>(owner_ctx);
  delete owner->shard_view;
}

}  // namespace

at::Tensor spyre_empty_sharded(c10::IntArrayRef size, c10::ScalarType dtype,
                               int64_t shard_dim, int64_t num_shards,
                               std::optional<c10::Device> device_opt) {
  at::detail::check_size_nonnegative(size);
  c10::Device device = device_opt.value_or(
      c10::impl::VirtualGuardImpl{c10::DeviceType::PrivateUse1}.getDevice());
  TORCH_CHECK(device.is_privateuseone(),
              "spyre_empty_sharded expected a Spyre device, got ", device);
  TORCH_CHECK(spyre::is_supported_dtype(dtype),
              "Spyre backend does not support dtype ", dtype);
  TORCH_CHECK(num_shards == 8 || num_shards == 16,
              "sharded tensors support 8 or 16 shards, got ", num_shards);
  const int64_t rank = static_cast<int64_t>(size.size());
  TORCH_CHECK(rank > 0, "sharded tensors must not be scalars");
  TORCH_CHECK(shard_dim >= 0 && shard_dim < rank, "shard_dim ", shard_dim,
              " is out of range for rank ", rank);
  TORCH_CHECK(size[shard_dim] > 0 && size[shard_dim] % num_shards == 0,
              "sharded dimension ", size[shard_dim],
              " must divide evenly into ", num_shards, " non-empty shards");
  const c10::DeviceGuard device_guard(device);

  std::vector<int64_t> shard_size = size.vec();
  shard_size[shard_dim] /= num_shards;
  SpyreTensorLayout shard_layout(shard_size, dtype);
  const uint64_t shard_device_bytes = get_device_size_in_bytes(shard_layout);

  c10::DataPtr data_ptr = SpyreAllocator::allocateShardedStorage(
      shard_dim, static_cast<uint32_t>(num_shards), shard_device_bytes);
  static_cast<SharedOwnerCtx*>(data_ptr.get_context())->sharding->global_shape =
      size.vec();
  static_cast<SharedOwnerCtx*>(data_ptr.get_context())->sharding->dtype = dtype;
  const size_t total_bytes =
      static_cast<SharedOwnerCtx*>(data_ptr.get_context())
          ->composite_addr.total_size();
  auto storage_impl = c10::make_intrusive<SpyreStorageImpl>(
      c10::StorageImpl::use_byte_size_t(), static_cast<int64_t>(total_bytes),
      std::move(data_ptr), &SpyreAllocator::instance());

  constexpr c10::DispatchKeySet pu1_dks(c10::DispatchKey::PrivateUse1);
  auto tensor = at::detail::make_tensor_base<SpyreTensorImpl>(
      c10::Storage(std::move(storage_impl)), pu1_dks,
      c10::scalarTypeToTypeMeta(dtype));
  auto* impl = static_cast<SpyreTensorImpl*>(tensor.unsafeGetTensorImpl());
  impl->set_sizes_contiguous(size);
  // spyre_layout describes one shard; every shard uses the same layout.
  impl->spyre_layout = shard_layout;
  return tensor;
}

bool spyre_is_sharded(const at::Tensor& tensor) {
  if (!tensor.is_privateuseone() || !tensor.has_storage()) return false;
  auto* ctx =
      static_cast<SharedOwnerCtx*>(tensor.storage().data_ptr().get_context());
  return ctx != nullptr && ctx->sharding.has_value();
}

std::optional<ShardedBox> sharded_box(const at::Tensor& sharded,
                                      c10::IntArrayRef sizes,
                                      c10::IntArrayRef strides,
                                      int64_t storage_offset) {
  const auto& global = sharding_of(sharded)->sharding->global_shape;
  const size_t rank = global.size();
  const size_t view_rank = sizes.size();
  if (view_rank > rank || strides.size() != view_rank || storage_offset < 0) {
    return std::nullopt;
  }
  // The base of sharded storage is contiguous (spyre_empty_sharded makes it
  // so; resize_ reallocates fresh sharded storage whose sizes are its own
  // global shape, and set_ admits only the recorded geometry), so its
  // strides follow from its shape.
  std::vector<int64_t> base_strides(rank);
  int64_t stride = 1;
  for (size_t i = rank; i-- > 0;) {
    base_strides[i] = stride;
    stride *= std::max<int64_t>(global[i], 1);
  }
  // Each view dimension of size > 1 is the base dimension with the same
  // stride (base dimensions of size > 1 have distinct strides), in the base's
  // order. A size-1 dimension's stride addresses nothing and PyTorch does not
  // normalize it, so it is not matched; it and every base dimension the view
  // drops (a select such as x[3]) have extent 1 in the box.
  ShardedBox box{std::vector<int64_t>(rank), std::vector<int64_t>(rank, 1),
                 std::vector<int64_t>(rank, -1)};
  size_t next = 0;  // the first base dimension the next view dim may match
  for (size_t k = 0; k < view_rank; ++k) {
    if (sizes[k] < 1) return std::nullopt;
    if (sizes[k] == 1) continue;
    size_t j = next;
    while (j < rank && !(global[j] > 1 && base_strides[j] == strides[k])) ++j;
    if (j == rank) return std::nullopt;
    box.sizes[j] = sizes[k];
    box.dims[j] = static_cast<int64_t>(k);
    next = j + 1;
  }
  // The storage offset of a box is sum(start[i] * base_strides[i]) with
  // 0 <= start[i] < global[i], so it decomposes uniquely.
  int64_t rest = storage_offset;
  for (size_t i = 0; i < rank; ++i) {
    box.start[i] = rest / base_strides[i];
    rest %= base_strides[i];
    if (box.start[i] + box.sizes[i] > global[i]) return std::nullopt;
  }
  return box;
}

void spyre_mark_replicated(const at::Tensor& tensor) {
  TORCH_CHECK(tensor.is_privateuseone() && tensor.has_storage(),
              "expected a Spyre tensor with storage");
  // The tag lives on the storage, so it would silently cover every other
  // tensor sharing it. Only a whole, contiguous base may be marked.
  TORCH_CHECK(tensor.storage_offset() == 0 && tensor.is_contiguous(),
              "only a contiguous Spyre tensor with zero storage offset can be "
              "marked as replicated (the mark applies to the whole storage)");
  // A leading slice such as base[:4] has offset 0 and is contiguous too, so
  // also require the tensor to span its whole storage. The storage holds the
  // device bytes of the default layout of the tensor's own shape (or the host
  // bytes, if larger), as allocated by spyre_empty_strided.
  const size_t whole_bytes =
      std::max<size_t>(get_device_size_in_bytes(SpyreTensorLayout(
                           tensor.sizes().vec(), tensor.scalar_type())),
                       tensor.nbytes());
  TORCH_CHECK(tensor.storage().nbytes() == whole_bytes,
              "only a whole Spyre tensor can be marked as replicated, not a "
              "view of a larger storage (the mark applies to the whole "
              "storage)");
  auto* ctx =
      static_cast<SharedOwnerCtx*>(tensor.storage().data_ptr().get_context());
  TORCH_CHECK(ctx != nullptr, "cannot mark empty Spyre storage as replicated");
  TORCH_CHECK(!ctx->sharding.has_value() && ctx->shard_view == nullptr,
              "only unified Spyre storage can be marked as replicated");
  ctx->replicated = true;
}

bool spyre_is_replicated(const at::Tensor& tensor) {
  if (!tensor.is_privateuseone() || !tensor.has_storage()) return false;
  auto* ctx =
      static_cast<SharedOwnerCtx*>(tensor.storage().data_ptr().get_context());
  return ctx != nullptr && ctx->replicated;
}

uint64_t shard_device_address(const at::Tensor& sharded, int64_t shard_index,
                              int64_t expected_num_shards,
                              int64_t expected_shard_bytes) {
  // Launch-time check that the tensor is sharded the way the kernel was
  // compiled for: same shard count and per-shard device bytes.
  auto* owner = sharding_of(sharded);
  const auto& info = *owner->sharding;
  TORCH_CHECK(
      static_cast<int64_t>(info.num_shards) == expected_num_shards &&
          static_cast<int64_t>(info.shard_device_bytes) == expected_shard_bytes,
      "sharded tensor has ", info.num_shards, " shards of ",
      info.shard_device_bytes, " bytes, but the kernel was compiled for ",
      expected_num_shards, " shards of ", expected_shard_bytes, " bytes");
  TORCH_CHECK(shard_index >= 0 && shard_index < expected_num_shards,
              "shard index ", shard_index, " is out of range for ",
              expected_num_shards, " shards");
  // A kernel binds core c to the start of shard c, which is only right for
  // the whole tensor; a box view (x[8:16]) starts elsewhere in the shards.
  TORCH_CHECK(sharded.storage_offset() == 0 && sharded.is_contiguous() &&
                  sharded.sizes().equals(c10::IntArrayRef(info.global_shape)),
              "non-unified kernels need whole sharded tensors, not views of "
              "them (got ",
              sharded.sizes(), " at storage offset ", sharded.storage_offset(),
              " of ", info.global_shape, ")");
  // Shard ordinal indexes the shard table directly: shard i backs core i, in
  // an addressable plain allocation of at least one shard.
  TORCH_CHECK(static_cast<size_t>(shard_index) < owner->shard_addrs.size(),
              "sharded storage has no allocation for shard ", shard_index);
  flex::Chunk chunk = owner->shard_addrs[shard_index].chunks()[0];
  TORCH_CHECK(chunk.size >= info.shard_device_bytes, "chunk for shard ",
              shard_index, " is not an addressable chunk of one shard");
  chunk.size = info.shard_device_bytes;
  // Non-owning single-chunk address, used only for translation; the
  // tensor (held by the launch) keeps the allocation alive.
  return SpyreAllocator::instance().compositeAddressToDeviceAddress(
      flex::CompositeAddress(chunk));
}

at::Tensor& spyre_set_storage(at::Tensor& result, at::Storage storage,
                              int64_t storage_offset, c10::IntArrayRef size,
                              c10::IntArrayRef stride) {
  SPYRE_RUNTIME_DEBUG() << "set method";
  // A Spyre storage's DataPtr context is always a SharedOwnerCtx (a shard
  // view's context points at its SharedOwnerCtx subobject, with no
  // sharding). A sharded storage may be set only onto the exact geometry it
  // was allocated for (#5825): offset 0, the recorded global shape,
  // contiguous strides, and the recorded dtype. Within those bounds the
  // rebinding is a metadata-only no-op on the per-shard allocations, which
  // is what set_(source) of an identically-shaped sharded tensor and the
  // aliasing patterns built on it need.
  if (storage.device().is_privateuseone() &&
      storage.data_ptr().get_context() != nullptr) {
    auto* ctx = static_cast<SharedOwnerCtx*>(storage.data_ptr().get_context());
    if (ctx->sharding.has_value()) {
      const ShardedStorageInfo& info = *ctx->sharding;
      bool geometry_ok = storage_offset == 0 &&
                         result.scalar_type() == info.dtype &&
                         size.equals(c10::IntArrayRef(info.global_shape));
      if (geometry_ok) {
        // The base of sharded storage is contiguous, so the expected
        // strides follow from the shape. An empty stride is PyTorch's
        // "contiguous" default (as set_storage_cpu_ treats it): the schema
        // of set_.source_Storage_storage_offset defaults stride=[], so
        // x.set_(storage, 0, x.shape) passes an empty IntArrayRef. A
        // non-empty stride must match the rank before indexing it -- a
        // short one would read out of bounds here, before at::cpu::set_'s
        // own check.
        if (stride.empty()) {
          // Contiguous by definition; nothing to verify.
        } else if (stride.size() != size.size()) {
          geometry_ok = false;
        } else {
          int64_t expected = 1;
          for (size_t d = size.size(); d-- > 0;) {
            geometry_ok = geometry_ok && stride[d] == expected;
            expected *= std::max<int64_t>(size[d], 1);
          }
        }
      }
      TORCH_CHECK(geometry_ok,
                  "set_ on sharded Spyre storage requires the storage's "
                  "exact geometry: shape ",
                  info.global_shape, ", contiguous, offset 0, dtype ",
                  info.dtype, " (got shape ", size, ", strides ", stride,
                  ", offset ", storage_offset, ")");
      auto& out = at::cpu::set_(result, storage, storage_offset, size, stride);
      // The tensor's device layout describes one shard; a plain (unified)
      // tensor set onto sharded storage takes it over now.
      auto* impl = spyre_impl_or_reject(out, "set_", kSetAdvice);
      // A plain tensor can carry a max reservation (spyre_empty_reserved*/
      // spyre_empty_with_layout) and still take sharded storage here. The
      // reserved_dims map describes the old unified allocation, and must not
      // survive onto a shard layout: a later resize_ would then keep the
      // old reservation's layout instead of the shard-local one. The
      // set_.source_Tensor path re-copies the source's reservation after
      // this call.
      impl->reserved_dims.clear();
      std::vector<int64_t> shard_size = info.global_shape;
      shard_size[info.shard_dim] /= info.num_shards;
      impl->spyre_layout = SpyreTensorLayout(shard_size, info.dtype);
      return out;
    }
  }
  // A sharded tensor set onto non-sharded storage would silently convert
  // it to unified storage; keep failing closed.
  TORCH_CHECK(!spyre_is_sharded(result),
              "set_ of non-sharded storage onto a sharded Spyre tensor is "
              "not supported (it would silently convert the tensor to "
              "unified storage)");
  return at::cpu::set_(result, storage, storage_offset, size, stride);
}

namespace {
/**
 * Derive the physical byte range of one KV page based on the block_id provided.
 */
flex::Range derive_kv_page_range(const at::Tensor& cache, size_t block_id) {
  const SpyreTensorLayout layout = get_spyre_tensor_layout(cache);
  const std::vector<int64_t>& device_size = layout.device_size;

  // Check logical shape
  TORCH_CHECK(cache.dim() == 4,
              "copy_kv_page_raw: expected a rank 4 KV cache, got rank ",
              cache.dim());

  // Check device shape
  TORCH_CHECK(device_size.size() == 4,
              "copy_kv_page_raw: expected a rank 4 device layout, got rank ",
              device_size.size(),
              ". A generic tiled layout is not a supported KV cache, pass a "
              "rank 4 row-major device_layout when allocating");

  const int64_t num_blocks = cache.size(0);
  const int64_t head_size = cache.size(3);
  const int64_t elems_per_stick = device_size[3];

  TORCH_CHECK(elems_per_stick > 0, "copy_kv_page_raw: invalid stick width");

  TORCH_CHECK(head_size % elems_per_stick == 0, "copy_kv_page_raw: head_size ",
              head_size, " is not a multiple of the stick width ",
              elems_per_stick,
              ", the device image is padded and one range cannot describe a "
              "page");

  // Strides must be row major over device_size, which is what makes a page one
  // contiguous interval. The default generated layout reorders dimensions.
  int64_t expected_stride = 1;
  for (int i = 3; i >= 0; i--) {
    TORCH_CHECK(layout.stride_map[i] == expected_stride,
                "copy_kv_page_raw: device layout is not row major at dim ", i,
                ", a page is not one contiguous interval");
    expected_stride *= device_size[i];
  }

  TORCH_CHECK(num_blocks > 0, "copy_kv_page_raw: cache has no pages");

  TORCH_CHECK(cache.is_contiguous(),
              "copy_kv_page_raw: cache must be logically contiguous");

  // Require the canonical KV cache layout:
  // logical [pages, X, Y, head_size] maps to
  // device [pages * X, Y, head_size / 64, 64] for fp16.
  // X/Y are slots/heads for slot-major, or heads/slots for head-major.
  const std::vector<int64_t> expected_device_size = {
      num_blocks * cache.size(1),
      cache.size(2),
      head_size / elems_per_stick,
      elems_per_stick,
  };

  TORCH_CHECK(
      device_size == expected_device_size,
      "copy_kv_page_raw: device layout does not match the full canonical "
      "KV cache shape; pass the full cache, not a partial view");

  TORCH_CHECK(cache.storage_offset() == 0,
              "copy_kv_page_raw: pass the full cache and a block_id, not a "
              "page view. Got storage_offset ",
              cache.storage_offset());
  TORCH_CHECK(block_id < static_cast<size_t>(num_blocks),
              "copy_kv_page_raw: block_id ", block_id, " out of range [0, ",
              num_blocks, ")");

  const size_t total_bytes = get_device_size_in_bytes(layout);
  const size_t page_bytes = total_bytes / static_cast<size_t>(num_blocks);
  const size_t page_offset = block_id * page_bytes;

  TORCH_CHECK(page_offset % flex::DEVICE_ALIGNMENT == 0 &&
                  page_bytes % flex::DEVICE_ALIGNMENT == 0,
              "copy_kv_page_raw: page range must be ", flex::DEVICE_ALIGNMENT,
              " byte aligned, got offset=", page_offset,
              " length=", page_bytes);

  return flex::Range(page_offset, page_bytes);
}
}  // namespace

void copy_kv_page_raw(const at::Tensor& cache, size_t block_id,
                      const flex::SharedPool& pool, size_t slot_id,
                      bool to_device) {
  TORCH_CHECK(cache.is_privateuseone(),
              "copy_kv_page_raw: cache must be a Spyre tensor, got one on ",
              cache.device());
  c10::Device device = cache.device();
  SpyreStream stream = getCurrentStream(device);

  const flex::CompositeAddress* composite_address =
      spyre::get_composite_address(cache);

  const flex::Range range = derive_kv_page_range(cache, block_id);

  // Owns params so they are destroyed even if launchCopyRaw() throws.
  std::unique_ptr<flex::CopyRawParams, decltype(&flex::destroyCopyRawParams)>
      params(flex::createCopyRawParams(&pool, slot_id, composite_address,
                                       to_device, range),
             &flex::destroyCopyRawParams);
  stream.launchCopyRaw(params.get());

  // Always wait: nothing keeps the pool mapped while a DMA is in flight, so
  // returning early would let the caller detach or destroy it mid-copy.
  stream.synchronize();
}

/**
 * This method handles copy between devices. When copying to Spyre, this method
 * marks the tensor to compute on Spyre, but continue to use CPU tensor for now
 * such that when we run an op on the tensor on the Spyre, it will have the
 * proper handle to the Spyre allocation
 */
namespace {

// A single-chunk, non-owning Spyre tensor over shard `shard_index` of a
// sharded tensor's storage, with the shard-local shape (from the recorded
// global shape, so `sharded` may be a view) and layout. It keeps the parent
// storage alive. Used by copy_sharded to copy one shard with the ordinary
// copy path.
at::Tensor spyre_shard_view(const at::Tensor& sharded, int64_t shard_index) {
  auto* owner = sharding_of(sharded);
  const auto& info = *owner->sharding;
  TORCH_CHECK(shard_index >= 0 && shard_index < info.num_shards, "shard index ",
              shard_index, " is out of range for ", info.num_shards, " shards");
  // The shard table is indexed by shard ordinal by construction: shard i
  // backs core i. Exactly one shard's device bytes from the start of its
  // own allocation.
  TORCH_CHECK(static_cast<size_t>(shard_index) < owner->shard_addrs.size(),
              "sharded storage has no allocation for shard ", shard_index);
  flex::Chunk chunk = owner->shard_addrs[shard_index].chunks()[0];
  TORCH_CHECK(chunk.size >= info.shard_device_bytes, "chunk for shard ",
              shard_index, " is too small");
  chunk.size = info.shard_device_bytes;

  auto view_ctx = std::make_unique<ShardViewCtx>(
      flex::CompositeAddress(chunk), owner->device_id, sharded.storage());
  view_ctx->owner.shard_view = view_ctx.get();
  void* owner_ctx = static_cast<void*>(&view_ctx->owner);
  c10::DataPtr view_ptr(owner_ctx, owner_ctx, &delete_shard_view,
                        sharded.device());
  view_ctx.release();  // now owned by view_ptr's deleter

  auto storage_impl = c10::make_intrusive<SpyreStorageImpl>(
      c10::StorageImpl::use_byte_size_t(),
      static_cast<int64_t>(info.shard_device_bytes), std::move(view_ptr),
      &SpyreAllocator::instance());
  constexpr c10::DispatchKeySet pu1_dks(c10::DispatchKey::PrivateUse1);
  auto view = at::detail::make_tensor_base<SpyreTensorImpl>(
      c10::Storage(std::move(storage_impl)), pu1_dks, sharded.dtype());
  auto* impl = static_cast<SpyreTensorImpl*>(view.unsafeGetTensorImpl());
  std::vector<int64_t> shard_size = info.global_shape;
  shard_size[info.shard_dim] /= info.num_shards;
  impl->set_sizes_contiguous(shard_size);
  // The layout every shard was allocated with (spyre_empty_sharded), rather
  // than `sharded`'s own: a view may carry another layout.
  impl->spyre_layout = SpyreTensorLayout(shard_size, info.dtype);
  return view;
}

// Copy between a CPU tensor and a sharded Spyre tensor one shard at a time:
// each shard goes through the ordinary layout-aware copy into (or out of) a
// single-chunk view of its own chunk. Whole-tensor copies use the fast path
// below (H2D enqueues every DMA before one synchronize; D2H double-buffers
// two shard-sized staging tensors so the write-back of shard i-1 overlaps
// shard i's DMA); box views copy one shard at a time with a per-shard
// synchronize. Either way the copy is blocking: the destination is valid
// only after every shard copy has completed.
//
// A box view of a sharded tensor (see sharded_box) is copied to the
// CPU from the shards it overlaps: each of them is copied whole into a CPU
// staging buffer, and the part inside the box is copied out of it on the
// CPU. Copies into a box view are not supported yet.
void copy_sharded(const at::Tensor& self, const at::Tensor& dst) {
  const bool host2device = self.is_cpu() && spyre_is_sharded(dst);
  const at::Tensor& sharded = host2device ? dst : self;
  const at::Tensor& host = host2device ? self : dst;
  TORCH_CHECK(host.is_cpu(),
              "sharded Spyre tensors can only be copied to or from the CPU");
  const auto& info = *sharding_of(sharded)->sharding;
  // A view(dtype) keeps the sharded storage but not its dtype: name it before
  // the box check below rejects it with a box-view message (a byte view has
  // other sizes), and before the copy misinterprets the bytes (a same-size
  // view passes the box check).
  TORCH_CHECK(sharded.scalar_type() == info.dtype,
              "copies of a dtype view of a sharded Spyre tensor are not "
              "supported: its dtype no longer matches the sharded allocation (",
              sharded.scalar_type(), " vs ", info.dtype, "). ", kCopyAdvice);
  const auto box = sharded_box(sharded, sharded.sizes(), sharded.strides(),
                               sharded.storage_offset());
  TORCH_CHECK(box.has_value(),
              "sharded Spyre tensors only support copies of the whole tensor "
              "or of a block of it (view: ",
              sharded.sizes(), " with strides ", sharded.strides(),
              " at storage offset ", sharded.storage_offset(), ")");
  TORCH_CHECK(host.sizes() == sharded.sizes(),
              "copy shape mismatch: ", host.sizes(), " vs ", sharded.sizes());
  // Copies to the CPU may change the dtype (#5824): each shard's staging
  // buffer below is allocated in the host dtype, and the D2H conversion is
  // bounded by that buffer's size (the host_capacity the DMA factories take).
  // Converting copies to the device are untested and stay rejected.
  TORCH_CHECK(!host2device || host.dtype() == sharded.dtype(),
              "sharded Spyre tensors can only be copied to the device "
              "without a dtype change (got ",
              host.dtype(), " -> ", sharded.dtype(), ")");
  const bool whole =
      sharded.sizes().equals(c10::IntArrayRef(info.global_shape));
  TORCH_CHECK(whole || !host2device,
              "copies into a view of a sharded Spyre tensor are not supported "
              "yet; only copies to the CPU are (view: ",
              sharded.sizes(), " of ", info.global_shape, ")");
  const int64_t dim = info.shard_dim;
  const int64_t extent = info.global_shape[dim] / info.num_shards;
  const int64_t box_lo = box->start[dim];
  const int64_t box_hi = box_lo + box->sizes[dim];
  // The host tensor has the view's shape, which may drop dimensions of the
  // box (a select). Alias it in the box's full rank, with extent 1 in each
  // dropped dimension, so the narrows below index the base's dimensions.
  const int64_t rank = static_cast<int64_t>(info.global_shape.size());
  std::vector<int64_t> host_strides(rank, 1);
  for (int64_t d = 0; d < rank; ++d) {
    if (box->dims[d] >= 0) host_strides[d] = host.stride(box->dims[d]);
  }
  const at::Tensor host_box = host.as_strided(box->sizes, host_strides);

  SpyreStream stream = getCurrentStream(sharded.device());
  if (whole) {
    // Fast path for the whole tensor (issue #5832): enqueue one DMA per
    // shard and synchronize once at the end, instead of a per-shard
    // synchronize that serializes every transfer behind the previous one.
    //
    // The host slices are passed to copyAsync as they are — strided for a
    // non-contiguous shard axis, at a storage offset for every shard but
    // the first — so the DataConversionInfo carries the offsets and
    // strides and flex's conversion honors them:
    //   - H2D, launchOperation(DmaParams) runs deeptools::ConvertData on
    //     the calling thread into a flex-owned staging buffer
    //     (prepareDmaTransfer + attachStagedSource) whenever the DCI is
    //     kept, so the user's pages are not read after copyAsync returns
    //     and no torch-spyre staging tensor is needed. The repack of
    //     shard i+1 (ConvertData on the calling thread) therefore overlaps
    //     shard i's in-flight DMA. Exception: the identity raw-DMA case
    //     below, where the scheduler thread reads the source pages after
    //     return — safe only because this function synchronizes before
    //     returning and the source outlives the loop; do not drop the
    //     trailing synchronize. That flex-owned repack staging is held
    //     per shard until its DMA completes, so peak H2D staging is
    //     bounded only by DMA progress — up to the whole tensor for a
    //     to_sharded of weights — unlike the two-buffer D2H window below.
    //   - D2H, the DMA lands in a flex-owned staging buffer and the
    //     write-back runs as the op's post-DMA callback whenever the DCI
    //     is kept (a padded or dtype-changing shard); copyAsync holds the
    //     host storage alive until the op completes. An unpadded
    //     same-dtype shard is dense at offset 0 covering its staging
    //     tensor, so copyAsync strips the DCI and the DMA writes straight
    //     into it. Either way the host slices cannot be the DMA
    //     destinations (a strided slice cannot be scattered into on the
    //     host side, and deeptools::ConvertData zero-fills the destination
    //     storage before the conversion's destination offset, which would
    //     wipe the earlier shards of a contiguous-but-offset slice), so
    //     every shard lands in one of two shard-sized staging tensors and
    //     is written into the host tensor while the next shard's DMA is
    //     in flight.
    // The identity (DCI-less) raw-DMA path in copyAsync is only taken for
    // a dense source/destination at storage offset 0 covering the
    // allocation (dci_is_identity_copy rejects offsets, strides and
    // padding), which for a whole-tensor copy is at most the first shard
    // of a contiguous Shard(0) host tensor — where the raw DMA is also
    // the correct byte range. Every other slice keeps its DCI.
    //
    // The shard views must outlive the DMAs: flex's RuntimeOperation keeps
    // the raw CompositeAddress pointer, which lives in the view's
    // ShardViewCtx and is freed when the view tensor is destroyed. Hold
    // them until after the synchronize (the per-shard synchronize in the
    // box path below provides the same guarantee one shard at a time).
    // A host source whose layout the DCI cannot describe — an expanded
    // (stride-0) source drops the expanded dim (#6543 case 1) — is
    // materialized once up front; the narrow below then runs on the dense
    // copy.
    const at::Tensor host_src =
        host2device && !host.is_non_overlapping_and_dense() ? host.contiguous()
                                                            : host;
    std::vector<at::Tensor> shard_views;
    shard_views.reserve(info.num_shards);
    // D2H only: the two staging tensors. Shard i lands in staging[i % 2];
    // the buffer is reused for shard i + 2 only after the synchronize in
    // iteration i + 2, by which time shard i's DMA (enqueued two
    // iterations earlier) has completed and its write-back has already
    // run on this thread. Bounded to two shard-sized buffers however many
    // shards there are, so a multi-GB gather does not double host memory.
    at::Tensor staging[2];
    // If an enqueue throws, shards 0..k-1 are already in flight and still
    // reference the views and staging below; synchronize before unwinding
    // destroys them, or the DMAs read freed memory (the same hazard the
    // keep-alive comment above describes). The stream may itself be the
    // reason for the failure, so a throwing synchronize must not mask the
    // original exception.
    try {
      for (int64_t i = 0; i < info.num_shards; ++i) {
        shard_views.push_back(spyre_shard_view(sharded, i));
        const at::Tensor& shard = shard_views.back();
        at::Tensor host_slice =
            (host2device ? host_src : host).narrow(dim, i * extent, extent);
        if (host2device) {
          stream.copyAsync(host_slice, shard);
          continue;
        }
        at::Tensor& buf = staging[i % 2];
        if (!buf.defined()) {
          buf = at::empty(shard.sizes(), host.options());
        }
        if (i >= 1) {
          // Shard i-1 has landed in staging[(i-1) % 2]; its write-back
          // below overlaps shard i's DMA. The synchronize is stream-wide,
          // so it retires everything enqueued so far — including shard
          // i-1, which the write-back below reads — and in particular
          // shard i-2, whose write-back already ran in iteration i-1,
          // freeing staging[i % 2] for reuse.
          stream.synchronize();
        }
        stream.copyAsync(shard, buf);
        if (i >= 1) {
          host.narrow(dim, (i - 1) * extent, extent)
              .copy_(staging[(i - 1) % 2]);
        }
      }
      // The copy is blocking by contract: return only after every shard
      // has landed.
      stream.synchronize();
      if (!host2device && info.num_shards > 0) {
        host.narrow(dim, (info.num_shards - 1) * extent, extent)
            .copy_(staging[(info.num_shards - 1) % 2]);
      }
    }
    catch (...) {
      try {
        stream.synchronize();
      }
      catch (...) {
      }
      throw;
    }
    return;
  }
  for (int64_t i = box_lo / extent; i * extent < box_hi; ++i) {
    // The rows of shard i (along the shard dimension) inside the box.
    const int64_t lo = std::max(box_lo, i * extent);
    const int64_t hi = std::min(box_hi, (i + 1) * extent);
    at::Tensor shard = spyre_shard_view(sharded, i);
    at::Tensor host_slice = host_box.narrow(dim, lo - box_lo, hi - lo);
    if (host2device) {
      at::Tensor staging = host_slice.contiguous();
      stream.copyAsync(staging, shard);
      // staging must outlive the DMA; synchronize per shard.
      stream.synchronize();
    } else {
      at::Tensor staging = at::empty(shard.sizes(), host.options());
      stream.copyAsync(shard, staging);
      stream.synchronize();
      at::Tensor part = staging.narrow(dim, lo - i * extent, hi - lo);
      for (int64_t d = 0; d < rank; ++d) {
        if (d != dim) part = part.narrow(d, box->start[d], box->sizes[d]);
      }
      host_slice.copy_(part);
    }
  }
}

}  // namespace

namespace {

// True when a view cannot be read in place because it starts inside a stick
// and runs past the end of it. The descriptors built from valid_elements and
// the storage offset cannot express that: a slice along any other dim is a box
// of whole rows. Only the stick pairs can hold such a view, so only they are
// checked.
bool view_crosses_stick(const SpyreTensorLayout& stl, c10::IntArrayRef sizes,
                        c10::IntArrayRef strides, int64_t storage_offset) {
  for (const StickPair& pair : stick_pairs(stl)) {
    const int64_t stick_stride = stl.stride_map[pair.inner];
    if (stick_stride <= 0 || pair.valid_count <= 0) continue;
    const int64_t stick_size = stl.device_size[pair.inner];
    // Position of the view's first element within its stick.
    const int64_t start =
        ((storage_offset / stick_stride) % pair.valid_count) % stick_size;
    // Number of elements the view takes along the stick dim.
    int64_t extent = 1;
    for (size_t i = 0; i < sizes.size(); i++) {
      if (strides[i] == stick_stride) extent = std::max(extent, sizes[i]);
    }
    if (start != 0 && start + extent > stick_size) return true;
  }
  return false;
}

// True when two distinct indices of the view address the same element
// (as_strided, unfold). Dims are ordered by stride; each must start past the
// extent of the dims inside it.
bool view_overlaps_itself(c10::IntArrayRef sizes, c10::IntArrayRef strides) {
  std::vector<std::pair<int64_t, int64_t>> dims;  // (stride, size)
  for (size_t i = 0; i < sizes.size(); i++) {
    if (sizes[i] > 1) dims.emplace_back(strides[i], sizes[i]);
  }
  std::sort(dims.begin(), dims.end());
  int64_t extent = 1;  // elements spanned by the finer dims
  for (const auto& [stride, size] : dims) {
    if (stride < extent) return true;
    extent = stride * (size - 1) + extent;
  }
  return false;
}

// True when D2H of `self` cannot DMA straight out of its allocation: it is
// expanded, it overlaps itself, or it is a slice that cannot be read in place.
// The whole allocation is then copied to the host and the view applied there.
bool needs_host_staging(const at::Tensor& self, const SpyreTensorLayout& stl) {
  const auto is_zero_or_negative = [](int64_t s) { return s < 1; };
  if (std::ranges::any_of(self.strides(), is_zero_or_negative)) {
    return true;  // expanded or broadcast
  }
  if (view_overlaps_itself(self.sizes(), self.strides())) return true;
  // A view dim below the layout's largest stride that is not a layout stride
  // (a step inside a stick, as in x[::2]) selects elements the descriptors
  // cannot express. Dims above every layout stride are outer offsets and stay.
  int64_t max_stride = 0;
  std::set<int64_t> layout_strides;
  for (const int64_t s : stl.stride_map) {
    if (s > 0) {
      layout_strides.insert(s);
      max_stride = std::max(max_stride, s);
    }
  }
  for (int64_t i = 0; i < self.dim(); i++) {
    const int64_t s = self.stride(i);
    if (self.size(i) > 1 && s > 0 && s < max_stride &&
        !layout_strides.contains(s)) {
      return true;
    }
  }
  // A view covering every stored element is a plain DMA, but only if its
  // strides are expressible (checked above): a full-size view whose inner dim
  // spans two sticks, such as a reshape to a wider stick, is not.
  if (valid_element_count(stl) == self.numel()) return false;
  return view_crosses_stick(stl, self.sizes(), self.strides(),
                            self.storage_offset());
}

// D2H copy of `self` through a host copy of its whole allocation, with the view
// applied on the host. Always blocking: the host buffer is local, and the view
// is read from it before it is freed. This stages the whole layout span, not
// just the view, so it is a fallback for views the descriptors cannot express;
// do not route views that DMA directly through it.
void copy_view_via_host_allocation(const at::Tensor& self,
                                   const at::Tensor& dst,
                                   const SpyreTensorLayout& stl,
                                   SpyreStream& stream) {
  // The layout's strides are host storage strides, as are the view's, so a flat
  // host buffer spanning the layout holds each element at its storage index and
  // the view applies to it directly. Spanning is the furthest host element any
  // device dim reaches, bounded by the storage.
  int64_t extent = 1;
  for (size_t j = 0; j < stl.stride_map.size(); j++) {
    if (stl.stride_map[j] > 0) {
      extent = std::max(extent, stl.device_size[j] * stl.stride_map[j]);
    }
  }
  extent =
      std::min<int64_t>(extent, self.storage().nbytes() / self.element_size());
  // The view must lie inside the staged span, or as_strided below reads past
  // the host buffer.
  int64_t reach = self.storage_offset() + 1;
  for (int64_t i = 0; i < self.dim(); i++) {
    reach += (self.size(i) - 1) * self.stride(i);
  }
  TORCH_CHECK(reach <= extent, "View reaches host element ", reach,
              " outside the staged layout span of ", extent, " elements");
  const at::Tensor device_alloc =
      at::as_strided(self, {extent}, {1}, /*storage_offset=*/0);
  const at::Tensor host_alloc = at::empty({extent}, dst.options());

  stream.copyAsync(device_alloc, host_alloc);
  stream.synchronize();
  const at::Tensor view_out = host_alloc.as_strided(
      self.sizes(), self.strides(), self.storage_offset());
  dst.copy_(view_out);
}

}  // namespace

at::Tensor spyre_copy_from(const at::Tensor& self, const at::Tensor& dst,
                           bool non_blocking) {
  // Gate async transfers with SPYRE_DISABLE_ASYNC_H2D for debugging and
  // stabilizing CI. Checked once and cached for performance.
  // Disabled (off) by default; set SPYRE_DISABLE_ASYNC_H2D=0 to opt-in.
  static const bool disable_async_h2d = []() {
    const char* env = std::getenv("SPYRE_DISABLE_ASYNC_H2D");
    if (!env) {
      return true;  // Off by default
    }
    return std::strcmp(env, "0") != 0;
  }();

  if (disable_async_h2d) {
    non_blocking = false;
  }

  // As aten::_copy_from does; the DMA path below has no zero-size transfer.
  if (self.numel() == 0) {
    return dst;
  }
  if (spyre_is_sharded(self) || spyre_is_sharded(dst)) {
    // Sharded copies are blocking by contract; non_blocking is honored by
    // completing before return.
    copy_sharded(self, dst);
    return dst;
  }

  // Reject a Spyre tensor without a device layout (a dtype view) before any
  // of the paths below reads its layout.
  SpyreTensorImpl* self_impl =
      self.is_privateuseone()
          ? spyre_impl_or_reject(self, "a copy", kCopyAdvice)
          : nullptr;
  if (dst.is_privateuseone()) spyre_impl_or_reject(dst, "a copy", kCopyAdvice);

  if (dst.is_privateuseone()) {
    SpyreStream stream = getCurrentStream(dst.device());
    stream.copyAsync(self, dst, /*stage_pageable_h2d=*/non_blocking);
    if (!non_blocking) stream.synchronize();
    return dst;
  }

  SpyreStream stream = getCurrentStream(self.device());
  if (self_impl != nullptr) {
    const auto& stl = self_impl->spyre_layout;
    if (needs_host_staging(self, stl)) {
      copy_view_via_host_allocation(self, dst, stl, stream);
      return dst;
    }
  }
  stream.copyAsync(self, dst, /*stage_pageable_h2d=*/non_blocking);
  if (!non_blocking) stream.synchronize();
  return dst;
}

at::Tensor empty_with_layout(
    c10::IntArrayRef size, SpyreTensorLayout device_layout,
    std::optional<c10::ScalarType> dtype_opt,
    std::optional<c10::Layout> layout_opt,
    std::optional<c10::Device> device_opt, std::optional<bool> pin_memory_opt,
    std::optional<c10::MemoryFormat> memory_format_opt) {
  c10::Device device = device_opt.value_or(
      c10::impl::VirtualGuardImpl{c10::DeviceType::PrivateUse1}.getDevice());
  SPYRE_RUNTIME_DEBUG() << "shape=" << size << " on Spyre " << device;
  const auto dtype = c10::dtype_or_default(dtype_opt);
  TORCH_CHECK(device.is_privateuseone());
  TORCH_CHECK(c10::layout_or_default(layout_opt) == c10::Layout::Strided,
              "Non strided layout not supported");
  TORCH_CHECK(!c10::pinned_memory_or_default(pin_memory_opt),
              "Pin memory can only be on CPU");
  TORCH_CHECK(spyre::is_supported_dtype(dtype),
              "Spyre backend does not support dtype ", dtype);
  const auto memory_format =
      memory_format_opt.value_or(c10::MemoryFormat::Contiguous);
  TORCH_CHECK(memory_format == c10::MemoryFormat::Contiguous ||
                  memory_format == c10::MemoryFormat::Preserve,
              "Spyre backend only supports contiguous memory format, got: ",
              memory_format);
  const c10::DeviceGuard device_guard(device);

  size_t size_bytes = allocation_bytes(device_layout, size, dtype);
  constexpr c10::DispatchKeySet pu1_dks(c10::DispatchKey::PrivateUse1);
  auto tensor = at::detail::make_tensor_base<SpyreTensorImpl>(
      c10::Storage(c10::make_intrusive<SpyreStorageImpl>(
          c10::StorageImpl::use_byte_size_t(), size_bytes,
          &SpyreAllocator::instance(),
          /*resizeable=*/true)),
      pu1_dks, c10::scalarTypeToTypeMeta(dtype));

  auto spyre_tensor_impl =
      static_cast<SpyreTensorImpl*>(tensor.unsafeGetTensorImpl());
  spyre_tensor_impl->set_sizes_contiguous(size);
  spyre_tensor_impl->spyre_layout = device_layout;
  SPYRE_RUNTIME_DEBUG() << "SpyreTensorLayout: " << device_layout.toString();
  return tensor;
}

at::Tensor py_empty_with_layout(
    c10::IntArrayRef size, SpyreTensorLayout device_layout,
    std::optional<c10::ScalarType> dtype_opt,
    std::optional<c10::Device> device_opt, std::optional<bool> pin_memory_opt,
    std::optional<c10::MemoryFormat> memory_format_opt) {
  return empty_with_layout(size, device_layout, dtype_opt,
                           /*layout_opt=*/std::nullopt, device_opt,
                           pin_memory_opt, memory_format_opt);
}

// Checks a resize of a max-reserved tensor against its reservation and returns
// the layout size pinned at each reserved dim's max. Only reserved dims may
// change, the rank must be unchanged, and the new size must be a legal step.
std::vector<int64_t> pinned_reserved_layout_size(
    const SpyreTensorImpl& self_impl, const at::Tensor& self,
    c10::IntArrayRef size_int) {
  std::vector<int64_t> layout_size = size_int.vec();
  if (!self_impl.reserved_dims.empty()) {
    // reserved_dims keys are absolute dim indices. If the shape, strides or
    // offset no longer match the allocation, a key can name a different axis
    // than it did, and every check below would validate the wrong dimension.
    // That happens after an in-place change (t_, squeeze_, as_strided_, ...)
    // and on a view that changed the geometry (a slice, a reshape). Fail rather
    // than trust it; falling through as "unreserved" would reallocate instead.
    TORCH_CHECK(self_impl.has_intact_reservation(),
                "resize_ on a max-reserved Spyre tensor: this tensor's shape, "
                "strides or storage offset no longer match the allocation, so "
                "the reservation no longer refers to the same axis. This "
                "happens after an in-place change (t_(), transpose_(), "
                "squeeze_(), as_strided_()) and on a view that changed the "
                "geometry (a slice, a reshape). current shape=",
                self.sizes());
  }
  {
    // Scope today: at most one entry, so this loop runs once; the guard is
    // already written per-dim so a later second entry needs no changes here.
    for (const auto& [rdim, info] : self_impl.reserved_dims) {
      // The reservation's contract is "only reserved dims move": the buffer
      // was sized from the shape at allocation time with just `rdim` padded
      // to info.max, so every other dim must stay exactly what it currently
      // is, and the rank must be unchanged. Checking only
      // `rdim < size_int.size()` is not enough — e.g. resize_([56, 32] ->
      // [32]) keeps rdim=0 in bounds of the new 1-D shape while actually
      // collapsing away the reserved axis entirely.
      TORCH_CHECK(static_cast<int64_t>(size_int.size()) == self.dim(),
                  "resize_ on a max-reserved Spyre tensor (dim=", rdim,
                  ", max=", info.max,
                  ") must keep the same rank; current shape=", self.sizes(),
                  ", requested shape=", size_int);
      // Explicit bound before size_int[rdim] below: the rank check above
      // only says size_int matches self, not that rdim is a valid index.
      TORCH_CHECK(rdim >= 0 && rdim < static_cast<int64_t>(size_int.size()),
                  "resize_ on a max-reserved Spyre tensor: reserved dim ", rdim,
                  " is out of range for requested shape=", size_int);
      for (int64_t d = 0; d < static_cast<int64_t>(size_int.size()); d++) {
        if (d == rdim) continue;
        TORCH_CHECK(size_int[d] == self.sizes()[d],
                    "resize_ on a max-reserved Spyre tensor (dim=", rdim,
                    ") may only change the reserved dim; dim ", d,
                    " would change from ", self.sizes()[d], " to ",
                    size_int[d]);
      }
      TORCH_CHECK(size_int[rdim] >= info.min && size_int[rdim] <= info.max,
                  "resize_ to ", size_int[rdim], " at dim ", rdim,
                  " is outside the reservation [min=", info.min,
                  ", max=", info.max,
                  "] established by tensor.to(\"spyre\", dynamic=...)");
      TORCH_CHECK(size_int[rdim] % info.granularity == 0, "resize_ to ",
                  size_int[rdim], " at dim ", rdim,
                  " is not a multiple of the reservation's granularity=",
                  info.granularity);
      layout_size[rdim] = info.max;
    }
  }
  return layout_size;
}

const at::Tensor& spyre_resize_(
    const at::Tensor& self, c10::SymIntArrayRef size,
    std::optional<c10::MemoryFormat> memory_format_opt) {
  auto size_int = c10::asIntArrayRefUnchecked(size);
  // Case 1: No-op.
  if (self.sizes() == size_int && self.is_contiguous()) {
    return self;
  }
  TORCH_CHECK(memory_format_opt != c10::MemoryFormat::Preserve,
              "aten::resize_ does not support MemoryFormat::Preserve");
  TORCH_CHECK(!memory_format_opt.has_value() ||
                  *memory_format_opt == c10::MemoryFormat::Contiguous,
              "aten::resize_ on Spyre only supports contiguous memory format");
  const auto dtype = c10::typeMetaToScalarType(self.dtype());
  TORCH_CHECK(spyre::is_supported_dtype(dtype),
              "Spyre backend does not support dtype ", dtype);
  // A sharded tensor's storage is one allocation per shard, so it cannot be
  // reinterpreted in place: the sharding record (shard dim, count, per-shard
  // bytes, global shape) would keep describing the old shape. Instead
  // reallocate as sharded storage with the same placement (shard dim and
  // count) and a recomputed shard-local layout, when the new shape still
  // divides into non-empty shards (#5825). Two deliberate deviations from
  // PyTorch's resize_ contract: contents are UNDEFINED (PyTorch preserves
  // existing elements in flat order and keeps the storage when shrinking;
  // per-shard allocations cannot honor either), and only THIS tensor moves
  // to the new storage (PyTorch grows the shared StorageImpl in place, so
  // aliases see the change; here, aliases keep the old storage and stay
  // valid on it). The tensor never silently becomes unified storage.
  // Shape admissibility beyond divisibility (whole sticks, one device dim
  // divided) is the compiler's check and fails closed at compile, before
  // any launch.
  if (spyre_is_sharded(self)) {
    auto* self_impl = spyre_impl_or_reject(self, "resize_", kResizeAdvice);
    TORCH_CHECK(self_impl->reserved_dims.empty(),
                "resize_ on a sharded Spyre tensor with a max reservation is "
                "not supported");
    const ShardedStorageInfo& info = *sharding_of(self)->sharding;
    // Only the whole base may be resized: a view of sharded storage (a box
    // view x[8:16], or an empty view x[5:5]) carries a storage offset, and
    // the reallocation below swaps in fresh storage whose addressing
    // assumes base offset 0 -- the view would read and write at the old
    // offset into storage that no longer contains it (PR #6866 review).
    // The base is exactly offset 0 with the recorded global shape; an
    // identity view (detach) shares both and stays admissible.
    TORCH_CHECK(
        self.storage_offset() == 0 &&
            self.sizes().equals(c10::IntArrayRef(info.global_shape)),
        "resize_ of a sharded Spyre tensor is supported on the whole base "
        "tensor only; this is a view of shape ",
        self.sizes(), " at storage offset ", self.storage_offset(),
        " of a base with shape ", info.global_shape,
        " (resize the base tensor instead)");
    const int64_t rank = static_cast<int64_t>(size_int.size());
    TORCH_CHECK(rank == static_cast<int64_t>(info.global_shape.size()),
                "resize_ of a sharded Spyre tensor must keep its rank ",
                info.global_shape.size(), " (its shard dim ", info.shard_dim,
                " names an axis of that rank); requested shape ", size_int,
                " has rank ", rank);
    TORCH_CHECK(rank > 0 && info.shard_dim < rank,
                "resize_ of a sharded Spyre tensor to shape ", size_int,
                " leaves its shard dim ", info.shard_dim, " out of range");
    TORCH_CHECK(size_int[info.shard_dim] > 0 &&
                    size_int[info.shard_dim] % info.num_shards == 0,
                "resize_ of a sharded Spyre tensor to shape ", size_int,
                " would not divide into ", info.num_shards,
                " non-empty shards along dim ", info.shard_dim);
    // Name a zero-sized non-shard dim as the offending argument rather than
    // letting allocateShardedStorage fail with "requires nonzero shard
    // bytes".
    for (int64_t d = 0; d < rank; d++) {
      if (d == info.shard_dim) continue;
      TORCH_CHECK(size_int[d] > 0,
                  "resize_ of a sharded Spyre tensor to shape ", size_int,
                  " has a zero-sized dim ", d,
                  "; shard storage requires every dim outside the shard dim ",
                  info.shard_dim, " to be nonzero");
    }
    std::vector<int64_t> shard_size = size_int.vec();
    shard_size[info.shard_dim] /= info.num_shards;
    SpyreTensorLayout shard_layout(shard_size, dtype);
    const uint64_t shard_device_bytes = get_device_size_in_bytes(shard_layout);
    c10::DataPtr data_ptr = SpyreAllocator::allocateShardedStorage(
        info.shard_dim, info.num_shards, shard_device_bytes);
    auto* new_ctx = static_cast<SharedOwnerCtx*>(data_ptr.get_context());
    new_ctx->sharding->global_shape = size_int.vec();
    new_ctx->sharding->dtype = dtype;
    const size_t total_bytes = new_ctx->composite_addr.total_size();
    auto storage_impl = c10::make_intrusive<SpyreStorageImpl>(
        c10::StorageImpl::use_byte_size_t(), static_cast<int64_t>(total_bytes),
        std::move(data_ptr), &SpyreAllocator::instance());
    // The old shard storage may still receive an in-flight device write.
    // Replacing it below drops the last reference and frees it (the
    // allocator has no deferred-free machinery), so wait for the stream
    // first -- the same idiom the D2H staging copy uses.
    getCurrentStream(self.device()).synchronize();
    self_impl->set_storage_keep_dtype(c10::Storage(std::move(storage_impl)));
    self_impl->set_sizes_contiguous(size_int);
    self_impl->spyre_layout = shard_layout;
    SPYRE_RUNTIME_DEBUG() << "sharded resize to shape=" << size_int
                          << " shard layout=" << shard_layout.toString();
    return self;
  }

  auto* self_impl = spyre_impl_or_reject(self, "resize_", kResizeAdvice);

  // If this tensor was allocated via tensor.to("spyre", dynamic=...), its
  // storage/layout are already sized for each reserved dim's max.
  // Keep the layout pinned at that ceiling instead of recomputing it from
  // the concrete new size, so that:
  //  (a) growing or shrinking within [min, max] never reallocates,
  //      preserving the "single buffer, no realloc within bounds" contract
  //      the reservation exists for, and
  //  (b) the SpyreTensorLayout compared by the recompile guard stays
  //      identical across every concrete shape the reservation covers, so
  //      resizing never forces a spurious recompile.
  const std::vector<int64_t> layout_size =
      self_impl->reserved_dims.empty()
          ? size_int.vec()
          : pinned_reserved_layout_size(*self_impl, self, size_int);
  // Use STL device bytes (stick-padded) to determine if existing allocation
  // suffices. A reserved tensor keeps the layout it was allocated with: it
  // was sized for the maximum at allocation, derived from the host size or
  // given explicitly through device_layout=, and rebuilding it from the host
  // size here would replace an explicit layout with the default one, after
  // which every later read goes through a layout the bytes were not written
  // in (#6027). The plain path keeps rebuilding, as before.
  const SpyreTensorLayout new_layout =
      self_impl->reserved_dims.empty() ? SpyreTensorLayout(layout_size, dtype)
                                       : self_impl->spyre_layout;
  const size_t new_device_bytes = get_device_size_in_bytes(new_layout);
  const size_t new_cpu_bytes =
      at::detail::computeStorageNbytesContiguous(size_int, self.itemsize());
  const size_t new_size_bytes = std::max(new_device_bytes, new_cpu_bytes);
  // Case 2: Same-numel or shrink — reinterpret storage in-place, no data
  // moved. Growth is also handled here (without reallocating) when the
  // tensor is max-reserved and the grown shape still fits the reservation.
  // Only valid when new last dim ≤ old last dim; otherwise D2H reads into
  // stick padding.
  const int64_t new_numel = c10::multiply_integers(size_int);
  // Trivially true on the reserved path: the innermost dim can never be
  // the reserved one (checked above in spyre_empty_reserved), and every
  // non-reserved dim is pinned by the per-dim checks above, so this only
  // actually discriminates on the non-reserved (plain resize_) path.
  const bool last_dim_ok = size_int.empty() || self.sizes().empty() ||
                           size_int.back() <= self.sizes().back();
  // Name is "reserved and growing", not "growing within the reservation":
  // the actual bound check already happened in the per-dim TORCH_CHECKs
  // above, and new_size_bytes <= self.storage().nbytes() below is what
  // keeps this safe. This flag only decides whether growth is eligible
  // for the no-realloc branch at all.
  const bool reserved_and_growing =
      !self_impl->reserved_dims.empty() && new_numel > self.numel();
  if (new_size_bytes <= self.storage().nbytes() &&
      (new_numel <= self.numel() || reserved_and_growing) && last_dim_ok) {
    self_impl->set_sizes_contiguous(size_int);
    self_impl->spyre_layout = new_layout;
    SPYRE_RUNTIME_DEBUG() << "to shape=" << size_int
                          << " layout=" << self_impl->spyre_layout.toString();
    return self;
  }
  // Expected unreachable: every in-bounds resize_ of a reserved tensor is
  // caught by the branch above, since new_size_bytes is always <= the
  // storage already sized for max. Kept as fail-closed defence in depth
  // rather than removed, in case that invariant is ever violated upstream.
  TORCH_CHECK(self_impl->reserved_dims.empty(),
              "resize_ on a max-reserved Spyre tensor would require "
              "reallocation for target shape=",
              size_int, ", which breaks the reservation invariant");
  // Case 3: Reallocate — D2H → CPU resize_ → H2D. Handles expand and any
  // reshape where the new last dim > old last dim (stick-layout incompatible).
  // TODO(kunuruabhishek): avoid round-trip once restickify supports
  // cross-layout D2D copies.
  at::Tensor cpu_buf = self.cpu();
  cpu_buf.resize_(size_int);
  auto new_storage_impl = c10::make_intrusive<SpyreStorageImpl>(
      c10::StorageImpl::use_byte_size_t(), new_size_bytes,
      &SpyreAllocator::instance(), /*resizeable=*/true);
  self_impl->set_storage_keep_dtype(c10::Storage(new_storage_impl));
  self_impl->set_sizes_contiguous(size_int);
  self_impl->spyre_layout = new_layout;
  at::_copy_from(cpu_buf, self, /*non_blocking=*/false);
  SPYRE_RUNTIME_DEBUG() << "expand to shape=" << size_int
                        << " layout=" << self_impl->spyre_layout.toString();
  return self;
}

namespace {

// Launch a device-side MEMORY_FILL DMA over one composite address: every
// stick of it, padding included. createFillAsyncParams converts value to the
// dtype-specific fill pattern; launchFillAsync submits it.
void launch_device_fill(const flex::CompositeAddress* addr, double value,
                        c10::ScalarType scalar_type) {
  // Map torch dtype to DataFormats for the value->pattern conversion, which
  // flex::createFillAsyncParams performs internally.
  DataFormats dtype = get_device_dtype(scalar_type);

  // flex::createFillAsyncParams has no value->pattern conversion for the fp8
  // formats. Zero is the all-zero bit pattern in every format, and the fill
  // writes raw bytes, so a zero fill of fp8 storage can use any supported
  // format. A nonzero fp8 value would need an fp8 encoding, which we do not
  // have, so reject it here instead of failing inside the runtime.
  if (dtype == DataFormats::SEN143_FP8 || dtype == DataFormats::SEN152_FP8) {
    TORCH_CHECK(value == 0.0,
                "fill_ of a float8 Spyre tensor is only supported with the "
                "value 0 (the device fill has no fp8 pattern); got ",
                value);
    dtype = DataFormats::SEN169_FP16;
  }

  auto* params =
      flex::createFillAsyncParams(addr, value, dtype, /*use_dmai=*/true);
  struct Guard {
    flex::FillAsyncParams* p;
    ~Guard() {
      flex::destroyFillAsyncParams(p);
    }
  } guard{params};
  SpyreStream stream;
  stream.launchFillAsync(params);
}

// Fill a sharded tensor one shard at a time: each shard is its own
// single-chunk allocation, so a fill of each shard view covers the whole
// tensor. Only whole sharded tensors reach this (views of sharded tensors are
// rejected when created); the checks mirror copy_sharded's.
void fill_sharded(const at::Tensor& sharded, double value) {
  TORCH_CHECK(sharded.storage_offset() == 0 && sharded.is_contiguous(),
              "sharded Spyre tensors only support whole-tensor fills");
  const auto& info = *sharding_of(sharded)->sharding;
  TORCH_CHECK(sharded.sizes().equals(c10::IntArrayRef(info.global_shape)),
              "sharded Spyre tensors only support whole-tensor fills: tensor "
              "metadata no longer matches the sharded allocation (",
              sharded.sizes(), " vs ", info.global_shape, ")");
  TORCH_CHECK(sharded.scalar_type() == info.dtype,
              "sharded Spyre tensors only support whole-tensor fills: tensor "
              "dtype no longer matches the sharded allocation (",
              sharded.scalar_type(), " vs ", info.dtype, ")");
  for (int64_t i = 0; i < static_cast<int64_t>(info.num_shards); ++i) {
    at::Tensor shard = spyre_shard_view(sharded, i);
    launch_device_fill(get_composite_address(shard), value,
                       shard.scalar_type());
  }
}

}  // namespace

at::Tensor spyre_fill_tensor(const at::Tensor& self, double value) {
  TORCH_CHECK(self.is_privateuseone(),
              "spyre_fill_tensor: tensor must be on spyre device");
  TORCH_CHECK(self.numel() > 0, "spyre_fill_tensor: cannot fill empty tensor");

  // A sharded tensor's layout describes one shard, not the whole tensor, so
  // the view checks below do not apply to it; fill_sharded fills each shard
  // and rejects anything but the whole tensor.
  if (spyre_is_sharded(self)) {
    fill_sharded(self, value);
    return self;
  }

  // The device-side MEMORY_FILL below writes every stick of the composite
  // address, i.e. the whole storage, so it is only correct when self covers
  // every element of the tensor that owns the storage, each exactly once. A
  // partial view (d[8:16], d[:, 32:], d[:8], ...) would otherwise silently
  // overwrite the elements outside it.
  //  - self must be non-overlapping and dense: a broadcast view such as
  //    d[:1].expand(64, 64) has the base's offset and element count but
  //    covers only row 0. A transpose (d.t()) is dense and still fills.
  //  - The root (a tracked view's base, otherwise self) must be the whole
  //    tensor: at storage offset 0, with the elements its layout holds. That
  //    catches a tensor sharing storage without view tracking
  //    (d[8:16].detach()), and also a tracked view of one
  //    (d[8:16].detach().view(-1)), whose base is that partial tensor. For a
  //    reservation (to("spyre", dynamic=...)) the layout is sized for the
  //    reserved max, and the space beyond the current shape holds no other
  //    tensor's data, so the current shape is the whole tensor. A layout
  //    whose valid_elements is unknown ({}) is not checked.
  //  - A tracked view must also cover all of its base: the same storage
  //    offset and element count.
  // TODO(brunhe704): fill partial views that cover whole sticks with per-run
  // fills.
  TORCH_CHECK(self.is_non_overlapping_and_dense(),
              "fill_/zero_ of a broadcast or overlapping view of a Spyre "
              "tensor is not supported yet: the device fill writes every "
              "stick of the storage once (view: ",
              self.sizes(), " with strides ", self.strides(),
              "). Fill the underlying tensor, or a CPU copy, instead.");
  const at::TensorBase& root =
      self.is_view() ? self._base() : static_cast<const at::TensorBase&>(self);
  // A view(dtype) has no layout to check the fill against.
  const auto* root_impl = spyre_impl_or_reject(
      root, "fill_/zero_", "Fill the original tensor instead.");
  int64_t whole_elements = -1;  // -1: unknown, do not check the root
  if (root_impl->has_intact_reservation()) {
    whole_elements = root.numel();
  } else if (!root_impl->spyre_layout.valid_elements.empty()) {
    whole_elements = 1;
    for (const auto& [dims, count] : root_impl->spyre_layout.valid_elements) {
      whole_elements *= count;
    }
  }
  const bool root_is_whole =
      whole_elements < 0 ||
      (root.storage_offset() == 0 && root.numel() == whole_elements);
  const bool covers_root = self.storage_offset() == root.storage_offset() &&
                           self.numel() == root.numel();
  TORCH_CHECK(root_is_whole && covers_root,
              "fill_/zero_ of a partial view of a Spyre tensor is not "
              "supported yet: the device fill writes whole sticks of the "
              "storage, so it would also overwrite the elements outside the "
              "view (view: ",
              self.sizes(), " at storage offset ", self.storage_offset(),
              "; the whole tensor has ",
              whole_elements >= 0 ? whole_elements : root.numel(),
              " elements at storage offset ",
              whole_elements >= 0 ? 0 : root.storage_offset(),
              "). Fill the whole tensor, or fill a CPU copy and copy it "
              "back.");

  launch_device_fill(get_composite_address(self), value, self.scalar_type());
  return self;
}

at::Tensor& spyre_set_source_tensor(at::Tensor& result,
                                    const at::Tensor& source) {
  // Validate before mutating: spyre_set_storage rebinds result's storage,
  // and if either tensor is rejected here after that rebinding, the failed
  // set_ would leave result on the source's storage (e.g.
  // a.set_(b.view(torch.int16).view(torch.float16))). The TensorImpl is the
  // same object before and after the rebinding, so out_impl taken on result
  // is still the one spyre_set_storage mutates.
  auto* src_impl = spyre_impl_or_reject(source, "set_", kSetAdvice);
  auto* out_impl = spyre_impl_or_reject(result, "set_", kSetAdvice);
  // set_(source_tensor) is set_ of the source's storage with its metadata;
  // the geometry rules in spyre_set_storage apply unchanged.
  auto& out =
      spyre_set_storage(result, source.storage(), source.storage_offset(),
                        source.sizes(), source.strides());
  // The storage rebinding above moves bytes, not device layout: a plain
  // (unified) Spyre source leaves the result's spyre_layout
  // metadata describing the RESULT's old shape, so the source's bytes
  // would be read through the wrong layout whenever the two differ
  // (PR #6866 review). A sharded source already rebuilt them in
  // spyre_set_storage's sharded branch; take them from the source here.
  // (A non-Spyre source never reaches this point: core PyTorch rejects
  // set_ across devices -- "the devices must match" -- before the
  // PrivateUse1 kernel runs.)
  out_impl->spyre_layout = src_impl->spyre_layout;
  // The reservation contract travels with the storage it sized: without
  // it, a later resize_ of the result would rebuild the layout from the
  // concrete shape and diverge from the layout the buffer was written in.
  out_impl->reserved_dims = src_impl->reserved_dims;
  return out;
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("empty.memory_format", TORCH_FN(spyre_empty));
  m.impl("empty_strided", TORCH_FN(spyre_empty_strided));
  m.impl("set_.source_Storage_storage_offset", TORCH_FN(spyre_set_storage));
  m.impl("set_.source_Tensor", TORCH_FN(spyre_set_source_tensor));
  m.impl("resize_", TORCH_FN(spyre_resize_));
}

}  // namespace spyre
