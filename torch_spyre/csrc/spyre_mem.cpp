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
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "logging.h"
#include "module.h"
#include "spyre_allocator.h"
#include "spyre_composite_address.h"
#include "spyre_pinned_allocator.h"
#include "spyre_storage_impl.h"
#include "spyre_stream.h"
#include "spyre_tensor_impl.h"
#include "types_mapping.h"

namespace py = pybind11;

namespace deeptools {
// Exported by libdeeptools-host, which _C links; its header
// (sendataconvert/sen_data_convert.h) is not installed. Converts with `ci`
// from `in` into `out`, first checking that every write stays within
// `out_capacity_bytes`.
void ConvertData(void* out, size_t out_capacity_bytes, const void* in,
                 const data_conversion_info& ci);
}  // namespace deeptools

namespace spyre {

/*
 * Whether device dim `j` is padding the compiler added, holding no host
 * element: a non-stick dim with stride_map 0 that records one valid element.
 * The padding pass records that; the geometry alone could also be a dim of
 * data, and a layout with unknown valid elements ({}) has no padding dim.
 */
auto is_padding_dim(const SpyreTensorLayout& stl, int j) -> bool {
  const int device_rank = stl.stride_map.size();
  if (j >= device_rank - 1 || stl.device_size[j] <= 1 ||
      stl.stride_map[j] != 0) {
    return false;
  }
  const auto valid = stl.valid_elements.find({j});
  return valid != stl.valid_elements.end() && valid->second == 1;
}

/*
 * Device dim that counts the sticks of the stick dim.
 *
 * The default layout is [..., stick count, rows, stick], so the stick count is
 * the second dim outside the stick. Padding dims are skipped on the way out:
 * a size-1 restickify's gap dim can sit just outside the stick. When fewer
 * than two data dims sit outside the stick, the position rank - 3 (or 0) is
 * kept.
 */
auto stick_count_dim_index(const SpyreTensorLayout& stl) -> int {
  const int device_rank = stl.stride_map.size();
  int data_dims = 0;
  for (int j = device_rank - 2; j >= 0; j--) {
    if (is_padding_dim(stl, j)) continue;
    if (++data_dims == 2) return j;
  }
  return device_rank > 2 ? device_rank - 3 : 0;
}

/*
 * CPU stride for a dimension.
 *
 * @param sizes: dimension sizes of the CPU tensor
 * @param strides: dimension strides of the CPU tensor
 * @param stl: SpyreTensorLayout of dev tensor
 * @return index in `strides` that the `stride_map` value corresponds to.
 */
auto get_dim_map(c10::IntArrayRef sizes, c10::IntArrayRef strides,
                 const SpyreTensorLayout& stl) -> std::vector<int> {
  const std::vector<int64_t>& device_sizes = stl.device_size;
  const std::vector<int64_t>& stride_map = stl.stride_map;
  const int host_rank = strides.size();
  const int device_rank = stride_map.size();
  const int stick_dim_index = stick_count_dim_index(stl);

  std::vector<int64_t> max_stride_le(device_rank, 0);
  std::vector<int> dim_map(device_rank, -1);

  for (int i = 0; i < host_rank; i++) {
    // Size 1 dimensions are ignored.
    if (sizes[i] == 1) continue;

    const int64_t hst = strides[i];

    // Expanded dimensions are ignored.
    if (hst == 0) continue;

    for (int j = 0; j < device_rank; j++) {
      // Size 1 dimensions are ignored.
      if (device_sizes[j] == 1) continue;

      const int64_t dst = stride_map[j];
      if (hst > max_stride_le[j] && hst <= dst) {
        max_stride_le[j] = hst;
        dim_map[j] = i;
      }
    }
  }

  if (dim_map[stick_dim_index] != -1) {
    dim_map[stick_dim_index] = dim_map[device_rank - 1];
  }

  return dim_map;
}

/* Generates the tile mapping between `strides` and `stride_map`.
 *
 * @param sizes: dimension sizes of the CPU tensor
 * @param strides: dimension strides of the CPU tensor
 * @param stl: SpyreTensorLayout of dev tensor
 * @return ordered indices (from back-to-front) in `stride_map` that the
 *         `strides` value corresponds to
 */
auto get_tile_map(c10::IntArrayRef sizes, c10::IntArrayRef strides,
                  const SpyreTensorLayout& stl)
    -> std::vector<std::vector<int>> {
  const std::vector<int> dim_map = get_dim_map(sizes, strides, stl);
  c10::IntArrayRef stride_map = stl.stride_map;

  const int host_rank = strides.size();
  const int device_rank = stride_map.size();

  // Get the mapping of the indices of each dim in the dim map, ordered based
  // on increasing stride map value.
  //
  // Each pair in the inner vector comes in the form {stride, index}.
  //
  // For example:
  //   strides:       [320, 80, 1] ... which assumes sizes [*, 4, 80]
  //   device_sizes:  [4, 2, *, 64]
  //   stride_map:    [80, 64, 320, 1]
  //   dim_map:       [1, 2, 0, 2]
  //
  //   tile_pairs[0]: [(320, 2)]
  //   tile_pairs[1]: [(80, 0)]
  //   tile_pairs[2]: [(1, 3), (64, 1)]
  std::vector<std::map<int64_t, int>> tile_pairs(host_rank);

  const int stick_dim = dim_map[device_rank - 1];
  if (stick_dim != -1) {
    tile_pairs[stick_dim].insert({-1, device_rank - 1});
  }

  for (int i = device_rank - 2; i > -1; i--) {
    const int dim = dim_map[i];

    // Dimensions that do not appear in the dim map are ignored.
    if (dim == -1) continue;

    tile_pairs[dim].insert({stride_map[i], i});
  }

  // Reduce the tile pairs down to just the indices since the strides are no
  // longer needed now that mapping is ordered.
  //
  //   tile_pairs[0]: [(320, 2)]         ->  tile_map[0]: [2]
  //   tile_pairs[1]: [(80, 0)]          ->  tile_map[1]: [0]
  //   tile_pairs[2]: [(1, 3), (64, 1)]  ->  tile_map[2]: [3, 1]
  std::vector<std::vector<int>> tile_map(host_rank);
  for (int i = 0; i < host_rank; i++) {
    tile_map[i].reserve(tile_pairs[i].size());
    for (const auto& [stride, index] : tile_pairs[i]) {
      tile_map[i].push_back(index);
    }
  }

  return tile_map;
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

/**
 * Slice (or expand) between a dense host tensor and its copy with the stick
 * dim widened to `padded_width`. The stick dim steps over `inner_count`
 * elements, and `outer_count` counts the elements outside it.
 */
auto make_width_boundary_dcsi(int64_t outer_count, int64_t padded_width,
                              int64_t valid_width, int64_t inner_count,
                              bool padded_is_src) -> DataConversionStrideInfo {
  const int64_t src_width = padded_is_src ? padded_width : valid_width;
  const int64_t dst_width = padded_is_src ? valid_width : padded_width;
  DataConversionStrideInfo dcsi;
  dcsi.offset_src_ = 0;
  dcsi.offset_dst_ = 0;
  // Innermost first.
  if (inner_count == 1) {
    dcsi.size_ = {valid_width, outer_count};
    dcsi.stride_src_ = {1, src_width};
    dcsi.stride_dst_ = {1, dst_width};
  } else {
    dcsi.size_ = {inner_count, valid_width, outer_count};
    dcsi.stride_src_ = {1, inner_count, inner_count * src_width};
    dcsi.stride_dst_ = {1, inner_count, inner_count * dst_width};
  }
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
 * @param inner_count Product of the host sizes inside the stick host dim
 *                    (its host stride, for a dense host tensor).
 * @param dim Entry of the stick dim, filled by this function.
 * @param invert True for H2D (apply), false for D2H (restore).
 * @param boundary Pair-straddle adjustment, filled by this function.
 */
void ea_shuffle(const SpyreTensorLayout& stl, int64_t device_elem_stride,
                int64_t device_stick_stride, int64_t allocated_sticks,
                int64_t host_valid_width, int64_t outer_count,
                int64_t inner_count, deeptools::perdim_element_arrangement& dim,
                bool invert, EaPairBoundary& boundary) {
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
                                   inner_count, /*padded_is_src=*/!invert);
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
    -> deeptools::perdim_element_arrangement {
  deeptools::perdim_element_arrangement dim;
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
 * Fills out size and strides for each dimension of the tensor.
 *
 * @param sizes: dimension sizes of the CPU tensor
 * @param strides: dimension strides of the CPU tensor
 * @param cpu_offset: storage offset of the CPU tensor
 * @param device_offset: storage offset of the dev tensor
 * @param stl: SpyreTensorLayout of dev tensor
 * @param host2device: direction of data conversion
 * @param whole_dense_copy: the dev tensor covers its whole allocation, densely
 *                          and from storage offset 0, and the CPU tensor has
 *                          its strides (not a slice, an expanded view, or a
 *                          host view with gaps)
 * @param dimwise_ea: EA shuffle: receives, one entry per host dim (outermost
 *                    first), the permutation between STANDARD and the
 *                    staggered element arrangement of stl. The caller puts it
 *                    on the input side for D2H (restore) and on the output
 *                    side for H2D (apply). Left empty unless the layout is
 *                    staggered.
 * @param ea_boundary: receives the slice/expand of an odd number of stick
 *                     pairs (see ea_shuffle). When needed, the walk below
 *                     covers the pair-aligned (padded) width of the stick host
 *                     dim and the caller splices ea_boundary.boundary_dcsi
 *                     around it.
 * @return description of data conversion
 */
auto get_device_stride_infos(
    c10::IntArrayRef sizes, c10::IntArrayRef strides, int64_t cpu_offset,
    int64_t device_offset, SpyreTensorLayout stl, bool host2device,
    bool whole_dense_copy,
    std::vector<deeptools::perdim_element_arrangement>& dimwise_ea,
    EaPairBoundary& ea_boundary) -> std::vector<DataConversionStrideInfo> {
  std::vector<std::vector<int>> tile_map = get_tile_map(sizes, strides, stl);

  const int host_rank = strides.size();
  const int device_rank = stl.stride_map.size();

  // EA shuffle: copies of staggered layouts (D2H restore, H2D apply) need the
  // element arrangement shuffled.
  //
  // Known limitation:
  //
  // Slices of a staggered tensor: host storage offset must be aligned to whole
  // stick pairs (or sticks for FP32_TO_DL16 and QFP8CH); mid-pair offsets
  // misalign the sticks and are rejected. See issue #5556. Slices of the
  // device tensor: spyre_copy_from copies D2H slices whole, and generate_dci
  // rejects H2D copies into a slice.
  const bool shuffle_ea = is_ea_staggered(stl.element_arrangement);

  // EA shuffle: stick tiling facts. The innermost device dim holds the elements
  // of a stick, the host dim tiled into it is the stick dim, and the other
  // device dim that host dim is tiled into counts the sticks.
  const int stick_elem_dim = device_rank - 1;
  int stick_host_dim = -1;
  int stick_count_dev_dim = -1;
  bool stick_ambiguous = false;
  for (int i = 0; shuffle_ea && i < host_rank; i++) {
    const auto& tiles = tile_map[i];
    if (std::find(tiles.begin(), tiles.end(), stick_elem_dim) == tiles.end()) {
      continue;
    }
    stick_host_dim = i;
    for (const int tile : tiles) {
      if (tile == stick_elem_dim) continue;
      stick_ambiguous |= stick_count_dev_dim >= 0;
      stick_count_dev_dim = tile;
    }
  }
  // A DL16_TO_FP32 stick dim whose live elements fit one stick has its pair
  // completed by insert_staggered_ea_padding (_pad_num_sticks), which prepends
  // an outermost device dim of size 2 with stride_map 0, tiled from no host
  // dim: the second stick of the pair, which counts the sticks of the stick
  // dim. Only that exact dim is taken; any other layout is still refused.
  const bool pair_geometry =
      shuffle_ea &&
      stl.element_arrangement == ElementArrangement::DL16_TO_FP32 &&
      device_rank > 1 && stl.device_size[0] == 2 && stl.stride_map[0] == 0;
  int pair_dev_dim = -1;
  if (pair_geometry && stick_host_dim >= 0 && stick_count_dev_dim < 0 &&
      !stick_ambiguous) {
    bool tiled = false;
    for (const auto& tiles : tile_map) {
      tiled |= std::find(tiles.begin(), tiles.end(), 0) != tiles.end();
    }
    if (!tiled) {
      // Reading that dim as the second stick is right only for the padding,
      // which records one valid entry in it; the geometry alone could also
      // be a dim of real data.
      const auto pair_valid = stl.valid_elements.find({0});
      TORCH_CHECK(
          pair_valid != stl.valid_elements.end() && pair_valid->second == 1,
          "DL16_TO_FP32 layout whose outermost device dim (size 2, stride_map "
          "0) reads as a stick pair completed by padding must record "
          "valid_elements[{0}] == 1: ",
          stl.toString());
      // TODO(#6705): a slice of such a tensor needs the EA shuffle described
      // for the slice, not the whole tensor. TODO(#6648, #6932): a host view
      // with gaps between rows needs a staging walk at the padded width. Until
      // then such a copy is refused rather than written or read back wrong. (A
      // D2H copy of an expanded view moves the whole allocation and expands it
      // on the host, so it is whole.)
      TORCH_CHECK(whole_dense_copy,
                  "Copies of a view of a DL16_TO_FP32 tensor whose stick dim "
                  "fits one float32 stick, or of such a tensor to or from a "
                  "host view with other strides, are not supported yet "
                  "(#6705, #6648, #6932): the EA shuffle describes the whole "
                  "tensor in dense order. Copy the whole tensor to or from a "
                  "host tensor with the device tensor's strides and take the "
                  "view on the host instead.");
      pair_dev_dim = 0;
      tile_map[stick_host_dim].push_back(pair_dev_dim);  // the outermost tile
      stick_count_dev_dim = pair_dev_dim;
    }
  }
  // A padded pair counts its sticks only on its pair dim. A host view that
  // merges the stick dim with another host dim (y.view(-1)) tiles another
  // device dim into the stick's host dim, which would then read as the stick
  // count and pair rows with each other instead of each row with its pad
  // stick.
  if (pair_geometry && stick_host_dim >= 0 && pair_dev_dim < 0) {
    const auto pair_valid = stl.valid_elements.find({0});
    // TODO(#7094): copy such a view once the EA shuffle can follow the merged
    // dims.
    TORCH_CHECK(
        pair_valid == stl.valid_elements.end() || pair_valid->second != 1,
        "Copies of a view of a DL16_TO_FP32 tensor whose stick dim fits one "
        "float32 stick that merges its stick dim with another host dim are "
        "not supported yet (#7094). Copy the whole tensor and take the view on "
        "the host instead: ",
        stl.toString());
  }

  // The host strides based on stride_map, used for remainder calculation.
  std::vector<int64_t> host_strides(device_rank, 1);
  // The device strides are always contiguous strides for device sizes.
  std::vector<int64_t> device_strides(device_rank, 1);
  // The sizes for the first DataConversionStrideInfo match the device sizes
  // except for dimensions with a remainder.
  std::vector<int64_t> dcsi_sizes(device_rank, 1);

  int64_t prev_size = 1;
  for (int i = device_rank - 1; i > -1; i--) {
    device_strides[i] = prev_size;
    prev_size *= stl.device_size[i];
    if (stl.stride_map[i] == 0) {
      // Broadcast: extent matches an expanded host dim, so keep it with stride
      // 0.
      if (i + 1 < device_rank && stl.device_size[i] > 1) {
        for (int h = 0; h < host_rank; h++) {
          if (strides[h] == 0 && sizes[h] == stl.device_size[i]) {
            dcsi_sizes[i] = stl.device_size[i];
            host_strides[i] = 0;
            break;
          }
        }
      }
      continue;
    }
    host_strides[i] = stl.stride_map[i];
  }
  if (pair_dev_dim >= 0) {
    // The second stick of the pair continues the stick dim one stick on.
    host_strides[pair_dev_dim] =
        stl.elems_per_stick() * strides[stick_host_dim];
  }

  // EA shuffle: describe the permutation between STANDARD and the staggered
  // arrangement, and widen the walked host sizes to the padded (whole-pair)
  // extent when the host's valid width straddles a pair boundary. This runs
  // before the per-host-dim loop below, which sizes the stick-count device dim
  // from the host size: it has to see the padded size or it silently picks the
  // smaller one. The DCSIs the loop builds stay as built for STANDARD
  // arrangement.
  dimwise_ea.clear();
  std::vector<int64_t> walk_sizes(sizes.begin(), sizes.end());
  std::vector<int64_t> walk_strides(strides.begin(), strides.end());
  ea_boundary = EaPairBoundary{};
  if (shuffle_ea) {
    // Guard EA shuffle against unsupported dtypes.
    TORCH_CHECK(stl.device_dtype == deeptools::DataFormats::IEEE_FP32 ||
                    stl.device_dtype == deeptools::DataFormats::IEEE_FP16 ||
                    stl.device_dtype == deeptools::DataFormats::IEEE_INT64 ||
                    stl.device_dtype == deeptools::DataFormats::IEEE_INT32 ||
                    stl.device_dtype == deeptools::DataFormats::SEN169_FP16 ||
                    stl.device_dtype == deeptools::DataFormats::SEN143_FP8 ||
                    stl.device_dtype == deeptools::DataFormats::SEN152_FP8,
                "EA shuffle unsupported dtype, got: ", stl.device_dtype,
                " (element arrangement: ",
                elementArrangementToString(stl.element_arrangement), ")");

    TORCH_CHECK(stick_host_dim >= 0 && !stick_ambiguous,
                "Unable to determine the stick dimension for ",
                elementArrangementToString(stl.element_arrangement));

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

    for (int i = 0; i < host_rank; i++) {
      dimwise_ea.push_back(
          identity_dim_ea(tile_map[i], stl.device_size, device_strides));
    }

    const bool has_stick_count = stick_count_dev_dim >= 0;
    // Stride unused when a single stick is allocated (has_stick_count is
    // false).
    const int64_t allocated_sticks =
        has_stick_count ? stl.device_size[stick_count_dev_dim] : 1;
    // The host elements inside the stick dim (the stick on an outer host dim,
    // after a reshape) are its host stride, but only for a dense host tensor.
    const int64_t inner_count = std::max<int64_t>(strides[stick_host_dim], 1);
    const int64_t outer_count =
        std::accumulate(sizes.begin(), sizes.end(), int64_t{1},
                        std::multiplies<>()) /
        std::max<int64_t>(sizes[stick_host_dim] * inner_count, 1);

    ea_shuffle(stl, device_strides[stick_elem_dim],
               has_stick_count ? device_strides[stick_count_dev_dim] : 0,
               allocated_sticks, sizes[stick_host_dim], outer_count,
               inner_count, dimwise_ea[stick_host_dim], host2device,
               ea_boundary);
    // TODO(#6648, #6932): a stick dim of host stride > 1 in a host view that
    // is not dense needs the boundary walked at the host's own strides.
    TORCH_CHECK(
        !ea_boundary.needed || inner_count == 1 || whole_dense_copy,
        "Copies of a ", elementArrangementToString(stl.element_arrangement),
        " tensor whose stick dim has host stride ", strides[stick_host_dim],
        " and an odd number of sticks are supported only between "
        "the whole tensor and a host tensor with its strides");

    if (ea_boundary.needed) {
      ea_boundary.stick_host_dim = stick_host_dim;
      walk_sizes[stick_host_dim] = ea_boundary.padded_width;

      // The padded staging buffer (pre-expand output for H2D, intermediate for
      // D2H) has the padded row length, so every stride that steps over a whole
      // stick dim must use the padded length too. Otherwise row r lands at
      // r*valid but is read back at r*padded.
      const int64_t valid = ea_boundary.valid_width;
      const int64_t padded = ea_boundary.padded_width;
      const int64_t threshold = valid * strides[stick_host_dim];
      auto rescale = [&](int64_t s) -> int64_t {
        if (s < threshold) return s;
        TORCH_CHECK(s % valid == 0, "Cannot rescale host stride ", s,
                    " to the padded stick width ", padded);
        return s / valid * padded;
      };
      for (int i = 0; i < host_rank; i++) {
        if (i != stick_host_dim) walk_strides[i] = rescale(strides[i]);
      }
      for (int k = 0; k < device_rank; k++) {
        if (stl.stride_map[k] > 0) host_strides[k] = rescale(host_strides[k]);
      }
    }
  }

  // The sizes for the subsequent DataConversionStrideInfo (remainders) match
  // the first DataConversionStrideInfo sizes except for dimensions with a
  // remainder.
  std::vector<std::vector<int64_t>> remainders;

  // The offsets for the host and device are at the start of each remainder.
  std::vector<int64_t> host_offsets;
  std::vector<int64_t> device_offsets;

  // Iterate over host dimensions from back-to-front.
  for (int i = host_rank - 1; i > -1; i--) {
    // Dimensions that do not appear in the tile map are ignored.
    if (tile_map[i].size() == 0) continue;

    const int64_t host_stride = walk_strides[i];
    int64_t host_size = walk_sizes[i];

    // Fold leading host dimensions that do not appear in the tile map.
    for (int j = i - 1; j > -1 && tile_map[j].size() == 0; j--) {
      // Expanded dimensions are ignored.
      if (strides[j] == 0) continue;

      host_size *= walk_sizes[j];
    }

    int64_t elements_before = 1;

    // Iterate over the device dimension that come from the host dimension from
    // back-to-front.
    //
    // These are stored in the tile map from back-to-front, so we are in effect
    // iterating them from front-to-back.
    for (int j = tile_map[i].size() - 1; j > -1; j--) {
      const int tile_index = tile_map[i][j];
      const int64_t tile_size = stl.device_size[tile_index];

      // Every divisor below is checked before it is used. Integer division by
      // zero raises SIGFPE, which is not catchable from Python: it terminates
      // the interpreter outright, so a malformed layout would abort the process
      // instead of surfacing a RuntimeError the caller can handle. A guard that
      // itself kills the process is worse than no guard.
      TORCH_CHECK(host_stride != 0,
                  "Invalid stride map: zero DMA stride for host dimension ", i,
                  " while mapping device dimension ", tile_index);

      const int64_t tile_stride = host_strides[tile_index] / host_stride;

      // Size 1 dimensions are ignored.
      if (tile_size == 1) continue;

      // A size-0 device dimension is malformed and is NOT covered by the
      // size-1 skip above. Letting it through sets dcsi_sizes[tile_index] to 0
      // below, which zeroes `elements_before`, and the next iteration of this
      // loop then evaluates `host_size % 0`. See issue #3604, where a
      // compiler-generated layout of device_size {0, 4, 32} reached here.
      TORCH_CHECK(tile_size > 0, "Invalid device size ", tile_size,
                  " for device dimension ", tile_index,
                  ": a zero-sized device dimension cannot describe host "
                  "dimension ",
                  i, " of size ", host_size);

      TORCH_CHECK(
          elements_before > 0,
          "Invalid device sizes and stride map for host sizes and strides");

      TORCH_CHECK(
          host_size % elements_before == 0,
          "Invalid device sizes and stride map for host sizes and strides");

      const int64_t current_elements = host_size / elements_before;

      TORCH_CHECK(tile_stride != 0, "Invalid stride map: device dimension ",
                  tile_index, " has stride ", host_strides[tile_index],
                  " which is smaller than the host DMA stride ", host_stride,
                  " for host dimension ", i);

      const int64_t remaining_elements = current_elements / tile_stride;

      TORCH_CHECK(
          remaining_elements > 0,
          "Invalid device sizes and stride map for host sizes and strides");

      if (current_elements % tile_stride == 0) {
        // When the current elements is evenly divisible by the tile stride then
        // this tile has no remainder.

        dcsi_sizes[tile_index] = std::min(remaining_elements, tile_size);

        elements_before *= dcsi_sizes[tile_index];
      } else {
        // When the current elements is not evenly divisible by the tile stride
        // then this tile and the next tile have a remainder.
        //
        // In these cases we get both tiles and compute the dcsi sizes and
        // remainders for this tile and the next tile using the information from
        // both tiles. We then update the remainders and offsets so they can be
        // used to populate subsequent DataConversionStrideInfo.

        TORCH_CHECK(j != 0, "Invalid tiling for dimension");
        j--;

        const int next_index = tile_map[i][j];
        const int64_t next_size = stl.device_size[next_index];
        const int64_t next_stride = host_strides[next_index] / host_stride;

        // Same reasoning as the divisor guards above: `next_stride` divides
        // below and `next_size` is a modulus, so both must be non-zero or the
        // process takes SIGFPE instead of raising.
        TORCH_CHECK(next_stride != 0, "Invalid stride map: device dimension ",
                    next_index, " has stride ", host_strides[next_index],
                    " which is smaller than the host DMA stride ", host_stride,
                    " for host dimension ", i);
        TORCH_CHECK(next_size > 0, "Invalid device size ", next_size,
                    " for device dimension ", next_index,
                    ": a zero-sized device dimension cannot describe host "
                    "dimension ",
                    i, " of size ", host_size);

        const int64_t tiled_elements = current_elements / next_stride;

        dcsi_sizes[tile_index] = remaining_elements;
        dcsi_sizes[next_index] = next_size;

        elements_before *= tiled_elements;

        std::vector<int64_t> remainder(device_rank, 0);
        remainder[tile_index] = 1;
        remainder[next_index] = tiled_elements % next_size;

        remainders.push_back(remainder);
        host_offsets.push_back(remaining_elements * host_strides[tile_index]);
        device_offsets.push_back(remaining_elements *
                                 device_strides[tile_index]);
      }
    }
  }

  // Create the first DataConversionStrideInfo.
  DataConversionStrideInfo stride_info;
  stride_info.size_ = dcsi_sizes;
  stride_info.stride_src_ = host2device ? host_strides : device_strides;
  stride_info.stride_dst_ = host2device ? device_strides : host_strides;
  stride_info.offset_src_ = host2device ? cpu_offset : device_offset;
  stride_info.offset_dst_ = host2device ? device_offset : cpu_offset;

  std::reverse(stride_info.size_.begin(), stride_info.size_.end());
  std::reverse(stride_info.stride_src_.begin(), stride_info.stride_src_.end());
  std::reverse(stride_info.stride_dst_.begin(), stride_info.stride_dst_.end());

  std::vector<DataConversionStrideInfo> stride_infos = {stride_info};

  // Iterate through the remainders and create subsequent
  // DataConversionStrideInfo for each.
  for (size_t i = 0; i < remainders.size(); i++) {
    std::reverse(remainders[i].begin(), remainders[i].end());
    const int64_t offset_src =
        host2device ? host_offsets[i] : device_offsets[i];
    const int64_t offset_dst =
        host2device ? device_offsets[i] : host_offsets[i];

    const size_t num_infos = stride_infos.size();
    for (size_t j = 0; j < num_infos; j++) {
      DataConversionStrideInfo info = stride_infos[j];
      for (int k = 0; k < device_rank; k++) {
        info.size_[k] =
            remainders[i][k] == 0 ? info.size_[k] : remainders[i][k];
      }
      info.offset_src_ += offset_src;
      info.offset_dst_ += offset_dst;
      stride_infos.push_back(info);
    }
  }

  return stride_infos;
}

namespace {
constexpr const char* kCopyAdvice =
    "Copy the original tensor, and take the dtype view on the CPU instead.";
constexpr const char* kSetAdvice =
    "set_ a Spyre tensor of the geometry you need instead.";

constexpr const char* kResizeAdvice = "Resize the original tensor instead.";
}  // namespace

/*
 * Converts a stride map from device-view units to host units.
 *
 * A device dim j tiled from host dim i has
 *   stride_map[j] = step * dev_strides[i],
 * where step is how many elements of dim i one index of j covers. The same
 * step on the host is step * cpu_strides[i]. Converting each entry this way
 * handles a sliced host dim of any width and a dense one alike. Scaling by the
 * ratio of whole host and device rows instead truncated a non-whole ratio, such
 * as 10240 / 8192 for base[:, 0:8192] of a [N, 10240] tensor (issue 6326).
 *
 * An expanded host dim (stride 0) converts to 0. Only an H2D source can be
 * expanded: a D2H destination cannot, since PyTorch refuses to write into an
 * expanded view. Copies of stride-0 sources are still wrong in some cases
 * (issue 6543).
 *
 * @param stl: SpyreTensorLayout of the dev tensor
 * @param dev_sizes: dimension sizes of the dev tensor
 * @param dev_strides: dimension strides of the dev tensor
 * @param cpu_strides: dimension strides of the CPU tensor
 * @return the stride map with every entry in host units
 */
auto to_host_stride_map(const SpyreTensorLayout& stl,
                        const std::vector<int64_t>& dev_sizes,
                        const std::vector<int64_t>& dev_strides,
                        const std::vector<int64_t>& cpu_strides)
    -> std::vector<int64_t> {
  const int host_rank = dev_strides.size();
  const std::vector<std::vector<int>> tile_map =
      get_tile_map(dev_sizes, dev_strides, stl);

  std::vector<int64_t> host_stride_map = stl.stride_map;
  for (int i = 0; i < host_rank; i++) {
    const int64_t dev_stride = dev_strides[i];
    for (const int& j : tile_map[i]) {
      const int64_t device_stride = stl.stride_map[j];
      if (device_stride <= 0) continue;
      TORCH_CHECK(dev_stride > 0 && device_stride % dev_stride == 0,
                  "Invalid stride map entry ", device_stride,
                  " for device dimension ", j, ": not a multiple of host ",
                  "dimension ", i, "'s device stride ", dev_stride);
      host_stride_map[j] = device_stride / dev_stride * cpu_strides[i];
    }
  }
  return host_stride_map;
}

namespace {
// The dims of a view of a sliced device tensor, each inside one dim of the
// allocation (split_into_rows). cpu_strides holds the host strides.
struct RowPieces {
  std::vector<int64_t> sizes;
  std::vector<int64_t> dev_strides;
  std::vector<int64_t> cpu_strides;
};

// One host dim can cover several rows of the allocation. A slice of a
// flattened tensor, such as p.view(-1)[:128] of a [64, 64] tensor, is a
// single host dim of 128 elements over the allocation's [64, 64]: two
// rows. generate_dci matches each host dim to one dim of the allocation,
// so first split such a dim into pieces that line up with them (128 ->
// 2 x 64). Without the split, the fit cut it to one row and the rest of
// the copy was silently dropped (#6900).
//
// Returns the reason a dim cannot be split, without advice, and leaves `out`
// unspecified then.
std::optional<std::string> split_into_rows(
    c10::IntArrayRef sizes, c10::IntArrayRef dev_strides,
    c10::IntArrayRef cpu_strides, int64_t view_offset,
    c10::IntArrayRef dma_sizes, c10::IntArrayRef dma_strides, RowPieces& out) {
  const int dma_rank = dma_strides.size();
  out = RowPieces{};
  for (size_t j = 0; j < sizes.size(); j++) {
    int64_t size = sizes[j];
    int64_t dev_stride = dev_strides[j];
    int64_t cpu_stride = cpu_strides[j];
    // Inner pieces, innermost last.
    std::vector<std::array<int64_t, 3>> inner;
    while (size > 1 && dev_stride > 0) {
      int i = -1;
      for (int k = 0; k < dma_rank; k++) {
        if (dma_strides[k] <= dev_stride &&
            dev_stride < dma_sizes[k] * dma_strides[k]) {
          i = k;
          break;
        }
      }
      if (i < 0) break;
      const int64_t boundary = dma_sizes[i] * dma_strides[i];
      const int64_t fit = boundary / dev_stride;
      if (size <= fit) break;
      // A stride of more than half the row it falls in has fit == 1: a
      // split would leave the dim as it is, and the loop would never end
      // (#6981). Such a dim cannot be split into rows.
      if (fit < 2) {
        return c10::str(
            "copies of this view of a Spyre tensor are not supported yet: a "
            "dimension of ",
            sizes[j], " elements with stride ", dev_strides[j],
            " cannot be split into rows of the allocation (", dma_sizes.vec(),
            "). ");
      }
      if (size % fit != 0 || view_offset % boundary >= dev_stride) {
        return c10::str(
            "copies of this view of a Spyre tensor are not supported yet: a "
            "dimension of ",
            sizes[j], " elements spans several rows of the allocation (",
            dma_sizes.vec(),
            ") but does not start at a row boundary or cover whole rows (view "
            "offset ",
            view_offset, "). ");
      }
      inner.push_back({fit, dev_stride, cpu_stride});
      size /= fit;
      dev_stride *= fit;
      cpu_stride *= fit;
    }
    out.sizes.push_back(size);
    out.dev_strides.push_back(dev_stride);
    out.cpu_strides.push_back(cpu_stride);
    for (auto it = inner.rbegin(); it != inner.rend(); ++it) {
      out.sizes.push_back((*it)[0]);
      out.dev_strides.push_back((*it)[1]);
      out.cpu_strides.push_back((*it)[2]);
    }
  }
  return std::nullopt;
}

// For a sliced device tensor, generate_dci copies one run per dim of the
// allocation (DMA dim): consecutive positions in units of that dim's own
// stride, from the view's start in that dim, with the host strides chained
// the same way. That is the view only if the view's pieces (split_into_rows)
// inside each DMA dim form a dense chain from the dim's stride, the run ends
// inside the dim, and, when cpu_strides is given, the host strides of those
// pieces follow the same chain. Returns why the view is not such a run,
// without advice, or nullopt if it is.
std::optional<std::string> direct_copy_mismatch(c10::IntArrayRef sizes,
                                                c10::IntArrayRef dev_strides,
                                                c10::IntArrayRef cpu_strides,
                                                int64_t view_offset,
                                                c10::IntArrayRef dma_sizes,
                                                c10::IntArrayRef dma_strides) {
  const char* prefix =
      "copies of this view of a Spyre tensor are not supported yet: ";
  const int dma_rank = dma_strides.size();
  // The DMA dims a run can lie in, largest stride first. The view's start in
  // each comes from splitting the offset over them in that order, since the
  // strides may have gaps (a padded allocation).
  std::vector<int> dims;
  for (int i = 0; i < dma_rank; i++) {
    if (dma_sizes[i] > 1 && dma_strides[i] > 0) dims.push_back(i);
  }
  std::sort(dims.begin(), dims.end(),
            [&](int a, int b) { return dma_strides[a] > dma_strides[b]; });
  std::vector<bool> matched(sizes.size(), false);
  int64_t rem = view_offset;
  for (const int i : dims) {
    const int64_t lo = dma_strides[i];
    const int64_t hi = dma_sizes[i] * lo;
    const int64_t start = rem / lo;
    rem %= lo;
    std::vector<size_t> run;
    for (size_t k = 0; k < sizes.size(); k++) {
      if (sizes[k] > 1 && lo <= dev_strides[k] && dev_strides[k] < hi) {
        run.push_back(k);
        matched[k] = true;
      }
    }
    std::sort(run.begin(), run.end(), [&](size_t a, size_t b) {
      return dev_strides[a] < dev_strides[b];
    });
    int64_t expect = lo;
    for (const size_t k : run) {
      if (dev_strides[k] != expect) {
        return c10::str(prefix, "a dimension of ", sizes[k],
                        " elements with stride ", dev_strides[k],
                        " skips elements of the allocation (", dma_sizes.vec(),
                        "), which a direct copy cannot leave out. ");
      }
      if (!cpu_strides.empty() &&
          cpu_strides[k] != cpu_strides[run.front()] * (expect / lo)) {
        return c10::str(
            prefix, "the host tensor's strides (", cpu_strides.vec(),
            ") do not follow the view's device strides (", dev_strides.vec(),
            ") within a dim of the allocation (", dma_sizes.vec(), "). ");
      }
      expect *= sizes[k];
    }
    if (start + expect / lo > dma_sizes[i]) {
      return c10::str(prefix, "the view crosses the end of a row of the ",
                      "allocation (", dma_sizes.vec(), ") (view offset ",
                      view_offset, "). ");
    }
  }
  for (size_t k = 0; k < sizes.size(); k++) {
    if (sizes[k] > 1 && !matched[k]) {
      return c10::str(prefix, "a dimension of ", sizes[k],
                      " elements with stride ", dev_strides[k],
                      " lies outside the allocation (", dma_sizes.vec(), "). ");
    }
  }
  return std::nullopt;
}
}  // namespace

/*
 * Generate description of data conversion for a tensor.
 *
 * @param cpu_tensor: CPU-side tensor (source for H2D, destination for D2H)
 * @param dev_tensor: device-side tensor (destination for H2D, source for D2H)
 * @return data conversion information
 */
auto generate_dci(const at::Tensor* cpu_tensor, const at::Tensor* dev_tensor,
                  SpyreTensorLayout stl, bool host2device)
    -> DataConversionInfo {
  // Support dtype conversion: populate DCI with both source and destination
  // dtype formats
  auto cpu_str_type = torchScalarToString[cpu_tensor->scalar_type()];
  auto dev_str_type = torchScalarToString[dev_tensor->scalar_type()];
  const auto [cpu_format_host, cpu_format_dev] =
      stringToDTDataFormatPair(cpu_str_type);
  TORCH_CHECK(cpu_format_host != deeptools::DataFormats::INVALID &&
                  cpu_format_dev != deeptools::DataFormats::INVALID,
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
      !(host2device && dev_tensor->scalar_type() == c10::ScalarType::Bool &&
        stl.device_dtype == deeptools::DataFormats::IEEE_FP32),
      "Unexpected H2D transfer to a bool tensor with IEEE_FP32 device format; "
      "fp32-format bool tensors are on-device intermediates and should never "
      "be H2D transfer destinations");
  DataConversionInfo dci{};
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
  const size_t torch_bytes = c10::elementSize(cpu_tensor->scalar_type());
  TORCH_CHECK(host_bytes == 0 || host_bytes == torch_bytes,
              "Spyre backend does not support dtype ",
              cpu_tensor->scalar_type(),
              " for host transfers: its host data format declares ", host_bytes,
              " byte(s) per element but PyTorch stores ", torch_bytes,
              ". See https://github.com/torch-spyre/torch-spyre/issues/1588");
  TORCH_CHECK(
      isDCIConversionSupported(dci.dataformat_src_, dci.dataformat_dst_),
      "Unsupported DCI data format conversion: src=",
      static_cast<int>(dci.dataformat_src_),
      " dst=", static_cast<int>(dci.dataformat_dst_),
      " (cpu_type=", cpu_str_type, ", dev_type=", dev_str_type, ")");

  auto spyre_tensor_impl =
      spyre_impl_or_reject(*dev_tensor, "a copy", kCopyAdvice);

  std::vector<int64_t> cpu_sizes = cpu_tensor->sizes().vec();
  std::vector<int64_t> cpu_strides = cpu_tensor->strides().vec();
  std::vector<int64_t> dev_sizes = dev_tensor->sizes().vec();
  std::vector<int64_t> dev_strides = dev_tensor->strides().vec();
  const std::vector<int64_t> dma_sizes = spyre_tensor_impl->dma_sizes;
  const std::vector<int64_t> dma_strides = spyre_tensor_impl->dma_strides;
  std::vector<int64_t> device_sizes = stl.device_size;

  // While the source strides may differ from the destination strides when the
  // source is non-dense or overlapping, the source sizes should always match
  // the destination sizes.
  //
  // This is assumed to be true for the following logic, so this check should
  // not be removed unless the following logic is updated accordingly.
  TORCH_CHECK(cpu_sizes == dev_sizes,
              "Invalid device sizes for host sizes. Expected: ", cpu_sizes,
              ", got: ", dev_sizes);

  const int64_t cpu_offset = cpu_tensor->storage_offset();
  int64_t dev_offset = dev_tensor->storage_offset();
  int64_t device_offset = 0;

  const int device_rank = stl.stride_map.size();

  // Compute the device_offset, which is the offset into stl.device_size, based
  // on the dev_offset, which is the offset into dma_sizes.
  std::vector<int64_t> device_strides(device_rank, 1);
  int64_t device_elements = 1;
  for (int i = device_rank - 1; i >= 0; i--) {
    device_strides[i] = device_elements;
    device_elements *= stl.device_size[i];
  }

  std::map<int64_t, int, std::greater<int64_t>> stride_map_to_j;
  for (int i = 0; i < device_rank; i++) {
    if (stl.stride_map[i] <= 0) continue;
    if (stl.device_size[i] <= 1) continue;
    if (stride_map_to_j.contains(stl.stride_map[i])) {
      TORCH_CHECK(i == (device_rank - 1),
                  "Invalid device sizes and stride map. Expected only 1 non-1 ",
                  "device_size value for stride_map value ", stl.stride_map[i],
                  "got: ", stl.device_size[i], " and ",
                  stl.device_size[stride_map_to_j[stl.stride_map[i]]]);
      continue;
    }
    stride_map_to_j.insert({stl.stride_map[i], i});
  }

  for (const auto& [stride, index] : stride_map_to_j) {
    if (stride > dev_offset) continue;
    const int64_t slice = dev_offset / stride;
    device_offset += slice * device_strides[index];
    dev_offset -= slice * stride;
    if (dev_offset <= 0) break;
  }

  TORCH_CHECK(dev_offset == 0, "Invalid device tensor storage offset");
  TORCH_CHECK(device_offset < device_elements, "Invalid device storage offset");

  // If the dma_sizes contains more elements than dev_tensor contains then the
  // dev_tensor is a slice.
  const bool dev_sliced =
      c10::multiply_integers(dma_sizes) > dev_tensor->numel();
  if (dev_sliced) {
    // In these cases we first update the dma_sizes and dma_strides to reflect
    // the cpu_tensor sizes and strides.
    //
    // We then update the stride_map of the SpyreTensorLayout to reflect the
    // updated dma_sizes and dma_strides.
    //
    // Note that these updates are only applied to the local copy of the
    // dma_sizes, dma_strides, and SpyreTensorLayout. The SpyreTensorImpl for
    // the dev_tensor is not modified.
    const int dma_rank = dma_strides.size();

    // Split each host dim into pieces that line up with the rows of the
    // allocation (see split_into_rows).
    const int64_t view_offset = dev_tensor->storage_offset();
    const char* advice =
        host2device
            ? "Update the whole tensor on the CPU and copy it back instead."
            : "Copy the whole tensor, and take the view on the CPU instead.";
    // The pieces' host strides, for the check after the collapse below.
    std::vector<int64_t> piece_cpu_strides;
    {
      RowPieces pieces;
      const auto error =
          split_into_rows(dev_sizes, dev_strides, cpu_strides, view_offset,
                          dma_sizes, dma_strides, pieces);
      TORCH_CHECK(!error, *error, advice);
      cpu_sizes = pieces.sizes;
      cpu_strides = pieces.cpu_strides;
      piece_cpu_strides = std::move(pieces.cpu_strides);
      dev_sizes = std::move(pieces.sizes);
      dev_strides = std::move(pieces.dev_strides);
    }
    const int host_rank = dev_sizes.size();

    // Inflate or deflate cpu_sizes, cpu_strides, dev_sizes, and dev_strides
    // to the same rank as dma_sizes and dma_strides.
    std::vector<int64_t> adjusted_cpu_sizes;
    std::vector<int64_t> adjusted_cpu_strides;
    std::vector<int64_t> adjusted_dev_sizes;
    std::vector<int64_t> adjusted_dev_strides;
    for (int i = 0; i < dma_rank; i++) {
      const int64_t dma_size = dma_sizes[i];
      const int64_t dma_stride = dma_strides[i];
      const int64_t next_stride = dma_size * dma_stride;
      int64_t cpu_product = 1;
      int64_t dev_product = 1;
      // The host stride comes from the host dims alone: a host source with
      // gaps between rows has a larger stride than the device, and seeding
      // the minimum with dma_stride would cap it at the device stride. A
      // size-1 dim's stride is arbitrary, so it is skipped.
      std::optional<int64_t> cpu_min_stride;
      int64_t dev_min_stride = dma_stride;
      for (int j = 0; j < host_rank; j++) {
        if (dev_strides[j] >= dma_stride && dev_strides[j] < next_stride) {
          cpu_product *= cpu_sizes[j];
          if (cpu_sizes[j] != 1) {
            cpu_min_stride = std::min(cpu_min_stride.value_or(cpu_strides[j]),
                                      cpu_strides[j]);
          }
          dev_product *= dev_sizes[j];
          dev_min_stride = std::min(dev_min_stride, dev_strides[j]);
        }
      }
      cpu_product = std::min(cpu_product, dma_size);
      adjusted_cpu_sizes.push_back(cpu_product);
      // The dma_stride fallback mixes device and host units, but it is only
      // taken when every matched host dim has size 1. Such a dim is never
      // stepped, so its stride is not used.
      adjusted_cpu_strides.push_back(cpu_min_stride.value_or(dma_stride));
      dev_product = std::min(dev_product, dma_size);
      adjusted_dev_sizes.push_back(dev_product);
      adjusted_dev_strides.push_back(dev_min_stride);
    }
    cpu_sizes = std::move(adjusted_cpu_sizes);
    cpu_strides = std::move(adjusted_cpu_strides);

    // Slices of an EA-shuffled tensor. dimwise_ea describes the whole device
    // tensor, not the slice: for a slice, flex packs the sticks the copy
    // touches into a compact staging buffer and rebases the DCSIs onto it, but
    // not dimwise_ea, which ConvertData then applies to the packed buffer as if
    // it were the whole tensor; see
    // docs/source/compiler/element_arrangement.md.
    //
    // spyre_copy_from copies every D2H slice of such a tensor whole and slices
    // it on the CPU (case (d)), and copy_sharded copies whole shards, so only
    // H2D copies into a slice reach here; the check below rejects all of them.
    // The two D2H checks (stick pairs below, entries past their extent after
    // the shuffle is built) are not reached by any current caller; they stay
    // as a safety net for a new one. TODO(#6705): drop them, and lift the H2D
    // check, once flex rebases dimwise_ea onto the compact buffer.
    if (is_ea_staggered(stl.element_arrangement)) {
      // An H2D copy into a slice either fails in the data conversion
      // (leaving the stream in an error state) or overwrites the rest of the
      // sticks it touches, for every staggered arrangement (#6705). It needs
      // a read-modify-write of those sticks (#3976).
      TORCH_CHECK(!host2device,
                  "Copying into a slice of a device tensor with element "
                  "arrangement ",
                  elementArrangementToString(stl.element_arrangement),
                  " is not supported; copy the whole tensor instead");

      // DL16_TO_FP32 staggers across a pair of sticks, so a D2H copy of a
      // slice of the stick dim must touch whole pairs, or the packed buffer
      // pairs the wrong sticks and the copy returns wrong values. Not reached
      // by any current caller (see above).
      bool only_stick_dim_sliced = true;
      int stick_dma_dim = -1;
      for (int i = 0; i < dma_rank; i++) {
        if (dma_strides[i] == 1 && dma_sizes[i] > 1) stick_dma_dim = i;
        if (dma_strides[i] != 1 && adjusted_dev_sizes[i] != dma_sizes[i]) {
          only_stick_dim_sliced = false;
        }
      }
      if (!host2device &&
          stl.element_arrangement == ElementArrangement::DL16_TO_FP32 &&
          only_stick_dim_sliced && stick_dma_dim >= 0) {
        // Only the stick dim is sliced, so the storage offset is where the
        // slice starts along it.
        const int64_t eps = stl.elems_per_stick();
        const int64_t start = dev_tensor->storage_offset();
        const int64_t end = start + adjusted_dev_sizes[stick_dma_dim];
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

    // The collapse above keeps each DMA dim's own stride, so the DMA covers
    // one run per DMA dim from the view's start, with host strides chained
    // the same way. A view that is not such a run (a step, or a slice of a
    // reshaped dim), or a host tensor whose strides do not follow it, would
    // move a block from the view's start instead of the view's elements,
    // without an error (#7355). spyre_copy_from stages such D2H copies, so
    // this rejects H2D copies. A QFP8WT copy builds its strides from the view
    // below.
    if (stl.element_arrangement != ElementArrangement::QFP8WT) {
      const auto mismatch =
          direct_copy_mismatch(dev_sizes, dev_strides, piece_cpu_strides,
                               view_offset, dma_sizes, dma_strides);
      TORCH_CHECK(!mismatch, *mismatch, advice);
    }

    // Reorder cpu_sizes, cpu_strides, dev_sizes, and dev_strides to the same
    // ordering as dma_sizes and dma_strides.
    std::vector<int64_t> dma_order(dma_rank);
    std::iota(dma_order.begin(), dma_order.end(), 0);
    std::sort(dma_order.begin(), dma_order.end(),
              [&dma_strides, &dma_sizes](int64_t i1, int64_t i2) {
                if (dma_strides[i1] == dma_strides[i2]) {
                  if (dma_strides[i1] != 1 && dma_strides[i2] != 1) {
                    return i1 > i2;
                  }
                  return dma_sizes[i1] != 1;
                }
                return dma_strides[i1] > dma_strides[i2];
              });

    std::vector<int64_t> dev_order(dma_rank);
    std::iota(dev_order.begin(), dev_order.end(), 0);
    std::sort(
        dev_order.begin(), dev_order.end(),
        [&adjusted_dev_strides, &adjusted_dev_sizes](int64_t i1, int64_t i2) {
          if (adjusted_dev_strides[i1] == adjusted_dev_strides[i2]) {
            if (adjusted_dev_strides[i1] != 1 &&
                adjusted_dev_strides[i2] != 1) {
              return i1 > i2;
            }
            return adjusted_dev_sizes[i1] != 1;
          }
          return adjusted_dev_strides[i1] > adjusted_dev_strides[i2];
        });

    std::vector<int64_t> ordered_sizes(dma_rank);
    std::vector<int64_t> ordered_strides(dma_rank);
    std::vector<int64_t> ordered_dev_sizes(dma_rank);
    std::vector<int64_t> ordered_dev_strides(dma_rank);
    for (int i = 0; i < dma_rank; i++) {
      for (int j = 0; j < dma_rank; j++) {
        if (dev_order[i] == dma_order[j]) {
          ordered_sizes[i] = cpu_sizes[j];
          ordered_strides[i] = cpu_strides[j];
          ordered_dev_sizes[i] = adjusted_dev_sizes[j];
          ordered_dev_strides[i] = adjusted_dev_strides[j];
          break;
        }
      }
    }
    cpu_sizes = std::move(ordered_sizes);
    cpu_strides = std::move(ordered_strides);
    dev_sizes = std::move(ordered_dev_sizes);
    dev_strides = std::move(ordered_dev_strides);

    // Create a dst_stride_map that reflects cpu_sizes and cpu_strides.
    // This is done in 3 passes.

    // Pass 1: Fill dst_stride_map with the host stride of the matching DMA
    // dim. These are host strides, so the H2D conversion below is not
    // applied again to a sliced device tensor.
    std::map<int64_t, int> dma_stride_to_j;
    for (int i = 0; i < dma_rank; i++) {
      if (dma_sizes[i] == 1) continue;
      dma_stride_to_j.insert({dma_strides[i], i});
    }

    std::vector<int64_t> dst_stride_map(device_rank, -2);
    for (int i = 0; i < device_rank; i++) {
      const int64_t device_size = stl.device_size[i];
      if (device_size == 1) {
        dst_stride_map[i] = 0;
        continue;
      }
      const int64_t device_stride = stl.stride_map[i];
      if (device_stride < 1) {
        dst_stride_map[i] = device_stride;
        continue;
      }
      if (dma_stride_to_j.find(device_stride) != dma_stride_to_j.end()) {
        const int j = dma_stride_to_j[device_stride];
        dst_stride_map[i] = cpu_strides[j];
      }
    }

    // Pass 2: Compute missing values (tiles) using dst_stride_map values.
    const std::vector<std::vector<int>> tile_map =
        get_tile_map(dma_sizes, dma_strides, stl);

    for (int i = 0; i < dma_rank; i++) {
      for (const int& j : tile_map[i]) {
        if (dst_stride_map[j] == -2) {
          int64_t prev_stride = 1;
          int prev_index = -1;
          for (int k = 0; k < device_rank; k++) {
            if (stl.device_size[k] == 1) continue;
            if (stl.stride_map[k] < 1) continue;
            if (stl.stride_map[k] >= stl.stride_map[j]) continue;
            if (stl.stride_map[k] >= prev_stride) {
              prev_stride = stl.stride_map[k];
              prev_index = k;
            }
          }
          if (prev_index != -1) {
            const int64_t tile_size = stl.stride_map[j] / prev_stride;
            prev_stride = dst_stride_map[prev_index];
            dst_stride_map[j] = tile_size * prev_stride;
          } else {
            dst_stride_map[j] = stl.stride_map[j];
          }
        }
      }
    }

    TORCH_CHECK(
        std::all_of(dst_stride_map.begin(), dst_stride_map.end(),
                    [](int64_t val) { return val != -2; }),
        "Invalid device sizes and stride map for host sizes and strides");

    // Pass 3: Update dst_stride_map values to reflect sliced sizes.
    for (int i = 0; i < dma_rank; i++) {
      for (const int& j : tile_map[i]) {
        if (cpu_sizes[i] == 1) {
          dst_stride_map[j] = 0;
        } else if (dst_stride_map[j] > cpu_sizes[i] * cpu_strides[i]) {
          dst_stride_map[j] = cpu_sizes[i] * cpu_strides[i];
        }
      }
    }

    stl.stride_map = dst_stride_map;
  }

  // A sliced device tensor already has host strides in its stride_map (see
  // pass 1 above), so only a whole device tensor is handled here.
  if (!dev_sliced) {
    if (cpu_strides != dev_strides) {
      // The host tensor is a view with strides of its own: sliced, gapped,
      // transposed or (H2D only) expanded. Convert the stride_map to host
      // units and keep the host tensor's own sizes and strides, so the DMA
      // addresses each host element at its own offset.
      //
      // Note that this update is only applied to the local copy of the
      // SpyreTensorLayout. The SpyreTensorImpl for the dev_tensor is not
      // modified.
      stl.stride_map =
          to_host_stride_map(stl, dev_sizes, dev_strides, cpu_strides);
    } else if (!host2device) {
      // The host tensor has the same strides as the device view (a fresh
      // .cpu() buffer, or .cpu() of a view whose strides PyTorch preserves),
      // so the DMA moves the whole allocation in dense order using the
      // original dma_sizes and dma_strides.
      cpu_sizes = dma_sizes;
      cpu_strides = dma_strides;
    }
  }
  // FP8 multi-dim stick layout uses specialized DCI generation
  if (stl.element_arrangement == ElementArrangement::QFP8WT) {
    // Reverse PyTorch ordering before reading N/K from cpu_sizes.
    // For a 2D weight [K, N] this gives [N, K] after reversal, so cpu_sizes[0]
    // = N and cpu_sizes[1] = K.  For higher-rank tensors (3D paged KV cache
    // [BATCH, K, N] or 4D [BATCH0, BATCH1, K, N]) the two innermost dims after
    // reversal are still [N, K]; the remaining leading dims are outer batch
    // dimensions over which we emit one DataConversionStrideInfo each.
    //
    // Host element addresses come from the host tensor's own strides, so
    // transposed or otherwise non-contiguous host views are read and written
    // in logical order.
    const std::vector<int64_t> host_tensor_sizes = cpu_tensor->sizes().vec();
    const std::vector<int64_t> host_tensor_strides =
        cpu_tensor->strides().vec();
    TORCH_CHECK(host_tensor_sizes.size() >= 2,
                "QFP8WT tensor must have at least 2 dimensions");
    cpu_sizes = host_tensor_sizes;
    std::reverse(cpu_sizes.begin(), cpu_sizes.end());
    std::reverse(device_sizes.begin(), device_sizes.end());

    const int64_t eps = stl.elems_per_stick();
    const int64_t si = 2;
    const int64_t so = eps / si;
    // After reversal: cpu_sizes[0] = N (columns), cpu_sizes[1] = K (rows).
    // Any cpu_sizes[2..] are outer batch dimensions.
    const int64_t N = cpu_sizes[0];
    const int64_t K = cpu_sizes[1];

    // Expanded device shape per [K, N] matrix: [si, so, K/si, N/so]
    TORCH_CHECK(K % si == 0, "QFP8WT K=", K, " must be divisible by si=", si);
    TORCH_CHECK(N % so == 0, "QFP8WT N=", N, " must be divisible by so=", so);
    const int64_t dim2 = K / si;
    const int64_t dim3 = N / so;

    // Host strides for the expanded 4D index space [si, so, dim2, dim3]:
    //   element [k,n]: k = d2*si + a,  n = d3*so + b
    //   host element = k*sK + n*sN = a*sK + b*sN + d2*(si*sK) + d3*(so*sN)
    //   where sK, sN are the host strides of K and N (N, 1 when contiguous)
    //   → stride_src = [sK, sN, si*sK, so*sN]
    const int64_t sK = host_tensor_strides[host_tensor_strides.size() - 2];
    const int64_t sN = host_tensor_strides[host_tensor_strides.size() - 1];
    const int64_t dst2 = si * so;  // = eps = 128 (one full [2,64] stick)
    const std::vector<int64_t> host_strides = {sK, sN, si * sK, so * sN};

    // The device interleaves the matrices of a batched tensor with their
    // N-strips, in this order (outermost first):
    //   [outer batch dims] [N-strip] [last batch dim] [K/si] [stick]
    // ignoring batch dims of extent 1, so one [K, N] matrix is not contiguous:
    // consecutive N-strips of it are dst3 apart.  The allocation's own sizes
    // (dma_sizes) give the batch geometry, so a view such as ``dev[b]``
    // addresses the right matrices.
    const size_t full_rank = dma_sizes.size();
    TORCH_CHECK(full_rank >= 2 && full_rank <= 4,
                "QFP8WT host transfers support tensors of rank 2 to 4, got ",
                full_rank);
    const int64_t full_K = dma_sizes[full_rank - 2];
    const int64_t full_N = dma_sizes[full_rank - 1];
    TORCH_CHECK(full_K == K && full_N == N,
                "QFP8WT host transfers of a view must cover whole [K, N] "
                "matrices: view is [",
                K, ", ", N, "], allocation is [", full_K, ", ", full_N, "]");
    const int64_t matrix_elems = K * N;
    const int64_t matrix_stride = dim2 * eps;  // one matrix's share of a strip
    // Batch dims of extent 1 take no part in the interleave.
    int64_t last_batch_extent = 1;
    for (size_t d = 0; d + 2 < full_rank; ++d) {
      if (dma_sizes[d] > 1) last_batch_extent = dma_sizes[d];
    }
    const int64_t dst3 = last_batch_extent * matrix_stride;  // strip stride
    const std::vector<int64_t> device_strides = {1, si, dst2, dst3};

    // Batch geometry of the view (row-major over its leading dims).
    const size_t host_batch_rank = host_tensor_sizes.size() - 2;
    // dev_strides was inflated above for sliced views; use the view's own.
    const std::vector<int64_t> view_strides = dev_tensor->strides().vec();
    TORCH_CHECK(view_strides.size() == host_tensor_sizes.size(),
                "QFP8WT host transfer: device and host ranks differ");
    const int64_t dev_storage_offset = dev_tensor->storage_offset();
    TORCH_CHECK(dev_storage_offset % matrix_elems == 0,
                "QFP8WT host transfers must start on a whole [K, N] matrix, "
                "got storage offset ",
                dev_storage_offset);
    int64_t batch = 1;
    for (size_t d = 0; d < host_batch_rank; ++d) {
      batch *= host_tensor_sizes[d];
      TORCH_CHECK(view_strides[d] % matrix_elems == 0,
                  "QFP8WT host transfers require whole-matrix batch strides");
    }

    // Emit one DataConversionStrideInfo per batch element so each independent
    // [K, N] QFP8WT matrix is transferred with the correct 2D-stick interleave.
    // For the common 2D case (batch==1) this produces a single entry.
    dci.dcsi_.reserve(static_cast<size_t>(batch));
    for (int64_t b = 0; b < batch; ++b) {
      // Unravel b over the view's batch dims (row-major) to get the host
      // element offset and the matrix's index in the allocation.
      int64_t host_batch_offset = 0;
      int64_t dev_matrix_index = dev_storage_offset / matrix_elems;
      int64_t rem = b;
      for (size_t d = host_batch_rank; d-- > 0;) {
        const int64_t idx = rem % host_tensor_sizes[d];
        host_batch_offset += idx * host_tensor_strides[d];
        dev_matrix_index += idx * (view_strides[d] / matrix_elems);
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

    // For H2D, output (device) shape is the expanded form including batch dims.
    // For D2H, output (host) shape is the original cpu_sizes (all dims
    // reversed). The batch dims are appended after the four expanded dims in
    // reversed (innermost-first) order.
    std::vector<int64_t> expanded_dev_shape = {si, so, dim2, dim3};
    for (size_t i = 2; i < cpu_sizes.size(); ++i)
      expanded_dev_shape.push_back(cpu_sizes[i]);
    dci.output_shape_ = host2device ? expanded_dev_shape : cpu_sizes;
    dci.input_shape_ = host2device ? cpu_sizes : device_sizes;
  } else {
    // EA shuffle: dimwise_ea is filled only for copies of staggered layouts.
    std::vector<deeptools::perdim_element_arrangement> dimwise_ea;
    EaPairBoundary ea_boundary;
    // The stride of a size-1 dim never steps, so it may differ.
    bool same_host_strides = cpu_tensor->dim() == dev_tensor->dim();
    for (int64_t d = 0; same_host_strides && d < dev_tensor->dim(); d++) {
      same_host_strides &= dev_tensor->size(d) == 1 ||
                           cpu_tensor->stride(d) == dev_tensor->stride(d);
    }
    const bool whole_dense_copy =
        dev_tensor->storage_offset() == 0 &&
        dev_tensor->is_non_overlapping_and_dense() &&
        dev_tensor->numel() == c10::multiply_integers(dma_sizes) &&
        same_host_strides;
    dci.dcsi_ = get_device_stride_infos(
        cpu_sizes, cpu_strides, cpu_offset, device_offset, stl, host2device,
        whole_dense_copy, dimwise_ea, ea_boundary);
    // A D2H copy of a slice can build dimwise_ea entries whose device offsets
    // reach past the coordinate space they describe (a host dim of the slice
    // that no longer maps to its device dim, e.g. y[1] of a 3D tensor). The
    // data conversion then fails its index check and leaves the stream in an
    // error state, so raise here instead. Not reached by any current caller:
    // spyre_copy_from copies D2H slices of such tensors whole (see the EA
    // slice checks above).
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
      // The shapes of the DCI are innermost first, so the per-dim EA is too.
      std::reverse(dimwise_ea.begin(), dimwise_ea.end());
      // The device side carries the arrangement: the input of a D2H copy
      // (restore STANDARD) or the output of a H2D copy (apply staggered).
      if (host2device) {
        dci.output_dimwise_ea_ = std::move(dimwise_ea);
      } else {
        dci.input_dimwise_ea_ = std::move(dimwise_ea);
      }
    }

    // Host shape with the stick dim widened to the pair-aligned extent. The
    // main dcsi_ walks this extent, so the buffer on the host side of the
    // shuffle (the pre-expand output for H2D, the intermediate buffer for D2H)
    // must be allocated at this size, not the real one.
    std::vector<int64_t> padded_cpu_sizes = cpu_sizes;
    if (ea_boundary.needed) {
      padded_cpu_sizes[ea_boundary.stick_host_dim] = ea_boundary.padded_width;
    }

    // Reverse PyTorch ordering
    std::reverse(cpu_sizes.begin(), cpu_sizes.end());
    std::reverse(padded_cpu_sizes.begin(), padded_cpu_sizes.end());
    std::reverse(device_sizes.begin(), device_sizes.end());

    if (ea_boundary.needed) {
      if (host2device) {
        // The main dcsi_ reads from the intermediate padded buffer (offset 0),
        // not the real host buffer.  Move cpu_offset to the pre_expand step,
        // which reads from the real host buffer.
        for (auto& dcsi : dci.dcsi_) dcsi.offset_src_ -= cpu_offset;
        ea_boundary.boundary_dcsi.offset_src_ = cpu_offset;
        // Zero-pad the real-width host tensor before the shuffle runs.
        dci.pre_expand_dcsi_ = {ea_boundary.boundary_dcsi};
        dci.pre_input_shape_ = cpu_sizes;  // real, unpadded
        dci.usePadVal_ = true;
        dci.inputPadVal_ = 0.0;
        dci.input_shape_ = padded_cpu_sizes;
        dci.output_shape_ = device_sizes;
      } else {
        // The main dcsi_ writes to the intermediate padded buffer (offset 0),
        // not the real host buffer.  Move cpu_offset to the post_slice step,
        // which writes to the real host buffer.
        for (auto& dcsi : dci.dcsi_) dcsi.offset_dst_ -= cpu_offset;
        ea_boundary.boundary_dcsi.offset_dst_ = cpu_offset;
        // Slice the padded, now-unstaggered intermediate down to the host's
        // real width.
        dci.post_slice_dcsi_ = {ea_boundary.boundary_dcsi};
        dci.post_output_shape_ = cpu_sizes;  // real, unpadded
        dci.input_shape_ = device_sizes;
        dci.output_shape_ = padded_cpu_sizes;
      }
    } else {
      dci.input_shape_ = host2device ? cpu_sizes : device_sizes;
      dci.output_shape_ = host2device ? device_sizes : cpu_sizes;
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
  if (dci.dcOpName_ != deeptools::DataConvertOpFuncs::GENERAL_SHUFFLE)
    return false;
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
  size_t device_size_bytes = get_device_size_in_bytes(device_layout);
  int64_t cpu_numel = std::accumulate(size.begin(), size.end(), 1LL,
                                      std::multiplies<int64_t>());
  size_t cpu_size_bytes = cpu_numel * c10::elementSize(dtype);
  size_t size_bytes = std::max(device_size_bytes, cpu_size_bytes);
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
  spyre_tensor_impl->dma_sizes = size.vec();
  spyre_tensor_impl->dma_strides = tensor.strides().vec();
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
  size_t device_size_bytes = get_device_size_in_bytes(device_layout);
  int64_t cpu_numel = std::accumulate(size.begin(), size.end(), 1LL,
                                      std::multiplies<int64_t>());
  size_t cpu_size_bytes = cpu_numel * c10::elementSize(scalar_type);
  size_t size_bytes = std::max(device_size_bytes, cpu_size_bytes);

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
  spyre_tensor_impl->dma_sizes = size.vec();
  spyre_tensor_impl->dma_strides = stride.vec();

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
 * SpyreTensorLayout::init), dma_sizes/dma_strides stay at the real shape:
 * only the real data is ever transferred, into the front of the larger
 * buffer.
 *
 * Only dim 0 is supported. Padding any other non-stick dimension changes the
 * host stride of every dimension outside it, so stride_map (built from the
 * padded shape) would disagree with dma_strides (the real shape) and the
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
  spyre_tensor_impl->dma_sizes = size.vec();
  spyre_tensor_impl->dma_strides = stride.vec();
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
  // is sized from the layout, which is at max_size by the check above, and
  // dma_sizes/dma_strides stay at the real shape as for spyre_empty_reserved.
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

  size_t device_size_bytes = get_device_size_in_bytes(device_layout);
  int64_t cpu_numel = std::accumulate(size.begin(), size.end(), 1LL,
                                      std::multiplies<int64_t>());
  size_t cpu_size_bytes = cpu_numel * c10::elementSize(dtype);
  size_t size_bytes = std::max(device_size_bytes, cpu_size_bytes);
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
  spyre_tensor_impl->dma_sizes = size.vec();
  spyre_tensor_impl->dma_strides = stride.vec();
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
  TORCH_CHECK(is_supported_shard_count(num_shards),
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
  const auto strides = tensor.strides().vec();
  // spyre_layout describes one shard; every shard uses the same layout.
  impl->spyre_layout = shard_layout;
  impl->dma_sizes = size.vec();
  impl->dma_strides = strides;
  return tensor;
}

at::Tensor spyre_empty_replicated(c10::IntArrayRef size, c10::ScalarType dtype,
                                  ReplicaLocality locality, int64_t num_cores,
                                  std::optional<c10::Device> device_opt) {
  at::detail::check_size_nonnegative(size);
  c10::Device device = device_opt.value_or(
      c10::impl::VirtualGuardImpl{c10::DeviceType::PrivateUse1}.getDevice());
  TORCH_CHECK(device.is_privateuseone(),
              "spyre_empty_replicated expected a Spyre device, got ", device);
  TORCH_CHECK(spyre::is_supported_dtype(dtype),
              "Spyre backend does not support dtype ", dtype);
  TORCH_CHECK(locality != ReplicaLocality::kUnified,
              "a unified replica is an ordinary unified tensor; allocate it "
              "and mark it with spyre_mark_replicated");
  TORCH_CHECK(is_supported_shard_count(num_cores),
              "localized replicas are read by 8 or 16 cores, got ", num_cores);
  TORCH_CHECK(!size.empty(), "replicated tensors must not be scalars");
  const c10::DeviceGuard device_guard(device);

  // Every copy has the layout a plain .to("spyre") of this shape gets, so a
  // view of any one copy is an ordinary unified tensor.
  SpyreTensorLayout layout(size.vec(), dtype);
  const uint64_t copy_device_bytes = get_device_size_in_bytes(layout);
  const int64_t numel = c10::multiply_integers(size);
  TORCH_CHECK(copy_device_bytes >=
                  static_cast<uint64_t>(numel) * c10::elementSize(dtype),
              "replica copies must hold the whole tensor");

  c10::DataPtr data_ptr = SpyreAllocator::allocateReplicatedStorage(
      locality, static_cast<uint32_t>(num_cores), copy_device_bytes);
  auto* ctx = static_cast<SharedOwnerCtx*>(data_ptr.get_context());
  ctx->replication->global_shape = size.vec();
  ctx->replication->dtype = dtype;
  // The storage is one copy (copy 0, through composite_addr): that is what
  // every unified read path and storage-size check sees.
  auto storage_impl = c10::make_intrusive<SpyreStorageImpl>(
      c10::StorageImpl::use_byte_size_t(),
      static_cast<int64_t>(copy_device_bytes), std::move(data_ptr),
      &SpyreAllocator::instance());

  constexpr c10::DispatchKeySet pu1_dks(c10::DispatchKey::PrivateUse1);
  auto tensor = at::detail::make_tensor_base<SpyreTensorImpl>(
      c10::Storage(std::move(storage_impl)), pu1_dks,
      c10::scalarTypeToTypeMeta(dtype));
  auto* impl = static_cast<SpyreTensorImpl*>(tensor.unsafeGetTensorImpl());
  impl->set_sizes_contiguous(size);
  impl->spyre_layout = layout;
  impl->dma_sizes = size.vec();
  impl->dma_strides = tensor.strides().vec();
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
  TORCH_CHECK(!ctx->sharding.has_value() && ctx->shard_view == nullptr &&
                  ctx->replica_addrs.empty(),
              "only unified Spyre storage can be marked as replicated");
  ReplicatedStorageInfo info;
  info.locality = ReplicaLocality::kUnified;
  info.num_copies = 1;
  info.copy_device_bytes = get_device_size_in_bytes(
      SpyreTensorLayout(tensor.sizes().vec(), tensor.scalar_type()));
  info.global_shape = tensor.sizes().vec();
  info.dtype = tensor.scalar_type();
  ctx->replication = std::move(info);
}

bool spyre_is_replicated(const at::Tensor& tensor) {
  return replication_of(tensor) != nullptr;
}

const ReplicatedStorageInfo* replication_of(const at::Tensor& tensor) {
  if (!tensor.is_privateuseone() || !tensor.has_storage()) return nullptr;
  auto* ctx =
      static_cast<SharedOwnerCtx*>(tensor.storage().data_ptr().get_context());
  if (ctx == nullptr || !ctx->replication.has_value()) return nullptr;
  return &*ctx->replication;
}

bool spyre_is_localized_replica(const at::Tensor& tensor) {
  const ReplicatedStorageInfo* info = replication_of(tensor);
  return info != nullptr && info->locality != ReplicaLocality::kUnified;
}

at::Tensor spyre_replica_view(const at::Tensor& replicated,
                              int64_t replica_index) {
  TORCH_CHECK(spyre_is_localized_replica(replicated),
              "expected a per-core or per-HBM-group Replicate() tensor");
  auto* owner = static_cast<SharedOwnerCtx*>(
      replicated.storage().data_ptr().get_context());
  const auto& info = *owner->replication;
  TORCH_CHECK(replica_index >= 0 &&
                  replica_index < static_cast<int64_t>(info.num_copies),
              "replica index ", replica_index, " is out of range for ",
              info.num_copies, " copies");
  TORCH_CHECK(static_cast<size_t>(replica_index) < owner->replica_addrs.size(),
              "replica storage has no allocation for copy ", replica_index);
  flex::Chunk chunk = owner->replica_addrs[replica_index].chunks()[0];
  TORCH_CHECK(chunk.size >= info.copy_device_bytes, "chunk for copy ",
              replica_index, " is too small");
  chunk.size = info.copy_device_bytes;

  // The same single-chunk view context as a shard view: it keeps the parent
  // storage (and with it every copy) alive.
  auto view_ctx = std::make_unique<ShardViewCtx>(
      flex::CompositeAddress(chunk), owner->device_id, replicated.storage());
  view_ctx->owner.shard_view = view_ctx.get();
  void* owner_ctx = static_cast<void*>(&view_ctx->owner);
  c10::DataPtr view_ptr(owner_ctx, owner_ctx, &delete_shard_view,
                        replicated.device());
  view_ctx.release();  // now owned by view_ptr's deleter

  auto storage_impl = c10::make_intrusive<SpyreStorageImpl>(
      c10::StorageImpl::use_byte_size_t(),
      static_cast<int64_t>(info.copy_device_bytes), std::move(view_ptr),
      &SpyreAllocator::instance());
  constexpr c10::DispatchKeySet pu1_dks(c10::DispatchKey::PrivateUse1);
  auto view = at::detail::make_tensor_base<SpyreTensorImpl>(
      c10::Storage(std::move(storage_impl)), pu1_dks,
      c10::scalarTypeToTypeMeta(info.dtype));
  auto* impl = static_cast<SpyreTensorImpl*>(view.unsafeGetTensorImpl());
  impl->set_sizes_contiguous(info.global_shape);
  impl->spyre_layout = SpyreTensorLayout(info.global_shape, info.dtype);
  impl->dma_sizes = info.global_shape;
  impl->dma_strides = view.strides().vec();
  return view;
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

uint64_t replica_device_address(const at::Tensor& replicated,
                                int64_t replica_index,
                                int64_t expected_num_copies,
                                int64_t expected_copy_bytes) {
  // Launch-time check that the tensor is replicated the way the kernel was
  // compiled for: a localized replica with that copy count and copy size.
  // The locality and core map are not checked here: the symbolic argument
  // carries only the copy index, count and size, so checking them would need
  // an ABI change across job_plan, the pybind and kernel_runner. They are in
  // the layout guard key (ShardingKey), so a tensor with another topology
  // never reaches a graph compiled for this one. The dtype is checked below.
  TORCH_CHECK(spyre_is_localized_replica(replicated),
              "the kernel was compiled for a per-core or per-HBM-group "
              "Replicate() tensor, but got another tensor");
  auto* owner = static_cast<SharedOwnerCtx*>(
      replicated.storage().data_ptr().get_context());
  const auto& info = *owner->replication;
  TORCH_CHECK(replicated.scalar_type() == info.dtype,
              "replicated tensor has dtype ", replicated.scalar_type(),
              " but its storage was allocated for ", info.dtype);
  TORCH_CHECK(
      static_cast<int64_t>(info.num_copies) == expected_num_copies &&
          static_cast<int64_t>(info.copy_device_bytes) == expected_copy_bytes,
      "replicated tensor has ", info.num_copies, " copies of ",
      info.copy_device_bytes, " bytes, but the kernel was compiled for ",
      expected_num_copies, " copies of ", expected_copy_bytes, " bytes");
  TORCH_CHECK(replica_index >= 0 && replica_index < expected_num_copies,
              "replica index ", replica_index, " is out of range for ",
              expected_num_copies, " copies");
  // Core c starts at the beginning of its copy, which is only right for the
  // whole tensor.
  TORCH_CHECK(
      replicated.storage_offset() == 0 && replicated.is_contiguous() &&
          replicated.sizes().equals(c10::IntArrayRef(info.global_shape)),
      "non-unified kernels need whole replicated tensors, not views "
      "of them (got ",
      replicated.sizes(), " at storage offset ", replicated.storage_offset(),
      " of ", info.global_shape, ")");
  TORCH_CHECK(static_cast<size_t>(replica_index) < owner->replica_addrs.size(),
              "replica storage has no allocation for copy ", replica_index);
  flex::Chunk chunk = owner->replica_addrs[replica_index].chunks()[0];
  TORCH_CHECK(chunk.size >= info.copy_device_bytes, "chunk for copy ",
              replica_index, " is not an addressable chunk of one copy");
  chunk.size = info.copy_device_bytes;
  // Non-owning single-chunk address, used only for translation; the
  // tensor (held by the launch) keeps the allocation alive.
  return SpyreAllocator::instance().compositeAddressToDeviceAddress(
      flex::CompositeAddress(chunk));
}

namespace {
// Whether set_(storage, storage_offset, size, stride) onto `result` is exactly
// the geometry a storage was allocated for: offset 0, the recorded global
// shape, contiguous strides, and the recorded dtype. Sharded and localized
// replicated storage record a contiguous base, so the expected strides follow
// from the shape.
bool set_matches_recorded_geometry(const at::Tensor& result,
                                   c10::ScalarType recorded_dtype,
                                   const std::vector<int64_t>& global_shape,
                                   int64_t storage_offset,
                                   c10::IntArrayRef size,
                                   c10::IntArrayRef stride) {
  bool geometry_ok = storage_offset == 0 &&
                     result.scalar_type() == recorded_dtype &&
                     size.equals(c10::IntArrayRef(global_shape));
  if (geometry_ok) {
    // An empty stride is PyTorch's "contiguous" default (as set_storage_cpu_
    // treats it): the schema of set_.source_Storage_storage_offset defaults
    // stride=[], so x.set_(storage, 0, x.shape) passes an empty IntArrayRef.
    // A non-empty stride must match the rank before indexing it -- a short
    // one would read out of bounds here, before at::cpu::set_'s own check.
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
  return geometry_ok;
}
}  // namespace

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
  // aliasing patterns built on it need. Localized replicated storage follows
  // the same rule, for the same reason: the tensor then reads the storage's
  // copies, and every write path still checks the storage.
  SharedOwnerCtx* ctx = nullptr;
  if (storage.device().is_privateuseone() &&
      storage.data_ptr().get_context() != nullptr) {
    ctx = static_cast<SharedOwnerCtx*>(storage.data_ptr().get_context());
  }
  const bool storage_is_replica = ctx != nullptr && !ctx->replica_addrs.empty();
  // A replicated tensor set onto any other storage would silently become
  // unified or sharded storage; keep failing closed.
  TORCH_CHECK(storage_is_replica || !spyre_is_localized_replica(result),
              "set_ of non-replicated storage onto a per-core or "
              "per-HBM-group replicated Spyre tensor is not supported (it "
              "would silently convert the tensor to another storage kind)");
  if (storage_is_replica) {
    TORCH_CHECK(ctx->replication.has_value(),
                "localized replica storage has no replication record");
    TORCH_CHECK(!spyre_is_sharded(result),
                "set_ of replicated storage onto a sharded Spyre tensor is "
                "not supported (it would silently convert the tensor to "
                "replicated storage)");
    const ReplicatedStorageInfo& info = *ctx->replication;
    TORCH_CHECK(
        set_matches_recorded_geometry(result, info.dtype, info.global_shape,
                                      storage_offset, size, stride),
        "set_ on per-core or per-HBM-group replicated Spyre storage requires "
        "the storage's exact geometry: shape ",
        info.global_shape, ", contiguous, offset 0, dtype ", info.dtype,
        " (got shape ", size, ", strides ", stride, ", offset ", storage_offset,
        ")");
    // Validate before mutating, as the sharded branch does: a dtype
    // round-trip RESULT has no device layout and must be rejected before
    // at::cpu::set_ rebinds it.
    auto* impl = spyre_impl_or_reject(result, "set_", kSetAdvice);
    auto& out = at::cpu::set_(result, storage, storage_offset, size, stride);
    // A max reservation describes the old allocation and must not survive
    // onto the replica's default layout.
    impl->reserved_dims.clear();
    // Every copy has the layout a plain .to("spyre") of this shape gets (see
    // spyre_empty_replicated), and so does the tensor now.
    impl->spyre_layout = SpyreTensorLayout(info.global_shape, info.dtype);
    impl->dma_sizes = size.vec();
    impl->dma_strides = impl->strides().vec();
    return out;
  }
  if (ctx != nullptr) {
    if (ctx->sharding.has_value()) {
      const ShardedStorageInfo& info = *ctx->sharding;
      const bool geometry_ok = set_matches_recorded_geometry(
          result, info.dtype, info.global_shape, storage_offset, size, stride);
      TORCH_CHECK(geometry_ok,
                  "set_ on sharded Spyre storage requires the storage's "
                  "exact geometry: shape ",
                  info.global_shape, ", contiguous, offset 0, dtype ",
                  info.dtype, " (got shape ", size, ", strides ", stride,
                  ", offset ", storage_offset, ")");
      // Validate before mutating, the same ordering as
      // spyre_set_source_tensor: a dtype round-trip RESULT has no device
      // layout and must be rejected before at::cpu::set_ rebinds it. The
      // rebind keeps the same TensorImpl, so the pointer stays valid after.
      auto* impl = spyre_impl_or_reject(result, "set_", kSetAdvice);
      auto& out = at::cpu::set_(result, storage, storage_offset, size, stride);
      // A plain tensor can carry a max reservation (spyre_empty_reserved*/
      // spyre_empty_with_layout) and still take sharded storage here. The
      // reserved_dims map describes the old unified allocation, and must not
      // survive onto a shard layout: a later resize_ would then keep the
      // old reservation's layout instead of the shard-local one. The
      // set_.source_Tensor path re-copies the source's reservation after
      // this call.
      impl->reserved_dims.clear();
      // The tensor's device layout describes one shard; a plain (unified)
      // tensor set onto sharded storage takes it over now.
      std::vector<int64_t> shard_size = info.global_shape;
      shard_size[info.shard_dim] /= info.num_shards;
      impl->spyre_layout = SpyreTensorLayout(shard_size, info.dtype);
      impl->dma_sizes = size.vec();
      impl->dma_strides = impl->strides().vec();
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
  // A reload into a localized replica would write copy 0 alone and leave the
  // other copies stale. Reading a page out (D2H) reads copy 0, which is fine.
  TORCH_CHECK(!(to_device && spyre_is_localized_replica(cache)),
              "copy_kv_page_raw: cannot reload into a per-core or "
              "per-HBM-group Replicate() tensor: it would write copy 0 only");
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
  const auto strides = view.strides().vec();
  // The layout every shard was allocated with (spyre_empty_sharded), rather
  // than `sharded`'s own: a view may carry another layout.
  impl->spyre_layout = SpyreTensorLayout(shard_size, info.dtype);
  impl->dma_sizes = shard_size;
  impl->dma_strides = strides;
  return view;
}

namespace {
// Whether a direct D2H copy of a view into a host tensor with strides
// `host_strides` would return a block from the view's start instead of the
// view's elements (see direct_copy_mismatch), so it should be staged instead.
// A copy of the whole allocation, or of a QFP8WT tensor, is never staged for
// this.
bool d2h_direct_copy_mismatch(c10::IntArrayRef sizes, c10::IntArrayRef strides,
                              c10::IntArrayRef host_strides,
                              int64_t storage_offset,
                              const SpyreTensorImpl& impl) {
  if (impl.spyre_layout.element_arrangement == ElementArrangement::QFP8WT ||
      c10::multiply_integers(impl.dma_sizes) <= c10::multiply_integers(sizes)) {
    return false;
  }
  RowPieces pieces;
  return split_into_rows(sizes, strides, host_strides, storage_offset,
                         impl.dma_sizes, impl.dma_strides, pieces) ||
         direct_copy_mismatch(pieces.sizes, pieces.dev_strides,
                              pieces.cpu_strides, storage_offset,
                              impl.dma_sizes, impl.dma_strides);
}
}  // namespace

// Whether a D2H copy of the Spyre tensor `self` must DMA its whole physical
// allocation into a CPU buffer and apply the view there, instead of copying
// the view directly. That is the case when:
//   (a) the tensor is expanded/repeated, where we transfer the minimal
//       amount of data over DMA and allow the CPU to perform the
//       expand/repeat.
//   (b) the tensor is sliced along a tiled dimension, starts in the middle
//       of a tile, and goes beyond the tile it starts in.
//   (c) the tensor is sliced along a dimension not in the stride_map.
//   (d) the tensor is a slice of a tensor with an element-arrangement
//       shuffle (DL16_TO_FP32, FP32_TO_DL16, QFP8CH).
//   (e) a direct copy cannot describe the view (see direct_copy_mismatch).
//
// Takes the view's geometry, so a caller can ask before building the view.
bool d2h_stages_whole_allocation(c10::IntArrayRef sizes,
                                 c10::IntArrayRef strides,
                                 int64_t storage_offset,
                                 const SpyreTensorImpl& impl) {
  const bool expanded = std::ranges::any_of(
      strides, [](const int64_t& stride) { return stride < 1; });
  const int64_t numel = c10::multiply_integers(sizes);
  const int64_t dma_numel = c10::multiply_integers(impl.dma_sizes);
  if (expanded || dma_numel < numel) {
    return true;
  }
  if (dma_numel == numel) {
    return false;
  }
  const auto& stl = impl.spyre_layout;
  // (d) A slice of a tensor with an element-arrangement shuffle: the shuffle
  // in the DCI describes the whole tensor, while flex packs only the sticks a
  // slice touches, so a direct copy of the slice can return wrong values or
  // fail in the data conversion (#6705). Copy the whole allocation, which
  // converts correctly, and slice it on the CPU.
  // TODO(#6705): this copies the whole allocation for every slice, including
  // slices a direct copy gets right (whole stick pairs of DL16_TO_FP32,
  // FP32_TO_DL16 and QFP8CH slices whose entries stay in range). Copy slices
  // directly once flex's makeCompactDci rebases *_dimwise_ea_ onto the compact
  // buffer; until then, staging only the slices that need it would cut the
  // cost.
  if (is_ea_staggered(stl.element_arrangement)) {
    return true;
  }
  const std::vector<std::vector<int>> tile_map =
      get_tile_map(impl.dma_sizes, impl.dma_strides, stl);
  // Iterate through each dimension in self and ensure it either is found
  // in dma_strides or is a valid view of a stride in dma_strides.
  //
  // Dimensions that are not views will be found in dma_strides and the
  // tile_map. These dimensions are also checked to ensure they are valid
  // slices within the tile(s) they reside.
  //
  // Dimensions that are views will not be found in dma_strides or the
  // tile_map. These dimensions are also checked to ensure all views of
  // dma_sizes[n] have a product equal to dma_sizes[n] (no slice).
  const int self_rank = static_cast<int>(sizes.size());
  const int dma_rank = impl.dma_strides.size();
  std::vector<bool> is_view(dma_rank, false);
  std::vector<int64_t> view_sizes(dma_rank, 1);
  // The view's offset inside each DMA dim: split storage_offset over the dims
  // by stride, largest first. For a dense allocation this is
  // storage_offset % (dma_size * dma_stride); for a padded one (a row stride
  // larger than the row) it is not (#7378).
  std::vector<int64_t> dim_offsets(dma_rank, 0);
  {
    std::vector<int> order;
    for (int j = 0; j < dma_rank; j++) {
      if (impl.dma_sizes[j] > 1 && impl.dma_strides[j] > 0) order.push_back(j);
    }
    std::ranges::stable_sort(order, [&](int a, int b) {
      return impl.dma_strides[a] > impl.dma_strides[b];
    });
    int64_t rem = storage_offset;
    for (const int j : order) {
      dim_offsets[j] = rem;
      rem %= impl.dma_strides[j];
    }
  }
  for (int i = 0; i < self_rank; i++) {
    const int64_t stride = strides[i];
    const int64_t size = sizes[i];
    if (size == 1) continue;
    for (int j = 0; j < dma_rank; j++) {
      const int64_t dma_size = impl.dma_sizes[j];
      if (dma_size == 1) continue;
      const int64_t dma_stride = impl.dma_strides[j];
      const int64_t next_stride = dma_size * dma_stride;
      if (stride < dma_stride || stride >= next_stride) continue;
      if (size != dma_size) {
        // Try to find the index in the tile_map for this stride.
        size_t index = 0;
        for (; index < tile_map[j].size(); index++) {
          const int tile_index = tile_map[j][index];
          if (stl.stride_map[tile_index] == stride) break;
        }
        if (index < tile_map[j].size()) {
          // If the index was found in the tile_map we ensure that the
          // sliced start and size are in a valid locations within the
          // tile(s).
          const int64_t next_tile_stride =
              index + 1 < tile_map[j].size()
                  ? stl.stride_map[tile_map[j][index + 1]]
                  : next_stride;
          const int64_t tile_size = next_tile_stride / stride;
          const int64_t offset = dim_offsets[j];
          const int64_t dim_offset = offset / stride;
          const int64_t tile_offset = dim_offset % tile_size;
          if (tile_offset != 0 && tile_offset + size > tile_size) {
            // Technically this is a slice, but the slice is on a tiled
            // dimension, starts in the middle of a tile, and goes beyond
            // the tile it starts in.
            return true;
          }
        } else {
          // If the index was not found in the tile_map then this size is
          // a view of the original dimension in dma_sizes.
          is_view[j] = true;
        }
      }
      view_sizes[j] *= size;
      break;
    }
  }
  for (int i = 0; i < dma_rank; i++) {
    if (is_view[i] && view_sizes[i] != impl.dma_sizes[i]) {
      return true;
    }
  }
  // (e) A direct copy cannot describe the view: a dim cannot be split into
  // rows of the allocation (#7063), or the view is not one run per DMA dim, so
  // a direct copy would return a block from the view's start instead (#7355).
  // See direct_copy_mismatch; generate_dci makes the same checks and raises.
  return d2h_direct_copy_mismatch(sizes, strides, strides, storage_offset,
                                  impl);
}

bool d2h_stages_whole_allocation(const at::Tensor& self,
                                 const SpyreTensorImpl& impl) {
  return d2h_stages_whole_allocation(self.sizes(), self.strides(),
                                     self.storage_offset(), impl);
}

namespace {
// A D2H copy of a view that a direct copy cannot describe (a step, a slice
// of a reshaped dim, a diagonal) staged the whole allocation and took the
// view on the CPU: every such copy cost a .cpu() of the whole tensor (#7463).
// It now DMAs the sticks from the view's first element to its last, without
// a data conversion, and converts only the view's elements on the host, with
// a DCI whose device strides follow the view (copy_d2h_gathered).
//
// The device offset of a position in the allocation: each dim of the
// allocation with more than one element is split into the dims of the device
// layout that tile it (a dim of 192 elements into 3 sticks of 64 elements),
// and each of those device dims takes a digit, the index along it. The
// offset is the sum of the digits times the device dims' strides. Along a dim
// of the view, the offset grows by a fixed amount per step as long as no
// digit runs past its device dim (no carry), so the view is cut into pieces
// that each stay inside every device dim (gather_pieces).
struct DeviceDigits {
  // Dims of the allocation with more than one element, largest stride first.
  std::vector<int> alloc_dims;
  // For each entry of alloc_dims, the device dims that tile it, largest
  // place first: {place (in steps of the allocation dim), size, stride}.
  std::vector<std::vector<std::array<int64_t, 3>>> digits;
};

std::optional<DeviceDigits> device_digits(const SpyreTensorImpl& impl) {
  const SpyreTensorLayout& stl = impl.spyre_layout;
  const std::vector<int64_t>& dma_sizes = impl.dma_sizes;
  const std::vector<int64_t>& dma_strides = impl.dma_strides;
  const int device_rank = static_cast<int>(stl.device_size.size());
  if (static_cast<int>(stl.stride_map.size()) != device_rank ||
      dma_sizes.size() != dma_strides.size()) {
    return std::nullopt;
  }
  std::vector<int64_t> device_strides(device_rank, 1);
  for (int64_t j = device_rank - 1, elements = 1; j >= 0; j--) {
    device_strides[j] = elements;
    elements *= stl.device_size[j];
  }
  DeviceDigits dd;
  for (int i = 0; i < static_cast<int>(dma_sizes.size()); i++) {
    if (dma_sizes[i] <= 1) continue;
    if (dma_strides[i] <= 0) return std::nullopt;
    dd.alloc_dims.push_back(i);
  }
  std::sort(dd.alloc_dims.begin(), dd.alloc_dims.end(),
            [&](int a, int b) { return dma_strides[a] > dma_strides[b]; });
  dd.digits.resize(dd.alloc_dims.size());
  for (int j = 0; j < device_rank; j++) {
    if (stl.device_size[j] <= 1) continue;
    const int64_t s = stl.stride_map[j];
    if (s <= 0) return std::nullopt;
    size_t a = 0;
    for (; a < dd.alloc_dims.size(); a++) {
      const int i = dd.alloc_dims[a];
      if (dma_strides[i] <= s && s < dma_strides[i] * dma_sizes[i] &&
          s % dma_strides[i] == 0) {
        break;
      }
    }
    if (a == dd.alloc_dims.size()) return std::nullopt;
    dd.digits[a].push_back({s / dma_strides[dd.alloc_dims[a]],
                            stl.device_size[j], device_strides[j]});
  }
  for (size_t a = 0; a < dd.alloc_dims.size(); a++) {
    auto& digits = dd.digits[a];
    if (digits.empty()) return std::nullopt;
    std::sort(digits.begin(), digits.end(),
              [](const auto& x, const auto& y) { return x[0] > y[0]; });
    // A mixed radix: the innermost place is 1, each place is the one below
    // times that one's size, and the outermost covers the dim.
    if (digits.back()[0] != 1) return std::nullopt;
    for (size_t b = 0; b + 1 < digits.size(); b++) {
      if (digits[b][0] != digits[b + 1][0] * digits[b + 1][1]) {
        return std::nullopt;
      }
    }
    if (digits.front()[0] * digits.front()[1] < dma_sizes[dd.alloc_dims[a]]) {
      return std::nullopt;
    }
  }
  return dd;
}

// A position (or a step) in elements of the allocation as the coordinates of
// the allocation's dims and the digits of those. Fails for one that falls
// into a gap between rows (a padded allocation) or past a dim's end.
struct Digits {
  std::vector<int64_t> coords;               // per DeviceDigits::alloc_dims
  std::vector<std::vector<int64_t>> digits;  // per DeviceDigits::digits
};

std::optional<Digits> to_digits(int64_t position, const DeviceDigits& dd,
                                const SpyreTensorImpl& impl) {
  if (position < 0) return std::nullopt;
  Digits d;
  int64_t rem = position;
  for (const int i : dd.alloc_dims) {
    const int64_t coord = rem / impl.dma_strides[i];
    if (coord >= impl.dma_sizes[i]) return std::nullopt;
    rem -= coord * impl.dma_strides[i];
    d.coords.push_back(coord);
  }
  if (rem != 0) return std::nullopt;
  for (size_t a = 0; a < dd.alloc_dims.size(); a++) {
    int64_t x = d.coords[a];
    std::vector<int64_t> digits;
    for (const auto& digit : dd.digits[a]) {
      digits.push_back(x / digit[0]);
      x %= digit[0];
    }
    d.digits.push_back(std::move(digits));
  }
  return d;
}

struct GatherDim {
  int64_t size;
  int64_t stride;       // in elements of the allocation
  int64_t host_stride;  // in host elements
};

struct GatherPiece {
  std::vector<GatherDim> dims;
  int64_t offset;       // in elements of the allocation
  int64_t host_offset;  // in host elements, from the view's first element
};

// Most pieces a gathered copy cuts a view into. Each piece is one entry of
// the DCI, a host-side loop of its own; a view that needs more is staged.
constexpr size_t kMaxGatherPieces = 1024;

// Cuts the view into pieces along which every digit grows without a carry,
// each as one DataConversionStrideInfo (sizes innermost first) with the
// device strides in elements of the device layout and the host strides of
// `host_strides`. Where a dim of the view runs past a device dim, it is first
// split into whole periods of that device dim and the rest (d[:, ::2] steps
// 32 times per stick, then by a stick), and then cut where the digit wraps.
// Returns nullopt for a view that cannot be described this way, or needs
// more than kMaxGatherPieces pieces.
std::optional<std::vector<DataConversionStrideInfo>> gather_pieces(
    c10::IntArrayRef sizes, c10::IntArrayRef strides, int64_t storage_offset,
    c10::IntArrayRef host_strides, const SpyreTensorImpl& impl,
    const DeviceDigits& dd) {
  GatherPiece whole{{}, storage_offset, 0};
  for (size_t k = 0; k < sizes.size(); k++) {
    if (sizes[k] == 0) return std::vector<DataConversionStrideInfo>{};
    if (sizes[k] == 1) continue;
    if (strides[k] < 0 || host_strides[k] < 0) return std::nullopt;
    whole.dims.push_back({sizes[k], strides[k], host_strides[k]});
  }
  std::vector<DataConversionStrideInfo> out;
  std::vector<GatherPiece> work{std::move(whole)};
  // Every iteration emits a piece, splits one, or shortens a dim, so this
  // bound is never reached for a view within the piece limit.
  for (size_t steps = 0; !work.empty(); steps++) {
    if (steps > 64 * kMaxGatherPieces ||
        out.size() + work.size() > kMaxGatherPieces) {
      return std::nullopt;
    }
    GatherPiece piece = std::move(work.back());
    work.pop_back();
    const auto start = to_digits(piece.offset, dd, impl);
    if (!start) return std::nullopt;
    std::vector<Digits> steps_of;
    for (const auto& dim : piece.dims) {
      auto step = to_digits(dim.stride, dd, impl);
      if (!step) return std::nullopt;
      steps_of.push_back(std::move(*step));
    }
    // The first level, innermost first, at which the walk runs past the end:
    // a device dim (digit b of allocation dim a) or, for a padded dim, the
    // allocation dim itself (b == -1).
    int level_a = -1;
    int level_b = -1;
    int64_t radix = 0;
    const auto at = [&](const Digits& d) {
      return level_b >= 0 ? d.digits[level_a][level_b] : d.coords[level_a];
    };
    for (int a = static_cast<int>(dd.alloc_dims.size()) - 1;
         a >= 0 && radix == 0; a--) {
      for (int b = static_cast<int>(dd.digits[a].size()) - 1; b >= -1; b--) {
        level_a = a;
        level_b = b;
        const int64_t r =
            b >= 0 ? dd.digits[a][b][1] : impl.dma_sizes[dd.alloc_dims[a]];
        int64_t reach = at(*start);
        for (size_t k = 0; k < piece.dims.size(); k++) {
          reach += (piece.dims[k].size - 1) * at(steps_of[k]);
        }
        if (reach >= r) {
          radix = r;
          break;
        }
      }
    }
    if (radix == 0) {
      // No carry: one strided walk.
      const auto device_offset = [&](const Digits& d) {
        int64_t offset = 0;
        for (size_t a = 0; a < dd.alloc_dims.size(); a++) {
          for (size_t b = 0; b < dd.digits[a].size(); b++) {
            offset += d.digits[a][b] * dd.digits[a][b][2];
          }
        }
        return offset;
      };
      DataConversionStrideInfo dcsi;
      dcsi.offset_src_ = device_offset(*start);
      dcsi.offset_dst_ = piece.host_offset;
      // Innermost first; ConvertData orders the dims by device stride.
      for (auto k = piece.dims.size(); k-- > 0;) {
        dcsi.size_.push_back(piece.dims[k].size);
        dcsi.stride_src_.push_back(device_offset(steps_of[k]));
        dcsi.stride_dst_.push_back(piece.dims[k].host_stride);
      }
      if (dcsi.size_.empty()) {
        dcsi.size_ = {1};
        dcsi.stride_src_ = {1};
        dcsi.stride_dst_ = {1};
      }
      out.push_back(std::move(dcsi));
      continue;
    }
    // Split the dim that reaches furthest at that level.
    size_t k = 0;
    int64_t most = -1;
    int64_t all = at(*start);
    for (size_t j = 0; j < piece.dims.size(); j++) {
      const int64_t reach = (piece.dims[j].size - 1) * at(steps_of[j]);
      all += reach;
      if (reach > most) {
        most = reach;
        k = j;
      }
    }
    const GatherDim dim = piece.dims[k];
    const int64_t step = at(steps_of[k]);
    const int64_t before = all - (dim.size - 1) * step;  // start + the others
    // Split the dim into whole periods of the level and the rest: after
    // `period` steps the level is back where it started (d[:, ::3] steps 64
    // times over 3 sticks), so the walk is the same in every period and the
    // cuts below happen once per period instead of along the whole dim. For a
    // step that divides the level's size, the period is one pass over it.
    if (step > 0) {
      const int64_t period = radix / std::gcd(radix, step);
      if (period > 1 && period < dim.size) {
        const int64_t periods = dim.size / period;
        const int64_t rest_size = dim.size % period;
        if (rest_size > 0) {
          GatherPiece rest = piece;
          rest.dims[k].size = rest_size;
          rest.offset += periods * period * dim.stride;
          rest.host_offset += periods * period * dim.host_stride;
          if (rest_size == 1) {
            rest.dims.erase(rest.dims.begin() + static_cast<int64_t>(k));
          }
          work.push_back(std::move(rest));
        }
        piece.dims[k] = {period, dim.stride, dim.host_stride};
        if (periods > 1) {
          piece.dims.insert(
              piece.dims.begin() + static_cast<int64_t>(k),
              {periods, dim.stride * period, dim.host_stride * period});
        }
        work.push_back(std::move(piece));
        continue;
      }
    }
    // Cut the dim where the level wraps (or after its first element, when
    // the other dims alone run past the end).
    int64_t head =
        step > 0 && before < radix ? (radix - 1 - before) / step + 1 : 1;
    head = std::clamp<int64_t>(head, 1, dim.size - 1);
    GatherPiece rest = piece;
    piece.dims[k].size = head;
    rest.dims[k].size = dim.size - head;
    rest.offset += head * dim.stride;
    rest.host_offset += head * dim.host_stride;
    for (GatherPiece* p : {&piece, &rest}) {
      if (p->dims[k].size == 1) {
        p->dims.erase(p->dims.begin() + static_cast<int64_t>(k));
      }
    }
    work.push_back(std::move(rest));
    work.push_back(std::move(piece));
  }
  return out;
}
}  // namespace

namespace {
// Copies the Spyre view `self` into the host tensor `dst` (same sizes) as
// described above: a raw DMA of the sticks from the view's first element to
// its last, then a host-side conversion of the view's elements straight into
// `dst`. Returns false, having done nothing, for a copy it does not cover;
// the caller stages those. Blocking, like the staging path.
bool copy_d2h_gathered(const at::Tensor& self, const at::Tensor& dst,
                       const SpyreTensorImpl& impl, const SpyreStream& stream) {
  const SpyreTensorLayout& stl = impl.spyre_layout;
  if (!dst.is_cpu() || dst.sizes() != self.sizes() ||
      stl.element_arrangement != ElementArrangement::STANDARD ||
      (stl.device_dtype != deeptools::DataFormats::SEN169_FP16 &&
       stl.device_dtype != deeptools::DataFormats::IEEE_FP32 &&
       stl.device_dtype != deeptools::DataFormats::IEEE_INT32)) {
    return false;
  }
  const flex::CompositeAddress* allocation = get_composite_address(self);
  if (allocation == nullptr || !allocation->is_single_chunk()) return false;

  // The host format, with the checks generate_dci makes.
  const deeptools::DataFormats host_format =
      stringToDTDataFormatPair(torchScalarToString[dst.scalar_type()]).first;
  if (host_format == deeptools::DataFormats::INVALID ||
      !isDCIConversionSupported(stl.device_dtype, host_format)) {
    return false;
  }
  const size_t host_bytes = hostFormatBytes(host_format);
  if (host_bytes != 0 && host_bytes != dst.element_size()) return false;

  const auto dd = device_digits(impl);
  if (!dd) return false;
  auto pieces = gather_pieces(self.sizes(), self.strides(),
                              self.storage_offset(), dst.strides(), impl, *dd);
  if (!pieces) return false;
  if (pieces->empty()) return true;

  // The sticks from the first element any piece reads to the last.
  const int64_t stick_elements = stl.elems_per_stick();
  const int64_t element_bytes = 128 / stick_elements;
  const int64_t allocation_elements =
      static_cast<int64_t>(allocation->total_size()) / element_bytes;
  int64_t first = allocation_elements;
  int64_t last = 0;
  for (const auto& dcsi : *pieces) {
    int64_t end = dcsi.offset_src_;
    for (size_t d = 0; d < dcsi.size_.size(); d++) {
      end += (dcsi.size_[d] - 1) * dcsi.stride_src_[d];
    }
    first = std::min(first, dcsi.offset_src_);
    last = std::max(last, end + 1);
  }
  first = first / stick_elements * stick_elements;
  last = (last + stick_elements - 1) / stick_elements * stick_elements;
  if (first < 0 || last > allocation_elements || last <= first) return false;

  auto chunk = allocation->chunks().front();
  chunk.addr.offset += first * element_bytes;
  chunk.size = (last - first) * element_bytes;
  const flex::CompositeAddress range(chunk);
  const size_t range_bytes = static_cast<size_t>(chunk.size);

  c10::DataPtr raw;
  try {
    raw = GetSpyrePinnedAllocator()->allocate(range_bytes);
  }
  catch (const std::exception&) {
    return false;
  }
  stream.copyRawToHost(raw.get(), range);
  stream.synchronize();

  DataConversionInfo dci{};
  dci.dci_dsName_ = "DCI-Gather-0";
  dci.isHostToSen_ = false;
  dci.dataformat_src_ = stl.device_dtype;
  dci.dataformat_dst_ = host_format;
  for (auto& dcsi : *pieces) dcsi.offset_src_ -= first;
  dci.dcsi_ = std::move(*pieces);
  dci.input_shape_ = {last - first};
  // ConvertData first zero-fills output_shape_'s volume from `out`: one
  // element, the view's first, which the conversion then writes. A larger
  // shape would wipe host elements around a view of a larger host tensor.
  dci.output_shape_ = {1};
  char* out = static_cast<char*>(dst.data_ptr());
  const size_t out_capacity =
      dst.storage().nbytes() -
      static_cast<size_t>(dst.storage_offset()) * dst.element_size();
  if (SPYRE_LOG_ENABLED("spyre.runtime",
                        torch_spyre::logging::LogLevel::DEBUG)) {
    std::stringstream s;
    dci.exportJson(s);
    SPYRE_RUNTIME_DEBUG() << "Gathered D2H copy of " << range_bytes
                          << " bytes, DataConversionInfo: " << s.str();
  }
  deeptools::ConvertData(out, out_capacity, raw.get(), dci);
  return true;
}
}  // namespace

// Copy between a CPU tensor and a sharded Spyre tensor one shard at a time:
// each shard goes through the ordinary layout-aware copy into (or out of) a
// single-chunk view of its own chunk. Whole-tensor copies use the fast path
// below (H2D enqueues every DMA before one synchronize; D2H double-buffers
// two shard-sized staging tensors so the write-back of shard i-1 overlaps
// shard i's DMA); box views to the CPU enqueue the shards' parts with up to
// two shards' worth of staging in flight (see the box loop below). Either way
// the copy is blocking: the destination is valid only after every shard copy
// has completed.
//
// A box view of a sharded tensor (see sharded_box) is copied to the CPU
// from the shards it overlaps, and of each only the part inside the box,
// copied as a view of the shard. A part the copy path would stage whole
// (d2h_stages_whole_allocation) is taken on the CPU from its shard, staged
// whole once. Copies into a box view are not supported yet.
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
    // them until after the synchronize.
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
        // host_src is host itself unless H2D materialized a dense copy, so
        // it names the right source in both directions.
        at::Tensor host_slice = host_src.narrow(dim, i * extent, extent);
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
  // D2H of a box: enqueue the shards' parts, synchronize, then write the parts
  // into the host tensor, so the shards' DMAs overlap instead of each waiting
  // for the previous one. A part's staging tensor must outlive its DMA, and the
  // part is written into the host tensor only after a synchronize, so each
  // in-flight part is held in `pending` until a synchronize retires it. What is
  // in flight is bounded by two shards' worth (the fast path's bound) twice
  // over: the host staging tensors below, and the device bytes the DMAs move (a
  // narrowed part's DMA lands them in a flex-owned host buffer before
  // converting them into its staging tensor). Before a part that would exceed
  // either bound is enqueued, everything pending is synchronized and written
  // back. A box whose parts add up to at most two shards on both sides (a
  // column or a row a few sticks wide, one position's logits) therefore goes
  // out before one synchronize, a larger box in windows of about two shards; a
  // part staged as its whole shard takes half of each.
  struct PendingPart {
    at::Tensor src;         // the DMA source: the shard view, or the part
    at::Tensor staging;     // the DMA destination
    at::Tensor from;        // the part in staging (or staging itself)
    at::Tensor host_slice;  // where the part goes on the host
  };
  std::vector<PendingPart> pending;
  // One entry per shard the box overlaps, reserved so a push_back never
  // reallocates (and cannot throw) while DMAs are in flight.
  pending.reserve(static_cast<size_t>(
      std::max<int64_t>(0, (box_hi - 1) / extent - box_lo / extent + 1)));
  const int64_t host_elem_bytes = static_cast<int64_t>(host.element_size());
  const int64_t shard_device_bytes =
      static_cast<int64_t>(info.shard_device_bytes);
  std::vector<int64_t> shard_shape = info.global_shape;
  shard_shape[dim] = extent;
  const int64_t host_budget =
      2 * c10::multiply_integers(shard_shape) * host_elem_bytes;
  const int64_t device_budget = 2 * shard_device_bytes;
  int64_t host_in_flight = 0;
  int64_t device_in_flight = 0;
  const auto retire_pending = [&] {
    stream.synchronize();
    for (PendingPart& p : pending) p.host_slice.copy_(p.from);
    pending.clear();
    host_in_flight = 0;
    device_in_flight = 0;
  };
  // If an enqueue throws, earlier parts are still in flight and reference
  // the tensors in `pending`; synchronize before unwinding destroys them
  // (see the fast path above). A throwing synchronize must not mask the
  // original exception.
  try {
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
        continue;
      }
      // Copy only shard i's part of the box (issue #6890): a view of the
      // shard with the part's start, in shard-local elements, and sizes. A
      // direct copy of that view narrows the DMA to the sticks the part
      // spans where copyAsync can (see narrowD2HRange). When
      // the copy path would stage the view's whole allocation instead,
      // stage the shard here and take the part on the CPU, so the part is
      // copied on the host once, not twice. The staging tensors are dense:
      // a strided host slice cannot be a D2H destination (see the fast path
      // above).
      std::vector<int64_t> part_sizes = box->sizes;
      part_sizes[dim] = hi - lo;
      int64_t part_offset = shard.storage_offset();
      for (int64_t d = 0; d < rank; ++d) {
        const int64_t start = d == dim ? lo - i * extent : box->start[d];
        part_offset += start * shard.stride(d);
      }
      const SpyreTensorImpl& shard_impl =
          *spyre_impl_or_reject(shard, "a copy", kCopyAdvice);
      const bool stage_whole = d2h_stages_whole_allocation(
          part_sizes, shard.strides(), part_offset, shard_impl);
      int64_t host_bytes = shard.numel() * host_elem_bytes;
      int64_t device_bytes = shard_device_bytes;
      if (!stage_whole) {
        host_bytes = c10::multiply_integers(part_sizes) * host_elem_bytes;
        // The device bytes of the sticks the part touches, which is what its
        // narrowed DMA moves (flex compacts the strided selection within the
        // range narrowD2HRange bounds; test_box_view_of_sharded_copies_only_
        // its_part pins the bytes). A shard view has the default layout
        // (spyre_shard_view), whose sticks run along the last dimension.
        const int64_t eps = shard_impl.spyre_layout.elems_per_stick();
        const int64_t last = rank - 1;
        const int64_t start_last =
            last == dim ? lo - i * extent : box->start[last];
        const int64_t part_sticks =
            c10::multiply_integers(part_sizes.begin(), part_sizes.end() - 1) *
            ((start_last % eps + part_sizes[last] + eps - 1) / eps);
        const int64_t shard_sticks =
            c10::multiply_integers(shard_shape.begin(), shard_shape.end() - 1) *
            ((shard_shape[last] + eps - 1) / eps);
        const int64_t stick_bytes = (shard_device_bytes + shard_sticks - 1) /
                                    std::max<int64_t>(shard_sticks, 1);
        device_bytes = std::min(shard_device_bytes, part_sticks * stick_bytes);
      }
      if (!pending.empty() &&
          (host_in_flight + host_bytes > host_budget ||
           device_in_flight + device_bytes > device_budget)) {
        retire_pending();
      }
      host_in_flight += host_bytes;
      device_in_flight += device_bytes;
      // Each part is in `pending` before its DMA is enqueued, so an
      // exception at any point leaves every in-flight DMA's tensors held.
      if (stage_whole) {
        at::Tensor staging = at::empty(shard.sizes(), host.options());
        at::Tensor from = staging.narrow(dim, lo - i * extent, hi - lo);
        for (int64_t d = 0; d < rank; ++d) {
          if (d != dim) from = from.narrow(d, box->start[d], box->sizes[d]);
        }
        pending.push_back({shard, staging, from, host_slice});
        stream.copyAsync(shard, staging);
      } else {
        const at::Tensor part =
            shard.as_strided(part_sizes, shard.strides(), part_offset);
        at::Tensor staging = at::empty(part_sizes, host.options());
        pending.push_back({part, staging, staging, host_slice});
        stream.copyAsync(part, staging);
      }
    }
    // The copy is blocking by contract: return only after every part has
    // landed.
    retire_pending();
  }
  catch (...) {
    try {
      stream.synchronize();
    }
    catch (...) {
    }
    throw;
  }
}

// Copy a CPU tensor into every copy of a per-core or per-HBM-group replica,
// each through the ordinary layout-aware copy into a single-chunk view of
// that copy. Synchronous, like copy_sharded. Only whole-tensor copies from
// the CPU are supported: any other write would leave the copies different.
void copy_into_replicated(const at::Tensor& self, const at::Tensor& dst) {
  const ReplicatedStorageInfo& info = *replication_of(dst);
  TORCH_CHECK(self.is_cpu(),
              "per-core and per-HBM-group replicas can only be written from "
              "the CPU (every copy must be written; got a copy from ",
              self.device(), ")");
  TORCH_CHECK(dst.storage_offset() == 0 && dst.is_contiguous() &&
                  dst.sizes().equals(c10::IntArrayRef(info.global_shape)) &&
                  dst.scalar_type() == info.dtype,
              "per-core and per-HBM-group replicas only support copies into "
              "the whole tensor (got ",
              dst.sizes(), " ", dst.scalar_type(), " at storage offset ",
              dst.storage_offset(), " of ", info.global_shape, " ", info.dtype,
              ")");
  TORCH_CHECK(self.sizes() == dst.sizes(),
              "copy shape mismatch: ", self.sizes(), " vs ", dst.sizes());
  TORCH_CHECK(self.dtype() == dst.dtype(),
              "replicas can only be copied to the device without a dtype "
              "change (got ",
              self.dtype(), " -> ", dst.dtype(), ")");
  const at::Tensor staging = self.contiguous();
  SpyreStream stream = getCurrentStream(dst.device());
  // Enqueue every copy's DMA and synchronize once. Both the host staging and
  // the copy views must outlive the DMAs: flex keeps the raw CompositeAddress
  // pointer, which lives in the view's ShardViewCtx and is freed when the
  // view tensor is destroyed (see the whole-tensor path of copy_sharded).
  std::vector<at::Tensor> copies;
  copies.reserve(info.num_copies);
  try {
    for (int64_t k = 0; k < static_cast<int64_t>(info.num_copies); ++k) {
      copies.push_back(spyre_replica_view(dst, k));
      stream.copyAsync(staging, copies.back());
    }
    stream.synchronize();
  }
  catch (...) {
    // Copies already enqueued still read the views and staging above.
    try {
      stream.synchronize();
    }
    catch (...) {
    }
    throw;
  }
}

}  // namespace

at::Tensor spyre_copy_from(const at::Tensor& self, const at::Tensor& dst,
                           bool non_blocking) {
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
  if (spyre_is_localized_replica(dst)) {
    // Every copy is written; reads of a localized replica (self) need no
    // branch: its composite address is copy 0, an ordinary unified tensor.
    copy_into_replicated(self, dst);
    return dst;
  }
  // Reject a Spyre tensor without a device layout (a dtype view) before any
  // of the paths below reads its layout.
  SpyreTensorImpl* self_impl =
      self.is_privateuseone()
          ? spyre_impl_or_reject(self, "a copy", kCopyAdvice)
          : nullptr;
  if (dst.is_privateuseone()) spyre_impl_or_reject(dst, "a copy", kCopyAdvice);
  SpyreStream stream;
  at::Tensor alloc_view;
  at::Tensor cpu_alloc;
  const at::Tensor* copy_from = &self;
  const at::Tensor* copy_to = &dst;
  bool non_overlapping_and_dense = true;

  if (dst.is_privateuseone()) {
    stream = getCurrentStream(dst.device());
  } else {
    stream = getCurrentStream(self.device());
    // D2H staging path: DMA the full physical allocation into a CPU buffer
    // using dma_sizes/dma_strides/spyre_layout (the layout the data was
    // written with), then apply the logical view on the CPU side. See
    // d2h_stages_whole_allocation for when this path is taken; a destination
    // whose strides do not follow the view's is staged too (#7355).
    if (self_impl != nullptr &&
        (d2h_stages_whole_allocation(self, *self_impl) ||
         (dst.sizes() == self.sizes() &&
          d2h_direct_copy_mismatch(self.sizes(), self.strides(), dst.strides(),
                                   self.storage_offset(), *self_impl)))) {
      if (copy_d2h_gathered(self, dst, *self_impl, stream)) {
        return dst;
      }
      non_overlapping_and_dense = false;
      c10::IntArrayRef alloc_sizes(self_impl->dma_sizes);
      c10::IntArrayRef alloc_strides(self_impl->dma_strides);
      alloc_view = at::as_strided(self, alloc_sizes, alloc_strides,
                                  /*storage_offset=*/0);
      // With the allocation's strides, so the view's strides and offset index
      // it below even when the allocation has gaps (a padded allocation,
      // #7378). An expanded allocation (a stride below 1) keeps a contiguous
      // buffer: the DMA fills its whole volume.
      cpu_alloc =
          std::ranges::all_of(alloc_strides,
                              [](int64_t stride) { return stride >= 1; })
              ? at::empty_strided(alloc_sizes, alloc_strides, dst.options())
              : at::empty(alloc_sizes, dst.options());
      copy_from = &alloc_view;
      copy_to = &cpu_alloc;
    }
  }

  stream.copyAsync(*copy_from, *copy_to, /*stage_pageable_h2d=*/non_blocking);
  // The staging path reads cpu_alloc on the host below, so it must wait for
  // the DMA even when non_blocking.
  if (!non_blocking || !non_overlapping_and_dense) {
    stream.synchronize();
  }

  if (!non_overlapping_and_dense) {
    at::Tensor cpu_view = cpu_alloc.as_strided(self.sizes(), self.strides(),
                                               self.storage_offset());
    dst.copy_(cpu_view);
  }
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

  size_t device_size_bytes = get_device_size_in_bytes(device_layout);
  int64_t cpu_numel = std::accumulate(size.begin(), size.end(), 1LL,
                                      std::multiplies<int64_t>());
  size_t cpu_size_bytes = cpu_numel * c10::elementSize(dtype);
  size_t size_bytes = std::max(device_size_bytes, cpu_size_bytes);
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
  spyre_tensor_impl->dma_sizes = size.vec();
  spyre_tensor_impl->dma_strides = tensor.strides().vec();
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

const at::Tensor& spyre_resize_(
    const at::Tensor& self, c10::SymIntArrayRef size,
    std::optional<c10::MemoryFormat> memory_format_opt) {
  auto size_int = c10::asIntArrayRefUnchecked(size);
  // Case 1: No-op.
  if (self.sizes() == size_int && self.is_contiguous()) {
    return self;
  }
  // Reallocation would keep only one copy of a localized replica.
  TORCH_CHECK(!spyre_is_localized_replica(self),
              "resize_ is not supported on per-core or per-HBM-group "
              "replicated Spyre tensors");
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
    // The rank check above pins rank == the global rank, and shard_dim is
    // always inside the global rank, so shard_dim is in range here by
    // construction -- no separate bounds check is needed.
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
    // first -- the same idiom the D2H staging copy uses. The wait covers
    // the CURRENT stream only (the one every copy and kernel in this file
    // submits to), not a device-wide sync.
    getCurrentStream(self.device()).synchronize();
    self_impl->set_storage_keep_dtype(c10::Storage(std::move(storage_impl)));
    self_impl->set_sizes_contiguous(size_int);
    self_impl->spyre_layout = shard_layout;
    self_impl->dma_sizes = size_int.vec();
    self_impl->dma_strides = self_impl->strides().vec();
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
  std::vector<int64_t> layout_size = size_int.vec();
  if (!self_impl->reserved_dims.empty()) {
    // reserved_dims keys are absolute dim indices. If the shape, strides or
    // offset no longer match the allocation, a key can name a different axis
    // than it did, and every check below would validate the wrong dimension.
    // That happens after an in-place change (t_, squeeze_, as_strided_, ...)
    // and on a view that changed the geometry (a slice, a reshape): views
    // copy the map, and has_intact_reservation() is what rejects them here.
    // Fail rather than trust it; falling through as "unreserved" would
    // reallocate instead.
    TORCH_CHECK(self_impl->has_intact_reservation(),
                "resize_ on a max-reserved Spyre tensor: this tensor's shape, "
                "strides or storage offset no longer match the allocation, so "
                "the reservation no longer refers to the same axis. This "
                "happens after an in-place change (t_(), transpose_(), "
                "squeeze_(), as_strided_()) and on a view that changed the "
                "geometry (a slice, a reshape). current shape=",
                self.sizes(), ", shape at allocation=",
                c10::IntArrayRef(self_impl->dma_sizes));
    // Scope today: at most one entry, so this loop runs once; the guard is
    // already written per-dim so a later second entry needs no changes here.
    for (const auto& [rdim, info] : self_impl->reserved_dims) {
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
    self_impl->dma_sizes = size_int.vec();
    self_impl->dma_strides = self_impl->strides().vec();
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
  self_impl->dma_sizes = size_int.vec();
  self_impl->dma_strides = self_impl->strides().vec();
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
  // Map torch dtype to deeptools::DataFormats for the value->pattern
  // conversion, which flex::createFillAsyncParams performs internally.
  deeptools::DataFormats dtype = get_device_dtype(scalar_type);

  // flex::createFillAsyncParams has no value->pattern conversion for the fp8
  // formats. Zero is the all-zero bit pattern in every format, and the fill
  // writes raw bytes, so a zero fill of fp8 storage can use any supported
  // format. A nonzero fp8 value would need an fp8 encoding, which we do not
  // have, so reject it here instead of failing inside the runtime.
  if (dtype == deeptools::DataFormats::SEN143_FP8 ||
      dtype == deeptools::DataFormats::SEN152_FP8) {
    TORCH_CHECK(value == 0.0,
                "fill_ of a float8 Spyre tensor is only supported with the "
                "value 0 (the device fill has no fp8 pattern); got ",
                value);
    dtype = deeptools::DataFormats::SEN169_FP16;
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

// Fill every copy of a per-core or per-HBM-group replica, so the copies stay
// equal. Only whole replicated tensors may be filled.
void fill_replicated(const at::Tensor& replicated, double value) {
  const ReplicatedStorageInfo& info = *replication_of(replicated);
  TORCH_CHECK(
      replicated.storage_offset() == 0 && replicated.is_contiguous() &&
          replicated.sizes().equals(c10::IntArrayRef(info.global_shape)) &&
          replicated.scalar_type() == info.dtype,
      "per-core and per-HBM-group replicas only support whole-tensor "
      "fills (got ",
      replicated.sizes(), " ", replicated.scalar_type(), " at storage offset ",
      replicated.storage_offset(), " of ", info.global_shape, " ", info.dtype,
      ")");
  for (int64_t k = 0; k < static_cast<int64_t>(info.num_copies); ++k) {
    at::Tensor copy = spyre_replica_view(replicated, k);
    launch_device_fill(get_composite_address(copy), value, copy.scalar_type());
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
  if (spyre_is_localized_replica(self)) {
    fill_replicated(self, value);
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
  // (unified) Spyre source leaves the result's spyre_layout and DMA
  // metadata describing the RESULT's old shape, so the source's bytes
  // would be read through the wrong layout whenever the two differ
  // (PR #6866 review). A sharded source already rebuilt them in
  // spyre_set_storage's sharded branch; take them from the source here.
  // (A non-Spyre source never reaches this point: core PyTorch rejects
  // set_ across devices -- "the devices must match" -- before the
  // PrivateUse1 kernel runs.)
  out_impl->spyre_layout = src_impl->spyre_layout;
  out_impl->dma_sizes = src_impl->dma_sizes;
  out_impl->dma_strides = src_impl->dma_strides;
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
