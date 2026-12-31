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

#include "job_plan.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "logging.h"
#include "spyre_allocator.h"
#include "spyre_composite_address.h"
#include "spyre_mem.h"
#include "spyre_pinned_allocator.h"
#include "spyre_stream.h"

namespace spyre {

namespace {

struct CorrectionUploadCounters {
  std::atomic<uint64_t> launches{0};
  std::atomic<uint64_t> prefixed{0};
  std::atomic<uint64_t> bytes_full{0};
  std::atomic<uint64_t> bytes_sent{0};
};

CorrectionUploadCounters& correction_upload_counters() {
  static CorrectionUploadCounters counters;
  return counters;
}

}  // namespace

CorrectionUploadStats correction_upload_stats() {
  const CorrectionUploadCounters& counters = correction_upload_counters();
  CorrectionUploadStats stats;
  stats.launches = counters.launches.load();
  stats.prefixed = counters.prefixed.load();
  stats.bytes_full = counters.bytes_full.load();
  stats.bytes_sent = counters.bytes_sent.load();
  return stats;
}

void JobPlanStepH2D::construct(LaunchContext&,
                               const SpyreStream& stream) const {
  auto* params =
      flex::createDmaParams(host_address_, device_address_.total_size(),
                            /*to_device=*/true, &device_address_);
  params->pipeline_barrier = pipeline_barrier_;
  // The DMA reads host_buffer_ after this returns; the callback's reference
  // keeps the buffer alive until the transfer completes, even if the JobPlan
  // is destroyed first.
  params->callback = [host_buffer = host_buffer_](
                         void*, const flex::FlexCallbackMetadata*) {};
  stream.launchH2D(params);
  flex::destroyDmaParams(params);
}

void JobPlanStepH2D::write(std::ostream& os) const {
  os << "  H2D (Host-to-Device)\n";
  os << "    Host address: " << host_address_ << "\n";
  os << "    Device CompositeAddress: " << device_address_ << "\n";
  os << "    Pipeline barrier: " << (pipeline_barrier_ ? "enabled" : "disabled")
     << "\n";
}

void JobPlanStepD2H::construct(LaunchContext& ctx,
                               const SpyreStream& stream) const {
  if (std::holds_alternative<flex::CompositeAddress>(device_address_)) {
    const auto& device_address =
        std::get<flex::CompositeAddress>(device_address_);
    auto* params =
        flex::createDmaParams(host_address_, device_address.total_size(),
                              /*to_device=*/false, &device_address);
    params->pipeline_barrier = pipeline_barrier_;
    // The DMA writes host_buffer_ after this returns; keep it alive until the
    // transfer completes (see JobPlanStepH2D::construct).
    params->callback = [host_buffer = host_buffer_](
                           void*, const flex::FlexCallbackMetadata*) {};
    stream.launchD2H(params);
    flex::destroyDmaParams(params);
  } else {
    const uint64_t device_ptr = std::get<Dmva>(device_address_).value;
    const auto [segment_id, segment_offset, segment_type] =
        flex::decodeDevicePointer(device_ptr);
    TORCH_CHECK(segment_id < ctx.inputs_outputs.size(),
                "D2H tensor-segment lookup out of range: segment ", segment_id,
                " but only ", ctx.inputs_outputs.size(),
                " launch args were provided");
    const auto& tensor = ctx.inputs_outputs.at(segment_id);
    const auto& tensor_address = *get_composite_address(tensor);
    TORCH_CHECK(tensor_address.chunks().size() == 1,
                "Tensor address must have 1 chunk");
    const auto& base_chunk = tensor_address.chunks()[0];
    TORCH_CHECK(segment_offset + size_ <= tensor_address.total_size(),
                "D2H transfer out of bounds: offset ", segment_offset,
                " + size ", size_, " exceeds tensor allocation size ",
                tensor_address.total_size());
    flex::LogicalAddress offset_addr(base_chunk.addr.region_id,
                                     base_chunk.addr.offset + segment_offset);
    flex::Chunk offset_chunk(offset_addr, size_, base_chunk.domain_id);

    // Create shared_ptr to manage lifetime - will be kept alive by callback
    auto device_address =
        std::make_shared<flex::CompositeAddress>(offset_chunk);

    auto* params =
        flex::createDmaParams(host_address_, device_address->total_size(),
                              /*to_device=*/false, device_address.get());
    params->pipeline_barrier = pipeline_barrier_;
    // Both the device address and the host buffer the DMA writes must outlive
    // the transfer, which completes after this returns.
    params->callback = [device_address, host_buffer = host_buffer_](
                           void*, const flex::FlexCallbackMetadata*) {};
    stream.launchD2H(params);
    flex::destroyDmaParams(params);
  }
}

void JobPlanStepD2H::write(std::ostream& os) const {
  os << "  D2H (Device-to-Host)\n";
  if (std::holds_alternative<flex::CompositeAddress>(device_address_)) {
    os << "    Device CompositeAddress: "
       << std::get<flex::CompositeAddress>(device_address_) << "\n";
  } else {
    os << "    Device dmva: " << std::get<Dmva>(device_address_).value << "\n";
  }
  os << "    Host address: " << host_address_ << "\n";
  os << "    Pipeline barrier: " << (pipeline_barrier_ ? "enabled" : "disabled")
     << "\n";
}

void JobPlanStepCompute::construct(LaunchContext& ctx,
                                   const SpyreStream& stream) const {
  std::vector<const flex::CompositeAddress*> tensor_allocs;
  if (bind_io_addresses_) {
    for (auto& tensor : ctx.inputs_outputs) {
      tensor_allocs.push_back(get_composite_address(tensor));
    }
  }
  // Bind the job's per-launch dynamic region, if it has one. Every Compute step
  // in the plan shares the same region and each captures the allocation in its
  // completion callback, so the region outlives the last compute op to finish
  // and no step has to know whether it is the last. This is safe because all
  // Compute steps are Dev-role: per-stream FIFO serializes them, so two are
  // never live in the region at once.
  const flex::CompositeAddress* dynamic_address = nullptr;
  if (ctx.dynamic_alloc) {
    dynamic_address =
        &(static_cast<SharedOwnerCtx*>(ctx.dynamic_alloc->get_context())
              ->composite_addr);
  }

  std::unique_ptr<flex::ComputeParams, decltype(&flex::destroyComputeParams)>
      params(flex::createComputeParams(
                 &program_address_, std::move(tensor_allocs), name_,
                 bootstrap_offset_, {}, /*op_name=*/"", dynamic_address),
             flex::destroyComputeParams);
  params->correction_preparation = std::move(ctx.correction_preparation);
  ctx.correction_preparation.reset();
  params->pipeline_barrier = pipeline_barrier_;
  if (ctx.dynamic_alloc) {
    // Keeps the allocation alive until flex runs the completion callback for
    // this op.
    params->callback = [alloc = ctx.dynamic_alloc](
                           void*, const flex::FlexCallbackMetadata*) {};
  }
  stream.launchCompute(params.get());
  if (params->correction_preparation) {
    auto& counters = correction_upload_counters();
    for (const auto& producer : params->correction_preparation->producers) {
      ++counters.launches;
      counters.bytes_full += producer.correction_size;
      counters.bytes_sent += producer.uploaded_size;
      if (producer.uploaded_size < producer.correction_size)
        ++counters.prefixed;
    }
  }
}

void JobPlanStepCompute::write(std::ostream& os) const {
  os << "  Device Compute\n";
  os << "    Name: " << (name_.empty() ? "(unnamed)" : name_) << "\n";
  os << "    Program CompositeAddress: " << program_address_ << "\n";
  os << "    Bind I/O addresses: " << (bind_io_addresses_ ? "yes" : "no")
     << "\n";
  os << "    Pipeline barrier: " << (pipeline_barrier_ ? "enabled" : "disabled")
     << "\n";
}

std::vector<flex::HostComputeArg> JobPlanStepHostCompute::resolveSymbolicArgs(
    const std::vector<at::Tensor>& tensors,
    const std::vector<SymbolicArg>& symbolic_args) {
  std::vector<flex::HostComputeArg> resolved(symbolic_args.size());
  for (size_t i = 0; i < symbolic_args.size(); ++i) {
    const SymbolicArg& arg = symbolic_args[i];
    TORCH_CHECK(arg.tensor_id >= 0 &&
                    static_cast<size_t>(arg.tensor_id) < tensors.size(),
                "symbolic_args tensor_id out of range");
    switch (arg.kind) {
      case SymbolicArgKind::kAddress:
        resolved[i] = get_composite_address(tensors[arg.tensor_id]);
        break;
      case SymbolicArgKind::kShardAddress:
        // dim_index = core (= shard), value = expected per-shard bytes,
        // num_shards = expected shard count; all checked against the tensor.
        resolved[i] = static_cast<int64_t>(shard_device_address(
            tensors[arg.tensor_id], arg.dim_index, arg.num_shards, arg.value));
        break;
      case SymbolicArgKind::kDimension: {
        // A varying dimension behind a symbolic loop bound. The bundle
        // declares it as
        //   !sdscbundle.input_arg<index, granularity=G, max_value=M>
        // and the trip count is derived from it at dispatch, so the value
        // bound here is the ONLY place the runtime size enters the program.
        // Nothing in the program body is rewritten for it, which is the whole
        // point: an address or stride derived from this size would instead
        // have to be recomputed on every dispatch.
        //
        // size(), i.e. the LOGICAL size. Under a max-strided reservation the
        // allocation is deliberately larger, and it is the logical size that
        // varies per call and that the trip count must track.
        const at::Tensor& tensor = tensors[arg.tensor_id];
        TORCH_CHECK(arg.dim_index >= 0 && arg.dim_index < tensor.dim(),
                    "symbolic_args dim_index ", arg.dim_index,
                    " is out of range for the rank-", tensor.dim(),
                    " tensor at inputs_outputs[", arg.tensor_id, "]");
        const int64_t size = tensor.size(arg.dim_index);
        if (arg.granularity > 0 && arg.max_value > 0) {
          // The declaration's contract (#5179), the bundle's loop was built
          // for exactly it. The torch._check lines inside the trace and the
          // checks at the declaring transfer enforce it first; this is the
          // backstop for a path that reaches the launch without them. The
          // lower bound matters on its own: the backend clamps the trip count
          // only from above and its first slot always runs, so a size of 0
          // would pass a divisibility check alone and execute one tile.
          TORCH_CHECK(size >= arg.granularity && size <= arg.max_value &&
                          size % arg.granularity == 0,
                      "symbolic_args kDimension: size ", size,
                      " of inputs_outputs[", arg.tensor_id, "] along dim ",
                      arg.dim_index,
                      " is outside the declared contract, a positive multiple "
                      "of the granularity ",
                      arg.granularity, " up to the maximum ", arg.max_value);
        }
        resolved[i] = size;
        break;
      }
      default:
        TORCH_CHECK(false, "Unknown SymbolicArgKind value: ",
                    static_cast<int32_t>(arg.kind));
    }
  }
  return resolved;
}

std::pair<uint64_t, uint64_t> JobPlanStepHostCompute::destinationKey() const {
  TORCH_CHECK(!device_address_.chunks().empty(),
              "HostCompute destination allocation has no chunks");
  const auto& chunk = device_address_.chunks().front();
  return {chunk.addr.region_id, chunk.addr.offset};
}

void JobPlanStepHostCompute::validateDestination() const {
  TORCH_CHECK(correction_size_ == device_address_.total_size(),
              "HostCompute correction size ", correction_size_,
              " does not match its destination allocation size ",
              device_address_.total_size());
}

bool JobPlanStepHostCompute::loopCorrectionPrefix(const LaunchContext& ctx,
                                                  size_t* bytes) const {
  // TODO(#3629): re-measure this cut against arena-backed full uploads;
  // the prefix path still copies into a separate pinned staging buffer.
  if (!prefix_candidate_) {
    return false;
  }
  // The loop dimension's slot and maximum live on the SymbolicArg, which
  // arrives with the launch, so this lookup is the part of the gate that stays
  // on the launch path. Exactly one loop dimension argument. Loops nested over
  // that one dimension share it, and their copies are laid out per outer
  // iteration, so the first n copies hold every inner copy those iterations
  // run. Two different dimensions multiply the slots in an order this step
  // does not know, so they stay whole.
  //
  // A loop the backend keeps around the dimension's loops would put its own
  // trips outermost in this correction, and the first n copies would then be
  // the wrong ones. The metadata does not carry the loop levels, and which
  // loops the backend keeps is its own choice, so the compiler marks the
  // argument only when no loop at all encloses the dimension's loops
  // (outermost_loop), and an argument without the mark stays whole.
  int dimensions = 0;
  size_t slot = 0;
  int64_t count = 0;
  int64_t max_count = 0;
  for (size_t i = 0; i < ctx.symbolic_args.size(); ++i) {
    const SymbolicArg& arg = ctx.symbolic_args[i];
    if (arg.kind != SymbolicArgKind::kDimension) {
      continue;
    }
    ++dimensions;
    slot = i;
    if (!arg.outermost_loop) {
      return false;
    }
    if (arg.granularity <= 0 || arg.max_value <= 0 || arg.tensor_id < 0 ||
        static_cast<size_t>(arg.tensor_id) >= ctx.inputs_outputs.size()) {
      return false;
    }
    const at::Tensor& tensor = ctx.inputs_outputs[arg.tensor_id];
    if (arg.dim_index < 0 || arg.dim_index >= tensor.dim()) {
      return false;
    }
    // The trip count the device derives, MIN(DIV_CEIL(dim, G), N).
    // resolveSymbolicArgs has refused a size off the granularity for this
    // launch, so this equals dim / G. Using the device's own formula keeps the
    // two from drifting: an upload that rounded down while the device rounded
    // up would leave the last trip reading a copy this launch did not send.
    max_count = arg.max_value / arg.granularity;
    count = std::min(
        (tensor.size(arg.dim_index) + arg.granularity - 1) / arg.granularity,
        max_count);
  }
  if (dimensions != 1 || count <= 0 || max_count <= 0) {
    return false;
  }
  // This check carries the gate. The loop's own correction is the step whose
  // definitions read the loop dimension input, because the trip count
  // MIN(DIV_CEIL(dim, G), N) is derived from it, and a kernel's other
  // correction steps never read it. The layout checks below cannot stand
  // alone: at a maximum of 32 any blob whose body is a multiple of 4 KiB
  // divides into stick-aligned copies, a static correction included.
  if (slot >= reads_input_.size() || !reads_input_[slot]) {
    return false;
  }
  // One stick-aligned copy per candidate iteration behind the table, whose
  // own alignment was checked at construction. Any other layout stays whole.
  //
  // The bytes past copy n stay as an earlier launch left them, or as the
  // region was before the kernel's first launch. The device reads a fixed
  // window from each copy's start, and the entries past a copy's own flits go
  // to dummy addresses by construction, so those bytes never reach the
  // program. That is backend-internal: an explicit marker on the Hcm (slot
  // count and bytes per slot) would replace this inference. The backend-side
  // follow-up on this correction's launch cost is DeepTools issue 5016.
  const size_t copies = static_cast<size_t>(max_count);
  if (copies_bytes_ % copies != 0) {
    return false;
  }
  const size_t stride = copies_bytes_ / copies;
  if (stride == 0 || stride % kStickBytes != 0) {
    return false;
  }
  *bytes = address_table_bytes_ + static_cast<size_t>(count) * stride;
  return true;
}

bool JobPlanStepHostCompute::uploadPrefix(const SpyreStream& stream,
                                          const flex::HostComputeBuffer& buffer,
                                          size_t bytes) const {
  // The gate admits a one-chunk destination only (the constructor), so this
  // cannot fail for a step that passed it.
  TORCH_INTERNAL_ASSERT(device_address_.chunks().size() == 1,
                        "a prefix upload needs a one-chunk correction region, "
                        "got ",
                        device_address_.chunks().size());
  // The prefix is sized from the step's correction size, the copy reads the
  // host compute's buffer: both must hold it, in every build.
  TORCH_CHECK(bytes <= buffer.size() && bytes <= device_address_.total_size(),
              "correction prefix of ", bytes,
              " bytes exceeds the host buffer (", buffer.size(),
              " bytes) or the device region (", device_address_.total_size(),
              " bytes)");
  auto* allocator =
      static_cast<SpyrePinnedAllocator*>(GetSpyrePinnedAllocator());
  // A backend with no pinned staging cache (the mock device), or a cache that
  // cannot give a buffer now, keeps the whole upload, as the tensor copy path
  // falls back to its unstaged path in the same case.
  c10::DataPtr staging;
  try {
    staging = allocator->allocate(bytes);
  }
  catch (const std::exception& error) {
    TORCH_WARN_ONCE("Spyre correction upload: no pinned staging buffer (",
                    error.what(), "); uploading the whole correction instead.");
    return false;
  }
  std::memcpy(staging.get(), buffer.data(), bytes);
  PinnedAllocation pinned = allocator->retain(staging.get());
  TORCH_CHECK(pinned, "the pinned staging buffer is not registered");

  // flex sizes a DMA from the address it is given, so the destination is a
  // prefix-sized view of the region. As in the tensor copy path, the
  // allocation state rides along as the host lifetime so the bytes outlive
  // the transfer. The address rides with it, so it stays valid for as long
  // as the transfer may refer to it.
  const auto& region = device_address_.chunks()[0];
  struct Lifetime {
    std::shared_ptr<PinnedAllocationState> owner;
    flex::CompositeAddress address;
  };
  auto lifetime = std::make_shared<Lifetime>(
      Lifetime{pinned.owner, flex::CompositeAddress(flex::Chunk(
                                 region.addr, bytes, region.domain_id))});
  auto* dma_params = flex::createDmaParamsWithPinnedBuffer(
      pinned.buffer, pinned.offset, /*host_capacity=*/bytes, bytes,
      /*to_device=*/true, &lifetime->address,
      /*dci=*/nullptr, /*use_compute_pipeline=*/false,
      /*pipeline_barrier=*/pipeline_barrier_, /*skip_hazard=*/false,
      std::static_pointer_cast<void>(lifetime));
  // The transfer and its lifetime hold the staging buffer from here on.
  pinned = PinnedAllocation{};
  try {
    stream.launchH2D(dma_params);
  }
  catch (...) {
    flex::destroyDmaParams(dma_params);
    throw;
  }
  flex::destroyDmaParams(dma_params);
  return true;
}

flex::CorrectionProducer JobPlanStepHostCompute::describeCorrection(
    const LaunchContext& ctx) const {
  validateDestination();
  std::vector<flex::HostComputeArg> args;
  bool symbolic = false;

  // Cases 1 and 2 need no address args, input_buffer_ and ishape_ carry
  // the distinction into HostComputeParams directly.
  if (input_buffer_ == nullptr && !(ishape_.size() == 1 && ishape_[0] == 0)) {
    if (!ctx.symbolic_args.empty()) {
      // Case 3a: typed symbolic args — delegate to resolveSymbolicArgs.
      args = resolveSymbolicArgs(ctx.inputs_outputs, ctx.symbolic_args);
      symbolic = true;
    } else {
      // Case 3b: legacy: one Address arg per context tensor in order.
      for (const auto& tensor : ctx.inputs_outputs) {
        args.push_back(get_composite_address(tensor));
      }
    }
  }

  flex::CorrectionProducer producer;
  producer.handle = handle_;
  producer.args = std::move(args);
  producer.input_buffer = input_buffer_;
  producer.correction_size = correction_size_;
  producer.device_address = std::make_shared<flex::CompositeAddress>(
      device_address_.clone_non_owning());
  producer.owners.push_back(ctx.correction_owners);
  size_t prefix = correction_size_;
  if (symbolic && loopCorrectionPrefix(ctx, &prefix) &&
      prefix < correction_size_) {
    producer.prefix_upload_size = prefix;
  }
  return producer;
}

void JobPlanStepHostCompute::construct(LaunchContext& ctx,
                                       const SpyreStream& stream) const {
  if (ctx.correction_preparation) {
    ctx.correction_preparation->producers.push_back(describeCorrection(ctx));
    return;
  }
  auto producer = describeCorrection(ctx);

  std::unique_ptr<flex::HostComputeParams,
                  decltype(&flex::destroyHostComputeParams)>
      params(flex::createHostComputeParams(handle_.get(), correction_size_,
                                           input_buffer_,
                                           std::move(producer.args)),
             flex::destroyHostComputeParams);

  // Flex RuntimeStream::launchOperation(const HostComputeParams*) resolves
  // arguments and calls deeptools::processComputeOnHostCommand[Fast] inline
  // before returning this fully written buffer. This is not queued work on
  // S_prep: caller ordering makes the bytes ready before S_dev receives the
  // consuming ComputeParams, regardless of whether hazard tracking is enabled.
  // The buffer owns its lease, so the storage stays valid until the upload or
  // compute that reads it has finished.
  std::shared_ptr<flex::HostComputeBuffer> host_buffer(
      stream.launchHostCompute(params.get()), flex::destroyHostComputeBuffer);

  // A symbolic loop's correction holds one slot per candidate iteration and
  // the device reads slot k at iteration k only, so the upload stops after the
  // slots this launch runs. The host compute above still fills every slot.
  CorrectionUploadCounters& counters = correction_upload_counters();
  counters.launches++;
  counters.bytes_full += host_buffer->size();
  // A launch at the maximum runs every copy, so it takes the whole path
  // below. So does a correction the stream batches with its compute launch:
  // the cut was measured against a separate upload only, and a batched
  // correction keeps the path it has.
  size_t upload_bytes = host_buffer->size();
  bool cut = producer.prefix_upload_size.has_value();
  if (cut) upload_bytes = *producer.prefix_upload_size;
  if (cut) {
    cut = uploadPrefix(stream, *host_buffer, upload_bytes);
  }
  if (!cut) {
    upload_bytes = host_buffer->size();
  }
  counters.bytes_sent += upload_bytes;
  SPYRE_RUNTIME_DEBUG() << "correction upload " << (cut ? "prefix " : "whole ")
                        << upload_bytes << " of " << host_buffer->size()
                        << " bytes";
  if (cut) {
    counters.prefixed++;
    return;
  }

  // The upload is separate from the HostCompute. It carries the buffer as its
  // owner and transfers exactly correction_size_ bytes.
  std::unique_ptr<flex::DmaParams, decltype(&flex::destroyDmaParams)>
      dma_params(flex::createDmaParams(host_buffer->data(), host_buffer->size(),
                                       true, &device_address_, nullptr, nullptr,
                                       /*use_compute_pipeline=*/false,
                                       pipeline_barrier_, false, std::nullopt,
                                       host_buffer),
                 flex::destroyDmaParams);
  stream.launchH2D(dma_params.get());
}

void JobPlanStepHostCompute::write(std::ostream& os) const {
  os << "  Host Compute\n";
  os << "    Correction size: " << correction_size_ << " bytes\n";
  os << "    Device address: " << device_address_ << "\n";
  os << "    Pipeline barrier: " << (pipeline_barrier_ ? "enabled" : "disabled")
     << "\n";
}

std::ostream& operator<<(std::ostream& os, const JobPlan& plan) {
  os << "============ JobPlan =============\n";
  os << "Total steps: " << plan.steps.size() << "\n";

  // Job allocation
  size_t addr_idx = 0;
  for (const auto& addr : plan.job_allocation) {
    if (addr_idx == 0) {
      os << "Static job allocation: " << addr << "\n";
    } else {
      os << "Program " << addr_idx - 1 << ": " << addr << "\n";
    }
    ++addr_idx;
  }

  // The dynamic region has no CompositeAddress to print here: it is allocated
  // per launch in SpyreStream::launch(), so only its size is known at this
  // point.
  os << "Dynamic size: " << plan.dynamic_size << " bytes\n";

  // Expected input shapes
  if (!plan.expected_input_shapes.empty()) {
    os << "Expected input shapes (" << plan.expected_input_shapes.size()
       << " tensors):\n";
    for (size_t i = 0; i < plan.expected_input_shapes.size(); ++i) {
      os << "  Input " << i << ": [";
      for (size_t j = 0; j < plan.expected_input_shapes[i].size(); ++j) {
        if (j > 0) os << ", ";
        os << plan.expected_input_shapes[i][j];
      }
      os << "]\n";
    }
  }

  // Pinned buffers
  os << "Pinned buffers: " << plan.pinned_buffers.size() << "\n";
  for (size_t i = 0; i < plan.pinned_buffers.size(); ++i) {
    const auto& buf = plan.pinned_buffers[i];
    os << "  Buffer " << i << ": ptr=" << buf->data()
       << ", size=" << buf->size() << " bytes\n";
  }

  // Detailed step information
  os << "\nDetailed Steps:\n";
  for (size_t i = 0; i < plan.steps.size(); ++i) {
    os << "Step " << i << ": ";
    os << *plan.steps[i];
  }

  os << "==================================\n";
  return os;
}

StepKind classifyStep(const JobPlanStep& step) {
  if (dynamic_cast<const JobPlanStepHostCompute*>(&step)) {
    return StepKind::HostCompute;
  }
  if (dynamic_cast<const JobPlanStepH2D*>(&step)) {
    return StepKind::H2D;
  }
  if (dynamic_cast<const JobPlanStepD2H*>(&step)) {
    return StepKind::D2H;
  }
  if (dynamic_cast<const JobPlanStepCompute*>(&step)) {
    return StepKind::Compute;
  }
  return StepKind::Unknown;
}

const char* stepKindName(StepKind kind) {
  switch (kind) {
    case StepKind::HostCompute:
      return "HostCompute";
    case StepKind::H2D:
      return "H2D";
    case StepKind::D2H:
      return "D2H";
    case StepKind::Compute:
      return "Compute";
    case StepKind::Unknown:
    default:
      return "Unknown";
  }
}

StepKind stepKindFromName(const std::string& name) {
  if (name == "HostCompute") return StepKind::HostCompute;
  if (name == "H2D") return StepKind::H2D;
  if (name == "D2H") return StepKind::D2H;
  if (name == "Compute") return StepKind::Compute;
  if (name == "Unknown") return StepKind::Unknown;
  TORCH_CHECK(false, "Unknown StepKind name: ", name);
}

StreamRole streamRoleFromName(const std::string& name) {
  if (name == "Prep") return StreamRole::Prep;
  if (name == "Dev") return StreamRole::Dev;
  TORCH_CHECK(false, "Unknown StreamRole name: ", name, " (expected Prep/Dev)");
}

std::string checkJobPlanStepOrdering(const std::vector<StepKind>& kinds,
                                     const std::vector<StreamRole>& roles) {
  if (kinds.size() != roles.size()) {
    return "kinds/roles length mismatch";
  }

  // Gate: only validate plans built as HostCompute-led (the two-stream
  // correction triple). A plan without a HostCompute is legacy single-stream
  // and stays valid (backward-compat with the pre-overlap path: pure
  // ComputeOnDevice, standalone D2H, tensor .to() moves).
  bool has_host_compute = false;
  for (StepKind k : kinds) {
    if (k == StepKind::HostCompute) {
      has_host_compute = true;
    }
  }
  if (!has_host_compute) {
    return "";
  }

  // Project into the two per-stream subsequences, preserving plan order.
  std::vector<StepKind> prep;
  std::vector<StepKind> dev;
  for (size_t i = 0; i < kinds.size(); ++i) {
    if (roles[i] == StreamRole::Prep) {
      prep.push_back(kinds[i]);
    } else {
      dev.push_back(kinds[i]);
    }
  }

  auto name_at = [](const std::vector<StepKind>& seq, size_t i) {
    return std::string(i < seq.size() ? stepKindName(seq[i]) : "<end>");
  };

  // The contract is ordering-only, not an exact triple: prepare can emit longer
  // plans (e.g. HostCompute -> H2D -> Compute -> D2H), which project to
  // S_prep = [HostCompute, H2D] and S_dev = [Compute, D2H]. What must hold is
  // the leading-producer guarantee: prep produces (HostCompute -> H2D) before
  // dev consumes (Compute). On the HAZARD path torch-spyre emits no cross-
  // stream event steps; flex derives the RAW/WAR edges from these subsequences.

  // S_prep must BEGIN with HostCompute -> H2D and carry only {HostCompute, H2D}
  // (the persistent host-compute stream; see StreamRole in job_plan.h).
  {
    if (prep.size() < 2 || prep[0] != StepKind::HostCompute ||
        prep[1] != StepKind::H2D) {
      return "S_prep ordering violation: prep stream must begin with "
             "HostCompute -> H2D, got " +
             name_at(prep, 0) + " -> " + name_at(prep, 1);
    }
    for (size_t i = 2; i < prep.size(); ++i) {
      if (prep[i] != StepKind::HostCompute && prep[i] != StepKind::H2D) {
        return "S_prep ordering violation: " + name_at(prep, i) +
               " is not permitted on the prep stream (prep carries only "
               "HostCompute / H2D)";
      }
    }
  }

  // S_dev must BEGIN with Compute (leading-producer guarantee) and carry only
  // {Compute, D2H} (the device stream; see StreamRole in job_plan.h). No
  // HostCompute/H2D.
  {
    if (dev.empty() || dev[0] != StepKind::Compute) {
      return "S_dev ordering violation: device stream must begin with Compute, "
             "got " +
             name_at(dev, 0);
    }
    for (size_t i = 1; i < dev.size(); ++i) {
      if (dev[i] != StepKind::Compute && dev[i] != StepKind::D2H) {
        return "S_dev ordering violation: " + name_at(dev, i) +
               " is not permitted on the device stream (dev carries only "
               "Compute / D2H)";
      }
    }
  }

  return "";
}

}  // namespace spyre
