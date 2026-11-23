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

#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "spyre_allocator.h"
#include "spyre_composite_address.h"
#include "spyre_mem.h"
#include "spyre_stream.h"

namespace spyre {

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
  params->program_corrections = std::move(ctx.program_corrections);
  params->pipeline_barrier = pipeline_barrier_;
  if (ctx.dynamic_alloc) {
    // Keeps the allocation alive until flex runs the completion callback for
    // this op.
    params->callback = [alloc = ctx.dynamic_alloc](
                           void*, const flex::FlexCallbackMetadata*) {};
  }
  stream.launchCompute(params.get());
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
  TORCH_CHECK(
      correction_size_ == device_address_.total_size(),
      "HostCompute correction size ", correction_size_,
      " does not match its destination allocation size ",
      device_address_.total_size());
}

void JobPlanStepHostCompute::construct(LaunchContext& ctx,
                                       const SpyreStream& stream) const {
  // Check the destination before reserving or producing anything.
  validateDestination();

  std::vector<flex::HostComputeArg> args;

  // Cases 1 and 2 need no address args, input_buffer_ and ishape_ carry
  // the distinction into HostComputeParams directly.
  if (input_buffer_ == nullptr && !(ishape_.size() == 1 && ishape_[0] == 0)) {
    if (!ctx.symbolic_args.empty()) {
      // Case 3a: typed symbolic args — delegate to resolveSymbolicArgs.
      args = resolveSymbolicArgs(ctx.inputs_outputs, ctx.symbolic_args);
    } else {
      // Case 3b: legacy: one Address arg per context tensor in order.
      for (const auto& tensor : ctx.inputs_outputs) {
        args.push_back(get_composite_address(tensor));
      }
    }
  }

  // Take the buffer admitted for the whole batch, or reserve one for this step.
  // Reserving here may wait for an earlier correction upload to finish, which
  // is safe because that upload was already submitted.
  std::shared_ptr<flex::ArenaLease> lease;
  if (ctx.correction_reservation) {
    lease = ctx.correction_reservation->claim(ctx.next_correction++);
    if (ctx.next_correction == ctx.correction_reservation->count()) {
      ctx.correction_reservation.reset();
    }
  } else {
    lease = stream.reserveCorrections({correction_size_})->claim(0);
  }

  std::unique_ptr<flex::HostComputeParams,
                  decltype(&flex::destroyHostComputeParams)>
      params(flex::createHostComputeParams(handle_.get(), correction_size_,
                                           input_buffer_, std::move(args)),
             flex::destroyHostComputeParams);
  params->reserved_lease = std::move(lease);

  // Flex RuntimeStream::launchOperation(const HostComputeParams*) resolves
  // arguments and calls deeptools::processComputeOnHostCommand[Fast] inline
  // before returning this fully written buffer. This is not queued work on
  // S_prep: caller ordering makes the bytes ready before S_dev receives the
  // consuming ComputeParams, regardless of whether hazard tracking is enabled.
  // The buffer owns its lease, so the storage stays valid until the upload or
  // compute that reads it has finished.
  std::shared_ptr<flex::HostComputeBuffer> host_buffer(
      stream.launchHostCompute(params.get()), flex::destroyHostComputeBuffer);

  if (ctx.batch_program_corrections) {
    ctx.program_corrections.push_back(
        {std::move(host_buffer), std::make_shared<flex::CompositeAddress>(
                                     device_address_.clone_non_owning())});
    return;
  }

  // The upload is separate from the HostCompute. It carries the buffer as its
  // owner and transfers exactly correction_size_ bytes.
  std::unique_ptr<flex::DmaParams, decltype(&flex::destroyDmaParams)>
      dma_params(flex::createDmaParamsForCorrection(
                     std::move(host_buffer), &device_address_,
                     /*use_compute_pipeline=*/false, pipeline_barrier_),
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
