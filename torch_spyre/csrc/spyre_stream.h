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
#include <c10/core/Stream.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "job_plan.h"
#include "module.h"
#include "spyre_error.h"
#include "spyre_kernel.h"

namespace spyre {

class SpyreStream {
 private:
  c10::Stream stream_;

 public:
  explicit SpyreStream(c10::Stream stream);
  SpyreStream();

  // Stream properties
  c10::StreamId id() const;
  c10::Device device() const;
  int priority() const;

  // Synchronization
  bool query() const;        // Check if work completed
  void synchronize() const;  // Block until work done

  // With stage_pageable_h2d, a pageable H2D source is safe to modify as soon
  // as this returns, as for a CUDA non-blocking copy. A pinned source is still
  // read by the DMA after return.
  void copyAsync(const at::Tensor& src, const at::Tensor& dst,
                 bool stage_pageable_h2d = false) const;
  void copyProgramAsync(void* prog_cpu_ptr,
                        const flex::CompositeAddress* device_address) const;
  // DMAs the device bytes of `range` into `host`, which holds at least
  // range.total_size() bytes, without a data conversion. Asynchronous: `host`
  // must stay valid until the stream is synchronized.
  void copyRawToHost(void* host, const flex::CompositeAddress& range) const;

  // Launch with a payload bound once (SymbolicArgPayload); the launch shares
  // ownership of it. Must not be null.
  void launch(const JobPlan& plan, const std::vector<at::Tensor>& args,
              const SymbolicArgPayloadPtr& symbolic_args) const;
  // Unbound form: binds the vector for this launch only, then forwards.
  void launch(const JobPlan& plan, const std::vector<at::Tensor>& args,
              std::vector<SymbolicArg> symbolic_args = {}) const;

  // Typed flex operation launches. These are the single chokepoint through
  // which torch-spyre submits work to the underlying flex stream; the raw
  // flex::RuntimeStream handle never escapes SpyreStream.
  void launchH2D(flex::DmaParams* params) const;
  void launchD2H(flex::DmaParams* params) const;
  void launchCompute(flex::ComputeParams* params) const;
  void launchHostCallback(flex::HostCallbackParams* params) const;
  // Device-side MEMORY_FILL DMA. Routes through the typed
  // flex::RuntimeStream::launchOperation(FillAsyncParams*) wrapper, which
  // performs the value->pattern conversion internally.
  void launchFillAsync(flex::FillAsyncParams* params) const;
  void launchCopyRaw(flex::CopyRawParams* params) const;
  // Host-side compute for deeptools host compute calls.
  flex::HostComputeBuffer* launchHostCompute(flex::HostComputeParams*) const;

  // Conversions
  c10::Stream unwrap() const;

  // Returns the error state of this stream without exposing the underlying
  // flex::RuntimeStream handle to callers.
  SpyreStreamError getError() const;

 private:
  flex::RuntimeStream* resolveRuntimeHandle() const;
  void copyAsyncImpl(void* cpu_ptr, size_t host_capacity,
                     const flex::CompositeAddress* device_address,
                     const DataConversionInfo* dci, bool host2device,
                     std::shared_ptr<void> host_lifetime = nullptr) const;
};

/**
 * Get a stream from the global stream pool.
 * Streams are allocated round-robin from a pool maintained by torch-spyre.
 *
 * @param device Device to allocate stream on (default: current device)
 * @param priority Stream priority: 0 (normal) or -1 (high)
 * @return A SpyreStream from the pool
 */
SpyreStream getStreamFromPool(
    c10::Device device = c10::Device(c10::DeviceType::PrivateUse1, -1),
    int priority = 0);

/**
 * Get the default stream for a device.
 * The default stream is stream ID 0 and is always available.
 *
 * @param device Device to get default stream for
 * @return The default SpyreStream (stream ID 0)
 */
SpyreStream getDefaultStream(
    c10::Device device = c10::Device(c10::DeviceType::PrivateUse1, -1));

/**
 * Get a host compute stream for a device (round-robin).
 * Host compute streams are IDs kHostComputeStreamStartPerDevice and up; the
 * count is set by TORCH_SPYRE_NUM_HOST_COMPUTE_STREAMS.
 *
 * @param device Device to get a host compute stream for
 * @return The next host compute SpyreStream in round-robin order
 */
SpyreStream getHostComputeStream(
    c10::Device device = c10::Device(c10::DeviceType::PrivateUse1, -1));

/**
 * Get a specific host compute stream by stream ID.
 *
 * @param id Stream ID of the host compute stream
 * @param device Device the stream belongs to
 * @return The host compute SpyreStream with the given ID
 */
SpyreStream getHostComputeStreamById(
    c10::StreamId id,
    c10::Device device = c10::Device(c10::DeviceType::PrivateUse1, -1));

/**
 * Get the Flex-level default stream for a device.
 * The default stream is stream ID 0 and is always available.
 *
 * @param device Device to get default stream for
 * @return The default Flex RuntimeStream (stream ID 0)
 */
flex::RuntimeStream* getDefaultStreamRuntimeHandle(
    c10::Device device = c10::Device(c10::DeviceType::PrivateUse1, -1));

/**
 * Get the current stream for a device (thread-local).
 * Each thread maintains its own current stream per device.
 *
 * @param device Device to get current stream for
 * @return The current SpyreStream for this thread
 */
SpyreStream getCurrentStream(
    c10::Device device = c10::Device(c10::DeviceType::PrivateUse1, -1));

/**
 * Set the current stream for a device (thread-local).
 *
 * @param stream Stream to set as current
 * @return The previous current stream
 */
SpyreStream setCurrentStream(SpyreStream stream);

void synchronizeDevice(c10::optional<c10::Device> device);

}  // namespace spyre
