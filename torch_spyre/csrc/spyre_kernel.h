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

#include <ATen/core/Tensor.h>
#include <c10/core/Allocator.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <ostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "job_plan.h"

using json = nlohmann::json;

namespace spyre {

class SpyreStream;

// Launch a JobPlan on an explicit stream. The whole plan is submitted to this
// single stream, preserving cross-step ordering.
void launchJobPlan(const JobPlan& job_plan, const std::vector<at::Tensor>& args,
                   const SpyreStream& stream,
                   std::vector<SymbolicArg> symbolic_args = {});

// Launch a JobPlan on the calling thread's current stream. The current stream
// is resolved exactly once here, at the public boundary, then threaded
// explicitly into the launch path.
void launchJobPlan(const JobPlan& job_plan, const std::vector<at::Tensor>& args,
                   std::vector<SymbolicArg> symbolic_args = {});

// The same two entry points with a payload bound once (SymbolicArgPayload),
// shared with the launch; the per-launch path of SpyreSDSCKernelRunner.
void launchJobPlan(const JobPlan& job_plan, const std::vector<at::Tensor>& args,
                   const SpyreStream& stream,
                   const SymbolicArgPayloadPtr& symbolic_args);
void launchJobPlan(const JobPlan& job_plan, const std::vector<at::Tensor>& args,
                   const SymbolicArgPayloadPtr& symbolic_args);

}  // namespace spyre
