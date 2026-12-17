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
 *
 * Portions derived from the libkineto AIU plugin, formerly at
 * libkineto/src/plugin/aiupti in https://github.com/pytorch/kineto
 * (last present at commit 44196e07; removed in pytorch/kineto#1366):
 *
 *     Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Those portions are licensed under the BSD 3-Clause License; see
 * LICENSE in that repository for the full license text.
 */

#include "AiuptiActivityApi.h"

#include <c10/util/Logging.h>

#include <cassert>
#include <chrono>
#include <cstdlib>
#include <flex/flex.hpp>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>

namespace KINETO_NAMESPACE {

constexpr size_t kBufSize(32 * 1024 * 1024);

AiuptiActivityApi& AiuptiActivityApi::singleton() {
  static AiuptiActivityApi instance;
  return instance;
}

void AiuptiActivityApi::pushCorrelationID(uint64_t id,
                                          CorrelationFlowType type) {
#ifdef HAS_AIUPTI
  flex::telemetry::PushExternalCorrelationId(id, type == User);
#endif
}

void AiuptiActivityApi::popCorrelationID(CorrelationFlowType type) {
#ifdef HAS_AIUPTI
  flex::telemetry::PopExternalCorrelationId(type == User);
#endif
}

static bool nextActivityRecord(uint8_t* buffer, size_t valid_size,
                               Pti_Activity*& record) {
#ifdef HAS_AIUPTI
  AIUpti_ResultTypes status =
      aiuptiActivityGetNextRecord(buffer, valid_size, &record);
  if (status != AIUpti_ResultTypes::AIUPTI_SUCCESS) {
    record = nullptr;
  }
#endif

  return record != nullptr;
}

void AiuptiActivityApi::setMaxBufferSize(int size) {
  maxAiuBufferCount_ = 1 + size / kBufSize;
}

void AiuptiActivityApi::bufferRequestedTrampoline(uint8_t** buffer,
                                                  size_t* size,
                                                  size_t* maxNumRecords) {
  singleton().bufferRequested(buffer, size, maxNumRecords);
}

void AiuptiActivityApi::bufferRequested(uint8_t** buffer, size_t* size,
                                        size_t* maxNumRecords) {
  std::lock_guard<std::mutex> guard(mutex_);
  if (allocatedAiuTraceBuffers_.size() >= maxAiuBufferCount_) {
    stopCollection = true;
    LOG(WARNING) << "Exceeded max AIU buffer count ("
                 << allocatedAiuTraceBuffers_.size() << " > "
                 << maxAiuBufferCount_ << ") - terminating tracing";
  }

  auto buf = std::make_unique<AiuptiActivityBuffer>(kBufSize);
  *buffer = buf->data();
  *size = kBufSize;

  allocatedAiuTraceBuffers_.emplace_back(*buffer, std::move(buf));

  *maxNumRecords = 0;
}

std::unique_ptr<AiuptiActivityBufferDeque>
AiuptiActivityApi::activityBuffers() {
  {
    std::lock_guard<std::mutex> guard(mutex_);

    // Unlike other backends, aiuptiFlushAllActivities flushes all pending
    // requests and triggers bufferCompleted, which transfers
    // allocatedAiuTraceBuffers_ to readyAiuTraceBuffers_. Therefore, we check
    // the readyAiuTraceBuffers_ deque here.
    if (!readyAiuTraceBuffers_ || readyAiuTraceBuffers_->empty()) {
      return nullptr;
    }
  }

#ifdef HAS_AIUPTI
  AIUPTI_CALL(aiuptiFlushAllActivities());
#endif

  std::lock_guard<std::mutex> guard(mutex_);
  return std::move(readyAiuTraceBuffers_);
}

#ifdef HAS_AIUPTI
int AiuptiActivityApi::processActivitiesForBuffer(
    uint8_t* buf, size_t validSize,
    std::function<void(const Pti_Activity*)> handler) {
  int count = 0;
  if (buf && validSize) {
    Pti_Activity* record{nullptr};
    while (nextActivityRecord(buf, validSize, record)) {
      handler(record);
      ++count;
    }
  }
  return count;
}
#endif

const std::pair<int, int> AiuptiActivityApi::processActivities(
    AiuptiActivityBufferDeque& buffers,
    std::function<void(const Pti_Activity*)> handler) {
  std::pair<int, int> res{0, 0};
#ifdef HAS_AIUPTI
  for (auto& pair : buffers) {
    auto& buf = pair.second;
    res.first += processActivitiesForBuffer(buf->data(), buf->size(), handler);
    res.second += buf->size();
  }
#endif
  return res;
}

void AiuptiActivityApi::clearActivities() {
  // TODO(mamaral): verify
  // {
  //   std::lock_guard<std::mutex> guard(mutex_);
  //   if (allocatedAiuTraceBuffers_.empty()) {
  //     std::cout << "###DEBUG::KINETO::API::clearActivities::"
  //                  "allocatedAiuTraceBuffers_.empty() "
  //               << std::endl;
  //     return;
  //   }
  // }
#ifdef HAS_AIUPTI
  AIUPTI_CALL(aiuptiFlushAllActivities());
#endif
  // TODO(mamaral): verify
  // std::lock_guard<std::mutex> guard(mutex_);
  // readyAiuTraceBuffers_ = nullptr;
}

#ifdef HAS_AIUPTI
void AiuptiActivityApi::bufferCompletedTrampoline(uint8_t* buffer, size_t size,
                                                  size_t validSize) {
  singleton().bufferCompleted(buffer, size, validSize);
}

void AiuptiActivityApi::bufferCompleted(uint8_t* buffer, size_t size,
                                        size_t validSize) {
  std::lock_guard<std::mutex> guard(mutex_);
  auto& it = allocatedAiuTraceBuffers_.front();

  if (it.first != buffer) {
    LOG(ERROR) << "bufferCompleted called with unknown buffer: "
               << reinterpret_cast<void*>(buffer);
    return;
  }

  if (!readyAiuTraceBuffers_) {
    readyAiuTraceBuffers_ = std::make_unique<AiuptiActivityBufferDeque>();
  }
  it.second->setSize(validSize);
  (*readyAiuTraceBuffers_).emplace_back(it.first, std::move(it.second));
  allocatedAiuTraceBuffers_.pop_front();

  // report any records dropped from the queue; to avoid unnecessary aiupti
  // API calls, we make it report only in verbose mode (it might not happen
  // often)
  if (VLOG_IS_ON(1)) {
    size_t dropped = 0;
    AIUPTI_CALL(aiuptiActivityGetNumDroppedRecords(&dropped));
    if (dropped != 0)
      LOG(WARNING) << "Dropped " << dropped << " activity records";
  }
}
#endif

#ifdef HAS_AIUPTI
// Metadata is optional context attached to runtime events. Failing to enable
// it (for example libaiupti newer than the flex it runs against) must not stop
// the profile, so these do not use AIUPTI_CALL, which throws.
void enableMetadataActivity() {
  const auto result = aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_METADATA);
  if (result != AIUPTI_SUCCESS) {
    LOG(WARNING) << "Event metadata is unavailable (aiuptiActivityEnable "
                    "returned "
                 << result << "); profiling continues without it";
  }
}

void disableMetadataActivity() {
  // Nothing to do if enabling failed, so a refusal here is not worth reporting.
  const auto result = aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_METADATA);
  VLOG(1) << "aiuptiActivityDisable(METADATA) returned " << result;
}
#endif

void AiuptiActivityApi::enableAiuptiActivities(
    const std::set<libkineto::ActivityType>& selected_activities) {
#ifdef HAS_AIUPTI
  AIUPTI_CALL(aiuptiActivityRegisterCallbacks(bufferRequestedTrampoline,
                                              bufferCompletedTrampoline));
  bool activityEnabled = false;
  for (const auto& activity : selected_activities) {
    if (activity == libkineto::ActivityType::GPU_MEMCPY) {
      AIUPTI_CALL(aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_MEMCPY));
      AIUPTI_CALL(aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_MEMCPY2));
      AIUPTI_CALL(aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_SYNCHRONIZATION));
      activityEnabled = true;
    }
    if (activity == libkineto::ActivityType::GPU_MEMSET) {
      // memset requires memory be also enabled
      AIUPTI_CALL(aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_MEMORY));
      AIUPTI_CALL(aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_MEMSET));
      activityEnabled = true;
    }
    if (activity == libkineto::ActivityType::CONCURRENT_KERNEL) {
      AIUPTI_CALL(aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_CMPT));
      activityEnabled = true;
    }
    if (activity == libkineto::ActivityType::PRIVATEUSE1_RUNTIME) {
      AIUPTI_CALL(aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_THREAD));
      AIUPTI_CALL(aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_RUNTIME));
      enableMetadataActivity();
      activityEnabled = true;
    }
    if (activity == libkineto::ActivityType::PRIVATEUSE1_DRIVER) {
      AIUPTI_CALL(aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_DRIVER));
      activityEnabled = true;
    }
  }

  // PyTorch version older than 2.6.0 does not have profile
  // ProfilerActivity.PrivateUse1 therefore we need to enable it via environment
  // variable.
  if (activityEnabled == false) {
    const char* env_value = std::getenv("ProfilerActivity");
    if (env_value != nullptr && std::string(env_value) == "PrivateUse1") {
      AIUPTI_CALL(aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_MEMCPY));
      AIUPTI_CALL(aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_MEMCPY2));
      AIUPTI_CALL(aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_SYNCHRONIZATION));
      AIUPTI_CALL(aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_MEMORY));
      AIUPTI_CALL(aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_MEMSET));
      AIUPTI_CALL(aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_CMPT));
      AIUPTI_CALL(aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_THREAD));
      AIUPTI_CALL(aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_RUNTIME));
      enableMetadataActivity();
      AIUPTI_CALL(aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_DRIVER));
    }
  }

  tracingEnabled_ = 1;
#endif

  stopCollection = false;
}

void AiuptiActivityApi::disablePtiActivities(
    const std::set<libkineto::ActivityType>& selected_activities) {
#ifdef HAS_AIUPTI
  bool activityDisabled = false;
  for (const auto& activity : selected_activities) {
    if (activity == libkineto::ActivityType::GPU_MEMCPY) {
      AIUPTI_CALL(aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_MEMCPY));
      AIUPTI_CALL(aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_MEMCPY2));
      AIUPTI_CALL(aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_SYNCHRONIZATION));
      activityDisabled = true;
    }
    if (activity == libkineto::ActivityType::GPU_MEMSET) {
      AIUPTI_CALL(aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_MEMORY));
      AIUPTI_CALL(aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_MEMSET));
      activityDisabled = true;
    }
    if (activity == libkineto::ActivityType::CONCURRENT_KERNEL) {
      AIUPTI_CALL(aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_CMPT));
      activityDisabled = true;
    }
    if (activity == libkineto::ActivityType::PRIVATEUSE1_RUNTIME) {
      disableMetadataActivity();
      AIUPTI_CALL(aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_RUNTIME));
      AIUPTI_CALL(aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_THREAD));
      activityDisabled = true;
    }
    if (activity == libkineto::ActivityType::PRIVATEUSE1_DRIVER) {
      AIUPTI_CALL(aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_DRIVER));
      activityDisabled = true;
    }
  }

  if (activityDisabled == false) {
    const char* env_value = std::getenv("ProfilerActivity");
    if (env_value != nullptr && std::string(env_value) == "PrivateUse1") {
      AIUPTI_CALL(aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_MEMCPY));
      AIUPTI_CALL(aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_MEMCPY2));
      AIUPTI_CALL(aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_SYNCHRONIZATION));
      AIUPTI_CALL(aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_MEMORY));
      AIUPTI_CALL(aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_MEMSET));
      AIUPTI_CALL(aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_CMPT));
      disableMetadataActivity();
      AIUPTI_CALL(aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_RUNTIME));
      AIUPTI_CALL(aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_THREAD));
      AIUPTI_CALL(aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_DRIVER));
    }
  }
#endif
}

}  // namespace KINETO_NAMESPACE
