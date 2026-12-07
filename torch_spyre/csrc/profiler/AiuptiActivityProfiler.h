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
#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "AiuptiProfilerMacros.h"

namespace KINETO_NAMESPACE {

class AiuptiActivityProfilerSession
    : public libkineto::IActivityProfilerSession {
 public:
  AiuptiActivityProfilerSession() = delete;
  AiuptiActivityProfilerSession(
      AiuptiActivityApi& api, const libkineto::Config& config,
      const std::set<libkineto::ActivityType>& activity_types);
  AiuptiActivityProfilerSession(const AiuptiActivityProfilerSession&) = delete;
  AiuptiActivityProfilerSession& operator=(
      const AiuptiActivityProfilerSession&) = delete;

  ~AiuptiActivityProfilerSession();

  void start() override;
  void stop() override;
  std::vector<std::string> errors() override {
    return errors_;
  };
  void processTrace(libkineto::ActivityLogger& logger) override;
  void processTrace(libkineto::ActivityLogger& logger,
                    libkineto::getLinkedActivityCallback get_linked_activity,
                    int64_t captureWindowStartTime,
                    int64_t captureWindowEndTime) override;
  std::unique_ptr<libkineto::DeviceInfo> getDeviceInfo() override;
  std::vector<libkineto::ResourceInfo> getResourceInfos() override;
  std::unique_ptr<libkineto::CpuTraceBuffer> getTraceBuffer() override;

  void pushCorrelationId(uint64_t id) override;
  void popCorrelationId() override;
  void pushUserCorrelationId(uint64_t id) override;
  void popUserCorrelationId() override;

 private:
  int64_t getMappedQueueId(uint64_t sycl_queue_id);
  const libkineto::ITraceActivity* linkedCpuActivity(uint64_t externalId);
  const libkineto::ITraceActivity* linkedActivity(
      int32_t correlationId,
      const std::unordered_map<int64_t, int64_t>& correlationMap);
  void handleRuntimeActivity(const AIUpti_ActivityAPI* activity,
                             libkineto::ActivityLogger* logger);
  void handleKernelActivity(const AIUpti_ActivityCompute* activity,
                            libkineto::ActivityLogger* logger);
  void handleMemcpyActivity(const AIUpti_ActivityMemcpy* activity,
                            libkineto::ActivityLogger* logger);
  void handleMemcpyPtoPActivity(const AIUpti_ActivityMemcpyPtoP* activity,
                                libkineto::ActivityLogger* logger);
  void handleMemsetActivity(const AIUpti_ActivityMemset* activity,
                            libkineto::ActivityLogger* logger);
  void handleMemoryActivity(const AIUpti_ActivityMemory* activity,
                            libkineto::ActivityLogger* logger);
  void handlePtiActivity(const AIUpti_Activity* record,
                         libkineto::ActivityLogger* logger);

  void addEventMetadata(libkineto::GenericTraceActivity& event,
                        uint32_t metadataId);

  template <class memory_activity_type>
  uint32_t getResourceId(memory_activity_type* activity);

  static uint32_t iterationCount_;
  static std::vector<std::array<unsigned char, 16>> deviceUUIDs_;
  static std::vector<std::string> correlateRuntimeOps_;

  int64_t profilerStartTs_{0};
  int64_t profilerEndTs_{0};
  std::unordered_map<int64_t, int64_t> cpuCorrelationMap_;
  std::unordered_set<uint32_t> deviceActivityIds_;
  std::unordered_set<uint32_t> launchActivityIds_;
  // Keep CPU-to-submit flows separate from the 32-bit hardware batch IDs.
  // Stay unique when multiple captures from this session share an export.
  int64_t nextSubmissionFlowId_{int64_t{1} << 32};
  std::unordered_map<int64_t, int64_t> userCorrelationMap_;
  std::map<std::pair<int64_t, int64_t>, std::vector<int64_t>> activeThreadMap_;
  std::vector<std::string> errors_;

  libkineto::getLinkedActivityCallback cpuActivity_;

  AiuptiActivityApi& api_;
  libkineto::CpuTraceBuffer traceBuffer_;
  std::vector<uint64_t> sycl_queue_pool_;
  std::unique_ptr<const libkineto::Config> config_{nullptr};
  const std::set<libkineto::ActivityType>& activity_types_;

  // Ensures control block streams come after memory activities
  uint32_t kExceedMaxTid = 1000;

  std::map<std::pair<int64_t, int64_t>, libkineto::ResourceInfo> resourceInfo_;
  std::map<std::pair<uint32_t, uint32_t>, std::string> threadNames_;
  std::unordered_map<uint32_t, std::vector<uint8_t>> metadataRecords_;

  bool hasDeviceResource(uint32_t device, uint32_t id);
  void recordStream(uint32_t device, uint32_t id);
  void recordMemoryStream(uint32_t device, uint32_t id, std::string kind);
  void recordThreadStream(uint32_t device, uint32_t id,
                          const std::string& name);

  int64_t totalAllocatedBytes_{0};
};

class AIUActivityProfiler : public libkineto::IActivityProfiler {
 public:
  AIUActivityProfiler() = default;
  AIUActivityProfiler(const AIUActivityProfiler&) = delete;
  AIUActivityProfiler& operator=(const AIUActivityProfiler&) = delete;

  const std::string& name() const override;
  const std::set<libkineto::ActivityType>& availableActivities() const override;
  std::unique_ptr<libkineto::IActivityProfilerSession> configure(
      const std::set<libkineto::ActivityType>& activity_types,
      const libkineto::Config& config) override;
  std::unique_ptr<libkineto::IActivityProfilerSession> configure(
      int64_t ts_ms, int64_t duration_ms,
      const std::set<libkineto::ActivityType>& activity_types,
      const libkineto::Config& config) override;

 private:
  std::string name_{"__aiu_profiler__"};
  int64_t AsyncProfileStartTime_{0};
  int64_t AsyncProfileEndTime_{0};
};

}  // namespace KINETO_NAMESPACE
