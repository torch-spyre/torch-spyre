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

#include "prepare_kernel.h"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "job_plan.h"
#include "kernel_provenance_registry.h"
#include "logging.h"
#include "spyre_allocator.h"
#include "spyrecode-host-functions/hcm.h"

namespace spyre {

/**
 * @brief Enum for SpyreCode command types
 */
enum class SpyreCodeCommandType {
  ComputeOnDevice,
  ComputeOnHost,
  DataTransfer,
  Allocate,
  InitTransfer,
  Unknown
};

/**
 * @brief Enum for DataTransfer direction
 */
enum class TransferDirection {
  HostToDevice,  // H2D
  DeviceToHost,  // D2H
  Unknown
};

/**
 * @brief Parse command type string to enum
 * @param command_str The command string from JSON
 * @return Corresponding SpyreCodeCommandType enum value
 */
static SpyreCodeCommandType parse_command_type(const std::string& command_str) {
  static const std::unordered_map<std::string, SpyreCodeCommandType> mapping = {
      {"ComputeOnDevice", SpyreCodeCommandType::ComputeOnDevice},
      {"ComputeOnHost", SpyreCodeCommandType::ComputeOnHost},
      {"DataTransfer", SpyreCodeCommandType::DataTransfer},
      {"Allocate", SpyreCodeCommandType::Allocate},
      {"InitTransfer", SpyreCodeCommandType::InitTransfer}};

  auto it = mapping.find(command_str);
  return it != mapping.end() ? it->second : SpyreCodeCommandType::Unknown;
}

/**
 * @brief Parse transfer direction string to enum
 * @param dirn_str The direction string from JSON ("false" = H2D, "true" = D2H)
 * @return Corresponding TransferDirection enum value
 */
static TransferDirection parse_transfer_direction(const std::string& dirn_str) {
  if (dirn_str == "false") {
    return TransferDirection::HostToDevice;
  } else if (dirn_str == "true") {
    return TransferDirection::DeviceToHost;
  }
  return TransferDirection::Unknown;
}

/**
 * @brief Helper to compute CompositeAddress with offset from device_addr for
 * program
 */
static flex::CompositeAddress compute_offset_address(
    const flex::CompositeAddress& job_allocation, uint64_t dev_ptr,
    size_t size = 0) {
  // Create CompositeAddress using program_address with offset
  TORCH_CHECK(job_allocation.chunks().size() == 1,
              "job_allocation must have 1 chunk");

  const auto [segment_id, segment_offset, segment_type] =
      flex::decodeDevicePointer(dev_ptr);
  // Validate device pointer is within program segment bounds
  TORCH_CHECK(segment_type == flex::MemoryType::Program, "Device pointer 0x",
              std::hex, dev_ptr, " has memory type ",
              static_cast<int>(segment_type),
              " but must be in segment 7 (Program) for ComputeOnDevice");

  if (size == 0) {
    size = job_allocation.total_size() - segment_offset;
  }

  // Get the first chunk and add offset to its address
  const auto& base_chunk = job_allocation.chunks()[0];
  flex::LogicalAddress offset_addr(base_chunk.addr.region_id,
                                   base_chunk.addr.offset + segment_offset);
  flex::Chunk offset_chunk(offset_addr, size, base_chunk.domain_id);
  return flex::CompositeAddress(offset_chunk);
}

/**
 * @brief Helper to check if a file exists
 */
static bool file_exists(const std::filesystem::path& path) {
  return std::filesystem::exists(path) &&
         std::filesystem::is_regular_file(path);
}

/**
 * @brief Helper to read entire file into string
 */
static std::string read_file_to_string(const std::filesystem::path& path) {
  TORCH_CHECK(file_exists(path),
              "Path does not exist, or not a regular file: ", path.string());
  std::ifstream file(path, std::ios::binary);
  TORCH_CHECK(file, "Failed to open file: ", path.string());

  std::ostringstream ss;
  ss << file.rdbuf();
  return ss.str();
}

/**
 * @brief Safely parse unsigned 64-bit integer from string with error context
 * @param str String to parse
 * @param field_name Name of the field being parsed (for error messages)
 * @return Parsed value
 * @throws torch::Error if parsing fails
 */
static uint64_t safe_stoull(const std::string& str,
                            const std::string& field_name) {
  try {
    // Check for negative sign. stoull silently wraps negatives to large
    // unsigned values, so reject them explicitly)
    size_t start_pos = 0;
    // Skip whitespace
    while (start_pos < str.length() && std::isspace(str[start_pos])) {
      ++start_pos;
    }
    if (start_pos < str.length() && str[start_pos] == '-') {
      TORCH_CHECK(false, "Invalid ", field_name, " value '", str,
                  "': negative value not allowed for unsigned integer");
    }

    size_t pos = 0;
    uint64_t value = std::stoull(str, &pos);
    TORCH_CHECK(pos == str.length(), "Invalid ", field_name, " value '", str,
                "': contains non-numeric characters");
    return value;
  }
  catch (const std::invalid_argument&) {
    TORCH_CHECK(false, "Invalid ", field_name, " value '", str,
                "': not a valid number");
  }
  catch (const std::out_of_range&) {
    TORCH_CHECK(false, "Invalid ", field_name, " value '", str,
                "': number out of range");
  }
  return 0;  // Unreachable
}

/**
 * @brief Safely parse signed 64-bit integer from string with error context
 * @param str String to parse
 * @param field_name Name of the field being parsed (for error messages)
 * @return Parsed value
 * @throws torch::Error if parsing fails
 */
static int64_t safe_stoll(const std::string& str,
                          const std::string& field_name) {
  try {
    size_t pos = 0;
    int64_t value = std::stoll(str, &pos);
    TORCH_CHECK(pos == str.length(), "Invalid ", field_name, " value '", str,
                "': contains non-numeric characters");
    return value;
  }
  catch (const std::invalid_argument&) {
    TORCH_CHECK(false, "Invalid ", field_name, " value '", str,
                "': not a valid number");
  }
  catch (const std::out_of_range&) {
    TORCH_CHECK(false, "Invalid ", field_name, " value '", str,
                "': number out of range");
  }
  return 0;  // Unreachable
}

JobPlanBuilder::JobPlanBuilder(const std::string& spyrecode_dir,
                               const SpyreStream* stream,
                               std::optional<std::string> profiler_event_name,
                               std::string sdsc_bundle_dir_prefix)
    : spyrecode_dir_(spyrecode_dir),
      stream_(stream ? *stream : getCurrentStream()),
      profiler_event_name_(std::move(profiler_event_name)),
      sdsc_bundle_dir_prefix_(std::move(sdsc_bundle_dir_prefix)) {
  // Validate directory exists
  TORCH_CHECK(std::filesystem::exists(spyrecode_dir_),
              "SpyreCode directory does not exist: ", spyrecode_dir_.string());

  TORCH_CHECK(std::filesystem::is_directory(spyrecode_dir_),
              "Path is not a directory: ", spyrecode_dir_.string());

  // Load and parse spyrecode.json
  auto spyrecode_json_path = spyrecode_dir_ / "spyrecode.json";
  TORCH_CHECK(file_exists(spyrecode_json_path),
              "Required file spyrecode.json not found in directory: ",
              spyrecode_dir_.string());

  std::string json_str = read_file_to_string(spyrecode_json_path);

  try {
    spyrecode_json_ = nlohmann::json::parse(json_str);
  }
  catch (const std::exception& e) {
    TORCH_CHECK(false, "Failed to parse spyrecode.json: ", e.what());
  }

  // Validate required fields
  TORCH_CHECK(spyrecode_json_.contains("JobPreparationPlan"),
              "SpyreCode JSON missing 'JobPreparationPlan' array");

  TORCH_CHECK(spyrecode_json_.contains("JobExecPlan"),
              "SpyreCode JSON missing 'JobExecPlan' array");
}

void JobPlanBuilder::executeAllocate(const nlohmann::json& cmd) {
  TORCH_CHECK(cmd.contains("command") && cmd["command"].is_string(),
              "Allocate command missing 'command' field");

  std::string allocate_type_str = cmd["command"].get<std::string>();
  SpyreCodeCommandType allocate_type = parse_command_type(allocate_type_str);
  TORCH_CHECK(allocate_type == SpyreCodeCommandType::Allocate,
              "Expected 'Allocate' command, got: " + allocate_type_str);

  const auto& allocate_props =
      cmd.contains("properties") ? cmd["properties"] : nlohmann::json();

  // Validate and parse both sizes before allocating anything, so a malformed
  // dynamic_size cannot throw with the static allocation already made.
  TORCH_CHECK(allocate_props.contains("static_size"),
              "Allocate command missing 'static_size' property");

  std::string static_size_str =
      allocate_props["static_size"].get<std::string>();
  size_t static_size = safe_stoull(static_size_str, "Allocate static size");

  TORCH_CHECK(allocate_props.contains("dynamic_size"),
              "Allocate command missing 'dynamic_size' property");

  std::string dynamic_size_str =
      allocate_props["dynamic_size"].get<std::string>();
  size_t dynamic_size = safe_stoull(dynamic_size_str, "Allocate dynamic size");

  auto& allocator = SpyreAllocator::instance();
  flex::AllocationDirective directive(flex::PlacementPolicy::Bind, {0},
                                      std::nullopt, flex::MemoryType::Program);
  c10::DataPtr allocated_ptr = allocator.allocate(static_size, directive);

  job_allocation_.emplace_back(
      std::move(static_cast<SharedOwnerCtx*>(allocated_ptr.get_context())
                    ->composite_addr));

  dynamic_size_ = dynamic_size;
}

void JobPlanBuilder::executeInitTransfer(const nlohmann::json& cmd) {
  TORCH_CHECK(cmd.contains("command") && cmd["command"].is_string(),
              "InitTransfer command missing 'command' field");

  std::string init_type_str = cmd["command"].get<std::string>();
  SpyreCodeCommandType init_type = parse_command_type(init_type_str);
  TORCH_CHECK(init_type == SpyreCodeCommandType::InitTransfer,
              "Expected 'InitTransfer' command, got: " + init_type_str);

  const auto& init_props =
      cmd.contains("properties") ? cmd["properties"] : nlohmann::json();

  TORCH_CHECK(init_props.contains("init_bin_file"),
              "InitTransfer command missing 'init_bin_file' property");

  std::string binary_file = init_props["init_bin_file"].get<std::string>();
  std::filesystem::path binary_path = spyrecode_dir_ / binary_file;

  inits_.emplace_back(read_file_to_string(binary_path));

  TORCH_CHECK(init_props.contains("dev_ptr"),
              "InitTransfer command missing 'dev_ptr' property");

  std::string dev_ptr_str = init_props["dev_ptr"].get<std::string>();
  uint64_t dev_ptr = safe_stoull(dev_ptr_str, "InitTransfer dev_ptr");

  TORCH_CHECK(init_props.contains("size"),
              "InitTransfer command missing 'size' property");

  std::string init_size_str = init_props["size"].get<std::string>();
  size_t init_size = safe_stoull(init_size_str, "InitTransfer size");

  job_allocation_.emplace_back(
      compute_offset_address(job_allocation_.at(0), dev_ptr, init_size));

  stream_.copyProgramAsync(
      const_cast<void*>(static_cast<const void*>(inits_.back().data())),
      &job_allocation_.back());
}

void JobPlanBuilder::executeJobPreparationPlan() {
  auto job_prep_plan = spyrecode_json_["JobPreparationPlan"];
  TORCH_CHECK(job_prep_plan.is_array() && job_prep_plan.size() >= 2,
              "JobPreparationPlan must be an array with at least 2 commands (1 "
              "Allocate and 1+ InitTransfer)");

  job_allocation_.reserve(job_prep_plan.size());
  inits_.reserve(job_prep_plan.size() - 1);

  // Execute Allocate command (first item)
  executeAllocate(job_prep_plan[0]);

  // Execute InitTransfer commands (remaining items)
  for (size_t i = 1; i < job_prep_plan.size(); ++i) {
    executeInitTransfer(job_prep_plan[i]);
  }
}

std::unique_ptr<JobPlanStep> JobPlanBuilder::translateComputeOnDevice(
    const nlohmann::json& cmd, size_t step_idx) {
  TORCH_CHECK(cmd.contains("job_bin_ptr"),
              "ComputeOnDevice command missing 'job_bin_ptr' property");

  std::string job_bin_ptr_str = cmd["job_bin_ptr"].get<std::string>();
  uint64_t job_bin_ptr =
      safe_stoull(job_bin_ptr_str, "ComputeOnDevice job_bin_ptr");

  // Kernel name surfaces in profiler events (PendingRequest::node_name →
  // aiupti activity name, FLEX JSON CBName). Prefer an explicit name from
  // SpyreCode if present; otherwise fall back to
  // "<sdsc_dir>/<inner_dir>/bundle.mlir#<step_idx>" — the last two components
  // of spyrecode_dir_ plus bundle.mlir, which is enough to identify the SDSC
  // in the trace without dragging the full /tmp/torchinductor_*/... prefix.
  // The step index disambiguates multi-compute plans.
  std::string name;
  // A compiler provenance name deliberately overrides any backend-emitted
  // label: every compute step needs the same stable bundle join key. Without a
  // provenance name, preserve the existing backend and directory fallbacks.
  if (profiler_event_name_.has_value() && !profiler_event_name_->empty()) {
    name = *profiler_event_name_ + "#" + std::to_string(step_idx);
    TORCH_CHECK(name.size() <= kAIUptiActivityNameMaxBytes,
                "profiler-visible compute name exceeds AIUPTI limit: ",
                name.size(), " bytes > ", kAIUptiActivityNameMaxBytes);
  } else if (cmd.contains("name") && cmd["name"].is_string()) {
    name = cmd["name"].get<std::string>();
  } else {
    auto inner = spyrecode_dir_.filename();  // spyreCodeDir
    auto sdsc =
        spyrecode_dir_.parent_path().filename();  // sdsc_fused_..._vx...
    name = (sdsc / inner / "bundle.mlir").string() + "#" +
           std::to_string(step_idx);
  }

  const auto [segment_id, segment_offset, segment_type] =
      flex::decodeDevicePointer(job_bin_ptr);

  // job_bin_ptr is the segment-7 virtual address where the program's
  // instructions begin (after the program-correction region). Validate it is in
  // segment 7 and derive the offset of that entry point within the program
  // allocation (0 when the binary starts at the allocation base).
  TORCH_CHECK(segment_type == flex::MemoryType::Program, "job_bin_ptr 0x",
              std::hex, job_bin_ptr, " has memory type ",
              static_cast<int>(segment_type), ", expected type ",
              static_cast<int>(flex::MemoryType::Program),
              " (Program segment)");

  // Hand flex the program's FULL allocation as a non-owning descriptor over the
  // same chunk (the owning CompositeAddress stays in job_allocation_, which is
  // later moved into the JobPlan and outlives this step). flex bounds the
  // segment-7 xlat to its total_size() -- the real deeptools Allocate footprint
  // -- instead of the 16GB SEGMENT_SIZE. The size grows automatically
  // if/when deeptools grows the Allocate, requiring no further change here.
  TORCH_CHECK(job_allocation_.at(0).chunks().size() == 1,
              "job_allocation must have 1 chunk");
  TORCH_CHECK(
      job_allocation_.at(0).total_size() > 0,
      "ComputeOnDevice program allocation must be populated (size > 0)");
  flex::CompositeAddress program_address(job_allocation_.at(0).chunks()[0]);

  // Remember the activity name base. build() registers the SDSC bundle
  // directory prefix under it once the whole plan is validated. Keying on the
  // final activity name keeps the registry in step with every naming branch
  // above whether or not provenance is present.
  activity_name_bases_.insert(spyre::activityNameBase(name));

  return std::make_unique<JobPlanStepCompute>(std::move(program_address),
                                              bind_io_addresses_,
                                              segment_offset, std::move(name));
}

std::unique_ptr<JobPlanStep> JobPlanBuilder::translateComputeOnHost(
    const nlohmann::json& cmd) {
  // This overload is only reached when there is NO adjacent DataTransfer H2D
  // to consume (edge-case or test).  It is not expected in production
  // SpyreCode — the translator always emits ComputeOnHost before a DataTransfer
  // H2D.  Assert so that incorrect JSON is caught early.
  TORCH_CHECK(false,
              "translateComputeOnHost: ComputeOnHost must be immediately "
              "followed by a DataTransfer H2D; isolated ComputeOnHost is "
              "not supported");
  return nullptr;  // unreachable
}

// Which host-compute input slots a correction's symbol definitions read, from
// the Hcm's variable data conversion info: inputSym_ holds one symbol id per
// input slot, in the bundle's parameter order, and every definition is an
// array ["V<sym>", <op>, operands...] whose operands name a symbol as the
// letter V followed by the signed id, so slot id -3 is the token "V-3".
// Element 0 is the symbol being defined, not a read. An empty result means the
// metadata did not have this shape, and the launch then uploads the whole
// correction.
std::vector<bool> correctionReadsInputs(const nlohmann::json& hcm) {
  std::vector<bool> reads;
  try {
    if (!hcm.contains("vdci")) {
      return reads;
    }
    const nlohmann::json& vdci = hcm["vdci"];
    if (!vdci.contains("inputSym_") || !vdci["inputSym_"].is_array() ||
        !vdci.contains("variableDefs_") || !vdci["variableDefs_"].is_array()) {
      return reads;
    }
    std::vector<std::string> tokens;
    for (const auto& symbol : vdci["inputSym_"]) {
      if (symbol.is_number_integer()) {
        tokens.push_back("V" + std::to_string(symbol.get<int64_t>()));
      } else if (symbol.is_string()) {
        tokens.push_back(symbol.get<std::string>());
      } else {
        return reads;
      }
    }
    reads.assign(tokens.size(), false);
    for (const auto& definition : vdci["variableDefs_"]) {
      if (!definition.is_array()) {
        continue;
      }
      // The operands start after the defined symbol and the op code.
      for (size_t t = 2; t < definition.size(); ++t) {
        const nlohmann::json& term = definition[t];
        if (!term.is_string()) {
          continue;
        }
        const std::string value = term.get<std::string>();
        for (size_t slot = 0; slot < tokens.size(); ++slot) {
          if (value == tokens[slot]) {
            reads[slot] = true;
          }
        }
      }
    }
  }
  catch (const std::exception&) {
    reads.clear();
  }
  return reads;
}

/**
 * @brief Parse a ComputeOnHost + adjacent DataTransfer-H2D command pair into a
 * single JobPlanStepHostCompute that owns both the produce and the H2D launch.
 *
 * @param hc_props  Properties from the ComputeOnHost command.
 * @param h2d_props Properties from the adjacent DataTransfer H2D command.
 */
std::unique_ptr<JobPlanStep> JobPlanBuilder::translateComputeOnHostWithH2D(
    const nlohmann::json& hc_props, const nlohmann::json& h2d_props) {
  // ---- Parse ComputeOnHost properties ----
  TORCH_CHECK(hc_props.contains("ohandle"),
              "ComputeOnHost command missing 'ohandle' property");
  std::string ohandle = hc_props["ohandle"].get<std::string>();

  // Determine correction_size from ComputeOnHost "size" field.
  TORCH_CHECK(hc_props.contains("size"),
              "ComputeOnHost command missing 'size' property");
  std::string hc_size_str = hc_props["size"].get<std::string>();
  size_t correction_size = safe_stoull(hc_size_str, "ComputeOnHost size");

  // Allocate a pinned buffer so the handle is registered (the adjacent H2D
  // step used to read from this buffer; now the HostCompute step allocates a
  // RaiiBuffer at launch time and the pinned buffer is no longer needed as a
  // DMA source).  We still register it in the map so existing lookups by
  // handle name don't fail.
  auto map_it = pinned_buffer_map_.find(ohandle);
  TORCH_CHECK(map_it == pinned_buffer_map_.end(), "ohandle '", ohandle,
              "' already exists in pinned buffer map");
  try {
    // Allocate a minimal stub; real data flows via RaiiBuffer at launch time.
    pinned_buffer_map_[ohandle] = std::make_shared<HostBuffer>(correction_size);
  }
  catch (const std::bad_alloc&) {
    TORCH_CHECK(false,
                "Failed to allocate pinned buffer stub for host compute '",
                ohandle, "', size=", correction_size, " bytes");
  }

  // Parse ishape
  // TODO(jni): further discussion is required on "ishape". See #2522. For now,
  // it's vector<int64_t>, and it's {0}, it's for fake symbols
  TORCH_CHECK(hc_props.contains("ishape"),
              "ComputeOnHost command missing 'ishape' property");
  const nlohmann::json& ishape_json = hc_props["ishape"];
  TORCH_CHECK(ishape_json.is_array(),
              "ComputeOnHost 'ishape' must be an array");
  std::vector<int64_t> ishape;
  for (const auto& dim : ishape_json) {
    TORCH_CHECK(dim.is_string(),
                "ComputeOnHost 'ishape' elements must be strings");
    std::string dim_str = dim.get<std::string>();
    ishape.push_back(safe_stoll(dim_str, "ComputeOnHost ishape dimension"));
  }

  // Parse ihandle
  const void* inp_ptr = nullptr;
  TORCH_CHECK(hc_props.contains("ihandle"),
              "ComputeOnHost command missing 'ihandle' property");
  std::string ihandle = hc_props["ihandle"].get<std::string>();
  if (!ihandle.empty()) {
    auto it = pinned_buffer_map_.find(ihandle);
    TORCH_CHECK(it != pinned_buffer_map_.end(), "ihandle '", ihandle,
                "' not found in pinned buffer map");
    inp_ptr = it->second->data();
  }

  // Parse hcm JSON
  TORCH_CHECK(hc_props.contains("hcm"),
              "ComputeOnHost command missing 'hcm' property");
  auto hcm_data = std::make_unique<deeptools::Hcm>();
  std::string hcm_json_str = hc_props["hcm"].dump();
  try {
    hcm_data->importJsonStr(hcm_json_str);
  }
  catch (const std::exception& e) {
    TORCH_CHECK(false, "Failed to import Hcm for ohandle '", ohandle,
                "': ", e.what());
  }

  // ---- Parse adjacent DataTransfer H2D properties ----
  TORCH_CHECK(h2d_props.contains("dev_ptr"),
              "DataTransfer H2D (adjacent to ComputeOnHost) missing 'dev_ptr'");
  TORCH_CHECK(h2d_props.contains("size"),
              "DataTransfer H2D (adjacent to ComputeOnHost) missing 'size'");

  std::string dev_ptr_str = h2d_props["dev_ptr"].get<std::string>();
  std::string h2d_size_str = h2d_props["size"].get<std::string>();
  uint64_t device_ptr = safe_stoull(dev_ptr_str, "DataTransfer H2D dev_ptr");
  size_t transfer_size = safe_stoull(h2d_size_str, "DataTransfer H2D size");

  TORCH_CHECK(correction_size == transfer_size, "ComputeOnHost size (",
              correction_size,
              ") does not match adjacent DataTransfer H2D size (",
              transfer_size, ") for ohandle '", ohandle, "'");

  flex::CompositeAddress device_address =
      compute_offset_address(job_allocation_.at(0), device_ptr, transfer_size);

  // What the launch needs to cut a symbolic loop's upload to the iterations
  // that run: the size of the address table leading the blob (the Hcm's
  // second senconst, written first by the host executor) and the input slots
  // this step's definitions read.
  size_t address_table_bytes = 0;
  if (hcm_data->senConstants.size() == 2) {
    address_table_bytes = hcm_data->senConstants[1].sizeInBytes();
  }
  std::vector<bool> reads_input = correctionReadsInputs(hc_props["hcm"]);

  return std::make_unique<JobPlanStepHostCompute>(
      std::move(hcm_data), correction_size, std::move(device_address), inp_ptr,
      std::move(ishape), address_table_bytes, std::move(reads_input));
}

std::unique_ptr<JobPlanStep> JobPlanBuilder::translateDataTransfer(
    const nlohmann::json& cmd) {
  // Extract direction: 0 = H2D, 1 = D2H
  TORCH_CHECK(cmd.contains("dirn"),
              "DataTransfer command missing 'dirn' property");

  std::string dirn_str = cmd["dirn"].get<std::string>();
  TransferDirection direction = parse_transfer_direction(dirn_str);

  switch (direction) {
    case TransferDirection::HostToDevice: {
      // Host-to-Device transfer
      // Extract host and device addresses
      TORCH_CHECK(cmd.contains("dev_ptr"),
                  "DataTransfer H2D missing 'dev_ptr' property");

      TORCH_CHECK(cmd.contains("size"),
                  "DataTransfer H2D missing 'size' property");

      std::string dev_ptr_str = cmd["dev_ptr"].get<std::string>();
      std::string size_str = cmd["size"].get<std::string>();

      TORCH_CHECK(cmd.contains("host_handle"),
                  "DataTransfer H2D missing 'host_handle' property");
      std::string host_handle_str = cmd["host_handle"].get<std::string>();

      // Get host buffer from pinned_buffer_map_
      auto it = pinned_buffer_map_.find(host_handle_str);
      TORCH_CHECK(it != pinned_buffer_map_.end(), "Host handle '",
                  host_handle_str, "' not found in pinned buffer map");
      std::shared_ptr<HostBuffer> host_buffer = it->second;
      uint64_t device_ptr =
          safe_stoull(dev_ptr_str, "DataTransfer H2D dev_ptr");
      size_t transfer_size = safe_stoull(size_str, "DataTransfer H2D size");

      // Compute CompositeAddress with offset
      flex::CompositeAddress comp_addr = compute_offset_address(
          job_allocation_.at(0), device_ptr, transfer_size);

      return std::make_unique<JobPlanStepH2D>(std::move(host_buffer),
                                              std::move(comp_addr));
    }

    case TransferDirection::DeviceToHost: {
      // Device-to-Host transfer
      // Extract host and device addresses
      TORCH_CHECK(cmd.contains("dev_ptr"),
                  "DataTransfer D2H missing 'dev_ptr' property");

      TORCH_CHECK(cmd.contains("size"),
                  "DataTransfer D2H missing 'size' property");

      std::string dev_ptr_str = cmd["dev_ptr"].get<std::string>();
      std::string size_str = cmd["size"].get<std::string>();

      TORCH_CHECK(cmd.contains("host_handle"),
                  "DataTransfer D2H missing 'host_handle' property");
      std::string host_handle_str = cmd["host_handle"].get<std::string>();

      uint64_t device_ptr =
          safe_stoull(dev_ptr_str, "DataTransfer D2H dev_ptr");
      size_t transfer_size = safe_stoull(size_str, "DataTransfer D2H size");

      // Allocate pinned buffer
      auto it = pinned_buffer_map_.find(host_handle_str);
      TORCH_CHECK(it == pinned_buffer_map_.end(), "Host handle '",
                  host_handle_str, "' already exists in pinned buffer map");

      try {
        pinned_buffer_map_[host_handle_str] =
            std::make_shared<HostBuffer>(transfer_size);
      }
      catch (const std::bad_alloc&) {
        TORCH_CHECK(false,
                    "Failed to allocate pinned buffer for D2H transfer '",
                    host_handle_str, "', size=", transfer_size, " bytes");
      }
      std::shared_ptr<HostBuffer> host_buffer =
          pinned_buffer_map_[host_handle_str];

      // If device_ptr is in segment 7, calculate CompositeAddress and store it
      // in JobPlanStepH2D. If device_ptr is in tensor segments, store
      // device_ptr
      const auto segment_type =
          std::get<2>(flex::decodeDevicePointer(device_ptr));
      if (segment_type == flex::MemoryType::Program) {
        // Compute CompositeAddress with offset from device_addr
        flex::CompositeAddress comp_addr = compute_offset_address(
            job_allocation_.at(0), device_ptr, transfer_size);
        return std::make_unique<JobPlanStepD2H>(std::move(comp_addr),
                                                host_buffer, transfer_size);
      } else {
        TORCH_CHECK(bind_io_addresses_ == true,
                    "D2H dev_ptr must be in program segment.")
        return std::make_unique<JobPlanStepD2H>(device_ptr, host_buffer,
                                                transfer_size);
      }
    }

    case TransferDirection::Unknown:
    default:
      TORCH_CHECK(false, "Invalid DataTransfer direction: ", dirn_str);
  }

  // Unreachable, but needed to suppress compiler warning
  return nullptr;
}

std::unique_ptr<JobPlanStep> JobPlanBuilder::translateCommand(
    const nlohmann::json& cmd, size_t step_idx) {
  TORCH_CHECK(cmd.contains("command") && cmd["command"].is_string(),
              "SpyreCode command missing 'command' field");

  std::string command_type_str = cmd["command"].get<std::string>();
  SpyreCodeCommandType command_type = parse_command_type(command_type_str);
  const auto& properties =
      cmd.contains("properties") ? cmd["properties"] : nlohmann::json();

  switch (command_type) {
    case SpyreCodeCommandType::ComputeOnDevice:
      return translateComputeOnDevice(properties, step_idx);

    case SpyreCodeCommandType::ComputeOnHost:
      return translateComputeOnHost(properties);

    case SpyreCodeCommandType::DataTransfer:
      return translateDataTransfer(properties);

    case SpyreCodeCommandType::Unknown:
    default:
      TORCH_CHECK(false, "Unknown SpyreCode command type: ", command_type_str);
  }

  // Unreachable, but needed to suppress compiler warning
  return nullptr;
}

std::unique_ptr<JobPlan> JobPlanBuilder::translateJobExecPlan() {
  auto job_exec_plan = spyrecode_json_["JobExecPlan"];
  TORCH_CHECK(job_exec_plan.is_array(), "JobExecPlan must be an array");

  // TODO(jni): further discussions is required on the condition to specialize
  // addresses
  const char* env = std::getenv("BUNDLE_SYMBOLIC_ARGS");
  bind_io_addresses_ = (env == nullptr || std::string(env) != "1");

  // Parse each command in the JobExecPlan and create JobPlanSteps.
  //
  // Merging ComputeOnHost + DataTransfer-H2D pairs:
  // The SpyreCode always emits a ComputeOnHost followed immediately by a
  // DataTransfer H2D that transfers the same correction blob (same ohandle /
  // host_handle_str).  We consume both commands together and build a single
  // JobPlanStepHostCompute that owns the device destination address and
  // produces the staged buffer via an inline producer lambda, retiring the
  // shared output_buffer_ pin and the separate H2D step.
  std::vector<std::unique_ptr<JobPlanStep>> steps;
  for (size_t i = 0; i < job_exec_plan.size(); ++i) {
    try {
      const auto& cmd = job_exec_plan[i];
      TORCH_CHECK(cmd.contains("command") && cmd["command"].is_string(),
                  "SpyreCode command missing 'command' field at index ", i);
      const std::string cmd_type = cmd["command"].get<std::string>();

      // Look for a ComputeOnHost that is immediately followed by a
      // DataTransfer H2D — collapse them into one HostCompute-with-H2D step.
      if (cmd_type == "ComputeOnHost" && i + 1 < job_exec_plan.size()) {
        const auto& next_cmd = job_exec_plan[i + 1];
        if (next_cmd.contains("command") &&
            next_cmd["command"].get<std::string>() == "DataTransfer") {
          const auto& next_props = next_cmd.contains("properties")
                                       ? next_cmd["properties"]
                                       : nlohmann::json();
          // Only collapse H2D (dirn == "false")
          if (next_props.contains("dirn") &&
              next_props["dirn"].get<std::string>() == "false") {
            // Build the merged step; consume both commands.
            steps.push_back(translateComputeOnHostWithH2D(
                cmd.contains("properties") ? cmd["properties"]
                                           : nlohmann::json(),
                next_props));
            ++i;  // skip the consumed DataTransfer H2D
            continue;
          }
        }
      }

      steps.push_back(translateCommand(cmd, i));
    }
    catch (const std::exception& e) {
      TORCH_CHECK(false, "Failed to parse SpyreCode command: ", e.what());
    }
  }

  // HostCompute owns H2D on Prep; Compute is Dev. Hazard tracking inserts the
  // cross-stream edges; otherwise all steps keep per-stream FIFO on Dev.

  // TODO(jni): expected_input_shapes to be added once provided in SpyreCode
  // Create pinned_buffers vector from pinned_buffer_map_
  // Move tensors from map to avoid unnecessary reference count increments
  std::vector<std::shared_ptr<HostBuffer>> pinned_buffers;
  pinned_buffers.reserve(pinned_buffer_map_.size());
  for (auto& [ohandle, tensor] : pinned_buffer_map_) {
    pinned_buffers.push_back(std::move(tensor));
  }

  // Keep device allocations independently owned by in-flight correction
  // preparations.
  auto allocation_owner = std::make_shared<std::vector<flex::CompositeAddress>>(
      std::move(job_allocation_));
  std::vector<flex::CompositeAddress> allocation_views;
  for (const auto& address : *allocation_owner) {
    allocation_views.push_back(address.clone_non_owning());
  }

  // Create and return the JobPlan
  // Use brace initialization to construct JobPlan with moved members
  return std::make_unique<JobPlan>(
      JobPlan{std::move(steps),             // steps
              std::move(allocation_views),  // job_allocation
              {},                           // expected_input_shapes
              std::move(pinned_buffers),    // pinned_buffers
              std::move(inits_),
              dynamic_size_,
              std::move(allocation_owner)});
}

JobPlanBuilder::ValidationResult JobPlanBuilder::validate(
    const JobPlan& job_plan) const {
  JobPlanBuilder::ValidationResult result;

  // P2-13: expected_input_shapes validation
  // TODO(johngontaryk): Implement once expected_input_shapes validation logic
  // is defined
  // - Verify expected_input_shapes is non-empty for compute JobPlans
  // - Verify shape dimensions are positive
  // - Verify shape count matches number of input tensors

  // P2-14: JobPlan step ordering validation
  // A device program can need multiple correction blobs. Each leading
  // HostCompute owns its H2D; all must precede the consuming Compute.
  size_t compute_index = 0;
  while (compute_index < job_plan.steps.size() &&
         dynamic_cast<const JobPlanStepHostCompute*>(
             job_plan.steps[compute_index].get()) != nullptr) {
    ++compute_index;
  }
  if (compute_index > 0) {
    TORCH_CHECK(compute_index < job_plan.steps.size(),
                "Incomplete step sequence: HostCompute must be followed "
                "by Compute");
    TORCH_CHECK(dynamic_cast<const JobPlanStepCompute*>(
                    job_plan.steps[compute_index].get()) != nullptr,
                "Step ordering violation at step ", compute_index,
                ": HostCompute (with H2D) must be followed by Compute");
  }

  // P2-15: Host compute metadata validation
  // TODO(johngontaryk): Implement once host compute metadata structure is
  // finalized
  // - Verify metadata is non-null for HostCompute steps
  // - Verify output buffer sizes match metadata specifications
  // - Verify function pointers are valid

  // P2-16: Additional structural validation
  // TODO(johngontaryk): Implement additional validation checks as needed
  // - Verify job_allocation is valid for compute JobPlans
  // - Verify pinned_buffers are properly allocated
  // - Verify CompositeAddress validity in steps

  // Skeleton implementation: auto-validate (return empty message list)
  // Full validation logic will be added once blocked dependencies are resolved
  return result;
}

std::unique_ptr<JobPlan> JobPlanBuilder::build() {
  // Execute job preparation plan (allocate + init transfers)
  executeJobPreparationPlan();

  // Translate job execution plan to JobPlan
  auto job_plan = translateJobExecPlan();

  // Validate the JobPlan before returning
  auto validation_result = validate(*job_plan);
  if (!validation_result.isValid()) {
    std::string error_msg = "JobPlan validation failed:\n";
    for (const auto& msg : validation_result.messages) {
      if (msg.severity == Severity::ERROR) {
        error_msg += "  ERROR: " + msg.message + "\n";
      } else if (msg.severity == Severity::WARNING) {
        TORCH_WARN("JobPlan validation warning: ", msg.message);
        error_msg += "  WARNING: " + msg.message + "\n";
      }
    }
    TORCH_CHECK(false, error_msg);
  }

  // Register the SDSC bundle directory prefix so the activity handler can emit
  // sdsc_bundle_dir_prefix in trace args metadata whether or not provenance is
  // present. Done only after the JobPlan has been validated so that a failed
  // build leaves no entry in the registry.
  if (!sdsc_bundle_dir_prefix_.empty()) {
    for (const auto& name_base : activity_name_bases_) {
      spyre::registerBundleDirPrefix(name_base, sdsc_bundle_dir_prefix_);
    }
  }

  return job_plan;
}

std::unique_ptr<JobPlan> prepareKernel(
    const std::string& spyrecode_dir, const SpyreStream* stream,
    std::optional<std::string> profiler_event_name,
    std::string sdsc_bundle_dir_prefix) {
  JobPlanBuilder builder(spyrecode_dir, stream, std::move(profiler_event_name),
                         std::move(sdsc_bundle_dir_prefix));
  auto jobplan = builder.build();

  // Dump JobPlan if debug logging is enabled
  SPYRE_RUNTIME_DEBUG() << "JobPlan:\n" << *jobplan;

  return jobplan;
}

}  // namespace spyre
