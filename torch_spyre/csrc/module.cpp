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

#include "module.h"

#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <c10/core/ScalarType.h>
#include <pybind11/native_enum.h>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <util/sendefs/numeric_convert.h>
#include <util/sendefs/sendefs.h>
#include <util/utils.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>     // std::getenv
#include <filesystem>  // NOLINT(build/c++17)
#include <flex/flex.hpp>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "core_domain_map.h"
#include "job_plan.h"
#include "kernel_provenance_registry.h"
#include "layout_guard.h"

#ifdef USE_SPYRE_CCL
#include <pybind11/chrono.h>

#include "distributed/spyre_ccl.hpp"
#endif

#include "logging.h"
#include "logging_bindings.h"
#include "logging_config.h"
#include "perm_layout_native.h"
#include "prepare_kernel.h"
#include "spyre_allocator.h"
#include "spyre_composite_address.h"
#include "spyre_device_enum.h"
#include "spyre_error.h"
#include "spyre_generator_impl.h"
#include "spyre_guard.h"
#include "spyre_kernel.h"
#include "spyre_mem.h"
#include "spyre_pinned_allocator.h"
#include "spyre_stream.h"
#include "spyre_tensor_impl.h"
#include "spyre_views.h"
#include "types_mapping.h"

namespace fs = std::filesystem;

namespace spyre {

static constexpr int32_t kSpyreTensorLayoutPickleVersion = 5;
static constexpr int32_t kPoolDescriptorPickleVersion = 1;

std::atomic<bool> g_downcast_warn_enabled{true};

bool get_downcast_warn_enabled() {
  return g_downcast_warn_enabled.load(std::memory_order_relaxed);
}

void set_downcast_warn_enabled(bool enabled) {
  g_downcast_warn_enabled.store(enabled, std::memory_order_relaxed);
}

// SPYRE_HAZARD_TRACKER: on = split the correction triple across S_prep/S_dev
// and let flex insert the cross-stream H2D->Compute edge. off = single-stream
// floor (all on S_dev; FIFO enforces the edge). Default OFF to match flex: if
// we split but flex isn't tracking, nothing enforces H2D->Compute and results
// go wrong. Read once in init_from_env; latched into each stream's
// track_hazards. Env-only by design: flex latches the same value at
// RuntimeContext construction and cannot register the default stream
// afterward, so there is no runtime setter -- a post-startup flip would leave
// S_dev unregistered and route H2D to S_prep with no H2D->Compute edge minted.
std::atomic<bool> g_hazard_tracker_enabled{
    false};  // default OFF (matches flex)

bool get_hazard_tracker_enabled() {
  return g_hazard_tracker_enabled.load(std::memory_order_relaxed);
}

// Optional: initialize from env at module init
static void init_from_env() {
  if (const char* v = std::getenv(SPYRE_DOWNCAST_ENV)) {
    // Accept 0/1, true/false, on/off
    std::string s(v);
    for (auto& c : s) c = std::tolower(c);
    bool enable = !(s == "0" || s == "false" || s == "off");
    g_downcast_warn_enabled.store(enable, std::memory_order_relaxed);
  }
  // SPYRE_HAZARD_TRACKER: match flex's BooleanEnvVar grammar exactly, since
  // flex reads the same var. On = {"1","true","t","yes","y"} (case-sensitive);
  // anything else is off. Defaults OFF when unset.
  if (const char* v = std::getenv("SPYRE_HAZARD_TRACKER")) {
    const std::string s(v);
    const bool enable =
        (s == "1" || s == "true" || s == "t" || s == "yes" || s == "y");
    g_hazard_tracker_enabled.store(enable, std::memory_order_relaxed);
  }
}

static std::atomic<int> g_runtime_device{-1};

int runtimeDevice() {
  return g_runtime_device.load();
}

void _startRuntime() {
  SPYRE_RUNTIME_DEBUG() << "starting runtime";
  // Determine logical device index with priority:
  //   1. tls_idx (non-zero) — set via explicit set_device() call
  //   2. LOCAL_RANK env var — set by torchrun per process
  //   3. 0 — single-device / non-torchrun default
  //
  // On this thread tls_idx is initialised to parse_local_rank() at
  // thread-local init time in spyre_guard.cpp (covering cases 2 and 3
  // automatically); threads first used after the runtime started are seeded
  // from runtimeDevice() instead. The if/else
  // here only distinguishes "tls_idx is non-zero (either from TLS init or
  // from a set_device() call)" from "tls_idx is zero". There is no way at
  // this point to distinguish a set_device() call from a LOCAL_RANK-seeded
  // TLS init.
  int logical_device_id = 0;
  int tls_idx = static_cast<int>(SpyreGuardImpl::tls_idx);
  if (tls_idx != 0) {
    logical_device_id = tls_idx;
  } else {
    // parse_local_rank() returns 0 when LOCAL_RANK is unset, and throws on
    // invalid / out-of-range values.
    const c10::DeviceIndex rank = parse_local_rank();
    logical_device_id = static_cast<int>(rank);
    // Match the current (c10) device to the rank so unqualified stream/pool
    // lookups don't fall back to spyre:0.
    SpyreGuardImpl::tls_idx = rank;
  }

  const int num_devices = getVisibleDeviceCount();
  TORCH_CHECK(logical_device_id < num_devices,
              "Device index out of bounds. logical_device_id=",
              logical_device_id, ", number of visible devices=", num_devices);

  // create() never returns null: it returns the singleton or throws.
  flex::RuntimeContext* runtime =
      flex::RuntimeContext::create(logical_device_id);
  init_from_env();
  GlobalRuntime::set(runtime);
  g_runtime_device.store(logical_device_id);
  // SPYRE_HAZARD_TRACKER (read in init_from_env) is latched per stream at
  // creation via track_hazards; nothing to toggle on the runtime here.
  SPYRE_RUNTIME_DEBUG() << "runtime started with logical_device_id "
                        << logical_device_id;
}
void startRuntime() {
  static std::once_flag flag;
  std::call_once(flag, _startRuntime);
}

void freeRuntime() {
  GlobalRuntime::reset();
  g_runtime_device.store(-1);
}

uint32_t encodeConstant(float torch_const, deeptools::DataFormats df) {
  uint32_t sen_const;

  if (df == deeptools::DataFormats::IEEE_FP32) {
    sen_const =
        deeptools::BinaryConvert<uint32_t>(static_cast<float>(torch_const));
  } else {
    sen_const = deeptools::FloatToFp16Bin(torch_const);
  }
  return sen_const;
}

int64_t get_elem_in_stick(c10::ScalarType torch_dtype) {
  auto str_type = torchScalarToString[torch_dtype];
  const auto [sen_dtype_cpu, sen_dtype_dev] =
      stringToDTDataFormatPair(str_type);
  return elems_per_stick(sen_dtype_dev);
}

deeptools::DataFormats get_device_dtype(c10::ScalarType torch_dtype) {
  auto str_type = torchScalarToString[torch_dtype];
  const auto [sen_dtype_cpu, sen_dtype_dev] =
      stringToDTDataFormatPair(str_type);
  return sen_dtype_dev;
}

bool is_supported_dtype(c10::ScalarType dtype) {
  // TODO(kmehant,yoheiueda): Replace this heuristic with a reliable method to
  // determine supported dtypes. Using elems_per_stick can miss certain
  // unsupported dtypes. See #950
  deeptools::DataFormats sen_dtype_dev = get_device_dtype(dtype);
  return sen_dtype_dev != deeptools::DataFormats::INVALID &&
         elems_per_stick(sen_dtype_dev) > 0;
}
int device_count() {
  return getVisibleDeviceCount();
}

}  // namespace spyre

namespace py = pybind11;
PYBIND11_MODULE(_C, m) {
  // Register PrivateUse1 hooks — tells PyTorch the device exists.
  // Loading _C.so does NOT trigger device initialization;
  // start_runtime() must be called explicitly (via _lazy_init()).
  {
    struct SpyreHooksArgs : public at::PrivateUse1HooksArgs {};
    struct SpyreHooksInterface : public at::PrivateUse1HooksInterface {
      SpyreHooksInterface() = default;
      explicit SpyreHooksInterface(SpyreHooksArgs) {}
      ~SpyreHooksInterface() override = default;
      bool hasPrimaryContext(c10::DeviceIndex idx) const override {
        return idx == spyre::SpyreGuardImpl::tls_idx;
      }
      bool isAvailable() const override {
        return true;
      }
      const at::Generator& getDefaultGenerator(
          c10::DeviceIndex device) const override {
        return spyre::detail::getDefaultSpyreGenerator(device);
      }
      at::Generator getNewGenerator(c10::DeviceIndex device) const override {
        return spyre::detail::createSpyreGenerator(device);
      }
      at::Allocator* getPinnedMemoryAllocator() const override {
        return spyre::GetSpyrePinnedAllocator();
      }
      bool isPinnedPtr(const void* data) const override {
        auto* allocator = static_cast<spyre::SpyrePinnedAllocator*>(
            spyre::GetSpyrePinnedAllocator());
        return allocator->isPinnedPtr(data);
      }
    };
    static auto* hooks = new SpyreHooksInterface();
    at::RegisterPrivateUse1HooksInterface(hooks);
  }

  m.doc() = "Spyre C++ bindings";
  m.attr("AIUPTI_ACTIVITY_NAME_MAX_BYTES") =
      py::int_(spyre::kAIUptiActivityNameMaxBytes);
  m.def("register_kernel_provenance", &spyre::registerKernelProvenance,
        py::arg("event_base_name"), py::arg("debug_handle_ids"),
        "Register direct debug-handle IDs for a provenance-aware event name");
  m.def(
      "lookup_kernel_provenance",
      [](const std::string& key) -> py::object {
        const auto ids = spyre::lookupKernelProvenance(key);
        if (ids == nullptr) {
          return py::none();
        }
        return py::cast(*ids);
      },
      py::arg("key"), "Return registered debug-handle IDs without mutation");
  m.def(
      "lookup_bundle_dir_prefix",
      [](const std::string& name_base) -> py::object {
        const auto sdsc_bundle_dir_prefix =
            spyre::lookupBundleDirPrefix(name_base);
        if (sdsc_bundle_dir_prefix.empty()) {
          return py::none();
        }
        return py::cast(sdsc_bundle_dir_prefix);
      },
      py::arg("name_base"),
      "Return the SDSC bundle directory prefix for an activity name base");
  m.def("activity_name_base", &spyre::activityNameBase,
        py::arg("profiler_event_name"),
        "Return the activity base name from the profiler event name");
  m.def(
      "kernel_provenance_registry_stats",
      []() {
        const auto stats = spyre::kernelProvenanceRegistryStats();
        py::dict result;
        result["entries"] = stats.entries;
        result["hits"] = stats.hits;
        result["misses"] = stats.misses;
        result["conflicts"] = stats.conflicts;
        return result;
      },
      "Return process-lifetime kernel provenance registry counters");
  m.def("extract_kernel_provenance_key", &spyre::extractKernelProvenanceKey,
        py::arg("event_name"),
        "Extract a canonical bundle key from a Spyre profiler event name");
  m.def("start_runtime", &spyre::startRuntime);
  m.def("free_runtime", &spyre::freeRuntime);
  m.def("device_count", &spyre::getVisibleDeviceCount);
  m.def("encode_constant", &spyre::encodeConstant);
  m.def(
      "_correction_upload_stats",
      []() {
        const spyre::CorrectionUploadStats stats =
            spyre::correction_upload_stats();
        py::dict result;
        result["launches"] = stats.launches;
        result["prefixed"] = stats.prefixed;
        result["bytes_full"] = stats.bytes_full;
        result["bytes_sent"] = stats.bytes_sent;
        return result;
      },
      "Process-lifetime counters of program-correction uploads: host-compute "
      "launches, uploads cut to the current trip count, bytes held by the "
      "correction regions and bytes uploaded");
  m.def(
      "_correction_reads_inputs",
      [](const std::string& hcm_json) {
        return spyre::correctionReadsInputs(nlohmann::json::parse(hcm_json));
      },
      py::arg("hcm_json"),
      "Per host-compute input slot of a ComputeOnHost command's Hcm (JSON "
      "text), whether its symbol definitions read that slot; empty when the "
      "metadata lacks the fields. The loop-prefix gate's input, for tests");

  // Initialize logging bindings
  torch_spyre::logging::init_logging_bindings(m);

  // Register the native scratchpad layout packer accelerator.
  torch_spyre::scratchpad::register_perm_layout_native(m);
  spyre::register_layout_guard(m);

  py::enum_<spyre::ElementArrangement>(m, "ElementArrangement")
      .value("STANDARD", spyre::ElementArrangement::STANDARD)
      .value("DL16_TO_FP32", spyre::ElementArrangement::DL16_TO_FP32)
      .value("QFP8CH", spyre::ElementArrangement::QFP8CH)
      .value("EXX2", spyre::ElementArrangement::EXX2)
      .value("FP32_TO_DL16", spyre::ElementArrangement::FP32_TO_DL16)
      .value("QFP8WT", spyre::ElementArrangement::QFP8WT);

  auto valid_elements_to_pydict =
      [](const std::map<std::vector<int64_t>, int64_t>& ve) {
        py::dict result;
        for (const auto& [dims, count] : ve) {
          result[py::tuple(py::cast(dims))] = count;
        }
        return result;
      };

  py::class_<spyre::SpyreTensorLayout> dci_cls(m, "SpyreTensorLayout");

  py::enum_<flex::PoolBackend>(m, "PoolBackend")
      .value("HostDram", flex::PoolBackend::HostDram);

  py::enum_<flex::PoolState>(m, "PoolState")
      .value("Initializing", flex::PoolState::Initializing)
      .value("Ready", flex::PoolState::Ready)
      .value("Destroying", flex::PoolState::Destroying);

  py::enum_<flex::PoolStatus>(m, "PoolStatus")
      .value("Ok", flex::PoolStatus::Ok)
      .value("NotFound", flex::PoolStatus::NotFound)
      .value("AlreadyExists", flex::PoolStatus::AlreadyExists)
      .value("Initializing", flex::PoolStatus::Initializing)
      .value("Destroying", flex::PoolStatus::Destroying)
      .value("PoolBusy", flex::PoolStatus::PoolBusy)
      .value("StaleGeneration", flex::PoolStatus::StaleGeneration)
      .value("ConfigurationMismatch", flex::PoolStatus::ConfigurationMismatch)
      .value("ResourceError", flex::PoolStatus::ResourceError);

  // PoolConfig has no constructor, so build it in a factory. compatibility
  // is an opaque tag; expose it as bytes rather than pybind's list[int].
  py::class_<flex::PoolConfig>(m, "PoolConfig")
      .def(py::init([](std::string name, size_t num_slots, size_t slot_bytes,
                       flex::PoolBackend backend,
                       const py::bytes& compatibility) {
             flex::PoolConfig config;
             config.name = std::move(name);
             config.backend = backend;
             config.num_slots = num_slots;
             config.slot_bytes = slot_bytes;
             const std::string tag = compatibility;
             config.compatibility.assign(tag.begin(), tag.end());
             return config;
           }),
           py::arg("name"), py::arg("num_slots"), py::arg("slot_bytes"),
           py::arg("backend") = flex::PoolBackend::HostDram,
           py::arg("compatibility") = py::bytes())
      .def_readwrite("name", &flex::PoolConfig::name)
      .def_readwrite("backend", &flex::PoolConfig::backend)
      .def_readwrite("num_slots", &flex::PoolConfig::num_slots)
      .def_readwrite("slot_bytes", &flex::PoolConfig::slot_bytes)
      .def_property(
          "compatibility",
          [](const flex::PoolConfig& config) {
            return py::bytes(
                reinterpret_cast<const char*>(config.compatibility.data()),
                config.compatibility.size());
          },
          [](flex::PoolConfig& config, const py::bytes& compatibility) {
            const std::string tag = compatibility;
            config.compatibility.assign(tag.begin(), tag.end());
          });

  // Returned by create_pool()/open_pool(). Picklable so a delegator can send
  // it to workers; attach_pool() re-checks it against the pool either way.
  py::class_<flex::PoolDescriptor>(m, "PoolDescriptor")
      .def_readonly("name", &flex::PoolDescriptor::name)
      .def_readonly("generation", &flex::PoolDescriptor::generation)
      .def_readonly("state", &flex::PoolDescriptor::state)
      .def_readonly("config", &flex::PoolDescriptor::config)
      .def(py::pickle(
          [](const flex::PoolDescriptor& descriptor) {  // __getstate__
            // If the pickle format changes, then update
            // kPoolDescriptorPickleVersion but keep the tuple as the returned
            // object and the first element to be the version
            const flex::PoolConfig& config = descriptor.config;
            return py::make_tuple(
                spyre::kPoolDescriptorPickleVersion, descriptor.name,
                descriptor.generation, static_cast<uint32_t>(descriptor.state),
                config.name, static_cast<uint32_t>(config.backend),
                config.num_slots, config.slot_bytes,
                py::bytes(
                    reinterpret_cast<const char*>(config.compatibility.data()),
                    config.compatibility.size()));
          },
          [](py::tuple t) {  // __setstate__
            if (t.size() == 0) {
              throw py::value_error(
                  "Invalid PoolDescriptor pickle: empty state");
            }
            int32_t version = t[0].cast<int32_t>();
            if (version != spyre::kPoolDescriptorPickleVersion) {
              throw py::value_error(
                  "Unsupported PoolDescriptor pickle version; it was pickled "
                  "by a different torch_spyre build");
            }
            // Version 1: (version, name, generation, state, config name,
            // backend, num_slots, slot_bytes, compatibility)
            if (t.size() != 9) {
              throw py::value_error(
                  "Invalid PoolDescriptor pickle v1: wrong tuple size");
            }
            // Reject values outside the enums instead of casting them blindly
            const uint32_t state = t[3].cast<uint32_t>();
            const uint32_t backend = t[5].cast<uint32_t>();
            if (state < static_cast<uint32_t>(flex::PoolState::Initializing) ||
                state > static_cast<uint32_t>(flex::PoolState::Destroying)) {
              throw py::value_error(
                  "Invalid PoolDescriptor pickle v1: unknown state");
            }
            if (backend != static_cast<uint32_t>(flex::PoolBackend::HostDram)) {
              throw py::value_error(
                  "Invalid PoolDescriptor pickle v1: unknown backend");
            }
            flex::PoolDescriptor descriptor;
            descriptor.name = t[1].cast<std::string>();
            descriptor.generation = t[2].cast<uint64_t>();
            descriptor.state = static_cast<flex::PoolState>(state);
            descriptor.config.name = t[4].cast<std::string>();
            descriptor.config.backend = static_cast<flex::PoolBackend>(backend);
            descriptor.config.num_slots = t[6].cast<size_t>();
            descriptor.config.slot_bytes = t[7].cast<size_t>();
            const std::string tag = t[8].cast<std::string>();
            descriptor.config.compatibility.assign(tag.begin(), tag.end());
            return descriptor;
          }));

  // smart_holder lets detach_pool() take the pool's unique_ptr back from
  // Python, which flex::detachPool() requires.
  py::classh<flex::SharedPool>(m, "SharedPool")
      .def("slot_count", &flex::SharedPool::slotCount)
      .def("slot_bytes", &flex::SharedPool::slotBytes)
      .def("name", &flex::SharedPool::name)
      .def("total_bytes", &flex::SharedPool::totalBytes);

  // (status, descriptor), with None for the descriptor on failure, like
  // attach_pool(). Builds Python objects, so call it with the GIL held.
  auto descriptor_result =
      [](const flex::PoolDescriptorResult& result) -> py::tuple {
    if (result.status != flex::PoolStatus::Ok) {
      return py::make_tuple(result.status, py::none());
    }
    return py::make_tuple(result.status, result.descriptor);
  };

  // Delegator side: no device needed. createPool() and destroyPool() wait on
  // a per-name lock another process may hold, so release the GIL.
  m.def(
      "create_pool",
      [descriptor_result](const flex::PoolConfig& config) {
        // Copy while holding the GIL: once it is released, another thread
        // could modify the Python object flex is reading.
        const flex::PoolConfig config_copy = config;
        flex::PoolDescriptorResult result;
        {
          py::gil_scoped_release release;
          result = flex::createPool(config_copy);
        }
        return descriptor_result(result);
      },
      py::arg("config"));
  m.def(
      "open_pool",
      [descriptor_result](const std::string& name) {
        flex::PoolDescriptorResult result;
        {
          py::gil_scoped_release release;
          result = flex::openPool(name);
        }
        return descriptor_result(result);
      },
      py::arg("name"));
  m.def(
      "destroy_pool",
      [](const flex::PoolDescriptor& descriptor) {
        // Copy while holding the GIL, as in create_pool().
        const flex::PoolDescriptor descriptor_copy = descriptor;
        py::gil_scoped_release release;
        return flex::destroyPool(descriptor_copy);
      },
      py::arg("descriptor"));

  // Worker side: attaching pins the data segment for this process's device.
  m.def(
      "attach_pool",
      [](const flex::PoolDescriptor& descriptor) {
        spyre::startRuntime();
        // Copy while holding the GIL, as in create_pool().
        const flex::PoolDescriptor descriptor_copy = descriptor;
        flex::AttachResult result;
        {
          // Release the GIL for attachPool; the closing brace takes it back
          // before py::make_tuple() below touches Python objects.
          py::gil_scoped_release release;
          result =
              flex::attachPool(spyre::GlobalRuntime::get(), descriptor_copy);
        }
        return py::make_tuple(result.status, std::move(result.pool));
      },
      py::arg("descriptor"));
  // Takes the pool's unique_ptr out of the Python object (see SharedPool
  // above); any later use of that object raises. Detaching an already
  // detached pool does nothing, like closing a closed file.
  m.def(
      "detach_pool",
      [](const py::object& pool) {
        // Take the pool out of the Python object while holding the GIL.
        std::unique_ptr<flex::SharedPool> owned;
        try {
          owned = py::cast<std::unique_ptr<flex::SharedPool>>(pool);
        }
        catch (const py::value_error&) {
          // smart_holder reports an already detached handle as value_error.
          return;
        }
        // Unpinning and unmapping a large pool can take a while; let other
        // Python threads run meanwhile.
        py::gil_scoped_release release;
        flex::detachPool(std::move(owned));
      },
      py::arg("pool"));

  dci_cls.def_readonly("device_size", &spyre::SpyreTensorLayout::device_size)
      .def_readonly("stride_map", &spyre::SpyreTensorLayout::stride_map)
      .def_readonly("device_dtype", &spyre::SpyreTensorLayout::device_dtype)
      .def_readonly("element_arrangement",
                    &spyre::SpyreTensorLayout::element_arrangement)
      .def_property_readonly(
          "valid_elements",
          [valid_elements_to_pydict](const spyre::SpyreTensorLayout& stl) {
            return valid_elements_to_pydict(stl.valid_elements);
          })
      .def("with_element_arrangement",
           &spyre::SpyreTensorLayout::with_element_arrangement,
           py::arg("element_arrangement"))
      .def("__str__",
           [](const spyre::SpyreTensorLayout& c) { return c.toString(); })
      .def("__repr__",
           [](const spyre::SpyreTensorLayout& c) { return c.toString(); })
      .def("elems_per_stick", &spyre::SpyreTensorLayout::elems_per_stick)
      .def(py::self == py::self)
      .def("equals_ignoring_valid_elements",
           &spyre::SpyreTensorLayout::equals_ignoring_valid_elements,
           py::arg("other"))
      .def("__hash__",
           [](const spyre::SpyreTensorLayout& c) {
             return std::hash<spyre::SpyreTensorLayout>{}(c);
           })
      .def(py::init<std::vector<int64_t>, c10::ScalarType>(),
           py::arg("host_size"), py::arg("dtype"))
      .def(py::init<std::vector<int64_t>, std::vector<int64_t>, c10::ScalarType,
                    std::vector<int32_t>, spyre::ElementArrangement>(),
           py::arg("host_size"), py::arg("host_strides"), py::arg("dtype"),
           py::arg("dim_order"),
           py::arg("element_arrangement") = spyre::ElementArrangement::STANDARD)
      .def(py::init<std::vector<int64_t>, std::vector<int64_t>,
                    deeptools::DataFormats,
                    std::map<std::vector<int64_t>, int64_t>,
                    spyre::ElementArrangement>(),
           py::arg("device_size"), py::arg("stride_map"),
           py::arg("device_dtype"), py::arg("valid_elements"),
           py::arg("element_arrangement") = spyre::ElementArrangement::STANDARD)
      .def(py::pickle(
          [valid_elements_to_pydict](
              const spyre::SpyreTensorLayout& p) {  // __getstate__
            // Return a tuple that fully encodes the state of the object
            // If the pickle format changes, then update
            // kSpyreTensorLayoutPickleVersion but keep the tuple as the
            // returned object and the first element to be the
            // kSpyreTensorLayoutPickleVersion
            return py::make_tuple(spyre::kSpyreTensorLayoutPickleVersion,
                                  p.device_size, p.stride_map, p.device_dtype,
                                  p.element_arrangement,
                                  valid_elements_to_pydict(p.valid_elements));
          },
          [](py::tuple t) {  // __setstate__
            int32_t version = t[0].cast<int32_t>();
            if (version == 1) {
              // Version 1 had: (version, device_size, dim_map, stride_map,
              // device_dtype) — discard dim_map
              if (t.size() != 5) {
                throw py::value_error(
                    "Invalid SpyreTensorLayout pickle v1: wrong tuple size");
              }
              return spyre::SpyreTensorLayout(
                  t[1].cast<std::vector<int64_t>>(),
                  t[3].cast<std::vector<int64_t>>(),
                  t[4].cast<deeptools::DataFormats>(), {});
            } else if (version == 2) {
              // Version 2: (version, device_size, stride_map, device_dtype)
              if (t.size() != 4) {
                throw py::value_error(
                    "Invalid SpyreTensorLayout pickle v2: wrong tuple size");
              }
              return spyre::SpyreTensorLayout(
                  t[1].cast<std::vector<int64_t>>(),
                  t[2].cast<std::vector<int64_t>>(),
                  t[3].cast<deeptools::DataFormats>(), {});
            } else if (version == 3) {
              // Version 3: (version, device_size, stride_map, device_dtype,
              // element_arrangement) — stride_map may contain legacy -1
              // entries, which the constructor normalizes to 0
              if (t.size() != 5) {
                throw py::value_error(
                    "Invalid SpyreTensorLayout pickle v3: wrong tuple size");
              }
              return spyre::SpyreTensorLayout(
                  t[1].cast<std::vector<int64_t>>(),
                  t[2].cast<std::vector<int64_t>>(),
                  t[3].cast<deeptools::DataFormats>(), {},
                  t[4].cast<spyre::ElementArrangement>());
            } else if (version == 4 || version == 5) {
              // Version 4: (version, device_size, stride_map, device_dtype,
              // element_arrangement, valid_elements); stride_map may contain
              // legacy -1 entries. Version 5: same layout, written with 0 in
              // place of -1. The constructor normalizes -1 to 0 for both.
              if (t.size() != 6) {
                throw py::value_error("Invalid SpyreTensorLayout pickle v" +
                                      std::to_string(version) +
                                      ": wrong tuple size");
              }
              return spyre::SpyreTensorLayout(
                  t[1].cast<std::vector<int64_t>>(),
                  t[2].cast<std::vector<int64_t>>(),
                  t[3].cast<deeptools::DataFormats>(),
                  t[5].cast<std::map<std::vector<int64_t>, int64_t>>(),
                  t[4].cast<spyre::ElementArrangement>());
            } else {
              throw py::value_error(
                  "Unsupported SpyreTensorLayout pickle version: " +
                  std::to_string(version));
            }
          }));
  m.def(
      "spyre_empty_with_layout",
      [](c10::IntArrayRef size, c10::IntArrayRef stride, c10::ScalarType dtype,
         spyre::SpyreTensorLayout device_layout,
         std::optional<c10::Device> device,
         std::optional<std::map<int64_t, std::tuple<int64_t, int64_t, int64_t>>>
             reserved_dims) {
        // Python passes {dim: (min, max, granularity)}; convert it to
        // ReservedDimInfo. get_reserved_dims does the reverse conversion.
        std::optional<std::map<int64_t, spyre::ReservedDimInfo>> typed;
        if (reserved_dims.has_value()) {
          typed.emplace();
          for (const auto& [dim, t] : *reserved_dims) {
            (*typed)[dim] = spyre::ReservedDimInfo{
                std::get<0>(t), std::get<1>(t), std::get<2>(t)};
          }
        }
        return spyre::spyre_empty_with_layout(size, stride, dtype,
                                              device_layout, device, typed);
      },
      py::arg("size"), py::arg("stride"), py::arg("dtype"),
      py::arg("device_layout"), py::arg("device") = py::none(),
      py::arg("reserved_dims") = py::none(),
      "Allocate a Spyre tensor with an explicit device layout. If "
      "`reserved_dims` ({dim: (min, max, granularity)}) is given it is "
      "stamped on the tensor so get_reserved_dims() returns it.");
  m.def("spyre_empty_reserved", &spyre::spyre_empty_reserved, py::arg("size"),
        py::arg("stride"), py::arg("dtype"), py::arg("dim"),
        py::arg("min_size"), py::arg("max_size"), py::arg("granularity"),
        "Allocate a Spyre tensor whose physical layout/storage are sized "
        "for dim `dim` == `max_size`, while its logical (PyTorch-visible) "
        "size/stride stay at `size`/`stride`. `min_size`/`granularity` are "
        "stored on the tensor for the runtime resize_ guard to check. "
        "Backs tensor.to(\"spyre\", dynamic={dim: {min, max, "
        "granularity}}).");
  m.def("spyre_empty_reserved_with_layout",
        &spyre::spyre_empty_reserved_with_layout, py::arg("size"),
        py::arg("stride"), py::arg("dtype"), py::arg("device_layout"),
        py::arg("dim"), py::arg("min_size"), py::arg("max_size"),
        py::arg("granularity"),
        "spyre_empty_reserved with an explicit device layout. The layout "
        "describes the buffer at `max_size`: the reserved host dimension must "
        "occupy one whole device dimension, not the stick-elements one, with "
        "extent `max_size`. Backs tensor.to(\"spyre\", dynamic={...}, "
        "device_layout=...).");
  m.def("empty_with_layout", &spyre::py_empty_with_layout);
  m.def("as_strided_with_layout", &spyre::as_strided_with_layout);
  m.def("reinterpret_tensor", &spyre::reinterpret_tensor);
  m.def("reinterpret_tensor_with_layout",
        &spyre::reinterpret_tensor_with_layout);

  py::enum_<deeptools::DataFormats>(m, "DataFormats")
      .value("SEN169_FP16", deeptools::DataFormats::SEN169_FP16)
      .value("IEEE_FP32", deeptools::DataFormats::IEEE_FP32)
      .value("INVALID", deeptools::DataFormats::INVALID)
      .value("SEN143_FP8", deeptools::DataFormats::SEN143_FP8)
      .value("SEN152_FP8", deeptools::DataFormats::SEN152_FP8)
      .value("SEN153_FP9", deeptools::DataFormats::SEN153_FP9)
      .value("SENINT2", deeptools::DataFormats::SENINT2)
      .value("SENINT4", deeptools::DataFormats::SENINT4)
      .value("SENINT8", deeptools::DataFormats::SENINT8)
      .value("SENINT16", deeptools::DataFormats::SENINT16)
      .value("SENINT24", deeptools::DataFormats::SENINT24)
      .value("IEEE_INT64", deeptools::DataFormats::IEEE_INT64)
      .value("IEEE_INT32", deeptools::DataFormats::IEEE_INT32)
      .value("SENUINT32", deeptools::DataFormats::SENUINT32)
      .value("SENUINT2", deeptools::DataFormats::SENUINT2)
      .value("IEEE_FP16", deeptools::DataFormats::IEEE_FP16)
      .value("BOOL", deeptools::DataFormats::BOOL)
      .value("BFLOAT16", deeptools::DataFormats::BFLOAT16)
      .value("SEN18F_FP24", deeptools::DataFormats::SEN18F_FP24)
      .def("elems_per_stick", [](const deeptools::DataFormats& df) {
        return spyre::elems_per_stick(df);
      });

  m.def("get_spyre_tensor_layout", &spyre::get_spyre_tensor_layout);
  m.def("get_device_size_in_bytes",
        py::overload_cast<const spyre::SpyreTensorLayout&>(
            &spyre::get_device_size_in_bytes),
        py::arg("layout"),
        "Return padded storage bytes for a layout with known device geometry.");
  m.def("get_device_size_in_bytes",
        py::overload_cast<const std::vector<int64_t>&,
                          const deeptools::DataFormats&>(
            &spyre::get_device_size_in_bytes),
        py::arg("device_size"), py::arg("device_dtype"),
        "Return whole-stick storage bytes; reject undefined format geometry.");
  m.def("set_spyre_tensor_layout", &spyre::set_spyre_tensor_layout);
  m.def("get_spyre_tensor_sizes", &spyre::get_spyre_tensor_sizes);
  m.def("get_spyre_tensor_strides", &spyre::get_spyre_tensor_strides);
  m.def(
      "get_reserved_dims",
      [](const at::Tensor& tensor)
          -> std::optional<std::map<int64_t, std::map<std::string, int64_t>>> {
        // The dict-of-strings conversion lives here, at the Python
        // boundary, rather than in spyre::get_reserved_dims itself -- a
        // C++ caller of that function gets the typed ReservedDimInfo
        // struct with compile-time field checking, not string lookups
        // into a dict it has to spell correctly.
        auto reserved = spyre::get_reserved_dims(tensor);
        if (!reserved.has_value()) {
          return std::nullopt;
        }
        std::map<int64_t, std::map<std::string, int64_t>> result;
        for (const auto& [dim, info] : *reserved) {
          result[dim] = {{"min", info.min},
                         {"max", info.max},
                         {"granularity", info.granularity}};
        }
        return result;
      },
      py::arg("tensor"),
      "Return {dim: {'min', 'max', 'granularity'}} for a tensor.to("
      "\"spyre\", dynamic=...) reservation, or None. Never raises, even "
      "for a non-Spyre tensor.");
  m.def("get_downcast_warning", &spyre::get_downcast_warn_enabled,
        "Return whether downcast warnings are enabled.");
  m.def("set_downcast_warning", &spyre::set_downcast_warn_enabled,
        "Enable/disable downcast warnings for this process.");
  m.def("get_hazard_tracker_enabled", &spyre::get_hazard_tracker_enabled,
        "Whether the flex per-region hazard tracker is enabled.");
  m.def("get_elem_in_stick", &spyre::get_elem_in_stick);
  m.def("get_device_dtype", &spyre::get_device_dtype);

  // RNG functions
  m.def("manual_seed", &spyre::manual_seed, py::arg("seed"),
        py::arg("device") = -1);
  m.def("manual_seed_all", &spyre::manual_seed_all, py::arg("seed"));
  m.def("get_rng_state", &spyre::get_rng_state, py::arg("device") = -1);
  m.def("set_rng_state", &spyre::set_rng_state, py::arg("new_state"),
        py::arg("device") = -1);
  m.def("initial_seed", &spyre::initial_seed, py::arg("device") = -1);
  m.def("_get_default_generator", &spyre::detail::getDefaultSpyreGenerator,
        py::arg("device") = -1);

  // Memory copy function
  // Lets go of the GIL while it runs, so other Python threads (for example
  // the threaded weight upload in model_utils) can run at the same time. Most
  // of the time goes to turning the host data into the device format.
  // spyre_copy_from does not use any Python object.
  m.def("copy_tensor", &spyre::spyre_copy_from,
        "Copy tensor between host and device using DMA. A non_blocking H2D "
        "copy returns before the DMA completes: a pageable source may be "
        "modified at once, a pinned one only after synchronize().",
        py::arg("self"), py::arg("dst"), py::arg("non_blocking") = false,
        py::call_guard<py::gil_scoped_release>());

  // Single KV page copy
  m.def("copy_kv_page_raw", &spyre::copy_kv_page_raw,
        "Copy one KV cache page between a shared pool slot and the device.\n\n"
        "The copy is byte-exact (no dtype or layout conversion) and blocks "
        "until the DMA finishes.\n\n"
        "Args:\n"
        "    cache: The full KV cache on Spyre, rank 4 and row-major, either "
        "slot-major or head-major, with pages on dim 0 so that one page is a "
        "contiguous range. Pass the whole cache, not a page view.\n"
        "    block_id: Index of the page to copy.\n"
        "    pool: Attached SharedPool that holds the slot. Don't detach it "
        "from another thread while the copy runs.\n"
        "    slot_id: Slot to copy to or from; flex rejects one past the "
        "pool's slot_count. The caller decides which process uses which slot; "
        "nothing here stops two processes from writing the same slot.\n"
        "    to_device: True copies the slot into the page (H2D), False "
        "copies the page into the slot (D2H).",
        py::arg("cache"), py::arg("block_id"), py::arg("pool"),
        py::arg("slot_id"), py::arg("to_device"),
        py::call_guard<py::gil_scoped_release>());

  // Device-side fill using FillDMA (no host buffer or H2D copy)
  m.def("fill_tensor", &spyre::spyre_fill_tensor,
        "Fill a spyre tensor with a scalar value using device-side FillDMA",
        py::arg("self"), py::arg("value"));

  // Read-only view of a device tensor's CompositeAddress (chunk geometry).
  // The handle keeps the source tensor's allocation alive for its lifetime.
  py::class_<spyre::CompositeChunkInfo>(m, "CompositeChunkInfo")
      .def_readonly("region_id", &spyre::CompositeChunkInfo::region_id)
      .def_readonly("offset", &spyre::CompositeChunkInfo::offset)
      .def_readonly("size", &spyre::CompositeChunkInfo::size)
      .def_readonly("domain_id", &spyre::CompositeChunkInfo::domain_id)
      .def("__repr__", [](const spyre::CompositeChunkInfo& c) {
        return "<CompositeChunkInfo region_id=" + std::to_string(c.region_id) +
               " offset=" + std::to_string(c.offset) +
               " size=" + std::to_string(c.size) +
               " domain_id=" + std::to_string(c.domain_id) + ">";
      });

  py::class_<spyre::CompositeAddressHandle>(m, "CompositeAddressHandle")
      .def_property_readonly("total_size",
                             &spyre::CompositeAddressHandle::total_size,
                             "Total physical (padded/tiled) byte size of the "
                             "allocation")
      .def_property_readonly("num_chunks",
                             &spyre::CompositeAddressHandle::num_chunks,
                             "Number of device chunks the allocation spans")
      .def("chunks", &spyre::CompositeAddressHandle::chunks,
           "Per-chunk geometry, in order")
      .def("__eq__",
           [](const spyre::CompositeAddressHandle& a,
              const spyre::CompositeAddressHandle& b) {
             return a.chunks() == b.chunks();
           })
      .def("__ne__", [](const spyre::CompositeAddressHandle& a,
                        const spyre::CompositeAddressHandle& b) {
        return a.chunks() != b.chunks();
      });

  m.def("get_composite_address", &spyre::get_composite_address_handle,
        "Return a read-only handle over the device address backing a Spyre "
        "tensor's storage; the handle keeps that allocation alive",
        py::arg("tensor"));

  // Stream management functions
  m.def("get_stream_from_pool", &spyre::getStreamFromPool, py::arg("device"),
        py::arg("priority") = 0,
        "Get a stream from the pool with specified device and priority");

  m.def("current_stream", &spyre::getCurrentStream, py::arg("device"),
        "Get the current stream for a device");

  m.def("set_current_stream", &spyre::setCurrentStream, py::arg("stream"),
        "Set the current stream and return the previous one");

  m.def("default_stream", &spyre::getDefaultStream, py::arg("device"),
        "Get the default stream for a device");

  m.def("host_compute_stream", &spyre::getHostComputeStream, py::arg("device"),
        "Get a host compute stream for a device (round-robin)");

  m.def("host_compute_stream_by_id", &spyre::getHostComputeStreamById,
        py::arg("id"), py::arg("device"),
        "Get a specific host compute stream by stream ID");

  m.def("synchronize", &spyre::synchronizeDevice,
        py::arg("device") = py::none(), "Synchronize a device or all devices");

  // Expose SpyreStream class to Python
  py::class_<spyre::SpyreStream>(m, "_SpyreStreamBase")
      .def("synchronize", &spyre::SpyreStream::synchronize,
           "Wait for all operations on this stream to complete")
      .def("query", &spyre::SpyreStream::query,
           "Check if all operations on this stream have completed")
      .def("device", &spyre::SpyreStream::device,
           "Get the device associated with this stream")
      .def("id", &spyre::SpyreStream::id, "Get the stream ID")
      .def("priority", &spyre::SpyreStream::priority, "Get the stream priority")
      .def("__repr__", [](const spyre::SpyreStream& stream) {
        return "<torch_spyre.Stream device=" +
               std::to_string(stream.device().index()) +
               " id=" + std::to_string(stream.id()) + ">";
      });
  m.def("set_device", [](int idx) {
    int count = spyre::device_count();
    TORCH_CHECK(idx >= 0 && idx < count, "Device index ", idx,
                " out of range [0, ", count, ")");
    c10::impl::getDeviceGuardImpl(c10::DeviceType::PrivateUse1)
        ->setDevice(c10::Device(c10::DeviceType::PrivateUse1,
                                static_cast<c10::DeviceIndex>(idx)));
  });
  m.def("current_device", []() {
    return c10::impl::getDeviceGuardImpl(c10::DeviceType::PrivateUse1)
        ->getDevice()
        .index();
  });
  m.def("device_count", &spyre::device_count);

#ifdef USE_SPYRE_CCL
  // Spyre CCL distributed backend
  m.def("createSpyreCCLBackend", &c10d::SpyreCCLBackend::createSpyreCCLBackend,
        "Create the Spyre Collective Library Backend object");
#endif

  py::class_<spyre::JobPlan>(m, "JobPlan")
      .def(
          "num_steps",
          [](const spyre::JobPlan& plan) { return plan.steps.size(); },
          "Get the number of steps in the JobPlan")
      .def(
          "job_allocation_size",
          [](const spyre::JobPlan& plan) {
            return plan.job_allocation.at(0).total_size();
          },
          "Get the size of the static job allocation")
      .def(
          "dynamic_size",
          [](const spyre::JobPlan& plan) { return plan.dynamic_size; },
          "Get the size of the job's dynamic allocation, which is allocated "
          "and freed per execution (0 if the job has no dynamic region)")
      .def(
          "get_step_type",
          [](const spyre::JobPlan& plan, size_t idx) {
            TORCH_CHECK(idx < plan.steps.size(), "Step index out of range");
            // Single source of truth for step-type identification (also used by
            // the P2-14 ordering validator). Returns
            // HostCompute/H2D/D2H/Compute or Unknown.
            return spyre::stepKindName(spyre::classifyStep(*plan.steps[idx]));
          },
          py::arg("idx"), "Get the type of step at the given index")
      .def(
          "get_step_pipeline_barrier",
          [](const spyre::JobPlan& plan, size_t idx) {
            TORCH_CHECK(idx < plan.steps.size(), "Step index out of range");
            return plan.steps[idx]->getPipelineBarrier();
          },
          py::arg("idx"),
          "Get the pipeline_barrier flag for the step at the given index")
      .def(
          "get_step_stream_role",
          [](const spyre::JobPlan& plan, size_t idx) {
            TORCH_CHECK(idx < plan.steps.size(), "Step index out of range");
            return plan.steps[idx]->role() == spyre::StreamRole::Prep ? "Prep"
                                                                      : "Dev";
          },
          py::arg("idx"),
          "Get the stream role (Prep/Dev) for the step at the given index")
      .def(
          "get_step_name",
          [](const spyre::JobPlan& plan,
             size_t idx) -> std::optional<std::string> {
            TORCH_CHECK(idx < plan.steps.size(), "Step index out of range");
            const auto* compute =
                dynamic_cast<const spyre::JobPlanStepCompute*>(
                    plan.steps[idx].get());
            if (compute == nullptr) {
              return std::nullopt;
            }
            return compute->getName();
          },
          py::arg("idx"),
          "Get the profiler-visible name for a compute step, or None")
      .def("__repr__", [](const spyre::JobPlan& plan) {
        return "<JobPlan steps=" + std::to_string(plan.steps.size()) +
               " job_allocation_size=" +
               std::to_string(plan.job_allocation.at(0).total_size()) +
               " dynamic_size=" + std::to_string(plan.dynamic_size) +
               " expected_inputs=" +
               std::to_string(plan.expected_input_shapes.size()) +
               " pinned_buffers=" + std::to_string(plan.pinned_buffers.size()) +
               ">";
      });
  // Symbolic argument payload types
  py::enum_<spyre::SymbolicArgKind>(m, "SymbolicArgKind")
      .value("kAddress", spyre::SymbolicArgKind::kAddress)
      .value("kDimension", spyre::SymbolicArgKind::kDimension)
      .value("kShardAddress", spyre::SymbolicArgKind::kShardAddress)
      .value("kReplicaAddress", spyre::SymbolicArgKind::kReplicaAddress);

  py::class_<spyre::SymbolicArg>(m, "SymbolicArg")
      .def(py::init([](spyre::SymbolicArgKind kind, int64_t tensor_id,
                       int64_t dim_index, int64_t value, int64_t num_shards,
                       int64_t granularity, int64_t max_value,
                       bool outermost_loop) {
             return spyre::SymbolicArg{kind,      tensor_id,     dim_index,
                                       value,     num_shards,    granularity,
                                       max_value, outermost_loop};
           }),
           py::arg("kind"), py::arg("tensor_id"),
           py::arg("dim_index") = int64_t{-1}, py::arg("value") = int64_t{-1},
           py::arg("num_shards") = int64_t{-1},
           py::arg("granularity") = int64_t{-1},
           py::arg("max_value") = int64_t{-1},
           py::arg("outermost_loop") = false)
      .def_readwrite("granularity", &spyre::SymbolicArg::granularity)
      .def_readwrite("max_value", &spyre::SymbolicArg::max_value)
      .def_readwrite("outermost_loop", &spyre::SymbolicArg::outermost_loop)
      .def_readwrite("num_shards", &spyre::SymbolicArg::num_shards)
      .def_readwrite("kind", &spyre::SymbolicArg::kind)
      .def_readwrite("value", &spyre::SymbolicArg::value)
      .def_readwrite("tensor_id", &spyre::SymbolicArg::tensor_id)
      .def_readwrite("dim_index", &spyre::SymbolicArg::dim_index)
      .def("__repr__", [](const spyre::SymbolicArg& a) {
        return "<SymbolicArg kind=" +
               std::to_string(static_cast<int32_t>(a.kind)) +
               " tensor_id=" + std::to_string(a.tensor_id) +
               " dim_index=" + std::to_string(a.dim_index) + ">";
      });

  m.def("prepare_kernel", &spyre::prepareKernel, py::arg("spyrecode_dir"),
        py::arg("stream") = nullptr,
        py::arg("profiler_event_name") = std::nullopt,
        py::arg("sdsc_bundle_dir_prefix") = std::string{},
        "Prepare a kernel from a SpyreCode directory and return a JobPlan.\n\n"
        "Args:\n"
        "    spyrecode_dir (str): Path to the SpyreCode directory\n"
        "    stream (SpyreStream, optional): Stream to use for initialization "
        "transfers.\n"
        "        If None, uses the current stream. Defaults to None.\n"
        "    profiler_event_name (str, optional): Bounded base name for "
        "profiler-visible compute events. Defaults to None.\n"
        "    sdsc_bundle_dir_prefix (str, optional): Prefix of the SDSC "
        "bundle directory name; emitted as args.sdsc_bundle_dir_prefix in "
        "profiler traces.  Use 16 characters (the first 16 characters of the "
        "lowercase base32 cache key, a SHA-256 digest) on the cached path, or "
        "8 hex characters (the first 8 hex characters of a UUID) on the "
        "no-cache/KTIR path. "
        "Empty string disables registration.\n\n"
        "Returns:\n"
        "    Prepared JobPlan ready for execution");
  // Bind the current-stream overload (resolves the current stream internally).
  // Without symbolic_args (back-compat, empty payload → legacy address loop).
  m.def(
      "launch_jobplan",
      static_cast<void (*)(  // NOLINT(whitespace/parens)
          const spyre::JobPlan&, const std::vector<at::Tensor>&,
          std::vector<spyre::SymbolicArg>)>(&spyre::launchJobPlan),
      py::arg("job_plan"), py::arg("args"),
      py::arg("symbolic_args") = std::vector<spyre::SymbolicArg>{},
      "Launch a prepared JobPlan with the given tensor arguments.\n\n"
      "Args:\n"
      "    job_plan: The JobPlan to execute\n"
      "    args: Sequence of input/output tensors\n"
      "    symbolic_args: Optional typed per-symbol payload. When non-empty,\n"
      "        JobPlanStepHostCompute resolves each correction slot by kind\n"
      "        rather than blindly iterating tensors. Empty (default)\n"
      "        preserves today's legacy behavior.");

  // Test-only seam: runs a single HostCompute on the current stream and returns
  // the produced correction bytes. A HostCompute-only plan cannot go through
  // prepare_kernel (the validator requires a following Compute, and executing
  // a Compute from a mock SpyreCode faults the device), so this drives the
  // same flex path JobPlanStepHostCompute::construct uses (Case 2: no input
  // buffer, no address args) directly. The "_" prefix signals this is not part
  // of the stable public API.
  m.def(
      "_host_compute_bytes",
      [](const std::string& hcm_json, size_t correction_size) {
        auto hcm = std::make_unique<deeptools::Hcm>();
        TORCH_CHECK(hcm->importJsonStr(hcm_json), "Failed to import Hcm");
        auto handle = flex::createHostComputeHandle(std::move(hcm));
        auto* params = flex::createHostComputeParams(
            handle.get(), correction_size, /*input_buffer=*/nullptr, {});
        struct Guard {
          flex::HostComputeParams* p;
          ~Guard() {
            flex::destroyHostComputeParams(p);
          }
        } guard{params};
        std::unique_ptr<flex::HostComputeBuffer,
                        decltype(&flex::destroyHostComputeBuffer)>
            buffer(spyre::getCurrentStream().launchHostCompute(params),
                   flex::destroyHostComputeBuffer);
        return py::bytes(static_cast<const char*>(buffer->data()),
                         buffer->size());
      },
      py::arg("hcm_json"), py::arg("correction_size"),
      "Test-only: run one HostCompute (no args) and return the produced "
      "bytes.");

  // Test-only seam: exposes JobPlanStepHostCompute::resolveSymbolicArgs so
  // that Python tests can verify what each correction slot resolves to without
  // needing a live HCM or device execution. Returns one integer per slot. An
  // address slot gives the CompositeAddress* cast to uintptr_t, so the same
  // tensor yields the same integer and a different tensor a different one, and
  // a dimension slot gives the size itself. Any ordering bug inside
  // resolveSymbolicArgs is therefore visible as a mismatched int vector.
  // The "_" prefix signals this is not part of the stable public API.
  m.def(
      "_resolve_symbolic_args",
      [](const std::vector<at::Tensor>& tensors,
         const std::vector<spyre::SymbolicArg>& symbolic_args) {
        const auto resolved =
            spyre::JobPlanStepHostCompute::resolveSymbolicArgs(tensors,
                                                               symbolic_args);
        std::vector<uintptr_t> values;
        values.reserve(resolved.size());
        for (const auto& host_arg : resolved) {
          // A slot holds an address or a size (a kDimension slot, and a
          // kShardAddress or kReplicaAddress slot already resolved to a
          // device address), so read
          // whichever alternative is there rather than naming one: naming the
          // other kind throws.
          if (const auto* size = std::get_if<int64_t>(&host_arg)) {
            values.push_back(static_cast<uintptr_t>(*size));
          } else {
            values.push_back(reinterpret_cast<uintptr_t>(
                std::get<const flex::CompositeAddress*>(host_arg)));
          }
        }
        return values;
      },
      py::arg("tensors"), py::arg("symbolic_args"),
      "Test-only: resolve a symbolic_args payload to a list of integers, one "
      "per slot. An address slot gives the CompositeAddress* cast to uintptr_t "
      "and a dimension slot gives the size. Same tensor yields the same "
      "address integer; a different tensor yields a different one.");

  // ── Two-stream overlap: step-ordering validator + test hooks ──

  // Direct binding of the pure P2-14 ordering checker so a role-misplacement
  // rejection can be tested without constructing real steps (a real HostCompute
  // needs a deeptools::Hcm + pinned buffers). Takes parallel lists of StepKind
  // names ("HostCompute"/"H2D"/... per stepKindName) and StreamRole names
  // ("Prep"/"Dev"), returns "" when valid or a human-readable error otherwise.
  m.def(
      "check_job_plan_step_ordering",
      [](const std::vector<std::string>& kind_names,
         const std::vector<std::string>& role_names) {
        TORCH_CHECK(kind_names.size() == role_names.size(),
                    "kind_names/role_names length mismatch: ",
                    kind_names.size(), " vs ", role_names.size());
        std::vector<spyre::StepKind> kinds;
        std::vector<spyre::StreamRole> roles;
        kinds.reserve(kind_names.size());
        roles.reserve(role_names.size());
        for (const auto& n : kind_names) {
          kinds.push_back(spyre::stepKindFromName(n));
        }
        for (const auto& n : role_names) {
          roles.push_back(spyre::streamRoleFromName(n));
        }
        return spyre::checkJobPlanStepOrdering(kinds, roles);
      },
      py::arg("kind_names"), py::arg("role_names"),
      "Validate a projected two-stream step ordering; '' if valid else the "
      "error message.");

  // ── Test-only validator projection hook (#7a) ──
  // Projects a REAL prepared plan's steps through the SAME path validate()
  // uses -- classifyStep(*step) + step->role() -- in a caller-specified index
  // order, then runs the ordering checker. Exercises the JobPlanStep->(kind,
  // role) projection end-to-end, where a real plan-wiring bug would live (the
  // check_job_plan_step_ordering binding takes name lists and bypasses this
  // projection). Passing a permuted `order` injects a role-ordering
  // violation over the real step objects. Returns '' if valid else the error.
  m.def(
      "_test_project_and_check_ordering",
      [](const spyre::JobPlan& plan, const std::vector<size_t>& order) {
        std::vector<spyre::StepKind> kinds;
        std::vector<spyre::StreamRole> roles;
        kinds.reserve(order.size());
        roles.reserve(order.size());
        for (size_t idx : order) {
          TORCH_CHECK(idx < plan.steps.size(),
                      "_test_project_and_check_ordering: step index ", idx,
                      " out of range (", plan.steps.size(), " steps)");
          const auto& step = plan.steps[idx];
          kinds.push_back(spyre::classifyStep(*step));
          roles.push_back(step->role());
        }
        return spyre::checkJobPlanStepOrdering(kinds, roles);
      },
      py::arg("plan"), py::arg("order"),
      "TEST-ONLY: project REAL plan steps (classifyStep + role(), exactly as "
      "validate() does) in the given index order, then run the ordering "
      "checker. Returns '' if valid else the error message.");

  m.def(
      "_spyre_empty_sharded",
      [](std::vector<int64_t> size, c10::ScalarType dtype, int64_t shard_dim,
         int64_t num_shards, std::optional<c10::Device> device) {
        return spyre::spyre_empty_sharded(size, dtype, shard_dim, num_shards,
                                          device);
      },
      py::arg("size"), py::arg("dtype"), py::arg("shard_dim"),
      py::arg("num_shards"), py::arg("device") = std::nullopt,
      "Allocate an uninitialized sharded Spyre tensor.");
  m.def("_spyre_is_sharded", &spyre::spyre_is_sharded, py::arg("tensor"),
        "Whether a tensor's storage is sharded storage.");
  m.def("_spyre_mark_replicated", &spyre::spyre_mark_replicated,
        py::arg("tensor"),
        "Tag a unified Spyre tensor's storage with the Replicate() placement.");
  m.def("_spyre_is_replicated", &spyre::spyre_is_replicated, py::arg("tensor"),
        "Whether a tensor's storage carries the Replicate() placement.");
  m.def(
      "_spyre_replication_signature",
      [](const at::Tensor& tensor) -> py::object {
        // Called on every guard evaluation (_sharding_key), so it reads the
        // record only: no Python dict, no region lookup.
        const spyre::ReplicatedStorageInfo* info =
            spyre::replication_of(tensor);
        if (info == nullptr) return py::none();
        py::object core_map = py::none();
        if (!info->core_to_replica.empty()) {
          core_map = py::tuple(py::cast(info->core_to_replica));
        }
        return py::make_tuple(spyre::replica_locality_name(info->locality),
                              info->num_copies, core_map);
      },
      py::arg("tensor"),
      "Address-free (locality, num_copies, core_to_replica) of a "
      "Replicate() tensor, or None.");
  m.def(
      "_spyre_replication_info",
      [](const at::Tensor& tensor) {
        const spyre::ReplicatedStorageInfo* info =
            spyre::replication_of(tensor);
        TORCH_CHECK(info != nullptr, "expected a Replicate() Spyre tensor");
        auto* ctx = static_cast<spyre::SharedOwnerCtx*>(
            tensor.storage().data_ptr().get_context());
        py::dict result;
        result["locality"] = spyre::replica_locality_name(info->locality);
        result["num_copies"] = info->num_copies;
        result["copy_device_bytes"] = info->copy_device_bytes;
        result["global_shape"] = info->global_shape;
        result["core_to_replica"] = info->core_to_replica;
        py::list copies;
        if (ctx->replica_addrs.empty()) {
          // A unified replica is one ordinary allocation, which Flex may
          // place as several chunks: only its total is reported.
          py::dict copy;
          copy["replica_ordinal"] = 0;
          copy["size_bytes"] =
              static_cast<uint64_t>(ctx->composite_addr.total_size());
          copy["is_device_addressable"] = true;
          copies.append(copy);
          result["total_bytes"] =
              static_cast<uint64_t>(ctx->composite_addr.total_size());
          result["copies"] = copies;
          return result;
        }
        // A localized replica: the copy table is indexed by replica ordinal.
        // Physical placement is read from the live region map, as for
        // shards; is_device_addressable holds by construction (plain
        // per-copy allocations).
        const auto& regions = flex::RuntimeContext::getInstance()
                                  ->getAllocator()
                                  ->getIdToRegionMap();
        uint64_t total_bytes = 0;
        for (size_t k = 0; k < ctx->replica_addrs.size(); ++k) {
          const flex::Chunk& chunk = ctx->replica_addrs[k].chunks()[0];
          auto region_it = regions.find(chunk.addr.region_id);
          TORCH_CHECK(region_it != regions.end(), "replica copy ", k,
                      " references unknown region ", chunk.addr.region_id);
          const flex::MemoryRegion* region = region_it->second;
          py::dict copy;
          copy["replica_ordinal"] = k;
          copy["physical_domain_id"] = region->domainId();
          copy["region_id"] = region->regionId();
          copy["segment_id"] = region->hardwareId();
          copy["segment_offset_bytes"] = chunk.addr.offset;
          copy["size_bytes"] = static_cast<uint64_t>(chunk.size);
          copy["is_device_addressable"] = true;
          copies.append(copy);
          total_bytes += static_cast<uint64_t>(chunk.size);
        }
        result["total_bytes"] = total_bytes;
        result["copies"] = copies;
        return result;
      },
      py::arg("tensor"),
      "Address-free Replicate() record and per-copy placement receipt.");
  m.def(
      "_spyre_empty_replicated",
      [](std::vector<int64_t> size, c10::ScalarType dtype,
         const std::string& locality, int64_t num_cores,
         std::optional<c10::Device> device) {
        spyre::ReplicaLocality kind;
        if (locality == "hbm_group") {
          kind = spyre::ReplicaLocality::kHbmGroup;
        } else if (locality == "core") {
          kind = spyre::ReplicaLocality::kCore;
        } else {
          TORCH_CHECK(false,
                      "_spyre_empty_replicated allocates 'hbm_group' or "
                      "'core' replicas, got '",
                      locality, "'");
        }
        return spyre::spyre_empty_replicated(size, dtype, kind, num_cores,
                                             device);
      },
      py::arg("size"), py::arg("dtype"), py::arg("locality"),
      py::arg("num_cores"), py::arg("device") = std::nullopt,
      "Allocate an uninitialized per-core or per-HBM-group replica.");
  // Readback only. The device view of one copy stays internal to C++: handed
  // to Python it would be an ordinary unified tensor, and a write through it
  // would update that copy alone.
  m.def(
      "_spyre_replica_to_cpu",
      [](const at::Tensor& replicated, int64_t replica_index) {
        return spyre::spyre_replica_view(replicated, replica_index).cpu();
      },
      py::arg("replicated"), py::arg("replica_index"),
      "Copy one copy of a per-core or per-HBM-group replica to the CPU.");
  m.def(
      "_spyre_sharding_info",
      [](const at::Tensor& tensor) {
        TORCH_CHECK(spyre::spyre_is_sharded(tensor),
                    "expected a sharded Spyre tensor");
        auto* ctx = static_cast<spyre::SharedOwnerCtx*>(
            tensor.storage().data_ptr().get_context());
        const auto& info = *ctx->sharding;
        const auto& regions = flex::RuntimeContext::getInstance()
                                  ->getAllocator()
                                  ->getIdToRegionMap();
        py::dict result;
        result["shard_dim"] = info.shard_dim;
        result["num_shards"] = info.num_shards;
        result["shard_device_bytes"] = info.shard_device_bytes;
        result["total_bytes"] = ctx->composite_addr.total_size();
        // The shape the storage was allocated for; a view of it has a
        // different shape.
        result["global_shape"] = info.global_shape;
        py::list entries;
        // The shard table is indexed by shard ordinal; shard i backs core i.
        // logical_core_id and is_device_addressable are asserted by
        // construction (identity slot-to-core map; per-shard allocations are
        // device-addressable), not read from Flex; physical placement is
        // read from the live region map.
        for (size_t i = 0; i < ctx->shard_addrs.size(); ++i) {
          const flex::Chunk& chunk = ctx->shard_addrs[i].chunks()[0];
          auto region_it = regions.find(chunk.addr.region_id);
          TORCH_CHECK(region_it != regions.end(), "shard ", i,
                      " references unknown region ", chunk.addr.region_id);
          const flex::MemoryRegion* region = region_it->second;
          py::dict entry;
          entry["logical_chunk_id"] = i;
          entry["logical_core_id"] = i;
          entry["physical_domain_id"] = region->domainId();
          entry["region_id"] = region->regionId();
          entry["segment_id"] = region->hardwareId();
          entry["segment_offset_bytes"] = chunk.addr.offset;
          entry["size_bytes"] = static_cast<uint64_t>(chunk.size);
          entry["is_device_addressable"] = true;
          entries.append(entry);
        }
        result["chunks"] = entries;
        return result;
      },
      py::arg("tensor"),
      "Address-free sharding record and per-chunk placement receipt.");
  m.def(
      "num_memory_domains",
      []() -> size_t {
        auto allocator = flex::RuntimeContext::getInstance()->getAllocator();
        TORCH_CHECK(allocator != nullptr,
                    "num_memory_domains requires the Flex runtime to be "
                    "initialized");
        return allocator->topology().numDomains();
      },
      "Number of memory domains in the Flex device topology.");
  m.def(
      "core_affinity", []() { return spyre::core_affinity(); },
      "The core-to-domain table shards and localized replicas are placed by: "
      "memory domain id -> the cores local to it (the shape of Flex's "
      "MemoryDomain::core_affinity). A temporary copy of Flex's real 1p5 "
      "table, used because Flex cannot report it on emulated and VF devices. "
      "Needs no runtime.");
  m.def(
      "core_domain_map",
      [](uint32_t num_cores,
         const std::optional<spyre::CoreAffinity>& affinity) {
        // An unusable table or core count throws std::invalid_argument,
        // which pybind11 raises as ValueError.
        const spyre::CoreDomainMap map =
            affinity ? spyre::build_core_domain_map(*affinity, num_cores)
                     : spyre::core_domain_map(num_cores);
        py::dict result;
        result["core_to_domain"] = map.core_to_domain;
        result["domains"] = map.domains;
        result["core_to_group"] = map.core_to_group;
        return result;
      },
      py::arg("num_cores"), py::arg("core_affinity") = std::nullopt,
      "Where shards and localized replicas of num_cores cores are placed: the "
      "home (logical) memory domain of each core, the distinct home domains "
      "(one 'hbm_group' copy each) and the copy each core reads. Derived from "
      "core_affinity, or from the table of core_affinity() when omitted. "
      "Needs no runtime.");

  // Allocator statistics functions
  m.def(
      "_spyre_get_allocator_stats",
      [](c10::DeviceIndex device) {
        auto& allocator = spyre::SpyreAllocator::instance();
        auto stats = allocator.getDeviceStats(device);
        const auto agg =
            static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
        py::dict result;
        result["allocated_bytes.all.current"] =
            stats.allocated_bytes[agg].current;
        result["allocated_bytes.all.peak"] = stats.allocated_bytes[agg].peak;
        result["allocated_bytes.all.allocated"] =
            stats.allocated_bytes[agg].allocated;
        result["reserved_bytes.all.current"] =
            stats.reserved_bytes[agg].current;
        result["reserved_bytes.all.peak"] = stats.reserved_bytes[agg].peak;
        result["reserved_bytes.all.allocated"] =
            stats.reserved_bytes[agg].allocated;
        result["allocation.all.current"] = stats.allocation[agg].current;
        return result;
      },
      py::arg("device"), "Get allocator statistics for a device");

  m.def(
      "_spyre_reset_accumulated_stats",
      [](c10::DeviceIndex device) {
        auto& allocator = spyre::SpyreAllocator::instance();
        allocator.resetAccumulatedStats(device);
      },
      py::arg("device"), "Reset accumulated allocator statistics");

  m.def(
      "_spyre_reset_peak_stats",
      [](c10::DeviceIndex device) {
        auto& allocator = spyre::SpyreAllocator::instance();
        allocator.resetPeakStats(device);
      },
      py::arg("device"), "Reset peak allocator statistics");

  // ── Typed stream error API ───────────────────────────────────────────────

  py::enum_<spyre::SpyreStreamError>(m, "SpyreStreamError")
      .value("Success", spyre::SpyreStreamError::Success)
      .value("Shutdown", spyre::SpyreStreamError::Shutdown);

  py::enum_<spyre::SpyreDeviceState>(m, "SpyreDeviceState")
      .value("Ok", spyre::SpyreDeviceState::Ok)
      .value("NotInitialized", spyre::SpyreDeviceState::NotInitialized)
      .value("StreamError", spyre::SpyreDeviceState::StreamError);

  m.def(
      "stream_get_error",
      [](const spyre::SpyreStream& stream) {
        return spyre::SpyreStreamGetError(stream);
      },
      py::arg("stream"),
      "Return the SpyreStreamError state of a single stream.");

  m.def(
      "stream_get_error_string",
      [](spyre::SpyreStreamError err) -> std::string {
        return spyre::SpyreStreamGetErrorString(err);
      },
      py::arg("error"),
      "Return a human-readable string for a SpyreStreamError value.");

  m.def(
      "get_device_state", []() { return spyre::SpyreGetDeviceState(); },
      "Return the SpyreDeviceState aggregate for the process. "
      "Returns NotInitialized when the runtime has not been created yet; "
      "callers should treat this as 'proceed / no error'.");
}
