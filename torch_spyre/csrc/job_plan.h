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

#pragma once

#include <sys/mman.h>
#include <torch/types.h>

#include <cstdint>
#include <exception>
#include <flex/flex.hpp>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "spyrecode-host-functions/hcm.h"

namespace spyre {

// Forward declaration: JobPlanStep::construct() submits through SpyreStream
// rather than the raw flex::RuntimeStream handle.
class SpyreStream;

/**
 * @brief RAII wrapper for page-aligned and pinned host memory
 *
 * Allocates CPU memory aligned to page boundaries. Attempts to pin memory, but
 * gracefully falls back to unpinned memory if mlock fails.
 *
 * Memory is automatically freed and unpinned when the object is destroyed.
 */
class HostBuffer {
 public:
  /**
   * @brief Default constructor - creates empty buffer
   */
  HostBuffer() = default;

  /**
   * @brief Allocate aligned and optionally pinned host memory
   * @param size Size in bytes
   * @param alignment Alignment in bytes (default: system page size)
   */
  explicit HostBuffer(size_t size, size_t alignment = 0)
      : size_(size), pinned_(false) {
    // Use system page size if alignment not specified
    if (alignment == 0) {
      alignment_ = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    } else {
      alignment_ = alignment;
    }

    // 1. Allocate aligned memory
    int ret = posix_memalign(&ptr_, alignment_, size_);
    if (ret != 0 || ptr_ == nullptr) {
      throw std::bad_alloc();
    }

    // 2. Try to pin memory
    ret = mlock(ptr_, size_);
    if (ret == 0) {
      pinned_ = true;
    } else {
      // mlock failed - log warning but continue with unpinned memory
      // Common reasons: insufficient ulimit -l, not enough RAM
      TORCH_WARN_ONCE(
          "mlock failed: ", std::strerror(errno), ". ",
          "Using unpinned memory (still aligned). ",
          "For best performance, run 'ulimit -l unlimited' before starting.");
    }
  }

  ~HostBuffer() {
    if (ptr_) {
      if (pinned_) {
        munlock(ptr_, size_);
      }
      std::free(ptr_);
    }
  }

  // Disable copy (move-only)
  HostBuffer(const HostBuffer&) = delete;
  HostBuffer& operator=(const HostBuffer&) = delete;

  // Enable move
  HostBuffer(HostBuffer&& other) noexcept
      : ptr_(other.ptr_),
        size_(other.size_),
        alignment_(other.alignment_),
        pinned_(other.pinned_) {
    other.ptr_ = nullptr;
    other.size_ = 0;
    other.alignment_ = 0;
    other.pinned_ = false;
  }

  HostBuffer& operator=(HostBuffer&& other) noexcept {
    if (this != &other) {
      // Clean up current resources
      if (ptr_) {
        if (pinned_) {
          munlock(ptr_, size_);
        }
        std::free(ptr_);
      }

      // Move from other
      ptr_ = other.ptr_;
      size_ = other.size_;
      alignment_ = other.alignment_;
      pinned_ = other.pinned_;

      // Reset other
      other.ptr_ = nullptr;
      other.size_ = 0;
      other.alignment_ = 0;
      other.pinned_ = false;
    }
    return *this;
  }

  /**
   * @brief Get pointer to the allocated memory
   * @return Pointer to aligned (and possibly pinned) memory
   */
  void* data() const {
    return ptr_;
  }

  /**
   * @brief Get size of the allocation
   * @return Size in bytes
   */
  size_t size() const {
    return size_;
  }

  /**
   * @brief Get alignment of the allocation
   * @return Alignment in bytes
   */
  size_t alignment() const {
    return alignment_;
  }

  /**
   * @brief Check if memory is pinned
   * @return True if mlock succeeded, false otherwise
   */
  bool is_pinned() const {
    return pinned_;
  }

 private:
  void* ptr_ = nullptr;
  size_t size_ = 0;
  size_t alignment_ = 0;
  bool pinned_ = false;
};

// Note: host compute metadata is defined in deeptools as Hcm, and host compute
// function is defined as deeptools::processComputeOnHostCommand

/**
 * @brief Which stream a JobPlanStep runs on in the two-stream overlap topology.
 *
 * Prep = the persistent host-compute stream (S_prep): HostCompute and H2D.
 * Dev = the default stream (S_dev): Compute and D2H. Compute overlaps HC/H2D by
 * running on a different stream; every op keeps pipeline_barrier=true.
 */
enum class StreamRole { Prep, Dev };

/**
 * @brief Coarse classification of a JobPlanStep for structural validation.
 *
 * Used by the P2-14 step-ordering validator (checkJobPlanStepOrdering) and the
 * get_step_type binding. Kept separate from the concrete step classes so the
 * ordering logic is a PURE function over a projected (StepKind, StreamRole)
 * sequence and can be unit-tested (e.g. a role-misplacement negative test)
 * without constructing heavyweight steps (a real HostCompute needs a
 * deeptools::Hcm plus pinned HostBuffers).
 */
enum class StepKind {
  HostCompute,
  H2D,
  D2H,
  Compute,
  Unknown,
};

/**
 * @brief Discriminator for SymbolicArg entries.
 *
 * kAddress  – the slot carries the HBM device address of a tensor.
 *             value is resolved via compositeAddressToDeviceAddress() on
 *             inputs_outputs[tensor_id].
 * kDimension – the slot carries a runtime tensor dimension size, read at
 *             launch as inputs_outputs[tensor_id].size(dim_index).
 *
 *             Read at launch rather than resolved by the frontend into
 *             SymbolicArg::value. The descriptor has to stay invariant across
 *             launches -- it is built once when the kernel is prepared -- while
 *             the size it names changes on every call, so the value cannot live
 *             in the descriptor. SymbolicArg::value is unused for this kind.
 *
 *             It is the LOGICAL size, deliberately. Under a max-strided HBM
 *             reservation the allocation is larger than the logical extent, and
 *             it is the logical extent that varies per call and that a symbolic
 *             loop's trip count has to track. Reading the allocated extent
 *             would run the maximum number of trips on every call while
 *             appearing to work.
 */
enum class SymbolicArgKind : int32_t {
  kAddress = 0,
  kDimension = 1,
  // Device address of one shard of a sharded tensor: the chunk whose
  // logical_chunk_id == dim_index (= the core that owns it). value is the
  // expected per-shard device bytes and num_shards the expected shard count;
  // both are checked at launch. Used by non-unified kernels, where each
  // core has its own start address.
  kShardAddress = 2,
};

/**
 * @brief One entry in the per-launch symbolic argument payload.
 *
 * Consumed positionally by JobPlanStepHostCompute::construct (Case 3):
 * slot i in the correction vector is resolved from symbolic_args[i].
 * Wrong count → loud TORCH_CHECK failure.
 * Wrong order with right count → silent wrong numerics, so callers must
 * preserve the backend's compile-time symbol order exactly.
 *
 * Fields:
 *   kind       – how to resolve the value.
 *   tensor_id  – index into LaunchContext::inputs_outputs.
 *   dim_index  – for kDimension: which dimension of that tensor.
 *                for kAddress:   unused (set to -1 by convention).
 *   value      – unused by kAddress and kDimension, left at -1 for them.
 *                kAddress resolves from tensor_id and kDimension reads the
 *                size at launch; see the note on SymbolicArgKind above for why
 *                a dimension's value cannot be carried here. kShardAddress
 *                carries the expected per-shard device bytes in it.
 *
 */
struct SymbolicArg {
  SymbolicArgKind kind;
  int64_t tensor_id;
  int64_t dim_index = -1;
  int64_t value = -1;
  // kShardAddress only: the shard count the kernel was compiled for.
  int64_t num_shards = -1;
  // kDimension only: the contract the bundle was built for, read off the
  // loop's SymbolKind by _symbolic_arg. granularity is the loop's tile size
  // (the for_each_tile step) and max_value the declared maximum; today the
  // tile size is the declaration's granularity, and a larger tile would only
  // make this check stricter. The size read at launch must be a positive
  // multiple of granularity and at most max_value, and resolveSymbolicArgs
  // refuses one that is not. The declared minimum is not checked here: the
  // declaring transfer and resize_ enforce it on the host. Left at -1 when
  // the slot carries no contract (hand-built payloads), and then the size is
  // not checked.
  int64_t granularity = -1;
  int64_t max_value = -1;
  // kDimension only: set by the compiler when no other loop encloses the
  // loops over this dimension (_outermost_loop_dims in codegen/bundle.py), so
  // their correction holds its copies outermost by this dimension's trip and
  // a launch may upload only the copies it runs. False, the default and every
  // hand-built payload, uploads the correction whole.
  bool outermost_loop = false;
};

/**
 * @brief Context passed to JobPlanStep::construct() at launch time
 *
 * Carries runtime data available at LaunchKernel time that was not available
 * during PrepareKernel.
 */
struct LaunchContext {
  /**
   * @brief at::Tensor list of inputs and outputs
   *
   */
  const std::vector<at::Tensor>& inputs_outputs;

  /**
   * @brief Per-argument typed symbolic payload (optional).
   *
   * When non-empty, JobPlanStepHostCompute::construct uses this vector to
   * drive Case 3 resolution instead of the legacy tensor-iteration loop.
   * Each entry maps one correction-vector slot to a tensor and a resolution
   * kind.  The vector is consumed positionally: slot i ↔ symbolic_args[i].
   *
   * Empty means "use today's behavior" — the legacy loop over all context
   * tensors, treating each as an address source.  This preserves back-compat
   * for existing callers that pass no payload.
   */
  std::vector<SymbolicArg> symbolic_args;
  bool batch_program_corrections = false;
  std::vector<flex::ProgramCorrection> program_corrections;

  /**
   * @brief Device memory for the job's dynamic region (optional)
   *
   * Allocated per launch by SpyreStream::launch() and freed once the device is
   * done with it, unlike JobPlan::job_allocation which is allocated during
   * PrepareKernel and lives for the JobPlan's lifetime. flex maps this to
   * segment 6 while the static allocation stays on segment 7.
   *
   * Every Compute step in the plan shares this one region: all Compute steps
   * are Dev-role, so per-stream FIFO serializes them and no two are ever live
   * in the region at once. Each compute op holds a refcount through its flex
   * callback, so the region is freed when the last one completes and no step
   * needs to know it is the last.
   *
   * Holds the c10::DataPtr, not the CompositeAddress moved out of it:
   * CompositeAddress's move constructor zeroes the source's cached size, so
   * moving it out would leave SpyreAllocator::ReportAndDelete recording a
   * 0-byte release against a full-size recordAlloc — allocated_bytes would
   * climb once per launch and read as a leak.
   *
   * Null when JobPlan::dynamic_size is 0.
   */
  std::shared_ptr<c10::DataPtr> dynamic_alloc;
};

/**
 * @brief Polymorphic base class for JobPlan steps
 *
 * Each concrete subclass holds metadata resolved during PrepareKernel and
 * implements construct() to produce a RuntimeOperation at LaunchKernel time.
 * This factory method pattern eliminates special-case branching in
 * SpyreStream::Launch.
 *
 * All RuntimeOperation objects are transient: constructed inside flex when
 * construct() calls the matching SpyreStream::launchXXX(), and destroyed when
 * the stream completes the operation. No RuntimeOperation is cached in the
 * JobPlan.
 */
class JobPlanStep {
 public:
  virtual ~JobPlanStep() = default;

  /**
   * @brief Build this step's flex operation params and launch them on the
   * stream
   *
   * Called by SpyreStream during LaunchKernel. Constructs the appropriate
   * flex operation params from metadata stored during PrepareKernel and
   * runtime data from the LaunchContext, then submits them via the matching
   * SpyreStream::launchXXX(). flex owns the RuntimeOperation lifecycle.
   *
   * @param ctx Launch context containing composite addresses
   * @param stream SpyreStream to launch the operation on
   */
  virtual void construct(LaunchContext& ctx,
                         const SpyreStream& stream) const = 0;

  /**
   * @brief Write step information to output stream
   *
   * Pure virtual method for derived classes to implement their specific
   * output format. Called by operator<<.
   *
   * @param os Output stream to write to
   */
  virtual void write(std::ostream& os) const = 0;

  /**
   * @brief Enable or disable pipeline barrier for this step
   *
   * Pipeline barriers control operation ordering within a stream. When enabled,
   * the operation waits for all prior operations to complete before starting.
   *
   * @param enable True to enable pipeline barrier, false to disable
   */
  void setPipelineBarrier(bool enable) {
    pipeline_barrier_ = enable;
  }

  /**
   * @brief Get the pipeline barrier setting for this step
   *
   * @return True if pipeline barrier is enabled, false otherwise
   */
  bool getPipelineBarrier() const {
    return pipeline_barrier_;
  }

  /**
   * @brief Which stream this step runs on (Prep or Dev).
   *
   * Resolved at PrepareKernel time and read by SpyreStream::launch() to route
   * the step to S_prep or S_dev. Defaults to Dev; subclasses that belong on the
   * prep stream (HostCompute, H2D) set Prep in their ctor.
   */
  StreamRole role() const {
    return role_;
  }

 protected:
  // true by default: every step is a potential consumer that should wait for
  // prior ops. With the two-stream topology EVERY step keeps this true (strict
  // per-stream FIFO); overlap comes from the stream split, never from relaxing
  // a barrier.
  bool pipeline_barrier_ = true;

  // Which stream this step runs on. Defaults to Dev (device compute / D2H);
  // HostCompute and H2D override to Prep in their ctors.
  StreamRole role_ = StreamRole::Dev;
};

/**
 * @brief Stream output operator for JobPlanStep
 *
 * @param os Output stream to write to
 * @param step JobPlanStep to output
 * @return Reference to the output stream
 */
inline std::ostream& operator<<(std::ostream& os, const JobPlanStep& step) {
  step.write(os);
  return os;
}

/**
 * @brief Host-to-device transfer step
 *
 * All fields resolved during PrepareKernel. construct() produces a
 * RuntimeOperationH2D.
 *
 * When used for correction tensor DMA, the host_address points into a pinned
 * host buffer allocated during PrepareKernel and shared with the
 * JobPlanStepHostCompute that writes into it. The buffer is allocated once and
 * reused across launches — FIFO ordering within a stream guarantees the
 * HostCompute callback writes the buffer before the H2D reads it.
 */
class JobPlanStepH2D final : public JobPlanStep {
 public:
  /**
   * @brief Construct H2D step reading from a pinned host buffer
   *
   * @param host_buffer Pinned host buffer the DMA reads from. Shared with the
   *        JobPlan; construct() hands a reference to the DMA's completion
   *        callback, so the buffer outlives an in-flight transfer even if the
   *        JobPlan is destroyed first.
   * @param device_address Device memory address
   */
  JobPlanStepH2D(std::shared_ptr<HostBuffer> host_buffer,
                 flex::CompositeAddress device_address)
      : host_buffer_(std::move(host_buffer)),
        host_address_(host_buffer_->data()),
        device_address_(std::move(device_address)) {
    role_ = StreamRole::Prep;  // H2D runs on the prep stream (S_prep)
  }

  void construct(LaunchContext& ctx, const SpyreStream& stream) const override;

  void write(std::ostream& os) const override;

 private:
  std::shared_ptr<HostBuffer> host_buffer_;
  void* host_address_;  // host_buffer_->data()
  flex::CompositeAddress device_address_;
};

/**
 * @brief Device-to-host transfer step
 *
 * All fields resolved during PrepareKernel. construct() produces a
 * RuntimeOperationD2H.
 */
class JobPlanStepD2H final : public JobPlanStep {
 public:
  /**
   * @brief Device memory virtual address representation
   *
   */
  struct Dmva {
    uint64_t value;
  };

  /**
   * @brief Construct D2H step
   *
   * @param device_address Device memory address
   * @param host_buffer Pinned host buffer the DMA writes into. Shared with the
   *        JobPlan; construct() hands a reference to the DMA's completion
   *        callback, so the buffer outlives an in-flight transfer even if the
   *        JobPlan is destroyed first.
   * @param size Size of data to transfer
   */
  JobPlanStepD2H(flex::CompositeAddress device_address,
                 std::shared_ptr<HostBuffer> host_buffer, size_t size)
      : device_address_(std::move(device_address)),
        host_buffer_(std::move(host_buffer)),
        host_address_(host_buffer_->data()),
        size_(size) {}

  /**
   * @brief Construct D2H step
   *
   * @param dmva Device memory virtual address
   * @param host_buffer Pinned host buffer the DMA writes into (see above)
   * @param size Size of data to transfer
   */
  JobPlanStepD2H(uint64_t dmva, std::shared_ptr<HostBuffer> host_buffer,
                 size_t size)
      : device_address_(Dmva{dmva}),
        host_buffer_(std::move(host_buffer)),
        host_address_(host_buffer_->data()),
        size_(size) {}

  void construct(LaunchContext& ctx, const SpyreStream& stream) const override;

  void write(std::ostream& os) const override;

 private:
  std::variant<flex::CompositeAddress, Dmva> device_address_;
  std::shared_ptr<HostBuffer> host_buffer_;
  void* host_address_;  // host_buffer_->data()
  size_t size_;
};

/**
 * @brief Device compute launch step
 *
 * All fields resolved during PrepareKernel. construct() produces a
 * RuntimeOperationCompute.
 */
class JobPlanStepCompute final : public JobPlanStep {
 public:
  /**
   * @brief Construct compute step
   *
   * @param program_address The program's FULL device allocation. flex bounds
   * the segment-7 translation to its total_size() (the real Allocate
   * footprint).
   * @param bind_io_addresses Whether to bind the compute operation with inputs
   * and outputs addresses
   * @param bootstrap_offset Offset within the program allocation where
   * execution begins (0 = base; the program-correction region size when
   * correction precedes the binary)
   * @param name Human-readable kernel name forwarded to flex as
   * ComputeParams::kernel_name; surfaces in profiler events
   * (PendingRequest::node_name, aiupti activity name, FLEX JSON CBName).
   * Empty string ("") preserves the old behavior (no name).
   */
  explicit JobPlanStepCompute(flex::CompositeAddress program_address,
                              bool bind_io_addresses,
                              uint64_t bootstrap_offset = 0,
                              std::string name = "")
      : program_address_(std::move(program_address)),
        bind_io_addresses_(bind_io_addresses),
        bootstrap_offset_(bootstrap_offset),
        name_(std::move(name)) {}

  const std::string& getName() const {
    return name_;
  }

  void construct(LaunchContext& ctx, const SpyreStream& stream) const override;

  void write(std::ostream& os) const override;

 private:
  flex::CompositeAddress program_address_;
  bool bind_io_addresses_;
  uint64_t bootstrap_offset_;
  std::string name_;
};

/**
 * @brief Host-side computation step (e.g., program correction)
 *
 * Stores compiler metadata (deeptools::Hcm) and the destination device address
 * for the correction blob.  construct() builds a producer lambda (one of four
 * cases depending on input source), calls it to allocate + fill a RaiiBuffer,
 * then launches the correction H2D — both produce and transfer happen in one
 * step, retiring the shared output_buffer_ pin.
 *
 * The RaiiBuffer produced at launch time carries the correction bytes; the
 * adjacent DataTransfer H2D is collapsed into this step by the builder.
 */
class JobPlanStepHostCompute final : public JobPlanStep {
 public:
  /**
   * @brief Construct host compute step (merged HC + H2D form).
   *
   * @param hcm Compiler-provided metadata from deeptools (contains vdci and
   *            senConstants describing how symbolic values must be interpreted)
   * @param correction_size Size of the correction blob in bytes (must equal
   *            device_address.total_size())
   * @param device_address Device CompositeAddress that receives the correction
   *            blob via H2D after produce().
   * @param input_buffer Pinned host buffer used as input (Case 1); nullptr for
   *            Cases 2 and 3.
   * @param ishape used to discriminate case 2 (fake symbols)
   * @param address_table_bytes Size of the address table that leads the
   *            correction blob (the Hcm's second senconst), 0 when unknown.
   * @param reads_input Per host-compute input slot, whether this step's
   *            symbol definitions read it. Empty when the metadata did not
   *            say. Together with address_table_bytes it lets the launch cut
   *            a symbolic loop's upload to the iterations that run.
   */
  JobPlanStepHostCompute(std::unique_ptr<deeptools::Hcm> hcm,
                         size_t correction_size,
                         flex::CompositeAddress device_address,
                         const void* input_buffer, std::vector<int64_t> ishape,
                         size_t address_table_bytes = 0,
                         std::vector<bool> reads_input = {})
      : correction_size_(correction_size),
        device_address_(std::move(device_address)),
        input_buffer_(input_buffer),
        ishape_(std::move(ishape)),
        address_table_bytes_(address_table_bytes),
        reads_input_(std::move(reads_input)) {
    // The launch-independent part of the loop-prefix gate: a known,
    // stick-aligned table, definitions read off the metadata, a blob with
    // copies behind the table, a destination of one chunk, which the prefix
    // upload addresses as one region, and a correction of at most
    // kMaxPrefixCorrectionBytes. Anything else uploads whole. The slot and the
    // maximum come with the launch.
    if (address_table_bytes_ != 0 && !reads_input_.empty() &&
        correction_size_ > address_table_bytes_ &&
        correction_size_ <= kMaxPrefixCorrectionBytes &&
        address_table_bytes_ % kStickBytes == 0 &&
        device_address_.chunks().size() == 1) {
      prefix_candidate_ = true;
      copies_bytes_ = correction_size_ - address_table_bytes_;
    }
    // The same size and destination limits hold for a correction whose copy
    // layout the backend records, read before flex takes the Hcm.
    if (address_table_bytes_ != 0 && correction_size_ > address_table_bytes_ &&
        correction_size_ <= kMaxPrefixCorrectionBytes &&
        address_table_bytes_ % kStickBytes == 0 &&
        device_address_.chunks().size() == 1) {
      loop_layout_ =
          readLoopLayout(*hcm, correction_size_, address_table_bytes_);
    }
    // Inherits pipeline_barrier_ = true from the base. HostCompute keeps strict
    // per-stream FIFO like every other op; overlap with device compute comes
    // from placing HostCompute on the prep stream (S_prep), NOT from relaxing
    // its barrier.
    role_ = StreamRole::Prep;

    // Create the host compute handle at construction time.
    // This will internally create the fast_plan for deeptools.
    handle_ = flex::createHostComputeHandle(std::move(hcm));
  }

  void construct(LaunchContext& ctx, const SpyreStream& stream) const override;

  void write(std::ostream& os) const override;

  /**
   * @brief Resolve a symbolic_args payload to a vector of HostComputeArgs.
   *
   * A kAddress slot resolves to the tensor's composite address, a kShardAddress
   * slot to one shard's device address, and a kDimension slot to one of that
   * tensor's logical dimension sizes
   * (inputs_outputs[tensor_id].size(dim_index)), read here at launch. The
   * returned vector therefore carries two kinds of value, so anything that
   * reads it has to handle both alternatives.
   */
  static std::vector<flex::HostComputeArg> resolveSymbolicArgs(
      const std::vector<at::Tensor>& tensors,
      const std::vector<SymbolicArg>& symbolic_args);

 private:
  /**
   * @brief The bytes of this correction the device reads at this launch.
   *
   * A loop over a declared dimension carries, in its own correction step, the
   * address table followed by one copy of the body's flits per candidate
   * iteration, max_value / granularity copies (each copy holding every trip
   * of the loops nested inside it). The device reads copy k at iteration k,
   * so a launch running n iterations needs the table and the first n copies
   * only. Returns true when this step is such a loop correction (the compiler
   * marked the dimension's loops as enclosed by no other loop, its
   * definitions read the loop dimension input, and its blob divides into
   * stick-aligned copies) and sets *bytes to that prefix. Returns false,
   * leaving *bytes alone, for every other correction.
   */
  bool loopCorrectionPrefix(const LaunchContext& ctx, size_t* bytes) const;

  /**
   * @brief A loop correction's copy layout, as the backend records it.
   *
   * With the fix for DeepTools issue 5016, the backend records in the Hcm how
   * a loop's correction lays out its copies (vdci.loopSlots_): one copy of
   * slot_bytes per iteration of the loop nest, innermost level first, and per
   * level the symbol of its trip count, MIN(DIV_CEIL(dim, step), maximum),
   * when the host can compute it from the launch's inputs. The host then
   * fills only up to the last copy a launch reads. Read here, the upload stops
   * at the same copy for any nest: several declared dimensions, several tile
   * sizes on one dimension, a loop inside another. A backend that does not
   * record it leaves loop_layout_ empty, and loopCorrectionPrefix decides as
   * before.
   */
  struct LoopLayout {
    struct Level {
      int64_t max_iterations;
      int64_t stride;              ///< copies one step of this level moves by
      std::optional<size_t> trip;  ///< index into trips.slotsOf, none: all
    };
    std::vector<Level> levels;
    size_t slot_bytes = 0;
    /// The trip counts' definitions, evaluated at each launch.
    deeptools::VariableDefinition::Prepared trips;
    /// The input slots those definitions read. Each must be a dimension
    /// (an int64_t argument) at the launch, or the launch uploads whole.
    std::vector<size_t> trip_inputs;
  };

  template <typename HcmT>
  static std::optional<LoopLayout> readLoopLayout(const HcmT& hcm,
                                                  size_t correction_size,
                                                  size_t address_table_bytes);

  /**
   * @brief The bytes of this correction the device reads at this launch, from
   * the backend's copy layout: the address table and the copies up to the last
   * one this launch's trip counts reach. Returns false, leaving *bytes alone,
   * when there is no layout or a trip count cannot be computed from @p args.
   */
  bool loopLayoutPrefix(const std::vector<flex::HostComputeArg>& args,
                        size_t* bytes) const;

  /**
   * @brief Upload the first @p bytes of @p buffer to the correction region
   * through a buffer from the pinned staging cache, so the DMA reads
   * pre-mapped memory instead of going through flex's shadow copy of a raw
   * host pointer. Returns false, having uploaded nothing, when no pinned
   * staging buffer can be had, and the caller then uploads the whole
   * correction.
   */
  bool uploadPrefix(const SpyreStream& stream,
                    const flex::HostComputeBuffer& buffer, size_t bytes) const;

  size_t correction_size_;  ///< byte count of the correction blob
  flex::CompositeAddress device_address_;  ///< device destination for H2D
  const void* input_buffer_;  // Non-owning pointer (JobPlan owns the buffer)
  std::vector<int64_t> ishape_;
  size_t address_table_bytes_ = 0;  ///< the table leading the blob, 0 unknown
  std::vector<bool> reads_input_;   ///< input slots the definitions read
  bool prefix_candidate_ = false;   ///< the launch-independent gate passed
  size_t copies_bytes_ = 0;         ///< the blob behind the table
  std::optional<LoopLayout> loop_layout_;  ///< the backend's, when recorded
  /// Device sticks, and so flex's pinned DMA sizes, are 128-byte aligned.
  static constexpr size_t kStickBytes = 128;
  /// Above this size a partial upload of the correction region was measured
  /// slower than the whole one from a few dozen iterations up (the serving
  /// decode kernel, declared at 512 and 1024 pages, DeepTools master.515), and
  /// at or below it faster at every count (declared at 256 pages, 852 KB).
  /// TODO(#3629): goes with the cut once the correction arena lands.
  static constexpr size_t kMaxPrefixCorrectionBytes = size_t{1} << 20;
  std::unique_ptr<flex::HostComputeHandle>
      handle_;  ///< handle to the host compute operation
};

/// Whether the backend records a loop correction's copy layout in the Hcm
/// (DeepTools issue 5016). A variable template, so that against a DeepTools
/// without vdci.loopSlots_ it is false instead of a compile error.
template <typename HcmT>
inline constexpr bool kRecordsLoopLayout = requires(const HcmT& hcm) {
  hcm.vdci.loopSlots_.levels;
  hcm.vdci.loopSlots_.slotFlits;
};

// Without the layout the branch that reads it is discarded, and every
// correction has none.
template <typename HcmT>
std::optional<JobPlanStepHostCompute::LoopLayout>
JobPlanStepHostCompute::readLoopLayout(const HcmT& hcm, size_t correction_size,
                                       size_t address_table_bytes) {
  if constexpr (kRecordsLoopLayout<HcmT>) {
    const auto& slots = hcm.vdci.loopSlots_;
    if (slots.levels.empty() || slots.slotFlits <= 0) {
      return std::nullopt;
    }
    LoopLayout layout;
    // A flit is one stick.
    layout.slot_bytes = static_cast<size_t>(slots.slotFlits) * kStickBytes;
    std::vector<deeptools::VariableSymbol> trip_symbols;
    int64_t copies = 1;
    for (const auto& level : slots.levels) {
      if (level.maxIterations <= 0) {
        return std::nullopt;
      }
      LoopLayout::Level out{level.maxIterations, copies, std::nullopt};
      if (level.tripCountSym != 0) {
        out.trip = trip_symbols.size();
        trip_symbols.push_back(level.tripCountSym);
      }
      layout.levels.push_back(out);
      copies *= level.maxIterations;
    }
    // Without a trip count every launch reads every copy. And the layout has
    // to describe this blob exactly: the table, then one copy per iteration.
    if (trip_symbols.empty() ||
        address_table_bytes + static_cast<size_t>(copies) * layout.slot_bytes !=
            correction_size) {
      return std::nullopt;
    }
    try {
      layout.trips =
          hcm.vdci.variableDefs_.prepare(hcm.vdci.inputSym_, trip_symbols);
    }
    catch (const std::exception&) {
      return std::nullopt;
    }
    // The input slots the trip counts read: a step's symbol operands are slots,
    // the inputs first, then one per step before it.
    const size_t num_inputs = layout.trips.numInputs;
    std::vector<std::vector<bool>> reads(layout.trips.steps.size(),
                                         std::vector<bool>(num_inputs, false));
    for (size_t i = 0; i < layout.trips.steps.size(); ++i) {
      for (const auto& operand : layout.trips.steps[i].second) {
        if (!operand.isSymbol_) {
          continue;
        }
        const auto slot = static_cast<size_t>(operand.val_);
        if (slot < num_inputs) {
          reads[i][slot] = true;
        } else if (slot - num_inputs < i) {
          const auto& earlier = reads[slot - num_inputs];
          for (size_t s = 0; s < num_inputs; ++s) {
            reads[i][s] = reads[i][s] || earlier[s];
          }
        }
      }
    }
    std::vector<bool> trip_reads(num_inputs, false);
    for (const size_t slot : layout.trips.slotsOf) {
      if (slot < num_inputs) {
        trip_reads[slot] = true;
      } else {
        for (size_t s = 0; s < num_inputs; ++s) {
          trip_reads[s] = trip_reads[s] || reads[slot - num_inputs][s];
        }
      }
    }
    for (size_t s = 0; s < num_inputs; ++s) {
      if (trip_reads[s]) {
        layout.trip_inputs.push_back(s);
      }
    }
    return layout;
  } else {
    (void)hcm;
    (void)correction_size;
    (void)address_table_bytes;
    return std::nullopt;
  }
}

/**
 * @brief Process-lifetime counters of the correction uploads made by
 * JobPlanStepHostCompute, for tests and tuning.
 */
struct CorrectionUploadStats {
  uint64_t launches = 0;     ///< host-compute steps constructed
  uint64_t prefixed = 0;     ///< uploads cut to the current trip count
  uint64_t from_layout = 0;  ///< of those, cut by the backend's copy layout
  uint64_t bytes_full = 0;   ///< bytes the correction regions hold
  uint64_t bytes_sent = 0;   ///< bytes uploaded
};

CorrectionUploadStats correction_upload_stats();

/**
 * @brief A torch-spyre internal container for executing a unit of work
 *
 * A JobPlan bundles everything needed to execute a unit of work on a stream.
 * It is produced by translating a SpyreCode's Job Execution Plan after the Job
 * Preparation Plan has been executed. flex never sees a JobPlan — SpyreStream
 * translates each step into flex operation params and submits them via its
 * typed launchXXX() methods.
 *
 * A JobPlan is self-contained: if a compute requires program correction, the
 * correction callback, the correction tensor DMA, and the device compute are
 * all separate steps in the same JobPlan. For pure data movement (e.g., tensor
 * .to(device) or binary loading), a JobPlan with only DMA steps is used.
 *
 * Producers:
 * - Backend compiler (deeptools) via torch-spyre: Deeptools produces a
 *   SpyreCode JSON per SDSC. torch-spyre translates the SpyreCode into a
 *   JobPlan — executing the Job Preparation Plan (allocations, binary loading)
 *   and translating the Job Execution Plan into JobPlanStep entries with
 *   resolved CompositeAddress values. A single torch.compile call may produce
 *   multiple SDSCs, resulting in multiple JobPlans.
 * - Communications libraries: Create JobPlans for inter-device data transfers,
 *   collective operations, or other multi-step communication patterns.
 * - torch-spyre: Assembles JobPlans for tensor .to(device) moves (single
 *   RuntimeOperationH2D step), tensor .to("cpu") readbacks (single
 *   RuntimeOperationD2H step), or any other sequence of operations it needs to
 *   containerize.
 */
struct JobPlan {
  /**
   * @brief Ordered sequence of steps
   *
   * During LaunchKernel, SpyreStream calls construct(ctx) on each step in
   * order, collecting the resulting RuntimeOperations, then submits them to
   * RuntimeStream.
   */
  std::vector<std::unique_ptr<JobPlanStep>> steps;

  /**
   * @brief vector of CompositeAddress with the first being the owning
   * CompositeAddress of the program binary, and conditionally program
   * correction data and spillover tensor data, and the rest being the
   * non-owning CompositeAddress of each program.
   *
   * The JobPlan owns this address and is responsible for its lifetime. When the
   * JobPlan is destroyed, the memory is freed.
   *
   * Set during PrepareKernel when it's loaded to device memory. Empty for pure
   * DMA JobPlans (e.g., tensor .to(device)) that don't involve compute
   * operations.
   */
  std::vector<flex::CompositeAddress> job_allocation;

  /**
   * @brief Compiled tile dimensions from SpyreCode
   *
   * One entry per kernel input tensor. Used by SpyreStream for tiling
   * detection. Empty for pure DMA JobPlans (e.g., tensor .to(device)).
   */
  std::vector<std::vector<int64_t>> expected_input_shapes;

  /**
   * @brief Pinned host buffers of this JobPlan
   *
   * Stores pinned memory buffers (e.g., for correction tensors and DataTransfer
   * staging). Ownership is shared: the H2D/D2H steps that use a buffer hold a
   * reference too, and each launch hands one to its DMA's completion callback.
   * A buffer is freed only once the JobPlan is gone AND no transfer into or out
   * of it is still in flight -- destroying a JobPlan right after a launch,
   * before synchronizing, must not free memory a DMA is still writing.
   *
   */
  // TODO(jni): not safe for multi streams. Make it per-stream. See #2520.
  std::vector<std::shared_ptr<HostBuffer>> pinned_buffers;

  /**
   * @brief Compiled programs
   *
   * One entry per program.
   */
  std::vector<std::string> inits;

  /**
   * @brief Dynamic allocation size
   *
   * Allocated and deallocated per JobPlan execution.
   */
  size_t dynamic_size = 0;
};

/**
 * @brief Stream output operator for JobPlan
 *
 * Outputs a human-readable summary of the JobPlan including step types,
 * addresses, and metadata. Controlled by TORCH_SPYRE_DEBUG environment
 * variable.
 *
 * @param os Output stream to write to
 * @param plan JobPlan to output
 * @return Reference to the output stream
 */
std::ostream& operator<<(std::ostream& os, const JobPlan& plan);

/**
 * @brief Classify a JobPlanStep into a StepKind (dynamic_cast dispatch).
 *
 * Single source of truth for step-type identification, shared by the
 * get_step_type binding and the P2-14 ordering validator.
 */
StepKind classifyStep(const JobPlanStep& step);

/// Human-readable name for a StepKind (used by get_step_type and validator
/// error messages). Never returns nullptr.
const char* stepKindName(StepKind kind);

/// Parse a StepKind from its stepKindName() spelling. Throws on an unknown
/// name. Used by the check_job_plan_step_ordering Python binding.
StepKind stepKindFromName(const std::string& name);

/// Parse a StreamRole from "Prep"/"Dev". Throws on an unknown name. Used by the
/// check_job_plan_step_ordering Python binding.
StreamRole streamRoleFromName(const std::string& name);

/**
 * @brief Validate the two-stream step ordering over a PROJECTED sequence.
 *
 * Pure function over parallel (kinds, roles) vectors — one entry per step, in
 * plan order. Returns an empty string when the ordering is valid, otherwise a
 * human-readable error message. This is the core of the P2-14 validator:
 * JobPlanBuilder::validate() classifies the real plan and calls this, and the
 * check_job_plan_step_ordering binding calls it directly so a role-misplacement
 * rejection can be tested without building real steps.
 *
 * Since the STATIC correction-overlap path was retired, torch-spyre emits NO
 * cross-stream event steps: the correction plan is the plain role-tagged triple
 * [HostCompute(Prep), H2D(Prep), Compute(Dev)] and flex's per-region hazard
 * tracker inserts the RAW/WAR edges dynamically at enqueue. The validator
 * therefore checks ROLE ordering only:
 *  - Applied only when the plan has a HostCompute; a plan without one (pure
 *    ComputeOnDevice, standalone D2H, tensor .to() moves) is legacy
 *    single-stream and stays valid unconditionally (backward-compat).
 *  - S_prep (role Prep) must be exactly  HostCompute -> H2D  (no Compute on
 *    Prep).
 *  - S_dev (role Dev) must be exactly  Compute  (no HostCompute/H2D on Dev),
 *    preserving the leading-producer guarantee.
 */
std::string checkJobPlanStepOrdering(const std::vector<StepKind>& kinds,
                                     const std::vector<StreamRole>& roles);

}  // namespace spyre
