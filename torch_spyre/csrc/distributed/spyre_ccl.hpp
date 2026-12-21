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

#include <pybind11/chrono.h>
#include <torch/python.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <spyre_comms.hpp>
#include <string>
#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <torch/csrc/distributed/c10d/Types.hpp>
#include <torch/csrc/distributed/c10d/Utils.hpp>
#include <torch/csrc/distributed/c10d/Work.hpp>
#include <vector>

#include "module.h"

namespace c10d {

/***********************************************
 * Custom Exception Classes
 ***********************************************/
/**
 * @brief Exception thrown when an operation is not supported by the Spyre CCL
 * backend.
 *
 * This exception is used to indicate that a particular collective operation
 * or feature is not implemented or supported by the Spyre communication
 * library.
 */
class SpyreCCLNotSupportedException : public std::runtime_error {
 public:
  /**
   * @brief Constructs a not supported exception with backend name and
   * operation.
   *
   * @param backend_name Name of the backend (e.g., "SpyreCCL")
   * @param operation_name Name of the unsupported operation
   */
  SpyreCCLNotSupportedException(const std::string& backend_name,
                                const std::string& operation_name)
      : std::runtime_error("[" + backend_name + "]: The \"" + operation_name +
                           "\" operation is not supported.") {}
};

class SpyreCCLWork;

// State a backend shares with the getFuture() waiter threads of its works.
// shutdown() sets `stopping` and waits for `active` to reach zero, so that no
// waiter keeps a work (and the device buffers it holds) alive past shutdown,
// even when the work never completes.
struct SpyreCCLFutureWaiters {
  std::atomic<bool> stopping{false};
  std::mutex mutex;
  std::condition_variable cv;
  int active = 0;  // guarded by `mutex`
};

/***********************************************
 * Wrapper torch.distributed Backend for the Sypre Collective Library
 ***********************************************/
class SpyreCCLBackend : public c10d::Backend {
 public:
  SpyreCCLBackend(const c10::intrusive_ptr<::c10d::Store>& store, int rank,
                  int size);

  ~SpyreCCLBackend();

  /*
   * Informative
   */
  [[nodiscard]] const std::string getBackendName() const override {
    return std::string("SpyreCCL");
  }

  /*
   * Allgather
   */
  [[nodiscard]] c10::intrusive_ptr<Work> allgather(
      std::vector<std::vector<at::Tensor>>& outputTensors,
      std::vector<at::Tensor>& inputTensors,
      const AllgatherOptions& opts = AllgatherOptions()) override;

  // Implements the new name; its alias _allgather_base forwards here.
  [[nodiscard]] c10::intrusive_ptr<Work> all_gather_single(
      at::Tensor& outputBuffer, at::Tensor& inputBuffer,
      const AllgatherOptions& opts = AllgatherOptions()) override;

  [[nodiscard]] c10::intrusive_ptr<Work> allgather_coalesced(
      std::vector<std::vector<at::Tensor>>& outputTensorLists,
      std::vector<at::Tensor>& inputTensors,
      const AllgatherOptions& opts = AllgatherOptions()) override;

  // Its alias allgather_into_tensor_coalesced forwards here.
  [[nodiscard]] c10::intrusive_ptr<Work> all_gather_single_coalesced(
      std::vector<at::Tensor>& outputs, std::vector<at::Tensor>& inputs,
      const AllgatherOptions& opts = AllgatherOptions()) override;

  /*
   * Allreduce
   */
  [[nodiscard]] c10::intrusive_ptr<Work> allreduce(
      std::vector<at::Tensor>& tensors,
      const AllreduceOptions& opts = AllreduceOptions()) override;

  [[nodiscard]] c10::intrusive_ptr<Work> allreduce_coalesced(
      std::vector<at::Tensor>& tensors,
      const AllreduceCoalescedOptions& opts =
          AllreduceCoalescedOptions()) override;

  /*
   * Alltoall
   */
  [[nodiscard]] c10::intrusive_ptr<Work> alltoall(
      std::vector<at::Tensor>& outputTensors,
      std::vector<at::Tensor>& inputTensors,
      const AllToAllOptions& opts = AllToAllOptions()) override;

  // Its alias alltoall_base forwards here.
  [[nodiscard]] c10::intrusive_ptr<Work> all_to_all_single(
      at::Tensor& outputBuffer, at::Tensor& inputBuffer,
      std::vector<int64_t>& outputSplitSizes,
      std::vector<int64_t>& inputSplitSizes,
      const AllToAllOptions& opts = AllToAllOptions()) override;

  /*
   * Barrier
   */
  [[nodiscard]] c10::intrusive_ptr<Work> barrier(
      const BarrierOptions& opts = BarrierOptions()) override;

  /*
   * Broadcast
   */
  [[nodiscard]] c10::intrusive_ptr<Work> broadcast(
      std::vector<at::Tensor>& data,
      const BroadcastOptions& opts = BroadcastOptions()) override;

  /*
   * Gather
   */
  [[nodiscard]] c10::intrusive_ptr<Work> gather(
      std::vector<std::vector<at::Tensor>>& outputTensors,
      std::vector<at::Tensor>& inputTensors,
      const GatherOptions& opts = GatherOptions()) override;

  // Its alias gather_into_tensor forwards here.
  [[nodiscard]] c10::intrusive_ptr<Work> gather_single(
      at::Tensor& outputBuffer, at::Tensor& inputBuffer,
      const GatherOptions& opts = GatherOptions()) override;

  /*
   * Reduce
   */
  [[nodiscard]] c10::intrusive_ptr<Work> reduce(
      std::vector<at::Tensor>& tensors,
      const ReduceOptions& opts = ReduceOptions()) override;

  /*
   * Reduce-Scatter
   */
  [[nodiscard]] c10::intrusive_ptr<Work> reduce_scatter(
      std::vector<at::Tensor>& outputTensors,
      std::vector<std::vector<at::Tensor>>& inputTensors,
      const ReduceScatterOptions& opts = ReduceScatterOptions()) override;

  // Its alias _reduce_scatter_base forwards here.
  [[nodiscard]] c10::intrusive_ptr<Work> reduce_scatter_single(
      at::Tensor& outputBuffer, at::Tensor& inputBuffer,
      const ReduceScatterOptions& opts = ReduceScatterOptions()) override;

  // Its alias reduce_scatter_tensor_coalesced forwards here.
  [[nodiscard]] c10::intrusive_ptr<Work> reduce_scatter_single_coalesced(
      std::vector<at::Tensor>& outputs, std::vector<at::Tensor>& inputs,
      const ReduceScatterOptions& opts = ReduceScatterOptions()) override;

  /*
   * Scatter
   */
  [[nodiscard]] c10::intrusive_ptr<Work> scatter(
      std::vector<at::Tensor>& outputTensors,
      std::vector<std::vector<at::Tensor>>& inputTensors,
      const ScatterOptions& opts = ScatterOptions()) override;

  /*
   * Point-to-Point
   */
  [[nodiscard]] c10::intrusive_ptr<Work> send(std::vector<at::Tensor>& tensors,
                                              int dstRank, int tag) override;

  [[nodiscard]] c10::intrusive_ptr<Work> recv(std::vector<at::Tensor>& tensors,
                                              int srcRank, int tag) override;

  [[nodiscard]] c10::intrusive_ptr<Work> recvAnysource(
      std::vector<at::Tensor>& tensors, int tag) override;

  /*
   * Shutdown
   *
   * shutdown() releases this backend's reference on spyre_comms by calling
   * spyre_comms::finalize_library(). It is idempotent: only the first call
   * (from destroy_process_group() or the destructor) finalizes. It is called
   * explicitly by destroy_process_group() so that finalization does not depend
   * on every Python reference to the ProcessGroup being dropped (compile
   * caches, device meshes, etc. can keep it alive past teardown).
   *
   * abort() is not supported by the underlying spyre_comms library and will
   * throw SpyreCCLNotSupportedException.
   */
  void abort() override {
    throw SpyreCCLNotSupportedException(getBackendName(), __func__);
  }
  void shutdown() override;

  /*
   * Backend registration
   */
  [[nodiscard]] static c10::intrusive_ptr<Backend> createSpyreCCLBackend(
      const c10::intrusive_ptr<::c10d::Store>& store, int rank, int size,
      const std::chrono::duration<float>& timeout);

 private:
  std::shared_ptr<spyre_comms::Context> group_context_;
  // True while this backend holds one initialize_library() reference that has
  // not yet been released by finalize_library().
  std::atomic<bool> library_ref_held_{false};
  std::shared_ptr<SpyreCCLFutureWaiters> future_waiters_ =
      std::make_shared<SpyreCCLFutureWaiters>();

  [[nodiscard]] c10::intrusive_ptr<SpyreCCLWork> make_work(OpType op_type);
  // Stop the getFuture() waiter threads of this backend's works and wait for
  // them to exit.
  void stop_future_waiters();

  // The checks allgather() and all_gather_single() make before any transfer
  // starts. The coalesced forms run them on every input first: a bad tensor
  // must raise before this rank starts any transfer, or the peers that passed
  // wait on a transfer that this rank never completes.
  void check_allgather(
      const std::vector<std::vector<at::Tensor>>& outputTensors,
      const std::vector<at::Tensor>& inputTensors);
  void check_all_gather_single(const at::Tensor& outputBuffer,
                               const at::Tensor& inputBuffer);

  // reduce_scatter_single, validated and staged but not started.
  struct ReduceScatterPlan {
    at::Tensor output;  // the caller's output
    at::Tensor staged;  // the staged input that spyre-comms reads
    at::Tensor result;  // receives this rank's slab: `output` or a temporary
  };
  // Runs every check, then stages the input. Starts no transfer.
  [[nodiscard]] ReduceScatterPlan plan_reduce_scatter_single(
      at::Tensor& outputBuffer, const at::Tensor& inputBuffer,
      const ReduceScatterOptions& opts);
  [[nodiscard]] c10::intrusive_ptr<SpyreCCLWork> start_reduce_scatter_single(
      const ReduceScatterPlan& plan, const ReduceScatterOptions& opts);

  [[nodiscard]] spyre_comms::TensorInfo getTensorInfo(const at::Tensor& input);
  // The checks prepare_tensor() makes, for validating before any transfer
  // starts.
  void check_comms_tensor(const at::Tensor& tensor);
  void prepare_tensor(const at::Tensor& input_tensor,
                      spyre_comms::Tensor* output_tensor);
  void check_single_tensor(const at::Tensor& tensor);
  void check_vector_tensor(const std::vector<at::Tensor>& tensors,
                           int min_allowed = 1, int max_allowed = 1);
  // SUM only, on float16 or bfloat16 (DL16 on device).
  void check_reduction(const at::Tensor& tensor, const std::string& op_name,
                       const ReduceOp& reduce_op);
  // `whole` is group-size copies of `part` concatenated along dim 0.
  void check_dim0_concat(const at::Tensor& whole, const at::Tensor& part,
                         const std::string& op_name);
  // One tensor per rank with `like`'s sizes and device layout.
  std::vector<at::Tensor> make_rank_buffers(const at::Tensor& like);
};

/***********************************************
 * Wrapper backend for the Sypre Collective Library - Work
 ***********************************************/
class SpyreCCLWork : public Work {
  friend class SpyreCCLBackend;

 public:
  SpyreCCLWork(OpType opType, std::shared_ptr<SpyreCCLFutureWaiters> waiters);
  [[nodiscard]] bool isCompleted() override;
  [[nodiscard]] bool isSuccess() const override;
  [[nodiscard]] bool wait(
      std::chrono::milliseconds timeout = kUnsetTimeout) override;
  [[nodiscard]] virtual c10::intrusive_ptr<c10::ivalue::Future> getFuture()
      override;

 private:
  // How the future is to be resolved. Decided under mutex_, exactly once,
  // and carried out by settle() after mutex_ is released: resolving the
  // future runs its callbacks inline, and a Python callback needs the GIL,
  // which a caller of work.is_completed() holds while it waits for mutex_.
  struct Settlement {
    enum class Kind { kNone, kSuccess, kError } kind = Kind::kNone;
    std::exception_ptr error = nullptr;
  };

  // Start `schedule` and track it; the work completes once all are done.
  void add_schedule(std::unique_ptr<spyre_comms::WorkSchedule> schedule);
  // Take over the schedules, kept-alive tensors and completion steps of
  // another (not yet waited) work. Used to build the coalesced ops.
  void absorb(SpyreCCLWork& other);

  // With mutex_ held through `lock`. Drive the work towards finished: query
  // the device (unless `device_known_done`) and, if it is done and no other
  // thread is finishing, run the completion steps (unless the work has failed)
  // and release the kept-alive buffers. The steps run with mutex_ released:
  // Spyre ops such as copy_ have Python kernels and take the GIL. Returns
  // whether the work is finished. A query or step error fails the work.
  bool advance_locked(std::unique_lock<std::mutex>& lock,
                      Settlement& settlement, bool device_known_done = false);
  // With mutex_ held. Fail the work with `error` unless it has already
  // failed, or (unless `force`) the device work is already done. Failure is
  // final: every later wait() rethrows it.
  void fail_locked(std::exception_ptr error, Settlement& settlement,
                   bool force = false);
  // With mutex_ held. Claim the future's resolution if no one has.
  void claim_settlement_locked(Settlement& settlement);
  // Without mutex_ held. Resolve the future as claimed.
  void settle(const Settlement& settlement);
  // Fail the work (and its future) unless it is already done. Used when the
  // backend shuts down under a pending getFuture() waiter.
  void fail(std::exception_ptr error);
  // Whether the work is finished, for the getFuture() waiter.
  bool poll_finished();

  c10::intrusive_ptr<c10::ivalue::Future> future_;
  // Unless the work is already done, getFuture() starts one thread that polls
  // the device and resolves the future: callers such as
  // dist.all_gather_coalesced(async_op=True) return only the future, and
  // nothing else would drive it to completion. The completion steps
  // (on_complete_) and the future's callbacks then run on that thread, not
  // the caller's, unless the caller's wait() or isCompleted() sees completion
  // first. The thread polls rather than blocks so that the backend's
  // shutdown() can stop it (see SpyreCCLFutureWaiters). It keeps polling after
  // a failure (a timeout, say) until the device is done, so that the buffers
  // the device may still write are not released early.
  std::once_flag future_waiter_started_;
  std::shared_ptr<SpyreCCLFutureWaiters> waiters_;
  // Guards the state below. Never held while blocking on the device
  // (spyre-comms WorkSchedule::wait() and query() are thread-safe, so the
  // waiter thread and a caller can wait at the same time, and a caller's
  // timed wait() keeps its deadline), nor while anything may need the GIL:
  // the completion steps, releasing kept-alive tensors, and the future's
  // callbacks (see Settlement). A caller of work.is_completed() holds the GIL
  // while it waits for mutex_.
  mutable std::mutex mutex_;
  // Signalled when a thread finishes running the completion steps.
  std::condition_variable finished_cv_;
  // Tensors whose device addresses spyre-comms borrows but the caller does
  // not own: materialized inputs (allgather's cloned views), staged copies
  // (reduce_scatter), per-rank buffers and packed tensors. Released once the
  // device work is done, even if the work has failed (timed out, say), since
  // until then the device may still read or write them.
  std::vector<at::Tensor> keep_alive_;
  std::vector<std::shared_ptr<spyre_comms::WorkSchedule>> work_schedules_;
  // Copies into caller-supplied outputs that can only run after the device
  // work completes (for example assembling all_gather_single's output from
  // per-rank buffers). Run once, by whichever thread first sees the device
  // work done, unless the work has failed by then.
  std::vector<std::function<void()>> on_complete_;
  // The device work is done (every schedule finished, or a query failed).
  bool device_done_ = false;
  // A thread is running the completion steps, with mutex_ released.
  bool finishing_ = false;
  // The completion steps have run (or were skipped because the work failed)
  // and the kept-alive buffers are released.
  bool finished_ = false;
  // The work failed: spyre-comms raised, a completion step raised, a timed
  // wait() timed out, or the backend shut down first. Final, as in
  // ProcessGroupNCCL: later waits rethrow it and the future carries it.
  std::exception_ptr exception_ = nullptr;
  // Someone has claimed the future's resolution (see Settlement).
  bool future_claimed_ = false;
};

}  // namespace c10d
