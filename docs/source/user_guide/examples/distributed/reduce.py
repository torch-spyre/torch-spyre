# Copyright 2026 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Minimal reduce example: a range input, a bit-exact / tolerance check, and a
# pass/fail exchange so no rank hangs after a failure. It is not a test suite.
# For full coverage (exact patterns, integer and chunking cases, 1D-4D shapes,
# large tensors, async, non-zero root, forced algorithms) run
# tests/distributed/test_reduce.py.
import argparse
from datetime import timedelta
import math
import torch
import torch.distributed as dist
import os

DEVICE = torch.device(f"spyre:{os.getenv('RANK', '0')}")
C10D_BACKEND = "spyreccl"

# DLFloat16 (1-6-9 format: 9 mantissa bits) holds every integer up to 2**10
# exactly. The same constants and checks live in tests/distributed/utils.py.
EXACT_LIMIT = 1024.0
# Algorithms that accumulate rank by rank, a chain N - 1 deep instead of a tree
# of depth ceil(log2 N). spyre-comms upper-cases env values before matching.
SEQUENTIAL_ALGOS = frozenset({"PROGRESSIVE"})


def accumulation_depth(comm_size):
    """Longest chain of DLFloat16 additions for the selected algorithm."""
    if comm_size <= 1:
        return 1
    if os.environ.get("COLL_REDUCE_ALGO", "").upper() in SEQUENTIAL_ALGOS:
        return comm_size - 1
    return math.ceil(math.log2(comm_size))


def check_close(result, expected, comm_size):
    """Check a SUM of non-negative, DLFloat16-exact integers against the exact sum.

    Sums up to 1024 are exactly representable in any reduction order, so they
    must match bit for bit. Larger sums may round: the error is bounded by the
    accumulation depth times the DLFloat16 ULP at the largest sum.
    """
    result = result.float()
    expected = expected.float()
    exact = expected <= EXACT_LIMIT
    if not torch.equal(result[exact], expected[exact]):
        raise RuntimeError("sums <= 1024 must be exact, but the result differs")
    if (~exact).any():
        ulp = 2.0 ** (math.floor(math.log2(float(expected.max()))) - 9)
        atol = accumulation_depth(comm_size) * ulp
        if not torch.allclose(result[~exact], expected[~exact], atol=atol, rtol=0.0):
            raise RuntimeError(f"sums > 1024 differ by more than atol={atol}")


def run_test(comm_rank, comm_size, async_op=False):
    """Run a reduce test where all ranks contribute and root receives the sum.

    Args:
        comm_rank: Rank of the current process
        comm_size: Total number of processes
        async_op: If True, launch the collective asynchronously and overlap CPU
                  work with the hardware operation before calling work.wait().
    """
    global DEVICE

    num_elements = 128

    # Create contiguous range for this rank: rank 0 gets [0..num_elements-1],
    # rank 1 gets [num_elements..2*num_elements-1], etc. The inputs are exact in
    # DLFloat16 only up to 1024, so this example needs
    # comm_size * num_elements <= 1025.
    start_value = comm_rank * num_elements
    end_value = start_value + num_elements
    input_tensor = torch.arange(start_value, end_value, dtype=torch.float16)

    print("-" * 70)
    print(
        f"[{comm_rank} of {comm_size}] Input Tensor (Before Reduce): {input_tensor.shape}"
    )
    print(f"[{comm_rank} of {comm_size}] {input_tensor[:10]} .. {input_tensor[-10:]}")

    # Send input tensor to Spyre device
    input_device = input_tensor.to(DEVICE)

    # Expected result: sum of all ranks' contributions at each position
    # Position i gets: (0*num_elements + i) + (1*num_elements + i) + ... + ((comm_size-1)*num_elements + i)
    # = i*comm_size + num_elements*(0 + 1 + ... + (comm_size-1))
    # = i*comm_size + num_elements*comm_size*(comm_size-1)/2
    expected_tensor = (
        torch.arange(num_elements, dtype=torch.float32) * comm_size
        + num_elements * comm_size * (comm_size - 1) / 2
    )

    if async_op:
        # Launch reduce asynchronously — returns a Work handle immediately
        print(f"[{comm_rank} of {comm_size}] Reduce Tensor (SUM, async): Spyre")
        work = dist.reduce(input_device, dst=0, op=dist.ReduceOp.SUM, async_op=True)

        # Note: Opportunity for overlapping of host activities with asynchronous communication.

        # Block until the async collective has completed
        work.wait()
    else:
        print(f"[{comm_rank} of {comm_size}] Reduce Tensor (SUM): Spyre")
        dist.reduce(input_device, dst=0, op=dist.ReduceOp.SUM)

    # Check the result at root. Every rank takes part in the verdict exchange
    # below, so a failure at root stops the other ranks instead of hanging them.
    failure = None
    if comm_rank == 0:
        result = input_device.to("cpu")
        print(
            f"[{comm_rank} of {comm_size}] Reduced Tensor at root (SUM of all ranks):"
        )
        print(f"[{comm_rank} of {comm_size}] {result[:10]} .. {result[-10:]}")
        print(f"  Expected values: {expected_tensor[:10]} .. {expected_tensor[-10:]}")
        try:
            check_close(result, expected_tensor, comm_size)
        except RuntimeError as exc:
            failure = exc
    else:
        mode = " (async, input consumed)" if async_op else " (input consumed)"
        print(f"[{comm_rank} of {comm_size}] Non-root rank completed reduce{mode}")

    verdict = torch.tensor([0 if failure is None else 1], dtype=torch.int32)
    dist.all_reduce(verdict, op=dist.ReduceOp.MAX)
    if failure is not None:
        raise RuntimeError(
            f"[{comm_rank} of {comm_size}] Reduce result is incorrect: {failure}"
        )
    if verdict.item():
        raise RuntimeError(
            f"[{comm_rank} of {comm_size}] Reduce failed: another rank reported a mismatch"
        )
    print(f"[{comm_rank} of {comm_size}] Reduced tensor is correct")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Distributed reduce example")
    parser.add_argument(
        "--async",
        dest="async_op",
        action="store_true",
        default=False,
        help="Launch reduce asynchronously (async_op=True)",
    )
    args = parser.parse_args()

    # Check that the c10d backend was loaded properly
    if dist.distributed_c10d.is_backend_available(C10D_BACKEND) is False:
        raise RuntimeError(f"Error: Missing the C10 Backend {C10D_BACKEND}")
    if C10D_BACKEND != dist.get_default_backend_for_device("spyre"):
        raise RuntimeError(
            f"Error: Missing a C10 Backend for {'spyre'}! Expected {C10D_BACKEND}"
        )

    # Initialize the distributed environment
    # Add 'cpu:gloo' since we want to use the backend as well
    print("# Initialize Distributed Group ")
    dist.init_process_group(
        f"cpu:gloo,spyre:{C10D_BACKEND}", timeout=timedelta(seconds=120)
    )

    comm_size = dist.get_world_size()
    comm_rank = dist.get_rank()

    run_test(comm_rank, comm_size, async_op=args.async_op)

    dist.destroy_process_group()
