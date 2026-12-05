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

"""The MoE per-expert MLP block on sharded tensors, in ONE compiled graph.

Milestone A of the sharded-MoE epic (#6162 / #6985): the compute the
dispatch/combine milestones will feed. Two forms of

    y = act(x @ W1) @ W2

- the 2-D form a token-major graph sees: a column-parallel mm (W1 sharded
  on its output dim), the activation on the N-sharded intermediate, then a
  row-parallel mm (W2 sharded on its contraction dim) whose result is
  ordinary, like any cross-core combine result. The chain crosses the
  N-sharded-to-K-sharded transition between W1's output and W2's input
  inside one graph;
- the 3-D batched-expert form: x, W1, W2 all [E*n, ...] Shard(0), the
  #6174 expert-GEMM shape, chained through the activation on a sharded
  intermediate (#6631).

Inputs are small integers and multiples of 1/8, exact in fp16/DL16: the
activation output stays a small integer and the final contraction sums
multiples of 1/8 far below 2048, so comparisons against the CPU reference
are ``torch.equal``.

The device tests need ``SENCORES`` in (8, 16) and a Flex device mode that
admits sharded allocations (``FLEX_DEVICE=EMUL1p5``), fixed at process
start; ``test_device_suite_in_emulation_shape`` re-runs this file per shape.
"""

from __future__ import annotations

import pytest
import torch
from device_env import num_shards
from device_suite import make_device_suite_test, requires_emulation
from torch.distributed.tensor import Replicate, Shard

from torch_spyre.execution import kernel_runner


def expects_raise(test):
    """Tag a rejection test (see tests/inductor/utils_inductor.py)."""
    test._expects_raise = True
    return test


# The subprocess wrapper that re-runs this file per (mode, shards) shape on
# a VF-mode host, and the gating of the device tests below, live in
# device_suite.py (shared with the other sharding device files); conftest.py
# guards that they actually executed.
test_device_suite_in_emulation_shape = make_device_suite_test(__file__)


@pytest.fixture(autouse=True)
def fresh_dynamo():
    # Tests compile the same lambda shapes; a clean Dynamo cache keeps
    # recompile limits and earlier guards from changing the path.
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.fixture
def launched(monkeypatch):
    """Code dirs of every SDSC kernel launched in the test."""
    runs: list[str] = []
    run = kernel_runner.SpyreSDSCKernelRunner.run

    def record(self, *args):
        runs.append(self.code_dir)
        return run(self, *args)

    monkeypatch.setattr(kernel_runner.SpyreSDSCKernelRunner, "run", record)
    return runs


def _sharded(cpu: torch.Tensor, dim: int, n: int) -> torch.Tensor:
    return torch.spyre.to_sharded(cpu, Shard(dim), num_shards=n)


def _sign(shape, seed=0) -> torch.Tensor:
    """Integers in {-1, 0, 1}: the first GEMM's operands, so the activation
    output stays a small integer."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-3, 4, shape, generator=generator).sign().to(torch.float16)


def _eighths(shape, seed=0) -> torch.Tensor:
    """Multiples of 1/8 in {-1, 0, 1} scaled: the second GEMM's weight, so
    the final contraction sums stay multiples of 1/8 far below 2048 (the
    DL16 grid keeps only multiples of 4 above 2048, and one fraction bit
    fewer than fp16 below)."""
    return _sign(shape, seed) * 0.125


@requires_emulation
def test_mlp_2d_column_parallel_then_row_parallel_matches_cpu(launched):
    """act(x @ W1) @ W2 in one graph: W1 Shard(1) (column-parallel, the
    first-MLP-layer pattern), the activation on the N-sharded intermediate,
    W2 Shard(0) (row-parallel, K-sharded) consuming it. The placement
    algebra admits the chain without any dispatch-join rule: W1's output
    Shard(1) is exactly the row-parallel gate's expected K-sharded operand.

    This is the acceptance criterion #6175 and #6176 each deferred to the
    other: a row-parallel matmul consuming a column-sharded result in the
    same graph."""
    n = num_shards()
    t, d, f_per_shard = 64, 64, 64
    f = f_per_shard * n
    x_cpu = _sign((t, d))
    w1_cpu = _sign((d, f), seed=1)
    w2_cpu = _eighths((f, d), seed=2)
    x = x_cpu.to("spyre")
    w1 = _sharded(w1_cpu, 1, n)
    w2 = _sharded(w2_cpu, 0, n)

    y = torch.compile(lambda a, b, c: torch.relu(a @ b) @ c, dynamic=False)(x, w1, w2)

    ref = torch.relu(x_cpu @ w1_cpu) @ w2_cpu
    assert not torch.spyre.is_sharded(y)
    assert torch.equal(y.cpu(), ref)
    # The whole chain -- column-parallel GEMM, activation on the sharded
    # intermediate, row-parallel GEMM with its cross-core combine -- runs as
    # one non-unified kernel launch, not one compiled call per op.
    assert len(launched) == 1, launched


@requires_emulation
def test_mlp_2d_chain_residual_add_against_replicated_operand(launched):
    """The block's residual add in the 2-D form: the ordinary MLP result
    plus a Replicate()d shared-expert output (the combine placeholder --
    the real combine is milestone C, #6985)."""
    n = num_shards()
    t, d, f_per_shard = 64, 64, 64
    f = f_per_shard * n
    x_cpu = _sign((t, d))
    w1_cpu = _sign((d, f), seed=1)
    w2_cpu = _eighths((f, d), seed=2)
    r_cpu = _sign((t, d), seed=3) * 0.125
    x = x_cpu.to("spyre")
    w1 = _sharded(w1_cpu, 1, n)
    w2 = _sharded(w2_cpu, 0, n)
    r = torch.spyre.to_sharded(r_cpu, Replicate())

    y = torch.compile(lambda a, b, c, e: torch.relu(a @ b) @ c + e, dynamic=False)(
        x, w1, w2, r
    )

    ref = torch.relu(x_cpu @ w1_cpu) @ w2_cpu + r_cpu
    assert not torch.spyre.is_sharded(y)
    assert torch.equal(y.cpu(), ref)


@requires_emulation
def test_mlp_3d_expert_chain_matches_cpu(launched):
    """The batched-expert form: x [E*n, T, d], W1 [E*n, d, F], W2 [E*n, F, d]
    all Shard(0) -- each core runs its own experts' two GEMMs, with the
    activation carried between them on a sharded intermediate (#6631). The
    result stays sharded on the expert dim, ready for the combine."""
    n = num_shards()
    experts_per_shard, t, d = 2, 64, 64
    e = experts_per_shard * n
    f = 4 * d
    x_cpu = _sign((e, t, d))
    w1_cpu = _sign((e, d, f), seed=1)
    w2_cpu = _eighths((e, f, d), seed=2)
    x = _sharded(x_cpu, 0, n)
    w1 = _sharded(w1_cpu, 0, n)
    w2 = _sharded(w2_cpu, 0, n)

    y = torch.compile(lambda a, b, c: torch.relu(torch.bmm(a, b)) @ c, dynamic=False)(
        x, w1, w2
    )

    ref = torch.relu(torch.bmm(x_cpu, w1_cpu)) @ w2_cpu
    assert torch.spyre.is_sharded(y)
    info = torch.spyre.sharding_info(y)
    assert info.placement == Shard(0) and info.num_shards == n
    assert tuple(y.shape) == (e, t, d)
    assert torch.equal(y.cpu(), ref)
    # Both expert GEMMs and the activation between them run as one
    # non-unified kernel launch over the per-core expert shards.
    assert len(launched) == 1, launched


@requires_emulation
def test_mlp_3d_expert_chain_residual_add_against_replicated_operand(launched):
    """The block's residual add in the batched-expert form: the sharded MLP
    result plus a Replicate()d shared output of the same shape (the combine
    placeholder; the real combine is milestone C, #6985)."""
    n = num_shards()
    experts_per_shard, t, d = 2, 64, 64
    e = experts_per_shard * n
    f = 4 * d
    x_cpu = _sign((e, t, d))
    w1_cpu = _sign((e, d, f), seed=1)
    w2_cpu = _eighths((e, f, d), seed=2)
    r_cpu = _sign((e, t, d), seed=3) * 0.125
    x = _sharded(x_cpu, 0, n)
    w1 = _sharded(w1_cpu, 0, n)
    w2 = _sharded(w2_cpu, 0, n)
    r = torch.spyre.to_sharded(r_cpu, Replicate())

    y = torch.compile(
        lambda a, b, c, e_: torch.relu(torch.bmm(a, b)) @ c + e_, dynamic=False
    )(x, w1, w2, r)

    ref = torch.relu(torch.bmm(x_cpu, w1_cpu)) @ w2_cpu + r_cpu
    assert torch.spyre.is_sharded(y)
    info = torch.spyre.sharding_info(y)
    assert info.placement == Shard(0) and info.num_shards == n
    assert torch.equal(y.cpu(), ref)


@requires_emulation
def test_shared_expert_row_sharded_mm_with_plain_weight(launched):
    """The shared expert runs on the same tokens as the routed experts: x
    [T, d] Shard(0) against an unsharded W_shared -- the row-sharded mm
    with a plain weight (#6177), assembled here as part of the MoE block
    rather than on its own."""
    n = num_shards()
    t, d, out = 64, 64, 64
    x_cpu = _sign((t * n, d))
    w_cpu = _eighths((d, out), seed=5)
    x = _sharded(x_cpu, 0, n)
    w = w_cpu.to("spyre")

    y = torch.compile(lambda a, b: torch.mm(a, b), dynamic=False)(x, w)

    assert len(launched) == 1, launched
    assert torch.spyre.is_sharded(y)
    info = torch.spyre.sharding_info(y)
    assert info.placement == Shard(0) and info.num_shards == n
    assert torch.equal(y.cpu(), torch.mm(x_cpu, w_cpu))
