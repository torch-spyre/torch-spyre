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

"""Compiled torch.bmm / torch.mm on sharded tensors (non-unified kernels).

Four shapes, one kernel class:

- batch-sharded bmm (the expert-parallel shape, #6174): both operands
  sharded on the batch dim, so core c multiplies input shard c of both
  operands and writes output shard c;
- row-sharded mm with a plain weight (#6177): x [T, d] Shard(0), the
  weight an unsharded graph input read whole by every core through
  ordinary unified addressing, output [T, out] sharded on the row dim;
- column-parallel mm with a plain input (#6176): x [T, d] unsharded or
  Replicate()d, w [d, out] Shard(1); every core reads all of x, multiplies
  it by its own columns of w, and writes its own columns of the output
  (the first-MLP-layer / QKV-projection pattern). The batched 3-D form
  (plain x [B, T, d], w [B, d, out] Shard(2)) is the same admission: the
  gate takes the output's last dim for 2-D through 4-D operands (higher
  ranks fail closed at a different, earlier check). A 3-D x against a 2-D
  sharded w is
  a different, still-rejected shape (#6998).

- row-parallel mm/bmm (#6175): both operands sharded on the contraction
  dim K, a matched contraction pair keyed structurally (every sharded
  read's shard dim is its own contraction dim), so the shard dims may
  differ numerically (x [M, K] Shard(1), w [K, N] Shard(0)) or coincide
  (the nn.Linear form, which the planner admits but the layout gate
  rejects; #7017). Core c multiplies its K slices into a partial [M, N]
  and the backend combines the partials across cores (the split-K
  combine); the result is an ordinary unsharded tensor, like a
  cross-shard reduction result.

torch-spyre lowers bmm and mm to one Reduction node with two loaders (a
fused multiply-accumulate over the contraction dim), so both are two-read
shard-local reductions -- the same class as the single-read reductions in
test_sharded_reduction.py, admitted by the same planner.

The device tests need ``SENCORES`` in (8, 16) and a Flex device mode that
admits sharded allocations (``FLEX_DEVICE=EMUL1p5``), fixed at process
start. ``test_device_suite_in_emulation_shape`` runs this file in a
subprocess for each shape, so a plain ``pytest`` run (and CI) covers all of
them; the per-shape tests skip in a process without that environment.

Inputs are small integers, exact in fp16: products stay below 16 and sums
over the contraction dim below 2048, so comparisons against the CPU
reference are ``torch.equal``.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from device_env import num_shards
from device_suite import make_device_suite_test, requires_emulation
from torch.distributed.tensor import Replicate, Shard

from torch_spyre.execution import kernel_runner


def expects_raise(test):
    """Tag a rejection test (see tests/inductor/utils_inductor.py)."""
    test._expects_raise = True
    return test


# The subprocess wrapper that re-runs this file per (mode, shards)
# shape on a VF-mode host, and the gating of the device tests below,
# live in device_suite.py (shared with the other sharding device
# files); conftest.py guards that they actually executed.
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


def _small_ints(shape, seed=0) -> torch.Tensor:
    # Integers in [-3, 4): bmm products stay below 16 and sums over the
    # contraction dim below 2048, exact in fp16.
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-3, 4, shape, generator=generator).to(torch.float16)


def _bmm_shapes(expert_per_shard, t, d, out):
    """(x shape, w shape): batch = expert_per_shard * num_shards."""
    n = num_shards()
    return (expert_per_shard * n, t, d), (expert_per_shard * n, d, out)


@requires_emulation
@pytest.mark.parametrize(
    "expert_per_shard, t, d, out",
    [
        (2, 64, 64, 64),  # the #6174 smoke shape
        (2, 32, 128, 64),  # T != d != out, K spans two sticks
        (1, 64, 64, 32),  # one expert per shard, narrow output
    ],
    ids=["smoke_shape", "asymmetric", "one_expert"],
)
def test_batch_sharded_bmm_matches_cpu(launched, expert_per_shard, t, d, out):
    """Both operands Shard(0): core c multiplies shard c of each."""
    n = num_shards()
    x_shape, w_shape = _bmm_shapes(expert_per_shard, t, d, out)
    x_cpu = _small_ints(x_shape)
    w_cpu = _small_ints(w_shape, seed=1)
    x, w = _sharded(x_cpu, 0, n), _sharded(w_cpu, 0, n)

    y = torch.compile(lambda a, b: torch.bmm(a, b), dynamic=False)(x, w)

    assert len(launched) == 1, launched
    assert torch.spyre.is_sharded(y)
    info = torch.spyre.sharding_info(y)
    assert info.placement == Shard(0) and info.num_shards == n
    assert tuple(y.shape) == x_shape[:1] + (t, out)
    assert torch.equal(y.cpu(), torch.bmm(x_cpu, w_cpu))


@requires_emulation
@pytest.mark.parametrize(
    "expert_per_shard, t, d, out",
    [
        (2, 64, 64, 64),  # width 64 = a whole write group in both dtypes
        (2, 32, 128, 64),  # K spans two sticks
    ],
    ids=["smoke_shape", "asymmetric"],
)
def test_batch_sharded_bmm_with_fp32_cast_operand_matches_cpu(
    expert_per_shard, t, d, out
):
    """An fp32 operand cast to fp16 feeds a batch-sharded bmm (#5828): the
    cast's staggered output stays internal (chunk-addressed, then shuffled to
    STANDARD for the reduction), and the result is bit-exact."""
    n = num_shards()
    x_shape, w_shape = _bmm_shapes(expert_per_shard, t, d, out)
    x_cpu = _small_ints(x_shape)
    w_cpu = _small_ints(w_shape, seed=1).to(torch.float32)
    x, w = _sharded(x_cpu, 0, n), _sharded(w_cpu, 0, n)

    y = torch.compile(lambda a, b: torch.bmm(a, b.half()), dynamic=False)(x, w)

    assert torch.spyre.is_sharded(y)
    info = torch.spyre.sharding_info(y)
    assert info.placement == Shard(0) and info.num_shards == n
    assert torch.equal(y.cpu(), torch.bmm(x_cpu, w_cpu.half()))


@requires_emulation
@expects_raise
def test_batch_sharded_bmm_cast_operand_narrow_output_fails_closed():
    """The fp32->fp16 cast whose output row is a partial write group (32 fp16
    elements, half a stick) is padded to a whole stick pair, changing its
    device geometry from the default's, so the sharded gate rejects it."""
    n = num_shards()
    x_shape, w_shape = _bmm_shapes(1, 64, 64, 32)
    x_cpu = _small_ints(x_shape)
    w_cpu = _small_ints(w_shape, seed=1).to(torch.float32)
    x, w = _sharded(x_cpu, 0, n), _sharded(w_cpu, 0, n)

    with pytest.raises(RuntimeError, match="addresses the same bytes as the default"):
        torch.compile(lambda a, b: torch.bmm(a, b.half()), dynamic=False)(x, w)


@requires_emulation
def test_batch_sharded_bmm_feeds_a_sharded_pointwise_op(launched):
    """The sharded bmm result is a valid input to a later compiled call."""
    n = num_shards()
    x_shape, w_shape = _bmm_shapes(2, 64, 64, 64)
    x_cpu = _small_ints(x_shape)
    w_cpu = _small_ints(w_shape, seed=1)
    b_cpu = _small_ints(x_shape[:1] + (64, 64), seed=2)
    x, w = _sharded(x_cpu, 0, n), _sharded(w_cpu, 0, n)
    b = _sharded(b_cpu, 0, n)

    y = torch.compile(lambda a, c: torch.bmm(a, c), dynamic=False)(x, w)
    z = torch.compile(lambda u, v: u + v, dynamic=False)(y, b)

    assert len(launched) == 2, launched
    assert torch.spyre.is_sharded(z)
    assert torch.equal(z.cpu(), torch.bmm(x_cpu, w_cpu) + b_cpu)


@requires_emulation
@pytest.mark.parametrize(
    "t, d, out",
    [
        (64, 64, 64),
        (32, 128, 64),  # K spans two sticks
        (64, 64, 32),  # narrow output
    ],
    ids=["square", "two_stick_k", "narrow_out"],
)
def test_row_sharded_mm_with_plain_weight_matches_cpu(launched, t, d, out):
    """The #6177 shape: x [T, d] Shard(0), w [d, out] an unsharded graph input.

    Core c multiplies input rows of shard c against the whole weight --
    the weight keeps ordinary unified addressing -- and writes output shard
    c; the result stays sharded on the row dim.
    """
    n = num_shards()
    x_cpu = _small_ints((t * n, d))
    w_cpu = _small_ints((d, out), seed=3)
    x = _sharded(x_cpu, 0, n)
    w = w_cpu.to("spyre")

    y = torch.compile(lambda a, b: torch.mm(a, b), dynamic=False)(x, w)

    assert len(launched) == 1, launched
    assert torch.spyre.is_sharded(y)
    info = torch.spyre.sharding_info(y)
    assert info.placement == Shard(0) and info.num_shards == n
    assert tuple(y.shape) == (t * n, out)
    assert torch.equal(y.cpu(), torch.mm(x_cpu, w_cpu))


@requires_emulation
def test_row_sharded_mm_feeds_a_sharded_pointwise_op(launched):
    """The sharded mm result is a valid input to a later compiled call."""
    n = num_shards()
    x_cpu = _small_ints((64 * n, 64))
    w_cpu = _small_ints((64, 64), seed=3)
    b_cpu = _small_ints((64 * n, 64), seed=4)
    x, b = _sharded(x_cpu, 0, n), _sharded(b_cpu, 0, n)
    w = w_cpu.to("spyre")

    y = torch.compile(lambda a, c: torch.mm(a, c), dynamic=False)(x, w)
    z = torch.compile(lambda u, v: u + v, dynamic=False)(y, b)

    assert len(launched) == 2, launched
    assert torch.spyre.is_sharded(z)
    assert torch.equal(z.cpu(), torch.mm(x_cpu, w_cpu) + b_cpu)


@requires_emulation
@expects_raise
def test_mm_with_computed_weight_fails_at_compile():
    """The unsharded weight must be a read-only replica: a weight computed
    in the graph would be placed by planning passes that know nothing
    about the shard plan, so it fails closed with the replica-source
    message."""
    n = num_shards()
    x = _sharded(_small_ints((64 * n, 64)), 0, n)
    w = _small_ints((64, 64), seed=3).to("spyre")

    with pytest.raises(RuntimeError, match="scalar constant or a graph input"):
        torch.compile(lambda a, b: torch.mm(a, b * 2), dynamic=False)(x, w)


@requires_emulation
@pytest.mark.parametrize(
    "fn, setup, match",
    [
        # The mixed shape (#6175): an operand sharded on its contraction
        # dim needs the other sharded on the contraction dim too (the
        # row-parallel shape); a plain operand opposite it has no admission.
        (
            lambda a, b: torch.mm(a, b),
            "k_sharded",
            "needs the other operand sharded on the contraction dim too",
        ),
        # The weight sharded on its contraction dim K is the same shape
        # from the other side, with the same gate.
        (
            lambda a, b: torch.mm(a, b),
            "w_k_sharded",
            "needs the other operand sharded on the contraction dim too",
        ),
    ],
    ids=["contraction_dim", "contraction_dim_weight"],
)
@expects_raise
def test_mm_rejects_other_shardings(fn, setup, match):
    n = num_shards()
    if setup == "k_sharded":
        x = _sharded(_small_ints((64, 64 * n)), 1, n)
        w = _small_ints((64 * n, 64), seed=3).to("spyre")
    else:
        x = _small_ints((64, 64 * n)).to("spyre")
        w = _sharded(_small_ints((64 * n, 64), seed=3), 0, n)

    with pytest.raises(RuntimeError, match=match):
        torch.compile(fn, dynamic=False)(x, w)


@requires_emulation
@pytest.mark.parametrize(
    "t, d, out_per_shard",
    [
        (64, 64, 64),  # the #6176 smoke shape
        (128, 128, 64),  # M and K differ, K spans two sticks
        (32, 64, 128),  # few rows, a wide shard
    ],
    ids=["smoke_shape", "asymmetric", "few_rows"],
)
def test_column_sharded_mm_with_plain_input_matches_cpu(launched, t, d, out_per_shard):
    """The #6176 shape: x [t, d] an unsharded graph input, w [d, out] Shard(1).

    Core c reads all of x through ordinary unified addressing, multiplies
    it by its own columns of w, and writes its own columns of the result;
    the result stays sharded on the output-features dim. This is the
    first-MLP-layer / QKV-projection pattern.
    """
    n = num_shards()
    out = out_per_shard * n
    x_cpu = _small_ints((t, d))
    w_cpu = _small_ints((d, out), seed=3)
    x = x_cpu.to("spyre")
    w = _sharded(w_cpu, 1, n)

    y = torch.compile(lambda a, b: torch.mm(a, b), dynamic=False)(x, w)

    assert len(launched) == 1, launched
    assert torch.spyre.is_sharded(y)
    info = torch.spyre.sharding_info(y)
    assert info.placement == Shard(1) and info.num_shards == n
    assert tuple(y.shape) == (t, out)
    assert torch.equal(y.cpu(), torch.mm(x_cpu, w_cpu))


@requires_emulation
def test_column_sharded_mm_with_replicated_input_matches_cpu(launched):
    """A Replicate() input is the same unified copy a plain one is (#6658):
    column-parallel mm works unchanged with either, keeping every core's
    read of x local on native 1p5 (one copy per memory group)."""
    n = num_shards()
    x_cpu = _small_ints((64, 64))
    w_cpu = _small_ints((64, 64 * n), seed=3)
    x = torch.spyre.to_sharded(x_cpu, Replicate())
    w = _sharded(w_cpu, 1, n)

    y = torch.compile(lambda a, b: torch.mm(a, b), dynamic=False)(x, w)

    assert len(launched) == 1, launched
    assert torch.spyre.is_sharded(y)
    info = torch.spyre.sharding_info(y)
    assert info.placement == Shard(1) and info.num_shards == n
    assert torch.equal(y.cpu(), torch.mm(x_cpu, w_cpu))


@requires_emulation
def test_column_sharded_mm_reads_only_its_own_weight_shard(launched):
    """Each shard of w is read only by its own core: fill shard c's columns
    with one distinct value, so any core reading another core's columns
    (or the whole weight as one slice) changes the result."""
    n = num_shards()
    t, d, out_per_shard = 64, 64, 64
    x_cpu = _small_ints((t, d))
    x_cpu = ((x_cpu > 0).to(torch.float16) - (x_cpu < 0).to(torch.float16)) * 0.5
    w_cpu = torch.empty(d, out_per_shard * n, dtype=torch.float16)
    for c in range(n):
        # One distinct NONZERO value per shard (c - n/2 + 1/2: a zero at
        # shard n/2 would hide a missing write, since the reference result
        # is zero there too). The w values are half-integers in
        # [-7.5, 7.5] at 16 shards; their products with x's +/-1/2 entries
        # are quarter-integers, so every partial sum over d is a
        # quarter-integer of magnitude <= 240 --
        # exact on the device, which accumulates in DL16 (spacing 1/4
        # there), and in fp16 on the host.
        w_cpu[:, c * out_per_shard : (c + 1) * out_per_shard] = c - n // 2 + 0.5
    x, w = x_cpu.to("spyre"), _sharded(w_cpu, 1, n)

    y = torch.compile(lambda a, b: torch.mm(a, b), dynamic=False)(x, w)

    assert len(launched) == 1, launched
    assert torch.equal(y.cpu(), torch.mm(x_cpu, w_cpu))


@requires_emulation
@pytest.mark.parametrize(
    "t, d, out_per_shard, match",
    [
        # A real limit (same as the batch-sharded suite's sub_stick_k): a
        # contraction dim below a stick forces a relayout of the plain
        # input, and the graph is rejected by the in-place-writes check.
        (64, 32, 64, "in-place writes of sharded data into an unsharded"),
        # A real limit: a per-core output slice below a stick (32 columns)
        # splits a stick between cores, which chunk addressing cannot do;
        # the shard layout check rejects the weight.
        (64, 64, 32, "whole device dims of whole sticks"),
    ],
    ids=["sub_stick_k", "sub_stick_n"],
)
@expects_raise
def test_column_sharded_mm_rejects_sub_stick_dims(t, d, out_per_shard, match):
    n = num_shards()
    x = _small_ints((t, d)).to("spyre")
    w = _sharded(_small_ints((d, out_per_shard * n), seed=3), 1, n)

    with pytest.raises(RuntimeError, match=match):
        torch.compile(lambda a, b: torch.mm(a, b), dynamic=False)(x, w)


@requires_emulation
def test_column_sharded_mm_feeds_a_sharded_pointwise_op(launched):
    """The column-sharded result is a valid input to a later compiled call."""
    n = num_shards()
    x_cpu = _small_ints((64, 64))
    w_cpu = _small_ints((64, 64 * n), seed=3)
    b_cpu = _small_ints((64, 64 * n), seed=4)
    x = x_cpu.to("spyre")
    w, b = _sharded(w_cpu, 1, n), _sharded(b_cpu, 1, n)

    y = torch.compile(lambda a, c: torch.mm(a, c), dynamic=False)(x, w)
    z = torch.compile(lambda u, v: u + v, dynamic=False)(y, b)

    assert len(launched) == 2, launched
    assert torch.spyre.is_sharded(z)
    assert torch.equal(z.cpu(), torch.mm(x_cpu, w_cpu) + b_cpu)


@requires_emulation
@pytest.mark.parametrize(
    "batch_dims",
    [(2,), (2, 2)],
    ids=["3d", "4d"],
)
def test_column_sharded_bmm_with_plain_input_matches_cpu(launched, batch_dims):
    """The batched form of #6176: plain x [.., M, K], w [.., K, N] sharded
    on its last dim. The gate admits the output's last dim for 2-D through
    4-D operands, so it admits this exactly like the 2-D mm: every core
    reads all of x, multiplies it by its own columns of w, and writes its
    own columns of the result, sharded on the last dim.

    Not to be conflated with the still-rejected 3-D shape of #6998: an
    ACTIVATION read through a leading batch dim (a 2-D column-sharded
    weight against a 3-D x, see
    test_column_sharded_matmul_with_3d_input_fails_at_the_shard_dim_remap).
    Here both operands carry the batch dims, so the shard-dim remap is the
    identity and only the output's last dim is pinned."""
    n = num_shards()
    m, k, out_per_shard = 16, 64, 64
    shard_dim = len(batch_dims) + 1
    x_cpu = _small_ints((*batch_dims, m, k))
    w_cpu = _small_ints((*batch_dims, k, out_per_shard * n), seed=3)
    x = x_cpu.to("spyre")
    w = _sharded(w_cpu, shard_dim, n)

    y = torch.compile(lambda a, c: torch.matmul(a, c), dynamic=False)(x, w)

    assert len(launched) == 1, launched
    assert torch.spyre.is_sharded(y)
    info = torch.spyre.sharding_info(y)
    assert info.placement == Shard(shard_dim) and info.num_shards == n
    assert tuple(y.shape) == (*batch_dims, m, out_per_shard * n)
    assert torch.equal(y.cpu(), torch.matmul(x_cpu, w_cpu))


@requires_emulation
@expects_raise
def test_column_sharded_matmul_rank_5_fails_at_the_read_check():
    """A 5-D matmul with the weight sharded on its last dim (per-core
    columns whole sticks) fails closed at the per-read dim analysis
    (_reduced_input_dims): Inductor flattens the 5-D matmul's batch dims
    into a 3-D bmm before the planner, so the sharded weight is read
    through a merged-batch reshape that is not a plain contiguous walk of
    its own 5-D shape, and the read check rejects it. The planner's
    reduction node is 3-D, so the output-rank gate
    (_check_mixed_matmul_output_rank, which names the 2-D-through-4-D
    boundary) never sees this shape -- it is defense in depth, pinned by
    the host-side unit test below. 2-D through 4-D are the measured,
    tested range (the parametrized test above); this pins the rank-5
    boundary."""
    n = num_shards()
    x_cpu = _small_ints((2, 2, 2, 16, 64))
    w_cpu = _small_ints((2, 2, 2, 64, 64 * n), seed=3)
    x = x_cpu.to("spyre")
    w = _sharded(w_cpu, 4, n)

    with pytest.raises(RuntimeError, match="cannot find input dim"):
        torch.compile(lambda a, b: torch.matmul(a, b), dynamic=False)(x, w)


@requires_emulation
@pytest.mark.parametrize(
    "w_shard_dim",
    [1, None],
    ids=["different_placement", "unsharded_operand"],
)
@expects_raise
def test_batch_sharded_bmm_rejects_mixed_operands(w_shard_dim):
    """Fail closed: every operand must be sharded on the same dim, or be a
    replica the whole kernel can read.

    Shard(0) x Shard(1) is a different placement (the contraction dim
    sharded on one side only). A full-size plain weight is not a replica:
    its read walks the batch dim, so each core would need a different
    slice of it (row-sharded mm's weight works because nothing of it
    lives on the split dim). Both need redistribution or slicing, which
    non-unified kernels do not do.
    """
    n = num_shards()
    x_shape, w_shape = _bmm_shapes(2, 64, 64, 64)
    x_cpu = _small_ints(x_shape)
    w_cpu = _small_ints(w_shape, seed=1)
    x = _sharded(x_cpu, 0, n)
    w = (
        _sharded(w_cpu, w_shard_dim, n)
        if w_shard_dim is not None
        else w_cpu.to("spyre")
    )

    # A different placement hits the placement-agreement check; a plain
    # operand that spans the shard dim hits the read-whole check.
    expected = (
        "cannot combine operands sharded"
        if w_shard_dim is not None
        else "read an unsharded operand"
    )
    with pytest.raises(RuntimeError, match=expected):
        torch.compile(lambda a, b: torch.bmm(a, b), dynamic=False)(x, w)


@requires_emulation
def test_row_sharded_3d_matmul_with_plain_weight_matches_cpu(launched):
    """3-D input times 2-D weight (a batch of rows against one weight):
    lower_mm's (3D, 2D) path, same two-loader reduction, so it takes the
    row-sharded admission unchanged."""
    n = num_shards()
    x_cpu = _small_ints((2 * n, 64, 64), seed=5)
    w_cpu = _small_ints((64, 64), seed=6)
    x = _sharded(x_cpu, 0, n)
    w = w_cpu.to("spyre")

    y = torch.compile(lambda a, b: torch.matmul(a, b), dynamic=False)(x, w)

    assert len(launched) == 1, launched
    assert torch.spyre.is_sharded(y)
    info = torch.spyre.sharding_info(y)
    assert info.placement == Shard(0) and info.num_shards == n
    assert tuple(y.shape) == (2 * n, 64, 64)
    assert torch.equal(y.cpu(), torch.matmul(x_cpu, w_cpu))


@requires_emulation
def test_row_sharded_mm_with_sub_stick_rows_matches_cpu(launched):
    """Rows shorter than a stick: the row count per core (16) is below the
    64-element stick, and the kernel is still bit-exact -- the row dim
    being the shard dim keeps each core's rows contiguous in its chunk."""
    n = num_shards()
    x_cpu = _small_ints((16 * n, 64), seed=7)
    w_cpu = _small_ints((64, 64), seed=8)
    x = _sharded(x_cpu, 0, n)
    w = w_cpu.to("spyre")

    y = torch.compile(lambda a, b: torch.mm(a, b), dynamic=False)(x, w)

    assert len(launched) == 1, launched
    assert torch.spyre.is_sharded(y)
    assert torch.equal(y.cpu(), torch.mm(x_cpu, w_cpu))


@requires_emulation
def test_batch_sharded_bmm_sub_stick_rows_matches_cpu(launched):
    """Rows shorter than a stick on a two-stick output: the row count per
    core (16) is below the 64-element stick. This used to be rejected --
    the analytic matmul cost model re-priced the split and committed a
    division that ignored the shard pin, so the codegen guard caught the
    result -- until the cost model learned that a shard plan is a
    correctness constraint it must not override (#6175)."""
    n = num_shards()
    x_shape, w_shape = _bmm_shapes(4, 16, 64, 128)
    x_cpu = _small_ints(x_shape, seed=9)
    w_cpu = _small_ints(w_shape, seed=10)
    x = _sharded(x_cpu, 0, n)
    w = _sharded(w_cpu, 0, n)

    y = torch.compile(lambda a, b: torch.bmm(a, b), dynamic=False)(x, w)

    assert len(launched) == 1, launched
    assert torch.spyre.is_sharded(y)
    assert torch.equal(y.cpu(), torch.bmm(x_cpu, w_cpu))


@requires_emulation
@pytest.mark.parametrize(
    "expert_per_shard, t, d, out, match",
    [
        # A real limit: a contraction dim below a stick forces a relayout
        # of the operand, which is not chunk-addressable. Since sharded
        # intermediates landed (#6631), this graph keeps its relayout
        # intermediate alive and is rejected by the in-place-writes check
        # before the element-for-element admission is reached -- still
        # fail-closed, at a different gate.
        (4, 64, 32, 128, "in-place writes of sharded data into an unsharded"),
    ],
    ids=["sub_stick_k"],
)
@expects_raise
def test_batch_sharded_bmm_rejects_sub_stick_dims(expert_per_shard, t, d, out, match):
    n = num_shards()
    x_shape, w_shape = _bmm_shapes(expert_per_shard, t, d, out)
    x_cpu = _small_ints(x_shape, seed=9)
    w_cpu = _small_ints(w_shape, seed=10)
    x = _sharded(x_cpu, 0, n)
    w = _sharded(w_cpu, 0, n)

    with pytest.raises(RuntimeError, match=match):
        torch.compile(lambda a, b: torch.bmm(a, b), dynamic=False)(x, w)


@requires_emulation
@expects_raise
def test_mm_with_other_dtype_plain_weight_fails_at_compile():
    """Mixed-dtype mm now passes the sharding dtype gate (#5828): type
    promotion's fp16->fp32 cast of the sharded x is admitted as a lone
    conversion, and its staggered output is shuffled to STANDARD for the
    reduction. The mm then fails closed in the backend, which has no
    ``batchmatmul`` SDSC op for IEEE_FP32 operands. The unsharded-read
    dtype check (#6855) is still not what fires: the promoted weight is
    fp32 by the time the reduction is planned."""
    n = num_shards()
    x = _sharded(_small_ints((64 * n, 64)), 0, n)
    w = _small_ints((64, 64), seed=11).to(torch.float32).to("spyre")

    with pytest.raises(RuntimeError, match="batchmatmul on DataFormats.IEEE_FP32"):
        torch.compile(lambda a, b: torch.mm(a, b), dynamic=False)(x, w)


# ---------------------------------------------------------------------------
# Row-parallel matmul (#6175): both operands sharded on the contraction
# dim. The planner admits the matched contraction pair -- each operand
# sharded on its own K dim, same shard count, equal shard extents -- and
# pins the contraction symbol to num_shards, so core c reads only its own
# slices and the backend sums the partials across cores.
# ---------------------------------------------------------------------------


@requires_emulation
@pytest.mark.parametrize(
    "m, k_per_shard, out",
    [
        (64, 64, 64),  # K per core = one stick
        (32, 128, 64),  # K per core spans two sticks
        (64, 64, 32),  # narrow output
        (16, 64, 128),  # few rows, wide output
    ],
    ids=["one_stick_k", "two_stick_k", "narrow_out", "wide_out"],
)
def test_row_parallel_mm_matches_cpu(launched, m, k_per_shard, out):
    """x [M, K] Shard(1) @ w [K, N] Shard(0): the K dim is x's innermost
    (stick) dim, admitted while the per-core K slice is whole sticks."""
    n = num_shards()
    x_cpu = _small_ints((m, k_per_shard * n))
    w_cpu = _small_ints((k_per_shard * n, out), seed=3)
    x, w = _sharded(x_cpu, 1, n), _sharded(w_cpu, 0, n)

    y = torch.compile(lambda a, b: torch.mm(a, b), dynamic=False)(x, w)

    assert len(launched) == 1, launched
    assert not torch.spyre.is_sharded(y)
    assert tuple(y.shape) == (m, out)
    assert torch.equal(y.cpu(), torch.mm(x_cpu, w_cpu))


@requires_emulation
def test_row_parallel_mm_reads_only_its_own_shards(launched):
    """Shard-read locality, one side at a time: shard c of the operand under
    test holds the distinct constant c+1 and the other operand is all ones,
    so every output is k_per_shard * sum(c+1). This detects the realistic
    wrong-addressing failure modes -- a slice read twice or not at all
    (overlap or gap), which changes the multiset of constants and hence
    the sum. A pure swap of whole slices between cores would leave the sum
    unchanged and is NOT detected by this test; detecting it would need
    per-core output attribution. All values are small integers; they are
    exact on the device's DL16 grid too (one fraction bit fewer than IEEE
    fp16): every product is an integer <= 16, every per-core partial is a
    multiple of 64 <= 1024, and the final sum (64 * 136 = 8704 at 16
    shards) is a multiple of 64, far coarser than the DL16 spacing at
    these magnitudes. Running the pattern once per side covers both
    operands."""
    n = num_shards()
    m = k = out = 64
    ones_x = torch.ones(m, k * n, dtype=torch.float16)
    ones_w = torch.ones(k * n, out, dtype=torch.float16)
    x_vals = (
        torch.stack([torch.full((m, k), c + 1) for c in range(n)], dim=1)
        .reshape(m, k * n)
        .to(torch.float16)
    )
    w_vals = (
        torch.stack([torch.full((k, out), c + 1) for c in range(n)], dim=0)
        .reshape(k * n, out)
        .to(torch.float16)
    )
    expected = torch.full((m, out), k * sum(c + 1 for c in range(n)))

    # Distinct constants in x, ones in w: detects a core reading another
    # core's slice of x.
    y = torch.compile(lambda a, b: torch.mm(a, b), dynamic=False)(
        _sharded(x_vals, 1, n), _sharded(ones_w, 0, n)
    )
    # Ones in x, distinct constants in w: detects a core reading another
    # core's slice of w.
    z = torch.compile(lambda a, b: torch.mm(a, b), dynamic=False)(
        _sharded(ones_x, 1, n), _sharded(w_vals, 0, n)
    )

    assert len(launched) == 2, launched
    assert torch.equal(y.cpu(), expected)
    assert torch.equal(z.cpu(), expected)


@requires_emulation
def test_row_parallel_mm_result_feeds_a_plain_op(launched):
    """The row-parallel result is an ordinary unsharded tensor, a valid
    input to a later compiled call."""
    n = num_shards()
    x_cpu = _small_ints((64, 64 * n))
    w_cpu = _small_ints((64 * n, 64), seed=3)
    b_cpu = _small_ints((64, 64), seed=4)
    x, w = _sharded(x_cpu, 1, n), _sharded(w_cpu, 0, n)
    b = b_cpu.to("spyre")

    y = torch.compile(lambda a, c: torch.mm(a, c), dynamic=False)(x, w)
    z = torch.compile(lambda u, v: u + v, dynamic=False)(y, b)

    assert len(launched) == 2, launched
    assert not torch.spyre.is_sharded(z)
    assert torch.equal(z.cpu(), torch.mm(x_cpu, w_cpu) + b_cpu)


@requires_emulation
def test_row_parallel_bmm_matches_cpu(launched):
    """The matched-contraction admission is not 2-D only: [B, M, K]
    Shard(2) @ [B, K, N] Shard(1) keeps the batch dim and splits K."""
    n = num_shards()
    x_cpu = _small_ints((2, 64, 64 * n))
    w_cpu = _small_ints((2, 64 * n, 64), seed=1)
    x, w = _sharded(x_cpu, 2, n), _sharded(w_cpu, 1, n)

    y = torch.compile(lambda a, b: torch.bmm(a, b), dynamic=False)(x, w)

    assert len(launched) == 1, launched
    assert not torch.spyre.is_sharded(y)
    assert torch.equal(y.cpu(), torch.bmm(x_cpu, w_cpu))


@requires_emulation
def test_row_parallel_mm_with_a_replicated_weight_matches_cpu(launched):
    """The row-parallel shape with the other operand Replicate()d instead
    of sharded on the contraction: mm(x [M, K] Shard(1), W [K, N]
    Replicate()d). Each core multiplies its K slice of x against its K
    slice of the one unified replica copy (a replica has no per-core
    shard boundaries, so slicing it is ordinary unified addressing), the
    ring combines the partials, and the result is ordinary -- the same
    combination as the both-sharded form, with the weight read from one
    copy instead of per-core shards. Bit-exact at 8 and 16 shards."""
    n = num_shards()
    m, k, out = 64, 64 * n, 64
    x_cpu = _small_ints((m, k))
    w_cpu = _small_ints((k, out), seed=1)
    x = _sharded(x_cpu, 1, n)
    w = torch.spyre.to_sharded(w_cpu, Replicate())

    y = torch.compile(lambda a, b: torch.mm(a, b), dynamic=False)(x, w)

    assert len(launched) == 1, launched
    assert not torch.spyre.is_sharded(y)
    assert torch.equal(y.cpu(), torch.mm(x_cpu, w_cpu))


@requires_emulation
def test_row_parallel_bmm_with_a_replicated_operand_matches_cpu(launched):
    """The same row-parallel-with-replica shape in 3-D: bmm(A [B, M, K]
    Replicate()d, y [B, K, N] Shard(1)) -- the contraction dim is sharded
    within each batch, the replicated operand is sliced per core on it,
    the ring combines, and the result is ordinary. Bit-exact at 8 and 16
    shards."""
    n = num_shards()
    b, m, k, out = 4, 64, 64 * n, 64
    a_cpu = _small_ints((b, m, k))
    y_cpu = _small_ints((b, k, out), seed=1)
    a = torch.spyre.to_sharded(a_cpu, Replicate())
    y = _sharded(y_cpu, 1, n)

    r = torch.compile(lambda p, q: torch.bmm(p, q), dynamic=False)(a, y)

    assert len(launched) == 1, launched
    assert not torch.spyre.is_sharded(r)
    assert torch.equal(r.cpu(), torch.bmm(a_cpu, y_cpu))


@requires_emulation
@expects_raise
def test_row_parallel_mm_rejects_sub_stick_k():
    """A per-core K slice that is not whole sticks cannot be chunk-addressed
    (a stick cannot be split between cores), so the layout check fails
    closed. This is the answer to the stick-dim question of #6175: K as
    x's innermost dim is admitted exactly when the shard boundary falls on
    whole sticks."""
    n = num_shards()
    x = _sharded(_small_ints((64, 80 * n)), 1, n)
    w = _sharded(_small_ints((80 * n, 64), seed=3), 0, n)

    with pytest.raises(RuntimeError, match="whole device dims of whole sticks"):
        torch.compile(lambda a, b: torch.mm(a, b), dynamic=False)(x, w)


@requires_emulation
@expects_raise
def test_row_parallel_linear_with_stored_transposed_weight_fails_closed():
    """F.linear(x, w) with w stored [N, K] (nn.Linear's convention) reads
    the weight through its in-graph transpose. The matched-contraction rule
    keys structurally, so the planner admits the pair -- both shard dims
    are the contraction dim and coincide numerically. The transpose
    materializes as a pointwise copy of the sharded weight whose committed
    layout is a byte-equivalent RE-FACTORIZATION of the default, not a
    permutation of it: measured at 8 shards on [64, 512], the copy's
    device dims are [1, 512, 64]@[32768, 1, 512] where the default's are
    [8, 64, 64]@[64, 512, 1] -- the stick-count dim and the 64-wide inner
    dim are merged into one 512-wide stride-1 dim. Same address function,
    same span and footprint, but not the default's dims reordered, so the
    chunk-addressing predicate admits only permutations of the default,
    so it rejects this and the nn.Linear form fails closed at that gate.
    TODO(#7017): either the predicate should admit any layout with the
    default's address function and no larger a span (this copy qualifies:
    it was bit-exact at 8 and 16 shards when the predicate compared
    through the host strides alone), or the copy should be planned as a
    true permutation. Until then, store the weight [K, N] and call
    torch.mm -- transpose it on the host before to_sharded."""
    n = num_shards()
    x = _sharded(_small_ints((64, 64 * n)), 1, n)
    w = _sharded(_small_ints((64, 64 * n), seed=3), 1, n)

    with pytest.raises(RuntimeError, match="same bytes as the default layout"):
        torch.compile(lambda a, b: torch.nn.functional.linear(a, b), dynamic=False)(
            x, w
        )


@requires_emulation
def test_row_parallel_result_consumed_in_the_same_graph(launched):
    """The row-parallel result (ordinary, unsharded) feeds a consumer in the
    SAME compiled graph, not across two compiled calls: the planner admits
    the chain because the output is ordinary, so the consumer-check passes
    it, one kernel follows the combine, and the consumer sees the ordinary
    (unsharded) result."""
    n = num_shards()
    m = k = out = 64
    x_vals = (
        torch.stack([torch.full((m, k), c + 1) for c in range(n)], dim=1)
        .reshape(m, k * n)
        .to(torch.float16)
    )
    w_vals = (
        torch.stack([torch.full((k, out), 1) for _ in range(n)], dim=0)
        .reshape(k * n, out)
        .to(torch.float16)
    )
    x = _sharded(x_vals, 1, n)
    w = _sharded(w_vals, 0, n)
    # The matmul total is 64 * sum(1..n): 2304 at 8 shards, 8704 at 16.
    # The device's DL16 format (one fraction bit fewer than IEEE fp16)
    # keeps only multiples of 4 at 2304's magnitude but only multiples of
    # 16 at 8704's ([8192, 16384) has DL16 spacing 16), so the bias is a
    # multiple of 16 to keep every sum exact at both shard counts.
    bias = (torch.arange(out, dtype=torch.float16) * 16).unsqueeze(0).to("spyre")

    y = torch.compile(lambda a, b, c: (a @ b) + c, dynamic=False)(x, w, bias)

    assert len(launched) == 1, launched
    ref = x_vals @ torch.ones(k * n, out, dtype=torch.float16) + (
        torch.arange(out, dtype=torch.float16) * 16
    ).unsqueeze(0)
    assert torch.equal(y.cpu(), ref)
    assert not torch.spyre.is_sharded(y)


# ---------------------------------------------------------------------------
# Unit tests for the planner's reduction contracts (no device needed).
#
# _reduced_input_dims must keep its strict one-symbol-per-dim form for a
# single-read reduction: a loop symbol the read never walks (a reduced
# broadcast/expand dim) would never land in ``reduced``, so a cross-shard
# plan could send a multi-dim reduction to the ring. The relaxed form is
# only for multi-read reductions, whose ranges carry the other reads'
# symbols.
# ---------------------------------------------------------------------------


def _dep(name, index, var_names, sizes):
    from torch._inductor.dependencies import MemoryDep

    return MemoryDep(name, index, var_names, sizes)


def test_reduced_input_dims_rejects_an_unwalked_loop_symbol_single_read():
    import sympy

    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.sharded_hbm import _reduced_input_dims

    d0, d1, d2 = sympy.symbols("d0 d1 d2")
    # A read of [8, 64] inside an iteration space that also has a d2 loop
    # (a broadcast/expand dim) the read never walks.
    read = _dep("x", 64 * d0 + d1, (d0, d1, d2), (8, 64, 7))
    write = _dep("y", d1, (d1,), (64,))
    with pytest.raises(Unsupported, match="one iteration symbol per input dim"):
        _reduced_input_dims("buf0", read, write, [8, 64], False)


@requires_emulation
@expects_raise
def test_broadcast_expand_reduction_fails_closed_e2e():
    """E2E pin for the single-read strictness: a reduction whose read never
    walks a reduced dim (unsqueeze+expand inside the compiled graph) must be
    rejected, not sent to the ring. On the pre-fix code this compiled and
    produced wrong values (verified on 1070220b: equal=False) -- the expand
    is created inside the graph, so the eager sharded-view restriction does
    not apply."""
    n = num_shards()
    src = _small_ints((n * 4, 64))
    b = _sharded(src, 0, n)

    with pytest.raises(RuntimeError, match="one iteration symbol per input dim"):
        torch.compile(
            lambda t: t.unsqueeze(0).expand(3, -1, -1).sum(dim=(0, 1)),
            dynamic=False,
        )(b)


def test_reduced_input_dims_admits_other_reads_symbols_multi_read():
    import sympy

    from torch_spyre._inductor.sharded_hbm import _reduced_input_dims

    d0, d1, d2 = sympy.symbols("d0 d1 d2")
    # The same read, but d2 belongs to the other operand (mm's output
    # column): the shared-space form must admit it. The write keeps the row
    # symbol d0 and the column d2, and reduces the read's d1.
    read = _dep("x", 64 * d0 + d1, (d0, d1, d2), (8, 64, 7))
    write = _dep("y", 7 * d0 + d2, (d0, d2), (8, 7))
    reduced, kept, _ = _reduced_input_dims("buf0", read, write, [8, 64], True)
    assert reduced == [1] and kept == {0: d0}


@pytest.mark.parametrize(
    "index,var_sizes",
    [
        # x[:, 16:48] of an [8, 64] input: dim 1 walks 32 of its 64.
        ("64*d0 + d1 + 16", (8, 32)),
        # x[2:6]: dim 0 walks 4 of its 8.
        ("64*d0 + d1 + 128", (4, 64)),
    ],
    ids=["column_box", "row_box"],
)
def test_reduced_input_dims_rejects_a_box_read(index, var_sizes):
    """A box of a sharded input is admitted for pointwise reads only
    (_box_pointwise_index). The reduction and matmul planners need every
    input dim walked over its full extent, so a box read, which walks part
    of a dim, fails here. (The constant itself is not checked: with full
    extents, a non-zero one would read past the end of the input.)"""
    import sympy

    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.sharded_hbm import _reduced_input_dims

    d0, d1 = sympy.symbols("d0 d1")
    read = _dep("x", sympy.sympify(index), (d0, d1), var_sizes)
    write = _dep("y", d0, (d0,), (var_sizes[0],))
    with pytest.raises(Unsupported, match="plain read of a contiguous sharded"):
        _reduced_input_dims("buf0", read, write, [8, 64], False)


def test_reduction_family_gate_messages():
    from types import SimpleNamespace

    from torch_spyre._inductor.constants import BATCH_MATMUL_OP
    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.sharded_hbm import _check_reduction_family

    sum_op = SimpleNamespace(reduction_type="sum")
    mm_op = SimpleNamespace(reduction_type=BATCH_MATMUL_OP)
    # Phase-2 single-read reductions.
    _check_reduction_family("buf0", sum_op, 1, [])
    # Matmul family: a second sharded read, or an unsharded weight.
    _check_reduction_family("buf0", mm_op, 2, [])
    _check_reduction_family("buf0", mm_op, 1, ["arg1"])
    # A single-operand reduction with an unsharded read gets its own
    # message naming the operand, not the generic family one.
    with pytest.raises(Unsupported, match="matmul reductions only.*bias"):
        _check_reduction_family("buf0", sum_op, 1, [_dep("bias", 0, (), ())])
    # Two sharded reads of a non-matmul reduction.
    with pytest.raises(Unsupported, match="over 2 sharded operand"):
        _check_reduction_family("buf0", sum_op, 2, [])


def test_mixed_matmul_output_dim_gate_messages():
    """The mixed-matmul gate admits the output's first and last dim only,
    and its message names the admitted dims and the offending one
    (host-side, no device: the same shape as
    test_reduction_family_gate_messages above)."""
    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.sharded_hbm import _check_mixed_matmul_output_dim

    # Row-sharded (dim 0) and column-parallel (last dim), 2-D and 3-D.
    _check_mixed_matmul_output_dim("buf0", 0, 2)
    _check_mixed_matmul_output_dim("buf0", 1, 2)
    _check_mixed_matmul_output_dim("buf0", 0, 3)
    _check_mixed_matmul_output_dim("buf0", 2, 3)
    # A middle output dim of a 3-D output is the one shape that passes the
    # read-whole check yet is rejected.
    with pytest.raises(
        Unsupported, match="first dim.*last dim.*only.*shards output dim 1"
    ):
        _check_mixed_matmul_output_dim("buf0", 1, 3)
    # Ranks outside 2 through 4 fail closed at the rank gate (for (0, 5)
    # and (0, 1) the position check alone would pass: 0 is a valid
    # first/last dim). The rank-1 case is 2-D @ 1-D (W @ v), not 1-D @
    # 2-D — and it is already rejected earlier, with "non-unified
    # reductions over the stick dim": a rank-1 output would shard its
    # only dim, which is the stick dim. The gate still enforces the
    # documented 2-D-through-4-D bound on both sides.
    with pytest.raises(Unsupported, match="2-D through 4-D outputs only.*got rank 5"):
        _check_mixed_matmul_output_dim("buf0", 0, 5)
    with pytest.raises(Unsupported, match="2-D through 4-D outputs only.*got rank 1"):
        _check_mixed_matmul_output_dim("buf0", 0, 1)


@requires_emulation
@expects_raise
def test_column_sharded_matmul_with_3d_input_fails_at_the_shard_dim_remap():
    """A 3-D input times a 2-D column-sharded weight (the [B, T, d] QKV
    activation shape) is rejected by the shard-dim remap check: the output
    gains a batch dim the sharded weight does not have, so its shard dim
    lands at a different output position than the remap expects.

    TODO(#6998; 3-D inputs and transposed weights): positive once the
    remap tracks a read through a leading
    batch dim. Distinguish the 3-D bmm variants: both operands 3-D with
    the weight Shard(2) (its last dim, column-parallel) is admitted,
    bit-exact (the positive test above); both operands 3-D with the
    weight Shard(1) (its contraction dim) is the row-parallel shape when
    the activation is sharded on its contraction dim too, and is
    rejected with the contraction-dim message when the activation is
    plain. What this test pins is the third shape: a 3-D activation
    against a 2-D column-sharded weight, which reaches the remap check
    and fails there."""
    n = num_shards()
    x_cpu = _small_ints((3, 4 * n, 64))
    # 64 columns per core: whole sticks, so the weight passes the shard
    # layout check and the failure is pinned to the remap check itself.
    w_cpu = _small_ints((64, 64 * n), seed=9)
    x = x_cpu.to("spyre")
    w = _sharded(w_cpu, 1, n)

    with pytest.raises(RuntimeError, match="puts shard dim 1 at 2, expected 0"):
        torch.compile(lambda a, b: torch.matmul(a, b), dynamic=False)(x, w)


@requires_emulation
@expects_raise
def test_column_sharded_linear_weight_fails_at_the_shard_dim_remap():
    """F.linear with the nn.Linear weight layout -- w [out, in] sharded on
    its output features (dim 0), read through w.t() -- is the column-
    parallel pattern, but the transpose makes the shard dim land on the
    output's last dim while the storage's dim 0 maps elsewhere, so the
    shard-dim remap check rejects it.

    TODO(#6998; 3-D inputs and transposed weights): positive once the
    remap tracks a read through a transpose;
    until then a column-parallel weight must be passed pre-transposed, as
    [in, out] Shard(1) (test_column_sharded_mm_with_plain_input_matches_cpu).
    """
    n = num_shards()
    x_cpu = _small_ints((64, 64))
    w_cpu = _small_ints((64 * n, 64), seed=11)  # nn.Linear layout [out, in]
    x = x_cpu.to("spyre")
    w = _sharded(w_cpu, 0, n)

    with pytest.raises(RuntimeError, match="puts shard dim 0 at 1, expected 0"):
        torch.compile(lambda a, b: F.linear(a, b), dynamic=False)(x, w)


@requires_emulation
@expects_raise
def test_mixed_bmm_middle_output_dim_fails():
    """A 3-D output whose MIDDLE dim is the shard dim is rejected by the
    mixed-matmul gate itself: the gate admits an unsharded matmul operand
    only opposite a shard on the output's first or last dim (this shape
    shards x on its M dim next to a plain w, a row-sharded input whose
    output dim is neither)."""
    n = num_shards()
    # A 3-D bmm whose output shard dim is the MIDDLE dim: x sharded on its
    # M dim (dim 1) with a plain w, so the output [B, M, N] would be
    # sharded on dim 1 — neither first nor last. The plain-w mixed
    # admission passes (w's index never walks the M symbol); the gate
    # itself is what rejects.
    x_cpu = _small_ints((2, 8 * n, 64))
    w_cpu = _small_ints((2, 64, 32), seed=10)
    x = _sharded(x_cpu, 1, n)
    w = w_cpu.to("spyre")

    with pytest.raises(RuntimeError, match="shards output dim 1"):
        torch.compile(lambda a, b: torch.bmm(a, b), dynamic=False)(x, w)


# ---------------------------------------------------------------------------
# Unit tests for the row-parallel planner's matched-contraction rule (no
# device needed). The rule is structural -- every sharded read's shard dim
# is its own contraction dim, walking one shared symbol -- so the shard
# dims may differ numerically (the mm form) or coincide (the nn.Linear
# form, whose e2e transpose copy is a byte-equivalent re-factorization,
# not a permutation, of the default layout and so fails closed at the
# layout gate; see
# test_row_parallel_linear_with_stored_transposed_weight_fails_closed).
# ---------------------------------------------------------------------------


def _fake_buf(size, dtype=torch.float16):
    from types import SimpleNamespace

    return SimpleNamespace(get_dtype=lambda: dtype, get_size=lambda: list(size))


def _mm_deps():
    """The mm form's deps: x [64, 512] read (i, k), w [512, 64] read
    (k, j), output [64, 64] written (i, j), over the shared iteration
    space (i, j, k)."""
    import sympy

    i, j, k = sympy.symbols("i j k")
    x = _dep("x", 512 * i + k, (i, j, k), (64, 64, 512))
    w = _dep("w", 64 * k + j, (i, j, k), (64, 64, 512))
    write = _dep("buf0", 64 * i + j, (i, j), (64, 64))
    return x, w, write


def test_row_parallel_planner_admits_the_matched_pair():
    import sympy
    from types import SimpleNamespace

    from torch_spyre._inductor.sharded_hbm import (
        ShardedPlacement,
        _plan_row_parallel_matmul,
    )

    x, w, write = _mm_deps()
    graph = SimpleNamespace(
        get_buffer=lambda name: {"x": _fake_buf([64, 512]), "w": _fake_buf([512, 64])}[
            name
        ]
    )
    op = SimpleNamespace(get_dtype=lambda: torch.float16)
    n = 8
    assert _plan_row_parallel_matmul(
        graph,
        op,
        "buf0",
        [x, w],
        [ShardedPlacement(1, n, 0), ShardedPlacement(0, n, 0)],
        write,
    )
    k = sympy.Symbol("k")
    assert op.shard_pinned_splits == {k: n}


def test_row_parallel_planner_admits_the_linear_form_structurally():
    """x [M, K] Shard(1) and the weight stored [N, K] Shard(1), read
    through its transpose (index j * K + k): both shard dims are the
    contraction dim and coincide numerically."""
    import sympy
    from types import SimpleNamespace

    from torch_spyre._inductor.sharded_hbm import (
        ShardedPlacement,
        _plan_row_parallel_matmul,
    )

    x, _, write = _mm_deps()
    i, j, k = sympy.symbols("i j k")
    w = _dep("w", 512 * j + k, (i, j, k), (64, 64, 512))
    graph = SimpleNamespace(
        get_buffer=lambda name: {"x": _fake_buf([64, 512]), "w": _fake_buf([64, 512])}[
            name
        ]
    )
    op = SimpleNamespace(get_dtype=lambda: torch.float16)
    assert _plan_row_parallel_matmul(
        graph,
        op,
        "buf0",
        [x, w],
        [ShardedPlacement(1, 8, 0), ShardedPlacement(1, 8, 0)],
        write,
    )


def test_row_parallel_planner_rejects_a_batch_sharded_pair():
    """Batch-sharded bmm (both operands Shard(0), the batch kept, K
    reduced) is not a matched contraction pair: the shard dim is not the
    reduced dim."""
    import sympy
    from types import SimpleNamespace

    from torch_spyre._inductor.sharded_hbm import (
        ShardedPlacement,
        _plan_row_parallel_matmul,
    )

    b, m, j, k = sympy.symbols("b m j k")
    x = _dep("x", 4096 * b + 64 * m + k, (b, m, j, k), (16, 64, 64, 64))
    w = _dep("w", 4096 * b + 64 * k + j, (b, m, j, k), (16, 64, 64, 64))
    write = _dep("buf0", 4096 * b + 64 * m + j, (b, m, j), (16, 64, 64))
    graph = SimpleNamespace(
        get_buffer=lambda name: {
            "x": _fake_buf([16, 64, 64]),
            "w": _fake_buf([16, 64, 64]),
        }[name]
    )
    op = SimpleNamespace(get_dtype=lambda: torch.float16)
    assert not _plan_row_parallel_matmul(
        graph,
        op,
        "buf0",
        [x, w],
        [ShardedPlacement(0, 8, 0), ShardedPlacement(0, 8, 0)],
        write,
    )


def test_row_parallel_planner_rejects_unequal_contraction_extents():
    import sympy
    from types import SimpleNamespace

    from torch_spyre._inductor.sharded_hbm import (
        ShardedPlacement,
        _plan_row_parallel_matmul,
    )

    i, j, k, k2 = sympy.symbols("i j k k2")
    x = _dep("x", 512 * i + k, (i, j, k), (64, 64, 512))
    w = _dep("w", 64 * k2 + j, (i, j, k2), (64, 64, 256))
    write = _dep("buf0", 64 * i + j, (i, j), (64, 64))
    graph = SimpleNamespace(
        get_buffer=lambda name: {"x": _fake_buf([64, 512]), "w": _fake_buf([256, 64])}[
            name
        ]
    )
    op = SimpleNamespace(get_dtype=lambda: torch.float16)
    assert not _plan_row_parallel_matmul(
        graph,
        op,
        "buf0",
        [x, w],
        [ShardedPlacement(1, 8, 0), ShardedPlacement(0, 8, 0)],
        write,
    )


def test_k_sharded_mm_with_unsharded_weight_fails_at_the_planner():
    """The mixed shape's own message, at the planner level: an operand
    sharded on its contraction dim needs the other sharded on the
    contraction dim too."""
    from types import SimpleNamespace

    from torch_spyre._inductor.constants import BATCH_MATMUL_OP
    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.sharded_hbm import (
        ShardedPlacement,
        _plan_shard_local_reduction,
    )

    x, w, write = _mm_deps()
    graph = SimpleNamespace(
        get_buffer=lambda name: {"x": _fake_buf([64, 512]), "w": _fake_buf([512, 64])}[
            name
        ]
    )
    op = SimpleNamespace(
        data=SimpleNamespace(reduction_type=BATCH_MATMUL_OP),
        get_dtype=lambda: torch.float16,
        get_name=lambda: "buf0",
        get_size=lambda: [64, 64],
    )
    with pytest.raises(
        Unsupported,
        match="needs the other operand sharded on the contraction dim too",
    ):
        _plan_shard_local_reduction(
            graph, op, [x], [w], write, ShardedPlacement(1, 8, 0)
        )
