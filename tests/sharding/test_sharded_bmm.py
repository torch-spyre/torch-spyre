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

Two shapes, one kernel class:

- batch-sharded bmm (the expert-parallel shape, #6174): both operands
  sharded on the batch dim, so core c multiplies input shard c of both
  operands and writes output shard c;
- row-sharded mm with a plain weight (#6177): x [T, d] Shard(0), the
  weight an unsharded graph input read whole by every core through
  ordinary unified addressing, output [T, out] sharded on the row dim;
- row-parallel mm/bmm (#6175): both operands sharded on the contraction
  dim K -- x [M, K] Shard(1), w [K, N] Shard(0) -- so the shard dims
  differ numerically but are the two sides of the same contraction, split
  the same way. Core c multiplies its K slices into a partial [M, N] and
  the backend combines the partials across cores (the split-K combine);
  the result is an ordinary unsharded tensor, like a cross-shard
  reduction result.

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
from device_env import num_shards
from device_suite import make_device_suite_test, requires_emulation
from torch.distributed.tensor import Shard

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
        # row-parallel shape); a plain weight opposite it has no admission.
        (
            lambda a, b: torch.mm(a, b),
            "k_sharded",
            "needs the other operand sharded on the contraction dim too",
        ),
        # TODO(#6176): positive once the work division honors a column pin
        # for matmuls (it re-divides today, and the codegen guard catches
        # the result), so column-parallel mm can run.
        (
            lambda a, b: torch.mm(a, b),
            "w_col_sharded",
            "input sharded on its leading dim",
        ),
    ],
    ids=["contraction_dim", "column_sharded_weight"],
)
@expects_raise
def test_mm_rejects_other_shardings(fn, setup, match):
    n = num_shards()
    if setup == "k_sharded":
        x = _sharded(_small_ints((64, 64 * n)), 1, n)
        w = _small_ints((64 * n, 64), seed=3).to("spyre")
    else:
        x = _small_ints((64, 64)).to("spyre")
        w = _sharded(_small_ints((64, 64 * n), seed=3), 1, n)

    with pytest.raises(RuntimeError, match=match):
        torch.compile(fn, dynamic=False)(x, w)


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
    """Mixed-dtype mm is rejected by the pointwise cast, not the
    reduction's unsharded-read check (#6855).

    With fp16 x and fp32 w, type promotion inserts a pointwise fp16->fp32
    cast of the sharded x, and the pointwise path's dtype check rejects
    that cast first -- the mm reduction is never planned, so the
    unsharded-read dtype check is not reached (it is effectively
    unreachable today; see the review response on #6702). This test pins
    the rejection that actually fires, matching the pointwise check's
    list-form message so it cannot pass for the wrong reason."""
    n = num_shards()
    x = _sharded(_small_ints((64 * n, 64)), 0, n)
    w = _small_ints((64, 64), seed=11).to(torch.float32).to("spyre")

    with pytest.raises(
        RuntimeError,
        match=r"one dtype; got \['torch.float16'\] -> torch.float32",
    ):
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
    per-core output attribution. All values are small integers, exact in
    fp16, per the
    convention of this file; the max is 64 * 136 = 8704 at 16 shards, an
    exact fp16 integer. Running the pattern once per side covers both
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
def test_row_parallel_mm_rejects_mismatched_shard_counts():
    """A different shard count cannot reach the compiler: to_sharded pins
    one core per shard, so both operands must carry the process's shard
    count. (combine_placements' differing-placement rejection remains as
    defense in depth.)"""
    n = num_shards()
    other = 16 if n == 8 else 8

    with pytest.raises(ValueError, match="active cores"):
        torch.spyre.to_sharded(_small_ints((64, 64 * n)), Shard(1), num_shards=other)


# ---------------------------------------------------------------------------
# Unit tests for the planner's reduction contracts (no device needed).
#
# _reduced_input_dims must keep its strict one-symbol-per-dim form for a
# single-read reduction: a loop symbol the read never walks (a reduced
# broadcast/expand dim) would never land in ``reduced``, so a cross-shard
# plan could send a multi-dim reduction to the ring. The relaxed form is
# only for multi-read reductions, whose ranges carry the other reads'
# symbols (PR #6702 review).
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


def test_reduction_family_gate_messages():
    from types import SimpleNamespace

    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.sharded_hbm import _check_reduction_family

    sum_op = SimpleNamespace(reduction_type="sum")
    mm_op = SimpleNamespace(reduction_type="batchmatmul")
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


@requires_emulation
def test_row_parallel_result_consumed_in_the_same_graph(launched):
    """The row-parallel result (ordinary, unsharded) feeds a consumer in the
    SAME compiled graph, not across two compiled calls: the planner admits
    the chain because the output is ordinary, so the consumer-check passes
    it and one kernel follows the combine (adversarial-review gap on
    #6979)."""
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
    # The matmul total is 64 * sum(1..8) = 2304, and the device's DL16
    # format keeps only multiples of 4 there (one fraction bit fewer than
    # IEEE fp16), so the bias is a multiple of 4 to keep every sum exact.
    bias = (torch.arange(out, dtype=torch.float16) * 4).unsqueeze(0).to("spyre")

    y = torch.compile(lambda a, b, c: (a @ b) + c, dynamic=False)(x, w, bias)

    ref = x_vals @ torch.ones(k * n, out, dtype=torch.float16) + (
        torch.arange(out, dtype=torch.float16) * 4
    ).unsqueeze(0)
    assert torch.equal(y.cpu(), ref)
    assert not torch.spyre.is_sharded(y)
