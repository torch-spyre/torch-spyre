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

"""Compiled reductions on sharded tensors (non-unified kernels).

A reduction over dims that do not include the shard dim (shard-local) runs on
every shard independently: core c reads input shard c and writes output shard
c, and the result stays sharded along the remapped shard dim.

A reduction over the shard dim (cross-shard) runs as one program: core c reads
input shard c, DeepTools' cross-core reduction combines the per-core partials,
and the result is an ordinary (unsharded) tensor.

The device tests need ``SENCORES`` in (8, 16) and ``FLEX_DEVICE=EMUL1p5`` at
process start. ``test_device_suite_in_emulation_shape`` runs this file in a
subprocess for each shape, so a plain ``pytest`` run (and CI) covers them; the
per-shape tests skip in a process without that environment.

Results are compared with the reduction run on the CPU, so the reference does
not depend on an unsharded device kernel being correct. Inputs are small
integers, so ``sum``, ``amax`` and ``amin`` are exact in fp16 and those
comparisons are ``torch.equal``; ``mean`` is compared against an fp32 CPU
reference within fp16 rounding (exactly, where the input makes the mean
representable) and, additionally, with the same reduction compiled on the
unsharded device tensor — exact for shard-local ``mean`` (identical per-core
arithmetic), within rounding order for cross-shard ``mean`` (the ring sums
partials in a different order than one kernel; fp16 addition is not
associative).
"""

from __future__ import annotations

import glob
import json
import os

import pytest
import torch
from device_env import num_shards
from device_suite import make_device_suite_test, requires_emulation
from torch.distributed.tensor import Shard

from torch_spyre._inductor import config as spyre_config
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


def _small_ints(shape, dtype=torch.float16, seed=0) -> torch.Tensor:
    # Integers in [-8, 8): sums over a few elements stay exact in fp16.
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-8, 8, shape, generator=generator).to(dtype)


@requires_emulation
@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x.sum(0),
        lambda x: x.amax(0),
        lambda x: x.amin(0),
        lambda x: x.sum(0, keepdim=True),
        lambda x: x.amax(0, keepdim=True),
        lambda x: x.amin(0, keepdim=True),
    ],
    ids=["sum", "amax", "amin", "sum_keepdim", "amax_keepdim", "amin_keepdim"],
)
def test_shard_local_reduction_matches_cpu(launched, fn):
    """Reducing a dim before the shard dim keeps the result sharded.

    Input [3, 4n, 64] is Shard(1); reducing dim 0 leaves [4n, 64] sharded on
    dim 0 (the shard dim moves down by one), one shard per core. With
    keepdim=True the result is [1, 4n, 64], still sharded on dim 1 (the shard
    dim keeps its position): the size-1 reduced dim stays in the output, and
    the layout chosen for it places that size-1 device dim elsewhere than the
    default layout does -- same bytes, so sharded storage admits it (#6170).
    """
    n = num_shards()
    src = _small_ints((3, 4 * n, 64))
    x = _sharded(src, 1, n)

    y = torch.compile(fn, dynamic=False)(x)

    assert len(launched) == 1, launched
    assert torch.spyre.is_sharded(y)
    info = torch.spyre.sharding_info(y)
    keepdim = fn(src).dim() == 3
    expected_dim = 1 if keepdim else 0
    expected_shape = (1, 4 * n, 64) if keepdim else (4 * n, 64)
    assert info.placement == Shard(expected_dim) and info.num_shards == n
    assert tuple(y.shape) == expected_shape
    assert torch.equal(y.cpu(), fn(src))


@requires_emulation
def test_shard_local_reduction_of_rank2_tensor(launched):
    """[4, 64n] Shard(1).sum(0) -> [64n] Shard(0): each core sums its columns."""
    n = num_shards()
    src = _small_ints((4, 64 * n), seed=1)
    x = _sharded(src, 1, n)

    y = torch.compile(lambda t: t.sum(0), dynamic=False)(x)

    assert len(launched) == 1, launched
    info = torch.spyre.sharding_info(y)
    assert info.placement == Shard(0) and info.num_shards == n
    assert torch.equal(y.cpu(), src.sum(0))


@requires_emulation
def test_shard_local_reduction_after_the_shard_dim(launched):
    """Reducing a dim after the shard dim keeps the shard dim in place.

    Input [3, 4n, 5, 64] is Shard(1); reducing dim 2 leaves [3, 4n, 64]
    sharded on dim 1 (the shard dim keeps its position — the
    ``expected = s`` branch of the output-placement check).
    """
    n = num_shards()
    src = _small_ints((3, 4 * n, 5, 64), seed=6)
    x = _sharded(src, 1, n)

    y = torch.compile(lambda t: t.sum(2), dynamic=False)(x)

    assert len(launched) == 1, launched
    assert torch.spyre.is_sharded(y)
    info = torch.spyre.sharding_info(y)
    assert info.placement == Shard(1) and info.num_shards == n
    assert tuple(y.shape) == (3, 4 * n, 64)
    assert torch.equal(y.cpu(), src.sum(2))


@requires_emulation
def test_shard_local_reduction_of_multiple_dims(launched):
    """Reducing several dims at once, none of them the shard dim.

    Input [3, 4n, 5, 64] is Shard(1); reducing dims 0 and 2 leaves
    [4n, 64] sharded on dim 0 (the shard dim moves down past one reduced
    dim — the ``s - sum(r < s)`` branch), and exercises pinning more than
    one reduction var to split 1.
    """
    n = num_shards()
    src = _small_ints((3, 4 * n, 5, 64), seed=7)
    x = _sharded(src, 1, n)

    y = torch.compile(lambda t: t.sum((0, 2)), dynamic=False)(x)

    assert len(launched) == 1, launched
    assert torch.spyre.is_sharded(y)
    info = torch.spyre.sharding_info(y)
    assert info.placement == Shard(0) and info.num_shards == n
    assert tuple(y.shape) == (4 * n, 64)
    assert torch.equal(y.cpu(), src.sum((0, 2)))


@requires_emulation
def test_each_core_reduces_only_its_own_shard():
    """Every input shard gets a distinct value, so a core reading another
    core's shard (or writing another core's output shard) shows up."""
    n = num_shards()
    rows, cols = 3, 4 * n
    shard_of_col = torch.arange(cols) // 4
    src = shard_of_col.view(1, cols, 1) * 4 + torch.arange(rows).view(rows, 1, 1)
    src = src.expand(rows, cols, 64).to(torch.float16).contiguous()
    x = _sharded(src, 1, n)

    y = torch.compile(lambda t: t.sum(0), dynamic=False)(x)

    assert torch.equal(y.cpu(), src.sum(0))


@requires_emulation
@pytest.mark.parametrize("keepdim", [False, True], ids=["plain", "keepdim"])
def test_shard_local_mean_close_to_cpu(keepdim):
    """mean is shard-local too: every core divides by the same reduced count.

    Two references, each covering the other's blind spot:

    - The fp32 CPU mean, within tolerances. The device's division for mean is
      measurably inexact (~1% relative, ~0.01 absolute on these inputs; it
      does not match a single fp16 rounding), so exactness is not available
      here. A wrong division (by a local extent, by the shard count) is off
      by a factor, far outside these tolerances.
    - The same reduction compiled on the unsharded tensor, exactly. Both
      paths run the same device arithmetic, so any difference — a core
      reading another shard, a different divisor on the sharded path — fails
      this equality while fitting inside the CPU tolerance above. It cannot
      catch an error the unsharded kernel shares, which is what the CPU
      reference is for.

    keepdim=True keeps the size-1 reduced dim in the output, so the result
    stays sharded on the input's shard dim (#6170).
    """
    n = num_shards()
    src = _small_ints((3, 4 * n, 64), seed=2)
    x = _sharded(src, 1, n)

    def fn(t):
        return t.mean(0, keepdim=keepdim)

    y = torch.compile(fn, dynamic=False)(x)

    info = torch.spyre.sharding_info(y)
    assert info.placement == Shard(1 if keepdim else 0)
    assert torch.allclose(
        y.cpu().float(), src.float().mean(0, keepdim=keepdim), rtol=2e-2, atol=2e-2
    )
    device_ref = torch.compile(fn, dynamic=False)(src.to("spyre"))
    assert torch.equal(y.cpu(), device_ref.cpu())


@requires_emulation
def test_reduction_feeds_a_sharded_pointwise_op(launched):
    """The sharded reduction result is a valid input to a later compile."""
    n = num_shards()
    src = _small_ints((3, 4 * n, 64), seed=3)
    other = _small_ints((4 * n, 64), seed=4)
    x = _sharded(src, 1, n)
    b = _sharded(other, 0, n)

    y = torch.compile(lambda t: t.sum(0), dynamic=False)(x)
    z = torch.compile(lambda u, v: u + v, dynamic=False)(y, b)

    assert len(launched) == 2, launched
    assert torch.equal(z.cpu(), src.sum(0) + other)


@requires_emulation
@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x.sum(1),
        lambda x: x.amax(1),
        lambda x: x.amin(1),
        lambda x: x.sum(1, keepdim=True),
    ],
    ids=["sum", "amax", "amin", "sum_keepdim"],
)
def test_cross_shard_reduction_matches_cpu(launched, fn):
    """Reducing the shard dim combines the N partials in one kernel.

    Input [3, 4n, 64] is Shard(1); reducing dim 1 needs every shard. The
    result is an ordinary tensor and, for small integers, exact.
    """
    n = num_shards()
    src = _small_ints((3, 4 * n, 64))
    x = _sharded(src, 1, n)

    y = torch.compile(fn, dynamic=False)(x)

    assert len(launched) == 1, launched
    assert not torch.spyre.is_sharded(y)
    assert torch.equal(y.cpu(), fn(src))


@requires_emulation
@pytest.mark.parametrize(
    "dtype, width",
    # One and two sticks per row: a two-stick row (fp16 or fp32) has
    # shard-local strides different from the global ones — admitted since
    # issue #5827 was lifted.
    [
        (torch.float16, 64),
        (torch.float16, 128),
        (torch.float32, 32),
        (torch.float32, 64),
    ],
    ids=["fp16_1stick", "fp16_2stick", "fp32_1stick", "fp32_2stick"],
)
def test_cross_shard_sum_of_rank2_tensor(launched, dtype, width):
    """[4n, w] Shard(0).sum(0) -> [w]: a column sum across all shards."""
    n = num_shards()
    src = _small_ints((4 * n, width), dtype=dtype, seed=5)
    x = _sharded(src, 0, n)

    y = torch.compile(lambda t: t.sum(0), dynamic=False)(x)

    assert len(launched) == 1, launched
    assert torch.equal(y.cpu(), src.sum(0))


@requires_emulation
def test_cross_shard_sum_combines_every_shard():
    """Each shard holds a distinct value, so the sum is wrong if any shard's
    partial is missing, counted twice, or read from another shard."""
    n = num_shards()
    cols = 4 * n
    shard_of_col = (torch.arange(cols) // 4).view(1, cols, 1)
    src = shard_of_col.expand(3, cols, 64).to(torch.float16).contiguous()
    x = _sharded(src, 1, n)

    y = torch.compile(lambda t: t.sum(1), dynamic=False)(x)

    # Every output element is 4 * (0 + 1 + ... + n-1).
    assert torch.equal(y.cpu(), src.sum(1))
    assert y.cpu()[0, 0].item() == 4 * n * (n - 1) // 2


@requires_emulation
def test_cross_shard_mean_close_to_cpu():
    """mean divides once by the global count (sum first, then divide).

    Not exact in fp16; the tolerance is 0.5% relative, and the unsharded
    device mean is measured at 0.4% on the same inputs.

    The sharded result is also compared with the same reduction compiled on
    the unsharded device tensor. That one cannot be exact: the cross-shard
    path sums per-core partials in ring order and the unsharded kernel
    reduces in its own order, and fp16 addition is not associative (measured
    at just under 0.5% on these inputs). The 1% tolerance still catches a
    sharded path that combines or divides differently by more than rounding
    order; the division count itself is pinned exactly by
    ``test_cross_shard_mean_divides_by_the_global_extent``.
    """
    n = num_shards()
    generator = torch.Generator().manual_seed(7)
    src = (torch.rand((3, 4 * n, 64), generator=generator) * 4 + 1).to(torch.float16)
    x = _sharded(src, 1, n)

    y = torch.compile(lambda t: t.mean(1), dynamic=False)(x)

    expected = src.float().mean(1)
    assert torch.allclose(y.cpu().float(), expected, rtol=5e-3, atol=0)
    device_ref = torch.compile(lambda t: t.mean(1), dynamic=False)(src.to("spyre"))
    assert torch.allclose(y.cpu().float(), device_ref.cpu().float(), rtol=1e-2, atol=0)


@requires_emulation
def test_cross_shard_mean_divides_by_the_global_extent():
    """Pins how the backend divides for mean: once, by the global extent.

    Every element of a reduced column is the same constant c, so the true
    mean is c exactly and the comparison is ``torch.equal``. A backend that
    divided by a core's local extent and let the ring sum the per-core means
    would return c * num_shards instead; one that divided by the shard count
    only would return c * (shard extent / num_shards).
    """
    n = num_shards()
    c = 3
    src = torch.full((3, 4 * n, 64), float(c), dtype=torch.float16)
    x = _sharded(src, 1, n)

    y = torch.compile(lambda t: t.mean(1), dynamic=False)(x)

    assert torch.equal(y.cpu(), torch.full((3, 64), float(c), dtype=torch.float16))


@requires_emulation
def test_cross_shard_result_feeds_an_unsharded_op():
    """The cross-shard result is an ordinary tensor: later ops treat it so."""
    n = num_shards()
    src = _small_ints((3, 4 * n, 64), seed=6)
    other = _small_ints((3, 64), seed=8)
    x = _sharded(src, 1, n)

    y = torch.compile(lambda t: t.sum(1), dynamic=False)(x)
    z = torch.compile(lambda u, v: u + v, dynamic=False)(y, other.to("spyre"))

    assert torch.equal(z.cpu(), src.sum(1) + other)


def _uses_lx(code_dir: str) -> bool:
    """Whether any SDSC of a launched bundle places a tensor in LX."""
    for path in glob.glob(os.path.join(code_dir, "sdsc_*.json")):
        with open(path) as f:
            sdsc = json.load(f)
        op = sdsc[next(iter(sdsc))]
        dsc = op["dscs_"][0][next(iter(op["dscs_"][0]))]
        if any(
            t["nodeType_"] == "allocate" and t["name_"].endswith("_lx")
            for t in dsc["scheduleTree_"]
        ):
            return True
    return False


@requires_emulation
@pytest.mark.parametrize("lx_planning", [False, True], ids=["hbm_pool", "lx"])
@pytest.mark.parametrize(
    "fn, lx_takes_it",
    [
        (lambda x: (x + x).sum(0), True),
        # A split reduction's finished value stays in LX (#6958), and the
        # cross-shard ring is one; lx_planning=False still covers the pool.
        (lambda x: x.sum(0) * 2, True),
    ],
    ids=["sharded_intermediate_in", "result_used_in_graph"],
)
def test_cross_shard_reduction_with_an_intermediate_in_one_graph(
    launched, fn, lx_takes_it, lx_planning
):
    """A cross-shard reduction and its neighbours compile as one kernel.

    The intermediate stays in the bundle (HBM pool or LX) as unified storage:
    a sharded input to the ring reduction, or its ordinary result read by the
    next op.
    """
    n = num_shards()
    src = _small_ints((4 * n, 64), seed=10)
    x = _sharded(src, 0, n)

    with spyre_config.patch(lx_planning=lx_planning):
        y = torch.compile(fn, dynamic=False)(x)

    assert len(launched) == 1, launched
    # Pin where the intermediate lives, so an lx case cannot silently test
    # the pool again.
    assert _uses_lx(launched[0]) == (lx_planning and lx_takes_it)
    assert not torch.spyre.is_sharded(y)
    assert torch.equal(y.cpu(), fn(src))


@requires_emulation
def test_cross_shard_result_is_one_ordinary_chunk():
    """The cross-shard result is allocated like any unsharded tensor.

    It has one chunk, placed by the default directive (domain 0), the same as
    a tensor copied from the CPU. If a placement policy for these outputs is
    added later, this test is where that change shows.
    """
    from torch_spyre import _C

    n = num_shards()
    src = _small_ints((3, 4 * n, 64), seed=9)
    x = _sharded(src, 1, n)

    y = torch.compile(lambda t: t.sum(1), dynamic=False)(x)
    plain = torch.zeros(3, 64, dtype=torch.float16).to("spyre")

    assert not torch.spyre.is_sharded(y)
    chunks = _C.get_composite_address(y).chunks()
    assert len(chunks) == 1
    assert chunks[0].domain_id == _C.get_composite_address(plain).chunks()[0].domain_id
    assert chunks[0].domain_id == 0
    assert torch.equal(y.cpu(), src.sum(1))


@requires_emulation
@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x.sum((0, 1)),
        lambda x: x.amax((0, 1)),
        lambda x: x.amin((0, 1)),
    ],
    ids=["sum", "amax", "amin"],
)
def test_cross_shard_reduction_of_multiple_dims_matches_cpu(launched, fn):
    """Reducing the shard dim and other dims: the others reduce locally.

    Input [3, 4n, 64] is Shard(1); reducing dims 0 and 1 needs every shard
    for dim 1, while each core reduces its own rows of dim 0 before the ring
    combine (only the shard dim is split across cores -- the work division
    pins every other reduction var to split 1). The result is an ordinary
    [64] tensor.
    """
    n = num_shards()
    src = _small_ints((3, 4 * n, 64), seed=13)
    x = _sharded(src, 1, n)

    y = torch.compile(fn, dynamic=False)(x)

    assert len(launched) == 1, launched
    assert not torch.spyre.is_sharded(y)
    assert tuple(y.shape) == (64,)
    assert torch.equal(y.cpu(), fn(src))


@requires_emulation
@pytest.mark.parametrize(
    "fn, exact",
    [
        (lambda x: x.sum(), False),
        (lambda x: x.amax(), True),
        (lambda x: x.amin(), True),
    ],
    ids=["sum", "amax", "amin"],
)
def test_full_cross_shard_reduction_matches_cpu(launched, fn, exact):
    """A full reduction reduces every dim, the stick dim included.

    The output is unsharded, so no shard's device layout changes (unlike a
    shard-local reduction over the stick dim, which stays rejected below).
    amax/amin are exact on small ints; sum is compared within fp16
    accumulation order (measured: the ring sums per-core partials, CPU sums
    in its own order, just under 0.1% on these inputs) and pinned exactly by
    test_full_cross_shard_sum_combines_every_shard_exactly below.
    """
    n = num_shards()
    src = _small_ints((3, 4 * n, 64), seed=14)
    x = _sharded(src, 1, n)

    y = torch.compile(fn, dynamic=False)(x)

    assert len(launched) == 1, launched
    assert not torch.spyre.is_sharded(y)
    assert y.dim() == 0
    if exact:
        assert torch.equal(y.cpu(), fn(src))
    else:
        # fp16 accumulation order: the ring sums per-core partials, CPU sums
        # in its own order (measured: 0.06% at 8 shards, 0.24% at 16, where
        # the sum is a few thousand and one DL16 ulp is 4; an fp16 ulp is 2).
        assert torch.allclose(y.cpu().float(), fn(src).float(), rtol=5e-3, atol=0)


@requires_emulation
def test_full_cross_shard_sum_combines_every_shard_exactly(launched):
    """Every shard contributes a distinct, nonzero value, so a missing or
    doubled shard partial -- or a wrongly-reduced non-shard dim -- breaks
    the equality. (The earlier input of this test filled shard 0 with
    zeros, so a missing or doubled shard-0 partial was invisible; it
    happened to sum exactly on this device, but only in the ring's order --
    a sequential DL16 accumulation rounds its running sums above 1024,
    where the spacing is 2.)

    One row per shard: input [1, n, 64] is Shard(1) (each core's shard is
    [1, 1, 64]), column c is filled with c+1, so shard c contributes
    64 * (c+1) <= 1024 and the full sum is 64 * n(n+1)/2 (2304 at 8 shards,
    8704 at 16). Every partial and every running sum is a multiple of 64,
    which is exact in the device's DL16 format at any magnitude below 32768
    regardless of accumulation order -- the check does not depend on the
    ring summing in any particular order. (The <= 1024 partial bound
    assumes n <= 16, the largest shard count to_sharded accepts today.)
    """
    n = num_shards()
    src = (torch.arange(n) + 1).view(1, n, 1).expand(1, n, 64)
    src = src.to(torch.float16).contiguous()
    x = _sharded(src, 1, n)

    y = torch.compile(lambda t: t.sum(), dynamic=False)(x)

    assert len(launched) == 1, launched
    assert not torch.spyre.is_sharded(y)
    assert y.dim() == 0
    assert y.cpu().item() == 64 * (n * (n + 1) // 2)


@requires_emulation
def test_cross_shard_mean_of_multiple_dims_divides_by_the_global_extent():
    """mean over the shard dim and other dims divides once, by the global
    element count. Every element is the same constant c, so the true mean is
    c; the reduced-element count is 3 * 4n (dim 2's 64 is NOT reduced), so
    a backend that divided by a core's local reduced extent (3 * 4) would
    return c * n, and one that divided by the shard extent alone (4 * n)
    would return 3 * c -- factor errors, far outside the tolerance.
    c is a power of two, so every partial and running sum is exact whatever
    the accumulation order; the device's division itself is inexact by up
    to one ulp (measured: 3.9961 for c=4). The tolerance covers two ulps,
    for headroom across deeptools builds."""
    n = num_shards()
    c = 4
    src = torch.full((3, 4 * n, 64), float(c), dtype=torch.float16)
    x = _sharded(src, 1, n)

    y = torch.compile(lambda t: t.mean((0, 1)), dynamic=False)(x)

    assert torch.allclose(
        y.cpu(), torch.full((64,), float(c), dtype=torch.float16), rtol=2e-3, atol=0
    )


@requires_emulation
def test_cross_shard_mean_of_multiple_dims_close_to_cpu():
    """mean over the shard dim and another dim, on random inputs.

    Same shape of check as test_cross_shard_mean_close_to_cpu: within fp16
    rounding of the fp32 CPU reference (the ring sums larger partials than
    the single-dim case, so the tolerance is 1%), and within rounding order
    of the same reduction compiled on the unsharded device tensor. The
    divisor itself is pinned exactly by the two constant-input tests.
    """
    n = num_shards()
    generator = torch.Generator().manual_seed(11)
    src = (torch.rand((3, 4 * n, 64), generator=generator) * 4 + 1).to(torch.float16)
    x = _sharded(src, 1, n)

    y = torch.compile(lambda t: t.mean((0, 1)), dynamic=False)(x)

    expected = src.float().mean((0, 1))
    assert torch.allclose(y.cpu().float(), expected, rtol=1e-2, atol=0)
    device_ref = torch.compile(lambda t: t.mean((0, 1)), dynamic=False)(src.to("spyre"))
    assert torch.allclose(y.cpu().float(), device_ref.cpu().float(), rtol=1e-2, atol=0)


@requires_emulation
def test_two_full_cross_shard_reductions_in_one_graph(launched):
    """Two sharded inputs, each fully reduced, in one compiled graph.

    Both reductions are planned for the ring in the same graph; their
    scalar results meet in an ordinary pointwise add.
    """
    n = num_shards()
    a_src = _small_ints((8 * n, 64), seed=15)
    b_src = _small_ints((8 * n, 64), seed=16)
    a = _sharded(a_src, 0, n)
    b = _sharded(b_src, 0, n)

    y = torch.compile(lambda x, y: x.sum() + y.sum(), dynamic=False)(a, b)

    assert len(launched) == 1, launched
    assert not torch.spyre.is_sharded(y)
    assert y.dim() == 0
    want = (a_src.sum() + b_src.sum()).item()
    # fp16 accumulation order (the ring sums per-core partials, CPU sums in
    # its own order); measured at 0.4% at 8 shards, allowed 1%.
    assert abs(y.cpu().item() - want) <= 0.01 * abs(want)


@requires_emulation
def test_full_cross_shard_mean_divides_by_the_global_extent():
    """The same pin for a full mean: the divisor is the whole tensor's
    element count (3 * 4n * 64), not any per-core or per-dim extent -- a
    wrong divisor is off by a factor, far outside the tolerance. c is a
    power of two, so the sums are exact in any accumulation order; the
    device's division is inexact by up to one ulp (measured: 3.9961 for
    c=4). The tolerance covers two ulps, for headroom across deeptools
    builds."""
    n = num_shards()
    c = 4
    src = torch.full((3, 4 * n, 64), float(c), dtype=torch.float16)
    x = _sharded(src, 1, n)

    y = torch.compile(lambda t: t.mean(), dynamic=False)(x)

    assert abs(y.cpu().item() - c) <= 2e-3 * c


@requires_emulation
@expects_raise
@pytest.mark.parametrize(
    "fn, match",
    [
        # A real limit for now: reducing the stick dim changes each shard's
        # device layout (the shard dim is kept, so the result stays sharded).
        (lambda x: x.sum(-1), "reductions over the stick dim"),
    ],
    ids=["stick_dim"],
)
def test_unsupported_reductions_fail_at_compile(fn, match):
    n = num_shards()
    x = _sharded(_small_ints((3, 4 * n, 64)), 1, n)

    with pytest.raises(RuntimeError, match=match):
        torch.compile(fn, dynamic=False)(x)


@requires_emulation
def test_reduction_with_unequal_local_strides(launched):
    """Shard(0) of [4n, 3, 64] reducing dim 1: the input's device layout puts
    dim 1 inside the shard dim, so shard-local strides differ from the global
    ones. Admitted since the codegen guard checks the split against the shard
    dim instead of unified-model stride distances (issue #5827); the backend
    walks each core's tile with the shard-local layout."""
    n = num_shards()
    src = _small_ints((4 * n, 3, 64), seed=10)
    x = _sharded(src, 0, n)

    y = torch.compile(lambda t: t.sum(1), dynamic=False)(x)

    assert len(launched) == 1, launched
    assert torch.spyre.is_sharded(y)
    info = torch.spyre.sharding_info(y)
    assert info.placement == Shard(0) and info.num_shards == n
    assert torch.equal(y.cpu(), src.sum(1))


@requires_emulation
def test_shard_local_reduction_of_shard_dim_inside_wider_rows(launched):
    """[8, 4n, 64] Shard(1).sum(0): the reduced dim sits outside the shard
    dim, whose shard-local stride differs from the global one (the shard dim
    is a middle device dim, not the innermost non-stick one)."""
    n = num_shards()
    src = _small_ints((8, 4 * n, 64), seed=11)
    x = _sharded(src, 1, n)

    y = torch.compile(lambda t: t.sum(0), dynamic=False)(x)

    assert len(launched) == 1, launched
    assert torch.spyre.is_sharded(y)
    info = torch.spyre.sharding_info(y)
    assert info.placement == Shard(0) and info.num_shards == n
    assert tuple(y.shape) == (4 * n, 64)
    assert torch.equal(y.cpu(), src.sum(0))


@requires_emulation
def test_cross_shard_reduction_with_unequal_local_strides(launched):
    """[8, 4n, 64] Shard(1).sum(1): a cross-shard ring reduction whose input
    shards have shard-local strides different from the global ones — the
    lifted stride restriction composes with the ring combine."""
    n = num_shards()
    src = _small_ints((8, 4 * n, 64), seed=12)
    x = _sharded(src, 1, n)

    y = torch.compile(lambda t: t.sum(1), dynamic=False)(x)

    assert len(launched) == 1, launched
    assert not torch.spyre.is_sharded(y)
    assert torch.equal(y.cpu(), src.sum(1))


def test_layout_addresses_same_bytes():
    """Unit test of the keepdim layout predicate (review: it needs no device,
    so CI runs it -- every positive keepdim test is @requires_emulation).

    The predicate decides whether a tensor's committed layout may use chunk
    addressing: only the position (and stride) of size-1 device dims may
    differ from the default layout of the same shape.
    """
    from torch_spyre._C import SpyreTensorLayout
    from torch_spyre._inductor.spyre_kernel import _layout_addresses_same_bytes

    default = SpyreTensorLayout([1, 32, 64], torch.float16)
    dtype = default.device_dtype

    # The #6170 case: the reduction's committed layout for [1, 32, 64] puts
    # the size-1 reduced dim first (device_size [1, 1, 32, 64], strides
    # [0, 64, 64, 1]) where the default puts it in the middle
    # ([32, 1, 1, 64], [64, 64, 0, 1]). Same bytes.
    moved = SpyreTensorLayout(
        [1, 1, 32, 64],
        [0, 64, 64, 1],
        dtype,
        {(0,): 1, (2,): 32, (1, 3): 64},
    )
    assert _layout_addresses_same_bytes(default, moved)

    # Different non-size-1 strides (sizes drop to the same (32, 64)):
    # not the same bytes.
    assert not _layout_addresses_same_bytes(
        default,
        SpyreTensorLayout(
            [32, 1, 1, 64],
            [128, 128, 0, 1],
            dtype,
            {(0,): 32, (1, 3): 64, (2,): 1},
        ),
    )
    # Different non-size-1 sizes (a 64-row dim where the default has 32):
    # not the same bytes.
    assert not _layout_addresses_same_bytes(
        default,
        SpyreTensorLayout(
            [64, 1, 1, 64],
            [64, 64, 0, 1],
            dtype,
            {(0,): 64, (1, 3): 64, (2,): 1},
        ),
    )
    # Different dtype: not the same bytes.
    assert not _layout_addresses_same_bytes(
        default, SpyreTensorLayout([1, 32, 64], torch.float32)
    )
    # Different element arrangement: not the same bytes.
    from torch_spyre._C import ElementArrangement

    assert not _layout_addresses_same_bytes(
        default,
        default.with_element_arrangement(ElementArrangement.FP32_TO_DL16),
    )

    # The stick-dim valid extent must still be compared (review finding): a
    # stick host dim maps to two device dims, and with a 64-element stick the
    # stick-count dim is size 1 -- the group must not be dropped wholesale.
    # Two layouts differing only in that extent are NOT the same bytes. (On
    # the pre-fix canonicalization both groups were dropped and these
    # compared equal.)
    assert not _layout_addresses_same_bytes(
        default,
        SpyreTensorLayout(
            [32, 1, 1, 64],
            [64, 64, 0, 1],
            dtype,
            {(0,): 32, (1, 3): 48, (2,): 1},
        ),
    )


def test_committed_layout_addresses_default_bytes():
    """Unit test of the chunk-addressing layout predicate (review: it needs
    no device, so CI runs it -- every positive keepdim test is
    @requires_emulation).

    The predicate decides whether an INTERNAL intermediate's committed
    layout may use chunk addressing: it must be a permutation of the
    default layout of the same shape -- the same non-size-1 device dims
    and valid-element groups, reordered. Kernels in the graph address the
    tensor through the committed layout (so writers and readers agree),
    and a permutation keeps each chunk's byte count. A size-1 device dim
    may move (#6170), and so may any dim: that is what nonstick_dim_order's
    matmul perf reorder produces. A restickify -- merged or split device
    dims -- is not a permutation and is rejected even when its host strides
    stay contiguous. This predicate does not govern a sharded tensor that
    leaves the graph: a graph output, input or mutation alias must carry
    the default layout itself (test_non_unified_shard_bytes_boundary).
    """
    import sympy

    from torch_spyre._C import SpyreTensorLayout
    from torch_spyre._inductor.ir import FixedTiledLayout
    from torch_spyre._inductor.spyre_kernel import (
        _committed_layout_addresses_default_bytes,
    )

    def tiled(size, stride, stl):
        return FixedTiledLayout(
            torch.device("spyre"),
            torch.float16,
            [sympy.Integer(s) for s in size],
            [sympy.Integer(s) for s in stride],
            stl,
        )

    default = SpyreTensorLayout([1, 32, 64], torch.float16)
    dtype = default.device_dtype

    # The #6170 case: the reduction's committed layout for [1, 32, 64] puts
    # the size-1 reduced dim first (device_size [1, 1, 32, 64], strides
    # [0, 64, 64, 1]) where the default puts it in the middle
    # ([32, 1, 1, 64], [64, 64, 0, 1]). Same bytes.
    moved = SpyreTensorLayout(
        [1, 1, 32, 64],
        [0, 64, 64, 1],
        dtype,
        {(0,): 1, (2,): 32, (1, 3): 64},
    )
    assert _committed_layout_addresses_default_bytes(
        tiled([1, 32, 64], [2048, 64, 1], moved), default
    )

    # A device-dim permutation of [16, 64, 256] (the matmul perf reorder's
    # swap of the T dim into the stick slot of the F dim): every dim keeps
    # its size, stride and group, so each chunk's byte count is kept. Two
    # host dims share the size 64 here (T and d of the expert shape) --
    # the predicate must not need extents to tell the groups apart.
    permuted = SpyreTensorLayout(
        [16, 4, 64, 64],
        [16384, 64, 256, 1],
        dtype,
        {(0,): 16, (1, 3): 256, (2,): 64},
    )
    assert _committed_layout_addresses_default_bytes(
        tiled([16, 64, 256], [16384, 256, 1], permuted),
        SpyreTensorLayout([16, 64, 256], torch.float16),
    )

    # A restickify is not a permutation and must be rejected even with
    # contiguous host strides and natural groups (review: the host-side
    # checks alone admitted both of these). [64, 32] with the stick moved
    # to dim 0: the device dims are [32, 1, 64] where the default's are
    # [1, 64, 64] -- the 64-element host dim's group rides a 64-wide dim
    # at stride 32 and the 32-element dim sits innermost at stride 1, so
    # no dim of the default's multiset {(64, 32), (64, 1)} matches.
    assert not _committed_layout_addresses_default_bytes(
        tiled(
            [64, 32],
            [32, 1],
            SpyreTensorLayout(
                [32, 1, 64],
                [1, 2048, 32],
                dtype,
                {(1, 2): 64, (0,): 32},
            ),
        ),
        SpyreTensorLayout([64, 32], torch.float16),
    )
    # [32, 64] restickified the other way: its device size (64*1*64 = 4096
    # elements, 8192 bytes at fp16) is twice the default's ([1, 32, 64] =
    # 2048 elements, the 4096-byte chunk), so a kernel touching its
    # invalid slots runs past the chunk. Not a permutation of the
    # default's {(32, 64), (64, 1)}.
    assert not _committed_layout_addresses_default_bytes(
        tiled(
            [32, 64],
            [64, 1],
            SpyreTensorLayout(
                [64, 1, 64],
                [1, 4096, 64],
                dtype,
                {(1, 2): 32, (0,): 64},
            ),
        ),
        SpyreTensorLayout([32, 64], torch.float16),
    )

    # Different non-size-1 strides (sizes drop to the same (32, 64)):
    # not the same bytes.
    assert not _committed_layout_addresses_default_bytes(
        tiled(
            [1, 32, 64],
            [4096, 128, 1],
            SpyreTensorLayout(
                [32, 1, 1, 64],
                [128, 128, 0, 1],
                dtype,
                {(0,): 32, (1, 3): 64, (2,): 1},
            ),
        ),
        default,
    )
    # A transposed host layout: same dims and groups, different bytes per
    # element.
    assert not _committed_layout_addresses_default_bytes(
        tiled(
            [64, 64],
            [1, 64],
            SpyreTensorLayout([64, 64], [1, 64], dtype, {(0,): 64, (1,): 64}),
        ),
        SpyreTensorLayout([64, 64], torch.float16),
    )
    # A device dim no group covers: not the same bytes.
    assert not _committed_layout_addresses_default_bytes(
        tiled(
            [1, 32, 64],
            [2048, 64, 1],
            SpyreTensorLayout(
                [1, 32, 1, 64],
                [0, 64, 64, 1],
                dtype,
                {(0,): 1, (1,): 32},
            ),
        ),
        default,
    )
    # Different dtype: not the same bytes.
    assert not _committed_layout_addresses_default_bytes(
        tiled(
            [1, 32, 64], [2048, 64, 1], SpyreTensorLayout([1, 32, 64], torch.float16)
        ),
        SpyreTensorLayout([1, 32, 64], torch.float32),
    )
    # Different element arrangement: not the same bytes.
    from torch_spyre._C import ElementArrangement

    assert not _committed_layout_addresses_default_bytes(
        tiled(
            [1, 32, 64],
            [2048, 64, 1],
            default.with_element_arrangement(ElementArrangement.FP32_TO_DL16),
        ),
        default,
    )

    # The stick-dim valid extent must still be compared (review finding): a
    # stick host dim maps to two device dims, and with a 64-element stick the
    # stick-count dim is size 1 -- the group must not be dropped wholesale.
    # Two layouts differing only in that extent are NOT the same bytes. (On
    # the pre-fix canonicalization both groups were dropped and these
    # compared equal.)
    assert not _committed_layout_addresses_default_bytes(
        tiled(
            [1, 32, 64],
            [2048, 64, 1],
            SpyreTensorLayout(
                [32, 1, 1, 64],
                [64, 64, 0, 1],
                dtype,
                {(0,): 32, (1, 3): 48, (2,): 1},
            ),
        ),
        default,
    )
    # A padded layout whose row stride carries the padding (each 32-row
    # step advances 80 slots, not 64): not the same bytes.
    assert not _committed_layout_addresses_default_bytes(
        tiled(
            [1, 32, 64],
            [2048, 64, 1],
            SpyreTensorLayout(
                [32, 1, 80],
                [80, 80, 1],
                dtype,
                {(0,): 32, (1, 2): 64},
            ),
        ),
        default,
    )
    # A sub-stick group (32 valid elements in a 64-wide stick, the
    # narrow-output shape) addresses the same bytes: only the low slots
    # are used, at the same offsets the default layout gives them.
    assert _committed_layout_addresses_default_bytes(
        tiled(
            [512, 32],
            [32, 1],
            SpyreTensorLayout(
                [1, 512, 64],
                [32, 32, 1],
                dtype,
                {(0, 2): 32, (1,): 512},
            ),
        ),
        SpyreTensorLayout([512, 32], torch.float16),
    )


def test_committed_layout_fits_default_chunks():
    """Unit test of the relaxed chunk rule (#7017,
    ``_committed_layout_fits_default_chunks``): a re-factorized committed
    layout may use chunk addressing for an INTERNAL sharded intermediate
    when every shard's host range still maps into its core's chunk. No
    device needed, same as the strict predicate's unit test above.

    The measured positive: at 8 shards the transpose copy of a [64, 512]
    weight commits [1, 512, 64]@stride_map[32768, 1, 512] where the
    default is [8, 64, 64]@[64, 512, 1]. The address function differs from
    the default's (host dim 0 rides the 64-wide stride-1 dim, host dim 1
    the 512 sticks), but host dim 1's single device dim advances 64
    elements per index, so shard t's own contribution spans
    [4096t, 4096t+4096) -- exactly chunk t -- and host dim 0 adds [0, 64).
    """
    import sympy

    from torch_spyre._C import SpyreTensorLayout
    from torch_spyre._inductor.ir import FixedTiledLayout
    from torch_spyre._inductor.sharded_hbm import _shard_device_bytes
    from torch_spyre._inductor.spyre_kernel import (
        _committed_layout_fits_default_chunks,
    )

    def tiled(size, stride, stl):
        return FixedTiledLayout(
            torch.device("spyre"),
            torch.float16,
            [sympy.Integer(s) for s in size],
            [sympy.Integer(s) for s in stride],
            stl,
        )

    dtype = SpyreTensorLayout([64, 512], torch.float16).device_dtype

    def fits(stl, size, shard_dim, num_shards):
        # size is always a 2-D host shape here: contiguous [cols, 1] strides.
        host_stride = [sympy.Integer(size[1]), sympy.Integer(1)]
        return _committed_layout_fits_default_chunks(
            tiled(size, host_stride, stl),
            SpyreTensorLayout(size, torch.float16),
            shard_dim,
            num_shards,
            _shard_device_bytes(size, torch.float16, shard_dim, num_shards),
        )

    # The #7017 transpose copy: admitted.
    assert fits(
        SpyreTensorLayout(
            [1, 512, 64],
            [32768, 1, 512],
            dtype,
            {(0, 2): 64, (1,): 512},
        ),
        [64, 512],
        1,
        8,
    )

    # The same layout sharded on dim 0 instead: host dim 0's group is the
    # 64-wide stride-1 device dim, so shard t's base contribution is 8t
    # elements -- the shard bases do not land at the chunk starts
    # (chunk = 4096 elements of the [8, 512] local shape). Rejected by the
    # lower-bound check.
    assert not fits(
        SpyreTensorLayout(
            [1, 512, 64],
            [32768, 1, 512],
            dtype,
            {(0, 2): 64, (1,): 512},
        ),
        [64, 512],
        0,
        8,
    )

    # A shard-crossing arrangement: natural host side, same footprint, but
    # host dim 0's device dim advances 512 elements per row, so rows cross
    # chunk boundaries. Rejected by the upper-bound check.
    assert not fits(
        SpyreTensorLayout(
            [64, 8, 64],
            [512, 64, 1],
            dtype,
            {(0,): 64, (1, 2): 512},
        ),
        [64, 512],
        1,
        8,
    )

    # A padded restickify on the [32, 512] issue shape: the default is
    # padded 32 -> 64, so the committed footprint is twice the default's
    # and stick-granular writes would run past the chunk. Rejected by the
    # footprint check.
    assert not fits(
        SpyreTensorLayout(
            [8, 64, 64],
            [64, 512, 1],
            dtype,
            {(0, 2): 512, (1,): 32},
        ),
        [32, 512],
        1,
        8,
    )

    # Host-side rejections are shared with the strict rule and covered by
    # test_committed_layout_addresses_default_bytes; one representative
    # here: an expanded host dim (stride 0) never reaches this rule's
    # shard arithmetic.
    expanded = SpyreTensorLayout(
        [1, 512, 64],
        [32768, 0, 512],
        dtype,
        {(0, 2): 64, (1,): 512},
    )
    assert not _committed_layout_fits_default_chunks(
        tiled([64, 512], [512, 0], expanded),
        SpyreTensorLayout([64, 512], torch.float16),
        1,
        8,
        _shard_device_bytes([64, 512], torch.float16, 1, 8),
    )


def test_non_unified_shard_bytes_boundary():
    """The chunk-addressing gate's boundary split: the same permuted
    committed layout is ADMITTED on an
    internal intermediate (every reader is a kernel in this graph, and
    kernels address the buffer through the committed layout) and REJECTED
    on a buffer that leaves the graph -- the wrapper allocates a sharded
    output with _spyre_empty_sharded and the per-shard readback copies
    through the default layout of the shard-local shape, so an output, a
    graph input or a mutation alias must carry the default layout itself,
    up to size-1 dims. A reorder on a sharded output could not be forced
    e2e (the phase-2 perf reorder never picked one), so the boundary is
    pinned here at the gate.
    """
    import sympy
    from types import SimpleNamespace

    from torch._inductor.virtualized import V
    from torch_spyre._C import SpyreTensorLayout
    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.ir import FixedTiledLayout
    from torch_spyre._inductor.sharded_hbm import ShardedPlacement
    from torch_spyre._inductor.spyre_kernel import _non_unified_shard_bytes

    def tiled(size, stride, stl):
        return FixedTiledLayout(
            torch.device("spyre"),
            torch.float16,
            [sympy.Integer(s) for s in size],
            [sympy.Integer(s) for s in stride],
            stl,
        )

    default_stl = SpyreTensorLayout([16, 64, 256], torch.float16)
    dtype = default_stl.device_dtype
    # The matmul perf reorder's permutation of [16, 64, 256]: same dims,
    # sizes, strides and groups as the default, reordered.
    permuted = tiled(
        [16, 64, 256],
        [16384, 256, 1],
        SpyreTensorLayout(
            [16, 4, 64, 64],
            [16384, 64, 256, 1],
            dtype,
            {(0,): 16, (1, 3): 256, (2,): 64},
        ),
    )
    laid_out_default = tiled([16, 64, 256], [16384, 256, 1], default_stl)
    placement = ShardedPlacement(shard_dim=0, num_shards=8, shard_device_bytes=65536)

    def scheduler_node(reads, node):
        return SimpleNamespace(
            read_writes=SimpleNamespace(reads=[SimpleNamespace(name=r) for r in reads]),
            get_nodes=lambda: [SimpleNamespace(node=node)],
        )

    from torch._inductor import ir as torch_ir

    class FakeExternKernel(torch_ir.ExternKernel):
        def __init__(self):
            pass  # bypass ExternKernel.__init__; only isinstance matters

    graph = SimpleNamespace(
        get_output_names=lambda: {"buf_out"},
        graph_inputs={"arg0"},
        scheduler=SimpleNamespace(
            mutation_real_name={"buf_mut": "arg0"},
            # buf_mid is read by one in-graph compute node and one extern
            # node (a collective or host fallback); buf_ek only by an
            # in-graph compute node.
            nodes=[
                scheduler_node(["buf_mid", "buf_ek"], object()),
                scheduler_node(["buf_mid"], FakeExternKernel()),
            ],
        ),
    )
    with V.set_graph_handler(graph):
        graph._spyre_sharded_placements = {
            name: placement
            for name in ("buf_mid", "buf_out", "buf_mut", "arg0", "buf_ek")
        }
        # Internal intermediate with only in-graph kernel readers: the
        # permutation is admitted.
        assert _non_unified_shard_bytes("buf_ek", permuted) == 65536
        # An extern reader (a collective, a host fallback) reads the bytes
        # on its own terms, not through the committed layout: the same
        # permuted layout on its operand fails closed.
        with pytest.raises(Unsupported, match="leaves the graph"):
            _non_unified_shard_bytes("buf_mid", permuted)
        assert _non_unified_shard_bytes("buf_mid", laid_out_default) == 65536
        # Leaving the graph (output, mutation alias, graph input): the
        # same layout fails closed, while the default layout passes.
        for name in ("buf_out", "buf_mut", "arg0"):
            with pytest.raises(Unsupported, match="leaves the graph"):
                _non_unified_shard_bytes(name, permuted)
            assert _non_unified_shard_bytes(name, laid_out_default) == 65536


@requires_emulation
@expects_raise
def test_fused_flatten_sum_on_sharded_fails_closed():
    """A reshape fused into a cross-shard reduction fails closed — the
    #6938-class hazard, pinned on the sharded path. On the unified path a
    fused flatten+sum can split more than one reduced dim across cores
    (#6938); here _reduced_input_dims rejects the non-plain read before any
    split is chosen, and verify_non_unified_split backstops the committed
    division even if a split slipped past that check."""
    n = num_shards()
    src = _small_ints((3, 4 * n, 64))
    x = _sharded(src, 1, n)

    with pytest.raises(RuntimeError, match="plain read of a contiguous"):
        torch.compile(lambda t: t.reshape(-1).sum(0), dynamic=False)(x)
