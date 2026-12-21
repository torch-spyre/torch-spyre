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

"""Compiled torch.add on sharded tensors (non-unified kernels).

Core c reads and writes only chunk c through its own start address.

The device tests need ``SENCORES`` in (8, 16) and a Flex device mode that
admits sharded allocations (``FLEX_DEVICE=EMUL1p5``), fixed at process
start. ``test_device_suite_in_emulation_shape`` runs this file in a
subprocess for each shape, so a plain ``pytest`` run (and CI) covers all of
them; the per-shape tests skip in a process without that environment. It
also runs the file once more per shape with a small DMA slice size
(``FLEX_DATA_TRANSFER_BUFFER_SIZE``), so every shard copy is split into
several DMA slices; the multi-slice round-trip tests run only there.

Results are compared with the same add on unsharded device tensors. A CPU
comparison is not exact: fp16 goes through the device fp16 format (L9), and
the device fp32 add differs from the CPU add by up to 1 ulp (measured on
unsharded tensors too).
"""

from __future__ import annotations

import glob
import json
import math
import os
import tempfile

import pytest
import regex as re
import sympy
import torch
import torch_spyre
from device_env import num_shards
from device_suite import (
    SMALL_DMA_SLICE_BYTES,
    make_device_suite_test,
    requires_emulation,
)
from torch.distributed.tensor import Replicate, Shard

from torch_spyre._inductor import config as spyre_config

from torch_spyre.execution import kernel_runner
from torch_spyre.ops.fallbacks import register_fallback

_STRIDE_REJECTION = "whole device dims of whole sticks"


@torch.library.custom_op("spyre::test_sharding_host_copy", mutates_args=())
def _host_copy(x: torch.Tensor) -> torch.Tensor:
    """A copy that always runs on the host, as a fallback kernel in a graph.

    The fallback-consumer test needs an op that falls back to the host. A real
    op on the fallback list leaves it once it gains a Spyre implementation, so
    the test owns one instead.
    """
    return x.clone()


@_host_copy.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


@register_fallback(["spyre::test_sharding_host_copy"])
def _host_copy_fallback(x, **kwargs):
    return x.clone()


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
    """(code dir, symbolic args) of every SDSC kernel launched in the test."""
    runs: list[tuple[str, list]] = []
    run = kernel_runner.SpyreSDSCKernelRunner.run

    def record(self, *args):
        runs.append((self.code_dir, list(self._symbolic_args or [])))
        return run(self, *args)

    monkeypatch.setattr(kernel_runner.SpyreSDSCKernelRunner, "run", record)
    return runs


def _kernel_summary(code_dir: str) -> tuple[int, list, list]:
    with open(os.path.join(code_dir, "sdsc_0.json")) as f:
        sdsc = json.load(f)
    op = sdsc[next(iter(sdsc))]
    dsc = op["dscs_"][0][next(iter(op["dscs_"][0]))]
    allocs = [t for t in dsc["scheduleTree_"] if t["nodeType_"] == "allocate"]
    with open(os.path.join(code_dir, "spyreCodeDir", "spyrecode.json")) as f:
        plan = json.load(f)
    ishapes = [
        step["properties"]["ishape"]
        for step in plan["JobExecPlan"]
        if step["command"] == "ComputeOnHost"
    ]
    return op["numCoresUsed_"], allocs, ishapes


def _assert_one_non_unified_kernel(runs, n: int, num_tensors: int = 3) -> None:
    """Exactly one non-unified kernel ran, binding core c to shard c."""
    from torch_spyre._C import SymbolicArgKind

    assert len(runs) == 1, [d for d, _ in runs]
    code_dir, symbolic_args = runs[0]
    cores, allocs, ishapes = _kernel_summary(code_dir)
    assert cores == n
    assert len(allocs) == num_tensors
    for alloc in allocs:
        assert alloc.get("nonUnifiedAllocInHBM_") is True
        assert len(set(alloc["startAddressCoreCorelet_"]["data_"].values())) == n
    assert ishapes == [[str(num_tensors * n)]]
    # Core c of tensor t uses the bundle input at slot t * n + c. This holds
    # only because (a) this graph has no dimension symbol IDs (they would be
    # emitted before the address IDs by _extract_symbol_ids in bundle.py) and
    # (b) the allocs are in scheduleTree tensor order with data_ keys in core
    # order. If either assumption breaks, this false-fails (never false-passes).
    with open(os.path.join(code_dir, "bundle.mlir")) as f:
        bundle = f.read()
    symbol_ids = json.loads(bundle.split('"symbol_ids"=')[1].split("}")[0])
    for t, alloc in enumerate(allocs):
        starts = alloc["startAddressCoreCorelet_"]["data_"]
        for c in range(n):
            assert symbol_ids.index(int(starts[f"[{c}, 0, 0]"])) == t * n + c
    # The launch payload resolves input (tensor t, core c) to shard c of t.
    assert [(a.kind, a.tensor_id, a.dim_index) for a in symbolic_args] == [
        (SymbolicArgKind.kShardAddress, t, c)
        for t in range(num_tensors)
        for c in range(n)
    ]


def _assert_mixed_kernel(runs, n: int, sharded_inputs: int, plain_inputs: int) -> None:
    """Exactly one kernel ran: its sharded inputs and its output are
    non-unified, its other inputs are ordinary tensors.

    A non-unified tensor gets one start address per core, bound at launch to
    that core's shard. An unsharded operand keeps ordinary addressing and is
    never launched through a shard-address symbol. Argument order is not
    asserted: the output is last, the inputs are in the op's own order.
    """
    from torch_spyre._C import SymbolicArgKind

    assert len(runs) == 1, [d for d, _ in runs]
    code_dir, symbolic_args = runs[0]
    cores, allocs, _ = _kernel_summary(code_dir)
    assert cores == n
    assert len(allocs) == sharded_inputs + plain_inputs + 1
    non_unified = [a for a in allocs if a.get("nonUnifiedAllocInHBM_") is True]
    assert len(non_unified) == sharded_inputs + 1
    assert allocs[-1].get("nonUnifiedAllocInHBM_") is True
    for alloc in non_unified:
        assert len(set(alloc["startAddressCoreCorelet_"]["data_"].values())) == n
    shard_args = [a for a in symbolic_args if a.kind == SymbolicArgKind.kShardAddress]
    assert len(shard_args) == n * (sharded_inputs + 1)
    # Every sharded tensor is launched once per core, core c on shard c.
    assert {(a.tensor_id, a.dim_index) for a in shard_args} == {
        (t, c) for t in {a.tensor_id for a in shard_args} for c in range(n)
    }


def _sharded(cpu: torch.Tensor, dim: int, n: int) -> torch.Tensor:
    return torch.spyre.to_sharded(cpu, Shard(dim), num_shards=n)


@requires_emulation
@pytest.mark.parametrize(
    "shape_per_shard, dim, dtype",
    [
        ((4, 64), 0, torch.float16),
        ((8, 32), 0, torch.float16),
        ((32, 128), 1, torch.float16),
        ((16, 32), 1, torch.float32),
        ((64,), 0, torch.float16),
        # Shard-local strides differ from the global ones (the shard dim is
        # not the innermost non-stick device dim): admitted since the codegen
        # guard checks the split against the shard dim instead of unified-
        # model stride distances (issue #5827).
        ((4, 128), 0, torch.float16),
        ((4, 8, 64), 2, torch.float16),
    ],
)
def test_compiled_add_runs_one_shard_per_core(launched, shape_per_shard, dim, dtype):
    n = num_shards()
    shape = list(shape_per_shard)
    shape[dim] *= n
    torch.manual_seed(0)
    a_cpu = torch.randn(*shape, dtype=dtype)
    b_cpu = torch.randn(*shape, dtype=dtype)
    a, b = _sharded(a_cpu, dim, n), _sharded(b_cpu, dim, n)

    c = torch.compile(lambda x, y: x + y, dynamic=False)(a, b)
    _assert_one_non_unified_kernel(launched, n)

    assert torch.spyre.is_sharded(c)
    info = torch.spyre.sharding_info(c)
    assert info.placement == Shard(dim) and info.num_shards == n
    expected = (a_cpu.to("spyre") + b_cpu.to("spyre")).cpu()
    assert torch.equal(c.cpu(), expected)


@requires_emulation
@pytest.mark.parametrize(
    "op,num_args",
    [(lambda x, y: x * y, 2), (lambda x: torch.abs(x), 1)],
)
def test_compiled_pointwise_ops_run_one_shard_per_core(launched, op, num_args):
    """The admission check is on the op kind, not on add specifically.

    One binary and one unary representative; the doc promises any
    same-shape pointwise op.
    """

    n = num_shards()
    torch.manual_seed(0)
    a_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    b_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    a, b = _sharded(a_cpu, 0, n), _sharded(b_cpu, 0, n)

    args = (a, b) if num_args == 2 else (a,)
    c = torch.compile(op, dynamic=False)(*args)
    _assert_one_non_unified_kernel(launched, n, num_tensors=num_args + 1)

    assert torch.spyre.is_sharded(c)
    ref_args = (
        (a_cpu.to("spyre"), b_cpu.to("spyre"))
        if num_args == 2
        else (a_cpu.to("spyre"),)
    )
    expected = torch.compile(op, dynamic=False)(*ref_args).cpu()
    assert torch.equal(c.cpu(), expected)


@requires_emulation
def test_eager_add_on_sharded_inputs():
    """The eager path also computes sharded add correctly (no torch.compile)."""

    n = num_shards()
    torch.manual_seed(3)
    a_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    b_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    a, b = _sharded(a_cpu, 0, n), _sharded(b_cpu, 0, n)

    c = a + b

    assert torch.spyre.is_sharded(c)
    expected = (a_cpu.to("spyre") + b_cpu.to("spyre")).cpu()
    assert torch.equal(c.cpu(), expected)


@requires_emulation
@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x + 1.0,
        lambda x: 2.0 * x,
        lambda x: x - 0.5,
    ],
    ids=["add", "mul_left", "sub"],
)
def test_sharded_op_with_scalar_matches_unsharded(launched, fn):
    """A Python scalar is a replicated constant: every core reads the same
    value, only the tensor is sharded."""
    n = num_shards()
    torch.manual_seed(4)
    a_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    a = _sharded(a_cpu, 0, n)

    c = torch.compile(fn, dynamic=False)(a)

    assert torch.spyre.is_sharded(c)
    info = torch.spyre.sharding_info(c)
    assert info.placement == Shard(0) and info.num_shards == n
    # The scalar is a materialized constant buffer: one ordinary input.
    _assert_mixed_kernel(launched, n, sharded_inputs=1, plain_inputs=1)
    expected = torch.compile(fn, dynamic=False)(a_cpu.to("spyre")).cpu()
    assert torch.equal(c.cpu(), expected)


# name -> (shard dim, activation shape, bias shape), as functions of the shard
# count. A bias that does not span the shard dim is read whole by every core; one
# that does (a hidden-dim bias on a last-dim shard) is read by core c at its own
# slice, through ordinary unified addressing.
_BIAS_CASES = {
    "shard0_bias_row": (0, lambda n: (4 * n, 64), lambda n: (64,)),
    "shard0_bias_1xN": (0, lambda n: (4 * n, 64), lambda n: (1, 64)),
    "shard1_bias_vec": (1, lambda n: (2, 64 * n), lambda n: (64 * n,)),
    "shard1_bias_1xN": (1, lambda n: (2, 64 * n), lambda n: (1, 64 * n)),
    # A column bias: its stride along the split dim differs from the output's.
    "shard0_bias_column": (0, lambda n: (4 * n, 64), lambda n: (4 * n, 1)),
    "shard1_bias_column": (1, lambda n: (2, 64 * n), lambda n: (2, 1)),
}


@requires_emulation
@pytest.mark.parametrize("case", list(_BIAS_CASES))
def test_sharded_plus_unified_bias_matches_unsharded(launched, case):
    """A plain (unified) bias is read by every core like a replica; the result
    is sharded as the activation is."""
    dim, shape_of, bias_shape_of = _BIAS_CASES[case]
    n = num_shards()
    torch.manual_seed(5)
    a_cpu = torch.randn(*shape_of(n), dtype=torch.float16)
    bias_cpu = torch.randn(*bias_shape_of(n), dtype=torch.float16)
    a = _sharded(a_cpu, dim, n)
    bias = bias_cpu.to("spyre")
    assert not torch.spyre.is_sharded(bias)
    add = torch.compile(lambda x, b: x + b, dynamic=False)

    c = add(a, bias)

    assert torch.spyre.is_sharded(c)
    assert torch.spyre.sharding_info(c).placement == Shard(dim)
    _assert_mixed_kernel(launched, n, sharded_inputs=1, plain_inputs=1)
    expected = add(a_cpu.to("spyre"), bias).cpu()
    assert torch.equal(c.cpu(), expected)
    # The unified operand is only read.
    assert torch.equal(bias.cpu(), bias_cpu.to("spyre").cpu())


@requires_emulation
def test_sharded_plus_zero_dim_tensor_matches_unsharded(launched):
    """A 0-d device tensor is a graph input, so it is a replica like a bias."""
    n = num_shards()
    torch.manual_seed(8)
    a_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    s = torch.tensor(1.5, dtype=torch.float16).to("spyre")
    a = _sharded(a_cpu, 0, n)
    add = torch.compile(lambda x, y: x + y, dynamic=False)

    c = add(a, s)

    assert torch.spyre.is_sharded(c)
    _assert_mixed_kernel(launched, n, sharded_inputs=1, plain_inputs=1)
    assert torch.equal(c.cpu(), add(a_cpu.to("spyre"), s).cpu())


@requires_emulation
def test_unified_operand_address_is_not_part_of_the_compiled_kernel(launched):
    """One compiled kernel serves every unified operand allocation: its
    address is bound at launch, never baked into the artifact or cache key."""
    n = num_shards()
    torch.manual_seed(9)
    a_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    a = _sharded(a_cpu, 0, n)
    add = torch.compile(lambda x, b: x + b, dynamic=False)
    biases = [torch.randn(64, dtype=torch.float16) for _ in range(2)]
    on_device = [b.to("spyre") for b in biases]

    results = [add(a, b).cpu() for b in on_device]

    assert len({code_dir for code_dir, _ in launched}) == 1
    for b, got in zip(on_device, results):
        assert torch.equal(got, add(a_cpu.to("spyre"), b).cpu())


@requires_emulation
def test_sharded_and_unified_second_operand_do_not_share_a_kernel(launched):
    """The sharding signature is per operand: a sharded and a unified second
    operand of the same shape must compile separately."""
    n = num_shards()
    torch.manual_seed(10)
    a_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    b_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    a = _sharded(a_cpu, 0, n)
    add = torch.compile(lambda x, y: x + y, dynamic=False)

    both_sharded = add(a, _sharded(b_cpu, 0, n))
    one_sharded = add(a, b_cpu.to("spyre"))

    assert len({code_dir for code_dir, _ in launched}) == 2
    assert torch.equal(both_sharded.cpu(), one_sharded.cpu())


@requires_emulation
@pytest.mark.parametrize("case", ["shard0_bias_row", "shard1_bias_vec"])
def test_sharded_plus_replicated_bias_matches_unsharded(launched, case):
    """A Replicate() operand is the same single unified copy a plain one is:
    the kernel and the result are the ones the unified bias gets."""
    dim, shape_of, bias_shape_of = _BIAS_CASES[case]
    n = num_shards()
    torch.manual_seed(11)
    a_cpu = torch.randn(*shape_of(n), dtype=torch.float16)
    bias_cpu = torch.randn(*bias_shape_of(n), dtype=torch.float16)
    a = _sharded(a_cpu, dim, n)
    bias = torch.spyre.to_sharded(bias_cpu, Replicate())
    add = torch.compile(lambda x, b: x + b, dynamic=False)

    c = add(a, bias)

    assert torch.spyre.is_sharded(c)
    assert torch.spyre.sharding_info(c).placement == Shard(dim)
    _assert_mixed_kernel(launched, n, sharded_inputs=1, plain_inputs=1)
    assert torch.equal(c.cpu(), add(a_cpu.to("spyre"), bias_cpu.to("spyre")).cpu())


@requires_emulation
def test_replicated_and_plain_operands_do_not_share_a_compiled_graph(launched):
    """The placement tag is in the guards: switching a bias between Replicate()
    and a plain tensor recompiles rather than reusing the other's entry."""
    n = num_shards()
    torch.manual_seed(12)
    a_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    bias_cpu = torch.randn(64, dtype=torch.float16)
    a = _sharded(a_cpu, 0, n)
    add = torch.compile(lambda x, b: x + b, dynamic=False)
    expected = add(a_cpu.to("spyre"), bias_cpu.to("spyre")).cpu()

    torch._dynamo.utils.counters.clear()
    plain = add(a, bias_cpu.to("spyre"))
    replicated = add(a, torch.spyre.to_sharded(bias_cpu, Replicate()))
    plain_again = add(a, bias_cpu.to("spyre"))

    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == 2
    for got in (plain, replicated, plain_again):
        assert torch.equal(got.cpu(), expected)


@requires_emulation
def test_replicated_operand_first_matches_unsharded(launched):
    """Operand order does not matter for a Replicate() operand either."""
    n = num_shards()
    torch.manual_seed(13)
    a_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    bias_cpu = torch.randn(64, dtype=torch.float16)
    a = _sharded(a_cpu, 0, n)
    bias = torch.spyre.to_sharded(bias_cpu, Replicate())
    add = torch.compile(lambda b, x: b + x, dynamic=False)

    c = add(bias, a)

    assert torch.spyre.is_sharded(c)
    assert torch.spyre.sharding_info(c).placement == Shard(0)
    _assert_mixed_kernel(launched, n, sharded_inputs=1, plain_inputs=1)
    assert torch.equal(c.cpu(), add(bias_cpu.to("spyre"), a_cpu.to("spyre")).cpu())


@requires_emulation
def test_replicate_with_replicate_is_an_ordinary_unified_op(launched):
    """No sharded operand, so no sharded kernel: the result is a plain
    unified tensor, the same as for two plain operands."""
    torch.manual_seed(14)
    x_cpu = torch.randn(8, 64, dtype=torch.float16)
    y_cpu = torch.randn(8, 64, dtype=torch.float16)
    x = torch.spyre.to_sharded(x_cpu, Replicate())
    y = torch.spyre.to_sharded(y_cpu, Replicate())
    add = torch.compile(lambda a, b: a + b, dynamic=False)

    c = add(x, y)

    assert not torch.spyre.is_sharded(c)
    assert torch.equal(c.cpu(), add(x_cpu.to("spyre"), y_cpu.to("spyre")).cpu())


@requires_emulation
def test_unsharded_operand_first_matches_unsharded(launched):
    """Operand order does not matter: the sharded operand need not come first."""
    n = num_shards()
    torch.manual_seed(6)
    a_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    bias_cpu = torch.randn(64, dtype=torch.float16)
    a, bias = _sharded(a_cpu, 0, n), bias_cpu.to("spyre")
    sub = torch.compile(lambda b, x: b - x, dynamic=False)

    c = sub(bias, a)

    assert torch.spyre.is_sharded(c)
    _assert_mixed_kernel(launched, n, sharded_inputs=1, plain_inputs=1)
    assert torch.equal(c.cpu(), sub(bias, a_cpu.to("spyre")).cpu())


@requires_emulation
def test_sharded_plus_full_size_unified_tensor_matches_unsharded(launched):
    """A unified tensor of the op's own shape is a replica too: core c reads
    the rows of it that line up with its shard."""
    n = num_shards()
    torch.manual_seed(7)
    a_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    b_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    a, b = _sharded(a_cpu, 0, n), b_cpu.to("spyre")
    add = torch.compile(lambda x, y: x + y, dynamic=False)

    c = add(a, b)

    assert torch.spyre.is_sharded(c)
    _assert_mixed_kernel(launched, n, sharded_inputs=1, plain_inputs=1)
    assert torch.equal(c.cpu(), add(a_cpu.to("spyre"), b).cpu())


# ---------------------------------------------------------------------------
# Sharded broadcast operands (issue #5821): both operands sharded on the same
# dim, the smaller one broadcasting to the op's shape along a non-shard dim.
# Each core's shard broadcasts locally, so no data crosses chunks and the
# result keeps the placement.
# ---------------------------------------------------------------------------

# name -> (shard dim, op shape, broadcast operand shape), as functions of the
# shard count. The operand's shard dim extent equals the op's; its 1-dim is a
# non-shard dim (a [T, 1] column operand's rows are padded to whole sticks by
# the device layout, so its shards stay chunk-addressable).
_BROADCAST_CASES = {
    "col_shard0": (0, lambda n: (4 * n, 64), lambda n: (4 * n, 1)),
    "row_shard1": (1, lambda n: (2, 64 * n), lambda n: (1, 64 * n)),
    "rank3_mid_shard1": (1, lambda n: (3, 4 * n, 64), lambda n: (3, 4 * n, 1)),
}


@requires_emulation
@pytest.mark.parametrize("case", list(_BROADCAST_CASES))
def test_compiled_add_with_sharded_broadcast_operand(launched, case):
    """x + y with both operands sharded on the same dim and y broadcasting
    along a non-shard dim compiles to one non-unified kernel, bit-exact."""
    dim, shape_of, operand_shape_of = _BROADCAST_CASES[case]
    n = num_shards()
    torch.manual_seed(11)
    a_cpu = torch.randn(*shape_of(n), dtype=torch.float16)
    b_cpu = torch.randn(*operand_shape_of(n), dtype=torch.float16)
    a, b = _sharded(a_cpu, dim, n), _sharded(b_cpu, dim, n)
    add = torch.compile(lambda x, y: x + y, dynamic=False)

    c = add(a, b)

    # Both operands and the result are chunk-addressed: one shard address
    # per core for each of the three tensors.
    _assert_one_non_unified_kernel(launched, n)
    assert torch.spyre.is_sharded(c)
    info = torch.spyre.sharding_info(c)
    assert info.placement == Shard(dim) and info.num_shards == n
    expected = (a_cpu.to("spyre") + b_cpu.to("spyre")).cpu()
    assert torch.equal(c.cpu(), expected)
    # The operands are only read.
    assert torch.equal(a.cpu(), a_cpu.to("spyre").cpu())
    assert torch.equal(b.cpu(), b_cpu.to("spyre").cpu())


@requires_emulation
def test_eager_add_with_sharded_broadcast_operand():
    """The eager path also broadcasts a same-placement sharded operand
    locally (no torch.compile)."""
    n = num_shards()
    torch.manual_seed(12)
    a_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    b_cpu = torch.randn(4 * n, 1, dtype=torch.float16)
    a, b = _sharded(a_cpu, 0, n), _sharded(b_cpu, 0, n)

    c = a + b

    assert torch.spyre.is_sharded(c)
    assert torch.spyre.sharding_info(c).placement == Shard(0)
    expected = (a_cpu.to("spyre") + b_cpu.to("spyre")).cpu()
    assert torch.equal(c.cpu(), expected)


@requires_emulation
def test_chained_compiled_adds_with_broadcast_operand(launched):
    """A broadcast sharded operand feeds two ops in one graph: the
    intermediate keeps the placement, so both ops are pinned to the shard
    split and the whole chain is one kernel."""
    n = num_shards()
    torch.manual_seed(13)
    a_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    b_cpu = torch.randn(4 * n, 1, dtype=torch.float16)
    a, b = _sharded(a_cpu, 0, n), _sharded(b_cpu, 0, n)

    def fn(x, y):
        return (x + y) * y

    c = torch.compile(fn, dynamic=False)(a, b)

    assert len(launched) == 1, [d for d, _ in launched]
    assert torch.spyre.is_sharded(c)
    expected = fn(a_cpu.to("spyre"), b_cpu.to("spyre")).cpu()
    assert torch.equal(c.cpu(), expected)


@requires_emulation
@expects_raise
def test_sharded_broadcast_across_two_placements_fails_at_compile():
    """A broadcast whose operands are sharded on two different dims needs
    data movement between placements (the probe case from issue #5821's
    scope split): it fails closed at compile.

    The other broadcast rejections are not reachable end-to-end from real
    tensors: to_sharded refuses to shard a dim of extent 1 (a [1, 64]
    Shard(0) operand, the broadcast-along-the-shard-dim shape, cannot be
    created), and an operand whose shard dim extent merely differs from the
    op's is not broadcastable, so Dynamo rejects it first. Their guards are
    unit-tested below on the planner helper directly.
    """
    n = num_shards()
    torch.manual_seed(14)
    a_cpu = torch.randn(4 * n, 1, dtype=torch.float16)
    b_cpu = torch.randn(1, 64, dtype=torch.float16)
    a, b = _sharded(a_cpu, 0, n), _sharded(b_cpu, 1, n)

    with pytest.raises(RuntimeError, match="cannot combine operands sharded"):
        torch.compile(lambda x, y: x + y, dynamic=False)(a, b)


# ---------------------------------------------------------------------------
# Unit-dim views inside the compiled function (#5817): an unsqueeze or squeeze
# of an interior non-shard dim of a sharded graph input. The input stays a
# base tensor; the view lives only in the op's read index, which is the
# input's own walk with size-1 dims in between, and an interior size-1 dim
# leaves the default device layout's byte order unchanged. The result is
# sharded on the op dim the input's shard dim lands on.
# ---------------------------------------------------------------------------

# name -> (input shard dim, input shape, fn, result shard dim), shapes as
# functions of the shard count.
_UNIT_DIM_VIEW_CASES = {
    "unsqueeze1_shard0": (
        0,
        lambda n: (4 * n, 128),
        lambda x, y: x.unsqueeze(1) + y.unsqueeze(1),
        0,
    ),
    "squeeze1_shard0": (
        0,
        lambda n: (4 * n, 1, 128),
        lambda x, y: x.squeeze(1) + y.squeeze(1),
        0,
    ),
    # The shard dim moves: Shard(1) of [4, 4n, 128] lands on dim 2.
    "rank3_unsqueeze1_shard1": (
        1,
        lambda n: (4, 4 * n, 128),
        lambda x, y: x.unsqueeze(1) + y.unsqueeze(1),
        2,
    ),
    "rank3_unsqueeze2_shard0": (
        0,
        lambda n: (4 * n, 4, 128),
        lambda x, y: x.unsqueeze(2) * y.unsqueeze(2),
        0,
    ),
}


@requires_emulation
@pytest.mark.parametrize("case", list(_UNIT_DIM_VIEW_CASES))
def test_compiled_op_over_unit_dim_views_of_sharded(launched, case):
    """An in-graph unsqueeze/squeeze of a non-shard dim of sharded inputs
    compiles to one non-unified kernel, bit-exact, with the result sharded
    on the remapped dim."""
    dim, shape_of, fn, out_dim = _UNIT_DIM_VIEW_CASES[case]
    n = num_shards()
    torch.manual_seed(15)
    a_cpu = torch.randn(*shape_of(n), dtype=torch.float16)
    b_cpu = torch.randn(*shape_of(n), dtype=torch.float16)
    a, b = _sharded(a_cpu, dim, n), _sharded(b_cpu, dim, n)

    c = torch.compile(fn, dynamic=False)(a, b)

    _assert_one_non_unified_kernel(launched, n)
    assert torch.spyre.is_sharded(c)
    info = torch.spyre.sharding_info(c)
    assert info.placement == Shard(out_dim) and info.num_shards == n
    expected = fn(a_cpu.to("spyre"), b_cpu.to("spyre")).cpu()
    assert c.shape == expected.shape
    assert torch.equal(c.cpu(), expected)
    # The inputs are only read.
    assert torch.equal(a.cpu(), a_cpu.to("spyre").cpu())
    assert torch.equal(b.cpu(), b_cpu.to("spyre").cpu())


@requires_emulation
def test_unit_dim_view_result_feeds_a_second_op(launched):
    """The remapped result is a sharded intermediate like any other: a
    second op over it (Shard(2)) and an unsqueezed input (Shard(1), landing
    on op dim 2) agrees on one placement and stays one kernel."""
    n = num_shards()
    torch.manual_seed(16)
    a_cpu = torch.randn(4, 4 * n, 128, dtype=torch.float16)
    b_cpu = torch.randn(4, 4 * n, 128, dtype=torch.float16)
    a, b = _sharded(a_cpu, 1, n), _sharded(b_cpu, 1, n)

    def fn(x, y):
        return (x.unsqueeze(1) + y.unsqueeze(1)) * y.unsqueeze(1)

    c = torch.compile(fn, dynamic=False)(a, b)

    assert len(launched) == 1, [d for d, _ in launched]
    assert torch.spyre.sharding_info(c).placement == Shard(2)
    assert torch.equal(c.cpu(), fn(a_cpu.to("spyre"), b_cpu.to("spyre")).cpu())


@requires_emulation
@expects_raise
@pytest.mark.parametrize(
    "fn",
    [
        lambda x, y: x.unsqueeze(0) + y.unsqueeze(0),
        lambda x, y: x.unsqueeze(-1) + y.unsqueeze(-1),
    ],
    ids=["leading", "after_stick_dim"],
)
def test_unit_dim_view_that_changes_the_layout_fails_at_compile(fn):
    """A leading size-1 dim, or one after the stick dim, changes the default
    device layout's dim order: each shard would need a relayout. It fails
    closed at compile with the reason."""
    n = num_shards()
    torch.manual_seed(19)
    a_cpu = torch.randn(4 * n, 128, dtype=torch.float16)
    b_cpu = torch.randn(4 * n, 128, dtype=torch.float16)
    a, b = _sharded(a_cpu, 0, n), _sharded(b_cpu, 0, n)

    with pytest.raises(RuntimeError, match="changes the device layout"):
        torch.compile(fn, dynamic=False)(a, b)


@requires_emulation
@pytest.mark.parametrize(
    "operand_shape,op_shape",
    [
        (lambda n: (4 * n, 1), lambda n: (4 * n, 128)),
        (lambda n: (4 * n, 1, 64), lambda n: (4 * n, 4, 64)),
    ],
    ids=["col_vs_two_sticks", "rank3_mid"],
)
def test_compiled_add_with_broadcast_operand_first(launched, operand_shape, op_shape):
    """The result's per-shard size is its own, not the first sharded
    operand's. With the broadcast operand read first, its shards are smaller
    than the result's (512 B against 1024 B and 2048 B at 8 shards); the
    result used to get the operand's size, and the launch rejected the
    mismatch ("... shards of 1024 bytes, but the kernel was compiled for ...
    shards of 512 bytes")."""
    n = num_shards()
    torch.manual_seed(17)
    a_cpu = torch.randn(*op_shape(n), dtype=torch.float16)
    b_cpu = torch.randn(*operand_shape(n), dtype=torch.float16)
    a, b = _sharded(a_cpu, 0, n), _sharded(b_cpu, 0, n)

    c = torch.compile(lambda y, x: y + x, dynamic=False)(b, a)

    _assert_one_non_unified_kernel(launched, n)
    assert torch.equal(c.cpu(), (b_cpu.to("spyre") + a_cpu.to("spyre")).cpu())


@requires_emulation
@expects_raise
def test_unit_dim_view_broadcast_along_a_missing_dim_fails_at_compile():
    """An unsqueezed sharded operand that then broadcasts along the new dim
    (extent > 1) is not a unit-dim view of the op's shape: it fails closed."""
    n = num_shards()
    torch.manual_seed(18)
    a_cpu = torch.randn(4 * n, 128, dtype=torch.float16)
    b_cpu = torch.randn(4 * n, 4, 128, dtype=torch.float16)
    a, b = _sharded(a_cpu, 0, n), _sharded(b_cpu, 0, n)

    with pytest.raises(RuntimeError, match="differ from it only by size-1 dims"):
        torch.compile(lambda x, y: x.unsqueeze(1) + y, dynamic=False)(a, b)


# Box views inside the compiled function (#5817): an in-graph slice of a
# sharded input on non-shard dims, in whole sticks of the last dim. Each core
# reads its part of the box from its own chunk, starting at the box's offset
# into the shard's layout (sharded_hbm.shard_box_offset_bytes). The cases put
# the sliced dim inside and outside the shard dim in device order: outside it,
# the shard's offset differs from the global layout's.
_BOX_VIEW_CASES = {
    "one_stick": (lambda n: (2 * n, 256), 0, lambda t: t[:, 64:128]),
    "leading_sticks": (lambda n: (2 * n, 256), 0, lambda t: t[:, :128]),
    "trailing_sticks": (lambda n: (2 * n, 256), 0, lambda t: t[:, 128:]),
    # Tall: 32 rows per core, so the offset's rows-per-shard factor shows.
    "tall": (lambda n: (32 * n, 128), 0, lambda t: t[:, 64:]),
    "rows_of_shard_1": (lambda n: (4, 64 * n), 1, lambda t: t[1:3]),
    "middle_dim": (lambda n: (2 * n, 4, 128), 0, lambda t: t[:, 1:3]),
    "one_of_middle_dim": (lambda n: (2 * n, 4, 128), 0, lambda t: t[:, 2:3]),
    "outer_dim_shard_1": (lambda n: (4, 2 * n, 128), 1, lambda t: t[1:3]),
    # A size-1 dim gives the shard's layout a stride-0 device axis.
    "size_one_dim": (lambda n: (2 * n, 1, 256), 0, lambda t: t[:, :, 64:128]),
}


@requires_emulation
@pytest.mark.parametrize("case", list(_BOX_VIEW_CASES))
def test_compiled_add_over_box_views_of_sharded(launched, case):
    """The box of each sharded operand is read from each core's own chunk at
    the box's offset, and the result is a sharded tensor of the box's shape.
    Before, the planner rejected these; admitting them without the offset
    read every core's box from the start of its shard (wrong values, no
    error)."""
    shape, dim, view = _BOX_VIEW_CASES[case]
    n = num_shards()
    torch.manual_seed(23)
    a_cpu = torch.randn(*shape(n), dtype=torch.float16)
    b_cpu = torch.randn(*shape(n), dtype=torch.float16)
    a, b = _sharded(a_cpu, dim, n), _sharded(b_cpu, dim, n)

    c = torch.compile(lambda x, y: view(x) + view(y), dynamic=False)(a, b)

    _assert_one_non_unified_kernel(launched, n)
    assert torch.spyre.is_sharded(c)
    expected = (view(a_cpu.to("spyre")) + view(b_cpu.to("spyre"))).cpu()
    assert torch.equal(c.cpu(), expected)


@requires_emulation
def test_compiled_add_of_box_view_and_whole_operand(launched):
    """A box read and a whole-operand read of the box's shape in one op: the
    two operands start at different offsets into their chunks."""
    n = num_shards()
    torch.manual_seed(24)
    a_cpu = torch.randn(2 * n, 256, dtype=torch.float16)
    b_cpu = torch.randn(2 * n, 64, dtype=torch.float16)
    a, b = _sharded(a_cpu, 0, n), _sharded(b_cpu, 0, n)

    c = torch.compile(lambda x, y: x[:, 128:192] + y, dynamic=False)(a, b)

    _assert_one_non_unified_kernel(launched, n)
    expected = (a_cpu.to("spyre")[:, 128:192] + b_cpu.to("spyre")).cpu()
    assert torch.equal(c.cpu(), expected)


@requires_emulation
def test_box_views_in_a_later_sdsc_of_the_bundle(launched):
    """Box reads in the second SDSC of a bundle are derived from the right
    shard addresses. The derived symbol's base index is global across the
    bundle's SDSCs (symbol_id_offset included); one relative to the SDSC
    would point the second op's box reads at the first op's symbols. y is
    read at two box offsets, one in each SDSC."""
    n = num_shards()
    torch.manual_seed(26)
    a_cpu = torch.randn(2 * n, 256, dtype=torch.float16)
    b_cpu = torch.randn(2 * n, 256, dtype=torch.float16)
    a, b = _sharded(a_cpu, 0, n), _sharded(b_cpu, 0, n)

    def fn(x, y):
        return (x[:, 64:128] + y[:, 64:128]) * y[:, 128:192]

    c = torch.compile(fn, dynamic=False)(a, b)

    # One launch, more than one SDSC: the mul is not the bundle's first.
    assert len(launched) == 1, [d for d, _ in launched]
    code_dir, _ = launched[0]
    assert len(glob.glob(os.path.join(code_dir, "sdsc_*.json"))) > 1
    with open(os.path.join(code_dir, "bundle.mlir")) as f:
        bundle = f.read()
    # Each box read is an arith.addi of a box offset on a shard parameter.
    offsets: dict[tuple[int, int], set[int]] = {}
    for arg, core, off in re.findall(
        r"%arg_(\d+)_shard_(\d+)_core_(\d+) = arith\.addi %arg_\1_shard_\2, ",
        bundle,
    ):
        offsets.setdefault((int(arg), int(core)), set()).add(int(off))
    # x is read at one box offset, y at two (one per SDSC), on every core.
    # The output is not a box, so it has no derived read.
    per_arg: dict[int, list[set[int]]] = {}
    for (arg, _core), offs in sorted(offsets.items()):
        per_arg.setdefault(arg, []).append(offs)
    assert sorted(len(cores) for cores in per_arg.values()) == [n, n]
    assert sorted(len(cores[0]) for cores in per_arg.values()) == [1, 2]
    for cores in per_arg.values():
        assert all(offs == cores[0] for offs in cores)
    # No derived symbol fell through to a bare placeholder constant.
    assert not re.search(r"%sym_\d+ = arith\.constant", bundle)
    assert torch.spyre.is_sharded(c)
    expected = fn(a_cpu.to("spyre"), b_cpu.to("spyre")).cpu()
    assert torch.equal(c.cpu(), expected)


@requires_emulation
@expects_raise
@pytest.mark.parametrize(
    "view,match",
    [
        # Half a stick on each side: each stick would need repacking.
        (lambda t: t[:, 32:96], "cuts its 64-element sticks"),
        # A slice of the shard dim (3n of 4n rows, so the shard dim still
        # divides evenly): core c's rows of the box sit in other cores'
        # chunks.
        (lambda t: t[t.shape[0] // 4 :], "only on non-shard dims"),
    ],
    ids=["cuts_sticks", "shard_dim"],
)
def test_box_view_of_sharded_that_is_not_chunk_local_fails_at_compile(view, match):
    n = num_shards()
    torch.manual_seed(25)
    a_cpu = torch.randn(4 * n, 256, dtype=torch.float16)
    b_cpu = torch.randn(4 * n, 256, dtype=torch.float16)
    a, b = _sharded(a_cpu, 0, n), _sharded(b_cpu, 0, n)

    with pytest.raises(RuntimeError, match=match):
        torch.compile(lambda x, y: view(x) + view(y), dynamic=False)(a, b)


@requires_emulation
def test_chained_compiled_adds(launched):
    """A compiled sharded output feeds a second compiled call.

    The output of a non-unified kernel is allocated by the wrapper
    (_spyre_empty_sharded), not by to_sharded; if its storage differed in
    anything the planner or launch binding keys on, the second call is where
    it would show.
    """
    n = num_shards()
    torch.manual_seed(2)
    a_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    b_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    a, b = _sharded(a_cpu, 0, n), _sharded(b_cpu, 0, n)
    add = torch.compile(lambda x, y: x + y, dynamic=False)

    c = add(a, b)
    _assert_one_non_unified_kernel(launched, n)
    launched.clear()
    d = add(c, b)
    _assert_one_non_unified_kernel(launched, n)
    assert torch.spyre.is_sharded(d)
    expected = (a_cpu.to("spyre") + b_cpu.to("spyre")).cpu()
    expected_d = (a_cpu.to("spyre") + b_cpu.to("spyre") + b_cpu.to("spyre")).cpu()
    assert torch.equal(c.cpu(), expected)
    assert torch.equal(d.cpu(), expected_d)


def _sdsc_tensors(code_dir: str) -> list[list[tuple[str, bool]]]:
    """Each SDSC's tensors in a launched bundle: (storage, chunk-addressed).

    Storage is the allocation suffix in the SDSC: ``hbm`` (a kernel argument
    or the HBM pool) or ``lx``.
    """
    result = []
    for i in range(len(glob.glob(os.path.join(code_dir, "sdsc_*.json")))):
        with open(os.path.join(code_dir, f"sdsc_{i}.json")) as f:
            sdsc = json.load(f)
        op = sdsc[next(iter(sdsc))]
        dsc = op["dscs_"][0][next(iter(op["dscs_"][0]))]
        result.append(
            [
                (t["name_"].rsplit("_", 1)[1], t.get("nonUnifiedAllocInHBM_") is True)
                for t in dsc["scheduleTree_"]
                if t["nodeType_"] == "allocate"
            ]
        )
    return result


# Where the intermediate of a sharded chain lives:
# storage -> (lx_planning, hbm_pool_planning, shard tensors in the launch).
_INTERMEDIATE_STORAGE = {
    # In the bundle's HBM pool: unified storage; x, y and the output are shards.
    "hbm_pool": (False, True, 3),
    # In LX: unified storage; x, y and the output are shards.
    "lx": (True, True, 3),
    # Neither: allocated sharded by the wrapper, a fourth shard argument.
    "wrapper": (False, False, 4),
}


@requires_emulation
@pytest.mark.parametrize("storage", sorted(_INTERMEDIATE_STORAGE))
def test_sharded_intermediate_compiles_as_one_graph(launched, storage):
    """(x + y) * y on Shard(0) tensors is one graph and one kernel.

    In the HBM pool or LX, the intermediate x + y is unified storage, so only
    the graph inputs and output are chunk-addressed (nonUnifiedAllocInHBM_):
    the launch resolves shard addresses for x, y and the output, and nothing
    else. With both planners off, the wrapper allocates it sharded, and it is
    a chunk-addressed kernel argument too.
    """
    from torch_spyre._C import SymbolicArgKind

    lx_planning, hbm_pool_planning, shard_tensors = _INTERMEDIATE_STORAGE[storage]
    n = num_shards()
    torch.manual_seed(0)
    a_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    b_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    a, b = _sharded(a_cpu, 0, n), _sharded(b_cpu, 0, n)

    def fn(x, y):
        return (x + y) * y

    with spyre_config.patch(
        lx_planning=lx_planning, hbm_pool_planning=hbm_pool_planning
    ):
        c = torch.compile(fn, dynamic=False)(a, b)

    # One launch: the whole chain ran as one compiled kernel.
    assert len(launched) == 1, [d for d, _ in launched]
    code_dir, symbolic_args = launched[0]
    # The shard tensors are kernel args 0..k-1, one shard address per core.
    assert [(arg.kind, arg.tensor_id, arg.dim_index) for arg in symbolic_args] == [
        (SymbolicArgKind.kShardAddress, t, core)
        for t in range(shard_tensors)
        for core in range(n)
    ]
    # Every tensor that is not a shard is where this storage mode puts it, so
    # the lx case cannot silently test the pool again.
    unified = [
        where for s in _sdsc_tensors(code_dir) for where, chunk in s if not chunk
    ]
    if storage == "wrapper":
        assert unified == []
    else:
        assert unified and set(unified) == {"lx" if storage == "lx" else "hbm"}
    assert torch.spyre.is_sharded(c)
    expected = fn(a_cpu.to("spyre"), b_cpu.to("spyre")).cpu()
    assert torch.equal(c.cpu(), expected)


@requires_emulation
@pytest.mark.parametrize("lx_planning", [False, True], ids=["hbm_pool", "lx"])
def test_sharded_intermediate_with_an_unsharded_operand(launched, lx_planning):
    """(x + bias) * 2 with x sharded and bias an ordinary device tensor.

    The bias is an unsharded read-only replica that every core reads whole
    (a row bias on a Shard(0) activation). The intermediate x + bias keeps
    x's placement, so both ops are pinned to the shard split, and stays in
    the bundle (the HBM pool, or LX in the lx case) as unified storage. The
    second op scales it by a scalar constant: one kernel, sharded result.
    """
    n = num_shards()
    torch.manual_seed(0)
    x_cpu = torch.randn(8 * n, 64, dtype=torch.float16)
    bias_cpu = torch.randn(64, dtype=torch.float16)
    x = _sharded(x_cpu, 0, n)

    def fn(x, bias):
        return (x + bias) * 2

    with spyre_config.patch(lx_planning=lx_planning):
        c = torch.compile(fn, dynamic=False)(x, bias_cpu.to("spyre"))

    assert len(launched) == 1, [d for d, _ in launched]
    # The lx case keeps x + bias in LX, so it does not test the pool again.
    uses_lx = any(
        where == "lx" for s in _sdsc_tensors(launched[0][0]) for where, _ in s
    )
    assert uses_lx == lx_planning
    assert torch.spyre.is_sharded(c)
    expected = fn(x_cpu.to("spyre"), bias_cpu.to("spyre")).cpu()
    assert torch.equal(c.cpu(), expected)


@requires_emulation
@pytest.mark.parametrize("dim", [0, 1])
def test_each_core_writes_only_its_own_shard(launched, dim):
    n = num_shards()
    # Every shard of a and of b gets distinct values (integers < 512, so the
    # sums are exact in the device fp16 format): a core reading or writing
    # another shard's chunk, of any operand, puts values in the wrong place.
    # Two calls with different b rule out stale chunk contents matching.
    shape = (4 * n, 64) if dim == 0 else (2, 64 * n)
    pos = torch.arange(shape[0] * shape[1]).view(shape)
    shard_id = pos // (pos.numel() // n) if dim == 0 else pos % shape[1] // 64
    within = pos % 64
    a_cpu = (shard_id * 16 + within % 16).to(torch.float16)
    a = _sharded(a_cpu, dim, n)
    add = torch.compile(lambda x, y: x + y, dynamic=False)

    for bias in (0, 1):
        launched.clear()
        b_cpu = (2 * shard_id + bias).to(torch.float16)
        b = _sharded(b_cpu, dim, n)
        c = add(a, b)
        _assert_one_non_unified_kernel(launched, n)
        assert torch.equal(c.cpu(), a_cpu + b_cpu)
        assert torch.equal(a.cpu(), a_cpu)
        assert torch.equal(b.cpu(), b_cpu)


@requires_emulation
def test_unsharded_and_sharded_inputs_never_share_a_kernel(launched):
    """Sharding is part of the guards and the FX cache key (L11).

    The unsharded inputs are given the sharded tensors' (shard-local) device
    layout, so shape, dtype, layout and offset all match and only the
    sharding tells the two calls apart. Without the sharding key the second
    call reuses the unified kernel on sharded storage.
    """
    n = num_shards()
    torch.manual_seed(1)
    a_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    b_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    a, b = _sharded(a_cpu, 0, n), _sharded(b_cpu, 0, n)
    layout = a.device_tensor_layout()
    plain_a = a_cpu.to("spyre", device_layout=layout)
    plain_b = b_cpu.to("spyre", device_layout=layout)
    assert plain_a.device_tensor_layout() == layout
    add = torch.compile(lambda x, y: x + y, dynamic=False)

    expected = (a_cpu.to("spyre") + b_cpu.to("spyre")).cpu()

    launched.clear()
    add(plain_a, plain_b)  # unified kernel; its values are not checked
    assert len(launched) == 1
    unified_dir = launched[0][0]
    assert _kernel_summary(unified_dir)[1][0].get("nonUnifiedAllocInHBM_") is None

    launched.clear()
    c = add(a, b)
    _assert_one_non_unified_kernel(launched, n)
    assert torch.equal(c.cpu(), expected)

    # And back again: after the non-unified compile, the unsharded inputs
    # must still get the unified kernel. (Values are not checked: plain_a
    # deliberately carries the shard-local layout, which does not describe
    # its (global) shape.)
    launched.clear()
    add(plain_a, plain_b)
    assert len(launched) == 1
    assert _kernel_summary(launched[0][0])[1][0].get("nonUnifiedAllocInHBM_") is None


@requires_emulation
@pytest.mark.parametrize(
    "shape_per_shard, dim",
    [
        # Last-dim shards that are not whole sticks (32 of 64 fp16 elements).
        # A real limit: a stick cannot be split between chunks.
        ((32, 32), 1),
    ],
)
@expects_raise
def test_unsupported_shardings_fail_at_compile(shape_per_shard, dim):
    n = num_shards()
    shape = list(shape_per_shard)
    shape[dim] *= n
    torch.manual_seed(0)
    a = _sharded(torch.randn(*shape, dtype=torch.float16), dim, n)

    with pytest.raises(RuntimeError, match=_STRIDE_REJECTION):
        torch.compile(lambda x, y: x + y, dynamic=False)(a, a)


# ---------------------------------------------------------------------------
# verify_non_unified_split: the committed work split must be the shard dim.
#
# Pure-python unit tests on the codegen guard (no device needed). The guard
# checks the committed division against each sharded arg's recorded shard
# dim (TensorArg.non_unified_shard_dim); the earlier stride-distance
# arithmetic only held when the shard dim was the innermost non-stick
# device dim, so it was replaced by the dim-identity check these tests
# pin. The e2e behavior (a re-divided op is rejected at compile) is covered
# by the tests above through the full pipeline.
# ---------------------------------------------------------------------------


def _split_spec(num_cores=8):
    """An SDSCSpec whose work division splits ``mb`` 8 ways, core c -> c."""

    from torch_spyre._inductor.codegen.superdsc import SDSCSpec
    from torch_spyre._C import DataFormats

    core_id = sympy.Symbol("core_id")
    return SDSCSpec(
        opfunc="add",
        execution_unit="sfp",
        data_format=DataFormats.SEN169_FP16,
        num_inputs=2,
        iteration_space={sympy.Symbol("mb"): 32, sympy.Symbol("out"): 128},
        num_cores=num_cores,
        work_slices={sympy.Symbol("mb"): num_cores, sympy.Symbol("out"): 1},
        core_id_to_work_slice={
            sympy.Symbol("mb"): sympy.Mod(core_id, num_cores),
            sympy.Symbol("out"): sympy.Integer(0),
        },
        padding={},
        layouts={},
        args=[],
        constants={},
        coordinate_masking={},
    )


def _shard_arg(shard_dim, arg_index=0, indexed=("mb",)):
    from torch_spyre._inductor.codegen.superdsc import SDSCArgs

    # ``scales`` says which dims the arg indexes in the emitted SDSC; a
    # tiling pass that split the shard dim into sub-dims would leave the
    # split dim out and the guard must fail closed (defence in depth).
    return SDSCArgs(
        layout="OUTPUT",
        dim_order=[],
        data_format=None,
        scales={sympy.Symbol(d): 1 for d in indexed},
        strides={},
        offsets={},
        max_dim_sizes={},
        allocation={},
        start_address=0,
        backGap={},
        arg_index=arg_index,
        non_unified_shard_bytes=1024,
        non_unified_shard_dim=shard_dim,
    )


def test_verify_non_unified_split_passes_on_the_shard_dim():
    from torch_spyre._inductor.sharded_hbm import verify_non_unified_split

    verify_non_unified_split(_split_spec(), [_shard_arg(sympy.Symbol("mb"))])


def test_verify_non_unified_split_rejects_a_split_on_another_dim():
    from torch_spyre._inductor.sharded_hbm import verify_non_unified_split
    from torch_spyre._inductor.errors import Unsupported

    # A later pass re-divided the op on ``out`` while the tensors are
    # sharded on ``mb``: each core's work slice would straddle shards.
    spec = _split_spec()
    spec.work_slices = {sympy.Symbol("mb"): 1, sympy.Symbol("out"): 8}
    spec.core_id_to_work_slice = {
        sympy.Symbol("mb"): sympy.Integer(0),
        sympy.Symbol("out"): sympy.Mod(sympy.Symbol("core_id"), 8),
    }
    with pytest.raises(Unsupported, match="shard dim"):
        verify_non_unified_split(
            spec, [_shard_arg(sympy.Symbol("mb"), indexed=("mb", "out"))]
        )


def test_verify_non_unified_split_passes_on_a_subcore_group():
    """A compound division (shard dim x within dim, product SENCORES) with
    every core mapped injectively to (shard, within) is admitted (#7159).
    """

    from torch_spyre._inductor.sharded_hbm import verify_non_unified_split

    n, group = 8, 4
    spec = _split_spec(num_cores=n * group)
    spec.work_slices = {sympy.Symbol("out"): n, sympy.Symbol("mb"): group}
    spec.core_id_to_work_slice = {
        # out-major composition: core c -> shard c // group, slice c % group.
        sympy.Symbol("out"): sympy.Symbol("core_id") // group,
        sympy.Symbol("mb"): sympy.Mod(sympy.Symbol("core_id"), group),
    }
    verify_non_unified_split(
        spec, [_shard_arg(sympy.Symbol("out"), indexed=("mb", "out"))]
    )


def test_verify_non_unified_split_rejects_a_group_that_underuses_cores():
    """The product of the splits must be exactly the core count: a division
    that leaves cores without work (or maps two cores to one slice) is
    rejected (#7159).
    """

    from torch_spyre._inductor.sharded_hbm import verify_non_unified_split
    from torch_spyre._inductor.errors import Unsupported

    spec = _split_spec(num_cores=32)
    spec.work_slices = {sympy.Symbol("mb"): 8, sympy.Symbol("out"): 2}
    spec.core_id_to_work_slice = {
        sympy.Symbol("mb"): sympy.Mod(sympy.Symbol("core_id"), 8),
        sympy.Symbol("out"): sympy.Mod(sympy.Symbol("core_id"), 2),
    }
    with pytest.raises(Unsupported, match="every core exactly once"):
        verify_non_unified_split(
            spec, [_shard_arg(sympy.Symbol("mb"), indexed=("mb", "out"))]
        )


def test_verify_non_unified_split_rejects_two_cores_on_one_slice():
    from torch_spyre._inductor.sharded_hbm import verify_non_unified_split
    from torch_spyre._inductor.errors import Unsupported

    spec = _split_spec(num_cores=32)
    spec.work_slices = {sympy.Symbol("out"): 8, sympy.Symbol("mb"): 4}
    # Two cores share slice (0, 0): their writes would overlap.
    spec.core_id_to_work_slice = {
        sympy.Symbol("out"): sympy.Mod(sympy.Symbol("core_id"), 8) // 2,
        sympy.Symbol("mb"): sympy.Mod(sympy.Symbol("core_id"), 4) // 2,
    }
    with pytest.raises(Unsupported, match="same work slice"):
        verify_non_unified_split(
            spec, [_shard_arg(sympy.Symbol("out"), indexed=("mb", "out"))]
        )


# ---------------------------------------------------------------------------
# _require_sharded_pointwise_read: the sharded-broadcast admission check
# (issue #5821). Pure-python unit tests (no device): the shapes the guards
# reject cannot be built end-to-end -- to_sharded refuses to shard a dim of
# extent 1 (so a broadcast along the shard dim cannot be created), and an
# operand whose shard-dim extent merely differs from the op's is not
# broadcastable, so Dynamo rejects it before the planner runs.
# ---------------------------------------------------------------------------


def _fake_graph(sizes: dict, dtype=torch.float16):
    """A GraphLowering stand-in whose buffers report fixed shapes."""
    from types import SimpleNamespace

    def get_buffer(name):
        if name not in sizes:
            return None
        return SimpleNamespace(
            get_size=lambda s=tuple(sizes[name]): list(s),
            get_dtype=lambda d=dtype: d,
        )

    return SimpleNamespace(get_buffer=get_buffer)


def test_pointwise_read_admits_a_column_broadcast():
    """A [T, 1] Shard(0) operand of a [T, 64] op is admitted: its index
    walks the write's shard symbol and its shard layout is whole sticks."""
    from torch._inductor.dependencies import MemoryDep
    from torch_spyre._inductor.sharded_hbm import (
        ShardedPlacement,
        _require_sharded_pointwise_read,
    )

    r, c = sympy.Symbol("r"), sympy.Symbol("c")
    dep = MemoryDep("y", r, (r, c), (32, 64))
    write = MemoryDep("out", 64 * r + c, (r, c), (32, 64))
    # Does not raise.
    _require_sharded_pointwise_read(
        _fake_graph({"y": (32, 1)}),
        "buf0",
        dep,
        write,
        [32, 64],
        ShardedPlacement(0, 8, 0),
        r,
    )


def test_pointwise_read_admits_a_box_view():
    """A [32, 64] box at column 64 of a [32, 256] Shard(0) operand (an
    in-graph ``x[:, 64:128]``) is admitted: its index is the operand's walk
    of the box plus the box's start."""
    from torch._inductor.dependencies import MemoryDep
    from torch_spyre._inductor.sharded_hbm import (
        ShardedPlacement,
        _box_pointwise_index,
        _require_sharded_pointwise_read,
    )

    r, c = sympy.Symbol("r"), sympy.Symbol("c")
    dep = MemoryDep("y", 256 * r + c + 64, (r, c), (32, 64))
    write = MemoryDep("out", 64 * r + c, (r, c), (32, 64))
    # Does not raise.
    _require_sharded_pointwise_read(
        _fake_graph({"y": (32, 256)}),
        "buf0",
        dep,
        write,
        [32, 64],
        ShardedPlacement(0, 8, 0),
        r,
    )
    assert _box_pointwise_index(
        "buf0", dep.index, dep.ranges, [32, 256], [32, 64], "read"
    ) == ({0: r, 1: c}, [0, 64])


@pytest.mark.parametrize(
    "size,shard_dim,index,want",
    [
        # [:, 64:128] of [16, 256] Shard(0): one stick of each core's 2 rows
        # (the global layout would give 1024 elements, 2048 bytes).
        ([16, 256], 0, "256*r + c + 64", 256),
        ([16, 256], 0, "256*r + c + 128", 512),
        # Tall: [:, 64:] of [256, 128] Shard(0) skips one stick of each
        # core's 32 rows (the global layout would give 16384 elements).
        ([256, 128], 0, "128*r + c + 64", 4096),
        # [1:3] of [4, 512] Shard(1): one row of each core's one stick.
        ([4, 512], 1, "512*r + c + 512", 128),
        # [:, 1:3] of [16, 4, 128] Shard(0).
        ([16, 4, 128], 0, "512*r + 128*m + c + 128", 512),
        # [1:3] of [4, 16, 128] Shard(1): the global layout would give 2048
        # elements, the shard's is 64.
        ([4, 16, 128], 1, "2048*r + 128*m + c + 2048", 128),
        # A size-1 dim gives the shard's layout a stride-0 device axis
        # (extent 1), which the mapping skips.
        ([16, 1, 256], 0, "256*r + c + 64", 256),
        ([1, 16, 256], 1, "256*m + c + 64", 128),
        ([8, 1, 4, 128], 0, "512*r + 128*m + c + 128", 256),
        # A whole-operand read has no offset.
        ([16, 256], 0, "256*r + c", 0),
    ],
    ids=[
        "stick",
        "two_sticks",
        "tall",
        "row_shard_1",
        "middle",
        "outer_shard_1",
        "size_one_dim",
        "size_one_shard_1",
        "size_one_middle",
        "whole",
    ],
)
def test_shard_box_offset_bytes_is_shard_local(size, shard_dim, index, want):
    from torch_spyre._inductor.sharded_hbm import (
        ShardedPlacement,
        shard_box_offset_bytes,
    )

    placement = ShardedPlacement(shard_dim, 8, 0)
    got = shard_box_offset_bytes(
        "buf0", size, torch.float16, placement, sympy.sympify(index)
    )
    assert got == want


@pytest.mark.parametrize(
    "index,match",
    [
        # Starts at row 2 of the shard dim: not in each core's own chunk.
        ("256*r + c + 512", "on shard dim 0"),
        # Starts half a stick in.
        ("256*r + c + 32", "inside a stick"),
    ],
    ids=["shard_dim", "inside_stick"],
)
def test_shard_box_offset_bytes_rejects_non_chunk_local_starts(index, match):
    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.sharded_hbm import (
        ShardedPlacement,
        shard_box_offset_bytes,
    )

    with pytest.raises(Unsupported, match=match):
        shard_box_offset_bytes(
            "buf0",
            [16, 256],
            torch.float16,
            ShardedPlacement(0, 8, 0),
            sympy.sympify(index),
        )


@pytest.mark.parametrize(
    "in_size,size,shard_dim,want",
    [
        ([32, 64], [32, 64], 0, 0),  # same rank: unchanged
        ([32, 64], [32, 1, 64], 0, 0),  # unsqueeze(1)
        ([32, 1, 64], [32, 64], 0, 0),  # squeeze(1)
        ([4, 32, 64], [4, 1, 32, 64], 1, 2),  # unsqueeze(1), Shard(1) moves
        ([4, 1, 32, 64], [4, 32, 64], 2, 1),  # squeeze(1), Shard(2) moves
    ],
)
def test_pointwise_shard_dim_follows_unit_dims(in_size, size, shard_dim, want):
    from torch_spyre._inductor.sharded_hbm import _pointwise_shard_dim

    got = _pointwise_shard_dim("buf0", "y", in_size, size, shard_dim, torch.float16)
    assert got == want


@pytest.mark.parametrize(
    "in_size,size,shard_dim,match",
    [
        # Broadcast along the new dim.
        ([32, 64], [32, 4, 64], 0, "differ from it only by size-1 dims"),
        # Lower rank, broadcast along dim 0.
        ([64], [32, 64], 0, "differ from it only by size-1 dims"),
        # Extents differ once unit dims go.
        ([32, 1], [32, 64, 1], 0, "differ from it only by size-1 dims"),
        # A leading size-1 dim reorders the default layout (rows of two or
        # more sticks; a one-stick row keeps its byte order either way).
        ([32, 128], [1, 32, 128], 0, "changes the device layout"),
        ([1, 32, 128], [32, 128], 1, "changes the device layout"),
        # So does one after the stick dim.
        ([32, 64], [32, 64, 1], 0, "changes the device layout"),
    ],
    ids=[
        "broadcast_new_dim",
        "lower_rank",
        "other_extent",
        "unsqueeze0",
        "squeeze0",
        "unsqueeze_last",
    ],
)
def test_pointwise_shard_dim_rejects_other_rank_changes(
    in_size, size, shard_dim, match
):
    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.sharded_hbm import _pointwise_shard_dim

    with pytest.raises(Unsupported, match=match):
        _pointwise_shard_dim("buf0", "y", in_size, size, shard_dim, torch.float16)


def test_pointwise_read_admits_an_unsqueezed_operand():
    """A [32, 64] Shard(0) operand of a [32, 1, 64] op (in-graph
    unsqueeze(1)) is admitted on op dim 0: its index is its own plain walk
    and its shard dim is the write's dim-0 symbol."""
    from torch._inductor.dependencies import MemoryDep
    from torch_spyre._inductor.sharded_hbm import (
        ShardedPlacement,
        _require_sharded_pointwise_read,
    )

    r, c = sympy.Symbol("r"), sympy.Symbol("c")
    dep = MemoryDep("y", 64 * r + c, (r, c), (32, 64))
    write = MemoryDep("out", 64 * r + c, (r, c), (32, 64))
    # Does not raise.
    _require_sharded_pointwise_read(
        _fake_graph({"y": (32, 64)}),
        "buf0",
        dep,
        write,
        [32, 1, 64],
        ShardedPlacement(0, 8, 0),
        r,
        0,
    )


def test_pointwise_read_rejects_an_operand_on_another_op_dim():
    """Operands that land on different op dims fail closed by name."""
    from torch._inductor.dependencies import MemoryDep
    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.sharded_hbm import (
        ShardedPlacement,
        _require_sharded_pointwise_read,
    )

    r, c = sympy.Symbol("r"), sympy.Symbol("c")
    dep = MemoryDep("y", 64 * r + c, (r, c), (32, 64))
    write = MemoryDep("out", 64 * r + c, (r, c), (32, 64))
    with pytest.raises(
        Unsupported, match="lands on op dim 0, but the op is sharded on 2"
    ):
        _require_sharded_pointwise_read(
            _fake_graph({"y": (32, 64)}),
            "buf0",
            dep,
            write,
            [32, 1, 64],
            ShardedPlacement(0, 8, 0),
            r,
            2,
        )


@pytest.mark.parametrize(
    "write_index,match",
    [
        # A padded copy: the write lands at an offset into its buffer.
        (sympy.Symbol("r") * 64 + sympy.Symbol("c") + 1, "relayout or reindexing"),
        # A flipped write: no symbol walks dim 0 at its own stride.
        (
            (31 - sympy.Symbol("r")) * 64 + sympy.Symbol("c"),
            "plain contiguous write",
        ),
    ],
    ids=["offset", "flipped"],
)
def test_pointwise_write_must_be_a_plain_walk(write_index, match):
    """The write-side half of the guard (`plan_sharded_hbm` applies
    `_plain_pointwise_index` to the write before any read is checked): a
    relayout target over sharded storage -- a padded or flipped copy -- is
    rejected by name, not admitted because its reads look plain. The old
    element-for-element check compared read and write indices, so a write
    reindexed consistently with a read could slip through; this pins the
    fix the read-side cases above do not cover."""
    from torch._inductor.dependencies import MemoryDep
    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.sharded_hbm import _plain_pointwise_index

    r, c = sympy.Symbol("r"), sympy.Symbol("c")
    write = MemoryDep("out", write_index, (r, c), (32, 64))
    with pytest.raises(Unsupported, match=match):
        # The same call plan_sharded_hbm makes for the write of a [32, 64]
        # pointwise op over sharded operands.
        _plain_pointwise_index("buf0", write.index, write.ranges, [32, 64], "write")


@pytest.mark.parametrize(
    "operand_shape,index,shard_sym,match",
    [
        # Broadcast along the shard dim: every core would need all of it.
        ((1, 64), sympy.Symbol("c"), sympy.Symbol("r"), "along the shard dim"),
        # Neither the op's shape nor a broadcast (a fake placement receipt:
        # not constructible via to_sharded, which requires equal shards).
        ((16, 64), None, sympy.Symbol("r"), "op's shape or broadcast to it"),
        # A lower-rank sharded operand: the missing dim would broadcast
        # along the op's dim 0, moving the shard dim relative to the op's.
        ((64,), sympy.Symbol("c"), sympy.Symbol("r"), "op's shape or broadcast to it"),
        # A flipped read: no symbol has dim 0's stride in it.
        (
            (32, 64),
            sympy.Symbol("c") - 64 * sympy.Symbol("r"),
            sympy.Symbol("r"),
            "plain contiguous read",
        ),
        # An offset read: right symbols and coefficients, wrong index.
        (
            (32, 1),
            sympy.Symbol("r") + 1,
            sympy.Symbol("r"),
            "relayout or reindexing",
        ),
        # An extra symbol no dim of the operand claims: the index is not
        # the plain walk the identified dims reconstruct.
        (
            (32, 1),
            sympy.Symbol("r") + 2 * sympy.Symbol("c"),
            sympy.Symbol("r"),
            "relayout or reindexing",
        ),
        # The shard dim identified on a symbol the split does not walk.
        ((32, 1), sympy.Symbol("r"), sympy.Symbol("c"), "walked by the pinned split"),
        # A box on the shard dim: rows of other cores' chunks.
        (
            (64, 64),
            64 * sympy.Symbol("r") + sympy.Symbol("c"),
            sympy.Symbol("r"),
            "only on non-shard dims",
        ),
        # A box that cuts sticks of the last dim.
        (
            (32, 256),
            256 * sympy.Symbol("r") + sympy.Symbol("c") + 32,
            sympy.Symbol("r"),
            "cuts its 64-element sticks",
        ),
        # A box that runs past the operand's end.
        (
            (32, 256),
            256 * sympy.Symbol("r") + sympy.Symbol("c") + 224,
            sympy.Symbol("r"),
            "relayout or reindexing",
        ),
    ],
    ids=[
        "shard_dim_broadcast",
        "shard_dim_extent",
        "lower_rank",
        "flipped",
        "offset",
        "extra_symbol",
        "wrong_split_symbol",
        "box_on_shard_dim",
        "box_cuts_sticks",
        "box_past_the_end",
    ],
)
def test_pointwise_read_rejects_unadmittable_reads(
    operand_shape, index, shard_sym, match
):
    from torch._inductor.dependencies import MemoryDep
    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.sharded_hbm import (
        ShardedPlacement,
        _require_sharded_pointwise_read,
    )

    r, c = sympy.Symbol("r"), sympy.Symbol("c")
    if index is None:
        # The shard-dim-extent case: the operand's own plain walk.
        index = 64 * r + c
    dep = MemoryDep("y", index, (r, c), (32, 64))
    write = MemoryDep("out", 64 * r + c, (r, c), (32, 64))
    with pytest.raises(Unsupported, match=match):
        _require_sharded_pointwise_read(
            _fake_graph({"y": operand_shape}),
            "buf0",
            dep,
            write,
            [32, 64],
            ShardedPlacement(0, 8, 0),
            shard_sym,
        )


def test_pointwise_read_rejects_a_stick_aligned_box_past_the_end():
    """A [32, 2, 128] box at row 3 of a [32, 4, 128] Shard(0) operand runs
    past dim 1's end (3 + 2 > 4). Its last dim is whole, so the stick check
    admits it and only _box_pointwise_index's bounds check rejects it (the
    box_past_the_end case above also cuts sticks)."""
    from torch._inductor.dependencies import MemoryDep
    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.sharded_hbm import (
        ShardedPlacement,
        _require_sharded_pointwise_read,
    )

    r, m, c = sympy.Symbol("r"), sympy.Symbol("m"), sympy.Symbol("c")
    dep = MemoryDep("y", 512 * r + 128 * m + c + 384, (r, m, c), (32, 2, 128))
    write = MemoryDep("out", 256 * r + 128 * m + c, (r, m, c), (32, 2, 128))
    with pytest.raises(Unsupported, match="relayout or reindexing"):
        _require_sharded_pointwise_read(
            _fake_graph({"y": (32, 4, 128)}),
            "buf0",
            dep,
            write,
            [32, 2, 128],
            ShardedPlacement(0, 8, 0),
            r,
        )


def test_verify_non_unified_split_rejects_an_arg_without_a_shard_dim():
    from torch_spyre._inductor.sharded_hbm import verify_non_unified_split
    from torch_spyre._inductor.errors import Unsupported

    # A sharded arg whose producer was not admitted by the sharded
    # planner carries no shard dim; the guard must fail closed.
    with pytest.raises(Unsupported, match="records no shard dim"):
        verify_non_unified_split(_split_spec(), [_shard_arg(None)])


def test_verify_non_unified_split_rejects_an_arg_that_does_not_index_the_split():
    from torch_spyre._inductor.sharded_hbm import verify_non_unified_split
    from torch_spyre._inductor.errors import Unsupported

    # Defence in depth: the symbol comparison alone would pass (the arg
    # records the shard dim), but the arg does not index the split dim in
    # the emitted SDSC -- e.g. a later tiling pass split the shard dim
    # into sub-dims. The guard must fail closed.

    with pytest.raises(Unsupported, match="does not index"):
        verify_non_unified_split(
            _split_spec(), [_shard_arg(sympy.Symbol("mb"), indexed=())]
        )


def test_non_unified_shard_dim_rejects_an_unmatched_shard_dim(monkeypatch):
    """The derivation fails closed when no iteration symbol matches the
    shard dim's stride and extent in the iteration space."""
    from types import SimpleNamespace

    from torch_spyre._inductor import spyre_kernel
    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.sharded_hbm import ShardedPlacement

    monkeypatch.setattr(
        spyre_kernel,
        "placement_of",
        lambda name: ShardedPlacement(
            shard_dim=1, num_shards=8, shard_device_bytes=128
        ),
    )
    # layout [4, 64]: shard dim 1 has stride 1 and extent 64, but no
    # iteration symbol has that coefficient and extent.
    with pytest.raises(Unsupported, match="cannot identify the shard dim"):
        spyre_kernel._non_unified_shard_dim(
            "arg0",
            # Any layout object carrying the tensor's logical size.
            SimpleNamespace(size=[4, 64]),
            {sympy.Symbol("mb"): 4},
            sympy.Symbol("mb") * 64 + sympy.Symbol("out"),
        )


def test_non_unified_shard_dim_rejects_an_ambiguous_shard_dim(monkeypatch):
    """Two symbols matching the shard dim's stride and extent means the
    identification is not unique; the derivation must fail closed."""
    from types import SimpleNamespace

    from torch_spyre._inductor import spyre_kernel
    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.sharded_hbm import ShardedPlacement

    monkeypatch.setattr(
        spyre_kernel,
        "placement_of",
        lambda name: ShardedPlacement(
            shard_dim=1, num_shards=8, shard_device_bytes=128
        ),
    )
    # Both s0 and s1 have coefficient 1 and extent 64 in the iteration
    # space, so the shard dim (stride 1, extent 64) matches twice.
    with pytest.raises(Unsupported, match="cannot identify the shard dim"):
        spyre_kernel._non_unified_shard_dim(
            "arg0",
            SimpleNamespace(size=[4, 64]),
            {sympy.Symbol("s0"): 64, sympy.Symbol("s1"): 64},
            sympy.Symbol("s0") + sympy.Symbol("s1"),
        )


@requires_emulation
@pytest.mark.parametrize(
    "fn, other, match",
    [
        # TODO: mixed placements need redistribution (#5820); positive once
        # that exists. The error names both placements.
        (
            lambda x, y: x + y,
            "shard1",
            r"sharded differently \(Shard\(0\).*and Shard\(1\)",
        ),
        # A shard-local reduction over the stick dim changes each shard's
        # device layout; cross-shard ones (including full reductions) are
        # covered positively in test_sharded_reduction.py.
        (
            lambda x, y: x.sum(-1) + y.sum(-1),
            "shard0",
            "reductions over the stick dim",
        ),
        # TODO: in-place writes into sharded storage.
        (lambda x, y: x.add_(y), "shard0", "in-place writes into sharded"),
    ],
)
@expects_raise
def test_unsupported_ops_fail_at_compile(fn, other, match):
    n = num_shards()
    torch.manual_seed(0)
    src = torch.randn(8 * n, 64, dtype=torch.float16)
    a = _sharded(src, 0, n)
    if other == "shard1":
        # 8n x 64n shards evenly on either dim.
        a = _sharded(torch.randn(8 * n, 64 * n, dtype=torch.float16), 0, n)
        b = _sharded(torch.randn(8 * n, 64 * n, dtype=torch.float16), 1, n)
    else:
        b = _sharded(src.clone(), 0, n)

    with pytest.raises(RuntimeError, match=match):
        torch.compile(fn, dynamic=False)(a, b)


def _write_back(b, c):
    b.copy_(c)
    return c


# Ways to write a sharded value into an unsharded tensor in place. Each one
# functionalizes to the sharded result (an intermediate) plus a MutationLayout
# op that writes it back into b's storage.
_SHARDED_WRITE_INTO_REPLICA = {
    "add_then_use": lambda b, a: (b.add_(a), b * 2)[1],
    "add_return_b": lambda b, a: (b.add_(a), b)[1],
    "add_no_return": lambda b, a: b.add_(a),
    "explicit_copy": lambda b, a: _write_back(b, b + a),
}


@requires_emulation
@expects_raise
@pytest.mark.parametrize("lx_planning", [False, True], ids=["hbm_pool", "lx"])
@pytest.mark.parametrize("variant", sorted(_SHARDED_WRITE_INTO_REPLICA))
def test_in_place_write_of_sharded_data_into_unsharded_fails(variant, lx_planning):
    """b.add_(x_sharded) with b an ordinary device tensor fails at compile.

    An unsharded operand is a read-only replica. Writing sharded data into
    one has no defined semantics yet, so the planner rejects the write-back,
    and b is left untouched.
    TODO: positive once writes into replicas are designed (#5820).
    """
    n = num_shards()
    torch.manual_seed(0)
    a = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)
    b_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    b = b_cpu.to("spyre")
    b_before = b.cpu()

    with spyre_config.patch(lx_planning=lx_planning):
        with pytest.raises(
            RuntimeError,
            match=r"in-place writes of sharded data into an unsharded tensor",
        ):
            torch.compile(_SHARDED_WRITE_INTO_REPLICA[variant], dynamic=False)(b, a)
    assert torch.equal(b.cpu(), b_before)


@requires_emulation
@expects_raise
@pytest.mark.parametrize(
    "view",
    [
        lambda t: t.view(-1),
        # A strided slice: not a block of the base. (Unit-step slices are
        # box views, accepted at construction; see the box-view tests below.)
        lambda t: t[::2],
        lambda t: t.t(),
        # Rank-increasing: the guard must reject on rank alone, before any
        # per-dimension comparison (which would read past the base's rank).
        lambda t: t.unsqueeze(0),
    ],
)
def test_views_of_sharded_inputs_fail(view):
    # A view keeps the base's shard layout, which no longer matches the
    # view's shape; chunk addressing would read permuted data. The native
    # view constructors reject every view that is not a block of the base
    # before it can reach a kernel.
    # TODO: positive once views of sharded tensors have a shard mapping.
    n = num_shards()
    torch.manual_seed(0)
    for cpu in (
        torch.randn(2 * n, 128, dtype=torch.float16),
        torch.randn(2 * n, 128, dtype=torch.float16),
    ):
        x = _sharded(cpu, 0, n)
        with pytest.raises(
            RuntimeError, match="views of sharded Spyre tensors are not supported"
        ):
            view(x)


@requires_emulation
@expects_raise
def test_as_strided_in_place_of_sharded_fails():
    # as_strided_ changes metadata in place, bypassing the view
    # constructors; an unguarded call leaves the shard table describing the
    # old shape and the next copy reads the wrong elements.
    n = num_shards()
    x = _sharded(torch.arange(4 * n, dtype=torch.float16), 0, n)

    with pytest.raises(
        RuntimeError, match="views of sharded Spyre tensors are not supported"
    ):
        x.as_strided_((2 * n,), (1,), 0)


@requires_emulation
def test_compiled_add_over_detached_views(launched):
    """Detached views of sharded inputs reach the compiled path unchanged.

    A detach is an identity view (same sizes, strides and storage offset),
    so it keeps the element-to-shard mapping and must stay accepted where
    non-identity views are rejected; the compiled kernel still binds core c
    to shard c and produces the right values. (Other identity views such as
    an explicit as_strided are still held back by the compile-time
    base-tensor check in sharded_hbm.py, which cannot see that the view is
    an identity one.)
    """
    n = num_shards()
    torch.manual_seed(0)
    a_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    b_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    a, b = _sharded(a_cpu, 0, n), _sharded(b_cpu, 0, n)

    c = torch.compile(lambda x, y: x + y, dynamic=False)(a.detach(), b.detach())
    _assert_one_non_unified_kernel(launched, n)

    assert torch.spyre.is_sharded(c)
    expected = (a_cpu.to("spyre") + b_cpu.to("spyre")).cpu()
    assert torch.equal(c.cpu(), expected)


@requires_emulation
@expects_raise
def test_contiguous_prefix_view_of_sharded_fails_at_compile():
    # The hole the copy-path guards could not see: a contiguous view from
    # storage offset zero passes every is_contiguous()/storage_offset()
    # check, yet a kernel binding core c to shard c would map view elements
    # onto the wrong shards. It is a box view (copied to the CPU correctly,
    # see test_box_view_of_sharded_copies_to_cpu), so it is built, but the
    # compiled path must still reject it.
    # TODO: positive once compiled ops accept box views.
    n = num_shards()
    x = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)
    prefix = x.narrow(0, 0, 2 * n)

    with pytest.raises(RuntimeError, match="no views, slices or reshapes"):
        torch.compile(lambda a, b: a + b, dynamic=False)(prefix, prefix)


@requires_emulation
def test_identity_views_of_sharded_keep_round_trip():
    # Identity views (detach, as_strided of the base tensor) reproduce the
    # base tensor exactly, so the element-to-shard mapping still holds and
    # the whole-tensor copy path must keep working through them.
    n = num_shards()
    torch.manual_seed(0)
    cpu = torch.randn(2 * n, 128, dtype=torch.float16)
    x = _sharded(cpu, 0, n)
    d = x.detach()
    a = torch.as_strided(x, x.size(), x.stride(), 0)

    assert torch.spyre.is_sharded(d) and torch.spyre.is_sharded(a)
    # Reference through the same device round-trip the suite uses elsewhere,
    # so the emulation's fp16 last-bit DMA difference does not mask a real
    # mismatch; the three round-trips must be identical to each other.
    expected = cpu.to("spyre").to("cpu")
    assert torch.equal(x.to("cpu"), expected)
    assert torch.equal(d.to("cpu"), expected)
    assert torch.equal(a.to("cpu"), expected)
    x.as_strided_(x.size(), x.stride(), 0)
    assert torch.equal(x.to("cpu"), expected)


@requires_emulation
@expects_raise
def test_mixed_dtypes_fail_at_compile():
    n = num_shards()
    torch.manual_seed(0)
    x = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)

    with pytest.raises(RuntimeError, match="operands and result of one dtype"):
        torch.compile(lambda a, b: (a + b).float(), dynamic=False)(x, x)


@requires_emulation
@expects_raise
def test_multi_output_op_with_conversion_fails_at_compile():
    """argsort (aten.sort, a multi-output op that lowers through topk) feeding a
    dtype-converting consumer is rejected by the sharding checks, not by a crash
    in split_multi_ops ("'tuple' object has no attribute 'to'", #5831)."""
    n = num_shards()
    torch.manual_seed(0)
    # A sort dim of 32 (k = 32) splits across 8 and 16 cores; at 64, 8 cores cannot.
    a = _sharded(torch.randn(8 * n, 32, dtype=torch.float16), 0, n)
    b = _sharded(torch.randn(8 * n, 32, dtype=torch.float16), 0, n)

    # Sort lowers to topk reductions, which are not among the shard-local
    # reductions non-unified kernels support (sum, mean, max, min).
    topk_rejection = (
        r"shard-local sum, mean, max, min reductions over 1 sharded operand\(s\) "
        "only; got topkindex"
    )
    with pytest.raises(RuntimeError, match=topk_rejection):
        torch.compile(lambda x, y: torch.argsort(x, dim=1) + 0 * y, dynamic=False)(a, b)


@requires_emulation
@expects_raise
def test_dynamic_shapes_fail_at_compile():
    """torch.compile(dynamic=True) is refused before lowering, so a sharded
    operand never reaches the non-unified static-shape check."""
    n = num_shards()
    torch.manual_seed(0)
    a = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)

    with pytest.raises(
        RuntimeError, match=r"does not support: torch\.compile\(dynamic=True\)"
    ):
        torch.compile(lambda x, y: x + y, dynamic=True)(a, a)


@requires_emulation
@expects_raise
def test_unsharded_operand_read_by_reduction_fails_at_compile():
    """An unsharded operand of a reduction must be a read-only replica: a
    scalar constant or a graph input, so a reduction reading anything else
    is rejected at compile, not at launch with an error that names neither
    the op nor the sharding. cumsum decomposes to a matmul (a reduction)
    over the sharded operand and an unsharded triu mask; matmul-family
    reductions admit graph-input replicas (row-sharded mm), but the mask is
    computed in the graph, so the replica-source check fires. The
    pointwise-path variant of the computed-operand case is covered by
    test_scaled_unsharded_operand_fails_at_compile."""
    n = num_shards()
    torch.manual_seed(0)
    a = _sharded(torch.randn(8 * n, 64, dtype=torch.float16), 0, n)
    b = _sharded(torch.randn(8 * n, 64, dtype=torch.float16), 0, n)

    with pytest.raises(RuntimeError, match="scalar constant or a graph input"):
        torch.compile(lambda x, y: torch.cumsum(x, dim=1) + 0 * y, dynamic=False)(a, b)


@requires_emulation
@expects_raise
def test_permuted_unsharded_operand_fails_at_compile():
    """A transposed read of a graph input is not a replica read: layout
    propagation turns it into a restickify buffer, so it is rejected as computed
    in the graph, never read through unified addressing with the wrong index."""
    n = num_shards()
    torch.manual_seed(0)
    a = _sharded(torch.randn(8 * n, 8 * n, dtype=torch.float16), 0, n)
    b = torch.randn(8 * n, 8 * n, dtype=torch.float16).to("spyre")

    with pytest.raises(RuntimeError, match="computed in the graph.*pass it in"):
        torch.compile(lambda x, y: x + y.t(), dynamic=False)(a, b)


@requires_emulation
@expects_raise
@pytest.mark.parametrize(
    "fn",
    [
        lambda x, y: y.add_(x),
        lambda x, y: (y.add_(x), y * 2)[1],
    ],
    ids=["return_mutated", "return_derived"],
)
def test_in_place_write_into_unsharded_operand_fails_at_compile(fn):
    """Mutating an unsharded operand from a sharded value is rejected, not
    admitted as a replica write: functionalization writes the sharded result
    back into the operand's storage through a mutation layout, and the
    in-place-write guard in plan_sharded_hbm (sharded_hbm.py) fires. Sharded
    intermediates are allowed (#5818), so that guard is what keeps this case
    failing closed."""
    n = num_shards()
    torch.manual_seed(0)
    a = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)
    b = torch.randn(4 * n, 64, dtype=torch.float16).to("spyre")

    with pytest.raises(
        RuntimeError,
        match="in-place writes of sharded data into an unsharded tensor",
    ):
        torch.compile(fn, dynamic=False)(a, b)


@requires_emulation
@expects_raise
def test_scaled_unsharded_operand_fails_at_compile():
    """add(x, b, alpha=2) scales b inside the graph, so b is no longer a graph
    input: rejected, and the message says how to get past it.

    lower_add realizes y * alpha as its own buffer (the split_multi_ops "No FX
    node" workaround in lowering.py), which is why b counts as computed.
    TODO: positive once that workaround is gone and the mul fuses into the add.
    """
    n = num_shards()
    torch.manual_seed(0)
    a = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)
    bias = torch.randn(64, dtype=torch.float16).to("spyre")

    with pytest.raises(RuntimeError, match="computed in the graph.*pass it in"):
        torch.compile(lambda x, b: torch.add(x, b, alpha=2.0), dynamic=False)(a, bias)


@requires_emulation
@expects_raise
def test_fallback_consumer_fails_at_compile():
    """An op that lowers to a fallback kernel is rejected at compile, not at
    launch with an error that names neither the op nor the sharding."""
    n = num_shards()
    torch.manual_seed(0)
    a = _sharded(torch.randn(8 * n, 64, dtype=torch.float16), 0, n)

    # The fallback's result is the graph output: an op that combined it
    # with a sharded operand would be rejected first, as mixed
    # sharded/unsharded. The message names the ops non-unified kernels
    # support since the cross-shard-reduction work: pointwise and
    # shard-local reductions.
    with pytest.raises(
        RuntimeError, match="shard-local reductions on sharded operands only"
    ):
        torch.compile(
            lambda x: torch.ops.spyre.test_sharding_host_copy(x), dynamic=False
        )(a)


@requires_emulation
@expects_raise
@spyre_config.patch(bundle_symbolic_args=False)
def test_bundle_symbolic_args_disabled_fails_at_compile():
    """Every core's start address is a bundle input_arg, so a sharded kernel
    cannot be compiled onto the launch-time-bound path."""
    n = num_shards()
    torch.manual_seed(0)
    a = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)

    with pytest.raises(RuntimeError, match="BUNDLE_SYMBOLIC_ARGS=1"):
        torch.compile(lambda x, y: x + y, dynamic=False)(a, a)


def _exact_source(shape, dtype) -> torch.Tensor:
    # Whole numbers below 1024: exact in fp32 and in the device fp16 format
    # (DL16 has one fraction bit fewer than IEEE fp16, so it rounds integers
    # above 1024), so the round trips can be compared exactly.
    return (torch.arange(torch.Size(shape).numel()) % 1024).reshape(shape).to(dtype)


@requires_emulation
@pytest.mark.parametrize(
    "shape_per_shard, dim, dtype",
    [
        # Rows of 50 elements end partway through a stick (32 fp32 or 64 fp16
        # per stick), so each shard is padded on the device.
        ((2, 50), 0, torch.float32),
        ((2, 50), 0, torch.float16),
        ((50,), 0, torch.float32),
        ((3, 7, 50), 1, torch.float32),
        # Shard(1) with 50 columns per shard: every shard row is padded.
        ((16, 50), 1, torch.float32),
    ],
)
def test_padded_shards_round_trip(shape_per_shard, dim, dtype):
    """Shards that end partway through a stick copy to and from the CPU."""
    n = num_shards()
    shape = list(shape_per_shard)
    shape[dim] *= n
    cpu = _exact_source(shape, dtype)

    x = _sharded(cpu, dim, n)

    # Padded on the device, or the test proves nothing about padding: 50
    # elements per row take 64 slots (e.g. 200 B of fp32 in 256 B).
    logical_bytes = torch.Size(shape_per_shard).numel() * cpu.element_size()
    assert torch.spyre.sharding_info(x).shard_device_bytes > logical_bytes
    # Control: if the unsharded round trip fails too, the fault is not in the
    # sharded path.
    assert torch.equal(cpu.to("spyre").cpu(), cpu)
    assert torch.equal(x.cpu(), cpu)


# The DMA slice size Flex uses: FLEX_DATA_TRANSFER_BUFFER_SIZE, else Flex's
# default of 256 MiB (RuntimeConfig::DataTransferBufferSize), mirrored here.
_DMA_SLICE_BYTES = int(
    os.environ.get("FLEX_DATA_TRANSFER_BUFFER_SIZE", 256 * 1024 * 1024)
)


@requires_emulation
@pytest.mark.skipif(
    _DMA_SLICE_BYTES > SMALL_DMA_SLICE_BYTES,
    reason="needs FLEX_DATA_TRANSFER_BUFFER_SIZE <= "
    f"{SMALL_DMA_SLICE_BYTES} at process start; "
    "test_device_suite_in_emulation_shape runs it in the EMUL1p5-small-dma mode",
)
@pytest.mark.parametrize(
    "shape_per_shard, dim, dtype",
    [
        ((8, 512), 0, torch.float32),  # 16 KiB per shard
        ((64, 128), 1, torch.float32),  # 32 KiB per shard
        ((16, 512), 0, torch.float16),  # 16 KiB per shard
        ((40, 50), 0, torch.float32),  # padded rows, several slices per shard
    ],
)
def test_shards_larger_than_one_dma_slice_round_trip(shape_per_shard, dim, dtype):
    """A shard whose copy is split into several DMA slices round-trips exactly."""
    n = num_shards()
    shape = list(shape_per_shard)
    shape[dim] *= n
    cpu = _exact_source(shape, dtype)
    x = _sharded(cpu, dim, n)

    # Several slices per shard, or the test proves nothing about splitting.
    assert torch.spyre.sharding_info(x).shard_device_bytes > 2 * _DMA_SLICE_BYTES
    assert torch.equal(cpu.to("spyre").cpu(), cpu)
    assert torch.equal(x.cpu(), cpu)


@requires_emulation
@pytest.mark.parametrize(
    "shape_per_shard, dim, dtype",
    [
        # The LLM-style activation shape [tokens, hidden]: each shard is a
        # strided column block, so every host slice is non-contiguous.
        ((128, 4096), 1, torch.float16),
        # A 3-D tensor sharded on its last axis.
        ((8, 4, 512), 2, torch.float16),
    ],
    ids=["tokens-hidden-shard1", "3d-shard2"],
)
def test_noncontiguous_axis_round_trip(shape_per_shard, dim, dtype):
    """H2D scatter and D2H gather of Shard(d>0) match the reference (#5832).

    A shard on a non-contiguous axis is the case the compiled-op layout rules
    reject (#5827); copies must be unaffected by the axis; the host slices
    are strided on both directions.
    """
    n = num_shards()
    shape = list(shape_per_shard)
    shape[dim] *= n
    cpu = _exact_source(shape, dtype)

    x = _sharded(cpu, dim, n)

    # Control: if the unsharded round trip fails too, the fault is not in
    # the sharded path.
    assert torch.equal(cpu.to("spyre").cpu(), cpu)
    # H2D scatter happened inside to_sharded; gather it back and compare
    # against the host original, then repeat the scatter from the gathered
    # tensor so both directions are exercised twice.
    gathered = x.cpu()
    assert torch.equal(gathered, cpu)
    x2 = _sharded(gathered, dim, n)
    assert torch.equal(x2.cpu(), cpu)


@requires_emulation
@pytest.mark.parametrize("dim", [0, 1])
def test_expanded_host_source_scatters_exactly(dim):
    """An expanded (stride-0) H2D source is materialized before the scatter.

    The whole-tensor fast path narrows the host source per shard, and the
    DataConversionInfo cannot describe an expanded dim (it is dropped,
    #6543 case 1), so the DMA would read the source's storage layout
    instead of the expanded one. The innermost-expanded case (Shard(1)
    below) is the corrupting one; Shard(0) is pinned alongside it.
    """
    n = num_shards()
    if dim == 0:
        shape = (4 * n, 64)
        seed = torch.arange(64, dtype=torch.float16).unsqueeze(0)
    else:
        shape = (4, 64 * n)
        seed = torch.arange(4, dtype=torch.float16).unsqueeze(1)
    expanded = seed.expand(shape)
    assert 0 in expanded.stride()

    x = _sharded(torch.zeros(shape, dtype=torch.float16), dim, n)
    x.copy_(expanded)

    # No unsharded control: the ordinary H2D path has the same
    # expanded-source corruption (#6543 case 1, unfixed there), so it
    # cannot serve as the reference here.
    assert torch.equal(x.cpu(), expanded)


@requires_emulation
def test_transposed_host_source_scatters_exactly():
    """A transposed H2D source copies exactly through its DCI.

    A transpose is permuted-contiguous — non-overlapping and dense — so
    copy_sharded does NOT materialize it (the materialization branch is
    for layouts the DCI cannot carry, like the expanded source above);
    the per-shard slices keep their strides and the conversion honors
    them. This pins that DCI-carried path.
    """
    n = num_shards()
    base = _exact_source((64 * n, 4), torch.float16)
    src = base.t()
    assert not src.is_contiguous()

    x = _sharded(torch.zeros(4, 64 * n, dtype=torch.float16), 1, n)
    x.copy_(src)

    assert torch.equal(src.to("spyre").cpu(), src)
    assert torch.equal(x.cpu(), src)


@requires_emulation
def test_gapped_host_source_scatters_exactly():
    """A gapped (non-dense) H2D source takes the materialization branch.

    Unlike a transpose, a strided slice like base[::2] is non-overlapping
    but not dense, so copy_sharded materializes it once up front, the
    same branch the expanded source takes; this test pins that branch.
    It is not the regression discriminator for the materialization fix —
    the DCI path is exact for gapped slices, so the pre-fix code copied
    them correctly too; only the expanded source corrupts, and that is
    what test_expanded_host_source_scatters_exactly guards.
    """
    n = num_shards()
    base = _exact_source((8 * n, 64), torch.float16)
    src = base[::2]
    # Non-overlapping (no stride is 0) but not dense: element 1 of the
    # source is element 2 of the storage.
    assert 0 not in src.stride() and not src.is_contiguous()

    x = _sharded(torch.zeros(4 * n, 64, dtype=torch.float16), 0, n)
    x.copy_(src)

    assert torch.equal(src.to("spyre").cpu(), src)
    assert torch.equal(x.cpu(), src)


@requires_emulation
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("box", [False, True], ids=["whole", "box_view"])
def test_dtype_converting_copy_to_cpu(dtype, dim, box):
    """Gathering a sharded fp16/bf16 tensor (or a box view of it) as fp32
    matches the same copy of an unsharded tensor bit for bit (#5824).

    Compared with the unsharded device copy, not the host original: the device
    fp16 format (DL16) rounds some fp16 values.
    """
    n = num_shards()
    shape = (4 * n, 64) if dim == 0 else (8, 64 * n)
    torch.manual_seed(0)
    cpu = torch.randn(shape, dtype=dtype)

    def view(t):
        if not box:
            return t
        return t[1:5] if dim == 0 else t[:, 30:100]

    expected = view(cpu.to("spyre")).to("cpu", torch.float32)
    got = view(_sharded(cpu, dim, n)).to("cpu", torch.float32)

    assert got.dtype == torch.float32
    assert torch.equal(got, expected)


@requires_emulation
@expects_raise
def test_dtype_converting_copy_to_device_fails_closed():
    """A converting copy into a sharded tensor is rejected and leaves it as it
    was: only copies to the CPU may change the dtype so far (#5824)."""
    n = num_shards()
    torch.manual_seed(0)
    cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    a = _sharded(cpu, 0, n)

    with pytest.raises(RuntimeError, match="to the device without a dtype change"):
        a.copy_(torch.zeros(4 * n, 64, dtype=torch.float32))
    assert torch.equal(a.cpu(), cpu.to("spyre").cpu())


@requires_emulation
@expects_raise
def test_dtype_view_of_sharded_fails_closed():
    """A same-size view(dtype) must not reach the copy path.

    view(dtype) is CompositeExplicitAutograd and never passes through
    check_sharded_view; the fp16 -> bf16 view keeps sizes, strides and
    offset, so it looks like an identity view, but its dtype disagrees
    with the recorded shard layout. TODO: reject at construction instead
    of at copy time.
    """

    n = num_shards()
    torch.manual_seed(0)
    a = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)

    with pytest.raises(
        RuntimeError, match="dtype no longer matches the sharded allocation"
    ):
        a.view(torch.bfloat16).cpu()


@requires_emulation
@expects_raise
def test_uint8_view_of_sharded_fails_closed():
    """A byte view changes the sizes, so it is not the base's shape either;
    the copy must name the dtype view and leave the tensor unchanged."""
    n = num_shards()
    cpu = (torch.arange(4 * n * 64) % 1024).reshape(4 * n, 64).to(torch.float16)
    a = _sharded(cpu, 0, n)

    with pytest.raises(RuntimeError, match="dtype view of a sharded Spyre tensor"):
        a.view(torch.uint8).cpu()
    assert torch.equal(a.cpu(), cpu)


@requires_emulation
def test_resize_of_sharded_tensor_reallocates_sharded():
    """resize_ of a sharded tensor keeps it sharded (#5825).

    The same shape is a no-op. A dividing new shape reallocates as sharded
    storage with the same placement and a recomputed shard layout. Contents
    are a deviation from PyTorch's resize_ contract (see spyre_resize_):
    they are undefined, so the test refills and round-trips. The tensor
    never silently becomes unified storage.
    """
    n = num_shards()
    torch.manual_seed(0)
    a = _sharded(torch.randn(8 * n, 64, dtype=torch.float16), 0, n)

    # Same shape: no-op, changes nothing.
    before = a.cpu()
    a.resize_(a.shape)
    assert torch.spyre.is_sharded(a)
    assert torch.equal(a.cpu(), before)

    # Dividing new shape: reallocated as sharded storage of the same
    # placement; each core's chunk is the new shape cut on the shard dim.
    # Refill with exact-in-fp16 integers: copy_ of randn data rounds the
    # host fp16 values by 1 ulp on the device round-trip (pre-existing,
    # measured on unresized tensors too), which torch.equal would flag.
    a.resize_(4 * n, 64)
    assert torch.spyre.is_sharded(a)
    info = torch.spyre.sharding_info(a)
    assert info.placement == Shard(0) and info.num_shards == n
    assert tuple(a.shape) == (4 * n, 64)
    refill = (torch.arange(4 * n * 64) % 97).reshape(4 * n, 64).to(torch.float16)
    a.copy_(refill)
    assert torch.equal(a.cpu(), refill)

    # Shrink likewise.
    a.resize_(2 * n, 64)
    assert torch.spyre.is_sharded(a)
    shrink_fill = (torch.arange(2 * n * 64) % 89).reshape(2 * n, 64).to(torch.float16)
    a.copy_(shrink_fill)
    assert torch.equal(a.cpu(), shrink_fill)

    # Growing again reallocates a second time; the growth path is not only
    # the first reallocation.
    a.resize_(8 * n, 64)
    assert torch.spyre.is_sharded(a)
    assert tuple(a.shape) == (8 * n, 64)
    grow_fill = (torch.arange(8 * n * 64) % 83).reshape(8 * n, 64).to(torch.float16)
    a.copy_(grow_fill)
    assert torch.equal(a.cpu(), grow_fill)


@requires_emulation
def test_resize_of_sharded_tensor_on_stick_dim():
    """resize_ with the shard dim on the stick-bearing axis keeps whole
    sticks per shard: the new shard-local layout is rebuilt from the new
    shape, and each core still holds a contiguous run of whole sticks."""
    n = num_shards()
    a = _sharded(torch.randn(4, 8 * n, dtype=torch.float16), 1, n)
    a.resize_(4, 64 * n)
    assert torch.spyre.is_sharded(a)
    info = torch.spyre.sharding_info(a)
    assert info.placement == Shard(1) and info.num_shards == n
    assert tuple(a.shape) == (4, 64 * n)
    # Each shard is [4, 64]: exactly one whole stick per row.
    assert info.shard_device_bytes == 4 * 64 * 2
    refill = (torch.arange(4 * 64 * n) % 79).reshape(4, 64 * n).to(torch.float16)
    a.copy_(refill)
    assert torch.equal(a.cpu(), refill)


@requires_emulation
@expects_raise
@pytest.mark.parametrize(
    "mode",
    [
        "non_dividing_shard_dim",
        "rank_change",
        "shard_dim_removed",
        "zero_non_shard_dim",
        "box_view",
        "empty_view",
    ],
)
def test_resize_of_sharded_tensor_fails_closed(mode):
    """A new shape that does not divide into non-empty shards along the
    shard dim, changes the rank (the recorded shard dim then names a
    different axis, or none), or zeroes a non-shard dim keeps failing
    closed; the tensor is left unchanged. So does resize_ of a VIEW of
    sharded storage: a box view (x[8:16]) and an empty view (x[5:5])
    fail the whole-base gate -- the reallocation addresses fresh storage
    as the base (offset 0), so a view carrying an offset would read and
    write at its old offset into storage that no longer contains it."""
    n = num_shards()
    if mode == "non_dividing_shard_dim":
        a = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)
        shape, match = (4 * n + 3, 64), "shards along dim"
    elif mode == "rank_change":
        # Rank 3 -> 2 with the shard dim still in range: the old code
        # accepted this and re-sharded on the wrong axis.
        a = _sharded(torch.randn(4, 8 * n, 64, dtype=torch.float16), 1, n)
        shape, match = (8 * n, 64), "must keep its rank"
    elif mode == "shard_dim_removed":
        # Rank 3 -> 1: the shard dim no longer exists at all.
        a = _sharded(torch.randn(4, 8 * n, 64, dtype=torch.float16), 1, n)
        shape, match = (64,), "must keep its rank"
    elif mode == "zero_non_shard_dim":
        a = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)
        shape, match = (4 * n, 0), "zero-sized dim"
    elif mode == "empty_view":
        base = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)
        a = base[5:5]
        shape, match = (16, 64), "whole base"
    else:
        base = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)
        a = base[8:16]
        shape, match = (16, 64), "whole base"
    before = a.cpu()

    with pytest.raises(RuntimeError, match=match):
        a.resize_(*shape)
    assert torch.spyre.is_sharded(a)
    assert torch.equal(a.cpu(), before)


@requires_emulation
def test_set_of_plain_spyre_tensor_takes_the_source_layout():
    """set_(source) of a plain (unified) Spyre tensor takes the source's
    device layout, DMA metadata and reservation contract, not the result's
    old ones: the storage rebinding moves bytes, and a stale layout would
    read them through the wrong shape's layout.

    The shapes are chosen so a stale layout MISREADS: [8, 64] rows are one
    stick, but [16, 128] rows are two sticks, so row r sits at a different
    device offset per layout — torch.equal cannot pass if the layout is
    stale.
    """
    b_cpu = (torch.arange(16 * 128) % 97).reshape(16, 128).to(torch.float16)
    a = torch.zeros(8, 64, dtype=torch.float16).to("spyre")
    b = b_cpu.to("spyre")

    a.set_(b)
    assert tuple(a.shape) == (16, 128)
    assert torch.equal(a.cpu(), b_cpu)

    # The reservation contract travels with the layout: a still-reserved
    # source hands its reservation to the result, so a later resize_
    # within the reserved range reuses the storage instead of reallocating.
    reserved_src = torch.zeros(8, 64, dtype=torch.float16).to(
        "spyre", dynamic={0: {"min": 8, "max": 64}}
    )
    dst = torch.zeros(8, 64, dtype=torch.float16).to("spyre")
    dst.set_(reserved_src)
    # With the reservation, resize_ stays on the no-realloc branch and keeps
    # the storage; without the reserved_dims assignment, growth falls through
    # to the reallocation path and swaps in new storage — the data_ptr is
    # what discriminates.
    ptr = dst.untyped_storage().data_ptr()
    dst.resize_(32, 64)
    dst.copy_(torch.zeros(32, 64, dtype=torch.float16).to("spyre"))
    assert tuple(dst.shape) == (32, 64)
    assert dst.untyped_storage().data_ptr() == ptr


@requires_emulation
def test_set_of_sharded_storage_with_matching_geometry():
    """set_ onto sharded storage is allowed at the storage's exact recorded
    geometry: offset 0, the global shape, contiguous strides, the recorded
    dtype (#5825). Within those bounds the rebinding is metadata-only, so
    aliasing patterns and set_(source) of an identically-shaped sharded
    tensor work."""
    n = num_shards()
    torch.manual_seed(0)
    a = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)
    b = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)

    # set_(self): the identity rebinding, values unchanged.
    values = a.cpu()
    a.set_(a)
    assert torch.spyre.is_sharded(a)
    assert torch.equal(a.cpu(), values)

    # set_ with the schema's default stride=[] means contiguous, as core
    # set_ treats it: set_(storage, 0, shape) is the same identity
    # rebinding, and must not read an empty stride array (PR #6866).
    a.set_(a.untyped_storage(), 0, a.shape)
    assert torch.spyre.is_sharded(a)
    assert torch.equal(a.cpu(), values)

    # set_(other sharded tensor of the same geometry): the result aliases
    # the source's storage, with the source's shape and values.
    a.set_(b)
    assert torch.spyre.is_sharded(a)
    assert a.storage().data_ptr() == b.storage().data_ptr()
    assert torch.equal(a.cpu(), b.cpu())

    # A plain (unified) tensor set onto sharded storage takes it over:
    # it becomes the sharded tensor, placement info included.
    plain = torch.randn(4 * n, 64, dtype=torch.float16).to("spyre")
    plain.set_(b)
    assert torch.spyre.is_sharded(plain)
    assert torch.spyre.sharding_info(plain).placement == Shard(0)
    assert torch.equal(plain.cpu(), b.cpu())

    # The Storage overload with explicit strides takes the sharded branch's
    # own layout rebuild (not the source-tensor path): same result.
    plain_strided = torch.randn(4 * n, 64, dtype=torch.float16).to("spyre")
    plain_strided.set_(b.untyped_storage(), 0, b.shape, b.stride())
    assert torch.spyre.is_sharded(plain_strided)
    assert torch.equal(plain_strided.cpu(), b.cpu())

    # The Tensor+offset overload (default stride=[]) reaches the same
    # rebinding through core's composite, with an empty stride.
    plain_tensor = torch.randn(4 * n, 64, dtype=torch.float16).to("spyre")
    plain_tensor.set_(b, 0, b.shape)
    assert torch.spyre.is_sharded(plain_tensor)
    assert torch.equal(plain_tensor.cpu(), b.cpu())


@requires_emulation
def test_set_of_sharded_storage_clears_a_max_reservation():
    """A plain tensor carrying a max reservation can take sharded storage
    through set_(Storage, ...). The old reservation describes the unified
    allocation it was sized for and must not survive onto a shard layout
    (#6866)."""
    n = num_shards()
    b = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)
    reserved = torch_spyre._C.spyre_empty_reserved(
        [4 * n, 64], [64, 1], torch.float16, 0, 4 * n, 8 * n, n
    )
    assert torch_spyre._C.get_reserved_dims(reserved) is not None

    reserved.set_(b.untyped_storage(), 0, b.shape)
    assert torch.spyre.is_sharded(reserved)
    assert torch_spyre._C.get_reserved_dims(reserved) is None
    assert torch.equal(reserved.cpu(), b.cpu())


@requires_emulation
@expects_raise
def test_set_source_tensor_validates_before_mutating():
    """A rejected set_(source) leaves the result on its own storage: the
    validation runs before the storage rebinding (#6866)."""
    n = num_shards()
    b = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)
    r = torch.zeros(4 * n, 64, dtype=torch.float16).to("spyre")
    ptr = r.untyped_storage().data_ptr()
    shape = tuple(r.shape)

    view = b.view(torch.int16).view(torch.float16)
    with pytest.raises(RuntimeError, match="dtype view"):
        r.set_(view)
    assert r.untyped_storage().data_ptr() == ptr
    assert tuple(r.shape) == shape


@requires_emulation
@expects_raise
def test_set_storage_overload_validates_before_mutating():
    """The Storage overload of set_ validates before the rebind too: a
    dtype round-trip view is a plain TensorImpl, so
    rv.set_(sharded_storage, 0, shape) must raise with rv still on its
    own storage (the source_Tensor path is covered above; this covers
    set_.source_Storage_storage_offset, which CompositeImplicit also
    routes here from set_(tensor, offset, size))."""
    n = num_shards()
    b = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)
    rv = torch.zeros(4 * n, 64, dtype=torch.float16).to("spyre")
    rv = rv.view(torch.int16).view(torch.float16)
    ptr = rv.untyped_storage().data_ptr()
    shape = tuple(rv.shape)

    with pytest.raises(RuntimeError, match="dtype view"):
        rv.set_(b.untyped_storage(), 0, b.shape)
    assert rv.untyped_storage().data_ptr() == ptr
    assert tuple(rv.shape) == shape


@requires_emulation
@expects_raise
def test_set_of_wrong_dtype_onto_sharded_storage_fails():
    """An fp32 tensor set onto fp16 sharded storage at the right geometry
    would reinterpret bytes as the wrong dtype; it keeps failing closed
    before mutating the tensor."""
    n = num_shards()
    a = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)
    f32 = torch.zeros(4 * n, 64, dtype=torch.float32).to("spyre")

    with pytest.raises(RuntimeError, match="exact geometry"):
        f32.set_(a.untyped_storage(), 0, a.shape)
    assert not torch.spyre.is_sharded(f32)


@requires_emulation
def test_resize_of_sharded_tensor_leaves_aliases_on_old_storage():
    """resize_ moves only THIS tensor to new storage (a deliberate deviation
    from PyTorch, which grows the shared StorageImpl in place). An alias --
    here a detach -- keeps the old storage and its values (#6866)."""
    n = num_shards()
    torch.manual_seed(0)
    a = _sharded(torch.randn(8 * n, 64, dtype=torch.float16), 0, n)
    alias = a.detach()
    before = alias.cpu()

    a.resize_(4 * n, 64)
    assert torch.spyre.is_sharded(a)
    assert tuple(a.shape) == (4 * n, 64)
    assert torch.equal(alias.cpu(), before)


@requires_emulation
@expects_raise
@pytest.mark.parametrize(
    "mode",
    ["wrong_size", "nonzero_offset", "wrong_strides", "short_stride", "long_stride"],
)
def test_set_of_sharded_storage_with_wrong_geometry_fails(mode):
    """Reinterpreting sharded storage with metadata other than its recorded
    geometry would leave the sharding record describing a different shape;
    it keeps failing closed. A stride array shorter or longer than the rank
    is rejected too, rather than read out of bounds (PR #6866)."""
    n = num_shards()
    a = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)
    before = a.cpu()
    offset, size, stride = {
        "wrong_size": (0, [2 * n, 64], [64, 1]),
        "nonzero_offset": (3, [4 * n, 64], [64, 1]),
        "wrong_strides": (0, [4 * n, 64], [1, 4 * n]),
        "short_stride": (0, [4 * n, 64], [1]),
        "long_stride": (0, [4 * n, 64], [64, 1, 1]),
    }[mode]

    with pytest.raises(RuntimeError, match="exact geometry"):
        a.set_(a.storage(), offset, size, stride)
    assert torch.spyre.is_sharded(a)
    assert torch.equal(a.cpu(), before)


@requires_emulation
@expects_raise
def test_set_of_plain_storage_onto_sharded_tensor_fails():
    """Setting a non-sharded storage onto a sharded tensor would silently
    convert it to unified storage; it keeps failing closed."""
    n = num_shards()
    a = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)
    plain = torch.randn(4 * n, 64, dtype=torch.float16).to("spyre")

    with pytest.raises(RuntimeError, match="silently convert"):
        a.set_(plain)
    assert torch.spyre.is_sharded(a)


@requires_emulation
def test_inputs_usable_after_compile_rejection():
    """A rejected compile leaves the sharded inputs intact and usable."""
    n = num_shards()
    torch.manual_seed(0)
    src = torch.randn(8 * n, 64, dtype=torch.float16)
    a = _sharded(src, 0, n)
    b = _sharded(src.clone(), 0, n)

    with pytest.raises(RuntimeError, match="reductions over the stick dim"):
        torch.compile(lambda x, y: x.sum(-1) + y.sum(-1), dynamic=False)(a, b)

    # Same tensors still work in a supported compile afterwards.
    c = torch.compile(lambda x, y: x + y, dynamic=False)(a, b)
    roundtrip = src.to("spyre").cpu()  # fp16 goes through the device format
    expected = roundtrip + roundtrip
    assert torch.equal(c.cpu(), expected)
    assert torch.equal(a.cpu(), roundtrip)


# ---------------------------------------------------------------------------
# Box views (#5817): a block of a sharded base in the same dimension order.
# They are built and copied to the CPU; every other consumer rejects them.
# ---------------------------------------------------------------------------


def _box_source(shape, dtype):
    # Whole numbers below 1024: exact in fp32 and in the device fp16 format
    # (DL16 has one fraction bit fewer than IEEE fp16, so it rounds integers
    # above 1024), so a wrong value shows where it came from.
    return (torch.arange(math.prod(shape)) % 1024).reshape(shape).to(dtype)


_BOX_VIEWS = {
    0: [
        ("inside_one_shard", lambda t, e: t[1 : e - 1]),
        ("one_whole_shard", lambda t, e: t[e : 2 * e]),
        ("across_shards", lambda t, e: t[e // 2 : 3 * e + 1]),
        ("one_row", lambda t, e: t[3 * e + 1 : 3 * e + 2]),
        ("prefix_narrow", lambda t, e: t.narrow(0, 0, 2 * e)),
        ("columns", lambda t, e: t[:, 16:48]),
        ("block", lambda t, e: t[e - 1 : 2 * e + 1, 5:37]),
        ("slice_of_slice", lambda t, e: t[e // 2 :][1 : 2 * e, 8:]),
        # Rank-reducing selects: the box with the selected dimension dropped.
        ("select_row", lambda t, e: t[3 * e + 1]),
        ("select_last_row", lambda t, e: t[-1]),
        ("select_column", lambda t, e: t[:, 5]),
        ("select_last_column", lambda t, e: t[:, -1]),
        ("select_in_block", lambda t, e: t[e - 1 : 2 * e + 1, 7]),
        ("select_row_part", lambda t, e: t[e + 2, 8:40]),
        # Other ways to write a row: acceptance depends on where the
        # elements are, not on which op made the view.
        ("row_squeezed", lambda t, e: t[3 * e + 1 : 3 * e + 2].squeeze(0)),
        ("row_transposed", lambda t, e: t[3 * e + 1 : 3 * e + 2].t()),
        ("select_unsqueezed", lambda t, e: t[3 * e + 1].unsqueeze(0)),
        ("row_reshaped", lambda t, e: t[3 * e + 1 : 3 * e + 2].reshape(64)),
        # A scalar select: a box with every extent 1.
        ("scalar", lambda t, e: t[e + 1, 5]),
        ("scalar_last", lambda t, e: t[-1, -1]),
    ],
    1: [
        ("inside_one_shard", lambda t, e: t[:, 1 : e - 1]),
        ("one_whole_shard", lambda t, e: t[:, e : 2 * e]),
        ("across_shards", lambda t, e: t[:, e // 2 : 3 * e + 1]),
        ("rows", lambda t, e: t[3:11]),
        ("block", lambda t, e: t[2:9, e - 3 : 2 * e + 3]),
        ("slice_of_slice", lambda t, e: t[:, e // 2 :][1:, 1 : 2 * e]),
        ("select_row", lambda t, e: t[3]),
        ("select_column", lambda t, e: t[:, e + 2]),  # on the shard dimension
        ("select_last_column", lambda t, e: t[:, -1]),
        ("select_column_part", lambda t, e: t[2:9, e]),
        ("row_squeezed", lambda t, e: t[3:4].squeeze(0)),
        ("scalar", lambda t, e: t[1, e + 2]),  # in shard 1
    ],
}


@requires_emulation
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize(
    "dim, name",
    [(d, name) for d, views in _BOX_VIEWS.items() for name, _ in views],
)
def test_box_view_of_sharded_copies_to_cpu(dim, name, dtype):
    n = num_shards()
    # Shard(1): one stick (64 fp16 or 32 fp32 elements) or more per shard.
    shape = (4 * n, 64) if dim == 0 else (16, 64 * n)
    extent = shape[dim] // n
    view = dict(_BOX_VIEWS[dim])[name]
    cpu = _box_source(shape, dtype)
    x = _sharded(cpu, dim, n)

    v = view(x, extent)

    assert torch.spyre.is_sharded(v)
    assert v.shape == view(cpu, extent).shape
    assert torch.equal(v.cpu(), view(cpu, extent))
    assert torch.equal(x.cpu(), cpu)


def _d2h_bytes(fn):
    """Bytes the profiler records as device-to-host copies while ``fn`` runs."""
    torch.spyre.synchronize()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.PrivateUse1,
        ]
    ) as prof:
        out = fn()
    with tempfile.TemporaryDirectory() as tmp:
        trace_path = os.path.join(tmp, "trace.json")
        prof.export_chrome_trace(trace_path)
        with open(trace_path) as trace:
            copies = [
                event
                for event in json.load(trace)["traceEvents"]
                if event.get("cat") == "gpu_memcpy" and "DtoH" in event["name"]
            ]
    assert copies, "the profiler must record the device transfers"
    return out, sum(event.get("args", {}).get("bytes", 0) for event in copies)


# (shape builder, shard dim, view, dtype, expected bytes from the shard's
# device bytes, the shard count and the view). Each shard is k = 4 sticks
# wide in the last dim, so a column or a row of a shard spans 1/k of it.
_K = 4
_BOX_TRANSFERS = {
    # A column touches one stick column of every shard.
    "column_shard_0": (
        lambda n: (4 * n, 64 * _K),
        0,
        lambda t: t[:, -1],
        torch.float16,
        lambda sb, n, v: n * sb // _K,
    ),
    "columns_shard_0": (
        lambda n: (4 * n, 64 * _K),
        0,
        lambda t: t[:, 200:210],
        torch.float16,
        lambda sb, n, v: n * sb // _K,
    ),
    # Under Shard(1) a column is in the last shard only.
    "column_shard_1": (
        lambda n: (16, 64 * _K * n),
        1,
        lambda t: t[:, -1],
        torch.float16,
        lambda sb, n, v: sb // _K,
    ),
    # Final-token logits under Shard(2): position -1 of S = 4 in every shard.
    "logits_shard_2": (
        lambda n: (2, 4, 64 * _K * n),
        2,
        lambda t: t[:, -1],
        torch.float16,
        lambda sb, n, v: n * sb // 4,
    ),
    # A row: only its own sticks.
    "row_shard_0": (
        lambda n: (4 * n, 64 * _K),
        0,
        lambda t: t[3],
        torch.float16,
        lambda sb, n, v: v.numel() * v.element_size(),
    ),
    # A column of a padded shard (100 of 128 elements per row used) and of a
    # uint8 tensor: one 128-byte stick per row, as for the columns above.
    "padded_column_shard_0": (
        lambda n: (4 * n, 100),
        0,
        lambda t: t[:, -1],
        torch.float16,
        lambda sb, n, v: v.numel() * 128,
    ),
    "uint8_column_shard_0": (
        lambda n: (4 * n, 64 * _K),
        0,
        lambda t: t[:, -1],
        torch.uint8,
        lambda sb, n, v: v.numel() * 128,
    ),
    # A slice that starts inside a stick and crosses into the next still
    # copies each shard whole.
    "stick_crossing_shard_0": (
        lambda n: (4 * n, 64 * _K),
        0,
        lambda t: t[:, 30:100],
        torch.float32,
        lambda sb, n, v: n * sb,
    ),
}


@requires_emulation
@pytest.mark.parametrize("name", list(_BOX_TRANSFERS))
def test_box_view_of_sharded_copies_only_its_part(name):
    # Issue #6890: each shard's part of the box is copied, not the whole
    # shard; the expected bytes pin it so the saving cannot silently regress.
    shape, dim, view, dtype, expected = _BOX_TRANSFERS[name]
    n = num_shards()
    cpu = _box_source(shape(n), dtype)
    x = _sharded(cpu, dim, n)
    shard_bytes = torch.spyre.sharding_info(x).shard_device_bytes

    got, nbytes = _d2h_bytes(lambda: view(x).cpu())

    assert torch.equal(got, view(cpu))
    assert nbytes == expected(shard_bytes, n, view(cpu))


@requires_emulation
def test_box_view_of_sharded_converting_copy_copies_only_its_part():
    # A copy to the CPU that changes the dtype narrows like one that does not:
    # it moves one stick column of each shard, as column_shard_0 does.
    n = num_shards()
    cpu = _box_source((4 * n, 64 * _K), torch.float16)
    x = _sharded(cpu, 0, n)
    shard_bytes = torch.spyre.sharding_info(x).shard_device_bytes

    _, same_dtype_bytes = _d2h_bytes(lambda: x[:, -1].cpu())
    got, nbytes = _d2h_bytes(lambda: x[:, -1].to("cpu", torch.float32))

    assert torch.equal(got, cpu[:, -1].to(torch.float32))
    assert nbytes == n * shard_bytes // _K
    assert nbytes == same_dtype_bytes


@requires_emulation
def test_box_view_of_sharded_prints_its_values():
    n = num_shards()
    cpu = _box_source((4 * n, 64), torch.float32)
    x = _sharded(cpu, 0, n)

    assert str(x[2:7, 3:9]).replace(", device='spyre:0'", "") == str(cpu[2:7, 3:9])


@requires_emulation
@pytest.mark.parametrize(
    "view",
    [
        lambda t: t,  # 16384 elements
        lambda t: t[1],  # a 2048-element select
        lambda t: t[2:4],  # a 4096-element box
    ],
)
def test_large_box_view_of_sharded_prints_its_values(view):
    # Above 1000 elements, print() summarizes, which indexes the tensor and
    # concatenates the pieces. torch-spyre's __repr__ formats a CPU copy, so
    # that never runs on the device, and large sharded views print too.
    n = num_shards()
    cpu = _box_source((8, 64 * n * 4), torch.float16)
    x = _sharded(cpu, 1, n)

    assert view(cpu).numel() > 1000
    assert str(view(x)).replace(", device='spyre:0'", "") == str(view(cpu))


@requires_emulation
@pytest.mark.parametrize("dim", [0, 1])
def test_scalar_select_of_sharded_reads_its_element(dim):
    n = num_shards()
    shape = (4 * n, 64) if dim == 0 else (16, 64 * n)
    cpu = _box_source(shape, torch.float16)
    x = _sharded(cpu, dim, n)
    idx = (shape[0] - 3, shape[1] // n + 5)  # not in shard 0

    assert x[idx].dim() == 0
    assert x[idx].item() == cpu[idx].item()


@requires_emulation
@pytest.mark.parametrize(
    "name, view",
    [
        ("select_batch", lambda t, e: t[1]),
        ("select_sequence", lambda t, e: t[:, e + 1]),
        ("select_hidden", lambda t, e: t[:, :, 3]),
        ("select_batch_box", lambda t, e: t[1, e - 2 : 2 * e + 2]),
        ("box", lambda t, e: t[1:2, e : 3 * e, 8:40]),
    ],
)
def test_box_view_of_rank3_sharded_copies_to_cpu(name, view):
    # A [B, S, H] tensor sharded on S (a middle dimension).
    n = num_shards()
    cpu = _box_source((2, 4 * n, 64), torch.float16)
    x = _sharded(cpu, 1, n)
    extent = 4

    v = view(x, extent)

    assert torch.spyre.is_sharded(v)
    assert torch.equal(v.cpu(), view(cpu, extent))
    assert torch.equal(x.cpu(), cpu)


@requires_emulation
def test_box_view_of_sharded_on_dim1_prints_its_values():
    n = num_shards()
    cpu = _box_source((16, 64 * n), torch.float16)
    x = _sharded(cpu, 1, n)
    assert str(x[2:7, 60:70]).replace(", device='spyre:0'", "") == str(cpu[2:7, 60:70])
    assert str(x[3]).replace(", device='spyre:0'", "") == str(cpu[3])


@requires_emulation
@expects_raise
@pytest.mark.parametrize(
    "view",
    [
        lambda t: t[:, ::2],  # strided slice of the stick dimension
        lambda t: t[1:5].t(),  # a box, then transposed
        lambda t: t.view(-1)[3:70],  # flattened slice
        lambda t: t[:1].expand(4, 64),  # broadcast
        lambda t: t[2:4].unsqueeze(0),  # rank-increasing
        lambda t: t[3:4].view(1, 1, 64),  # more dimensions than the base
    ],
)
def test_views_of_sharded_that_are_not_boxes_fail(view):
    n = num_shards()
    x = _sharded(_box_source((4 * n, 64), torch.float16), 0, n)

    with pytest.raises(
        RuntimeError, match="views of sharded Spyre tensors are not supported"
    ):
        view(x)


@requires_emulation
@expects_raise
def test_box_views_of_sharded_fail_in_other_consumers():
    """A box view is only copied to the CPU so far; everything else rejects
    it and leaves the sharded tensor untouched.
    TODO: positive one by one as #5817 follow-ups land."""
    n = num_shards()
    cpu = _box_source((4 * n, 64), torch.float16)
    x = _sharded(cpu, 0, n)
    v = x[2 : 2 * n]

    with pytest.raises(RuntimeError, match="copies into a view of a sharded"):
        v.copy_(torch.zeros(v.shape, dtype=v.dtype))
    with pytest.raises(RuntimeError, match="only support whole-tensor fills"):
        v.fill_(0)
    with pytest.raises(RuntimeError, match="only support whole-tensor fills"):
        v.zero_()
    with pytest.raises(NotImplementedError, match="does not support views of sharded"):
        torch.spyre.sharding_info(v)
    with pytest.raises(RuntimeError, match="no views, slices or reshapes"):
        v + 1
    # A rank-reducing select is a box view too, with the same limits.
    s = x[3]
    with pytest.raises(RuntimeError, match="copies into a view of a sharded"):
        s.copy_(torch.zeros(s.shape, dtype=s.dtype))
    with pytest.raises(RuntimeError, match="only support whole-tensor fills"):
        s.fill_(0)
    with pytest.raises(NotImplementedError, match="does not support views of sharded"):
        torch.spyre.sharding_info(s)
    with pytest.raises(RuntimeError, match="no views, slices or reshapes"):
        s + 1
    with pytest.raises(RuntimeError, match="no views, slices or reshapes"):
        torch.compile(lambda a, b: a + b, dynamic=False)(s, s)
    with pytest.raises(RuntimeError, match="no views, slices or reshapes"):
        torch.compile(lambda a, b: a + b, dynamic=False)(v, v)
    # A detached block view has no _base, so the compile check must look at
    # its shape against the sharded allocation.
    d = x[: 2 * n].detach()
    with pytest.raises(RuntimeError, match="no views, slices or reshapes"):
        torch.compile(lambda a, b: a + b, dynamic=False)(d, d)
    # In-place as_strided_ rewrites the tensor itself, so it must keep the
    # whole shape even when the new geometry would be a box.
    with pytest.raises(
        RuntimeError, match="views of sharded Spyre tensors are not supported"
    ):
        x.as_strided_(v.shape, v.stride(), v.storage_offset())

    assert torch.equal(x.cpu(), cpu)
    assert torch.spyre.sharding_info(x).num_shards == n


@requires_emulation
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize(
    "view",
    [
        lambda t: t[t.shape[0] :],  # past the end
        lambda t: t[:0],
        lambda t: t[5:5],
        lambda t: t[:, t.shape[1] :],
        lambda t: t[2:2, 1:9],
        lambda t: t[3, 0:0],  # an empty slice of a select
    ],
)
def test_empty_views_of_sharded_copy_to_cpu(dim, view):
    """An empty slice addresses no element, so it keeps the shard mapping:
    it is built, copied to the CPU and printed, and copying into it does
    nothing."""
    n = num_shards()
    shape = (4 * n, 64) if dim == 0 else (16, 64 * n)
    cpu = _box_source(shape, torch.float16)
    x = _sharded(cpu, dim, n)

    v = view(x)

    assert torch.spyre.is_sharded(v)
    assert v.numel() == 0
    assert v.shape == view(cpu).shape
    assert torch.equal(v.cpu(), view(cpu))
    assert str(v).replace(", device='spyre:0'", "") == str(view(cpu))
    v.copy_(torch.empty(v.shape, dtype=v.dtype))
    assert torch.equal(x.cpu(), cpu)


@requires_emulation
@pytest.mark.xfail(
    raises=RuntimeError,
    strict=True,
    reason="spyre_fill_tensor rejects empty tensors, #6268",
)
@pytest.mark.parametrize("op", ["fill", "zero"])
def test_empty_views_of_sharded_fill(op):
    """Filling an empty view is a no-op in PyTorch. Spyre rejects fills of
    empty tensors, sharded or not (#6268); this XPASSes once that is fixed."""
    n = num_shards()
    cpu = _box_source((4 * n, 64), torch.float16)
    x = _sharded(cpu, 0, n)
    v = x[5:5]

    if op == "fill":
        v.fill_(0)
    else:
        v.zero_()
    assert torch.equal(x.cpu(), cpu)


@requires_emulation
@expects_raise
def test_empty_views_of_sharded_reject_in_place_as_strided():
    n = num_shards()
    cpu = _box_source((4 * n, 64), torch.float16)
    x = _sharded(cpu, 0, n)
    v = x[5:5]

    # In-place as_strided_ must keep the whole shape, even an empty one.
    with pytest.raises(
        RuntimeError, match="views of sharded Spyre tensors are not supported"
    ):
        x.as_strided_(v.shape, v.stride(), v.storage_offset())

    assert torch.equal(x.cpu(), cpu)
    assert x.shape == cpu.shape


@requires_emulation
def test_compiled_add_with_subcore_group(launched):
    """A group of subcores cooperates on one shard (#7159).

    With ``num_shards`` a proper divisor of SENCORES, shard ``i`` stays the
    unit of storage (one chunk, one start address) and a group of
    ``SENCORES / num_shards`` cores works it: the shard dim's split stays
    exactly ``num_shards`` and the group partitions the within-shard work on
    the shard-local layout's outermost dim (rows, for a column-sharded
    tensor), which keeps every core's chunk contiguous -- the memory model
    DeepTools walks non-unified allocations with. The values are bit-exact
    against the compiled unsharded equivalent, and the launch binds each
    core to its group's shard.
    """

    n = 8
    sencores = num_shards()
    if sencores % n or sencores <= n:
        pytest.skip(f"needs SENCORES a multiple of {n} above {n} (got {sencores})")
    group_size = sencores // n

    torch.manual_seed(0)
    rows, cols = 8 * group_size, 64 * n
    a_cpu = torch.randn(rows, cols, dtype=torch.float16)
    b_cpu = torch.randn(rows, cols, dtype=torch.float16)
    # Shard on the column dim: the within-shard split lands on rows, the
    # outermost dim of the shard-local layout.
    a = _sharded(a_cpu, 1, n)
    b = _sharded(b_cpu, 1, n)

    c = torch.compile(lambda x, y: x + y, dynamic=False)(a, b)

    assert torch.spyre.is_sharded(c)
    info = torch.spyre.sharding_info(c)
    assert info.placement == Shard(1) and info.num_shards == n

    # Every core of the group worked: the kernel used all SENCORES cores,
    # and the launch payload binds one shard address per (tensor, shard) --
    # n distinct shard addresses for sencores cores. Asserted before the
    # reference compile below, which also launches.
    from torch_spyre._C import SymbolicArgKind

    assert len(launched) == 1, [d for d, _ in launched]
    code_dir, symbolic_args = launched[0]
    cores, allocs, _ = _kernel_summary(code_dir)
    assert cores == sencores
    for alloc in allocs:
        assert alloc.get("nonUnifiedAllocInHBM_") is True
        # One start-address entry per core; cores sharing a shard differ
        # only by their within-shard offset, resolved off the same shard
        # base (the launch-payload check below pins the bases).
    shard_args = [a for a in symbolic_args if a.kind == SymbolicArgKind.kShardAddress]
    assert {(a.tensor_id, a.dim_index) for a in shard_args} == {
        (t, o) for t in {a.tensor_id for a in shard_args} for o in range(n)
    }
    # The committed division sends every core to its group's shard: the
    # shard dim splits exactly n ways and the core-to-slice map covers each
    # shard ordinal with group_size cores.
    with open(os.path.join(code_dir, "sdsc_0.json")) as f:
        op = json.load(f)
        op = op[next(iter(op))]
    shard_dim = [d for d, v in op["numWkSlicesPerDim_"].items() if v == n]
    assert len(shard_dim) == 1
    ordinals = [
        op["coreIdToWkSlice_"][str(core)][shard_dim[0]] for core in range(sencores)
    ]
    assert sorted(ordinals) == [o for o in range(n) for _ in range(group_size)]

    expected = torch.compile(lambda x, y: x + y, dynamic=False)(
        a_cpu.to("spyre"), b_cpu.to("spyre")
    ).cpu()
    assert torch.equal(c.cpu(), expected)


@requires_emulation
@pytest.mark.parametrize("shape", [(4, 256, 24), (8, 512, 40)])
@expects_raise
def test_subcore_groups_reject_a_padded_shard_layout(launched, shape):
    """A shard whose default device layout pads (a non-stick-multiple
    innermost extent) cannot take a subcore group (#7159).

    The within-shard slice offset is computed against the unpadded
    row-major walk of the shard's local host shape, so a padded chunk
    would land offsets in the padding -- measured: silent wrong values.
    The same shapes at group size 1 stay bit-exact (the plain
    one-core-per-shard path never computes an offset).
    """

    n = 8
    sencores = num_shards()
    if sencores % n or sencores <= n:
        pytest.skip(f"needs SENCORES a multiple of {n} above {n} (got {sencores})")

    torch.manual_seed(0)
    a_cpu = torch.randn(*shape, dtype=torch.float16)
    a = _sharded(a_cpu, 1, n)

    with pytest.raises(RuntimeError, match="stick-dense shard"):
        torch.compile(lambda x: x * 2, dynamic=False)(a)


@requires_emulation
@expects_raise
def test_subcore_groups_reject_a_padded_broadcast_operand(launched):
    """A sharded broadcast operand whose own shard pads is rejected (#7159).

    The output of [16, 256, 64] + [16, 256, 1] (both Shard(1)) is dense, so
    the planner-side density gate on the output passes; the broadcast
    operand's [16, 32, 1] shard becomes device [32, 1, 16, 64] (32768
    device elements for 512 host) and its within-shard offset would land
    in the padding -- measured: 130940/262144 elements wrong, silently.
    The codegen's per-arg density gate (shard_bytes vs the local shape)
    catches every padded arg regardless of producer path.
    """

    n = 8
    sencores = num_shards()
    if sencores % n or sencores <= n:
        pytest.skip(f"needs SENCORES a multiple of {n} above {n} (got {sencores})")

    torch.manual_seed(0)
    a_cpu = torch.randn(16, 256, 64, dtype=torch.float16)
    b_cpu = torch.randn(16, 256, 1, dtype=torch.float16)
    a = _sharded(a_cpu, 1, n)
    b = _sharded(b_cpu, 1, n)

    with pytest.raises(RuntimeError, match="every sharded operand stick-dense"):
        torch.compile(lambda x, y: x * 2 + y, dynamic=False)(a, b)


@requires_emulation
def test_eager_ops_on_a_subcore_group():
    """The eager path is core-count agnostic: with a group of subcores per
    shard (#7159), clone, eager pointwise and the device-to-host copy are
    bit-exact (each shard is still one chunk worked by its owner)."""

    n = 8
    sencores = num_shards()
    if sencores % n or sencores <= n:
        pytest.skip(f"needs SENCORES a multiple of {n} above {n} (got {sencores})")

    # DL16-exact sources (integers below 1024, the suite convention): a
    # round-trip through the device rounds randn-scale values, so a CPU
    # reference would false-fail on healthy hardware.
    rows, cols = 16, 64 * n
    # Both operands and their sum stay whole numbers below 1024, the
    # DL16-exact range (see _box_source).
    a_cpu = (_box_source((rows, cols), torch.float16) % 500).to(torch.float16)
    b_cpu = (_box_source((rows, cols), torch.float16) % 500).to(torch.float16)
    a, b = _sharded(a_cpu, 1, n), _sharded(b_cpu, 1, n)

    cloned = a.clone()
    assert torch.spyre.is_sharded(cloned)
    assert torch.spyre.sharding_info(cloned).num_shards == n
    assert torch.equal(cloned.cpu(), a_cpu)

    c = a + b
    assert torch.spyre.is_sharded(c)
    assert torch.equal(c.cpu(), a_cpu + b_cpu)
