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

"""Dynamic (symbolic) shapes on sharded tensors (non-unified kernels).

A dimension made symbolic by ``torch._dynamo.mark_dynamic`` or by Dynamo's
automatic dynamic shapes (a second size of the same compiled function) is
admitted on a **non-shard** dim. The planner resolves the undeclared symbol to
the compile's size, as layout propagation and SDSC codegen already do, and the
Spyre layout guard -- including the per-shard byte count in the sharding key --
recompiles the graph for every size, so no binary is reused for another size.

A symbolic **shard** dim fails closed: every core's chunk and the pinned work
split divide that extent, which would need the per-shard extent as a runtime
argument that non-unified kernels do not pass. A declared
``tensor.to("spyre", dynamic=...)`` range shared with a sharded operand also
fails closed (a declared size is a ``for_each_tile`` trip count and sharded
storage has no per-maximum reservation).

The device tests need ``SENCORES`` in (8, 16) and ``FLEX_DEVICE=EMUL1p5`` at
process start; ``test_device_suite_in_emulation_shape`` re-runs this file in a
subprocess for each shape and mode (see device_suite.py).
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest
import sympy
import torch
from device_env import num_shards
from device_suite import make_device_suite_test, requires_emulation
from torch.distributed.tensor import Shard

import torch_spyre  # noqa: F401 - registers the spyre device
from torch_spyre._inductor import config as spyre_config
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.pass_utils import declared_dims
from torch_spyre._inductor.sharded_hbm import (
    ShardedPlacement,
    _concrete_size,
    _plain_pointwise_index,
    _pointwise_shard_dim,
    _reject_declared_dynamic_dims,
    _reject_symbolic_shard_dim,
    _same_extent,
    shard_box_offset_bytes,
)
from torch_spyre.execution import kernel_runner


def expects_raise(test):
    """Tag a rejection test (see tests/inductor/utils_inductor.py)."""
    test._expects_raise = True
    return test


test_device_suite_in_emulation_shape = make_device_suite_test(__file__)


@pytest.fixture(autouse=True)
def fresh_dynamo():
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


def _sharded(cpu: torch.Tensor, dim: int, n: int) -> torch.Tensor:
    return torch.spyre.to_sharded(cpu, Shard(dim), num_shards=n)


def _assert_one_non_unified_kernel(launched, n: int) -> None:
    """One non-unified kernel ran with one shard address per core."""
    assert len(launched) == 1, [d for d, _ in launched]
    code_dir, symbolic_args = launched[0]
    with open(os.path.join(code_dir, "sdsc_0.json")) as f:
        sdsc = json.load(f)
    op = sdsc[next(iter(sdsc))]
    dsc = op["dscs_"][0][next(iter(op["dscs_"][0]))]
    assert op["numCoresUsed_"] == n
    allocs = [t for t in dsc["scheduleTree_"] if t["nodeType_"] == "allocate"]
    non_unified = [a for a in allocs if a.get("nonUnifiedAllocInHBM_") is True]
    assert non_unified, allocs
    for alloc in non_unified:
        assert len(set(alloc["startAddressCoreCorelet_"]["data_"].values())) == n
    from torch_spyre._C import SymbolicArgKind

    shard_args = [a for a in symbolic_args if a.kind == SymbolicArgKind.kShardAddress]
    by_tensor: dict[int, set[int]] = {}
    for arg in shard_args:
        by_tensor.setdefault(arg.tensor_id, set()).add(arg.dim_index)
    assert by_tensor and all(dims == set(range(n)) for dims in by_tensor.values())


def _static_sharded(fn, args, n, lx_planning=False):
    """The same function on freshly sharded static inputs (no symbols)."""
    with spyre_config.patch(lx_planning=lx_planning):
        return torch.compile(fn, dynamic=False)(*args).cpu()


# ---------------------------------------------------------------------------
# Device tests: symbolic non-shard dims are admitted at 8 and 16 shards.
# ---------------------------------------------------------------------------

# name -> (shard dim, shape, symbolic non-shard dim)
_NON_SHARD_CASES = {
    "shard0_inner": (0, lambda n: (4 * n, 64), 1),
    "shard0_middle": (0, lambda n: (2 * n, 4, 64), 1),
    "shard1_outer": (1, lambda n: (4, 64 * n), 0),
}


@requires_emulation
@pytest.mark.parametrize("case", list(_NON_SHARD_CASES))
def test_compiled_add_with_symbolic_non_shard_dim(launched, case):
    """x + y with a symbolic non-shard dim compiles to one non-unified kernel,
    bit-exact, with the result keeping the placement."""
    dim, shape_of, mark_dim = _NON_SHARD_CASES[case]
    n = num_shards()
    torch.manual_seed(0)
    a_cpu = torch.randn(*shape_of(n), dtype=torch.float16)
    b_cpu = torch.randn(*shape_of(n), dtype=torch.float16)
    a, b = _sharded(a_cpu, dim, n), _sharded(b_cpu, dim, n)
    torch._dynamo.mark_dynamic(a, mark_dim)
    torch._dynamo.mark_dynamic(b, mark_dim)

    c = torch.compile(lambda x, y: x + y)(a, b)

    _assert_one_non_unified_kernel(launched, n)
    assert torch.spyre.is_sharded(c)
    info = torch.spyre.sharding_info(c)
    assert info.placement == Shard(dim) and info.num_shards == n
    expected = (a_cpu.to("spyre") + b_cpu.to("spyre")).cpu()
    assert torch.equal(c.cpu(), expected)
    # The same static inputs compile to the same values.
    static = _static_sharded(
        lambda x, y: x + y, (_sharded(a_cpu, dim, n), _sharded(b_cpu, dim, n)), n
    )
    assert torch.equal(c.cpu(), static)


@requires_emulation
@pytest.mark.parametrize(
    "fns",
    [
        # Broadcast operand along a symbolic non-shard dim.
        (
            lambda n: ((4 * n, 64), (4 * n, 1)),
            lambda x, y: x + y,
            [1, 1],
            True,
        ),
        # Box read of a symbolic non-shard dim.
        (lambda n: ((2 * n, 256),), lambda x: x[:, 64:128] + x[:, 64:128], [1], True),
        # Unit-dim view of a symbolic non-shard dim.
        (
            lambda n: ((4 * n, 128),),
            lambda x: x.unsqueeze(1) + x.unsqueeze(1),
            [1],
            True,
        ),
        # Shard-local reduction over a static dim, the other symbolic.
        (lambda n: ((4 * n, 4, 64),), lambda x: x.sum(dim=1), [1], True),
        # Cross-shard reduction with a symbolic non-shard dim.
        (lambda n: ((4 * n, 64),), lambda x: x.sum(dim=0), [1], False),
    ],
    ids=[
        "broadcast",
        "box",
        "unit_dim",
        "shard_local_reduction",
        "cross_shard_reduction",
    ],
)
def test_compiled_ops_with_symbolic_non_shard_dim(launched, fns):
    """The admitted op kinds keep working when a non-shard dim is symbolic."""
    shape_of, fn, mark_dims, out_sharded = fns
    n = num_shards()
    torch.manual_seed(1)
    cpu_inputs = [torch.randn(*shape, dtype=torch.float16) for shape in shape_of(n)]
    inputs = [
        _sharded(cpu, dim, n)
        for cpu, dim in zip(cpu_inputs, (0,) if len(cpu_inputs) == 1 else (0, 0))
    ]
    for tensor, mark_dim in zip(inputs, mark_dims):
        torch._dynamo.mark_dynamic(tensor, mark_dim)

    c = torch.compile(fn)(*inputs)

    _assert_one_non_unified_kernel(launched, n)
    assert torch.spyre.is_sharded(c) is out_sharded
    static = _static_sharded(
        fn,
        [_sharded(cpu, dim, n) for cpu, dim in zip(cpu_inputs, (0,) * len(cpu_inputs))],
        n,
    )
    assert torch.equal(c.cpu(), static)


@requires_emulation
@pytest.mark.parametrize("lx_planning", [False, True], ids=["hbm_pool", "lx"])
def test_compiled_chain_with_symbolic_non_shard_dim(launched, lx_planning):
    """A sharded chain whose intermediate stays in the bundle (HBM pool or LX,
    unified storage) keeps working with a symbolic non-shard dim."""
    n = num_shards()
    torch.manual_seed(2)
    a_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    b_cpu = torch.randn(4 * n, 64, dtype=torch.float16)
    a, b = _sharded(a_cpu, 0, n), _sharded(b_cpu, 0, n)
    torch._dynamo.mark_dynamic(a, 1)
    torch._dynamo.mark_dynamic(b, 1)

    def fn(x, y):
        return (x + y) * y

    with spyre_config.patch(lx_planning=lx_planning):
        c = torch.compile(fn)(a, b)

    assert len(launched) == 1, [d for d, _ in launched]
    assert torch.spyre.is_sharded(c)
    static = _static_sharded(
        fn, (_sharded(a_cpu, 0, n), _sharded(b_cpu, 0, n)), n, lx_planning=lx_planning
    )
    assert torch.equal(c.cpu(), static)


@requires_emulation
def test_auto_dynamic_non_shard_dim_recompiles_per_size(launched):
    """The same compiled function called at two non-shard sizes (auto-dynamic
    shapes) recompiles once per size and is correct at both; the layout guard
    and the sharding key's per-shard bytes keep the two binaries apart."""
    n = num_shards()
    torch.manual_seed(3)
    add = torch.compile(lambda x, y: x + y)
    results: dict[tuple, tuple[torch.Tensor, str]] = {}
    dirs: list[str] = []
    for cols in (64, 128, 64):
        a_cpu = torch.randn(4 * n, cols, dtype=torch.float16)
        b_cpu = torch.randn(4 * n, cols, dtype=torch.float16)
        launched.clear()
        c = add(_sharded(a_cpu, 0, n), _sharded(b_cpu, 0, n))
        _assert_one_non_unified_kernel(launched, n)
        dirs.append(launched[0][0])
        assert torch.equal(c.cpu(), (a_cpu.to("spyre") + b_cpu.to("spyre")).cpu())
        results[cols] = (c.cpu(), launched[0][0])

    # Two sizes compile two binaries, and back at the first size the first
    # binary is reused: the layout guard and sharding key keep sizes apart.
    assert dirs[0] == dirs[2] and dirs[0] != dirs[1]
    assert results[64][0].shape == (4 * n, 64)
    assert results[128][0].shape == (4 * n, 128)


# Mixed matmuls with a plain (unsharded) replica: the replica's dynamic
# non-shard dim appears in its read index as a stride coefficient, which the
# reduction's unsharded-read guard must not mistake for a foreign symbol.
_MIXED_MM_CASES = {
    # Row-parallel: x Shard(0), plain weight [K, N] with N symbolic.
    "row_parallel": (
        lambda n: ((4 * n, 64), (64, 512)),
        (0, None),
        (None, 1),
        Shard(0),
        lambda n: (4 * n, 512),
    ),
    # Column-parallel: plain input [M, K] with K symbolic, W Shard(1) whose
    # non-shard K dim is symbolic too (the matmul ties them).
    "column_parallel": (
        lambda n: ((4, 64), (64, 64 * n)),
        (None, 1),
        (1, 0),
        Shard(1),
        lambda n: (4, 64 * n),
    ),
}


@requires_emulation
@pytest.mark.parametrize("case", list(_MIXED_MM_CASES))
def test_mixed_mm_replica_with_symbolic_non_shard_dim(launched, case):
    """A mixed matmul (row- or column-parallel, one plain replica operand)
    compiles when a non-shard dim of the replica is symbolic, bit-exact with
    the static sharded result."""
    shape_of, dims, mark_dims, out_placement, out_shape_of = _MIXED_MM_CASES[case]
    n = num_shards()
    torch.manual_seed(7)
    cpu_inputs = [torch.randn(*shape, dtype=torch.float16) for shape in shape_of(n)]
    inputs = []
    for cpu, dim, mark_dim in zip(cpu_inputs, dims, mark_dims):
        tensor = _sharded(cpu, dim, n) if dim is not None else cpu.to("spyre")
        if mark_dim is not None:
            torch._dynamo.mark_dynamic(tensor, mark_dim)
        inputs.append(tensor)

    c = torch.compile(lambda a, b: torch.mm(a, b))(*inputs)

    _assert_one_non_unified_kernel(launched, n)
    assert torch.spyre.is_sharded(c)
    assert c.shape == out_shape_of(n)
    assert torch.spyre.sharding_info(c).placement == out_placement
    static_inputs = [
        _sharded(cpu, dim, n) if dim is not None else cpu.to("spyre")
        for cpu, dim in zip(cpu_inputs, dims)
    ]
    expected = torch.compile(lambda a, b: torch.mm(a, b), dynamic=False)(
        *static_inputs
    ).cpu()
    assert torch.equal(c.cpu(), expected)


# ---------------------------------------------------------------------------
# Fail-closed limits.
# ---------------------------------------------------------------------------


@requires_emulation
@expects_raise
@pytest.mark.parametrize(
    "shape_of,dim,mark_dim",
    [
        (lambda n: (4 * n, 64), 0, 0),
        (lambda n: (4, 64 * n), 1, 1),
    ],
    ids=["shard0", "shard1"],
)
def test_symbolic_shard_dim_fails_at_compile(shape_of, dim, mark_dim):
    """A symbolic shard extent needs the per-shard size as a runtime argument,
    which non-unified kernels do not pass: fail closed naming the limit."""
    n = num_shards()
    torch.manual_seed(4)
    a = _sharded(torch.randn(*shape_of(n), dtype=torch.float16), dim, n)
    torch._dynamo.mark_dynamic(a, mark_dim)

    with pytest.raises(
        RuntimeError,
        match=r"shard dim to have a static extent.*runtime argument",
    ):
        torch.compile(lambda x: x + x)(a)


@requires_emulation
@expects_raise
def test_bounded_non_shard_dim_without_declaration_fails_at_compile():
    """A mark_dynamic(max=...) non-shard dim has a finite maximum but no
    to("spyre", dynamic=...) declaration, so the existing SDSC gate refuses it
    rather than sizing geometry at an unreserved maximum."""
    n = num_shards()
    torch.manual_seed(5)
    a = _sharded(torch.randn(4 * n, 64, dtype=torch.float16), 0, n)
    torch._dynamo.mark_dynamic(a, 1, min=64, max=128)

    with pytest.raises(RuntimeError, match="finite maximum .* no declaration"):
        torch.compile(lambda x: x + x)(a)


@requires_emulation
@expects_raise
def test_declared_dynamic_range_on_sharded_op_fails_at_compile():
    """A declared dynamic range shared by a sharded operand and an undeclared
    one fails closed at the mixed-declaration gate (round-tripping the
    geometry at the declared maximum would overrun the undeclared shard)."""
    n = num_shards()
    torch.manual_seed(6)
    a = _sharded(torch.randn(64, 64 * n, dtype=torch.float16), 1, n)
    torch._dynamo.mark_dynamic(a, 0)
    b = torch.randn(64, 64 * n, dtype=torch.float16).to(
        "spyre", dynamic={0: {"min": 64, "max": 128, "granularity": 64}}
    )

    def fn(x, y):
        rows = x.shape[0]
        torch._check(rows >= 64)
        torch._check(rows <= 128)
        torch._check(rows % 64 == 0)
        return x + y

    with pytest.raises(RuntimeError, match=r"declared with tensor\.to"):
        torch.compile(fn)(a, b)


@requires_emulation
@expects_raise
def test_declared_dynamic_plain_mm_input_fails_at_compile():
    """A declared dynamic range on the plain input of a column-parallel
    matmul -- independent of the sharded weight's dims, so the mixture gate
    does not fire -- is rejected by the sharded planner itself: non-unified
    kernels do not support a declared range on sharded operands."""
    n = num_shards()
    torch.manual_seed(6)
    w = _sharded(torch.randn(64, 64 * n, dtype=torch.float16), 1, n)
    x = torch.randn(512, 64, dtype=torch.float16).to(
        "spyre", dynamic={0: {"min": 64, "max": 1024, "granularity": 64}}
    )

    with pytest.raises(RuntimeError, match="declared dynamic range"):
        torch.compile(lambda a, b: torch.mm(a, b))(x, w)


# ---------------------------------------------------------------------------
# Host unit tests (no device): symbolic (assumption-mismatched) sizes.
# ---------------------------------------------------------------------------


def _graph_with_hints(hints: dict[str, int], sizes: dict | None = None):
    """A minimal V.graph stand-in for concretizing undeclared size symbols."""
    from torch._inductor.virtualized import V

    def optimization_hint(expr):
        key = str(expr)
        if key not in hints:
            raise ValueError(f"no hint for {key}")
        return hints[key]

    def get_buffer(name):
        if not sizes or name not in sizes:
            return None
        return SimpleNamespace(
            get_size=lambda s=tuple(sizes[name]): list(s),
            get_dtype=lambda: torch.float16,
        )

    graph = SimpleNamespace(
        sizevars=SimpleNamespace(optimization_hint=optimization_hint),
        get_buffer=get_buffer,
    )
    return graph, V.set_graph_handler(graph)


def test_same_extent_compares_symbols_across_assumption_sources():
    """The same dynamic symbol reaches the planner with different sympy
    assumptions from op sizes, dependency ranges and layouts; it is the same
    extent once resolved to the compile's hint."""
    plain = sympy.Symbol("s27", integer=True, nonnegative=True)
    pos = sympy.Symbol("s27", integer=True, positive=True)
    _graph, ctx = _graph_with_hints({"s27": 64})
    with ctx:
        assert _same_extent(plain, pos)
        assert _same_extent(sympy.Integer(64), plain)
        assert not _same_extent(sympy.Symbol("s28"), plain)


def test_plain_pointwise_index_admits_a_symbolic_non_shard_dim():
    """The write walk of shape [32, s27] is d0*s27 + d1 with stride s27: the
    size symbol in the coefficient and the assumption-mismatched range extent
    both resolve to the compile's size."""
    plain = sympy.Symbol("s27", integer=True, nonnegative=True)
    pos = sympy.Symbol("s27", integer=True, positive=True)
    r = sympy.Symbol("d0", integer=True, nonnegative=True)
    c = sympy.Symbol("d1", integer=True, nonnegative=True)
    index = pos * r + c
    _graph, ctx = _graph_with_hints({"s27": 64})
    with ctx:
        dims = _plain_pointwise_index(
            "buf0", index, {r: sympy.Integer(32), c: pos}, [32, plain], "write"
        )
    assert dims == {0: r, 1: c}


def test_plain_pointwise_index_rejects_a_constant_offset_with_symbolic_stride():
    """A symbolic stride does not admit a reindexed (offset) walk."""
    plain = sympy.Symbol("s27", integer=True, nonnegative=True)
    r = sympy.Symbol("d0", integer=True, nonnegative=True)
    c = sympy.Symbol("d1", integer=True, nonnegative=True)
    index = plain * r + c + 1
    _graph, ctx = _graph_with_hints({"s27": 64})
    with ctx, pytest.raises(Unsupported, match="relayout or reindexing"):
        _plain_pointwise_index(
            "buf0", index, {r: sympy.Integer(32), c: plain}, [32, plain], "write"
        )


def test_shard_box_offset_bytes_with_symbolic_non_shard_dim():
    """A box read's offset with a symbolic non-shard size equals the offset
    computed at the size it resolves to (the same offset the concrete layout
    gives)."""
    s = sympy.Symbol("s27", integer=True, nonnegative=True)
    r = sympy.Symbol("d0", integer=True, nonnegative=True)
    c = sympy.Symbol("d1", integer=True, nonnegative=True)
    placement = ShardedPlacement(0, 8, 0)
    _graph, ctx = _graph_with_hints({"s27": 256})
    with ctx:
        symbolic = shard_box_offset_bytes(
            "buf0", [32, s], torch.float16, placement, s * r + c + 64
        )
        concrete = shard_box_offset_bytes(
            "buf0",
            [32, 256],
            torch.float16,
            placement,
            sympy.Integer(256) * r + c + 64,
        )
    assert symbolic == concrete == 512


def test_pointwise_shard_dim_symbolic_non_shard_unit_dim_view():
    """An interior unit-dim view does not depend on a symbolic non-shard dim's
    extent, and its layout check resolves the symbol to the compile's size."""
    s = sympy.Symbol("s27", integer=True, nonnegative=True)
    _graph, ctx = _graph_with_hints({"s27": 64})
    with ctx:
        got = _pointwise_shard_dim("buf0", "y", [32, s], [32, 1, s], 0, torch.float16)
    assert got == 0


def test_symbolic_shard_dim_gate_rejects_shard_dim_only():
    """The planner's shard-dim gate rejects a symbolic extent on the shard dim
    and admits one on a non-shard dim."""
    s = sympy.Symbol("s27", integer=True, nonnegative=True)
    graph, _ctx = _graph_with_hints({}, sizes={"a": [s, 64], "b": [32, s]})
    placement = ShardedPlacement(0, 8, 0)
    reads = [SimpleNamespace(name="a")]
    with pytest.raises(Unsupported, match="shard dim to have a static extent"):
        _reject_symbolic_shard_dim(
            "buf0", graph, placement, reads, {"a": placement}, [s, 64]
        )
    # Non-shard symbolic: admitted (does not raise).
    placement_b = ShardedPlacement(0, 8, 0)
    _reject_symbolic_shard_dim(
        "buf0",
        graph,
        placement_b,
        [SimpleNamespace(name="b")],
        {"b": placement_b},
        [32, s],
    )


def test_declared_dynamic_dim_gate_rejects_and_undeclared_passes():
    """A declared to("spyre", dynamic=...) symbol is rejected; an undeclared
    mark_dynamic symbol is admitted."""
    declared = sympy.Symbol("s0", integer=True, nonnegative=True)
    plain = sympy.Symbol("s27", integer=True, nonnegative=True)
    graph, _ctx = _graph_with_hints({}, sizes={"a": [32, declared], "b": [32, plain]})
    with declared_dims({"s0": (32, 128, 32)}):
        with pytest.raises(Unsupported, match="declared dynamic range"):
            _reject_declared_dynamic_dims(
                "buf0", graph, [32, declared], [SimpleNamespace(name="a")]
            )
        # An undeclared symbol passes even while another symbol is declared.
        _reject_declared_dynamic_dims(
            "buf0", graph, [32, plain], [SimpleNamespace(name="b")]
        )


def test_concretization_rejects_unbacked_symbols():
    """An unbacked (data-dependent) symbol has no compile-time size: the
    concretization helpers must raise instead of taking optimization_hint's
    unbacked fallback (8192)."""
    unbacked = sympy.Symbol("u0", integer=True, positive=True)
    with pytest.raises(Unsupported, match="unbacked symbol"):
        _concrete_size([32, unbacked])
    with pytest.raises(Unsupported, match="unbacked symbol"):
        _same_extent(unbacked, 32)
    with pytest.raises(Unsupported, match="unbacked symbol"):
        _same_extent(unbacked, unbacked)
