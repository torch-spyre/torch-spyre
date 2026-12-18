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

"""The MoE block on sharded tensors: the per-expert MLP in ONE compiled
graph, and the router on sharded input via unified-gather.

Milestones A and B of the sharded-MoE epic (#6162 / #6985): the compute the
dispatch/combine milestone (C) will feed.

Milestone A -- the per-expert MLP, ``y = act(x @ W1) @ W2``:

- the 2-D form a token-major graph sees: a column-parallel mm (W1 sharded
  on its output dim), the activation on the N-sharded intermediate, then a
  row-parallel mm (W2 sharded on its contraction dim) whose result is
  ordinary, like any cross-core combine result. The chain crosses the
  N-sharded-to-K-sharded transition between W1's output and W2's input
  inside one graph;
- the 3-D batched-expert form: x, W1, W2 all [E*n, ...] Shard(0), the
  #6174 expert-GEMM shape, chained through the activation on a sharded
  intermediate (#6631).

Milestone B -- the router (RFC 5979): the sharded activation is gathered to
one unified copy through the whole-tensor copy (the merged direction runs
through the host), and the router -- softmax mm + topk -- runs unchanged on
the unified path in its own graph. The RFC's list-build ops
(``non_zero_pos_to_idx``, ``count_non_zero_div_ceil``, ``is_any_non_zero``)
are merged in DeepTools but have no torch-spyre op frontends, so the
expert-view routing metadata (the per-expert token lists, addresses and
tile counts milestone C's dispatch join consumes) is assembled on the host
from the device router output -- the same precedent as
``compute_grouped_mm_routing_tables``.

MLP inputs are small integers and multiples of 1/8, exact in fp16/DL16, so
MLP comparisons are ``torch.equal``. Router scores are well separated by
construction (a tied topk order is implementation-defined); the selected
experts match exactly and the score values within the DL16 tolerance (the
device's logits carry one fraction bit fewer than fp16).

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
    result stays sharded on the expert dim, ready for the combine. The
    activation's committed layout is a device-dim permutation of its
    default (nonstick_dim_order's matmul perf reorder), so this test is
    the e2e exercise of the chunk-addressing permutation admission for
    internal intermediates: without it the graph fails closed at the
    layout gate."""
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


# ---------------------------------------------------------------------------
# Milestone B: the router on sharded input via unified-gather (RFC 5979).
# ---------------------------------------------------------------------------


def _router_inputs(t: int, d: int, e: int, seed: int = 0):
    """Well-separated router inputs: token t's activation is basis vector
    t % d and the router weight row i is a half-unit-spaced pattern, so every
    token's logits are spaced ~0.5 apart and the topk order is deterministic.
    Continuous random scores tie at ~1e-6 over T rows, and the topk order
    under a tie is implementation-defined -- the first smoke's small-integer
    logits tied exactly and the indices differed for that reason alone."""
    x = torch.zeros(t, d, dtype=torch.float16)
    x[torch.arange(t), torch.arange(t) % d] = 1.0
    generator = torch.Generator().manual_seed(seed)
    noise = (torch.randn(d, e, generator=generator) * 0.05).to(torch.float16)
    i = torch.arange(d).unsqueeze(1)
    j = torch.arange(e).unsqueeze(0)
    w = (((i * 7 + j * 3) % e).to(torch.float16) - e / 2) * 0.5 + noise
    return x, w


def _expert_view(
    top_indices: torch.Tensor, t: int, num_experts: int, k: int, tile: int
):
    """The RFC 5979 expert-view routing metadata, assembled on the host.

    The RFC builds this on device with ``non_zero_pos_to_idx`` (A11),
    ``count_non_zero_div_ceil`` (A12) and the scatter (A17b); those ops are
    merged in DeepTools but have no torch-spyre frontends, so this follows
    the ``compute_grouped_mm_routing_tables`` precedent instead (host
    assembly from the router output). Returns:

    - ``tok_dst [num_experts, tiles * tile]`` int32: each expert's routed
      token ids in token order, padded past its count with the pad token
      ``t`` (every expert gets at least one all-pad tile, RFC A17a/A12);
    - ``addr_k [t, k]`` int32: for each token, the flat slot addresses of
      its k entries in ``tok_dst`` (the token view, RFC A15);
    - ``nc [num_experts]`` int32: per-expert tile counts, ``max(1, ceil)``.
    """
    # Two passes: the row width must be fixed before any address is
    # computed (a grown list would invalidate earlier flat addresses).
    counts = torch.zeros(num_experts, dtype=torch.int64)
    for token in range(t):
        for slot in range(k):
            counts[int(top_indices[token, slot])] += 1
    width = max(1, int(counts.max()))
    width = -(-width // tile) * tile  # round up to a whole tile
    tok_dst = torch.full((num_experts, width), t, dtype=torch.int32)
    addr_k = torch.zeros(t, k, dtype=torch.int32)
    fill = torch.zeros(num_experts, dtype=torch.int64)
    for token in range(t):
        for slot in range(k):
            expert = int(top_indices[token, slot])
            pos = int(fill[expert])
            tok_dst[expert, pos] = token
            addr_k[token, slot] = expert * width + pos
            fill[expert] += 1
    nc = torch.maximum((counts + tile - 1) // tile, torch.ones_like(counts)).to(
        torch.int32
    )
    return tok_dst, addr_k, nc


@requires_emulation
def test_router_on_sharded_input_via_unified_gather(launched):
    """Milestone B: the sharded activation is gathered to one unified copy
    through the whole-tensor copy (the merged direction runs through the
    host), and the RFC's router -- softmax mm + topk -- runs unchanged on
    the unified path in its own compiled graph. The selected experts match
    the CPU reference exactly; the score values carry the DL16 tolerance
    (the device's logits have one fraction bit fewer than fp16, so a score
    may shift by the logit spacing times the score, < 2e-3, while the score
    gap itself is ~0.06)."""
    n = num_shards()
    t_per_shard, d, e, k = 64, 64, 16, 2
    t = t_per_shard * n
    x_cpu, w_cpu = _router_inputs(t, d, e)
    x = _sharded(x_cpu, 0, n)
    w = w_cpu.to("spyre")

    # The gather: sharded -> host -> one unified copy. The emulation's fp16
    # last-bit DMA difference means the reference is computed from the
    # gathered bytes (the same round trip the sharding suite uses).
    x_gathered = x.to("cpu")
    x_unified = x_gathered.to("spyre")
    assert not torch.spyre.is_sharded(x_unified)
    assert torch.equal(x_unified.to("cpu"), x_gathered)

    def router(a, b):
        scores = torch.softmax(a @ b, dim=-1, dtype=torch.float32)
        return torch.topk(scores, k, dim=-1)

    values, indices = torch.compile(router, dynamic=False)(x_unified, w)

    # The whole router -- mm, softmax, topk -- is one kernel launch.
    assert len(launched) == 1, launched

    ref_scores = torch.softmax((x_gathered @ w_cpu).to(torch.float32), dim=-1)
    ref_values, ref_indices = torch.topk(ref_scores, k, dim=-1)
    # The scores must be well separated, or the comparison below says
    # nothing about the topk itself.
    srt = ref_scores.sort(dim=-1).values
    assert (srt[:, -k] - srt[:, -k - 1]).min().item() > 1e-3

    values_cpu, indices_cpu = values.to("cpu"), indices.to("cpu")
    assert torch.equal(indices_cpu, ref_indices)
    assert (values_cpu - ref_values).abs().max().item() < 2e-3


@requires_emulation
def test_router_routing_metadata_assembles_the_expert_view():
    """The router output becomes milestone C's dispatch-join consumables:
    the expert-view token lists (tok_dst), the per-token slot addresses
    (addr_k) and the per-expert tile counts (nc), per RFC 5979's A11-A17
    shapes. Assembled on the host because the RFC's list-build ops have no
    torch-spyre frontends yet; checked against the routing itself, not just
    self-consistency: every (token, expert) pair appears exactly once, each
    expert's list holds exactly its routed tokens, and the pad slots hold
    the pad token."""
    n = num_shards()
    t_per_shard, d, e, k = 64, 64, 16, 2
    t = t_per_shard * n
    tile = 8
    x_cpu, w_cpu = _router_inputs(t, d, e)
    x = _sharded(x_cpu, 0, n)
    x_unified = x.to("cpu").to("spyre")

    _, indices = torch.compile(
        lambda a, b: torch.topk(
            torch.softmax(a @ b, dim=-1, dtype=torch.float32), k, dim=-1
        ),
        dynamic=False,
    )(x_unified, w_cpu.to("spyre"))
    top = indices.to("cpu").to(torch.int64)

    tok_dst, addr_k, nc = _expert_view(top, t, e, k, tile)

    # Round trip through addr_k: each token's k addresses point at its own
    # id in its expert's list (the token view of the expert view).
    flat = tok_dst.reshape(-1)
    for token in range(t):
        for slot in range(k):
            assert int(flat[int(addr_k[token, slot])]) == token

    # Every (token, expert) pair exactly once across the lists.
    pairs = sorted((tk, int(top[tk, slot])) for tk in range(t) for slot in range(k))
    listed = sorted(
        (int(tok_dst[expert, pos]), expert)
        for expert in range(e)
        for pos in range(int((tok_dst[expert] != t).sum()))
    )
    assert pairs == listed

    # Counts and tiles: nc is ceil(count/tile) with a floor of 1, the pad
    # slots past each count hold the pad token, and no expert overflows.
    for expert in range(e):
        count = int((tok_dst[expert] != t).sum())
        assert int(nc[expert]) == max(1, -(-count // tile))
        if count < tok_dst.shape[1]:
            assert bool((tok_dst[expert, count:] == t).all())


# ---------------------------------------------------------------------------
# Milestone C1: dispatch/combine as routing-matrix matmuls against a
# contraction-sharded activation, with a Replicate()d routing matrix.
# ---------------------------------------------------------------------------


def _routing_block_inputs(n, experts_per_shard=2, slots=64, d=64, seed=3):
    """Host-side dispatch + routing metadata for the block tests.

    Returns the CPU tensors: the dispatched activation x_e [E, W, d] (each
    expert's routed token rows, zero pad rows for the pad token), the
    expert weights, the per-expert token masks A_b [E, T, W] (A_b[e, t, s]
    = 1 iff expert e's slot s holds token t), and the shared-expert
    residual."""
    e = experts_per_shard * n
    t = slots * n
    inner = 4 * d
    generator = torch.Generator().manual_seed(seed)
    tok = torch.randint(0, t, (e, slots), generator=generator)
    x_cpu = _sign((t, d))
    x_pad = torch.cat([x_cpu, torch.zeros(1, d, dtype=torch.float16)])
    x_e = x_pad[tok.reshape(-1).long()].reshape(e, slots, d).clone()
    w1 = _sign((e, d, inner), seed=1)
    w2 = _eighths((e, inner, d), seed=2)
    a_b = torch.zeros(e, t, slots, dtype=torch.float16)
    a_b[torch.arange(e).unsqueeze(1), tok, torch.arange(slots)] = 1.0
    residual = _sign((t, d), seed=5) * 0.125
    return x_e, w1, w2, a_b, residual


@requires_emulation
@expects_raise
def test_routing_matrix_mm_rejects_a_plain_operand():
    """Fail closed: only a Replicate()d operand is admitted opposite the
    contraction-sharded one. A plain unified tensor keeps the row-parallel
    rejection -- its layout must not be sliced per core."""
    n = num_shards()
    f_per_shard, d, t = 128, 64, 512
    y_e_cpu = _sign((f_per_shard * n, d), seed=2)
    y_e = _sharded(y_e_cpu, 0, n)
    a_cpu = torch.zeros(t, f_per_shard * n, dtype=torch.float16)
    a_cpu[torch.arange(t), (torch.arange(t) * 2) % (f_per_shard * n)] = 1.0

    with pytest.raises(RuntimeError, match="or a Replicate..d operand opposite it"):
        torch.compile(lambda a, z: torch.mm(a, z), dynamic=False)(
            a_cpu.to("spyre"), y_e
        )


@requires_emulation
@expects_raise
def test_batch_sharded_bmm_rejects_a_plain_operand_walking_the_shard_dim():
    """Fail closed: a PLAIN unified operand of a batch-sharded matmul whose
    read index walks the shard dim keeps its rejection. The relaxation that
    admits a walked shard dim is for Replicate()d operands only -- the one
    unified copy a replica is has no per-core shard boundaries to misread;
    a plain operand would need a different slice per core, which the
    unified address model cannot express."""
    n = num_shards()
    experts_per_shard, t, d, f = 2, 64, 64, 128
    e = experts_per_shard * n
    x = _sharded(_sign((e, t, d)), 0, n)
    w = _sign((e, d, f), seed=1).to("spyre")

    with pytest.raises(RuntimeError, match="its index walks the shard dim"):
        torch.compile(lambda a, b: torch.bmm(a, b), dynamic=False)(x, w)


@requires_emulation
def test_batch_sharded_bmm_admits_a_replica_walking_the_shard_dim(launched):
    """The positive side of the relaxation the rejection above pins: a
    Replicate()d batched operand of a batch-sharded bmm whose read index
    walks the shard dim is admitted. A replica is ONE unified copy with
    no per-core shard boundaries to misread, so each core slicing its
    batch slice of it through the unified address model is ordinary
    addressing. The 3-D dispatch form: a batched routing matrix
    A_b [E, T, W] Replicate()d against expert-major activations
    y_e [E, W, d] Shard(0), each token gathering its routed experts'
    rows. The routing matrix VARIES PER EXPERT (the column index depends
    on the batch index e), so a core reading the wrong batch slice of
    the replica produces wrong values -- the batch slice is the one
    thing this relaxation must get right. Bit-exact against CPU at 8
    and 16 shards (a 0/1 routing matrix and +-1 activations keep every
    partial sum exact)."""
    n = num_shards()
    experts_per_shard, t, w, d = 4, 64, 128, 64
    e = experts_per_shard * n
    y_e_cpu = _sign((e, w, d), seed=2)
    y_e = _sharded(y_e_cpu, 0, n)
    a_cpu = torch.zeros(e, t, w, dtype=torch.float16)
    a_cpu[
        torch.arange(e).unsqueeze(1),
        torch.arange(t),
        (torch.arange(t) * 2 + 5 * torch.arange(e).unsqueeze(1)) % w,
    ] = 1.0
    a_b = torch.spyre.to_sharded(a_cpu, Replicate())

    y = torch.compile(lambda a, z: torch.bmm(a, z), dynamic=False)(a_b, y_e)

    assert len(launched) == 1, launched
    assert torch.spyre.is_sharded(y)
    info = torch.spyre.sharding_info(y)
    assert info.placement == Shard(0) and info.num_shards == n
    assert torch.equal(y.cpu(), torch.bmm(a_cpu, y_e_cpu))


@requires_emulation
@expects_raise
def test_routing_matrix_mm_rejects_a_computed_operand():
    """Fail closed: the routing matrix must be a graph input or constant
    (the #6625 replica rule) -- a matrix computed in the graph has no
    fixed unified copy to slice."""
    n = num_shards()
    f_per_shard, d, t = 128, 64, 512
    y_e_cpu = _sign((f_per_shard * n, d), seed=2)
    y_e = _sharded(y_e_cpu, 0, n)
    a_cpu = torch.zeros(t, f_per_shard * n, dtype=torch.float16)
    a_cpu[torch.arange(t), (torch.arange(t) * 2) % (f_per_shard * n)] = 1.0
    a = torch.spyre.to_sharded(a_cpu, Replicate())

    with pytest.raises(RuntimeError, match="scalar constant or a graph input"):
        torch.compile(lambda a, z: torch.mm(a * 2, z), dynamic=False)(a, y_e)


@requires_emulation
@expects_raise
@pytest.mark.parametrize("locality", ["hbm_group", "core"])
def test_routing_matrix_mm_rejects_a_localized_replica_operand(locality):
    """Fail closed: a per-core or per-HBM-group Replicate() routing matrix
    cannot be sliced along the contraction dim (each core starts at its own
    copy's first byte, not its K slice)."""
    n = num_shards()
    f_per_shard, d, t = 128, 64, 512
    y_e_cpu = _sign((f_per_shard * n, d), seed=2)
    y_e = _sharded(y_e_cpu, 0, n)
    a_cpu = torch.zeros(t, f_per_shard * n, dtype=torch.float16)
    a_cpu[torch.arange(t), (torch.arange(t) * 2) % (f_per_shard * n)] = 1.0
    a = torch.spyre.to_sharded(a_cpu, Replicate(), locality=locality)

    with pytest.raises(RuntimeError, match="shard it with Shard.d. instead"):
        torch.compile(lambda a_mat, z: torch.mm(a_mat, z), dynamic=False)(a, y_e)


@requires_emulation
def test_combine_routing_matrix_mm_matches_cpu(launched):
    """The combine as a routing-matrix matmul: y = A @ y_e with A [T, F]
    Replicate()d (host-built 0/1 routing matrix) against y_e [F, d]
    Shard(0), the expert-major GEMM output whose shard dim IS the matmul's
    contraction dim. Each core multiplies its K slice of y_e against its K
    slice of the one replicated copy, and the ring combines the partials;
    the result is ordinary, like any cross-core combine result."""
    n = num_shards()
    f_per_shard, d, t = 128, 64, 512
    y_e_cpu = _sign((f_per_shard * n, d), seed=2)
    y_e = _sharded(y_e_cpu, 0, n)
    a_cpu = torch.zeros(t, f_per_shard * n, dtype=torch.float16)
    a_cpu[torch.arange(t), (torch.arange(t) * 2) % (f_per_shard * n)] = 1.0
    a_cpu[torch.arange(t), (torch.arange(t) * 2 + 7) % (f_per_shard * n)] = 1.0
    a = torch.spyre.to_sharded(a_cpu, Replicate())

    y = torch.compile(lambda a_, z: torch.mm(a_, z), dynamic=False)(a, y_e)

    assert len(launched) == 1, launched
    assert not torch.spyre.is_sharded(y)
    assert torch.equal(y.cpu(), a_cpu @ y_e_cpu)


@requires_emulation
def test_dispatch_routing_matrix_mm_matches_cpu(launched):
    """The dispatch direction is the same matmul: x_e = R @ x with R [F, T]
    Replicate()d against the token-sharded activation x [T, d] Shard(0)
    (x's shard dim is the contraction dim). The ring result is ordinary
    [F, d] -- device-side dispatch into SHARDED storage additionally needs
    a reduce-scatter ring variant (see #6985), so milestone C1 keeps the
    dispatch itself host-side; this test pins the matmul direction."""
    n = num_shards()
    t_per_shard, d, f = 64, 64, 1024
    x_cpu = _sign((t_per_shard * n, d))
    x = _sharded(x_cpu, 0, n)
    r_cpu = torch.zeros(f, t_per_shard * n, dtype=torch.float16)
    r_cpu[torch.arange(f), (torch.arange(f) * 3) % (t_per_shard * n)] = 1.0
    r = torch.spyre.to_sharded(r_cpu, Replicate())

    x_e = torch.compile(lambda m, z: torch.mm(m, z), dynamic=False)(r, x)

    assert len(launched) == 1, launched
    assert not torch.spyre.is_sharded(x_e)
    assert torch.equal(x_e.cpu(), r_cpu @ x_cpu)


@requires_emulation
def test_moe_block_with_device_combine_matches_cpu(launched):
    """Milestone C1's assembly: the whole MoE block in ONE compiled graph.

    Host-side dispatch (x_e built from the routing, to_sharded) -> the
    milestone-A batched-expert MLP (both GEMMs Shard(0), activation on the
    sharded intermediate) -> the device-side combine: bmm(A_b, y_e) with
    A_b [E, T, W] Replicate()d (the per-expert token masks) against the
    batch-sharded y_e -- each core masks its own experts' outputs, the
    replica sliced per core on the batch dim -- then sum(0) over the shard
    dim through the cross-shard ring (#6206), then the residual add
    against a Replicate()d shared output. Bit-exact vs CPU; the combine
    needs no reshape of the sharded GEMM output (an in-graph reshape of
    sharded storage fails closed, measured), which is why the combine is a
    bmm over the expert dim rather than an mm over the flattened [F, d]."""
    n = num_shards()
    x_e_cpu, w1_cpu, w2_cpu, a_b_cpu, r_cpu = _routing_block_inputs(n)
    e, slots, d = x_e_cpu.shape
    x_e = _sharded(x_e_cpu, 0, n)
    w1 = _sharded(w1_cpu, 0, n)
    w2 = _sharded(w2_cpu, 0, n)
    a_b = torch.spyre.to_sharded(a_b_cpu, Replicate())
    r = torch.spyre.to_sharded(r_cpu, Replicate())

    def block(a, b, c, m, s_):
        y_e = torch.relu(torch.bmm(a, b)) @ c
        return torch.bmm(m, y_e).sum(0) + s_

    y = torch.compile(block, dynamic=False)(x_e, w1, w2, a_b, r)

    ref = torch.relu(torch.bmm(x_e_cpu, w1_cpu)) @ w2_cpu
    ref = torch.bmm(a_b_cpu, ref).sum(0) + r_cpu
    assert len(launched) == 1, launched
    assert not torch.spyre.is_sharded(y)
    assert torch.equal(y.cpu(), ref)
