# Copyright 2025 The Torch-Spyre Authors.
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

"""Lowering tests for `for_each_tile`: the loop must reach a `while_loop`, and copy nothing.

Twelve cases:

  A     tile M as a map: step `i` takes a row band of X, sees Y whole, and its result
        tile is laid along dim 0 of the output. The map level in its smallest form.
  B     the same loop with the tiles landing along dim 1 instead (N tiled, X invariant),
        which is what makes `scan`'s dim-0 stack cost a second full-size copy.
  C     split-K matmul: co-indexed `dims=(-1, 0)` on the shared axis, carry accumulates.
        A plain-`scan` formulation has to copy the whole operand to manufacture a
        leading tile axis; this one does not, which is exactly the HBM traffic working
        set reduction exists to remove.
  D     the same matmul with several axes tiled at once -- (M,K), (K,N), (M,K,N) at equal
        and at mixed tile sizes -- one while_loop level per axis, nested map around
        reduction. Variants through one nest builder.
  E     case D's (M,K) nest again, as the readable reference for what map mode costs next
        to a reduction: the tile counter carry, the tile write, and the fold that is free
        at `out_dim=0`.
  F     split-K whose carry is `(counter, acc)`, with a closed-over `Z` indexed by the
        counter each step: how a body learns its own tile index without a tile spec.
  G     flash attention's inner KV loop alone: one level, a 3-leaf `(m, denom, acc)`
        online-softmax carry, Q closed over whole. The multi-leaf reduction carry in
        isolation, and the shape whose carry reaches `scan` untouched -- neither map mode
        nor the counter workaround applies. Costs nothing at all.
  PA_B  a miniature paged attention with both of the body's matmuls tiled along their
        contraction axis, i.e. case C nested inside a page loop: three while_loop levels
        in one kernel.
  PA_C  PA_B stripped to a single page, so the page loop is gone and only the two matmul
        levels remain: no Gather, no mask stack, no online-softmax carry (all three are
        ACTIVE > 1 machinery). Read PA_C before PA_B to see the matmul levels alone.
  PA_D  the complement of PA_C: the page loop and nothing else. Gather K and V for the
        pages `page_index` names, add a constant, accumulate. Read it for the Gather
        alone -- it copies nothing at all.
  PA_E  PA_B's nest on the whole argument list a vLLM deployment calls with -- head size
        128, 128-token pages out of a 256-page pool, a stick-wide `(2, 32)` page table,
        one KV head serving all eight query heads (MQA) -- swept over query length 1 and
        32, i.e. decode and prefill. No new machinery; the case exists to hold the loop
        count fixed while the working set grows by four orders of magnitude, because a
        lowering that copied a 768-float pool per step would pass PA_B and a 16 MiB one
        would not go unnoticed.
  PA_F  PA_E with the heads unshared, eight KV heads at one query head each: MHA, the
        degenerate-dimension layout. Both realistic layouts cost ONE materialization, the
        caller's own mask stack, and neither of PA_B's two clones, which need `nkv` AND
        `nq` both above 1, i.e. a batch flatten that has to merge a real axis with the
        head broadcast's stride-0 one.

Each case asserts three things about the post-grad graphs, `while_loop` subgraphs
included:

  * one `while_loop` node per nest level -- the loop was lifted, not unrolled -- and no
    surviving `scan` node;
  * NO materialization node (`copy`, `clone`, `contiguous`, `cat`, `stack`) beyond the
    ones listed per case, each of which is something the caller asked for;
  * the numbers, against eager and against a dense reference.

A page can be selected on either side of the loop boundary, and the cases take both.
PA_B/PA_C/PA_D hand `for_each_tile` the page index up front as a `Gather` tile spec, so
the frontend selects each step's page and the body only ever sees a tile -- the mechanism
PA_D exists to isolate. PA_E/PA_F instead write the real kernel's `for i in
range(num_blocks)` body: the `(active, 32)` page table is the loop's own tiled operand, so
step `i` gets row `i`, reads its column 0, and `index_select`s the untiled pools itself.
The pools then reach the `while_loop` as loop-invariant additional inputs rather than as
tiles, which is the arrangement worth checking at serving sizes -- 16 MiB entering whole
and one 64 KiB page coming out per step, with no copy of either.

Both forms need a contiguous index and `for_each_tile` raises on a strided `Gather` one
rather than copying it silently, because that index becomes a while_loop carry whose
strides would be re-established every step.

The graph is the right instrument for the copy count rather than the generated wrapper:
inductor names a fused kernel after every op it fused (`cpp_fused_add_copy_...`), and
the while_loop prologue clones every carried operand under `if not should_loop:`, so
grepping the wrapper text counts copies that either do not exist or are not ours.

Every tensor stays on CPU. Lowering checks use stock inductor; graph-reuse checks capture
and execute the traced graph directly. What is under test is the device-independent graph
`for_each_tile` traces to, so no Spyre device or Spyre backend compiler is required.

Run:

    python tests/inductor/test_for_each_tile.py
    python tests/inductor/test_for_each_tile.py TestForEachTileLowering.test_split_k
    SPYRE_FOR_EACH_TILE_DUMP=/tmp/fet python tests/inductor/test_for_each_tile.py
"""

import contextlib
import functools
import itertools
import os
import sys
import unittest
import warnings
from typing import NamedTuple
from unittest import mock

import pytest
import torch
from torch._dynamo.exc import UncapturedHigherOrderOpError
from torch._inductor.exc import InductorError
from torch._inductor.utils import run_and_get_code

from torch_spyre._inductor.wsr import Gather, Slice, for_each_tile
from torch_spyre._monkey_patch import _patch_scan_input_aliasing
from utils_inductor import expects_raise

DUMP_DIR = os.environ.get("SPYRE_FOR_EACH_TILE_DUMP")

# torch_spyre's scan aliasing patch refuses an aliased pair with a mutated member.
MUTATED_ALIAS = (
    r"Input-to-input aliasing with input mutation detected at nodes \w+ and \w+: "
    "a write through one would not be seen through the other"
)

# Matched as substrings of the node target. `cat`/`stack` are in here beside the copies:
# assembling one tensor out of several is the other way a tiling loop can end up paying
# for data movement it did not need (the mask list PA_B builds).
MATERIALIZE = ("copy", "copies", "clone", "contiguous", "cat", "stack")


@contextlib.contextmanager
def post_grad_graphs():
    """Capture each post-grad graph right after `decompose_scan_to_while_loop` ran.

    `post_grad_custom_post_pass` fires BEFORE that decomposition, so a custom pass
    cannot see the while_loop; wrapping the decomposition itself can.
    """
    import torch._inductor.config as inductor_config
    import torch._inductor.fx_passes.post_grad as pg

    seen: list[torch.fx.GraphModule] = []
    original = pg.decompose_scan_to_while_loop

    def wrapper(gm):
        out = original(gm)
        seen.append(gm)
        return out

    pg.decompose_scan_to_while_loop = wrapper
    try:
        # A cache hit skips the post-grad passes, so nothing would be captured.
        with inductor_config.patch(force_disable_caches=True):
            yield seen
    finally:
        pg.decompose_scan_to_while_loop = original


def live_nodes(gm, depth=0):
    """(depth, target) for every call_function `gm` runs, subgraphs of its loops included.

    Depth is the nesting level, so a nested loop's body shows up below its parent's.
    Subgraphs are reached through the HOP's own arguments rather than through every
    `get_attr`: after the decomposition the module still carries the original
    `scan_combine_graph_*` attribute, a dead copy of what became the loop body, and
    walking that would count every node in the nest twice.

    `x.copy_(x)` is skipped: reinplacing leaves it behind once a mutated input is
    written in place, and Inductor lowers it to nothing.
    """
    found: list[tuple[int, str]] = []
    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        if node.target is torch.ops.aten.copy_.default and node.args[0] is node.args[1]:
            continue
        found.append((depth, str(node.target)))
        for arg in node.args:
            sub = arg
            if isinstance(sub, torch.fx.Node) and sub.op == "get_attr":
                sub = getattr(gm, str(sub.target), None)
            if isinstance(sub, torch.fx.GraphModule):
                found.extend(live_nodes(sub, depth + 1))
    return found


def write_dump(name, header, graphs, code):
    """Write every captured graph and the COMPLETE generated wrapper to one file.

    Nothing is filtered: this is the whole compiled artifact, to be diffed across cases
    or handed to a backend author.
    """
    bar = "=" * 78
    parts = ["\n".join(header) + "\n"]
    parts += [
        f"\n{bar}\npost-grad graph {n} (after decompose_scan_to_while_loop)\n{bar}\n"
        + gm.print_readable(
            print_output=False, include_stride=True, include_device=False
        )
        + "\n"
        for n, gm in enumerate(graphs)
    ]
    parts += [
        f"\n{bar}\ngenerated wrapper {n} (complete)\n{bar}\n{c}\n"
        for n, c in enumerate(code)
    ]
    os.makedirs(DUMP_DIR, exist_ok=True)
    path = os.path.join(DUMP_DIR, f"{name}.txt")
    with open(path, "w") as f:
        f.write("".join(parts))
    return path


# ======================================================================
# Problem setups.
# ======================================================================

# Matmul settings:
M, K, N = 8, 12, 6

# Paged attention settings: a 6-page pool with 3 pages active. Shared by PA_B, PA_C, PA_D
# and collected as `SMALL` below; PA_E and PA_F run the same PA_B nest at serving sizes.
# Names and roles follow vLLM's; the sizes are shrunk so codegen stays readable.
NKV = 2  # KV heads, i.e. GQA groups. q, k, v and the carry all keep this leading.
NQ = 2  # query heads per KV head, so HEADS = NKV * NQ overall. k/v broadcast over it.
PQL = 3  # query tokens in this block (1 for decode, the prefill tile size otherwise).
HS = 4  # head size: the contraction axis of both matmuls. The page loop never tiles it.
BLOCK = 4  # KV tokens per page: a score tile's key axis, and the loop's tile width.
POOL_PAGES = 6  # pages in the whole cache. Only Gather sees this; the loop does not.
ACTIVE = 3  # pages this sequence occupies = the trip count = len(mask_tiles).
HEADS = NKV * NQ
SCALE = 1.0 / (HS**0.5)

# The operands those give, and how each is tiled by the outer page loop:
#
#   q            (NKV, NQ, PQL, HS)          None    invariant, read whole every step
#   k_pool       (POOL_PAGES, BLOCK, NKV, HS) Gather(0, page_index)  one page per step
#   v_pool       (POOL_PAGES, BLOCK, NKV, HS) Gather(0, page_index)  one page per step
#   mask         (ACTIVE, PQL, BLOCK)        0       one [PQL, BLOCK] tile per step
#   carry        (NKV, NQ, PQL, 1) x2 + (NKV, NQ, PQL, HS)   online-softmax (m, l, o)
#   result       (PQL, HEADS, HS)            the carry's o, reheaded
#
# k_pool/v_pool are one tensor each, as in the real kernel, so Gather is faithful: the
# per-step page is an index_select of ACTIVE-many rows out of POOL_PAGES. Only `mask`
# is stacked from a list here, because a per-step operand has to be one tensor.
#
# PA_E/PA_F keep this table except for the page path, where they follow the real kernel
# instead: the (ACTIVE, 32) page table takes dim 0 and the pools go untiled, so the body
# indexes them with the row it is handed. See `paged_attn_nested`.


class PagedShape(NamedTuple):
    """One paged-attention call's geometry, so a case is a shape rather than a rewrite.

    `nq` is query heads PER KV head, i.e. the GQA group width: `nq == 1` is MHA, every
    head with its own KV; `nkv == 1` is MQA, one KV head serving every query head; and
    anything between is GQA proper. That follows q's layout in the real kernel,
    `[num_kv_heads, num_queries_per_kv, padded_query_len, head_size]`, where the leading
    axis is KV heads and not heads.
    """

    nkv: int  # KV heads, i.e. GQA groups
    nq: int  # query heads per KV head
    pql: int  # query tokens in this block
    hs: int  # head size: the contraction axis of Q@K^T
    block: int  # KV tokens per page: a score tile's key axis
    pool_pages: int  # pages in the whole cache
    active: int  # pages this sequence occupies = the page loop's trip count
    stick_table: bool = False  # hand the kernel the (active, 32) table, not a column

    @property
    def heads(self) -> int:
        return self.nkv * self.nq

    @property
    def scale(self) -> float:
        return 1.0 / self.hs**0.5


SMALL = PagedShape(NKV, NQ, PQL, HS, BLOCK, POOL_PAGES, ACTIVE)


def vllm_shape(nkv, nq, pql):
    """A serving-sized shape: 8 heads at head size 128, 2 pages of a 256-page pool.

    The sizes a vLLM deployment actually calls with -- `block_size=128`, `head_size=128`,
    a 256-page cache -- rather than the shrunk-for-readability `SMALL`. `nkv * nq == 8`
    either way, so the two head layouts differ only in how the KV is shared: `(1, 8)` is
    MQA, one KV head serving all eight query heads, `(8, 1)` is MHA, each head its own.

    The page index arrives stick-wide too, `(active, 32)` as the real kernel takes it, so
    the whole argument list is the deployment's and not a convenience.
    """
    return PagedShape(
        nkv=nkv,
        nq=nq,
        pql=pql,
        hs=128,
        block=128,
        pool_pages=256,
        active=2,
        stick_table=True,
    )


def matmul_inputs():
    torch.manual_seed(0)
    X = torch.randn(M, K)
    Y = torch.randn(K, N)
    return (X, Y), X @ Y


# x/w tiled at tile_size=SLICE_T along K; sw needs one row per K-step instead of
# SLICE_T, via Slice(0, extent=1) -- shared by both the lowering test and its eager
# (no torch.compile) counterpart so the reference loop isn't duplicated.
SLICE_M, SLICE_K, SLICE_N, SLICE_T = 4, 8, 6, 2


def slice_scale_table_inputs():
    torch.manual_seed(0)
    x = torch.randn(SLICE_M, SLICE_K)
    w = torch.randn(SLICE_K, SLICE_N)
    sw = torch.rand(SLICE_K // SLICE_T, SLICE_N)
    return x, w, sw


def slice_scale_table_ref(x, w, sw):
    ref = torch.zeros(SLICE_M, SLICE_N)
    for i in range(SLICE_K // SLICE_T):
        x_t = x[:, i * SLICE_T : (i + 1) * SLICE_T]
        w_t = w[i * SLICE_T : (i + 1) * SLICE_T, :]
        ref = ref + torch.matmul(x_t, w_t) * sw[i : i + 1]
    return ref


def slice_scale_table_fn(x, w, sw):
    def body(acc, tiles):
        x_t, w_t, s = tiles
        return acc + torch.matmul(x_t, w_t) * s, None

    acc, _ = for_each_tile(
        body,
        (x, w, sw),
        dims=(1, 0, Slice(0, extent=1)),
        tile_size=SLICE_T,
        init=torch.zeros(SLICE_M, SLICE_N),
    )
    return acc


# Online-softmax settings for case G: one 128-token query block against a 256-token KV
# span in two tiles, at flash attention's own head size. `HEAD_DIM` is spelled out
# rather than `D` because a bare `D` reads as case D in this file.
#
# fp32, like the rest of the suite, deliberately: a real kernel runs this recurrence in
# fp16, but at that precision the two-tile accumulation drifts ~2e-2 from a dense
# reference and the numeric check would have to be loosened past the point where it
# could still catch a wrong recurrence. Precision is the backend's problem; what is
# under test here is the graph.
LQ, LK, HEAD_DIM = 128, 256, 128
SOFTMAX_TILE_SIZE = 128


def attention_inputs():
    torch.manual_seed(0)
    Q = torch.randn(LQ, HEAD_DIM)
    K_mat = torch.randn(LK, HEAD_DIM)
    V_mat = torch.randn(LK, HEAD_DIM)
    return Q, K_mat, V_mat


def nest(axes, tM, tK, tN):
    """A matmul with any subset of {M, K, N} tiled, one `for_each_tile` level each.

    Level order is fixed M outside N outside K, so the two map levels place their tiles
    around a reduction that accumulates into the block they place. Each level sees the
    tiles of the one above it, which is what makes the nest compose: tiles are
    rank-preserving, so `dims` means the same thing at every depth and a level cannot
    tell whether its operands are the originals or somebody else's tiles.
    """

    def k_level(x, y):
        if "K" not in axes:
            return x @ y

        def body(acc, ops):
            x_tile, y_tile = ops
            return acc + x_tile @ y_tile, None

        final, _ = for_each_tile(
            body,
            (x, y),
            dims=(-1, 0),
            tile_size=tK,
            init=torch.zeros(x.shape[0], y.shape[1]),
        )
        return final

    def n_level(x, y):
        if "N" not in axes:
            return k_level(x, y)

        def body(_, ops):
            x_whole, y_tile = ops
            return None, k_level(x_whole, y_tile)

        _, out = for_each_tile(body, (x, y), dims=(None, 1), tile_size=tN, out_dim=1)
        return out

    def fn(X, Y):
        if "M" not in axes:
            return n_level(X, Y)

        def body(_, ops):
            x_tile, y_whole = ops
            return None, n_level(x_tile, y_whole)

        _, out = for_each_tile(body, (X, Y), dims=(0, None), tile_size=tM, out_dim=0)
        return out

    return fn


def paged_attn_inputs(shape=SMALL):
    """(q, k_pool, v_pool, page_index, mask_tiles) and the dense-softmax reference.

    Shaped the way the real kernel is called: the page table is stick-wide int32 with
    the page index in column 0, the pages the sequence occupies are scattered through
    the pool rather than the first `active` of it, and the mask carries `finfo.min` (not
    -inf) on a padded tail, as vLLM's does.

    The mask is one dense `(pql, active * block)` matrix -- the shape the caller thinks
    in -- handed to the kernel as the per-page `(pql, block)` tiles the page loop
    consumes, half of the last page being the sequence's padded tail. The tiles are made
    contiguous here for the same reason the page index is: what the caller does to its
    own tables stays out of the compiled region.

    `shape.stick_table` picks which of the two page arguments the kernel gets. `False`
    hands over an already-contiguous `(active,)` index, all `Gather` needs and all the
    caller keeps to itself. `True` hands over the `(active, 32)` table itself, the real
    kernel's argument -- row `i` holding block `i`'s page index at column 0, as its `for i
    in range(num_blocks)` loop reads it -- and the kernel then picks the index out per
    step, one row at a time, the way that loop does.
    """
    torch.manual_seed(0)
    q = torch.randn(shape.nkv, shape.nq, shape.pql, shape.hs)
    k_pool = torch.randn(shape.pool_pages, shape.block, shape.nkv, shape.hs)
    v_pool = torch.randn(shape.pool_pages, shape.block, shape.nkv, shape.hs)
    page_table = torch.zeros(shape.active, 32, dtype=torch.int32)
    page_table[:, 0] = torch.randperm(shape.pool_pages)[: shape.active]

    kv_len = shape.active * shape.block
    mask = torch.zeros(shape.pql, kv_len)
    mask[:, -(shape.block // 2) :] = torch.finfo(q.dtype).min
    mask_tiles = [t.contiguous() for t in mask.split(shape.block, dim=-1)]

    page_index = page_table[:, 0].contiguous()
    kc = k_pool.index_select(0, page_index).reshape(kv_len, shape.nkv, shape.hs)
    vc = v_pool.index_select(0, page_index).reshape(kv_len, shape.nkv, shape.hs)
    k4, v4 = kc.permute(1, 0, 2).unsqueeze(1), vc.permute(1, 0, 2).unsqueeze(1)
    scores = torch.matmul(q, k4.transpose(-2, -1)) * shape.scale + mask
    ref = torch.matmul(torch.softmax(scores, -1), v4)
    ref = ref.reshape(1, shape.heads, shape.pql, shape.hs).transpose(1, 2)
    index_arg = page_table if shape.stick_table else page_index
    return (q, k_pool, v_pool, index_arg, mask_tiles), ref.reshape(
        shape.pql, shape.heads, shape.hs
    )


def paged_attn_nested(shape, inner):
    """The PA_B kernel at any `PagedShape`: a page loop outside two tiled matmuls.

    `inner` is the trip count of both inner levels and must divide both contracted axes
    (`shape.hs` for Q@K^T, `shape.block` for P@V).

    `shape.stick_table` also picks WHERE the page is selected, because the two go
    together in the real kernel. `False` gives `for_each_tile` the page index up front as
    a `Gather` tile spec on the pools, so the frontend selects each page. `True` puts the
    selection in the body exactly as `for i in range(num_blocks)` writes it -- the
    `(active, 32)` table is the loop's own tiled operand, so a step gets row `i`, reads
    `page_idx = row[0, 0:1]`, and `index_select`s the pools itself. The pools then arrive
    untiled, and it is the body that names one page out of the whole cache.
    """
    scale = shape.scale

    def fn(q, k_pool, v_pool, page_index, mask_tiles):
        def body(carry, ops):
            tile_max, tile_sum, tile_output = carry
            if shape.stick_table:
                table_row, mask_tile, q_whole, k_whole, v_whole = ops
                # `[0, 0:1]` and not `[0, 0]`: index_select wants a 1-D index, and a
                # slice of the row keeps it a view of the carry, so nothing is copied.
                page_idx = table_row[0, 0:1]
                # index_select, not `k_whole[page_idx]`, for the real kernel's reason:
                # subscripting upcasts the int32 index to int64 and fails eager, which
                # this test runs for its reference. (Post-grad the two converge: the
                # graph below shows `aten.index.Tensor` holding the i32 index.)
                k_page = k_whole.index_select(0, page_idx)
                v_page = v_whole.index_select(0, page_idx)
            else:
                k_page, v_page, mask_tile, q_whole = ops
            k_page_4d = k_page.squeeze(0).permute(1, 0, 2).unsqueeze(1)
            v_page_4d = v_page.squeeze(0).permute(1, 0, 2).unsqueeze(1)

            def qk_body(acc, inner_ops):
                q_tile, k_tile = inner_ops
                return acc + torch.matmul(q_tile, k_tile.transpose(-2, -1)), None

            scores, _ = for_each_tile(
                qk_body,
                (q_whole, k_page_4d),
                dims=(-1, -1),
                tile_size=shape.hs // inner,
                init=torch.zeros(shape.nkv, shape.nq, shape.pql, shape.block),
            )
            scores = scores * scale + mask_tile.squeeze(0)
            new_max = torch.maximum(tile_max, torch.amax(scores, dim=-1, keepdim=True))
            rescale = torch.exp(tile_max - new_max)
            tile_probs = torch.exp(scores - new_max)
            new_sum = tile_sum * rescale + tile_probs.sum(-1, keepdim=True)

            def pv_body(acc, inner_ops):
                p_tile, v_tile = inner_ops
                return acc + torch.matmul(p_tile, v_tile), None

            out, _ = for_each_tile(
                pv_body,
                (tile_probs, v_page_4d),
                dims=(-1, -2),
                tile_size=shape.block // inner,
                init=tile_output * rescale,
            )
            return (new_max, new_sum, out), None

        mask = torch.stack(mask_tiles)
        if shape.stick_table:
            # The table drives the trip count, so the loop is over `num_blocks` in the
            # same sense the real `for i in range(num_blocks)` is.
            operands = (page_index, mask, q, k_pool, v_pool)
            dims = (0, 0, None, None, None)
        else:
            page = Gather(0, page_index)
            operands = (k_pool, v_pool, mask, q)
            dims = (page, page, 0, None)
        # (-inf, 0, 0) makes the general update reproduce a peeled i == 0 exactly.
        init = (
            torch.full((shape.nkv, shape.nq, shape.pql, 1), float("-inf")),
            torch.zeros((shape.nkv, shape.nq, shape.pql, 1)),
            torch.zeros((shape.nkv, shape.nq, shape.pql, shape.hs)),
        )
        (_, tile_sum, tile_output), _ = for_each_tile(
            body,
            operands,
            dims=dims,
            tile_size=1,
            init=init,
        )
        attn = tile_output / tile_sum
        attn = attn.reshape(1, shape.heads, shape.pql, shape.hs).transpose(1, 2)
        return attn.reshape(shape.pql, shape.heads, shape.hs)

    return fn


def single_page_inputs():
    """One page's worth of the above: `(q, k_page, v_page, mask_tile)` and the reference.

    No pool and no page table, because there is nothing to select: the page is handed
    over as the `(BLOCK, NKV, HS)` tile the page loop would have produced. The mask is
    one `(PQL, BLOCK)` tile, so a list never arises either (G4 is an `ACTIVE > 1`
    problem).
    """
    torch.manual_seed(0)
    q = torch.randn(NKV, NQ, PQL, HS)
    k_page = torch.randn(BLOCK, NKV, HS)
    v_page = torch.randn(BLOCK, NKV, HS)
    mask_tile = torch.zeros(PQL, BLOCK)
    mask_tile[:, -2:] = torch.finfo(q.dtype).min

    k4 = k_page.permute(1, 0, 2).unsqueeze(1)
    v4 = v_page.permute(1, 0, 2).unsqueeze(1)
    scores = torch.matmul(q, k4.transpose(-2, -1)) * SCALE + mask_tile
    ref = torch.matmul(torch.softmax(scores, -1), v4)
    ref = ref.reshape(1, HEADS, PQL, HS).transpose(1, 2).reshape(PQL, HEADS, HS)
    return (q, k_page, v_page, mask_tile), ref


# ======================================================================
# The tests.
# ======================================================================


class TestForEachTileLowering(unittest.TestCase):
    def _assert_lowers(self, fn, args, ref, *, name, loops, materializations=0):
        """Compile `fn` and check the loop count, the copy count and the numbers.

        `loops` is one `while_loop` node per nest level; a level that unrolled instead
        of lowering shows up as a smaller count. `materializations` is how many
        copy/clone/contiguous nodes the case is allowed, each explained in its test.
        """
        torch._dynamo.reset()
        eager = fn(*args)
        with post_grad_graphs() as graphs:
            compiled = torch.compile(fn, backend="inductor", fullgraph=True)
            out, code = run_and_get_code(compiled, *args)

        self.assertTrue(graphs, "no post-grad graph captured (FX graph cache hit?)")

        # The decomposition runs bottom-up, one module at a time, so the graph captured
        # last is the top-level one and the rest are the subgraphs it now contains.
        nodes = live_nodes(graphs[-1])
        found_loops = [t for _, t in nodes if "while_loop" in t]
        scans = sorted({t for _, t in nodes if t.endswith("scan")})
        copies = [(d, t) for d, t in nodes if any(m in t for m in MATERIALIZE)]
        joined = "\n".join(code)

        if DUMP_DIR is not None:
            header = [
                name,
                f"while_loop nodes: {len(found_loops)}/{loops}",
                f"surviving scan nodes: {scans or 'none'}",
                f"materializations: {copies or 'none'}",
            ]
            print(f"wrote {write_dump(name, header, graphs, code)}")

        torch.testing.assert_close(out, eager)
        torch.testing.assert_close(out, ref)
        self.assertEqual(len(found_loops), loops, f"while_loop nodes: {found_loops}")
        self.assertEqual(scans, [], f"a scan survived the decomposition: {scans}")
        self.assertEqual(len(copies), materializations, f"materializations: {copies}")
        # Every level is a real sequential driver in the wrapper, not a rolled-out body.
        # Counted on the driver rather than on `def while_loop_body_graph_*`, whose names
        # nest (`..._body_graph_0_0_while_loop_cond_graph_0`) and would over-count.
        self.assertIn("while_loop_body_graph", joined)
        self.assertEqual(joined.count("while should_loop:"), loops)

    def test_split_m(self):
        """A: tile M as a map -- independent output tiles, Y invariant, nothing contracted.

        The map level at its smallest: step `i` takes X's `(2, K)` row band, sees Y whole,
        and its `(2, N)` result is laid at `narrow(0, 2*i, 2)` of the output. No step needs
        anything from the one before it, so the carry the frontend threads is only the tile
        counter `scan` insists on (case E spells that out).

        One materialization, and it IS the output: scan pre-allocates the stacked `ys` and
        each step writes its tile in with `select` + `copy_`. The fold afterwards is free
        -- `out_dim=0` merges scan's step axis into an axis that is already outermost, so
        the `(4, 2, 6)` stack and the `(8, 6)` result share storage.
        """
        args, ref = matmul_inputs()

        def fn(X, Y):
            def body(_, ops):
                x_tile, y_whole = ops
                return None, x_tile @ y_whole

            _, out = for_each_tile(body, (X, Y), dims=(0, None), tile_size=2, out_dim=0)
            return out

        self._assert_lowers(
            fn, args, ref, name="A_split_m", loops=1, materializations=1
        )

    def test_slice_extent_differs_from_tile_size(self):
        """Slice(dim, extent): a per-operand tile width decoupled from tile_size.

        x/w are tiled at tile_size=2 along K; sw needs one row per K-step instead --
        narrower than tile_size, which a plain `int` dims entry can't express since
        tile_size is shared by every such entry in the same call. `Slice(0, extent=1)`
        gives sw its own extent, avoiding the bare per-trip-row `Gather(axis, index)`
        this case would otherwise need -- and that Gather can never compile for more
        than one trip on Spyre (torch-spyre#5763): its per-trip index read is exactly
        one element, never a multiple of the physical stick size (see
        SpyreKernel._check_indirect_index_step and docs/source/compiler/
        working_set_reduction.md's counted-loop index-table note). No
        materialization: sw's one-row tile is a plain `narrow`, same as X/Y's.
        """
        x, w, sw = slice_scale_table_inputs()
        ref = slice_scale_table_ref(x, w, sw)
        self._assert_lowers(
            slice_scale_table_fn, (x, w, sw), ref, name="Slice_scale_table", loops=1
        )

    def test_slice_extent_wider_than_tile_size(self):
        """Slice(dim, extent) with extent > tile_size (the docs say "narrower (or
        wider)"), the companion case to test_slice_extent_differs_from_tile_size,
        which only covers extent < tile_size.

        x/w are tiled at tile_size=1 along K (one column/row per trip); sw packs two
        rows per trip instead via `Slice(0, extent=2)`, wider than tile_size. Both
        still yield K trips, so they stay co-indexed; the body collapses sw's 2-row
        tile with `mean` before it multiplies the (M, N) matmul tile.
        """
        M, K, N = 4, 4, 6
        torch.manual_seed(0)
        x = torch.randn(M, K)
        w = torch.randn(K, N)
        sw = torch.rand(2 * K, N)

        def fn(x, w, sw):
            def body(acc, tiles):
                x_t, w_t, s = tiles
                return acc + torch.matmul(x_t, w_t) * s.mean(0, keepdim=True), None

            acc, _ = for_each_tile(
                body,
                (x, w, sw),
                dims=(1, 0, Slice(0, extent=2)),
                tile_size=1,
                init=torch.zeros(M, N),
            )
            return acc

        ref = torch.zeros(M, N)
        for i in range(K):
            x_t, w_t = x[:, i : i + 1], w[i : i + 1, :]
            s = sw[2 * i : 2 * i + 2].mean(0, keepdim=True)
            ref = ref + torch.matmul(x_t, w_t) * s

        self._assert_lowers(
            fn, (x, w, sw), ref, name="Slice_wider_than_tile_size", loops=1
        )

    def test_split_n(self):
        """B: tile N as a map -- case A with the output axis moved, X invariant.

        Step `i` takes Y's `(K, 2)` column band and writes its `(M, 2)` result at
        `narrow(1, 2*i, 2)`, so which axis the tiles land along is the only difference from
        A. It costs one materialization more, and that one is nobody's output: `scan`
        always stacks on dim 0, so the `(3, 8, 2)` stack has to be folded to `(8, 6)`, and
        that flatten crosses the moved axis, which strides cannot express -- a full-size
        copy of every output byte on top of the write. Only a lowered `output=` on `scan`
        removes it; the frontend cannot (torch-spyre#3965, 5.6).
        """
        args, ref = matmul_inputs()

        def fn(X, Y):
            def body(_, ops):
                x_whole, y_tile = ops
                return None, x_whole @ y_tile

            _, out = for_each_tile(body, (X, Y), dims=(None, 1), tile_size=2, out_dim=1)
            return out

        self._assert_lowers(
            fn, args, ref, name="B_split_n", loops=1, materializations=2
        )

    def test_pytree_map_outputs_reuse_graph(self):
        for axis in (0, -1):
            with self.subTest(axis=axis):
                graphs = []

                def capture(gm, _):
                    graphs.append(gm)
                    return gm.forward

                def kernel(x):
                    def body(_, tiles):
                        (tile,) = tiles
                        return None, (
                            tile + 1,
                            {"sums": tile.sum(dim=1 if axis == 0 else 0)},
                        )

                    return for_each_tile(
                        body, (x,), dims=(axis,), tile_size=32, out_dim=axis
                    )[1]

                torch._dynamo.reset()
                with (
                    mock.patch("torch.accelerator.is_available", return_value=False),
                    torch.inference_mode(),
                ):
                    compiled = torch.compile(
                        kernel, backend=capture, fullgraph=True, dynamic=False
                    )
                    for step in range(2):
                        x = (
                            torch.arange(96 * 64, dtype=torch.float32).reshape(96, 64)
                            + step
                        )
                        shifted, stats = compiled(x)
                        torch.testing.assert_close(shifted, x + 1)
                        torch.testing.assert_close(
                            stats["sums"], x.sum(dim=1 if axis == 0 else 0)
                        )
                self.assertEqual(len(graphs), 1)

    def test_pytree_outputs_with_carry(self):
        """A carry and nested outputs retain traversal and per-leaf axis semantics."""
        for axis, reverse in itertools.product((0, 1, -1), (False, True)):
            with self.subTest(axis=axis, reverse=reverse):

                def kernel(x, init):
                    def body(carry, tiles):
                        (tile,) = tiles
                        return carry + tile.sum(), {
                            "values": [tile + carry, (tile.unsqueeze(0) - carry,)]
                        }

                    return for_each_tile(
                        body,
                        (x,),
                        dims=0,
                        tile_size=2,
                        init=init,
                        out_dim=axis,
                        reverse=reverse,
                    )

                x = torch.arange(24, dtype=torch.float32).reshape(6, 4)
                init = torch.tensor(7.0)
                blocks = x.reshape(3, 2, 4)
                totals = blocks.sum(dim=(1, 2))
                inclusive = (
                    totals.flip(0).cumsum(0).flip(0) if reverse else totals.cumsum(0)
                )
                offsets = (init + inclusive - totals).reshape(3, 1, 1)
                expected = {
                    "values": [
                        torch.cat((blocks + offsets).unbind(0), dim=axis),
                        (
                            torch.cat(
                                (blocks - offsets).unsqueeze(1).unbind(0), dim=axis
                            ),
                        ),
                    ]
                }
                torch._dynamo.reset()
                with (
                    mock.patch("torch.accelerator.is_available", return_value=False),
                    torch.inference_mode(),
                ):
                    for fn in (
                        kernel,
                        torch.compile(kernel, backend="inductor", fullgraph=True),
                    ):
                        final, out = fn(x, init)
                        torch.testing.assert_close(final, init + x.sum())
                        torch.testing.assert_close(out, expected)
                torch.testing.assert_close(init, torch.tensor(7.0))

    def test_pytree_output_dim_error_identifies_leaf(self):
        for axis, scalar in ((1, False), (-2, False), (0, True)):
            with self.subTest(axis=axis, scalar=scalar):

                def body(_, tiles):
                    (tile,) = tiles
                    stats = tile.sum() if scalar else tile.sum(dim=0)
                    return None, (tile + 1, {"stats": [stats]})

                rank = 0 if scalar else 1
                with (
                    mock.patch("torch.accelerator.is_available", return_value=False),
                    torch.inference_mode(),
                    self.assertRaisesRegex(
                        IndexError,
                        rf"out_dim={axis} is invalid for output\[1\]\['stats'\]\[0\]"
                        rf" with tile rank {rank}",
                    ),
                ):
                    for_each_tile(
                        body,
                        (torch.ones(6, 4),),
                        dims=0,
                        tile_size=2,
                        out_dim=axis,
                    )

    def test_split_k(self):
        """C: co-indexed `dims=(-1, 0)` on the shared axis, carry accumulates.

        No reshape, no `.contiguous()`, no copy of any kind -- compare a plain `scan`,
        which stacks X to get a tile axis. Both tiles are
        `reinterpret_tensor(arg, ..., <stride>*u0)` off the original operand, and X's
        keeps X's own strides.
        """
        args, ref = matmul_inputs()

        def fn(X, Y):
            def body(acc, ops):
                x_tile, y_tile = ops
                return acc + x_tile @ y_tile, None

            final, _ = for_each_tile(
                body, (X, Y), dims=(-1, 0), tile_size=3, init=torch.zeros(M, N)
            )
            return final

        self._assert_lowers(fn, args, ref, name="C_split_k", loops=1)

    NEST_AXES = ("MK", "KN", "MKN")
    NEST_SIZES = ("same", "mixed")

    def test_nested_matmul_tilings(self):
        """D: (M,K), (K,N) or (M,K,N) tiled at once, one while_loop level per axis.

        The copy inventory is a property of which levels a nest HAS, not of how deep it
        is or what tile sizes it uses:

          * a K reduction level costs nothing -- pure addressing, as in case C;
          * each map level costs one `copy_`, the write of the step's tile into scan's
            stacked output. That IS the output, not overhead;
          * the N level costs one more, because `out_dim=1` folds scan's step axis into
            an axis that is not outermost, which is not expressible in strides (case B).
            `out_dim=0` is a pure view, so the M level pays nothing extra.

        Hence `("M" in axes) + 2 * ("N" in axes)`, independent of `sizes`.

        `sizes="mixed"` exists to check that nothing is quietly shared between levels:
        with tM=4, tK=3, tN=2 no two axes agree, and neither do the trip counts (2, 4,
        3). Every variant must agree with `X @ Y` to the same tolerance.
        """
        args, ref = matmul_inputs()
        for axes in self.NEST_AXES:
            for sizes in self.NEST_SIZES:
                with self.subTest(axes=axes, sizes=sizes):
                    tM, tK, tN = (2, 2, 2) if sizes == "same" else (4, 3, 2)
                    self._assert_lowers(
                        nest(axes, tM, tK, tN),
                        args,
                        ref,
                        name=f"D_nest_{axes}_{sizes}",
                        loops=len(axes),
                        materializations=("M" in axes) + 2 * ("N" in axes),
                    )

    def test_map_outside_reduction(self):
        """E: map M outside a split-K reduction -- the two level kinds in one nest.

        The same nest as `test_nested_matmul_tilings(axes="MK")`, deliberately: that one
        sweeps, this one is the one to read. What map mode adds over case C:

          * a carry the caller never asked for. `scan` requires one, so the frontend
            carries an int64 tile counter and advances it, which is the cheapest thing
            that is not an alias: passing an unchanged carry through would alias input to
            output, which `scan` rejects, and a `clone` to dodge that would be a copy for
            nothing.
          * one `copy_` per map level, the write of the step's `(tM, N)` tile into scan's
            stacked output -- the single materialization this case allows.
          * no copy for the fold afterwards. `out_dim=0` merges scan's step axis into an
            axis that is already outermost, so `_stacked_to_full` is a pure view: the
            `(4, 2, 6)` stack and the `(8, 6)` result share storage.

        The inner level is untouched by any of it: a reduction nested inside a map body
        lowers exactly as it does at top level, affine tiles and no copies.
        """
        args, ref = matmul_inputs()
        self._assert_lowers(
            nest("MK", 2, 3, 2),
            args,
            ref,
            name="E_map_outside_reduction",
            loops=2,
            materializations=1,
        )

    def test_counter_carry_indexes_lifted_operand(self):
        """F: an explicit loop counter as a carry, slicing a lifted parameter per tile.

        Split-K again, but the carry is `(i, acc)` with `i` an int64 scalar tensor the
        body advances itself, and `Z[i]` is added to the accumulator each step. That is
        the pattern for anything the body needs to know its own tile index for -- a
        per-tile bias, scale or mask table -- without a tile spec for it: `Z` is not an
        operand at all, it is closed over, so it reaches the loop whole as a lifted
        additional input and only the row the step needs is `index_select`ed inside.

        Zero materializations: the counter is a scalar the body computes, `Z` is passed
        by reference rather than sliced by the frontend, and the reduction carry needs no
        buffer of its own. Note the counter counts STEPS, not tile indices, so under
        `reverse=True` `Z[i]` would pair with the tiles in the opposite order.
        """
        (X, Y), _ = matmul_inputs()
        TK = 3
        nK = K // TK
        Z = torch.randn(nK, M, N)
        ref = X @ Y + Z.sum(0)

        def loop(X, Y, Z):
            def body(carry, ops):
                i, acc = carry
                x_tile, y_tile = ops
                z = Z.index_select(0, i.reshape(1)).squeeze(0)
                return (i + 1, acc + x_tile @ y_tile + z), None

            return for_each_tile(
                body,
                (X, Y),
                dims=(-1, 0),
                tile_size=TK,
                init=(torch.zeros((), dtype=torch.int64), torch.zeros(M, N)),
            )

        # The counter is a real output, not a placeholder, so check it in its own right:
        # `_assert_lowers` compares one tensor against the reference.
        (count, _), _ = loop(X, Y, Z)
        self.assertEqual(int(count), nK)

        def fn(X, Y, Z):
            (_, final), _ = loop(X, Y, Z)
            return final

        self._assert_lowers(fn, (X, Y, Z), ref, name="F_counter_carry", loops=1)

    def test_online_softmax_carry(self):
        """G: one level, a 3-leaf carry -- flash attention's inner loop on its own.

        The KV loop of PA_B with everything around it removed: no page pool, no mask
        stack, no head axes, no outer level. Q is closed over whole and K/V are
        co-indexed `Kind.SLICE` along Lk, so the carry `(m, denom, acc)` -- running max,
        running sum-of-exp, weighted accumulator -- carries the entire online-softmax
        recurrence, and the result is a function of the final carry alone.

        Read it for what a MULTI-LEAF reduction carry costs: nothing. Zero
        materializations, the only case in the suite that both accumulates and stays at
        zero -- three leaves in, three leaves out, no `ys` buffer because `out_dim` is
        None, and no fold because there is no stack to fold. Cases C and PA_D also cost
        nothing, but with a single leaf and no arithmetic respectively; this is the shape
        a real attention kernel carries, at a real attention size, and it is the one
        `for_each_tile` shape whose carry the frontend hands over untouched -- a 3-leaf
        `init` is neither `map_mode` nor `count_mode`, so `scan` sees the user's own
        pytree and the loop index is `decompose_scan_to_while_loop`'s alone.

        The reference is a dense `softmax(Q @ K.T) @ V`, so the recurrence is checked
        against the thing it is supposed to compute rather than against a second copy of
        itself, at the suite's default tolerances (see `attention_inputs` on the dtype).
        """
        Q, Kmat, Vmat = attention_inputs()
        ref = torch.softmax(Q @ Kmat.transpose(-1, -2), dim=-1) @ Vmat

        def fn(Q, Kmat, Vmat):
            def body(carry, tiles):
                m, denom, acc = carry
                k_tile, v_tile = tiles
                scores = Q @ k_tile.transpose(-1, -2)
                m_new = torch.maximum(m, scores.amax(dim=-1, keepdim=True))
                correction = torch.exp(m - m_new)
                p = torch.exp(scores - m_new)
                denom_new = denom * correction + p.sum(dim=-1, keepdim=True)
                acc_new = acc * correction + p @ v_tile
                return (m_new, denom_new, acc_new), None

            rows = (Q.shape[0], 1)
            (_, denom, acc), _ = for_each_tile(
                body,
                (Kmat, Vmat),
                dims=(0, 0),
                tile_size=SOFTMAX_TILE_SIZE,
                init=(
                    torch.full(rows, float("-inf"), dtype=Q.dtype),
                    torch.zeros(rows, dtype=Q.dtype),
                    torch.zeros_like(Q),
                ),
            )
            return acc / denom

        self._assert_lowers(
            fn,
            (Q, Kmat, Vmat),
            ref,
            name="G_online_softmax",
            loops=1,
            materializations=0,
        )

    def test_paged_attention_nested_matmuls_inner2(self):
        """PA_B at 2 tiles per inner level."""
        self._paged_attention_nested(SMALL, 2, name="PA_B_nested_inner2")

    def test_paged_attention_nested_matmuls_inner4(self):
        """PA_B at 4 tiles per inner level."""
        self._paged_attention_nested(SMALL, 4, name="PA_B_nested_inner4")

    QLENS = (1, 32)

    def test_paged_attention_vllm_mqa(self):
        """PA_E: PA_B's nest at serving shapes, one KV head serving all eight.

        `q` is `(1, 8, pql, 128)` against a `(256, 128, 1, 128)` pool with two active
        pages, so the mask is `(pql, 256)` and the page table `(2, 32)`, its first axis
        the `num_blocks` the page loop walks -- the argument list a vLLM deployment calls
        with, where PA_B's is shrunk for readable codegen. The nest is unchanged, three
        while_loop levels of it, and the page selection is written the real kernel's way:
        the table is the page loop's tiled operand, so a step gets row `i` and indexes the
        untiled pools itself. That is the arrangement worth measuring at these sizes. At
        `SMALL` the pool is 768 floats, so a lowering that copied the whole cache per step
        would still pass; here it is 16 MiB, and it reaches the `while_loop` as a
        loop-invariant additional input, with one 64 KiB page indexed out of it per step
        and both inner levels affine tiles of that page.

        Swept over `pql`: decode (1 query token) and prefill (32) are one kernel at two
        query lengths, and the trip counts do not depend on `pql` at all.

        ONE materialization, the caller's own: the mask `torch.stack`, `(2, pql, 128)`,
        which at prefill is the score matrix's own size. Nothing of the page path costs
        anything -- the row is a `select` of the tiled table, the index a `slice` of the
        row, the page an `index` of a pool that stays where it is.

        PA_B's two clones on top of that are absent, and that is a property of the head
        layout rather than of the sizes. Flattening `bmm`'s batch has to merge `nkv` with
        `nq`, and the K/V tile is stride-0 along `nq` (the head broadcast). At `nkv == 1`
        that merge is a size-1 axis against the stride-0 one, which is still expressible
        in strides -- the tile reaches `bmm` as `[8, 64, 128][0, 128, 1]`, a stride-0
        batch view of one page. PA_B's `nkv == 2` has to merge a REAL axis with the
        stride-0 one, which strides cannot express, hence its `clone(expand(...))` per
        level.
        """
        for pql in self.QLENS:
            with self.subTest(pql=pql):
                self._paged_attention_nested(
                    vllm_shape(1, 8, pql),
                    2,
                    name=f"PA_E_vllm_mqa_q{pql}",
                    materializations=1,
                )

    def test_paged_attention_vllm_mha(self):
        """PA_F: PA_E with the heads unshared -- eight KV heads, one query head each.

        `q` is `(8, 1, pql, 128)` against a `(256, 128, 8, 128)` pool, 128 MiB of cache
        per pool: MHA, since q's leading axis is KV heads and `nq == 1` gives every head
        its own KV. The other end of the sharing axis from PA_E's MQA, and the cheapest
        end of it: with `nq == 1` there is no broadcast at all, so no axis is stride-0,
        every batch flatten is a view, and PA_E's one caller-side mask stack is all that
        is left -- of eight times the cache.

        Worth having beside PA_E because MHA is the degenerate-dimension case the Spyre
        compiler has historically been unhappy with (spyre_attn_online_softmax.py's
        `num_queries_per_kv == 1` note), so the shape that provokes it should be in the
        lowering suite and not only in the backend's.
        """
        for pql in self.QLENS:
            with self.subTest(pql=pql):
                self._paged_attention_nested(
                    vllm_shape(8, 1, pql),
                    2,
                    name=f"PA_F_vllm_mha_q{pql}",
                    materializations=1,
                )

    def _paged_attention_nested(self, shape, inner, *, name, materializations=3):
        """PA_B: both of the body's matmuls tiled inside the page loop, three levels.

        Both inner levels tile the matmul's CONTRACTION axis and accumulate in a carry,
        i.e. case C one level down, inside the page body:

            Q@K^T  over head_size            dims=(-1, -1) (the axis is last on both)
            P@V    over the page token axis  dims=(-1, -2)

        The `P@V` level is seeded with the rescaled accumulator rather than a zero
        buffer, so its tiles land straight in the page loop's carry and no full-size
        temporary is allocated. `inner` is the trip count of both levels and must divide
        both tiled axes.

        Three materializations, none of them the tiling's. One sits outside every loop
        and is the caller's own: the `torch.stack` of the mask list -- a per-step operand
        has to be one tensor, and at real prefill shapes that copy is score-matrix
        sized. The page index arrives already contiguous, so extracting
        the stick-wide table's column costs nothing here; `for_each_tile` requires that
        and raises on a strided index rather than copying behind the caller's back. The
        other two are one per inner loop body, the same GQA broadcast clone as PA_C.

        Shape-parameterized, because PA_E and PA_F are this same kernel at serving sizes:
        `shape` is the only thing that varies. `materializations` varies with it, since
        their head layouts have no broadcast to clone, and so does the page path: their
        `stick_table` moves the page selection into the body, where the real kernel has it.
        """
        args, ref = paged_attn_inputs(shape)
        self._assert_lowers(
            paged_attn_nested(shape, inner),
            args,
            ref,
            name=name,
            loops=3,
            materializations=materializations,
        )

    def test_single_page_matmuls_inner2(self):
        """PA_C at 2 tiles per level."""
        self._single_page_matmuls(2)

    def test_single_page_matmuls_inner4(self):
        """PA_C at 4 tiles per level."""
        self._single_page_matmuls(4)

    def _single_page_matmuls(self, inner):
        """PA_C: PA_B stripped to one page -- the two matmul levels alone, no page loop.

        With a single active page there is nothing for the outer level to iterate, so it
        goes away and takes three things with it: the `Gather` (one page is not selected
        from a pool), the mask `torch.stack` (one mask tile is not a list), and the
        online-softmax carry. That last one is exact, not an approximation: at ACTIVE=1
        the carry enters as `(-inf, 0, 0)`, so `rescale = exp(-inf - m) = 0` zeroes both
        accumulators and the update collapses to `softmax(scores) @ V`.

        What is left is only the inner pair, each tiling its matmul's contraction axis --
        case C twice, at attention shapes -- so both levels sit at depth 0 and both get
        an affine tile. This is the case to read when the question is what a tiled
        matmul costs in codegen and not how a page reaches the body.

        `q`/`probs` reach `bmm` as `reinterpret_tensor(arg, ..., 2*u)`, a pure offset,
        while the K/V tile is copied into a contiguous buffer each step -- the one
        materialization per level, `clone(expand(...))`. That copy is not the tiling's
        doing: it is the GQA head broadcast, `unsqueeze(1)` against NQ, which `bmm`
        needs as a real batch. It is one tile's worth of bytes, i.e. the working set the
        loop exists to bound, and it stays that size however many tiles there are.
        """
        args, ref = single_page_inputs()

        def fn(q, k_page, v_page, mask_tile):
            k_page_4d = k_page.permute(1, 0, 2).unsqueeze(1)
            v_page_4d = v_page.permute(1, 0, 2).unsqueeze(1)

            def qk_body(acc, inner_ops):
                q_tile, k_tile = inner_ops
                return acc + torch.matmul(q_tile, k_tile.transpose(-2, -1)), None

            scores, _ = for_each_tile(
                qk_body,
                (q, k_page_4d),
                dims=(-1, -1),
                tile_size=HS // inner,
                init=torch.zeros(NKV, NQ, PQL, BLOCK),
            )
            probs = torch.softmax(scores * SCALE + mask_tile, -1)

            def pv_body(acc, inner_ops):
                p_tile, v_tile = inner_ops
                return acc + torch.matmul(p_tile, v_tile), None

            out, _ = for_each_tile(
                pv_body,
                (probs, v_page_4d),
                dims=(-1, -2),
                tile_size=BLOCK // inner,
                init=torch.zeros(NKV, NQ, PQL, HS),
            )
            out = out.reshape(1, HEADS, PQL, HS).transpose(1, 2)
            return out.reshape(PQL, HEADS, HS)

        self._assert_lowers(
            fn,
            args,
            ref,
            name=f"PA_C_single_page_inner{inner}",
            loops=2,
            materializations=2,
        )

    def test_page_loop_only(self):
        """PA_D: the page loop with no attention in it -- gather K and V, add, accumulate.

        PA_B's operand structure with the arithmetic removed, so what is left is exactly
        the `Gather` mechanism. Step `i` reads `page_index[i]` out of both pools and the
        body's only op is `+ BIAS`, which makes the codegen readable as a single
        question: how does one page reach the body? The answer is the two things to look
        for -- each pool enters the loop WHOLE, `(6, 4, 2, 4)`, beside a `(3,)` index
        table, and there is no affine tile at all, because a gathered index is data
        rather than an offset the loop can compute from its counter.

        The carry sums the gathered pages only because the loop needs SOME sink that
        touches every gathered element; nothing about the gather is hidden by it. The
        two pools share one index but get an index leaf each, `(3,) int32` twice, which
        is torch-spyre#3965, 5.7's un-deduplicated `Gather` index in its smallest form --
        and
        it costs no data movement, hence zero materializations: a gather plus a
        reduction is the whole loop.
        """
        BIAS = 1.0
        torch.manual_seed(0)
        k_pool = torch.randn(POOL_PAGES, BLOCK, NKV, HS)
        v_pool = torch.randn(POOL_PAGES, BLOCK, NKV, HS)
        page_table = torch.zeros(ACTIVE, 32, dtype=torch.int32)
        page_table[:, 0] = torch.tensor([4, 1, 5], dtype=torch.int32)
        page_index = page_table[:ACTIVE, 0].contiguous()

        pages = k_pool.index_select(0, page_index) + v_pool.index_select(0, page_index)
        ref = (pages + BIAS).sum(0)

        def fn(k_pool, v_pool, page_index):
            def body(acc, ops):
                k_tile, v_tile = ops
                # Gathered tiles are rank-preserving: (1, BLOCK, NKV, HS), as in PA_B.
                return acc + k_tile.squeeze(0) + v_tile.squeeze(0) + BIAS, None

            page = Gather(0, page_index)
            total, _ = for_each_tile(
                body,
                (k_pool, v_pool),
                dims=(page, page),
                tile_size=1,
                init=torch.zeros(BLOCK, NKV, HS),
            )
            return total

        self._assert_lowers(
            fn,
            (k_pool, v_pool, page_index),
            ref,
            name="PA_D_page_loop",
            loops=1,
            materializations=0,
        )


@unittest.skipUnless(
    _patch_scan_input_aliasing(), "torch_spyre's scan aliasing patch is inactive"
)
class TestScanInputAliasing(unittest.TestCase):
    """torch_spyre's scan patch (#4893): read-only loop inputs may share a storage."""

    def setUp(self):
        torch._dynamo.reset()
        self.x, self.kv = torch.randn(8, 4), torch.randn(6, 8)

    def test_views_of_one_storage_as_invariant_operands(self):
        """K and V split from one tensor, both captured whole by the loop."""
        from torch.fx.experimental.proxy_tensor import make_fx

        def fn(x, kv):
            k, v = kv.split(4, dim=-1)

            def body(_, tiles):
                x_tile, k_tile, v_tile = tiles
                return None, x_tile @ k_tile.T @ v_tile

            _, out = for_each_tile(
                body, (x, k, v), dims=(0, None, None), tile_size=2, out_dim=0
            )
            return out

        k, v = self.kv.split(4, dim=-1)
        tracers = {
            "make_fx": lambda *a: make_fx(fn, tracing_mode="fake")(*a)(*a),
            "torch.compile": lambda *a: torch.compile(
                fn, backend="inductor", fullgraph=True
            )(*a),
        }
        modes = {
            "grad": torch.enable_grad,
            "no_grad": torch.no_grad,
            "inference_mode": torch.inference_mode,
        }
        for (tracer, trace), (mode, ctx) in itertools.product(
            tracers.items(), modes.items()
        ):
            with self.subTest(tracer=tracer, mode=mode), ctx():
                torch._dynamo.reset()
                torch.testing.assert_close(trace(self.x, self.kv), self.x @ k.T @ v)

    @staticmethod
    def _scan_over_kv(body, init=None):
        from torch._higher_order_ops.scan import scan

        def fn(x, kv):
            k, v = kv.split(4, dim=-1)
            carry = torch.zeros(()) if init is None else init(k, v)
            return scan(
                lambda c, x_t: body(c, x_t, k, v), carry, x.unflatten(0, (4, 2))
            )

        return fn

    def _compile(self, fn):
        return torch.compile(fn, backend="inductor", fullgraph=True)

    def test_carry_init_sharing_an_input_storage(self):
        """The loop never writes a carry in place, so its init may alias an input."""
        fn = self._scan_over_kv(
            lambda c, x_t, k, v: (c + (x_t @ k.T).sum(), x_t @ v.T),
            init=lambda k, v: v[0, 0],
        )
        torch.testing.assert_close(
            self._compile(fn)(self.x, self.kv), fn(self.x, self.kv)
        )

    def test_aliased_inputs_requiring_grad_are_rejected(self):
        fn = self._scan_over_kv(lambda c, x_t, k, v: (c + 1, x_t @ k.T @ v))
        with self.assertRaisesRegex(Exception, "Input-to-input aliasing"):
            self._compile(fn)(self.x, self.kv.clone().requires_grad_())

    def test_mutating_an_aliased_input_is_rejected(self):
        def body(c, x_t, k, v):
            k.add_(1.0)
            return c + 1, x_t @ v.T

        with self.assertRaisesRegex(Exception, "(?i)mutation"):
            self._compile(self._scan_over_kv(body))(self.x, self.kv.clone())

    @expects_raise
    def test_mutating_an_aliased_input_is_rejected_without_grad(self):
        """Under no_grad torch 2.14's scan accepts mutated captures, but not aliased ones.

        `k` and `v` share a storage, and functionalization treats them as independent
        inputs, so a write to `k` would not be seen through `v`.
        """

        def body(c, x_t, k, v):
            k.add_(1.0)
            return c + 1, x_t @ v.T

        with (
            torch.no_grad(),
            self.assertRaisesRegex(UncapturedHigherOrderOpError, MUTATED_ALIAS),
        ):
            self._compile(self._scan_over_kv(body))(self.x, self.kv.clone())

    @expects_raise
    def test_out_sharing_a_storage_with_an_operand_is_rejected(self):
        """for_each_tile's out= destination may not share a storage with an operand."""

        index = torch.arange(8).reshape(4, 2)

        def fn(x, buf):
            w, dest = buf[:4], buf[4:]

            def body(_, tiles):
                x_tile, w_whole = tiles
                return None, x_tile @ w_whole

            return for_each_tile(
                body,
                (x, w),
                dims=(0, None),
                tile_size=2,
                out_dim=Gather(0, index),
                out=dest,
            )[1]

        with (
            torch.no_grad(),
            self.assertRaisesRegex(UncapturedHigherOrderOpError, MUTATED_ALIAS),
        ):
            self._compile(fn)(self.x, torch.randn(12, 6))

    def test_returning_an_input_is_rejected(self):
        fn = self._scan_over_kv(lambda c, x_t, k, v: (c + 1, k))
        with self.assertRaisesRegex(Exception, "(?i)aliasing"):
            self._compile(fn)(self.x, self.kv)

    def test_output_output_aliasing_is_rejected(self):
        def body(c, x_t, k, v):
            y = x_t @ k.T @ v
            return c + 1, (y, y)

        with self.assertRaisesRegex(Exception, "(?i)aliasing"):
            self._compile(self._scan_over_kv(body))(self.x, self.kv)

    def test_other_hops_stay_strict(self):
        """Only scan is relaxed: cond rejects aliased closures, also inside a scan."""

        def cond_on(x, k, v):
            return torch.cond(x.sum() > 0, lambda: x @ k.T @ v, lambda: x @ v.T @ k, ())

        def top_level(x, kv):
            k, v = kv.split(4, dim=-1)
            return cond_on(x, k, v)

        nested = self._scan_over_kv(lambda c, x_t, k, v: (c + 1, cond_on(x_t, k, v)))
        # 2.13's cond itself accepts aliasing once grad is disabled.
        for name, fn in (("cond", top_level), ("cond inside scan", nested)):
            with self.subTest(name), torch.enable_grad():
                torch._dynamo.reset()
                with self.assertRaisesRegex(Exception, "(?i)aliasing"):
                    self._compile(fn)(self.x, self.kv)


class TestRepeatedOperand(unittest.TestCase):
    """One tensor passed as two operands reaches the loop once (#7198).

    Two loop inputs on one buffer make torch copy one of them in full before the
    loop. Under a trip count declared with dynamic= that copy is refused on Spyre.
    """

    def setUp(self):
        torch._dynamo.reset()
        self.x = torch.randn(8, 4)

    @staticmethod
    def _xs_leaves(fn, *args):
        """How many xs leaves the top-level scan of `fn` takes."""
        from torch._higher_order_ops.scan import scan_op
        from torch.fx.experimental.proxy_tensor import make_fx

        gm = make_fx(fn, tracing_mode="fake")(*args)
        (node,) = [n for n in gm.graph.nodes if n.target is scan_op]
        return len(node.args[2])

    @staticmethod
    def _tracers(fn):
        from torch.fx.experimental.proxy_tensor import make_fx

        return {
            "eager": fn,
            "make_fx": lambda *a: make_fx(fn, tracing_mode="fake")(*a)(*a),
            "torch.compile": torch.compile(fn, backend="inductor", fullgraph=True),
        }

    @staticmethod
    def _gram(x):
        def body(acc, tiles):
            left, right = tiles
            return acc + left.transpose(0, 1) @ right, None

        acc, _ = for_each_tile(
            body, (x, x), dims=(0, 0), tile_size=2, init=x.new_zeros((4, 4))
        )
        return acc

    def test_same_tensor_sliced_twice_is_one_loop_input(self):
        self.assertEqual(self._xs_leaves(self._gram, self.x), 1)
        for name, run in self._tracers(self._gram).items():
            with self.subTest(tracer=name):
                torch.testing.assert_close(run(self.x), self.x.T @ self.x)

    def test_the_body_sees_one_tile_at_both_positions(self):
        def fn(x):
            def body(acc, tiles):
                same = 1.0 if tiles[0] is tiles[1] else 0.0
                return acc + same * tiles[0].sum(), None

            acc, _ = for_each_tile(
                body, (x, x), dims=(0, 0), tile_size=2, init=torch.zeros(())
            )
            return acc

        for name, run in self._tracers(fn).items():
            with self.subTest(tracer=name):
                torch.testing.assert_close(run(self.x), self.x.sum())

    def test_same_tensor_between_other_operands(self):
        """The repeat is not the first operand, and an invariant sits between."""
        w = torch.randn(4, 4)
        y = torch.randn(8, 4)

        def fn(x, y, w):
            def body(acc, tiles):
                y_tile, x_tile, w_whole, x_again = tiles
                return acc + (y_tile + x_tile).transpose(0, 1) @ x_again @ w_whole, None

            acc, _ = for_each_tile(
                body,
                (y, x, w, x),
                dims=(0, 0, None, 0),
                tile_size=2,
                init=x.new_zeros((4, 4)),
            )
            return acc

        self.assertEqual(self._xs_leaves(fn, self.x, y, w), 2)
        ref = (y + self.x).T @ self.x @ w
        for name, run in self._tracers(fn).items():
            with self.subTest(tracer=name):
                torch.testing.assert_close(run(self.x, y, w), ref, rtol=1e-4, atol=1e-5)

    def test_one_index_gathering_two_pools_is_one_loop_input(self):
        keys, values = torch.randn(6, 4), torch.randn(6, 4)
        index = torch.tensor([4, 0, 3])

        def fn(keys, values, index):
            def body(acc, tiles):
                k_tile, v_tile = tiles
                return acc + k_tile.transpose(0, 1) @ v_tile, None

            acc, _ = for_each_tile(
                body,
                (keys, values),
                dims=(Gather(0, index), Gather(0, index)),
                tile_size=1,
                init=keys.new_zeros((4, 4)),
            )
            return acc

        self.assertEqual(self._xs_leaves(fn, keys, values, index), 1)
        ref = keys[index].T @ values[index]
        for name, run in self._tracers(fn).items():
            with self.subTest(tracer=name):
                torch.testing.assert_close(
                    run(keys, values, index), ref, rtol=1e-4, atol=1e-5
                )

    def test_a_different_dim_stays_its_own_loop_input(self):
        """Only the same tensor tiled the same way shares a leaf."""
        square = torch.randn(4, 4)

        def fn(x):
            def body(acc, tiles):
                rows, cols = tiles
                return acc + (rows @ cols).sum(), None

            acc, _ = for_each_tile(
                body, (x, x), dims=(0, 1), tile_size=2, init=torch.zeros(())
            )
            return acc

        self.assertEqual(self._xs_leaves(fn, square), 2)
        ref = sum((r @ c).sum() for r, c in zip(square.split(2, 0), square.split(2, 1)))
        for name, run in self._tracers(fn).items():
            with self.subTest(tracer=name):
                torch.testing.assert_close(run(square), ref, rtol=1e-4, atol=1e-5)

    def test_reverse_visits_the_shared_tiles_backwards(self):
        def fn(x):
            def body(acc, tiles):
                left, right = tiles
                return acc * 0.5 + (left * right).sum(), None

            acc, _ = for_each_tile(
                body,
                (x, x),
                dims=(0, 0),
                tile_size=2,
                init=torch.zeros(()),
                reverse=True,
            )
            return acc

        ref = torch.zeros(())
        for tile in reversed(self.x.split(2, dim=0)):
            ref = ref * 0.5 + (tile * tile).sum()
        self.assertEqual(self._xs_leaves(fn, self.x), 1)
        for name, run in self._tracers(fn).items():
            with self.subTest(tracer=name):
                torch.testing.assert_close(run(self.x), ref)


# The package re-exports the `for_each_tile` function under the submodule's name, so
# the module itself is only reachable through `sys.modules`.
_FET_MODULE = "torch_spyre._inductor.wsr.for_each_tile"
_RAII_PYTHONS = (3, 12) <= sys.version_info[:2] < (3, 14)


class TestScanCRecursionBudget(unittest.TestCase):
    """The nested `scan` compile's C-recursion budget (#4973).

    Raised on s390x only (CPython caps C recursion at 800 there, 10000 elsewhere),
    never lowered, and always restored.
    """

    def setUp(self):
        torch._dynamo.reset()
        self.m = sys.modules[_FET_MODULE]
        saved = torch._dynamo.get_recursion_limit()
        self.addCleanup(torch._dynamo.set_recursion_limit, saved)
        if saved != -1:
            torch._dynamo.set_recursion_limit(-1)
        self.x = torch.randn(4, 8)

    def _run_eager(self):
        """A reduction loop run outside Dynamo, so `scan` compiles its own body."""
        final, _ = self.m.for_each_tile(
            lambda c, t: (c + t[0].sum(0), None),
            (self.x,),
            dims=0,
            tile_size=1,
            init=torch.zeros(8),
        )
        return final

    def _spy_set_limit(self):
        return mock.patch.object(
            torch._dynamo,
            "set_recursion_limit",
            wraps=torch._dynamo.set_recursion_limit,
        )

    def _target(self):
        return self.m._scan_c_recursion_target("s390x", sys.version_info[:2])

    def test_eager_no_runtime_warning(self):
        """Dynamo warns when a new C limit is below the remaining budget."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            torch.testing.assert_close(self._run_eager(), self.x.sum(0))

    def test_target_gating(self):
        target = self.m._scan_c_recursion_target
        for machine in ("x86_64", "aarch64", "ppc64le", "AMD64", "arm64"):
            for py in ((3, 11), (3, 12), (3, 13), (3, 14)):
                with self.subTest(machine=machine, py=py):
                    self.assertIsNone(target(machine, py))
        for py in ((3, 11), (3, 14), (3, 15)):
            with self.subTest(machine="s390x", py=py):
                self.assertIsNone(target("s390x", py))
        for py in ((3, 12), (3, 13)):
            with self.subTest(machine="s390x", py=py):
                # Above CPython's s390x default, or it would lower the budget.
                self.assertGreater(
                    target("s390x", py), self.m._S390X_CPYTHON_C_RECURSION_LIMIT
                )

    def test_non_s390x_never_touches_limit(self):
        with (
            mock.patch("platform.machine", return_value="x86_64"),
            mock.patch.object(
                torch._dynamo,
                "get_recursion_limit",
                wraps=torch._dynamo.get_recursion_limit,
            ) as get_spy,
            self._spy_set_limit() as spy,
        ):
            torch.testing.assert_close(self._run_eager(), self.x.sum(0))
        get_spy.assert_not_called()
        spy.assert_not_called()
        self.assertEqual(torch._dynamo.get_recursion_limit(), -1)

    @unittest.skipUnless(_RAII_PYTHONS, "Dynamo's C-recursion RAII is 3.12/3.13 only")
    def test_limit_restored(self):
        target = self._target()
        with (
            warnings.catch_warnings(),
            mock.patch("platform.machine", return_value="s390x"),
        ):
            # Off s390x the target is below the host's remaining budget and warns.
            warnings.simplefilter("ignore", RuntimeWarning)
            with self._spy_set_limit() as spy:
                torch.testing.assert_close(self._run_eager(), self.x.sum(0))
            # Compare args, not mock.call objects: PyTorch's TestCase.assertEqual
            # (used under the OOT wrapper) compares those tuples element-wise.
            self.assertEqual([c.args for c in spy.call_args_list], [(target,), (-1,)])
            self.assertEqual(torch._dynamo.get_recursion_limit(), -1)

            # A caller's limit at or above the target is left alone.
            torch._dynamo.set_recursion_limit(target + 1)
            with self._spy_set_limit() as spy:
                torch.testing.assert_close(self._run_eager(), self.x.sum(0))
            spy.assert_not_called()
            self.assertEqual(torch._dynamo.get_recursion_limit(), target + 1)

    @unittest.skipUnless(_RAII_PYTHONS, "Dynamo's C-recursion RAII is 3.12/3.13 only")
    def test_limit_restored_when_body_raises(self):
        target = self._target()
        seen = []

        def failing_scan(*args, **kwargs):
            seen.append(torch._dynamo.get_recursion_limit())
            raise ValueError("boom")

        with (
            warnings.catch_warnings(),
            mock.patch("platform.machine", return_value="s390x"),
            mock.patch.object(self.m, "scan", side_effect=failing_scan),
        ):
            warnings.simplefilter("ignore", RuntimeWarning)
            with self.assertRaisesRegex(ValueError, "boom"):
                self._run_eager()
        self.assertEqual(seen, [target])
        self.assertEqual(torch._dynamo.get_recursion_limit(), -1)


class TestTraceUnderMakeFx(unittest.TestCase):
    """A `for_each_tile` reached under make_fx -- i.e. from an AOT decomposition such as
    the SDPA tiling -- emits its `scan` without re-entering Dynamo (torch-spyre#4885).

    Re-entering `torch.compile` per level cost ~180 CPython C-recursion levels per nest
    level, which a GQA SDPA nest exhausts under s390x's 800-level C budget.
    """

    def setUp(self):
        torch._dynamo.reset()

    @staticmethod
    def _trace(fn, *args):
        from torch.fx.experimental.proxy_tensor import make_fx

        return make_fx(fn, tracing_mode="fake")(*args)

    @staticmethod
    def _graph_modules(gm):
        return [m for m in gm.modules() if isinstance(m, torch.fx.GraphModule)]

    def test_nested_levels_do_not_reenter_dynamo(self):
        from unittest import mock

        import torch._higher_order_ops.utils as hop_utils

        depth = 6
        traced = []

        def nest(x, level=0):
            if level == depth:
                return x * 2

            def body(_, tiles):
                traced.append(level)
                return None, nest(tiles[0], level + 1)

            return for_each_tile(body, (x,), dims=level, tile_size=1, out_dim=level)[1]

        x = torch.randn(*([2] * depth), 8)
        # `scan()`'s way into Dynamo outside a Dynamo trace.
        with mock.patch.object(
            hop_utils, "_hop_compile_and_call", wraps=hop_utils._hop_compile_and_call
        ) as compile_and_call:
            gm = self._trace(lambda x: nest(x), x)
        compile_and_call.assert_not_called()
        # Checking a body reads the graph trace_scan built; it never traces it again.
        self.assertEqual(sorted(traced), list(range(depth)))
        scans = [
            node
            for m in self._graph_modules(gm)
            for node in m.graph.nodes
            if node.target is torch.ops.higher_order.scan
        ]
        self.assertEqual(len(scans), depth)
        torch.testing.assert_close(gm(x), x * 2)

    def test_operands_read_whole_are_lifted(self):
        """Invariants and Gather pools enter as scan inputs, never as constants."""
        x, w, pool = torch.randn(3, 8), torch.randn(8), torch.randn(6, 8)
        index = torch.tensor([4, 1, 3])

        def fn(x, w, pool, index):
            def body(acc, tiles):
                x_t, w_t, row = tiles
                return acc + (x_t * row).squeeze(0) * w_t, None

            acc, _ = for_each_tile(
                body,
                (x, w, pool),
                dims=(0, None, Gather(0, index)),
                tile_size=1,
                init=torch.zeros(8),
            )
            return acc

        gm = self._trace(fn, x, w, pool, index)
        for m in self._graph_modules(gm):
            for node in m.graph.nodes:
                if node.op == "get_attr":
                    self.assertNotIsInstance(getattr(m, node.target), torch.Tensor)
        args = (x, w, pool, index)
        torch.testing.assert_close(gm(*args), (x * pool[index] * w).sum(0))
        torch.testing.assert_close(gm(*args), fn(*args))

    def test_matches_dynamo_path(self):
        """Map and reduction modes, forward and reversed, agree with eager `scan()`."""
        x = torch.randn(4, 6, 8)

        def map_dim1(x, reverse):
            def body(_, tiles):
                return None, tiles[0] * 3

            return for_each_tile(
                body, (x,), dims=1, tile_size=2, out_dim=1, reverse=reverse
            )[1]

        def single_carry(x, reverse):
            def body(acc, tiles):
                return acc * 0.5 + tiles[0].sum(0), None

            return for_each_tile(
                body,
                (x,),
                dims=0,
                tile_size=1,
                init=torch.zeros(6, 8),
                reverse=reverse,
            )[0]

        def multi_carry_with_output(x, reverse):
            def body(carry, tiles):
                m, s = carry
                t = tiles[0]
                return (torch.maximum(m, t.amax(1)), s + t.sum(1)), t.exp()

            (m, s), out = for_each_tile(
                body,
                (x,),
                dims=0,
                tile_size=2,
                init=(torch.full((2, 8), float("-inf")), torch.zeros(2, 8)),
                out_dim=0,
                reverse=reverse,
            )
            return m, s, out

        for fn, reverse in itertools.product(
            (map_dim1, single_carry, multi_carry_with_output), (False, True)
        ):
            with self.subTest(fn=fn.__name__, reverse=reverse):
                torch._dynamo.reset()
                gm = self._trace(lambda x: fn(x, reverse), x)
                torch.testing.assert_close(gm(x), fn(x, reverse))

    def test_closed_over_traced_tensor_is_rejected(self):
        """make_fx would bake the capture into the body as a constant; refuse it."""

        def fn(x, w):
            w3 = w * 3

            def body(acc, tiles):
                return acc + tiles[0].squeeze(0) * w3, None

            return for_each_tile(body, (x,), dims=0, tile_size=1, init=torch.zeros(8))[
                0
            ]

        with self.assertRaisesRegex(RuntimeError, "closes over a tensor"):
            self._trace(fn, torch.randn(4, 8), torch.randn(8))

    def test_operands_sharing_a_storage_are_supported(self):
        """Read-only inputs may share a storage, e.g. K and V split from one QKV."""

        def invariants(x, kv, rows):
            def body(_, tiles):
                x_t, k, v = tiles
                return None, x_t @ k.T @ v

            k, v = kv.split(4, dim=-1)
            return for_each_tile(
                body, (x, k, v), dims=(0, None, None), tile_size=2, out_dim=0
            )[1]

        def gather_pools(x, kv, rows):
            def body(acc, tiles):
                x_t, k_row, v_row = tiles
                return acc + (x_t * k_row * v_row).squeeze(0), None

            cache = kv.unflatten(-1, (2, 4))
            return for_each_tile(
                body,
                (x, cache[:, 0], cache[:, 1]),
                dims=(0, Gather(0, rows), Gather(0, rows.flip(0))),
                tile_size=1,
                init=torch.zeros(4),
            )[0]

        def sliced_and_invariant(x, kv, rows):
            def body(_, tiles):
                x_t, x_whole = tiles
                return None, x_t * x_whole.sum()

            _, out = for_each_tile(body, (x, x), dims=(0, None), tile_size=2, out_dim=0)
            return out

        def carry_init_views_an_operand(x, kv, rows):
            def body(acc, tiles):
                x_t, kv_whole = tiles
                return acc + kv_whole[1] * x_t.sum(), None

            return for_each_tile(
                body, (x, kv), dims=(0, None), tile_size=2, init=kv[0]
            )[0]

        def gather_expected(x, kv, rows):
            cache = kv.unflatten(-1, (2, 4))
            return (x * cache[rows, 0] * cache[rows.flip(0), 1]).sum(0)

        cases = {
            "K and V invariants": (
                invariants,
                lambda x, kv, rows: x @ kv[:, :4].T @ kv[:, 4:],
            ),
            "K and V Gather pools": (gather_pools, gather_expected),
            "one tensor sliced and invariant": (
                sliced_and_invariant,
                lambda x, kv, rows: x * x.sum(),
            ),
            "carry init viewing an operand": (
                carry_init_views_an_operand,
                lambda x, kv, rows: kv[0] + kv[1] * x.sum(),
            ),
        }
        args = (torch.randn(8, 4), torch.randn(6, 8), torch.arange(8) * 5 % 6)
        for name, (fn, expected) in cases.items():
            with self.subTest(name):
                torch._dynamo.reset()
                gm = self._trace(fn, *args)
                torch.testing.assert_close(gm(*args), expected(*args))

    def test_unsupported_bodies_are_rejected(self):
        """A body that writes to or returns one of its inputs fails to trace."""

        def map_x(body):
            return lambda x, w: for_each_tile(
                body, (x, w), dims=(0, None), tile_size=2, out_dim=0
            )

        def reduce_x(body, out_dim=None):
            return lambda x, w: for_each_tile(
                body,
                (x, w),
                dims=(0, None),
                tile_size=2,
                init=torch.zeros(4),
                out_dim=out_dim,
            )

        def writes_invariant(_, tiles):
            x_t, w = tiles
            return None, x_t * w.add_(1)

        def updates_carry_in_place(acc, tiles):
            return acc.add_(tiles[0].sum(0)) * 2, None

        def returns_view_of_invariant(_, tiles):
            return None, tiles[1].expand(2, 4)

        def passes_carry_through(acc, tiles):
            return acc, None

        def returns_carry_as_tile(acc, tiles):
            new_acc = acc + tiles[0].sum(0)
            return new_acc, new_acc.expand(2, 4)

        def inner_level_passes_carry_through(_, tiles):
            x_t, w = tiles
            acc, _ = for_each_tile(
                passes_carry_through,
                (x_t, w),
                dims=(0, None),
                tile_size=1,
                init=torch.zeros(4),
            )
            return None, x_t * acc

        cases = {
            "writes an invariant": (map_x(writes_invariant), "writes to an input"),
            "updates its carry in place": (
                reduce_x(updates_carry_in_place),
                "writes to an input",
            ),
            "returns a view of an invariant": (
                map_x(returns_view_of_invariant),
                "returns an input",
            ),
            "passes its carry through": (
                reduce_x(passes_carry_through),
                "returns an input",
            ),
            "returns its carry as the tile": (
                reduce_x(returns_carry_as_tile, out_dim=0),
                "returns an input",
            ),
            "inner level passes its carry through": (
                map_x(inner_level_passes_carry_through),
                "returns an input",
            ),
        }
        for name, (fn, message) in cases.items():
            with self.subTest(name):
                torch._dynamo.reset()
                with self.assertRaisesRegex(RuntimeError, message):
                    self._trace(fn, torch.randn(8, 4), torch.randn(4))

    def test_tensor_captures_rejected_in_all_tracing_modes(self):
        from torch.fx.experimental.proxy_tensor import make_fx

        def fn(x, w):
            captured = {"weight": w * 3}

            def body(acc, tiles):
                return acc + tiles[0].squeeze(0) * captured["weight"], None

            return for_each_tile(body, (x,), dims=0, tile_size=1, init=torch.zeros(4))

        for mode in ("real", "fake", "symbolic"):
            with (
                self.subTest(mode=mode),
                self.assertRaisesRegex(
                    RuntimeError, "closes over a tensor.*pass it as an operand"
                ),
            ):
                make_fx(fn, tracing_mode=mode)(torch.ones(3, 4), torch.ones(4))

    def test_literal_tensor_constants_rejected(self):
        def fn(x):
            def body(acc, tiles):
                return acc + tiles[0].squeeze(0) * torch.tensor(
                    [1.0, 2.0, 3.0, 4.0]
                ), None

            return for_each_tile(body, (x,), dims=0, tile_size=1, init=torch.zeros(4))

        with self.assertRaisesRegex(RuntimeError, "literal tensor constant"):
            self._trace(fn, torch.ones(3, 4))

    def test_carry_structure_changes_rejected(self):
        def fn(x, change):
            def body(carry, tiles):
                value = carry[0] + tiles[0].squeeze(0)
                return change(value), None

            return for_each_tile(
                body, (x,), dims=0, tile_size=1, init=(torch.zeros(4),)
            )

        for change in (
            lambda v: [v],
            lambda v: v,
            lambda v: (v, v.clone()),
            lambda v: (),
        ):
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(
                    RuntimeError, "next_carry must have the same pytree structure"
                ),
            ):
                self._trace(lambda x: fn(x, change), torch.ones(3, 4))

    def test_carry_metadata_changes_rejected(self):
        def fn(x, change):
            def body(carry, tiles):
                return change(carry + tiles[0].squeeze(0)), None

            return for_each_tile(body, (x,), dims=0, tile_size=1, init=torch.zeros(4))

        for change in (
            lambda v: v[:2].clone(),
            lambda v: v.double(),
            lambda v: v.to("meta"),
        ):
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(RuntimeError, "metadata.*mismatch|differ"),
            ):
                self._trace(lambda x: fn(x, change), torch.ones(3, 4))

    def test_non_tensor_output_leaves_rejected(self):
        def fn(x):
            return for_each_tile(
                lambda _, tiles: (None, {"tile": tiles[0] * 2, "count": 3}),
                (x,),
                dims=0,
                tile_size=1,
                out_dim=0,
            )

        with self.assertRaisesRegex(RuntimeError, "output leaves must be Tensors"):
            self._trace(fn, torch.ones(3, 4))

    def test_keyword_list_and_view_mutations_rejected(self):
        def write_out(x, w):
            torch.add(x.squeeze(0), 1, out=w)

        def write_list(x, w):
            torch._foreach_add_([w], 1)

        def write_view(x, w):
            w.view(2, 2).add_(1)

        def fn(x, w, mutate):
            def body(acc, tiles):
                mutate(*tiles)
                return acc + tiles[0].squeeze(0) * tiles[1], None

            return for_each_tile(
                body, (x, w), dims=(0, None), tile_size=1, init=torch.zeros(4)
            )

        for mutate in (write_out, write_list, write_view):
            with (
                self.subTest(mutate=mutate.__name__),
                self.assertRaisesRegex(RuntimeError, "writes to an input"),
            ):
                self._trace(
                    lambda x, w: fn(x, w, mutate), torch.ones(3, 4), torch.ones(4)
                )

    def test_nested_body_mutation_rejected(self):
        def fn(x, w):
            def outer(_, tiles):
                def inner(_, tiles):
                    tiles[1].add_(1)
                    return None, tiles[0] * tiles[1].sum()

                return None, for_each_tile(
                    inner, tiles, dims=(1, None), tile_size=1, out_dim=1
                )[1]

            return for_each_tile(outer, (x, w), dims=(0, None), tile_size=1, out_dim=0)

        with self.assertRaisesRegex(RuntimeError, "writes to an input"):
            self._trace(fn, torch.ones(3, 4), torch.ones(4))

    def test_output_pytree_aliases_rejected(self):
        def fn(x):
            def body(_, tiles):
                value = tiles[0] * 2
                return None, {"first": value, "second": (value.view_as(value),)}

            return for_each_tile(body, (x,), dims=0, tile_size=1, out_dim=0)

        with self.assertRaisesRegex(RuntimeError, "outputs sharing storage"):
            self._trace(fn, torch.ones(3, 4))

    def test_pytree_outputs_factories_and_local_mutation(self):
        from torch.fx.experimental.proxy_tensor import make_fx

        def fn(x, w):
            def body(_, tiles):
                value = tiles[0] * tiles[1]
                torch.add(value, 1, out=value)
                torch._foreach_add_([value], 2)
                return None, {"first": value, "second": (value * torch.full((), 2.0),)}

            return for_each_tile(
                body, (x, w), dims=(0, None), tile_size=1, out_dim=0, reverse=True
            )[1]

        x, w = torch.randn(3, 4), torch.randn(4)
        for mode in ("real", "fake", "symbolic"):
            with self.subTest(mode=mode):
                gm = make_fx(fn, tracing_mode=mode)(x, w)
                # A new value detects accidental specialization of the invariant.
                new_w = w + 7
                expected = x * new_w + 3
                torch.testing.assert_close(
                    gm(x, new_w), {"first": expected, "second": (expected * 2,)}
                )

    def test_direct_trace_does_not_adjust_c_recursion_budget(self):
        with (
            mock.patch("platform.machine", return_value="s390x"),
            mock.patch.object(torch._dynamo, "set_recursion_limit") as set_limit,
        ):
            gm = self._trace(
                lambda x: for_each_tile(
                    lambda _, tiles: (None, tiles[0] + 1),
                    (x,),
                    dims=0,
                    tile_size=1,
                    out_dim=0,
                )[1],
                torch.ones(3, 4),
            )
            set_limit.assert_not_called()
        torch.testing.assert_close(gm(torch.ones(3, 4)), torch.full((3, 4), 2.0))

    def test_invalid_scan_inputs_rejected(self):
        def fn(x, **kwargs):
            return for_each_tile(
                lambda carry, tiles: (carry, tiles[0] * 2),
                (x,),
                dims=0,
                tile_size=1,
                out_dim=0,
                **kwargs,
            )

        for init in ((), (2,), {"carry": "invalid"}):
            with (
                self.subTest(init=init),
                self.assertRaisesRegex(ValueError, "init must"),
            ):
                self._trace(lambda x: fn(x, init=init), torch.ones(3, 4))
        with self.assertRaisesRegex(ValueError, "over zero tiles has no output tile"):
            self._trace(fn, torch.ones(0, 4))
        with self.assertRaisesRegex(TypeError, "reverse must be a bool"):
            self._trace(lambda x: fn(x, reverse=1), torch.ones(3, 4))


class TestZeroTileWalk(unittest.TestCase):
    """A static count of zero tiles runs no loop at all.

    The device loop runs its first trip before it tests its count, so a walk of no
    tiles cannot be a loop of no trips; it is decided while tracing instead. The
    carry is a copy of init and an out= destination is returned untouched.
    """

    def setUp(self):
        torch._dynamo.reset()

    @staticmethod
    def _sum_rows(x, init):
        return for_each_tile(
            lambda carry, tiles: (carry + tiles[0], None),
            (x,),
            dims=0,
            tile_size=1,
            init=init,
        )

    def test_reduction_returns_a_copy_of_init(self):
        init = torch.full((1, 4), 3.0)
        carry, out = self._sum_rows(torch.ones(0, 4), init)
        self.assertIsNone(out)
        torch.testing.assert_close(carry, init)
        self.assertNotEqual(carry.data_ptr(), init.data_ptr())

    def test_pytree_carry_is_copied_leaf_by_leaf(self):
        init = {"max": torch.full((2, 1), -1.0), "acc": (torch.ones(2, 4),)}
        carry, _ = for_each_tile(
            lambda c, tiles: (c, None),
            (torch.ones(0, 4),),
            dims=0,
            tile_size=1,
            init=init,
        )
        torch.testing.assert_close(carry, init)
        self.assertNotEqual(carry["acc"][0].data_ptr(), init["acc"][0].data_ptr())

    def test_compiled_reduction_emits_no_loop(self):
        init = torch.full((1, 4), 3.0)
        with post_grad_graphs() as graphs:
            compiled = torch.compile(self._sum_rows, backend="inductor", fullgraph=True)
            carry, _ = compiled(torch.ones(0, 4), init)
        torch.testing.assert_close(carry, init)
        for gm in graphs:
            self.assertFalse(
                [t for _, t in live_nodes(gm) if "while_loop" in t],
                "a walk of zero tiles emitted a loop",
            )

    def test_empty_gather_index_returns_init(self):
        pool = torch.arange(12.0).reshape(3, 4)
        init = torch.zeros(1, 4)
        carry, _ = for_each_tile(
            lambda c, tiles: (c + tiles[0], None),
            (pool,),
            dims=Gather(0, torch.zeros(0, dtype=torch.int32)),
            tile_size=1,
            init=init,
        )
        torch.testing.assert_close(carry, init)

    def test_out_destination_is_returned_unchanged(self):
        dest = torch.full((3, 4), 7.0)
        with torch.no_grad():
            carry, out = for_each_tile(
                lambda _, tiles: (None, tiles[0] * 2),
                (torch.ones(0, 4),),
                dims=0,
                tile_size=1,
                out_dim=Gather(0, torch.zeros(0, dtype=torch.int32)),
                out=dest,
            )
        self.assertIsNone(carry)
        self.assertIs(out, dest)
        torch.testing.assert_close(dest, torch.full((3, 4), 7.0))

    def test_stacked_output_is_refused(self):
        with self.assertRaisesRegex(ValueError, "over zero tiles has no output tile"):
            for_each_tile(
                lambda _, tiles: (None, tiles[0]),
                (torch.ones(0, 4),),
                dims=0,
                tile_size=1,
                out_dim=0,
            )

    def test_declared_size_of_zero_is_refused(self):
        """A declared size that may be 0 would run one trip there: the reservation
        refuses min=0 and points at the static walk."""
        from torch_spyre._monkey_patch import _parse_dynamic_spec

        with self.assertRaisesRegex(
            ValueError, "min=0 is not supported.*statically empty"
        ):
            _parse_dynamic_spec({0: {"min": 0, "max": 8}}, (8, 64))


class TestSliceTileSpecValidation(unittest.TestCase):
    """Slice(dim, extent)'s own validation in _normalize_in_specs (#5763).

    Eager, no torch.compile: _normalize_in_specs raises before for_each_tile ever
    reaches scan, so these are plain Python checks, not compiled-path failures.
    """

    def setUp(self):
        torch._dynamo.reset()

    def test_extent_must_be_a_positive_int(self):
        x = torch.randn(4, 8)
        for bad_extent in (0, -1, 1.5, True):
            with self.subTest(extent=bad_extent):
                with self.assertRaisesRegex(
                    ValueError, "Slice extent.*must be a positive int"
                ):
                    for_each_tile(
                        lambda c, t: (c + t[0], None),
                        (x,),
                        dims=(Slice(0, extent=bad_extent),),
                        tile_size=1,
                        init=torch.zeros(1, 8),
                    )

    def test_rejects_ragged_tiles(self):
        x = torch.randn(5, 8)  # 5 is not a multiple of extent=2
        with self.assertRaisesRegex(ValueError, "not a multiple of Slice extent=2"):
            for_each_tile(
                lambda c, t: (c + t[0], None),
                (x,),
                dims=(Slice(0, extent=2),),
                tile_size=1,
                init=torch.zeros(2, 8),
            )

    def test_num_tiles_must_match_other_operands(self):
        x = torch.randn(4, 8)  # tile_size=1 on a plain int dims entry -> 4 trips
        y = torch.randn(6, 8)  # Slice(extent=3) -> 2 trips, mismatched
        with self.assertRaisesRegex(
            ValueError, "operands must yield the same number of tiles"
        ):
            for_each_tile(
                lambda c, t: (c, None),
                (x, y),
                dims=(0, Slice(0, extent=3)),
                tile_size=1,
                init=torch.zeros(1, 8),
            )

    def test_extent_differing_from_tile_size_runs_in_eager(self):
        """The validated case actually runs end to end outside Dynamo too."""
        x, w, sw = slice_scale_table_inputs()
        acc = slice_scale_table_fn(x, w, sw)
        torch.testing.assert_close(acc, slice_scale_table_ref(x, w, sw))

    def test_tile_size_rejected_when_only_slice_entries(self):
        """tile_size is unread when every tiled operand is Slice, not plain int.

        Mirrors the existing no-sliced-operand guard (a gathered-only call also
        rejects tile_size != 1, for the same "a wrong value would silently look
        right" reason): Slice carries its own extent and also never reads
        tile_size, but it still produces Kind.SLICE like a plain int entry does,
        so a stale tile_size must be caught here too rather than only when there
        is no SLICE-kind operand at all.
        """
        x = torch.randn(4, 8)
        with self.assertRaisesRegex(ValueError, "no operand has a plain int"):
            for_each_tile(
                lambda c, t: (c + t[0], None),
                (x,),
                dims=(Slice(0, extent=2),),
                tile_size=3,
                init=torch.zeros(2, 8),
            )


class TestWhileLoopMutationBackportProbe(unittest.TestCase):
    """Detects when the pinned torch no longer needs torch-spyre's 2.14 backport.

    `_patch_while_loop_additional_input_mutation` backports pytorch/pytorch#195393,
    which torch 2.15 carries: a while_loop declares its writes to the tensors it
    captures. The probe runs the stock `WhileLoop.create`, with the patch undone. On
    2.14 the write is lost, which `TestCallerOwnedOutput` relies on the patch to
    prevent. A strict XPASS means the pinned torch has the fix: delete the patch,
    its call in `_patch_tensor_for_spyre`, and this probe.
    """

    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason=(
            "torch 2.14's WhileLoop.create registers no MutationOutput for a mutated "
            "additional input (pytorch/pytorch#195393, in torch 2.15), so Inductor "
            "drops the loop and the read of dest after it sees zeros"
        ),
    )
    def test_stock_while_loop_keeps_a_write_to_a_captured_tensor(self):
        from torch._higher_order_ops.scan import scan
        from torch._inductor import config as inductor_config
        from torch._inductor import ir

        create = ir.WhileLoop.create.__func__
        stock = classmethod(getattr(create, "__wrapped__", create))

        def fn(x, dest):
            def step(carry, x_t):
                i, pad = carry
                dest.view(4, 2, 6).index_copy_(0, i.reshape(1), (2 * x_t).unsqueeze(0))
                # The second carry avoids 2.14's single-flat-output bug (#197832).
                return (i + 1, pad + 1), ()

            zero = torch.zeros((), dtype=torch.int64)
            scan(step, (zero, zero + 1), x.view(4, 2, 6))
            return dest.sum(dim=0)

        x = torch.randn(8, 6)
        torch._dynamo.reset()
        with (
            torch.no_grad(),
            mock.patch.object(ir.WhileLoop, "create", stock),
            # A cache hit would replay a graph compiled with the patch.
            inductor_config.patch(force_disable_caches=True),
        ):
            dest = torch.zeros(8, 6)
            col_sums = torch.compile(fn, backend="inductor", fullgraph=True)(x, dest)
        torch.testing.assert_close(dest, 2 * x)
        torch.testing.assert_close(col_sums, (2 * x).sum(dim=0))


class TestSingleFlatOutputScanProbe(unittest.TestCase):
    """Detects when the pinned torch lowers a scan whose only flat output is one tensor.

    torch 2.14 cannot (fixed by https://github.com/pytorch/pytorch/pull/197832, in
    torch 2.15), so for_each_tile gives such a scan a second scalar carry: the step
    counter of a one-leaf reduction (`count_mode`) and the extra scalar of map mode
    with `out=`. A strict XPASS means the pinned torch has the fix: drop both
    workarounds and this probe.
    """

    @pytest.mark.xfail(
        strict=True,
        raises=InductorError,
        reason=(
            "torch 2.14's decompose_scan_to_while_loop leaves the getitem users of a "
            "one-element scan result on the replacement, so lowering fails with "
            "'getitem is not an OpOverload' (pytorch/pytorch#197832, in torch 2.15)"
        ),
    )
    def test_stock_scan_with_one_flat_output_lowers(self):
        from torch._higher_order_ops.scan import scan
        from torch._inductor import config as inductor_config

        def fn(x):
            def step(acc, x_t):
                return acc + x_t, ()

            final, _ = scan(step, torch.zeros(4), x)
            return final

        x = torch.randn(3, 4)
        torch._dynamo.reset()
        with torch.no_grad(), inductor_config.patch(force_disable_caches=True):
            out = torch.compile(fn, backend="inductor", fullgraph=True)(x)
        torch.testing.assert_close(out, x.sum(dim=0))


class TestCallerOwnedOutput(unittest.TestCase):
    """`out=`: every step writes its output tile into the caller's tensor, in place.

    Same instrument as TestForEachTileLowering: the post-grad graphs, while_loop
    bodies included, must hold one while_loop per level and NO materialization -- no
    stacked `ys` and no clone of the destination, which is what writing in place is
    for. The destination must hold the result afterwards, and the call returns the
    caller's tensor itself.
    """

    def _assert_writes_in_place(self, fn, make_args, ref, *, loops=1):
        """Check `fn` eagerly and compiled, each on fresh arguments, under no_grad.

        `make_args()` returns fresh inputs whose last one is the destination, and
        `fn(*args)` returns `(final_carry, out)` exactly as for_each_tile does.
        `ref` is the expected destination contents.
        """
        torch._dynamo.reset()
        with torch.no_grad():
            args = make_args()
            _, out = fn(*args)
            self.assertIs(out, args[-1])
            torch.testing.assert_close(args[-1], ref)

            args = make_args()
            with post_grad_graphs() as graphs:
                compiled = torch.compile(fn, backend="inductor", fullgraph=True)
                (_, out), code = run_and_get_code(compiled, *args)
        torch.testing.assert_close(args[-1], ref)
        torch.testing.assert_close(out, ref)
        self.assertEqual(out.data_ptr(), args[-1].data_ptr())

        self.assertTrue(graphs, "no post-grad graph captured (FX graph cache hit?)")
        nodes = live_nodes(graphs[-1])
        found_loops = [t for _, t in nodes if "while_loop" in t]
        copies = [(d, t) for d, t in nodes if any(m in t for m in MATERIALIZE)]
        self.assertEqual(len(found_loops), loops, f"while_loop nodes: {found_loops}")
        self.assertEqual(copies, [], f"materializations: {copies}")
        self.assertEqual("\n".join(code).count("while should_loop:"), loops)

    @staticmethod
    def _row_index(n, rows, pool_rows, seed=0):
        """`[n, rows]` distinct pool rows, so every scattered row has one writer."""
        generator = torch.Generator().manual_seed(seed)
        perm = torch.randperm(pool_rows, generator=generator)
        return perm[: n * rows].reshape(n, rows).contiguous()

    def test_destination_is_a_view_of_a_larger_tensor(self):
        """`out` is a column band of a wider tensor; the other columns stay intact."""
        (X, Y), ref = matmul_inputs()
        index = self._row_index(M // 2, 2, M)
        wide = torch.randn(M, N + 4)

        def fn(X, Y, wide):
            def body(_, ops):
                x_tile, y_whole = ops
                return None, x_tile @ y_whole

            dest = wide[:, 2 : 2 + N]
            for_each_tile(
                body,
                (X, Y),
                dims=(0, None),
                tile_size=2,
                out_dim=Gather(0, index),
                out=dest,
            )
            return None, wide

        expected = wide.clone()
        expected[index.reshape(-1), 2 : 2 + N] = ref
        torch._dynamo.reset()
        with torch.no_grad():
            eager_wide = wide.clone()
            fn(X, Y, eager_wide)
            torch.testing.assert_close(eager_wide, expected)
            compiled_wide = wide.clone()
            with post_grad_graphs() as graphs:
                torch.compile(fn, backend="inductor", fullgraph=True)(
                    X, Y, compiled_wide
                )
        torch.testing.assert_close(compiled_wide, expected)
        nodes = live_nodes(graphs[-1])
        copies = [(d, t) for d, t in nodes if any(m in t for m in MATERIALIZE)]
        self.assertEqual(copies, [], f"materializations: {copies}")

    def test_destination_read_after_the_loop(self):
        """Reads of `out` later in the same graph see the loop's writes.

        On torch 2.14 they need `_patch_while_loop_additional_input_mutation`: without
        it the while_loop does not declare its write to `out`, so the reads are not
        ordered after it, and the loop itself is dropped as dead code.
        """
        (X, Y), ref = matmul_inputs()
        index = self._row_index(M // 2, 2, M)
        expected = torch.zeros(M, N)
        expected[index.reshape(-1)] = ref

        def fn(X, Y, dest):
            def body(_, ops):
                x_tile, y_whole = ops
                return None, x_tile @ y_whole

            for_each_tile(
                body,
                (X, Y),
                dims=(0, None),
                tile_size=2,
                out_dim=Gather(0, index),
                out=dest,
            )
            return dest.sum(dim=0), dest * 2

        torch._dynamo.reset()
        with torch.no_grad():
            dest = torch.zeros(M, N)
            col_sums, doubled = torch.compile(fn, backend="inductor", fullgraph=True)(
                X, Y, dest
            )
        torch.testing.assert_close(dest, expected)
        torch.testing.assert_close(col_sums, expected.sum(dim=0))
        torch.testing.assert_close(doubled, expected * 2)

    def test_pytree_out(self):
        """Two output leaves, scattered into two caller buffers in flattened order."""
        (X, Y), ref = matmul_inputs()
        index = self._row_index(M // 2, 2, M)

        def fn(X, Y, dests):
            def body(_, ops):
                x_tile, y_whole = ops
                prod = x_tile @ y_whole
                return None, {"prod": prod, "relu": prod.relu()}

            return for_each_tile(
                body,
                (X, Y),
                dims=(0, None),
                tile_size=2,
                out_dim=Gather(0, index),
                out=dests,
            )

        expected = torch.zeros(M, N)
        expected[index.reshape(-1)] = ref
        torch._dynamo.reset()
        with torch.no_grad():
            for name, run in (
                ("eager", fn),
                ("compiled", torch.compile(fn, backend="inductor", fullgraph=True)),
            ):
                with self.subTest(name):
                    dests = {"prod": torch.zeros(M, N), "relu": torch.zeros(M, N)}
                    run(X, Y, dests)
                    torch.testing.assert_close(dests["prod"], expected)
                    torch.testing.assert_close(dests["relu"], expected.relu())

    def test_reduction_level_with_out(self):
        """Split-K whose carry accumulates while each step's partial product is kept.

        Step `i` scatters its `(M, N)` partial product into the rows `index[i]` of
        `out`, and the carry still returns the full product.
        """
        (X, Y), ref = matmul_inputs()
        TK = 3
        nK = K // TK
        index = self._row_index(nK, M, nK * M)
        partials = torch.cat(
            [X[:, i * TK : (i + 1) * TK] @ Y[i * TK : (i + 1) * TK] for i in range(nK)]
        )
        expected = torch.zeros(nK * M, N)
        expected[index.reshape(-1)] = partials

        def fn(X, Y, dest):
            def body(acc, ops):
                x_tile, y_tile = ops
                prod = x_tile @ y_tile
                return acc + prod, prod

            return for_each_tile(
                body,
                (X, Y),
                dims=(-1, 0),
                tile_size=TK,
                init=torch.zeros(M, N),
                out_dim=Gather(0, index),
                out=dest,
            )

        self._assert_writes_in_place(
            fn, lambda: (X, Y, torch.zeros(nK * M, N)), expected
        )
        with torch.no_grad():
            acc, _ = fn(X, Y, torch.zeros(nK * M, N))
        torch.testing.assert_close(acc, ref)

    def test_out_dim_0(self):
        """Case A into a caller buffer: tile `i` lands at `out[2*i : 2*i + 2]`."""
        (X, Y), ref = matmul_inputs()

        def fn(X, Y, dest):
            def body(_, ops):
                x_tile, y_whole = ops
                return None, x_tile @ y_whole

            return for_each_tile(
                body, (X, Y), dims=(0, None), tile_size=2, out_dim=0, out=dest
            )

        self._assert_writes_in_place(fn, lambda: (X, Y, torch.zeros(M, N)), ref)

    def test_out_dim_1_needs_no_fold_copy(self):
        """Case B into a caller buffer: the fold copy case B pays is gone."""
        (X, Y), ref = matmul_inputs()

        def fn(X, Y, dest):
            def body(_, ops):
                x_whole, y_tile = ops
                return None, x_whole @ y_tile

            return for_each_tile(
                body, (X, Y), dims=(None, 1), tile_size=2, out_dim=1, out=dest
            )

        self._assert_writes_in_place(fn, lambda: (X, Y, torch.zeros(M, N)), ref)

    def test_out_dim_int_into_a_view_of_a_larger_tensor(self):
        """`out` is a column band of a wider tensor: the unflattened view is reinplaced."""
        (X, Y), ref = matmul_inputs()
        wide = torch.randn(M, N + 4)

        def fn(X, Y, wide):
            def body(_, ops):
                x_tile, y_whole = ops
                return None, x_tile @ y_whole

            dest = wide[:, 2 : 2 + N]
            for_each_tile(
                body, (X, Y), dims=(0, None), tile_size=2, out_dim=0, out=dest
            )
            return None, wide

        expected = wide.clone()
        expected[:, 2 : 2 + N] = ref
        torch._dynamo.reset()
        with torch.no_grad():
            eager_wide = wide.clone()
            fn(X, Y, eager_wide)
            torch.testing.assert_close(eager_wide, expected)
            compiled_wide = wide.clone()
            with post_grad_graphs() as graphs:
                torch.compile(fn, backend="inductor", fullgraph=True)(
                    X, Y, compiled_wide
                )
        torch.testing.assert_close(compiled_wide, expected)
        nodes = live_nodes(graphs[-1])
        copies = [(d, t) for d, t in nodes if any(m in t for m in MATERIALIZE)]
        self.assertEqual(copies, [], f"materializations: {copies}")

    def test_out_dim_int_on_a_reduction_level(self):
        """Split-K whose carry accumulates while each step's partial product is kept.

        Step `i`'s `(M, N)` partial product lands at rows `i*M : (i+1)*M` of `out`,
        and the carry still returns the full product.
        """
        (X, Y), ref = matmul_inputs()
        TK = 3
        nK = K // TK
        partials = torch.cat(
            [X[:, i * TK : (i + 1) * TK] @ Y[i * TK : (i + 1) * TK] for i in range(nK)]
        )

        def fn(X, Y, dest):
            def body(acc, ops):
                x_tile, y_tile = ops
                prod = x_tile @ y_tile
                return acc + prod, prod

            return for_each_tile(
                body,
                (X, Y),
                dims=(-1, 0),
                tile_size=TK,
                init=torch.zeros(M, N),
                out_dim=0,
                out=dest,
            )

        self._assert_writes_in_place(
            fn, lambda: (X, Y, torch.zeros(nK * M, N)), partials
        )
        with torch.no_grad():
            acc, _ = fn(X, Y, torch.zeros(nK * M, N))
        torch.testing.assert_close(acc, ref)

    @staticmethod
    def _split_m_into_start():
        """Split-M into the start of `scratch`, which may hold more rows."""

        def fn(X, Y, scratch):
            def body(_, ops):
                x_tile, y_whole = ops
                return None, x_tile @ y_whole

            return for_each_tile(
                body, (X, Y), dims=(0, None), tile_size=2, out_dim=0, out=scratch
            )

        return fn

    def test_out_dim_int_writes_the_start_of_a_larger_destination(self):
        """`out` longer than the tiles: they fill its start, the rest keeps its value."""
        (X, Y), ref = matmul_inputs()
        expected = torch.full((M + 4, N), 7.0)
        expected[:M] = ref
        self._assert_writes_in_place(
            self._split_m_into_start(),
            lambda: (X, Y, torch.full((M + 4, N), 7.0)),
            expected,
        )

    def test_out_dim_int_with_a_varying_trip_count(self):
        """One graph writes the start of a scratch sized for the largest trip count.

        ``aot_eager``: Inductor's CPU codegen of a while_loop does not bind a
        symbolic trip count, with or without ``out=``.
        """
        from torch._dynamo.testing import CompileCounterWithBackend

        (_, Y), _ = matmul_inputs()
        counter = CompileCounterWithBackend("aot_eager")
        compiled = torch.compile(
            self._split_m_into_start(), backend=counter, fullgraph=True
        )
        torch._dynamo.reset()
        with torch.no_grad():
            for rows in (4, 6, 10):
                X = torch.randn(rows, K)
                torch._dynamo.mark_dynamic(X, 0)
                scratch = torch.full((2 * M, N), 7.0)
                compiled(X, Y, scratch)
                expected = torch.full((2 * M, N), 7.0)
                expected[:rows] = X @ Y
                torch.testing.assert_close(scratch, expected, msg=f"at {rows} rows")
        self.assertEqual(counter.frame_count, 1)

    def test_reverse_lands_in_natural_order(self):
        (X, Y), ref = matmul_inputs()

        def fn(X, Y, dest):
            def body(_, ops):
                x_tile, y_whole = ops
                return None, x_tile @ y_whole

            return for_each_tile(
                body,
                (X, Y),
                dims=(0, None),
                tile_size=2,
                out_dim=0,
                out=dest,
                reverse=True,
            )

        self._assert_writes_in_place(fn, lambda: (X, Y, torch.zeros(M, N)), ref)

    def test_gather_scatters_one_row_per_step(self):
        """`out_dim=Gather(0, index)`: step `i` writes its row at `pool[index[i]]`.

        The rows `index` names are distinct, so the result is well defined. Under
        `reverse=True` the index row travels with the tile it belongs to, so the
        pool ends up the same.
        """
        torch.manual_seed(0)
        n, P, D = 5, 11, 6
        values = torch.randn(n, D)
        index = torch.randperm(P)[:n]
        initial = torch.randn(P, D)
        expected = initial.clone()
        expected[index] = values * 2

        def fn(values, pool, reverse):
            def body(_, tiles):
                (v,) = tiles
                return None, v * 2

            return for_each_tile(
                body,
                (values,),
                dims=0,
                tile_size=1,
                out_dim=Gather(0, index),
                out=pool,
                reverse=reverse,
            )

        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                self._assert_writes_in_place(
                    functools.partial(fn, reverse=reverse),
                    lambda: (values, initial.clone()),
                    expected,
                )

    def test_gather_scatters_index_rows(self):
        """A `[trip count, rows]` index writes `rows` rows per step (#5157's shape)."""
        torch.manual_seed(1)
        n, rows, P, D = 3, 4, 20, 6
        values = torch.randn(n * rows, D)
        index = torch.randperm(P)[: n * rows].reshape(n, rows).contiguous()
        initial = torch.randn(P, D)
        expected = initial.clone()
        expected[index.reshape(-1)] = values + 1

        def fn(values, pool):
            def body(_, tiles):
                (v,) = tiles
                return None, v + 1

            return for_each_tile(
                body,
                (values,),
                dims=0,
                tile_size=rows,
                out_dim=Gather(0, index),
                out=pool,
            )

        self._assert_writes_in_place(fn, lambda: (values, initial.clone()), expected)

    def test_gather_index_may_be_int32(self):
        """An int32 index works eagerly too, where index_copy_ takes only int64."""
        torch.manual_seed(2)
        n, rows, P, D = 3, 4, 20, 6
        values = torch.randn(n * rows, D)
        index = torch.randperm(P)[: n * rows].reshape(n, rows).to(torch.int32)
        initial = torch.randn(P, D)
        expected = initial.clone()
        expected[index.reshape(-1).long()] = values + 1

        def fn(values, pool):
            def body(_, tiles):
                (v,) = tiles
                return None, v + 1

            return for_each_tile(
                body,
                (values,),
                dims=0,
                tile_size=rows,
                out_dim=Gather(0, index),
                out=pool,
            )

        self._assert_writes_in_place(fn, lambda: (values, initial.clone()), expected)

    def test_gather_index_shared_with_an_operand_is_not_copied(self):
        """A row table that is both an operand and the index enters the loop once.

        Passed twice, it would be two loop carries on one buffer, and the second is
        cloned in full before the loop.
        """
        from torch._inductor import config as inductor_config

        torch.manual_seed(3)
        n, rows, P, D = 4, 8, 64, 6
        table = torch.randperm(P)[: n * rows].reshape(n, rows).contiguous()
        src = torch.randn(P, D)
        expected = torch.zeros(P, D)
        expected[table.reshape(-1)] = src[table.reshape(-1)] + 1

        def fn(table, src, dest):
            def body(_, tiles):
                rows_t, src_whole = tiles
                return None, src_whole.index_select(0, rows_t[0]) + 1

            for_each_tile(
                body,
                (table, src),
                dims=(0, None),
                tile_size=1,
                out_dim=Gather(0, table),
                out=dest,
            )

        torch._dynamo.reset()
        with torch.no_grad():
            dest = torch.zeros(P, D)
            fn(table, src, dest)
            torch.testing.assert_close(dest, expected)
            dest = torch.zeros(P, D)
            with inductor_config.patch(force_disable_caches=True):
                _, code = run_and_get_code(
                    torch.compile(fn, backend="inductor", fullgraph=True),
                    table,
                    src,
                    dest,
                )
        torch.testing.assert_close(dest, expected)
        self.assertNotIn(f"empty_strided_cpu(({n}, {rows})", "\n".join(code))

    @expects_raise
    def test_eager_gather_index_out_of_range_is_rejected(self):
        """An eager call checks each Gather index against its tensor's rows.

        A compiled Spyre kernel does not, and reads or writes such a row out of bounds.
        """
        values, pool = torch.randn(4, 6), torch.randn(10, 6)

        def run(in_index, out_index):
            return for_each_tile(
                lambda _, tiles: (None, tiles[0] + 1),
                (values if in_index is None else pool,),
                dims=0 if in_index is None else Gather(0, in_index),
                tile_size=1,
                out_dim=Gather(0, out_index),
                out=torch.zeros(10, 6),
            )

        cases = {
            "out index past the end": (
                None,
                torch.tensor([0, 1, 2, 10]),
                r"out_dim=Gather index names row 10, outside the 10 rows",
            ),
            "negative out index": (
                None,
                torch.tensor([0, -1, 2, 3]),
                r"out_dim=Gather index names row -1, outside the 10 rows",
            ),
            "input Gather index past the end": (
                torch.tensor([0, 1, 2, 10]),
                torch.arange(4),
                r"dims\[0\]=Gather index names row 10, outside the 10 rows",
            ),
        }
        with torch.no_grad():
            for name, (in_index, out_index, msg) in cases.items():
                with self.subTest(name), self.assertRaisesRegex(IndexError, msg):
                    run(in_index, out_index)

    def _split_m(
        self, out_dim=Gather(0, torch.arange(M).reshape(M // 2, 2)), out=None, **kwargs
    ):
        (X, Y), _ = matmul_inputs()

        def body(_, ops):
            x_tile, y_whole = ops
            return None, x_tile @ y_whole

        return for_each_tile(
            body,
            (X, Y),
            dims=(0, None),
            tile_size=2,
            out_dim=out_dim,
            out=out,
            **kwargs,
        )

    def test_grad_mode_is_rejected(self):
        with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "grad mode"):
            self._split_m(out=torch.zeros(M, N))

    def test_invalid_destinations_are_rejected(self):
        cases = {
            "out without out_dim": (
                dict(out_dim=None, init=torch.zeros(())),
                ValueError,
                "needs out_dim",
            ),
            "shorter than the tiles": (
                dict(out_dim=0, out=torch.zeros(M - 2, N)),
                IndexError,
                "out of bounds",
            ),
            "Gather without out": (
                dict(out_dim=Gather(0, torch.arange(M // 2)), out=None),
                ValueError,
                "pass that destination as out=",
            ),
            "Gather index with the wrong row count": (
                dict(out_dim=Gather(0, torch.arange(3)), out=torch.zeros(M, N)),
                ValueError,
                "rows for 4 tiles",
            ),
            "non-tensor out leaf": (
                dict(out=(torch.zeros(M, N), 1)),
                ValueError,
                "pytree of tensors",
            ),
        }
        with torch.no_grad():
            for name, (kwargs, exc, msg) in cases.items():
                with self.subTest(name), self.assertRaisesRegex(exc, msg):
                    self._split_m(**{"out": torch.zeros(M, N), **kwargs})

    def test_rejected_in_a_decomposition(self):
        """Under make_fx the scan bypasses functionalization; the write would be lost."""
        from torch.fx.experimental.proxy_tensor import make_fx

        from torch_spyre._inductor.errors import Unsupported

        def fn(dest):
            return self._split_m(out=dest)[1]

        with torch.no_grad(), self.assertRaisesRegex(Unsupported, "decomposition"):
            make_fx(fn, tracing_mode="fake")(torch.zeros(M, N))


if __name__ == "__main__":
    unittest.main()
