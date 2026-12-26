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

"""Spyre-specific decompositions and PrivateUse1 dispatch-key kernels.

There is exactly one public entry point: ``register_spyre_decompositions``.
It records a decomposition for ``torch.compile`` (consumed via Inductor's
``get_decomp_fn``); for aten ops, a PrivateUse1 kernel reaching the same
implementation is auto-installed at runtime init so eager-mode dispatch
reaches it too. Eager-only registration is intentionally not exposed.

The Spyre decomposition table built by ``get_spyre_decomp_table`` is
independent from PyTorch's global ``torch._inductor.decomposition.decompositions``
registry; Spyre never mutates the global table.
"""

import dataclasses
import math
import operator
import threading
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import torch
import torch._decomp as decomp
from torch._prims_common import (
    ELEMENTWISE_TYPE_PROMOTION_KIND,
    canonicalize_dim,
    elementwise_dtypes,
    NumberType,
    TensorLikeType,
)

from .constants import (
    DEVICE_NAME,
    FLOAT32_EXACT_LIMIT as _FLOAT32_EXACT_LIMIT,
    FP16_TOPK_MAX_DIM,
    BF16_TOPK_MAX_DIM,
    FP8_E4M3FN_MAX,
    FP8_E4M3FN_MIN,
    TOPK_MAX_K,
)
from .dtype_ops import DtypeOpTable
from .errors import Unsupported
from .linear_attention import (
    DEFAULT_CHUNK_SIZE,
    check_linear_attention,
    chunkwise_linear_attention,
    default_scale,
    pad_sequence_end,
    padded_sequence_length,
    single_token_linear_attention,
)
from .op_spec import _ARANGE_MAX_LEN
from .sliding_window_plan import (
    MAX_QUERY_BLOCK,
    STICK,
    SlidingWindowPlan,
    check_window_read,
    plan_sliding_window,
    query_blocking,
    rejection_reason,
)
from .work_division_constraints import legal_topk_k_splits
from . import config
from .logging_utils import get_inductor_logger
from .propagate_hints import spyre_hint

from . import customops  # noqa: F401
from .wsr import for_each_tile
from torch_spyre._C import DataFormats, get_device_dtype, get_elem_in_stick
import torch_spyre._inductor.customops  # noqa: F401

logger = get_inductor_logger("decompositions")


_SDPA_MAX_SEQUENCE_TILE_SIZE = 512
# for_each_tile feeds V directly to the second matmul. A partial-width V tile
# retains its transposed producer layout when padded to a full fp16/bf16 stick;
# the resulting stride amplification can exceed the 256 MiB per-core span.
_SDPA_SEQUENCE_TILE_ALIGNMENT = 64
_SDPA_MAX_TILE_PAIRS_PER_LOOP_GROUP = 16
_SDPA_PREFERRED_HEADS_PER_TILE = (4, 2, 1)
_SDPA_MHA_MAX_HEAD_WORK_DIVISION = 4
_SDPA_MHA_QUERY_ONLY_MAX_HEADS = 8
_SDPA_MHA_QUERY_ONLY_MIN_KV_BLOCKS = 8
# Decode and SWA use this narrower, separately calibrated live-set estimate.
# These constants do not represent a legacy non-HOP SDPA implementation.
_SDPA_NARROW_LIVE_SCORE_BUFFER_ALLOWANCE = 2
_SDPA_NARROW_LIVE_QUERY_BUFFER_ALLOWANCE = 2
# A single K/V block uses stable softmax even inside outer B/H/G/Lq maps.
# Decode and SWA keep their calibrated one-score estimate for that body, with
# the scaled query, weighted result, and normalized output at peak. Single-
# query score tiles are small, and the single-block batched-decode plans this
# admits measured fastest (B16/H32/Hkv8/S8192: K1x8192 17 ms vs 113 ms for
# K2x4096). Full prefill counts two co-live scores
# (_SDPA_PREFILL_RESIDENT_SCORE_BUFFERS).
_SDPA_DIRECT_LIVE_SCORE_BUFFER_ALLOWANCE = 1
_SDPA_DIRECT_LIVE_QUERY_BUFFER_ALLOWANCE = 3
# In full prefill two score-sized tiles are co-live. ``exp(scores - max)`` may
# take over the QK^T output's slot, but the P@V matmul reads it in another
# stick layout, and that relayout keeps both copies live: at B4/H12/S512/D64
# the softmax output is [12, 512, 8, 4, 64] and the P@V operand is
# [12, 4, 8, 512, 64], so they cannot alias. Producing the exponentials in the
# P@V layout would reduce this to one score. Both fit at H12 (2 x 786K), but at
# H14 (2 x 917K) the second one spills. The floor keeps
# only the two scores resident; at H12 the remaining ~50 KiB is less than one
# query tile, so Q, the restickified K and the output are evicted first.
_SDPA_PREFILL_RESIDENT_SCORE_BUFFERS = 2
# An online-softmax block also keeps three query-shaped values resident: the
# scaled query and the output carry, which live across K/V blocks, and the
# block's weighted P@V. Over the measured scan plans this floor rejects only
# plans at least 1.46x slower than the best one, including Lq1024 K256 chunks
# (2 x 512K scores + 3 x 256K) that ran up to 2x slower than K128.
_SDPA_SCAN_RESIDENT_QUERY_BUFFERS = 3
# Prefill plans are ranked by predicted device time in nanoseconds. The
# coefficients come from a non-negative least-squares fit over 488 forced plans
# across 68 prefill cases, with a per-case intercept for plan-invariant compute:
# full and chunked prefill (Lq 2-8192, contexts to 32K), B 1-8, MHA and GQA
# (groups 1-16), D 64-512, both contiguous unmasked inputs and the adapter's
# interleaved B/S/H/D inputs with a causal mask and SPYRE_LX_PLANNER_RELAYOUT=1.
# The query-split and replay weights were then refit with Gemma 4 global and
# sliding layers added. Against the previous planner, adapter-layout chunks run
# 26.7% faster with no case slower; four contiguous D64/GQA shapes remain
# slower (#5087), where the scratchpad co-optimizer spills the query and output
# tiles of a head-tiled plan. DSC counts, load bursts and transfer waves fit to
# zero, so they no longer enter the prefill cost; they remain prefill
# tie-breaks and still drive decode selection.
#
# Fixed cost of each outer map tile (B, H, G or Lq), including the inner
# iterations of nested maps. This weight was swept rather than fitted: 0.15 ms
# leaves no case slower than before, while 0.10 and 0.20 ms each leave one.
# Separately, adding outer tiles to otherwise identical plans measured
# 0.15-0.18 ms each.
_SDPA_MAP_TILE_NS = 150_000
# Each MiB of query-shaped carry an online-softmax scan reads and writes: every
# K/V block rescales the output carry and reads the scaled query and running
# statistics, so the cost scales with the per-core query tile, not with the
# block count alone. A group or head split halves it; at head_dim 512 (Gemma 4
# global layers) G2/G4 plans measured 1.3-1.9x faster than an unsplit group.
_SDPA_SCAN_CARRY_NS_PER_MIB = 5_200
# Extra cost of each outer tile when the plan splits query rows. With equal
# per-core scores and queries, a GQA group split beats a query split: Gemma 4
# 12B global layers (Hkv1, D512) at Lq=S=2048 measured 10.0 ms with G4 vs
# 13.4 ms with Q4. A query split shortens each head's matmul M extent and
# replays the restickified K once per query tile.
_SDPA_QUERY_SPLIT_TILE_NS = 50_000
# Each MiB of plan-dependent HBM traffic: K/V streams (query and group tiles
# replay the whole K/V extent and its restickify once per tile) and
# interleaved-layout head-tile staging. Broadcast-mask replay is excluded: it
# streams beside the scores, and with it removed (and the query-split charge
# added) the Gemma 4 global-layer picks measured 28-41% faster than before.
_SDPA_REPLAYED_HBM_NS_PER_MIB = 8_900
# Compile-feasibility bounds for prefill plans (see _sdpa_plan_fits_compiler).
# No measured-fastest plan across the sweeps used more than two nested maps or
# 256 tile iterations.
_SDPA_MAX_NESTED_MAP_LEVELS = 2
_SDPA_MAX_UNROLLED_TILE_ITERATIONS = 1024
_SDPA_TARGET_KV_BYTES_PER_CORE = 1024 * 1024
# Nested HOP prefill keeps the scaled query and online-softmax carries live
# across the K loop. At the widest point, the dataflow contains four
# score-shaped values and seven query/output-shaped values once the enclosing
# map's tile staging and carry handoff are included. These are graph-derived
# buffer counts, rather than shape or model limits.
_SDPA_PREFILL_LIVE_SCORE_BUFFER_ALLOWANCE = 4
_SDPA_PREFILL_LIVE_QUERY_BUFFER_ALLOWANCE = 7

# A counted SWA K/V loop pays its carry handoff and loop-control costs for each
# query work partition.  Prefill sweeps show that retaining at least four query
# rows per core amortizes those costs while still exposing enough parallelism.
# This caps only GQA's query-only work division; MHA retains SDPA's joint
# head/query search.
_SWA_MIN_QUERY_ROWS_PER_CORE = 4

# DPO emits about seventeen additional sdsc_execute operations for every
# unrolled online-softmax block. Four K256 blocks can still win by retaining
# restickified K in LX, while four K1024 blocks lose badly to one long block.
# Permit two resident blocks at any measured size, and more only while their
# combined extent stays within the measured 1024-token efficient window.
_SDPA_DECODE_MIN_LX_RESIDENT_BLOCKS = 2
_SDPA_DECODE_MAX_MULTI_BLOCK_EXTENT = 1024

# Scratchpad allocation sweeps show that the restickified K is retained in LX
# while its per-core footprint is below roughly 2 KiB per reusing query head.
# This is deliberately a performance hint rather than an allocation guarantee;
# the allocator remains the authority on whether the value is actually kept.
_SDPA_RESTICK_LX_BYTES_PER_REUSING_HEAD = 2 * 1024


@dataclasses.dataclass(frozen=True)
class _SDPATilingConfig:
    """Static SDPA decomposition choices produced by the cost model."""

    strategy: str
    reason: str
    kv_block_size: int
    num_kv_blocks: int
    num_q_tiles: int
    q_tile_size: int
    num_batch_tiles: int
    num_head_tiles: int
    num_group_tiles: int
    kv_blocks_per_loop_group: int
    estimated_active_cores: int | None
    estimated_load_bursts: int
    estimated_hbm_bytes: int
    estimated_spill_buffers: int | None
    estimated_spill_bytes: int | None
    score_bytes_per_core: int | None
    estimated_live_bytes_per_core: int | None
    lx_budget_bytes: int


@dataclasses.dataclass(frozen=True)
class _SDPAPrefillPlan:
    """One exact nested-HOP tiling and its compiler-visible costs."""

    num_batch_tiles: int
    num_head_tiles: int
    num_group_tiles: int
    num_q_tiles: int
    q_tile_size: int
    kv: "_SDPAKVBlockCandidate"
    estimated_active_cores: int
    estimated_restick_active_cores: int
    estimated_restick_work_bytes: int
    estimated_load_bursts: int
    estimated_hbm_bytes: int
    estimated_hbm_transfer_waves: int
    estimated_spill_buffers: int
    estimated_spill_bytes: int
    estimated_work: int


@dataclasses.dataclass(frozen=True)
class _SWATilingConfig:
    """Static SWA decomposition choices produced by the cost model."""

    strategy: str
    reason: str
    kv_block_size: int
    num_kv_blocks: int
    num_head_tiles: int
    work_div: dict[str, int] | None
    score_bytes_per_core: int | None
    estimated_live_bytes_per_core: int | None
    kv_bytes_per_core: int | None
    restick_bytes_per_core: int | None
    restick_lx_eligible: bool | None
    estimated_dsc_executions: int | None
    lx_budget_bytes: int


def _sdpa_num_head_tiles(num_heads: int) -> int:
    """Use at most four heads per tile and return the required tile count."""
    for heads_per_tile in _SDPA_PREFERRED_HEADS_PER_TILE:
        if num_heads % heads_per_tile == 0:
            return num_heads // heads_per_tile
    return 1


def _sdpa_num_batch_tiles(batch_size: int) -> int:
    """Use two rows per exact tile, or one row when the batch size is odd."""
    return batch_size // 2 if batch_size % 2 == 0 else batch_size


def _sdpa_head_group_tiles(num_heads: int, num_kvheads: int) -> tuple[int, int]:
    """Keep at most four query heads in each fallback H/G tile."""
    if num_heads == num_kvheads:
        return _sdpa_num_head_tiles(num_heads), 1

    group_size = num_heads // num_kvheads
    return _sdpa_num_head_tiles(num_kvheads), group_size


def _sdpa_effective_group_tiles(
    num_group_tiles: int, num_q_tiles: int, num_kv_blocks: int
) -> int:
    """Return the number of group tiles that become an executed map loop.

    A group-only split does not reduce the sequence working set, so the lowering
    deliberately leaves the full G axis visible to work division when both
    sequence axes fit in one tile. Keep cost accounting and graph selection tied
    to that same effective count.
    """
    return num_group_tiles if num_q_tiles > 1 or num_kv_blocks > 1 else 1


def _sdpa_plan_fits_compiler(
    *,
    num_batch_tiles: int,
    num_head_tiles: int,
    num_group_tiles: int,
    num_q_tiles: int,
    num_kv_blocks: int,
) -> bool:
    """Whether a prefill plan stays within tracing and backend compile limits.

    With backend loop unrolling enabled (the default), the unrolled tile count
    bounds a kernel's build: on B1/H16/S3520/D128, 1210 iterations built in 63 s,
    while 2420 and 3025 exceeded the 60 s per-kernel dbo-opt timeout. Each nested
    map adds about 65 Python frames of HOP tracing (issue #4885).
    These conservative plan limits also apply when backend unrolling is disabled.
    """
    effective_group_tiles = _sdpa_effective_group_tiles(
        num_group_tiles, num_q_tiles, num_kv_blocks
    )
    map_counts = (num_batch_tiles, num_head_tiles, effective_group_tiles, num_q_tiles)
    iterations = num_kv_blocks
    for count in map_counts:
        iterations *= count
    return (
        sum(count > 1 for count in map_counts) <= _SDPA_MAX_NESTED_MAP_LEVELS
        and iterations <= _SDPA_MAX_UNROLLED_TILE_ITERATIONS
    )


def _sdpa_has_loop_boundary(
    *,
    num_non_group_outer_tiles: int,
    num_group_tiles: int,
    num_q_tiles: int,
    num_kv_blocks: int,
) -> bool:
    """Whether the selected counts emit any map or carry loop."""
    return (
        num_non_group_outer_tiles > 1
        or _sdpa_effective_group_tiles(num_group_tiles, num_q_tiles, num_kv_blocks) > 1
        or num_kv_blocks > 1
    )


def _num_tiles_for_max_extent(
    sequence_length: int, max_extent: int, *, tile_alignment: int = 1
) -> int:
    """Return an exact split count whose tile extent is at most ``max_extent``.

    Coarse tiling currently requires equal-sized tiles, so a simple ceiling is
    insufficient when it does not divide ``sequence_length``. Start with the
    minimum count that satisfies the extent cap and advance to the next exact
    divisor whose tile extent has the requested alignment. If the full extent
    is not aligned, or the extent cap is smaller than the alignment, no exact
    aligned split exists and only divisibility is enforced. Sequence lengths
    used by the adapters are normally stick-padded, so this resolves after only
    a few candidates.
    """
    if sequence_length < 1 or max_extent < 1 or tile_alignment < 1:
        raise ValueError(
            "sequence length, maximum extent, and alignment must be positive"
        )

    alignment_is_possible = (
        sequence_length % tile_alignment == 0 and max_extent >= tile_alignment
    )
    effective_alignment = tile_alignment if alignment_is_possible else 1
    minimum_tiles = max(1, (sequence_length + max_extent - 1) // max_extent)
    for num_tiles in range(minimum_tiles, sequence_length + 1):
        if (
            sequence_length % num_tiles == 0
            and (sequence_length // num_tiles) % effective_alignment == 0
        ):
            return num_tiles

    raise AssertionError("validated tiling inputs must have an exact tile")


def _padded_tiling_for_max_extent(
    sequence_length: int, max_extent: int, *, tile_alignment: int
) -> tuple[int, int]:
    """Return equal aligned tiles covering a possibly padded sequence."""
    if sequence_length < 1 or max_extent < 1 or tile_alignment < 1:
        raise ValueError(
            "sequence length, maximum extent, and alignment must be positive"
        )
    if max_extent < tile_alignment or max_extent % tile_alignment:
        raise ValueError("maximum extent must be a multiple of tile alignment")

    num_tiles = max(1, (sequence_length + max_extent - 1) // max_extent)
    unaligned_tile_size = (sequence_length + num_tiles - 1) // num_tiles
    tile_size = (
        (unaligned_tile_size + tile_alignment - 1) // tile_alignment * tile_alignment
    )
    return num_tiles, tile_size


def _kv_blocks_per_loop_group(num_q_tiles: int, num_kv_blocks: int) -> int:
    """Keep each SDPA backend bundle near the proven 4-by-4 size.

    With default backend unrolling, a counted Lq loop is specialized across
    every unrolled Lk block.
    Bundle code size therefore scales with their product, not with the number of
    Lk blocks alone. Cap that product at sixteen when possible, while retaining at
    least one Lk block per group. Once Lq alone needs sixteen or more tiles,
    each explicit Lk block gets its own loop group.
    """
    return min(
        num_kv_blocks,
        max(1, _SDPA_MAX_TILE_PAIRS_PER_LOOP_GROUP // num_q_tiles),
    )


def _largest_exact_split(extent: int, limit: int) -> int:
    """Return the largest divisor of ``extent`` no larger than ``limit``."""
    for split in range(min(extent, limit), 0, -1):
        if extent % split == 0:
            return split
    return 1


def _sdpa_work_division(
    num_heads: int,
    num_kvheads: int,
    max_seqlen_q: int,
    max_seqlen_kv: int,
    num_cores: int,
) -> dict[str, int] | None:
    """Find the largest placeable head/query split for direct SDPA and SWA."""
    if num_cores < 1 or max_seqlen_q <= 1:
        return None

    if num_heads != num_kvheads:
        if num_heads % num_kvheads:
            return None
        query_split = _largest_exact_split(max_seqlen_q, num_cores)
        return {"max_seqlen_q": query_split} if query_split > 1 else None

    if (
        num_heads <= _SDPA_MHA_QUERY_ONLY_MAX_HEADS
        and max_seqlen_q % num_cores == 0
        and max_seqlen_kv
        >= _SDPA_MHA_QUERY_ONLY_MIN_KV_BLOCKS * _SDPA_MAX_SEQUENCE_TILE_SIZE
    ):
        return {"max_seqlen_q": num_cores}

    best: tuple[int, int] | None = None
    max_head_split = min(_SDPA_MHA_MAX_HEAD_WORK_DIVISION, num_heads, num_cores)
    for head_split in range(1, max_head_split + 1):
        if num_heads % head_split:
            continue
        query_split = _largest_exact_split(max_seqlen_q, num_cores // head_split)
        candidate = (head_split, query_split)
        if best is None or (math.prod(candidate), head_split) > (
            math.prod(best),
            best[0],
        ):
            best = candidate
    if best is None or math.prod(best) <= 1:
        return None
    return {"num_heads": best[0], "max_seqlen_q": best[1]}


def _sdpa_estimated_active_cores(tile_extents: tuple[int, ...], num_cores: int) -> int:
    """Estimate CP-SAT's largest exact split over visible inner axes."""
    products = {1}
    for extent in tile_extents:
        divisors = [
            split
            for split in range(1, min(extent, num_cores) + 1)
            if extent % split == 0
        ]
        products = {
            product * divisor
            for product in products
            for divisor in divisors
            if product * divisor <= num_cores
        }
    return max(products)


def _exact_tile_counts(extent: int) -> list[int]:
    """Return every exact map-loop trip count for a static axis."""
    return [count for count in range(1, extent + 1) if extent % count == 0]


def _axis_slice_is_dense(
    shape: tuple[int, ...], strides: tuple[int, ...], axis: int
) -> bool:
    """Whether one tile of ``axis`` is a contiguous region of the tensor."""
    expected_stride = 1
    for dim in range(len(shape) - 1, axis, -1):
        if shape[dim] > 1:
            if strides[dim] != expected_stride:
                return False
            expected_stride *= shape[dim]
    return strides[axis] == expected_stride


def _sdpa_mask_hbm_bytes(
    *,
    mask_shapes: tuple[tuple[int, ...], ...],
    axis_extents: tuple[int, ...],
    axis_tile_counts: tuple[int, ...],
    element_size: int,
) -> int:
    """Estimate mask loads, including replay along broadcast loop axes."""
    total = 0
    for shape in mask_shapes:
        if len(shape) != len(axis_extents):
            raise ValueError(
                f"SDPA mask rank {len(shape)} does not match rank {len(axis_extents)}"
            )
        replay = 1
        for size, extent, tile_count in zip(
            shape, axis_extents, axis_tile_counts, strict=True
        ):
            if size == 1 and extent != 1:
                replay *= tile_count
            elif size != extent:
                raise ValueError(
                    f"SDPA mask extent {size} is neither broadcast nor {extent}"
                )
        total += math.prod(shape) * element_size * replay
    return total


def _sdpa_hbm_transfer_waves(num_bytes: int, num_cores: int) -> int:
    """Convert aggregate traffic into calibrated full-card HBM load waves."""
    bytes_per_wave = num_cores * _SDPA_TARGET_KV_BYTES_PER_CORE
    return (num_bytes + bytes_per_wave - 1) // bytes_per_wave


def _sdpa_lx_budget_bytes() -> int:
    """Return the frontend-managed portion of each core's LX."""
    # Import lazily to avoid pulling the scratchpad planner into eager startup.
    from .scratchpad.allocator import _lx_planning_size

    return _lx_planning_size()


def _sdpa_estimated_live_bytes_per_core(
    *,
    batch_size: int,
    heads_per_core: int,
    query_rows_per_core: int,
    kv_block_size: int,
    head_dim: int,
    element_size: int,
    restick_bytes_per_core: int = 0,
    full_sdpa_prefill: bool = False,
    has_loop_boundary: bool = True,
) -> tuple[int, int]:
    """Estimate the co-live, non-streamed values for one SDPA iteration.

    V is streamed by the second matmul. K is restickified before the first
    matmul and participates in full-SDPA prefill residency. One K/V block
    uses stable softmax even inside outer maps; multi-block scans retain
    online-softmax carry buffers. Looped decode and SWA retain their
    separately calibrated two-score/two-query estimate.
    """
    score_bytes = (
        batch_size * heads_per_core * query_rows_per_core * kv_block_size * element_size
    )
    query_bytes = (
        batch_size * heads_per_core * query_rows_per_core * head_dim * element_size
    )
    accumulator_bytes = batch_size * heads_per_core * query_rows_per_core * element_size
    if not has_loop_boundary:
        score_allowance = (
            _SDPA_PREFILL_RESIDENT_SCORE_BUFFERS
            if full_sdpa_prefill
            else _SDPA_DIRECT_LIVE_SCORE_BUFFER_ALLOWANCE
        )
        query_allowance = _SDPA_DIRECT_LIVE_QUERY_BUFFER_ALLOWANCE
    elif full_sdpa_prefill:
        score_allowance = _SDPA_PREFILL_LIVE_SCORE_BUFFER_ALLOWANCE
        query_allowance = _SDPA_PREFILL_LIVE_QUERY_BUFFER_ALLOWANCE
    else:
        score_allowance = _SDPA_NARROW_LIVE_SCORE_BUFFER_ALLOWANCE
        query_allowance = _SDPA_NARROW_LIVE_QUERY_BUFFER_ALLOWANCE
    estimated_live_bytes = (
        score_allowance * score_bytes
        + query_allowance * query_bytes
        + 2 * accumulator_bytes
        + restick_bytes_per_core
    )
    return score_bytes, estimated_live_bytes


@dataclasses.dataclass(frozen=True)
class _SDPAKVBlockCandidate:
    """Compiler-derived costs for one aligned K/V block size."""

    block_size: int
    num_blocks: int
    score_bytes_per_core: int
    query_bytes_per_core: int
    estimated_live_bytes_per_core: int
    kv_bytes_per_core: int
    estimated_restick_active_cores: int
    restick_bytes_per_core: int
    restick_lx_eligible: bool
    estimated_dsc_executions: int
    estimated_load_bursts: int


def _sdpa_kv_block_sizes(max_seqlen_kv: int) -> list[int]:
    """Enumerate power-of-two burst sizes plus the aligned full extent."""
    aligned_extent = max(64, ((max_seqlen_kv + 63) // 64) * 64)
    candidates = []
    block_size = 64
    while block_size < aligned_extent:
        candidates.append(block_size)
        block_size *= 2
    candidates.append(aligned_extent)
    return candidates


def _sdpa_query_tile_sizes(max_seqlen_q: int) -> list[int]:
    """Enumerate exact query tiles from the full chunk down to one row."""
    candidates = [max_seqlen_q]
    target = 1 << (max_seqlen_q.bit_length() - 1)
    while target >= 1:
        num_tiles = _num_tiles_for_max_extent(max_seqlen_q, target)
        tile_size = max_seqlen_q // num_tiles
        if tile_size not in candidates:
            candidates.append(tile_size)
        target //= 2
    return candidates


def _sdpa_restick_active_cores(
    *, num_heads: int, num_cores: int, core_split: dict[str, int] | None
) -> int:
    """Estimate the cores sharing a restickified K block.

    Explicit query work division determines this directly. Without one, the
    DPO schedules observed for decode use at most two lanes per query head.
    """
    if core_split is not None:
        return min(num_cores, math.prod(core_split.values()))
    return min(num_cores, max(1, 2 * num_heads))


def _sdpa_kv_candidates(
    *,
    batch_size: int,
    num_heads: int,
    num_kvheads: int,
    max_seqlen_q: int,
    max_seqlen_kv: int,
    head_dim: int,
    element_size: int,
    num_cores: int,
    query_tile_size: int | None = None,
    group_tile_size: int = 1,
    num_non_group_outer_tiles: int = 1,
    num_group_tiles: int = 1,
    num_q_tiles: int = 1,
    full_sdpa_prefill: bool = False,
    work_div: dict[str, int] | None = None,
    pad_extent: bool = False,
) -> list[_SDPAKVBlockCandidate]:
    """Estimate LX pressure, restick traffic, and DPO execution count.

    ``pad_extent`` lets SWA cost the aligned physical blocks it will materialize
    instead of requiring every candidate block to divide the logical extent.
    """
    if full_sdpa_prefill:
        assert query_tile_size is not None
        kv_heads_per_core = num_kvheads
        # K has no G or Q axis.  Be deliberately conservative here: generated
        # plans can use more lanes when a downstream Q split is compatible,
        # but the only parallel axes guaranteed before layout planning are B
        # and Hkv.  Overestimating this split makes a near-capacity plan look
        # resident and is much costlier than rejecting one marginal K tile.
        restick_active_cores = min(num_cores, batch_size * num_kvheads)
    else:
        # Preserve the calibrated decode model. Its operations are too narrow
        # for the head/query partition used by chunked prefill.
        head_split = work_div.get("num_heads", 1) if work_div is not None else 1
        query_split = work_div.get("max_seqlen_q", 1) if work_div is not None else 1
        heads_per_core = num_heads // head_split
        kv_heads_per_core = num_kvheads // head_split
        query_rows_per_core = max_seqlen_q // query_split
        restick_active_cores = _sdpa_restick_active_cores(
            num_heads=num_heads, num_cores=num_cores, core_split=work_div
        )
    gqa_reuse = num_heads // num_kvheads if num_heads % num_kvheads == 0 else 1
    restick_lx_limit = _SDPA_RESTICK_LX_BYTES_PER_REUSING_HEAD * gqa_reuse
    result = []
    seen_block_sizes = set()
    for max_block_size in _sdpa_kv_block_sizes(max_seqlen_kv):
        if pad_extent:
            num_blocks, effective_block_size = _padded_tiling_for_max_extent(
                max_seqlen_kv,
                max_block_size,
                tile_alignment=_SDPA_SEQUENCE_TILE_ALIGNMENT,
            )
        else:
            num_blocks = _num_tiles_for_max_extent(
                max_seqlen_kv,
                max_block_size,
                tile_alignment=_SDPA_SEQUENCE_TILE_ALIGNMENT,
            )
            effective_block_size = max_seqlen_kv // num_blocks
        if effective_block_size in seen_block_sizes:
            continue
        seen_block_sizes.add(effective_block_size)
        effective_group_tiles = _sdpa_effective_group_tiles(
            num_group_tiles, num_q_tiles, num_blocks
        )
        num_outer_tiles = num_non_group_outer_tiles * effective_group_tiles
        if full_sdpa_prefill:
            assert query_tile_size is not None
            # Model every axis visible in the innermost HOP body. When a G-only
            # map is elided, the complete G extent remains visible to CP-SAT.
            effective_group_tile_size = (
                group_tile_size * num_group_tiles // effective_group_tiles
            )
            active_cores = _sdpa_estimated_active_cores(
                (
                    batch_size,
                    num_kvheads,
                    effective_group_tile_size,
                    query_tile_size,
                ),
                num_cores,
            )
            head_rows_per_core = (
                batch_size
                * num_kvheads
                * effective_group_tile_size
                * query_tile_size
                // active_cores
            )
            heads_per_core = head_rows_per_core
            query_rows_per_core = 1
        restick_bytes_per_core = (
            batch_size * num_kvheads * effective_block_size * head_dim * element_size
            + restick_active_cores
            - 1
        ) // restick_active_cores
        kv_bytes_per_core = (
            batch_size
            * kv_heads_per_core
            * effective_block_size
            * head_dim
            * element_size
        )
        score_bytes, live_bytes = _sdpa_estimated_live_bytes_per_core(
            batch_size=1 if full_sdpa_prefill else batch_size,
            heads_per_core=heads_per_core,
            query_rows_per_core=query_rows_per_core,
            kv_block_size=effective_block_size,
            head_dim=head_dim,
            element_size=element_size,
            restick_bytes_per_core=(restick_bytes_per_core if full_sdpa_prefill else 0),
            full_sdpa_prefill=full_sdpa_prefill,
            has_loop_boundary=num_blocks > 1,
        )
        # A mapped direct body also keeps the map's input Q tile and output
        # tile at its boundary. Neither is an online-softmax carry.
        query_bytes = score_bytes * head_dim // effective_block_size
        if full_sdpa_prefill and num_blocks == 1 and num_outer_tiles > 1:
            live_bytes += 2 * query_bytes
        blocks_per_group = _kv_blocks_per_loop_group(1, num_blocks)
        num_loop_groups = (num_blocks + blocks_per_group - 1) // blocks_per_group
        result.append(
            _SDPAKVBlockCandidate(
                block_size=effective_block_size,
                num_blocks=num_blocks,
                score_bytes_per_core=score_bytes,
                query_bytes_per_core=query_bytes,
                estimated_live_bytes_per_core=live_bytes,
                kv_bytes_per_core=kv_bytes_per_core,
                estimated_restick_active_cores=restick_active_cores,
                restick_bytes_per_core=restick_bytes_per_core,
                restick_lx_eligible=restick_bytes_per_core <= restick_lx_limit,
                # A single block emits the ten operations of stable softmax;
                # multi-block scans retain their online carry operations.
                estimated_dsc_executions=num_outer_tiles
                * (10 if num_blocks == 1 else 8 + 17 * num_blocks + num_loop_groups),
                # One K and one V stream per online-softmax trip. Outer HOP
                # tiles replay both streams; wider resident blocks reduce the
                # number of independent load bursts without a token cutoff.
                estimated_load_bursts=2 * num_outer_tiles * num_blocks,
            )
        )
    return result


def _select_sdpa_tiling(
    *,
    batch_size: int,
    num_heads: int,
    num_kvheads: int,
    max_seqlen_q: int,
    max_seqlen_kv: int,
    head_dim: int,
    element_size: int,
    num_cores: int,
    lx_budget_bytes: int,
    mask_shapes: tuple[tuple[int, ...], ...] = (),
    head_tile_staging_bytes: int = 0,
) -> _SDPATilingConfig:
    """Choose SDPA tiling from compiler-visible costs.

    Prefill enumerates exact B/Hkv/G/Lq/Lk plans. It distinguishes the direct
    body from nested-HOP staging in its live-set estimate, admits only plans
    whose co-live scores (plus a scan's query and output carry) fit LX, and
    ranks those by predicted device time from map tiles, scan blocks, and HBM
    traffic. Decode keeps its separately calibrated selection; a single-block
    decode plan, batch-mapped or not, is costed as the direct stable body. No
    model identity or sequence-length cutoff participates in the decision.
    """
    quarter_kv_stick_aligned = max(64, ((max_seqlen_kv + 3) // 4 + 63) // 64 * 64)
    fallback_kv_block_limit = min(
        _SDPA_MAX_SEQUENCE_TILE_SIZE, quarter_kv_stick_aligned
    )
    fallback_num_kv_blocks = _num_tiles_for_max_extent(
        max_seqlen_kv,
        fallback_kv_block_limit,
        tile_alignment=_SDPA_SEQUENCE_TILE_ALIGNMENT,
    )
    fallback_kv_block_size = max_seqlen_kv // fallback_num_kv_blocks
    fallback_num_q_tiles = _num_tiles_for_max_extent(
        max_seqlen_q, _SDPA_MAX_SEQUENCE_TILE_SIZE
    )
    fallback_q_tile_size = max_seqlen_q // fallback_num_q_tiles
    fallback_num_head_tiles, fallback_num_group_tiles = _sdpa_head_group_tiles(
        num_heads, num_kvheads
    )
    fallback_num_batch_tiles = _sdpa_num_batch_tiles(batch_size)
    fallback_kv_blocks_per_loop_group = _kv_blocks_per_loop_group(
        fallback_num_q_tiles, fallback_num_kv_blocks
    )
    score_bytes_per_core: int | None = None
    estimated_live_bytes_per_core: int | None = None
    is_decode = max_seqlen_q == 1
    group_extent = num_heads // num_kvheads if num_heads != num_kvheads else 1
    head_extent = num_kvheads if group_extent > 1 else num_heads
    query_output_bytes = (
        2 * batch_size * num_heads * max_seqlen_q * head_dim * element_size
    )
    kv_bytes = 2 * batch_size * num_kvheads * max_seqlen_kv * head_dim * element_size
    mask_axis_extents = (
        (batch_size, head_extent, group_extent, max_seqlen_q, max_seqlen_kv)
        if group_extent > 1
        else (batch_size, head_extent, max_seqlen_q, max_seqlen_kv)
    )

    def estimated_hbm_bytes(
        *,
        num_batch_tiles: int,
        num_head_tiles: int,
        num_group_tiles: int,
        num_q_tiles: int,
        num_kv_blocks: int,
        include_mask: bool = True,
    ) -> int:
        effective_group_tiles = _sdpa_effective_group_tiles(
            num_group_tiles, num_q_tiles, num_kv_blocks
        )
        axis_tile_counts = (
            (
                num_batch_tiles,
                num_head_tiles,
                effective_group_tiles,
                num_q_tiles,
                num_kv_blocks,
            )
            if group_extent > 1
            else (
                num_batch_tiles,
                num_head_tiles,
                num_q_tiles,
                num_kv_blocks,
            )
        )
        return (
            query_output_bytes
            + kv_bytes * effective_group_tiles * num_q_tiles
            + (
                _sdpa_mask_hbm_bytes(
                    mask_shapes=mask_shapes,
                    axis_extents=mask_axis_extents,
                    axis_tile_counts=axis_tile_counts,
                    element_size=element_size,
                )
                if include_mask
                else 0
            )
            + (head_tile_staging_bytes if num_head_tiles > 1 else 0)
        )

    fallback_reason = "estimated per-core live footprint exceeds the LX budget"
    if is_decode:
        num_batch_tiles = _sdpa_num_batch_tiles(batch_size)
        batch_tile_size = batch_size // num_batch_tiles
        num_head_tiles = 1
        num_group_tiles = group_extent
        candidates = _sdpa_kv_candidates(
            batch_size=batch_tile_size,
            num_heads=num_heads,
            num_kvheads=num_kvheads,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=max_seqlen_kv,
            head_dim=head_dim,
            element_size=element_size,
            num_cores=num_cores,
            query_tile_size=1,
            group_tile_size=1,
            num_non_group_outer_tiles=num_batch_tiles,
            num_group_tiles=num_group_tiles,
            num_q_tiles=1,
            full_sdpa_prefill=False,
        )
        feasible_decode = [
            candidate
            for candidate in candidates
            if candidate.estimated_live_bytes_per_core <= lx_budget_bytes
            or (
                candidate.num_blocks == 1
                and candidate.estimated_live_bytes_per_core
                // candidate.estimated_restick_active_cores
                <= lx_budget_bytes
            )
        ]
        if feasible_decode:
            fewest_executions = min(
                feasible_decode,
                key=lambda candidate: (
                    candidate.estimated_dsc_executions,
                    -candidate.block_size,
                ),
            )
            lx_resident = [
                candidate
                for candidate in feasible_decode
                if candidate.restick_lx_eligible
                and candidate.block_size >= 256
                and candidate.num_blocks
                <= max(
                    _SDPA_DECODE_MIN_LX_RESIDENT_BLOCKS,
                    _SDPA_DECODE_MAX_MULTI_BLOCK_EXTENT // candidate.block_size,
                )
            ]
            selected = (
                min(
                    lx_resident,
                    key=lambda candidate: (
                        candidate.estimated_dsc_executions,
                        -candidate.block_size,
                    ),
                )
                if lx_resident
                else fewest_executions
            )
            reason = (
                "single-query decode; LX-resident restickified K"
                if selected.restick_lx_eligible
                else "single-query decode; longest bursts and fewest DSC executes"
            )
            return _SDPATilingConfig(
                strategy="decode" if selected.num_blocks == 1 else "decode_tiled",
                reason=reason,
                kv_block_size=selected.block_size,
                num_kv_blocks=selected.num_blocks,
                num_q_tiles=1,
                q_tile_size=1,
                num_batch_tiles=num_batch_tiles,
                num_head_tiles=num_head_tiles,
                num_group_tiles=num_group_tiles,
                kv_blocks_per_loop_group=_kv_blocks_per_loop_group(
                    1, selected.num_blocks
                ),
                estimated_active_cores=None,
                estimated_load_bursts=selected.estimated_load_bursts,
                estimated_hbm_bytes=estimated_hbm_bytes(
                    num_batch_tiles=num_batch_tiles,
                    num_head_tiles=num_head_tiles,
                    num_group_tiles=num_group_tiles,
                    num_q_tiles=1,
                    num_kv_blocks=selected.num_blocks,
                ),
                estimated_spill_buffers=0,
                estimated_spill_bytes=0,
                score_bytes_per_core=selected.score_bytes_per_core,
                estimated_live_bytes_per_core=selected.estimated_live_bytes_per_core,
                lx_budget_bytes=lx_budget_bytes,
            )
        smallest_candidate = min(
            candidates, key=lambda candidate: candidate.estimated_live_bytes_per_core
        )
    else:
        plans: list[_SDPAPrefillPlan] = []
        for num_batch_tiles in _exact_tile_counts(batch_size):
            batch_tile_size = batch_size // num_batch_tiles
            for num_head_tiles in _exact_tile_counts(head_extent):
                head_tile_size = head_extent // num_head_tiles
                for num_group_tiles in _exact_tile_counts(group_extent):
                    group_tile_size = group_extent // num_group_tiles
                    for query_tile_size in _sdpa_query_tile_sizes(max_seqlen_q):
                        num_q_tiles = max_seqlen_q // query_tile_size
                        num_non_group_outer_tiles = (
                            num_batch_tiles * num_head_tiles * num_q_tiles
                        )
                        candidates = _sdpa_kv_candidates(
                            batch_size=batch_tile_size,
                            num_heads=head_tile_size * group_tile_size,
                            num_kvheads=head_tile_size,
                            max_seqlen_q=query_tile_size,
                            max_seqlen_kv=max_seqlen_kv,
                            head_dim=head_dim,
                            element_size=element_size,
                            num_cores=num_cores,
                            query_tile_size=query_tile_size,
                            group_tile_size=group_tile_size,
                            num_non_group_outer_tiles=num_non_group_outer_tiles,
                            num_group_tiles=num_group_tiles,
                            num_q_tiles=num_q_tiles,
                            full_sdpa_prefill=True,
                        )
                        for candidate in candidates:
                            effective_group_tiles = _sdpa_effective_group_tiles(
                                num_group_tiles,
                                num_q_tiles,
                                candidate.num_blocks,
                            )
                            num_outer_tiles = (
                                num_non_group_outer_tiles * effective_group_tiles
                            )
                            effective_group_tile_size = (
                                group_tile_size
                                * num_group_tiles
                                // effective_group_tiles
                            )
                            # Both the stable body and an online-softmax
                            # block keep the QK^T scores and their
                            # exponentials co-live, and a K/V scan also holds
                            # the scaled query, the output carry, and each
                            # block's P@V. Only that floor is kept resident: a
                            # spilled score costs far more than its HBM bytes.
                            # The query, restickified K and output tiles may
                            # still be evicted; across the measured plans that
                            # overflow above the floor had no measurable cost,
                            # so the live estimate is not charged.
                            resident_floor = (
                                _SDPA_PREFILL_RESIDENT_SCORE_BUFFERS
                                * candidate.score_bytes_per_core
                            )
                            if candidate.num_blocks > 1:
                                resident_floor += (
                                    _SDPA_SCAN_RESIDENT_QUERY_BUFFERS
                                    * candidate.query_bytes_per_core
                                )
                            estimated_spill_buffers = (
                                max(0, resident_floor - lx_budget_bytes)
                                + candidate.score_bytes_per_core
                                - 1
                            ) // candidate.score_bytes_per_core
                            # A spilled score is written to HBM and read back on
                            # every innermost loop trip.
                            estimated_spill_bytes = (
                                2
                                * estimated_spill_buffers
                                * candidate.score_bytes_per_core
                                * num_cores
                                * num_outer_tiles
                                * candidate.num_blocks
                            )
                            plan_hbm_bytes = (
                                estimated_hbm_bytes(
                                    num_batch_tiles=num_batch_tiles,
                                    num_head_tiles=num_head_tiles,
                                    num_group_tiles=num_group_tiles,
                                    num_q_tiles=num_q_tiles,
                                    num_kv_blocks=candidate.num_blocks,
                                )
                                + estimated_spill_bytes
                            )
                            plan_load_bursts = candidate.estimated_load_bursts + (
                                _sdpa_hbm_transfer_waves(
                                    head_tile_staging_bytes, num_cores
                                )
                                if num_head_tiles > 1
                                else 0
                            )
                            plan_hbm_transfer_waves = _sdpa_hbm_transfer_waves(
                                plan_hbm_bytes, num_cores
                            )
                            plans.append(
                                _SDPAPrefillPlan(
                                    num_batch_tiles=num_batch_tiles,
                                    num_head_tiles=num_head_tiles,
                                    num_group_tiles=num_group_tiles,
                                    num_q_tiles=num_q_tiles,
                                    q_tile_size=query_tile_size,
                                    kv=candidate,
                                    estimated_active_cores=(
                                        _sdpa_estimated_active_cores(
                                            (
                                                batch_tile_size,
                                                head_tile_size,
                                                effective_group_tile_size,
                                                query_tile_size,
                                            ),
                                            num_cores,
                                        )
                                    ),
                                    estimated_restick_active_cores=(
                                        candidate.estimated_restick_active_cores
                                    ),
                                    estimated_restick_work_bytes=(
                                        candidate.restick_bytes_per_core
                                        * num_outer_tiles
                                        * candidate.num_blocks
                                    ),
                                    estimated_load_bursts=plan_load_bursts,
                                    estimated_hbm_bytes=plan_hbm_bytes,
                                    estimated_hbm_transfer_waves=(
                                        plan_hbm_transfer_waves
                                    ),
                                    estimated_spill_buffers=(estimated_spill_buffers),
                                    estimated_spill_bytes=estimated_spill_bytes,
                                    estimated_work=(
                                        _SDPA_MAP_TILE_NS * num_outer_tiles
                                        + _SDPA_QUERY_SPLIT_TILE_NS
                                        * (num_outer_tiles if num_q_tiles > 1 else 0)
                                        + _SDPA_SCAN_CARRY_NS_PER_MIB
                                        * (
                                            num_outer_tiles
                                            * candidate.num_blocks
                                            * candidate.query_bytes_per_core
                                            * num_cores
                                            if candidate.num_blocks > 1
                                            else 0
                                        )
                                        // (1024 * 1024)
                                        + _SDPA_REPLAYED_HBM_NS_PER_MIB
                                        * (
                                            estimated_hbm_bytes(
                                                num_batch_tiles=num_batch_tiles,
                                                num_head_tiles=num_head_tiles,
                                                num_group_tiles=num_group_tiles,
                                                num_q_tiles=num_q_tiles,
                                                num_kv_blocks=candidate.num_blocks,
                                                include_mask=False,
                                            )
                                            - query_output_bytes
                                        )
                                        // (1024 * 1024)
                                    ),
                                )
                            )

        buildable = [
            plan
            for plan in plans
            if _sdpa_plan_fits_compiler(
                num_batch_tiles=plan.num_batch_tiles,
                num_head_tiles=plan.num_head_tiles,
                num_group_tiles=plan.num_group_tiles,
                num_q_tiles=plan.num_q_tiles,
                num_kv_blocks=plan.kv.num_blocks,
            )
        ]
        # Prefer plans whose resident floor fits LX. When the compile caps
        # leave none, a buildable plan that spills scores is still better
        # than one the backend may fail to build, so take the fewest spills.
        bounded_prefill = [
            plan for plan in buildable if plan.estimated_spill_buffers == 0
        ]
        prefill_reason = "lowest predicted map-tile, K/V scan, and HBM traffic time"
        if not bounded_prefill and buildable:
            fewest_spills = min(plan.estimated_spill_buffers for plan in buildable)
            bounded_prefill = [
                plan
                for plan in buildable
                if plan.estimated_spill_buffers == fewest_spills
            ]
            prefill_reason = (
                "no buildable plan keeps both score tiles in LX; fewest "
                "spilled scores within the compile limits"
            )
        for plan in plans:
            logger.debug(
                "SDPA tile candidate: B=%s H=%s G=%s Lq=%s K=%s "
                "active_cores=%s restick_cores=%s load_bursts=%s "
                "hbm_bytes=%s hbm_waves=%s spill_buffers=%s spill_bytes=%s "
                "restick_work_bytes=%s dsc_executes=%s estimated_work=%s "
                "score_bytes_per_core=%s live_bytes_per_core=%s feasible=%s",
                plan.num_batch_tiles,
                plan.num_head_tiles,
                plan.num_group_tiles,
                plan.q_tile_size,
                plan.kv.block_size,
                plan.estimated_active_cores,
                plan.estimated_restick_active_cores,
                plan.estimated_load_bursts,
                plan.estimated_hbm_bytes,
                plan.estimated_hbm_transfer_waves,
                plan.estimated_spill_buffers,
                plan.estimated_spill_bytes,
                plan.estimated_restick_work_bytes,
                plan.kv.estimated_dsc_executions,
                plan.estimated_work,
                plan.kv.score_bytes_per_core,
                plan.kv.estimated_live_bytes_per_core,
                plan.estimated_spill_buffers == 0,
            )
        if bounded_prefill:
            selected_plan = min(
                bounded_prefill,
                key=lambda plan: (
                    plan.estimated_work,
                    plan.estimated_spill_buffers,
                    plan.estimated_load_bursts,
                    plan.estimated_hbm_bytes,
                    plan.kv.estimated_dsc_executions,
                    -plan.estimated_active_cores,
                    plan.estimated_restick_work_bytes,
                    plan.num_batch_tiles,
                    plan.num_head_tiles,
                    -plan.q_tile_size,
                    plan.num_group_tiles,
                    -plan.kv.block_size,
                ),
            )
            selected = selected_plan.kv
            return _SDPATilingConfig(
                strategy=(
                    "work_divided"
                    if not _sdpa_has_loop_boundary(
                        num_non_group_outer_tiles=(
                            selected_plan.num_batch_tiles
                            * selected_plan.num_head_tiles
                            * selected_plan.num_q_tiles
                        ),
                        num_group_tiles=selected_plan.num_group_tiles,
                        num_q_tiles=selected_plan.num_q_tiles,
                        num_kv_blocks=selected.num_blocks,
                    )
                    else "work_divided_tiled"
                ),
                reason=prefill_reason,
                kv_block_size=selected.block_size,
                num_kv_blocks=selected.num_blocks,
                num_q_tiles=selected_plan.num_q_tiles,
                q_tile_size=selected_plan.q_tile_size,
                num_batch_tiles=selected_plan.num_batch_tiles,
                num_head_tiles=selected_plan.num_head_tiles,
                num_group_tiles=selected_plan.num_group_tiles,
                kv_blocks_per_loop_group=_kv_blocks_per_loop_group(
                    selected_plan.num_q_tiles, selected.num_blocks
                ),
                estimated_active_cores=selected_plan.estimated_active_cores,
                estimated_load_bursts=selected_plan.estimated_load_bursts,
                estimated_hbm_bytes=selected_plan.estimated_hbm_bytes,
                estimated_spill_buffers=selected_plan.estimated_spill_buffers,
                estimated_spill_bytes=selected_plan.estimated_spill_bytes,
                score_bytes_per_core=selected.score_bytes_per_core,
                estimated_live_bytes_per_core=selected.estimated_live_bytes_per_core,
                lx_budget_bytes=lx_budget_bytes,
            )
        smallest_plan = min(
            plans, key=lambda plan: plan.kv.estimated_live_bytes_per_core
        )
        smallest_candidate = smallest_plan.kv
        # Prefill reaches the coarse fallback only when no plan is buildable.
        fallback_reason = "no enumerated plan fits the compile limits"

    score_bytes_per_core = smallest_candidate.score_bytes_per_core
    estimated_live_bytes_per_core = smallest_candidate.estimated_live_bytes_per_core
    reason = fallback_reason

    fallback_effective_group_tiles = _sdpa_effective_group_tiles(
        fallback_num_group_tiles,
        fallback_num_q_tiles,
        fallback_num_kv_blocks,
    )
    return _SDPATilingConfig(
        strategy="coarse_tiled",
        reason=reason,
        kv_block_size=fallback_kv_block_size,
        num_kv_blocks=fallback_num_kv_blocks,
        num_q_tiles=fallback_num_q_tiles,
        q_tile_size=fallback_q_tile_size,
        num_batch_tiles=fallback_num_batch_tiles,
        num_head_tiles=fallback_num_head_tiles,
        num_group_tiles=fallback_num_group_tiles,
        kv_blocks_per_loop_group=fallback_kv_blocks_per_loop_group,
        estimated_active_cores=None,
        estimated_load_bursts=(
            2
            * fallback_num_batch_tiles
            * fallback_num_head_tiles
            * fallback_effective_group_tiles
            * fallback_num_q_tiles
            * fallback_num_kv_blocks
            + (
                _sdpa_hbm_transfer_waves(head_tile_staging_bytes, num_cores)
                if fallback_num_head_tiles > 1
                else 0
            )
        ),
        estimated_hbm_bytes=estimated_hbm_bytes(
            num_batch_tiles=fallback_num_batch_tiles,
            num_head_tiles=fallback_num_head_tiles,
            num_group_tiles=fallback_num_group_tiles,
            num_q_tiles=fallback_num_q_tiles,
            num_kv_blocks=fallback_num_kv_blocks,
        ),
        estimated_spill_buffers=None,
        estimated_spill_bytes=None,
        score_bytes_per_core=score_bytes_per_core,
        estimated_live_bytes_per_core=estimated_live_bytes_per_core,
        lx_budget_bytes=lx_budget_bytes,
    )


def _select_swa_tiling(
    *,
    batch_size: int,
    num_heads: int,
    num_kvheads: int,
    q_block: int,
    buffer_width: int,
    head_dim: int,
    element_size: int,
    num_cores: int,
    lx_budget_bytes: int,
) -> _SWATilingConfig:
    """Choose SWA tiling from the same compiler-visible costs as full SDPA.

    SWA presents one static physical K/V window to each query block, so its
    block selection has the same score-buffer, streaming, restickification,
    and DPO execution tradeoffs as SDPA.  Only the dimension names differ:
    SDPA's ``max_seqlen_q`` and ``max_seqlen_kv`` become ``q_block`` and
    ``kv_block`` in the SWA decomposition.

    Unlike full SDPA, SWA pads its complete K/V scan so every repeated BMM tile
    has a 64-row physical extent. Candidate ceilings are therefore normalized
    to equal aligned tiles that cover the logical buffer before their physical
    costs are evaluated.
    """
    fallback_num_kv_blocks, fallback_kv_block_size = _padded_tiling_for_max_extent(
        buffer_width,
        _SDPA_MAX_SEQUENCE_TILE_SIZE,
        tile_alignment=_SDPA_SEQUENCE_TILE_ALIGNMENT,
    )
    fallback_num_head_tiles = (
        1 if num_heads != num_kvheads else _sdpa_num_head_tiles(num_heads)
    )
    score_bytes_per_core: int | None = None
    estimated_live_bytes_per_core: int | None = None
    kv_bytes_per_core: int | None = None
    restick_bytes_per_core: int | None = None
    restick_lx_eligible: bool | None = None
    estimated_dsc_executions: int | None = None
    is_decode = q_block == 1
    work_div_num_cores = num_cores
    if num_heads != num_kvheads:
        work_div_num_cores = min(
            num_cores, max(1, q_block // _SWA_MIN_QUERY_ROWS_PER_CORE)
        )
    sdpa_work_div = (
        None
        if is_decode
        else _sdpa_work_division(
            num_heads,
            num_kvheads,
            q_block,
            buffer_width,
            work_div_num_cores,
        )
    )

    reason = "compiler-cost candidate available"
    if q_block > _SDPA_MAX_SEQUENCE_TILE_SIZE:
        reason = "query block exceeds the calibrated work-divided limit"
    elif not is_decode and sdpa_work_div is None:
        reason = "no exact head/query-block work division"
    else:
        candidates = _sdpa_kv_candidates(
            batch_size=batch_size,
            num_heads=num_heads,
            num_kvheads=num_kvheads,
            max_seqlen_q=q_block,
            max_seqlen_kv=buffer_width,
            head_dim=head_dim,
            element_size=element_size,
            num_cores=num_cores,
            work_div=sdpa_work_div,
            pad_extent=True,
        )
        for candidate in candidates:
            logger.debug(
                "SWA KV candidate: K=%s blocks=%s estimated_dsc_executes=%s "
                "score_bytes_per_core=%s live_bytes_per_core=%s "
                "kv_bytes_per_core=%s restick_bytes_per_core=%s "
                "restick_lx_eligible=%s feasible=%s",
                candidate.block_size,
                candidate.num_blocks,
                candidate.estimated_dsc_executions,
                candidate.score_bytes_per_core,
                candidate.estimated_live_bytes_per_core,
                candidate.kv_bytes_per_core,
                candidate.restick_bytes_per_core,
                candidate.restick_lx_eligible,
                candidate.estimated_live_bytes_per_core <= lx_budget_bytes,
            )
        # A tiling that covers the buffer exactly is not padded, so the K/V
        # loop slices the cache view itself. Tile strides must then divide the
        # cache strides (powers of two), which an odd block count breaks: 17x64
        # of 1088 and 3x704 of 2112 fail to compile while padded 5x256 of 1088
        # and 5x448 of 2112 build.
        candidates = [
            candidate
            for candidate in candidates
            if candidate.num_blocks * candidate.block_size != buffer_width
            or candidate.num_blocks & (candidate.num_blocks - 1) == 0
        ] or candidates
        if is_decode:
            feasible = [
                candidate
                for candidate in candidates
                if candidate.estimated_live_bytes_per_core <= lx_budget_bytes
            ]
        else:
            # Prefill admits a K block when its resident floor fits LX, as full
            # SDPA prefill does: two co-live score tiles, plus the scaled
            # query, output carry and per-block P@V for a multi-block scan.
            feasible = [
                candidate
                for candidate in candidates
                if _SDPA_PREFILL_RESIDENT_SCORE_BUFFERS * candidate.score_bytes_per_core
                + (
                    _SDPA_SCAN_RESIDENT_QUERY_BUFFERS * candidate.query_bytes_per_core
                    if candidate.num_blocks > 1
                    else 0
                )
                <= lx_budget_bytes
            ]
        if not feasible:
            smallest = candidates[0]
            score_bytes_per_core = smallest.score_bytes_per_core
            estimated_live_bytes_per_core = smallest.estimated_live_bytes_per_core
            kv_bytes_per_core = smallest.kv_bytes_per_core
            restick_bytes_per_core = smallest.restick_bytes_per_core
            restick_lx_eligible = smallest.restick_lx_eligible
            estimated_dsc_executions = smallest.estimated_dsc_executions
            reason = "estimated per-core live footprint exceeds the LX budget"
        else:
            fewest_executions = min(
                feasible,
                key=lambda candidate: (
                    candidate.estimated_dsc_executions,
                    -candidate.block_size,
                ),
            )
            if is_decode:
                lx_resident = [
                    candidate
                    for candidate in feasible
                    if candidate.restick_lx_eligible
                    and candidate.block_size >= 256
                    and candidate.num_blocks
                    <= max(
                        _SDPA_DECODE_MIN_LX_RESIDENT_BLOCKS,
                        _SDPA_DECODE_MAX_MULTI_BLOCK_EXTENT // candidate.block_size,
                    )
                ]
                selected = (
                    min(
                        lx_resident,
                        key=lambda candidate: (
                            candidate.estimated_dsc_executions,
                            -candidate.block_size,
                        ),
                    )
                    if lx_resident
                    else fewest_executions
                )
                reason = (
                    "single-query decode; LX-resident restickified K"
                    if selected.restick_lx_eligible
                    else "single-query decode; longest bursts and fewest DSC executes"
                )
            else:
                # Every extra K/V block adds a scan step that rescales the
                # query-shaped carry, so the fewest blocks whose floor fits LX
                # win. On Gemma-style sliding layers (H16/Hkv8/D256, window
                # 1024) this picks the measured-fastest block in every case,
                # up to 3.4x faster than the former streaming-target choice
                # (S4096 square prefill: one 1088-row block 31.8 ms vs K256
                # 108.9 ms).
                selected = min(
                    feasible,
                    key=lambda candidate: (
                        candidate.num_blocks,
                        candidate.estimated_dsc_executions,
                        -candidate.block_size,
                    ),
                )
                reason = "fewest K/V blocks whose resident floor fits LX"

            selected_work_div = (
                dict(sdpa_work_div) if sdpa_work_div is not None else None
            )
            # The HOP loop already owns the K/V traversal and its online
            # softmax reduction. Unlike full SDPA's statically unrolled
            # blocks, splitting that reduction again is neither legal nor
            # useful; preserve only the independent head/query splits.
            swa_work_div_names = {"max_seqlen_q": "q_block"}
            swa_work_div = (
                {
                    swa_work_div_names.get(name, name): split
                    for name, split in selected_work_div.items()
                }
                if selected_work_div is not None
                else None
            )
            strategy = "decode" if is_decode else "work_divided"
            if selected.num_blocks > 1:
                strategy += "_tiled"
            return _SWATilingConfig(
                strategy=strategy,
                reason=reason,
                kv_block_size=selected.block_size,
                num_kv_blocks=selected.num_blocks,
                num_head_tiles=1,
                work_div=swa_work_div,
                score_bytes_per_core=selected.score_bytes_per_core,
                estimated_live_bytes_per_core=selected.estimated_live_bytes_per_core,
                kv_bytes_per_core=selected.kv_bytes_per_core,
                restick_bytes_per_core=selected.restick_bytes_per_core,
                restick_lx_eligible=selected.restick_lx_eligible,
                estimated_dsc_executions=selected.estimated_dsc_executions,
                lx_budget_bytes=lx_budget_bytes,
            )

    if reason == "compiler-cost candidate available":
        raise AssertionError("SWA candidate selection did not produce a result")

    return _SWATilingConfig(
        strategy=("fallback" if fallback_num_kv_blocks == 1 else "fallback_tiled"),
        reason=reason,
        kv_block_size=fallback_kv_block_size,
        num_kv_blocks=fallback_num_kv_blocks,
        num_head_tiles=fallback_num_head_tiles,
        work_div=None,
        score_bytes_per_core=score_bytes_per_core,
        estimated_live_bytes_per_core=estimated_live_bytes_per_core,
        kv_bytes_per_core=kv_bytes_per_core,
        restick_bytes_per_core=restick_bytes_per_core,
        restick_lx_eligible=restick_lx_eligible,
        estimated_dsc_executions=estimated_dsc_executions,
        lx_budget_bytes=lx_budget_bytes,
    )


# Determine the float dtype for bool at module load time (not during tracing)
_BOOL_FLOAT_DTYPE = None


def _get_float_dtype_for_bool() -> torch.dtype:
    """
    Get the appropriate float dtype to convert boolean tensors on Spyre.
    Boolean tensors are stored as either FP16 or FP32 on the device.
    This is determined once at module load time to avoid tracing issues.
    """
    global _BOOL_FLOAT_DTYPE
    if _BOOL_FLOAT_DTYPE is None:
        device_dtype = get_device_dtype(torch.bool)
        # Map DataFormats to torch.dtype, defaulting to float16
        if device_dtype == DataFormats.IEEE_FP32:
            _BOOL_FLOAT_DTYPE = torch.float32
        else:
            _BOOL_FLOAT_DTYPE = torch.float16
    return _BOOL_FLOAT_DTYPE


# A module-level lock to make the CM thread-safe
_decompositions_lock = threading.RLock()

# Spyre-specific decompositions, populated by ``@register_spyre_decompositions``.
spyre_decompositions: dict = {}

# Inductor default decompositions to drop on Spyre. They produce code the
# backend cannot lower today, so the op reaches a Spyre decomposition or
# lowering instead.
spyre_decompositions_to_exclude = [
    torch.ops.aten.tril,
    torch.ops.aten.triu,
    # Upstream's arange decomposes into prims.iota, which the backend cannot
    # lower; the Spyre decompositions serve the functional overloads.
    torch.ops.aten.arange,
    # PT 2.12 broadened torch._inductor.decomposition.mm/bmm to decompose the
    # K==1 (unit-contraction) case into a broadcast ``self * other`` on all
    # non-cpu/mps devices. That AOT decomposition runs before Spyre's
    # ``mm_to_bmm_pass`` and produces a flatten-mul-unflatten shape whose
    # trailing view yields an unsupported ``floor(d0/N)`` stick expression.
    # Spyre has its own aten.mm / aten.bmm lowerings, so drop the upstream
    # decomps and let the mm/bmm survive to mm_to_bmm_pass (2.11 behavior).
    torch.ops.aten.mm,
    torch.ops.aten.bmm,
    # torch.max_pool2d / F.max_pool2d always trace to
    # aten.max_pool2d_with_indices, which Inductor decomposes into a
    # pointwise/reduction nest. Spyre lowers it directly to a native
    # ``maxpoolfwd`` SDSC (see ``lower_max_pool2d_with_indices``), so the
    # upstream decomposition must be dropped for that lowering to be reached at
    # all. The lowering itself re-delegates to
    # ``lowering.max_pool2d_with_indices`` for the cases maxpoolfwd cannot
    # express (k==1 windows), so dropping the decomp loses no coverage.
    torch.ops.aten.max_pool2d_with_indices,
]

OpOrOps = Union[torch._ops.OperatorBase, Sequence[torch._ops.OperatorBase]]

# Module-level Library handles, kept alive for the lifetime of the process.
# ``torch.library.Library`` uses ``weakref.finalize`` to call ``m.reset()`` on
# GC, which would silently unregister every kernel from the C++ dispatcher.
_spyre_autograd_lib = None
_spyre_lib = None
_dispatchkey_kernels_registered = False


def register_spyre_decompositions(ops: OpOrOps):
    """Register a Spyre-specific decomposition for one or more operators.

    The function is added to the Spyre decomposition table; Inductor reads it
    via ``get_decomp_fn`` during ``torch.compile`` / ``make_fx``. For aten ops,
    ``_register_spyre_dispatchkey_kernels_permanently`` additionally installs a
    PrivateUse1 kernel pointing at the same function at runtime init, so
    eager-mode dispatch reaches it too. This is required for
    ``CompositeImplicitAutograd`` ops (``rms_norm``, ``layer_norm``, ...); it
    is harmless for the rest.
    """
    return decomp.register_decomposition(ops, spyre_decompositions)


def get_spyre_decomp_table() -> dict[Any, Callable[..., Any]]:
    """Return the decomposition table Inductor sees when compiling for Spyre.

    Builds a fresh dict on each call from ``select_decomp_table()`` (Inductor's
    default, itself cached upstream) plus Spyre additions and exclusions.
    Independent from ``torch._inductor.decomposition.decompositions`` — Spyre
    never mutates the global registry.
    """
    from torch._inductor.decomposition import select_decomp_table
    from torch._ops import OpOverload, OpOverloadPacket
    from torch_spyre.ops.fallbacks import fallback_ops

    table = dict(select_decomp_table())

    def _drop(op):
        if isinstance(op, OpOverloadPacket):
            for overload_name in op.overloads():
                table.pop(getattr(op, overload_name), None)
        elif isinstance(op, OpOverload):
            table.pop(op, None)

    for op in spyre_decompositions_to_exclude:
        _drop(op)
    for op in fallback_ops:
        _drop(op)
    table.update(spyre_decompositions)
    return table


class _OPWrapper:
    """PrivateUse1 kernel that lazily ``torch.compile``-s a Spyre decomposition.

    The first eager call compiles the decomposition (with ``dynamic=False``);
    subsequent eager calls reuse the compiled entry point. When invoked from
    inside an active ``torch.compile`` context, the wrapped function is called
    directly — re-entering ``torch.compile`` would be wrong.
    """

    def __init__(self, fn):
        self._fn = fn
        self._compiled_fn = None

    def __call__(self, *args, **kwargs):
        from torch.utils import _pytree as pytree

        leaves = pytree.tree_leaves(args) + pytree.tree_leaves(kwargs)
        # ``!=`` (not ``is not``) is deliberate: this compares the device *type*
        # string against the ``DEVICE_NAME`` constant, and string equality is a
        # value comparison. ``getattr(..., None)`` yields ``None`` for
        # non-tensors, but the ``isinstance`` guard short-circuits those first.
        if any(
            isinstance(x, torch.Tensor)
            and getattr(x.device, "type", None) != DEVICE_NAME
            for x in leaves
        ):
            devs = [x.device if isinstance(x, torch.Tensor) else None for x in leaves]
            raise RuntimeError(
                f"Spyre decomposition function called with inputs on a different "
                f"device! Args devices: {devs=}"
            )
        if torch.compiler.is_compiling():
            return self._fn(*args, **kwargs)
        if self._compiled_fn is None:
            from torch_spyre.ops.eager import _static_compile

            # ``dynamic=False`` does not override ``mark_dynamic`` on a tensor
            # declared with ``.to("spyre", dynamic=...)``; the kernel gets
            # unmarked twins instead, as in ``compile_once`` (#6030). No autograd
            # kernel sits above this wrapper, so a marked tensor that requires
            # grad is rejected rather than losing its history to the twin.
            self._compiled_fn = _static_compile(self._fn, autograd_handled=False)
        # ``scan`` lowers to a ``while_loop`` whose traced body extracts its
        # scalar induction variable with ``item()``.  Eager PrivateUse1
        # dispatch reaches that rewrite through this lazy compilation path,
        # outside Dynamo's usual scalar-capture setup.
        with torch._dynamo.config.patch(capture_scalar_outputs=True):
            return self._compiled_fn(*args, **kwargs)


def _register_spyre_dispatchkey_kernels_permanently():
    """Install PrivateUse1 / AutogradPrivateUse1 kernels for every aten op
    that has a Spyre decomposition and no pre-existing PrivateUse1 kernel.

    Idempotent; called from ``_SpyreImpl._lazy_init`` after eager ops and
    custom ops have been imported, so the existing-kernel check sees the final
    set of registered backends.
    """
    global _spyre_autograd_lib, _spyre_lib, _dispatchkey_kernels_registered

    if _dispatchkey_kernels_registered:
        return

    from torch.library import Library, fallthrough_kernel

    _spyre_autograd_lib = Library("aten", "IMPL", "AutogradPrivateUse1")
    _spyre_lib = Library("aten", "IMPL", "PrivateUse1")
    has_pu1 = torch._C._dispatch_has_kernel_for_dispatch_key

    for op, fn in spyre_decompositions.items():
        if op.namespace != "aten" or has_pu1(op._name, "PrivateUse1"):
            continue
        # Autograd key: fall through so PrivateUse1 is reached.
        _spyre_autograd_lib.impl(op._name, fallthrough_kernel)
        # PrivateUse1 key: dispatch into a lazy-compile wrapper.
        _spyre_lib.impl(op._name, _OPWrapper(fn))

    _dispatchkey_kernels_registered = True


###############################################################################
##                       Spyre decompositions                                ##
###############################################################################


@register_spyre_decompositions([torch.ops.aten.ones.default])
def ones_decomp(
    size: Union[list, tuple],
    *,
    dtype: Optional[torch.dtype] = None,
    layout: Optional[torch.layout] = None,
    device: Optional[torch.device] = None,
    pin_memory: Optional[bool] = None,
) -> torch.Tensor:
    assert layout in (torch.strided, None), f"doesn't support layout={layout}"
    assert not pin_memory, f"doesn't support pin_memory={pin_memory}"
    return torch.ops.aten.full(size, 1, dtype=dtype, layout=layout, device=device)


@register_spyre_decompositions([torch.ops.aten.new_ones.default])
def new_ones_decomp(
    self: torch.Tensor,
    size: Union[list, tuple],
    *,
    dtype: Optional[torch.dtype] = None,
    layout: Optional[torch.layout] = None,
    device: Optional[torch.device] = None,
    pin_memory: Optional[bool] = None,
) -> torch.Tensor:
    assert layout in (torch.strided, None), f"doesn't support layout={layout}"
    assert not pin_memory, f"doesn't support pin_memory={pin_memory}"
    return torch.ops.aten.full(
        size,
        1,
        dtype=dtype if dtype is not None else self.dtype,
        layout=layout,
        device=device if device is not None else self.device,
    )


@register_spyre_decompositions([torch.ops.aten.logical_not])
def logical_not_decomp(input: torch.Tensor) -> torch.Tensor:
    if input.dtype is torch.bool:
        # TODO(#7413): a bool from a float32 op cannot be compared with a
        # scalar yet, so compare it with a False of its own layout.
        return torch.eq(input, torch.ne(input, input))
    return torch.eq(input, 0)


@register_spyre_decompositions([torch.ops.aten.sign.default])
def spyre_sign(input: torch.Tensor) -> torch.Tensor:
    if input.dtype.is_complex:
        raise NotImplementedError("sign is not supported for complex inputs")

    if input.dtype == torch.bool:
        return input.clone()

    if not input.dtype.is_floating_point:
        # Exact for integers, and needs no cast: a cast to a float dtype gives
        # the operand a layout that cannot be mixed with the comparison's
        # other operand ("Multi-arg pointwise with mixed EA").
        return torch.clamp(input, -1, 1)

    pos = torch.gt(input, 0).to(input.dtype)
    neg = torch.lt(input, 0).to(input.dtype)
    return pos - neg


@register_spyre_decompositions([torch.ops.aten.signbit.default])
def spyre_signbit(input: torch.Tensor) -> torch.Tensor:
    """Implements signbit without support for -0.0.

    Without bitwise operations, the sign of -0.0 can be detected on CPU with
    torch.reciprocal(-0.0), because it returns -inf and -inf < 0.0 is True.
    On Spyre it returns inf, so signbit(-0.0) is False here, not True.
    """
    if input.dtype.is_complex:
        raise NotImplementedError("signbit is not supported for complex inputs")

    if input.dtype == torch.bool:
        return torch.zeros_like(input)

    return torch.lt(input, 0)


###############################################################################
##                    Spyre decompositions for aten ops                      ##
###############################################################################
# For aten ops, ``register_spyre_decompositions`` automatically installs a
# PrivateUse1 dispatch kernel as well (essential for CIA ops like rms_norm,
# layer_norm; harmless for the rest).
@register_spyre_decompositions([torch.ops.aten.rms_norm.default])
def spyre_rms_norm(
    input: torch.Tensor,
    normalized_shape: list[int],
    weight: Optional[torch.Tensor] = None,
    eps: Optional[float] = 1e-5,
) -> torch.Tensor:
    if len(normalized_shape) != 1:
        raise Unsupported(
            f"spyre_rms_norm: only supports spyre device with normalized_shape of length 1, "
            f"got device={input.device.type}, normalized_shape={normalized_shape}"
        )

    mean = torch.mean(input * input, dim=-1, keepdim=True)
    rsqrt_inp = torch.rsqrt(mean + eps)
    output = input * rsqrt_inp
    if weight is not None:
        output = output * weight
    return output


@register_spyre_decompositions([torch.ops.aten.layer_norm.default])
def spyre_layer_norm(
    input: torch.Tensor,
    normalized_shape: Sequence[int],
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    if len(normalized_shape) != 1:
        raise Unsupported(
            f"spyre_layer_norm: only supports spyre device with normalized_shape of length 1, "
            f"got device={input.device.type}, normalized_shape={normalized_shape}"
        )
    # F.layer_norm treats weight=None as identity and bias=None as zero;
    # spyre.layernormnorm doesn't handle missing args, so substitute defaults.
    if weight is None:
        weight = input.new_ones(normalized_shape)
    if bias is None:
        bias = input.new_zeros(normalized_shape)
    mean = torch.ops.spyre.exx2(input, 1.0 / normalized_shape[0], False)
    norm_mean = torch.ops.spyre.layernormscale(mean, eps)
    return torch.ops.spyre.layernormnorm(input, mean, norm_mean, weight, bias)


@register_spyre_decompositions([torch.ops.aten.silu.default])
def silu(input: torch.Tensor) -> torch.Tensor:
    return torch.ops.spyre.silu(input)


# The longest dim whose index each dtype holds exactly, for an index returned in
# the input dtype: float16 up to 1024, the most DLFloat16 holds; bfloat16 only up
# to 256, the most bfloat16 holds once it reaches the host.
_ARG_REDUCE_EXACT_INDEX_LIMIT = {
    torch.float16: FP16_TOPK_MAX_DIM,
    torch.bfloat16: BF16_TOPK_MAX_DIM,
}


def _index_in_dtype(index: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """An integer-valued float index in ``dtype``, as ``spyre::argmax`` returns it."""
    if dtype in (torch.int64, torch.int32):
        # The index is integer-valued, so flooring converts it exactly.
        # TODO(#5580): squeeze before converting, so the values share sticks
        # rather than each fill one in the keepdim shape. A float16/bfloat16
        # index becomes an integer through a staggered float32 value, which a
        # conversion of the squeezed view tags STANDARD.
        return torch.ops.spyre.to_int_floored(index, dtype)
    if index.dtype != dtype:
        return index.to(dtype)
    return index


def _topk_peel(
    input: torch.Tensor, num_chunks: int, dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The largest ``num_chunks * TOPK_MAX_K`` elements along ``dim``, sorted.

    One ``for_each_tile`` loop, so the graph is the same size for any k. The carry
    is the input with the elements taken so far masked to -inf, so each step takes
    the next TOPK_MAX_K largest. Step ``i`` lays its values and indices at
    ``narrow(dim, i * TOPK_MAX_K, TOPK_MAX_K)`` of the outputs.

    The loop needs one sliced operand to count its trips. A peel has nothing to
    slice (every step reads the whole carry), so a ``(num_chunks, 1)`` dummy
    stands in for it.
    """
    trips = torch.zeros((num_chunks, 1), dtype=input.dtype, device=input.device)

    def step(curr, tiles):
        values = torch.ops.spyre.topkvalue(curr, TOPK_MAX_K, dim)
        indices = torch.ops.spyre.topkindex(curr, TOPK_MAX_K, dim)
        next_curr = torch.ops.spyre.mask_by_index(curr, indices, dim, float("-inf"))
        return next_curr, (values, indices)

    _, (values, indices) = for_each_tile(
        step,
        (trips,),
        dims=(0,),
        tile_size=1,
        init=input.clone(memory_format=torch.contiguous_format),
        out_dim=dim,
    )
    return values, indices


# Shortest chunk worth splitting into: below it, the extra copies and the merge cost
# more than the scan saves.
# TODO: measure the crossover; the shortest chunk timed is 8,192 (one row of 131,072).
TOPK_SPLIT_MIN_CHUNK = 4096


def _topk_split_chunks(input: torch.Tensor, k: int, dim: int) -> int:
    """Chunks to split a 2-D topk's search dim into, or 0 to run it whole.

    topk splits k across cores and its rows lie on the stick, so a few rows leave
    the stick mostly empty while every core scans the whole search dim. Cutting
    the dim into ``chunks`` pieces stacked as rows fills the stick: one row of
    131,072 fp32 at k=128 takes 4.5 ms split in 16, 12 ms whole.
    """
    if input.dim() != 2 or dim != 1 or k > TOPK_MAX_K:
        return 0
    rows, n = input.shape
    if not (isinstance(rows, int) and isinstance(n, int)):
        return 0
    # A stick is 128 bytes. Plain arithmetic: Dynamo traces this decomposition on
    # some paths and cannot trace get_elem_in_stick.
    lanes = 128 // input.element_size()
    # One row runs as two (see _topk_split).
    stacked_rows = max(rows, 2)
    # TODO(#7352): stack fewer rows than a stick holds; padding the partly filled
    # stick of the stacked input trips on its cat, whose write has no index range.
    if lanes % stacked_rows:
        return 0
    split_k = _topk_split_k(k, lanes)
    chunks = lanes // stacked_rows
    if (
        split_k > TOPK_MAX_K
        or not legal_topk_k_splits(split_k)
        or chunks < 2
        or n % (chunks * lanes)
        or n // chunks < max(split_k, TOPK_SPLIT_MIN_CHUNK)
    ):
        return 0
    return chunks


def _topk_split_k(k: int, lanes: int) -> int:
    """k rounded up to whole sticks, the k each stage of a split ranks.

    TODO: rank a part-stick k; the one-hot index select then broadcasts a
    stick-major position onto a new stick dim, which has no layout.
    """
    return -(-k // lanes) * lanes


def _topk_split(
    input: torch.Tensor, k: int, chunks: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """topkvalue/topkindex along dim 1, with the search dim cut into ``chunks``.

    Stage 1 ranks the stick-aligned column slices stacked as rows; stage 2 ranks
    the ``chunks * k`` candidates of each row. The indices follow the values
    through stage 2 by a one-hot select on the stage-2 positions, so among equal
    values the lowest index still comes first.

    One row is padded to two and the pad dropped at the end: with one row, the
    restickify of a one-row read overruns its allocation into the stage-2 input.
    TODO(#7351): rank one row as one once that restickify stays in bounds.
    """
    out_k = k
    k = _topk_split_k(k, 128 // input.element_size())
    one_row = input.size(0) == 1
    if one_row:
        input = torch.constant_pad_nd(input, [0, 0, 0, 1], 0.0)
    rows, n = input.shape
    chunk = n // chunks
    stacked = torch.cat(
        [input[:, c * chunk : (c + 1) * chunk] for c in range(chunks)], 0
    )
    values = torch.ops.spyre.topkvalue(stacked, k, 1)
    indices = torch.ops.spyre.topkindex(stacked, k, 1)
    # Restickify padding cannot pad a cat output, so the candidates are copied
    # into buffers of their own.
    cand_values = torch.ops.spyre.copy(
        torch.cat([values[c * rows : (c + 1) * rows] for c in range(chunks)], 1)
    )
    cand_indices = torch.cat(
        [indices[c * rows : (c + 1) * rows] + c * chunk for c in range(chunks)], 1
    )
    values = torch.ops.spyre.topkvalue(cand_values, k, 1)
    positions = torch.ops.spyre.topkindex(cand_values, k, 1)
    ramp = torch.arange(chunks * k, device=input.device, dtype=positions.dtype)
    picked = positions[..., None] == ramp
    indices = torch.where(picked, cand_indices[:, None, :], 0.0).sum(-1)
    if one_row:
        values, indices = values[:1], indices[:1]
    return values[:, :out_k], indices[:, :out_k]


def _spyre_topk(
    input: torch.Tensor,
    k: int,
    dim: Optional[int] = -1,
    largest: bool = True,
    sorted: bool = True,
    dtype: torch.dtype = torch.int64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``topk`` along ``dim``; a k over TOPK_MAX_K is peeled in chunks of it.

    topkvalue/topkindex only return the largest elements, so ``largest=False``
    runs them on ``-input`` and negates the values back. +inf then plays the part
    of -inf in the limit below.

    Known limit: the peel masks each taken chunk to -inf, if a later chunk reaches
    -inf keys, an already-taken element ties with a real -inf and wins (lowest
    index first). Its index is emitted twice and the real element's index is
    lost. The values are right; only the indices are wrong. It needs more than
    one chunk (k or the dim over TOPK_MAX_K) and -inf in the data (#7012). Remapping the
    mask value to finfo.min is not a clean fix: it aliases genuine finfo.min
    values (on fp16 a whole device-rounding band), and bf16 -inf already
    saturates to -2**32 on the device.

    A k over TOPK_MAX_K is peeled by one ``for_each_tile`` loop (``_topk_peel``),
    so the graph and the compile time do not grow with k.
    """
    if dtype not in (torch.int64, torch.int32, torch.float32, input.dtype):
        raise Unsupported(f"topk of {input.dtype} returning {dtype}")
    if dim is None:
        dim = -1
    dim = canonicalize_dim(input.dim(), dim)
    if input.size(dim) == 1:
        return input.clone(), torch.zeros_like(input, dtype=dtype)
    if not largest:
        # The smallest k of x are the largest k of -x. Negating here, before the
        # back-padding below, keeps the pad in topk's key space.
        values, indices = _spyre_topk(
            -input, k, dim, largest=True, sorted=sorted, dtype=dtype
        )
        return -values, indices

    n = input.size(dim)
    limit = _ARG_REDUCE_EXACT_INDEX_LIMIT.get(dtype)
    if limit is not None:
        if not isinstance(n, int) or n > limit:
            raise Unsupported(
                f"topk along a dim of {n} elements returning "
                f"{dtype}: its index is exact only up to {limit}"
            )
    elif isinstance(n, int) and n > _FLOAT32_EXACT_LIMIT:
        # topkindex produces float32 indices exact up to 2**24. Symbolic dims (SymInt)
        # bypass this static check under the assumption that practical dynamic sizes
        # (e.g. sequence lengths) remain well below 2**24.
        raise Unsupported(
            f"topk over a dim of {n} elements: at most "
            f"{_FLOAT32_EXACT_LIMIT} have an exact float32 index"
        )

    # topk splits k across cores, so a k that cannot be split is bumped to the next
    # size that can (e.g. a prime above 32). A k over TOPK_MAX_K is peeled in whole
    # chunks of TOPK_MAX_K by one loop, so it is rounded up to a multiple of it.
    if k > TOPK_MAX_K:
        padded_k = -(-k // TOPK_MAX_K) * TOPK_MAX_K
    else:
        padded_k = next(
            (m for m in range(k, TOPK_MAX_K + 1) if legal_topk_k_splits(m)), 0
        )
        if not padded_k:
            raise Unsupported(
                f"topk with k={k}: no chunk size in [{k}, {TOPK_MAX_K}] "
                f"splits across {config.sencores} cores"
            )

    # Two reshapes keep the search dim off the stick (last) dim, each undone at the
    # end in the reverse order. Both come before the back-pad below, so the pad
    # lands on a non-stick dim.
    #
    # 1-D input (squeeze_1d): back-padding needs an outer dim to carry the stick
    # through restickification, so it runs as (1, n) along dim 1, then is squeezed.
    #
    # Peeled search along the last dim (swapped): the peel's carry is written back
    # into its own storage, so it keeps one layout for the whole loop, and
    # mask_by_index cannot keep the search dim on the stick. The search dim is
    # swapped with its neighbour for the loop (the unrolled form restickified
    # between chunks).
    #
    # A peeled 1-D input takes both: (1, n) along dim 1, swapped to (n, 1) along
    # dim 0. One unsqueeze(-1) cannot replace the pair: the loop only carries a
    # view of the same rank as its backing storage.
    squeeze_1d = input.dim() == 1
    if squeeze_1d:
        input = input.unsqueeze(0)
        dim = 1
    dim = dim % input.dim()
    swapped = padded_k > TOPK_MAX_K and dim == input.dim() - 1
    if swapped:
        input = input.transpose(dim, dim - 1)
        dim -= 1

    pad = 0
    n = input.size(dim)
    if padded_k != k or padded_k > TOPK_MAX_K:
        if not isinstance(n, int):
            raise Unsupported(f"topk along a dim of symbolic size {n}")
        # Back-pad with -inf when the dim is shorter than padded_k. Among
        # equal keys topk emits the lowest index first, so a pad (which has a
        # higher index than every real element) comes out after any real
        # element it ties with: the pads are always the last results, even
        # when the input holds infinities, and real indices are unchanged.
        pad = max(padded_k - n, 0)
        if pad:
            input = torch.constant_pad_nd(
                input, [0, 0] * (input.dim() - 1 - dim) + [0, pad], float("-inf")
            )
    max_dim = {
        torch.float16: FP16_TOPK_MAX_DIM,
        torch.bfloat16: BF16_TOPK_MAX_DIM,
    }.get(input.dtype)
    value_dtype = input.dtype
    one_row, row_dim = False, 0
    if max_dim is not None and n + pad > max_dim:
        # TODO(#5847): rank in the input dtype once topkindex returns an exact
        # integer index. The index is counted in the input dtype, exact only up
        # to max_dim, so a longer dim is ranked in float32, which holds every
        # float16/bfloat16 value and so keeps every tie; the values are cast back.
        one_row = all(s == 1 for d, s in enumerate(input.shape) if d != dim)
        if one_row:
            # TODO: rank one row in place once the size-1 restickify of the
            # staggered upcast is planned within the per-core span. With one row,
            # topk's reduced stick can only move onto a size-1 dim, and that
            # restickify's layout exceeds the span at 128K elements, so a second
            # row, dropped afterwards, is padded on.
            row_dim = 1 if dim == 0 else 0
            input = torch.constant_pad_nd(
                input, [0, 0] * (input.dim() - 1 - row_dim) + [0, 1], 0.0
            )
        input = _nan_first_key(input, largest=True).to(torch.float32)

    # sorted=False is a no-op: our reduction always returns sorted output.
    # TODO(#7352): split an upcast fp16/bf16 input too, stacking the slices before
    # the upcast; upcasting first fails with "no mechanism to resolve stick
    # incompatibility" on a reduction.
    split_chunks = (
        _topk_split_chunks(input, padded_k, dim) if input.dtype == value_dtype else 0
    )
    if split_chunks:
        values, indices = _topk_split(input, padded_k, split_chunks)
    elif padded_k <= TOPK_MAX_K:
        values = torch.ops.spyre.topkvalue(input, padded_k, dim)
        indices = torch.ops.spyre.topkindex(input, padded_k, dim)
    else:
        values, indices = _topk_peel(input, padded_k // TOPK_MAX_K, dim)
    if padded_k != k:
        values = values.narrow(dim, 0, k)
        indices = indices.narrow(dim, 0, k)
    if one_row:
        values = values.narrow(row_dim, 0, 1)
        indices = indices.narrow(row_dim, 0, 1)
    if values.dtype != value_dtype:
        values = values.to(value_dtype)
    # Undo in the reverse order: swap back, then squeeze.
    if swapped:
        # contiguous() puts the stick back on the search dim: left on the
        # neighbour, a short one is a single stick, which fp16 cannot read back.
        values = values.transpose(dim, dim + 1).contiguous()
        indices = indices.transpose(dim, dim + 1).contiguous()
    if squeeze_1d:
        values, indices = values.squeeze(0), indices.squeeze(0)
    indices = _index_in_dtype(indices, dtype)
    return values, indices


@register_spyre_decompositions([torch.ops.aten.topk])
def spyre_topk(
    input: torch.Tensor,
    k: int,
    dim: Optional[int] = -1,
    largest: bool = True,
    sorted: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _spyre_topk(
        input, k, dim=dim, largest=largest, sorted=sorted, dtype=torch.int64
    )


@register_spyre_decompositions([torch.ops.spyre.topk.default])
def spyre_topk_dtype(
    input: torch.Tensor,
    k: int,
    dim: Optional[int] = -1,
    largest: bool = True,
    sorted: bool = True,
    dtype: torch.dtype = torch.int64,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _spyre_topk(input, k, dim=dim, largest=largest, sorted=sorted, dtype=dtype)


@register_spyre_decompositions(
    [torch.ops.aten.sort.default, torch.ops.aten.sort.stable]
)
def spyre_sort(
    input: torch.Tensor,
    dim: int = -1,
    descending: bool = False,
    *,
    stable: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``sort`` as a full-length topk (k = size of ``dim``).

    An ascending sort is ``largest=False`` and a descending one ``largest=True``
    (see ``spyre_topk``). Among equal keys topk emits the lowest index first,
    which is the stable order, so sort is always stable and ``stable`` needs no
    extra work.

    Known limits:
    * Peeled infinities. A sort dim over TOPK_MAX_K is peeled (see
      ``spyre_topk``), so a descending sort over -inf, or an ascending sort over
      +inf (topk negates the key), emits a taken element's index twice and loses
      the real one's. The values are right; only the indices are wrong. (#7012)
    * Peeled NaN. In an ascending peeled sort the NaN, which ranks last, is
      reached only after the taken elements are masked, and one of them takes its
      place: the last element is +inf with a duplicated index instead of NaN with
      its own. Descending is unaffected, as the first chunk takes the NaN. (#7012)
    * Integer range. Integers are sorted as fp32, the same design point as the
      integer compares and div. That is exact within fp32's 24-bit significand,
      so past +-2**24 neighbouring values round together and the sort returns
      the rounded values, in index order among the ties.
    """
    if input.numel() == 0:
        # Nothing to reorder, and topk rejects zero-size tensors.
        return input.clone(), torch.empty_like(input, dtype=torch.int64)
    if input.dim() == 0:
        return input.clone(), torch.zeros_like(input, dtype=torch.int64)
    dim = dim % input.dim()
    n = input.size(dim)
    if n == 1:
        # A single-element sort is the identity; skip the reduction entirely.
        return input.clone(), torch.zeros_like(input, dtype=torch.int64)
    if not isinstance(n, int):
        # k = n must be a concrete topk size.
        raise Unsupported(f"sort along a dim of symbolic size {n}")
    max_dim = {
        torch.float16: FP16_TOPK_MAX_DIM,
        torch.bfloat16: BF16_TOPK_MAX_DIM,
    }.get(input.dtype)
    if (
        max_dim is not None
        and n > max_dim
        and all(s == 1 for d, s in enumerate(input.shape) if d != dim)
    ):
        # A wider topk is ranked in float32 (see ``spyre_topk``), but a one-row sort
        # then fails with an assertion in padding.py (_pad_restickify_input). A
        # sort has k = n, so it is peeled, which a one-row topk of small k is not.
        # TODO: remove this check once that sort compiles.
        name = str(input.dtype).removeprefix("torch.")
        raise Unsupported(
            f"sort of one {name} row of size {n}: the indices are held in {name}, "
            f"which is exact only up to {max_dim}; use a float32 input"
        )
    orig_dtype = input.dtype
    if not orig_dtype.is_floating_point:
        # topkvalue/topkindex (and neg) only bind fp16/fp32 in DeepTools, so
        # sort integers as fp32 and cast the values back.
        input = input.to(torch.float32)
    values, indices = spyre_topk(input, n, dim=dim, largest=descending, sorted=True)
    if not orig_dtype.is_floating_point:
        values = values.to(orig_dtype)
    return values, indices


def _histc_bin_index(x, lo, hi, width_den, bins, repair_division=False):
    """torch's histc bin index for fp32 ``x``: 0..bins-1 in range. Below ``lo``,
    above ``hi`` or for NaN it is negative or NaN, which matches no bin."""
    valid = (x <= hi).to(torch.float32)
    scaled = (x - lo) * float(bins)
    pos = torch.floor(scaled / width_den)
    if repair_division:
        # Dividing by a device tensor can land a float step under a whole
        # quotient, which floors to the bin below. Multiply back to restore it.
        rem = scaled - pos * width_den
        pos = pos + (rem >= width_den).to(torch.float32)
        pos = pos - (rem < 0).to(torch.float32)
    pos = pos - torch.relu(pos - (bins - 1.0))  # x == hi -> bins - 1
    return pos * valid + (valid - 1.0)


# The count compares every element with every bin, and its time grows with that
# table: N x bins (rounded up to a full stick) x the element size. Above 16 MB
# the CPU round trip is faster (measured at 32 cores), so histc counts there.
_HISTC_DEVICE_TABLE_MAX_BYTES = 16 * 2**20


@register_spyre_decompositions([torch.ops.aten.histc.default])
def spyre_histc(
    input: torch.Tensor,
    bins: int = 100,
    min: float = 0,
    max: float = 0,
) -> torch.Tensor:
    """1-D int32/int64/float32/float16 histc: bin index per element, then
    spyre::histc_count. The index maths is fp32, so integers are exact below
    2**24, and a value within a float step of a bin edge can land in the
    neighbouring bin: device fp32 arithmetic rounds differently from the CPU's.

    A compare table over _HISTC_DEVICE_TABLE_MAX_BYTES, or an input whose length
    is symbolic, is counted on the CPU instead (spyre::histc_cpu), with torch's
    own bin rule."""
    if input.dtype not in (torch.int32, torch.int64, torch.float32, torch.float16):
        raise Unsupported(
            f"histc: {input.dtype} input is not supported "
            "(int32, int64, float32 and float16 are)"
        )
    if input.dim() != 1:
        raise Unsupported(f"histc: only 1-D input is supported, got {input.dim()}-D")
    # torch's checks; eager dispatch skips its meta checks.
    if bins <= 0:
        raise RuntimeError(f"torch.histc(): bins must be > 0, but got {bins}")
    lo, hi = float(min), float(max)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise RuntimeError(f"torch.histc: range of [{lo}, {hi}] is not finite")
    if lo > hi:
        raise RuntimeError("torch.histc: max must be larger than min")
    # An fp16 input is compared and counted as fp16 (the index maths stays in
    # fp32). Device fp16 holds whole numbers exactly only up to 1024, hence the
    # two limits.
    idx_dtype = torch.float16 if input.dtype == torch.float16 else torch.float32
    if idx_dtype == torch.float16:
        if bins > 1024:
            raise Unsupported("histc: float16 input supports at most 1024 bins")
        if input.numel() > 1024:
            raise Unsupported("histc: float16 input supports at most 1024 elements")
    if input.numel() == 0:
        return input.new_zeros((bins,))

    # Not get_elem_in_stick: an eager call compiles this with Dynamo, which
    # cannot trace the extension function and would break the graph here.
    stick = _STICK_BYTES // idx_dtype.itemsize
    bins_pad = (bins + stick - 1) // stick * stick
    n = input.numel()
    if not isinstance(n, int):
        # The count's lowering needs the length at compile time.
        logger.debug("histc: the input length %s is symbolic; counting on the CPU", n)
        return torch.ops.spyre.histc_cpu(input, bins, lo, hi)
    table_bytes = n * bins_pad * idx_dtype.itemsize
    if table_bytes > _HISTC_DEVICE_TABLE_MAX_BYTES:
        logger.debug(
            "histc: %d elements x %d bins needs a %.1f MB compare table, over "
            "the %d MB device limit; counting on the CPU",
            n,
            bins,
            table_bytes / 2**20,
            _HISTC_DEVICE_TABLE_MAX_BYTES // 2**20,
        )
        return torch.ops.spyre.histc_cpu(input, bins, lo, hi)
    # First, so this extern call does not split the kernels that follow.
    bin_ids = _arange_ramp(bins_pad, idx_dtype, input.device)
    x = input.to(torch.float32)
    if lo == hi:
        # min == max: the data's range, widened by 1 if constant, as torch does.
        # Unlike torch, NaN or inf in the data does not raise.
        # An fp16 input's fp32 copy is padded, and a reduction over it would read
        # the padding, so its range is taken from the input itself.
        src = input if input.dtype == torch.float16 else x
        lo_t = torch.amin(src).to(torch.float32)
        hi_t = torch.amax(src).to(torch.float32)
        same = lo_t == hi_t
        lo_t = torch.where(same, lo_t - 1, lo_t)
        hi_t = torch.where(same, hi_t + 1, hi_t)
        idx = _histc_bin_index(x, lo_t, hi_t, hi_t - lo_t, bins, repair_division=True)
    else:
        # Edges in fp32, as torch computes them.
        idx = _histc_bin_index(
            x,
            float(np.float32(lo)),
            float(np.float32(hi)),
            float(np.float32(hi) - np.float32(lo)),
            bins,
        )
    if idx_dtype == torch.float16:
        # The fp32 index of an fp16 input is in staggered order; the cast back to
        # fp16 restores standard order for histc_count.
        idx = idx.to(torch.float16)
    return torch.ops.spyre.histc_count(idx, bin_ids, bins, input.dtype)


@register_spyre_decompositions([torch.ops.aten.gelu.default])
def spyre_gelu(
    input: torch.Tensor,
    approximate: str = "none",
) -> torch.Tensor:
    return torch.ops.spyre.gelu(input, approximate)


# Below this input log1p(e^x) replaces the runtime primitive, which is up to 1.4%
# off in [-2, -1) and returns 0 below -7 (#5741). The primitive just above is up to
# 0.6% off, so the output can step by that much at the cutoff.
_SOFTPLUS_LOG1P_CUTOFF = -1.0


def _softplus_unit_beta(input: torch.Tensor, threshold: float) -> torch.Tensor:
    """``softplus(x, beta=1)``: the primitive above the cutoff, log1p(e^x) below.

    The small-x branch takes log1p because log(1 + e^x) rounds to 0 there, just
    like the primitive. PyTorch returns x only for x > threshold, so a threshold
    below the cutoff lowers it.
    """
    cutoff = min(_SOFTPLUS_LOG1P_CUTOFF, threshold)
    u = torch.exp(torch.clamp_max(input, cutoff))
    return torch.where(
        input < cutoff,
        torch.log1p(u),
        torch.ops.spyre.softplus(input, 1.0, threshold),
    )


@register_spyre_decompositions([torch.ops.aten.softplus.default])
def spyre_softplus(
    input: torch.Tensor, beta: float = 1.0, threshold: float = 20.0
) -> torch.Tensor:
    if beta == 1.0:
        return _softplus_unit_beta(input, threshold)
    # The runtime primitive drops the outer 1/beta factor, so beta == 1 is its
    # only exact path. Scale into it and back out; the threshold branch stays
    # exact because 1 * (beta * x) > threshold is PyTorch's beta * x > threshold.
    # aten accepts beta == 0 and saturates every element to +-inf, so take the
    # reciprocal under IEEE rules rather than letting Python raise here.
    inv_beta = math.copysign(math.inf, beta) if beta == 0.0 else 1.0 / beta
    return _softplus_unit_beta(input * beta, threshold) * inv_beta


def _pow_by_squaring(input: torch.Tensor, exponent: int) -> torch.Tensor:
    """``input ** exponent`` for ``exponent >= 1`` as a chain of ``mul`` ops.

    Binary square-and-multiply, so ~2*log2(n) multiplies. That is optimal for
    every exponent below 15 and never more than one multiply above optimal
    through at least n=40, so the addition-chain search that would close the
    gap is not worth the table it needs.
    """
    result = None
    square = input
    while exponent:
        if exponent & 1:
            result = square if result is None else torch.mul(result, square)
        exponent >>= 1
        if exponent:
            square = torch.mul(square, square)
    return result


@register_spyre_decompositions([torch.ops.aten.pow.Tensor_Scalar])
def spyre_pow_tensor_scalar(
    input: torch.Tensor, exponent: Union[int, float]
) -> torch.Tensor:
    """``pow`` with a scalar exponent: an exact primitive where one exists, a
    multiply chain for any other integer, and ``exp(n * log(x))`` otherwise.

    Limitation: a negative base with a non-integer exponent returns a finite
    garbage value where CPU returns NaN.
    """
    if isinstance(exponent, bool):
        exponent = int(exponent)
    if not input.dtype.is_floating_point:
        # TODO: support integer bases; needs aten's promotion rules plus device
        # support for integer multiply chains.
        raise Unsupported(f"pow with a non-floating-point base: {input.dtype}")

    # int, float, or SymFloat depending on the trace, and not stable across runs.
    e = float(exponent)
    if e == 1.0:
        # Returning the input rather than a copy is legal because a
        # decomposition runs on a functionalized graph; callers must not rely on
        # either identity, since aten's contract is only that the value matches.
        return input
    if e == -1.0:
        return torch.reciprocal(input)
    if e == 0.5:
        return torch.sqrt(input)
    if e == -0.5:
        return torch.rsqrt(input)
    if e == 0.0:
        return torch.ones_like(input)
    if e.is_integer():
        magnitude = _pow_by_squaring(input, abs(int(e)))
        return torch.reciprocal(magnitude) if e < 0 else magnitude
    return torch.exp(e * torch.log(input))


def _fp32_matmul_product_budget_bytes() -> int:
    """Largest fp32 product one step of the fp32 matmul decomposition writes.

    The frontend share of LX on every core (as for SDPA,
    :func:`_sdpa_lx_budget_bytes`), so that the product of a step, divided
    over the cores, can stay in LX. A step whose product spills to HBM runs
    several times slower than smaller, more numerous steps that fit.

    The budget assumes that work division spreads the product evenly over every
    core. A step that work division splits over fewer cores puts more than the
    LX share on each, and spills.
    """
    return _sdpa_lx_budget_bytes() * config.sencores


def _fp32_matmul_tile_rows(x: torch.Tensor, y: torch.Tensor) -> int:
    """Rows of M per step, so that one step's fp32 product fits LX.

    The largest divisor of M whose ``[..., tm, N, K]`` product fits
    :func:`_fp32_matmul_product_budget_bytes`; M itself when the whole product
    fits, and one row, which spills, when not even one row fits.
    ``for_each_tile`` needs equal tiles, so an M with no large divisor (a prime
    M) runs many small steps.
    """
    *batch, m, k = x.shape
    n = y.shape[-1]
    row_bytes = math.prod(batch) * n * k * torch.float32.itemsize
    max_rows = max(1, _fp32_matmul_product_budget_bytes() // row_bytes)
    return next(t for t in range(min(max_rows, m), 0, -1) if m % t == 0)


def _check_fp32_matmul_static(x: torch.Tensor, y: torch.Tensor) -> None:
    """Refuse an fp32 matmul with a dim declared ``.to("spyre", dynamic=...)``.

    The M tile is a divisor of M picked at compile time, so a symbolic M would
    be specialized to the size seen at compile, against its declared range;
    the tile size computed from K and N would specialize those dims the same
    way.
    """
    if all(isinstance(d, int) for d in (*x.shape, *y.shape)):
        return
    # TODO: support a declared dynamic M, as a for_each_tile loop over M with
    # the declared granularity as its tile size.
    raise Unsupported(
        f"fp32 matmul {list(x.shape)} @ {list(y.shape)}: a dynamic dim is not supported"
    )


def _fp32_mul_sum_matmul(x: torch.Tensor, yt: torch.Tensor, tile_rows: int):
    """``x @ yt.mT`` for fp32 ``x`` ``[..., M, K]`` and ``yt`` ``[..., N, K]``.

    Multiplies ``[..., M, 1, K] * [..., 1, N, K]`` and sums over K, which keeps
    K the innermost dim of both operands. Runs ``tile_rows`` rows of M per step.
    """

    def mul_sum(x_rows, yt):
        return (x_rows.unsqueeze(-2) * yt.unsqueeze(-3)).sum(-1)

    m_dim = x.dim() - 2
    if tile_rows == x.shape[m_dim]:
        return mul_sum(x, yt)
    # The loop tiles M, which may be a reshape merging dims that the device lays
    # out apart (the batch of an im2col's (N * H * W, K)); a tile advance cannot
    # carry across them. A copy gives M a device dim of its own.
    # TODO(#7275): drop the copy once a tile loop can advance over a merged dim.
    x = torch.ops.spyre.copy(x)
    _, out = for_each_tile(
        lambda _, tiles: (None, mul_sum(*tiles)),
        (x, yt),
        dims=(m_dim, None),
        tile_size=tile_rows,
        out_dim=m_dim,
    )
    return out


@register_spyre_decompositions([torch.ops.aten.mm.default, torch.ops.aten.bmm.default])
def spyre_fp32_matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """fp32 ``mm``/``bmm``: fp32 accumulation and result on the vector unit.

    The device matmul takes fp16 operands only. An fp32 matmul instead
    multiplies elementwise and sums over K (:func:`_fp32_mul_sum_matmul`),
    materializing an fp32 ``[..., M, N, K]`` product; M is tiled with
    ``for_each_tile`` so that each step's product fits LX
    (:func:`_fp32_matmul_tile_rows`). Other dtypes, and K = 1 (which the
    lowerings already turn into a ``mul``), keep the matmul. Every dim must be
    static (:func:`_check_fp32_matmul_static`).
    """
    if x.dtype != torch.float32 or y.dtype != torch.float32 or x.shape[-1] == 1:
        return NotImplemented
    _check_fp32_matmul_static(x, y)
    return _fp32_mul_sum_matmul(x, y.transpose(-1, -2), _fp32_matmul_tile_rows(x, y))


@register_spyre_decompositions([torch.ops.aten.addmm.default])
def spyre_fp32_addmm(
    input: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    *,
    beta: float = 1,
    alpha: float = 1,
) -> torch.Tensor:
    """fp32 ``addmm``: ``beta * input + alpha * (mat1 @ mat2)``.

    The product is :func:`spyre_fp32_matmul`'s. Other dtypes, and K = 1, keep
    the existing path (a post-grad pass splits ``addmm`` into ``mm`` and
    ``add``). With ``beta=0``, ``input`` is ignored, NaN and inf included.
    """
    if input.dtype != torch.float32:
        return NotImplemented
    product = spyre_fp32_matmul(mat1, mat2)
    if product is NotImplemented:
        return NotImplemented
    if alpha != 1:
        product = product * alpha
    if beta == 0:
        return product
    return product + (input if beta == 1 else input * beta)


@register_spyre_decompositions([torch.ops.aten.mm.dtype, torch.ops.aten.bmm.dtype])
def spyre_fp16_matmul_fp32_out(
    x: torch.Tensor, y: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    """fp16 ``mm``/``bmm`` with ``out_dtype=torch.float32``.

    Upcasts both operands and computes as :func:`spyre_fp32_matmul` does. The
    upcasts run before any M loop, so the loop body reads fp32 tiles and holds
    no conversion. Other dtype pairs are not
    decomposed and fail as upstream does.
    """
    if out_dtype != torch.float32 or x.dtype != torch.float16 or y.dtype != x.dtype:
        return NotImplemented
    if x.shape[-1] == 1:
        return x.float() * y.float()
    _check_fp32_matmul_static(x, y)
    return _fp32_mul_sum_matmul(
        x.float(), y.transpose(-1, -2).float(), _fp32_matmul_tile_rows(x, y)
    )


@register_spyre_decompositions([torch.ops.aten.linear.default])
def spyre_linear(
    input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    weight = weight.transpose(-1, -2)
    while weight.dim() < input.dim():
        weight = torch.unsqueeze(weight, 0)
    out = input @ weight
    if bias is not None:
        out = out + bias
    return out


@register_spyre_decompositions(
    [torch.ops.aten._scaled_dot_product_fused_attention_overrideable.default]
)
def spyre__sdpa_overrideable(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    return_debug_mask: bool = False,
    scale: float | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
    int,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    batch_size = query.size(0)
    num_heads = query.size(1)
    num_kvheads = key.size(1)
    max_seqlen_q = query.size(2)
    max_seqlen_kv = key.size(2)
    head_dim = query.size(3)

    query_scale = scale
    if query_scale is None:
        query_scale = 1.0 / math.sqrt(head_dim)

    if dropout_p > 0.0:
        raise Unsupported("Attention dropout not implemented for Spyre")

    # SDPA routinely receives logical [B, H, S, D] queries backed by physical
    # [B, S, H, D] storage. for_each_tile's explicit dims already preserve the
    # logical axes, but WhileLoop.create still requires exact input strides and
    # would otherwise synthesize this normalization. A projection result can be
    # logically contiguous while retaining a noncanonical Spyre device layout,
    # so ``contiguous()`` is not sufficient to materialize the normalization.
    # Keep the bounded, one-time query clone explicit before GQA unflattening.
    # Do not clone K/V wholesale: those copies scale with context length, so the
    # compiler streams their bounded tiles instead.
    original_query_strides = query.stride()
    if num_heads % num_kvheads != 0:
        raise Unsupported(
            "GQA requires the number of KV heads to divide the number of query "
            f"heads, got query={num_heads} and key/value={num_kvheads}"
        )
    gqa_group_size = num_heads // num_kvheads
    use_gqa = gqa_group_size != 1

    # Keep the GQA relationship explicit instead of repeating K/V up to Hq.
    # K/V receive only a unit view axis and broadcast over the within-group
    # query-head dimension in the native batched-matmul lowering. Preserve the
    # established rank-4 MHA path when there is no grouped-query expansion.
    query = (
        query.clone(memory_format=torch.contiguous_format)
        if use_gqa
        else query.contiguous()
    )
    if use_gqa:
        query = query.unflatten(1, (num_kvheads, gqa_group_size))

    # Precompute the causal additive mask once before entering the tiled loops.
    # Shape [1, 1, max_seqlen_q, max_seqlen_kv]: 0.0 = keep, -inf = masked.
    #
    # spyre::causal_mask builds the mask on CPU (tril + masked_fill_) and
    # transfers it to the query device. Wrapping this in a custom op makes the
    # CPU-side in-place ops opaque to torch.compile, so assert_functional_graph
    # is satisfied and the compiled graph sees only the resulting Spyre tensor.
    if is_causal:
        causal_mask = torch.ops.spyre.causal_mask(
            max_seqlen_q, max_seqlen_kv, query.dtype, query.device
        )
        if use_gqa:
            causal_mask = causal_mask.unsqueeze(2)

    if use_gqa and attn_bias is not None:
        if attn_bias.dim() == 2:
            attn_bias = attn_bias.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        elif attn_bias.dim() == 3:
            attn_bias = attn_bias.unsqueeze(1).unsqueeze(2)
        elif attn_bias.dim() == 4:
            bias_heads = attn_bias.size(1)
            if bias_heads == num_heads:
                attn_bias = attn_bias.unflatten(1, (num_kvheads, gqa_group_size))
            elif bias_heads in (1, num_kvheads):
                attn_bias = attn_bias.unsqueeze(2)
            else:
                raise Unsupported(
                    "GQA attention bias head dimension must be 1, Hkv, or Hq; "
                    f"got {bias_heads} for Hkv={num_kvheads}, Hq={num_heads}"
                )
        elif attn_bias.dim() != 5:
            raise Unsupported(
                f"GQA attention bias must have rank 2-5, got rank {attn_bias.dim()}"
            )
    elif attn_bias is not None:
        while attn_bias.dim() < 4:
            attn_bias = attn_bias.unsqueeze(0)
        if attn_bias.dim() != 4:
            raise Unsupported(
                f"MHA attention bias must have rank 2-4, got rank {attn_bias.dim()}"
            )

    masks = tuple(
        mask
        for mask in (
            causal_mask if is_causal else None,
            attn_bias,
        )
        if mask is not None
    )

    # Tiling an interleaved H axis requires map inputs/outputs to be staged in
    # HBM. Price both sides of each staging copy. Query itself is normalized
    # before the loops, but the result must return in its original layout.
    head_tile_staging_bytes = 0
    for tensor in (key, value):
        if not _axis_slice_is_dense(tuple(tensor.shape), tuple(tensor.stride()), 1):
            head_tile_staging_bytes += 2 * tensor.numel() * tensor.element_size()
    if not _axis_slice_is_dense(
        (batch_size, num_heads, max_seqlen_q, head_dim), original_query_strides, 1
    ):
        head_tile_staging_bytes += 2 * query.numel() * query.element_size()

    tiling = _select_sdpa_tiling(
        batch_size=batch_size,
        num_heads=num_heads,
        num_kvheads=num_kvheads,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
        head_dim=head_dim,
        element_size=query.dtype.itemsize,
        num_cores=config.sencores,
        lx_budget_bytes=_sdpa_lx_budget_bytes(),
        mask_shapes=tuple(tuple(mask.shape) for mask in masks),
        head_tile_staging_bytes=head_tile_staging_bytes,
    )
    # for_each_tile requires equal-sized tiles. The cost model already returns
    # an exact, stick-aligned block; retain the calculation here as a safety net
    # for configurations supplied by fallback or test overrides.
    num_kv_tiles = _num_tiles_for_max_extent(
        max_seqlen_kv,
        tiling.kv_block_size,
        tile_alignment=_SDPA_SEQUENCE_TILE_ALIGNMENT,
    )
    kv_tile_size = max_seqlen_kv // num_kv_tiles
    num_group_tiles = _sdpa_effective_group_tiles(
        tiling.num_group_tiles, tiling.num_q_tiles, num_kv_tiles
    )
    logger.debug(
        "SDPA tiling: strategy=%s reason=%s Lq=%s q_tiles=%s "
        "q_tile_size=%s Lk=%s kv_blocks=%s kv_block_size=%s "
        "batch_tiles=%s head_tiles=%s group_tiles=%s kv_blocks_per_loop_group=%s "
        "estimated_active_cores=%s estimated_load_bursts=%s "
        "estimated_hbm_bytes=%s estimated_spill_buffers=%s "
        "estimated_spill_bytes=%s score_bytes_per_core=%s "
        "estimated_live_bytes_per_core=%s lx_budget_bytes=%s",
        tiling.strategy,
        tiling.reason,
        max_seqlen_q,
        tiling.num_q_tiles,
        tiling.q_tile_size,
        max_seqlen_kv,
        tiling.num_kv_blocks,
        tiling.kv_block_size,
        tiling.num_batch_tiles,
        tiling.num_head_tiles,
        tiling.num_group_tiles,
        tiling.kv_blocks_per_loop_group,
        tiling.estimated_active_cores,
        tiling.estimated_load_bursts,
        tiling.estimated_hbm_bytes,
        tiling.estimated_spill_buffers,
        tiling.estimated_spill_bytes,
        tiling.score_bytes_per_core,
        tiling.estimated_live_bytes_per_core,
        tiling.lx_budget_bytes,
    )

    packed_key_strides = (
        max_seqlen_kv * num_kvheads * head_dim,
        head_dim,
        num_kvheads * head_dim,
        1,
    )
    rebase_unaligned_packed_key = (
        batch_size > 1
        and key.stride() == packed_key_strides
        and kv_tile_size % get_elem_in_stick(key.dtype) != 0
    )

    def mask_dims(axis, extent):
        return tuple(axis if mask.size(axis) == extent else None for mask in masks)

    def map_tiles(body, operands, dims, tile_size, out_dim):
        sliced_operand, sliced_dim = next(
            (operand, dim) for operand, dim in zip(operands, dims) if dim is not None
        )
        if sliced_operand.size(sliced_dim) == tile_size:
            _, result = body(None, operands)
            return result
        _, result = for_each_tile(
            body,
            operands,
            dims=dims,
            tile_size=tile_size,
            out_dim=out_dim,
        )
        return result

    def kv_level(q_tile, k_tile, v_tile, *mask_tiles):
        # Q is invariant across the counted Lk loop.
        q_scaled = q_tile * query_scale

        # Only a multi-block K/V scan requires online-softmax carry state.
        if num_kv_tiles == 1:
            if use_gqa:
                k_tile = k_tile.unsqueeze(2)
                v_tile = v_tile.unsqueeze(2)
            if rebase_unaligned_packed_key:
                k_tile = k_tile.contiguous()
            keys_t = k_tile.transpose(-1, -2).contiguous()
            scores = (
                torch.ops.spyre.batched_matmul(q_scaled, keys_t)
                if use_gqa
                else torch.matmul(q_scaled, keys_t)
            )
            for mask_tile in mask_tiles:
                scores = scores + mask_tile
            block_max = torch.amax(scores, dim=-1)
            exp_scores = torch.exp(scores - block_max.unsqueeze(-1)).contiguous()
            denominator = exp_scores.sum(dim=-1)
            output_tile = (
                torch.ops.spyre.batched_matmul(exp_scores, v_tile)
                if use_gqa
                else torch.matmul(exp_scores, v_tile)
            )
            return output_tile / denominator.unsqueeze(-1)

        # Keep the sparse accumulator representation used by production SDPA,
        # but size it to the current outer-loop tile.
        tile_accumulator_shape = (*q_tile.shape[:-1], 64)
        running_max_reduced = torch.full(
            tile_accumulator_shape,
            float("-inf"),
            device=q_tile.device,
            dtype=q_tile.dtype,
        )
        running_max = running_max_reduced.amax(dim=-1)
        denominator_reduced = torch.zeros(
            tile_accumulator_shape,
            device=q_tile.device,
            dtype=q_tile.dtype,
        )
        denominator = denominator_reduced.amax(dim=-1)
        output_tile = torch.zeros_like(q_tile)

        def sdpa_lk_body(carry, tiles):
            block_maximum, block_denominator, block_output = carry
            q_blk, k_blk, v_blk, *block_masks = tiles
            if use_gqa:
                k_blk = k_blk.unsqueeze(2)
                v_blk = v_blk.unsqueeze(2)

            # A packed [B*S, H, D] input viewed as [B, H, S, D] shares one
            # physical row dimension between B and S. Rebase an unaligned S
            # tile before the transpose restickify so one batch's padded tail
            # cannot read the next batch's first row.
            if rebase_unaligned_packed_key:
                k_blk = k_blk.contiguous()
            keys_T = k_blk.transpose(-1, -2).contiguous()
            scores = (
                torch.ops.spyre.batched_matmul(q_blk, keys_T)
                if use_gqa
                else torch.matmul(q_blk, keys_T)
            )
            for block_mask in block_masks:
                scores = scores + block_mask

            block_max = torch.amax(scores, dim=-1)
            # Compute the old-max correction before producing new_max. The loop
            # lowering can then update running_max in place without snapshotting
            # its old value for a later reader.
            correction = torch.exp(torch.clamp_max(block_maximum - block_max, 0.0))
            new_max = torch.maximum(block_maximum, block_max)
            exp_scores = torch.exp(scores - new_max.unsqueeze(-1))
            new_denominator = block_denominator * correction + exp_scores.sum(dim=-1)
            exp_scores_c = exp_scores.contiguous()
            weighted = (
                torch.ops.spyre.batched_matmul(exp_scores_c, v_blk)
                if use_gqa
                else torch.matmul(exp_scores_c, v_blk)
            )
            new_output = block_output * correction.unsqueeze(-1) + weighted
            return (new_max, new_denominator, new_output), None

        # The body reads the scaled Q as an operand: for_each_tile traces it
        # without Dynamo, so a closed-over tensor would not be lifted.
        kv_operands = (q_scaled, k_tile, v_tile, *mask_tiles)
        kv_dims = (None, -2, -2, *mask_dims(-1, max_seqlen_kv))
        initial = (running_max, denominator, output_tile)
        # One K/V block already returned through the stable body above.
        (_, denominator, output_tile), _ = for_each_tile(
            sdpa_lk_body,
            kv_operands,
            dims=kv_dims,
            tile_size=kv_tile_size,
            init=initial,
        )
        return output_tile / denominator.unsqueeze(-1)

    def query_level(q_tile, k_tile, v_tile, *mask_tiles):
        operands = (q_tile, k_tile, v_tile, *mask_tiles)
        dims = (-2, None, None, *mask_dims(-2, max_seqlen_q))

        def body(_, tiles):
            return None, kv_level(*tiles)

        return map_tiles(body, operands, dims, tiling.q_tile_size, -2)

    def group_level(q_tile, k_tile, v_tile, *mask_tiles):
        if not use_gqa:
            return query_level(q_tile, k_tile, v_tile, *mask_tiles)
        operands = (q_tile, k_tile, v_tile, *mask_tiles)
        dims = (2, None, None, *mask_dims(2, gqa_group_size))

        def body(_, tiles):
            return None, query_level(*tiles)

        # A G-only loop does not reduce the sequence working set: when both
        # sequence axes already fit in one tile, leave G visible to the normal
        # work-division pass and avoid paying a serial map invocation per
        # query-head group.  Nested prefill/decode plans still use the selected
        # G split whenever either Lq or Lk is tiled.
        group_tile_size = gqa_group_size // max(1, num_group_tiles)
        return map_tiles(body, operands, dims, group_tile_size, 2)

    def head_level(q_tile, k_tile, v_tile, *mask_tiles):
        head_extent = num_kvheads if use_gqa else num_heads
        head_tile_size = head_extent // max(1, tiling.num_head_tiles)
        operands = (q_tile, k_tile, v_tile, *mask_tiles)
        dims = (1, 1, 1, *mask_dims(1, head_extent))

        def body(_, tiles):
            return None, group_level(*tiles)

        return map_tiles(body, operands, dims, head_tile_size, 1)

    batch_tile_count = tiling.num_batch_tiles
    batch_tile_size = batch_size // batch_tile_count
    operands = (query, key, value, *masks)
    dims = (0, 0, 0, *mask_dims(0, batch_size))

    def batch_body(_, tiles):
        return None, head_level(*tiles)

    output = map_tiles(batch_body, operands, dims, batch_tile_size, 0)
    if use_gqa:
        output = output.flatten(1, 2)
    # The reference meta kernel for this op
    # (torch._meta_registrations.meta__scaled_dot_product_fused_attention_
    # overrideable -> alloc_with_matching_layout) declares the output layout to
    # MATCH THE QUERY's layout, not a fixed [B, S, H, D]-contiguous physical
    # layout. Inductor emits assert_size_stride against those meta strides, so the
    # decomp output must carry the same strides as ``query``. For a contiguous
    # query this is plain [B, H, S, D]-contiguous; for a transposed query
    # (physical [B, S, H, D]) it is the swapped-dim layout. Reproduce the meta's
    # dim-order permutation so both cases match exactly.
    dim_order = sorted(
        range(output.dim()), key=lambda i: original_query_strides[i], reverse=True
    )
    permuted = output.permute(dim_order).contiguous()
    inverse_permute = [dim_order.index(i) for i in range(len(dim_order))]
    output = permuted.permute(inverse_permute)
    logsumexp = torch.empty(
        (batch_size, num_heads, max_seqlen_q), dtype=torch.float32, device="spyre"
    )
    philox_seed = torch.empty((1,), dtype=torch.float16, device="spyre")
    philox_offset = torch.empty((1,), dtype=torch.float16, device="spyre")

    return (
        output,
        logsumexp,
        None,
        None,
        max_seqlen_q,
        max_seqlen_kv,
        philox_seed,
        philox_offset,
        None,
    )


@register_spyre_decompositions([torch.ops.spyre.kv_window.default])
def spyre_kv_window(
    key: torch.Tensor,
    value: torch.Tensor,
    read_start: int,
    buffer_width: int,
    num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One Q block's native-head K/V window."""
    reason = check_window_read(
        read_start=read_start,
        buffer_width=buffer_width,
        cache_capacity=key.size(2),
        num_heads=num_heads,
        num_kv_heads=key.size(1),
        key_shape=tuple(key.shape),
        value_shape=tuple(value.shape),
    )
    if reason is not None:
        raise Unsupported(f"kv_window: {reason}")

    # Preserve Hkv. Native GQA adds a unit broadcast axis at the matmul rather
    # than materializing Hq copies of each K/V window.
    k_win = key[:, :, read_start : read_start + buffer_width, :]
    v_win = value[:, :, read_start : read_start + buffer_width, :]
    return k_win, v_win


def _windowed_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor,
    causal_plan: SlidingWindowPlan | None,
    q_block: int,
    padded_seqlen_q: int,
    query_scale: float,
    num_heads: int,
) -> torch.Tensor:
    """Blocked online attention over each query block's physical KV window.

    Query blocks remain static because each one has a separately planned cache
    window. Within a block, K/V traversal is represented structurally with
    ``for_each_tile`` rather than ``spyre_hint``. Batch, head, GQA-group, and
    query work division are left to the compiler, which avoids staging a full
    cache window in an outer loop before the inner K/V slice is formed.
    Functional SSA carries match ``spyre__sdpa_overrideable``; a mutation-based
    ``copy_forced`` carry is not tile-safe when the output row spans multiple
    sticks (Gemma's head_dim=256).
    """
    num_kvheads = key.size(1)
    gqa_group_size = num_heads // num_kvheads
    use_gqa = gqa_group_size != 1

    # Keep GQA explicit as [Hkv, group], exactly as full SDPA does. K/V retain
    # Hkv and gain only a unit view axis for the broadcast-aware matmuls.
    if use_gqa:
        query = query.contiguous().unflatten(1, (num_kvheads, gqa_group_size))
        attention_mask = attention_mask.unsqueeze(2)

    # A causal square prefill has a static narrow read plan. Generic masks and
    # runtime-positioned calls scan the complete compact allocation; their
    # tensor mask is the only source of geometry.
    buffer_width = key.size(2) if causal_plan is None else causal_plan.buffer_width

    tiling = _select_swa_tiling(
        batch_size=query.size(0),
        num_heads=num_heads,
        num_kvheads=key.size(1),
        q_block=q_block,
        buffer_width=buffer_width,
        head_dim=query.size(-1),
        element_size=query.dtype.itemsize,
        num_cores=config.sencores,
        lx_budget_bytes=_sdpa_lx_budget_bytes(),
    )
    physical_buffer_width = tiling.num_kv_blocks * tiling.kv_block_size
    pad_columns = physical_buffer_width - buffer_width
    logger.debug(
        "SWA tiling: strategy=%s reason=%s q_block=%s "
        "buffer_width=%s kv_blocks=%s kv_block_size=%s "
        "head_tiles=%s work_div=%s score_bytes_per_core=%s "
        "estimated_live_bytes_per_core=%s kv_bytes_per_core=%s "
        "restick_bytes_per_core=%s restick_lx_eligible=%s "
        "estimated_dsc_executions=%s lx_budget_bytes=%s",
        tiling.strategy,
        tiling.reason,
        q_block,
        buffer_width,
        tiling.num_kv_blocks,
        tiling.kv_block_size,
        tiling.num_head_tiles,
        tiling.work_div,
        tiling.score_bytes_per_core,
        tiling.estimated_live_bytes_per_core,
        tiling.kv_bytes_per_core,
        tiling.restick_bytes_per_core,
        tiling.restick_lx_eligible,
        tiling.estimated_dsc_executions,
        tiling.lx_budget_bytes,
    )
    # Spyre stores fp16 and bf16 tensors in its 16-bit floating-point format.
    # Use values representable in that storage rather than bf16's wider range.
    storage_dtype = (
        torch.float16 if query.dtype in (torch.float16, torch.bfloat16) else query.dtype
    )
    finite_min = torch.finfo(storage_dtype).min
    positive_min = torch.finfo(storage_dtype).tiny
    out_blocks = []
    num_q_blocks = padded_seqlen_q // q_block
    for block_index in range(num_q_blocks):
        q_start = block_index * q_block
        q_end = q_start + q_block
        assert q_end - q_start == q_block, (
            f"sliding_window_attention: Q block {block_index} is "
            f"{q_end - q_start} rows, expected {q_block} -- query padding "
            "should have produced a whole number of blocks"
        )

        read_start = 0 if causal_plan is None else causal_plan.read_start(block_index)
        mask_rows = attention_mask[..., q_start:q_end, :]

        # Keep the multi-output custom reads outside the coarse-tile scope.
        # FallbackKernel/MultiOutput nodes do not carry named dimensions; putting
        # them inside the scope can pull GQA expansion and batch dependencies into
        # the wrong loop group (and, for batch > 1, leave a dangling scheduler
        # dependency after grouping).
        k_window, v_window = torch.ops.spyre.kv_window(
            key,
            value,
            read_start,
            buffer_width,
            num_heads,
        )
        mask_window = mask_rows[..., read_start : read_start + buffer_width]
        if pad_columns:
            k_window = torch.cat(
                [
                    k_window,
                    torch.zeros(
                        (*k_window.shape[:-2], pad_columns, k_window.shape[-1]),
                        device=k_window.device,
                        dtype=k_window.dtype,
                    ),
                ],
                dim=-2,
            )
            v_window = torch.cat(
                [
                    v_window,
                    torch.zeros(
                        (*v_window.shape[:-2], pad_columns, v_window.shape[-1]),
                        device=v_window.device,
                        dtype=v_window.dtype,
                    ),
                ],
                dim=-2,
            )
            mask_window = torch.cat(
                [
                    mask_window,
                    torch.full(
                        (*mask_window.shape[:-1], pad_columns),
                        float("-inf"),
                        device=mask_window.device,
                        dtype=mask_window.dtype,
                    ),
                ],
                dim=-1,
            )

        q_rows = query[..., q_start:q_end, :]

        def kv_level(q_tile, k_tile, v_tile, mask_tile):
            if use_gqa:
                k_tile = k_tile.unsqueeze(2)
                v_tile = v_tile.unsqueeze(2)

            # Q and the carry seeds are invariant across the counted K/V loop.
            # A finite maximum keeps fully masked chunks defined: their
            # exponentials and weighted contribution are exactly zero.
            q_scaled = q_tile * query_scale
            output_tile = torch.zeros_like(q_tile)
            accumulator_shape = (*q_tile.shape[:-1], STICK)
            running_max_reduced = torch.full(
                accumulator_shape,
                finite_min,
                device=query.device,
                dtype=query.dtype,
            )
            running_max = running_max_reduced.amax(dim=-1)
            denominator_reduced = torch.zeros(
                accumulator_shape,
                device=query.device,
                dtype=query.dtype,
            )
            denominator = denominator_reduced.amax(dim=-1)

            def swa_kv_body(carry, tiles):
                running_max, denominator, output = carry
                q_blk, k_blk, v_blk, mask_blk = tiles
                # Match full SDPA: the scan walks K in cache order and
                # materializes only the bounded, transposed tile required by
                # the score matmul.
                keys_t = k_blk.transpose(-1, -2).contiguous()
                scores = (
                    torch.ops.spyre.batched_matmul(q_blk, keys_t)
                    if use_gqa
                    else torch.matmul(q_blk, keys_t)
                )
                scores = scores + mask_blk

                # Clamp before reducing so fully masked chunks do not form
                # ``-inf - -inf`` in the online-softmax recurrence.
                block_max = torch.amax(torch.clamp_min(scores, finite_min), dim=-1)
                # Form the old-max correction first. The loop lowering can then
                # update running_max without a carry snapshot.
                correction = torch.exp(torch.clamp_max(running_max - block_max, 0.0))
                new_max = torch.maximum(running_max, block_max)
                exp_scores = torch.exp(scores - new_max.unsqueeze(-1))
                new_denominator = denominator * correction + exp_scores.sum(dim=-1)
                exp_scores = exp_scores.contiguous()
                weighted = (
                    torch.ops.spyre.batched_matmul(exp_scores, v_blk)
                    if use_gqa
                    else torch.matmul(exp_scores, v_blk)
                )
                new_output = output * correction.unsqueeze(-1) + weighted
                return (new_max, new_denominator, new_output), None

            # The body reads the scaled Q as an operand: for_each_tile traces it
            # without Dynamo, so a closed-over tensor would not be lifted.
            kv_operands = (q_scaled, k_tile, v_tile, mask_tile)
            initial = (running_max, denominator, output_tile)
            if tiling.num_kv_blocks == 1:
                (_, denominator, output_tile), _ = swa_kv_body(initial, kv_operands)
            else:
                (_, denominator, output_tile), _ = for_each_tile(
                    swa_kv_body,
                    kv_operands,
                    dims=(None, -2, -2, -1),
                    tile_size=tiling.kv_block_size,
                    init=initial,
                )
            safe_denominator = torch.clamp_min(denominator, positive_min)
            return output_tile / safe_denominator.unsqueeze(-1)

        out_blocks.append(kv_level(q_rows, k_window, v_window, mask_window))

    output = torch.cat(out_blocks, dim=-2)
    return output.flatten(1, 2) if use_gqa else output


@register_spyre_decompositions([torch.ops.spyre.sliding_window_attention.default])
def spyre_sliding_window_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor,
    window_size: int,
    is_causal: bool,
    scale: float | None = None,
) -> torch.Tensor:
    """Sliding-window attention with all runtime geometry in a tensor mask.

    Strictly causal square prefill uses static per-block KV windows. Generic
    masks and every other shape read the complete cache allocation in bounded
    chunks, so changing mask contents never changes the graph. A ragged query
    length is padded up rather than refused. In particular, decode with a
    runtime mask scales with the physical cache width, not only
    ``window_size``. Callers should therefore keep decode caches compact (about
    one window plus query-block staggering); a full-length cache remains
    correct but intentionally receives no hidden position-dependent fast path.
    """
    num_heads = query.size(1)
    head_dim = query.size(3)
    batch_size = query.size(0)
    seqlen_q = query.size(2)
    cache_capacity = key.size(2)
    num_kvheads = key.size(1)

    if scale is not None and scale < 0:
        # math.sqrt would otherwise raise a bare ValueError.
        raise Unsupported(
            f"sliding_window_attention: scale={scale} must be non-negative"
        )
    if window_size <= 0:
        raise Unsupported(
            f"sliding_window_attention: window_size={window_size} must be positive"
        )
    if seqlen_q <= 0 or cache_capacity <= 0:
        raise Unsupported(
            "sliding_window_attention: query and cache lengths must be positive, "
            f"got seqlen_q={seqlen_q}, cache_capacity={cache_capacity}"
        )
    if seqlen_q > cache_capacity:
        raise Unsupported(
            f"sliding_window_attention: seqlen_q={seqlen_q} exceeds "
            f"cache_capacity={cache_capacity}"
        )
    if cache_capacity % STICK != 0:
        raise Unsupported(
            f"sliding_window_attention: cache_capacity={cache_capacity} must be a "
            f"multiple of {STICK}"
        )
    if num_kvheads <= 0 or num_heads % num_kvheads != 0:
        raise Unsupported(
            "sliding_window_attention: query heads must be a whole multiple "
            f"of KV heads, got Hq={num_heads}, Hkv={num_kvheads}"
        )

    expected_mask_shape = (batch_size, 1, seqlen_q, cache_capacity)
    if tuple(attention_mask.shape) != expected_mask_shape:
        raise Unsupported(
            "sliding_window_attention: attention_mask shape "
            f"{tuple(attention_mask.shape)} must be {expected_mask_shape}"
        )
    if attention_mask.dtype != query.dtype:
        raise Unsupported(
            "sliding_window_attention: attention_mask dtype "
            f"{attention_mask.dtype} must match query dtype {query.dtype}"
        )
    if attention_mask.device != query.device:
        raise Unsupported(
            "sliding_window_attention: attention_mask device "
            f"{attention_mask.device} must match query device {query.device}"
        )

    query_scale = scale
    if query_scale is None:
        query_scale = 1.0 / math.sqrt(head_dim)

    # Pad at the front so real rows keep their relative order. Synthetic rows
    # receive an all-zero mask and are sliced from the result; this guarantees a
    # finite softmax without imposing semantics on discarded outputs.
    has_narrow_static_plan = (
        is_causal and seqlen_q == cache_capacity and window_size < cache_capacity
    )
    q_block, padded_seqlen_q = query_blocking(
        seqlen_q,
        max_query_block=(STICK if has_narrow_static_plan else MAX_QUERY_BLOCK),
    )
    pad_rows = padded_seqlen_q - seqlen_q

    # Only a strictly causal square prefill has position and its upper bound
    # fully determined by tensor shapes. A generic mask can allow future keys,
    # while non-square calls can carry a changing query origin in mask values;
    # both must scan the complete allocation. A compact decode cache keeps that
    # bounded by the configured window.
    causal_plan = None
    if is_causal and seqlen_q == cache_capacity:
        causal_plan = plan_sliding_window(
            padded_seqlen_q,
            cache_capacity,
            window_size,
            is_causal=True,
            q_block=q_block,
            cache_capacity=cache_capacity,
        )
        if causal_plan is None:
            # Never None when the plan is valid, but the type says otherwise.
            reason = (
                rejection_reason(
                    padded_seqlen_q,
                    cache_capacity,
                    window_size,
                    True,
                    q_block,
                    cache_capacity,
                )
                or "the window placement cannot express this shape"
            )
            raise Unsupported(f"sliding_window_attention: {reason}")
    if pad_rows:
        query = torch.cat(
            [
                torch.zeros(
                    (batch_size, num_heads, pad_rows, head_dim),
                    device=query.device,
                    dtype=query.dtype,
                ),
                query,
            ],
            dim=2,
        )
        attention_mask = torch.cat(
            [
                torch.zeros(
                    (batch_size, 1, pad_rows, cache_capacity),
                    device=attention_mask.device,
                    dtype=attention_mask.dtype,
                ),
                attention_mask,
            ],
            dim=2,
        )

    output = _windowed_attention(
        query,
        key,
        value,
        attention_mask,
        causal_plan,
        q_block,
        padded_seqlen_q,
        query_scale,
        num_heads,
    )
    return output[:, :, pad_rows:, :] if pad_rows else output


@register_spyre_decompositions([torch.ops.spyre.linear_attention.default])
def spyre_linear_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    is_causal: bool = True,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunkwise linear attention built from matmuls Spyre already lowers.

    The sequence is padded at its end to a whole number of chunks, each chunk
    is processed with the intra-chunk masked matmul plus a read of the carried
    state, and the padding is sliced off the output. See ``linear_attention.py``
    for the algorithm and why end-padding leaves the output and final state
    exact. The chunk loop is a ``for_each_tile`` loop with the state as its
    carry, so the traced graph does not grow with the number of chunks. A
    single-token call (``L == 1``) skips the loop and the mask: one state update
    plus one matmul.
    """
    reason = check_linear_attention(query, key, value, initial_state, chunk_size, scale)
    if reason is not None:
        raise Unsupported(f"linear_attention: {reason}")

    seqlen = query.size(2)
    if seqlen == 1:
        # Single-token decode: no chunk loop and no mask.
        return single_token_linear_attention(
            query,
            key,
            value,
            initial_state=initial_state,
            scale=default_scale(query.size(-1)) if scale is None else scale,
        )

    pad_rows = padded_sequence_length(seqlen, chunk_size) - seqlen
    query = pad_sequence_end(query, pad_rows)
    key = pad_sequence_end(key, pad_rows)
    value = pad_sequence_end(value, pad_rows)

    # The [C, C] lower-triangular mask is the one ``tril`` builds, from the
    # cached device ramp, as 0/1 values for the multiply. A non-causal call reads
    # one shared state and needs no mask.
    intra_mask = (
        _build_mask(
            chunk_size, chunk_size, 0, operator.le, query.dtype, query.device
        ).to(query.dtype)
        if is_causal
        else None
    )
    output, state = chunkwise_linear_attention(
        query,
        key,
        value,
        chunk_size=chunk_size,
        intra_mask=intra_mask,
        initial_state=initial_state,
        scale=default_scale(query.size(-1)) if scale is None else scale,
        is_causal=is_causal,
    )
    if pad_rows:
        # Slicing leaves a view with the padded row stride; the op's fake
        # advertises a contiguous [B, H, L, Dv] output, so materialize it.
        output = output[:, :, :seqlen, :].contiguous()
    return output, state


def _mla_prefer_absorbed(
    *,
    seqlen_q: int,
    seqlen_kv: int,
    nope_dim: int,
    rope_dim: int,
    latent_rank: int,
    value_dim: int,
) -> bool:
    """Choose MLA's execution path from the two multiply counts.

    Both paths compute the same scores; they differ in where the key and value
    up-projections are applied. Counting multiply-accumulates per head and per
    batch element (both scale with ``B * H``, so they cancel):

    * absorbed -- fold ``w_uk`` into the query once, score against the latent
      cache, accumulate in latent space, project the result with ``w_uv``::

          Lq * (Dn * R + R * Dv + Lk * (2R + Dr))

    * materialized -- project every cached token into per-head keys and values,
      then run ordinary attention::

          Lk * R * (Dn + Dv) + Lq * Lk * (Dn + Dr + Dv)

    The absorbed path pays ``2R + Dr`` per (query, key) pair instead of
    ``Dn + Dr + Dv`` -- about three times more for DeepSeek-V3's dimensions --
    and in exchange never touches ``Lk * R * (Dn + Dv)``. Solving for the
    crossover at those dimensions (R=512, Dn=Dv=128, Dr=64) puts it near 170
    query rows, approached from below as the context grows: decode and short
    chunks absorb, full prefill materializes.

    Memory does not enter the comparison because neither path holds a
    cache-length per-head tensor: the materialized path projects one K/V tile
    at a time inside the counted loop, so its working set is the tile.
    """
    absorbed_work = seqlen_q * (
        nope_dim * latent_rank
        + latent_rank * value_dim
        + seqlen_kv * (2 * latent_rank + rope_dim)
    )
    materialized_work = seqlen_kv * latent_rank * (nope_dim + value_dim) + (
        seqlen_q * seqlen_kv * (nope_dim + rope_dim + value_dim)
    )
    return absorbed_work <= materialized_work


def _mla_attend(
    q_main: torch.Tensor,
    q_pe: torch.Tensor,
    kv_latent: torch.Tensor,
    k_pe: torch.Tensor,
    masks: tuple[torch.Tensor, ...],
    *,
    projections: tuple[torch.Tensor, torch.Tensor] | None,
    query_scale: float,
    kv_block_size: int,
    num_kv_blocks: int,
    accumulator_dim: int,
) -> torch.Tensor:
    """Blocked online-softmax attention over a head-shared latent K/V cache.

    ``q_main`` is ``[B, H, Lq, Dm]`` -- the absorbed query (``Dm = R``) or
    ``q_nope`` (``Dm = Dn``). ``kv_latent`` ``[B, 1, Lk, R]`` and ``k_pe``
    ``[B, 1, Lk, Dr]`` carry a unit head axis and broadcast across query heads
    in the native batched matmuls, exactly as SDPA's GQA path broadcasts K/V
    across a query-head group. Here the group is every head, because an MLA
    cache has exactly one.

    ``projections`` is ``(w_uk, w_uv)`` shaped ``[1, H, Dn, R]`` and
    ``[1, H, R, Dv]``, which project the current K/V tile to per-head keys and
    values inside the loop. ``None`` leaves the latent cache to be scored and
    accumulated directly, which is the absorbed path. ``w_uk`` multiplies the
    *transposed* tile, so the materialized path reuses the one shared
    transpose rather than restickifying a per-head key.

    Every tensor the body reads is an operand, including the scaled queries
    and these weights. ``for_each_tile`` reached from a decomposition traces
    through make_fx rather than Dynamo, which does not lift closures: a
    closed-over tensor is baked into the subgraph as a constant and
    ``_check_combine_graph`` rejects it. Only the invariant/tiled split is
    carried in the closure, as a bool.

    The scores are the sum of two matmuls, ``q_main @ keys_T`` and
    ``q_pe @ k_pe_T``, rather than one matmul over concatenated rows: the
    roped half is head-shared in both paths, and concatenating it onto a
    per-head key would expand it ``H`` times.
    """
    # Spyre stores fp16 and bf16 tensors in its 16-bit floating-point format.
    # Use values representable in that storage rather than bf16's wider range.
    storage_dtype = (
        torch.float16
        if q_main.dtype in (torch.float16, torch.bfloat16)
        else q_main.dtype
    )
    finite_min = torch.finfo(storage_dtype).min
    positive_min = torch.finfo(storage_dtype).tiny

    # Q and the carry seeds are invariant across the counted K/V loop. A finite
    # maximum keeps fully masked blocks defined: their exponentials and
    # weighted contribution are exactly zero.
    q_main_scaled = q_main * query_scale
    q_pe_scaled = q_pe * query_scale
    accumulator_shape = (*q_main.shape[:-1], STICK)
    running_max_reduced = torch.full(
        accumulator_shape,
        finite_min,
        device=q_main.device,
        dtype=q_main.dtype,
    )
    running_max = running_max_reduced.amax(dim=-1)
    denominator_reduced = torch.zeros(
        accumulator_shape,
        device=q_main.device,
        dtype=q_main.dtype,
    )
    denominator = denominator_reduced.amax(dim=-1)
    output = torch.zeros(
        (*q_main.shape[:-1], accumulator_dim),
        device=q_main.device,
        dtype=q_main.dtype,
    )

    materialize = projections is not None
    weights = () if projections is None else projections

    def mla_kv_body(carry, tiles):
        running_max, denominator, output = carry
        if materialize:
            (
                q_main_blk,
                q_pe_blk,
                latent_blk,
                pe_blk,
                w_uk_blk,
                w_uv_blk,
                *mask_blocks,
            ) = tiles
        else:
            q_main_blk, q_pe_blk, latent_blk, pe_blk, *mask_blocks = tiles
            w_uk_blk = w_uv_blk = None

        # One transpose per block, shared by every head. In the materialized
        # path w_uk left-multiplies it, which produces the per-head key already
        # transposed for the score matmul.
        latent_t = latent_blk.transpose(-1, -2).contiguous()
        keys_t = (
            latent_t
            if w_uk_blk is None
            else torch.ops.spyre.batched_matmul(w_uk_blk, latent_t)
        )
        pe_t = pe_blk.transpose(-1, -2).contiguous()
        scores = torch.ops.spyre.batched_matmul(q_main_blk, keys_t)
        scores = scores + torch.ops.spyre.batched_matmul(q_pe_blk, pe_t)
        for mask_blk in mask_blocks:
            scores = scores + mask_blk

        # Clamp before reducing so fully masked blocks do not form
        # ``-inf - -inf`` in the online-softmax recurrence.
        block_max = torch.amax(torch.clamp_min(scores, finite_min), dim=-1)
        # Form the old-max correction first. The loop lowering can then update
        # running_max without a carry snapshot.
        correction = torch.exp(torch.clamp_max(running_max - block_max, 0.0))
        new_max = torch.maximum(running_max, block_max)
        exp_scores = torch.exp(scores - new_max.unsqueeze(-1))
        new_denominator = denominator * correction + exp_scores.sum(dim=-1)
        exp_scores = exp_scores.contiguous()
        values = (
            latent_blk
            if w_uv_blk is None
            else torch.ops.spyre.batched_matmul(latent_blk, w_uv_blk)
        )
        weighted = torch.ops.spyre.batched_matmul(exp_scores, values)
        new_output = output * correction.unsqueeze(-1) + weighted
        return (new_max, new_denominator, new_output), None

    padded_seqlen_kv = kv_latent.size(-2)
    mask_dims = tuple(
        -1 if mask.size(-1) == padded_seqlen_kv else None for mask in masks
    )
    operands = (q_main_scaled, q_pe_scaled, kv_latent, k_pe, *weights, *masks)
    dims = (None, None, -2, -2, *(None,) * len(weights), *mask_dims)
    initial = (running_max, denominator, output)
    if num_kv_blocks == 1:
        # The same unpacking as the loop, so the two branches cannot drift.
        (_, denominator, output), _ = mla_kv_body(initial, operands)
    else:
        (_, denominator, output), _ = for_each_tile(
            mla_kv_body,
            operands,
            dims=dims,
            tile_size=kv_block_size,
            init=initial,
        )
    # A row its mask excludes entirely has a zero denominator. Clamping yields
    # zeros for that row instead of a NaN that would spread through the rest of
    # the layer.
    safe_denominator = torch.clamp_min(denominator, positive_min)
    return output / safe_denominator.unsqueeze(-1)


def _mla_validate(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_latent: torch.Tensor,
    k_pe: torch.Tensor,
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scale: float | None,
) -> None:
    """Reject malformed calls at the public decomposition boundary."""
    if q_nope.dim() != 4 or q_pe.dim() != 4:
        raise Unsupported(
            "multi_latent_attention: q_nope and q_pe must be rank 4 "
            f"[B, H, Lq, D], got {q_nope.dim()} and {q_pe.dim()}"
        )
    if kv_latent.dim() != 3 or k_pe.dim() != 3:
        raise Unsupported(
            "multi_latent_attention: kv_latent and k_pe must be rank 3 "
            f"[B, Lk, D], got {kv_latent.dim()} and {k_pe.dim()}"
        )
    if w_uk.dim() != 3 or w_uv.dim() != 3:
        raise Unsupported(
            "multi_latent_attention: w_uk and w_uv must be rank 3 [H, D, R], "
            f"got {w_uk.dim()} and {w_uv.dim()}"
        )

    batch_size, num_heads, seqlen_q, nope_dim = q_nope.shape
    seqlen_kv = kv_latent.size(1)
    latent_rank = kv_latent.size(2)
    rope_dim = q_pe.size(3)

    if q_pe.shape[:3] != q_nope.shape[:3]:
        raise Unsupported(
            "multi_latent_attention: q_pe must agree with q_nope on batch, "
            f"heads and query length, got {tuple(q_pe.shape[:3])} and "
            f"{tuple(q_nope.shape[:3])}"
        )
    if kv_latent.size(0) != batch_size or k_pe.size(0) != batch_size:
        raise Unsupported(
            "multi_latent_attention: latent cache batch "
            f"{(kv_latent.size(0), k_pe.size(0))} must match query batch "
            f"{batch_size}"
        )
    if k_pe.size(1) != seqlen_kv:
        raise Unsupported(
            f"multi_latent_attention: k_pe length {k_pe.size(1)} must match "
            f"kv_latent length {seqlen_kv}"
        )
    if k_pe.size(2) != rope_dim:
        raise Unsupported(
            f"multi_latent_attention: k_pe head dim {k_pe.size(2)} must match "
            f"q_pe head dim {rope_dim}"
        )
    if w_uk.size(0) != num_heads or w_uv.size(0) != num_heads:
        raise Unsupported(
            "multi_latent_attention: up-projection weights must carry one "
            f"block per query head, got {(w_uk.size(0), w_uv.size(0))} for "
            f"H={num_heads}"
        )
    if w_uk.size(1) != nope_dim:
        raise Unsupported(
            f"multi_latent_attention: w_uk must be [H, {nope_dim}, R] to match "
            f"q_nope, got {tuple(w_uk.shape)}"
        )
    if w_uk.size(2) != latent_rank or w_uv.size(2) != latent_rank:
        raise Unsupported(
            "multi_latent_attention: up-projection weights must map from the "
            f"latent rank {latent_rank}, got {(w_uk.size(2), w_uv.size(2))}"
        )
    if seqlen_q <= 0 or seqlen_kv <= 0:
        raise Unsupported(
            "multi_latent_attention: query and cache lengths must be "
            f"positive, got seqlen_q={seqlen_q}, seqlen_kv={seqlen_kv}"
        )

    tensors = (q_nope, q_pe, kv_latent, k_pe, w_uk, w_uv)
    if any(tensor.dtype != q_nope.dtype for tensor in tensors):
        raise Unsupported(
            "multi_latent_attention: all inputs must share one dtype, got "
            f"{tuple(str(tensor.dtype) for tensor in tensors)}"
        )
    if any(tensor.device != q_nope.device for tensor in tensors):
        raise Unsupported(
            "multi_latent_attention: all inputs must share one device, got "
            f"{tuple(str(tensor.device) for tensor in tensors)}"
        )

    if attention_mask is not None:
        broadcasts = (
            attention_mask.dim() == 4
            and attention_mask.size(0) in (1, batch_size)
            and attention_mask.size(1) in (1, num_heads)
            and attention_mask.size(2) == seqlen_q
            and attention_mask.size(3) == seqlen_kv
        )
        if not broadcasts:
            raise Unsupported(
                "multi_latent_attention: attention_mask shape "
                f"{tuple(attention_mask.shape)} must broadcast to "
                f"{(batch_size, 1, seqlen_q, seqlen_kv)}"
            )
        if attention_mask.dtype != q_nope.dtype:
            raise Unsupported(
                f"multi_latent_attention: attention_mask dtype "
                f"{attention_mask.dtype} must match query dtype {q_nope.dtype}"
            )
        if attention_mask.device != q_nope.device:
            raise Unsupported(
                f"multi_latent_attention: attention_mask device "
                f"{attention_mask.device} must match query device "
                f"{q_nope.device}"
            )

    if scale is not None and scale < 0:
        # math.sqrt would otherwise raise a bare ValueError.
        raise Unsupported(f"multi_latent_attention: scale={scale} must be non-negative")


@register_spyre_decompositions([torch.ops.spyre.multi_latent_attention.default])
def spyre_multi_latent_attention(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_latent: torch.Tensor,
    k_pe: torch.Tensor,
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    scale: float | None = None,
    absorbed: bool | None = None,
) -> torch.Tensor:
    """Multi-head latent attention over a head-shared compressed KV cache.

    The two execution paths differ only in where the key and value
    up-projections are applied -- to the query once (absorbed) or to each K/V
    tile inside the counted loop (materialized). Everything else, including
    the online-softmax recurrence and the head-shared roped key, is common.
    See ``spyre::multi_latent_attention`` for the argument contract and
    ``_mla_prefer_absorbed`` for the dispatch.
    """
    _mla_validate(q_nope, q_pe, kv_latent, k_pe, w_uk, w_uv, attention_mask, scale)

    batch_size, num_heads, seqlen_q, nope_dim = q_nope.shape
    seqlen_kv, latent_rank = kv_latent.shape[1:]
    rope_dim = q_pe.size(3)
    value_dim = w_uv.size(1)

    query_scale = scale
    if query_scale is None:
        # The unabsorbed QK width, in both paths: the absorbed query is a
        # reparameterization of the same scores, not a wider head.
        query_scale = 1.0 / math.sqrt(nope_dim + rope_dim)

    use_absorbed = absorbed
    if use_absorbed is None:
        use_absorbed = _mla_prefer_absorbed(
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            latent_rank=latent_rank,
            value_dim=value_dim,
        )

    main_dim = latent_rank if use_absorbed else nope_dim
    accumulator_dim = latent_rank if use_absorbed else value_dim
    # One KV head, every query head in its group: the extreme of SDPA's GQA
    # case. The score and accumulator rows differ in width here, so the live-
    # set estimate takes the wider of the two.
    tiling = _select_swa_tiling(
        batch_size=batch_size,
        num_heads=num_heads,
        num_kvheads=1,
        q_block=seqlen_q,
        buffer_width=seqlen_kv,
        head_dim=max(main_dim + rope_dim, accumulator_dim),
        element_size=q_nope.dtype.itemsize,
        num_cores=config.sencores,
        lx_budget_bytes=_sdpa_lx_budget_bytes(),
    )
    padded_seqlen_kv = tiling.num_kv_blocks * tiling.kv_block_size
    pad_columns = padded_seqlen_kv - seqlen_kv
    logger.debug(
        "MLA tiling: path=%s strategy=%s reason=%s B=%s H=%s Lq=%s Lk=%s "
        "latent_rank=%s nope_dim=%s rope_dim=%s value_dim=%s "
        "kv_blocks=%s kv_block_size=%s pad_columns=%s "
        "score_bytes_per_core=%s estimated_live_bytes_per_core=%s "
        "lx_budget_bytes=%s",
        "absorbed" if use_absorbed else "materialized",
        tiling.strategy,
        tiling.reason,
        batch_size,
        num_heads,
        seqlen_q,
        seqlen_kv,
        latent_rank,
        nope_dim,
        rope_dim,
        value_dim,
        tiling.num_kv_blocks,
        tiling.kv_block_size,
        pad_columns,
        tiling.score_bytes_per_core,
        tiling.estimated_live_bytes_per_core,
        tiling.lx_budget_bytes,
    )

    # The causal band is positional, so it is built at the logical cache width
    # and only then padded: a band built at the padded width would hand later
    # queries the synthetic columns as attendable keys.
    masks = []
    if is_causal:
        masks.append(
            torch.ops.spyre.causal_mask(
                seqlen_q, seqlen_kv, q_nope.dtype, q_nope.device
            )
        )
    if attention_mask is not None:
        masks.append(attention_mask)

    if pad_columns:
        pad_shape = (batch_size, pad_columns)
        kv_latent = torch.cat(
            [
                kv_latent,
                torch.zeros(
                    (*pad_shape, latent_rank),
                    device=kv_latent.device,
                    dtype=kv_latent.dtype,
                ),
            ],
            dim=1,
        )
        k_pe = torch.cat(
            [
                k_pe,
                torch.zeros(
                    (*pad_shape, rope_dim), device=k_pe.device, dtype=k_pe.dtype
                ),
            ],
            dim=1,
        )
        if masks:
            masks = [
                torch.cat(
                    [
                        mask,
                        torch.full(
                            (*mask.shape[:-1], pad_columns),
                            float("-inf"),
                            device=mask.device,
                            dtype=mask.dtype,
                        ),
                    ],
                    dim=-1,
                )
                for mask in masks
            ]
        else:
            # Nothing else excludes the synthetic columns. Their latent rows
            # are zero, so they score zero rather than -inf, and a softmax
            # that counts them scales every output down by the weight they
            # take. One broadcast row over Lq, B and H is the cheapest mask
            # that can say so; when a real mask exists it carries the -inf
            # instead, and the loop pays one add either way.
            keep = torch.zeros(
                (1, 1, 1, seqlen_kv), device=q_nope.device, dtype=q_nope.dtype
            )
            drop = torch.full(
                (1, 1, 1, pad_columns),
                float("-inf"),
                device=q_nope.device,
                dtype=q_nope.dtype,
            )
            masks = [torch.cat([keep, drop], dim=-1)]

    # A unit head axis, broadcast across every query head at the matmuls.
    kv_latent = kv_latent.unsqueeze(1)
    k_pe = k_pe.unsqueeze(1)

    # Attention routinely receives logical [B, H, Lq, D] queries backed by
    # physical [B, Lq, H, D] storage. A projection result can be logically
    # contiguous while retaining a noncanonical Spyre device layout, so
    # ``contiguous()`` is not sufficient to materialize the normalization that
    # WhileLoop.create would otherwise synthesize; full SDPA's broadcasting
    # path clones for the same reason. The copies are query-sized and bounded.
    # Do not do this to the latent cache: those copies scale with context
    # length, so the compiler streams their bounded tiles instead.
    q_pe = q_pe.clone(memory_format=torch.contiguous_format)
    q_nope = q_nope.clone(memory_format=torch.contiguous_format)

    if use_absorbed:
        # q_nope @ k_nope.T == q_nope @ w_uk[h] @ kv_latent.T. Associating left
        # moves the only per-head work out of the K/V loop entirely.
        q_main = torch.ops.spyre.batched_matmul(q_nope, w_uk.unsqueeze(0))
        projections = None
    else:
        q_main = q_nope
        projections = (
            w_uk.unsqueeze(0),
            w_uv.transpose(-1, -2).contiguous().unsqueeze(0),
        )

    output = _mla_attend(
        q_main,
        q_pe,
        kv_latent,
        k_pe,
        tuple(masks),
        projections=projections,
        query_scale=query_scale,
        kv_block_size=tiling.kv_block_size,
        num_kv_blocks=tiling.num_kv_blocks,
        accumulator_dim=accumulator_dim,
    )

    if use_absorbed:
        # Normalization is linear, so dividing by the softmax denominator
        # before this projection is the same as dividing after it.
        output = torch.ops.spyre.batched_matmul(
            output.contiguous(), w_uv.transpose(-1, -2).contiguous().unsqueeze(0)
        )
    return output


@register_spyre_decompositions([torch.ops.aten.max.default])
def spyre_max_default_decomp(input):
    """torch.max(input) over every element, as amax."""
    return torch.ops.aten.amax(input)


@register_spyre_decompositions([torch.ops.aten.min.default])
def spyre_min_default_decomp(input):
    """torch.min(input) over every element, as amin."""
    return torch.ops.aten.amin(input)


@register_spyre_decompositions([torch.ops.aten.max.dim])
def spyre_max_dim_decomp(input, dim, keepdim=False):
    """
    Decompose torch.max(input, dim) with conditional handling for bool.
    For bool: convert to float16, perform max, convert back (bool stored as fp16 on Spyre).
    For other dtypes: amax + argmax.
    """
    if input.dtype == torch.bool:
        # Reinterpret bool as float (fp16 or fp32) using prims.convert_element_type (zero-copy identity op)
        float_dtype = _get_float_dtype_for_bool()
        input_float = torch.ops.prims.convert_element_type(input, float_dtype)
        values_float = torch.ops.aten.amax(input_float, dim=dim, keepdim=keepdim)
        indices = torch.ops.aten.argmax(input_float, dim=dim, keepdim=keepdim)
        values = torch.ops.prims.convert_element_type(values_float, torch.bool)
        return torch.return_types.max((values, indices))
    else:
        values = torch.ops.aten.amax(input, dim=dim, keepdim=keepdim)
        indices = torch.ops.aten.argmax(input, dim=dim, keepdim=keepdim)
        return torch.return_types.max((values, indices))


# A dim longer than this is ranked in this many interleaved chunks: element v
# is (l, c) with v = l * chunks + c.
_ARG_REDUCE_CHUNKS = 1024


def _nan_first_key(x: torch.Tensor, largest: bool) -> torch.Tensor:
    """x, or -x for the smallest, with every NaN written as a positive NaN.

    The device topk ranks a positive NaN first, but the float32 one ranks a NaN
    with the sign bit set last of all, so it would lose to every number. NaNs
    made on the device, and float("nan"), are positive, but a host-made one (x86
    0/0 and inf - inf give one) keeps its sign bit through the copy in, and the
    topk has no room to check for it. Making it positive takes three passes over
    x, as abs, <= and where are each an op of their own; a cheaper test misses it
    on the device, where -nan <= inf holds. abs(x) <= inf is false only for a NaN,
    of either sign; negating a NaN on the device flips its sign bit, so -x is
    written back the same way.
    """
    if largest:
        key = x
    else:
        key = -x
    return torch.where(x.abs() <= float("inf"), key, float("nan"))


def _rank_key(x: torch.Tensor, largest: bool, nan_first: bool = True) -> torch.Tensor:
    """What a k=1 topk ranks for the largest (or smallest) element of ``x``.

    The float16/bfloat16 (DLFloat16) topk ranks every NaN first whatever its
    sign, equal ones lowest index first, so x or -x serves as it is; float32
    needs every NaN made positive, unless ``nan_first`` is off.
    """
    if x.dtype != torch.float32 or not nan_first:
        if largest:
            return x
        else:
            return -x
    return _nan_first_key(x, largest)


def _key_for_upcast(x: torch.Tensor, largest: bool, nan_first: bool) -> torch.Tensor:
    """The rank key of a float16/bfloat16 ``x``, formed before its float32 upcast.

    The key ranks as the largest: -x for the smallest, and with ``nan_first``
    every NaN written as positive, which the upcast keeps. It is formed in the
    input dtype because an op on the upcast read through a view returns its
    elements in staggered order (#6686), which moves the key by up to a stick
    pair; the topk is then the only op that reads the upcast.
    """
    if nan_first:
        return _nan_first_key(x, largest)
    if largest:
        return x
    return -x


def _chunk_topk_hint(
    shape: Sequence[int], scanned_dim: int, dtype: torch.dtype
) -> dict[str, Any]:
    """spyre_hint arguments that split a chunk topk over the cores.

    ``shape`` is the chunk view: the topk scans the dim at ``scanned_dim``, and
    its chunks follow it. The planner prices a topk whose scanned dim is off the
    stick the same on any number of cores and so gives it too few (#6753), so the
    split is given as a hint: the chunks take the cores first, then the other
    dims, innermost first, and the scanned dim is never split.

    The decomposition cannot see which dim the layout puts on the stick, so a
    dim is split k ways only if its size is a multiple of k sticks, a split that
    is legal whether or not the dim holds the stick.

    A user's own ``work_div`` hint around the argmax merges with this one by dim
    name (``_work_div_hint_by_name``), a later hint winning only for a name both
    give; the names here (``_arg_reduce_d{i}``) do not collide with a user's.
    """
    elems_per_stick = _STICK_BYTES // dtype.itemsize
    names = [f"_arg_reduce_d{i}" for i in range(len(shape))]
    chunk_dim = scanned_dim + 1
    others = [
        d for d in reversed(range(len(shape))) if d not in (scanned_dim, chunk_dim)
    ]
    work_div = {}
    free = config.sencores
    for d in [chunk_dim, *others]:
        sticks, rest = divmod(shape[d], elems_per_stick)
        if rest:
            split = 1
        else:
            split = math.gcd(sticks, free)
        work_div[names[d]] = split
        free //= split
    return {"named_dims": names, "work_div": work_div}


def _first_max_index_of_chunk_view(
    xv: torch.Tensor,
    dim: int,
    largest: bool,
    nan_first: bool = True,
    hint_dtype: Optional[torch.dtype] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rank a chunk view [..., length, chunks, ...] (``length`` at ``dim``) whole.

    Returns the index l * chunks + c of its first largest (or smallest) element
    in float32, in the shape of ``xv`` reduced over ``dim`` and ``dim + 1`` with
    one size-1 dim left, and the best key and NaN count the tail of a chunked
    dim is compared against. l and c come from topks in the input dtype, so a
    float16/bfloat16 view needs ``length`` and ``chunks`` of at most 1024.
    ``hint_dtype`` sets the stick width the core split falls on, for a float32
    view upcast from float16/bfloat16, whose staggered sticks hold 64 elements.
    """
    length, chunks = xv.shape[dim], xv.shape[dim + 1]
    view = list(xv.shape)

    # TODO(#6753): drop the hint once the planner splits the topk itself.
    with spyre_hint(**_chunk_topk_hint(view, dim, hint_dtype or xv.dtype)):
        # Keyed on the chunk view: a pointwise op over the whole long dim exceeds
        # the LX relayout planner's proof limit.
        xc = _rank_key(xv, largest, nan_first)
        local = torch.ops.spyre.topkindex(xc, 1, dim)
        best = torch.ops.spyre.topkvalue(xc, 1, dim)

    local, best = local.squeeze(dim), best.squeeze(dim)
    is_nan = ~(best.abs() <= float("inf"))
    nan_count = torch.amax(is_nan.to(best.dtype), dim=dim, keepdim=True)
    has_nan = nan_count > 0
    top = torch.amax(best, dim=dim, keepdim=True)

    match = torch.where(has_nan, is_nan, best == top)
    matched_l = torch.where(match, local, float(length))
    l_min = torch.amin(matched_l, dim=dim, keepdim=True)
    # topk returns the lowest index among equal values, so the first chunk at
    # the smallest l is the index of the largest -l.
    c_min = torch.ops.spyre.topkindex(-matched_l, 1, dim)
    # In float32 a row of -inf matches no chunk (best == top fails), which
    # leaves l_min at length; such a row gives index 0.
    no_match = l_min >= length
    l_min = torch.where(no_match, 0.0, l_min)
    c_min = torch.where(no_match, 0.0, c_min)
    index = l_min.to(torch.float32) * chunks + c_min.to(torch.float32)

    return index, top, nan_count


def _first_max_index_chunked(
    x: torch.Tensor,
    dim: int,
    largest: bool,
    nan_first: bool = True,
    own_buffer: bool = False,
) -> torch.Tensor:
    """Index of the largest (or smallest) element along ``dim``, in keepdim shape.

    The head of ``dim``, its ``length`` whole chunks, is viewed as [length,
    chunks]: element v is (l, c) with v = l * chunks + c. A k=1 topk over
    ``length`` gives each chunk's best value and its l, split over the cores by
    a hint (``_chunk_topk_hint``). The first match is then the smallest l among
    the chunks holding the best value (or its NaN, where there is one), and the
    first c among those, a k=1 topk of -l. Both stay below 1024, exact in
    DLFloat16, and l * chunks + c is formed in float32 on the reduced size-1 dim;
    an all -inf head gives 0. A float16/bfloat16 dim of more than 1024 chunks,
    whose l would pass 1024, is ranked in float32.

    The tail, the fewer than ``chunks`` elements left over, is ranked by one k=1
    topk and wins only with a larger value, or a NaN the head lacks, as ties go
    to the lowest index.

    ``own_buffer`` says ``x`` was just written to a buffer of its own (by a copy),
    so its head needs no copy of its own for a slice along the last dim.
    """
    dim = dim % x.dim()
    before, elements, after = x.shape[:dim], x.shape[dim], x.shape[dim + 1 :]
    chunks = _ARG_REDUCE_CHUNKS
    length, rest = divmod(elements, chunks)

    hint_dtype = x.dtype
    if x.dtype != torch.float32 and length > FP16_TOPK_MAX_DIM:
        # TODO(#5847): rank in the input dtype once the topk returns an exact
        # integer index. A float16/bfloat16 chunk index l past 1024 is not exact
        # in its DLFloat16 index, so such a dim is ranked in float32, which holds
        # every value and so keeps every tie. A strided view is copied first, as
        # its upcast does not compile.
        if rest:
            # TODO(#6686): rank a dim with a tail here once an op on a slice of the
            # upcast reads its elements in order. The head and tail are slices of
            # the staggered upcast, which the chunk ranking reads out of order.
            raise Unsupported(
                f"argmax/argmin over a {x.dtype} dim of {elements} elements: past "
                f"{FP16_TOPK_MAX_DIM * chunks + chunks - 1} elements, only a "
                f"multiple of {chunks} is supported"
            )
        if x.storage_offset() != 0 or not x.is_contiguous():
            x = torch.ops.spyre.copy(x)
        x = _key_for_upcast(x, largest, nan_first).to(torch.float32)
        largest, nan_first = True, False
        own_buffer = True

    head_elements = length * chunks
    head = x.narrow(dim, 0, head_elements) if rest else x
    sliced_off_stick = rest and dim != x.dim() - 1
    sliced_input = rest and not own_buffer
    if (
        sliced_off_stick
        or sliced_input
        or x.storage_offset() != 0
        or not x.is_contiguous()
    ):
        # TODO(#6738): view the head in place once a reshape of a slice reads the
        # right elements. A reshape of a slice can read them from the wrong place:
        # along a non-stick dim, of a view at an offset, or of an input whose
        # device layout is a view merging dims (x.view(-1, v) of [b, l, v]), which
        # the decomposition cannot tell from a plain tensor. So the head of a
        # sliced input is copied to a buffer of its own first; a buffer this
        # decomposition just wrote, sliced along its last dim, views correctly.
        head = torch.ops.spyre.copy(head)
    # TODO(#6972): rank a head of more than 256 MiB, which raises Unsupported: the
    # cores split the chunks, so each core reads one stick column of every chunk
    # and walks the whole buffer, past the per-core span limit. Grouping the
    # chunks so the cores split an outer dim would shorten the walk.
    view = [*before, length, chunks, *after]
    index, top, nan_count = _first_max_index_of_chunk_view(
        head.view(view), dim, largest, nan_first, hint_dtype
    )

    if not rest:
        return index

    # A topk restickifies the buffer it reads, which for a slice is all of x, so
    # the tail gets a buffer of its own in every dtype: the float32 NaN key, -x,
    # or a copy.
    tail = x.narrow(dim, head_elements, rest)
    if nan_first and x.dtype == torch.float32:
        tail = _nan_first_key(tail, largest)
    elif not largest:
        tail = -tail
    else:
        tail = torch.ops.spyre.copy(tail)
    tail_index = torch.ops.spyre.topkindex(tail, 1, dim)
    tail_best = torch.ops.spyre.topkvalue(tail, 1, dim)

    # The head-or-tail choice is counted in the data dtype and compared once: a
    # bool op over operands of different device formats is not supported.
    tail_is_nan = (~(tail_best.abs() <= float("inf"))).to(x.dtype)
    tail_larger = (tail_best > top).to(x.dtype)
    tail_wins = ((tail_is_nan + tail_larger) * (1 - nan_count)).to(torch.float32) > 0
    return torch.where(tail_wins, tail_index.to(torch.float32) + head_elements, index)


def _flat_first_max_index_2d(
    x: torch.Tensor, largest: bool, dtype: torch.dtype, nan_first: bool
) -> torch.Tensor:
    """The flat index of the first largest (or smallest) element of a 2-D ``x``.

    The flat index of (r, c) is r * cols + c, so x is already the chunk view of
    its flattened form, its rows the chunks: ranking it whole gives that index
    without the flatten, which does not compile (#5850). The rows and columns are
    each a topk index in the input dtype, so float16/bfloat16 holds at most 1024
    of each; a longer float16/bfloat16 x is ranked in float32.
    """
    rows, cols = x.shape
    if rows * cols > _FLOAT32_EXACT_LIMIT:
        # TODO: rank larger tensors in a second level, or with an int32 index.
        raise Unsupported(
            f"argmax/argmin with dim=None of {list(x.shape)}: at most "
            f"{_FLOAT32_EXACT_LIMIT} elements have an exact float32 index"
        )
    limit = _ARG_REDUCE_EXACT_INDEX_LIMIT.get(dtype)
    if limit is not None and rows * cols > limit:
        raise Unsupported(
            f"argmax/argmin with dim=None of {list(x.shape)} returning {dtype}: "
            f"its index is exact only up to {limit}"
        )
    hint_dtype = x.dtype
    # TODO(#6880): view in place once a reduction reads a view that merges
    # dims correctly. The rows are ranked by a topk over dim 0, which can read a
    # view merging dims from the wrong rows, and the upcast below does not
    # compile for a strided view, so x is copied to a buffer of its own first.
    x = torch.ops.spyre.copy(x)
    if x.dtype != torch.float32 and max(rows, cols) > _ARG_REDUCE_CHUNKS:
        # TODO(#5847): rank in the input dtype once the topk returns an exact
        # integer index. A float16/bfloat16 row or column index past 1024 is not
        # exact in its DLFloat16 index, so such an x is ranked in float32, which
        # holds every value and so keeps every tie.
        x = _key_for_upcast(x, largest, nan_first)
        largest, nan_first = True, False
        x = x.to(torch.float32)
    index, _, _ = _first_max_index_of_chunk_view(x, 0, largest, nan_first, hint_dtype)
    return _index_in_dtype(index, dtype)


def _arg_reduce(
    input: torch.Tensor,
    dim: Optional[int],
    keepdim: bool,
    largest: bool,
    dtype: torch.dtype = torch.int64,
    nan_first: bool = True,
) -> torch.Tensor:
    """argmax (largest) or argmin of ``input`` along ``dim``, as PyTorch picks it.

    The lowest index wins among equal values, and a NaN wins over any number.
    A dim of at most 1024 elements is a k=1 topk index; a longer one, at any
    position, is ranked in interleaved chunks (``_first_max_index_chunked``), as
    a DLFloat16 index is exact only up to 1024 and a single topk keeps the scan
    on few cores. A dim longer than 2**24 elements is not supported, as its
    index is not exact in float32. ``dim=None`` ranks a tensor with one dim
    longer than 1 along it, as ``[1, V]`` logits, and any other as rows of its
    last long dim (``_flat_first_max_index_2d``), so it is never flattened.

    An integer input is ranked in float32, which is exact for values of
    magnitude up to 2**24, as with_int_as_float32 assumes for maximum/minimum.

    The index is a float until it is returned in ``dtype`` (see
    ``spyre::argmax``): converted for int64 and int32, or kept as a float.
    ``nan_first`` off skips the float32 pass that makes every NaN positive, for
    an input known to hold no NaN with the sign bit set (see ``spyre::argmax``).
    """
    if dtype not in (torch.int64, torch.int32, torch.float32, input.dtype):
        raise Unsupported(f"argmax/argmin of {input.dtype} returning {dtype}")
    if input.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        if input.dtype.is_floating_point or input.dtype.is_complex:
            raise Unsupported(f"argmax/argmin of {input.dtype}")
        if input.dtype == torch.bool:
            # As torch.argmax: bool input is not supported.
            raise Unsupported("argmax/argmin of torch.bool")
        # An integer input is ranked in float32, as with_int_as_float32
        # computes maximum and minimum. That is exact for values of magnitude up
        # to 2**24; past it, distinct values can round to the same float, and an
        # earlier one can win. An integer holds no NaN, so the NaN pass is skipped.
        input = input.to(torch.float32)
        nan_first = False

    if dim is None:
        if keepdim:
            shape = [1] * input.dim()
        else:
            shape = []
        long_dims = [d for d, size in enumerate(input.shape) if size != 1]
        if len(long_dims) > 1:
            # Every dim after the last long one has size 1, so the dims before
            # it merge into rows of it in the flattened order.
            rows = input.reshape(-1, input.shape[long_dims[-1]])
            return _flat_first_max_index_2d(rows, largest, dtype, nan_first).reshape(
                shape
            )
        if input.dim() > 1:
            # The flat index is the index along the one dim longer than 1, as
            # [1, V] logits have, so it is ranked there without flattening.
            ranked_dim = long_dims[0] if long_dims else 0
            return _arg_reduce(
                input, ranked_dim, True, largest, dtype, nan_first
            ).reshape(shape)
        return _arg_reduce(
            input.reshape(-1), 0, False, largest, dtype, nan_first
        ).reshape(shape)

    if input.dim() == 0 or input.shape[dim] == 1:
        # A single candidate is the answer.
        shape = list(input.shape)
        if input.dim() > 0:
            if keepdim:
                shape[dim] = 1
            else:
                del shape[dim]
        return input.new_zeros(shape, dtype=dtype)

    if input.shape[dim] > _FLOAT32_EXACT_LIMIT:
        # TODO: rank longer dims in a second level of chunks, or with an int32 index.
        raise Unsupported(
            f"argmax/argmin over a dim of {input.shape[dim]} elements: at most "
            f"{_FLOAT32_EXACT_LIMIT} have an exact float32 index"
        )

    limit = _ARG_REDUCE_EXACT_INDEX_LIMIT.get(dtype)
    if limit is not None and input.shape[dim] > limit:
        raise Unsupported(
            f"argmax/argmin over a dim of {input.shape[dim]} elements returning "
            f"{dtype}: its index is exact only up to {limit}"
        )

    chunked = input.shape[dim] > _ARG_REDUCE_CHUNKS
    copied = dim % input.dim() != input.dim() - 1 or not chunked
    if copied:
        # TODO(#6880): view in place once a reduction reads a view that
        # merges dims correctly. A topk over a dim other than the last can read
        # such a view from the wrong rows (float16 [2, 4, 256].view(8, 256) over
        # dim 0), and the decomposition cannot tell it from a plain tensor, so
        # the input is copied to a buffer of its own first.
        # TODO(#5850): the same holds for one topk over the last dim, which does
        # not compile on such a view (logits.view(-1, v) of [b, l, v]).
        input = torch.ops.spyre.copy(input)

    if chunked:
        index = _first_max_index_chunked(
            input, dim, largest, nan_first, own_buffer=copied
        )
    else:
        index = torch.ops.spyre.topkindex(_rank_key(input, largest, nan_first), 1, dim)

    index = _index_in_dtype(index, dtype)

    if keepdim:
        return index
    else:
        return index.squeeze(dim)


@register_spyre_decompositions([torch.ops.aten.argmax.default])
def spyre_argmax(
    input: torch.Tensor, dim: Optional[int] = None, keepdim: bool = False
) -> torch.Tensor:
    return _arg_reduce(input, dim, keepdim, largest=True)


@register_spyre_decompositions([torch.ops.aten.argmin.default])
def spyre_argmin(
    input: torch.Tensor, dim: Optional[int] = None, keepdim: bool = False
) -> torch.Tensor:
    return _arg_reduce(input, dim, keepdim, largest=False)


@register_spyre_decompositions([torch.ops.spyre.argmax.default])
def spyre_argmax_dtype(
    input: torch.Tensor,
    dim: Optional[int] = None,
    keepdim: bool = False,
    dtype: torch.dtype = torch.int64,
    nan_first: bool = True,
) -> torch.Tensor:
    return _arg_reduce(
        input, dim, keepdim, largest=True, dtype=dtype, nan_first=nan_first
    )


@register_spyre_decompositions([torch.ops.spyre.argmin.default])
def spyre_argmin_dtype(
    input: torch.Tensor,
    dim: Optional[int] = None,
    keepdim: bool = False,
    dtype: torch.dtype = torch.int64,
    nan_first: bool = True,
) -> torch.Tensor:
    return _arg_reduce(
        input, dim, keepdim, largest=False, dtype=dtype, nan_first=nan_first
    )


@register_spyre_decompositions([torch.ops.aten.min.dim])
def spyre_min_dim_decomp(input, dim, keepdim=False):
    """
    Decompose torch.min(input, dim) with conditional handling for bool.
    For bool: convert to float16, perform min, convert back (bool stored as fp16 on Spyre).
    For other dtypes: amin + argmin.
    """
    if input.dtype == torch.bool:
        # Reinterpret bool as float (fp16 or fp32) using prims.convert_element_type (zero-copy identity op)
        float_dtype = _get_float_dtype_for_bool()
        input_float = torch.ops.prims.convert_element_type(input, float_dtype)
        values_float = torch.ops.aten.amin(input_float, dim=dim, keepdim=keepdim)
        indices = torch.ops.aten.argmin(input_float, dim=dim, keepdim=keepdim)
        values = torch.ops.prims.convert_element_type(values_float, torch.bool)
        return torch.return_types.min((values, indices))
    else:
        values = torch.ops.aten.amin(input, dim=dim, keepdim=keepdim)
        indices = torch.ops.aten.argmin(input, dim=dim, keepdim=keepdim)
        return torch.return_types.min((values, indices))


@register_spyre_decompositions([torch.ops.aten.amax.default])
def spyre_amax_decomp(
    input: torch.Tensor, dim=None, keepdim: bool = False
) -> torch.Tensor:
    """torch.amax of bool and integer tensors, which the device reduces as floats.

    A bool is reinterpreted as the float format it is stored in. An integer is
    reduced in float32, so it is exact for magnitudes up to 2**24, as for the
    other integer ops (``with_int_as_float32``).
    """
    if input.dtype == torch.bool:
        float_dtype = _get_float_dtype_for_bool()
    elif input.dtype in (torch.int32, torch.int64):
        float_dtype = torch.float32
    else:
        return NotImplemented

    input_float = torch.ops.prims.convert_element_type(input, float_dtype)
    if dim is None:
        result_float = torch.ops.aten.amax(input_float, keepdim=keepdim)
    else:
        result_float = torch.ops.aten.amax(input_float, dim=dim, keepdim=keepdim)
    return torch.ops.prims.convert_element_type(result_float, input.dtype)


@register_spyre_decompositions([torch.ops.aten.amin.default])
def spyre_amin_decomp(
    input: torch.Tensor, dim=None, keepdim: bool = False
) -> torch.Tensor:
    """torch.amin of bool and integer tensors, which the device reduces as floats.

    A bool is reinterpreted as the float format it is stored in. An integer is
    reduced in float32, so it is exact for magnitudes up to 2**24, as for the
    other integer ops (``with_int_as_float32``).
    """
    if input.dtype == torch.bool:
        float_dtype = _get_float_dtype_for_bool()
    elif input.dtype in (torch.int32, torch.int64):
        float_dtype = torch.float32
    else:
        return NotImplemented

    input_float = torch.ops.prims.convert_element_type(input, float_dtype)
    if dim is None:
        result_float = torch.ops.aten.amin(input_float, keepdim=keepdim)
    else:
        result_float = torch.ops.aten.amin(input_float, dim=dim, keepdim=keepdim)
    return torch.ops.prims.convert_element_type(result_float, input.dtype)


@register_spyre_decompositions([torch.ops.aten.ceil.default])
def spyre_ceil(input: torch.Tensor) -> torch.Tensor:
    if input.dtype.is_complex:
        raise NotImplementedError("ceil is not supported for complex inputs")

    if not input.dtype.is_floating_point:
        return input.clone()

    return torch.ops.aten.neg.default(
        torch.ops.aten.floor.default(torch.ops.aten.neg.default(input))
    )


# ---------------------------------------------------------------------------
# cos / sin via Cody-Waite range reduction + degree-9 Taylor series
#
# All RoPE call sites use fp32 inputs (confirmed from tests/resource/models/).
# Ops used: floor, mul, add, sub — all natively lowered on Spyre.
# torch.round is NOT used: it is not implemented in the Spyre codegen;
# round-to-nearest is expressed as floor(x + 0.5).
#
# Accuracy (fp32 input, measured against an fp64 reference): worst-case absolute
# error ~5.3e-5 for both cos and sin on RoPE-realistic inputs (|x| ≤ 1063, i.e.
# seq_len=1064 with inv_freq[0]=1.0).  On a dense linspace sweep the two differ:
# cos is the limiting op at ~2.5e-5 even for |x| ≤ π, because the polynomial
# partially cancels near |x_r| = π/2; sin stays at ~3.7e-6 there.  Safe
# tolerance for both: 1e-4.  The downstream fp16 cast in model inference absorbs
# this entirely (fp16 ULP at 1.0 is ~1e-3).
#
# Narrower dtypes are computed in fp32 and cast back.  The range reduction needs
# k = floor(x/π + 0.5) to resolve x against π, and a 10- or 7-bit mantissa runs
# out of bits as |x| grows: evaluated at fp16 width the error reaches ~0.75 at
# |x| ≤ 1000, i.e. unusable rather than merely coarse.  Computing the whole body
# in fp32 fixes it — measured on device, against cos of the value the device
# actually holds, the error is 4.9e-4 (one fp16 ULP, i.e. optimal) at every range
# from π to 1000, versus 0.75 without the upcast.  A reduction-only fp32 window
# is also honored but is weaker (2.4e-3), so the whole body is upcast.
#
# Note when validating fp16 against a CPU reference: Spyre's fp16 is a 1-6-9
# format (9 mantissa bits, not IEEE's 10), so H2D re-rounds an IEEE fp16 input by
# up to 1 ULP.  That shifts cos/sin by up to 0.5 at |x| ~ 1000 no matter how the
# op is implemented — it hits a CPU fallback identically (measured 0.495 for
# both) — so a *device* result must be compared against cos of the round-tripped
# input, not of the original.  Tolerances below are stated on that basis.
#
# KNOWN LIMITATION for fp16/bf16, issue #2818, not introduced here: the fp32
# window this decomposition opens closes with an fp32 -> fp16/bf16 cast, and that
# cast is wrong on device unless the innermost dim spans an EVEN number of fp32
# sticks, i.e. ceil(size[-1] / 32) % 2 == 0.  Two 32-element fp32 sticks pair
# into one 64-element fp16 stick, and an odd count leaves a dangling half stick
# where "the fp32 tensor is allocated with a stick of 32 elements but the SDSC
# shapes are asking for 64" (#2818).  Measured on a sweep of (4, N): correct at
# N = 48, 64, 112, 128, 192, 240, 256, 320 (even stick counts); wrong or a hard
# "Invalid device sizes and stride map" at N = 16, 32, 65, 80, 96, 129, 160, 224
# (odd), with over half the elements taking values that are not in the correct
# result at all.  Note the rule is the stick pairing, not "multiple of 64":
# N = 48 is correct and N = 96 is not.
#
# This is a backend cast defect, not a cos/sin one, and it is not this
# decomposition's to fix: a bare ``(x.float() * 2.0).to(torch.float16)`` on the
# same shapes is wrong by the same amount with no cos/sin in the graph, while a
# pure fp16 pointwise op (abs, mul) is bit-exact there.  It is also not #4392
# (no zero-sized device dim appears on these graphs, and a ceil in
# ``rescale_stl_for_dtype`` changes nothing) and not #4393 (the output carries a
# STANDARD element arrangement, and a following compiled graph reads back the
# same wrong values, so the device data itself is wrong rather than merely
# permuted on copy-out).  RoPE head dims (64, 128) are even-stick and unaffected.
#
# PI_HI: nearest fp32 to π (stored as a Python float / fp64 constant so the
#         compiler sees the exact value rather than a rounded literal).
# PI_LO: fp64 residual (π − PI_HI), used in the two-term subtraction to
#         suppress range-reduction error accumulated across large k values.
# ---------------------------------------------------------------------------

_PI_HI = 3.1415927410125732  # float32(π) as fp64
_PI_LO = -8.742278012618954e-8  # π − PI_HI in fp64


def _taylor_range_reduce(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cody-Waite two-term range reduction.

    Returns (x_r, sign) where x_r ∈ [−π/2, π/2] and sign = (−1)^k.
    k is computed as round(x / π) using floor(x/π + 0.5) to avoid
    torch.round (not supported in the Spyre codegen).
    """
    k = torch.ops.aten.floor.default(x * (1.0 / math.pi) + 0.5)
    x_r = (x - k * _PI_HI) - k * _PI_LO
    k_mod2 = k - 2.0 * torch.ops.aten.floor.default(k * 0.5)
    sign = 1.0 - 2.0 * k_mod2
    return x_r, sign


def _taylor_cos(x: torch.Tensor) -> torch.Tensor:
    """Degree-9 Horner cos. Caller must widen to fp32 (see the accuracy note)."""
    x_r, sign = _taylor_range_reduce(x)
    x2 = x_r * x_r
    poly = 1.0 + x2 * (
        -0.5 + x2 * (1.0 / 24.0 + x2 * (-1.0 / 720.0 + x2 * (1.0 / 40320.0)))
    )
    return sign * poly


def _taylor_sin(x: torch.Tensor) -> torch.Tensor:
    """Degree-9 Horner sin. Caller must widen to fp32 (see the accuracy note)."""
    x_r, sign = _taylor_range_reduce(x)
    x2 = x_r * x_r
    poly = x_r * (
        1.0
        + x2
        * (
            -1.0 / 6.0
            + x2 * (1.0 / 120.0 + x2 * (-1.0 / 5040.0 + x2 * (1.0 / 362880.0)))
        )
    )
    return sign * poly


def _taylor_dtypes(input: torch.Tensor) -> tuple[torch.dtype, torch.dtype]:
    """Compute and result dtypes for a cos/sin body, as aten defines them.

    The result dtype is aten's, asked of aten rather than reimplemented:
    ``ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT`` is the kind
    ``torch._refs.cos`` is built with, so integral and boolean input yield the
    default floating dtype (nothing is truncated back to an integral dtype) and
    floating input is returned at its own width.

    The compute dtype is *not* taken from the same call, and this is deliberate.
    ``elementwise_dtypes`` derives it through ``get_computation_dtype``, which
    reads ``torch._prims_common._computation_dtype_map`` -- and
    ``torch_spyre._inductor.patches.spyre_data_types`` deliberately replaces that
    map with identity entries for the whole Inductor compile, so refs do not widen
    fp16 to fp32 on a device whose native dtype is fp16.  Inside a Spyre compile
    it therefore reports ``compute=float16`` for fp16 input where an eager call
    reports ``compute=float32``; wearing ``elementwise_type_promotion_wrapper``
    here looks idiomatic but widens nothing on the path that matters (measured:
    0.7501 max error at fp16, identical to no upcast at all, against 5.0e-4 for
    the explicit ``.to`` below).  cos/sin need the wider window for the range
    reduction regardless of that policy, so they ask for it in the graph with an
    explicit cast, which lowers to ``aten._to_copy`` and survives.

    fp64 falls out of ``promote_types``: computation and result are both fp64,
    which is not a claim that Spyre executes fp64 -- H2D rejects a Double tensor
    outright.  It matters only because the bodies above are plain torch
    functions the CPU-side accuracy tests call directly, and this never narrows
    one of those.  Eager dispatch cannot arrive here with fp64 either, even
    though ``_register_spyre_dispatchkey_kernels_permanently`` installs a
    PrivateUse1 kernel for ``aten.cos`` / ``aten.sin``: that key selects on
    device, not dtype, so a CPU fp64 tensor takes the CPU kernel, and no fp64
    tensor can sit on a Spyre device to route here -- placement raises
    ``Spyre backend does not support dtype Double``, and widening an
    already-placed tensor via ``.to(torch.float64)`` dies with SIGFPE inside the
    cast (measured; issue #1201's territory, nothing to do with this body).

    Complex is the one dtype aten accepts that these bodies do not serve, and it
    needs no guard because it cannot arrive: ``.to("spyre")`` rejects a complex
    tensor outright (``Spyre backend does not support dtype ComplexFloat``), so
    no Spyre compile ever sees one.  Called directly on CPU it raises
    ``NotImplementedError`` from ``torch.floor``, which is the right answer --
    range-reducing a complex argument against pi is meaningless, ``cos(a+bi)``
    needing ``cosh``/``sinh`` instead.  Should complex placement ever land,
    cos/sin would need a complex guard or a fallback registration, since they no
    longer appear in ``register_fallback_default``.
    """
    _, result_dtype = elementwise_dtypes(
        input, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT
    )
    return torch.promote_types(result_dtype, torch.float32), result_dtype


@register_spyre_decompositions([torch.ops.aten.cos.default])
def spyre_cos(input: torch.Tensor) -> torch.Tensor:
    """cos(x) via Cody-Waite range reduction and degree-9 Horner polynomial.

    Serves every real dtype aten accepts, so no CPU fallback is needed: the body
    runs at fp32 or wider and the result carries aten's own dtype.  Complex is
    aten's one dtype this does not serve, and is unreachable on this backend
    rather than guarded against -- see ``_taylor_dtypes``.
    """
    compute_dtype, result_dtype = _taylor_dtypes(input)
    out = _taylor_cos(input.to(compute_dtype))
    return out if out.dtype == result_dtype else out.to(result_dtype)


@register_spyre_decompositions([torch.ops.aten.sin.default])
def spyre_sin(input: torch.Tensor) -> torch.Tensor:
    """sin(x) via Cody-Waite range reduction and degree-9 Horner polynomial.

    Serves every real dtype aten accepts, so no CPU fallback is needed: the body
    runs at fp32 or wider and the result carries aten's own dtype.  Complex is
    aten's one dtype this does not serve, and is unreachable on this backend
    rather than guarded against -- see ``_taylor_dtypes``.
    """
    compute_dtype, result_dtype = _taylor_dtypes(input)
    out = _taylor_sin(input.to(compute_dtype))
    return out if out.dtype == result_dtype else out.to(result_dtype)


@register_spyre_decompositions([torch.ops.aten.bitwise_not])
def bitwise_not(input: torch.Tensor) -> torch.Tensor:
    """``~x``: bool takes ``logical_not``; int32 lowers to the native op."""
    if input.dtype is torch.bool:
        return torch.logical_not(input)
    return NotImplemented


def _both_bool(input1, input2) -> bool:
    return (
        isinstance(input2, torch.Tensor)
        and input1.dtype is torch.bool
        and input2.dtype is torch.bool
    )


@register_spyre_decompositions([torch.ops.aten.bitwise_and])
def bitwise_and(input1: torch.Tensor, input2) -> torch.Tensor:
    """``x & y``: bool takes ``logical_and``; int32 lowers to the native op."""
    if _both_bool(input1, input2):
        return torch.ops.aten.logical_and(input1, input2)
    return NotImplemented


@register_spyre_decompositions([torch.ops.aten.bitwise_or])
def bitwise_or(input1: torch.Tensor, input2) -> torch.Tensor:
    """``x | y``: bool takes ``logical_or``; int32 lowers to the native op."""
    if _both_bool(input1, input2):
        return torch.ops.aten.logical_or(input1, input2)
    return NotImplemented


@register_spyre_decompositions([torch.ops.aten.bitwise_xor])
def bitwise_xor(input1: torch.Tensor, input2) -> torch.Tensor:
    """``x ^ y``: bool takes ``ne``, as ``logical_xor`` has no device op (#7136)."""
    if _both_bool(input1, input2):
        return torch.ops.aten.ne(input1, input2)
    return NotImplemented


# Lane widths of the integer dtypes a device shift serves; float32 data takes them
# through a view as int32.
_SHIFT_LANE_BITS = {torch.int32: 32}


def _device_shift(op: str, input: torch.Tensor, other) -> Optional[tuple[int, int]]:
    """``(amount, lane_bits)`` of a shift that runs on device, or None to leave it.

    Host tensors keep the stock path. On device, int32 shifts by a Python int are
    served: the amount becomes an instruction immediate.
    """
    if input.device.type != DEVICE_NAME:
        return None
    if input.dtype not in _SHIFT_LANE_BITS:
        # TODO: int64 lives in 32-bit words on device, so a left shift would drop
        # bits torch keeps; 8-bit integers have no device shift; int16 waits on
        # the backend compiler's SENINT16 support.
        raise Unsupported(f"{op} on {input.dtype}")
    if isinstance(other, bool) or not isinstance(other, int):
        # TODO: a tensor amount (the .Tensor overloads lower to the op handler,
        # which refuses it the same way).
        raise Unsupported(f"{op} by {type(other).__name__}")
    return other, _SHIFT_LANE_BITS[input.dtype]


@register_spyre_decompositions(
    [torch.ops.aten.bitwise_left_shift.Tensor_Scalar, torch.ops.aten.__lshift__.Scalar]
)
def bitwise_left_shift_by_constant(input: torch.Tensor, other) -> torch.Tensor:
    """``x << k`` on int32: torch gives 0 for ``k`` outside the lane width."""
    shift = _device_shift("bitwise_left_shift", input, other)
    if shift is None:
        return NotImplemented
    amount, lane_bits = shift
    if not 0 <= amount < lane_bits:
        # x ^ x rather than zeros_like: it needs no constant fill.
        return torch.bitwise_xor(input, input)
    return torch.ops.spyre.shift_left(input, amount)


@register_spyre_decompositions(
    [
        torch.ops.aten.bitwise_right_shift.Tensor_Scalar,
        torch.ops.aten.__rshift__.Scalar,
    ]
)
def bitwise_right_shift_by_constant(input: torch.Tensor, other) -> torch.Tensor:
    """``x >> k`` on int32, sign-filling.

    torch fills with the sign for ``k`` outside the lane width, as a shift by one
    less than the width does.
    """
    shift = _device_shift("bitwise_right_shift", input, other)
    if shift is None:
        return NotImplemented
    amount, lane_bits = shift
    if not 0 <= amount < lane_bits:
        amount = lane_bits - 1
    return torch.ops.spyre.shift_right(input, amount)


# Spyre has no native scan op (#3388), so cumsum is decomposed by result dtype:
# fp16/bf16 multiply by a triangular matrix of ones, fp32/int32/int64 run a
# doubling prefix scan. Every other dtype falls back to CPU.
#
# Each path needs the scan dim in a particular position, so it swaps it there
# and swaps the result back; a swap works on any input, where a reshape would
# not. Both also copy their input into a plain dense buffer first, because
# neither can read a sliced one.

# Result dtypes whose scan is a matmul, and all result dtypes that scan on device.
_CUMSUM_MATMUL_DTYPES = (torch.float16, torch.bfloat16)
_CUMSUM_SCAN_DTYPES = _CUMSUM_MATMUL_DTYPES + (
    torch.float32,
    torch.int32,
    torch.int64,
)


@register_spyre_decompositions([torch.ops.aten.cumsum.default])
def spyre_cumsum(
    x: torch.Tensor,
    dim: int,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    if dtype is None:
        # torch.cumsum accumulates bool and integer inputs in int64.
        dtype = x.dtype if x.dtype.is_floating_point else torch.int64
    # A conversion runs on Spyre only if it is native and keeps the element width.
    on_device = dtype in _CUMSUM_SCAN_DTYPES and (
        x.dtype == dtype
        or (
            DtypeOpTable.is_supported(x.dtype, dtype)
            and get_elem_in_stick(x.dtype) == get_elem_in_stick(dtype)
        )
    )
    # Raise IndexError like torch.cumsum; eager reaches this decomposition
    # without the op's own dim check.
    dim = canonicalize_dim(x.dim(), dim)
    # A 0-d input has no dim to scan; an empty one has nothing to scan.
    if not on_device or x.dim() == 0 or x.numel() == 0:
        return torch.ops.spyre.cumsum_cpu_fallback(x, dim, dtype)

    n = x.shape[dim]

    if dtype in _CUMSUM_MATMUL_DTYPES:
        # matmul sums along the last dim, so the scan dim goes there and comes
        # back. Both swaps do nothing when it is already last. The contraction
        # is padded to whole sticks with explicit zeros on both operands: the
        # activation's padding lanes are otherwise uninitialised, and a mask
        # cannot cover them when the other input stick dim is unaligned too.
        eps = get_elem_in_stick(dtype)
        k = -(-n // eps) * eps
        upper = torch.triu(torch.ones(n, n, dtype=dtype, device=x.device))
        operand = torch.ops.aten.clone.default(
            x.to(dtype).transpose(dim, -1), memory_format=torch.contiguous_format
        )
        # A 1-D operand's only dim is the stick, and a pad needs an outer dim to
        # offset into, so it is padded as a (1, n) row.
        rank1 = operand.dim() == 1
        if rank1:
            operand = operand.unsqueeze(0)
        if k != n:
            operand = torch.ops.aten.constant_pad_nd(operand, [0, k - n], 0)
            upper = torch.ops.aten.constant_pad_nd(upper, [0, 0, 0, k - n], 0)
        result = torch.ops.aten.matmul(operand, upper)
        return (result.squeeze(0) if rank1 else result).transpose(dim, -1)

    # Shifting only works off the innermost dim. A 1-D input has no other dim,
    # so it gets one.
    rank1 = x.dim() == 1
    moved = x.unsqueeze(-1) if rank1 else x.transpose(dim, -2)
    result = torch.ops.aten.clone.default(
        moved.to(dtype), memory_format=torch.contiguous_format
    )
    # A shift of n already covers the whole scan, so stop there.
    offset = 1
    while offset < n:
        sliced = torch.ops.aten.slice.Tensor(result, -2, 0, n - offset)
        # pad takes two values per dim, innermost first; this left-pads dim -2.
        shifted = torch.ops.aten.constant_pad_nd(sliced, [0, 0, offset, 0], 0)
        result = result + shifted
        offset *= 2
    return result.squeeze(-1) if rank1 else result.transpose(dim, -2)


#: Largest kernel tap (per spatial axis) the direct conv2d path accepts. A
#: dense (groups==1) conv contracts over C_in*kH*kW; that per-output-channel
#: weight working set grows with k**2 and, at k>3 with a stick-aligned C_in>=64,
#: exceeds the initial-chunk LX budget -- the backend aborts (the initial
#: chunk must fit in LX) because the kernel taps are pinned no-split
#: (ki/kj=1) and C_out=64 is a single stick, so
#: there is nothing left to tile. Depthwise conv escapes this (its contraction
#: is kH*kW only, no C_in), which is why depthwise supports k up to 9 and dense
#: does not. Until the backend can tile the C_in*kH*kW contraction for dense
#: conv, k>3 stays on the im2col+matmul decomposition.
_CONV_MAX_KERNEL = 3


def _is_direct_conv_supported(
    input_shape: Sequence[int],
    input_dtype: torch.dtype,
    weight_shape: Sequence[int],
    stride: list[int],
    transposed: bool,
    output_padding: list[int],
    padding: list[int],
    dilation: list[int],
    groups: int,
) -> bool:
    """Cases the native conv2d direct lowering (lower_convolution) handles.

    Keep this in lock-step with the guards in lower_convolution so that whenever
    the decomposition defers here, the lowering is guaranteed to accept the op.
    Everything else stays on the im2col+matmul decomposition.  Excluded:
    - 1x1 kernel: only the 1x1 case has size-1 kernel taps on *both* axes
      (ki and kj), which the pipeline squeezes out so the emitted SDSC carries
      no window dims at all -- and the backend's conv path expects at least one
      windowed spatial dim, aborting in dimension-mapping (ddl_conversion.cpp
      "Unknown primary dimension kind for a window dimension").  A 1x1 conv is
      just a channel matmul, so it stays on the im2col+matmul path, which handles
      it exactly.  A 1xN / Nx1 kernel squeezes only one tap and keeps the other
      window dim, which the backend does accept (a 1-D conv) -- so those
      direct-lower and are covered by the test_conv2d_direct k1x3 / k3x1 cases;
    - non-zero padding: the backend zero-fill for a padded conv input is not wired
      for regular conv2d, so pad>0 stays on the im2col+matmul path (which pads
      correctly);
    - dilated conv: the windowed-input SDSC fields reuse the avgpool builder,
      which assumes dilation==1, so d>1 stays on the im2col+matmul path;
    - C_in not stick-aligned: Spyre stores C as the innermost (stick) dim, and
      the conv SDSC contracts over C_in with no partial-stick handling. A C_in
      that is not a whole multiple of the fp16 stick width (get_elem_in_stick,
      = 64) would need contraction-dim padding the direct path does not emit
      (known-broken), so it stays on the im2col+matmul path;
    - kernel tap > _CONV_MAX_KERNEL (3): the dense C_in*kH*kW contraction working
      set overflows the LX budget in the backend for k>3 and cannot be tiled
      (see _CONV_MAX_KERNEL), so it stays on the im2col+matmul path;
    - ragged input width under stride: when the strided windows do not exactly
      cover the input width -- (W_in - kW) % sW != 0 -- the fp16 conv opfunc's
      width tiling mis-accumulates the dangling partial column, so such convs
      stay on the im2col+matmul path. A ragged *height* is harmless (height is
      untiled) and stride==1 is never ragged, so this only excludes strided
      convs whose width does not divide evenly (all HW-verified).

    Why these gates run here (decomposition/routing time) rather than in layout
    propagation, where the device stick dim is actually assigned:

    - Declining here is what preserves the fallback. conv2d_via_bmm_decomp either
      defers (returns NotImplemented, leaving aten.convolution for
      lower_convolution to direct-lower) or expands into im2col+matmul -- and once
      it expands, the conv node is gone, replaced by a reshape+bmm subgraph.
      Inductor lowering is a single forward pass with no backtracking, so there is
      no way to un-decompose and re-route afterwards. By the time layout
      propagation runs, the graph is already committed to the direct path; a
      stick-alignment failure discovered there is a hard compile error, not a
      graceful fallback. So the decision has to be made before the branch, i.e.
      here.
    - Making it this early is correct because the stick-alignment gate is
      layout-invariant. C_in is logical dim 1 by the aten.convolution NCHW
      contract (guarded by input.dim() == 4), and ``C_in % stick == 0`` is a
      property of the channel *count*, which no layout choice changes -- layout
      propagation picks stick *placement*, not size. We are not assuming which
      host dim becomes the stick: the direct path itself forces channel-last (C on
      the stick) to feed the PE-array contraction, so this validates a
      precondition of the layout the path *will request*, not a guess about an
      assignment the solver is free to make differently. The stick width is
      get_elem_in_stick(torch.float16) == 64, derived from the dtype the fp16 gate
      above already pins -- not a hardcoded dim assumption.

    Assumption this routing decision rests on (documented, not enforced here):
    the gate reads C_in from logical dim 1 (guaranteed by the aten.convolution
    NCHW contract) and assumes the direct path will place C_in on the device
    stick. That stick placement is NOT decided here -- it is requested by the
    direct path and enforced downstream in propagate_layouts (_conv_layouts /
    generate_stl_with_required_stick), which restickify the activation onto
    C_in or raise Unsupported if they cannot. So the ``C_in % stick == 0`` check
    below is a precondition of the channel-last layout the path *will request*,
    validated against the channel *count* (which no layout choice changes). The
    assumption is only that C_in-on-stick keeps being the layout a direct-conv
    node lands in; if that ever stops holding (e.g. a solver change assigns a
    different stick dim to a direct-conv node), this gate would be checking the
    wrong dimension and could route wrongly. It is documented here as an
    assumption rather than re-checked after layout assignment because by then
    the im2col+matmul fallback branch is gone (see above) -- a mismatch surfaces
    downstream as a hard Unsupported, not silent wrong numerics.
    """
    # A rank-3 (conv1d) weight is [C_out, C_in_per_group, K_w], so shape[-2] is
    # the input-channel count, not a kernel height. For conv1d, kH is always 1
    kH = 1 if len(weight_shape) == 3 else weight_shape[-2]
    kW = weight_shape[-1]
    C_in = input_shape[1]
    eps = get_elem_in_stick(torch.float16)
    supported = (
        not transposed
        and all(op == 0 for op in output_padding)
        and all(p == 0 for p in padding)
        and all(d == 1 for d in dilation)
        and groups == 1
        # Expand acceptable dim count to include 3 to support conv1d
        and len(input_shape) in (3, 4)
        and input_dtype == torch.float16
        and not (kH == 1 and kW == 1)
        # Dense conv k>3 overflows the LX contraction budget in the backend.
        and kH <= _CONV_MAX_KERNEL
        and kW <= _CONV_MAX_KERNEL
        # isinstance guard: a dynamic-shape C_in (SymInt) is not statically known
        # to be stick-aligned, so fall back to the decomposition rather than
        # branching on a symbolic divisibility (which would add a shape guard).
        and isinstance(C_in, int)
        # Assumes the direct path lands C_in (logical dim 1) on the stick; that
        # is requested by the path and enforced in propagate_layouts, not here.
        # See the "Assumption this routing decision rests on" note above.
        and C_in % eps == 0
    )
    if not supported:
        return False
    # Ragged input width (see docstring): the fp16 opfunc tiles the output width
    # and mis-accumulates the dangling column when (W_in - kW) % sW != 0. Only
    # decidable for a static width; a dynamic (SymInt) width stays on the direct
    # path rather than adding a symbolic-remainder shape guard.
    W_in = input_shape[-1]
    sW = stride[-1]
    if isinstance(W_in, int) and (W_in - kW) % sW != 0:
        return False
    return True


def _will_lower_conv2d_direct(
    input_shape: Sequence[int],
    input_dtype: torch.dtype,
    weight_shape: Sequence[int],
    stride: list[int],
    transposed: bool,
    output_padding: list[int],
    padding: list[int],
    dilation: list[int],
    groups: int,
) -> bool:
    """Single source of truth for whether conv2d_via_bmm_decomp defers a 4D conv.

    True iff the decomposition will decline (return NotImplemented) and leave
    aten.convolution for the native direct SDSC lowering, rather than expand into
    im2col+matmul. Decides purely from shapes/dtype, so both callers pass shapes
    directly: the 4D gate its own input/weight shapes, and the 3D->2D fold the
    *folded* 4D shapes (it must pick a physical layout matching the path the
    recursive 4D conv will actually take -- channel-last for direct, row-major for
    im2col). Sharing this one decision is what keeps the fold's layout choice from
    ever diverging from the routing the recursion makes.
    """
    return config.conv2d_direct_lowering and _is_direct_conv_supported(
        input_shape,
        input_dtype,
        weight_shape,
        stride,
        transposed,
        output_padding,
        padding,
        dilation,
        groups,
    )


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def conv_transpose2d_via_matmul_col2im(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
    output_padding: Sequence[int],
    groups: int,
    op_name: str = "conv_transpose2d",
) -> torch.Tensor:
    """Transposed 2D convolution as one matmul plus an on-device col2im.

    Every input pixel (i, j) scatters weight tap (a, b) to output pixel
    (s*i + d*a - p, s*j + d*b - p). So:

      1. cols = x @ W: a channel-last (N, H, W, C_in) x (C_in, kH*kW*C_out)
         matmul gives (N, H, W, kH, kW, C_out) with no wasted MACs (unlike
         zero-inserting the input and running a stride-1 conv).
      2. col2im as a sum of shifted slabs, not a scatter-add: write tap
         a = q*s + r. Taps with the same q form one slab whose r index is the
         output phase, so the slab permuted to (N, H, s, W, s, C) and shifted
         by q rows is already in the interleaved output's coordinates.
         Merging (H, s) -> H*s and (W, s) -> W*s is a view; each merged slab
         is cropped by the padding and output_padding, and the col2im is the
         sum of the ceil(k/s)^2 cropped slabs. When k == s there is one slab
         and no add.

    Why not a scatter-add: Spyre does lower accumulating scatters
    (``scatter_add_``, ``index_put(..., accumulate=True)``) and decomposes
    ``index_add`` (``spyre_index_add``), but an accumulating scatter runs on a
    single core, since splitting it across cores would need backend atomic
    adds (docs/source/compiler/indirect_access_work_division.md), and
    ``spyre_index_add`` is exact only for unique indices. A col2im adds
    ceil(k/s)^2 contributions into every output pixel, so as a scatter it
    would run the whole output on one core; the slab sum is dense, index-free
    pointwise work over all cores. ``slice_scatter`` with step > 1, the other
    way to write a strided tap, is rejected on Spyre.

    Everything stays channel-last with C_out on the stick: the matmul's own
    output layout. Slicing, padding and merging only touch non-stick dims,
    which keeps every stick expression a bare variable. The NCHW form of the
    same col2im (H*W on the stick) needs `Mod(w, s)` stick indices, which the
    backend cannot map. C_in and C_out are zero-padded to a whole stick, since
    splitting kH*kW*C_out with a partial-stick C_out also gives an unmappable
    stick expression.

    A dilated kernel is expanded to a dense one with zero taps, so it costs
    d times the MACs per axis but needs no other handling.

    Large shapes are banded, as in _conv2d_im2col_matmul: when the cols matmul
    output or a slab would exceed _CONV_IM2COL_BAND_BYTES (well inside the
    256 MiB per-core span limit), the col2im runs per band of whole-stick
    output channels, and per band of images if one stick of channels is still
    too large. Each (image, output channel) of the result depends only on that
    image and that channel's weight columns, so the bands are independent and
    are concatenated (channels on the stick in whole-stick chunks, images on
    the outer dim). A shape whose single image x single stick still exceeds the
    limit is rejected.

    ``op_name`` names the user-facing op in errors (conv_transpose1d reaches
    here through a unit-height fold).
    """
    if groups != 1:
        raise Unsupported(
            f"{op_name}: groups != 1 is not supported (got groups={groups})"
        )
    N, C_in, H, W = input.shape
    _, C_out, K_h, K_w = weight.shape
    s_h, s_w = stride
    p_h, p_w = padding
    d_h, d_w = dilation
    op_h, op_w = output_padding
    H_out = (H - 1) * s_h - 2 * p_h + d_h * (K_h - 1) + op_h + 1
    W_out = (W - 1) * s_w - 2 * p_w + d_w * (K_w - 1) + op_w + 1

    eps = get_elem_in_stick(input.dtype)
    C_in_p, C_out_p = _round_up(C_in, eps), _round_up(C_out, eps)
    if W == 1:
        # A unit W puts the input's default stick on a size-1 dim (a sparse
        # layout), and the sparse-to-dense restickify then puts H, not C_in, on
        # the stick, which breaks the matmul's reduction stick. Pad W (with
        # C_in, in the same pad) and slice it back so the matmul reads a fresh
        # dense buffer instead. Pad W by 2: a one-column pad has the constant
        # stick expression 1, which the backend rejects.
        # TODO: drop this once compute_restickify_needed's is_sparse_stl
        # branch honours the requested stick.
        input = torch.constant_pad_nd(input, [0, 2, 0, 0, 0, C_in_p - C_in])
        input = input[..., :1]
    elif C_in_p != C_in:
        input = torch.constant_pad_nd(input, [0, 0, 0, 0, 0, C_in_p - C_in])
    # (C_in, C_out, kH, kW) -> (C_in_p, kH, kW, C_out_p), C_out on the stick.
    # Pad before the permute: there the channel dims are not the stick, while
    # padding a partial-stick C_out on the stick breaks the matmul's weight
    # stick (batchmatmul's "Input2 stick must contain" check).
    if (C_in_p, C_out_p) != (C_in, C_out):
        weight = torch.constant_pad_nd(
            weight, [0, 0, 0, 0, 0, C_out_p - C_out, 0, C_in_p - C_in]
        )
    w_cl = torch.permute(weight, (0, 2, 3, 1))
    if d_h != 1 or d_w != 1:
        # Expand a dilated kernel to dense taps (tap a lands at offset d*a):
        # give each tap d - 1 trailing zero taps, merge, drop the last ones. A
        # step-d slice_scatter would be simpler but is rejected on Spyre.
        w_cl = w_cl.reshape(C_in_p, K_h, 1, K_w, 1, C_out_p)
        w_cl = torch.constant_pad_nd(w_cl, [0, 0, 0, d_w - 1, 0, 0, 0, d_h - 1])
        w_cl = w_cl.reshape(C_in_p, K_h * d_h, K_w * d_w, C_out_p)
        K_h, K_w = d_h * (K_h - 1) + 1, d_w * (K_w - 1) + 1
        w_cl = w_cl[:, :K_h, :K_w, :]
    # Shift slabs per axis, and the phase-image extent: tall enough for the
    # last slab and for the cropped output window [p, p + out).
    Q_h, Q_w = -(-K_h // s_h), -(-K_w // s_w)
    H_q = max(H + Q_h - 1, -(-(p_h + H_out) // s_h))
    W_q = max(W + Q_w - 1, -(-(p_w + W_out) // s_w))

    x_cl = torch.permute(input, (0, 2, 3, 1))

    def col2im(x_b: torch.Tensor, w_b: torch.Tensor, C_keep: int) -> torch.Tensor:
        """col2im of one band: ``x_b`` (N_b, H, W, C_in_p) and ``w_b``
        (C_in_p, kH, kW, C_b) give (N_b, H_out, W_out, C_keep), C_keep <= C_b."""
        N_b, C_b = x_b.shape[0], w_b.shape[-1]
        w_2d = w_b.reshape(C_in_p, K_h * K_w * C_b)
        cols = torch.matmul(x_b, w_2d).view(N_b, H, W, K_h, K_w, C_b)

        # Each slab is merged and cropped before the sum, so the sum writes a
        # fresh buffer of exactly the output size. A crop left as the result
        # would be a view whose merged rows span two dims of the 6D slab
        # buffer, and reading such a view back to the host is wrong for an even
        # crop start.
        out: Optional[torch.Tensor] = None
        for q_h in range(Q_h):
            taps_h = min(s_h, K_h - q_h * s_h)
            for q_w in range(Q_w):
                taps_w = min(s_w, K_w - q_w * s_w)
                slab = cols[
                    :,
                    :,
                    :,
                    q_h * s_h : q_h * s_h + taps_h,
                    q_w * s_w : q_w * s_w + taps_w,
                    :,
                ]
                # (N, H, W, r_h, r_w, C) -> (N, H, r_h, W, r_w, C)
                slab = torch.permute(slab, (0, 1, 3, 2, 4, 5))
                # Missing phases (taps < s) are zero; shift by (q_h, q_w) slabs.
                pad = [
                    0,
                    0,
                    0,
                    s_w - taps_w,
                    q_w,
                    W_q - W - q_w,
                    0,
                    s_h - taps_h,
                    q_h,
                    H_q - H - q_h,
                ]
                if any(pad):
                    slab = torch.constant_pad_nd(slab, pad)
                slab = slab.reshape(N_b, H_q * s_h, W_q * s_w, C_b)
                if Q_h * Q_w == 1:
                    # A lone slab has no sum to materialize the crop. A negative
                    # constant_pad_nd crops into a fresh buffer instead (the
                    # Spyre lowering clones the slice); a trailing clone() or a
                    # zero bias add would be removed as a no-op before lowering.
                    crop = [
                        0,
                        C_keep - C_b,
                        -p_w,
                        p_w + W_out - W_q * s_w,
                        -p_h,
                        p_h + H_out - H_q * s_h,
                    ]
                    if any(crop):
                        slab = torch.constant_pad_nd(slab, crop)
                else:
                    slab = slab[:, p_h : p_h + H_out, p_w : p_w + W_out, :C_keep]
                out = slab if out is None else out + slab
        assert out is not None
        return out

    # Bytes per (image, output channel) of the largest per-band buffer: the cols
    # matmul output (H*W*kH*kW) or a padded slab (H_q*s_h * W_q*s_w).
    per_image_channel = max(H * W * K_h * K_w, H_q * s_h * W_q * s_w)
    per_image_channel *= input.element_size()
    if N * C_out_p * per_image_channel <= _CONV_IM2COL_BAND_BYTES:
        out = col2im(x_cl, w_cl, C_out)
    else:
        # Whole-stick channel bands (the stick is C_out); if one stick of all N
        # images is still too large, band the images too.
        sticks_per_band = _CONV_IM2COL_BAND_BYTES // (N * eps * per_image_channel)
        if sticks_per_band >= 1:
            N_band, C_band = N, min(C_out_p, sticks_per_band * eps)
        else:
            N_band = _CONV_IM2COL_BAND_BYTES // (eps * per_image_channel)
            C_band = eps
            if N_band < 1:
                raise Unsupported(
                    f"{op_name}: one image x one {eps}-channel band needs "
                    f"{eps * per_image_channel} bytes, over the "
                    f"{_CONV_IM2COL_BAND_BYTES}-byte band limit (input "
                    f"{H}x{W}, kernel {K_h}x{K_w}, stride {s_h}x{s_w})"
                )
        image_bands = []
        for n0 in range(0, N, N_band):
            x_b = x_cl[n0 : n0 + N_band]
            channel_bands = [
                col2im(x_b, w_cl[..., c0 : c0 + C_band], min(C_band, C_out_p - c0))
                for c0 in range(0, C_out_p, C_band)
            ]
            image_bands.append(
                torch.cat(channel_bands, dim=-1)
                if len(channel_bands) > 1
                else channel_bands[0]
            )
        out = torch.cat(image_bands, dim=0) if len(image_bands) > 1 else image_bands[0]
        if C_out_p != C_out:
            out = torch.constant_pad_nd(out, (0, C_out - C_out_p))

    if bias is not None:
        out = out + bias
    return torch.permute(out, (0, 3, 1, 2))


# Per-band byte limit for the im2col and matmul-output buffers of
# _conv2d_im2col_matmul. Each band stays well inside the 256 MiB per-core span
# limit, which the full im2col of a large patch-embed conv exceeds.
_CONV_IM2COL_BAND_BYTES = 64 << 20


def _conv2d_im2col_matmul(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
    groups: int,
) -> torch.Tensor:
    """2D convolution as an on-device channel-last im2col and one matmul.

    Every step is a view, pad, permute or cat that lowers on the device, so
    there is no CPU fallback. A tap (one kernel position (a, b)) can be read as
    a plain view only along a dim that is not the stick, because slicing the
    stick dim shifts elements across sticks. So the taps are gathered in two
    phases, each with a different dim on the stick: the W taps while H is the
    stick, then the H taps after the channels have become the stick.

    1. Transpose the input to (N, C, W, H) and pad W. Viewing the padded W as
       (Wq, sW) turns tap ``b``, at column ``sW*ow + dW*b``, into the slice
       ``[q:q+W_out]`` of phase ``r``, where ``q, r = divmod(dW*b, sW)``.
       Concatenating the kW taps on the channel dim gives (N, kW*C, W_out, H).
    2. Pad kW*C to a whole number of sticks, C1, and go channel-last:
       (N, H, W_out, C1). The H taps are then concatenated on the stick in whole
       C1 chunks, so no copy lands at a partial-stick offset.
    3. Multiply the (M, kH*C1) im2col by a (kH*C1, C_out) weight built in the
       same tap order. Each band of output rows stays under
       _CONV_IM2COL_BAND_BYTES.

    The weight is a real 2-D buffer built with a cat: viewing a contiguous
    (kH, kW*C, C_out) as (K, C_out) gives the matmul a K that spans two device
    dims, which batchmatmul rejects. A grouped conv runs as one dense conv
    whose weight is zero outside each group's diagonal block.

    When H is 1 (conv1d), the transpose in step 1 would put a one-element dim on
    the stick. Then each tap's channels are padded to a whole stick instead,
    and both tap gathers run channel-last.

    Returns a logical NCHW tensor whose storage is channel-last.
    """
    N, C, H, W = input.shape
    C_out, C_in_per_group, K_h, K_w = weight.shape
    stride_h, stride_w = stride
    pad_h, pad_w = padding
    dil_h, dil_w = dilation
    # A whole fp16/bf16 stick, and two fp32 sticks. get_elem_in_stick cannot
    # be traced here.
    stick = STICK

    if groups != 1:
        C_out_per_group = C_out // groups
        weight = torch.cat(
            [
                torch.constant_pad_nd(
                    weight[g * C_out_per_group : (g + 1) * C_out_per_group],
                    (0, 0, 0, 0, g * C_in_per_group, C - (g + 1) * C_in_per_group),
                )
                for g in range(groups)
            ],
            dim=0,
        )

    H_out = (H + 2 * pad_h - dil_h * (K_h - 1) - 1) // stride_h + 1
    W_out = (W + 2 * pad_w - dil_w * (K_w - 1) - 1) // stride_w + 1
    # Padded extents: whole strides covering the input and every tap.
    Hq = max(-(-(H + 2 * pad_h) // stride_h), H_out + dil_h * (K_h - 1) // stride_h)
    Wq = max(-(-(W + 2 * pad_w) // stride_w), W_out + dil_w * (K_w - 1) // stride_w)
    C_out_p = _round_up(C_out, stick)
    if C_out_p != C_out:
        weight = torch.constant_pad_nd(weight, (0, 0, 0, 0, 0, 0, 0, C_out_p - C_out))

    if H == 1:
        # Pad C to a whole stick, so each tap is C1 = C_p channels.
        C_p = _round_up(C, stick)
        x = input
        if C_p != C:
            x = torch.constant_pad_nd(x, (0, 0, 0, 0, 0, C_p - C))
            weight = torch.constant_pad_nd(weight, (0, 0, 0, 0, 0, C_p - C))
        # contiguous(): with zero spatial padding the pad below is dropped, and
        # the tap views must then not read through a W-stick permuted view.
        x = x.permute(0, 2, 3, 1).contiguous()
        x = torch.constant_pad_nd(
            x,
            (0, 0, pad_w, Wq * stride_w - W - pad_w, pad_h, Hq * stride_h - H - pad_h),
        )
        xv = x.view(N, Hq * stride_h, Wq, stride_w, C_p)
        cols = []
        for b in range(K_w):
            q, r = divmod(dil_w * b, stride_w)
            cols.append(xv[:, :, q : q + W_out, r, :])
        t = torch.cat(cols, dim=-1) if K_w > 1 else cols[0]
        C1 = K_w * C_p
        tv = t.view(N, Hq, stride_h, W_out, C1)
        w_cl = weight.permute(2, 3, 1, 0).contiguous().view(K_h, C1, C_out_p)
    else:
        C1 = _round_up(K_w * C, stick)
        # The W taps read through the input's own H stick, whose device size is
        # the padded extent rounded up to a stick; keep that a whole number of
        # strides.
        if _round_up(Wq * stride_w, stick) % stride_w:
            Wq = _round_up(Wq * stride_w, math.lcm(stick, stride_w)) // stride_w
        if _round_up(Hq * stride_h, stick) % stride_h:
            Hq = _round_up(Hq * stride_h, math.lcm(stick, stride_h)) // stride_h
        xt = input.transpose(2, 3).contiguous()  # (N, C, W, H)
        xt = torch.constant_pad_nd(xt, (0, 0, pad_w, Wq * stride_w - W - pad_w))
        xv = xt.view(N, C, Wq, stride_w, H)
        cols = []
        for b in range(K_w):
            q, r = divmod(dil_w * b, stride_w)
            cols.append(xv[:, :, q : q + W_out, r, :])
        t = torch.cat(cols, dim=1) if K_w > 1 else cols[0]  # (N, kW*C, W_out, H)
        t = torch.constant_pad_nd(t, (0, 0, 0, 0, 0, C1 - K_w * C))
        tc = t.permute(0, 3, 2, 1).contiguous()  # (N, H, W_out, C1)
        tc = torch.constant_pad_nd(tc, (0, 0, 0, 0, pad_h, Hq * stride_h - H - pad_h))
        tv = tc.view(N, Hq, stride_h, W_out, C1)
        w_cl = weight.permute(2, 3, 1, 0).contiguous().view(K_h, K_w * C, C_out_p)
        w_cl = torch.constant_pad_nd(w_cl, (0, 0, 0, C1 - K_w * C))

    K = K_h * C1
    if K_h > 1:
        weight_2d = torch.cat([w_cl[a] for a in range(K_h)], dim=0)
    else:
        # w_cl[0] can still be a view that merges (K_w, C) into K, leaving K two
        # device dims: always when H == 1, and when H > 1 if K_w * C is whole
        # sticks so the pad above is dropped. batchmatmul rejects such a K once
        # C_out is more than one stick (out_reuse_dim.size() == 1). A clone of a
        # contiguous view is dropped too, so pad and slice to write it through
        # a real kernel.
        weight_2d = torch.constant_pad_nd(w_cl[0], (0, 0, 0, stick))[:C1]

    band_bytes = N * W_out * max(K, C_out_p) * input.element_size()
    rows_per_band = max(1, min(H_out, _CONV_IM2COL_BAND_BYTES // band_bytes))
    bands = []
    for h0 in range(0, H_out, rows_per_band):
        rows = min(rows_per_band, H_out - h0)
        taps = []
        for a in range(K_h):
            q, r = divmod(dil_h * a, stride_h)
            taps.append(tv[:, q + h0 : q + h0 + rows, r])
        patches = torch.cat(taps, dim=-1) if K_h > 1 else taps[0].contiguous()
        band = torch.matmul(patches.reshape(N * rows * W_out, K), weight_2d)
        bands.append(band.view(N, rows, W_out, C_out_p))
    output = torch.cat(bands, dim=1) if len(bands) > 1 else bands[0]
    if C_out_p != C_out:
        output = torch.constant_pad_nd(output, (0, C_out - C_out_p))
    if bias is not None:
        output = output + bias
    return output.permute(0, 3, 1, 2)


@register_spyre_decompositions([torch.ops.aten.convolution.default])
def conv2d_via_bmm_decomp(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    stride: list[int],
    padding: list[int],
    dilation: list[int],
    transposed: bool,
    output_padding: list[int],
    groups: int,
) -> torch.Tensor:
    """
    Decompose 2D convolution into an on-device im2col and one matrix
    multiplication (see _conv2d_im2col_matmul).
    For depthwise convolutions (C_in = groups = C_out), invoke torch.spyre.conv2d directly.
    """
    # When the direct-lowering flag is on and the case is supported, decline the
    # decomposition (return NotImplemented) so aten.convolution.default survives
    # in the FX/AOT graph and reaches the Spyre lowering (lower_convolution),
    # which emits a native conv2d SDSC. Unsupported cases (grouped/transposed/
    # non-fp16) fall through and decompose to im2col+matmul as before. This is
    # the compile-path target; the flag defaults off so eager and default
    # compile behavior are unchanged.
    #
    # NOTE: this first call passes the *original* input shape, so for a
    # 5-dimensional (Conv3D) input it always returns False -- _is_direct_conv_
    # supported gates on len(input_shape) in (3, 4). The direct deferral for a
    # temporal-1 Conv3D is decided later, by the *second* call below on the
    # folded 4D shapes; here a 5D input simply proceeds into the fold branch.
    if _will_lower_conv2d_direct(
        input.shape,
        input.dtype,
        weight.shape,
        stride,
        transposed,
        output_padding,
        padding,
        dilation,
        groups,
    ):
        return NotImplemented

    if transposed:
        if input.dim() == 3:
            # conv_transpose1d: a unit-height conv_transpose2d.
            return conv_transpose2d_via_matmul_col2im(
                input.unsqueeze(2),
                weight.unsqueeze(2),
                bias,
                [1, stride[0]],
                [0, padding[0]],
                [1, dilation[0]],
                [0, output_padding[0]],
                groups,
                op_name="conv_transpose1d",
            ).squeeze(2)
        if input.dim() != 4:
            raise Unsupported(
                f"conv_transpose: expected 3D or 4D input, got {input.dim()}D"
            )
        return conv_transpose2d_via_matmul_col2im(
            input, weight, bias, stride, padding, dilation, output_padding, groups
        )

    if any(op != 0 for op in output_padding):
        raise Unsupported("conv2d_via_bmm: output_padding not supported")

    # conv1d (rank-3 activation) splits by whether it is depthwise.
    #
    # Depthwise goes to spyre.conv2d, which handles a rank-3 activation natively.
    #
    # The general case (C_in != C_out, or any grouping that is not depthwise) is
    # direct-lowered at rank 3 too when _is_direct_conv_supported accepts it.
    #
    # This function is reached only when direct lowering returns NotImplemented
    #
    # That leaves the im2col+matmul fallback, which needs rank 4, so needed expansion
    # is performed via unsqueeze.
    if input.dim() == 3:
        C_in = input.shape[1]
        C_out = weight.shape[0]
        if C_in == groups == C_out:
            return torch.ops.spyre.conv2d_with_bias(
                input, weight, bias, stride, padding, dilation, groups
            )
        if len(stride) != 1 or len(padding) != 1 or len(dilation) != 1:
            raise Unsupported(
                f"conv2d_via_bmm: conv1d expects 1-element stride/padding/"
                f"dilation, got stride={stride}, padding={padding}, "
                f"dilation={dilation}"
            )
        # `input` is the aten.conv2d schema's parameter name, so it is kept.
        input = input.unsqueeze(2)  # NOSONAR
        weight = weight.unsqueeze(2)
        stride = [1, stride[0]]
        padding = [0, padding[0]]
        dilation = [1, dilation[0]]
        # The trailing reshape below restores rank 4 as (N, C_out, 1, W_out);
        # squeeze the degenerate height back out so the result matches the
        # rank-3 shape aten.convolution promises for a 1-D conv.
        return conv2d_via_bmm_decomp(
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
        ).squeeze(2)
    if input.dim() == 5:
        # A Conv3D with a unit temporal (depth) kernel is a *batched* Conv2d:
        # with kD == 1 (and unit depth stride, zero depth pad, unit depth
        # dilation) every depth slice is convolved independently with the same
        # [C_out, C_in, kH, kW] weight. So fold D into the batch dim, run the
        # ordinary 2D conv, and unfold:
        #     (N, C, D, H, W) -> (N*D, C, H, W) -> conv2d -> unfold back.
        # The folded op is a plain aten.convolution.default that the
        # decomposition table re-processes exactly like any 2D conv: with the
        # direct-lowering flag on and a supported case it declines to the native
        # conv2d SDSC (lower_convolution / _is_direct_conv_supported); otherwise
        # -- the flag is off, or the case is outside the SDSC envelope, e.g. a
        # ViT patch-embed kernel (kH/kW > 3) or a non-stick-aligned C_in as in
        # Prithvi-EO-2.0's Conv3d(6->1024, kernel (1,16,16)) -- it decomposes to
        # im2col+matmul. Conv3D thus rides whichever 2D path fits, with no new
        # lowering, and the dim() == 5 guard means the folded 4D op never
        # re-triggers this branch (no infinite recursion).
        #
        # A non-temporal-1 Conv3D (kD > 1, or a non-trivial depth
        # stride/pad/dilation) is genuinely 3-D and out of scope here -- it
        # stays Unsupported.
        N, C_in, D, H_in, W_in = input.shape
        C_out, C_in_per_group, K_d, K_h, K_w = weight.shape
        if not (K_d == 1 and stride[0] == 1 and padding[0] == 0 and dilation[0] == 1):
            raise Unsupported(
                "conv2d_via_bmm: 3D convolution is only supported when the "
                "temporal (depth) kernel is 1 with unit depth stride, zero depth "
                f"padding and unit depth dilation (got kD={K_d}, "
                f"stride_d={stride[0]}, pad_d={padding[0]}, dil_d={dilation[0]})"
            )
        # Folding depth into batch merges N and D into one range (N*D). When both
        # are non-unit this merge cannot be expressed as a pure view: the direct
        # conv2d SDSC would then carry two outer ranges and codegen indexes past
        # its dim_labels (IndexError in parse_op_spec at superdsc.py). A size-1 N
        # or D merges for free (the fold degenerates to a squeeze), so N==1 (any
        # D -- e.g. Prithvi's 1x6x4x224x224 patch embed) and D==1 (any N) are
        # fine. Reject the N>1 AND D>1 case up front rather than materialising the
        # merge with an on-device relayout copy; it is not currently supported.
        if N > 1 and D > 1:
            raise Unsupported(
                "conv2d_via_bmm: temporal-1 Conv3D with both batch N>1 and "
                f"depth D>1 is not supported (got N={N}, D={D}); only N==1 "
                "(any D) or D==1 (any N) folds to a single batch range."
            )
        # A grouped (groups != 1) temporal-1 conv3d is NOT rejected: it folds
        # through into conv2d_via_bmm_decomp's grouped im2col+matmul branch. The
        # direct SDSC predicate requires groups==1, so a grouped conv predicts
        # will_direct=False -> folds row-major (W on the stick), exactly the
        # layout the 4D im2col path wants, and the recursive 4D conv lands in the
        # `groups != 1` grouped-matmul branch. Depthwise conv3d (the
        # C_in==groups==C_out sub-case, whose 4D exit is the channel-last
        # spyre.conv2d_with_bias SDSC) is never exercised through this fold, so
        # no depthwise carve-out is needed here; the binary will_direct layout
        # decision below matches the routing the grouped recursion takes.
        conv2d_stride = [stride[1], stride[2]]
        conv2d_padding = [padding[1], padding[2]]
        conv2d_dilation = [dilation[1], dilation[2]]

        # The two inner 2D paths want OPPOSITE activation layouts, so the fold
        # must lay the data out for whichever one the recursive 4D conv will
        # take. The direct conv2d SDSC contracts over C_in and needs C_in on the
        # Spyre stick (channel-last fold); the im2col+matmul path needs the
        # default row-major layout (W on the stick). Get it wrong and the conv
        # layout pass rejects the activation with an unrepresentable stick
        # expression -- a channel-last activation into im2col yields `2*d1 + d2`,
        # a row-major one into the direct path yields `d3 + d6`. Call the SAME
        # decision the recursion will make (_will_lower_conv2d_direct), passing the
        # *folded* 4D shapes it will see: not a copy of the predicate, the predicate
        # itself, so the fold and the 4D gate can never disagree.
        will_direct = _will_lower_conv2d_direct(
            (N * D, C_in, H_in, W_in),
            input.dtype,
            (C_out, C_in_per_group, K_h, K_w),
            conv2d_stride,
            transposed,
            [output_padding[1], output_padding[2]],
            conv2d_padding,
            conv2d_dilation,
            groups,
        )

        if will_direct:
            # Channel-last fold. The permute+contiguous physically lays the
            # tensor out channel-last (C innermost -> on the Spyre stick). The
            # following reshape only merges the two leading dims (N,D) / squeezes
            # the unit depth tap; it never touches the innermost (stick) dim, so
            # it is a pure view that lowers on-device -- no host round-trip. With
            # N>1 AND D>1 already rejected above, at most one of N,D is non-unit,
            # so the merge always degenerates to a squeeze (a true view) and no
            # on-device relayout copy is needed. Then expose the logical NCHW /
            # [C_out, C_in, kH, kW] shape with a permute VIEW, exactly the form
            # the 4D direct path receives its inputs (NHWC-contiguous viewed as
            # NCHW), so C_in / C_out stay on the stick.
            # activation (N,C,D,H,W) -> view (N,D,H,W,C) -> (N*D,H,W,C)
            #            -> view (N*D,C,H,W).
            x_cl = torch.permute(input, (0, 2, 3, 4, 1)).contiguous()
            x_cl = x_cl.reshape(N * D, H_in, W_in, C_in)
            x4 = torch.permute(x_cl, (0, 3, 1, 2))
            # weight (C_out,C_in,1,kH,kW) -> view (C_in,1,kH,kW,C_out)
            #        -> (C_in,kH,kW,C_out) -> view (C_out,C_in,kH,kW). Squeezing
            # the unit depth tap is a size-1 view; C_out stays on the stick.
            w_cl = torch.permute(weight, (1, 2, 3, 4, 0)).contiguous()
            w_cl = w_cl.reshape(C_in_per_group, K_h, K_w, C_out)
            w4 = torch.permute(w_cl, (3, 0, 1, 2))
        else:
            # Default row-major fold (W on the stick), the layout the im2col path
            # accepts. Permute D next to N and merge them into the batch. With
            # N>1 AND D>1 rejected above, the N*D merge is always a squeeze view.
            # activation (N,C,D,H,W) -> view (N,D,C,H,W) -> (N*D,C,H,W).
            x_dchw = torch.permute(input, (0, 2, 1, 3, 4)).contiguous()
            x4 = x_dchw.reshape(N * D, C_in, H_in, W_in)
            # weight (C_out,C_in,1,kH,kW) -> (C_out,C_in,kH,kW).
            w4 = weight.reshape(C_out, C_in_per_group, K_h, K_w)

        # Recurse into the 4D conv path; bias is added once, on the C_out dim,
        # inside the inner conv (folding D into the batch leaves C_out intact),
        # so it must NOT be re-added here.
        out4 = torch.ops.aten.convolution.default(
            x4,
            w4,
            bias,
            conv2d_stride,
            conv2d_padding,
            conv2d_dilation,
            False,
            [0, 0],
            groups,
        )
        # out4 is (N*D, C_out, H_out, W_out); read H_out/W_out back rather than
        # recomputing them from the conv geometry, then unfold in the matching
        # layout so the returned logical NCDHW tensor is correct either way.
        _, C_out_o, H_out, W_out = out4.shape
        # Both inner paths return out4 as logical NCHW over NHWC-contiguous
        # storage (C_out on the stick): the direct SDSC by construction, and
        # _conv2d_im2col_matmul because its matmul output is channel-last. Make
        # that explicit with a permute+contiguous, then split the leading N*D
        # back to N,D -- a stick-preserving view -- and permute to the logical
        # NCDHW result.
        # view (N*D,H_out,W_out,C_out) -> (N,D,H_out,W_out,C_out)
        # -> view (N,C_out,D,H_out,W_out).
        out_cl = torch.permute(out4, (0, 2, 3, 1)).contiguous()
        out_cl = out_cl.reshape(N, D, H_out, W_out, C_out_o)
        return torch.permute(out_cl, (0, 4, 1, 2, 3))

    if input.dim() != 4:
        raise Unsupported(f"conv2d_via_bmm: expected 4D input, got {input.dim()}D")

    N, C_in, H_in, W_in = input.shape
    C_out, C_in_per_group, K_h, K_w = weight.shape

    # For depthwise convolutions (C_in = groups = C_out), use torch.spyre.conv2d_with_bias
    if C_in == groups == C_out:
        return torch.ops.spyre.conv2d_with_bias(
            input, weight, bias, stride, padding, dilation, groups
        )

    if C_in != groups * C_in_per_group:
        raise Unsupported(
            f"conv2d_via_bmm: expect C_in == groups * C_in_per_group, got C_in: {C_in}, groups: {groups} C_in_per_group: {C_in_per_group}"
        )

    return _conv2d_im2col_matmul(
        input, weight, bias, stride[:2], padding[:2], dilation[:2], groups
    )


@register_spyre_decompositions([torch.ops.spyre.conv2d_with_bias.default])
def spyre_conv2d_with_bias_decomp(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
    groups: int,
) -> torch.Tensor:
    """
    Decompose torch.ops.spyre.conv2d_with_bias into:
      1. torch.ops.spyre.conv2d without bias
      2. Expand bias to (N, C_out, H_out, W_out) for broadcasting
      3. Add the bias to the output

    This keeps the spyre.conv2d lowering simple while supporting conv2d with bias.
    """
    # Call spyre.conv2d without bias
    output = torch.ops.spyre.conv2d(input, weight, stride, padding, dilation, groups)

    # If bias is present, add it
    if bias is not None:
        # Reshape bias to a channel vector with unit spatial dims, then expand to
        # the output shape; expanding before the add avoids stick layout issues.
        # The rank follows the output's: 4 for conv2d, 3 for a depthwise conv1d
        # so the shapes are built from output.shape.
        out_shape = list(output.shape)
        C_out = out_shape[1]
        bias_shape = [1, C_out] + [1] * (len(out_shape) - 2)
        bias_expanded = bias.reshape(bias_shape).expand(out_shape)
        output = output + bias_expanded

    return output


# Register decomposition for custom spyre op (not aten, so use decomp.register_decomposition directly)
@register_spyre_decompositions([torch.ops.spyre.dequantize_fp8_with_scale])
def dequantize_fp8_with_scale_decomp(
    input: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """
    Decompose dequantize_fp8_with_scale into:
    1. FP8→FP16 conversion using .to() (triggers fp8todl16 via dtype_ops)
    2. Multiply by scale

    This decomposition is executed during compilation and removes the custom op
    from the graph before lowering.
    """
    x_fp16 = input.to(torch.float16)
    return x_fp16 * scale


@register_spyre_decompositions([torch.ops.aten._scaled_mm.default])
def scaled_mm_decomp(
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    scale_a: torch.Tensor = None,
    scale_b: torch.Tensor = None,
    bias: torch.Tensor = None,
    scale_result: torch.Tensor = None,
    out_dtype: Optional[torch.dtype] = None,
    use_fast_accum: bool = False,
) -> torch.Tensor:
    """
    Decompose _scaled_mm into:
    1. Raw FP8 matmul via spyre.scaled_mm (no scale/bias applied)
    2. Multiply by scale_a, if present
    3. Multiply by scale_b, if present
    4. Add bias, if present

    This decomposition is executed during compilation and keeps scale/bias
    arithmetic out of lower_scaled_mm's matmul lowering - the same
    separation dequantize_fp8_with_scale_decomp uses for its FP8->FP16
    conversion.
    """
    result = torch.ops.spyre.scaled_mm(mat1, mat2, out_dtype=out_dtype)

    if scale_a is not None:
        result = result * scale_a
    if scale_b is not None:
        result = result * scale_b
    if bias is not None:
        result = result + bias

    if scale_result is not None:
        logger.warning("scale_result parameter in _scaled_mm is not yet supported")
    if use_fast_accum:
        logger.warning("use_fast_accum parameter in _scaled_mm is not yet supported")

    return result


@register_spyre_decompositions([torch.ops.spyre.scaled_bmm])
def scaled_bmm_decomp(
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    scale_a: torch.Tensor = None,
    scale_b: torch.Tensor = None,
    out_dtype: Optional[torch.dtype] = None,
    use_fast_accum: bool = False,
) -> torch.Tensor:
    """
    Decompose spyre.scaled_bmm into:
    1. Raw FP8 batched matmul via spyre.bmm_fp8 (no scales applied)
    2. Multiply by scale_a, if present
    3. Multiply by scale_b, if present

    The batched counterpart of scaled_mm_decomp: it keeps the scale arithmetic
    out of lower_bmm_fp8's matmul lowering, the same separation
    dequantize_fp8_with_scale_decomp uses for its FP8->FP16 conversion.
    """
    result = torch.ops.spyre.bmm_fp8(mat1, mat2, out_dtype=out_dtype)

    if scale_a is not None:
        result = result * scale_a
    if scale_b is not None:
        result = result * scale_b

    if use_fast_accum:
        # Spyre has no fast 8-bit accumulation path
        logger.warning("use_fast_accum parameter in scaled_bmm is not supported")

    return result


def _scalar_operand(value, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """``value`` as a 0-dim tensor, for an op that takes no scalar operand.

    The op reads it broadcast, so filling it is a one-stick write, where a
    tensor of the op's shape would be a full write and a full read.
    """
    return torch.full([], value, dtype=dtype, device=device)


@register_spyre_decompositions([torch.ops.aten.where.ScalarOther])
def where_scalar_other_decomp(condition, self, other):
    return torch.ops.aten.where.self(
        condition, self, _scalar_operand(other, self.dtype, self.device)
    )


@register_spyre_decompositions([torch.ops.aten.where.ScalarSelf])
def where_scalar_self_decomp(condition, self, other):
    return torch.ops.aten.where.self(
        condition, _scalar_operand(self, other.dtype, other.device), other
    )


@register_spyre_decompositions([torch.ops.aten.where.Scalar])
def where_scalar_decomp(condition, self, other):
    # Derive the natural dtype from the two scalar values
    # lower_where handles any necessary promotion for hardware
    dtype = torch.result_type(self, other)
    self_t = _scalar_operand(self, dtype, condition.device)
    other_t = _scalar_operand(other, dtype, condition.device)
    return torch.ops.aten.where.self(condition, self_t, other_t)


def _quantize_fp8_clamped_input(
    input: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Compute clamped input scaled for FP8 quantization.

    On Spyre hardware, reciprocal(0.0) produces NaN instead of +inf.
    To prevent NaN propagation when scale=0, use safe reciprocal so that
    scaled inputs remain finite and dequantization by scale=0 correctly
    evaluates to 0.0 (see #3037).
    """
    safe_recip = torch.where(scale == 0, 1.0, torch.reciprocal(scale))
    x_scaled = input * safe_recip
    return torch.ops.spyre.clamp(x_scaled, FP8_E4M3FN_MIN, FP8_E4M3FN_MAX)


@register_spyre_decompositions([torch.ops.spyre.quantize_fp8_with_scale])
def spyre_quantize_fp8_with_scale(
    input: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    x_clamped = _quantize_fp8_clamped_input(input, scale)
    return torch.ops.spyre.qfp8ch(x_clamped)


@register_spyre_decompositions([torch.ops.spyre.quantize_weight_fp8_with_scale])
def spyre_quantize_weight_fp8_with_scale(
    input: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    x_clamped = _quantize_fp8_clamped_input(input, scale)
    return torch.ops.spyre.qfp8wt(x_clamped)


@register_spyre_decompositions([torch.ops.aten.flip.default])
def spyre_flip(input: torch.Tensor, dims: Sequence[int]) -> torch.Tensor:
    """Reverse ``input`` along each dim in ``dims`` using gathers.

    Inductor's default decomposition of ``aten.flip`` is ``prims.rev``, whose
    index expression walks the reversed dim backwards (``N - 1 - i``). Device
    coordinates can only ascend, so that form is not lowerable on Spyre —
    ``compute_coordinates`` rejects it. The same reversal expressed as an
    ``index_select`` with a descending index tensor is an ordinary gather,
    which the backend does support: the descending order lives in the index
    *values* rather than in the access pattern.

    Registering the aten op also installs the PrivateUse1 kernel, so this is
    what eager ``Tensor.flip`` dispatches to as well (there is no
    ``aten::flip`` kernel for Spyre otherwise).
    """
    # Replacing the op means aten.flip's own argument validation no longer
    # runs, so repeat it here rather than silently accepting a program aten
    # rejects. Out-of-range dims still raise from ``size()`` below.
    seen: set[int] = set()
    for dim in dims:
        normalized = dim + input.dim() if dim < 0 else dim
        if normalized in seen:
            raise RuntimeError(
                f"dim {normalized} appears multiple times in the list of dims"
            )
        seen.add(normalized)

    out = input
    reversed_any = False
    for dim in dims:
        # A 0-d tensor accepts flip(0) and is its own reversal; ``size(0)``
        # would raise on it, so skip before asking.
        size = 1 if input.dim() == 0 else out.size(dim)
        if size <= 1:
            # A dim of size 0 or 1 is its own reversal; index_select would
            # still work, but skipping avoids an empty/degenerate gather.
            continue
        index = torch.arange(size - 1, -1, -1, device=out.device, dtype=torch.int32)
        out = torch.index_select(out, dim, index)
        reversed_any = True
    # aten.flip always returns a fresh tensor; clone so the no-op case does
    # not alias its input.
    return out if reversed_any else out.clone()


def _promote_bool_dividend(
    a: TensorLikeType | NumberType, b: TensorLikeType | NumberType
) -> TensorLikeType | NumberType:
    """Cast a bool tensor dividend to the result dtype: x - q * y rejects bool."""
    if isinstance(a, torch.Tensor) and a.dtype == torch.bool:
        return a.to(torch.result_type(a, b))
    return a


@register_spyre_decompositions([torch.ops.aten.fmod.Tensor, torch.ops.aten.fmod.Scalar])
def spyre_fmod(
    a: TensorLikeType | NumberType, b: TensorLikeType | NumberType
) -> torch.Tensor:
    a = _promote_bool_dividend(a, b)
    return a - torch.div(a, b, rounding_mode="trunc") * b


@register_spyre_decompositions(
    [
        torch.ops.aten.remainder.Tensor,
        torch.ops.aten.remainder.Scalar,
        torch.ops.aten.remainder.Scalar_Tensor,
    ]
)
def spyre_remainder(
    a: TensorLikeType | NumberType, b: TensorLikeType | NumberType
) -> torch.Tensor:
    if not isinstance(a, torch.Tensor):
        # Scalar_Tensor (``5 % x``): torch.div takes no scalar dividend, so
        # pass it as a 0-dim tensor in the promoted dtype, read broadcast.
        a = _scalar_operand(a, torch.result_type(a, b), b.device)
    a = _promote_bool_dividend(a, b)
    return a - torch.div(a, b, rounding_mode="floor") * b


@register_spyre_decompositions(
    [torch.ops.aten.all.default, torch.ops.aten.all.dim, torch.ops.aten.all.dims]
)
def spyre_all(
    input: torch.Tensor,
    dim=None,
    keepdim: bool = False,
) -> torch.Tensor:
    # Convert bool to float16 if needed
    if input.dtype is torch.bool:
        tmp = input.to(torch.float16)
    else:
        tmp = input

    tmp = torch.abs(tmp)
    result = torch.amin(tmp, dim=dim, keepdim=keepdim)

    return result.to(torch.bool)


def _masked_scatter_reject_reason(
    self: torch.Tensor,
    mask: torch.Tensor,
    source: torch.Tensor,
) -> Optional[str]:
    """Why ``masked_scatter`` cannot use the row-level path here, or ``None`` if it can.

    The mask must select whole rows: constant across the last (column) dim, with
    every other dim matching ``self`` so there is exactly one mask bool per row.
    That covers both spellings PyTorch may hand us for a row-broadcast mask, which
    the body collapses identically via ``mask[..., 0]``:
      * un-expanded -- the last dim is literally ``1`` (e.g. ``[B, S, 1]``); or
      * expanded    -- the last dim is ``cols`` but broadcast (``stride(-1) == 0``).

    Checks are ordered cheapest/most-general to most-specific:
      1. Rank guards (no device_layout access needed).
      2. Leading-dim equality (one mask entry per row).
      3. Degenerate column guard (cols <= 1 is not a meaningful row).
      4. Source column alignment.
      5. Per-row last-dim check (the structural row-level requirement).
    """
    if self.dim() < 2 or source.dim() < 2 or mask.dim() != self.dim():
        return f"rank: self={self.dim()} mask={mask.dim()} source={source.dim()}"
    # One mask entry per row: every dim but the last must match self exactly, so
    # mask[..., 0] has exactly `rows` elements. (The last dim may differ: it is
    # either a literal 1 or a broadcast of cols -- checked below.)
    if tuple(mask.shape[:-1]) != tuple(self.shape[:-1]):
        return (
            f"mask leading dims {tuple(mask.shape[:-1])} != self "
            f"{tuple(self.shape[:-1])}"
        )
    cols = self.shape[-1]
    # cols <= 1 is a degenerate row that offers no block-per-row equivalence.
    if cols <= 1:
        return f"degenerate last dim: cols={cols}"
    if source.shape[-1] != cols:
        return f"source last dim {source.shape[-1]} != self last dim {cols}"
    # Per-row means the mask is constant across the last dim. Accept a literal
    # size-1 last dim (un-expanded) or a broadcast last dim (stride 0); reject a
    # genuinely per-element mask (last dim cols with a non-zero stride).
    if mask.shape[-1] != 1 and mask.stride(-1) != 0:
        return (
            f"mask is not per-row in its last dim (shape {tuple(mask.shape)}, "
            f"stride {tuple(mask.stride())})"
        )
    return None


@register_spyre_decompositions([torch.ops.aten.masked_scatter.default])
def spyre_masked_scatter(
    self: torch.Tensor,
    mask: torch.Tensor,
    source: torch.Tensor,
) -> torch.Tensor:
    """`masked_scatter` for a mask that is broadcast along the last dim.

    Such a mask (`stride(-1) == 0` -- e.g. an attention mask `[B, S]`
    expanded to `[B, S, C]`) selects *whole rows*: row `i`, if selected,
    consumes exactly one contiguous `C`-element block of `source`, i.e. one
    whole row of `source.reshape(-1, C)`. The gather is then
    `source_2d[row_idx]` -- a 1D index into the row dim of a 2D source, which
    is a plain stick gather.

    Any other mask makes this an element-level op, which Spyre cannot express:
    the index would have to address an element inside a *packed* 1D source, and
    a lane within a stick is not addressable. Exploding the source to one
    element per stick does not help -- that splits every stick 64 ways, an
    element scatter the backend cannot lower. So the generic form is rejected
    here rather than emitting a gather that fails deeper in layout propagation.
    """
    reason = _masked_scatter_reject_reason(self, mask, source)
    if reason is not None:
        raise Unsupported(
            f"masked_scatter needs a mask broadcast along the last dim so it "
            f"selects whole rows ({reason}). An element-level masked_scatter "
            f"would gather individual elements from a packed 1D source, and a "
            f"lane within a stick is not addressable on Spyre."
        )

    cols = self.shape[-1]
    rows = self.numel() // cols
    # Collapse the broadcast dim: one bool per row.
    mask_row = mask[..., 0].reshape(rows)
    source_2d = source.reshape(-1, cols)
    # masked_scatter requires source.numel() >= mask.sum(). For a whole-row
    # mask, source_2d needs at least as many rows as there are selected rows.
    torch._assert_async(
        mask_row.sum() <= source_2d.shape[0],
        "masked_scatter: source is too short -- it has fewer rows than the "
        "number of selected (True) mask rows.",
    )
    # Row i reads source row (prefix-count of selected rows - 1). An unselected
    # row reads the last selected row before it, or -1 before the first one;
    # clamping to 0 keeps every index in bounds, and the where discards what the
    # unselected rows read. Done in fp32: Spyre has no usable int `clip`, int32
    # sub/mul are unsupported, and fp16 loses large indices.
    pos = mask_row.cumsum(0).to(torch.float32) - 1.0
    row_idx = pos.clamp(min=0.0).to(torch.int64)
    # The gather stays 2D (its args are indirect, so the pointwise dim_order
    # projection skips them), but the `where` must stay at `self`'s rank:
    # that projection computes `rank_diff = len(output) - len(arg)` and only
    # handles inputs of *lower* rank. A lower-rank output against the full-rank
    # ND mask gives rank_diff < 0, which shifts dims the wrong way and builds a
    # layout whose dim_order rank no longer matches host_size ("Incompatible
    # host_size and dim_order"). Reshaping back to ND keeps every `where`
    # input rank-aligned with the output.
    gathered = source_2d[row_idx].reshape(self.shape)
    return torch.where(mask, gathered, self)


@register_spyre_decompositions([torch.ops.aten.index_add.default])
def spyre_index_add(
    self: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    source: torch.Tensor,
    *,
    alpha: Union[int, float] = 1,
) -> torch.Tensor:
    """`index_add` as gather + add + overwrite-scatter, fully on device.

    `out.index_add_(dim, index, source * alpha)` is a read-modify-write:
    read the current values at the target slots, add the (scaled) source, and
    write them back, using primitives Spyre runs on the indirect-access engine:

      * `index_select`  -> on-device indirect gather
      * `index_put`     -> on-device indirect overwrite store

    PRECONDITION -- `index` must contain NO DUPLICATE values. A read-modify-
    write cannot sum colliding writes: every duplicate reads the same old value
    and the overwrite store keeps only the last writer, so duplicate indices are
    SILENTLY WRONG.
    """
    dim = dim % self.dim()
    if alpha != 1:
        source = source * alpha
    # Read current destination values, then add the source onto them.
    gathered = torch.index_select(self, dim, index)
    updated = gathered + source
    indices: list[Optional[torch.Tensor]] = [None] * dim + [index]
    # The aten overload takes the schema's ``Tensor?[]``; the torch.index_put
    # binding demands a TensorList and rejects a None that selects a whole dim.
    return torch.ops.aten.index_put.default(self, indices, updated, accumulate=False)


_INDEX_REDUCE_TYPES = ("prod", "mean", "amax", "amin")
_INDEX_REDUCE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@register_spyre_decompositions([torch.ops.aten.index_reduce.default])
def spyre_index_reduce(
    self: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    source: torch.Tensor,
    reduce: str,
    *,
    include_self: bool = True,
) -> torch.Tensor:
    """``index_reduce`` for unique indices as gather + combine + overwrite.

    Upstream Inductor lowers ``mean`` through ``index_add`` and falls back to
    the (missing) eager kernel for ``prod`` / ``amax`` / ``amin``. With unique
    indices each slot receives at most one source slice, so a plain
    read-modify-write is exact -- the same pattern as :func:`spyre_index_add`::

        gathered = self[index]                      # include_self only
        final    = reduce(gathered, source)         # or source itself
        out      = index_put(self, index, final)    # overwrite

    PRECONDITION -- ``index`` must contain NO DUPLICATE values. Spyre's
    indirect store only overwrites, so colliding writes keep just one source
    slice and the result is SILENTLY WRONG. It cannot be detected on device:
    ``torch._assert_async`` does not fire on Spyre. Once the backend gains a
    combining scatter (max / min / prod / add on collision), duplicates can be
    handled here by scattering ``source`` with that reduce instead.

    Only a non-stick ``dim`` is supported: the gather/scatter along the last
    dim does not lower (the same limit as ``index_copy``, #4404).
    """
    if reduce not in _INDEX_REDUCE_TYPES:
        raise RuntimeError(
            f"index_reduce(): Expected reduce to be one of prod, mean, amax or "
            f"amin but got {reduce}."
        )
    dtype = self.dtype
    if dtype not in _INDEX_REDUCE_DTYPES:
        raise Unsupported(
            f"index_reduce on {dtype}: only float16, bfloat16 and float32"
        )
    if source.dtype != dtype:
        raise RuntimeError(
            f"index_reduce_(): self ({dtype}) and source ({source.dtype}) must "
            f"have the same scalar type"
        )
    if index.dim() > 1:
        raise RuntimeError("index_reduce_(): Index is supposed to be a vector")
    ndim = self.dim()
    if ndim == 0:
        raise Unsupported("index_reduce on a 0-d tensor")
    dim = dim % ndim
    if dim == ndim - 1:
        raise Unsupported(
            "index_reduce along the stick (last) dim: its gather/scatter along "
            "the stick does not lower on Spyre (#4404)"
        )
    if index.numel() == 0 or self.numel() == 0:
        return self.clone()

    if include_self:
        gathered = torch.index_select(self, dim, index)
        if reduce == "amax":
            final = torch.maximum(gathered, source)
        elif reduce == "amin":
            final = torch.minimum(gathered, source)
        elif reduce == "prod":
            final = gathered * source
        else:  # mean of self and one source slice
            final = (gathered + source) / 2.0
    else:
        # One source slice per slot: its amax / amin / prod / mean is itself.
        final = source
    indices: list[Optional[torch.Tensor]] = [None] * dim + [index]
    # The aten op, not torch.index_put: only it accepts None placeholders for
    # the leading dims when called eagerly.
    return torch.ops.aten.index_put.default(self, indices, final, False)


@register_spyre_decompositions([torch.ops.aten.index_reduce_.default])
def spyre_index_reduce_(
    self: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    source: torch.Tensor,
    reduce: str,
    *,
    include_self: bool = True,
) -> torch.Tensor:
    """In-place ``index_reduce_``: compute :func:`spyre_index_reduce`, copy back."""
    return self.copy_(
        spyre_index_reduce(self, dim, index, source, reduce, include_self=include_self)
    )


def _grouped_mm_capacity(n: int, num_experts: int) -> int:
    """Static per-expert capacity: 2 * ceil_to_64(n / num_experts), clamped to [64, n].

    Computed from static shapes only so the decomposition stays traceable.
    compute_grouped_mm_routing_tables raises at runtime if any segment exceeds it.
    """
    per_expert = (n + num_experts - 1) // num_experts
    return max(64, min(n, ((per_expert + 63) // 64) * 64 * 2))


@register_spyre_decompositions([torch.ops.aten._grouped_mm.default])
def spyre_grouped_mm(
    self: torch.Tensor,
    mat2: torch.Tensor,
    offs: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Decomposition of aten._grouped_mm covering all 4 upstream shape variants:

    1. 2D x 3D with offs (mat_a [T, K] x mat_b [E, K, N]):
       On-device Pack (index_select) -> Direct 3D BMM [E, capacity, K] @ [E, K, N]
       -> On-device Unpack (index_select) -> out [T, N].
    2. 3D x 3D without offs (mat_a [E, M, K] x mat_b [E, K, N]):
       Direct 3D BMM -> out [E, M, N].
    3. 3D x 2D with offs (mat_a [E, M, K] x mat_b [K, T]):
       On-device Pack (index_select) -> Direct 3D BMM [E, M, K] @ [E, K, capacity]
       -> On-device Unpack (index_select) -> out [M, T].
    4. 2D x 2D with offs (mat_a [M, K_total] x mat_b [K_total, N]):
       On-device Pack along reduction dim K -> Direct 3D BMM [E, M, capacity] @ [E, capacity, N]
       -> out [E, M, N].

    Scope and known limitations:
      * BF16 only (upstream's meta rejects bias, a non-default out_dtype, and
        fp16 off CUDA).
      * `offs` must be a Spyre tensor. Eager calls with a CPU `offs` are
        rejected by `_OPWrapper`'s device check (upstream accepted them).
      * Per-expert capacity is static: 2 * ceil_to_64(n / num_experts),
        clamped to [64, n]. A segment larger than that raises RuntimeError in
        compute_grouped_mm_routing_tables; see #5534.
    """
    # Upstream's meta rejects bias and any out_dtype other than the input dtype
    # for the dtypes Spyre supports (bf16), so these are never legitimately set.
    assert bias is None, "Spyre grouped_mm does not support bias"
    assert out_dtype is None or out_dtype == self.dtype, (
        "Spyre grouped_mm does not support out_dtype != input dtype"
    )

    a_is_2d = self.dim() == 2
    b_is_2d = mat2.dim() == 2

    if a_is_2d and not b_is_2d:
        assert offs is not None, "2D x 3D grouped_mm requires offs"
        total_tokens: int = self.shape[0]
        K: int = self.shape[1]
        num_experts: int = mat2.shape[0]
        N: int = mat2.shape[-1]

        capacity = _grouped_mm_capacity(total_tokens, num_experts)

        packed = torch.ops.spyre.compute_grouped_mm_routing_tables(
            offs, total_tokens, num_experts, capacity
        )
        src_indices = packed[: num_experts * capacity]
        dst_indices = packed[num_experts * capacity :]

        zero_row = torch.zeros(1, K, dtype=self.dtype, device=self.device)
        self_with_zero = torch.cat([self, zero_row], dim=0)
        padded_a = torch.index_select(self_with_zero, 0, src_indices).reshape(
            num_experts, capacity, K
        )

        padded_out = torch.bmm(padded_a, mat2.contiguous())
        flat_out = padded_out.reshape(num_experts * capacity, N)
        out = torch.index_select(flat_out, 0, dst_indices)

    elif not a_is_2d and not b_is_2d:
        out = torch.bmm(self, mat2.contiguous())

    elif not a_is_2d and b_is_2d:
        assert offs is not None, "3D x 2D grouped_mm requires offs"
        num_experts = self.shape[0]
        M = self.shape[1]
        K = self.shape[2]
        T = mat2.shape[1]

        capacity = _grouped_mm_capacity(T, num_experts)

        packed = torch.ops.spyre.compute_grouped_mm_routing_tables(
            offs, T, num_experts, capacity
        )
        src_indices = packed[: num_experts * capacity]
        dst_indices = packed[num_experts * capacity :]

        b_2d_T = mat2.transpose(0, 1).contiguous()
        zero_row = torch.zeros(1, K, dtype=mat2.dtype, device=mat2.device)
        b_with_zero = torch.cat([b_2d_T, zero_row], dim=0)
        padded_b_T = torch.index_select(b_with_zero, 0, src_indices).reshape(
            num_experts, capacity, K
        )
        padded_b = padded_b_T.transpose(-1, -2).contiguous()

        padded_out = torch.bmm(self, padded_b)
        flat_padded_out_T = (
            padded_out.transpose(1, 2).reshape(num_experts * capacity, M).contiguous()
        )
        out_T = torch.index_select(flat_padded_out_T, 0, dst_indices)
        out = out_T.transpose(0, 1).contiguous()

    elif a_is_2d and b_is_2d:
        assert offs is not None, "2D x 2D grouped_mm requires offs"
        num_experts = offs.shape[0]
        M = self.shape[0]
        K_total = self.shape[1]
        N = mat2.shape[1]

        capacity = _grouped_mm_capacity(K_total, num_experts)

        packed = torch.ops.spyre.compute_grouped_mm_routing_tables(
            offs, K_total, num_experts, capacity
        )
        src_indices = packed[: num_experts * capacity]

        a_T = self.transpose(0, 1).contiguous()
        zero_row_a = torch.zeros(1, M, dtype=self.dtype, device=self.device)
        a_with_zero = torch.cat([a_T, zero_row_a], dim=0)
        padded_a_T = torch.index_select(a_with_zero, 0, src_indices).reshape(
            num_experts, capacity, M
        )
        padded_a = padded_a_T.transpose(-1, -2).contiguous()

        zero_row_b = torch.zeros(1, N, dtype=mat2.dtype, device=mat2.device)
        b_with_zero = torch.cat([mat2, zero_row_b], dim=0)
        padded_b = torch.index_select(b_with_zero, 0, src_indices).reshape(
            num_experts, capacity, N
        )

        out = torch.bmm(padded_a, padded_b)

    return out


def _on_spyre(device) -> bool:
    """Whether a factory's ``device`` argument places its result on Spyre.

    An omitted device is the host's default, so it does not.
    """
    return device is not None and torch.device(device).type == DEVICE_NAME


# Output types a device ramp serves.  The ramp is built on the host, so the set
# is bounded by the shift/scale arithmetic, not by the construction.
_RAMP_INTEGER_DTYPES = frozenset({torch.int32, torch.int64})
_RAMP_DTYPES = frozenset(
    {torch.float16, torch.bfloat16, torch.float32} | _RAMP_INTEGER_DTYPES
)


def _float32_exact(*values) -> bool:
    """Whether float32 holds each value, and every integer up to it, exactly."""
    return all(abs(v) <= _FLOAT32_EXACT_LIMIT for v in values)


def _arange_ramp(
    length: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    column: bool = False,
    owned: bool = False,
) -> torch.Tensor:
    """The ``spyre.arange`` ramp at any length, ``[length]`` or ``[length, 1]``.

    The cache keeps a ramp only up to its form's ``_ARANGE_MAX_LEN``.  A
    longer one is assembled in the graph from the longest cached one, each step
    appending the part built so far shifted by its length, so it costs a few
    device kernels rather than a host build and transfer on every call.  That
    result is a fresh buffer, so ``owned`` matters only within the bound.

    Past the type's exact integer range an appended value is rounded on top of
    an already rounded one, so it can differ from aten's by one ulp, as the
    cached ramp itself can.
    """
    bound = _ARANGE_MAX_LEN[column]
    if length <= bound:
        return torch.ops.spyre.arange(length, dtype, device, column=column, owned=owned)
    coord = torch.ops.spyre.arange(bound, dtype, device, column=column)
    built = bound
    while built < length:
        appended = min(built, length - built)
        coord = torch.cat([coord, coord[:appended] + float(built)])
        built += appended
    return coord


@register_spyre_decompositions([torch.ops.aten.arange.start_step])
def arange_start_step_decomp(
    start,
    end,
    step=1,
    *,
    dtype: Optional[torch.dtype] = None,
    layout: Optional[torch.layout] = None,
    device: Optional[torch.device] = None,
    pin_memory: Optional[bool] = None,
) -> torch.Tensor:
    """``torch.arange(start, end, step)`` from a cached device ramp.

    A repeated ``arange`` costs the arithmetic that shifts and scales the shared
    ramp rather than a fresh copy each pass. Raises ``Unsupported`` for what it
    cannot serve, such as a symbolic bound, which cannot size a cached buffer.

    The shift and scale are exact for every served type; how far the values
    themselves stay exact is the element type's own property.  An integer type
    computes in ``float32`` and converts once at the end, as integer arithmetic
    does through ``with_int_as_float32``, so it is served only while every value
    stays within 2**24 and raises ``Unsupported`` past that.
    """
    assert layout in (torch.strided, None), f"doesn't support layout={layout}"
    assert not pin_memory, f"doesn't support pin_memory={pin_memory}"

    # Judge an omitted dtype by the default it will actually produce: aten
    # infers int64 from all-integral bounds, and the default float type as soon
    # as any bound is floating.
    if dtype is not None:
        out_dtype = dtype
    elif all(isinstance(v, int) for v in (start, end, step)):
        out_dtype = torch.int64
    else:
        out_dtype = torch.get_default_dtype()
    if not _on_spyre(device):
        # The table is chosen per graph, so a host arange reaches here when it
        # shares a graph with a Spyre op.
        raise Unsupported(f"arange on {device} inside a Spyre graph")
    if out_dtype not in _RAMP_DTYPES:
        raise Unsupported(f"arange in {out_dtype}")
    if any(isinstance(v, (torch.SymInt, torch.Tensor)) for v in (start, end, step)):
        # TODO: serve a symbolic bound; needs a ramp sized at run time.
        raise Unsupported(
            "arange with a symbolic bound, which cannot size the cached ramp"
        )
    if step == 0:
        raise RuntimeError("arange: step must be nonzero")
    if (step > 0 and end < start) or (step < 0 and end > start):
        raise RuntimeError(
            "arange: upper bound and lower bound inconsistent with step sign"
        )

    length = math.ceil((end - start) / step)
    if length == 0:
        return torch.empty(0, dtype=out_dtype, device=device)
    if out_dtype in _RAMP_INTEGER_DTYPES:
        # aten takes the length from the bounds as given, then truncates start
        # and step toward zero, so arange(0, 10, 2.5) in int64 is [0, 2, 4, 6].
        start, step = int(start), int(step)
    # The ramp index, its scaled form and both ends all pass through float32.
    last = length - 1
    if out_dtype in _RAMP_INTEGER_DTYPES and not _float32_exact(
        last, last * step, start, start + last * step
    ):
        # TODO: serve integer values past 2**24; needs integer arithmetic on
        # device rather than float32.
        raise Unsupported(
            f"arange({start}, {end}, {step}) in {out_dtype} has values past 2**24, "
            "which the float32 it computes in cannot hold exactly"
        )
    compute_dtype = torch.float32 if out_dtype in _RAMP_INTEGER_DTYPES else out_dtype
    if (
        compute_dtype != out_dtype
        and step == 1
        and start == 0
        and length <= _ARANGE_MAX_LEN[False]
    ):
        # The lowering converts the float32 ramp to the integer type without
        # the trunc a float -> int cast takes.
        return torch.ops.spyre.arange(length, out_dtype, device)
    # torch.arange owes its caller a mutable tensor, not the shared ramp.  Every
    # other path computes a fresh one; the bare ramp asks the lowering for a copy.
    owned = step == 1 and start == 0 and compute_dtype == out_dtype
    ramp = _arange_ramp(length, compute_dtype, device, owned=owned)
    if step != 1:
        ramp = ramp * float(step)
    if start != 0:
        ramp = ramp + float(start)
    return ramp if compute_dtype == out_dtype else ramp.to(out_dtype)


@register_spyre_decompositions([torch.ops.aten.arange.default])
def arange_decomp(
    end,
    *,
    dtype: Optional[torch.dtype] = None,
    layout: Optional[torch.layout] = None,
    device: Optional[torch.device] = None,
    pin_memory: Optional[bool] = None,
) -> torch.Tensor:
    return arange_start_step_decomp(
        0, end, 1, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
    )


@register_spyre_decompositions([torch.ops.aten.arange.start])
def arange_start_decomp(
    start,
    end,
    *,
    dtype: Optional[torch.dtype] = None,
    layout: Optional[torch.layout] = None,
    device: Optional[torch.device] = None,
    pin_memory: Optional[bool] = None,
) -> torch.Tensor:
    return arange_start_step_decomp(
        start, end, 1, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
    )


# Bytes in one stick, whatever the element type.
_STICK_BYTES = 128

# Block edge a mask is tiled from, per element type: the largest integer that
# type holds exactly, since the comparison reads coordinates as values and a
# wider block lands the kept/dropped boundary a column off the diagonal.
# Blocks keep coordinates local, so the mask's own extent is unbounded.
#
# Membership is also the served-dtype gate.  bfloat16's ramp is built at the
# requested type and keeps 7 mantissa bits, so 258 collides (measured exact to
# 257); the integer types compute in float32, so they inherit that bound, not
# their own, and bool computes in float16, so it inherits float16's.
_TRIANGULAR_BLOCK = {
    torch.float16: 1024,
    torch.bfloat16: 256,
    torch.float32: 1 << 24,
    torch.int32: 1 << 24,
    torch.int64: 1 << 24,
    torch.bool: 1024,
}


def _mask_compute_dtype(dtype: torch.dtype) -> torch.dtype:
    """The type a mask of element type ``dtype`` computes at.

    The integer types reach an exact-integer device comparison only through
    float32, so their mask compares at float32 while the data they mask stays
    integer. bool computes in float16, the format it takes on device by default;
    every other served type computes at its own width. A bool from a float32 or
    integer compare is stored in the float32 format, which this decomposition
    cannot see; it converts to a staggered float16, and the compiler shuffles it
    to the standard arrangement where it meets the mask.
    """
    if dtype == torch.bool:
        return torch.float16
    return torch.float32 if dtype in _RAMP_INTEGER_DTYPES else dtype


# A mask keeps ``keep(col, row + diagonal)``: ``operator.le`` for ``tril``,
# ``operator.ge`` for ``triu`` and ``operator.eq`` for ``eye``.  The comparison
# applies to device tensors and Python ints alike, so ``_mask_blocks`` can tell a
# constant block from its offsets without building it.
_MaskKeep = Callable[[Any, Any], Any]


def _mask_compare(
    rows: int,
    cols: int,
    keep: _MaskKeep,
    dtype: torch.dtype,
    device: torch.device,
    diagonal: int = 0,
) -> torch.Tensor:
    """The bool mask from one dense comparison, exact only within a block.

    Callers must keep both extents within the dtype's ``_TRIANGULAR_BLOCK``,
    since the coordinates are held as device values; ``_mask_blocks`` is what
    makes that true for an arbitrary mask.

    Width comes from broadcasting a ``[rows, 1]`` column against a ``[cols]``
    ramp rather than from widening the column: a ``cat`` along the stick dim
    would make the operand ``[rows, tiles, cols]``, a higher rank than the
    output, and layout propagation projects an output dim order onto its inputs
    assuming broadcast only drops *leading* dims, so it cannot describe such an
    operand ("Incompatible host_size and dim_order").

    The diagonal offset folds into the column ramp, whose values are a device
    buffer rather than loop coordinates, keeping it clear of the unimplemented
    ``index_expr``.
    """
    # ``column=True`` is a materialized ``[rows, 1]`` buffer rather than a view
    # of the ramp: a ``[N]`` vector admits exactly one device layout (stick on
    # its only dim), so comparing ``ramp[:, None]`` against ``ramp[None, :]``
    # leaves no feasible assignment, one read having to gather across sticks or
    # scatter within one ("no mechanism to resolve stick incompatibility").
    row_index = _arange_ramp(rows, dtype, device, column=True)
    col_index = _arange_ramp(cols, dtype, device)
    if diagonal != 0:
        # tril keeps col <= row + diagonal, so shifting the column coordinate
        # down by the diagonal is the same predicate with an unshifted row.
        col_index = col_index - float(diagonal)
    return keep(col_index, row_index)


def _mask_blocks(
    rows: int,
    cols: int,
    diagonal: int,
    keep: _MaskKeep,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """``_build_mask`` tiled from square blocks, exact at any extent.

    A block's own predicate is the global one rewritten in block-local
    coordinates: ``col <= row + diagonal`` over a block based at
    ``(row0, col0)`` is ``j <= i + (diagonal + row0 - col0)``. So each block is
    the same kind of mask at its own local diagonal, and only that integer
    varies. Coordinates stay block-local, so no coordinate above the dtype's
    ``_TRIANGULAR_BLOCK`` is ever formed and the extent DLFloat16 can represent
    stops bounding the mask. Only the 16-bit element types reach here in
    practice; float32 holds every coordinate a mask needs exactly.

    A block that ``keep`` gives one verdict at every offset ``col - row`` it
    holds is a constant, and one buffer serves every block with that value, which
    is what keeps the far corners from multiplying the work. It is still built
    with the comparison, at the first local diagonal that gives it, rather than
    filled: every tile is then a bool in the comparison's format, so the ``cat``
    never joins two formats. The local diagonal of a constant block lies a whole
    block edge past the band, so ``col - local`` stays on one side of every row
    even where the dtype rounds it. The other blocks are built one per distinct
    local diagonal and shared across the blocks that repeat it: a zero diagonal
    needs exactly one, since every block on the diagonal is the same, and a
    shifted band needs two, the band straddling one block column boundary.

    Block edges are whole sticks, so the ``cat`` boundaries land on stick
    boundaries and no sub-stick write is emitted. Rows and cols need not be
    equal or a multiple of the block edge; a partial block at either far edge is
    sliced from a full one.
    """
    edge = min(_TRIANGULAR_BLOCK[dtype], rows, cols)

    # Keyed by local diagonal, so blocks repeating one share a buffer. Constant
    # blocks are also keyed by value, so a mask with the same constant on both
    # sides of the band (a diagonal band, both False) builds one buffer.
    blocks: dict[int, torch.Tensor] = {}
    constants: dict[bool, torch.Tensor] = {}

    def block(local: int) -> torch.Tensor:
        if local not in blocks:
            verdicts = {keep(offset, local) for offset in range(1 - edge, edge)}
            value = verdicts.pop() if len(verdicts) == 1 else None
            if value is None:
                blocks[local] = _mask_compare(edge, edge, keep, dtype, device, local)
            else:
                if value not in constants:
                    constants[value] = _mask_compare(
                        edge, edge, keep, dtype, device, local
                    )
                blocks[local] = constants[value]
        return blocks[local]

    # A one-element ``cat`` copies rather than aliasing its operand, and a mask
    # longer than it is wide reaches here with one tile per strip (or one strip
    # of tiles), so both assemblies skip the cat at a single operand.
    strips = []
    for row in range(0, rows, edge):
        height = min(edge, rows - row)
        tiles = [
            block(diagonal + row - col)[:height, : min(edge, cols - col)]
            for col in range(0, cols, edge)
        ]
        strips.append(torch.cat(tiles, dim=1) if len(tiles) > 1 else tiles[0])
    return torch.cat(strips, dim=0) if len(strips) > 1 else strips[0]


def _build_mask(
    rows: int,
    cols: int,
    diagonal: int,
    keep: _MaskKeep,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """``True`` where ``keep(col, row + diagonal)`` holds, ``False`` elsewhere.

    Any ``diagonal`` is served, including one at or past a corner that keeps
    everything or nothing.

    The bool is the output of a comparison in ``dtype``, and the backend has no
    bool buffer format, so it is stored in ``dtype``'s format. A caller that
    needs 0/1 values converts it; one that selects with it reads it as is.

    Serves the element types keyed in ``_TRIANGULAR_BLOCK``, which callers check
    before reaching here. A mask is the cached ramp and one comparison, both of
    which the backend admits at either served width, so what bounds an element
    type is only the integers it holds exactly.

    Any extent is served, and needs no upper bound: float16 tiles past its bound
    and float32 never reaches one. The stick dim is built up to the next boundary
    of the dtype's own stick so every concatenated tile spans whole sticks, and
    the requested extent is a view of that. The padding is free: a consumer's use
    of the view fuses into the consuming op, so the slice becomes loop bounds
    rather than a copy.
    """
    # Not get_elem_in_stick: an eager call compiles this decomposition with
    # Dynamo, which cannot trace the extension function and would break the
    # graph here.  Every served compute type has a whole-byte element.
    stick = _STICK_BYTES // dtype.itemsize
    padded_cols = ((cols + stick - 1) // stick) * stick
    if max(rows, padded_cols) <= _TRIANGULAR_BLOCK[dtype]:
        # Within one block the comparison is already exact, so keep the single
        # dense pointwise rather than routing a small mask through a 1-tile cat.
        # Every float32 extent lands here, its coordinates being exact far past
        # any mask built.
        mask = _mask_compare(rows, padded_cols, keep, dtype, device, diagonal)
    else:
        mask = _mask_blocks(rows, padded_cols, diagonal, keep, dtype, device)
    return mask if padded_cols == cols else mask[:, :cols]


def _static_shape(shape) -> bool:
    """Whether every extent is known at trace time.

    A symbolic extent cannot size a cached coordinate buffer, so a mask built
    from one is refused. Covers the whole shape, batch dims included, since
    those size the broadcast the mask applies to.
    """
    return not any(isinstance(v, torch.SymInt) for v in shape)


def _triangular_decomp(self: torch.Tensor, diagonal, keep: _MaskKeep):
    """``tril``/``triu`` as device compute, masking instead of copying to host.

    ``keep`` is which side of the band the mask keeps, the only difference
    between the two. A rank above 2 masks the trailing two dims and broadcasts
    over the batch. Any ``diagonal`` is served at any supported extent, including
    one past a corner that keeps everything or nothing.

    Raises ``Unsupported`` for what ``_build_mask`` cannot serve.
    """
    name = "tril" if keep is operator.le else "triu"
    if isinstance(diagonal, (torch.SymInt, torch.Tensor)):
        raise Unsupported(f"{name} with a symbolic diagonal")
    if self.dim() < 2:
        raise Unsupported(f"{name} of a {self.dim()}-D tensor")
    if not _static_shape(self.shape):
        # TODO: serve a symbolic shape; needs coordinates sized at run time.
        raise Unsupported(f"{name} with a symbolic shape")
    if self.dtype not in _TRIANGULAR_BLOCK:
        raise Unsupported(f"{name} in {self.dtype}")
    rows, cols = int(self.shape[-2]), int(self.shape[-1])
    compute_dtype = _mask_compute_dtype(self.dtype)
    mask = _build_mask(rows, cols, int(diagonal), keep, compute_dtype, self.device)
    if self.dtype in _RAMP_INTEGER_DTYPES:
        # The data stays integer: a device select reads it as float32, exact
        # only to 2**24, while an integer multiply is exact over the type's range.
        return self * mask.to(self.dtype)
    # A select rather than a multiply: a dropped element is 0 whatever it holds,
    # as aten defines it, where ``NaN * 0`` would stay NaN.
    kept = torch.where(mask, self.to(compute_dtype), 0.0)
    if kept.dtype != self.dtype:
        kept = kept.to(self.dtype)
    return kept


@register_spyre_decompositions([torch.ops.aten.tril.default])
def tril_decomp(self: torch.Tensor, diagonal=0) -> torch.Tensor:
    """``torch.tril``, keeping ``col <= row + diagonal``."""
    return _triangular_decomp(self, diagonal, operator.le)


@register_spyre_decompositions([torch.ops.aten.triu.default])
def triu_decomp(self: torch.Tensor, diagonal=0) -> torch.Tensor:
    """``torch.triu``, keeping ``col >= row + diagonal``."""
    return _triangular_decomp(self, diagonal, operator.ge)


@register_spyre_decompositions([torch.ops.aten.eye.m])
def eye_m_decomp(
    n,
    m,
    *,
    dtype: Optional[torch.dtype] = None,
    layout: Optional[torch.layout] = None,
    device: Optional[torch.device] = None,
    pin_memory: Optional[bool] = None,
) -> torch.Tensor:
    """``torch.eye`` as device compute, from the mask ``tril`` already builds.

    ``eye`` keeps ``col == row``, so the identity is a row/column index mask, and
    being a factory the mask is the result rather than applied to an input. Upstream's
    decomposition compares an ``int32`` iota instead, which the backend cannot
    lower ("torch.bool result from operands with device format(s) IEEE_INT32").
    Raises ``Unsupported`` for what ``_build_mask`` cannot serve.
    """
    assert layout in (torch.strided, None), f"doesn't support layout={layout}"
    assert not pin_memory, f"doesn't support pin_memory={pin_memory}"

    out_dtype = dtype if dtype is not None else torch.get_default_dtype()
    if not _on_spyre(device):
        # The table is chosen per graph, so a host eye reaches here when it
        # shares a graph with a Spyre op.
        raise Unsupported(f"eye on {device} inside a Spyre graph")
    if out_dtype not in _TRIANGULAR_BLOCK:
        raise Unsupported(f"eye in {out_dtype}")
    if not _static_shape((n, m)):
        # TODO: serve a symbolic size; needs coordinates sized at run time.
        raise Unsupported("eye with a symbolic size")
    compute_dtype = _mask_compute_dtype(out_dtype)
    identity = _build_mask(
        int(n),
        int(m),
        0,
        operator.eq,
        compute_dtype,
        torch.device(device),
    )
    if out_dtype == torch.bool:
        return identity
    identity = identity.to(compute_dtype)
    if identity.dtype != out_dtype:
        identity = identity.to(out_dtype)
    return identity


@register_spyre_decompositions([torch.ops.aten.eye.default])
def eye_decomp(
    n,
    *,
    dtype: Optional[torch.dtype] = None,
    layout: Optional[torch.layout] = None,
    device: Optional[torch.device] = None,
    pin_memory: Optional[bool] = None,
) -> torch.Tensor:
    """Square ``torch.eye``, which is ``eye.m`` at equal extents."""
    return eye_m_decomp(
        n, n, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
    )