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

"""Minimal for_each_tile fixtures for while_loop-splice tests.

A pure map, a pure carry, and an online-softmax multi-leaf carry -- give
test_for_each_tile_lowering.py and test_for_each_tile_e2e.py real
`while_loop` FX nodes to drive via `for_each_tile`
(torch_spyre._inductor.wsr.for_each_tile, landed in #4136).

Not collected by pytest directly (no `test_` prefix, no CI config entry) --
see tests/inductor/utils_inductor.py for the same pattern.
"""

import contextlib
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch._inductor.utils import run_and_get_code

from torch_spyre._inductor import spyre_hint
from torch_spyre._inductor.wsr import for_each_tile


M, K, N = 256, 256, 64


def nested_forwarded_carry_fn(values, counts, init, *, active=True):
    """The outer carry is the result of an inner reduction seeded from it."""

    def outer(acc, operands):
        values, count = operands

        def inner(partial, tiles):
            return partial + tiles[0].squeeze(0), None

        result, _ = for_each_tile(
            inner,
            (values.squeeze(0),),
            dims=(0,),
            tile_size=1,
            init=acc,
            active_count=count.squeeze(0).abs() if active else None,
        )
        return result, None

    return for_each_tile(outer, (values, counts), dims=(0, 0), tile_size=1, init=init)[
        0
    ]


def nested_forwarded_carry_old_value_fn(values, counts, init):
    """A second outer carry reads the accumulator's value before the inner loop."""

    def outer(carry, operands):
        acc, history = carry
        values, count = operands

        def inner(partial, tiles):
            return partial + tiles[0].squeeze(0), None

        result, _ = for_each_tile(
            inner,
            (values.squeeze(0),),
            dims=(0,),
            tile_size=1,
            init=acc,
            active_count=count.squeeze(0).abs(),
        )
        return (result, history + acc), None

    return for_each_tile(
        outer,
        (values, counts),
        dims=(0, 0),
        tile_size=1,
        init=(init, torch.zeros_like(init)),
    )[0]


def matmul_inputs() -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    torch.manual_seed(0)
    X = torch.randn(M, K)
    Y = torch.randn(K, N)
    return (X, Y), X @ Y


def split_m_fn(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Case A: tile M as a map. Y is invariant; the result tile lays along dim 0."""

    def body(_, ops):
        x_tile, y_whole = ops
        return None, x_tile @ y_whole

    _, out = for_each_tile(body, (X, Y), dims=(0, None), tile_size=64, out_dim=0)
    return out


def split_m_elementwise_fn(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Case A variant: an elementwise op reads the marker-tagged tile first.

    Unlike split_m_fn's direct ``x_tile @ y_whole`` (a matmul, which lowers
    to an aten-fallback ExternKernelOut -- a StarDep-shaped consumer even
    on a device-less CPU fixture), the intervening ``x_tile * 2.0``
    lowers to a genuine Pointwise ComputedBuffer on CPU too, giving a
    consumer that reaches for_each_tile_lowering.py's
    ``_inline_marker_into_consumer``/``_InlineMarkerHandler`` (the
    MemoryDep/inner_fn-backed branch of ``_consume_tile_dim_markers``)
    without needing a real Spyre device. split_m_fn's own StarDep-shaped
    consumer never exercises that branch at all.
    """

    def body(_, ops):
        x_tile, y_whole = ops
        scaled = x_tile * 2.0
        return None, scaled @ y_whole

    _, out = for_each_tile(body, (X, Y), dims=(0, None), tile_size=64, out_dim=0)
    return out


def split_k_fn(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Case C: co-indexed split-K matmul; carry accumulates the partial product."""

    def body(acc, ops):
        x_tile, y_tile = ops
        return acc + x_tile @ y_tile, None

    final, _ = for_each_tile(
        body,
        (X, Y),
        dims=(-1, 0),
        tile_size=64,
        init=torch.zeros(M, N, device=X.device, dtype=X.dtype),
    )
    return final


def split_k_caller_init_fn(
    X: torch.Tensor, Y: torch.Tensor, acc0: torch.Tensor
) -> torch.Tensor:
    """split_K whose init is a CALLER tensor (a graph input, not an in-graph fill).

    Carry ownership: the accumulator must not overwrite acc0 in place.
    """

    def body(acc, ops):
        x_tile, y_tile = ops
        return acc + x_tile @ y_tile, None

    final, _ = for_each_tile(body, (X, Y), dims=(-1, 0), tile_size=64, init=acc0)
    return final


def split_k_transposed_caller_init_fn(
    X: torch.Tensor, Y: torch.Tensor, acc0: torch.Tensor
) -> torch.Tensor:
    """split_K whose carry init is a TRANSPOSED VIEW of a caller tensor.

    ``acc0`` is ``[N, M]``; the carry value is ``acc0.t()`` (a ReinterpretView,
    zero offset, full span). The pre-loop ownership copy is therefore a view
    copy: copy the backing storage identity-wise, present the transposed view,
    preserve values and leave ``acc0`` untouched (#4838).
    """

    def body(acc, ops):
        x_tile, y_tile = ops
        return acc + x_tile @ y_tile, None

    final, _ = for_each_tile(body, (X, Y), dims=(-1, 0), tile_size=64, init=acc0.t())
    return final


def split_k_transposed_caller_init_two_carries_fn(
    X: torch.Tensor, Y: torch.Tensor, acc0: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two carries: ``a`` starts from ``acc0.t()``; ``b`` adds ``a``'s old value.

    ``b`` reads ``a``'s pre-trip value, so besides its pre-loop ownership copy
    ``a`` needs an in-loop snapshot (a write-after-read hazard). Both copies
    must copy the caller's storage and keep the transpose (#4838).
    """

    def body(carry, ops):
        a, b = carry
        x_tile, y_tile = ops
        return (a + x_tile @ y_tile, b + a), None

    init = acc0.t()
    (a, b), _ = for_each_tile(
        body,
        (X, Y),
        dims=(-1, 0),
        tile_size=64,
        init=(init, torch.zeros_like(init)),
    )
    return a, b


def split_k_transposed_caller_init_two_carries_reference(
    X: torch.Tensor, Y: torch.Tensor, acc0: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager float reference for split_k_transposed_caller_init_two_carries_fn."""
    a = acc0.t().float()
    b = torch.zeros_like(a)
    for k in range(0, X.shape[1], 64):
        b = b + a
        a = a + X[:, k : k + 64].float() @ Y[k : k + 64].float()
    return a, b


def split_k_private_transposed_init_fn(
    X: torch.Tensor, Y: torch.Tensor
) -> torch.Tensor:
    """split_K whose carry init is a TRANSPOSED VIEW of an in-graph fill.

    The backing storage is compiler-created scratch, so ownership must keep the
    single-buffer (zero-copy) accumulator path even though the carry value is a
    permuted view (#4838 private-view case).
    """

    def body(acc, ops):
        x_tile, y_tile = ops
        return acc + x_tile @ y_tile, None

    init = torch.zeros(N, M, device=X.device, dtype=X.dtype)
    final, _ = for_each_tile(body, (X, Y), dims=(-1, 0), tile_size=64, init=init.t())
    return final


def two_loops_shared_init_fn(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Two split-K reductions sharing ONE in-graph `init` buffer.

    Ownership: each loop must get its own initial value, so the two
    accumulators must not write the same buffer.
    """

    def body(acc, ops):
        x_tile, y_tile = ops
        return acc + x_tile @ y_tile, None

    init = torch.zeros(M, N, device=X.device, dtype=X.dtype)
    a, _ = for_each_tile(body, (X, Y), dims=(-1, 0), tile_size=64, init=init)
    b, _ = for_each_tile(body, (X, Y), dims=(-1, 0), tile_size=64, init=init)
    return a + b


def nested_split_m_then_k_fn(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Nested case: outer for_each_tile maps M; inner for_each_tile carries K.

    Each outer M-tile computes its own row-block of X @ Y via an inner
    split-K accumulation -- two tile_dim_marker-tagged reads at two nesting
    levels (outer's M-tile of X, inner's K-tile of X and Y), the exact
    ambiguity shape (two markers on two different reads inside one nested
    body) the tile-dim-marker consumption design targets.
    """

    def outer_body(_, ops):
        x_tile, y_whole = ops

        def inner_body(acc, inner_ops):
            x_inner_tile, y_inner_tile = inner_ops
            return acc + x_inner_tile @ y_inner_tile, None

        m_tile = x_tile.shape[0]
        final, _ = for_each_tile(
            inner_body,
            (x_tile, y_whole),
            dims=(-1, 0),
            tile_size=64,
            init=torch.zeros(m_tile, N, device=X.device, dtype=X.dtype),
        )
        return None, final

    _, out = for_each_tile(outer_body, (X, Y), dims=(0, None), tile_size=64, out_dim=0)
    return out


def nested_split_m_then_k_hinted_fn(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """nested_split_m_then_k_fn, with a spyre_hint inside the INNER for_each_tile's body.

    Regression fixture for cyang49's PR #5057 review: the inner scan's combine-fn
    subgraph is reached only through the outer scan's own combine-fn subgraph, not
    visible to a root-level-only walk. By the time the outer scan's combine-fn is
    snapshotted, Inductor has already decomposed the inner scan into its own
    while_loop (verified empirically), so the inner hint's recovery is actually
    carried by that inner for_each_tile's own collect/recover cycle running before
    the outer one -- not by any recursion into the outer scan's snapshot. This
    fixture pins that the hint still survives end to end regardless.
    """
    from torch_spyre._inductor import spyre_hint

    def outer_body(_, ops):
        x_tile, y_whole = ops

        def inner_body(acc, inner_ops):
            x_inner_tile, y_inner_tile = inner_ops
            with spyre_hint(work_div={"K": 2}):
                return acc + x_inner_tile @ y_inner_tile, None

        m_tile = x_tile.shape[0]
        final, _ = for_each_tile(
            inner_body,
            (x_tile, y_whole),
            dims=(-1, 0),
            tile_size=64,
            init=torch.zeros(m_tile, N, device=X.device, dtype=X.dtype),
        )
        return None, final

    _, out = for_each_tile(outer_body, (X, Y), dims=(0, None), tile_size=64, out_dim=0)
    return out


def nested_two_inner_loops_shared_init_fn(
    X: torch.Tensor, Y: torch.Tensor
) -> torch.Tensor:
    """Two inner loops sharing ONE fill made in the outer M loop's body.

    The nested form of two_loops_shared_init_fn: the fill has two readers, so
    it is private to neither inner loop, and splicing each inner loop inserts
    a pre-loop copy of it (#4838). Each copy sits inside the outer loop's
    body: it must run on every outer trip, and never inside its inner loop.
    Only the first inner loop reads the outer M tile; the second tiles the
    loop-invariant ``Y``, so no outer tile has two sibling consumers (#4581).
    """

    def outer_body(_, ops):
        x_tile, y_whole = ops

        def k_body(acc, inner_ops):
            x_k_tile, y_k_tile = inner_ops
            return acc + x_k_tile @ y_k_tile, None

        def row_body(acc, inner_ops):
            (y_rows,) = inner_ops
            return acc + y_rows, None

        init = torch.zeros(x_tile.shape[0], N, device=X.device, dtype=X.dtype)
        a, _ = for_each_tile(
            k_body, (x_tile, y_whole), dims=(-1, 0), tile_size=64, init=init
        )
        b, _ = for_each_tile(row_body, (y_whole,), dims=(0,), tile_size=64, init=init)
        return None, a + b

    _, out = for_each_tile(outer_body, (X, Y), dims=(0, None), tile_size=64, out_dim=0)
    return out


def nested_two_inner_loops_shared_init_reference(
    X: torch.Tensor, Y: torch.Tensor
) -> torch.Tensor:
    """Eager float reference for nested_two_inner_loops_shared_init_fn.

    Every outer M tile gets ``X_tile @ Y`` from the first inner loop, plus the
    sum of ``Y``'s 64-row blocks from the second, both started from zeros.
    """
    y_blocks = Y.float().reshape(-1, 64, Y.shape[1]).sum(0)
    return X.float() @ Y.float() + y_blocks.repeat(X.shape[0] // 64, 1)


def nested_split_m_then_k_reference(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Eager Python nesting of the same tiling, for value assertions."""
    m_tile_size, k_tile_size = 64, 64
    rows = []
    for m_start in range(0, X.shape[0], m_tile_size):
        x_m_tile = X[m_start : m_start + m_tile_size]
        acc = torch.zeros(x_m_tile.shape[0], N, device=X.device, dtype=X.dtype)
        for k_start in range(0, X.shape[1], k_tile_size):
            x_k_tile = x_m_tile[:, k_start : k_start + k_tile_size]
            y_k_tile = Y[k_start : k_start + k_tile_size]
            acc = acc + x_k_tile @ y_k_tile
        rows.append(acc)
    return torch.cat(rows, dim=0)


EXPERT_TOKEN_TILE = 256


def nested_expert_weight_tile_fn(
    x: torch.Tensor, w: torch.Tensor, acc: torch.Tensor
) -> torch.Tensor:
    """Nested map over experts, carry over token tiles: ``acc += x_t @ w[e]``.

    The outer loop hands each expert's ``[K, N]`` slice of the graph input ``w``
    to the inner loop as an operand, so lowering keeps it as a per-trip tile
    copy; the inner matmul reads that copy every token trip. This is the copy
    read-copy elision may remove (the RFC48 sparse-MoE expert weights).
    """

    def expert_body(partial, tiles):
        (w_e,) = tiles
        w_e = w_e.squeeze(0)

        def token_body(carry, token_tiles):
            x_t, w_tile = token_tiles
            return carry + x_t.squeeze(0) @ w_tile, None

        out, _ = for_each_tile(
            token_body,
            (x.reshape(-1, EXPERT_TOKEN_TILE, x.shape[-1]), w_e),
            dims=(0, None),
            tile_size=1,
            init=partial,
        )
        return out, None

    out, _ = for_each_tile(expert_body, (w,), dims=(0,), tile_size=1, init=acc)
    return out


def nested_expert_weight_tile_reference(
    x: torch.Tensor, w: torch.Tensor, acc: torch.Tensor, round_fn=lambda t: t
) -> torch.Tensor:
    """The same accumulation in eager Python; ``round_fn`` rounds the carry after
    every add, as the device stores it between trips."""
    out = acc.clone()
    for e in range(w.shape[0]):
        for t in range(0, x.shape[0], EXPERT_TOKEN_TILE):
            out = round_fn(out + x[t : t + EXPERT_TOKEN_TILE] @ w[e])
    return out


def routed_expert_scale_fn(x: torch.Tensor, route: torch.Tensor) -> torch.Tensor:
    """Map over experts: ``acc += x * route[:, e]``, from a 2-D ``[T, E]`` route.

    The expert-major copy of ``route`` (the dense MoE prefill's relayout) puts
    each token's weight at the start of its own stick; a direct read of ``route``
    instead advances one element along its stick dim per expert, which the
    codegen cannot apply (#7339).
    """
    per_expert = route[..., None].permute(1, 0, 2).contiguous()

    def expert_body(acc, tiles):
        (weight,) = tiles
        return acc + x * weight.squeeze(0), None

    out, _ = for_each_tile(
        expert_body, (per_expert,), dims=(0,), tile_size=1, init=torch.zeros_like(x)
    )
    return out


def routed_expert_scale_reference(
    x: torch.Tensor, route: torch.Tensor, round_fn=lambda t: t
) -> torch.Tensor:
    """The same accumulation in eager Python; ``round_fn`` rounds the carry after
    every add, as the device stores it between trips."""
    out = torch.zeros_like(x)
    for e in range(route.shape[1]):
        out = round_fn(out + round_fn(x * route[:, e, None]))
    return out


B = 2


def _batched_matmul_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(1)
    X = torch.randn(B, M, K)
    Y = torch.randn(B, K, N)
    return X, Y


def triple_nested_stardep_outer_fn(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Three levels deep (outer batch B, middle M, inner K); StarDep at outer only.

    The outer level's tiles (x_b_tile, y_b_tile) are consumed directly by
    the middle for_each_tile call, which recursively contains matmul
    reductions, so the outer markers are STAR_DEP_KEPT (2 markers). The
    middle and inner levels both route their tiles through elementwise ops
    first (`x_m_tile * 1.0`, `x_k_tile * 1.0`), causing their markers to
    be INLINE_ERASED and removed from the graph. Exercises marker_resolution
    propagating through two more splice levels above STAR_DEP_KEPT markers.

    Note: .squeeze(0) on outer tiles reconciles the outer loop's tile_size=1
    singleton batch dimension with the middle loop's 2-D input expectation.
    """

    def outer_body(_, ops):
        x_b_tile, y_b_tile = ops
        x_b = x_b_tile.squeeze(0)
        y_b = y_b_tile.squeeze(0)

        def middle_body(_, mid_ops):
            x_m_tile, y_m_whole = mid_ops
            x_m_tile = x_m_tile * 1.0
            m_tile = x_m_tile.shape[0]

            def inner_body(acc, inner_ops):
                x_k_tile, y_k_tile = inner_ops
                x_k_tile = x_k_tile * 1.0
                return acc + x_k_tile @ y_k_tile, None

            final, _ = for_each_tile(
                inner_body,
                (x_m_tile, y_m_whole),
                dims=(-1, 0),
                tile_size=64,
                init=torch.zeros(m_tile, N, device=X.device, dtype=X.dtype),
            )
            return None, final

        _, mid_out = for_each_tile(
            middle_body, (x_b, y_b), dims=(0, None), tile_size=64, out_dim=0
        )
        return None, mid_out

    _, out = for_each_tile(outer_body, (X, Y), dims=(0, 0), tile_size=1, out_dim=0)
    return out


def triple_nested_stardep_outer_reference(
    X: torch.Tensor, Y: torch.Tensor
) -> torch.Tensor:
    """Eager Python nesting of the same tiling, for value assertions."""
    b_tile_size, m_tile_size, k_tile_size = 1, 64, 64
    batches = []
    for b_start in range(0, X.shape[0], b_tile_size):
        x_b_tile = X[b_start : b_start + b_tile_size]
        y_b_tile = Y[b_start : b_start + b_tile_size]
        for b_idx in range(x_b_tile.shape[0]):
            x_b = x_b_tile[b_idx]
            y_b = y_b_tile[b_idx]
            m_rows = []
            for m_start in range(0, x_b.shape[0], m_tile_size):
                x_m_tile = x_b[m_start : m_start + m_tile_size] * 1.0
                acc = torch.zeros(x_m_tile.shape[0], N, device=X.device, dtype=X.dtype)
                for k_start in range(0, x_m_tile.shape[1], k_tile_size):
                    x_k_tile = x_m_tile[:, k_start : k_start + k_tile_size] * 1.0
                    y_k_tile = y_b[k_start : k_start + k_tile_size]
                    acc = acc + x_k_tile @ y_k_tile
                m_rows.append(acc)
            batches.append(torch.cat(m_rows, dim=0))
    return torch.cat(batches, dim=0)


def triple_nested_stardep_middle_fn(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Three levels deep (outer B, middle M, inner K); StarDep at outer AND middle.

    CORRECTED (final whole-branch review): empirical measurement
    (instrumenting `_consume_tile_dim_markers` per splice call) shows this
    fixture actually resolves to 1 STAR_DEP_KEPT marker at the outer level
    (from `y_b_tile`, which is never routed through an elementwise op --
    only `x_b_tile` gets `* 1.0`) plus 1 STAR_DEP_KEPT marker at the middle
    level, not "2 markers at middle only" as originally documented. The
    inner level's x_k_tile is routed through elementwise (`* 1.0`), causing
    its marker to be INLINE_ERASED, as originally documented. Exercises
    propagation through splice levels above two independently-resolved
    STAR_DEP_KEPT markers, one level apart.

    Note: .squeeze(0) on outer tiles reconciles the outer loop's tile_size=1
    singleton batch dimension with the middle loop's 2-D input expectation.
    """

    def outer_body(_, ops):
        x_b_tile, y_b_tile = ops
        x_b_tile = x_b_tile * 1.0
        x_b = x_b_tile.squeeze(0)
        y_b = y_b_tile.squeeze(0)

        def middle_body(_, mid_ops):
            x_m_tile, y_m_whole = mid_ops
            m_tile = x_m_tile.shape[0]

            def inner_body(acc, inner_ops):
                x_k_tile, y_k_tile = inner_ops
                x_k_tile = x_k_tile * 1.0
                return acc + x_k_tile @ y_k_tile, None

            final, _ = for_each_tile(
                inner_body,
                (x_m_tile, y_m_whole),
                dims=(-1, 0),
                tile_size=64,
                init=torch.zeros(m_tile, N, device=X.device, dtype=X.dtype),
            )
            return None, final

        _, mid_out = for_each_tile(
            middle_body, (x_b, y_b), dims=(0, None), tile_size=64, out_dim=0
        )
        return None, mid_out

    _, out = for_each_tile(outer_body, (X, Y), dims=(0, 0), tile_size=1, out_dim=0)
    return out


def triple_nested_stardep_middle_reference(
    X: torch.Tensor, Y: torch.Tensor
) -> torch.Tensor:
    """Eager Python nesting of the same tiling, for value assertions."""
    b_tile_size, m_tile_size, k_tile_size = 1, 64, 64
    batches = []
    for b_start in range(0, X.shape[0], b_tile_size):
        x_b_tile = X[b_start : b_start + b_tile_size] * 1.0
        y_b_tile = Y[b_start : b_start + b_tile_size]
        for b_idx in range(x_b_tile.shape[0]):
            x_b = x_b_tile[b_idx]
            y_b = y_b_tile[b_idx]
            m_rows = []
            for m_start in range(0, x_b.shape[0], m_tile_size):
                x_m_tile = x_b[m_start : m_start + m_tile_size]
                acc = torch.zeros(x_m_tile.shape[0], N, device=X.device, dtype=X.dtype)
                for k_start in range(0, x_m_tile.shape[1], k_tile_size):
                    x_k_tile = x_m_tile[:, k_start : k_start + k_tile_size] * 1.0
                    y_k_tile = y_b[k_start : k_start + k_tile_size]
                    acc = acc + x_k_tile @ y_k_tile
                m_rows.append(acc)
            batches.append(torch.cat(m_rows, dim=0))
    return torch.cat(batches, dim=0)


def triple_nested_stardep_inner_fn(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Three levels deep (outer B, middle M, inner K).

    CORRECTED (final whole-branch review): this fixture's name/original
    docstring claimed "StarDep at inner only," but empirical measurement
    (instrumenting `_consume_tile_dim_markers` per splice call) shows the
    opposite: the inner level's marker is INLINE_ERASED (matmul consumes it
    directly, no StarDep involved), and the surviving STAR_DEP_KEPT marker
    is at the OUTER level instead -- because `y_b_tile` is never routed
    through an elementwise op (only `x_b_tile` gets `* 1.0`), so `y_b_tile`'s
    marker has no fusable consumer and stays live. This fixture does not
    currently exercise an inner-level STAR_DEP_KEPT marker at all; it
    exercises the same outer-level-only configuration as
    triple_nested_stardep_outer_fn/multilevel_fn, just with a different
    middle-level structure. Left in place (removing it would lose the
    middle-level elementwise-routing structural variation) but the name is
    now misleading -- see follow-up note in task-6 final-review ledger
    entry re: genuinely isolating each level would need `* 1.0` on
    `y_b_tile` too, which is a fixture-body change, not a docstring fix.

    Note: .squeeze(0) on outer tiles reconciles the outer loop's tile_size=1
    singleton batch dimension with the middle loop's 2-D input expectation.
    """

    def outer_body(_, ops):
        x_b_tile, y_b_tile = ops
        x_b_tile = x_b_tile * 1.0
        x_b = x_b_tile.squeeze(0)
        y_b = y_b_tile.squeeze(0)

        def middle_body(_, mid_ops):
            x_m_tile, y_m_whole = mid_ops
            x_m_tile = x_m_tile * 1.0
            m_tile = x_m_tile.shape[0]

            def inner_body(acc, inner_ops):
                x_k_tile, y_k_tile = inner_ops
                return acc + x_k_tile @ y_k_tile, None

            final, _ = for_each_tile(
                inner_body,
                (x_m_tile, y_m_whole),
                dims=(-1, 0),
                tile_size=64,
                init=torch.zeros(m_tile, N, device=X.device, dtype=X.dtype),
            )
            return None, final

        _, mid_out = for_each_tile(
            middle_body, (x_b, y_b), dims=(0, None), tile_size=64, out_dim=0
        )
        return None, mid_out

    _, out = for_each_tile(outer_body, (X, Y), dims=(0, 0), tile_size=1, out_dim=0)
    return out


def triple_nested_stardep_inner_reference(
    X: torch.Tensor, Y: torch.Tensor
) -> torch.Tensor:
    """Eager Python nesting of the same tiling, for value assertions."""
    b_tile_size, m_tile_size, k_tile_size = 1, 64, 64
    batches = []
    for b_start in range(0, X.shape[0], b_tile_size):
        x_b_tile = X[b_start : b_start + b_tile_size] * 1.0
        y_b_tile = Y[b_start : b_start + b_tile_size]
        for b_idx in range(x_b_tile.shape[0]):
            x_b = x_b_tile[b_idx]
            y_b = y_b_tile[b_idx]
            m_rows = []
            for m_start in range(0, x_b.shape[0], m_tile_size):
                x_m_tile = x_b[m_start : m_start + m_tile_size] * 1.0
                acc = torch.zeros(x_m_tile.shape[0], N, device=X.device, dtype=X.dtype)
                for k_start in range(0, x_m_tile.shape[1], k_tile_size):
                    x_k_tile = x_m_tile[:, k_start : k_start + k_tile_size]
                    y_k_tile = y_b[k_start : k_start + k_tile_size]
                    acc = acc + x_k_tile @ y_k_tile
                m_rows.append(acc)
            batches.append(torch.cat(m_rows, dim=0))
    return torch.cat(batches, dim=0)


def triple_nested_stardep_multilevel_fn(
    X: torch.Tensor, Y: torch.Tensor
) -> torch.Tensor:
    """Three levels deep (outer B, middle M, inner K); StarDep at outer AND inner.

    Combines triple_nested_stardep_outer_fn's outer STAR_DEP_KEPT markers
    with triple_nested_stardep_inner_fn's inner STAR_DEP_KEPT marker in
    one fixture. The outer level's tiles (x_b_tile, y_b_tile) feed directly
    into the middle for_each_tile call (STAR_DEP_KEPT, 2 markers). The
    middle level's x_m_tile is routed through elementwise (`* 1.0`), causing
    its marker to be INLINE_ERASED. The inner level's tiles (x_k_tile,
    y_k_tile) feed directly into the matmul (STAR_DEP_KEPT, 1 marker from
    x_k_tile after the elementwise on x_m_tile). Catches any interaction
    between two independent marker_resolution stamps in the same splice
    chain that the single-level variants cannot surface.

    NOTE (Step 2 finding, CORRECTED at final whole-branch review): This
    fixture was intended to exercise both outer and inner STAR_DEP_KEPT
    markers independently. Empirical verification (instrumenting
    `_consume_tile_dim_markers` per splice call) confirms the inner-level
    marker is completely lost/erased here -- but the originally-documented
    contrast case was wrong: triple_nested_stardep_inner_fn does NOT
    preserve an inner-level marker either (see its own corrected docstring)
    -- its survivor is also at the outer level, via the same `y_b_tile`
    asymmetry as this fixture. So inner-marker erasure for this operand
    shape looks like the norm across outer_fn, inner_fn, and the
    pre-existing nested_split_m_then_k_fn, not something specific to
    stacking two STAR_DEP_KEPT levels. The underlying "does stacking two
    STAR_DEP_KEPT levels lose the deeper one" question (likely issue #4581
    territory) remains open, but this fixture's measurement alone does not
    establish it -- a fixture where the inner marker demonstrably survives
    in isolation (e.g. with the `y_b_tile`-style asymmetry fixed at every
    level) would be needed to actually test that hypothesis. This fixture
    currently exercises only the outer 2 STAR_DEP_KEPT markers, identical to
    triple_nested_stardep_outer_fn. The middle-level elementwise is
    preserved as a structural probe for future investigation. See
    task-3-report.md for the original investigation and the final
    whole-branch review's ledger entry for the correction.

    Note: .squeeze(0) on outer tiles reconciles the outer loop's tile_size=1
    singleton batch dimension with the middle loop's 2-D input expectation.
    """

    def outer_body(_, ops):
        x_b_tile, y_b_tile = ops
        x_b = x_b_tile.squeeze(0)
        y_b = y_b_tile.squeeze(0)

        def middle_body(_, mid_ops):
            x_m_tile, y_m_whole = mid_ops
            x_m_tile = x_m_tile * 1.0
            m_tile = x_m_tile.shape[0]

            def inner_body(acc, inner_ops):
                x_k_tile, y_k_tile = inner_ops
                return acc + x_k_tile @ y_k_tile, None

            final, _ = for_each_tile(
                inner_body,
                (x_m_tile, y_m_whole),
                dims=(-1, 0),
                tile_size=64,
                init=torch.zeros(m_tile, N, device=X.device, dtype=X.dtype),
            )
            return None, final

        _, mid_out = for_each_tile(
            middle_body, (x_b, y_b), dims=(0, None), tile_size=64, out_dim=0
        )
        return None, mid_out

    _, out = for_each_tile(outer_body, (X, Y), dims=(0, 0), tile_size=1, out_dim=0)
    return out


def triple_nested_stardep_multilevel_reference(
    X: torch.Tensor, Y: torch.Tensor
) -> torch.Tensor:
    """Eager Python nesting of the same tiling, for value assertions."""
    b_tile_size, m_tile_size, k_tile_size = 1, 64, 64
    batches = []
    for b_start in range(0, X.shape[0], b_tile_size):
        x_b_tile = X[b_start : b_start + b_tile_size]
        y_b_tile = Y[b_start : b_start + b_tile_size]
        for b_idx in range(x_b_tile.shape[0]):
            x_b = x_b_tile[b_idx]
            y_b = y_b_tile[b_idx]
            m_rows = []
            for m_start in range(0, x_b.shape[0], m_tile_size):
                x_m_tile = x_b[m_start : m_start + m_tile_size] * 1.0
                acc = torch.zeros(x_m_tile.shape[0], N, device=X.device, dtype=X.dtype)
                for k_start in range(0, x_m_tile.shape[1], k_tile_size):
                    x_k_tile = x_m_tile[:, k_start : k_start + k_tile_size]
                    y_k_tile = y_b[k_start : k_start + k_tile_size]
                    acc = acc + x_k_tile @ y_k_tile
                m_rows.append(acc)
            batches.append(torch.cat(m_rows, dim=0))
    return torch.cat(batches, dim=0)


def sibling_nested_fn(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """One outer for_each_tile level (M) whose body runs two independent
    (non-nested, sibling) inner for_each_tile loops: one splits K over X/Y
    for a matmul-style partial, the other splits K again over the same
    x_tile with an elementwise scale, and the two partials are summed. Both
    sibling loops route their tiles through elementwise ops first.

    NOTE (Step 2 finding): This fixture is currently UNCOMPILABLE due to an
    unhandled architectural case. There is exactly ONE marker here: the
    outer for_each_tile's own dim=0 marker on x_tile itself (stamped once,
    by the outer loop, before either sibling runs). x_tile is then handed
    directly as an operand to both sibling_a's and sibling_b's inner
    for_each_tile calls, each of which lowers to its own WhileLoop op. Both
    WhileLoops end up as consumers of the single x_tile marker via StarDep
    (whole-tensor, name-only dependency) -- so the marker has 2 consuming
    reads, not 1. _consume_tile_dim_markers explicitly rejects markers with
    2+ consuming reads via an assertion: "expected exactly one." This is
    issue #4581 territory -- the sibling-nesting pattern exposes a gap in
    the marker-resolution design where multiple independent WhileLoops at
    the same nesting level consume a single outer tiled operand. The bug
    site is this outer x_tile hand-off, NOT inside either sibling's own
    K-tiling body -- don't go looking for duplicated K-dim markers there.
    Future work: extend _consume_tile_dim_markers to handle this
    multi-consumer case, or document it as an unsupported pattern. Fixture
    retained as a structural probe and as documentation of this limitation.
    """

    def outer_body(_, ops):
        x_tile, y_whole = ops
        m_tile = x_tile.shape[0]

        def sibling_a_body(acc, inner_ops):
            x_k_tile, y_k_tile = inner_ops
            x_k_tile = x_k_tile * 1.0
            return acc + x_k_tile @ y_k_tile, None

        partial_a, _ = for_each_tile(
            sibling_a_body,
            (x_tile, y_whole),
            dims=(-1, 0),
            tile_size=64,
            init=torch.zeros(m_tile, N, device=X.device, dtype=X.dtype),
        )

        def sibling_b_body(acc, inner_ops):
            (x_k_tile,) = inner_ops
            x_k_tile = x_k_tile * 1.0
            return acc + x_k_tile.sum(dim=-1, keepdim=True), None

        partial_b, _ = for_each_tile(
            sibling_b_body,
            (x_tile,),
            dims=(-1,),
            tile_size=64,
            init=torch.zeros(m_tile, 1, device=X.device, dtype=X.dtype),
        )

        return None, partial_a + partial_b

    _, out = for_each_tile(outer_body, (X, Y), dims=(0, None), tile_size=64, out_dim=0)
    return out


def sibling_nested_reference(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Eager Python nesting of the same tiling, for value assertions."""
    m_tile_size, k_tile_size = 64, 64
    rows = []
    for m_start in range(0, X.shape[0], m_tile_size):
        x_m_tile = X[m_start : m_start + m_tile_size]
        acc_a = torch.zeros(x_m_tile.shape[0], N, device=X.device, dtype=X.dtype)
        for k_start in range(0, x_m_tile.shape[1], k_tile_size):
            x_k_tile = x_m_tile[:, k_start : k_start + k_tile_size] * 1.0
            y_k_tile = Y[k_start : k_start + k_tile_size]
            acc_a = acc_a + x_k_tile @ y_k_tile
        acc_b = torch.zeros(x_m_tile.shape[0], 1, device=X.device, dtype=X.dtype)
        for k_start in range(0, x_m_tile.shape[1], k_tile_size):
            x_k_tile = x_m_tile[:, k_start : k_start + k_tile_size] * 1.0
            acc_b = acc_b + x_k_tile.sum(dim=-1, keepdim=True)
        rows.append(acc_a + acc_b)
    return torch.cat(rows, dim=0)


def sibling_nested_stardep_fn(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Same sibling shape as sibling_nested_fn, but sibling A's tile feeds
    its matmul directly (no intervening elementwise op), while sibling B
    routes through elementwise.

    NOTE (Step 2 finding): This fixture is currently UNCOMPILABLE for the
    same architectural reason as sibling_nested_fn: there is exactly ONE
    marker, the outer for_each_tile's dim=0 marker on x_tile itself, and
    x_tile is handed directly to both sibling_a's and sibling_b's inner
    for_each_tile calls. Each lowers to its own WhileLoop op, and both
    WhileLoops consume the single x_tile marker via StarDep -- giving it 2
    consuming reads instead of 1. The current _consume_tile_dim_markers
    machinery rejects markers with 2+ consuming reads. This is issue #4581
    territory; the bug site is the outer x_tile hand-off, not inside either
    sibling's own K-tiling body. The intended differentiation (sibling A
    STAR_DEP_KEPT, sibling B INLINE_ERASED) cannot be observed until the
    multi-consumer marker case
    is handled. Fixture retained as a structural probe for the eventual fix.
    """

    def outer_body(_, ops):
        x_tile, y_whole = ops
        m_tile = x_tile.shape[0]

        def sibling_a_body(acc, inner_ops):
            x_k_tile, y_k_tile = inner_ops
            return acc + x_k_tile @ y_k_tile, None

        partial_a, _ = for_each_tile(
            sibling_a_body,
            (x_tile, y_whole),
            dims=(-1, 0),
            tile_size=64,
            init=torch.zeros(m_tile, N, device=X.device, dtype=X.dtype),
        )

        def sibling_b_body(acc, inner_ops):
            (x_k_tile,) = inner_ops
            x_k_tile = x_k_tile * 1.0
            return acc + x_k_tile.sum(dim=-1, keepdim=True), None

        partial_b, _ = for_each_tile(
            sibling_b_body,
            (x_tile,),
            dims=(-1,),
            tile_size=64,
            init=torch.zeros(m_tile, 1, device=X.device, dtype=X.dtype),
        )

        return None, partial_a + partial_b

    _, out = for_each_tile(outer_body, (X, Y), dims=(0, None), tile_size=64, out_dim=0)
    return out


def sibling_nested_stardep_reference(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Eager Python nesting of the same tiling, for value assertions."""
    m_tile_size, k_tile_size = 64, 64
    rows = []
    for m_start in range(0, X.shape[0], m_tile_size):
        x_m_tile = X[m_start : m_start + m_tile_size]
        acc_a = torch.zeros(x_m_tile.shape[0], N, device=X.device, dtype=X.dtype)
        for k_start in range(0, x_m_tile.shape[1], k_tile_size):
            x_k_tile = x_m_tile[:, k_start : k_start + k_tile_size]
            y_k_tile = Y[k_start : k_start + k_tile_size]
            acc_a = acc_a + x_k_tile @ y_k_tile
        acc_b = torch.zeros(x_m_tile.shape[0], 1, device=X.device, dtype=X.dtype)
        for k_start in range(0, x_m_tile.shape[1], k_tile_size):
            x_k_tile = x_m_tile[:, k_start : k_start + k_tile_size] * 1.0
            acc_b = acc_b + x_k_tile.sum(dim=-1, keepdim=True)
        rows.append(acc_a + acc_b)
    return torch.cat(rows, dim=0)


LQ, LK, D = 128, 256, 128
SOFTMAX_TILE_SIZE = 128


def attention_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    Q = torch.randn(LQ, D, dtype=torch.float16)
    K = torch.randn(LK, D, dtype=torch.float16)
    V = torch.randn(LK, D, dtype=torch.float16)
    return Q, K, V


def online_softmax_fn(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor
) -> torch.Tensor:
    """Case D: single for_each_tile loop, 3-leaf carry (m, denom, acc).

    Q is closed over whole (not tiled -- the outer Q-loop is deferred to a
    follow-on nested fixture). K/V are Kind.SLICE, co-indexed and tiled along
    Lk. carry = (m, denom, acc): running max, running sum-of-exp, weighted
    accumulator -- the online-softmax recurrence flash attention's inner
    loop needs.
    """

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

    m0 = torch.full((Q.shape[0], 1), float("-inf"), device=Q.device, dtype=Q.dtype)
    denom0 = torch.zeros((Q.shape[0], 1), device=Q.device, dtype=Q.dtype)
    acc0 = torch.zeros_like(Q)

    (m, denom, acc), _ = for_each_tile(
        body,
        (K, V),
        dims=(0, 0),
        tile_size=SOFTMAX_TILE_SIZE,
        init=(m0, denom0, acc0),
    )
    return acc / denom


# Half of LQ (128): the outer loop must make more than one trip to actually
# exercise nesting, so this is deliberately narrower than SOFTMAX_TILE_SIZE
# (128, the inner loop's K/V tile size) rather than equal to it.
NESTED_SOFTMAX_OUTER_TILE_SIZE = 64


def nested_online_softmax_fn(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor
) -> torch.Tensor:
    """Map query rows around the carry-based online-softmax loop."""

    def body(_, tiles):
        (q_tile,) = tiles
        return None, online_softmax_fn(q_tile, K, V)

    _, out = for_each_tile(
        body,
        (Q,),
        dims=(0,),
        tile_size=NESTED_SOFTMAX_OUTER_TILE_SIZE,
        out_dim=0,
    )
    return out


def nested_online_softmax_reference(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor
) -> torch.Tensor:
    """Eager reference for nested_online_softmax_fn: per-row-tile online softmax."""
    rows = []
    for start in range(0, Q.shape[0], NESTED_SOFTMAX_OUTER_TILE_SIZE):
        q_tile = Q[start : start + NESTED_SOFTMAX_OUTER_TILE_SIZE]
        rows.append(online_softmax_reference(q_tile, K, V))
    return torch.cat(rows, dim=0)


def batched_online_softmax_fn(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor
) -> torch.Tensor:
    """Map batches around an Lk carry, staging K/V in the outer loop."""

    def batch_body(_, tiles):
        q_batch, k_batch, v_batch = tiles

        def kv_body(carry, kv_tiles):
            running_max, denominator, accumulator = carry
            k_tile, v_tile = kv_tiles
            scores = q_batch @ k_tile.transpose(-1, -2)
            new_max = torch.maximum(running_max, scores.amax(dim=-1, keepdim=True))
            correction = torch.exp(running_max - new_max)
            probabilities = torch.exp(scores - new_max)
            return (
                new_max,
                denominator * correction + probabilities.sum(dim=-1, keepdim=True),
                accumulator * correction + probabilities @ v_tile,
            ), None

        carry_shape = (*q_batch.shape[:-1], 1)
        (_, denominator, accumulator), _ = for_each_tile(
            kv_body,
            (k_batch, v_batch),
            dims=(-2, -2),
            tile_size=SOFTMAX_TILE_SIZE,
            init=(
                torch.full(
                    carry_shape,
                    float("-inf"),
                    device=Q.device,
                    dtype=Q.dtype,
                ),
                torch.zeros(carry_shape, device=Q.device, dtype=Q.dtype),
                torch.zeros_like(q_batch),
            ),
        )
        return None, accumulator / denominator

    _, out = for_each_tile(
        batch_body,
        (Q, K, V),
        dims=(0, 0, 0),
        tile_size=1,
        out_dim=0,
    )
    return out


def online_softmax_reference(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    tile_size: int = SOFTMAX_TILE_SIZE,
) -> torch.Tensor:
    """Eager fp32 online-softmax, looped in Python -- isolates fixture-math bugs.

    Computed once here and compared against a straightforward softmax(Q @
    K.T) @ V, so a mismatch between "compiled online_softmax_fn" and this
    function isolates a lowering bug, while a mismatch between this function
    and the straightforward softmax would indicate a fixture-math bug caught
    before it ever reaches the compiler.
    """
    Qf, Kf, Vf = Q.float(), K.float(), V.float()
    lk = Kf.shape[0]
    m = torch.full((Qf.shape[0], 1), float("-inf"), dtype=torch.float32)
    denom = torch.zeros((Qf.shape[0], 1), dtype=torch.float32)
    acc = torch.zeros_like(Qf)
    for start in range(0, lk, tile_size):
        k_tile = Kf[start : start + tile_size]
        v_tile = Vf[start : start + tile_size]
        scores = Qf @ k_tile.transpose(-1, -2)
        m_new = torch.maximum(m, scores.amax(dim=-1, keepdim=True))
        correction = torch.exp(m - m_new)
        p = torch.exp(scores - m_new)
        denom = denom * correction + p.sum(dim=-1, keepdim=True)
        acc = acc * correction + p @ v_tile
        m = m_new
    naive = torch.softmax(Qf @ Kf.transpose(-1, -2), dim=-1) @ Vf
    torch.testing.assert_close(acc / denom, naive, atol=1e-2, rtol=1e-2)
    return acc / denom


ROWS, COLS = 8, 16
STICK_ROWS, STICK_COLS = 256, 128


def pointwise_inputs(
    rows: int = ROWS, cols: int = COLS
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(a, b, c) fp32 CPU tensors of shape [rows, cols] for the pointwise fixtures."""
    torch.manual_seed(0)
    a = torch.randn(rows, cols)
    b = torch.randn(rows, cols)
    c = torch.randn(rows, cols)
    return a, b, c


def add_tiled_fn(A: torch.Tensor, B: torch.Tensor, tile_size: int) -> torch.Tensor:
    """Map mode: tile dim 0 of a plain elementwise add. Simplest possible body."""

    def body(_, ops):
        a_tile, b_tile = ops
        return None, a_tile + b_tile

    _, out = for_each_tile(body, (A, B), dims=(0, 0), tile_size=tile_size, out_dim=0)
    return out


def add_tiled_reference(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return A + B


def abs_tiled_fn(A: torch.Tensor, tile_size: int) -> torch.Tensor:
    """Map mode: tile dim 0 of a single-operand abs. No second operand at all."""

    def body(_, ops):
        (a_tile,) = ops
        return None, a_tile.abs()

    _, out = for_each_tile(body, (A,), dims=(0,), tile_size=tile_size, out_dim=0)
    return out


def abs_tiled_reference(A: torch.Tensor) -> torch.Tensor:
    return A.abs()


def upcast_add_tiled_fn(
    A: torch.Tensor, tile_size: int, downcast_in_body: bool
) -> torch.Tensor:
    """Map mode: fp16 -> fp32 conversion inside the body, then ``+ 1``.

    The result returns to fp16 inside the body or, with ``downcast_in_body``
    false, after the loop, so the loop also writes an fp32 output.
    """

    def body(_, ops):
        (a_tile,) = ops
        out = a_tile.float() + 1.0
        return None, out.half() if downcast_in_body else out

    _, out = for_each_tile(body, (A,), dims=(0,), tile_size=tile_size, out_dim=0)
    return out.half()


def upcast_add_tiled_reference(A: torch.Tensor) -> torch.Tensor:
    return (A.float() + 1.0).half()


def mixed_ea_add_tiled_fn(
    A: torch.Tensor, B: torch.Tensor, tile_size: int, upcast_in_body: bool
) -> torch.Tensor:
    """Map mode: a staggered fp16 -> fp32 upcast added to a STANDARD fp32 operand.

    The add mixes element arrangements, so ``insert_ea_shuffle`` shuffles the
    staggered operand inside the loop body. With ``upcast_in_body`` the upcast is
    a stage of the same loop; otherwise it runs once before the loop and the body
    reads a tile of it.
    """
    if upcast_in_body:

        def body(_, ops):
            a_tile, b_tile = ops
            return None, a_tile.float() + b_tile

        _, out = for_each_tile(
            body, (A, B), dims=(0, 0), tile_size=tile_size, out_dim=0
        )
    else:

        def body(_, ops):
            a_tile, b_tile = ops
            return None, a_tile + b_tile

        _, out = for_each_tile(
            body, (A.float(), B), dims=(0, 0), tile_size=tile_size, out_dim=0
        )
    return out.half()


def mixed_ea_add_tiled_reference(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return (A.float() + B).half()


def upcast_add_chain_tiled_fn(A: torch.Tensor, tile_size: int) -> torch.Tensor:
    """``upcast_add_tiled_fn`` with ``downcast_in_body`` false, plus fp32
    pointwise ops between the loop's stacked fp32 output and the final
    ``.half()``.

    The ``* 2 + 3`` readers sit two ops away from the stacked output, so they
    check that the output's staggered element arrangement reaches ops beyond
    the first reader after the loop (issue #6462).
    """

    def body(_, ops):
        (a_tile,) = ops
        return None, a_tile.float() + 1.0

    _, out = for_each_tile(body, (A,), dims=(0,), tile_size=tile_size, out_dim=0)
    return (out * 2.0 + 3.0).half()


def upcast_add_chain_tiled_reference(A: torch.Tensor) -> torch.Tensor:
    return ((A.float() + 1.0) * 2.0 + 3.0).half()


def upcast_add_fp32_out_tiled_fn(A: torch.Tensor, tile_size: int) -> torch.Tensor:
    """``upcast_add_tiled_fn`` with ``downcast_in_body`` false, keeping the
    fp32 output: the loop's staggered stacked output is read back to the host
    directly, one fp32 pointwise op after the loop (issue #6462).
    """

    def body(_, ops):
        (a_tile,) = ops
        return None, a_tile.float() + 1.0

    _, out = for_each_tile(body, (A,), dims=(0,), tile_size=tile_size, out_dim=0)
    return out * 2.0


def upcast_add_fp32_out_tiled_reference(A: torch.Tensor) -> torch.Tensor:
    return (A.float() + 1.0) * 2.0


def abs_add_mul_tiled_fn(
    A: torch.Tensor, B: torch.Tensor, C: torch.Tensor, tile_size: int
) -> torch.Tensor:
    """Map mode: 3-operand pointwise chain abs(a + b) * c, tiled along dim 0."""

    def body(_, ops):
        a_tile, b_tile, c_tile = ops
        return None, (a_tile + b_tile).abs() * c_tile

    _, out = for_each_tile(
        body, (A, B, C), dims=(0, 0, 0), tile_size=tile_size, out_dim=0
    )
    return out


def abs_add_mul_tiled_reference(
    A: torch.Tensor, B: torch.Tensor, C: torch.Tensor
) -> torch.Tensor:
    return (A + B).abs() * C


def gate_up_silu_tiled_fn(X: torch.Tensor, tile_size: int) -> torch.Tensor:
    """Map mode: a fused gate/up activation, splitting each tile's last dim
    with `chunk` inside the body -- the Granite-style ``silu(gate) * up``
    pattern from issue #6329. The upper half's load index is a loop symbol
    PLUS the chunk boundary offset within the SAME tile dimension (e.g.
    ``d1 + cols // 2``), which used to fail to delinearize back into
    per-dim coordinates for the marker inlining and raised instead of
    compiling.
    """

    def body(_, ops):
        (x_tile,) = ops
        gate, up = x_tile.chunk(2, dim=-1)
        return None, F.silu(gate) * up

    _, out = for_each_tile(body, (X,), dims=(0,), tile_size=tile_size, out_dim=0)
    return out


def gate_up_silu_tiled_reference(X: torch.Tensor) -> torch.Tensor:
    gate, up = X.chunk(2, dim=-1)
    return F.silu(gate) * up


def softmax_row_tiled_fn(X: torch.Tensor, tile_size: int) -> torch.Tensor:
    """Map mode: row-tile dim 0, softmax the (whole, untiled) last dim per tile.

    The reduction lives entirely inside the tile body on the untiled column
    dim, so a multi-stick tile_size exercises the per-tile device_size[1]
    invariant: a bug that shrinks the row-stride dimension corrupts all stick
    groups after the first in each non-first tile, and only shows up once a
    tile spans more than one stick's worth of columns.
    """

    def body(_, ops):
        (x_tile,) = ops
        return None, torch.softmax(x_tile, dim=-1)

    _, out = for_each_tile(body, (X,), dims=(0,), tile_size=tile_size, out_dim=0)
    return out


def softmax_row_tiled_reference(X: torch.Tensor) -> torch.Tensor:
    return torch.softmax(X, dim=-1)


def layer_norm_row_tiled_fn(
    X: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, tile_size: int
) -> torch.Tensor:
    """Map mode: row-tile dim 0, layer_norm the (whole, untiled) last dim per
    tile, with weight/bias carried into the body as untiled operands.

    Regression fixture for #6612: ``spyre_layer_norm`` decomposes into
    ``exx2`` -> ``layernormscale`` -> ``layernormnorm``, and ``layernormnorm``
    legitimately mixes an ``EXX2``-arranged mean/norm_mean operand with the
    ``STANDARD`` weight/bias -- a pattern ``validate_ops`` only recognizes as
    legitimate when it can correctly name the producing op from the buffer's
    FX origins. Inside a spliced for_each_tile/while_loop body that lookup
    used to pick the enclosing ``while_loop`` HOP node instead, so this case
    used to fail to compile even though the plain (non-tiled) layer_norm
    always worked.
    """

    def body(_, ops):
        x_tile, w, b = ops
        return None, F.layer_norm(x_tile, (x_tile.shape[-1],), w, b, eps=1e-12)

    _, out = for_each_tile(
        body, (X, weight, bias), dims=(0, None, None), tile_size=tile_size, out_dim=0
    )
    return out


def layer_norm_row_tiled_reference(
    X: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    return F.layer_norm(X, (X.shape[-1],), weight, bias, eps=1e-12)


def reshape_sum_tiled_fn(
    X: torch.Tensor, tile_size: int, group: int, dim: int = 0
) -> torch.Tensor:
    """Map mode: reshape each tile to (group, -1, cols) and reduce dim 0.

    The reduction axis exists only in the reshaped view of the tile, so its
    input stride is a multiple of the tile's own row stride -- the load
    shape whose reduce variable used to be dropped while inlining the tile
    marker (issue #6407). ``dim=1`` tiles columns: the tile then reads its
    input at a row stride different from its own layout's, so the read is
    only right if the reduce term is folded into the row dim.
    """

    def body(_, ops):
        (x_tile,) = ops
        return None, x_tile.reshape(group, -1, x_tile.shape[-1]).sum(dim=0)

    _, out = for_each_tile(body, (X,), dims=(dim,), tile_size=tile_size, out_dim=dim)
    return out


def reshape_sum_tiled_reference(
    X: torch.Tensor, tile_size: int, group: int, dim: int = 0
) -> torch.Tensor:
    return torch.cat(
        [
            tile.reshape(group, -1, tile.shape[-1]).sum(dim=0)
            for tile in X.split(tile_size, dim=dim)
        ],
        dim=dim,
    )


def reshape_mul_sum_tiled_fn(
    X: torch.Tensor, W: torch.Tensor, tile_size: int, group: int
) -> torch.Tensor:
    """Map mode: reduce (row-tile * W) over a reshaped axis, W passed whole.

    W's read keeps the reduce variable even where the tile's read loses it,
    so issue #6407 did not crash here: it compiled and every reduce step read
    the same window of the tile.
    """

    def body(_, ops):
        x_tile, w = ops
        shape = (group, -1, x_tile.shape[-1])
        return None, (x_tile.reshape(shape) * w.reshape(shape)).sum(dim=0)

    _, out = for_each_tile(body, (X, W), dims=(0, None), tile_size=tile_size, out_dim=0)
    return out


def reshape_mul_sum_tiled_reference(
    X: torch.Tensor, W: torch.Tensor, tile_size: int, group: int
) -> torch.Tensor:
    shape = (group, -1, X.shape[-1])
    return torch.cat(
        [
            (tile.reshape(shape) * W.reshape(shape)).sum(dim=0)
            for tile in X.split(tile_size, dim=0)
        ],
        dim=0,
    )


def nested_add_outer_row_inner_col_fn(
    A: torch.Tensor,
    B: torch.Tensor,
    outer_tile_size: int,
    inner_tile_size: int,
) -> torch.Tensor:
    """Two-level pure map/map nesting: outer tiles dim 0, inner tiles dim 1.

    Both levels are plain map mode (init=None) -- no carry at either level --
    to keep this tier simpler than the carry-based nested fixtures above
    (nested_split_m_then_k_fn, triple_nested_stardep_*). The outer loop's
    per-row tile is itself for_each_tile-split along the (now 1-D) column
    axis, so this drives dimension-provenance resolution across two levels
    where each level owns a DIFFERENT dim of the original 2-D operands,
    rather than the same dim revisited (map-then-carry) or a third batch dim
    layered on top (triple-nested).
    """

    def outer_body(_, outer_ops):
        a_row, b_row = outer_ops  # each [outer_tile_size, cols]

        def inner_body(_, inner_ops):
            a_col, b_col = inner_ops  # each [outer_tile_size, inner_tile_size]
            return None, a_col + b_col

        _, row_out = for_each_tile(
            inner_body,
            (a_row, b_row),
            dims=(1, 1),
            tile_size=inner_tile_size,
            out_dim=1,
        )
        return None, row_out

    _, out = for_each_tile(
        outer_body, (A, B), dims=(0, 0), tile_size=outer_tile_size, out_dim=0
    )
    return out


def nested_add_outer_row_inner_col_reference(
    A: torch.Tensor, B: torch.Tensor
) -> torch.Tensor:
    """Eager Python nesting of the same two-level row/col tiling."""
    return A + B


PAGE_POOL, PAGE_BLOCKS, PAGE_SIZE, PAGE_HS, PAGE_LQ = 8, 4, 32, 64, 32
INT32_ELEMS_PER_STICK = 32
PAGE_ORDER = (5, 2, 7, 0)


def paged_gather_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(pages, block table, query) for paged attention's in-body page gather.

    The table mirrors what spyre-inference's paged attention passes: one
    stick-wide int32 row per active block, page index at column 0.
    """
    torch.manual_seed(0)
    pages = torch.randn(PAGE_POOL, PAGE_SIZE, PAGE_HS, dtype=torch.float16)
    q = torch.randn(PAGE_LQ, PAGE_HS, dtype=torch.float16)
    table = torch.zeros(PAGE_BLOCKS, INT32_ELEMS_PER_STICK, dtype=torch.int32)
    for i, page in enumerate(PAGE_ORDER):
        table[i, 0] = page
    return pages, table, q


def paged_gather_fn(
    pages: torch.Tensor, table: torch.Tensor, q: torch.Tensor
) -> torch.Tensor:
    """Case 3 (Kind.GATHER): gather one page per trip from inside the body.

    The tiled operand is the block table, not the pages: the body reads its
    own page index out of the tile and gathers with it, so the whole page pool
    stays invariant and only one page is live per trip. That index is a POINT
    read -- one int32 element whose address moves with the spliced loop var and
    which carries no iteration dim of its own -- so it is the shape coarse
    tiling reads off the index rather than from a tiled dim. Pre-gathering the pages
    ahead of the loop would compile without any of that, at the cost of keeping
    the whole sequence's K/V live across it.
    """

    def body(acc, tiles):
        table_row, pages_all, q_whole = tiles
        page_idx = table_row[0, 0:1]
        page = pages_all.index_select(0, page_idx).squeeze(0)
        scores = q_whole @ page.transpose(0, 1)
        return acc + scores @ page, None

    acc0 = torch.zeros(PAGE_LQ, PAGE_HS, device=q.device, dtype=q.dtype)
    final, _ = for_each_tile(
        body,
        (table, pages, q),
        dims=(0, None, None),
        tile_size=1,
        init=acc0,
    )
    return final


def paged_gather_reference(pages: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """The same accumulation in fp32 on CPU, looped in Python over PAGE_ORDER."""
    pf, qf = pages.float(), q.float()
    acc = torch.zeros(q.shape[0], PAGE_HS)
    for p in PAGE_ORDER:
        page = pf[p]
        acc = acc + (qf @ page.transpose(0, 1)) @ page
    return acc


def paged_gather_kv_inputs() -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """(k pages, v pages, block table, query) -- two pools, one shared index."""
    torch.manual_seed(0)
    k_pages = torch.randn(PAGE_POOL, PAGE_SIZE, PAGE_HS, dtype=torch.float16)
    v_pages = torch.randn(PAGE_POOL, PAGE_SIZE, PAGE_HS, dtype=torch.float16)
    q = torch.randn(PAGE_LQ, PAGE_HS, dtype=torch.float16)
    table = torch.zeros(PAGE_BLOCKS, INT32_ELEMS_PER_STICK, dtype=torch.int32)
    for i, page in enumerate(PAGE_ORDER):
        table[i, 0] = page
    return k_pages, v_pages, table, q


def paged_gather_kv_fn(
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    table: torch.Tensor,
    q: torch.Tensor,
) -> torch.Tensor:
    """paged_gather_fn with separate K and V pools -- ONE marker, TWO consumers.

    The only structural difference from paged_gather_fn is the one that
    matters to _consume_tile_dim_markers: the page index sliced out of the
    tiled block table feeds two ``index_select``s (K's page and V's page)
    instead of one, so the block table's single dim=0 tile_dim_marker ends up
    with two consuming reads, both ComputedBuffer/MemoryDep-shaped. That is
    exactly what spyre-inference's page_attn_kernel does, and the same
    multi-ComputedBuffer-consumer shape softmax_row_tiled_fn reaches through
    torch.softmax's amax/sub siblings -- reached here through a second real
    consumer op rather than a decomposition, and with a per-trip advance on
    the marker that a dropped consumer turns into wrong numerics.

    Keeping K and V in separate matmuls (Q@K^T, then P@V) matters too: with
    one shared pool, or with both gathers feeding a single elementwise
    expression, Inductor fuses the two gathers into one pointwise
    ComputedBuffer whose two identical marker deps dedupe to a single read --
    which silently does not exercise the multi-consumer path at all.
    """

    def body(acc, tiles):
        table_row, k_all, v_all, q_whole = tiles
        page_idx = table_row[0, 0:1]
        k_page = k_all.index_select(0, page_idx).squeeze(0)
        v_page = v_all.index_select(0, page_idx).squeeze(0)
        scores = q_whole @ k_page.transpose(0, 1)
        return acc + scores @ v_page, None

    acc0 = torch.zeros(PAGE_LQ, PAGE_HS, device=q.device, dtype=q.dtype)
    final, _ = for_each_tile(
        body,
        (table, k_pages, v_pages, q),
        dims=(0, None, None, None),
        tile_size=1,
        init=acc0,
    )
    return final


def paged_gather_kv_reference(
    k_pages: torch.Tensor, v_pages: torch.Tensor, q: torch.Tensor
) -> torch.Tensor:
    """The same accumulation in fp32 on CPU, looped in Python over PAGE_ORDER."""
    kf, vf, qf = k_pages.float(), v_pages.float(), q.float()
    acc = torch.zeros(PAGE_LQ, PAGE_HS)
    for p in PAGE_ORDER:
        acc = acc + (qf @ kf[p].transpose(0, 1)) @ vf[p]
    return acc


def paged_gather_kv_one_hinted_fn(
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    table: torch.Tensor,
    q: torch.Tensor,
) -> torch.Tensor:
    """Two sibling paged_gather_kv_fn-shaped scans; only the second carries a
    spyre_hint on its K/V-page gather and matmuls, like spyre-inference's real
    page_attn_head_major_prefill_kernel block_body (K/V gather + Q@K^T, P@V).

    Regression fixture for recover_spyre_hints's scan<->while_loop_body
    positional pairing (torch-spyre PR #5057 / cyang49's review): the first
    scan is deliberately unhinted so collect_spyre_hints must still snapshot
    it (as an empty entry) -- otherwise the second scan's hinted body would
    shift out of alignment against `body_nodes` in
    _recover_hop_subgraph_hints and lose its hint.
    """
    from torch_spyre._inductor import spyre_hint

    def plain_body(acc, tiles):
        table_row, k_all, v_all, q_whole = tiles
        page_idx = table_row[0, 0:1]
        k_page = k_all.index_select(0, page_idx).squeeze(0)
        v_page = v_all.index_select(0, page_idx).squeeze(0)
        scores = q_whole @ k_page.transpose(0, 1)
        return acc + scores @ v_page, None

    def hinted_body(acc, tiles):
        table_row, k_all, v_all, q_whole = tiles
        page_idx = table_row[0, 0:1]
        matmul_split = {"Lq": 4}
        with spyre_hint(named_dims=["Pool", "Hs"], work_div=matmul_split):
            k_page = k_all.index_select(0, page_idx).squeeze(0)
            v_page = v_all.index_select(0, page_idx).squeeze(0)
        with spyre_hint(named_dims=["Lq", "Pool"], work_div=matmul_split):
            scores = q_whole @ k_page.transpose(0, 1)
        with spyre_hint(named_dims=["Lq", "Hs"], work_div=matmul_split):
            out_tile = scores @ v_page
        return acc + out_tile, None

    acc0 = torch.zeros(PAGE_LQ, PAGE_HS, device=q.device, dtype=q.dtype)
    a, _ = for_each_tile(
        plain_body,
        (table, k_pages, v_pages, q),
        dims=(0, None, None, None),
        tile_size=1,
        init=acc0,
    )
    b, _ = for_each_tile(
        hinted_body,
        (table, k_pages, v_pages, q),
        dims=(0, None, None, None),
        tile_size=1,
        init=acc0,
    )
    return a + b


# Half of PAGE_LQ (32): like NESTED_SOFTMAX_OUTER_TILE_SIZE above, chosen so
# the outer loop makes more than one trip.
NESTED_GATHER_OUTER_TILE_SIZE = PAGE_LQ // 2


def paged_gather_nested_fn(
    pages: torch.Tensor, table: torch.Tensor, q: torch.Tensor
) -> torch.Tensor:
    """Nested case: outer for_each_tile maps Q rows; inner gathers one page
    per trip (Kind.GATHER nested inside another for_each_tile level).

    Each outer Q-tile re-runs the full inner paged-gather loop over every
    block in the table, mirroring how paged attention would tile queries
    while still visiting every KV page per query tile. The inner body is
    paged_gather_fn's own gather-mode body (tiled block table, invariant
    page pool, one page per trip via a POINT read of the page index) --
    see paged_gather_fn's docstring for the coarse-tiling mechanics that
    read exercises on its own; here it additionally has to survive being
    re-spliced once per outer trip.
    """

    def outer_body(_, outer_tiles):
        (q_tile,) = outer_tiles
        q_tile_rows = q_tile.shape[0]

        def inner_body(acc, inner_tiles):
            table_row, pages_all, q_whole = inner_tiles
            page_idx = table_row[0, 0:1]
            page = pages_all.index_select(0, page_idx).squeeze(0)
            scores = q_whole @ page.transpose(0, 1)
            return acc + scores @ page, None

        acc0 = torch.zeros(q_tile_rows, PAGE_HS, device=q.device, dtype=q.dtype)
        final, _ = for_each_tile(
            inner_body,
            (table, pages, q_tile),
            dims=(0, None, None),
            tile_size=1,
            init=acc0,
        )
        return None, final

    _, out = for_each_tile(
        outer_body, (q,), dims=(0,), tile_size=NESTED_GATHER_OUTER_TILE_SIZE, out_dim=0
    )
    return out


def paged_gather_nested_reference(pages: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Eager Python nesting of the same tiling, for value assertions."""
    rows = []
    for start in range(0, q.shape[0], NESTED_GATHER_OUTER_TILE_SIZE):
        end = start + NESTED_GATHER_OUTER_TILE_SIZE
        rows.append(paged_gather_reference(pages, q[start:end]))
    return torch.cat(rows, dim=0)


@contextlib.contextmanager
def _post_grad_graphs():
    """Capture each post-grad graph right after decompose_scan_to_while_loop runs.

    post_grad_custom_post_pass fires BEFORE that decomposition, so a custom
    pass cannot see the while_loop node; wrapping the decomposition itself
    can. Inductor has no built-in hook for "give me the post-grad graph",
    so this monkey-patches the (now permanent, #4136-landed) decomposition
    function for the duration of one compile.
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


def capture_post_grad_while_loop(
    fn: Callable[..., torch.Tensor], args: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, torch.fx.GraphModule]:
    """Compile fn(*args); return (output, the post-grad graph module).

    Asserts the returned graph module contains a real `while_loop` node
    once fully lowered by decompose_scan_to_while_loop -- these fixtures
    exist specifically to drive that node into torch-spyre's
    CustomPreSchedulingPasses.
    """
    torch._dynamo.reset()
    with _post_grad_graphs() as graphs:
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        out, _code = run_and_get_code(compiled, *args)
    assert graphs, "no post-grad graph captured (FX graph cache hit?)"
    gm = graphs[-1]
    found = any(
        "while_loop" in str(node.target)
        for node in gm.graph.nodes
        if node.op == "call_function"
    )
    assert found, "expected a while_loop node in the post-grad graph"
    return out, gm


def consumed_row_inputs() -> tuple[torch.Tensor]:
    """A tiny int/float block table whose tiled dim is CONSUMED by the body.

    table[2, 32] tiled along dim 0 (tile_size 1); the body reads the whole
    consumed row (``tiles[0][0, :]``), so the marker's tiled axis is sliced to
    a constant. The marker's own read index over the flat table is
    ``e + 32 * u0`` with ``range(e) == 32`` -- the exact coefficient
    coincidence (coeff(u0)=32 == coeff(e)*range(e)=1*32) that makes
    lookup_marker_dim falsely resolve a surviving tiled position for a
    consumed axis.
    """
    table = torch.arange(2 * 32, dtype=torch.float16).reshape(2, 32)
    return (table,)


def consumed_row_fn(table: torch.Tensor) -> torch.Tensor:
    """for_each_tile over table's dim 0; the tile axis is consumed in-body."""
    from torch_spyre._inductor.wsr import for_each_tile

    def body(acc, tiles):
        return acc + tiles[0][0, :], None

    acc0 = torch.zeros_like(table[0])
    final, _ = for_each_tile(body, (table,), dims=(0,), tile_size=1, init=acc0)
    return final


def scatter_carry_fn(values, indices, output, *, transpose_source=False):
    from torch_spyre._inductor.wsr import for_each_tile

    def body(carry, tiles):
        acc, dst = carry
        value, ids = tiles
        updated = acc + value[0]
        source = updated.permute(2, 0, 1) if transpose_source else updated
        return (updated, dst.index_copy(0, ids[0], source)), None

    (_, result), _ = for_each_tile(
        body,
        (values, indices),
        dims=(0, 0),
        tile_size=1,
        init=(torch.zeros_like(values[0]), output),
    )
    return result


def scatter_add_zero_init_fn(values, indices, *, rows):
    """An in-graph zero accumulator that every step ``index_add``s into.

    The functional ``index_add`` clones its destination and scatters into the
    clone; once ``apply_loop_carries`` binds that clone to the accumulator, it
    is a full-buffer identity copy of the storage into itself on every trip,
    which ``loop_carries.elide_loop_carry_self_copies`` removes. This is the
    routed-MoE accumulate shape the pass exists for.
    """
    from torch_spyre._inductor.wsr import for_each_tile

    def body(dst, tiles):
        value, ids = tiles
        return dst.index_add(0, ids[0], value[0]), None

    init = torch.zeros(rows, values.shape[-1], dtype=values.dtype, device=values.device)
    result, _ = for_each_tile(
        body, (values, indices), dims=(0, 0), tile_size=1, init=init
    )
    return result


def scatter_carry_old_value_fn(values, indices, output):
    from torch_spyre._inductor.wsr import for_each_tile

    def body(dst, tiles):
        value, ids = tiles
        new = dst.index_copy(0, ids[0], value[0])
        return new, dst.sum(dim=0).unsqueeze(0)

    return for_each_tile(
        body, (values, indices), dims=(0, 0), tile_size=1, init=output, out_dim=0
    )


def kv_cache_write_tiled_fn(
    key_cache, value_cache, key, value, positions, *, tile_size
):
    """A KV-cache write (``index_copy`` keyed by a data-dependent row) tiled
    by ``for_each_tile`` -- issue #6483.

    Unlike ``scatter_carry_fn``/``scatter_carry_old_value_fn`` above, the
    carry here is written by ``index_copy`` ALONE: no accumulate, no
    reduction op shares the loop body with it. That is what makes this
    Scatter op's write index carry nothing but the data-dependent row
    symbol (e.g. ``d1 + 128*tmp0``) -- the WhileLoop-splice loop var never
    appears in it, even though ``for_each_tile`` still stamps that var's
    ``dim_hints`` onto the op simply for being part of the spliced body.
    ``pass_utils.op_out_coords`` used to fold that irrelevant loop var into
    ``indirect_sizes`` unconditionally, turning the Scatter op's
    deliberate "size unknown, skip" ``None`` into a dict missing the real
    row symbol, and crashing with "indirect symbol tmp0 not found in
    indirect_sizes {u0: N}".
    """
    from torch_spyre._inductor.wsr import for_each_tile

    def body(carry, tiles):
        key_tile, value_tile, position_tile = tiles
        next_key = carry[0].index_copy(0, position_tile, key_tile)
        next_value = carry[1].index_copy(0, position_tile, value_tile)
        return (next_key, next_value), None

    (result_key, result_value), _ = for_each_tile(
        body,
        (key, value, positions),
        dims=(0, 0, 0),
        tile_size=tile_size,
        init=(key_cache, value_cache),
    )
    return result_key, result_value


def index_copy_into_cloned_tile_fn(cache, value, slot, *, tile_size):
    """``blk = tile.clone(); blk.index_copy_(...); return blk`` under
    ``out_dim`` map-mode stacking -- issue #6412.

    Unlike ``kv_cache_write_tiled_fn`` above (a carry written by
    ``index_copy``), this body has NO user carry at all (``init=None``):
    `for_each_tile` threads a synthetic step counter instead, and the
    body's own tile output (``blk``) is stacked into the final result via
    plain ``scan`` ``ys`` semantics. Upstream ``scan``'s own
    ``while_loop`` lowering implements that stacking internally as a
    SEPARATE carry mutated through a view (``select`` then ``copy_``) --
    positionally indistinguishable from a real accumulator carry at the
    ``ir.WhileLoop`` level, which `for_each_tile_lowering.py`'s
    ``_stacking_carry_indices`` correctly classifies as ``stacking``, not
    ``accumulator``.

    The actual bug lived one level deeper: `blk`'s own tile is cache's
    ``tile_dim_marker`` (a per-trip, local view of ``cache``), and
    ``index_copy_`` mutates THAT marker buffer in place -- its destination
    row (``slot``) is a loaded, data-dependent value, not an affine
    function of the loop var, so the actual write is a genuine ``Scatter``
    targeting the marker's own buffer via ``MutationLayoutSHOULDREMOVE``.
    `_consume_tile_dim_markers` erases a marker by inlining its (read-only)
    body into each consumer that reads it -- correct for an ordinary,
    never-mutated marker, but this marker is ALSO the Scatter's mutation
    target: inlining it into the consumer that stacks `blk` into the final
    result substituted the marker's RAW, pre-mutation input for that read,
    silently discarding the entire scatter with no error at all. Every
    position outside the scattered row stayed correct (the marker's own
    read-only transform is exact there); only the scattered row was wrong
    -- stale at the old cache value for roughly half of it, and corrupted
    by a mismatched row's value for the rest.
    """
    from torch_spyre._inductor.wsr import for_each_tile

    def body(_carry, tiles):
        tile, value_tile, slot_tile = tiles
        blk = tile.clone()
        blk.index_copy_(1, slot_tile, value_tile.unsqueeze(1))
        return None, blk

    _, result = for_each_tile(
        body,
        (cache, value, slot),
        dims=(0, 0, None),
        tile_size=tile_size,
        out_dim=0,
    )
    return result


def cast_to_int32_tiled_fn(x, *, tile_size):
    """A plain cast to ``int32`` on each tile.

    The device has no truncation op, so a float -> int cast routes through
    ``lower_trunc``, synthesized as ``floor(|x|) * clip(x, -1, 1)``. A
    ``float16``/``bfloat16`` source additionally round-trips through
    ``float32`` first (``to_dtype``'s ``float16_format`` branch), fusing a
    second conversion around the same ``lower_trunc`` body.
    """
    from torch_spyre._inductor.wsr import for_each_tile

    def body(_carry, tiles):
        return None, tiles[0].to(torch.int32)

    _, out = for_each_tile(body, (x,), dims=(0,), tile_size=tile_size, out_dim=0)
    return out


def gather_by_body_index_tiled_fn(
    entries: torch.Tensor, pool: torch.Tensor
) -> torch.Tensor:
    """Map mode, one token per trip: the body casts its index, then gathers with it.

    ``entries`` is ``[T, K, 32]`` fp32 with entry ``k`` of token ``t`` in every lane
    of its stick, as a gathered MoE builds them. The body reads the entry as the max
    over the stick, casts it to int32 and gathers those ``K`` rows of ``pool``.
    """

    def body(_, ops):
        e_tile, rows = ops
        index = e_tile.amax(-1).to(torch.int32).reshape(-1)
        return None, rows[index].unsqueeze(0)

    _, out = for_each_tile(
        body, (entries, pool), dims=(0, None), tile_size=1, out_dim=0
    )
    return out


def gather_by_body_index_tiled_reference(
    entries: torch.Tensor, pool: torch.Tensor
) -> torch.Tensor:
    return pool[entries[..., 0].to(torch.int64)]


def gather_by_body_packed_index_tiled_fn(
    rows: torch.Tensor, pool: torch.Tensor
) -> torch.Tensor:
    """Map mode, one token per trip: the body casts a packed row, then gathers.

    ``rows`` is ``[T, K]`` fp32, so a trip's ``K`` entries land side by side in
    one stick -- unlike ``gather_by_body_index_tiled_fn``'s ``amax`` over a
    ``[T, K, 32]`` operand, whose reduction already spaces each entry its own
    stick apart before the cast. The cast here keeps the packed layout, so the
    gather reads ``K`` entries sharing a stick: the case
    ``_spread_small_gather_index`` has to relayout before the entry dim can
    split.
    """

    def body(_, ops):
        (r,) = ops
        index = r.reshape(-1).to(torch.int32)
        return None, pool[index].unsqueeze(0)

    _, out = for_each_tile(body, (rows,), dims=(0,), tile_size=1, out_dim=0)
    return out


def gather_by_body_packed_index_tiled_reference(
    rows: torch.Tensor, pool: torch.Tensor
) -> torch.Tensor:
    return pool[rows.to(torch.int64)]


def gather_by_loop_invariant_index_tiled_fn(
    x: torch.Tensor, pool: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    """Map mode: each trip adds a tile of ``x`` to the same rows of ``pool``,
    gathered through ``idx``, which is loop-invariant -- not computed inside the
    loop and not sliced per trip. ``_spread_small_gather_index`` must leave this
    index alone (its ``shared_loop_depth`` with the gather is 0, not the gather's
    loop depth), rather than try to spread it: the restickify-padding clone in
    front of the copy does not join the loop today, independent of that check
    (issue #7036), and a wrong spread decision here hits that gap.
    """

    def body(_, ops):
        x_tile, p, i = ops
        return None, x_tile + p[i].unsqueeze(0)

    _, out = for_each_tile(
        body, (x, pool, idx), dims=(0, None, None), tile_size=1, out_dim=0
    )
    return out


def gather_by_loop_invariant_index_tiled_reference(
    x: torch.Tensor, pool: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    return x + pool[idx].unsqueeze(0)


# ---------------------------------------------------------------------------
# Graph-shape fixtures: for_each_tile bodies that interact with other passes
# (restickify, views, broadcast, outside consumers, E-tiled matmul, carried
# reductions).  Each *_fn returns the compiled result; each *_reference
# computes the CPU expectation from the same fp16 operands.
# ---------------------------------------------------------------------------


def shaped_randn(*shape: int, seed: int = 0) -> torch.Tensor:
    """Deterministic fp16 CPU tensor, independent of global RNG state."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=gen).to(torch.float16)


def add_3d_tiled_fn(
    A: torch.Tensor, B: torch.Tensor, dim: int, tile_size: int
) -> torch.Tensor:
    """Map mode: tile a plain 3-D add along ``dim`` (outer or middle)."""

    def body(_, ops):
        a_tile, b_tile = ops
        return None, a_tile + b_tile

    _, out = for_each_tile(
        body, (A, B), dims=(dim, dim), tile_size=tile_size, out_dim=dim
    )
    return out


def restickify_add_fn(A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """a.t() + x, tiled on the result's dim 0 (= a's dim 1): a restickify per tile."""

    def body(_, ops):
        a_tile, x_tile = ops
        return None, a_tile.t() + x_tile

    _, out = for_each_tile(body, (A, X), dims=(1, 0), tile_size=64, out_dim=0)
    return out


def restickify_transpose12_fn(A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """a.transpose(1, 2) + x, tiled on the result's dim 1 (= a's dim 2)."""

    def body(_, ops):
        a_tile, x_tile = ops
        return None, a_tile.transpose(1, 2) + x_tile

    _, out = for_each_tile(body, (A, X), dims=(2, 1), tile_size=32, out_dim=1)
    return out


def restickify_matmul_xt_y_fn(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """x.t() @ y, tiled on the result's M (= x's dim 1); y is invariant."""

    def body(_, ops):
        x_tile, y_whole = ops
        return None, x_tile.t() @ y_whole

    _, out = for_each_tile(body, (X, Y), dims=(1, None), tile_size=64, out_dim=0)
    return out


# -- Embedding gather with a loop-invariant restickified table (issue #6277) --

EMBED_TABLE_ROWS, EMBED_TABLE_HIDDEN, EMBED_VOCAB = 49216, 4096, 49159
EMBED_TOKENS, EMBED_TILE = 256, 64


def embedding_restickify_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    """(table, ids) sized to reproduce issue #6277.

    table is a (49216, 4096) fp16 gather source: 403 MB, over the 256 MB
    per-core span limit were it ever resident on one core in full -- the
    span insert_restickify's full-table copy carries before any
    work-division split. ids draws EMBED_TOKENS random rows from it, tiled
    EMBED_TILE at a time by the for_each_tile loop below.
    """
    gen = torch.Generator().manual_seed(0)
    table = (
        torch.randn(EMBED_TABLE_ROWS, EMBED_TABLE_HIDDEN, generator=gen) * 0.02
    ).to(torch.float16)
    ids = torch.randint(
        0, EMBED_VOCAB, (EMBED_TOKENS, 1), generator=gen, dtype=torch.int64
    )
    return table, ids


def embedding_restickify_table_fn(
    table: torch.Tensor, ids: torch.Tensor
) -> torch.Tensor:
    """F.embedding(ids, table): ids tiled by for_each_tile, table invariant.

    Regression fixture for issue #6277. `table` is not itself a tiled
    operand (dims=(None, 0)): the indirect-access layout the embedding op
    needs forces insert_restickify.py to materialize a full, untiled
    relayout copy of `table` inside the loop body. Building that copy calls
    the old _transfer_loop_info's `elif hasattr(op, "loop_member")` branch, which deep-
    copies the embedding consumer's LoopMember onto the copy buffer.
    Before the fix, the consumer's own `loop_tiled_dims` (its per-tile token
    axis) survived that copy onto the table buffer's unrelated row dim;
    work_division_constraints.py's coarse_tile_local_dim_split_domains then
    read that as "the copy's row dim is loop-tiled" and pinned its core
    split to 1 -- blocking the only split that keeps the 403 MB copy under
    the 256 MB per-core span limit, so this failed with "per-core tensor
    span 384.500 MB ... exceeds hardware limit of 256.00 MB" even though
    plain (non-looped) embedding over the same table compiles fine (see
    test_embedding_large_vocab_table_no_span_overflow in
    test_indirect_access_gather.py).
    """

    def body(_, tiles):
        table_whole, id_tile = tiles
        return None, F.embedding(id_tile.flatten().long(), table_whole)

    _, out = for_each_tile(
        body, (table, ids), dims=(None, 0), tile_size=EMBED_TILE, out_dim=0
    )
    return out


def matmul_x_yt_tile_m_fn(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """x @ y.t() (the nn.Linear weight pattern), tiled on M; y is invariant."""

    def body(_, ops):
        x_tile, y_whole = ops
        return None, x_tile @ y_whole.t()

    _, out = for_each_tile(body, (X, Y), dims=(0, None), tile_size=64, out_dim=0)
    return out


def matmul_x_yt_tile_n_fn(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """x @ y.t(), tiled on N (y's dim 0); x is invariant."""

    def body(_, ops):
        x_whole, y_tile = ops
        return None, x_whole @ y_tile.t()

    _, out = for_each_tile(body, (X, Y), dims=(None, 0), tile_size=64, out_dim=1)
    return out


def matmul_x_yt_nested_fn(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """x @ y.t() with the outer loop on M and the inner loop on N."""

    def outer_body(_, outer_ops):
        x_rows, y_whole = outer_ops

        def inner_body(_, inner_ops):
            x_block, y_block = inner_ops
            return None, x_block @ y_block.t()

        _, row_out = for_each_tile(
            inner_body, (x_rows, y_whole), dims=(None, 0), tile_size=64, out_dim=1
        )
        return None, row_out

    _, out = for_each_tile(outer_body, (X, Y), dims=(0, None), tile_size=64, out_dim=0)
    return out


def matmul_xt_y_tile_n_fn(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """x.t() @ y, tiled on N (y's dim 1); x is invariant."""

    def body(_, ops):
        x_whole, y_tile = ops
        return None, x_whole.t() @ y_tile

    _, out = for_each_tile(body, (X, Y), dims=(None, 1), tile_size=128, out_dim=1)
    return out


def matmul_xt_y_nested_fn(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """x.t() @ y with the outer loop on M (x's dim 1) and the inner loop on N."""

    def outer_body(_, outer_ops):
        x_cols, y_whole = outer_ops

        def inner_body(_, inner_ops):
            x_block, y_block = inner_ops
            return None, x_block.t() @ y_block

        _, row_out = for_each_tile(
            inner_body, (x_cols, y_whole), dims=(None, 1), tile_size=128, out_dim=1
        )
        return None, row_out

    _, out = for_each_tile(outer_body, (X, Y), dims=(1, None), tile_size=128, out_dim=0)
    return out


def gram_tile_fn(X: torch.Tensor, tile_size: int) -> torch.Tensor:
    """Map mode: row-tile dim 0, self-contract each tile against its own
    transpose (``tile @ tile.T``) inside the body -- issue #6479's shape.

    The tile's marker is read from TWO load sites within the SAME matmul
    consumer op (once plain, once through ``.transpose``), unlike
    softmax_row_tiled_fn's amax/sub siblings above (two separate consumer
    ops each reading the marker once) or test_carry_mode_split_k_self_
    matmul in test_for_each_tile_e2e.py (which sidesteps this exact gap by
    passing the one input as two separate for_each_tile operands instead
    of letting the body read a single tiled operand twice).
    """

    def body(_, ops):
        (x_tile,) = ops
        return None, torch.matmul(x_tile, x_tile.transpose(0, 1))

    _, out = for_each_tile(body, (X,), dims=(0,), tile_size=tile_size, out_dim=0)
    return out


def symmetric_self_add_tile_fn(X: torch.Tensor, tile_size: int) -> torch.Tensor:
    """Map mode: row-tile a SQUARE input on dim 0, add each tile to its own
    transpose inside the body (``tile + tile.T``) -- the same single-marker,
    dual-load-site shape as gram_tile_fn's self-matmul above (issue #6479),
    but elementwise rather than a matmul.

    A matmul lowers on TestConsumeTileDimMarkers's CPU-only `_run_graph`
    fixture as an aten-fallback ExternKernelOut -- a StarDep-shaped
    consumer (see test_split_k_marker_resolves_reduction_dim's docstring in
    test_for_each_tile_lowering.py) -- so it cannot exercise the
    ComputedBuffer/_inline_marker_into_consumer branch this bug lives in
    without a real Spyre-device compile. A plain elementwise add lowers to
    a generic Pointwise ComputedBuffer on any device, including that
    device-less CPU fixture, so this variant is what pins the bug's exact
    mechanism (dedup'd consumer collection + multi-load-site marker_map
    bookkeeping) at the fast, unit-test level; gram_tile_fn's self-matmul is
    exercised end to end on a real device in test_for_each_tile_e2e.py.
    """

    def body(_, ops):
        (x_tile,) = ops
        return None, x_tile + x_tile.transpose(0, 1)

    _, out = for_each_tile(body, (X,), dims=(0,), tile_size=tile_size, out_dim=0)
    return out


def mixed_consumed_and_retained_tile_fn(
    X: torch.Tensor, tile_size: int
) -> torch.Tensor:
    """Map mode: one op reads the SAME marker from two load sites that
    classify differently -- ``tile - tile[:1]`` retains the tiled axis on
    the plain read but consumes it on the ``[:1]`` row-broadcast read.

    Unlike gram_tile_fn/symmetric_self_add_tile_fn above (issue #6479,
    where BOTH load sites of the one marker stay tiled), this fixture pins
    the related but distinct classification bug _consume_tile_dim_markers
    used to have for a MIXED op: ``_inline_marker_into_consumer`` returned
    one ``consumed`` flag for the whole op (``all(...)`` over every
    captured load-site coordinate), so a single non-constant coordinate
    anywhere on the op made every one of its newly-inlined reads enter
    marker_map -- including the ``[:1]`` read, whose own coordinate IS a
    constant and should have been omitted (see
    test_consumed_marker_axis_does_not_resolve_tiled_position's
    consumed_row_fn for the single-load-site version of that same gap).
    """

    def body(_, ops):
        (x_tile,) = ops
        return None, x_tile - x_tile[:1]

    _, out = for_each_tile(body, (X,), dims=(0,), tile_size=tile_size, out_dim=0)
    return out


def fill_add_tiled_fn(X: torch.Tensor, tile_size: int) -> torch.Tensor:
    """x + full(0.5), with the fill built INSIDE the loop body.

    The fill is a scalar-fill ComputedBuffer with no tiled loop variable, so it
    is loop-invariant: its own write must not advance with the loop.
    """

    def body(_, ops):
        (x_tile,) = ops
        bias = torch.full(x_tile.shape, 0.5, dtype=x_tile.dtype, device=x_tile.device)
        return None, x_tile + bias

    _, out = for_each_tile(body, (X,), dims=(0,), tile_size=tile_size, out_dim=0)
    return out


def outside_consumer_fn(
    A: torch.Tensor, B: torch.Tensor, C: torch.Tensor
) -> torch.Tensor:
    """A tiled add whose full result is consumed by ops AFTER the loop."""

    def body(_, ops):
        a_tile, b_tile = ops
        return None, a_tile + b_tile

    _, z = for_each_tile(body, (A, B), dims=(0, 0), tile_size=64, out_dim=0)
    return z * 2.0 + C


def view_transpose_head_tiled_fn(
    X: torch.Tensor, Y: torch.Tensor, heads: int, head_dim: int
) -> torch.Tensor:
    """x.view(B, S, H, D).transpose(1, 2) * y, tiled over H (two heads per tile)."""
    batch, seq, _ = X.shape
    x_bhsd = X.view(batch, seq, heads, head_dim).transpose(1, 2)

    def body(_, ops):
        x_tile, y_tile = ops
        return None, x_tile * y_tile

    _, out = for_each_tile(body, (x_bhsd, Y), dims=(1, 1), tile_size=2, out_dim=1)
    return out


def view_transpose_head_tiled_reference(
    X: torch.Tensor, Y: torch.Tensor, heads: int, head_dim: int
) -> torch.Tensor:
    batch, seq, _ = X.shape
    return X.view(batch, seq, heads, head_dim).transpose(1, 2) * Y


def unsqueeze_broadcast_tiled_fn(
    A: torch.Tensor, B: torch.Tensor, tile_b: bool
) -> torch.Tensor:
    """a.unsqueeze(0) * b: tile b's leading dim (a invariant) or the shared dim 1."""
    a_unsq = A.unsqueeze(0)

    def body(_, ops):
        a_op, b_tile = ops
        return None, a_op * b_tile

    if tile_b:
        _, out = for_each_tile(
            body, (a_unsq, B), dims=(None, 0), tile_size=2, out_dim=0
        )
    else:
        _, out = for_each_tile(body, (a_unsq, B), dims=(1, 1), tile_size=64, out_dim=1)
    return out


def unsqueeze_broadcast_reference(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return A.unsqueeze(0) * B


def moe_tile_experts_fn(X: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """[1, T, H] @ [E, H, F] -> [E, T, F], one expert's weights per trip."""

    def body(_, ops):
        x_whole, w_tile = ops
        return None, x_whole @ w_tile

    _, out = for_each_tile(body, (X, W), dims=(None, 0), tile_size=1, out_dim=0)
    return out


def carried_reduction_fn(
    values: torch.Tensor, combine: Callable, init_value: float
) -> torch.Tensor:
    """Reduce ``values`` over its dim 0 one slab per trip, through a carry."""

    def body(acc, ops):
        (slab,) = ops
        return combine(acc, slab), None

    init = torch.full(
        values.shape[1:], init_value, device=values.device, dtype=values.dtype
    )
    final, _ = for_each_tile(body, (values,), dims=(0,), tile_size=1, init=init)
    return final


def nested_restickify_add_fn(A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """a.t() + x tiled at two levels: the outer loop tiles the result's rows
    (a's dim 1), the inner loop its columns (a's dim 0); a restickify per tile."""

    def outer_body(_, outer_ops):
        a_cols, x_rows = outer_ops

        def inner_body(_, inner_ops):
            a_blk, x_blk = inner_ops
            return None, a_blk.t() + x_blk

        _, row_out = for_each_tile(
            inner_body, (a_cols, x_rows), dims=(0, 1), tile_size=128, out_dim=1
        )
        return None, row_out

    _, out = for_each_tile(outer_body, (A, X), dims=(1, 0), tile_size=64, out_dim=0)
    return out


def carried_expert_sum_fn(values: torch.Tensor, row_split: int) -> torch.Tensor:
    """values[E, T, H].sum(0), one expert slab per trip, through a loop carry.

    ``row_split`` is a ``work_div`` on the output row dim ``T``; ``values`` must
    be named ``["E", "T", "H"]`` for the hint to resolve.  The carry's initial
    value is built by the same function, so the solver, not the caller, has to
    give it the update's split.
    """

    def body(acc, ops):
        (slab,) = ops
        return acc + slab.sum(0), None

    init = torch.zeros(values.shape[1:], dtype=values.dtype, device=values.device)
    with spyre_hint(work_div={"T": row_split}):
        final, _ = for_each_tile(body, (values,), dims=(0,), tile_size=1, init=init)
    return final


def grouped_carry_group_sum_fn(
    values: torch.Tensor,
    group: int,
    cores: int,
    init: torch.Tensor | None = None,
) -> torch.Tensor:
    """values[E, T, C].sum(0) through a grouped carry: ``group`` slabs per trip
    add into a carry [G, T, C], and one sum over G follows the loop.

    The loop and its carry use the core map {G: group, T: cores // group}; the
    sum uses {T: cores}. Each core of the sum then reads its rows from all
    ``group`` parts of the carry, which are on ``group`` cores. ``init``
    is the carry's first value (zeros when None); a caller-owned one makes the
    loop write a compiler-made copy of it.
    """

    def body(acc, ops):
        (tile,) = ops
        return acc + tile, None

    if init is None:
        init = values.new_zeros(group, *values.shape[1:])
    with spyre_hint(
        named_dims=["G", "T", "C"], work_div={"G": group, "T": cores // group}
    ):
        final, _ = for_each_tile(body, (values,), dims=(0,), tile_size=group, init=init)
    with spyre_hint(named_dims=["T", "C"], work_div={"T": cores}):
        return final.sum(0)


def carried_routed_expert_sum_fn(
    values: torch.Tensor, routing: torch.Tensor, row_split: int
) -> torch.Tensor:
    """sum over E of values * route, with route a permuted, contiguous copy.

    ``routing`` is [T, E, 1]; the per-expert route slab [1, T, 1] is tiled with
    ``values`` along E, so the tiled operand is itself the output of an
    earlier relayout.
    """
    route = routing.permute(1, 0, 2).contiguous().clone()

    def body(acc, ops):
        slab, route_slab = ops
        return acc + (slab * route_slab).sum(0), None

    init = torch.zeros(values.shape[1:], dtype=values.dtype, device=values.device)
    with spyre_hint(work_div={"T": row_split}):
        final, _ = for_each_tile(
            body, (values, route), dims=(0, 0), tile_size=1, init=init
        )
    return final
