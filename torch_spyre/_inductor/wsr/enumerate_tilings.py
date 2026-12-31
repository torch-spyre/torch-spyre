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

"""The coarse tilings an op could take, as a space and as a list.

:class:`TilingSpace` answers "may this op take *this* tiling" one spec at a
time, and :func:`enumerate_tile_options` is the cross product over it --
exhaustive and deterministic, so a solver consuming the list has a complete
candidate set while one that generates specs as it goes gets the same verdicts
without materializing them. Because the enumeration *is* the cross product, a
spec the space admits is one the list would have carried, apart from the
``max_options`` truncation the list applies and the space does not.

Level *order* is canonical, which is what makes that equality hold in both
directions: an output spec's levels ascend by ``host_dim``, and a spec in any
other order is refused rather than admitted. Nest order is consequently not a
decision variable -- no term in the cost model depends on it, so carrying both
orders would double the state space, split a tiling group on a distinction
without a difference, and buy nothing. Reintroduce it alongside a term that
prices it, not before.

"Legally" includes "can be lowered". Every option passes the lowering's own
resolver, ``scratchpad.coarse_tiling.try_resolve_tile_axis_loop_vars``, before
it is offered, so a spec the solver picks from this set cannot then fail in
``tile_spec_to_dim_hints`` -- and the predictor (``wsr.tile_prediction``), which
reads the same resolver, cannot refuse it on axis grounds either. A reduction
``host_dim`` is minted, sized and stick-checked in the frame that resolver reads
it in: a position in the op's *squeezed* reduction loop variables
(:func:`~.coarse_tile.reduction_loop_vars`). An op with a size-1 reduction dim
is offered no reduction tilings: Inductor mints no loop variable for that dim,
so the squeezed positions no longer line up with ``reduction_ranges``. The
resolver itself accepts a reduction axis on such an op, so this limits what is
offered, not what lowers.

The strategy is **exact divisors, then uneven counts into padding**.
Coarse tiling emits equal-sized loop tiles, so an exact divisor of a dim's
extent always qualifies (given the stick, resize and count checks); that is
exactly what :func:`_split_candidates_for_host_dim` already computes for the
span-overflow path, so this module *reuses* those predicates rather than
restating them. A count that does not divide an output dim's extent N
qualifies too (#741 stage 2): each tile is ``t = ceil(N / count)`` and the last
runs into padding, which every read advancing along the dim must already hold
(:func:`_uneven_split_counts`). The span-overflow path stays exact.

Only the smallest count for each tile extent is offered (``(count - 1) * t <
N``): a larger count with the same tile adds a trip of nothing but padding,
and more padding never helps. Exact divisors keep their place in the per-dim
cap; uneven counts fill what is left. In practice an uneven count is offered
only where the input arrives padded -- padding a dim is still the lever that
opens counts, now any count its padding covers rather than only divisors of
the padded extent.

Reductions are enumerated here too, but **single-level only**: never nested with
an output axis and never two reduction dims at once. Those shapes are the ones
the reduction-tiling path gets wrong today, so the enumerator must not offer
them. The space itself is output-only; the list appends the reduction options.

Two deliberate departures from the span-overflow path:

* **It fails closed on the stick host dim.** ``_split_candidates_for_host_dim``
  admits a *whole-stick* split of the stick-carrying dim, but applying such a
  tiling produces an undersized boundary ``full_buf`` and silently wrong results
  (the stick-dim upscale bug). So this enumerator drops the stick dim entirely
  rather than trusting the stick-alignment predicate the 448 path relies on.
  It names the stick dim by coordinate identity only, and offers an op it
  cannot name one for no output tiling: a size-based guess that missed would
  leave the true stick dim offered and alignment-checked against the guess.
* **It does not run on span pressure.** ``_candidate_host_dims`` only offers dims
  that relieve an overflowing span; enumerating from it would return the untiled
  option alone for an op under no pressure, and the solver would never tile it.
  This enumerates every legally-splittable non-stick dim regardless of
  pressure.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Iterable, Sequence

from torch._inductor.ir import ComputedBuffer, Operation, Reduction
from torch._inductor.virtualized import NullHandler, V

from .. import config
from ..constants import MATMUL_REDUCTION_OPS
from ..loop_facts import is_looped
from ..errors import Unsupported
from ..ir import FixedTiledLayout
from ..logging_utils import get_inductor_logger
from ..pass_utils import host_coordinates, iteration_space_from_op
from ..scratchpad.coarse_tiling import (
    _get_red_var,
    _symbolic_extent_reason,
    try_resolve_tile_axis_loop_vars,
)
from ..optimizer.work_division import TileAxis, TileSpec
from .coarse_tile import _stick_host_dim, reduction_loop_vars, uneven_tiling_reason
from .loop_tiling_common import tile_extent
from .span_overflow_hint_analysis import (
    _MAX_AUTO_TILE_SPLIT_COUNT,
    _MAX_SPLITS_PER_DIM,
    _input_read_deps,
    _input_stick_alignment_error,
    _layout_has_static_span_metadata,
    _post_tile_stick_alignment_error,
    _split_candidates_for_host_dim,
)
from .tile_prediction import predict_frame

logger = get_inductor_logger("wsr.enumerate_tilings")

# Default caps for the enumerator. Split counts stay bounded by
# ``_MAX_AUTO_TILE_SPLIT_COUNT`` (imported, NOT migrated to config.py);
# these two bound the *shape* of the option set, not individual splits.
_MAX_TILE_DIMS = 2
_MAX_TILE_OPTIONS = 64


def _output_stick_host_dim(op: ComputedBuffer) -> int | None:
    """The op's within-stick output host dim, or ``None`` when coordinate
    identity cannot name it (see the module docstring)."""
    layout = op.get_layout()
    if getattr(layout, "device_layout", None) is None:
        return None
    return _stick_host_dim(op, layout.device_layout)


def _uneven_split_counts(
    op: ComputedBuffer, host_dim: int
) -> tuple[list[int], str | None]:
    """Counts (> 1) that do not divide output ``host_dim``'s extent but may
    tile it into padding, ascending, and why the first one refused was, or
    ``None`` (#741 stage 2).

    A matmul has none yet (see below). A count qualifies when it is the
    smallest for its tile extent (module docstring), stays within
    ``_MAX_AUTO_TILE_SPLIT_COUNT``, cuts no input stick, and predicts
    (:func:`~.tile_prediction.predict_frame`): that resolves the axis and
    resizes the output's device layout as the lowering would, and asks
    ``uneven_tiling_reason`` with no tile exempt, so every read advancing along
    the dim must already hold the padding. The option then lowers whatever
    loop group the solve puts the op in, and prediction cannot refuse a count
    enumeration offered.
    """
    if getattr(op.data, "reduction_type", None) in MATMUL_REDUCTION_OPS:
        # The cost model prices a matmul from its output's device size and does
        # not yet scale its MACs by the padding an uneven tile computes, so it
        # would choose such a tiling blind to that work (#741 stage 3).
        return [], "a matmul is not tiled unevenly yet"
    try:
        extent = int(op.data.ranges[host_dim])
    except (TypeError, ValueError):
        return [], None
    # Every tile here is longer than 1, as _split_candidates_for_host_dim
    # requires of a Reduction op: a tile of 1 needs a count of at least the
    # extent, and the only one in range, the extent itself, divides it.
    candidates = []
    for count in range(2, min(extent, _MAX_AUTO_TILE_SPLIT_COUNT) + 1):
        if extent % count == 0:
            continue
        tile = int(tile_extent(extent, count))
        if (count - 1) * tile >= extent:
            continue  # the last trip would be padding only
        candidates.append((count, tile))
    if not candidates:
        return [], None
    if isinstance(V.graph, NullHandler):
        # uneven_tiling_reason looks each read's source up in the graph.
        return [], "no graph to look up the buffers the op reads"
    # uneven_tiling_reason depends on the count only through the extent the
    # last tile reaches, count * tile: what refuses the count reaching least
    # far refuses them all, so one call settles an op that cannot tile
    # unevenly at all (an unpadded input), the common case.
    least, _ = min(candidates, key=lambda c: c[0] * c[1])
    reason = uneven_tiling_reason(op, host_dim, least, set())
    if reason is not None:
        return [], f"uneven count {least}: {reason}"
    counts: list[int] = []
    refused: str | None = None
    for count, tile in candidates:
        reason = _input_stick_alignment_error(op, host_dim, count)
        if reason is None and (
            predict_frame(op, TileSpec((TileAxis(host_dim=host_dim, count=count),)))
            is None
        ):
            reason = f"{count} tiles of {tile} do not predict (logged at debug)"
        if reason is None:
            counts.append(count)
        elif refused is None:
            refused = f"uneven count {count}: {reason}"
    return counts, refused


def _output_split_counts(
    op: ComputedBuffer, host_dim: int
) -> tuple[list[int], str | None]:
    """Legal split counts (> 1) for output ``host_dim`` -- exact divisors, then
    uneven counts into padding -- and why there are none when there are none.

    The exact divisors come from ``_split_candidates_for_host_dim``, which
    already composes exact divisibility, ``_MAX_AUTO_TILE_SPLIT_COUNT``, the
    Reduction unit-extent rejection, both stick-alignment checks and the resize
    check; the trivial ``1`` is dropped. Uneven counts
    (:func:`_uneven_split_counts`) fill the ``_MAX_SPLITS_PER_DIM`` slots the
    divisors leave, smallest first. Ascending.
    """
    try:
        candidates = _split_candidates_for_host_dim(op, host_dim)
    except Unsupported as exc:
        return [], str(exc)
    exact = [s for s in candidates if s > 1]
    uneven, uneven_refused = _uneven_split_counts(op, host_dim)
    counts = sorted(exact + uneven[: max(0, _MAX_SPLITS_PER_DIM - len(exact))])
    if not counts:
        return (
            [],
            "no exact divisor passes the stick-alignment, resize and count checks"
            + (f"; {uneven_refused}" if uneven_refused else ""),
        )
    return counts, None


def _unit_tile_breaks_a_reader(
    op: ComputedBuffer, host_dim: int, count: int, readers: Sequence[ComputedBuffer]
) -> bool:
    """Whether tiling ``host_dim`` ``count`` ways leaves a 1-extent tile that a
    reader views through another rank or shape, which ``_squeezed_retile_dims``
    refuses for a reader outside the tiling group. Which readers end up outside
    is not known yet, so any reader counts."""
    ranges = tuple(op.data.ranges)
    if tile_extent(int(ranges[host_dim]), count) != 1:
        return False
    for reader in readers:
        reader_ranges = tuple(reader.data.ranges)
        if len(reader_ranges) < len(ranges) or (
            reader_ranges[host_dim] != 1 and reader_ranges != ranges
        ):
            return True
    return False


def _reduction_split_cuts_input_stick(op: ComputedBuffer, red_var, split: int) -> bool:
    """Return True if tiling reduction loop var ``red_var`` by ``split`` cuts a
    physical stick in any input the reduction dim controls.

    The reduction analogue of ``_input_stick_alignment_error``: it uses the
    reduction loop var (from :func:`reduction_loop_vars`) as the target symbol
    instead of an output host dim's symbols, and reuses the same low-level
    helpers. Fails closed -- an input whose coordinates cannot be derived is
    treated as cut.
    """
    for dep, layout in _input_read_deps(op):
        if not _layout_has_static_span_metadata(layout):
            continue
        try:
            input_coords = host_coordinates(layout, dep, None)
        except (TypeError, ValueError, RuntimeError, KeyError, IndexError):
            return True
        for input_host_dim, coord in enumerate(input_coords):
            if red_var in coord.free_symbols:
                if (
                    _post_tile_stick_alignment_error(layout, input_host_dim, split)
                    is not None
                ):
                    return True
    return False


def _reduction_split_counts(op: ComputedBuffer, red_pos: int) -> list[int]:
    """Legal split counts (> 1) for reduction dim ``red_pos``, exact divisors.

    ``red_pos`` is resolved to its loop variable by the lowering's own
    ``_get_red_var`` -- a position in the squeezed reduction loop variables --
    and the extent is that loop variable's own range, so the dim that is sized,
    the dim that is stick-checked and the dim ``tile_spec_to_dim_hints`` later
    tiles are one dim. A dim the resolver refuses has no legal splits.

    Exact divisors of the reduction extent, minus the unit-tile split (rejected
    for Reduction ops, matching ``_split_candidates_for_host_dim``), minus any
    split that cuts an input stick, bounded by ``_MAX_AUTO_TILE_SPLIT_COUNT``.
    """
    red_var, _ = _get_red_var(op, red_pos)
    if red_var is None:
        return []
    try:
        full = int(iteration_space_from_op(op)[red_var])
    except (KeyError, TypeError, ValueError):
        return []
    if full <= 1:
        return []
    divisors = sorted(
        {
            d
            for i in range(1, math.isqrt(full) + 1)
            if full % i == 0
            for d in (i, full // i)
        }
    )
    legal: list[int] = []
    for split in divisors:
        if split <= 1:
            continue
        if full // split <= 1:  # unit-tile rejection (Reduction)
            continue
        if split > _MAX_AUTO_TILE_SPLIT_COUNT:
            continue
        if _reduction_split_cuts_input_stick(op, red_var, split):
            continue
        legal.append(split)
    return legal


def _lowering_rejection(op: ComputedBuffer, axis: TileAxis) -> str | None:
    """Why the lowering cannot resolve ``axis`` on ``op`` to a loop variable,
    or ``None`` if it can.

    Asks :func:`try_resolve_tile_axis_loop_vars` -- the resolver
    ``tile_spec_to_dim_hints`` raises through -- so no option is offered that the
    lowering would reject. A rejection is ordinary pruning here, not an error.
    """
    _, reason = try_resolve_tile_axis_loop_vars(op, TileSpec((axis,)))
    return reason


def _canonical_key(spec: TileSpec) -> tuple:
    """Deterministic ordering key -- explicitly NOT ``_combo_cost``.

    Shallower nests first, then output axes before reduction axes, then by the
    axis tuple. Truncation from the tail therefore drops the deepest, most
    speculative options first; the untiled option is ranked and kept separately.
    """
    return (
        spec.depth,
        tuple((a.is_reduction, a.host_dim, a.count) for a in spec.axes),
    )


def _finalize_options(options: list[TileSpec], max_options: int) -> list[TileSpec]:
    """Dedup, canonically order, and truncate -- untiled first and never dropped."""
    seen: set[TileSpec] = set()
    unique: list[TileSpec] = []
    for spec in options:
        if spec not in seen:
            seen.add(spec)
            unique.append(spec)
    rest = sorted((s for s in unique if not s.is_untiled), key=_canonical_key)
    # The untiled option is mandatory and always leads, so truncation
    # from the tail can never drop it.
    result = [TileSpec()] + rest
    if max_options is not None and len(result) > max_options:
        result = result[:max_options]
    return result


@dataclasses.dataclass
class TilingSpace:
    """One op's legal coarse tilings as a space to move in, not a list.

    The output half of :func:`enumerate_tile_options`, asked one spec at a
    time: which dims are tileable, what counts each admits, and whether a proposed
    :class:`TileSpec` is legal. The enumeration is the cross product over
    exactly these answers, so a spec :meth:`admits` accepts is one the list
    would have carried -- generation changes when an option is materialized,
    not which options exist. The one asymmetry is deliberate: ``max_options``
    truncates the list and constrains the space not at all, which is the whole
    reason a search generates rather than enumerates.

    The domains are the *legal* counts per output dim, ``1`` excluded (a unit
    split is the untiled option, which every spec omits rather than spells
    out), already capped at ``max_splits_per_dim``. Empty for a dim that cannot
    be tiled at all, including the stick host dim, which
    :func:`build_tiling_space` drops. Output levels only: a reduction level is
    never admitted.
    """

    # Most output levels one spec may nest.
    max_dims: int

    output_counts: dict[int, list[int]]

    @property
    def output_dims(self) -> list[int]:
        """Tileable output host dims, ascending -- the order a spec's levels
        are enumerated and proposed in."""
        return sorted(self.output_counts)

    @property
    def is_empty(self) -> bool:
        """True when the untiled spec is the only one admitted."""
        return not self.output_counts

    def counts(self, host_dim: int) -> list[int]:
        """Legal split counts for output ``host_dim``."""
        return self.output_counts.get(host_dim, [])

    def admits(self, spec: TileSpec) -> bool:
        """Whether ``op`` may take ``spec``: output levels only, every level's
        count legal for its dim, no dim tiled twice, the canonical level order,
        and at most ``max_dims`` levels."""
        if spec.is_untiled:
            return True
        if any(axis.is_reduction for axis in spec.axes):
            return False
        if any(axis.count not in self.counts(axis.host_dim) for axis in spec.axes):
            return False
        if any(a.host_dim >= b.host_dim for a, b in zip(spec.axes, spec.axes[1:])):
            return False  # non-canonical level order (module docstring)
        return spec.depth <= self.max_dims

    def enumerate(self) -> list[TileSpec]:
        """Every spec this space admits, untiled first: the cross product over
        ``max_dims``-subsets of the tileable dims."""
        options: list[TileSpec] = [TileSpec()]
        per_dim = [(dim, self.output_counts[dim]) for dim in self.output_dims]
        # Axes are emitted outermost-first in ascending host_dim order:
        # output_dims is sorted and itertools.combinations preserves it.
        # TileSpec order is semantic -- levels nest, so a swapped pair is a
        # different plan with the same per-tile shape -- and only this order is
        # enumerated. A consumer that reads its producer with two tiled dims
        # permuted walks the tiles in the swapped order, so it cannot share that
        # producer's loop nest (the per-(tile, core) match in the solve's pair
        # table rules it out) and is split from it instead. Mixing an output
        # axis with a reduction axis in one spec (refused by :meth:`admits`)
        # would further make the relative nesting semantic -- reduction-outer
        # partially accumulates every output tile on each pass, reduction-inner
        # completes each one before moving on.
        for depth in range(1, min(self.max_dims, len(per_dim)) + 1):
            for combo in itertools.combinations(per_dim, depth):
                dims = [dim for dim, _ in combo]
                for counts in itertools.product(*(counts for _, counts in combo)):
                    options.append(
                        TileSpec(
                            tuple(
                                TileAxis(host_dim=dim, count=count)
                                for dim, count in zip(dims, counts)
                            )
                        )
                    )
        return options

    def neighbours(self, spec: TileSpec) -> list[TileSpec]:
        """The specs one level-edit away from ``spec``: change a level's count,
        remove a level, add an output level. Ordered and deduplicated, so a
        search proposing from this is deterministic; illegal results are dropped
        by :meth:`admits`.

        There is no reorder move, and an added level lands in *canonical*
        position rather than innermost: nest order is not a decision variable
        (see the module docstring), so a swap would be a free, always-accepted
        step buying no information. Every candidate is canonicalized on the way
        out, so even a non-canonical ``spec`` handed in from elsewhere has a way
        back into the space rather than being stranded.
        """
        axes = spec.axes
        out: list[TileSpec] = []
        for i, axis in enumerate(axes):
            for count in self.counts(axis.host_dim):
                if count != axis.count:
                    level = dataclasses.replace(axis, count=count)
                    out.append(TileSpec(axes[:i] + (level,) + axes[i + 1 :]))
        for i in range(len(axes)):
            out.append(TileSpec(axes[:i] + axes[i + 1 :]))
        tiled = {axis.host_dim for axis in axes if not axis.is_reduction}
        for host_dim in self.output_dims:
            if host_dim in tiled:
                continue
            for count in self.output_counts[host_dim]:
                out.append(TileSpec(axes + (TileAxis(host_dim=host_dim, count=count),)))
        return [
            candidate
            for candidate in dict.fromkeys(canonical_tiling(c) for c in out)
            if candidate != spec and self.admits(candidate)
        ]


def canonical_tiling(spec: TileSpec) -> TileSpec:
    """``spec`` with its levels in the order :meth:`TilingSpace.admits` requires
    -- output axes before reduction axes, each ascending by ``host_dim``."""
    return TileSpec(
        tuple(sorted(spec.axes, key=lambda a: (a.is_reduction, a.host_dim)))
    )


def _untileable_reason(op: object) -> str | None:
    """Why ``op`` may not be offered a coarse tiling at all, or ``None``. It
    must not be in a loop group already, which ``apply_tilings`` would clobber
    by stamping ``dim_hints`` wholesale: ``dim_hints`` marks the ops the hint
    and span-overflow passes tiled, loop membership (``is_looped``) the members
    ``coarse_tile`` adds around them (a copy-out, a restickify of a tiled read)."""
    if not isinstance(op, ComputedBuffer):
        return f"a {type(op).__name__}, not a ComputedBuffer"
    # A mutation writes through its target's layout (MutationLayoutSHOULDREMOVE)
    # and has no device layout of its own to size or stick-check a tile
    # against; prediction refuses to tile it for the same reason.
    layout = op.get_layout()
    if not isinstance(layout, FixedTiledLayout):
        return f"layout is a {type(layout).__name__}, not a FixedTiledLayout"
    if getattr(op, "dim_hints", []):
        return "already tiled by the hint or span-overflow pass (dim_hints)"
    if is_looped(op):
        return "already a member of a coarse-tiling loop group (is_looped)"
    return None


def build_tiling_space(
    op: ComputedBuffer,
    *,
    max_dims: int = _MAX_TILE_DIMS,
    max_splits_per_dim: int = _MAX_SPLITS_PER_DIM,
    readers: Iterable[Operation] = (),
) -> TilingSpace:
    """The :class:`TilingSpace` for ``op``; empty domains for an op that cannot
    be coarse-tiled at all (:func:`_untileable_reason`, a stick dim coordinate
    identity cannot name, :func:`_symbolic_extent_reason`), which is not an
    error -- untiled is always legal. An output dim the lowering's resolver refuses
    (:func:`_lowering_rejection`) has an empty domain.

    ``readers`` are the ops reading ``op``'s output; a unit tile some reader
    views through another shape is not admitted
    (:func:`_unit_tile_breaks_a_reader`).

    Logs, at DEBUG, one line per call: what ``op`` is offered, and why each
    refused dim -- or the whole op -- is refused. A caller that builds the
    space repeatedly repeats the line.
    """
    reason = _untileable_reason(op)
    stick_dim = _output_stick_host_dim(op) if reason is None else None
    if reason is None and stick_dim is None:
        reason = "coordinate identity cannot name its stick dim"
    if reason is None:
        reason = _symbolic_extent_reason(op)
    if reason is not None:
        logger.debug("%s is offered no coarse tiling: %s", op.get_name(), reason)
        return TilingSpace(max_dims=max_dims, output_counts={})
    output_counts: dict[int, list[int]] = {}
    refused: dict[int, str] = {}
    n_out = len(op.data.ranges) if hasattr(op.data, "ranges") else 0
    # Only a ComputedBuffer reader is re-indexed by the apply.
    retiled_readers = [r for r in readers if isinstance(r, ComputedBuffer)]
    for host_dim in range(n_out):
        if host_dim == stick_dim:
            # Fail closed on the stick dim (module docstring).
            refused[host_dim] = "the stick dim"
            continue
        counts, reason = _output_split_counts(op, host_dim)
        counts = [
            count
            for count in counts
            if not _unit_tile_breaks_a_reader(op, host_dim, count, retiled_readers)
        ][:max_splits_per_dim]
        if reason is None and not counts:
            reason = "every count leaves a unit tile a reader views reshaped"
        if reason is None:
            reason = _lowering_rejection(op, TileAxis(host_dim, counts[0]))
        if reason is None:
            output_counts[host_dim] = counts
        else:
            refused[host_dim] = reason
    logger.debug(
        "%s is offered coarse tiling counts %s by output dim; refused %s",
        op.get_name(),
        output_counts,
        "; ".join(f"dim {dim}: {why}" for dim, why in refused.items()),
    )
    return TilingSpace(max_dims=max_dims, output_counts=output_counts)


def enumerate_tile_options(
    op: ComputedBuffer,
    *,
    max_dims: int = _MAX_TILE_DIMS,
    max_splits_per_dim: int = _MAX_SPLITS_PER_DIM,
    max_options: int = _MAX_TILE_OPTIONS,
    readers: Iterable[Operation] = (),
) -> list[TileSpec]:
    """Return the coarse tilings ``op`` could legally take, untiled first.

    The set always contains the empty (untiled) :class:`TileSpec` and
    every single- or nested-output tiling over the legal counts of non-stick
    output dims -- exact divisors, and uneven counts where the last tile may
    run into padding (module docstring) -- up to ``max_dims`` dims tiled at
    once, plus every single-level
    reduction tiling when ``op`` is a Reduction with no size-1 reduction dim and
    ``enable_reduction_tiling`` is set. It never emits a nested output+reduction
    spec or a multi-reduction spec. Deterministic; the solver prices and
    chooses among these.

    A thin consumer of :class:`TilingSpace`, which holds the output predicates
    (see :func:`build_tiling_space`): this adds the reduction options, then
    orders, deduplicates and truncates.

    Every option lowers: each candidate dim is resolved through
    :func:`try_resolve_tile_axis_loop_vars` before any spec is built from it --
    an output dim by :func:`_lowering_rejection`, a reduction dim inside
    :func:`_reduction_split_counts` -- and a dim the resolver rejects
    contributes no options. One check per dim is enough because the resolver
    reads each axis independently and from its ``host_dim`` and
    ``is_reduction`` alone, never its ``count``: an axis resolves exactly when
    its dim does, and a spec exactly when each of its axes does.
    """
    options = build_tiling_space(
        op, max_dims=max_dims, max_splits_per_dim=max_splits_per_dim, readers=readers
    ).enumerate()
    if (
        _untileable_reason(op) is None
        # The resolver refuses a symbolic op's output axes, but resolves the
        # reduction axes one dim at a time, so the op is refused here.
        and _symbolic_extent_reason(op) is None
        and isinstance(op.data, Reduction)
        and config.enable_reduction_tiling
        # No reduction tilings beside a size-1 reduction dim (module docstring).
        and all(r != 1 for r in op.data.reduction_ranges)
    ):
        # Positions in the squeezed reduction loop variables, the frame a
        # reduction TileAxis.host_dim is lowered in (module docstring).
        try:
            n_red = len(reduction_loop_vars(op))
        except (StopIteration, AssertionError):
            n_red = 0
        for red_pos in range(n_red):
            for count in _reduction_split_counts(op, red_pos)[:max_splits_per_dim]:
                options.append(
                    TileSpec(
                        (TileAxis(host_dim=red_pos, count=count, is_reduction=True),)
                    )
                )
    return _finalize_options(options, max_options)
