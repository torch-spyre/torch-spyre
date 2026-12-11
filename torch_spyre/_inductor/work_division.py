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


import builtins
import dataclasses
import functools
import itertools
import sympy
import logging
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Optional, TYPE_CHECKING

from sympy import Expr, Integer, Symbol, divisors
from torch._inductor.dependencies import Dep, MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    DeviceCopy,
    ExternKernel,
    FallbackKernel,
    MultiOutput,
    MutationLayoutSHOULDREMOVE,
    Operation,
    Pointwise,
    Reduction,
    Scan,
    _CollectiveKernel,
)

from torch_spyre._C import ElementArrangement, get_device_size_in_bytes

from . import config
from .constants import BATCH_MATMUL_FP8_OP, BATCH_MATMUL_OP, DEVICE_NAME, POOL_OPS
from .core_mapping import CompletedReduction
from .errors import Unsupported
from .loop_node import all_ops, flat_view
from .ir import (
    FixedTiledLayout,
    SpyreConstantFallback,
    SpyreEmptyFallback,
    SpyreArangeFallback,
)
from .logging_utils import get_inductor_logger
from .op_spec import IndirectAccess
from .padding import pad_iteration_space
from .lx_read_contracts import (
    LocalReadGeometry,
    has_partial_read,
    local_read_certificate,
)
from .pass_utils import (
    PerCoreView,
    SchedNodeArg,
    concretize_expr,
    device_coordinates,
    indirect_index_entry_syms,
    get_mem_deps_from_rw,
    indirect_store_entry_syms,
    input_layout_for_operation,
    invert_per_core_view,
    is_restickify_coords,
    iteration_space_from_op,
    commit_iteration_space_ownership,
    completed_reduction_for_splits,
    completed_reduction_op_supported,
    op_out_coords,
    op_read_writes,
    stick_dims,
    unrepresentable_splits_by_index_coeff,
    work_division_transport_indexes,
    restickify_sweep_dim,
    _per_core_view_from_prep,
    _prepare_per_core_view,
    tile_ownership_view,
)
from .propagate_hints import get_op_hints
from .scratchpad.plan_solver import CoreDivisionAndTiling, TileAxis, TileSpec
from .work_division_constraints import (
    ConstraintResult,
    WorkDivConstraintContext,
    collect_work_division_constraints,
    has_qfp8wt_tensor,
)

if TYPE_CHECKING:
    from .wsr.enumerate_tilings import TilingSpace

logger = get_inductor_logger("work_division")

# Maximum memory-access span per core: 256MB hardware limit
MAX_SPAN_BYTES = 256 * 1024 * 1024


@dataclasses.dataclass
class TensorDep:
    """Bundles a MemoryDep with its FixedTiledLayout and pre-computes device coordinates.

    ``sweep_dim`` is the device dim a size-1 restickify sweeps on this operand
    (``restickify_sweep_dim``), set by :func:`collect_tensor_deps`; ``None`` otherwise.
    ``whole_stick_vars`` are the variables of a restickify's other-operand stick,
    which the restickify walks over the full device extent of the dim they index
    here, padding included.
    """

    dep: MemoryDep
    layout: FixedTiledLayout
    device_coords: list[Expr] = dataclasses.field(init=False)
    sweep_dim: int | None = None
    whole_stick_vars: frozenset[Symbol] = frozenset()

    def __post_init__(self):
        self.device_coords = device_coordinates(
            self.layout.device_layout, self.dep, None
        )


def _effective_size(v: Symbol, it_space: dict[Symbol, Expr]) -> int:
    """Return the concretized size of ``v`` for ranking and the span check."""
    return concretize_expr(it_space.get(v, 1))


def _valid_divisor_basis(v: Symbol, it_space: dict[Symbol, Expr]) -> int:
    """Return the integer whose divisors are valid split counts for ``v``.

    This is the concretized size. Absent dims (e.g. pool reduction dims ki/kj stripped from the
    work-division iteration space) return 1 — no valid split beyond 1,
    matching the hardware constraint that pool window dims are never split.
    """
    return concretize_expr(it_space.get(v, 1))


def _legal_split_factors(
    v: Symbol,
    basis: int,
    allowed_splits: dict[Symbol, frozenset[int]] | None = None,
    min_splits: dict[Symbol, int] | None = None,
) -> list[int]:
    """Return legal divisors of ``basis`` at or above a span-required floor."""
    factors = [int(s) for s in divisors(basis)]
    if allowed_splits is not None and v in allowed_splits:
        factors = [s for s in factors if s in allowed_splits[v]]
    return [s for s in factors if s >= (min_splits or {}).get(v, 1)]


def _has_span_floors(op: Operation) -> bool:
    """Whether ``op`` is divided at all: a ``Pointwise``, ``Scan`` or ``Reduction``
    ``ComputedBuffer`` with a device layout. Any other op has no span floors."""
    if not isinstance(op, ComputedBuffer) or not isinstance(
        op.data, (Pointwise, Scan, Reduction)
    ):
        return False
    layout = op.maybe_get_layout()
    if isinstance(layout, MutationLayoutSHOULDREMOVE):
        layout = layout.real_layout()
    return isinstance(layout, FixedTiledLayout)


def span_floors(op: Operation) -> dict[Symbol, int]:
    """The hard minimum split per axis that keeps every tensor of ``op``
    within ``MAX_SPAN_BYTES`` per core, computed from ``op`` as it is now.

    Every division of ``op`` must meet these floors. Empty for an op that is
    not divided (see :func:`_has_span_floors`) or that fits on one core.
    Raises ``Unsupported`` where :func:`_compute_span_floors` does.
    """
    if not _has_span_floors(op):
        return {}
    assert isinstance(op, ComputedBuffer)
    ctx = work_division_context_for_op(op)
    assert ctx is not None  # untiled: never None
    return ctx.span_min_splits


def _largest_legal_split(
    v: Symbol,
    basis: int,
    max_cores: int,
    allowed_splits: dict[Symbol, frozenset[int]] | None = None,
) -> int:
    """Largest legal divisor of ``basis`` within ``max_cores``, else one."""
    legal_factors = _legal_split_factors(v, basis, allowed_splits)
    for split in reversed(legal_factors):
        if split <= max_cores:
            return split
    if allowed_splits is not None and v in allowed_splits:
        raise Unsupported(
            f"No legal split for {v} within {max_cores} cores; legal splits are "
            f"{sorted(allowed_splits[v])}."
        )
    return 1


def _largest_legal_split_from(
    v: Symbol,
    basis: int,
    current_split: int,
    cores_used: int,
    max_cores: int,
    allowed_splits: dict[Symbol, frozenset[int]] | None = None,
    min_splits: dict[Symbol, int] | None = None,
) -> int:
    """Largest legal factor that replaces ``current_split`` within the budget."""
    return next(
        (
            split
            for split in reversed(
                _legal_split_factors(v, basis, allowed_splits, min_splits)
            )
            if split >= current_split
            and cores_used // current_split * split <= max_cores
        ),
        current_split,
    )


def _most_splittable_dim(
    dims: list[Symbol],
    iteration_space: dict[Symbol, Expr],
    splits: dict[Symbol, int],
    cores_used: int,
    max_cores: int,
    allowed_splits: dict[Symbol, frozenset[int]] | None = None,
    min_splits: dict[Symbol, int] | None = None,
) -> tuple[Symbol, int] | None:
    """Return dim and largest reachable split, or None if no dim can grow."""
    best_dim, best_split = None, 0
    for d in dims:
        split = _largest_legal_split_from(
            d,
            _valid_divisor_basis(d, iteration_space),
            splits[d],
            cores_used,
            max_cores,
            allowed_splits,
            min_splits,
        )
        if split > splits[d] and split > best_split:
            best_dim, best_split = d, split
    return (best_dim, best_split) if best_dim is not None else None


def multi_dim_iteration_space_split(
    iteration_space: dict[Symbol, Expr],
    max_cores: int,
    output_dims: list[Symbol],
    reduction_dims: list[Symbol],
    min_splits: dict[Symbol, int] | None = None,
    allowed_splits: dict[Symbol, frozenset[int]] | None = None,
) -> dict[Symbol, int]:
    """Distribute max_cores across the iteration space.

    Three-pass algorithm:
      1. Satisfy min_splits (the op's span floors).
      2. Distribute remaining cores to output_dims in priority order.
      3. If this is a reduction op, pick the single most-splittable reduction dim
         for any remaining cores.

    ``mandatory_splits`` is a local merge of ``min_splits`` and the smallest
    legal factor for every domain that excludes one. Each selected factor
    reserves core budget before greedy distribution. A later factor may replace
    it when it is legal, no smaller than the span floor, and fits the total
    core budget.

    The product of all splits will be <= max_cores.
    """
    is_reduction_included = bool(reduction_dims)

    splits = dict.fromkeys(iteration_space, 1)
    cores_used = 1

    mandatory_splits = dict(min_splits or {})
    if allowed_splits:
        # A domain without one is a hard minimum split even without a span
        # commitment. Reserve its smallest legal factor before greedy selection.
        mandatory_splits.update(
            {
                var: min(allowed)
                for var, allowed in allowed_splits.items()
                if 1 not in allowed and var not in mandatory_splits
            }
        )

    for var, min_split in mandatory_splits.items():
        if cores_used * min_split > max_cores:
            raise Unsupported(
                f"Cannot satisfy mandatory split {min_split} for {var} within "
                f"{max_cores} cores."
            )
        if allowed_splits is not None and (
            var in allowed_splits and min_split not in allowed_splits[var]
        ):
            raise Unsupported(
                f"Mandatory split {min_split} for {var} is outside legal "
                f"domain {sorted(allowed_splits[var])}."
            )
        splits[var] = min_split
        cores_used *= min_split

    split_reduction_dims = [v for v in reduction_dims if splits[v] > 1]
    if len(split_reduction_dims) > 1:
        raise Unsupported(
            "The backend supports at most one split reduction dimension, got "
            f"{split_reduction_dims}."
        )

    for v in output_dims:
        if cores_used >= max_cores:
            break
        basis = _valid_divisor_basis(v, iteration_space)
        best_split = _largest_legal_split_from(
            v,
            basis,
            splits[v],
            cores_used,
            max_cores,
            allowed_splits,
            min_splits,
        )
        if best_split > splits[v]:
            cores_used = cores_used // splits[v] * best_split
            splits[v] = best_split

    if is_reduction_included and cores_used < max_cores:
        eligible_reduction_dims = (
            split_reduction_dims if split_reduction_dims else reduction_dims
        )
        result = _most_splittable_dim(
            eligible_reduction_dims,
            iteration_space,
            splits,
            cores_used,
            max_cores,
            allowed_splits,
            min_splits,
        )
        if result is not None:
            best_dim, best_split = result
            cores_used = cores_used // splits[best_dim] * best_split
            splits[best_dim] = best_split

    return splits


def _qfp8wt_stick_coords(td: TensorDep) -> list[Expr]:
    """Coordinates spanned by a QFP8WT tensor's 2D stick: its K and N dims.

    K sits directly outside the stick (placed by nonstick_dim_order for a
    matmul weight, by ``propagate_layouts.qfp8wt_dim_order`` otherwise), so
    these are the last two device coordinates for every rank.
    """
    return td.device_coords[-2:]


def adjust_it_space_for_sticks(
    it_space: dict[Symbol, Expr],
    tensor_deps: list[TensorDep],
    entry_vars: frozenset[Symbol] = frozenset(),
) -> tuple[dict[Symbol, Expr], dict[Symbol, int]]:
    """
    Return a copy of it_space with stick variables converted from elements to
    sticks, plus a dict mapping each stick variable to its max element per stick
    value.

    For each tensor, find the variable that indexes its stick dimension and
    convert its size in it_space from elements to sticks. This ensures work
    division treats sticks as atomic units.

    For QFP8WT tensors (2D stick layouts), both stick dimensions are treated as
    atomic units with 128-byte constraint.

    When tensors of different dtypes share a stick variable (e.g. a float16
    input and an int64 argmax output), the largest elems_per_stick is used
    so the adjustment is conservative (fewer sticks → smaller adjusted size →
    fewer cores assigned to the stick dimension).

    TODO: As of now, the stick dim cannot be symbolic. Granularity
    on a symbolic stick var would have to additionally be a multiple of
    ``elems_per_stick`` for the stick-count conversion to stay coherent; that
    is out of scope here. Raises ``Unsupported`` if any tensor's stick dim
    maps to a symbolic iteration variable.

    ``entry_vars`` are an indirect index's stick variables (see
    :func:`indirect_index_entry_syms`). They keep their element count: each entry
    is an atomic unit, so a core may own fewer than one stick of the index.

    The original it_space is not mutated.
    """

    # Pass 1: find the largest elems_per_stick per stick variable.
    adjusted_space = dict(it_space)
    max_elems: dict[Symbol, int] = {}
    for td in tensor_deps:
        # Handle QFP8WT multi-dim stick
        if (
            hasattr(td.layout.device_layout, "element_arrangement")
            and td.layout.device_layout.element_arrangement == ElementArrangement.QFP8WT
        ):
            # For QFP8WT, the 2D stick [2, 64] spans the weight's K and N dims.
            # Both need to be treated as atomic 128-byte units
            stick_vars = []
            for coord in _qfp8wt_stick_coords(td):
                if len(coord.free_symbols) == 1:
                    var = next(iter(coord.free_symbols))
                    if var in adjusted_space:
                        stick_vars.append(var)

            for stick_var in stick_vars:
                # QFP8WT stick size is always 128 bytes (64 elements at fp8)
                fp8_stick_elems = td.layout.device_layout.elems_per_stick()
                if stick_var not in max_elems or fp8_stick_elems > max_elems[stick_var]:
                    max_elems[stick_var] = fp8_stick_elems
            continue

        # A stick can span several device dims: each stick dim's variable is
        # atomic at the full stick size.
        stick_coords = [
            td.device_coords[d] for d in stick_dims(td.layout.device_layout)
        ]
        if len(stick_coords) > 1:
            for coord in stick_coords:
                if len(coord.free_symbols) == 1:
                    stick_var = next(iter(coord.free_symbols))
                    if stick_var in adjusted_space:
                        elems = td.layout.device_layout.elems_per_stick()
                        max_elems[stick_var] = max(max_elems.get(stick_var, 0), elems)
            continue

        stick_expr = td.device_coords[-1]
        if len(stick_expr.free_symbols) != 1:
            continue
        stick_var = next(iter(stick_expr.free_symbols))
        if stick_var not in adjusted_space:
            continue
        stl = td.layout.device_layout
        elems_per_stick = stl.elems_per_stick()
        if stl.element_arrangement == ElementArrangement.DL16_TO_FP32:
            # A DL16_TO_FP32 tensor interleaves its elements across a stick pair,
            # so the pair is the unit that cannot be split.
            elems_per_stick *= 2
        if stick_var not in max_elems or elems_per_stick > max_elems[stick_var]:
            max_elems[stick_var] = elems_per_stick

    # Pass 2: adjust each variable once using the maximum.
    for stick_var, elems_per_stick in list(max_elems.items()):
        if stick_var in entry_vars:
            max_elems[stick_var] = 1
            continue
        # FIXME: here we assume padding to a full stick. It may not always be
        #        the case and we should use a more robust way of computing the
        #        number of sticks
        adjusted_space[stick_var] = (
            adjusted_space[stick_var] + elems_per_stick - 1
        ) // elems_per_stick

    return adjusted_space, max_elems


def adjust_it_space_for_padding(
    it_space: dict[Symbol, Expr],
    input_tds: list[TensorDep],
    output_td: TensorDep,
) -> dict[Symbol, Expr]:
    """:func:`pad_iteration_space` for an op's tensor deps."""
    accesses = [
        (td.device_coords, td.layout.device_layout.device_size)
        for td in input_tds + [output_td]
    ]
    return pad_iteration_space(
        it_space,
        output_td.device_coords,
        dict(output_td.layout.device_layout.valid_elements),
        accesses,
    )


@dataclasses.dataclass(frozen=True)
class OpIterationSpace:
    """An op's iteration space with its tensor deps, padded and stick-adjusted.

    Attributes:
        input_tds: The op's input tensor deps, one per read.
        output_td: The op's output tensor dep.
        it_space: Extent of each iteration var, in elements: the write ranges
            plus any reduction ranges. A padded output dim has its padded
            device extent (see :func:`adjust_it_space_for_padding`).
        it_space_adjusted: ``it_space`` with each stick var counted in sticks
            instead of elements (see :func:`adjust_it_space_for_sticks`).
        stick_vars: Maps each stick var to its largest elements-per-stick
            count across the tensor deps.
        coord_vars: The iteration vars that index output rows (see
            :func:`output_coord_vars`); the rest are reductions.
    """

    input_tds: list[TensorDep]
    output_td: TensorDep
    it_space: dict[Symbol, Expr]
    it_space_adjusted: dict[Symbol, Expr]
    stick_vars: dict[Symbol, int]
    coord_vars: frozenset[Symbol]

    @property
    def tensor_deps(self) -> list[TensorDep]:
        return self.input_tds + [self.output_td]

    @functools.cached_property
    def reduction_vars(self) -> list[Symbol]:
        return [v for v in self.it_space_adjusted if v not in self.coord_vars]


def make_op_iteration_space(
    op: ComputedBuffer,
    args: list[SchedNodeArg],
    it_space: dict[Symbol, Expr] | None = None,
) -> OpIterationSpace:
    """Build ``op``'s iteration space and tensor deps for work division.

    The extents are padded first (see :func:`adjust_it_space_for_padding`), so
    every later step sees the padded extents, and the stick-adjusted space is
    derived from them.

    Args:
        op: The operation to divide.
        args: ``op``'s memory dependencies, one per input.
        it_space: (Optional) precomputed extents, such as a tiled frame's; used
            as-is, without padding.
    """
    input_tds, output_td = collect_tensor_deps(op, args)
    if it_space is None:
        it_space = iteration_space_from_op(op)
        # Unlike the stick adjustment below, nothing needs the unpadded extents.
        it_space = adjust_it_space_for_padding(it_space, input_tds, output_td)

    entry_vars = indirect_index_entry_syms(op)
    it_space_adjusted, stick_vars = adjust_it_space_for_sticks(
        it_space,
        input_tds + [output_td],
        entry_vars=entry_vars,
    )

    return OpIterationSpace(
        input_tds=input_tds,
        output_td=output_td,
        it_space=it_space,
        it_space_adjusted=it_space_adjusted,
        stick_vars=stick_vars,
        coord_vars=frozenset(output_coord_vars(op, output_td)),
    )


def output_coord_vars(op: ComputedBuffer, output_td: TensorDep) -> set[Symbol]:
    """The iteration vars of ``op`` that index output rows, not reductions.

    These are the vars in the output's non-stick device coordinates, plus a
    scatter's index-entry vars (#6719). Each entry writes its own row, chosen at
    runtime, so its var is missing from the output coordinates but is not a
    reduction. This assumes an overwrite scatter's indices are unique, as
    PyTorch does (duplicates with accumulate=False are undefined); with
    duplicates, cores splitting an entry dim would race on the same row.
    """
    return {
        v
        for e in output_td.device_coords[:-1]
        for v in e.free_symbols
        if isinstance(v, Symbol)
    } | indirect_store_entry_syms(op)


def padded_iteration_space(op: ComputedBuffer) -> dict[Symbol, Expr]:
    """``op``'s iteration space, with each padded output dim grown to its padded
    device extent, as work division and codegen see it."""
    args = _apply_input_layout_overrides(op, get_mem_deps_from_rw(op_read_writes(op)))
    input_tds, output_td = collect_tensor_deps(op, args)
    return adjust_it_space_for_padding(
        iteration_space_from_op(op), input_tds, output_td
    )


def _is_indirectly_accessed(td: TensorDep) -> bool:
    """Return whether td has a data-dependent indirect coordinate."""
    return any(coord.has(IndirectAccess) for coord in td.device_coords[:-1])


def get_per_core_span(
    td: TensorDep,
    splits: dict[Symbol, int],
    it_space_orig: dict[Symbol, Expr],
) -> int:
    """Compute per-core memory span in bytes for a tensor under the given splits.

    This is a pre-placement split-selection estimate.  LX capacity checks use
    the finalized stick-aligned device layout instead; the two calculations
    must not be merged unless they are proved equal for aligned shapes.  Track
    that possible consolidation under #3049.

    coordinate expressions from compute_coordinates() in views.py are sums of
    independent single-variable terms, so max of the full expression equals the
    sum of per-variable maxima obtained by zeroing out all other variables.
    min is always 0 since all variables start at 0. If this invariant in
    compute_coordinates() ever changes, this logic must be revisited.

    it_space_orig must be the original element-valued ranges, not the
    stick-adjusted copy, because device coordinate expressions are written in
    terms of element indices.

    The intact operand of a size-1 restickify also sweeps its gap dim on every
    core (``TensorDep.sweep_dim``), so its span is at least that sweep.  A
    restickify walks the other operand's stick in whole sticks, so a dim that a
    variable of that stick (``TensorDep.whole_stick_vars``) indexes counts with its
    device extent: a dim padded from 20 to 64 spans 64 slices, not 20.
    """
    return max(
        _coordinate_span(td, splits, it_space_orig),
        _restickify_sweep_span(td),
    )


def _restickify_sweep_span(td: TensorDep) -> int:
    """Bytes a size-1 restickify's sweep over ``td``'s gap dim covers on each core.

    The gap dim has no loop variable when work division runs (codegen binds one
    later), so no split can shorten the sweep: every core walks all its slices.
    """
    if td.sweep_dim is None:
        return 0
    stl = td.layout.device_layout
    return get_device_size_in_bytes(
        list(stl.device_size[td.sweep_dim :]), stl.device_dtype
    )


def _coordinate_span(
    td: TensorDep,
    splits: dict[Symbol, int],
    it_space_orig: dict[Symbol, Expr],
) -> int:
    """Per-core span of the dims ``td``'s coordinates index (see get_per_core_span)."""
    device_size = td.layout.device_layout.device_size
    itemsize = td.layout.dtype.itemsize
    for d, coord in enumerate(td.device_coords[:-1]):
        if not coord.free_symbols:
            continue
        per_core_max = 0
        per_core_min = 0
        for v in coord.free_symbols:
            term = coord.xreplace(dict.fromkeys(coord.free_symbols - {v}, Integer(0)))
            # Per-core span is a hardware-bound quantity that must be checked
            # against MAX_SPAN_BYTES.
            R = _effective_size(v, it_space_orig)
            if v in td.whole_stick_vars and coord == v:
                R = max(R, int(device_size[d]))
            R //= splits.get(v, 1)
            per_core_max += int(term.xreplace({v: R - 1}))
            per_core_min += int(term.xreplace({v: 0}))
        per_core_size = per_core_max - per_core_min + 1
        if per_core_size > 1:
            stride_elems = math.prod(device_size[d + 1 :])
            return per_core_size * stride_elems * itemsize
    return itemsize


def raise_if_per_core_overflow(
    tensor_deps: list[TensorDep],
    it_space_orig: dict[Symbol, Expr],
    splits: dict[Symbol, int],
    op_name: str,
) -> None:
    """Raise Unsupported if any tensor's per-core memory span exceeds MAX_SPAN_BYTES."""
    for td in tensor_deps:
        if _is_indirectly_accessed(td):
            continue
        per_core_span = get_per_core_span(td, splits, it_space_orig)
        if per_core_span > MAX_SPAN_BYTES:
            dl = td.layout.device_layout
            gap_note = (
                f", including the sweep over gap dim {td.sweep_dim}, which no split "
                f"shortens"
                if _restickify_sweep_span(td) == per_core_span
                else ""
            )
            raise Unsupported(
                f"{op_name}: per-core tensor span "
                f"{per_core_span / (1024 * 1024):.3f} MB "
                f"(shape={list(td.layout.size)}, dtype={td.layout.dtype}, "
                f"device_size={list(dl.device_size)}, splits={splits}{gap_note}) "
                f"exceeds hardware limit of {MAX_SPAN_BYTES / (1024 * 1024):.2f} MB"
            )


def fits_span_without_tiling(op: ComputedBuffer, max_cores: int) -> bool:
    """Whether work division alone keeps every per-core span within the limit.

    Runs the search ``work_distribution_pass`` runs and the check it then
    applies, committing nothing.
    """
    try:
        ctx = work_division_context_for_op(op, max_cores)
        assert ctx is not None  # untiled contexts always exist
        splits = must_split_vars(
            ctx.tensor_deps,
            ctx.it_space,
            ctx.it_space_adjusted,
            ctx.stick_vars,
            max_cores,
            allowed_splits=ctx.constraints.allowed_splits,
            blocked=ctx.constraints.blocked,
        )
        raise_if_per_core_overflow(ctx.tensor_deps, ctx.it_space, splits, op.get_name())
    except Unsupported:
        return False
    return True


def must_split_vars(
    tensor_deps: list[TensorDep],
    it_space_orig: dict[Symbol, Expr],
    it_space_adjusted: dict[Symbol, Expr],
    stick_vars: dict[Symbol, int],
    max_cores: int,
    allowed_splits: dict[Symbol, frozenset[int]] | None = None,
    blocked: set[Symbol] | None = None,
) -> dict[Symbol, int]:
    """Return the minimum splits per iteration variable to keep each tensor's
    memory span within MAX_SPAN_BYTES.

    Processes tensors one at a time, carrying accumulated_splits forward so
    splits committed for one tensor reduce the search space for subsequent ones.
    For each violating tensor, iterates device dimensions outer to inner and
    searches for the joint split combination (Cartesian product over contributing
    variables) that brings the span closest to (but not exceeding) MAX_SPAN_BYTES.
    If no combo satisfies the limit, picks the one that minimizes the span.
    Gives up on a dimension when the committed splits still leave it evaluating
    to > 1, meaning inner dimensions cannot reduce the span further.

    Args:
        tensor_deps: List of tensor dependencies to check
        it_space_orig: Original iteration space (element-valued)
        it_space_adjusted: Adjusted iteration space (stick-valued for stick vars)
        stick_vars: Mapping of stick variables to elements per stick
        max_cores: Maximum number of cores available
        allowed_splits: Optional hard legal split factors per symbol
        blocked: Dimensions that must remain unsplit

    Returns a dict mapping Symbol -> number of slices.
    """
    accumulated_splits: dict[Symbol, int] = {}
    blocked = blocked or set()

    for td in tensor_deps:
        if get_per_core_span(td, accumulated_splits, it_space_orig) <= MAX_SPAN_BYTES:
            continue

        for coord in td.device_coords[:-1]:
            # Concretize for the ``> 1`` comparison: with symbolic ranges,
            # ``s0 > 1`` returns a sympy Relational whose truth value is
            # undefined.  Span filtering here is a structural decision that
            # needs a concrete answer.
            split_vars = [
                v for v in coord.free_symbols if _effective_size(v, it_space_orig) > 1
            ]
            if not split_vars:
                continue

            def valid_splits(v: Symbol) -> list[int]:
                if v in blocked:
                    return [1]
                current_min = accumulated_splits.get(v, 1)
                if v in stick_vars:
                    basis = concretize_expr(it_space_adjusted[v])
                else:
                    basis = concretize_expr(it_space_orig[v])
                return [
                    s
                    for s in _legal_split_factors(v, basis, allowed_splits)
                    if s >= current_min
                ]

            var_divisors = [valid_splits(v) for v in split_vars]

            for v, candidates in zip(split_vars, var_divisors):
                if not candidates:
                    raise Unsupported(
                        f"No valid split for variable {v} "
                        f"(orig_size={_effective_size(v, it_space_orig)}, "
                        f"min_required={accumulated_splits.get(v, 1)}) "
                        f"for tensor {td.dep.name}."
                    )

            # NOTE: Exhaustive search of all combinations. It's probably ok
            #       assuming the search space is small. Can revisit if this
            #       becomes a bottleneck.
            #
            # Two-tier selection by span value:
            #   - Within-limit combos: prefer largest span (= fewest cores used)
            #   - Above-limit combos: prefer smallest span (= most progress)
            best_within = None  # (span, combo)
            best_above = None  # (span, combo)

            for combo in itertools.product(*var_divisors):
                trial = dict(accumulated_splits)
                for v, s in zip(split_vars, combo):
                    trial[v] = s

                if math.prod(trial.values()) > max_cores:
                    continue

                span = get_per_core_span(td, trial, it_space_orig)

                if span <= MAX_SPAN_BYTES:
                    if best_within is None or (math.prod(combo), -span) < (
                        math.prod(best_within[1]),
                        -best_within[0],
                    ):
                        best_within = (span, combo)
                else:
                    if best_above is None or span < best_above[0]:
                        best_above = (span, combo)

            # Prefer within-limit; fall back to best partial progress
            best = best_within or best_above

            if best is None:
                logger.info(
                    f"No valid split combo found for tensor {td.dep.name} "
                    f"coord={coord} under accumulated_splits={accumulated_splits}. "
                    f"Skipping."
                )
                break

            best_span, best_combo = best
            for v, s in zip(split_vars, best_combo):
                accumulated_splits[v] = s

            if best_span <= MAX_SPAN_BYTES:
                break

            # Still above the limit. If this coord still evaluates to > 1 under
            # the committed splits, inner dimensions cannot reduce the span further.
            per_core_coord_size = (
                max(
                    int(
                        coord.xreplace(
                            {
                                v: _effective_size(v, it_space_orig)
                                // accumulated_splits.get(v, 1)
                                - 1
                                for v in coord.free_symbols
                            }
                        )
                    ),
                    0,
                )
                + 1
            )
            if per_core_coord_size > 1:
                logger.warning(
                    f"Cannot satisfy span limit for tensor {td.dep.name}: "
                    f"coord={coord} still evaluates to {per_core_coord_size} after splits. "
                    f"Inner dimensions cannot reduce span further. "
                    f"Best span={best_span}, limit={MAX_SPAN_BYTES}."
                )
                break

    return accumulated_splits


def prioritize_indirect_scatter_dimensions(
    op: ComputedBuffer,
    output: TensorDep,
    it_space_adjusted: dict[Symbol, Expr],
) -> tuple[list[Symbol], list[Symbol]]:
    """Prioritize overwrite-scatter entry dims as output work.

    Scatter's runtime-selected destination row hides its entry dims from output
    coordinates. They otherwise look like reductions and never split for this
    non-reduction op. This is priority policy, not a legality constraint.
    """
    output_dims, reduction_dims = prioritize_dimensions(output, it_space_adjusted)
    from .pass_utils import indirect_store_entry_syms

    entry_dims = indirect_store_entry_syms(op)
    promoted = [dim for dim in reduction_dims if dim in entry_dims]
    return promoted + output_dims, [
        dim for dim in reduction_dims if dim not in entry_dims
    ]


def prioritize_dimensions(
    output: TensorDep,
    it_space_adjusted: dict[Symbol, Expr],
) -> tuple[list[Symbol], list[Symbol]]:
    """Partition iteration variables into output dims and reduction dims.

    Output dims are those whose symbols appear in the output tensor's device
    coordinate expressions (excluding the stick coordinate). Reduction dims are
    the remainder. Both lists are sorted by decreasing size.

    Variables already committed as min_splits should be filtered out of
    it_space_adjusted before calling this function.
    """
    coord_vars = {v for e in output.device_coords[:-1] for v in e.free_symbols}

    output_pairs: list[tuple[Symbol, Expr]] = []
    reduction_pairs: list[tuple[Symbol, Expr]] = []
    for s, e in it_space_adjusted.items():
        (output_pairs if s in coord_vars else reduction_pairs).append((s, e))

    # Sort by decreasing size.
    def _size_key(t: tuple[Symbol, Expr]) -> int:
        sym, _ = t
        return _effective_size(sym, it_space_adjusted)

    output_pairs.sort(key=_size_key, reverse=True)
    reduction_pairs.sort(key=_size_key, reverse=True)

    return [t[0] for t in output_pairs], [t[0] for t in reduction_pairs]


def _resolve_layout(op: ComputedBuffer) -> "FixedTiledLayout":
    """Return the FixedTiledLayout for op, unwrapping MutationLayoutSHOULDREMOVE.

    Mutation ops keep MutationLayoutSHOULDREMOVE at pre-scheduler time so the
    scheduler can identify them as in-place writes.  Their target buffer already
    has a FixedTiledLayout assigned by propagate_spyre_tensor_layouts, so
    real_layout() gives us the correct device layout for work division.
    """
    layout = op.get_layout()
    if isinstance(layout, MutationLayoutSHOULDREMOVE):
        layout = layout.real_layout()
    assert isinstance(layout, FixedTiledLayout), (
        f"Expected FixedTiledLayout for {op.get_name()}, got {type(layout)}"
    )
    return layout


def collect_tensor_deps(
    op: ComputedBuffer, args: list[SchedNodeArg]
) -> tuple[list[TensorDep], TensorDep]:
    """Build TensorDep lists for inputs and the output of op."""
    input_tds = [TensorDep(a.dep, a.layout) for a in args]
    rw = op_read_writes(op)
    output_td = TensorDep(next(iter(rw.writes)), _resolve_layout(op))
    _mark_restickify_sweep_dim(op, input_tds, output_td)
    return input_tds, output_td


def _mark_restickify_sweep_dim(
    op: ComputedBuffer, input_tds: list[TensorDep], output_td: TensorDep
) -> None:
    """Mark what a restickify walks beyond its operands' coordinates.

    Each operand gets the other's stick variables as ``whole_stick_vars``.  A
    size-1 restickify's intact operand also gets ``sweep_dim``: the elided
    operand is the one whose within-stick coordinate is a constant, and the gap
    dim is on the other (``_restickify_restore_elided_dim`` binds it).
    """
    if not isinstance(op.data, Pointwise) or len(input_tds) != 1:
        return
    in_td = input_tds[0]
    if not is_restickify_coords(in_td.device_coords, output_td.device_coords):
        return
    in_td.whole_stick_vars = frozenset(output_td.device_coords[-1].free_symbols)
    output_td.whole_stick_vars = frozenset(in_td.device_coords[-1].free_symbols)
    in_elided = not in_td.device_coords[-1].free_symbols
    out_elided = not output_td.device_coords[-1].free_symbols
    if in_elided == out_elided:
        return
    intact = output_td if in_elided else in_td
    intact.sweep_dim = restickify_sweep_dim(
        intact.layout.device_layout.device_size,
        intact.layout.device_layout.stride_map,
        intact.device_coords,
        intact.layout.device_layout.elems_per_stick(),
    )


@dataclasses.dataclass(frozen=True)
class Axis:
    """One iteration variable of an op. ``extent`` is the op's logical (unpadded)
    extent; padding is derived from it, the core division and the tiling."""

    symbol: Symbol
    extent: Expr
    reduction: bool = False


@dataclasses.dataclass(frozen=True)
class CoreDivision:
    """How an op's work divides across cores (parallelism only): a factor above 1
    per split axis, in the op's axis order (:func:`op_axes`). Tiling is a separate
    choice; the solver's candidate pairs the two as ``CoreDivisionAndTiling``."""

    factors: tuple[tuple[Axis, int], ...] = ()

    @classmethod
    def over(
        cls, axes: Iterable[Axis], factors: Mapping[Symbol, int]
    ) -> "CoreDivision":
        """The split that ``factors``, keyed by iteration symbol, makes of ``axes``.
        A symbol with no factor, or a factor of 1, stays whole. Raises
        ``ValueError`` if a symbol that is not one of ``axes`` has a factor above
        1, since that split would otherwise be lost."""
        axes = tuple(axes)
        symbols = {axis.symbol for axis in axes}
        unknown = [s for s, f in factors.items() if f > 1 and s not in symbols]
        if unknown:
            raise ValueError(
                f"core division over unknown axes: {sorted(map(str, unknown))}"
            )
        return cls(
            tuple(
                (axis, int(factors[axis.symbol]))
                for axis in axes
                if int(factors.get(axis.symbol, 1)) > 1
            )
        )

    def by_symbol(self) -> dict[Symbol, int]:
        """The factor of each split axis, keyed by its iteration symbol: the form
        the work-division transport and the ownership commit read."""
        return {axis.symbol: factor for axis, factor in self.factors}


def op_axes(op: ComputedBuffer) -> tuple[Axis, ...]:
    """``op``'s iteration variables as axes, in iteration-space order.

    The reduction axes are those :func:`_reduction_syms` names, as in the solver's
    :class:`CoreDivisionAndTiling`.
    """
    space = iteration_space_from_op(op)
    reductions = _reduction_syms(op, space)
    return tuple(
        Axis(sym, extent, reduction=sym in reductions) for sym, extent in space.items()
    )


def op_core_division(op: ComputedBuffer, splits: dict[Symbol, int]) -> CoreDivision:
    """The :class:`CoreDivision` that symbol-keyed ``splits`` makes of ``op``."""
    return CoreDivision.over(op_axes(op), splits)


def apply_splits(op: ComputedBuffer, split: CoreDivision) -> None:
    """Commit ``op``'s work division; scheduler transport is finalized later.

    The gate the default greedy distributor, the cost-model matmul
    re-pricer, and user hints all commit a split through -- so none of
    them can individually forget to reject a split the scheduler's
    coefficient-keyed transport cannot carry losslessly (see
    ``unrepresentable_splits_by_index_coeff``). An op with no ``MemoryDep``
    write never goes through that transport, so nothing is checked for it
    here.

    The LX co-optimizer (``scratchpad.allocator.commit_divisions``) does not
    go through this gate: it commits its chosen division directly via
    ``commit_iteration_space_ownership``, but its candidates come from
    ``enumerate_work_division_candidates``, which already filters through
    ``WorkDivisionContext.is_legal`` -- the same representability check --
    before the solver ever sees them.
    """
    splits = split.by_symbol()
    work_division_transport_indexes(
        op, op_read_writes(op), iteration_space_from_op(op), splits
    )
    commit_iteration_space_ownership(op, splits)


@dataclasses.dataclass
class WorkDivisionContext:
    """Everything about ``op`` that a work-division candidate is judged against.

    Derived once per operation by :func:`work_division_context_for_op` -- the
    iteration space and its stick-adjusted copy, symbol metadata, tensor deps,
    and the op's constraint result -- so that judging a candidate is a pure
    query. A caller can therefore generate and test candidates one at a time;
    :func:`enumerate_work_division_candidates` is the cross product over this
    object and holds no logic of its own.

    ``max_cores`` is ``None`` for a caller validating an already-committed
    split rather than proposing one, and the core budget is then not applied.
    """

    op: ComputedBuffer
    max_cores: int | None
    # Element-valued ranges: device coordinate expressions are written in these.
    it_space: dict[Symbol, Expr]
    # The same ranges with stick vars counted in sticks -- the divisible axes.
    it_space_adjusted: dict[Symbol, Expr]
    stick_vars: dict[Symbol, int]
    tensor_deps: list[TensorDep]
    # Dims absent from the output's device coordinates, i.e. reduction (K) dims.
    reduction_vars: list[Symbol]
    constraints: ConstraintResult
    # Hard per-axis floors from the span limit, in this context's frame.
    span_min_splits: dict[Symbol, int]
    # The write/read indexes the scheduler transport uses; None means no
    # indexed write exists.
    write_index: Expr | None
    read_index: Expr | None
    # The transport's unit-axis carve-out must use the same full frame as
    # commit-time checks, even when this context was built for a tiled frame.
    # Cache it once rather than re-deriving the sympy iteration space per candidate.
    transport_it_space: dict[Symbol, Expr] | None = None
    # factor_domain is asked once per axis by the enumeration and again per
    # candidate by is_legal; memoize its sympy-heavy derivation.
    _factor_domains: dict[Symbol, list[int]] = dataclasses.field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @classmethod
    def from_op_iteration_space(
        cls,
        op: ComputedBuffer,
        oi_space: OpIterationSpace,
        max_cores: int | None = None,
    ) -> "WorkDivisionContext":
        """The context for dividing ``op`` over ``oi_space``.

        ``oi_space``'s extents are the ones divided, whether padded or a tiled
        frame's. The op's constraints are collected against them with nothing
        committed yet, and the span floors are computed in the same frame.

        The scheduler transport's check is the exception: it judges a split
        against ``op``'s own, untiled and unpadded extents, the frame the
        transport decodes in (see ``representable_by_index_coeff``), so
        ``transport_it_space`` is read off ``op``, not ``oi_space``. The
        transport indexes are still chosen from ``oi_space``; the choice depends
        only on the iteration symbols, not their extents.

        Raises ``Unsupported`` where :func:`_compute_span_floors` does.
        """
        constraint_ctx = WorkDivConstraintContext.from_op_iteration_space(
            op, oi_space, committed_splits={}
        )
        constraints = collect_work_division_constraints(constraint_ctx)
        span_min_splits = (
            _compute_span_floors(constraint_ctx, constraints)
            if _has_span_floors(op)
            else {}
        )
        indexes = work_division_transport_indexes(
            op, op_read_writes(op), oi_space.it_space
        )
        write_index, read_index = indexes if indexes is not None else (None, None)
        return cls(
            op=op,
            max_cores=max_cores,
            it_space=oi_space.it_space,
            it_space_adjusted=oi_space.it_space_adjusted,
            stick_vars=oi_space.stick_vars,
            tensor_deps=oi_space.tensor_deps,
            reduction_vars=oi_space.reduction_vars,
            constraints=constraints,
            span_min_splits=span_min_splits,
            write_index=write_index,
            read_index=read_index,
            transport_it_space=iteration_space_from_op(op),
        )

    @property
    def axes(self) -> list[Symbol]:
        """The divisible axes, in the order a candidate split is keyed by."""
        return list(self.it_space_adjusted)

    def factor_domain(self, v: Symbol) -> list[int]:
        """Ascending legal per-dim factors for axis ``v``: those that divide it.

        Mirrors ``must_split_vars.valid_splits``, minus that helper's own
        ``>= current_min`` search floor: the full set, narrowed by the op's
        allowed-split domains and by its span floors (``span_min_splits``).
        The floor is applied here, so ``1`` is absent wherever a floor or an
        exact domain excludes it.
        """
        if v not in self._factor_domains:
            if v in self.stick_vars:
                basis = concretize_expr(self.it_space_adjusted[v])  # stick count
            else:
                basis = concretize_expr(self.it_space[v])  # element count
            self._factor_domains[v] = _legal_split_factors(
                v, basis, self.constraints.allowed_splits, self.span_min_splits
            )
        return self._factor_domains[v]

    def is_legal(self, splits: dict[Symbol, int]) -> bool:
        """Whether a proposed split is permissible, on every count.

        Total, so a caller proposing a split it did not enumerate gets the same
        verdict as one drawing its factors from :meth:`factor_domain`.
        """
        return (
            self._factors_in_domain(splits)
            and self._within_core_budget(splits)
            and self._one_reduction_split_at_most(splits)
            and self._spans_within_cap(splits)
            and self._in_split_domains(splits)
            and self.meets_span_floors(splits)
            and self.representable_by_index_coeff(splits)
        )

    def representable_by_index_coeff(self, splits: dict[Symbol, int]) -> bool:
        """Whether the scheduler's coefficient-keyed transport can carry
        ``splits`` without loss, using the op's full, un-tiled iteration space.
        """
        if self.write_index is None:
            return True
        full_it_space = (
            self.transport_it_space
            if self.transport_it_space is not None
            else self.it_space
        )
        return not unrepresentable_splits_by_index_coeff(
            splits, full_it_space, self.write_index, self.read_index
        )

    def obeys_op_constraints(self, splits: dict[Symbol, int]) -> bool:
        """The subset of :meth:`is_legal` intrinsic to the op, dropping the
        core budget, the ``MAX_SPAN_BYTES`` cap, the span floors and
        the divisibility check -- so a split committed under one core budget
        stays legal under another.

        A caller checking a committed split asks :meth:`meets_span_floors`
        alongside this. Divisibility it takes on trust, the split having come
        from a division that was legal when it was made.
        """
        return self._one_reduction_split_at_most(splits) and self._in_split_domains(
            splits
        )

    def meets_span_floors(self, splits: dict[Symbol, int]) -> bool:
        """Whether ``splits`` meets the op's hard span floors
        (``span_min_splits``). A factor that is present is already checked against the
        axis's :meth:`factor_domain`, which applies the floor, so this is what
        rejects a split that omits a floored axis altogether."""
        return all(
            splits.get(v, 1) >= minimum for v, minimum in self.span_min_splits.items()
        )

    def _factors_in_domain(self, splits: dict[Symbol, int]) -> bool:
        """Nothing else in :meth:`is_legal` rejects a factor that simply does
        not divide its axis: :meth:`_in_split_domains` iterates the op's *hard*
        domains, which for most axes are empty. Only a caller proposing a split
        rather than enumerating one can get here. Asked first, because the span
        arithmetic divides by the factors.
        """
        return all(
            v in self.it_space_adjusted and factor in self.factor_domain(v)
            for v, factor in splits.items()
        )

    def _within_core_budget(self, splits: dict[Symbol, int]) -> bool:
        return self.max_cores is None or math.prod(splits.values()) <= self.max_cores

    def _spans_within_cap(self, splits: dict[Symbol, int]) -> bool:
        return all(
            get_per_core_span(td, splits, self.it_space) <= MAX_SPAN_BYTES
            for td in self.tensor_deps
        )

    def _one_reduction_split_at_most(self, splits: dict[Symbol, int]) -> bool:
        return sum(1 for v in self.reduction_vars if splits.get(v, 1) > 1) <= 1

    def _in_split_domains(self, splits: dict[Symbol, int]) -> bool:
        if any(  # a coordinate-masked dim cannot be split across cores
            splits.get(v, 1) > 1 for v in self.constraints.blocked
        ):
            return False
        return all(
            splits.get(v, 1) in allowed
            for v, allowed in self.constraints.allowed_splits.items()
        )


def work_division_context_for_op(
    op: ComputedBuffer,
    max_cores: int | None = None,
    tiling: "TileSpec | None" = None,
) -> "WorkDivisionContext | None":
    """Build the context for ``op``, doing the candidate-invariant work once.

    When ``tiling`` is a non-empty :class:`~.scratchpad.plan_solver.TileSpec`
    the context describes the *per-tile* frame: each tiled dim's iteration
    extent is divided by its tile count, so factor domains and per-core spans
    are the tiled op's, not the whole op's. A division is only meaningful
    relative to a tiling -- the legal set moves with it -- so the two are
    chosen together.

    Returns ``None`` -- and only ever -- when ``tiling`` is one
    :func:`~.wsr.tile_prediction.predict_frame` cannot predict onto ``op``,
    which is also the tiling ``coarse_tiling`` could not lower. Such a spec has
    no per-tile frame, so it has no legal divisions either; the caller drops
    it. An untiled call never returns ``None``.

    The divided iteration space is read off ``predict_frame`` rather than
    recomputed. That is the single gate: ``_predict_iter_space`` resolves every
    axis unguarded and is only sound behind ``_rejection_reason``, so calling
    it directly would raise ``IndexError``/``KeyError`` on a spec the predictor
    rejects by value, and would silently disagree with the frame the allocator
    prices the same candidate on.

    The span floors are computed in the same frame, so a tiling that shrinks
    a span relaxes them. Raises ``Unsupported`` where
    :func:`_compute_span_floors` does.
    """
    frame_it_space = None
    if tiling is not None and not tiling.is_untiled:
        from .wsr.tile_prediction import predict_frame

        frame = predict_frame(op, tiling)
        if frame is None:
            return None
        frame_it_space = frame.iter_space
    args = _apply_input_layout_overrides(op, get_mem_deps_from_rw(op_read_writes(op)))
    oi_space = make_op_iteration_space(op, args, frame_it_space)
    return WorkDivisionContext.from_op_iteration_space(op, oi_space, max_cores)


def enumerate_work_division_candidates(
    op: ComputedBuffer,
    max_cores: int,
    tiling: "TileSpec | None" = None,
) -> list[dict[Symbol, int]]:
    """Every split (``dict[Symbol, int]``, as :func:`op_core_division` takes) that
    :meth:`WorkDivisionContext.is_legal` admits under ``max_cores``, drawn from
    each axis's :meth:`~WorkDivisionContext.factor_domain`. A factor of ``1``
    leaves its dim unsplit. Both halves are the context's, leaving only
    the cross product here; a caller that would rather propose one split at a
    time uses the context directly.

    Empty for a ``tiling`` that has no per-tile frame (see
    :func:`work_division_context_for_op`) -- an unpredictable spec has no legal
    division, so it drops out of the menu here rather than downstream.
    """
    # TODO: Enumerate compute bound ops and for seeds or compute optimized
    # work division where HBM bandwidth can saturate compute.
    ctx = work_division_context_for_op(op, max_cores, tiling)
    if ctx is None:
        return []
    axes = ctx.axes
    return [
        splits
        for combo in itertools.product(*(ctx.factor_domain(v) for v in axes))
        if ctx.is_legal(splits := dict(zip(axes, combo)))
    ]


def work_division_splits_are_legal(
    op: ComputedBuffer, splits: dict[Symbol, int]
) -> bool:
    """Whether splits obey hard constraints and scheduler transport.

    Unlike :meth:`WorkDivisionContext.is_legal`, this checks neither a core
    budget nor per-core spans.
    """
    layout = op.get_layout()
    if isinstance(layout, MutationLayoutSHOULDREMOVE):
        layout = layout.real_layout()
    if not isinstance(layout, FixedTiledLayout):
        return True

    ctx = work_division_context_for_op(op)
    assert ctx is not None  # untiled: never rejected
    return (
        ctx.obeys_op_constraints(splits)
        and ctx.meets_span_floors(splits)
        and ctx.representable_by_index_coeff(splits)
    )


# Per-candidate core-division machinery: the questions a solver asks of
# ``enumerate_work_division_candidates`` and a pair table, one candidate at a time.


# The inert default every untiled division carries. Frozen, so one instance
# serves as a shared default argument.
UNTILED = TileSpec()


def _reduction_syms(
    op: Operation, syms: Iterable[sympy.Symbol]
) -> frozenset[sympy.Symbol]:
    """Those of ``syms`` that are reduction axes of ``op``: the ones absent from its
    write index, so that a split on them does not slice the output.

    This is the one rule for a reduction axis. :func:`op_axes`,
    :func:`_core_division` and :class:`OpSplitSpace` all ask it, and
    ``splits_by_index_coeff`` divides the scheduler transport the same way. It
    reads the index, not the op type or the write's ranges: a scatter's entry dim,
    hidden by its indirect store, is a reduction axis here, and so is an output
    symbol the write ranges over but whose stride is 0. An op with no indexed write
    has none.
    """
    rw = op_read_writes(op)
    write = next((d for d in rw.writes if isinstance(d, MemoryDep)), None)
    if write is None:
        return frozenset()
    return frozenset(set(syms) - write.index.free_symbols)


def _core_division(
    op: Operation,
    splits: dict[sympy.Symbol, int],
    tiling: "TileSpec | None" = None,
    tile_splits: tuple[tuple[sympy.Symbol, int], ...] = (),
) -> CoreDivisionAndTiling:
    """Classify one symbol-keyed candidate for its producing operation.

    ``tiling`` is the coarse tiling the candidate was enumerated under, carried
    onto the division so the pair travels together, and ``tile_splits`` is
    that tiling resolved to ``op``'s loop symbols. Output/reduction
    classification asks only whether a symbol *appears* in the write index,
    which a tiling rescales but never eliminates, so it is tiling-invariant and
    the same test serves both frames.
    """
    sparse = {s: v for s, v in splits.items() if v > 1}
    return CoreDivisionAndTiling(
        splits=sparse,
        reduction_syms=_reduction_syms(op, sparse),
        tiling=tiling if tiling is not None else TileSpec(),
        tile_splits=tile_splits,
    )


def _view_for_div(
    op: Operation,
    dep: MemoryDep,
    buf_name: str,
    division: CoreDivisionAndTiling,
    prep_cache: dict,
):
    """One candidate division's per-core view of ``buf_name``, through
    ``prep_cache`` (see :func:`_prep_for`).

    This is core ownership only, on the untiled buffer whatever the division's
    tiling; how the tiling owns the buffer is :func:`_tile_view_for_div`.
    """
    splits = division.splits
    # ``division`` is one of ``op``'s own candidates, built by _core_division
    # or OpSplitSpace.division, so its reduction axes are already known.
    syms = division.reduction_syms
    return _per_core_view_from_prep(
        _prep_for(op, dep, buf_name, prep_cache),
        splits,
        {k: v for k, v in splits.items() if k in syms},
    )


def _prep_for(op: Operation, dep: MemoryDep, buf_name: str, prep_cache: dict):
    """The candidate-invariant (sympy-heavy) view prep for one ``(op, dep,
    buf_name)``. Keyed by op name too: a producer's write-dep and a consumer's
    read-dep on the same buffer can be equal ``MemoryDep``s."""
    key = (op.get_name(), dep, buf_name)
    if key not in prep_cache:
        prep_cache[key] = _prepare_per_core_view(op, dep, buf_name)
    return prep_cache[key]


def _completed_reduction_for_div(
    op: Operation,
    dep: MemoryDep,
    buf_name: str,
    division: CoreDivisionAndTiling,
    prep_cache: dict,
) -> CompletedReduction | None:
    """The split reduction ``division`` gives ``op``, or ``None`` when it has
    none, the reduction is not one whose finished value is certified, or the
    geometry is not certified. See :func:`completed_reduction_for_splits`."""
    if not completed_reduction_op_supported(op):
        return None
    return completed_reduction_for_splits(
        _prep_for(op, dep, buf_name, prep_cache),
        division.splits,
        division.cores_used,
    )


@dataclasses.dataclass
class OpSplitSpace:
    """One op's legal core divisions as a space to move in, not a list.

    Everything :func:`enumerate_work_division_candidates` needs, asked one
    candidate at a time: which axes there are, what factors each admits, and
    whether a proposed split map is legal. The enumerated menu is the cross
    product over exactly these answers, so a division this space admits is one
    the menu would have carried -- generation changes when a candidate is
    materialized, not which candidates exist.

    Which axes are *output* axes and which are *reduction* axes is a property
    of the op's write index rather than of a candidate, so it is derived once
    here and :meth:`division` classifies without touching sympy again.

    **The coarse tiling rides on the same candidate**, and is the one part of
    the space the menu does not carry. Tiling rewrites index expressions and
    ``splits_by_index_coeff`` keys the output splits by each symbol's
    coefficient in the write index, so a :class:`CoreDivisionAndTiling` carried across
    tilings is uninterpretable rather than merely illegal -- the two have to be
    chosen together. That makes the space two-level and ragged: each tiling
    is judged in its own per-tile frame (:func:`work_division_context_for_op`
    with that tiling), as the CP-SAT menu is. A tile level cuts its axis's
    extent, so the core splits that still divide it exactly are narrower; it
    cuts the per-core span too, so ``MAX_SPAN_BYTES`` may admit a split map the
    untiled op cannot take.

    So the per-axis domains are not nested. Each frame computes its own span
    floors (:func:`span_floors`), and a tiling that shrinks a span lowers
    them: a per-tile domain can hold a factor below the untiled floor, though
    every divisor of the per-tile extent divides the whole one. A search under
    a tiling therefore draws each axis's factors from that tiling's domain
    (:meth:`factor_domains_at`), never from the untiled ones. The joint
    verdict is not nested either. A split map legal under a tiling can be
    illegal untiled, where the untiled op overflows the span cap at that map,
    so falling back from a tiled config to its untiled twin has to check the
    twin.
    """

    op: Operation
    context: WorkDivisionContext
    # Axes whose factor slices the op's output (the rest are reduction axes).
    output_axes: frozenset
    # Per axis, the legal factors *untiled*. Not a superset of a tiled domain
    # (a tiling can lower an axis's span floor), so a search under a tiling asks
    # :meth:`factor_domains_at` instead.
    factor_domains: dict[sympy.Symbol, list[int]]
    # The coarse tilings this op may take, or ``None`` when tilings are not this
    # caller's to choose -- which pins every division here to untiled, and is
    # what every engine but the SA co-optimizer gets.
    tiling: Optional["TilingSpace"] = None
    # Per tiling, the context of its per-tile frame, or ``None`` where it has
    # none. Built on first use: a search visits few of an op's tilings.
    _contexts: dict[TileSpec, Optional[WorkDivisionContext]] = dataclasses.field(
        default_factory=dict, repr=False, compare=False
    )

    @property
    def axes(self) -> list[sympy.Symbol]:
        return self.context.axes

    def splits(self, division: CoreDivisionAndTiling) -> dict[sympy.Symbol, int]:
        """``division`` as a complete factor per axis -- what this space moves
        in, where a :class:`CoreDivisionAndTiling` keeps only the factors above 1."""
        return {axis: int(division.splits.get(axis, 1)) for axis in self.axes}

    def division(
        self, splits: dict[sympy.Symbol, int], tiling: TileSpec = UNTILED
    ) -> CoreDivisionAndTiling:
        """``splits`` and ``tiling`` as one :class:`CoreDivisionAndTiling`, without
        re-deriving the roles per call. Owes the same answer as
        :func:`_core_division`, which ``test_work_division.py`` pins over the
        candidate corpus."""
        sparse = {axis: int(factor) for axis, factor in splits.items() if factor > 1}
        return CoreDivisionAndTiling(
            splits=sparse,
            reduction_syms=frozenset(
                axis for axis in sparse if axis not in self.output_axes
            ),
            tiling=tiling,
        )

    def _context(self, tiling: TileSpec) -> Optional[WorkDivisionContext]:
        """The context ``tiling``'s divisions are judged in."""
        if tiling.is_untiled:
            return self.context
        if tiling not in self._contexts:
            try:
                context = work_division_context_for_op(
                    self.op, self.context.max_cores, tiling
                )
            except Unsupported as exc:
                logger.debug(
                    "dropping tiling %s on %s: %s", tiling, self.op.get_name(), exc
                )
                context = None
            self._contexts[tiling] = context
        return self._contexts[tiling]

    def factor_domain(
        self, axis: sympy.Symbol, tiling: TileSpec = UNTILED
    ) -> list[int]:
        """The legal factors for ``axis`` in ``tiling``'s per-tile frame; empty
        for a tiling with none."""
        context = self._context(tiling)
        return [] if context is None else context.factor_domain(axis)

    def factor_domains_at(self, tiling: TileSpec) -> dict[sympy.Symbol, list[int]]:
        """Every axis's legal factors in ``tiling``'s per-tile frame. Untiled,
        these are :attr:`factor_domains`."""
        return {axis: self.factor_domain(axis, tiling) for axis in self.axes}

    def admits_tiling(self, tiling: TileSpec) -> bool:
        """Whether this op may take ``tiling`` at all, splits aside: on offer,
        with a per-tile frame. Untiled is the only answer for a space built
        without a tiling half."""
        if self.tiling is None:
            return tiling.is_untiled
        return self.tiling.admits(tiling) and self._context(tiling) is not None

    def admits(
        self, splits: dict[sympy.Symbol, int], tiling: TileSpec = UNTILED
    ) -> bool:
        """Whether this op may take ``splits`` under ``tiling``: the tiling on
        offer, and the splits legal in its per-tile frame."""
        context = self._context(tiling) if self.admits_tiling(tiling) else None
        return context is not None and context.is_legal(splits)

    def tiling_options(self, tiling: TileSpec) -> list[TileSpec]:
        """The tilings one level-edit from ``tiling`` -- add or remove a level,
        change a level's count. Empty for a space with no tiling half, which is
        what keeps such a search's trajectory identical to one that never knew
        about tilings."""
        return [] if self.tiling is None else self.tiling.neighbours(tiling)

    def neighbours(
        self, division: CoreDivisionAndTiling
    ) -> list[CoreDivisionAndTiling]:
        """The divisions one step from ``division``: for each axis, every other
        factor its domain admits at this tiling, then every tiling one level
        away at these splits.

        This is the move alphabet a generating search proposes from. One *step*
        is one axis's factor or one tile level, never both: the two are chosen
        jointly but moved on separately, which is what keeps the walk local in a
        ragged space. Ordered by axis then by factor, then by the tiling space's
        own order.

        The tiling options are *concatenated*, not weighted, so a caller drawing
        uniformly over this list gives them a share that follows its length: up
        to ``|tileable dims| x |counts|`` entries against ~7 per axis, which
        from the untiled state is most of the mass. That is an implicit retune
        of the flip move relative to the weights #4233 measured, left
        uncorrected. It also makes ``|N(x)|`` vary much more with state, which
        an uncorrected Metropolis test reads as a bias towards states with more
        neighbours.
        """
        current = self.splits(division)
        tiling = division.tiling
        out = []
        for axis in self.axes:
            for factor in self.factor_domain(axis, tiling):
                if factor == current[axis]:
                    continue
                candidate = {**current, axis: factor}
                if self.admits(candidate, tiling):
                    out.append(self.division(candidate, tiling))
        for spec in self.tiling_options(tiling):
            if self.admits(current, spec):
                out.append(self.division(current, spec))
        return out


def _axis_by_host_dim(
    op: ComputedBuffer, axes: Sequence[sympy.Symbol]
) -> dict[int, sympy.Symbol]:
    """Output host dim -> the iteration axis it cuts, for each dim the
    lowering's ``try_resolve_tile_axis_loop_vars`` resolves to one of
    ``axes``. A level's ``count`` plays no part in that resolution."""
    # Local import: ``scratchpad.coarse_tiling`` imports the allocator, which
    # imports this module.
    from .scratchpad.coarse_tiling import try_resolve_tile_axis_loop_vars

    resolved: dict[int, sympy.Symbol] = {}
    for host_dim in range(len(op_out_coords(op))):
        loop_vars, _ = try_resolve_tile_axis_loop_vars(
            op, TileSpec((TileAxis(host_dim, 1),))
        )
        if loop_vars is not None and loop_vars[0] in axes:
            resolved[host_dim] = loop_vars[0]
    return resolved


def build_op_split_space(
    op: Operation,
    max_cores: int,
    tiling: Optional["TilingSpace"] = None,
) -> Optional[OpSplitSpace]:
    """The :class:`OpSplitSpace` for ``op``, or ``None`` when it has no
    enumerable one.

    The gate is ``_enumerate_core_divisions``': an op that is not a pointwise or
    reduction ``ComputedBuffer``, or whose context cannot be derived, keeps its
    committed division instead -- so exactly the ops the menu path leaves with a
    single candidate are the ops generation has nothing to offer.

    ``tiling`` is the op's :class:`TilingSpace` when the caller wants coarse
    tilings chosen here, and ``None`` when it does not -- the second is the
    default, since only a search that generates divisions can use one and the
    enumerated menu carries no tilings to begin with.
    """
    if not isinstance(op, ComputedBuffer) or not isinstance(
        op.data, (Pointwise, Scan, Reduction)
    ):
        return None
    try:
        context = work_division_context_for_op(op, max_cores)
    except Unsupported:
        return None
    has_indexed_write = any(isinstance(d, MemoryDep) for d in op_read_writes(op).writes)
    if not has_indexed_write or context is None:
        return None
    axes = context.axes
    if tiling is not None:
        # Offer only the dims the lowering resolves to one of the axes.
        axis_by_host_dim = _axis_by_host_dim(op, axes)
        tiling = dataclasses.replace(
            tiling,
            output_counts={
                d: c for d, c in tiling.output_counts.items() if d in axis_by_host_dim
            },
        )
    return OpSplitSpace(
        op=op,
        context=context,
        output_axes=frozenset(axes) - _reduction_syms(op, axes),
        factor_domains={axis: context.factor_domain(axis) for axis in axes},
        tiling=tiling,
    )


_WHOLE_VIEW = PerCoreView(work_slice_dims=(), core_to_slot=(), num_cores=1)


def _tile_view_for_div(
    op: Operation,
    dep: MemoryDep,
    buf_name: str,
    division: CoreDivisionAndTiling,
    prep_cache: dict,
) -> Optional[PerCoreView]:
    """How ``division``'s coarse tiling owns ``buf_name``, tile by tile.

    The whole-buffer view when untiled, and ``None`` when the tiling cannot be
    represented. Kept apart from the per-core view so it is built once per
    tiling rather than once per division: comparing the two separately is the
    same test as comparing ownership per (tile, core), since a tile owns a slice
    of each tiled dim and a core a slice of that tile.
    """
    if not division.tile_splits:
        return _WHOLE_VIEW
    key = ("tile", op.get_name(), dep, buf_name, division.tile_splits)
    if key not in prep_cache:
        prep_cache[key] = tile_ownership_view(
            _prep_for(op, dep, buf_name, prep_cache), division.tile_splits
        )
    return prep_cache[key]


@dataclasses.dataclass
class ResidencyEdge:
    """One producer-buffer -> consumer edge, with its residency policy applied.

    Owns both halves of "can these two candidates share a residency": the
    *geometry* -- the same per-core slicing of the buffer, compared in the
    buffer's own device-dim frame, on the same total core count -- and the
    *policy* filters that decide a candidate can host a readable residency at
    all. Built once per edge by :func:`build_residency_edge`, which returns
    ``None`` for an edge excluded outright, so a caller that generates
    candidates instead of enumerating them cannot apply the geometry and forget
    the filters.

    A producer rejected for LX is excluded outright. Otherwise, check each
    producer-consumer edge independently. A broadcasting clone may read its
    input from HBM and still keep its completed output in LX for a matching
    consumer. Candidate-specific checks are in :meth:`parent_view` and
    :meth:`consumer_view`.

    ``read_deps`` holds every read the consumer makes of the buffer. One
    residency serves them all, so a candidate has to own the buffer the same
    way through each. ``a + a.permute(1, 0, 2)`` reads ``a`` once in step and
    once transposed: a division that splits dim 0 or dim 1 slices ``a`` along
    one of them for the first read and the other for the second, so it has no
    pair. One that splits only dim 2, which both reads walk alike, or does not
    split at all, still does.
    """

    buf_name: str
    parent_op: Operation
    consumer_op: Operation
    write_dep: MemoryDep
    read_deps: tuple[MemoryDep, ...]
    prep_cache: dict
    local_read_geometry: LocalReadGeometry | None = None

    def parent_view(self, division: CoreDivisionAndTiling) -> Optional[PerCoreView]:
        """The producer's write-view under ``division``, or ``None`` when that
        candidate cannot host a readable residency: a partial-reduction write
        (output not final) or an unrepresentable slicing. Matching compares
        the complete per-core views, including all split dimensions."""
        view, partial, repr_ok = _view_for_div(
            self.parent_op, self.write_dep, self.buf_name, division, self.prep_cache
        )
        if not repr_ok or partial:
            return None
        return view

    def _common_read_view(
        self, view_of: Callable[[MemoryDep], Optional[PerCoreView]]
    ) -> Optional[PerCoreView]:
        """The view every read of the buffer has under ``view_of``, or ``None``
        when some read has none or two reads own the buffer differently."""
        first, *rest = (view_of(dep) for dep in self.read_deps)
        if first is None:
            return None
        if any(view is None or not first.same_partition(view) for view in rest):
            return None
        return first

    def consumer_view(self, division: CoreDivisionAndTiling) -> Optional[PerCoreView]:
        """The consumer's read-view under ``division``, or ``None`` when its
        slicing of the buffer is unrepresentable -- we never pin on a slicing
        we cannot verify -- or differs from one read of the buffer to another."""

        def core_view(dep: MemoryDep) -> Optional[PerCoreView]:
            view, _partial, repr_ok = _view_for_div(
                self.consumer_op, dep, self.buf_name, division, self.prep_cache
            )
            return view if repr_ok else None

        return self._common_read_view(core_view)

    def consumer_tile_view(
        self, division: CoreDivisionAndTiling
    ) -> Optional[PerCoreView]:
        """How the consumer's reads walk the buffer tile by tile under
        ``division``, or ``None`` when that cannot be represented or differs
        from one read to another (see :func:`_tile_view_for_div`)."""
        return self._common_read_view(
            lambda dep: _tile_view_for_div(
                self.consumer_op, dep, self.buf_name, division, self.prep_cache
            )
        )

    @staticmethod
    def _cores_used(division: CoreDivisionAndTiling) -> int:
        return math.prod(division.splits.values())

    def compatible(
        self,
        parent_splits: dict[sympy.Symbol, int],
        consumer_splits: dict[sympy.Symbol, int],
    ) -> bool:
        """Whether the two candidates induce the same per-core slicing of the
        buffer on the same total core count. Equal views alone are not enough:
        a producer on N and a consumer on M > N cores can share a slicing while
        the consumer's extra (broadcast-axis) cores hold no copy and would read
        stale LX.

        Blind to the tiling on either side, because a per-core view is a
        function of the splits alone. That is *not* the whole residency
        question once tiling is on: a consumer in another tiling group reads
        the producer's whole output, not its per-tile scratch, and needs a
        companion buffer that nothing here accounts for. Pricing that is a
        separate step; this stays the slicing predicate it has always been.

        :meth:`match_pairs` answers this over two menus and caches each side's
        view across the cross product; this is the single-pair form, for a
        caller holding one untiled candidate per side rather than a list.
        """
        parent = _core_division(self.parent_op, parent_splits)
        consumer = _core_division(self.consumer_op, consumer_splits)
        if self._cores_used(parent) != self._cores_used(consumer):
            return False
        parent_view = self.parent_view(parent)
        consumer_view = self.consumer_view(consumer)
        return (
            parent_view is not None
            and consumer_view is not None
            and parent_view.same_partition(consumer_view)
            and self._local_reads_compatible(parent_view, consumer_view)
        )

    def _local_reads_compatible(self, parent_view, consumer_view) -> bool:
        """Interpret the planner's read facts without querying its graph state."""
        if not self._has_partial_read():
            return True
        if not config.lx_extended_ownership:
            return False
        return (
            local_read_certificate(self.local_read_geometry, parent_view, consumer_view)
            is not None
        )

    def consumer_division_for(
        self, parent_division: CoreDivisionAndTiling, consumer_space: OpSplitSpace
    ) -> Optional[CoreDivisionAndTiling]:
        """The consumer division that reads this buffer exactly the way
        ``parent_division`` writes it, or ``None`` if the consumer cannot read
        it that way at all.

        What a search propagating a division across this edge asks instead of
        scanning the consumer's menu for a compatible entry. The inverse
        proposes and :meth:`compatible` confirms -- on this side that is a
        tautology, since the inverse only returns a division whose read-view is
        the target, but it is the same call the other direction needs and it
        keeps the policy filters in one place.
        """
        target = self.parent_view(parent_division)
        if target is None:
            return None
        # Inverted through one read; :meth:`_inverse` holds each candidate to
        # the others.
        return self._inverse(
            self.consumer_op, self.read_deps[0], target, consumer_space, parent_division
        )

    def parent_division_for(
        self, consumer_division: CoreDivisionAndTiling, parent_space: OpSplitSpace
    ) -> Optional[CoreDivisionAndTiling]:
        """The producer division that writes this buffer the way
        ``consumer_division`` reads it, or ``None``.

        The mirror of :meth:`consumer_division_for`, for a search flooding
        upward. This is the side with write-side policy to apply -- a
        partial-reduction or multi-dim-split-matmul division inverts cleanly and
        still cannot host a residency -- so :meth:`_inverse` applies it inside
        the search rather than on the answer.
        """
        target = self.consumer_view(consumer_division)
        if target is None:
            return None
        return self._inverse(
            self.parent_op, self.write_dep, target, parent_space, consumer_division
        )

    def _inverse(
        self,
        op: Operation,
        dep: MemoryDep,
        target: PerCoreView,
        space: OpSplitSpace,
        other: CoreDivisionAndTiling,
    ) -> Optional[CoreDivisionAndTiling]:
        """Invert ``target`` on ``op``'s side of this edge, then confirm the
        pair through :meth:`compatible`.

        Everything that can reject a candidate rides along inside the inversion,
        so a geometrically valid one the policy turns down backtracks to the
        next rather than losing the edge. That is ``space.admits`` at the tiling
        this attempt carries and, on the producer's side, :meth:`parent_view` --
        a partial-reduction write or a multi-dim-split matmul output is
        invisible to the geometry, and the first solution the geometry offers is
        regularly one of those (two symbols on one device dim, where meeting
        ``target.num_cores`` forces a reduction factor above 1 under one
        placement and not under the next). On the consumer's side it is
        :meth:`consumer_view`: the inversion sees only ``dep``, and two symbols
        that walk one device dim of it can slice another read of the buffer
        differently. Applying either to the answer instead cost the edge
        outright, and ``_ViewRelation`` memoizes that ``None`` for the whole
        solve. The trailing :meth:`compatible` is then a confirmation of the
        pair rather than a filter on this side's candidates.

        The tiling is *carried across*, where this side can take it: a coarse
        tiling group is a run of consecutive ops sharing one ``TileSpec``
        (``derive_tiling_groups``), so propagating it along the residency
        relation is what forms a group at all -- flooding a region and leaving
        every op in it a different tiling would produce no group. It is only an
        attempt, though: the inversion searches the tiling's own split domains
        (:meth:`OpSplitSpace.factor_domains_at`), which differ from the untiled
        ones, so if it costs the edge the untiled inverse is taken instead.
        Losing a tiling level is a worse plan; losing the edge is a worse
        *state*.
        """
        prep = _prep_for(op, dep, self.buf_name, self.prep_cache)
        is_parent_side = op is self.parent_op
        wanted = other.tiling if space.admits_tiling(other.tiling) else UNTILED
        if self._has_partial_read():
            if not other.tiling.is_untiled:
                return None
            wanted = UNTILED
        attempts = (wanted,) if wanted.is_untiled else (wanted, UNTILED)
        for tiling in attempts:

            def accept(splits: dict) -> bool:
                if not space.admits(splits, tiling):
                    return False
                candidate = space.division(splits)
                if is_parent_side:
                    return self.parent_view(candidate) is not None
                return self.consumer_view(candidate) is not None

            splits = invert_per_core_view(
                prep, target, space.factor_domains_at(tiling), accept=accept
            )
            if splits is None:
                continue
            division = space.division(splits, tiling)
            parent, consumer = (
                (division.splits, other.splits)
                if is_parent_side
                else (other.splits, division.splits)
            )
            if self.compatible(parent, consumer):
                return division
        return None

    def match_pairs(
        self,
        parent_divisions: Sequence[CoreDivisionAndTiling],
        consumer_divisions: Sequence[CoreDivisionAndTiling],
    ) -> list[tuple[int, int]]:
        """Compatible ``(parent index, consumer index)`` pairs, with each side's
        view computed once per candidate rather than once per pair.

        A pair must agree on core ownership and on tile ownership: the consumer
        of a tiled producer reads it one tile at a time, so tile ``t`` has to
        touch the same slice on both sides (see :func:`_tile_view_for_div`).
        Two untiled divisions have equal, whole-buffer tile views."""
        parent_views = [self.parent_view(cd) for cd in parent_divisions]
        consumer_views = [self.consumer_view(cd) for cd in consumer_divisions]
        parent_tiles = [
            _tile_view_for_div(
                self.parent_op, self.write_dep, self.buf_name, cd, self.prep_cache
            )
            for cd in parent_divisions
        ]
        consumer_tiles = [self.consumer_tile_view(cd) for cd in consumer_divisions]
        return [
            (i, j)
            for i, (parent_view, parent_tile) in enumerate(
                zip(parent_views, parent_tiles)
            )
            if parent_view is not None and parent_tile is not None
            for j, (consumer_view, consumer_tile) in enumerate(
                zip(consumer_views, consumer_tiles)
            )
            if consumer_view is not None
            and consumer_tile is not None
            and parent_view.same_partition(consumer_view)
            and parent_tile.same_partition(consumer_tile)
            and self._cores_used(parent_divisions[i])
            == self._cores_used(consumer_divisions[j])
            and self._local_reads_compatible(parent_view, consumer_view)
            and (
                not self._has_partial_read()
                or (
                    parent_divisions[i].tiling.is_untiled
                    and consumer_divisions[j].tiling.is_untiled
                )
            )
        ]

    def _has_partial_read(self) -> bool:
        try:
            return has_partial_read(self.parent_op.layout.size, self.read_deps)
        except (AttributeError, TypeError, ValueError, NotImplementedError):
            return True


def build_residency_edge(
    buf_name: str,
    parent_op: Operation,
    consumer_op: Operation,
    consumer_reads: Iterable[Dep],
    residency_reason: Optional[str],
    prep_cache: dict,
    *,
    local_read_geometry: LocalReadGeometry | None = None,
) -> Optional[ResidencyEdge]:
    """The :class:`ResidencyEdge` for this producer-consumer pair, or ``None``
    when the edge can never host a residency."""
    if residency_reason is not None:
        return None
    write_dep = next(
        (
            w
            for w in op_read_writes(parent_op).writes
            if w.name == buf_name and isinstance(w, MemoryDep)
        ),
        None,
    )

    read_deps = tuple(
        r for r in consumer_reads if r.name == buf_name and isinstance(r, MemoryDep)
    )
    if write_dep is None or not read_deps:
        return None
    return ResidencyEdge(
        buf_name=buf_name,
        parent_op=parent_op,
        consumer_op=consumer_op,
        write_dep=write_dep,
        read_deps=read_deps,
        prep_cache=prep_cache,
        local_read_geometry=local_read_geometry,
    )


def _work_div_hint_by_name(op: ComputedBuffer) -> dict[str, int]:
    dim_to_split: dict[str, int] = {}
    for _, hint_dict in sorted(get_op_hints(op).items()):
        dim_to_split.update(hint_dict.get("work_div") or {})
    return dim_to_split


def has_work_div_hint(op: ComputedBuffer) -> bool:
    return any(hint_dict.get("work_div") for hint_dict in get_op_hints(op).values())


def has_resolved_work_div_hint(op: ComputedBuffer) -> bool:
    """Whether ``work_distribution_pass`` commits ``op``'s division from its hint.

    ``spyre_hint`` annotates every node in its scope, so an op can carry a
    ``work_div`` hint naming none of its dims; that op gets a default split.
    Shard-pinned ops are not excluded here: the scratchpad allocator's
    "shard plan" branch commits their division first, so this predicate never
    decides for them.
    """
    return (
        isinstance(op.data, (Pointwise, Scan, Reduction))
        and has_work_div_hint(op)
        and _resolve_work_div_hint(op, iteration_space_from_op(op)) is not None
    )


def _resolve_work_div_hint(
    op: ComputedBuffer,
    it_space: dict[Symbol, Expr],
) -> dict[Symbol, int] | None:
    dim_to_split = _work_div_hint_by_name(op)
    if not dim_to_split:
        return None

    loop_var_dims = getattr(op, "work_div_loop_info", {})
    splits: dict[Symbol, int] = {}
    for name, split in dim_to_split.items():
        for sym in it_space:
            if sym in splits:
                continue
            if name in loop_var_dims.get(sym, []):
                splits[sym] = split
                break
    return splits if splits else None


def _apply_user_hint(
    op: ComputedBuffer,
    user_splits: dict[Symbol, int],
    it_space_adjusted: dict[Symbol, Expr],
    output_td: TensorDep,
    max_cores: int,
    blocked: set[Symbol] | None = None,
    allowed_splits: dict[Symbol, frozenset[int]] | None = None,
    min_splits: dict[Symbol, int] | None = None,
) -> dict[Symbol, int]:
    """Apply legal splits in insertion order, pruning lower-priority overflows.

    ``min_splits`` are the op's span floors (:func:`span_floors`); a hinted
    split below one raises ``Unsupported``.
    """
    op_name = op.get_name()
    blocked = blocked or set()
    allowed_splits = allowed_splits or {}
    min_splits = min_splits or {}

    splits: dict[Symbol, int] = {}
    cores_used = 1
    loop_var_dims = getattr(op, "work_div_loop_info", {})
    for sym, split_val in user_splits.items():
        # bool is an int subclass in Python, but it is not a meaningful split.
        if isinstance(split_val, bool) or not isinstance(split_val, (int, Integer)):
            raise Unsupported(
                f"work_division_hint: {op_name} split value {split_val!r} "
                f"for dim {sym} must be an integer."
            )
        split = int(split_val)
        if split < 1:
            raise Unsupported(
                f"work_division_hint: {op_name} split value {split!r} "
                f"for dim {sym} must be positive."
            )
        if sym not in it_space_adjusted:
            raise Unsupported(
                f"work_division_hint: {op_name} dim {sym} is not in the "
                f"work-division iteration space."
            )
        if split > 1 and sym in blocked:
            raise Unsupported(
                f"work_division_hint: {op_name} cannot split constrained dim {sym}."
            )
        if sym in allowed_splits and split not in allowed_splits[sym]:
            raise Unsupported(
                f"work_division_hint: {op_name} dim {sym} legal splits are "
                f"{sorted(allowed_splits[sym])}."
            )
        if split < min_splits.get(sym, 1):
            raise Unsupported(
                f"work_division_hint: {op_name} dim {sym} must split at least "
                f"{min_splits[sym]} ways for the hardware memory-span limit."
            )

        next_cores = cores_used * split
        if next_cores > max_cores:
            logger.info(
                "work_division_hint: %s skipping named dim(s) %s (split=%s) "
                "because cores would be %s, exceeding SENCORES=%s",
                op_name,
                loop_var_dims.get(sym, []),
                split,
                next_cores,
                max_cores,
            )
            continue

        dim_size = concretize_expr(it_space_adjusted[sym])
        if dim_size % split != 0:
            raise Unsupported(
                f"work_division_hint: {op_name} dim {sym} size={dim_size} "
                f"is not evenly divisible by split={split}."
            )

        splits[sym] = split
        cores_used = next_cores

    coord_vars = output_coord_vars(op, output_td)
    reduction_vars_to_split = {
        sym for sym, split in splits.items() if split > 1 and sym not in coord_vars
    }
    if len(reduction_vars_to_split) > 1:
        raise Unsupported(
            f"work_division_hint: {op_name} splits "
            f"{len(reduction_vars_to_split)} reduction dimensions "
            f"({reduction_vars_to_split}), but the backend supports at most 1."
        )

    conflicting_domains = {
        sym: allowed
        for sym, allowed in allowed_splits.items()
        if splits.get(sym, 1) not in allowed
    }
    below_span_floor = {
        sym: minimum
        for sym, minimum in min_splits.items()
        if splits.get(sym, 1) < minimum
    }
    if conflicting_domains or below_span_floor:
        raise Unsupported(
            f"work_division_hint: {op_name} conflicts with legal split domains "
            f"{conflicting_domains} or span floors {below_span_floor}."
        )

    work_division_transport_indexes(
        op,
        op_read_writes(op),
        iteration_space_from_op(op),
        splits,
        message_prefix="work_division_hint:",
    )
    return splits


def _commit_user_splits(op: ComputedBuffer, splits: dict[Symbol, int]) -> None:
    apply_splits(op, op_core_division(op, splits))


def _compute_span_floors(
    ctx: WorkDivConstraintContext,
    constraints: ConstraintResult,
) -> dict[Symbol, int]:
    """Hard minimum splits for MAX_SPAN_BYTES in the frame ``ctx`` describes.

    ``constraints`` is ``ctx``'s constraint result, with nothing committed.
    Later planning may choose any legal factor at or above each floor. The
    search runs under the full ``SENCORES`` budget, whatever budget the caller
    proposes splits under.

    For indirect-access ops (gather / scatter), shared-table data dimensions
    (K, N of the value table or the scatter destination) have legal split domain
    `{1}`. Splitting those dims would give every core a different base address
    into the shared table, producing wrong results.

    Where no split brings a span within the limit, the floors are the search's
    best attempt (``must_split_vars`` warns). Raises ``Unsupported`` when an
    axis has no legal factor at all, when the floors conflict with a hard
    domain, or when they split more than one reduction dimension.
    """
    min_splits = must_split_vars(
        ctx.input_tds + [ctx.output_td],
        ctx.it_space,
        ctx.it_space_adjusted,
        ctx.stick_vars,
        _validate_max_cores(),
        constraints.allowed_splits,
        constraints.blocked,
    )
    if min_splits:
        # The constraints again, now checking the floors against them. With no
        # floors this is the call that produced ``constraints``.
        collect_work_division_constraints(
            dataclasses.replace(ctx, committed_splits=min_splits)
        )

    coord_vars = output_coord_vars(ctx.op, ctx.output_td)
    reduction_vars_to_split = {
        v for v, split in min_splits.items() if split > 1 and v not in coord_vars
    }
    # Each entry in Reduction.reduction_ranges maps to at most one Symbol via
    # index_vars_squeeze (size-1 entries are squeezed away). So len > 1 means
    # genuinely distinct reduction dimensions, not multiple symbols from one dim.
    if len(reduction_vars_to_split) > 1:
        raise Unsupported(
            f"Cannot satisfy hardware memory span limit "
            f"({MAX_SPAN_BYTES / (1024**2):.3f}MB) without splitting "
            f"{len(reduction_vars_to_split)} reduction dimension(s) "
            f"({reduction_vars_to_split}), but the backend supports at most 1."
        )

    if logger.isEnabledFor(logging.DEBUG) and math.prod(min_splits.values()) > 1:
        logger.debug(
            f"span floors {ctx.op.get_name()}: cores={math.prod(min_splits.values())}, "
            f"iteration_space={ctx.it_space}, "
            f"it_space_adjusted={ctx.it_space_adjusted}, "
            f"min_splits={min_splits}"
        )
    return min_splits


def _default_split(
    op: ComputedBuffer,
    it_space_adjusted: dict[Symbol, Expr],
    output_td: TensorDep,
    committed_splits: dict[Symbol, int],
    max_cores: int,
    blocked: set[Symbol],
    allowed_splits: dict[Symbol, frozenset[int]],
) -> tuple[dict[Symbol, int], list[Symbol], list[Symbol]]:
    """Distribute max_cores by priority on top of the span floors.

    Returns the chosen splits and the (output, reduction) priority dims the
    caller logs. Shared by work_distribution_pass and cost_model_matmul_division.
    """
    output_dims, reduction_dims = prioritize_indirect_scatter_dimensions(
        op, output_td, it_space_adjusted
    )

    # If the span floors already split a reduction dimension, grow only that
    # dimension; backend supports one reduction dimension split per op.
    coord_vars = output_coord_vars(op, output_td)
    committed_reduction_vars = {v for v in committed_splits if v not in coord_vars}
    if committed_reduction_vars:
        reduction_dims = [v for v in reduction_dims if v in committed_reduction_vars]

    # Drop blocked dims before the greedy distributor commits them. Coordinate
    # masking only blocks reduction dims; strided conv also blocks output dims.
    output_dims = [v for v in output_dims if v not in blocked]
    reduction_dims = [v for v in reduction_dims if v not in blocked]

    # Pass max_cores, not remaining_cores: multi_dim_iteration_space_split
    # accounts for committed_splits in its first pass, consuming those cores
    # itself before distributing the rest by priority.
    splits = multi_dim_iteration_space_split(
        it_space_adjusted,
        max_cores,
        output_dims,
        reduction_dims,
        committed_splits,
        allowed_splits,
    )
    return splits, output_dims, reduction_dims


def _pool_batch_first_planner(
    op: ComputedBuffer,
    splits: dict[Symbol, int],
    output_dims: list[Symbol],
    reduction_dims: list[Symbol],
    it_space_adjusted: dict[Symbol, Expr],
    committed_splits: dict[Symbol, int],
    max_cores: int,
    allowed_splits: dict[Symbol, frozenset[int]],
) -> tuple[dict[Symbol, int], list[Symbol]]:
    """Override the default split for a pool to split the batch first.

    A pool keeps several images per core when the largest-dim-first policy
    spends the cores on output rows first; the backend scheduler then cannot
    fit its initial chunk in LX (8x64x128x128 k8 s8: i 16 x mb 2 leaves 4
    images per core and fails, mb 8 x i 4 compiles and is exact).

    Returns ``(splits, output_dims)`` unchanged for non-pools, a batch of 1, a
    batch that is already the first priority, or a batch-first split that would
    use fewer cores than the default. Modeled on _cost_model_matmul_planner:
    _default_split stays free of op-specific rules.

    Blocked dims need no separate argument: ``output_dims`` and
    ``reduction_dims`` are the lists _default_split returns, which it has
    already filtered against ``blocked``, so the planner only reorders dims that
    may be split.  A blocked batch is absent from ``output_dims``, and
    _pool_batch_var then returns None (no reorder).  ``committed_splits`` and
    ``allowed_splits`` are passed through unchanged, so span floors and split
    domains (e.g. padded_pool_spatial_blocked_vars) still hold.
    """
    batch = _pool_batch_var(op, output_dims, it_space_adjusted)
    if batch is None or output_dims[0] is batch:
        return splits, output_dims
    batch_first = [batch] + [v for v in output_dims if v is not batch]
    alt_splits = multi_dim_iteration_space_split(
        it_space_adjusted,
        max_cores,
        batch_first,
        reduction_dims,
        committed_splits,
        allowed_splits,
    )
    if math.prod(alt_splits.values()) < math.prod(splits.values()):
        return splits, output_dims
    return alt_splits, batch_first


def _pool_batch_var(
    op: ComputedBuffer,
    output_dims: list[Symbol],
    it_space: dict[Symbol, Expr],
) -> Symbol | None:
    """The batch loop var of a pool reduction, or None.

    A pool's ranges are ``[N, C, H_out, W_out]`` (see ``_lower_pool2d``), so the
    batch is the first var of the output write -- the same positional reading
    ``conv_spatial_blocked_vars`` uses for the spatial dims.  A size-1 batch
    has no var, so the first var must also match ``N`` in size.
    """
    data = getattr(op, "data", None)
    if not isinstance(data, Reduction) or data.reduction_type not in POOL_OPS:
        return None
    writes = list(op_read_writes(op).writes)
    if len(writes) != 1 or not isinstance(writes[0], MemoryDep):
        return None
    write_vars = list(writes[0].ranges)
    if not write_vars:
        return None
    first = write_vars[0]
    if first not in output_dims:
        return None
    try:
        # A dynamic batch may not concretize; keep the default split then (the
        # removed wrong-batch guard handled the same call the same way).
        n_batch = int(concretize_expr(data.ranges[0]))
        first_size = int(concretize_expr(it_space[first]))
    except (TypeError, ValueError):
        return None
    if n_batch <= 1 or first_size != n_batch:
        return None
    return first


def work_distribution_pass(
    op: ComputedBuffer,
    args: list[SchedNodeArg],
    max_cores: int,
) -> None:
    """Optional per-op pass: distribute remaining cores to maximize parallelism.

    Starts from the op's span floors, then fills remaining cores by priority.
    """
    oi_space = make_op_iteration_space(op, args)

    constraint_ctx = WorkDivConstraintContext.from_op_iteration_space(
        op, oi_space, committed_splits={}
    )
    constraint_result = collect_work_division_constraints(constraint_ctx)
    blocked = constraint_result.blocked
    allowed_splits = constraint_result.allowed_splits
    # Also checks the floors against the constraints.
    committed_splits = {
        s: v
        for s, v in _compute_span_floors(constraint_ctx, constraint_result).items()
        if v > 1
    }

    # A shard plan (sharded_hbm.plan_sharded_hbm) is a correctness constraint,
    # not a preference, so it applies even when hints are ignored.
    shard_splits = getattr(op, "shard_pinned_splits", None)
    if shard_splits:
        if not config.ignore_work_division_hints and has_work_div_hint(op):
            # The shard plan wins over a user work_div hint by design; say so
            # instead of dropping the hint silently.
            logger.info(
                "work_distribution(shard-plan) %s: shard plan %s overrides the "
                "work_div hint (the split must follow the shards)",
                op.get_name(),
                shard_splits,
            )
        if math.prod(shard_splits.values()) == max_cores:
            # Group size 1: the pin exhausts the cores; commit it whole.
            user_splits = _apply_user_hint(
                op,
                shard_splits,
                oi_space.it_space_adjusted,
                oi_space.output_td,
                max_cores,
                blocked,
                allowed_splits,
                min_splits=committed_splits,
            )
            _commit_user_splits(op, user_splits)

            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    f"work_distribution(user-hint) work_division {op.get_name()}: "
                    f"cores={math.prod(user_splits.values())}, "
                    f"iteration_space={oi_space.it_space}, "
                    f"it_space_adjusted={oi_space.it_space_adjusted}, "
                    f"min_splits={committed_splits}, user_splits={user_splits}"
                )
            raise_if_per_core_overflow(
                oi_space.tensor_deps,
                oi_space.it_space,
                user_splits,
                op.get_name(),
            )
            return
        # A subcore group (#7159): the pin no longer exhausts the cores.
        # Commit it as a floor whose pinned value is the dim's only legal
        # split (invariant 1: the shard dim splits exactly num_shards ways),
        # then fall through to the default distributor, which fills the
        # remaining cores on the other dims -- the group's within-shard work
        # partition (invariant 2: the fill is a legal division, so the
        # writes stay disjoint). The codegen guard
        # (sharded_hbm.verify_non_unified_split) re-checks both invariants
        # on the committed division and fails closed if the fill could not
        # use every core exactly once.
        for s, v in shard_splits.items():
            if v > 1 and s in blocked:
                raise Unsupported(
                    f"work_distribution(shard-plan) {op.get_name()}: shard plan "
                    f"pins blocked dim {s}"
                )
            if v < committed_splits.get(s, 1):
                raise Unsupported(
                    f"work_distribution(shard-plan) {op.get_name()}: shard plan "
                    f"split {v} for dim {s} is below the memory-span floor "
                    f"{committed_splits.get(s)}"
                )
            allowed_splits[s] = frozenset({v})
        # The group's within-shard split must land on the shard-local
        # layout's outermost dim only (contiguous chunks; see
        # sharded_hbm.verify_non_unified_split), so the fill may divide
        # that dim and no other.
        within_dim = getattr(op, "shard_within_dim", None)
        for s in oi_space.it_space_adjusted:
            if s not in shard_splits and s != within_dim:
                allowed_splits[s] = frozenset({1})
        committed_splits.update(shard_splits)
    elif not config.ignore_work_division_hints:
        hint_splits = _resolve_work_div_hint(op, oi_space.it_space_adjusted)
        if hint_splits is not None:
            user_splits = _apply_user_hint(
                op,
                hint_splits,
                oi_space.it_space_adjusted,
                oi_space.output_td,
                max_cores,
                blocked,
                allowed_splits,
                min_splits=committed_splits,
            )
            _commit_user_splits(op, user_splits)

            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    f"work_distribution(user-hint) work_division {op.get_name()}: "
                    f"cores={math.prod(user_splits.values())}, "
                    f"iteration_space={oi_space.it_space}, "
                    f"it_space_adjusted={oi_space.it_space_adjusted}, "
                    f"min_splits={committed_splits}, user_splits={user_splits}"
                )
            raise_if_per_core_overflow(
                oi_space.tensor_deps,
                oi_space.it_space,
                user_splits,
                op.get_name(),
            )
            return

    splits, output_dims, reduction_dims = _default_split(
        op,
        oi_space.it_space_adjusted,
        oi_space.output_td,
        committed_splits,
        max_cores,
        blocked,
        allowed_splits,
    )
    splits, output_dims = _pool_batch_first_planner(
        op,
        splits,
        output_dims,
        reduction_dims,
        oi_space.it_space_adjusted,
        committed_splits,
        max_cores,
        allowed_splits,
    )

    apply_splits(op, op_core_division(op, splits))

    if logger.isEnabledFor(logging.DEBUG) and math.prod(splits.values()) > 1:
        logger.debug(
            f"work_distribution work_division {op.get_name()}: cores={math.prod(splits.values())}, "
            f"iteration_space={oi_space.it_space}, it_space_adjusted={oi_space.it_space_adjusted}, "
            f"priorities={output_dims + reduction_dims}, min_splits={committed_splits}"
        )

    raise_if_per_core_overflow(
        oi_space.tensor_deps,
        oi_space.it_space,
        splits,
        op.get_name(),
    )


def _minmax(sympy_fn, builtin_fn, args, kwargs):
    """Shared body of :func:`max` / :func:`min`.

    Accepts both the variadic (``max(a, b)``) and single-iterable
    (``max([a, b])``) forms. Dispatches to ``sympy_fn`` when any value is a
    sympy expression and no ``key`` is given (``sympy.Max`` has no ``key``);
    otherwise defers to ``builtin_fn``, which also handles ``default``.

    A single iterable is materialized once and that list is what both branches
    see: a generator yields its items only once, so passing the original
    argument on after scanning it would hand the builtin an empty iterable."""
    if len(args) == 1:
        values = list(args[0])
        args = (values,)
    else:
        values = args
    if "key" not in kwargs and any(isinstance(a, sympy.Basic) for a in values):
        return sympy_fn(*values)
    return builtin_fn(*args, **kwargs)


def max(*args, **kwargs):
    """``max``, but symbolic-aware: dispatches to ``sympy.Max`` when an arg is
    a sympy expression (whose truth-valued comparisons the builtin can't
    resolve), otherwise defers to the builtin -- including its ``key``/
    ``default`` kwargs. Both ``max(a, b)`` and ``max([a, b])`` are supported."""
    return _minmax(sympy.Max, builtins.max, args, kwargs)


def min(*args, **kwargs):
    """``min`` counterpart of :func:`max`; see its docstring."""
    return _minmax(sympy.Min, builtins.min, args, kwargs)


def log2(arg):
    """``log2`` counterpart of :func:`max`; see its docstring."""
    if isinstance(arg, sympy.Basic):
        if isinstance(arg, sympy.Rational):
            return sympy.log(arg.n(), 2.0)
        else:
            return sympy.log(arg, 2.0)
    return math.log2(arg)


def piecewise(*args):
    """``piecewise``, symbolic-aware, mirroring the :func:`sympy.Piecewise`
    API: each argument is an ``(expr, cond)`` pair, evaluated in order.
    Arms whose condition is already false are dropped, and a condition that is
    already true ends the list, so a decided condition selects its value
    without building a sympy node. Dispatches to ``sympy.Piecewise`` when a
    remaining condition is symbolic, otherwise returns the evaluated value. The
    last ``cond`` must be a catch-all (e.g. ``True``) so the non-symbolic loop
    always returns."""
    kept = []
    for value, cond in args:
        if cond is False or cond is sympy.false:
            continue
        if cond is True or cond is sympy.true:
            if not kept:
                return value
            kept.append((value, True))
            break
        kept.append((value, cond))

    if any(isinstance(cond, sympy.Basic) for _expr, cond in kept):
        return sympy.Piecewise(*kept)
    for expr, cond in kept:
        if cond:
            return expr
    raise ValueError("piecewise(...) requires a catch-all True branch")


def isinf(value) -> bool:
    """``math.isinf``, symbolic-aware: ``True`` for a float infinity
    or a sympy expression sympy can *decide* is infinite (``oo``, ``zoo``),
    ``False`` for a finite value or an expression whose finiteness is
    undecidable (``is_infinite`` is ``None``, e.g. a cost over symbolic splits)."""
    if isinstance(value, sympy.Basic):
        return value.is_infinite is True
    return math.isinf(value)


_PT_ROWS = 8  # PT block rows per corelet

# Constants shared by the execution estimate and standalone split ranking.
# Additive ranking preferences below are not whole-program operation latencies.
_TARGET_PT_PASSES = 5  # per-core M that keeps the PT pipeline full = this * _PT_ROWS
_TARGET_M_TIE_PASSES = 4  # enough M lanes to keep the stationary weights fed
_PT_EFFICIENCY_EXPONENT = 0.25
_M_MIN = _PT_ROWS // 2  # below half a PT pass an m-split buys nothing
_PEAK_MACS_US_CORE = (98.304e12 / 2 / 32) / 1e6  # DL16 peak / 32 cores, MACs/us/core
_HBM_BW_GBS = 204.8  # LPDDR5 aggregate peak bandwidth
_DTYPE_BYTES = 2  # fp16
_STICK_BYTES = 128  # fixed HW stick size in bytes for every DataFormats
_PSUM_PER_CORE_ELEM_US = 1.0e-3
_BMM_PSUM_PER_CORE_ELEM_US = 1.0e-4
_COHORT_LIMIT = 8  # cores sharing a broadcast before it contends for bandwidth
_COHORT_PENALTY_EXPONENT = 0.75
_M_LANE_UNDERUSE_PENALTY_US = 10.0  # tie-break when too few M lanes are used
_M_TILE_UNDERFILL_TARGET = 16  # rows/core below this pay PT startup overhead
_M_TILE_UNDERFILL_PENALTY_US = 30.0
_TARGET_N_TILE_ELEMS = 512  # per-core N wider than this loses schedule efficiency
_WIDE_N_TILE_PENALTY_US = 25.0  # per log2 step over _TARGET_N_TILE_ELEMS
_CORE_UNDERUSE_PENALTY_US = (
    150.0  # soft replacement for the old hard full-core fallback
)
_BMM_BATCH_SPLIT_PENALTY_US = 10.0  # true-BMM batch split cost per log2 step
_LARGE_M_TILE_SHAPE_PENALTY_US = 20.0
_SHARED_DOWN_N_SPLIT_PENALTY_US = 10.0
_SHARED_NARROW_OUTPUT_REF = _TARGET_N_TILE_ELEMS * _COHORT_LIMIT
_SHARED_N_TILE_TARGET = _TARGET_N_TILE_ELEMS // 4

# Weight delivery for small-M decode projections (a shared 2D weight streamed once,
# 2 <= M <= 32 rows). Fitted to the 2026-09-30 split sweep, 361 splits of the four
# granite-3.3-8b projections at M = 8/16/32 (tests/inductor/decode_matmul_sweep.py):
#   BW(cores, m, k) = min(_DECODE_CAP_GBPS[m, k], (cores / m) * _DECODE_SLICE_GBPS[m])
# ``m`` cores splitting M share one slice of the weight; the cores / m = n * k
# distinct slices stream in parallel, each at the rate its sharing degree reaches.
# Unshared (m = 1) that is ~5.4 GB/s per reading core, so 16 cores get ~86 GB/s;
# shared by 4 a slice reaches ~33 GB/s. The cap is the bus once the slices saturate
# it, lower where many cores (m * k) read the same weight columns. Held out one
# projection at a time, the fit ranks every held-out split within 4.2% of the best.
# M = 1 keeps the partitioned-read model it was measured with (#4880). m = 16 / 32
# caps are never binding in the sweep and are neutral.
_DECODE_MAX_ROWS = 32
_DECODE_SLICE_GBPS = {1: 5.4, 2: 18.4, 4: 33.0, 8: 42.9, 16: 40.1, 32: 41.6}
_DECODE_CAP_GBPS = {
    (1, 1): 142.0, (1, 2): 142.0, (1, 4): 140.0, (1, 8): 140.0,
    (2, 1): 144.0, (2, 2): 146.0, (2, 4): 143.0, (2, 8): 136.0,
    (4, 1): 152.0, (4, 2): 147.0, (4, 4): 140.0, (4, 8): 128.0,
    (8, 1): 135.0, (8, 2): 120.0, (8, 4): 103.0,
}  # fmt: skip
_DECODE_NEUTRAL_CAP_GBPS = 140.0


def _decode_table_key(split: int) -> int:
    """The measured table row for a split: the largest power of two not above it."""
    return 1 << max(0, int(split).bit_length() - 1)


def _in_decode_delivery_scope(
    B, M, shared_weight, operand_bytes: float = _DTYPE_BYTES
) -> bool:
    """Whether ``_decode_weight_delivery_us`` was measured for this matmul: a shared
    fp16 weight (the sweep had no other operand width) reused over 2..32 rows."""
    return (
        shared_weight
        and operand_bytes == _DTYPE_BYTES
        and not isinstance(M, sympy.Basic)
        and 1 < M <= _DECODE_MAX_ROWS
        and B == 1
    )


def _decode_weight_delivery_gbps(cores: int, m: int, k: int) -> float:
    """Effective bandwidth of a decode weight stream; see ``_DECODE_SLICE_GBPS``."""
    mk = min(_decode_table_key(m), max(_DECODE_SLICE_GBPS))
    kk = _decode_table_key(k)
    cap = _DECODE_CAP_GBPS.get((mk, min(kk, 8)), _DECODE_NEUTRAL_CAP_GBPS)
    return min(cap, cores / m * _DECODE_SLICE_GBPS[mk])


def _decode_weight_delivery_us(
    weight_bytes: float, cores: int, m: int, k: int
) -> float:
    """Microseconds to stream a decode projection's shared weight under a split."""
    return weight_bytes / (_decode_weight_delivery_gbps(cores, m, k) * 1000)


def _matmul_multicast_penalty(consumers):
    """Existing bandwidth derate for cores sharing one operand load.

    Symbolic degrees are integer products bounded by the configured core
    budget. Tabulate that finite domain: fractional symbolic powers cannot
    be passed directly to CP-SAT. Numeric callers use the same formula.
    """
    if isinstance(consumers, sympy.Basic) and consumers.free_symbols:
        return sympy.Piecewise(
            *(
                (
                    (degree / _COHORT_LIMIT) ** _COHORT_PENALTY_EXPONENT,
                    sympy.Eq(consumers, degree),
                )
                for degree in range(_COHORT_LIMIT + 1, config.sencores + 1)
            ),
            (1.0, True),
        )
    return max(1.0, (consumers / _COHORT_LIMIT) ** _COHORT_PENALTY_EXPONENT)


def _matmul_hbm_us(
    b_axis: tuple[int, int],
    m_axis: tuple[int, int],
    n_axis: tuple[int, int],
    k_axis: tuple[int, int],
    shared_weight: bool,
    operand_bytes: float = _DTYPE_BYTES,
    output_bytes: float = _DTYPE_BYTES,
) -> float:
    """HBM term of ``_matmul_execution_cost``.

    A small-M decode projection streams its shared weight at the measured
    ``_decode_weight_delivery_us`` rate; its activation and output move at the
    peak. Otherwise every input operand is broadcast to the cohort of cores
    splitting the orthogonal dim, and past _COHORT_LIMIT the broadcasts contend
    for the shared link, so effective bandwidth falls off with cohort size.
    """
    (B, b), (M, m), (N, n), (K, k) = b_axis, m_axis, n_axis, k_axis
    if _in_decode_delivery_scope(B, M, shared_weight, operand_bytes):
        io_bytes = M * K * operand_bytes + M * N * output_bytes
        return io_bytes / (_HBM_BW_GBS * 1000) + _decode_weight_delivery_us(
            K * N * operand_bytes, b * m * n * k, m, k
        )
    weight_batches = 1 if shared_weight else B
    bytes_total = (
        B * M * K + weight_batches * K * N
    ) * operand_bytes + B * M * N * output_bytes
    fanout_split = max(m, n) if shared_weight else n
    cohort_penalty = _matmul_multicast_penalty(fanout_split)
    return bytes_total / (_HBM_BW_GBS * 1000) * cohort_penalty


def _matmul_execution_cost(
    b_axis: tuple[int, int],
    m_axis: tuple[int, int],
    n_axis: tuple[int, int],
    k_axis: tuple[int, int],
    max_cores: int,
    shared_weight: bool = False,
    include_hbm: bool = True,
    operand_bytes: float = _DTYPE_BYTES,
    output_bytes: float = _DTYPE_BYTES,
) -> float:
    """Estimated kernel time in microseconds for ``[B,M,K]@[B,K,N]`` run with
    the given core split. Each axis is a ``(size, split)`` pair so a dim's size
    cannot be paired with another dim's split. Lower is better; inf if infeasible.

    ``include_hbm=False`` drops the operand/output HBM-traffic term for a caller
    that charges that traffic itself (``cost_model._matmul_ns_upstream``, whose
    bundle memory term counts the same bytes and knows about LX residency). The
    sharing penalty drops out of this function with that term. ``predict_ops``
    charges shared-input delivery separately, using each operand's consumers.

    Array underfill remains an efficiency factor on computation. Standalone
    split-ranking preferences belong to ``_matmul_split_cost``, not this estimate.

    ``operand_bytes``/``output_bytes`` are bytes-per-element, derived by the
    caller from the real tensors' own ``elems_per_stick()``. Default to
    ``_DTYPE_BYTES`` (fp16) when unset (issue #4465).
    """
    (B, b), (M, m), (N, n), (K, k) = b_axis, m_axis, n_axis, k_axis
    cores_used = b * m * n * k
    # Symbolic splits rely on the caller's enumerated candidate menu to enforce
    # the core budget; a symbolic expression cannot take this Python branch.
    if cores_used == 0 or (isinstance(cores_used, int) and cores_used > max_cores):
        return math.inf

    num_elems = B * M * N * K
    # Compute: per-core MACs over peak, derated when the per-core M tile is too
    # short to fill the PT pipeline. The PT array streams M in passes of
    # _PT_ROWS; below _TARGET_PT_PASSES passes its startup/drain overhead is
    # amortised over too little work, and that overhead grows sub-linearly.
    m_t = M // m if m else 1
    pt_eff_inv = piecewise(
        (1, m_t >= _PT_ROWS * _TARGET_PT_PASSES),
        (_TARGET_PT_PASSES**_PT_EFFICIENCY_EXPONENT, m_t <= _PT_ROWS),
        (
            ((_TARGET_PT_PASSES * _PT_ROWS) / m_t) ** _PT_EFFICIENCY_EXPONENT,
            True,
        ),
    )
    # The peak includes both corelets. DXP's doCoreletSplitSdsc leaves an op
    # requiring cross-core reduction on one corelet, so a K-split has half
    # that compute throughput. This is separate from moving the partial sums.
    # Keep the existing unsplit estimate; small/unaligned output tiles may
    # also prevent the backend from using both corelets.
    compute_us = pt_eff_inv * (num_elems / cores_used) / _PEAK_MACS_US_CORE
    compute_us = piecewise((2 * compute_us, k > 1), (compute_us, True))

    hbm_us = (
        _matmul_hbm_us(
            b_axis, m_axis, n_axis, k_axis, shared_weight, operand_bytes, output_bytes
        )
        if include_hbm
        else 0.0
    )

    # PSUM: a K-split spreads the reduction over k cores, costing (k-1)
    # partial-sum hops. Charge each core's output tile rather than the whole
    # output, so useful K-splits are not over-penalized.
    psum_coeff = _PSUM_PER_CORE_ELEM_US if shared_weight else _BMM_PSUM_PER_CORE_ELEM_US
    output_elems_per_core = (B * M * N) / (b * m * n)
    psum_us = max(0, k - 1) * output_elems_per_core * psum_coeff

    return compute_us + hbm_us + psum_us


def _matmul_split_cost(
    b_axis: tuple[int, int],
    m_axis: tuple[int, int],
    n_axis: tuple[int, int],
    k_axis: tuple[int, int],
    max_cores: int,
    shared_weight: bool = False,
    include_hbm: bool = True,
    operand_bytes: float = _DTYPE_BYTES,
    output_bytes: float = _DTYPE_BYTES,
) -> float:
    """Standalone split-ranking score: execution estimate plus preferences.

    The additive preferences preserve this chooser's existing behavior. They
    are not operation latencies for a whole-program optimizer to sum.

    ``operand_bytes``/``output_bytes`` pass straight through to
    ``_matmul_execution_cost`` (issue #4465).
    """
    execution_us = _matmul_execution_cost(
        b_axis,
        m_axis,
        n_axis,
        k_axis,
        max_cores,
        shared_weight,
        include_hbm,
        operand_bytes,
        output_bytes,
    )
    if isinf(execution_us):
        return execution_us
    (_, b), (M, m), (N, n), (K, k) = b_axis, m_axis, n_axis, k_axis
    cores_used = b * m * n * k
    m_t = M // m if m else 1

    # Tie-break: among compute-equivalent splits prefer exposing enough M lanes
    # to stream work over the stationary weight tile. The execution estimate handles
    # the opposite case where an M split makes each per-core tile too short.
    target_m = max(
        _M_MIN,
        min(max_cores // 2, max(1, M // (_TARGET_M_TIE_PASSES * _PT_ROWS))),
    )
    m_lane_underuse_us = max(0.0, log2(target_m / m)) * _M_LANE_UNDERUSE_PENALTY_US
    # In decode scope the measured weight delivery already charges short per-core M
    # tiles (a slice shared by many cores streams slower); this proxy would count it
    # twice and, on the 2026-09-30 sweep, push o_proj / qkv 5-7% off their best split.
    m_tile_underfill_us = (
        0.0
        if _in_decode_delivery_scope(b_axis[0], M, shared_weight, operand_bytes)
        else max(0.0, log2(_M_TILE_UNDERFILL_TARGET / max(1, m_t)))
        * _M_TILE_UNDERFILL_PENALTY_US
    )

    # Very wide output tiles lose schedule efficiency in the generated kernel.
    # Charge only the over-wide side so short-M and small/moderate-N choices
    # are not pulled away from PT-friendly M tiles.
    n_t = N // n if n else N
    wide_n_us = (
        max(0.0, log2(max(1, n_t) / _TARGET_N_TILE_ELEMS)) * _WIDE_N_TILE_PENALTY_US
    )

    # Once M is large enough to feed the PT, prefer tile shapes that avoid
    # unnecessary layout/fusion fallout. For true BMMs this means avoiding
    # splitting a tiny output dimension when the reduction dimension is much
    # larger (value-matmul geometry: K >> N). For shared-weight projections this
    # means avoiding very wide per-core N tiles when the whole projection is
    # narrow enough that more N lanes are available. Both effects are expressed
    # as ratios rather than op names or workload-specific shapes.
    filled_m_tile_factor = piecewise((1, m_t >= _M_TILE_UNDERFILL_TARGET), (0, True))
    true_bmm_value_split_us = (
        0.0
        if shared_weight
        else filled_m_tile_factor
        * max(0.0, log2(max(1, K) / max(1, N)))
        * log2(n)
        * _LARGE_M_TILE_SHAPE_PENALTY_US
    )
    shared_narrow_tile_us = (
        0.0
        if not shared_weight
        else filled_m_tile_factor
        * max(0.0, log2(_SHARED_NARROW_OUTPUT_REF / max(1, N)))
        * max(0.0, log2(max(1, n_t) / _SHARED_N_TILE_TARGET))
        * (_LARGE_M_TILE_SHAPE_PENALTY_US / 4)
    )
    shared_down_n_split_us = (
        0.0
        if not shared_weight
        else max(0.0, log2(max(1, K) / max(1, N)))
        * log2(n)
        * _SHARED_DOWN_N_SPLIT_PENALTY_US
    )
    large_m_tile_shape_us = (
        true_bmm_value_split_us + shared_narrow_tile_us + shared_down_n_split_us
    )

    # Prefer using the full core budget, but keep this soft so measured-good
    # lower-core candidates can still win.
    core_underuse_us = (
        max(0.0, log2(max_cores / cores_used)) * _CORE_UNDERUSE_PENALTY_US
    )

    # True BMMs often need batch parallelism to avoid tiny-M underfill. Charge a
    # small additive split overhead instead of multiplying the whole estimate.
    batch_split_us = 0.0 if shared_weight else log2(b) * _BMM_BATCH_SPLIT_PENALTY_US

    return (
        execution_us
        + m_lane_underuse_us
        + m_tile_underfill_us
        + wide_n_us
        + large_m_tile_shape_us
        + core_underuse_us
        + batch_split_us
    )


def _single_input_row_dims(
    row_dims: list[Symbol],
    input_tds: list[TensorDep],
) -> list[Symbol]:
    def _appears_in_one_input(dim: Symbol) -> bool:
        hits = sum(
            dim in {v for e in td.device_coords for v in e.free_symbols}
            for td in input_tds
        )
        return hits == 1

    return [d for d in row_dims if _appears_in_one_input(d)]


def _pick_innermost_output_dim(
    dims: list[Symbol],
    output_index: Expr,
) -> Symbol | None:
    """Pick the row dim nearest the output's contiguous/stick dimension.

    Shared 2D weights are represented as broadcast views. Their stride-0 batch
    dimensions disappear from device coordinates, so both batch dims and the
    true M dim can look like "LHS-only" row dims. In the output's flat host
    index, the true M dim is the innermost row dimension: it has the smallest
    non-zero coefficient, while batch dims have coefficients multiplied by M
    and/or outer batch extents.
    """

    candidates: list[tuple[int, Symbol]] = []
    for dim in dims:
        coeff = output_index.coeff(dim)
        if coeff == 0:
            continue
        candidates.append((abs(concretize_expr(coeff)), dim))
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])[1]


def _cost_model_matmul_planner(
    op: ComputedBuffer,
    splits: dict[Symbol, int],
    it_space_adjusted: dict[Symbol, Expr],
    output_td: TensorDep,
    stick_vars: dict[Symbol, int],
    committed_splits: dict[Symbol, int],
    max_cores: int,
    input_tds: list[TensorDep],
    blocked: set[Symbol],
    allowed_splits: dict[Symbol, frozenset[int]],
) -> dict[Symbol, int]:
    """Override the default split for a matmul / bmm with the lowest-cost
    feasible (b, m, n, k) per _matmul_split_cost.

    Returns ``splits`` unchanged for anything this planner does not model:
    non-matmuls, ops whose span floors already require a split, multi-K
    matmuls, or a chosen split that would use fewer cores than the default.
    """
    if not isinstance(op.data, Reduction):
        return splits
    if op.data.reduction_type not in (BATCH_MATMUL_OP, BATCH_MATMUL_FP8_OP):
        return splits
    if committed_splits:
        return splits

    # Classify the output coord dims: the stickified one is N, the rest index
    # rows. Of those row dims, M is the one appearing in a single input (the
    # LHS); batch dims appear in both.
    output_coord_vars = {
        v
        for e in output_td.device_coords[:-1]
        for v in e.free_symbols
        if isinstance(v, Symbol)
    }
    ordered_output_coord_vars = [d for d in it_space_adjusted if d in output_coord_vars]
    n_dims = [d for d in ordered_output_coord_vars if d in stick_vars]
    row_dims = [d for d in ordered_output_coord_vars if d not in stick_vars]
    if len(n_dims) != 1 or not row_dims:
        return splits
    n_dim = n_dims[0]

    m_candidates = _single_input_row_dims(row_dims, input_tds)
    rhs_loaded_once = False
    if len(m_candidates) == 1:
        m_dim = m_candidates[0]
    elif len(m_candidates) > 1:
        m_dim = _pick_innermost_output_dim(m_candidates, output_td.dep.index)
        if m_dim is None:
            return splits
        rhs_loaded_once = True
    else:
        return splits
    batch_dims = [d for d in row_dims if d != m_dim]
    # Folded projection matmuls have no batch dims left by this stage, but the
    # RHS is still an unbatched weight that is loaded once. Treat them like the
    # broadcast/shared-weight path for cost purposes while keeping true BMMs
    # where RHS depends on batch dims on the non-shared path.
    if not batch_dims:
        rhs_loaded_once = True

    # K is the lone reduction dim (anything else this planner does not model).
    reduction = [d for d in it_space_adjusted if d not in output_coord_vars]
    if len(reduction) != 1:
        return splits
    k_dim = reduction[0]

    # The iteration space measures N and K in sticks; the cost model wants real
    # elements so its byte and MAC counts are physical. BATCH_MATMUL_FP8_OP's
    # output is FP16 (64 elems/stick) while N/K count FP8 sticks (128), so
    # source elems_per_stick from the QFP8WT weight input instead (issue #4466).
    if op.data.reduction_type == BATCH_MATMUL_FP8_OP:
        fp8_weight_td = next(
            td
            for td in input_tds
            if td.layout.device_layout.element_arrangement == ElementArrangement.QFP8WT
        )
        fp8_device_dtype = fp8_weight_td.layout.device_layout.device_dtype
        elems_per_stick = fp8_device_dtype.elems_per_stick()
    else:
        elems_per_stick = output_td.layout.device_layout.device_dtype.elems_per_stick()
    M_e = concretize_expr(it_space_adjusted[m_dim])
    n_sticks = concretize_expr(it_space_adjusted[n_dim])
    k_sticks = concretize_expr(it_space_adjusted[k_dim])
    N_e = n_sticks * elems_per_stick
    K_e = k_sticks * elems_per_stick

    batch_sizes = [concretize_expr(it_space_adjusted[bd]) for bd in batch_dims]
    B_total = math.prod(batch_sizes)

    def factors(dim: Symbol, size: int) -> list[int]:
        return (
            [1] if dim in blocked else _legal_split_factors(dim, size, allowed_splits)
        )

    b_combos = (
        list(
            itertools.product(
                *(factors(dim, size) for dim, size in zip(batch_dims, batch_sizes))
            )
        )
        if batch_dims
        else [()]
    )
    m_divs = factors(m_dim, M_e)
    n_divs = factors(n_dim, n_sticks)
    k_divs = factors(k_dim, k_sticks)

    # Bytes-per-element for the HBM term, derived from the real operand/output
    # tensors via elems_per_stick() and the fixed 128-byte HW stick size,
    # rather than assumed as one flat constant (issue #4465).
    operand_bytes = (
        _STICK_BYTES / input_tds[0].layout.device_layout.device_dtype.elems_per_stick()
    )
    output_bytes = (
        _STICK_BYTES / output_td.layout.device_layout.device_dtype.elems_per_stick()
    )

    best = None
    best_cost = math.inf
    for b_combo in b_combos:
        b_prod = math.prod(b_combo)
        for mm in m_divs:
            for nn in n_divs:
                for kk in k_divs:
                    if b_prod * mm * nn * kk > max_cores:
                        continue
                    c = _matmul_split_cost(
                        (B_total, b_prod),
                        (M_e, mm),
                        (N_e, nn),
                        (K_e, kk),
                        max_cores,
                        shared_weight=rhs_loaded_once,
                        operand_bytes=operand_bytes,
                        output_bytes=output_bytes,
                    )
                    if c < best_cost:
                        best_cost = c
                        best = (b_combo, mm, nn, kk)

    if best is None:
        return splits

    b_combo, m_s, n_s, k_s = best
    new_splits = dict(splits)
    for bd, bs in zip(batch_dims, b_combo):
        new_splits[bd] = bs
    new_splits[m_dim] = m_s
    new_splits[n_dim] = n_s
    new_splits[k_dim] = k_s

    # Never trade down to fewer cores than the default distributor already found.
    if math.prod(new_splits.values()) < math.prod(splits.values()):
        if not has_qfp8wt_tensor(input_tds + [output_td]):
            return splits
        # For QFP8WT, force k_dim = 1 regardless of core count.
        # n_dim is left as the cost model's chosen n_s; any legal divisor of
        # n_sticks is safe because N is always a multiple of 128 (one FP8
        # stick), so size = N // n_split = 128 * (n_sticks // n_split) is
        # always a multiple of 64 — satisfying the hardware alignment
        # requirement enforced at codegen time.
        new_splits[k_dim] = 1

    logger.debug(
        f"cost_model work_division {op.get_name()}: "
        f"b={b_combo} m={m_s} n={new_splits[n_dim]} k={new_splits[k_dim]} "
        f"rhs_loaded_once={rhs_loaded_once} "
        f"cost={best_cost:.1f}us "
        f"[B={B_total} M={M_e} K={K_e} N={N_e}]"
    )
    return new_splits


def divide_pointwise_op(
    op: ComputedBuffer,
    args: list[SchedNodeArg],
    max_cores: int,
    pass_fn: Callable,
) -> None:
    pass_fn(op, args, max_cores)


def divide_reduction_op(
    op: ComputedBuffer,
    args: list[SchedNodeArg],
    max_cores: int,
    pass_fn: Callable,
) -> None:
    pass_fn(op, args, max_cores)


def _validate_max_cores() -> int:
    max_cores = config.sencores
    if max_cores > 32 or max_cores < 1:
        raise Unsupported(f"invalid SENCORES value {max_cores}")
    return max_cores


def _iter_computed_buffers(operations: Iterable[Operation]):
    """Yield ComputedBuffer ops, handling FallbackKernel/ExternKernel dispatch."""
    for op in operations:
        if op.is_no_op():
            pass  # no-op: no work to divide
        elif isinstance(op, ComputedBuffer):
            layout = op.maybe_get_layout()
            if layout is None or layout.device.type != DEVICE_NAME:
                continue
            yield op
        elif isinstance(op, _CollectiveKernel):
            # Collectives run in spyre-comms; no work division.
            pass
        elif isinstance(op, FallbackKernel):
            # FallbackKernel either carries a single output itself or
            # produces trailing MultiOutputs (see
            # torch_spyre/_inductor/propagate_layouts.py). Work division is
            # not supported on either; the MultiOutputs are skipped in their
            # own branch below.
            pass
        elif isinstance(op, MultiOutput):
            pass  # skipped: see the FallbackKernel branch above
        elif isinstance(op, ExternKernel):
            if isinstance(
                op,
                (
                    SpyreConstantFallback,
                    SpyreEmptyFallback,
                    SpyreArangeFallback,
                    DeviceCopy,
                ),
            ):
                # Work division not supported on allocation/constant kernels, nor
                # on DeviceCopy.  A coordinate is materialized by the runtime
                # rather than by a kernel, so it has no iteration space to divide.
                pass
            else:
                logger.warning(f"unhandled node type {type(op)}")
        else:
            logger.warning(f"unhandled operation type {type(op)}")


def _apply_input_layout_overrides(
    op: ComputedBuffer, args: list[SchedNodeArg]
) -> list[SchedNodeArg]:
    """Apply per-op input layout overrides stored in op._input_layout_overrides.

    insert_post_mutation_restickify uses this to make work division treat an
    input buffer with an override layout instead of its committed layout.

    The same tag is also used by SpyreKernel.create_tensor_arg, so work
    division and codegen agree on the input layout.
    """
    return [
        SchedNodeArg(
            arg.dep,
            input_layout_for_operation(op, arg.dep.name, arg.layout),
        )
        for arg in args
    ]


def work_distribution(
    graph: GraphLowering,
    preassigned_ops: list[Operation] | None = None,
) -> None:
    """Pass 2: distribute remaining cores across ops to maximize parallelism.

    Ops in `preassigned_ops` were already divided by cost_model_matmul_division;
    they are left untouched so every op is divided by exactly one pass.
    """
    operations = flat_view(graph.operations)
    preassigned_ops = preassigned_ops or []
    max_cores = _validate_max_cores()
    for op in _iter_computed_buffers(operations):
        if op in preassigned_ops:
            continue
        _work_distribution_op(op, max_cores)


def _work_distribution_op(op: ComputedBuffer, max_cores: int) -> None:
    """Pass 2 for one op: commit its default split."""
    rw = op_read_writes(op)
    args = _apply_input_layout_overrides(op, get_mem_deps_from_rw(rw))
    if isinstance(op.data, (Pointwise, Scan)):
        divide_pointwise_op(op, args, max_cores, work_distribution_pass)
    elif isinstance(op.data, Reduction):
        divide_reduction_op(op, args, max_cores, work_distribution_pass)


def _cost_model_divide_op(op: ComputedBuffer, max_cores: int) -> bool:
    """Re-price one matmul's split with the analytic cost model.

    Runs before work_distribution, starting from the op's span floors.
    Computes the split work_distribution would pick, hands it to the cost
    model, and commits the cost model's choice when it differs — returning
    True so the caller excludes the op from work_distribution (every op is
    divided by exactly one pass).
    """
    if not isinstance(op.data, Reduction):
        return False
    if op.data.reduction_type not in (BATCH_MATMUL_OP, BATCH_MATMUL_FP8_OP):
        return False
    if not config.ignore_work_division_hints and has_work_div_hint(op):
        # User hints take ownership of the split decision; do not override them.
        return False
    if getattr(op, "shard_pinned_splits", None):
        # A shard plan (sharded_hbm.plan_sharded_hbm) is a correctness
        # constraint, not a preference: its pin must reach the codegen guard
        # (verify_non_unified_split) unchanged, so leave a pinned op to
        # work_distribution's shard-plan branch, which commits the pin.
        # Re-pricing the matmul here re-divides it on the cost model's own
        # axes instead (measured twice: a row-parallel mm with a two-stick
        # output re-divided to {mb: 4, in: 2}, and a column-parallel pin of
        # {out: 8} came back as {mb: 2, out: 4}; the guard rejected both).
        #
        # Only matmuls reach this branch (everything else returns early
        # above), but the same holds for every shard-pinned op the cost
        # model could ever see: the pin consumes the whole machine
        # (to_sharded requires num_shards == SENCORES; the guard requires
        # exactly num_shards on the shard dim alone), so no valid division
        # with extra splits exists to re-price -- re-pricing can only
        # produce a rejected plan.
        return False

    rw = op_read_writes(op)
    args = get_mem_deps_from_rw(rw)
    input_tds, output_td = collect_tensor_deps(op, args)
    all_tds = input_tds + [output_td]

    it_space = iteration_space_from_op(op)
    it_space = adjust_it_space_for_padding(it_space, input_tds, output_td)

    entry_vars = indirect_index_entry_syms(op)
    it_space_adjusted, stick_vars = adjust_it_space_for_sticks(
        it_space, all_tds, entry_vars=entry_vars
    )

    # The floors come from the op's own context: unlike the tensor deps above,
    # they see the input layout overrides.
    committed_splits = {s: v for s, v in span_floors(op).items() if v > 1}

    coord_vars = output_coord_vars(op, output_td)
    reduction_vars = [v for v in it_space_adjusted if v not in coord_vars]
    constraint_result = collect_work_division_constraints(
        WorkDivConstraintContext(
            op=op,
            it_space=it_space,
            it_space_adjusted=it_space_adjusted,
            output_td=output_td,
            input_tds=input_tds,
            stick_vars=stick_vars,
            reduction_vars=reduction_vars,
            committed_splits=committed_splits,
        )
    )
    blocked = constraint_result.blocked
    allowed_splits = constraint_result.allowed_splits
    default_splits, _, _ = _default_split(
        op,
        it_space_adjusted,
        output_td,
        committed_splits,
        max_cores,
        blocked,
        allowed_splits,
    )
    splits = _cost_model_matmul_planner(
        op,
        default_splits,
        it_space_adjusted,
        output_td,
        stick_vars,
        committed_splits,
        max_cores,
        input_tds,
        blocked,
        allowed_splits,
    )
    if splits == default_splits:
        return False

    apply_splits(op, op_core_division(op, splits))
    raise_if_per_core_overflow(all_tds, it_space, splits, op.get_name())

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            f"cost_model_matmul_division work_division {op.get_name()}: "
            f"cores={math.prod(splits.values())}, "
            f"iteration_space={it_space}, it_space_adjusted={it_space_adjusted}, "
            f"min_splits={committed_splits}"
        )
    return True


def cost_model_matmul_division(graph: GraphLowering) -> list[Operation]:
    """Pass 1: re-price matmul/bmm splits with the analytic hardware cost model.

    Runs before work_distribution. Returns the ops it
    re-split so passes.py can exclude them from work_distribution — every op is
    divided by exactly one pass.
    """
    operations = flat_view(graph.operations)
    max_cores = _validate_max_cores()
    cost_model_ops: list[Operation] = []
    for op in _iter_computed_buffers(operations):
        if _cost_model_divide_op(op, max_cores):
            cost_model_ops.append(op)
    return cost_model_ops


# The ops ``defer_work_division`` left undivided, by name. Stored on the
# GraphLowering, so it lives exactly as long as one compile.
_DEFERRED_WORK_DIVISION = "_spyre_deferred_work_division"


def defer_work_division(graph: GraphLowering) -> None:
    """Leave Pass 2 and Pass 3 to the joint LX planning solve.

    The co-optimizing solve re-chooses the split of every op it can enumerate,
    so a split these passes commit up front is overwritten. Record the ops they
    would have divided instead. The allocator divides one on demand when it pins
    the op to that split (:func:`divide_deferred_op`), counts the solve's commit
    as the op's division, and divides whatever the solve leaves
    (:func:`divide_deferred_ops`), so every op ends with the split it had when
    the passes ran up front. Span floors are unaffected: each division
    computes them from the op (:func:`span_floors`).
    """
    setattr(
        graph,
        _DEFERRED_WORK_DIVISION,
        {
            op.get_name()
            for op in _iter_computed_buffers(all_ops(graph.operations))
            if isinstance(op.data, (Pointwise, Scan, Reduction))
        },
    )


def deferred_work_division(graph: GraphLowering) -> set[str]:
    """Names of the ops whose deferred division is still undecided.

    Empty when nothing was deferred. The set is live: discarding a name marks
    that op divided.
    """
    return getattr(graph, _DEFERRED_WORK_DIVISION, set())


def divide_deferred_op(graph: GraphLowering, op: Operation) -> None:
    """Commit the split Pass 2 or Pass 3 would have given ``op``, if its
    division was deferred and nothing has decided it since."""
    deferred = deferred_work_division(graph)
    if op.get_name() not in deferred:
        return
    deferred.discard(op.get_name())
    assert isinstance(op, ComputedBuffer)
    max_cores = _validate_max_cores()
    if not _cost_model_divide_op(op, max_cores):
        _work_distribution_op(op, max_cores)


def divide_deferred_ops(graph: GraphLowering) -> None:
    """Divide every op whose deferred division is still undecided, in graph
    order: the ones the solve neither pinned nor committed."""
    if not deferred_work_division(graph):
        return
    for op in flat_view(graph.operations):
        divide_deferred_op(graph, op)
