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

"""Declarative coarse tiling, applied inside the scratchpad planning pass.

The tiling is stated as data (a
:class:`~torch_spyre._inductor.scratchpad.plan_solver.TileSpec` per op) and
*applied* to a real graph through :func:`apply_tilings`. The
tiling is an input here, not a search -- candidate enumeration and the solver
that chooses among tilings live elsewhere.

The apply mints hint ids and a group-id offset from bases derived off the graph
(never a reserved constant), so a tiling applied here cannot collide with a
for_each_tile group already stamped pre-stickification at pass 430. It reuses the
existing ``coarse_tile`` machinery verbatim; the only new work is lowering a
``TileSpec`` to per-op ``DimHint``s and deriving groups as consecutive runs of
ops that run the same loop nest.

It also gives the joint solve its span-overflow menus
(:func:`span_overflow_tilings`): for each op the planner tiles, the planner's
tiling and the other tilings auto tiling offers, less those the solve cannot
take.
"""

from __future__ import annotations

import dataclasses
import operator
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import sympy

from torch._inductor.dependencies import Dep, MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import ComputedBuffer, Operation, Pointwise, Reduction

from .. import config
from ..errors import Unsupported
from ..ir import FixedTiledLayout
from ..logging_utils import get_inductor_logger
from ..loop_facts import counted_loop_path, is_looped
from ..loop_node import request_loop_nodes
from ..loop_queries import LoopProgram
from ..pass_utils import (
    _prepare_per_core_view,
    iteration_space_from_op,
    op_out_coords,
    op_read_writes,
    tile_ownership_view,
)
from ..propagate_hints import DimHint
from ..views import convert_modular_indexing
from ..work_division_constraints import JOINT_TILING_AND_DIVISION_ATTR
from ..wsr.coarse_tile import (
    _loop_var_to_reduction_ranges_pos,
    reduction_loop_vars,
    reject_nested_loops,
    validate_coarse_tile_groups,
)
from ..wsr.coarse_tile_span_overflow import span_overflow_groups
from ..wsr.loop_tiling_lowering import tile_groups
from ..wsr.span_overflow_hint_analysis import _layout_has_static_span_metadata
from .plan_solver import CoreDivisionBuffer, TileAxis, TileSpec
from .utils import buffer_not_read_in_full

# The deepest nest the allocator's search may propose. The lowering builds one
# standalone loop per group and refuses a group with more levels
# (``reject_nested_loops``, #6088); under the SA co-optimizer a refusal is a
# compile failure, so the search must not offer what the lowering will refuse.
MAX_SEARCH_TILE_DEPTH = 1

logger = get_inductor_logger("scratchpad.coarse_tiling")


def _get_out_var(
    op: ComputedBuffer,
    out_coords: list[sympy.Expr],
    iter_space: Mapping[sympy.Symbol, sympy.Expr],
    host_dim: int,
) -> tuple[sympy.Symbol | None, str | None]:
    """``(loop_var, None)`` for output ``host_dim``, or ``(None, reason)``.

    The output-axis step of :func:`try_resolve_tile_axis_loop_vars`.
    ``host_dim`` indexes ``out_coords``, the ``op_out_coords(op)`` the caller
    computes once for all of a spec's axes -- exactly ``_dims_to_hints`` (span
    overflow). Rejects a ``host_dim`` past the end of ``out_coords``, and a
    coordinate that is not a function of exactly one loop variable -- a
    constant, or several vars folded into one host dim -- since there is then no
    single loop to tile.

    Also rejects a coordinate whose one free symbol is not in ``iter_space``,
    the op's own iteration variables. ``op_out_coords`` evaluates the write
    index against indirect-index sizes and enclosing ``for_each_tile`` loop
    ranges, so a coordinate can be an indirect-index symbol or an enclosing
    loop's variable -- a symbol the op does not loop over, so there is no loop
    of its own to tile.
    """
    if host_dim >= len(out_coords):
        return None, (
            f"coarse tiling: host_dim={host_dim} is out of bounds "
            f"for {len(out_coords)} output coordinates on {op.get_name()}."
        )
    coord = out_coords[host_dim]
    free_symbols = coord.free_symbols
    if len(free_symbols) != 1:
        return None, (
            f"coarse tiling: host_dim={host_dim} output coordinate "
            f"{coord} on {op.get_name()} has {len(free_symbols)} free "
            "symbols; expected exactly one loop var."
        )
    loop_var = next(iter(free_symbols))
    if loop_var not in iter_space:
        return None, (
            f"coarse tiling: host_dim={host_dim} output coordinate {coord} on "
            f"{op.get_name()} is not one of its iteration variables "
            f"{list(iter_space)}."
        )
    return loop_var, None


def _get_red_var(
    op: ComputedBuffer, host_dim: int
) -> tuple[sympy.Symbol | None, str | None]:
    """``(loop_var, None)`` for reduction ``host_dim``, or ``(None, reason)``.

    The reduction-axis step of :func:`try_resolve_tile_axis_loop_vars`, the
    inverse of :func:`reduction_loop_vars`: ``host_dim`` positionally indexes
    the op's ordered reduction loop variables, which Inductor *squeezes* -- a
    size-1 reduction dim carries no loop variable and has no position.

    Rejects, in order: an op that is not a ``Reduction``; one with no write dep
    to derive loop variables from; one with no reduction loop variables, because
    no read dep carries one (``reduction_loop_vars`` returns none when the op
    loads no buffer); a ``host_dim`` past the end of its loop variables; and a
    loop variable the applier cannot place in ``reduction_ranges``.

    The last is not a lowering limit but an applier one. The applier picks the
    ``reduction_ranges`` entry to divide with
    ``_loop_var_to_reduction_ranges_pos``, which pairs the squeezed loop
    variables with the dims whose extent is not 1 and gives up when they do not
    pair one-to-one (say, a broadcast symbol leaks into the loop variables).
    Asking it here keeps lowering from handing the applier a hint it cannot
    place.
    """
    if not isinstance(op.data, Reduction):
        return None, (
            f"coarse tiling: reduction axis host_dim={host_dim} "
            f"requested on non-Reduction op {op.get_name()}."
        )
    try:
        red_vars = reduction_loop_vars(op)
    except StopIteration:
        return None, (
            f"coarse tiling: {op.get_name()} has no write dep to derive "
            "reduction loop variables from."
        )
    if not red_vars:
        return None, (
            f"coarse tiling: reduction host_dim={host_dim} on {op.get_name()}: "
            "no read dep carries a reduction loop variable, so there is no "
            "reduction loop to tile."
        )
    if host_dim >= len(red_vars):
        return None, (
            f"coarse tiling: reduction host_dim={host_dim} is out "
            f"of bounds for {len(red_vars)} reduction loop variables on "
            f"{op.get_name()}."
        )
    loop_var = red_vars[host_dim]
    if _loop_var_to_reduction_ranges_pos(op, loop_var) is None:
        return None, (
            f"coarse tiling: reduction host_dim={host_dim} on {op.get_name()}: "
            f"its {len(red_vars)} reduction loop variables do not pair "
            "one-to-one with the non-size-1 dims of reduction ranges "
            f"{list(op.data.reduction_ranges)}, so the applier cannot place "
            f"{loop_var} in them."
        )
    return loop_var, None


def _symbolic_extent_reason(op: ComputedBuffer) -> str | None:
    """Why ``op`` takes no coarse tiling for carrying a symbolic extent, or
    ``None``.

    Not a lowering limit but an applier one. The applier reads every output
    range, reduction range and layout size of a tiled op as an ``int``
    (``_raw_to_squeezed_pos``, ``_divide_ranges``), whichever axis the tiling
    falls on. So an op with a symbolic extent anywhere -- a dim a recompile for
    a second shape left symbolic -- cannot be tiled even on its static dims.

    The same holds for the rest of a tiled layout's metadata
    (``_layout_has_static_span_metadata``): the host strides can be symbolic
    over static sizes -- a mutation op inherits its target view's strides --
    and ``compute_tile_stride`` orders them by value.
    """
    for what, extents in (
        ("output range", getattr(op.data, "ranges", None)),
        ("reduction range", getattr(op.data, "reduction_ranges", None)),
        ("layout size", getattr(getattr(op, "layout", None), "size", None)),
    ):
        for extent in extents or ():
            if not (isinstance(extent, int) or getattr(extent, "is_Integer", False)):
                return (
                    f"coarse tiling: {op.get_name()} has symbolic {what} "
                    f"{extent}; the applier reads every extent of a tiled op "
                    "as an integer, so the op cannot be tiled."
                )
    layout = getattr(op, "layout", None)
    if isinstance(layout, FixedTiledLayout) and not _layout_has_static_span_metadata(
        layout
    ):
        return (
            f"coarse tiling: {op.get_name()} has symbolic layout metadata "
            f"(stride {list(layout.stride)}); the applier reads a tiled op's "
            "layout as integers, so the op cannot be tiled."
        )
    return None


def _revisits_an_element(
    index: sympy.Expr, loop_var: sympy.Symbol, extent: sympy.Expr
) -> bool:
    """Whether ``index`` reaches some element twice as ``loop_var`` alone runs
    ``extent`` iterations, every other variable held at 0. An index that cannot
    be evaluated counts as revisiting."""
    along = index.xreplace({s: 0 for s in index.free_symbols - {loop_var}})
    try:
        at = sympy.lambdify(
            loop_var, along, modules=[{"FloorDiv": operator.floordiv}, "math"]
        )
        seen = set()
        for step in range(int(extent)):
            element = at(step)
            if element in seen:
                return True
            seen.add(element)
    except (NameError, TypeError, ValueError):
        return True
    return False


def _repeated_read_reason(op: ComputedBuffer, loop_var: sympy.Symbol) -> str | None:
    """Why ``loop_var`` cannot be tiled for walking an input more than once, or
    ``None``.

    ``x.repeat(1, 2, 1)`` reads ``x[d0, d1 mod N, d2]``: as ``d1`` runs, the
    read walks ``x``'s dim 1 and then walks it again. The applier moves a tiled
    read on by one tile extent per iteration, and this one would have to come
    back round. A tile holding one whole repetition reads the same span every
    time, which fails in codegen; a smaller one advances and then wraps, which
    compiles and reads the wrong elements.

    Only a read that comes back to an element is refused. The digits of a
    reshape -- ``(d mod 4, d // 4)`` -- are modular and reach each element
    once, so they are left alone, and so is a read that does not move along the
    axis at all (a broadcast), which the applier holds still.
    """
    for dep in op_read_writes(op).reads:
        if not isinstance(dep, MemoryDep) or loop_var not in dep.ranges:
            continue
        index = convert_modular_indexing(dep.index)
        if not any(loop_var in mod.free_symbols for mod in index.find(sympy.Mod)):
            continue
        if _revisits_an_element(index, loop_var, dep.ranges[loop_var]):
            return (
                f"coarse tiling: {op.get_name()} reads {dep.name} more than once "
                f"along {loop_var} ({dep.index}); a tile of that axis would have "
                f"to wrap back over {dep.name}, so the axis cannot be tiled."
            )
    return None


def _tiled_term(index: sympy.Expr, loop_var: sympy.Symbol) -> sympy.Expr:
    """``loop_var``'s own additive term in ``index``, zero when it has none.

    The whole term rather than its coefficient, so a non-affine walk -- a
    reshape's ``floor``/``Mod`` digits -- is compared as it stands instead of
    collapsing to the 0 that ``Expr.coeff`` returns for a symbol it cannot see
    inside.
    """
    index = convert_modular_indexing(index)
    terms = index.args if isinstance(index, sympy.Add) else (index,)
    return sympy.Add(*(t for t in terms if loop_var in t.free_symbols))


def _disagreeing_reads_reason(op: ComputedBuffer, loop_var: sympy.Symbol) -> str | None:
    """Why ``loop_var`` cannot be tiled when two reads of one buffer walk it
    differently, or ``None``.

    ``a + a.permute(1, 0, 2)`` reads one producer twice, once in step with the
    tiling and once across it; ``a + a[0:1]`` reads it in step and broadcast.
    Each read is given its own advance, and each advance is right on its own,
    but on the device only the first tile comes out right: tiled ``d0:4``, a
    64x64x128 pointwise chain returns 70% wrong values, every tile but the
    first reading elements of the producer that belong to another tile.

    Reads that agree on the term are left alone however they walk it: two
    in-step reads share one nest, two transposed reads share one advance, and
    both are exact. Only the disagreement is refused.
    """
    terms: dict[str, set[sympy.Expr]] = {}
    for dep in op_read_writes(op).reads:
        if not isinstance(dep, MemoryDep) or loop_var not in dep.ranges:
            continue
        terms.setdefault(dep.name, set()).add(_tiled_term(dep.index, loop_var))
    for name, walks in terms.items():
        if len(walks) > 1:
            shown = ", ".join(str(walk) for walk in sorted(walks, key=str))
            return (
                f"coarse tiling: {op.get_name()} reads {name} along {loop_var} "
                f"two ways ({shown}); each read advances on its own axis but the "
                f"op has one tile, so every tile after the first would read the "
                f"wrong elements of {name}."
            )
    return None


def try_resolve_tile_axis_loop_vars(
    op: ComputedBuffer, spec: TileSpec
) -> tuple[list[sympy.Symbol] | None, str | None]:
    """``(loop_vars, None)``, one per axis of ``spec``, or ``(None, reason)``.

    The single authority on which loop variable each :class:`TileAxis` names on
    ``op`` and on whether ``spec`` can be applied at all. It reports rather than
    raises so a caller weighing candidates nobody has committed to can treat a
    rejection as ordinary pruning; :func:`tile_spec_to_dim_hints` lowers a spec
    the planner has committed to, so it raises ``Unsupported`` with the
    ``reason``.

    ``host_dim`` is positional within one of two frames, selected by
    ``is_reduction``: ``op_out_coords(op)`` for an output axis
    (:func:`_get_out_var`), the squeezed reduction loop variables for a
    reduction axis (:func:`_get_red_var`).

    A non-empty ``spec`` on an op with a symbolic extent is rejected whatever
    its axes (:func:`_symbolic_extent_reason`), and so is an axis some read of
    the op repeats along (:func:`_repeated_read_reason`) or that two reads of
    one buffer walk differently (:func:`_disagreeing_reads_reason`).
    """
    if spec.axes:
        reason = _symbolic_extent_reason(op)
        if reason is not None:
            return None, reason
    out_coords = op_out_coords(op)
    iter_space = iteration_space_from_op(op)
    loop_vars: list[sympy.Symbol] = []
    for axis in spec.axes:
        if axis.is_reduction:
            loop_var, reason = _get_red_var(op, axis.host_dim)
        else:
            loop_var, reason = _get_out_var(op, out_coords, iter_space, axis.host_dim)
        if loop_var is None:
            return None, reason
        reason = _repeated_read_reason(op, loop_var)
        if reason is not None:
            return None, reason
        reason = _disagreeing_reads_reason(op, loop_var)
        if reason is not None:
            return None, reason
        loop_vars.append(loop_var)
    return loop_vars, None


def tile_spec_to_dim_hints(
    op: ComputedBuffer,
    spec: TileSpec,
    hint_ids: Sequence[int],
) -> list[DimHint]:
    """Lower a :class:`TileSpec` into per-op :class:`DimHint`s.

    Each :class:`TileAxis` becomes one ``DimHint`` carrying the axis's split
    count and the op's *own* loop variable for that axis, paired with the group's
    ``hint_id`` for that level. ``hint_ids`` has one entry per axis, outermost
    first, matching the group's ``levels``.

    Which loop variable an axis names, and every ``Unsupported`` a spec can earn,
    belongs to :func:`try_resolve_tile_axis_loop_vars`; only the ``hint_ids``
    pairing lives here.
    """
    if len(hint_ids) != len(spec.axes):
        raise ValueError(
            f"tile_spec_to_dim_hints: {len(hint_ids)} hint_ids for "
            f"{len(spec.axes)} axes on {op.get_name()}"
        )
    loop_vars, reason = try_resolve_tile_axis_loop_vars(op, spec)
    if loop_vars is None:
        raise Unsupported(reason)
    return [
        DimHint(
            dim_names=["_coarse_tile"],
            split_count=axis.count,
            loop_var=loop_var,
            is_reduction=axis.is_reduction,
            hint_id=hint_id,
        )
        for axis, loop_var, hint_id in zip(spec.axes, loop_vars, hint_ids)
    ]


@dataclasses.dataclass(frozen=True)
class PrescribedRegion:
    """The ops one outermost ``for_each_tile`` loop covers.

    ``for_each_tile`` loops are authoritative: their axes, nesting and trip
    counts are the user's, so no compiler tiling may re-tile an op inside one.

    ``start``/``stop`` bound the region in ``graph.operations`` (``stop`` is
    exclusive): the slots of the outermost loop's span (``LoopProgram.span``),
    which are flat positions. ``names`` holds every operation name in that slice.
    ``unstamped`` names the ones no loop level stamped: an op in the loop
    node's body that is not a member of the loop, such as an allocation
    lowering placed there (the buffer a map loop writes its tiles into, for
    one), or an op a later pass inserted without copying its metadata.  Both
    are held with the region: tiling either would start a loop group in the
    middle of the user's loop.
    """

    loop_group_id: int
    start: int
    stop: int
    names: frozenset[str]
    unstamped: tuple[str, ...]


def _is_spliced(op: Operation) -> bool:
    """Whether ``splice_while_loops`` stamped ``op`` as part of a loop level.

    ``_stamp_direct_loop_info`` appends a ``DimHint`` with ``loop_var_range``
    set to every op of each level; no other tiling source sets that field
    (see ``loop_var_ranges_from_dim_hints`` in pass_utils.py).
    """
    return is_looped(op) and any(
        h.loop_var is not None and h.loop_var_range is not None
        for h in getattr(op, "dim_hints", None) or []
    )


def prescribed_regions(program: LoopProgram) -> list[PrescribedRegion]:
    """Every ``for_each_tile`` region in ``program``, in operation order.

    The spliced ops seed the regions (``_is_spliced``, a membership fact). A
    seed's region is the span of its outermost loop (``program.outermost``), so
    the seeds of one outermost loop give one region. The region covers every op
    the loop spans, whether or not a loop level stamped it: in a built node that
    is the whole body, edges included.
    """
    ops = program.ops()
    spans: dict[int, tuple[int, int]] = {}
    for op in ops:
        if not _is_spliced(op):
            continue
        outer = program.outermost(op)
        if outer is None:
            # An extern kernel the lowering stamped runs once, outside its loop.
            continue
        if outer.node is not None:
            group_id = outer.node.group_id
            assert group_id is not None, f"loop {outer.node.get_name()} has no id"
        else:
            group_id = outer.path[0]
        if group_id in spans:
            continue
        span = program.span(outer)
        assert span is not None  # it holds ``op``
        spans[group_id] = span
    regions: list[PrescribedRegion] = []
    for group_id, (first, last) in sorted(spans.items(), key=lambda kv: kv[1][0]):
        members = ops[first : last + 1]
        unstamped = tuple(
            op.get_operation_name() for op in members if not _is_spliced(op)
        )
        if unstamped:
            logger.debug(
                "for_each_tile region %d also holds %s, which no loop level stamped",
                group_id,
                ", ".join(unstamped),
            )
        regions.append(
            PrescribedRegion(
                loop_group_id=group_id,
                start=first,
                stop=last + 1,
                names=frozenset(op.get_operation_name() for op in members),
                unstamped=unstamped,
            )
        )
    return regions


def derive_tiling_groups(
    graph: GraphLowering,
    choices: Mapping[str, TileSpec],
) -> list[tuple[list[Operation], tuple[int, ...]]]:
    """Group consecutive ops that run the same non-empty loop nest.

    Groups are consecutive runs, keyed by each op's nest
    (:attr:`TileSpec.level_counts`): a run
    breaks whenever an op is untiled (absent from ``choices`` or mapped to the
    empty spec) or its nest differs from the run's. Contiguity is a hard
    requirement, not an optimization -- ``validate_coarse_tile_groups`` and
    the lowering both rely on each group occupying one contiguous stretch of
    the operation list.

    Two non-adjacent runs on the same nest are therefore **two groups**, each
    minting its own hint ids and group id. They are not the same group and not
    an error: nest equality is structural, so unrelated regions anywhere in the
    graph collide on a small alphabet (~6 counts per axis over at most two
    dims), and refusing them would refuse ordinary graphs.

    **Precondition on the caller, which this signature cannot check.** Ops meant
    to tile together have to be contiguous in ``graph.operations``. A chooser
    walking producer/consumer reachability is not walking contiguity: an op it
    could not tile -- a menu-backed one, or one already carrying ``dim_hints``
    -- sitting in the middle of a region leaves the second half reading the
    first half's *full* extent while the chooser priced both at the per-tile
    footprint. That is a mispricing rather than an illegal graph, and a
    name->spec map carries no region identity to detect it with, so it belongs
    to whoever builds ``choices``. ``_validate_contiguous`` remains the backstop
    for the illegal case.

    Ops in one run may tile different dims: ``host_dim`` is positional in each
    op's own output, so equal specs can tile different dims of a buffer two
    ops share, and different specs the same one. A run therefore also breaks at
    a consumer that does not read some producer of its stretch tile by tile
    (:func:`tile_misread`), which then reads that producer's full buffer across
    the group boundary. The stretch is every op since the nest last changed,
    not only the current group: that over-splits only where the producer is
    already in an earlier group, and it keeps where a group starts a function of
    the ops between a consumer and what it reads, which the SA co-optimizer
    re-derives per move (``SaCoOptimizingSolver._run_bounds``). Returns
    ``(ops, level counts)`` per group.

    ``choices`` is keyed by operation name (``op.get_operation_name()``).
    """
    groups: list[tuple[list[Operation], tuple[int, ...]]] = []
    current_ops: list[Operation] = []
    current_nest: tuple[int, ...] = ()
    stretch: dict[str, Operation] = {}
    for op in graph.operations:
        spec = choices.get(op.get_operation_name())
        nest = spec.level_counts if spec is not None else ()
        if spec is not None and nest and nest == current_nest:
            misread = _stretch_misread(graph, op, spec, stretch, choices)
            if misread is None:
                current_ops.append(op)
            else:
                logger.debug("coarse tiling: new loop group: %s", misread)
                groups.append((current_ops, current_nest))
                current_ops = [op]
        else:
            if current_ops:
                groups.append((current_ops, current_nest))
            current_ops = [op] if nest else []
            current_nest = nest
            stretch = {}
        if nest:
            stretch[op.get_name()] = op
    if current_ops:
        groups.append((current_ops, current_nest))
    return groups


def _stretch_misread(
    graph: GraphLowering,
    op: Operation,
    spec: TileSpec,
    stretch: Mapping[str, Operation],
    choices: Mapping[str, TileSpec],
) -> str | None:
    """The first :func:`tile_misread` of ``op`` against a producer in
    ``stretch`` (keyed by the buffer it writes), or ``None``."""
    for read in op_read_writes(op).reads:
        producer = stretch.get(read.name)
        if producer is None:
            continue
        reason = tile_misread(
            graph,
            producer,
            choices[producer.get_operation_name()],
            op,
            spec,
            read,
        )
        if reason is not None:
            return reason
    return None


def tile_misread(
    graph: GraphLowering,
    producer: Operation,
    producer_spec: TileSpec,
    consumer: Operation,
    consumer_spec: TileSpec,
    read: Dep,
) -> str | None:
    """Why ``consumer`` under ``consumer_spec`` cannot read ``read`` tile by
    tile as ``producer`` writes it under ``producer_spec``, or ``None`` when it
    can.

    On tile ``t`` a consumer that shares its producer's loop nest can read only
    what the producer wrote on tile ``t``. That holds exactly when both own the
    buffer they share the same way on every tile (``tile_ownership_view``) and
    the buffer is read in full, since a view compares partitions, not extents.
    ``host_dim`` is positional, so equal specs can disagree here (a permuted
    reader) and unequal ones agree, and a spec need not resolve on both ops at
    all; one that does not on either is a misread too.
    """
    write = next(
        (
            w
            for w in op_read_writes(producer).writes
            if w.name == read.name and isinstance(w, MemoryDep)
        ),
        None,
    )
    if (
        write is None
        or not isinstance(read, MemoryDep)
        or buffer_not_read_in_full(graph, read.name)
    ):
        return (
            f"{consumer.get_name()} reads {read.name} through a dependency "
            "whose per-tile slice cannot be checked"
        )
    producer_vars, reason = try_resolve_tile_axis_loop_vars(producer, producer_spec)
    if producer_vars is None:
        return reason
    consumer_vars, reason = try_resolve_tile_axis_loop_vars(consumer, consumer_spec)
    if consumer_vars is None:
        return reason
    produced = tile_ownership_view(
        _prepare_per_core_view(producer, write, read.name),
        tuple((v, a.count) for v, a in zip(producer_vars, producer_spec.axes)),
    )
    consumed = tile_ownership_view(
        _prepare_per_core_view(consumer, read, read.name),
        tuple((v, a.count) for v, a in zip(consumer_vars, consumer_spec.axes)),
    )
    if produced is None or consumed is None or not produced.same_partition(consumed):
        return (
            f"{consumer.get_name()} ({consumer_spec.label}) does not read "
            f"{read.name} tile by tile as {producer.get_name()} "
            f"({producer_spec.label}) writes it"
        )
    return None


@dataclasses.dataclass
class TileReads:
    """Whether ``consumer`` reads ``producer`` tile by tile under a pair of
    specs -- :func:`tile_misread` over every read of it, the question
    :func:`derive_tiling_groups` asks of an edge in a stretch -- memoized per
    pair, for a search that asks it per move."""

    graph: GraphLowering
    producer: Operation
    consumer: Operation
    _memo: dict[tuple[TileSpec, TileSpec], bool] = dataclasses.field(
        default_factory=dict, repr=False
    )

    def aligned(self, producer_spec: TileSpec, consumer_spec: TileSpec) -> bool:
        key = (producer_spec, consumer_spec)
        if key not in self._memo:
            name = self.producer.get_name()
            self._memo[key] = all(
                tile_misread(
                    self.graph,
                    self.producer,
                    producer_spec,
                    self.consumer,
                    consumer_spec,
                    read,
                )
                is None
                for read in op_read_writes(self.consumer).reads
                if read.name == name
            )
        return self._memo[key]


def _derive_hint_id_base(graph: GraphLowering) -> int:
    """``max(hint_id present in the graph, default=-1) + 1``.

    Derived, never a reserved constant: whatever hint ids a pre-stickification
    for_each_tile group already minted, this pass mints strictly above them, so
    ``validate_coarse_tile_groups`` can never see a hint id in two groups.
    """
    ids = [h.hint_id for op in graph.operations for h in getattr(op, "dim_hints", [])]
    return max(ids, default=-1) + 1


def _derive_group_idx_offset(graph: GraphLowering) -> int:
    """``max(loop_group_id[0] present, default=-1) + 1`` -- the same derivation
    ``_maybe_coarse_tile_span_overflow`` uses to avoid a ``loop_group_id``
    collision with a for_each_tile group stamped pre-stickification."""
    used = [
        path[0]
        for op in graph.operations
        if (path := counted_loop_path(op, include_extern=True))
    ]
    return max(used, default=-1) + 1


def _symbols_by_dim(op: ComputedBuffer) -> Optional[dict[int, sympy.Symbol]]:
    """``op``'s iteration symbols, each under the dim it walks, counting output
    dims and then reduction dims; ``None`` where the two cannot be matched up.

    A dim of extent 1 is not iterated and has no symbol.
    """
    extents = [*op.data.ranges, *getattr(op.data, "reduction_ranges", ())]
    walked = [dim for dim, extent in enumerate(extents) if extent != 1]
    symbols = list(iteration_space_from_op(op))
    return dict(zip(walked, symbols)) if len(walked) == len(symbols) else None


def apply_tilings(choices: Mapping[str, TileSpec], graph: GraphLowering) -> None:
    """Apply a declared coarse tiling to ``graph``, inside the scratchpad pass.

    The tiling is an *input* (``choices``: operation name -> TileSpec),
    not a search. Consecutive ops running the same non-empty loop nest form one
    loop group, split where a consumer does not read its producer tile by tile
    (:func:`derive_tiling_groups`); this mints hint ids and a group-id offset from
    bases derived off the graph, stamps each op's ``dim_hints`` from its own
    spec, validates group contiguity, then calls ``coarse_tile``. With empty
    (or all-untiled) ``choices`` it is a no-op and the op count is unchanged --
    which is what keeps it inert while ``auto_coarse_tiling`` is off.

    For :func:`planned_splits`, each op it tiled is stamped with
    ``symbols_on_tile``, the symbol each of its iteration symbols became, and
    each op it tiled or added to a nest with ``JOINT_TILING_AND_DIVISION_ATTR``.
    """
    groups_specs = derive_tiling_groups(graph, choices)
    # The group partition is the whole shape of the plan -- which ops share
    # one loop nest, and therefore where the boundaries (and their full
    # buffers and copy ops) fall. Nothing else reports it before the tiling
    # is already applied.
    for idx, (group_ops, nest) in enumerate(groups_specs):
        logger.debug(
            "tiling group %d: nest=%s ops=[%s]",
            idx,
            nest,
            ", ".join(
                f"{op.get_name()}:{choices[op.get_operation_name()].label}"
                for op in group_ops
            ),
        )
    if not groups_specs:
        return
    # A for_each_tile region's tiling is the user's and already stamped;
    # re-tiling one of its ops would overwrite that op's dim_hints and
    # its loop's tiling.  Candidate selection is expected to hold region ops
    # untiled, so reaching this is a bug upstream of the pass.
    region_ops = {
        name
        for region in prescribed_regions(LoopProgram(graph))
        for name in region.names
    }
    for group_ops, _nest in groups_specs:
        clash = [
            op.get_operation_name()
            for op in group_ops
            if op.get_operation_name() in region_ops
        ]
        if clash:
            raise Unsupported(
                f"coarse tiling would re-tile {', '.join(clash)}, "
                "which a for_each_tile loop already tiles."
            )
    # Both bases are derived off the graph *before* this pass stamps any of
    # its own hints/groups, so pre-existing (for_each_tile) ids are avoided
    # and the ids this pass mints increase monotonically.
    next_hint_id = _derive_hint_id_base(graph)
    group_idx_offset = _derive_group_idx_offset(graph)
    groups: list[tuple] = []
    for group_ops, nest in groups_specs:
        hint_ids = list(range(next_hint_id, next_hint_id + len(nest)))
        next_hint_id += len(nest)
        levels = [
            (hint_id, sympy.Integer(count)) for hint_id, count in zip(hint_ids, nest)
        ]
        for op in group_ops:
            op.dim_hints = tile_spec_to_dim_hints(
                op, choices[op.get_operation_name()], hint_ids
            )
        groups.append((group_ops, levels))
    validate_coarse_tile_groups(groups)
    reject_nested_loops(groups, "allocator coarse tiling")
    # This pass runs inside scratchpad/LX planning -- after stickification
    # (insert_restickify) and the post-stickify span-overflow WSR pass -- so
    # every op already carries a committed FixedTiledLayout. Use the
    # post-stickify entry point, exactly as the sibling post-stickify
    # consumer (_maybe_coarse_tile_span_overflow) does.
    before = {op.get_operation_name() for op in graph.operations}
    untiled_symbols = {
        op.get_name(): _symbols_by_dim(op)
        for group_ops, _levels in groups
        for op in group_ops
    }
    request_loop_nodes(
        graph,
        tile_groups(graph, groups=groups, group_idx_offset=group_idx_offset),
    )
    for op in graph.operations:
        was = untiled_symbols.get(op.get_name())
        if was is None or not isinstance(op, ComputedBuffer):
            continue
        now = _symbols_by_dim(op)
        if now is not None:
            op.symbols_on_tile = {  # type: ignore[attr-defined]
                symbol: now[dim] for dim, symbol in was.items() if dim in now
            }
    # The solve ties the divisions of a nest together edge by edge, so
    # ``commit_divisions`` takes them as chosen for these ops, where
    # ``coarse_tile_local_dim_split_domains`` would keep a tiled dim whole on
    # every core. The same holds for a cut's copy op, which has to read the
    # tile as its producer slices it.
    tiled = {name for name, spec in choices.items() if not spec.is_untiled}
    for op in graph.operations:
        name = op.get_operation_name()
        added = name not in before and is_looped(op)
        if name in tiled or added:
            setattr(op, JOINT_TILING_AND_DIVISION_ATTR, True)


def chosen_tilings(
    graph: GraphLowering, planned: Sequence[CoreDivisionBuffer]
) -> dict[str, TileSpec]:
    """The non-empty tiling the solve's plan carries for each op, keyed by
    operation name (the key :func:`apply_tilings` and
    :func:`derive_tiling_groups` consume)."""
    op_by_name = {op.name: op for op in graph.operations}
    choices: dict[str, TileSpec] = {}
    for buf in planned:
        op = op_by_name.get(buf.name)
        if op is None or buf.chosen_division is None:
            continue
        cd = buf.core_divisions[buf.chosen_division]
        if not cd.tiling.is_untiled:
            choices[op.get_operation_name()] = cd.tiling
    return choices


def apply_chosen_tilings(
    graph: GraphLowering, planned: Sequence[CoreDivisionBuffer]
) -> bool:
    """Apply the coarse tilings ``planned`` carries; whether any was.

    A K tiling also adds a fill op, which writes the reduction's identity into
    the accumulator once, before the loop. Nothing in the solve's plan divides
    it, so it joins the ops whose work division is still to do
    (``divide_deferred_ops``).
    """
    from ..work_division import deferred_work_division

    choices = chosen_tilings(graph, planned)
    if not choices:
        return False
    for name, spec in choices.items():
        logger.debug("chosen_tiling: %s -> %s", name, spec.label)
    op_count = len(graph.operations)
    before = {op.get_name() for op in graph.operations}
    try:
        apply_tilings(choices, graph)
    except Unsupported as exc:
        chosen = ", ".join(
            f"{name}={spec.label}" for name, spec in sorted(choices.items())
        )
        exc.add_note(f"auto_coarse_tiling chose: {chosen}")
        raise
    assert len(graph.operations) >= op_count, (
        "coarse tiling apply must not drop operations"
    )
    # Before work division nothing is deferred, and this updates a set nobody
    # keeps, as in ``apply_planner_tilings``.
    deferred_work_division(graph).update(
        op.get_name()
        for op in graph.operations
        if op.get_name() not in before
        and not is_looped(op)
        and isinstance(op, ComputedBuffer)
        and isinstance(op.data, (Pointwise, Reduction))
    )
    return True


def splits_on_tile(
    op: Operation, splits: Mapping[sympy.Symbol, int]
) -> Optional[dict[sympy.Symbol, int]]:
    """``splits``, a core division chosen for ``op`` as it was before
    :func:`apply_tilings`, keyed by the symbols ``op`` iterates now.

    A tile one element long on its tiled dim no longer iterates that dim, so
    every dim after it moves down a number: ``d1`` of a ``(64, 64, 128)`` op is
    ``d0`` of its ``(1, 64, 128)`` tile. ``None`` when ``splits`` divides a dim
    the tile no longer iterates.
    """
    on_tile = getattr(op, "symbols_on_tile", None)
    if on_tile is None:
        return dict(splits)
    if any(symbol not in on_tile and factor > 1 for symbol, factor in splits.items()):
        return None
    return {
        on_tile[symbol]: factor
        for symbol, factor in splits.items()
        if symbol in on_tile
    }


def planned_splits(
    graph: GraphLowering, planned: Sequence[CoreDivisionBuffer]
) -> tuple[dict[str, dict[sympy.Symbol, int]], list[str]]:
    """The core division each op of ``graph`` takes from the solve's plan, as
    split factors keyed by the symbols the op iterates now, and one line for
    each division that cannot be stated on its op.

    A cut's copy op, which the solve never saw, walks the output of the one op
    it drains: it takes that op's division over its output, so each core
    copies the slice it wrote. A K tiling's combine op takes it the same way:
    it reads the partial result of the op it drains, and the accumulator, which
    the solve never saw either. Each core then adds the slice it computed.
    """
    chosen = {
        buf.name: buf.core_divisions[buf.chosen_division]
        for buf in planned
        if buf.chosen_division is not None
    }
    planned_names = {buf.name for buf in planned}
    ops = {op.get_name(): op for op in graph.operations}
    splits: dict[str, dict[sympy.Symbol, int]] = {}
    violations: list[str] = []
    for name, op in ops.items():
        if name in chosen:
            source, division, wanted = op, chosen[name], chosen[name].splits
        elif name not in planned_names and getattr(
            op, JOINT_TILING_AND_DIVISION_ATTR, False
        ):
            reads = {dep.name for dep in op_read_writes(op).reads}
            drains = reads & chosen.keys()
            if len(drains) != 1 or (reads - drains) & planned_names:
                continue
            (drained,) = drains
            source, division = ops[drained], chosen[drained]
            wanted = division.output_splits
        else:
            continue
        on_tile = splits_on_tile(source, wanted)
        if on_tile is None:
            violations.append(
                f"{name}: the division {division.label} the solve chose "
                "splits a dim its tile no longer iterates"
            )
            continue
        splits[name] = on_tile
    return splits, violations


# --------------------------------------------------------------------------
# Span-overflow tilings the joint solve picks (#5682)
#
# Under CP-SAT the span-overflow pass does nothing. scratchpad_planning runs the
# planner instead, before the allocator reads the graph (span_overflow_tilings,
# called by allocator._plan_span_overflow). Each op of a planner group gets a
# menu: the tilings of it the solve can take. The solve picks one tiling from
# each menu, and apply_chosen_tilings applies it after the solve. A group the
# solve cannot take is tiled before the solve with the planner's tilings
# (apply_planner_tilings), as the pass would have tiled it.
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SpanOverflowTilings:
    """The span-overflow planner's groups, split by who tiles them.

    ``menus`` maps the name of each op the joint solve tiles to the tilings the
    solve picks from. ``left`` holds those ops' groups: if the solve fails, the
    fallback tiles them with the planner's tilings. ``kept`` holds the groups the
    solve cannot take, which are tiled before the solve with the planner's
    tilings. ``dim_hint_assignments`` holds the planner's hints for every op;
    tiling with the planner's tilings needs them.
    """

    menus: dict[str, tuple[TileSpec, ...]]
    left: list[tuple]
    kept: list[tuple]
    dim_hint_assignments: list[tuple[Operation, list]]


class _SolveTilingContext:
    """What the span-overflow menu filter reads off the graph, gathered once per
    graph, and each op's tiling space, built once per op."""

    def __init__(self, graph: GraphLowering) -> None:
        from .allocator import _DivisionPins

        self.graph = graph
        self.pins = _DivisionPins(graph, allow_deferred_read_candidates=True)
        self.region_ops = frozenset(
            name
            for region in prescribed_regions(LoopProgram(graph))
            for name in region.names
        )
        self.readers: dict[str, list[Operation]] = {}
        for reader in graph.operations:
            for name in {dep.name for dep in reader.get_read_writes().reads}:
                self.readers.setdefault(name, []).append(reader)
        self._spaces: dict[str, Any] = {}

    def tiling_space(self, op: ComputedBuffer) -> Any:
        """The solver's own tiling space for ``op`` (``build_tiling_space``)."""
        from ..wsr.enumerate_tilings import build_tiling_space

        name = op.get_name()
        if name not in self._spaces:
            self._spaces[name] = build_tiling_space(
                op, max_dims=MAX_SEARCH_TILE_DEPTH, readers=self.readers.get(name, ())
            )
        return self._spaces[name]


def _planner_tiling(
    op: ComputedBuffer, hints: Sequence[Any]
) -> tuple[Optional[TileSpec], Optional[str]]:
    """The planner's tiling of ``op`` (its DimHints ``hints``) as a TileSpec, or
    ``(None, reason)`` when a hint names no single axis.

    An output hint becomes the output dim whose coordinate is a function of the
    hint's loop variable alone, and a reduction (K) hint the position of its
    loop variable among the reduction loop variables. Those are the two frames
    :func:`try_resolve_tile_axis_loop_vars` indexes, so the spec resolves back
    to the planner's loop variables.
    """
    out_coords = op_out_coords(op)
    axes = []
    for hint in hints:
        if hint.is_reduction:
            try:
                red_vars = reduction_loop_vars(op)
            except StopIteration:
                red_vars = []
            dims = [dim for dim, var in enumerate(red_vars) if var == hint.loop_var]
            frame = "reduction loop variables"
        else:
            dims = [
                dim
                for dim, coord in enumerate(out_coords)
                if coord.free_symbols == {hint.loop_var}
            ]
            frame = "output dims"
        if len(dims) != 1:
            return None, f"{hint.loop_var} names {len(dims)} {frame}"
        axes.append(
            TileAxis(
                host_dim=dims[0],
                count=int(hint.split_count),
                is_reduction=hint.is_reduction,
            )
        )
    return TileSpec(tuple(axes)), None


def _span_overflow_candidates(
    op: ComputedBuffer, planned: Optional[TileSpec], ctx: _SolveTilingContext
) -> list[TileSpec]:
    """Every tiling of ``op`` that may stand in for the planner's (``planned``),
    before :func:`_span_overflow_menu` drops those the solve cannot take.

    The planner's tiling comes first, then the tilings auto tiling offers the
    op, with auto tiling's span filter (``_spec_within_read_distance``). Those
    are output tilings, and reduction (K) tilings where the planner itself may
    tile the op's reduction range (``_reduction_range_tiling_active``). The
    filter keeps a tiling it cannot evaluate. Whether a tiling is legal is
    checked per tile later: it needs a core split that keeps every span within
    the limit (:func:`_tiling_refusal`). Untiled is never a candidate.

    The planner's tiling stands alone when the filter cannot rank tilings: the
    op's spans cannot be evaluated, or the untiled op is not shown to overflow
    (only a test that forces a plan does that). Empty when the planner's hints
    name no single axis (``planned`` is None).
    """
    if planned is None:
        return []
    from ..wsr.enumerate_tilings import enumerate_tile_options
    from ..wsr.span_overflow_hint_analysis import _reduction_range_tiling_active
    from .allocator import _op_read_span_is_evaluable, _spec_within_read_distance

    max_cores = config.sencores
    if not _op_read_span_is_evaluable(op) or _spec_within_read_distance(
        op, TileSpec(), max_cores
    ):
        return [planned]
    try:
        options = enumerate_tile_options(
            op,
            max_dims=MAX_SEARCH_TILE_DEPTH,
            readers=ctx.readers.get(op.get_name(), ()),
        )
    except Unsupported:
        return [planned]
    k_tiles = _reduction_range_tiling_active(op)
    others = [
        spec
        for spec in options
        if (spec.is_clean or k_tiles)
        and not spec.is_untiled
        and spec != planned
        and _spec_within_read_distance(op, spec, max_cores)
    ]
    return [planned, *others]


def _op_refusal(op: ComputedBuffer, ctx: _SolveTilingContext) -> Optional[str]:
    """Why the solve can take no tiling of ``op`` at all, or ``None``.

    - A restickify with a ``_read_copy_elision_record``: whether it reads a
      graph input directly is decided while the buffers are built, after the
      menus are fixed, and it may then be pinned untiled. Any other restickify
      is tiled like a pointwise op, as the planner tiles it.
    - An op the solve pins to its fixed division (``_DivisionPins``). For a
      tiled op the pin is the split work division gives the *tiled* op, which
      exists only once the tiling is applied. So the group is tiled before the
      solve, as in the pass.
    - An op in a ``for_each_tile`` region. This refusal is permanent: the
      user's loop decides its tiling, and ``apply_tilings`` refuses to tile
      it again.
    """
    from ..padding import is_restickify_op

    if is_restickify_op(op, ctx.graph) and hasattr(op, "_read_copy_elision_record"):
        return "a restickify whose direct graph-input read is not decided yet"
    reason = ctx.pins.reason(op)
    if reason is not None:
        return f"the solve pins its division ({reason})"
    if op.get_operation_name() in ctx.region_ops:
        return "inside a for_each_tile region"
    return None


def _tiling_refusal(
    op: ComputedBuffer,
    spec: TileSpec,
    ctx: _SolveTilingContext,
    *,
    planned: Optional[TileSpec] = None,
) -> Optional[str]:
    """Why the solve cannot take ``spec`` on ``op``, or ``None``:

    - a K axis on a reduction whose reduction range the planner may not tile
      (``_reduction_range_tiling_active``). The lowering builds the accumulator
      nest only for those it may tile;
    - an axis that lowers to no loop;
    - an output tiling the solver's own tiling space does not admit (the stick
      dim, a count it does not offer). The planner's own tiling (``planned``)
      is exempt, because the pass applies it with the same lowering. That puts
      a 2-D op's stick-dim tiling on its menu. K tilings are not in the space:
      ``enumerate_tile_options`` has checked them already;
    - a tiling that leaves no legal core split per tile.
    """
    from ..work_division import enumerate_work_division_candidates
    from ..wsr.span_overflow_hint_analysis import _reduction_range_tiling_active

    reduction = any(axis.is_reduction for axis in spec.axes)
    if reduction and not _reduction_range_tiling_active(op):
        return "a reduction-range (K) tile of a reduction the planner does not tile"
    _, reason = try_resolve_tile_axis_loop_vars(op, spec)
    if reason is not None:
        return reason
    if not reduction and spec != planned and not ctx.tiling_space(op).admits(spec):
        return "the solver's tiling space does not admit it"
    try:
        splits = enumerate_work_division_candidates(op, config.sencores, tiling=spec)
    except Unsupported as exc:
        return str(exc)
    if not splits:
        return "no legal core split per tile"
    return None


def _span_overflow_menu(
    op: ComputedBuffer, hints: Sequence[Any], ctx: _SolveTilingContext
) -> tuple[list[TileSpec], list[str]]:
    """The tilings of ``op`` the solve picks from, and why each other candidate
    was dropped.

    The checks on the op (:func:`_op_refusal`) come first, since they drop every
    tiling. Then each candidate (:func:`_span_overflow_candidates`) has to pass
    the checks on the tiling (:func:`_tiling_refusal`). An empty menu keeps the
    op's group out of the solve: it gets the planner's tilings.
    """
    planned, reason = _planner_tiling(op, hints)
    if reason is not None:
        return [], [f"the planner's tiling: {reason}"]
    reason = _op_refusal(op, ctx)
    if reason is not None:
        return [], [f"the op: {reason}"]
    menu: list[TileSpec] = []
    refused: list[str] = []
    for spec in _span_overflow_candidates(op, planned, ctx):
        reason = _tiling_refusal(op, spec, ctx, planned=planned)
        if reason is None:
            menu.append(spec)
        else:
            refused.append(f"{spec.label}: {reason}")
    return menu, refused


def span_overflow_tilings(graph: GraphLowering) -> SpanOverflowTilings:
    """Run the span-overflow planner, give each op its menu, and split the
    planner's groups by who tiles them.

    ``scratchpad_planning`` calls this before the joint solve, in place of the
    span-overflow pass (``solve_decides_span_overflow_tiling``). A group whose
    every op has a menu (:func:`_span_overflow_menu`) is left to the solve. A
    group is left only whole, because it is one loop nest. The other groups are
    kept: the caller tiles them before the solve, with the planner's tilings.
    """
    from ..sharded_hbm import touches_sharded_storage

    groups, dim_hint_assignments = span_overflow_groups(graph)
    # The pass refuses a nested group whoever would tile it; so does this.
    reject_nested_loops(groups, "span-overflow coarse tiling")
    # The shard plan has pinned its ops to splits of their untiled iteration
    # symbols, and checked their shapes and indices untiled. A tiling would
    # change both, so a group with such an op is refused.
    for group_ops, _levels in groups:
        sharded = [
            op.get_name() for op in group_ops if touches_sharded_storage(graph, op)
        ]
        if sharded:
            raise Unsupported(
                "span-overflow coarse tiling of ops on sharded storage is not "
                f"supported: {', '.join(sharded)}"
            )
    hints_of = {op.get_name(): hints for op, hints in dim_hint_assignments}
    ctx = _SolveTilingContext(graph)
    menus: dict[str, tuple[TileSpec, ...]] = {}
    left: list[tuple] = []
    kept: list[tuple] = []
    for group in groups:
        group_menus: dict[str, tuple[TileSpec, ...]] = {}
        for op in group[0]:
            name = op.get_name()
            menu, refused = _span_overflow_menu(op, hints_of[name], ctx)
            if not menu:
                logger.debug(
                    "span-overflow group of %s tiled with the planner's tilings: %s",
                    name,
                    "; ".join(refused),
                )
                kept.append(group)
                break
            group_menus[name] = tuple(menu)
        else:
            menus.update(group_menus)
            left.append(group)
    return SpanOverflowTilings(menus, left, kept, list(dim_hint_assignments))


def _tile_planner_groups(
    graph: GraphLowering,
    groups: list[tuple],
    dim_hint_assignments: Sequence[tuple[Operation, list]],
) -> None:
    """Tile ``groups`` with the planner's hints."""
    # span_overflow_groups is a pure planning step: it decides each op's
    # dim_hints but does not set them.  Apply them now, before
    # validate_coarse_tile_groups/tile_groups run, since dim_hints is an input
    # those consume (the plan's hint lookups), not something they produce.
    # Only the members of ``groups``: an op the solve tiles carries no hints.
    members = {id(op) for group_ops, _levels in groups for op in group_ops}
    for op, dim_hints in dim_hint_assignments:
        if id(op) in members:
            op.dim_hints = dim_hints  # type: ignore[attr-defined]
    # Compute offset to avoid loop_group_id collision with any groups already
    # stamped by splice_while_loops (for_each_tile), or by an earlier call on
    # the same graph (the groups the solve cannot take, before a failed solve's
    # fallback tiles the others).
    # E.g. if those used groups 0 and 1, span-overflow groups start at 2.
    used_ids = [
        counted_loop_path(op, include_extern=True)[0]
        for op in graph.operations
        if counted_loop_path(op, include_extern=True)
    ]
    group_idx_offset = max(used_ids, default=-1) + 1
    # Program order, used as a decision order and not as execution: it only sorts
    # the groups (AGENTS.md, "Loop questions").
    op_order = {id(op): idx for idx, op in enumerate(graph.operations)}
    groups.sort(key=lambda group: op_order.get(id(group[0][0]), len(op_order)))
    validate_coarse_tile_groups(groups)
    reject_nested_loops(groups, "span-overflow coarse tiling")
    request_loop_nodes(
        graph,
        tile_groups(
            graph,
            groups=groups,
            group_idx_offset=group_idx_offset,
        ),
    )


def apply_planner_tilings(
    graph: GraphLowering,
    groups: list[tuple],
    dim_hint_assignments: Sequence[tuple[Operation, list]],
) -> None:
    """Tile ``groups`` with the planner's tilings.

    The span-overflow pass calls this before work division. Under CP-SAT
    ``scratchpad_planning`` calls it instead: for the groups the solve cannot
    take, before the solve, and for the others if the solve fails. Work division
    has been deferred by then (``defer_work_division``), so the ops the tiling adds join
    the deferred set, as they would have if the pass had added them. Before
    work division nothing is deferred, and nothing joins.
    """
    if not groups:
        return
    from ..work_division import deferred_work_division

    before = {op.get_name() for op in graph.operations}
    _tile_planner_groups(graph, groups, dim_hint_assignments)
    deferred_work_division(graph).update(
        op.get_name()
        for op in graph.operations
        if op.get_name() not in before
        and isinstance(op, ComputedBuffer)
        and isinstance(op.data, (Pointwise, Reduction))
    )
