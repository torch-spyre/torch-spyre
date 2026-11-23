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

"""Extract cost features without printing reports or recording dump state."""

import functools
import math
from typing import Mapping, Optional, Sequence

import sympy
from torch._inductor.ir import ComputedBuffer, MutationLayoutSHOULDREMOVE, Operation
from torch._inductor.utils import clear_on_fresh_cache


from .constants import BATCH_MATMUL_OP
from .cost_model import (
    ArgTraffic,
    OpFeatures,
    _matmul_axes_for_split_cost,
    _select,
    max,
)
from .loop_facts import enclosing_loops, in_built_node, is_looped
from .loop_queries import LoopProgram
from .logging_utils import get_logger, warn_once
from .pass_counters import COUNTERS, DEVICE_COORDINATES_REQUESTS
from .pass_utils import (
    _build_indirect_store_subs,
    apply_splits_from_index_coeff,
    device_coordinates,
    iteration_space_from_op,
    loop_var_ranges_from_dim_hints,
    op_read_writes,
    trip_count_estimate,
)

logger = get_logger("cost_model")


def _read_device_coordinates(src, read, op):
    """``device_coordinates(src, read, None, op=op)``, memoized on ``op`` for
    every caller.

    The result is a function of the read, the read buffer's device layout
    ``src``, and the op's WhileLoop-splice loop variables, which
    ``per_trip_index`` pins to trip zero. All three are in the key, because
    each can change while the op instance stays: a stick pass replaces a
    buffer's device layout, and loop lowering adds loop-variable hints to an
    op (``_stamp_direct_loop_info``). ``V.graph``'s size hints, which
    ``concretize_index`` reads, need no key: an op belongs to one graph.

    ``compute_coordinates`` has a memo of its own, but it declines a symbolic
    range or a dynamic size, and it sits below the index concretization and
    the stick-expression check, which the relayout shortlist would otherwise
    repeat for the same read under each of a consumer's divisions. A call that
    raises is not memoized."""
    if COUNTERS.enabled:
        COUNTERS.bump(DEVICE_COORDINATES_REQUESTS)
    memo = getattr(op, "__dict__", None)
    if memo is None:
        return device_coordinates(src, read, None, op=op)
    key = (read, src, tuple(sorted(loop_var_ranges_from_dim_hints(op), key=str)))
    cache = memo.setdefault("_ts_device_coordinates", {})
    if key not in cache:
        cache[key] = tuple(device_coordinates(src, read, None, op=op))
    return list(cache[key])


def _int(x, default: int = 1) -> int:
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


def _prod_ints(seq) -> int:
    n = 1
    for s in seq:
        n *= _int(s, 1)
    return n


def _op_name(op) -> str:
    """The op's origin-node name.

    ``dump_common`` owns the definition so this dump and the cost-expression
    dump name ops identically -- the two are joined on it. Imported inside the
    function because ``dump_common`` is the shared sink and importing it at
    module scope would close a cycle.
    """
    from .dump_common import origin_op_name

    return origin_op_name(op)


def _compute_op(op, not_pointwise: bool) -> str:
    """``OpFeatures.compute_op`` of ``op``: "<inductor op>:<dtype>" for a pointwise
    body with exactly one op besides its loads, else ""."""
    if not_pointwise:
        return ""
    try:
        used = set(op.data.inner_fn_opcount().used_ops) - {"load"}
        dtype = str(op.get_dtype()).removeprefix("torch.")
    except (AttributeError, TypeError):
        return ""
    return f"{used.pop()}:{dtype}" if len(used) == 1 else ""


def _work_slices(op, write_index, read_index, iteration_space, work_slices=None):
    """Resolve explicit or committed pre-Scheduler ownership, then transport."""
    if work_slices is not None:
        return work_slices
    ownership = getattr(op, "iteration_space_ownership", None)
    if ownership is not None:
        return ownership.work_slices
    splits = getattr(op, "op_it_space_splits", None)
    if not splits:
        return {}
    return apply_splits_from_index_coeff(
        splits, write_index, read_index, iteration_space
    )


def _resolved_work_slices(op, work_slices=None) -> dict:
    """The op's complete symbol-keyed core-split map (``{}`` when unavailable):
    the explicit candidate during LX planning, else the committed ownership."""
    try:
        rw = op_read_writes(op)
        write_index = next(iter(rw.writes)).index
        read_index = next((d.index for d in rw.reads), write_index)
        it_space = iteration_space_from_op(op)
        return _work_slices(op, write_index, read_index, it_space, work_slices) or {}
    except Exception:  # noqa: BLE001 - best-effort feature extraction
        return {}


def _cores(op, work_slices=None) -> int:
    slices = _resolved_work_slices(op, work_slices)
    return math.prod(slices.values()) if slices else 1


def _replication(index, slices: dict):
    """How many cores each load this read's bytes: the product of the op's core
    splits on iteration symbols the read index does not contain. A split on a dim
    the read indexes hands each core a different slice (no replication); a split on
    a dim it does not index puts the same slice on every core of that split. The
    symbols are the op's own iteration symbols, so indirect-access symbols in the
    index are simply never split keys. Splits may be solver symbols (co-optimizing
    path), in which case the product is a sympy expression, like ``cores``."""
    if index is None or not slices:
        return 1
    try:
        present = set(getattr(index, "free_symbols", ()) or ())
    except Exception:  # noqa: BLE001 - best-effort feature extraction
        return 1
    return math.prod(split for sym, split in slices.items() if sym not in present)


def _real_layout(layout):
    """The layout the write actually lands in. A ``MutationLayoutSHOULDREMOVE`` op
    writes into ANOTHER buffer, and the device size and the scratchpad allocation are
    stamped on that target's ``FixedTiledLayout``, never on the wrapper -- which
    defines neither attribute nor ``__getattr__``, so reading them off it silently
    yields ``None``. One step, as upstream assumes (``stride``/``storage_size``
    delegate to ``real_layout()`` unguarded); ``get_buffer()`` unwraps views and boxes.
    """
    if isinstance(layout, MutationLayoutSHOULDREMOVE):
        try:
            return layout.real_layout()
        except Exception as exc:  # noqa: BLE001 - best-effort feature extraction
            target = getattr(layout, "target", None)
            name = getattr(target, "name", None) or type(target).__name__
            warn_once(
                logger,
                f"mutation-target:{name}",
                "cannot resolve the buffer a mutating op writes into (%s: %s); its "
                "write keeps the logical-dims / HBM answer, so the target's stick "
                "padding goes under-counted and its LX residency ignored",
                name,
                exc,
            )
            return layout
    return layout


def _mem_of_layout(layout) -> str:
    alloc = getattr(_real_layout(layout), "allocation", None)
    if isinstance(alloc, dict) and "lx" in alloc:
        return "lx"
    return "hbm"


def _device_dims(layout):
    """Stick-padded DEVICE dims (e.g. [4, 512, 64]) from a committed FixedTiledLayout
    -- the TRUE shape that moves (sticks are 64 fp16 elems; a row of N rounds up to
    ceil(N/64)*64). None when the device layout isn't available (use logical instead).
    """
    dl = getattr(_real_layout(layout), "device_layout", None)
    ds = getattr(dl, "device_size", None) if dl is not None else None
    if not ds:
        return None
    try:
        return [_int(x, 1) for x in ds]
    except Exception:  # noqa: BLE001 - symbolic/unresolved
        return None


def _input_traffic(name: str):
    """(mem, dims, elems, logical) for a read buffer -- ``dims`` is the device (stick)
    shape, ``logical`` the torch shape, ``elems`` the device product (logical fallback
    if the device layout isn't committed). So a reduction's reduced input is naturally
    full-sized, with no reduction_size scaling. Returns (None, None, None, None) if the
    buffer can't be resolved (caller falls back)."""
    try:
        from torch._inductor.virtualized import V

        buf = V.graph.get_buffer(name)
        if buf is not None:
            layout = buf.get_layout()
            dims = _device_dims(layout)
            logical = [_int(x, 1) for x in buf.get_size()]
            elems = _prod_ints(dims) if dims else _prod_ints(logical)
            return _mem_of_layout(layout), (dims if dims else logical), elems, logical
    except Exception:  # noqa: BLE001 - graph inputs / unresolved
        pass
    return None, None, None, None


class LoopProgramRequired(LookupError):
    """An op in a built loop node was priced without its graph's ``LoopProgram``.

    A ``LookupError``, like the ``KeyError`` ``LoopProgram`` raises for an op it
    does not hold, so the allocator's best-effort handlers (``ValueError``,
    ``RuntimeError``, ``TypeError``) cannot turn a missing program into a
    silently unpriced solve."""


def _loop_features(
    op, program: LoopProgram | None, stands_in_for: Operation | None = None
):
    """(loop_trip, tiles_reduction_dim, tiles_output_dim) for one op.

    ``loop_trip`` is ``program.executions_estimate(stands_in_for or op)``, the
    product of the trip counts of the loops the op is placed in, member or not.
    ``stands_in_for`` is the op the graph holds when ``op`` is a projected stand-in
    for it, which runs where that op runs. Without a program, an op in a built loop
    node raises :class:`LoopProgramRequired`; any other op answers from a one-op
    program, the product over its pending levels, and 1 if it has none. The tiling
    flags always come from ``op``'s membership (``loop_facts.enclosing_loops``):
    tiles_reduction_dim = some level's ``tiled_reduction_dims`` is non-empty
    (reduction-dim tiling); tiles_output_dim = some level's ``tiled_dims`` is
    non-empty (output / pointwise-dim tiling). NOTE the fill/combine ops are in the
    same loops but tile NEITHER (both empty), so their accumulators stay fixed
    (factor L); a genuinely tiled op's args advance (factor 1)."""
    levels = enclosing_loops(op)
    subject = op if stands_in_for is None else stands_in_for
    if program is None:
        if in_built_node(subject):
            raise LoopProgramRequired(
                f"{subject.get_name()}: in a built loop node; pass the LoopProgram "
                "of its graph"
            )
        program = LoopProgram([subject])
    trip = program.executions_estimate(subject)
    if not levels:
        return max(1, trip), False, False
    return (
        max(1, trip),
        any(bool(level.tiled_reduction_dims) for level in levels),
        any(bool(level.tiled_dims) for level in levels),
    )


def _tiled_symbols_per_level(op):
    """Per NESTING LEVEL, the set of loop symbols that level tiles.

    ``LoopMember`` stores the tiled dims as HOST-RANGE indices, one list per level
    (``loop_tiled_dims`` for output dims, ``loop_tiled_reduction_dims`` for reduction
    dims), while the index expressions are written in iteration-space symbols. The
    iteration space SKIPS unit-size ranges, so a host index must be mapped through the
    non-unit ranges to reach the right symbol -- the same ``host_to_it`` correction
    ``spyre_kernel.py`` applies when it builds ``tiled_syms``.

    Returns ``[(trip, {symbols}), ...]`` outermost-first, or ``[]`` when the op is not
    coarse-tiled.

    IR-verified on ``mm_nested_m_k`` (M outer, K inner)::

        loop_count               = [2, 4]
        loop_tiled_dims          = [[0], []]      # level 0 tiles output dim 0 -> i0
        loop_tiled_reduction_dims= [[],  [0]]     # level 1 tiles reduction dim 0 -> r0_0
    """
    loops = enclosing_loops(op)
    counts = [level.trip_count for level in loops]
    out_lv = [list(level.tiled_dims) for level in loops]
    red_lv = [list(level.tiled_reduction_dims) for level in loops]
    n_levels = len(loops)
    if not n_levels:
        return []
    try:
        data = op.data
        ranges = list(getattr(data, "ranges", []) or [])
        rranges = list(getattr(data, "reduction_ranges", []) or [])
        it_syms = list(iteration_space_from_op(op).keys())
    except Exception:  # noqa: BLE001 - best-effort feature extraction
        return []

    # host-range index -> iteration-space position, skipping unit-size ranges.
    def _host_to_it(rs, offset):
        m, pos = {}, offset
        for host_idx, r in enumerate(rs):
            if _int(r, 1) != 1:
                m[host_idx] = pos
                pos += 1
        return m, pos

    out_map, n_out = _host_to_it(ranges, 0)
    red_map, _ = _host_to_it(rranges, n_out)

    levels = []
    for lv in range(n_levels):
        syms = set()
        declared = 0
        for h in out_lv[lv] if lv < len(out_lv) else []:
            declared += 1
            p = out_map.get(_int(h, -1))
            if p is not None and p < len(it_syms):
                syms.add(it_syms[p])
        for h in red_lv[lv] if lv < len(red_lv) else []:
            declared += 1
            p = red_map.get(_int(h, -1))
            if p is not None and p < len(it_syms):
                syms.add(it_syms[p])
        trip = trip_count_estimate(counts[lv]) if lv < len(counts) else 1
        # ``declared`` is kept separate from ``syms`` so the two ways a level can end up
        # with no symbols are not conflated: an op that tiles NOTHING at this level
        # (declared == 0) is loop-invariant there and every arg repeats, whereas a level
        # whose declared dims could not be resolved to symbols is unknown and must not
        # be guessed. See _loop_factor_for_index.
        levels.append((trip, syms, declared))
    return levels


def _dep_index(dep):
    """A dependency's index, or None for one without (``StarDep`` raises, ``WeakDep``
    has no attribute)."""
    try:
        return dep.index
    except (AttributeError, NotImplementedError):
        return None


def _level_loop_vars(op, levels) -> list:
    """The ``for_each_tile`` loop variable of each level of ``levels``, or ``None``.

    The ``for_each_tile`` lowering stamps one ``LoopMember`` level per nesting
    level, outermost first, and appends one ``DimHint(loop_var, loop_var_range=trip)``
    per level in the same order, so the i-th hint carrying a ``loop_var_range`` (read
    through ``loop_var_ranges_from_dim_hints``) is the loop variable of level i.  Each
    variable is paired to its level by position and its range is checked against the
    level's trip count; pairing by trip count alone would give two nested loops of
    equal trip count each other's variable.  When the hint count and the level count
    differ (the loop info also comes from another source) nothing is paired, which
    keeps the previous price; a debug line records it.
    """
    loop_vars = list(loop_var_ranges_from_dim_hints(op).items())
    if len(loop_vars) != len(levels):
        if loop_vars:
            logger.debug(
                "%s: %d for_each_tile loop variables for %d loop levels; "
                "loop-variable reads keep the tiled-dim price",
                getattr(op, "get_name", lambda: "?")(),
                len(loop_vars),
                len(levels),
            )
        return [None] * len(levels)
    return [
        var if _int(var_range, -1) == trip else None
        for (trip, _syms, _declared), (var, var_range) in zip(levels, loop_vars)
    ]


def _loop_var_advances(index, loop_vars) -> list[bool]:
    """Per level: does a dependency at ``index`` advance with that level's loop?

    Only a level with a paired loop variable can say yes, by the lowering's own rule:
    the address advances iff the index has a nonzero coefficient on the loop
    variable (the tiled dims of every level are handled by ``_loop_factor_for_index``
    itself).  A loop variable that is merely a free symbol of the index does not
    advance the address; the tested example is the synthetic index
    ``4096*FloorDiv(u0, 2)`` (coefficient 0).
    """
    advances = []
    for lv, var in enumerate(loop_vars):
        if var is None:
            advances.append(False)
        else:
            try:
                advances.append(sympy.sympify(index).coeff(var) != 0)
            except Exception:  # noqa: BLE001 - best-effort feature extraction
                advances.append(False)
    return advances


def _loop_factor_for_index(index, levels, advances=None) -> int:
    """How many times traffic at ``index`` is transferred over the whole loop nest.

    An operand is re-transferred at a level whose tiled symbols do NOT appear in its
    index (it is re-entered at the same address each iteration of that level), and is
    walked -- transferred once in total -- at a level whose tiled symbol it does carry.
    So the multiplier is the PRODUCT over levels::

        factor = prod( trip[L] if index has no tiled symbol of level L else 1 )

    A single per-op scalar cannot express this: ``mm_nested_m_k``'s OUTPUT advances at
    level 0 (its index has ``i0``) and repeats at level 1 (no ``r0_0``), giving 1*4 = 4,
    while its B operand does the opposite, giving 2*1 = 2. IR-verified factors for that
    op at t=4 are out=4, A=1, B=2 -- the extractor previously emitted 1/1/1.

    ``advances`` (optional, one bool per level, from ``_loop_var_advances``) marks the
    levels at which the arg's address advances with a ``for_each_tile`` loop variable
    rather than a tiled dim of this op -- one expert's slice of an expert bank, one KV
    page -- so the arg is walked there too.
    """
    if not levels:
        return 1
    try:
        free = set(getattr(index, "free_symbols", None) or ())
    except Exception:  # noqa: BLE001
        return 1
    factor = 1
    for lv, (trip, syms, _declared) in enumerate(levels):
        if advances is not None and advances[lv]:
            continue
        # An arg REPEATS at a level whenever that level's tiled symbols are absent from
        # its index -- for EITHER reason:
        # * the level tiles nothing this op has (`coarse_tile_fill` / `_combine`, whose
        # level names a dim they do not iterate), or * the level tiles a dim this
        # arg's address does not depend on (matmul B under M-tiling). Both mean the same
        # physical thing: the op re-enters the same address each iteration of that
        # level. An earlier version guarded this with `if syms`, which silently dropped
        # the first case and under-counted one K-tiled bundle 552 MB -> 216 MB, moving
        # the control op from -6.3 % to -64.2 %.
        if not (syms & free):
            factor *= trip
    return factor


def _tiled_flag(counts):
    """Whether any of ``counts`` actually tiles its axis (is > 1): a bool when
    the counts are concrete, else a sympy condition over the solver's
    tile-count symbols (``CoreDivisionBuffer.sym_tile_counts``)."""
    flag = sympy.Or(*(sympy.Gt(count, 1) for count in counts))
    if flag in (sympy.true, sympy.false):
        return bool(flag)
    return flag


def _candidate_tiling(op, tiling: Mapping):
    """Tiling features of an UNTILED op under a candidate coarse tiling.

    ``tiling`` maps the op's own loop variables to the trip count of the loop
    that tiles them -- the tiling sibling of ``work_slices``, and like it keyed
    on iteration symbols, with counts that may be the solver's symbols. Returns
    ``(levels, loop_trip, tiles_reduction_dim, tiles_output_dim, output_tiles)``,
    ``levels`` in :func:`_tiled_symbols_per_level`'s form: one level per tiled
    variable, which is enough for :func:`_loop_factor_for_index`, whose factor
    is a product over levels and so does not depend on their nesting order.
    ``output_tiles`` is the product of the counts on output variables.

    A variable the write index does not carry is a reduction variable. The two
    flags are conditions rather than bools when a count is symbolic, since the
    candidate the solver picks may leave that axis untiled (count 1).

    The op must not already be coarse-tiled: its enclosing loops would describe a
    second loop nest this cannot compose with.
    """
    if is_looped(op):
        raise ValueError(
            f"candidate tiling given for {op.get_name()}, which is already coarse-tiled"
        )
    write_index = next(iter(op_read_writes(op).writes)).index
    out_syms = write_index.free_symbols
    out_counts = [count for sym, count in tiling.items() if sym in out_syms]
    red_counts = [count for sym, count in tiling.items() if sym not in out_syms]
    levels = [(count, {sym}, 1) for sym, count in tiling.items()]
    return (
        levels,
        math.prod(tiling.values()),
        _tiled_flag(red_counts),
        _tiled_flag(out_counts),
        math.prod(out_counts),
    )


def _tile_count(index, tiling: Optional[Mapping]):
    """Tiles a candidate ``tiling`` cuts the buffer at ``index`` into: the
    product of the counts on the loop variables the index carries (1 for none,
    or with no candidate tiling)."""
    if not tiling or index is None:
        return 1
    free = getattr(index, "free_symbols", None) or ()
    return math.prod(count for sym, count in tiling.items() if sym in free)


def _per_tile_elems(elems, is_lx, tiles):
    """``elems`` as a candidate-tiled buffer reports them, matching a committed
    tiling: an LX buffer is allocated per tile, an HBM buffer keeps its full
    extent. ``is_lx`` and ``tiles`` may each be symbolic."""
    if tiles == 1 or is_lx is False:
        return elems
    if is_lx is True:
        return elems / tiles
    return elems * (1 - is_lx) + elems / tiles * is_lx


def _row_split(op, default: int, work_slices=None) -> int:
    """Core split of the ROW (partition) device dim = the output var with the largest
    write-index coefficient (the outer/row dim; the stick dim has the smallest). Used so
    ``tile_rows_per_core`` divides by the cores actually on the rows, not total cores --
    they differ once the planner splits columns instead (extreme tiling). ``default``
    (usually total cores) on any failure -> the prior all-cores-on-rows behavior.
    """
    try:
        rw = op_read_writes(op)
        write_index = next(iter(rw.writes)).index
        read_index = next((d.index for d in rw.reads), write_index)
        it_space = iteration_space_from_op(op)
        readable = _work_slices(op, write_index, read_index, it_space, work_slices)
        out_vars = [
            (abs(int(write_index.coeff(s))), s)
            for s in it_space
            if write_index.coeff(s) != 0
        ]
        if not out_vars:
            return default
        out_vars.sort(key=lambda t: t[0])  # largest coeff = row (outer) dim
        return max(1, int(readable.get(out_vars[-1][1], default)))
    except Exception:  # noqa: BLE001 - best-effort feature extraction
        return default


def _contiguous_device_run(
    coords, dims, iteration_space, work_slices, *, stick_planes=False
):
    """Elements in a core's contiguous input run, or None if not provable.

    The access's affine axes do not depend on the work division, only the run
    does, so the axes are derived once per access (:func:`_device_run_axes`
    is memoized) however many divisions ask.
    """
    found = _device_run_axes(
        tuple(coords), tuple(dims), tuple(iteration_space.items()), stick_planes
    )
    if found is None:
        return None
    axes, renames = found
    work_slices = dict(work_slices)
    for symbol, plane in renames:
        work_slices[plane] = work_slices.pop(symbol, 1)
    run, extent = sympy.Integer(1), 1
    inner_whole = sympy.true
    for stride, symbol, size in axes:
        if stride != extent:
            break
        split = work_slices.get(symbol, 1)
        # Once an inner dimension is split, outer axes introduce gaps.
        run = sympy.Piecewise(
            (sympy.Integer(extent) * size / split, inner_whole), (run, True)
        )
        inner_whole = sympy.And(inner_whole, sympy.Eq(split, 1))
        extent *= size
    # Concrete splits fold the run to a constant. Return it as an ``int`` so the
    # cost model prices it with Python arithmetic rather than sympy's.
    return int(run) if run.is_Integer else run


@clear_on_fresh_cache
@functools.lru_cache(maxsize=1 << 14)
def _device_run_axes(coords: tuple, dims: tuple, space_items: tuple, stick_planes):
    """The affine axes of a device access, innermost first, as ``(stride,
    symbol, size)``, and the ``(dim, stick plane)`` symbol renames the work
    slices need; ``None`` if the access is not provably affine with a
    stride-one axis. ``space_items`` is the iteration space's ``(symbol,
    size)`` items, in order.

    Memoized: a pure function of its arguments, which reads no graph state, so
    an answer holds for every caller in every graph.

    Flatten the *device* access, not the host index. Adjacent stick-plane and
    stick coordinates cancel back into an affine index; a real transpose within
    the stick planes does not, and is deliberately left unmodelled. Walking the
    affine axes from stride one outward coalesces an axis only when every inner
    axis is unsplit and fully contiguous. Candidate splits may be symbolic.

    ``stick_planes`` measures the burst a DMA issues over the source's own
    layout instead (deeptools accumulates stick volume innermost-out over the
    operand's dims): a stick plane walks as its own axis, and a dim the read
    does not index is skipped. The transport term keeps the default, which
    leaves a transpose within the stick planes unmodelled.
    """
    from torch.utils._sympy.functions import FloorDiv, ModularIndexing

    iteration_space = dict(space_items)
    index = sum(c * math.prod(dims[i + 1 :]) for i, c in enumerate(coords))
    index = sympy.sympify(index).replace(FloorDiv, lambda a, b: sympy.floor(a / b))
    index = index.replace(
        ModularIndexing, lambda a, b, c: sympy.Mod(sympy.floor(a / b), c)
    )
    # A dim wider than a stick reaches the device as floor(d/s) and Mod(d, s).
    # Name the two parts, d = s*q + r, so a stick plane that is not adjacent to
    # its stick still walks as two affine axes; a core's share of d is whole
    # sticks (deeptools rejects a partial-stick split), so the split lands on q.
    space = dict(iteration_space)
    renames = []
    for symbol, size in iteration_space.items() if stick_planes else ():
        floors = {
            f.args[0] * symbol**-1
            for f in index.atoms(sympy.floor)
            if f.args[0].free_symbols == {symbol}
        }
        if len(floors) != 1:
            continue
        (scale,) = floors
        stick = 1 / scale
        if not (stick.is_Integer and stick > 1 and sympy.sympify(size).is_Integer):
            continue
        stick, size = int(stick), int(size)
        if size % stick or size == stick:
            continue
        q = sympy.Symbol(f"{symbol}_plane", integer=True, nonnegative=True)
        r = sympy.Symbol(f"{symbol}_lane", integer=True, nonnegative=True)
        index = index.replace(sympy.floor(symbol / stick), q).replace(
            sympy.Mod(symbol, stick), r
        )
        if symbol in index.free_symbols:
            index = index.xreplace({symbol: stick * q + r})
        position = list(space)
        at = position.index(symbol)
        items = list(space.items())
        space = dict(items[:at] + [(q, size // stick), (r, stick)] + items[at + 1 :])
        renames.append((symbol, q))
    index = sympy.expand(
        index.replace(sympy.Mod, lambda a, b: a - b * sympy.floor(a / b))
    )
    iteration_space = space
    axes = []
    remainder = index
    for symbol, size in iteration_space.items():
        stride = index.coeff(symbol)
        # A dim this read does not walk (a broadcast or a reduction's other
        # operand) cannot shorten its run.
        if stick_planes and stride == 0 and symbol not in index.free_symbols:
            continue
        if (
            not stride.is_Integer
            or stride <= 0
            or not sympy.sympify(size).is_Integer
            or size <= 0
        ):
            return None
        axes.append((int(stride), symbol, int(size)))
        remainder -= stride * symbol
    # What remains is the base offset. An enclosing loop's trip variable may
    # survive in it (a for_each_tile body read pins only its own loop var); an
    # offset moves the run, never shortens it. Only iteration symbols matter.
    if remainder.free_symbols & set(iteration_space):
        return None
    axes.sort(key=lambda a: a[0])
    if not axes or axes[0][0] != 1:
        return None
    return tuple(axes), tuple(renames)


def _transport_read_geometry(op, work_slices=None):
    """(per-core input run in bytes, elements per invocation), else unknown.

    The calibrated transports have an affine DL16 device read, with or without
    a stick-axis swap. Do not mistake logical order, unavailable ownership, another
    device dtype, or a non-affine gather for that physical access pattern.
    """
    try:
        from torch._inductor.virtualized import V
        from torch_spyre._C import DataFormats

        if (
            work_slices is None
            and getattr(op, "iteration_space_ownership", None) is None
            and not getattr(op, "op_it_space_splits", None)
        ):
            return None, None
        rw = op_read_writes(op)
        if len(rw.reads) != 1 or len(rw.writes) != 1:
            return None, None
        read, write = next(iter(rw.reads)), next(iter(rw.writes))
        src = _real_layout(V.graph.get_buffer(read.name).get_layout()).device_layout
        dst = _real_layout(op.get_layout()).device_layout
        if any(dl.device_dtype != DataFormats.SEN169_FP16 for dl in (src, dst)):
            return None, None
        it_space = iteration_space_from_op(op)
        src_coords = _read_device_coordinates(src, read, op)
        slices = _work_slices(op, write.index, read.index, it_space, work_slices)
        run = _contiguous_device_run(src_coords, src.device_size, it_space, slices)
        if run is None:
            return None, None
        return run * op.get_dtype().itemsize, math.prod(
            int(size) for size in it_space.values()
        )
    except Exception:  # noqa: BLE001 - best-effort feature extraction
        logger.debug("transport geometry unavailable", exc_info=True)
        return None, None


def _split_stick_axes(coords, iteration_space, work_slices, candidates):
    """Rewrite a symbol the layout splits into stick plane and stick offset as two
    axes, else None.

    A default 2-D layout puts whole stick planes outermost (``[K/64, T, 64]``), so a
    read of ``K`` lands in two non-adjacent device dims, ``floor(k/64)`` and
    ``k mod 64``. Those do not cancel into one affine index, yet each is affine in
    its own axis: ``k = 64*k_hi + k_lo``. A core's slice of ``k`` stays whole
    sticks only if every split of ``k`` divides its plane count; the split is
    checked at every candidate of the caller's legal menu and at its own value when
    concrete; any failure (or a symbolic split without a menu) declines.
    """
    from torch.utils._sympy.functions import FloorDiv, ModularIndexing

    coords = [
        sympy.sympify(c)
        .replace(FloorDiv, lambda a, b: sympy.floor(a / b))
        .replace(ModularIndexing, lambda a, b, c: sympy.Mod(sympy.floor(a / b), c))
        for c in coords
    ]
    divisors: dict = {}
    for c in coords:
        for atom in c.atoms(sympy.floor, sympy.Mod):
            if isinstance(atom, sympy.Mod):
                symbol, divisor = atom.args
            else:
                (arg,) = atom.args
                symbol = next(iter(arg.free_symbols), None)
                divisor = 1 / arg.coeff(symbol) if symbol is not None else None
                if symbol is None or arg != symbol / divisor:
                    return None
            if symbol not in iteration_space or not (
                sympy.sympify(divisor).is_Integer and divisor > 1
            ):
                return None
            divisors.setdefault(symbol, set()).add(int(divisor))
    if not divisors:
        return None
    space, slices = dict(iteration_space), dict(work_slices)
    for symbol, found in divisors.items():
        size = int(space.pop(symbol))
        if len(found) != 1 or size % next(iter(found)):
            return None
        (stick,) = found
        split = slices.pop(symbol, 1)
        # Every candidate of the menu, so the symbolic objective and each concrete
        # candidate decline together; never a price for some candidates only.
        values = [candidate.get(symbol, 1) for candidate in candidates or ()]
        if isinstance(split, (int, sympy.Integer)):
            values.append(split)
        elif not values:
            return None
        planes = size // stick
        if not all(
            isinstance(v, (int, sympy.Integer)) and v > 0 and planes % v == 0
            for v in values
        ):
            return None
        hi = sympy.Dummy(f"{symbol}_plane", integer=True)
        lo = sympy.Dummy(f"{symbol}_stick", integer=True)
        coords = [
            c.xreplace(
                {sympy.floor(symbol / stick): hi, sympy.Mod(symbol, stick): lo}
            ).xreplace({symbol: stick * hi + lo})
            for c in coords
        ]
        space[hi], space[lo] = planes, stick
        slices[hi], slices[lo] = split, 1
    return coords, space, slices


def _operand_device_run(coords, dims, iteration_space, work_slices, candidates):
    """(elements in a core's contiguous run of one operand, symbols it indexes),
    else None.

    ``_contiguous_device_run`` for one input of a multi-input op. An iteration
    symbol the operand's index does not carry (a matmul weight's token dim) is not
    one of its axes, so it is left out rather than taken as a reason to decline; a
    size-1 symbol carries no elements. The operand's footprint per invocation is the
    product of the remaining symbols' extents.
    """
    present = set().union(*(sympy.sympify(c).free_symbols for c in coords))
    unit = {s: sympy.S.Zero for s, size in iteration_space.items() if size == 1}
    coords = [sympy.sympify(c).xreplace(unit) if unit else c for c in coords]
    space = {
        s: size for s, size in iteration_space.items() if s in present and s not in unit
    }
    run = _contiguous_device_run(coords, dims, space, work_slices)
    if run is None:
        split = _split_stick_axes(coords, space, work_slices, candidates)
        if split is None:
            return None
        run = _contiguous_device_run(split[0], dims, split[1], split[2])
        if run is None:
            return None
    return run, space


def _operand_read_geometry(op, dep, work_slices, candidate_work_slices=None):
    """(per-core input run in bytes, elements per invocation) of one matmul
    input, else (None, None).

    The same proof as ``_transport_read_geometry``, for a read of an op with
    several inputs: an fp16 (SEN169) device layout, per-trip coordinates (a
    ``for_each_tile`` variable is a per-trip offset, pinned as code generation
    pins it), a provable affine run. The footprint is this read's own elements per
    trip, not the op's iteration space. A non-affine gather, an indirect index or
    another device dtype is unknown, and the read keeps its previous price.
    """
    try:
        from torch._inductor.virtualized import V
        from torch_spyre._C import DataFormats

        if (
            work_slices is None
            and getattr(op, "iteration_space_ownership", None) is None
            and not getattr(op, "op_it_space_splits", None)
        ):
            return None, None
        if getattr(dep, "ranges", None) is None:
            return None, None
        src = _real_layout(V.graph.get_buffer(dep.name).get_layout()).device_layout
        if src is None or src.device_dtype != DataFormats.SEN169_FP16:
            return None, None
        it_space = iteration_space_from_op(op)
        slices = _resolved_work_slices(op, work_slices)
        found = _operand_device_run(
            _read_device_coordinates(src, dep, op),
            src.device_size,
            it_space,
            slices,
            candidate_work_slices,
        )
        if found is None:
            return None, None
        run, axes = found
        return run * op.get_dtype().itemsize, math.prod(
            int(size) for size in axes.values()
        )
    except Exception:  # noqa: BLE001 - best-effort feature extraction
        logger.debug("operand read geometry unavailable", exc_info=True)
        return None, None


def _batch_symbols(op, rw, it_space) -> set:
    """Iteration symbols of a batched matmul's batch dims: written, and read by
    both operands. A plain matmul has none (M, N and K each miss one of the
    three), and so does a 3d-2d projection, whose weight has no batch dim."""
    reads = list(rw.reads)
    if len(reads) != 2 or len(rw.writes) != 1:
        return set()
    indices = [_dep_index(dep) for dep in reads]
    write_index = _dep_index(next(iter(rw.writes)))
    # Unknown dependencies cannot prove a batch axis. Do not silently drop
    # one and classify the remaining reads as a complete pair of operands.
    if write_index is None or any(index is None for index in indices):
        return set()
    indexed = [index.free_symbols for index in indices]
    return {
        symbol
        for symbol, size in it_space.items()
        if symbol in write_index.free_symbols
        and all(symbol in symbols for symbols in indexed)
        and sympy.sympify(size).is_Integer
        and int(size) > 1
    }


def _read_run_bytes(op, read, work_slices=None, per_batch=False):
    runs = _read_runs_bytes(op, read, work_slices, include_batch=per_batch)
    return runs[1 if per_batch else 0]


def _read_runs_bytes(op, read, work_slices=None, *, include_batch=False):
    """Plain and per-batch contiguous read runs in bytes, or None if unproven.

    The burst a core's DMA can issue for this operand: the run ends at the
    innermost split axis or a physical stride gap. Same geometry as
    ``_transport_read_geometry``, for any single read of any op, so the burst
    pricing reaches matmul operands and pointwise inputs too.

    ``include_batch`` also measures the run inside one batch element of a batched
    matmul (``_batch_symbols``), which the kernel loads one at a time: every
    batch dim counts as split down to one element. A value cache stored
    cache-position-first, ``[S, H, D]``, is one contiguous run across all
    heads, but each head's ``[S, D]`` operand is ``S`` runs of ``D`` elements.
    """
    try:
        from torch._inductor.virtualized import V

        rw = op_read_writes(op)
        write = next(iter(rw.writes))
        src = _real_layout(V.graph.get_buffer(read.name).get_layout()).device_layout
        it_space = iteration_space_from_op(op)
        coords = _read_device_coordinates(src, read, op)
        slices = _work_slices(op, write.index, read.index, it_space, work_slices)
        itemsize = V.graph.get_buffer(read.name).get_dtype().itemsize

        def run_bytes(split):
            run = _contiguous_device_run(
                coords, src.device_size, it_space, split, stick_planes=True
            )
            return None if run is None else run * itemsize

        # Both estimates share the read/write trace and device coordinates.
        # Only the contiguous-run proof differs for one batch element.
        plain = run_bytes(slices)
        batch = _batch_symbols(op, rw, it_space) if include_batch else set()
        per_batch = (
            run_bytes({**slices, **{symbol: it_space[symbol] for symbol in batch}})
            if batch
            else None
        )
        return plain, per_batch
    except Exception:  # noqa: BLE001 - best-effort feature extraction
        logger.debug("read run geometry unavailable", exc_info=True)
        return None, None


def _matmul_features(
    op,
    out_elems: int,
    dtype_bytes: int,
    out_factor: int = 1,
    work_slices=None,
):
    """(macs, rows_per_core, cols_per_core, a_bytes, b_bytes, k_split, m_split, n_split).

    ``macs`` = the TOTAL multiply-accumulates the op performs across the WHOLE coarse
    loop, never a per-iteration slice. That distinction used to leak into the feature
    file: ``out_elems`` comes from the committed device layout and ``k_size`` from
    ``reduction_ranges``, and when the coarse loop tiles the REDUCTION dim each iteration
    sees only ``K/loop_trip``, so the raw product came out ``TOTAL/loop_trip``. When the
    loop tiles only an OUTPUT dim the output buffer is full-extent and the raw product is
    already the total. The consumer (cost_model.predict_ops) multiplies nothing by
    ``loop_trip``, so the reduction-tiled ops were under-counting compute by up to 16x.

    The scale is ``out_factor``: how many times the op's output buffer is produced over
    the whole loop nest, the write's own loop factor from ``extract_op_features``.  The
    raw product ``out_elems * K`` is one pass over the output buffer, so the work of the
    whole nest is that product times the number of passes:

    * output-tiled loop: the buffer is full-extent and walked once -> 1;
    * reduction-tiled loop: the write has no reduction variable, so the same output
      tile is produced every trip with ``K / trips`` each time -> ``trips``;
    * per-trip body op of a ``for_each_tile`` loop (one expert's MLP, one attention
      step over a KV page), re-writing the same buffer each trip -> ``trips``;
    * per-trip body op writing its own slice of a stacked buffer (``out[u0, m, n]``
      into ``[E, T, N]``): the buffer already holds every trip -> 1.  This is the
      write-index form the factor handles; whether a lowered body ``batchmatmul``
      reaches that write is not established (its test is synthetic);
    * nested loops: the product over levels (``mm_nested_m_k`` -> 4).

    The factor is per level, so a nest that tiles at one level and not another is
    priced at each level by what that level does.

    ``rows_per_core`` = M/m (drives pt_eff + A re-read),
    ``cols_per_core`` = N/n (drives B re-read). ``a_bytes`` = |A| = M*K, ``b_bytes`` =
    |B| = K*N (device dtype). ``k_split``/``m_split``/``n_split`` = the K/M/N core splits.
    M/N/K + splits are recovered from the iteration space: reduction (K) vars have coeff 0
    in the write index. Among the OUTPUT vars the batch is EXCLUDED -- a 3D [B,M,N] bmm
    output puts the batch at the LARGEST write-index coeff, so the old "largest coeff = M"
    mis-picked batch as M for B>=2 (rows_per_core came out as the batch size). M/N are taken
    from the named-dim map when present (work_div-hinted runs) else from the two smallest
    coeffs (M the larger, N the stick/inner). Falls back to zeros/1 on any failure -> the
    model drops the spill (safe for the validated balanced regime).
    """
    data = getattr(op, "data", None)
    k_size = _prod_ints(getattr(data, "reduction_ranges", None) or [])
    # One pass over the output buffer, times the passes over the whole loop nest.
    macs = out_elems * k_size * out_factor
    rows_per_core = cols_per_core = 0.0
    a_bytes = b_bytes = 0
    k_split = m_split = n_split = 1
    try:
        rw = op_read_writes(op)
        write_index = next(iter(rw.writes)).index
        read_index = next((d.index for d in rw.reads), write_index)
        it_space = iteration_space_from_op(op)
        readable = _work_slices(op, write_index, read_index, it_space, work_slices)
        if readable:
            out_vars = []
            for s in it_space:
                wc = write_index.coeff(s)
                if wc != 0:
                    out_vars.append((abs(int(wc)), s))
                else:  # reduction (K) dim -> contributes to the K-split
                    k_split *= max(1, readable.get(s, 1))
            if out_vars:
                # Identify M (row/outer) and N (stick/inner), EXCLUDING batch. Prefer
                # the exact named-dim map (present on work_div-hinted runs); else drop
                # the largest-coeff var(s) as batch and take M/N from the two smallest
                # coeffs.
                m_sym = n_sym = None
                wdli = getattr(op, "work_div_loop_info", None)
                if wdli:
                    for _, s in out_vars:
                        names = wdli.get(s, ())
                        if m_sym is None and "M" in names:
                            m_sym = s
                        elif n_sym is None and "N" in names:
                            n_sym = s
                if m_sym is None or n_sym is None:
                    ordered = sorted(out_vars, key=lambda t: t[0])  # ascending by coeff
                    mn = ordered[
                        :2
                    ]  # two smallest = (N, M); larger-coeff vars are batch
                    m_sym = mn[-1][1]
                    n_sym = mn[0][1] if len(mn) >= 2 else None
                m_size = _int(it_space[m_sym], 1)
                n_size = _int(it_space[n_sym], 1) if n_sym is not None else 1
                m_split = max(1, readable.get(m_sym, 1))
                n_split = max(1, readable.get(n_sym, 1)) if n_sym is not None else 1
                if m_size:
                    rows_per_core = m_size / m_split
                if n_size:
                    cols_per_core = n_size / n_split
                a_bytes = m_size * k_size * dtype_bytes
                b_bytes = k_size * n_size * dtype_bytes
            elif write_index.is_number:
                # Constant write index: every output dim is size 1 ([1, K] @ [K, 1]).
                rows_per_core = cols_per_core = 1.0
                a_bytes = b_bytes = k_size * dtype_bytes
    except Exception:  # noqa: BLE001 - best-effort feature extraction
        rows_per_core = cols_per_core = 0.0
        a_bytes = b_bytes = 0
        k_split = m_split = n_split = 1
    return (
        macs,
        rows_per_core,
        cols_per_core,
        a_bytes,
        b_bytes,
        k_split,
        m_split,
        n_split,
    )


def _hbm_pattern(op, is_reduction: bool, out_dims) -> str:
    """Access-pattern effective-BW tag, read straight from the LoopLevel IR.

    Reuses the same "a var's coefficient in the write vs read index" decode ``_cores``
    uses for the matmul K-dim (stick var = coeff 1; reduced var = coeff 0 in the write):
      "stick_scatter": a device dim <64 sits just INSIDE the 64-stick -- a cat on a
          partition dim (cat0 device_size [...,2,64]) -> fine sub-stick interleave (slow).
      "restickify"   : the WRITE stick var is READ with coeff != 1 -> the stick dim is
          remapped (transpose) -- less turnaround, faster.
      "reduce_outer" : a REDUCED var is READ with coeff != 1 -> the reduction runs across
          rows/outer, not within the stick (sumcol).
    "" -> ordinary contiguous access; the default bw_peak + turnaround applies.
    """
    try:
        rw = op_read_writes(op)
        write_index = next(iter(rw.writes)).index
        it_space = iteration_space_from_op(op)

        def _c(idx, s) -> int:
            try:
                return int(idx.coeff(s))
            except Exception:  # noqa: BLE001
                return 0

        read_syms: set = set()
        for dep in rw.reads:
            ri = getattr(dep, "index", None)
            if ri is not None:
                read_syms |= getattr(ri, "free_symbols", None) or set()
        out_vars = [s for s in it_space if _c(write_index, s) != 0]
        stick = [s for s in it_space if _c(write_index, s) == 1]  # kept inner/stick var
        reduced = [s for s in it_space if _c(write_index, s) == 0]  # reduced-away vars
        # A CONCAT copies its input into an output dim absent from the read index (the
        # concat "which-copy" var, read-coeff 0). cat0 (concat on a PARTITION dim)
        # wedges a small (<64) device dim just inside the 64-stick -> fine sub-stick
        # interleave. (Gated on the concat dim so a mere permutation like
        # transpose_outer -- whose small outer dim also lands at [-2] -- is NOT mistaken
        # for it.)
        concat = any(s not in read_syms for s in out_vars)
        if (
            concat
            and out_dims
            and len(out_dims) > 3
            and 0 < _int(out_dims[-2], 64) < 64
        ):
            return "stick_scatter"
        for dep in rw.reads:
            ri = getattr(dep, "index", None)
            syms = getattr(ri, "free_symbols", None) or set()
            if ri is None:
                continue
            # reduce_outer: a REDUCED var read with coeff != 1 (across rows/outer) WHILE
            # a stick dim is kept in the output (sumcol). A full reduction to a scalar
            # (sumall) keeps no stick -> stays default (it is fast, not cross-row).
            if is_reduction:
                if stick and any(s in syms and abs(_c(ri, s)) > 1 for s in reduced):
                    return "reduce_outer"
            # restickify: the WRITE stick var is READ with coeff != 1 (transpose).
            elif any(s in syms and _c(ri, s) not in (0, 1) for s in stick):
                return "restickify"
        return ""
    except Exception:  # noqa: BLE001 - best-effort feature extraction
        return ""


def _per_core_run(view, device_dims) -> tuple:
    """(contiguous device elements one core owns per run, split of the dim that
    bounds it) for a PerCoreView over ``device_dims``.

    The view's ``work_slice_dims`` is keyed by DEVICE-dim index, so the innermost
    (largest-index) split dim bounds each core's contiguous run at
    ``(device_dims[d] // split) * prod(device_dims[d+1:])``. Validated against real
    plans: logical [8,256,512] lays out as [256,8,8,64], a ``{B:4,M:2}`` hint gives
    view ((0,2),(2,4)) -> (8//4)*64 = 128 elements (256 B), the geometry the
    relayout cost law was fitted at.
    """
    splits = dict(view.work_slice_dims)
    if not splits:
        return _prod_ints(device_dims), 1
    d = max(splits)
    inner = _prod_ints(device_dims[d + 1 :]) or 1
    return (device_dims[d] // splits[d]) * inner, splits[d]


def governing_run_split(source_view, destination_view, device_dims) -> tuple:
    """(run_elems, split) of the FINER of the two views - the side the law keys on.

    Governing side = smaller per-core run; on a run tie the LARGER split (at
    equal run the higher split measured ~3.6x slower). Direction-symmetric, as
    the fitted law requires (8.721 vs 8.701 us with the pair reversed). Shared
    by the extractor here and the solver's candidate enumeration
    (``lx_relayout.solver_relayout_pair_cost``) so the two paths cannot drift.
    """
    src = _per_core_run(source_view, device_dims)
    dst = _per_core_run(destination_view, device_dims)
    return min(src, dst, key=lambda t: (t[0], -t[1]))


def relayout_cost_features(
    source_view,
    destination_view,
    num_cores,
    device_dims,
    out_elems,
    dtype_bytes,
    *,
    destination_num_cores=None,
) -> OpFeatures:
    """One feature vector for candidate pricing and committed-copy reporting.

    Core counts describe the physical transfer domains, not the copy's loop
    split product: a full replica has an unsplit loop on many physical cores.
    ``out_elems`` counts the unique physical tensor, including padding, once.
    Preserve the existing estimate on the smaller physical domain. Replicated
    destinations do not multiply that tensor size; this remains a permutation-
    based estimate, not a calibrated model of replicated receive traffic.
    At fixed run and split, the smaller count charges more than the larger
    count. This does not establish an upper bound on measured transfer time.
    """
    run_elems, split = governing_run_split(source_view, destination_view, device_dims)
    return OpFeatures(
        name="lx_relayout",
        is_reduction=False,
        out_elems=out_elems,
        cores=num_cores,
        dtype_bytes=dtype_bytes,
        args=[],
        is_lx_relayout=True,
        relayout_cores=min(num_cores, destination_num_cores or num_cores),
        relayout_run_elems=run_elems,
        relayout_split=split,
    )


def _relayout_features(op, out_dims, dtype_bytes):
    """The certified relayout's shared price features, or None for another op.

    The materialization registry is the authority: an op is a relayout copy iff the
    scratchpad planner registered it (``graph._spyre_lx_relayout_copies``), so a plan
    the allocator or scheduler later demoted never reaches here as a relayout. The
    governing geometry is the FINER of the plan's two views (smaller per-core run);
    the term's law is direction-symmetric (measured: 8.721 vs 8.701 us reversed), so
    which side is source does not matter. Both physical core domains come from
    the same plan that supplied the solver's candidate price.
    """
    try:
        from torch._inductor.virtualized import V

        from .scratchpad.lx_relayout import materialized_lx_relayouts

        registry = materialized_lx_relayouts(V.graph)
        if not registry:
            return None
        # The registry records the COPY BUFFER's name (materialize_lx_relayouts
        # stores ``copy.get_name()``, e.g. "buf2"); ``get_operation_name()`` is the
        # op name ("op2"), so match on the buffer name.
        name = op.get_name()
        plan = next(
            (p for copy_name, p in registry.values() if copy_name == name), None
        )
        if plan is None:
            return None
        features = relayout_cost_features(
            plan.source_view,
            plan.destination_view,
            plan.num_cores,
            out_dims,
            _prod_ints(out_dims),
            dtype_bytes,
            destination_num_cores=plan.destination_view.num_cores,
        )
        if features.relayout_run_elems <= 0 or features.relayout_split <= 0:
            return None
        return features
    except Exception as exc:  # noqa: BLE001 - a diagnostic feature must not sink a compile
        # Deliberately broad, but never silent: a regression in the registry
        # lookup (say an AttributeError from a PerCoreView refactor) must not
        # masquerade as "no relayouts found" forever.
        _relayout_logger().debug(
            "relayout feature extraction failed for %s: %r", op.get_name(), exc
        )
        return None


def _graph_boundary_names() -> tuple[set, set] | None:
    """(graph input names, graph output names) of the graph being lowered.

    ``None`` when there is no active ``V.graph`` (the extractor also runs from offline
    tooling, and ``build_report`` is unit-testable without a ``GraphLowering``). The
    callers leave every arg unstamped in that case, so ``ArgTraffic.is_boundary`` falls
    back to the naming convention -- stamping ``False`` instead would be taken as an
    authoritative "not a boundary arg" and would silently disable the external-input
    de-duplication in ``_fused_hbm_bytes`` as well.
    """
    try:
        from torch._inductor.virtualized import V

        return set(V.graph.graph_input_names), set(V.graph.get_output_names())
    except Exception:  # noqa: BLE001 - best-effort feature extraction
        return None


def _writes_graph_output(op, graph_outputs: set) -> bool | None:
    """Whether ``op``'s write is the externally-visible write of a graph output.

    Not simply ``op.get_name() in graph_outputs``: a ``MutationLayoutSHOULDREMOVE`` op
    writes into ANOTHER buffer, and it is that target -- not the op's own name -- that
    the graph returns.

    ``None`` when the op cannot be read, meaning UNKNOWN. ``False`` is authoritative
    "interior write", and unlike the input side an output arg has no naming-convention
    fallback to recover from a wrong one -- it would silently free the store under
    residency, which is exactly the under-charge of #4271. Unknown is not silent
    either: nothing downstream can tell the two apart, so this is where it is said.
    """
    try:
        if op.get_name() in graph_outputs:
            return True
        layout = op.get_layout()
        if isinstance(layout, MutationLayoutSHOULDREMOVE):
            return layout.get_buffer().get_name() in graph_outputs
    except Exception as exc:  # noqa: BLE001 - best-effort feature extraction
        name = getattr(op, "name", None) or type(op).__name__
        warn_once(
            logger,
            f"graph-output-stamp:{name}",
            "cannot tell whether %s writes a graph output (%s); its store is left "
            "unstamped and priced as interior traffic, so LX residency will free "
            "bytes the graph boundary still moves",
            name,
            exc,
        )
        return None
    return False


def _stored_elems(it_space: dict, stick_vars: dict, out_elems: int) -> int | None:
    """Elements a store writes, from its loop nest, or None to keep the committed
    charge. Counted from the nest, not the flat index: a row loop reaching the
    index only through an indirect slot symbol has no coefficient there.
    ``stick_vars`` maps stick symbols to elements per stick, with ``it_space``
    counting them in sticks (the ``adjust_it_space_for_sticks`` form), so each row
    pads on its own: 3 x 100 fp16 is 384, not one flat 320.
    """
    if not it_space:
        return None
    elems = 1
    for _, extent in it_space.items():
        if getattr(extent, "free_symbols", None):
            return None
        elems *= _int(extent, 0)
    for sym, elems_per_stick in stick_vars.items():
        if sym in it_space:
            elems *= elems_per_stick
    if elems <= 0 or elems >= out_elems:
        return None
    return elems


def _unit_stride_stick_var(stick_expr, elems_per_stick):
    """The stick variable a store's coordinate proves, or None to keep the
    committed charge.

    Only a unit-stride form counts: a bare symbol, or ``Mod(symbol, eps)``.
    ``Mod(3*d1, 64)`` and ``Mod(d1 + 5, 64)`` pass the generic stick-expression
    helper but are strided / offset stores whose rows do not start at stick 0,
    so per-row rounding would not be the physical store. A constant proves no
    stick variable at all, so there would be nothing to pad.
    """
    if isinstance(stick_expr, sympy.Mod):
        inner, modulus = stick_expr.args
        return inner if inner.is_symbol and modulus == elems_per_stick else None
    return stick_expr if stick_expr.is_symbol else None


def _indirect_write_elems(op, out_elems: int) -> int | None:
    """Traffic of an indirect mutation's store, or None to keep the committed
    whole-destination charge (a mutation's buffer IS its destination). Admits one
    indirect write whose stick coordinate is a unit-stride stick variable (see
    _unit_stride_stick_var) -- the geometry where each row's stored elements start
    at stick 0, so per-row rounding is the physical store. Strided or offset
    stick coordinates, symbolic ranges, and unknown or column-dependent slot
    loads keep the committed charge.
    """
    try:
        if not isinstance(op.get_layout(), MutationLayoutSHOULDREMOVE):
            return None
        rw = op_read_writes(op)
        writes = list(rw.writes)
        if len(writes) != 1 or not writes[0].is_indirect():
            return None
        dep = writes[0]
        from .work_division import (
            TensorDep,
            _resolve_layout,
            adjust_it_space_for_sticks,
        )

        td = TensorDep(dep, _resolve_layout(op))
        stl = td.layout.device_layout
        stick_var = _unit_stride_stick_var(td.device_coords[-1], stl.elems_per_stick())
        if stick_var is None:
            return None
        try:
            it_space = iteration_space_from_op(op)
        except Exception:  # noqa: BLE001 - non-pointwise store: its own loops
            it_space = dict(dep.ranges)
        # Modulo can hide a stride of eps + 1; check the full access as well.
        if (
            stick_var not in it_space
            or stick_var in (dep.index - stick_var).free_symbols
        ):
            return None
        # A slot chosen separately for each column breaks contiguous rows.
        # The existing helper's unresolved placeholders still contain tmpN;
        # require actual index loads expressed in known loop variables.
        slots, _ = _build_indirect_store_subs(op)
        for symbol in dep.index.free_symbols - set(dep.ranges):
            load = slots.get(symbol)
            if not isinstance(load, sympy.Indexed):
                return None
            # Check all uses if the same index buffer is read more than once.
            indices = [read.index for read in rw.reads if read.name == load.base.name]
            if not indices or any(
                stick_var in index.free_symbols
                or not index.free_symbols <= set(dep.ranges)
                for index in indices
            ):
                return None
        adjusted, stick_vars = adjust_it_space_for_sticks(it_space, [td])
        return _stored_elems(adjusted, stick_vars, out_elems)
    except Exception:  # noqa: BLE001 - best-effort feature extraction
        return None


def _relayout_logger():
    from .logging_utils import get_inductor_logger

    return get_inductor_logger("dump_cost_model")


def _has_partitioning_candidate(index, candidate_work_slices) -> bool:
    """Whether the caller's legal menu contains a split of this read's index.

    The menu is already filtered by the existing division machinery. Inspect it,
    do not manufacture candidates from shape or infer them from the current split.
    Unknown indices, absent menus and symbolic factors provide no positive proof.
    """
    indexed: set[sympy.Symbol] = getattr(index, "free_symbols", set())
    return any(
        symbol in indexed and isinstance(factor, (int, sympy.Integer)) and factor > 1
        for candidate in candidate_work_slices or ()
        for symbol, factor in candidate.items()
    )


def extract_op_features(
    op,
    work_slices=None,
    *,
    program: LoopProgram | None = None,
    stands_in_for: Optional[Operation] = None,
    is_lx: Optional[Mapping[str, bool]] = None,
    sym_tiling: Optional[Mapping] = None,
    sym_padding: Optional[Mapping] = None,
    candidate_work_slices: Optional[Sequence[Mapping[sympy.Symbol, int]]] = None,
) -> OpFeatures:
    """Build OpFeatures for one ComputedBuffer op (best-effort).

    ``work_slices`` is a complete symbol-keyed candidate division during LX
    planning. Otherwise committed pre-scheduler ownership is used, falling back
    to legacy coefficient-keyed Scheduler transport after finalization.

    ``is_lx`` supplies each arg's residency (symbolic or concrete) by buffer
    name, such as a relayout candidate's forced placement. A name missing from
    it falls back to the buffer's committed layout.

    ``sym_tiling`` is a candidate coarse tiling of the (untiled) op during LX
    planning: loop variable -> trip count, concrete or the solver's symbols, as
    ``work_slices`` is for the core split (see :func:`_candidate_tiling`).
    ``sym_padding`` goes with it: output loop variable -> how much further
    than the device extent the candidate tiling runs the op along the dim it
    tiles, a ratio of at least 1, concrete or ``1 + padding / device extent``
    over the solver's padding symbols (``CoreDivisionBuffer.sym_paddings``),
    which stay small enough for CP-SAT's products. A count that does not
    divide its range makes every tile ``ceil(extent / count)`` long, so the
    last runs into padding (#741 stage 2): the op computes and writes that much
    more output. Its reads need no such scaling, since a source it advances
    through must already hold the padded extent, and is priced at its own.
    Otherwise the op's committed loops supply the tiling flags (membership,
    ``enclosing_loops``) and ``program`` the trip count
    (``LoopProgram.executions_estimate``); the caller builds it from the operations
    tree. The op's sizes are then the whole loop's, not one tile's, so each LX arg
    is cut to its per-tile size, as a committed tiling allocates it; an HBM arg
    keeps its full extent either way. Without a program, an op in a built loop node
    raises :class:`LoopProgramRequired`, and any other op answers from a one-op
    program.

    ``stands_in_for`` is the op the graph holds when ``op`` is a projected stand-in
    for it, such as a direct read from ``project_transport_read_copies``: the
    stand-in runs where that op runs, so the trip is asked of it, never of the
    stand-in, which the program does not hold. The tiling flags stay on ``op``,
    which inherits the original's membership.

    ``candidate_work_slices`` is the caller's existing legal menu on this op's
    symbol basis, held constant across symbolic and concrete candidate evaluation.
    It supplies positive evidence for the loop-delivery estimate's applicability.
    Without it that estimate is omitted, including in standalone diagnostic calls;
    the extractor never re-enumerates divisions or treats one chosen split as a menu.

    Each arg is also stamped with ``is_boundary``: whether ITS traffic crosses the
    graph boundary, resolved against the arg's own role, so a buffer that is both a
    graph input and a graph output (a returned view of an input; a mutated input that
    is returned) needs no special case.
    """
    is_lx = is_lx or {}
    boundary = _graph_boundary_names()
    graph_inputs, graph_outputs = boundary if boundary is not None else (None, None)
    data = getattr(op, "data", None)
    is_reduction = getattr(data, "reduction_type", None) is not None
    if sym_tiling:
        _levels, loop_trip, tiles_red_dim, tiles_out_dim, output_tiles = (
            _candidate_tiling(op, sym_tiling)
        )
    else:
        loop_trip, tiles_red_dim, tiles_out_dim = _loop_features(
            op, program, stands_in_for
        )
        _levels = _tiled_symbols_per_level(op)
    # An arg ADVANCES (factor 1, walks the full tensor once across tiles) when this op
    # tiles a dim the arg traverses: an OUTPUT (pointwise) dim -> all args advance; a
    # REDUCTION dim -> only the reduced input advances. An arg is FIXED (factor L,
    # re-accessed each iteration) when this op tiles neither but shares the loop -- a
    # combine's accumulator / a per-tile partial. (fill/combine: loop_tiled_dims and
    # loop_tiled_reduction_dims are both empty, so out/red are False -> factor L.)
    is_tiled_red = is_reduction and tiles_red_dim
    dtype_bytes = _int(getattr(op.get_dtype(), "itemsize", 2), 2)
    out_size = list(op.get_size())
    # TRUE I/O sizes come from the committed DEVICE layout (sticks), not the torch
    # logical shape -- a row of N fp16 rounds up to ceil(N/64)*64, and reduction/
    # broadcast operands carry their own device size.
    out_dims = _device_dims(op.get_layout()) or out_size
    out_elems = _prod_ints(out_dims)

    slices = _resolved_work_slices(op, work_slices)
    cores = math.prod(slices.values()) if slices else 1

    # Cross-core ring combine: work division splits OUTPUT dims first, then the reduced
    # axis with leftover cores -> the reduced axis is split only when out_elems < cores.
    # Approx k as the cores not absorbed by the output (refine if rung 11 needs it).
    reduction_cores = 1
    if is_reduction:
        reduction_cores = max(1, cores // max(1, out_elems))

    out_is_lx = is_lx.get(
        op.name,
        _mem_of_layout(op.get_layout()) == "lx",
    )

    # Per-level loop structure, shared by the output's loop factor (which also scales a
    # matmul's work) and every read's (see the PER-ARG comment below). ``_levels`` is
    # set above, from the committed loops or the candidate tiling.
    _loop_vars = _level_loop_vars(op, _levels) if _levels else []
    _rw = None
    try:
        _rw = op_read_writes(op)
        _write_index = next(iter(_rw.writes)).index
    except Exception:  # noqa: BLE001 - best-effort feature extraction
        _write_index = None
    if _levels and _write_index is not None:
        _write_advances = _loop_var_advances(_write_index, _loop_vars)
        out_factor = _loop_factor_for_index(_write_index, _levels, _write_advances)
    else:  # in no loop (or unreadable index) -> the pre-existing behaviour
        out_factor = _select(tiles_out_dim, 1, loop_trip)

    # Matmul (batchmatmul reduction): compute-bound -> extra additive compute term. Pull
    # MACs (M*N*K), the per-core M tile (pt_eff), and the K-split k (-> reduction_cores,
    # so the existing combine term becomes the PSUM ring). Non-matmul ops keep is_matmul
    # False and the generic reduction_cores above.
    is_matmul = getattr(data, "reduction_type", None) == BATCH_MATMUL_OP
    matmul_macs, matmul_rows_per_core, matmul_cols_per_core = 0, 0.0, 0.0
    matmul_a_bytes = matmul_b_bytes = 0
    matmul_m_split = matmul_n_split = 1
    if is_matmul:
        (
            matmul_macs,
            matmul_rows_per_core,
            matmul_cols_per_core,
            matmul_a_bytes,
            matmul_b_bytes,
            k_split,
            matmul_m_split,
            matmul_n_split,
        ) = _matmul_features(
            op,
            out_elems,
            dtype_bytes,
            # A candidate-tiled op is still untiled: one pass over its output
            # already covers the whole K.
            1 if sym_tiling else out_factor,
            work_slices,
        )
        reduction_cores = k_split

    # Per-core per-tile pass-row height for the UNDERFILL derate -- only for OUTPUT-dim
    # (pointwise) tiling (a reduction's tiny output has no pass-row height). The "rows"
    # is the partition device dim (out_dims[-2]); an HBM full-buffer output reports the
    # UNTILED height, so divide by loop_trip to recover the per-tile slice, whereas an
    # LX intermediate is already allocated per-tile. Then divide by the ROW-dim core
    # split -- NOT total cores: at extreme tiling the planner may split COLUMNS instead
    # (rows/tile < col-sticks), leaving each core a full row tile (no underfill). 0.0 =
    # N/A -> no derate.
    tile_rows_per_core = 0.0
    if len(out_dims) >= 2:
        # Row extent from the LOGICAL shape, not the device shape. ``out_dims[-2]`` is
        # the row count only for a rank-2 tensor, whose device layout is rank-3. A
        # rank-3 or rank-4 tensor has a rank-4/5 device layout in which [-2] is a
        # degenerate or batch axis: a rank-4 flash tensor [1,4,1024,128] lays out as
        # [4,1024,2,1,64], so [-2] is 1, and a rank-3 bmm output [2,1024,1024] lays out
        # as [1024,16,2,64], so [-2] is the batch (2). Both then divide by loop_trip and
        # the core split, producing sub-unity "rows per core" -- 0.008 on flash -- which
        # drove coarse_underfill_eff to ~0.007 and inflated the memory term 60-248x.
        # ``logical[-2]`` is the row extent at every rank. Verified equal to the old
        # value on all 1177 recorded rank-2 tiled ops, so this changes nothing that was
        # previously modelled; it only repairs rank>=3. Same class of mistake, and the
        # same fix, as _matmul_features' batch-dim exclusion above.
        rows = (out_size[-2] if len(out_size) >= 2 else 0) or out_dims[-2]
        if sym_tiling:
            # A candidate-tiled op is still untiled, so its output's rows are the
            # whole loop's in LX and HBM alike: the per-tile slice is rows / output
            # tiles. Not loop_trip, which also counts reduction tiles.
            rows = rows / output_tiles
        else:
            # full-buffer alloc: per-tile slice is rows / loop_trip. A bool
            # residency must enter as 0/1: a dynamic row count is a sympy
            # Symbol, which does not multiply with a Python bool.
            lx = int(out_is_lx) if isinstance(out_is_lx, bool) else out_is_lx
            rows = rows / loop_trip * (1 - lx) + rows * lx
        # `loop_trip > 1` is guaranteed by the branch condition; `_row_split` can in
        # principle return 0 if a split map ever records one, and this term is a
        # diagnostic -- a ZeroDivisionError here would take down a compile for a number
        # nothing depends on. Guard locally rather than rely on the caller's condition.
        split = _row_split(op, cores, work_slices) or 1
        tile_rows_per_core = _select(tiles_out_dim, rows / split, 0.0)

    # PER-ARG, PER-LEVEL loop factors. An operand is re-transferred at a nesting level
    # whose tiled symbol its index does NOT contain, and walked (transferred once) at a
    # level whose symbol it does; the multiplier is the product over levels. See
    # `_loop_factor_for_index`.
    #
    # This replaces two PER-OP scalars that could not express the nested case:
    #     out_factor = 1 if tiles_out_dim else loop_trip
    #     in_factor  = 1 if (tiles_out_dim or is_tiled_red) else loop_trip
    # IR-verified consequences at 4096x2048x2048, t=4 (out / A / B):
    #     matmul_k_tiling    4 / 1 / 1   -- old rule already correct (and it is the
    #                                      best-scoring coarse op, 7.9 % RMS)
    #     matmul_row_tiling  1 / 1 / 4   -- old rule gave B=1; B is invariant in M
    #     mm_nested_m_k      4 / 1 / 2   -- old rule gave 1/1/1. The OUTPUT advances at
    #                                      level 0 (index has i0) and repeats at level 1
    #                                      (no r0_0) => 1*4; B does the opposite => 2*1.
    # ``_levels``, ``_loop_vars`` and ``out_factor`` are computed above, before the
    # matmul work, which is scaled by the same ``out_factor``.
    in_factor = _select(tiles_out_dim, 1, _select(is_tiled_red, 1, loop_trip))

    # Traffic of an indirect mutation's store (see _indirect_write_elems). Symbolic
    # residency is the chooser's form and must not block it: indirect buffers are
    # never LX-resident, so is_lx is 0 in every legal solution. `out_elems` itself
    # stays the committed device size, which also sizes the compute terms.
    # A candidate-tiled op is still untiled, and its HBM output keeps the full
    # extent (see _per_tile_elems), so the store is sized whole under any
    # candidate -- `loop_trip` is then symbolic and `== 1` would always be False.
    out_write_elems = None
    if not is_reduction and (sym_tiling or loop_trip == 1) and out_is_lx is not True:
        out_write_elems = _indirect_write_elems(op, out_elems)

    # The padding an uneven candidate tiling computes and writes past the
    # output's device extent (see ``sym_padding`` above).
    out_pad = _tile_count(_write_index, sym_padding)

    args: list = []
    # Against the op's BUFFER name (and its mutation target), not the operation
    # name the output arg carries. ``None`` means unstamped, not "not a
    # boundary": no graph at all (see _graph_boundary_names), or an op
    # _writes_graph_output could not read.
    out_is_boundary = (
        None if graph_outputs is None else _writes_graph_output(op, graph_outputs)
    )
    write_elems = out_elems if out_write_elems is None else out_write_elems
    if not out_is_boundary:
        # A graph output is written to HBM in full, one tile per trip, even when
        # its tile is in LX, and that write stays charged (ArgTraffic.hbm_elems).
        # Sized per tile, it would be charged for one trip only, and more tiles
        # would always look cheaper.
        write_elems = _per_tile_elems(
            write_elems, out_is_lx, _tile_count(_write_index, sym_tiling)
        )
    # Output arg (device-sized).
    args.append(
        ArgTraffic(
            name=op.get_operation_name(),
            role="output",
            is_lx=out_is_lx,
            # `dims`/`logical` stay the destination's: they describe the buffer
            # this write lands in, while `elems` counts the bytes it moves.
            elems=write_elems * out_pad,
            dims=list(out_dims),
            logical=[int(s) if isinstance(s, sympy.Integer) else s for s in out_size],
            loop_factor=out_factor,
            is_boundary=out_is_boundary,
        )
    )
    # Input args, from the op's reads. Each read is sized by ITS OWN buffer's device
    # layout -- so a reduction's reduced input is naturally full-sized (no separate
    # reduction scaling), and a broadcast operand carries its real (one-row) size.
    # No dependencies change during feature extraction. Reuse the output snapshot,
    # retrying only if that extraction failed; keep it local to this invocation.
    try:
        reads = (_rw if _rw is not None else op_read_writes(op)).reads
    except Exception:  # noqa: BLE001
        reads = []
    n_out_vars = len(out_size)
    for dep in reads:
        name = getattr(dep, "name", "?")
        index = _dep_index(dep)
        # Broadcast heuristic: the read index references fewer loop variables than
        # the output rank -> it is loaded ONCE and reused across the broadcast dim, so
        # it is counted at its own (small) device size, not the output size. This
        # INCLUDES scalars/constants (0 loop vars, e.g. the `1.0` in `x + 1.0`): a
        # scalar is the maximally-broadcast input -- its one-load size is ~1 stick, so
        # it costs ~nothing, but it is no longer forced to exactly zero.
        broadcast = False
        try:
            n_index_vars = len(getattr(index, "free_symbols", []) or [])
            broadcast = n_index_vars < n_out_vars
        except Exception:  # noqa: BLE001
            broadcast = False
        # One verdict per read and level: does this read's address advance with
        # that level's loop variable (``_loop_var_advances``)? It sets both the
        # read's loop factor and its loop-delivery eligibility, so the two prices
        # cannot disagree about one read.
        read_advances = (
            _loop_var_advances(index, _loop_vars)
            if (_levels and index is not None)
            else []
        )
        mem, dims, in_elems, in_logical = _input_traffic(name)
        operand_geometry = (
            _operand_read_geometry(op, dep, work_slices, candidate_work_slices)
            if is_matmul and not sym_tiling and loop_trip > 1 and index is not None
            else (None, None)
        )
        if in_elems is None:  # unresolved buffer -> fallback
            # A broadcast operand with no resolvable buffer (e.g. a scalar constant)
            # is loaded once and is at most ~1 element -- do NOT inflate it to the
            # output size. Only a NON-broadcast unresolved read is conservatively
            # sized at the full output.
            if broadcast:
                dims, in_elems, in_logical = [1], 1, [1]
            else:
                dims, in_elems, in_logical = list(out_dims), out_elems, []
            inp_is_lx = False
        else:
            inp_is_lx = is_lx.get(
                name,
                mem == "lx",
            )
        # Use the same advance verdict for traffic and delivery eligibility.
        in_loop_factor = (
            _loop_factor_for_index(index, _levels, read_advances)
            if (_levels and index is not None)
            else in_factor
        )
        # Matmul consumers only: rung-G verified a pointwise broadcast operand
        # loads once per kernel, the relayout sweep measured a bmm operand loading
        # once per replicated core (cost_model.ArgTraffic).
        replication = _replication(index, slices) if is_matmul else 1
        # A replicated operand that a loop re-reads every iteration (an attention
        # K/V block under a query split) behaves as one shared load: forced query
        # splits of an SDPA scan replicating K/V 32 ways measured fastest, while the
        # per-core replica price ranked them slowest.
        if (
            is_matmul
            and not broadcast
            and isinstance(in_loop_factor, int)
            and in_loop_factor > 1
            and not (isinstance(replication, int) and replication == 1)
        ):
            broadcast = True
        read_run, batch_run = _read_runs_bytes(
            op, dep, work_slices, include_batch=is_matmul
        )
        args.append(
            ArgTraffic(
                name=name,
                role="input",
                is_lx=inp_is_lx,
                elems=_per_tile_elems(
                    in_elems, inp_is_lx, _tile_count(index, sym_tiling)
                ),
                broadcast=broadcast,
                dims=list(dims),
                logical=list(in_logical) if in_logical else [],
                loop_factor=in_loop_factor,
                is_boundary=(None if graph_inputs is None else name in graph_inputs),
                # Walked by a for_each_tile variable at some level (the loop-delivery
                # term also needs loop_factor 1 and a partitioning candidate). A
                # read walked only by a tiled dim of the op is a coarse-loop read,
                # which that term leaves out.
                # Complete stamps decide traffic at coarse levels too. Delivery
                # remains limited to levels with a paired for_each_tile variable.
                advances_with_loop_var=any(
                    advances and var is not None
                    for advances, var in zip(read_advances, _loop_vars)
                ),
                has_partitioning_candidate=_has_partitioning_candidate(
                    index, candidate_work_slices
                ),
                replication=replication,
                # Proven per-trip matmul geometry takes precedence. Otherwise
                # retain the general read-burst extraction from main.
                read_run_bytes=(
                    operand_geometry[0] if operand_geometry[0] is not None else read_run
                ),
                read_tile_elems=operand_geometry[1],
                batch_run_bytes=batch_run,
            )
        )

    _rl = _relayout_features(op, out_dims, dtype_bytes)

    hbm_pattern = "" if is_matmul else _hbm_pattern(op, is_reduction, out_dims)
    # A staging copy still issues the source DMA even if it is later elided into
    # its consumer. Price its physical read during planning too, not only the
    # final restickify's rewritten access. Any arithmetic op issues the same source
    # requests for its one input (the geometry proof below still demands exactly
    # one read and one write), so its read run is priced by the same law, in every
    # graph and not only inside a loop body.
    try:
        is_transport = data is not None and not is_reduction
        compute_read = (
            data is not None
            and is_transport
            and set(data.inner_fn_opcount().used_ops) != {"load"}
        )
    except (AttributeError, TypeError):
        is_transport = compute_read = False
    transport_read_run_bytes, transport_tile_elems = (
        _transport_read_geometry(op, work_slices) if is_transport else (None, None)
    )

    features = OpFeatures(
        name=_op_name(op),
        compute_op=_compute_op(op, is_reduction or is_matmul),
        is_reduction=is_reduction,
        out_elems=out_elems,
        out_pad=out_pad,
        cores=cores,
        dtype_bytes=dtype_bytes,
        args=args,
        reduction_cores=reduction_cores,
        loop_trip=loop_trip,
        tiles_output_dim=tiles_out_dim,
        tiles_reduction_dim=is_tiled_red,
        tile_rows_per_core=tile_rows_per_core,
        is_matmul=is_matmul,
        matmul_macs=matmul_macs,
        matmul_rows_per_core=matmul_rows_per_core,
        matmul_cols_per_core=matmul_cols_per_core,
        matmul_a_bytes=matmul_a_bytes,
        matmul_b_bytes=matmul_b_bytes,
        matmul_m_split=matmul_m_split,
        matmul_n_split=matmul_n_split,
        hbm_pattern=hbm_pattern,
        transport_read_run_bytes=transport_read_run_bytes,
        transport_tile_elems=transport_tile_elems,
        transport_compute_read=bool(compute_read and transport_tile_elems),
        is_lx_relayout=_rl is not None,
        relayout_cores=_rl.relayout_cores if _rl is not None else 0,
        relayout_run_elems=_rl.relayout_run_elems if _rl is not None else 0,
        relayout_split=_rl.relayout_split if _rl is not None else 0,
        # The byte-count check defines which store geometry gets the rate estimate.
        is_indirect_store=out_write_elems is not None,
    )
    if is_matmul:
        axes = _matmul_axes_for_split_cost(features)
        if axes is not None and axes[-1]:
            # Shared-weight matmuls multicast each physical operand slice to
            # its consumers. The per-core replica law was measured on true
            # BMMs; applying it here charges a shared HBM fetch repeatedly.
            # Reuse the execution model's classification, not buffer names or
            # graph boundaries. Coarse-loop rereads remain in loop_factor.
            for arg in args:
                if arg.role == "input":
                    arg.broadcast = True
    return features


def extract_features(operations: list, *, program: LoopProgram) -> list:
    """Build OpFeatures for every ComputedBuffer op in ``operations``.

    ``program`` is required: it supplies the loop trips and must be built from
    the operations tree. ``operations`` is the flat list of its ops, which holds
    no loop nodes, so a program built from it would answer 1 for ops that are
    members of a built loop."""
    feats = []
    for op in operations:
        if isinstance(op, ComputedBuffer):
            try:
                feats.append(extract_op_features(op, program=program))
            except Exception:  # noqa: BLE001 - skip ops we can't model
                continue
    return feats
