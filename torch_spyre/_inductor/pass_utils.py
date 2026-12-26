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

import io
from collections.abc import Iterable
import itertools
import math
from contextlib import contextmanager
from contextvars import ContextVar
import dataclasses
import functools
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    TypeVar,
    Union,
)

if TYPE_CHECKING:
    from .propagate_layouts import PropArg

import regex
import torch
import sympy
from sympy import Expr, Symbol
from torch._inductor.ir import (
    Buffer,
    ComputedBuffer,
    FixedLayout,
    IRNode,
    Layout,
    Loops,
    MutationLayoutSHOULDREMOVE,
    Operation,
    Pointwise,
    Reduction,
    ReinterpretView,
    Scan,
    Scatter,
    StorageBox,
    TensorBox,
)
from torch._inductor.ops_handler import DefaultHandler, WrapperHandler
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.graph import GraphLowering
from torch._inductor.utils import sympy_index_symbol, sympy_subs
from torch.utils._sympy.functions import FloorDiv
from torch._inductor.dependencies import (
    MemoryDep,
    ReadWrites,
    is_indirect,
)
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet
from torch_spyre._C import (
    ElementArrangement,
    SpyreTensorLayout,
    get_elem_in_stick,
)
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.op_spec import IndirectAccess, TensorWorkDivision

from . import config
from .core_mapping import (
    CompletedReduction,
    PerCoreView as PerCoreView,
    core_to_slice_mapping,
    decompose_fused_split_view,
    owner_slots,
    split_reduction_dim,
)
from .constants import (
    ABSMAX_OP,
    CONV2D_FWD_OP,
    DEVICE_NAME,
    ELIDED_COPY_BACK_ATTR,
    INDEX_MASKING_OPS,
    INDIRECT_RELAYOUT_ATTR,
    K_FAST_REDUCTION_OPS,
    K_FAST_TOPK_OPS,
    MATMUL_REDUCTION_OPS,
    REDUCTIONS_NON_STICK_DIM_ONLY,
    RESTICKIFY_SUPPORTED_DEVICE_DTYPES,
    TOPK_OPS,
)
from .ir import FixedTiledLayout, SpyreConstantFallback
from .logging_utils import get_inductor_logger, warn_once
from .loop_facts import (
    access_advance,
    enclosing_loops,
    is_looped,
    loop_depth,
    loop_term,
    loop_variables,
    read_advances_anywhere,
    repeating_levels,
    shared_loop_depth,
)
from .loop_node import LoopNode, OpsView, all_ops, record_member, replace_op
from .pass_counters import (
    COUNTERS,
    DEVICE_COORDINATES,
    HOST_COORDINATES,
    READ_WRITES_MISSES,
    READ_WRITES_REQUESTS,
)
from .provenance import preserve_provenance
from .views import (
    AlignmentInputs,
    build_alignment_inputs,
    compute_coordinates,
    validate_stick_dims,
)


_SPYRE_METADATA_ATTRS = (
    "dim_hints",
    "work_div_loop_info",
    "iteration_space_ownership",
    "loop_member",
    "_restickify_plan",
    "_input_layout_overrides",
    # Marks the copy-in of a mutation relayout; see is_mutation_relayout_copy.
    "_mutation_relayout_copy",
    "_emit_set_layout",
    # Links a tiled reduction op to its accumulation buffer; set by
    # loop_tiling_lowering.lower_loop_tiling, read by finalize_layouts in
    # insert_restickify.py to promote accum_full to FixedTiledLayout when needed.
    "_tiled_reduction_accum_name",
    # The coordinate-mask value track_padding_value chose for the op's inputs,
    # read by SpyreKernel.load. Passes after it (insert_ea_shuffle,
    # insert_restickify) redirect reads by rebuilding the op, which must keep
    # the mask.
    "input_mask_values",
    # One immutable record shared by a for_each_tile carry's persistent
    # storage and its in-loop update operation.
    "_loop_carry_record",
    # A nested result handoff, eligible for elision after all splices resolve
    # the output proxies. Must survive the splice's consumer rewrites.
    "_nested_carry_forward",
    # Ground-truth tiled-dim tag stamped by lower_tile_dim_marker
    # (lowering.py) on a for_each_tile tile read; consumed and erased by
    # _consume_tile_dim_markers (for_each_tile_lowering.py). Must survive
    # while_loop_bridge.splice_while_loop's own redirect_computed_buffer_
    # reads calls (e.g. "redirect while_loop carry/tile reads to persistent
    # scratch"), which reconstruct the marker op before
    # _consume_tile_dim_markers ever sees it -- confirmed empirically: the
    # marker attribute was silently dropped there before this attr was
    # added to this tuple, because copy_op_metadata only copies attrs
    # listed here.
    "tile_marker_dim",
    # Stamped by lower_active_count_marker; splice_while_loops
    # (_take_active_counts) records it on the loop and removes the marker.
    "active_count_max",
    # work_division_constraints.JOINT_TILING_AND_DIVISION_ATTR, spelled out
    # since that module imports this one (through pass_utils).
    "_work_division_chosen_with_tiling",
    # loop_tiling_common.UNDIVIDED_EXTENTS_ATTR, spelled out since that module
    # imports this one. Set by _divide_ranges on an op it tiled unevenly; read
    # by _undivided_ranges, which without it would take tile * count, the
    # rounded-up extent, for the range. A rebuild of a tiled op must keep it.
    "_coarse_tile_undivided_extents",
    # Marks an element-arrangement shuffle copy inserted by insert_ea_shuffle;
    # passes find them by this tag, and must still see it after any
    # rebuild of the buffer (e.g. when its input is redirected).
    "ea_shuffle",
    # Marks a copy of a bool that unify_bool_formats widened to fp32 for a loop carry;
    # propagate_spyre_tensor_layouts restores its element order.
    "_bool_carry_widened",
    # Marks the relayout copy that feeds a gather; span-overflow planning finds
    # the copy by this tag, so a rebuild of it must keep the tag.
    INDIRECT_RELAYOUT_ATTR,
)


# Per-op layout state set by propagate_spyre_tensor_layouts and
# nonstick_dim_order.  It describes ``src``'s own output and inputs, so it is
# only valid on a rebuild of ``src`` that keeps its name, layout and body
# (``copy_op_metadata(..., layout_state=True)``).  A new op built from another
# op (a drain, a restore, an inserted copy) must not inherit it.
_SPYRE_LAYOUT_STATE_ATTRS = (
    "layouts",
    "restick_cost_fn",
    "committed_stl",
)


def copy_op_metadata(
    src: "ComputedBuffer", dst: "ComputedBuffer", *, layout_state: bool = False
) -> None:
    """Copy non-provenance Spyre pass metadata from src to dst.

    Call this whenever a pass reconstructs a ComputedBuffer to ensure
    dim_hints, work-division hint metadata, and coarse-tiling attrs are not
    silently dropped. Source provenance is owned by the helpers in
    ``provenance.py`` and is deliberately excluded from this bulk copy.

    Pass ``layout_state=True`` only when ``dst`` replaces ``src`` with the same
    name, layout and body semantics (a name-swap or body-wrap rebuild): it also
    copies the layout-propagation results in ``_SPYRE_LAYOUT_STATE_ATTRS``.
    Without it, a rebuild after ``propagate_spyre_tensor_layouts`` loses them
    and later passes fail (``KeyError`` in optimize_restickify,
    ``FixedLayout`` without ``device_layout`` in insert_restickify).
    """
    attrs: tuple[str, ...] = _SPYRE_METADATA_ATTRS
    if layout_state:
        attrs = attrs + _SPYRE_LAYOUT_STATE_ATTRS
    for attr in attrs:
        if hasattr(src, attr):
            setattr(dst, attr, getattr(src, attr))
    if getattr(src, "_loop_chain", ()):
        # ``src`` is a member of built loop nodes (they, not an attribute, hold
        # that). ``dst`` is a copy of it: when a loop_node helper places ``dst``
        # in those nodes it becomes a member that tiles what ``src`` tiles, unless
        # the pass clears this (a drain or a hoisted clone is not a member).
        dst._member_like = src  # type: ignore[attr-defined]


logger = get_inductor_logger("pass_utils")


def register_operation_after_graph_edit(graph: GraphLowering, op: Operation) -> str:
    """Register an operation after passes may have removed graph operations.

    ``GraphLowering.register_operation`` derives the next name from
    ``len(graph.operations)``.  That is safe while lowering only appends, but a
    late graph-editing pass can remove or replace operations before inserting a
    new one.  The shortened list can then point at an ``opN`` that is still in
    use, silently overwrite ``name_to_op[N]``, and leave two operations with the
    same name.  The scheduler subsequently resolves a dependency to the wrong
    producer (or to one that occurs later) and fails while computing ancestors.

    Keep upstream's naming convention, but find the first name that was never
    issued during this compile.  Checking ``name_to_op`` alone is insufficient:
    ``dedup_and_promote_constants`` pops a merged constant's entry, so its name
    appears free even though a live op still carries it.  ``_unique_operation_names``
    stamps ``_spyre_issued_op_names`` on the graph before the first registration;
    that set accumulates every name ever handed out and is never modified by
    graph-pruning passes, so freed names cannot be reissued.

    Scratchpad edits use this helper because they run late in the lowering
    pipeline, after graph-pruning passes.
    """
    assert op.operation_name is None, f"Operation registered twice: {op}"

    issued = getattr(graph, "_spyre_issued_op_names", graph.name_to_op)
    index = len(graph.operations)
    while True:
        name = graph.qualify_name(f"op{index}")
        if name not in issued:
            break
        index += 1

    graph.operations.append(op)
    graph.name_to_op[name] = op
    op.operation_name = name
    if issued is not graph.name_to_op:
        issued.add(name)
    return name


class SchedNodeArg(NamedTuple):
    dep: MemoryDep
    layout: "FixedTiledLayout"


@dataclass(frozen=True)
class AlignmentAccess:
    """One tensor access before its coordinates are normalized for codegen."""

    device_layout: Any
    index: sympy.Expr


def input_layout_for_operation(op: Operation, name: str, default: Any) -> Any:
    """Return the input descriptor every compiler phase must use for ``name``."""

    overrides = getattr(op, "_input_layout_overrides", {})
    override = overrides.get(name)
    return default if override is None else override


def is_mutation_relayout_copy(op: Operation) -> bool:
    """Whether ``op`` is the copy-in of a mutation relayout.

    Both relayout paths set this on the copy-in they insert ahead of a mutation:
    ``insert_post_mutation_restickify`` for a graph-input target and
    ``_insert_mutation_relayout_copy`` (nonstick_dim_order) for an internal one.
    Only the graph-input path also records an input-layout override, because only
    there does the copy read its input with a layout other than the input's own,
    so ask this rather than whether the op has an override.
    """
    return bool(getattr(op, "_mutation_relayout_copy", False))


def _fixed_read_layout(buf) -> "FixedTiledLayout":
    layout = buf.get_layout()
    if isinstance(layout, MutationLayoutSHOULDREMOVE):
        # Reading real_layout() through a mutation layout is only valid once
        # the target buffer's own layout is a committed FixedTiledLayout.
        # Three producers of this shape:
        #  - the copy-back elision optimization (propagate_layouts.py), which
        #    stamps ELIDED_COPY_BACK_ATTR on the producer; or
        #  - coarse_tile.py's nested output-dim + reduction-dim tiling
        #    (_lower_reduction), which mutates directly into a
        #    SpyreEmptyFallback accumulator (accum_tile) — a legitimate
        #    in-group consumer (e.g. the next outer-tile iteration's copy-in)
        #    reads that copy op's own output the same way an ordinary
        #    producer's output would be read; or
        #  - coarse_tile.py's copy_out path for a MutationLayoutSHOULDREMOVE op
        #    whose target is a locally-created graph-output buffer (e.g.
        #    copy_forced(src, c) where c is returned directly) -- _insert_copy_out's
        #    inserted coarse_tile_copy_* op reads the mutation op's own output
        #    the same way. The mutation target there is an ordinary
        #    ComputedBuffer, not a SpyreEmptyFallback, so this case is
        #    recognized by layout alone.
        mutation_target = layout.get_buffer()
        is_elided = getattr(buf, ELIDED_COPY_BACK_ATTR, False)
        is_committed_target = isinstance(mutation_target.get_layout(), FixedTiledLayout)
        if not (is_elided or is_committed_target):
            raise RuntimeError(f"unexpected mutation layout on read buffer {buf}")
        layout = layout.real_layout()
    if not isinstance(layout, FixedTiledLayout):
        raise RuntimeError(f"{buf} does not have FixedTiledLayout")
    return layout


def get_mem_deps(n: SchedulerNode) -> list[SchedNodeArg]:
    res: list[SchedNodeArg] = []
    for arg in n.read_writes.reads:
        if isinstance(arg, MemoryDep):
            buf = V.graph.get_buffer(arg.name)
            res.append(SchedNodeArg(arg, _fixed_read_layout(buf)))
    return res


def forward_valid_elements(
    stl: SpyreTensorLayout,
) -> dict[tuple[int, ...], int]:
    """Copy valid_elements from stl unchanged.

    Use when the new STL has identical geometry to the input: dtype rescale,
    element_arrangement-only change, broadcast-zero, clone, or any reshape
    that does not move which device dims belong to which host dim.
    """
    return dict(stl.valid_elements)


def reorder_valid_elements(
    stl: SpyreTensorLayout,
    new_order: list[int],
) -> dict[tuple[int, ...], int]:
    """Remap device-dim indices through a permutation.

    new_order[new_pos] = old_pos.  Use when device dims are reordered without
    changing which host dim they map to (e.g. nonstick_dim_order swaps).
    """
    inv = {old: new for new, old in enumerate(new_order)}
    return {
        tuple(sorted(inv[d] for d in key)): val
        for key, val in stl.valid_elements.items()
    }


def collapse_valid_elements(
    stl: SpyreTensorLayout,
    outer_dims: list[int],
    keep: int,
) -> dict[tuple[int, ...], int]:
    """Update valid_elements after collapsing several outer dims into one.

    outer_dims is the sorted list of device dim indices being merged; keep is
    the surviving dim (must be outer_dims[0]).  The merged dims' valid counts
    are multiplied together (they all covered the same variable, so the product
    is the total valid tile count for the new dim).  Remaining dims are
    renumbered to account for the removed indices.
    """
    remove = set(outer_dims[1:])
    # Map old dim index → new dim index after deletions.
    shift = {d: d - sum(r < d for r in remove) for d in range(len(stl.device_size))}
    new_ve: dict[tuple[int, ...], int] = {}
    merged_val = 1
    for key, val in stl.valid_elements.items():
        merged_dims = [d for d in key if d in outer_dims]
        rest = [d for d in key if d not in outer_dims]
        if not merged_dims:
            new_key = tuple(sorted(shift[d] for d in key))
            new_ve[new_key] = val
        elif not rest:
            merged_val *= val
        else:
            # A key shared with non-merged dims (e.g. the stick group (1, 3) when
            # dim 1 is merged).  The rest keeps its positions; the merged dims
            # get the remaining count, rounded up so no valid position is lost.
            rest_size = math.prod(stl.device_size[d] for d in rest)
            rest_val = min(val, rest_size)
            merged_val *= -(-val // rest_size)
            new_ve[tuple(sorted(shift[d] for d in rest))] = rest_val
    new_ve[(shift[keep],)] = merged_val
    return new_ve


def prepend_dim_valid_elements(
    stl: SpyreTensorLayout,
    new_dim_size: int,
) -> dict[tuple[int, ...], int]:
    """Add a new outermost device dimension at index 0.

    Shifts all existing dim indices by +1. The new dim at index 0 has
    new_dim_size valid elements.
    """
    return insert_dim_valid_elements(stl, 0, new_dim_size)


def insert_dim_valid_elements(
    stl: SpyreTensorLayout,
    dim: int,
    new_dim_size: int,
) -> dict[tuple[int, ...], int]:
    """Add a new device dimension at index ``dim``.

    Shifts the existing dim indices at or after ``dim`` by +1. The new dim has
    new_dim_size valid elements.
    """
    shifted = {
        tuple(d + 1 if d >= dim else d for d in key): val
        for key, val in stl.valid_elements.items()
    }
    shifted[(dim,)] = new_dim_size
    return shifted


def restickify_valid_elements(
    stl: SpyreTensorLayout,
    old_sd_outer_dim: int,
    old_sd_host_size: int,
    new_sd_outer_dim: int,
    new_sd_host_size: int,
) -> dict[tuple[int, ...], int]:
    """Update valid_elements after moving the stick to a new host dimension.

    Updates the stick group's count to new_sd_host_size and makes
    new_sd_outer_dim a standalone key with old_sd_host_size. Dims that shared a
    touched key are split out with count 1. Returns {} (valid extents unknown)
    when old == new, or when ``stl`` has no valid_elements stick group to update.
    """
    if old_sd_outer_dim == new_sd_outer_dim:
        return {}
    stick_dim = len(stl.device_size) - 1
    old_stick_key = next((k for k in stl.valid_elements if stick_dim in k), None)
    if old_stick_key is None:
        return {}
    # Fold the old outer dim into the stick group if it still holds sticks.
    stick_size = stl.device_size[stick_dim]
    new_old_outer_size = -(-new_sd_host_size // stick_size)
    if old_sd_outer_dim not in old_stick_key and new_old_outer_size > 1:
        old_stick_key = tuple(sorted(set(old_stick_key) | {old_sd_outer_dim}))
    # The new outer dim becomes standalone, so it must leave the stick key.
    old_stick_key = tuple(d for d in old_stick_key if d != new_sd_outer_dim)
    regrouped = set(old_stick_key) | {new_sd_outer_dim}
    # Split keys containing the old outer dim too, so it isn't duplicated.
    touched = regrouped | {old_sd_outer_dim}
    result = {}
    for key, val in stl.valid_elements.items():
        if touched.isdisjoint(key):
            result[key] = val
        else:
            for d in set(key) - touched:
                result[(d,)] = 1
    result[old_stick_key] = new_sd_host_size
    result[(new_sd_outer_dim,)] = old_sd_host_size
    # A standalone old outer dim left at size 1 must hold a count of 1 at most.
    if new_old_outer_size == 1 and old_sd_outer_dim not in old_stick_key:
        result[(old_sd_outer_dim,)] = 1
    return result


def op_read_writes(op: Operation) -> ReadWrites:
    """``op.get_read_writes()`` memoized on the op instance.

    ``ComputedBuffer.get_read_writes`` re-runs sympy dependency extraction on
    every call and is not cached upstream, yet its result does not depend on
    work-division metadata. Pre-scheduling passes, the scratchpad planner and
    its cost features ask for it hundreds of thousands of times per model, so it
    is cached under a private key on the op.

    The memo is filled from the layout passes onwards, so a pass that changes
    what an op reads or writes ON THE SAME INSTANCE -- swapping a load name in
    its ``inner_fn``, replacing its ``data`` -- must call
    :func:`invalidate_op_read_writes` on it right after (``insert_restickify``
    does). Rebuilding the op (``replace_computed_buffer_body``) needs nothing:
    the new instance starts unmemoized. A Spyre layout change needs nothing
    either while it leaves the host strides alone, as the stick (device layout)
    passes do; one that changes a buffer's host strides changes the indices of
    its writer's write and of every reader's read.
    """
    if COUNTERS.enabled:
        COUNTERS.bump(READ_WRITES_REQUESTS)
    rw = op.__dict__.get("_ts_cached_read_writes")
    if rw is None:
        if COUNTERS.enabled:
            COUNTERS.bump(READ_WRITES_MISSES)
        rw = op.get_read_writes()
        op.__dict__["_ts_cached_read_writes"] = rw
    return rw


def is_cpu_host_buffer(op: Operation) -> bool:
    """True for a ComputedBuffer that is not on the Spyre device.

    CPU/host buffers participate in the joint division map (as producers or
    consumers in the slicing-match) but never reside in LX and are never
    re-sliced, so they keep their committed division.
    """
    if not isinstance(op, ComputedBuffer):
        return False
    layout = op.maybe_get_layout()
    return layout is None or layout.device.type != DEVICE_NAME


def op_short_name(op: Operation) -> str:
    """Resolve an operation's short name, including fused FX origins."""

    for fx_node in (getattr(op, "origin_node", None), *getattr(op, "origins", ())):
        target = getattr(fx_node, "target", None)
        for attr in ("_opname", "__name__", "name"):
            if name := getattr(target, attr, None):
                return str(name)
    return "None"


def invalidate_op_read_writes(op: Operation) -> None:
    """Drop any memoized :func:`op_read_writes` result for ``op``.

    Call this immediately after mutating an op's dependencies in place -- e.g.
    swapping a load name in its ``inner_fn`` -- so the next
    :func:`op_read_writes` re-traces instead of returning stale reads/writes.
    The memo is keyed on the op instance and is otherwise never invalidated: its
    result is independent of work-division metadata, so a plain ownership or
    split change needs no invalidation.
    """
    op.__dict__.pop("_ts_cached_read_writes", None)


def concretize_expr(expr: Union[Expr, int]) -> int:
    """Concretize a sympy expression to a Python int.

    Used at boundaries where concrete values are required (e.g. C++
    constructors that only accept ``int``, comparison operators inside
    algorithms such as work-division and coordinate computation).

    Key invariant: only structural parameters (sizes, strides, split
    counts) are concretized.  Symbolic loop variables inside coordinate
    output expressions are never touched, so the generated coordinate
    expressions remain symbolic.

    A structural parameter that depends on a DECLARED dimension, one the caller
    moved with ``tensor.to("spyre", dynamic={d: {min, max, granularity}})``,
    resolves to that dimension's declared MAXIMUM, not to this call's hint. One
    binary has to stay valid for every size in the range, and the hint is one
    warm-up call's size. Measured: a binary built against a 320-row warm-up was
    correct at 128 and 256 and wrong at 448 and 512, relative error 3.96 and
    4.37. Over-declaring the geometry is harmless and under-declaring it is a
    silent wrong answer, which puts the maximum at the safe end. The maximum is
    the declaration's, recorded for this compile by ``declared_dims``, not a
    bound the ShapeEnv happens to know.

    This changes nothing for anyone else: a concrete expression returns early
    above, and a symbol that went dynamic by ``mark_dynamic`` alone, with or
    without a ``max=``, is not declared and still takes the hint.

    Depends on the max-strided reservation (#5179). Geometry sized from the
    maximum is only addressable because the buffer was reserved for the maximum.
    """
    if isinstance(expr, int):
        return expr
    if isinstance(expr, sympy.Integer):
        return int(expr)
    if hasattr(expr, "free_symbols") and expr.free_symbols:
        if not declared_dims_in(expr):
            return V.graph.sizevars.optimization_hint(expr)
        # Declared symbols at their maximum, anything else at its hint, so a
        # size mixing the two is still built for the declared range and the
        # undeclared part keeps the behaviour it has without this registry.
        partial = substitute_declared_max(expr)
        at_max = (
            int(partial)
            if partial.is_number
            else V.graph.sizevars.optimization_hint(partial)
        )
        # The substitution assumes the size grows with the dimension. For the
        # structural sizes this serves (an extent, a tile count, a stride
        # product) it does. Catch the ones it does not: a value at the maximum
        # below the value at this call's hint means the geometry built here
        # would not cover the call being compiled.
        hint_of = getattr(V.graph.sizevars, "optimization_hint", None)
        if hint_of is not None:
            at_hint = hint_of(expr)
            if at_max < at_hint:
                raise Unsupported(
                    f"structural size {expr} is {at_max} at the declared maximum "
                    f"of {sorted(declared_dims_in(expr))} but {at_hint} at this "
                    f"call's size, so it does not grow with the dimension and "
                    f"geometry built at the maximum would not cover this call. "
                    f"A declared dimension must enter a size monotonically."
                )
        return at_max
    return int(expr)


def trip_count_estimate(count) -> int:
    """A loop's trip count as an ``int`` (at least 1), for pricing re-reads.

    A symbolic count resolves with :func:`concretize_expr`. An unbacked count,
    or one that does not resolve, is 1.
    """
    try:
        return max(1, int(count))
    except (TypeError, ValueError):
        pass
    try:
        if free_unbacked_symbols(count):
            return 1
        return max(1, int(concretize_expr(count)))
    except Exception as e:  # noqa: BLE001 - an estimate: fall back to one trip
        warn_once(
            logger,
            f"trip_count_estimate:{type(e).__name__}",
            "trip count %s not resolved, priced as 1 trip: %r",
            count,
            e,
        )
        return 1


def estimated_transfers(levels) -> int:
    """The estimated transfer count of an access re-transferred at each of
    ``levels`` (``loop_facts.LoopLevel``): the product of each level's
    :func:`trip_count_estimate`.

    Each level is estimated on its own, then multiplied: an estimate of the
    exact product (:func:`loop_facts.access_transfers`) is not this, since one
    unresolved level would make the whole product one trip. The cost model
    (``cost_features``) and the LX planner (``scratchpad.utils``) both count
    transfers through here, so they agree on the number."""
    return math.prod(trip_count_estimate(level.trip_count) for level in levels)


def estimated_access_transfers(op: Operation, dep) -> int:
    """:func:`estimated_transfers` of the levels at which access ``dep`` of
    ``op`` does not advance (``loop_facts.repeating_levels``); 1 for an op in no
    loop.

    Raises as ``loop_facts.access_advance`` does (``Unsupported``,
    ``LoopVariablePairingError``). The caller decides what a refusal counts:
    the cost model prices every enclosing level, which over-prices; the LX
    planner counts one read, which under-admits. Each errs on its own safe
    side."""
    return estimated_transfers(repeating_levels(op, access_advance(op, dep)))


# The dimensions declared with ``tensor.to("spyre", dynamic=...)`` for the compile
# in progress, by symbol name: {name: (min, max, granularity)}. Set for the span
# of one Spyre ``compile_fx`` by ``patches.enable_spyre_context`` from the graph
# inputs that carry a reservation (``torch_spyre._C.get_reserved_dims``), before
# lowering starts, because ``concretize_expr`` is already called during
# lowering. Keyed by name because the name is what ``LoopSpec`` carries in
# ``count_symbol_bounds`` and what survives the reload.
#
# A ContextVar rather than a module global: a compile in another thread sees its
# own set, or none, never this one's.
_DECLARED_DIMS: ContextVar[dict[str, tuple[int, int, int]]] = ContextVar(
    "spyre_declared_dims", default={}
)


@contextmanager
def declared_dims(mapping: "dict[str, tuple[int, int, int]] | None"):
    """Make ``mapping`` the declared dimensions of the compile inside the block."""
    token = _DECLARED_DIMS.set(dict(mapping or {}))
    try:
        yield
    finally:
        _DECLARED_DIMS.reset(token)


def declared_dims_in(expr) -> dict[str, tuple[int, int, int]]:
    """The declared dimensions among ``expr``'s free symbols, by name."""
    if not (hasattr(expr, "free_symbols") and expr.free_symbols):
        return {}
    current = _DECLARED_DIMS.get()
    return {str(s): current[str(s)] for s in expr.free_symbols if str(s) in current}


def declared_dim_of(symbol) -> "tuple[int, int, int] | None":
    """The ``(min, max, granularity)`` declared for one symbol, or None."""
    return _DECLARED_DIMS.get().get(str(symbol))


def substitute_declared_max(expr):
    """``expr`` with every declared symbol replaced by its declared maximum.

    Undeclared symbols stay, so the caller sees what is left: nothing (a number),
    or the undeclared part to resolve its own way.
    """
    declared = declared_dims_in(expr)
    if not declared:
        return expr
    return expr.xreplace(
        {
            s: sympy.Integer(declared[str(s)][1])
            for s in expr.free_symbols
            if str(s) in declared
        }
    )


def undeclared_symbols_in(count) -> list[str]:
    """The names of ``count``'s free symbols that no declaration covers."""
    if not (hasattr(count, "free_symbols") and count.free_symbols):
        return []
    declared = declared_dims_in(count)
    return sorted(str(s) for s in count.free_symbols if str(s) not in declared)


def require_declared_count(count) -> None:
    """Refuse a symbolic loop count over a dimension nobody declared.

    A ``for_each_tile`` count only ever becomes one binary for a range when the
    operand was moved with ``tensor.to("spyre", dynamic={d: {min, max,
    granularity}})``: that reserves the buffer at the maximum and keeps the
    device layout, so one graph serves every size. A dimension that only went
    dynamic by ``mark_dynamic`` reserves nothing, its layout guard carries the
    exact size and every size recompiles anyway, so a symbolic loop over it
    would be a per-size kernel with its extent sized from a ShapeEnv bound no
    reservation backs. Measured on device, 6 November 2026: four sizes, four
    graphs. Refused here, at the one place every loop level's count passes,
    with the fix in the message.

    Raises:
        Unsupported: ``count`` has a free symbol with no declaration.
    """
    undeclared = undeclared_symbols_in(count)
    if undeclared:
        raise Unsupported(
            f"for_each_tile trip count {count} depends on {undeclared}, which "
            f'no tensor.to("spyre", dynamic=...) declaration covers. A symbolic '
            f"loop runs as one binary only over a declared dimension: move the "
            f'operand with tensor.to("spyre", dynamic={{d: {{"min": ..., '
            f'"max": ..., "granularity": ...}}}}) instead of mark_dynamic.'
        )


def declared_max_or_none(expr) -> Optional[int]:
    """``expr`` evaluated at the declared maximum of every symbol in it, or None.

    None when ``expr`` has no free symbols, or when any of them is not a declared
    dimension: a symbol that went dynamic by ``mark_dynamic`` alone is left to
    the caller's fallback (the hint for geometry, the ShapeEnv bound for a loop
    count). The structural sizes this serves are monotonic in the dimension (a
    size, a tile count, a stride product), so substituting the maximum gives the
    largest extent the geometry has to cover.
    """
    if not (hasattr(expr, "free_symbols") and expr.free_symbols):
        return None
    if not declared_dims_in(expr):
        return None
    at_max = substitute_declared_max(expr)
    if isinstance(at_max, sympy.Integer):
        return int(at_max)
    if getattr(at_max, "is_integer", False) and at_max.is_number:
        return int(at_max)
    return None


def finite_upper_or_none(expr: Expr) -> Optional[int]:
    """Return the finite upper bound for ``expr``, or ``None``.

    A declared dimension's bound is its declaration's maximum (``declared_dims``),
    whether or not the trace also carried a ``torch._check`` range for it.
    Otherwise it is the ShapeEnv's bound, usable iff it is a positive concrete
    ``sympy.Integer``; ``sympy.oo``, non-integers, and non-positive values all
    return ``None``.
    """
    at_max = declared_max_or_none(expr)
    if at_max is not None:
        return at_max
    # A mixed expression: the declared part at its maximum, the rest asked of
    # the ShapeEnv, so the declared symbol never falls back to a bound it did
    # not declare.
    vr = V.graph.sizevars.shape_env.bound_sympy(substitute_declared_max(expr))
    if isinstance(vr.upper, sympy.Integer) and vr.upper.is_finite and int(vr.upper) > 0:
        return int(vr.upper)
    return None


def decompose_tiled_count(count) -> "tuple[sympy.Symbol, int] | None":
    """Split a loop's trip count into the symbol it tiles and its tile size.

    Returns ``(symbol, tile_size)``, or None when the count is not a shape the
    loop production can produce. Only two shapes are: a tiled dimension gives
    ``shape[dim] // tile_size``, and a tile size of 1 gives the bare symbol.

    This is how the granularity is RECOVERED rather than inferred.
    ``for_each_tile(tile_size=G)`` puts G into the count itself, so reading it
    back here means the granularity a bundle declares and the step its loop
    takes come from one expression and cannot disagree.

    Both spellings of the division are accepted, at this one point. A trip count
    reaches codegen as ``FloorDiv(s, G)``, but the kernel serializer writes
    expressions as ``sympify('<str>')`` and ``str`` prints ``FloorDiv`` as
    ``(s//G)``, which sympy re-parses into ``floor(s/G)``.

    That same round trip builds a fresh ``Symbol`` without its assumptions, and
    sympy counts assumptions as part of identity, so the reloaded symbol is
    unequal to the one the scheduler saw while printing the same. **Any map that
    has to outlive the reload is keyed by ``str(symbol)``.** The symbol itself is
    returned because the scheduler needs it to query the ShapeEnv, which only
    happens before the reload.

    A count that is neither shape is read by its value instead
    (``_decompose_by_value``). A loop over an earlier loop's output with a
    smaller or non-dividing tile gets such a count, because sympy folds the
    chain: 128 then 64 gives ``2*(s//128)``, and 128 then 192 gives
    ``(2*(s//128))//3``.
    """
    found = _decompose_by_spelling(count)
    if found is None:
        found = _decompose_by_value(count)
    return found


def _decompose_by_spelling(count) -> "tuple[sympy.Symbol, int] | None":
    """The two shapes a single tiling spells: ``s // tile`` and the bare ``s``."""
    if isinstance(count, sympy.Symbol):
        return count, 1

    if isinstance(count, FloorDiv):
        numerator, denominator = count.args
    elif isinstance(count, sympy.floor):
        numerator, denominator = count.args[0].as_numer_denom()
    else:
        return None

    if isinstance(numerator, sympy.Symbol) and denominator.is_Integer:
        tile_size = int(denominator)
        if tile_size > 0:
            return numerator, tile_size
    return None


def _is_tiling_chain(expr, symbol, inside_floor: bool = False) -> bool:
    """True when ``expr`` is built only the way chained tilings build a count.

    That is the one symbol, positive whole-number factors, and floor division
    by positive whole numbers. A fraction is allowed only inside a floor, which
    makes it whole again. A sum such as ``s + 1`` never comes from tiling.
    """
    if expr == symbol:
        return True
    if expr.is_Integer:
        return int(expr) > 0
    if expr.is_Rational:
        return inside_floor and expr > 0
    if isinstance(expr, sympy.Mul):
        return all(_is_tiling_chain(arg, symbol, inside_floor) for arg in expr.args)
    if isinstance(expr, FloorDiv):
        numerator, denominator = expr.args
        return (
            denominator.is_Integer
            and int(denominator) > 0
            and _is_tiling_chain(numerator, symbol)
        )
    if isinstance(expr, sympy.floor):
        return _is_tiling_chain(expr.args[0], symbol, inside_floor=True)
    return False


def _divisor_product(expr) -> int:
    """Every divisor in ``expr`` multiplied together, once per place it occurs.

    At a size that is a multiple of this product every floor divides exactly.
    """
    product = 1
    if isinstance(expr, FloorDiv):
        product *= int(expr.args[1])
    elif expr.is_Rational:
        product *= int(expr.q)
    for arg in expr.args:
        product *= _divisor_product(arg)
    return product


def _decompose_by_value(count) -> "tuple[sympy.Symbol, int] | None":
    """Read the step of a chained tiling's trip count from its value.

    Put ``s = L*m``, with L the product of the count's divisors. Every floor
    then divides exactly and the count becomes ``a*m``: a trips per L, so the
    step is ``L // a``. That is exact at sizes that are multiples of L, and
    ``symbolic_count_bounds`` checks every declared size against it.
    """
    symbols = getattr(count, "free_symbols", None) or set()
    if len(symbols) != 1:
        return None
    (symbol,) = symbols
    if not _is_tiling_chain(count, symbol):
        return None
    period = _divisor_product(count)
    m = sympy.Dummy("m", integer=True, positive=True)
    per_period = sympy.simplify(count.subs(symbol, period * m) / m)
    if not per_period.is_Integer:
        return None
    trips = int(per_period)
    if trips <= 0 or period % trips:
        return None
    return symbol, period // trips


def _check_every_declared_size(count, symbol, step: int) -> None:
    """Refuse a count read by value that is not size / step at a declared size.

    The device runs size / step trips, so at such a size it would silently
    disagree with the count. A size off the step is left to the launch check,
    which refuses it cleanly.
    """
    declared = declared_dim_of(symbol)
    if declared is None:
        return
    lo, hi, granularity = declared
    for size in range(lo, hi + 1, granularity):
        if size % step:
            continue
        trips = int(count.subs(symbol, size))
        if trips * step != size:
            raise Unsupported(
                f"symbolic loop count {count} gives {trips} trips at the "
                f"declared size {size}, but its loop steps by {step} and would "
                f"run {size // step}. Declare {symbol} with a granularity that "
                f"is a multiple of {_divisor_product(count)}."
            )


def with_shape_env_replacements(count):
    """``count`` with the ShapeEnv's replacements applied, else unchanged.

    ``torch._check(a == b)`` lands in ``shape_env.replacements``; applying them
    makes a tied pair one symbol everywhere the count is read.
    """
    replacements = getattr(
        getattr(getattr(V.graph, "sizevars", None), "shape_env", None),
        "replacements",
        None,
    )
    if replacements and hasattr(count, "free_symbols") and count.free_symbols:
        return sympy_subs(count, replacements)
    return count


def symbolic_count_bounds(count) -> "dict[str, tuple[int, int]]":
    """``{symbol name: (max_value, tile_size)}`` for one loop's trip count.

    Resolved here, while the ShapeEnv still exists, and carried on
    ``LoopSpec.count_symbol_bounds`` because codegen also runs in a reload phase
    where it is gone. The bundle turns each entry into one
    ``!sdscbundle.input_arg<index, granularity=G, max_value=M>`` parameter and
    takes its loop bound from it.

    Keyed by NAME, not by the symbol, because the reload builds a fresh symbol
    without its assumptions. See decompose_tiled_count.

    Empty when there is nothing to carry, and the caller need not distinguish
    the reasons: a concrete count, a shape the loop production cannot produce,
    or a symbol with no declared ceiling all give ``{}``. Each leaves a kernel
    that specialises, which is a worse binary rather than a wrong one, so the
    refusal belongs at emission where the message can name the symbol.

    Raises:
        Unsupported: the count involves more than one symbol after the
            ShapeEnv's replacements are applied (what ``torch._check(a == b)``
            records, so a tied pair counts as one). The backend asserts exactly
            one per symbolic loop, so that is a check failure there rather than
            a degraded kernel here. Also when a count read by its value is
            not size / step at some declared size (_check_every_declared_size),
            because the device would run a different number of trips there.
    """
    count = with_shape_env_replacements(count)
    free_symbols = getattr(count, "free_symbols", None) or set()
    if len(free_symbols) > 1:
        raise Unsupported(
            f"symbolic loop count {count} involves {len(free_symbols)} symbols, "
            f"{sorted(map(str, free_symbols))}. A symbolic loop takes exactly "
            f"one. If these dimensions are meant to be equal, tie them with "
            f"torch._check before the region so they become one symbol."
        )

    decomposed = decompose_tiled_count(count)
    if decomposed is None:
        return {}

    symbol, tile_size = decomposed
    if _decompose_by_spelling(count) is None:
        _check_every_declared_size(count, symbol, tile_size)
    shape_env = V.graph.sizevars.shape_env
    if shape_env is None:
        return {}

    upper = finite_upper_or_none(symbol)
    if upper is None:
        # The one empty case worth saying out loud. Without a ceiling there is
        # nothing to build the geometry against, so the kernel specialises, and
        # that looks identical to never having asked for a symbolic loop.
        logger.warning(
            "[symbolic-loop] trip count %s has no finite upper bound for %s, so "
            "no bundle parameter can be emitted for it and this kernel will be "
            "size-specific. Declare the range in the traced region",
            count,
            symbol,
        )
        return {}

    logger.info(
        "[symbolic-loop] %s: symbol %s max=%d tile_size=%d",
        count,
        symbol,
        upper,
        tile_size,
    )
    return {str(symbol): (upper, tile_size)}


def max_trip_count(count) -> int:
    """The largest number of iterations one loop level can run.

    SDSC codegen multiplies a tiled tensor's per-step device advance by this to
    get that dimension's full pre-tiling extent, which is what
    ``OpSpec.tiled_symbol_trip_counts`` carries. A symbolic count has no single
    value and the extent has to be the LARGEST one, because the HBM buffer is
    reserved at the maximum and the bundle's own loop bound is what limits how
    many iterations actually run.

    So this takes the declared maximum and never the hint. Baking in one call's
    size specialises the SDSC to it while the binary claims to serve the whole
    range, and that is invisible at the warm-up size. A count over a dimension
    that only ``mark_dynamic`` made dynamic is refused first
    (``require_declared_count``), so the ShapeEnv fallback inside
    ``finite_upper_or_none`` never sizes a loop's extent here.

    NOT the same number as ``symbolic_count_bounds`` carries, which is easy to
    confuse because both are "the max". For ``FloorDiv(s, 64)`` with ``s <= 512``
    this is 8, the trip count, while the bounds carry 512, the dimension's own
    ceiling that the bundle declares as ``max_value``.

    Depends on the max-strided reservation (#5179), for the same reason
    ``concretize_expr`` does: an extent sized from the maximum is only
    addressable because the buffer was reserved for it.

    Raises:
        Unsupported: the count is symbolic over an undeclared dimension, or has
            no finite upper bound, so there is no extent to describe. The
            message names the symbol.
    """
    if not (hasattr(count, "free_symbols") and count.free_symbols):
        return int(count)

    require_declared_count(count)
    upper = finite_upper_or_none(count)
    if upper is None:
        raise Unsupported(
            f"symbolic loop count {count} has no finite upper bound, so SDSC "
            f"codegen cannot describe the tiled dimension's extent. Declare the "
            f"range for {sorted(map(str, count.free_symbols))} in the traced "
            f"region"
        )
    logger.info(
        "[symbolic-loop] max_trip_count(%s) = %d, from the declared maximum of "
        "%s. This is the SDSC's full extent, NOT how many iterations run: that "
        "comes from the bundle's own loop bound at launch",
        count,
        upper,
        sorted(declared_dims_in(count)),
    )
    return upper


def indirect_index_range(size) -> int:
    """The valid range of an indirect index, as a plain int.

    ``ops.indirect_indexing(index, size)`` carries the extent of the indexed
    (source) dimension. For a gathered pool whose own length is symbolic, e.g. a
    page pool reserved with ``.to("spyre", dynamic=...)``, that size is the
    pool's symbol. It is a TABLE LENGTH, not a loop extent: it only bounds the
    index values and never becomes a trip count, so it needs no bundle
    parameter.

    It resolves to the DECLARED MAXIMUM, never this call's hint. Every downstream
    consumer uses the range to build static geometry and bounds, and the pool
    buffer is reserved at the maximum, so every index valid at any runtime size
    is inside it. Sizing it from the warm-up call would make a larger pool's
    upper pages unaddressable while the binary claims to serve the whole range.

    Resolving to the maximum also makes an out-of-range index unobservable: an
    index at or above the current size but below the maximum reads a stale row
    of the reservation, and nothing downstream can tell it from a valid one. A
    device-side bounds check would need the source's LOGICAL size at launch.
    No launch slot carries it today (the only ``kDimension`` slot of a gather
    loop is its trip count, the index count), so such a check needs a new slot
    for the source extent, not a change here.

    Only a declared dimension has that maximum: the pool's reservation is what
    makes it addressable. A ``mark_dynamic(max=...)`` or ``torch._check`` bound
    reserves nothing, so it is refused rather than taken as the range.

    Raises:
        Unsupported: the size is symbolic and not a declared dimension, so no
            static range exists.
    """
    if not (hasattr(size, "free_symbols") and size.free_symbols):
        return int(size)
    upper = declared_max_or_none(size)
    if upper is None:
        raise Unsupported(
            undeclared_maximum_message(f"indirect index range {size}", size)
        )
    logger.debug(
        "[symbolic-gather] indirect index range %s resolved to its declared "
        "maximum %d (the source pool is reserved at that maximum)",
        size,
        upper,
    )
    return upper


def undeclared_maximum_message(subject: str, expr) -> str:
    """Refusal text for a symbolic extent that is not a declared dimension.

    Shared by every site that must size a symbolic extent statically at its
    declared maximum, so the advice is the same wherever the refusal fires.
    Only ``.to("spyre", dynamic=...)`` declares a range: it reserves the buffer
    at the maximum, which is what makes that maximum addressable. A
    ``mark_dynamic(max=...)`` or ``torch._check`` bound reserves nothing.
    """
    syms = sorted(map(str, getattr(expr, "free_symbols", ()) or ()))
    return (
        f"{subject} is symbolic with no declared maximum for {syms}, so it "
        "cannot be sized statically. Declare the dimension's range on the "
        'tensor, e.g. x.to("spyre", dynamic={0: dict(min=8, max=16, '
        "granularity=8)}); a mark_dynamic(max=...) or torch._check bound is "
        "not a declaration"
    )


def loop_induction_symbols(
    index: sympy.Expr, iteration_vars: "set | dict"
) -> list[sympy.Symbol]:
    """The loop induction variables an index uses, in name order.

    A loop variable is an unbacked symbol (``u0``: ``splice_while_loops`` defines it
    with a ``DynamicScalar`` op) that is not one of the op's own iteration
    variables. This is the definition :func:`concretize_index` relies on to keep
    the variable symbolic, so the two cannot disagree.
    """
    if not isinstance(index, sympy.Basic):
        return []
    unbacked = free_unbacked_symbols(index)
    return sorted(
        (
            s
            for s in index.free_symbols
            if s in unbacked and s not in iteration_vars and not is_indirect(s.name)
        ),
        key=lambda s: s.name,
    )


def _refuse_declared_start_offset(index: sympy.Expr, size_syms: set) -> None:
    """Refuse an index whose start offset follows a declared dimension.

    One binary serves every size in a declared range because the size reaches
    only a loop's trip count; every address is built once (see
    :func:`concretize_expr`). A read that starts at ``n - 64`` of a declared
    ``n`` has no such build: ``concretize_index`` would bake the warm-up call's
    start into the binary, and the declared maximum is no better, so every other
    size reads the wrong rows with no error and no recompile. Measured on
    device: compiled at 256 rows, a read of the last 64 rows at 128 and 192 rows
    returned rows 192 to 255.

    The start offset is the index with every non-size symbol (loop variables,
    loop induction and indirect symbols) at zero. A stride that carries the
    symbol, ``s0 * x0``, has a loop variable in its term and vanishes there, so
    only a start position is refused. An undeclared symbol keeps the hint, as
    before: its layout guard recompiles every size.

    Raises:
        Unsupported: the start offset depends on a declared dimension.
    """
    offset = index.xreplace(dict.fromkeys(index.free_symbols - size_syms, 0))
    declared = declared_dims_in(offset)
    if declared:
        names = ", ".join(sorted(map(str, declared)))
        raise Unsupported(
            "A start position computed from a declared size is not supported. "
            f"This access starts at {offset}, which depends on the declared "
            f'dimension {names} (set by tensor.to("spyre", dynamic=...)). For '
            "example, x.narrow(0, n - 64, 64) or x[-1] does this. A declared size "
            "may only set a for_each_tile loop's trip count, so reach that part "
            "of the tensor through a for_each_tile over the declared dimension "
            "instead."
        )


def concretize_index(index: sympy.Expr, loop_vars: set) -> sympy.Expr:
    """Replace non-loop symbolic variables in an index expression with concrete values.

    With automatic dynamic shapes, the host index may contain symbolic strides. When
    ``normalize_coordinates`` isolates each loop variable's contribution
    by substituting 0 for all other free symbols, the size symbol ``s1``
    is also zeroed.  This function replaces size symbols with their concrete
    hints so that coordinate expressions are structurally identical to static-shape
    compilation while loop variable symbols are preserved.

    Raises:
        Unsupported: the index's start offset, the part left when every loop
            variable is zero, depends on a dimension declared with
            ``tensor.to("spyre", dynamic=...)``. See
            :func:`_refuse_declared_start_offset`.
    """

    # Handle non-symbolic index (e.g., scalar tensors with index=0)
    if not isinstance(index, sympy.Basic):
        return sympy.sympify(index)

    # Exclude indirect (gather/scatter) index symbols such as ``tmp0``. Under
    # PT 2.12, ``optimization_hint`` concretizes an unbacked indirect symbol to
    # ``config.unbacked_symint_fallback`` (8192) instead of raising, which would
    # drop the symbol from the coordinate and break named-dim propagation for
    # gathers. Only genuine dynamic-shape size symbols (s0, s1, ...) should be
    # concretized here; indirect symbols must stay symbolic.
    #
    # Also exclude unbacked scalar symbols such as ``u0``. WhileLoop lowering
    # (splice_while_loops / for_each_tile_lowering.py) introduces an unbacked
    # symbol for the per-iteration loop variable (defined by a DynamicScalar
    # op reading _local_scalar_dense); this symbol is deliberately NOT a key
    # of dep.ranges (it isn't an ordinary Inductor iteration-range variable),
    # so without this exclusion it would be misclassified as a "size symbol"
    # and concretized away by optimization_hint -- permanently erasing it from
    # the coordinate expression before coarse_tile.py's dim_hints machinery
    # (_loop_var_to_ranges_pos) ever gets a chance to find it. Unlike size
    # symbols (s0, s1, ...), unbacked symbols must stay symbolic here, same as
    # loop_vars.
    unbacked_syms = free_unbacked_symbols(index)
    size_syms = {
        s
        for s in (index.free_symbols - loop_vars)
        if s not in unbacked_syms and not is_indirect(s.name)
    }
    if not size_syms:
        return index
    _refuse_declared_start_offset(index, size_syms)
    # Try each symbol individually
    subs = {}
    for s in size_syms:
        try:
            hint = V.graph.sizevars.optimization_hint(s)
            subs[s] = sympy.Integer(hint)  # Successfully concretized
        except (TypeError, ValueError):
            # Can't concretize this symbol, skip it
            pass

    if not subs:
        return index  # No symbols concretized, return original
    result = index.xreplace(subs)
    return result


def get_mem_deps_from_rw(read_writes: ReadWrites) -> list[SchedNodeArg]:
    res: list[SchedNodeArg] = []
    for arg in read_writes.reads:
        # Indirect deps are index tensors (e.g. gather indices) whose access
        # pattern is data-dependent; they cannot drive work-division planning.
        if (
            isinstance(arg, MemoryDep)
            and isinstance(arg.index, sympy.Basic)
            and not arg.is_indirect()
        ):
            buf = V.graph.get_buffer(arg.name)
            res.append(SchedNodeArg(arg, _fixed_read_layout(buf)))
    return res


def origin_in_graph(origins, g: "torch.fx.Graph") -> "torch.fx.Node | None":
    """Pick the origin fx.Node that belongs to graph ``g``.

    A buffer lowered inside an ``invoke_subgraph`` HOP (e.g. a
    ``nested_compile_region`` block reused across layers) inherits origins that
    span BOTH the parent graph (the ``invoke_subgraph`` call / ``get_attr``
    nodes) AND the subgraph's own compute nodes. FX insertion
    (``inserting_before``) requires an anchor in the *current* lowering graph,
    and ``next(iter(origins))`` may return a foreign parent-graph node — whose
    ``.graph is not g`` — which asserts. Filter to the graph being lowered.
    Returns ``None`` if no origin lives in ``g``.
    """
    return next(
        (n for n in origins if isinstance(n, torch.fx.Node) and n.graph is g),
        None,
    )


def patch_env(gl: GraphLowering):
    """Patch env from name_to_users with view names

    View ops (e.g. permute) lower to ReinterpretView with no buffer name and
    are absent from env. Patch env from name_to_users so they can be found.

    name_to_users only recovers the FX origin nodes of the IR values recorded as
    users of a buffer. Nothing in it has the origin node of a buffer allocated
    with empty and filled through mutate_to (e.g. the output of aten.cat). Patch
    env from name_to_buffer for these, keyed on the buffer's origin node, so that
    find_fx_node can resolve a fused body that loads them directly.

    Prefer the origin in the current lowering graph so subgraph buffers key on
    their subgraph-local node rather than a foreign parent-graph invoke_subgraph node.
    """
    env = {}
    for tbs in gl.name_to_users.values():
        for tb in tbs:
            if tb.data.origins:
                fx_node = origin_in_graph(tb.data.origins, gl.graph)
                if fx_node is None:
                    # This fallback is OK because before refactoring, getting
                    # the first node regardless of origin was the norm in all
                    # but one call sites.
                    fx_node = next(iter(tb.data.origins))
                env[fx_node] = tb
    # Buffers whose origin node neither name_to_users nor env covers (see docstring):
    # rebuild the entry from the buffer's origin node, without overriding an
    # existing mapping.
    for buf in gl.name_to_buffer.values():
        fx_node = origin_in_graph(buf.origins, gl.graph)
        if fx_node is not None and fx_node not in gl.env and fx_node not in env:
            env[fx_node] = TensorBox.create(buf)
    gl.env.update(env)


def find_fx_node(arg_name: str, graph_lowering: GraphLowering) -> torch.fx.Node | None:
    """Return the FX node whose lowered TensorBox has the given buffer name.

    Buffer names are unique, but a single buffer can be reached through
    multiple FX nodes that present it at different sizes.  For example,
    mm_to_bmm_pass inserts an unsqueeze/reshape so the matmul inner_fn
    indexes x as 3D [1, M, K] even though the underlying buffer is 2D
    [M, K].  Both FX nodes lower to a TensorBox whose get_name() returns
    the same buffer name, but with different get_size() results.

    Returns the first candidate (the base buffer, with no view applied), or
    None if no candidate exists -- e.g. a coarse_tile copy buffer (see
    loop_tiling_lowering.py's _insert_copy_out), which is synthesized purely at
    the IR level after FX lowering completed and so has no FX-graph
    counterpart at all.
    """
    candidates = [
        fx_node
        for fx_node, tb in graph_lowering.env.items()
        if isinstance(fx_node, torch.fx.Node)
        and isinstance(tb, TensorBox)
        and tb.get_name() == arg_name
    ]
    if candidates:
        return candidates[0]
    for n in graph_lowering.graph.nodes:
        if n.op == "placeholder" and n.name == arg_name:
            return n
    return None


def _effective_output_layout(op: ComputedBuffer) -> "Layout":
    """Return a layout whose .size and .stride are consistent for op's own write.

    op.get_layout() is usable as-is for every ordinary ComputedBuffer, but not
    for one with a MutationLayoutSHOULDREMOVE layout whose target is a sliced
    ReinterpretView (e.g. one map-mode tile of a while_loop-invariant operand
    -- confirmed via test_map_mode_split_m/issue #3965). MutationLayoutSHOULDREMOVE's
    own `.size` is a plain Layout attribute captured correctly at construction
    time (from the target's own get_size()), but `.stride` is a *property*
    delegating to `self.real_layout().stride` -- i.e. the fully-unwrapped
    underlying buffer's stride (real_layout()'s own get_buffer()/unwrap_views
    strips ReinterpretView via BaseView.unwrap_view's `while isinstance(x,
    BaseView): x = x.data` loop, discarding the slice's own stride/offset).
    That can be a completely different rank than `.size` when the target is a
    slice -- e.g. size=[2, 6] (rank 2) but real_layout().stride is [12, 6, 1]
    (rank 3, the full [4, 2, 6] buffer's stride). Feeding that rank-mismatched
    (size, stride) pair into host_coordinates/compute_coordinates does not
    raise (compute_coordinates only ever indexes stride[0:len(size)]), it
    silently computes coordinates against the wrong strides, which never
    mention the tile's real per-iteration loop_var -- exactly the observed
    symptom: coarse_tile.py's loop_tiled_dims comes back empty for every
    while-loop-spliced mutation op, so the unroller has nothing to advance
    per iteration, and every "iteration" reads/writes the identical location.

    So: walk op.layout.target past MutableBox wrapping only (never
    BaseView/ReinterpretView unwrapping -- that is precisely the lossy step
    real_layout() takes) to find the first node with its own real Layout. If
    its size matches this op's own write size, it is the real per-tile
    layout and is used as-is (both stride and offset). Otherwise (a bare
    pass-through target with no distinguishing layout of its own) fall back
    to op.get_layout() unmodified -- it is already consistent in that case.
    """
    from torch._inductor.ir import MutableBox

    layout = op.get_layout()
    if not isinstance(layout, MutationLayoutSHOULDREMOVE):
        return layout

    size = list(layout.size)
    target = layout.target
    while isinstance(target, MutableBox):
        target = target.data
    target_layout = getattr(target, "layout", None)
    if isinstance(target_layout, Layout) and list(target_layout.size) == size:
        return target_layout
    return layout


def loop_var_ranges_from_dim_hints(
    op: "Operation | None",
) -> "dict[sympy.Symbol, sympy.Expr]":
    """Return {loop_var -> valid range} for op's WhileLoop-splice dim_hints.

    WhileLoop-splice loop_var symbols (e.g. ``u0``) are unbacked scalars
    that are deliberately NOT a key of a MemoryDep's ``ranges`` (they
    aren't ordinary Inductor iteration-range variables), so
    ``compute_coordinates`` would otherwise either silently drop them
    (``indirect_sizes=None``: "pre-scheduler code that doesn't support
    indirect access") or raise ``Unsupported`` (``indirect_sizes={}``:
    "indirect symbol not found"). Neither is correct here -- these symbols
    must contribute a genuine coordinate term so coarse_tile.py's
    ``_loop_var_to_ranges_pos`` can find them. This returns their real trip
    count (stashed on ``DimHint.loop_var_range`` by
    for_each_tile_lowering.py's ``_synthesize_dim_hints_for_group``) so
    callers can merge it into the same ``{symbol: valid_range}`` channel
    ``compute_coordinates`` already uses for indirect symbols.

    Ordinary spyre_hint()-scope loop vars have ``loop_var_range=None`` (they
    are real dep.ranges keys already), so they never appear in the result.
    """
    if op is None:
        return {}
    return {
        h.loop_var: h.loop_var_range
        for h in getattr(op, "dim_hints", []) or []
        if h.loop_var is not None and h.loop_var_range is not None
    }


def per_trip_index(
    op: "Operation | None",
    index: sympy.Expr,
) -> sympy.Expr:
    """Pin every WhileLoop-splice trip counter in ``index`` to trip zero.

    A splice loop var (e.g. ``u0`` in ``d0 + 32*u0``) describes the address
    advance from one counted-loop trip to the next, not an in-tile iteration
    axis. Codegen already applies that advance exactly once, through
    ``device_tile_advance_expr`` (see ``spyre_kernel.create_tensor_arg`` and
    ``_index_tile_advance``), and pins the var to zero in the *base*
    coordinates so the raw unbacked symbol neither leaks into the OpSpec
    iteration space nor applies the same advance twice.

    Coordinate queries that reason in the per-trip / structural domain
    (stick feasibility, layout matching, value-tensor resolution) must use the
    same base index. This is that pin, extracted so codegen and the layout
    passes cannot diverge. It is not a range merge: the trip var contributes
    no coordinate term here; ``op_out_coords`` keeps the separate
    loop-structure range semantics that coarse_tile needs.
    """
    loop_var_ranges = loop_var_ranges_from_dim_hints(op)
    if not loop_var_ranges:
        return index
    return sympy_subs(index, {lv: sympy.Integer(0) for lv in loop_var_ranges})


def op_out_coords(op: ComputedBuffer) -> list[sympy.Expr]:
    """Return host coordinates for the output dep of a ComputedBuffer."""
    output_dep = next(iter(op.get_read_writes().writes))
    eff = _effective_output_layout(op)
    sizes = indirect_info_from_op(op).layout_side.sizes

    # A WhileLoop-splice loop var (for_each_tile's dim_hints) is folded into
    # the write index without being a ``ranges`` key, so its range must be
    # supplied here. Only add the vars this write index actually carries:
    # turning ``sizes=None`` (no indirect access, so unknown symbols are
    # skipped) into a dict makes compute_coordinates strict about every other
    # symbol in the index.
    loop_var_ranges = loop_var_ranges_from_dim_hints(op)
    if loop_var_ranges:
        free_syms = output_dep.index.free_symbols
        relevant_loop_var_ranges = {
            lv: rng for lv, rng in loop_var_ranges.items() if lv in free_syms
        }
        if relevant_loop_var_ranges:
            sizes = {**(sizes or {}), **relevant_loop_var_ranges}

    return host_coordinates(eff, output_dep, sizes)


def restickify_sweep_dim(
    device_size: Sequence[int],
    stride_map: Sequence[int] | None,
    device_coords: Sequence[Expr],
    elems_per_stick: int,
) -> int | None:
    """Index of the gap dim a size-1 restickify sweeps on its intact operand, if any.

    When the host dim on one side of a restickify has size 1, the padding pass
    (``_pad_elided_dim``) gives the other, intact operand a size-``elems_per_stick``
    dim just outside the stick dim that holds no data (``stride_map`` 0) and that
    nothing indexes (coordinate 0).  Codegen (``_restickify_restore_elided_dim``)
    later binds a loop variable to it, and the kernel sweeps all its slices on
    every core.  Work division and codegen both find the dim through this rule, so
    the span check counts the same dim the kernel sweeps.  It is the innermost
    non-stick dim of that kind.  Without a stride map there is no gap dim to find.
    """
    if stride_map is None:
        return None
    return next(
        (
            i
            for i in range(len(device_size) - 2, -1, -1)
            if device_size[i] == elems_per_stick
            and stride_map[i] == 0
            and device_coords[i] == 0
        ),
        None,
    )


def is_restickify_coords(in_coords: list[Expr], out_coords: list[Expr]) -> bool:
    """Return whether a single-input pointwise copy is a RESTICKIFY (vs IDENTITY).

    ``in_coords`` / ``out_coords`` are the operands' device-space coordinates.
    It is a restickify iff a *different* host dim lands within the stick. A
    broadcast into a new stick dim is an identity fill, not a stick swap.

    The authoritative test, shared by the codegen store side and the padding
    pass matcher (``is_restickify_op``) so the two cannot disagree.
    """
    if all(e == 0 for e in in_coords) and not all(e == 0 for e in out_coords):
        return False  # broadcast: scalar input expanding to non-scalar output
    out_stick_syms = out_coords[-1].free_symbols
    if out_stick_syms == in_coords[-1].free_symbols:
        return False
    in_stick_syms = in_coords[-1].free_symbols
    if not in_stick_syms and out_stick_syms:
        in_syms = set().union(*(coord.free_symbols for coord in in_coords))
        if out_stick_syms.isdisjoint(in_syms):
            return False
    return True


class IdentityLoadRecorder(DefaultHandler):
    """Recognize a Pointwise body that returns exactly one load.

    ``WhileLoop.create`` uses such bodies to repair an input's strides before
    handing it to the loop body.  After a for_each_tile WhileLoop is spliced,
    that otherwise-benign whole-input materialization sits inside the counted
    loop.  This recorder lets the post-splice contraction below prove the copy
    is an identity without inspecting ``inner_fn`` closures.
    """

    def __init__(self) -> None:
        self.value = object()
        self.loads: list[tuple[str, Any]] = []

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if name != "load" or self.loads:
            raise ValueError("not a single-load identity")
        self.loads.append((args[0], args[1]))
        return self.value


def identity_load(
    op: Operation,
) -> tuple[str, sympy.Expr, tuple[sympy.Symbol, ...]] | None:
    """Return the sole load performed by a pure pointwise identity.

    The generated exact-stride normalizations this recognizes are ordinary
    Pointwise buffers, not a dedicated IR node.  Run their body under a
    recording handler so accepting one is based on behavior (one load whose
    value is returned unchanged), not an origin name or a fragile graph
    pattern.
    """
    if not isinstance(op, ComputedBuffer) or not isinstance(op.data, Pointwise):
        return None
    indices = tuple(
        sympy.Symbol(f"_fet_identity_i{i}", integer=True)
        for i in range(len(op.data.ranges))
    )
    recorder = IdentityLoadRecorder()
    try:
        with V.set_ops_handler(recorder):
            result = op.data.inner_fn(indices)
    except Exception:  # noqa: BLE001
        return None
    if (
        getattr(result, "value", result) is not recorder.value
        or len(recorder.loads) != 1
    ):
        return None
    name, index = recorder.loads[0]
    return name, sympy.sympify(index), indices


class _ScatterIndexLoad:
    """Opaque token for the index buffers an ``output_indexer`` value reads.

    ``names`` are the index buffers the value was computed from, in first-load
    order. ``index`` is the access when the value is one load (possibly
    converted, see ``_ScatterIndexRecorder.VALUE_PRESERVING_OPS``) and None when
    it combines several loads, of one buffer or more.
    """

    def __init__(self, names: tuple[str, ...], index: Any):
        self.names = names
        self.index = index

    def access(self) -> "tuple[str, Any] | None":
        """(buffer, index) of the single load this value is, or None."""
        if len(self.names) == 1 and self.index is not None:
            return self.names[0], self.index
        return None


class _ScatterIndexRecorder:
    """Records each ``indirect_indexing()`` in ``output_indexer``, in call order.

    The store-side twin of ``_IndirectIndexFinder``. Inductor's scatter
    lowerings (``index_put_``, ``scatter``, ``index_copy``) call
    ``ops.indirect_indexing(index_loader(idx), size)`` inside
    ``output_indexer``, once per index tensor in index position order. Each
    call is recorded as (index_value, size) at the call itself, so the buffer
    and the size of one index are never paired with another index's. ``size``
    is kept raw: resolving it (``indirect_index_range``) can raise for a
    symbolic extent, which a caller that only needs the index buffers must not
    hit. ``index_value`` is None when the index reads no buffer.

    ``index_loader`` may be an unrealized pointwise, so the loaded value can
    pass through ops on its way in. A conversion keeps it the same load; any
    other op makes it a computed value that still names every buffer it read
    but no longer claims a single access.
    """

    VALUE_PRESERVING_OPS = frozenset({"to_dtype", "to_dtype_bitcast", "identity"})

    def __init__(self):
        from torch._inductor.ops_handler import MockHandler

        self._mock = MockHandler()
        self.calls: list[tuple[_ScatterIndexLoad | None, Any]] = []

    def load(self, name: str, index):
        return _ScatterIndexLoad((name,), index)

    def indirect_indexing(self, index_var, size, check=True, wrap_neg=True):
        load = index_var if isinstance(index_var, _ScatterIndexLoad) else None
        self.calls.append((load, size))
        return sympy.S.Zero

    def __getattr__(self, attr):
        mock_op = getattr(self._mock, attr)

        def op(*args, **kwargs):
            tokens = [
                a for a in (*args, *kwargs.values()) if isinstance(a, _ScatterIndexLoad)
            ]
            if not tokens:
                return mock_op(*args, **kwargs)
            if (
                attr in self.VALUE_PRESERVING_OPS
                and len(tokens) == 1
                and args
                and args[0] is tokens[0]
            ):
                return tokens[0]
            names = tuple(dict.fromkeys(n for t in tokens for n in t.names))
            return _ScatterIndexLoad(names, None)

        return op


def _scatter_index_calls(
    op: ComputedBuffer,
) -> "list[tuple[_ScatterIndexLoad | None, Any]]":
    """Re-execute ``output_indexer`` once; return its indirect_indexing() calls.

    One (index_value, raw_size) entry per call, in call (index position) order.
    Each call is its own symbol in the op's write index, even when two calls
    load the same buffer at the same index. Returns [] for a non-Scatter op.
    """
    from torch._inductor.virtualized import V as _V

    if not isinstance(op.data, Scatter):
        return []
    recorder = _ScatterIndexRecorder()
    (index_vars,) = op.data.inner_fn_args()
    with _V.set_ops_handler(recorder):
        op.data.output_indexer(index_vars)
    return recorder.calls


def _scatter_index_access(
    op: ComputedBuffer,
    load: "_ScatterIndexLoad | None",
    reads: "list[MemoryDep]",
) -> "tuple[str, sympy.Expr] | None":
    """(buffer, index in ``reads``' variables) of a scatter index, or None.

    None when the index is not a single load. The recorder sees the load in
    ``inner_fn_args`` variables and the deps use their own, so when the buffer
    is read more than once the recorded index is renamed positionally and
    matched against those reads. If none matches (dependency extraction
    simplified it), the access is not guessed.
    """
    access = None if load is None else load.access()
    if access is None:
        return None
    name, index = access
    candidates = [d for d in reads if d.name == name]
    if len(candidates) == 1:
        return name, candidates[0].index
    (index_vars,) = op.data.inner_fn_args()
    renamed = sympy_subs(
        sympy.sympify(index),
        {v: sympy_index_symbol(f"d{i}") for i, v in enumerate(index_vars)},
    )
    for d in candidates:
        if d.index == renamed:
            return name, d.index
    return None


@dataclass(frozen=True)
class IndirectSymbol:
    """How one indirect symbol of an IndirectSide is chosen.

    ``access`` is the index-buffer load that chooses it, ``IndexedBase(buf)[index]``
    with ``index`` in the op's dependency variables. It is None when the symbol
    is not chosen by one load: a computed scatter index (``rows[r] + offs[c]``,
    an ``index_expr``), or a scatter symbol that could not be paired with its
    ``indirect_indexing()`` call.
    """

    access: sympy.Indexed | None
    # Raw ``indirect_indexing()`` size argument, resolved by IndirectSide.sizes
    # (``indirect_index_range``); None when no size was recorded.
    _raw_size: Any = field(default=None, repr=False)


@dataclass(frozen=True, eq=False)
class IndirectSide:
    """One side of an op's indirect access: its indirect reads, or its scatter write.

    ``present`` says whether the side has any indirect access at all.
    ``symbols`` maps each indirect symbol, in index position order, to how it
    is chosen. ``names`` are the index buffers: for a scatter they include every
    buffer a computed index reads, even when no symbol has an exact access. A
    side can be present without symbols: a gather whose index buffer the
    re-execution could not identify.

    Test ``side.present`` for an indirect access or ``side.symbols`` for known
    symbols. The side object itself is always truthy, including an empty side.

    The sizes are resolved only when ``sizes`` is read, so a caller that needs
    only names or markers never hits a size refusal.
    """

    present: bool = False
    symbols: "Mapping[sympy.Symbol, IndirectSymbol]" = field(default_factory=dict)
    names: frozenset[str] = frozenset()
    # Set when the symbols cannot be sized at all; ``sizes`` raises with it.
    _unsized_reason: str | None = field(default=None, repr=False)

    @property
    def markers(self) -> "dict[sympy.Symbol, sympy.Expr]":
        """``{sym: IndirectAccess(index_buf)}`` for every symbol, for substitution.

        A symbol with no exact access is marked with a placeholder buffer name,
        ``scatter_idx_<position>``, which names no real buffer: ask ``names``,
        not the markers, which buffers are index buffers.
        """
        return {
            sym: IndirectAccess(
                sympy.Symbol(
                    f"scatter_idx_{i}" if s.access is None else s.access.base.name
                )
            )
            for i, (sym, s) in enumerate(self.symbols.items())
        }

    @functools.cached_property
    def sizes(self) -> "dict[sympy.Symbol, int] | None":
        """``{sym: valid range}`` from each symbol's ``indirect_indexing()`` call.

        The three states, which the coordinate helpers treat differently:

        * None when the side has no indirect access; ``compute_coordinates``
          then skips unknown symbols silently.
        * A dict, possibly missing symbols or empty, for a side that is present:
          a gather whose index buffer or size was not recovered has no entry, and
          ``compute_coordinates`` raises Unsupported for that unknown symbol.
        * Raises Unsupported for scatter symbols that cannot be paired with their
          calls: a planner given None would silently drop the row from the
          coordinates and treat the destination's runtime-chosen dims as free to
          split. It also raises for a symbolic extent without a declared maximum
          (``indirect_index_range``).

        The symbols are those of ``op.get_read_writes()``: pass these sizes only
        with that op's own deps, not a scheduler node's renormalized ones.
        """
        if not self.present:
            return None
        if self._unsized_reason is not None:
            raise Unsupported(self._unsized_reason)
        return {
            sym: indirect_index_range(s._raw_size)
            for sym, s in self.symbols.items()
            if s._raw_size is not None
        }


@dataclass(frozen=True, eq=False)
class IndirectInfo:
    """The indirect accesses of a ComputedBuffer (pre-scheduler).

    ``load`` covers the indirect reads (gathers) and ``store`` the scatter
    write. Each side is computed on first access, by re-executing ``inner_fn``
    or ``output_indexer`` under the current ``V.graph``, and then cached.

    This is an analysis of one unchanged op in one graph context, not a
    snapshot: keep it local to one query, read it while the graph that holds
    the op is the current ``V.graph``, and build a new one after the op or its
    inputs are rewritten. A retained object could otherwise combine a side read
    before a rewrite with a side read after it.
    """

    _op: "ComputedBuffer | None" = None

    @functools.cached_property
    def load(self) -> IndirectSide:
        return IndirectSide() if self._op is None else _indirect_load_side(self._op)

    @functools.cached_property
    def store(self) -> IndirectSide:
        return IndirectSide() if self._op is None else _indirect_store_side(self._op)

    @property
    def layout_side(self) -> IndirectSide:
        """The side layout passes describe the op by.

        The write of a Scatter, the reads of any other op. This is a layout
        policy, not the op's whole indirect access: a scatter's indirect reads
        are on ``load``, so ``layout_side.names`` is not every index buffer of a
        scatter. Ask ``load`` or ``store`` when the access is known, and
        ``names`` for every index buffer.
        """
        is_scatter = self._op is not None and isinstance(self._op.data, Scatter)
        return self.store if is_scatter else self.load

    @property
    def names(self) -> frozenset[str]:
        """The index buffers of both sides."""
        return self.load.names | self.store.names

    @property
    def markers(self) -> "dict[sympy.Symbol, sympy.Expr]":
        """IndirectAccess markers of both sides, for the work division planner."""
        return {**self.load.markers, **self.store.markers}


def indirect_info_from_op(op: "ComputedBuffer | None") -> IndirectInfo:
    """The indirect accesses of ``op``; see IndirectInfo.

    ``op=None`` (no ComputedBuffer) gives an info whose sides are both empty.
    """
    return IndirectInfo(op)


def _indirect_store_side(op: ComputedBuffer) -> IndirectSide:
    """The scatter write of ``op``; empty for an op that is not a Scatter.

    The store-side twin of ``_indirect_load_side``. The scatter indices are the
    symbols in the write index that are not loop vars. Each is paired with its
    own ``indirect_indexing()`` call in ``output_indexer``, which carries the
    size: the valid range of the destination row it selects. A symbol whose
    index is one load records that access of the index buffer; a computed index
    records none (it is still sized).

    When the symbols cannot be paired with the calls, no symbol records an
    access, so the op is still recognised as a scatter, and reading ``sizes``
    raises.

    A WhileLoop-splice loop_var (e.g. ``u0``, see
    wsr/for_each_tile_lowering.py's ``_synthesize_dim_hints_for_group``) is
    folded into the write index without being a ``dep.ranges`` key, so it
    would look like a scatter row; such vars are excluded explicitly, as
    ``concretize_index`` and ``_indirect_load_side`` do.
    """
    from sympy import IndexedBase

    if not isinstance(op.data, Scatter):
        return IndirectSide()
    rw = op_read_writes(op)
    writes = [
        d
        for d in rw.writes
        if isinstance(d, MemoryDep) and isinstance(d.index, sympy.Basic)
    ]
    if not writes:
        return IndirectSide()
    write_dep = writes[0]

    # Extract scatter index symbols (symbols in write_dep.index not in loop
    # ranges and not a WhileLoop-splice per-iteration loop_var).
    all_write_syms = write_dep.index.free_symbols
    loop_syms = set(write_dep.ranges.keys())
    loop_syms |= set(loop_var_ranges_from_dim_hints(op))
    scatter_index_syms = all_write_syms - loop_syms

    if not scatter_index_syms:
        return IndirectSide()

    # Recover each symbol's relative creation order from its numeric
    # tmp<N> suffix. Dependency extraction numbers the indirect_indexing()
    # calls in the order output_indexer makes them (index position order, see
    # lowering.py's index_output_size_and_inner_fn), one symbol per call, so
    # sorting by suffix lines the symbols up with _scatter_index_calls --
    # free_symbols itself is an unordered set.
    def _sym_sort_key(s: sympy.Symbol) -> tuple[int, int, str]:
        m = regex.search(r"(\d+)$", s.name)
        return (0, int(m.group(1)), "") if m else (1, 0, s.name)

    ordered_syms = sorted(scatter_index_syms, key=_sym_sort_key)
    index_calls = _scatter_index_calls(op)
    names = frozenset(
        name for load, _ in index_calls if load is not None for name in load.names
    )

    if len(ordered_syms) != len(index_calls):
        return IndirectSide(
            present=True,
            symbols={sym: IndirectSymbol(None) for sym in ordered_syms},
            names=names,
            _unsized_reason=(
                f"scatter {op.get_name()}: cannot pair its index symbols "
                f"{[str(s) for s in ordered_syms]} with its {len(index_calls)} "
                "indirect_indexing() calls, so the scattered rows cannot be sized"
            ),
        )

    reads = [d for d in rw.reads if isinstance(d, MemoryDep)]
    symbols: dict[sympy.Symbol, IndirectSymbol] = {}
    for sym, (load, size) in zip(ordered_syms, index_calls):
        access = _scatter_index_access(op, load, reads)
        if access is not None:
            name, index = access
            access = IndexedBase(name)[index]
        symbols[sym] = IndirectSymbol(access, size)
    return IndirectSide(present=True, symbols=symbols, names=names)


class _LoadSentinel:
    """Opaque token returned by load(); carries the buffer name through ops."""

    def __init__(self, name: str):
        self.name = name


class _IndirectIndexFinder:
    """Re-executes inner_fn to map each indirect load to its index buffer and valid range.

    Inductor bakes the index range into the inner_fn closure as the size argument to
    ops.indirect_indexing() — invisible in printed IR, only accessible by re-execution.
    This handler intercepts those calls to recover both the source buffer name and the size.
    """

    def __init__(self):
        from torch._inductor.ops_handler import MockHandler

        self._mock = MockHandler()
        self._pending_indirect_index_buf: str | None = None
        self._pending_indirect_index_size: Any = None
        self.indirect_index_by_buf: dict[str, str] = {}
        # Raw indirect_indexing() sizes; see indirect_index_range to resolve.
        self.indirect_index_size_by_buf: dict[str, Any] = {}

    def load(self, name: str, index):
        if self._pending_indirect_index_buf is not None:
            if self._pending_indirect_index_size is None:
                raise Unsupported(
                    f"indirect_indexing() set pending buf {self._pending_indirect_index_buf!r} "
                    "but did not set pending size; single-slot protocol violated"
                )
            self.indirect_index_by_buf[name] = self._pending_indirect_index_buf
            self.indirect_index_size_by_buf[name] = self._pending_indirect_index_size
            self._pending_indirect_index_buf = None
            self._pending_indirect_index_size = None
        return _LoadSentinel(name)

    def indirect_indexing(self, index_var, size, check=True, wrap_neg=True):
        # Assumes load() is called immediately after — Inductor's aten.index
        # lowering always emits indirect_indexing() directly before the
        # consuming load(), so the single slot is never overwritten in between.
        if isinstance(index_var, _LoadSentinel):
            if self._pending_indirect_index_buf is not None:
                raise Unsupported(
                    f"indirect_indexing({index_var.name}) called before load() consumed "
                    f"the previous pending slot ({self._pending_indirect_index_buf}); "
                    "chained indirect indexing is not supported"
                )
            self._pending_indirect_index_buf = index_var.name
            self._pending_indirect_index_size = size
        return sympy.S.Zero

    def __getattr__(self, attr):
        return getattr(self._mock, attr)


def _find_indirect_index_bufs(
    op: ComputedBuffer,
) -> "tuple[dict[str, str], dict[str, Any]]":
    """Re-execute inner_fn and return ({data_buf: index_buf}, {data_buf: size}).

    The sizes are the raw ``indirect_indexing()`` arguments; resolve one with
    ``indirect_index_range``.
    """
    from torch._inductor.virtualized import V as _V

    finder = _IndirectIndexFinder()
    with _V.set_ops_handler(finder):
        op.data.inner_fn(*op.data.inner_fn_args())
    return finder.indirect_index_by_buf, finder.indirect_index_size_by_buf


def _indirect_load_side(op: ComputedBuffer) -> IndirectSide:
    """The indirect reads of ``op``; empty when it has none.

    Pre-scheduler only: re-executes inner_fn via _IndirectIndexFinder to learn
    which buffer's load produced each indirect index and what size it carries.
    If indirect reads exist but none resolve to a known buffer (unexpected),
    the side is present with no symbols, so ``sizes`` is {}: normalize_coordinates
    still produces the opaque-Term fallback (as for None), but
    compute_coordinates raises Unsupported for an unknown symbol.
    """
    from sympy import IndexedBase

    rw = op_read_writes(op)
    reads = [
        d
        for d in rw.reads
        if isinstance(d, MemoryDep) and isinstance(d.index, sympy.Basic)
    ]
    if not any(d.is_indirect() for d in reads):
        return IndirectSide()
    indirect_index_buf_map, indirect_index_size_map = _find_indirect_index_bufs(op)
    dep_by_name = {d.name: d for d in reads}
    # A loop var is folded into the index without being a ``ranges`` key, so it
    # looks exactly like an indirect symbol. Exclude it the same way
    # ``_indirect_store_side`` does for the write side.
    loop_vars = set(loop_var_ranges_from_dim_hints(op))
    symbols: dict[sympy.Symbol, IndirectSymbol] = {}
    names: set[str] = set()
    for d in reads:
        if not d.is_indirect():
            continue
        indirect_index_buf = indirect_index_buf_map.get(d.name)
        if indirect_index_buf is None:
            continue
        indirect_index_dep = dep_by_name[indirect_index_buf]
        size = indirect_index_size_map.get(d.name)
        indirect_syms = [
            s for s in d.index.free_symbols if s not in d.ranges and s not in loop_vars
        ]
        if len(indirect_syms) > 1:
            raise Unsupported(f"multiple indirect symbols in {d.name}: {indirect_syms}")
        for sym in indirect_syms:
            access = IndexedBase(indirect_index_dep.name)[indirect_index_dep.index]
            symbols[sym] = IndirectSymbol(access, size)
            names.add(indirect_index_dep.name)
    return IndirectSide(present=True, symbols=symbols, names=frozenset(names))


def indirect_access_subs_from_kernel(
    indirect_vars: "dict[sympy.Symbol, Any]",
) -> "dict[sympy.Symbol, sympy.Expr]":
    """Build {indirect_sym → IndirectAccess(name)} from SpyreKernel.indirect_vars (post-scheduler).

    Used after scheduling, where indirect_vars directly maps the fresh symbol
    returned by indirect_indexing() to its source TensorAccess.
    No re-execution of inner_fn needed — the mapping is available live.
    The resulting subs can be passed to device_coordinates() or applied
    directly to already-computed coordinate expressions.
    """
    return {
        sym: IndirectAccess(sympy.Symbol(ta.name)) for sym, ta in indirect_vars.items()
    }


def host_coordinates(
    layout: FixedLayout,
    dep: MemoryDep,
    indirect_sizes: "dict[sympy.Symbol, int] | None",
    *,
    op: "Operation | None" = None,
) -> list[sympy.Expr]:
    """Compute host-space coordinate expressions for a tensor access.

    Args:
        layout: Host layout of the tensor being accessed.
        dep: Memory dependency describing the access index and loop ranges.
        indirect_sizes: {indirect_sym → size} from ``IndirectSide.sizes``, or
            None for structural callers (stick-compatibility checks, layout
            matching) where indirect coordinates are irrelevant.
        op: when given, splice trip counters in the dep index are pinned to trip
            zero (``per_trip_index``), matching codegen's base coordinates.

    Returns:
        One coordinate expression per host dimension.
    """
    if COUNTERS.enabled:
        COUNTERS.bump(HOST_COORDINATES)
    # Concretize size/stride so compute_coordinates can use plain ``<``/``>``
    # comparisons.  var_ranges and index stay symbolic so the *output*
    # coordinate expressions remain symbolic.
    # TODO(issue#1373): remove concretization once compute_coordinates handles
    #              symbolic comparisons natively.
    concrete_size = [concretize_expr(s) for s in layout.size]
    concrete_stride = [concretize_expr(s) for s in layout.stride]
    raw_index = per_trip_index(op, dep.index) if op is not None else dep.index
    index = concretize_index(raw_index, set(dep.ranges.keys()))
    return compute_coordinates(
        concrete_size, concrete_stride, dep.ranges, index, indirect_sizes=indirect_sizes
    )


def identify_matmul_inputs(
    inputs: list[MemoryDep],
    write_dep: MemoryDep,
) -> tuple[MemoryDep, MemoryDep]:
    """Identify Input1 (x) and Input2 (y) of a BatchMatmul op.

    Uses positional order: lower_bmm always emits x before y, so inputs[0] is
    x and inputs[1] is y.  This is valid even when N=1 (the N symbol is
    constant-folded out of index expressions) or when both deps are identical
    (ReadWrites deduplicated a self-alias read).

    For a 1-element input list, the single dep is treated as both x and y
    (self-matmul where ReadWrites collapsed two identical MemoryDeps to one).

    Raises ValueError for 0 or 3+ inputs.
    """
    if len(inputs) == 0 or len(inputs) > 2:
        raise ValueError(
            f"identify_matmul_inputs: expected 1 or 2 inputs, got {len(inputs)}"
        )
    if len(inputs) == 1:
        return inputs[0], inputs[0]

    a, b = inputs[0], inputs[1]
    return a, b


def get_matmul_n_size(op: "Operation") -> int:
    """Return the concrete N (output columns) extent of a matmul op.

    Reads from op.data.ranges[-1] rather than inferring from index expressions,
    so it is correct even when N=1 and the N symbol has been constant-folded
    out of every MemoryDep.
    """
    return concretize_expr(op.data.ranges[-1])


def get_matmul_m_size(op: "Operation") -> int:
    """Return the concrete M (output rows) extent of a matmul op.

    Reads from op.data.ranges[-2] (the second-to-last non-batch range).
    Returns 1 when the matmul has fewer than 2 non-batch ranges (degenerate).
    """
    if len(op.data.ranges) >= 2:
        return concretize_expr(op.data.ranges[-2])
    return 1


def reduced_loop_vars(
    inputs: Sequence[MemoryDep], out_dep: MemoryDep
) -> set[sympy.Symbol]:
    """The input iteration symbols reduced from the output.

    Symbols must have a range on the input dependency that uses them. Indirect
    gather/scatter address symbols are not iteration dimensions.
    """
    return {
        sym
        for inp in inputs
        for sym in inp.index.free_symbols
        if sym in inp.ranges and not is_indirect(sym.name)
    } - out_dep.index.free_symbols


def find_reduction_var(inputs: Sequence[MemoryDep], out_dep: MemoryDep) -> sympy.Symbol:
    """Return the single input iteration symbol reduced from the output."""
    reduced = reduced_loop_vars(inputs, out_dep)
    if len(reduced) != 1:
        raise Unsupported(f"expected exactly 1 reduction variable, got {reduced}")
    return next(iter(reduced))


def broadcast_batch_vars(op: Operation, x_dep: MemoryDep, out_dep: MemoryDep) -> set:
    """Return output loop vars for dims coarse-tiled that x is broadcast over.

    When a matmul operand (x) is broadcast over a batch dim (e.g. torch.matmul
    of a [T,H] tensor unsqueezed against a [E,H,F] weight) AND that dim is
    coarse-tiled with >1 element per tile, the tile-loop variable for that dim
    survives in the output's (and y's) index expression -- unlike at 1
    element/tile, where the per-tile address offset is a pure constant handled
    entirely outside the per-tile index expression. This makes the leftover
    batch-dim loop var indistinguishable from the true generated (N) dim via
    set membership on dep.index.free_symbols alone (see issue #3888): both are
    "in y and the output, but not in x".

    Each of the op's loop levels' ``tiled_dims`` (``enclosing_loops``; coarse-tiling
    records them before layout propagation runs, per passes.py's pass ordering)
    lists the raw op.data.ranges positions this loop group tiles -- for the
    innermost tile-body op itself, this op's own write is already the
    tile-local slice, so loop_tiled_dims is the only surviving
    signal identifying which raw dims the enclosing loop nest tiles at all.
    A raw tiled dim is a spurious "excess" batch var iff x's own read lacks
    that dim's squeezed symbol entirely (broadcast), rather than genuinely
    being tiled on it too.
    """
    levels = enclosing_loops(op)
    if not any(level.tiled_dims for level in levels):
        return set()

    # Map each squeezed output-dim position (index into out_dep.var_names) to
    # its raw op.data.ranges position -- mirrors
    # SpyreKernel._host_dim_to_index_symbol's squeeze arithmetic, restricted to
    # the output (non-reduction) side.
    ranges = getattr(op.data, "ranges", None)
    if ranges is None:
        return set()
    raw_to_squeezed: dict[int, int] = {}
    it_idx = 0
    for host_idx, r in enumerate(ranges):
        if r != 1:
            raw_to_squeezed[host_idx] = it_idx
            it_idx += 1

    excess: set = set()
    for level in levels:
        for pos in level.tiled_dims:
            squeezed = raw_to_squeezed.get(pos)
            if squeezed is None or squeezed >= len(out_dep.var_names):
                continue
            var = out_dep.var_names[squeezed]
            # x is genuinely tiled on this dim too -- not a broadcast dim.
            if var in x_dep.index.free_symbols:
                continue
            excess.add(var)
    return excess


def find_matmul_generated_var(
    y_dep: MemoryDep,
    x_dep: MemoryDep,
    out_dep: MemoryDep,
    op: Operation | None = None,
) -> sympy.Symbol:
    """Return the single loop variable that appears in y's and the output's index but not in x's.

    This is the N (generation) dimension of a matmul.

    When op is given, excludes candidates that are actually a coarse-tiled
    batch dim x is broadcast over rather than the true generated dim -- see
    broadcast_batch_vars.

    coarse_tile.py's plan-time check (_check_matmul_broadcast_batch_tiling)
    already rejects the >1-element/tile broadcast-batch configuration before
    layout propagation runs, so in the tiled case this disambiguation should
    only ever need to resolve the (always-supported) 1-element/tile case. The
    two checks are intentionally layered as belt-and-suspenders: the plan-time
    check gives an early, precise diagnostic; this one keeps propagation
    correct even if that guard is ever loosened or bypassed.

    Raises Unsupported if the count is not exactly 1.
    """
    y_syms = y_dep.index.free_symbols
    x_syms = x_dep.index.free_symbols
    out_syms = out_dep.index.free_symbols
    logger.debug(
        "[find_matmul_generated_var] looking for N (generated dim = in y & out, not in x)\n"
        "  x   index=%-20s  free=%s\n"
        "  y   index=%-20s  free=%s\n"
        "  out index=%-20s  free=%s\n"
        "  (y & out) = %s  =>  minus x = %s",
        x_dep.index,
        x_syms,
        y_dep.index,
        y_syms,
        out_dep.index,
        out_syms,
        y_syms & out_syms,
        (y_syms & out_syms) - x_syms,
    )
    generated_vars = (y_syms & out_syms) - x_syms
    logger.debug("  generated_vars = %s", generated_vars)
    if op is not None and len(generated_vars) > 1:
        generated_vars = generated_vars - broadcast_batch_vars(op, x_dep, out_dep)
        logger.debug("  generated_vars (after broadcast filter) = %s", generated_vars)
    if len(generated_vars) != 1 and out_dep.var_names:
        # The Inductor matmul lowering always places N (the generated/output-column
        # dim) last in ranges — see lower_bmm/lower_mm in lowering.py.  The last
        # squeezed output var is therefore always the generated var.
        # When generated_vars is empty (self-alias matmul: x and y are the same
        # buffer, so x_syms swallows the N var), use last_var unconditionally.
        last_var = out_dep.var_names[-1]
        if not generated_vars or last_var in generated_vars:
            generated_vars = {last_var}
            logger.debug(
                "  generated_vars (after last-output-var fallback) = %s", generated_vars
            )
    if len(generated_vars) != 1:
        raise Unsupported(
            f"expected exactly 1 generated variable, got {generated_vars}"
        )
    return next(iter(generated_vars))


def is_stick_expr_offset_free(stick_expr: sympy.Expr, elems_per_stick: int) -> bool:
    """Check if a stick expression is free of constant offsets.

    Returns True for stick expressions with no additive offset:
    - Mod(var, elems_per_stick) where var is a single symbol
    - A bare variable (symbol)
    - Zero
    """
    is_supported_mod = (
        isinstance(stick_expr, sympy.Mod)
        and len(stick_expr.args[0].free_symbols) == 1
        # Mod(Mod(var, row), N) is a stick split by a row boundary, not a stick.
        and not isinstance(stick_expr.args[0], sympy.Mod)
        and stick_expr.args[1] == elems_per_stick
    )
    is_bare_var = stick_expr.is_symbol
    is_zero = stick_expr == sympy.S.Zero
    return is_supported_mod or is_bare_var or is_zero


def _is_stick_expr_with_offset(stick_expr: sympy.Expr, elems_per_stick: int) -> bool:
    """Return True if stick_expr is an offset variant: Mod(var, N) + c or var + c."""
    if isinstance(stick_expr, sympy.Integer):
        assert 0 <= int(stick_expr) < elems_per_stick, (
            f"stick coordinate {stick_expr} outside its stick ({elems_per_stick})"
        )
        return stick_expr != 0
    if not isinstance(stick_expr, sympy.Add):
        return False
    free_args = [a for a in stick_expr.args if a.free_symbols]
    return len(free_args) == 1 and is_stick_expr_offset_free(
        free_args[0], elems_per_stick
    )


def _check_stick_expr_supported(stick_expr: sympy.Expr, modulus: int) -> None:
    """Raise Unsupported for stick expressions may be valid but are not yet supported.

    ``modulus`` is the size of the stick dimension the expression indexes.
    """
    offset_free = is_stick_expr_offset_free(stick_expr, modulus)
    has_offset = _is_stick_expr_with_offset(stick_expr, modulus)
    if not (offset_free or has_offset):
        # Check for the sub-stick-aligned view pattern: Mod(var, N) where N is
        # smaller than the required elems_per_stick. This arises
        # when a tensor whose innermost allocation stride is N (a sub-stick
        # value, e.g. 32 for fp16 where elems_per_stick=64) is viewed into a
        # wider shape -- the merged index produces Mod(var, N) instead of the
        # required Mod(var, 64).
        # Emit a targeted hint so the user knows to fix the allocation shape.
        _sub_stick_hint = ""
        if (
            isinstance(stick_expr, sympy.Mod)
            and len(stick_expr.args[0].free_symbols) == 1
            and isinstance(stick_expr.args[1], sympy.Integer)
            and int(stick_expr.args[1]) < modulus
        ):
            actual_stride = int(stick_expr.args[1])
            _sub_stick_hint = (
                f"The expression may result from a sub-stick-aligned allocation "
                f"being viewed into a wider shape. The innermost allocation "
                f"stride ({actual_stride}) is smaller than elems_per_stick "
                f"({modulus}). Ensure the innermost allocation "
                f"dimension is aligned to elems_per_stick ({modulus})."
            )
        raise Unsupported(
            f"Unexpected stick expression {stick_expr!r}: expected "
            f"Mod(var, {modulus}), a bare variable, 0, or any of those "
            f"with a constant offset.{_sub_stick_hint}"
        )


def stick_dims(stl: SpyreTensorLayout) -> list[int]:
    """Indices of the stick device dimensions of ``stl``, outermost first.

    A layout with a multi-dim stick, such as ``[N/64, K/2, 64, 2]``, has two stick
    dimensions, ``[64, 2]`` in its trailing dims. Returns an empty list when no
    dimension is below the stick size. See ``views.stick_dims_from_size`` for the
    definition.

    Raises:
        Unsupported: the stick dimensions do not hold exactly one stick.
    """
    return validate_stick_dims(stl.device_size, stl.elems_per_stick())


def device_coordinates(
    stl: SpyreTensorLayout,
    dep: MemoryDep,
    indirect_sizes: "dict[sympy.Symbol, int] | None" = None,
    *,
    check_stick_expr: bool = True,
    op: "Operation | None" = None,
) -> list[sympy.Expr]:
    """Compute device-space coordinate expressions for a tensor access.

    Args:
        stl: Device layout (SpyreTensorLayout) of the tensor being accessed.
        dep: Memory dependency describing the access index and loop ranges.
        indirect_sizes: {indirect_sym → size} from ``IndirectSide.sizes``, or
            None for structural callers (stick-compatibility checks, layout
            matching) where indirect coordinates are irrelevant.
        op: when given, splice trip counters in the dep index are pinned to trip
            zero (``per_trip_index``), matching codegen's base coordinates.

    Returns:
        One coordinate expression per device dimension; the last element is
        the stick expression.
    """
    if COUNTERS.enabled:
        # Defined as constructions, not asks, so the count is the work. The
        # cost-feature memo (``cost_features._read_device_coordinates``) calls
        # this only on a miss and counts its asks under a separate
        # ``device_coordinates.requests`` -- a single counter spanning both
        # stops measuring either.
        COUNTERS.bump(DEVICE_COORDINATES)
    index = per_trip_index(op, dep.index) if op is not None else dep.index
    coords = alignment_coordinates(stl, index, dep.ranges, indirect_sizes)
    if check_stick_expr:
        dims = stick_dims(stl)
        if dims:
            for d in dims:
                _check_stick_expr_supported(coords[d], stl.device_size[d])
        else:
            _check_stick_expr_supported(coords[-1], stl.elems_per_stick())
    return coords


def alignment_coordinates(
    stl: SpyreTensorLayout,
    index: sympy.Expr,
    it_space: dict[sympy.Symbol, sympy.Expr],
    indirect_sizes: "dict[sympy.Symbol, int] | None",
    *,
    repeat_info_out: "dict[sympy.Symbol, dict] | None" = None,
) -> list[sympy.Expr]:
    """Build the coordinates consumed by tensor alignment.

    Placement checks and kernel preparation share index concretization and
    coordinate construction. Emission consumes the prepared kernel.
    """

    # device_size and stride_map come from the C++ SpyreTensorLayout and are
    # already concrete, so no concretization is needed here.
    index = concretize_index(index, set(it_space))
    coords = compute_coordinates(
        stl.device_size,
        stl.stride_map,
        it_space,
        index,
        indirect_sizes,
        repeat_info_out=repeat_info_out,
    )
    return coords


def build_operation_alignment_inputs(
    raw_iteration_space: dict[sympy.Symbol, sympy.Expr],
    accesses: Sequence[AlignmentAccess],
    aligned_iteration_space: dict[sympy.Symbol, tuple[sympy.Expr, int]],
    *,
    indirect_sizes: "dict[sympy.Symbol, int] | None" = None,
    repeat_info: "dict[sympy.Symbol, dict] | None" = None,
) -> AlignmentInputs:
    """Build the complete, immutable input to tensor alignment.

    The caller supplies the operation's split-aware iteration space, either
    the standard one from ``iteration_space_with_splits`` or its op-specific
    extension.  Coordinate and indirect-symbol preparation happen here.
    """

    resolved_indirect_sizes = dict(indirect_sizes or {})
    if resolved_indirect_sizes:
        # Dependency extraction can recreate an equivalent Symbol with
        # different assumptions.  Bind the Symbol present in the real index to
        # the recovered range so placement and preparation normalize it alike.
        size_by_name = {str(dim): size for dim, size in resolved_indirect_sizes.items()}
        for access in accesses:
            for dim in access.index.free_symbols - raw_iteration_space.keys():
                if dim not in resolved_indirect_sizes and str(dim) in size_by_name:
                    resolved_indirect_sizes[dim] = size_by_name[str(dim)]
        used_symbols = set().union(*(access.index.free_symbols for access in accesses))
        # Earlier operations' unused index bindings are not inputs to this
        # operation's alignment or ownership proof.
        resolved_indirect_sizes = {
            dim: size
            for dim, size in resolved_indirect_sizes.items()
            if dim in used_symbols
        }

    repeat_snapshot = {
        symbol: dict(info) for symbol, info in (repeat_info or {}).items()
    }
    tensors = [
        {
            "size": list(access.device_layout.device_size),
            "elems_per_stick": access.device_layout.elems_per_stick(),
            "coordinates": alignment_coordinates(
                access.device_layout,
                access.index,
                raw_iteration_space,
                resolved_indirect_sizes,
                repeat_info_out=repeat_snapshot,
            ),
        }
        for access in accesses
    ]
    return build_alignment_inputs(
        aligned_iteration_space,
        tensors,
        resolved_indirect_sizes,
        repeat_snapshot,
    )


def try_device_coordinates(
    stl: SpyreTensorLayout,
    dep: MemoryDep,
    indirect_sizes: "dict[sympy.Symbol, int] | None",
    *,
    op: "Operation | None" = None,
) -> list[sympy.Expr] | None:
    """Like ``device_coordinates`` but returns ``None`` instead of raising when
    the layout's stick expression is one the backend cannot represent.

    Use this to probe whether a layout is representable under a given dep —
    for example, when iterating candidate input STLs and wanting to skip any
    whose stick concretizes to an unsupported expression (e.g. the literal 1
    when the stick dimension is size-1 in the current op's loop ranges).

    ``op`` pins splice trip counters to trip zero (see ``per_trip_index``); it
    does not make a genuinely unsupported stick expression feasible — that still
    returns ``None``.
    """
    try:
        return device_coordinates(stl, dep, indirect_sizes, op=op)
    except Unsupported:
        return None


def _shared_indirect_coords(op: "ComputedBuffer") -> list[list[Expr]]:
    """Device-coordinate lists for tensors shared across cores with runtime rows.

    Covers gather value tables (indirect reads) and scatter destinations
    (indirect writes). Each returned list is the device_coordinates of one shared
    tensor, with the runtime-chosen row marked by IndirectAccess. These tensors
    stay at the same base address on every core, so their data dimensions must
    not be split. Returns empty for regular operations.
    """
    coords_lists: list[list[Expr]] = []

    # Gather value tables: filtered out of the normal arg list, recovered here.
    # device_coordinates needs the *integer* index range for each indirect symbol
    # (indirect_sizes), not the IndirectAccess marker map. Compute the coordinates
    # with the raw indirect symbol treated as a normal loop var, then xreplace the
    # subs to mark the runtime-chosen row.
    info = indirect_info_from_op(op)
    if info.load.symbols:
        subs, ind_sizes = info.load.markers, info.load.sizes
        for d in op_read_writes(op).reads:
            if isinstance(d, MemoryDep) and d.is_indirect():
                layout = _fixed_read_layout(V.graph.get_buffer(d.name))
                # Which dims may be split is a per-trip question, so pass ``op``
                # and read the base index: a tiled table's loop term is an
                # advance between trips, not a coordinate of its own.
                coords = device_coordinates(layout.device_layout, d, ind_sizes, op=op)
                coords_lists.append([c.xreplace(subs) for c in coords])

    # Scatter destination: the write, with its runtime-chosen row marked the same
    # way (integer row extent for coordinates, then xreplace to IndirectAccess).
    if info.store.present:
        store_subs, store_sizes = info.store.markers, info.store.sizes
        write = next(iter(op_read_writes(op).writes))
        # Resolve the scatter destination's layout, leniently unwrapping the
        # in-place-mutation layout (mirrors work_division._resolve_layout; inlined
        # to avoid a pass_utils -> work_division import cycle). _fixed_read_layout
        # is too strict here — it rejects a scatter's mutation output.
        layout = op.get_layout()
        if isinstance(layout, MutationLayoutSHOULDREMOVE):
            layout = layout.real_layout()
        coords = device_coordinates(layout.device_layout, write, store_sizes)
        coords_lists.append([c.xreplace(store_subs) for c in coords])

    return coords_lists


def _non_indirect_coord_syms(coords: list[Expr]) -> set[Symbol]:
    """Extract coordinate symbols, skipping the runtime-chosen row dimension."""
    syms: set[Symbol] = set()
    for coord in coords:
        if hasattr(coord, "has") and coord.has(IndirectAccess):
            # A coordinate can mix the runtime-chosen row with data syms when
            # the layout folds the row dim into an outer one -- a paged KV cache
            # reads as `d0 + 128*IndirectAccess(idx)`. Those data syms still
            # address into the shared table, so report them (#3984).
            inner: set[Symbol] = set()
            for term in coord.atoms(IndirectAccess):
                inner |= term.free_symbols
            syms |= coord.free_symbols - inner
            continue
        syms |= coord.free_symbols
    return syms


def shared_indirect_data_syms(op: "ComputedBuffer") -> set[Symbol]:
    """Find data dimensions of shared tables that must not be split.

    These are the column/stick dimensions of tables shared across cores (gather
    value tables or scatter destinations). We can't split these dimensions
    because the table needs to stay at the same base address on every core.
    Splitting a data dimension would require different base addresses per core,
    breaking the shared access pattern. Returns empty for regular operations.
    """
    syms: set[Symbol] = set()
    for coords in _shared_indirect_coords(op):
        syms |= _non_indirect_coord_syms(coords)
    return syms


def indirect_forbidden_split_syms(op: "ComputedBuffer") -> set[Symbol]:
    """Iteration dims that must not be core-split for an indirect op.

    1. **Shared-table data dims** -- the non-row dims of a shared gather/scatter
       table must not advance per core (all cores share the same base address).

    2. **Partial-last-stick entry dims that divide in whole sticks** -- an index
       entry dim whose count is not a whole number of index sticks stays on one
       core when work division splits it in sticks: the last core would iterate
       the padding lanes of the index's last stick and use whatever they hold as
       rows. An entry dim in ``indirect_index_entry_syms`` divides by entries, so
       no core reaches a padding lane and it is not restricted. Only an op in a
       counted loop, where the per-trip index advance must stay stick-aligned,
       keeps this rule.
    """
    syms = shared_indirect_data_syms(op)  # (1)

    # (2) keys off the index's logical entry count (d.ranges[stick_var]).
    by_entry = indirect_index_entry_syms(op)
    index_names = indirect_info_from_op(op).names
    for d in op_read_writes(op).reads:
        if not (isinstance(d, MemoryDep) and d.name in index_names):
            continue
        layout = _fixed_read_layout(V.graph.get_buffer(d.name))
        stick_var = index_stick_var(layout.device_layout, d)
        if stick_var is None or stick_var in by_entry:
            continue
        eps = layout.device_layout.elems_per_stick()
        partial = (
            stick_var in d.ranges and concretize_expr(d.ranges[stick_var]) % eps != 0
        )
        if partial:
            syms.add(stick_var)

    return syms


def indirect_index_entry_stick_sizes(
    op: "ComputedBuffer", rw: "ReadWrites | None" = None
) -> dict[Symbol, int]:
    """Elements per index stick for each variable of ``indirect_index_entry_syms``.

    The variables are those of ``rw``, the op's own dependencies by default. The
    scheduler renames an op's loop variables (``d0`` becomes ``c0``), so a caller
    working on a scheduler node passes ``node.read_writes`` to get the node's.

    Empty for an op in a counted loop: a per-trip index advance must stay
    stick-aligned (``SpyreKernel._check_indirect_index_step``).
    """
    if is_looped(op):
        return {}
    info = indirect_info_from_op(op)
    index_names = info.names
    if not index_names:
        return {}
    sizes: dict[Symbol, int] = {}
    rw = op_read_writes(op) if rw is None else rw
    for d in rw.reads:
        if not (isinstance(d, MemoryDep) and d.name in index_names):
            continue
        layout = _fixed_read_layout(V.graph.get_buffer(d.name))
        sym = index_stick_var(layout.device_layout, d)
        if sym is not None:
            # The largest stick wins, as in ``adjust_it_space_for_sticks``.
            sizes[sym] = max(
                sizes.get(sym, 0), int(layout.device_layout.elems_per_stick())
            )
    syms = set(sizes)
    # A variable that is also the stick of a non-index operand stays in sticks:
    # that operand cannot split inside a stick.
    scatter = info.store.present
    for d in (*rw.reads, *rw.writes):
        if not isinstance(d, MemoryDep) or d.name in index_names:
            continue
        # The shared table's own stick is a data dim, never an entry dim, and its
        # coordinates need the indirect sizes this check does not build.
        if d.is_indirect() or (scatter and d in rw.writes):
            continue
        layout = V.graph.get_buffer(d.name).get_layout()
        if isinstance(layout, MutationLayoutSHOULDREMOVE):
            layout = layout.real_layout()
        if not isinstance(layout, FixedTiledLayout):
            # No device layout to read a stick from: keep every dim in sticks.
            return {}
        try:
            last = device_coordinates(layout.device_layout, d, None)[-1]
        except Unsupported:
            # An access the stick check rejects: keep every dim in sticks.
            return {}
        syms -= last.free_symbols
    return {sym: sizes[sym] for sym in syms}


def indirect_index_entry_syms(
    op: "ComputedBuffer", rw: "ReadWrites | None" = None
) -> frozenset[Symbol]:
    """Stick variables of an op's indirect index operands, split by entry.

    Work division counts such a variable in entries instead of sticks, so a core
    may own fewer than one stick of an index and a partial last stick needs no
    padding lanes. Empty for an op in a counted loop.
    """
    return frozenset(indirect_index_entry_stick_sizes(op, rw))


def indirect_store_entry_syms(
    op: "ComputedBuffer", forbidden: "set[Symbol] | None" = None
) -> set[Symbol]:
    """Find which dimensions of a scatter can be safely parallelized.

    For scatter operations, we can split along the index-entry dimension (giving
    each core different source rows to write). The destination stays shared with
    its row chosen at runtime. This is safe because each core writes to different
    entries.

    ``forbidden`` may be a precomputed ``indirect_forbidden_split_syms(op)`` to
    avoid recomputing it (the caller often already has it); it is computed here
    when omitted.
    """
    from torch._inductor.ir import Scatter

    if not isinstance(op.data, Scatter) or op.data.scatter_mode is not None:
        return set()
    if not indirect_info_from_op(op).store.present:
        return set()
    if forbidden is None:
        forbidden = indirect_forbidden_split_syms(op)
    return set(iteration_space_from_op(op)) - forbidden


def iter_var_id(stick_expr) -> int:
    """Iteration variable index from a stick expr: Mod(d2,64) -> 2, d2 -> 2.
    Returns -1 for constant-zero (scalar/broadcast, no real stick).
    NOTE: this is the loop variable index (suffix of dN), NOT a tensor dimension index."""
    if stick_expr == sympy.S.Zero or not stick_expr.free_symbols:
        return -1
    sym = min(stick_expr.free_symbols, key=str)
    name = str(sym)
    i = len(name) - 1
    while i >= 0 and name[i].isdigit():
        i -= 1
    return int(name[i + 1 :])


def _scatter_iteration_space(rw: ReadWrites) -> dict[sympy.Symbol, sympy.Expr]:
    # _SpyreWrapperCodegenMixin._patch_sizevars installs noop_simplify_loops_impl;
    # without loop merging, the longest dependency range retains the
    # value/index axes hidden by an indirect store.
    return max(
        (dep.ranges for dep in rw.reads_and_writes() if isinstance(dep, MemoryDep)),
        key=len,
        default={},
    ).copy()


def iteration_space(n: SchedulerNode) -> dict[sympy.Symbol, sympy.Expr]:
    if isinstance(n.node.data, Scatter):
        return _scatter_iteration_space(n.read_writes)
    elif isinstance(n.node.data, (Pointwise, Scan)):
        # The iteration space of a Pointwise is that of its output. A Scan's
        # output index also carries the scan symbol, so its write dep already
        # covers every loop (see find_scan_var for which one is the scan).
        return next(iter(n.read_writes.writes)).ranges.copy()
    elif isinstance(n.node.data, Reduction):
        # Output dims from the write dep; reduction dims appended from read deps.
        # Inductor shares sympy symbols across all tensor accesses in a Reduction's
        # inner_fn, so the if-not-in guard correctly deduplicates without producing
        # spurious dims even for multi-input reductions (matmul, conv2d, etc.).
        result = next(iter(n.read_writes.writes)).ranges.copy()
        for dep in n.read_writes.reads:
            # Ordering dependencies still constrain scheduling, but only
            # indexed memory accesses describe iteration coordinates.
            if not isinstance(dep, MemoryDep):
                continue
            for sym, size in dep.ranges.items():
                if sym not in result:
                    result[sym] = size
        return result
    else:
        raise Unsupported("Unexpected node type")


def iteration_space_from_op(op: ComputedBuffer) -> dict[sympy.Symbol, sympy.Expr]:
    """Pre-scheduler version of iteration_space: uses op.get_read_writes() instead
    of SchedulerNode.read_writes."""
    rw = op_read_writes(op)
    if isinstance(op.data, Scatter):
        return _scatter_iteration_space(rw)
    elif isinstance(op.data, (Pointwise, Scan)):
        return next(iter(rw.writes)).ranges.copy()
    elif isinstance(op.data, Reduction):
        # Output dims from write dep; reduction dims appended from read deps.
        # Inductor shares sympy symbols across all tensor accesses in a Reduction's
        # inner_fn, so the if-not-in guard correctly deduplicates without producing
        # spurious dims even for multi-input reductions (matmul, conv2d, etc.).
        result = next(iter(rw.writes)).ranges.copy()
        for dep in rw.reads:
            # Match the scheduled helper without removing any dependencies.
            if not isinstance(dep, MemoryDep):
                continue
            for sym, size in dep.ranges.items():
                if sym not in result:
                    result[sym] = size
        return result
    else:
        raise Unsupported("Unexpected node type")


_V = TypeVar("_V")

# Type alias for the two-namespace split storage: (output_splits, reduction_splits).
# output_splits is keyed by the symbol's coefficient in the write dep's index.
# reduction_splits is keyed by the symbol's coefficient in the first read dep's index.
# The two dicts use different reference indices so their keys never collide.
ItSpaceSplits = tuple[dict[sympy.Expr, int], dict[sympy.Expr, int]]


def coeff_through_floor(expr: sympy.Expr, sym: sympy.Symbol) -> sympy.Expr:
    """``expr.coeff(sym)``, but also finds ``sym``'s coefficient when it
    only appears inside a ``floor(...)`` wrapper.

    ``device_tile_advance_expr`` (the only caller of this helper today) is
    always a sympy ``Add`` where each tiled symbol contributes exactly one
    additive term -- one minted symbol per coarse-tiling level, produced by
    ``views.tiling_expr_to_device_expr``. That term is either a plain
    ``Mul`` (``k*sym``) or ``sympy.floor(k*sym/d)``. ``sympy.Expr.coeff()``
    looks through ``Mul``/``Add`` fine but refuses to look inside
    ``floor()``, silently returning 0 for a genuine free symbol. This
    isolates ``sym``'s own term first, then unwraps one ``floor()`` layer
    before delegating to ``.coeff()``.

    Tiles are always a whole number of sticks, so ``floor()``'s division
    here must always be exact; a non-integer result means an earlier pass
    or ``spyre_hint`` produced an invalid sub-stick tile boundary, and is
    reported as ``Unsupported`` rather than silently truncated.
    """
    terms = expr.args if isinstance(expr, sympy.Add) else (expr,)
    own_term = next((t for t in terms if sym in t.free_symbols), None)
    if own_term is None:
        return sympy.S.Zero
    if isinstance(own_term, sympy.floor):
        coeff = own_term.args[0].coeff(sym)
    else:
        coeff = own_term.coeff(sym)
    if coeff != 0 and not coeff.is_Integer:
        raise Unsupported(
            f"Tile-advance coefficient {coeff} for symbol {sym} in "
            f"{expr!r} is not an integer number of sticks -- tiling below "
            "stick granularity is not supported (check the originating "
            "spyre_hint or coarse-tiling pass)"
        )
    return coeff


def _is_concrete_unit_extent(size: sympy.Expr) -> bool:
    """Whether ``size`` is a compile-time-known extent of 1.

    A symbolic extent carries no compile-time guarantee of triviality (see
    ``views.compute_coordinates``), so only a concrete 1 counts. Shared by
    :func:`unrepresentable_splits_by_index_coeff` and
    :func:`apply_splits_from_index_coeff` so the two stay in lockstep: a
    symbol this predicate calls trivial is one the decoder skips
    unconditionally, so a coefficient collision solely with such a symbol is
    not a real transport hazard.
    """
    return isinstance(size, (int, sympy.Integer)) and int(size) <= 1


def unrepresentable_splits_by_index_coeff(
    splits: dict[sympy.Symbol, int],
    it_space: dict[sympy.Symbol, sympy.Expr],
    write_index: sympy.Expr,
    read_index: sympy.Expr,
) -> list[str]:
    """Report which of ``splits`` (factor > 1 entries) ``splits_by_index_coeff``
    cannot carry losslessly.

    The coefficient-keyed scheduler transport keys output-axis splits by
    their symbol's coefficient in ``write_index``, and reduction-axis splits
    (those absent from ``write_index``) by their coefficient in
    ``read_index``. An axis's split is unrepresentable there when:

    - its symbol's coefficient in the relevant index is 0 (the symbol is not
      a linear term there -- e.g. a kernel-window offset that lives in op
      metadata rather than the index expression), or
    - it shares a nonzero coefficient with a *different*, non-trivial
      (``_is_concrete_unit_extent`` false) symbol of ``it_space`` -- split or
      not: the coefficient-keyed dict holds one entry per coefficient, so the
      decoder cannot tell the two symbols apart and applies the stored split
      to both, splitting an axis the planner meant to leave whole. A
      collision with a symbol of concrete extent 1 is not a hazard:
      ``apply_splits_from_index_coeff`` skips such a symbol unconditionally,
      never consulting the coefficient it shares with anything else.

    ``it_space`` must be every iteration symbol the op defines, not just the
    ones ``splits`` mentions: a caller (such as a user hint) may omit an
    unsplit axis from ``splits`` entirely rather than recording it as 1, and
    that omitted axis can still collide on a coefficient with one that is
    split.

    Returns one description string per unrepresentable axis/collision, empty
    iff ``splits`` is fully representable. This is the single
    collision-detection implementation shared by
    :func:`~.work_division.WorkDivisionContext.is_legal`,
    :func:`~.work_division._apply_user_hint`, and
    :func:`~.work_division.apply_splits` (which must reject an unrepresentable
    candidate before it is ever committed) and by
    :func:`finalize_work_division_for_scheduler` (which must never see a
    non-empty result once those checks hold, and raises if it does).
    """
    write_index_syms = write_index.free_symbols
    reduction_syms = {sym for sym in it_space if sym not in write_index_syms}
    problems: list[str] = []
    for label, index, symbols in (
        ("output", write_index, [s for s in it_space if s not in reduction_syms]),
        ("reduction", read_index, [s for s in it_space if s in reduction_syms]),
    ):
        coeff_syms: dict[sympy.Expr, list[sympy.Symbol]] = {}
        for sym in symbols:
            if _is_concrete_unit_extent(it_space[sym]):
                continue  # the decoder skips this symbol unconditionally
            coeff = index.coeff(sym)
            if coeff != 0:
                coeff_syms.setdefault(coeff, []).append(sym)
        for sym in symbols:
            if splits.get(sym, 1) <= 1:
                continue
            coeff = index.coeff(sym)
            if coeff == 0:
                problems.append(f"{label}:{sym}=absent")
                continue
            collisions = [s for s in coeff_syms.get(coeff, []) if s != sym]
            if collisions:
                problems.append(
                    f"{label}: coeff {coeff} {sym} collides with "
                    f"{', '.join(str(s) for s in collisions)}"
                )
    return problems


def _coeff_splits_from_index(
    splits: dict[sympy.Symbol, _V],
    index: sympy.Expr,
    *,
    skip: "Callable[[_V], bool] | None" = None,
) -> dict[sympy.Expr, _V]:
    """Return a coeff→value dict for symbols with a non-zero coefficient in index.

    The coefficient of a symbol in a flat tensor index expression is stable
    across the pre-scheduling / codegen boundary (same layout strides on both
    sides), so it serves as a symbol-identity key that survives the scheduler's
    renaming.  Symbols absent from index (coeff=0) are not included.

    Entries for which ``skip(value)`` returns True are omitted.
    """
    result: dict[sympy.Expr, _V] = {}
    for sym, value in splits.items():
        if skip is not None and skip(value):
            continue
        coeff = index.coeff(sym)
        if coeff != 0:
            result[coeff] = value
    return result


def splits_by_index_coeff(
    splits: dict[sympy.Symbol, int],
    write_index: sympy.Expr,
    read_index: sympy.Expr,
) -> ItSpaceSplits:
    """Encode a symbol→split dict as scheduler coefficient transport.

    This is intentionally a boundary representation: pre-scheduler passes keep
    symbol-keyed ownership. Coefficients are stable across scheduler renaming,
    but cannot distinguish distinct non-unity splits sharing one coefficient.
    Callers (``WorkDivisionContext.is_legal``, ``_apply_user_hint``, and
    ``apply_splits``) must reject a ``splits`` map
    ``unrepresentable_splits_by_index_coeff`` flags before it is ever
    committed, so this encoder may assume representability holds;
    ``finalize_work_division_for_scheduler`` re-checks it defensively and
    raises rather than encoding a lossy result.

    Only non-unity splits are stored; 1 is the default on the apply side.
    Dimensions absent from both indexes are intentionally omitted.
    """
    skip = lambda v: v <= 1  # noqa: E731
    output_splits = _coeff_splits_from_index(splits, write_index, skip=skip)
    write_index_syms = write_index.free_symbols
    # Reduction splits: symbols not in write_index but in read_index
    reduction_only = {
        sym: val for sym, val in splits.items() if sym not in write_index_syms
    }
    reduction_splits = _coeff_splits_from_index(reduction_only, read_index, skip=skip)
    return output_splits, reduction_splits


def make_iteration_space_ownership(
    op: Operation, splits: dict[sympy.Symbol, int]
) -> TensorWorkDivision:
    """Return ownership of all iteration axes, including reduction axes.

    Keep the physical core count explicit: an output view may omit an axis
    being summed without reducing the number of participating cores.
    """
    iter_space = iteration_space_from_op(op)
    work_slices = {sym: int(splits.get(sym, 1)) for sym in iter_space}
    dim_splits = tuple(work_slices.values())
    reduced = _k_fast_dim(op, work_slices)
    contiguous_dim = None if reduced is None else tuple(iter_space).index(reduced)
    # Keep the selected mapping with its splits through LX planning. Physical
    # views preserve this core order after the legacy scheduler transport keeps
    # only the operation's split counts.
    return TensorWorkDivision(
        work_slices,
        core_to_slice_mapping(
            tuple(iter_space),
            dim_splits,
            math.prod(dim_splits),
            contiguous_dim=contiguous_dim,
        ),
        num_cores=math.prod(dim_splits),
    )


def commit_iteration_space_ownership(
    op: Operation, splits: dict[sympy.Symbol, int]
) -> None:
    """Commit pre-scheduler symbol-keyed split and core ownership."""
    op.iteration_space_ownership = make_iteration_space_ownership(op, splits)


def commit_tensor_work_division(op: Operation, ownership: TensorWorkDivision) -> None:
    """Commit physical owners, completing omitted unsplit operation loops."""

    symbols = tuple(iteration_space_from_op(op))
    split_symbols = set(ownership.work_slices)
    owner_symbols = set(ownership.core_id_to_work_slice)
    if split_symbols != owner_symbols:
        raise ValueError("committed ownership split and owner symbols differ")
    unknown = split_symbols - set(symbols)
    if unknown:
        raise ValueError(
            "committed ownership has unknown operation loops: "
            f"{sorted(map(str, unknown))}"
        )

    # A physical view records only dimensions that divide the tensor. Missing
    # operation loops are therefore unambiguously local: one slice, slot zero.
    committed = TensorWorkDivision(
        {symbol: int(ownership.work_slices.get(symbol, 1)) for symbol in symbols},
        {
            symbol: ownership.core_id_to_work_slice.get(symbol, sympy.S.Zero)
            for symbol in symbols
        },
        num_cores=ownership.physical_core_count,
    )
    committed.to_core_slices(committed.physical_core_count)
    op.iteration_space_ownership = committed


def select_work_division_transport_indexes(
    op: Operation, rw: ReadWrites, it_space: dict[sympy.Symbol, sympy.Expr]
) -> tuple[sympy.Expr, sympy.Expr]:
    """Choose the write/read indexes for legacy coefficient-keyed transport.

    Pre-scheduler work division is keyed by iteration symbols, but Scheduler's
    ``op_it_space_splits`` transport keys output splits by a write-index
    coefficient and reduction-only splits by a read-index coefficient. Encoding
    and later decoding must select the same indexes: changing the read can map a
    reduction symbol to a different coefficient.

    The write reference is the first ``MemoryDep`` write. Normally the read
    reference is the first non-indirect ``MemoryDep`` read, falling back to the
    first memory read and then the write for read-free operations. ``keep_by_index``
    operations instead choose the read whose free symbols overlap the most with
    the iteration symbols absent from the write, because that read best exposes
    their reduction axes.

    Raises:
        Unsupported: if the operation has no ``MemoryDep`` write and therefore
            cannot be represented by this transport.
    """
    write = next((d for d in rw.writes if isinstance(d, MemoryDep)), None)
    if write is None:
        raise Unsupported(f"{op.get_name()} has no MemoryDep write for work division")
    write_index = write.index
    if is_index_masking_op(op):
        reduction_vars = set(it_space) - write_index.free_symbols
        read_index = read_with_max_reduction_overlap(rw.reads, reduction_vars)
        if read_index is not None:
            return write_index, read_index
    first_read = next((d for d in rw.reads if isinstance(d, MemoryDep)), None)
    read = next(
        (d for d in rw.reads if isinstance(d, MemoryDep) and not d.is_indirect()),
        first_read,
    )
    return write_index, read.index if read is not None else write_index


def work_division_transport_indexes(
    op: Operation,
    rw: ReadWrites,
    it_space: dict[sympy.Symbol, sympy.Expr],
    splits: dict[sympy.Symbol, int] | None = None,
    *,
    message_prefix: str = "work division for",
) -> tuple[sympy.Expr, sympy.Expr] | None:
    """Select scheduler indexes; optionally reject an unrepresentable split.

    Operations without an indexed write do not use the coefficient transport.
    Legality callers pass ``splits`` to apply the same losslessness check;
    candidate contexts omit it and cache the selected indexes. ``message_prefix``
    identifies the requesting pass in rejection diagnostics.
    """
    if not any(isinstance(dep, MemoryDep) for dep in rw.writes):
        return None
    write_index, read_index = select_work_division_transport_indexes(op, rw, it_space)
    if splits is None:
        return write_index, read_index
    problems = unrepresentable_splits_by_index_coeff(
        splits, it_space, write_index, read_index
    )
    if problems:
        raise Unsupported(
            f"{message_prefix} {op.get_name()} split {splits} cannot be represented "
            "by the scheduler's coefficient-keyed transport: "
            f"{'; '.join(problems)}."
        )
    return write_index, read_index


def finalize_work_division_for_scheduler(graph: GraphLowering) -> None:
    """Convert committed symbol ownership to legacy scheduler split transport.

    Reject split maps the scheduler cannot carry losslessly. Recurse through
    LoopNodes because the pass may run before they are expanded.
    """
    for op in all_ops(graph.operations):
        ownership = getattr(op, "iteration_space_ownership", None)
        if ownership is None:
            continue
        it_space = iteration_space_from_op(op)
        rw = op_read_writes(op)
        indexes = work_division_transport_indexes(
            op, rw, it_space, ownership.work_slices
        )
        if indexes is None:
            continue
        write_index, read_index = indexes
        op.op_it_space_splits = splits_by_index_coeff(
            ownership.work_slices, write_index, read_index
        )
        delattr(op, "iteration_space_ownership")


def apply_splits_from_index_coeff(
    coeff_splits: ItSpaceSplits,
    write_index: sympy.Expr,
    read_index: sympy.Expr,
    sched_it_space: dict[sympy.Symbol, sympy.Expr],
) -> dict[sympy.Symbol, int]:
    """Reconstruct a scheduler-symbol→split dict from an ItSpaceSplits pair.

    Output dims (non-zero coeff in write_index) are looked up in
    coeff_splits[0]; reduction dims (zero coeff in write_index) are looked up
    in coeff_splits[1] via their coefficient in read_index.  Symbols not found
    in either dict default to 1.
    """
    output_coeff_splits, reduction_coeff_splits = coeff_splits
    result: dict[sympy.Symbol, int] = dict.fromkeys(sched_it_space, 1)
    for sym, size in sched_it_space.items():
        # Skip iteration vars with a compile-time-known trivial range; see
        # _is_concrete_unit_extent. TODO(issue#1373): replace with a fuller
        # sympy-aware predicate for symbolic ranges.
        if _is_concrete_unit_extent(size):
            continue
        wc = write_index.coeff(sym)
        if wc != 0:
            if wc in output_coeff_splits:
                result[sym] = output_coeff_splits[wc]
        else:
            rc = read_index.coeff(sym)
            if rc != 0 and rc in reduction_coeff_splits:
                result[sym] = reduction_coeff_splits[rc]
    return result


def iteration_space_with_splits(
    op: Operation,
    rw: ReadWrites,
    it_space: dict[sympy.Symbol, sympy.Expr],
) -> dict[sympy.Symbol, tuple[sympy.Expr, int]]:
    """Attach the operation's committed work-division splits to loop symbols."""

    splits: dict[sympy.Symbol, int] = {}
    if hasattr(op, "op_it_space_splits"):
        write_index, read_index = select_work_division_transport_indexes(
            op, rw, it_space
        )
        splits = apply_splits_from_index_coeff(
            op.op_it_space_splits, write_index, read_index, it_space
        )
    return {dim: (extent, int(splits.get(dim, 1))) for dim, extent in it_space.items()}


# The following restickify helpers are used only by the restickify
# but are here to avoid circular dependences in those files


def _const_outer_dim_for_stick(stl: SpyreTensorLayout, idc: list) -> int | None:
    """Pick the outer device dim a stick variable that is absent from idc occupies.

    Prefers a zero-coordinate dim in the stick's own valid_elements group, so the
    restickify rewrites the stick group rather than an unrelated size-1 dim (which
    would leave one dim in two valid_elements keys).

    A read of a slice that starts on a stick boundary pins the dim that counts the
    sticks to the stick the offset names, so its coordinate is a nonzero constant
    (``x[:, 64:128]`` of an fp16 ``[128, 128]`` reads at ``[1, d0, d1]``).  With no
    zero coordinate in the stick's group, that dim is the one: it is in the stick's
    group and steps one stick of the stick's host dim.  A zero elsewhere (a leading
    ``x[0]`` dim) is not the count dim, so it does not stop that search.

    Only when neither is found does it fall back to the first zero-coordinate dim.
    """
    zeros = [j for j in range(len(idc) - 1) if idc[j] == sympy.S.Zero]
    stick_dim = len(stl.device_size) - 1
    stick_key = next((k for k in stl.valid_elements if stick_dim in k), ())
    in_group = next((j for j in zeros if j in stick_key), None)
    if in_group is not None:
        return in_group
    stick_step = stl.stride_map[stick_dim] * stl.device_size[stick_dim]
    counted = next(
        (
            j
            for j in range(len(idc) - 1)
            if j in stick_key and idc[j].is_Integer and stl.stride_map[j] == stick_step
        ),
        None,
    )
    return counted if counted is not None else next(iter(zeros), None)


def restickify_device_size(
    old_device_size: list,
    old_sd_outer_dim: int,
    old_sd_host_size: int,
    new_sd_outer_dim: int,
    new_sd_host_size: int,
    stick_size: int,
) -> list:
    """Computes the new device size after a restickify is performed
    moving the stick from old_sd to new_sd."""
    new_device_size = list(old_device_size)
    new_device_size[-1] = stick_size
    new_device_size[old_sd_outer_dim] = (
        new_sd_host_size + stick_size - 1
    ) // stick_size
    new_device_size[new_sd_outer_dim] = old_sd_host_size
    return new_device_size


def restickify_stride_map(
    old_stride_map: list,
    old_sd_outer_dim: int,
    old_sd_host_stride: int,
    new_sd_outer_dim: int,
    new_sd_host_stride: int,
    stick_size: int,
) -> list:
    """Computes the new stride_map after a restickify is performed moving the stick from old_sd to new_sd."""
    new_stride_map = list(old_stride_map)
    new_stride_map[-1] = new_sd_host_stride
    new_stride_map[old_sd_outer_dim] = (
        0 if new_sd_host_stride <= 0 else new_sd_host_stride * stick_size
    )
    new_stride_map[new_sd_outer_dim] = old_sd_host_stride
    return new_stride_map


def _host_size_stride_for_expr(
    expr: sympy.Expr,
    host_coords: list[sympy.Expr],
    host_size: list[int],
    host_stride: list[int],
    arg: "PropArg",
    label: str,
    stick_size: int,
) -> "tuple[int, int] | None":
    """Return (host_size, host_stride) for the host dim group that expr maps to.

    Uses ``_factorized_chain`` to discover all host dims that carry the
    expression's variable.  Multi-dim results represent a factorized layout
    (e.g. old stick variable spread across outer dims) and the collapsed size is
    returned.  Single-dim results are validated for coord-offset compatibility
    (rejects sliced tensors where coord and expr have different offsets).
    """
    if len(expr.free_symbols) != 1:
        return None
    var = next(iter(expr.free_symbols))
    from .propagate_layouts import _factorized_chain  # noqa: PLC0415

    if var not in arg.dep.ranges:
        # Indirect gather index (e.g. x[..., i] where i comes from another tensor):
        # the symbol is not a loop variable so it is absent from dep.ranges. It
        # resolves to the one host dim whose coordinate carries it; more than one
        # would be ambiguous.
        dims = [d for d, c in enumerate(host_coords) if var in c.free_symbols]
        if is_indirect(var.name) and len(dims) == 1:
            return host_size[dims[0]], host_stride[dims[0]]
        return None
    try:
        host_dims, _var_range, var_stride = _factorized_chain(
            arg, host_coords, host_size, host_stride, var, label
        )
    except Unsupported:
        return None
    if len(host_dims) > 1:
        # Genuine factorized layout across multiple host dims.
        return math.prod(host_size[d] for d in host_dims), var_stride
    # Single host dim: _factorized_chain ignores coord offsets; verify that the
    # coord is offset-compatible with the expression modulo the stick size (e.g.
    # a sliced tensor with ic=[d0, d1+32] and expr=Mod(d1,64) is invalid because
    # 32 is not a multiple of 64). A coord offset that is itself a whole number
    # of sticks (e.g. +704 with stick_size=64) leaves the stick expression's
    # reduced form unchanged and is a valid, stick-aligned slice.
    d = host_dims[0]
    coord = host_coords[d]
    offset_diff = (coord - expr).xreplace({var: 0})
    if sympy.Mod(offset_diff, stick_size) != 0:
        return None
    return host_size[d], host_stride[d]


def compute_restickify_target_layout(
    stl: SpyreTensorLayout,
    host_layout: FixedLayout,
    target_stick_expr,
    ic: list,
    idc: list,
    *,
    arg: "PropArg",
    label: str = "",
) -> "SpyreTensorLayout | None":
    """Compute the target STL that results from moving stl's stick to the loop
    variable of target_stick_expr.

    Only the target's variable is used, not which part of it the target names:
    the new stick holds that variable's innermost values.  When the variable is
    held by one device dim, that dim moves to the stick.  When it is spread over
    several, only its innermost dim (smallest host stride) moves, sized by that
    dim's valid extent alone, and the others keep their part; if that extent is
    not a whole number of sticks, the result is None.  So for ``k = 128*h + d``
    held as ``floor(k/128)`` and ``Mod(k, 128)``, a target of ``floor(k/128)``
    still puts ``Mod(k, 64)`` (from ``d``) on the stick.

    A target_stick_expr of 0 is the stick of a size-1 dim, which has no host dim
    to match; it is handled by compute_size1_restickify_layout.  Any other
    constant is a stick offset, which cannot be targeted.

    This function's contract is to *move* the stick.  The caller is responsible
    for ensuring ``target_stick_expr`` is not already the stick expression of
    ``stl`` — passing a layout that does not need restickifying is a misuse.
    Use ``_find_existing_candidate`` in ``propagate_layouts.py`` to detect that
    case first.

    Returns None if the restickify is infeasible.

    ``arg`` and ``label`` are forwarded to ``_host_size_stride_for_expr`` to
    enable resolution of factorized (FloorDiv) coordinate expressions via
    ``_factorized_chain``.
    """
    if target_stick_expr == sympy.S.Zero:
        return compute_size1_restickify_layout(stl, host_layout, ic, idc, arg=arg)
    if not target_stick_expr.free_symbols:
        return None
    host_size = [concretize_expr(s) for s in host_layout.size]
    host_stride = [concretize_expr(s) for s in host_layout.stride]
    # The stick width of the buffer stl describes, not of its logical dtype: a
    # torch.bool host layout is stored in its producing format (fp16 or fp32,
    # _BOOL_EQUIVALENT_DTYPES in dtype_ops.py), and get_elem_in_stick(bool)
    # hardcodes the fp16 width, which would size an fp32-format target's stick
    # at 64 elements instead of 32.
    stick_size = stl.elems_per_stick()
    new_sd_size_stride = _host_size_stride_for_expr(
        target_stick_expr, ic, host_size, host_stride, arg, label, stick_size
    )
    if new_sd_size_stride is None:
        return None
    new_sd_host_size, new_sd_host_stride = new_sd_size_stride
    old_stick_expr = idc[-1]
    new_var = next(iter(target_stick_expr.free_symbols))
    if old_stick_expr.free_symbols:
        old_sd_size_stride = _host_size_stride_for_expr(
            old_stick_expr, ic, host_size, host_stride, arg, label, stick_size
        )
        if old_sd_size_stride is None:
            return None
        old_sd_host_size, old_sd_host_stride = old_sd_size_stride
        old_var = next(iter(old_stick_expr.free_symbols))
        old_var_outer_dims = [
            j for j in range(len(idc) - 1) if old_var in idc[j].free_symbols
        ]
    else:
        # Constant stick expression: the old stick dim has no variable (size-1
        # contraction dim in matmul).  Callers are responsible for rejecting this
        # case for non-matmul ops before calling here.
        old_sd_host_size, old_sd_host_stride = 1, 1
        old_var_outer_dims = []
        old_var = None
    if len(old_var_outer_dims) > 1:
        return None
    old_device_size = list(stl.device_size)
    old_stride_map = list(stl.stride_map)
    old_sd_outer_dim = next(
        iter(old_var_outer_dims),
        _const_outer_dim_for_stick(stl, idc),
    )
    if old_sd_outer_dim is None:
        return None
    candidates = [j for j in range(len(idc) - 1) if new_var in idc[j].free_symbols]
    if not candidates:
        return None
    if len(candidates) > 1:
        # The new stick variable spans several outer dims.  Move only the dim
        # with the smallest host stride (its lowest digits) to the stick, sized
        # by that dim alone; its other dims keep their part of the variable.
        new_sd_outer_dim = min(candidates, key=lambda j: stl.stride_map[j])
        # Size the dim by its valid extent, not its device extent: a dim padded
        # on the device (61 to 64) still holds Mod(var, 61).
        new_sd_host_size = stl.valid_elements.get(
            (new_sd_outer_dim,), stl.device_size[new_sd_outer_dim]
        )
        new_sd_host_stride = stl.stride_map[new_sd_outer_dim]
        # The stick holds only that dim's part of the variable, so its coordinate
        # is Mod(var, size).  Only a size that is a multiple of stick_size gives
        # Mod(var, stick_size); any other size (for example 16, or 61 padded to
        # 64) gives a stick coordinate that is not Mod(var, stick_size).
        if new_sd_host_size % stick_size != 0:
            return None
    else:
        new_sd_outer_dim = candidates[0]
    # Swapping one device axis cannot preserve another host dimension folded
    # into it (for example page * block_size + token in a paged cache).
    old_sd_free = idc[old_sd_outer_dim].free_symbols - ({old_var} if old_var else set())
    if old_sd_free or idc[new_sd_outer_dim].free_symbols - {new_var}:
        return None
    device_size = restickify_device_size(
        old_device_size,
        old_sd_outer_dim,
        old_sd_host_size,
        new_sd_outer_dim,
        new_sd_host_size,
        stick_size,
    )
    stride_map = restickify_stride_map(
        old_stride_map,
        old_sd_outer_dim,
        old_sd_host_stride,
        new_sd_outer_dim,
        new_sd_host_stride,
        stick_size,
    )
    return SpyreTensorLayout(
        device_size,
        stride_map,
        stl.device_dtype,
        restickify_valid_elements(
            stl,
            old_sd_outer_dim,
            old_sd_host_size,
            new_sd_outer_dim,
            new_sd_host_size,
        ),
    )


def compute_size1_restickify_layout(
    stl: SpyreTensorLayout,
    host_layout: FixedLayout,
    ic: list,
    idc: list,
    *,
    arg: "PropArg",
    label: str = "",
) -> "SpyreTensorLayout | None":
    """Compute the target STL that results from moving stl's stick onto a size-1 dim.

    Each stick then holds one element. The size-1 dim need not exist on the host:
    it behaves the same whether it is real or synthetic.

    ``arg`` and ``label`` are forwarded to ``_host_size_stride_for_expr`` to
    enable resolution of factorized (FloorDiv) coordinate expressions via
    ``_factorized_chain``.

    Returns None if the restickify is infeasible.
    """
    host_size = [concretize_expr(s) for s in host_layout.size]
    host_stride = [concretize_expr(s) for s in host_layout.stride]
    old_stick_expr = idc[-1]
    # As in compute_restickify_target_layout: the stick width of the buffer
    # itself, so a bool stored in the fp32 format is not sized as fp16.
    stick_size = stl.elems_per_stick()
    ss = _host_size_stride_for_expr(
        old_stick_expr, ic, host_size, host_stride, arg, label, stick_size
    )
    if ss is None:
        return None
    old_sd_host_size, old_sd_host_stride = ss
    old_var = next(iter(old_stick_expr.free_symbols))
    old_var_outer_dims = [
        j for j in range(len(idc) - 1) if old_var in idc[j].free_symbols
    ]
    if len(old_var_outer_dims) > 1:
        # The old stick variable is spread over several outer device dims (a
        # factorized layout): there is no single dim to repurpose, and picking
        # one overwrites an unrelated dim.
        return None
    old_sd_outer_dim = next(
        iter(old_var_outer_dims),
        _const_outer_dim_for_stick(stl, idc),
    )
    if old_sd_outer_dim is None:
        return None
    # Reuse a device dim of size 1 whose coordinate is the literal 0 (a real size-1
    # dim, or padding). A larger dim can also read as 0 when the access is pinned
    # to its first entry (e.g. x[0] of a [64, 128] tensor); reusing it would drop
    # the rest of the buffer from the layout. Without one, the old stick's
    # elements take over its own outer dim, one element per stick.
    new_sd_outer_dim = next(
        (
            j
            for j in range(len(idc) - 1)
            if j != old_sd_outer_dim
            and idc[j] == sympy.S.Zero
            and stl.device_size[j] == 1
        ),
        old_sd_outer_dim,
    )
    # A size-1 dim has one element and maps to no host stride, as in
    # dim_map_to_stride_map in spyre_tensor_impl.cpp.
    device_size = restickify_device_size(
        list(stl.device_size),
        old_sd_outer_dim,
        old_sd_host_size,
        new_sd_outer_dim,
        1,
        stick_size,
    )
    stride_map = restickify_stride_map(
        list(stl.stride_map),
        old_sd_outer_dim,
        old_sd_host_stride,
        new_sd_outer_dim,
        -1,
        stick_size,
    )
    if old_sd_outer_dim == new_sd_outer_dim:
        # Synthetic size-1 dim reuses the old outer slot: the stick group keeps
        # its key but its count becomes 1 (one element per stick).
        stick_dim = len(stl.device_size) - 1
        old_stick_key = next((k for k in stl.valid_elements if stick_dim in k), None)
        # No stick group (extents unknown): nothing to update, so stay unknown.
        new_ve = (
            {}
            if old_stick_key is None
            else {
                k: (1 if k == old_stick_key else v)
                for k, v in stl.valid_elements.items()
            }
        )
    else:
        new_ve = restickify_valid_elements(
            stl,
            old_sd_outer_dim,
            old_sd_host_size,
            new_sd_outer_dim,
            1,
        )
    return SpyreTensorLayout(device_size, stride_map, stl.device_dtype, new_ve)


def stick_compatible(
    coords: "list[list[sympy.Expr]]", stls: "list[SpyreTensorLayout]"
) -> bool:
    """Return True if all tensors are stick-compatible.

    coords: list of device_coordinates() results, one per tensor.
    stls: the layout of each tensor, in the same order, used to find its stick
        dims. A stick can span several device dims, so a tensor may contribute
        several stick variables.

    Compatible means: the union of stick variables (free symbols in the stick-dim
    coordinates) across all tensors has at most as many elements as the largest
    stick-dim count of any tensor (at least one), and is disjoint from the union
    of nonstick variables (free symbols in all other device coordinates,
    excluding each tensor's own stick variables). For single-dim sticks this is
    the original rule: at most one stick variable, disjoint from the others.
    """
    stick_vars: set[sympy.Symbol] = set()
    nonstick_vars: set[sympy.Symbol] = set()
    max_stick_dims = 1
    for dc, stl in zip(coords, stls):
        sticks = set(stick_dims(stl)) or {len(dc) - 1}
        max_stick_dims = max(max_stick_dims, len(sticks))
        tensor_stick_vars: set[sympy.Symbol] = set()
        for d in sticks:
            tensor_stick_vars |= dc[d].free_symbols
        stick_vars |= tensor_stick_vars
        for d, coord in enumerate(dc):
            if d not in sticks:
                nonstick_vars |= coord.free_symbols - tensor_stick_vars
    return len(stick_vars) <= max_stick_dims and stick_vars.isdisjoint(nonstick_vars)


def is_sparse_stl(stl) -> bool:
    """Return True if stl has the stride_map pattern of a sparse Spyre layout.

    A sparse layout is produced by a reduction along the stick dimension:
    the stick dim (device_size[-1] == elems_per_stick) is synthetic with
    stride_map[-1] == 0 (no corresponding host stride).

    A device tensor has a device_size and stride_map. Remove the dimensions of
    size one from both lists. The stride of a dimension is the prod of the
    dimensions to its right. Consider all dimensions whose stride is not a
    multiple of num_elements_per_stick. A tensor is sparse iff the matching
    stride_map elements are all less than or equal to zero.
    """
    dev_stride = 1
    sparse = False
    elems_per_stick = stl.elems_per_stick()
    for dev_size, host_stride in zip(
        reversed(stl.device_size), reversed(stl.stride_map)
    ):
        if dev_size != 1:
            if dev_stride % elems_per_stick != 0:
                if host_stride > 0:
                    return False
                else:
                    sparse = True
            else:
                break
            dev_stride *= dev_size
    return sparse


def expand_sparse(in_stl, output: FixedLayout) -> tuple[bool, SpyreTensorLayout]:
    """The canonical dense STL of ``output``, and whether ``in_stl`` needs a restickify
    into it.

    A sparse input restickifies into the dense canonical layout. That restickify is
    size-1 on the sparse side, so the padding pass gives the target the size-64 gap
    dim its sweep needs (``_pad_elided_dim``), as for any other size-1 restickify.
    """
    c_size = [concretize_expr(s) for s in output.size]
    c_stride = [concretize_expr(s) for s in output.stride]

    out_stl = SpyreTensorLayout(
        c_size, c_stride, output.dtype, list(range(len(output.size)))
    )

    in_is_sparse = is_sparse_stl(in_stl)
    out_is_sparse = is_sparse_stl(out_stl)

    if not in_is_sparse:
        assert not out_is_sparse

    restick = len(in_stl.device_size) > 1 and in_is_sparse and not out_is_sparse
    return restick, out_stl


def sparse_stl_from_sizes_strides(
    sizes: list, strides: list, dtype
) -> SpyreTensorLayout:
    """Build a sparse SpyreTensorLayout from concrete host sizes and strides: the
    stick moves onto a new size-1 dim (the ``-1`` ``dim_order`` sentinel) and the
    host dims are kept.  The former stick dim becomes the outermost device dim.

    dim_order convention (``SpyreTensorLayout`` in spyre_tensor_impl.cpp): the
    C++ constructor puts ``dim_order[1]`` in the OUTERMOST device slot, the entry
    ``-1`` (the new size-1 dim) in the slot second from the innermost, and
    ``dim_order[0]`` in the slot just before the stick.  So for rank above 2 the
    list is rebuilt as ``[outer_first[0], outer_first[-1]] + outer_first[1:-1]``:
    the stick (smallest stride, ``outer_first[-1]``) is ``dim_order[1]``, outermost.
    Do not "simplify" this to a plain sort; TestHostSparseLayout checks the result.

    The former stick dim is the one padded to a whole number of sticks, and the
    padding is added at the end of that dim.  Only when it is outermost does the
    padding sit at the end of the buffer, where a consumer that reads the sparse
    tensor as one run of sticks expects it; inside another dim larger than 1 it
    would fall between the slices of that dim."""
    outer_first = sorted(range(len(sizes)), key=lambda d: -strides[d])
    if len(outer_first) > 2:
        outer_first = [outer_first[0], outer_first[-1]] + outer_first[1:-1]
    return SpyreTensorLayout(sizes, strides, dtype, outer_first + [-1])


def sparse_stl_from_host(
    host: FixedLayout, dtype: "torch.dtype | None" = None
) -> SpyreTensorLayout:
    """Build a SpyreTensorLayout from the host shape of ``host``: the stick moves
    onto a new size-1 dim and the other host dims are kept.  The former stick dim
    becomes the outermost device dim.

    Used only when no device layout of the input can be restickified, so the host
    shape is the only source of dims (see ``propagate_layouts``).  The layout
    itself is built by ``sparse_stl_from_sizes_strides``, which owns the
    dim_order convention.

    ``dtype`` overrides ``host.dtype`` for an op whose layout dtype differs from
    its host dtype (for example a bool output)."""
    sizes = [int(concretize_expr(v)) for v in host.size]
    strides = [int(concretize_expr(v)) for v in host.stride]
    return sparse_stl_from_sizes_strides(
        sizes, strides, host.dtype if dtype is None else dtype
    )


def restickify_dense_stl_to_sparse(
    stl: SpyreTensorLayout, in_host: FixedLayout
) -> "SpyreTensorLayout | None":
    """The sparse layout of ``in_host`` that keeps the outer dim order of the dense
    ``stl`` and moves the stick to the outermost device slot.

    The device dims of ``stl`` are read outermost first, and each is matched to a
    host dim by its stride.  The stick's outer part (stride ``stick_size`` times the
    stick's host stride) is the stick dim itself, so it is skipped here.  The
    result is built with the ``dim_order`` convention of ``sparse_stl_from_host``.

    Returns None when a device dim cannot be matched to a host dim.
    """
    sizes = [int(concretize_expr(v)) for v in in_host.size]
    strides = [int(concretize_expr(v)) for v in in_host.stride]
    stick_size = stl.elems_per_stick()
    stick_stride = stl.stride_map[-1]
    stick_dim = next(
        (d for d in range(len(sizes)) if sizes[d] > 1 and strides[d] == stick_stride),
        None,
    )
    if stick_dim is None:
        return None
    outer_first = [stick_dim]
    for j in range(len(stl.device_size) - 1):
        s = stl.stride_map[j]
        if stl.device_size[j] == 1 or s == 0 or s == stick_size * stick_stride:
            continue
        d = next(
            (d for d in range(len(sizes)) if sizes[d] > 1 and strides[d] == s), None
        )
        if d is None or d in outer_first:
            return None
        outer_first.append(d)
    outer_first += [d for d in range(len(sizes)) if d not in outer_first]
    dim_order = [outer_first[-1]] + outer_first[:-1] + [-1]
    return SpyreTensorLayout(sizes, strides, in_host.dtype, dim_order)


def reduction_type_of(op: "Operation | None") -> "str | None":
    """``op``'s reduction type, or ``None`` when it is not a reduction."""
    data = getattr(op, "data", None)
    return data.reduction_type if isinstance(data, Reduction) else None


def non_stick_reduction_vars(
    reduction_type: "str | None", in_dep: MemoryDep, out_dep: MemoryDep
) -> "set[sympy.Symbol] | None":
    """The reduced loop variables, when the reduction cannot reduce along the
    stick dim (``REDUCTIONS_NON_STICK_DIM_ONLY``, backend #4409); else ``None``.

    The one source of truth for both places that pick a relocation target --
    ``compute_restickify_needed`` and ``_reduction_layout_from_stl``. They pick
    independently, and a disagreement between them is exactly the bug this
    guards: one declining to preserve the layout while the other restickified
    the input onto the reduced dim is what raised ``UnalignedStickSplit``.

    Every reduced variable is forbidden, not an arbitrary one of them. Only
    ``prod`` is in the set today and it reduces a single dim, so the two are the
    same today; picking one would stop guarding the moment that is not true.
    """
    if reduction_type not in REDUCTIONS_NON_STICK_DIM_ONLY:
        return None
    return reduced_loop_vars((in_dep,), out_dep)


def output_is_indirectly_mutated(op: "Operation | None") -> bool:
    """Whether another op scatters into ``op``'s output with an indirect index.

    ``index_put_`` on a view of ``op``'s output is lowered as a second op whose
    ``MutationLayoutSHOULDREMOVE`` targets that output and whose write index
    carries an indirect symbol (``d1 + 1024*tmp0``). The dim that index selects
    has to stay off the stick. When it is the stick, ``nonstick_dim_order``
    re-tiles the destination so each entry sits on a stick of its own, and
    ``compute_size1_restickify_target`` cannot build that re-tile out of a
    relocated layout: ``(8, 32, 32)`` written as ``(8, 1024)`` raised "cannot
    re-tile buf1: no size-1 stick target", where main compiles through the
    sparse layout and reaches the backend. Relocating onto the dim the scatter
    indexes is the one choice the relocation must not make here, and the reshape
    leaves no other dim alone, so these reads are left to the sparse layout
    exactly as main leaves them.

    The mutating op is already in the graph when its target's layout is decided,
    so this looks forward without needing a second pass.

    TODO(#5872): forbid only the dim the scatter indexes and relocate onto
    another, instead of declining whenever the output is scattered into.
    """
    get_name = getattr(op, "get_name", None)
    if get_name is None:
        return False
    out_name = get_name()
    try:
        operations = list(all_ops(V.graph.operations))
    except (AttributeError, KeyError, RuntimeError):
        return False
    for other in operations:
        layout = getattr(other, "layout", None)
        if not isinstance(layout, MutationLayoutSHOULDREMOVE):
            continue
        # The target is the buffer, or any depth of MutableBox/BaseView around
        # it; both wrapper families expose the next layer as ``.data``.
        target, target_name = layout.target, None
        while target is not None and target_name is None:
            getter = getattr(target, "get_name", None)
            target_name = getter() if getter is not None else None
            target = getattr(target, "data", None)
        if target_name != out_name:
            continue
        # Dep.is_indirect() is torch's own test and is False for a StarDep,
        # which carries no index at all.
        if any(write.is_indirect() for write in other.get_read_writes().writes):
            return True
    return False


def dense_relocation_serves_read(
    stl: SpyreTensorLayout,
    in_host: FixedLayout,
    dep: MemoryDep,
    indirect_sizes: "dict[sympy.Symbol, int] | None" = None,
    *,
    op: "Operation | None" = None,
    forbidden_stick_syms: "set[sympy.Symbol] | None" = None,
) -> "SpyreTensorLayout | None":
    """A dense layout of ``in_host`` with the stick moved to another real dim, when
    it can serve the read of ``dep`` that ``stl`` cannot, else ``None``.

    ``forbidden_stick_syms`` are loop variables that must not land on the stick: a
    ``prod`` cannot reduce along the stick dim (backend #4409), and the widest dim
    a reshape leaves alone is often the reduced one. A candidate whose stick would
    carry one of them is skipped and the next one tried
    (``non_stick_reduction_vars`` builds the set).

    A reshape that cuts the stick dim (``[4, 512, 20, 20]`` read as
    ``[4, 4, 128, 400]``) is legal once a dim the reshape leaves alone carries the
    stick: the cut dims are then off the stick, where cutting a row is plain
    indexing. This is the stick relocation layout propagation already does for
    most ops, and it keeps the tensor dense, so it is tried before the sparse layout
    (``sparse_target_for_unservable_read``), which costs ``elems_per_stick`` times the
    memory. Larger dims are tried first; the first that serves the read wins.

    The restickify into the layout this returns is a dense one whose new stick dim
    is one stick wide, so it carries the per-core span limit of #6132, as the
    sparse layout carries #6113.

    Candidates are tried widest first, but a dim narrower than a stick is still
    padded up to one, so "dense" is not free: relocating onto a size-4 dim costs
    4x the elements it holds, 16x at fp16. That stays well under the sparse
    layout's elems_per_stick (64x at fp16), which is why it is still preferred,
    but EdgeCostMap prices every restickify by its input size and cannot see the
    difference, so it cannot choose between two relocations on cost.
    """
    if (
        stl.device_dtype not in RESTICKIFY_SUPPORTED_DEVICE_DTYPES
        or stl.element_arrangement != ElementArrangement.STANDARD
        or is_sparse_stl(stl)
        or try_device_coordinates(stl, dep, indirect_sizes, op=op) is not None
        or output_is_indirectly_mutated(op)
    ):
        return None
    # A read at an offset (a slice, `x[1:].reshape(4, 28, 16)`) is left to the
    # sparse layout.  The relocated coordinates are right -- the stick carries the
    # offset, `d0 + 1` -- but the restickify copies the whole buffer and the
    # consumer then reads the copy at `Mod(c0, 64)`, dropping the offset, so every
    # element comes out one stick position off.  Returning the target anyway
    # silently produced wrong values on (5, 448)[1:].reshape(4, 28, 16), which main
    # gets right through the sparse layout.
    #
    # Only the loop variables and the indirect addresses are zeroed, not every
    # free symbol: a dynamic slice start (`x[k:]`, index `448*d0 + 448*s1 + ...`)
    # is just as much an offset, and zeroing `s1` too would read it as no offset
    # at all and relocate it into the same wrong values.  What survives the
    # substitution is the offset, constant or symbolic.
    # TODO(#5872): carry the offset into the restickified buffer's read instead,
    # and the relocation serves these too.
    zeroed = dict.fromkeys(
        (s for s in dep.index.free_symbols if s in dep.ranges or is_indirect(s.name)),
        0,
    )
    if dep.index.xreplace(zeroed) != 0:
        return None
    sizes = [int(concretize_expr(v)) for v in in_host.size]
    strides = [int(concretize_expr(v)) for v in in_host.stride]
    by_stride = sorted(range(len(sizes)), key=lambda d: -strides[d])
    # Which host dim the stick is on is a property of stl, not of the host strides:
    # an input whose stick was already moved does not have it on its smallest-stride
    # dim.  Match it by stride as restickify_dense_stl_to_sparse does, skipping
    # size-1 dims, whose stride ties with the real stick dim's and would otherwise
    # win a sort by stride alone.  Handing _former_stick_dim_outermost the wrong
    # dim leaves the padding inside another dim, which is what it exists to prevent.
    stick_stride = stl.stride_map[-1]
    current_stick = next(
        (d for d in range(len(sizes)) if sizes[d] > 1 and strides[d] == stick_stride),
        None,
    )
    if current_stick is None:
        current_stick = next(
            (d for d in reversed(by_stride) if sizes[d] > 1), by_stride[-1]
        )
    candidates = [d for d in range(len(sizes)) if d != current_stick and sizes[d] > 1]
    for stick in sorted(candidates, key=lambda d: -sizes[d]):
        order = [d for d in by_stride if d != stick] + [stick]
        target = _former_stick_dim_outermost(
            SpyreTensorLayout(sizes, strides, in_host.dtype, order),
            sizes[current_stick],
            strides[current_stick],
        )
        if target is None:
            continue
        coords = try_device_coordinates(target, dep, indirect_sizes, op=op)
        if coords is None:
            continue
        if forbidden_stick_syms and forbidden_stick_syms & coords[-1].free_symbols:
            continue
        if _is_factorized_stick(coords, op):
            # The stick variable would also sit on an outer axis, so a matmul
            # backend sees two contraction dims and produces wrong output -- the
            # same rejection compute_restickify_needed makes for an input layout
            # it can read (factorized_layout_mismatch).  That check runs off the
            # input's own coordinates, which do not exist here (this path is only
            # reached when the input cannot serve the read at all), so the
            # relocated target is checked instead.
            continue
        return target
    return None


def _is_factorized_stick(coords: "list[sympy.Expr]", op: "Operation | None") -> bool:
    """Whether ``coords`` puts a matmul's stick variable on an outer axis as well.

    See ``is_factorized`` in ``compute_restickify_needed``: the backend reads that
    as two contraction dims. Only matmuls care, so a non-matmul op is never
    factorized by this test.
    """
    if op is None or not _is_matmul_op(op):
        return False
    stick_syms = coords[-1].free_symbols
    if not stick_syms:
        return False
    return sum(bool(c.free_symbols & stick_syms) for c in coords[:-1]) > 1


def _former_stick_dim_outermost(
    stl: SpyreTensorLayout, host_size: int, host_stride: int
) -> "SpyreTensorLayout | None":
    """``stl`` with the device dim of the former stick host dim moved outermost,
    or ``None`` when that dim is not in ``stl``.

    The restickify into ``stl`` pads that dim to whole sticks
    (``_pad_restickify_output``). Outermost, the padding sits at the end of the
    buffer; inside another dim it falls between that dim's slices, where a read
    that walks the two dims as one (a merge) picks it up as data.

    Not finding the dim fails closed. Returning ``stl`` unchanged would leave the
    padding wherever it happens to sit, which is the wrong-values case this
    helper exists to prevent, and it would do so silently; the caller skips the
    candidate instead and the read falls back to the sparse layout.
    """
    size, smap = list(stl.device_size), list(stl.stride_map)
    j = next(
        (
            k
            for k in range(len(size) - 1)
            if smap[k] == host_stride and size[k] == host_size
        ),
        None,
    )
    if j is None:
        return None
    if j == 0:
        return stl
    perm = [j] + [k for k in range(len(size)) if k != j]
    return SpyreTensorLayout(
        [size[k] for k in perm],
        [smap[k] for k in perm],
        stl.device_dtype,
        reorder_valid_elements(stl, perm),
        stl.element_arrangement,
    )


# --- The index operand of an indirect access ---------------------------------
#
# An index operand is an address, not a value: the access reads entry
# ``f(loop vars)`` and uses it to address the table. Its layout has limits of its
# own, unrelated to the output's layout, and every pass that places or moves an
# index asks the functions below rather than composing its own test:
# ``index_read`` (whether an access can read its index in a layout) and
# ``index_target`` / ``index_core_spread`` (the layout an index moves to).


def index_readers(ops: Iterable[Operation]) -> dict[str, list[Operation]]:
    """The ops that read each buffer as a gather or scatter index, by buffer name."""
    readers: dict[str, list[Operation]] = {}
    for op in ops:
        if isinstance(op, ComputedBuffer):
            for name in indirect_info_from_op(op).load.names:
                readers.setdefault(name, []).append(op)
    return readers


def index_stick_var(
    stl: SpyreTensorLayout, dep: MemoryDep, *, op: "Operation | None" = None
) -> "Symbol | None":
    """The loop variable that walks an index's entries inside a stick, if one does.

    One variable while the read takes several entries from each stick (a packed
    index), None once each entry has a stick of its own or the stick coordinate
    mixes variables. Work division counts such a variable in entries, and keeps
    a partial last stick on one core in a counted loop. Raises ``Unsupported``
    when the read is not addressable in ``stl``, as ``device_coordinates`` does.
    """
    stick = device_coordinates(stl, dep, None, op=op)[-1]
    if len(stick.free_symbols) != 1:
        return None
    return next(iter(stick.free_symbols))


@dataclass(frozen=True)
class IndexRead:
    """How an access reads its index in one layout."""

    coords: list[Expr]
    # Lane 0 of each stick: one entry per stick. Such a read sees the same
    # entries in every element arrangement, since a stagger keeps lane 0.
    per_stick: bool


def index_read(
    stl: SpyreTensorLayout,
    dep: MemoryDep,
    indirect_sizes: "dict[Symbol, int] | None" = None,
    *,
    op: "Operation | None" = None,
) -> "IndexRead | None":
    """How ``op`` reads its index ``dep`` in ``stl``, or None when it cannot.

    None when the read is not addressable in ``stl`` (``try_device_coordinates``).
    """
    coords = try_device_coordinates(stl, dep, indirect_sizes, op=op)
    if coords is None:
        return None
    return IndexRead(coords, coords[-1] == 0)


def index_target(
    in_host: FixedLayout,
    dep: MemoryDep,
    indirect_sizes: "dict[Symbol, int] | None" = None,
    *,
    op: "Operation | None" = None,
) -> "SpyreTensorLayout | None":
    """The layout an index moves to when its own cannot be read.

    One entry per stick over a single device dim: a gather reads such an index
    entry by entry along that dim. Only a host-contiguous index read as a
    linear walk of its loops fits one dim (a transposed view does not). None when
    no layout here serves the read.
    """
    if not in_host.is_contiguous():
        return None
    numel = math.prod(int(concretize_expr(size)) for size in in_host.size)
    target = sparse_stl_from_sizes_strides([numel], [1], in_host.dtype)
    read = index_read(target, dep, indirect_sizes, op=op)
    if read is None or not is_linear_walk(read.coords[1]):
        return None
    return target


def is_linear_walk(coord: Expr) -> bool:
    """Whether ``coord`` is a sum of non-negative integer multiples of loop variables."""
    syms = coord.free_symbols
    if not syms:
        return True
    if not coord.is_polynomial(*syms):
        return False
    poly = sympy.Poly(coord, *syms)
    return poly.total_degree() == 1 and all(
        c.is_Integer and c >= 0 for c in poly.coeffs()
    )


def index_core_spread(
    in_stl: SpyreTensorLayout,
    in_host: FixedLayout,
    dep: MemoryDep,
    op: Operation,
    cores: int,
) -> "SpyreTensorLayout | None":
    """One entry per stick for a short looped gather index, where that adds cores.

    Work division splits a gather's index-entry dim in whole index sticks, and a
    partial last stick not at all, while the value table's data dims never split.
    Outside a counted loop the entry dim divides by entries instead
    (``indirect_index_entry_syms``); inside one the per-trip index advance must stay
    stick-aligned, so a packed index of fewer sticks than cores caps the gather at
    that many cores, one for a one-stick index. Its output then cannot be divided
    either, so it cannot reside in LX and the loop fetches it from HBM every trip.
    Moving the index to one entry per stick (the other lanes padding the gather
    never reads) lets the entry dim split per entry, for the cost of moving a few
    sticks. The move joins the loop as a tiled member and runs once per trip.

    Only a packed 1-D int32 index of a static entry count, the gather's one
    index, computed in the loop body; None where the spread adds no core.
    """
    if not is_looped(op) or index_stick_var(in_stl, dep, op=op) is None:
        return None
    # A second index left packed would still cap the entry dim, and its layout
    # is not known while this one is planned.
    if len(indirect_info_from_op(op).load.names) != 1:
        return None
    if len(in_host.size) != 1 or in_host.dtype != torch.int32:
        return None
    size = sympy.sympify(in_host.size[0])
    if not size.is_number:
        return None
    entries = int(size)
    eps = in_stl.elems_per_stick()
    sticks = -(-entries // eps)
    if sticks >= cores:
        return None
    packed = 1 if entries % eps else sticks
    if _largest_divisor_within(entries, cores) <= packed:
        return None
    if not _index_made_each_trip(V.graph.get_buffer(dep.name), op, dep):
        return None
    return SpyreTensorLayout(
        [entries, eps], [1, 0], in_stl.device_dtype, {(0,): entries, (1,): 1}
    )


def _largest_divisor_within(extent: int, cores: int) -> int:
    """The most cores a dim of ``extent`` units splits over: the largest divisor of
    ``extent`` within ``cores``, as work division picks it."""
    return next(d for d in range(min(extent, cores), 0, -1) if extent % d == 0)


def _index_made_each_trip(index_buf, op: Operation, dep: MemoryDep) -> bool:
    """Whether a looped gather's index is computed in every loop of the gather and
    read where it is written, so its move joins the loop as a tiled member.

    Excludes a loop-invariant index (computed outside a loop the gather is in, or
    not at all) and a per-trip slice of a larger index table: for either, the move
    would run once per trip on a value that is the same, or addressed, every time,
    and joining it as a tiled member miscounts that. (A loop-invariant index's own
    restickify-padding clone also does not join the loop, issue #7036.) The
    advancing-read exclusion keeps
    ``TestForEachTileSubStickAdvanceE2E.test_substick_indirect_advance_is_refused``
    refused with its documented ``UnalignedStickSplit`` failure rather than an
    internal loop-structure error.
    """
    return shared_loop_depth(index_buf, op) == loop_depth(op) and not (
        read_advances_anywhere(op, dep)
    )


def sparse_target_for_unservable_read(
    stl: SpyreTensorLayout,
    in_host: FixedLayout,
    dep: MemoryDep,
    indirect_sizes: "dict[sympy.Symbol, int] | None" = None,
    *,
    op: "Operation | None" = None,
) -> "SpyreTensorLayout | None":
    """The sparse restickify target for ``in_host`` when it serves the read of
    ``dep`` that the dense ``stl`` cannot, else ``None``.

    A read whose device coordinates are unsupported on ``stl`` (for example the
    flatten of ``[8, 65]`` into ``[520]``, which splits a stick) may still be
    representable with the stick on a new size-1 dim.  The target keeps the dims
    of ``stl`` (``restickify_dense_stl_to_sparse``) and is returned only if it
    serves the read; otherwise the host-shape layout is tried.  Only a STANDARD
    input in a restickify format can be moved.
    """
    if (
        stl.device_dtype not in RESTICKIFY_SUPPORTED_DEVICE_DTYPES
        or stl.element_arrangement != ElementArrangement.STANDARD
        or is_sparse_stl(stl)
        or try_device_coordinates(stl, dep, indirect_sizes, op=op) is not None
    ):
        return None
    candidates = [
        restickify_dense_stl_to_sparse(stl, in_host),
        sparse_stl_from_host(in_host),
    ]
    for target in candidates:
        if (
            target is not None
            and try_device_coordinates(target, dep, indirect_sizes, op=op) is not None
        ):
            return target
    return None


def _without_scatter_rows(
    dep: MemoryDep, rows: "Sequence[sympy.Symbol] | Mapping[sympy.Symbol, Any]"
) -> MemoryDep:
    """``dep`` with a scatter's runtime-chosen row symbols ``rows`` set to 0.

    Restickify planning (optimize_restickify_locations) runs before
    reorder_nonstick_dims_mutation re-tiles a scatter destination whose
    indexed dim is its stick (one entry per stick). So where the scatter row
    lands on the destination's stick is not the planner's to judge: the
    re-tile moves it off the stick later. The planner compares the rest of the
    write's coordinates only, with each row at 0.

    This preserves the planner's earlier behavior when scatter sizes were
    None and coordinate computation skipped the row symbols implicitly.
    """
    zeros = {sym: sympy.S.Zero for sym in rows if sym in dep.index.free_symbols}
    if not zeros:
        return dep
    return dataclasses.replace(dep, index=sympy_subs(dep.index, zeros))


def compute_restickify_needed(
    in_stl: SpyreTensorLayout,
    in_host: FixedLayout,
    in_dep: MemoryDep,
    out_stl: SpyreTensorLayout,
    out_dep: MemoryDep,
    op: "ComputedBuffer | None" = None,
) -> "tuple[bool, SpyreTensorLayout | None]":
    """Determine whether a restickify is needed for one (in_stl, out_stl) pair.

    in_dep and out_dep may differ when the output buffer is accessed with a
    different index than the input (e.g. a transposed read).

    op: when provided, index-role deps (gather indices) are never stick-constrained
    and always return (False, None).

    Returns:
      (False, None)   — stick-compatible: no restickify needed
      (True, stl)     — restickify needed, stl is the target STL for the restickified input
      (True, None)    — restickify needed but infeasible

    """
    if op is not None and isinstance(op.data, Scatter):
        # The scatter rows are zeroed out of the write below, and no read
        # carries them, so they need no size; the markers name them.
        store = indirect_info_from_op(op).store
        ind_names, ind_sizes = store.names, None
        out_dep = _without_scatter_rows(out_dep, store.markers)
    else:
        load = indirect_info_from_op(op).load
        ind_names, ind_sizes = load.names, load.sizes
    if in_dep.name in ind_names:
        if index_read(in_stl, in_dep, ind_sizes, op=op) is not None:
            spread = index_core_spread(in_stl, in_host, in_dep, op, config.sencores)
            return (False, None) if spread is None else (True, spread)
        # An index the read cannot be served from (a flatten of a 2-D index whose
        # stick is on its outer dim) moves to a layout that can. The target needs
        # no pairing with the output, as an index never joins the output's stick.
        # It is planned as STANDARD for a staggered index too (a float16 topk's):
        # insert_ea_shuffle restores it before the restickify
        # (restickify_requires_STANDARD).
        target = index_target(in_host, in_dep, ind_sizes, op=op)
        if target is None:
            target = sparse_target_for_unservable_read(
                in_stl, in_host, in_dep, ind_sizes, op=op
            )
            if (
                target is not None
                and index_read(target, in_dep, ind_sizes, op=op) is None
            ):
                target = None
        return True, target
    idc = try_device_coordinates(in_stl, in_dep, ind_sizes, op=op)
    if idc is None:
        # A read the input cannot serve (flattening [8, 65] into [520] splits a
        # stick) may be served by the input's host shape in a sparse layout.
        # Both targets below are returned only for an output they can feed.
        # TODO(#5872): the end state is to offer them as candidates next to the
        # normal ones rather than deciding here, so a rule that wants a dense
        # output for this read can have one.  Today a pair this function rejects
        # is reported infeasible and the beam search drops that candidate.
        # Before the sparse layout, which costs elems_per_stick times the memory,
        # try a dense layout with the stick on a dim the read leaves alone.
        dense = dense_relocation_serves_read(
            in_stl,
            in_host,
            in_dep,
            ind_sizes,
            op=op,
            forbidden_stick_syms=non_stick_reduction_vars(
                reduction_type_of(op), in_dep, out_dep
            ),
        )
        if dense is not None:
            # Both layout rules carry on to _candidate_output_stls after a
            # relocation, so the output paired with this target need not have the
            # relocated stick.  A rule that relocated differently (it probes
            # without the indirect context this function has) also lands here,
            # and is rejected the same way.
            dense_idc = try_device_coordinates(dense, in_dep, ind_sizes, op=op)
            out_idc = try_device_coordinates(out_stl, out_dep, ind_sizes, op=op)
            if (
                dense_idc is not None
                and out_idc is not None
                and stick_compatible([dense_idc, out_idc], [dense, out_stl])
            ):
                return True, dense
        sparse = sparse_target_for_unservable_read(
            in_stl, in_host, in_dep, ind_sizes, op=op
        )
        if sparse is not None:
            # Returned unchecked, unlike the relocation above.  Running the same
            # stick_compatible check here was tried and reverted: it rejects the
            # sparse target for the yolo26 Detect head cat, which then fails with
            # a bare "Unexpected stick expression Mod(Mod(d1, 80), 64)" from
            # codegen instead of the padding pass's own message.  stick_compatible
            # does not model the pairing a sparse target is for.
            #
            # The gap this leaves, which #5872's end state closes rather than a
            # local fix: a rule that relocated reaches _candidate_output_stls and
            # can hand back a dense output, so when the relocation above is
            # rejected for that output the sparse target returned here is not the
            # sparse-output pairing the rules' early return produces.  Codegen
            # reports such a pair rather than the beam search discarding it.
            return True, sparse
        # The layouts has a stick expression the backend cannot
        # represent (e.g. floor(var/N) from a cross-stick access). Such a
        # candidate can never be a feasible restickify source/target.
        #
        # Return (True, None): the (needed=True, tgt=None) pair is the
        # "infeasible restickify" signal on this function's contract. The beam
        # search maps it to INF cost and discards the candidate — see
        # EdgeCostMap._compute_and_cache_cost in optimize_restickify.py. This is
        # preferable to aborting the whole pass when another candidate is valid.
        return True, None
    out_idc = try_device_coordinates(out_stl, out_dep, ind_sizes, op=op)
    if idc is None or out_idc is None:
        # Same as above
        return True, None
    assert idc, "device_coordinates returned empty list for input"
    assert out_idc, "device_coordinates returned empty list for output"
    # Input stick with an offset always needs restickify to remove the offset.
    in_sticks = stick_dims(in_stl)
    if in_sticks:
        in_stick_offset_free = all(
            is_stick_expr_offset_free(idc[d], in_stl.device_size[d]) for d in in_sticks
        )
    else:
        in_stick_offset_free = is_stick_expr_offset_free(
            idc[-1], in_stl.elems_per_stick()
        )
    # A factorized layout places the stick variable on outer axes as well as the
    # stick; the backend would see two contraction dimensions and produce wrong output.
    # Such a layout is not truly compatible with any target that has a clean stick,
    # so skip the stick_compatible short-circuit when the layouts differ.
    stick_axes = set(in_sticks) or {len(idc) - 1}
    stick_syms = set().union(*(idc[d].free_symbols for d in stick_axes))
    outer_axes_with_stick_var = [
        c
        for d, c in enumerate(idc)
        if d not in stick_axes and bool(c.free_symbols & stick_syms)
    ]
    is_factorized = (
        _is_matmul_op(op)
        and in_stl.element_arrangement == ElementArrangement.STANDARD
        and bool(stick_syms)
        and len(outer_axes_with_stick_var) > 1
    )
    # Geometry only: valid_elements does not change where the stick variable
    # lands, so a pair differing only in valid extents is not a mismatch.
    layouts_differ = not in_stl.equals_ignoring_valid_elements(out_stl)
    factorized_layout_mismatch = is_factorized and layouts_differ
    if (
        not factorized_layout_mismatch
        and in_stick_offset_free
        and stick_compatible([idc, out_idc], [in_stl, out_stl])
    ):
        return False, None

    # ReStickifyOpHBM supports the DL16 format (FP16/BF16 both map to
    # SEN169_FP16), IEEE_FP32, and the 32-bit integer formats (INT32/UINT32;
    # int64 is downcast to IEEE_INT32 on the device).
    # Do not advertise an edge as feasible when codegen cannot lower it: this
    # is especially important for fp32-upcast graphs, where a later IEEE_FP32
    # restick can otherwise tie with and displace the valid FP16 restick before
    # the conversion. This also deliberately precedes the factorized-layout
    # target below: a concrete target is not actionable for an unsupported input.
    if in_stl.device_dtype not in RESTICKIFY_SUPPORTED_DEVICE_DTYPES:
        return True, None
    # Reject inputs whose element_arrangement is not STANDARD for every dtype,
    # including fp16/bf16. compute_restickify_target_layout always builds its
    # target as SpyreTensorLayout(..., element_arrangement=STANDARD) (the default);
    # restickifying a staggered input (e.g. DL16_TO_FP32, FP32_TO_DL16) would
    # silently drop the stagger and produce wrong data after the conversion.
    if in_stl.element_arrangement != ElementArrangement.STANDARD:
        if (
            out_idc[-1] == sympy.S.Zero
            and op is not None
            and isinstance(op.data, Pointwise)
        ):
            # A copy that moves the stick onto a size-1 dim (the back-pad of a
            # topk whose k is bumped past a 1-D length). The stagger is not
            # dropped: insert_ea_shuffle shuffles the input back to STANDARD
            # first (restickify_requires_STANDARD), so the target is the one a
            # STANDARD input of the same shape gets, as for topk's own input
            # edge (EdgeCostMap._compute_and_cache_cost).
            return compute_restickify_needed(
                in_stl.with_element_arrangement(ElementArrangement.STANDARD),
                in_host,
                in_dep,
                out_stl,
                out_dep,
                op,
            )
        return True, None

    if factorized_layout_mismatch:
        # The input layout places the contraction variable on outer axes AND the
        # stick (factorized layout). The backend would see two contraction dims
        # even though the var is on the stick — stick_compatible would incorrectly
        # accept it. out_stl is the canonical collapsed target from
        # _find_existing_candidate/_rebuild_stl_for_matmul; FixedInOutNode.from_args
        # always passes [req_stl] as the target list, so the beam search only
        # queries this function with that canonical result.
        return True, out_stl
    ic = host_coordinates(in_host, in_dep, ind_sizes, op=op)
    # The target stick is the innermost stick dim's coordinate.
    out_sticks = stick_dims(out_stl)
    target_stick = out_idc[out_sticks[-1] if out_sticks else -1]

    if target_stick == sympy.S.Zero and in_stick_offset_free and _is_matmul_op(op):
        # The output stick is 0 (sparse) and the input is clean-dense.  For
        # matmul, y may legally arrive sparse when N=1 collapses the N symbol.
        # Build the sparse target from in_stl's device dimensions — not from host
        # dimensions, which may include size-1 dims (e.g. M=1) that cause
        # SpyreTensorLayout constructor 2 to produce an extra device dimension.
        # Rule: find the K-chunk dim (stride == elem_stride * stick_size), expand
        # it by stick_size, promote the element stride there, set stick to 0.
        stick_size = get_elem_in_stick(in_host.dtype)
        ds = list(in_stl.device_size)
        sm = list(in_stl.stride_map)
        elem_stride = sm[-1]
        k_chunk_dim = next(
            (i for i in range(len(sm) - 1) if sm[i] == elem_stride * stick_size),
            None,
        )
        if k_chunk_dim is not None:
            y_ds = list(ds)
            y_sm = list(sm)
            y_ds[k_chunk_dim] = ds[k_chunk_dim] * stick_size
            y_sm[k_chunk_dim] = elem_stride
            y_sm[-1] = 0
            stick_dim = len(ds) - 1
            y_ve: dict[tuple[int, ...], int] = {}
            for key, val in in_stl.valid_elements.items():
                if stick_dim in key:
                    # The stick's group.  After moving K onto the stick, the
                    # stick gets a count of 1; k_chunk_dim, if it shared this
                    # group, becomes independent with the original count.
                    if set(key) - {k_chunk_dim, stick_dim}:
                        raise Unsupported(
                            f"sparse-N=1 restickify with valid_elements group "
                            f"{key} spanning dims beyond k_chunk_dim "
                            f"{k_chunk_dim} and the stick"
                        )
                    if k_chunk_dim in key:
                        y_ve[(k_chunk_dim,)] = val
                    y_ve[(stick_dim,)] = 1
                else:
                    # Includes a standalone k_chunk_dim group: unchanged.
                    y_ve[key] = val
            return True, SpyreTensorLayout(y_ds, y_sm, in_stl.device_dtype, y_ve)
        assert False, (
            f"k_chunk_dim not found in sparse-N=1 restickify path: "
            f"stride_map={sm}, elem_stride={elem_stride}, stick_size={stick_size}"
        )

    if target_stick == sympy.S.Zero and not in_stick_offset_free:
        # No output dim carries the input's stick var, so compute_restickify_target_layout
        # would fail to match. Promote the reduction var to the stick dimension so the
        # restickify removes the offset.
        reduction_vars = in_dep.index.free_symbols - out_dep.index.free_symbols
        if reduction_vars:
            red_var = min(reduction_vars, key=str)
            target_stick = sympy.Mod(red_var, in_stl.elems_per_stick())

    sparse_target = None
    if is_sparse_stl(in_stl):
        # We want to test whether a sparse to dense conversion is possible.
        # But if there is a trailing 1 dim, the STL will create a sparse layout
        # defeating the test.
        n_dims = len(in_host.size)
        while n_dims > 1 and in_host.size[n_dims - 1] == 1:
            n_dims -= 1
        dense_in_host = FixedLayout(
            device=in_host.device,
            dtype=in_host.dtype,
            size=in_host.size[:n_dims],
            stride=in_host.stride[:n_dims],
            offset=in_host.offset,
            is_pinned=in_host.is_pinned,
        )
        # Here we test the dense_in_host instead of out_host because out_host might
        # have extra dimensions in which the input will be broadcasted into.
        expanded, expanded_stl = expand_sparse(in_stl, dense_in_host)
        if expanded:
            # expand_sparse keeps the stick on the input's own last host dim. When the
            # consumer reads another stick (a stick-dim gather written into a wider
            # stick at an offset, as in cat), restickify straight to that stick: a
            # second, stick-padded restickify would write at offset 0 and past it.
            expanded_idc = try_device_coordinates(
                expanded_stl, in_dep, ind_sizes, op=op
            )
            if expanded_idc is not None and stick_compatible(
                [expanded_idc, out_idc], [expanded_stl, out_stl]
            ):
                return True, expanded_stl
            sparse_target = expanded_stl

    # Local import avoids circular dependency (propagate_layouts imports pass_utils).
    from .propagate_layouts import PropArg  # noqa: PLC0415

    arg = PropArg(in_dep, in_host, [in_stl])
    target = compute_restickify_target_layout(
        in_stl, in_host, target_stick, ic, idc, arg=arg
    )
    return True, sparse_target if target is None else target


def compute_size1_restickify_target(
    in_stl: SpyreTensorLayout,
    in_host: FixedLayout,
    in_dep: MemoryDep,
    op: "ComputedBuffer | None" = None,
) -> "SpyreTensorLayout | None":
    """Target STL that moves in_stl's stick onto a dim of size 1.

    Used when the input's stick var must leave the stick (e.g. topk's
    reduction var) and no other dim can take it.
    """
    # Local import avoids circular dependency (propagate_layouts imports pass_utils).
    from .propagate_layouts import PropArg  # noqa: PLC0415

    ind_sizes = indirect_info_from_op(op).layout_side.sizes
    idc = try_device_coordinates(in_stl, in_dep, ind_sizes, op=op)
    if idc is None:
        return None
    ic = host_coordinates(in_host, in_dep, ind_sizes, op=op)
    arg = PropArg(in_dep, in_host, [in_stl])
    return compute_size1_restickify_layout(in_stl, in_host, ic, idc, arg=arg)


def copy_fx_custom_meta(src: "torch.fx.Node", dst: "torch.fx.Node") -> None:
    """Copy meta["custom"] from one FX node to another.

    Call this whenever a pass creates a new FX node replacing an existing one,
    so that custom metadata (including spyre hints) is not silently dropped.
    """
    if "custom" in src.meta:
        dst.meta["custom"] = src.meta["custom"]


def _repoint_direct_references(
    operations: list[Operation] | OpsView, old_buf: Buffer, new_buf: Buffer
) -> None:
    """Repoint any direct object reference to ``old_buf`` still held elsewhere.

    Reconstructing a ``ComputedBuffer`` (see ``replace_computed_buffer_body``,
    ``redirect_computed_buffer_reads``) swaps the new object into ``operations``
    and ``V.graph.name_to_buffer``, but three kinds of ops elsewhere in the
    graph may hold a *direct* object reference to the old buffer that is never
    re-resolved by name afterwards (unlike ordinary reads, which always go
    through ``V.graph.get_buffer(name)``):

    - A mutation op's ``MutationLayoutSHOULDREMOVE.target`` -- set once, at
      the mutation op's original lowering time. Left unpatched, that op keeps
      mutating the orphaned old object forever: its layout is never promoted
      past ``FixedLayout``, which later fails the
      ``isinstance(layout, FixedTiledLayout)`` assert in
      ``work_division._resolve_layout`` (see issue #3944/#3945).
    - A nested, not-yet-spliced ``ir.WhileLoop``'s own ``.carried_inputs``/
      ``.additional_inputs`` -- set once, at ``ir.WhileLoop.create`` time
      (see ``torch/_inductor/ir.py``), well before any splicing pass runs.
      For a NESTED ``for_each_tile``, the inner ``WhileLoop`` can sit inside
      the very ``operations`` list whose ops this function (via
      ``redirect_computed_buffer_reads``) is reconstructing during the
      OUTER while_loop's own splice -- so the inner loop's carry can go
      stale one splice before it is itself spliced, producing the same
      "stuck at FixedLayout" crash as the mutation-target case above.
    - An extern kernel's ``.inputs`` -- set once, when the kernel is lowered.
      An entry may itself be a list of inputs, which is searched too.
      A collective and its wait (``AllReduceKernel``, ``WaitKernel``) read
      their operand through ``inputs[0]``. Left unpatched they keep the old
      object, which never gets a device layout; LX output staging then copies
      its HBM drain from the new buffer and rejects it as not
      addressing-equivalent to the operand (spyre-inference#1942, where
      ``insert_bmm_padding`` rebuilt a matmul whose K is not stick-aligned).

    ``target``, a carry entry or an extern kernel input may be the bare
    buffer, or wrapped in one or more ``MutableBox``/``BaseView`` layers
    (``TensorBox(StorageBox(buf))``, ``ReinterpretView``, ...) -- both wrapper
    families expose the next layer as ``.data``, so a single attribute name
    reads both. Views are frozen dataclasses, so the link is written with
    ``object.__setattr__``.

    Only object references are repointed: names recorded elsewhere
    (``mutation_names``, ``alias_names``) are left alone. That is complete when
    ``new_buf`` replaces ``old_buf`` under the same name, as the rebuild helpers
    do. A caller that swaps in a buffer under another name must rename those
    itself (``while_loop_bridge._repoint_refs_to_buffer`` does, for top-level
    ops).
    """
    from torch._inductor import ir

    def _repoint_reference_chain(holder) -> None:
        if holder is old_buf:
            return  # caller already repoints the direct list/attr slot itself
        # Buffer/ComputedBuffer (a bare target) has no `.data`, so the walk
        # is guaranteed to terminate there without wrongly descending into
        # an already-bare buffer.
        while hasattr(holder, "data"):
            inner = holder.data
            if inner is old_buf:
                # A view (``ReinterpretView(data=buf)``) is frozen.
                object.__setattr__(holder, "data", new_buf)
                return
            holder = inner

    def _swap_input(inp):
        """``inp`` with ``old_buf`` replaced: a bare slot is swapped, a list of
        inputs (``InputsKernel.inputs`` may nest one) is rebuilt, and a wrapper
        chain has its link fixed in place."""
        if inp is old_buf:
            return new_buf
        if isinstance(inp, (list, tuple)):
            items = [_swap_input(item) for item in inp]
            if all(a is b for a, b in zip(items, inp)):
                return inp
            return type(inp)(items)
        _repoint_reference_chain(inp)
        return inp

    # all_ops descends into LoopNode bodies: a body can hold a mutation op, or
    # an extern kernel Spyre does not run itself (a no-op, or one on another
    # device), that references the old buffer.
    for candidate in all_ops(operations):
        layout = getattr(candidate, "layout", None)
        if isinstance(layout, MutationLayoutSHOULDREMOVE):
            target = layout.target
            if target is old_buf:
                layout.target = new_buf
            else:
                _repoint_reference_chain(target)

        if isinstance(candidate, ir.WhileLoop):
            for attr in ("carried_inputs", "additional_inputs"):
                nested_inputs = getattr(candidate, attr, None)
                if not nested_inputs:
                    continue
                for i, inp in enumerate(nested_inputs):
                    if inp is old_buf:
                        nested_inputs[i] = new_buf
                    else:
                        _repoint_reference_chain(inp)

        if isinstance(candidate, ir.InputsKernel) and candidate.inputs:
            swapped = [_swap_input(inp) for inp in candidate.inputs]
            if any(a is not b for a, b in zip(swapped, candidate.inputs)):
                candidate.inputs = swapped


def replace_computed_buffer_body(
    op: ComputedBuffer,
    new_data: Loops,
    operations: list[Operation] | OpsView,
    *,
    pass_name: str,
    reason: str | None = None,
) -> ComputedBuffer:
    """Replace the body (``data``) of a ``ComputedBuffer`` with ``new_data``.

    ``ComputedBuffer`` is a frozen dataclass, so its ``data`` field cannot be
    mutated in place.  This function constructs a new ``ComputedBuffer`` with
    the updated body and swaps it into ``operations``, copying all metadata
    fields that downstream passes depend on: the body's ``origins`` plus the
    buffer's ``operation_name``, ``origins``, ``origin_node``, and the
    ``_split_size`` / ``_original_*`` fields used by
    ``get_default_sizes_body``.  Preserving body origins is essential because
    ``dataclasses.replace(op.data, ...)`` constructs a fresh ``Loops`` whose
    ``init=False`` origins otherwise come from the ambient (usually empty)
    ``IRNode._current_origins``.  Layout propagation dispatches on those body
    origins, not the containing buffer's origins.  The ``get_default_sizes_body``
    cache is cleared on the new buffer so stale size results from the old body
    are not reused.  Also repoints any ``MutationLayoutSHOULDREMOVE.target``,
    nested ``ir.WhileLoop.carried_inputs``/``.additional_inputs`` or extern
    kernel ``.inputs`` elsewhere in ``operations`` that referenced the old
    object (see ``_repoint_direct_references``).

    Returns the replacement ComputedBuffer.
    """
    # A body replacement is a 1:1 rewrite.  Keep both any origins deliberately
    # attached to the replacement and the original body's origins.  Updating
    # the existing OrderedSet also works when new_data is op.data.
    old_data_origins = getattr(op.data, "origins", None)
    new_data_origins = getattr(new_data, "origins", None)
    if old_data_origins and new_data_origins is not None:
        new_data_origins.update(old_data_origins)

    # Always wrap the original inner_fn via WrapperHandler; never rebuild
    # index expressions from scratch (they go stale — see issue #2797).
    new_buf = ComputedBuffer(
        name=op.get_name(),
        layout=op.layout,
        data=new_data,
        _split_size=op._split_size,
        _original_inner_fn=op._original_inner_fn,
        _original_ranges=op._original_ranges,
        _original_reduction_ranges=op._original_reduction_ranges,
    )
    new_buf.operation_name = op.operation_name
    preserve_provenance(op, new_buf, pass_name=pass_name, reason=reason)
    copy_op_metadata(op, new_buf)
    ComputedBuffer.get_default_sizes_body.clear_cache(new_buf)
    _invalidate_body_caches(new_data)

    replace_op(operations, op, new_buf)
    _register_replacement(op, new_buf)
    _repoint_direct_references(operations, op, new_buf)
    return new_buf


def _invalidate_body_caches(data: Loops) -> None:
    """Drop caches on ``data`` that were computed from its previous ``inner_fn``.

    ``Loops.inner_fn_opcount`` (behind ``get_read_names`` / ``num_reads``) is
    cached on the data object, so after ``inner_fn`` is swapped it would keep
    reporting the buffers the *old* body read.  ``Loops`` is a frozen
    dataclass, so Inductor's own ``clear_cache`` (a plain ``delattr``) cannot
    remove the entry; mirror how ``cache_on_self`` stores it instead.
    """
    key = "__inner_fn_opcount_cache"
    if hasattr(data, key):
        object.__delattr__(data, key)


def _register_replacement(old: ComputedBuffer, new: ComputedBuffer) -> None:
    """Point the graph's name registries at ``new`` wherever they held ``old``.

    Passes that look an op up by name (``V.graph.get_buffer`` in the layout
    optimizer's commit step, ``name_to_op`` in scheduling) must see the object
    that lives in ``operations``; otherwise attributes they set (such as
    ``committed_stl``) land on the discarded instance.
    """
    graph = V.graph
    graph.name_to_buffer[new.get_name()] = new
    name_to_op = getattr(graph, "name_to_op", None)
    if name_to_op is not None:
        op_name = new.get_operation_name()
        if name_to_op.get(op_name) is old:
            name_to_op[op_name] = new


class NameSwapHandler(WrapperHandler):
    """Patch an inner_fn's ``load`` calls to read renamed buffers.

    Used after inserting a producer upstream (e.g. a restickify or an identity
    clone) that supersedes an existing input: the consumer's inner_fn still
    names the old buffer, so wrap it to remap each ``load(old_name, ...)`` to
    ``load(new_name, ...)``.

    This is the canonical WrapperHandler wrapping pattern for compiler passes:
    wrap, never rebuild index expressions from scratch (they go stale — see
    AGENTS.md "Compiler Pass Conventions" and issue #2797).
    """

    def __init__(
        self,
        inner,
        name_map: dict[str, str],
        index_shift: dict[str, sympy.Expr] | None = None,
    ):
        super().__init__(inner)
        self._name_map = name_map
        self._index_shift = index_shift or {}

    def load(self, name, index):
        shift = self._index_shift.get(name)
        if shift is not None:
            index = index - shift
        return super().load(self._name_map.get(name, name), index)


def redirect_computed_buffer_reads(
    op: ComputedBuffer,
    name_map: dict[str, str],
    operations: list[Operation] | OpsView,
    *,
    pass_name: str,
    reason: str | None = None,
    index_shift: dict[str, sympy.Expr] | None = None,
) -> ComputedBuffer:
    """Redirect ``op``'s reads through ``name_map`` and reconstruct the buffer.

    ``index_shift`` subtracts a constant from the loads of a renamed buffer.

    Wraps ``op.data.inner_fn`` with ``NameSwapHandler`` so every ``load`` of a
    remapped buffer resolves to its replacement, then reconstructs the frozen
    ``ComputedBuffer`` so the instance-keyed ``get_default_sizes_body`` cache is
    cleanly invalidated (the reconstruct is the reason both this helper and
    ``replace_computed_buffer_body`` rebuild rather than mutate in place). Also
    repoints any ``MutationLayoutSHOULDREMOVE.target``, nested
    ``ir.WhileLoop.carried_inputs``/``.additional_inputs`` or extern kernel
    ``.inputs`` elsewhere in ``operations`` that referenced the old object (see
    ``_repoint_direct_references``).

    Returns the replacement ComputedBuffer.
    """
    # Patch inner_fn once with the full name_map covering all remapped args.
    orig_inner = op.data.inner_fn

    def new_inner_fn(*args, _map=name_map, _orig_inner=orig_inner):
        with V.set_ops_handler(NameSwapHandler(V.ops, _map, index_shift)):
            return _orig_inner(*args)

    set_inner_fn(op.data, new_inner_fn)
    if isinstance(op.data, Scatter):
        orig_indexer = op.data.output_indexer

        def new_output_indexer(*args, _map=name_map, _orig_indexer=orig_indexer):
            with V.set_ops_handler(NameSwapHandler(V.ops, _map)):
                return _orig_indexer(*args)

        object.__setattr__(op.data, "output_indexer", new_output_indexer)
    _invalidate_body_caches(op.data)
    # The replacement below starts unmemoized, but op itself now reads through
    # the patched data; a caller still holding op must not see its old reads.
    invalidate_op_read_writes(op)

    # Reconstruct ComputedBuffer as a fresh object so the instance-keyed cache
    # on get_default_sizes_body can be cleanly invalidated below.
    new_buf = ComputedBuffer(
        name=op.get_name(),
        layout=op.layout,
        data=op.data,
        _split_size=op._split_size,
        _original_inner_fn=op._original_inner_fn,
        _original_ranges=op._original_ranges,
        _original_reduction_ranges=op._original_reduction_ranges,
    )
    new_buf.operation_name = op.operation_name
    preserve_provenance(op, new_buf, pass_name=pass_name, reason=reason)
    copy_op_metadata(op, new_buf, layout_state=True)

    replace_op(operations, op, new_buf)
    _register_replacement(op, new_buf)
    _repoint_direct_references(operations, op, new_buf)

    # Invalidate the sizes/body cache so it is recomputed on next access with
    # the patched inner_fn.
    ComputedBuffer.get_default_sizes_body.clear_cache(new_buf)
    return new_buf


def _fx_node_shape_and_stride(fx_node: torch.fx.Node) -> tuple[list[int], list[int]]:
    """Return the host shape and stride of the buffer ``fx_node`` lowers to.

    Prefers ``meta["val"]`` (set on every node Dynamo traced).  Nodes a compiler
    pass synthesised (e.g. ``spyre.restickify``) may carry no ``meta["val"]``,
    so fall back to the lowered ``TensorBox`` recorded in ``V.graph.env``.
    """
    val = fx_node.meta.get("val")
    if val is not None:
        return list(val.shape), list(val.stride())
    tb = V.graph.env.get(fx_node)
    if tb is None:
        raise RuntimeError(
            f"lower_pad_sequence: FX node {fx_node.name!r} has no meta['val'] "
            "and no lowered TensorBox in V.graph.env"
        )
    return (
        [concretize_expr(s) for s in tb.get_size()],
        [concretize_expr(s) for s in tb.get_stride()],
    )


def lower_pad_sequence(
    arg_fx_node: Optional[torch.fx.Node],
    padded_size: list[int],
    device: torch.device,
    dtype: torch.dtype,
    dim: int,
    insert_before: torch.fx.Node,
    orig_stl: SpyreTensorLayout | None = None,
    fill_value: float = 0.0,
    arg_buf: Optional[Buffer | ReinterpretView] = None,
    row_major: bool = False,
) -> tuple[Buffer, list[Operation]]:
    """Lower an IR-level pad sequence that extends a buffer along one dimension.

    Allocates a padded buffer of ``padded_size``, fills the pad region with
    ``fill_value``, then copies the original data into offset 0 along ``dim``.
    Only one dimension may differ between ``padded_size`` and the original shape.

    Uses torch.ops.aten.constant_pad_nd which lowers to a 4-op IR sequence:
      1. ComputedBuffer - output buffer allocation (FixedLayout)
      2. SpyreConstantFallback - fill constant (FixedLayout)
      3. ComputedBuffer - fill padding region (MutationLayoutSHOULDREMOVE)
      4. ComputedBuffer - copy input data (MutationLayoutSHOULDREMOVE)

    constant_pad_nd is called with align_to_stick=True to ensure the padding region
    is filled with stick-aligned offsets. This is required because the dim is
    ensured to be a stick dimension here.

    ``orig_stl`` is the ``SpyreTensorLayout`` of the unpadded buffer.  When given
    (post-stickification callers), it is used to derive the padded buffer's device
    layout, preserving the within-stick host dimension; ``RuntimeError`` is raised
    if that dimension cannot be determined.  When ``None`` (pre-stickification
    callers such as ``insert_bmm_padding``), the new ops keep their host
    ``FixedLayout`` and ``propagate_spyre_tensor_layouts`` assigns device layouts
    later, exactly as for a user-written ``F.pad``.

    ``arg_fx_node`` is None for a buffer with no FX-graph counterpart -- e.g. a
    coarse_tile copy buffer (see loop_tiling_lowering.py's _insert_copy_out), which is
    synthesized purely at the IR level after FX lowering completed.  In that
    case ``arg_buf`` (the buffer itself) must be given instead, and the pad is
    lowered by calling the constant_pad_nd lowering function directly against a
    manually-built TensorBox rather than splicing a new FX node -- mirroring
    insert_restickify.py's handling of the same kind of buffer.  Exactly one of
    ``arg_fx_node``/``arg_buf`` must be given.  Either way, the same buffer (as
    ``arg_buf``, or the buffer named by ``arg_fx_node``) is also used, when it is
    a ``ComputedBuffer``, to recover the within-stick host dim from coordinate
    identity via ``_stick_host_dim`` -- see the device-layout-construction
    section below.

    ``arg_buf`` may also be a ``ReinterpretView`` of a buffer, to pad that view
    rather than the whole buffer; the padded buffer then has the view's shape.
    ``insert_bmm_padding`` passes the part of y a matmul reads when y's buffer does
    not hold K as one whole dim, or when K is its innermost host dim.

    The padded buffer's host strides keep the source's stride order, unless
    ``row_major`` is set: the padded buffer is then row-major, so its last dim
    is the stick whatever the source's order.  ``insert_bmm_padding`` uses it
    to keep K off the stick.

    Deduplication of identical constants across multiple pad calls happens later
    at the IR level via dedup_and_promote_constants.

    Returns ``(padded_buf, new_ops)`` where ``padded_buf`` is the allocated buffer
    and ``new_ops`` is the list of new IR operations in topological order.
    """
    assert (arg_fx_node is None) != (arg_buf is None), (
        "lower_pad_sequence: exactly one of arg_fx_node/arg_buf must be given"
    )

    graph_lowering = V.graph
    fx_graph = graph_lowering.graph

    # Count operations before lowering so we can identify newly added ones.
    ops_before = len(graph_lowering.operations)

    if arg_fx_node is not None:
        original_shape, original_stride = _fx_node_shape_and_stride(arg_fx_node)
    else:
        assert arg_buf is not None
        original_shape = [concretize_expr(s) for s in arg_buf.get_size()]
        original_stride = [concretize_expr(s) for s in arg_buf.get_stride()]
    assert len(padded_size) == len(original_shape), (
        f"lower_pad_sequence: padded_size rank {len(padded_size)} != "
        f"original rank {len(original_shape)}"
    )
    padded_dims = [
        i for i in range(len(padded_size)) if padded_size[i] != original_shape[i]
    ]
    assert padded_dims == [dim], (
        f"lower_pad_sequence: expected exactly dim={dim} to be padded, "
        f"but padded_size={padded_size} differs from original={original_shape} at dims={padded_dims}"
    )
    original_size_dim: int = original_shape[dim]
    pad_extent = padded_size[dim] - original_size_dim
    assert pad_extent > 0, (
        f"lower_pad_sequence: pad_extent={pad_extent} for dim={dim}; "
        f"padded_size={padded_size}, original_size_dim={original_size_dim}"
    )

    # Build pad tuple for constant_pad_nd: (left, right) pairs in reverse dimension order
    # We're padding only one dimension, so most pairs are (0, 0)
    pad_tuple = []
    for i in range(len(original_shape) - 1, -1, -1):
        if i == dim:
            # Pad at the end of this dimension
            pad_tuple.extend([0, pad_extent])
        else:
            pad_tuple.extend([0, 0])

    # --- Compute the padded buffer's host stride up front. ---
    #
    # This must happen BEFORE lower_constant_pad_nd runs, not after: that
    # lowering internally slices its freshly-allocated output buffer via
    # ir.SliceView.create (once per fill_padding region, plus once for the
    # final input copy).  SliceView.create's fast path snapshots the
    # buffer's *current* layout.stride into a brand-new, independent
    # FixedLayout on the ReinterpretView it returns, with no back-reference
    # to the original buffer's .layout -- so patching padded_buf.layout
    # afterward cannot retroactively fix strides already baked into those
    # slices.  We therefore compute the correct stride first and pass it in
    # via output_stride, so lower_constant_pad_nd allocates the output
    # buffer with the right stride from the start (lowering.empty_strided),
    # before any slicing occurs.
    #
    # See the "Build the device layout" section below for why this
    # computation looks the way it does (phantom dims, within-stick dim
    # recovery, non-row-major source buffers).

    # Step 1 — strip phantom batch dims to get the core host shape.  Without an
    # orig_stl (pre-stickification callers) padded_size is the buffer's own
    # rank, so there is nothing to strip.
    if orig_stl is not None:
        orig_host_ndim = len(list(orig_stl.stride_map)) - 1
        n_phantom = len(padded_size) - orig_host_ndim
    else:
        n_phantom = 0
    padded_core = padded_size[n_phantom:]

    # Step 5 — compute strides for the padded core shape, preserving the
    # *relative* dim ordering (fastest- to slowest-varying) of the source
    # buffer's own host strides.  original_core's storage need not be
    # row-major -- a coarse-tile read-copy buffer can be transposed/
    # column-major (e.g. shape [N, K] with stride [1, N], N contiguous) -- so
    # a fixed row-major assumption over padded_core's given index order
    # silently produces a layout with the wrong contiguous dim whenever
    # source_buf isn't row-major.  Rank dims by their original host stride
    # (ascending: smallest stride = fastest-varying = innermost) and assign
    # padded strides in that same relative order, using padded_core's sizes.
    # These are host strides, not device strides; SpyreTensorLayout derives
    # the device layout (sticks, rows, …) from the host shape + dim_order.
    #
    # A broadcast dim (stride 0, size > 1 -- e.g. a coarse-tile read-copy
    # buffer expanded across a tiled dim) has no real address contribution
    # and must stay stride 0 in the padded output.  Ranking it by raw stride
    # value would put it first (0 sorts as the smallest/fastest-varying),
    # handing it a real nonzero stride and shifting every genuine dim's
    # stride outward -- corrupting the padded buffer's addressing for a
    # dimension that was never supposed to carry one.  Exclude broadcast
    # dims from the ranking entirely and leave their padded stride at 0.
    original_stride_core = original_stride[n_phantom:]
    real_dims = [
        i
        for i in range(len(padded_core))
        if not (original_stride_core[i] == 0 and padded_core[i] > 1)
    ]
    # ``row_major`` lays the padded buffer out row-major instead, so its
    # stick is the last dim whatever the source's stride order.
    order_fastest_first = (
        real_dims[::-1]
        if row_major
        else sorted(real_dims, key=lambda i: original_stride_core[i])
    )
    core_stride = [0] * len(padded_core)
    running = 1
    for i in order_fastest_first:
        core_stride[i] = running
        running *= padded_core[i]

    # The device layout can only be derived when the caller knows the
    # unpadded buffer's STL; pre-stickification callers leave it to
    # propagate_spyre_tensor_layouts.
    padded_stl: Optional[SpyreTensorLayout] = None
    if orig_stl is not None:
        # Step 2 — identify the within-stick host dim (in core-shape space).
        #
        # Prefer coordinate-identity recovery (_stick_host_dim, same mechanism
        # coarse_tile.py's other _resize_device_layout call sites use): the source
        # buffer's own write-dep unambiguously names its stick host dim, even when
        # two host dims share a size.  This works whenever the source buffer is a
        # ComputedBuffer with its own write-dep -- true both for graph inputs read
        # through an earlier op's output and for coarse-tile read-copy buffers,
        # which is exactly the case that has no FX node at all.
        #
        # Fall back to matching orig_stl.stride_map[-1] (the within-stick element
        # stride, always 1 for contiguous layouts) against the source buffer's own
        # host strides -- e.g. for a graph-input Buffer with no write-dep to walk.
        if arg_buf is not None:
            source_buf = arg_buf
        else:
            assert arg_fx_node is not None
            # arg_fx_node.name is the FX node's own identifier, not necessarily
            # the lowered buffer's name (see _find_arg_fx_node's docstring: a
            # single buffer can be reached through multiple FX nodes presenting
            # it at different sizes, e.g. mm_to_bmm_pass's unsqueeze/reshape, or
            # conv2d's im2col unfold node).  Recover the buffer via the node's
            # own TensorBox in graph_lowering.env instead of re-deriving a name.
            arg_tb = graph_lowering.env[arg_fx_node]
            assert isinstance(arg_tb, TensorBox)
            source_buf = arg_tb.data.data
        # Both recovery mechanisms below resolve an index in "view space" (source_
        # buf's own raw dims, i.e. original_shape's space, which may include
        # phantom leading dims) -- translate to core space once at the end by
        # subtracting n_phantom, mirroring Step 1's stripping of padded_size.
        within_stick_dim_view: Optional[int] = None
        if isinstance(source_buf, ComputedBuffer):
            from .wsr.coarse_tile import _stick_host_dim

            within_stick_dim_view = _stick_host_dim(source_buf, orig_stl)

        if within_stick_dim_view is None:
            sm_last = int(list(orig_stl.stride_map)[-1])
            orig_host_stride = original_stride
            within_stick_dim_view = next(
                (i for i, s in enumerate(orig_host_stride) if int(s) == sm_last), None
            )
            if within_stick_dim_view is None:
                if arg_fx_node is not None:
                    buf_name = arg_fx_node.name
                else:
                    assert arg_buf is not None
                    buf_name = arg_buf.get_name()
                raise RuntimeError(
                    f"lower_pad_sequence: cannot determine within-stick host "
                    f"dimension for buffer {buf_name!r}: neither coordinate "
                    f"identity nor orig_stl.stride_map[-1]={sm_last} (in view "
                    f"strides {orig_host_stride}) resolved it.  "
                    f"orig_stl={list(orig_stl.device_size)} "
                    f"stride_map={list(orig_stl.stride_map)}, padded_size={padded_size}"
                )

        # Translate the within-stick dim index from view space to core space
        # (subtract the number of phantom dims stripped in Step 1).
        within_stick_dim_core = within_stick_dim_view - n_phantom

        # Step 4 — build dim_order for SpyreTensorLayout: all non-stick dims in their
        # natural order, followed by the within-stick dim last.  This tells the STL
        # constructor which host dim maps to the innermost device (within-stick) axis.
        dim_order_core = [
            i for i in range(len(padded_core)) if i != within_stick_dim_core
        ] + [within_stick_dim_core]

        padded_stl = SpyreTensorLayout(padded_core, core_stride, dtype, dim_order_core)

    # Phantom leading batch dims (size 1) never contribute to addressing, so
    # any stride value works for them; use row-major defaults for these
    # positions to match SpyreTensorLayout's own convention.
    phantom_stride = [1] * n_phantom
    running = 1
    for i in range(n_phantom - 1, -1, -1):
        phantom_stride[i] = running
        running *= padded_size[i]
    padded_stride = phantom_stride + core_stride

    if arg_fx_node is not None:
        with fx_graph.inserting_before(insert_before):
            # Single constant_pad_nd call (lowers to 4 IR operations)
            pad_fx = fx_graph.create_node(
                "call_function",
                torch.ops.aten.constant_pad_nd.default,
                args=(arg_fx_node, pad_tuple, fill_value),
                kwargs={"align_to_stick": True, "output_stride": padded_stride},
            )
            pad_fx.meta["val"] = torch.empty(padded_size, dtype=dtype, device=device)

        # Lower the constant_pad_nd node, assigning FixedTiledLayouts immediately.
        # propagate_spyre_tensor_layouts already ran, so the new op keep FlexibleLayout
        # unless we assign here.
        pad_tb = graph_lowering.run_node(pad_fx)
        graph_lowering.env[pad_fx] = pad_tb
    else:
        # arg_buf has no FX node: call the constant_pad_nd lowering directly
        # against a manually-built TensorBox, as insert_restickify.py does for
        # this same kind of FX-node-free buffer.  pad_fx is a synthetic node
        # with no args, created only so origins/env bookkeeping below has
        # something to key off of -- it is never spliced into the FX graph as
        # an actual operand.
        from .lowering import lower_constant_pad_nd

        arg_tb = TensorBox(
            arg_buf if isinstance(arg_buf, ReinterpretView) else StorageBox(arg_buf)
        )
        with fx_graph.inserting_before(insert_before):
            pad_fx = fx_graph.create_node(
                "call_function",
                torch.ops.aten.constant_pad_nd.default,
                args=(),
            )
        with (
            IRNode.current_origins(OrderedSet([pad_fx])),
            V.set_current_node(pad_fx),
            graph_lowering.set_current_node(pad_fx),
        ):
            pad_tb = lower_constant_pad_nd(
                arg_tb,
                pad_tuple,
                fill_value,
                align_to_stick=True,
                output_stride=padded_stride,
            )
        graph_lowering.env[pad_fx] = pad_tb
    padded_buf = pad_tb.data.data  # TensorBox -> StorageBox -> Buffer

    # Collect all newly added operations (appended at the end of graph.operations).
    new_ops = graph_lowering.operations[ops_before:]

    assert new_ops[0] == padded_buf

    # LX planning (scratchpad.py) accesses op.origin_node directly on the
    # ComputedBuffer, so we set it here explicitly.
    object.__setattr__(padded_buf, "origin_node", pad_fx)

    # Verify structure: constant_pad_nd lowers to 4 operations
    #   op0: ComputedBuffer - output buffer allocation (FixedLayout)
    #   op1: SpyreConstantFallback - fill constant (FixedLayout)
    #   op2: ComputedBuffer - fill padding region (MutationLayoutSHOULDREMOVE)
    #   op3: ComputedBuffer - copy input data (MutationLayoutSHOULDREMOVE)
    assert (
        len(new_ops) == 4
        and isinstance(new_ops[0], ComputedBuffer)
        and isinstance(new_ops[0].get_layout(), FixedLayout)
        and isinstance(new_ops[1], SpyreConstantFallback)
        and isinstance(new_ops[1].get_layout(), FixedLayout)
        and isinstance(new_ops[2], ComputedBuffer)
        and isinstance(new_ops[2].get_layout(), MutationLayoutSHOULDREMOVE)
        and isinstance(new_ops[3], ComputedBuffer)
        and isinstance(new_ops[3].get_layout(), MutationLayoutSHOULDREMOVE)
    )

    if orig_stl is None:
        # Pre-stickification: leave host FixedLayouts in place for
        # propagate_spyre_tensor_layouts to convert.  The padded buffer's host
        # stride already preserves the source's dim order (computed above), so
        # propagation sees the same contiguity the unpadded buffer had.
        return padded_buf, new_ops

    assert padded_stl is not None
    # --- Attach the device layout (SpyreTensorLayout) to the padded buffer. ---
    #
    # padded_stl/padded_stride were already computed above (before the
    # lower_constant_pad_nd/FX-splice call, per the note there) and used to
    # allocate padded_buf.layout with the correct stride from the start.
    # We still need to replace that layout with a FixedTiledLayout carrying
    # padded_stl as its device_layout -- lowering.empty_strided has no notion
    # of SpyreTensorLayout, so this attachment step still has to happen here.
    host_layout = padded_buf.layout
    padded_buf.layout = FixedTiledLayout(
        host_layout.device,
        host_layout.dtype,
        host_layout.size,
        padded_stride,
        padded_stl,
    )

    # propagate_spyre_tensor_layouts already ran before this pass, so any op
    # lowered here keeps FlexibleLayout unless we assign a FixedTiledLayout
    # immediately. The constant buffer (new_ops[1]) is a scalar tensor (size=[]).
    const_buf = new_ops[1]
    const_layout = const_buf.get_layout()
    const_stl = SpyreTensorLayout(const_layout.size, const_layout.dtype)
    const_buf.layout = FixedTiledLayout(
        const_layout.device,
        const_layout.dtype,
        const_layout.size,
        const_layout.stride,
        const_stl,
    )

    # Mutation ops are intentionally left untouched

    assert (
        len(new_ops) == 4
        and isinstance(new_ops[0].get_layout(), FixedTiledLayout)
        and isinstance(new_ops[1].get_layout(), FixedTiledLayout)
        and isinstance(new_ops[2].get_layout(), MutationLayoutSHOULDREMOVE)
        and isinstance(new_ops[3].get_layout(), MutationLayoutSHOULDREMOVE)
    )

    return padded_buf, list(new_ops)


def per_core_views_equal(left: PerCoreView | None, right: PerCoreView | None) -> bool:
    """None-aware physical-partition comparison."""

    if left is None or right is None:
        return left is right
    return left.same_partition(right)


def _is_matmul_op(op: Operation) -> bool:
    return (
        isinstance(op, ComputedBuffer)
        and isinstance(op.data, Reduction)
        and op.data.reduction_type in MATMUL_REDUCTION_OPS
    )


def is_k_fast_reduction(reduction_type: str) -> bool:
    """Whether a split reduction of this type gets the K-fast core order.

    The planner (``_is_k_fast_op``) and codegen (``_finalize_core_mapping``) must
    both decide through this, or their core maps disagree, so add new op types
    here. Kernel provenance (``_is_canonical_core_mapping``) stays matmul-only, to
    keep the bundle identities older codegen produced.
    """
    return (
        reduction_type in MATMUL_REDUCTION_OPS
        or (config.k_fast_plain_reductions and reduction_type in K_FAST_REDUCTION_OPS)
        or (config.k_fast_conv2d and reduction_type == CONV2D_FWD_OP)
        or (config.k_fast_topk and reduction_type in K_FAST_TOPK_OPS)
    )


def _is_k_fast_op(op: Operation) -> bool:
    if not isinstance(op, ComputedBuffer) or not isinstance(op.data, Reduction):
        return False
    return is_k_fast_reduction(op.data.reduction_type)


def _k_fast_indexed(op: Operation) -> Optional[frozenset[sympy.Symbol]]:
    """Loops that ``split_reduction_dim`` skips to find ``op``'s K-fast loop.

    topk splits k, which no input indexes, so these are the loops its inputs
    index. For the other ops they are the loops the output indexes. None if
    ``op`` gets no K-fast order. Codegen (``spyre_kernel._finalize_core_mapping``)
    uses the same rule.
    """
    if not _is_k_fast_op(op):
        return None
    read_writes = op_read_writes(op)
    if op.data.reduction_type in TOPK_OPS:
        reads = [read for read in read_writes.reads if isinstance(read, MemoryDep)]
        return frozenset().union(*(read.index.free_symbols for read in reads))
    return frozenset(next(iter(read_writes.writes)).index.free_symbols)


def _k_fast_dim(
    op: Operation, splits: dict[sympy.Symbol, int]
) -> Optional[sympy.Symbol]:
    """The loop whose slices K-fast puts on adjacent cores, if ``op`` has one."""
    indexed = _k_fast_indexed(op)
    return None if indexed is None else split_reduction_dim(splits, indexed)


def is_topk(op: Operation) -> bool:
    """Return True iff ``op`` is a ``ComputedBuffer`` computing a topk reduction."""
    return (
        isinstance(op, ComputedBuffer)
        and isinstance(op.data, Reduction)
        and op.data.reduction_type in TOPK_OPS
    )


def is_scan(op: Operation) -> bool:
    """Return True iff ``op`` is a ``ComputedBuffer`` computing an ``ir.Scan``."""
    return isinstance(op, ComputedBuffer) and isinstance(op.data, Scan)


def scan_inner_fns(data: Scan, inner_fn: Any) -> tuple[Any, ...]:
    """The ``inner_fns`` of ``data`` once its ``inner_fn`` is replaced by ``inner_fn``.

    ``Scan.store_reduction`` loads through ``inner_fns``, not ``inner_fn``, so a
    pass that wraps ``inner_fn`` must re-point ``inner_fns`` too. ``Scan.create``
    makes the two the same loader for a single-output scan, which is all Spyre
    lowers; a scan with one loader per output is rejected.
    """
    if len(data.inner_fns) != 1:
        raise Unsupported(f"scan with {len(data.inner_fns)} inputs")
    return (inner_fn,)


def inner_fn_fields(data: Any, inner_fn: Any) -> dict[str, Any]:
    """The loader fields of ``data`` once its ``inner_fn`` becomes ``inner_fn``.

    ``{"inner_fn": inner_fn}`` for a Pointwise or Reduction. A ``Scan`` also
    loads through ``inner_fns``, so it gets that too. Raises ``Unsupported``
    before anything is changed if the scan cannot be rewritten. Use this to
    build a replacement node; ``set_inner_fn`` rewrites a node in place.
    """
    fields: dict[str, Any] = {"inner_fn": inner_fn}
    if isinstance(data, Scan):
        fields["inner_fns"] = scan_inner_fns(data, inner_fn)
    return fields


def set_inner_fn(data: Any, inner_fn: Any) -> None:
    """Replace ``data.inner_fn`` in place, keeping a ``Scan``'s ``inner_fns`` in step.

    Every pass that wraps a loader must go through this (or ``inner_fn_fields``)
    rather than assigning ``inner_fn`` directly: a ``Scan`` that keeps a stale
    ``inner_fns`` still loads the old buffers and silently computes the wrong thing.
    All fields are validated before the first is assigned.
    """
    for name, value in inner_fn_fields(data, inner_fn).items():
        object.__setattr__(data, name, value)


def scan_axis(op: ComputedBuffer) -> int:
    """Output dim a ``Scan`` runs along, from the node's own ``reindex``.

    ``ir.Scan`` keeps no axis field: ``Scan.create`` folds it into ``reindex``,
    the map from the (pointwise, scan) loop groups to the output-ordered index
    given to ``inner_fn``. Running it on sentinel objects shows where the scan
    entry lands, by identity. No symbol, name or numbering convention is used.
    """
    data = op.data
    if not isinstance(data, Scan):
        raise Unsupported(f"{op.get_name()} is not a scan")
    if len(data.scan_ranges) != 1:
        raise Unsupported(
            f"{op.get_name()}: scan with {len(data.scan_ranges)} scan dims"
        )
    scan = object()
    full = list(data.reindex([object() for _ in data.ranges], [scan]))
    hits = [i for i, entry in enumerate(full) if entry is scan]
    if len(hits) != 1:
        raise Unsupported(
            f"{op.get_name()}: scan reindex does not place the scan index exactly once"
        )
    return hits[0]


def _scan_write_coordinates(
    op: ComputedBuffer,
    rw: "ReadWrites | None",
    layout: "FixedLayout | None" = None,
) -> tuple[MemoryDep, list[sympy.Expr]]:
    """The write dep of ``op`` and its host-space coordinate per output dim."""
    write = next(iter((rw if rw is not None else op_read_writes(op)).writes))
    return write, host_coordinates(layout or op.get_layout(), write, None)


def _loop_axes(
    op: ComputedBuffer, write: MemoryDep, coords: list[sympy.Expr]
) -> dict[sympy.Symbol, int]:
    """Output dim of each write loop; a loop in two dims (merged/split) raises."""
    axes: dict[sympy.Symbol, int] = {}
    for dim, coord in enumerate(coords):
        for sym in coord.free_symbols:
            if sym not in write.ranges:
                continue
            if sym in axes:
                raise Unsupported(
                    f"{op.get_name()}: write loop {sym} is in host dims "
                    f"{axes[sym]} and {dim} (coordinates {coords})"
                )
            axes[sym] = dim
    return axes


def scan_var_from_coordinates(
    op: ComputedBuffer,
    write: MemoryDep,
    coords: list[sympy.Expr],
    axis: int | None = None,
) -> sympy.Symbol:
    """The write loop of the dim ``op`` scans, from the host coordinates of ``write``.

    Read off ``host_coordinates``, which layout propagation, padding and
    restickify already use to answer "which loop makes up each host dim". No loop
    order, symbol name or numbering is involved. For a caller that already holds
    the output layout and write dep it is working with (layout propagation does,
    and for a mutated output they are not ``op``'s own), so the symbol is in the
    namespace of that dep. ``scan_axis`` gives the output dim and ``coords`` gives
    that dim's loop. The scan dim is never tiled or split, so its coordinate must
    be exactly one loop symbol, used by no other dim. ``axis`` is
    ``scan_axis(op)`` when the caller has it.
    """
    if axis is None:
        axis = scan_axis(op)
    sym = coords[axis]
    if sym not in write.ranges:
        raise Unsupported(
            f"{op.get_name()}: host coordinate {sym} of scan dim {axis} is not a "
            f"single write loop (coordinates {coords})"
        )
    _loop_axes(op, write, coords)  # rejects a loop shared by two dims
    return sym


def find_scan_var(
    op: ComputedBuffer,
    rw: "ReadWrites | None" = None,
    layout: "FixedLayout | None" = None,
) -> sympy.Symbol:
    """Iteration symbol of the dim a ``Scan`` scans, in the namespace of ``rw``.

    The analogue of ``find_reduction_var`` for a scan, on ``op``'s own layout
    unless ``layout`` is given.
    """
    axis = scan_axis(op)  # validates ``op`` is a single-dim scan first
    write, coords = _scan_write_coordinates(op, rw, layout)
    return scan_var_from_coordinates(op, write, coords, axis)


def is_index_masking_op(op: Operation) -> bool:
    """Return True iff ``op`` is a keep_by_index or mask_by_index reduction."""
    return (
        isinstance(op, ComputedBuffer)
        and isinstance(op.data, Reduction)
        and op.data.reduction_type in INDEX_MASKING_OPS
    )


def read_with_max_reduction_overlap(
    reads: Any,
    reduction_vars: set[sympy.Symbol],
) -> Optional[sympy.Expr]:
    """Return the non-indirect read index with the most reduction-var coefficients.

    For keep_by_index, the indices tensor carries the k (reduction) dimension
    while the values tensor doesn't, so the read that should drive
    ``splits_by_index_coeff`` / ``apply_splits_from_index_coeff`` isn't
    necessarily the first non-indirect read. Instead, pick whichever
    non-indirect read's index has nonzero coefficients on the most
    ``reduction_vars`` symbols. Returns None if no read has any overlap.
    """
    best_read = None
    best_count = 0
    for d in reads:
        if isinstance(d, MemoryDep) and not d.is_indirect():
            red_count = sum(
                1 for red_var in reduction_vars if d.index.coeff(red_var) != 0
            )
            if red_count > best_count:
                best_count = red_count
                best_read = d.index
    return best_read


@dataclass(frozen=True)
class _ViewPrep:
    """Candidate-invariant precompute shared across every core-division
    candidate of one ``(op, dep, buf_name)``.

    Everything here depends only on the op, its dep, and the target buffer, not
    on a candidate's splits or owners. ``_prepare_per_core_view`` computes it
    once and ``_per_core_view_from_prep`` reuses it per candidate, hoisting the
    sympy-heavy op-level work out of the per-candidate loop.
    """

    iter_space: dict
    write_index: "sympy.Expr"
    # concretize_expr(dep.index.coeff(sym)) over the *full* iteration space, so
    # the per-candidate path does a dict lookup instead of a sympy .coeff() call.
    dep_coeff: dict
    # The target dependency projected into the buffer's physical device
    # coordinates.  A single physical axis can contain multiple logical loop
    # symbols after a reshape; their relative host strides determine whether a
    # split owns one contiguous slice or several interleaved slices.
    dep_device_coordinates: tuple["sympy.Expr", ...]
    device_size: Any
    stride_map: Any
    elems_per_stick: int
    device_stride_to_dim: dict
    stick_host_stride: Optional[int]
    num_stick_dim: Optional[int]
    num_stick: int
    num_stick_stride: int
    # _k_fast_indexed(op): None unless the op gets the K-fast order.
    k_fast_indexed: Optional[frozenset[sympy.Symbol]]
    # Finished views of this ``(op, dep, buf_name)``, keyed by candidate (see
    # ``_per_core_view_from_prep``). Every prep gets its own dict.
    view_cache: dict = field(default_factory=dict, compare=False, repr=False)
    # ``direct_axis_ownership_failure`` results, keyed by ``(sym, dev_dim,
    # extent, sym's split, physical split)``: with the prep fixed, those
    # determine every argument, and candidates that share them repeat the
    # same proof.
    ownership_proofs: dict = field(default_factory=dict, compare=False, repr=False)


def _prepare_per_core_view(
    op: Operation,
    dep: MemoryDep,
    buf_name: str,
) -> Optional[_ViewPrep]:
    """Compute the candidate-invariant pieces of a per-core view once.

    Returns ``None`` when ``buf_name``'s layout is not a ``FixedTiledLayout`` --
    the view is then unrepresentable for *every* candidate, so callers map
    ``None`` to the unrepresentable result without entering the per-candidate
    path.

    The inputs come from the pre-scheduler operation. Post-scheduler ownership
    is validated by projecting the committed physical view through the final
    access; this builder no longer has a second scheduler-derived mode.
    """
    # The op-level write index bridges stride-keyed split counts back to
    # operation symbols, independently of the target buffer's access.
    rw = op_read_writes(op)
    write_index = next(iter(rw.writes)).index
    iter_space = iteration_space_from_op(op)

    buf_op = V.graph.get_buffer(buf_name)
    buf_layout = buf_op.layout
    if not isinstance(buf_layout, FixedTiledLayout):
        return None

    if is_topk(op):
        return None

    dev_layout = buf_layout.device_layout
    device_size = dev_layout.device_size
    stride_map = dev_layout.stride_map
    elems_per_stick = dev_layout.device_dtype.elems_per_stick()

    # Device-dim placement maps -- depend only on the buffer layout.
    device_stride_to_dim: dict[int, int] = {}
    for i, s in enumerate(stride_map):
        if s <= 0:
            continue
        prev = device_stride_to_dim.get(s)
        if prev is None or device_size[i] != 1:
            device_stride_to_dim[s] = i

    stick_host_stride, num_stick_dim, num_stick, num_stick_stride = None, None, 0, 0
    if stride_map[-1] > 0:
        stick_host_stride = stride_map[-1]
        num_stick_dim = device_stride_to_dim.get(stick_host_stride * elems_per_stick)
        if num_stick_dim is not None:
            num_stick = device_size[num_stick_dim]
            num_stick_stride = stride_map[num_stick_dim]

    # Per-symbol host stride on this buffer, over the full iteration space.
    # ``apply_splits_from_index_coeff`` returns a dict keyed by exactly the
    # iteration-space symbols, so precomputing the coeff for every iter symbol
    # covers every symbol the per-candidate path can ask for.
    dep_coeff = {sym: concretize_expr(dep.index.coeff(sym)) for sym in iter_space}
    coordinates = try_device_coordinates(dev_layout, dep, None)
    if coordinates is None:
        return None
    dep_device_coordinates = tuple(coordinates)

    return _ViewPrep(
        iter_space=iter_space,
        write_index=write_index,
        dep_coeff=dep_coeff,
        dep_device_coordinates=dep_device_coordinates,
        device_size=device_size,
        stride_map=stride_map,
        elems_per_stick=elems_per_stick,
        device_stride_to_dim=device_stride_to_dim,
        stick_host_stride=stick_host_stride,
        num_stick_dim=num_stick_dim,
        num_stick=num_stick,
        num_stick_stride=num_stick_stride,
        k_fast_indexed=_k_fast_indexed(op),
    )


def _per_core_view_from_prep(
    prep: Optional[_ViewPrep],
    splits: dict[sympy.Symbol, int],
    reduction_splits: Optional[dict[sympy.Symbol, int]] = None,
    *,
    ownership: TensorWorkDivision | None = None,
) -> tuple[PerCoreView, bool, bool]:
    """Evaluate a view from complete symbol-keyed ownership or candidate splits.

    Views from candidate splits are memoized on ``prep``: the same producer and
    consumer candidates are viewed once per residency edge they take part in.
    The result depends only on ``prep``, the splits, whether any reduction axis
    is split, and the two config flags read below, and it is immutable.
    """
    has_partial_reduction = any(n > 1 for n in (reduction_splits or {}).values())
    if ownership is not None or prep is None:
        return _per_core_view_from_prep_uncached(
            prep, splits, has_partial_reduction, ownership=ownership
        )
    key = (
        frozenset(splits.items()),
        has_partial_reduction,
        config.lx_planner_relayout,
        config.lx_extended_ownership,
    )
    result = prep.view_cache.get(key)
    if result is None:
        result = _per_core_view_from_prep_uncached(prep, splits, has_partial_reduction)
        prep.view_cache[key] = result
    return result


def _default_core_to_slot(
    prep: _ViewPrep, splits: Mapping[sympy.Symbol, int], num_cores: int
) -> dict[sympy.Symbol, Expr]:
    """The owner slot of every loop symbol on every core, for candidate splits.

    A K-fast op puts the cores of one reduction group on adjacent core IDs (see
    ``_k_fast_dim``). This is the mapping a committed division gets, so a
    candidate and its commitment agree on which core owns what.
    """
    iter_symbols = tuple(prep.iter_space)
    dim_splits = tuple(int(splits[sym]) for sym in iter_symbols)
    indexed, by_dim = prep.k_fast_indexed, dict(zip(iter_symbols, dim_splits))
    reduced = None if indexed is None else split_reduction_dim(by_dim, indexed)
    contiguous_dim = None if reduced is None else iter_symbols.index(reduced)
    return core_to_slice_mapping(
        iter_symbols, dim_splits, num_cores, contiguous_dim=contiguous_dim
    )


def _per_core_view_from_prep_uncached(
    prep: Optional[_ViewPrep],
    splits: dict[sympy.Symbol, int],
    has_partial_reduction: bool,
    *,
    ownership: TensorWorkDivision | None = None,
) -> tuple[PerCoreView, bool, bool]:
    """``_per_core_view_from_prep`` without the cache."""
    num_cores = (
        ownership.physical_core_count
        if ownership is not None
        else math.prod(splits.values())
    )
    # 3-tuple: (view, has_partial_reduction, representable). ``representable`` is
    # False only on the give-up returns below (a split that slices this buffer
    # can't be placed on a device dim); cross-op view comparisons must treat it
    # as "no match", since its empty view means "couldn't tell", not "whole".
    unrepresentable = (
        PerCoreView(work_slice_dims=(), core_to_slot=(), num_cores=num_cores),
        False,
        False,
    )

    # No real split -> whole-buffer view, representable regardless of layout. Must
    # precede the ``prep is None`` guard to match the original ordering.
    if not any(n > 1 for n in splits.values()):
        return (
            PerCoreView(work_slice_dims=(), core_to_slot=(), num_cores=num_cores),
            False,
            True,
        )
    if prep is None:
        return unrepresentable
    per_sym = {sym: int(splits.get(sym, 1)) for sym in prep.iter_space}

    # Step 2: keep splits that actually slice this buffer, keyed by their host
    # stride on buf (precomputed in ``dep_coeff``). host_stride == 0 means the
    # split contracts an axis not present on this buffer (canonical case: a
    # K-split's output dep) and is dropped from the geometry. The
    # has_partial_reduction flag is op-level -- set whenever the op has any
    # reduction-axis split -- and is independent of which dep we're inspecting.
    splits_by_stride: dict[int, tuple[int, "sympy.Symbol"]] = {}
    tensor_owned_split_symbols: set[sympy.Symbol] = set()
    for sym, split in per_sym.items():
        host_stride = prep.dep_coeff.get(sym, 0)
        if split <= 1 or host_stride == 0:
            continue
        tensor_owned_split_symbols.add(sym)
        splits_by_stride[host_stride] = (int(split), sym)

    device_size = prep.device_size
    stride_map = prep.stride_map
    elems_per_stick = prep.elems_per_stick
    device_stride_to_dim = prep.device_stride_to_dim
    stick_host_stride = prep.stick_host_stride
    num_stick_dim = prep.num_stick_dim
    num_stick = prep.num_stick
    num_stick_stride = prep.num_stick_stride
    iter_space = prep.iter_space

    core_to_slot: Optional[dict[sympy.Symbol, Expr]] = None

    def iteration_core_to_slot() -> Optional[dict[sympy.Symbol, Expr]]:
        nonlocal core_to_slot
        if core_to_slot is not None:
            return core_to_slot
        iter_symbols = tuple(iter_space)
        if ownership is not None:
            if set(ownership.work_slices) != set(iter_symbols) or set(
                ownership.core_id_to_work_slice
            ) != set(iter_symbols):
                return None
            core_to_slot = dict(ownership.core_id_to_work_slice)
        else:
            core_to_slot = _default_core_to_slot(prep, per_sym, num_cores)
        return core_to_slot

    # Step 3: place each split on a device dim via stride lookup.
    #
    # stride_map[i] is a device-dim → host-stride mapping. The stickified
    # host dim decomposes into two device dims (per dim_map_to_stride_map in C++):
    #   - within-stick dim: always at position n-1, with
    #     stride_map[-1] = host_stride[stick_dim] and dev_size = elems_per_stick.
    #   - outer-stick (num_stick) dim: stride = stride_map[-1] * elems_per_stick,
    #     dev_size = ceil(host_size[stick_dim] / elems_per_stick).
    # A split whose host stride h equals stick_host_stride lands on the
    # stickified host dim; sticks are atomic, so it must use the outer-stick
    # dim. Skip stride_map entries <= 0 — sentinels for collapsed or
    # broadcast dims.
    #
    # Example: host [64, 128] sticked to device [2, 64, 64] with
    # stride_map=[64, 128, 1] and elems_per_stick=64. stick_host_stride=1,
    # num_stick_dim=dim 0 (stride 64). With M-split×4 (h=128) and N-split×2
    # (h=1), N's h matches stick_host_stride → outer-stick dim 0; M's h=128
    # → dim 1. Result: work_slice_dims={0: 2, 1: 4}.
    # ``device_stride_to_dim`` and the stick vars are candidate-invariant and
    # come from ``prep`` (bound above).
    work_slice_dims: dict[int, int] = {}
    sym_to_device_dim: dict["sympy.Symbol", int] = {}
    decomposed_core_to_slot: dict[int, Expr] = {}
    for h, (split, sym) in sorted(splits_by_stride.items()):
        dev_dim = device_stride_to_dim.get(h)
        if h == stick_host_stride:
            dev_dim = num_stick_dim
        # A lower-rank reshape can flatten outer axes into the stickified axis.
        # Mapping that loop only by its host-stride then falsely attributes the
        # split to num_stick_dim. The full physical capacity of that host axis
        # is known exactly, so an iteration spanning beyond it proves compound
        # ownership that PerCoreView cannot express. Keep the buffer in HBM.
        if h == stick_host_stride and dev_dim is not None:
            iter_extent_expr = iter_space[sym]
            if isinstance(iter_extent_expr, tuple):
                iter_extent_expr = iter_extent_expr[0]
            iter_extent = concretize_expr(iter_extent_expr)
            stickified_extent = num_stick * elems_per_stick
            if iter_extent > stickified_extent:
                logger.debug(
                    f"iteration {sym} extent {iter_extent} spans beyond mapped "
                    f"stickified dim {dev_dim} extent {stickified_extent}; "
                    f"returning empty_view"
                )
                return unrepresentable

        # Repack can put an outer loop inside one physical stick-count axis:
        # 2*head + floor(width/64). Head's host stride128 has no direct match
        # in [64, 1024, 1], yet head4 owns four contiguous stick groups. The
        # multi-axis decomposition below cannot infer a single driven axis.
        # Reuse the relayout projector's whole-rectangle containment proof;
        # do not infer ownership just from a divisible host stride.
        if (
            dev_dim is None
            and config.lx_planner_relayout
            and config.lx_extended_ownership
        ):
            from .slice_ownership import project_slice_axis

            driven = [
                axis
                for axis, coord in enumerate(prep.dep_device_coordinates)
                if sym in coord.free_symbols
            ]
            if len(driven) == 1 and driven[0] != len(device_size) - 1:
                axis = driven[0]
                coordinate = prep.dep_device_coordinates[axis]
                if device_size[axis] % split == 0 and all(
                    per_sym.get(other, 1) == 1
                    for other in coordinate.free_symbols - {sym}
                ):
                    projected = project_slice_axis(
                        coordinate,
                        int(device_size[axis]),
                        split,
                        iter_space,
                        floor_only=True,
                    )
                    if projected is not None and projected[0] == sym:
                        dev_dim = axis

        # Multi-stick-stride rescue: a consumer view subdivides the stickified
        # axis at k sticks per step (h = k * num_stick_stride). Only safe when
        # split*k fully covers num_stick_dim — partial coverage would
        # misreport the per-dim factor. Example (test_view_unsqueeze_add):
        # device_size=[2, 6, 1, 64], num_stick_dim=1 (stride 64); split=3,
        # h=128, k=2, split*k=6 == device_size[1] → place on dim 1, factor 6.
        if dev_dim is None and num_stick_stride > 0 and h % num_stick_stride == 0:
            k = h // num_stick_stride
            if split * k == num_stick:
                dev_dim = num_stick_dim
                split *= k

        # A stride match proposes one physical axis; it does not prove that a
        # flattened loop owns that axis's contiguous slices. For example,
        # f in [0, 32) with coordinates (f % 8, f // 8) cannot put an eight-way
        # split on the first axis alone. Ordinary stickification (f // 64,
        # f % 64) is valid when each loop slice covers complete sticks.
        if (
            dev_dim is not None
            and sum(
                sym in coordinate.free_symbols
                for coordinate in prep.dep_device_coordinates
            )
            > 1
        ):
            from .core_mapping import _LOOP_POINT, direct_axis_ownership_failure

            extent = iter_space[sym]
            if isinstance(extent, tuple):
                extent = extent[0]
            extent = concretize_expr(extent)
            padded_extent = num_stick * elems_per_stick
            if (
                h == stick_host_stride
                and padded_extent - elems_per_stick < extent <= padded_extent
            ):
                # Sticks are atomic: the device splits whole sticks, so a loop
                # over the whole stickified axis is proved in stick-padded
                # elements. 129 fp16 values are three sticks of 64 slots; a
                # three-way split owns one stick each, not 43 elements each. A
                # loop that stops short of the last stick keeps the element
                # model.
                extent = padded_extent
            # Prove every logical partition, independent of the physical core
            # order. Step 4 preserves that order using the same partition IDs.
            proof_key = (sym, dev_dim, extent, per_sym[sym], split)
            if proof_key in prep.ownership_proofs:
                reason = prep.ownership_proofs[proof_key]
            else:
                reason = prep.ownership_proofs[proof_key] = (
                    direct_axis_ownership_failure(
                        extent,
                        per_sym[sym],
                        prep.dep_device_coordinates[dev_dim].xreplace(
                            {sym: _LOOP_POINT}
                        ),
                        device_size[dev_dim],
                        split,
                    )
                )
            if reason:
                logger.debug(
                    "cannot prove stride-selected ownership for iteration %s "
                    "on device dim %s: %s; require exact decomposition",
                    sym,
                    dev_dim,
                    reason,
                )
                dev_dim = None

        # A reshape can place more than one logical loop symbol on one physical
        # device axis.  Splitting an inner symbol while an unsplit outer symbol
        # also contributes to that axis gives each core several interleaved
        # regions, which PerCoreView's single ``(axis, slice)`` cannot express.
        #
        # For example, ``4 * outer + floor(inner / 64)`` over an 8-stick axis,
        # with ``inner`` split in two, gives the two core groups ownership of
        # {0, 1, 4, 5} and {2, 3, 6, 7}; it is not the contiguous 2-way split
        # represented by ``work_slice_dims=(axis, 2)``.  Host-index coefficient
        # order identifies those outer contributors without depending on the
        # iteration order of SymPy's ``free_symbols`` set.
        if dev_dim is not None:
            axis_symbols = prep.dep_device_coordinates[dev_dim].free_symbols
            if any(
                other != sym
                and per_sym.get(other, 1) <= 1
                and prep.dep_coeff.get(other, 0) > h
                for other in axis_symbols
            ):
                logger.debug(
                    f"split iteration {sym} is interleaved by an outer loop "
                    f"on device dim {dev_dim}; returning empty_view"
                )
                return unrepresentable
        # Two reshape cases reach the fallback below (catalogued in
        # per_core_view_failing_cases.md):
        #   (A) Collapsed-axis info loss — device_layout built from a
        #       higher-rank host tensor while dep is indexed via a lower-rank
        #       reshape view; the work-split factor spans multiple device
        #       dims but reaches us as a single (h, factor) (e.g.
        #       test_matmul_tiled_y, test_qkv_attn_paths_fms_*_gqa).
        #   (B) Multi-stick stride with partial coverage —
        #       h = k * stride_map[num_stick_dim], k > 1, but
        #       split * k < num_stick (rescue above only
        #       handles the full-coverage case where they are equal).
        # Everything outside the exact rectangular subset remains
        # unrepresentable and keeps the buffer on HBM.
        if (
            dev_dim is None
            or dev_dim in work_slice_dims
            or device_size[dev_dim] % split != 0
        ):
            decomposed = None
            decomposition_reasons: list[str] = []
            if config.lx_planner_relayout:
                mapping = iteration_core_to_slot()
                loop_extents = {
                    dim: extent[0] if isinstance(extent, tuple) else extent
                    for dim, extent in iter_space.items()
                }
                if mapping is not None and sym in mapping:
                    tensor_owned_dimensions = tuple(
                        dim for dim in iter_space if dim in tensor_owned_split_symbols
                    )
                    tensor_ownership = TensorWorkDivision(
                        {dim: int(per_sym[dim]) for dim in tensor_owned_dimensions},
                        {dim: mapping[dim] for dim in tensor_owned_dimensions},
                        num_cores=num_cores,
                    )
                    decomposed = decompose_fused_split_view(
                        sym,
                        split,
                        mapping[sym],
                        tensor_ownership,
                        loop_extents,
                        device_size,
                        prep.dep_device_coordinates,
                        num_cores,
                        rejection_reasons=decomposition_reasons,
                    )
            if decomposed is not None:
                decomposed_splits, decomposed_slots = decomposed
                new_dims = {device_dim for device_dim, _ in decomposed_splits}
                if len(device_size) - 1 in new_dims:
                    decomposition_reasons.append(
                        "cannot emit: fused ownership splits the final stick dimension"
                    )
                elif new_dims.isdisjoint(work_slice_dims):
                    work_slice_dims.update(decomposed_splits)
                    decomposed_core_to_slot.update(decomposed_slots)
                    continue
            logger.debug(
                f"could not place split h={h} factor={split} on "
                f"stride_map={stride_map} device_size={device_size}; "
                f"returning empty_view; "
                f"{'; '.join(dict.fromkeys(decomposition_reasons))}"
            )
            return unrepresentable
        work_slice_dims[dev_dim] = split
        sym_to_device_dim[sym] = dev_dim

    # Step 4: model the same physical ownership SDSC will emit. LX compatibility
    # requires producer and consumer to assign each slice to the same physical
    # core; matching split factors alone is insufficient.
    num_cores = int(num_cores)
    core_to_slot = iteration_core_to_slot()
    if core_to_slot is None:
        return unrepresentable
    # Re-key by the buffer's device-dim index (canonical) instead of the op's
    # iter symbol name. Two ops with the same per-core slicing on this buffer
    # compare equal even if they name their iter axes differently.
    pruned_core_to_slot: list[tuple[int, "Expr"]] = []
    for sym, dev_dim in sym_to_device_dim.items():
        pruned_core_to_slot.append((dev_dim, core_to_slot[sym]))
    pruned_core_to_slot.extend(decomposed_core_to_slot.items())
    pruned_core_to_slot.sort(key=lambda x: x[0])

    view = PerCoreView(
        work_slice_dims=tuple(sorted(work_slice_dims.items())),
        core_to_slot=tuple(pruned_core_to_slot),
        num_cores=num_cores,
    )
    return (view, has_partial_reduction, True)


def tile_ownership_view(
    prep: Optional[_ViewPrep],
    tile_splits: Sequence[tuple[sympy.Symbol, int]],
) -> Optional[PerCoreView]:
    """How each coarse tile of an op owns the buffer ``prep`` describes.

    A coarse tiling splits a loop in time the way a core division splits it in
    space, so tile ``t`` is an owner just as core ``c`` is, and the ordinary
    view machinery describes it: the view assigns each tile id its slice of the
    untiled buffer. A consumer sharing its producer's loop nest reads the
    producer one tile at a time, so the two must agree on this view -- and,
    within a tile, on their per-core views too.

    ``tile_splits`` lists the tiling's levels as ``(symbol, trip count)``,
    outermost first; the innermost level varies fastest in the tile id, as the
    loop nest runs. ``None`` when the slicing cannot be represented, or a level
    names a symbol outside the op's iteration space or tiles one twice.

    Like any per-core view it compares partitions, not extents: a reader that
    covers only part of a dim looks like one that covers all of it. A caller
    must rule such reads out (``buffer_not_read_in_full``) before trusting a
    match.

    A count need not divide its symbol's extent (#741): every tile is then
    ``ceil(extent / count)`` long and the last one runs into padding, so the
    view is taken over the extent rounded up to whole tiles
    (:func:`_round_up_uneven_tiles`).
    """
    if prep is None:
        return None
    iter_symbols = tuple(prep.iter_space)
    tile_syms = [sym for sym, _ in tile_splits]
    if len(set(tile_syms)) != len(tile_syms) or not set(tile_syms) <= set(iter_symbols):
        return None
    counts = dict(tile_splits)
    prep = _round_up_uneven_tiles(prep, counts)
    if prep is None:
        return None
    tiles = math.prod(counts.values())
    # core_to_slice_mapping varies its first dim fastest; the innermost level
    # must, so the levels go in reversed.
    order = tuple(reversed(tile_syms)) + tuple(
        sym for sym in iter_symbols if sym not in counts
    )
    slots = core_to_slice_mapping(
        order, tuple(counts.get(sym, 1) for sym in order), tiles
    )
    splits = {sym: counts.get(sym, 1) for sym in iter_symbols}
    view, _partial, representable = _per_core_view_from_prep(
        prep, splits, ownership=TensorWorkDivision(splits, slots, num_cores=tiles)
    )
    if not representable:
        return None
    if not view.work_slice_dims:
        # No tiled loop indexes this buffer, so every tile reads all of it --
        # the same ownership as no tiling at all, whatever the tile count.
        return PerCoreView(work_slice_dims=(), core_to_slot=(), num_cores=1)
    return view


def bare_device_dim(coords: Sequence[Expr], symbol: sympy.Symbol) -> int | None:
    """The one device dim whose coordinate is ``symbol`` itself, or None.

    None as well when ``symbol`` also appears in another coordinate, or when
    that dim is the in-stick one (the last).
    """
    carrying = [j for j, coord in enumerate(coords) if symbol in coord.free_symbols]
    if len(carrying) != 1 or carrying[0] == len(coords) - 1:
        return None
    return carrying[0] if coords[carrying[0]] == symbol else None


def _round_up_uneven_tiles(
    prep: _ViewPrep, counts: Mapping[sympy.Symbol, int]
) -> Optional[_ViewPrep]:
    """``prep`` with every extent its count does not divide rounded up to whole
    tiles, or None where that cannot be done.

    Tiles of ``ceil(extent / count)`` cover the rounded-up extent exactly, and
    the dim that ``symbol`` alone indexes is taken to be that long, as a padded
    buffer or a tile-sized scratch would be. Producer and consumer of a buffer
    round it the same way, so a view compares their partitions as it does an
    even tiling's. Where the symbol indexes no such dim, the last tile has no
    padding to run into, and the view is not representable. Symbolic extents
    are left alone: a symbolic count divides them by construction.
    """
    iter_space = dict(prep.iter_space)
    device_size = list(prep.device_size)
    for sym, count in counts.items():
        entry = iter_space[sym]
        extent = entry[0] if isinstance(entry, tuple) else entry
        if not sympy.sympify(extent).is_number or int(extent) % count == 0:
            continue
        dim = bare_device_dim(prep.dep_device_coordinates, sym)
        if dim is None:
            return None
        padded = -(-int(extent) // count) * count
        iter_space[sym] = (padded, *entry[1:]) if isinstance(entry, tuple) else padded
        device_size[dim] = padded
    if iter_space == prep.iter_space:
        return prep
    return dataclasses.replace(
        prep,
        iter_space=iter_space,
        device_size=device_size,
        view_cache={},
        ownership_proofs={},
    )


def _view_placement(prep: _ViewPrep, host_stride: int) -> Optional[tuple[int, int]]:
    """The ``(device dim, factor multiplier)`` a symbol at ``host_stride`` takes.

    The three placement rules of :func:`_per_core_view_from_prep` step 3, read
    as a query rather than applied: the direct stride lookup, the stickified-axis
    rule that forces the outer-stick dim, and the multi-stick rescue. The
    multiplier is 1 except on the rescue, where a split of ``s`` is *reported* as
    ``s * k``. ``None`` where the forward map would give up.
    """
    dev_dim = prep.device_stride_to_dim.get(host_stride)
    if host_stride == prep.stick_host_stride:
        dev_dim = prep.num_stick_dim
    if dev_dim is not None:
        return (dev_dim, 1)
    if (
        prep.num_stick_stride > 0
        and prep.num_stick_dim is not None
        and host_stride % prep.num_stick_stride == 0
    ):
        k = host_stride // prep.num_stick_stride
        if k > 1:
            return (prep.num_stick_dim, k)
    return None


def invert_per_core_view(
    prep: Optional[_ViewPrep],
    target: PerCoreView,
    domains: Mapping[Symbol, Sequence[int]],
    *,
    accept: Optional[Callable[[dict], bool]] = None,
    max_probes: int = 256,
) -> Optional[dict[Symbol, int]]:
    """A split map over ``prep``'s iteration space whose view of this buffer is
    ``target``, or ``None`` if this op cannot read the buffer that way.

    The inverse of :func:`_per_core_view_from_prep`, and the way a caller that
    *generates* core divisions propagates one across a producer/consumer edge:
    compute the producer's view once, then construct the consumer division that
    slices the buffer identically, instead of scanning an enumerated menu for it.

    ``domains`` gives each iteration symbol its legal split factors; ``accept``
    is an optional caller-side filter (legality that the geometry does not know
    about) applied inside the search, so a rejected candidate backtracks to the
    next one rather than losing the edge.

    Split factors of the symbols that *slice* this buffer are determined rather
    than searched -- one per target device dim -- but two kinds of symbol are
    invisible to a view and so have to be enumerated:

    * ``dep_coeff == 0`` -- the axis does not touch this buffer at all
      (canonically a reduction axis), yet its split still shifts every slot
      expression, since :func:`core_to_slice_mapping` runs over the whole
      iteration space;
    * a symbol *shadowed* at the same host stride by a placed one, which
      ``splits_by_stride`` drops from the geometry, leaving its split
      unobservable here.

    Several symbols can serve one device dim after a reshape, so the placements
    are ordered canonically by ``(host stride, name)`` and *all* of them are
    tried. Every candidate is confirmed by calling the forward map, so an
    answer is exact by construction and a wrong guess can only ever be a miss.

    ``max_probes`` bounds the *expensive* part: a candidate is counted before
    ``accept`` sees it, so both the caller's filter and the forward-map
    confirmation are covered. It does not bound candidate *enumeration*, which is
    ``prod(placements per device dim) x prod(|domain| + 1 per hidden symbol)``
    and is cut down only by the ``target.num_cores`` filter -- absent when
    ``num_cores`` is ``None``, which no ``ResidencyEdge`` target is, since every
    one of those comes from the forward map.
    """
    if prep is None:
        return None
    syms = list(prep.iter_space)
    want = dict(target.work_slice_dims)

    options_by_dim: dict[int, list[tuple]] = {dim: [] for dim in want}
    for sym in syms:
        host_stride = prep.dep_coeff.get(sym, 0)
        if host_stride == 0:
            continue
        placement = _view_placement(prep, host_stride)
        if placement is None:
            continue
        dev_dim, k = placement
        if dev_dim not in want or want[dev_dim] % k:
            continue
        split = want[dev_dim] // k
        if split in domains.get(sym, ()):
            options_by_dim[dev_dim].append((host_stride, str(sym), sym, split))
    for dim in want:
        if not options_by_dim[dim]:
            return None
        options_by_dim[dim].sort()

    dims = sorted(want)
    probes = 0
    for choice in itertools.product(*(options_by_dim[d] for d in dims)):
        placed = {sym: split for _h, _name, sym, split in choice}
        if len(placed) != len(choice):  # one symbol cannot serve two device dims
            continue
        placed_strides = {prep.dep_coeff[sym] for sym in placed}
        # Everything else stays unsplit: a symbol that slices this buffer on a
        # stride of its own would show up in the view as a device dim ``target``
        # does not have.
        candidate = {sym: 1 for sym in syms}
        candidate.update(placed)
        hidden = [
            sym
            for sym in syms
            if sym not in placed
            and (
                prep.dep_coeff.get(sym, 0) == 0 or prep.dep_coeff[sym] in placed_strides
            )
        ]
        hidden_domains = [sorted(set(domains.get(sym, ())) | {1}) for sym in hidden]
        for combo in itertools.product(*hidden_domains):
            candidate.update(zip(hidden, combo))
            if (
                target.num_cores is not None
                and math.prod(candidate.values()) != target.num_cores
            ):
                continue
            probes += 1
            if probes > max_probes:
                logger.debug(
                    "view inversion gave up after %d probes on target %s",
                    max_probes,
                    target,
                )
                return None
            if accept is not None and not accept(dict(candidate)):
                continue
            # No ``reduction_splits``: they set only the partial flag.
            view, _partial, representable = _per_core_view_from_prep(prep, candidate)
            if representable and view.same_partition(target):
                return dict(candidate)
    return None


def _per_core_view_on_buf(
    op: Operation,
    dep: MemoryDep,
    buf_name: str,
    cache: Optional[dict] = None,
    *,
    ownership_override: TensorWorkDivision | None = None,
) -> tuple[PerCoreView, bool, bool]:
    """Build a PerCoreView describing how `op` slices `buf_name` via `dep`.

    Thin wrapper over ``_prepare_per_core_view`` + ``_per_core_view_from_prep``,
    reading the complete committed division from
    ``op.iteration_space_ownership``. Callers sweeping many candidates of one
    op/edge should call those two directly to amortize the op-level precompute.

    Returns `(view, has_partial_reduction, representable)`. ``has_partial_reduction``
    is True when the op has a reduction split (not every core writes a result);
    callers act on it only for write-deps. ``representable`` is False only on the
    give-up cases (a split that slices this buffer can't be placed on a device
    dim), which cross-op comparisons must treat as a non-match. Pass `cache` to
    memoize, keyed by the op name, complete symbol-keyed ownership, dependency,
    and buffer name. Owner formulas and the physical core count are part of the
    key, so equal split counts with different core orders cannot alias.

    The op name is part of the key because the result also depends on op-derived
    write_index / read_index / iter_space / matmul-ness, not just (splits, dep,
    buf_name): two different ops can share the same (splits, dep, buf_name) — e.g.
    a producer's write-dep and a consumer's read-dep on the same buffer at the
    same index — and must NOT alias the same entry (both
    ``ScratchpadAllocator._cd_parent_matches`` and ``get_ncores_for_buffers``
    share one cache across a producer and consumer of the same buffer).
    """
    ownership = ownership_override or getattr(op, "iteration_space_ownership", None)
    splits = ownership.work_slices if ownership is not None else {}
    key = None
    if cache is not None:
        ownership_key = (
            (
                ownership.physical_core_count,
                frozenset(ownership.core_id_to_work_slice.items()),
            )
            if ownership is not None
            else None
        )
        key = (
            op.get_name(),
            frozenset(splits.items()),
            ownership_key,
            dep,
            buf_name,
        )
        hit = cache.get(key)
        if hit is not None:
            return hit

    if not any(n > 1 for n in splits.values()):
        num_cores = ownership.physical_core_count if ownership is not None else 1
        result = (
            PerCoreView(work_slice_dims=(), core_to_slot=(), num_cores=num_cores),
            False,
            True,
        )
        if cache is not None:
            cache[key] = result
        return result

    prep = _prepare_per_core_view(op, dep, buf_name)
    write_index = prep.write_index if prep is not None else sympy.S.Zero
    write_index_syms = write_index.free_symbols
    reduction_splits = {
        sym: split for sym, split in splits.items() if sym not in write_index_syms
    }
    result = _per_core_view_from_prep(
        prep,
        splits,
        reduction_splits,
        ownership=ownership,
    )
    if cache is not None:
        cache[key] = result
    return result


def _completed_reduction_symbol(
    prep: _ViewPrep, work_slices: Mapping[sympy.Symbol, int]
) -> tuple[sympy.Symbol, int] | None:
    """The one split reduction symbol of a matmul and its split, or ``None``.

    Retain the output-axis ambiguity check when certifying this geometry.
    """
    write_index_syms = prep.write_index.free_symbols
    reductions = [
        (sym, int(work_slices.get(sym, 1)))
        for sym in prep.iter_space
        if sym not in write_index_syms and int(work_slices.get(sym, 1)) > 1
    ]
    if len(reductions) != 1 or prep.stick_host_stride is None:
        return None

    # Matmul OUT is the output tensor's stick dimension; size-one OUT can
    # have no loop symbol.
    output_symbols = [
        sym
        for sym in prep.iter_space
        if prep.write_index.coeff(sym) == prep.stick_host_stride
    ]
    if len(output_symbols) > 1:
        return None
    return reductions[0]


def _reduction_positions(
    symbol: sympy.Symbol, split: int, formula: Expr | None, num_cores: int
) -> CompletedReduction | None:
    """Each core's position in the reduction, from the symbol's owner formula."""
    if formula is None:
        return None
    try:
        rows = owner_slots({symbol: formula}, {symbol: split}, num_cores)
    except ValueError:
        return None
    return CompletedReduction(split, tuple(row[symbol] for row in rows))


# Reductions, besides a matmul, whose finished value is held by the core at the
# last reduction position. Each was run on the device with the reduction split
# across cores. A reduction not listed keeps its result in HBM.
_COMPLETED_REDUCTION_TYPES = frozenset({"sum", "max", "min", "prod", "mean", ABSMAX_OP})


def completed_reduction_op_supported(op: Operation) -> bool:
    """Whether a split reduction of ``op`` leaves its finished value on one core."""
    data = getattr(op, "data", None)
    return _is_matmul_op(op) or (
        isinstance(data, Reduction)
        and data.reduction_type in _COMPLETED_REDUCTION_TYPES
    )


def completed_reduction_on_buf(
    op: Operation,
    dep: MemoryDep,
    buf_name: str,
) -> CompletedReduction | None:
    """Return the committed split reduction of ``op``'s result, if certified.

    The result carries each core's position in the reduction. The core at the
    last position holds the finished value regardless of OUT. Only the
    reductions of :func:`completed_reduction_op_supported` qualify; a partial
    output alone does not establish this contract.
    """

    if (
        not config.lx_completed_reduction_relayout
        or not completed_reduction_op_supported(op)
    ):
        return None
    prep = _prepare_per_core_view(op, dep, buf_name)
    ownership = getattr(op, "iteration_space_ownership", None)
    if prep is None or ownership is None:
        return None
    found = _completed_reduction_symbol(prep, ownership.work_slices)
    if found is None:
        return None
    symbol, split = found
    return _reduction_positions(
        symbol,
        split,
        ownership.core_id_to_work_slice.get(symbol),
        ownership.physical_core_count,
    )


def completed_reduction_for_splits(
    prep: _ViewPrep | None, splits: Mapping[sympy.Symbol, int], num_cores: int
) -> CompletedReduction | None:
    """The split reduction of a candidate division, or ``None``.

    The caller has checked :func:`completed_reduction_op_supported`. Gives the
    same answer as :func:`completed_reduction_on_buf` once the division is
    committed: both read the reduction's owner formula from the same mapping.
    """
    if prep is None:
        return None
    found = _completed_reduction_symbol(prep, splits)
    if found is None:
        return None
    symbol, split = found
    per_sym = {sym: int(splits.get(sym, 1)) for sym in prep.iter_space}
    slots = _default_core_to_slot(prep, per_sym, num_cores)
    return _reduction_positions(symbol, split, slots.get(symbol), num_cores)


# torch._inductor.ir.IRNode.common_repr() appends one "stack_traces = { ... }"
# block per distinct origin stack trace to every Loops/Pointwise/Reduction
# __str__ -- there's no flag to suppress it, so it has to be stripped from
# the rendered text. Blocks don't nest, and each line inside is a Python
# source snippet (never a bare "}"), so matching up to the first line that is
# only "}" (plus the join's trailing comma) is unambiguous.
_STACK_TRACES_BLOCK_RE = regex.compile(
    r"[ \t]*stack_traces = \{,?\n(?:.*\n)*?[ \t]*\},?\n", regex.MULTILINE
)


def _indent(text: str) -> str:
    """``text`` with two spaces before every non-blank line."""
    return "".join(
        line if line == "\n" else f"  {line}" for line in text.splitlines(keepends=True)
    )


def _strip_stack_traces(text: str) -> str:
    """Remove IRNode "stack_traces = { ... }" blocks from formatted op text."""
    return _STACK_TRACES_BLOCK_RE.sub("", text)


def format_operations(operations: Sequence[Operation]) -> str:
    """Format LLIR operations including torch-spyre custom metadata.

    A LoopNode prints as a header line followed by its body, each body line
    indented by two spaces per nesting level. A list with no LoopNode prints
    exactly as it did before nodes existed.
    """
    buf = io.StringIO()
    for op in operations:
        if isinstance(op, LoopNode):
            buf.write(
                f"{op.get_operation_name()}: LoopNode trip_count={op.trip_count} "
                f"induction={op.induction} carries={len(op.carries)}\n\n"
            )
            buf.write(_indent(format_operations(op.body)))
            continue
        buf.write(f"{op.get_operation_name()}: {type(op).__name__}")
        if isinstance(op, ComputedBuffer):
            buf.write(f"\n  buffer={op.get_name()}")
            buf.write(f"\n  layout={op.layout}")
            if allocation := getattr(op.layout, "allocation", None):
                buf.write(f"\n  allocation={allocation}")
            if splits := getattr(op, "op_it_space_splits", None):
                rw = op.get_read_writes()
                write_index = next(iter(rw.writes)).index
                read_index = next((d.index for d in rw.reads), write_index)
                it_space = iteration_space_from_op(op)
                readable_splits = apply_splits_from_index_coeff(
                    splits, write_index, read_index, it_space
                )
                buf.write(f"\n  op_it_space_splits={readable_splits}")
            if dim_hints := getattr(op, "dim_hints", None):
                buf.write(f"\n  dim_hints={dim_hints}")
            if levels := enclosing_loops(op):
                # (group path, trip count, tiled dims, tiled reduction dims) per
                # level; test_loop_scheduler_readers pins the format.
                buf.write(
                    "\n  loop_levels="
                    f"{[(x.group_path, x.trip_count, x.tiled_dims, x.tiled_reduction_dims) for x in levels]}"
                )
            buf.write(f"\n  {_strip_stack_traces(str(op.data))}")
        buf.write("\n\n")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Placing a copy of an operand into the loops of the op that reads it
#
# A pass that inserts a copy beside a looped consumer (a restickify, an EA shuffle,
# a relayout of a mutation target) makes the copy a member of the consumer's loops
# and, when the consumer's read advances per trip, moves that advance onto the copy
# so the consumer reads at a fixed address. ``place_copy_in_consumer_loops`` does
# that for a copy of an operand; ``join_consumer_loops`` is the membership part
# alone, for a copy with no read to move.
# ---------------------------------------------------------------------------


class AddLoopTermHandler(WrapperHandler):
    """Add a loop term to every load of ``name`` (the copy's source)."""

    def __init__(self, inner, name: str, term: sympy.Expr):
        super().__init__(inner)
        self._name = name
        self._term = term

    def load(self, name, index):
        if name == self._name:
            index = sympy.sympify(index) + self._term
        return super().load(name, index)


def give_copy_the_loop_term(
    copy: ComputedBuffer,
    consumer: ComputedBuffer,
    source_name: str,
    term: sympy.Expr,
) -> None:
    """Make the copy read ``source_name`` at ``term`` more per trip.

    A loop variable in an index is only understood by ``per_trip_index`` and
    ``op_out_coords`` when the op declares it in ``dim_hints`` (a ``DimHint`` with
    ``loop_var_range``); otherwise the kernel's coordinate computation raises
    "indirect symbol not found". The copy gets the consumer's loop-variable hints.
    """
    loop_hints = [
        hint
        for hint in getattr(consumer, "dim_hints", None) or []
        if getattr(hint, "loop_var_range", None) is not None
    ]
    if loop_hints:
        # One hint per loop variable: cost_features pairs a loop variable to each
        # level by position and pairs nothing when the counts differ.
        existing = getattr(copy, "dim_hints", None) or []
        have = {hint.loop_var for hint in existing}
        copy.dim_hints = [  # type: ignore[attr-defined]
            *existing,
            *(hint for hint in loop_hints if hint.loop_var not in have),
        ]
    original = copy.data.inner_fn

    def inner(*args, _original=original):
        with V.set_ops_handler(AddLoopTermHandler(V.ops, source_name, term)):
            return _original(*args)

    object.__setattr__(copy.data, "inner_fn", inner)
    invalidate_op_read_writes(copy)


def moved_loop_term(
    op: ComputedBuffer,
    read: MemoryDep,
    copy: ComputedBuffer,
    n_levels: int,
    shared_loop_depth: int,
) -> sympy.Expr | None:
    """The loop term the copy takes over from ``op``'s ``read``, or None.

    When the swapped read advances with a loop the copy shares with the consumer,
    the copy's read gains the term and the consumer's read of the new buffer, which
    sits at a fixed address, loses it.

    Only when every level of the consumer's loop is shared (``shared_loop_depth ==
    n_levels``) is every loop term in the read the copy's, so no level-to-variable
    mapping is needed. When only some levels are shared the term of a shared level
    cannot be moved without that mapping, which raises ``Unsupported`` rather than
    leave a fixed-address read advancing. With no shared level the consumer keeps
    its term.
    """
    if not is_looped(op) or not is_looped(copy):
        return None
    if not n_levels or shared_loop_depth == 0:
        return None
    # Raises Unsupported for a non-affine use of a loop variable, which would
    # leave the variable in the consumer's index while the copy took nothing.
    term = loop_term(op, read)
    if shared_loop_depth != n_levels:
        shared = set(loop_variables(op)[:shared_loop_depth])
        if shared & term.free_symbols:
            raise Unsupported(
                f"place_copy_in_consumer_loops: the read of {read.name} advances "
                f"with a loop the copy shares with {op.get_name()} but "
                "the consumer's loop is deeper, so its loop term cannot be moved"
            )
        return None
    return term if term != 0 else None


def join_consumer_loops(
    copy: ComputedBuffer, consumer: Operation, *, tiled: bool
) -> None:
    """Make ``copy``, just placed beside ``consumer``, a member of its loops.

    ``copy`` is in the same loop nodes as the consumer (it was placed with
    ``move_before`` or ``move_after``) and must say what it tiles. ``tiled=True``:
    what the consumer tiles at each level, which keeps a per-trip copy contiguous
    in the loop's node. ``tiled=False``: nothing, because the copy moves a fixed
    whole operand on every trip and the consumer's tiled dims would be misread
    against the copy's own unrelated dims at the same index. A no-op when the
    consumer is in no loop.
    """
    levels = enclosing_loops(consumer)
    if not levels:
        return
    if tiled:
        tiling = [(level.tiled_dims, level.tiled_reduction_dims) for level in levels]
    else:
        tiling = [((), ()) for _ in levels]
    record_member(copy, tiling)


def place_copy_in_consumer_loops(
    copy: ComputedBuffer,
    source: str,
    consumer: ComputedBuffer,
    read: MemoryDep | None,
    *,
    per_trip_term: sympy.Expr | None = None,
) -> sympy.Expr | None:
    """Make ``copy`` a member of ``consumer``'s loops; return the loop term moved to it.

    ``copy`` reads buffer ``source`` and ``consumer`` reads ``copy`` in its place at
    ``read`` (the consumer's read of ``source``; None when the caller found none,
    which moves no term). The caller places ``copy`` beside the consumer and
    redirects the consumer's load; this does the loop part:

    - ``source`` is a tiled stage of a loop the consumer shares: ``copy`` tiles what
      the consumer tiles. When ``read`` advances with a shared loop, that term moves
      to ``copy`` (``copy`` reads ``source`` at the advance) and the caller drops it
      from the consumer's read of ``copy``, which sits at a fixed address
      (``drop_loop_terms``).
    - ``per_trip_term`` is given: ``copy`` is the slice of a loop-invariant
      ``source`` one trip reads, built at the slice's origin. It tiles what the
      consumer tiles and takes the term, as a tiled-stage copy does.
    - otherwise ``copy`` is a fixed whole-operand copy: it tiles nothing, and a
      symbolic extent is pinned at its declared maximum
      (``pin_fixed_copy_extent_to_declared_max``).

    No-op (returns None) when the consumer is in no loop.

    TODO(#5863 8.3): that fixed full copy sits inside the loop body and runs on
    every trip. Placing it before the node (insert_before) would run it once;
    test_embedding_restickify_table_no_span_overflow is the acceptance case.
    """
    levels = enclosing_loops(consumer)
    if not levels:
        return None
    if per_trip_term is not None:
        join_consumer_loops(copy, consumer, tiled=True)
        give_copy_the_loop_term(copy, consumer, source, per_trip_term)
        return per_trip_term
    source_buf = V.graph.try_get_buffer(source)
    depth = shared_loop_depth(source_buf, consumer)
    tiled = is_looped(source_buf) and depth > 0
    join_consumer_loops(copy, consumer, tiled=tiled)
    if not tiled:
        # Only this case needs the pin: a tiled-stage copy advances per trip and
        # takes its extent from the tile, while this fixed copy takes the whole
        # operand's, which may be symbolic (a reserved pool).
        pin_fixed_copy_extent_to_declared_max(copy)
    if read is None:
        return None
    term = moved_loop_term(consumer, read, copy, len(levels), depth)
    if term is not None:
        give_copy_the_loop_term(copy, consumer, source, term)
    return term


def drop_moved_term(terms: dict[str, sympy.Expr], name: str, index):
    """``index`` of a load of ``name`` without the loop term that moved to its copy.

    The one place a moved term is subtracted: ``DropLoopTermHandler`` and
    ``InputEdgeSwapHandler`` both call it.
    """
    term = terms.get(name)
    return index if term is None else sympy.sympify(index) - term


class DropLoopTermHandler(WrapperHandler):
    """Drop a moved loop term from every load of ``terms``' buffers.

    The copy now carries the per-trip advance, so the consumer reads the copy at a
    fixed address. ``terms`` maps the buffer a load names to the term to subtract.
    """

    def __init__(self, inner, terms: dict[str, sympy.Expr]):
        super().__init__(inner)
        self._terms = terms

    def load(self, name, index):
        return super().load(name, drop_moved_term(self._terms, name, index))


def drop_loop_terms(op: ComputedBuffer, terms: dict[str, sympy.Expr]) -> None:
    """Wrap ``op``'s ``inner_fn`` so its loads of ``terms``' buffers lose the term.

    ``terms`` is keyed by the name the load carries when ``inner_fn`` runs, so call
    this before redirecting the loads to the copy, or key by the copy's name after.
    """
    if not terms:
        return
    original = op.data.inner_fn

    def inner(*args, _original=original, _terms=dict(terms)):
        with V.set_ops_handler(DropLoopTermHandler(V.ops, _terms)):
            return _original(*args)

    object.__setattr__(op.data, "inner_fn", inner)
    invalidate_op_read_writes(op)


def pin_fixed_copy_extent_to_declared_max(copy: ComputedBuffer) -> None:
    """Size a loop-invariant whole-operand copy at the declared maximum.

    A copy (restickify, EA shuffle) that makes a FIXED full copy inside a loop (its
    source is not a
    tiled stage, so neither its read nor its write advances per trip) copies the
    whole operand on every trip. When that operand has a symbolic extent, e.g. a
    gathered page pool reserved with ``.to("spyre", dynamic=...)``, the copy
    would carry the symbol into the loop body, where every extent must be
    static: the body is one compiled tile, and the symbol may live only in a
    loop trip count.

    So the symbolic extent is replaced by its declared maximum. That is valid at
    every runtime size because the source buffer is reserved at that maximum:
    the copy reads rows past the logical extent, which exist in the reservation,
    and its consumer (a gather) only ever indexes rows below the real size. So
    only a declared dimension is pinned: a ``mark_dynamic(max=...)`` or
    ``torch._check`` bound reserves nothing, and the copy would read past it.

    Mutated in place because ``copy`` was created by this pass a moment
    ago and nothing else holds a reference to it yet. Changing ``ranges``
    changes the iteration space itself, so every cache derived from it is
    dropped, and the list below is complete, not just sufficient. The derived
    state lives in three places:

    - the ``@cache_on_self`` methods of the two mutated objects. On the
      ``Pointwise`` data those are ``get_free_symbol_uses``, ``inner_fn_str``
      and ``inner_fn_opcount`` (all from ``Loops``); on the ``ComputedBuffer``
      they are ``get_free_symbol_uses`` and ``get_default_sizes_body``. That is
      every cached method either class has, all five are cleared, and
      ``TestPinFixedCopyExtent.test_clears_every_cached_method`` in
      ``tests/inductor/test_symbolic_gather.py`` derives the set from the IR
      classes, so a cached method added upstream fails it instead of going
      stale here;
    - the memoized read/writes (``invalidate_op_read_writes``);
    - the layout, which is rebuilt rather than mutated and so carries no cache.

    This is the same list the loop tiling clears after its own ``ranges``
    rewrite (``loop_tiling_common._divide_ranges``), the other place that
    rewrites a ``Loops``' ranges in place. A stale entry would surface as a wrong
    extent in the
    emitted copy rather than as an error.

    Raises:
        Unsupported: an extent is symbolic and not a declared dimension.
    """
    # Deferred import: coarse_tile and the passes that call this avoid importing
    # each other at load time (see coarse_tile._NameSwapHandler).
    from .wsr.coarse_tile import (
        _COMPUTED_BUF_FREE_SYMS_KEY,
        _COMPUTED_BUF_SIZES_KEY,
        _LOOPS_FREE_SYMS_KEY,
        _LOOPS_INNER_FN_OPCOUNT_KEY,
        _LOOPS_INNER_FN_STR_KEY,
        _clear_cache,
    )

    ranges = list(copy.data.ranges)
    syms = set()
    for r in ranges:
        syms |= set(getattr(r, "free_symbols", ()) or ())
    if not syms:
        return
    subs: dict = {}
    for sym in syms:
        upper = declared_max_or_none(sym)
        if upper is None:
            raise Unsupported(
                undeclared_maximum_message(
                    f"copy {copy.get_name()}, a fixed copy inside a "
                    f"loop with extent {ranges},",
                    sym,
                )
            )
        subs[sym] = sympy.Integer(upper)

    def pinned(exprs):
        return [sympy.sympify(e).xreplace(subs) for e in exprs]

    object.__setattr__(copy.data, "ranges", pinned(ranges))
    _clear_cache(copy.data, _LOOPS_FREE_SYMS_KEY)
    _clear_cache(copy.data, _LOOPS_INNER_FN_STR_KEY)
    _clear_cache(copy.data, _LOOPS_INNER_FN_OPCOUNT_KEY)
    _clear_cache(copy, _COMPUTED_BUF_SIZES_KEY)
    _clear_cache(copy, _COMPUTED_BUF_FREE_SYMS_KEY)
    invalidate_op_read_writes(copy)
    layout = copy.layout
    if isinstance(layout, FixedTiledLayout):
        pinned_layout = FixedTiledLayout(
            layout.device,
            layout.dtype,
            pinned(layout.size),
            pinned(layout.stride),
            layout.device_layout,
            offset=layout.offset,
        )
        pinned_layout.allocation = layout.allocation
        copy.layout = pinned_layout
    logger.info(
        "[symbolic-gather] fixed in-loop copy %s sized at the declared maximum: "
        "%s -> %s",
        copy.get_name(),
        ranges,
        list(copy.data.ranges),
    )
