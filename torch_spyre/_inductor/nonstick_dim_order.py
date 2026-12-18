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

"""Reorder non-stick device dimensions for correctness and performance.

Two-pass design: ``reorder_nonstick_dims`` (pass 1) makes all dim-order
decisions and records deferred work; ``reorder_nonstick_dims_mutation``
(pass 2) executes that work.

Pass 1 — ``reorder_nonstick_dims``
  Runs after optimize_restickify_locations and before finalize_layouts. At
  that point each buffer has a single committed_stl chosen by the beam
  optimizer; stick choices are final and these rewrites affect only non-stick
  dim ordering.

  Internally two phases, in order:

  Phase 1 — constraint transforms (run first, establish pinned_dims):
    gather IA constraint
      The indirectly-indexed dimension of a gather value tensor must sit at
      device position 0.  This is a hardware requirement, not a hint.
    scatter IA constraint
      The scattered dimension of a scatter destination must sit at device
      position 0.  Same reason.
    gather index constraint
      Device dims a gather's index read holds constant (one row of a 2-D
      index) must sit outside the dims it walks.  Not a hint either: other
      layouts read wrong indices (see _compute_gather_index_constraint).

  Phase 2 — performance transforms (run second, respect pinned_dims):
    flat-M projection (tried first)
      A fused SDPA output may retain a higher-rank host view (e.g. [B, L, H, D])
      even though the downstream projection matmul reads it as a flat 2-D matrix
      [B*L, H*D]. Retaining those outer axes causes the backend to treat the op
      as a BMM rather than the cheaper flat MM. This transform collapses
      committed_stl to the canonical flat-M shape [M, K] when the access is
      provably a single dense row-major 2-D matrix with a rank-2 weight. If it
      fires, dim reorder is skipped for that buffer.
    matmul perf reorder (tried if flat-M did not fire)
      For factorised-stick layouts, swaps the largest non-pinned nonstick dim
      into the slot between the two stick dims (outer_stick+1) so the widest
      loop variable carries the most work.

  Decisions that cannot be executed in pass 1 (mutation targets, graph
  inputs) are stored on V.graph.nonstick_deferred as _DeferredReorder entries.

Pass 2 — ``reorder_nonstick_dims_mutation``
  Runs after insert_restickify, when every buffer has a committed
  FixedTiledLayout. Iterates V.graph.nonstick_deferred and executes each
  entry by calling ``_rewrite_producer_layout`` or inserting copy nodes via
  ``_insert_relayout_copy`` / ``_insert_mutation_relayout_copy``. No
  analysis logic — purely mechanical execution of pass 1 decisions.

pinned_dims: dict[str, set[int]]  (local to reorder_nonstick_dims, never on graph)
"""

import math
import sympy
from typing import Any, Literal, NamedTuple

from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    FixedLayout,
    InputBuffer,
    MutationLayoutSHOULDREMOVE,
    Reduction,
    ReinterpretView,
    Scatter,
    StorageBox,
    TensorBox,
)
from torch._inductor.virtualized import V
from torch_spyre._C import (
    DataFormats,
    ElementArrangement,
    SpyreTensorLayout,
    get_device_size_in_bytes,
)

from .constants import (
    BATCH_MATMUL_FP8_OP,
    INDEX_MASKING_OPS,
    MATMUL_REDUCTION_OPS,
    RESTICKIFY_SUPPORTED_DEVICE_DTYPES,
    TOPK_INDEX_OP,
)
from .errors import Unsupported
from .loop_node import flat_view, move_after, move_before
from .insert_restickify import (
    _create_restickify_node,
    _fixed_tiled,
    insert_restickify_on_node_inputs,
    RestickifyArgInfo,
)
from .ir import FixedTiledLayout
from . import config
from .logging_utils import get_inductor_logger
from .op_spec import IndirectAccess
from .pass_utils import (
    compute_size1_restickify_target,
    concretize_expr,
    device_coordinates,
    find_reduction_var,
    get_matmul_m_size,
    get_matmul_n_size,
    index_masking_search_axis,
    indirect_info_from_op,
    join_consumer_loops,
    reduced_loop_vars,
    reorder_valid_elements,
    stick_dims,
    try_device_coordinates,
)
from .propagate_layouts import PropArg
from .work_division import MAX_SPAN_BYTES

# Helpers shared with enforce_indirect_access_layout.
# enforce_indirect_access_layout does NOT import nonstick_dim_order, so this
# import is safe at module level.
from .enforce_indirect_access_layout import (
    _insert_relayout_copy,
    _real_layout,
    _resolve_mutation_target,
)

logger = get_inductor_logger("nonstick_dim_order")


def _buf_stl(buf) -> SpyreTensorLayout | None:
    """Return the committed STL for any buffer type.

    For ComputedBuffer: buf.committed_stl (set by optimize_restickify_locations,
    deleted by insert_restickify — only valid between those two passes).
    For InputBuffer (graph inputs): buf.committed_stl (set by
    optimize_restickify_locations, retained through insert_restickify).
    For other buffers without committed_stl: read from the FixedTiledLayout
    directly (e.g. restickify nodes inserted by insert_restickify).
    Returns None if no STL is available.
    """
    if hasattr(buf, "committed_stl"):
        return buf.committed_stl
    layout = _real_layout(buf)
    if isinstance(layout, FixedTiledLayout):
        return layout.device_layout
    return None


class _DeferredReorder(NamedTuple):
    op: ComputedBuffer  # the op that reads or writes buf
    buf_name: str  # name of buffer that needs reordering
    required_stl: SpyreTensorLayout
    kind: Literal["copy", "producer_rewrite"]


def redirect_deferred_reorders(
    graph: GraphLowering,
    op: ComputedBuffer,
    new_op: ComputedBuffer,
    shuffled: dict[str, tuple[str, ElementArrangement]],
) -> None:
    """Point the reorders deferred for ``op`` at the ``new_op`` that replaced it.

    ``shuffled`` maps each shuffled operand to its copy and the copy's EA.
    """
    deferred = getattr(graph, "nonstick_deferred", [])
    for i, entry in enumerate(deferred):
        if entry.op is not op:
            continue
        entry = entry._replace(op=new_op)
        if entry.kind == "copy" and entry.buf_name in shuffled:
            name, ea = shuffled[entry.buf_name]
            entry = entry._replace(
                buf_name=name,
                required_stl=entry.required_stl.with_element_arrangement(ea),
            )
        deferred[i] = entry


def _is_dense_contiguous(size: list[int], stride: list[int]) -> bool:
    """Return True if (size, stride) describes a dense row-major contiguous tensor.

    A dimension of size 1 may carry any stride value; all other dimensions must
    carry the product of all dimensions to their right.
    """
    expected = 1
    for dim_size, dim_stride in zip(reversed(size), reversed(stride)):
        if dim_size != 1 and dim_stride != expected:
            return False
        expected *= dim_size
    return True


def _has_flat_projection_structure(
    x: PropArg,
    y: PropArg,
    output: FixedLayout,
    m_size: int,
    n_size: int,
) -> bool:
    """Return True if the shapes and formats satisfy flat-MM collapse preconditions.

    Checks matrix sizes, host ranks, and device format.  Does not inspect
    strides or index expressions.
    """
    return (
        m_size > 1
        and n_size > 1
        and len(output.size) == 2
        and len(x.layout.size) > 2
        and len(y.layout.size) == 2
        and bool(x.layouts)
        and x.layouts[0].element_arrangement == ElementArrangement.STANDARD
        and x.layouts[0].device_dtype == DataFormats.SEN169_FP16
    )


class _FlatMMVars:
    """The loop variables and their sizes for a flat-MM access pattern."""

    __slots__ = (
        "row_var",
        "contraction_var",
        "generated_var",
        "row_size",
        "contraction_size",
        "generated_size",
    )

    def __init__(
        self,
        row_var: sympy.Symbol,
        contraction_var: sympy.Symbol,
        generated_var: sympy.Symbol,
        row_size: int,
        contraction_size: int,
        generated_size: int,
    ) -> None:
        self.row_var = row_var
        self.contraction_var = contraction_var
        self.generated_var = generated_var
        self.row_size = row_size
        self.contraction_size = contraction_size
        self.generated_size = generated_size


def _extract_mm_vars(
    x_dep: MemoryDep,
    output_dep: MemoryDep,
    contraction_var: sympy.Symbol,
) -> _FlatMMVars | None:
    """Identify row and generated loop variables from x and output dep expressions.

    Given that contraction_var is the known reduction variable, finds the single
    remaining active variable in x_dep (the row variable) and the single remaining
    active variable in output_dep (the generated variable).  Returns None if the
    active variable counts do not match a flat 2-D MM (exactly one row variable
    in x, exactly one generated variable in the output that is not the row variable).
    """
    active_x_vars = set(x_dep.index.free_symbols) & set(x_dep.ranges)
    row_candidates = active_x_vars - {contraction_var}
    if contraction_var not in active_x_vars or len(row_candidates) != 1:
        return None
    (row_var,) = row_candidates

    active_out_vars = set(output_dep.index.free_symbols) & set(output_dep.ranges)
    generated_candidates = active_out_vars - {row_var}
    if row_var not in active_out_vars or len(generated_candidates) != 1:
        return None
    (generated_var,) = generated_candidates

    return _FlatMMVars(
        row_var=row_var,
        contraction_var=contraction_var,
        generated_var=generated_var,
        row_size=concretize_expr(x_dep.ranges[row_var]),
        contraction_size=concretize_expr(x_dep.ranges[contraction_var]),
        generated_size=concretize_expr(output_dep.ranges[generated_var]),
    )


def _confirms_flat_mm_access(
    x_dep: MemoryDep,
    y_dep: MemoryDep,
    output_dep: MemoryDep,
    mm_vars: _FlatMMVars,
    x_size: list[int],
    y_size: list[int],
    out_size: list[int],
    m_size: int,
    n_size: int,
) -> bool:
    """Return True if sizes and index expressions confirm a flat row-major 2-D MM.

    Checks two coupled properties that together answer one question — is this
    provably a flat MM rather than a BMM:
    - Element counts: dep-extracted sizes agree with the op's declared M/N, and
      total elements in each tensor equal the expected matrix product.
    - Index structure: x reads at K*row + contraction, output writes at N*row +
      generated, and y carries no row variable.
    """
    if (
        mm_vars.row_size != m_size
        or mm_vars.generated_size != n_size
        or math.prod(x_size) != mm_vars.row_size * mm_vars.contraction_size
        or math.prod(y_size) != mm_vars.contraction_size * mm_vars.generated_size
        or math.prod(out_size) != m_size * n_size
        or mm_vars.row_var in y_dep.index.free_symbols
        or {mm_vars.contraction_var, mm_vars.generated_var}
        != (set(y_dep.index.free_symbols) & set(y_dep.ranges))
    ):
        return False

    expected_x_index = (
        mm_vars.contraction_size * mm_vars.row_var + mm_vars.contraction_var
    )
    expected_out_index = (
        mm_vars.generated_size * mm_vars.row_var + mm_vars.generated_var
    )
    return (
        sympy.simplify(x_dep.index - expected_x_index) == 0
        and sympy.simplify(output_dep.index - expected_out_index) == 0
    )


def _build_flat_mm_stl(mm_vars: _FlatMMVars, device_dtype) -> SpyreTensorLayout:
    """Build a canonical flat-M STL from the identified loop variables and dtype."""
    return SpyreTensorLayout(
        [mm_vars.row_size, mm_vars.contraction_size],
        [mm_vars.contraction_size, 1],
        device_dtype,
        [0, 1],
        ElementArrangement.STANDARD,
    )


def _flat_dense_projection_x_layout(
    x: PropArg,
    y: PropArg,
    output: FixedLayout,
    output_dep: MemoryDep,
    reduction_var: sympy.Symbol,
    m_size: int,
    n_size: int,
) -> SpyreTensorLayout | None:
    """Return a canonical flat-M STL for a logically 2-D dense projection, or None.

    A fused attention producer can retain a higher-rank contiguous host view
    such as [B, L, H, D] even though the downstream projection reads it as the
    logical matrix [B*L, H*D]. Preserving those outer axes causes the backend
    to encode the op as a BMM rather than a flat MM. Collapse only when the
    access is provably one dense row-major 2-D matrix and the weight is rank-2.
    """
    if not _has_flat_projection_structure(x, y, output, m_size, n_size):
        return None

    x_size = [concretize_expr(s) for s in x.layout.size]
    x_stride = [concretize_expr(s) for s in x.layout.stride]
    y_size = [concretize_expr(s) for s in y.layout.size]
    out_size = [concretize_expr(s) for s in output.size]
    out_stride = [concretize_expr(s) for s in output.stride]

    if not _is_dense_contiguous(x_size, x_stride) or not _is_dense_contiguous(
        out_size, out_stride
    ):
        return None

    mm_vars = _extract_mm_vars(x.dep, output_dep, reduction_var)
    if mm_vars is None:
        return None

    if not _confirms_flat_mm_access(
        x.dep, y.dep, output_dep, mm_vars, x_size, y_size, out_size, m_size, n_size
    ):
        return None

    return _build_flat_mm_stl(mm_vars, x.layout.dtype)


def _try_flat_m_projection(
    buf: ComputedBuffer,
    x_dep: MemoryDep,
    op: ComputedBuffer,
) -> SpyreTensorLayout | None:
    """Return a flat-M STL for buf if it is a logically-2D dense projection, or None.

    buf is the activation input buffer (with higher-rank host view); op is the
    matmul ComputedBuffer. Wraps _flat_dense_projection_x_layout with NDO-specific
    context extraction and Unsupported guards.
    """
    if len(buf.get_layout().size) <= 2:
        return None

    reads = [d for d in op.get_read_writes().reads if isinstance(d, MemoryDep)]
    y_deps = [d for d in reads if d.name != x_dep.name]
    if not y_deps:
        return None
    y_dep = y_deps[0]

    out_deps = list(op.get_read_writes().writes)
    if not out_deps:
        return None
    output_dep = out_deps[0]

    y_buf = V.graph.get_buffer(y_dep.name)
    y_stl = _buf_stl(y_buf)
    if y_stl is None:
        return None

    x_prop = PropArg(x_dep, buf.get_layout(), [buf.committed_stl])
    y_prop = PropArg(y_dep, y_buf.get_layout(), [y_stl])
    out_host = op.get_layout()

    try:
        reduction_var = find_reduction_var((x_dep,), output_dep)
        m_size = get_matmul_m_size(op)
        n_size = get_matmul_n_size(op)
        return _flat_dense_projection_x_layout(
            x_prop, y_prop, out_host, output_dep, reduction_var, m_size, n_size
        )
    except Unsupported:
        return None


def _matmul_reorder_stl(
    stl: SpyreTensorLayout,
    dep: MemoryDep,
    name: str = "",
    pinned: set[int] | None = None,
) -> SpyreTensorLayout | None:
    """Swap the largest non-pinned nonstick dim into the outer_stick+1 slot.

    Returns a new STL if a swap was made, or None if no change is needed.
    pinned is a set of device positions that must not be moved or displaced.
    """
    if stl.element_arrangement != ElementArrangement.STANDARD:
        return None
    device_size = list(stl.device_size)
    stride_map = list(stl.stride_map)
    n = len(device_size)
    if n <= 2:
        return None

    idc = try_device_coordinates(stl, dep, {})
    if idc is None:
        return None

    stick_syms = idc[-1].free_symbols
    if not stick_syms:
        return None

    outer_stick = None
    for i in range(n - 2, -1, -1):
        if idc[i].free_symbols & stick_syms:
            outer_stick = i
            break
    if outer_stick is None:
        return None

    slot = outer_stick + 1
    if slot >= n - 1:
        return None

    # If the slot itself is pinned, we cannot move anything into it.
    if pinned and slot in pinned:
        logger.debug("nonstick_dim_order: skipping %s — slot %d is pinned", name, slot)
        return None

    # Only consider dims before outer_stick with real (non-constant) coordinates
    # that are not pinned.
    candidates = [
        d
        for d in range(outer_stick)
        if idc[d].free_symbols and (not pinned or d not in pinned)
    ]
    if not candidates:
        return None
    largest = max(candidates, key=lambda d: device_size[d])
    if device_size[largest] <= device_size[slot]:
        return None

    new_order = list(range(n))
    new_order[slot], new_order[largest] = new_order[largest], new_order[slot]
    new_device_size = [device_size[d] for d in new_order]
    new_stride_map = [stride_map[d] for d in new_order]
    logger.debug(
        "[NDO] %s  %s -> %s  stride_map %s -> %s",
        name,
        device_size,
        new_device_size,
        list(stl.stride_map),
        new_stride_map,
    )
    return SpyreTensorLayout(
        new_device_size,
        new_stride_map,
        stl.device_dtype,
        reorder_valid_elements(stl, new_order),
    )


def _try_matmul_perf_reorder(
    buf: ComputedBuffer,
    pinned: set[int],
) -> SpyreTensorLayout | None:
    """Return a reordered STL for buf if matmul perf reorder applies, else None.

    Uses the buffer's own write dep to compute device coordinates, matching
    the index expressions the buffer was actually written with.
    """
    if not hasattr(buf, "committed_stl"):
        return None
    write_dep = next(iter(buf.get_read_writes().writes), None)
    if write_dep is None:
        return None
    return _matmul_reorder_stl(buf.committed_stl, write_dep, buf.get_name(), pinned)


def _indirect_stride_idx(
    coords: list,
    access_subs: dict,
) -> int | None:
    """Return the stride_idx (from right, 0-indexed) of the first IndirectAccess
    coordinate, or None if coords carry no indirect symbol.
    """
    for idx, coord in enumerate(reversed(coords)):
        substituted = coord.xreplace(access_subs) if access_subs else coord
        if hasattr(substituted, "has") and substituted.has(IndirectAccess):
            return idx
    return None


def _dim_order_is_compliant(value_stl: SpyreTensorLayout, stride_idx: int) -> bool:
    """Check if indirect access is at the outermost (leftmost) device position."""
    v_n = len(value_stl.stride_map)
    v_indirect_pos = v_n - 1 - stride_idx
    return v_indirect_pos == 0


def _ia_rotate_stl(
    stl: SpyreTensorLayout,
    indirect_device_pos: int,
) -> SpyreTensorLayout:
    """Build a new STL with the indirect coordinate rotated to device position 0.

    When the indexed coordinate is the stick, use _retile_entry_per_stick.
    """
    device_size = list(stl.device_size)
    stride_map = list(stl.stride_map)
    n = len(device_size)
    stick_pos = n - 1

    if indirect_device_pos == 0:
        return stl

    assert indirect_device_pos != stick_pos, "the indexed stick needs a re-tile"

    order = (
        [indirect_device_pos]
        + [i for i in range(n) if i != indirect_device_pos and i != stick_pos]
        + [stick_pos]
    )
    new_device_size = [device_size[i] for i in order]
    assert len(new_device_size) == n, (
        f"rotation changed rank {n} -> {len(new_device_size)} (order={order})"
    )
    return SpyreTensorLayout(
        device_size=new_device_size,
        stride_map=[stride_map[i] for i in order],
        device_dtype=stl.device_dtype,
        element_arrangement=(
            ElementArrangement.QFP8WT
            if stl.element_arrangement == ElementArrangement.QFP8WT
            else ElementArrangement.STANDARD
        ),
        valid_elements=reorder_valid_elements(stl, order),
    )


def _retile_entry_per_stick(
    value_stl: SpyreTensorLayout,
    host_layout: FixedLayout,
    dep: MemoryDep,
    op: ComputedBuffer,
    access_subs: dict,
    sizes: dict | None,
) -> SpyreTensorLayout:
    """Re-tile a tensor whose indexed coordinate is the stick.

    Rotating cannot help: it lists the stick twice and grows the rank. Instead
    the stick moves onto a size-1 dim, so each entry sits alone on a stick and
    the indexed coordinate becomes an outer device dim. This is the layout a
    host ``[N, 1]`` input already receives.
    """
    retiled_stl = compute_size1_restickify_target(value_stl, host_layout, dep, op)
    if retiled_stl is None:
        raise Unsupported(
            f"cannot re-tile {dep.name}: no size-1 stick target for {value_stl}"
        )
    stride_idx = _indirect_stride_idx(
        device_coordinates(retiled_stl, dep, sizes), access_subs
    )
    if stride_idx is None or stride_idx == 0:
        raise Unsupported(
            f"cannot re-tile {dep.name}: the indexed coordinate of {retiled_stl} "
            f"is not an outer device dim"
        )
    if not _dim_order_is_compliant(retiled_stl, stride_idx):
        # The entries may land in a spare size-1 dim; a reorder brings them out.
        indirect_device_pos = len(retiled_stl.stride_map) - 1 - stride_idx
        retiled_stl = _ia_rotate_stl(retiled_stl, indirect_device_pos)

    # A stick per entry, so a large table can outgrow the span limit. The
    # whole table is the per-core span: it is a shared gather table or scatter
    # destination, at one base address on every core, any of whose rows a core
    # may address, and indirect_forbidden_split_syms keeps work division from
    # splitting its data dims. raise_if_per_core_overflow skips indirectly
    # accessed tensors, so this is the only check.
    retiled_bytes = get_device_size_in_bytes(retiled_stl)
    if retiled_bytes > MAX_SPAN_BYTES:
        raise Unsupported(
            f"cannot re-tile {dep.name}: one entry per stick would take "
            f"{retiled_bytes / (1024 * 1024):.2f} MB, over the "
            f"{MAX_SPAN_BYTES / (1024 * 1024):.2f} MB per-core limit. "
            f"Give the tensor a trailing dimension so its entries already sit "
            f"on separate sticks."
        )
    return retiled_stl


def _ia_required_stl(
    stl: SpyreTensorLayout,
    stride_idx: int,
    host_layout,
    dep: MemoryDep,
    op: ComputedBuffer,
    access_subs: dict,
    sizes: dict | None,
) -> SpyreTensorLayout:
    """Put the indexed coordinate where the indirect access can address it."""
    if stride_idx == 0:
        return _retile_entry_per_stick(stl, host_layout, dep, op, access_subs, sizes)
    return _ia_rotate_stl(stl, len(stl.stride_map) - 1 - stride_idx)


def _is_permutation_of(a: SpyreTensorLayout, b: SpyreTensorLayout) -> bool:
    """Whether ``b`` just reorders ``a``'s device dims.

    Relabelling a producer moves no bytes, so it is only safe for a reorder.
    """
    return sorted(zip(a.device_size, a.stride_map)) == sorted(
        zip(b.device_size, b.stride_map)
    )


def _permute_stl(stl: SpyreTensorLayout, order: list[int]) -> SpyreTensorLayout:
    """Reorder the device dims of stl; new dim i is old dim order[i].

    Unlike the plain (device_size, stride_map, dtype) constructor, this keeps
    the element arrangement and remaps valid_elements, so padded and
    non-STANDARD layouts survive the reorder.
    """
    new_pos = {old: new for new, old in enumerate(order)}
    valid_elements = {
        tuple(sorted(new_pos[i] for i in dims)): count
        for dims, count in stl.valid_elements.items()
    }
    return SpyreTensorLayout(
        [stl.device_size[i] for i in order],
        [stl.stride_map[i] for i in order],
        stl.device_dtype,
        valid_elements,
        stl.element_arrangement,
    )


def _qfp8wt_k_rotation(
    stl: SpyreTensorLayout,
    coords: list[sympy.Expr],
    k_sym: sympy.Symbol,
    name: str = "",
) -> SpyreTensorLayout | None:
    """Move a QFP8WT tensor's K dim directly outside the stick.

    The QFP8WT 2D stick pairs K with N (the stick dim), but the device layout
    records only a 1D stick of N, so readers take K from device coordinate -2.
    coords are the device coordinates of a matmul's read of the tensor and
    k_sym is that matmul's reduction variable: the coordinate it appears in is
    K. Returns the reordered layout, or None if K is already at -2.

    Raises Unsupported when no non-stick reorder can place K: the matmul
    reduces over the stick dim itself, or K does not index exactly one
    non-stick device dim.
    """
    n = len(stl.device_size)
    if k_sym in coords[-1].free_symbols:
        raise Unsupported(
            f"QFP8WT tensor {name}: the matmul reduces over its stick dim "
            f"({k_sym}); the 2D stick needs K outside the stick"
        )
    k_positions = [i for i in range(n - 1) if k_sym in coords[i].free_symbols]
    if len(k_positions) != 1:
        raise Unsupported(
            f"QFP8WT tensor {name}: the matmul reduction variable {k_sym} indexes "
            f"device dims {k_positions}, expected exactly one non-stick dim"
        )
    k_pos = k_positions[0]
    if k_pos == n - 2:
        return None
    order = [i for i in range(n - 1) if i != k_pos] + [k_pos, n - 1]
    return _permute_stl(stl, order)


def _try_scatter_ia_constraint(
    buf: ComputedBuffer | InputBuffer,
    op: ComputedBuffer,
) -> tuple[SpyreTensorLayout, set[int]] | None:
    """Shift all indirect dims of a scatter destination left to positions 0, 1, ...

    buf is the scatter destination buffer (ComputedBuffer or InputBuffer); op is
    the scatter op. Uses buf.get_layout() (not _real_layout) because at phase 1
    time buf may still have FlexibleLayout or FixedLayout — both have the
    concrete .size and .stride the re-tile needs. Returns (new_stl,
    pinned_positions) if a shift is needed, None if already compliant or not
    applicable.
    """
    stl = _buf_stl(buf)
    if stl is None:
        return None
    write_deps = [d for d in op.get_read_writes().writes if isinstance(d, MemoryDep)]
    if not write_deps:
        return None
    write_dep = write_deps[0]
    # Use get_layout() rather than _real_layout() because at phase 1 time
    # (before finalize_layouts) dest_buf has FlexibleLayout, not FixedTiledLayout.
    # FlexibleLayout has concrete .size and .stride, which is all the re-tile in
    # _ia_required_stl needs.
    buf_layout = buf.get_layout()
    if buf_layout is None or not (
        getattr(buf_layout, "size", None) and getattr(buf_layout, "stride", None)
    ):
        return None
    store = indirect_info_from_op(op).store
    if not store.present:
        return None
    try:
        access_subs, sizes = store.markers, store.sizes
    except Unsupported:
        return None
    try:
        write_coords = device_coordinates(stl, write_dep, sizes)
    except Unsupported:
        return None
    indirect_stride_idxs = []
    for idx, coord in enumerate(reversed(write_coords)):
        substituted = coord.xreplace(access_subs)
        if hasattr(substituted, "has") and substituted.has(IndirectAccess):
            indirect_stride_idxs.append(idx)
    if not indirect_stride_idxs:
        return None
    indirect_device_pos = sorted(
        len(stl.stride_map) - 1 - idx for idx in indirect_stride_idxs
    )
    # Compliant means all indirect dims are already at positions 0..k-1.
    expected_pos = list(range(len(indirect_stride_idxs)))
    if indirect_device_pos == expected_pos:
        return None
    # Move the last (innermost) indirect dim to position 0, reproducing the
    # pre-#5213 behavior from enforce_indirect_access_layout.py which scanned
    # write coords right-to-left and rotated the first hit.
    new_stl = _ia_required_stl(
        stl, indirect_stride_idxs[0], buf_layout, write_dep, op, access_subs, sizes
    )
    logger.info(
        "nonstick_dim_order: scatter IA constraint on %s — indirect dim %d -> pos 0",
        buf.get_name(),
        indirect_device_pos[-1],
    )
    # TODO: this pin is only validated for k=1; for k>1 the other indirect dims
    # may not land at 1..k-1 after a single-pivot rotation (follow-up PR).
    return new_stl, set(range(len(indirect_device_pos)))


def _apply_qfp8wt_k_constraint(
    graph: GraphLowering,
    log: dict[str, SpyreTensorLayout],
    pinned_dims: dict[str, set[int]],
) -> None:
    """Place K of every QFP8WT matmul weight directly outside the stick.

    For each batchmatmulfp8, K of its QFP8WT weight is the matmul's reduction
    variable (find_reduction_var on the weight read). The weight's producer
    layout (typically the qfp8wt output) is reordered so that dim sits at
    device position -2, and the position is pinned. A graph-input weight
    cannot be reordered here, and two matmuls cannot ask for different K, so
    both raise Unsupported instead of leaving K wrong.
    """
    decided: dict[str, sympy.Symbol] = {}  # buffer -> K symbol of first matmul
    for op in flat_view(graph.operations):
        if not isinstance(op, ComputedBuffer) or not hasattr(op, "data"):
            continue
        if not (
            isinstance(op.data, Reduction)
            and op.data.reduction_type == BATCH_MATMUL_FP8_OP
        ):
            continue
        out_dep = next(iter(op.get_read_writes().writes), None)
        if out_dep is None:
            continue
        for dep in op.get_read_writes().reads:
            if not isinstance(dep, MemoryDep):
                continue
            buf = V.graph.get_buffer(dep.name)
            stl = _buf_stl(buf)
            if stl is None or stl.element_arrangement != ElementArrangement.QFP8WT:
                continue
            try:
                k_sym = find_reduction_var((dep,), out_dep)
            except Unsupported:
                # No single reduction variable on this read: K cannot be
                # determined here, so the propagated layout is kept.
                logger.debug("nonstick_dim_order: no K for QFP8WT %s", dep.name)
                continue
            coords = try_device_coordinates(stl, dep, {}, op=op)
            if coords is None:
                continue
            new_stl = _qfp8wt_k_rotation(stl, coords, k_sym, dep.name)
            if dep.name in decided and new_stl is not None:
                raise Unsupported(
                    f"QFP8WT tensor {dep.name} is read by matmuls that disagree "
                    "on which dim is K"
                )
            decided.setdefault(dep.name, k_sym)
            pinned_dims.setdefault(dep.name, set()).add(len(stl.device_size) - 2)
            if new_stl is None:
                continue
            if not isinstance(buf, ComputedBuffer) or not hasattr(buf, "committed_stl"):
                raise Unsupported(
                    f"QFP8WT weight {dep.name} is a graph input with K "
                    f"({k_sym}) away from the stick; its layout cannot be "
                    "reordered here. Produce it with K at device position -2."
                )
            buf.committed_stl = new_stl
            log[dep.name] = new_stl
            logger.info(
                "nonstick_dim_order: QFP8WT K constraint on %s — K (%s) -> pos %d",
                dep.name,
                k_sym,
                len(stl.device_size) - 2,
            )


def _compute_gather_ia_constraint(
    buf: Any,
    dep: MemoryDep,
    op: ComputedBuffer,
    sizes: Any,
    access_subs: dict[Any, Any],
) -> tuple[SpyreTensorLayout, set[int]] | None:
    """Compute the STL and pinned device positions required by the gather-IA constraint.

    Returns (new_stl, {0}) if buf's current layout places the indirectly-indexed
    dimension anywhere other than device position 0, None if the constraint does
    not apply or the layout is already compliant.
    """
    stl = _buf_stl(buf)
    if stl is None:
        return None
    try:
        coords = device_coordinates(stl, dep, sizes, op=op)
    except Unsupported:
        return None
    coords_sub = [c.xreplace(access_subs) for c in coords]
    if not any(hasattr(c, "has") and c.has(IndirectAccess) for c in coords_sub):
        return None
    stride_idx = _indirect_stride_idx(coords_sub, access_subs)
    if stride_idx is None:
        return None
    indirect_device_pos = len(stl.stride_map) - 1 - stride_idx
    if _dim_order_is_compliant(stl, stride_idx):
        return None
    new_stl = _ia_required_stl(
        stl, stride_idx, buf.get_layout(), dep, op, access_subs, sizes
    )
    logger.info(
        "nonstick_dim_order: gather IA constraint on %s — indirect dim %d -> pos 0",
        buf.get_name(),
        indirect_device_pos,
    )
    return new_stl, {0}


def _compute_gather_index_constraint(
    buf: Any,
    dep: MemoryDep,
    sizes: Any,
) -> tuple[SpyreTensorLayout, set[int]] | None:
    """Put the device dims a gather's index read holds constant outermost.

    Reading one row of a default-layout ``[R, T]`` index (``idx[r]``) leaves
    the row dim, at a constant coordinate, between the stick-block dim and the
    stick dim of T. compute_indirect_max_dim_sizes then gives the walked dim the
    index's stick count instead of 1 (for a 2-D table, at least), and the gather
    reads the wrong indices (torch-spyre#7140). Once that is fixed, this
    constraint and the relayout copy it costs a graph input can go.

    Returns (new_stl, pinned positions), or None if no non-unit constant dim
    lies inside a non-unit walked one.
    """
    stl = _buf_stl(buf)
    if stl is None:
        return None
    try:
        # No op=: trip counters stay symbolic, so a dim only a tiling loop
        # walks counts as walked and is left alone (such a loop is rejected by
        # SpyreKernel._check_indirect_index_step instead). Pinning them to trip
        # zero would change which gathers this constraint covers.
        coords = device_coordinates(stl, dep, sizes)
    except Unsupported:
        return None
    stick_pos = len(coords) - 1
    if not coords[stick_pos].free_symbols:
        return None
    held = [i for i in range(stick_pos) if not coords[i].free_symbols]
    walked = [i for i in range(stick_pos) if coords[i].free_symbols]
    size = stl.device_size
    if not any(w < h and size[w] > 1 and size[h] > 1 for h in held for w in walked):
        return None
    logger.info(
        "nonstick_dim_order: gather index constraint on %s — constant dims %s "
        "outermost",
        buf.get_name(),
        held,
    )
    return _permute_stl(stl, held + walked + [stick_pos]), set(range(len(held)))


def _apply_gather_ia_constraints(
    op: ComputedBuffer,
    index_names: set[str],
    access_subs: Any,
    sizes: Any,
    seen: set[tuple[str, str]],
    pinned_dims: dict[str, set[int]],
    log: dict[str, SpyreTensorLayout],
) -> None:
    """Apply gather-IA constraints for all value-tensor and index deps of op.

    For each dep whose buffer has an indirectly-indexed device coordinate,
    rotates the buffer's layout so the indirect dim is at device position 0.
    An index buffer gets the dims its read holds constant outermost (see
    _compute_gather_index_constraint).
    Graph inputs are recorded as _DeferredReorder entries (cannot update
    committed_stl in place). ComputedBuffers are rotated immediately.
    ComputedBuffers without committed_stl were never restickified to a Spyre
    layout by optimize_restickify_locations, so no constraint applies; skipped.
    """
    for dep in op.get_read_writes().reads:
        if not isinstance(dep, MemoryDep):
            continue
        key = (dep.name, op.get_name())
        if key in seen:
            continue
        seen.add(key)
        buf = V.graph.get_buffer(dep.name)
        result = _compute_gather_ia_constraint(buf, dep, op, sizes, access_subs)
        # The value-tensor constraint wins: an index that is itself gathered (a
        # nested gather) and relaid out for that does not get the index one.
        if result is None and dep.name in index_names:
            result = _compute_gather_index_constraint(buf, dep, sizes)
        if result is None:
            continue
        new_stl, pinned = result
        if not isinstance(buf, ComputedBuffer):
            # Graph input: cannot update committed_stl in place —
            # record for execution by reorder_nonstick_dims_mutation.
            # Pinned positions not recorded: _apply_perf_reorders excludes
            # graph inputs by name, so they are never candidates for phase 2.
            V.graph.nonstick_deferred.append(
                _DeferredReorder(op, dep.name, new_stl, "copy")
            )
        else:
            if not hasattr(buf, "committed_stl"):
                continue
            if not _is_permutation_of(buf.committed_stl, new_stl):
                # A re-tile moves bytes: copy rather than relabel.
                V.graph.nonstick_deferred.append(
                    _DeferredReorder(op, dep.name, new_stl, "copy")
                )
                continue
            buf.committed_stl = new_stl
            log[buf.get_name()] = new_stl
            pinned_dims.setdefault(buf.get_name(), set()).update(pinned)


def _apply_scatter_ia_constraint(
    op: ComputedBuffer,
    output_names: set[str],
    pinned_dims: dict[str, set[int]],
) -> None:
    """Apply the scatter-IA constraint for a mutation scatter op.

    Resolves the mutation destination buffer, checks the IA constraint, records
    a _DeferredReorder for execution by reorder_nonstick_dims_mutation, and
    updates pinned_dims so phase 2 does not clobber the constrained position.
    Does not update committed_stl — the destination layout must remain as-is
    until finalize_layouts so that _insert_mutation_relayout_copy sees the
    original layout.
    """
    target = op.layout.target
    while isinstance(target, (ReinterpretView, TensorBox, StorageBox)):
        target = target.data
    dest_buf = target if isinstance(target, (ComputedBuffer, InputBuffer)) else None
    if dest_buf is None:
        return
    result = _try_scatter_ia_constraint(dest_buf, op)
    if result is None:
        return
    new_stl, pinned = result
    # Do NOT update dest_buf.committed_stl here: the scatter destination's
    # layout transformation is applied at phase 2 via
    # _insert_mutation_relayout_copy, which needs to see the original
    # (pre-rotation) target layout from finalize_layouts. Updating
    # committed_stl now would cause finalize_layouts to create a
    # FixedTiledLayout with the rotated STL, making
    # _insert_mutation_relayout_copy a no-op copy.
    dest_stl = _buf_stl(dest_buf)
    pinned_dims.setdefault(dest_buf.get_name(), set()).update(pinned)
    if (
        dest_stl is not None
        and _is_permutation_of(dest_stl, new_stl)
        and _can_mutate_producer_in_place(dest_buf, output_names)
    ):
        V.graph.nonstick_deferred.append(
            _DeferredReorder(op, dest_buf.get_name(), new_stl, "producer_rewrite")
        )
    else:
        V.graph.nonstick_deferred.append(
            _DeferredReorder(op, dest_buf.get_name(), new_stl, "copy")
        )


def _apply_correctness_constraints(
    graph: GraphLowering, log: dict[str, SpyreTensorLayout]
) -> dict[str, set[int]]:
    """Apply the gather-IA, gather index and scatter-IA constraints to the graph.

    Returns pinned_dims: a map from buffer name to device positions that phase 2
    must not clobber. Appends to V.graph.nonstick_deferred with deferred reorder
    work for graph inputs and scatter mutation destinations.
    Precondition: V.graph.nonstick_deferred is already initialised by the caller.
    """
    pinned_dims: dict[str, set[int]] = {}
    seen: set[tuple[str, str]] = set()
    output_names = set(graph.get_output_names())
    # Backward walk: consumers are visited before their producers, so all
    # downstream constraints are recorded before a producer's layout is rotated.
    for op in reversed(flat_view(graph.operations)):
        if not isinstance(op, ComputedBuffer):
            continue
        if not hasattr(op, "data"):
            continue

        if not isinstance(op.data, Scatter):
            load = indirect_info_from_op(op).load
            if load.names:
                _apply_gather_ia_constraints(
                    op,
                    set(load.names),
                    load.markers,
                    load.sizes,
                    seen,
                    pinned_dims,
                    log,
                )
        if isinstance(op.data, Scatter) and isinstance(
            op.layout, MutationLayoutSHOULDREMOVE
        ):
            _apply_scatter_ia_constraint(op, output_names, pinned_dims)
    return pinned_dims


def _try_apply_flat_projection(
    buf: ComputedBuffer,
    op: ComputedBuffer,
    log: dict[str, SpyreTensorLayout],
) -> bool:
    """Apply flat-M projection to buf as an activation input to op.

    Returns True and updates buf.committed_stl and log[buf.get_name()] if the
    projection applies. Returns False and modifies nothing otherwise.
    Returns False immediately if buf is not a read dependency of op.
    """
    if not hasattr(buf, "committed_stl"):
        return False
    name = buf.get_name()
    x_dep = next(
        (
            d
            for d in op.get_read_writes().reads
            if isinstance(d, MemoryDep) and d.name == name
        ),
        None,
    )
    if x_dep is None:
        return False
    flat_stl = _try_flat_m_projection(buf, x_dep, op)
    if flat_stl is None:
        return False
    old_device_size = list(buf.committed_stl.device_size)
    buf.committed_stl = flat_stl
    log[name] = flat_stl
    logger.info(
        "nonstick_dim_order: flat-M projection on %s — %s -> %s",
        name,
        old_device_size,
        list(flat_stl.device_size),
    )
    return True


def _apply_matmul_perf_reorder(
    buf: ComputedBuffer,
    pinned: set[int],
    log: dict[str, SpyreTensorLayout],
) -> None:
    """Promote the widest nonstick loop variable in buf to improve read locality.

    Respects pinned device positions set by _apply_correctness_constraints so
    that correctness constraints are never displaced. Updates buf.committed_stl
    in place when a beneficial swap exists; does nothing if no improvement is
    found or buf has no committed_stl.
    """
    reordered_stl = _try_matmul_perf_reorder(buf, pinned)
    if reordered_stl is not None:
        buf.committed_stl = reordered_stl
        log[buf.get_name()] = reordered_stl
        logger.info("nonstick_dim_order: reordered %s", buf.get_name())


def _apply_perf_reorders(
    graph: GraphLowering,
    pinned_dims: dict[str, set[int]],
    log: dict[str, SpyreTensorLayout],
) -> None:
    """Apply flat-M projection and matmul perf reorder to matmul input buffers.

    Respects pinned_dims from _apply_correctness_constraints. Graph inputs are
    excluded by name; only ComputedBuffers with committed_stl are processed.
    When config.ndo_matmul_output_reorder is set, also attempts to reorder the
    matmul's own output buffer (but never flat-M projects it — that is only for
    activation inputs).
    """
    graph_inputs = set(V.graph.graph_input_names)

    # QFP8WT K constraint: a batchmatmulfp8 knows which dim of its QFP8WT
    # weight is K (its reduction variable), so the weight's producer layout is
    # reordered to put K directly outside the stick, where readers take it.
    _apply_qfp8wt_k_constraint(graph, log, pinned_dims)

    already_reordered: set[str] = set()
    # Backward walk: each matmul is visited before its producer inputs, so
    # flat-M projection decisions are made at the consumer before inspecting
    # the producer's layout.
    for op in reversed(flat_view(graph.operations)):
        if not isinstance(op, ComputedBuffer):
            continue
        if not hasattr(op, "data"):
            continue
        if not (
            isinstance(op.data, Reduction)
            and op.data.reduction_type in MATMUL_REDUCTION_OPS
        ):
            continue
        bufs_to_reorder = [
            V.graph.get_buffer(dep.name)
            for dep in op.get_read_writes().reads
            if isinstance(dep, MemoryDep)
            and dep.name not in graph_inputs
            and isinstance(V.graph.get_buffer(dep.name), ComputedBuffer)
        ]
        if config.ndo_matmul_output_reorder:
            bufs_to_reorder.append(op)
        for buf in bufs_to_reorder:
            name = buf.get_name()
            # Process each buffer at most once; when a buffer feeds multiple
            # matmuls, the last matmul in program order (encountered first
            # in this reversed traversal) determines the reorder.
            if name in already_reordered:
                continue
            already_reordered.add(name)
            pinned = pinned_dims.get(name, set())
            # The matmul's own output is never a flat-M projection target
            # (only activation inputs qualify).
            if buf is not op and _try_apply_flat_projection(buf, op, log):
                continue
            _apply_matmul_perf_reorder(buf, pinned, log)


def reorder_nonstick_dims(graph: GraphLowering) -> None:
    """Reorder non-stick dims for correctness then performance.

    Must run after optimize_restickify_locations and before finalize_layouts.

    Side effects:
      V.graph.nonstick_reorder_log  — map of buffer name -> final STL for
                                      each buffer whose layout was changed.
      V.graph.nonstick_deferred     — list[_DeferredReorder] consumed by
                                      reorder_nonstick_dims_mutation.
    """
    V.graph.nonstick_deferred = []
    log: dict[str, SpyreTensorLayout] = {}
    pinned_dims = _apply_correctness_constraints(graph, log)
    _apply_perf_reorders(graph, pinned_dims, log)
    V.graph.nonstick_reorder_log = log


def _can_mutate_producer_in_place(value_buf, output_names: set[str]) -> bool:
    """Check if a value buffer's producer layout can be rewritten in place.

    Producer layout can be rewritten if the buffer is a ComputedBuffer (not
    a graph input), not a mutation layout, and not a graph output. Multiple
    consumers are fine — we're rewriting the producer's output, which all
    consumers will see.
    """
    if not isinstance(value_buf, ComputedBuffer):
        return False
    if isinstance(value_buf.layout, MutationLayoutSHOULDREMOVE):
        return False
    if value_buf.get_name() in output_names:
        return False
    return True


def _rewrite_producer_layout(value_buf, required_stl: SpyreTensorLayout) -> None:
    value_buf.layout = _fixed_tiled(value_buf.get_layout(), required_stl)
    logger.info(
        "nonstick_dim_order: rewrote producer %s layout in place -> %s",
        value_buf.get_name(),
        list(required_stl.stride_map),
    )


def _insert_mutation_relayout_copy(
    graph: GraphLowering,
    mutation_op: ComputedBuffer,
    required_stl: SpyreTensorLayout,
) -> None:
    """Insert copy-in / retarget / copy-back for a scatter mutation op.

    required_stl is the layout the destination must have for the scatter to be
    hardware-compliant. Determined by reorder_nonstick_dims (phase 1).
    Uses buf_tmp as the metadata source for copy-back to avoid inheriting the
    index tensor dependency from the scatter op.
    """
    target_name, target_buf = _resolve_mutation_target(mutation_op)
    if target_buf is None:
        raise AssertionError(
            f"mutation target resolved to None for {mutation_op.get_name()}"
        )
    target_layout = target_buf.get_layout()
    if target_layout is None:
        raise AssertionError(
            f"mutation target {target_name!r} has None layout for {mutation_op.get_name()}"
        )
    assert isinstance(target_layout, FixedTiledLayout), (
        f"expected FixedTiledLayout on mutation target {target_name!r}, "
        f"got {type(target_layout).__name__}"
    )

    buf_tmp_layout = _fixed_tiled(target_layout, required_stl)
    orig_stl_layout = target_layout

    # Step 1: copy-in: target (current layout) -> buf_tmp (required_stl).
    _, buf_tmp = _create_restickify_node(
        RestickifyArgInfo(
            arg_name=target_name,
            dep_index=None,
            occurrence=0,
            target_layout=buf_tmp_layout,
        ),
        mutation_op,
    )
    buf_tmp_name = buf_tmp.get_name()
    buf_tmp._input_layout_overrides = {target_name: orig_stl_layout}

    # Step 2: retarget the mutation to buf_tmp, preserving any slice offset.
    mutation_name = mutation_op.get_name()
    original_layout = mutation_op.layout
    assert isinstance(original_layout, MutationLayoutSHOULDREMOVE)
    slice_layout = original_layout.target.get_layout()
    # buf_tmp carries the shape the write index uses, so retarget the mutation
    # whenever the view's shape or offset differs from buf_tmp's.
    slice_size = [concretize_expr(x) for x in slice_layout.size]
    tmp_size = [concretize_expr(x) for x in buf_tmp.get_layout().size]
    if (
        isinstance(original_layout.target, ReinterpretView) and slice_layout.offset != 0
    ) or slice_size != tmp_size:
        mutation_op.layout = MutationLayoutSHOULDREMOVE(
            ReinterpretView(data=StorageBox(buf_tmp), layout=slice_layout)
        )
    else:
        mutation_op.layout = MutationLayoutSHOULDREMOVE(buf_tmp)

    operations = flat_view(graph.operations)
    move_before(operations, mutation_op, buf_tmp)

    # Step 3: copy-back: buf_tmp (required_stl) -> target_buf (original layout).
    buf_copyback_layout = _fixed_tiled(target_layout, required_stl)
    _, buf_copyback = _create_restickify_node(
        RestickifyArgInfo(
            arg_name=buf_tmp_name,
            dep_index=None,
            occurrence=0,
            target_layout=buf_copyback_layout,
        ),
        buf_tmp,  # use buf_tmp as metadata source, not mutation_op
    )
    buf_copyback.layout = MutationLayoutSHOULDREMOVE(target_buf)
    # Right after the mutation op, in the list that holds it: a flat index past the
    # last op of a loop body would put the copy outside the loop.
    move_after(operations, mutation_op, buf_copyback)

    # A loop-carried destination changes on every trip, even though its base
    # address is fixed. Both full-buffer copies must stay inside the scatter's
    # loop so other carry readers observe the preceding iteration's updates.
    for copy_op in (buf_tmp, buf_copyback):
        join_consumer_loops(copy_op, mutation_op, tiled=False)

    logger.info(
        "nonstick_dim_order: inserted mutation relayout copy for %s "
        "(copy-in %s -> %s, copy-back %s -> %s)",
        mutation_name,
        target_name,
        buf_tmp_name,
        buf_tmp_name,
        target_name,
    )


def _index_scan_order_stl(
    stl: SpyreTensorLayout,
    coords: list[sympy.Expr],
    scan_syms: set[sympy.Symbol],
) -> SpyreTensorLayout | None:
    """Layout that puts the device dims carrying each scan symbol in host order.

    ``coords`` are the device coordinates of the read. A read through a view
    that merges host dims spreads the one loop variable over several device
    dims, each holding the digits of one merged host dim, and the host stride
    of a device dim (``stride_map``) says how significant its digits are. The
    dims are in host order when the more significant one is the outer one.
    The dims of one symbol trade places among themselves only, so every other
    device dim, the stick included, stays where it is. Returns None when they
    are in host order already.
    """
    order = list(range(len(stl.device_size)))
    # A stick can span several device dims (#6845).
    sticks = set(stick_dims(stl)) or {len(order) - 1}
    for scan_sym in sorted(scan_syms, key=str):
        positions = [
            i
            for i in range(len(order))
            if i not in sticks and scan_sym in coords[i].free_symbols
        ]
        by_significance = sorted(positions, key=lambda i: -stl.stride_map[i])
        for slot, source in zip(positions, by_significance):
            order[slot] = source
    if order == list(range(len(order))):
        return None
    return _permute_stl(stl, order)


def _device_layout(buf) -> SpyreTensorLayout | None:
    """The device layout ``buf`` is committed to, or None before it has one."""
    layout = buf.get_layout()
    if isinstance(layout, MutationLayoutSHOULDREMOVE):
        layout = layout.real_layout()
    return layout.device_layout if isinstance(layout, FixedTiledLayout) else None


def _index_scan_syms(
    op: ComputedBuffer, reads: list[MemoryDep], out_dep: MemoryDep
) -> set[sympy.Symbol]:
    """The loops whose elements the kernel of ``op`` numbers by counting.

    - topkindex returns the count of the element it picks along the reduced dim.
    - keep_by_index and mask_by_index compare the count along the searched dim
      with the indices they are given (``index_masking_search_axis``, as work
      division finds it). The indices operand is the read that carries the
      reduced K.

    Empty for every other op. A scan is not one of them: it runs along one
    device dim, so host order does not help a scanned dim held on several.
    """
    if not isinstance(op.data, Reduction):
        return set()
    if op.data.reduction_type == TOPK_INDEX_OP:
        return {find_reduction_var(reads, out_dep)}
    if op.data.reduction_type in INDEX_MASKING_OPS:
        reduced = reduced_loop_vars(reads, out_dep)
        indices = [dep for dep in reads if dep.index.free_symbols & reduced]
        out_stl = _device_layout(op)
        if len(indices) != 1 or out_stl is None:
            raise Unsupported(
                f"{op.get_name()} ({op.data.reduction_type}): cannot tell the "
                f"searched dim from reads {[dep.name for dep in reads]}"
            )
        index_stl = _device_layout(V.graph.get_buffer(indices[0].name))
        if index_stl is None:
            raise Unsupported(
                f"{op.get_name()} ({op.data.reduction_type}): indices operand "
                f"{indices[0].name} has no device layout"
            )
        search_axis = index_masking_search_axis(
            device_coordinates(out_stl, out_dep, None, op=op),
            device_coordinates(index_stl, indices[0], None, op=op),
            out_dep.ranges,
        )
        return set() if search_axis is None else {search_axis}
    return set()


def _enforce_index_scan_order(graph: GraphLowering) -> None:
    """Give every kernel that counts along a dim an input it scans in host order.

    The topkindex kernel numbers the elements of the reduced dim by counting as
    it scans them, and it scans the device dims of its input outermost first.
    For a reduced dim that is one device dim the count is the host index. A
    view that merges host dims puts it on several, and where the device layout
    holds them in another order than the host does (float16 ``[2, 4, 256]`` is
    laid out with host dim 1 outside host dim 0) the count is a permutation of
    the host index: ``view(8, 256)`` over dim 0 returns ``b * 2 + a`` for row
    ``a * 4 + b`` (#6880). Describing the same memory to the kernel in another
    dim order does not change its scan, so the input is copied to a layout
    that holds those dims in host order. The same holds for the other kernels
    that count along a dim (``_index_scan_syms``).

    Checked here, after insert_restickify, on the layout the op reads in the
    end: a restickify of the input may already have changed it.

    The input is always copied, and the copy is of its whole buffer:
    - An input this graph computes, with no other reader that needs its order,
      could be given the host order where it is written, at no cost, as a
      gather's value tensor is in ``reorder_nonstick_dims``. Not done yet.
    - A view of part of a larger buffer pays for the whole of it.
    The layout search does not see the copy, as it is added after it.
    """
    operations = flat_view(graph.operations)
    # A copy, as insert_restickify_on_node_inputs edits operations.
    for op in list(operations):
        if not isinstance(op, ComputedBuffer):
            continue
        read_writes = op.get_read_writes()
        out_dep = next(iter(read_writes.writes), None)
        reads = [d for d in read_writes.reads if isinstance(d, MemoryDep)]
        if out_dep is None or not reads:
            continue
        scan_syms = _index_scan_syms(op, reads, out_dep)
        if not scan_syms:
            continue
        required: dict[str, FixedTiledLayout] = {}
        for dep in reads:
            if not dep.index.free_symbols & scan_syms:
                continue
            layout = graph.get_buffer(dep.name).get_layout()
            if isinstance(layout, MutationLayoutSHOULDREMOVE):
                layout = layout.real_layout()
            if not isinstance(layout, FixedTiledLayout):
                raise Unsupported(
                    f"{op.get_name()} counts along a dim of {dep.name}, which has "
                    f"no device layout to check the order of that dim in"
                )
            stl = layout.device_layout
            required_stl = _index_scan_order_stl(
                stl, device_coordinates(stl, dep, None, op=op), scan_syms
            )
            if required_stl is None:
                continue
            if stl.device_dtype not in RESTICKIFY_SUPPORTED_DEVICE_DTYPES:
                raise Unsupported(
                    f"{op.get_name()} counts along a dim of {dep.name} that a view "
                    f"merging dims holds out of host order on the device, and a "
                    f"{stl.device_dtype} tensor cannot be copied into host order"
                )
            previous = required.setdefault(dep.name, _fixed_tiled(layout, required_stl))
            if previous.device_layout != required_stl:
                raise Unsupported(
                    f"{op.get_name()} counts along a dim of {dep.name} through "
                    f"two views that need it in different orders on the device"
                )
            logger.info(
                "nonstick_dim_order: copying %s into host order for %s: %s -> %s",
                dep.name,
                op.get_name(),
                list(stl.stride_map),
                list(required_stl.stride_map),
            )
        if required:
            insert_restickify_on_node_inputs(
                op,
                [
                    RestickifyArgInfo(
                        arg_name=name,
                        dep_index=None,
                        occurrence=0,
                        target_layout=target_layout,
                    )
                    for name, target_layout in required.items()
                ],
                operations,
            )


def reorder_nonstick_dims_mutation(graph: GraphLowering) -> None:
    """Execute deferred dim-order reorders recorded by reorder_nonstick_dims.

    Runs after insert_restickify when every buffer has a committed FixedTiledLayout.
    Iterates V.graph.nonstick_deferred and inserts copy nodes or rewrites producer
    layouts as decided by phase 1. Then gives each kernel that counts along a dim
    an input it scans in host order (``_enforce_index_scan_order``).
    """
    for entry in getattr(V.graph, "nonstick_deferred", []):
        buf = graph.try_get_buffer(entry.buf_name)
        # insert_restickify also rebuilds ops between the two phases, without
        # redirect_deferred_reorders, so take the instance the graph holds now.
        op = graph.try_get_buffer(entry.op.get_name())
        if buf is None or op is None:
            continue
        entry = entry._replace(op=op)
        if entry.kind == "producer_rewrite":
            _rewrite_producer_layout(buf, entry.required_stl)
        elif entry.kind == "copy":
            if isinstance(entry.op.layout, MutationLayoutSHOULDREMOVE) and (
                entry.required_stl.element_arrangement == ElementArrangement.QFP8WT
            ):
                # QFP8WT EA: the scatter source and destination share a physical
                # element layout (2D-stick) that cannot be transcoded by a plain
                # byte-copy restickify.  Instead, rewrite the
                # mutation target's layout in-place to the required (rotated) STL so
                # the scatter writes directly into the target buffer with the correct
                # 2D-stick addressing — no copy-in / copy-back needed.
                #
                # For graph inputs, try_get_buffer returns TensorBox(StorageBox(buf))
                # which has no writable .layout.  Unwrap to reach the InputBuffer.
                real_buf = buf
                if isinstance(real_buf, TensorBox) and isinstance(
                    real_buf.data, StorageBox
                ):
                    real_buf = real_buf.data.data
                if entry.buf_name in graph.graph_inputs:
                    # The caller's tensor keeps the layout it was allocated
                    # with, so the scatter must be compiled against exactly it.
                    caller_layout = _real_layout(buf)
                    if (
                        isinstance(caller_layout, FixedTiledLayout)
                        and caller_layout.device_layout != entry.required_stl
                    ):
                        raise Unsupported(
                            f"QFP8WT scatter into graph input {entry.buf_name} "
                            f"needs layout {entry.required_stl}, but the tensor "
                            f"was allocated as {caller_layout.device_layout}"
                        )
                _rewrite_producer_layout(real_buf, entry.required_stl)
            elif isinstance(entry.op.layout, MutationLayoutSHOULDREMOVE):
                _insert_mutation_relayout_copy(graph, entry.op, entry.required_stl)
            else:
                layout = _real_layout(buf)
                if isinstance(layout, FixedTiledLayout):
                    required_layout = _fixed_tiled(layout, entry.required_stl)
                    _insert_relayout_copy(graph, entry.op, buf, required_layout)
    _enforce_index_scan_order(graph)
