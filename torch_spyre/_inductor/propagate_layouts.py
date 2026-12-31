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


from collections import Counter
from typing import AbstractSet, NamedTuple

import logging
import math

import sympy
import torch
from .logging_utils import get_inductor_logger
from torch._inductor.ir import (
    ComputedBuffer,
    DeviceCopy,
    ExternKernel,
    FallbackKernel,
    FixedLayout,
    IndexPutFallback,
    InputBuffer,
    Layout,
    MutableBox,
    MutationLayoutSHOULDREMOVE,
    MultiOutput,
    NoneLayout,
    ReinterpretView,
    Operation,
    Pointwise,
    Reduction,
    Scan,
    Scatter,
    ScatterFallback,
    StorageBox,
    TensorBox,
    _CollectiveKernel,
)
from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.scheduler import FusedSchedulerNode, SchedulerNode
from torch._inductor.utils import ceildiv
from torch._inductor.virtualized import V
from torch._ops import OpOverload

from . import config
from torch_spyre._C import (
    DataFormats,
    ElementArrangement,
    SpyreTensorLayout,
    get_device_dtype,
    get_elem_in_stick,
)
from .dtype_ops import (
    bool_equivalent_dtype,
    bool_layout_dtype,
    resolve_output_formats,
    DtypeOpTable,
)
from .errors import Unsupported
from .sharded_hbm import (
    check_sharded_input,
    graph_placements,
    graph_replicas,
    placement_from_tensor,
    replica_from_tensor,
)
from .constants import (
    BATCH_MATMUL_OP,
    BATCH_MATMUL_FP8_OP,
    CONV2D_FWD_OP,
    COPY_BACK_CANDIDATE_ATTR,
    DEVICE_NAME,
    ELIDED_COPY_BACK_ATTR,
    is_fp32_held_index,
    MASK_BY_INDEX_OP,
    MATMUL_REDUCTION_OPS,
    REDUCTIONS_NON_STICK_DIM_ONLY,
    STAGGERED_EAS,
)
from .ir import (
    FixedTiledLayout,
    AllToAllKernel,
    BroadcastKernel,
    SpyreCollectiveKernel,
    SpyreConstantFallback,
    SpyreEmptyFallback,
    SpyreArangeFallback,
)
from .loop_node import (
    OpsView,
    all_ops,
    flat_view,
    remove_op,
)
from .padding import carry_input_padding
from .pass_utils import (
    collapse_valid_elements,
    compute_restickify_target_layout,
    compute_size1_restickify_layout,
    compute_size1_restickify_target,
    concretize_expr,
    dense_relocation_serves_read,
    find_matmul_generated_var,
    find_reduction_var,
    forward_valid_elements,
    get_matmul_m_size,
    get_matmul_n_size,
    identify_matmul_inputs,
    host_coordinates,
    device_coordinates,
    try_device_coordinates,
    indirect_info_from_op,
    is_scan,
    is_index_masking_op,
    is_stick_expr_offset_free,
    is_topk,
    iter_var_id,
    non_stick_reduction_vars,
    output_is_indirectly_mutated,
    op_read_writes,
    scan_axis,
    scan_var_from_coordinates,
    sparse_stl_from_host,
    sparse_stl_from_sizes_strides,
    sparse_target_for_unservable_read,
)
from .optimize_restickify import AllSameNode, AnyInNode, FixedInOutNode
from .split_multi_ops import lone_cast_target
from .views import compute_coordinates, matching_dim

# ---------------------------------------------------------------------------
# TODO(issue#1371): once SpyreTensorLayout is migrated to c10::SymInt, all
# concretize_expr calls in this file can be removed.
# ---------------------------------------------------------------------------

logger = get_inductor_logger("propagate_layouts")


prims = torch.ops.prims
aten = torch.ops.aten
spyreop = torch.ops.spyre


class PropArg(NamedTuple):
    """Input arg during layout propagation.

    layout is the host FixedLayout (may not be FixedTiledLayout until finalize_layouts).
    layouts is the set of candidate device layouts being propagated.
    """

    dep: MemoryDep
    layout: FixedLayout
    layouts: list[SpyreTensorLayout]


def _get_prop_args(reads, strict: bool = True) -> list[PropArg]:
    # Local to this pass — the FixedLayout/FixedTiledLayout ambiguity only exists
    # during propagation and should not infect downstream passes.
    res: list[PropArg] = []
    for arg in reads:
        if isinstance(arg, MemoryDep):
            buf = V.graph.get_buffer(arg.name)
            layout = buf.get_layout()
            # Skip 0-d scalar constants — they have no meaningful STL to propagate.
            if isinstance(buf, SpyreConstantFallback) and not layout.size:
                continue
            # SpyreEmptyFallback has no device layout until its mutation writers
            # have run. If it already has .layouts (assigned by the SpyreEmptyFallback
            # branch below), include it as a normal input so downstream consumers
            # (e.g. mul reading the mutation target buffer) see the stick constraint.
            if isinstance(buf, SpyreEmptyFallback) and not hasattr(buf, "layouts"):
                continue
            if hasattr(buf, "layouts"):
                res.append(PropArg(arg, layout, list(buf.layouts)))
            else:
                if not isinstance(layout, FixedTiledLayout):
                    if not strict:
                        continue
                    raise RuntimeError(f"{buf} does not have FixedTiledLayout")
                res.append(PropArg(arg, layout, [layout.device_layout]))
    return res


def same_device_size(t1: torch.dtype, t2: torch.dtype) -> bool:
    return get_elem_in_stick(t1) == get_elem_in_stick(t2)


def _compact_broadcast_device_dims(stl: SpyreTensorLayout) -> SpyreTensorLayout:
    """Remove physical extent from logical stride-zero dimensions.

    The generic layout constructor retains a broadcast dimension's logical
    extent in ``device_size`` even though its zero ``stride_map`` makes every
    access land at coordinate zero.  That needlessly multiplies the allocation
    and span of compiler-generated overlapping buffers such as coarse-tile read
    copies.  Collapse every such non-stick device dimension to one.  The final
    device dimension remains a full hardware stick; making its stride zero is
    enough to represent a broadcast stick.

    Only collapses dimensions whose ``device_size > 1``: a dimension already at
    size 1 needs no rebuild.  This matters for the elided size-1 stride-0
    dimension, which compaction would otherwise rewrite, making the resulting
    layout depend on pass order.  It does not protect the padding gap
    dimension (size 64): that one is safe only because the restickify/clone
    path returns via ``_clone_layout`` before this pass runs.
    """
    device_size = list(stl.device_size)
    stride_map = list(stl.stride_map)
    changed = False
    for dim, stride in enumerate(stride_map):
        if stride != 0:
            continue
        if dim != len(device_size) - 1 and device_size[dim] != 1:
            device_size[dim] = 1
            changed = True
    if not changed:
        return stl
    # Cap each group's count at the product of its new extents.  A collapsed
    # broadcast dim has size 1, so any key containing it is capped to 1.
    new_ve = {
        key: min(val, math.prod(device_size[d] for d in key))
        for key, val in stl.valid_elements.items()
    }
    return SpyreTensorLayout(
        device_size,
        stride_map,
        stl.device_dtype,
        new_ve,
        stl.element_arrangement,
    )


def infer_bool_device_dtype(args: list[PropArg]) -> DataFormats:
    """Infer the on-device format for a torch.bool pointwise output.

    Spyre has no native bool: a bool tensor reuses the physical format of its
    producing operands. fp16 operands produce SEN169_FP16 bool (64 elems/stick);
    fp32 operands produce IEEE_FP32 bool (32 elems/stick). This must match the
    operand format because multi-arg pointwise ops require all args to share the
    same stick element size.

    Type promotion gives numeric operands one format, but not bools: they share a
    dtype whatever their format. ``unify_bool_formats`` widens mixed bool operands
    before this runs. Any mix it leaves is rejected here with Unsupported.
    """
    formats = {stl.device_dtype for arg in args for stl in arg.layouts}
    if len(formats) != 1 or bool_equivalent_dtype(next(iter(formats))) is None:
        raise Unsupported(
            f"torch.bool result from operands with device format(s) {formats}"
        )
    (device_dtype,) = formats
    return device_dtype


def arg_dtype_for_layout(arg: PropArg) -> torch.dtype:
    """Logical dtype whose stick size matches ``arg``'s physical format.

    A torch.bool operand takes it from its producer's format (fp32-backed bools
    hold 32 elements per stick, not the 64 that ``torch.bool`` implies).
    Reads only ``arg.layouts[0]``: both callers handle single-layout operands only.
    """
    if arg.layout.dtype != torch.bool or not arg.layouts:
        return arg.layout.dtype
    return bool_layout_dtype(arg.layouts[0].device_dtype, "operand")


def _compute_dim_order(stick_dim, size, coords):
    """Order dimensions with stick_dim last, placing size-one dimensions to the right to avoid tiling."""
    dim_order = [d for d in range(len(size)) if d != stick_dim and coords[d] != 0]
    dim_order += [d for d in range(len(size)) if d != stick_dim and coords[d] == 0]
    dim_order += [stick_dim]
    return dim_order


def _project_pointwise_dim_order(
    dim_order: list[int], output_rank: int, input_rank: int
) -> list[int]:
    """Project a pointwise output order onto a trailing-aligned input."""
    rank_diff = output_rank - input_rank

    if rank_diff == -1 and dim_order[-1] == -1:
        return dim_order

    if rank_diff >= 0:
        return [
            (d - rank_diff if d != -1 else d)
            for d in dim_order
            if (d >= rank_diff or d == -1)
        ]

    # A loop tile can be a rank-preserving view of a higher-rank backing
    # buffer. Its extra leading axes are fixed by the loop, while the body
    # operates on the trailing axes. Keep those backing axes in the layout
    # permutation and shift the body's order onto the trailing dimensions.
    # The trailing -1 is the sparse-stick marker and must be preserved as-is,
    # not shifted (it is not a dimension index).
    leading = list(range(-rank_diff))
    return leading + [(d - rank_diff if d != -1 else d) for d in dim_order]


def _pick_stick_dim(stick_expr, out_coords) -> int:
    """Map a stick expression to an output dimension index, or -1 if it doesn't survive."""
    maybe = matching_dim(out_coords, stick_expr)
    return -1 if maybe is None else maybe


def _output_stl_from_stick_expr(
    stick_expr, output, output_dep, c_size, c_stride, dtype=None
) -> SpyreTensorLayout | None:
    """If stick_expr is offset-free, build an output STL with it mapped to the right dim.

    Returns None if stick_expr has an offset (caller should fall back to scanning).
    """
    dtype = output.dtype if dtype is None else dtype
    stick_size = get_elem_in_stick(dtype)
    if not is_stick_expr_offset_free(stick_expr, stick_size):
        return None
    out_coords = host_coordinates(output, output_dep, None)
    out_stick_dim = _pick_stick_dim(stick_expr, out_coords)
    return _make_output_stl(
        out_coords, output_dep, c_size, c_stride, out_stick_dim, dtype
    )


def _dims_by_alignment(dims, sizes, stick_size: int) -> tuple[list[int], list[int]]:
    """Split ``dims`` into (aligned, unaligned) by their extent in ``sizes``.

    A caller scans the aligned dims first (no padding needed) and only falls
    back to the unaligned dims when the aligned group yields nothing; the
    unaligned dim it then picks is padded up to a stick boundary later by
    ``insert_restickify_padding`` (See #1756).
    """
    aligned, unaligned = [], []
    for dim in dims:
        if concretize_expr(sizes[dim]) % stick_size == 0:
            aligned.append(dim)
        else:
            unaligned.append(dim)
    return aligned, unaligned


def _make_output_stl(
    out_coords,
    output_dep,
    c_size,
    c_stride,
    stick_dim,
    dtype,
    ea=ElementArrangement.STANDARD,
) -> SpyreTensorLayout | None:
    """Build a candidate output STL with stick_dim last and verify the resulting stick is offset-free.

    Returns None if the resulting stick expression has an offset.
    """
    stick_size = get_elem_in_stick(dtype)
    dim_order = _compute_dim_order(stick_dim, c_size, out_coords)
    stl = SpyreTensorLayout(c_size, c_stride, dtype, dim_order, ea)
    coords = device_coordinates(stl, output_dep, None)
    if is_stick_expr_offset_free(coords[-1], stick_size):
        return stl
    return None


def _make_sparse_output_stl(
    output_dep: MemoryDep,
    c_size: list,
    c_stride: list,
    dtype,
) -> SpyreTensorLayout | None:
    """Build a candidate output STL with a synthetic size-1 stick dim.

    The stick moves onto a dim that does not exist on the host (the ``-1``
    sentinel of ``dim_order``, as in ``sparse_stl_from_host``), so each element
    sits on a stick of its own.  The stick coordinate is then the constant 0,
    which ``is_stick_expr_offset_free`` accepts: an access at any offset reads
    and writes whole sticks.

    That is the last resort for a target whose every real dim yields a stick
    expression with an offset -- a 1-D ``torch.cat`` target, say, whose second
    piece starts mid-stick and which has no other dim to move the stick to
    (issue #3916).  It costs ``stick_size`` times the memory of a dense layout,
    so it is offered only after every real dim has failed.

    The layout itself is built by ``sparse_stl_from_sizes_strides`` in
    pass_utils.py, shared with ``sparse_stl_from_host``, which owns the
    dim_order convention.

    Returns None when the access cannot be coordinatized on the layout at all.
    """
    stl = sparse_stl_from_sizes_strides(c_size, c_stride, dtype)
    coords = try_device_coordinates(stl, output_dep, None)
    if coords is None:
        return None
    if is_stick_expr_offset_free(coords[-1], get_elem_in_stick(dtype)):
        return stl
    return None


def _candidate_output_stls(
    out_coords,
    output_dep: MemoryDep,
    c_size: list,
    c_stride: list,
    skip_stick_expr: sympy.Expr,
    dtype,
    *,
    allow_sparse_stick: bool = False,
) -> list[SpyreTensorLayout]:
    """Enumerate candidate output STLs by trying each dim as the stick.

    Skip the dim that already produces an unsupported stick.  Only real dims
    are offered by default.  ``allow_sparse_stick=True`` additionally offers a
    synthetic size-1 stick dim -- one element per stick, offset-free at any
    access offset (see ``_make_sparse_output_stl`` and issue #3916) -- as a
    last resort for a tensor with no usable real dim (a 1-D target, say).
    It costs ``stick_size`` times the memory, so only ``_find_alt_target_stl``
    opts in, for an internal mutation target whose buffer the compiler
    allocates in the alt layout; a graph input's storage is caller-owned and
    sized for the original layout, so it must not take one.
    """
    skip_dim = _pick_stick_dim(skip_stick_expr, out_coords)

    stick_size = get_elem_in_stick(dtype)
    # Prefer stick-aligned dims; fall back to unaligned dims (padded later by
    # insert_restickify_padding) only when no aligned dim yields a candidate.
    # Size-1 dims come last: one element per stick takes stick_size times the
    # memory, so they are used only when no other dim yields a candidate.
    all_dims = [d for d in range(len(c_size)) if d != skip_dim]
    aligned_dims, unaligned_dims = _dims_by_alignment(all_dims, c_size, stick_size)
    size1_dims = [d for d in unaligned_dims if c_size[d] == 1]
    unaligned_dims = [d for d in unaligned_dims if c_size[d] != 1]
    stls: list[SpyreTensorLayout] = []
    for dims in (aligned_dims, unaligned_dims, size1_dims):
        for d in dims:
            stl = _make_output_stl(out_coords, output_dep, c_size, c_stride, d, dtype)
            if stl is not None:
                stls.append(stl)
        if stls:
            break
    if not stls and allow_sparse_stick:
        # Last resort: a synthetic size-1 stick dim.  Same memory cost as a
        # real size-1 stick dim, but available even when the host shape has no
        # size-1 dim at all.
        sparse = _make_sparse_output_stl(output_dep, c_size, c_stride, dtype)
        if sparse is not None:
            stls.append(sparse)
    return stls


def _compatible_output_stick_exprs(
    stick_expr: sympy.Expr, out_coords, dep: MemoryDep
) -> list[sympy.Expr]:
    """Output stick expressions one input can feed without a restickify.

    ``stick_expr`` is the input's device stick coordinate, ``dep`` its load and
    ``out_coords`` the output's host coordinates. The result starts with
    ``stick_expr`` itself, the preserved layout.

    A stick of constant 0 is a size-1 stick, which says nothing about where the
    output's stick goes. For such an input, the coordinate of each output dim it
    is expanded along is added, e.g. ``d2`` for ``y`` ``[3, 5, 1]`` read through
    ``y.expand(3, 5, 128)``, or both ``d1`` and ``d2`` for ``[3, 1, 1]`` expanded
    to ``[3, 64, 128]``. Every lane of a stick on such a dim needs the same input
    element, which the op broadcasts, so ``stick_compatible`` accepts the pair.

    The consumer picks among the returned sticks, e.g. a full-size operand on the
    expanded last dim or a transposed one on another expanded dim; the size-1
    stick stays for a consumer with a size-1 last dim.
    """
    if stick_expr != 0:
        return [stick_expr]
    in_syms = dep.index.free_symbols
    # An expanded dim is indexed by a variable the input's load lacks, so the
    # input's element does not vary along it. A dim the input does index is left
    # out: a stick there would gather elements from several input sticks.
    expanded_dim_coords = [
        coord for coord in out_coords if coord.is_symbol and coord not in in_syms
    ]
    return [stick_expr, *expanded_dim_coords]


def _check_supported_input_sticks(args: list[PropArg], op_label: str) -> None:
    """Reject fixed-layout ops when any input has a stick expression with a constant offset.

    These ops require a fixed input layout.  An offset stick would need two
    restickify ops — one to remove the offset before the op, and one to restore
    the layout after — which is not yet implemented.
    """
    for i, arg in enumerate(args):
        representable = 0
        for stl in arg.layouts:
            coords = try_device_coordinates(stl, arg.dep, None)
            if coords is None:
                # This candidate layout has a stick expression the backend
                # cannot represent (e.g. floor(var/N) from a cross-stick
                # access). It is not a usable candidate, so skip it rather than
                # aborting — another candidate for this input may be valid.
                continue
            representable += 1
            stick_expr = coords[-1]
            if not is_stick_expr_offset_free(stick_expr, stl.elems_per_stick()):
                raise Unsupported(
                    f"{op_label}: input arg{i} has stick expression with offset "
                    f"{stick_expr!r} (likely from slicing the stick dimension); "
                    f"this op requires a fixed input layout and double-restickify is not yet supported"
                )
        if arg.layouts and representable == 0:
            # Every candidate layout for this input was unrepresentable. This
            # is not fatal here, but the downstream layout selection will fail
            # (generate_stl_with_required_stick raises "cannot restickify any
            # input layout"). Log the more specific cause so that error is
            # easier to diagnose.
            logger.warning(
                "%s: all %d candidate layout(s) of input arg%d have "
                "unrepresentable stick expressions; downstream layout "
                "selection is expected to fail for this op.",
                op_label,
                len(arg.layouts),
                i,
            )


def _device_dims_match_read(
    stl: SpyreTensorLayout, dep: MemoryDep, device_coords: list
) -> bool:
    """Whether each device dim that one loop variable indexes directly is exactly
    as long as that variable's range.

    A tensor declared with ``.to("spyre", dynamic=...)`` and then ``resize_``d
    below its maximum keeps the layout of the maximum: 128 rows of ``[128, 64]``
    fp16 sit in ``[1, 512, 64]``. A rescale keeps every device dim, so an fp32
    conversion would get ``[2, 512, 32]`` for 128 rows, and copying that
    staggered result to the host crashes or returns NaN (#6728). Such a read
    takes the sliced path, which sizes the output from its host size.

    Inside a compile over the declared dim, ``concretize_expr`` resolves the
    range to the declared maximum, so the layout of the maximum still matches
    and is rescaled. A coordinate that is not a bare variable (a tile index
    ``floor(d/64)``, a stick position) is not checked.
    """
    return all(
        stl.device_size[d] == concretize_expr(dep.ranges[c])
        for d, c in enumerate(device_coords[:-1])
        if isinstance(c, sympy.Symbol) and c in dep.ranges
    )


def _can_rescale_input_stl(
    in_layout: FixedLayout,
    output: FixedLayout,
    dep: MemoryDep,
    output_dep: MemoryDep,
    stl: SpyreTensorLayout,
) -> bool:
    """Whether a conversion's output can take ``stl``, its input's layout, rescaled.

    ``rescale_stl_for_dtype`` keeps every device dim of ``stl``, so the conversion
    must traverse its input exactly as it writes its output, and ``stl`` must lay
    out only what it reads. Two reads fail that and take the sliced path:

    - A slice of a wider buffer, e.g. Gemma's ``q_norm``/``k_norm`` upcast of part
      of the fused QKV projection. The inherited row span belongs to the input
      buffer while the elements land in a narrower one. ``compute_coordinates``
      folds that mismatch into the outer coordinate as ``Mod(a*var, b)`` with
      ``a/b = row_out/row_in`` in lowest terms, which either falls outside the
      normalization grammar (``a != 1``, a codegen-time hard error) or addresses
      the wrong sticks (``a == 1``, silently wrong results). The size, index and
      host-coordinate checks catch it, mirroring the identical-access test of the
      general convert path minus the element-width condition.
    - A view keeping a wider buffer's layout, which can pass all of those: eager
      decode passes q as ``qkv[:, :256].view(1, 2, 128)``, whose device dim steps
      both heads and sticks, at ``2*head + floor(elem/64)``. A device coordinate
      over more than one host var catches it.

    A layout with no device dim to count the stick's sticks takes the sliced path
    too, since the rescale has no dim to resize: a ``[16, 4096]`` hidden state
    with its 16 tokens on the stick reads at ``[d1, d0]``. Such a dim's coordinate
    carries the stick var, or is zero for a stick dim no longer than one stick.

    So does a layout longer than the read (``_device_dims_match_read``).
    """
    device_coords = device_coordinates(stl, dep, None)
    stick_vars = device_coords[-1].free_symbols if device_coords else set()
    return (
        list(in_layout.size) == list(output.size)
        and dep.index == output_dep.index
        and host_coordinates(in_layout, dep, None)
        == host_coordinates(output, output_dep, None)
        and _device_dims_match_read(stl, dep, device_coords)
        and all(len(c.free_symbols) <= 1 for c in device_coords)
        and (
            not stick_vars
            or any(
                c.free_symbols & stick_vars or c == sympy.S.Zero
                for c in device_coords[:-1]
            )
        )
    )


def rescale_stl_for_dtype(
    stl: SpyreTensorLayout,
    out_dtype: torch.dtype,
    ea: ElementArrangement,
    host_layout: FixedLayout,
    dep: MemoryDep,
) -> SpyreTensorLayout:
    """Rescale a device layout across a conversion that changes the elements per stick.

    Keeps every device dim of ``stl`` and resizes only the stick (the last device
    dim) and the num-sticks dim, both found from ``dep``'s coordinates. ``dep``
    must read the input exactly as the conversion writes its output; a slice of a
    wider buffer would keep that buffer's ``stride_map``.

    The num-sticks dim's size and ``stride_map`` entry come from the input layout,
    except in two cases the input does not record: a split into more sticks counts
    from the host dim size, and a merge into a single stick takes the host dim
    size as its entry. For example, with a contiguous stick dim::

        conversion    host dim size  in sticks, entry    out sticks, entry
        fp32 -> fp16  20             1, 20               1, 20  (kept)
        fp32 -> fp16  50             2, 32               1, 50  (host dim size)
        fp32 -> fp16  96             3, 32               2, 64
        fp16 -> fp32  40             1, 40               2, 32
        fp16 -> fp32  65             2, 64               3, 32  (not 4)

    The layout holds only the sticks the live elements reach; the rest of the
    stick capacity is ``insert_staggered_ea_padding``'s to add (issue #3999), since
    growing it here would follow the value into every consumer of this STL.

    Every device dim must read at most one host dim, as ``_can_rescale_input_stl``
    ensures; a num-sticks dim folding other host dims is not bounded by its host
    dim size.

    Args:
        stl: Input device layout to rescale.
        out_dtype: Torch dtype of the conversion output.
        ea: ElementArrangement to stamp on the returned layout.
        host_layout: Host layout of the tensor ``stl`` describes.
        dep: The conversion's access to that tensor.
    """
    out_eps = get_elem_in_stick(out_dtype)
    out_device_size = [*stl.device_size[:-1], out_eps]
    out_stride_map = list(stl.stride_map)
    device_coords = device_coordinates(stl, dep, None)
    stick_coord = device_coords[-1] if device_coords else sympy.S.Zero
    stick_vars = stick_coord.free_symbols
    if not stick_vars:
        # A stick holding one element (a size-1 or sparse stick dim) needs no more
        # sticks at any number of elements per stick.
        return SpyreTensorLayout(
            out_device_size,
            out_stride_map,
            get_device_dtype(out_dtype),
            forward_valid_elements(stl),
            ea,
        )

    stick_host_dim = matching_dim(host_coordinates(host_layout, dep, None), stick_coord)
    outer_coords = device_coords[:-1]
    assert all(len(c.free_symbols) <= 1 for c in outer_coords), (stl, dep)
    num_sticks_dim = next(
        (d for d, c in enumerate(outer_coords) if c.free_symbols & stick_vars), None
    )
    if num_sticks_dim is None:
        # A stick dim no longer than one stick never wraps into an outer dim, so
        # the outermost zero coordinate holds its count: ``[1, 64]`` reads at
        # ``[0, 0, d0]``.
        num_sticks_dim = next(
            (d for d, c in enumerate(outer_coords) if c == sympy.S.Zero), None
        )
    if stick_host_dim is None or num_sticks_dim is None:
        # ``_can_rescale_input_stl`` sends a read with no dim to count its sticks
        # down the sliced path.
        # TODO: a stick coordinate whose variable matches no host dim has not been
        # seen; resizing the stick alone could drop elements.
        raise Unsupported(
            f"no num-sticks dim in {list(stl.device_size)} {list(stl.stride_map)} "
            f"for {dep}"
        )

    in_sticks = stl.device_size[num_sticks_dim]
    in_eps = stl.device_size[-1]
    elem_step = stl.stride_map[-1]
    host_dim_size = concretize_expr(host_layout.size[stick_host_dim])

    if out_eps < in_eps:
        # Splitting sticks, where the last input stick may be part-filled:
        # 65 fp16 elements in 2 sticks -> 3 fp32 sticks, not 4.
        out_sticks = ceildiv(host_dim_size, out_eps)
    else:
        # Whole input sticks merge (or keep their width): 3 fp32 sticks -> 2 fp16.
        out_sticks = ceildiv(in_sticks * in_eps, out_eps)

    if out_sticks > 1:
        # The dim steps one output stick: 40 fp16 elements -> 2 fp32, entry 32.
        stride_map_entry = out_eps * elem_step
    elif in_sticks == 1:
        # A single stick's entry never enters an address, so it is kept:
        # 20 fp16 elements in 1 stick -> 1 fp32 stick, entry 20.
        stride_map_entry = stl.stride_map[num_sticks_dim]
    else:
        # Sticks merged into one, whose entry is the host dim size, as
        # ``dim_map_to_stride_map`` writes it: 50 fp32 elements -> entry 50.
        stride_map_entry = host_dim_size * elem_step

    out_device_size[num_sticks_dim] = out_sticks
    out_stride_map[num_sticks_dim] = stride_map_entry
    # Clamp each count to the rescaled capacity of its dims; unchanged otherwise.
    out_valid = {
        key: min(val, math.prod(out_device_size[d] for d in key))
        for key, val in stl.valid_elements.items()
    }
    return SpyreTensorLayout(
        out_device_size, out_stride_map, get_device_dtype(out_dtype), out_valid, ea
    )


def _typecast_layouts(
    output: FixedLayout,
    output_dep: MemoryDep,
    dep: MemoryDep,
    in_layout: FixedLayout,
    stl: SpyreTensorLayout,
    op: "Operation | None" = None,
) -> list[SpyreTensorLayout]:
    """Output STLs of a typecast that changes the elements per stick.

    One candidate per source layout of the input: the input as it stands and,
    where it can be restickified, the input restickified onto each other dim.
    These let a consumer ask for another stick dim, and are the only route for an
    input whose stick starts at a slice offset. The optimizer inserts the
    restickify on the input edge.

    A read the input's layout cannot serve (a reshape that cuts the stick dim off
    a stick boundary, e.g. ``[2, 8, 40]`` read as ``[2, 320]`` at fp16) is handled
    as ``_default_pointwise_layout`` handles it (#6557): the input's stick is first
    relocated densely onto a dim the read leaves alone, and the layouts below are
    derived from that; failing that, the output takes the sparse layout.
    ``compute_restickify_needed`` picks the same targets for the input edge.

    A read that can take the source's layout (``_can_rescale_input_stl``)
    rescales it (``rescale_stl_for_dtype``), keeping all its device dims. A slice
    of a wider buffer cannot, since the source's ``stride_map`` steps through the
    wider buffer: it builds the layout from the output's host size with the
    source's stick dim instead, which may reorder the non-stick device dims. The
    conversion works on whole sticks, so a slice skips a source whose stick it
    starts mid-stick. When it skips one, the input's sparse layout (one element per
    stick, so no offset) is the last source, since two such reads cannot otherwise
    agree on a stick dim (#6239); it costs ``elems_per_stick`` times the input's
    memory.

    Either layout holds only the sticks the live elements reach;
    ``insert_staggered_ea_padding`` adds the rest.
    """
    in_device_coords = try_device_coordinates(stl, dep, None)
    relocated = None
    if in_device_coords is None:
        # As in _default_pointwise_layout: a dense relocation of the stick may
        # serve the read, and the candidates below are then derived from it.
        relocated = (
            None
            if output_is_indirectly_mutated(op)
            else dense_relocation_serves_read(stl, in_layout, dep)
        )
        if relocated is not None:
            stl = relocated
            in_device_coords = try_device_coordinates(stl, dep, None)
    if in_device_coords is None:
        if (
            output.dtype != torch.float8_e4m3fn
            and sparse_target_for_unservable_read(stl, in_layout, dep) is not None
        ):
            # As in _default_pointwise_layout: compute_restickify_needed moves the
            # input to its sparse layout, and the output is sparse on its own host
            # dims. A sparse stick holds one element at any width, so the cast
            # needs no rescale. Not for QFP8CH, whose arrangement a sparse layout
            # does not carry.
            # TODO(#5872): offer this next to the normal candidates, not early.
            return [sparse_stl_from_host(output, output.dtype)]
        # This input layout cannot address the read, e.g. a row read of a layout
        # whose stick runs along the rows; another candidate of the input may.
        return []
    in_stick_expr = in_device_coords[-1]
    input_ea = stl.element_arrangement
    ea_src_dtype = in_layout.dtype
    if ea_src_dtype == torch.bool:
        # The EA map is keyed by logical dtypes; a bool takes its backing format's.
        ea_src_dtype = bool_layout_dtype(stl.device_dtype, "conversion source")
    if output.dtype == torch.float8_e4m3fn:
        out_ea = ElementArrangement.QFP8CH
    else:
        out_ea = DtypeOpTable.ea_map(ea_src_dtype, output.dtype, input_ea)
        # A stick dim with no host dim, or only a size-1 one (0-dim, (1,), (2, 1)),
        # holds a single element at position 0, which every arrangement leaves in
        # place. Staggering is a no-op there and EA in DCI cannot permute.
        # Decide from the read's coordinates, not the input's stride_map: a
        # round-trip conversion rewrites the stride_map entry (#5566).
        if out_ea in STAGGERED_EAS and all(
            concretize_expr(dep.ranges[v]) == 1 for v in in_stick_expr.free_symbols
        ):
            out_ea = ElementArrangement.STANDARD
    c_size = [concretize_expr(s) for s in output.size]
    c_stride = [concretize_expr(s) for s in output.stride]
    out_coords = host_coordinates(output, output_dep, None)

    sources = [stl]
    # ReStickifyOpHBM supports only fp16 and fp32 in the STANDARD arrangement
    # (#5486 added fp32), so the output of a conversion from either cannot be
    # restickified. Add candidates from the input's alternate layouts, so the
    # optimizer restickifies the input just before the conversion instead. Not
    # for a relocated input: the input edge is restickified to the relocation
    # (compute_restickify_needed), so an output derived from any other stick dim
    # could not be fed.
    if (
        relocated is None
        and stl.device_dtype in (DataFormats.SEN169_FP16, DataFormats.IEEE_FP32)
        and input_ea == ElementArrangement.STANDARD
    ):
        in_coords = host_coordinates(in_layout, dep, None)
        # A stick with no variable (a size-1 stick dim) has no host dim to move.
        for target_stick_expr in in_coords if in_stick_expr.free_symbols else []:
            target_vars = target_stick_expr.free_symbols
            # Restickifying onto the input's own stick dim changes nothing.
            if not target_vars or target_vars & in_stick_expr.free_symbols:
                continue
            target_stl = compute_restickify_target_layout(
                stl,
                in_layout,
                target_stick_expr,
                in_coords,
                in_device_coords,
                arg=PropArg(dep, in_layout, [stl]),
            )
            if target_stl is not None:
                sources.append(target_stl)
    layouts: list[SpyreTensorLayout] = []
    sparse_source_added = False
    for source_stl in sources:
        candidate: SpyreTensorLayout | None
        if _can_rescale_input_stl(in_layout, output, dep, output_dep, source_stl):
            # Keeps every device dim of the source; only the elements per stick
            # and the num-sticks count change.
            # TODO(#6238): support slices in rescale_stl_for_dtype, so a sliced read
            # keeps the source's device dims too. Alternatively drop this
            # branch: the host-size layout below is correct for whole reads
            # as well, only it may permute the non-stick device dims.
            candidate = rescale_stl_for_dtype(
                source_stl, output.dtype, out_ea, in_layout, dep
            )
        else:
            # The source's stride_map steps through the wider buffer, so only
            # its stick dim carries over; the non-stick device dims are rebuilt
            # from the output's host size and may come out permuted.
            # A sliced read gets its restickified sources the same way, as far as
            # compute_restickify_target_layout matches its coordinates.
            source_device_coords = try_device_coordinates(source_stl, dep, None)
            if source_device_coords is None:
                continue
            source_stick_expr = source_device_coords[-1]
            if not is_stick_expr_offset_free(
                source_stick_expr, source_stl.elems_per_stick()
            ):
                # No dense candidate comes from a source that starts mid-stick, so
                # two such reads (a slice and the transpose of another) cannot
                # agree on a stick dim. A sparse source (one element per stick)
                # has no offset to start mid-stick, so offer it as a last resort.
                # It costs elems_per_stick times the memory of the input.
                if (
                    not sparse_source_added
                    and relocated is None
                    and stl.device_dtype == DataFormats.SEN169_FP16
                    and input_ea == ElementArrangement.STANDARD
                    and in_stick_expr.free_symbols
                ):
                    sparse_source_added = True
                    sparse_source = compute_size1_restickify_layout(
                        stl,
                        in_layout,
                        host_coordinates(in_layout, dep, None),
                        in_device_coords,
                        arg=PropArg(dep, in_layout, [stl]),
                    )
                    if sparse_source is not None:
                        sources.append(sparse_source)
                continue
            stick_dim = _pick_stick_dim(source_stick_expr, out_coords)
            if source_stick_expr.free_symbols and stick_dim < 0:
                continue
            candidate = _make_output_stl(
                out_coords,
                output_dep,
                c_size,
                c_stride,
                stick_dim,
                output.dtype,
                out_ea,
            )
        if candidate is not None and candidate not in layouts:
            layouts.append(candidate)
    return layouts


def qfp8wt_dim_order(rank: int) -> list[int]:
    """Default host dim order for a QFP8WT tensor [..., K, N]: [K, L0, .., N].

    The 2D stick pairs K with N, but the device layout records only a 1D stick
    of N, so readers (codegen, work division) take K from device coordinate -2.
    This default places host dim -2 there, giving the device order
    [L0, .., N-tile, K, stick]; it assumes the tensor is [..., K, N]. When a
    matmul reads the tensor, nonstick_dim_order takes K from the matmul's
    reduction variable instead and reorders this layout if they disagree.
    Rank 2 stays [0, 1].
    """
    if rank < 2:
        return list(range(rank))
    return [rank - 2, *range(rank - 2), rank - 1]


def _qfp8wt_stl(
    output: FixedLayout,
    in_layout: FixedLayout,
) -> SpyreTensorLayout:
    """Propagate special FP8 tensor with 2D stick [2, 64]

    The QFP8WT weight (KERNEL) tensor requires stick dimensions of [2, 64].  This
    function propagates the output layout for both aligned and unaligned input tensors.

    Outer dimensions and strides are preserved from output layout, with the innermost
    stride always set to 1. For unaligned inputs where input stick size is not a
    multiple of input stick size, the last dimension is padded to the stick size.  For
    aligned inputs, it retains the concrete output size. The device order puts K
    directly outside the stick (see ``qfp8wt_dim_order``).

    Args:
        output: Inductor ``FixedLayout`` for the op's output tensor.
        in_layout: Inductor ``FixedLayout`` for the op's input tensor.
    """
    in_eps = get_elem_in_stick(in_layout.dtype)
    stick_dim_size = concretize_expr(in_layout.size[-1])
    unaligned = stick_dim_size % in_eps
    outer_sizes = [concretize_expr(s) for s in output.size[:-1]]
    outer_strides = [concretize_expr(s) for s in output.stride[:-1]]
    last_dim = in_eps if unaligned > 0 else concretize_expr(output.size[-1])
    c_size = outer_sizes + [last_dim]
    c_stride = outer_strides + [1]
    return SpyreTensorLayout(
        c_size,
        c_stride,
        output.dtype,
        qfp8wt_dim_order(len(c_size)),
        ElementArrangement.QFP8WT,
    )


def _with_input_ea(
    out_stl: SpyreTensorLayout, output_dep: MemoryDep, ea: ElementArrangement
) -> SpyreTensorLayout:
    """``out_stl`` tagged with the staggered ``ea`` when its stick has an order.

    An output stick with no host dim (a broadcast stick), or only size-1 ones,
    holds a lone element that no arrangement moves, and the D2H restore has no
    stick dim to identify ("Unable to determine the stick dimension"), so it stays
    STANDARD. Decided from the access coordinates, not ``stride_map[-1]``, as
    ``_typecast_layouts`` does.
    """
    coords = try_device_coordinates(out_stl, output_dep, None)
    stick_vars = coords[-1].free_symbols if coords else ()
    if any(concretize_expr(output_dep.ranges[v]) > 1 for v in stick_vars):
        return out_stl.with_element_arrangement(ea)
    return out_stl


def _reduction_layout_from_stl(
    op: Operation,
    output: FixedLayout,
    output_dep: MemoryDep,
    dep: MemoryDep,
    in_layout: FixedLayout,
    stl: SpyreTensorLayout,
) -> list[SpyreTensorLayout]:
    """Output STL candidates of a reduction for one candidate input STL.

    Tries to preserve the input layout first (mapped through the reduction),
    then falls back to scanning alternative input dims. An empty result means
    this candidate cannot produce a supported output layout.
    """
    data = op.data
    # Bool physical format resolution: see bool_layout_dtype's docstring.
    out_dtype_for_layout = (
        bool_layout_dtype(stl.device_dtype)
        if output.dtype == torch.bool
        else output.dtype
    )
    stick_size = get_elem_in_stick(out_dtype_for_layout)

    c_size = [concretize_expr(s) for s in output.size]
    c_stride = [concretize_expr(s) for s in output.stride]

    x_dev_coords = try_device_coordinates(stl, dep, None)
    if x_dev_coords is None:
        # The stick moved to another real dim serves the read densely; derive the
        # output from the read on that layout, as for any other input layout.
        # Probed without indirect_sizes or op, as above; see the note on the same
        # call in _default_pointwise_layout.  The reduced variables must stay off
        # the stick for a prod (#4409): the widest dim the reshape leaves alone is
        # often the reduced one, and the check below would then decline to
        # preserve the layout while the input was still restickified onto it.
        # This site probes without op (above), so the relocation cannot apply
        # output_is_indirectly_mutated itself; it is applied here instead.
        relocated = (
            None
            if output_is_indirectly_mutated(op)
            else dense_relocation_serves_read(
                stl,
                in_layout,
                dep,
                forbidden_stick_syms=non_stick_reduction_vars(
                    data.reduction_type, dep, output_dep
                ),
            )
        )
        if relocated is not None:
            stl = relocated
            x_dev_coords = try_device_coordinates(stl, dep, None)
    if x_dev_coords is None:
        if sparse_target_for_unservable_read(stl, in_layout, dep) is not None:
            # As for a pointwise op below.
            # TODO(#5872): return the sparse output as one candidate next to the
            # normal ones, not early; compute_restickify_needed does not check
            # that its sparse target is stick_compatible with the output.
            return [sparse_stl_from_host(output, out_dtype_for_layout)]
        return []
    x_stick_expr = x_dev_coords[-1]
    reduction_var = next(
        iter(dep.index.free_symbols - output_dep.index.free_symbols), None
    )

    out_coords = host_coordinates(output, output_dep, None)

    # Do not preserve the input layout for reduction ops listed in
    # REDUCTIONS_NON_STICK_DIM_ONLY when reducing along the stick
    # dimension. Those reductions are currently unsupported in the backend.
    # See backend issue #4409.
    if not (
        data.reduction_type in REDUCTIONS_NON_STICK_DIM_ONLY
        and reduction_var in x_stick_expr.free_symbols
    ):
        # Try to preserve input layout. _compatible_output_stick_exprs starts
        # with the preserved stick and, only for a size-1 (expanded) stick,
        # appends one candidate per expanded output dim; reversed() puts those
        # expanded-dim candidates first, since the back-end compiler cannot
        # divide a reduction into a one-element-per-stick output of unaligned
        # width across cores. For an ordinary (non-expanded) stick the list
        # has one element, so reversed() has no effect.
        output_stls = [
            out_stl
            for expr in reversed(
                _compatible_output_stick_exprs(x_stick_expr, out_coords, dep)
            )
            for out_stl in [
                _output_stl_from_stick_expr(
                    expr, output, output_dep, c_size, c_stride, out_dtype_for_layout
                )
            ]
            if out_stl is not None
        ]
        # Reducing a non-stick dim keeps each stick's element order, so a
        # staggered EA on the input still describes the output. When the
        # reduction consumes the stick dim the stagger is gone and the output
        # stays STANDARD. See #5553.
        if (
            stl.element_arrangement in STAGGERED_EAS
            and reduction_var is not None
            and reduction_var not in x_stick_expr.free_symbols
        ):
            output_stls = [
                _with_input_ea(out_stl, output_dep, stl.element_arrangement)
                for out_stl in output_stls
            ]
        if output_stls:
            return output_stls

    # Try alternative layouts when input layout is not supported.
    # Skip the dim already known to produce an unsupported stick.
    in_coords = host_coordinates(in_layout, dep, None)
    skip_in_dim = matching_dim(in_coords, x_stick_expr)

    # Prefer stick-aligned input dims; fall back to unaligned dims (padded
    # later by insert_restickify_padding) only when no aligned dim maps to a
    # supported output stick.
    all_dims = [d for d in range(len(in_layout.size)) if d != skip_in_dim]
    aligned_dims, unaligned_dims = _dims_by_alignment(
        all_dims, in_layout.size, stick_size
    )
    layouts: list[SpyreTensorLayout] = []
    for dims in (aligned_dims, unaligned_dims):
        for in_dim in dims:
            in_coord = in_coords[in_dim]
            # Map input dim to output dim. If input dim carries reduction
            # var, it's collapsed
            if reduction_var is not None and reduction_var in in_coord.free_symbols:
                out_stick_dim = -1
            else:
                out_stick_dim = _pick_stick_dim(in_coord, out_coords)
                if out_stick_dim < 0:
                    continue
            out_stl = _make_output_stl(
                out_coords,
                output_dep,
                c_size,
                c_stride,
                out_stick_dim,
                out_dtype_for_layout,
            )
            if out_stl is not None:
                layouts.append(out_stl)
        if layouts:
            break
    return layouts


def _default_pointwise_layout(
    stl: SpyreTensorLayout,
    dep: MemoryDep,
    in_layout: FixedLayout,
    output: FixedLayout,
    output_dep: MemoryDep,
    aten_op,
    op: "Operation | None" = None,
    retile: bool = False,
) -> list[SpyreTensorLayout]:
    """Output STL candidates for the default single-arg pointwise case.

    Handles dtype-preserving data movement, identity accesses, and the
    stick-expression scan for pointwise ops that matched no special case.
    """
    # For a bool output this op is dtype-preserving data movement or a
    # same-width reinterpret (reshape/transpose/etc); reuse the input STL's
    # physical format directly.
    if output.dtype == torch.int32 and is_fp32_held_index(
        in_layout.dtype, stl.device_dtype
    ):
        # A copy of an fp32-held int32 index keeps the fp32 format.
        out_device_dtype, out_dtype_for_layout = DataFormats.IEEE_FP32, torch.float32
    else:
        out_device_dtype, out_dtype_for_layout = resolve_output_formats(
            output.dtype, stl.device_dtype
        )
    in_dtype_for_layout = (
        bool_layout_dtype(stl.device_dtype, "source")
        if in_layout.dtype == torch.bool
        else in_layout.dtype
    )

    in_coords = host_coordinates(in_layout, dep, None)
    out_coords = host_coordinates(output, output_dep, None)
    is_identity_access = (
        in_coords == out_coords
        and in_layout.size == output.size
        and dep.index == output_dep.index
        and same_device_size(in_dtype_for_layout, out_dtype_for_layout)
    )
    if aten_op is None and not is_identity_access:
        # An op with no origins (e.g. a synthetically-constructed
        # ComputedBuffer like while_loop_bridge.py's carry-snapshot copy)
        # matches no case above and falls through to here regardless of
        # aten_op. The identity-access branch right below is sound for any
        # aten_op (known or None), but the scanning fallback further down
        # (_output_stl_from_stick_expr/_candidate_output_stls) was designed
        # around known aten ops' access patterns, not an arbitrary
        # origins-less op with a real shape/index change. Raise loudly
        # instead of silently computing a layout for an access pattern this
        # fallthrough was never built to handle. See issue #4458.
        raise Unsupported(
            f"layout propagation for a single-arg op with no origins and a "
            f"non-identity access (in_layout={in_layout}, output={output})"
        )
    if is_identity_access and not retile:
        return [
            SpyreTensorLayout(
                stl.device_size,
                stl.stride_map,
                out_device_dtype,
                forward_valid_elements(stl),
                stl.element_arrangement,
            )
        ]

    c_size = [concretize_expr(s) for s in output.size]
    c_stride = [concretize_expr(s) for s in output.stride]
    original_stl = stl
    in_device_coords = try_device_coordinates(stl, dep, None)
    if in_device_coords is None:
        # As in _reduction_layout: a dense relocation of the stick serves the
        # read, so the normal candidates below are derived from it.
        # No indirect_sizes or op here, matching the try_device_coordinates calls
        # around it; compute_restickify_needed probes with both, so the two can
        # pick different targets for a read with indirect symbols. It checks the
        # target it picks against this output (stick_compatible) and reports the
        # restickify infeasible when they disagree, so a mismatch costs a
        # discarded candidate rather than a wrong layout.
        # As at the reduction site: probed without op, so the gate is applied here.
        relocated = (
            None
            if output_is_indirectly_mutated(op)
            else dense_relocation_serves_read(stl, in_layout, dep)
        )
        if relocated is not None:
            stl = relocated
            in_device_coords = try_device_coordinates(stl, dep, None)
    if in_device_coords is None:
        if sparse_target_for_unservable_read(stl, in_layout, dep) is not None:
            # A read the input's layout cannot serve (flattening [8, 65] into
            # [520] splits a stick): compute_restickify_needed moves the input to
            # its sparse layout, and the output is sparse on its own host dims.
            # TODO(#5872): return the sparse output as one candidate next to the
            # normal ones, not early. A rule that also offers a dense output for
            # this read would get a sparse target that cannot feed it, because
            # compute_restickify_needed does not check stick_compatible.
            return [sparse_stl_from_host(output, out_dtype_for_layout)]
        return []
    stick_expr = in_device_coords[-1]
    stick_exprs = _compatible_output_stick_exprs(stick_expr, out_coords, dep)

    # Try to preserve input layout, fall back to scanning all output dims
    output_stls = [
        out_stl
        for expr in stick_exprs
        for out_stl in [
            _output_stl_from_stick_expr(
                expr, output, output_dep, c_size, c_stride, out_dtype_for_layout
            )
        ]
        if out_stl is not None
    ]
    if not output_stls:
        output_stls = _candidate_output_stls(
            out_coords,
            output_dep,
            c_size,
            c_stride,
            stick_expr,
            out_dtype_for_layout,
        )
    # Those layouts are built from the host size. Carry the padding of the input
    # as it stands. When the input was relocated, ``dep`` cannot be coordinatized
    # on ``original_stl``, so this changes nothing.
    output_stls = [
        carry_input_padding(op, out_stl, output_dep, [(original_stl, dep)])
        for out_stl in output_stls
    ]
    # A pointwise op keeps each element where it was, so its output holds the
    # input's staggered arrangement even when the access is not an identity (e.g.
    # a narrow). Left STANDARD, insert_ea_shuffle sees nothing to reorder and a
    # consumer mixes this staggered data with operands it has restored. Note that
    # readback is still wrong for a narrow of the stick dim at an offset that
    # isn't pair-aligned, or for an access whose output stick dim differs from
    # the input's (#5556)
    if stl.element_arrangement in STAGGERED_EAS and same_device_size(
        in_dtype_for_layout, out_dtype_for_layout
    ):
        output_stls = [
            _with_input_ea(out_stl, output_dep, stl.element_arrangement)
            for out_stl in output_stls
        ]
    return output_stls


def _origin_target(data: Pointwise | Scan | Reduction):
    """The target of the first origin of ``data``, skipping enclosing HOPs.

    A buffer lowered inside a higher-order op's subgraph, such as a
    ``while_loop`` body (``for_each_tile``) or a reused
    ``nested_compile_region`` (``invoke_subgraph``), inherits the origins of the
    enclosing lowering context, which come first: the HOP, its subgraph
    ``get_attr`` nodes and other nodes of the graph holding the HOP. Origins in
    a graph that holds a HOP are therefore skipped, leaving the subgraph's own
    nodes; a buffer with no origin elsewhere keeps its first one.
    (``origin_node`` is no substitute: some lowerings set it to their input's
    node.)
    """
    if not data.origins:
        return None
    hop_graphs = {
        n.graph
        for n in data.origins
        if isinstance(n.target, torch._ops.HigherOrderOperator)
    }
    node = next(
        (n for n in data.origins if n.graph not in hop_graphs),
        next(iter(data.origins)),
    )
    return node.target


def _single_arg_op_layout(
    op: Operation,
    output: FixedLayout,
    output_dep: MemoryDep,
    dep: MemoryDep,
    in_layout: FixedLayout,
    stl: SpyreTensorLayout,
    cast_target: OpOverload | None = None,
) -> list[SpyreTensorLayout]:
    """Compute output STL(s) for one candidate input STL of a single-arg pointwise op.

    Called once per candidate input STL to produce corresponding output STL(s).
    An empty result means this candidate cannot produce a supported output layout;
    callers continue trying the other input STLs and fail only if none are usable.
    ``cast_target`` is ``lone_cast_target(op)``, computed once by the caller.
    """
    data = op.data

    # Reductions are laid out by _reduction_layouts.
    assert isinstance(data, Pointwise)
    aten_op = _origin_target(data)
    # A body whose one compute op is a cast is a conversion whatever lowering
    # built it. split_multi_ops stamps the casts it splits out of multi-op bodies
    # but leaves a single-op body with its lowering's origin, so name its op
    # here. Laid out as a plain pointwise op, such a buffer was tagged STANDARD
    # over its staggered values (copy_from_d2d's realized cast, #7288).
    layout_op = cast_target or aten_op
    match layout_op:
        # A cast that changes the elements per stick.
        case (
            prims.convert_element_type.default
            | aten.copy.default
            | torch.ops.spyre.to_dtype_d2d.default
            | spyreop.qfp8ch.default
        ) if output.dtype != torch.bool and stl.elems_per_stick() != get_elem_in_stick(
            output.dtype
        ):
            return _typecast_layouts(output, output_dep, dep, in_layout, stl, op)

        case spyreop.qfp8wt.default:
            # fp16 -> fp8 weight quantization with 2D-stick layout [2, 64].
            return [_qfp8wt_stl(output, in_layout)]

    if (
        aten_op == spyreop.copy.default
        and stl.element_arrangement == ElementArrangement.STANDARD
    ):
        # TODO(#6880, #6738): drop with the copies that work around them.
        # spyre.copy gives its output a buffer of its own: a STANDARD input is
        # laid out from its stick expression, as a read through a view is, so the
        # stick stays on its dim but a device layout that splits a host dim (an
        # input that is a view merging dims) is not carried over. Where that finds
        # no layout, the copy keeps its input's. A staggered input always keeps
        # its layout, as the stick-expression layout is tagged STANDARD (#6686).
        retiled = _default_pointwise_layout(
            stl, dep, in_layout, output, output_dep, aten_op, op, retile=True
        )
        if retiled:
            return retiled
    return _default_pointwise_layout(
        stl, dep, in_layout, output, output_dep, aten_op, op
    )


def _broadcast_new_stick_input_target(
    arg: PropArg,
    out_stl: SpyreTensorLayout,
    output_dep: MemoryDep,
) -> SpyreTensorLayout | None:
    """Return the size-1-stick input STL for a clone or copy that broadcasts into
    a new stick, or None when it does not need the split.

    The split is required when the output stick symbol is absent from every
    device coordinate of the input and the input stick is symbolic: RESTICKIFY_OP
    cannot move the input stick off and fill the new one in one copy, and
    padding has no input dim to pad (``_pad_restickify_input``).  The test
    mirrors ``is_restickify_coords``: both sides are device coordinates, which
    ``device_coordinates`` sets over the op's iteration.

    Returns None when a candidate already has a constant stick, or none has a
    size-1 restickify target.
    """
    out_coords = try_device_coordinates(out_stl, output_dep, None)
    if out_coords is None:
        return None
    out_stick_syms = out_coords[-1].free_symbols & output_dep.ranges.keys()
    if not out_stick_syms:
        return None
    in_dep = arg.dep
    feasible: list[tuple[SpyreTensorLayout, list[sympy.Expr]]] = []
    for cand in arg.layouts:
        coords = try_device_coordinates(cand, in_dep, None)
        if coords is None:
            continue
        in_syms = set().union(*(c.free_symbols for c in coords))
        if not coords[-1].free_symbols or not out_stick_syms.isdisjoint(in_syms):
            return None
        if is_stick_expr_offset_free(coords[-1], cand.elems_per_stick()):
            feasible.append((cand, coords))
    if not feasible:
        return None
    in_host_coords = host_coordinates(arg.layout, in_dep, None)
    for cand, coords in feasible:
        target = compute_restickify_target_layout(
            cand, arg.layout, sympy.S.Zero, in_host_coords, coords, arg=arg
        )
        if target is not None:
            return target
    return None


def _clone_layout(
    op: Operation,
    output: FixedLayout,
    output_dep: MemoryDep,
    args: list[PropArg],
) -> list[SpyreTensorLayout]:
    """
    Clone is generated by an explicit `contiguous()`; on Spyre that means use the default row-major tiling.

    Case 1: Input has supported stick expression
      - No restickify insertion needed
      - Clone op becomes identity if input is already row-major, otherwise becomes restickify

    Case 1b: Output stick is a broadcast dim the input does not index
      (e.g., ``x.unsqueeze(1).expand(T, K).clone()``)
      - RESTICKIFY_OP cannot both move the input stick off and fill the new
        stick in one copy, and padding has no input dim to pad
      - hence, restickify the input onto a size-1 stick before the clone
      - clone op then becomes an identity broadcast fill upto interleaved value.

    Case 2: Input has unsupported stick expression (due to offset)
      - Insert restickify before clone to swap stick with non-stick dimension
      - Clone op also becomes restickify op to swap dimensions back
      - The second restickify handles the tensor with offset
    """
    data = op.data

    assert isinstance(data, Pointwise)
    assert any(origin.target == aten.clone.default for origin in data.origins)

    in_dep = args[0].dep
    in_stl = next(iter(args[0].layouts))
    in_device_coords = device_coordinates(in_stl, in_dep, None)
    stick_expr = in_device_coords[-1]

    # Clone preserves physical format, so a bool output must match its
    # input's -- substitute the equivalent logical dtype since
    # get_device_dtype(torch.bool) can't express that.
    if output.dtype == torch.bool:
        dtype_for_layout = bool_layout_dtype(in_stl.device_dtype, "clone")
    elif output.dtype == torch.int32 and is_fp32_held_index(
        args[0].layout.dtype, in_stl.device_dtype
    ):
        # An index held in fp32 on the device (host int32): the copy keeps the
        # fp32 format, or the fp32 bits would be labelled int32.
        dtype_for_layout = torch.float32
    else:
        dtype_for_layout = output.dtype
    stick_size = get_elem_in_stick(dtype_for_layout)

    c_size = [concretize_expr(s) for s in output.size]
    c_stride = [concretize_expr(s) for s in output.stride]
    out_stl = SpyreTensorLayout(
        c_size, c_stride, dtype_for_layout, list(range(len(output.size)))
    )

    if is_stick_expr_offset_free(stick_expr, stick_size):
        required_in_stl = _broadcast_new_stick_input_target(
            args[0], out_stl, output_dep
        )
        if required_in_stl is not None:
            # Case 1b: move the input stick onto a size-1 dim (target stick 0).
            op.restick_cost_fn = FixedInOutNode.from_args(
                args, out_stl, [required_in_stl], op, output_dep
            )
            return [out_stl]
        # Case 1: No restickify insertion needed.
        # Use AnyInNode to produce the fixed output layout.
        op.restick_cost_fn = AnyInNode.from_args()
        return [out_stl]

    # Case 2: Find alternative dimension to swap with the current stick dimension.
    # TODO: FixedInOutNode only supports a single required STL, so we select
    # a layout where restickify is feasible to avoid optimizer rejection.
    # Consider implementing a cost node that supports multiple required STLs.
    out_coords = host_coordinates(output, output_dep, None)
    in_layout = args[0].layout
    in_host_coords = host_coordinates(in_layout, in_dep, None)
    required_in_stl = None
    for candidate in _candidate_output_stls(
        out_coords, output_dep, c_size, c_stride, stick_expr, dtype_for_layout
    ):
        target_stick = device_coordinates(candidate, output_dep, None)[-1]
        target_stl = compute_restickify_target_layout(
            in_stl,
            in_layout,
            target_stick,
            in_host_coords,
            in_device_coords,
            arg=args[0],
        )
        if target_stl is not None:
            required_in_stl = target_stl
            break

    if not required_in_stl:
        raise Unsupported(
            f"No supported layout found for stick expression {stick_expr!r}. "
            f"Cannot find alternative layout with size={output.size} and coordinates={out_coords}"
        )

    op.restick_cost_fn = FixedInOutNode.from_args(
        args, out_stl, [required_in_stl], op, output_dep
    )
    return [out_stl]


def _exx2_layout(
    op: Operation,
    output: FixedLayout,
    output_dep: MemoryDep,
    args: list[PropArg],
) -> list[SpyreTensorLayout]:
    """exx2 requires its input stick on the reduction dim (= last logical dim).
    Use FixedInOutNode to schedule a restickify if the input stick is elsewhere.
    """
    _check_supported_input_sticks(args, "exx2")
    x = args[0]
    out_dim_order = list(range(len(output.size))) + [-1]
    c_size = [concretize_expr(s) for s in output.size]
    c_stride = [concretize_expr(s) for s in output.stride]
    out_stl = SpyreTensorLayout(
        c_size, c_stride, output.dtype, out_dim_order, ElementArrangement.EXX2
    )
    stick_var = find_reduction_var((x.dep,), output_dep)
    req_in_stl = generate_stl_with_required_stick(x, stick_var, "exx2", "x")
    op.restick_cost_fn = FixedInOutNode.from_args(
        args, out_stl, [req_in_stl], op, output_dep
    )
    return [out_stl]


def _layernormnorm_layout(
    op: Operation,
    output: FixedLayout,
    output_dep: MemoryDep,
    args: list[PropArg],
) -> list[SpyreTensorLayout]:
    """layernormnorm requires x's stick to match mean/norm_mean (= last logical dim).
    Use FixedInOutNode to schedule a restickify if x's stick is elsewhere.
    """
    _check_supported_input_sticks(args, "layernormnorm")
    x = args[0]
    out_dim_order = list(range(len(output.size)))
    c_size = [concretize_expr(s) for s in output.size]
    c_stride = [concretize_expr(s) for s in output.stride]
    out_stl = SpyreTensorLayout(c_size, c_stride, output.dtype, out_dim_order)
    stick_var = find_reduction_var((x.dep,), output_dep)
    req_in_stl = generate_stl_with_required_stick(x, stick_var, "layernormnorm", "x")
    op.restick_cost_fn = FixedInOutNode.from_args(
        args[:1], out_stl, [req_in_stl], op, output_dep
    )
    return [out_stl]


def _dev_coord_for_var(dev_coords, var):
    """Return the first device coord that carries var as its sole free symbol."""
    for c in dev_coords:
        if c.free_symbols == {var}:
            return c
    return None


def _find_layout_avoiding_var_on_stick(
    arg: PropArg,
    avoid_var: sympy.Symbol,
    label: str,
) -> SpyreTensorLayout:
    """Find required STL for ``arg`` whose stick does not carry ``avoid_var``.

    1. Return the first layout whose stick already excludes avoid_var (zero cost).
    2. Else return the first layout that can be restickified to move avoid_var
       off the stick, onto a surviving coordinate.
    3. Else raise Unsupported.

    A layout whose stick is a constant (a padded size-1 stick) trivially
    excludes avoid_var, but it is only accepted when no host coordinate
    survives avoid_var. Otherwise the kernel reads such an indices layout
    wrongly, so a real stick on a surviving coordinate is used instead.
    """
    arg_host_coords = host_coordinates(arg.layout, arg.dep, None)
    surviving_vars = set()
    for coord in arg_host_coords:
        if len(coord.free_symbols) > 0 and avoid_var not in coord.free_symbols:
            surviving_vars.update(coord.free_symbols)

    constant_stick = None
    for stl in arg.layouts:
        dev_coords = device_coordinates(stl, arg.dep, None)
        if dev_coords is None:
            continue
        stick_vars = dev_coords[-1].free_symbols
        if avoid_var not in stick_vars:
            if stick_vars:
                return stl
            if not surviving_vars:
                constant_stick = stl

    if constant_stick is not None:
        return constant_stick

    if not surviving_vars:
        for stl in arg.layouts:
            result = compute_size1_restickify_target(stl, arg.layout, arg.dep)
            if result is not None:
                return result
        raise Unsupported(
            f"{label}: no surviving coordinates after removing {avoid_var}"
        )
    surviving_var = min(surviving_vars, key=str)

    for stl in arg.layouts:
        dev_coords = device_coordinates(stl, arg.dep, None)
        if dev_coords is None:
            continue
        target_stick_expr = _dev_coord_for_var(dev_coords, surviving_var)
        if target_stick_expr is None:
            continue
        result = compute_restickify_target_layout(
            stl,
            arg.layout,
            target_stick_expr,
            arg_host_coords,
            dev_coords,
            arg=arg,
            label=label,
        )
        if result is not None:
            return result

    raise Unsupported(
        f"{label}: cannot restickify layout to move {avoid_var} off the stick"
    )


def _factorized_chain(
    arg: PropArg,
    host_coords: list,
    host_size: list,
    host_stride: list,
    var: sympy.Symbol,
    label: str,
) -> tuple[list[int], int, int]:
    """Validate the host dims that jointly carry ``var`` as one contiguous chain.

    Returns ``(host_dims, var_range, var_stride)``: the host dims whose
    coordinates mention ``var``, the range of ``var`` and its (integer) stride in
    the dep index.  A single carrier dim needs no validation.  Otherwise the
    chain must be affine in ``var``, contiguous, and ``var`` must cover a
    contiguous window of the flattened chain: whole inner dims, and some prefix of
    the outermost one.  The window may be smaller than the buffer: a loop selects
    one tile of the chain, and that tile's position is in the dep index, not in
    the host coordinates.

    Raises ``Unsupported`` for any other chain.
    """
    host_dims = [
        dim for dim, coord in enumerate(host_coords) if var in coord.free_symbols
    ]
    zeroed_index = arg.dep.index.xreplace({var: sympy.S.Zero})
    var_delta = sympy.expand(arg.dep.index - zeroed_index)
    var_stride = sympy.expand(var_delta.coeff(var))
    var_range = concretize_expr(arg.dep.ranges[var])
    if len(host_dims) == 1:
        return host_dims, var_range, int(var_stride) if var_stride.is_Integer else 0

    carrier_dims = [dim for dim in host_dims if host_size[dim] > 1]
    chain = sorted(carrier_dims, key=lambda dim: host_stride[dim], reverse=True)
    inner_extent = math.prod(host_size[dim] for dim in chain[1:])
    affine_window = (
        len(carrier_dims) > 1
        and not var_stride.free_symbols
        and var_stride.is_Integer
        and var_stride > 0
        and sympy.simplify(var_delta - var_stride * var) == 0
        and all(
            (coord - coord.xreplace({var: sympy.S.Zero})).free_symbols <= {var}
            for dim, coord in enumerate(host_coords)
            if dim in host_dims
        )
        and var_range % inner_extent == 0
        and var_range <= math.prod(host_size[dim] for dim in chain)
    )
    contiguous_chain = bool(chain) and all(
        host_stride[outer] == host_stride[inner] * host_size[inner]
        for outer, inner in zip(chain, chain[1:])
    )
    if (
        not affine_window
        or not contiguous_chain
        or host_stride[chain[-1]] != var_stride
    ):
        raise Unsupported(
            f"cannot canonicalize factorized {label}_var="
            f"{var}; expected an affine contiguous host dimension chain "
            f"covering a window of whole inner dims, got host coordinates "
            f"{host_coords}, size={list(arg.layout.size)}, "
            f"stride={list(arg.layout.stride)}, dep={arg.dep.name}, "
            f"index={arg.dep.index}, ranges={dict(arg.dep.ranges)}"
        )
    return host_dims, var_range, int(var_stride)


def _collapse_outer_stick_dims(
    stl: "SpyreTensorLayout",
    dev_coords: list,
    var: sympy.Symbol,
) -> "tuple[SpyreTensorLayout, list, int]":
    """Collapse outer device dims that carry var into a single dim.

    When var is factorized across multiple outer device dims (e.g. 8 heads ×
    4 head-tiles both carrying d1), merges them into the first: size becomes
    the product, stride_map becomes the minimum across the merged dims.

    stride_map values are host memory strides (device layout is always
    row-major; stride_map maps each device dim to its host stride).  The
    collapsed dim must carry the smallest host stride among the merged dims —
    the stride that steps through the variable's innermost extent in host
    memory — so min is the correct reduction.

    Returns the collapsed STL, updated dev_coords, and the index of the
    surviving outer dim (so the caller needs no recompute).
    """
    outer_dims = [
        j for j in range(len(dev_coords) - 1) if var in dev_coords[j].free_symbols
    ]
    keep = outer_dims[0]
    remove = outer_dims[1:]
    new_size = list(stl.device_size)
    new_stride = list(stl.stride_map)
    new_coords = list(dev_coords)
    new_size[keep] = math.prod(new_size[d] for d in outer_dims)
    new_stride[keep] = min(new_stride[d] for d in outer_dims)
    for d in sorted(remove, reverse=True):
        del new_size[d]
        del new_stride[d]
        del new_coords[d]
    new_ve = collapse_valid_elements(stl, outer_dims, keep)
    return (
        SpyreTensorLayout(new_size, new_stride, stl.device_dtype, new_ve),
        new_coords,
        keep,
    )


def _rebuild_stl_for_matmul(
    arg: "PropArg",
    stick_var: sympy.Symbol,
    nosplit_var: sympy.Symbol | None,
    reduction_type: str,
    label: str,
) -> "SpyreTensorLayout":
    """Rebuild a canonical STL to satisfy matmul outer-dim constraints.

    Derives the target layout directly from the host geometry by collapsing
    any multi-dim factorized chains into single dims.
    """
    host_coords = host_coordinates(arg.layout, arg.dep, None)
    host_size = [concretize_expr(size) for size in arg.layout.size]
    host_stride = [concretize_expr(stride) for stride in arg.layout.stride]

    groups: list[tuple[list[int], int, int]] = []
    stick_group = -1
    for var, is_stick in ((stick_var, True), (nosplit_var, False)):
        if var is None:
            continue
        hdims, _, var_stride = _factorized_chain(
            arg, host_coords, host_size, host_stride, var, label
        )
        if len(hdims) == 1 and not is_stick:
            continue
        if is_stick:
            stick_group = len(groups)
        if len(hdims) == 1:
            d = hdims[0]
            groups.append((hdims, host_size[d], host_stride[d]))
        else:
            groups.append((hdims, math.prod(host_size[d] for d in hdims), var_stride))
    if len({d for g in groups for d in g[0]}) != sum(len(g[0]) for g in groups):
        raise Unsupported(
            f"{reduction_type}: {label} host dims are shared by the stick variable "
            f"{stick_var} and the no-split variable {nosplit_var}"
        )

    first_dim = {min(g[0]): idx for idx, g in enumerate(groups)}
    merged_dims = {d for g in groups for d in g[0]}
    canonical_size: list[int] = []
    canonical_stride: list[int] = []
    stick_dim = -1
    for dim, (size, stride) in enumerate(zip(host_size, host_stride)):
        if dim in first_dim:
            if first_dim[dim] == stick_group:
                stick_dim = len(canonical_size)
            _, g_size, g_stride = groups[first_dim[dim]]
            canonical_size.append(g_size)
            canonical_stride.append(g_stride)
        elif dim not in merged_dims:
            canonical_size.append(size)
            canonical_stride.append(stride)
    assert stick_dim >= 0

    dim_order = [d for d in range(len(canonical_size)) if d != stick_dim]
    dim_order.append(stick_dim)
    canonical = SpyreTensorLayout(
        canonical_size,
        canonical_stride,
        arg.layout.dtype,
        dim_order,
        ElementArrangement.STANDARD,
    )

    logger.debug(
        "[generate_stl_with_required_stick] rebuilt STL for matmul"
        " for %r stick_var=%s\n  before: size=%s stride=%s\n  after:  %s",
        label,
        stick_var,
        list(arg.layout.size),
        list(arg.layout.stride),
        canonical,
    )
    return canonical


def _violates_matmul_outer_dim_constraints(
    dev_coords: list,
    stick_var: sympy.Symbol,
    nosplit_var: sympy.Symbol | None,
) -> bool:
    """True if this STL cannot be used as-is for BATCH_MATMUL_OP.

    Two conditions force a rebuild from host geometry:
    - stick_var is factorized across outer dims in a way the backend cannot
      handle directly (deeper than a pure tile index floor(var/N)).
    - nosplit_var is spread across more than one outer device dim.
    """

    def _is_pure_tile_index(expr: sympy.Expr) -> bool:
        if not isinstance(expr, sympy.floor):
            return False
        inner = expr.args[0]
        return inner.free_symbols == {stick_var} and not inner.has(sympy.Mod)

    stick_factorized = any(
        stick_var in c.free_symbols and not _is_pure_tile_index(c)
        for c in dev_coords[:-1]
    )
    nosplit_split = nosplit_var is not None and (
        sum(nosplit_var in c.free_symbols for c in dev_coords[:-1]) > 1
    )
    return stick_factorized or nosplit_split


def _parseable_candidates(
    arg: "PropArg",
) -> "list[tuple[SpyreTensorLayout, list]]":
    """Return (stl, dev_coords) pairs for layouts whose coords can be computed.

    Candidates whose stick expression the backend cannot represent
    (e.g. floor(var/N) from a cross-stick access) are dropped here;
    another candidate may work.
    """
    return [
        (stl, coords)
        for stl in arg.layouts
        if (coords := try_device_coordinates(stl, arg.dep, None)) is not None
    ]


def _find_quantized_candidate(
    candidates: "list[tuple[SpyreTensorLayout, list]]",
    stick_var: sympy.Symbol,
    reduction_type: str,
) -> "SpyreTensorLayout | None":
    """Return the first non-STANDARD candidate that is usable, or None.

    Quantized arrangements carry their own contraction structure and are
    returned immediately without restickify logic.
    Exceptions that require stick_var on the stick:
    - BATCH_MATMUL_FP8_OP: a sparse QFP8CH candidate without it is skipped so
      the dense candidate can be used.
    - Staggered arrangements: the later strategies skip non-STANDARD
      candidates, so one without stick_var on the stick would be used as is.
    """
    for stl, dev_coords in candidates:
        ea = stl.element_arrangement
        if ea == ElementArrangement.STANDARD:
            continue
        if (
            reduction_type == BATCH_MATMUL_FP8_OP or ea in STAGGERED_EAS
        ) and stick_var not in dev_coords[-1].free_symbols:
            continue
        return stl
    return None


def _prepare_for_restickify(
    stl: "SpyreTensorLayout",
    dev_coords: list,
    reduction_type: str,
) -> "tuple[SpyreTensorLayout, list]":
    """Satisfy compute_restickify_target_layout's outer-dim precondition.

    compute_restickify_target_layout requires the old-stick variable to appear
    on at most one outer device dim. For BATCH_MATMUL_OP, collapse factorized
    outer dims via _collapse_outer_stick_dims if that condition is violated.
    Returns (stl, dev_coords) unchanged for other reduction types.
    """
    if reduction_type != BATCH_MATMUL_OP:
        return stl, dev_coords
    old_stick_expr = dev_coords[-1]
    if not old_stick_expr.free_symbols:
        return stl, dev_coords
    old_var = next(iter(old_stick_expr.free_symbols))
    old_var_outer_dims = [
        j for j in range(len(dev_coords) - 1) if old_var in dev_coords[j].free_symbols
    ]
    if len(old_var_outer_dims) > 1:
        stl, dev_coords, _ = _collapse_outer_stick_dims(stl, dev_coords, old_var)
    return stl, dev_coords


def _find_existing_candidate(
    candidates: "list[tuple[SpyreTensorLayout, list]]",
    stick_var: sympy.Symbol,
    nosplit_var: sympy.Symbol | None,
    reduction_type: str,
    arg: "PropArg",
    label: str,
) -> "SpyreTensorLayout | None":
    """Return an existing candidate where stick_var is on the stick, or None.

    If a candidate has stick_var on the stick but violates BATCH_MATMUL_OP
    outer-dim constraints, rebuilds from host geometry. Raises on rebuild
    failure — if stick_var is already on the stick there is no better fallback.

    Returns None if no candidate has stick_var on the stick at all.
    """
    needs_rebuild = False
    for stl, dev_coords in candidates:
        if stl.element_arrangement != ElementArrangement.STANDARD:
            continue
        if stick_var not in dev_coords[-1].free_symbols:
            continue
        if reduction_type == BATCH_MATMUL_OP and _violates_matmul_outer_dim_constraints(
            dev_coords, stick_var, nosplit_var
        ):
            needs_rebuild = True
        else:
            return stl
    if needs_rebuild:
        return _rebuild_stl_for_matmul(
            arg, stick_var, nosplit_var, reduction_type, label
        )
    return None


def _stl_via_restickify(
    candidates: "list[tuple[SpyreTensorLayout, list]]",
    stick_var: sympy.Symbol,
    nosplit_var: sympy.Symbol | None,
    reduction_type: str,
    arg: "PropArg",
    label: str,
) -> "SpyreTensorLayout | None":
    """Return an STL obtained by restickifying to place stick_var on the stick, or None."""
    arg_host_coords = host_coordinates(arg.layout, arg.dep, None)
    for stl, dev_coords in candidates:
        if stl.element_arrangement != ElementArrangement.STANDARD:
            continue
        if stick_var in dev_coords[-1].free_symbols:
            continue
        target_stick_expr = _dev_coord_for_var(dev_coords, stick_var)
        if target_stick_expr is None:
            continue
        stl, dev_coords = _prepare_for_restickify(stl, dev_coords, reduction_type)
        if (
            not dev_coords[-1].free_symbols
            and reduction_type not in MATMUL_REDUCTION_OPS
        ):
            continue
        result = compute_restickify_target_layout(
            stl,
            arg.layout,
            target_stick_expr,
            arg_host_coords,
            dev_coords,
            arg=arg,
            label=label,
        )
        if result is not None:
            if nosplit_var is not None:
                result_coords = try_device_coordinates(result, arg.dep, None)
                if result_coords is None or (
                    sum(nosplit_var in c.free_symbols for c in result_coords[:-1]) > 1
                ):
                    logger.warning(
                        "[_stl_via_restickify] result splits nosplit_var=%s "
                        "across outer dims: %s; skipping candidate",
                        nosplit_var,
                        result_coords,
                    )
                    continue
            return result
    return None


def generate_stl_with_required_stick(
    arg: PropArg,
    stick_var: sympy.Symbol,
    reduction_type: str,
    label: str,
    nosplit_var: sympy.Symbol | None = None,
) -> SpyreTensorLayout:
    """Find the required STL for a matmul input with stick_var on the stick.

    Tries three strategies in order:
    1. Accept a non-STANDARD candidate (FP8 etc.) directly.
    2. Find a candidate where stick_var is already on the stick.  For
       BATCH_MATMUL_OP, if every such candidate violates outer-dim constraints,
       rebuilds the STL from host geometry via ``_rebuild_stl_for_matmul``
       instead of falling through to strategy 3.
    3. Restickify a candidate to move stick_var onto the stick.
    """
    candidates = _parseable_candidates(arg)

    stl = _find_quantized_candidate(candidates, stick_var, reduction_type)
    if stl is not None:
        return stl

    stl = _find_existing_candidate(
        candidates, stick_var, nosplit_var, reduction_type, arg, label
    )
    if stl is not None:
        return stl

    stl = _stl_via_restickify(
        candidates, stick_var, nosplit_var, reduction_type, arg, label
    )
    if stl is not None:
        return stl

    raise Unsupported(
        f"{reduction_type}: cannot restickify any input layout of {label} "
        f"to carry {label}_var={stick_var}"
    )


def _matmul_output_arrangement(
    data: Reduction,
    x: PropArg,
    y: PropArg,
    y_stl: SpyreTensorLayout,
    out_dtype: torch.dtype,
    n_size: int,
) -> ElementArrangement:
    """The output's element arrangement: y's when y is staggered along N.

    Each output column comes from one column of y, so a y staggered along its stick
    (N) yields its columns in that order, and the output keeps it rather than y being
    shuffled. A staggered x is always shuffled (``insert_ea_shuffle``). The output
    stays STANDARD, and a staggered y is shuffled, when:

    - N ends inside a stick: a staggered y spreads the live columns of its last
      stick over the whole stick, past the ones coordinate masking computes.
    - x and y are one buffer: the shuffle for x changes y too.
    """
    y_ea = y_stl.element_arrangement
    if (
        data.reduction_type != BATCH_MATMUL_OP
        or y_ea != ElementArrangement.FP32_TO_DL16
        or out_dtype != y.layout.dtype
        or x.dep.name == y.dep.name
        or n_size % y_stl.elems_per_stick() != 0
    ):
        return ElementArrangement.STANDARD
    return y_ea


def _matmul_layouts(
    op: Operation,
    output: FixedLayout,
    output_dep: MemoryDep,
    args: list[PropArg],
) -> list[SpyreTensorLayout]:
    """
    Matmul has fixed in/out stick requirements so handled specially.
    Algorithm is
       1. Identify reduction symbol (K) and generated symbol (N) via set arithmetic
          on the free symbols of each input's index expression — no host-dim lookup needed
       2. For both input args, find a required STL with the correct stick symbol
       3. Compute the output STL and construct the FixedInOutNode cost function
    """
    data = op.data
    _check_supported_input_sticks(args, data.reduction_type)
    out_coords = host_coordinates(output, output_dep, None)

    logger.debug(
        "[_matmul_layouts] output (%s):\n"
        "  host size   = %s\n"
        "  host stride = %s\n"
        "  dep ranges  = %s\n"
        "  dep index   = %s\n"
        "  host coords = %s",
        output_dep.name,
        list(output.size),
        list(output.stride),
        dict(output_dep.ranges),
        output_dep.index,
        out_coords,
    )
    if logger.isEnabledFor(logging.DEBUG):
        for i, arg in enumerate(args):
            stl = arg.layouts[0]
            h_coords = host_coordinates(arg.layout, arg.dep, None)
            d_coords = device_coordinates(stl, arg.dep, None)
            logger.debug(
                "[_matmul_layouts] input[%d] (%s):\n"
                "  host size   = %s\n"
                "  host stride = %s\n"
                "  dep ranges  = %s\n"
                "  dep index   = %s\n"
                "  STL         = %s\n"
                "  host coords = %s\n"
                "  dev coords  = %s",
                i,
                arg.dep.name,
                list(arg.layout.size),
                list(arg.layout.stride),
                dict(arg.dep.ranges),
                arg.dep.index,
                stl,
                h_coords,
                d_coords,
            )

    # ReadWrites.reads is an OrderedSet: two semantic operands collapse to one
    # MemoryDep when they are aliases with identical access.  Restore the pair.
    if len(args) == 1:
        args = [args[0], args[0]]

    # identify_matmul_inputs either confirms positional order or falls back to it.
    # Map positionally — object identity breaks for self-alias (same dep object).
    identify_matmul_inputs([a.dep for a in args], output_dep)
    x, y = args[0], args[1]

    # Hardware stick constraints (DF16):
    #   Input1 (x): stick on stick_var (loop var absent from output)
    #   Input2 (y): stick on generated_var (loop var present in output, absent from x)
    #   Output:     stick on generated_var
    stick_var = find_reduction_var((x.dep,), output_dep)
    n_size = get_matmul_n_size(op)
    m_size = get_matmul_m_size(op)

    if n_size == 1:
        # N has no loop symbol after size-one simplification, so there is no
        # generated_var to discover.  Build an explicit sparse-stick layout for y
        # so K is not mistaken for a second contraction dimension.
        x_req_stl = generate_stl_with_required_stick(
            x, stick_var, data.reduction_type, "x"
        )
        # If y already carries a QFP8WT EA (e.g. from a KV-cache gather), pass
        # it through directly.  The hardware's batchmatmulfp8 op understands the
        # 2D-stick weight layout regardless of N size; building a STANDARD
        # sparse-stick STL here would produce a dense→sparse scatter
        # incompatibility in the beam search.
        _y_qfp8wt = next(
            (
                stl
                for stl in y.layouts
                if stl.element_arrangement == ElementArrangement.QFP8WT
            ),
            None,
        )
        if _y_qfp8wt is not None:
            y_req_stl = _y_qfp8wt
        else:
            y_dim_order = list(range(len(y.layout.size))) + [-1]
            y_req_stl = SpyreTensorLayout(
                [concretize_expr(s) for s in y.layout.size],
                [concretize_expr(s) for s in y.layout.stride],
                y.layout.dtype,
                y_dim_order,
            )
        # Output stick is on the last host dim (N=1 collapses N to a scalar position).
        out_dims = len(output.size)
        out_stick_dim = out_dims - 1
    elif m_size == 1:
        # M has no loop symbol after size-one simplification.  N leaks into x's
        # dep index (x iterates over both N and K because M=1 contributes nothing),
        # so the normal set-exclusion (y & out) - x returns set().  Skip
        # find_matmul_generated_var and read N directly from the output dep.
        x_req_stl = generate_stl_with_required_stick(
            x, stick_var, data.reduction_type, "x"
        )
        if not output_dep.var_names:
            raise Unsupported(
                f"{data.reduction_type}: M=1 matmul but output dep has no vars"
            )
        # N is always last in output_dep.var_names: Inductor's matmul lowering
        # places N last in ranges regardless of M's size (M=1 folds M's loop
        # symbol away but does not reorder the output dep).
        generated_var = output_dep.var_names[-1]
        y_req_stl = generate_stl_with_required_stick(
            y, generated_var, data.reduction_type, "y", nosplit_var=stick_var
        )
        out_dims = len(output.size)
        out_stick_dim = out_dims - 1
    else:
        x_req_stl = generate_stl_with_required_stick(
            x, stick_var, data.reduction_type, "x"
        )
        generated_var = find_matmul_generated_var(y.dep, x.dep, output_dep, op)
        y_req_stl = generate_stl_with_required_stick(
            y, generated_var, data.reduction_type, "y", nosplit_var=stick_var
        )
        _out_stick_dim = next(
            (i for i, c in enumerate(out_coords) if generated_var in c.free_symbols),
            None,
        )
        if _out_stick_dim is None:
            raise Unsupported(
                f"{data.reduction_type}: generated_var={generated_var} not found "
                f"in output coords {out_coords}"
            )
        out_dims = len(output.size)
        out_stick_dim = _out_stick_dim

    out_dim_order = list(range(out_dims - 2))
    if out_stick_dim == out_dims - 1:
        out_dim_order = out_dim_order + [out_dims - 2, out_dims - 1]
    else:
        out_dim_order = out_dim_order + [out_dims - 1, out_dims - 2]
    # Concretize for C++ SpyreTensorLayout constructor.
    c_size = [concretize_expr(s) for s in output.size]
    c_stride = [concretize_expr(s) for s in output.stride]

    out_stl = SpyreTensorLayout(
        c_size,
        c_stride,
        output.dtype,
        out_dim_order,
        _matmul_output_arrangement(data, x, y, y_req_stl, output.dtype, n_size),
    )

    op.restick_cost_fn = FixedInOutNode.from_args(
        [x, y],
        out_stl,
        [x_req_stl, y_req_stl],
        op,
        output_dep,
    )
    return [out_stl]


def _conv_reduction_var(x: PropArg, reduction_candidates: set) -> sympy.Symbol | None:
    """Pick conv's contraction var (`in`) from the reduction candidates.

    A conv reduces over three loop vars -- the input channel `in` and the two
    kernel taps `ki`/`kj` -- so find_reduction_var (which requires exactly one)
    does not apply.  The layout-relevant contraction is `in`: it is the input
    channel and the activation's stick dim.  `ki`/`kj` are windowed reductions
    folded into the activation's spatial coordinates, never its stick.  So `in`
    is the reduction candidate that appears on the stick of some candidate
    activation layout (NHWC: stick = Mod(in, 64)).
    """
    for stl in x.layouts:
        stick_syms = device_coordinates(stl, x.dep, None)[-1].free_symbols
        hit = reduction_candidates & stick_syms
        if hit:
            return min(hit, key=str)
    return None


def _conv_layouts(
    op: Operation,
    output: FixedLayout,
    output_dep: MemoryDep,
    args: list[PropArg],
) -> list[SpyreTensorLayout]:
    """Layout propagation for the two-input conv2d reduction.

    conv2d has the same input/output stick structure as matmul -- activation
    (x) sticks on the contraction var, weight (y) and output stick on the
    generated var (out-channel) -- so this mirrors _matmul_layouts.  The one
    difference is the contraction var: conv reduces over {in, ki, kj}, and the
    stick-relevant one is `in` (see _conv_reduction_var).
    """
    data = op.data
    _check_supported_input_sticks(args, data.reduction_type)
    out_coords = host_coordinates(output, output_dep, None)

    # No len(args)==1 guard needed: conv activation and weight are never aliased.
    identify_matmul_inputs([a.dep for a in args], output_dep)
    x, y = args[0], args[1]

    reduction_candidates = x.dep.index.free_symbols - output_dep.index.free_symbols
    stick_var = _conv_reduction_var(x, reduction_candidates)
    if stick_var is None:
        raise Unsupported(
            f"{data.reduction_type}: could not identify the input-channel "
            f"contraction var among {reduction_candidates}"
        )
    generated_var = find_matmul_generated_var(y.dep, x.dep, output_dep)

    x_req_stl = generate_stl_with_required_stick(x, stick_var, data.reduction_type, "x")
    y_req_stl = generate_stl_with_required_stick(
        y, generated_var, data.reduction_type, "y"
    )

    out_stick_dim = next(
        (i for i, c in enumerate(out_coords) if generated_var in c.free_symbols),
        None,
    )
    if out_stick_dim is None:
        raise Unsupported(
            f"{data.reduction_type}: generated_var={generated_var} not found in "
            f"output coords {out_coords}"
        )

    # The output must stick on generated_var (out-channel). Unlike matmul, whose
    # N dim is always in the last two positions, conv's out-channel can sit
    # anywhere (index 1 for an NCHW [mb, out, i, j] output), so move it to the
    # stick (innermost) position explicitly and keep the other dims' order.
    out_dims = len(output.size)
    out_dim_order = [d for d in range(out_dims) if d != out_stick_dim] + [out_stick_dim]
    c_size = [concretize_expr(s) for s in output.size]
    c_stride = [concretize_expr(s) for s in output.stride]
    out_stl = SpyreTensorLayout(c_size, c_stride, output.dtype, out_dim_order)
    op.restick_cost_fn = FixedInOutNode.from_args(
        [x, y], out_stl, [x_req_stl, y_req_stl], op, output_dep
    )
    return [out_stl]


def _broadcast_split(
    arg: PropArg,
) -> tuple[list[SpyreTensorLayout], list[SpyreTensorLayout]]:
    """Partition arg.layouts into (broadcast, non_broadcast) candidates.

    A stick is a broadcast when stride_map[-1] == 0 (sparse last device dim).
    Scalars (0-d layout) are always broadcastable.
    """
    if len(arg.layout.size) == 0:
        return list(arg.layouts), []
    broadcast: list[SpyreTensorLayout] = []
    non_broadcast: list[SpyreTensorLayout] = []
    for stl in arg.layouts:
        (broadcast if stl.stride_map[-1] == 0 else non_broadcast).append(stl)
    return broadcast, non_broadcast


def _operand_ea(arg: PropArg) -> ElementArrangement:
    """The arrangement an operand's candidates hold their elements in.

    Candidates of one buffer may differ in arrangement: a conversion tags a
    candidate whose stick holds one element STANDARD (``_typecast_layouts``),
    while its full-stick candidates keep the staggered arrangement. A
    one-element stick reads the same in every arrangement, so the full-stick
    candidates decide; an operand with only one-element sticks takes its first
    candidate's.
    """
    _, full = _broadcast_split(arg)
    full_eas = {stl.element_arrangement for stl in full}
    if len(full_eas) > 1:
        # TODO: split the operand's candidates by arrangement and resolve each.
        raise Unsupported(
            f"pointwise operand {arg.dep.name} has full-stick candidates in "
            f"several arrangements: {full_eas}"
        )
    if full_eas:
        return full_eas.pop()
    return arg.layouts[0].element_arrangement


def _resolve_pointwise_ea(ea_args: list[PropArg]) -> ElementArrangement:
    """Resolve the output ElementArrangement for a multi-arg pointwise op.

    Enforces the mixed-EA compatibility rule over STAGGERED_EAS =
    {DL16_TO_FP32, FP32_TO_DL16}. As a side effect, prunes arg.layouts in
    place on operands that must broadcast to be EA-compatible, so the cost
    solver sees only compatible candidates.

    Cases:
      1.  all STANDARD                            -> STANDARD output
      2a. >1 distinct staggered EA                -> unsupported (raise)
      2b. one staggered EA, no STANDARD operands  -> staggered output (via 3.1)
      3.  one staggered EA mixed with STANDARD operands:
          3.1 every STANDARD operand can broadcast   -> staggered output
          3.2 every staggered operand can broadcast  -> STANDARD output
          3.3 otherwise (a STANDARD and a staggered full operand coexist)
                                                     -> STANDARD output;
                                                        insert_ea_shuffle
                                                        shuffles the staggered
                                                        operands to STANDARD
    In the overlap, prefer the direction whose broadcast condition holds for
    every candidate of the opposite-EA inputs. That choice remains valid no
    matter which producer layouts the optimizer can actually reach. If both
    directions are equally stable (or unstable), retain the 3.1 preference.

    EXX2 is intentionally out of scope: it is a reduction ordering handled by
    the layernorm layouts, and is_ea_compatible in split_multi_ops likewise
    excludes it from the broadcast pattern. The ops that bypass that check --
    layernormnorm / layernormscale carrying EXX2 -- have dedicated layout
    handlers and never reach this path.
    """
    operand_eas = {id(arg): _operand_ea(arg) for arg in ea_args if arg.layouts}
    input_eas = set(operand_eas.values())

    staggered_inputs = input_eas & STAGGERED_EAS

    if len(staggered_inputs) > 1:
        # Case 2a: multiple distinct staggered EAs - not supported.
        raise Unsupported(
            f"Multi-arg pointwise with multiple staggered EAs not supported: {input_eas}"
        )

    if len(staggered_inputs) == 0:
        # Case 1: all STANDARD (or no staggered) EAs.
        return ElementArrangement.STANDARD

    staggered_ea = next(iter(staggered_inputs))

    # A device *stick* is a broadcast (carries at most one distinct host
    # element) exactly when it maps to a size-1 / sparse host axis. In an STL
    # the stick is the last device dim and the layout constructor
    # (spyre_tensor_impl.cpp) sets `stride_map[-1] == 0` precisely in that
    # case. This is the correct, dim_order-independent test — reading
    # `arg.layout.size[-1]` only works under an identity dim_order (e.g. host
    # size [1, 64, 1] with the stick on a size-1 axis that is not last would
    # be mishandled).
    #
    # `arg.layouts` is a per-consumer list of *candidate* device layouts (see
    # _get_prop_args: `list(buf.layouts)`), from which the cost solver later
    # picks one. So an operand "can broadcast" as long as it has at least one
    # broadcast candidate; pruning the non-broadcast candidates in place is
    # safe and steers the solver to a compatible stick.
    std_split = [
        (arg, *_broadcast_split(arg))
        for arg in ea_args
        if arg.layouts and operand_eas[id(arg)] == ElementArrangement.STANDARD
    ]
    stag_split = [
        (arg, *_broadcast_split(arg))
        for arg in ea_args
        if arg.layouts and operand_eas[id(arg)] == staggered_ea
    ]

    std_can_broadcast = all(broadcast for _, broadcast, _ in std_split)
    stag_can_broadcast = bool(stag_split) and all(
        broadcast for _, broadcast, _ in stag_split
    )
    std_always_broadcasts = all(not non_broadcast for _, _, non_broadcast in std_split)
    stag_always_broadcasts = all(
        not non_broadcast for _, _, non_broadcast in stag_split
    )

    if std_can_broadcast and (std_always_broadcasts or not stag_always_broadcasts):
        # Case 3.1 (and case 2b with no STANDARD operands): preserve the
        # staggered arrangement and keep only broadcast-compatible STANDARD
        # candidates.
        for arg, broadcast, non_broadcast in std_split:
            if non_broadcast:
                arg.layouts[:] = broadcast
        return staggered_ea

    if stag_can_broadcast:
        # Case 3.2: every staggered operand has a broadcast candidate, so
        # the operation can use STANDARD ordering.
        #
        # ElementArrangement changes only the order of elements *within* a
        # stick. Every candidate retained here has a sparse stick
        # (stride_map[-1] == 0), so all its logical loads address the same
        # within-stick element and the stagger is unobservable. Its outer
        # device geometry may still be noncanonical (dtype conversion keeps
        # its producer's geometry); that geometry remains on the input and
        # is handled independently by the coordinate compatibility solver.
        # Comparing it with a freshly constructed canonical STANDARD layout
        # would therefore reject valid broadcasts such as Gemma 4's fp32
        # RMSNorm mean downcast.
        for arg, broadcast, non_broadcast in stag_split:
            if non_broadcast:
                arg.layouts[:] = broadcast
        return ElementArrangement.STANDARD

    # Case 3.3: a STANDARD operand and a staggered operand are both
    # non-broadcast full tensors. The output is STANDARD, and
    # insert_ea_shuffle shuffles the staggered operands to it.
    assert stag_split, "case 3.3 needs a staggered operand"
    return ElementArrangement.STANDARD


def _is_supported_pointwise_layout(
    dim_order: list[int],
    args: list[PropArg],
    output_ndim: int,
    out_dtype_for_layout: torch.dtype,
    output_ea: ElementArrangement,
    ind_names: AbstractSet[str],
    ind_sizes: dict | None,
    stick_size: int,
    op: Operation,
    relocated_index: AbstractSet[str] = frozenset(),
) -> bool:
    """Return True if dim_order is a valid output layout for all pointwise inputs.

    For each input, projects dim_order to the input's rank, constructs a
    candidate STL, and checks that the resulting stick coordinate is
    offset-free and (for value tensors in indirect ops) free of index symbols.
    """
    for arg in args:
        projected_dim_order = _project_pointwise_dim_order(
            dim_order, output_ndim, len(arg.layout.size)
        )
        c_in_size = [concretize_expr(s) for s in arg.layout.size]
        c_in_stride = [concretize_expr(s) for s in arg.layout.stride]
        if len(c_in_size) < len(dim_order) and dim_order[-1] == -1:
            c_in_size.append(0)
            c_in_stride.append(0)
        assert len(c_in_size) == len(projected_dim_order)
        in_stl = SpyreTensorLayout(
            c_in_size,
            c_in_stride,
            out_dtype_for_layout,
            projected_dim_order,
            output_ea,
        )
        coord = try_device_coordinates(in_stl, arg.dep, ind_sizes, op=op)
        if coord is None and arg.dep.name in relocated_index:
            # Restickified to a layout its read can use
            # (``compute_restickify_needed``), so it takes no part in the output's.
            continue
        if coord is None or not is_stick_expr_offset_free(coord[-1], stick_size):
            return False
        # For indirect-access value tensors, the stick dimension cannot
        # depend on the index symbol. If it does, a restickify will be needed
        # to move the indirect coordinate away from the stick.
        if arg.dep.name not in ind_names and ind_sizes:
            stick_coord = coord[-1]
            for index_sym in ind_sizes:
                if index_sym in stick_coord.free_symbols:
                    return False
    return True


def _qfp8wt_gather_layouts(
    op: Operation,
    output: FixedLayout,
    output_dep: MemoryDep,
    args: list[PropArg],
    ind_names: set[str],
    ind_sizes: dict | None,
) -> list[SpyreTensorLayout]:
    """Output layouts of a gather from a QFP8WT tensor, in its arrangement.

    A gather (``index_select``, indexing) on a batch dim of a QFP8WT tensor, a
    dim outside the [K, N] matrix its 2D stick spans, copies whole QFP8WT
    matrices. Codegen addresses an indexed copy of a QFP8WT tensor in 2D sticks,
    so the output holds QFP8WT data and keeps the source's device layout, with
    only the gathered dim resized. Tagged STANDARD instead, a ``scaled_bmm`` on
    the gathered pages of a ``zeros_qfp8wt`` KV cache loses the QFP8WT
    work-division constraints and has no QFP8WT weight (#6808).

    Returns [] when the op is not such a gather, and the caller lays it out as
    any other pointwise op.
    """
    if not ind_sizes:
        return []
    values = [arg for arg in args if arg.dep.name not in ind_names]
    if len(values) != 1:
        return []
    (value,) = values
    if not value.layouts or any(
        stl.element_arrangement != ElementArrangement.QFP8WT for stl in value.layouts
    ):
        return []
    # Spyre has no fp8 arithmetic, so an fp8 op whose only value read is an fp8
    # tensor is a copy.
    if output.dtype != value.layout.dtype:
        return []
    rank = len(output.size)
    if rank < 3 or len(value.layout.size) != rank:
        return []
    out_size = [concretize_expr(s) for s in output.size]
    in_size = [concretize_expr(s) for s in value.layout.size]
    # The source's stride_map is reused, so host strides must match (a gather
    # on dim 0 of a contiguous tensor).
    if [concretize_expr(s) for s in output.stride] != [
        concretize_expr(s) for s in value.layout.stride
    ]:
        return []

    ind_syms = set(ind_sizes)
    host_coords = host_coordinates(value.layout, value.dep, ind_sizes, op=op)
    gathered = [h for h, c in enumerate(host_coords) if c.free_symbols & ind_syms]
    # A gather on K or N would split the 2D stick.
    if len(gathered) != 1 or gathered[0] >= rank - 2:
        return []
    (g,) = gathered
    if any(out_size[h] != in_size[h] for h in range(rank) if h != g):
        return []

    results: list[SpyreTensorLayout] = []
    for stl in value.layouts:
        dev_coords = try_device_coordinates(stl, value.dep, ind_sizes, op=op)
        if dev_coords is None:
            continue
        dev_dims = [i for i, c in enumerate(dev_coords) if c.free_symbols & ind_syms]
        if len(dev_dims) != 1:
            continue
        (d,) = dev_dims
        # The gathered host dim must be one whole device dim to be resized.
        if (
            stl.device_size[d] != in_size[g]
            or stl.valid_elements.get((d,)) != in_size[g]
        ):
            continue
        device_size = list(stl.device_size)
        device_size[d] = out_size[g]
        valid_elements = dict(stl.valid_elements)
        valid_elements[(d,)] = out_size[g]
        candidate = SpyreTensorLayout(
            device_size,
            list(stl.stride_map),
            stl.device_dtype,
            valid_elements,
            ElementArrangement.QFP8WT,
        )
        if try_device_coordinates(candidate, output_dep, ind_sizes, op=op) is None:
            continue
        if candidate not in results:
            results.append(candidate)
    return results


def _multi_arg_pointwise_layouts(
    op: Operation,
    output: FixedLayout,
    output_dep: MemoryDep,
    args: list[PropArg],
) -> list[SpyreTensorLayout]:
    """
    Compute candidate output layouts for a multi-arg pointwise op.
    Four phases, each described inline below.
    """

    side = indirect_info_from_op(op).layout_side
    ind_names, ind_sizes = side.names, side.sizes

    # Phase 1 — index-operand pruning.
    # An index operand read only at lane 0 of each stick takes no part in the
    # arrangement: a stagger keeps lane 0 in place, so a staggered index read
    # there yields the same indices as a standard one. An index with such a
    # candidate keeps only those candidates, as a broadcast operand below keeps
    # its broadcast ones, so the solver picks one of them.
    # TODO: lanes 1-3 and 60-63 are also fixed under the fp16 <-> fp32 stagger.
    def _lane0_candidates(arg) -> list[SpyreTensorLayout]:
        return [
            stl
            for stl in arg.layouts
            for coords in [try_device_coordinates(stl, arg.dep, ind_sizes, op=op)]
            if coords is not None and coords[-1] == 0
        ]

    ea_args = []
    # Index operands no candidate layout can serve a read of: they are
    # restickified, so they do not constrain the output's layout.
    relocated_index: set[str] = set()
    for arg in args:
        if arg.dep.name in ind_names:
            lane0 = _lane0_candidates(arg)
            if lane0:
                arg.layouts[:] = lane0
            elif all(
                try_device_coordinates(stl, arg.dep, ind_sizes, op=op) is None
                for stl in arg.layouts
            ):
                relocated_index.add(arg.dep.name)
        else:
            ea_args.append(arg)

    # A gather from a QFP8WT tensor keeps its arrangement and layout.
    qfp8wt_layouts = _qfp8wt_gather_layouts(
        op, output, output_dep, args, ind_names, ind_sizes
    )
    if qfp8wt_layouts:
        op.restick_cost_fn = AllSameNode.from_args(args, qfp8wt_layouts, output_dep, op)
        return qfp8wt_layouts

    # Phase 2 — EA resolution.
    # Determine output ElementArrangement from inputs; prunes arg.layouts in
    # place for EA compatibility so the cost solver sees only valid candidates.
    output_ea = _resolve_pointwise_ea(ea_args)

    # Phase 3 — candidate generation.
    # Collect candidate stick expressions from inputs, validate each via
    # _is_supported_pointwise_layout, and build one output STL per surviving dim.
    # Fast path when all inputs share identical indexing, size, and dtype.
    # Then scan all output dims (aligned first) to catch dims absent from any
    # input stick expression (e.g. an outer broadcast dim); deduplicate against
    # the input-stick results.
    out_coords = host_coordinates(output, output_dep, ind_sizes, op=op)
    stick_exprs = {
        stick
        for arg in args
        for stl in arg.layouts
        if arg.dep.name not in ind_names
        for dc in [try_device_coordinates(stl, arg.dep, ind_sizes, op=op)]
        if dc is not None
        for stick in _compatible_output_stick_exprs(dc[-1], out_coords, arg.dep)
    }

    # Bool physical format resolution: see resolve_output_formats's docstring.
    bool_device_dtype = (
        infer_bool_device_dtype(args) if output.dtype == torch.bool else None
    )
    value_args = [arg for arg in args if arg.dep.name not in ind_names]
    if (
        output.dtype == torch.int32
        and value_args
        and all(
            is_fp32_held_index(arg.layout.dtype, next(iter(arg.layouts)).device_dtype)
            for arg in value_args
        )
    ):
        # A gather (flip, index_select) of an index held in fp32 on the device:
        # the values keep that format, as in _default_pointwise_layout.
        out_device_dtype, out_dtype_for_layout = DataFormats.IEEE_FP32, torch.float32
    else:
        out_device_dtype, out_dtype_for_layout = resolve_output_formats(
            output.dtype, bool_device_dtype
        )

    can_use_same_layout = True

    if len(stick_exprs) > 1 or any(len(arg.layouts) > 1 for arg in args):
        can_use_same_layout = False
    else:
        in_coords = [
            host_coordinates(arg.layout, arg.dep, ind_sizes, op=op) for arg in args
        ]
        for arg, arg_coors in zip(args, in_coords):
            if (
                arg_coors != out_coords
                or arg.layout.size != output.size
                or arg.dep.index != output_dep.index
                or not same_device_size(arg_dtype_for_layout(arg), out_dtype_for_layout)
            ):
                can_use_same_layout = False
                break

    stick_size = get_elem_in_stick(out_dtype_for_layout)
    c_size = [concretize_expr(s) for s in output.size]
    c_stride = [concretize_expr(s) for s in output.stride]
    results: list[SpyreTensorLayout] = []
    output_ndim = len(output.size)

    # Every candidate of every operand: a dim grows only if they all agree.
    padding_reads = [(stl, arg.dep) for arg in args for stl in arg.layouts]

    def _try_stick_dim(stick_dim) -> SpyreTensorLayout | None:
        dim_order = _compute_dim_order(stick_dim, c_size, out_coords)
        if _is_supported_pointwise_layout(
            dim_order,
            args,
            output_ndim,
            out_dtype_for_layout,
            output_ea,
            ind_names,
            ind_sizes,
            stick_size,
            op,
            relocated_index,
        ):
            # Built from the host size: carry the padding the inputs share.
            return carry_input_padding(
                op,
                SpyreTensorLayout(
                    c_size, c_stride, out_dtype_for_layout, dim_order, output_ea
                ),
                output_dep,
                padding_reads,
            )
        return None

    if can_use_same_layout:
        template_stl = next(iter(args[0].layouts))
        results.append(
            SpyreTensorLayout(
                template_stl.device_size,
                template_stl.stride_map,
                out_device_dtype,
                forward_valid_elements(template_stl),
                output_ea,
            )
        )
    elif not stick_exprs:
        if (stl := _try_stick_dim(-1)) is not None:
            results.append(stl)
    else:
        offset_free_stick_exprs = {
            e for e in stick_exprs if is_stick_expr_offset_free(e, stick_size)
        }
        # Sort stick exprs for determinism
        for stick_expr in sorted(offset_free_stick_exprs, key=iter_var_id):
            if (
                stl := _try_stick_dim(_pick_stick_dim(stick_expr, out_coords))
            ) is not None:
                results.append(stl)

    # Always scan all dims so that dims absent from any input stick expression
    # (e.g. the outer broadcast dim) are also offered as candidates. Deduplicate
    # against layouts already produced by the input-stick loop above.
    # Skip for staggered-EA ops: their output layout is dictated by the staggered
    # input EA and adding STANDARD candidates would corrupt downstream ops.
    # EA omitted from key: the loop below is skipped for staggered ops, so all
    # candidates added (and looked up) here use STANDARD EA — geometry suffices.
    #
    # Aligned dims are scanned first; unaligned dims (padded later by
    # insert_restickify_padding) only when nothing aligned yielded a candidate.
    seen_keys = {(tuple(r.device_size), tuple(r.stride_map)) for r in results}
    all_dims = range(len(output.size)) if output_ea not in STAGGERED_EAS else []
    aligned_dims, unaligned_dims = _dims_by_alignment(all_dims, output.size, stick_size)
    for dims in (aligned_dims, unaligned_dims):
        for alt_stick_dim in dims:
            if (stl := _try_stick_dim(alt_stick_dim)) is not None:
                key = (tuple(stl.device_size), tuple(stl.stride_map))
                if key not in seen_keys:
                    results.append(stl)
                    seen_keys.add(key)
        if results:
            break

    # Phase 4 — LX in-place promotion.
    # Promote a same-frame input's layout to FIRST so the beam commits it on a
    # cost tie, avoiding a free-but-in-place-defeating permutation
    # (allocator.py _determine_in_place). Two skips guard it:
    #   - footprint mismatch: an fp8-unpack layout has a different total device
    #     element count than the plain output, so its stride_map cannot tile the
    #     output's host strides (copy_tensor rejects it at runtime).
    #   - staggered EA present: the output EA is dictated by that input, so a
    #     STANDARD promotion would corrupt the arrangement of downstream converts
    #     (e.g. rmsnorm fp32-upcast: weight * x_normed.to(fp16)).
    natural_footprints = {
        math.prod([s for s in r.device_size if s > 0]) for r in results
    }
    for arg in args if output_ea not in STAGGERED_EAS else []:
        if (
            arg.layout.size != output.size
            # Sympy structural (syntactic) equality: two semantically identical
            # expressions with different variable names or term order compare
            # unequal here. This is intentionally conservative — only inputs
            # whose index is exactly the same expression as the output's qualify
            # as same-frame candidates for in-place layout reuse.
            or arg.dep.index != output_dep.index
            or not same_device_size(arg_dtype_for_layout(arg), out_dtype_for_layout)
        ):
            continue
        src_stl = next(iter(arg.layouts))
        candidate = SpyreTensorLayout(
            src_stl.device_size,
            src_stl.stride_map,
            out_device_dtype,
            forward_valid_elements(src_stl),
        )
        if (
            math.prod([s for s in candidate.device_size if s > 0])
            not in natural_footprints
        ):
            continue
        # Stick must be offset-free; per-input feasibility is left to
        # AllSameNode (INF-costs incompatible).
        out_coord = device_coordinates(candidate, output_dep, ind_sizes, op=op)
        if not is_stick_expr_offset_free(out_coord[-1], stick_size):
            continue
        # Move to front (or insert if new): the in-place layout must win on
        # cost ties so the allocator's positional in-place check can fire.
        key = (tuple(candidate.device_size), tuple(candidate.stride_map))
        results = [
            r for r in results if (tuple(r.device_size), tuple(r.stride_map)) != key
        ]
        results.insert(0, candidate)

    if output_ea in STAGGERED_EAS:
        # A candidate whose stick holds one element is the same in every
        # arrangement, so it stays STANDARD, as a conversion's output does.
        results = [
            _with_input_ea(
                r.with_element_arrangement(ElementArrangement.STANDARD),
                output_dep,
                output_ea,
            )
            for r in results
        ]

    if not results:
        # Reaches here when no stick-compatible output layout survives — e.g. in
        # the mixed-EA case (3.1) a STANDARD operand pruned to its only broadcast
        # candidate then fails `_is_supported_pointwise_layout`. Surface the EA context so
        # the diagnostic is as localized as the pre-pruning gate's was.
        raise Unsupported(
            f"Multi-arg pointwise ({op.get_name()}): no supported output layout "
            f"found with size={output.size}, output_ea={output_ea}, "
            f"coordinates={out_coords}. Input EAs: "
            f"{[a.layouts[0].element_arrangement for a in args if a.layouts]}"
        )

    if len(results) > 1:
        logger.info(
            f"Multi-arg pointwise ({op.get_name()}): producing {len(results)} candidate output layouts."
        )

    op.restick_cost_fn = AllSameNode.from_args(args, results, output_dep, op)
    return results


def _reduction_layouts(
    op: Operation,
    output: FixedLayout,
    output_dep: MemoryDep,
    args: list[PropArg],
    *,
    cost_args: list[PropArg] | None = None,
    out_deps: MemoryDep | list[MemoryDep] | None = None,
) -> list[SpyreTensorLayout]:
    """Output STL candidates and restickify cost for a reduction.

    The candidates follow the first input, the one being reduced; any further
    inputs (the weight of a depthwise conv) are matched by the cost node.
    ``cost_args`` and ``out_deps`` default to ``args`` and ``output_dep``; a
    mutation op passes its full reads and the co-output dep of its target.

    A ``REDUCTIONS_NON_STICK_DIM_ONLY`` op (``prod``) cannot reduce along the
    stick, so an input whose stick carries the reduced dim is restickified off
    it (``forbidden_stick_sym`` in ``AllSameNode.from_args``). When its output
    keeps only size-1 dims, as for ``prod`` of a ``(1, N)`` tensor over dim 1,
    no dim can carry the output stick, so the output takes a synthetic stick
    (one element per stick), as in ``_topk_layouts``.
    """
    arg = args[0]
    layouts: list[SpyreTensorLayout] = []
    for stl in arg.layouts:
        # A reduced dim is not an output coordinate, so only the dims the
        # reduction keeps can take the input's padding.
        layouts.extend(
            carry_input_padding(op, out_stl, output_dep, [(stl, arg.dep)])
            for out_stl in _reduction_layout_from_stl(
                op, output, output_dep, arg.dep, arg.layout, stl
            )
        )
    non_stick_only = op.data.reduction_type in REDUCTIONS_NON_STICK_DIM_ONLY
    if (
        not layouts
        and non_stick_only
        and all(c == 0 for c in host_coordinates(output, output_dep, None))
    ):
        c_size = [concretize_expr(s) for s in output.size]
        c_stride = [concretize_expr(s) for s in output.stride]
        dim_order = list(range(len(output.size))) + [-1]
        layouts.append(SpyreTensorLayout(c_size, c_stride, output.dtype, dim_order))
    if any(stride == 0 for stride in output.stride):
        layouts = [_compact_broadcast_device_dims(stl) for stl in layouts]
    if not layouts:
        raise Unsupported(
            f"{op.get_name()} ({op.data.reduction_type}): no supported output "
            f"layout found for any of {len(arg.layouts)} candidate input layouts; "
            f"output size={output.size}"
        )
    op.restick_cost_fn = AllSameNode.from_args(
        args if cost_args is None else cost_args,
        layouts,
        output_dep if out_deps is None else out_deps,
        op,
        forbidden_stick_sym=(
            find_reduction_var((arg.dep,), output_dep) if non_stick_only else None
        ),
    )
    return layouts


def _topk_layouts(
    op: Operation,
    output: FixedLayout,
    output_dep: MemoryDep,
    args: list[PropArg],
) -> list[SpyreTensorLayout]:
    _check_supported_input_sticks(args, "topk")
    x = args[0]
    x_coords = host_coordinates(x.layout, x.dep, None)
    out_coords = host_coordinates(output, output_dep, None)

    # Reduction var: in x's index but absent from output's.
    reduction_var = find_reduction_var((x.dep,), output_dep)

    # Coords that survive the reduction into the output.
    surviving_coords = [
        c
        for c in x_coords
        if len(c.free_symbols) > 0 and matching_dim(out_coords, c) is not None
    ]

    # Collect candidate output stick dims. A valid input stick passes through;
    # a stick on the reduction var requires a restickify, so every surviving
    # coord becomes a candidate.
    out_stick_dims: set[int | None] = set()
    for stl in x.layouts:
        x_stick_expr = device_coordinates(stl, x.dep, None)[-1]
        if reduction_var in x_stick_expr.free_symbols:
            for c in surviving_coords:
                out_stick_dims.add(matching_dim(out_coords, c))
            # Also offer the synthetic stick (one element per stick). It is the
            # only output a size-1 input restickify is valid for, and the only
            # one reachable when the surviving dim is split across host dims, as
            # for a view [2, 3072] -> (8, 768), where moving the stick onto it
            # is infeasible (#5850). Where a dense restickify exists it is
            # cheaper and the beam search keeps choosing it.
            # TODO(#7067): the size-1 path pads the data 64x, so for a split view
            # it is slower than a dense restickify would be, e.g. (64,3072) ->
            # (256,768) takes about 2.1 ms against 0.29 ms with a copy.
            # Only for a STANDARD input (or when no dim survives, as before):
            # the size-1 restickify target is built STANDARD, so on a staggered
            # input (DL16_TO_FP32, e.g. an fp16 -> fp32 cast on device) it would
            # drop the stagger and read wrong data (#5856). That edge stays
            # infeasible, as it was before this candidate.
            if (
                not surviving_coords
                or stl.element_arrangement == ElementArrangement.STANDARD
            ):
                out_stick_dims.add(None)
        else:
            out_stick_dims.add(matching_dim(out_coords, x_stick_expr))

    # Build one output STL per candidate stick dim.
    # Note: the stick dim STL will never be added so will never be
    #       selected as a candidate output STL
    c_size = [concretize_expr(s) for s in output.size]
    c_stride = [concretize_expr(s) for s in output.stride]
    results: list[SpyreTensorLayout] = []
    # Deterministic order (the synthetic stick last) so beam-search ties do not
    # depend on the set's iteration order.
    for out_stick_dim in sorted(out_stick_dims, key=lambda d: (d is None, d or 0)):
        if out_stick_dim is None:
            out_dim_order = list(range(len(output.size))) + [-1]
        else:
            out_dim_order = [d for d in range(len(output.size)) if d != out_stick_dim]
            out_dim_order += [out_stick_dim]
        # Device format of the input: a host_int32 topkvalue is host int32 but
        # device fp32 (an fp32-held index, see is_fp32_held_index).
        results.append(
            SpyreTensorLayout(c_size, c_stride, x.layout.dtype, out_dim_order)
        )

    op.restick_cost_fn = AllSameNode.from_args(
        args, results, output_dep, op, forbidden_stick_sym=reduction_var
    )
    return results


def _scan_layouts(
    op: Operation,
    output: FixedLayout,
    output_dep: MemoryDep,
    args: list[PropArg],
) -> list[SpyreTensorLayout]:
    """Layouts for an ``ir.Scan``: same shape as the input, scan dim off the stick.

    The hardware cannot scan along the stick. Unlike a reduction var, the scan
    var is present in the output index, so ``find_reduction_var`` does not
    apply; ``scan_var_from_coordinates`` identifies it. An input whose stick carries the scan
    var is restickified (``forbidden_stick_sym``) onto another dim.
    """
    _check_supported_input_sticks(args, "scan")
    x = args[0]
    # The loop symbol comes from this call's own output layout and write dep, the
    # ones ``x.dep`` and the stick pin below are in (a mutated output's are not
    # ``op``'s own).
    out_coords = host_coordinates(output, output_dep, None)
    sym = scan_var_from_coordinates(op, output_dep, out_coords)  # type: ignore[arg-type]
    axis = scan_axis(op)  # type: ignore[arg-type]
    # The scan symbol must name the same iteration variable in the input and
    # output deps, or the stick pin below would silently match nothing.
    if sym not in x.dep.index.free_symbols or sym not in output_dep.index.free_symbols:
        raise Unsupported(
            f"{op.get_name()} (scan): scan symbol {sym} is not shared by the input "
            f"index {x.dep.index} and output index {output_dep.index}"
        )
    # The result has the device format of the input. For an fp32 input the host
    # dtype is int32 (non_zero_pos_to_idx), so the layout is not built from
    # ``output.dtype``: an fp32-held index, see is_fp32_held_index.
    layout_dtype = x.layout.dtype
    stick_size = get_elem_in_stick(layout_dtype)

    # Candidate output stick dims: a stick that is already off the scan dim
    # passes through; a stick on the scan dim must move to any other dim,
    # preferring ones that need no padding.
    off_scan_dims = [d for d in range(len(output.size)) if d != axis]
    aligned, unaligned = _dims_by_alignment(off_scan_dims, output.size, stick_size)
    out_stick_dims: list[int] = []
    for stl in x.layouts:
        coords = try_device_coordinates(stl, x.dep, None)
        if coords is None:
            continue
        stick_expr = coords[-1]
        if sym in stick_expr.free_symbols:
            candidates = aligned or unaligned
        else:
            match = matching_dim(out_coords, stick_expr)
            candidates = [] if match is None else [match]
        out_stick_dims.extend(d for d in candidates if d not in out_stick_dims)
    if not out_stick_dims:
        raise Unsupported(
            f"{op.get_name()} (scan): no dim other than the scan dim {axis} of "
            f"{list(output.size)} can carry the stick"
        )

    c_size = [concretize_expr(s) for s in output.size]
    c_stride = [concretize_expr(s) for s in output.stride]
    results = [
        SpyreTensorLayout(
            c_size,
            c_stride,
            layout_dtype,
            [d for d in range(len(output.size)) if d != stick_dim] + [stick_dim],
        )
        for stick_dim in out_stick_dims
    ]
    op.restick_cost_fn = AllSameNode.from_args(
        args, results, output_dep, op, forbidden_stick_sym=sym
    )
    return results


def _index_masking_layouts(
    op: Operation,
    output: FixedLayout,
    output_dep: MemoryDep,
    args: list[PropArg],
) -> list[SpyreTensorLayout]:
    """Layout propagation for keep_by_index and mask_by_index.

    Output shape matches values input (arg0). Search dimension cannot be the
    stick for arg0 or output. Indices (arg1) k dimension cannot be the stick.

    Algorithm:
      1. Identify search_var: dimension in values not in indices
      2. Find required layout for values where search_var is NOT on stick
      3. Find required layout for indices where k dimension is NOT on stick
      4. Compute output STL with stick matching values' output stick position
    """
    op_name = (
        "mask_by_index"
        if op.data.reduction_type == MASK_BY_INDEX_OP
        else "keep_by_index"
    )
    _check_supported_input_sticks(args, op_name)
    values = args[0]
    indices = args[1]
    out_coords = host_coordinates(output, output_dep, None)
    values_coords = host_coordinates(values.layout, values.dep, None)

    # Find search_var: the loop variable in values not present in indices
    # (unlike reductions, keep/mask_by_index preserve all dimensions)
    indices_coords = host_coordinates(indices.layout, indices.dep, None)
    search_var = None
    for v_coord in values_coords:
        if len(v_coord.free_symbols) == 0:
            continue
        # Check if this coordinate appears in indices
        found_in_indices = any(v_coord.equals(i_coord) for i_coord in indices_coords)
        if not found_in_indices:
            search_var = min(v_coord.free_symbols, key=str)
            break

    if search_var is None:
        raise Unsupported(f"{op_name}: could not identify search dimension")

    values_req_stl = _find_layout_avoiding_var_on_stick(values, search_var, op_name)

    # Find reduction_var: loop variable in indices not in values (the k dimension)
    reduction_var = None
    for i_coord in indices_coords:
        if len(i_coord.free_symbols) == 0:
            continue
        found_in_values = any(i_coord.equals(v_coord) for v_coord in values_coords)
        if not found_in_values:
            reduction_var = min(i_coord.free_symbols, key=str)
            break

    if reduction_var is None:
        raise Unsupported(f"{op_name}: could not identify k dimension")

    indices_req_stl = _find_layout_avoiding_var_on_stick(
        indices, reduction_var, op_name
    )

    # Compute output STL: stick position matches values' required layout
    x_stick_expr = device_coordinates(values_req_stl, values.dep, None)[-1]
    out_stick_dim = matching_dim(out_coords, x_stick_expr)

    c_size = [concretize_expr(s) for s in output.size]
    c_stride = [concretize_expr(s) for s in output.stride]

    if out_stick_dim is None:
        out_dim_order = list(range(len(output.size))) + [-1]
    else:
        out_dim_order = [d for d in range(len(output.size)) if d != out_stick_dim]
        out_dim_order += [out_stick_dim]

    out_stl = SpyreTensorLayout(c_size, c_stride, output.dtype, out_dim_order)

    op.restick_cost_fn = FixedInOutNode.from_args(
        [values, indices], out_stl, [values_req_stl, indices_req_stl], op, output_dep
    )
    return [out_stl]


def compute_layouts(
    op: Operation,
    output: FixedLayout,
    output_dep: MemoryDep,
    args: list[PropArg],
) -> list[SpyreTensorLayout]:
    """
    Main driver for propagating layouts. There are two tasks performed
    1. Compute candidate output STLs given a set of STLs for each input arg.
    2. Attach a restick cost function based on the type of op.
    """
    data = op.data

    # Log device coordinates for indirect value args. Useful for debugging
    # gather/scatter layout propagation.
    if logger.isEnabledFor(logging.DEBUG):
        side = indirect_info_from_op(op).layout_side
        indirect_index_names, ind_sizes = side.names, side.sizes
        if indirect_index_names:
            for arg in args:
                if arg.dep.name in indirect_index_names:
                    continue
                for j, stl in enumerate(arg.layouts):
                    try:
                        d_coords_str = str(device_coordinates(stl, arg.dep, ind_sizes))
                    except Unsupported:
                        d_coords_str = "<unsupported>"
                    logger.debug(
                        f"  indirect value {arg.dep.name} STL[{j}]"
                        f"\n    d_coords={d_coords_str}"
                    )

    if len(args) > 1 and isinstance(data, Pointwise):
        return _multi_arg_pointwise_layouts(op, output, output_dep, args)

    if isinstance(data, Reduction) and data.reduction_type in [
        BATCH_MATMUL_OP,
        BATCH_MATMUL_FP8_OP,
    ]:
        return _matmul_layouts(op, output, output_dep, args)

    if isinstance(data, Reduction) and data.reduction_type == CONV2D_FWD_OP:
        return _conv_layouts(op, output, output_dep, args)

    if isinstance(data, Reduction) and data.reduction_type == "exx2":
        return _exx2_layout(op, output, output_dep, args)

    if is_topk(op):
        return _topk_layouts(op, output, output_dep, args)

    if is_scan(op):
        return _scan_layouts(op, output, output_dep, args)

    if is_index_masking_op(op):
        return _index_masking_layouts(op, output, output_dep, args)

    if isinstance(data, Reduction):
        return _reduction_layouts(op, output, output_dep, args)

    aten_op = _origin_target(data)

    if aten_op == spyreop.layernormnorm.default:
        # layernormnorm is pointwise but special: it has multiple args, input and
        # output must have matching size/stride, and x's stick must match
        # mean/norm_mean (last logical dim).
        in_layout = args[0].layout
        if in_layout.size != output.size or in_layout.stride != output.stride:
            raise Unsupported(
                f"views not supported for spyre.layernormnorm({in_layout.size})=>{output.size})"
            )
        return _layernormnorm_layout(op, output, output_dep, args)

    if any(origin.target == aten.clone.default for origin in data.origins):
        # clone materializes a new buffer in a fixed row-major layout regardless of
        # input stick — equivalent to a restickify. No restickify before it is needed,
        # unless there is an offset in the stick dimension.
        return _clone_layout(op, output, output_dep, args)

    # All other single arg ops
    layouts = []
    cast_target = lone_cast_target(op)
    for stl in args[0].layouts:
        result = _single_arg_op_layout(
            op, output, output_dep, args[0].dep, args[0].layout, stl, cast_target
        )
        layouts.extend(result)
    if any(stride == 0 for stride in output.stride):
        layouts = [_compact_broadcast_device_dims(stl) for stl in layouts]
    if not layouts:
        raise Unsupported(
            f"{op.get_name()} ({aten_op}): no supported output layout found for "
            f"any of {len(args[0].layouts)} candidate input layouts; "
            f"output size={output.size}"
        )
    op.restick_cost_fn = AllSameNode.from_args(args, layouts, output_dep, op)
    return layouts


def _all_constant_layouts(op: Operation) -> list[SpyreTensorLayout]:
    """Return one STL per valid stick dimension for a constant-valued buffer.

    A constant tensor (ones_like, full, zeros_like, ...) has no real memory
    access pattern — every element is the same scalar broadcast from a
    SpyreConstantFallback.  Because the content is uniform, any stick layout
    is correct.  Offering all valid choices lets the optimizer pick whichever
    is compatible with the rest of the graph at zero cost, avoiding a needless
    restickify.

    NOTE: constant-fill ops in the main propagation loop currently use
    generic_layout instead (a single default-layout candidate) to avoid
    exponential beam-state growth in loop-unrolled graphs.  This function is
    still used for the SpyreEmptyFallback mutation target path (in-place update
    ops with no real inputs) where the enumeration is bounded and correct.
    It will also be restored for the single-consumer constant case once that
    optimization lands.
    """
    output: FixedLayout = op.get_layout()
    c_size = [concretize_expr(s) for s in output.size]
    c_stride = [concretize_expr(s) for s in output.stride]
    stick_size = get_elem_in_stick(output.dtype)
    layouts = [
        SpyreTensorLayout(
            c_size,
            c_stride,
            output.dtype,
            [d for d in range(len(c_size)) if d != stick_dim] + [stick_dim],
        )
        for stick_dim in range(len(c_size))
        if c_size[stick_dim] % stick_size == 0 and c_size[stick_dim] >= stick_size
    ]
    if not layouts:
        layouts = [generic_layout(op)]
    return layouts


def generic_layout(op: Operation) -> SpyreTensorLayout:
    return _generic_layout_for(op.get_layout())


def _generic_layout_for(output: FixedLayout) -> SpyreTensorLayout:
    # tl;dr: usually pick the blind identity stick-dim order; only override
    # it for a FixedLayout whose most-contiguous REAL dim isn't already
    # last, since that's the one shape where the blind order is provably
    # wrong.
    #
    # Concretize for C++ SpyreTensorLayout constructor.
    c_size = [concretize_expr(s) for s in output.size]
    c_stride = [concretize_expr(s) for s in output.stride]
    # SpyreTensorLayout's bare (size, dtype) constructor synthesizes its own
    # row-major host strides from size alone (identity dim order, last dim =
    # stick dim) -- blind to output.stride. That's correct for the
    # overwhelming majority of ops, including a purely-broadcast layout
    # (every dim zero stride) like test_building_blocks' causal-SDPA buf29
    # -- so it's left in place except in the one case below.
    #
    # A FixedLayout can carry a non-monotonic stride whose last dim is NOT
    # its most-contiguous REAL (non-broadcast) dim (e.g. it's shared with a
    # later mutation write into the same buffer, as in
    # test_map_mode_split_m's transposed pad target, size=[6, 64]
    # stride=[1, 6], or issue #4460's constant_pad_nd target buf60, size=
    # [2, 6, 64] stride=[0, 1, 6] -- a legitimate broadcast dim (stride 0,
    # size 2) alongside two real dims that are themselves non-monotonic).
    # There the blind order picks the wrong stick dim, producing an
    # unrepresentable stick expression downstream ("Unexpected stick
    # expression d0 + 2*(Mod(3*d1, 32))" out of _find_alt_target_stl's
    # device_coordinates call).
    #
    # A broadcast dim (stride 0, size > 1) has no real address contribution
    # and must never be picked as the stick dim, nor influence which real
    # dim is most-contiguous -- ranking it by its raw stride value would
    # place it first (0 sorts as smallest), corrupting the choice. Exclude
    # broadcast dims from the ranking (mirroring lower_pad_sequence's own
    # broadcast-dim exclusion in pass_utils.py) and place them ahead of the
    # ranked real dims in dim_order; a size-1 dim's stride is irrelevant
    # regardless.
    #
    # The two conditions below isolate exactly the "non-monotonic among
    # real dims" case (at least one nonzero stride to rank; most-contiguous
    # real dim not already last) and sort the real dims by decreasing
    # stride (ties by original position) so the most-contiguous one lands
    # last, matching every other SpyreTensorLayout call site in this module
    # (e.g. _all_constant_layouts, _make_output_stl).
    real_dims = [
        d for d in range(len(c_size)) if not (c_stride[d] == 0 and c_size[d] > 1)
    ]
    if (
        len(c_size) > 1
        and real_dims
        and min(c_stride[d] for d in real_dims) != c_stride[-1]
    ):
        broadcast_dims = [d for d in range(len(c_size)) if d not in real_dims]
        ordered_real = sorted(real_dims, key=lambda d: (-c_stride[d], d))
        dim_order = broadcast_dims + ordered_real
        return SpyreTensorLayout(c_size, c_stride, output.dtype, dim_order)
    return SpyreTensorLayout(c_size, output.dtype)


def _one_mem_dep(deps) -> MemoryDep | None:
    mem_deps = [dep for dep in deps if isinstance(dep, MemoryDep)]
    if len(mem_deps) != 1:
        return None
    return mem_deps[0]


def _same_host_layout(lhs, rhs) -> bool:
    return (
        lhs.device == rhs.device
        and lhs.dtype == rhs.dtype
        and tuple(lhs.size) == tuple(rhs.size)
        and tuple(lhs.stride) == tuple(rhs.stride)
        and lhs.offset == rhs.offset
    )


def _target_device_layout(target, name: str):
    layout = target.get_layout()
    if isinstance(layout, FixedTiledLayout):
        return layout.device_layout

    # This runs after input layout propagation but before restickify
    # optimization/finalization, so graph inputs still carry propagated
    # candidate layouts on the TensorBox rather than a finalized committed_stl.
    graph_input = V.graph.graph_inputs.get(name)
    layouts = getattr(graph_input, "layouts", None)
    if not layouts:
        # Also check candidate layouts on the producing ComputedBuffer —
        # graph intermediates are not in graph_inputs.
        # Exclude SpyreEmptyFallback and SpyreConstantFallback: those are
        # synthetic buffers whose layouts are derived via separate paths.
        # Exactly one candidate is required; the assert below enforces this.
        buf = V.graph.get_buffer(name) if name else None
        if buf is not None and not isinstance(
            buf, (SpyreEmptyFallback, SpyreConstantFallback)
        ):
            buf_layouts = getattr(buf, "layouts", None)
            if buf_layouts:
                layouts = buf_layouts

    if not layouts or len(layouts) != 1:
        return None
    return next(iter(layouts))


def _concrete_int(expr) -> int | None:
    """``expr`` as a plain int, or None if it is absent or stays symbolic."""
    if expr is None:
        return None
    value = concretize_expr(expr)
    if not isinstance(value, (int, sympy.Integer)):
        return None
    return int(value)


def _mutation_layout_dtype(
    target_layout: FixedLayout, target_stl: SpyreTensorLayout
) -> torch.dtype:
    """Logical dtype to size a mutation target's sticks by.

    A bool target's stick size comes from the format it is physically stored in
    (``target_stl``), not from ``target_layout.dtype`` -- see
    ``bool_layout_dtype``'s docstring.
    """
    if target_layout.dtype != torch.bool:
        return target_layout.dtype
    return bool_layout_dtype(target_stl.device_dtype, "mutation target")


def _check_mutation_bool_formats(
    op: ComputedBuffer, args: list[PropArg], target_stl: SpyreTensorLayout
) -> None:
    """Raise Unsupported if a bool op written in place mixes operand formats.

    The op takes its target's layout, so ``infer_bool_device_dtype`` never sees its
    operands, and the mix would abort the backend compiler instead.
    """
    if op.get_dtype() != torch.bool or not isinstance(op.data, Pointwise):
        return
    ind_names = indirect_info_from_op(op).layout_side.names
    value_args = [arg for arg in args if arg.dep.name not in ind_names]
    if len(value_args) < 2:  # noqa: PLR2004
        return
    formats = {stl.device_dtype for arg in value_args for stl in arg.layouts}
    if formats != {target_stl.device_dtype}:
        raise Unsupported(
            f"torch.bool result written in place in device format "
            f"{target_stl.device_dtype} from operands with device format(s) {formats}"
        )


def _is_substick_write(
    write_stick: sympy.Expr,
    target_layout: FixedLayout,
    output_dep: MemoryDep,
    stick_size: int,
) -> bool:
    """Whether an offset-free write covers only part of a full-stick dim.

    A ``[..., :32]`` slice into a 64-wide stick is offset-free yet shorter than
    the stick, and writing it natively zeroes the tail.
    """
    syms = write_stick.free_symbols
    if len(syms) != 1:
        return False
    extent = _concrete_int(output_dep.ranges.get(next(iter(syms))))
    if extent is None or not 0 < extent < stick_size:
        return False
    # A dim naturally narrower than one stick is not a truncation.
    out_coords = host_coordinates(target_layout, output_dep, None)
    dim = _pick_stick_dim(write_stick, out_coords)
    if dim < 0:
        return False
    dim_size = _concrete_int(target_layout.size[dim])
    if dim_size is None:
        return False
    return dim_size % stick_size == 0 and dim_size > extent


def _align_single_source_producer(
    target_buffer,
    alt_stl: SpyreTensorLayout,
    consumer_counts: dict[str, int],
) -> None:
    """Fuse a single-source mutation target into its producer by aligning layouts.

    Putting the producer on ``alt_stl`` too makes the producer -> target edge
    layout-identical, so the target collapses to an identity that fuses into the
    producer's kernel instead of becoming a standalone restickify in its own
    bundle. Purely an optimization.
    """
    if not isinstance(target_buffer, ComputedBuffer):
        return
    reads = [r for r in op_read_writes(target_buffer).reads if isinstance(r, MemoryDep)]
    if len(reads) != 1:
        return
    producer_name = reads[0].name
    if producer_name in V.graph.graph_inputs:
        return
    if consumer_counts.get(producer_name, 0) != 1:
        return
    producer = V.graph.try_get_buffer(producer_name)
    if not isinstance(producer, ComputedBuffer):
        return
    if not isinstance(producer.data, Pointwise):
        return
    # Do not overwrite a producer whose layout already carries a non-STANDARD
    # element arrangement (e.g. QFP8WT 2D-stick from qfp8wt).  The alt_stl for
    # the mutation target is always STANDARD; forcing it onto the producer strips
    # the arrangement and causes the codegen to misread the HBM layout.  The
    # caller then gives the target the same QFP8WT arrangement (see
    # source_is_qfp8wt there), so producer and target still agree.
    if any(
        getattr(stl, "element_arrangement", ElementArrangement.STANDARD)
        != ElementArrangement.STANDARD
        for stl in getattr(producer, "layouts", [])
    ):
        return
    producer.layouts = [alt_stl]


def _scan_mutation_layout_inputs(
    operations: list[Operation] | OpsView,
) -> tuple[
    dict[str, SpyreTensorLayout], dict[str, int], dict[str, list[ComputedBuffer]]
]:
    """One walk of ``operations`` gathering ``(alt_stls, consumer_counts, writers)``.

    ``writers`` maps each mutation target to the ops writing it, in order.

    Aliasing writes into one target must agree on a single alt layout, so
    ``alt_stls`` is keyed by buffer rather than by op. An internal buffer takes
    the first alt found and forces the rest onto it. A graph input is
    caller-visible, so each of its writes is checked against the recorded alt
    and a disagreement is reported rather than silently forced.
    """
    groups: dict[str, list[ComputedBuffer]] = {}
    consumer_counts: Counter[str] = Counter()
    for op in operations:
        if not isinstance(op, ComputedBuffer):
            continue
        for read in op_read_writes(op).reads:
            if isinstance(read, MemoryDep):
                consumer_counts[read.name] += 1
        if not isinstance(op.layout, MutationLayoutSHOULDREMOVE):
            continue
        # A zero-element writer (a scatter into an empty tensor, say) writes
        # nothing and is scheduled as a NopKernelSchedulerNode, which emits no
        # kernel, as upstream Inductor does. It has no sticks to place, so it is
        # left out of the groups: the stick expression of an empty target is
        # meaningless and _find_alt_target_stl would fail on it (#4929).
        if op.is_no_op():
            continue
        # An unnamed target has no buffer to key a group by; the main loop
        # skips it too.
        name = _mutation_target_name(op)
        if not name:
            continue
        groups.setdefault(name, []).append(op)

    alt_stls: dict[str, SpyreTensorLayout] = {}
    for name, group in groups.items():
        target_buffer = group[0].layout.get_buffer()
        # A SpyreEmptyFallback has no device layout until its mutation writers
        # have run, so it never carries an alt.
        if isinstance(target_buffer, SpyreEmptyFallback):
            continue
        target_layout = target_buffer.get_layout()
        if not isinstance(target_layout, FixedLayout):
            continue

        # A sliced target's own layout describes the slice, not the allocation,
        # so synthesizing an STL from it would under-count its sticks.
        target_stl = _target_device_layout(group[0].layout.target, name)
        if target_stl is None:
            target_stl = generic_layout(target_buffer)
        is_graph_input = name in V.graph.graph_inputs
        for op in group:
            rw = op_read_writes(op)
            output_dep = next(iter(rw.writes))
            # Only the first read is offered, and strict=False drops it when it
            # has no layout yet -- an internal buffer's producer, say. With no
            # input the first offset-free candidate wins.
            # TODO: offer the first read that survives _get_prop_args instead, so
            # a leading scalar constant does not hide a usable input stick.
            first_read = next(iter(rw.reads), None)
            in_args = _get_prop_args([first_read], strict=False)
            in_arg = in_args[0] if in_args else None
            alt_stl = _find_alt_target_stl(
                target_layout,
                target_stl,
                output_dep,
                in_arg,
                # A graph input's storage is caller-owned and sized for its
                # current layout; a sparse alt (stick_size times larger) would
                # overflow it in the copy-back.  An internal target is
                # allocated in the alt layout, so it can take one.
                allow_sparse_stick=not is_graph_input,
            )
            if alt_stl is None:
                continue
            if not is_graph_input:
                alt_stls[name] = alt_stl
                break
            # TODO: support conflicting alts by chaining relayouts between
            # writes through temp buffers.
            prior_alt = alt_stls.get(name)
            if prior_alt is not None and prior_alt != alt_stl:
                raise Unsupported(
                    f"multiple mutations to graph input {name} require "
                    f"conflicting alternative layouts ({prior_alt!r} vs "
                    f"{alt_stl!r}); chaining relayouts between writes is "
                    f"not yet supported"
                )
            alt_stls[name] = alt_stl
    return alt_stls, consumer_counts, groups


def _fresh_allocation_layout(
    op: Operation, writers: list[ComputedBuffer]
) -> SpyreTensorLayout:
    """Device layout of a no-op allocation, tagged with what its writers store.

    An Inductor ``empty`` (the output of ``cat`` or ``constant_pad_nd``, or the
    stacked output of a ``for_each_tile`` loop) has no inputs, so its layout is
    fixed before any of its mutation writers is visited, and each writer then
    adopts it. A staggered element arrangement among the writers' sources is
    carried onto the allocation rather than written into a buffer tagged
    STANDARD. The sources must already be laid out; the walk defers such an
    allocation to its first reader or writer when they are not (see
    ``_has_unplaced_source``). A source still unplaced by then, a writer later
    in the walk than the first touch, keeps its arrangement lost as before.
    No graph reaches that today: a ``for_each_tile`` body writes each stacked
    output with a single ``index_copy_``, and the ``cat`` and
    ``constant_pad_nd`` sources are lowered before the allocation.

    When every writer is a ``torch.cat`` or ``constant_pad_nd`` copy and no
    writer's source layout can serve its read (every piece of a ``torch.cat``
    is a reshape that cuts the stick dim, #6163), the allocation takes the
    sparse layout of its own host shape, one element per stick, as a pointwise
    op does for such a read. The planner gives each such source a sparse
    layout too (#5804), even where a dense relocation exists, so each piece is
    copied in without a restickify. A restickify from a sparse source into a
    dense layout would need a new stick dim built from two of its device dims,
    which neither the padding pass nor the backend can do. The stacked output
    of a ``for_each_tile`` loop (an ``index_copy_`` writer) never takes the
    sparse layout: it keeps the generic layout, as on main.
    """
    name = op.get_name()
    _refuse_unservable_offset_source(writers, name)
    if all(_is_cat_or_pad_writer(w) for w in writers) and (
        _every_source_read_unservable(writers, name)
    ):
        # TODO(#6558): one element per stick costs 64x the dense memory (86 MB
        # for a [1, 80, 8400] fp16 cat); densify once a restickify can build a
        # stick dim from two device dims.
        return sparse_stl_from_host(op.get_layout())
    stl = generic_layout(op)
    source_eas: set[ElementArrangement] = set()
    for writer in writers:
        reads = [
            r
            for r in op_read_writes(writer).reads
            if r.name != name and _carries_element_arrangement(r, op.get_dtype())
        ]
        for arg in _get_prop_args(reads, strict=False):
            source_eas.update(s.element_arrangement for s in arg.layouts)
    staggered_eas = source_eas & STAGGERED_EAS
    if not staggered_eas:
        return stl
    other_eas = source_eas - STAGGERED_EAS - {ElementArrangement.STANDARD}
    if len(staggered_eas) > 1 or other_eas:
        # Only one staggered arrangement mixed with STANDARD is handled below.
        raise Unsupported(
            f"writers of {name} store mixed element arrangements "
            f"{sorted(ea.name for ea in source_eas)}"
        )
    generic_stl = stl
    if ElementArrangement.STANDARD in source_eas:
        # One allocation cannot be tagged with an arrangement only some writers
        # store, so it stays STANDARD; the staggered source is shuffled to
        # STANDARD before the write.
        logger.info("%s stays STANDARD (writers mix staggered and STANDARD)", name)
        return generic_stl
    stl = stl.with_element_arrangement(next(iter(staggered_eas)))
    for writer in writers:
        try:
            _check_whole_stagger_units(writer, op.get_layout(), stl)
        except Unsupported:
            # A write that splits a stagger unit (such as the -inf back-pad of
            # spyre_topk) cannot keep the staggered arrangement, so the
            # allocation stays STANDARD instead; the staggered source is then
            # shuffled to STANDARD before the write.
            logger.info("%s stays STANDARD (a writer splits a stagger unit)", name)
            return generic_stl
    return stl


def _refuse_unservable_offset_source(writers: list[ComputedBuffer], name: str) -> None:
    """Raise ``Unsupported`` when a writer of allocation ``name`` copies a source
    read that starts at a storage offset and that its layout cannot serve.

    Such a read (``x[1].reshape(1, 8, -1)``, a reshape that cuts the stick dim
    of an offset view) would be copied into the cat buffer through a relocated
    or sparse layout that does not account for its offset, which gives wrong
    values. Before #6163 a ``torch.cat`` of it was refused, and it still is,
    whether every piece is such a read or only one.
    ``device_coordinates`` raises its own error first, "Unexpected stick
    expression"; the second raise is for a read it does not reject.

    Every writer is checked, not only ``torch.cat`` ones: an ``F.pad`` of such
    a reshape is lowered to a ``constant_pad_nd`` copy that would get the same
    wrong values, where main refused it in ``insert_restickify_padding``. A pad
    inside a ``for_each_tile`` loop that reads at an unservable tile offset is
    refused here too (the SigLIP encoder, #6556); main refused that graph later,
    in batchmatmul.

    Only the first candidate layout is checked: it is the one the copy reads
    through, as in ``_find_alt_target_stl``. ``_every_source_read_unservable``
    asks about every candidate instead, because the sparse allocation is right
    only when none of them serves the read.
    """
    for writer in writers:
        reads = [
            r
            for r in op_read_writes(writer).reads
            if isinstance(r, MemoryDep) and r.name != name
        ]
        for arg in _get_prop_args(reads, strict=False):
            if not arg.layouts or not _read_starts_at_an_offset(arg):
                continue
            in_stl = next(iter(arg.layouts))
            if try_device_coordinates(in_stl, arg.dep, None) is None:
                device_coordinates(in_stl, arg.dep, None)
                raise Unsupported(
                    f"a read at a storage offset its layout cannot serve "
                    f"({arg.dep.name}), copied into {name}"
                )


def _is_cat_or_pad_writer(writer: ComputedBuffer) -> bool:
    """Whether ``writer`` copies a ``torch.cat`` piece or a ``constant_pad_nd``
    source into its output buffer; not a ``for_each_tile`` body's
    ``index_copy_`` into the loop's stacked output."""
    return _lowered_from(writer, aten.cat.default, aten.constant_pad_nd.default)


def _lowered_from(writer: ComputedBuffer, *targets) -> bool:
    """Whether one of ``writer``'s FX origins calls one of ``targets``."""
    return any(
        getattr(origin, "target", None) in targets
        for origin in getattr(writer, "origins", ())
    )


def _every_source_read_unservable(writers: list[ComputedBuffer], name: str) -> bool:
    """Whether every writer of allocation ``name`` copies one source whose
    candidate layouts all fail to serve the read (``try_device_coordinates`` is
    ``None``). ``False`` with no writers, or for a writer with any other reads.
    """
    if not writers:
        return False
    for writer in writers:
        reads = [
            r
            for r in op_read_writes(writer).reads
            if isinstance(r, MemoryDep) and r.name != name
        ]
        args = _get_prop_args(reads, strict=False)
        if len(reads) != 1 or len(args) != 1 or not args[0].layouts:
            return False
        arg = args[0]
        if _read_starts_at_an_offset(arg) or any(
            try_device_coordinates(s, arg.dep, None) is not None for s in arg.layouts
        ):
            return False
    return True


def _read_starts_at_an_offset(arg: PropArg) -> bool:
    """Whether ``arg``'s read starts at a nonzero storage offset: an input that is
    an offset view (``x[1]``), or a read offset in the graph.

    A reshape that cuts the stick dim of such a read gives wrong values when
    copied into a cat buffer through a relocated or sparse layout. Before #6163
    a ``torch.cat`` of it was refused, and it still is: neither the sparse
    allocation nor the first-candidate fallback below is taken for it.
    """
    if concretize_expr(arg.layout.offset) != 0:
        return True
    index = arg.dep.index
    return index.subs({s: 0 for s in index.free_symbols}) != 0


def _has_unplaced_source(op: Operation, writers: list[ComputedBuffer]) -> bool:
    """Whether a writer of the allocation ``op`` stores a value not laid out yet.

    Such a source is computed after the allocation, as a ``for_each_tile``
    body's value copied into the loop's stacked output, or ``x.float()`` in
    ``torch.empty(...).index_copy_(0, idx, x.float())``. Its element
    arrangement cannot be read at the allocation's own position in the walk,
    so the walk defers the allocation instead (see
    ``propagate_spyre_tensor_layouts``).
    """
    name = op.get_name()
    return any(
        _is_unplaced_read(r)
        for writer in writers
        for r in op_read_writes(writer).reads
        if r.name != name and _carries_element_arrangement(r, op.get_dtype())
    )


def _is_unplaced_read(read) -> bool:
    """Whether ``read``'s buffer has no device layout the walk can read yet.

    A buffer is placed when an op the walk has already visited gave it
    ``.layouts``, or when it carries a ``FixedTiledLayout`` fixed at
    construction (an arange coordinate); ``_get_prop_args`` reads either. A
    0-d constant counts as placed once visited even though ``_get_prop_args``
    never offers it: it holds one element and carries no element arrangement,
    so the allocation's tag is the same whether laid out eagerly or deferred.
    """
    buf = V.graph.get_buffer(read.name)
    return not hasattr(buf, "layouts") and not isinstance(
        buf.get_layout(), FixedTiledLayout
    )


def _lay_out_fresh_allocation(op: Operation, writers: list[ComputedBuffer]) -> None:
    op.layouts = [_fresh_allocation_layout(op, writers)]
    op.restick_cost_fn = AnyInNode.from_args()


def _unwrapped_mutation_target(op: ComputedBuffer):
    """``op``'s mutation target, with sliced ReinterpretView layers removed."""
    target = op.layout.target
    while isinstance(target, ReinterpretView):
        target = target.data
    return target


def _mutation_target_name(op: ComputedBuffer) -> str:
    """Name of the buffer ``op`` mutates; ``""`` when the target is unnamed.

    A sliced mutate_to target collapses to a ReinterpretView. An unnamed
    target has no buffer to key a group by; the callers skip it too.
    """
    target = _unwrapped_mutation_target(op)
    return target.get_name() if hasattr(target, "get_name") else ""


def _touched_buffer_names(op: Operation) -> set[str]:
    """Buffers ``op`` reads, plus its target when it is a mutation."""
    names = {r.name for r in op_read_writes(op).reads if hasattr(r, "name")}
    if isinstance(op, ComputedBuffer) and isinstance(
        op.layout, MutationLayoutSHOULDREMOVE
    ):
        target_name = _mutation_target_name(op)
        if target_name:
            names.add(target_name)
    return names


def _carries_element_arrangement(read, dtype: torch.dtype) -> bool:
    """Whether a writer's ``read`` decides the element arrangement it stores.

    An index tensor has another dtype and is never stored, and a constant fill
    (``torch.zeros``, ``torch.full``) holds the same value in every element.
    """
    if not isinstance(read, MemoryDep):
        return False
    buf = V.graph.get_buffer(read.name)
    if buf.get_dtype() != dtype:
        return False
    if not isinstance(buf, ComputedBuffer):
        return True
    # A buffer with no reads, such as an arange, is not a constant fill.
    fill_reads = [r for r in op_read_writes(buf).reads if isinstance(r, MemoryDep)]
    return not fill_reads or not all(
        isinstance(V.graph.get_buffer(r.name), SpyreConstantFallback)
        for r in fill_reads
    )


def _check_whole_stagger_units(
    writer: ComputedBuffer, target_layout: FixedLayout, target_stl: SpyreTensorLayout
) -> None:
    """Raise unless ``writer`` keeps whole stagger units of the stick dim.

    Both staggered arrangements interleave the elements of one fp16 stick (a
    DL16_TO_FP32 stick pair, or one FP32_TO_DL16 stick), so a write at an offset
    or with an extent inside such a unit cannot keep the arrangement. A write
    that ends at the end of the stick dim can, partial last unit included, as
    long as the generic layout allocates that unit whole: a DL16_TO_FP32 stick
    dim spanning an odd number of fp32 sticks leaves out the second stick of its
    last pair.
    """
    c_size = [concretize_expr(s) for s in target_layout.size]
    c_stride = [concretize_expr(s) for s in target_layout.stride]
    # The device stick's host stride names the stick dim; a size-1 dim can share
    # that stride without being it.
    stick_dim = next(
        (
            d
            for d in reversed(range(len(c_size)))
            if c_size[d] > 1 and c_stride[d] == target_stl.stride_map[-1]
        ),
        None,
    )
    if stick_dim is None:
        return
    unit = get_elem_in_stick(torch.float16)
    output_dep = next(iter(op_read_writes(writer).writes))
    coord = host_coordinates(target_layout, output_dep, None)[stick_dim]
    syms = coord.free_symbols
    offset = coord.xreplace({s: sympy.S.Zero for s in syms})
    extent: int | None
    if not syms:
        extent = 1
    elif len(syms) == 1 and coord - offset == next(iter(syms)):
        extent = _concrete_int(output_dep.ranges.get(next(iter(syms))))
    else:
        extent = None
    dim_size = c_size[stick_dim]
    sticks_per_unit = unit // target_stl.elems_per_stick()
    allocates_whole_units = (
        math.ceil(dim_size / target_stl.elems_per_stick()) % sticks_per_unit == 0
    )
    keeps_whole_units = (
        extent is not None
        and offset.is_Integer
        and int(offset) % unit == 0
        and (extent % unit == 0 or int(offset) + extent == dim_size)
    )
    if not (allocates_whole_units and keeps_whole_units):
        # TODO: support writes that split a stagger unit.
        raise Unsupported(
            f"{writer.get_name()} writes {target_stl.element_arrangement.name} "
            f"data at stick-dim coordinate {coord}, not whole units of {unit} "
            f"elements"
        )


def _find_alt_target_stl(
    target_layout: FixedLayout,
    target_stl: SpyreTensorLayout,
    output_dep: MemoryDep,
    in_arg: PropArg | None = None,
    *,
    allow_sparse_stick: bool = False,
) -> SpyreTensorLayout | None:
    """Alt SpyreTensorLayout with an offset-free stick expression for a mutation
    target, or None if the current layout already works; raises Unsupported if no
    alternative exists.

    An offset write, or an offset-free sub-stick write (see
    ``_is_substick_write``), needs its stick dim relocated. The first candidate
    reachable from the write's input stick wins, meaning one an ordinary
    stick-permutation restickify can produce. Candidates on a size-1 dim are
    only generated when no other dim yields one (see _candidate_output_stls),
    so a degenerate ``stick=0`` candidate cannot displace a real dim; a target
    with no usable real dim at all (a 1-D ``torch.cat`` buffer, say) takes the
    synthetic size-1 stick of ``_make_sparse_output_stl`` instead (issue #3916)
    -- but only when the caller opts in with ``allow_sparse_stick=True``.
    Falls back to the first offset-free candidate, also when the input's layout
    cannot serve its read.

    The synthetic size-1 stick needs ``stick_size`` times the target's dense
    memory, so it is offered only for an internal target: the compiler
    allocates that buffer itself, in the alt layout.  A graph input keeps its
    caller-owned storage, and the copy-back that restores it would write past
    the allocation.  The default is therefore False, so a caller that leaves
    the argument out cannot give a graph input a sparse layout;
    ``_scan_mutation_layout_inputs`` passes ``not is_graph_input`` explicitly.
    """
    dtype_for_layout = _mutation_layout_dtype(target_layout, target_stl)
    stick_size = get_elem_in_stick(dtype_for_layout)
    write_stick = device_coordinates(target_stl, output_dep, None)[-1]
    if is_stick_expr_offset_free(write_stick, stick_size) and not (
        _is_substick_write(write_stick, target_layout, output_dep, stick_size)
    ):
        return None

    c_size = [concretize_expr(s) for s in target_layout.size]
    c_stride = [concretize_expr(s) for s in target_layout.stride]
    target_coords = host_coordinates(target_layout, output_dep, None)
    candidates = _candidate_output_stls(
        target_coords,
        output_dep,
        c_size,
        c_stride,
        write_stick,
        dtype_for_layout,
        allow_sparse_stick=allow_sparse_stick,
    )
    if not candidates:
        raise Unsupported(
            f"no offset-free alternative stick dim for mutation target "
            f"(write stick {write_stick!r}, size={target_layout.size})"
        )

    # Prefer a restickify-feasible candidate: a cost node holds one required STL,
    # so an infeasible pairing cannot be renegotiated once committed -- see the
    # FixedInOutNode TODO in _clone_layout.
    #
    # The preference needs the input's device coordinates. A read its layout
    # cannot serve (a reshape that cuts the stick dim, #6163) has none: no
    # restickify from that layout reaches any candidate, and the planner moves
    # such an input to a relocated or sparse layout anyway (#5966, #5804). Take
    # the first candidate then, as with no input; except for a read at a storage
    # offset, which is refused as before #6163 (``_read_starts_at_an_offset``):
    # ``device_coordinates`` raises the error it raised then.
    in_device_coords = None
    if in_arg is not None:
        in_stl = next(iter(in_arg.layouts))
        in_device_coords = try_device_coordinates(in_stl, in_arg.dep, None)
        if in_device_coords is None and _read_starts_at_an_offset(in_arg):
            device_coordinates(in_stl, in_arg.dep, None)
            raise Unsupported(
                f"a read at a storage offset its layout cannot serve "
                f"({in_arg.dep.name}), copied into a mutation target"
            )
    if in_arg is not None and in_device_coords is not None:
        in_dep = in_arg.dep
        in_layout = in_arg.layout
        in_host_coords = host_coordinates(in_layout, in_dep, None)
        for candidate in candidates:
            target_stick = device_coordinates(candidate, output_dep, None)[-1]
            if (
                compute_restickify_target_layout(
                    in_stl,
                    in_layout,
                    target_stick,
                    in_host_coords,
                    in_device_coords,
                    arg=in_arg,
                )
                is not None
            ):
                return candidate

    return candidates[0]


def _resolve_copy_back_candidates(
    operations: list[Operation] | OpsView,
) -> None:
    """Commit safe lowering-marked copy-back candidates.

    ``aten.copy_`` lowering marks structural candidates but leaves the explicit
    copy intact.  Once layout propagation has computed producer layouts, this
    resolver proves the full safety condition.  Failed candidates remain normal
    copies.
    """
    writer_by_name: dict[str, Operation] = {}
    write_counts: Counter[str] = Counter()
    names_read: set[str] = set()

    for op in operations:
        read_writes = op_read_writes(op)
        for write in read_writes.writes:
            writer_by_name[write.name] = op
            write_counts[write.name] += 1
        for read in read_writes.reads:
            if isinstance(read, MemoryDep):
                names_read.add(read.name)

    graph_inputs = set(V.graph.graph_input_names)
    graph_outputs = set(V.graph.get_output_names())
    removed_ops: list[Operation] = []
    mutated_inputs: set[str] = set()

    for copy_op in operations:
        if not (
            getattr(copy_op, COPY_BACK_CANDIDATE_ATTR, False)
            and isinstance(copy_op, ComputedBuffer)
            and isinstance(copy_op.layout, MutationLayoutSHOULDREMOVE)
        ):
            continue

        read_writes = op_read_writes(copy_op)
        source = _one_mem_dep(read_writes.reads)
        destination = _one_mem_dep(read_writes.writes)
        if source is None or destination is None:
            continue
        if source.index != destination.index:
            continue

        target = copy_op.layout.get_buffer()
        target_name = target.get_name()
        if target_name not in graph_inputs:
            continue
        if target_name in graph_outputs or source.name in graph_outputs:
            continue
        if target_name in names_read or target_name in mutated_inputs:
            continue

        producer = writer_by_name.get(source.name)
        if producer is None or producer is copy_op:
            continue
        if not isinstance(producer, ComputedBuffer):
            continue
        if not config.ignore_span_overflow_hints and isinstance(
            producer.data, Pointwise
        ):
            # Layouts are still plain FixedLayout here (finalize_layouts
            # hasn't run yet), so we can't yet tell whether this specific
            # producer will actually get auto-tiled. Conservatively preserve
            # the copy-back for any Pointwise producer while the feature is
            # on, the same way the old (now-removed) chunk_large_tensors
            # guard did: `config.chunk_large_tensors and
            # isinstance(producer.data, Pointwise)`, with no layout-type
            # check either.
            continue
        if isinstance(producer.layout, MutationLayoutSHOULDREMOVE):
            continue
        if write_counts[source.name] != 1:
            continue
        if not _same_host_layout(producer.get_layout(), target.get_layout()):
            continue

        target_stl = _target_device_layout(target, target_name)
        if target_stl is None:
            continue
        producer_layouts = getattr(producer, "layouts", None)
        if not producer_layouts or target_stl not in producer_layouts:
            continue
        # Only elide when the producer has a single unambiguous layout. With
        # multiple candidates the optimizer may not commit to target_stl, so
        # eliding the copy would be incorrect.
        if len(producer_layouts) != 1:
            continue

        # _same_host_layout above keeps the write index, so the producer's
        # memoized op_read_writes stays valid.
        producer.layout = copy_op.layout
        producer.layouts = [target_stl]
        producer.committed_stl = target_stl
        setattr(producer, ELIDED_COPY_BACK_ATTR, True)
        mutated_inputs.add(target_name)
        removed_ops.append(copy_op)
        logger.info(
            "removed copy-back %s; %s now writes %s",
            copy_op.get_name(),
            producer.get_name(),
            target_name,
        )

    for op in removed_ops:
        for write in op_read_writes(op).writes:
            V.graph.removed_buffers.add(write.name)
        remove_op(operations, op)


def _eager_view_input_layout(
    real_input: torch.Tensor,
    ptl: FixedLayout,
    name: str,
) -> "FixedLayout | None":
    """Rewrite a placeholder view's FixedLayout to "layout = base, dep = view".

    Eager-mode placeholders arrive with view size/stride/offset baked onto
    FixedLayout. Downstream passes (and inline-slice paths) instead expect
    base-storage size/stride with the offset in ``layout.offset`` so
    ``FixedLayout.make_indexer`` weaves it into ``MemoryDep.index``.

    Returns the replacement layout, or ``None`` if no rewrite is needed.
    """
    base = real_input._base
    storage_offset = real_input.storage_offset()

    # The two gates below are intentionally orthogonal:
    #
    #   Example       | sub-region | offset | Action
    #   --------------|------------|--------|-------------------------------
    #   x[1:]         | y          | y      | size/stride <- base; offset
    #   x[:6]         | y          | n      | size/stride <- base
    #   x.t()[1:]     | n          | y      | keep view size/stride; offset
    #   x.t()         | n          | n      | no rewrite
    #
    # Sub-region requires stride preserved AND size differs. A pure
    # transpose differs on both, but rewriting it to base size/stride
    # would silently strip the permutation -- it falls to the offset-only
    # branch instead.
    #
    # Stride equality alone isn't sufficient: a size-1 dimension has an
    # arbitrary stride in PyTorch, so a transpose/permute touching one can
    # coincidentally match its base's stride tuple too. A genuine
    # sub-region can only shrink -- every dim of the view must be <= the
    # same dim of base -- which a transpose/permute never satisfies.
    is_sub_region = (
        base is not None
        and tuple(real_input.stride()) == tuple(base.stride())
        and tuple(real_input.size()) != tuple(base.size())
        and all(real_input.size(d) <= base.size(d) for d in range(real_input.dim()))
    )
    if not (is_sub_region or storage_offset != 0):
        return None

    if is_sub_region:
        # Offset (via make_indexer) + dep.ranges recover the view extent.
        new_size = list(base.size())
        new_stride = list(base.stride())
    else:
        # Keep the view's permuted size/stride, just attach the offset.
        new_size = list(real_input.size())
        new_stride = list(real_input.stride())

    # An offset landing inside the stick dimension is resolved downstream by
    # the restickify pass, which moves the stick to another dimension (padding
    # one to a stick boundary if none is already a multiple of elem_in_stick).
    # That costs runtime data movement, which the caller can avoid by picking
    # a device layout for this input whose stick dim isn't the sliced one.
    # Fixed-layout ops still reject in _check_supported_input_sticks.
    #
    # The stick coordinate is computed here only for the diagnostic -- a flat
    # host-offset heuristic can't see per-row stick padding, so the question
    # has to be asked in device space.  Admission is left to the passes that
    # own the policy; this function sees only the input's own dims, while a
    # consumer enumerates candidates over its output dims.
    stl = real_input.device_tensor_layout()
    elem_in_stick = get_elem_in_stick(ptl.dtype)
    rank = len(real_input.shape)
    ivars = sympy.symbols(f"_offset_check_i0:{rank}", integer=True, nonnegative=True)
    var_ranges = {v: s for v, s in zip(ivars, real_input.shape)}
    # sympy.Integer, not the bare int: a rank-0 view (``x[i]`` of a 1-D
    # tensor) has no index variables, so the sum is empty and the flat index
    # would otherwise stay a Python int that compute_coordinates cannot
    # inspect (issue #4330).
    flat_index = sympy.Integer(storage_offset) + sum(
        new_stride[d] * ivars[d] for d in range(rank)
    )
    stick_expr = compute_coordinates(
        list(stl.device_size), list(stl.stride_map), var_ranges, flat_index
    )[-1]
    if not is_stick_expr_offset_free(stick_expr, elem_in_stick):
        logger.info(
            "graph input %s: offset %s lands inside the stick dim (stick "
            "coord %s); the input is restickified onto another dim to serve "
            "the slice, at the cost of extra data movement.  Passing this "
            "input with a layout whose stick dim is not sliced avoids the "
            "restickify.",
            name,
            storage_offset,
            stick_expr,
        )

    return FixedLayout(
        device=ptl.device,
        dtype=ptl.dtype,
        size=new_size,
        stride=new_stride,
        offset=sympy.Integer(storage_offset),
    )


def _handle_multi_candidate_cooutput(
    op: ComputedBuffer,
    target_buf: ComputedBuffer,
    target_buf_layouts: list[SpyreTensorLayout],
    target_name: str,
) -> None:
    """Couple a mutation op to a multi-candidate target buffer via AllSameNode.

    When a mutation op (e.g. copy_forced) and its target are co-outputs — both
    writing the same buffer — they must commit to the same layout. AllSameNode
    enforces this; restickify may only be inserted on real input edges, not on
    the output buffer itself (issue #3845).
    """
    target_write_dep = _one_mem_dep(op_read_writes(target_buf).writes)
    assert target_write_dep is not None, (
        f"{op.get_name()}: mutation target {target_name!r} "
        f"must have exactly one write MemoryDep to synthesize "
        f"a coupling edge"
    )
    rw = op_read_writes(op)
    output_dep = next(iter(rw.writes))
    args = _get_prop_args(rw.reads)  # real inputs only (e.g. src)
    op.layouts = list(target_buf_layouts)  # inherit target's candidates
    op.restick_cost_fn = AllSameNode.from_args(
        args, op.layouts, [output_dep, target_write_dep], op
    )


def _handle_empty_fallback_mutation(
    op: ComputedBuffer,
    target_buf: SpyreEmptyFallback,
    target_name: str,
) -> None:
    """Assign layouts for a mutation op whose target is a SpyreEmptyFallback.

    SpyreEmptyFallback has no device layout until its mutation writers have run.
    This function treats the mutation op like a normal compute op, deriving
    candidate layouts from its real (non-target) inputs and propagating them
    back onto the target buffer so later reads see the narrowed candidate set.
    """
    logger.debug(
        "MutationLayoutSHOULDREMOVE target_stl=None: op=%s target_name=%r buf_type=%s",
        op.get_operation_name(),
        target_name,
        type(target_buf).__name__,
    )
    rw = op_read_writes(op)
    output_dep = next(iter(rw.writes))
    all_args = _get_prop_args(rw.reads)
    # Exclude the target read-back (dep.name == target_name) from
    # layout candidate derivation: it IS the output buffer, not an
    # independent input.
    new_value_args = [a for a in all_args if a.dep.name != target_name]
    # Build a dep for the SpyreEmptyFallback target so the beam
    # search couples all mutation ops writing it via a co-output
    # edge. We cannot find it in rw.reads — the mutation target is
    # encoded in MutationLayoutSHOULDREMOVE, not in inner_fn, so
    # it never appears in get_read_writes().reads. Construct a
    # MemoryDep with target_name but same index shape as output_dep.
    #
    if not new_value_args:
        # No real tensor inputs: this is a coarse-tile identity fill
        # (e.g. coarse_tile_fill writing inf/0 into the accumulator).
        # A scalar fill has no stick orientation preference, so use
        # AnyInNode and let the real writers (combine, copy) determine
        # the STL. Borrow target_buf.layouts so the beam has a non-empty
        # candidate list; AnyInNode commits at zero cost regardless.
        assert hasattr(target_buf, "layouts"), (
            f"SpyreEmptyFallback {target_name!r} has no layouts — "
            "expected SpyreEmptyFallback to have layouts set before any "
            "mutation op writes it"
        )
        op.layouts = target_buf.layouts
        op.restick_cost_fn = AnyInNode.from_args()
        return
    # Build a co-output dep for the mutation target so the beam
    # couples all mutation ops (that have real inputs) writing it
    # to the same STL. The target has all valid STLs as candidates
    # so this dep adds no spurious constraint.
    target_co_dep = MemoryDep(
        name=target_name,
        index=output_dep.index,
        var_names=output_dep.var_names,
        size=output_dep.size,
    )
    out_deps = [output_dep, target_co_dep]
    if isinstance(op.data, Reduction) and op.data.reduction_type == BATCH_MATMUL_OP:
        # x and y are the two genuine matmul inputs (not the target
        # read-back). _matmul_layouts derives a single out_stl
        # deterministically from the target layout and installs its
        # own FixedInOutNode, so no separate AllSameNode join is needed.
        # target_co_dep is intentionally not threaded in: matmul has a
        # fixed, deterministic output STL so two BATCH_MATMUL ops writing
        # the same SpyreEmptyFallback will always agree.
        assert len(new_value_args) == 2, (
            "BATCH_MATMUL_OP mutation op should have exactly "
            f"two non-target inputs, got {len(new_value_args)} "
            f"for {op.get_name()}"
        )
        accum_layout = target_buf.get_layout()
        candidates = _matmul_layouts(op, accum_layout, output_dep, new_value_args)
        target_buf.layouts = candidates
        op.layouts = candidates
    elif isinstance(op.data, Reduction):
        # The non-target input is the reduction's un-reduced,
        # higher-rank input. Must use the reduction candidates, not
        # the broadcast-oriented pointwise join path.
        assert len(new_value_args) == 1, (
            "Reduction mutation op should have exactly one non-target "
            f"input, got {len(new_value_args)} for {op.get_name()}"
        )
        candidates = _reduction_layouts(
            op,
            target_buf.get_layout(),
            output_dep,
            new_value_args,
            cost_args=all_args,
            out_deps=out_deps,
        )
        target_buf.layouts = candidates
        op.layouts = candidates
    else:
        target_layout = target_buf.get_layout()
        candidates = _multi_arg_pointwise_layouts(
            op, target_layout, output_dep, new_value_args
        )
        # Propagate candidates forward: the mutation target is
        # write-only from this op's perspective (excluded from
        # new_value_args), so no read edge carries the layout
        # information forward naturally.  Overwrite target_buf.layouts
        # so that ops later in topo order that READ the target see
        # the narrowed candidate set from this write, not the initial
        # wide set assigned at allocation time.
        target_buf.layouts = candidates
        op.restick_cost_fn = AllSameNode.from_args(all_args, candidates, out_deps, op)
        op.layouts = candidates


def propagate_spyre_tensor_layouts(
    graph: GraphLowering,
) -> None:
    operations = flat_view(graph.operations)
    # Convert InputBuffers from FixedLayout to SpyreTensorLayouts
    if len(graph.graph_input_names) > 0:
        if getattr(graph, "parent", None) is not None:
            # SubgraphLowering: resolve input layouts from parent operands rather than V.get_real_inputs()
            parent_operands = None
            for op in all_ops(graph.parent.operations):
                if hasattr(op, "get_subgraphs"):
                    subgraphs = op.get_subgraphs()
                    if any(getattr(sg, "graph", None) is graph for sg in subgraphs):
                        if getattr(op, "operands", None) is not None:
                            parent_operands = op.operands
                        elif hasattr(op, "inputs"):
                            parent_operands = op.inputs
                        elif hasattr(op, "carried_inputs") and hasattr(
                            op, "additional_inputs"
                        ):
                            parent_operands = [
                                *op.carried_inputs,
                                *op.additional_inputs,
                            ]
                        break
            if parent_operands is not None:
                for name, operand in zip(graph.graph_input_names, parent_operands):
                    tb = graph.graph_inputs[name]
                    stl = None
                    if hasattr(operand, "layouts") and operand.layouts:
                        stl = operand.layouts[0]
                    elif hasattr(operand, "get_layout"):
                        lay = operand.get_layout()
                        if hasattr(lay, "device_layout"):
                            stl = lay.device_layout
                    if (
                        stl is None
                        and hasattr(operand, "data")
                        and hasattr(operand.data, "data")
                    ):
                        inner = operand.data.data
                        if hasattr(inner, "layout") and hasattr(
                            inner.layout, "device_layout"
                        ):
                            stl = inner.layout.device_layout
                    if stl is None and hasattr(operand, "get_name"):
                        # A parent pass may replace a buffer after the HOP
                        # captured it; resolve by name to the current one.
                        cur = next(
                            (
                                o
                                for o in all_ops(graph.parent.operations)
                                if o.get_name() == operand.get_name()
                            ),
                            None,
                        )
                        if cur is not None and hasattr(
                            getattr(cur, "layout", None), "device_layout"
                        ):
                            stl = cur.layout.device_layout
                    if stl is None:
                        ptl = tb.data.data.layout
                        stl = SpyreTensorLayout(
                            [concretize_expr(s) for s in ptl.size],
                            [concretize_expr(s) for s in ptl.stride],
                            ptl.dtype,
                            list(range(len(ptl.size))),
                        )
                    tb.layouts = [stl]
            else:
                for name in graph.graph_input_names:
                    tb = graph.graph_inputs[name]
                    ptl = tb.data.data.layout
                    stl = SpyreTensorLayout(
                        [concretize_expr(s) for s in ptl.size],
                        [concretize_expr(s) for s in ptl.stride],
                        ptl.dtype,
                        list(range(len(ptl.size))),
                    )
                    tb.layouts = [stl]
        else:
            real_inputs = V.get_real_inputs()
            # Sharding is resolved only from real inputs below; a mismatched
            # length would silently zip-truncate and let a sharded input
            # compile as unified storage, so fail closed instead.
            if len(real_inputs) != len(graph.graph_input_names):
                raise Unsupported(
                    f"graph has {len(graph.graph_input_names)} inputs but "
                    f"{len(real_inputs)} real inputs; cannot resolve sharding"
                )
            for name, real_input in zip(graph.graph_input_names, real_inputs):
                if isinstance(real_input, torch.Tensor):
                    stl = real_input.device_tensor_layout()
                    placement = (
                        placement_from_tensor(real_input) if stl is not None else None
                    )
                    if placement is not None:
                        # Sharded storage carries the shard-local layout; the
                        # graph sees the global tensor, so plan with its global
                        # layout and record the sharding by buffer name. Only a
                        # base tensor whose storage holds exactly the shards of
                        # its own shape qualifies: a view keeps the base's
                        # shard layout, which no longer matches its shape.
                        check_sharded_input(name, real_input, placement, stl)
                        stl = SpyreTensorLayout(
                            list(real_input.shape), real_input.dtype
                        )
                        graph_placements(graph)[name] = placement
                    elif stl is not None:
                        # A Replicate()-tagged input keeps its unified layout;
                        # only its tag is recorded, for the placement algebra.
                        replica = replica_from_tensor(real_input)
                        if replica is not None:
                            graph_replicas(graph)[name] = replica
                    if stl is None:
                        # A CPU tensor lifted as a graph input, or a host tensor
                        # feeding a FallbackKernel has no Spyre layout;
                        # leave its FixedLayout and .layouts untouched,
                        # mirroring the non-Spyre ComputedBuffer skip below.
                        continue
                    tb = graph.graph_inputs[name]
                    if (
                        not isinstance(tb, TensorBox)
                        or not isinstance(tb.data, StorageBox)
                        or not isinstance(tb.data.data, InputBuffer)
                    ):
                        raise Unsupported(
                            f"graph input {name} is not a TensorBox(StorageBox(InputBuffer))"
                        )
                    ptl = tb.data.data.layout
                    if not isinstance(ptl, FixedLayout):
                        raise Unsupported(
                            f"graph input {name} does not have a FixedLayout"
                        )
                    new_layout = _eager_view_input_layout(real_input, ptl, name)
                    if new_layout is not None:
                        # Keeps stride and offset, so readers' memoized
                        # op_read_writes indices stay valid.
                        tb.data.data.layout = new_layout
                    tb.layouts = [stl]

    mutation_alts, mutation_consumer_counts, mutation_writers = (
        _scan_mutation_layout_inputs(operations)
    )

    # Operations are in topological order (guaranteed by GraphLowering).
    # Visit them and use the input SpyreTensorLayouts and the operation being
    # performed to compute the set of possible output SpyreTensorLayouts.
    #
    # An allocation whose writers store a value computed after it (a
    # ``for_each_tile`` body's output, or the source of an ``index_copy_``)
    # is laid out when the first op that reads or writes it is reached, by
    # which point that value has its layout. Every reader of the allocation
    # is then laid out against its final element arrangement, not a STANDARD
    # tag retagged after the fact -- a retag leaves readers two or more ops
    # away (e.g. ``(out * 2 + 3).half()`` after a loop) on the stale tag.
    deferred_allocations: dict[str, Operation] = {}
    for op in operations:
        if op.is_no_op():
            writers = mutation_writers.get(op.get_name(), [])
            if _has_unplaced_source(op, writers):
                deferred_allocations[op.get_name()] = op
            else:
                _lay_out_fresh_allocation(op, writers)
            continue
        if deferred_allocations:
            # Place a deferred allocation at the first op that touches it,
            # whatever kind of op that is. In topological order the first
            # toucher is one of the allocation's mutation writers -- a reader
            # ahead of every writer would read uninitialized memory -- and
            # the up-front scan collects those as ComputedBuffers. The check
            # does not lean on that: an unexpected earlier toucher of another
            # kind (a collective reading the buffer, say) still meets a
            # laid-out allocation rather than one with no .layouts.
            for name in _touched_buffer_names(op) & deferred_allocations.keys():
                _lay_out_fresh_allocation(
                    deferred_allocations.pop(name), mutation_writers.get(name, [])
                )
        if isinstance(op, ComputedBuffer):
            layout = op.maybe_get_layout()
            if layout is None or layout.device.type != DEVICE_NAME:
                continue
            if isinstance(op.layout, MutationLayoutSHOULDREMOVE):
                target = _unwrapped_mutation_target(op)
                target_name = _mutation_target_name(op)
                # Look up the actual buffer node (unwraps TensorBox/StorageBox
                # wrappers that coarse_tile.py places around SpyreEmptyFallback).
                target_buf = V.graph.get_buffer(target_name) if target_name else None
                graph_input = V.graph.graph_inputs.get(target_name)
                target_stl = _target_device_layout(target, target_name)
                if (
                    target_stl is None
                    and graph_input is None
                    and not isinstance(target_buf, SpyreEmptyFallback)
                ):
                    # An internal buffer carries its STL on the producing op's
                    # layouts, already assigned earlier in this ordered loop.
                    layouts = getattr(target_buf, "layouts", None)
                    target_stl = next(iter(layouts)) if layouts else None
                if target_stl is None:
                    target_buf_layouts = getattr(target_buf, "layouts", None)
                    if not isinstance(target_buf, SpyreEmptyFallback) and (
                        target_buf_layouts and len(target_buf_layouts) > 1
                    ):
                        # target_buf is an ordinary multi-candidate ComputedBuffer
                        # (issue #3845): couple this op to the target via AllSameNode.
                        assert target_buf is not None
                        _handle_multi_candidate_cooutput(
                            op, target_buf, target_buf_layouts, target_name
                        )
                        continue
                    if not isinstance(target_buf, SpyreEmptyFallback):
                        # op gets no .layouts/.restick_cost_fn at all; any
                        # downstream consumer that requires them (e.g.
                        # optimize_restickify.py's hasattr(op,
                        # "restick_cost_fn") asserts) will fail loudly, but
                        # not with this root cause visible -- warn here so
                        # that failure is traceable back to this skip.
                        logger.warning(
                            "MutationLayoutSHOULDREMOVE target_stl=None, "
                            "skipping layout assignment: op=%s target_name=%r "
                            "buf_type=%s",
                            op.get_operation_name(),
                            target_name,
                            type(target_buf).__name__,
                        )
                        continue
                    # SpyreEmptyFallback target has no device layout yet —
                    # expected, not exceptional.
                    _handle_empty_fallback_mutation(op, target_buf, target_name)
                    continue
                rw = op_read_writes(op)
                output_dep = next(iter(rw.writes))
                args = _get_prop_args(rw.reads)
                caller_target_stl = target_stl

                # An unsupported write stick expression (an offset like v+32, or
                # an offset-free sub-stick write) needs the stick dim relocated
                # onto an alt layout, chosen differently per target kind.
                target_layout = target.get_layout()
                # The up-front scan is exhaustive, so a miss here means no alt is
                # needed rather than none being available.
                alt_stl = (
                    mutation_alts.get(target_name)
                    if isinstance(target_layout, FixedLayout)
                    and not isinstance(target_buf, SpyreEmptyFallback)
                    else None
                )
                if alt_stl is not None:
                    assert isinstance(target_layout, FixedLayout)
                    if graph_input is not None:
                        write_stick = device_coordinates(target_stl, output_dep, None)[
                            -1
                        ]
                        if is_stick_expr_offset_free(
                            write_stick,
                            get_elem_in_stick(
                                _mutation_layout_dtype(target_layout, target_stl)
                            ),
                        ):
                            # TODO: relocating this write needs a copy-back whose
                            # write dep spans the caller's host space. The copy-back
                            # takes N_ from its own write dep ranges, which describe
                            # the relocated orientation, so its stick extent would
                            # exceed the caller's allocation.
                            raise Unsupported(
                                f"offset-free sub-stick write to graph input "
                                f"{target_name} is not yet supported (write stick "
                                f"{write_stick!r}, size={target_layout.size})"
                            )
                        # A graph input holds only one device layout.
                        graph_input.layouts = [alt_stl]
                    else:
                        assert target_buf is not None
                        target_buf.layouts = [alt_stl]
                        _align_single_source_producer(
                            target_buf, alt_stl, mutation_consumer_counts
                        )
                    op._restickify_plan = (target_name, target_stl, alt_stl)
                    target_stl = alt_stl

                # When the scatter source carries QFP8WT EA (i.e. the value
                # being written was produced by quantize_weight_fp8_with_scale),
                # the destination must be QFP8WT too so that:
                #   1. reorder_nonstick_dims sees QFP8WT on k_cache and the
                #      deferred IA-rotate entry records QFP8WT EA.
                #   2. _ia_rotate_stl (with EA preservation) propagates QFP8WT
                #      into the required_stl of the _DeferredReorder.
                #   3. reorder_nonstick_dims_mutation rewrites the target's layout
                #      in place to that required_stl, so the scatter writes in
                #      2D-stick addressing with no copy-in / copy-back.
                # A graph input must already be QFP8WT: the caller's tensor keeps
                # the layout it was allocated with, so relabelling a STANDARD
                # input here would leave its device_tensor_layout() wrong for
                # every later reader.  Internal buffers are promoted.
                # Only an indirect scatter is a QFP8WT scatter.  A plain copy
                # (e.g. the clone of a QFP8WT weight) keeps its own layouts.
                source_is_qfp8wt = output_dep.is_indirect() and any(
                    any(
                        stl.element_arrangement == ElementArrangement.QFP8WT
                        for stl in a.layouts
                    )
                    for a in args
                    if a.dep.name != target_name
                )
                if (
                    source_is_qfp8wt
                    and graph_input is not None
                    and caller_target_stl.element_arrangement
                    != ElementArrangement.QFP8WT
                ):
                    raise Unsupported(
                        f"QFP8WT scatter into graph input {target_name} requires "
                        f"a QFP8WT destination; allocate it with "
                        f"torch_spyre.model_utils.zeros_qfp8wt "
                        f"(got {caller_target_stl.element_arrangement})"
                    )
                if source_is_qfp8wt:
                    qfp8wt_stl = target_stl.with_element_arrangement(
                        ElementArrangement.QFP8WT
                    )
                    if graph_input is not None:
                        graph_input.layouts = [qfp8wt_stl]
                    elif target_buf is not None:
                        target_buf.layouts = [qfp8wt_stl]
                    target_stl = qfp8wt_stl

                _check_mutation_bool_formats(op, args, target_stl)
                op.layouts = [target_stl]
                split_stl = None
                if alt_stl is None and len(args) == 1:
                    split_stl = _broadcast_new_stick_input_target(
                        args[0], target_stl, output_dep
                    )
                if split_stl is not None:
                    # Broadcast into the target's stick: same split as a clone.
                    op.restick_cost_fn = FixedInOutNode.from_args(
                        args, target_stl, [split_stl], op, output_dep
                    )
                else:
                    op.restick_cost_fn = AllSameNode.from_args(
                        args, [target_stl], output_dep, op
                    )
                continue
            op.decide_layout()
            rw = op_read_writes(op)
            output_dep = next(iter(rw.writes))
            args = _get_prop_args(rw.reads)
            output = op.get_layout()
            if not args:
                mem_reads = [r for r in rw.reads if isinstance(r, MemoryDep)]
                is_constant_fill = bool(mem_reads) and all(
                    isinstance(V.graph.get_buffer(r.name), SpyreConstantFallback)
                    for r in mem_reads
                )
                if is_constant_fill:
                    # Constant-fill ops (zeros_like, full, ones_like, ...) have no real
                    # memory layout — they can materialize in any stick orientation.
                    # spyre::full_with_layout stamps a FixedTiledLayout on the buffer
                    # during lowering to pin it to a specific layout; otherwise fall
                    # back to the generic single candidate.
                    if isinstance(output, FixedTiledLayout):
                        op.layouts = [output.device_layout]
                    else:
                        op.layouts = [generic_layout(op)]
                else:
                    logger.warning(
                        f"{op.get_name()} has no propagatable args but reads non-constant "
                        f"buffers {[r.name for r in mem_reads]}; falling back to generic layout"
                    )
                    op.layouts = [generic_layout(op)]
                op.restick_cost_fn = AnyInNode.from_args()
            elif isinstance(op.data, (Pointwise, Reduction, Scan)):
                op.layouts = compute_layouts(op, output, output_dep, args)
                if getattr(op, "_bool_carry_widened", False):
                    # unify_bool_formats widened the bool this copies for a loop
                    # carry, which staggers it. Restore its order here, where it runs
                    # once, not in the loop on every trip.
                    op.layouts = [
                        stl.with_element_arrangement(ElementArrangement.STANDARD)
                        for stl in op.layouts
                    ]
            else:
                logger.warning(f"Warning: unhandled node type {type(op.data)}")
        elif isinstance(op, _CollectiveKernel):
            # Must precede the FallbackKernel branch (_CollectiveKernel is one).
            # In-place collectives and waits have NoneLayout and own no buffer:
            # their inputs keep their layouts.  Out-of-place collectives own
            # their output buffer.
            if isinstance(op.layout, NoneLayout):
                pass
            elif isinstance(op, BroadcastKernel) or (
                isinstance(op, AllToAllKernel)
                and list(op.get_size()) == list(op.inputs[0].get_size())
            ):
                # Same shape as the input; the run op allocates it alike.
                input_buf = V.graph.get_buffer(op.inputs[0].get_name())
                op.layouts = list(input_buf.layouts)
                op.restick_cost_fn = AnyInNode.from_args()
            elif isinstance(op, AllToAllKernel):
                # Uneven splits change dim 0, so the input's layouts do not fit.
                # alltoall_run allocates the default layout for the output's
                # shape; AllToAllKernel codegen checks that its dim-0 rows have
                # the same contiguous device extent as the input's.
                op.layouts = [generic_layout(op)]
                op.restick_cost_fn = AnyInNode.from_args()
            elif isinstance(op, SpyreCollectiveKernel):
                op.layouts = [generic_layout(op)]
                op.restick_cost_fn = AnyInNode.from_args()
            else:
                logger.warning(f"unhandled collective type {type(op)}")
        elif isinstance(op, FallbackKernel):
            # FallbackKernel.create in PyTorch produces three cases:
            #   Case 1 (single tensor)  -> FixedLayout on the FallbackKernel itself
            #                              (PT >= 2.14, pytorch#184279; older
            #                              versions used MultiOutputLayout + 1
            #                              MultiOutput)
            #   Case 2 (tuple of N)     -> MultiOutputLayout + N MultiOutputs
            #   Case 3 (void/in-place)  -> NoneLayout       + 0 MultiOutputs
            # Case 1 is laid out like a MultiOutput; in cases 2 and 3 the
            # FallbackKernel carries no real tensor layout and the trailing
            # MultiOutputs are handled in their own branch below.
            if isinstance(op.layout, FixedLayout):
                op.layouts = [generic_layout(op)]
                op.restick_cost_fn = AnyInNode.from_args()
        elif isinstance(op, MultiOutput):
            op.layouts = [generic_layout(op)]
            op.restick_cost_fn = AnyInNode.from_args()
        elif isinstance(op, SpyreConstantFallback):
            op.layouts = [generic_layout(op)]
            op.restick_cost_fn = AnyInNode.from_args()
        elif isinstance(op, SpyreEmptyFallback):
            # Full-buffer placeholder allocated by _allocate_full_buffer.
            # Offer all valid STLs so the beam can commit to whichever layout
            # the mutation writers (fill, combine, copy) require.  The co-output
            # dep on each writer enforces that the committed STL matches the
            # writer's output STL — so the beam picks the right one rather than
            # defaulting to generic_layout (stick) and forcing infeasibility for
            # flat writers.
            op.layouts = _all_constant_layouts(op)
            op.restick_cost_fn = AnyInNode.from_args()
        elif isinstance(op, DeviceCopy):
            # spyre -> cpu: the output is a host tensor and carries no Spyre
            #     layout. Leave `.layouts` unset.
            # cpu -> spyre: the output is a fresh on-device buffer with no
            #     inherited tiling, so give it a new device layout.
            if op.get_layout().device.type == DEVICE_NAME:
                op.layouts = [generic_layout(op)]
                op.restick_cost_fn = AnyInNode.from_args()

        elif isinstance(op, (IndexPutFallback, ScatterFallback)):
            # Upstream routes some index_put and scatter forms to a mutating
            # fallback, which has no Spyre kernel. Reject here, not at run time.
            # TODO(issue#692, issue#4361): drop this once they lower on device.
            raise Unsupported(
                f"{op.python_kernel_name}: upstream lowers this form to a "
                f"mutating fallback, which has no Spyre kernel"
            )
        elif isinstance(op, SpyreArangeFallback):
            # A coordinate's device layout is fixed at construction, so it offers
            # no alternatives to propagate; committing it here lets consumers read
            # the stick constraint like they would from a graph input.
            op.layouts = [op.get_layout().device_layout]
            op.restick_cost_fn = AnyInNode.from_args()
        elif isinstance(op, ExternKernel):
            logger.warning(f"unhandled node type {type(op)}")
        else:
            logger.warning(f"unhandled operation type {type(op)}")

    # A deferred allocation nothing touched (dead writers removed after the
    # up-front scan, say) still needs a layout for the passes after this one.
    # Warn rather than stay silent: if the no-toucher assumption ever breaks,
    # an earlier reader the walk did not see was planned against a stale tag,
    # and this is the only place that would show it.
    for name, alloc in deferred_allocations.items():
        logger.warning(
            "laying out deferred allocation %s after the walk: no op touched "
            "it (writers dead, removed after the up-front scan, say)",
            name,
        )
        _lay_out_fresh_allocation(alloc, mutation_writers.get(name, []))

    _resolve_copy_back_candidates(operations)


def _real_layout_matches_op_size(
    node: ComputedBuffer, real: "FixedTiledLayout | FixedLayout"
) -> bool:
    """Is real_layout() actually usable as-is for this mutation op?

    MutationLayoutSHOULDREMOVE.real_layout() == self.get_buffer().layout --
    get_buffer() unwraps every BaseView (ReinterpretView included) and
    MutableBox on the way to the underlying storage, via
    unwrap_views/unwrap_view's `while isinstance(x, BaseView): x = x.data`
    loop, which deliberately discards a ReinterpretView's own
    size/stride/offset (that is the whole point of "unwrap"). That is only
    unsafe to reuse wholesale when the ReinterpretView's own placement is
    tied to a *loop variable* -- i.e. its offset has free symbols -- because
    then real_layout()'s full-underlying-buffer layout does not correspond
    to any single fixed region this op actually writes across iterations
    (e.g. one tile of a per-iteration-invariant while_loop operand --
    confirmed via test_map_mode_split_m/issue #3965, where the spliced
    body's own mutation op writes only a `[2, 6]` tile of a `[4, 2, 6]`
    invariant buffer at an offset like `12*u0`).

    A *static*, rank-preserving ReinterpretView slice (concrete, symbol-free
    offset) of a buffer that already has its own committed FixedTiledLayout
    is not that case: the op writes a fixed sub-region of a real,
    already-laid-out buffer once (e.g. constant_pad_nd's fill/copy ops writing
    the pad strip vs. the copied interior of the same padded output buffer),
    so real_layout() -- the target buffer's own layout -- is exactly right to
    reuse, size mismatch notwithstanding.  A rank-changing view is different:
    its logical coordinates cannot be indexed with the backing layout's
    strides, even when the offset is static, so it must use the clean logical
    layout built below.
    """
    # A Scatter's size is its iteration space, not the region it writes: it
    # stores into its target, so compare the target's rank instead. A scatter
    # into a rank-changing view is still rejected (#6719).
    logical_size = list(
        node.get_layout().size
        if isinstance(node.data, Scatter)
        else node.data.get_size()
    )
    if len(logical_size) != len(real.size):
        return False
    if list(node.get_layout().size) == list(real.size):
        return True
    target = node.get_layout().target
    while isinstance(target, MutableBox):
        target = target.data
    target_layout = getattr(target, "layout", None)
    if target_layout is None:
        return False
    return not sympy.sympify(target_layout.offset).free_symbols


def _clean_mutation_op_output_layout(node: ComputedBuffer) -> FixedLayout:
    """Build a well-formed FixedLayout describing what this mutation op writes.

    n.node.get_layout() (== the op's own MutationLayoutSHOULDREMOVE) cannot be
    passed to compute_layouts() as-is when the target is sliced: `.size` is a
    plain Layout attribute captured correctly at construction time (from the
    ReinterpretView target's own FixedLayout), but `.stride` is a *property*
    delegating to `self.real_layout().stride` -- i.e. the fully unwrapped
    underlying buffer's stride, which (per _real_layout_matches_op_size's
    docstring) can be a completely different rank/shape than this op's own
    write when the target is a ReinterpretView slice. Feeding that
    Frankenstein mix of "right size, wrong-rank stride" into compute_layouts
    (which reads output.size AND output.stride, e.g. _single_arg_op_layout's
    `c_stride = [concretize_expr(s) for s in output.stride]`) corrupts every
    candidate layout it derives.

    `.offset` is worse than stale -- it is simply never set.
    MutationLayoutSHOULDREMOVE.__init__ calls
    `super().__init__(device, dtype, size, None)`, a 4-positional-arg call
    that never passes `offset`, so Layout.__init__'s own default
    (`offset=Integer(0)`) always applies: `node.get_layout().offset` is
    unconditionally 0, regardless of what the target actually points at.
    When the target is a per-tile ReinterpretView (e.g. one map-mode tile of
    a while_loop-invariant operand, confirmed via test_map_mode_split_m/
    issue #3965), the *real* offset -- the one that places this tile within
    the full underlying buffer -- lives on that ReinterpretView's own
    `.layout.offset` (e.g. `12*u0`), not anywhere on the
    MutationLayoutSHOULDREMOVE wrapper. Silently using 0 here made every
    "iteration" of the coarse-tiled loop write to the same tile-0 location,
    which is exactly the observed bug: real numeric output that is wrong but
    does not crash, patterned along the tile boundaries.

    So: walk `node.layout.target` past only MutableBox wrapping (never
    BaseView/ReinterpretView unwrapping -- that is precisely the lossy step
    real_layout()/get_buffer() takes and the one this function exists to
    avoid) to find the first node with its own real Layout. If that layout's
    size matches this op's write size, its offset (and stride, when rank
    matches) is the real per-tile one and must be used. Otherwise (a bare
    pass-through target with no distinguishing layout of its own) fall back
    to this op's own size with natural contiguous strides and offset 0,
    exactly like Layout.__init__'s own default
    (`FlexibleLayout.contiguous_strides(size)`) uses when no stride is given.
    """
    from torch._inductor.ir import FlexibleLayout

    size = list(node.data.get_size())

    target = node.get_layout().target
    while isinstance(target, MutableBox):
        target = target.data
    target_layout = getattr(target, "layout", None)
    if isinstance(target_layout, Layout) and list(target_layout.size) == size:
        offset = target_layout.offset
        stride = target_layout.stride
        if len(stride) == len(size):
            return FixedLayout(
                node.get_device(), node.get_dtype(), size, stride, offset
            )
        return FixedLayout(
            node.get_device(),
            node.get_dtype(),
            size,
            FlexibleLayout.contiguous_strides(size),
            offset,
        )

    return FixedLayout(
        node.get_device(),
        node.get_dtype(),
        size,
        FlexibleLayout.contiguous_strides(size),
        0,
    )


def _resolve_none_layout_reads(reads):
    """Rename reads of NoneLayout mutation outputs to the buffer they mutate.

    This pass runs after scheduler init, so a read that follows an in-place op
    with no buffer of its own (e.g. a ``WaitKernel``) has been renamed to that
    op's ``MutationOutput``.  Its layout lives on the mutated buffer.
    """
    real_names = V.graph.scheduler.mutation_real_name
    renames = {}
    for dep in reads:
        real_name = real_names.get(dep.name)
        if real_name is not None and isinstance(
            V.graph.get_buffer(dep.name).layout, NoneLayout
        ):
            renames[dep.name] = real_name
    if not renames:
        return reads
    return [dep.rename(renames) for dep in reads]


def _leaf_scheduler_nodes(nodes):
    """Every node in ``nodes``, descending into ``FusedSchedulerNode``s."""
    for n in nodes:
        if isinstance(n, FusedSchedulerNode):
            yield from _leaf_scheduler_nodes(n.get_nodes())
        else:
            yield n


def propagate_mutation_layouts(
    nodes: list,
) -> list:
    """
    Second phase of layout propagation for mutation ops.

    ComputedBuffers with MutationLayoutSHOULDREMOVE are skipped in
    propagate_spyre_tensor_layouts because the scheduler needs to see the
    mutation layout during its initialisation to set up mutation tracking.
    This pass runs as a _pre_fusion_custom_pass (after scheduler init) to
    assign FixedTiledLayout to those remaining mutation ops.

    A counted loop reaches this pass as one ``LoopSchedulerNode`` (a
    ``FusedSchedulerNode``); its body's mutation ops are handled like any
    other, so the pass descends into it.
    """
    for n in _leaf_scheduler_nodes(nodes):
        if not (isinstance(n, SchedulerNode) and isinstance(n.node, ComputedBuffer)):
            continue
        if not isinstance(n.node.layout, MutationLayoutSHOULDREMOVE):
            continue
        if isinstance(n.node.data, (Pointwise, Scan, Reduction)):
            real = n.node.layout.real_layout()
            if isinstance(real, FixedTiledLayout) and _real_layout_matches_op_size(
                n.node, real
            ):
                n.node.layout = real
            else:
                # The op's own (pre-scheduler) deps, not ``n.read_writes``: the
                # scheduler renames loop vars and rebuilds indirect symbols, so
                # its deps would not match the indirect sizes compute_layouts
                # recovers from ``n.node``.
                rw = op_read_writes(n.node)
                output_dep = next(iter(rw.writes))
                args = _get_prop_args(_resolve_none_layout_reads(rw.reads))
                output = _clean_mutation_op_output_layout(n.node)
                if not args:
                    # No propagatable args -- e.g. a constant_pad_nd fill whose only
                    # read is a 0-d SpyreConstantFallback, skipped by _get_prop_args
                    # because it has no meaningful STL.
                    layouts = [_generic_layout_for(output)]
                else:
                    layouts = list(compute_layouts(n.node, output, output_dep, args))
                n.node.layout = FixedTiledLayout(
                    output.device,
                    output.dtype,
                    output.size,
                    output.stride,
                    layouts[0],
                    offset=output.offset,
                )
        else:
            logger.warning(
                f"propagate_mutation_layouts: unhandled mutation op {type(n.node.data)}"
            )

    return nodes
