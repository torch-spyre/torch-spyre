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

"""Buffer padding: the passes that pad buffers, and the rule for iterating
into padding.

The module holds three things:

- ``insert_bmm_padding`` pads a matmul's y on K at the host level, before
  stickification. Described below.
- ``insert_restickify_padding`` pads a restickify's buffers on the device only,
  so codegen's widened read and write stay within them.
- ``pad_iteration_space`` decides how far an op iterates on a dim whose device
  extent exceeds its host extent (#741). It is a query, not a pass, and changes
  no IR. Work division (through ``work_division.adjust_it_space_for_padding``)
  and codegen (``SpyreKernel.create_op_spec``) both call it, so the split work
  division commits and the iteration codegen emits cover the same extent.

Matmul K padding
----------------

``insert_bmm_padding`` pads y's K (row) dimension to a stick boundary for
BATCH_MATMUL_OP operations.  It runs in CustomPreSchedulingPasses before
stickification, while every buffer still carries a plain host FixedLayout.

Padding before stickification means the padded buffer is laid out and, if
needed, restickified like any user-written F.pad: propagate_spyre_tensor_layouts
chooses its device layout and finalize_layouts plans a restickify when the
matmul reads it through a view whose stick dim does not match.  Padding after
insert_restickify would instead have to grow a restickify output, whose device
layout and index expressions cannot be reconciled with a larger host extent.

K is never padded inside the stick.  When K is y's innermost host dim (a
transposed nn.Linear weight, issue #4208), the pass pads a row-major
``[.., K, N]`` copy of what the matmul reads, so K pads by whole rows and the
matmul reads the copy with N in the stick.  Padding K in place would put it in
the padded buffer's stick, and the copy of y's K elements would round up to
whole sticks, writing y's own padding lanes (garbage when y is restickified
or computed) over the zero fill: NaN in every output.

Only y is padded; x is left untouched.

For y, the following IR sequence is emitted:
  1. ComputedBuffer - output buffer allocation (FixedLayout)
  2. SpyreConstantFallback - fill constant (FixedLayout)
  3. ComputedBuffer - fill padding region (MutationLayoutSHOULDREMOVE)
  4. ComputedBuffer - copy input data (MutationLayoutSHOULDREMOVE)

y's padded buffer is built at the full K_padded host size by lower_pad_sequence.
reduction_ranges stays at K; the K→K_padded extension happens at SDSC codegen
time: _extend_matmul_k_to_padded in superdsc.py rounds sdsc_iteration_space[K]
up to the stick boundary before _create_sdsc_tensors runs.

x is left physically untouched.  The hardware masks within-stick elements of x
beyond the true K to zero, so extending the SDSC iteration to K_padded does not
introduce numerical error from x.

Deduplication of identical constants across multiple pad calls happens later
at the IR level via dedup_and_promote_constants.

x and y are identified via identify_matmul_inputs() using the BatchMatmul
generated_dim definition: y is the input whose index contains a symbol
present in the output but absent from x (N).  This handles M==K==N and
M=1 (decode phase) correctly.
"""

import dataclasses
import functools
import itertools
import math
import operator
import struct
import sys
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any, Callable, Union

import sympy
from sympy import EmptySet, Expr, FiniteSet, Interval, S, Set, Symbol, oo
import torch
from torch._inductor.dependencies import MemoryDep
from torch._inductor.dtype_propagation import DtypePropagationOpsHandler
from torch._inductor.dependencies import StarDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    Buffer,
    ComputedBuffer,
    DeviceCopy,
    FallbackKernel,
    FixedLayout,
    IRNode,
    InputBuffer,
    InputsKernel,
    Layout,
    MultiOutput,
    MutableBox,
    FlexibleLayout,
    MutationLayoutSHOULDREMOVE,
    Operation,
    Pointwise,
    Reduction,
    ReinterpretView,
    Scan,
    TorchBindObject,
    ops_wrapper,
)
from torch._inductor.ops_handler import DefaultHandler, WrapperHandler
from torch._inductor.utils import ceildiv, sympy_product
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from torch_spyre._C import (
    DataFormats,
    ElementArrangement,
    SpyreTensorLayout,
    get_elem_in_stick,
)

from . import config
from .constants import (
    BATCH_MATMUL_FP8_OP,
    BATCH_MATMUL_OP,
    DEVICE_NAME,
    FP16_MAX,
    FP16_MIN,
    STAGGERED_EAS,
)
from .errors import Unsupported
from .ir import (
    FixedTiledLayout,
    SpyreArangeFallback,
    SpyreCollectiveKernel,
    SpyreConstantFallback,
    SpyreEmptyFallback,
    WaitKernel,
)
from .logging_utils import get_inductor_logger
from .loop_facts import enclosing_loops, is_looped, read_advances_anywhere
from .loop_node import (
    LoopNode,
    OpsView,
    all_ops,
    flat_view,
    is_loop_carry_storage,
    move_after,
    move_before,
    record_member,
    top_level_entry,
)
from .op_spec import IndirectAccess
from .pass_utils import (
    concretize_expr,
    concretize_index,
    declared_max_or_none,
    device_coordinates,
    find_reduction_var,
    find_fx_node,
    forward_valid_elements,
    host_coordinates,
    identify_matmul_inputs,
    insert_dim_valid_elements,
    invalidate_op_read_writes,
    is_restickify_coords,
    join_consumer_loops,
    loop_induction_symbols,
    lower_pad_sequence,
    op_read_writes,
    patch_env,
    pin_fixed_copy_extent_to_declared_max,
    prepend_dim_valid_elements,
    redirect_computed_buffer_reads,
    reduced_loop_vars,
    replace_computed_buffer_body,
    try_device_coordinates,
)
from .views import compute_coordinates, matching_dim


logger = get_inductor_logger("padding")


def compute_padding(cur_size: int, dtype: torch.dtype) -> int:
    stick_size = get_elem_in_stick(dtype)
    pad = (stick_size - (cur_size % stick_size)) % stick_size
    return pad


def round_up_to_stick(cur_size: int, dtype: torch.dtype) -> int:
    """Round ``cur_size`` up to the next whole stick for ``dtype`` (no-op when
    already a stick multiple)."""
    return cur_size + compute_padding(cur_size, dtype)


def _qfp8wt_input(name: str) -> object:
    """The FX input of the ``spyre.qfp8wt`` that writes buffer ``name``, or
    ``None`` if no qfp8wt writes it.

    Read from the graph, not from a mark on the buffer.  This is the one place to
    follow FP8 data-movement ops between a qfp8wt and its matmul; none can sit
    there today (Inductor drops an aten.clone in the graph as a no-op).
    """
    q_fx = find_fx_node(name, V.graph)
    if q_fx is None or q_fx.target is not torch.ops.spyre.qfp8wt.default:
        return None
    return q_fx.args[0]


def _is_constant_pad(node: object) -> bool:
    return (
        isinstance(node, torch.fx.Node)
        and node.target is torch.ops.aten.constant_pad_nd.default
    )


def _qfp8wt_padded_k(name: str, k_val: int) -> bool:
    """Whether buffer ``name`` is an FP8 matmul RHS that already holds K rounded up
    to a stick, with zero rows past ``k_val``: a ``spyre.qfp8wt`` over a zero
    ``constant_pad_nd`` of dim -2 from ``k_val`` rows (``_pad_fp8_matmul_rhs``
    builds these, #2831)."""
    pad_fx = _qfp8wt_input(name)
    if not _is_constant_pad(pad_fx):
        return False
    assert isinstance(pad_fx, torch.fx.Node)
    pads, fill = pad_fx.args[1], pad_fx.args[2] if len(pad_fx.args) > 2 else 0
    # (before, after) pairs from the last dim back: dim -2 is the second pair.
    k_pad = round_up_to_stick(k_val, torch.float8_e4m3fn)
    expected = [0, 0, 0, k_pad - k_val] + [0] * (len(pads) - 4)
    return fill == 0 and list(pads) == expected


def _reads_k_on_dim0(matmul: ComputedBuffer, name: str, row_stride: int) -> bool:
    """Whether FP8 matmul ``matmul`` reads its K along dim 0 of row-major ``name``."""
    rw = matmul.get_read_writes()
    deps = [d for d in rw.reads if isinstance(d, MemoryDep) and d.name == name]
    k = reduced_loop_vars(deps, next(iter(rw.writes)))
    return len(deps) == len(k) == 1 and deps[0].index.coeff(k.pop()) == row_stride


def _pad_fp8_matmul_rhs(graph: GraphLowering) -> None:
    """Pad K (dim -2) of every rank-2 FP8 matmul RHS at its producer (#2831).

    The RHS of an FP8 matmul is whatever a ``spyre.qfp8wt`` writes: a weight, or
    a tensor computed in the graph.  Its QFP8WT buffer cannot be padded itself
    (#4308), but zero fp16 rows convert to zero fp8 rows, so the qfp8wt's fp16
    input is padded along K and the RHS is quantized once at [K_pad, N], however
    many ops read it.  The qfp8wt is rewritten in place: a rank-2 RHS keeps its
    row stride, so the index each reader built at lowering still holds.  An RHS
    the graph returns keeps its [K, N] shape, as a padded one reads back wrong
    (#6213), and so does one an extern kernel or fallback reads; the other
    readers then read one padded copy.  insert_bmm_padding skips a padded RHS
    (``_qfp8wt_padded_k``).

    Only a static, row-major, rank-2 RHS that no for_each_tile loop produces, and
    that every FP8 matmul reading it reads with K along dim 0 (not transposed, as
    in ``qfp8wt(w).t()``), is padded here; the others keep the generic path
    (#7422, #7423, #7424).  An
    RHS with N > stick off a stick multiple is not padded: an FP8 matmul that
    would need its K padded refuses it (#5924).
    """
    patch_env(V.graph)
    stick = get_elem_in_stick(torch.float8_e4m3fn)
    for op in list(flat_view(graph.operations)):
        if not isinstance(op, ComputedBuffer):
            continue
        name = op.get_name()
        q_fx = find_fx_node(name, V.graph)
        if not (
            q_fx is not None
            and q_fx.target is torch.ops.spyre.qfp8wt.default
            # Pad and qfp8wt would run on every trip of the loop (#7424).
            and not is_looped(op)
            # Padding dim -2 of rank > 2 changes the batch stride (#7422).
            and len(op.get_size()) == 2  # noqa: PLR2004
            # A symbolic K would pad from its declared maximum (#7423).
            and all(sympy.sympify(s).is_Integer for s in op.get_size())
        ):
            continue
        k, n = (int(s) for s in op.get_size())
        if (
            compute_padding(k, torch.float8_e4m3fn) == 0
            or (n > stick and n % stick != 0)
            or [concretize_expr(s) for s in op.get_layout().stride] != [n, 1]
        ):
            continue
        readers = [r for r in flat_view(graph.operations) if name in r.get_read_names()]
        # Pad only for FP8 matmuls that all read K along dim 0. A qfp8wt no FP8
        # matmul reads (an index_copy_ source), or one read transposed
        # (qfp8wt(w).t()), keeps its shape.
        matmuls = [
            r
            for r in readers
            if isinstance(r, ComputedBuffer)
            and isinstance(r.data, Reduction)
            and r.data.reduction_type == BATCH_MATMUL_FP8_OP
        ]
        if not matmuls or not all(_reads_k_on_dim0(m, name, n) for m in matmuls):
            continue
        # An extern kernel or fallback reads the buffer as it is: keep it [K, N],
        # like a graph output, and give the other readers the padded copy.
        keep = name in graph.get_output_names() or any(
            not isinstance(r, ComputedBuffer) for r in readers
        )
        readers = [r for r in readers if isinstance(r, ComputedBuffer)]
        if keep and not readers:
            continue
        size = [round_up_to_stick(k, torch.float8_e4m3fn), n]
        logger.debug(
            "insert_bmm_padding: padding FP8 matmul RHS %s K=%d -> K=%d (%s)",
            name,
            k,
            size[0],
            "padded copy" if keep else "in place",
        )
        device, src = op.get_device(), q_fx.args[0]
        assert isinstance(src, torch.fx.Node)
        padded, new_ops = lower_pad_sequence(
            src, size, device, V.graph.env[src].get_dtype(), 0, insert_before=q_fx
        )
        pad_fx = find_fx_node(padded.get_name(), V.graph)
        fp8 = torch.empty(size, dtype=torch.float8_e4m3fn, device=device)
        if keep:
            # Lower a qfp8wt FX node, as lower_pad_sequence does for the pad, so
            # the copy has origins and layout propagation gives it QFP8WT.
            with V.graph.graph.inserting_before(q_fx):
                copy_fx = V.graph.graph.call_function(
                    torch.ops.spyre.qfp8wt.default, (pad_fx,)
                )
                copy_fx.meta["val"] = fp8
            ops_before = len(graph.operations)
            V.graph.env[copy_fx] = copy_tb = V.graph.run_node(copy_fx)
            new_ops += graph.operations[ops_before:]
            _move_ops_before(flat_view(graph.operations), new_ops, op)
            # Same row stride, so each reader's index holds in the copy.
            for reader in readers:
                redirect_computed_buffer_reads(
                    reader,
                    {name: copy_tb.data.data.get_name()},
                    flat_view(graph.operations),
                    pass_name="insert_bmm_padding",
                    reason="read the padded copy of a kept FP8 matmul RHS (#2831)",
                )
            continue
        _move_ops_before(flat_view(graph.operations), new_ops, op)
        q_fx.replace_input_with(src, pad_fx)
        q_fx.meta["val"] = fp8

        # lower_qfp8wt's body over the padded input, read at the qfp8wt's own
        # index. Renaming the old body's read would not do: it indexes the
        # source (w.t(), a slice, 2 * w), not the padded rows. The defaults
        # bind this RHS's loader, not the last one of the loop.
        def inner_fn(index, _load=padded.make_loader(), _q=ops_wrapper("qfp8wt")):
            return _q(_load(index))

        body = dataclasses.replace(
            op.data, ranges=[sympy.Integer(s) for s in size], inner_fn=inner_fn
        )
        op.layout = FixedLayout(
            device, op.get_dtype(), body.ranges, [sympy.Integer(n), sympy.S.One]
        )
        replace_computed_buffer_body(
            op,
            body,
            flat_view(graph.operations),
            pass_name="insert_bmm_padding",
            reason="pad the FP8 matmul RHS's K (#2831)",
        )


def _padded_extent(
    sym: Symbol,
    extent_expr: Expr | int,
    accesses: Iterable[tuple[Sequence[Expr], Sequence[int]]],
) -> Expr:
    """Return the padded extent ``sym`` can iterate to, or ``extent_expr`` to keep
    the current one.

    ``sym`` grows to ``p`` only if ``extent_expr`` is concrete, ``sym`` is not in
    any dep's in-stick coordinate, and every occurrence of ``sym`` in every dep's
    device coordinates is a whole coordinate (an identity access) whose
    ``device_size`` is the same ``p`` greater than ``extent_expr``. Iterations
    past ``extent_expr`` then land in each tensor's own padding. A dep that does
    not read ``sym`` at all (a broadcast) does not constrain it.
    """
    if isinstance(extent_expr, int):
        extent = extent_expr
        extent_expr = sympy.Integer(extent_expr)
    else:
        if not extent_expr.is_Integer:
            # Not a concrete dim
            return extent_expr
        extent = int(extent_expr)

    grown_extent = None
    for device_coords, device_sizes in accesses:
        if device_coords[-1].has(sym):
            return extent_expr

        for coord, new_extent in zip(
            device_coords[:-1],
            device_sizes[:-1],
            strict=True,
        ):
            if coord == sym:
                if grown_extent is None:
                    if new_extent <= extent:
                        # This is not growing the iteration space.
                        return extent_expr

                    grown_extent = new_extent
                elif grown_extent != new_extent:
                    # The symbol occurs with different device sizes in
                    # different deps (or, unlikely, with different device sizes
                    # in different dimensions of the same dep).
                    return extent_expr

            elif coord.has(sym):
                return extent_expr

    return extent_expr if grown_extent is None else sympy.Integer(grown_extent)


def _pad_iteration_space(
    it_space: dict[Symbol, Expr],
    output_coords: Sequence[Expr],
    output_valid_elements: Mapping[tuple[int, ...], int],
    accesses: Sequence[tuple[Sequence[Expr], Sequence[int]]],
) -> dict[Symbol, Expr]:
    # Indirect access: the index tensor's padding holds garbage indices, so
    # iterating into it would read or write outside the indexed tensor.
    if any(
        coord.has(IndirectAccess) or not coord.free_symbols <= it_space.keys()
        for coords, _ in accesses
        for coord in coords
    ):
        return dict(it_space)
    # If valid_elements is an empty mapping, we can't tell padding from live
    # data, so we don't grow. (This would happen, anyway, because of the per-dim
    # check, but this states the rule outright.)
    if not output_valid_elements:
        return dict(it_space)

    candidates = {
        sym
        for coord in output_coords[:-1]
        for sym in coord.free_symbols
        if sym in it_space
    }

    adjusted_it_space = dict(it_space)
    for sym in candidates:
        grown = _padded_extent(sym, it_space[sym], accesses)
        # Grow only if the output is valid exactly up to the op's extent:
        # anything valid beyond it is live data, not padding.
        if grown != it_space[sym] and all(
            output_valid_elements.get((d,)) == it_space[sym]
            for d, coord in enumerate(output_coords[:-1])
            if coord == sym
        ):
            adjusted_it_space[sym] = grown

    return adjusted_it_space


def pad_iteration_space(
    it_space: dict[Symbol, Expr],
    output_coords: Sequence[Expr],
    output_valid_elements: Mapping[tuple[int, ...], int],
    accesses: Sequence[tuple[Sequence[Expr], Sequence[int]]],
) -> dict[Symbol, Expr]:
    """Return a copy of ``it_space`` with each padded output dim grown to its
    padded device extent.

    Only vars in the output's non-stick coordinates are candidates; every
    other var, including reduction vars, keeps its extent. See
    :func:`_padded_extent` for when a candidate grows. A candidate also needs
    the output to be valid up to exactly the op's extent on that dim. Rows valid
    beyond it are live data, not padding. Unknown (`{}`) ``valid_elements`` pads
    nothing.

    Work division calls this through
    :func:`~torch_spyre._inductor.work_division.adjust_it_space_for_padding`;
    codegen calls it directly with its kernel args, so both see the same
    extents.

    Args:
        it_space: Extent of each iteration var, in elements.
        output_coords: The output's device coordinates, one per device dim; the
            last is the in-stick coordinate.
        output_valid_elements: The output's valid elements: each group of device
            dims mapped to its real element count.
        accesses: ``(device_coords, device_size)`` for every tensor the op
            reads or writes, the output included. The two line up dim for dim.

    Returns:
        A new dict with the same keys, in the same order.
    """
    # An op in a tile loop pads like any other. _resize_device_layout has shrunk
    # each tiled dim to the tile, which drops its padding, so a tiled dim does
    # not grow; an untiled padded dim keeps its padded device extent (#6824)
    # and grows within it.
    return _pad_iteration_space(
        it_space, output_coords, output_valid_elements, accesses
    )


def carry_input_padding(
    op: Operation | None,
    out_stl: SpyreTensorLayout,
    output_dep: MemoryDep,
    reads: Iterable[tuple[SpyreTensorLayout, MemoryDep]],
) -> SpyreTensorLayout:
    """Return ``out_stl`` with each non-stick dim padded as the op's inputs pad
    it.

    A layout rule that builds its output STL from the host size (a reduction, or
    a pointwise op whose output is not laid out like an input) drops an input's
    padding: the output's dim keeps the host extent, so :func:`pad_iteration_space`
    finds it unpadded and does not grow the op. This grows such a dim to the
    padded extent the inputs agree on, so the op can split it as a pointwise op
    on the padded input itself does. ``valid_elements`` keeps the host extent, so
    the rows beyond it are padding.

    A device dim of the output is grown only if

    - it is not the stick dim, and its coordinate is a bare iteration var of
      concrete extent that no other output coordinate mentions;
    - its device size is that extent: a dim already larger is padded, or holds
      a slice, and is left alone;
    - ``valid_elements`` has a key for that dim alone;
    - :func:`_padded_extent` grows the var over ``reads``: every read of it is a
      bare non-stick coordinate whose device size is the same padded extent.
      A read that does not mention it (a broadcast) does not constrain it, and
      a var no read mentions is not grown;
    - every such read holds exactly the var's extent in ``valid_elements`` on
      that dim, so what lies beyond it is padding. A read of a slice of a
      larger live buffer (the first 61 of 64 rows) carries nothing: padding the
      output then would be the compiler's choice, not the input's.

    Nothing is grown when a read cannot be coordinatized on its layout (it would
    be restickified, and the layout it gets then is not this one), or when any
    read's index holds a symbol that is not one of its iteration vars, such as
    an indirect index, as :func:`_pad_iteration_space` refuses an indirect
    access.

    Nothing is grown either for an op whose output layout is tied to another
    op's, or that :func:`pad_iteration_space` would not grow:

    - an op inside a loop: :func:`pad_iteration_space` keeps a looped op at its
      valid extent, so it would not write the padding rows;
    - a mutation (``MutationLayoutSHOULDREMOVE``): every op that writes a
      buffer in place must commit the same layout, and only some of them would
      grow, as the reads each one sees differ;
    - a loop carry's storage (:func:`is_loop_carry_storage`): the loop body
      writes it in place, at the storage's layout, from inside the loop.

    Args:
        op: The op the layout is for, or None when the caller has none. None
            skips only the checks above.
        out_stl: The candidate output layout.
        output_dep: The op's write of the output.
        reads: ``(layout, dep)`` for each input read, one per candidate layout
            when an input has several: a var grows only if every candidate
            agrees.

    Returns:
        ``out_stl`` itself if no dim grows, else a new layout.
    """
    if op is not None and (
        enclosing_loops(op)
        or isinstance(getattr(op, "layout", None), MutationLayoutSHOULDREMOVE)
        or is_loop_carry_storage(op)
    ):
        return out_stl
    out_coords = try_device_coordinates(out_stl, output_dep, None)
    if out_coords is None:
        return out_stl

    accesses: list[tuple[list[Expr], list[int]]] = []
    read_valid_elements = []
    for stl, dep in reads:
        # A symbol in the index that is not an iteration var is an indirect
        # index (or a size): the coordinates below drop it, so check here.
        if not dep.index.free_symbols <= dep.ranges.keys():
            return out_stl
        coords = try_device_coordinates(stl, dep, None)
        if coords is None or any(coord.has(IndirectAccess) for coord in coords):
            return out_stl
        accesses.append((coords, list(stl.device_size)))
        read_valid_elements.append(stl.valid_elements)

    device_size = list(out_stl.device_size)
    valid_elements = forward_valid_elements(out_stl)
    for dim, coord in enumerate(out_coords[:-1]):
        if not isinstance(coord, Symbol) or coord not in output_dep.ranges:
            continue
        extent = sympy.sympify(output_dep.ranges[coord])
        if not extent.is_Integer or device_size[dim] != extent:
            continue
        if (dim,) not in valid_elements:
            continue
        if any(c.has(coord) for d, c in enumerate(out_coords) if d != dim):
            continue
        grown = _padded_extent(coord, extent, accesses)
        if grown != extent and all(
            valid.get((d,)) == extent
            for (coords, _), valid in zip(accesses, read_valid_elements, strict=True)
            for d, c in enumerate(coords)
            if c == coord
        ):
            device_size[dim] = int(grown)
            valid_elements[(dim,)] = int(extent)

    if device_size == list(out_stl.device_size):
        return out_stl
    return SpyreTensorLayout(
        device_size,
        list(out_stl.stride_map),
        out_stl.device_dtype,
        valid_elements,
        out_stl.element_arrangement,
    )


def _move_ops_before(
    operations: list[Operation] | OpsView, new_ops: list[Operation], anchor: Operation
) -> None:
    """Relocate *new_ops* to sit immediately before *anchor* in *operations*.

    ``run_node`` appends each newly lowered op at the end of ``operations``;
    this helper moves them to just before the op that consumes them so
    topological order is preserved.
    """
    for o in new_ops:
        move_before(operations, anchor, o)


def restride_loop_step(
    step: Expr,
    size: list[int],
    stride: list[int],
    padded_stride: list[int],
    buffer_name: str,
) -> Expr:
    """The per-trip step of a loop that walks ``buffer_name``, in the padded buffer.

    ``step`` is the loop variable's coefficient in a read of the unpadded buffer,
    so it is a whole number of positions along one of that buffer's dims:
    ``step = count * stride[d]``. Padding grows some dims, so the stride of every
    dim outside the padded one can change (the per-expert stride of a tiled weight
    goes from 67 * 128 to 128 * 128). The step in the padded buffer is
    ``count * padded_stride[d]``.

    ``count`` is 1 for one position and above 1 for a tile of several, and the
    count must stay inside the dim. Dims of size one are never stepped, so they
    cannot own the step. If two dims could own it the loop cannot be re-strided,
    and this raises ``Unsupported`` rather than guess or leave a step that walks
    the padded buffer by the unpadded stride (#5573). A step that no dim owns is
    returned unchanged.
    """
    dims = [d for d in range(len(stride)) if size[d] > 1 and stride[d] > 0]
    # Every dim that could own the step: a whole number (1 or more) of positions
    # along it, staying inside it. In a contiguous layout this is at most one dim
    # (stride[d] = stride[d + 1] * size[d + 1], so a multiple of an inner stride
    # that fits inside the inner dim is smaller than the outer stride). A layout
    # that is not contiguous (a transposed or column-major read-copy buffer) can
    # give two readings of one step, and re-striding the wrong one would read the
    # wrong place after the first trip, so it is rejected, not resolved by
    # preferring an exact match.
    owners = [d for d in dims if step % stride[d] == 0 and step // stride[d] < size[d]]
    if len(owners) > 1:
        raise Unsupported(
            f"insert_bmm_padding: cannot tell which dim of {buffer_name} the loop "
            f"steps by {step} (strides {stride}, sizes {size}); the padded "
            f"buffer's per-trip step would be wrong"
        )
    if not owners:
        return step
    d = owners[0]
    return sympy.Integer(step // stride[d] * padded_stride[d])


class _PaddedLoadHandler(WrapperHandler):
    """Redirect every ``load`` of ``orig_name`` to ``padded_name``, re-striding
    the index.

    The matmul's inner_fn loads y through whatever view the graph applied (a
    plain ``[K, N]`` buffer, a transposed ``nn.Linear`` weight, an unsqueezed
    batch dim, ...), so the flat index it produces is expressed against y's own
    host strides.  The padded buffer holds the same logical coordinates at the
    strides of the padded shape.  Each load's index is therefore decomposed
    into host coordinates against y's layout and re-composed with the padded
    buffer's indexer.

    This wraps the live index (see AGENTS.md "Compiler Pass Conventions")
    rather than re-deriving y's coordinates from the matmul's dim order, so
    any view stays correct by construction.
    """

    def __init__(
        self,
        inner,
        orig_name: str,
        orig_size: list[int],
        orig_stride: list[int],
        padded_name: str,
        padded_indexer,
        var_ranges: dict,
        padded_stride: list[int],
        orig_offset: int = 0,
    ):
        super().__init__(inner)
        self._orig_name = orig_name
        self._orig_size = orig_size
        self._orig_stride = orig_stride
        self._padded_name = padded_name
        self._padded_indexer = padded_indexer
        self._var_ranges = var_ranges
        self._padded_stride = padded_stride
        self._orig_offset = orig_offset

    def load(self, name, index):
        if name != self._orig_name:
            return super().load(name, index)
        index = concretize_index(sympy.sympify(index), set(self._var_ranges))
        # A view's coordinates start at its layout's offset (0 for a buffer).
        index = index - self._orig_offset
        # A loop induction variable is not an iteration variable of this op, so
        # ``compute_coordinates`` cannot place it and would drop the term; the
        # padded read would then read tile 0 on every trip. Take the term out,
        # decompose the rest, and add it back at the padded buffer's stride.
        loop_term = sympy.S.Zero
        for symbol in loop_induction_symbols(index, self._var_ranges):
            step = index.coeff(symbol)
            if step != 0:
                loop_term += symbol * restride_loop_step(
                    step,
                    self._orig_size,
                    self._orig_stride,
                    self._padded_stride,
                    self._orig_name,
                )
                index = index - step * symbol
        coords = compute_coordinates(
            self._orig_size, self._orig_stride, self._var_ranges, index
        )
        return super().load(self._padded_name, self._padded_indexer(coords) + loop_term)


def _rebuild_matmul(
    op: ComputedBuffer,
    y_buf: Buffer | ReinterpretView,
    y_padded_buf: Buffer,
    operations: list[Operation] | OpsView,
) -> ComputedBuffer:
    """Rebuild the matmul ComputedBuffer so y's loader reads from the padded buffer.

    Wraps the original inner_fn with ``_PaddedLoadHandler`` so x's loading (and
    any view applied to y) is preserved unchanged; only the buffer y's loads
    resolve to, and the strides of their index, change.  reduction_ranges stays
    at K; the K→K_padded extension happens at SDSC codegen time via
    _extend_matmul_k_to_padded in superdsc.py.

    y's host dims are [.., K, N] in the common case, but need not be: a
    transposed ``nn.Linear`` weight is [N, K] (issue #4208), and a coarse-tile
    read-copy buffer for a loop-invariant y can be transposed and column-major
    (see test_bmm_invariant_y_unaligned_k_pads_for_each_tile).  Re-striding the live load
    index covers all of these without knowing which position K occupies.

    ``y_buf`` may be a ``ReinterpretView`` of y's buffer (``_y_read_view``): the
    load index is then decomposed against the view's size, stride and offset.
    """
    reduction = op.data
    assert isinstance(reduction, Reduction)

    orig_inner_fn = reduction.inner_fn
    y_name = y_buf.get_name()
    y_layout = y_buf.get_layout()
    y_size = [concretize_expr(s) for s in y_layout.size]
    y_stride = [concretize_expr(s) for s in y_layout.stride]
    y_offset = concretize_expr(y_layout.offset)
    padded_name = y_padded_buf.get_name()
    padded_indexer = y_padded_buf.get_layout().make_indexer()
    y_padded_stride = [concretize_expr(s) for s in y_padded_buf.get_layout().stride]

    def new_inner_fn(
        index,
        reduction_index,
        _orig_inner_fn=orig_inner_fn,
        _reduction=reduction,
    ):
        # Loop-variable ranges are needed to decompose a flat index into
        # coordinates.  Read them from the reduction at call time so later
        # passes that re-range the op (coarse tiling) stay consistent.
        var_ranges = {
            sym: rng
            for sym, rng in [
                *zip(index, _reduction.ranges),
                *zip(reduction_index, _reduction.reduction_ranges),
            ]
            if isinstance(sym, sympy.Symbol)
        }
        handler = _PaddedLoadHandler(
            V.ops,
            y_name,
            y_size,
            y_stride,
            padded_name,
            padded_indexer,
            var_ranges,
            y_padded_stride,
            y_offset,
        )
        with V.set_ops_handler(handler):
            return _orig_inner_fn(index, reduction_index)

    object.__setattr__(reduction, "inner_fn", new_inner_fn)
    # reduction_ranges stays at K; no extension here.

    return replace_computed_buffer_body(
        op,
        reduction,
        operations,
        pass_name="insert_bmm_padding",
        reason="redirect matmul to padded input",
    )


def _k_owns_host_dim(
    coord: Expr, dim_size: int, reduction_var, k_val: int, op_vars: set
) -> bool:
    """Whether y's buffer holds K as one whole host dim, so padding that dim pads K.

    K's host coordinate must be the reduction variable alone, over a dim of exactly
    K.  Otherwise the matmul reads y through a view, and growing that dim to
    K_padded pads the wrong thing: a view that folds K into a wider dim
    (``n + N * k``, a ``[B, G * N]`` buffer read as ``[B, G, N]``) or a dim with
    more than K rows (a slice along K) would be shrunk, or would keep rows past K
    in the padded reduction.  A coordinate with symbols that are not the op's own
    is left to the in-place padding.
    """
    if coord.free_symbols - op_vars:
        return True
    return sympy.expand(coord - reduction_var) == 0 and dim_size == k_val


def _read_advances_per_trip(op: ComputedBuffer, dep: MemoryDep) -> bool:
    """Whether a for_each_tile loop around ``op`` moves its ``dep`` read every trip.

    The padding ops do not advance (they read ``y`` at a fixed address), so a padded
    copy of such a read would pad the first trip's tile on every trip.
    """
    return read_advances_anywhere(op, dep)


def _y_read_view(
    op: ComputedBuffer,
    y_buf: Buffer,
    y_dep: MemoryDep,
    reduction_var,
    k_val: int,
    k_off_stick: bool = False,
) -> tuple[ReinterpretView, int]:
    """The elements of ``y_buf`` the matmul reads, as a view of it, and its K dim.

    The read index is ``offset + sum(stride * var)`` over the matmul's own variables,
    which is the view: one dim per variable, over the variable's range, with its
    coefficient as stride.  The dims are ordered by stride, outermost first, so a
    copy of the view keeps ``y_buf``'s element order.  K is the dim of
    ``reduction_var``.  A read that is not a view of distinct elements (a floor-div
    or modulo index, a stride that is not a positive integer, overlapping dims)
    raises ``Unsupported``.
    """
    ranges = dict(y_dep.ranges)
    index = concretize_index(sympy.sympify(y_dep.index), set(ranges))
    for symbol in loop_induction_symbols(index, ranges):
        index = index - index.coeff(symbol) * symbol
    index = sympy.expand(index)
    variables = [v for v in ranges if v in index.free_symbols]
    strides = {v: index.coeff(v) for v in variables}
    offset = sympy.expand(index - sum(strides[v] * v for v in variables))

    def unsupported(reason: str) -> Unsupported:
        return Unsupported(
            f"insert_bmm_padding: {op.get_name()} reads {y_buf.get_name()} at "
            f"{y_dep.index}, {reason}"
        )

    if not (
        offset.is_Integer
        and offset >= 0
        and all(st.is_Integer and st > 0 for st in strides.values())
    ):
        raise unsupported("which is not offset + stride * variable")
    if reduction_var not in strides or concretize_expr(ranges[reduction_var]) != k_val:
        raise unsupported(f"which does not read K={k_val} along {reduction_var}")
    dims = sorted(variables, key=lambda v: strides[v], reverse=True)
    size = [concretize_expr(ranges[v]) for v in dims]
    stride = [int(strides[v]) for v in dims]
    # Distinct elements: each dim's stride steps past everything the inner dims reach.
    reach = 1
    for st, n in zip(reversed(stride), reversed(size)):
        if st < reach:
            raise unsupported("whose dims overlap")
        reach += st * (n - 1)
    if k_off_stick and len(dims) > 1 and dims[-1] == reduction_var:
        # Keep K out of the innermost dim, where the padded buffer's stick
        # goes, so K pads by whole rows (see insert_bmm_padding).
        perm = list(range(len(dims) - 2)) + [len(dims) - 1, len(dims) - 2]
        dims = [dims[i] for i in perm]
        size = [size[i] for i in perm]
        stride = [stride[i] for i in perm]
    layout = FixedLayout(
        y_buf.get_device(),
        y_buf.get_dtype(),
        [sympy.Integer(n) for n in size],
        [sympy.Integer(st) for st in stride],
        sympy.Integer(int(offset)),
    )
    return ReinterpretView(data=y_buf, layout=layout), dims.index(reduction_var)


def insert_bmm_padding(graph: GraphLowering) -> None:
    """
    Pad y's K (row) dimension for each BATCH_MATMUL_OP to a stick boundary.

    An FP8 matmul RHS is first padded at its ``spyre.qfp8wt`` producer
    (``_pad_fp8_matmul_rhs``); the matmuls that read it padded are skipped here.

    Mutates ``operations`` in place.  New buffers for y are inserted immediately
    before the matmul that consumes them to preserve topological order.

    x is left entirely untouched.  y's padded buffer is built at K_padded host
    size by lower_pad_sequence; reduction_ranges stays at K so the IR iteration
    space is unchanged.  The K→K_padded widening happens at SDSC codegen time.

    x and y are identified via identify_matmul_inputs() using the BatchMatmul
    generated_dim definition: y is the input whose index contains a symbol
    present in the output but absent from x (N).  This handles M==K==N and
    M=1 (decode phase) correctly.

    y's buffer is padded in place when it holds K as one whole host dim.  When the
    matmul reads it through a view that does not (a reshape folding K into a
    wider dim, or a slice along K; see ``_k_owns_host_dim``), the padded buffer is
    a copy of the elements the matmul reads, in y's element order, with K padded
    (``_y_read_view``), unless a for_each_tile loop moves that read every trip.

    Deduplication of identical constants across multiple pad calls happens later
    at the IR level via dedup_and_promote_constants.
    """
    _pad_fp8_matmul_rhs(graph)
    operations = flat_view(graph.operations)
    for op in list(operations):
        if not isinstance(op, ComputedBuffer):
            continue
        reduction = op.data
        if not isinstance(reduction, Reduction):
            continue
        if reduction.reduction_type not in [BATCH_MATMUL_OP, BATCH_MATMUL_FP8_OP]:
            continue

        rw = op.get_read_writes()
        reads = [r for r in rw.reads if hasattr(r, "name")]
        if len(reads) != 2:  # noqa: PLR2004
            continue

        # Skip aligned-K matmuls early before any x/y identification.
        # Aligned-K matmuls need no padding regardless of input layout, and
        # skipping here avoids a spurious warning for e.g. decode-phase SDPA
        # attention where constant-folded dimensions cause identify_matmul_inputs
        # to fail.
        k_val = concretize_expr(reduction.reduction_ranges[0])
        first_buf = next(
            (graph.get_buffer(d.name) for d in reads if graph.get_buffer(d.name)),
            None,
        )
        assert first_buf is not None, (
            f"insert_bmm_padding: no input buffer found for matmul {op.get_name()}"
        )
        dtype = first_buf.get_dtype()
        if compute_padding(k_val, dtype) == 0:
            continue

        write_dep = next(iter(rw.writes))
        x_dep, y_dep = identify_matmul_inputs(reads, write_dep)

        reduction_var = find_reduction_var((x_dep,), write_dep)

        # y's K host dim: the dim whose host coordinate contains reduction_var.
        y_buf_tmp = graph.get_buffer(y_dep.name)
        y_host_k_dim: int | None = None
        y_h_coords: list[Expr] = []
        if y_buf_tmp is not None and isinstance(y_buf_tmp.get_layout(), FixedLayout):
            y_h_coords = host_coordinates(y_buf_tmp.get_layout(), y_dep, None)
            y_host_k_dim = next(
                (
                    i
                    for i, c in enumerate(y_h_coords)
                    if reduction_var in c.free_symbols
                ),
                None,
            )
        if y_host_k_dim == 0 and _qfp8wt_padded_k(y_dep.name, k_val):
            continue  # padded at its producer by _pad_fp8_matmul_rhs
        y_q_src = _qfp8wt_input(y_dep.name) if y_host_k_dim == 0 else None
        if y_q_src is not None and not _is_constant_pad(y_q_src):
            assert y_buf_tmp is not None
            y_size, stick = y_buf_tmp.get_size(), get_elem_in_stick(torch.float8_e4m3fn)
            y_n = concretize_expr(y_size[-1])
            if len(y_size) == 2 and y_n > stick and y_n % stick != 0:  # noqa: PLR2004
                # The FP8 matmul gives wrong values at this N (#5924); padding K
                # would not change that.
                raise Unsupported(
                    f"FP8 matmul RHS with N={y_n}: N > {stick} must be a multiple of {stick} (#5924)"
                )

        # When y's buffer does not hold K as one whole host dim, pad a copy of what
        # the matmul reads instead.  A read that a loop moves every trip keeps the
        # in-place padding.
        y_read: ReinterpretView | None = None
        y_read_k_dim = 0
        k_off_stick = False
        if y_host_k_dim is not None and not _read_advances_per_trip(op, y_dep):
            assert y_buf_tmp is not None
            if y_host_k_dim == len(y_h_coords) - 1 and len(y_h_coords) > 1:
                # K is y's innermost host dim (an nn.Linear weight read as
                # w.t()), so padding y in place would pad K inside the
                # stick: the copy of y's K elements rounds up to whole
                # sticks and carries y's own padding lanes (garbage, for a
                # restickified or computed y) over the zero fill. Pad a
                # row-major [.., K, N] copy instead, so K pads by whole rows
                # and the matmul reads it with N in the stick, as it wants.
                try:
                    y_read, y_read_k_dim = _y_read_view(
                        op, y_buf_tmp, y_dep, reduction_var, k_val, k_off_stick=True
                    )
                    k_off_stick = True
                except Unsupported as e:
                    logger.debug("insert_bmm_padding: padding y in place: %s", e)
            if not k_off_stick and not _k_owns_host_dim(
                y_h_coords[y_host_k_dim],
                concretize_expr(y_buf_tmp.get_layout().size[y_host_k_dim]),
                reduction_var,
                k_val,
                set(y_dep.ranges),
            ):
                y_read, y_read_k_dim = _y_read_view(
                    op, y_buf_tmp, y_dep, reduction_var, k_val
                )

        x_name = x_dep.name
        y_name = y_dep.name
        x_buf = graph.get_buffer(x_name)
        y_buf = graph.get_buffer(y_name)
        if x_buf is None or y_buf is None:
            continue

        device = x_buf.get_device()
        pad = compute_padding(k_val, dtype)

        k_padded = k_val + pad

        logger.debug(
            "insert_bmm_padding: padding %s K=%d -> K=%d (pad=%d)",
            op.get_name(),
            k_val,
            k_padded,
            pad,
        )

        # The FX node for the matmul is used as the insertion anchor so padding
        # nodes are placed immediately before the matmul in the FX graph,
        # minimising their live range.
        matmul_fx_node = next(iter(op.origins))

        # --- Pad y only ---
        # y's K dimension is y's row (mb) dimension.  Padding it to K_padded
        # ensures rows K..K_padded-1 of y are zero-filled so the hardware
        # accumulates no contribution from those rows.
        # lower_pad_sequence builds the padded buffer at K_padded host size;
        # reduction_ranges is NOT changed.  superdsc._extend_matmul_k_to_padded
        # widens sdsc_iteration_space[K] to K_padded at SDSC codegen time.
        # y as it is padded and redirected: its buffer, or the part of it the
        # matmul reads when the buffer does not hold K as one whole dim.
        y_src: Buffer | ReinterpretView = y_buf if y_read is None else y_read
        y_size = [concretize_expr(s) for s in y_src.get_size()]
        if y_read is not None:
            y_k_dim = y_read_k_dim
        elif y_host_k_dim is None:
            y_k_dim = len(y_size) - 2
        else:
            y_k_dim = y_host_k_dim
        y_padded_size = list(y_size)
        y_padded_size[y_k_dim] = k_padded
        patch_env(V.graph)
        # A view is padded from the view itself: an FX node for the buffer would
        # pad the whole buffer.
        y_fx_node = None if y_read is not None else find_fx_node(y_name, V.graph)

        # No orig_stl: this pass runs before stickification, so the new ops keep
        # host FixedLayouts and propagate_spyre_tensor_layouts lays them out.
        y_padded_buf, y_new_ops = lower_pad_sequence(
            y_fx_node,
            padded_size=y_padded_size,
            device=device,
            dtype=dtype,
            dim=y_k_dim,
            insert_before=matmul_fx_node,
            arg_buf=y_src if y_fx_node is None else None,
            row_major=k_off_stick,
        )

        # --- Relocate new ops before the matmul ---
        # run_node appended them at the end of operations; move before op.
        _move_ops_before(operations, y_new_ops, op)

        # When coarse-tiling runs pre-stickification, the consuming matmul
        # already sits in a loop.  The padding ops must join it so they remain
        # contiguous in the loop group.
        if is_looped(op):
            levels = enclosing_loops(op)
            for new_op in y_new_ops:
                if isinstance(new_op, ComputedBuffer):
                    # The padding op re-runs identical work every trip and reads y
                    # at a fixed address, so its index has no loop term.
                    # TODO(#5863 8.3): like the restickify copy of #6277, this
                    # loop-invariant copy inherits the matmul's loop_tiled_dims, which
                    # are indexed against the matmul's dims, not the copy's; clear them
                    # (or place the copy before the node) when padding is node-aware.
                    record_member(
                        new_op,
                        [
                            (level.tiled_dims, level.tiled_reduction_dims)
                            for level in levels
                        ],
                    )

        # --- Rebuild matmul inner_fn to load y from the padded buffer ---
        # x is left entirely untouched: the original inner_fn's x loader is
        # preserved as-is.  Only y's loads are redirected to the padded buffer.
        _rebuild_matmul(op, y_src, y_padded_buf, operations)


# --------------------------------------------------------------------------- #
# insert_restickify_padding                                                   #
# --------------------------------------------------------------------------- #


def _write_dep(op):
    """Return op's write dependency on the buffer it produces."""
    writes = [d for d in op_read_writes(op).writes if hasattr(d, "name")]
    assert len(writes) == 1, (
        f"_write_dep: {op.get_name()} has {len(writes)} named writes, want exactly 1"
    )
    return writes[0]


def _restickify_input(op, graph: GraphLowering):
    """Return ``(in_dep, in_buf, in_layout)`` for a restickify's single input, or
    ``(None, None, None)`` if ``op`` cannot be one: it must have exactly one
    named read whose buffer has a FixedTiledLayout.
    """
    # Callers that already know op is a confirmed restickify can assume this
    # succeeds.
    reads = [r for r in op_read_writes(op).reads if hasattr(r, "name")]
    if len(reads) != 1:
        return None, None, None
    in_dep = reads[0]
    in_buf = graph.get_buffer(in_dep.name)
    if in_buf is None:
        return None, None, None
    in_layout = in_buf.get_layout()
    if not isinstance(in_layout, FixedTiledLayout):
        return None, None, None
    return in_dep, in_buf, in_layout


def _host_dim_carrying_sym(host_coords: list[Expr], sym) -> int | None:
    """Return the outermost host dim whose coordinate carries ``sym``, or None."""
    # A symbol whose range spans more than one tile can appear split across
    # several coordinates (e.g. v // 64 in one, v % 64 in another); the
    # outermost (lowest-index) one is the governing dim.
    for dim, coord in enumerate(host_coords):
        if sym in coord.free_symbols:
            return dim
    return None


def _device_dim_carrying_sym(stl: SpyreTensorLayout, write_dep, sym) -> int | None:
    """Return the outermost non-within-stick ``device_size`` dim whose device
    coordinate carries ``sym`` (the free symbol of some host dim), or None.
    """
    # Two host dims can share a dim size, so only the symbol unambiguously
    # identifies the dim.  A symbol whose range spans more than one tile can
    # appear split across several coordinates (e.g. v // 64 in one, v % 64 in
    # another); the outermost (lowest-index) one is the governing dim.
    device_coords = device_coordinates(stl, write_dep)
    for dim in range(len(device_coords) - 1):
        if sym in device_coords[dim].free_symbols:
            return dim
    return None


def _written_extent(stl: SpyreTensorLayout, write_dep, device_dim: int, sym) -> int:
    """Number of positions the write covers along ``device_dim``.

    Normally that dim's coordinate is ``sym`` alone, so its extent is the range of
    ``sym``.  A collapsed factorized dim (for example the contraction dim K of a
    ``[N, heads, D]`` weight, coordinate ``128*heads + D``) is written by several
    loop variables together; its extent is the highest coordinate written, plus
    one.  Those variables' ranges must be used, or the write looks like a slice of
    the dim.
    """
    coord = device_coordinates(stl, write_dep)[device_dim]
    if len(coord.free_symbols) <= 1:
        return concretize_expr(write_dep.ranges[sym])
    last = coord.xreplace(
        {v: concretize_expr(write_dep.ranges[v]) - 1 for v in coord.free_symbols}
    )
    return int(last) + 1


def _stick_symbol(stl: SpyreTensorLayout, dep) -> object | None:
    """Return dep's within-stick device coordinate's free symbol against stl,
    or None if it has none (e.g. a symbol-free size-1 stick, or a scalar /
    zero-dim layout with no coords at all).
    """
    device_coords = device_coordinates(stl, dep)
    if not device_coords:
        return None
    # A coefficient or offset on the coordinate doesn't add free symbols, so
    # e.g. 2*(Mod(var, 32)) + 1 and Mod(var, 32) both resolve to {var}.
    syms = device_coords[-1].free_symbols
    if not syms:
        return None
    assert len(syms) == 1, (
        f"_stick_symbol: within-stick coordinate {device_coords[-1]} carries "
        f"{len(syms)} free symbols, want exactly 1"
    )
    return next(iter(syms))


def _split_sliced_restickify(op: Operation, graph: GraphLowering) -> None:
    """Split a restickify written straight into a slice of another buffer (the
    pieces of a ``torch.cat``) into a restickify into a fresh buffer, then a
    plain copy of that buffer into the slice (#6163).

    ``is_restickify_op`` needs a ``FixedTiledLayout`` output, and a write into a
    slice has a ``MutationLayoutSHOULDREMOVE`` one, so the padding pass would skip
    it.  Codegen still sees a restickify (``is_restickify_coords``) and asserts in
    ``_restickify_restore_elided_dim`` that the padding pass added the gap dim,
    which it never did.  Nor can the padding be added: the write covers part of a
    buffer whose layout belongs to the other slices.

    Two shapes of restickify are split.  One operand elided (exactly one
    within-stick coordinate is symbol-free) is the case the codegen assert covers,
    and it is split wherever it appears.  The two coordinates on different dims is
    what a dense stick relocation produces, and it is split only when the write
    really is into a sub-range of the target: a cat operand covers
    ``[1, 80, 6400]`` of a ``[1, 80, 8400]`` buffer, where the old-stick dim
    cannot be padded in place.  Left in place, codegen emits wrong addresses for
    it rather than raising.

    A write that covers the whole target is not a slice and compiles as it is,
    even with the two coordinates on different dims -- a copy-back into a mutated
    graph input whose target layout is transposed covers ``[64, 64]`` of
    ``[64, 64]`` (``test_infeasible_target_layout_preserves_copy_back``).

    The split keeps ``op``'s body and moves only its output: ``op`` now writes a
    fresh buffer of its own iteration shape, laid out with its stick on the host
    dim the slice's stick is on.  That is an ordinary restickify into a buffer
    the pass owns, which the caller then pads like any other.  A new copy op reads
    the fresh buffer and writes the slice with ``op``'s old mutation layout; both
    sides of it have the stick on the same dim, so it is a plain copy, like a cat
    of operands that need no restickify.

    Raises ``Unsupported`` for what cannot be split this way: a write into a
    buffer other than a fresh allocation (the copy-back of a ``scatter_`` into
    its destination, #6730), an indirect write (a scatter whose index tensor is
    its only named read, so the "restickify" is not a copy of one tensor into
    another), and an op inside a loop.
    """
    if not isinstance(op, ComputedBuffer) or not isinstance(op.data, Pointwise):
        return
    layout = op.get_layout()
    if not isinstance(layout, MutationLayoutSHOULDREMOVE):
        return
    real = layout.real_layout()
    in_dep, _in_buf, in_layout = _restickify_input(op, graph)
    if in_dep is None or not isinstance(real, FixedTiledLayout):
        return
    write_dep = _write_dep(op)
    # This runs on every pointwise op with a mutation-layout output, which the
    # padding pass never computed coordinates for before.  Probe rather than
    # compute, so an unrepresentable coordinate leaves the op to fail with its
    # own error instead of the generic one from here.  The trade-off: a sliced
    # restickify whose coordinates cannot be represented on either side now
    # skips this guard, and codegen reports it instead.  Layout selection
    # rejects such a read before codegen, so nothing reaches here that way
    # today; if that changes, the error moves rather than the behaviour.
    in_coords = try_device_coordinates(in_layout.device_layout, in_dep, None)
    out_coords = try_device_coordinates(real.device_layout, write_dep, None)
    if not (in_coords and out_coords and is_restickify_coords(in_coords, out_coords)):
        return
    elided = bool(in_coords[-1].free_symbols) != bool(out_coords[-1].free_symbols)
    if not elided and _covers_whole_target(layout, real):
        return
    if (
        not _writes_a_fresh_allocation(layout)
        or _written_indirectly(layout.get_buffer().get_name(), graph)
        or _written_indirectly(in_dep.name, graph)
        or _writes_indirectly(write_dep)
        or is_looped(op)
    ):
        # TODO(#6730): only a piece of a torch.cat or constant_pad_nd is split:
        # a copy into a fresh allocation, neither filled nor read through an
        # index.  A scatter's copy-back -- into its destination, or into an
        # ``empty`` it fills (``inv[perm] = arange``) -- gets a fresh buffer and
        # copy that the passes after this one do not support; and an indirect
        # write has no iteration shape of its own to restickify into.  Both keep
        # the error they had before #6163.
        raise Unsupported(
            f"insert_restickify_padding: restickify written into a slice of "
            f"another buffer on {op.get_name()} (for example torch.cat of "
            f"tensors that need a restickify) cannot be padded in place"
        )
    stick = _new_stick_device_dims(in_coords, out_coords)
    if stick is not None and not _is_one_dense_run(in_coords, *stick):
        # TODO(#6558): a sliced restickify whose new stick spans two input dims
        # that are not one dense run (a cat that mixes a sparse piece with a dense
        # one on a non-stick dim); it needs a restickify that writes a stick
        # coordinate spanning two host dims.
        raise Unsupported(
            f"insert_restickify_padding: {op.get_name()} writes a restickify into "
            f"a slice of another buffer whose new stick comes from input device "
            f"dims {stick[1]}, which are not one dense run; it needs a re-base "
            f"copy (for example torch.cat of a reshaped tensor and a plain one)"
        )
    fresh_layout = _fresh_restickify_layout(op, write_dep, out_coords)
    if fresh_layout is None:
        raise Unsupported(
            f"insert_restickify_padding: restickify written into a slice of "
            f"another buffer on {op.get_name()} (for example torch.cat of "
            f"tensors that need a restickify) cannot be padded in place"
        )

    copy = _copy_into_mutation_target(op, layout, graph)
    op.layout = fresh_layout
    # The write index comes from the layout's indexer, so both caches built from
    # the slice's indexer (the memoized read/writes and the loop body) are stale:
    # they would keep writing the fresh buffer at the slice's offset and strides.
    invalidate_op_read_writes(op)
    ComputedBuffer.get_default_sizes_body.clear_cache(op)
    logger.debug(
        "insert_restickify_padding: %s restickifies into fresh %s; %s copies it "
        "into %s",
        op.get_name(),
        list(fresh_layout.size),
        copy.get_name(),
        layout.get_buffer().get_name(),
    )


def _writes_a_fresh_allocation(layout: MutationLayoutSHOULDREMOVE) -> bool:
    """Whether ``layout``'s target is a no-op allocation, the ``empty`` that the
    pieces of a ``torch.cat`` or ``constant_pad_nd`` are copied into."""
    target = layout.get_buffer()
    return isinstance(target, Operation) and target.is_no_op()


def _written_indirectly(name: str, graph: GraphLowering) -> bool:
    """Whether an operation writes buffer ``name`` (its own output, or through
    a mutation layout) at an indirect index, or at an index the dependency
    analysis cannot state (a ``StarDep``): ``name`` is filled by a scatter."""
    for op in all_ops(graph.operations):
        if not isinstance(op, ComputedBuffer):
            continue
        layout = op.get_layout()
        target = (
            layout.get_buffer().get_name()
            if isinstance(layout, MutationLayoutSHOULDREMOVE)
            else op.get_name()
        )
        if target != name:
            continue
        if any(
            isinstance(w, StarDep)
            or (isinstance(w, MemoryDep) and _writes_indirectly(w))
            for w in op_read_writes(op).writes
        ):
            return True
    return False


def _writes_indirectly(write_dep: MemoryDep) -> bool:
    """Whether ``write_dep`` indexes through a symbol that is not one of its own
    loop variables: a scatter's indirect index."""
    return not write_dep.index.free_symbols <= set(write_dep.ranges.keys())


def _new_stick_device_dims(
    in_coords: list[Expr], out_coords: list[Expr]
) -> tuple[sympy.Symbol, list[int]] | None:
    """The output's stick variable and the input device dims whose coordinate
    holds it, or ``None`` when the output stick is not a single variable."""
    syms = out_coords[-1].free_symbols
    if len(syms) != 1:
        return None
    var = next(iter(syms))
    return var, [d for d, c in enumerate(in_coords) if var in c.free_symbols]


def _is_one_dense_run(
    in_coords: list[Expr], var: sympy.Symbol, dims: list[int]
) -> bool:
    """Whether the new stick reaches the input through adjacent device dims, its
    innermost digit innermost, so the restickify reads one dense run.

    A cat on the stick dim of a reshape and a plain tensor (#6163):
    ``floor(d0/4)`` on device dim 1 and ``Mod(d0, 4)`` on dim 2 is one run.  A
    cat off the stick dim of a sparse reshape and a plain tensor: ``Mod(d1, 7)``
    on dim 0 and ``floor(d1/7)`` on dim 3 is not; the backend has no dimension
    mapping for it.  The innermost digit is the one that changes when the
    variable goes from 0 to 1.
    """
    if len(dims) <= 1:
        return True
    if dims != list(range(dims[0], dims[-1] + 1)):
        return False
    moves = [
        d
        for d in dims
        if in_coords[d].xreplace({var: sympy.Integer(1)})
        != in_coords[d].xreplace({var: sympy.Integer(0)})
    ]
    return moves == [dims[-1]]


def _fresh_restickify_layout(
    op: ComputedBuffer, write_dep: MemoryDep, out_coords: list[Expr]
) -> FixedTiledLayout | None:
    """Layout of the fresh buffer a sliced restickify ``op`` is redirected to.

    The host layout is contiguous over ``op``'s iteration ranges, so ``op``'s
    write and the copy's read index it the same way.  The stick is on the
    range whose variable is on the slice's stick (``out_coords[-1]``), so the
    copy into the slice keeps its stick in place.  ``None`` when the write is
    not over ``op``'s own loop variables (an indirect write).
    """
    stick_syms = out_coords[-1].free_symbols
    loop_vars = list(write_dep.ranges.keys())
    if len(stick_syms) != 1 or not write_dep.index.free_symbols <= set(loop_vars):
        return None
    stick_var = next(iter(stick_syms))
    if stick_var not in loop_vars:
        return None
    # ``write_dep`` names one variable per range of size > 1, in order (the
    # dependency extraction squeezes size-1 ranges out).
    sizes = [concretize_expr(s) for s in op.data.get_size()]
    kept = [d for d, s in enumerate(sizes) if s != 1]
    if len(kept) != len(loop_vars):
        return None
    stick_dim = kept[loop_vars.index(stick_var)]
    strides = FlexibleLayout.contiguous_strides(sizes)
    dim_order = [d for d in range(len(sizes)) if d != stick_dim] + [stick_dim]
    dtype = op.get_dtype()
    stl = SpyreTensorLayout(sizes, [int(s) for s in strides], dtype, dim_order)
    return FixedTiledLayout(op.get_device(), dtype, sizes, list(strides), stl)


def _copy_into_mutation_target(
    op: ComputedBuffer, layout: MutationLayoutSHOULDREMOVE, graph: GraphLowering
) -> ComputedBuffer:
    """Add, right after ``op``, a copy of ``op``'s output into ``layout``'s target.

    The copy is built from a loader of ``op``'s buffer, as ``lower_restickify``
    builds a restickify, so no existing body is rebuilt.  The loader indexes
    ``op`` through the layout ``op`` has when the body runs, so it is made inside
    ``inner_fn``: by then ``op`` writes the fresh buffer.  ``Buffer.make_loader``
    always loads by name; ``ComputedBuffer``'s may inline a body instead.
    """

    def inner_fn(index):
        return Buffer.make_loader(op)(index)

    data = Pointwise(
        device=op.get_device(),
        dtype=op.get_dtype(),
        inner_fn=inner_fn,
        ranges=list(op.data.get_size()),
    )
    copy = ComputedBuffer(name=None, layout=layout, data=data)
    copy.name = graph.register_buffer(copy)
    copy.operation_name = graph.register_operation(copy)
    copy.origins = OrderedSet(op.origins)
    copy.origin_node = op.origin_node
    move_after(graph.operations, op, copy)
    return copy


def _covers_whole_target(
    layout: MutationLayoutSHOULDREMOVE, real: FixedTiledLayout
) -> bool:
    """Whether the mutating write spans all of the buffer it writes into.

    A cat operand writes a sub-range of the cat buffer and is a slice; a
    copy-back into a mutated graph input writes the whole target and is not.

    Element count, not the size list: a copy-back through a reshaped view of the
    same storage (a ``(4096,)`` input mutated as ``x.view(64, 64)``) covers the
    whole buffer with a different shape, and comparing size lists would call it a
    slice and raise where main does not.

    The offset comes from the view being mutated, not from ``layout``, whose own
    offset ``MutationLayoutSHOULDREMOVE`` never sets: a same-sized write partway
    into the target is still a slice. Anything that does not concretize is treated
    as a slice, which keeps the raise rather than letting an unpadded write
    through.
    """

    def numel(sizes) -> int:
        n = 1
        for s in sizes:
            n *= int(concretize_expr(s))
        return n

    try:
        if numel(layout.size) != numel(real.size):
            return False
        return int(concretize_expr(_mutated_view_offset(layout))) == int(
            concretize_expr(real.offset)
        )
    except (TypeError, ValueError, AttributeError):
        return False


def _mutated_view_offset(layout: MutationLayoutSHOULDREMOVE) -> Expr:
    """The storage offset of the view ``layout`` mutates.

    ``layout.target`` is the mutated node: a ``StorageBox`` for a whole buffer, a
    ``ReinterpretView`` for a slice of one, and the view's own layout carries the
    offset that tells them apart.
    """
    target = getattr(layout, "target", None)
    target_layout = (
        target.get_layout()
        if target is not None and hasattr(target, "get_layout")
        else None
    )
    if target_layout is not None and hasattr(target_layout, "offset"):
        return target_layout.offset
    return getattr(layout, "offset", sympy.Integer(0))


def is_restickify_op(op: Operation, graph: GraphLowering) -> bool:
    """Return whether ``op`` is a restickify: a single-input pointwise copy
    between two FixedTiledLayouts that lands a *different* host dim within the
    stick.
    """
    if not isinstance(op, ComputedBuffer):
        return False
    out_layout = op.get_layout()
    if not isinstance(out_layout, FixedTiledLayout):
        return False
    if not isinstance(op.data, Pointwise):
        return False

    in_dep, _in_buf, in_layout = _restickify_input(op, graph)
    if in_dep is None:
        return False

    # Probe rather than raise: before insert_restickify runs (track_padding_value
    # calls this), an op whose read its input layout cannot serve (the flatten of
    # [8, 65], whose stick coordinate is Mod(Mod(d0, 65), 64)) still reads that
    # input directly; the restickify that serves it is only in
    # graph.restickify_plan. Such an op is not itself a restickify.
    in_coords = try_device_coordinates(in_layout.device_layout, in_dep, None)
    out_coords = try_device_coordinates(out_layout.device_layout, _write_dep(op), None)
    # A scalar / zero-dim layout has no coordinates, so it can't be a restickify.
    if not in_coords or not out_coords:
        return False
    # is_restickify_coords is the single source of truth for this check, shared
    # with codegen's store side, so the two can't disagree on which ops restickify.
    return is_restickify_coords(in_coords, out_coords)


def _pad_device_dim(
    layout: FixedTiledLayout,
    device_dim: int,
    new_dim_size,
) -> FixedTiledLayout:
    """Pad the device dim ``device_dim`` up to ``new_dim_size``.

    This handles a restickify whose transposed dim survives as a device dim larger
    than one; when that dim has been elided to size one, use ``_pad_elided_dim``
    instead.

    The result is a copy of ``layout`` with only that dim's size grown.  The host
    size is left alone, and since ``stride_map`` stores host strides rather than
    sizes, it does not need to change either.
    """
    stl = layout.device_layout
    new_device_size = list(stl.device_size)
    new_device_size[device_dim] = new_dim_size
    padded_stl = SpyreTensorLayout(
        new_device_size,
        list(stl.stride_map),
        stl.device_dtype,
        forward_valid_elements(stl),
        stl.element_arrangement,
    )
    host_size = [concretize_expr(s) for s in layout.size]
    host_stride = [concretize_expr(s) for s in layout.stride]
    return FixedTiledLayout(
        layout.device, layout.dtype, host_size, host_stride, padded_stl
    )


def _pad_elided_dim(buf: ComputedBuffer) -> None:
    """Pad ``buf``'s allocation with a size-64 gap dim, for a restickify whose
    transposed dim was elided to a size-1 device dim.

    The transposed dim is a non-stick dim here -- the new stick on the input side,
    the old stick on the output side -- that pairs with the stick on the other
    operand.  When it has host size 1, Inductor elides it, so the STL carries it as
    a size-1 dim with ``stride_map == 0``, and its allocation holds one plane, but
    the paired stick needs 64.

    The gap dim makes the allocation cover all 64 planes.  It goes just outside the
    stick dim, so its 64 slices are one stick apart and each core's sweep stays
    inside its own share of the dims work division splits.  Outermost, every core
    would sweep the whole tensor, and the backend's 21-bit stick offset would cap
    the restickify at 256 MiB.  This only bumps the dim size; a later pass,
    ``_restickify_restore_elided_dim``, creates the shared iteration variable that
    pairs this dim with the stick on the other operand.
    """
    layout = buf.get_layout()
    assert isinstance(layout, FixedTiledLayout)
    stl = layout.device_layout
    stick = stl.elems_per_stick()
    at = len(stl.device_size) - 1
    grown_stl = SpyreTensorLayout(
        [*stl.device_size[:at], stick, *stl.device_size[at:]],
        [*stl.stride_map[:at], 0, *stl.stride_map[at:]],
        stl.device_dtype,
        insert_dim_valid_elements(stl, at, 1),
        stl.element_arrangement,
    )
    host_size = [concretize_expr(s) for s in layout.size]
    host_stride = [concretize_expr(s) for s in layout.stride]
    buf.layout = FixedTiledLayout(
        layout.device, layout.dtype, host_size, host_stride, grown_stl
    )


def _pad_restickify_output(op: Operation, graph: GraphLowering) -> None:
    """Pad the output dim carrying the input's old stick to a stick boundary, so
    the second+ stick block and every batch plane land at the correct offset.

    The old stick is a non-stick dim on the output.  Bump its device dim to a stick
    multiple; only the device layout changes, and ``_create_sdsc_tensors``'s backGap
    path covers the tail rows, which are never read back.  Does nothing when its
    device dim is already stick-aligned.

    When the old stick was elided to a size-1 device dim, there is no device dim to
    bump; delegate to ``_pad_elided_dim`` instead.

    Raises ``Unsupported`` for a sliced output: it writes only part of the
    old-stick device dim of a base tensor whose layout we do not own, so there is
    no room to widen the dim. ``_split_sliced_restickify`` handles the sliced
    outputs it can before this runs.
    """
    assert isinstance(op, ComputedBuffer)
    in_dep, _in_buf, in_layout = _restickify_input(op, graph)
    assert in_dep is not None  # op is a confirmed restickify
    # The old stick is the INPUT's own stick symbol (None when it collapsed to a
    # size-1 device dim).
    old_sym = _stick_symbol(in_layout.device_layout, in_dep)
    out_layout = op.get_layout()
    write_dep = _write_dep(op)
    stl = out_layout.device_layout

    if old_sym is None:
        _pad_elided_dim(op)
        logger.debug(
            "insert_restickify_padding: grew size-1 output %s allocation",
            op.get_name(),
        )
        return

    device_dim = _device_dim_carrying_sym(stl, write_dep, old_sym)
    assert device_dim is not None
    unpadded_dim_size = stl.device_size[device_dim]

    # A sliced output writes only part of the old-stick device dim: the rows it
    # writes are the interior of a base tensor whose layout we do not own, and the
    # rows around them belong to other slice positions.  We cannot pad such an output
    # -- growing the dim would overwrite a neighbour's rows.
    #
    # ``_split_sliced_restickify`` runs first: it restickifies such an output into
    # a fresh buffer and copies that into the slice, and refuses the copy-backs it
    # cannot split (#6730). What still reaches here is a sliced output it leaves
    # alone, one whose coordinates it cannot probe or that it does not take for a
    # restickify into a slice.
    host_dim_size = _written_extent(stl, write_dep, device_dim, old_sym)
    if host_dim_size < unpadded_dim_size:
        raise Unsupported(
            f"insert_restickify_padding: sliced output on {op.get_name()} "
            f"(written size {host_dim_size} < device dim size {unpadded_dim_size}) "
            f"cannot be padded in place"
        )

    # Already a stick multiple: stick blocks land aligned, no padding needed.
    pad = compute_padding(unpadded_dim_size, out_layout.dtype)
    if pad == 0:
        return

    padded_dim_size = unpadded_dim_size + pad
    op.layout = _pad_device_dim(out_layout, device_dim, padded_dim_size)

    logger.debug(
        "insert_restickify_padding: padded output %s device dim %d %d -> %d",
        op.get_name(),
        device_dim,
        unpadded_dim_size,
        padded_dim_size,
    )


def _compute_digits(coord, ranges) -> list[tuple[int, sympy.Symbol]]:
    syms = coord.free_symbols
    if len(syms) < 2:
        return []

    residual = sympy.expand(coord)
    digits: list[tuple[int, sympy.Symbol]] = []
    for sym in syms:
        if sym not in ranges:
            return []
        coeff_expr = residual.coeff(sym)
        if coeff_expr.free_symbols or coeff_expr.is_integer is not True:
            return []
        coeff = concretize_expr(coeff_expr)
        if coeff <= 0:
            return []
        digits.append((coeff, sym))
        residual -= coeff_expr * sym

    # A numeric constant is a slice offset and does not change contiguity.
    if residual.free_symbols or not residual.is_number:
        return []

    return sorted(digits, key=lambda item: item[0])


def _is_dense_flattened_coordinate(digits, ranges) -> bool:
    """Return whether ``coord`` densely flattens two or more loop dimensions.

    ``host_coordinates`` normally returns one loop symbol per host dimension.
    A view may instead split one physical host dimension into several logical
    dimensions, for example ``128 * head + feature`` for a ``[H, 128]`` view of
    one ``H * 128`` projection dimension.  That is still a unit-stride,
    contiguous traversal of the host dimension: ordering the symbols from the
    innermost coefficient outwards must produce the mixed-radix strides
    ``1, size(inner), size(inner) * size(next), ...``.

    Reject nonlinear expressions and gapped or overlapping flattenings.  They need
    the same re-base copy as an ordinary strided input.
    """
    if not digits:
        return False
    expected = 1
    for coeff, sym in digits:
        if coeff != expected:
            return False
        expected *= concretize_expr(ranges[sym])
    return True


def _is_nonoverlapping_aligned_stick_coordinate(
    digits, coord, ranges, stick_sym, dtype
) -> bool:
    """Return whether ``coord`` gives each outer index a disjoint stick window.

    Coarse tiling can narrow an inner range without changing its outer physical
    stride, for example ``512 * batch + tile_sequence`` with a 256-element tile.
    That is not dense, but it is safe for a restickify when the inner symbol is
    unit-stride and every outer coefficient leaves enough room for the padded
    span of all lower-order symbols.
    """
    if not digits:
        return False
    syms = coord.free_symbols
    if stick_sym not in syms:
        return False

    stick_extent = concretize_expr(ranges[stick_sym])
    if compute_padding(stick_extent, dtype) != 0:
        return False

    if digits[0] != (1, stick_sym):
        return False

    span = stick_extent
    for coeff, sym in digits[1:]:
        if coeff < span:
            return False
        span += coeff * (concretize_expr(ranges[sym]) - 1)
    return True


def _restickify_input_required_extent(coord, ranges, stick_sym, dtype) -> int:
    """Return the allocation extent needed for a restickify read window.

    A view can split one physical input dimension into several logical loop
    dimensions, so the physical coordinate may be a dense mixed-radix sum such
    as ``64 * batch + sequence``.  The restickify reads a whole stick starting
    at each outer digit's base.  Account for the last such base, then round only
    the innermost (unit-stride) stick digit's extent.
    """
    syms = coord.free_symbols
    if stick_sym not in syms:
        raise Unsupported(
            f"insert_restickify_padding: new-stick symbol {stick_sym} is absent "
            f"from input coordinate {coord}"
        )
    if len(syms) == 1:
        # Preserve the existing one-symbol behavior, including coordinates
        # split across host dimensions with FloorDiv/Mod expressions.
        slice_offset = concretize_expr(coord.as_coeff_Add()[0])
        return slice_offset + round_up_to_stick(
            concretize_expr(ranges[stick_sym]), dtype
        )

    digits = _compute_digits(coord, ranges)
    is_dense = _is_dense_flattened_coordinate(digits, ranges)
    has_disjoint_stick_windows = _is_nonoverlapping_aligned_stick_coordinate(
        digits, coord, ranges, stick_sym, dtype
    )
    if not is_dense and not has_disjoint_stick_windows:
        raise Unsupported(
            f"insert_restickify_padding: input coordinate {coord} is not a "
            "dense flattening or a set of non-overlapping stick windows"
        )

    stick_extent = concretize_expr(ranges[stick_sym])
    if not has_disjoint_stick_windows:
        raise Unsupported(
            f"insert_restickify_padding: new-stick extent {stick_extent} in "
            f"dense flattened input coordinate {coord} requires a re-base copy"
        )

    max_slice_start = coord.xreplace({stick_sym: sympy.Integer(0)})
    for sym in syms - {stick_sym}:
        max_slice_start = max_slice_start.xreplace(
            {sym: sympy.Integer(concretize_expr(ranges[sym]) - 1)}
        )
    return concretize_expr(max_slice_start) + round_up_to_stick(stick_extent, dtype)


def _assert_input_paddable(
    op: ComputedBuffer, in_dep, in_layout, out_stick_sym
) -> list[sympy.Expr]:
    """Raise ``Unsupported`` for restickify inputs outside what the stick-boundary
    bump supports, classifying each input dim's read by its coordinate.

    Outside the supported set:

    - **Strided** read of any dim (coord ``k*var``, k not in {0, 1}: step > 1 or
      reversed), e.g. ``x[::2].transpose(1, 2).clone()``.

    TODO: the strided case is liftable by double-restickifying -- a re-base copy
    that reads the strided source into a fresh stick-aligned buffer, then
    restickifies that.  With that in place, these expressions take that path and
    do not reach this guard.
    """
    in_host_coords = host_coordinates(in_layout, in_dep, None)
    for i, coord in enumerate(in_host_coords):
        syms = coord.free_symbols
        if not syms:  # degenerate size-1 host dim, nothing to slice
            continue
        if len(syms) > 1:
            digits = _compute_digits(coord, in_dep.ranges)
            if _is_dense_flattened_coordinate(
                digits, in_dep.ranges
            ) or _is_nonoverlapping_aligned_stick_coordinate(
                digits, coord, in_dep.ranges, out_stick_sym, in_layout.dtype
            ):
                continue
            raise Unsupported(
                f"insert_restickify_padding: host dim {i} of {op.get_name()} "
                f"(coord {coord}) is neither dense nor a set of "
                "non-overlapping stick windows"
            )
        sym = next(iter(syms))
        # Strided (k not in {0, 1}), on any dim: codegen carries only a contiguous
        # tail.  A broadcast (coeff 0) is read from the device layout, not this
        # coefficient, so it is not a stride and is left to flow through.
        if concretize_expr(coord.coeff(sym)) not in (0, 1):
            raise Unsupported(
                f"insert_restickify_padding: strided input on host dim "
                f"{i} of {op.get_name()} (coord {coord}) is not supported"
            )
    return in_host_coords


def lower_identity_clone(
    arg_fx_node: torch.fx.Node,
    host_size: list[int],
    host_stride: list[int],
    device: torch.device,
    dtype: torch.dtype,
    orig_stl: SpyreTensorLayout,
    insert_before: torch.fx.Node,
) -> tuple[ComputedBuffer, list[Operation]]:
    """Lower an identity ``aten.clone`` of ``arg_fx_node`` as a layout-preserving
    copy: allocated at ``host_size`` / ``host_stride`` (not contiguous) with a
    ``SpyreTensorLayout`` copied from ``orig_stl``, so it replicates the graph
    input's layout. The caller then bumps ``device_size`` on the stick dim.

    Returns ``(clone_buf, new_ops)`` -- the single new ComputedBuffer and the
    (length-1) list of new IR operations.
    """
    graph_lowering = V.graph
    fx_graph = graph_lowering.graph

    ops_before = len(graph_lowering.operations)

    with fx_graph.inserting_before(insert_before):
        clone_fx = fx_graph.create_node(
            "call_function", torch.ops.aten.clone.default, args=(arg_fx_node,)
        )
        clone_fx.meta["val"] = torch.empty_strided(
            host_size, host_stride, dtype=dtype, device=device
        )

    clone_tb = graph_lowering.run_node(clone_fx)
    graph_lowering.env[clone_fx] = clone_tb

    # aten.clone lowers to an identity Pointwise; force realization so it becomes
    # a named ComputedBuffer rather than inlining into the consumer.
    clone_tb.data.realize()
    new_ops = graph_lowering.operations[ops_before:]
    assert len(new_ops) == 1 and isinstance(new_ops[0], ComputedBuffer), (
        f"lower_identity_clone: expected exactly one ComputedBuffer, got "
        f"{[type(o).__name__ for o in new_ops]}"
    )
    clone_buf = new_ops[0]

    host_layout = clone_buf.layout
    clone_stl = SpyreTensorLayout(
        list(orig_stl.device_size),
        list(orig_stl.stride_map),
        orig_stl.device_dtype,
        forward_valid_elements(orig_stl),
        orig_stl.element_arrangement,
    )
    # insert_restickify_padding runs after propagate_spyre_tensor_layouts, so
    # run_node left this op with a FlexibleLayout; assign a FixedTiledLayout
    # here so the clone carries a real device layout.
    clone_buf.layout = FixedTiledLayout(
        host_layout.device,
        host_layout.dtype,
        host_layout.size,
        host_stride,
        clone_stl,
    )

    assert clone_buf.origins, "lower_identity_clone: clone buffer has no origins"

    return clone_buf, new_ops


def _clone_input_for_padding(
    op: ComputedBuffer, in_dep, in_buf, graph: GraphLowering, pass_name: str
) -> ComputedBuffer | None:
    """Give ``op`` a paddable copy of the graph input ``in_buf`` it reads.

    A graph input has no producer output to pad, so insert an identity clone
    ahead of ``op``, redirect ``op``'s read to it, and return the clone for the
    caller to pad.  Returns ``None`` when the input has no device.  Callers decide
    that padding is needed first, so no clone is stranded for an input they skip.
    """
    device = in_buf.get_device()
    if device is None:
        return None
    in_layout = in_buf.get_layout()
    patch_env(V.graph)
    in_fx_node = find_fx_node(in_dep.name, V.graph)
    if in_fx_node is None:
        raise RuntimeError(f"no FX node found for buffer {in_dep.name!r}")
    clone_buf, new_ops = lower_identity_clone(
        in_fx_node,
        host_size=[concretize_expr(s) for s in in_layout.size],
        host_stride=[concretize_expr(s) for s in in_layout.stride],
        device=device,
        dtype=in_layout.dtype,
        orig_stl=in_layout.device_layout,
        insert_before=next(iter(op.origins)),
    )
    # The clone's value is loop-invariant, so run it once before op's loop
    # instead of letting it become an unmembered body op (#6484).
    anchor = top_level_entry(graph.operations, op)
    hoisting = isinstance(anchor, LoopNode)
    if hoisting:
        # Unsound if the loop writes in_buf in place (e.g. a carry update):
        # fall back to a per-trip copy beside op, registered with it.
        loop_rw = anchor.get_read_writes()
        loop_writes = {d.name for d in loop_rw.writes} | {
            buf.get_name() for buf in anchor.get_outputs()
        }
        if in_dep.name in loop_writes:
            anchor = op
            hoisting = False
    # The same moves _move_ops_before makes, named as loop_node edits: the read
    # check counts graph.operations handed to a non-loop_node helper.
    for new_op in new_ops:
        move_before(graph.operations, anchor, new_op)
    if not hoisting:
        # No-op if op is in no loop; else registers the fallback above.
        join_consumer_loops(clone_buf, op, tiled=False)
    # The clone of a sliced input starts at 0, not at the offset: shift op's reads.
    clone_read = next(
        r for r in op_read_writes(clone_buf).reads if getattr(r, "name", None)
    )
    # The clone keeps the input's strides, so only the offset differs. Its
    # strides are concrete, so concretize the input's size symbols too.
    shift = concretize_index(
        sympy.expand(clone_read.index - _write_dep(clone_buf).index),
        set(clone_read.ranges),
    )
    assert shift.is_number, f"{pass_name}: non-constant clone read shift {shift}"
    index_shift = {in_dep.name: shift} if shift != 0 else None
    redirect_computed_buffer_reads(
        op,
        {in_dep.name: clone_buf.get_name()},
        flat_view(graph.operations),
        pass_name=pass_name,
        reason="redirect consumer to padded input",
        index_shift=index_shift,
    )
    # A clone of a declared input is sized by the declared dim, and an op sized
    # by a declared dim cannot run outside a loop over it. The input is reserved
    # at the declared maximum, so the clone copies that much; its consumer reads
    # only the rows of the trips the launch runs. An undeclared symbol reserves
    # nothing, so a clone sized by one keeps its size.
    size_syms = set().union(
        *(sympy.sympify(d).free_symbols for d in clone_buf.get_size())
    )
    if size_syms and all(declared_max_or_none(s) is not None for s in size_syms):
        pin_fixed_copy_extent_to_declared_max(clone_buf)
    logger.debug(
        "%s: inserted clone %s for input of %s",
        pass_name,
        clone_buf.get_name(),
        op.get_name(),
    )
    return clone_buf


def _pad_restickify_input(op: Operation, graph: GraphLowering) -> None:
    """Pad a restickify input's non-stick dim to cover codegen's stick-boundary
    read window.

    Decide whether and how to pad first, then apply it.  In general we pad the
    producer's output buffer in place; a graph input has no producer to pad, so
    we clone it and pad the clone.  Deciding before cloning keeps the graph
    unmutated for an input we end up skipping.  The padding differs by whether
    the new-stick dim collapsed to size 1:

    - **Size-1 new-stick dim:** the input carries the restickify's INTACT operand
      (``_restickify_restore_elided_dim`` restores the stick on it), so codegen
      sweeps a full 64-plane stick while the input under-allocates 64x.  Prepend
      an outermost size-64 gap dim (``_pad_elided_dim``); restore reuses that dim
      as the restored stick.
    - **Size>1 new-stick dim:** codegen reads a whole-stick window from the slice
      base, so the allocation must extend past a narrowing or end-of-dim slice.
      Bump the device dim carrying the new-stick symbol so the allocation covers
      that window.

    Does nothing when the read window already fits the allocation, or the input
    has no device.
    """
    assert isinstance(op, ComputedBuffer)
    in_dep, in_buf, in_layout = _restickify_input(op, graph)
    assert in_dep is not None  # op is a confirmed restickify

    # --- Gates: decide whether (and how) to pad BEFORE mutating the graph. ---
    out_stick_sym = _stick_symbol(op.get_layout().device_layout, _write_dep(op))
    size1 = out_stick_sym is None
    new_stick_dim = None
    device_dim = None
    padded_dim_size = None
    if not size1:
        in_host_coords = _assert_input_paddable(op, in_dep, in_layout, out_stick_sym)
        new_stick_dim = _host_dim_carrying_sym(in_host_coords, out_stick_sym)
        assert new_stick_dim is not None, (
            f"restickify padding: no input host dim carries new-stick symbol "
            f"{out_stick_sym} for {op.get_name()} (layout invariant broken)"
        )
        dtype = in_layout.dtype
        coord = in_host_coords[new_stick_dim]
        device_dim = _device_dim_carrying_sym(
            in_layout.device_layout, in_dep, out_stick_sym
        )
        assert device_dim is not None
        dim_size = concretize_expr(in_layout.device_layout.device_size[device_dim])
        padded_dim_size = _restickify_input_required_extent(
            coord, in_dep.ranges, out_stick_sym, dtype
        )
        # Also validate the physical (device) coordinate: a flattened device
        # axis can need its own re-base copy even when the host one doesn't.
        device_coord = device_coordinates(in_layout.device_layout, in_dep, op=op)[
            device_dim
        ]
        _restickify_input_required_extent(
            device_coord, in_dep.ranges, out_stick_sym, dtype
        )
        if padded_dim_size <= dim_size:
            return

    # --- Get a buffer we can pad: the producer's output, or a graph-input clone. ---
    # Run AFTER the gate: cloning mutates the graph (insert + redirect), so
    # cloning for an input we then skip would strand a redundant clone.
    if not isinstance(in_buf, ComputedBuffer):
        clone_buf = _clone_input_for_padding(
            op, in_dep, in_buf, graph, "insert_restickify_padding"
        )
        if clone_buf is None:
            return
        in_buf = clone_buf

    # --- Pad the input. ---
    if size1:
        # Add a size-64 gap dim so the elided size-1 dim's allocation covers the
        # full stick the restickify sweeps.
        _pad_elided_dim(in_buf)
    else:
        assert device_dim is not None  # set in the size>1 gate above
        assert padded_dim_size is not None  # computed alongside it
        # Bump device_size on the dim the gate found the new stick on, the dim the
        # read window was measured along, so that window lands inside in_buf's
        # own allocation. A clone keeps in_layout's device layout, so the dim
        # index holds for it too.
        in_buf.layout = _pad_device_dim(
            in_buf.get_layout(), device_dim, padded_dim_size
        )

    logger.debug(
        "insert_restickify_padding: padded input %s to device_size %s%s",
        in_buf.get_name(),
        in_buf.get_layout().device_layout.device_size,
        "" if size1 else f" (new stick host dim {new_stick_dim})",
    )


def insert_restickify_padding(graph: GraphLowering) -> None:
    """Pad a restickify's buffers so both are stick-aligned.

    A restickify re-tiles a tensor so a different host dim lands within the
    stick.  Codegen widens both its read and its write to stick boundaries, so
    both buffers need dims that cover the widened access.  The write side and the
    read side are independent -- either can need padding without the other -- so
    this pass handles them separately:

    - Write side (``_pad_restickify_output``): keeps the output's old-stick host
      dim at the correct physical offset.
    - Read side (``_pad_restickify_input``): keeps the read within the allocation.

    Padding touches only the device layout, never host tensor dim sizes, so later
    passes that depend on host sizes (e.g. ``propagate_named_dims``) see the
    tensor unchanged.  Codegen's backGap path covers the resulting host/device
    gap.

    A size-1 (elided) stick dim needs the same two adjustments, but its size and
    its coordinate are set by different passes:

    - Size, here: ``_pad_elided_dim`` prepends an outermost size-64 gap dim.
    - Coordinate, later: ``_restickify_restore_elided_dim`` (spyre_kernel.py)
      mints a fresh iteration symbol just before ``align_tensors``.  It waits
      because both operands must share that symbol for align to match them, and
      align only sees a symbol that already exists when it runs.

    The restore asserts the prepended gap dim is present before binding the
    symbol, so swapping the pass order fails loudly rather than silently.

    A restickify written into a slice of another buffer (a ``torch.cat`` piece)
    is first split into a restickify into a fresh buffer, padded here, and a
    plain copy into the slice (``_split_sliced_restickify``).
    """
    for op in list(all_ops(graph.operations)):
        # A zero-element op is scheduled as a NopKernelSchedulerNode and emits
        # no kernel, so there is no restickify to pad (#4929).
        if op.is_no_op():
            continue

        _split_sliced_restickify(op, graph)
        if is_restickify_op(op, graph):
            _pad_restickify_output(op, graph)
            _pad_restickify_input(op, graph)


class InvalidDomain(Exception):
    def __init__(self, domain: Set, func: str, arg_index: int = 0):
        self.domain = domain
        self.func = func
        self.arg_index = arg_index


def _sigmoid(x: float) -> float:
    # Written so neither branch overflows: math.exp(-x) overflows for x < -709.
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    return math.exp(x) / (1.0 + math.exp(x))


def _log(x: float) -> float:
    # log(0) is -inf and log(inf) is inf, as on the device; math.log raises.
    if x == 0:
        return -math.inf
    return math.log(x)


def _reciprocal(x: float) -> float:
    # 1/(+-0) is +-inf and 1/(+-inf) is 0, as on the device.
    if x == 0:
        return math.copysign(math.inf, x)
    return 1.0 / x


def _evaluate(op, *args) -> Expr:
    try:
        value = op(*(float(a) for a in args))
    except OverflowError:
        return oo
    except (ValueError, ZeroDivisionError):
        return _NAN
    if math.isnan(value):
        return _NAN
    if math.isinf(value):
        return oo if value > 0 else -oo
    return sympy.Float(value)


# The sign of a padding value: the piece of the extended reals it lies in.
# sympy intervals exclude +-oo, so the infinities are pieces of their own.
_SIGN_PIECES: dict[str, Set] = {
    "-oo": FiniteSet(-oo),
    "-": Interval.open(-oo, 0),
    "0": FiniteSet(0),
    "+": Interval.open(0, oo),
    "+oo": FiniteSet(oo),
}

# Values standing for each sign: the extremes and 1. Every sign an op can
# give on a piece is given on one of these, since the op is monotonic on each
# piece and a result past them underflows or overflows. The signs are the
# same in every float dtype, so float64's extremes serve for all.
_TINY = 5e-324  # smallest float64 subnormal
_HUGE = sys.float_info.max
_SIGN_SAMPLES: dict[str, tuple[float, ...]] = {
    "-oo": (-math.inf,),
    "-": (-_HUGE, -1.0, -_TINY),
    "0": (0.0,),
    "+": (_TINY, 1.0, _HUGE),
    "+oo": (math.inf,),
}


def _signs(s: Set) -> list[str]:
    """The signs of the values in s. An undecidable piece counts (safe)."""
    return [
        k
        for k, piece in _SIGN_PIECES.items()
        if s.intersect(piece).is_empty is not True
    ]


def _sign_of(value: float) -> str | None:
    """The sign of value, or None for NaN."""
    if math.isnan(value):
        return None
    if math.isinf(value):
        return "+oo" if value > 0 else "-oo"
    return "0" if value == 0 else ("+" if value > 0 else "-")


def _sign_image(op, *sets: Set) -> Set:
    """The values op can give on sets, known only up to their signs.

    op is evaluated on the samples of every combination of the inputs' signs,
    and the result is the union of the pieces of the signs it gives. A NaN
    result (0 * oo) adds NaN.
    """
    signs = set()
    for combination in itertools.product(*(_signs(s) for s in sets)):
        for values in itertools.product(*(_SIGN_SAMPLES[k] for k in combination)):
            try:
                signs.add(_sign_of(op(*values)))
            except OverflowError:
                signs.add("+oo")
            except (ValueError, ZeroDivisionError):
                signs.add(None)
    pieces = [_SIGN_PIECES[k] for k in signs if k is not None]
    if None in signs:
        pieces.append(FiniteSet(_NAN))
    return sympy.Union(*pieces)


# Placeholder returned by the tracers' indirect_indexing. A load whose index
# contains it is an indirect (gather) load.
_INDIRECT_INDEX_SYM = sympy.Symbol("indirect_index")


# NaN as a set element. sympy's S.NaN cannot be in a set with numbers: sets
# sort their elements, and NaN is not comparable. A non-extended-real symbol
# can, and it is in no domain, so every domain check rejects it: _requires
# checks the raw argument, before _propagates_nan strips NaN for the image
# computation. Ops with no domain pass NaN through to their result. It must be
# non-extended-real, not just non-real: +-oo are extended reals, so with
# real=False sympy cannot decide Eq(NaN, oo) and a Union that merges into an
# interval ending at +-oo raises "did not evaluate to a bool".
_NAN = sympy.Symbol("NaN", extended_real=False)


def _value_set(value: Union[bool, float, int]) -> Set:
    """The set holding one constant value, with NaN as _NAN, not S.NaN, and a
    bool as 0 or 1, like the booleans comparisons give, not S.true or S.false."""
    if isinstance(value, bool):
        return FiniteSet(int(value))
    if isinstance(value, float) and math.isnan(value):
        return FiniteSet(_NAN)
    return FiniteSet(value)


def _without_nan(s: Any) -> tuple[Any, bool]:
    """s without _NAN, and whether s held it. Non-sets pass through."""
    if not isinstance(s, Set) or not s.has(_NAN):
        return s, False
    if isinstance(s, FiniteSet):
        return FiniteSet(*(e for e in s if e != _NAN)), True
    if isinstance(s, sympy.Union):
        return sympy.Union(*(_without_nan(a)[0] for a in s.args)), True
    raise TypeError(f"Cannot split NaN from {s}")


def _nan_args(args, kwargs):
    """args and kwargs without _NAN, and whether any of them held it."""
    split_args = [_without_nan(a) for a in args]
    split_kwargs = {k: _without_nan(v) for k, v in kwargs.items()}
    had_nan = any(n for _, n in split_args) or any(n for _, n in split_kwargs.values())
    real_args = [a for a, _ in split_args]
    real_kwargs = {k: v for k, (v, _) in split_kwargs.items()}
    return real_args, real_kwargs, had_nan


def _propagates_nan(op):
    """op(..., NaN, ...) is NaN: the IEEE-754 rule for arithmetic, and on
    Spyre also for max and min (see _FP16_MAX). op sees only the real values,
    and NaN is added to its result when an argument held it."""

    @functools.wraps(op)
    def wrapper(self, *args, **kwargs):
        real_args, real_kwargs, had_nan = _nan_args(args, kwargs)
        # A NaN-only argument has no real values, and neither has the result.
        if any(a is S.EmptySet for a in real_args):
            result = S.EmptySet
        else:
            result = op(self, *real_args, **real_kwargs)
        return result.union(FiniteSet(_NAN)) if had_nan else result

    return wrapper


def _requires(domain: str, func: str, arg_index: int = 0):
    """Raise InvalidDomain unless argument arg_index lies in the solver's
    attribute domain. Apply it outside _propagates_nan, so the check sees
    NaN, which is in no domain, rather than the real values alone."""

    def decorator(op):
        @functools.wraps(op)
        def wrapper(self, *args, **kwargs):
            required = getattr(self, domain)
            if not args[arg_index].is_subset(required):
                raise InvalidDomain(required, func, arg_index=arg_index)
            return op(self, *args, **kwargs)

        return wrapper

    return decorator


def _nan_gives_any_boolean(op):
    """A comparison or logical op with a NaN argument may give either value
    (IEEE-754 gives False except for ne, but the device is not guaranteed)."""

    @functools.wraps(op)
    def wrapper(self, *args, **kwargs):
        real_args, real_kwargs, had_nan = _nan_args(args, kwargs)
        if had_nan:
            return self.booleans
        return op(self, *real_args, **real_kwargs)

    return wrapper


def _user_values():
    values = S.Reals
    if config.padding_strict_mode:
        values = values.union(FiniteSet(_NAN))
    return values


class DomainRangeSolver(DefaultHandler):
    """
    Validates input set and propagate to image.

    Each function receives as input a sympy Set for each argument, which stands
    for the possible values that can be in the tensor's padding, if any. This input
    set has to be a subset of the Domain or else an InvalidDomain exception is
    raised. This exception is a signal that we must set a specific padding value.

    The functions are free to return the codomain of the function, e.g. the real numbers,
    but we want to narrow it down at the very least to the range of the function, e.g.
    positive real numbers. Where possible, for example for some unary or binary
    operations on FiniteSets or Intervals, we might be able to return the image.
    For example FiniteSet(0) represents the default zero-padding and for most
    functions it's trivial to return the image of {0}.
    """

    def __init__(self):
        # indirect_indexing calls made so far in the body being traced: the
        # InvalidDomain one raises names its call by this ordinal, which is how
        # ArgNameToIndexTracer.indirect_operands is indexed. Reset it before
        # each trace of a body.
        self.indirect_calls = 0
        self.non_zero_reals = S.Reals - FiniteSet(0)
        self.positive_numbers = Interval(0, sympy.oo)
        self.booleans = FiniteSet(0, 1)
        self.strictly_positive_numbers = Interval(0, sympy.oo, left_open=True)
        # -oo and oo are always the open-ended limits of an interval in sympy
        self.extended_non_zero_reals = self.non_zero_reals.union(FiniteSet(-oo, oo))
        self.extended_strictly_positive_numbers = self.strictly_positive_numbers.union(
            FiniteSet(oo)
        )
        self.extended_positive_numbers = self.positive_numbers.union(FiniteSet(oo))

    def constant(self, value: Union[bool, float, int], dtype: torch.dtype) -> Set:
        return _value_set(value)

    def indirect_indexing(
        self,
        x: Any,
        size: Any,
        check: bool = True,
        wrap_neg: bool = True,
    ) -> sympy.Symbol:
        zero = FiniteSet(0)
        call = self.indirect_calls
        self.indirect_calls += 1
        # Due to the risk of invalid memory access we only admit 0 as padding.
        # is_subset compares by value: a computed zero is Float(0.0), which
        # sympy does not compare equal to Integer(0).
        if not x.is_subset(zero):
            # arg_index is the call's ordinal, not an operand position: a body
            # can index with several tensors (index_put with three indices).
            raise InvalidDomain(zero, "indirect_indexing", arg_index=call)
        return _INDIRECT_INDEX_SYM

    def scan(
        self,
        dtypes: tuple[torch.dtype, ...],
        combine_fn: Any,
        values: tuple[Set, ...],
    ) -> tuple[Set, ...]:
        # The combine_fn is opaque here, so nothing is required of the inputs'
        # padding and nothing is known about the outputs'. A padding lane
        # holds the scan of the lanes before it along the scan dim, which
        # may mix padding with valid values.
        return tuple(_user_values() for _ in values)

    def reduction(
        self,
        dtype: torch.dtype,
        src_dtype: torch.dtype,
        reduction_type,
        value: Set | tuple[Set, ...],
    ) -> Set:
        if not isinstance(value, tuple):
            value = (value,)
        required_padding = FiniteSet(0)
        if reduction_type.startswith("batchmatmul"):
            assert isinstance(value, tuple) and len(value) == 2

            # The padding lanes of one operand meet the other operand's
            # padding, or, along a K that insert_bmm_padding extended with
            # zero rows, its real zeros (an unpadded operand, EmptySet). The
            # product is 0 only when one side is 0 and the other is finite:
            # 0 * inf and 0 * NaN are NaN.
            for i, v in enumerate(value):
                if v.is_subset(required_padding) and value[1 - i].is_subset(S.Reals):
                    return FiniteSet(0)
            # Mask the operand that can hold inf or NaN, else the first one.
            # TODO: verify which choice is optimal.
            arg_index = next(
                (i for i, v in enumerate(value) if not v.is_subset(S.Reals)), 0
            )
            raise InvalidDomain(required_padding, reduction_type, arg_index=arg_index)
        else:
            if (pad := get_pad_value(reduction_type, dtype)) is not None:
                required_padding = FiniteSet(pad)
            for arg_index, v in enumerate(value):
                if not v.is_subset(required_padding):
                    raise InvalidDomain(required_padding, reduction_type, arg_index)
            # Other reductions can leave anything in the output padding, NaN
            # included in strict mode.
            return _user_values()

    def _unary_op(self, op, x0, image) -> Set:
        if isinstance(x0, FiniteSet):
            return FiniteSet(*(_evaluate(op, e) for e in x0))
        return _sign_image(op, x0).intersect(image)

    def _binary_op(self, op, x0, x1, image=None) -> Set:
        if isinstance(x0, FiniteSet) and isinstance(x1, FiniteSet):
            return FiniteSet(*(_evaluate(op, a, b) for a in x0 for b in x1))
        result = _sign_image(op, x0, x1)
        return result if image is None else result.intersect(image)

    def _compare(self, op, x0, x1) -> Set:
        if isinstance(x0, FiniteSet) and isinstance(x1, FiniteSet):
            # Compare as floats: sympy's == is structural, so Float(1.0) != 1.
            return FiniteSet(
                *(int(bool(op(float(a), float(b)))) for a in x0 for b in x1)
            )
        return self.booleans

    @_propagates_nan
    def abs(self, x0):
        return self._unary_op(abs, x0, self.positive_numbers)

    @_propagates_nan
    def add(self, x0, x1):
        return self._binary_op(operator.add, x0, x1)

    @_propagates_nan
    def clamp(self, x, min=None, max=None):
        if min is not None:
            x = self.maximum(x, FiniteSet(min))
        if max is not None:
            x = self.minimum(x, FiniteSet(max))
        return x

    @_nan_gives_any_boolean
    def eq(self, x0, x1):
        return self._compare(operator.eq, x0, x1)

    @_propagates_nan
    def exp(self, x0):
        return self._unary_op(math.exp, x0, self.extended_positive_numbers)

    @_propagates_nan
    def exx2(self, x, scale, useZeroMean):
        return self.positive_numbers

    @_propagates_nan
    def floor(self, x0):
        # floor maps each value to an integer, not necessarily one in x0
        # (floor(0.5) = 0), so x0 cannot simply be intersected with the
        # integers. +-oo map to themselves.
        if isinstance(x0, FiniteSet):
            return FiniteSet(*(e if e.is_infinite else sympy.floor(e) for e in x0))
        if x0.is_empty:
            return S.EmptySet
        # floor is monotonic, so the image of the finite values lies in the
        # integers between floor(inf) and floor(sup). Every integer there is
        # attained when x0 is an interval; for other sets this over-
        # approximates, which is safe.
        low = x0.inf if x0.inf.is_infinite else sympy.floor(x0.inf)
        high = x0.sup if x0.sup.is_infinite else sympy.floor(x0.sup)
        finite = S.Integers.intersect(Interval(low, high))
        return finite.union(x0.intersect(FiniteSet(-oo, oo)))

    @_nan_gives_any_boolean
    def ge(self, x0, x1):
        return self._compare(operator.ge, x0, x1)

    @_propagates_nan
    def gelu(self, x):
        return Interval(-0.17, sympy.oo)

    @_nan_gives_any_boolean
    def gt(self, x0, x1):
        return self._compare(operator.gt, x0, x1)

    def keep_by_index(self, x, indices):
        return x

    @_propagates_nan
    def layernormnorm(self, x, mean, norm_mean, weight, bias):
        return S.Reals

    @_propagates_nan
    def layernormscale(self, x, eps):
        # 1 / sqrt(x + eps) is NaN for a negative variance, which a padding
        # that holds any real value can be.
        if x.is_subset(self.positive_numbers):
            return self.positive_numbers
        return self.positive_numbers.union(FiniteSet(_NAN))

    @_requires("extended_strictly_positive_numbers", "log")
    @_propagates_nan
    def log(self, x0):
        return self._unary_op(_log, x0, S.Reals)

    @_nan_gives_any_boolean
    def le(self, x0, x1):
        return self._compare(operator.le, x0, x1)

    @_nan_gives_any_boolean
    def logical_and(self, x0, x1):
        return self._compare(lambda a, b: a and b, x0, x1)

    @_nan_gives_any_boolean
    def logical_or(self, x0, x1):
        return self._compare(lambda a, b: a or b, x0, x1)

    @_nan_gives_any_boolean
    def lt(self, x0, x1):
        return self._compare(operator.lt, x0, x1)

    # max and min are constant where one argument dominates, so a bound from
    # an open corner can still be attained (max(x, 0) = 0 for every x <= 0).
    # Their exact image is set algebra instead: max(a, b) = a exactly when
    # some b <= a, so max(x0, x1) = (x0 & {v >= some b}) | (x1 & {v >= some a}).

    @staticmethod
    def _at_or_above(s: Set) -> Set:
        """The values, including oo, at or above some element of s."""
        attained = s.contains(s.inf) is S.true
        # sympy intervals exclude +-oo, so s.inf (if it is -oo) and oo, which
        # is above every element, are added as points.
        bound = FiniteSet(s.inf) if attained else S.EmptySet
        return sympy.Union(
            Interval(s.inf, oo, left_open=not attained), bound, FiniteSet(oo)
        )

    @staticmethod
    def _at_or_below(s: Set) -> Set:
        """The values, including -oo, at or below some element of s."""
        attained = s.contains(s.sup) is S.true
        bound = FiniteSet(s.sup) if attained else S.EmptySet
        return sympy.Union(
            Interval(-oo, s.sup, right_open=not attained), bound, FiniteSet(-oo)
        )

    @_propagates_nan
    def maximum(self, x0, x1):
        if x0 is S.EmptySet or x1 is S.EmptySet:
            return S.EmptySet
        return x0.intersect(self._at_or_above(x1)).union(
            x1.intersect(self._at_or_above(x0))
        )

    @_propagates_nan
    def minimum(self, x0, x1):
        if x0 is S.EmptySet or x1 is S.EmptySet:
            return S.EmptySet
        return x0.intersect(self._at_or_below(x1)).union(
            x1.intersect(self._at_or_below(x0))
        )

    @_propagates_nan
    def mul(self, x0, x1):
        return self._binary_op(operator.mul, x0, x1)

    @_nan_gives_any_boolean
    def ne(self, x0, x1):
        return self._compare(operator.ne, x0, x1)

    @_propagates_nan
    def neg(self, x0: Set):
        return self._unary_op(operator.neg, x0, S.Reals)

    @_requires("extended_non_zero_reals", "reciprocal")
    @_propagates_nan
    def reciprocal(self, x0):
        return self._unary_op(_reciprocal, x0, self.extended_non_zero_reals)

    def qfp8ch(self, x):
        return x

    def qfp8wt(self, x):
        return x

    @_propagates_nan
    def quantscalepertokenfp8(self, x, scale_ub):
        return self.positive_numbers

    @_propagates_nan
    def relu(self, x0):
        # relu(x) = max(x, 0) is constant for x <= 0, so 0 is attained even
        # when x0 is open below it; maximum gets that right.
        return self.maximum(x0, FiniteSet(0))

    @_requires("extended_strictly_positive_numbers", "rsqrt")
    @_propagates_nan
    def rsqrt(self, x0):
        return self._unary_op(
            lambda x: _reciprocal(math.sqrt(x)),
            x0,
            self.extended_strictly_positive_numbers,
        )

    @_propagates_nan
    def sigmoid(self, x0):
        # Saturates to exactly 0 and 1 on the device (sigmoid(-20) == 0).
        return self._unary_op(_sigmoid, x0, Interval(0, 1))

    @_propagates_nan
    def softplus(self, x, beta, threshold):
        def sp(v):
            return v if beta * v > threshold else math.log1p(math.exp(beta * v)) / beta

        return self._unary_op(sp, x, self.positive_numbers)

    @_requires("positive_numbers", "sqrt")
    @_propagates_nan
    def sqrt(self, x0):
        return self._unary_op(math.sqrt, x0, self.positive_numbers)

    @_propagates_nan
    def square(self, x0):
        return self._unary_op(lambda x: x * x, x0, self.extended_positive_numbers)

    @_propagates_nan
    def sub(self, x0, x1):
        return self._binary_op(operator.sub, x0, x1)

    @_propagates_nan
    def tanh(self, x0):
        # Saturates to exactly -1 and 1 on the device.
        return self._unary_op(math.tanh, x0, Interval(-1, 1))

    def to_dtype(self, x, dtype, src_dtype=None, use_compute_types=False):
        return x

    # realdiv is the correct key in _PADDING_MASK_VALUES
    @_requires("extended_non_zero_reals", "realdiv", arg_index=1)
    @_propagates_nan
    def truediv(self, x0, x1):
        return self._binary_op(operator.truediv, x0, x1)

    @_propagates_nan
    def silu(self, x0):
        # silu's minimum is ~-0.2785 (-0.27856 in fp16).
        return self._unary_op(lambda x: x * _sigmoid(x), x0, Interval(-0.279, oo))

    def where(self, condition, input, other):
        # A selection, not arithmetic: the result holds what either branch
        # holds, NaN included, whatever the condition holds. _propagates_nan
        # would make it NaN-only when one branch or the condition is.
        return input.union(other)

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        logger.warning(
            "Operation %s has not been enabled in padding propagation. "
            "No inferences can be made about its padding state.",
            name,
        )
        return _user_values()


@dataclasses.dataclass(frozen=True)
class PaddingDecision:
    # True if the op supports masking and the input needs fixing
    do_mask: bool
    # True if the op doesn't support masking and the input needs fixing
    do_overwrite: bool
    # The value to set the input padding to with masking or overwriting
    input_vals: dict[str, float]
    # True if an input needs fixing but the op cannot be masked and its
    # inputs cannot be overwritten (see _has_non_standard_arrangement)
    unsafe: bool = False


class DomainRangeTracer(DomainRangeSolver):
    """
    Traces through a graph to infer and correct the state of padding.

    Each graph node has to be fed to the tracer in topological order.
    For each node, it will validate the operands, verify if they
    need padding correction and compute output padding if any.
    """

    name = "DomainRangeTracer"

    def __init__(self, graph: GraphLowering):
        super().__init__()
        self.current_op: ComputedBuffer | None = None
        # buffer name -> output set
        self.buffer_range = dict[str, Set]()
        # Same as buffer_range, but reset for each op to account
        # for slicing
        self.current_reads = dict[str, Set]()
        # op name -> (arg name -> adjusted )
        self.buffer_input = dict[str, dict[str, Set]]()
        self.graph = graph
        # op name -> (input name -> arrangement insert_ea_shuffle gives it)
        self.shuffle_plan: dict[str, dict[str, ElementArrangement]] = {}

    def start_op(self, op):
        self.current_op = op
        self.current_reads = {}

    def load(self, name: str, index: sympy.Expr) -> Set:
        assert self.current_op is not None

        padding_range = None
        if (overwrites := self.buffer_input.get(self.current_op.name)) is not None:
            if (val := overwrites.get(name)) is not None:
                padding_range = val
        else:
            self.buffer_input[self.current_op.name] = {}

        if padding_range is None:
            padding_range = self.current_reads.get(name)
            if padding_range is not None and _INDIRECT_INDEX_SYM in getattr(
                index, "free_symbols", ()
            ):
                # An indirect load does not read the source's padding: in the
                # output's padding lanes it reads source[i], where i is the
                # index's padding, which indirect_indexing restricts to 0. So
                # the lanes hold valid source elements, i.e. user values.
                padding_range = _user_values()
        if padding_range is None:
            current_op_name = (
                self.current_op.name if self.current_op is not None else None
            )
            raise ValueError(
                f"Expected range of buffer {name} to be known. Current op is {current_op_name}"
            )
        return padding_range

    def store(
        self,
        name: str,
        index: sympy.Expr,
        value: Set,
        mode=None,
    ) -> None:
        self.buffer_range[name] = value

    def store_reduction(self, name: str, index: sympy.Expr, value: Set) -> None:
        self.buffer_range[name] = value

    def run_node(self, op: Operation) -> PaddingDecision:
        self.start_op(op)
        padded = is_padded(self.graph, op)

        input_buffers, any_input_padded = self.handle_operands(op, padded)

        if isinstance(op, InputsKernel):
            self.handle_graph_input(op, padded)
            return PaddingDecision(False, False, {})

        if _is_allocation(op):
            # An empty() allocation writes nothing: its memory, padding
            # included, holds whatever was there. Tracing it would load
            # Inductor's zero-element placeholder, a NaN constant.
            self.buffer_range[op.name] = _user_values() if padded else EmptySet
            return PaddingDecision(False, False, {})

        if padded or any_input_padded:
            # Even if the output of this op is not padded, we need to run
            # the input validation if there are padded inputs
            do_coord_mask, do_pad = self.trace_op(op, input_buffers)
        else:
            do_coord_mask = do_pad = False

        if do_coord_mask and _drops_pointwise_mask(op, self.graph):
            # Codegen will not mask this op, so its inputs keep the padding
            # that made the trace ask for a mask, and the output padding is
            # whatever the op computes from it.
            do_coord_mask, do_pad = False, True
            self.buffer_range[op.name] = _user_values()

        unsafe = False
        if (do_coord_mask or do_pad) and _has_non_standard_arrangement(
            op, self.graph, self.shuffle_plan.get(op.name, {})
        ):
            # Neither fix is available: the inputs keep the padding that made
            # the trace ask for one, and the output padding is whatever the op
            # computes from it.
            do_coord_mask = do_pad = False
            unsafe = True
            self.buffer_range[op.name] = _user_values()

        if not padded:
            self.buffer_range[op.name] = EmptySet
        elif is_restickify_op(op, self.graph):
            # The output's stick is a non-stick dim of the input, so its padding
            # lanes come from input rows past that dim's valid extent, not from
            # the input's padding. insert_restickify_padding (which runs later)
            # grows the input allocation to cover them, and nothing writes the
            # new rows, so their content is unknown. Mark that on the output and
            # leave the input's range alone.
            self.buffer_range[op.name] = self.buffer_range[op.name].union(
                _user_values()
            )

        overwrites = {}

        if do_coord_mask or do_pad:
            for arg_name, pad_set in self.buffer_input[op.name].items():
                overwrites[arg_name] = float(pick_element(pad_set))

            if do_pad and len(set(overwrites.values())) > 1:
                raise ValueError(
                    f"Op {op.name} needs padding but its arguments were assigned "
                    f"different padding values: {overwrites}"
                )

        return PaddingDecision(do_coord_mask, do_pad, overwrites, unsafe=unsafe)

    def handle_graph_input(self, op, padded):
        if not padded:
            self.buffer_range[op.name] = EmptySet
            return
        if isinstance(op, SpyreConstantFallback):
            self.buffer_range[op.name] = _value_set(op.constant_args[0])
            return

        for _class, assumed in _ASSUMED_PADDING.items():
            if isinstance(op, _class):
                self.buffer_range[op.name] = assumed()
                break
        else:
            # Nothing is known about what an unlisted kernel leaves in the
            # padding, so assume anything a user value can be.
            logger.warning(
                "%s (%s) has no entry in _ASSUMED_PADDING; assuming its padding "
                "can hold any value.",
                op.get_name(),
                type(op).__name__,
            )
            self.buffer_range[op.name] = _user_values()

    def handle_operands(
        self, op: Operation, padded: bool
    ) -> tuple[dict[str, Buffer], bool]:
        reads = op.get_read_writes().reads
        input_buffers = dict[str, Buffer]()
        any_input_padded = False
        for dep in reads:
            buf = self.graph.get_buffer(dep.name)
            while isinstance(buf, MutableBox):
                buf = buf.data
            if isinstance(buf, TorchBindObject):
                # An opaque script object (e.g. a process group passed to a
                # collective) holds no tensor data, so it has no padding.
                continue
            stl = _get_stl(self.graph, buf)
            buf_is_padded = is_padded(self.graph, buf) if stl is not None else False
            if isinstance(buf, InputBuffer):
                if dep.name not in self.buffer_range:
                    if is_spyre_layout(buf.layout):
                        assert stl is not None
                        # Seed from the padding the input held before the graph,
                        # once: after a mutation the range is what that left.
                        self.buffer_range[dep.name] = (
                            _input_padding_range(stl) if buf_is_padded else EmptySet
                        )
                    else:
                        # other device buffers are not padded
                        self.buffer_range[dep.name] = EmptySet
            else:
                assert dep.name in self.buffer_range, (
                    f"Nodes seen out of order, expected {dep.name} "
                    f"({type(buf).__name__}) to have been visited"
                )
            self.current_reads[dep.name] = self.buffer_range[dep.name]
            input_buffers[dep.name] = buf
            if stl is None:
                continue

            # The read is a slice when it touches fewer elements than the
            # buffer holds. Compare host numels, both in the graph's size
            # symbols (valid_elements is concrete even when the sizes are
            # dynamic, so it cannot be compared with a symbolic read). A
            # read not proven to cover the buffer counts as a slice.
            is_sliced = not V.graph.sizevars.statically_known_geq(
                dep.get_numel(), V.graph.get_numel(dep.name)
            )

            # If the output is padded and there is slicing on the input it means
            # that the if there is slicing along the stick dim, valid values
            # from the input can end up in the output padding
            # TODO: refine analysis to exclude non-stick slicing cases
            # An input with no padding cannot supply the output's padding lanes
            # from its own padding: they read valid input elements instead
            # (a broadcast, a transpose, or a restickify that also reads
            # another buffer and so is not recognised by is_restickify_op).
            reads_valid_into_padding = is_sliced or (
                self.buffer_range[dep.name] is EmptySet
            )
            if padded and reads_valid_into_padding:
                self.current_reads[dep.name] = self.current_reads[dep.name].union(
                    _user_values()
                )
                buf_is_padded = True
            any_input_padded = any_input_padded or buf_is_padded
        return input_buffers, any_input_padded

    def trace_op(self, op, input_buffers: dict[str, Buffer]) -> tuple[bool, bool]:
        # Built on the first violation only: an op that violates no domain
        # never needs to map an operand back to its buffer.
        index2arg: OperandMap | None = None
        do_coord_mask = False
        do_pad = False
        # Fixed point loop until we can either allow the inputs to pass unmodified or
        # find a suitable padding. So the max iteration count is 1 for the
        # first try and 1 retry for each argument
        for i in range(1 + len(input_buffers)):
            try:
                self.indirect_calls = 0
                _call_inner(op)
                break
            except InvalidDomain as inv_domain:
                if index2arg is None:
                    index2arg = inx2arg(op)
                name = _blamed_input(op, inv_domain, index2arg, input_buffers)
                buf = input_buffers[name]
                do_coord_mask = can_coord_mask(inv_domain.func, buf.layout.dtype)
                do_pad = not do_coord_mask

                try:
                    pad_value = get_or_pick_pad_value(inv_domain, buf.layout.dtype)
                    self.buffer_input[op.name][name] = FiniteSet(pad_value)
                except ValueError:
                    raise ValueError(
                        f"Could not find legal pad for input {name} of {op.name}:{inv_domain.func}"
                    )
        else:
            raise ValueError(f"Could not find an input padding that op {op.name}")
        return do_coord_mask, do_pad

    def handle_mutation_output(self, op):
        if isinstance(op, ComputedBuffer) and isinstance(
            op.layout, MutationLayoutSHOULDREMOVE
        ):
            target = op.layout.target
            while isinstance(target, (MutableBox, ReinterpretView)):
                target = target.data
            target_name = target.maybe_get_name()
            if target_name is not None:
                target_is_padded = is_padded(self.graph, target)
                # Seed a mutated input with its padding from before the graph,
                # unless an earlier mutation already set what it holds now.
                if (
                    isinstance(target, InputBuffer)
                    and target_name not in self.buffer_range
                ):
                    self.buffer_range[target_name] = (
                        _input_padding_range(_get_stl(self.graph, target))
                        if target_is_padded
                        else EmptySet
                    )

                assert target_name in self.buffer_range, (
                    f"Mutation buffer {op} seen before the buffer it mutates {target_name}"
                )

                if not target_is_padded:
                    self.buffer_range[target_name] = EmptySet
                    return

                # If we're here it means that the target is padded.
                # Without deeper analysis we don't know if the values written into the
                # destination padding come from source padding or valid elements.
                # Set the resulting padding to all possible inputs united with
                # what could be in the mutation source buffer padding.
                user_data = _user_values()
                pad_set = self.buffer_range[op.name]
                self.buffer_range[target_name] = user_data.union(pad_set)


@dataclasses.dataclass(frozen=True)
class SetDtype:
    set: Set
    dtype: torch.dtype | None


class SetDtypeTracer(DefaultHandler):
    """Run DomainRangeTracer and DtypePropagationOpsHandler side by side.

    Some operations like exp() can have special limitations depending on
    the Dtype. This handler wraps the DomainRangeTracer which operates on
    a purely mathematical level of abstraction.
    """

    name = "SetDtypeTracer"

    def __init__(self, tracer: DomainRangeTracer):
        super().__init__()
        self.tracer = tracer
        self.dtype_rules = DtypePropagationOpsHandler()

    @staticmethod
    def _sets(x):
        if isinstance(x, SetDtype):
            return x.set
        if isinstance(x, (tuple, list)):
            return type(x)(SetDtypeTracer._sets(e) for e in x)
        return x

    def _dtype(self, name: str, args, kwargs) -> Any:
        values = [*args, *kwargs.values()]
        if any(isinstance(v, SetDtype) and v.dtype is None for v in values):
            return None
        rule = getattr(self.dtype_rules, name, None)
        if rule is None:
            return None
        try:
            return rule(*args, **kwargs)
        except (AssertionError, AttributeError, TypeError):
            # A rule that cannot handle these args (e.g. a list of indices
            # passed to promote_types) leaves the dtype unknown; only
            # dtype-dependent domains need it.
            return None

    @staticmethod
    def _wrap(r, dtype):
        if isinstance(r, Set):
            return SetDtype(r, dtype)
        if isinstance(r, tuple):
            dtypes = dtype if isinstance(dtype, tuple) else (dtype,) * len(r)
            return tuple(SetDtypeTracer._wrap(e, d) for e, d in zip(r, dtypes))
        return r

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]):
        r = getattr(self.tracer, name)(
            *self._sets(args), **{k: self._sets(v) for k, v in kwargs.items()}
        )
        if not isinstance(r, (Set, tuple)):
            return r
        return self._wrap(r, self._dtype(name, args, kwargs))

    def load(self, name: str, index: sympy.Expr) -> SetDtype:
        return SetDtype(self.tracer.load(name, index), V.graph.get_dtype(name))

    def constant(self, value: Union[bool, float, int], dtype: torch.dtype) -> Set:
        return self._wrap(self.tracer.constant(value, dtype), dtype)

    def exp(self, x0) -> SetDtype:
        # exp overflows above log(max finite value): ~11.09 for fp16, ~88.72
        # for fp32. An unknown dtype gets the narrower fp16 domain.
        upper = 88.7 if x0.dtype == torch.float32 else 11.05
        domain = Interval(-sympy.oo, upper)
        if not x0.set.is_subset(domain):
            raise InvalidDomain(domain, "exp")
        return self._default("exp", args=(x0,), kwargs={})

    def to_dtype(
        self,
        x: SetDtype,
        dtype: torch.dtype,
        src_dtype: torch.dtype | None = None,
        use_compute_types: bool = True,
    ) -> SetDtype:
        return SetDtype(
            self.tracer.to_dtype(x.set, dtype, src_dtype, use_compute_types), dtype
        )


@dataclasses.dataclass(frozen=True)
class ArgName:
    name: str


class _OpResult:
    """The value of an op that consumed operands: not a buffer of its own."""


_OP_RESULT = _OpResult()


class ArgNameToIndexTracer(DefaultHandler):
    """Helper to map argument names to operand indices

    For an operation like x * y, op.read_wites().reads will contain
    2 dependencies which means that we should be able to match the argument
    index to the argument name. But for example, x * x has only one read
    dependency. This tracer is meant to build this mapping.

    InvalidDomain.arg_index is a position among the operands of the op that
    raised it, so the mapping is only sound for a body with one op that takes
    operands, each a load or a leaf (a constant, an index_expr). That is the
    shape split_multi_ops leaves, and it runs before track_padding_value. A
    body it left fused, where an operand is another op's result (to_dtype(b))
    or two ops take operands, is refused with Unsupported rather than blaming
    the wrong buffer.

    indirect_indexing is not counted as such an op. Its InvalidDomain names the
    call by its ordinal in the body, so its operands are kept apart, in
    indirect_operands, in call order: a body may index with several tensors
    (index_put with three index tensors) next to the op that takes operands.
    """

    def __init__(self):
        super().__init__()
        self.name2inx = dict[str, list[int]]()
        self.constant_counter = 0
        self.leaf_counter = 0
        # Names of the ops that took operands, in call order.
        self.consumers = list[str]()
        # The operand of each indirect_indexing call, in call order.
        self.indirect_operands = list[str]()

    @staticmethod
    def _refuse(reason: str) -> Unsupported:
        return Unsupported(
            f"padding inference on a body {reason}; split_multi_ops should "
            "have split it into one op per buffer"
        )

    def _check_operand(self, name: str, arg: Any) -> None:
        if isinstance(arg, _OpResult):
            raise self._refuse(f"where {name} reads the result of another op")
        if isinstance(arg, (tuple, list)):
            for a in arg:
                self._check_operand(name, a)

    def get_inx2arg(self) -> list[str]:
        for name, indices in self.name2inx.items():
            assert len(indices) > 0, f"Could not resolve index of arg {name}"

        index_entries = [
            (index, name)
            for name, indices in self.name2inx.items()
            for index in indices
        ]
        index_entries.sort(key=lambda pair: pair[0])

        if len(self.consumers) > 1:
            raise self._refuse(
                f"with more than one op taking operands ({', '.join(self.consumers)})"
            )

        inx2arg = []

        for i, (index, name) in enumerate(index_entries):
            if i > 0:
                assert index_entries[i - 1][0] in [index, index - 1], "Skipped argument"
            inx2arg.append(name)

        return inx2arg

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]):
        if name in ("store", "store_reduction"):
            return
        if name == "indirect_indexing":
            index = args[0] if args else kwargs.get("x")
            self._check_operand(name, index)
            assert isinstance(index, ArgName), (
                f"indirect_indexing operand is not a load or a leaf: {index!r}"
            )
            self.indirect_operands.append(index.name)
            return _INDIRECT_INDEX_SYM
        for argname, arg in kwargs.items():
            assert not isinstance(arg, ArgName), (
                f"Can't determine order of kwargs. Found kwarg {argname}"
            )
            self._check_operand(name, arg)
        for arg in args:
            self._check_operand(name, arg)

        counter = 0
        for arg in args:
            if isinstance(arg, ArgName):
                self.name2inx.setdefault(arg.name, [])
                self.name2inx[arg.name].append(counter)
                counter = counter + 1

        if counter == 0:
            # A leaf such as index_expr: an operand slot of its own, like a
            # constant.
            leaf = f"__leaf_{self.leaf_counter}"
            self.leaf_counter += 1
            return ArgName(leaf)
        self.consumers.append(name)
        return _OP_RESULT

    def load(self, name: str, index: sympy.Expr) -> ArgName:
        return ArgName(name)

    def reduction(
        self,
        dtype: torch.dtype,
        src_dtype: torch.dtype,
        reduction_type,
        value: Set | tuple[Set, ...],
    ) -> _OpResult:
        if not isinstance(value, tuple):
            value = (value,)
        self._check_operand(reduction_type, value)
        for i, v in enumerate(value):
            assert isinstance(v, ArgName)
            # Append, as _default and scan do: batchmatmul(x, x) is x twice.
            self.name2inx.setdefault(v.name, []).append(i)
        self.consumers.append(reduction_type)
        return _OP_RESULT

    def scan(
        self,
        dtypes: tuple[torch.dtype, ...],
        combine_fn: Any,
        values: tuple[ArgName, ...],
    ) -> tuple[_OpResult, ...]:
        self._check_operand("scan", values)
        for i, v in enumerate(values):
            assert isinstance(v, ArgName)
            self.name2inx.setdefault(v.name, []).append(i)
        self.consumers.append("scan")
        return tuple(_OP_RESULT for _ in values)

    def constant(self, value: Union[bool, float, int], dtype: torch.dtype):
        name = f"__const_{self.constant_counter}"
        self.constant_counter += 1
        return ArgName(name)


@dataclasses.dataclass(frozen=True)
class OperandMap:
    """The names InvalidDomain.arg_index resolves to, from inx2arg."""

    # The operands of the body's op, by position.
    operands: list[str]
    # The operand of each indirect_indexing call, by call ordinal.
    indirect_operands: list[str]


def inx2arg(op: ComputedBuffer) -> OperandMap:
    arg_pos_tracer = ArgNameToIndexTracer()
    with V.set_ops_handler(arg_pos_tracer):
        _call_inner(op)
    return OperandMap(
        arg_pos_tracer.get_inx2arg(), list(arg_pos_tracer.indirect_operands)
    )


def _blamed_input(
    op: ComputedBuffer,
    inv_domain: InvalidDomain,
    operand_map: OperandMap,
    input_buffers: dict[str, Buffer],
) -> str:
    """The input buffer that inv_domain blames, which padding can fix."""
    if inv_domain.func == "indirect_indexing":
        index2arg = operand_map.indirect_operands
        what = "indirect_indexing calls"
    else:
        index2arg = operand_map.operands
        what = "operands"
    if inv_domain.arg_index >= len(index2arg):
        raise Unsupported(
            f"padding inference on {op.get_name()}: {inv_domain.func} blames "
            f"operand {inv_domain.arg_index}, but the body has "
            f"{len(index2arg)} {what}"
        )
    name = index2arg[inv_domain.arg_index]
    if name not in input_buffers:
        # A constant or an index_expr: its value is not padding.
        raise Unsupported(
            f"padding inference on {op.get_name()}: {inv_domain.func} rejects "
            f"operand {inv_domain.arg_index}, which is not an input buffer"
        )
    return name


# NOTE: the mask value is a large finite negative, not -inf. encode_constant()
# (module.cpp -> deeptools::FloatToFp16Bin) mis-encodes IEEE +-inf as a NaN bit
# pattern instead of the fp16 infinity encoding (confirmed empirically: -inf
# round-trips to NaN, not 0xFC00), so exp(-inf) never reaches the runtime as
# exp(-inf) -- it reaches it as exp(NaN), which poisons the output instead of
# masking it to 0. -1e4 is finite (encodes correctly) and still underflows
# exp() to exactly 0 in fp16 (fp16's smallest positive value is ~6e-8; anything
# below about -12 already underflows), so it produces the same masking effect
# without going through the broken infinity path.
#
# The max/min reduction identities below have the same encode_constant bug:
# _get_mask_value("max") fed float("-inf") through the same broken path, so a
# max-reduction's padded lanes were seeded with NaN instead of -inf. Unlike
# exp's poisoned-but-locally-contained NaN, max(x, NaN) == NaN -- the identity
# failure propagates through the whole reduction result, not just the padded
# lanes, which would poison any block_max = torch.amax(scores, dim=-1) whose
# padded lanes get reduced over. _FP16_MAX/_FP16_MIN are the most extreme
# finite fp16 values, so they lose (max)/win (min) against any real fp16 score
# while still encoding correctly.
_FP16_MAX = FP16_MAX
_FP16_MIN = FP16_MIN

# 32-bit coordinate masking uses a repeating 16-bit pattern for the mask
# value. 0.0 (used for sum/mean) already satisfies this requirement.
# For max and min, the largest finite values with matching upper and lower
# 16-bit halves are constructed directly from their bit patterns.
_FP32_MIN = struct.unpack("<f", struct.pack("<I", 0xFF7FFF7F))[0]  # -3.40279751e38
_FP32_MAX = struct.unpack("<f", struct.pack("<I", 0x7F7F7F7F))[0]  # 3.39617752e38
_FP32_ALMOST_1 = struct.unpack("<f", struct.pack("<I", 0x3F803F80))[
    0
]  # 1.0019378662109375

_PADDING_MASK_VALUES: dict[str, dict[DataFormats, float]] = {
    "max": {
        DataFormats.SEN169_FP16: _FP16_MIN,
        DataFormats.IEEE_FP32: _FP32_MIN,
    },
    "min": {
        DataFormats.SEN169_FP16: _FP16_MAX,
        DataFormats.IEEE_FP32: _FP32_MAX,
    },
    "exp": {
        DataFormats.SEN169_FP16: -1e4,  # exp(-1e4) underflows to 0 in fp16; see NOTE above.
        DataFormats.IEEE_FP32: _FP32_MIN,
    },
    "reciprocal": {
        DataFormats.SEN169_FP16: float("inf"),
        DataFormats.IEEE_FP32: _FP32_MAX,
    },
    "rsqrt": {
        DataFormats.SEN169_FP16: float("inf"),
        DataFormats.IEEE_FP32: _FP32_MAX,
    },
    "log": {
        DataFormats.SEN169_FP16: 1,
        DataFormats.IEEE_FP32: _FP32_ALMOST_1,
    },
    "realdiv": {
        DataFormats.SEN169_FP16: float("inf"),
        DataFormats.IEEE_FP32: _FP32_MAX,
    },
    "sum": {
        DataFormats.SEN169_FP16: 0,
        DataFormats.IEEE_FP32: 0,
    },
    "mean": {
        DataFormats.SEN169_FP16: 0,
        DataFormats.IEEE_FP32: 0,
    },
    "batchmatmul": {
        DataFormats.SEN169_FP16: 0,
        DataFormats.IEEE_FP32: 0,
    },
}

_POINTWISE_PADDING_OPS: set[str] = {"exp", "reciprocal", "rsqrt", "log", "realdiv"}


def pick_element(s: Set):
    """Return a valid real element of s, or raise ValueError.

    NaN is never picked: the element is a padding value to write.
    """
    s, _ = _without_nan(s)

    # Prefer zero, then one.
    for x in (0, 1):
        if s.contains(x) is S.true:
            return x

    if isinstance(s, FiniteSet):
        if not s:
            raise ValueError("Empty set")
        return min(s)

    if isinstance(s, Interval):
        a, b = s.start, s.end

        if not s.left_open:
            x = a
        elif a == -oo:
            x = b - 1
        elif b == oo:
            x = a + 1
        else:
            x = (a + b) / 2

        if s.contains(x):
            return x

    raise ValueError(f"Cannot select an element from {s}")


def get_pad_value(func, dtype) -> float | None:
    if func.startswith("batchmatmul"):
        return 0
    if func == "indirect_indexing":
        return 0
    # bfloat16 is stored on device as SEN169_FP16, like float16.
    if dtype in (torch.float16, torch.bfloat16):
        data_format = DataFormats.SEN169_FP16
    elif dtype == torch.float32:
        data_format = DataFormats.IEEE_FP32
    else:
        return None
    return _PADDING_MASK_VALUES.get(func, {}).get(data_format, None)


def can_coord_mask(func_name, dtype) -> bool:
    if func_name in _PADDING_MASK_VALUES:
        return get_pad_value(func_name, dtype) is not None
    return False


def _index_syms(n: int) -> tuple[sympy.Symbol, ...]:
    """The index symbols _trace_inner_fn passes to a traced inner_fn."""
    return tuple(sympy.Symbol(f"_i{k}") for k in range(n))


def _is_allocation(op: Operation) -> bool:
    """Whether op is an empty() allocation, which writes nothing.

    Inductor's empty_strided realizes a zero-filled Pointwise and then sets its
    ranges to zeros, so the scheduler emits no kernel for it, and make_loader
    swaps its body for nop_loader_fn: a NaN constant for floating dtypes.
    """
    return (
        isinstance(op, ComputedBuffer)
        and isinstance(op.data, Pointwise)
        and op.data.is_zero_elements()
        and not isinstance(op.layout, MutationLayoutSHOULDREMOVE)
    )


def _call_inner(op):
    ranges = op.data.ranges
    syms = _index_syms(len(ranges))
    store_fn = op.get_store_function()
    if isinstance(op.data, Reduction):
        r_ranges = op.data.reduction_ranges
        r_syms = tuple(sympy.Symbol(f"_r{k}") for k in range(len(r_ranges)))
        store_fn(syms, r_syms)
    elif isinstance(op.data, Scan):
        scan_ranges = op.data.scan_ranges
        scan_syms = tuple(sympy.Symbol(f"_r{k}") for k in range(len(scan_ranges)))
        store_fn(syms, scan_syms)
    else:
        store_fn(syms)


def _drops_pointwise_mask(op: Operation, graph: GraphLowering) -> bool:
    """Whether codegen leaves pointwise op unmasked even if it asks for a mask.

    _get_coordinate_mask in codegen/superdsc.py skips the pointwise mask when
    an input does not iterate a padded dim, i.e. is broadcast along it (as in
    x / x.sum(-1, keepdim=True)): SAMV would substitute the mask value only
    into the other inputs. A padded dim is a stick dim of one of the op's
    tensors whose extent is not a whole number of sticks, and an input does
    not iterate it when the dim's symbol is missing from its index.

    It also skips it for an op with a staggered arrangement (an operand in
    STAGGERED_EAS, or a typecast between element widths): _adjust_for_staggered_ea
    in spyre_kernel rounds its stick var up to whole write groups, so the
    iteration space has no partial stick left for the mask to cover.

    This errs towards True (e.g. for a dynamic extent), which only gives up
    the mask.
    """
    if not isinstance(op, ComputedBuffer) or not isinstance(op.data, Pointwise):
        return False
    write = _write_dep(op)
    reads = [d for d in op_read_writes(op).reads if isinstance(d, MemoryDep)]
    if len(reads) == 1 and (
        graph.get_dtype(reads[0].name).itemsize != graph.get_dtype(write.name).itemsize
    ):
        return True
    padded_syms = set()
    for dep in (write, *reads):
        buf = graph.get_buffer(dep.name)
        stl = _get_stl(graph, buf) if buf is not None else None
        if stl is not None and stl.element_arrangement in STAGGERED_EAS:
            return True
        if stl is None or (sym := _stick_symbol(stl, dep)) is None:
            continue
        extent = dep.ranges.get(sym)
        if extent is None:
            continue
        if not extent.is_Integer or compute_padding(
            int(extent), graph.get_dtype(dep.name)
        ):
            padded_syms.add(sym)
    return any(
        sym not in dep.index.free_symbols for dep in reads for sym in padded_syms
    )


def _has_non_standard_arrangement(
    op: Operation,
    graph: GraphLowering,
    shuffled: Mapping[str, ElementArrangement],
) -> bool:
    """Whether an input of op is in an arrangement its padding cannot be fixed in.

    Coordinate masking, which the backend compiler applies, keeps one interval
    at the end of the innermost dim (the stick), so it needs the live elements
    of the op's inputs at the start of their last stick, as in STANDARD order.
    The output's arrangement does not matter: an op reading such inputs can be
    masked whatever it writes. Nothing overwrites the padding of a
    non-STANDARD input yet either.

    A staggered arrangement permutes the elements of a write group, but its
    live elements still form one interval when the read's stick extent leaves
    at most one run of them in the last group, or lacks only its last run
    (stick_reduction_reads_padding); insert_ea_shuffle relies on the mask
    then. Any other staggered extent, or one that is not a known integer, and
    every other arrangement, is reported.

    shuffled maps an input to the arrangement insert_ea_shuffle, which runs
    after this analysis, will make the op read it in instead.
    """
    for dep in op_read_writes(op).reads:
        buf = graph.get_buffer(dep.name)
        if buf is None or isinstance(buf, TorchBindObject):
            continue
        stl = _get_stl(graph, buf)
        if stl is None:
            continue
        ea = shuffled.get(dep.name, stl.element_arrangement)
        if ea == ElementArrangement.STANDARD:
            continue
        if ea not in STAGGERED_EAS or not isinstance(dep, MemoryDep):
            return True
        sym = _stick_symbol(stl, dep)
        extent = dep.ranges.get(sym) if sym is not None else None
        if extent is None or not extent.is_Integer:
            return True
        if stick_reduction_reads_padding(ea, stl.device_size[-1], int(extent)):
            return True
    return False


def is_spyre_layout(layout: Layout):
    return layout.device.type == DEVICE_NAME


def _get_stl(
    graph: GraphLowering, node: IRNode | Layout | SpyreTensorLayout
) -> SpyreTensorLayout | None:
    if isinstance(node, ComputedBuffer) and isinstance(
        node.layout, MutationLayoutSHOULDREMOVE
    ):
        target = node.layout.target
        while isinstance(target, ReinterpretView):
            target = target.data
        target_name = target.get_name()
        node = graph.get_buffer(target_name)
    if isinstance(node, IRNode):
        layout = node.maybe_get_layout()
        if layout is None:
            # FallbackKernels and others
            return None
        node = layout
    if isinstance(node, Layout):
        assert isinstance(node, FixedLayout), f"Expected finalized layout, got {node}"
        if not isinstance(node, FixedTiledLayout):
            assert not is_spyre_layout(node)
            return None
        node = node.device_layout
    return node


def is_padded(graph: GraphLowering, node: IRNode | Layout | SpyreTensorLayout) -> bool:
    stl = _get_stl(graph, node)
    if stl is None:
        return False

    total_size = math.prod(stl.device_size)
    if not stl.valid_elements:
        # TODO: the constructor that creates empty valid_elements is
        # being deprecated. Remove this if afterwards.
        numel = _host_numel(node)
        return numel is None or numel < total_size

    total_valid_elems = math.prod(stl.valid_elements.values())
    return total_valid_elems < total_size


def _host_numel(node: IRNode | Layout) -> int | None:
    size = node.size if isinstance(node, Layout) else node.get_size()
    numel = sympy_product(size)
    return int(numel) if numel.is_Integer else None


def _input_padding_range(layout: SpyreTensorLayout) -> Set:
    """Possible values in the padding of a padded graph input.

    A graph input may have been DMA'd from the host or written by an earlier
    graph or eager kernel, so its padding can hold any value.
    """
    return _user_values()


# The padding each kind of graph-input producer leaves, as a function so the
# set is built per lookup: it depends on config.padding_strict_mode, which can
# change after import.
_ASSUMED_PADDING: dict[type, Callable[[], Set]] = {
    # Graph inputs (InputBuffer) are handled by _input_padding_range.
    # Each collective behaves a bit differently wrt. to padding,
    # but the fact is that we don't know what is being read from
    # other processes, so for now it's better to be conservative.
    SpyreCollectiveKernel: _user_values,
    WaitKernel: _user_values,
    SpyreEmptyFallback: _user_values,
    # spyre_arange_tensor returns a slice of a longer cached buffer, so a ramp
    # whose length is not a whole number of sticks carries the ramp's next
    # values in its padding, and the column's padding is whatever the H2D copy
    # left there. Neither is a contract of that function.
    SpyreArangeFallback: _user_values,
    MultiOutput: _user_values,
    FallbackKernel: _user_values,
    # A host-to-device copy writes the host elements; the padding lanes hold
    # whatever the copy left there.
    DeviceCopy: _user_values,
}


def get_or_pick_pad_value(inv_domain: InvalidDomain, dtype: torch.dtype):
    pad_value = get_pad_value(inv_domain.func, dtype)
    if pad_value is None or not inv_domain.domain.contains(pad_value):
        pad_value = pick_element(inv_domain.domain)
    return pad_value


def track_padding_value(graph: GraphLowering) -> None:
    """Infer the padding of every buffer and decide which inputs to mask.

    Runs after split_multi_ops, so each op is a single SDSC op and a mask
    value applies to that op alone.

    TODO: the passes that run after this one (insert_restickify,
    insert_post_mutation_restickify, insert_restickify_padding) are assumed to
    either copy a buffer's padding unchanged or fill it with 0. They do not
    re-run the analysis, so a pass that breaks that assumption must update the
    padding it changes.
    """
    from .element_arrangement import shuffle_plan

    operations = flat_view(graph.operations)
    tracer = DomainRangeTracer(graph)
    tracer.shuffle_plan = shuffle_plan(graph)

    with V.set_ops_handler(SetDtypeTracer(tracer)):
        for op in list(operations):
            decision = tracer.run_node(op)
            if decision.do_mask:
                op.input_mask_values = decision.input_vals
            elif decision.unsafe:
                # TODO: no mechanism masks or overwrites the padding of a
                # non-STANDARD element arrangement yet.
                logger.warning(
                    "Operation input buffer may contain incompatible values in the "
                    "padding, and its element arrangement cannot be masked or "
                    "overwritten. op=%s",
                    op.get_operation_name(),
                )
            elif decision.do_overwrite:
                # TODO: if coord masking is not available, the padding must be overwritten.
                # For now there are no passes to do that, so we log a warning
                logger.warning(
                    "Operation input buffer may contain incompatible values in the padding. "
                    "op=%s",
                    op.get_operation_name(),
                )

            tracer.handle_mutation_output(op)


# --------------------------------------------------------------------------- #
# insert_staggered_ea_padding                                                 #
# --------------------------------------------------------------------------- #


def write_group_elems(
    element_arrangements: Collection[ElementArrangement],
    elems_per_stick: Collection[int],
) -> int:
    """Elements of the group an op converts or reorders at once, given its operands.

    The hardware converts and reorders whole sticks of the operand with the most
    elements per stick, and a ``DL16_TO_FP32`` value spreads each FP16 stick over a
    pair of FP32 sticks, so an op touching one moves whole FP16 sticks even when
    every operand is FP32.  Each buffer such an op owns holds whole groups
    (``insert_staggered_ea_padding``), and the op iterates them
    (``_adjust_for_staggered_ea`` in spyre_kernel).
    """
    group_elems = max(elems_per_stick)
    if ElementArrangement.DL16_TO_FP32 in element_arrangements:
        group_elems = max(group_elems, DataFormats.SEN169_FP16.elems_per_stick())
    return group_elems


# Elements a staggered arrangement keeps together: it interleaves runs of this many
# across the sticks of a write group.
STAGGER_RUN_ELEMS = 4


def stick_reduction_reads_padding(
    element_arrangement: ElementArrangement, elems_per_stick: int, extent: int
) -> bool:
    """Whether reducing ``extent`` elements of a stick dim reads padding lanes.

    Coordinate masking keeps one interval at the start of the last stick. A
    staggered write group (``write_group_elems``) interleaves runs of
    ``STAGGER_RUN_ELEMS`` elements across its sticks, so the live elements of the
    last group form one interval only when they are at most its first run, or when
    only its last run is missing (that run takes the last slots). Otherwise live
    and padding lanes alternate and a reduction would mix them.
    """
    if element_arrangement not in STAGGERED_EAS:
        return False
    group_elems = write_group_elems((element_arrangement,), (elems_per_stick,))
    rem = extent % group_elems
    return min(rem, group_elems - rem) > STAGGER_RUN_ELEMS


def _pad_num_sticks(
    layout: FixedTiledLayout, num_sticks_dim: int, new_num_sticks: int
) -> FixedTiledLayout:
    """Grow ``layout``'s num-sticks dim to ``new_num_sticks`` sticks.

    A dim holding several sticks is sized up in place.  A single stick has no dim
    of its own to grow, as it may share a host step with the dim outside it, so an
    outermost gap dim with ``stride_map`` 0 is prepended instead.  Codegen binds
    the stick index to that gap dim (``_adjust_for_staggered_ea`` in spyre_kernel).
    """
    stl = layout.device_layout
    if stl.device_size[num_sticks_dim] != 1:
        return _pad_device_dim(layout, num_sticks_dim, new_num_sticks)
    return FixedTiledLayout(
        layout.device,
        layout.dtype,
        [concretize_expr(s) for s in layout.size],
        [concretize_expr(s) for s in layout.stride],
        SpyreTensorLayout(
            [new_num_sticks, *stl.device_size],
            [0, *stl.stride_map],
            stl.device_dtype,
            prepend_dim_valid_elements(stl, 1),
            stl.element_arrangement,
        ),
    )


def _num_sticks_dim(layout: FixedTiledLayout, dep: MemoryDep) -> int | None:
    """The device dim of ``layout`` that steps the sticks ``dep`` accesses.

    The outermost device dim whose coordinate carries the stick coordinate's
    variable, as ``rescale_stl_for_dtype`` finds it. A stick dim no longer than
    one stick never wraps into an outer dim, and every size-1 host dim has a zero
    coordinate too, so the outermost zero-coordinate dim is taken instead, which
    is where ``_pad_num_sticks`` prepends one. None when no device dim can hold
    the count, or when the stick coordinate has a variable but no host dim
    matches it.
    """
    device_coords = device_coordinates(layout.device_layout, dep, None)
    if not device_coords:
        return None
    stick_coord = device_coords[-1]
    stick_vars = stick_coord.free_symbols
    host_coords = host_coordinates(layout, dep, None)
    if stick_vars and matching_dim(host_coords, stick_coord) is None:
        return None
    outer_coords = device_coords[:-1]
    for dim, coord in enumerate(outer_coords):
        if coord.free_symbols & stick_vars:
            return dim
    for dim, coord in enumerate(outer_coords):
        if coord == sympy.S.Zero:
            return dim
    return None


def _pad_downcast_input(
    op: ComputedBuffer,
    out_layout: FixedTiledLayout,
    in_dep,
    in_buf,
    in_layout: FixedTiledLayout,
    graph: GraphLowering,
) -> None:
    """Grow a downcast's input to cover every input stick its output reads.

    A downcast packs several input sticks into one output stick: two FP32 sticks
    per FP16 stick, two FP16 sticks per FP8 stick.  The output is sized in whole
    sticks, so an input ending inside a group is read past its allocation: 96 FP32
    elements occupy 3 sticks, but their 2 FP16 sticks read 4.

    A producer's output is padded in place; a graph input is cloned first
    (``_clone_input_for_padding``).
    """
    in_stl = in_layout.device_layout
    out_stl = out_layout.device_layout
    out_dep = _write_dep(op)
    in_num_sticks_dim = _num_sticks_dim(in_layout, in_dep)
    out_num_sticks_dim = _num_sticks_dim(out_layout, out_dep)
    if in_num_sticks_dim is None or out_num_sticks_dim is None:
        return

    # The output has more elements per stick, and its num-sticks count is already
    # rounded up to whole sticks, so its capacity bounds what the input must hold.
    in_eps = in_stl.device_size[-1]
    out_eps = out_stl.device_size[-1]
    out_num_sticks = out_stl.device_size[out_num_sticks_dim]
    required_num_sticks = ceildiv(out_num_sticks * out_eps, in_eps)
    current_num_sticks = in_stl.device_size[in_num_sticks_dim]
    if current_num_sticks >= required_num_sticks:
        return

    if not isinstance(in_buf, ComputedBuffer):
        clone_buf = _clone_input_for_padding(
            op, in_dep, in_buf, graph, "insert_staggered_ea_padding"
        )
        if clone_buf is None:
            return
        in_buf = clone_buf

    in_buf.layout = _pad_num_sticks(
        in_buf.get_layout(), in_num_sticks_dim, required_num_sticks
    )

    logger.debug(
        "insert_staggered_ea_padding: padded input %s device dim %d %d -> %d",
        in_buf.get_name(),
        in_num_sticks_dim,
        current_num_sticks,
        required_num_sticks,
    )


def write_group_shortfall(
    op: ComputedBuffer, layout: FixedTiledLayout, group_elems: int
) -> tuple[int, int, int] | None:
    """How far ``op``'s output ``layout`` falls short of whole write groups.

    Returns ``(num_sticks_dim, num_sticks, required_num_sticks)`` when the sticks
    the output holds do not cover whole groups of ``group_elems`` elements
    (``write_group_elems``), and None when they do or the output has no num-sticks
    dim.
    """
    stl = layout.device_layout
    num_sticks_dim = _num_sticks_dim(layout, _write_dep(op))
    if num_sticks_dim is None:
        return None
    out_eps = stl.device_size[-1]
    if out_eps >= group_elems:
        return None
    sticks_per_group = ceildiv(group_elems, out_eps)
    num_sticks = stl.device_size[num_sticks_dim]
    required_num_sticks = ceildiv(num_sticks, sticks_per_group) * sticks_per_group
    if num_sticks >= required_num_sticks:
        return None
    return num_sticks_dim, num_sticks, required_num_sticks


def _pad_upcast_output(
    op: ComputedBuffer, layout: FixedTiledLayout, group_elems: int
) -> None:
    """Grow an output written in groups of several sticks to whole groups.

    An upcast writes one input stick across several output sticks: an FP16 stick
    staggers across a pair of FP32 sticks, and an FP8 stick converts into two FP16
    sticks.  The hardware writes the whole group, but layout propagation sizes the
    output by the sticks its live elements occupy.  An op that keeps the
    ``DL16_TO_FP32`` arrangement, or un-staggers it, writes whole pairs the same
    way.

    Args:
        op: The buffer to grow.
        layout: ``op``'s layout.
        group_elems: Elements per write group (``write_group_elems``).
    """
    shortfall = write_group_shortfall(op, layout, group_elems)
    if shortfall is None:
        return
    num_sticks_dim, current_num_sticks, required_num_sticks = shortfall

    op.layout = _pad_num_sticks(layout, num_sticks_dim, required_num_sticks)

    logger.debug(
        "insert_staggered_ea_padding: padded %s device dim %d %d -> %d",
        op.get_name(),
        num_sticks_dim,
        current_num_sticks,
        required_num_sticks,
    )


def _pad_single_stick_shuffle_input(op: ComputedBuffer, graph: GraphLowering) -> None:
    """Grow the one-stick input of a copy into ``DL16_TO_FP32`` to a stick pair.

    A copy into ``DL16_TO_FP32`` (the shuffle ``insert_ea_shuffle`` inserts) writes
    a whole FP32 stick pair, so it reads as many input elements as the pair holds.
    An input of one stick has neither a gap dim nor a num-sticks dim for
    ``_adjust_for_staggered_ea`` to bind the stick index to, as its output has
    after ``_pad_upcast_output``; so it is padded to a pair the same way.  An input
    of several sticks has a num-sticks dim and is left as it is.
    """
    if not isinstance(op.data, Pointwise):
        return
    reads = [r for r in op.get_read_writes().reads if hasattr(r, "name")]
    if len(reads) != 1:
        return
    in_dep = reads[0]
    in_buf = graph.get_buffer(in_dep.name)
    if in_buf is None:
        return
    in_layout = in_buf.get_layout()
    if not isinstance(in_layout, FixedTiledLayout):
        return
    in_stl = in_layout.device_layout
    if in_stl.element_arrangement == ElementArrangement.DL16_TO_FP32:
        return
    num_sticks_dim = _num_sticks_dim(in_layout, in_dep)
    if num_sticks_dim is None or in_stl.device_size[num_sticks_dim] != 1:
        return
    out_layout = op.get_layout()
    if not isinstance(out_layout, FixedTiledLayout):
        return
    _pad_downcast_input(op, out_layout, in_dep, in_buf, in_layout, graph)


def insert_staggered_ea_padding(graph: GraphLowering) -> None:
    """Pad the buffers that typecasts and staggered ops access to whole write groups.

    A typecast maps one stick of the dtype with more elements per stick onto
    several sticks of the other: an FP16 stick staggers across a pair of FP32
    sticks, and an FP8 stick holds two FP16 sticks.  The hardware converts whole
    sticks, but layout propagation sizes a buffer by the sticks its live elements
    occupy, so the rest of the group is added here.

    - An op with a ``DL16_TO_FP32`` output, the FP16 -> FP32 upcast or an op
      downstream that keeps the arrangement, pads its output.
    - Any other single-input op pads the side holding fewer elements per stick
      than its write group (``write_group_elems``): a downcast its input, an
      upcast or a copy out of ``DL16_TO_FP32`` its output.  Converting a staggered
      input back yields a ``STANDARD`` output, so the output arrangement alone
      would miss it.  A reduction writes reduced values, so only a change in
      elements per stick counts for it, not the stagger of its input.

    A mutation target cannot be padded.  A typecast into one writes a buffer of
    its own that a separate copy moves into the target, and a copy out of
    ``DL16_TO_FP32`` into one reads a padded shuffle that ``insert_ea_shuffle``
    inserts.

    Padding never touches the host size.  Growing a dim in place changes only
    ``device_size``, and codegen's backGap path covers the gap; a prepended gap dim
    instead has ``stride_map`` 0, and codegen binds the stick index to it.
    """
    fp16_eps = DataFormats.SEN169_FP16.elems_per_stick()
    for op in list(all_ops(graph.operations)):
        if not isinstance(op, ComputedBuffer):
            continue
        out_layout = op.get_layout()
        if not isinstance(out_layout, FixedTiledLayout):
            continue
        out_stl = out_layout.device_layout

        # Ops with a DL16_TO_FP32 output, the FP16 -> FP32 upcast included.  Each
        # FP32 stick pair holds one FP16 stick's elements.
        if out_stl.element_arrangement == ElementArrangement.DL16_TO_FP32:
            _pad_upcast_output(op, out_layout, fp16_eps)
            _pad_single_stick_shuffle_input(op, graph)
            continue

        # Single-input ops: typecasts and copies out of DL16_TO_FP32.
        reads = [r for r in op.get_read_writes().reads if hasattr(r, "name")]
        if len(reads) != 1:
            continue
        in_dep = reads[0]
        in_buf = graph.get_buffer(in_dep.name)
        if in_buf is None:
            continue
        in_layout = in_buf.get_layout()
        if not isinstance(in_layout, FixedTiledLayout):
            continue
        in_stl = in_layout.device_layout
        # A reduction of a DL16_TO_FP32 input writes reduced values, not the
        # input's stick pairs.
        arrangements = (
            (in_stl.element_arrangement, out_stl.element_arrangement)
            if isinstance(op.data, Pointwise)
            else ()
        )
        group_elems = write_group_elems(
            arrangements, (in_stl.device_size[-1], out_stl.device_size[-1])
        )
        if out_stl.device_size[-1] < group_elems:
            # Several output sticks per group: upcasts to STANDARD, missed above
            # (FP8 -> FP16, FP32_TO_DL16 -> FP32), and copies out of DL16_TO_FP32.
            _pad_upcast_output(op, out_layout, group_elems)
        elif in_stl.device_size[-1] < group_elems:
            # Several input sticks per output stick: downcasts, from any
            # arrangement (FP32 -> FP16, FP16 -> FP8).
            _pad_downcast_input(op, out_layout, in_dep, in_buf, in_layout, graph)
