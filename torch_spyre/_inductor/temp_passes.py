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

# This file contains inductor passes that are only needed as temp fixes

from math import prod

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true, sym_eq
from torch._inductor.pattern_matcher import (
    Arg,
    CallFunction,
    Match,
    PatternMatcherPass,
    register_graph_pattern,
)
from .logging_utils import get_inductor_logger
from .pass_utils import copy_fx_custom_meta

aten = torch.ops.aten

_REDUCTION_OPS = (
    aten.sum.default,
    aten.sum.dim_IntList,
    aten.mean.default,
    aten.mean.dim,
    aten.amax.default,
    aten.amin.default,
    aten.prod.dim_int,
)

logger = get_inductor_logger("work_division")

_RESHAPE_OPS = (
    aten.view.default,
    aten.reshape.default,
    aten._unsafe_view.default,
)

mm_to_bmm_pass = PatternMatcherPass(pass_name="unflatten_mm_to_bmm")
bmm_unflatten_pass = PatternMatcherPass(pass_name="unflatten_bmm_batch_dims")


def _node_shape(node: torch.fx.Node) -> tuple | None:
    """Return an FX node's fake/meta shape, if one is available."""
    if not isinstance(node, torch.fx.Node):
        return None
    val = node.meta.get("val")
    shape = getattr(val, "shape", None)
    return tuple(shape) if shape is not None else None


def _shapes_statically_equal(lhs, rhs) -> bool:
    """Whether two shape sequences are provably equal without adding guards."""
    return len(lhs) == len(rhs) and statically_known_true(
        sym_eq(tuple(lhs), tuple(rhs))
    )


@register_graph_pattern(
    CallFunction(aten.mm.default, Arg(), Arg()),
    pass_dict=mm_to_bmm_pass,
)
def _unflatten_mm_to_bmm(
    match: Match, mat1_node: torch.fx.Node, mat2_node: torch.fx.Node
) -> None:
    """
    Convert view(3D→2D) → mm(2D, 2D) → view(2D→3D) into bmm(3D, unsqueeze(2D)).

    When torch.matmul is called with a batched input and a 2D weight, the
    decomposition flattens the batch dimensions:
      1. view(input, [B*M, K])
      2. mm(flattened, weight) -> [B*M, N]
      3. view(mm_result, [B, M, N])

    The Spyre backend handles bmm better. This pass converts the pattern
    into a semantically correct bmm by unsqueezeing and expanding the 2D
    weight to match the batch dimension of the input.
    """
    node = match.nodes[-1]
    graph = node.graph
    lhs, rhs = mat1_node, mat2_node

    # LHS must be a reshape that flattens a higher-dim tensor to 2D
    if not (
        isinstance(lhs, torch.fx.Node)
        and lhs.op == "call_function"
        and lhs.target in _RESHAPE_OPS
    ):
        return
    lhs_input = lhs.args[0]
    if not (isinstance(lhs_input, torch.fx.Node) and "val" in lhs_input.meta):
        return
    lhs_orig_shape = list(lhs_input.meta["val"].shape)

    # RHS must be a plain 2D tensor (not a reshaped one)
    if not (isinstance(rhs, torch.fx.Node) and "val" in rhs.meta):
        return
    rhs_shape = list(rhs.meta["val"].shape)
    if len(rhs_shape) != 2:
        return

    # The mm result must feed into exactly one view that restores batch dims
    mm_users = list(node.users.keys())
    if len(mm_users) != 1:
        return
    output_view = mm_users[0]
    if not (output_view.op == "call_function" and output_view.target in _RESHAPE_OPS):
        return
    output_shape = output_view.args[1]
    if not isinstance(output_shape, (list, tuple)):
        return
    if len(output_shape) <= 2:
        return

    # Verify the output shape's batch dims match the original input's
    if list(output_shape[:-1]) != lhs_orig_shape[:-1]:
        return

    # Build the bmm: bmm(lhs_orig, unsqueeze(rhs, 0).expand(B, K, N))
    batch_dims = lhs_orig_shape[:-2]  # e.g. [2] from [2, 64, 128]
    K, N = rhs_shape

    with graph.inserting_before(node):
        # unsqueeze weight to 3D+: [K, N] → [1, ..., 1, K, N]
        unsqueezed = rhs
        rhs_dtype = rhs.meta["val"].dtype
        unsqueezed_shape = list(rhs_shape)
        for i in range(len(batch_dims)):
            unsqueezed = graph.call_function(
                aten.unsqueeze.default,
                args=(unsqueezed, 0),
            )
            unsqueezed_shape = [1] + unsqueezed_shape
            unsqueezed.meta["val"] = torch.empty(
                unsqueezed_shape, dtype=rhs_dtype, device="meta"
            )

        # expand to match batch dims: [1, ..., 1, K, N] → [B, ..., K, N]
        expanded_shape = batch_dims + [K, N]
        expanded = graph.call_function(
            aten.expand.default,
            args=(unsqueezed, expanded_shape),
        )
        expanded.meta["val"] = torch.empty(
            expanded_shape, dtype=rhs_dtype, device="meta"
        )

        # Use spyre.batched_matmul for >3D to avoid FakeTensorUpdater crash
        # (aten.bmm requires exactly 3D inputs)
        target = (
            torch.ops.spyre.batched_matmul.default
            if len(output_shape) > 3
            else aten.bmm.default
        )
        bmm_node = graph.call_function(
            target,
            args=(lhs_input, expanded),
        )
        bmm_node.meta["val"] = torch.empty(output_shape, dtype=rhs_dtype, device="meta")
        copy_fx_custom_meta(node, bmm_node)

    # Replace all uses of mm and output view with the bmm
    node.replace_all_uses_with(bmm_node)
    output_view.replace_all_uses_with(bmm_node)

    # Clean up dead nodes
    graph.erase_node(output_view)
    graph.erase_node(node)
    if not lhs.users:
        graph.erase_node(lhs)


def _is_batch_collapsing_reshape(node: torch.fx.Node) -> bool:
    """Check if a node is a reshape that collapses batch dims into a single dim."""
    if not isinstance(node, torch.fx.Node):
        return False
    if node.op != "call_function":
        return False
    if node.target not in _RESHAPE_OPS:
        return False
    # The reshape output should be 3D (batch_product, M, K)
    output_shape = node.args[1]
    if not isinstance(output_shape, (list, tuple)) or len(output_shape) != 3:
        return False
    # The input should be higher dimensional
    input_node = node.args[0]
    if isinstance(input_node, torch.fx.Node) and "val" in input_node.meta:
        input_ndim = input_node.meta["val"].dim()
        return input_ndim > 3
    return False


@register_graph_pattern(
    CallFunction(aten.bmm.default, Arg(), Arg()),
    pass_dict=bmm_unflatten_pass,
)
def _unflatten_bmm_batch_dims(
    match: Match, mat1_node: torch.fx.Node, mat2_node: torch.fx.Node
) -> None:
    """
    Undo the matmul decomposition's flattening of batch dimensions into 3D bmm.

    The matmul decomposition in torch/_decomp/decompositions.py converts N-D
    matmuls (e.g. 4D SDPA attention) into 3D by:
      1. expand(input, [B, H, M, K]) -> reshape([B*H, M, K])
      2. expand(input, [B, H, K, N]) -> reshape([B*H, K, N])
      3. bmm(reshaped1, reshaped2) -> [B*H, M, N]
      4. view(bmm_result, [B, H, M, N]) -> back to original dims

    This pass removes the reshape/view wrapper so the bmm operates on the
    original higher-dimensional tensors, which the Spyre backend can handle
    natively via its 4D batch matmul lowering.

    This is needed as the flattened views are not supported by the current
    backend. When KTIR is implemented this pass can be dropped.
    """
    node = match.nodes[-1]
    graph = node.graph
    lhs_reshape, rhs_reshape = mat1_node, mat2_node

    # Both inputs must be reshape/view that collapse batch dims to 3D
    if not _is_batch_collapsing_reshape(lhs_reshape):
        return
    if not _is_batch_collapsing_reshape(rhs_reshape):
        return

    # The bmm result must feed into exactly one view that restores the batch dims
    bmm_users = list(node.users.keys())
    if len(bmm_users) != 1:
        return
    output_view = bmm_users[0]
    if not (output_view.op == "call_function" and output_view.target in _RESHAPE_OPS):
        return

    # Get the original (pre-reshape) tensors
    lhs_orig = lhs_reshape.args[0]  # the expand or original tensor
    rhs_orig = rhs_reshape.args[0]

    # Prove the entire reshape sandwich before removing it.  Equal element
    # counts are not enough: a reshape can collapse different logical batch
    # prefixes, interchange M/K/N, or restore the result in a different order.
    # Reusing those operands directly would then make lower_bmm index one
    # producer with another operand's matrix domain.
    lhs_orig_shape = _node_shape(lhs_orig)
    rhs_orig_shape = _node_shape(rhs_orig)
    lhs_flat_shape = _node_shape(lhs_reshape)
    rhs_flat_shape = _node_shape(rhs_reshape)
    bmm_shape = _node_shape(node)
    output_shape = _node_shape(output_view)
    if (
        lhs_orig_shape is None
        or rhs_orig_shape is None
        or lhs_flat_shape is None
        or rhs_flat_shape is None
        or bmm_shape is None
        or output_shape is None
    ):
        return

    # lower_bmm currently has a native contract for exactly two batch axes.
    # Leave other ranks as the original, semantically valid flattened bmm.
    if len(lhs_orig_shape) != 4 or len(rhs_orig_shape) != 4:
        return

    lhs_batch = lhs_orig_shape[:-2]
    rhs_batch = rhs_orig_shape[:-2]
    lhs_rows, lhs_contraction = lhs_orig_shape[-2:]
    rhs_contraction, rhs_columns = rhs_orig_shape[-2:]
    flat_batch = prod(lhs_batch)

    if not _shapes_statically_equal(lhs_batch, rhs_batch):
        return
    if not statically_known_true(sym_eq(lhs_contraction, rhs_contraction)):
        return
    if not _shapes_statically_equal(
        lhs_flat_shape, (flat_batch, lhs_rows, lhs_contraction)
    ):
        return
    if not _shapes_statically_equal(
        rhs_flat_shape, (flat_batch, rhs_contraction, rhs_columns)
    ):
        return
    if not _shapes_statically_equal(bmm_shape, (flat_batch, lhs_rows, rhs_columns)):
        return
    if not _shapes_statically_equal(output_shape, (*lhs_batch, lhs_rows, rhs_columns)):
        return

    # Replace the 3D bmm with a spyre.batched_matmul that accepts N-D inputs.
    # Using aten.bmm.default with >3D args would crash FakeTensorUpdater.
    with graph.inserting_before(node):
        matmul_node = graph.call_function(
            torch.ops.spyre.batched_matmul.default,
            args=(lhs_orig, rhs_orig),
        )
        matmul_node.meta["val"] = output_view.meta["val"]
        copy_fx_custom_meta(node, matmul_node)

    # Replace all uses of the output view with the new matmul
    output_view.replace_all_uses_with(matmul_node)
    node.replace_all_uses_with(matmul_node)
    graph.erase_node(output_view)
    graph.erase_node(node)

    # Clean up dead reshape nodes
    for reshape_node in (lhs_reshape, rhs_reshape):
        if not reshape_node.users:
            expand_node = reshape_node.args[0]
            graph.erase_node(reshape_node)
            # Also remove the expand if it's now unused
            if (
                isinstance(expand_node, torch.fx.Node)
                and expand_node.op == "call_function"
                and expand_node.target == aten.expand.default
                and not expand_node.users
            ):
                graph.erase_node(expand_node)


def decompose_addmm(graph: torch.fx.Graph) -> None:
    """Decompose ``aten.addmm.default`` into ``add(scaled_input, alpha*mm)``.

    Inductor's post-grad pattern matcher re-fuses ``add(input, mm(a, b))`` back
    into ``aten.addmm.default`` after AOTAutograd, defeating the upstream
    decomposition. With no Spyre lowering for ``addmm``, the op then falls
    back to ``extern_kernels.addmm`` which produces an ``ExternKernelOut``
    without a ``FixedTiledLayout`` and breaks subsequent Spyre passes.

    This pass undoes the re-fusion at FX time so the resulting ``mm``,
    ``mul`` and ``add`` nodes flow through the existing Spyre lowerings.
    Any ``alpha`` / ``beta`` scalars become ``aten.mul.Scalar`` nodes whose
    scalar constants are later materialized into ``spyre.constant`` tensors by
    the LoopLevel IR multi-ops pass (``split_multi_ops``).
    """
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target is not aten.addmm.default:
            continue
        input_node, mat1, mat2 = node.args[0], node.args[1], node.args[2]
        beta = node.kwargs.get("beta", 1)
        alpha = node.kwargs.get("alpha", 1)

        out_meta = node.meta.get("val", None)

        with graph.inserting_before(node):
            mm_node = graph.call_function(aten.mm.default, args=(mat1, mat2))
            if out_meta is not None:
                mm_node.meta["val"] = torch.empty_like(out_meta, device="meta")
            copy_fx_custom_meta(node, mm_node)

            scaled_mm = mm_node
            if alpha != 1:
                scaled_mm = graph.call_function(aten.mul.Scalar, args=(mm_node, alpha))
                if out_meta is not None:
                    scaled_mm.meta["val"] = torch.empty_like(out_meta, device="meta")
                copy_fx_custom_meta(node, scaled_mm)

            if beta == 0:
                replacement = scaled_mm
            else:
                scaled_input = input_node
                if beta != 1:
                    scaled_input = graph.call_function(
                        aten.mul.Scalar, args=(input_node, beta)
                    )
                    in_meta = (
                        input_node.meta.get("val", None)
                        if isinstance(input_node, torch.fx.Node)
                        else None
                    )
                    if in_meta is not None:
                        scaled_input.meta["val"] = torch.empty_like(
                            in_meta, device="meta"
                        )
                    copy_fx_custom_meta(node, scaled_input)

                replacement = graph.call_function(
                    aten.add.Tensor, args=(scaled_input, scaled_mm)
                )
                if out_meta is not None:
                    replacement.meta["val"] = torch.empty_like(out_meta, device="meta")
                copy_fx_custom_meta(node, replacement)

        node.replace_all_uses_with(replacement)
        graph.erase_node(node)

    graph.lint()


def strided_stick_slice_to_index_select(graph: torch.fx.Graph) -> None:
    """Rewrite ``x[..., start::step]`` (step > 1) on the stick dim as a gather.

    A stride inside a stick has no device coordinate ("Unexpected stick expression
    2*d2"). The slice is taken as a gather of the positions along a row dim instead:
    ``x`` is transposed to put the stick dim on a row, gathered there with an arange,
    and transposed back. A gather along the stick itself would need one stick per
    element, which the 256 MB per-core span limit caps at about 32k rows. Size-1
    dims are dropped first, so that one never becomes the transposed stick dim.

    Temporary: a kernel could read the slice in place, but this pays two copies of
    ``x`` and a gather instead. Drop it once the backend reads a scaled stick
    expression such as ``2*Mod(d1, 32)``, which ``_check_stick_expr_supported``
    rejects today; native support is tracked in #3454.
    """
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target is not aten.slice.Tensor:
            continue
        src, dim, start, _, step = (list(node.args) + [0, None, None, 1])[:5]
        src_val, out_val = src.meta.get("val"), node.meta.get("val")
        if (
            not isinstance(step, int)
            or step <= 1
            or not isinstance(src_val, torch.Tensor)
        ):
            continue
        dim %= src_val.dim()
        if dim != src_val.dim() - 1 or src_val.stride(dim) != 1:
            continue
        size, count = src_val.size(dim), out_val.size(dim)
        start = 0 if start is None else max(0, min(start + size * (start < 0), size))
        lead = [s for s in src_val.shape[:-1] if not statically_known_true(s == 1)]
        lead = lead or [1]
        nd = len(lead) + 1
        swap = [*range(nd - 2), nd - 1, nd - 2]

        def emit(target, args, val, kwargs=None):
            new = graph.call_function(target, args=args, kwargs=kwargs or {})
            new.meta["val"] = val
            copy_fx_custom_meta(node, new)
            return new

        def view(x, shape):
            return emit(aten.view.default, (x, shape), x.meta["val"].view(shape))

        def permute(x):
            return emit(aten.permute.default, (x, swap), x.meta["val"].permute(swap))

        def contiguous(x):
            val = torch.empty_like(x.meta["val"], device="meta").contiguous()
            return emit(
                aten.clone.default,
                (x,),
                val,
                {"memory_format": torch.contiguous_format},
            )

        with graph.inserting_before(node):
            # A view folds other dims into the stick's host dim (``[T, H*D]`` viewed
            # ``[T, H, D]``), which the transpose's restickify cannot pad; copy it out.
            cols = contiguous(permute(view(contiguous(src), [*lead, size])))
            # A node added after decompositions skips the arange decomposition, so
            # emit what it produces: the cached device ramp, scaled and shifted.
            ramp_val = torch.empty(count, dtype=torch.float32, device="meta")
            ramp = emit(
                torch.ops.spyre.arange.default,
                (count, torch.float32, src_val.device),
                ramp_val,
            )
            positions = emit(aten.mul.Tensor, (ramp, float(step)), ramp_val)
            if start != 0:
                positions = emit(aten.add.Tensor, (positions, float(start)), ramp_val)
            index = emit(
                torch.ops.prims.convert_element_type.default,
                (positions, torch.int64),
                torch.empty(count, dtype=torch.int64, device="meta"),
            )
            # index_select is already decomposed here; emit what it decomposes to.
            picked = emit(
                aten.index.Tensor,
                (cols, [None] * (nd - 2) + [index]),
                torch.empty(
                    [*lead[:-1], count, lead[-1]], dtype=src_val.dtype, device="meta"
                ),
            )
            gather = view(permute(picked), list(out_val.shape))
        node.replace_all_uses_with(gather)
        graph.erase_node(node)

    graph.lint()


def _reduced_dims(node: torch.fx.Node, ndim: int) -> tuple[int, ...]:
    """Axes (wrapped to non-negative) that the reduction ``node`` reduces.

    ``sum.default`` / ``mean.default`` / ``amax.default`` / ``amin.default``
    without a ``dim`` argument, or an empty ``dim`` list: every axis.
    Otherwise ``dim`` is an int or a list of ints, negative values wrapped.
    """
    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
    if dim is None or (isinstance(dim, (list, tuple)) and len(dim) == 0):
        return tuple(range(ndim))
    if not ndim:
        return ()
    if isinstance(dim, int):
        return (dim % ndim,)
    return tuple(d % ndim for d in dim)


def _keepdim(node: torch.fx.Node) -> bool:
    if node.target in (aten.sum.default, aten.mean.default):
        return False
    return bool(node.args[2] if len(node.args) > 2 else node.kwargs.get("keepdim"))


def _emit(graph: torch.fx.Graph, like: torch.fx.Node, target, *args, **kwargs):
    """Add ``target(*args, **kwargs)`` with ``meta["val"]`` and ``like``'s hints."""
    new = graph.call_function(target, args=args, kwargs=kwargs)
    vals = torch.fx.node.map_arg((args, kwargs), lambda n: n.meta["val"])
    new.meta["val"] = target(*vals[0], **vals[1])
    copy_fx_custom_meta(like, new)
    return new


def _rewrite_broadcast_reduction(
    graph: torch.fx.Graph,
    node: torch.fx.Node,
    src: torch.fx.Node,
    src_val: torch.Tensor,
    broadcast: tuple[int, ...],
) -> bool:
    """Reduce over the source of a broadcast instead of over its expansion.

    Along a stride-0 axis every element is the same value, so, with ``N`` the
    product of the sizes of the reduced stride-0 axes ``broadcast``:

    * ``sum``  = ``N`` * the sum over the remaining reduced axes;
    * ``mean``, ``amax``, ``amin`` = the same op over the remaining axes.

    The stride-0 axes are dropped with ``select`` (a view), the reduction runs
    over what is left, and a ``mul.Scalar`` by ``N`` is added for ``sum``.  No
    input-sized buffer is written or read again.  Returns False, leaving the
    graph unchanged, for anything it does not handle exactly; the caller then
    materializes the input instead.
    """
    if node.target not in (
        aten.sum.default,
        aten.sum.dim_IntList,
        aten.mean.default,
        aten.mean.dim,
        aten.amax.default,
        aten.amin.default,
    ):
        return False
    # A reduction that promotes or casts (integer sum, dtype=) is left alone.
    if not src_val.dtype.is_floating_point or node.kwargs.get("dtype") is not None:
        return False
    if any(not isinstance(src_val.shape[d], int) for d in broadcast):
        return False

    is_sum = node.target in (aten.sum.default, aten.sum.dim_IntList)
    reduced = _reduced_dims(node, src_val.dim())
    remaining = [d for d in reduced if d not in broadcast]
    scale = 1
    for d in broadcast:
        scale *= src_val.shape[d]
    # With nothing left to reduce, only a ``sum`` scaled by ``N > 1`` produces a
    # new value (the multiply); otherwise the result would be a view of the input.
    if not remaining and not (is_sum and scale != 1):
        return False
    keepdim = _keepdim(node)
    expected = node.meta.get("val")

    created: list[torch.fx.Node] = []
    try:
        with graph.inserting_before(node):
            x = src
            for d in sorted(broadcast, reverse=True):
                x = _emit(graph, node, aten.select.int, x, d, 0)
                created.append(x)
            if remaining:
                if node.target in (aten.sum.default, aten.mean.default):
                    y = _emit(graph, node, node.target, x)
                else:
                    dims = [d - sum(b < d for b in broadcast) for d in remaining]
                    y = _emit(graph, node, node.target, x, dims, keepdim)
                created.append(y)
            else:
                y = x
            if is_sum and scale != 1:
                y = _emit(graph, node, aten.mul.Scalar, y, scale)
                created.append(y)
            if keepdim:
                for d in sorted(broadcast):
                    y = _emit(graph, node, aten.unsqueeze.default, y, d)
                    created.append(y)
        ok = expected is None or (
            y.meta["val"].shape == expected.shape
            and y.meta["val"].dtype == expected.dtype
        )
    except Exception:
        ok = False
    if not ok:
        for n in reversed(created):
            graph.erase_node(n)
        return False

    node.replace_all_uses_with(y)
    graph.erase_node(node)
    return True


def materialize_expanded_reduction_inputs(graph: torch.fx.Graph) -> None:
    """Handle reductions whose *reduced* axis is a zero-stride broadcast.

    When a tensor has zero strides (from ``aten.expand`` or eager broadcast),
    Inductor fuses the virtual stride-0 view directly into the reduction loop
    without materializing it.  If a *reduced* axis is one of the stretched
    ones, the Spyre backend's reduction kernels fail with "None of the
    dimensions is mapped" (or, for some shapes, silently return the sum of the
    unstretched data), because the reduction needs a physical input buffer
    along that axis.  A zero stride on an axis that is *not* reduced is left
    alone: that axis is just an outer loop and compiles correctly.

    Every element along a stride-0 axis is the same value, so for ``sum``,
    ``mean``, ``amax`` and ``amin`` the reduction is rewritten to run over the
    source of the broadcast (see ``_rewrite_broadcast_reduction``), at the cost
    of one output-sized multiply for ``sum``.  Other reductions, and the
    cases that rewrite does not handle exactly, get a
    ``clone(memory_format=contiguous_format)`` in front of the reduction
    instead, which materializes the expanded tensor.  Two cases are handled:

    1. ``aten.expand -> reduction``: the expand node is the direct predecessor.
    2. Eager broadcast: ``expand`` was applied before graph capture so the
       graph sees a placeholder (or other node) with stride-0 strides.

    Temporary: remove once the backend can consume zero-stride reduced axes
    directly.

    This deliberately does not change ``iteration_space()`` / ``index_vars``
    (the fix suggested in #5219): with the rewrite or the clone in place that
    path never fires, and it only changes the error for ``var``/``std`` on
    expanded inputs.
    """
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target not in _REDUCTION_OPS:
            continue

        if not node.args:
            continue
        src = node.args[0]
        if not isinstance(src, torch.fx.Node):
            continue

        src_val = src.meta.get("val")
        if src_val is None or not isinstance(src_val, torch.Tensor):
            continue

        # Only a zero-stride (broadcast) *reduced* axis needs handling.
        strides = src_val.stride()
        reduced = _reduced_dims(node, src_val.dim())
        if not any(strides[d] == 0 for d in reduced):
            continue

        broadcast = tuple(d for d in reduced if strides[d] == 0)
        if _rewrite_broadcast_reduction(graph, node, src, src_val, broadcast):
            continue

        # Fallback: clone(contiguous_format) materializes the broadcast tensor.
        # copy_fx_custom_meta propagates Spyre hints from the node being cloned
        # (src), not from the reduction (node) which is not being replaced here.
        with graph.inserting_before(node):
            clone_node = graph.call_function(
                aten.clone.default,
                args=(src,),
                kwargs={"memory_format": torch.contiguous_format},
            )
            clone_node.meta["val"] = src_val.contiguous()
            copy_fx_custom_meta(src, clone_node)

        # Redirect the reduction's first argument to the cloned tensor.
        node.args = (clone_node,) + node.args[1:]

    graph.lint()
