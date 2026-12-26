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

import operator
from math import prod

import torch
from torch._inductor.virtualized import V
from torch.fx.experimental.symbolic_shapes import statically_known_true, sym_eq
from torch._inductor.pattern_matcher import (
    Arg,
    CallFunction,
    Match,
    PatternMatcherPass,
    register_graph_pattern,
)
from torch_spyre._C import get_elem_in_stick
from .logging_utils import get_inductor_logger
from .pass_utils import copy_fx_custom_meta
from .propagate_layouts import _implied_base_size

aten = torch.ops.aten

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


def _in_stick_offset(node: torch.fx.Node) -> int | None:
    """How far into a stick ``node``'s value starts, if it starts inside one.

    Read from the value's own strides and storage offset, so it covers any slice
    or ``split`` chunk of the last dim (``x[..., 65:]``), however it was taken.
    In the row-major device layout each row starts on a stick, so the offset
    within a row decides where the stick starts.  ``None`` for an offset that is
    a whole number of sticks, for a value whose last dim is not dense, for a
    one-element-wide one, and for a view of a graph input at an offset that is
    not a sub-region of wider rows.
    """
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor) or val.dim() == 0:
        return None
    root = _view_root(node)
    root_val = root.meta.get("val")
    if root.op == "placeholder" and (
        not isinstance(root_val, torch.Tensor)
        or (
            root_val.storage_offset() != 0
            and _propagated_base_size(root, root_val) is None
        )
    ):
        # A graph input that is itself at an offset is laid out as the rows its
        # strides step over (_implied_base_size, #6772), and its clone reads the
        # right elements.  One that layout propagation will not lay out that way
        # is left alone: how its clone would read it is not known.
        return None
    sizes, strides = list(val.shape), list(val.stride())
    offset = val.storage_offset()
    if not all(isinstance(v, int) for v in (*sizes, *strides, offset)):
        return None
    if strides[-1] != 1 or sizes[-1] <= 1:
        # TODO(#6435): a one-element-wide chunk's clone asserts in the padding
        # pass, so cloning it would replace this error with that one.
        return None
    rows = [st for sz, st in zip(sizes[:-1], strides[:-1]) if sz > 1 and st > 0]
    if rows:
        offset %= min(rows)
    return offset % get_elem_in_stick(val.dtype) or None


def _propagated_base_size(
    placeholder: torch.fx.Node, val: torch.Tensor
) -> list[int] | None:
    """``_implied_base_size`` of a graph input, as layout propagation computes it.

    Propagation checks the real input's device layout too: an input whose strides
    step over wider rows (``[4, 65]``, stride ``[260, 1]``, a chunk whose rows
    skip) keeps its own size when its device layout has no stride of that row.
    The strides alone would take it for a sub-region of ``[4, 260]`` rows, and a
    clone would then read the wrong elements.  So the same real input and layout
    are used here, matched to the placeholder by position as propagation does.
    ``None`` when the input cannot be matched.  Outside a compile (a host-only
    check of the pass) there is no real input, and only the strides are checked.
    """
    try:
        real_inputs = V.get_real_inputs()
    except RuntimeError:
        real_inputs = None
    if not isinstance(real_inputs, (list, tuple)):
        return _implied_base_size(val, None)
    placeholders = [n for n in placeholder.graph.nodes if n.op == "placeholder"]
    if len(placeholders) != len(real_inputs):
        return None
    real = real_inputs[placeholders.index(placeholder)]
    if not isinstance(real, torch.Tensor):
        return None
    return _implied_base_size(real, real.device_tensor_layout())


_VIEW_OPS = (
    aten.slice.Tensor,
    aten.split.Tensor,
    aten.split_with_sizes.default,
    aten.unsqueeze.default,
    aten.squeeze.dim,
    aten.view.default,
    aten.reshape.default,
    aten._unsafe_view.default,
    aten.permute.default,
    aten.expand.default,
)


def _view_root(node: torch.fx.Node) -> torch.fx.Node:
    """The node whose storage ``node`` views: follows views and split chunks."""
    while node.op == "call_function":
        if node.target is operator.getitem:
            node = node.args[0]
        elif node.target in _VIEW_OPS:
            node = node.args[0]
        else:
            break
    return node


def _is_pointwise(node: torch.fx.Node) -> bool:
    return node.op == "call_function" and torch.Tag.pointwise in getattr(
        node.target, "tags", ()
    )


def clone_in_stick_views_into_cat(graph: torch.fx.Graph) -> None:
    """Copy a view that starts inside a stick before a ``cat`` writes it.

    ``torch.stack([c * 1.0 for c in x.split(65, -1)])`` writes each chunk into a
    slice of the stack buffer, whose layout fixes the writer's output stick.  The
    second chunk's stick starts one element into a stick (``Mod(d1, 64) + 1``), and
    removing that offset takes two restickifies, onto a non-stick dim and back; an
    edge in the restickify planner carries one, so it reports "no mechanism to
    resolve stick incompatibility" (#5216).  ``clone`` is the op whose layout rule
    takes that route (``_clone_layout``, case 2), so the view is cloned where it
    is read and the writer then copies an offset-free tensor.

    The view is any value that starts inside a stick (``_in_stick_offset``): a
    slice or chunk taken in this graph, or a graph input that already starts
    inside a stick (a chunk computed by an earlier graph), which layout
    propagation lays out as the rows its strides step over (#6772).  Only views that
    reach a ``cat`` or ``stack`` input through pointwise ops and ``unsqueeze`` are
    cloned, and only when the ``cat`` is not on the input's last dim: a cat along
    the stick dim puts the chunk back at the same in-stick offset and needs no
    copy.  A chunk one element wide is left alone (#6435).

    Temporary: this pays two restickifies of the view.  Drop it once the planner
    can remove an in-stick offset on an edge whose output layout is fixed, which
    is tracked in #7079.
    """
    path_users: dict[torch.fx.Node, list[torch.fx.Node]] = {}
    for node in graph.nodes:
        if node.op != "call_function" or node.target not in (
            aten.cat.default,
            aten.stack.default,
        ):
            continue
        inputs = node.args[0]
        dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
        first = inputs[0].meta.get("val") if inputs else None
        if not isinstance(first, torch.Tensor):
            continue
        rank = first.dim() + (node.target is aten.stack.default)
        if dim % rank >= first.dim() - (node.target is aten.cat.default):
            continue  # Along the stick dim: no offset to remove.
        stack = [(inp, node) for inp in inputs if isinstance(inp, torch.fx.Node)]
        # A view can be read along several paths (``stack([t, t * 2.0])`` reads
        # ``t`` directly and through the multiply), so every user that reaches
        # it is recorded; only the walk through an op is done once.
        seen: set[torch.fx.Node] = set()
        while stack:
            cur, user = stack.pop()
            if _is_pointwise(cur) or cur.target is aten.unsqueeze.default:
                if cur not in seen:
                    seen.add(cur)
                    stack.extend(
                        (a, cur) for a in cur.all_input_nodes if "val" in a.meta
                    )
            elif _in_stick_offset(cur) is not None:
                path_users.setdefault(cur, [])
                if user not in path_users[cur]:
                    path_users[cur].append(user)

    order = {n: i for i, n in enumerate(graph.nodes)}
    for view, users in path_users.items():
        val = view.meta["val"]
        # One clone, placed before the first user on a path to a cat, serves
        # every such user; other users of the view keep reading the view.
        with graph.inserting_before(min(users, key=order.__getitem__)):
            copy = graph.call_function(
                aten.clone.default,
                (view,),
                {"memory_format": torch.contiguous_format},
            )
        copy.meta["val"] = torch.empty_like(val, device="meta").contiguous()
        copy_fx_custom_meta(view, copy)
        for user in users:
            user.replace_input_with(view, copy)
        logger.debug(
            "clone_in_stick_views_into_cat: %s starts %d elements into a stick; "
            "cloned for %s",
            view.name,
            _in_stick_offset(view),
            [u.name for u in users],
        )

    graph.lint()
