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


import operator
import logging
import math
import sys
import threading
from contextlib import contextmanager
from typing import Any, Callable, Union
from warnings import warn

import sympy
import torch
import torch._inductor.ir as ir
import torch._inductor.lowering as lowering
from torch._inductor.ir import Pointwise, Reduction, StorageBox
from torch._inductor.codegen.common import BackendFeature
from torch._inductor.virtualized import V, ops
from torch.utils._ordered_set import OrderedSet

import torch_spyre._inductor.customops  # noqa: F401
from torch_spyre._C import get_elem_in_stick
from torch_spyre.ops.fallbacks import fallback_ops

from . import config
from .constants import (
    ABSMAX_OP,
    AVGPOOL2D_OP,
    BATCH_MATMUL_FP8_OP,
    BATCH_MATMUL_OP,
    CONV2D_FWD_OP,
    COPY_BACK_CANDIDATE_ATTR,
    COUNT_NON_ZERO_DIV_CEIL_OP,
    COUNT_NON_ZERO_ROUND_UP_OP,
    DEPTHWISE_CONV2D_OP,
    FP16_COUNT_NON_ZERO_MAX_CONSTANT,
    FP16_COUNT_NON_ZERO_MAX_REDUCED,
    FP16_MIN,
    MAXPOOL2D_OP,
    NON_ZERO_POS_TO_IDX_MAX_LEN,
    NON_ZERO_POS_TO_IDX_MAX_LEN_FP32,
    DEVICE_NAME,
    DLFLOAT16_MAX,
    FP8_E4M3FN_MAX,
    QUANTSCALEPERTOKENFP8_CLIP_MAX,
    QUANTSCALEPERTOKENFP8_CLIP_MIN,
    QUANTSCALEPERTOKENFP8_OP,
    check_bit_view,
)
from .errors import Unsupported
from .ir import (
    AllGatherKernel,
    AllReduceKernel,
    AllToAllKernel,
    BroadcastKernel,
    FixedTiledLayout,
    SpyreConstantFallback,
    SpyreEmptyFallback,
    ReduceScatterKernel,
    SpyreArangeFallback,
    SpyreReduction,
    WaitKernel,
    copy_back_view,
    get_copy_back_producer,
)
from .logging_utils import get_inductor_logger

from torch._prims_common import (
    ELEMENTWISE_TYPE_PROMOTION_KIND,
    elementwise_dtypes,
)

logger = get_inductor_logger("lowering")

# A module-level lock + nesting counter to make the CM reentrant/thread-safe
_lowerings_lock = threading.RLock()
_lowerings_nesting = 0

# The specific spyre lowerings will be registered into this dictionary
# and merged with the in-tree lowerings when needed
spyre_lowerings: dict[Union[Callable[..., Any], str], Callable[..., Any]] = {}


def register_spyre_lowering(
    op,
    name=None,
    broadcast=False,
    type_promotion_kind=lowering.ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
    override_return_dtype=None,
    convert_input_to_bool=False,
    lowering_dict=spyre_lowerings,
):
    name = name or op.__name__

    ensure_default_handler(name)

    lowering.register_op_dtype_propagation_rules(
        name=name,
        type_promotion_kind=type_promotion_kind,
        override_return_dtype=override_return_dtype,
    )
    return lowering.register_lowering(
        op,
        broadcast=broadcast,
        type_promotion_kind=type_promotion_kind,
        convert_input_to_bool=convert_input_to_bool,
        lowering_dict=lowering_dict,
    )


# Implicit fallback to an eager op does not become effective when lowering of
# the op is registered by default. Here, we unregister ops that are falling back
# to eager ops
# Note: If an op has a decomposition defined, a lowering is not registered
def unregister_lowerings(fallback_ops, lowering_dict, allow_missing=False):
    saved_overloads = {}
    # Pass 1: Pre-check for exception safety (Fail-fast)
    if not allow_missing:
        missing = [
            overload
            for op in fallback_ops
            for overload in lowering.get_overloads(op)
            if overload not in lowering_dict
        ]
        if missing:
            raise RuntimeError(f"Cannot unregister. Missing lowerings for: {missing}")

    # Pass 2: Safely remove and store
    for op in fallback_ops:
        saved_overloads[op] = {}
        for overload in lowering.get_overloads(op):
            if overload in lowering_dict:
                # .pop() grabs the function and
                # deletes the key in one atomic step
                # if all overloads are unique then the op
                # key is not needed here.
                saved_overloads[op][overload] = lowering_dict.pop(overload)
    return saved_overloads


def restore_lowerings(saved_overloads, lowering_dict):
    for _, op_stored_overloads in saved_overloads.items():
        for overload, func in op_stored_overloads.items():
            lowering_dict[overload] = func


def register_fallback_over_decomp(fallback_ops):
    """Register explicit fallback lowerings for fallback ops that also carry an
    in-tree Inductor decomposition, returning the overloads newly added.

    PT 2.12 added core-aten decompositions for several ops Spyre falls back to
    (arange, tril, triu, isin, index_copy.out, ...). When such an op has no
    registered lowering, Inductor's graph lowering auto-invokes
    ``make_fallback(op)`` *without* ``override_decomp``, which asserts
    ``both a fallback and a decomp for same op``. Pre-registering the fallback
    with ``override_decomp=True`` installs a lowering so that auto-path — and
    its assertion — is never reached.

    An overload is eligible if it appears in either ``lowering.decompositions``
    (the Spyre+Inductor merged table) *or* ``torch._decomp.get_decompositions``
    (the raw upstream table that ``make_fallback``'s CI guard checks directly).
    Checking both tables closes the gap where an overload is present in the
    global post-autograd table (e.g. via ``_refs`` registrations) but absent
    from Inductor's decomposition table — which is what caused the CI guard to
    fire for ``cumsum`` after Spyre unregistered its lowering.
    """
    added = []
    for op in fallback_ops:
        for overload in lowering.get_overloads(op):
            if (
                overload in lowering.decompositions
                or bool(torch._decomp.get_decompositions([overload]))
            ) and overload not in lowering.lowerings:
                lowering.make_fallback(overload, override_decomp=True)
                added.append(overload)
    return added


# Note: aten.clamp decomposes upstream into clamp_min + clamp_max,
# so only clamp_min and clamp_max reach lowering.


# Context manager that enables spyre specific lowerings in addition to PyTorch in-tree lowerings
@contextmanager
def enable_spyre_lowerings():
    """
    CM that enables Spyre lowerings:
      - Temporarily redirect relevant aten ops → Spyre lowering
      - Restore original aten lowerings on exit

    This CM is reentrant and safe under nested usage.
    """
    global _lowerings_nesting
    with _lowerings_lock:
        first_enter = (_lowerings_nesting == 0)  # fmt: skip
        _lowerings_nesting += 1

        if first_enter:
            enable_spyre_lowerings._removed_fallbacks = {}
            enable_spyre_lowerings._removed_fallbacks = unregister_lowerings(
                fallback_ops, lowering.lowerings, allow_missing=True
            )
            # Install explicit fallbacks for ops that also have an in-tree
            # decomposition (PT 2.12), so Inductor never hits the asserting
            # auto-``make_fallback`` path for them.
            enable_spyre_lowerings._added_fallbacks = register_fallback_over_decomp(
                fallback_ops
            )
            saved_intree_lowerings = {}
            for spyre_lowering_op, spyre_lowering_impl in spyre_lowerings.items():
                if spyre_lowering_op in lowering.lowerings:
                    saved_intree_lowerings[spyre_lowering_op] = lowering.lowerings[
                        spyre_lowering_op
                    ]
                lowering.lowerings[spyre_lowering_op] = spyre_lowering_impl

            # Collect overload handles
            clamp_min_ov = getattr(torch.ops.aten.clamp_min, "default", None)
            clamp_max_ov = getattr(torch.ops.aten.clamp_max, "default", None)

            # Save originals and patch — keep references in function attribute
            saved = {}

            # Capture stock Inductor lowerings before overwriting them, so the
            # last exit can restore them.
            all_clamp_ovs = [
                ov for ov in [clamp_min_ov, clamp_max_ov] if ov is not None
            ]
            for ov in all_clamp_ovs:
                saved[ov] = lowering.lowerings.get(ov)

            def _spyre_clamp_min(x, min):
                return lower_clamp(x, min=min, max=None)

            def _spyre_clamp_max(x, max):
                return lower_clamp(x, min=None, max=max)

            if clamp_min_ov is not None:
                lowering.lowerings[clamp_min_ov] = _spyre_clamp_min
            if clamp_max_ov is not None:
                lowering.lowerings[clamp_max_ov] = _spyre_clamp_max

            # Attach to the function so we can restore on last exit
            enable_spyre_lowerings._saved_aten_lowerings = saved
            enable_spyre_lowerings._saved_lowerings = saved_intree_lowerings

        try:
            yield
        finally:
            _lowerings_nesting -= 1
            last_exit = (_lowerings_nesting == 0)  # fmt: skip
            if last_exit:
                # Restore on final exit
                saved = getattr(enable_spyre_lowerings, "_saved_aten_lowerings", {})
                for ov, prev in saved.items():
                    if prev is None:
                        lowering.lowerings.pop(ov, None)
                    else:
                        lowering.lowerings[ov] = prev
                # Clean up
                enable_spyre_lowerings._saved_aten_lowerings = {}
                # Reset the saved in-tree lowerings if needed
                saved_intree_lowerings = getattr(
                    enable_spyre_lowerings, "_saved_lowerings", {}
                )
                for spyre_lowering_op, spyre_lowering_impl in spyre_lowerings.items():
                    if spyre_lowering_op in saved_intree_lowerings:
                        lowering.lowerings[spyre_lowering_op] = saved_intree_lowerings[
                            spyre_lowering_op
                        ]
                    else:
                        lowering.lowerings.pop(spyre_lowering_op, None)
                # Remove the fallback lowerings we added for decomp-carrying
                # ops before restoring the originally-removed ones.
                for overload in getattr(enable_spyre_lowerings, "_added_fallbacks", []):
                    lowering.lowerings.pop(overload, None)
                    lowering.fallbacks.discard(overload)
                enable_spyre_lowerings._added_fallbacks = []
                restore_lowerings(
                    enable_spyre_lowerings._removed_fallbacks, lowering.lowerings
                )

                # Clean up
                enable_spyre_lowerings._saved_lowerings = {}
                enable_spyre_lowerings._removed_fallbacks = {}


def ensure_default_handler(op_name):
    """
    Install a default handler for a custom operator in DefaultHandler.

    DefaultHandler defines handlers for built‑in operators but does not
    automatically create one for custom ops, which leads to warnings like:

      UserWarning: undefined OpHandler.<op_name>, please add missing op schema

    This helper registers a fallback handler to suppress that warning.

    Ref: https://github.com/pytorch/pytorch/blob/v2.9.1/torch/_inductor/ops_handler.py#L745

    TODO: Remove once the handler registration issue is resolved.
    """

    cls = torch._inductor.ops_handler.DefaultHandler
    if op_name not in cls.__dict__:
        method = cls._call_default(op_name)
        setattr(cls, op_name, method)


def eager_fallback(op, *args, **kwargs):
    handler = lowering.fallback_handler(op, add_to_fallback_set=False)
    return handler(*args, **kwargs)


def _ensure_synthetic_origin(result, target, args: tuple) -> None:
    """Give a lowering result a synthetic ``target`` origin FX node, so Spyre
    layout passes (which key off ``op.data.origins[].target``) recognize it even
    when the lowering was called directly, without an FX node of its own. No-op
    if a ``target`` origin already exists. The node is registered in the graph
    env, so split_multi_ops can resolve the buffer by name when a fused body
    downstream loads it.
    """

    def _realized_buffer(node):
        while not isinstance(node, StorageBox):
            node = node.data
        return node.data

    origins = getattr(_realized_buffer(result), "origins", None)
    if origins and any(o.target == target for o in origins):
        return

    fx_graph = V.graph.graph
    first_compute_node = next(n for n in fx_graph.nodes if n.op != "placeholder")
    with fx_graph.inserting_before(first_compute_node):
        fx_node = fx_graph.create_node("call_function", target, args)

    # Realize so the origin lands on a stable ComputedBuffer, not a Pointwise.
    result.realize()
    buf = _realized_buffer(result)
    # buf.data is a frozen Loops; override its origins via object.__setattr__.
    object.__setattr__(buf.data, "origins", OrderedSet([fx_node]))
    buf.origins = OrderedSet([fx_node])

    # Passes that read the node expect what an FX-lowered node carries: an
    # example value and an env entry.
    with V.fake_mode:
        fx_node.meta["val"] = ir.ir_node_to_tensor(result)
    V.graph.env[fx_node] = result


def _spyre_pointwise(op, *inputs, consts=(), dtype=None):
    """A pointwise ``spyre::`` op over broadcast ``inputs``, with constant args.

    The result has ``dtype``, or the first input's dtype when it is None.
    """
    fn = lowering.ops_wrapper(op.__name__)
    inputs = lowering.broadcast_tensors(*inputs)
    loaders = [x.make_loader() for x in inputs]

    def inner_fn(index):
        return fn(*(load(index) for load in loaders), *consts)

    pw = Pointwise.create(
        device=inputs[0].get_device(),
        dtype=dtype or inputs[0].get_dtype(),
        inner_fn=inner_fn,
        ranges=inputs[0].get_size(),
        origin_node=inputs[0].get_origin_node(),
        traceback=inputs[0].get_traceback(),
    )
    pw.realize()
    return pw


# type_promotion_kind=None: the default promotion casts both operands to their
# common dtype before the lowering runs, and promote(float16, float8_e4m3fn) is
# float8_e4m3fn, so an fp16 operand would be silently cast to FP8 and the FP8
# operand check below would never see it (#6203).
@register_spyre_lowering(torch.ops.spyre.scaled_mm.default, type_promotion_kind=None)
def lower_scaled_mm(
    mat1,
    mat2,
    out_dtype=None,
):
    mat1_loader = mat1.make_loader()
    mat2_loader = mat2.make_loader()

    mat1_size = mat1.get_size()
    mat2_size = mat2.get_size()

    mat1_dtype = mat1.get_dtype()
    mat2_dtype = mat2.get_dtype()

    if mat1_dtype not in [torch.float8_e4m3fn]:
        raise ValueError(f"Expected FP8 input for mat1, got {mat1_dtype}")
    if mat2_dtype not in [torch.float8_e4m3fn]:
        raise ValueError(f"Expected FP8 input for mat2, got {mat2_dtype}")

    output_dtype = out_dtype if out_dtype is not None else torch.float16
    reduction_numel = mat1_size[-1]

    # [M, K] × [K, N] → [M, N]. Batched operands go through lower_bmm_fp8.
    if len(mat1_size) != 2 or len(mat2_size) != 2:
        raise Unsupported(
            f"_scaled_mm with shapes {mat1_size} and {mat2_size} not supported"
        )

    ranges = [mat1_size[0], mat2_size[1]]

    def inner_fn(index, reduction_index):
        i0, i1 = index
        (r0,) = reduction_index
        return (mat1_loader([i0, r0]), mat2_loader([r0, i1]))

    result = Reduction.create(
        reduction_type=BATCH_MATMUL_FP8_OP,
        input_node=[mat1, mat2],
        device=mat1.get_device(),
        dst_dtype=output_dtype,
        src_dtype=mat1_dtype,
        inner_fn=inner_fn,
        ranges=ranges,
        reduction_ranges=[reduction_numel],
    )

    result.realize()

    if logger.isEnabledFor(logging.DEBUG):
        result_buf = V.graph.get_buffer(result.get_name())
        logger.debug(
            f"scaled_mm: mat1{[int(s) for s in mat1_size]} @ mat2{[int(s) for s in mat2_size]} "
            f"-> {[int(s) for s in result_buf.get_size()]}, "
            f"mat1_dtype={mat1_dtype}, mat2_dtype={mat2_dtype}, out_dtype={output_dtype}"
        )

    return result


# type_promotion_kind=None: see lower_scaled_mm (#6203).
@register_spyre_lowering(torch.ops.spyre.bmm_fp8.default, type_promotion_kind=None)
def lower_bmm_fp8(
    mat1,
    mat2,
    out_dtype=None,
):
    # FP8 batched matmul: the FP8 dtype checks and BATCH_MATMUL_FP8_OP reduction
    # of lower_scaled_mm, with the per-batch-dim indexing of lower_bmm.
    mat1_loader = mat1.make_loader()
    mat2_loader = mat2.make_loader()

    mat1_size = mat1.get_size()
    mat2_size = mat2.get_size()
    mat1_ndim = len(mat1_size)
    mat2_ndim = len(mat2_size)

    mat1_dtype = mat1.get_dtype()
    mat2_dtype = mat2.get_dtype()

    if mat1_dtype not in [torch.float8_e4m3fn]:
        raise ValueError(f"Expected FP8 input for mat1, got {mat1_dtype}")
    if mat2_dtype not in [torch.float8_e4m3fn]:
        raise ValueError(f"Expected FP8 input for mat2, got {mat2_dtype}")

    # [B, M, K] × [B, K, N] → [B, M, N]  and
    # [B, H, M, K] × [B, H, K, N] → [B, H, M, N], with identical batch dims and
    # a matching contraction dim. Size-1 batch broadcasting is not supported.
    # [B, M, K] × [K, N] → [B, M, N] shares one mat2 across the batch.
    shared_mat2 = mat1_ndim == 3 and mat2_ndim == 2
    mat1_batch = [] if shared_mat2 else list(mat1_size[:-2])
    if not (shared_mat2 or (mat1_ndim == mat2_ndim and mat1_ndim in (3, 4))) or any(
        sympy.simplify(d1 - d2) != 0
        for d1, d2 in zip(
            [*mat1_batch, mat1_size[-1]], [*mat2_size[:-2], mat2_size[-2]]
        )
    ):
        raise Unsupported(
            f"bmm_fp8 with shapes {mat1_size} and {mat2_size} not supported"
        )

    output_dtype = out_dtype if out_dtype is not None else torch.float16
    reduction_numel = mat1_size[-1]  # K
    ranges = [*mat1_size[:-2], mat1_size[-2], mat2_size[-1]]

    def inner_fn(index, reduction_index):
        # Each batch dim keeps its own iteration symbol in both loaders.
        # Recovering b and h from a fused batch index via // and % would put one
        # symbol in two device coordinates, which garbles the dim-order scan in
        # superdsc._get_device_dim_order. A shared mat2 has no batch dim to index.
        *batch_index, row, column = index
        (contraction,) = reduction_index
        mat2_batch_index = [] if shared_mat2 else batch_index
        return (
            mat1_loader([*batch_index, row, contraction]),
            mat2_loader([*mat2_batch_index, contraction, column]),
        )

    result = Reduction.create(
        reduction_type=BATCH_MATMUL_FP8_OP,
        input_node=[mat1, mat2],
        device=mat1.get_device(),
        dst_dtype=output_dtype,
        src_dtype=mat1_dtype,
        inner_fn=inner_fn,
        ranges=ranges,
        reduction_ranges=[reduction_numel],
    )

    result.realize()

    if logger.isEnabledFor(logging.DEBUG):
        result_buf = V.graph.get_buffer(result.get_name())
        logger.debug(
            f"bmm_fp8: mat1{[int(s) for s in mat1_size]} @ "
            f"mat2{[int(s) for s in mat2_size]} "
            f"-> {[int(s) for s in result_buf.get_size()]}, "
            f"mat1_dtype={mat1_dtype}, mat2_dtype={mat2_dtype}, "
            f"out_dtype={output_dtype}"
        )

    return result


@register_spyre_lowering(torch.ops.aten.mm.default)
def lower_mm(x, y):
    x_loader = x.make_loader()
    y_loader = y.make_loader()

    x_size = x.get_size()
    y_size = y.get_size()
    x_ndim = len(x_size)
    y_ndim = len(y_size)

    reduction_numel = x_size[-1]  # K

    # Handle 3D input with 2D weight (batched matmul)
    if x_ndim == 3 and y_ndim == 2:
        ranges = [x_size[0], x_size[1], y_size[1]]  # [B, M, N]

        def inner_fn(index, reduction_index):
            i0, i1, i2 = index  # batch, row, col
            (r0,) = reduction_index
            return (x_loader([i0, i1, r0]), y_loader([r0, i2]))
    elif x_ndim == 2 and y_ndim == 2:
        ranges = [x_size[0], y_size[1]]

        def inner_fn(index, reduction_index):
            i0, i1 = index
            (r0,) = reduction_index
            return (x_loader([i0, r0]), y_loader([r0, i1]))
    else:
        raise ValueError(
            f"Unsupported tensor dimensions for mm: x.shape={x_size}, y.shape={y_size}. "
            f"Expected (2D, 2D) or (3D, 2D), got ({x_ndim}D, {y_ndim}D)"
        )

    if reduction_numel == 1:
        # Reduction degenerates to a pointwise mul
        result = lowering.mul(x, y)
    else:
        result = Reduction.create(
            reduction_type=BATCH_MATMUL_OP,
            input_node=[x, y],
            device=x.get_device(),
            dst_dtype=x.get_dtype(),
            src_dtype=x.get_dtype(),
            inner_fn=inner_fn,
            ranges=ranges,
            reduction_ranges=[reduction_numel],
        )

    result.realize()

    if logger.isEnabledFor(logging.DEBUG):
        result_buf = V.graph.get_buffer(result.get_name())
        logger.debug(
            f"mm: x{list(x_size)} @ y{list(y_size)} -> {list(result_buf.get_size())}, "
            f"out_layout={result_buf.get_layout()}"
        )

    return result


@register_spyre_lowering(torch.ops.spyre.batched_matmul.default)
@register_spyre_lowering(torch.ops.aten.bmm.default)
def lower_bmm(x, y):
    x_loader = x.make_loader()
    y_loader = y.make_loader()

    x_size = x.get_size()
    y_size = y.get_size()
    x_ndim = len(x_size)
    y_ndim = len(y_size)

    reduction_numel = x_size[-1]  # K

    if x_ndim < 2 or y_ndim < 2:
        raise Unsupported(f"BMM with input shapes {x.get_size()} and {y.get_size()}")

    if sympy.simplify(x_size[-1] - y_size[-2]) != 0:
        raise Unsupported(f"BMM with input shapes {x.get_size()} and {y.get_size()}")

    x_batch = list(x_size[:-2])
    y_batch = list(y_size[:-2])
    batch_rank = max(len(x_batch), len(y_batch))
    x_batch = [sympy.Integer(1)] * (batch_rank - len(x_batch)) + x_batch
    y_batch = [sympy.Integer(1)] * (batch_rank - len(y_batch)) + y_batch
    batch_ranges = []
    x_broadcast = []
    y_broadcast = []
    for x_dim, y_dim in zip(x_batch, y_batch):
        if sympy.simplify(x_dim - y_dim) == 0:
            batch_ranges.append(x_dim)
            x_broadcast.append(False)
            y_broadcast.append(False)
        elif sympy.simplify(x_dim - 1) == 0:
            batch_ranges.append(y_dim)
            x_broadcast.append(True)
            y_broadcast.append(False)
        elif sympy.simplify(y_dim - 1) == 0:
            batch_ranges.append(x_dim)
            x_broadcast.append(False)
            y_broadcast.append(True)
        else:
            raise Unsupported(
                f"BMM with incompatible batch shapes {x.get_size()} and {y.get_size()}"
            )

    ranges = [*batch_ranges, x_size[-2], y_size[-1]]
    x_leading_pad = batch_rank - (x_ndim - 2)
    y_leading_pad = batch_rank - (y_ndim - 2)

    def inner_fn(index, reduction_index):
        *batch_index, row, column = index
        (contraction,) = reduction_index
        x_indices = [
            sympy.Integer(0) if is_broadcast else batch_index[dim]
            for dim, is_broadcast in enumerate(x_broadcast)
        ][x_leading_pad:]
        y_indices = [
            sympy.Integer(0) if is_broadcast else batch_index[dim]
            for dim, is_broadcast in enumerate(y_broadcast)
        ][y_leading_pad:]
        return (
            x_loader([*x_indices, row, contraction]),
            y_loader([*y_indices, contraction, column]),
        )

    if reduction_numel == 1:
        # Reduction degenerates to a pointwise mul
        result = lowering.mul(x, y)
    else:
        result = Reduction.create(
            reduction_type=BATCH_MATMUL_OP,
            input_node=[x, y],
            device=x.get_device(),
            dst_dtype=x.get_dtype(),
            src_dtype=x.get_dtype(),
            inner_fn=inner_fn,
            ranges=ranges,
            reduction_ranges=[reduction_numel],
        )

    result.realize()

    if logger.isEnabledFor(logging.DEBUG):
        result_buf = V.graph.get_buffer(result.get_name())
        logger.debug(
            f"bmm: x{list(x_size)} @ y{list(y_size)} -> {list(result_buf.get_size())}"
        )

    return result


@register_spyre_lowering(torch.ops.spyre.conv2d.default)
def lower_depthwise_conv2d(x, w, stride, padding, dilation, groups):
    x = V.graph.get_buffer(x.realize())
    w = V.graph.get_buffer(w.realize())
    x_loader = x.make_loader()
    w_loader = w.make_loader()

    # Input / weight shapes. A depthwise conv1d arrives here at rank 3
    # ((N, C, L) activation, (C_out, G, K) weight) and is handled natively
    # rather than being reshaped to rank 4 by the decomposition.
    # Reshape doesn't work as V.graph.get_buffer resolves to the underlying
    # buffer with get_size() returning 3 entries only.
    #
    # Keeping the op at rank 3 enables using the input tensor's activation
    # and stick dim as pinned.
    #
    x_size = x.get_size()
    w_size = w.get_size()
    is_conv1d = len(x_size) == 3

    if is_conv1d:
        if len(w_size) != 3:
            raise Unsupported(
                f"depthwise conv1d: expected a 3D weight for a 3D activation, "
                f"got activation {list(x_size)} and weight {list(w_size)}"
            )
        if len(stride) != 1 or len(padding) != 1 or len(dilation) != 1:
            raise Unsupported(
                f"depthwise conv1d: expected 1-element stride/padding/dilation, "
                f"got stride={stride}, padding={padding}, dilation={dilation}"
            )
        N, C_in, W_in = x_size
        C_out, G, K_w = w_size
        # Degenerate height: a single row, a single tap, no padding, unit stride.
        H_in, K_h = 1, 1
        stride = [1, stride[0]]
        padding = [0, padding[0]]
        dilation = [1, dilation[0]]
    elif len(x_size) == 4:
        if len(w_size) != 4:
            raise Unsupported(
                f"depthwise conv2d: expected a 4D weight for a 4D activation, "
                f"got activation {list(x_size)} and weight {list(w_size)}"
            )
        N, C_in, H_in, W_in = x_size
        C_out, G, K_h, K_w = w_size
    else:
        raise Unsupported(
            f"depthwise conv: expected a 3D or 4D activation, got {list(x_size)}"
        )

    H_in_padded = H_in + 2 * padding[0]
    W_in_padded = W_in + 2 * padding[1]

    if C_out != C_in or C_in != groups:
        raise Unsupported(
            f"Input and output channels and groups should all be equal for depthwiseconv2d: {C_in}, {C_out}, {groups}"
        )

    # Non-zero padding is NOT materialized: the input stays unpadded in HBM and
    # the backend fills the LX pad lanes on chip (codegen emits "padded_nozeropad"
    # plus the paddingSizes_ window entries, exactly as for a padded pool). The
    # DSC handles the symbolic start address of a core slice that starts after
    # the front pad (addConstOffsetToStartAddr in deeptools).

    if tuple(dilation) != (1, 1):
        raise Unsupported(
            f"Depthwise conv2d currently only supports dilation=1; got dilation={dilation}. "
            "Support for dilation > 1 requires backend changes."
        )

    # Output spatial sizes
    H_out = (H_in + 2 * padding[0] - K_h) // stride[0] + 1
    W_out = (W_in + 2 * padding[1] - K_w) // stride[1] + 1

    def inner_fn(index, reduction_index):
        # At rank 3 there is no height axis to index, and the reduction carries
        # only the kernel width.
        if is_conv1d:
            n, c, wo = index
            kw = reduction_index[0]
            g = reduction_index[1] if len(reduction_index) > 1 else 0
            x_val = x_loader([n, c, wo])
            w_val = w_loader([c, g, kw])
            return (x_val, w_val)

        # Output indices
        n, c, ho, wo = index
        # Reduction indices: may be [kh, kw] or [kh, kw, g] depending on whether G is 1
        kh = reduction_index[0]
        kw = reduction_index[1]
        g = reduction_index[2] if len(reduction_index) > 2 else 0

        x_val = x_loader([n, c, ho, wo])

        # Depthwise filter: one filter per input channel
        w_val = w_loader([c, g, kh, kw])

        return (x_val, w_val)

    op_info = {
        "conv_params": {
            "stride_i": stride[0],
            "stride_j": stride[1],
            "pad_i": padding[0],
            "pad_j": padding[1],
            "dilation_i": dilation[0],
            "dilation_j": dilation[1],
            "total_size_i": H_in_padded,
            "total_size_j": W_in_padded,
            "kernel_h": K_h,
            "kernel_w": K_w,
            "pad_type": "padded_fullspan_wunneeded"
            if (padding[0] == 0 and padding[1] == 0)
            else "padded_nozeropad",
        }
    }
    # Only include G in reduction_ranges if it's not 1 (size-1 dims get simplified away anyway).
    # A conv1d's height is likewise always 1, so it is left out for the same reason.
    red_ranges = [K_w] if is_conv1d else [K_h, K_w]
    if G != 1:
        red_ranges.append(G)

    ranges = [N, C_out, W_out] if is_conv1d else [N, C_out, H_out, W_out]

    result = SpyreReduction.create(
        reduction_type=DEPTHWISE_CONV2D_OP,
        input_node=[x, w],
        device=x.get_device(),
        dst_dtype=x.get_dtype(),
        src_dtype=x.get_dtype(),
        inner_fn=inner_fn,
        ranges=ranges,
        reduction_ranges=red_ranges,
        op_info=op_info,
    )

    result.realize()
    return result


@register_spyre_lowering(torch.ops.spyre.exx2)
def lower_exx2(x, exx2Scale, useZeroMean):
    kwargs = lowering._make_reduction_inner(
        x, axis=[-1], keepdims=True, dtype=x.dtype, override_return_dtype=None
    )
    op_info = {
        "constants": {
            "exx2scale": exx2Scale,
            "useZeroMean": useZeroMean,
        }
    }
    result = SpyreReduction.create(
        reduction_type="exx2",
        input_node=x,
        device=x.get_device(),
        dst_dtype=x.get_dtype(),
        src_dtype=x.get_dtype(),
        inner_fn=kwargs["inner_fn"],
        ranges=x.get_size()[:-1] + [1],
        reduction_ranges=kwargs["reduction_ranges"],
        op_info=op_info,
    )
    result.realize()
    return result


@register_spyre_lowering(torch.ops.spyre.layernormnorm)
def lower_layernormnorm(x, mean, norm_mean, weight, bias):
    fn = lowering.ops_wrapper(torch.ops.spyre.layernormnorm.__name__)

    def inner_fn(index):
        loaded_inputs = [
            x.make_loader()(index),
            mean.make_loader()(index),
            norm_mean.make_loader()(index),
        ]
        if weight is not None:
            loaded_inputs.append(weight.make_loader()(index[-1:]))
        if bias is not None:
            loaded_inputs.append(bias.make_loader()(index[-1:]))
        return fn(*loaded_inputs)

    pw = Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=inner_fn,
        ranges=x.get_size(),
        origin_node=x.get_origin_node(),
        traceback=x.get_traceback(),
    )
    pw.realize()
    return pw


@register_spyre_lowering(torch.ops.spyre.layernormscale)
def lower_layernormscale(x, eps):
    fn = lowering.ops_wrapper(torch.ops.spyre.layernormscale.__name__)

    def inner_fn(index):
        return fn(x.make_loader()(index), eps)

    pw = Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=inner_fn,
        ranges=x.get_size(),
        origin_node=x.get_origin_node(),
        traceback=x.get_traceback(),
    )
    pw.realize()
    return pw


def _topk_reduction_kwargs(x, k, dim, dst_dtype=None):
    """Build Reduction.create kwargs for topk along an arbitrary dim/rank.

    Unlike a normal reduction, topk keeps `k` elements along the reduced
    dim rather than collapsing it to size 1, so lowering._make_reduction_inner
    can't be reused directly.
    """
    x_size = x.get_size()
    ndim = len(x_size)
    norm_dim = dim % ndim
    loader = x.make_loader()

    ranges = list(x_size)
    ranges[norm_dim] = k
    reduction_ranges = [x_size[norm_dim]]

    def inner_fn(index, rindex):
        full_index = list(index)
        full_index[norm_dim] = rindex[0]
        return loader(full_index)

    return dict(
        device=x.get_device(),
        dst_dtype=dst_dtype or x.get_dtype(),
        src_dtype=x.get_dtype(),
        inner_fn=inner_fn,
        ranges=ranges,
        reduction_ranges=reduction_ranges,
    )


@contextmanager
def _scan_feature_enabled():
    """Let ``ir.Scan.create`` run for this lowering only.

    ``Scan.create`` returns ``None`` unless the backend advertises
    ``BackendFeature.SCAN``. Advertising it for the whole graph would let stock
    lowerings such as ``cumprod`` and ``logcumsumexp`` build scans that Spyre
    cannot emit. Today they fall back to aten, so the feature is switched on
    only while this op's scan is built.
    """
    graph = V.graph
    original = graph.has_feature
    had_override = "has_feature" in vars(graph)

    def has_feature(device, feature):
        return feature == BackendFeature.SCAN or original(device, feature)

    graph.has_feature = has_feature  # type: ignore[method-assign]
    try:
        yield
    finally:
        # Put back the earlier instance override, or drop ours so the class
        # method shows through again.
        if had_override:
            graph.has_feature = original  # type: ignore[method-assign]
        else:
            del graph.has_feature


@register_spyre_lowering(torch.ops.spyre.non_zero_pos_to_idx)
def lower_non_zero_pos_to_idx(x, dim, padval):
    """Lower to a plain ``ir.Scan`` along ``dim``; the output keeps x's shape.

    The scan axis is carried by the scan symbol in the load/store index; see
    ``pass_utils.scan_axis`` / ``find_scan_var`` for how the passes recover it.
    """

    def combine_fn(a_tuple, b_tuple):
        (a,) = a_tuple
        (b,) = b_tuple
        return (ops.non_zero_pos_to_idx(a, b, padval),)

    axis = lowering._validate_dim(x, dim)
    scan_len = x.get_size()[axis]
    if not isinstance(scan_len, (int, sympy.Integer)):
        raise Unsupported(f"non_zero_pos_to_idx: dynamic scan dim size {scan_len}")
    # The counter lives in the input dtype, so the limit is the largest integer
    # that dtype holds exactly on the device: 1024 in fp16 (DL16), 2**24 in fp32.
    is_fp32 = x.get_dtype() == torch.float32
    max_len = (
        NON_ZERO_POS_TO_IDX_MAX_LEN_FP32 if is_fp32 else NON_ZERO_POS_TO_IDX_MAX_LEN
    )
    if scan_len > max_len:
        raise Unsupported(
            f"non_zero_pos_to_idx: scan dim of size {scan_len} exceeds "
            f"{max_len}, the largest exact counter in {x.get_dtype()}"
        )
    kwargs = lowering._make_scan_inner(x, axis=axis, dtype=None)
    out_dtype = torch_spyre._inductor.customops.non_zero_pos_to_idx_dtype(
        x.get_dtype(), padval
    )
    if out_dtype != x.get_dtype():
        # Host int32, device fp32 (layout propagation keeps x's format): the
        # result indexes directly. The loader still reads x as it is, so there
        # is no conversion.
        kwargs["dtypes"] = (out_dtype,)
    with _scan_feature_enabled():
        (result,) = ir.Scan.create(
            **kwargs, combine_fn=combine_fn, can_fallback_to_aten=False
        )
    # ``Scan.create`` realizes a scan into a ComputedBuffer holding the ``Scan``.
    # Two other results are rejected. For a length-1 scan dim it returns a
    # ``Pointwise`` that copies the input, which is the wrong answer here (a
    # non-zero element must become 0 and a zero one ``padval``), and it is not
    # lowered as ``where(x != 0, 0, padval)`` yet. A ``SplitScan`` is not a
    # single scan.
    scan = getattr(getattr(getattr(result, "data", None), "data", None), "data", None)
    if type(scan) is not ir.Scan:
        raise Unsupported(
            f"non_zero_pos_to_idx: dim {dim} of size {x.get_size()} did not lower "
            f"to a single scan"
        )
    return result


@register_spyre_lowering(torch.ops.spyre.topkvalue)
def lower_topkvalue(x, k, dim, host_int32=False):
    if host_int32 and x.get_dtype() != torch.float32:
        raise Unsupported(f"topkvalue host_int32 needs float32, got {x.get_dtype()}")
    result = Reduction.create(
        reduction_type="topkvalue",
        input_node=x,
        **_topk_reduction_kwargs(x, k, dim, torch.int32 if host_int32 else None),
    )
    result.realize()
    return result


@register_spyre_lowering(torch.ops.spyre.to_int_floored)
def lower_to_int_floored(x, dtype):
    if dtype not in (torch.int32, torch.int64):
        raise Unsupported(f"to_int_floored to {dtype}: expected int32 or int64")
    # The device conversion floors, so skipping the trunc gives floor.
    return to_dtype(x, dtype, skip_trunc=True)


@register_spyre_lowering(torch.ops.spyre.topkindex)
def lower_topkindex(x, k, dim):
    kwargs = _topk_reduction_kwargs(x, k, dim)
    if V.graph.sizevars.statically_known_equals(kwargs["reduction_ranges"][0], 1):
        # Inductor turns a reduction over one element into a pointwise op that
        # returns the element, which for an index reduction is the value, not 0.
        result = lower_full(
            kwargs["ranges"], 0, dtype=kwargs["dst_dtype"], device=kwargs["device"]
        )
    else:
        result = Reduction.create(reduction_type="topkindex", input_node=x, **kwargs)
    result.realize()
    return result


def _lower_count_non_zero(x, constant, dim, op, constant_name):
    """Shared lowering for count_non_zero_{round_up,div_ceil}.

    The reduced dim is kept with size 1, as topk keeps `k`, so the topk kwargs
    builder is reused with size 1. The constant travels as an SDSC op constant.

    """
    dtype = x.get_dtype()
    if dtype not in (torch.float16, torch.float32):
        raise Unsupported(f"{op} supports float16 and float32, got {dtype}")
    if constant < 1 or constant & (constant - 1):
        raise Unsupported(f"{op}: {constant_name}={constant} must be a power of two")
    if dtype == torch.float16:
        n = x.get_size()[dim % len(x.get_size())]
        # `n` may be symbolic; reject unless it is provably within the limit.
        if not V.graph.sizevars.statically_known_leq(
            n, FP16_COUNT_NON_ZERO_MAX_REDUCED
        ):
            raise Unsupported(
                f"{op} along a float16 dim of size {n}: at most "
                f"{FP16_COUNT_NON_ZERO_MAX_REDUCED} elements can be reduced; "
                "use a float32 input"
            )
        if constant > FP16_COUNT_NON_ZERO_MAX_CONSTANT:
            raise Unsupported(
                f"{op} on float16: {constant_name}={constant} exceeds "
                f"{FP16_COUNT_NON_ZERO_MAX_CONSTANT}"
            )
    result = SpyreReduction.create(
        reduction_type=op,
        input_node=x,
        op_info={"constants": {constant_name: constant}},
        **_topk_reduction_kwargs(x, 1, dim),
    )
    result.realize()
    return result


@register_spyre_lowering(torch.ops.spyre.count_non_zero_round_up)
def lower_count_non_zero_round_up(x, roundup, dim):
    return _lower_count_non_zero(x, roundup, dim, COUNT_NON_ZERO_ROUND_UP_OP, "roundup")


@register_spyre_lowering(torch.ops.spyre.count_non_zero_div_ceil)
def lower_count_non_zero_div_ceil(x, divisor, dim):
    return _lower_count_non_zero(x, divisor, dim, COUNT_NON_ZERO_DIV_CEIL_OP, "divisor")


def _pool2d_pair(value, default=None):
    """Normalize an int-or-pair pooling argument to a ``(h, w)`` tuple."""
    if value is None:
        value = default
    if isinstance(value, int):
        return value, value
    h, w = value
    return h, w


# Value the backend fills a padded max_pool2d's LX pad lanes with
# (the ``padval`` constant; see lower_max_pool2d_with_indices).
# FP16_MIN (-65504), not -inf, as padding.get_pad_value uses for a max
# reduction: -inf encodes as NaN through this path and max(x, NaN) == NaN would
# poison the reduction.
# Limit: a window whose real elements are all -inf returns -65504 on Spyre
# where CPU returns -inf.
_MAX_POOL_PAD_VALUE = FP16_MIN


def _max_pool2d_indices_are_used() -> bool:
    """True if the current ``max_pool2d_with_indices`` node's indices are consumed.

    ``maxpoolfwd`` computes only the window max, so this lowering cannot produce
    indices.  ``aten.max_pool2d_with_indices`` is nominally two-output even for a
    plain ``torch.max_pool2d`` call, but AOT's DCE drops the unused
    ``getitem(1)`` before Inductor lowers the graph -- so the surviving users are
    an accurate signal of whether indices are really needed.

    Conservative on anything unexpected: if the node or its users cannot be
    inspected, report True so the op falls back rather than silently returning
    bogus indices.
    """
    node = getattr(V.graph, "current_node", None)
    if node is None:
        return True
    try:
        users = list(node.users)
    except Exception:  # pragma: no cover - defensive
        return True
    for user in users:
        # Anything other than a getitem on this multi-output node is opaque, so
        # assume it may observe the indices.
        if user.op != "call_function" or user.target is not operator.getitem:
            return True
        if user.args[1:] != (0,):
            return True
    return False


def _check_pool_padding(op, kH, kW, pH, pW):
    """Reject padding the SDSC window-padding path cannot represent: negative
    pads, and pads over half the kernel (aten's own avg_pool2d check; the
    absorption in codegen/superdsc.py assumes pad <= k // 2)."""
    if pH < 0 or pW < 0:
        raise Unsupported(f"{op} negative padding={(pH, pW)}")
    if pH > kH // 2 or pW > kW // 2:
        raise Unsupported(f"{op} padding={(pH, pW)} too large for kernel {(kH, kW)}")


def _lower_pool2d(
    op,
    x,
    kernel_size,
    stride,
    padding,
    *,
    constants=None,
):
    """Build a windowed 2D pooling ``SpyreReduction`` for ``op``.

    Shared by ``lower_avg_pool2d`` (``avgpoolfwd``) and
    ``lower_max_pool2d_with_indices`` (``maxpoolfwd``).

    ``padding`` is symmetric per axis and is NOT materialized: ``x`` stays
    unpadded in HBM and the backend fills the LX pad lanes on chip (codegen
    emits ``padded_nozeropad`` + lx ``isZeroPadded``).

    Returns ``None`` if the kernel is degenerate along either axis (``k == 1``),
    letting the caller delegate to an in-tree lowering: ``op`` is a *windowed*
    reduction, and a 1-wide kernel has no pooling window along that axis (it is
    an identity or a strided subsample), which the pool datapath cannot express
    -- the DDL rejects a windowless pool ("Unknown primary dimension kind ...
    for a window dimension").  ``_align_pool_dim_labels`` in codegen also relies
    on both window dims always surviving for a pool SpyreReduction.
    """
    kH, kW = _pool2d_pair(kernel_size)
    sH, sW = _pool2d_pair(stride, default=kernel_size)
    pH, pW = _pool2d_pair(padding, default=0)

    if kH == 1 or kW == 1:
        return None

    N, C, H_in, W_in = x.get_size()

    H_out = (H_in + 2 * pH - kH) // sH + 1
    W_out = (W_in + 2 * pW - kW) // sW + 1

    # inner_fn reads ``ho * s + kh`` without the ``-pad`` shift, so on a padded
    # axis with ``out * s > in`` the index runs past the input extent and
    # views.py splits it into a second coordinate (codegen then fails with
    # "pool dim label count ... does not match iteration-space rank").  An
    # unpadded axis with stride > kernel overshoots too, but views.py clamps
    # that residual, so only padded axes are rejected.
    # TODO: support this by giving views.py per-dim window coordinates.
    for axis, pad, out, s, size in (
        ("H", pH, H_out, sH, H_in),
        ("W", pW, W_out, sW, W_in),
    ):
        if pad > 0 and out * s > size:
            raise Unsupported(
                f"{op} padding={(pH, pW)}: padded {axis} axis reads past the "
                f"input (out {out} * stride {s} > in {size})"
            )

    pool_params = {
        "kernel_h": kH,
        "kernel_w": kW,
        "stride_h": sH,
        "stride_w": sW,
        "pad_h": pH,
        "pad_w": pW,
        # True input extents.  Codegen needs these to emit paddingSizes_
        # totalSize_/unneededPad_: when stride > kernel the window span
        # ``(out-1)*stride + kernel`` UNDERRUNS the input (k=4 s=6 on 8 spans
        # only 4 of 8 columns), and the SDSC must declare the real extent plus
        # the unread slack rather than silently shrinking the tensor.
        "in_h": H_in,
        "in_w": W_in,
    }
    op_info = {
        "constants": dict(constants or {}),
        "pool_params": pool_params,
    }

    def inner_fn(index, reduction_index):
        n, c, ho, wo = index
        kh, kw = reduction_index
        # The window origin deliberately omits the ``-pad`` shift.  The SDSC's
        # paddingSizes_ / padded_nozeropad coordinates determine the real
        # addressing (pad lanes filled on chip with padval); this index only
        # feeds layout/coordinate analysis, which cannot represent a negative
        # constant offset ("Unsupported coordinate expression -c0/32").  The
        # depthwise conv lowering's inner_fn is schematic in the same way.
        hi = ho * sH + kh
        wi = wo * sW + kw
        return x.make_loader()([n, c, hi, wi])

    result = SpyreReduction.create(
        reduction_type=op,
        input_node=x,
        device=x.get_device(),
        dst_dtype=x.get_dtype(),
        src_dtype=x.get_dtype(),
        inner_fn=inner_fn,
        ranges=[N, C, H_out, W_out],
        reduction_ranges=[kH, kW],
        op_info=op_info,
    )
    result.realize()
    return result


@register_spyre_lowering(torch.ops.spyre.histc_count)
def lower_histc_count(idx, bin_ids, bins, out_dtype):
    """Broadcast idx to (bins_pad, n), restickify so the bins are on the stick,
    compare with 0..bins_pad-1 and sum down the rows in idx's dtype. Each
    intermediate is its own realized op: split_multi_ops cannot split buffers
    built here."""
    aten = torch.ops.aten
    sum_dtype = idx.get_dtype()
    n = int(idx.get_size()[0])
    bins_pad = int(bin_ids.get_size()[0])

    def realized(fn, *args):
        out = fn(*args)
        out.realize()
        return out

    def cast(t, dtype, skip_trunc=False):
        # Synthetic origin, so the layout pass applies its dtype-conversion rule.
        out = realized(lambda a, d: to_dtype(a, d, skip_trunc=skip_trunc), t, dtype)
        args = (n_, dtype) if (n_ := t.get_origin_node()) is not None else ()
        _ensure_synthetic_origin(
            out, torch.ops.prims.convert_element_type.default, args
        )
        return out

    rows = realized(
        lowering.clone, lowering.expand(lowering.unsqueeze(idx, 0), [bins_pad, n])
    )
    xb = lowering.permute(lower_restickify(rows), [1, 0])  # (n, bins_pad)
    eq = lowering.lowerings[aten.eq.Tensor]
    match = realized(eq, xb, lowering.unsqueeze(bin_ids, 0))
    counts = realized(lowering.sum_, cast(match, sum_dtype), [0])  # (bins_pad,)
    if out_dtype != sum_dtype:
        # Whole numbers: no trunc needed.
        counts = cast(counts, out_dtype, skip_trunc=True)
    return lowering.slice_(counts, 0, 0, bins)


@register_spyre_lowering(torch.ops.aten.avg_pool2d.default)
def lower_avg_pool2d(
    x,
    kernel_size,
    stride=None,
    padding=0,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=None,
):
    if ceil_mode:
        raise Unsupported("avg_pool2d ceil_mode not supported")
    if not count_include_pad:
        raise Unsupported("avg_pool2d count_include_pad=False not supported")
    if divisor_override is not None:
        raise Unsupported("avg_pool2d divisor_override not supported")

    kH, kW = _pool2d_pair(kernel_size)
    sH, sW = _pool2d_pair(stride, default=kernel_size)
    pH, pW = _pool2d_pair(padding if padding else 0)

    _check_pool_padding("avg_pool2d", kH, kW, pH, pW)
    # Padding is filled on chip with the default padval 0 (see _lower_pool2d).
    # With count_include_pad the pad lanes count toward the divisor, so the
    # mean multiplier stays 1 / (kH * kW).

    result = _lower_pool2d(
        AVGPOOL2D_OP,
        x,
        (kH, kW),
        (sH, sW),
        (pH, pW),
        # `nmap` is avgpoolfwd's window-mean multiplier. maxpoolfwd passes no
        # constants: it requires opConsts_ == {}.
        constants={"nmap": 1.0 / (kH * kW)},
    )
    if result is None:
        # Degenerate k==1 window (see _lower_pool2d).  Spyre has no eager
        # avg_pool2d kernel to fall back to, so delegate to the in-tree Inductor
        # lowering, which decomposes avg_pool2d into pointwise/reduction ops the
        # Spyre backend does support and keeps k=1 on-device.
        return lowering.avg_pool2d(
            x,
            [kH, kW],
            [sH, sW],
            [pH, pW],
            ceil_mode,
            count_include_pad,
            divisor_override,
        )
    return result


@register_spyre_lowering(torch.ops.aten.max_pool2d_with_indices.default)
def lower_max_pool2d_with_indices(
    x,
    kernel_size,
    stride=None,
    padding=0,
    dilation=1,
    ceil_mode=False,
):
    """Direct lowering of fp16 max_pool2d to a native ``maxpoolfwd`` SDSC.

    ``torch.max_pool2d`` / ``F.max_pool2d`` always trace to
    ``aten.max_pool2d_with_indices`` (there is no path that reaches
    ``aten.max_pool2d.default``), so this is the op that must be lowered.  It is
    nominally two-output ``(values, indices)``, but ``maxpoolfwd`` computes only
    the window max -- its computeOp has one input and one output.  So this
    lowering is **values-only**: it returns the pooled values plus an
    ``indices`` placeholder, and any graph that actually consumes the indices
    raises ``Unsupported`` (see ``_max_pool2d_indices_unsupported``).  Callers
    that need indices (``return_indices=True``) therefore fall back rather than
    silently receiving wrong indices.

    ``aten.max_pool2d_with_indices`` is in Inductor's own decomposition table,
    so it is listed in ``spyre_decompositions_to_exclude`` to survive to here.
    """
    if _max_pool2d_indices_are_used():
        raise Unsupported(
            "max_pool2d with return_indices=True not supported: the maxpoolfwd "
            "datapath computes window values only, not argmax indices"
        )
    if ceil_mode:
        raise Unsupported("max_pool2d ceil_mode not supported")
    dH, dW = _pool2d_pair(dilation, default=1)
    if dH != 1 or dW != 1:
        raise Unsupported(
            f"max_pool2d dilation={(dH, dW)} not supported (only dilation==1)"
        )

    kH, kW = _pool2d_pair(kernel_size)
    sH, sW = _pool2d_pair(stride, default=kernel_size)
    pH, pW = _pool2d_pair(padding if padding else 0)

    _check_pool_padding("max_pool2d", kH, kW, pH, pW)

    if kH == 1 or kW == 1:
        # Degenerate k==1 window (see _lower_pool2d).  Delegate to the in-tree
        # lowering, which keeps the pool on-device as pointwise/reduction IR and
        # produces real indices too.
        return lowering.max_pool2d_with_indices(
            x, [kH, kW], [sH, sW], [pH, pW], [dH, dW], ceil_mode
        )

    constants = {"padval": _MAX_POOL_PAD_VALUE} if (pH > 0 or pW > 0) else None
    values = _lower_pool2d(
        MAXPOOL2D_OP, x, (kH, kW), (sH, sW), (pH, pW), constants=constants
    )
    assert values is not None, "k==1 window handled above"

    # aten.max_pool2d_with_indices is two-output, so the lowering must return a
    # 2-tuple even though maxpoolfwd produces values only.  The indices slot is
    # provably dead here: _max_pool2d_indices_are_used() above already bailed out
    # if anything consumed it, so this placeholder is never read or codegen'd.
    # It exists to satisfy the op schema's arity, not to carry a value.
    return values, None


@register_spyre_lowering(torch.ops.aten.convolution.default)
def lower_convolution(
    x,
    weight,
    bias,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
):
    """Direct lowering of fp16 conv2d to a native ``conv2d`` SDSC (PE array).

    conv2d is a two-input reduction (activation + weight, weight->KERNEL layout,
    ``pt`` execution unit, contraction over the input-channel dim ``in``) with
    windowed spatial dims (``ki``/``kj`` mapping to output ``i``/``j`` via
    stride/pad/dilation) -- a hybrid of the matmul (lower_mm/lower_bmm) and
    avgpool (lower_avg_pool2d) patterns. Selected via config.conv2d_direct_lowering;
    when off, aten.convolution decomposes to im2col+matmul (conv2d_via_bmm_decomp).

    v1 scope: fp16, groups==1, non-transposed, 3D or 4D input. Bias (if present)
    is a separate pointwise add, not a fused biasadd computeOp (follow-up).

    A 3D input is a conv1d and is lowered natively at rank 3 (no reshape to rank
    4): the degenerate height collapses the ``ki`` tap, which needs no special
    handling because this path's dim roles are recovered structurally from the
    args' access expressions rather than from sizes or positions.
    """
    # Lock-step invariant with the decomposition: conv2d_via_bmm_decomp only
    # declines (returns NotImplemented, letting aten.convolution survive to this
    # lowering) when `config.conv2d_direct_lowering and _is_direct_conv_supported`
    # (see decompositions.py). So reaching here with the flag off means the
    # decomposition failed to run -- an internal wiring bug, not an unsupported
    # user op -- so assert rather than raise Unsupported (which would masquerade
    # as a graceful fallback that can no longer happen post-decomposition). The
    # guards below mirror _is_direct_conv_supported in IR-node terms (x/weight
    # expose get_size()/get_dtype(), not the torch.Tensor shape/dtype the
    # predicate reads), keeping the two in lock-step.
    assert config.conv2d_direct_lowering, (
        "lower_convolution reached with conv2d_direct_lowering off; "
        "conv2d_via_bmm_decomp should have decomposed the op"
    )
    if transposed:
        raise Unsupported("conv2d direct lowering: transposed convolution")
    if any(op != 0 for op in output_padding):
        raise Unsupported("conv2d direct lowering: output_padding")
    if groups != 1:
        raise Unsupported(f"conv2d direct lowering: groups={groups} (only groups==1)")
    if any(p != 0 for p in padding):
        raise Unsupported(f"conv2d direct lowering: padding={padding} (only 0)")
    if any(d != 1 for d in dilation):
        raise Unsupported(f"conv2d direct lowering: dilation={dilation} (only 1)")
    is_conv1d = len(x.get_size()) == 3
    if not is_conv1d and len(x.get_size()) != 4:
        raise Unsupported(
            f"conv2d direct lowering: expected 3D or 4D input, got {len(x.get_size())}D"
        )
    if is_conv1d and len(weight.get_size()) != 3:
        raise Unsupported(
            f"conv2d direct lowering: expected a 3D weight for a 3D input, got "
            f"{len(weight.get_size())}D"
        )
    if x.get_dtype() != torch.float16:
        raise Unsupported(f"conv2d direct lowering: dtype {x.get_dtype()} (fp16 only)")
    # A conv1d's height tap is degenerate (kh_w == 1), so a K_w == 1 rank-3
    # weight collapses *both* taps -- exactly the condition the 1x1 guard below
    # exists to reject.
    kh_w = 1 if is_conv1d else int(weight.get_size()[-2])
    kw_w = int(weight.get_size()[-1])
    if kh_w == 1 and kw_w == 1:
        # Only a 1x1 kernel squeezes *both* ki and kj to size-1, leaving the
        # conv SDSC with no window dims -- which the backend's conv path rejects in
        # dimension-mapping. A 1x1 conv is a channel matmul; it stays on the
        # im2col+matmul decomposition (see _is_direct_conv_supported). A 1xN /
        # Nx1 kernel keeps one window dim and direct-lowers fine (a 1-D conv;
        # verified by the test_conv2d_direct k1x3 / k3x1 cases).
        raise Unsupported("conv2d direct lowering: 1x1 kernel (use decomposition)")
    if kh_w > 3 or kw_w > 3:
        # k>3 overflows the dense C_in*kH*kW contraction's LX budget in the backend;
        # mirrors the _CONV_MAX_KERNEL exclusion in _is_direct_conv_supported.
        raise Unsupported(
            f"conv2d direct lowering: kernel {kh_w}x{kw_w} > 3 (use decomposition)"
        )
    C_in_size = x.get_size()[1]
    eps = get_elem_in_stick(x.get_dtype())
    if not (isinstance(C_in_size, (int, sympy.Integer)) and int(C_in_size) % eps == 0):
        # Spyre sticks C as the innermost dim and the conv SDSC contracts over
        # C_in with no partial-stick handling, so a C_in that is not a whole
        # multiple of the fp16 stick width (get_elem_in_stick == 64) would need
        # contraction-dim padding this path does not emit. Mirrors the
        # stick-alignment guard in _is_direct_conv_supported.
        raise Unsupported(
            f"conv2d direct lowering: C_in={C_in_size} not a multiple of the "
            f"stick width {eps} (use decomposition)"
        )

    x.realize()
    weight.realize()
    x_loader = x.make_loader()
    weight_loader = weight.make_loader()

    if is_conv1d:
        # Rank-3 conv1d: no host height axis.
        N, C_in, W_in = x.get_size()
        C_out, C_in_per_group, kW = weight.get_size()
        H_in, kH = 1, 1
        sH, pH, dilH = 1, 0, 1
        sW, pW, dilW = stride[0], padding[0], dilation[0]
    else:
        N, C_in, H_in, W_in = x.get_size()
        C_out, C_in_per_group, kH, kW = weight.get_size()

        sH, sW = stride[0], stride[1]
        pH, pW = padding[0], padding[1]
        dilH, dilW = dilation[0], dilation[1]

    H_out = (H_in + 2 * pH - dilH * (kH - 1) - 1) // sH + 1
    W_out = (W_in + 2 * pW - dilW * (kW - 1) - 1) // sW + 1

    # Ragged input width (W_in - kW) % sW != 0: the fp16 opfunc's width tiling
    # mis-accumulates the dangling column; mirrors _is_direct_conv_supported.
    if isinstance(W_in, (int, sympy.Integer)) and (int(W_in) - int(kW)) % int(sW) != 0:
        raise Unsupported(
            f"conv2d direct lowering: ragged input width "
            f"(W_in={int(W_in)} - kW={int(kW)}) % sW={int(sW)} != 0 (use decomposition)"
        )

    op_info = {
        # opConsts_ in the emitted SDSC must stay {} for the plain fp16 conv op
        # (fused epilog scalars live on separate computeOps). Conv geometry goes
        # under conv_params, which superdsc reads to build padding_sizes/window
        # fields -- it is NOT copied into opConsts.
        "constants": {},
        "conv_params": {
            "kernel_h": kH,
            "kernel_w": kW,
            "stride_h": sH,
            "stride_w": sW,
            "pad_h": pH,
            "pad_w": pW,
            "dil_h": dilH,
            "dil_w": dilW,
        },
        # NOTE: conv iteration-space dim roles are NOT snapshotted here.  Codegen
        # recovers each dim's role (channel / in_channel / win_h / win_w /
        # out_h / out_w / batch) structurally from the args' access expressions
        # -- set membership and co-occurrence in device_coordinates, never sizes
        # or positions (see _match_labels_by_structure in codegen/superdsc.py) --
        # so views and device-layout assignment stay authoritative.
    }

    def inner_fn(index, reduction_index):
        # Unclamped windowed input coordinates; zero-padding is expressed at the
        # SDSC level via padFront_/padBack_ in padding_sizes (see superdsc
        # _conv_sdsc_fields), mirroring the avgpool window mechanism.
        if is_conv1d:
            # kH == 1 is excluded from reduction_ranges below
            # hence no r_ki here and no height coordinate to index.
            n, co, wo = index
            r_in, r_kj = reduction_index
            wi = wo * sW - pW + r_kj * dilW
            act = x_loader([n, r_in, wi])
            # weight is [C_out, C_in_per_group, kW]; groups==1 so
            # C_in_per_group == C_in.
            ker = weight_loader([co, r_in, r_kj])
            return (act, ker)

        n, co, ho, wo = index
        r_in, r_ki, r_kj = reduction_index
        hi = ho * sH - pH + r_ki * dilH
        wi = wo * sW - pW + r_kj * dilW
        act = x_loader([n, r_in, hi, wi])
        # weight is [C_out, C_in_per_group, kH, kW]; groups==1 so C_in_per_group == C_in.
        ker = weight_loader([co, r_in, r_ki, r_kj])
        return (act, ker)

    result = SpyreReduction.create(
        reduction_type=CONV2D_FWD_OP,
        input_node=[x, weight],
        device=x.get_device(),
        dst_dtype=x.get_dtype(),
        src_dtype=x.get_dtype(),
        inner_fn=inner_fn,
        ranges=[N, C_out, W_out] if is_conv1d else [N, C_out, H_out, W_out],
        reduction_ranges=[C_in, kW] if is_conv1d else [C_in, kH, kW],
        op_info=op_info,
    )
    result.realize()

    if bias is not None:
        # v1: separate pointwise add (broadcast bias [C_out] over NCHW) rather
        # than a fused biasadd computeOp. Reshape to a channel vector with unit
        # spatial dims for the channel-wise broadcast -- one spatial dim at rank 3
        # (conv1d), two at rank 4.
        bias_shape = [1, C_out, 1] if is_conv1d else [1, C_out, 1, 1]
        bias_reshaped = lowering.view(bias, bias_shape)
        result = lowering.add(result, bias_reshaped)

    return result


@register_spyre_lowering(torch.ops.aten.mean.dim)
def lower_mean(x, axis=None, keepdim=False, *, dtype=None):
    kwargs = lowering._make_reduction_inner(
        x, axis=axis, keepdims=keepdim, dtype=x.dtype, override_return_dtype=None
    )
    size = x.get_size()
    denom = torch._inductor.utils.sympy_product(size[i] for i in axis)
    scaling_factor = 1.0 / denom
    op_info = {"constants": {"scaling_factor": scaling_factor}}
    result = SpyreReduction.create(
        reduction_type="mean", input_node=x, op_info=op_info, **kwargs
    )
    result.realize()
    return result


@register_spyre_lowering(torch.ops.aten.mean.default)
def lower_mean_default(x, *, dtype=None):
    axis = list(range(len(x.get_size())))
    return lower_mean(x, axis=axis, keepdim=False, dtype=dtype)


def _lower_sum_impl(x, axis, keepdim, dtype=None):
    """Lower sum over ``axis``, accumulating in ``comp_dtype``.

    bool/int32/int64 inputs accumulate in fp32 (INT_TO_FLOAT). fp32 holds integers
    exactly only up to 2**24, so an int32/int64 input with an element or a running
    sum above 2**24 that fp32 cannot represent gives an inexact result (#6683).
    A bool sum is a count, so it is exact while the element count stays below 2**24.
    """
    comp_dtype = _promoted_dtype(x, kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT)
    # When the caller requests a wider float output dtype (e.g. fp16.sum(dtype=fp32)),
    # widen comp_dtype so the accumulation runs in that wider type rather than reducing
    # in fp16 and upcasting only after.  This avoids large precision loss on fp16 inputs
    # (max abs err ~50 on (8, 4096) inputs when reduced in fp16).
    if dtype is not None and dtype.is_floating_point:
        comp_dtype = torch.promote_types(comp_dtype, dtype)

    if dtype is not None:
        result_dtype = dtype
    elif not x.get_dtype().is_floating_point:
        result_dtype = torch.int64
    else:
        result_dtype = x.get_dtype()

    if x.get_dtype() != comp_dtype:
        x_comp = to_dtype(x, comp_dtype)
        origin = x.get_origin_node() if isinstance(x, ir.IRNode) else None
        _ensure_synthetic_origin(
            x_comp,
            torch.ops.prims.convert_element_type.default,
            () if origin is None else (origin,),
        )
        x_comp.realize()
    else:
        x_comp = x

    kwargs = lowering._make_reduction_inner(
        x_comp,
        axis=axis,
        keepdims=keepdim,
        dtype=comp_dtype,
        override_return_dtype=None,
    )
    result = Reduction.create(
        reduction_type="sum",
        input_node=x_comp,
        **kwargs,
    )
    result.realize()

    if comp_dtype != result_dtype:
        skip_trunc = not x.get_dtype().is_floating_point
        return to_dtype(result, result_dtype, skip_trunc=skip_trunc)
    return result


@register_spyre_lowering(torch.ops.aten.sum.dim_IntList, type_promotion_kind=None)
def lower_sum_dim(x, dim=None, keepdim=False, *, dtype=None):
    if dim is None:
        axis = list(range(len(x.get_size())))
    elif isinstance(dim, int):
        axis = [dim]
    else:
        axis = list(dim)
    return _lower_sum_impl(x, axis=axis, keepdim=keepdim, dtype=dtype)


@register_spyre_lowering(torch.ops.aten.sum.default, type_promotion_kind=None)
def lower_sum_default(x, *, dtype=None):
    axis = list(range(len(x.get_size())))
    return _lower_sum_impl(x, axis=axis, keepdim=False, dtype=dtype)


@register_spyre_lowering(torch.ops.spyre.gelu)
def lower_gelu(x, approximate="none"):
    pw = Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=lambda index: lowering.ops_wrapper(torch.ops.spyre.gelu.__name__)(
            x.make_loader()(index)
        ),
        ranges=x.get_size(),
        origin_node=x.get_origin_node(),
        traceback=x.get_traceback(),
    )
    pw.realize()
    return pw


@register_spyre_lowering(torch.ops.spyre.silu)
def lower_silu(x):
    pw = Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=lambda index: lowering.ops_wrapper(torch.ops.spyre.silu.__name__)(
            x.make_loader()(index)
        ),
        ranges=x.get_size(),
        origin_node=x.get_origin_node(),
        traceback=x.get_traceback(),
    )
    pw.realize()
    return pw


def _lower_shift_by_constant(op, x, amount: int):
    """A shift as its own kernel, the amount passed as a scalar like clamp's bounds.

    The amount becomes the instruction immediate, so it must reach the op
    handler as a Python int and not as a constant buffer.
    """
    fn = lowering.ops_wrapper(op.__name__)
    pw = Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=lambda index: fn(x.make_loader()(index), amount),
        ranges=x.get_size(),
        origin_node=x.get_origin_node(),
        traceback=x.get_traceback(),
    )
    pw.realize()
    return pw


@register_spyre_lowering(torch.ops.spyre.shift_left)
def lower_shift_left(x, amount):
    return _lower_shift_by_constant(torch.ops.spyre.shift_left, x, amount)


@register_spyre_lowering(torch.ops.spyre.shift_right)
def lower_shift_right(x, amount):
    return _lower_shift_by_constant(torch.ops.spyre.shift_right, x, amount)


@register_spyre_lowering(torch.ops.spyre.softplus)
def lower_softplus(x, beta=1.0, threshold=20.0):
    fn = lowering.ops_wrapper(torch.ops.spyre.softplus.__name__)

    def inner_fn(index):
        return fn(x.make_loader()(index), beta, threshold)

    pw = Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=inner_fn,
        ranges=x.get_size(),
        origin_node=x.get_origin_node(),
        traceback=x.get_traceback(),
    )
    pw.realize()
    return pw


@register_spyre_lowering(torch.ops.spyre.addi16)
def lower_addi16(x, y):
    return _spyre_pointwise(torch.ops.spyre.addi16, x, y)


@register_spyre_lowering(torch.ops.spyre.rotlxori16)
def lower_rotlxori16(x, y, n):
    return _spyre_pointwise(torch.ops.spyre.rotlxori16, x, y, consts=(n,))


@register_spyre_lowering(torch.ops.spyre.i16_low24_to_fp32)
def lower_i16_low24_to_fp32(x):
    return _spyre_pointwise(torch.ops.spyre.i16_low24_to_fp32, x, dtype=torch.float32)


@register_spyre_lowering(torch.ops.spyre.i16_top3_to_fp32)
def lower_i16_top3_to_fp32(a, b, c):
    return _spyre_pointwise(
        torch.ops.spyre.i16_top3_to_fp32, a, b, c, dtype=torch.float32
    )


@register_spyre_lowering(torch.ops.aten.view.dtype, type_promotion_kind=None)
def lower_view_dtype(x, dtype):
    """``x.view(dtype)`` between dtypes of SPYRE_RAW_BITS_DTYPES (check_bit_view)."""
    check_bit_view(x.get_dtype(), dtype)
    return lowering.to_dtype_bitcast(x, dtype)


@register_spyre_lowering(torch.ops.spyre.clamp)
def lower_clamp(x, min=None, max=None):
    if min is None and max is None:
        raise Unsupported("clamp requires at least one bound")

    operands = [torch.empty(0, dtype=x.get_dtype())]
    if min is not None:
        operands.append(
            torch.empty(0, dtype=min.get_dtype()) if hasattr(min, "get_dtype") else min
        )
    if max is not None:
        operands.append(
            torch.empty(0, dtype=max.get_dtype()) if hasattr(max, "get_dtype") else max
        )

    result_dtype, _ = elementwise_dtypes(
        *operands,
        type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.NO_OPMATH,
    )

    _, val_dtype = elementwise_dtypes(
        *operands,
        type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,
    )

    if x.get_dtype() != val_dtype:
        converted_x = to_dtype(x, val_dtype)
        origin = x.get_origin_node() if isinstance(x, ir.IRNode) else None
        _ensure_synthetic_origin(
            converted_x,
            torch.ops.prims.convert_element_type.default,
            () if origin is None else (origin,),
        )
    else:
        converted_x = x

    # Both logical fp16 and bf16 use DLFloat16 on device, whose infinity
    # encoding is finite. FP32 has IEEE infinities, so preserve those too.
    limit = float("inf") if val_dtype == torch.float32 else DLFLOAT16_MAX

    if min is None:
        min_val = -limit
    else:
        min_val = float(min)

    if max is None:
        max_val = limit
    else:
        max_val = float(max)

    pw = Pointwise.create(
        device=converted_x.get_device(),
        dtype=val_dtype,
        inner_fn=lambda index: lowering.ops_wrapper(torch.ops.spyre.clamp.__name__)(
            converted_x.make_loader()(index), min_val, max_val
        ),
        ranges=converted_x.get_size(),
        origin_node=converted_x.get_origin_node(),
        traceback=x.get_traceback(),
    )
    pw.realize()

    if result_dtype != val_dtype:
        origin = (
            converted_x.get_origin_node()
            if isinstance(converted_x, ir.IRNode)
            else None
        )
        _ensure_synthetic_origin(
            pw,
            torch.ops.spyre.clamp,
            () if origin is None else (origin,),
        )
        return to_dtype(pw, result_dtype, skip_trunc=True)

    return pw


@register_spyre_lowering(torch.ops.spyre.keep_by_index)
def lower_keep_by_index(values, indices, dim, fill_value):
    from .pass_utils import concretize_expr

    x_size = values.get_size()
    ndim = len(x_size)

    # Concretize dim if symbolic
    if isinstance(dim, sympy.Basic):
        norm_dim = int(concretize_expr(dim)) % ndim
    else:
        norm_dim = dim % ndim

    indices_size = indices.get_size()
    values_loader = values.make_loader()
    indices_loader = indices.make_loader()

    ranges = list(x_size)
    reduction_ranges = [indices_size[norm_dim]]

    def inner_fn(index, rindex):
        values_index = list(index)
        # indices has K at norm_dim position
        indices_index = list(index)
        indices_index[norm_dim] = rindex[0]
        return (values_loader(values_index), indices_loader(indices_index))

    op_info = {"constants": {"maskval": fill_value}}
    result = SpyreReduction.create(
        reduction_type="keepbyindex",
        input_node=[values, indices],
        device=values.get_device(),
        dst_dtype=values.get_dtype(),
        src_dtype=values.get_dtype(),
        inner_fn=inner_fn,
        ranges=ranges,
        reduction_ranges=reduction_ranges,
        op_info=op_info,
    )
    result.realize()
    return result


@register_spyre_lowering(torch.ops.spyre.mask_by_index)
def lower_mask_by_index(values, indices, dim, fill_value):
    from .pass_utils import concretize_expr

    x_size = values.get_size()
    ndim = len(x_size)

    # Concretize dim if symbolic
    if isinstance(dim, sympy.Basic):
        norm_dim = int(concretize_expr(dim)) % ndim
    else:
        norm_dim = dim % ndim

    indices_size = indices.get_size()
    values_loader = values.make_loader()
    indices_loader = indices.make_loader()

    ranges = list(x_size)
    reduction_ranges = [indices_size[norm_dim]]

    def inner_fn(index, rindex):
        values_index = list(index)
        # indices has K at norm_dim position
        indices_index = list(index)
        indices_index[norm_dim] = rindex[0]
        return (values_loader(values_index), indices_loader(indices_index))

    op_info = {"constants": {"maskval": fill_value}}
    result = SpyreReduction.create(
        reduction_type="maskbyindex",
        input_node=[values, indices],
        device=values.get_device(),
        dst_dtype=values.get_dtype(),
        src_dtype=values.get_dtype(),
        inner_fn=inner_fn,
        ranges=ranges,
        reduction_ranges=reduction_ranges,
        op_info=op_info,
    )
    result.realize()
    return result


def _view_groups(
    in_size: list, out_size: list
) -> "list[tuple[list[int], list[int]]] | None":
    """The (input dims, output dims) groups that a view maps onto each other,
    size-1 dims left out: ``[272, 64] -> [4, 64, 64]`` is ``([0], [0, 1])`` and
    ``([1], [2])``.  A symbolic dim pairs only with an equal one.  ``None``
    when the sizes do not pair up."""
    ins = [d for d, s in enumerate(in_size) if s != 1]
    outs = [d for d, s in enumerate(out_size) if s != 1]
    groups = []
    i = k = 0
    while i < len(ins) and k < len(outs):
        group_in, group_out = [ins[i]], [outs[k]]
        p_in, p_out = in_size[ins[i]], out_size[outs[k]]
        while not V.graph.sizevars.statically_known_equals(p_in, p_out):
            a, b = _as_int(p_in), _as_int(p_out)
            if a is None or b is None:
                return None  # symbolic and unequal: no exact pairing
            if a < b:
                i += 1
                if i == len(ins):
                    return None
                group_in.append(ins[i])
                p_in *= in_size[ins[i]]
            else:
                k += 1
                if k == len(outs):
                    return None
                group_out.append(outs[k])
                p_out *= out_size[outs[k]]
        groups.append((group_in, group_out))
        i += 1
        k += 1
    if i != len(ins) or k != len(outs):
        return None
    return groups


def _cores_to_read_view_in_place(x, sizes) -> float:
    """Cores needed to read ``x`` viewed as ``sizes`` in place, when the view
    splits a dim ``x`` slices out of its buffer into parts that do not divide
    the buffer's extent of that dim; 0 when the view has no such split.

    ``x[:256].view(4, 64, 64)`` of a ``[272, 64]`` buffer splits the 272-row dim
    into 4 groups of 64 rows.  The device layout keeps all 272 rows, and the
    dims outside them (the second stick of a float32 row, any outer dim) are
    reached by a jump over all 272.  The device description of the read has
    only the parts' sizes, 4 x 64 = 256, so the backend jumps 16 rows short and
    reads those dims from the wrong rows (issue #6738).  A slice that starts
    inside a group (``x[16:272]`` of ``[320, 64]``) is read in place; only the
    extent matters here.  A one-stick row with nothing outside it (float16
    ``[272, 64]``) has no jump to get wrong.

    Work division gives each core a single value of every device dim outside
    the split (``pitched_split_domains``), and SuperDSC writes each core's
    start address from the dim's true extent.  Every other dim of the buffer
    counts at most once per value (a row once per stick), which bounds the
    cores that division can need.  A dim inside the split dim counts too: a
    split read with one is wrong in place unless each core also takes a single
    value of it (the ``[160, 32, 128]`` attention read in the tests).  Every
    split group of the view counts, and the largest need wins.  ``math.inf``
    when no division can: the split is of the stick dim, the last stick is
    partly filled, or a dim the bound needs is symbolic.
    """
    if not isinstance(x, ir.TensorBox) or not isinstance(x.data, ir.ReinterpretView):
        return 0
    view = x.data
    try:
        base_layout = view.data.get_layout()
    except (NotImplementedError, AttributeError):
        return 0  # no base layout
    view_layout = view.get_layout()
    base_size, base_stride = list(base_layout.size), list(base_layout.stride)
    in_size, in_stride = list(view_layout.size), list(view_layout.stride)
    out_size = list(sizes)
    if out_size.count(-1) == 1:
        known = torch._inductor.utils.sympy_product(s for s in out_size if s != -1)
        if known == 0:
            return 0
        out_size[out_size.index(-1)] = (
            torch._inductor.utils.sympy_product(in_size) // known
        )
    groups = _view_groups(in_size, out_size)
    if groups is None:
        return 0
    sizevars = V.graph.sizevars
    eps = get_elem_in_stick(base_layout.dtype)
    need: float = 0
    for group_in, group_out in groups:
        if len(group_in) != 1 or len(group_out) < 2:
            continue  # not a split of one dim
        d = group_in[0]
        owners = [
            j
            for j in range(len(base_size))
            if base_size[j] != 1
            and sizevars.statically_known_equals(base_stride[j], in_stride[d])
        ]
        if len(owners) != 1:
            continue  # ambiguous
        j = owners[0]
        size, extent = _as_int(in_size[d]), _as_int(base_size[j])
        inner = _as_int(
            torch._inductor.utils.sympy_product(out_size[k] for k in group_out[1:])
        )
        if size is None or extent is None or inner is None:
            continue  # a symbolic split: no stride is built from a floor of it
        if size == extent or extent % inner == 0:
            continue  # the parts cover or divide the dim; only the start can be off
        if size > extent:
            # The view's dim is merged from this buffer dim and the ones
            # outside it (x.view(270, 64)[:256] of [3, 90, 64]): not a split
            # of one buffer dim.  Left as upstream reads it; a copy would read
            # the merged slice wrong too.
            continue

        def outside(m, j=j):
            return not sizevars.statically_known_leq(base_stride[m], base_stride[j])

        others = [m for m in range(len(base_size)) if m != j and base_size[m] != 1]
        if not any(
            outside(m)
            or (
                base_stride[m] == 1
                and not sizevars.statically_known_leq(base_size[m], eps)
            )
            for m in others
        ):
            continue  # nothing is reached by a jump over the split dim
        if base_stride[j] == 1:
            # A split of the stick dim itself: its parts are whole sticks of
            # one device dim, which no division gives a per-core start for.
            return math.inf
        cores = 1
        for m in others:
            other = _as_int(base_size[m])
            if other is None:
                return math.inf
            if base_stride[m] == 1:
                if other % eps:
                    # A partly filled last stick: its per-core start is not
                    # placed from the true extent.
                    return math.inf
                other //= eps
            cores *= other
        need = max(need, cores)
    return need


# Views that a read of an uneven slice split may pass through on its way to
# the op that reads it.
_VIEW_OPS = {
    torch.ops.aten.view.default,
    torch.ops.aten._unsafe_view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten.alias.default,
    torch.ops.aten.permute.default,
    torch.ops.aten.transpose.int,
    torch.ops.aten.t.default,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.squeeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
}
# Reductions that keep a single-axis form: one split reduction var, which
# pitched_split_domains may split.  (cumsum, max.dim and min.dim are
# decomposed before lowering, so their readers are what this sees.)
_ONE_AXIS_REDUCTIONS = {
    torch.ops.aten.sum.dim_IntList,
    torch.ops.aten.mean.dim,
    torch.ops.aten.amax.default,
    torch.ops.aten.amin.default,
    torch.ops.aten.prod.dim_int,
}


def _reads_split_in_place(node) -> bool:
    """Whether every op that reads ``node`` can keep one value of each dim
    outside an uneven split per core (``pitched_split_domains``).

    Pointwise ops, copies and single-axis reductions can.  A multi-axis
    reduction pins all its reduction vars to one core, a convolution or pool
    describes its window through fields of its own, and a mutation writes
    through the view: those, and any op not listed here, get a copy.
    """
    for user in node.users:
        if user.op == "output":
            continue
        target = user.target
        if user.op != "call_function":
            return False
        if target in _VIEW_OPS:
            if not _reads_split_in_place(user):
                return False
            continue
        if torch.Tag.pointwise in getattr(target, "tags", ()):
            schema = getattr(target, "_schema", None)
            if schema is not None and schema.is_mutable:
                return False
            continue
        if target in (
            torch.ops.aten.clone.default,
            torch.ops.aten._to_copy.default,
        ):
            continue
        if target in _ONE_AXIS_REDUCTIONS:
            dims = user.args[1] if len(user.args) > 1 else user.kwargs.get("dim")
            if isinstance(dims, int) or (
                isinstance(dims, (list, tuple)) and len(dims) == 1
            ):
                continue
        return False
    return True


@register_spyre_lowering(torch.ops.aten._unsafe_view.default, type_promotion_kind=None)
@register_spyre_lowering(torch.ops.aten.reshape.default, type_promotion_kind=None)
@register_spyre_lowering(torch.ops.aten.view.default, type_promotion_kind=None)
def view(x, sizes):
    # Upstream reads the view in place.  When it splits a sliced dim into parts
    # that do not divide the buffer's extent of it, read it in place only when
    # enough cores can each take one device column (pitched_split_domains) and
    # every reader can be divided that way; otherwise copy the slice into a
    # buffer of its own first, where the parts cover the dim (issue #6738).
    cores = _cores_to_read_view_in_place(x, sizes)
    if cores:
        node = V.graph.current_node
        if (
            cores > config.sencores
            or node is None
            or node.target not in _VIEW_OPS
            or not _reads_split_in_place(node)
        ):
            x = _dense_copy(x)
    return lowering.view(x, sizes)


@register_spyre_lowering(torch.ops.aten.clone.default, type_promotion_kind=None)
def clone(x, *, memory_format=None):
    result = lowering.clone(x, memory_format=memory_format)

    # A clone called directly from another lowering has no aten.clone FX node,
    # so it inherits the caller's origin and the layout pass skips clone's
    # layout propagation enforcement. Inject a synthetic clone origin so it fires.
    args: tuple = ()
    if isinstance(x, ir.IRNode) and (n := x.get_origin_node()) is not None:
        args = (n,)
    _ensure_synthetic_origin(result, torch.ops.aten.clone.default, args)

    # Upstream Inductor ignores memory_format (TODO in clone lowering).
    # The output gets a FlexibleLayout whose stride order is inferred from
    # the input's strides via ComputedBuffer.get_fill_order(). When the
    # input is a non-contiguous view (e.g. a permute), the clone output
    # inherits those strides instead of the requested memory format.
    # This causes index/stride mismatches during Spyre's stickify pass.
    # Fix: freeze the layout to the requested stride order so that
    # decide_layout() respects the memory_format contract.
    if memory_format is not None and memory_format != torch.preserve_format:
        stride_order = ir.get_stride_order(
            ir.FlexibleLayout.stride_ordered_for_memory_format(
                result.get_size(), memory_format
            )
        )
        result.realize()
        result.freeze_layout_with_stride_order(stride_order)
    return result


def _as_int(value) -> "int | None":
    """``value`` as an int, or ``None`` when it is symbolic."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _padded_merge_row(x, dim, start, end, step) -> "tuple[int, int, int] | None":
    """``(row, start, end)`` when slicing ``x`` along ``dim`` cuts a merged dim
    mid-row, with the bounds normalized and clamped to ``0 <= start <= end <=
    size``; ``None`` when the slice can be read in place.

    ``x`` is a reshape that merges base dims into ``dim`` (``[2, 8, 40]`` read as
    ``[2, 320]``), and the merge includes the base's innermost dim, which is not
    a whole number of sticks.  That dim is the one every layout of the base pads
    (it is the stick, or the former stick a restickify pads to whole sticks), so
    its rows are never contiguous with the dims outside it.  A slice that starts
    or ends inside a row (``[:, 64:]``, ``[:, :256]``) is then not a box of device
    coordinates (issue #6795).  A slice on whole rows (``[:, 40:]``) is, and so
    is any slice of a merge of non-stick dims only (``[2, 8, 40, 64]`` read as
    ``[2, 320, 64]``), which no layout pads.  An empty slice is left to upstream.

    Only the merged dims, ``dim`` itself and the bounds must be concrete; another
    dim may be symbolic (a dynamic batch), as long as its stride shows it is not
    part of the merge.

    The stick width comes from the logical dtype.  It matches the device format
    for every dtype except bool, which may be stored as fp16 (64 per stick, its
    logical width) or as fp32 (32 per stick); a multiple of 64 is a multiple of
    32, so a padded dim is never missed, at worst copied when it need not be.
    """
    if step != 1 or not isinstance(x, ir.TensorBox):
        return None
    view = x.data
    if not isinstance(view, ir.ReinterpretView):
        return None
    try:
        base_layout = view.data.get_layout()
        view_layout = view.get_layout()
    except (NotImplementedError, AttributeError):
        return None  # no base layout
    size = _as_int(view_layout.size[dim])
    stride = _as_int(view_layout.stride[dim])
    start, end = _as_int(start), _as_int(end)
    if size is None or stride is None or start is None or end is None or stride <= 0:
        return None
    start = min(max(start + size if start < 0 else start, 0), size)
    end = min(max(end + size if end < 0 else end, start), size)
    if end == start or start == 0 and end == size:
        return None
    merged: list[tuple[int, int]] = []  # (stride, size) of each merged base dim
    for base_dim_size, base_dim_stride in zip(base_layout.size, base_layout.stride):
        d_stride, d_size = _as_int(base_dim_stride), _as_int(base_dim_size)
        if d_stride is None:
            return None  # cannot tell whether this dim is merged
        if not stride <= d_stride < stride * size:
            continue
        if d_size is None:
            return None
        if d_size > 1:
            merged.append((d_stride, d_size))
    if len(merged) < 2:
        return None
    merged.sort(reverse=True)
    innermost = [d_size for d_stride, d_size in merged[1:] if d_stride == 1]
    if not innermost or innermost[0] % get_elem_in_stick(base_layout.dtype) == 0:
        return None
    row = merged[0][0] // stride
    if start % row == 0 and (end - start) % row == 0:
        return None
    return row, start, end


@register_spyre_lowering(torch.ops.aten.slice.Tensor, type_promotion_kind=None)
def slice_(x, dim=0, start=None, end=None, step=1):
    dim = dim % len(x.get_size())
    start = 0 if start is None else start
    end = sys.maxsize if end is None else end
    cut = _padded_merge_row(x, dim, start, end, step)
    if cut is None:
        return lowering.slice_(x, dim, start, end, step)
    row, start, end = cut
    # Copy the whole rows that cover the slice into a buffer of their own
    # shape, where the merged dim is one dense dim and the slice is plain
    # indexing, then copy the slice out so no offset reaches the consumer: a
    # matmul reading the slice of the first copy at a mid-stick offset got
    # wrong values instead of rejecting it.  Whole rows are a box, so they read
    # in place.  An aten.clone in the graph cannot do this: Inductor drops it as
    # a no-op.  The copies are built without this module's clone origin: the
    # clone layout rule cannot read a reshape that cuts the stick, while the
    # single-argument rule relocates the stick first, as it does for
    # reshape(2, 320) * 2.
    hull_start = start // row * row
    hull_end = min(-(-end // row) * row, int(x.get_size()[dim]))
    rows = _dense_copy(lowering.slice_(x, dim, hull_start, hull_end))
    # TODO(#7073): this second copy is only needed because a matmul reading a
    # slice that starts inside a stick gets wrong values; every consumer pays for
    # it. Remove it once the matmul reads such a slice right or rejects it.
    return _dense_copy(lowering.slice_(rows, dim, start - hull_start, end - hull_start))


@register_spyre_lowering(torch.ops.aten.split.Tensor, type_promotion_kind=None)
def split(x, sizes, dim=0):
    # Upstream's split cuts its pieces with its own slice_, which skips the copy
    # above, so a piece of a padded merge (``reshape(2, 320).split([64, 256],
    # 1)``, and ``chunk``, which lowers to split) is cut here instead.  Every
    # other piece is upstream's own.
    dim = dim % len(x.get_size())
    pieces = lowering.split(x, sizes, dim)
    start = 0
    for i, piece in enumerate(pieces):
        end = start + piece.get_size()[dim]
        if _padded_merge_row(x, dim, start, end, 1) is not None:
            pieces[i] = slice_(x, dim, start, end)
        start = end
    return pieces


@register_spyre_lowering(
    torch.ops.aten.split_with_sizes.default, type_promotion_kind=None
)
def split_with_sizes(x, sizes, dim=0):
    return split(x, sizes, dim)


def _dense_copy(x):
    """``x`` copied into a realized buffer with contiguous strides."""
    x = lowering.clone(x)
    x.realize()
    x.freeze_layout_with_stride_order(
        ir.get_stride_order(ir.FlexibleLayout.contiguous_strides(x.get_size()))
    )
    return x


def _reoffset(node, offset):
    """Re-introduce a storage_offset onto a graph-input node in-graph.

    A tensor that was sliced OUTSIDE the compiled region (e.g. a
    ``x.narrow(0, 2, 1)`` handed to a standalone-compiled op) reaches the
    lowering as a placeholder whose FixedLayout carries the right size and
    stride but ``offset == 0`` — upstream Inductor's placeholder path reads
    ``static_sizes_strides`` only and drops ``storage_offset`` (see
    torch/_inductor/graph.py). The Spyre SpyreTensorLayout likewise has no
    offset field, so the compiled kernel binds the storage BASE pointer
    (job_plan.cpp / spyre_stream.cpp use ``storage().data_ptr()``) and reads
    from element 0 regardless of the view's true offset.

    To make the offset survive into the SDSC binary it must live in the
    in-graph coordinate: superdsc.py bakes a per-dim byte offset from the
    coordinate's constant term (``as_coeff_Add()[0]``). We therefore rebuild
    the node as a ReinterpretView over the same storage with the offset
    installed on the layout — the same mechanism aten.slice / SliceView use.
    Size and stride are preserved from the input's own layout.

    REQUIREMENT — the offset is a single *host-space* flat scalar (in host
    elements). ``compute_coordinates`` (views.py) distributes it across dims
    against the *device* ``stride_map``; the innermost (stick) dim holds
    ``elems_per_stick`` elements (64 at fp16, 128 at fp8), and the backend has
    no mechanism to bake an offset that lands *inside* a stick. So a re-injected
    offset is only representable when it is a whole multiple of
    ``elems_per_stick`` — i.e. it steps by complete sticks. This was measured
    directly (see ``sweep_d2d_offsets.py`` / ``tests/inductor/
    test_copy_from_d2d_offsets.py``): across contiguous ``narrow`` and
    ``select`` views of every inner size, the copy is correct iff
    ``offset % elems_per_stick == 0`` and otherwise the restickify pass raises
    "no mechanism to resolve stick incompatibility". Notably this depends on the
    OFFSET, not the inner-dim size: e.g. an inner dim of 96 (not a stick
    multiple) still copies correctly at offset 192 (== 3 sticks) but errors at
    offset 96 (== 1.5 sticks).

    ``_validate_reoffset_supported`` converts the unaligned case into a clean,
    actionable ``Unsupported`` at lowering time instead of the cryptic
    restickify error deeper in the pipeline. It does NOT guard the separate
    offset-*within*-the-stick-dim case (a column narrow, e.g.
    ``x.narrow(1, 64, 64)``), which the backend still miscompiles silently — see
    ``test_column_slice_inner_offset`` (tracked for the follow-up PR).
    """
    if offset == 0:
        return node
    storage, old_layout = ir.as_storage_and_layout(node)
    _validate_reoffset_supported(old_layout, offset)
    new_layout = ir.FixedLayout(
        old_layout.device,
        old_layout.dtype,
        list(old_layout.size),
        list(old_layout.stride),
        sympy.expand(offset),
    )
    return ir.TensorBox(ir.ReinterpretView(data=storage, layout=new_layout))


def _validate_reoffset_supported(layout, offset) -> None:
    """Fail fast when a D2D-copy offset is not a whole number of sticks.

    A re-injected storage_offset must step by complete sticks: the innermost
    device dim holds ``elems_per_stick`` elements and the backend cannot bake an
    offset that lands inside a stick. Measured behavior (``sweep_d2d_offsets.py``)
    is unambiguous — across contiguous ``narrow`` / ``select`` views of every
    inner size, the copy is correct iff ``offset % elems_per_stick == 0``; every
    unaligned offset instead raises deep in the restickify pass ("no mechanism
    to resolve stick incompatibility"). This check surfaces the same rejection
    earlier with an actionable message rather than silently miscompiling or
    emitting a cryptic downstream error.

    Scope — this rule is keyed on the OFFSET alone, so it holds regardless of
    rank reduction (``select`` drops the outer dim but the flat offset is
    unchanged) and does not need the device layout, which is not attached to the
    placeholder yet. It deliberately does NOT cover an offset that falls *inside*
    the stick dimension itself (a column narrow): that case is
    ``offset % elems_per_stick == 0`` yet still miscompiles, and detecting it
    would require the base-storage layout that is unavailable here. It stays a
    documented known limitation (``test_column_slice_inner_offset``).

    The eager dispatcher applies the same rule up front
    (``_d2d_offset_is_stick_aligned`` in ``torch_spyre/ops/eager.py``) to
    route an unaligned source view through the host instead of reaching this
    rejection; keep the two in step.
    """
    try:
        off = int(offset)
    except (TypeError, ValueError):
        # Symbolic offset: cannot check statically, let it through
        # (specialize_int bakes concrete offsets, so this is the rare path).
        return
    if off == 0:
        return
    eps = get_elem_in_stick(layout.dtype)
    if off % eps != 0:
        raise Unsupported(
            "spyre::copy_from_d2d of a sliced view requires a stick-aligned "
            f"storage_offset: {off} is not a multiple of elems_per_stick={eps} "
            f"(dtype {layout.dtype}). The offset must step by whole sticks; an "
            "offset landing inside a stick cannot be baked into the kernel "
            "coordinate. Re-slice on a stick-aligned boundary (a multiple of "
            f"{eps} elements), or copy the full (unsliced) tensor."
        )


@register_spyre_lowering(torch.ops.spyre.copy_from_d2d, type_promotion_kind=None)
def lower_spyre_from_d2d(src, dst, src_off, dst_off):
    # A sliced src/dst reaches us as a graph input whose storage_offset was
    # dropped (offset==0 on its layout). Re-introduce the offsets in-graph so
    # they land in the coordinate that superdsc bakes into the kernel; without
    # this the kernel reads/writes from the storage base and every offset
    # silently returns the first call's data. See _reoffset above.
    src = _reoffset(src, src_off)
    dst = _reoffset(dst, dst_off)
    # Registered with type_promotion_kind=None: the default promotes over every
    # argument, the int offsets included, so two bool tensors became int64 copies
    # and mutate_to wrote a converted copy of dst instead of dst. No kernel was
    # emitted and the copy was silently dropped (#6043). The cast to dst's dtype
    # that the promotion used to provide is made here instead, through this
    # module's to_dtype so copy_ converts like .to(): float -> int truncates
    # (#5126) and fp16 -> int32 goes through fp32. The guard stays because
    # to_dtype returns a clone for the same dtype.
    src_dtype, dst_dtype = src.get_dtype(), dst.get_dtype()
    if src_dtype != dst_dtype:
        src = to_dtype(src, dst_dtype)
        if get_elem_in_stick(src_dtype) != get_elem_in_stick(dst_dtype):
            # These casts stagger their output on the device (fp16 -> int32 goes
            # through a DL16_TO_FP32 fp32, int32 -> fp16 through FP32_TO_DL16).
            # Fused into the mutation of dst, the staggered values land in dst's
            # STANDARD layout unshuffled. Realized into a buffer of its own, the
            # cast keeps the staggered tag and the copy into dst restores the
            # order. TODO(#7288): drop the extra buffer and kernel once a staggered
            # cast into a fixed STANDARD layout is shuffled.
            src.realize()
    if list(src.get_size()) != list(dst.get_size()):
        # Broadcast src (narrowed in copy_from_d2d, or an unexpanded copy_ source).
        if src_off != 0:
            # Copy a slice out first.
            # The broadcast split can't start mid stick group.
            src = clone(src)
        src = lowering.expand(src, dst.get_size())
    lowering.mutate_to(dst, src)


@register_spyre_lowering(torch.ops.spyre.to_dtype_d2d, type_promotion_kind=None)
def lower_spyre_to_dtype_d2d(src, dtype, src_off):
    # Like copy_from_d2d, preserve a sliced eager input's storage offset when it
    # becomes a graph input to the standalone compiled conversion.
    src = _reoffset(src, src_off)
    return to_dtype(src, dtype)


def _build_mutation_lowering(src, dst):
    # Builds an explicit MutationLayoutSHOULDREMOVE buffer so the mutation into dst
    # survives regardless of what the scheduler would otherwise decide.
    # mutate_to() has multiple code paths and does not always mutate, so
    # the buffer is constructed by hand here instead.
    src = lowering.to_dtype(src, dst.get_dtype())
    src = lowering.expand(src, dst.get_size())

    pw = Pointwise.create(
        device=dst.get_device(),
        dtype=dst.get_dtype(),
        inner_fn=src.make_loader(),
        ranges=list(dst.get_size()),
    )

    dst.realize()

    buffer = ir.ComputedBuffer(
        name=None,
        layout=ir.MutationLayoutSHOULDREMOVE(dst),
        data=pw.data.data,
    )
    buffer.name = V.graph.register_buffer(buffer)
    V.graph.register_operation(buffer)

    return dst


@register_spyre_lowering(torch.ops.spyre.copy_forced)
def lower_spyre_copy_forced(src, dst):
    return _build_mutation_lowering(src, dst)


@register_spyre_lowering(torch.ops.spyre.overwrite)
def lower_overwrite(input, output, dims, offsets):
    depr_msg = """torch.ops.spyre.overwrite is deprecated. Use standard PyTorch operations like \
output[indices] = input or output[indices].copy_(input). Please report any incompatibilities."""
    warn(depr_msg, FutureWarning, stacklevel=1)

    sliced_output = output
    for dim, offset in zip(dims, offsets):
        input_size_at_dim = input.get_size()[dim]
        sliced_output = ir.SliceView.create(
            sliced_output, dim, offset, offset + input_size_at_dim
        )
    lowering.mutate_to(sliced_output, input)
    return output


@register_spyre_lowering(torch.ops.aten.slice_scatter.default, type_promotion_kind=None)
def lower_slice_scatter(self, src, dim=0, start=None, end=None, step=1):
    size = self.get_size()
    dim = dim % len(size)

    if step != 1:
        # Only a unit step maps to a single SliceView.
        raise Unsupported(
            f"slice_scatter with step={step} is not supported on Spyre "
            f"(only unit step maps to a SliceView mutation)"
        )

    start = 0 if start is None else start
    end = size[dim] if end is None else end

    output = lowering.clone(self)
    output.realize()
    sliced_output = ir.SliceView.create(output, dim, start, end)
    lowering.mutate_to(sliced_output, src)
    return output


@register_spyre_lowering(torch.ops.spyre.copy)
def lower_copy(x):
    loader = x.make_loader()
    pw = Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=loader,
        ranges=x.get_size(),
        origin_node=V.get_current_node(),
        traceback=x.get_traceback(),
    )
    pw.realize()
    return pw


@register_spyre_lowering(torch.ops.spyre.restickify)
def lower_restickify(x):
    # Restickify must operate on base tensors, so we need
    # to unwrap any views.
    base = x
    while not isinstance(base, StorageBox):
        base = base.data

    # Force realization so base has a buffer name and make_loader() emits
    # ops.load(name, ...) rather than inlining the producer's inner_fn.
    # Without this, ComputedBuffer.make_loader() may inline when num_reads()==0,
    # capturing a closure that later resolves to the restickify buffer itself
    # (after pw.realize() assigns the name), creating a self-dependency cycle.
    base.realize()

    loader = base.make_loader()

    def inner_fn(index):
        return loader(index)

    pw = Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=inner_fn,
        ranges=base.get_size(),
        origin_node=V.get_current_node(),
        traceback=x.get_traceback(),
    )

    pw.realize()
    return pw


@register_spyre_lowering(
    torch.ops.spyre.tile_dim_marker,
    type_promotion_kind=None,
    # tile_dim_marker is called unconditionally from for_each_tile._tile(),
    # including on device-agnostic (e.g. CPU-only) compiles that never enter
    # enable_spyre_lowerings(). Registering it only into spyre_lowerings (the
    # default) leaves it absent from torch._inductor.lowering.lowerings for
    # those compiles, so Inductor's implicit_fallbacks machinery permanently
    # installs a generic fallback_handler for it in the *global* lowerings
    # dict. A later Spyre-context compile's enable_spyre_lowerings() then
    # mistakes that stray fallback_handler for a legitimate pre-existing
    # in-tree lowering, saves it, and restores it on exit -- permanently
    # shadowing this lowering for the rest of the process. This lowering's
    # body is device-agnostic (just realizes a ComputedBuffer), so register
    # it directly into the real global dict at import time instead, closing
    # the gap that lets implicit_fallbacks claim the op in the first place.
    lowering_dict=lowering.lowerings,
)
def lower_tile_dim_marker(x, dim):
    # A bare `return x` elides before any ir.Operation is ever constructed
    # (register_lowering's dispatch never builds a new op for an identity
    # return) -- confirmed empirically against a live nested for_each_tile
    # compile. Force a real, distinct ComputedBuffer into existence instead,
    # so _consume_tile_dim_markers (for_each_tile_lowering.py) has something
    # to find, tag, and erase.
    #
    # Unlike lower_restickify (whose callers only ever pass whole, unsliced
    # base tensors), _tile() calls this op on genuinely sliced/moved-dim
    # views. Building the loader from x's own unwrapped StorageBox (as
    # lower_restickify does) silently substitutes the base's full shape and
    # untranslated indices for the view's -- confirmed empirically: on a
    # narrowed tile, that reads back the whole base tensor at the wrong
    # shape and wrong offset instead of just the tile's own values. Read
    # through x directly instead, so the view's own indexing/shape apply.
    x.realize()
    loader = x.make_loader()

    def inner_fn(index):
        return loader(index)

    pw = Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=inner_fn,
        ranges=x.get_size(),
        origin_node=V.get_current_node(),
        traceback=x.get_traceback(),
    )
    pw.realize()
    # Stash dim as a plain attribute on the realized ComputedBuffer so
    # _consume_tile_dim_markers can read it back without reverse-engineering
    # it from constant_args/op_overload plumbing.
    pw.data.data.tile_marker_dim = dim
    return pw


@register_spyre_lowering(
    torch.ops.spyre.active_count_marker,
    type_promotion_kind=None,
    # Registered globally for the same reason as tile_dim_marker above.
    lowering_dict=lowering.lowerings,
)
def lower_active_count_marker(count, max_value):
    # A one-element op that reads the count's first value, so the read (buffer
    # and index over the enclosing loop variables) survives the splice like any
    # other. splice_while_loops records it on the loop and removes the op.
    if not isinstance(sympy.sympify(max_value), sympy.Integer):
        # for_each_tile's own check sees a plain int under Dynamo; a loop over a
        # declared dynamic dimension shows its symbolic trip count only here.
        raise Unsupported(
            "for_each_tile() active_count needs a static trip count, got "
            f"{max_value} (the loop walks a declared dynamic dimension)"
        )
    count.realize()
    loader = count.make_loader()
    first = [sympy.Integer(0)] * len(count.get_size())

    def inner_fn(index):
        return loader(first)

    pw = Pointwise.create(
        device=count.get_device(),
        dtype=count.get_dtype(),
        inner_fn=inner_fn,
        ranges=[1],
        origin_node=V.get_current_node(),
        traceback=count.get_traceback(),
    )
    pw.realize()
    pw.data.data.active_count_max = int(max_value)
    return pw


@register_spyre_lowering(torch.ops.aten.full.default, type_promotion_kind=None)
def lower_full(size, fill_value, dtype=None, layout=None, device=None, pin_memory=None):
    assert layout in (torch.strided, None), f"doesn't support layout={layout}"
    assert not pin_memory, f"doesn't support pin_memory={pin_memory}"
    if dtype is None:
        dtype = torch.get_default_dtype()
    if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.int32):
        return ir.TensorBox.create(
            ir.FallbackKernel.create(
                torch.ops.aten.full.default,
                size,
                fill_value,
                dtype=dtype,
                layout=layout,
                device=device,
                pin_memory=pin_memory,
            )
        )
    scalar = ir.TensorBox.create(
        SpyreConstantFallback(
            torch.ops.spyre.constant.default, float(fill_value), dtype, device
        )
    )
    scalar_loader = scalar.make_loader()

    def inner_fn(index):
        return scalar_loader([])

    return Pointwise.create(
        device=device,
        dtype=dtype,
        inner_fn=inner_fn,
        ranges=list(size),
    )


@register_spyre_lowering(torch.ops.spyre.arange.default, type_promotion_kind=None)
def lower_arange(length, dtype, device, column=False, owned=False):
    op_overload = getattr(
        torch.ops.spyre.arange, V.graph.current_node.target._overloadname
    )
    # An integer ramp is the float32 one converted: its values are exact
    # integers, so the conversion needs no trunc, and it makes a fresh buffer.
    integer = dtype in (torch.int32, torch.int64)
    coord = ir.TensorBox.create(
        SpyreArangeFallback(
            op_overload, length, torch.float32 if integer else dtype, device, column
        )
    )
    if integer:
        return to_dtype(coord, dtype, skip_trunc=True)
    # The copy is made here rather than in the decomposition because an FX-level
    # copy (``clone``, ``+ 0``) is removed by Inductor's no-op passes, which
    # would hand the caller the shared cached buffer.
    return clone(coord) if owned else coord


@register_spyre_lowering(
    torch.ops.spyre.full_with_layout.default, type_promotion_kind=None
)
def lower_full_with_layout(size, fill_value, device, dtype, layout):
    if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.int32):
        # Accepted by spyre::full_with_layout (the identity op's dtypes), but
        # lower_full has no device kernel for it, so there is no buffer to stamp.
        raise Unsupported(
            f"spyre::full_with_layout: no device constant fill for dtype {dtype}"
        )
    if any(isinstance(s, sympy.Expr) and s.free_symbols for s in size):
        # The layout is a fixed constant, so it cannot follow a dynamic size.
        raise Unsupported(
            f"spyre::full_with_layout: size {list(size)} is dynamic; "
            "device_layout= needs a static size"
        )
    result = lower_full(size, fill_value, dtype=dtype, device=device)
    # lower_full returns an unrealized Pointwise; realize it so there is a
    # ComputedBuffer to stamp the FixedTiledLayout on, which propagate_layouts reads
    # through get_layout() in its is_constant_fill branch.
    result.realize()
    buf = result.data.data
    if not isinstance(buf, ir.ComputedBuffer):
        raise Unsupported(
            f"spyre::full_with_layout: lower_full gave {type(buf).__name__}, "
            "expected a ComputedBuffer to stamp the layout on"
        )
    # Host strides are placeholders — finalize_layouts overwrites them later;
    # only device_layout matters here.
    contiguous_strides = ir.FlexibleLayout.contiguous_strides(list(size))
    buf.layout = FixedTiledLayout(device, dtype, list(size), contiguous_strides, layout)
    return result


@register_spyre_lowering(torch.ops.spyre.constant.default, type_promotion_kind=None)
def lower_constant(value, dtype, device):
    op_overload = getattr(
        torch.ops.spyre.constant, V.graph.current_node.target._overloadname
    )
    return ir.TensorBox.create(SpyreConstantFallback(op_overload, value, dtype, device))


@register_spyre_lowering(torch.ops.spyre.empty.default, type_promotion_kind=None)
def lower_empty(size, device, dtype=None):
    if dtype is None:
        dtype = torch.get_default_dtype()
    op_overload = getattr(
        torch.ops.spyre.empty, V.graph.current_node.target._overloadname
    )
    return ir.TensorBox.create(
        SpyreEmptyFallback(op_overload, list(size), device, dtype)
    )


def _peel(node):
    """Unwrap TensorBox/StorageBox/MutableBox layers to reach the underlying Buffer."""
    while isinstance(node, ir.MutableBox):
        node = node.data
    while isinstance(node, ir.StorageBox):
        node = node.data
    return node


def _peel_through_views(node):
    """Like _peel, but also unwraps views (reshape/expand/slice/etc.).

    A view (e.g. ir.ReinterpretView) is not a MutableBox/StorageBox, so plain
    _peel stops at the view instead of reaching the Buffer underneath it.
    """
    node = _peel(node)
    while isinstance(node, ir.BaseView):
        node = _peel(node.data)
    return node


def _copy_back_candidate(dst, src) -> bool:
    """Whether ``copy_(dst, src)`` is worth checking after layout propagation.

    Lowering only identifies the structural pattern.  Layout propagation later
    proves the full safety condition and either removes the copy or leaves this
    normal ``copy_`` mutation op intact.
    """
    dst_buf = _peel(dst)
    if not isinstance(dst_buf, ir.InputBuffer):
        return False
    if dst_buf.get_name() not in V.graph.graph_input_names:
        return False

    if dst.get_device() != src.get_device():
        return False
    if dst.get_dtype() != src.get_dtype():
        return False
    if tuple(dst.get_size()) != tuple(src.get_size()):
        return False

    src_buf = _peel(src)
    if not isinstance(src_buf, ir.ComputedBuffer):
        return False
    if not isinstance(src_buf.layout, ir.FlexibleLayout):
        return False
    return tuple(dst_buf.layout.stride) == tuple(src_buf.layout.stride)


def _mark_copy_back_candidate(first_new_op: int, dst) -> None:
    dst_name = _peel(dst).get_name()
    for op in V.graph.operations[first_new_op:]:
        layout = getattr(op, "layout", None)
        if not isinstance(layout, ir.MutationLayoutSHOULDREMOVE):
            continue
        if layout.get_buffer().get_name() == dst_name:
            setattr(op, COPY_BACK_CANDIDATE_ATTR, True)


@register_spyre_lowering(torch.ops.aten.copy.default, type_promotion_kind=None)
def spyre_copy(dst, src, non_blocking=False):
    """Lower the functional ``copy``, converting ``src`` as ``.to()`` does.

    Functionalization turns ``dst.copy_(src)`` on a graph input into
    ``copy(dst, src)`` and a same-dtype ``copy_`` write-back, so the dtype
    conversion of a compiled ``copy_`` happens here. Upstream's lowering
    converts with its own ``to_dtype``, which emits one conversion op: for a
    pair the device has no op for (float16, bfloat16 or bool to int32, int32 to
    float16 or bfloat16) codegen raises ``Unsupported``, and float32 -> int32
    floors instead of truncating (#5126). This module's ``to_dtype`` goes through
    float32 and truncates. Upstream then only clones.
    """
    if isinstance(src, ir.IRNode):
        if src.get_device() != dst.get_device():
            src = lowering.to_device(src, dst.get_device())
        if src.get_dtype() != dst.get_dtype():
            src = to_dtype(src, dst.get_dtype())
    return lowering.copy(dst, src, non_blocking)


@register_spyre_lowering(torch.ops.aten.copy_.default, type_promotion_kind=None)
def spyre_copy_(dst, src, non_blocking=False):
    """Lower ``copy_`` and mark graph-input copy-back candidates.

    Do not alias at lowering time.  Candidate marking keeps the structural
    connection to ``copy_`` while letting layout propagation make the final,
    feasibility-aware decision after producer layouts are known.
    """
    if dst is src:
        return dst

    candidate = _copy_back_candidate(dst, src)
    src = lowering.to_device(src, dst.get_device())
    src = lowering.to_dtype(src, dst.get_dtype())
    src = lowering.expand(src, dst.get_size())

    first_new_op = len(V.graph.operations)
    result = lowering.mutate_to(dst, src)
    if candidate:
        _mark_copy_back_candidate(first_new_op, dst)
    return result


@register_spyre_lowering(torch.ops.aten.cat.default, type_promotion_kind=None)
def lower_cat(inputs, dim=0):
    output_size = list(inputs[0].get_size())
    output_size[dim] = sum(x.get_size()[dim] for x in inputs)

    dtype = inputs[0].get_dtype()
    device = inputs[0].get_device()
    output = lowering.empty(output_size, dtype=dtype, device=device)

    offset = 0
    for input_tensor in inputs:
        sliced_output = ir.SliceView.create(
            output, dim, offset, offset + input_tensor.get_size()[dim]
        )
        lowering.mutate_to(sliced_output, input_tensor)
        offset += input_tensor.get_size()[dim]

    return output


@register_spyre_lowering(
    torch.ops.aten.constant_pad_nd.default, type_promotion_kind=None
)
def lower_constant_pad_nd(
    input, pad, value=0, align_to_stick=False, output_stride=None
):
    # output_stride, when given, is the host stride the *output* buffer must
    # be allocated with (e.g. to match a non-row-major source buffer's
    # physical layout -- see pass_utils.py's lower_pad_sequence).  It must be
    # applied at allocation time via lowering.empty_strided, not patched onto
    # output.layout afterward: ir.SliceView.create's fast path (taken because
    # a freshly-allocated ComputedBuffer is_storage_and_layout) snapshots
    # old_layout.stride into a brand-new, independent FixedLayout on the
    # ReinterpretView it returns, with no back-reference to output.layout --
    # every fill_padding/copy slice built below would keep using the stale
    # stride regardless of any later reassignment of output.layout.
    # pad is in reverse dim order: (left_last, right_last, left_2nd_last, right_2nd_last, ...)
    bounds = list(reversed(list(zip(pad[::2], pad[1::2]))))
    sizes = input.get_size()
    n = len(sizes) - len(bounds)

    # Apply cropping (negative padding) if needed
    cropped_input = input
    for i, (left, right) in enumerate(bounds):
        if left < 0 or right < 0:
            dim = n + i
            size = sizes[n + i] if i == 0 else cropped_input.get_size()[dim]
            start = max(0, -left)
            end = size - max(0, -right)
            cropped_input = ir.SliceView.create(cropped_input, dim, start, end)

    # Apply positive padding
    cropped_sizes = cropped_input.get_size()
    output_size = list(cropped_sizes[:n])
    dims: list[int] = []
    offsets: list[int] = []

    for (left, right), size in zip(bounds, cropped_sizes[n:]):
        pad_left = max(0, left)
        pad_right = max(0, right)

        if pad_left + pad_right == 0:
            output_size.append(size)
            continue

        dim = len(output_size)
        output_size.append(size + pad_left + pad_right)
        dims.append(dim)
        offsets.append(pad_left)

    if not dims:
        return lowering.clone(cropped_input)

    dtype = input.get_dtype()
    device = input.get_device()
    if output_stride is not None:
        output = lowering.empty_strided(
            output_size, output_stride, dtype=dtype, device=device
        )
    else:
        output = lowering.empty(output_size, dtype=dtype, device=device)
    pad_constant = lower_constant(value, dtype, device)

    # Fill padding regions. If align_to_stick is enabled, use stick-aligned offsets.
    # Extra padding from alignment will be overwritten by input.
    stick_size = get_elem_in_stick(dtype)
    for (left, right), dim in zip(bounds, range(n, len(output_size))):
        pad_left = max(0, left)
        pad_right = max(0, right)
        if pad_left + pad_right == 0:
            continue

        def fill_padding(count, offset):
            if align_to_stick:
                count += offset % stick_size
                offset = (offset // stick_size) * stick_size

            pad_size = list(output_size)
            pad_size[dim] = count
            pad_view = lowering.expand(pad_constant, pad_size)
            sliced_output = ir.SliceView.create(output, dim, offset, offset + count)
            lowering.mutate_to(sliced_output, pad_view)

        if pad_left > 0:
            fill_padding(pad_left, 0)
        if pad_right > 0:
            fill_padding(pad_right, output_size[dim] - pad_right)

    # Copy cropped input into the output at the correct offsets
    sliced_output = output
    for i, dim in enumerate(dims):
        sliced_output = ir.SliceView.create(
            sliced_output, dim, offsets[i], offsets[i] + cropped_input.get_size()[dim]
        )

    # Mutate the slice to contain the cropped input data
    lowering.mutate_to(sliced_output, cropped_input)

    return output


@register_spyre_lowering(torch.ops.aten.trunc.default)
def lower_trunc(x):
    """Truncate toward zero, for torch.trunc and a float32 -> int cast.

    The device has no trunc op, so this computes floor(|x|) * clip(x, -1, 1),
    with no compare or select. A negative fraction gives 0.0 rather than -0.0,
    since the device multiply makes no negative zero. An integer or bool input
    comes back as a copy, since an op's result must not alias its input.

    The clip is Spyre's single clip op (lower_clamp). It and the product are
    realized with origins of their own, so split_multi_ops can split the bodies
    that read them: the product reads x twice, which split_multi_ops allows over
    a view only as a body's last op.
    """
    if not x.get_dtype().is_floating_point:
        # Upstream's clone keeps x's layout; ours forces the standard one.
        return lowering.clone(x)
    origin = x.get_origin_node() if isinstance(x, ir.IRNode) else None
    origin_args = () if origin is None else (origin,)
    sign = lower_clamp(x, -1.0, 1.0)
    _ensure_synthetic_origin(sign, torch.ops.aten.clamp.default, origin_args)
    result = lowering.mul(lowering.floor(lowering.abs(x)), sign)
    _ensure_synthetic_origin(result, torch.ops.aten.trunc.default, origin_args)
    return result


@register_spyre_lowering(
    torch.ops.prims.convert_element_type.default,
    type_promotion_kind=None,
)
def to_dtype(x, dst_dtype, use_compute_types=True, *, skip_trunc=False):
    # PT 2.12 passes a ``use_compute_types`` kwarg to registered dtype-conversion
    # lowerings; accept and forward it to the in-tree lowering.
    #
    # ``skip_trunc`` declares that a float source is integer-valued, so it converts
    # to an integer exactly without the trunc. A lowering casting its own float
    # result back to an integer should pass it: the trunc adds ops fused into the
    # conversion, and split_multi_ops cannot split a fused body over a buffer
    # realized inside a lowering, which has no FX node.
    from torch_spyre._inductor.dtype_ops import DtypeOpTable

    src_dtype = x.get_dtype()

    if src_dtype == dst_dtype:
        return lowering.clone(x)

    integer = (torch.int32, torch.int64)
    float16_format = (torch.float16, torch.bfloat16)

    # Only float32 has an op to an integer, so a float16-format source (float16,
    # bfloat16, or a bool stored as either) converts through it. A bool's 0/1
    # values need no trunc.
    if src_dtype in (torch.bool, *float16_format) and dst_dtype in integer:
        skip_trunc = skip_trunc or src_dtype == torch.bool
        as_float = to_dtype(x, torch.float32, use_compute_types)
        return to_dtype(as_float, dst_dtype, use_compute_types, skip_trunc=skip_trunc)

    # Likewise an integer has an op only to float32, which then converts to the
    # float16 format.
    if src_dtype in integer and dst_dtype in float16_format:
        as_float = to_dtype(x, torch.float32, use_compute_types)
        return to_dtype(as_float, dst_dtype, use_compute_types)

    # A cast to bool tests against zero rather than converting a value. The device
    # would keep a float as it is, but logical_and multiplies its operands and
    # logical_or takes their maximum, which are right only for 0 and 1.
    if dst_dtype == torch.bool:
        if src_dtype in float16_format:
            # NaN is True, but the device's fp16 compare finds NaN != 0 false. It
            # finds NaN == 0 false too, so negate that. An fp32 inf that was
            # converted to fp16 is a NaN here as well.
            return lower_eq_scalar(lower_eq_scalar(x, 0), 0)
        if src_dtype == torch.float32 or src_dtype in integer:
            return lower_ne_scalar(x, 0)

    # Check if conversion is supported by backend
    if not DtypeOpTable.is_supported(src_dtype, dst_dtype):
        # Unsupported conversion - fall back to CPU
        op = torch.ops.spyre.to_dtype_cpu.default
        return eager_fallback(op, x, dst_dtype)

    if (
        src_dtype == torch.float32
        and dst_dtype in (torch.int32, torch.int64)
        and not skip_trunc
    ):
        x = lower_trunc(x)

    # Do not realize the result or stamp an origin on it here. split_multi_ops
    # materializes a fused conversion over its source buffer; realizing it here
    # would size the conversion of an expanded view at the broadcast extent.
    return lowering.to_dtype(
        x, dst_dtype, copy=True, use_compute_types=use_compute_types
    )


def with_int_as_float32(fn, *args, convert_output=True, out_dtype=None):
    """Run an integer lowering in float32 on the device, as the hardware has no
    integer kernel for it.

    int32 and int64 arguments are converted to float32, ``fn`` runs on them, and
    the result is converted to the dtype the arguments promote to. It is exact
    while every value, inputs and result, stays within a magnitude of 2**24.

    Args:
        fn: The lowering function to call
        *args: Arguments to pass to fn; int and float literals pass through
        convert_output: If True, convert the output to the dtype the operands
                       promote to: the integer dtype when every operand is an
                       integer, otherwise the float dtype (int64 - fp32 -> fp32).
                       Set to False for operations like div that should return float.
        out_dtype: The integer dtype to convert the output to, when it is not the
                   input's (prod returns int64 for int32).
    """
    has_int = any(
        not isinstance(x, (int, float))
        and hasattr(x, "get_dtype")
        and x.get_dtype() in (torch.int32, torch.int64)
        for x in args
    )
    if not has_int:
        return fn(*args)

    def convert(x):
        if isinstance(x, (int, float)):
            return x
        converted = to_dtype(x, torch.float32)

        # split_multi_ops currently does not support views in a fused
        # intermediate: it rebuilds the op over the base buffers, so two
        # conversions of one buffer at different offsets (e.g. two select()
        # rows) would read the same elements. Work around it by giving each
        # conversion a buffer of its own.
        origin = x.get_origin_node() if isinstance(x, ir.IRNode) else None
        _ensure_synthetic_origin(
            converted,
            torch.ops.prims.convert_element_type.default,
            () if origin is None else (origin,),
        )
        return converted

    output = fn(*[convert(x) for x in args])

    if convert_output:
        result_dtype = out_dtype or _promoted_dtype(
            *args, kind=ELEMENTWISE_TYPE_PROMOTION_KIND.NO_OPMATH
        )
        if result_dtype in (torch.int32, torch.int64):
            # Integer operands combine into an integer value.
            return to_dtype(output, result_dtype, skip_trunc=True)
        if output.get_dtype() != result_dtype:
            # A cast to float16 changes the stick size, which layout propagation
            # handles only for a convert_element_type origin; fused into the
            # result it would carry fn's origin instead. So realize the result
            # and give the cast a buffer and an origin of its own.
            output.realize()
            cast = to_dtype(output, result_dtype)
            origin = output.get_origin_node()
            _ensure_synthetic_origin(
                cast,
                torch.ops.prims.convert_element_type.default,
                () if origin is None else (origin,),
            )
            return cast

    return output


def _promoted_dtype(*args, kind):
    """Return the result dtype for elementwise promotion of *args under kind.

    Arguments in *args can be:
    - Tensor IR nodes (objects with get_dtype())
    - torch.dtype objects
    - Python numbers (int, float, bool, complex, etc.) or sympy expressions
    """

    def _to_elementwise_arg(v):
        if hasattr(v, "get_dtype"):
            ndim = len(v.get_size()) if hasattr(v, "get_size") else 1
            return torch.zeros([1] * ndim, dtype=v.get_dtype())
        if isinstance(v, torch.dtype):
            return torch.empty(0, dtype=v)
        return v

    return elementwise_dtypes(
        *(_to_elementwise_arg(v) for v in args if v is not None),
        type_promotion_kind=kind,
    )[1]


def _convert_to_dtype(v, dtype):
    """Convert v to dtype for use in a pointwise lowering.

    - Tensor operands: convert via to_dtype if not already at dtype, else return as-is.
    - Python int scalars: coerce to float() when dtype is floating-point.
    - Everything else (Python float, already-correct tensor, etc.): return unchanged.
    """
    if hasattr(v, "get_dtype"):
        return v if v.get_dtype() == dtype else to_dtype(v, dtype)
    if dtype.is_floating_point and isinstance(v, int):
        return float(v)
    return v


@register_spyre_lowering(torch.ops.aten.where.self, type_promotion_kind=None)
def lower_where(condition, self, other):
    # where3 requires all operands to share the same stick size.
    #
    # VALUE DTYPE
    # Derived from (self, other) using INT_TO_FLOAT promotion so fp16/fp32
    # inputs stay at their native width and only integers are promoted to fp32.
    # For integer inputs the result is cast back to the original dtype
    # afterwards (INT_TO_FLOAT promotes the result dtype too, so result_dtype
    # is computed separately via NO_OPMATH promotion — which keeps fp16/bf16
    # as-is and integers as integers, matching aten.where.self semantics).
    #
    # CONDITION
    # The condition is cast to val_dtype to align stick sizes. For a computed
    # fp32-backed bool this is an IDENTITY cast (same width). A cross-width
    # cast (e.g. bool32 → fp16) emits FP32TODL16, producing a staggered EA
    # that mismatches the STANDARD value tensors; propagate_layouts raises
    # Unsupported via case 3.3 in _multi_arg_pointwise_layouts.
    #
    # Exception: host bool InputBuffer + val_dtype==fp16. The cast is skipped
    # entirely. Host bools are always SEN169_FP16 (64 elems/stick) so no
    # width alignment is needed, and skipping avoids materialising stride-0
    # expanded masks (e.g. [B,S,1] expanded to [B,S,C] with stride[-1]==0).
    # Casting would produce a contiguous fp16 buffer and break any downstream
    # indirect gather that depends on the mask staying virtual. Computed bools
    # are NOT skipped even when fp16-backed: they must pass through to_dtype so
    # propagate_layouts can resolve their device_dtype from the STL.
    #
    # Behaviour per value dtype:
    #   fp16/bf16:  host bool skips cast; computed bool and others cast normally
    #   fp32:       condition cast to fp32 (aligns sticks)
    #   int32:      INT32TOFP32 (Spyre-native); cast back to int32 after
    #   int64:      CPU fallback for int→fp32; cast back to int64 after

    # result_dtype: what aten.where.self must return — NO_OPMATH promotion, which
    # prevents unintended fp16->fp32 promotion and ensures output dtype is correct
    result_dtype = _promoted_dtype(
        self.get_dtype(),
        other.get_dtype(),
        kind=ELEMENTWISE_TYPE_PROMOTION_KIND.NO_OPMATH,
    )

    # val_dtype: the dtype we run the hardware op in — INT_TO_FLOAT promotes
    # integers to fp32 since Spyre has no integer where3.
    val_dtype = _promoted_dtype(
        self.get_dtype(),
        other.get_dtype(),
        kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,
    )

    converted_self = (
        self if self.get_dtype() == val_dtype else to_dtype(self, val_dtype)
    )
    converted_other = (
        other if other.get_dtype() == val_dtype else to_dtype(other, val_dtype)
    )

    # For fp16 values, skip the condition cast only when the condition is
    # a host bool InputBuffer (fp16 tensor). Skipping avoids materialising
    # stride-0 expanded bool masks. Computed bools (not InputBuffer) must
    # be cast so their device_dtype can be resolved by propagate_layouts.
    skip_cast = (
        val_dtype == torch.float16
        and condition.get_dtype() == torch.bool
        and isinstance(_peel_through_views(condition), ir.InputBuffer)
    )

    converted_condition = condition if skip_cast else to_dtype(condition, val_dtype)
    if not skip_cast and condition.get_dtype() != val_dtype:
        # The cast is realized under this where, so its only origin is
        # aten.where.self. Layout propagation finds a dtype conversion, and the
        # element arrangement it creates (e.g. dl16tofp32 -> DL16_TO_FP32), by the
        # convert_element_type origin; without one the cast is recorded as
        # STANDARD and a staggered mask is read as standard by where3.
        origin = (
            condition.get_origin_node() if isinstance(condition, ir.IRNode) else None
        )
        _ensure_synthetic_origin(
            converted_condition,
            torch.ops.prims.convert_element_type.default,
            () if origin is None else (origin,),
        )
    if not skip_cast:
        # Spliced loop bodies no longer have FX bindings for splitting this cast.
        converted_condition.realize()

    result = lowering.where(converted_condition, converted_self, converted_other)

    # INT_TO_FLOAT promotes integers to float for the hardware op, but the
    # caller expects the natural result dtype (e.g. int64 in, int64 out).
    # Cast back if the working dtype diverged from the natural result dtype.
    # Realize the where result to prevent unintended fusing on fp32->int32
    result.realize()
    if result_dtype != val_dtype:
        # The result selects one of the integer-valued operands.
        result = to_dtype(result, result_dtype, skip_trunc=True)

    return result


def _broadcast_keeping_zero_dim_promotion(*args):
    """Cast 0-d float operands to the promoted dtype, then broadcast all args.

    Torch's promotion ignores a 0-d tensor's dtype when a dimensioned operand of
    the same category exists: ``fp16_tensor * fp32_0d`` is fp16 in eager.
    Registering a binary op with ``broadcast=True`` broadcasts before the lowering
    runs, which turns the 0-d operand into a dimensioned view and loses that rule,
    so the result came out fp32 (#6061). Lowerings that need eager's dtype register
    with ``broadcast=False`` and call this first: the 0-d operand is cast while it
    is still 0-d, and the broadcast that follows is the one ``broadcast=True``
    would have done.

    Only float-to-float casts are done here; every other dtype mix is left to the
    lowering exactly as before.
    """
    dtype = _promoted_dtype(*args, kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT)
    cast = [
        to_dtype(a, dtype)
        if hasattr(a, "get_dtype")
        and len(a.get_size()) == 0
        and a.get_dtype() != dtype
        and a.get_dtype().is_floating_point
        and dtype.is_floating_point
        else a
        for a in args
    ]
    out, _ = lowering.transform_args(
        cast, {}, broadcast=True, type_promotion_kind=None, convert_input_to_bool=False
    )
    return out


# type_promotion_kind=None: DEFAULT performs FP16→FP32 promotion before layout
# propagation, leaving an IR node with STANDARD EA.  With None the FP16 operand
# survives into the fused body so propagate_layouts can assign DL16_TO_FP32 EA.
# The underlying lowering applies default promotion; when both operands stay
# int32, SpyreOpFuncs.add / SpyreOpFuncs.mul emits the dedicated hardware op
# (addi32toi32 / muli32toi32).
@register_spyre_lowering(
    torch.ops.aten.add.Tensor,
    type_promotion_kind=None,
    broadcast=False,
)
def lower_add(x, y, *, alpha=1):
    x, y = _broadcast_keeping_zero_dim_promotion(x, y)
    # Keep the explicit scale-and-realize for alpha != 1. Delegating to
    # lowering.add(x, y, alpha=alpha) fails for fractional alpha (test_add_alpha,
    # alpha=0.5) with InductorError "No FX node for buf1" from split_multi_ops.
    if alpha != 1:
        alpha_tensor = lower_full(
            y.get_size(),
            float(alpha),
            dtype=y.get_dtype(),
            device=y.get_device(),
        )
        alpha_tensor.realize()
        y = lowering.mul(y, alpha_tensor)
        y.realize()
    return lowering.add(x, y)


# Same type_promotion_kind=None rationale as lower_add above.
@register_spyre_lowering(
    torch.ops.aten.mul.Tensor,
    type_promotion_kind=None,
    broadcast=False,
)
def lower_mul(x, y):
    return lowering.mul(*_broadcast_keeping_zero_dim_promotion(x, y))


# NOTE (follow-up): int64 sub still goes through the fp32 round-trip in
# with_int_as_float32, so unlike add/mul it is inexact above 2**24. The planned
# fix is to rewrite ``x - alpha * y`` as ``x + (-alpha) * y`` so that int64
# sub reuses the native add/mul path, as int32 sub already does below.
@register_spyre_lowering(
    torch.ops.aten.sub.Tensor,
    type_promotion_kind=None,
    broadcast=False,
)
def lower_sub(x, y, *, alpha=1):
    result_dtype = _promoted_dtype(x, y, kind=ELEMENTWISE_TYPE_PROMOTION_KIND.NO_OPMATH)
    if result_dtype == torch.int32:
        # There is no subi32toi32 intrinsic: compute x + (-alpha) * y with the
        # native addi32toi32 / muli32toi32 ops instead.
        if isinstance(y, (int, float)):
            return lowering.add(x, -alpha * y)
        return lowering.add(x, lowering.mul(y, -alpha))
    x, y = _broadcast_keeping_zero_dim_promotion(x, y)
    if alpha != 1:
        alpha_tensor = lower_full(
            y.get_size(),
            float(alpha),
            dtype=y.get_dtype(),
            device=y.get_device(),
        )
        alpha_tensor.realize()
        y = with_int_as_float32(lowering.mul, y, alpha_tensor)
        y.realize()
    return with_int_as_float32(lowering.sub, x, y)


def _realized(t):
    """Return t after realizing it as a fusion barrier in multi-step lowerings."""
    t.realize()
    return t


def _div_operand_dtypes(x, y):
    """Return (comp_dtype, result_dtype) for a division of x and y.

    comp_dtype   — INT_TO_FLOAT promoted dtype; the dtype to run the hardware op
                   in.  Integers promote to fp32; floats are unchanged.
    result_dtype — NO_OPMATH promoted dtype; the natural output dtype for
                   rounding_mode="floor"/"trunc" (e.g. int32/int32 → int32,
                   fp16/fp16 → fp16).  Not used for true division, which always
                   returns a float per PyTorch semantics.

    Returns (None, None) when neither operand is a tensor (pure Python scalars).

    Promotion table (cast-back applies to floor/trunc only, not true-div):

      Operand pair    | comp_dtype| result_dtype | cast-back?
      ----------------+-----------+--------------+-------------------------
      fp32 / fp32     | fp32      | fp32         | no
      fp16 / fp16     | fp16      | fp16         | no
      fp16 / fp32     | fp32      | fp32         | no
      int32 / int32   | fp32      | int32        | yes (floor/trunc)
      int64 / int64   | fp32      | int64        | yes (floor/trunc)
      int32 / fp32    | fp32      | fp32         | no
      int32 / fp16    | fp16      | fp16         | no (fp16 dominates)
      int64 / fp32    | fp32      | fp32         | no
      int64 / fp16    | fp16      | fp16         | no (fp16 dominates)
      bool / fp16     | fp16      | fp16         | no (fp16 dominates)
      bool / fp32     | fp32      | fp32         | no (fp32 dominates)
      bool / int32    | fp32      | int32        | yes (floor/trunc)
      bool / int64    | fp32      | int64        | yes (floor/trunc)
    """
    if not any(hasattr(v, "get_dtype") for v in (x, y)):
        return None, None
    comp_dtype = _promoted_dtype(
        x,
        y,
        kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,
    )
    result_dtype = _promoted_dtype(
        x,
        y,
        kind=ELEMENTWISE_TYPE_PROMOTION_KIND.NO_OPMATH,
    )
    return comp_dtype, result_dtype


def _lower_div_impl(x, y, *, rounding_mode=None):
    """Shared implementation for lower_div and lower_floor_divide.

    Operand type promotion follows the same two-dtype pattern as lower_where:
    - comp_dtype   (INT_TO_FLOAT): dtype to cast inputs to before the hardware op.
                   Integers promote to fp32; floats stay at their native width.
    - result_dtype (NO_OPMATH):   natural output dtype, used only for
                   rounding_mode="floor"/"trunc" where int inputs return int.

    Result dtype per mode:
    - rounding_mode=None  : always comp_dtype (float), even for integer inputs —
                            consistent with PyTorch true-division semantics.
    - rounding_mode="floor": comp_dtype for the correction arithmetic; cast back
                             to result_dtype at the end (int inputs → int out).
                             Emits ~20 realize() barriers for a tensor divisor
                             (~15 for a scalar divisor) — one per SDSC op; this
                             is the minimum required for the sign-aware correction.
    - rounding_mode="trunc": comp_dtype for the correction arithmetic; cast back
                             to result_dtype at the end (int inputs → int out).
                             Runs the "floor" correction on |x| / |y|, where it
                             needs no sign handling, then applies sign(x)*sign(y)
                             by negation (exact). Emits ~18 realize() barriers
                             for a tensor divisor (~15 for a scalar divisor,
                             whose |y| and sign fold at compile time).

    The scalar-divisor sign optimisation (y < 0 fold) requires y to be a
    concrete Python int or float; sympy/symbolic scalars are not supported.
    """
    comp_dtype, result_dtype = _div_operand_dtypes(x, y)

    if comp_dtype is not None:
        x = _convert_to_dtype(x, comp_dtype)
        y = _convert_to_dtype(y, comp_dtype)

    aten_ge = lowering.lowerings[torch.ops.aten.ge.Tensor]
    aten_lt = lowering.lowerings[torch.ops.aten.lt.Tensor]

    if rounding_mode == "floor":
        # All operands are now at comp_dtype (fp32 for integer inputs).
        # Each _realized call is a fusion barrier (Spyre requires one op per SDSC).
        # Inductor built-ins (lowering.<fn> / lowering.lowerings[...]) are used
        # throughout rather than the Spyre lower_* wrappers: all operands are
        # already at comp_dtype, and using the built-ins avoids emitting compound
        # or non-composable intermediate wrapper ops that break SDSC single-op invariants.
        #
        # The +-1 quotient correction is only meaningful while the compute dtype's
        # spacing is below 1 -- |q| <= 1024 for device fp16, |q| <= 2**24 for fp32.
        # Above that, qf +- 1 rounds back to qf and the result is whatever the divider
        # returned. Exact integer division beyond that range needs the quotient carried
        # in more than one float; out of scope here.
        #
        # Two further limits apply within the quotient-magnitude bound:
        #
        # (1) Residual destruction. Even with |q| <= 1024, the correction can fail
        #     when qf*y rounds back to exactly x, leaving rem=0 and the correction
        #     blind. This affects ~2.7% of random fp16 pairs that are representable
        #     on device and have |q| <= 1024. The bound is necessary but not
        #     sufficient for exact floor division.
        #
        # (2) fp16 host inputs are re-rounded on arrival. Device fp16 is DL16, not
        #     IEEE fp16, so values like 1853 arrive as 1854 before any lowering
        #     runs. A host-side .float() before transfer preserves the intended
        #     value; no on-device upcast can recover it. A host-fp16 reference is
        #     therefore not a valid expectation for this op.
        qf = _realized(lowering.div(x, y))
        qf = _realized(lowering.floor(qf))
        qf_initial = qf
        # Quotient correction. Correct floor-division satisfies
        #   0 <= rem*sign(y) < |y|,   where rem = x - qf*y        … (*)
        # which holds for EITHER sign of y.  rem is computed via multiply-
        # subtract (exact); re-dividing rem/y would reintroduce the same
        # rounding error being corrected.
        #
        # Normalising by sign(y) gives rem_s = rem*sign(y), abs_y = |y|,
        # turning (*) into the sign-independent test  0 <= rem_s < abs_y:
        #   rem_s >= abs_y  => qf underestimated by 1  (add 1)
        #   rem_s <  0      => qf overestimated  by 1  (subtract 1)
        # The two conditions are mutually exclusive (rem_s < 0 and rem_s >= abs_y
        # cannot both hold), so at most one correction is applied per element.
        prod = _realized(lowering.mul(qf, y))
        rem = _realized(lowering.sub(x, prod))
        if hasattr(y, "get_dtype"):
            y_neg = _realized(aten_lt(y, 0.0))
            neg_rem = _realized(lowering.neg(rem))
            neg_y = _realized(lowering.neg(y))
            rem_s = _realized(lowering.where(y_neg, neg_rem, rem))
            abs_y = _realized(lowering.where(y_neg, neg_y, y))
        else:
            # y is a Python scalar: its sign is known at compile time, so fold
            # it statically instead of emitting the select.
            # Only concrete int/float scalars reach here; symbolic values are
            # not supported (comparison with sympy raises TypeError).
            assert isinstance(y, (int, float)), (
                f"_lower_div_impl: scalar divisor must be int or float, got {type(y)}"
            )
            rem_s = _realized(lowering.neg(rem)) if y < 0 else rem
            abs_y = -y if y < 0 else y
        over_est = _realized(aten_ge(rem_s, abs_y))
        under_est = _realized(aten_lt(rem_s, 0.0))
        qf_plus1 = _realized(lowering.add(qf, 1.0))
        qf = _realized(lowering.where(over_est, qf_plus1, qf))
        # qf_minus1 must derive from the UPDATED qf, so the two corrections
        # compose instead of the second silently discarding the first.
        qf_minus1 = _realized(lowering.sub(qf, 1.0))
        qf = _realized(lowering.where(under_est, qf_minus1, qf))
        # |x| < |y| => the quotient is 0 or -1 by sign alone. Do not apply
        # residual correction there: x + y is not always representable, and a
        # rounded-up residual trips over_est and turns a correct -1 into 0.
        #
        # The initial floor(div(x, y)) is exact when |x/y| is representable,
        # but underflows to -0.0 when |x/y| < ~2^-32 (device DL16 subnormal
        # floor). When it underflows, the residual path is correct (prod=0,
        # rem=x, rem_s<0 → qf corrects to -1) and the unconditional restore
        # breaks it. Guard with qf_initial < 0.0: only restore when floor(x/y)
        # is representable as -1. lt(-0.0, 0.0) is false, so -0.0 falls
        # through to the residual path.
        abs_x = _realized(lowering.abs(x))
        degenerate = _realized(aten_lt(abs_x, abs_y))
        keep = _realized(
            lowering.where(_realized(aten_lt(qf_initial, 0.0)), qf_initial, qf)
        )
        qf = _realized(lowering.where(degenerate, keep, qf))
        # Cast back to result_dtype (e.g. fp32 → int32/int64 for integer inputs).
        if result_dtype is not None and result_dtype != comp_dtype:
            return to_dtype(qf, result_dtype, skip_trunc=True)
        return qf

    elif rounding_mode == "trunc":
        # trunc(x/y) = sign(x)*sign(y) * floor(|x| / |y|). Negation is exact, so
        # the quotient is computed on magnitudes with the same residual correction
        # as the "floor" branch, and the sign is applied last.
        # Same barrier / built-in conventions as the "floor" branch; the same
        # quotient-magnitude bound, residual-destruction and DL16 limits apply.
        #
        # With both operands non-negative, the floor branch's special cases go
        # away:
        #   - sign(|y|) = +1, so rem needs no normalisation (no rem_s / abs_y
        #     select).
        #   - |x| < |y| => the quotient is 0, never -1. If div rounds |x|/|y| up
        #     to 1.0, then |y|/2 <= |x| < |y| and rem = |x| - |y| is exact
        #     (Sterbenz) and negative, so under_est corrects it to 0.
        #   - |x/y| underflowing floors to +0, which is already correct, so no
        #     qf_initial < 0 restore is needed.
        abs_x = _realized(lowering.abs(x))
        if hasattr(y, "get_dtype"):
            abs_y = _realized(lowering.abs(y))
        else:
            # y is a Python scalar: fold |y| and its sign at compile time.
            assert isinstance(y, (int, float)), (
                f"_lower_div_impl: scalar divisor must be int or float, got {type(y)}"
            )
            abs_y = -y if y < 0 else y
        qf = _realized(lowering.div(abs_x, abs_y))
        qf = _realized(lowering.floor(qf))
        # Residual via multiply-subtract (exact), as in the "floor" branch.
        # Correct truncation of magnitudes satisfies 0 <= rem < abs_y.
        prod = _realized(lowering.mul(qf, abs_y))
        rem = _realized(lowering.sub(abs_x, prod))
        over_est = _realized(aten_ge(rem, abs_y))
        under_est = _realized(aten_lt(rem, 0.0))
        qf_plus1 = _realized(lowering.add(qf, 1.0))
        qf = _realized(lowering.where(over_est, qf_plus1, qf))
        # qf_minus1 must derive from the UPDATED qf, so the two corrections
        # compose instead of the second silently discarding the first.
        qf_minus1 = _realized(lowering.sub(qf, 1.0))
        qf = _realized(lowering.where(under_est, qf_minus1, qf))
        # Apply sign(x)*sign(y) as two selects rather than a bool ne(x<0, y<0).
        # Do not test mul(x, y) < 0: the product can underflow to 0 or overflow.
        # On device, negating qf = +0 gives +0.0, so e.g. -1.0 / 2.0 (trunc) is
        # 0.0 where CPU gives -0.0 (same as lower_trunc). The values compare
        # equal; only signbit differs.
        x_neg = _realized(aten_lt(x, 0.0))
        qf = _realized(lowering.where(x_neg, _realized(lowering.neg(qf)), qf))
        if hasattr(y, "get_dtype"):
            y_neg = _realized(aten_lt(y, 0.0))
            qf = _realized(lowering.where(y_neg, _realized(lowering.neg(qf)), qf))
        elif y < 0:
            qf = _realized(lowering.neg(qf))
        # Cast back to result_dtype (e.g. fp32 → int32/int64 for integer inputs).
        if result_dtype is not None and result_dtype != comp_dtype:
            return to_dtype(qf, result_dtype, skip_trunc=True)
        return qf

    else:
        # rounding_mode=None (true division): result is always comp_dtype (float),
        # even for integer inputs — consistent with PyTorch semantics.
        # Inputs are already at comp_dtype; call lowering.div directly.
        return lowering.div(x, y)


@register_spyre_lowering(
    torch.ops.aten.div.Tensor, type_promotion_kind=None, broadcast=False
)
@register_spyre_lowering(
    torch.ops.aten.div.Tensor_mode, type_promotion_kind=None, broadcast=False
)
@register_spyre_lowering(
    torch.ops.aten.div.Scalar, type_promotion_kind=None, broadcast=False
)
@register_spyre_lowering(
    torch.ops.aten.div.Scalar_mode, type_promotion_kind=None, broadcast=False
)
@register_spyre_lowering(
    torch.ops.aten.true_divide.Tensor, type_promotion_kind=None, broadcast=False
)
@register_spyre_lowering(
    torch.ops.aten.true_divide.Scalar, type_promotion_kind=None, broadcast=False
)
def lower_div(x, y, *, rounding_mode=None):
    x, y = _broadcast_keeping_zero_dim_promotion(x, y)
    return _lower_div_impl(x, y, rounding_mode=rounding_mode)


@register_spyre_lowering(
    torch.ops.aten.floor_divide, type_promotion_kind=None, broadcast=False
)
def lower_floor_divide(x, y):
    x, y = _broadcast_keeping_zero_dim_promotion(x, y)
    # aten.floor_divide has no rounding_mode parameter; always floor division.
    return _lower_div_impl(x, y, rounding_mode="floor")


@register_spyre_lowering(
    torch.ops.aten.minimum.default,
    type_promotion_kind=None,
    broadcast=False,
)
def lower_minimum(x, y):
    x, y = _broadcast_keeping_zero_dim_promotion(x, y)
    return with_int_as_float32(lowering.minimum, x, y)


@register_spyre_lowering(
    torch.ops.aten.maximum.default,
    type_promotion_kind=None,
    broadcast=False,
)
def lower_maximum(x, y):
    x, y = _broadcast_keeping_zero_dim_promotion(x, y)
    return with_int_as_float32(lowering.maximum, x, y)


# ---------------------------------------------------------------------------
# Comparison ops: aten.{eq,ne,lt,le,gt,ge}.Tensor / aten.{eq,ne,lt,le,gt,ge}.Scalar
#
# Spyre's hardware compare instructions only accept fp32 (and fp16) operands --
# an integer compare reports "Unsupported: lesserequal on DataFormats.IEEE_INT32"
# -- so integer OPERANDS must be converted to float before the native op runs.
# Only the operands change: the RESULT stays torch.bool, which is what
# aten.{eq,ne,lt,le,gt,ge} return. On device a bool is stored in an fp16/fp32
# width physical format, and _BOOL_EQUIVALENT_DTYPES in dtype_ops.py maps that
# physical format back to the dtype its layout is built from, so the logical
# dtype can stay bool. Returning a float dtype instead would diverge from torch
# semantics and make the result illegal as a `where` predicate.
#
# CAVEAT (int -> float is lossy): fp32 has a 24-bit significand, so integers
# above 2**24 do not survive the conversion. Two distinct ints that round to the
# same float compare EQUAL, which silently inverts eq/ne/lt/ge. The hardware has
# no integer compare, so a single fp32 element cannot be exact; the limitation is
# pinned by the `bigint` test cases rather than left for a model to discover. (An
# int compared against an fp16 tensor promotes to fp16, dropping the threshold to
# 2**11 -- but eager promotes identically, so that one is a torch semantic, not a
# divergence.)
#
# POSSIBLE FUTURE EXTENSION: a full 32- or 64-bit integer *is* representable
# exactly across the mantissas of several fp32 elements -- split the value into
# 24-bit-or-less limbs and compare limb by limb, most significant first. That
# would make the compare exact for the whole integer range, at the cost of a
# multi-element expansion in the lowering and the layout to carry it. One fp32
# element is used here deliberately, not by oversight: every integer that reaches
# a comparison in an LLM (token ids, vocabulary bounds, positions, sequence
# lengths, mask indices) is orders of magnitude below 2**24, so a single element
# is already exact for all practical use. The limb form stays available if a
# workload ever needs the full range.
#
# Each op is split into a .Tensor overload (broadcast=True) and a .Scalar
# overload.  Both delegate to a shared ``_lower_cmp_impl`` helper so the
# promotion logic lives in exactly one place.
# ---------------------------------------------------------------------------


def _make_cmp_pointwise(op_name: str):
    """Return a broadcast-capable pointwise lowering for a comparison op."""
    return lowering.make_pointwise(
        lowering.ops_wrapper(op_name), override_return_dtype=torch.bool
    )


def _cmp_operand_dtype(tensors):
    """Common operand dtype for a comparison, following torch's promotion.

    Integers promote to float (the hardware has no integer compare) and mixed
    float widths promote to the wider one -- exactly what
    ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT computes for these operands.
    Deriving the target from torch rather than hardcoding fp32 keeps the
    comparison's semantics identical to eager, and makes a mixed-dtype pair
    resolve to ONE dtype instead of reaching the native op in two different
    physical formats.

    Torch's 0-dim promotion rule (``fp16_1d <= fp32_0d`` compares in fp16, not
    fp32) is handled before this runs: the .Tensor registration uses
    ``broadcast=False`` and calls _broadcast_keeping_zero_dim_promotion, which
    casts the 0-dim operand to fp16 while it is still 0-dim.

    Unifying the dtype does not make every mixed pair run on device, and the
    three outcomes are worth keeping straight:

    * fp16 <-> fp32 goes through dl16tofp32 / fp32todl16, which change the
      elements per stick: the converted operand ends up with a staggered element
      arrangement. That is
      legal on device and is NOT refused here -- propagate_layouts.py allows a
      staggered operand to combine with a STANDARD one that broadcasts at the
      stick dim, and rejects the rest. Both branches still fail overall, but for
      two different reasons, and neither is this lowering's to fix:

      - no stick-dim broadcaster: propagate_layouts.py refuses the operand
        combination outright, which is a clean compile error.
      - with a stick-dim broadcaster: the mask is computed CORRECTLY but carries
        the staggered EA, and the D2H copy-out ignores element_arrangement and
        reads the buffer as STANDARD, so the mask comes back PERMUTED with no
        error. That is a pre-existing backend defect in the copy-out path, not in
        any lowering: a staggered EA is legitimately consumed by a following
        graph (the EA is stamped on the live tensor and honoured on device), so
        the value itself is fine -- only the host readback is wrong. It is also
        not specific to comparisons; plain ``add``/``mul`` on the same operands
        hit it identically through stock Inductor promotion, as does a bare
        ``x.float()`` returned directly, which is why device numerics must be
        checked as ``.cpu().float()`` and never ``.float().cpu()``.

      Both branches are expect_fail in the tests.
    * int32 -> fp32 (int32tofp32) keeps the element byte size, so the EA is
      unchanged and the comparison runs entirely on device.
    * int32/int64 -> fp16 converts through fp32, and its fp32todl16 step makes
      the operand staggered, so it meets the STANDARD fp16 operand exactly as in
      the fp16 <-> fp32 case above.

    All-``torch.bool`` operands are returned unchanged, deliberately diverging
    from torch (which would promote them to fp32). A device bool is already stored
    in an fp16/fp32-width numeric format, so it compares directly; promoting it
    would insert a conversion that buys nothing and, from an fp16-layout bool,
    would be EA-changing. Comparisons involving a bool operand -- against another
    bool or against a numeric scalar -- agree with eager either way.
    """
    if all(t.get_dtype() == torch.bool for t in tensors):
        return torch.bool
    operand_dtype = _promoted_dtype(
        *(t.get_dtype() for t in tensors),
        kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,
    )
    return operand_dtype


def _lower_cmp_impl(x, y, pointwise_fn):
    """Convert both operands to a common float dtype, then apply pointwise_fn.

    The operand dtype is computed from the TENSOR operands only, and a Python
    scalar is then coerced to that dtype's kind (int -> float) rather than
    converted. This is a mechanical constraint, not a semantic choice:
    ``type_promotion_kind=None`` on the registration tells Inductor not to wrap
    scalars, so a scalar arrives as a bare Python number with no ``get_dtype``
    and ``to_dtype`` cannot be applied to it.

    Leaving it out of the promotion does not change the answer. A Python scalar is
    torch's weakest promotion category, so it never widens the tensor it is
    compared against, and for every dtype the backend supports the result is the
    same either way: fp16 tensor stays fp16 (``fp16_tensor <= 0.5`` is an fp16
    compare, as in eager), and int32/int64 land on fp32 from INT_TO_FLOAT alone.
    The lone exception is a bool tensor, where torch would promote to fp32 and
    _cmp_operand_dtype deliberately does not -- see its docstring.
    """
    tensors = [v for v in (x, y) if hasattr(v, "get_dtype")]

    operand_dtype = _cmp_operand_dtype(tensors)

    return pointwise_fn(
        _convert_to_dtype(x, operand_dtype), _convert_to_dtype(y, operand_dtype)
    )


def _is_host_cmp(x, y):
    """True when no tensor operand of a comparison lives on the Spyre device.

    enable_spyre_lowerings() overlays these lowerings on every node of a Spyre
    graph, including the host-side compare in the condition of each while loop
    that ``scan`` and ``for_each_tile`` lower to: Inductor's
    ``decompose_scan_to_while_loop`` keeps that loop's counter as a host int64
    scalar and tests ``counter < N``. The int -> float promotion exists only
    because Spyre has no integer compare. Applied to that host compare it would
    add a conversion the trip-count prover (``_extract_trip_count``) does not
    accept, so the stock lowering keeps it a single ``lt``.
    """
    devices = [v.get_device() for v in (x, y) if hasattr(v, "get_device")]
    return not any(d is not None and d.type == DEVICE_NAME for d in devices)


def _register_cmp_lowerings(aten_op, op_name: str):
    """Register .Tensor and .Scalar lowerings for one comparison op."""
    pw = _make_cmp_pointwise(op_name)
    aten_packet = getattr(torch.ops.aten, aten_op)
    # Inductor's own lowerings, captured before enable_spyre_lowerings() can
    # overlay them, so host-side compares keep stock CPU semantics.
    stock_tensor = lowering.lowerings[aten_packet.Tensor]
    stock_scalar = lowering.lowerings[aten_packet.Scalar]

    # override_return_dtype=torch.bool must be passed here as well as to
    # make_pointwise. register_spyre_lowering forwards it to Inductor's
    # process-global op_dtype_propagation_rules, and omitting it overwrites
    # torch's own rule for this op name with OpDtypeRule(None, None). That
    # registry is never restored -- unlike the lowering overlay, which
    # enable_spyre_lowerings() saves and restores -- so a missing override
    # breaks codegen for the cpp/triton backends in the same process, in
    # compiles that never touch Spyre at all.
    @register_spyre_lowering(
        aten_packet.Tensor,
        name=aten_op,
        type_promotion_kind=None,
        override_return_dtype=torch.bool,
        broadcast=False,
    )
    def _tensor(x, y):
        if _is_host_cmp(x, y):
            return stock_tensor(x, y)
        x, y = _broadcast_keeping_zero_dim_promotion(x, y)
        return _lower_cmp_impl(x, y, pw)

    @register_spyre_lowering(
        aten_packet.Scalar,
        name=aten_op,
        type_promotion_kind=None,
        override_return_dtype=torch.bool,
    )
    def _scalar(x, y):
        if _is_host_cmp(x, y):
            return stock_scalar(x, y)
        return _lower_cmp_impl(x, y, pw)

    return _tensor, _scalar


lower_eq_tensor, lower_eq_scalar = _register_cmp_lowerings("eq", "eq")
lower_ne_tensor, lower_ne_scalar = _register_cmp_lowerings("ne", "ne")
lower_lt_tensor, lower_lt_scalar = _register_cmp_lowerings("lt", "lt")
lower_le_tensor, lower_le_scalar = _register_cmp_lowerings("le", "le")
lower_gt_tensor, lower_gt_scalar = _register_cmp_lowerings("gt", "gt")
lower_ge_tensor, lower_ge_scalar = _register_cmp_lowerings("ge", "ge")


def _register_logical_lowering(aten_packet):
    """Register a two-operand logical op that converts its operands with to_dtype.

    The stock lowering converts them to bool with Inductor's own cast, which
    bypasses the test against zero in ``to_dtype``.
    """
    stock = lowering.lowerings[aten_packet.default]

    @register_spyre_lowering(
        aten_packet.default,
        name=aten_packet.__name__,
        type_promotion_kind=None,
        override_return_dtype=torch.bool,
    )
    def _logical(x, y):
        if _is_host_cmp(x, y):
            return stock(x, y)
        return stock(_convert_to_dtype(x, torch.bool), _convert_to_dtype(y, torch.bool))

    return _logical


lower_logical_and = _register_logical_lowering(torch.ops.aten.logical_and)
lower_logical_or = _register_logical_lowering(torch.ops.aten.logical_or)


@register_spyre_lowering(torch.ops.spyre.qfp8ch)
def lower_qfp8ch(x):
    """
    Lower qfp8ch operation - channel-wise FP8 format conversion.

    Pointwise format conversion only (no scaling).
    """

    fn = lowering.ops_wrapper(torch.ops.spyre.qfp8ch.__name__)
    x_loader = x.make_loader()

    def inner_fn(index):
        return fn(x_loader(index))

    pw = Pointwise.create(
        device=x.get_device(),
        dtype=torch.float8_e4m3fn,
        inner_fn=inner_fn,
        ranges=x.get_size(),
        origin_node=x.get_origin_node(),
        traceback=x.get_traceback(),
    )
    pw.realize()
    return pw


@register_spyre_lowering(torch.ops.spyre.qfp8wt)
def lower_qfp8wt(x):
    """
    Lower qfp8wt operation - weight FP8 format conversion.

    Pointwise format conversion only (no scaling).
    """

    fn = lowering.ops_wrapper(torch.ops.spyre.qfp8wt.__name__)
    x_loader = x.make_loader()

    def inner_fn(index):
        return fn(x_loader(index))

    pw = Pointwise.create(
        device=x.get_device(),
        dtype=torch.float8_e4m3fn,
        inner_fn=inner_fn,
        ranges=x.get_size(),
        origin_node=x.get_origin_node(),
        traceback=x.get_traceback(),
    )
    pw.realize()
    # The QFP8WT 2D stick pairs host dims -2 (K) and -1 (N), so the output must
    # be row-major [..., K, N]. Left flexible, ComputedBuffer.get_fill_order()
    # copies the stride order of a permuted input (e.g. k.transpose(-1, -2) in
    # attention), the stick lands on the wrong dim, and the layout _qfp8wt_stl
    # builds cannot be read by batchmatmulfp8. Same fix as the clone lowering.
    pw.freeze_layout_with_stride_order(
        ir.get_stride_order(ir.FlexibleLayout.contiguous_strides(pw.get_size()))
    )
    return pw


@register_spyre_lowering(torch.ops.spyre.quantscalepertokenfp8)
def lower_quantscalepertokenfp8(x, scale_ub=FP8_E4M3FN_MAX):
    """
    Lower quantscalepertokenfp8 as a Reduction operation.

    Maps to the deeptools ``quantscalepertokenfp8`` fused operator.
    Uses standard reduction inner_fn pattern like exx2 and mean.

    Constants forwarded to the deeptools operator:
    - mulConst: 1/scale_ub, passed as a float and FP16-encoded by generate_constant_info
    - clipMin: QUANTSCALEPERTOKENFP8_CLIP_MIN (1.1920928955078125e-07), float, FP16-encoded
    - clipMax: QUANTSCALEPERTOKENFP8_CLIP_MAX (float32 max), float, FP16-encodes to 32255 / 0x7DFF
    """
    if x.get_size() == [] or len(x.get_size()) < 1:
        raise ValueError(
            "quantscalepertokenfp8 requires input with at least 1 dimension "
            "(the hidden dim to reduce), got a scalar (ndim=0)."
        )

    # Validate scale_ub: must be a finite positive value whose reciprocal
    # (mulConst = 1/scale_ub) is representable as a non-zero SEN169_FP16 value.
    # SEN169_FP16 range mirrors FP16: [6.104e-5, 65504.0], so scale_ub must be
    # in [1/65504, 1/6.104e-5] i.e. [~1.53e-5, 16384.0].
    _fp16_max = torch.finfo(torch.float16).max  # 65504.0
    _fp16_tiny = torch.finfo(torch.float16).tiny  # 6.103515625e-05

    if not math.isfinite(scale_ub):
        raise ValueError(
            f"scale_ub must be a finite number, got {scale_ub}. "
            f"Typical value is FP8_E4M3FN_MAX ({FP8_E4M3FN_MAX})"
        )
    if scale_ub <= 0:
        raise ValueError(
            f"scale_ub must be positive, got {scale_ub}. "
            f"Typical value is FP8_E4M3FN_MAX ({FP8_E4M3FN_MAX})"
        )
    _mul_const_fp32 = 1.0 / scale_ub
    if _mul_const_fp32 > _fp16_max:
        raise ValueError(
            f"scale_ub={scale_ub} is too small: mulConst = 1/scale_ub = {_mul_const_fp32} "
            f"overflows FP16 (max {_fp16_max}). Minimum scale_ub is 1/{_fp16_max} ≈ {1.0 / _fp16_max:.3e}."
        )
    if _mul_const_fp32 < _fp16_tiny:
        raise ValueError(
            f"scale_ub={scale_ub} is too large: mulConst = 1/scale_ub = {_mul_const_fp32} "
            f"underflows FP16 (smallest normal {_fp16_tiny}). Maximum scale_ub is 1/{_fp16_tiny} = {1.0 / _fp16_tiny}."
        )

    # Get reduction parameters - use standard inner_fn
    kwargs = lowering._make_reduction_inner(
        x, axis=[-1], keepdims=True, dtype=x.get_dtype(), override_return_dtype=None
    )

    # Compute mulConst as 1/scale_ub (will be FP16-encoded by generate_constant_info)
    mul_const = 1.0 / scale_ub

    op_info = {
        "constants": {
            "mulConst": mul_const,  # Float, FP16-encoded by generate_constant_info
            "clipMin": QUANTSCALEPERTOKENFP8_CLIP_MIN,  # Float, FP16-encoded by generate_constant_info
            "clipMax": QUANTSCALEPERTOKENFP8_CLIP_MAX,  # Float, FP16-encodes to 32255 (SEN169_FP16 max)
        },
    }

    # Use same pattern as exx2 - pass all kwargs including inner_fn
    result = SpyreReduction.create(
        reduction_type=QUANTSCALEPERTOKENFP8_OP, input_node=x, op_info=op_info, **kwargs
    )

    result.realize()
    return result


@register_spyre_lowering(
    torch.ops.aten.prod.dim_int,
    type_promotion_kind=None,
)
def lower_prod_dim(x, dim, keepdim=False):
    # The hardware prod reduction has no integer kernel; with_int_as_float32
    # runs it in fp32 and casts the output to int64, as torch.prod promotes
    # every integer input to it.
    def _prod_dim_impl(x):
        kwargs = lowering._make_reduction_inner(
            x, axis=[dim], keepdims=keepdim, dtype=x.dtype, override_return_dtype=None
        )
        result = Reduction.create(reduction_type="prod", input_node=x, **kwargs)
        result.realize()
        return result

    return with_int_as_float32(_prod_dim_impl, x, out_dtype=torch.int64)


def _realized_fp16_to_bool(x):
    """Cast to bool an fp16 buffer realized inside a lowering.

    The cast is two compares. split_multi_ops cannot split them once they are fused
    over a buffer that has no FX node, so the first one gets its own buffer.
    """
    is_zero = lower_eq_scalar(x, 0)
    is_zero.realize()
    return lower_eq_scalar(is_zero, 0)


@register_spyre_lowering(torch.ops.aten.any.dim, type_promotion_kind=None)
@register_spyre_lowering(torch.ops.aten.any.dims, type_promotion_kind=None)
def lower_any_dim(x, dim, keepdim=False):
    x = to_dtype(x, torch.float16)
    x.realize()

    # Handle both single dimension and tuple of dimensions
    axis = [dim] if isinstance(dim, int) else list(dim)

    kwargs = lowering._make_reduction_inner(
        x, axis=axis, keepdims=keepdim, dtype=x.dtype, override_return_dtype=None
    )
    result = Reduction.create(
        reduction_type=ABSMAX_OP,
        input_node=x,
        **kwargs,
    )
    result.realize()
    return _realized_fp16_to_bool(result)


@register_spyre_lowering(torch.ops.aten.any.default, type_promotion_kind=None)
def lower_any_def(x):
    x = to_dtype(x, torch.float16)
    x.realize()
    kwargs = lowering._make_reduction_inner(
        x, axis=None, keepdims=None, dtype=x.dtype, override_return_dtype=None
    )
    result = Reduction.create(
        reduction_type=ABSMAX_OP,
        input_node=x,
        **kwargs,
    )
    result.realize()
    return _realized_fp16_to_bool(result)


# ============================================================================
# Direct c10d Lowerings
# ============================================================================
# These mirror torch/_inductor/comm_lowering.py: nodes are built with the
# upstream _CollectiveKernel factories (create_inplace / create_out_of_place /
# create_wait), and only codegen is Spyre-specific (see SpyreCollectiveKernel).
# spyre-comms only supports single-tensor WSIs, so coalesced variants are
# decomposed into per-tensor collectives; the C++ wsi_cache_ deduplicates plans
# for same-shaped tensors.
_c10d = torch.ops._c10d_functional


def _realize_collective_input(tensor):
    # Views can retain their base allocation's padded descriptor. A copy
    # obtains a finalized device layout for exactly the contributed elements.
    if isinstance(tensor.data, ir.BaseView):
        tensor = ir.ExternKernel.copy_input(tensor)
    tensor.realize()
    return tensor


@register_spyre_lowering(_c10d.broadcast.default)
def lower_c10d_broadcast(tensor, src_rank, group_name):
    """Out-of-place broadcast: broadcast_run writes a fresh output tensor."""
    logger.debug(
        "Lowering _c10d_functional.broadcast (src_rank=%s, group_name='%s')",
        src_rank,
        group_name,
    )
    tensor = _realize_collective_input(tensor)
    return ir.TensorBox.create(
        BroadcastKernel.create_out_of_place(
            _c10d.broadcast.default, tensor, src_rank, group_name
        )
    )


@register_spyre_lowering(_c10d.wait_tensor.default)
def lower_c10d_wait_tensor(tensor):
    """Block until the collective producing *tensor* completes.

    The wait mutates *tensor*, so returning it orders every later reader after
    the wait.  When the collective operated on a materialized view (copy-back
    case), the result is written back to the original mutation target.
    """
    logger.debug("Lowering _c10d_functional.wait_tensor")
    tensor.realize()
    producer = get_copy_back_producer(tensor)
    if producer is not None and producer.copy_back_result is not None:
        return copy_back_view(tensor, producer, producer.copy_back_result)
    if producer is None:
        WaitKernel.create_wait(_c10d.wait_tensor.default, tensor)
    else:
        # Even a wait on a slice must complete and copy back the entire
        # in-place contribution, so wait on the full temporary buffer.
        result = ir.TensorBox(ir.StorageBox(producer))
        WaitKernel.create_wait(_c10d.wait_tensor.default, result)
        target = lowering.mutate_to(producer.mutation_target, result)
        producer.copy_back_result = target
        return copy_back_view(tensor, producer, target)
    return tensor


def _all_gather(tensor, group_size, group_name):
    tensor = _realize_collective_input(tensor)
    return ir.TensorBox.create(
        AllGatherKernel.create_out_of_place(
            _c10d.all_gather_into_tensor.default, tensor, group_size, group_name
        )
    )


@register_spyre_lowering(_c10d.all_gather_into_tensor.default)
def lower_c10d_all_gather(tensor, group_size, group_name):
    """Out-of-place all_gather: output shape[0] = input.shape[0] * group_size."""
    logger.debug(
        "Lowering _c10d_functional.all_gather_into_tensor "
        "(group_size=%s, group_name='%s')",
        group_size,
        group_name,
    )
    return _all_gather(tensor, group_size, group_name)


@register_spyre_lowering(_c10d.all_to_all_single.default)
def lower_c10d_all_to_all_single(
    tensor, output_split_sizes, input_split_sizes, group_name
):
    """Out-of-place all_to_all along dim 0, with even or uneven splits.

    Slice j (``input_split_sizes[j]`` rows) of this rank's input goes to rank
    j; the output concatenates, by source rank, the ``output_split_sizes[j]``
    rows received from rank j, so its dim 0 is ``sum(output_split_sizes)``.
    Only static splits are supported.  Device-layout and alignment limits are
    checked at codegen (``AllToAllKernel``); that the splits agree across ranks
    is checked by spyre-comms when the plan is built.
    """
    group_size = len(input_split_sizes)
    if group_size == 0 or len(output_split_sizes) != group_size:
        raise Unsupported(
            "all_to_all_single: input/output split lists must be non-empty and "
            f"of equal length (input_split_sizes={input_split_sizes}, "
            f"output_split_sizes={output_split_sizes})"
        )
    splits = [*input_split_sizes, *output_split_sizes]
    if not all(isinstance(s, (int, sympy.Integer)) for s in splits):
        raise Unsupported(
            "all_to_all_single: split sizes must be static integers "
            f"(input_split_sizes={input_split_sizes}, "
            f"output_split_sizes={output_split_sizes})"
        )
    input_split_sizes = [int(s) for s in input_split_sizes]
    output_split_sizes = [int(s) for s in output_split_sizes]
    dim0 = tensor.get_size()[0]
    if any(s < 0 for s in splits) or sum(input_split_sizes) != dim0:
        raise Unsupported(
            "all_to_all_single: split sizes must be non-negative and "
            f"input_split_sizes must sum to dim 0 (input_split_sizes="
            f"{input_split_sizes}, output_split_sizes={output_split_sizes}, "
            f"dim0={dim0})"
        )

    logger.debug(
        "Lowering _c10d_functional.all_to_all_single (input_split_sizes=%s, "
        "output_split_sizes=%s, group_name='%s')",
        input_split_sizes,
        output_split_sizes,
        group_name,
    )
    tensor = _realize_collective_input(tensor)
    return ir.TensorBox.create(
        AllToAllKernel.create_out_of_place(
            _c10d.all_to_all_single.default,
            tensor,
            output_split_sizes,
            input_split_sizes,
            group_name,
        )
    )


@register_spyre_lowering(_c10d.all_gather_into_tensor_coalesced.default)
def lower_c10d_all_gather_coalesced(tensors, group_size, group_name):
    """Decompose coalesced all_gather into per-tensor all_gather calls."""
    return [_all_gather(t, group_size, group_name) for t in tensors]


def _reduce_scatter(tensor, reduce_op, group_size, group_name):
    """Stage the input so each rank's dim-0 chunk is one contiguous device slab.

    spyre-comms splits the flat device buffer into ``group_size`` equal
    contiguous slabs; it has no strided or per-rank-list variant.  Under the
    default stick layout host dim 0 sits next to the stick dim, so the slab
    rank ``r`` receives is not ``chunk(0)[r]`` (see #4273).

    Instead, collapse the input to ``(g, A, B)`` -- ``B`` the stick (last) dim,
    ``A`` everything else of one rank's chunk -- and materialize it as
    ``(A, g, B)``.  Its default device layout is ``[g, ceil(B/stick), A,
    stick]``: ``g`` is outermost and each slab is exactly the default device
    image of an ``(A, B)`` tensor, which is what ``reducescatter_run``
    allocates for the output.  The result is then viewed back to
    ``(size(0) // g, *size[1:])``.  ``ReduceScatterKernel.codegen`` checks the
    committed layout, so a different one raises instead of scattering wrong
    elements.

    The staging copy is needed only because spyre-comms splits a flat buffer;
    it can go once spyre-comms offers a strided or per-rank-list
    reduce-scatter.
    """
    sizes = [V.graph.sizevars.guard_int(s) for s in tensor.get_size()]
    if not sizes:
        raise Unsupported("reduce_scatter requires an input with at least 1 dim")
    if sizes[0] % group_size != 0:
        raise Unsupported(
            f"reduce_scatter: input dim 0 ({sizes[0]}) must be divisible by "
            f"group_size ({group_size})"
        )
    out_sizes = [sizes[0] // group_size, *sizes[1:]]
    stick_dim = out_sizes[-1]
    a_dim = math.prod(out_sizes) // stick_dim
    if len(sizes) == 1 and stick_dim % get_elem_in_stick(tensor.get_dtype()) != 0:
        # The staged (1, g, B) layout itself is fine (e.g. (1, 2, 50) ->
        # [2, 1, 1, 64], one padded stick per rank).  The limit is the staging
        # clone: it splits the 1-D input's stick dim at a non-stick boundary,
        # and the stick index 50*d0 + d1 is not a supported stick expression.
        # TODO: support by padding each rank's chunk to whole sticks.
        raise Unsupported(
            f"reduce_scatter: 1-D per-rank chunk ({stick_dim}) must be a "
            f"multiple of the stick size "
            f"({get_elem_in_stick(tensor.get_dtype())})"
        )

    staged = lowering.view(tensor, [group_size, a_dim, stick_dim])
    staged = lowering.permute(staged, [1, 0, 2])
    # Spyre's clone freezes the contiguous stride order (upstream ignores it).
    staged = clone(staged, memory_format=torch.contiguous_format)
    staged.realize()

    result = ir.TensorBox.create(
        ReduceScatterKernel.create_staged(
            staged, reduce_op, group_size, group_name, [a_dim, stick_dim]
        )
    )
    return lowering.view(result, out_sizes)


@register_spyre_lowering(_c10d.reduce_scatter_tensor.default)
def lower_c10d_reduce_scatter(tensor, reduce_op, group_size, group_name):
    """Out-of-place reduce_scatter: output shape[0] = input.shape[0] // group_size."""
    logger.debug(
        "Lowering _c10d_functional.reduce_scatter_tensor "
        "(reduce_op=%s, group_size=%s, group_name='%s')",
        reduce_op,
        group_size,
        group_name,
    )
    return _reduce_scatter(tensor, reduce_op, group_size, group_name)


@register_spyre_lowering(_c10d.reduce_scatter_tensor_coalesced.default)
def lower_c10d_reduce_scatter_coalesced(tensors, reduce_op, group_size, group_name):
    """Decompose coalesced reduce_scatter into per-tensor reduce_scatter calls."""
    return [_reduce_scatter(t, reduce_op, group_size, group_name) for t in tensors]


def _all_reduce_inplace(tensor, reduce_op, group_name):
    mutation_target = tensor if isinstance(tensor.data, ir.BaseView) else None
    tensor = _realize_collective_input(tensor)
    AllReduceKernel.create_inplace(
        _c10d.all_reduce_.default, tensor, reduce_op, group_name
    )
    if mutation_target is not None:
        # Tag the temporary buffer the kernel mutates; the wait lowering finds
        # it through the waited tensor's alias chain and copies it back.
        buf = tensor.data
        while isinstance(buf, (ir.MutableBox, ir.BaseView)):
            buf = buf.data
        buf.mutation_target = mutation_target
        buf.copy_back_result = None
    return tensor


@register_spyre_lowering(_c10d.all_reduce.default)
def lower_c10d_all_reduce(tensor, reduce_op, group_name):
    """Functional all_reduce, lowered as all_reduce_ on a clone of the input.

    Inductor's reinplace pass already rewrites all_reduce to all_reduce_ when
    the input is not needed afterwards, so reaching this lowering means the
    input must be preserved.
    """
    logger.debug(
        "Lowering _c10d_functional.all_reduce (reduce_op=%s, group_name='%s')",
        reduce_op,
        group_name,
    )
    return _all_reduce_inplace(clone(tensor), reduce_op, group_name)


@register_spyre_lowering(_c10d.all_reduce_.default)
def lower_c10d_all_reduce_inplace(tensor, reduce_op, group_name):
    """In-place all_reduce_ (produced by the reinplace pass)."""
    logger.debug(
        "Lowering _c10d_functional.all_reduce_ (reduce_op=%s, group_name='%s')",
        reduce_op,
        group_name,
    )
    return _all_reduce_inplace(tensor, reduce_op, group_name)


@register_spyre_lowering(_c10d.all_reduce_coalesced.default)
def lower_c10d_all_reduce_coalesced(tensors, reduce_op, group_name):
    """Decompose coalesced all_reduce into per-tensor all_reduce_ on clones."""
    return [_all_reduce_inplace(clone(t), reduce_op, group_name) for t in tensors]


@register_spyre_lowering(_c10d.all_reduce_coalesced_.default)
def lower_c10d_all_reduce_coalesced_inplace(tensors, reduce_op, group_name):
    """In-place variant of the coalesced all_reduce decomposition."""
    return [_all_reduce_inplace(t, reduce_op, group_name) for t in tensors]
