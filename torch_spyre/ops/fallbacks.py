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


# How to add a CPU fallback operator:
#
# Step 1. Check if the target operator has a default decomposition.
#    - If yes, verify whether the decomposition expands into sub-ops that:
#        * Can be compiled, OR
#        * Correctly fall back to CPU.
#      If both conditions hold, no further action is needed.
#
#    - If some sub-ops cannot compile or fall back to CPU:
#        * Option A: Proceed to Step 2.
#        * Option B: Repeat Step 1 for each unsupported sub-op.
#
#    Example:
#      aten.arange decomposes into prims.iota, which only supports integer
#      dtypes. This requires int-to-float conversion, which Spyre does not
#      fully support yet. In this case, disable the default decomposition.
#      See: https://github.com/pytorch/pytorch/blob/v2.9.1/torch/_refs/__init__.py#L5124-L5222
#
# Step 2. Define an eager CPU fallback in: torch_spyre/fallbacks.py
#
#    Example:
#    @register_fallback([aten.tril.default, aten.tril.out])
#    def spyre__tril(input, **kwargs):
#        return torch.tril(input, **kwargs)
#
#    Note: You can identify the ATen operator name (e.g., aten.tril.default) by:
#      * torch.ops.aten.tril.overloads() # lists overloads like ['default', 'out']
#      * torch.ops.aten.tril.default     # OpOverload object for 'default'
#      * torch.ops.aten.tril._schema     # shows the dispatcher schema


import functools
import os
import warnings

import torch
from torch._ops import OpOverload, OpOverloadPacket

from typing import Union

from torch_spyre.constants import DEVICE_NAME

from .warning_types import FallbackWarning

aten = torch._ops.ops.aten

fallback_ops = list()


warnings.simplefilter("once", FallbackWarning)
_warn_skips = (
    os.path.dirname(__file__),
    os.path.dirname(torch.__file__),
    torch._inductor.runtime.cache_dir_utils.cache_dir(),
)


def warn_fallback(op, fallback_device="cpu"):
    warnings.warn(
        f"{op} is falling back to {fallback_device}",
        category=FallbackWarning,
        skip_file_prefixes=_warn_skips,
    )


def _get_op_overloads(
    ops: Union[OpOverloadPacket, OpOverload, list[Union[OpOverload, OpOverloadPacket]]],
) -> list[OpOverload]:
    result = []
    if isinstance(ops, list):
        for op in ops:
            result.extend(_get_op_overloads(op))
        return result

    if isinstance(ops, OpOverloadPacket):
        result.extend([getattr(ops, op) for op in ops.overloads()])
    else:
        result.append(ops)

    return result


def register_fallback(ops, device="cpu", on_device=None):
    """
    Decorator to register a CPU-fallback kernel for each op.

    - If `on_device` is given, it is called first with the op's arguments; its
      result is returned unless it is `NotImplemented`, in which case the op
      falls back as below. Use it to keep the cases Spyre can run on the device.

    - Moves all tensor inputs to the fallback device (default: CPU) before calling
      the wrapped function.
    - Executes the function on the fallback device, then returns the result on the
      target Spyre device.
    - If `out=` is provided, allocates a buffer tensor on the fallback device and
      copies the result into the `out` tensor.

    Target Spyre device resolution:
      - If `device=` is specified: treat it as the target device
      - Otherwise infer from tensor inputs; if none exist, use `torch.get_default_device()`

    Example:
        @register_fallback(["aten::op1", "aten::op1.out"]):
        def spyre_op1(input1, input2, **kwargs):
            return torch.op1(input1, input2, **kwargs)
    """

    fallback_device = torch.device(device)

    def _is_tensor(x):
        return isinstance(x, torch.Tensor)

    def _ensure_device(args, kwargs):
        # If `device=` was explicitly specified, use it as the target Spyre device
        spyre_device = kwargs.get("device")
        if spyre_device is not None:
            kwargs["device"] = fallback_device
            return torch.device(spyre_device)

        # Infer the target Spyre device from tensor inputs
        devices = {a.device for a in (*args, *kwargs.values()) if _is_tensor(a)}

        if not devices:
            # No tensor inputs and no 'device=' provided
            kwargs["device"] = fallback_device
            return torch.get_default_device()

        if len(devices) > 1:
            # Unlike eager._check_same_device, no CPU-scalar exemption: fallback ops always move tensors to one resolved device.
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but found: {devices}"
            )

        return devices.pop()

    def _move_tensors(args, kwargs):
        # Cache moved tensors to preserve aliasing and avoid redundant moves
        memo = {}

        def _move(t):
            key = id(t)
            moved = memo.get(key)
            if moved is None:
                # Preserve dtype when moving to fallback device
                moved = t.to(device=fallback_device, dtype=t.dtype)
                memo[key] = moved
            return moved

        for i, v in enumerate(args):
            if _is_tensor(v):
                args[i] = _move(v)

        for k, v in kwargs.items():
            if k != "out" and _is_tensor(v):
                kwargs[k] = _move(v)

        # Prepare `out` buffer on the fallback device; reuse alias if already moved
        out = kwargs.get("out")
        if out is not None:
            moved = memo.get(id(out))
            if moved is None:
                moved = torch.empty_like(out, device=fallback_device)
            kwargs["out"] = moved

    def _fallback(fn, *args, **kwargs):
        # Make args mutable
        args = list(args)

        # Validate 'out='
        out = kwargs.get("out")
        if out is not None and not _is_tensor(out):
            raise TypeError(f"argument 'out' must be Tensor, not {type(out)}")

        # Resolve the target Spyre device, and update 'device=' if necessary
        spyre_device = _ensure_device(args, kwargs)

        # Move input tensors to the fallback device
        _move_tensors(args, kwargs)

        # Compute on the fallback device
        fallback_result = fn(*args, **kwargs)

        # If 'out=' was specified, copy result into it
        if out is not None:
            out.copy_(fallback_result)
            return out

        # Otherwise, return result moved to the target Spyre device
        # Handle both single tensor and tuple/list of tensors
        def _move_to_spyre(result):
            if isinstance(result, (tuple, list)):
                # Handle tuple/list of tensors (e.g., torch.max returns (values, indices))
                moved = [_move_to_spyre(item) for item in result]
                # Preserve the original type (tuple or list)
                return type(result)(moved)

            return result.to(spyre_device)

        return _move_to_spyre(fallback_result)

    def _decorator(fn):
        for op in ops:

            @functools.wraps(fn)
            def _wrapped(*args, **kwargs):
                if on_device is not None:
                    result = on_device(*args, **kwargs)
                    if result is not NotImplemented:
                        return result
                warn_fallback(op, fallback_device)
                return _fallback(fn, *args, **kwargs)

            fallback_ops.append(op)

            torch.library.register_kernel(op, ["spyre"])(_wrapped)
        return fn

    return _decorator


def register_fallback_default(ops):
    for op in _get_op_overloads(ops):
        register_fallback([op])(op)


#  CPU-fallback eager operators

register_fallback_default(
    [
        aten.isin,
        aten.bitwise_xor.Tensor,
        aten.bitwise_xor.Tensor_out,
        aten.where.default,
    ]
)


def _bitwise_or_on_device(input, other, *, out=None):
    """Run ``bitwise_or`` of two bool Spyre tensors on the device.

    Eager ``bitwise_or_`` computes through ``bitwise_or.Tensor_out`` with
    ``out=self``. On the CPU path the result is copied back into ``self``, and
    when ``self`` is an fp32 comparison result (an IEEE_FP32-format bool) that
    host-to-device copy is refused. Every other case still falls back.
    """
    tensors = (input, other) if out is None else (input, other, out)
    if not all(
        isinstance(t, torch.Tensor)
        and t.dtype is torch.bool
        and t.device.type == DEVICE_NAME
        for t in tensors
    ):
        return NotImplemented
    # A bool takes the device format of the operands it came from (64 per stick
    # from fp16, 32 from fp32), and the device cannot combine two formats. The
    # CPU path can, so a mixed pair still falls back.
    if len({t.device_tensor_layout().device_dtype for t in tensors}) != 1:
        return NotImplemented
    # The device kernel is compiled on first use, which cannot happen inside
    # no_dispatch() or nested-compile tracing (see spyre__copy_from in eager.py).
    from torch._dynamo.eval_frame import _is_eager_on_nested_compile

    if (
        torch._C._dispatch_tls_is_dispatch_key_excluded("Python")
        or _is_eager_on_nested_compile()
    ):
        return NotImplemented
    from torch_spyre._inductor.decompositions import spyre_bool_bitwise_or

    return spyre_bool_bitwise_or(input, other, out=out)


for _op in (aten.bitwise_or.Tensor, aten.bitwise_or.Tensor_out):
    register_fallback([_op], on_device=_bitwise_or_on_device)(_op)


# Manually append to fallback_ops: register_fallback cannot be used here because
# normal_ is an in-place op — register_fallback is designed for out-of-place ops
# and would leave the original Spyre tensor unfilled.
# The kernel itself is registered in eager.py.
fallback_ops.append(aten.normal_.default)
fallback_ops.append(getattr(aten.random_, "from"))


@register_fallback(["spyre::histc_cpu"])
def spyre__histc_cpu(input, bins, min, max, **kwargs):
    """
    CPU fallback for torch.histc on inputs spyre_histc keeps off the device.
    """
    return torch.ops.spyre.histc_cpu(input, bins, min, max)


@register_fallback(["spyre::max_dim_int64_fallback"])
def spyre__max_dim_int64_fallback(input, dim, keepdim=False, **kwargs):
    """
    CPU fallback for torch.max(input, dim) when input is int64.
    """
    return torch.max(input, dim=dim, keepdim=keepdim, **kwargs)


@register_fallback(["spyre::min_dim_int64_fallback"])
def spyre__min_dim_int64_fallback(input, dim, keepdim=False, **kwargs):
    """
    CPU fallback for torch.min(input, dim) when input is int64.
    """
    return torch.min(input, dim=dim, keepdim=keepdim, **kwargs)


@register_fallback(["spyre::max_default_int64_fallback"])
def spyre__max_default_int64_fallback(input, **kwargs):
    """
    CPU fallback for torch.max(input) when input is int64.

    Returns a scalar (0D) tensor containing the maximum value.
    This avoids recursive decomposition by directly calling torch.max on CPU.
    """
    return torch.max(input, **kwargs)
