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

"""Optimal weight layout utilities for loading models onto Spyre.

Transfers ``nn.Linear`` weights to Spyre with an optimal device layout:

* **FP16/BF16 weights** use ``dim_order=[1, 0]`` in ``SpyreTensorLayout``,
  which tells the DMA engine to stickify along host dim-0 (out_features)
  instead of the default last dim (in_features).  Because ``aten.linear``
  decomposes to ``matmul(input, weight.T)``, stickifying out_features at
  DMA time means layout propagation sees a zero-cost match after the
  transpose — no ``ReStickify`` required.

* **Pre-quantized FP8 weights** (``torch.float8_e4m3fn``) use
  ``dim_order=[0, 1]`` (identity order) with ``ElementArrangement.QFP8WT``
  and a 2D stick ``[2, 64]`` (KERNEL layout).  The ``_scaled_mm`` path does
  not transpose the weight, so the compiler's ``_qfp8wt_stl`` propagation
  function generates the same identity ``dim_order=[0, 1]``.  Using ``[0, 1]``
  here ensures the DMA-produced ``stride_map`` matches what the compiler
  expects — no ``ReStickify`` required.

``nn.Embedding`` tables are instead read as a gather (indexed by token id
along the vocab/leading dim), so they get a gather-optimal "indirect
access" layout -- vocab dim outermost, hidden dim split into sticks --
rather than the matmul or default layout.

Pre-quantized FP8 ``nn.Linear`` weights (``torch.float8_e4m3fn``) can be
loaded directly into a KERNEL layout with 2D stick ``[2, 64]`` and
``ElementArrangement.QFP8WT``, bypassing any runtime ``qfp8wt`` quantization
step and feeding ``_scaled_mm`` directly.

Critically, the tensor's PyTorch shape stays ``(out, in)`` -- only the
*device* layout changes. This means:

  * ``nn.Linear.forward`` works unmodified
  * ``F.linear`` / ``aten.linear`` works unmodified. The Spyre
    decomposition still does ``weight.transpose(-1, -2)`` (a metadata-
    only op), and the Spyre layout propagation engine recognizes the
    stickification matches the matmul's needs -- no restickify cost.
  * Models loaded with this utility are drop-in compatible with all
    existing inference paths.

Resolves:
  * Issue #1339 (optimal weight layout for Spyre)

Usage::

    # Explicit (FP16 model):
    from torch_spyre.model_utils import load_model_to_spyre
    load_model_to_spyre(model)

    # Pre-quantized FP8 model:
    from torch_spyre.model_utils import load_fp8_model_to_spyre
    load_fp8_model_to_spyre(model)

    # Transparent for any code that uses .to("spyre"):
    from torch_spyre.model_utils import patch_module_to_for_spyre
    patch_module_to_for_spyre()
    model.to("spyre")

``load_model_to_spyre`` is built from a per-tensor API that a loader uploading
each tensor as it reads it can share: ``upload_thread_count``,
``start_upload_thread``, ``module_overrides_apply``, ``module_tensor_layout``,
``upload_module_tensor`` and ``install_module_tensor`` (issue #7239).
"""

import functools
import os
import warnings
from collections import deque
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Literal, NamedTuple, get_args

import torch
from torch import nn

from torch_spyre._C import (
    DataFormats,
    ElementArrangement,
    SpyreTensorLayout,
    copy_tensor,
    current_device,
    get_device_dtype,
    get_stream_from_pool,
    set_current_stream,
    set_device,
    spyre_empty_with_layout,
)
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._runtime import ensure_runtime_initialized
from torch_spyre.constants import DEVICE_NAME

logger = get_inductor_logger("model_utils")

# Most of the time of a weight upload is spent on the host, turning the data
# into the device format. copy_tensor lets go of the GIL while it works, so
# load_model_to_spyre can upload several tensors at the same time from a few
# threads. Each thread takes a stream from the pool of 32, and a stream may get
# work from only one thread, so the count stays well below that.
_DEFAULT_UPLOAD_THREADS = 8
_MAX_UPLOAD_THREADS = 16


def _ensure_spyre_runtime() -> None:
    """Ensure Spyre runtime is up before calling DMA helpers from _C."""
    ensure_runtime_initialized()


def _validate_target_dtype(dtype: torch.dtype) -> None:
    """Raise early if ``dtype`` has no Spyre device representation."""
    if get_device_dtype(dtype) == DataFormats.INVALID:
        raise ValueError(
            f"dtype {dtype} has no Spyre device representation. "
            f"See torch_spyre._C.DataFormats for the list of supported "
            f"formats, or torch_spyre._inductor.dtype_ops.DtypeOpTable "
            f"for the conversion pairs."
        )


def _device_dtype_for(tensor: torch.Tensor, dtype: torch.dtype | None) -> torch.dtype:
    """The torch dtype ``tensor`` gets on Spyre when ``dtype`` is asked for.

    As in ``nn.Module.to``, ``dtype`` applies to floating-point and complex
    tensors only; any other tensor (integer, bool) keeps its own dtype.
    """
    if dtype is not None and (tensor.is_floating_point() or tensor.is_complex()):
        return dtype
    return tensor.dtype


def _normalize_spyre_device(
    device: torch.device | str | int | None,
) -> torch.device | None:
    """Initialize Spyre and normalize a DMA helper's destination device."""
    _ensure_spyre_runtime()
    if device is None:
        return None
    target = (
        torch.device(DEVICE_NAME, device)
        if isinstance(device, int)
        else torch.device(device)
    )
    if target.type != DEVICE_NAME:
        raise ValueError(f"Expected a Spyre destination, got {target}")
    return target


# --- DMA helpers -----------------------------------------------------


def _dma_to_spyre_default(
    cpu_tensor: torch.Tensor,
    target_dtype: torch.dtype | None = None,
    *,
    device: torch.device | str | int | None = None,
) -> torch.Tensor:
    """Transfer a CPU tensor to Spyre with the default layout.

    Used for non-Linear-weight tensors (biases, embeddings, layer norm
    parameters, buffers). Stickifies along the last dimension.
    """
    device = _normalize_spyre_device(device)
    if not cpu_tensor.is_contiguous():
        cpu_tensor = cpu_tensor.contiguous()
    dev_dtype = target_dtype if target_dtype is not None else cpu_tensor.dtype
    layout = SpyreTensorLayout(list(cpu_tensor.shape), dev_dtype)
    dst = spyre_empty_with_layout(
        cpu_tensor.size(), cpu_tensor.stride(), dev_dtype, layout, device=device
    )
    copy_tensor(cpu_tensor, dst, non_blocking=False)
    return dst


def _dma_to_spyre_dim_order_swapped(
    weight: torch.Tensor,
    target_dtype: torch.dtype | None = None,
    *,
    device: torch.device | str | int | None = None,
) -> torch.Tensor:
    """Transfer a 2D Linear weight to Spyre with dim_order=[1, 0].

    The host tensor shape ``(out_features, in_features)`` is preserved
    on the device, but the data is stickified along ``out_features``
    (dim 0) rather than the default ``in_features`` (dim 1). This
    matches the layout Spyre needs for efficient matmul and avoids
    both a CPU transpose and a device-side restickify.

    Caller must ensure ``weight.ndim == 2``.
    """
    assert weight.ndim == 2, "dim_order=[1,0] path is for 2D weights only"
    device = _normalize_spyre_device(device)

    if not weight.is_contiguous():
        weight = weight.contiguous()
    dev_dtype = target_dtype if target_dtype is not None else weight.dtype
    layout = SpyreTensorLayout(
        list(weight.shape),  # host_size: (out, in)
        list(weight.stride()),  # host_strides: row-major
        dev_dtype,
        [1, 0],  # dim_order: stick on dim-0 = out_features
    )
    dst = spyre_empty_with_layout(
        weight.size(), weight.stride(), dev_dtype, layout, device=device
    )
    copy_tensor(weight, dst, non_blocking=False)
    return dst


def _embedding_stick_size(
    weight: torch.Tensor, dev_dtype: torch.dtype, warn: bool = True
) -> int | None:
    """Elements per stick, if they tile the hidden dim of the 2D ``weight``;
    otherwise return None, with a warning if ``warn``."""
    d = weight.shape[1]
    # elems_per_stick is dtype-aware (64 at fp16/bf16, 32 at fp32), so query it
    # rather than hardcoding a stick size.
    eps = SpyreTensorLayout(list(weight.shape), dev_dtype).elems_per_stick()
    if d % eps == 0:
        return eps
    if warn:
        warnings.warn(
            f"Embedding hidden dim {d} is not a multiple of the Spyre stick "
            f"size {eps} for dtype {dev_dtype}; falling back to the default "
            "layout (no gather optimization) for this embedding table.",
            # Point at the first caller outside torch_spyre: the walk is
            # recursive, so a fixed stacklevel would land inside it.
            skip_file_prefixes=(os.path.dirname(__file__) + os.sep,),
        )
    return None


def _dma_to_spyre_indirect_access(
    weight: torch.Tensor,
    target_dtype: torch.dtype | None = None,
    *,
    device: torch.device | str | int | None = None,
) -> torch.Tensor | None:
    """Transfer a 2D ``nn.Embedding`` table to Spyre with a gather-optimal layout.

    An embedding table is read as a gather (indexed by token id along the
    vocab/leading dim), not a matmul, so it wants a different device layout
    than the row-major matmul weights: the vocab dim outermost and the hidden
    dim split into stick-sized blocks, i.e. device dims
    ``[rows, D // eps, eps]`` where ``eps`` is the elements-per-stick for the
    device dtype. This is the "indirect access" layout the gather source
    needs (indexed dim outermost); see the tensors-and-layouts docs.

    Uses the 3-arg device-dims ``SpyreTensorLayout`` overload with the *device*
    dtype (``get_device_dtype``), not the host ``torch.dtype``.

    Requires ``D % eps == 0``; otherwise the sticks can't tile the hidden dim,
    so we warn and return ``None`` to signal the caller to fall back to the
    default layout, which still loads and runs, just without the gather
    optimization.

    Caller must ensure ``weight.ndim == 2``.
    """
    assert weight.ndim == 2, "indirect-access path is for 2D embedding tables only"
    device = _normalize_spyre_device(device)

    if not weight.is_contiguous():
        weight = weight.contiguous()
    dev_dtype = target_dtype if target_dtype is not None else weight.dtype

    rows, d = weight.shape
    eps = _embedding_stick_size(weight, dev_dtype)
    if eps is None:
        return None

    layout = SpyreTensorLayout(
        [rows, d // eps, eps],  # device_size: vocab dim outermost
        [d, eps, 1],  # stride_map
        get_device_dtype(dev_dtype),
        {(0,): rows, (1, 2): d},  # valid_elements
    )
    dst = spyre_empty_with_layout(
        weight.size(), weight.stride(), dev_dtype, layout, device=device
    )
    copy_tensor(weight, dst, non_blocking=False)
    return dst


def _dma_to_spyre_fp8_kernel(
    weight: torch.Tensor,
) -> torch.Tensor:
    """Transfer a pre-quantized FP8 weight to Spyre with KERNEL layout.

    Creates a KERNEL tensor with 2D stick layout ``[2, 64]`` and
    ``ElementArrangement.QFP8WT`` for use with ``_scaled_mm``.

    This is for pre-quantized ``torch.float8_e4m3fn`` weights loaded from
    model checkpoints (e.g. ``granite-3.3-8b-instruct-fp8``).  It creates
    the optimal device layout for FP8 matrix multiplication without requiring
    any runtime ``qfp8wt`` quantization overhead.

    Caller must ensure ``weight.ndim == 2`` and
    ``weight.dtype == torch.float8_e4m3fn``.
    """
    assert weight.ndim == 2, "FP8 KERNEL layout is for 2D weights only"
    assert weight.dtype == torch.float8_e4m3fn, (
        f"Weight must be torch.float8_e4m3fn, got {weight.dtype}"
    )
    assert weight.shape[0] % 2 == 0, (
        f"FP8 KERNEL K={weight.shape[0]} must be divisible by 2 (si=2)"
    )
    assert weight.shape[1] % 64 == 0, (
        f"FP8 KERNEL N={weight.shape[1]} must be divisible by 64 (so=64)"
    )

    _ensure_spyre_runtime()

    # Note: contiguity is NOT required here. The QFP8WT branch in generate_dci
    # (spyre_mem.cpp) derives host strides analytically from K and N — it does
    # not use the CPU tensor's actual strides. This means a non-contiguous view
    # (e.g. p.t()) is safe to pass directly, avoiding a CPU memcpy.
    layout = SpyreTensorLayout(
        list(weight.shape),  # host_size: [K, N] = [in_features, out_features]
        list(weight.stride()),  # host_strides: row-major [N, 1]
        torch.float8_e4m3fn,
        [0, 1],  # dim_order: identity, matches _qfp8wt_stl in propagate_layouts
        ElementArrangement.QFP8WT,  # 2D stick [2, 64] for KERNEL tensor
    )
    dst = spyre_empty_with_layout(
        weight.size(), weight.stride(), torch.float8_e4m3fn, layout
    )
    copy_tensor(weight, dst, non_blocking=False)
    return dst


def zeros_qfp8wt(
    shape: tuple[int, ...] | list[int] | torch.Size,
    device: torch.device | str | int | None = None,
) -> torch.Tensor:
    """Allocate a zero-filled ``torch.float8_e4m3fn`` tensor in QFP8WT layout.

    Use this for a persistent cache (such as a paged-attention K cache) that a
    compiled graph writes into with ``index_copy_`` or ``index_put_`` and that
    ``spyre.scaled_bmm`` reads.  A graph input keeps the device layout it was
    allocated with, so a cache that receives QFP8WT data must be allocated as
    QFP8WT; scattering into a STANDARD cache is rejected at compile time.

    The last two dims are the weight's ``[K, N]`` matrix (``K`` divisible by 2,
    ``N`` by 64).  Any leading dims (pages, heads, ...) stay outermost on the
    device, giving ``[..., K, 1, N]`` for rank 3 and above.  A rank-2 ``[K, N]``
    tensor takes the default 2D-stick weight layout, as
    ``_dma_to_spyre_fp8_kernel`` does.
    """
    shape = tuple(shape)
    if len(shape) < 2:
        raise ValueError(f"QFP8WT needs at least 2 dims [K, N], got shape {shape}")
    k, n = shape[-2], shape[-1]
    if k % 2 != 0:
        raise ValueError(f"QFP8WT K={k} must be divisible by 2 (shape {shape})")
    if n % 64 != 0:
        raise ValueError(f"QFP8WT N={n} must be divisible by 64 (shape {shape})")

    target = _normalize_spyre_device(device)
    host = torch.zeros(shape, dtype=torch.float8_e4m3fn)
    if len(shape) == 2:
        layout = SpyreTensorLayout(
            list(shape),
            list(host.stride()),
            torch.float8_e4m3fn,
            [0, 1],
            ElementArrangement.QFP8WT,
        )
    else:
        lead = list(shape[:-1])
        valid_elements: dict[tuple[int, ...], int] = {
            (d,): shape[d] for d in range(len(lead))
        }
        valid_elements[(len(lead), len(lead) + 1)] = n
        layout = SpyreTensorLayout(
            lead + [1, n],
            list(host.stride()[:-1]) + [n, 1],
            SpyreTensorLayout(list(shape), torch.float8_e4m3fn).device_dtype,
            valid_elements,
            ElementArrangement.QFP8WT,
        )
    dst = spyre_empty_with_layout(
        host.size(), host.stride(), torch.float8_e4m3fn, layout, device=target
    )
    copy_tensor(host, dst, non_blocking=False)
    return dst


def dma_moe_expert_weight_to_spyre(
    weight: torch.Tensor,
    target_dtype: torch.dtype | None = None,
    *,
    device: torch.device | str | int | None = None,
) -> torch.Tensor | None:
    """Transfer ``[E, C, F]`` weights in a gather- and matmul-friendly layout.

    The device layout is ``[E, C, F // eps, eps]``. Returns ``None`` when
    ``F`` does not span complete sticks.
    """
    assert weight.ndim == 3, "MoE expert-weight path is for rank-3 [E,C,F] only"
    device = _normalize_spyre_device(device)

    if not weight.is_contiguous():
        weight = weight.contiguous()
    dev_dtype = target_dtype if target_dtype is not None else weight.dtype

    experts, contract, free = weight.shape
    eps = SpyreTensorLayout(list(weight.shape), dev_dtype).elems_per_stick()
    if free % eps != 0:
        warnings.warn(
            f"MoE expert-weight free dim {free} is not a multiple of the Spyre "
            f"stick size {eps} for dtype {dev_dtype}; falling back to the "
            "default layout (no shared-layout optimization) for this weight.",
            stacklevel=2,
        )
        return None

    layout = SpyreTensorLayout(
        [experts, contract, free // eps, eps],
        [contract * free, free, eps, 1],
        get_device_dtype(dev_dtype),
        {(0,): experts, (1,): contract, (2, 3): free},
    )
    dst = spyre_empty_with_layout(
        weight.size(), weight.stride(), dev_dtype, layout, device=device
    )
    copy_tensor(weight, dst, non_blocking=False)
    return dst


def dma_moe_per_expert_scale_to_spyre(
    scale: torch.Tensor,
    target_dtype: torch.dtype | None = None,
    *,
    device: torch.device | str | int | None = None,
) -> torch.Tensor | None:
    """Transfer ``[E]`` scales as a gather-ready ``[E, eps]`` tensor.

    Each scale fills one stick. Widening on the host avoids an unsupported
    in-graph rank expansion.
    """
    assert scale.ndim == 1, "per-expert-scale path is for 1D [E] tensors only"
    device = _normalize_spyre_device(device)

    if not scale.is_contiguous():
        scale = scale.contiguous()
    dev_dtype = target_dtype if target_dtype is not None else scale.dtype

    experts = scale.shape[0]
    eps = SpyreTensorLayout([experts, 1], dev_dtype).elems_per_stick()

    widened = scale[:, None].expand(-1, eps).contiguous()

    layout = SpyreTensorLayout(
        [experts, 1, eps],
        [eps, eps, 1],
        get_device_dtype(dev_dtype),
        {(0,): experts, (1, 2): 1},
    )
    dst = spyre_empty_with_layout(
        widened.size(), widened.stride(), dev_dtype, layout, device=device
    )
    copy_tensor(widened, dst, non_blocking=False)
    return dst


# --- Model loading ---------------------------------------------------


# --- Per-tensor upload API -------------------------------------------
#
# ``load_model_to_spyre`` is built from these, and a loader that uploads each
# tensor as it reads it (such as hf-adapters' direct-to-device loading) can use
# them to place every tensor as ``model.to("spyre")`` would:
#
#     pool = ThreadPoolExecutor(upload_thread_count(),
#                               initializer=start_upload_thread,
#                               initargs=(torch.spyre.current_device(),))
#     # Caller's thread. Leave a subtree that overrides _apply to its _apply.
#     if not module_overrides_apply(model, module_path):
#         # Optional: warns here if an embedding cannot have its layout.
#         module_tensor_layout(module, name, host, dtype)
#         future = pool.submit(upload_module_tensor, module, name, host, dtype)
#         install_module_tensor(module, name, future.result())

UploadLayout = Literal["fp8_kernel", "linear", "embedding", "other", "buffer"]

#: The layouts ``module_tensor_layout`` chooses from. They are also the keys of
#: the counts ``load_model_to_spyre`` logs.
UPLOAD_LAYOUTS: tuple[UploadLayout, ...] = get_args(UploadLayout)


def module_overrides_apply(model: nn.Module, module_path: str = "") -> bool:
    """True if any module from ``model`` down to ``module_path``, both included,
    overrides ``_apply``.

    Such a module governs its own subtree: ``load_model_to_spyre``, like
    ``nn.Module.to``, calls its ``_apply`` instead of moving the tensors under it
    one by one, so a per-tensor caller must not upload them either.
    ``module_path`` is a dotted path as in ``named_modules``; the default checks
    ``model`` only. Both a class that defines ``_apply`` and an ``_apply`` set on
    the instance count. Raises ``AttributeError`` if a module on the path does
    not exist, unless one above it overrides ``_apply``.
    """
    module = model
    # get_submodule("") is the module itself, so this starts at ``model``.
    for child_name in ("", *module_path.split(".")):
        module = module.get_submodule(child_name)
        apply = module._apply
        if getattr(apply, "__func__", apply) is not nn.Module._apply:
            return True
    return False


def upload_thread_count(num_threads: int | None = None) -> int:
    """Return how many upload threads to use: ``num_threads``, else min(8,
    ``torch.get_num_threads()``), kept within 1 to 16.

    torch's thread count is the share of CPUs a caller gave this process (for
    example one TP rank's ``OMP_NUM_THREADS``). Each upload thread takes one
    stream from the pool of 32 (see :func:`start_upload_thread`), so the count
    stays well below that. ``load_model_to_spyre`` uses this count.
    """
    if num_threads is None:
        num_threads = min(_DEFAULT_UPLOAD_THREADS, torch.get_num_threads())
    return max(1, min(num_threads, _MAX_UPLOAD_THREADS))


def start_upload_thread(device_index: int) -> None:
    """Set up the calling thread to upload: same device as the caller, its own
    stream.

    Call it once on each upload thread, for example as a
    ``ThreadPoolExecutor`` ``initializer`` with the caller's
    ``torch.spyre.current_device()``. Device and current stream are per
    thread, and a stream may get work from only one thread, so each thread
    takes its own stream from the pool.
    """
    set_device(device_index)
    device = torch.device(DEVICE_NAME, device_index)
    set_current_stream(get_stream_from_pool(device, 0))


def _tensor_slot(module: nn.Module, name: str) -> str:
    """``"parameter"`` or ``"buffer"``: which kind of slot ``name`` is."""
    if name in module._parameters:
        return "parameter"
    if name in module._buffers:
        return "buffer"
    raise ValueError(
        f"{type(module).__name__} has no parameter or buffer named {name!r}"
    )


def _choose_layout(
    module: nn.Module,
    name: str,
    tensor: torch.Tensor,
    dtype: torch.dtype | None,
    use_fp8_weights: bool,
    warn: bool,
) -> UploadLayout:
    """:func:`module_tensor_layout`, with the embedding warning on or off."""
    if _tensor_slot(module, name) == "buffer":
        return "buffer"
    is_weight_2d = name == "weight" and tensor.ndim == 2
    if isinstance(module, nn.Linear) and is_weight_2d:
        if use_fp8_weights and tensor.dtype == torch.float8_e4m3fn:
            return "fp8_kernel"
        return "linear"
    if isinstance(module, nn.Embedding) and is_weight_2d:
        dev_dtype = _device_dtype_for(tensor, dtype)
        if _embedding_stick_size(tensor, dev_dtype, warn) is not None:
            return "embedding"
    return "other"


def module_tensor_layout(
    module: nn.Module,
    name: str,
    tensor: torch.Tensor,
    dtype: torch.dtype | None = None,
    use_fp8_weights: bool = False,
) -> UploadLayout:
    """Return the device layout, one of :data:`UPLOAD_LAYOUTS`, that
    :func:`upload_module_tensor` and ``load_model_to_spyre`` give ``tensor`` as
    ``module.<name>`` for the same arguments.

    In priority order, for a parameter:

    1. ``"fp8_kernel"``: with ``use_fp8_weights``, a 2D ``torch.float8_e4m3fn``
       ``nn.Linear`` weight, uploaded transposed into the KERNEL layout with
       ``ElementArrangement.QFP8WT``.
    2. ``"linear"``: a 2D ``nn.Linear`` weight, ``dim_order=[1, 0]``.
    3. ``"embedding"``: a 2D ``nn.Embedding`` weight whose hidden dim tiles into
       sticks of its device dtype (``dtype`` for a floating-point table, else its
       own), the indirect-access layout. One that does not tile warns here and
       gets ``"other"``.
    4. ``"other"``: the default layout.

    A buffer always gets ``"buffer"``, the default layout.

    Only ``module``'s own type and ``name`` decide; a module that overrides
    ``_apply`` is not consulted (see :func:`module_overrides_apply`). ``tensor``
    gives the shape and dtype, so it may be the host tensor about to be put in
    ``module``, not the one there now. Raises ``ValueError`` if ``module`` has
    no parameter or buffer called ``name``.

    An upload does not need this call: :func:`upload_module_tensor` makes the
    same choice itself, without the warning. Call this on the thread that walks
    the model, as ``load_model_to_spyre`` does, to get the fallback warning there
    or to count the layouts.
    """
    return _choose_layout(module, name, tensor, dtype, use_fp8_weights, warn=True)


def upload_module_tensor(
    module: nn.Module,
    name: str,
    tensor: torch.Tensor,
    dtype: torch.dtype | None = None,
    use_fp8_weights: bool = False,
    *,
    path: str | None = None,
) -> torch.Tensor:
    """Upload ``tensor``, a host value for ``module.<name>``, to Spyre in the
    layout ``load_model_to_spyre`` gives it; return the device tensor.

    The layout is the one :func:`module_tensor_layout` returns for the same
    arguments; see there for the rules. It is chosen here, so it always fits
    ``dtype``. An embedding table that falls back to the default layout does so
    without a warning, because this may run on an upload thread; call
    :func:`module_tensor_layout` first to get it.

    ``dtype`` (optional) is the device dtype; ``None`` keeps ``tensor.dtype``.
    As in ``nn.Module.to``, it applies to floating-point and complex tensors
    only: an integer or bool tensor keeps its dtype. So does an ``"fp8_kernel"``
    weight, which stays ``torch.float8_e4m3fn``. Raises ``ValueError`` if
    ``dtype`` has no Spyre representation. ``path`` names the tensor in the debug
    log (default ``"<module class>.<name>"``).

    The result is not put into ``module``; :func:`install_module_tensor` does
    that. So this is safe to call on an upload thread set up by
    :func:`start_upload_thread`, several at once, as long as ``tensor`` is not
    written meanwhile.

    This mirrors only the decision for ``module`` itself. ``load_model_to_spyre``
    hands a submodule that overrides ``_apply`` (and everything under it) to that
    ``_apply`` instead of uploading its tensors one by one; a caller that uploads
    per tensor must do the same for such a subtree, which
    :func:`module_overrides_apply` finds.
    """
    if dtype is not None:
        _validate_target_dtype(dtype)
    layout = _choose_layout(module, name, tensor, dtype, use_fp8_weights, warn=False)
    if path is None:
        path = f"{type(module).__name__}.{name}"
    return _upload_as(layout, tensor.detach(), _device_dtype_for(tensor, dtype), path)


def install_module_tensor(
    module: nn.Module,
    name: str,
    device_tensor: torch.Tensor,
    *,
    ties: Iterable[tuple[nn.Module, str]] = (),
    path: str | None = None,
) -> torch.Tensor:
    """Put ``device_tensor`` into ``module.<name>``, as ``load_model_to_spyre``
    does; return what ``module.<name>`` now holds.

    Call it on the thread that owns the model, not on an upload thread.

    A buffer is replaced. A parameter keeps its Python object, as
    ``nn.Module.to`` keeps it, so a caller holding it (an optimizer, an attention
    impl, a weight loader) sees the device tensor, and its class, attributes and
    ``requires_grad`` stay. ``param.data = dev`` is refused: ``set_data``
    rejects a tensor with a different backend key set. ``swap_tensors`` refuses
    a parameter that has a view or another strong reference; this swaps the impl
    without that check, so a view of the old parameter keeps the host tensor.
    Grad hooks and ``.grad`` are not carried over.

    A parameter the swap still refuses (one with a C++ weakref) is replaced by a
    new ``nn.Parameter``, with a warning naming ``path`` (default
    ``"<module class>.<name>"``), in ``module`` and in each ``(module, name)``
    of ``ties``: the other slots holding the same parameter (tied weights), so
    they stay tied. When the swap works, every holder already sees the device
    tensor and ``ties`` is not needed.
    """
    if _tensor_slot(module, name) == "buffer":
        module._buffers[name] = device_tensor
        return device_tensor
    param = module._parameters[name]
    if param is None:
        raise ValueError(f"{type(module).__name__}.{name} is None; nothing to keep")
    new = nn.Parameter(device_tensor, requires_grad=param.requires_grad)
    try:
        torch._C._swap_tensor_impl(param, new)
    except RuntimeError as e:
        logger.warning(
            "install_module_tensor: could not keep %s as the same object (%s); "
            "replacing it, so a holder outside the model keeps the host tensor",
            path if path is not None else f"{type(module).__name__}.{name}",
            e,
        )
        module._parameters[name] = new
        for tied_module, tied_name in ties:
            tied_module._parameters[tied_name] = new
        return new
    return param


# Old private names, kept for one release for hf-adapters' direct-to-device
# loading, which imports them. Use the public names.
_upload_thread_count = upload_thread_count
_start_upload_thread = start_upload_thread


class _Upload(NamedTuple):
    """One parameter or buffer to upload, and where to put the result."""

    module: nn.Module
    name: str
    # Dotted path, as in ``named_parameters``, for logs.
    path: str
    # The tensor's layout, for the log counts.
    layout: UploadLayout
    # Uploads the tensor and returns the device tensor.
    run: Callable[[], torch.Tensor]
    # The other (module, name) slots holding the same parameter (tied weights).
    ties: list[tuple[nn.Module, str]]


def _transfer_module(
    module: nn.Module,
    dtype: torch.dtype | None,
    uploads: list[_Upload],
    prefix: str = "",
    use_fp8_weights: bool = False,
    seen: set[int] | None = None,
) -> None:
    """Recursively list ``module``'s params/buffers to move to Spyre.

    Mirrors ``nn.Module._apply``'s virtual recursion: a submodule that overrides
    ``_apply`` is delegated to and pruned from the walk; its tensors are moved
    right away, one at a time. For all other modules, each parameter and buffer
    is added to ``uploads``; ``_run_uploads`` moves them. A module reachable by
    two paths (such as ``torch.compile``'s ``_orig_mod``) is visited once. A
    parameter shared by two modules (tied weights) is listed once, in the layout
    of the first module that holds it, so it stays one tensor as with
    ``nn.Module.to``; a tied LM head after its embedding gets the indirect-access
    layout rather than ``dim_order=[1, 0]``. Tensors already on Spyre are skipped
    (idempotent). ``prefix`` is the module's dotted path (as in
    ``named_modules``) for logs.
    """
    # Keyed on id(): a module that overrides __eq__ must not hide a sibling.
    # Holds module and parameter ids alike; the model keeps both alive, so
    # they cannot collide.
    if seen is None:
        seen = set()
    if id(module) in seen:
        return
    seen.add(id(module))
    if module_overrides_apply(module):
        module._apply(
            lambda t: (
                _dma_to_spyre_default(t, target_dtype=_device_dtype_for(t, dtype))
                if t is not None and t.device.type != DEVICE_NAME
                else t
            )
        )
        return

    for child_name, child in module.named_children():
        child_prefix = f"{prefix}.{child_name}" if prefix else child_name
        _transfer_module(child, dtype, uploads, child_prefix, use_fp8_weights, seen)

    for name, param in list(module._parameters.items()):
        if param is None or param.device.type == DEVICE_NAME:
            continue
        path = f"{prefix}.{name}" if prefix else name
        # Each upload swaps into the one shared object, so a second would race it.
        if id(param) in seen:
            first = next(
                u for u in uploads if u.module._parameters.get(u.name) is param
            )
            first.ties.append((module, name))
            logger.warning(
                "load_model_to_spyre: %s is tied to %s and shares its layout",
                path,
                first.path,
            )
            continue
        seen.add(id(param))
        uploads.append(
            _list_upload(module, name, param.data, dtype, use_fp8_weights, path)
        )

    for name, buf in list(module._buffers.items()):
        if buf is None or buf.device.type == DEVICE_NAME:
            continue
        path = f"{prefix}.{name}" if prefix else name
        uploads.append(_list_upload(module, name, buf, dtype, use_fp8_weights, path))


def _list_upload(
    module: nn.Module,
    name: str,
    t: torch.Tensor,
    dtype: torch.dtype | None,
    use_fp8_weights: bool,
    path: str,
) -> _Upload:
    """An ``_Upload`` that runs ``upload_module_tensor`` on ``t``."""
    # The upload chooses the same layout again, from the same arguments. Asked for
    # here too, so the fallback warning comes from the caller's thread.
    layout = module_tensor_layout(module, name, t, dtype, use_fp8_weights)
    run = functools.partial(
        upload_module_tensor, module, name, t, dtype, use_fp8_weights, path=path
    )
    return _Upload(module, name, path, layout, run, [])


def _upload_as(
    layout: UploadLayout, t: torch.Tensor, dev_dtype: torch.dtype, path: str
) -> torch.Tensor:
    """Upload ``t`` in ``layout`` as ``dev_dtype``, except that an
    ``"fp8_kernel"`` weight keeps its dtype. ``path`` names the tensor in the
    debug log."""
    if layout == "fp8_kernel":
        logger.debug(
            "  %s: shape=%s dtype=%s -> Spyre FP8 KERNEL layout (2D stick) "
            "[transposed to K,N]",
            path,
            list(t.shape),
            t.dtype,
        )
        # nn.Linear stores weight as [out_features, in_features] = [N, K].
        # The fp8_linear_kernel expects [K, N] on Spyre (see _kernel_weight_splits).
        # Pass t.t() directly — no .contiguous() needed since the QFP8WT DMA
        # path ignores the CPU tensor's actual strides (see _dma_to_spyre_fp8_kernel).
        return _dma_to_spyre_fp8_kernel(t.t())
    if layout == "linear":
        logger.debug("  %s: shape=%s -> Spyre dim_order=[1, 0]", path, list(t.shape))
        return _dma_to_spyre_dim_order_swapped(t, target_dtype=dev_dtype)
    if layout == "embedding":
        dev = _dma_to_spyre_indirect_access(t, target_dtype=dev_dtype)
        if dev is None:
            raise ValueError(
                f"{path}: hidden dim {t.shape[1]} does not tile into Spyre sticks "
                f"of {dev_dtype}, so it cannot have the indirect-access layout"
            )
        logger.debug(
            "  %s: shape=%s -> Spyre indirect-access (gather) layout",
            path,
            list(t.shape),
        )
        return dev
    logger.debug("  %s: shape=%s -> Spyre default layout", path, list(t.shape))
    return _dma_to_spyre_default(t, target_dtype=dev_dtype)


def _put_upload(
    upload: _Upload, dev: torch.Tensor, counts: dict[UploadLayout, int]
) -> None:
    """Put an uploaded tensor into its module with ``install_module_tensor``,
    and count it under its layout."""
    counts[upload.layout] += 1
    install_module_tensor(
        upload.module, upload.name, dev, ties=upload.ties, path=upload.path
    )


def _run_uploads(
    uploads: list[_Upload], counts: dict[UploadLayout, int], num_threads: int
) -> None:
    """Run the uploads and put each result into its module as it finishes.

    The results are put in on this thread. Each upload writes to its own new
    device tensor, so they can finish in any order, and each host tensor can be
    freed once its result is in. Empties ``uploads``, which would hold them all.
    If an upload fails, the ones not started are cancelled and the results
    already put in stay on Spyre.
    """
    pending = deque(uploads)
    uploads.clear()
    threads = min(num_threads, len(pending))
    if threads <= 1:
        while pending:
            upload = pending.popleft()
            _put_upload(upload, upload.run(), counts)
        return

    with ThreadPoolExecutor(
        max_workers=threads,
        thread_name_prefix="spyre-upload",
        initializer=start_upload_thread,
        initargs=(current_device(),),
    ) as pool:
        futures = {pool.submit(upload.run): upload for upload in pending}
        pending.clear()
        try:
            for future in as_completed(futures):
                _put_upload(futures.pop(future), future.result(), counts)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


def load_model_to_spyre(
    model: nn.Module,
    dtype: torch.dtype | None = None,
    use_fp8_weights: bool = False,
    num_threads: int | None = None,
) -> nn.Module:
    """Transfer model to Spyre with optimal weight layout.

    For each ``nn.Linear``, the weight is transferred using the optimal layout:

    - **FP8 pre-quantized weights** (``torch.float8_e4m3fn``, when
      ``use_fp8_weights=True``): KERNEL layout with 2D stick ``[2, 64]`` and
      ``ElementArrangement.QFP8WT`` — feeds ``_scaled_mm`` directly with no
      runtime quantization overhead.
    - **FP16/BF16 weights**: ``dim_order=[1, 0]`` so ``out_features`` is
      stickified (optimal for Spyre matmul).

    For each ``nn.Embedding``, the table is transferred with a
    gather-optimal indirect-access layout (vocab dim outermost, hidden
    dim split into sticks) so the token-id gather runs efficiently. If
    the hidden dim doesn't tile into sticks, it falls back to the
    default layout with a warning.

    All other parameters and buffers use the default Spyre layout.

    Each parameter stays the same Python object, as with ``nn.Module.to``; only
    its tensor moves. This does not hold under a submodule that overrides
    ``_apply``, whose own ``_apply`` decides. Buffers are replaced.

    Submodules that override ``_apply`` are honored, matching ``nn.Module.to``
    semantics.  Idempotent: parameters already on Spyre are skipped.

    The uploads run on ``num_threads`` threads (default: min(8,
    ``torch.get_num_threads()``); at most 16); ``1`` uploads one tensor at a
    time. A vLLM TP>1 run with ``SPYRE_UPDATE_THREAD_CONFIG=0`` has
    ``OMP_NUM_THREADS=1``, so it uploads on one thread unless ``num_threads``
    is given; the info log shows the count. Each host tensor can be freed as
    soon as its upload is done.
    Submodules that override ``_apply`` are moved by that ``_apply`` while the
    model is walked, one tensor at a time, before the other uploads start. If
    an upload fails, those and the uploads already done stay on Spyre.

    Args:
        model: Model to transfer to Spyre device.
        dtype: Target dtype (optional). If ``None``, preserves the original
               dtypes. As in ``nn.Module.to``, it applies to floating-point and
               complex parameters and buffers only: an integer or bool one (such
               as an int64 ``position_ids`` buffer) keeps its dtype, also when a
               submodule's own ``_apply`` moves it. Ignored for FP8 weights when
               ``use_fp8_weights=True``.
        use_fp8_weights: If ``True``, ``torch.float8_e4m3fn`` Linear weights are
                         loaded with KERNEL layout and ``QFP8WT`` arrangement.
                         Use this for pre-quantized FP8 model checkpoints.
        num_threads: Upload threads (optional); see above.
    """
    if dtype is not None:
        _validate_target_dtype(dtype)
    # Ensure Spyre runtime is initialized before using _C functions
    _ensure_spyre_runtime()

    counts: dict[UploadLayout, int] = dict.fromkeys(UPLOAD_LAYOUTS, 0)
    uploads: list[_Upload] = []
    _transfer_module(model, dtype, uploads, use_fp8_weights=use_fp8_weights)
    threads = upload_thread_count(num_threads)
    _run_uploads(uploads, counts, threads)
    logger.info(
        "load_model_to_spyre: %d Linear weights (dim_order=[1,0]), "
        "%d FP8 KERNEL weights, "
        "%d Embedding tables (indirect-access layout), %d other "
        "params and %d buffers transferred with default layout, "
        "on up to %d upload threads",
        counts["linear"],
        counts["fp8_kernel"],
        counts["embedding"],
        counts["other"],
        counts["buffer"],
        threads,
    )
    return model


def load_fp8_model_to_spyre(model: nn.Module) -> nn.Module:
    """Load a pre-quantized FP8 model to Spyre with KERNEL layouts.

    Convenience wrapper around :func:`load_model_to_spyre` for models whose
    ``nn.Linear`` weights are already quantized to ``torch.float8_e4m3fn``
    (e.g. ``granite-3.3-8b-instruct-fp8``, ``gemma-4-26B-A4B-it-FP8-dynamic``).

    Each FP8 weight is DMA'd directly into the KERNEL layout with 2D stick
    ``[2, 64]`` and ``ElementArrangement.QFP8WT``, so ``_scaled_mm`` can
    consume it without any runtime ``qfp8wt`` quantization step.  This
    significantly reduces model startup time (8-10× faster than quantizing
    at runtime).

    Non-FP8 parameters (biases, layer norms, embeddings) are transferred
    with their normal optimal layouts.

    Example::

        from transformers import AutoModelForCausalLM
        from torch_spyre.model_utils import load_fp8_model_to_spyre

        model = AutoModelForCausalLM.from_pretrained(
            "ibm-granite/granite-3.3-8b-instruct-fp8"
        )
        model = load_fp8_model_to_spyre(model)
        # Ready for inference — no runtime quantization needed.

    See also:
        :func:`load_model_to_spyre` — general model loading with ``use_fp8_weights`` flag.
    """
    return load_model_to_spyre(model, use_fp8_weights=True)


# --- nn.Module.to() monkeypatch --------------------------------------


def patch_module_to_for_spyre() -> None:
    """Monkeypatch ``nn.Module.to`` for automatic optimal Spyre loading.

    After patching, ``model.to("spyre")`` will use the optimal weight
    layout for every ``nn.Linear`` in the model. Non-Spyre destinations
    fall through to the original ``nn.Module.to``.
    # Robust idempotency: check the live attribute on the patched callable
    # rather than a module-level flag.
    """
    if getattr(nn.Module.to, "_spyre_patched", False):
        return
    orig_module_to = nn.Module.to

    def _spyre_module_to(self, *args, **kwargs):
        def _is_spyre(d):
            return d is not None and torch.device(d).type == DEVICE_NAME

        target_is_spyre = any(
            _is_spyre(a) for a in args if isinstance(a, (str, torch.device))
        ) or _is_spyre(kwargs.get("device"))

        if not target_is_spyre:
            return orig_module_to(self, *args, **kwargs)

        dtype = kwargs.get("dtype")
        if dtype is None:
            for arg in args:
                if isinstance(arg, torch.dtype):
                    dtype = arg
                    break
        return load_model_to_spyre(self, dtype=dtype)

    _spyre_module_to._spyre_patched = True  # type: ignore[attr-defined]
    nn.Module.to = _spyre_module_to  # type: ignore[method-assign]
    logger.info("Patched nn.Module.to() for automatic Spyre weight layout optimization")
