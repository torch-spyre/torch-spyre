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

from typing import Optional, Sequence

import torch
import torch._dynamo
import torch._higher_order_ops.effects
from torch._inductor.fx_passes.reinplace import InplaceableOp, inplaceable_ops
from torch._prims_common import canonicalize_dim

from torch_spyre._C import (
    DataFormats,
    ElementArrangement,
    SpyreTensorLayout,
    empty_with_layout,
    get_device_dtype,
)
from torch_spyre._runtime import ensure_runtime_initialized
from torch_spyre.ops.eager import compile_once
from torch_spyre.ops.fallbacks import warn_fallback

from .constants import FLOAT32_EXACT_LIMIT, FP8_E4M3FN_MAX
from .dtype_ops import DtypeOpTable
from .errors import Unsupported
from .linear_attention import (
    DEFAULT_CHUNK_SIZE,
    check_linear_attention,
    reference_linear_attention,
)
from .scratchpad.lx_context_switching import mark_lx_safe

aten = torch.ops.aten


@torch.library.custom_op("spyre::tile_dim_marker", mutates_args=())
def tile_dim_marker(x: torch.Tensor, dim: int) -> torch.Tensor:
    return x.clone()


@tile_dim_marker.register_fake
def _(x: torch.Tensor, dim: int) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("spyre::active_count_marker", mutates_args=())
def active_count_marker(count: torch.Tensor, max_value: int) -> torch.Tensor:
    """Marks the loop it is called in as running ``count``'s first value trips.

    ``for_each_tile(active_count=...)`` calls it once in the body. It is
    compile-time scaffolding: the splice records the count on the loop and
    removes it, so nothing of it runs on the device. Eagerly it is a cheap read.
    """
    return count.reshape(-1)[:1].clone()


@active_count_marker.register_fake
def _(count: torch.Tensor, max_value: int) -> torch.Tensor:
    return count.new_empty((1,))


# Kept by every FX dead-code pass even though nothing reads its output.
torch.fx.node.has_side_effect(torch.ops.spyre.active_count_marker.default)


@torch.library.custom_op("spyre::addi16", mutates_args=(), device_types="spyre")
def addi16(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """x + y on int16 words, wrapping mod 2**16; a building block of the device RNG."""
    pass  # Never runs: Inductor lowers this op (lowering.py); the fake gives shapes.


def _int16_words_like(op: str, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if x.dtype != torch.int16 or y.dtype != torch.int16:
        raise TypeError(f"spyre::{op} takes int16 words, got {x.dtype} and {y.dtype}")
    return x.new_empty(torch.broadcast_shapes(x.shape, y.shape))


@addi16.register_fake
def _(x: torch.Tensor, y: torch.Tensor):
    return _int16_words_like("addi16", x, y)


@torch.library.custom_op("spyre::rotlxori16", mutates_args=(), device_types="spyre")
def rotlxori16(x: torch.Tensor, y: torch.Tensor, n: int) -> torch.Tensor:
    """rotl(x, n) ^ y on int16 words, n in 1..15: one Threefry MIX step."""
    pass  # Never runs: Inductor lowers this op (lowering.py); the fake gives shapes.


@rotlxori16.register_fake
def _(x: torch.Tensor, y: torch.Tensor, n: int):
    return _int16_words_like("rotlxori16", x, y)


@torch.library.custom_op(
    "spyre::i16_low24_to_fp32", mutates_args=(), device_types="spyre"
)
def i16_low24_to_fp32(x: torch.Tensor) -> torch.Tensor:
    """(s + 1) * 2**-24 for s = the low 24 bits of each int32 element; exact."""
    pass  # Never runs: Inductor lowers this op (lowering.py); the fake gives shapes.


@i16_low24_to_fp32.register_fake
def _(x: torch.Tensor):
    return torch.empty(x.shape, dtype=torch.float32, device=x.device)


@torch.library.custom_op(
    "spyre::i16_top3_to_fp32", mutates_args=(), device_types="spyre"
)
def i16_top3_to_fp32(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """(s + 1) * 2**-24 for s = the top bytes of three int32 elements, a high."""
    pass  # Never runs: Inductor lowers this op (lowering.py); the fake gives shapes.


@i16_top3_to_fp32.register_fake
def _(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor):
    return torch.empty(a.shape, dtype=torch.float32, device=a.device)


@torch.library.custom_op("spyre::softplus", mutates_args=(), device_types="spyre")
def softplus(
    input: torch.Tensor, beta: float = 1.0, threshold: float = 20.0
) -> torch.Tensor:
    pass  # Never runs: Inductor lowers this op (lowering.py); the fake gives shapes.


@softplus.register_fake
def _(input: torch.Tensor, beta: float = 1.0, threshold: float = 20.0):
    return input.new_empty(input.size())


@torch.library.custom_op("spyre::layer_norm", mutates_args=())
def layer_norm(
    x: torch.Tensor,
    normalized_shape: list[int],
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    if len(normalized_shape) != 1:
        raise Unsupported(
            f"spyre.layernorm: unsupported reduction shape {normalized_shape}"
        )
    return torch.native_layer_norm(x, normalized_shape, weight, bias, eps)[0].clone()


@layer_norm.register_fake
def _(
    x: torch.Tensor,
    normalized_shape: list[int],
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
):
    return x.new_empty(x.size())


@torch.library.custom_op("spyre::exx2", mutates_args=(), device_types="spyre")
def exx2(x: torch.Tensor, exx2Scale: float, useZeroMean: bool) -> torch.Tensor:  # type: ignore[empty-body]
    pass


@exx2.register_fake
def _(x: torch.Tensor, exx2Scale: float, useZeroMean: bool):
    return x.new_empty(x.size()[:-1])


@torch.library.custom_op("spyre::layernormscale", mutates_args=(), device_types="spyre")
def layernormscale(x: torch.Tensor, eps: float) -> torch.Tensor:  # type: ignore[empty-body]
    pass


@layernormscale.register_fake
def _(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x.new_empty(x.size())


@torch.library.custom_op("spyre::layernormnorm", mutates_args=(), device_types="spyre")
def layernormnorm(  # type: ignore[empty-body]
    x: torch.Tensor,
    mean: torch.Tensor,
    norm_mean: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    pass


@layernormnorm.register_fake
def _(
    x: torch.Tensor,
    mean: torch.Tensor,
    norm_mean: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    return x.new_empty(x.size())


@torch.library.custom_op("spyre::rms_norm", mutates_args=())
def rms_norm(
    x: torch.Tensor,
    normalized_shape: list[int],
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    if len(normalized_shape) != 1:
        raise Unsupported(
            f"spyre.layernorm: unsupported reduction shape {normalized_shape}"
        )
    return torch.compile(torch.ops.spyre.rms_norm)(x, normalized_shape, weight, eps)


@rms_norm.register_fake
def _(
    x: torch.Tensor,
    normalized_shape: list[int],
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    return x.new_empty(x.size())


@torch.library.custom_op("spyre::topkvalue", mutates_args=(), device_types="spyre")
def topkvalue(
    x: torch.Tensor, k: int, dim: int, host_int32: bool = False
) -> torch.Tensor:
    """Values of the ``k`` largest elements of ``x`` along ``dim``, in descending order.

    ``host_int32=True`` (float32 input only) returns them as an index: int32 on
    the host and fp32 on the device, with no conversion, so they index a scatter
    or a gather directly. The keys must be integers of magnitude below 2**24, and
    each of the ``k`` results must be finite. This is not checked: a ``-inf``
    result (a row with fewer than ``k`` finite keys) is not an index, and it reads
    back to the host as ``INT32_MIN``, so scattering with it writes a wrong row
    silently. The caller must guarantee ``k`` finite keys per row.
    """
    pass  # Never runs: Inductor lowers this op (lowering.py); the fake gives shapes.


@topkvalue.register_fake
def _(x: torch.Tensor, k: int, dim: int, host_int32: bool = False) -> torch.Tensor:
    norm_dim = dim % len(x.size())
    out_size = list(x.size())
    out_size[norm_dim] = k
    if host_int32:
        # Host int32, device fp32: the values index directly.
        return x.new_empty(out_size, dtype=torch.int32)
    return x.new_empty(out_size)


@torch.library.custom_op("spyre::topkindex", mutates_args=(), device_types="spyre")
def topkindex(x: torch.Tensor, k: int, dim: int) -> torch.Tensor:
    pass  # Never runs: Inductor lowers this op (lowering.py); the fake gives shapes.


@topkindex.register_fake
def _(x: torch.Tensor, k: int, dim: int) -> torch.Tensor:
    norm_dim = dim % len(x.size())
    out_size = list(x.size())
    out_size[norm_dim] = k
    # Index materializes in the input dtype, not int64: a float that lies it
    # is an index. Matches lower_topkindex (dst_dtype = x.get_dtype()).
    return x.new_empty(out_size, dtype=x.dtype)


@torch.library.custom_op("spyre::topk", mutates_args=(), device_types="spyre")
def topk(
    input: torch.Tensor,
    k: int,
    dim: Optional[int] = -1,
    largest: bool = True,
    sorted: bool = True,
    dtype: torch.dtype = torch.int64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``torch.topk`` with the index returned in ``dtype``, as ``spyre::argmax``.

    For decompositions that use the index as a value: the device ranks with a
    topk whose index is a float, so asking for a float dtype skips the integer
    conversion that ``torch.topk`` needs, and a conversion back after it.

    dtype is torch.int64 or torch.int32 (the index converted as torch.topk
    does), torch.float32 (exact for any supported dim), or the input dtype
    itself for a dim whose index it holds exactly: float16 up to 1024 elements,
    bfloat16 up to 256. A longer one raises Unsupported rather than rounding
    the index.

    The implementation is the decomposition in decompositions.py, so this MUST
    be called under torch.compile; an eager call raises Unsupported.
    """
    raise Unsupported("spyre::topk must be called under torch.compile")


@topk.register_fake
def _(
    input: torch.Tensor,
    k: int,
    dim: Optional[int] = -1,
    largest: bool = True,
    sorted: bool = True,
    dtype: torch.dtype = torch.int64,
) -> tuple[torch.Tensor, torch.Tensor]:
    if dim is None:
        dim = -1
    norm_dim = canonicalize_dim(input.dim(), dim)
    out_size = list(input.size())
    if out_size:
        out_size[norm_dim] = k
    return input.new_empty(out_size), input.new_empty(out_size, dtype=dtype)


def non_zero_pos_to_idx_dtype(x_dtype: torch.dtype, padval: torch.types.Number):
    """Host dtype of the ``non_zero_pos_to_idx`` result.

    An fp32 input whose ``padval`` is an integer of magnitude at most 2**24 gives
    an index: int32 on the host and fp32 on the device, where the counter and the
    padval are both exact. Any other ``padval`` (``-inf`` in the RFC's prefill,
    NaN, a fraction such as 0.5, or a value past 2**24 such as 1e30) cannot be
    held by int32 without changing it, so the result keeps the input dtype. The
    fake, the CPU kernel and the lowering all use this, so they agree.
    """
    # The magnitude test comes first: it is False for NaN and +-inf, and it keeps
    # float() from seeing a Python int too large to convert (OverflowError).
    if (
        x_dtype == torch.float32
        and abs(padval) <= FLOAT32_EXACT_LIMIT
        and float(padval).is_integer()
    ):
        return torch.int32
    return x_dtype


@torch.library.custom_op(
    "spyre::non_zero_pos_to_idx", mutates_args=(), device_types="spyre"
)
def non_zero_pos_to_idx(
    x: torch.Tensor, dim: int, padval: torch.types.Number
) -> torch.Tensor:
    """Number the non-zero elements of ``x`` along ``dim``.

    A counter starts at 0 along ``dim``. Each non-zero element gets the counter
    value and advances it; each zero element gets ``padval``. The output has the
    shape of ``x``: ``[0, 5, 0, 3]`` along dim 0 with ``padval=-1`` gives
    ``[-1, 0, -1, 1]``. For an fp32 ``x`` and an integral ``padval`` of magnitude
    at most 2**24 the result is an index: int32 on the host and fp32 on the
    device, so it indexes (scatter, ``index_put``) with no copy or conversion.
    Any other ``padval`` (``-inf`` in the RFC's prefill, NaN, a fraction, or a
    magnitude over 2**24) cannot be held by int32 as given, so then, and for any
    other ``x``, the result keeps the dtype of ``x``.

    Compiled (``torch.compile``) only, run as a scan on Spyre. Needs at least 2
    dims, a static ``dim`` extent of 2 to 1024 for fp16 or 2 to 2**24 for fp32
    (the largest integer counter the dtype holds exactly on the device, where
    float16 is DL16 with a 10-bit significand; a length-1 ``dim`` is rejected for
    now), and ``dim`` off the stick (the compiler moves it). The zero test is
    made on the device value, so an input that flushes to zero when converted to
    the device format counts as zero there but not in the CPU reference.
    """
    pass


def _count_non_zero_out_size(x: torch.Tensor, dim: int) -> list[int]:
    # The reduced dim is kept with size 1 (keepdim), like the SDSC output.
    out_size = list(x.size())
    out_size[dim % len(out_size)] = 1
    return out_size


@torch.library.custom_op(
    "spyre::count_non_zero_round_up", mutates_args=(), device_types="spyre"
)
def count_non_zero_round_up(x: torch.Tensor, roundup: int, dim: int) -> torch.Tensor:  # type: ignore[empty-body]
    """Count non-zeros along ``dim``, round the count up to a multiple of ``roundup``.

    A count of 0 gives ``roundup``. The output keeps ``dim`` with size 1.
    """
    pass


@non_zero_pos_to_idx.register_fake
def _(x: torch.Tensor, dim: int, padval: torch.types.Number) -> torch.Tensor:
    # A scan keeps the shape of its input along every dim, including ``dim``.
    return x.new_empty(x.size(), dtype=non_zero_pos_to_idx_dtype(x.dtype, padval))


@torch.library.register_kernel("spyre::non_zero_pos_to_idx", ["cpu"])
def non_zero_pos_to_idx_cpu(
    x: torch.Tensor, dim: int, padval: torch.types.Number
) -> torch.Tensor:
    # Along ``dim`` a counter starts at 0: each non-zero input gets the counter
    # value and the counter increments; each zero input gets ``padval``.
    # Integer counters are exact only up to 1024 in fp16 (DL16) and 2**24 in fp32;
    # the lowering rejects a longer scan dim.
    if x.ndim == 0:
        raise ValueError("non_zero_pos_to_idx: input must have at least 1 dim")
    dim = dim % x.ndim
    nz = x != 0
    counter = torch.cumsum(nz.to(torch.int64), dim=dim) - 1
    out_dtype = non_zero_pos_to_idx_dtype(x.dtype, padval)
    return torch.where(
        nz, counter.to(out_dtype), torch.full_like(x, padval, dtype=out_dtype)
    )


@count_non_zero_round_up.register_fake
def _(x: torch.Tensor, roundup: int, dim: int) -> torch.Tensor:
    return x.new_empty(_count_non_zero_out_size(x, dim))


@torch.library.register_kernel("spyre::count_non_zero_round_up", ["cpu"])
def count_non_zero_round_up_cpu(
    x: torch.Tensor, roundup: int, dim: int
) -> torch.Tensor:
    count = (x != 0).sum(dim=dim, keepdim=True, dtype=torch.int64)
    count = torch.clamp(count, min=1)  # a count of 0 gives one multiple
    return (((count + roundup - 1) // roundup) * roundup).to(x.dtype)


@torch.library.custom_op(
    "spyre::count_non_zero_div_ceil", mutates_args=(), device_types="spyre"
)
def count_non_zero_div_ceil(x: torch.Tensor, divisor: int, dim: int) -> torch.Tensor:  # type: ignore[empty-body]
    """Count non-zeros along ``dim``, divide the count by ``divisor``, round up.

    A count of 0 gives 1. The output keeps ``dim`` with size 1.
    """
    pass


@count_non_zero_div_ceil.register_fake
def _(x: torch.Tensor, divisor: int, dim: int) -> torch.Tensor:
    return x.new_empty(_count_non_zero_out_size(x, dim))


@torch.library.register_kernel("spyre::count_non_zero_div_ceil", ["cpu"])
def count_non_zero_div_ceil_cpu(
    x: torch.Tensor, divisor: int, dim: int
) -> torch.Tensor:
    count = (x != 0).sum(dim=dim, keepdim=True, dtype=torch.int64)
    return torch.clamp((count + divisor - 1) // divisor, min=1).to(x.dtype)


@torch.library.custom_op("spyre::histc_count", mutates_args=(), device_types="spyre")
@compile_once("spyre.histc_count", dynamic=False)
def histc_count(
    idx: torch.Tensor,
    bin_ids: torch.Tensor,
    bins: int,
    out_dtype: torch.dtype,
    compiled,
) -> torch.Tensor:
    """Counts of each value 0..bins-1 in the 1-D fp32 or fp16 ``idx``, as a
    (bins,) tensor of ``out_dtype``. Other values are ignored. The count is
    summed in ``idx``'s dtype. ``bin_ids`` is the cached device ramp
    0..bins_pad-1 in ``idx``'s dtype (``_arange_ramp``).

    Normally lowered inside the compiled decomposition. This eager body is for
    the calls where Dynamo runs ``spyre_histc`` as plain Python: once an eager
    call has raised an argument error, it skips that function from then on.
    """
    # One trace per bins value: it sets the output's length.
    with torch._dynamo.config.patch(specialize_int=True):
        return compiled(idx, bin_ids, bins, out_dtype)


@histc_count.register_fake
def _(
    idx: torch.Tensor, bin_ids: torch.Tensor, bins: int, out_dtype: torch.dtype
) -> torch.Tensor:
    return idx.new_empty((bins,), dtype=out_dtype)


@torch.library.custom_op("spyre::histc_cpu", mutates_args=())
def histc_cpu(input: torch.Tensor, bins: int, min: float, max: float) -> torch.Tensor:
    """CPU fallback for torch.histc when ``spyre_histc`` keeps the input off the
    device: a compare table over its size limit, or a symbolic length. Counts
    have the input's dtype. Integer and fp16 input is binned in fp32, as on the
    device; CPU histc has no integer kernel.

    The Spyre kernel is registered in fallbacks.py, and this body computes the
    real result for non-Spyre inputs (PT 2.12 routes calls with non-Spyre tensor
    inputs to it, so it must not raise).
    """
    x = input if input.dtype == torch.float32 else input.to(torch.float32)
    return torch.histc(x, bins=bins, min=min, max=max).to(input.dtype)


@histc_cpu.register_fake
def _(input: torch.Tensor, bins: int, min: float, max: float) -> torch.Tensor:
    return input.new_empty((bins,))


@torch.library.custom_op("spyre::to_int_floored", mutates_args=(), device_types="spyre")
def to_int_floored(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Convert a tensor to an integer dtype, rounding toward -inf.

    The device's own float -> int conversion, without the trunc a cast adds to
    round toward zero: exact for integer-valued input such as a topk index, and
    it saves the trunc's ops there. dtype is torch.int32 or torch.int64.
    """
    pass


@to_int_floored.register_fake
def _(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return x.new_empty(x.size(), dtype=dtype)


def _arg_reduce_fake(
    x: torch.Tensor, dim: Optional[int], keepdim: bool, dtype: torch.dtype
) -> torch.Tensor:
    if dim is None:
        size = [1] * x.dim() if keepdim else []
    else:
        size = list(x.size())
        # Raises IndexError for a dim out of range, as torch.argmax does.
        norm_dim = canonicalize_dim(x.dim(), dim)
        if size:
            if keepdim:
                size[norm_dim] = 1
            else:
                del size[norm_dim]
    return x.new_empty(size, dtype=dtype)


@torch.library.custom_op("spyre::argmax", mutates_args=(), device_types="spyre")
def argmax(
    x: torch.Tensor,
    dim: Optional[int] = None,
    keepdim: bool = False,
    dtype: torch.dtype = torch.int64,
    nan_first: bool = True,
) -> torch.Tensor:
    """``torch.argmax`` with the index returned in ``dtype``.

    For decompositions that use the index as a value: the device ranks with a
    topk whose index is a float, so asking for a float dtype skips the integer
    conversion that ``torch.argmax`` needs, and a conversion back after it.

    dtype is torch.int64 or torch.int32 (the index converted as torch.argmax
    does), torch.float32 (exact for any supported dim), or the input dtype
    itself for a dim whose index it holds exactly: float16 up to 1024 elements,
    bfloat16 up to 256. A longer one raises Unsupported rather than rounding
    the index. The ties, NaN and dim handling and the limits are those of
    torch.argmax on the device.

    ``nan_first`` (on by default) ranks a NaN of either sign first, as
    torch.argmax does. The float32 device topk ranks a NaN with the sign bit set
    last, so a float32 input takes three extra passes (abs, <=, where) to make
    every NaN positive. A caller whose input holds no such NaN, as NaNs made on
    the device are positive, can turn it off for argmax to skip them; a sign-bit
    NaN then ranks below every number and the index is wrong. argmin ranks -x,
    and negation flips a NaN's sign bit, so off it is right only for an input
    with no positive NaN, in practice one with no NaN at all. Float16 and
    bfloat16 are not affected, as their topk ranks every NaN first.

    The implementation is the decomposition in decompositions.py, so this MUST
    be called under torch.compile; an eager call raises Unsupported.
    """
    raise Unsupported("spyre::argmax must be called under torch.compile")


@argmax.register_fake
def _(
    x: torch.Tensor,
    dim: Optional[int] = None,
    keepdim: bool = False,
    dtype: torch.dtype = torch.int64,
    nan_first: bool = True,
) -> torch.Tensor:
    return _arg_reduce_fake(x, dim, keepdim, dtype)


@torch.library.custom_op("spyre::argmin", mutates_args=(), device_types="spyre")
def argmin(
    x: torch.Tensor,
    dim: Optional[int] = None,
    keepdim: bool = False,
    dtype: torch.dtype = torch.int64,
    nan_first: bool = True,
) -> torch.Tensor:
    """``torch.argmin`` with the index returned in ``dtype``, as ``spyre::argmax``."""
    raise Unsupported("spyre::argmin must be called under torch.compile")


@argmin.register_fake
def _(
    x: torch.Tensor,
    dim: Optional[int] = None,
    keepdim: bool = False,
    dtype: torch.dtype = torch.int64,
    nan_first: bool = True,
) -> torch.Tensor:
    return _arg_reduce_fake(x, dim, keepdim, dtype)


@torch.library.custom_op("spyre::keep_by_index", mutates_args=(), device_types="spyre")
def keep_by_index(
    values: torch.Tensor,
    indices: torch.Tensor,
    dim: int,
    fill_value: torch.types.Number,
) -> torch.Tensor:
    pass  # Never runs: Inductor lowers this op (lowering.py); the fake gives shapes.


@keep_by_index.register_fake
def _(
    values: torch.Tensor,
    indices: torch.Tensor,
    dim: int,
    fill_value: torch.types.Number,
) -> torch.Tensor:
    return values.new_empty(values.size())


@torch.library.register_kernel("spyre::keep_by_index", ["cpu"])
def keep_by_index_cpu(
    values: torch.Tensor,
    indices: torch.Tensor,
    dim: int,
    fill_value: torch.types.Number,
) -> torch.Tensor:
    # Normalize dim to handle negative indices
    dim = dim % values.ndim
    indices_long = indices.to(torch.long)

    # Create mask: for each position in output, check if value[dim] matches any index
    mask = torch.zeros_like(values, dtype=torch.bool)

    # For each k in the indices dimension, check which values match
    for k in range(indices.shape[dim]):
        idx_k = indices_long.select(dim, k)  # values.shape with dim removed
        idx_k = idx_k.unsqueeze(dim)  # add back dimension

        # Create coordinate tensor reshaped for broadcasting
        shape = [1] * values.ndim
        shape[dim] = values.shape[dim]
        coords = torch.arange(
            values.shape[dim], device=values.device, dtype=torch.long
        ).view(shape)

        # Mark where values[dim] == indices[k, ...]
        mask = mask | (coords == idx_k)

    return torch.where(mask, values, torch.full_like(values, fill_value))


@torch.library.custom_op("spyre::mask_by_index", mutates_args=(), device_types="spyre")
def mask_by_index(
    values: torch.Tensor,
    indices: torch.Tensor,
    dim: int,
    fill_value: torch.types.Number,
) -> torch.Tensor:
    pass  # Never runs: Inductor lowers this op (lowering.py); the fake gives shapes.


@mask_by_index.register_fake
def _(
    values: torch.Tensor,
    indices: torch.Tensor,
    dim: int,
    fill_value: torch.types.Number,
) -> torch.Tensor:
    return values.new_empty(values.size())


@torch.library.register_kernel("spyre::mask_by_index", ["cpu"])
def mask_by_index_cpu(
    values: torch.Tensor,
    indices: torch.Tensor,
    dim: int,
    fill_value: torch.types.Number,
) -> torch.Tensor:
    # Normalize dim to handle negative indices
    dim = dim % values.ndim
    indices_long = indices.to(torch.long)

    # Create mask: for each position in output, check if value[dim] matches any index
    mask = torch.zeros_like(values, dtype=torch.bool)

    # For each k in the indices dimension, check which values match
    for k in range(indices.shape[dim]):
        idx_k = indices_long.select(dim, k)  # values.shape with dim removed
        idx_k = idx_k.unsqueeze(dim)  # add back dimension

        # Create coordinate tensor reshaped for broadcasting
        shape = [1] * values.ndim
        shape[dim] = values.shape[dim]
        coords = torch.arange(
            values.shape[dim], device=values.device, dtype=torch.long
        ).view(shape)

        # Mark where values[dim] == indices[k, ...]
        mask = mask | (coords == idx_k)

    return torch.where(mask, torch.full_like(values, fill_value), values)


@torch.library.custom_op("spyre::gelu", mutates_args=(), device_types="spyre")
def gelu(
    input: torch.Tensor,
    approximate: str = "none",
) -> torch.Tensor:
    pass  # Never runs: Inductor lowers this op (lowering.py); the fake gives shapes.


@gelu.register_fake
def _(input: torch.Tensor, approximate: str = "none"):
    return input.new_empty(input.size())


@torch.library.custom_op("spyre::silu", mutates_args=(), device_types="spyre")
def silu(
    input: torch.Tensor,
) -> torch.Tensor:
    return aten.div.Tensor(input, 1 + aten.exp.default(-input))


@silu.register_fake
def _(input: torch.Tensor):
    return input.new_empty(input.size())


@torch.library.custom_op("spyre::clamp", mutates_args=(), device_types="spyre")
def clamp(
    input: torch.Tensor,
    min: Optional[torch.types.Number] = None,
    max: Optional[torch.types.Number] = None,
) -> torch.Tensor:
    pass  # Never runs: Inductor lowers this op (lowering.py); the fake gives shapes.


@clamp.register_fake
def _(
    input: torch.Tensor,
    min: Optional[torch.types.Number] = None,
    max: Optional[torch.types.Number] = None,
):
    return input.new_empty(input.size())


@torch.library.custom_op("spyre::shift_left", mutates_args=(), device_types="spyre")
def shift_left(input: torch.Tensor, amount: int) -> torch.Tensor:
    """``input << amount`` in each lane of an int32 tensor.

    ``amount`` is a constant below the lane width, 32 bits. It is an
    instruction immediate on the device, so it is an ``int`` rather than a tensor;
    the ``aten`` shift decompositions bring other amounts to their torch result
    before reaching this op.
    """
    pass


@shift_left.register_fake
def _(input: torch.Tensor, amount: int):
    return input.new_empty(input.size())


@torch.library.custom_op("spyre::shift_right", mutates_args=(), device_types="spyre")
def shift_right(input: torch.Tensor, amount: int) -> torch.Tensor:
    """``input >> amount``, sign-filling, in each lane of an int32 tensor.

    See ``shift_left``.
    """
    pass


@shift_right.register_fake
def _(input: torch.Tensor, amount: int):
    return input.new_empty(input.size())


@torch.library.custom_op("spyre::empty", mutates_args=(), device_types="spyre")
def spyre_empty(
    size: Sequence[int],
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    # Eager-mode simulation: allocate on CPU and move to the Spyre device.
    # This is not a compute fallback — on hardware the compiled kernel receives
    # a device allocation from SpyreAllocator with no host-side initialisation.
    tmp = torch.empty(size, dtype=dtype, device="cpu")
    return tmp.to(device)


@spyre_empty.register_fake
def _(
    size: Sequence[int],
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
):
    return torch.empty(size, dtype=dtype, device="spyre")


def _stl_fx_repr(stl):
    """Source that rebuilds ``stl`` in generated FX code (opaque registration)."""
    code = (
        f"SpyreTensorLayout({list(stl.device_size)}, {list(stl.stride_map)}, "
        f"{stl.device_dtype}, {dict(stl.valid_elements)}, {stl.element_arrangement})"
    )
    return code, {
        "SpyreTensorLayout": SpyreTensorLayout,
        "DataFormats": DataFormats,
        "ElementArrangement": ElementArrangement,
    }


def _register_stl_as_constant() -> None:
    """Let a ``SpyreTensorLayout`` be an argument of a custom op under torch.compile.

    Dynamo cannot hold a pybind11 object in the graph unless torch knows it as an
    opaque constant, which needs ``__eq__``, ``__hash__`` (both bound in C++) and
    ``__fx_repr__``.  A layout is immutable, so a constant is safe, and a different
    layout is a different guard, so it recompiles.

    ``torch._library.opaque_object`` is a private API (torch 2.14); recheck this on a
    PyTorch upgrade.
    """
    from torch._library.opaque_object import register_custom_class

    SpyreTensorLayout.__fx_repr__ = _stl_fx_repr
    register_custom_class(SpyreTensorLayout, typ="constant")


_register_stl_as_constant()


# The dtypes torch.full(device_layout=) takes: every dtype the identity op handles.
FULL_LAYOUT_DTYPES = DtypeOpTable.identity_dtypes()


def check_full_dtype(dtype: torch.dtype) -> None:
    """Reject a dtype that torch.full(device_layout=) does not take."""
    if dtype not in FULL_LAYOUT_DTYPES:
        names = ", ".join(sorted(str(d).split(".")[-1] for d in FULL_LAYOUT_DTYPES))
        raise TypeError(
            f"spyre::full_with_layout: device_layout= only supports {names}, "
            f"got {dtype}"
        )


def check_layout_dtype(layout: SpyreTensorLayout, dtype: torch.dtype) -> None:
    """Reject a layout whose device data format is not the one ``dtype`` uses.

    ``empty_with_layout`` does not compare the two and would allocate with the
    mismatch, so the mistake would only show as wrong values.
    """
    expected = get_device_dtype(dtype)
    if layout.device_dtype != expected:
        raise TypeError(
            f"spyre::full_with_layout: layout device_dtype {layout.device_dtype} "
            f"does not match dtype {dtype}, which uses {expected}"
        )


def check_layout_size(layout: SpyreTensorLayout, size: Sequence[int]) -> None:
    """Reject a layout that was built for a different host shape than ``size``.

    ``empty_with_layout`` does not compare them, so a mismatch would only show as a
    confusing compile failure or wrong values.  ``valid_elements`` holds the host
    extent of each host dim (1 for a sparse stick), so the check compares the
    non-unit values of it with the non-unit extents of ``size``.  Size-1 extents are
    dropped, so a layout for ``[1, 64]`` passes for ``[64]``, and neither the order of
    the extents nor the strides is compared.
    """
    if not all(type(s) is int for s in size):
        # A symbolic size: int() would specialize it to a constant and hide the
        # dynamic dim, and lower_full_with_layout rejects it anyway.
        return
    want = sorted(s for s in size if s != 1)
    have = sorted(int(v) for v in dict(layout.valid_elements).values() if v != 1)
    if want != have:
        raise TypeError(
            f"spyre::full_with_layout: layout {layout} was built for host extents "
            f"{have}, not size {list(size)}"
        )


# No device_types="spyre" here: this op also runs on CPU (the device.type check
# below is the intentional fallback), so don't add device_types= to it.
@torch.library.custom_op("spyre::full_with_layout", mutates_args=())
def spyre_full_with_layout(
    size: Sequence[int],
    fill_value: float,
    device: torch.device,
    dtype: torch.dtype,
    layout: SpyreTensorLayout,
) -> torch.Tensor:
    check_full_dtype(dtype)
    check_layout_dtype(layout, dtype)
    check_layout_size(layout, size)
    if device.type != "spyre":
        return torch.full(list(size), fill_value, dtype=dtype, device=device)
    # empty_with_layout is a direct pybind11 call and this op takes no tensor
    # argument, so the dispatcher never starts the runtime for it: bring it up here
    # or a first-op call fails with "RuntimeContext not created" (issue #6129).
    ensure_runtime_initialized()
    t = empty_with_layout(tuple(size), layout, dtype, device, False, None)
    t.fill_(fill_value)
    return t


@spyre_full_with_layout.register_fake
def _(
    size: Sequence[int],
    fill_value: float,
    device: torch.device,
    dtype: torch.dtype,
    layout: SpyreTensorLayout,
) -> torch.Tensor:
    check_full_dtype(dtype)
    check_layout_dtype(layout, dtype)
    check_layout_size(layout, size)
    # TODO: empty_with_layout follows the layout's stride_map, so for a non-row-major
    # map the real strides differ from these contiguous ones (only visible on the
    # eager and aot_eager backends).
    return torch.empty(size, dtype=dtype, device=device)


@torch.library.custom_op("spyre::logical_not", mutates_args=(), device_types="spyre")
def logical_not(input: torch.Tensor) -> torch.Tensor:
    pass  # Unused: aten.logical_not is decomposed instead (decompositions.py).


@logical_not.register_fake
def _(input: torch.Tensor):
    return input.new_empty(input.size())


def _narrow_broadcast_dims(src: torch.Tensor) -> torch.Tensor:
    # A stride-0 dim repeats one value: keep one, lower_spyre_from_d2d expands it.
    for d in range(src.dim()):
        if src.stride(d) == 0 and src.size(d) > 1:
            src = src.narrow(d, 0, 1)
    return src


@torch.library.custom_op(
    "spyre::copy_from_d2d", mutates_args=("dst",), device_types="spyre"
)
# dynamic=False: dynamo's auto-dynamic promotes a SIZE to a symbol after the
# second distinct value, exactly as it does for ints (fought off below with
# specialize_int) -- and the Spyre lowering then silently bakes ONE concrete
# extent into the SDSC while dynamo reuses the "dynamic" graph for every later
# size. A d2d copy of a prefix view then writes the baked extent, not the
# view's (#3826: overran dst and corrupted attention write-back downstream).
# Static per-shape traces are the codebase's standing pattern -- every other
# compile_once site already passes dynamic=False -- and cache_size_limit is
# bumped to 1024 for precisely this one-binary-per-variant regime.
@compile_once("spyre.copy_from_d2d", dynamic=False)
def copy_from_d2d(
    src: torch.Tensor,
    dst: torch.Tensor,
    src_off: int,
    dst_off: int,
    compiled,
) -> None:
    # src_off/dst_off are the src/dst storage_offsets, passed as explicit ints
    # because a sliced tensor's offset is invisible to the compiled kernel
    # otherwise: a graph input's storage_offset is dropped by Inductor (its
    # FixedLayout.offset is 0 and SpyreTensorLayout has no offset field), so the
    # kernel binds the storage BASE pointer and reads from element 0. The
    # lowering (lower_spyre_from_d2d) consumes these ints to re-introduce the
    # offsets in-graph via a ReinterpretView, putting them into the coordinate
    # that superdsc bakes into the SDSC binary.
    #
    # specialize_int=True is required on top of that: dynamo's TENSOR_MATCH
    # guard keys on dtype/device/size/stride but NOT storage_offset, and its
    # default auto-dynamic promotes the offset int to a symbol after the second
    # distinct value — a symbolic offset cannot be baked as a constant into the
    # coordinate. specialize_int installs int-equality guards so each distinct
    # offset triggers a fresh trace and a fresh SDSC binary with the offset
    # baked as a constant. This mirrors the spyre.overwrite fix above (PR
    # #2084). Patch is call-scoped to leave process-wide dynamo behavior alone.
    # Note: one compiled binary per unique (input shape, offsets) tuple;
    # dynamo's cache_size_limit is bumped to 1024 in torch_spyre/__init__.py.
    src = _narrow_broadcast_dims(src)
    with torch._dynamo.config.patch(specialize_int=True):
        return compiled(src, dst, src_off, dst_off)


@copy_from_d2d.register_fake
def _(
    src: torch.Tensor,
    dst: torch.Tensor,
    src_off: int,
    dst_off: int,
) -> None:
    pass  # dst is mutated in place; the op returns nothing.


@torch.library.custom_op("spyre::to_dtype_d2d", mutates_args=(), device_types="spyre")
@compile_once("spyre.to_dtype_d2d", dynamic=False)
def to_dtype_d2d(
    src: torch.Tensor,
    dtype: torch.dtype,
    src_off: int,
    compiled,
) -> torch.Tensor:
    """Run an eager same-device dtype conversion as a compiled Spyre op.

    The explicit offset is required for the same reason as copy_from_d2d:
    Inductor otherwise drops a graph input view's storage offset. Returning the
    converted tensor (rather than mutating a preallocated destination) also lets
    ``propagate_layouts`` attach the conversion's staggered element arrangement
    to the compiled graph's output layout.
    """
    with torch._dynamo.config.patch(specialize_int=True):
        return compiled(src, dtype, src_off)


@to_dtype_d2d.register_fake
def _(src: torch.Tensor, dtype: torch.dtype, src_off: int) -> torch.Tensor:
    return torch.empty_like(src, dtype=dtype)


# Copy src into dst, guaranteed to survive both Inductor's remove_noop_ops
# pass (unlike aten.copy_, this op is not in noop_registry) and
# AOTAutograd's dead-code elimination when dst is never read again in the
# same trace (issue #4126). Use this to guarantee a copy survives to the
# coarse tile validator.
#
# mutates_args=() (not ("dst",)) so the schema carries no alias_info. This
# is required for two independent reasons that turn out to be the same
# underlying constraint:
#   1. It lets this op be called from inside a decomposition traced by
#      torch.compile (e.g. spyre__sdpa_overrideable) without tripping
#      aot_autograd's assert_functional_graph, which rejects any node
#      whose OpOverload schema is_mutable.
#   2. It is a precondition for effects registration below: has_effects()
#      unconditionally returns False for any op with an aliasing schema,
#      so a mutates_args=("dst",) op can never be made DCE-safe this way.
#
# CALLERS MUST REASSIGN THE RETURN VALUE: dst = copy_forced(src, dst).
# Because this op has no alias_info, AOTAutograd never threads its
# mutation into the caller's own dataflow -- unlike the old
# mutates_args=("dst",) design, whose auto_functionalized_v2 getitem was
# spliced back into every later read of dst automatically. Here, a
# discarded return value means later reads of the old `dst` Python
# variable see the *pre-copy* value; only the reassigned variable sees
# the write. A void call (`copy_forced(src, dst)` with no reassignment)
# is only correct when dst is never read again in the same trace.
#
# _register_effectful_op below wraps every call in
# torch.ops.higher_order.with_effects at trace time, threading a token
# through it. That keeps the call node alive through ordinary FX DCE
# regardless of whether the caller's dst is read again -- unlike a
# mutates_args-based op, whose auto_functionalized_v2 getitem is silently
# removed when unread (see issue #4126). Inductor's own generic
# with_effects lowering delegates straight to lower_spyre_copy_forced
# below and marks the resulting scheduler op has_side_effects=True, so it
# is additionally protected from the scheduler's own DCE (see
# _spyre_scheduler_node_has_side_effects in patches.py).
@torch.library.custom_op("spyre::copy_forced", mutates_args=(), device_types="spyre")
def copy_forced(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(dst).copy_(src)


@copy_forced.register_fake
def _(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(dst)


@torch.library.register_kernel("spyre::copy_forced", ["cpu"])
def copy_forced_cpu(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(dst).copy_(src)


torch._higher_order_ops.effects._register_effectful_op(
    torch.ops.spyre.copy_forced.default,
    torch._higher_order_ops.effects._EffectType.ORDERED,
)


@torch.library.custom_op("spyre::copy", mutates_args=(), device_types="spyre")
def copy(x: torch.Tensor) -> torch.Tensor:
    """A contiguous copy of ``x`` in a buffer of its own, which the compiler keeps.

    For a decomposition that needs its own buffer: Inductor drops a clone whose
    output matches its input, and copy_forced writes by a mutation into another
    buffer. The lowering is one pointwise copy that reads ``x`` through its view.
    """
    return x.clone(memory_format=torch.contiguous_format)


@copy.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return x.new_empty(x.size())


# Copy input into output starting at offsets along dimensions dims and
# return the updated output.
@torch.library.custom_op(
    "spyre::overwrite", mutates_args=("output",), device_types="spyre"
)
# dynamic=False for the same reason as copy_from_d2d above (#3826): a varying
# input size must trigger a fresh static trace, never an auto-dynamic graph
# whose frozen extent scatters the wrong number of elements.
@compile_once("spyre.overwrite", dynamic=False)
def overwrite(
    input: torch.Tensor,
    output: torch.Tensor,
    dims: Sequence[int],
    offsets: Sequence[int],
    compiled,
) -> None:
    # specialize_int=True installs int-equality guards on the int-list
    # args so each unique (dims, offsets) triggers a fresh trace and a
    # fresh SDSC binary; without this dynamo's default specialize_int=
    # False reuses one baked binary across all values and scatters all
    # writes to the first call's offset (see test_overwrite.py).
    # Patch is call-scoped to leave process-wide dynamo behavior alone.
    # Note: this gives one compiled binary per unique (input shape, dims,
    # offsets) tuple. dynamo's cache_size_limit is bumped to 1024 in
    # torch_spyre/__init__.py — long-running workloads that scatter into
    # many distinct slots can blow past that. Symbolic offsets (one
    # binary, any value) are tracked in issues #220 / #1371-3.
    with torch._dynamo.config.patch(specialize_int=True):
        return compiled(input, output, dims, offsets)


@overwrite.register_fake
def _(
    input: torch.Tensor,
    output: torch.Tensor,
    dims: Sequence[int],
    offsets: Sequence[int],
) -> None:
    return None


@torch.library.register_kernel("spyre::overwrite", ["cpu"])
def overwrite_cpu(
    input: torch.Tensor,
    output: torch.Tensor,
    dims: Sequence[int],
    offsets: Sequence[int],
) -> None:
    sliced_t = output
    for i, dim in enumerate(dims):
        sliced_t = torch.narrow(sliced_t, dim, offsets[i], input.size(dim))
    sliced_t.copy_(input)


@torch.library.custom_op("spyre::overwrite_f", mutates_args=(), device_types="spyre")
def overwrite_f(
    input: torch.Tensor,
    output: torch.Tensor,
    dims: Sequence[int],
    offsets: Sequence[int],
) -> torch.Tensor:
    result = output.clone()
    torch.ops.spyre.overwrite(input, result, dims, offsets)
    return result


@overwrite_f.register_fake
def _(
    input: torch.Tensor,
    output: torch.Tensor,
    dims: Sequence[int],
    offsets: Sequence[int],
) -> torch.Tensor:
    return output.clone()


inplaceable_ops[torch.ops.spyre.overwrite_f.default] = InplaceableOp(
    torch.ops.spyre.overwrite.default, 1
)


@torch.library.custom_op("spyre::restickify", mutates_args=(), device_types="spyre")
def restickify(  # type: ignore[empty-body]
    x: torch.Tensor,
) -> torch.Tensor:
    pass


@torch.library.custom_op("spyre::unfold", mutates_args=(), device_types="spyre")
def spyre_unfold(
    input: torch.Tensor,
    kernel_size: Sequence[int],
    dilation: Optional[Sequence[int]] = None,
    padding: Optional[Sequence[int]] = None,
    stride: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """
    Im2col unfold operation via torch.nn.functional.unfold.
    Converts (N, C, H, W) input to (N, C*K_h*K_w, L) where L = H_out * W_out.
    Uses CPU fallback for the unfold operation.
    """

    dilation = dilation or (1, 1)
    padding = padding or (0, 0)
    stride = stride or (1, 1)

    warn_fallback("torch.ops.spyre.unfold")
    # Move to CPU, perform unfold, move back to Spyre
    input_cpu = input.to("cpu")
    result_cpu = torch.nn.functional.unfold(
        input_cpu,
        kernel_size=kernel_size,
        dilation=dilation,
        padding=padding,
        stride=stride,
    )
    return result_cpu.to(input.device)


@spyre_unfold.register_fake
def _(
    input: torch.Tensor,
    kernel_size: Sequence[int],
    dilation: Optional[Sequence[int]] = None,
    padding: Optional[Sequence[int]] = None,
    stride: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    dilation = dilation or (1, 1)
    padding = padding or (0, 0)
    stride = stride or (1, 1)

    N, C, H_in, W_in = input.shape
    K_h, K_w = kernel_size
    dil_h, dil_w = dilation
    pad_h, pad_w = padding
    stride_h, stride_w = stride

    H_out = (H_in + 2 * pad_h - dil_h * (K_h - 1) - 1) // stride_h + 1
    W_out = (W_in + 2 * pad_w - dil_w * (K_w - 1) - 1) // stride_w + 1

    return input.new_empty((N, C * K_h * K_w, H_out * W_out))


@torch.library.custom_op(
    "spyre::reshape_via_cpu", mutates_args=(), device_types="spyre"
)
def spyre_reshape_via_cpu(
    input: torch.Tensor,
    shape: Sequence[int],
) -> torch.Tensor:
    """
    Reshape operation that executes on CPU to avoid stick-alignment issues.

    When reshaping produces a shape with innermost dimension that doesn't align
    with stick boundaries (64 elements for fp16), the Inductor coordinate
    computation fails. This op moves to CPU, reshapes, then moves back to Spyre.

    This is similar to unfold, which also uses CPU fallback for correct layouts.
    """
    warn_fallback("torch.ops.spyre.reshape_via_cpu")
    input_cpu = input.to("cpu")
    # reshape() can return a non-contiguous VIEW -- e.g. squeezing a size-1 dim
    # out of a non-contiguous/permuted input -- but the register_fake below
    # advertises a *contiguous* new_empty(shape), so force contiguity so the real
    # output matches the fake stride and inductor's assert_size_stride holds for
    # every caller.
    result_cpu = input_cpu.reshape(shape).contiguous()
    return result_cpu.to(input.device)


@spyre_reshape_via_cpu.register_fake
def _(
    input: torch.Tensor,
    shape: Sequence[int],
) -> torch.Tensor:
    return input.new_empty(shape)


@torch.library.custom_op(
    "spyre::cumsum_cpu_fallback", mutates_args=(), device_types="spyre"
)
def spyre_cumsum_cpu_fallback(
    input: torch.Tensor, dim: int, dtype: torch.dtype
) -> torch.Tensor:
    """torch.cumsum on CPU, for the cases spyre_cumsum does not run on Spyre."""
    warn_fallback("torch.ops.spyre.cumsum_cpu_fallback")
    return torch.cumsum(input.to("cpu"), dim=dim, dtype=dtype).to(input.device)


@spyre_cumsum_cpu_fallback.register_fake
def _(input: torch.Tensor, dim: int, dtype: torch.dtype) -> torch.Tensor:
    return input.new_empty(input.shape, dtype=dtype)


@torch.library.custom_op("spyre::batched_matmul", mutates_args=(), device_types="spyre")
def batched_matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:  # type: ignore[empty-body]
    pass


@batched_matmul.register_fake
def _(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    batch_shape = torch.broadcast_shapes(x.shape[:-2], y.shape[:-2])
    output_shape = [*batch_shape, x.shape[-2], y.shape[-1]]
    return x.new_empty(output_shape)


@torch.library.custom_op("spyre::conv2d", mutates_args=(), device_types="spyre")
def spyre_conv2d(
    input: torch.Tensor,
    weight: torch.Tensor,
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
    groups: int,
) -> torch.Tensor:  # type: ignore[empty-body]
    pass


def _conv_output_shape(
    input: torch.Tensor,
    weight: torch.Tensor,
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
) -> list[int]:
    """Output shape for spyre.conv2d, for a rank-3 (1-D) or rank-4 (2-D) input.

    Rank 3 is a conv1d, which is lowered natively at rank 3 rather than via a
    reshape to rank 4 (``lower_depthwise_conv2d`` for the depthwise case,
    ``lower_convolution`` for the direct path), so the output keeps the input's
    rank: ``(N, C_in, L) -> (N, C_out, L_out)``.  ``C_out`` is read from the
    weight's dim 0, which holds for both, so the arithmetic is grouping-agnostic.
    """
    if input.dim() == 3:
        N, _C_in, L_in = input.shape
        C_out, _C_in_g, kL = weight.shape
        L_out = (L_in + 2 * padding[0] - dilation[0] * (kL - 1) - 1) // stride[0] + 1
        return [N, C_out, L_out]

    # Compute output shape: (N, C_out, H_out, W_out)
    N, C_in, H_in, W_in = input.shape
    C_out, C_in_g, kH, kW = weight.shape

    H_out = (H_in + 2 * padding[0] - dilation[0] * (kH - 1) - 1) // stride[0] + 1
    W_out = (W_in + 2 * padding[1] - dilation[1] * (kW - 1) - 1) // stride[1] + 1

    return [N, C_out, H_out, W_out]


@spyre_conv2d.register_fake
def _(
    input: torch.Tensor,
    weight: torch.Tensor,
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
    groups: int,
) -> torch.Tensor:
    return input.new_empty(_conv_output_shape(input, weight, stride, padding, dilation))


@torch.library.custom_op(
    "spyre::conv2d_with_bias", mutates_args=(), device_types="spyre"
)
def spyre_conv2d_with_bias(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
    groups: int,
) -> torch.Tensor:  # type: ignore[empty-body]
    pass


@spyre_conv2d_with_bias.register_fake
def _(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
    groups: int,
) -> torch.Tensor:
    return input.new_empty(_conv_output_shape(input, weight, stride, padding, dilation))


@torch.library.custom_op("spyre::constant", mutates_args=(), device_types="spyre")
def spyre_constant(
    fill_value: torch.types.Number, dtype: torch.dtype, device: torch.device
) -> torch.types.Number:
    # This custom operator marks scalar constant in the FX graph.
    # Returning the scalar constant to avoid change in the operator schema which
    # consume the scalar constant as input.
    # This node will have a special handling at lowering to convert the scalar
    # constant to tensor.
    return fill_value


@spyre_constant.register_fake
def _constant(
    fill_value: torch.types.Number, dtype: torch.dtype, device: torch.device
) -> torch.types.Number:
    return fill_value


@torch.library.custom_op("spyre::arange", mutates_args=(), device_types="spyre")
def spyre_arange(
    length: int,
    dtype: torch.dtype,
    device: torch.device,
    column: bool = False,
    owned: bool = False,
) -> torch.Tensor:
    # Marks a cacheable coordinate in the FX graph: the [0, length) ramp, or its
    # [length, 1] column form when column is set.  Lowering turns this into a
    # SpyreArangeFallback, whose codegen emits the memoized runtime call.  owned
    # asks for a private copy rather than the shared cached buffer.  The op has
    # no eager kernel: an eager torch.arange compiles its decomposition, and only
    # a frame Dynamo gives up on (past its recompile limit) would reach this.
    raise RuntimeError(
        "spyre::arange runs only inside a compiled graph; it has no eager kernel"
    )


@spyre_arange.register_fake
def _arange(
    length: int,
    dtype: torch.dtype,
    device: torch.device,
    column: bool = False,
    owned: bool = False,
) -> torch.Tensor:
    size = (length, 1) if column else (length,)
    return torch.empty(size, dtype=dtype, device=device)


@torch.library.custom_op("spyre::to_dtype_cpu", mutates_args=(), device_types="spyre")
def to_dtype_cpu(input: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    warn_fallback(f"conversion from {input.dtype} to {dtype}")
    return input.cpu().to(dtype=dtype).to(input.device)


@to_dtype_cpu.register_fake
def _(input: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return torch.empty_like(input, dtype=dtype)


@torch.library.custom_op("spyre::qfp8ch", mutates_args=(), device_types="spyre")
def qfp8ch(input: torch.Tensor) -> torch.Tensor:
    """
    Channel-wise FP8 format conversion (pointwise, optimized for matmul).

    Converts input tensor to FP8 E4M3 format with channel-wise semantics.
    This operation ONLY performs format conversion - scaling must be done separately.

    Args:
        input: Input tensor (FP16/BF16/FP32) to convert to FP8
               Should already be scaled and clamped

    Returns:
        FP8 E4M3 tensor (same shape as input)

    Maps to: deeptools Qfp8ch operation
    """
    pass


@qfp8ch.register_fake
def _(input: torch.Tensor) -> torch.Tensor:
    # Output is FP8 with same shape as input
    return torch.empty(input.size(), dtype=torch.float8_e4m3fn, device=input.device)


# Both quantize_fp8_with_scale and quantize_weight_fp8_with_scale share the same
# pipeline; the only difference is the final format-conversion kernel:
#   1. Compute inverse scale: safe_recip = where(scale == 0, 1.0, 1 / scale)
#   2. Scale and clamp:       x_clamped = clamp(x * safe_recip, -448, 448)
#   3. Format conversion:     qfp8ch (activation) or qfp8wt (weight)  (POINTWISE)
#
# Step 1 guards against reciprocal(0.0) evaluating to NaN on Spyre hardware so
# that scaled inputs remain finite and dequantize with scale=0 evaluates to 0.0
# (see #3037). For callers with hot-path constraints, inv_scale can be
# pre-computed and passed directly to the underlying spyre.qfp8ch / spyre.qfp8wt
# decomposition ops.


@torch.library.custom_op(
    "spyre::quantscalepertokenfp8", mutates_args=(), device_types="spyre"
)
@compile_once("spyre.quantscalepertokenfp8", dynamic=False)
def quantscalepertokenfp8(
    input: torch.Tensor, scale_ub: float = FP8_E4M3FN_MAX, compiled=None
) -> torch.Tensor:
    """
    Compute per-token quantization scale for FP8 conversion.

    Maps to the deeptools ``quantscalepertokenfp8`` fused operator.
    The hardware executes the following sequence of FP16 operations per token:

    1. ``amax = max(abs(input), dim=-1, keepdim=True)``
       — absolute-maximum reduction over the hidden (stick) dimension.
    2. ``scale = amax * mulConst``
       — multiply by ``mulConst`` (= ``1 / scale_ub``, FP16-encoded).
    3. ``scale = max(scale, clipMin)``
       — clamp from below; ``clipMin`` = ``QUANTSCALEPERTOKENFP8_CLIP_MIN``
       (prevents the scale from collapsing to zero for all-zero or very small tokens).
    4. ``scale = min(scale, clipMax)``
       — clamp from above; ``clipMax`` = ``QUANTSCALEPERTOKENFP8_CLIP_MAX``
       (prevents FP16 overflow for very large tokens).

    The FP16 encoding of ``mulConst`` introduces up to one ULP of rounding
    relative to a float32 reference, so device output may differ from a plain
    ``amax / scale_ub`` by up to ~2 × FP16 epsilon (≈ 9.8e-4 relative error).

    Args:
        input: Input tensor (FP16), shape [*, hidden].
        scale_ub: Upper bound for scaling; ``mulConst = 1 / scale_ub`` is
            FP16-encoded before use on device.
            Default: ``FP8_E4M3FN_MAX`` (448.0).

    Returns:
        Per-token scale tensor (FP16), shape [*, 1].

    Example:
        >>> x = torch.randn(2, 4, 4096, dtype=torch.float16, device='spyre')
        >>> scale = torch.ops.spyre.quantscalepertokenfp8(x)
        >>> # scale.shape = [2, 4, 1]
        >>> x_fp8 = torch.ops.spyre.quantize_fp8_with_scale(x, scale)

    Note:
        - Supports eager mode via compile_once decorator
    """
    return compiled(input, scale_ub)


@quantscalepertokenfp8.register_fake
def _(input: torch.Tensor, scale_ub: float = FP8_E4M3FN_MAX) -> torch.Tensor:
    if input.ndim < 1:
        raise ValueError(
            "quantscalepertokenfp8 requires input with at least 1 dimension "
            "(the hidden dim to reduce), got a scalar (ndim=0)."
        )
    out_shape = list(input.shape)
    out_shape[-1] = 1
    return torch.empty(out_shape, dtype=input.dtype, device=input.device)


@torch.library.custom_op(
    "spyre::quantize_fp8_with_scale", mutates_args=(), device_types="spyre"
)
@compile_once("spyre.quantize_fp8_with_scale", dynamic=False)
def quantize_fp8_with_scale(
    input: torch.Tensor, scale: torch.Tensor, compiled
) -> torch.Tensor:
    """Quantize FP16 activation tensor to FP8 using a pre-computed scale.

    Implements the four-step pipeline described above using qfp8ch for the
    final format conversion (activation / channel layout).

    Args:
        input: FP16 activation tensor to quantize, shape [batch, seq, hidden]
        scale: Quantization scale (FP16), shape [batch, seq, 1]

    Returns:
        FP8 E4M3 tensor with the same shape as input.

    Note:
        - Supports eager mode via compile_once decorator
    """
    return compiled(input, scale)


@quantize_fp8_with_scale.register_fake
def _(input: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    # Output is FP8 with same shape as input
    return torch.empty(input.size(), dtype=torch.float8_e4m3fn, device=input.device)


# NOTE: Do NOT add a second @torch.library.custom_op registration for this op.
# A duplicate with a pass body was introduced in commit 8f2e78ff and silently
# overwrote this implementation at import time, causing None returns in eager mode.
@torch.library.custom_op(
    "spyre::quantize_weight_fp8_with_scale", mutates_args=(), device_types="spyre"
)
@compile_once("spyre.quantize_weight_fp8_with_scale", dynamic=False)
def quantize_weight_fp8_with_scale(
    input: torch.Tensor, scale: torch.Tensor, compiled
) -> torch.Tensor:
    """Quantize FP16 weight tensor to FP8 using a pre-computed scale.

    Implements the four-step pipeline described above using qfp8wt for the
    final format conversion (weight / kernel layout).

    Args:
        input: FP16 weight tensor to quantize
        scale: Quantization scale (FP16)

    Returns:
        FP8 E4M3 tensor with the same shape as input.

    Note:
        - Supports eager mode via compile_once decorator
    """
    return compiled(input, scale)


@quantize_weight_fp8_with_scale.register_fake
def _(input: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    # Output is FP8 with same shape as input
    return torch.empty(input.size(), dtype=torch.float8_e4m3fn, device=input.device)


@torch.library.custom_op(
    "spyre::dequantize_fp8_with_scale", mutates_args=(), device_types="spyre"
)
@compile_once("spyre.dequantize_fp8_with_scale", dynamic=False)
def dequantize_fp8_with_scale(
    input: torch.Tensor, scale: torch.Tensor, compiled
) -> torch.Tensor:
    """
    Dequantize FP8 tensor to FP16 using pre-computed scale.

    Performs two steps:
    1. Convert FP8 to FP16: x_fp16 = fp8todl16(x) (dtype conversion)
    2. Scale the output: x_scaled = x_fp16 * scale (POINTWISE)

    Args:
        input: Input tensor (FP8) to dequantize, shape [batch, seq, hidden]
        scale: Dequantization scale (FP16), shape [batch, seq, 1]

    Returns:
        FP16 tensor (same shape as input)

    Note:
        - Supports eager mode via compile_once decorator
        - Uses fp8todl16 operation for FP8→FP16 conversion
        - Scale must be FP16, NOT FP32
    """
    return compiled(input, scale)


@dequantize_fp8_with_scale.register_fake
def _(input: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    # Output is FP16 with same shape as input
    return torch.empty(input.size(), dtype=torch.float16, device=input.device)


@torch.library.custom_op("spyre::scaled_mm", mutates_args=(), device_types="spyre")
def scaled_mm(
    mat1: torch.Tensor, mat2: torch.Tensor, out_dtype: Optional[torch.dtype] = None
) -> torch.Tensor:  # type: ignore[empty-body]
    """
    Raw FP8 matrix multiplication, with no scaling or bias applied.

    mat1 [M, K] @ mat2 [K, N] -> [M, N]. Like torch._scaled_mm, this is 2D only:
    use spyre.scaled_bmm, or its raw form spyre.bmm_fp8, for batched operands.

    Scaling (scale_a, scale_b) and bias are intentionally NOT applied here -
    they're applied afterward at the decomposition level by scaled_mm_decomp,
    mirroring how dequantize_fp8_with_scale keeps its FP8->FP16 conversion
    separate from the subsequent scale multiply.
    """
    pass


@scaled_mm.register_fake
def _(
    mat1: torch.Tensor, mat2: torch.Tensor, out_dtype: Optional[torch.dtype] = None
) -> torch.Tensor:
    if mat1.ndim != 2 or mat2.ndim != 2:
        raise ValueError(
            f"spyre.scaled_mm is 2D only, got {list(mat1.shape)} and "
            f"{list(mat2.shape)}. Use spyre.scaled_bmm or spyre.bmm_fp8 for batched "
            "operands."
        )
    output_shape = [mat1.shape[0], mat2.shape[-1]]
    return mat1.new_empty(output_shape, dtype=out_dtype or torch.float16)


@torch.library.custom_op("spyre::bmm_fp8", mutates_args=(), device_types="spyre")
def bmm_fp8(
    mat1: torch.Tensor, mat2: torch.Tensor, out_dtype: Optional[torch.dtype] = None
) -> torch.Tensor:  # type: ignore[empty-body]
    """
    Raw FP8 batched matrix multiplication, with no scaling applied.

    The batched counterpart to spyre.scaled_mm: mat1 [*batch, M, K] @
    mat2 [*batch, K, N] -> [*batch, M, N], with one or two matching leading batch
    dims, or mat1 [B, M, K] @ mat2 [K, N] -> [B, M, N], sharing mat2 across B.

    Scaling is intentionally NOT applied here - scaled_bmm_decomp applies it
    afterward, exactly as scaled_mm_decomp does for spyre.scaled_mm.

    Maps to: deeptools batchmatmulfp8.
    """
    pass


@bmm_fp8.register_fake
def _(
    mat1: torch.Tensor, mat2: torch.Tensor, out_dtype: Optional[torch.dtype] = None
) -> torch.Tensor:
    # [*batch, M, K] @ [*batch, K, N] -> [*batch, M, N]
    output_shape = [*mat1.shape[:-2], mat1.shape[-2], mat2.shape[-1]]
    return mat1.new_empty(output_shape, dtype=out_dtype or torch.float16)


@torch.library.custom_op("spyre::scaled_bmm", mutates_args=(), device_types="spyre")
def scaled_bmm(
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    scale_a: torch.Tensor = None,
    scale_b: torch.Tensor = None,
    out_dtype: Optional[torch.dtype] = None,
    use_fast_accum: bool = False,
) -> torch.Tensor:  # type: ignore[empty-body]
    """
    FP8 batched matrix multiplication with per-tensor scales applied.

    mat1 [*batch, M, K] @ mat2 [*batch, K, N] -> [*batch, M, N], with one or two
    matching leading batch dims, or mat1 [B, M, K] @ mat2 [K, N] -> [B, M, N],
    sharing mat2 across B. Used for FP8 attention QK, e.g.
    query[B, H, S, D] @ key_T[B, H, D, S].

    aten has no batched equivalent of _scaled_mm to decompose from, so this op
    plays that role: scaled_bmm_decomp rewrites it into the raw spyre.bmm_fp8
    followed by the scale multiplies, the same split scaled_mm_decomp performs
    for torch._scaled_mm.

    ``use_fast_accum`` is accepted for signature compatibility with the
    consumers' scaled_bmm and with torch._scaled_mm, but is ignored: Spyre has
    no fast 8-bit accumulation path, so there is no faster mode to select.
    Passing True logs a warning rather than changing behaviour.
    """
    pass


@scaled_bmm.register_fake
def _(
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    scale_a: torch.Tensor = None,
    scale_b: torch.Tensor = None,
    out_dtype: Optional[torch.dtype] = None,
    use_fast_accum: bool = False,
) -> torch.Tensor:
    # [*batch, M, K] @ [*batch, K, N] -> [*batch, M, N]
    output_shape = [*mat1.shape[:-2], mat1.shape[-2], mat2.shape[-1]]
    return mat1.new_empty(output_shape, dtype=out_dtype or torch.float16)


@torch.library.custom_op("spyre::qfp8wt", mutates_args=(), device_types="spyre")
def qfp8wt(input: torch.Tensor) -> torch.Tensor:
    pass  # Never runs: Inductor lowers this op (lowering.py); the fake gives shapes.


@qfp8wt.register_fake
def _(input: torch.Tensor) -> torch.Tensor:
    # Output is FP8 with same shape as input
    return torch.empty(input.size(), dtype=torch.float8_e4m3fn, device=input.device)


@torch.library.custom_op("spyre::causal_mask", mutates_args=(), device_types="spyre")
def causal_mask(
    seqlen_q: int,
    seqlen_kv: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """
    Build a causal additive mask on CPU and transfer to the target device.

    Shape: [1, 1, seqlen_q, seqlen_kv] in natural orientation: query i attends
    to keys 0..i.  Entries are 0.0 (keep) or -inf (masked).  The kept diagonal
    guarantees no fully-masked row (no 0/0 NaN denominator).

    Built entirely on CPU (tril + masked_fill_) so those in-place ops are
    opaque to torch.compile — assert_functional_graph is satisfied and the
    compiled graph only sees the resulting device tensor.  No device_types
    restriction is set because there are no tensor arguments to dispatch on;
    the device is an explicit parameter.
    """
    # Causal boolean lower-triangular pattern: True = attend, False = mask
    causal_cpu = torch.tril(
        torch.ones(seqlen_q, seqlen_kv, dtype=torch.bool, device="cpu")
    )
    mask_cpu = torch.zeros(1, 1, seqlen_q, seqlen_kv, dtype=dtype, device="cpu")
    mask_cpu.masked_fill_(~causal_cpu, float("-inf"))
    return mask_cpu.to(device=device)


@causal_mask.register_fake
def _(
    seqlen_q: int,
    seqlen_kv: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    return torch.empty(1, 1, seqlen_q, seqlen_kv, dtype=dtype, device=device)


@torch.library.custom_op(
    "spyre::sliding_window_attention", mutates_args=(), device_types="spyre"
)
def sliding_window_attention(  # type: ignore[empty-body]
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor,
    window_size: int,
    is_causal: bool,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """
    Sliding-window attention entry point.

    ``query`` is ``[B, Hq, Lq, D]`` and ``key``/``value`` are
    ``[B, Hkv, Lk, D]``. Native GQA preserves K/V at ``Hkv`` and broadcasts
    them over groups of query heads rather than materializing ``Hq`` copies.
    ``Hq`` must be a whole multiple of ``Hkv``. ``attention_mask`` is a runtime
    additive mask with shape ``[B, 1, Lq, Lk]``. It is the sole source of
    position-dependent state: it carries causality, the sliding window,
    unwritten cache rows, and left padding. Keeping that state in a tensor means
    changing a decode position does not specialize the compiled graph.

    ``window_size``, ``is_causal``, and ``scale`` are static model
    configuration. ``is_causal=True`` promises that the mask never allows a
    future key, which lets square prefill read only each query block's physical
    causal window. ``is_causal=False`` makes no causal-layout assumption and
    reads the complete physical cache in bounded chunks; this supports masks
    with bidirectional regions such as Gemma 4's vision blocks. Other shapes,
    including anchored single-token decode and chunked prefill, also consume the
    complete fixed-shape cache because their position is runtime mask data. Use
    a compact cache for decode so that work remains proportional to the sliding
    window rather than the model context.

    The tensor mask always defines the exact attention semantics. Zero-fill
    unwritten cache rows: masked scores are still computed, and adding a mask
    cannot rescue a NaN.

    MUST be called under torch.compile(backend="inductor") on the spyre
    device; the real lowering is in decompositions.py. This eager body is
    intentionally empty, matching spyre::exx2 / spyre::layernormscale.
    """
    pass


@sliding_window_attention.register_fake
def _(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor,
    window_size: int,
    is_causal: bool,
    scale: Optional[float] = None,
) -> torch.Tensor:
    return query.new_empty(query.size())


@torch.library.custom_op("spyre::kv_window", mutates_args=(), device_types="spyre")
def kv_window(  # type: ignore[empty-body]
    key: torch.Tensor,
    value: torch.Tensor,
    read_start: int,
    buffer_width: int,
    num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Read one Q block's slice of the KV cache.

    key/value: [B, Hkv, Lkv, E]. Returns (k_win, v_win), both shaped
    [B, Hkv, buffer_width, E], covering cache rows
    [read_start, read_start + buffer_width). Both outputs retain the native
    KV-head count; the attention decomposition broadcasts them across
    query-head groups and transposes each bounded K tile at the matmul.

    One block per call; the memory planner reuses one window buffer across
    them, so the cost is buffer_width rows for any query length.
    ``read_start`` comes from SlidingWindowPlan, and ``check_window_read``
    bounds it against the *allocation*, never the logical position -- a
    still-filling read routinely runs past the written prefix, where causal
    masking excludes the columns.

    **Preconditions for a compact buffer** (``buffer_origin != 0``), neither
    checked here since this op sees only offsets, never tokens: rows stay
    contiguous and time-ordered, oldest at row 0, no ring/modulo indexing;
    and physical row 0 holds exactly the ``buffer_origin`` the plan was
    given. Maintaining that order is the caller's job and is unproven on this
    backend -- ``aten::roll`` has no lowering, no Spyre decomposition and no
    CPU fallback, and the narrow/cat route it would decompose to is suspect
    (see ``TestKVWindowOp``).

    MUST be called under torch.compile(backend="inductor") on the spyre
    device; the real logic is the lowering in decompositions.py. This eager
    body is intentionally empty.
    """
    pass


@kv_window.register_fake
def _(
    key: torch.Tensor,
    value: torch.Tensor,
    read_start: int,
    buffer_width: int,
    num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    from .sliding_window_plan import check_window_read

    reason = check_window_read(
        read_start=read_start,
        buffer_width=buffer_width,
        cache_capacity=key.size(2),
        num_heads=num_heads,
        num_kv_heads=key.size(1),
        key_shape=tuple(key.shape),
        value_shape=tuple(value.shape),
    )
    if reason is not None:
        raise Unsupported(f"kv_window: {reason}")

    batch, num_kvheads, _, head_dim = key.shape
    k_win = key.new_empty((batch, num_kvheads, buffer_width, head_dim))
    v_win = value.new_empty((batch, num_kvheads, buffer_width, head_dim))
    return k_win, v_win


@torch.library.custom_op(
    "spyre::multi_latent_attention", mutates_args=(), device_types="spyre"
)
def multi_latent_attention(  # type: ignore[empty-body]
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_latent: torch.Tensor,
    k_pe: torch.Tensor,
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    is_causal: bool = False,
    scale: Optional[float] = None,
    absorbed: Optional[bool] = None,
) -> torch.Tensor:
    """
    Multi-head latent attention (MLA) over a compressed KV cache.

    MLA keeps one latent vector per token instead of one key and one value per
    head: ``kv_latent`` is ``[B, Lk, R]`` and ``k_pe`` is ``[B, Lk, Dr]``, both
    shared by every query head. Per-head keys and values exist only as
    ``k_nope = kv_latent @ w_uk[h].T`` and ``v = kv_latent @ w_uv[h].T``; this
    op never requires either to be materialized for the whole cache.

    Shapes, named after the DeepSeek-V3 configuration fields:

    * ``q_nope`` ``[B, H, Lq, Dn]`` -- ``Dn = qk_nope_head_dim``
    * ``q_pe``   ``[B, H, Lq, Dr]`` -- ``Dr = qk_rope_head_dim``, already roped
    * ``kv_latent`` ``[B, Lk, R]``  -- ``R = kv_lora_rank``, already normed
    * ``k_pe``   ``[B, Lk, Dr]``    -- the decoupled roped key, head-shared
    * ``w_uk``   ``[H, Dn, R]``     -- key up-projection
    * ``w_uv``   ``[H, Dv, R]``     -- value up-projection, ``Dv = v_head_dim``
    * returns    ``[B, H, Lq, Dv]``

    ``w_uk`` and ``w_uv`` are the two halves of HuggingFace's ``kv_b_proj``
    weight viewed as ``[H, Dn + Dv, R]``, in that order, so they can be sliced
    from a checkpoint without a transpose.

    ``attention_mask`` is an optional additive mask broadcastable to
    ``[B, 1, Lq, Lk]``; it is the only source of position-dependent state, so
    changing a decode position does not specialize the compiled graph.
    ``is_causal`` adds the usual lower-triangular band on top of it. Zero-fill
    unwritten cache rows: masked scores are still computed, and adding a mask
    cannot rescue a NaN. A row the mask excludes entirely yields zeros rather
    than NaN.

    ``scale`` defaults to ``1 / sqrt(Dn + Dr)`` and is applied to the scores in
    both execution paths, so the absorbed path is not silently rescaled by its
    wider latent query.

    ``absorbed`` selects the execution path and is static configuration, not
    runtime data:

    * ``True`` folds ``w_uk`` into the query (``q_nope @ w_uk[h]``), scores
      against the latent cache directly, accumulates the output in latent
      space and projects it with ``w_uv`` once at the end. Score and
      accumulator rows are ``R`` wide rather than ``Dn``/``Dv``, and no
      per-head key or value is ever formed -- the right trade for decode and
      short chunks.
    * ``False`` projects each K/V tile to per-head keys and values inside the
      counted loop, so the arithmetic is the ordinary ``Dn + Dr`` attention of
      a GQA model with one KV head. Cheaper once the query is long enough to
      amortize the projection over many rows -- the right trade for prefill.
    * ``None`` (default) picks by shape, comparing the two multiply counts.

    Both paths compute the same function and agree to fp16 rounding.

    MUST be called under torch.compile(backend="inductor") on the spyre
    device; the real lowering is in decompositions.py. This eager body is
    intentionally empty, matching spyre::sliding_window_attention.
    """
    pass


@multi_latent_attention.register_fake
def _(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_latent: torch.Tensor,
    k_pe: torch.Tensor,
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    is_causal: bool = False,
    scale: Optional[float] = None,
    absorbed: Optional[bool] = None,
) -> torch.Tensor:
    # Shape only. The argument contract is checked in the decomposition, where
    # a rejection can name the offending tensor; see spyre_sliding_window_
    # attention for the same split.
    return q_nope.new_empty((*q_nope.shape[:-1], w_uv.size(-2)))


@torch.library.custom_op(
    "spyre::linear_attention", mutates_args=(), device_types="spyre"
)
def linear_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    is_causal: bool = True,
    scale: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Linear attention entry point: ``(output, final_state)``.

    ``query`` and ``key`` are ``[B, H, L, Dk]`` and ``value`` is
    ``[B, H, L, Dv]``. Any feature map (for example ``elu(x) + 1``) is applied
    by the caller; this op computes the kernelized attention itself. Causally
    it is the recurrence ``S_t = S_{t-1} + k_t^T v_t``, ``o_t = scale * q_t S_t``
    (the current token is included), so ``output`` is ``[B, H, L, Dv]`` and
    ``final_state`` is the ``[B, H, Dk, Dv]`` state after the last token. With
    ``is_causal=False`` every row reads the state summed over the whole
    sequence.

    ``initial_state`` (``[B, H, Dk, Dv]``, same dtype as ``query``) seeds the
    recurrence. Feeding one call's ``final_state`` into the next is how chunked
    prefill and token-by-token decode continue a sequence: the state is a fixed
    size, unlike a KV cache. ``scale`` defaults to ``Dk ** -0.5``.

    ``chunk_size`` (a multiple of 64, at most 512) is static configuration: the
    sequence is padded at the end to a multiple of it and processed one chunk
    per step with plain matmuls. A larger chunk means fewer steps but a larger
    ``[chunk_size, chunk_size]`` score tile.

    Phase 1 limits, enforced by ``check_linear_attention``: query, key and
    value share one shape apart from ``Dv``; no grouped-query form; no gating or
    decay. The chunk loop is a ``for_each_tile`` loop, so the number of chunks
    is not capped. Each chunk's matmuls accumulate in FP32, but the carried
    state is stored in the 16-bit device format between chunks, so its relative
    error grows slowly with the number of chunks.

    On a Spyre device this MUST be called under torch.compile(backend="inductor");
    the real implementation is the decomposition in decompositions.py, and an
    eager call on a Spyre device raises ``Unsupported`` rather than returning
    nothing. On CPU it runs the fp32 reference recurrence, which is the accuracy
    yardstick for the device path.
    """
    raise Unsupported("spyre::linear_attention must be called under torch.compile")


@linear_attention.register_fake
def _(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    is_causal: bool = True,
    scale: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    reason = check_linear_attention(query, key, value, initial_state, chunk_size, scale)
    if reason is not None:
        raise Unsupported(f"linear_attention: {reason}")

    batch, heads, seqlen, key_dim = query.shape
    value_dim = value.size(-1)
    output = query.new_empty((batch, heads, seqlen, value_dim))
    final_state = query.new_empty((batch, heads, key_dim, value_dim))
    return output, final_state


@torch.library.register_kernel("spyre::linear_attention", ["cpu"])
def linear_attention_cpu(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    is_causal: bool = True,
    scale: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Validate exactly as the device path does, so the CPU reference accepts
    # and rejects the same calls and a test cannot pass on CPU for a shape the
    # device refuses.
    reason = check_linear_attention(query, key, value, initial_state, chunk_size, scale)
    if reason is not None:
        raise Unsupported(f"linear_attention: {reason}")
    return reference_linear_attention(
        query, key, value, initial_state, scale, is_causal
    )


@torch.library.custom_op(
    "spyre::compute_grouped_mm_routing_tables",
    mutates_args=(),
)
def compute_grouped_mm_routing_tables(
    offs: torch.Tensor,
    total_tokens: int,
    num_experts: int,
    capacity: int,
) -> torch.Tensor:
    """Compute index tables on CPU for the on-device pack/BMM/unpack grouped_mm path.

    capacity is passed in by the decomposition (computed from static input shapes),
    so the real kernel and register_fake always agree on output shapes without any
    data-dependent computation here.

    Returns ONE packed int32 tensor of shape [num_experts * capacity + total_tokens]
    (a single output keeps this a single-output FallbackKernel, which is what lets
    mark_lx_safe take effect; a tuple return lowers to a multi-output kernel that
    LX context switching skips). The decomposition slices it:
      packed[:num_experts * capacity]  (src_indices) — maps each slot in padded_a
                   [num_experts, capacity, K] to a row in mat_a, or to total_tokens
                   (the appended zero-row) for padding slots.
      packed[num_experts * capacity:]  (dst_indices) — maps each output token to
                   its position in flat padded_out [num_experts * capacity, N].
    """
    offs_cpu = offs.to("cpu", dtype=torch.int32)
    offs_list = offs_cpu.tolist()

    if len(offs_list) != num_experts:
        raise ValueError(
            f"compute_grouped_mm_routing_tables: offs has {len(offs_list)} entries "
            f"but num_experts={num_experts}"
        )
    prev = 0
    for e, end in enumerate(offs_list):
        if end < prev:
            raise ValueError(
                f"compute_grouped_mm_routing_tables: offs must be non-decreasing "
                f"and non-negative, but offs[{e}]={end} follows {prev}"
            )
        prev = end
    if prev > total_tokens:
        raise ValueError(
            f"compute_grouped_mm_routing_tables: offs[-1]={prev} exceeds "
            f"total_tokens={total_tokens}"
        )

    src_indices = torch.full((num_experts * capacity,), total_tokens, dtype=torch.int32)
    dst_indices = torch.zeros(total_tokens, dtype=torch.int32)

    start = 0
    for e in range(num_experts):
        end = offs_list[e]
        count = end - start
        if count > capacity:
            # TODO(#5534): support overflow via multiple tiles per expert so
            # that arbitrarily skewed distributions work without raising here.
            raise RuntimeError(
                f"compute_grouped_mm_routing_tables: expert {e} has {count} tokens "
                f"but capacity={capacity}.  "
                f"(total_tokens={total_tokens}, num_experts={num_experts})"
            )
        if count > 0:
            slot_start = e * capacity
            src_indices[slot_start : slot_start + count] = torch.arange(
                start, start + count, dtype=torch.int32
            )
            dst_indices[start : start + count] = torch.arange(
                slot_start, slot_start + count, dtype=torch.int32
            )
        start = end

    return torch.cat([src_indices, dst_indices]).to(device=offs.device)


@compute_grouped_mm_routing_tables.register_fake
def _(
    offs: torch.Tensor,
    total_tokens: int,
    num_experts: int,
    capacity: int,
) -> torch.Tensor:
    return torch.empty(
        num_experts * capacity + total_tokens, dtype=torch.int32, device=offs.device
    )


# LX-safe means: this op's eager body generates no intermediate buffer that
# could get pinned to LX (today, that requires a nested torch.compile; plain
# CPU work or a body that never touches a spyre tensor has nothing to plan).
#
# Getting this wrong is not symmetric: marking an unsafe op safe risks silent
# wrong numerics (its nested compile can clobber a buffer already pinned
# here); leaving a safe op unmarked only pays a performance tax (needless
# dump/restore bracketing). When in doubt, don't mark it.
# A view between dtypes of different widths runs as its eager op (see
# lower_view_dtype), ATen's metadata-only view of the same device bytes.
mark_lx_safe(torch.ops.aten.view.dtype)
mark_lx_safe(torch.ops.spyre.to_dtype_cpu.default)
mark_lx_safe(torch.ops.spyre.unfold.default)
mark_lx_safe(torch.ops.spyre.causal_mask.default)
mark_lx_safe(torch.ops.spyre.compute_grouped_mm_routing_tables.default)
