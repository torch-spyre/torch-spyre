# Copyright 2026 The Torch-Spyre Authors.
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

"""Public sharded transfer API."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch.distributed.tensor import Shard

from torch_spyre._native_placement import (
    _ensure_spyre_runtime_initialized,
    sharded_receipt_from_native,
)
from torch_spyre.sharding import (
    ShardedReceipt,
    SpyreShardingSpec,
    _require_exact_int,
    _require_int_list,
    _require_shard_count,
)

_SUPPORTED_TRANSFER_DTYPES = frozenset(
    {
        torch.bool,
        torch.bfloat16,
        torch.float16,
        torch.float32,
        torch.int32,
        torch.uint8,
    }
)


@dataclasses.dataclass(frozen=True, slots=True)
class _ValidatedShardingRequest:
    """Validated host-to-Spyre transfer request metadata."""

    source: torch.Tensor
    spec: SpyreShardingSpec
    global_shape: tuple[int, ...]


def _validate_host_transfer_source(source: object) -> torch.Tensor:
    """Validate a CPU host tensor before native sharded transfer is attempted."""

    if not isinstance(source, torch.Tensor):
        raise TypeError("source must be a torch.Tensor")
    if type(source) is not torch.Tensor and not isinstance(source, torch.nn.Parameter):
        raise TypeError("source must be a torch.Tensor or torch.nn.Parameter")
    if source.device.type != "cpu":
        raise ValueError("source must be a CPU tensor")
    if source.layout is not torch.strided:
        raise ValueError("source must use strided layout")
    if source.dim() == 0:
        raise ValueError("source must not be scalar")
    if any(type(extent) is not int or extent <= 0 for extent in source.shape):
        raise ValueError("source dimensions must be concrete and positive")
    if source.dtype not in _SUPPORTED_TRANSFER_DTYPES:
        raise TypeError("source dtype is not supported by sharded transfer")
    if not source.is_contiguous():
        raise ValueError("source must be contiguous")
    if source.storage_offset() != 0:
        raise ValueError("source must have zero storage offset")
    if source._base is not None:
        raise ValueError("source must be a base-like tensor")
    if source.is_conj() or source.is_neg():
        raise ValueError("source must not carry conjugate or negative view state")
    if source.requires_grad:
        raise ValueError("source must not require gradients")
    if source.untyped_storage().nbytes() != source.numel() * source.element_size():
        raise ValueError("source must use compact storage")
    return source


def _active_core_count() -> int:
    """Return the active compute core count used by compiled Spyre kernels.

    This is the same ``SENCORES`` setting the Inductor work-division planner
    reads, so sharded storage and the kernels that consume it agree on how many
    cores participate. Imported lazily to keep this module side-effect free.
    """

    from torch_spyre._inductor import config

    return config.sencores


def _validate_core_match(num_shards: int) -> None:
    """Enforce the sharding rule: one placement slot per active compute core."""

    active_cores = _active_core_count()
    if num_shards != active_cores:
        raise ValueError(
            f"to_sharded(num_shards={num_shards}) requires {num_shards} "
            f"active cores (one core per shard), but SENCORES={active_cores}; "
            f"set SENCORES={num_shards}"
        )


def _normalize_placement(placement: object):
    """Accept ``Shard(0)``, ``Replicate()`` or the tensor-parallel list idiom.

    PyTorch's ``distribute_tensor`` takes one placement per mesh dimension;
    this device has no mesh, so exactly one placement is admitted and the
    list form (``[Shard(0)]``, ``[Replicate()]``) is accepted for familiarity
    with that idiom.
    """

    if isinstance(placement, (list, tuple)):
        if len(placement) != 1:
            raise TypeError(
                "placement must be a single Shard or Replicate (one placement "
                "per tensor; this device has no multi-dimensional mesh)"
            )
        placement = placement[0]
    return placement


def _validate_sharding_request(
    source: object, placement: object, num_shards: object
) -> _ValidatedShardingRequest:
    """Validate and plan one host-to-Spyre transfer request."""

    spec = SpyreShardingSpec(
        # SpyreShardingSpec.__post_init__ enforces the exact-Shard placement.
        _normalize_placement(placement),
        _require_shard_count(num_shards),
    )
    _validate_core_match(spec.num_shards)
    validated_source = _validate_host_transfer_source(source)
    global_shape = tuple(validated_source.shape)
    # Planning gate: degenerate shapes and out-of-range placement dims are
    # rejected here, before the runtime is touched.
    spec.plan(global_shape)
    return _ValidatedShardingRequest(
        source=validated_source,
        spec=spec,
        global_shape=global_shape,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class ShardedTensorInfo:
    """Read-only sharding record of a sharded Spyre tensor."""

    placement: Shard
    num_shards: int
    shard_device_bytes: int
    receipt: ShardedReceipt


def is_sharded(tensor: object) -> bool:
    """Return whether ``tensor`` is a sharded Spyre tensor."""

    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "spyre":
        return False
    from torch_spyre import _C

    return bool(_C._spyre_is_sharded(tensor))


def sharding_info(tensor: torch.Tensor) -> ShardedTensorInfo:
    """Return the validated sharding record and placement receipt of ``tensor``.

    Physical placement (reported opaquely per entry) is for inspection only;
    it is not part of the tensor's semantic identity.
    """

    if not is_sharded(tensor):
        if is_replicated(tensor):
            raise TypeError(
                "expected a sharded Spyre tensor; this tensor is Replicate() "
                "(one unified copy, no shard table). Use "
                "torch.spyre.is_replicated to query it"
            )
        raise TypeError("expected a sharded Spyre tensor")
    from torch_spyre import _C

    native = _C._spyre_sharding_info(tensor)
    # The record describes the storage, so it is only the tensor's own
    # sharding when the tensor covers all of it. A block view of a sharded
    # tensor (x[8:16]) shares the storage but is not sharded the same way.
    # TODO: report the block's own sharding (#5817).
    global_shape = _require_int_list("global_shape", native["global_shape"])
    if tensor.storage_offset() != 0 or list(tensor.shape) != global_shape:
        raise NotImplementedError(
            "sharding_info does not support views of sharded Spyre tensors "
            f"yet (view of shape {list(tensor.shape)} at storage offset "
            f"{tensor.storage_offset()} of a sharded tensor of shape "
            f"{global_shape})"
        )
    shard_dim = _require_exact_int("shard_dim", native["shard_dim"])
    num_shards = _require_exact_int("num_shards", native["num_shards"])
    shard_device_bytes = _require_exact_int(
        "shard_device_bytes", native["shard_device_bytes"]
    )
    receipt = sharded_receipt_from_native(
        native["chunks"],
        num_shards,
        shard_device_bytes,
        _require_exact_int("total_bytes", native["total_bytes"]),
    )
    from torch.distributed.tensor import Shard

    return ShardedTensorInfo(
        placement=Shard(shard_dim),
        num_shards=num_shards,
        shard_device_bytes=shard_device_bytes,
        receipt=receipt,
    )


def is_replicated(tensor: object) -> bool:
    """Return whether ``tensor`` is a ``Replicate()``-tagged Spyre tensor.

    ``True`` only for the result of ``to_sharded(x, Replicate())`` (and views
    of it); ``False`` for any other value, including non-Spyre tensors. Never
    raises.
    """

    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "spyre":
        return False
    from torch_spyre import _C

    return bool(_C._spyre_is_replicated(tensor))


def _to_replicated(
    tensor: object, num_shards: object, non_blocking: bool
) -> torch.Tensor:
    """Copy a CPU tensor to one unified Spyre copy tagged ``Replicate()``.

    One copy, read by every core with ordinary unified addressing, so there is
    no shard table, shard count or receipt. The tag is recorded on the storage
    and joins the compile guards and cache key.
    """

    if num_shards is not None:
        raise ValueError(
            "num_shards applies to Shard placements; Replicate() keeps one copy"
        )
    source = _validate_host_transfer_source(tensor)
    _ensure_spyre_runtime_initialized()
    from torch_spyre import _C

    result = source.detach().to("spyre", non_blocking=non_blocking)
    _C._spyre_mark_replicated(result)
    return result


def to_sharded(
    tensor: object,
    placement: object,
    *,
    num_shards: object = None,
    non_blocking: bool = False,
) -> torch.Tensor:
    """Copy a CPU tensor into a sharded Spyre tensor.

    Example::

        y = torch.spyre.to_sharded(x, Shard(0))
        x_back = y.cpu()

    ``Replicate()`` (or ``[Replicate()]``) instead keeps one unified copy that
    every core reads, tagged as replicated. It is not sharded
    (``is_sharded`` is ``False``), takes no ``num_shards``, and is the operand
    to pair with a sharded tensor in a pointwise op.

    The result is a plain ``torch.Tensor`` on the ``spyre`` device whose
    storage is split across the device's cores — the same relationship
    ``to_sparse()`` bears to strided storage, not a DTensor: there is no
    mesh, no collectives and no autograd, and shards must be equal. The
    name deliberately avoids ``torch.distributed.tensor.distribute_tensor``,
    which returns a DTensor.

    ``placement`` is a ``Shard(dim)`` or the single-element list
    ``[Shard(dim)]``. ``num_shards`` must be 8 or 16 and must equal the
    active core count (``SENCORES``) — the shard count is a property of the
    hardware, not a free parameter. ``num_shards`` omitted means "the active
    core count"; since the default ``SENCORES`` is 32, a default environment
    must set ``SENCORES`` to 8 or 16 first.

    The result carries the global shape and dtype of ``tensor``. Its storage
    holds ``num_shards`` (8 or 16) backend
    placement slots; shard *i* (the *i*-th equal slice along the ``Shard``
    dimension) lives in slot *i*. In the current backend each slot is also
    bound to core *i* (an identity slot-to-core map); the placement receipt
    records the actual binding.

    ``.to("cpu")`` / ``.cpu()`` gathers every shard back. Operations that do
    not support sharded storage raise instead of reading part of the tensor.
    Fails closed when blocking: no tensor is returned if allocation or any
    shard copy fails, and nothing falls back to unified storage.

    ``non_blocking=True`` returns once every shard's DMA is enqueued, like
    ``tensor.to("spyre", non_blocking=True)``. A pageable ``tensor`` may be
    reused at once; a pinned one only after ``torch.spyre.synchronize()``.
    A DMA error surfaces at the synchronize, after the tensor was returned.
    ``.cpu()`` is always blocking. ``.to("cpu", non_blocking=True)`` of the
    whole tensor into dense host slices (such as ``Shard(0)`` into a
    contiguous host) also returns once every shard's DMA is enqueued; the
    host data is unspecified until the synchronize.
    """

    from torch.distributed.tensor import Replicate, Shard

    placement = _normalize_placement(placement)
    if type(placement) is Replicate:
        return _to_replicated(tensor, num_shards, non_blocking)
    if type(placement) is not Shard:
        raise TypeError(
            "placement must be exactly torch.distributed.tensor.Shard or Replicate"
        )
    if num_shards is None:
        num_shards = _active_core_count()
    request = _validate_sharding_request(tensor, placement, num_shards)
    source = request.source
    dim = request.spec.placement.dim % source.dim()

    _ensure_spyre_runtime_initialized()
    from torch_spyre import _C

    result = _C._spyre_empty_sharded(
        list(request.global_shape),
        request.source.dtype,
        dim,
        request.spec.num_shards,
    )
    # Validate the native receipt before any data is copied.
    sharding_info(result)
    # Per-shard layout-aware copy (spyre_copy_from handles sharded
    # destinations); on failure ``result`` is dropped and freed.
    _C.copy_tensor(source.detach(), result, non_blocking=non_blocking)
    return result
