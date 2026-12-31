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

"""Decision-independent semantic shard geometry for equal-shard planning."""

from __future__ import annotations

import dataclasses
import enum
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from torch.distributed.tensor import Shard

# Mirrored in C++ by is_supported_shard_count (csrc/spyre_allocator.h): change both.
SUPPORTED_SHARD_COUNTS = (8, 16)


class ShardPlanningUnavailableError(RuntimeError):
    """The supported PyTorch shard-planning API is unavailable or incompatible."""


@dataclasses.dataclass(frozen=True, slots=True)
class ShardRange:
    """One immutable logical range along a tensor's sharded dimension."""

    shard_ordinal: int
    tensor_dim: int
    logical_offset: int
    logical_extent: int


def _require_exact_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be a concrete int")
    return value


def _require_int_list(name: str, value: object) -> list[int]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list of concrete ints")
    return [_require_exact_int(name, item) for item in value]


@dataclasses.dataclass(frozen=True, slots=True)
class ShardChunkBinding:
    """One semantic shard bound to its backend placement slot and core.

    The physical placement of the slot is not recorded here; it comes back
    from the backend in the allocation receipt and is joined by shard
    ordinal.
    """

    shard_range: ShardRange
    placement_slot_id: int
    core_id: int


@dataclasses.dataclass(frozen=True, slots=True)
class ShardPlacementEntry:
    """One semantic shard's generation-neutral placement record.

    ``physical`` carries backend-specific placement fields opaquely (for
    example segment, region, or HBM-group identity). It is inspection-only
    and is never part of the shard's semantic identity.
    """

    shard_ordinal: int
    core_id: int
    byte_length: int
    is_device_addressable: bool
    physical: Mapping[str, int]


@dataclasses.dataclass(frozen=True, slots=True)
class ShardedReceipt:
    """Generation-neutral placement receipt for one sharded allocation."""

    num_shards: int
    shard_device_bytes: int
    total_bytes: int
    entries: tuple[ShardPlacementEntry, ...]

    def entry(self, shard_ordinal: int) -> ShardPlacementEntry:
        """Return the entry for this shard ordinal (not vector position)."""

        for candidate in self.entries:
            if candidate.shard_ordinal == shard_ordinal:
                return candidate
        raise KeyError(shard_ordinal)


def validate_sharded_receipt(
    receipt: ShardedReceipt, num_shards: int, shard_device_bytes: int
) -> None:
    """Check the neutral placement invariants every backend must uphold.

    One entry per shard with unique ordinals, one core per shard, equal
    device-addressable shard extents, and a total that covers the request.
    Anything backend-specific (physical fields) is not interpreted here.
    """

    num_shards = _require_exact_int("num_shards", num_shards)
    if num_shards <= 0:
        raise ValueError("placement receipt must describe at least one shard")
    if len(receipt.entries) != num_shards:
        raise ValueError("placement receipt must contain one entry per shard")
    if {entry.shard_ordinal for entry in receipt.entries} != set(range(num_shards)):
        raise ValueError("placement receipt shard ordinals must be exactly 0..N-1")
    if len({entry.core_id for entry in receipt.entries}) != num_shards:
        raise ValueError("placement receipt must bind one core per shard")
    for entry in receipt.entries:
        if entry.byte_length != shard_device_bytes:
            raise ValueError("placement receipt shards must be equal-sized")
        if entry.byte_length <= 0:
            raise ValueError("placement receipt shard byte_length must be positive")
        if not entry.is_device_addressable:
            raise ValueError(f"shard {entry.shard_ordinal} is not device addressable")
    if receipt.total_bytes < shard_device_bytes * num_shards:
        raise ValueError("placement receipt total must cover the requested bytes")


class ReplicaLocality(enum.Enum):
    """Where the copies of a ``Replicate()`` tensor live.

    ``UNIFIED`` is one copy that every core reads. ``HBM_GROUP`` is one copy
    per home memory domain (see ``CoreDomainMap``), and ``CORE`` one copy per
    core; together they are the localized replicas.
    """

    UNIFIED = "unified"
    HBM_GROUP = "hbm_group"
    CORE = "core"


@dataclasses.dataclass(frozen=True, slots=True)
class ReplicaPlacementEntry:
    """One whole-tensor copy's generation-neutral placement record.

    ``physical`` carries backend-specific placement fields opaquely, as in
    ``ShardPlacementEntry``. It is inspection-only and is never part of the
    replica's semantic identity.
    """

    replica_ordinal: int
    byte_length: int
    is_device_addressable: bool
    physical: Mapping[str, int]


@dataclasses.dataclass(frozen=True, slots=True)
class ReplicatedReceipt:
    """Generation-neutral placement receipt for one ``Replicate()`` allocation.

    ``core_to_replica[c]`` is the copy that core ``c`` reads. It is ``None``
    for a ``UNIFIED`` replica: every core, whatever the core count, reads
    copy 0. The map is part of the placement's semantic identity (kernels are
    compiled for it); ``physical`` entry fields are not.
    """

    locality: ReplicaLocality
    num_copies: int
    copy_device_bytes: int
    total_bytes: int
    core_to_replica: tuple[int, ...] | None
    entries: tuple[ReplicaPlacementEntry, ...]

    @property
    def localized(self) -> bool:
        """Whether each core reads a copy of its own core or memory domain."""

        return self.locality is not ReplicaLocality.UNIFIED

    def entry(self, replica_ordinal: int) -> ReplicaPlacementEntry:
        """Return the entry for this replica ordinal (not vector position)."""

        for candidate in self.entries:
            if candidate.replica_ordinal == replica_ordinal:
                return candidate
        raise KeyError(replica_ordinal)

    def replica_for_core(self, core_id: int) -> ReplicaPlacementEntry:
        """Return the copy that core ``core_id`` reads."""

        if self.core_to_replica is None:
            return self.entry(0)
        return self.entry(self.core_to_replica[core_id])


PlacementReceipt = ShardedReceipt | ReplicatedReceipt


@dataclasses.dataclass(frozen=True, slots=True)
class CoreDomainMap:
    """Which memory domain each core is placed in, for one active core count.

    Derived from ``_C.core_affinity()``, the core -> memory domain table
    torch-spyre places by (a temporary copy of Flex's real 1p5 table; see
    ``docs/source/compiler/sharded_tensors.md``). Shard ``c`` and the per-core
    replica copy ``c`` live in core ``c``'s home domain, ``core_to_domain[c]``.
    A per-HBM-group replica keeps one copy per entry of ``domains`` (copy ``j``
    in ``domains[j]``) and core ``c`` reads copy ``core_to_group[c]``. Domain
    ids are logical: on a device with fewer Flex domains than the table has
    (emulation, VF) they are folded onto Flex's by ``fold_domain``.
    """

    core_to_domain: tuple[int, ...]
    domains: tuple[int, ...]
    core_to_group: tuple[int, ...]

    @property
    def num_cores(self) -> int:
        return len(self.core_to_domain)


def core_domain_map_from_native(native: Mapping[str, object]) -> CoreDomainMap:
    """Build a ``CoreDomainMap`` from ``_C.core_domain_map``, failing closed.

    The distinct home domains and each core's copy must follow from
    ``core_to_domain``, so a malformed record cannot name a copy that no core
    reads.
    """

    core_to_domain = tuple(
        _require_int_list("core_to_domain", native["core_to_domain"])
    )
    domains = tuple(_require_int_list("domains", native["domains"]))
    core_to_group = tuple(_require_int_list("core_to_group", native["core_to_group"]))
    if not core_to_domain:
        raise ValueError("a core-to-domain map needs at least one core")
    if domains != tuple(sorted(set(core_to_domain))):
        raise ValueError("map domains must be the distinct home domains, ascending")
    if core_to_group != tuple(domains.index(d) for d in core_to_domain):
        raise ValueError("map core_to_group must index each core's home domain")
    return CoreDomainMap(core_to_domain, domains, core_to_group)


def core_domain_map(
    num_cores: int, core_affinity: Sequence[Sequence[int]] | None = None
) -> CoreDomainMap:
    """The core -> memory domain map for ``num_cores`` active cores.

    ``core_affinity`` (memory domain id -> the cores local to it, as Flex's
    ``MemoryDomain::core_affinity``) defaults to the table torch-spyre places by
    (``_C.core_affinity()``). Needs no runtime. Raises ``ValueError`` if a core
    has no domain listing it.
    """

    from torch_spyre import _C

    affinity = None if core_affinity is None else [list(d) for d in core_affinity]
    return core_domain_map_from_native(_C.core_domain_map(num_cores, affinity))


def fold_domain(logical_domain: int, num_domains: int) -> int:
    """The Flex memory domain a logical domain is bound to.

    Mirrors ``flex_domain`` in csrc/core_domain_map.h: change both. The identity
    when Flex has as many domains as the table (native 1p5). Flex cannot bind
    to a domain the device lacks, so on emulation (4) and VF (1) the logical
    domains are folded onto the ones it has. Part of the temporary bridge for
    those devices.
    """

    return logical_domain % num_domains


def expected_replica_domains(
    locality: ReplicaLocality, domain_map: CoreDomainMap | None
) -> tuple[int, ...] | None:
    """The logical memory domain of each copy of a ``locality`` replica.

    ``CORE`` copy ``c`` is in core ``c``'s home domain; ``HBM_GROUP`` copy
    ``j`` is in the ``j``-th home domain. ``None`` for ``UNIFIED``, whose one
    copy is wherever Flex places it.
    """

    if locality is ReplicaLocality.UNIFIED:
        return None
    assert domain_map is not None
    if locality is ReplicaLocality.CORE:
        return domain_map.core_to_domain
    return domain_map.domains


def expected_core_to_replica(
    locality: ReplicaLocality, domain_map: CoreDomainMap | None
) -> tuple[int, ...] | None:
    """The core -> copy map the current backend binds for ``locality``.

    ``CORE`` is the identity: core ``c`` reads copy ``c``. ``HBM_GROUP`` reads
    the copy of its home domain, ``domain_map.core_to_group``. A non-identity
    binding policy (#5829) would be a different map here.
    """

    if locality is ReplicaLocality.UNIFIED:
        return None
    assert domain_map is not None
    if locality is ReplicaLocality.CORE:
        return tuple(range(domain_map.num_cores))
    return domain_map.core_to_group


def validate_replicated_receipt(
    receipt: ReplicatedReceipt, domain_map: CoreDomainMap | None
) -> None:
    """Check the neutral placement invariants of a replica receipt.

    One entry per copy with ordinals 0..K-1, equal device-addressable copies,
    a total that covers them, and the copy count and core map that the
    locality implies. ``domain_map`` is the map of the core count a localized
    replica was allocated for; it is ``None`` (and ignored) for a ``UNIFIED``
    replica.
    """

    if type(receipt.locality) is not ReplicaLocality:
        raise TypeError("replica locality must be a ReplicaLocality")
    count = _require_exact_int("num_copies", receipt.num_copies)
    if count <= 0:
        raise ValueError("replica receipt must describe at least one copy")
    if len(receipt.entries) != count:
        raise ValueError("replica receipt must contain one entry per copy")
    if {entry.replica_ordinal for entry in receipt.entries} != set(range(count)):
        raise ValueError("replica receipt copy ordinals must be exactly 0..K-1")
    for entry in receipt.entries:
        if entry.byte_length <= 0:
            raise ValueError("replica receipt copy byte_length must be positive")
        if entry.byte_length < receipt.copy_device_bytes:
            raise ValueError("replica receipt copies must each hold one copy")
        if not entry.is_device_addressable:
            raise ValueError(f"copy {entry.replica_ordinal} is not device addressable")
    if receipt.total_bytes < receipt.copy_device_bytes * count:
        raise ValueError("replica receipt total must cover every copy")
    if not receipt.localized:
        if count != 1 or receipt.core_to_replica is not None:
            raise ValueError("a unified replica is one copy that every core reads")
        return
    if not isinstance(domain_map, CoreDomainMap):
        raise TypeError("a localized replica is validated against a CoreDomainMap")
    num_cores = domain_map.num_cores
    if num_cores not in SUPPORTED_SHARD_COUNTS:
        raise ValueError("a localized replica is read by 8 or 16 cores")
    expected_domains = expected_replica_domains(receipt.locality, domain_map)
    assert expected_domains is not None
    expected_count = len(expected_domains)
    if count != expected_count:
        raise ValueError(
            f"a {receipt.locality.value} replica over {num_cores} cores has "
            f"{expected_count} copies, not {count}"
        )
    expected_map = expected_core_to_replica(receipt.locality, domain_map)
    assert expected_map is not None
    if receipt.core_to_replica != expected_map:
        binding = (
            "copy c"
            if receipt.locality is ReplicaLocality.CORE
            else f"the copy of its home memory domain {expected_map}"
        )
        raise ValueError(
            f"a {receipt.locality.value} replica binds core c to {binding}; "
            f"got {receipt.core_to_replica}"
        )
    if set(expected_map) != set(range(count)):
        raise ValueError("every copy of a localized replica must have a reader")


def _require_replica_locality(value: object) -> ReplicaLocality:
    """Accept a ``ReplicaLocality`` or its string value."""

    if type(value) is ReplicaLocality:
        return value
    if type(value) is str:
        try:
            return ReplicaLocality(value)
        except ValueError:
            pass
    choices = ", ".join(repr(m.value) for m in ReplicaLocality)
    raise ValueError(f"locality must be one of {choices}; got {value!r}")


@dataclasses.dataclass(frozen=True, slots=True)
class SpyreShardingSpec:
    """Internal sharding layout: one ``Shard`` over N placement slots.

    Users call ``torch.spyre.to_sharded(x, Shard(d))``. This
    backend-owned record is kept so future hardware can attach topology /
    placement policy (for example a non-identity slot-to-core map) without
    changing the public API.
    """

    placement: Shard
    num_shards: int

    def __post_init__(self) -> None:
        from torch.distributed.tensor import Shard

        if type(self.placement) is not Shard:
            raise TypeError("placement must be exactly torch.distributed.tensor.Shard")
        _require_shard_count(self.num_shards)

    def plan(self, global_shape: Sequence[int]) -> tuple[ShardRange, ...]:
        """Return the admitted semantic shard plan for ``global_shape``."""

        return plan_equal_shards(global_shape, self.placement, self.num_shards)

    def bindings(self, global_shape: Sequence[int]) -> tuple[ShardChunkBinding, ...]:
        """Bind each semantic shard to its placement slot and core (identity)."""

        return tuple(
            ShardChunkBinding(
                shard_range=shard_range,
                placement_slot_id=shard_range.shard_ordinal,
                core_id=shard_range.shard_ordinal,
            )
            for shard_range in self.plan(global_shape)
        )


def _require_supported_helper():
    from torch.distributed.tensor import Shard

    helper = getattr(Shard, "local_shard_size_and_offset", None)
    if not callable(helper):
        raise ShardPlanningUnavailableError(
            "PyTorch Shard.local_shard_size_and_offset is unavailable"
        )
    return helper


def compute_shard_range(
    placement: Shard,
    tensor_rank: int,
    global_extent: int,
    shard_count: int,
    shard_ordinal: int,
) -> ShardRange:
    """Return one helper-derived logical range without runtime side effects."""

    from torch.distributed.tensor import Shard

    if type(placement) is not Shard:
        raise TypeError("placement must be exactly torch.distributed.tensor.Shard")
    tensor_rank = _require_exact_int("tensor_rank", tensor_rank)
    global_extent = _require_exact_int("global_extent", global_extent)
    shard_count = _require_exact_int("shard_count", shard_count)
    shard_ordinal = _require_exact_int("shard_ordinal", shard_ordinal)
    if tensor_rank <= 0:
        raise ValueError("tensor_rank must be positive")
    if global_extent < 0:
        raise ValueError("global_extent must be nonnegative")
    if shard_count <= 0:
        raise ValueError("shard_count must be positive")
    if not 0 <= shard_ordinal < shard_count:
        raise ValueError("shard_ordinal must be within shard_count")

    dim = placement.dim
    if type(dim) is not int:
        raise TypeError("Shard.dim must be a concrete int")
    if not -tensor_rank <= dim < tensor_rank:
        raise ValueError("Shard.dim is outside the tensor rank")
    normalized_dim = dim % tensor_rank

    helper = _require_supported_helper()
    try:
        result = helper(global_extent, shard_count, shard_ordinal)
    except Exception as error:
        raise ShardPlanningUnavailableError(
            "PyTorch shard range helper failed"
        ) from error
    if type(result) is not tuple or len(result) != 2:
        raise ShardPlanningUnavailableError(
            "PyTorch shard range helper returned an incompatible result"
        )
    logical_extent, logical_offset = result
    if type(logical_extent) is not int or type(logical_offset) is not int:
        raise ShardPlanningUnavailableError(
            "PyTorch shard range helper returned non-concrete geometry"
        )
    if logical_extent < 0 or logical_offset < 0:
        raise ShardPlanningUnavailableError(
            "PyTorch shard range helper returned negative geometry"
        )
    if logical_offset > global_extent or logical_extent > global_extent:
        raise ShardPlanningUnavailableError(
            "PyTorch shard range helper returned out-of-range geometry"
        )
    if logical_offset + logical_extent > global_extent:
        raise ShardPlanningUnavailableError(
            "PyTorch shard range helper returned a range past the global extent"
        )
    return ShardRange(
        shard_ordinal=shard_ordinal,
        tensor_dim=normalized_dim,
        logical_offset=logical_offset,
        logical_extent=logical_extent,
    )


def _require_divisible_shard_dim(
    shape: tuple[int, ...], dim: int, shard_count: int
) -> None:
    """Reject a shard dim that cannot split into equal, non-empty shards.

    Every core must get the same, non-empty amount of work, so the sharded
    dim's size must be a multiple of the shard count. The shard count is never
    reduced to fit: a tensor always has exactly the shards that were asked for.
    The error names the dims that would divide, so the caller can pick one.
    """

    extent = shape[dim]
    if extent % shard_count == 0:
        return
    reason = (
        f"it has only {extent} element{'s' if extent != 1 else ''}, fewer than "
        f"{shard_count}"
        if extent < shard_count
        else f"its size {extent} is not a multiple of {shard_count}"
    )
    candidates = [
        f"{d} (size {size})"
        for d, size in enumerate(shape)
        if d != dim and size % shard_count == 0
    ]
    if candidates:
        hint = (
            f"Dims whose size is a multiple of {shard_count}: "
            f"{', '.join(candidates)}. Shard one of them, or pad dim {dim} to a "
            f"multiple of {shard_count}."
        )
    else:
        hint = (
            f"No dim of this shape is a multiple of {shard_count}; pad dim {dim} "
            f"to a multiple of {shard_count}."
        )
    raise ValueError(
        f"shards must be equal: cannot shard dim {dim} of shape {list(shape)} "
        f"into {shard_count} equal, non-empty shards ({reason}). {hint} "
        "Compiled ops also need the shard dim to be the outermost device dim "
        "(docs/source/compiler/sharded_tensors.md)."
    )


def _require_shard_count(shard_count: object) -> int:
    shard_count = _require_exact_int("num_shards", shard_count)
    if shard_count not in SUPPORTED_SHARD_COUNTS:
        raise ValueError("num_shards must be 8 or 16")
    return shard_count


def plan_equal_shards(
    global_shape: Sequence[int],
    placement: Shard,
    shard_count: int,
) -> tuple[ShardRange, ...]:
    """Admit exactly ``shard_count`` (8 or 16) equal, non-empty shard ranges."""

    try:
        shape = tuple(global_shape)
    except TypeError as error:
        raise TypeError("global_shape must be a concrete sequence") from error
    if not shape:
        raise ValueError("scalar shapes are not supported")
    for extent in shape:
        if type(extent) is not int:
            raise TypeError("global_shape entries must be concrete ints")
        if extent <= 0:
            raise ValueError("global_shape entries must be positive")
    # Placement type is re-proven per ordinal by compute_shard_range, but
    # placement.dim is read below before that, so the type must hold here.
    # Only the dim range check is left to compute_shard_range.
    from torch.distributed.tensor import Shard

    if type(placement) is not Shard:
        raise TypeError("placement must be exactly torch.distributed.tensor.Shard")
    dim = placement.dim
    if type(dim) is not int:
        raise TypeError("Shard.dim must be a concrete int")
    normalized_dim = dim % len(shape)
    shard_count = _require_shard_count(shard_count)
    if -len(shape) <= dim < len(shape):
        # An out-of-range dim is reported by compute_shard_range below.
        _require_divisible_shard_dim(shape, normalized_dim, shard_count)

    ranges = tuple(
        compute_shard_range(
            placement,
            len(shape),
            shape[normalized_dim],
            shard_count,
            shard_ordinal,
        )
        for shard_ordinal in range(shard_count)
    )
    expected_extent = ranges[0].logical_extent
    if expected_extent <= 0:
        raise ValueError("shards must be non-empty")
    expected_offset = 0
    for shard_range in ranges:
        if shard_range.tensor_dim != normalized_dim:
            raise ValueError("shard dimensions are inconsistent")
        if shard_range.logical_extent != expected_extent:
            raise ValueError("shards must be equal")
        if shard_range.logical_offset != expected_offset:
            raise ValueError("shards must be ordered and gap-free")
        expected_offset += shard_range.logical_extent
    if expected_offset != shape[normalized_dim]:
        raise ValueError("shards must cover the global extent exactly")
    return ranges
