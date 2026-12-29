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

"""1p5-over-1p0 segment-emulated Flex placement receipts.

This module is the single generation-aware adapter in torch-spyre: it maps the
native Flex per-chunk placement records (produced by ``_C._spyre_sharding_info``)
to the generation-neutral ``ShardedReceipt`` that the rest of torch-spyre
consumes. Everything above it (sharding, the public API, the compiler) must be
able to run against any backend that honors the neutral receipt; moving this
adapter into Flex is planned; when that happens, this file is deleted
outright.

On Sentient 1p0 there is one physical HBM domain. Flex emulates the 1p5
chunk/core contract by placing each logical chunk into one of the six
dispatchable Tensor segments (1..6). Logical chunk/core identity is therefore
distinct from physical segment identity, and the receipt records both.
"""

from __future__ import annotations

import types
from collections.abc import Mapping, Sequence
from itertools import pairwise

from torch_spyre._runtime import ensure_runtime_initialized
from torch_spyre.sharding import (
    CoreDomainMap,
    ReplicaLocality,
    ReplicaPlacementEntry,
    ReplicatedReceipt,
    ShardedReceipt,
    ShardPlacementEntry,
    _require_exact_int,
    _require_int_list,
    _require_replica_locality,
    core_domain_map,
    expected_replica_domains,
    fold_domain,
    validate_replicated_receipt,
    validate_sharded_receipt,
)

SUPPORTED_LOGICAL_CHUNK_COUNTS = (8, 16)
DISPATCHABLE_TENSOR_SEGMENTS = (1, 2, 3, 4, 5, 6)
DEVICE_ALIGNMENT_BYTES = 128


def _require_exact_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a concrete bool")
    return value


def _field(record: Mapping[str, object], name: str, where: str) -> object:
    try:
        return record[name]
    except KeyError as error:
        raise ValueError(f"{where} is missing {name!r}") from error


def _require_logical_chunk_count(value: object) -> int:
    count = _require_exact_int("logical_chunks", value)
    if count not in SUPPORTED_LOGICAL_CHUNK_COUNTS:
        raise ValueError("segment emulation supports 8 or 16 logical chunks")
    return count


def _ensure_spyre_runtime_initialized() -> None:
    """Initialize the public torch.spyre runtime before native allocation."""

    # Kept as a module-level name because callers (and their tests) patch it;
    # the actual work lives in the shared helper used by the allocation paths.
    ensure_runtime_initialized()


def _native_chunk_placement(
    native: Mapping[str, object],
    where: str,
    label: str,
    expected_bytes: int,
    size_error: str,
    extents_by_segment: dict[int, list[tuple[int, int]]],
) -> tuple[Mapping[str, int], int, bool]:
    """Validate one native single-chunk placement record.

    Returns the read-only physical mapping, the chunk size and its
    addressability, and records the chunk's extent in ``extents_by_segment``
    for ``_require_disjoint_segments``. Shared by the shard and the replica
    receipts: both are tables of plain single-chunk allocations.
    """

    def integer(name: str) -> int:
        return _require_exact_int(name, _field(native, name, where))

    physical_domain_id = integer("physical_domain_id")
    region_id = integer("region_id")
    segment_id = integer("segment_id")
    segment_offset_bytes = integer("segment_offset_bytes")
    size_bytes = integer("size_bytes")
    is_device_addressable = _require_exact_bool(
        "is_device_addressable", _field(native, "is_device_addressable", where)
    )
    if not is_device_addressable:
        raise ValueError(f"{label} is not device addressable")
    if segment_id not in DISPATCHABLE_TENSOR_SEGMENTS:
        raise ValueError(f"{label} is not in a dispatchable Tensor segment")
    if size_bytes <= 0 or size_bytes != expected_bytes:
        raise ValueError(size_error)
    if size_bytes % DEVICE_ALIGNMENT_BYTES:
        raise ValueError(f"{label} size is not device aligned")
    if segment_offset_bytes < 0:
        raise ValueError(f"{label} has a negative segment offset")
    if segment_offset_bytes % DEVICE_ALIGNMENT_BYTES:
        raise ValueError(f"{label} offset is not device aligned")
    # The physical segment assignment is the Flex allocator's choice: with
    # plain per-chunk allocations, chunks co-locate across the dispatchable
    # segments however the free list dictates (e.g. 2,2,1,1,1,1 for eight
    # shards). Only disjointness within a segment is required, checked by
    # _require_disjoint_segments.
    extents_by_segment.setdefault(segment_id, []).append(
        (segment_offset_bytes, segment_offset_bytes + size_bytes)
    )
    # Read-only view: the receipt is documented as immutable.
    physical = types.MappingProxyType(
        {
            "physical_domain_id": physical_domain_id,
            "region_id": region_id,
            "segment_id": segment_id,
            "segment_offset_bytes": segment_offset_bytes,
        }
    )
    return physical, size_bytes, is_device_addressable


def _require_disjoint_segments(
    extents_by_segment: dict[int, list[tuple[int, int]]], what: str
) -> None:
    """Fail unless no two chunks overlap within one physical segment."""

    for extents in extents_by_segment.values():
        extents.sort()
        for (_, prev_end), (start, _) in pairwise(extents):
            if start < prev_end:
                raise ValueError(f"{what} overlap within a physical segment")


def sharded_receipt_from_native(
    native_chunks: object,
    num_shards: int,
    shard_device_bytes: int,
    total_bytes: int,
) -> ShardedReceipt:
    """Validate the native per-chunk placement records and build the receipt.

    Fails closed on any malformed, partial, or inconsistent placement. The
    per-segment overlap check is performed here only — the native allocator
    does not prove extents disjoint.
    """

    count = _require_logical_chunk_count(num_shards)
    if not isinstance(native_chunks, Sequence) or isinstance(native_chunks, str):
        raise TypeError("native chunks must be a concrete sequence")
    if len(native_chunks) != count:
        raise ValueError("receipt must contain exactly one record per logical chunk")

    # Identity coverage is proven up front (matching the historical check
    # order) so a mutated chunk id reports the coverage failure, not the
    # identity-map failure it would otherwise trigger below.
    ordinals = set()
    for native in native_chunks:
        if not isinstance(native, Mapping):
            raise TypeError("segment-emulated chunks must be mappings")
        ordinals.add(
            _require_exact_int(
                "logical_chunk_id",
                _field(native, "logical_chunk_id", "segment-emulated chunk"),
            )
        )
    if ordinals != set(range(count)):
        raise ValueError("receipt logical chunk IDs must be exactly 0..N-1")

    entries = []
    extents_by_segment: dict[int, list[tuple[int, int]]] = {}
    for position, native in enumerate(native_chunks):
        where = f"segment-emulated chunk at position {position}"
        if not isinstance(native, Mapping):
            raise TypeError(f"{where} must be a mapping")
        logical_chunk_id = _require_exact_int(
            "logical_chunk_id", _field(native, "logical_chunk_id", where)
        )
        logical_core_id = _require_exact_int(
            "logical_core_id", _field(native, "logical_core_id", where)
        )
        if logical_core_id != logical_chunk_id:
            raise ValueError("logical core ID must equal logical chunk ID")
        physical, size_bytes, is_device_addressable = _native_chunk_placement(
            native,
            where,
            f"chunk {logical_chunk_id}",
            shard_device_bytes,
            "segment-emulated chunks must be equal-sized",
            extents_by_segment,
        )
        entries.append(
            ShardPlacementEntry(
                shard_ordinal=logical_chunk_id,
                core_id=logical_core_id,
                byte_length=size_bytes,
                is_device_addressable=is_device_addressable,
                physical=physical,
            )
        )
    _require_disjoint_segments(extents_by_segment, "chunks")

    if total_bytes != shard_device_bytes * count:
        raise ValueError("total_bytes must equal the sum of chunk sizes")

    neutral = ShardedReceipt(
        num_shards=count,
        shard_device_bytes=shard_device_bytes,
        total_bytes=total_bytes,
        entries=tuple(entries),
    )
    validate_sharded_receipt(neutral, num_shards, shard_device_bytes)
    return neutral


def replicated_receipt_from_native(
    native: Mapping[str, object],
    num_domains: int,
    domain_map: CoreDomainMap | None = None,
) -> ReplicatedReceipt:
    """Validate the native replica record and build the neutral receipt.

    ``native`` is ``_C._spyre_replication_info(tensor)``. A unified replica
    is one ordinary allocation (possibly several chunks; only its total is
    checked). A localized replica is a table of plain single-chunk copies,
    validated like shard chunks. Each copy must sit in the Flex memory domain
    its logical domain folds onto (``num_domains`` is the number of Flex
    domains): copy *c* of a ``CORE`` replica in core *c*'s home domain, copy
    *j* of an ``HBM_GROUP`` replica in the *j*-th home domain, per
    ``domain_map`` (default: the map of the replica's core count). Fails
    closed on any malformed or inconsistent record.
    """

    if not isinstance(native, Mapping):
        raise TypeError("native replica record must be a mapping")
    where = "native replica record"
    locality = _require_replica_locality(_field(native, "locality", where))
    num_copies = _require_exact_int("num_copies", _field(native, "num_copies", where))
    copy_device_bytes = _require_exact_int(
        "copy_device_bytes", _field(native, "copy_device_bytes", where)
    )
    total_bytes = _require_exact_int(
        "total_bytes", _field(native, "total_bytes", where)
    )
    native_map = _field(native, "core_to_replica", where)
    copies = _field(native, "copies", where)
    if not isinstance(copies, Sequence) or isinstance(copies, str):
        raise TypeError("native replica copies must be a concrete sequence")
    if len(copies) != num_copies:
        raise ValueError("replica record must contain one record per copy")

    entries = []
    if locality is ReplicaLocality.UNIFIED:
        core_to_replica = None
        if native_map:
            raise ValueError("a unified replica records no core map")
        for position, record in enumerate(copies):
            copy_where = f"replica copy at position {position}"
            if not isinstance(record, Mapping):
                raise TypeError(f"{copy_where} must be a mapping")
            size_bytes = _require_exact_int(
                "size_bytes", _field(record, "size_bytes", copy_where)
            )
            entries.append(
                ReplicaPlacementEntry(
                    replica_ordinal=_require_exact_int(
                        "replica_ordinal",
                        _field(record, "replica_ordinal", copy_where),
                    ),
                    byte_length=size_bytes,
                    is_device_addressable=_require_exact_bool(
                        "is_device_addressable",
                        _field(record, "is_device_addressable", copy_where),
                    ),
                    # One ordinary allocation: Flex may place it as several
                    # chunks, so there is no single segment to report.
                    physical=types.MappingProxyType({}),
                )
            )
    else:
        core_to_replica = tuple(_require_int_list("core_to_replica", native_map))
        num_cores = len(core_to_replica)
        if num_cores not in SUPPORTED_LOGICAL_CHUNK_COUNTS:
            raise ValueError("a localized replica is read by 8 or 16 cores")
        if domain_map is None:
            domain_map = core_domain_map(num_cores)
        elif domain_map.num_cores != num_cores:
            raise ValueError(
                f"the core map covers {num_cores} cores, the domain map "
                f"{domain_map.num_cores}"
            )
        # Copies past the expected count are left to validate_replicated_receipt.
        copy_domains = expected_replica_domains(locality, domain_map)
        assert copy_domains is not None
        extents_by_segment: dict[int, list[tuple[int, int]]] = {}
        for position, record in enumerate(copies):
            copy_where = f"replica copy at position {position}"
            if not isinstance(record, Mapping):
                raise TypeError(f"{copy_where} must be a mapping")
            ordinal = _require_exact_int(
                "replica_ordinal", _field(record, "replica_ordinal", copy_where)
            )
            physical, size_bytes, is_device_addressable = _native_chunk_placement(
                record,
                copy_where,
                f"copy {ordinal}",
                copy_device_bytes,
                "replica copies must be equal-sized",
                extents_by_segment,
            )
            # A copy sits in its logical domain from the core-to-domain map,
            # folded onto the Flex domains.
            if 0 <= ordinal < len(copy_domains):
                expected_domain = fold_domain(copy_domains[ordinal], num_domains)
                if physical["physical_domain_id"] != expected_domain:
                    kind = (
                        "per-core"
                        if locality is ReplicaLocality.CORE
                        else "per-HBM-group"
                    )
                    raise ValueError(
                        f"copy {ordinal} of a {kind} replica is in memory "
                        f"domain {physical['physical_domain_id']}, not "
                        f"{expected_domain}"
                    )
            entries.append(
                ReplicaPlacementEntry(
                    replica_ordinal=ordinal,
                    byte_length=size_bytes,
                    is_device_addressable=is_device_addressable,
                    physical=physical,
                )
            )
        _require_disjoint_segments(extents_by_segment, "replica copies")

    neutral = ReplicatedReceipt(
        locality=locality,
        num_copies=num_copies,
        copy_device_bytes=copy_device_bytes,
        total_bytes=total_bytes,
        core_to_replica=core_to_replica,
        entries=tuple(entries),
    )
    validate_replicated_receipt(neutral, domain_map)
    return neutral
