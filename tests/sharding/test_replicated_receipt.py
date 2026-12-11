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

"""Tests for the Replicate() placement receipt (#7011).

The neutral receipt (``ReplicatedReceipt``, ``validate_replicated_receipt``)
and the segment-emulated adapter that builds it from the native record
(``replicated_receipt_from_native``). CPU only: no runtime is touched.
"""

from __future__ import annotations

import copy
import dataclasses

import pytest

from torch_spyre._native_placement import (
    DISPATCHABLE_TENSOR_SEGMENTS,
    replicated_receipt_from_native,
)
from torch_spyre.sharding import (
    ReplicaLocality,
    ReplicaPlacementEntry,
    ReplicatedReceipt,
    expected_core_to_replica,
    validate_replicated_receipt,
)

_COPY_BYTES = 256
_DOMAINS = 4


def _receipt(kind, num_cores=8, num_domains=_DOMAINS, **overrides):
    """A valid receipt of ``kind``, with field overrides for failure cases."""
    copies = {
        ReplicaLocality.UNIFIED: 1,
        ReplicaLocality.HBM_GROUP: num_domains,
        ReplicaLocality.CORE: num_cores,
    }[kind]
    fields = {
        "locality": kind,
        "num_copies": copies,
        "copy_device_bytes": _COPY_BYTES,
        "total_bytes": copies * _COPY_BYTES,
        "core_to_replica": expected_core_to_replica(kind, num_cores, num_domains),
        "entries": tuple(
            ReplicaPlacementEntry(
                replica_ordinal=k,
                byte_length=_COPY_BYTES,
                is_device_addressable=True,
                physical={},
            )
            for k in range(copies)
        ),
    }
    fields.update(overrides)
    return ReplicatedReceipt(**fields)


# ---------------------------------------------------------------------------
# Neutral receipt
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_cores", [8, 16])
@pytest.mark.parametrize("locality", list(ReplicaLocality))
def test_valid_receipt_passes_neutral_validation(locality, num_cores):
    receipt = _receipt(locality, num_cores)
    cores = None if locality is ReplicaLocality.UNIFIED else num_cores

    validate_replicated_receipt(receipt, cores, _DOMAINS)

    assert receipt.localized == (locality is not ReplicaLocality.UNIFIED)
    assert receipt.entry(0).replica_ordinal == 0
    with pytest.raises(KeyError):
        receipt.entry(receipt.num_copies)


def test_core_map_binds_each_core_to_its_copy():
    core = _receipt(ReplicaLocality.CORE, 8)
    group = _receipt(ReplicaLocality.HBM_GROUP, 8)
    unified = _receipt(ReplicaLocality.UNIFIED)

    assert [core.replica_for_core(c).replica_ordinal for c in range(8)] == list(
        range(8)
    )
    # Core c's shard is in domain c % D, so it reads the copy in that domain.
    assert [group.replica_for_core(c).replica_ordinal for c in range(8)] == [
        0,
        1,
        2,
        3,
        0,
        1,
        2,
        3,
    ]
    assert unified.core_to_replica is None
    assert unified.replica_for_core(15).replica_ordinal == 0


def test_receipt_is_frozen_and_hashable_by_identity_fields():
    receipt = _receipt(ReplicaLocality.CORE)

    with pytest.raises(dataclasses.FrozenInstanceError):
        receipt.num_copies = 1  # type: ignore[misc]
    assert len({_receipt(loc).locality for loc in ReplicaLocality}) == 3


def test_unified_receipt_is_one_copy_with_no_core_map():
    with pytest.raises(ValueError, match="one copy that every core reads"):
        validate_replicated_receipt(
            _receipt(ReplicaLocality.UNIFIED, core_to_replica=(0,) * 8),
            None,
            _DOMAINS,
        )


def test_per_core_receipt_has_one_copy_per_core():
    receipt = _receipt(
        ReplicaLocality.CORE,
        num_copies=4,
        entries=_receipt(ReplicaLocality.HBM_GROUP).entries,
    )

    with pytest.raises(ValueError, match="has 8 copies, not 4"):
        validate_replicated_receipt(receipt, 8, _DOMAINS)


def test_per_group_receipt_has_one_copy_per_domain():
    with pytest.raises(ValueError, match="has 4 copies, not 8"):
        validate_replicated_receipt(
            _receipt(ReplicaLocality.CORE, locality=ReplicaLocality.HBM_GROUP),
            8,
            _DOMAINS,
        )


def test_non_identity_per_core_map_fails_closed():
    # A non-identity binding is #5829's to define; until then it is rejected.
    swapped = (1, 0) + tuple(range(2, 8))

    with pytest.raises(ValueError, match="binds core c to copy c"):
        validate_replicated_receipt(
            _receipt(ReplicaLocality.CORE, core_to_replica=swapped), 8, _DOMAINS
        )


def test_per_group_map_must_follow_the_shard_domains():
    blocks = tuple(c // 2 for c in range(8))

    with pytest.raises(ValueError, match="c % domains"):
        validate_replicated_receipt(
            _receipt(ReplicaLocality.HBM_GROUP, core_to_replica=blocks),
            8,
            _DOMAINS,
        )


def test_localized_receipt_needs_a_supported_core_count():
    with pytest.raises(ValueError, match="8 or 16 cores"):
        validate_replicated_receipt(_receipt(ReplicaLocality.CORE, 8), 32, _DOMAINS)


def test_receipt_ordinals_must_cover_zero_to_k():
    entries = tuple(
        dataclasses.replace(e, replica_ordinal=e.replica_ordinal + 1)
        for e in _receipt(ReplicaLocality.CORE).entries
    )

    with pytest.raises(ValueError, match="0..K-1"):
        validate_replicated_receipt(
            _receipt(ReplicaLocality.CORE, entries=entries), 8, _DOMAINS
        )


def test_receipt_copies_must_be_device_addressable():
    entries = list(_receipt(ReplicaLocality.CORE).entries)
    entries[3] = dataclasses.replace(entries[3], is_device_addressable=False)

    with pytest.raises(ValueError, match="copy 3 is not device addressable"):
        validate_replicated_receipt(
            _receipt(ReplicaLocality.CORE, entries=tuple(entries)), 8, _DOMAINS
        )


def test_receipt_copies_must_hold_a_whole_copy():
    entries = list(_receipt(ReplicaLocality.CORE).entries)
    entries[0] = dataclasses.replace(entries[0], byte_length=_COPY_BYTES - 128)

    with pytest.raises(ValueError, match="each hold one copy"):
        validate_replicated_receipt(
            _receipt(ReplicaLocality.CORE, entries=tuple(entries)), 8, _DOMAINS
        )


def test_receipt_total_must_cover_every_copy():
    with pytest.raises(ValueError, match="cover every copy"):
        validate_replicated_receipt(
            _receipt(ReplicaLocality.CORE, total_bytes=_COPY_BYTES), 8, _DOMAINS
        )


def test_receipt_locality_must_be_the_enum():
    with pytest.raises(TypeError, match="ReplicaLocality"):
        validate_replicated_receipt(
            _receipt(ReplicaLocality.UNIFIED, locality="unified"), None, _DOMAINS
        )


# ---------------------------------------------------------------------------
# Segment-emulated adapter
# ---------------------------------------------------------------------------


def _native_unified(size_bytes=_COPY_BYTES):
    return {
        "locality": "unified",
        "num_copies": 1,
        "copy_device_bytes": _COPY_BYTES,
        "total_bytes": size_bytes,
        "global_shape": [2, 64],
        "core_to_replica": [],
        "copies": [
            {
                "replica_ordinal": 0,
                "size_bytes": size_bytes,
                "is_device_addressable": True,
            }
        ],
    }


def _native_localized(locality, num_cores=8, num_domains=_DOMAINS):
    loc = ReplicaLocality(locality)
    core_map = expected_core_to_replica(loc, num_cores, num_domains)
    count = len(set(core_map))
    copies = []
    for k in range(count):
        segment = DISPATCHABLE_TENSOR_SEGMENTS[k % 6]
        copies.append(
            {
                "replica_ordinal": k,
                "physical_domain_id": k % num_domains,
                "region_id": 10 + segment,
                "segment_id": segment,
                "segment_offset_bytes": (k // 6) * _COPY_BYTES,
                "size_bytes": _COPY_BYTES,
                "is_device_addressable": True,
            }
        )
    return {
        "locality": locality,
        "num_copies": count,
        "copy_device_bytes": _COPY_BYTES,
        "total_bytes": count * _COPY_BYTES,
        "global_shape": [2, 64],
        "core_to_replica": list(core_map),
        "copies": copies,
    }


def test_unified_native_record_builds_a_one_copy_receipt():
    # The unified allocation may be padded past one copy (host bytes larger
    # than device bytes); only coverage is required.
    receipt = replicated_receipt_from_native(_native_unified(384), _DOMAINS)

    assert receipt.locality is ReplicaLocality.UNIFIED
    assert receipt.num_copies == 1
    assert receipt.core_to_replica is None
    assert receipt.entry(0).byte_length == 384
    assert dict(receipt.entry(0).physical) == {}


@pytest.mark.parametrize("num_cores", [8, 16])
@pytest.mark.parametrize("locality", ["hbm_group", "core"])
def test_localized_native_record_builds_its_receipt(locality, num_cores):
    receipt = replicated_receipt_from_native(
        _native_localized(locality, num_cores), _DOMAINS
    )

    assert receipt.locality is ReplicaLocality(locality)
    assert receipt.localized
    assert receipt.num_copies == (_DOMAINS if locality == "hbm_group" else num_cores)
    assert receipt.core_to_replica == expected_core_to_replica(
        receipt.locality, num_cores, _DOMAINS
    )
    with pytest.raises(TypeError):
        receipt.entry(0).physical["segment_id"] = 1  # type: ignore[index]


def test_native_locality_must_be_known():
    native = _native_unified()
    native["locality"] = "per_rack"

    with pytest.raises(ValueError, match="locality must be one of"):
        replicated_receipt_from_native(native, _DOMAINS)


def test_native_record_needs_one_record_per_copy():
    native = _native_localized("core")
    native["copies"].pop()

    with pytest.raises(ValueError, match="one record per copy"):
        replicated_receipt_from_native(native, _DOMAINS)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("segment_id", 0, "dispatchable Tensor segment"),
        ("size_bytes", 384, "equal-sized"),
        ("segment_offset_bytes", 64, "offset is not device aligned"),
        ("segment_offset_bytes", -128, "negative segment offset"),
        ("is_device_addressable", False, "not device addressable"),
        ("is_device_addressable", 1, "concrete bool"),
        ("region_id", 1.0, "concrete int"),
    ],
)
def test_malformed_native_copy_fails_closed(field, value, message):
    native = _native_localized("core")
    native["copies"][2][field] = value

    with pytest.raises((TypeError, ValueError), match=message):
        replicated_receipt_from_native(native, _DOMAINS)


def test_missing_native_field_fails_closed():
    native = _native_localized("core")
    del native["copies"][1]["physical_domain_id"]

    with pytest.raises(ValueError, match="missing 'physical_domain_id'"):
        replicated_receipt_from_native(native, _DOMAINS)


def test_native_copies_must_not_overlap_within_a_segment():
    native = _native_localized("core")
    native["copies"][6] = copy.deepcopy(native["copies"][0]) | {
        "replica_ordinal": 6,
        "physical_domain_id": 6 % _DOMAINS,
    }

    with pytest.raises(ValueError, match="overlap within a physical segment"):
        replicated_receipt_from_native(native, _DOMAINS)


def test_per_group_copy_must_sit_in_its_own_domain():
    native = _native_localized("hbm_group")
    native["copies"][2]["physical_domain_id"] = 0

    with pytest.raises(ValueError, match="copy 2 .* domain 0, not 2"):
        replicated_receipt_from_native(native, _DOMAINS)


def test_per_core_copy_must_sit_in_the_domain_of_its_shard():
    # Copy 5 belongs in domain 5 % _DOMAINS: where core 5's own shard lives.
    native = _native_localized("core")
    native["copies"][5]["physical_domain_id"] = (5 % _DOMAINS + 1) % _DOMAINS

    with pytest.raises(ValueError, match="copy 5 of a per-core replica"):
        replicated_receipt_from_native(native, _DOMAINS)


def test_native_core_map_is_validated():
    native = _native_localized("core")
    native["core_to_replica"][0], native["core_to_replica"][1] = 1, 0

    with pytest.raises(ValueError, match="binds core c to copy c"):
        replicated_receipt_from_native(native, _DOMAINS)


def test_unified_native_record_carries_no_core_map():
    native = _native_unified()
    native["core_to_replica"] = [0] * 8

    with pytest.raises(ValueError, match="no core map"):
        replicated_receipt_from_native(native, _DOMAINS)
