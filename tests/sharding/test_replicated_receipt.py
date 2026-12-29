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
import functools

import pytest

from torch_spyre._native_placement import (
    DISPATCHABLE_TENSOR_SEGMENTS,
    replicated_receipt_from_native,
)
from torch_spyre.sharding import (
    ReplicaLocality,
    ReplicaPlacementEntry,
    ReplicatedReceipt,
    core_domain_map,
    expected_core_to_replica,
    expected_replica_domains,
    fold_domain,
    validate_replicated_receipt,
)

_COPY_BYTES = 256
# Flex memory domains the allocator folds the logical domains onto: 4 in
# emulation (the number the native fixtures below use), 8 on a native 1p5.
_DOMAINS = 4

# Flex's real 1p5 core -> memory domain table (Device1p5MemoryTopology::
# populate): 8 domains over 16 cores in overlapping runs.
_1P5_AFFINITY = [
    [0, 1, 2],
    [2, 3, 4],
    [4, 5, 6],
    [6, 7],
    [8, 9, 10],
    [10, 11, 12],
    [12, 13, 14],
    [14, 15],
]


@functools.lru_cache(maxsize=None)
def _map(num_cores):
    """The core -> domain map torch-spyre places ``num_cores`` cores by."""
    return core_domain_map(num_cores)


def _receipt(kind, num_cores=8, **overrides):
    """A valid receipt of ``kind``, with field overrides for failure cases."""
    domain_map = None if kind is ReplicaLocality.UNIFIED else _map(num_cores)
    copies = {
        ReplicaLocality.UNIFIED: 1,
        ReplicaLocality.HBM_GROUP: len(_map(num_cores).domains),
        ReplicaLocality.CORE: num_cores,
    }[kind]
    fields = {
        "locality": kind,
        "num_copies": copies,
        "copy_device_bytes": _COPY_BYTES,
        "total_bytes": copies * _COPY_BYTES,
        "core_to_replica": expected_core_to_replica(kind, domain_map),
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
    domain_map = None if locality is ReplicaLocality.UNIFIED else _map(num_cores)

    validate_replicated_receipt(receipt, domain_map)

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
    # Core c's shard is in its home domain, so it reads the copy in that domain.
    assert [group.replica_for_core(c).replica_ordinal for c in range(8)] == [
        0,
        0,
        1,
        1,
        2,
        2,
        3,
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
        )


def test_per_core_receipt_has_one_copy_per_core():
    receipt = _receipt(
        ReplicaLocality.CORE,
        num_copies=4,
        entries=_receipt(ReplicaLocality.HBM_GROUP).entries,
    )

    with pytest.raises(ValueError, match="has 8 copies, not 4"):
        validate_replicated_receipt(receipt, _map(8))


def test_per_group_receipt_has_one_copy_per_domain():
    with pytest.raises(ValueError, match="has 4 copies, not 8"):
        validate_replicated_receipt(
            _receipt(ReplicaLocality.CORE, locality=ReplicaLocality.HBM_GROUP),
            _map(8),
        )


def test_non_identity_per_core_map_fails_closed():
    # A non-identity binding is #5829's to define; until then it is rejected.
    swapped = (1, 0) + tuple(range(2, 8))

    with pytest.raises(ValueError, match="binds core c to copy c"):
        validate_replicated_receipt(
            _receipt(ReplicaLocality.CORE, core_to_replica=swapped), _map(8)
        )


def test_per_group_map_must_follow_the_home_domains():
    # The old numbering convention, c % D, is not where a core's shard lives.
    modulo = tuple(c % 4 for c in range(8))

    with pytest.raises(ValueError, match="copy of its home memory domain"):
        validate_replicated_receipt(
            _receipt(ReplicaLocality.HBM_GROUP, core_to_replica=modulo),
            _map(8),
        )


def test_localized_receipt_needs_a_supported_core_count():
    with pytest.raises(ValueError, match="8 or 16 cores"):
        validate_replicated_receipt(
            _receipt(ReplicaLocality.CORE, 8),
            core_domain_map(32, [list(range(32))]),
        )


def test_receipt_ordinals_must_cover_zero_to_k():
    entries = tuple(
        dataclasses.replace(e, replica_ordinal=e.replica_ordinal + 1)
        for e in _receipt(ReplicaLocality.CORE).entries
    )

    with pytest.raises(ValueError, match="0..K-1"):
        validate_replicated_receipt(
            _receipt(ReplicaLocality.CORE, entries=entries), _map(8)
        )


def test_receipt_copies_must_be_device_addressable():
    entries = list(_receipt(ReplicaLocality.CORE).entries)
    entries[3] = dataclasses.replace(entries[3], is_device_addressable=False)

    with pytest.raises(ValueError, match="copy 3 is not device addressable"):
        validate_replicated_receipt(
            _receipt(ReplicaLocality.CORE, entries=tuple(entries)), _map(8)
        )


def test_receipt_copies_must_hold_a_whole_copy():
    entries = list(_receipt(ReplicaLocality.CORE).entries)
    entries[0] = dataclasses.replace(entries[0], byte_length=_COPY_BYTES - 128)

    with pytest.raises(ValueError, match="each hold one copy"):
        validate_replicated_receipt(
            _receipt(ReplicaLocality.CORE, entries=tuple(entries)), _map(8)
        )


def test_receipt_total_must_cover_every_copy():
    with pytest.raises(ValueError, match="cover every copy"):
        validate_replicated_receipt(
            _receipt(ReplicaLocality.CORE, total_bytes=_COPY_BYTES), _map(8)
        )


def test_receipt_locality_must_be_the_enum():
    with pytest.raises(TypeError, match="ReplicaLocality"):
        validate_replicated_receipt(
            _receipt(ReplicaLocality.UNIFIED, locality="unified"), None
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
    domain_map = _map(num_cores)
    core_map = expected_core_to_replica(loc, domain_map)
    copy_domains = expected_replica_domains(loc, domain_map)
    count = len(copy_domains)
    copies = []
    for k in range(count):
        segment = DISPATCHABLE_TENSOR_SEGMENTS[k % 6]
        copies.append(
            {
                "replica_ordinal": k,
                "physical_domain_id": fold_domain(copy_domains[k], num_domains),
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


@pytest.mark.parametrize("num_domains", [1, _DOMAINS, 8])
@pytest.mark.parametrize("num_cores", [8, 16])
@pytest.mark.parametrize("locality", ["hbm_group", "core"])
def test_localized_native_record_builds_its_receipt(locality, num_cores, num_domains):
    receipt = replicated_receipt_from_native(
        _native_localized(locality, num_cores, num_domains), num_domains
    )

    assert receipt.locality is ReplicaLocality(locality)
    assert receipt.localized
    # One copy per distinct home domain: cores 2j and 2j+1 share a domain.
    assert receipt.num_copies == (
        num_cores // 2 if locality == "hbm_group" else num_cores
    )
    assert receipt.core_to_replica == expected_core_to_replica(
        receipt.locality, _map(num_cores)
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
        "physical_domain_id": fold_domain(_map(8).core_to_domain[6], _DOMAINS),
    }

    with pytest.raises(ValueError, match="overlap within a physical segment"):
        replicated_receipt_from_native(native, _DOMAINS)


def test_per_group_copy_must_sit_in_its_own_domain():
    native = _native_localized("hbm_group")
    native["copies"][2]["physical_domain_id"] = 0

    with pytest.raises(ValueError, match="copy 2 .* domain 0, not 2"):
        replicated_receipt_from_native(native, _DOMAINS)


def test_per_core_copy_must_sit_in_the_domain_of_its_shard():
    # Copy 5 belongs in core 5's home domain (2), where its own shard lives.
    native = _native_localized("core")
    home = fold_domain(_map(8).core_to_domain[5], _DOMAINS)
    native["copies"][5]["physical_domain_id"] = (home + 1) % _DOMAINS

    with pytest.raises(ValueError, match="copy 5 of a per-core replica"):
        replicated_receipt_from_native(native, _DOMAINS)


def test_native_domain_map_must_cover_the_recorded_cores():
    native = _native_localized("core")

    with pytest.raises(ValueError, match="covers 8 cores, the domain map 16"):
        replicated_receipt_from_native(native, _DOMAINS, _map(16))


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


# ---------------------------------------------------------------------------
# Core -> memory domain map
# ---------------------------------------------------------------------------


def test_default_map_follows_the_1p5_table_at_16_cores():
    domain_map = _map(16)

    # The overlapping runs give every core its own pair's domain.
    assert domain_map.core_to_domain == tuple(c // 2 for c in range(16))
    assert domain_map.domains == tuple(range(8))
    assert domain_map.core_to_group == tuple(c // 2 for c in range(16))


def test_default_map_at_8_cores_touches_only_the_first_four_domains():
    domain_map = _map(8)

    assert domain_map.core_to_domain == tuple(c // 2 for c in range(8))
    assert domain_map.domains == (0, 1, 2, 3)


@pytest.mark.parametrize("num_cores", [8, 16])
def test_every_core_is_local_to_its_home_domain(num_cores):
    # The point of the map: the core reads a copy the table lists as local.
    domain_map = _map(num_cores)

    for core, domain in enumerate(domain_map.core_to_domain):
        assert core in _1P5_AFFINITY[domain]


def test_map_over_an_explicit_overlapping_table_matches_the_default():
    assert core_domain_map(16, _1P5_AFFINITY) == _map(16)


def test_map_breaks_ties_toward_the_least_loaded_lowest_domain():
    # Core 1 is in both domains; domain 0 already holds core 0, so core 1 goes
    # to the empty domain 1, and core 2 (only in domain 1) joins it.
    domain_map = core_domain_map(3, [[0, 1], [1, 2]])

    assert domain_map.core_to_domain == (0, 1, 1)
    assert domain_map.domains == (0, 1)
    assert domain_map.core_to_group == (0, 1, 1)


def test_map_over_disjoint_domains_keeps_each_core_in_its_run():
    # Flex's emulated topology shape: disjoint contiguous runs.
    domain_map = core_domain_map(8, [[0, 1], [2, 3], [4, 5], [6, 7]])

    assert domain_map.core_to_domain == (0, 0, 1, 1, 2, 2, 3, 3)
    assert domain_map.domains == (0, 1, 2, 3)


def test_map_over_one_domain_has_a_single_group():
    domain_map = core_domain_map(8, [list(range(8))])

    assert domain_map.core_to_domain == (0,) * 8
    assert domain_map.domains == (0,)
    assert domain_map.core_to_group == (0,) * 8


def test_map_ignores_cores_beyond_the_active_count():
    # Domains 2-7 list only cores 4 and up, which 4 active cores do not include.
    domain_map = core_domain_map(4, _1P5_AFFINITY)

    assert domain_map.domains == (0, 1)
    assert domain_map.core_to_domain == (0, 0, 1, 1)


def test_map_rejects_a_core_no_domain_lists():
    with pytest.raises(ValueError, match="core 7"):
        core_domain_map(8, [[0, 1, 2, 3], [4, 5, 6]])


def test_map_rejects_an_oversized_core_count_without_allocating():
    # The 1p5 table lists cores 0-15: the count is refused at core 16.
    with pytest.raises(ValueError, match="core 16"):
        core_domain_map(2**32 - 1)


@pytest.mark.parametrize(
    "logical,num_domains,folded",
    [(5, 8, 5), (5, 4, 1), (7, 4, 3), (7, 1, 0)],
)
def test_fold_domain_wraps_logical_domains_onto_flex_domains(
    logical, num_domains, folded
):
    assert fold_domain(logical, num_domains) == folded
