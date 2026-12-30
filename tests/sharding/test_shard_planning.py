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

"""Tests for decision-independent semantic shard geometry."""

from __future__ import annotations

import dataclasses

import pytest
import torch
from torch.distributed.tensor import Partial, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard

from side_effect_utils import forbid_distributed
from torch_spyre.sharding import (
    ShardPlanningUnavailableError,
    ShardRange,
    compute_shard_range,
    plan_equal_shards,
    plan_shards,
)


class _IntSubclass(int):
    pass


class _Indexable:
    def __index__(self):
        return 1


class _ShardSubclass(Shard):
    pass


@pytest.mark.parametrize("extent", [0, 3, 8, 10, 16])
@pytest.mark.parametrize("ordinal", range(8))
def test_adapter_matches_public_helper(extent, ordinal):
    placement = Shard(0)
    expected_extent, expected_offset = placement.local_shard_size_and_offset(
        extent, 8, ordinal
    )
    actual = compute_shard_range(placement, 2, extent, 8, ordinal)
    assert (actual.logical_extent, actual.logical_offset) == (
        expected_extent,
        expected_offset,
    )


@pytest.mark.parametrize("dim,normalized", [(0, 0), (1, 1), (-1, 1), (-2, 0)])
def test_dimension_normalization(dim, normalized):
    actual = compute_shard_range(Shard(dim), 2, 16, 8, 0)
    assert actual.tensor_dim == normalized


@pytest.mark.parametrize("dim", [-3])
def test_dimension_rejected_before_normalization(dim):
    with pytest.raises(ValueError, match="outside"):
        compute_shard_range(Shard(dim), 2, 16, 8, 0)


def test_scalar_rank_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        compute_shard_range(Shard(0), 0, 16, 8, 0)


@pytest.mark.parametrize(
    "argument,value",
    [
        ("tensor_rank", True),
        ("global_extent", False),
        ("shard_count", True),
        ("shard_ordinal", False),
        ("tensor_rank", _IntSubclass(2)),
        ("global_extent", _IntSubclass(16)),
        ("shard_count", _Indexable()),
        ("shard_ordinal", _Indexable()),
    ],
)
def test_adapter_rejects_non_exact_integers(argument, value):
    arguments = {
        "placement": Shard(0),
        "tensor_rank": 2,
        "global_extent": 16,
        "shard_count": 8,
        "shard_ordinal": 0,
    }
    arguments[argument] = value
    with pytest.raises(TypeError, match="concrete int"):
        compute_shard_range(**arguments)


@pytest.mark.parametrize(
    "arguments,message",
    [
        ({"global_extent": -1}, "nonnegative"),
        ({"shard_count": 0}, "positive"),
        ({"shard_count": -1}, "positive"),
        ({"shard_ordinal": -1}, "within"),
        ({"shard_ordinal": 8}, "within"),
    ],
)
def test_adapter_rejects_invalid_geometry(arguments, message):
    values = {
        "placement": Shard(0),
        "tensor_rank": 2,
        "global_extent": 16,
        "shard_count": 8,
        "shard_ordinal": 0,
    }
    values.update(arguments)
    with pytest.raises(ValueError, match=message):
        compute_shard_range(**values)


@pytest.mark.parametrize(
    "placement",
    [
        _ShardSubclass(0),
        _StridedShard(0, split_factor=2),
        Replicate(),
        Partial(),
        [Shard(0)],
        (Shard(0),),
    ],
)
def test_exact_shard_placement_is_required(placement):
    with pytest.raises(TypeError, match="exactly"):
        compute_shard_range(placement, 2, 16, 8, 0)
    with pytest.raises(TypeError, match="exactly"):
        plan_shards((16, 2), placement, 8)


def test_shard_boolean_dimension_has_public_observable_value():
    placement = Shard(True)
    assert placement.dim == 1
    assert type(placement.dim) is int
    assert compute_shard_range(placement, 2, 16, 8, 0).tensor_dim == 1


def test_helper_is_called_once_with_exact_arguments(monkeypatch):
    original = Shard.local_shard_size_and_offset
    calls = []

    def recording_helper(extent, count, ordinal):
        calls.append((extent, count, ordinal))
        return original(extent, count, ordinal)

    monkeypatch.setattr(
        Shard, "local_shard_size_and_offset", staticmethod(recording_helper)
    )
    compute_shard_range(Shard(0), 2, 16, 8, 3)
    assert calls == [(16, 8, 3)]


def test_instance_helper_shadow_cannot_fabricate_geometry():
    placement = Shard(0)
    placement.local_shard_size_and_offset = lambda *args: (16, 0)
    actual = compute_shard_range(placement, 2, 16, 8, 3)
    assert (actual.logical_extent, actual.logical_offset) == (2, 6)


@pytest.mark.parametrize(
    "result",
    [
        None,
        [2, 0],
        (2,),
        (2, 0, 1),
        (True, 0),
        (2, False),
        (-1, 0),
        (2, -1),
        (17, 0),
        (2, 15),
    ],
)
def test_malformed_helper_result_fails_closed(monkeypatch, result):
    monkeypatch.setattr(
        Shard, "local_shard_size_and_offset", staticmethod(lambda *args: result)
    )
    with pytest.raises(ShardPlanningUnavailableError):
        compute_shard_range(Shard(0), 2, 16, 8, 0)


def test_missing_helper_fails_closed(monkeypatch):
    monkeypatch.setattr(Shard, "local_shard_size_and_offset", None)
    with pytest.raises(ShardPlanningUnavailableError, match="unavailable"):
        compute_shard_range(Shard(0), 2, 16, 8, 0)


def test_raising_helper_fails_closed_without_fallback(monkeypatch):
    def failing_helper(*args):
        raise RuntimeError("incompatible helper")

    monkeypatch.setattr(
        Shard, "local_shard_size_and_offset", staticmethod(failing_helper)
    )
    with pytest.raises(ShardPlanningUnavailableError, match="failed") as error:
        compute_shard_range(Shard(0), 2, 16, 8, 0)
    assert isinstance(error.value.__cause__, RuntimeError)


def test_plan_accepts_exactly_eight_equal_nonempty_ranges():
    result = plan_shards([3, 32], Shard(-1), 8)
    assert len(result) == 8
    assert tuple(r.shard_ordinal for r in result) == tuple(range(8))
    assert tuple(r.logical_offset for r in result) == tuple(range(0, 32, 4))
    assert {r.logical_extent for r in result} == {4}
    assert {r.tensor_dim for r in result} == {1}
    assert isinstance(result, tuple)
    assert all(isinstance(r, ShardRange) for r in result)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result[0].logical_offset = 1
    assert not hasattr(result[0], "__dict__")


def test_plan_equal_shards_alias_keeps_chunk_semantics():
    # Historical name: same plan as plan_shards, including uneven shards.
    assert plan_equal_shards((10, 3), Shard(0), 8) == plan_shards((10, 3), Shard(0), 8)


@pytest.mark.parametrize("shard_count", [8, 16])
@pytest.mark.parametrize("extent", [1, 3, 5, 10, 15, 17, 20, 24, 65, 100])
def test_plan_follows_pytorch_shard_chunk_semantics(extent, shard_count):
    placement = Shard(0)
    result = plan_shards((extent, 3), placement, shard_count)

    assert len(result) == shard_count
    for ordinal, shard_range in enumerate(result):
        want_extent, want_offset = placement.local_shard_size_and_offset(
            extent, shard_count, ordinal
        )
        assert shard_range.shard_ordinal == ordinal
        assert shard_range.tensor_dim == 0
        assert shard_range.logical_offset == want_offset
        assert shard_range.logical_extent == want_extent

    # Equal full chunks, at most one smaller non-empty trailing shard, then
    # empty shards (extent 0) whose offsets cover the global extent.
    chunk = (extent + shard_count - 1) // shard_count
    extents = [r.logical_extent for r in result]
    nonempty = [extent_i for extent_i in extents if extent_i > 0]
    assert nonempty
    assert all(extent_i == chunk for extent_i in nonempty[:-1])
    assert nonempty[-1] <= chunk
    assert extents == nonempty + [0] * (shard_count - len(nonempty))
    assert sum(extents) == extent


@pytest.mark.parametrize(
    "shard_count,extent,expected_extents,expected_offsets",
    [
        (8, 10, [2, 2, 2, 2, 2, 0, 0, 0], [0, 2, 4, 6, 8, 10, 10, 10]),
        (8, 20, [3, 3, 3, 3, 3, 3, 2, 0], [0, 3, 6, 9, 12, 15, 18, 20]),
        (
            16,
            20,
            [2] * 10 + [0] * 6,
            [2 * i for i in range(10)] + [20] * 6,
        ),
        (
            16,
            67,
            [5] * 13 + [2, 0, 0],
            [5 * i for i in range(13)] + [65, 67, 67],
        ),
    ],
)
def test_plan_uneven_shards_have_smaller_last_and_empty_trailing_shards(
    shard_count, extent, expected_extents, expected_offsets
):
    result = plan_shards((extent, 4), Shard(0), shard_count)

    assert [r.logical_extent for r in result] == expected_extents
    assert [r.logical_offset for r in result] == expected_offsets
    # Empty shards address no element; their offset is the global extent.
    assert all(r.logical_offset == extent for r in result if r.logical_extent == 0)


@pytest.mark.parametrize("shape", [(), [], (8, 0), (0, 8), (8, -1)])
def test_plan_rejects_scalar_zero_and_negative_shapes(shape):
    with pytest.raises(ValueError):
        plan_shards(shape, Shard(0), 8)


@pytest.mark.parametrize(
    "shape",
    [
        (True, 8),
        (8, False),
        (_IntSubclass(8), 8),
        (8, _Indexable()),
        (torch.SymInt, 8),
    ],
)
def test_plan_rejects_nonconcrete_shape_entries(shape):
    with pytest.raises(TypeError, match="concrete ints"):
        plan_shards(shape, Shard(0), 8)


@pytest.mark.parametrize("count", [8, 16])
def test_plan_rejects_out_of_range_shard_dim(count):
    with pytest.raises(ValueError, match="outside"):
        plan_shards((16, 4), Shard(2), count)
    with pytest.raises(ValueError, match="outside"):
        plan_shards((16, 4), Shard(-3), count)


def test_planner_rejects_geometry_that_is_not_pytorch_chunk_semantics(monkeypatch):
    # Gap-free and covering, non-increasing, yet not torch.chunk's split:
    # for extent 20 over 8 shards the last shards must be (2, 0), not (1, 1).
    original = Shard.local_shard_size_and_offset

    def bad_tail_helper(extent, count, ordinal):
        if ordinal == 6:
            return (1, 18)
        if ordinal == 7:
            return (1, 19)
        return original(extent, count, ordinal)

    monkeypatch.setattr(
        Shard, "local_shard_size_and_offset", staticmethod(bad_tail_helper)
    )
    with pytest.raises(ValueError, match="chunk semantics"):
        plan_shards((20, 2), Shard(0), 8)


def test_planner_does_not_mutate_mutable_input():
    accepted = [16, 3]
    before = accepted.copy()
    plan_shards(accepted, Shard(0), 8)
    assert accepted == before

    rejected = [0, 3]
    before = rejected.copy()
    with pytest.raises(ValueError):
        plan_shards(rejected, Shard(0), 8)
    assert rejected == before


def test_planner_calls_helper_once_for_each_ordinal(monkeypatch):
    original = Shard.local_shard_size_and_offset
    calls = []

    def recording_helper(extent, count, ordinal):
        calls.append((extent, count, ordinal))
        return original(extent, count, ordinal)

    monkeypatch.setattr(
        Shard, "local_shard_size_and_offset", staticmethod(recording_helper)
    )
    plan_shards((24, 3), Shard(0), 8)
    assert calls == [(24, 8, ordinal) for ordinal in range(8)]


def test_planner_rejects_inconsistent_helper_geometry(monkeypatch):
    original = Shard.local_shard_size_and_offset

    def gapped_helper(extent, count, ordinal):
        local_extent, offset = original(extent, count, ordinal)
        return local_extent, offset + (1 if ordinal == 4 else 0)

    monkeypatch.setattr(
        Shard, "local_shard_size_and_offset", staticmethod(gapped_helper)
    )
    with pytest.raises(ValueError, match="gap-free"):
        plan_shards((16, 2), Shard(0), 8)


def test_planning_has_no_distributed_side_effects(monkeypatch):
    assert not torch.distributed.is_initialized()
    forbid_distributed(monkeypatch)
    compute_shard_range(Shard(0), 2, 16, 8, 0)
    plan_shards((16, 2), Shard(0), 8)
    assert not torch.distributed.is_initialized()
