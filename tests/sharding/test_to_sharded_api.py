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

"""Tests for torch.spyre.to_sharded(x, Shard(d))."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch_spyre

from torch_spyre._inductor import config as spyre_config
from torch.distributed.tensor import Partial, Replicate, Shard

import torch_spyre._sharded_api as sharded_api
from device_env import emulation_ready, num_shards
from side_effect_utils import subprocess_import_side_effects
from torch_spyre._sharded_api import (
    is_replicated,
    is_sharded,
    sharding_info,
    to_sharded,
)
from torch_spyre.sharding import SpyreShardingSpec

_REAL_ACTIVE_CORE_COUNT = sharded_api._active_core_count


class _TensorSubclass(torch.Tensor):
    pass


def expects_raise(test):
    """Tag a rejection test (see tests/inductor/utils_inductor.py)."""
    test._expects_raise = True
    return test


def _source(shape=(16,), dtype=torch.float32):
    count = 1
    for extent in shape:
        count *= extent
    values = torch.arange(count, dtype=torch.int64)
    if dtype is torch.bool:
        values = values.remainder(2).to(dtype)
    else:
        values = values.to(dtype)
    return values.reshape(shape).clone()


class _NativeCalled(Exception):
    """Raised by the fake runtime: validation let a request through."""


@pytest.fixture(autouse=True)
def active_cores(monkeypatch):
    """Pin the active core count; tests that shard 16 ways set it to 16."""

    state = {"cores": 8}
    monkeypatch.setattr(sharded_api, "_active_core_count", lambda: state["cores"])
    return state


@pytest.fixture
def no_runtime(monkeypatch):
    """Fail if a request gets past validation to the runtime."""

    calls = []

    def init():
        calls.append("init")
        raise _NativeCalled

    monkeypatch.setattr(sharded_api, "_ensure_spyre_runtime_initialized", init)
    return calls


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _spyre_device_available() -> bool:
    try:
        return hasattr(torch, "spyre") and torch.spyre.device_count() > 0
    except (RuntimeError, ImportError):
        return False


_requires_spyre = pytest.mark.skipif(
    not (_spyre_device_available() and emulation_ready()),
    reason="requires a registered Spyre device and a Flex device mode that "
    "admits sharded allocations (see device_env.emulation_ready)",
)


def test_importing_sharded_api_has_no_backend_or_runtime_side_effects():
    effects = subprocess_import_side_effects("import torch_spyre._sharded_api")
    assert effects == {
        "extension": False,
        "distributed": False,
        "spyre_registered": False,
        "runtime": False,
    }


# ---------------------------------------------------------------------------
# Validation: every rejection happens before the runtime is touched (CPU only).
# ---------------------------------------------------------------------------


def test_valid_request_reaches_the_runtime(no_runtime):
    with pytest.raises(_NativeCalled):
        to_sharded(_source((16,)), Shard(0))
    assert no_runtime == ["init"]


@pytest.mark.parametrize("placement", [Partial(), object(), None, 0])
def test_placement_must_be_shard_or_replicate(no_runtime, placement):
    with pytest.raises(TypeError, match="exactly .*Shard or Replicate"):
        to_sharded(_source(), placement)
    assert no_runtime == []


@pytest.mark.parametrize("placement", [Replicate(), [Replicate()]])
def test_replicate_reaches_the_runtime(no_runtime, placement):
    with pytest.raises(_NativeCalled):
        to_sharded(_source((3, 5)), placement)
    assert no_runtime == ["init"]


def test_replicate_takes_no_shard_count(no_runtime):
    with pytest.raises(ValueError, match="num_shards"):
        to_sharded(_source(), Replicate(), num_shards=8)
    assert no_runtime == []


def test_replicate_needs_no_divisible_dimension_or_matching_core_count(
    no_runtime, active_cores
):
    # One unified copy: no shard planning, so an odd shape and an unsupported
    # core count are fine.
    active_cores["cores"] = 32
    with pytest.raises(_NativeCalled):
        to_sharded(_source((3, 5)), Replicate())


@pytest.mark.parametrize(
    "source,message",
    [
        (None, "torch.Tensor"),
        (_source(dtype=torch.int64), "dtype"),
        (torch.empty(16, requires_grad=True), "gradients"),
        (torch.empty(4, 4).t(), "contiguous"),
    ],
)
def test_replicate_validates_the_source_before_runtime(no_runtime, source, message):
    with pytest.raises((TypeError, ValueError), match=message):
        to_sharded(source, Replicate())
    assert no_runtime == []


def test_spec_object_is_not_the_public_placement(no_runtime):
    # Construct a fully valid spec first: SpyreShardingSpec(Shard(0)) alone
    # raises a dataclass TypeError whose message names the class (which
    # contains "Shard"), so that form passes even if to_sharded
    # accepts spec objects. A valid spec isolates the placement rejection.
    spec = SpyreShardingSpec(Shard(0), 8)
    with pytest.raises(TypeError, match="placement must be exactly"):
        to_sharded(_source(), spec)
    assert no_runtime == []


def test_tp_style_single_element_list_placement_is_accepted(no_runtime):
    """``[Shard(0)]`` is the torch.distributed.tensor idiom; accept it."""

    with pytest.raises(_NativeCalled):
        to_sharded(_source((16,)), [Shard(0)])
    assert no_runtime == ["init"]


@pytest.mark.parametrize("placement", [[Shard(0), Shard(1)], [], [Shard(0), None]])
def test_placement_list_must_hold_exactly_one_entry(no_runtime, placement):
    with pytest.raises(TypeError, match="single Shard or Replicate"):
        to_sharded(_source((16,)), placement)
    assert no_runtime == []


def test_num_shards_defaults_to_the_active_core_count(no_runtime, active_cores):
    active_cores["cores"] = 16

    with pytest.raises(_NativeCalled):
        to_sharded(_source((32,)), Shard(0))
    assert no_runtime == ["init"]


def test_default_count_must_be_a_supported_shard_count(no_runtime, active_cores):
    active_cores["cores"] = 32

    with pytest.raises(ValueError, match="8 or 16"):
        to_sharded(_source((32,)), Shard(0))
    assert no_runtime == []


@pytest.mark.parametrize("num_shards", [0, 32])
def test_unsupported_shard_counts_fail(no_runtime, num_shards):
    with pytest.raises(ValueError, match="8 or 16"):
        to_sharded(_source((32,)), Shard(0), num_shards=num_shards)
    assert no_runtime == []


def test_num_shards_is_keyword_only(no_runtime):
    with pytest.raises(TypeError):
        to_sharded(_source((16,)), Shard(0), 8)
    assert no_runtime == []


@pytest.mark.parametrize(
    "num_shards,cores", [(8, 16), (16, 8), (8, 32), (16, 32), (8, 1)]
)
def test_shard_count_must_equal_active_cores(
    no_runtime, active_cores, num_shards, cores
):
    active_cores["cores"] = cores

    with pytest.raises(ValueError, match=f"SENCORES={cores}"):
        to_sharded(_source((32,)), Shard(0), num_shards=num_shards)
    assert no_runtime == []


@spyre_config.patch(sencores=16)
def test_active_core_count_reads_inductor_sencores():
    assert _REAL_ACTIVE_CORE_COUNT() == 16


@pytest.mark.parametrize(
    "source,message",
    [
        (None, "torch.Tensor"),
        (object(), "torch.Tensor"),
        (_source(dtype=torch.int64), "dtype"),
        (torch.empty(16, device="meta"), "CPU tensor"),
        (torch.tensor(1.0), "scalar"),
        (torch.empty(0), "positive"),
        (torch.empty(64, 0), "positive"),  # an empty sharded tensor
        (torch.empty(16, requires_grad=True), "gradients"),
        (torch.empty(16).as_strided((8,), (1,), 1), "zero storage offset"),
        (torch.empty(4, 4).t(), "contiguous"),
        (torch.empty(32)[8:24], "zero storage offset|base-like"),
        (torch.arange(16.0).reshape(16), "base-like"),
    ],
)
def test_invalid_sources_fail_before_runtime(no_runtime, source, message):
    with pytest.raises((TypeError, ValueError), match=message):
        to_sharded(source, Shard(0))
    assert no_runtime == []


def test_tensor_subclass_fails_before_runtime(no_runtime):
    with pytest.raises(TypeError, match="torch.Tensor or torch.nn.Parameter"):
        to_sharded(_source().as_subclass(_TensorSubclass), Shard(0))
    assert no_runtime == []


def test_parameter_without_grad_reaches_runtime(no_runtime):
    source = torch.nn.Parameter(_source(), requires_grad=False)

    with pytest.raises(_NativeCalled):
        to_sharded(source, Shard(0))


@pytest.mark.parametrize(
    "shape,dim,num_shards,message",
    [
        ((16, 2), 2, 8, "outside"),
        ((16, 2), -3, 8, "outside"),
    ],
)
def test_planning_failures_precede_runtime(
    no_runtime, active_cores, shape, dim, num_shards, message
):
    active_cores["cores"] = num_shards
    with pytest.raises(ValueError, match=message):
        to_sharded(torch.empty(shape), Shard(dim), num_shards=num_shards)
    assert no_runtime == []


@pytest.mark.parametrize(
    "shape,dim,num_shards",
    [
        # Smaller non-empty tail shards.
        ((10, 2), 0, 8),
        ((24,), 0, 16),
        # Fewer elements than shards: trailing shards are empty.
        ((3, 2), 0, 8),
        ((5,), 0, 16),
    ],
)
def test_uneven_requests_reach_the_runtime(
    no_runtime, active_cores, shape, dim, num_shards
):
    """PyTorch Shard chunk semantics admit uneven (and empty-tail) shards."""
    active_cores["cores"] = num_shards
    with pytest.raises(_NativeCalled):
        to_sharded(_source(shape), Shard(dim), num_shards=num_shards)
    assert no_runtime == ["init"]


def test_is_sharded_is_false_for_non_spyre_values():
    assert not is_sharded(torch.empty(4))
    assert not is_sharded(object())
    with pytest.raises(TypeError, match="sharded"):
        sharding_info(torch.empty(4))


# ---------------------------------------------------------------------------
# Device: the result is a real sharded torch.Tensor (requires a Spyre card).
# ---------------------------------------------------------------------------


def _expected_round_trip(source):
    """The value an ordinary unsharded H2D/D2H round trip produces."""

    return source.to("spyre").cpu()


_DEVICE_CASES = [
    ((16, 64), 0, torch.float16),
    ((64, 256), 1, torch.float32),
    ((32, 128), 0, torch.bfloat16),
    ((2, 32, 64), 1, torch.float16),
    ((32,), 0, torch.float32),
]


@_requires_spyre
@pytest.mark.parametrize("num_shards", [8, 16])
@pytest.mark.parametrize("shape,dim,dtype", _DEVICE_CASES)
def test_device_result_is_a_sharded_tensor(active_cores, shape, dim, dtype, num_shards):
    active_cores["cores"] = num_shards
    shape = tuple(e * (2 if i == dim % len(shape) else 1) for i, e in enumerate(shape))
    source = torch.randn(shape).to(dtype)

    result = torch.spyre.to_sharded(source, Shard(dim), num_shards=num_shards)

    assert type(result) is torch.Tensor
    assert result.device.type == "spyre"
    assert result.shape == source.shape
    assert result.dtype == dtype
    assert torch.spyre.is_sharded(result)
    info = torch.spyre.sharding_info(result)
    assert info.placement == Shard(dim % len(shape))
    assert info.num_shards == num_shards
    # The public receipt is generation-neutral: identity, core binding, and
    # per-shard device and valid byte lengths. The adapter's mapping of the
    # opaque physical fields is covered on CPU in
    # test_segment_emulated_receipt; the device's physical placement itself
    # is not asserted here.
    assert [e.shard_ordinal for e in info.receipt.entries] == list(range(num_shards))
    assert [e.core_id for e in info.receipt.entries] == list(range(num_shards))
    assert {e.byte_length for e in info.receipt.entries} == {info.shard_device_bytes}
    assert torch.equal(result.to("cpu"), _expected_round_trip(source))


def _expected_shard_geometry(shape, dim, dtype, num_shards):
    """Per-shard (logical shard extent, valid_bytes) from PyTorch's helper."""
    extent = shape[dim]
    local_extents = [
        Shard(dim).local_shard_size_and_offset(extent, num_shards, ordinal)
        for ordinal in range(num_shards)
    ]
    element_size = torch.empty((), dtype=dtype).element_size()
    return [
        (shard_extent, torch.Size(local_shape).numel() * element_size)
        for shard_extent, _logical_offset in local_extents
        for local_shape in [
            [shard_extent if d == dim else shape[d] for d in range(len(shape))]
        ]
    ]


@_requires_spyre
@pytest.mark.parametrize("num_shards", [8, 16])
@pytest.mark.parametrize(
    "shape_fn,dim,dtype",
    [
        # Smaller non-empty tail plus trailing empty shards.
        (lambda n: (4 * n + 5, 64), 0, torch.float16),
        # Fewer elements than shards: every trailing shard is empty.
        (lambda n: (3, 64), 0, torch.float16),
        # Shard on the stick dim, not dividing whole sticks: device padding
        # and logical (valid) bytes differ per shard.
        (lambda n: (32, 64 * n + 5), 1, torch.float32),
        # Empty trailing shards along the stick dim itself.
        (lambda n: (16, 3), 1, torch.float16),
    ],
    ids=["smaller-tail", "empty-tail", "padded-stick-dim", "empty-tail-stick-dim"],
)
def test_device_uneven_shards_round_trip_and_receipt(
    active_cores, shape_fn, dim, dtype, num_shards
):
    active_cores["cores"] = num_shards
    shape = shape_fn(num_shards)
    source = _source(shape, dtype)

    result = torch.spyre.to_sharded(source, Shard(dim), num_shards=num_shards)

    assert result.shape == source.shape and result.dtype == dtype
    assert torch.spyre.is_sharded(result)
    info = torch.spyre.sharding_info(result)
    assert info.placement == Shard(dim % len(shape))
    assert info.num_shards == num_shards
    expected = _expected_shard_geometry(shape, dim, dtype, num_shards)
    device_lengths = []
    for ordinal, (shard_extent, valid_bytes) in enumerate(expected):
        entry = info.receipt.entry(ordinal)
        assert entry.core_id == ordinal
        assert entry.byte_length > 0 and entry.byte_length % 128 == 0
        assert entry.valid_byte_length == valid_bytes
        if shard_extent == 0:
            # Empty shard: no logical bytes, still an addressable chunk.
            assert valid_bytes == 0 and entry.byte_length >= 128
        else:
            assert entry.byte_length >= valid_bytes
        device_lengths.append(entry.byte_length)
    assert info.shard_device_bytes == max(device_lengths)
    assert info.receipt.total_bytes >= sum(device_lengths)
    assert (
        sum(e.valid_byte_length for e in info.receipt.entries)
        == source.numel() * source.element_size()
    )

    assert torch.equal(result.cpu(), _expected_round_trip(source))
    # Box view of an uneven sharding: overlaps a smaller/empty tail.
    if shape[dim] >= 5:
        box = [slice(None)] * len(shape)
        box[dim] = slice(1, 5)
        assert torch.equal(result[tuple(box)].cpu(), source[tuple(box)])
    # fill_/zero_ skip empty shards and cover every element of the rest.
    result.fill_(5)
    assert torch.equal(result.cpu(), torch.full(shape, 5, dtype=dtype))
    result.zero_()
    assert torch.equal(result.cpu(), torch.zeros(shape, dtype=dtype))


@_requires_spyre
@pytest.mark.parametrize(
    "gather",
    [
        lambda t: t.to("cpu"),
        lambda t: t.cpu(),
        lambda t: t.to(torch.device("cpu")),
        lambda t: t.to(device="cpu"),
    ],
)
def test_device_gather_forms(gather):
    source = torch.randn(32, 64, dtype=torch.float32)
    result = torch.spyre.to_sharded(source, Shard(0))

    assert torch.equal(gather(result), source)


@_requires_spyre
@pytest.mark.parametrize("num_shards", [8, 16])
def test_device_shards_spread_round_robin_across_domains(active_cores, num_shards):
    """Each shard names its Flex memory domain: shard i lands in i % N."""

    from torch_spyre import _C

    active_cores["cores"] = num_shards
    source = torch.randn(num_shards * 4, 64, dtype=torch.float32)

    # to_sharded initializes the Flex runtime; num_memory_domains
    # reports the topology of the initialized allocator.
    result = torch.spyre.to_sharded(source, Shard(0), num_shards=num_shards)
    num_domains = _C.num_memory_domains()

    info = torch.spyre.sharding_info(result)
    expected = [i % num_domains for i in range(num_shards)]
    assert [e.physical["physical_domain_id"] for e in info.receipt.entries] == (
        expected
    )
    # Placement is an allocation-time fact: the round trip is unaffected.
    assert torch.equal(result.cpu(), source)


@_requires_spyre
def test_device_each_shard_is_in_its_own_chunk():
    source = torch.randn(32, 64, dtype=torch.float32)
    result = torch.spyre.to_sharded(source, Shard(0))
    from torch_spyre import _C

    # Overwrite shard 3 on the device through a fresh copy: only its rows move.
    replacement = source.clone()
    replacement[12:16] = 7.0
    _C.copy_tensor(replacement, result, non_blocking=False)
    assert torch.equal(result.cpu(), replacement)
    assert torch.equal(result.cpu()[:12], source[:12])


@_requires_spyre
@pytest.mark.parametrize("num_shards", [8, 16])
@pytest.mark.parametrize(
    "dim, dtype",
    [(0, torch.float32), (1, torch.float32), (0, torch.float16)],
)
@pytest.mark.parametrize("op", ["fill", "zero"])
def test_device_fill_writes_every_shard(active_cores, num_shards, dim, dtype, op):
    # fill_/zero_ fill each shard's own chunk, so every element of every
    # shard changes and the result is still sharded with the same placement.
    active_cores["cores"] = num_shards
    shape = [num_shards * 4, 64]
    shape[dim] = num_shards * 64
    result = torch.spyre.to_sharded(
        _source(tuple(shape), dtype), Shard(dim), num_shards=num_shards
    )
    before = torch.spyre.sharding_info(result)
    assert before.num_shards == num_shards

    if op == "fill":
        result.fill_(3)
        expected = torch.full(tuple(shape), 3, dtype=dtype)
    else:
        result.zero_()
        expected = torch.zeros(tuple(shape), dtype=dtype)

    assert torch.equal(result.cpu(), expected)
    assert torch.spyre.is_sharded(result)
    after = torch.spyre.sharding_info(result)
    assert (after.placement, after.num_shards, after.shard_device_bytes) == (
        before.placement,
        before.num_shards,
        before.shard_device_bytes,
    )


@_requires_spyre
@pytest.mark.parametrize(
    "dim, dtype",
    [(0, torch.float32), (0, torch.float16), (1, torch.float32), (1, torch.float16)],
)
@pytest.mark.parametrize("call", ["method", "function"])
def test_clone_keeps_sharding(active_cores, dim, dtype, call):
    # An eager clone of a sharded tensor is a sharded tensor with the same
    # placement and values, in its own storage (#5823). It compiles, so the
    # shard count is the active SENCORES (one core per shard), and Shard(0)
    # rows are one stick wide (wider rows need #5827).
    n = num_shards()
    active_cores["cores"] = n
    stick = torch_spyre._C.get_elem_in_stick(dtype)
    shape = (4 * n, stick) if dim == 0 else (4, 64 * n)
    y = torch.spyre.to_sharded(_source(shape, dtype), Shard(dim), num_shards=n)
    before = y.cpu()

    c = y.clone() if call == "method" else torch.clone(y)

    assert torch.spyre.is_sharded(c)
    got, want = torch.spyre.sharding_info(c), torch.spyre.sharding_info(y)
    assert (got.placement, got.num_shards, got.shard_device_bytes) == (
        want.placement,
        want.num_shards,
        want.shard_device_bytes,
    )
    assert torch.equal(c.cpu(), before)
    # Its own storage: filling the clone leaves the source unchanged.
    c.fill_(3)
    assert torch.equal(c.cpu(), torch.full(shape, 3, dtype=dtype))
    assert torch.equal(y.cpu(), before)


@_requires_spyre
@expects_raise
def test_clone_of_box_view_of_sharded_fails_closed(active_cores):
    # Only whole sharded tensors can be cloned so far: a box view's clone is
    # rejected like any other compiled op on a box view, and the base is
    # unchanged.
    n = num_shards()
    active_cores["cores"] = n
    y = torch.spyre.to_sharded(
        _source((4 * n, 64), torch.float16), Shard(0), num_shards=n
    )
    before = y.cpu()
    with pytest.raises(RuntimeError, match="base tensors from to_sharded"):
        y[0:n].clone()
    assert torch.equal(y.cpu(), before)


@_requires_spyre
@expects_raise
def test_clone_of_sharded_rejects_other_memory_formats(active_cores):
    n = num_shards()
    active_cores["cores"] = n
    y = torch.spyre.to_sharded(
        _source((4 * n, 64), torch.float16), Shard(0), num_shards=n
    )
    with pytest.raises(RuntimeError, match="supports only memory_format"):
        y.clone(memory_format=torch.channels_last)


@_requires_spyre
def test_device_fill_then_copy_runs_in_order(active_cores):
    # A fill, then a copy whose source differs from the fill only in rows
    # 12:16: the copy must land after the fill. The copy rewrites every
    # shard, so this checks fill/copy ordering, not that each shard is filled
    # in its own chunk (test_device_fill_writes_every_shard checks that).
    from torch_spyre import _C

    result = torch.spyre.to_sharded(torch.randn(32, 64), Shard(0))
    result.fill_(5.0)
    replacement = torch.full((32, 64), 5.0)
    replacement[12:16] = 7.0
    _C.copy_tensor(replacement, result, non_blocking=False)

    assert torch.equal(result.cpu(), replacement)


@_requires_spyre
@pytest.mark.parametrize("shape", [(64,), (3, 5), (8, 64)])
def test_device_replicate_is_one_tagged_unified_copy(shape):
    from torch_spyre import _C

    source = _source(shape, torch.float16)

    result = torch.spyre.to_sharded(source, Replicate())

    assert type(result) is torch.Tensor
    assert result.device.type == "spyre"
    assert result.shape == source.shape
    assert _C._spyre_is_replicated(result)
    assert torch.spyre.is_replicated(result)
    assert not torch.spyre.is_sharded(result)
    with pytest.raises(TypeError, match="is_replicated"):
        torch.spyre.sharding_info(result)
    assert torch.equal(result.cpu(), _expected_round_trip(source))


@_requires_spyre
def test_device_plain_tensor_is_not_replicated():
    assert not torch.spyre.is_replicated(_source((16,)).to("spyre"))
    assert not torch.spyre.is_replicated(
        torch.spyre.to_sharded(_source((16, 64)), Shard(0))
    )


def test_is_replicated_is_false_for_non_spyre_values():
    assert not is_replicated(torch.empty(4))
    assert not is_replicated(None)


@_requires_spyre
def test_device_mark_replicated_rejects_a_view_of_unified_storage():
    from torch_spyre import _C

    base = _source((16, 64)).to("spyre")
    with pytest.raises(RuntimeError, match="zero storage offset"):
        _C._spyre_mark_replicated(base[4:8])
    with pytest.raises(RuntimeError, match="whole Spyre tensor"):
        _C._spyre_mark_replicated(base[:4])
    assert not torch.spyre.is_replicated(base)


@_requires_spyre
def test_device_mark_replicated_rejects_sharded_storage():
    from torch_spyre import _C

    sharded = torch.spyre.to_sharded(_source((16, 64)), Shard(0))
    with pytest.raises(RuntimeError, match="unified"):
        _C._spyre_mark_replicated(sharded)
    assert not _C._spyre_is_replicated(sharded)


@_requires_spyre
def test_device_replicated_signature_differs_from_plain_and_sharded():
    from torch_spyre._monkey_patch import _sharding_key

    source = _source((16, 64), torch.float16)
    replicated = torch.spyre.to_sharded(source, Replicate())
    plain = source.to("spyre")
    sharded = torch.spyre.to_sharded(source, Shard(0))

    keys = [_sharding_key(t) for t in (replicated, plain, sharded)]

    assert keys[0] == ("replicate", 1)
    assert keys[1] is None
    assert len({repr(key) for key in keys}) == 3
    # Address-free: a second allocation has the same signature.
    assert _sharding_key(torch.spyre.to_sharded(source, Replicate())) == keys[0]
