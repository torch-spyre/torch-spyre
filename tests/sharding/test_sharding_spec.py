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

"""Tests for the internal sharding layout and shard/slot bindings."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import torch

import pytest
from torch.distributed.tensor import Replicate, Shard

from torch_spyre.sharding import (
    ShardRange,
    SUPPORTED_SHARD_COUNTS,
    ShardChunkBinding,
    ShardedReceipt,
    ShardPlacementEntry,
    SpyreShardingSpec,
    plan_shards,
    validate_sharded_receipt,
)


def test_supported_shard_counts_are_the_slot_core_shapes():
    assert SUPPORTED_SHARD_COUNTS == (8, 16)


def test_spec_is_immutable():
    spec = SpyreShardingSpec(Shard(0), 8)

    assert spec.placement == Shard(0)
    assert spec.num_shards == 8
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.num_shards = 16


@pytest.mark.parametrize("num_shards", SUPPORTED_SHARD_COUNTS)
def test_bindings_map_each_shard_to_matching_slot_and_core(num_shards):
    spec = SpyreShardingSpec(Shard(0), num_shards)
    bindings = spec.bindings((num_shards * 2, 3))

    assert type(bindings) is tuple
    assert len(bindings) == num_shards
    for ordinal, binding in enumerate(bindings):
        assert type(binding) is ShardChunkBinding
        assert type(binding.shard_range) is ShardRange
        assert binding.shard_range.shard_ordinal == ordinal
        assert binding.shard_range.logical_offset == ordinal * 2
        assert binding.shard_range.logical_extent == 2
        assert binding.placement_slot_id == ordinal
        assert binding.core_id == ordinal


def test_bindings_carry_no_physical_placement():
    fields = {field.name for field in dataclasses.fields(ShardChunkBinding)}

    assert fields == {"shard_range", "placement_slot_id", "core_id"}


@pytest.mark.parametrize("num_shards", SUPPORTED_SHARD_COUNTS)
def test_plan_matches_planner(num_shards):
    spec = SpyreShardingSpec(Shard(-1), num_shards)

    assert spec.plan((3, 33)) == plan_shards((3, 33), Shard(-1), num_shards)


@pytest.mark.parametrize("num_shards", SUPPORTED_SHARD_COUNTS)
def test_bindings_follow_pytorch_shard_chunk_geometry(num_shards):
    spec = SpyreShardingSpec(Shard(0), num_shards)
    extent = 4 * num_shards + 3
    bindings = spec.bindings((extent, 2))

    assert len(bindings) == num_shards
    expected_offset = 0
    for ordinal, binding in enumerate(bindings):
        want_extent, want_offset = Shard(0).local_shard_size_and_offset(
            extent, num_shards, ordinal
        )
        assert binding.shard_range.logical_offset == want_offset
        assert binding.shard_range.logical_extent == want_extent
        assert want_offset == expected_offset
        expected_offset += want_extent
        # Identity slot-to-core map; shard identity is the ordinal.
        assert binding.placement_slot_id == ordinal
        assert binding.core_id == ordinal
    assert expected_offset == extent


@pytest.mark.parametrize("placement", [Replicate(), object(), None])
def test_placement_must_be_exact_shard(placement):
    with pytest.raises(TypeError, match="Shard"):
        SpyreShardingSpec(placement, 8)


@pytest.mark.parametrize("num_shards", [8.0, "8", True, None])
def test_shard_count_must_be_concrete_int(num_shards):
    with pytest.raises(TypeError, match="concrete int"):
        SpyreShardingSpec(Shard(0), num_shards)


def test_sixteen_shards_admit_chunk_semantics_with_trailing_empty_shards():
    ranges = SpyreShardingSpec(Shard(0), 16).plan((24,))

    assert [r.logical_extent for r in ranges] == [2] * 12 + [0] * 4
    assert [r.logical_offset for r in ranges] == [2 * i for i in range(12)] + [24] * 4


# ---------------------------------------------------------------------------
# Generation-neutral placement receipt.
#
# These tests document the neutral contract directly: the segment-emulated
# adapter pre-empts every one of these failure modes with stricter checks of
# its own, so a future backend is the caller that relies on them.
# ---------------------------------------------------------------------------


def _receipt(
    num_shards=8,
    shard_bytes=128,
    *,
    ordinals=None,
    cores=None,
    lengths=None,
    valid_lengths=None,
    addressable=None,
    total_bytes=None,
):
    """Build a ShardedReceipt with per-entry overrides for failure cases.

    Note: ``zip`` truncates to the shortest override list; the entry-count
    test below relies on that (7-long ordinals/cores vs 8-long defaults).
    ``shard_device_bytes`` is the largest per-entry device length.
    """

    ordinals = ordinals if ordinals is not None else list(range(num_shards))
    cores = cores if cores is not None else list(range(num_shards))
    lengths = lengths if lengths is not None else [shard_bytes] * num_shards
    valid_lengths = (
        valid_lengths
        if valid_lengths is not None
        else [max(length, 0) for length in lengths]
    )
    addressable = addressable if addressable is not None else [True] * num_shards
    entries = tuple(
        ShardPlacementEntry(
            shard_ordinal=ordinal,
            core_id=core,
            byte_length=length,
            valid_byte_length=valid,
            is_device_addressable=flag,
            physical={"segment_id": ordinal % 6 + 1},
        )
        for ordinal, core, length, valid, flag in zip(
            ordinals, cores, lengths, valid_lengths, addressable
        )
    )
    if total_bytes is None:
        total_bytes = sum(max(length, 0) for length in lengths)
    return ShardedReceipt(
        num_shards=num_shards,
        shard_device_bytes=max((length for length in lengths if length > 0), default=0),
        total_bytes=total_bytes,
        entries=entries,
    )


@pytest.mark.parametrize("num_shards", SUPPORTED_SHARD_COUNTS)
def test_valid_receipt_passes_neutral_validation(num_shards):
    receipt = _receipt(num_shards)

    validate_sharded_receipt(receipt, num_shards, 128)

    assert receipt.entry(0).shard_ordinal == 0
    assert receipt.entry(num_shards - 1).core_id == num_shards - 1
    with pytest.raises(KeyError):
        receipt.entry(num_shards)


def test_receipt_entry_count_must_match_shard_count():
    receipt = _receipt(ordinals=list(range(7)), cores=list(range(7)))

    with pytest.raises(ValueError, match="one entry per shard"):
        validate_sharded_receipt(receipt, 8, 128)


def test_receipt_ordinals_must_cover_zero_to_n():
    receipt = _receipt(ordinals=list(range(1, 9)), cores=list(range(8)))

    with pytest.raises(ValueError, match="0..N-1"):
        validate_sharded_receipt(receipt, 8, 128)


def test_receipt_needs_one_core_per_shard():
    receipt = _receipt(cores=[0] * 8)

    with pytest.raises(ValueError, match="one core per shard"):
        validate_sharded_receipt(receipt, 8, 128)


def test_receipt_admits_uneven_shards_with_per_shard_lengths():
    # PyTorch Shard semantics admit uneven shards: here shard 7 is the
    # largest (256 bytes vs 128; the lengths are hand-built, not sorted),
    # and valid lengths differ too.
    receipt = _receipt(lengths=[128] * 7 + [256], valid_lengths=[64] * 7 + [128])

    validate_sharded_receipt(receipt, 8, 256)

    assert [e.byte_length for e in receipt.entries] == [128] * 7 + [256]
    assert [e.valid_byte_length for e in receipt.entries] == [64] * 7 + [128]


def test_receipt_largest_shard_bytes_must_match_shard_device_bytes():
    receipt = _receipt(lengths=[128] * 7 + [256])

    with pytest.raises(ValueError, match="largest shard"):
        validate_sharded_receipt(receipt, 8, 128)


def test_receipt_valid_byte_length_must_be_nonnegative_and_bounded():
    receipt = _receipt(valid_lengths=[128] * 7 + [-1])
    with pytest.raises(ValueError, match="nonnegative"):
        validate_sharded_receipt(receipt, 8, 128)

    receipt = _receipt(valid_lengths=[128] * 7 + [129])
    with pytest.raises(ValueError, match="must not exceed"):
        validate_sharded_receipt(receipt, 8, 128)


def test_receipt_admits_empty_shard_with_addressable_placeholder_chunk():
    # An empty shard holds no valid bytes but still owns an addressable
    # device chunk, so device and logical sizes stay distinct.
    receipt = _receipt(
        lengths=[128] * 4 + [128] * 4,
        valid_lengths=[128] * 3 + [0] * 5,
    )

    validate_sharded_receipt(receipt, 8, 128)

    assert sum(e.valid_byte_length for e in receipt.entries) == 3 * 128


def test_receipt_shards_must_be_device_addressable():
    receipt = _receipt(addressable=[True] * 7 + [False])

    with pytest.raises(ValueError, match="device addressable"):
        validate_sharded_receipt(receipt, 8, 128)


def test_receipt_total_must_cover_the_request():
    receipt = _receipt(total_bytes=128 * 7)

    with pytest.raises(ValueError, match="cover the requested"):
        validate_sharded_receipt(receipt, 8, 128)


def test_receipt_rejects_zero_shards():
    with pytest.raises(ValueError, match="at least one shard"):
        validate_sharded_receipt(_receipt(0), 0, 128)


def test_receipt_rejects_nonpositive_shard_bytes():
    receipt = _receipt(
        shard_bytes=-128,
        lengths=[-128] * 8,
        valid_lengths=[-128] * 8,
        total_bytes=-128 * 8,
    )

    with pytest.raises(ValueError, match="positive"):
        validate_sharded_receipt(receipt, 8, -128)


def test_coverage_guard_passes_when_device_tests_executed():
    from device_suite import device_coverage_verdict

    verdict, message = device_coverage_verdict(
        device_collected=36,
        device_executed=0,
        suite_collected=2,
        suite_executed=2,
        vf_capable=True,
        runtime_open=False,
        collect_only=False,
    )
    assert verdict == "pass"
    assert message is None


def test_coverage_guard_fails_when_vf_host_ran_nothing():
    from device_suite import device_coverage_verdict

    verdict, message = device_coverage_verdict(
        device_collected=36,
        device_executed=0,
        suite_collected=2,
        suite_executed=0,
        vf_capable=True,
        runtime_open=False,
        collect_only=False,
    )
    assert verdict == "fail"
    assert "bound VFs" in message


def test_coverage_guard_warns_when_no_device():
    from device_suite import device_coverage_verdict

    verdict, message = device_coverage_verdict(
        device_collected=36,
        device_executed=0,
        suite_collected=2,
        suite_executed=0,
        vf_capable=False,
        runtime_open=False,
        collect_only=False,
    )
    assert verdict == "warn"
    assert "0 of 36" in message


def test_coverage_guard_passes_on_collect_only_and_subsets():
    from device_suite import device_coverage_verdict

    # --collect-only: nothing was supposed to run.
    assert device_coverage_verdict(36, 0, 2, 0, True, False, True)[0] == "pass"
    # A -k selection that deselected the wrapper: the in-process skip of a
    # hand-picked device test is by design, not silent rot.
    assert device_coverage_verdict(1, 0, 0, 0, True, False, False)[0] == "pass"
    # Runtime already open: the wrapper skips by design (run files alone).
    verdict, _ = device_coverage_verdict(36, 0, 2, 0, True, True, False)
    assert verdict == "warn"


def test_vf_mode_is_promoted_to_emulation_before_the_runtime_loads(monkeypatch):
    from device_env import promote_vf_mode_to_emulation
    from torch_spyre._inductor import config as spyre_config

    if not hasattr(torch, "spyre"):
        pytest.skip(
            "TORCH_DEVICE_BACKEND_AUTOLOAD=0: torch.spyre is not registered, "
            "so the runtime-open interplay this test pins cannot exist"
        )

    # The promotion must be a no-op once the runtime is open (the mode is
    # fixed then). Earlier tests in a combined run may have opened it, so
    # pin the state this test reasons about instead of inheriting it.
    monkeypatch.setattr(torch.spyre, "is_initialized", lambda: False)

    # promote() rewrites torch_spyre._inductor.config.sencores directly
    # when that module is already imported, and monkeypatch.setenv does
    # not undo that — the core count would leak to later tests in this
    # process (on a device-less runner the conftest never rewrote it).
    # patch() restores the attribute on exit, whatever the calls inside
    # did to it. (Not monkeypatch.setattr: pytest 9.2 regression.)
    with spyre_config.patch(sencores=spyre_config.sencores):
        # The whole suite runs in the emulation shape: a full-core VF
        # environment (SENCORES=32) is rewritten to EMUL1p5 with SENCORES
        # forced into the sharded-admitting shapes.
        monkeypatch.setenv("FLEX_DEVICE", "VF")
        monkeypatch.setenv("SENCORES", "8")
        assert promote_vf_mode_to_emulation() is True
        assert os.environ["FLEX_DEVICE"] == "EMUL1p5"
        assert os.environ["SENCORES"] == "8"

        monkeypatch.setenv("FLEX_DEVICE", "VF")
        monkeypatch.setenv("SENCORES", "32")
        assert promote_vf_mode_to_emulation() is True
        assert os.environ["FLEX_DEVICE"] == "EMUL1p5"
        assert os.environ["SENCORES"] == "8"

        monkeypatch.setenv("FLEX_DEVICE", "VF")
        monkeypatch.setenv("SENCORES", "16")
        assert promote_vf_mode_to_emulation() is True
        assert os.environ["SENCORES"] == "16"
        monkeypatch.delenv("SENCORES")

        # Other modes are left alone (PF stays PF; unset stays unset).
        monkeypatch.setenv("FLEX_DEVICE", "PF")
        assert promote_vf_mode_to_emulation() is False
        assert os.environ["FLEX_DEVICE"] == "PF"
        monkeypatch.delenv("FLEX_DEVICE")
        assert promote_vf_mode_to_emulation() is False
        assert "FLEX_DEVICE" not in os.environ

        # With the runtime already open, even VF is left alone.
        monkeypatch.setattr(torch.spyre, "is_initialized", lambda: True)
        monkeypatch.setenv("FLEX_DEVICE", "VF")
        monkeypatch.setenv("SENCORES", "8")
        assert promote_vf_mode_to_emulation() is False
        assert os.environ["FLEX_DEVICE"] == "VF"


def test_promotion_flag_tracks_the_vf_rewrite(monkeypatch):
    """session_promoted() is what lets the wrapper tell a promoted session
    (VF rewritten by the conftest: in-process tests at one shape, children
    owed for the others) from a process the user launched directly in an
    emulation shape (tests run in-process, no children owed)."""
    import device_env
    from device_env import promote_vf_mode_to_emulation, session_promoted
    from torch_spyre._inductor import config as spyre_config

    if not hasattr(torch, "spyre"):
        pytest.skip(
            "TORCH_DEVICE_BACKEND_AUTOLOAD=0: torch.spyre is not registered, "
            "so the runtime-open interplay this test pins cannot exist"
        )
    monkeypatch.setattr(torch.spyre, "is_initialized", lambda: False)
    # The flag is process-global and the conftest may legitimately have set
    # it (a promoted session); pin only what the calls below do to it, and
    # restore the ambient value so this test cannot leak a promotion into
    # the rest of the process.
    monkeypatch.setattr(device_env, "_promoted_to_emulation", False)

    # promote() rewrites torch_spyre._inductor.config.sencores directly
    # when that module is already imported; patch() restores it on exit
    # (see test_vf_mode_is_promoted_to_emulation_before_the_runtime_loads).
    with spyre_config.patch(sencores=spyre_config.sencores):
        monkeypatch.setenv("FLEX_DEVICE", "EMUL1p5")
        monkeypatch.setenv("SENCORES", "8")
        assert promote_vf_mode_to_emulation() is False
        assert session_promoted() is False

        monkeypatch.setenv("FLEX_DEVICE", "VF")
        assert promote_vf_mode_to_emulation() is True
        assert session_promoted() is True

        # Sticky: a later non-VF no-op does not un-promote the session.
        monkeypatch.setenv("FLEX_DEVICE", "PF")
        assert promote_vf_mode_to_emulation() is False
        assert session_promoted() is True


def test_promoted_uncovered_cases_flags_the_missing_shapes():
    """The promoted-session half of the coverage guard (issue #6498).

    A promoted session runs its device tests in-process at the ambient
    shape only, so every other collected wrapper case must reach its body
    (a call-phase report, any outcome — the unusable-mode skip and the
    ambient-shape skip are body skips). Pure function of the guard's
    registries, so it is tested here instead of on a VF host.
    """
    from device_suite import promoted_uncovered_cases

    add = "tests/sharding/test_sharded_add.py::test_device_suite_in_emulation_shape"
    all_cases = {
        f"{add}[EMUL1p5-8]",
        f"{add}[EMUL1p5-16]",
        f"{add}[EMUL1p5-small-dma-8]",
        f"{add}[EMUL1p5-small-dma-16]",
    }

    # Nothing collected: nothing owed.
    assert promoted_uncovered_cases(set(), set(), 8) == []

    # Every non-ambient case ran (in any outcome); the ambient case may or
    # may not have — it is owed nothing.
    called = all_cases - {f"{add}[EMUL1p5-16]"}
    assert promoted_uncovered_cases(all_cases, called, 8) == [f"{add}[EMUL1p5-16]"]

    # A body skip counts as ran (mode unusable, ambient skip): only the
    # case that never reached its body is uncovered.
    assert promoted_uncovered_cases(all_cases, all_cases, 8) == []

    # A 16-shard ambient session owes the 8-shard cases instead.
    called = all_cases - {f"{add}[EMUL1p5-8]"}
    assert promoted_uncovered_cases(all_cases, called, 16) == [f"{add}[EMUL1p5-8]"]


@pytest.mark.parametrize("promoted", [False, True])
def test_wrapper_runtime_open_skips_only_when_not_promoted(
    monkeypatch, promoted, tmp_path
):
    """An open runtime must not hide the second shard shape (PR #7120).

    The coverage guard counts any call-phase report as "ran", so the
    wrapper's runtime-open body skip would let a promoted session pass
    while the second shape silently disappears (the parent opened the
    card before a wrapper ran — the conftest sort did not hold). In a
    promoted session that case therefore fails instead of skipping; a
    non-promoted process (the user ran the file on its own after the
    runtime opened) keeps the skip.
    """
    import device_env
    import device_suite

    if not hasattr(torch, "spyre"):
        pytest.skip(
            "TORCH_DEVICE_BACKEND_AUTOLOAD=0: torch.spyre is not registered, "
            "so the runtime-open interplay this test pins cannot exist"
        )
    # A non-ambient case: the ambient-shape body skip comes first and
    # must not intercept the runtime-open path under test.
    monkeypatch.setenv("SENCORES", "8")
    monkeypatch.setattr(device_env, "_promoted_to_emulation", promoted)
    monkeypatch.setattr(torch.spyre, "is_initialized", lambda: True)
    wrapper = device_suite.make_device_suite_test("unused_source_file.py")

    if promoted:
        with pytest.raises(
            pytest.fail.Exception, match="promoted session: wrappers must run"
        ):
            wrapper(mode="EMUL1p5", shards=16, tmp_path=tmp_path)
    else:
        with pytest.raises(pytest.skip.Exception, match="already open"):
            wrapper(mode="EMUL1p5", shards=16, tmp_path=tmp_path)


@pytest.mark.parametrize("promoted", [False, True])
def test_wrapper_unusable_mode_skips_only_when_not_promoted(
    monkeypatch, promoted, tmp_path
):
    """An unusable-mode probe must not hide the second shard shape either.

    Opening the other shard shape needs nothing the ambient one lacks
    (flex never reads SENCORES; the device open is by PCI address), so
    the mode_usable probe failing for the other shape in a promoted
    session is a transient or a gating bug — the same silent loss the
    runtime-open fix covers — and fails instead of skipping. A
    non-promoted process (e.g. a PF-only host: no VFs to open) keeps
    the skip.
    """
    import device_env
    import device_suite

    if not hasattr(torch, "spyre"):
        pytest.skip(
            "TORCH_DEVICE_BACKEND_AUTOLOAD=0: torch.spyre is not registered, "
            "so the runtime-open interplay this test pins cannot exist"
        )
    monkeypatch.setenv("SENCORES", "8")
    monkeypatch.setattr(device_env, "_promoted_to_emulation", promoted)
    monkeypatch.setattr(torch.spyre, "is_initialized", lambda: False)
    monkeypatch.setattr(
        device_suite,
        "mode_usable",
        lambda mode_env, shards: (False, "device probe timed out"),
    )
    wrapper = device_suite.make_device_suite_test("unused_source_file.py")

    if promoted:
        with pytest.raises(
            pytest.fail.Exception,
            match="promoted session: this shape must not silently disappear",
        ):
            wrapper(mode="EMUL1p5", shards=16, tmp_path=tmp_path)
    else:
        with pytest.raises(pytest.skip.Exception, match="needs bound VFs"):
            wrapper(mode="EMUL1p5", shards=16, tmp_path=tmp_path)


@pytest.mark.parametrize(
    ("promoted", "outcomes", "probes", "want"),
    [
        (True, [(False, "busy"), (True, "")], 2, (True, "")),
        (True, [(False, "busy"), (False, "still busy")], 2, (False, "still busy")),
        (True, [(True, "")], 1, (True, "")),
        (
            True,
            [(False, "device probe timed out")],
            1,
            (False, "device probe timed out"),
        ),
        (False, [(False, "busy")], 1, (False, "busy")),
    ],
)
def test_mode_usable_retries_only_a_promoted_session(
    monkeypatch, promoted, outcomes, probes, want
):
    """A failed probe is retried once, in a promoted session, unless a timeout."""
    import device_env

    monkeypatch.setattr(device_env, "_probe_cache", {})
    monkeypatch.setattr(device_env, "_PROBE_RETRY_PAUSE_SECONDS", 0)
    monkeypatch.setattr(device_env, "_promoted_to_emulation", promoted)
    pending = list(outcomes)
    calls = []

    def _probe(mode_env, shards):
        calls.append(shards)
        return pending.pop(0)

    monkeypatch.setattr(device_env, "_run_probe", _probe)
    mode_env = {"FLEX_DEVICE": "EMUL1p5"}
    assert device_env.mode_usable(mode_env, 8) == want
    assert len(calls) == probes
    assert device_env.mode_usable(mode_env, 8) == want
    assert len(calls) == probes


@pytest.mark.parametrize("promoted", [False, True])
def test_collection_finish_sorts_wrappers_first_only_when_promoted(
    monkeypatch, promoted, request
):
    """The wrapper-first ordering must survive collection-time reordering.

    Ordering plugins (--ff, --nf) reorder tests in their own
    pytest_collection_modifyitems implementations, which run after (and
    would undo) a sort done there — so the promoted session sorts in
    pytest_collection_finish instead, on session.items, after every
    modifyitems implementation has run. Pinned here with stub items
    (the file's own collection order already puts the wrapper first, so
    a real collection cannot show the sort working).
    """
    # Not `import conftest`: pytest removes sys.modules["conftest"] before
    # loading each non-package conftest, so the name resolves to whichever
    # conftest was imported last — this directory's only while nothing
    # else has loaded one. The plugin manager holds the module under its
    # own path key, which is this exact file.
    sharding_conftest = request.config.pluginmanager.get_plugin(
        str(Path(__file__).with_name("conftest.py"))
    )
    import device_env

    class _Item:
        def __init__(self, nodeid, wrapper):
            self.nodeid = nodeid
            self.keywords = (
                {"sharding_device_suite"} if wrapper else {"sharding_device"}
            )

    class _Session:
        pass

    # The order the reordering plugins might leave behind: a device test
    # collected before the wrapper.
    device = _Item("a_device_test", wrapper=False)
    wrapper = _Item("a_wrapper_case", wrapper=True)
    session = _Session()
    session.items = [device, wrapper]
    monkeypatch.setattr(device_env, "_promoted_to_emulation", promoted)

    sharding_conftest.pytest_collection_finish(session)

    if promoted:
        assert session.items == [wrapper, device]
    else:
        assert session.items == [device, wrapper]


@pytest.mark.parametrize(
    "early",
    [
        "shouldfail",
        "shouldstop",
        "interrupted",
    ],
)
def test_sessionfinish_returns_before_the_verdict_on_early_stop(
    monkeypatch, request, early
):
    """An early-stopped session is not judged at all (PR #7120).

    A Ctrl-C during the first owed child of a promoted run leaves no
    call-phase report, so the base coverage verdict would look like
    "nothing executed": it would run the lazy vf_capable probe (up to
    180 s, possibly against the card the run was interrupted over) and
    could fail the session — turning pytest's interrupted exit code
    into TESTS_FAILED. The hook therefore returns before the verdict,
    whatever the promoted state.
    """
    import types

    sharding_conftest = request.config.pluginmanager.get_plugin(
        str(Path(__file__).with_name("conftest.py"))
    )

    def _must_not_run(**kwargs):
        raise AssertionError("device_coverage_verdict must not run on early stop")

    monkeypatch.setattr(sharding_conftest, "device_coverage_verdict", _must_not_run)

    session = types.SimpleNamespace(
        config=types.SimpleNamespace(
            option=types.SimpleNamespace(collectonly=False),
            pluginmanager=None,
        ),
        shouldfail=None,
        shouldstop=None,
    )
    exitstatus = pytest.ExitCode.TESTS_FAILED
    if early == "shouldfail":
        session.shouldfail = "1 failure"
    elif early == "shouldstop":
        session.shouldstop = "interrupted"
    else:
        exitstatus = pytest.ExitCode.INTERRUPTED

    # Returns (no verdict, no banner, no exit-status rewrite); a raise or
    # an exitstatus assignment would fail the test.
    sharding_conftest.pytest_sessionfinish(session, exitstatus)
    assert not hasattr(session, "exitstatus")


def test_sessionfinish_reaches_the_verdict_without_an_early_stop(monkeypatch, request):
    """The early return is conditional: a normal session is judged."""
    import types

    sharding_conftest = request.config.pluginmanager.get_plugin(
        str(Path(__file__).with_name("conftest.py"))
    )
    calls = []

    def _record(**kwargs):
        calls.append(kwargs)
        return "pass", None

    monkeypatch.setattr(sharding_conftest, "device_coverage_verdict", _record)

    session = types.SimpleNamespace(
        config=types.SimpleNamespace(
            option=types.SimpleNamespace(collectonly=False),
            pluginmanager=None,
        ),
        shouldfail=None,
        shouldstop=None,
    )
    sharding_conftest.pytest_sessionfinish(session, pytest.ExitCode.OK)
    assert calls


def test_session_is_sharding_only():
    """The scoping gate for the VF -> emulation promotion (see conftest).

    Pure function of the session's path arguments and the invocation
    directory: the rewrite must apply only when nothing outside
    tests/sharding is collected. The repo layout is fixed, so real paths
    are used, resolved against a fake invocation directory.
    """
    from device_suite import session_is_sharding_only

    repo = Path(__file__).resolve().parents[2]
    sharding = repo / "tests" / "sharding"

    # A bare pytest (no args) collects from the invocation directory: inside
    # promotes, the repo root does not.
    assert session_is_sharding_only([], sharding) is True
    assert session_is_sharding_only([], repo) is False

    # Paths and node ids inside the directory.
    assert session_is_sharding_only(["tests/sharding"], repo) is True
    assert (
        session_is_sharding_only(["tests/sharding/test_sharded_add.py"], repo) is True
    )
    assert (
        session_is_sharding_only(
            ["tests/sharding/test_sharded_add.py::test_eager_add_on_sharded_inputs"],
            repo,
        )
        is True
    )
    assert (
        session_is_sharding_only([str(sharding / "test_sharding_spec.py")], repo)
        is True
    )

    # Relative to a different invocation directory (cd tests && pytest sharding).
    assert session_is_sharding_only(["sharding"], repo / "tests") is True

    # Anything outside, alone or mixed with an inside path.
    assert session_is_sharding_only(["tests"], repo) is False
    assert session_is_sharding_only(["tests/test_allocator_e2e.py"], repo) is False
    assert (
        session_is_sharding_only(
            ["tests/sharding/test_sharded_add.py", "tests/test_allocator_e2e.py"], repo
        )
        is False
    )
    assert session_is_sharding_only([".."], sharding) is False


def test_coverage_guard_never_probes_when_the_verdict_cannot_use_it():
    """The vf-capability probe opens the card in a subprocess; it must not
    run on a session whose verdict ignores it (review finding on #6206:
    --collect-only paid ~12 s for a probe whose answer was discarded, and
    a completed run probed while the parent still held the card)."""
    from device_suite import device_coverage_verdict

    def boom() -> bool:
        raise AssertionError("the probe must not run on this verdict path")

    # --collect-only.
    assert device_coverage_verdict(36, 0, 2, 0, boom, False, True)[0] == "pass"
    # The session executed its device tests (or wrappers).
    assert device_coverage_verdict(36, 5, 2, 1, boom, False, False)[0] == "pass"
    assert device_coverage_verdict(0, 0, 2, 2, boom, False, False)[0] == "pass"
    # Nothing guard-marked was selected at all.
    assert device_coverage_verdict(0, 0, 0, 0, boom, False, False)[0] == "pass"
    # The runtime is open: the wrapper skipped by design, no probe needed.
    assert device_coverage_verdict(36, 0, 2, 0, boom, True, False)[0] == "warn"

    # On the one path that needs it, the callable is consulted.
    calls = []

    def counting() -> bool:
        calls.append(1)
        return True

    assert device_coverage_verdict(36, 0, 2, 0, counting, False, False)[0] == "fail"
    assert calls == [1]
