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

import dataclasses
from fractions import Fraction
from functools import partial
import logging
import math
import random
from types import SimpleNamespace
from unittest import mock

import pytest
import sympy
from torch._inductor.dependencies import MemoryDep

import torch_spyre._inductor.core_mapping as core_mapping_module
import torch_spyre._inductor.kernel_provenance as kernel_provenance_module
import torch_spyre._inductor.pass_utils as pass_utils_module
import torch_spyre._inductor.spyre_kernel as spyre_kernel_module
from torch_spyre._C import DataFormats, ElementArrangement
from torch_spyre._inductor.codegen.opspec_utils import per_core_extent
from torch_spyre._inductor.codegen.superdsc import compile_op_spec, parse_op_spec
from torch_spyre._inductor.constants import (
    ABSMAX_OP,
    BATCH_MATMUL_FP8_OP,
    BATCH_MATMUL_OP,
    CONV2D_FWD_OP,
    KEEP_BY_INDEX_OP,
    K_FAST_REDUCTION_OPS,
)
from torch_spyre._inductor.core_mapping import (
    aligned_split_keeps_blocks,
    aligned_split_segment_count,
    core_mappings_equal,
    core_to_slice_mapping,
    derive_core_mapping,
    derive_partition_mapping,
    derive_operation_mapping,
    finalize_tensor_work_divisions,
    matmul_reduction_dim,
    select_unique_partition_division,
    transfer_edges,
)
from torch_spyre._inductor.op_spec import (
    OpSpec,
    TensorArg,
    LX_RELAYOUT_INFO_KEY,
)
from torch_spyre._inductor.optimizer.work_division import (
    Axis,
    AssignedCoreDivision,
    CoreDivision,
)
from torch_spyre._inductor.pass_utils import PerCoreView, per_core_views_equal
from torch_spyre._inductor.spyre_kernel import simplify_op_spec
from torch_spyre._inductor.views import (
    align_tensors,
)


@pytest.mark.parametrize(
    "dtype",
    [
        DataFormats.SEN169_FP16,
        DataFormats.IEEE_FP32,
        DataFormats.SEN143_FP8,
        DataFormats.SENINT4,
        DataFormats.BFLOAT16,
    ],
)
def test_partition_lx_size_uses_device_storage_geometry(dtype):
    eps = dtype.elems_per_stick()
    size = [8, 4, eps]
    # Either split stores 16 complete sticks locally; whole-tensor row gaps
    # do not occupy LX. The native size helper also accounts for packed dtypes.
    expected = core_mapping_module.get_device_size_in_bytes([16, eps], dtype)
    assert core_mapping_module.partition_lx_size_bytes(size, dtype, {1: 2}) == expected
    assert core_mapping_module.partition_lx_size_bytes(size, dtype, {0: 2}) == expected


@pytest.mark.parametrize(
    "size,splits,expected",
    [
        ([4, 512, 2, 8, 64], {1: 16, 2: 2}, 131072),
        ([4, 512, 2, 8, 64], {1: 32}, 131072),
        ([8, 1, 2, 128, 64], {0: 8, 2: 2, 3: 2}, 8192),
        ([8, 1, 2, 128, 64], {2: 2}, 131072),
    ],
)
def test_partition_lx_size_matches_codegen(size, splits, expected):
    # BMM producer/consumer and K-page broadcast: use the same per-core
    # extents that codegen supplies, not the full-tensor address span.
    coords = list(sympy.symbols(f"dim_0:{len(size) - 1}")) + [sympy.S.Zero]
    arg = TensorArg(True, 0, DataFormats.SEN169_FP16, size, coords, {"lx": 0})
    local, _ = per_core_extent(arg, {coords[axis]: n for axis, n in splits.items()})
    assert (
        core_mapping_module.partition_lx_size_bytes(size, arg.device_dtype, splits)
        == (core_mapping_module.get_device_size_in_bytes(local, arg.device_dtype))
        == expected
    )


@pytest.mark.parametrize(
    "size,splits",
    [
        ([8, 4, 64], {1: 3}),
        ([8, 4, 32], {}),
        ([8, 4, 64], {2: 2}),
        ([8, 0, 64], {}),
    ],
)
def test_partition_lx_size_rejects_unsupported_storage(size, splits):
    with pytest.raises(ValueError):
        core_mapping_module.partition_lx_size_bytes(
            size, DataFormats.SEN169_FP16, splits
        )


_CORE_ID = sympy.Symbol("core_id")
_FUSED = sympy.Symbol("fused")

# Literal defaults only: each case supplies its coordinates, strides and owners.
_view_prep = partial(
    pass_utils_module._ViewPrep,
    elems_per_stick=64,
    stick_host_stride=None,
    num_stick_dim=None,
    num_stick=0,
    num_stick_stride=0,
    k_fast_indexed=None,
)


def _division(splits):
    """``splits`` as a :class:`CoreDivision` over stand-in axes."""
    return CoreDivision.over(
        (Axis(symbol, sympy.Integer(splits[symbol])) for symbol in splits), splits
    )


def _coordinates(splits, num_cores, **kwargs):
    dims = sympy.symbols(f"dim_0:{len(splits)}")
    mapping = core_to_slice_mapping(dims, splits, num_cores, **kwargs)
    return _mapping_coordinates(mapping, dims, num_cores)


def test_default_mapping_preserves_existing_core_order():
    one_grid = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]
    assert _coordinates((2, 3), 12) == one_grid * 2


@pytest.mark.parametrize("slot", [sympy.Rational(1, 2), sympy.Symbol("unresolved")])
def test_owner_slots_must_be_concrete_integers(slot):
    dim = sympy.Symbol("dim")
    division = AssignedCoreDivision.create({dim: 2}, {dim: slot}, num_cores=2)
    with pytest.raises(ValueError, match="non-integral"):
        division.to_core_slices(2)
    assert not core_mappings_equal({dim: slot}, {dim: slot}, 2)
    with pytest.raises(ValueError, match=f"non-integral owner slot {slot} on core 0"):
        core_mapping_module.owner_slots({dim: slot}, {dim: 2}, 2)
    view = PerCoreView(((0, 2),), ((0, slot),), num_cores=2)
    from torch_spyre._inductor.scratchpad.lx_relayout import _core_slices

    with pytest.raises(ValueError, match="non-integral"):
        _core_slices(view, 2)


def _pairwise_transfer_edges(source_splits, destination_splits, source, destination):
    """One core pair at a time: slot ``a`` of ``n`` covers ``[a/n, (a+1)/n)``."""

    def interval(slice_, splits, dim):
        slot, split = slice_.get(dim, 0), splits.get(dim, 1)
        return Fraction(slot, split), Fraction(slot + 1, split)

    dims = source_splits.keys() | destination_splits.keys()
    edges = set()
    for s_core, s_slice in source.items():
        for d_core, d_slice in destination.items():
            if all(
                max(lo_s, lo_d) < min(hi_s, hi_d)
                for dim in dims
                for (lo_s, hi_s), (lo_d, hi_d) in [
                    (
                        interval(s_slice, source_splits, dim),
                        interval(d_slice, destination_splits, dim),
                    )
                ]
            ):
                edges.add((s_core, d_core))
    return edges


def _random_owner_map(rng, splits, all_dims, num_cores):
    owners = {}
    for core in range(num_cores):
        # A row may omit any dimension (slot 0), split or not.
        row = {dim: rng.randrange(splits.get(dim, 1)) for dim in all_dims}
        owners[core] = {dim: v for dim, v in row.items() if rng.random() < 0.8}
    return owners


def test_transfer_edges_matches_pairwise_reference():
    rng = random.Random(6632)
    names = ("a", "b", "c")
    for _ in range(2000):
        all_dims = names[: rng.randint(0, 3)]
        # Either side may leave a dimension out of its splits.
        source_splits = {d: rng.randint(1, 6) for d in all_dims if rng.random() < 0.8}
        destination_splits = {
            d: rng.randint(1, 6) for d in all_dims if rng.random() < 0.8
        }
        source = _random_owner_map(rng, source_splits, all_dims, rng.randint(0, 9))
        destination = _random_owner_map(
            rng, destination_splits, all_dims, rng.randint(0, 9)
        )
        # Completed-reduction copies read from only some source cores.
        source = {c: row for c, row in source.items() if rng.random() < 0.7}
        assert transfer_edges(
            source_splits, destination_splits, source, destination
        ) == _pairwise_transfer_edges(
            source_splits, destination_splits, source, destination
        ), (source_splits, destination_splits, source, destination)


def test_owner_evaluation_reuse_keeps_domain_and_range_checks():
    dim = sympy.Symbol("dim")
    direct = {dim: _CORE_ID}
    wrapped = {dim: sympy.Mod(_CORE_ID, 4)}
    evaluate = core_mapping_module._owner_at_core
    evaluate.cache_clear()
    # core_mappings_equal answers from _owner_values when an earlier test has
    # already compared these formulas, and then evaluates nothing to reuse.
    core_mapping_module._owner_values.cache_clear()
    assert core_mappings_equal(direct, wrapped, 4)
    misses = evaluate.cache_info().misses
    assert core_mapping_module.owner_slots(direct, {dim: 4}, 4) == tuple(
        {dim: core} for core in range(4)
    )
    assert evaluate.cache_info().misses == misses
    # Reusing earlier points must not hide a difference on a larger domain.
    assert not core_mappings_equal(direct, wrapped, 8)
    with pytest.raises(ValueError, match="outside split 2 on core 2"):
        core_mapping_module.owner_slots(direct, {dim: 2}, 4)
    with pytest.raises(ValueError, match="owner slot -1 outside split 2 on core 0"):
        core_mapping_module.owner_slots({dim: sympy.S.NegativeOne}, {dim: 2}, 4)
    assert not core_mappings_equal(direct, direct, 0)
    evaluate.cache_clear()


def test_kernel_rejects_lx_allocation_without_physical_ownership():
    """The fault is a placement rejection: preparation demotes and retries."""

    kernel = spyre_kernel_module.SpyreKernel.__new__(spyre_kernel_module.SpyreKernel)
    kernel.current_node = SimpleNamespace(node=object())
    tensor = SimpleNamespace(layout=SimpleNamespace(allocation={"lx": 0}, lx_view=None))
    with (
        mock.patch.object(spyre_kernel_module, "iteration_space", return_value={}),
        pytest.raises(ValueError, match="missing_view has no physical ownership"),
    ):
        kernel.create_tensor_arg(False, "missing_view", tensor)


@pytest.mark.parametrize("contiguous_dim", [0, 1, 2])
def test_selected_dim_varies_first(contiguous_dim):
    splits = (2, 3, 4)
    coordinates = _coordinates(
        splits,
        math.prod(splits),
        contiguous_dim=contiguous_dim,
    )
    assert [
        coordinate[contiguous_dim]
        for coordinate in coordinates[: splits[contiguous_dim]]
    ] == list(range(splits[contiguous_dim]))
    assert all(
        coordinate[dim] == 0
        for coordinate in coordinates[: splits[contiguous_dim]]
        for dim in range(len(splits))
        if dim != contiguous_dim
    )


def _mapping_coordinates(mapping, dims, num_cores):
    core_id = sympy.Symbol("core_id")
    return [
        tuple(int(mapping[dim].xreplace({core_id: core})) for dim in dims)
        for core in range(num_cores)
    ]


def test_late_mapping_derives_contiguous_gather_groups():
    h, lq = sympy.symbols("h lq")
    mapping = derive_core_mapping(
        (h, lq),
        (4, 8),
        32,
        grouped_splits={h: 4},
    )
    coordinates = _mapping_coordinates(mapping, (h, lq), 32)
    assert coordinates == [(core // 8, core % 8) for core in range(32)]


def test_late_mapping_preserves_selected_contiguous_dimension():
    batch, output, reduction = sympy.symbols("batch output reduction")
    mapping = derive_core_mapping(
        (batch, output, reduction),
        (2, 4, 4),
        32,
        contiguous_dim=reduction,
    )
    coordinates = _mapping_coordinates(mapping, (batch, output, reduction), 32)
    assert [coordinate[2] for coordinate in coordinates[:4]] == [0, 1, 2, 3]
    assert all(coordinate[:2] == (0, 0) for coordinate in coordinates[:4])


def test_late_mapping_derives_contiguous_broadcast_groups():
    h, query = sympy.symbols("h query")
    mapping = derive_core_mapping(
        (query, h),
        (16, 2),
        32,
        grouped_splits={h: 2},
    )
    coordinates = _mapping_coordinates(mapping, (query, h), 32)
    assert coordinates == [(core % 16, core // 16) for core in range(32)]


def test_ambiguous_canonical_owner_orders_are_rejected():
    first, second = sympy.symbols("first second")
    reasons = []
    assert (
        select_unique_partition_division(
            (first, second),
            {first: 2, second: 2},
            4,
            lambda _: True,
            rejection_reasons=reasons,
        )
        is None
    )
    assert reasons == ["ambiguous ownership: multiple canonical maps matched"]


def test_late_partition_mapping_repeats_contiguous_owners():
    head = sympy.Symbol("head")
    mapping = derive_partition_mapping((head,), (4,), 32)
    assert _mapping_coordinates(mapping, (head,), 32) == [
        (core // 8,) for core in range(32)
    ]


@pytest.mark.parametrize(
    ("split", "bases", "keeps_blocks"),
    [
        # d0 < 6 cut into its repeat period (2, innermost) and count (3).
        (1, (2, 3), True),
        (3, (2, 3), True),
        (6, (2, 3), True),
        # gcd(2, 3) leaves the count whole and splits the period: core 0
        # would own rows {0, 2, 4}.
        (2, (2, 3), False),
        # A partial split of the outermost segment keeps blocks.
        (2, (2, 4), True),
        (4, (4, 3), False),
        (6, (4, 3), True),
        # Nothing absorbs a factor of 5.
        (5, (2, 3), False),
    ],
)
def test_aligned_split_keeps_blocks(split, bases, keeps_blocks):
    assert aligned_split_keeps_blocks(split, bases) is keeps_blocks


@pytest.mark.parametrize(
    ("split", "bases", "segments"),
    [
        (1, (4, 2), 0),
        # The outermost segment takes the split first.
        (2, (4, 2), 1),
        # What it cannot take passes inward, onto a second segment.
        (4, (4, 2), 2),
        (8, (4, 2), 2),
        (4, (4, 4), 1),
        (16, (4, 4), 2),
        (8, (8,), 1),
    ],
)
def test_aligned_split_segment_count(split, bases, segments):
    assert aligned_split_segment_count(split, bases) == segments


@pytest.mark.parametrize(
    ("extent", "split", "device_size", "accepted", "owner"),
    [
        # A 98-wide axis must not lose f = 98 to floating-point rounding.
        (784, 16, (8, 98), ((0, 8), (1, 2)), lambda c: (c // 2, c % 2)),
        # The fused budget counts states: 1020 + 4 fits, 1024 + 4 does not.
        (1020, 4, (4, 255), ((0, 4),), lambda c: (c,)),
        (1024, 4, (4, 256), None, None),
    ],
)
def test_fused_decomposition_is_exact_and_bounded(
    extent, split, device_size, accepted, owner
):
    division = AssignedCoreDivision.create(
        {_FUSED: split}, {_FUSED: _CORE_ID}, num_cores=split
    )
    reasons = []
    result = core_mapping_module.decompose_fused_split_view(
        _FUSED,
        split,
        _CORE_ID,
        division,
        {_FUSED: extent},
        device_size,
        (sympy.floor(_FUSED / device_size[1]), sympy.Mod(_FUSED, device_size[1])),
        split,
        rejection_reasons=reasons,
    )
    if accepted is None:
        assert result is None
        assert reasons == [
            f"proof limit: fused decomposition needs {extent + split} states; "
            "limit is 1024"
        ]
        return
    assert result is not None and result[0] == accepted
    assert [
        tuple(int(slot.xreplace({_CORE_ID: c})) for _, slot in result[1])
        for c in range(split)
    ] == [owner(c) for c in range(split)]


@pytest.mark.parametrize(
    ("coords", "extent", "split", "sizes"),
    [
        ((_FUSED, _FUSED), 4, 2, (4, 4)),
        ((3 - _FUSED,), 4, 2, (4,)),
        ((sympy.floor((_FUSED + 1) / 4),), 6, 2, (2,)),
        ((2 * _FUSED,), 4, 2, (8,)),
        ((sympy.Mod(_FUSED + 6, 8),), 4, 2, (8,)),
        ((sympy.floor(_FUSED / 98), sympy.Mod(_FUSED, 98)), 196, 2, (2, 98)),
    ],
)
def test_index_regions_match_exact_points(coords, extent, split, sizes):
    coordinates = tuple(
        c.xreplace({_FUSED: core_mapping_module._LOOP_POINT}) for c in coords
    )
    bounds, full = [], True
    width = extent // split
    for part in range(split):
        points = {
            tuple(c.xreplace({_FUSED: p}) for c in coords)
            for p in range(part * width, (part + 1) * width)
        }
        region = tuple(zip(map(min, zip(*points)), map(max, zip(*points))))
        bounds.append(region)
        full &= len(points) == width == math.prod(hi - lo + 1 for lo, hi in region)
    for rectangles in (False, True):
        if rectangles and not full:
            with pytest.raises(ValueError):
                core_mapping_module._loop_regions(
                    extent, coordinates, sizes, split, True
                )
        else:
            assert core_mapping_module._loop_regions(
                extent, coordinates, sizes, split, rectangles
            ) == tuple(bounds)


def test_late_mapping_keeps_shared_destination_after_one_consumer_factors():
    h, query, inner = sympy.symbols("h query inner")
    original = derive_core_mapping(
        (h, query),
        (4, 8),
        32,
        grouped_splits={h: 4},
    )
    factored = derive_core_mapping(
        (h, inner, query),
        (4, 2, 4),
        32,
        grouped_splits={h: 4},
    )
    assert core_mappings_equal({h: original[h]}, {h: factored[h]}, 32)


def test_group_topology_does_not_follow_final_loop_reordering():
    head, kv, query = sympy.symbols("head kv query")
    grouped_splits = {head: 2, kv: 2}
    original = derive_core_mapping(
        (head, kv, query),
        (2, 2, 8),
        32,
        grouped_splits=grouped_splits,
    )
    reordered = derive_core_mapping(
        (query, kv, head),
        (8, 2, 2),
        32,
        grouped_splits=grouped_splits,
    )
    assert _mapping_coordinates(original, (head, kv), 32) == _mapping_coordinates(
        reordered, (head, kv), 32
    )


def test_owner_maps_compare_physical_owners_not_sympy_spelling():
    """Equivalent spellings compare equal; unsplit dimensions describe nothing."""

    head, local = sympy.symbols("head local")
    same = _CORE_ID - 4 * sympy.floor(_CORE_ID / 4)
    reordered = sympy.floor(_CORE_ID / 2)
    left = AssignedCoreDivision.create(
        {head: 4, local: 1}, {head: sympy.Mod(_CORE_ID, 4), local: sympy.S.Zero}
    )
    equivalent = AssignedCoreDivision.create({head: 4}, {head: same}, num_cores=4)

    assert left.physical_core_count == 4
    assert left != equivalent and left.same_ownership(equivalent)
    assert not left.same_ownership(
        AssignedCoreDivision.create({head: 4}, {head: reordered}, num_cores=4)
    )

    view = PerCoreView(((0, 4),), ((0, sympy.Mod(_CORE_ID, 4)),), num_cores=8)
    equivalent_view = PerCoreView(
        ((0, 4), (1, 1)), ((0, same), (1, sympy.S.Zero)), num_cores=8
    )
    assert view != equivalent_view and view.same_partition(equivalent_view)
    assert per_core_views_equal(view, equivalent_view)
    assert per_core_views_equal(None, None)
    assert not view.same_partition(
        PerCoreView(((0, 4),), ((0, reordered),), num_cores=8)
    )
    # A physical core count left implicit is the product of the splits.
    implicit = PerCoreView(((0, 4),), ((0, sympy.Mod(_CORE_ID, 4)),))
    assert implicit.same_partition(dataclasses.replace(implicit, num_cores=4))


def test_late_mapping_rejects_geometry_that_does_not_fill_groups():
    h, query = sympy.symbols("h query")
    with pytest.raises(ValueError, match="does not match operation split"):
        derive_core_mapping(
            (h, query),
            (4, 8),
            32,
            grouped_splits={h: 2},
        )


def test_shared_lx_buffer_keeps_owners_across_different_operation_dims():
    producer_extra, producer_shared = sympy.symbols("producer_extra producer_shared")
    consumer_shared, consumer_extra = sympy.symbols("consumer_shared consumer_extra")
    core_id = sympy.Symbol("core_id")
    # The shared tensor owns contiguous two-core groups. That one physical
    # order remains valid when producer and consumer spell their loops in a
    # different order.
    owners = sympy.floor(core_id / 2)
    producer_division = finalize_tensor_work_divisions(
        {producer_extra: (8, 2), producer_shared: (8, 2)},
        [
            AssignedCoreDivision.create(
                {producer_shared: 2},
                {producer_shared: owners},
                num_cores=4,
            )
        ],
    )[0]
    consumer_division = finalize_tensor_work_divisions(
        {consumer_shared: (8, 2), consumer_extra: (8, 2)},
        [
            AssignedCoreDivision.create(
                {consumer_shared: 2},
                {consumer_shared: owners},
                num_cores=4,
            )
        ],
    )[0]
    assert producer_division is not None
    assert consumer_division is not None

    producer = derive_operation_mapping(
        {producer_extra: (8, 2), producer_shared: (8, 2)},
        [producer_division],
    )
    consumer = derive_operation_mapping(
        {consumer_shared: (8, 2), consumer_extra: (8, 2)},
        [consumer_division],
    )

    assert core_mappings_equal(
        {producer_shared: producer[producer_shared]},
        {producer_shared: consumer[consumer_shared]},
        4,
    )


def test_operation_mapping_preserves_a_satisfying_default_map():
    batch, head = sympy.symbols("batch head")
    core_id = sympy.Symbol("core_id")
    iteration_space = {batch: (8, 2), head: (16, 4)}
    default = derive_core_mapping((batch, head), (2, 4), 8)
    division = AssignedCoreDivision.create(
        {head: 4},
        {head: sympy.Mod(sympy.floor(core_id / 2), 4)},
        num_cores=8,
    )

    assert derive_operation_mapping(iteration_space, [division]) == default


def test_operation_mapping_rejects_conflicting_lx_tensor_owners():
    shared, extra = sympy.symbols("shared extra")
    core_id = sympy.Symbol("core_id")
    divisions = [
        AssignedCoreDivision.create(
            {shared: 2},
            {shared: sympy.Mod(core_id, 2)},
            num_cores=4,
        ),
        AssignedCoreDivision.create(
            {shared: 2},
            {shared: sympy.floor(core_id / 2)},
            num_cores=4,
        ),
    ]

    with pytest.raises(ValueError, match="disagree on core ownership"):
        derive_operation_mapping(
            {shared: (8, 2), extra: (8, 2)},
            divisions,
        )


def test_scalar_op_has_a_complete_empty_mapping():
    op_spec = OpSpec("identity", False, {}, [], {})
    simplify_op_spec(op_spec)
    assert op_spec.core_id_to_work_slice == {}


def test_alignment_preview_is_repeatable_and_does_not_consume_repeat_info():
    dim = sympy.Symbol("dim")
    repeat_info = {
        dim: {
            "modulus": sympy.Integer(2),
            "node": sympy.Mod(dim, 2),
            "kind": "mod",
        }
    }
    original = {symbol: dict(info) for symbol, info in repeat_info.items()}
    args = (
        {dim: (sympy.Integer(4), 2)},
        [
            {
                "elems_per_stick": 64,
                "size": [2, 64],
                "coordinates": [sympy.floor(dim / 2), dim],
            }
        ],
    )

    preview = align_tensors(*args, repeat_info=repeat_info)
    codegen = align_tensors(*args, repeat_info=repeat_info)

    assert repeat_info == original
    assert preview == codegen


def _lx_op_spec(op, iteration_space, tensors, divisions, *, certified=False):
    """An operation on LX-resident operands, before alignment.

    ``certified`` marks it as a planner-certified relayout identity.
    """

    args = [
        TensorArg(
            index + 1 < len(tensors),
            index,
            DataFormats.SEN169_FP16,
            list(tensor["size"]),
            list(tensor["coordinates"]),
            {"lx": 0},
            work_division=division,
        )
        for index, (tensor, division) in enumerate(zip(tensors, divisions))
    ]
    op_info = {LX_RELAYOUT_INFO_KEY: True} if certified else {}
    return OpSpec(op, False, dict(iteration_space), args, op_info)


def test_relayouts_are_finished_on_the_operation_split_space():
    """Ownership is settled on the operation's committed split space.

    An ordinary operation keeps its owners; a certified relayout keeps the
    destination's owners, also across core domains; coinciding divisions,
    domains that do not divide the execution domain and splits beyond the
    aligned extent are rejected.
    """

    head = sympy.Symbol("head")
    space = {head: (sympy.Integer(2), 2)}
    tensor = {"size": [2, 64], "coordinates": [head, sympy.S.Zero]}

    def division(split, slot, num_cores):
        return AssignedCoreDivision.create(
            {head: split}, {head: slot}, num_cores=num_cores
        )

    source = division(2, sympy.Mod(_CORE_ID, 2), 2)
    wide = division(2, sympy.floor(_CORE_ID / 16), 32)

    ordinary = _lx_op_spec("add", space, [tensor, tensor], (source, source))
    simplify_op_spec(ordinary)
    assert core_mappings_equal(
        {head: ordinary.core_id_to_work_slice[head]}, source.core_id_to_work_slice, 2
    )

    def finish(source, destination):
        op_spec = _lx_op_spec(
            "identity", space, [tensor, tensor], (source, destination), certified=True
        )
        simplify_op_spec(op_spec)
        return op_spec

    relayout = finish(source, wide)
    assert set(relayout.core_id_to_work_slice) == set(relayout.iteration_space)
    assert core_mappings_equal(
        relayout.core_id_to_work_slice, wide.core_id_to_work_slice, 32
    )
    with pytest.raises(ValueError, match="ownership collapsed"):
        finish(source, division(2, _CORE_ID - 2 * sympy.floor(_CORE_ID / 2), 2))
    with pytest.raises(ValueError, match="core domains must divide"):
        finish(division(3, sympy.Mod(_CORE_ID, 3), 3), wide)
    with pytest.raises(ValueError, match="split exceeds its aligned extent"):
        finish(source, division(4, sympy.Mod(_CORE_ID, 4), 32))


@pytest.mark.parametrize(
    "destination_slices,destination_cores,completed",
    [
        (4, 8, True),
        (2, 2, True),
        (4, 16, True),
        (1, 8, True),
        (2, 4, True),
        (2, 4, False),
    ],
    ids=[
        "equal-replicated",
        "contraction",
        "expansion",
        "whole-result",
        "contraction-replicated",
        "ordinary-contraction-replicated",
    ],
)
def test_relayout_schedule_keeps_the_physical_destination_domain(
    destination_slices, destination_cores, completed
):
    """Source-only scheduling cores repeat the destination domain, not its owners.

    A destination with two cores per slice must retain slices on the higher cores.
    """
    dim = sympy.Symbol("dim")
    tensor = {
        "size": [4, 64],
        "coordinates": [sympy.floor(dim / 64), sympy.Mod(dim, 64)],
    }
    source = AssignedCoreDivision.create(
        {dim: 4}, {dim: sympy.floor(_CORE_ID / 2)}, num_cores=8
    )
    destination_slot = sympy.floor(_CORE_ID / (destination_cores // destination_slices))
    destination = AssignedCoreDivision.create(
        {dim: destination_slices},
        {dim: destination_slot},
        num_cores=destination_cores,
    )
    op_spec = _lx_op_spec(
        "identity",
        {dim: (sympy.Integer(256), destination_slices)},
        [tensor, tensor],
        (source, destination),
        certified=True,
    )
    op_spec.args[-1].allocation = {"lx": 128}
    if completed:
        op_spec.completed_producer_cores = (1, 3, 5, 7)
        op_spec.completed_reduction_positions = (0, 1) * 4
    simplify_op_spec(op_spec)
    sdsc, _ = parse_op_spec(op_spec)
    (label,) = sdsc.work_slices
    execution_cores = max(8, destination_cores)
    assert [
        int(sdsc.core_id_to_work_slice[label].xreplace({_CORE_ID: core}))
        for core in range(execution_cores)
    ] == [
        core % destination_cores // (destination_cores // destination_slices)
        for core in range(execution_cores)
    ]
    emitted, *_ = compile_op_spec(0, op_spec, [])
    (root,) = emitted.values()
    (body,) = root["dscs_"][0].values()
    if completed:
        assert body["coreIdsUsed_"] == [1, 3, 5, 7]
    (output,) = [
        node
        for node in body["scheduleTree_"]
        if node.get("nodeType_") == "allocate" and node["ldsIdx_"] == 1
    ]
    assert set(output["coordinates_"]["coreIdToWkSlice_"]) == {
        str(core) for core in range(destination_cores)
    }


def _bmm_op_spec(op: str) -> OpSpec:
    mb, out, reduction = sympy.symbols("mb out reduction")
    args = [
        TensorArg(
            True,
            0,
            DataFormats.SEN169_FP16,
            [512, 64, 1, 64],
            [
                mb,
                sympy.floor(reduction / 64),
                sympy.Integer(0),
                sympy.Mod(reduction, 64),
            ],
            {"hbm": 0},
        ),
        TensorArg(
            True,
            1,
            DataFormats.SEN169_FP16,
            [200, 4096, 64],
            [sympy.floor(out / 64), reduction, sympy.Mod(out, 64)],
            {"hbm": 0x400000000},
        ),
        TensorArg(
            False,
            2,
            DataFormats.SEN169_FP16,
            [512, 200, 1, 64],
            [
                mb,
                sympy.floor(out / 64),
                sympy.Integer(0),
                sympy.Mod(out, 64),
            ],
            {"hbm": 0x800000000},
        ),
    ]
    return OpSpec(
        op,
        True,
        {mb: (512, 2), out: (12800, 4), reduction: (4096, 4)},
        args,
        {},
    )


@pytest.mark.parametrize("op", [BATCH_MATMUL_OP, BATCH_MATMUL_FP8_OP])
@pytest.mark.parametrize("dim_splits", [(2, 4, 4), (1, 1, 4)])
def test_planner_and_sdsc_use_the_same_mapping(monkeypatch, op, dim_splits):
    class FakeReduction:
        def __init__(self, reduction_type):
            self.reduction_type = reduction_type

    class FakeComputedBuffer:
        def __init__(self, reduction_type):
            self.data = FakeReduction(reduction_type)

    monkeypatch.setattr(pass_utils_module, "Reduction", FakeReduction)
    monkeypatch.setattr(pass_utils_module, "ComputedBuffer", FakeComputedBuffer)
    op_spec = _bmm_op_spec(op)
    dims = tuple(op_spec.iteration_space)
    splits = dict(zip(dims, dim_splits))
    op_spec.iteration_space = {
        dim: (extent, splits[dim])
        for dim, (extent, _) in op_spec.iteration_space.items()
    }
    monkeypatch.setattr(
        pass_utils_module,
        "iteration_space_from_op",
        lambda _: {dim: extent for dim, (extent, _) in op_spec.iteration_space.items()},
    )
    writes = SimpleNamespace(writes=[SimpleNamespace(index=dims[0] + dims[1])])
    monkeypatch.setattr(pass_utils_module, "op_read_writes", lambda _: writes)
    ownership = pass_utils_module.make_iteration_space_ownership(
        FakeComputedBuffer(op), _division(splits)
    )
    assert ownership.num_cores == math.prod(dim_splits)
    assert dataclasses.replace(
        ownership, num_cores=None
    ).physical_core_count == math.prod(dim_splits)
    prep = _view_prep(
        iter_space={
            dim: extent for dim, (extent, _) in op_spec.iteration_space.items()
        },
        write_index=dims[0],
        dep_coeff={dims[0]: 1, dims[1]: 2, dims[2]: 0},
        dep_device_coordinates=(dims[0], dims[1]),
        device_size=[2, 4],
        stride_map=[1, 2],
        device_stride_to_dim={1: 0, 2: 1},
        k_fast_indexed=pass_utils_module._k_fast_indexed(FakeComputedBuffer(op)),
    )
    planner_view, partial, representable = pass_utils_module._per_core_view_from_prep(
        prep,
        ownership.work_slices,
        {dims[2]: dim_splits[2]},
        ownership=ownership,
    )

    op_spec.core_id_to_work_slice = derive_operation_mapping(
        op_spec.iteration_space,
        contiguous_dim=dims[-1],
    )
    sdsc_spec, renamed = parse_op_spec(op_spec)
    sdsc_output_mapping = {
        device_dim: sdsc_spec.core_id_to_work_slice[renamed[dim]]
        for device_dim, dim in enumerate(dims[:2])
        if splits[dim] > 1
    }
    assert representable
    assert partial
    assert planner_view.num_cores == ownership.num_cores
    assert dict(planner_view.core_to_slot) == sdsc_output_mapping
    if dim_splits[:2] == (1, 1):
        assert planner_view.work_slice_dims == ()
        assert not planner_view.same_partition(PerCoreView((), (), num_cores=1))


def _plain_reduction_op_spec(op: str, restored_loop: bool) -> OpSpec:
    """Codegen's ``op`` over dim 1 of a (2, 4096, 128) x, split 2 x 2 x 8 on 32 cores.

    With ``restored_loop``, alignment has added a range-1 loop that every tensor
    indexes after the reduction loop, so the reduction loop is not the last loop.
    """
    names = "batch stick reduction restored"
    batch, stick, reduction, restored = sympy.symbols(names)
    head = [restored] if restored_loop else []
    size = [1] if restored_loop else []
    args = [
        TensorArg(
            True,
            0,
            DataFormats.SEN169_FP16,
            size + [2, 2, 4096, 64],
            head + [batch, sympy.floor(stick / 64), reduction, sympy.Mod(stick, 64)],
            {"hbm": 0},
        ),
        TensorArg(
            False,
            1,
            DataFormats.SEN169_FP16,
            size + [2, 2, 64],
            head + [batch, sympy.floor(stick / 64), sympy.Mod(stick, 64)],
            {"hbm": 0x400000000},
        ),
    ]
    space = {batch: (2, 2), stick: (128, 2), reduction: (4096, 8)}
    if restored_loop:
        space[restored] = (1, 1)
    return OpSpec(op, True, space, args, {})


@pytest.mark.parametrize("restored_loop", [False, True])
@pytest.mark.parametrize("k_fast", [False, True])
@pytest.mark.parametrize("op", sorted(K_FAST_REDUCTION_OPS))
def test_split_reduction_gets_one_core_order_in_planner_and_codegen(
    monkeypatch, op, k_fast, restored_loop
):
    """K-fast puts the 8 reduction slices of each output slice on adjacent cores."""

    class FakeReduction:
        reduction_type = op

    class FakeComputedBuffer:
        data = FakeReduction()

    monkeypatch.setattr(pass_utils_module, "Reduction", FakeReduction)
    monkeypatch.setattr(pass_utils_module, "ComputedBuffer", FakeComputedBuffer)
    # spyre_kernel's _spyre_config is the same module, so one patch covers both.
    with pass_utils_module.config.patch(k_fast_plain_reductions=k_fast):
        op_spec = _plain_reduction_op_spec(op, restored_loop)
        dims = tuple(op_spec.iteration_space)[:3]
        batch, stick, reduction = dims
        spyre_kernel_module._finalize_core_mapping(op_spec)
        codegen = _mapping_coordinates(op_spec.core_id_to_work_slice, dims, 32)
        if k_fast:
            assert codegen == [(c // 8 % 2, c // 16, c % 8) for c in range(32)]
        else:
            assert codegen == [(c % 2, c // 2 % 2, c // 4) for c in range(32)]

        # The planner sees Inductor's loops, without alignment's restored loop.
        planner_space = {batch: 2, stick: 128, reduction: 4096}
        monkeypatch.setattr(
            pass_utils_module, "iteration_space_from_op", lambda _: planner_space
        )
        write_index = batch + 2 * stick
        writes = SimpleNamespace(writes=[SimpleNamespace(index=write_index)])
        monkeypatch.setattr(pass_utils_module, "op_read_writes", lambda _: writes)
        splits = {batch: 2, stick: 2, reduction: 8}
        ownership = pass_utils_module.make_iteration_space_ownership(
            FakeComputedBuffer(), _division(splits)
        )
        planned = _mapping_coordinates(ownership.core_id_to_work_slice, dims, 32)
        assert planned == codegen

        # A per-core view with no committed ownership derives the same order.
        prep = _view_prep(
            iter_space=planner_space,
            write_index=write_index,
            dep_coeff={batch: 1, stick: 2, reduction: 0},
            dep_device_coordinates=(batch, stick),
            device_size=[2, 4],
            stride_map=[1, 2],
            device_stride_to_dim={1: 0, 2: 1},
            k_fast_indexed=pass_utils_module._k_fast_indexed(FakeComputedBuffer()),
        )
        view = partial(pass_utils_module._per_core_view_from_prep, prep, splits)
        derived, partial_sums, representable = view({reduction: 8})
        committed, _, _ = view({reduction: 8}, ownership=ownership)
        assert representable and partial_sums
        assert dict(derived.core_to_slot) == dict(committed.core_to_slot)


@pytest.mark.parametrize("split_outer", [False, True])
def test_two_loop_reduction_gets_one_core_order_in_planner_and_codegen(
    monkeypatch, split_outer
):
    """``torch.any(x, dim=(0, 1))`` is one absmax with two reduction loops.

    Whichever of them is split, the planner and codegen put its slices on
    adjacent cores.
    """

    class FakeReduction:
        reduction_type = ABSMAX_OP

    class FakeComputedBuffer:
        data = FakeReduction()

    stick, outer, inner = sympy.symbols("stick outer inner")
    sizes = {stick: 128, outer: 4, inner: 4096}
    splits = {stick: 2, outer: 4 if split_outer else 1, inner: 1 if split_outer else 16}
    input_coordinates = [outer, inner, sympy.floor(stick / 64), sympy.Mod(stick, 64)]
    output_coordinates = [sympy.floor(stick / 64), sympy.Mod(stick, 64)]
    args = [
        TensorArg(
            True, 0, DataFormats.SEN169_FP16, [4, 4096, 2, 64], input_coordinates, {}
        ),
        TensorArg(False, 1, DataFormats.SEN169_FP16, [2, 64], output_coordinates, {}),
    ]
    space = {dim: (size, splits[dim]) for dim, size in sizes.items()}
    op_spec = OpSpec(ABSMAX_OP, True, space, args, {})
    monkeypatch.setattr(pass_utils_module, "Reduction", FakeReduction)
    monkeypatch.setattr(pass_utils_module, "ComputedBuffer", FakeComputedBuffer)
    monkeypatch.setattr(pass_utils_module, "iteration_space_from_op", lambda _: sizes)
    writes = SimpleNamespace(writes=[SimpleNamespace(index=stick)])
    monkeypatch.setattr(pass_utils_module, "op_read_writes", lambda _: writes)
    with pass_utils_module.config.patch(k_fast_plain_reductions=True):
        spyre_kernel_module._finalize_core_mapping(op_spec)
        ownership = pass_utils_module.make_iteration_space_ownership(
            FakeComputedBuffer(), _division(splits)
        )
    dims = tuple(sizes)
    num_cores = math.prod(splits.values())
    codegen = _mapping_coordinates(op_spec.core_id_to_work_slice, dims, num_cores)
    planned = _mapping_coordinates(ownership.core_id_to_work_slice, dims, num_cores)
    assert planned == codegen
    split_loop = dims.index(outer if split_outer else inner)
    count = splits[dims[split_loop]]
    assert [coords[split_loop] for coords in codegen[:count]] == list(range(count))


@pytest.mark.parametrize("k_fast", [False, True])
def test_split_conv_in_channel_gets_one_core_order_in_planner_and_codegen(
    monkeypatch, k_fast
):
    """A direct 3x3 conv2d of (1, 8, 8, 256), split 2 ways on rows and 4 on C_in.

    The output does not index the window loops either, but they never split, so
    K-fast puts the 4 in-channel slices of each output slice on adjacent cores.
    """

    class FakeReduction:
        reduction_type = CONV2D_FWD_OP

    class FakeComputedBuffer:
        data = FakeReduction()

    out, i, j, channel, ki, kj = sympy.symbols("out i j in ki kj")
    sizes = {out: 64, i: 6, j: 6, channel: 256, ki: 3, kj: 3}
    splits = {out: 1, i: 2, j: 1, channel: 4, ki: 1, kj: 1}
    out_tile, out_lane = sympy.floor(out / 64), sympy.Mod(out, 64)
    x_coordinates = [i, ki, j, kj, sympy.floor(channel / 64), sympy.Mod(channel, 64)]
    w_coordinates = [out_tile, 0, ki, kj, channel, out_lane]
    out_coordinates = [out_tile, 0, 0, i, j, out_lane]
    fp16 = DataFormats.SEN169_FP16
    args = [
        TensorArg(True, 0, fp16, [8, 1, 8, 1, 4, 64], x_coordinates, {}),
        TensorArg(True, 1, fp16, [1, 1, 3, 3, 256, 64], w_coordinates, {}),
        TensorArg(False, 2, fp16, [1, 1, 1, 6, 6, 64], out_coordinates, {}),
    ]
    space = {dim: (size, splits[dim]) for dim, size in sizes.items()}
    op_spec = OpSpec(CONV2D_FWD_OP, True, space, args, {})
    monkeypatch.setattr(pass_utils_module, "Reduction", FakeReduction)
    monkeypatch.setattr(pass_utils_module, "ComputedBuffer", FakeComputedBuffer)
    monkeypatch.setattr(pass_utils_module, "iteration_space_from_op", lambda _: sizes)
    writes = SimpleNamespace(writes=[SimpleNamespace(index=out + 64 * j + 384 * i)])
    monkeypatch.setattr(pass_utils_module, "op_read_writes", lambda _: writes)
    with pass_utils_module.config.patch(k_fast_conv2d=k_fast):
        spyre_kernel_module._finalize_core_mapping(op_spec)
        ownership = pass_utils_module.make_iteration_space_ownership(
            FakeComputedBuffer(), _division(splits)
        )
    codegen = _mapping_coordinates(op_spec.core_id_to_work_slice, (i, channel), 8)
    planned = _mapping_coordinates(ownership.core_id_to_work_slice, (i, channel), 8)
    assert planned == codegen
    if k_fast:
        assert codegen == [(c // 4, c % 4) for c in range(8)]
    else:
        assert codegen == [(c % 2, c // 2) for c in range(8)]


@pytest.mark.parametrize("k_fast", [False, True])
@pytest.mark.parametrize("op", ["topkvalue", KEEP_BY_INDEX_OP])
def test_split_k_gets_one_core_order_in_planner_and_codegen(monkeypatch, op, k_fast):
    """topk(k=8) of 256 rows of 1024, or keep_by_index of 8 indices on 64 rows.

    Both split 4 ways on rows, and k 8 ways for topk or 2 for keep_by_index.
    topk's output indexes k but no input does, and keep_by_index's output does
    not index k. K-fast puts the k slices of each row slice on adjacent cores.
    """

    class FakeReduction:
        reduction_type = op

    class FakeComputedBuffer:
        data = FakeReduction()

    row, k, n = sympy.symbols("row k n")
    tile, lane = sympy.floor(row / 64), sympy.Mod(row, 64)
    fp16 = DataFormats.SEN169_FP16
    if op == "topkvalue":
        sizes = {row: 256, k: 8, n: 1024}
        splits = {row: 4, k: 8, n: 1}
        args = [
            TensorArg(True, 0, fp16, [4, 1024, 64], [tile, n, lane], {}),
            TensorArg(False, 1, fp16, [4, 8, 64], [tile, k, lane], {}),
        ]
        reads = [MemoryDep("x", 1024 * row + n, (row, n), (256, 1024))]
        write = 8 * row + k
    else:
        sizes = {row: 64, n: 128, k: 8}
        splits = {row: 4, n: 1, k: 2}
        values = [sympy.floor(n / 64), row, sympy.Mod(n, 64)]
        args = [
            TensorArg(True, 0, fp16, [2, 64, 64], values, {}),
            TensorArg(True, 1, fp16, [1, 64, 64], [0, row, k], {}),
            TensorArg(False, 2, fp16, [2, 64, 64], values, {}),
        ]
        reads = [
            MemoryDep("values", 128 * row + n, (row, n), (64, 128)),
            MemoryDep("indices", 8 * row + k, (row, k), (64, 8)),
        ]
        write = 128 * row + n
    space = {dim: (size, splits[dim]) for dim, size in sizes.items()}
    op_spec = OpSpec(op, True, space, args, {})
    monkeypatch.setattr(pass_utils_module, "Reduction", FakeReduction)
    monkeypatch.setattr(pass_utils_module, "ComputedBuffer", FakeComputedBuffer)
    monkeypatch.setattr(pass_utils_module, "iteration_space_from_op", lambda _: sizes)
    read_writes = SimpleNamespace(writes=[SimpleNamespace(index=write)], reads=reads)
    monkeypatch.setattr(pass_utils_module, "op_read_writes", lambda _: read_writes)
    with pass_utils_module.config.patch(k_fast_topk=k_fast):
        spyre_kernel_module._finalize_core_mapping(op_spec)
        ownership = pass_utils_module.make_iteration_space_ownership(
            FakeComputedBuffer(), _division(splits)
        )
    rows, ks = splits[row], splits[k]
    codegen = _mapping_coordinates(op_spec.core_id_to_work_slice, (row, k), rows * ks)
    planned = _mapping_coordinates(ownership.core_id_to_work_slice, (row, k), rows * ks)
    assert planned == codegen
    if k_fast:
        assert codegen == [(c // ks, c % ks) for c in range(rows * ks)]
    else:
        assert codegen == [(c % rows, c // rows) for c in range(rows * ks)]


def test_matmul_reduction_dim_is_found_by_identity():
    """K is the one loop that both inputs index and the output does not."""
    mb, out, reduction, restored = sympy.symbols("mb out reduction restored")
    space = {mb: (512, 2), out: (12800, 4), reduction: (4096, 4), restored: (1, 1)}

    def args(x, y, output):
        return [
            SimpleNamespace(is_input=True, device_coordinates=x),
            SimpleNamespace(is_input=True, device_coordinates=y),
            SimpleNamespace(is_input=False, device_coordinates=output),
        ]

    x = [restored, mb, reduction]
    y = [restored, reduction, sympy.Mod(out, 64)]
    # Alignment appends a restored loop after K, so the last loop is not K.
    assert matmul_reduction_dim(space, args(x, y, [restored, mb, out])) == reduction
    # K is K whatever its split; an integer coordinate indexes no loop.
    unsplit = {**space, reduction: (4096, 1)}
    output = [sympy.Integer(0), restored, mb, out]
    assert matmul_reduction_dim(unsplit, args(x, y, output)) == reduction
    # An N of 1 that y and the output fold away is not K.
    folded = args(x, [restored, reduction], [restored, mb])
    assert matmul_reduction_dim({**space, out: (1, 1)}, folded) == reduction
    # Two loops that both inputs index and the output does not: no single K.
    assert matmul_reduction_dim(space, args(x, y, [mb, out])) is None


def _bmm_op_spec_on_a_slice(op: str, restored_loops: int) -> OpSpec:
    """A bmm whose x is one slice of a larger buffer, before alignment.

    Each added device dimension of x has size 2 and a constant coordinate.
    Alignment restores a range-1 loop for each such dimension, and it puts the
    loop in every tensor. It adds these loops after K, as for a batch-1 matmul in
    a ``for_each_tile`` body.
    """
    op_spec = _bmm_op_spec(op)
    x = op_spec.args[0]
    x.device_size = [2] * restored_loops + x.device_size
    x.device_coordinates = [sympy.Integer(1)] * restored_loops + x.device_coordinates
    return op_spec


@pytest.mark.parametrize("op", [BATCH_MATMUL_OP, BATCH_MATMUL_FP8_OP])
@pytest.mark.parametrize(
    "restored_loops,labels",
    [(1, ["x", "mb", "out", "in"]), (2, ["y", "x", "mb", "out", "in"])],
)
def test_restored_loops_go_in_front_of_k(op, restored_loops, labels):
    """Every reader that takes K as the last loop sees K after alignment."""
    op_spec = _bmm_op_spec_on_a_slice(op, restored_loops)
    mb, out, reduction = op_spec.iteration_space
    simplify_op_spec(op_spec)
    dims = list(op_spec.iteration_space)
    restored = dims[:restored_loops]
    assert dims[restored_loops:] == [mb, out, reduction]
    assert [op_spec.iteration_space[dim] for dim in restored] == [(1, 1)] * len(
        restored
    )
    for arg in op_spec.args:
        indexed = {s for c in arg.device_coordinates for s in c.free_symbols}
        assert indexed.issuperset(restored)
    # Core order: the four K slices of each output slice are on adjacent cores.
    coordinates = _mapping_coordinates(
        op_spec.core_id_to_work_slice, (mb, out, reduction), 32
    )
    assert coordinates == [(core // 4 % 2, core // 8, core % 4) for core in range(32)]
    # Provenance takes this K-fast order as the default one.
    assert kernel_provenance_module._is_canonical_core_mapping(op_spec)
    # SDSC: the restored loops are batch dims, and K is `in`.
    sdsc_spec, renamed = parse_op_spec(op_spec)
    assert [str(renamed[dim]) for dim in dims] == labels
    assert [str(label) for label in sdsc_spec.iteration_space] == labels


def test_matmul_loop_order_is_kept_without_a_proven_batch_loop(caplog):
    """No single K, or a loop after K that a tensor does not index: no change.

    The readers then take the last loop as K, and a debug line gives the reason.
    """
    op_spec = _bmm_op_spec(BATCH_MATMUL_OP)
    mb, out, reduction = op_spec.iteration_space
    spyre_kernel_module._restore_matmul_loop_order(op_spec)
    assert list(op_spec.iteration_space) == [mb, out, reduction]

    def kept(op_spec, message):
        dims = list(op_spec.iteration_space)
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger=spyre_kernel_module.logger.name):
            spyre_kernel_module._restore_matmul_loop_order(op_spec)
        assert list(op_spec.iteration_space) == dims
        assert message in caplog.text

    # A loop after K that y does not index is not a batch loop.
    extra = sympy.Symbol("extra")
    op_spec.iteration_space = {**op_spec.iteration_space, extra: (1, 1)}
    for arg in (op_spec.args[0], op_spec.args[-1]):
        arg.device_coordinates = [extra, *arg.device_coordinates]
    kept(op_spec, "are not in every tensor")

    # K in two loops: both inputs index each one and the output indexes neither.
    op_spec = _bmm_op_spec(BATCH_MATMUL_OP)
    second = sympy.Symbol("second")
    op_spec.iteration_space = {**op_spec.iteration_space, second: (2, 2)}
    for arg in op_spec.args[:2]:
        arg.device_coordinates = [second, *arg.device_coordinates]
    kept(op_spec, "no single reduction loop")


def test_flattened_iteration_span_is_not_a_single_axis_view():
    heads, flat = sympy.symbols("heads flat")
    prep = _view_prep(
        iter_space={heads: 16, flat: 512},
        write_index=512 * heads + flat,
        dep_coeff={heads: 512, flat: 1},
        dep_device_coordinates=(
            sympy.floor(flat / 256),
            sympy.S.Zero,
            sympy.S.Zero,
            sympy.S.Zero,
            sympy.floor(sympy.Mod(flat, 256) / 64),
            heads,
            sympy.Mod(flat, 64),
        ),
        device_size=[2, 1, 1, 1, 4, 16, 64],
        stride_map=[256, 0, 0, 0, 64, 512, 1],
        device_stride_to_dim={256: 0, 64: 4, 512: 5, 1: 6},
        stick_host_stride=1,
        num_stick_dim=4,
        num_stick=4,
        num_stick_stride=64,
    )

    view, partial, representable = pass_utils_module._per_core_view_from_prep(
        prep, {heads: 16, flat: 2}
    )

    assert not representable
    assert not partial
    assert not view.work_slice_dims


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("captured_k", [False, True])
def test_stride_selected_compound_view_matches_actual_owned_values(reverse, captured_k):
    """A successful stride lookup must not hide a fused batch/head split."""
    flat = sympy.Symbol("flat", integer=True, nonnegative=True)
    core = sympy.Symbol("core_id")
    if captured_k:
        # The saved K access fuses four batches of eight heads. Its stride
        # selects the head axis, but each of eight partitions owns four heads
        # of one batch, not one head across all four batches.
        extent, split = 32, 8
        coordinates = (sympy.Mod(flat, 8), sympy.floor(flat / 8))
        device_size, stride_map = [8, 4], [1, 8]
        stick_host_stride, num_stick_dim, num_stick = None, None, 0
    else:
        extent, split = 128, 2
        coordinates = (sympy.floor(flat / 64), sympy.Mod(flat, 64))
        device_size, stride_map = [2, 64], [64, 1]
        stick_host_stride, num_stick_dim, num_stick = 1, 0, 2
    owner = split - 1 - core if reverse else core
    prep = _view_prep(
        iter_space={flat: extent},
        write_index=flat,
        dep_coeff={flat: 1},
        dep_device_coordinates=coordinates,
        device_size=device_size,
        stride_map=stride_map,
        device_stride_to_dim={stride: axis for axis, stride in enumerate(stride_map)},
        stick_host_stride=stick_host_stride,
        num_stick_dim=num_stick_dim,
        num_stick=num_stick,
        num_stick_stride=64 if num_stick else 0,
    )
    view, partial, representable = pass_utils_module._per_core_view_from_prep(
        prep,
        {flat: split},
        ownership=AssignedCoreDivision.create(
            {flat: split}, {flat: owner}, num_cores=split
        ),
    )
    assert not partial
    if not representable:
        # The ownership foundation rejects K; the later exact-decomposition
        # extension may accept it, but must satisfy the same element proof.
        assert captured_k
        return
    physical_splits = dict(view.work_slice_dims)
    physical_slots = dict(view.core_to_slot)
    for c in range(split):
        logical_slot = int(owner.xreplace({core: c}))
        expected = set(
            range(
                logical_slot * (extent // split), (logical_slot + 1) * (extent // split)
            )
        )
        actual = {
            point
            for point in range(extent)
            if all(
                int(coordinates[axis].xreplace({flat: point}))
                // (device_size[axis] // factor)
                == int(physical_slots[axis].xreplace({core: c}))
                for axis, factor in physical_splits.items()
            )
        }
        assert actual == expected, (c, actual, expected)


def test_fused_split_view_is_gated_and_preserves_exact_owner_order():
    fused = sympy.Symbol("fused")
    prep = _view_prep(
        iter_space={fused: 32},
        write_index=fused,
        dep_coeff={fused: 1},
        dep_device_coordinates=(
            sympy.floor(fused / 8),
            sympy.Mod(fused, 8),
            sympy.S.Zero,
        ),
        device_size=[4, 8, 1],
        stride_map=[0, 0, 1],
        device_stride_to_dim={},
        elems_per_stick=1,
    )

    with pass_utils_module.config.patch(lx_planner_relayout=False):
        disabled_view, disabled_partial, disabled_representable = (
            pass_utils_module._per_core_view_from_prep(prep, {fused: 32})
        )
    assert not disabled_representable
    assert not disabled_partial
    assert not disabled_view.work_slice_dims

    with pass_utils_module.config.patch(lx_planner_relayout=True):
        enabled_view, enabled_partial, enabled_representable = (
            pass_utils_module._per_core_view_from_prep(prep, {fused: 32})
        )
    assert enabled_representable
    assert not enabled_partial
    assert enabled_view.work_slice_dims == ((0, 4), (1, 8))
    assert enabled_view.same_partition(
        PerCoreView(
            ((0, 4), (1, 8)),
            (
                (0, sympy.floor(sympy.Symbol("core_id") / 8)),
                (1, sympy.Mod(sympy.Symbol("core_id"), 8)),
            ),
            num_cores=32,
        )
    )


@pytest.mark.parametrize(
    "feature_owned", [True, False], ids=["v_owned_tuple", "interleaved"]
)
@pass_utils_module.config.patch(lx_planner_relayout=True)
def test_fused_split_view_checks_complete_owned_tuple(feature_owned):
    query, fused, feature = sympy.symbols("query fused feature")
    qsplit = 2 if feature_owned else 4
    space, sizes = {query: qsplit, fused: 32}, [4, 8]
    splits = {query: qsplit, fused: 8}
    slots = {
        query: sympy.Mod(_CORE_ID, 2) if feature_owned else sympy.floor(_CORE_ID / 8),
        fused: sympy.Mod(sympy.floor(_CORE_ID / 2), 8)
        if feature_owned
        else sympy.Mod(_CORE_ID, 8),
    }
    coords = [sympy.floor(fused / 8), sympy.Mod(fused, 8)]
    kwargs = {}
    if feature_owned:
        space[feature], splits[feature], slots[feature] = (
            16,
            2,
            sympy.floor(_CORE_ID / 16),
        )
        sizes.extend((16, 1))
        coords.extend((feature, sympy.Integer(0)))
        kwargs = dict(
            elems_per_stick=1,
            stick_host_stride=1,
            num_stick_dim=2,
            num_stick=16,
            num_stick_stride=1,
        )
    index = 16 * fused + feature if feature_owned else fused
    prep = _view_prep(
        iter_space=space,
        write_index=index,
        dep_coeff={dim: index.coeff(dim) for dim in space},
        dep_device_coordinates=tuple(coords),
        device_size=sizes,
        stride_map=[0, 0, 1, 1] if feature_owned else [0, 0],
        device_stride_to_dim={1: 2} if feature_owned else {},
        k_fast_indexed=index.free_symbols,
        **kwargs,
    )
    ownership = AssignedCoreDivision.create(splits, slots, num_cores=32)
    view, partial, representable = pass_utils_module._per_core_view_from_prep(
        prep,
        splits,
        ownership=ownership,
    )
    assert representable == feature_owned and not partial
    if feature_owned:
        fslot = sympy.Mod(sympy.floor(_CORE_ID / 2), 8)
        assert view.same_partition(
            PerCoreView(
                ((0, 4), (1, 2), (2, 2)),
                (
                    (0, sympy.floor(fslot / 2)),
                    (1, sympy.Mod(fslot, 2)),
                    (2, sympy.floor(_CORE_ID / 16)),
                ),
                num_cores=32,
            )
        )
    else:
        assert not view.work_slice_dims


def _prepare_compound_axis_view(iter_space, index, repeat_info=None):
    _ds = [1, 1, 8, 16, 64]
    device_layout = pass_utils_module.SpyreTensorLayout(
        [1, 1, 8, 16, 64],
        [0, 0, 64, 512, 1],
        DataFormats.SEN169_FP16,
        {(0,): 1, (1,): 1, (2, 4): 512, (3,): 16},
        ElementArrangement.STANDARD,
    )
    layout = pass_utils_module.FixedTiledLayout(
        "spyre:0",
        pass_utils_module.torch.float16,
        [16, 512],
        [512, 1],
        device_layout,
    )
    dep = pass_utils_module.MemoryDep(
        "buf",
        index,
        tuple(iter_space),
        tuple(iter_space.values()),
    )
    graph = SimpleNamespace(
        _repeat_info={} if repeat_info is None else repeat_info,
        get_buffer=lambda name: SimpleNamespace(layout=layout),
    )
    rw = SimpleNamespace(writes={dep}, reads={dep})
    with (
        pass_utils_module.V.set_graph_handler(graph),
        mock.patch.object(pass_utils_module, "op_read_writes", return_value=rw),
        mock.patch.object(
            pass_utils_module,
            "iteration_space_from_op",
            return_value=iter_space,
        ),
    ):
        prep = pass_utils_module._prepare_per_core_view(
            object(),
            dep,
            "buf",
        )
    assert prep is not None
    return prep, graph


@pytest.mark.parametrize("flat_split", [4, 8, 16, 32])
@pass_utils_module.config.patch(lx_planner_relayout=True)
def test_fused_view_keeps_sticks_whole(flat_split):
    head, flat = sympy.symbols("head flat", integer=True, nonnegative=True)
    prep, _ = _prepare_compound_axis_view({head: 16, flat: 512}, 512 * head + flat)
    splits = {head: 1, flat: flat_split}
    ownership = AssignedCoreDivision.create(
        splits,
        {head: sympy.Integer(0), flat: sympy.Mod(_CORE_ID, flat_split)},
        flat_split,
    )
    view, partial, representable = pass_utils_module._per_core_view_from_prep(
        prep, splits, ownership=ownership
    )
    # A 512-value row has eight whole sticks, never sixteen half-sticks.
    assert not partial and representable == (flat_split <= 8)
    if representable:
        assert (
            core_mapping_module.partition_lx_size_bytes(
                prep.device_size, DataFormats.SEN169_FP16, dict(view.work_slice_dims)
            )
            > 0
        )


def test_tile_ownership_view_runs_the_innermost_level_fastest():
    # Tile ids count the way the loop nest runs: the outer level's slice holds
    # while the inner level steps through its tiles.
    head, flat = sympy.symbols("head flat", integer=True, nonnegative=True)
    prep, _ = _prepare_compound_axis_view({head: 16, flat: 512}, 512 * head + flat)
    view = pass_utils_module.tile_ownership_view(prep, ((head, 2), (flat, 4)))
    assert view.same_partition(
        PerCoreView(
            ((2, 4), (3, 2)),
            ((2, sympy.Mod(_CORE_ID, 4)), (3, sympy.floor(_CORE_ID / 4))),
            num_cores=8,
        )
    )
    # The same two levels nested the other way walk the buffer differently.
    swapped = pass_utils_module.tile_ownership_view(prep, ((flat, 4), (head, 2)))
    assert not view.same_partition(swapped)


def _prepare_rows_view(rows, device_rows):
    """A view prep of a ``(rows, 64)`` buffer laid out ``[1, device_rows, 64]``,
    read at ``64 * r + c``."""
    r, c = sympy.symbols("r c", integer=True, nonnegative=True)
    device_layout = pass_utils_module.SpyreTensorLayout(
        [1, device_rows, 64],
        [64, 64, 1],
        DataFormats.SEN169_FP16,
        {(0, 2): 64, (1,): rows},
        ElementArrangement.STANDARD,
    )
    layout = pass_utils_module.FixedTiledLayout(
        "spyre:0", pass_utils_module.torch.float16, [rows, 64], [64, 1], device_layout
    )
    iter_space = {r: rows, c: 64}
    dep = pass_utils_module.MemoryDep(
        "buf", 64 * r + c, tuple(iter_space), tuple(iter_space.values())
    )
    graph = SimpleNamespace(
        _repeat_info={}, get_buffer=lambda name: SimpleNamespace(layout=layout)
    )
    rw = SimpleNamespace(writes={dep}, reads={dep})
    with (
        pass_utils_module.V.set_graph_handler(graph),
        mock.patch.object(pass_utils_module, "op_read_writes", return_value=rw),
        mock.patch.object(
            pass_utils_module, "iteration_space_from_op", return_value=iter_space
        ),
    ):
        prep = pass_utils_module._prepare_per_core_view(object(), dep, "buf")
    assert prep is not None
    return prep, r, c


@pytest.mark.parametrize("device_rows", [7, 8])
def test_tile_ownership_view_rounds_an_uneven_tiling_up(device_rows):
    # 7 rows in 2 tiles of 4, the last running into an eighth row: the view an
    # even tiling of 8 rows has, whether the buffer holds the eighth row
    # (padded) or not (a tile of the loop, unpadded in its own layout).
    prep, r, _ = _prepare_rows_view(7, device_rows)
    view = pass_utils_module.tile_ownership_view(prep, ((r, 2),))
    even, r8, _ = _prepare_rows_view(8, 8)
    assert view is not None
    assert view.same_partition(pass_utils_module.tile_ownership_view(even, ((r8, 2),)))
    # The prep itself is left alone.
    assert prep.iter_space[r] == 7 and prep.device_size[1] == device_rows


def test_tile_ownership_view_refuses_an_uneven_tiling_of_the_stick_dim():
    # 64 columns in 3 tiles: c indexes a stick and a place in it, not one
    # device dim that a last tile could run into padding on.
    prep, _, c = _prepare_rows_view(8, 8)
    assert pass_utils_module.tile_ownership_view(prep, ((c, 3),)) is None


def test_direct_axis_proof_budget_boundary():
    prove = core_mapping_module.direct_axis_ownership_failure
    point = core_mapping_module._LOOP_POINT
    # The budget bounds the proof that evaluates every loop value, which a
    # coordinate the index parser cannot read as quotient/remainder terms needs.
    permuted = sympy.Mod(point + 4 * sympy.Mod(point, 4), 65536)
    assert prove(65536, 1, permuted, 65536, 1) is None
    permuted = sympy.Mod(point + 4 * sympy.Mod(point, 4), 65544)
    assert prove(65544, 1, permuted, 65544, 1).startswith("proof limit:")
    # A parsed coordinate is bounded from partition endpoints at any extent:
    # the [8, 262144] fp32 input of issue #7013, 8192 sticks split 32 ways.
    assert prove(65537, 1, point, 65537, 1) is None
    assert prove(262144, 32, sympy.floor(point / 32), 8192, 32) is None
    assert prove(262144, 32, sympy.floor(point / 32), 8192, 16).startswith(
        "ownership mismatch:"
    )
    assert prove(8, 2, sympy.Mod(point, 4), 8, 2).startswith("ownership mismatch:")


def test_prepare_per_core_view_does_not_record_repeat_info():
    head, flat = sympy.symbols("head flat", integer=True, nonnegative=True)
    prior = sympy.Symbol("prior")
    existing = {prior: {"kind": "mod", "modulus": 2}}
    before = dict(existing)

    _, graph = _prepare_compound_axis_view(
        {head: 16, flat: 512},
        512 * head + sympy.Mod(flat, 256),
        existing,
    )

    assert graph._repeat_info is existing
    assert graph._repeat_info == before


def _attention_repack_view_prep(*, width=128, offset=0):
    """The actual GKSPILL5 buf7 write, before SDSC factors its feature axis."""
    row, head, feature = sympy.symbols(
        "row head feature", integer=True, nonnegative=True
    )
    prep = _view_prep(
        iter_space={row: 512, head: 8, feature: width},
        write_index=1024 * row + 128 * head + feature,
        dep_coeff={row: 1024, head: 128, feature: 1},
        dep_device_coordinates=(
            2 * head + sympy.floor(feature / 64) + offset,
            row,
            sympy.Mod(feature, 64),
        ),
        device_size=[16, 512, 64],
        stride_map=[64, 1024, 1],
        device_stride_to_dim={64: 0, 1024: 1, 1: 2},
        stick_host_stride=1,
        num_stick_dim=0,
        num_stick=16,
        num_stick_stride=64,
    )
    return prep, row, head, feature


@pytest.mark.parametrize(
    "width,offset,relayout_enabled,representable",
    [
        (128, 0, True, True),
        (192, 0, True, False),
        (128, 1, True, False),
        (128, 0, False, False),
    ],
)
def test_attention_repack_maps_only_complete_head_shards(
    width, offset, relayout_enabled, representable
):
    with pass_utils_module.config.patch(lx_planner_relayout=relayout_enabled):
        prep, row, head, feature = _attention_repack_view_prep(
            width=width, offset=offset
        )
        coordinates = prep.dep_device_coordinates
        view, partial, actual = pass_utils_module._per_core_view_from_prep(
            prep, {row: 8, head: 4, feature: 1}
        )
        assert actual is representable
        assert not partial
        assert prep.dep_device_coordinates == coordinates
        if representable:
            assert view.num_cores == 32
            assert dict(view.work_slice_dims) == {0: 4, 1: 8}
            owners = dict(view.core_to_slot)
            for core in range(32):
                assert int(owners[0].xreplace({_CORE_ID: core})) == core // 8
                assert int(owners[1].xreplace({_CORE_ID: core})) == core % 8


@pytest.mark.parametrize("relayout_enabled", [False, True])
def test_reshape_changes_per_core_ownership_within_one_device_axis(relayout_enabled):
    """A split of an inner term is not a contiguous split of the containing axis.

    This is the Gemma 4 decode geometry: the producer splits a flattened
    512-element dimension into two contiguous 256-element halves, while its
    consumer views that dimension as ``[2, 256]`` and splits the inner 256.
    The latter owns alternating pairs of sticks, not contiguous groups of four.
    """
    # Turning off movement must not turn off the physical-ownership guard.
    with pass_utils_module.config.patch(lx_planner_relayout=relayout_enabled):
        producer_head, producer_flat = sympy.symbols(
            "producer_head producer_flat", integer=True, nonnegative=True
        )
        producer_prep, _ = _prepare_compound_axis_view(
            {producer_head: 16, producer_flat: 512},
            512 * producer_head + producer_flat,
        )
        producer_view, _, producer_representable = (
            pass_utils_module._per_core_view_from_prep(
                producer_prep,
                {producer_head: 16, producer_flat: 2},
            )
        )

        consumer_head, consumer_outer, consumer_inner = sympy.symbols(
            "consumer_head consumer_outer consumer_inner",
            integer=True,
            nonnegative=True,
        )
        consumer_index = 512 * consumer_head + 256 * consumer_outer + consumer_inner
        consumer_prep, _ = _prepare_compound_axis_view(
            {consumer_head: 16, consumer_outer: 2, consumer_inner: 256},
            consumer_index,
        )
        consumer_view, _, consumer_representable = (
            pass_utils_module._per_core_view_from_prep(
                consumer_prep,
                {consumer_head: 16, consumer_outer: 1, consumer_inner: 2},
            )
        )

        assert producer_representable
        assert not consumer_representable
        assert producer_view != consumer_view

        # Splitting the outer term of the same compound coordinate is contiguous:
        # each core group owns one four-stick half of the physical axis.
        _, _, outer_split_representable = pass_utils_module._per_core_view_from_prep(
            consumer_prep,
            {consumer_head: 16, consumer_outer: 2, consumer_inner: 1},
        )
        assert outer_split_representable

    # The inverse of the per-core view: given a producer's slicing of a buffer,
    # rebuild the split map a consumer needs to read it the same way. Every case
    # below verifies the answer by calling the forward map on it, which is the
    # soundness argument -- a wrong inverse can only ever be a miss.


_HEAD_DOMAIN = [1, 2, 4, 8, 16]  # divisors of the 16-element outer host dim
_FLAT_DOMAIN = [1, 2, 4, 8]  # divisors of the 8-stick inner host dim


def _reproduces(prep, splits, target):
    """Whether ``splits`` slices the buffer the way ``target`` does.

    ``same_partition``, not ``==``, because that is the question the production
    comparison asks -- two records differing only in spelling describe one
    slicing. Verifying through ``==`` would pass whatever the production
    predicate happened to be.
    """
    view, _partial, representable = pass_utils_module._per_core_view_from_prep(
        prep, splits
    )
    return representable and target.same_partition(view)


def _producer_prep():
    """A 2D stickified buffer sliced by an outer axis and a stick-counted one."""
    head, flat = sympy.symbols("head flat", integer=True, nonnegative=True)
    prep, _ = _prepare_compound_axis_view({head: 16, flat: 512}, 512 * head + flat)
    return prep, head, flat


def _shadowed_prep():
    """Two axes sharing one host stride, beside a stick-counted one."""
    a, b, col = sympy.symbols("a b col", integer=True, nonnegative=True)
    prep, _ = _prepare_compound_axis_view(
        {a: 4, b: 4, col: 512}, 512 * a + 512 * b + col
    )
    return prep, a, b, col, {a: [1, 2, 4], b: [1, 2, 4], col: _FLAT_DOMAIN}


def _consumer_prep(*, swap_axis_order=False, reduction=False):
    """The same buffer as a *different* op sees it: its own axis names, its own
    iteration order, and optionally a reduction axis the producer has not got."""
    row, col, red = sympy.symbols("row col red", integer=True, nonnegative=True)
    space = {col: 512, row: 16} if swap_axis_order else {row: 16, col: 512}
    if reduction:
        space[red] = 64
    prep, _ = _prepare_compound_axis_view(space, 512 * row + col)
    return prep, row, col, red


def test_inverse_rebuilds_a_split_on_a_differently_named_iteration_space():
    prep, head, flat = _producer_prep()
    target, _, representable = pass_utils_module._per_core_view_from_prep(
        prep, {head: 4, flat: 2}
    )
    assert representable
    assert target.work_slice_dims == ((2, 2), (3, 4))

    consumer, row, col, red = _consumer_prep(reduction=True)
    splits = pass_utils_module.invert_per_core_view(
        consumer,
        target,
        {row: _HEAD_DOMAIN, col: _FLAT_DOMAIN, red: [1, 2, 4]},
    )
    assert splits == {row: 4, col: 2, red: 1}
    assert _reproduces(consumer, splits, target)


def test_inverse_round_trips_every_representable_split_of_one_prep():
    """The claim the search rests on: what the forward map can express, the
    inverse can rebuild."""
    prep, head, flat = _producer_prep()
    domains = {head: _HEAD_DOMAIN, flat: _FLAT_DOMAIN}
    inverted = 0
    for head_split in _HEAD_DOMAIN:
        for flat_split in _FLAT_DOMAIN:
            splits = {head: head_split, flat: flat_split}
            view, _partial, representable = pass_utils_module._per_core_view_from_prep(
                prep, splits
            )
            if not representable or not view.work_slice_dims:
                continue
            got = pass_utils_module.invert_per_core_view(prep, view, domains)
            assert got is not None, splits
            assert _reproduces(prep, got, view)
            inverted += 1
    assert inverted >= 10


def test_inverse_searches_an_axis_the_view_cannot_see():
    """A reduction axis does not slice the buffer, so it leaves no trace in
    ``work_slice_dims`` -- but its factor still shifts every slot expression, so
    it has to be searched rather than solved."""
    head, flat, k = sympy.symbols("head flat k", integer=True, nonnegative=True)
    prep, _ = _prepare_compound_axis_view(
        {head: 16, flat: 512, k: 64}, 512 * head + flat
    )
    target, _, representable = pass_utils_module._per_core_view_from_prep(
        prep, {head: 2, flat: 1, k: 2}
    )
    assert representable
    assert target.work_slice_dims == ((3, 2),)
    assert target.num_cores == 4

    consumer, row, col, red = _consumer_prep(reduction=True)
    domains = {row: _HEAD_DOMAIN, col: _FLAT_DOMAIN, red: [1, 2, 4]}
    assert pass_utils_module.invert_per_core_view(consumer, target, domains) == {
        row: 2,
        col: 1,
        red: 2,
    }
    # Without the freedom on that axis there is no answer at all: two cores'
    # worth of the division is invisible in the view.
    assert (
        pass_utils_module.invert_per_core_view(consumer, target, {**domains, red: [1]})
        is None
    )


def test_inverse_recovers_a_split_shadowed_at_one_host_stride():
    """``splits_by_stride`` is keyed by host stride, so of two axes sharing one
    stride only the later reaches the geometry; the other's factor is
    unobservable and has to be searched too."""
    prep, a, b, col, domains = _shadowed_prep()
    assert prep.dep_coeff[a] == prep.dep_coeff[b]
    target, _, representable = pass_utils_module._per_core_view_from_prep(
        prep, {a: 2, b: 2, col: 1}
    )
    assert representable
    assert (target.work_slice_dims, target.num_cores) == (((3, 2),), 4)

    splits = pass_utils_module.invert_per_core_view(prep, target, domains)
    assert splits == {a: 2, b: 2, col: 1}
    assert _reproduces(prep, splits, target)


def test_inverse_backtracks_past_a_candidate_the_caller_rejects():
    """Several axes can serve one device dim, so a candidate the caller's own
    legality filter turns down must fall through to the next -- taking the first
    placement is wrong on a real fraction of edges."""
    prep, a, b, col, domains = _shadowed_prep()
    target, _, _ = pass_utils_module._per_core_view_from_prep(
        prep, {a: 4, b: 1, col: 1}
    )

    first = pass_utils_module.invert_per_core_view(prep, target, domains)
    assert first == {a: 4, b: 1, col: 1}

    rejected: list[dict] = []

    def accept(candidate):
        if not rejected:
            rejected.append(dict(candidate))
            return False
        return True

    second = pass_utils_module.invert_per_core_view(
        prep, target, domains, accept=accept
    )
    assert rejected == [first]
    assert second == {a: 1, b: 4, col: 1}
    assert _reproduces(prep, second, target)


def test_inverse_accepts_a_target_that_records_the_partition_differently():
    """The inverse compares partitions, not records. A target whose dims are
    listed in the other order is the same slicing, and the search has to find
    it -- an ``==`` here would call a live edge unreachable."""
    prep, head, flat = _producer_prep()
    view, _partial, representable = pass_utils_module._per_core_view_from_prep(
        prep, {head: 4, flat: 2}
    )
    assert representable
    assert len(view.work_slice_dims) == 2

    restated = dataclasses.replace(
        view,
        work_slice_dims=view.work_slice_dims[::-1],
        core_to_slot=view.core_to_slot[::-1],
    )
    assert restated != view
    assert restated.same_partition(view)

    domains = {head: _HEAD_DOMAIN, flat: _FLAT_DOMAIN}
    splits = pass_utils_module.invert_per_core_view(prep, restated, domains)
    assert splits == {head: 4, flat: 2}
    assert _reproduces(prep, splits, restated)


def test_inverse_declines_a_view_no_legal_split_reproduces():
    """A consumer that iterates the two sliced axes in the other order assigns
    the slices to different cores, and no factor choice repairs that."""
    prep, head, flat = _producer_prep()
    target, _, _ = pass_utils_module._per_core_view_from_prep(prep, {head: 4, flat: 2})

    consumer, row, col, _red = _consumer_prep(swap_axis_order=True)
    domains = {row: _HEAD_DOMAIN, col: _FLAT_DOMAIN}
    assert pass_utils_module.invert_per_core_view(consumer, target, domains) is None
    # Not a miss: an exhaustive scan of the same domains finds nothing either.
    assert not [
        (row_split, col_split)
        for row_split in _HEAD_DOMAIN
        for col_split in _FLAT_DOMAIN
        if _reproduces(consumer, {row: row_split, col: col_split}, target)
    ]


def test_inverse_gives_up_rather_than_probing_without_bound():
    prep, head, flat = _producer_prep()
    target, _, _ = pass_utils_module._per_core_view_from_prep(prep, {head: 4, flat: 2})
    domains = {head: _HEAD_DOMAIN, flat: _FLAT_DOMAIN}
    assert pass_utils_module.invert_per_core_view(prep, target, domains) is not None
    assert (
        pass_utils_module.invert_per_core_view(prep, target, domains, max_probes=0)
        is None
    )
    # An unrepresentable edge has no prep, and so no inverse.
    assert pass_utils_module.invert_per_core_view(None, target, domains) is None


def test_the_probe_bound_covers_the_callers_filter_too():
    """``accept`` can be as expensive as the forward map -- a residency edge
    runs its write-side policy there -- so a candidate is counted before
    ``accept`` sees it, not after it passes."""
    prep, a, b, col, domains = _shadowed_prep()
    target, _, _ = pass_utils_module._per_core_view_from_prep(
        prep, {a: 4, b: 1, col: 1}
    )
    calls: list[dict] = []

    def reject_everything(candidate):
        calls.append(dict(candidate))
        return False

    def probes(max_probes):
        calls.clear()
        assert (
            pass_utils_module.invert_per_core_view(
                prep, target, domains, accept=reject_everything, max_probes=max_probes
            )
            is None
        )
        return len(calls)

    unbounded = probes(256)
    assert unbounded > 1, "this target has to offer more than one candidate"
    assert probes(unbounded - 1) == unbounded - 1
    assert probes(1) == 1


def test_geometry_and_feature_import_layers():
    """Planner queries must not import a reporting module."""
    import ast
    from pathlib import Path

    root = Path(core_mapping_module.__file__).resolve().parent
    for path in (root / "scratchpad").glob("*.py"):
        tree = ast.parse(path.read_text())
        assert not any(
            isinstance(node, ast.ImportFrom)
            and node.module is not None
            and node.module.endswith("dump_cost_model")
            for node in ast.walk(tree)
        ), path
    tree = ast.parse((root / "core_mapping.py").read_text())
    bindings = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            bindings.update(
                child.id
                for child in ast.walk(node)
                if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)
            )
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bindings.update(
                alias.asname or alias.name.split(".")[0] for alias in node.names
            )
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and (node.module or "").endswith(
                "core_mapping"
            ):
                assert {alias.name for alias in node.names} <= bindings, path
    assert not any(
        isinstance(node, ast.ImportFrom)
        and node.module is not None
        and ("scratchpad" in node.module or node.module.endswith("pass_utils"))
        for node in ast.walk(tree)
    )


@pytest.mark.parametrize("kind", ["direct", "affine", "floor"])
@pytest.mark.parametrize("enabled", [False, True])
def test_ownership_callers_keep_their_admission_policy(monkeypatch, kind, enabled):
    """Compare both production callers without widening the recovery policy."""
    from torch_spyre._inductor.scratchpad.lx_relayout import work_division_from_view

    row, head, pair, lane = sympy.symbols(
        "row head pair lane", integer=True, nonnegative=True
    )
    affine = kind == "affine"
    floor = kind == "floor"
    combined = affine or floor
    iteration = {
        row: 512,
        head: 8,
        **({pair: 2} if affine else {}),
        lane: 128 if floor else 64,
    }
    coordinate = (
        2 * head + sympy.floor(lane / 64)
        if floor
        else 2 * head + pair
        if affine
        else head
    )
    width = 1024 if combined else 512
    index = width * row + (128 if combined else 64) * head + lane
    if affine:
        index += 64 * pair
    coefficients = {symbol: index.coeff(symbol) for symbol in iteration}
    prep = _view_prep(
        iter_space=iteration,
        write_index=index,
        dep_coeff=coefficients,
        dep_device_coordinates=(coordinate, row, lane),
        device_size=[16 if combined else 8, 512, 64],
        stride_map=[64, width, 1],
        device_stride_to_dim={64: 0, width: 1, 1: 2},
        stick_host_stride=1,
        num_stick_dim=0,
        num_stick=16 if combined else 8,
        num_stick_stride=64,
    )
    physical = PerCoreView(
        ((0, 4), (1, 8)),
        ((0, sympy.floor(_CORE_ID / 8)), (1, sympy.Mod(_CORE_ID, 8))),
        num_cores=32,
    )
    splits = {
        symbol: 8 if symbol == row else 4 if symbol == head else 1
        for symbol in iteration
    }
    coordinates = prep.dep_device_coordinates
    with pass_utils_module.config.patch(
        lx_extended_ownership=enabled, lx_planner_relayout=True
    ):
        recovered, partial, represented = pass_utils_module._per_core_view_from_prep(
            prep, splits
        )
        assert not partial
        # The affine emitter may accept while recovery declines: recovery is
        # floor-only, not a second route around the affine admission policy.
        assert represented is (not combined or (floor and enabled))
        if represented:
            assert recovered.same_partition(physical)
        if combined and not enabled:
            with pytest.raises(ValueError, match="cannot map device dimension"):
                work_division_from_view(
                    physical, prep.device_size, coordinates, iteration
                )
        else:
            division = work_division_from_view(
                physical, prep.device_size, coordinates, iteration
            )
            assert division.work_slices == {head: 4, row: 8}
            assert division.physical_core_count == 32
            for core in range(32):
                assert (
                    int(division.core_id_to_work_slice[head].xreplace({_CORE_ID: core}))
                    == core // 8
                )
                assert (
                    int(division.core_id_to_work_slice[row].xreplace({_CORE_ID: core}))
                    == core % 8
                )
    assert prep.dep_device_coordinates == coordinates
