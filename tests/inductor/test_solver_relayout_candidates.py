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

"""Per-division-pair relayout candidate pricing for the CP-SAT solver.

Pins ``solver_relayout_pair_price`` (the per-pair gate + price the CP-SAT
candidate tables are built from) and ``governing_run_split`` (the shared
geometry rule) against the same known views and fitted-law rows the reporting
path is pinned to, so the enumeration path and the reporting path cannot
drift apart.
"""

import math
from collections import Counter
from types import SimpleNamespace

import pytest
from sympy import Eq, Mod, Piecewise, Symbol, floor

from torch_spyre._inductor.cost_model import OpFeatures, relayout_ns
from torch_spyre._inductor.cost_features import governing_run_split
from torch_spyre._inductor.loop_node import LoopNode
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.pass_utils import PerCoreView
from torch_spyre._inductor.scratchpad import lx_relayout
from torch_spyre._inductor.optimizer.relayout_edges import intern_view_group
from torch_spyre._inductor import config
from torch_spyre._inductor.core_mapping import CompletedReduction
from torch_spyre._inductor.scratchpad.lx_relayout import (
    completed_reduction_pair_price,
    core_domain_rejection,
    grouped_gather_rejection,
    RelayoutCandidate,
    solver_relayout_pair_price,
)

_CORE_ID = Symbol("core_id")


def solver_relayout_pair_cost(*args, **kwargs):
    """The price the solver offers, or ``None``: what an ordinary pair is worth
    to the enumeration. A pair that cannot be built, and a price outside the
    fitted range, both give ``None``; ``solver_relayout_pair_price`` keeps them
    apart."""
    price = solver_relayout_pair_price(*args, **kwargs)
    return price.ns if price is not None and price.fitted else None


# Logical [8, 256, 512] fp16 commits device layout [256, 8, 8, 64]: an M hint
# splits device dim 0, a B hint splits dim 2 (see lx_relayout_cost.md). These
# are the two views of the canonical measured configuration: producer
# {B:4, M:2} against consumer {B:2, M:4} on 8 cores.
_DEVICE_DIMS = [256, 8, 8, 64]
# Views carry their physical core count explicitly, as production views built
# by work_division_from_view do; the committed gate rejects views that omit it.
_SRC = PerCoreView(
    ((0, 2), (2, 4)),
    ((0, floor(_CORE_ID / 4)), (2, Mod(_CORE_ID, 4))),
    num_cores=8,
)
_DST = PerCoreView(
    ((0, 4), (2, 2)),
    ((0, floor(_CORE_ID / 2)), (2, Mod(_CORE_ID, 2))),
    num_cores=8,
)
_OUT_ELEMS = 256 * 8 * 8 * 64  # 2.10 MB at fp16
_DTYPE_BYTES = 2


def test_governing_run_split_picks_the_finer_view():
    # Source: innermost split dim 2, (8//4)*64 = 128 elems (256 B), split 4.
    # Destination: (8//2)*64 = 256 elems (512 B), split 2. Source governs.
    assert governing_run_split(_SRC, _DST, _DEVICE_DIMS) == (128, 4)
    # Direction-symmetric, as the law requires.
    assert governing_run_split(_DST, _SRC, _DEVICE_DIMS) == (128, 4)


@pytest.mark.parametrize("kind", ["canonical", "full_replica"])
def test_pair_cost_reproduces_the_canonical_row(kind, monkeypatch):
    # The 2.10 MB / 8 cores / run 256 B / split 4 row: direct measurement
    # 8.721 us, model 8.778 us. The enumeration price must be the same number
    # the reporting path produces (one law, two callers).
    from torch._inductor.virtualized import V

    from torch_spyre._inductor import cost_features as dcm

    source, destination, dims, expected = _SRC, _DST, _DEVICE_DIMS, 8778
    if kind == "full_replica":
        source = PerCoreView(((1, 2),), ((1, _CORE_ID),), num_cores=2)
        destination = PerCoreView((), (), num_cores=32)
        dims, expected = [2, 8, 128, 64], 484.79948811700183
    elems = math.prod(dims)
    cost = solver_relayout_pair_cost(
        source,
        destination,
        source.num_cores,
        dims,
        elems,
        _DTYPE_BYTES,
        destination_num_cores=destination.num_cores,
    )
    assert cost == pytest.approx(expected, rel=0.01)

    # Exercise the reporting extractor, not a second hand-written feature vector.
    # The full replica's iteration split differs from both physical domains.
    plan = lx_relayout.LXRelayoutPlan(
        "source", ("consumer",), source, destination, source.num_cores
    )
    graph = SimpleNamespace(
        _spyre_lx_relayout_copies={plan.edge: ("copy", plan)},
        graph_input_names=[],
        get_output_names=lambda: [],
    )
    layout = SimpleNamespace(
        allocation={"lx": 0}, device_layout=SimpleNamespace(device_size=dims)
    )
    op = SimpleNamespace(
        name="copy",
        get_name=lambda: "copy",
        get_operation_name=lambda: "copy_op",
        get_layout=lambda: layout,
        get_size=lambda: dims,
        get_dtype=lambda: SimpleNamespace(itemsize=2),
    )
    monkeypatch.setattr(
        dcm,
        "_resolved_work_slices",
        lambda *args: {Symbol("copy_loop"): destination.split_product},
    )
    with V.set_graph_handler(graph):
        reported = dcm.extract_op_features(op)
    assert reported.is_lx_relayout
    assert reported.cores == destination.split_product
    assert reported.relayout_cores == min(source.num_cores, destination.num_cores)
    assert relayout_ns(reported) == pytest.approx(cost, rel=1e-12)
    # Direction does not enter (measured: 8.721 vs 8.701 us reversed).
    reverse = solver_relayout_pair_cost(
        destination,
        source,
        destination.num_cores,
        dims,
        elems,
        _DTYPE_BYTES,
        destination_num_cores=source.num_cores,
    )
    if kind == "full_replica":
        assert reverse is None  # A replicated source is still unsupported.
    else:
        assert reverse == pytest.approx(cost, rel=1e-9)


def test_equal_views_are_not_a_relayout():
    # An equal pair belongs to cd_parent_matches (free residency), never here.
    assert (
        solver_relayout_pair_cost(_SRC, _SRC, 8, _DEVICE_DIMS, _OUT_ELEMS, _DTYPE_BYTES)
        is None
    )


def test_grouped_gather_is_priced_like_a_permutation_of_the_same_tensor():
    # Destination with 4 distinct owners on 8 cores is a grouped gather
    # (#3440): each destination slice is assembled from two source slices and
    # held by two cores. The sweep measured the grouped shuffle at or below the
    # permutation law, so it is priced by that law on the finer side's geometry,
    # exactly as a permutation between the same two views would be.
    grouped = PerCoreView(((2, 4),), ((2, Mod(_CORE_ID, 4)),), num_cores=8)
    cost = solver_relayout_pair_cost(
        _SRC, grouped, 8, _DEVICE_DIMS, _OUT_ELEMS, _DTYPE_BYTES
    )
    assert cost is not None and cost > 0
    run, split = governing_run_split(_SRC, grouped, _DEVICE_DIMS)
    assert (run, split) == governing_run_split(_SRC, _SRC, _DEVICE_DIMS), (
        "the source is the finer side of a gather and governs the price"
    )
    assert cost == solver_relayout_pair_cost(
        _SRC, _DST, 8, _DEVICE_DIMS, _OUT_ELEMS, _DTYPE_BYTES
    ), "same tensor, same cores, same governing geometry: same price"


@pytest.mark.parametrize("source_cores", [2, 8])
def test_broadcast_report_uses_the_solver_price_domain(source_cores):
    from dataclasses import replace

    from torch._inductor.virtualized import V

    from torch_spyre._inductor import cost_features as dcm

    source = PerCoreView(((0, source_cores),), ((0, _CORE_ID),), num_cores=source_cores)
    destination = PerCoreView(((0, 2),), ((0, Mod(_CORE_ID, 2)),), num_cores=8)
    # Each of the two destination pieces is held by four cores.
    plan = lx_relayout.LXRelayoutPlan(
        "source", ("consumer",), source, destination, source_cores
    )
    graph = SimpleNamespace(_spyre_lx_relayout_copies={plan.edge: ("copy", plan)})
    with V.set_graph_handler(graph):
        reported = dcm._relayout_features(
            SimpleNamespace(get_name=lambda: "copy"), [64], 2
        )

    assert reported is not None
    assert reported.relayout_cores == source_cores
    price = relayout_ns(reported)
    old_execution_domain = relayout_ns(replace(reported, cores=8, relayout_cores=0))
    assert price > 0
    assert price == pytest.approx(old_execution_domain * 8 / source_cores)
    solver_price = solver_relayout_pair_cost(
        source, destination, source_cores, [64], 64, 2, destination_num_cores=8
    )
    assert solver_price == pytest.approx(price)


@pytest.mark.parametrize("fragments", [8, 10, 11, 16])
def test_gather_fanin_respects_shuffle_register_budget(fragments):
    # A row/column split feeding a row-only matmul view. The innermost
    # physical split is only two, within the cost law's fitted range, while
    # each destination gathers `fragments` columns. Gemma's 10-way gather
    # fails Deeptools register initialization if admitted here.
    cores = 2 * fragments
    source = PerCoreView(
        ((0, fragments), (1, 2)),
        ((0, floor(_CORE_ID / 2)), (1, Mod(_CORE_ID, 2))),
        num_cores=cores,
    )
    destination = PerCoreView(((1, 2),), ((1, Mod(_CORE_ID, 2)),), num_cores=cores)
    dims = [4 * fragments, 256, 64]
    assert governing_run_split(source, destination, dims)[1] == 2
    supported = fragments <= 8
    assert (
        lx_relayout.movement_supported(source, destination, cores, cores) == supported
    )
    cost = solver_relayout_pair_cost(
        source, destination, cores, dims, 4 * fragments * 256 * 64, 2
    )
    assert (cost is not None) == supported


# A row-split normalization's fp16 output on 32 cores: logical [1, 512, 4096]
# in the stick-outer device layout [1, 64 stick columns, 512 rows, 64]. Its row
# reduction needs whole rows on a core, so each core owns 16 rows of every stick
# column: a run of 16 * 64 elements, governing split 32.
_NORM_DIMS = [1, 64, 512, 64]
_NORM_ELEMS = 64 * 512 * 64
_ROWS32 = PerCoreView(((2, 32),), ((2, _CORE_ID),), num_cores=32)
# An 8 x 4 tile of the same tensor on the same 32 cores (8 row groups, 4 stick
# column groups): a complete partition, so moving to it is a permutation.
_TILE8X4 = PerCoreView(
    ((1, 4), (2, 8)),
    ((1, floor(_CORE_ID / 8)), (2, Mod(_CORE_ID, 8))),
    num_cores=32,
)


def _law(run_elems, split, out_elems=_NORM_ELEMS, cores=32):
    return relayout_ns(
        OpFeatures(
            name="lx_relayout",
            is_reduction=False,
            out_elems=out_elems,
            cores=cores,
            dtype_bytes=_DTYPE_BYTES,
            args=[],
            is_lx_relayout=True,
            relayout_run_elems=run_elems,
            relayout_split=split,
        )
    )


@pytest.mark.parametrize("groups", [4, 8])
def test_split_past_fitted_range_is_declined_not_clamped(groups):
    # A GROUPED movement keeps the old range [2, 8]: the law is fitted on
    # permutations, and a gather into a matmul's replicated operand measured
    # 1.8-16x above it at every split. Here the row-split producer feeds the
    # x view of a `groups` x (32 / groups) x 1 matmul cut: each row slice is held
    # by 32 / groups cores (fan-in 4 or 8), governing split 32. The emitter can
    # move it (movement_supported admits it), but the solver must not OFFER it
    # at a price the law was not fitted for, so the pair is declined outright.
    destination = PerCoreView(
        ((2, groups),), ((2, Mod(_CORE_ID, groups)),), num_cores=32
    )
    assert governing_run_split(_ROWS32, destination, _NORM_DIMS) == (1024, 32)
    assert lx_relayout.movement_supported(_ROWS32, destination, 32, 32)
    assert (
        solver_relayout_pair_cost(
            _ROWS32, destination, 32, _NORM_DIMS, _NORM_ELEMS, _DTYPE_BYTES
        )
        is None
    )
    # The pair is legal and priced; only the price is outside the fitted range.
    price = solver_relayout_pair_price(
        _ROWS32, destination, 32, _NORM_DIMS, _NORM_ELEMS, _DTYPE_BYTES
    )
    assert price is not None and not price.fitted
    assert price.ns > 0


def test_a_completed_reduction_copy_with_a_route_is_priced_as_unfitted():
    """No route, no copy; a route always has a price, marked unfitted."""
    source = PerCoreView(((0, 4),), ((0, floor(_CORE_ID / 2)),), num_cores=8)
    reduction = CompletedReduction(2, tuple(core % 2 for core in range(8)))
    dims = [4 * 64, 64]
    elems = math.prod(dims)
    for destination in (
        PerCoreView(((0, 2),), ((0, _CORE_ID),), num_cores=2),
        PerCoreView((), (), num_cores=8),
        PerCoreView(((0, 4),), ((0, floor(_CORE_ID / 2)),), num_cores=8),
    ):
        price = completed_reduction_pair_price(
            source,
            destination,
            reduction,
            8,
            dims,
            elems,
            _DTYPE_BYTES,
            destination_num_cores=destination.num_cores,
        )
        assert price is not None and not price.fitted and price.ns > 0
    # A core count that neither divides nor is divided by the producer's: no route.
    unroutable = PerCoreView(((0, 3),), ((0, _CORE_ID),), num_cores=3)
    assert (
        completed_reduction_pair_price(
            source,
            unroutable,
            reduction,
            8,
            dims,
            elems,
            _DTYPE_BYTES,
            destination_num_cores=3,
        )
        is None
    )


def test_split_product_must_equal_core_count():
    # solver_relayout_movement_supported requires split products equal to num_cores on
    # BOTH sides: the canonical pair (products 8) cannot host a permutation on
    # a 4-core solve. (A view whose slot expression is out of range for
    # num_cores is a caller error, not a declined pair - the allocator's
    # cores_used equality gate guarantees views are built for num_cores
    # before pricing.) The views omit their physical count so the split-product
    # gate, not the ownership-domain check, is what declines the pair.
    src = PerCoreView(_SRC.work_slice_dims, _SRC.core_to_slot)
    dst = PerCoreView(_DST.work_slice_dims, _DST.core_to_slot)
    assert (
        solver_relayout_pair_cost(src, dst, 4, _DEVICE_DIMS, _OUT_ELEMS, _DTYPE_BYTES)
        is None
    )


def _loop_info(group):
    """A real one-record loop stamp for the loop group path ``group``."""
    from torch_spyre._inductor.loop_node import LoopMember

    return LoopMember(
        loop_group_id=group,
        loop_count=[4] * len(group),
        loop_tiled_dims=[[0]] * len(group),
    )


@config.patch({"lx_same_tile_group_relayout": True})
def test_coarse_tiled_endpoints_are_declined_at_the_edge_gate():
    """Cross-group endpoints must stop before any layout inspection.

    Real sibling and nested group IDs pin exact scope equality. Recording
    layout properties distinguish this gate from later layout rejection;
    untiled and equal-group controls must reach that later check.
    """
    from torch._inductor.ir import ComputedBuffer

    from torch_spyre._inductor.loop_node import LoopMember
    from torch_spyre._inductor.scratchpad.lx_relayout import (
        solver_relayout_edge_context,
    )

    def tiled(group):
        return LoopMember(
            loop_group_id=group,
            loop_count=[4] * len(group),
            loop_tiled_dims=[[0]] * len(group),
        )

    def probe(loop_member):
        class _Probe(ComputedBuffer):
            layout_accessed = False

            @property
            def layout(self):
                type(self).layout_accessed = True

        obj = _Probe.__new__(_Probe)
        obj.loop_member = loop_member
        return obj

    rejected = [
        (tiled((0,)), None),
        (None, tiled((0,))),
        (tiled((0,)), tiled((1,))),
        (tiled((0,)), tiled((0, 1))),
        (tiled((0, 1)), tiled((0,))),
        (tiled((0, 1)), tiled((0, 2))),
    ]
    # No graph: the loop-info and layout checks precede its first use.
    for prod_info, cons_info in rejected:
        prod, cons = probe(prod_info), probe(cons_info)
        program = LoopProgram([prod, cons], input_names=())
        assert (
            solver_relayout_edge_context(None, prod, cons, "buf0", {}, program=program)
            is None
        )
        assert not type(prod).layout_accessed and not type(cons).layout_accessed, (
            "a cross-group endpoint reached checks past the loop_member gate"
        )

    # Distinct metadata objects with equal IDs must also pass the scope gate.
    for prod_info, cons_info in [
        (None, None),
        (tiled((0,)), tiled((0,))),
        (tiled((0, 1)), tiled((0, 1))),
    ]:
        prod, cons = probe(prod_info), probe(cons_info)
        program = LoopProgram([prod, cons], input_names=())
        assert (
            solver_relayout_edge_context(None, prod, cons, "buf0", {}, program=program)
            is None
        )
        assert type(prod).layout_accessed


# --- Solver gate vs committed gate ------------------------------------------
#
# The solver prices candidates before divisions exist, so it cannot call the
# committed path's gates; it mirrors them. The committed movement gate is being
# rewritten (#4284 replaces ``_compatible_partitions`` with
# ``movement_supported``; #3440 widens it to grouped gathers and broadcasts).
# The solver's gate must stay "never looser": everything it admits, the
# committed gate admits too, and the shapes the fitted law does not cover are
# declined whatever the committed gate says.


# Two owners replicated over eight cores (a broadcast source), and the same
# ownership as _SRC's dim-2 quarter spelled two ways over four cores.
_TWO_OWNERS_ON_8 = PerCoreView(((2, 2),), ((2, Mod(_CORE_ID, 2)),), num_cores=8)
_QUARTER_PLAIN = PerCoreView(((2, 4),), ((2, _CORE_ID),), num_cores=4)
_QUARTER_MOD = PerCoreView(((2, 4),), ((2, Mod(_CORE_ID, 4)),), num_cores=4)
_HALF_ON_4 = PerCoreView(
    ((0, 2), (2, 2)), ((0, floor(_CORE_ID / 2)), (2, Mod(_CORE_ID, 2))), num_cores=4
)


def test_same_ownership_in_two_spellings_is_not_a_relayout():
    """``core_id`` and ``core_id % 4`` name the same owners over four cores
    (#4283). Structural equality would call that movement; ownership equality
    must not, at every place the solver path compares views."""
    dims = [256, 8, 4, 64]
    assert _QUARTER_PLAIN != _QUARTER_MOD  # structurally distinct ...
    assert _QUARTER_PLAIN.same_partition(_QUARTER_MOD)  # ... same owners
    assert (
        solver_relayout_pair_cost(
            _QUARTER_PLAIN, _QUARTER_MOD, 4, dims, 256 * 8 * 4 * 64, _DTYPE_BYTES
        )
        is None
    )
    with pytest.raises(ValueError, match="equal"):
        RelayoutCandidate(
            parent="buf0",
            consumer="buf1",
            source_division=0,
            consumer_division=1,
            group=0,
            source_view=_QUARTER_PLAIN,
            destination_view=_QUARTER_MOD,
            cost_ns=1.0,
            source_footprint_bytes=1,
            destination_footprint_bytes=1,
        )


def test_unsupported_relayout_transition_reason_is_named_directly():
    """_unsupported_relayout_transition_reason takes the two work divisions
    the planner projected from the source and destination per-core views, not
    the views themselves. When both spell the same owners (same_ownership),
    the identity-copy emitter would lower the relayout as a plain identity
    with no cross-core movement, so the planner refuses it with the
    "collapse" reason; a genuinely different division is accepted. Named
    directly here rather than only reached through the "collapsed" reader
    case elsewhere."""

    from torch_spyre._inductor.op_spec import TensorWorkDivision

    x = Symbol("x")
    same = TensorWorkDivision({x: 4}, {x: Mod(_CORE_ID, 4)}, num_cores=4)
    same_again = TensorWorkDivision(
        {x: 4}, {x: Mod(_CORE_ID + 4, 4)}, num_cores=4
    )  # a different spelling of the same owners
    different = TensorWorkDivision({x: 2}, {x: Mod(_CORE_ID, 2)}, num_cores=4)

    assert same.same_ownership(same_again)
    assert not same.same_ownership(different)
    assert (
        lx_relayout._unsupported_relayout_transition_reason(same, same_again)
        == "cannot emit: distinct physical ownerships collapse to the same "
        "logical work division"
    )
    assert lx_relayout._unsupported_relayout_transition_reason(same, different) is None


def test_candidate_without_a_measured_span_is_rejected():
    """The committed path declines a relayout whose span it cannot measure
    (#3440); the solver path must not carry such a candidate into a solve,
    where a zero-sized copy would place for free."""
    with pytest.raises(ValueError, match="no measured span"):
        RelayoutCandidate(
            parent="buf0",
            consumer="buf1",
            source_division=0,
            consumer_division=1,
            group=0,
            source_view=_SRC,
            destination_view=_DST,
            cost_ns=1.0,
            source_footprint_bytes=128,
            destination_footprint_bytes=0,
        )


# Two complete column slices on 2 cores, each fed to four of 8 destination cores
# (#3440's "larger domain" broadcast case), and the same ownership described on
# a core domain that is not the transfer's.
_TWO_ON_2 = PerCoreView(((0, 2),), ((0, Mod(_CORE_ID, 2)),), num_cores=2)
_FOUR_ON_8 = PerCoreView(
    ((0, 4),),
    (
        (
            0,
            Piecewise(
                (0, Eq(_CORE_ID, 0)), (1, _CORE_ID < 4), (2, Eq(_CORE_ID, 4)), (3, True)
            ),
        ),
    ),
    num_cores=8,
)
_TWO_ON_4 = PerCoreView(((0, 2),), ((0, Mod(_CORE_ID, 2)),), num_cores=4)
_TWO_ON_32 = PerCoreView(((0, 2),), ((0, floor(_CORE_ID / 16)),), num_cores=32)


def test_broadcast_to_a_larger_core_domain_is_admitted_and_priced():
    """A broadcast crosses core counts; the price takes the destination's for
    the gate and prices on the SOURCE's cores: the law's per-core bytes are then
    the source slice, which is what every destination core receives, and the
    sweep found broadcast time flat in fan-out."""
    assert lx_relayout.movement_supported(_TWO_ON_2, _FOUR_ON_8, 2, 8)
    dims = [256, 8, 8, 64]
    cost = solver_relayout_pair_cost(
        _TWO_ON_2, _FOUR_ON_8, 2, dims, 256 * 8 * 8 * 64, 2, destination_num_cores=8
    )
    assert cost is not None and cost > 0
    # Ownership described on another core domain than the transfer: declined.
    assert not lx_relayout.movement_supported(_TWO_ON_4, _TWO_ON_32, 2, 32)
    assert (
        solver_relayout_pair_cost(
            _TWO_ON_4,
            _TWO_ON_32,
            2,
            dims,
            256 * 8 * 8 * 64,
            2,
            destination_num_cores=32,
        )
        is None
    )


@pytest.mark.parametrize("fragments", [4, 8, 16])
def test_complete_partition_expansion_respects_fanin(fragments):
    """Complete 16-to-32 repartitions reach the fan-in guard, including eight."""
    source = PerCoreView(((0, 16),), ((0, _CORE_ID),), num_cores=16)
    rows = 16 // fragments
    destination = PerCoreView(
        ((0, rows), (1, 2 * fragments)),
        ((0, Mod(_CORE_ID, rows)), (1, floor(_CORE_ID / rows))),
        num_cores=32,
    )
    edges = lx_relayout.transfer_edges(
        dict(source.work_slice_dims),
        dict(destination.work_slice_dims),
        lx_relayout._core_slices(source, 16),
        lx_relayout._core_slices(destination, 32),
    )
    assert destination.split_product == 32
    assert set(Counter(src for src, _ in edges).values()) == {2 * fragments}
    assert set(Counter(dst for _, dst in edges).values()) == {fragments}
    assert lx_relayout.movement_supported(source, destination, 16, 32) == (
        fragments <= 8
    )


@pytest.mark.parametrize("columns,supported", [(8, True), (4, False)])
def test_expansion_rejects_replicated_multisource_destination(columns, supported):
    """Replication cannot use the complete-destination gather exception."""
    source = PerCoreView(((0, 16),), ((0, _CORE_ID),), num_cores=16)
    destination = PerCoreView(
        ((0, 4), (1, columns)),
        ((0, Mod(_CORE_ID, 4)), (1, Mod(floor(_CORE_ID / 4), columns))),
        num_cores=32,
    )
    edges = lx_relayout.transfer_edges(
        dict(source.work_slice_dims),
        dict(destination.work_slice_dims),
        lx_relayout._core_slices(source, 16),
        lx_relayout._core_slices(destination, 32),
    )
    # Both geometries pass uniformity and the register budget; only the
    # rejected arm has replicated destination slices (16 slices on 32 cores).
    assert set(Counter(src for src, _ in edges).values()) == {8}
    assert set(Counter(dst for _, dst in edges).values()) == {4}
    assert destination.split_product == 4 * columns
    assert lx_relayout.movement_supported(source, destination, 16, 32) == supported


@pytest.mark.parametrize("balanced", [True, False])
def test_expansion_rejects_nonuniform_fanout(balanced):
    """Keep coverage and fan-in valid while changing only source fan-out."""
    # Four slices on eight cores use the existing replicated-broadcast path.
    # This checks its shared fan-out guard, not the complete-destination arm.
    destination = PerCoreView(
        ((0, 4),),
        (
            (
                0,
                Piecewise(
                    (0, Eq(_CORE_ID, 0)),
                    (1, _CORE_ID < (4 if balanced else 3)),
                    (2, Eq(_CORE_ID, 4 if balanced else 3)),
                    (3, True),
                ),
            ),
        ),
        num_cores=8,
    )
    source_map = lx_relayout._core_slices(_TWO_ON_2, 2)
    destination_map = lx_relayout._core_slices(destination, 8)
    assert {row[0] for row in destination_map.values()} == {0, 1, 2, 3}
    edges = lx_relayout.transfer_edges(
        dict(_TWO_ON_2.work_slice_dims),
        dict(destination.work_slice_dims),
        source_map,
        destination_map,
    )
    assert set(Counter(dst for _, dst in edges).values()) == {1}
    assert Counter(src for src, _ in edges) == (
        {0: 4, 1: 4} if balanced else {0: 3, 1: 5}
    )
    assert lx_relayout.movement_supported(_TWO_ON_2, destination, 2, 8) == balanced


@pytest.mark.parametrize("balanced", [True, False])
def test_complete_destination_rejects_nonuniform_fanout(balanced):
    source = PerCoreView(((0, 4),), ((0, _CORE_ID),), num_cores=4)
    rows, columns = (4, 3) if balanced else (3, 4)
    destination = PerCoreView(
        ((0, rows), (1, columns)),
        ((0, floor(_CORE_ID / columns)), (1, Mod(_CORE_ID, columns))),
        num_cores=12,
    )
    edges = lx_relayout.transfer_edges(
        dict(source.work_slice_dims),
        dict(destination.work_slice_dims),
        lx_relayout._core_slices(source, 4),
        lx_relayout._core_slices(destination, 12),
    )
    assert destination.split_product == destination.num_cores == 12
    assert (
        len(
            {
                tuple(row.items())
                for row in lx_relayout._core_slices(destination, 12).values()
            }
        )
        == 12
    )
    assert set(Counter(dst for _, dst in edges).values()) == ({1} if balanced else {2})
    assert Counter(src for src, _ in edges) == (
        {0: 3, 1: 3, 2: 3, 3: 3} if balanced else {0: 4, 1: 8, 2: 8, 3: 4}
    )
    assert lx_relayout.movement_supported(source, destination, 4, 12) == balanced


def test_destination_views_are_interned_by_ownership():
    """Two consumers whose candidates land on the same physical view of one
    parent must share ONE group (one shuffle serves both), even when the two
    views spell the slot expression differently."""
    groups: dict = {}
    assert intern_view_group(groups, _QUARTER_PLAIN) == 0
    assert intern_view_group(groups, _QUARTER_MOD) == 0  # same owners -> same group
    assert intern_view_group(groups, _HALF_ON_4) == 1  # different owners -> new group
    assert intern_view_group(groups, _QUARTER_PLAIN) == 0
    # Keyed by physical ownership, which both spellings share.
    assert list(groups) == [_QUARTER_PLAIN.partition_key, _HALF_ON_4.partition_key]
    assert _QUARTER_MOD.partition_key == _QUARTER_PLAIN.partition_key


def test_consumer_rules_are_shared_by_the_enumeration_and_the_report(monkeypatch):
    """The consumer half of #3440's movement rules, one function per rule, used
    by the solver's enumeration and the reporting path alike: the core
    domains must be equal or the consumer must span every compute core, and a
    grouped gather (fewer destination owners than source cores) needs a matmul
    consumer, while a permutation or a broadcast destination does not."""
    matmul, pointwise = object(), object()
    monkeypatch.setattr(lx_relayout, "_is_matmul_op", lambda op: op is matmul)
    with config.patch({"sencores": 32}):
        assert core_domain_rejection(8, 8) is None
        assert core_domain_rejection(2, 32) is None
        assert core_domain_rejection(32, 8) is None
        assert "integral ratio" in core_domain_rejection(32, 12)
        assert "all compute cores" in core_domain_rejection(2, 16)
    grouped = PerCoreView(((2, 4),), ((2, Mod(_CORE_ID, 4)),), num_cores=8)
    assert grouped_gather_rejection(matmul, 8, grouped) is None
    assert "requires a matmul consumer" in grouped_gather_rejection(
        pointwise, 8, grouped
    )
    assert grouped_gather_rejection(pointwise, 8, _DST) is None  # a permutation
    complete = PerCoreView(((2, 4),), ((2, Mod(_CORE_ID, 4)),), num_cores=4)
    assert grouped_gather_rejection(pointwise, 8, complete) is None
    assert not lx_relayout.movement_supported(_DST, grouped, 8, 4)
    assert grouped_gather_rejection(pointwise, 2, _FOUR_ON_8) is None  # a broadcast


def _consumer(name, data=None, carry_of=None, loop_member=None):
    """An op for the consumer rule: its name, IR data, loop metadata and,
    for a carry's storage or update, the carry record."""
    from torch_spyre._inductor.loop_node import LoopCarryRecord

    op = SimpleNamespace(get_name=lambda: name, data=data, loop_member=loop_member)
    if carry_of is not None:
        op._loop_carry_record = LoopCarryRecord(
            storage_name=carry_of, update_name="buf_update"
        )
    return op


def _reduction(kind):
    import torch
    from torch._inductor.ir import Reduction, ReductionHint

    return Reduction(
        device=torch.device("cpu"),
        dtype=torch.float16,
        inner_fn=lambda index, rindex: None,
        ranges=[8],
        reduction_ranges=[4],
        reduction_type=kind,
        src_dtype=torch.float16,
        reduction_hint=ReductionHint.DEFAULT,
    )


def _pointwise(ranges=(8,)):
    import torch
    from torch._inductor.ir import Pointwise

    return Pointwise(
        device=torch.device("cpu"),
        dtype=torch.float16,
        inner_fn=lambda index: None,
        ranges=list(ranges),
    )


def _supported(producer, consumer):
    """The consumer rule under a program that holds just the two ops."""
    return lx_relayout._relayout_consumer_kind_supported(
        producer, consumer, program=LoopProgram([producer, consumer], input_names=())
    )


def test_a_sum_takes_a_relayout_only_from_a_loop_carry(monkeypatch):
    """The sum after a counted loop reads every core group's part of the
    loop's carry, so the solver may offer it a relayout copy. Another
    reduction kind, a sum inside a loop and a sum of any other producer keep
    the earlier answer (no relayout)."""
    from torch_spyre._inductor.loop_node import LoopMember

    matmul = _consumer("mm")
    monkeypatch.setattr(lx_relayout, "_is_matmul_op", lambda o: o is matmul)
    total = _consumer("sum", _reduction("sum"))
    pointwise = _consumer("mul", _pointwise())
    carry = _consumer("buf52", carry_of="buf52")
    update = _consumer("buf_update", carry_of="buf52")  # the record's other end
    plain = _consumer("buf7")
    one_loop = LoopMember(loop_group_id=(0,), loop_count=[4], loop_tiled_dims=[[]])
    supported = _supported
    assert supported(carry, total)
    assert not supported(plain, total)
    assert not supported(update, total)
    assert not supported(carry, _consumer("max", _reduction("max")))
    in_loop = _consumer("in_loop", _reduction("sum"), loop_member=one_loop)
    assert not supported(carry, in_loop)
    for producer in (carry, plain):
        assert supported(producer, pointwise)
        assert supported(producer, matmul)
    assert not supported(carry, _consumer("extern"))


def test_a_sum_the_program_puts_in_a_loop_takes_no_relayout():
    """The rule asks the program which loops the sum runs in, not
    ``loop_member``. A sum that has no ``loop_member`` but sits in a built
    loop body runs in the loop and takes no copy."""
    carry = _consumer("buf52", carry_of="buf52")
    in_loop = _consumer("in_loop", _reduction("sum"))
    after = _consumer("after", _reduction("sum"))
    assert in_loop.loop_member is None and after.loop_member is None
    program = LoopProgram(
        [carry, LoopNode("n0", [in_loop], induction=None, trip_count=4), after],
        input_names=(),
    )
    supported = lx_relayout._relayout_consumer_kind_supported
    assert not supported(carry, in_loop, program=program)
    assert supported(carry, after, program=program)


def test_a_post_loop_sum_of_a_carry_is_a_supported_consumer():
    """A sum with no loops in the program that reads carry storage."""
    carry = _consumer("buf52", carry_of="buf52")
    total = _consumer("sum", _reduction("sum"))
    program = LoopProgram(
        [LoopNode("n0", [_consumer("k")], induction=None, trip_count=4), carry, total],
        input_names=(),
    )
    assert program.loops_of(total) == ()
    assert lx_relayout._relayout_consumer_kind_supported(carry, total, program=program)


def _gate_end(name, gid=None, counts=None):
    """A ComputedBuffer that passes every edge check but the loop gate, with a
    ``loop_member`` for the loop group path ``gid`` when given."""
    import torch
    from torch._inductor.ir import ComputedBuffer
    from torch.spyre import SpyreTensorLayout

    from torch_spyre._inductor.ir import FixedTiledLayout
    from torch_spyre._inductor.loop_node import LoopMember

    size = [8, 64]
    layout = FixedTiledLayout(
        torch.device("cpu"),
        torch.float16,
        size,
        [64, 1],
        SpyreTensorLayout(size, torch.float16),
    )
    op = ComputedBuffer(name=name, layout=layout, data=_pointwise(size))
    if gid is not None:
        op.loop_member = LoopMember(
            loop_group_id=gid,
            loop_count=list(counts),
            loop_tiled_dims=[[] for _ in gid],
            loop_tiled_reduction_dims=[[] for _ in gid],
        )
    else:
        op.loop_member = None
    op.origins = []
    return op


def _reaches_the_consumer_rule(monkeypatch, ops, producer, consumer, place=None):
    """Whether ``solver_relayout_edge_context`` lets the edge past the loop
    gate, seen as a call of the next check, ``_relayout_consumer_kind_supported``
    (a stub that declines). ``ops`` are collapsed into built loop nodes first;
    ``place`` may then add an op to the built body."""
    from torch_spyre._inductor.loop_node import collapse

    graph = SimpleNamespace(operations=list(ops), graph_input_names=[])
    collapse(graph, inductions={})
    if place is not None:
        place(next(o for o in graph.operations if isinstance(o, LoopNode)))
    program = LoopProgram(graph.operations, input_names=())
    reached = []
    monkeypatch.setattr(lx_relayout, "_single_write", lambda op, name: object())
    monkeypatch.setattr(lx_relayout, "_is_activation_source", lambda *a: True)
    monkeypatch.setattr(lx_relayout, "origin_in_graph", lambda *a: object())
    monkeypatch.setattr(lx_relayout, "_supported_consumer_layout", lambda *a: True)
    monkeypatch.setattr(
        lx_relayout,
        "_relayout_consumer_kind_supported",
        lambda *args, **kwargs: reached.append(True),
    )
    with config.patch({"lx_same_tile_group_relayout": True}):
        context = lx_relayout.solver_relayout_edge_context(
            SimpleNamespace(graph=object()),
            producer,
            consumer,
            producer.get_name(),
            {},
            program=program,
        )
    assert context is None  # the stubbed consumer rule declines
    return bool(reached), program


def test_same_tile_group_needs_the_same_iteration(monkeypatch):
    """Two members of one nest at different depths do not run in the same
    iteration, so the gate stops them. Two members of one leaf loop pass it
    (the stubbed consumer rule after the gate is reached)."""
    deep, shallow = _gate_end("deep", (0, 0), [2, 4]), _gate_end("shallow", (0,), [2])
    reached, program = _reaches_the_consumer_rule(
        monkeypatch, [shallow, deep], shallow, deep
    )
    assert not reached
    assert not program.same_iteration(shallow, deep)
    a, b = _gate_end("a", (0,), [4]), _gate_end("b", (0,), [4])
    reached, program = _reaches_the_consumer_rule(monkeypatch, [a, b], a, b)
    assert reached and program.same_iteration(a, b)


def test_same_tile_group_refuses_a_non_member_in_the_body(monkeypatch):
    """An LX clone placed in a built body runs in the consumer's iteration
    (``program.same_iteration``), but it is no member of the loop: the
    membership guard stops it."""
    member, consumer = _gate_end("m", (0,), [4]), _gate_end("c", (0,), [4])
    clone = _gate_end("clone")

    def place(node):
        node.body.insert(0, clone)

    reached, program = _reaches_the_consumer_rule(
        monkeypatch, [member, consumer], clone, consumer, place
    )
    assert program.same_iteration(clone, consumer)
    assert not reached


def test_an_edge_needs_an_fx_origin_at_both_ends(monkeypatch):
    """GraphEditor puts the copy's FX node after the producer's and replaces
    it in each consumer's. A compiler-made buffer has no node in the lowering
    graph (the pre-loop copy of a caller-owned loop carry), so such an edge
    stops before the consumer rule, which gets the producer and the consumer."""
    import torch
    from torch._inductor.ir import ComputedBuffer
    from torch.fx import Graph
    from torch.spyre import SpyreTensorLayout

    from torch_spyre._inductor.ir import FixedTiledLayout

    fx_graph = Graph()
    local = fx_graph.placeholder("local")
    foreign = Graph().placeholder("foreign")
    size = [8, 64]

    def end(origins=(), origin_node=None):
        layout = FixedTiledLayout(
            torch.device("cpu"),
            torch.float16,
            size,
            [64, 1],
            SpyreTensorLayout(size, torch.float16),
        )
        op = ComputedBuffer(name="buf0", layout=layout, data=_pointwise(size))
        op.loop_member, op.origins, op.origin_node = None, list(origins), origin_node
        return op

    asked = []
    monkeypatch.setattr(lx_relayout, "_single_write", lambda op, name: object())
    monkeypatch.setattr(lx_relayout, "_is_activation_source", lambda *args: True)
    monkeypatch.setattr(lx_relayout, "_supported_consumer_layout", lambda *args: True)
    monkeypatch.setattr(
        lx_relayout,
        "_relayout_consumer_kind_supported",
        lambda producer, consumer, **kwargs: asked.append((producer, consumer)),
    )
    graph = SimpleNamespace(graph=fx_graph)

    def reaches_the_consumer_rule(producer, consumer):
        asked.clear()
        context = lx_relayout.solver_relayout_edge_context(
            graph,
            producer,
            consumer,
            "buf0",
            {},
            program=LoopProgram([producer, consumer], input_names=()),
        )
        assert context is None  # the stub of the consumer rule declines
        assert asked in ([], [(producer, consumer)])
        return bool(asked)

    assert reaches_the_consumer_rule(end([local]), end([local]))
    # GraphEditor takes the producer's origin in this graph, and a consumer's
    # origin_node as it is.
    assert reaches_the_consumer_rule(end([foreign, local]), end(origin_node=foreign))
    assert not reaches_the_consumer_rule(end(), end([local]))
    assert not reaches_the_consumer_rule(end([foreign]), end([local]))
    assert not reaches_the_consumer_rule(end([local]), end())
    assert not reaches_the_consumer_rule(end([local]), end([foreign]))


@pytest.mark.parametrize(
    "enabled,violation",
    [
        (True, violation)
        for violation in [
            None,
            "view_target",
            "internal_target",
            "late_producer",
            "lx_target",
            "cache_read",
            "direct_write",
            "mutation_name",
            "opaque_aliases",
            "other_write",
            "source_mutated",
            "source_aliased",
            "producer_alias",
            "tiled_consumer",
            "tiled_producer",
        ]
    ]
    + [(False, None)],
)
def test_persistent_scatter_requires_independent_immutable_source(
    monkeypatch, violation, enabled
):
    """Structural proof must reject alias/order violations before placement."""
    from types import SimpleNamespace
    from torch_spyre._inductor.scratchpad import utils as scratchpad_utils

    import torch
    from torch._inductor.ir import FixedLayout, InputBuffer, MutationLayoutSHOULDREMOVE
    from torch._inductor.virtualized import V

    class Pointwise(SimpleNamespace):
        pass

    class Fixed(SimpleNamespace):
        pass

    class Dep(SimpleNamespace):
        def is_indirect(self):
            return self.indirect

    source = SimpleNamespace(layout=Fixed(), get_name=lambda: "value")
    cache = InputBuffer(
        name="cache",
        layout=FixedLayout(device=torch.device("cpu"), dtype=torch.float16, size=[64]),
    )
    mutated = []
    with V.set_graph_handler(SimpleNamespace(mark_buffer_mutated=mutated.append)):
        mutation_layout = MutationLayoutSHOULDREMOVE(target=cache)
    assert mutated == ["cache"]
    cache.get_layout = lambda: Fixed(allocation={"hbm": 0})
    update = SimpleNamespace(
        layout=mutation_layout,
        data=Pointwise(),
        get_name=lambda: "update",
    )
    later = SimpleNamespace(get_name=lambda: "later")
    graph = SimpleNamespace(
        graph_inputs={"cache": cache}, operations=[source, update, later]
    )
    for op in graph.operations:
        op.get_mutation_names = lambda: ()
        op.get_inputs_that_alias_output = lambda: ()
        op.deps = SimpleNamespace(reads=[], writes=[])
    update.get_mutation_names = lambda: ("cache",)
    update.deps = SimpleNamespace(
        reads=[Dep(name="value", indirect=False), Dep(name="indices", indirect=False)],
        writes=[Dep(name="update", indirect=True)],
    )
    if violation == "view_target":
        update.layout.target = SimpleNamespace(data=cache)
    elif violation == "internal_target":
        graph.graph_inputs = {}
    elif violation == "lx_target":
        cache.get_layout = lambda: Fixed(allocation={"lx": 0})
    elif violation == "cache_read":
        update.deps.reads.append(Dep(name="cache", indirect=False))
    elif violation == "direct_write":
        update.deps.writes[0].indirect = False
    elif violation == "other_write":
        update.deps.writes.append(Dep(name="other", indirect=True))
    elif violation == "mutation_name":
        update.get_mutation_names = lambda: ("other",)
    elif violation == "source_mutated":
        later.get_mutation_names = lambda: ("value",)
    elif violation == "source_aliased":
        later.get_inputs_that_alias_output = lambda: ("value",)
    elif violation == "late_producer":
        graph.operations = [update, source, later]
    elif violation == "producer_alias":
        source.get_inputs_that_alias_output = lambda: ("external",)
    elif violation == "tiled_producer":
        source.loop_member = _loop_info((0,))
    elif violation == "tiled_consumer":
        update.loop_member = _loop_info((0,))
    elif violation == "opaque_aliases":

        def unknown():
            raise NotImplementedError

        later.get_inputs_that_alias_output = unknown
    monkeypatch.setattr(lx_relayout, "Pointwise", Pointwise)
    monkeypatch.setattr(lx_relayout, "FixedTiledLayout", Fixed)
    monkeypatch.setattr(lx_relayout, "MemoryDep", Dep)
    monkeypatch.setattr(lx_relayout, "_is_matmul_op", lambda op: op is source)
    monkeypatch.setattr(lx_relayout, "op_read_writes", lambda op: op.deps)
    monkeypatch.setattr(scratchpad_utils, "op_read_writes", lambda op: op.deps)
    with config.patch(lx_extended_ownership=enabled):
        assert lx_relayout._persistent_scatter_consumer(
            graph, source, update, "value"
        ) is (enabled and violation is None)


@pytest.mark.parametrize(
    "invalid", [None, "offset", "compact_stride", "inner_tail", "second_reader"]
)
def test_prefix_lx_contraction_requires_exact_backing_stride(invalid):
    from dataclasses import replace
    import torch
    from torch._inductor.dependencies import MemoryDep, ReadWrites
    from torch._inductor.ir import ComputedBuffer, Pointwise, Reduction
    from torch._inductor.runtime.hints import ReductionHint
    from torch.utils._ordered_set import OrderedSet
    from torch_spyre._C import ElementArrangement
    from torch_spyre._inductor.constants import BATCH_MATMUL_OP
    from torch_spyre._inductor.ir import FixedTiledLayout

    m, physical, logical, n = 512, 3328, 3200, 4096
    a, b, k = [Symbol(name, integer=True, nonnegative=True) for name in ("a", "b", "k")]
    stl = SimpleNamespace(
        device_size=[52, m, 64],
        stride_map=[64, physical, 1],
        elems_per_stick=lambda: 64,
        element_arrangement=ElementArrangement.STANDARD,
    )
    if invalid == "inner_tail":
        stl.device_size, stl.stride_map = [m, 52, 64], [physical, 64, 1]
    layout = FixedTiledLayout(
        torch.device("cpu"), torch.float16, [m, physical], [physical, 1], stl
    )
    source = ComputedBuffer(
        name="source",
        layout=layout,
        data=Pointwise(
            device=torch.device("cpu"),
            dtype=torch.float16,
            inner_fn=lambda idx: 0,
            ranges=[m, physical],
        ),
    )
    consumer = ComputedBuffer(
        name="down",
        layout=layout.unallocated_copy(),
        data=Reduction(
            device=torch.device("cpu"),
            dtype=torch.float16,
            src_dtype=torch.float16,
            inner_fn=lambda idx, red: (0, 0),
            ranges=[m, n],
            reduction_ranges=[logical],
            reduction_type=BATCH_MATMUL_OP,
            reduction_hint=ReductionHint.DEFAULT,
        ),
    )
    stride = logical if invalid == "compact_stride" else physical
    offset = 64 if invalid == "offset" else 0
    read = MemoryDep("source", stride * a + k + offset, (a, b, k), (m, n, logical))
    weight = MemoryDep("weight", logical * b + k, (a, b, k), (m, n, logical))
    write = MemoryDep("down", n * a + b, (a, b), (m, n))
    consumer.get_read_writes = lambda: ReadWrites(
        OrderedSet([read, weight]), OrderedSet([write]), OrderedSet()
    )
    axis = lx_relayout.prefix_lx_contraction_axis(source, consumer)
    assert axis == (0 if invalid in (None, "second_reader") else None)
    if invalid == "second_reader":
        other = replace(consumer, name="other", layout=layout.unallocated_copy())
        other.get_read_writes = lambda: ReadWrites(
            OrderedSet([read, weight]),
            OrderedSet([MemoryDep("other", n * a + b, (a, b), (m, n))]),
            OrderedSet(),
        )
        graph = SimpleNamespace(
            operations=[source, consumer],
            get_buffer=lambda name: source,
            get_output_names=lambda: [],
        )
        assert lx_relayout.prefix_lx_gather_source(graph, "source", [0, 1])
        graph.operations = [source, other]
        assert lx_relayout.prefix_lx_gather_source(graph, "source", [0, 1])
        graph.operations = [source, consumer, other]
        assert not lx_relayout.prefix_lx_gather_source(graph, "source", [0, 1, 2])


@pytest.mark.parametrize(
    "violation",
    [
        None,
        "source_alias",
        "aliasing_reader",
        "graph_output",
        "partial_scatter_read",
        "off",
    ],
)
def test_pointwise_scatter_materializer_admission(monkeypatch, violation):
    """A real pointwise producer must pass the new path and its safety guards."""
    import torch
    from torch._inductor.dependencies import MemoryDep, ReadWrites
    from torch._inductor.ir import (
        ComputedBuffer,
        FixedLayout,
        InputBuffer,
        MutationLayoutSHOULDREMOVE,
        Pointwise,
        Scatter,
    )
    from torch._inductor.sizevars import SizeVarAllocator
    from torch._inductor.virtualized import V, ops
    from torch.utils._ordered_set import OrderedSet
    from torch_spyre._C import ElementArrangement
    from torch_spyre._inductor.ir import FixedTiledLayout

    row, feature = [
        Symbol(name, integer=True, nonnegative=True) for name in ("row", "feature")
    ]
    indirect = Symbol("tmp0", integer=True)
    device, dtype = torch.device("cpu"), torch.float16

    def layout(rows):
        physical = SimpleNamespace(
            device_size=[2, rows, 64],
            stride_map=[64, 128, 1],
            device_dtype=dtype,
            element_arrangement=ElementArrangement.STANDARD,
            elems_per_stick=lambda: 64,
        )
        return FixedTiledLayout(device, dtype, [rows, 128], [128, 1], physical)

    parent = ComputedBuffer(
        name="parent",
        layout=layout(4),
        data=Pointwise(
            device=device, dtype=dtype, inner_fn=lambda index: 0, ranges=[4, 128]
        ),
    )
    source = ComputedBuffer(
        name="value",
        layout=layout(2),
        data=Pointwise(
            device=device,
            dtype=dtype,
            inner_fn=lambda index: ops.load("parent", 128 * (index[0] + 1) + index[1]),
            ranges=[2, 128],
        ),
    )
    cache = InputBuffer(
        name="cache", layout=FixedLayout(device, dtype, [4, 128], [128, 1])
    )
    indices = InputBuffer(
        name="indices", layout=FixedLayout(device, torch.int64, [2], [1])
    )
    mutations = set()
    with V.set_graph_handler(SimpleNamespace(mark_buffer_mutated=mutations.add)):
        update = ComputedBuffer(
            name="update",
            layout=MutationLayoutSHOULDREMOVE(cache),
            data=Scatter(
                device=device,
                dtype=dtype,
                ranges=[2, 128],
                inner_fn=lambda index: ops.load("value", 128 * index[0] + index[1]),
                output_indexer=lambda index: [
                    ops.indirect_indexing(
                        ops.load("indices", index[0]), 4, check=False
                    ),
                    index[1],
                ],
            ),
        )
    assert mutations == {"cache"}

    def dependencies(reads, write):
        return ReadWrites(OrderedSet(reads), OrderedSet([write]), OrderedSet())

    # Use explicit pre-scheduling dependencies to isolate the admission predicate.
    parent.get_read_writes = lambda: dependencies(
        [], MemoryDep("parent", 128 * row + feature, (row, feature), (4, 128))
    )
    source.get_read_writes = lambda: dependencies(
        [MemoryDep("parent", 128 * (row + 1) + feature, (row, feature), (2, 128))],
        MemoryDep("value", 128 * row + feature, (row, feature), (2, 128)),
    )
    reads = [
        MemoryDep("value", 128 * row + feature, (row, feature), (2, 128)),
        MemoryDep("indices", row, (row,), (2,)),
    ]
    update.get_read_writes = lambda: dependencies(
        reads,
        MemoryDep("update", 128 * indirect + feature, (row, feature), (2, 128)),
    )
    buffers = {op.get_name(): op for op in (parent, source, update, cache, indices)}
    graph = SimpleNamespace(
        sizevars=SizeVarAllocator(),
        operations=[parent, source, update],
        graph_inputs={"cache": cache, "indices": indices},
        get_buffer=buffers.__getitem__,
        try_get_buffer=buffers.get,
        get_output_names=lambda: [],
    )
    with (
        V.set_graph_handler(graph),
        config.patch(
            lx_planner_relayout=True, lx_extended_ownership=True, ktir_emitter=False
        ),
    ):
        assert not lx_relayout._is_matmul_op(source)
        assert lx_relayout.local_lx_subrange_geometry(graph, parent, source) == (
            (0, 1, 0),
            (2, 2, 64),
        )
        assert lx_relayout._pointwise_scatter_materializer(
            graph, source, update, "value"
        )
        assert lx_relayout._persistent_scatter_consumer(graph, source, update, "value")
        if violation == "source_alias":
            monkeypatch.setattr(
                source, "get_inputs_that_alias_output", lambda: ("external",)
            )
        elif violation == "aliasing_reader":
            other = ComputedBuffer(
                name="other",
                layout=layout(2),
                data=Pointwise(
                    device=device,
                    dtype=dtype,
                    ranges=[2, 128],
                    inner_fn=lambda index: ops.load("value", 128 * index[0] + index[1]),
                ),
            )
            other.get_read_writes = lambda: dependencies(
                [MemoryDep("value", 128 * row + feature, (row, feature), (2, 128))],
                MemoryDep("other", 128 * row + feature, (row, feature), (2, 128)),
            )
            graph.operations.append(other)
            # An immutable second reader is safe. An aliasing reader is not.
            assert lx_relayout._persistent_scatter_consumer(
                graph, source, update, "value"
            )
            monkeypatch.setattr(
                other, "get_inputs_that_alias_output", lambda: ("value",)
            )
        elif violation == "graph_output":
            graph.get_output_names = lambda: ["value"]
        elif violation == "partial_scatter_read":
            reads[0] = MemoryDep("value", 128 * row + feature, (row, feature), (1, 128))
            update.__dict__.pop("_ts_cached_read_writes", None)
        with config.patch(lx_extended_ownership=violation != "off"):
            assert lx_relayout._persistent_scatter_consumer(
                graph, source, update, "value"
            ) is (violation is None)


@pytest.mark.parametrize(
    "scheduled,violation",
    [
        (False, None),
        (True, None),
        (False, "extra_read"),
        (False, "partial_write"),
        (True, "unresolved_target"),
    ],
)
def test_direct_cache_snapshot_scatter_geometry(scheduled, violation):
    """Certify a real snapshot subrange without changing the cache mutation."""
    import torch
    from torch._inductor.dependencies import MemoryDep, ReadWrites
    from torch._inductor.ir import (
        ComputedBuffer,
        FixedLayout,
        InputBuffer,
        MutationLayoutSHOULDREMOVE,
        Pointwise,
        Scatter,
    )
    from torch._inductor.sizevars import SizeVarAllocator
    from torch._inductor.virtualized import V, ops
    from torch.utils._ordered_set import OrderedSet
    from torch_spyre._C import ElementArrangement
    from torch_spyre._inductor.ir import FixedTiledLayout

    row, feature = [
        Symbol(name, integer=True, nonnegative=True) for name in ("row", "feature")
    ]
    indirect = Symbol("tmp0", integer=True)
    device, dtype = torch.device("cpu"), torch.float16
    physical = SimpleNamespace(
        device_size=[2, 4, 64],
        stride_map=[64, 128, 1],
        device_dtype=dtype,
        element_arrangement=ElementArrangement.STANDARD,
        elems_per_stick=lambda: 64,
    )
    layout = FixedTiledLayout(device, dtype, [4, 128], [128, 1], physical)
    source = ComputedBuffer(
        name="snapshot",
        layout=layout,
        data=Pointwise(
            device=device,
            dtype=dtype,
            inner_fn=lambda idx: ops.load("cache", 128 * idx[0] + idx[1]),
            ranges=[4, 128],
        ),
    )
    cache = InputBuffer(
        name="cache", layout=FixedLayout(device, dtype, [4, 128], [128, 1])
    )
    indices = InputBuffer(
        name="indices", layout=FixedLayout(device, torch.int64, [2], [1])
    )
    with V.set_graph_handler(SimpleNamespace(mark_buffer_mutated=lambda name: None)):
        mutation = MutationLayoutSHOULDREMOVE(cache)
    update = ComputedBuffer(
        name="update",
        layout=layout.unallocated_copy() if scheduled else mutation,
        data=Scatter(
            device=device,
            dtype=dtype,
            ranges=[2, 128],
            inner_fn=lambda idx: ops.load("snapshot", 128 * (idx[0] + 1) + idx[1]),
            output_indexer=lambda idx: [
                ops.indirect_indexing(ops.load("indices", idx[0]), 4, check=False),
                idx[1],
            ],
        ),
    )

    def dependencies(reads, write):
        return ReadWrites(OrderedSet(reads), OrderedSet([write]), OrderedSet())

    written_rows = 3 if violation == "partial_write" else 4
    source.get_read_writes = lambda: dependencies(
        [MemoryDep("cache", 128 * row + feature, (row, feature), (4, 128))],
        MemoryDep("snapshot", 128 * row + feature, (row, feature), (written_rows, 128)),
    )
    reads = [
        MemoryDep("snapshot", 128 * (row + 1) + feature, (row, feature), (2, 128)),
        MemoryDep("indices", row, (row,), (2,)),
    ]
    if violation == "extra_read":
        reads.append(MemoryDep("other_tensor", row, (row,), (2,)))
    update.get_read_writes = lambda: dependencies(
        reads, MemoryDep("update", 128 * indirect + feature, (row, feature), (2, 128))
    )
    buffers = {op.get_name(): op for op in (source, update, cache, indices)}
    graph = SimpleNamespace(
        sizevars=SizeVarAllocator(),
        operations=[source, update],
        graph_inputs={"cache": cache, "indices": indices},
        get_buffer=buffers.__getitem__,
        try_get_buffer=buffers.get,
        get_output_names=lambda: [],
        scheduler=SimpleNamespace(
            mutation_real_name={
                "update": "missing" if violation == "unresolved_target" else "cache"
            }
        ),
    )
    with V.set_graph_handler(graph):
        if scheduled:
            assert not update.get_mutation_names()
        assert lx_relayout._persistent_scatter_storage_safe(
            graph, source, update, "snapshot"
        ) is (violation != "unresolved_target")
        assert lx_relayout._local_lx_scatter_geometry(graph, source, update) == (
            ((0, 1, 0), (2, 2, 64)) if violation is None else None
        )
        assert update.get_read_writes().reads == OrderedSet(reads)
        assert graph.operations == [source, update]


@pytest.mark.parametrize(
    "case", ["a_plain_reader", "reads_twice", "indirect_access", "matmul_one_input"]
)
def test_an_edge_is_declined_for_a_consumer_it_cannot_rewire(monkeypatch, case):
    """The solver's edge gate offers no relayout for a consumer that cannot
    legally be rewired onto the copy: one that reads the source more than once,
    reads through an indirect access, or is a matmul without exactly two inputs.
    A plain reader of the same edge is admitted."""
    source = SimpleNamespace(
        name="source",
        is_indirect=lambda: False,
        get_numel=lambda: 1024,
    )
    other = {
        "a_plain_reader": [],
        "reads_twice": [source],
        "indirect_access": [SimpleNamespace(name="idx", is_indirect=lambda: True)],
        "matmul_one_input": [],
    }[case]
    producer = SimpleNamespace(
        layout=SimpleNamespace(device_layout=SimpleNamespace(device_size=[32, 32])),
        get_name=lambda: "source",
        origins=(),
    )
    consumer = SimpleNamespace(get_name=lambda: "consumer", origins=())
    reads = [source, *other]
    m, n = Symbol("m"), Symbol("n")
    for name, value in {
        "ComputedBuffer": SimpleNamespace,
        "FixedTiledLayout": SimpleNamespace,
        "MemoryDep": SimpleNamespace,
    }.items():
        monkeypatch.setattr(lx_relayout, name, value)
    for name, value in {
        "is_looped": lambda op: False,
        "_single_write": lambda op, name: source,
        "_is_activation_source": lambda *a: True,
        "origin_in_graph": lambda *a: object(),
        "_supported_consumer_layout": lambda *a: True,
        "_relayout_consumer_kind_supported": lambda *a, **k: True,
        "op_read_writes": lambda op: SimpleNamespace(reads=reads, writes=[]),
        "_is_matmul_op": lambda op: case == "matmul_one_input",
        "is_partial_lx_read": lambda *a: False,
        "try_device_coordinates": lambda *a: [m, n],
        "iteration_space_from_op": lambda op: {m: 32, n: 32},
    }.items():
        monkeypatch.setattr(lx_relayout, name, value)
    program = LoopProgram([producer, consumer], input_names=())
    context = lx_relayout.solver_relayout_edge_context(
        SimpleNamespace(graph=None),
        producer,
        consumer,
        "source",
        {"source": producer},
        program=program,
    )
    assert (context is not None) == (case == "a_plain_reader")
