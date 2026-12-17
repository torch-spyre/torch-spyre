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


"""The placement solver's buffers built from the facts the optimization graph holds."""

from types import SimpleNamespace
from unittest import mock

import pytest
import sympy

from torch_spyre._inductor import config
from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.cost_model import CostParams
from torch_spyre._inductor.optimizer import relayout_edges
from torch_spyre._inductor.optimizer import buffer_reader as reader_module
from torch_spyre._inductor.optimizer import solver_inputs as solver_inputs_module
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.tiling import TileAxis, TileSpec
from torch_spyre._inductor.optimizer.solve_facts import (
    BufferFacts,
    CarryWrite,
    CloneConsumerRead,
    CloneReadEntry,
    DivisionMenu,
    DivisionOption,
    DivisionPairs,
    RelayoutEdge,
    RelayoutOption,
    RelayoutPricing,
    SolveFacts,
)
from torch_spyre._inductor.optimizer.solver_inputs import (
    carry_ownership,
    carry_read_pairs,
    eligible_clone_inputs,
    in_place_candidates,
    input_clone_divisions,
    op_buffer_names,
    placement_buffers,
    producer_division_pairs,
    relayout_edge_over_kept_divisions,
    residency_by_buffer,
)
from torch_spyre._inductor.scratchpad.allocator import CoOptimizingAllocator
from torch_spyre._inductor.scratchpad.lx_relayout import LXRelayoutPlan
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivisionAndTiling,
    CoreDivisionBuffer,
    relayout_copy_name,
)
from torch_spyre._inductor.scratchpad.ilp_solver_ortools import CpSatLayoutSolver

ROW, COLUMN = sympy.symbols("ROW COLUMN")


def graph_of(*buffers: tuple[str, BufferFacts]) -> SpyreOptimizationGraph:
    return SpyreOptimizationGraph(solve=SolveFacts(buffers=dict(buffers)))


def op(tick: int, **facts) -> BufferFacts:
    return BufferFacts(
        tick=tick,
        uses=(tick, tick + 1),
        lifetime=(tick, tick + 2),
        size_per_core=64,
        **facts,
    )


def test_buffers_are_the_ops_in_program_order_then_the_inputs():
    graph = graph_of(
        ("b", op(0)),
        ("a", op(1)),
        ("x", BufferFacts(uses=(0, 1), lifetime=(0, 2), size_per_core=32)),
    )
    buffers = placement_buffers(graph)
    assert [(b.name, b.first_use_is_read) for b in buffers] == [
        ("b", False),
        ("a", False),
        ("x", True),
    ]


def test_a_buffer_with_no_use_is_not_handed_over():
    graph = graph_of(("a", op(0)), ("unused", BufferFacts(size_per_core=32)))
    assert [b.name for b in placement_buffers(graph)] == ["a"]


def test_an_unsized_or_mismatched_buffer_has_no_footprint_and_keeps_its_reason():
    graph = graph_of(
        (
            "unsized",
            BufferFacts(
                tick=0,
                uses=(0, 1),
                lifetime=(0, 2),
                size_per_core=-1,
                residency_reason="unsized (no device layout)",
            ),
        ),
        (
            "mismatch",
            BufferFacts(
                tick=1,
                uses=(1, 2),
                lifetime=(1, 3),
                size_per_core=-8,
                residency_reason="core div mismatch: reader",
            ),
        ),
    )
    buffers = placement_buffers(graph)
    assert [(b.size, b.residency_reason) for b in buffers] == [
        (0, "unsized (no device layout)"),
        (0, "core div mismatch: reader"),
    ]


def test_the_buffer_copies_the_facts_it_may_edit():
    view = PerCoreView(((0, 2),), ((0, 0),), num_cores=2)
    facts = op(1, in_place_parents=("p", "q"), lx_view=view)
    (buffer,) = placement_buffers(graph_of(("c", facts)))
    assert buffer.in_place_parents == ["p", "q"]
    assert buffer.lifetime == (1, 3)
    assert buffer.lx_view is view
    buffer.in_place_parents.append("r")
    buffer.uses.append(9)
    assert facts.in_place_parents == ("p", "q")
    assert facts.uses == (1, 2)


def test_a_graph_built_without_a_read_has_no_solver_inputs():
    with pytest.raises(AssertionError, match="without a read"):
        placement_buffers(SpyreOptimizationGraph())


def relayout_plan(source: str, consumers: tuple[str, ...]) -> LXRelayoutPlan:
    view = PerCoreView(((0, 2),), ((0, 0),), num_cores=2)
    return LXRelayoutPlan(
        source_name=source,
        consumer_names=consumers,
        source_view=view,
        destination_view=view,
        source_footprint_bytes=64,
        destination_footprint_bytes=128,
        num_cores=2,
    )


def test_a_relayout_destination_sits_before_its_source_on_odd_half_ticks():
    graph = graph_of(("producer", op(0)), ("consumer", op(1)), ("s", op(0)))
    buffers = placement_buffers(graph, [relayout_plan("s", ("consumer",))])
    source = next(b for b in buffers if b.name == "s")
    (destination,) = source.paired_with
    assert buffers.index(destination) + 1 == buffers.index(source)
    assert source.uses == [1, 2]
    assert destination.uses == [2, 3]
    assert destination.size == 128


def test_a_relayout_of_a_barred_source_is_dropped():
    graph = graph_of(
        ("consumer", op(1)),
        ("s", op(0, residency_reason="barred")),
    )
    buffers = placement_buffers(graph, [relayout_plan("s", ("consumer",))])
    assert [b.name for b in buffers] == ["consumer", "s"]
    assert buffers[1].lx_relayout_plans == []


def test_a_tileable_op_takes_the_verdict_that_lifts_the_untiled_bar():
    graph = graph_of(
        (
            "a",
            op(
                0,
                residency_reason="no consumer reads it from LX",
                tiled_residency_reason=None,
            ),
        ),
        ("x", BufferFacts(uses=(0, 1), residency_reason="mutation target")),
    )
    assert residency_by_buffer(graph) == {"a": "no consumer reads it from LX"}
    assert residency_by_buffer(graph, {"a"}) == {"a": None}
    # The caller edits the verdicts it is given.
    residency_by_buffer(graph)["a"] = None
    assert residency_by_buffer(graph) == {"a": "no consumer reads it from LX"}


def test_candidates_and_clone_inputs_are_read_by_kind():
    graph = graph_of(
        ("b", op(0)),
        ("a", op(1, in_place_parents=("b",))),
        ("x", BufferFacts(uses=(0, 1))),
        ("y", BufferFacts(uses=(0, 1), residency_reason="mutation target")),
    )
    assert op_buffer_names(graph) == ["b", "a"]
    assert in_place_candidates(graph) == {"b": [], "a": ["b"]}
    assert eligible_clone_inputs(graph) == ["x"]


def graph_with_producers(producers) -> SpyreOptimizationGraph:
    return SpyreOptimizationGraph(
        solve=SolveFacts(pairs=DivisionPairs(producers=producers))
    )


def test_producer_pairs_come_in_the_order_of_the_reads_and_the_pairs_keep_theirs():
    graph = graph_with_producers({"c": {"a": ((1, 0), (0, 1), (0, 0)), "b": ((0, 0),)}})
    indices = {"a": [0, 1], "b": [0], "c": [0, 1]}
    # A producer read twice is one entry, at its first read.
    pairs = producer_division_pairs(
        graph, "c", ["b", "a", "b"], indices, {"a": None, "b": None}
    )
    assert list(pairs) == ["b", "a"]
    assert pairs["a"] == [(1, 0), (0, 1), (0, 0)]


def test_a_producer_that_may_not_reside_or_has_no_table_gets_no_pairs():
    graph = graph_with_producers({"c": {"a": ((0, 0),), "b": ((0, 0),)}})
    indices = {"a": [0], "b": [0], "c": [0], "d": [0]}
    barred = {"a": "spilled", "b": None, "d": None}
    pairs = producer_division_pairs(graph, "c", ["a", "b", "d", "x"], indices, barred)
    assert pairs == {"b": [(0, 0)]}


def test_pairs_over_a_union_menu_are_filtered_and_renumbered_to_what_the_solve_keeps():
    # The menu of "a" lists a pin last: entries 0 and 1 are chosen from and entry 2
    # is the pin. While the pin is pending the solve keeps 0 and 1; once it is
    # taken the solve keeps the pin alone, which is then its entry 0.
    table = ((0, 0), (1, 1), (2, 0), (2, 1))
    graph = graph_with_producers({"c": {"a": table}})
    pending = {"a": [0, 1], "c": [0, 1]}
    taken = {"a": [2], "c": [0, 1]}
    reside = {"a": None}
    assert producer_division_pairs(graph, "c", ["a"], pending, reside) == {
        "a": [(0, 0), (1, 1)]
    }
    assert producer_division_pairs(graph, "c", ["a"], taken, reside) == {
        "a": [(0, 0), (0, 1)]
    }


def graph_with_carries(writes, reads=None) -> SpyreOptimizationGraph:
    return SpyreOptimizationGraph(
        solve=SolveFacts(
            pairs=DivisionPairs(carry_writes=writes, carry_reads=reads or {})
        )
    )


def test_a_carry_update_and_its_writers_are_tied_to_the_storage_in_program_order():
    graph = graph_with_carries(
        {
            "copy_back": CarryWrite("s", False, True, ((1, 1),)),
            "upd": CarryWrite("s", True, True, ((0, 0), (1, 1))),
        }
    )
    indices = {"s": [0, 1], "upd": [0, 1], "copy_back": [0, 1]}
    carry = carry_ownership(graph, indices, {"s": None})
    # The update first, then the other writers; only the other writers are listed.
    assert list(carry.writer_pairs) == ["upd", "copy_back"]
    assert carry.writer_pairs["upd"] == ("s", [(0, 0), (1, 1)])
    assert carry.writers == {"s": ["copy_back"]}


def test_pairs_of_a_carry_write_follow_the_divisions_the_solve_keeps():
    graph = graph_with_carries({"upd": CarryWrite("s", True, True, ((0, 2), (1, 1)))})
    carry = carry_ownership(graph, {"s": [0, 1], "upd": [1, 2]}, {"s": None})
    assert carry.writer_pairs == {"upd": ("s", [(0, 1), (1, 0)])}


def test_an_update_without_an_ownership_edge_leaves_its_storage_in_hbm():
    graph = graph_with_carries({"upd": CarryWrite("s", True, True, None)})
    residency = {"s": None}
    carry = carry_ownership(graph, {"s": [0], "upd": [0]}, residency)
    assert carry.writer_pairs == {}
    assert residency["s"] == "loop carry update ownership unavailable"
    # A storage already barred keeps its own reason.
    residency = {"s": "spilled"}
    carry_ownership(graph, {"s": [0], "upd": [0]}, residency)
    assert residency["s"] == "spilled"


def test_a_writer_without_an_edge_takes_every_edge_on_its_storage_with_it():
    graph = graph_with_carries(
        {
            "upd": CarryWrite("s", True, True, ((0, 0),)),
            "copy_back": CarryWrite("s", False, True, ((0, 0),)),
            "no_edge": CarryWrite("s", False, True, None),
            "other": CarryWrite("t", False, True, ((0, 0),)),
        }
    )
    indices = {name: [0] for name in ("s", "t", "upd", "copy_back", "no_edge", "other")}
    residency = {"s": None, "t": None}
    with mock.patch.object(solver_inputs_module.logger, "warning") as warning:
        carry = carry_ownership(graph, indices, residency)
    assert carry.writer_pairs == {"other": ("t", [(0, 0)])}
    assert carry.writers == {"t": ["other"]}
    assert residency == {"s": "loop carry writer ownership unavailable", "t": None}
    warning.assert_called_once()
    assert warning.call_args.args[1:] == ("s", "no_edge")


def test_a_carry_read_comes_in_the_order_of_its_reads_for_kept_storages_only():
    graph = graph_with_carries(
        {"upd": CarryWrite("s", True, True, ((0, 0),))},
        reads={"c": {"t": ((0, 0),), "s": ((1, 0), (0, 1))}},
    )
    indices = {"s": [0, 1], "t": [0], "upd": [0], "c": [0, 1]}
    carry = carry_ownership(graph, indices, {"s": None, "t": None})
    pairs = carry_read_pairs(graph, carry, "c", indices)
    assert pairs == {"s": [(1, 0), (0, 1)]}
    assert carry_read_pairs(graph, carry, "other", indices) == {}


def graph_with_clone_reads(reads) -> SpyreOptimizationGraph:
    return SpyreOptimizationGraph(
        solve=SolveFacts(pairs=DivisionPairs(clone_reads={"x": reads}))
    )


def test_an_input_clone_has_one_division_per_slicing_in_the_order_it_is_first_read():
    graph = graph_with_clone_reads(
        (
            CloneConsumerRead(
                "a",
                (
                    CloneReadEntry(0, ((ROW, 4),)),
                    None,
                    CloneReadEntry(1, ((ROW, 2),)),
                ),
            ),
            CloneConsumerRead(
                "b", (CloneReadEntry(1, ((ROW, 2),)), CloneReadEntry(0, ((ROW, 4),)))
            ),
        )
    )
    indices = {"a": [0, 1, 2], "b": [0, 1]}
    divisions, matches = input_clone_divisions(graph, "x", indices)
    assert [cd.splits for cd in divisions] == [{ROW: 4}, {ROW: 2}]
    assert all(not cd.reduction_syms for cd in divisions)
    # A division no clone serves has no pair; both consumers pair with the clone
    # division of the slicing they read.
    assert matches == {"a": [(0, 0), (1, 2)], "b": [(1, 0), (0, 1)]}


def test_the_clone_divisions_follow_the_consumer_divisions_the_solve_keeps():
    # The pin, last in the menu, is the only division kept once it is taken, so
    # the clone opens only the slicing it reads.
    graph = graph_with_clone_reads(
        (
            CloneConsumerRead(
                "a",
                (
                    CloneReadEntry(0, ((ROW, 4),)),
                    CloneReadEntry(1, ((COLUMN, 2),)),
                ),
            ),
        )
    )
    divisions, matches = input_clone_divisions(graph, "x", {"a": [1]})
    assert [cd.splits for cd in divisions] == [{COLUMN: 2}]
    assert matches == {"a": [(0, 0)]}


def test_a_consumer_with_no_plain_read_has_no_pairs_and_an_unread_input_no_clone():
    graph = graph_with_clone_reads((CloneConsumerRead("a", ()),))
    assert input_clone_divisions(graph, "x", {"a": [0]}) == ([], {"a": []})
    assert input_clone_divisions(graph, "y", {"a": [0]}) == ([], {})


def test_an_op_takes_an_input_clones_slot_only_for_a_pointwise_read_in_its_layout(
    monkeypatch,
):
    def buffer(layout):
        return SimpleNamespace(layout=SimpleNamespace(device_layout=layout))

    buffers = {
        "x": buffer("tiled"),
        "w": buffer("tiled"),
        "other": buffer("strided"),
        "a": buffer("tiled"),
        "multi": SimpleNamespace(layout=object()),
        "b": buffer("tiled"),
    }
    reads = {
        "a": ["x", "w", "other", "not_an_input"],
        "multi": ["x"],
        "b": ["w"],
    }
    ops = [
        SimpleNamespace(name=name, get_name=lambda name=name: name) for name in reads
    ]
    graph = SimpleNamespace(
        graph_input_names=["x", "w", "other"],
        operations=ops,
        get_buffer=buffers.__getitem__,
    )
    monkeypatch.setattr(
        reader_module, "op_inputs_good_for_lx_inplace", lambda op: reads[op.name]
    )
    assert reader_module.input_clone_in_place_inputs(graph) == {
        "a": ("x", "w"),
        "b": ("w",),
    }


def core_view(slot: int, owners: int = 4) -> PerCoreView:
    """``owners`` ways of device dim 1, rotated by ``slot``: distinct slots are
    distinct partitions, equal slots one partition."""
    core = sympy.Symbol("core_id")
    return PerCoreView(((1, owners),), ((1, sympy.Mod(core + slot, owners)),), 4)


def relayout_option(i: int, j: int, slot: int, cost: float = 1.0) -> RelayoutOption:
    return RelayoutOption(i, j, core_view(0), core_view(slot), cost, 16, 16)


def graph_with_relayouts(
    relayouts: dict[str, dict[str, RelayoutEdge]],
) -> SpyreOptimizationGraph:
    return SpyreOptimizationGraph(solve=SolveFacts(relayouts=relayouts))


def kept_pairs(edge: RelayoutEdge | None) -> list[tuple[int, int]]:
    assert edge is not None
    return [(o.source_division, o.consumer_division) for o in edge.options]


def test_a_pinned_menu_entry_renumbers_the_relayout_options_and_their_prices():
    # ``p`` lists its pin last (entry 2); ``c`` offers three entries.
    edge = RelayoutEdge(
        (
            relayout_option(0, 1, 1),
            relayout_option(1, 2, 2),
            relayout_option(2, 0, 3),
            relayout_option(2, 2, 3),
        ),
        parent_coarse_tiled=True,
        consumer_costs={0: 10.0, 1: 11.0, 2: 12.0},
    )
    graph = graph_with_relayouts({"c": {"p": edge}})
    kept = relayout_edge_over_kept_divisions(
        graph, "c", "p", {"p": [0, 1], "c": [1, 2]}
    )
    assert kept is not None
    assert kept_pairs(kept) == [(0, 0), (1, 1)]
    assert kept.consumer_costs == {0: 11.0, 1: 12.0}
    assert kept.parent_coarse_tiled
    # Taking the pin leaves the options of the pin alone.
    kept = relayout_edge_over_kept_divisions(
        graph, "c", "p", {"p": [2], "c": [0, 1, 2]}
    )
    assert kept_pairs(kept) == [(0, 0), (0, 2)]
    # An edge none of whose options survive has nothing left, nor has an unknown one.
    assert (
        relayout_edge_over_kept_divisions(graph, "c", "p", {"p": [0, 1], "c": [0]})
        is None
    )
    assert relayout_edge_over_kept_divisions(graph, "c", "other", {}) is None


def test_the_options_keep_the_order_of_the_divisions_the_solve_chooses_from():
    """The solvers break ties by position: whatever order the menu entries are
    kept in, the options come out by (producer, consumer) division."""
    edge = RelayoutEdge(
        (
            relayout_option(0, 0, 1),
            relayout_option(0, 1, 2),
            relayout_option(1, 0, 3),
            relayout_option(1, 1, 1),
        ),
        False,
    )
    graph = graph_with_relayouts({"c": {"p": edge}})
    kept = relayout_edge_over_kept_divisions(
        graph, "c", "p", {"p": [1, 0], "c": [0, 1]}
    )
    assert kept_pairs(kept) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    # Position 0 of the producer is now entry 1, so its options come first.
    assert [o.cost_ns for o in kept.options] == [1.0] * 4
    assert [o.destination_view for o in kept.options] == [
        core_view(3),
        core_view(1),
        core_view(1),
        core_view(2),
    ]


def relayout_allocator(graph: SpyreOptimizationGraph) -> CoOptimizingAllocator:
    allocator = CoOptimizingAllocator(CpSatLayoutSolver, size=1 << 20)
    allocator._optimization_graph = graph
    return allocator


def test_group_ids_are_interned_per_parent_across_consumers_in_first_seen_order():
    # Slots 1 and 5 spell one partition over four owners.
    graph = graph_with_relayouts(
        {
            "c1": {
                "p": RelayoutEdge(
                    (
                        relayout_option(0, 0, 2),
                        relayout_option(0, 1, 1),
                        relayout_option(1, 1, 5),
                    ),
                    False,
                )
            },
            "c2": {
                "p": RelayoutEdge(
                    (relayout_option(0, 0, 1), relayout_option(0, 1, 3)), False
                )
            },
        }
    )
    indices = {name: [0, 1] for name in ("p", "c1", "c2")}
    allocator = relayout_allocator(graph)
    view_groups: dict[str, dict[object, int]] = {}
    divisions = [CoreDivisionAndTiling(), CoreDivisionAndTiling()]
    with config.patch(lx_solver_relayout_groups_per_edge=0):
        first, second = (
            allocator._cd_parent_relayouts(
                name,
                divisions,
                ["p"],
                indices,
                {"p": None},
                carry_writers={},
                view_groups=view_groups,
            )
            for name in ("c1", "c2")
        )
    assert [(c.source_division, c.consumer_division, c.group) for c in first["p"]] == [
        (0, 0, 0),
        (0, 1, 1),
        (1, 1, 1),
    ]
    assert [(c.source_division, c.consumer_division, c.group) for c in second["p"]] == [
        (0, 0, 1),
        (0, 1, 2),
    ]


def test_a_barred_or_carry_written_parent_is_offered_no_relayout():
    edge = RelayoutEdge((relayout_option(0, 0, 1),), False)
    graph = graph_with_relayouts({"c": {"a": edge, "b": edge, "d": edge}})
    indices = {name: [0] for name in "abcd"}
    offered = relayout_allocator(graph)._cd_parent_relayouts(
        "c",
        [CoreDivisionAndTiling()],
        ["a", "b", "d", "missing"],
        indices,
        {"a": None, "b": "no room", "d": None},
        carry_writers={"d": ["copy_back"]},
        view_groups={},
    )
    assert list(offered) == ["a"]


def test_the_shortlist_keeps_the_cheapest_group_by_the_renumbered_consumer_price():
    # Two groups, one kept. The copy costs favour group 0; the consumer prices,
    # keyed by the full menu and renumbered with it, favour group 1.
    edge = RelayoutEdge(
        (relayout_option(0, 1, 1, 100.0), relayout_option(0, 2, 2, 200.0)),
        False,
        consumer_costs={1: 9000.0, 2: 10.0},
    )
    graph = graph_with_relayouts({"c": {"p": edge}})
    with config.patch(lx_solver_relayout_groups_per_edge=1):
        kept = relayout_allocator(graph)._cd_parent_relayouts(
            "c",
            [CoreDivisionAndTiling()] * 2,
            ["p"],
            {"p": [0], "c": [1, 2]},
            {"p": None},
            carry_writers={},
            view_groups={},
        )
    assert [(c.consumer_division, c.group) for c in kept["p"]] == [(1, 1)]


def test_the_copies_come_in_the_order_of_their_groups_and_skip_one_past_the_capacity():
    graph = graph_with_relayouts(
        {
            "c1": {
                "q": RelayoutEdge(
                    (relayout_option(0, 0, 2), relayout_option(0, 0, 1)), False
                ),
                "p": RelayoutEdge((relayout_option(0, 0, 3),), False),
            },
            "c2": {"q": RelayoutEdge((relayout_option(0, 0, 3),), False)},
        }
    )
    indices = {name: [0] for name in ("p", "q", "c1", "c2")}
    allocator = relayout_allocator(graph)
    view_groups: dict[str, dict[object, int]] = {}
    consumers = []
    with config.patch(lx_solver_relayout_groups_per_edge=0):
        for name in ("c1", "c2"):
            consumers.append(
                CoreDivisionBuffer(
                    name,
                    64,
                    [2, 3],
                    core_divisions=[CoreDivisionAndTiling()],
                    parents=["p", "q"],
                    cd_parent_relayouts=allocator._cd_parent_relayouts(
                        name,
                        [CoreDivisionAndTiling()],
                        ["p", "q"],
                        indices,
                        {"p": None, "q": None},
                        carry_writers={},
                        view_groups=view_groups,
                    ),
                )
            )
    sources = [
        CoreDivisionBuffer(
            name, 64, [0, 1], core_divisions=[CoreDivisionAndTiling()], parents=[]
        )
        for name in ("p", "q")
    ]
    copies = CoOptimizingAllocator._relayout_copy_buffers([*consumers, *sources])
    # One copy per (source, group), sources in name order, whichever buffer
    # comes first; groups are interned per source in first-seen order.
    assert [copy.name for copy in copies] == [
        relayout_copy_name(parent, group)
        for parent, group in (("p", 0), ("q", 0), ("q", 1), ("q", 2))
    ]


def reader_for(menus, buffers, **facts):
    ops = [SimpleNamespace(get_name=(lambda n=name: n)) for name in menus]
    return relayout_edges._RelayoutReader(
        SimpleNamespace(operations=ops),
        menus,
        SolveFacts(buffers=buffers, **facts),
        RelayoutPricing(1 << 20, CostParams()),
        program=None,
    )


TILED = DivisionOption(tiling=TileSpec((TileAxis(host_dim=0, count=2),)))
UNTILED = DivisionOption()


def test_the_reader_asks_for_each_edge_of_a_producer_that_may_reside_in_the_menu_it_has():
    """A producer is asked about under the verdict its menu earns it: the one that
    lifts the untiled bars only where the menu tiles it, as the solve does, so an
    op whose menu cannot tile (a dynamic extent) is never asked about under a
    verdict that needs it to."""
    bar = "needs a tile"
    menus = {
        "tiles": DivisionMenu((UNTILED, TILED)),
        "stays": DivisionMenu((UNTILED, UNTILED)),
        "free": DivisionMenu((UNTILED,)),
        "pinned": DivisionMenu((UNTILED, TILED), pin_index=1),
        "c": DivisionMenu((UNTILED, UNTILED, UNTILED), pin_index=2),
    }

    def producer(tick, residency, tiled):
        return BufferFacts(
            tick=tick, residency_reason=residency, tiled_residency_reason=tiled
        )

    buffers = {
        "tiles": producer(0, bar, None),
        "stays": producer(1, bar, None),
        "free": producer(2, None, None),
        "pinned": producer(3, bar, None),
        "c": BufferFacts(
            tick=4, read_names=("stays", "tiles", "free", "x", "pinned", "tiles")
        ),
    }
    asked = []

    def edge(graph, consumer_op, parent, *args, **kwargs):
        asked.append((consumer_op.get_name(), parent, kwargs))
        return RelayoutEdge((relayout_option(0, 0, 1),), False)

    with mock.patch.object(relayout_edges, "read_relayout_edge", edge):
        edges = reader_for(menus, buffers).read()
    # In the order of the reads, a producer read twice once, and an input not at all.
    assert list(edges) == ["c"]
    # A tiling offered only by a pin is not one the solve takes yet.
    assert list(edges["c"]) == ["tiles", "free"]
    assert [(c, p) for c, p, _ in asked] == [("c", "tiles"), ("c", "free")]
    # What the solve chooses from now: the consumer's pin is not among it.
    assert [kwargs["consumer_chosen"] for _, _, kwargs in asked] == [2, 2]


def test_an_edge_without_options_is_not_recorded_and_a_menuless_op_is_skipped():
    menus = {"p": DivisionMenu((UNTILED,)), "c": DivisionMenu((UNTILED,))}
    buffers = {
        "p": BufferFacts(tick=0),
        "c": BufferFacts(tick=1, read_names=("p",)),
        "d": BufferFacts(tick=2, read_names=("p",)),
    }
    reader = reader_for(menus | {"d": DivisionMenu((UNTILED,))}, buffers)
    del reader.divisions["d"]
    with mock.patch.object(relayout_edges, "read_relayout_edge", return_value=None):
        assert reader.read() == {}


def test_the_reader_leaves_out_the_reads_a_copy_cannot_serve():
    """A carry's writers and the readers through its updates are tied to its
    storage by ownership, and a collective reads a drained carry's drain: none of
    those reads is asked about, whatever the storage's verdict."""
    menus = {
        name: DivisionMenu((UNTILED,)) for name in ("s", "update", "reader", "coll")
    }
    buffers = {
        "s": BufferFacts(tick=0),
        "update": BufferFacts(tick=1, read_names=("s",)),
        "reader": BufferFacts(tick=2, read_names=("s",)),
        "coll": BufferFacts(tick=3, read_names=("s",)),
    }
    coll = SimpleNamespace(get_name=lambda: "coll")
    reader = reader_for(
        menus,
        buffers,
        drain_plans={
            "s": SimpleNamespace(collective=object(), post_loop_accesses=[coll])
        },
        pairs=DivisionPairs(
            carry_writes={"update": CarryWrite("s", True, True, ((0, 0),))},
            carry_reads={"reader": {"s": ((0, 0),)}},
        ),
    )
    assert reader.unserved == {("coll", "s"), ("update", "s"), ("reader", "s")}
    with mock.patch.object(relayout_edges, "read_relayout_edge") as read:
        assert reader.read() == {}
    read.assert_not_called()
