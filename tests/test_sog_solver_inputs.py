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
"""The solver's inputs built from the facts the optimization graph holds."""

import os
import subprocess
import sys

import pytest
import sympy

from torch_spyre._inductor import config
from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.scratchpad.allocator import CoOptimizingAllocator
from torch_spyre._inductor.scratchpad.lx_relayout import LXRelayoutPlan
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivision,
    CoreDivisionBuffer,
)
from torch_spyre._inductor.scratchpad.sog.ortools_family import OrToolsFamily
from torch_spyre._inductor.scratchpad.sog.graph import SpyreOptimizationGraph
from torch_spyre._inductor.scratchpad.sog.division_inputs import menu_indices
from torch_spyre._inductor.scratchpad.sog.solve_facts import (
    BufferFacts,
    CarryWrite,
    CloneConsumerRead,
    CloneReadEntry,
    DivisionMenu,
    DivisionOption,
    DivisionPairs,
    DrainFacts,
    RelayoutEdge,
    RelayoutOption,
    SolveFacts,
)
from torch_spyre._inductor.scratchpad.sog.nodes import OpaqueNode
from torch_spyre._inductor.scratchpad.sog.solver_inputs import (
    append_lx_relayout_destinations,
    carry_ownership,
    carry_read_pairs,
    drained_accesses,
    in_place_candidates,
    input_clone_divisions,
    producer_division_pairs,
    op_buffer_names,
    relayout_edge_over_kept_divisions,
    placement_buffers,
    residency_by_buffer,
    uses_by_name,
    widened_end_overrides,
    widened_start_overrides,
)


def graph_of(*buffers: tuple[str, BufferFacts], operation_count: int = 0):
    return SpyreOptimizationGraph(
        solve=SolveFacts(buffers=dict(buffers), operation_count=operation_count)
    )


def op(tick: int, **facts) -> BufferFacts:
    return BufferFacts(tick=tick, uses=(tick, tick + 1), size_per_core=64, **facts)


def test_buffers_are_the_ops_in_program_order_then_the_inputs():
    graph = graph_of(
        ("b", op(0)),
        ("a", op(1)),
        ("x", BufferFacts(uses=(0, 1), size_per_core=32)),
    )
    buffers = placement_buffers(graph)
    assert [(b.name, b.first_use_is_read) for b in buffers] == [
        ("b", False),
        ("a", False),
        ("x", True),
    ]
    assert op_buffer_names(graph) == ["b", "a"]


def test_a_buffer_with_no_lifetime_is_not_handed_over():
    graph = graph_of(("a", op(0)), ("unused", BufferFacts(size_per_core=32)))
    assert [b.name for b in placement_buffers(graph)] == ["a"]


def test_an_unsized_or_mismatched_buffer_has_no_footprint_and_keeps_its_reason():
    graph = graph_of(
        (
            "unsized",
            BufferFacts(
                tick=0,
                uses=(0, 1),
                size=-1,
                size_per_core=-1,
                residency_reason="unsized (no device layout)",
            ),
        ),
        (
            "mismatch",
            BufferFacts(
                tick=1,
                uses=(1, 2),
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


def test_in_place_parents_and_overrides_are_copied_to_the_buffer():
    facts = op(1, in_place_parents=("p", "q"), start_override=0, end_override=5)
    buffers = placement_buffers(graph_of(("c", facts)))
    assert buffers[0].in_place_parents == ["p", "q"]
    assert (buffers[0].lifetime_start_override, buffers[0].lifetime_end_override) == (
        0,
        5,
    )
    buffers[0].in_place_parents.append("r")
    assert facts.in_place_parents == ("p", "q")


def test_a_drain_holds_a_storage_to_the_graph_exit_only_when_asked():
    graph = graph_of(
        ("held", op(0, end_override=3, drain_held=True)),
        ("loop", op(1, end_override=9)),
        ("plain", op(2)),
        operation_count=7,
    )
    assert widened_end_overrides(graph) == {"held": 3, "loop": 9}
    assert widened_end_overrides(graph, with_drains=True) == {"held": 7, "loop": 9}
    # A drain never shortens a longer end.
    longer = graph_of(
        ("held", op(0, end_override=9, drain_held=True)), operation_count=7
    )
    assert widened_end_overrides(longer, with_drains=True) == {"held": 9}
    assert widened_start_overrides(graph_of(("a", op(0, start_override=0)))) == {"a": 0}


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


def test_candidates_and_uses_cover_ops_and_inputs_by_name():
    graph = graph_of(
        ("a", op(0, in_place_parents=("x",))),
        ("x", BufferFacts(uses=(0, 3))),
    )
    assert in_place_candidates(graph) == {"a": ["x"]}
    assert uses_by_name(graph) == {"a": [0, 1], "x": [0, 3]}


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
    graph = graph_of(("producer", op(0)), ("consumer", op(1)))
    source = placement_buffers(
        graph_of(("s", BufferFacts(tick=0, uses=(0, 1), size_per_core=64)))
    )[0]
    source.lx_relayout_plans = [relayout_plan("s", ("consumer",))]
    buffers = [source]
    append_lx_relayout_destinations(graph, buffers)
    destination = source.paired_with[0]
    assert buffers == [destination, source]
    assert source.uses == [1, 2]
    assert destination.uses == [2, 3]
    assert destination.size == 128


def test_a_relayout_of_a_barred_source_is_dropped():
    graph = graph_of(("producer", op(0)), ("consumer", op(1)))
    source = placement_buffers(
        graph_of(
            (
                "s",
                BufferFacts(
                    tick=0, uses=(0, 1), size_per_core=64, residency_reason="barred"
                ),
            )
        )
    )[0]
    source.lx_relayout_plans = [relayout_plan("s", ("consumer",))]
    buffers = [source]
    append_lx_relayout_destinations(graph, buffers)
    assert buffers == [source]
    assert source.lx_relayout_plans == []


def test_the_facts_module_imports_no_solver():
    script = (
        "import sys, torch\n"
        "import torch_spyre._inductor.scratchpad.sog.solve_facts\n"
        "import torch_spyre._inductor.scratchpad.sog.graph\n"
        "banned = ('ortools', 'torch_spyre._inductor.scratchpad.plan_solver',\n"
        "          'torch_spyre._inductor.scratchpad.allocator')\n"
        "loaded = [m for m in sys.modules\n"
        "          if any(m == b or m.startswith(b + '.') for b in banned)]\n"
        "print(loaded)\n"
        "sys.exit(1 if loaded else 0)\n"
    )
    env = {**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"}
    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_builder_reads_the_lowering_without_the_allocator_or_a_solver():
    """The builder is the one reader of the lowering: neither the allocator nor
    a solver comes in with it. (``plan_solver`` does, through the scratchpad
    utilities.)"""
    script = (
        "import sys, torch\n"
        "import torch_spyre._inductor.scratchpad.sog.builder\n"
        "banned = ('ortools', 'torch_spyre._inductor.scratchpad.allocator',\n"
        "          'torch_spyre._inductor.scratchpad.sa_cooptimizer',\n"
        "          'torch_spyre._inductor.scratchpad.firstfit_bestfit_solver',\n"
        "          'torch_spyre._inductor.scratchpad.sog.ortools_family')\n"
        "loaded = [m for m in sys.modules\n"
        "          if any(m == b or m.startswith(b + '.') for b in banned)]\n"
        "print(loaded)\n"
        "sys.exit(1 if loaded else 0)\n"
    )
    env = {**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"}
    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def graph_with_pairs(pairs: DivisionPairs, **menus: int) -> SpyreOptimizationGraph:
    """A graph whose ops offer ``menus`` entries each, holding ``pairs``."""
    graph = graph_of()
    assert graph.solve is not None
    graph.solve.pairs = pairs
    for name, size in menus.items():
        node = OpaqueNode(name=name, layout=None, inputs=(), out=None)
        node.division_menu = DivisionMenu(tuple(DivisionOption() for _ in range(size)))
        graph.add(node)
    return graph


def test_the_producer_pairs_keep_the_order_of_the_reads_and_drop_a_barred_parent():
    graph = graph_with_pairs(
        DivisionPairs(
            producers={"c": {"a": ((0, 0), (1, 1)), "b": ((0, 1),), "x": ((0, 0),)}}
        ),
        a=2,
        b=1,
        c=2,
        x=1,
    )
    indices = menu_indices(graph)
    residency = {"a": None, "b": None, "c": None, "x": "no room"}
    # A read twice names its parent twice; the table has one row for it.
    reads = ["b", "a", "b", "x", "not_an_op"]
    pairs = producer_division_pairs(graph, "c", reads, indices, residency)
    assert list(pairs) == ["b", "a"]
    assert pairs == {"b": [(0, 1)], "a": [(0, 0), (1, 1)]}


def test_a_pinned_menu_entry_is_renumbered_among_the_entries_the_solve_keeps():
    # ``p``'s menu lists its pin last: the solve first chooses among the first two
    # entries, then, once the pin is taken, among the last alone.
    graph = graph_with_pairs(
        DivisionPairs(producers={"c": {"p": ((0, 0), (1, 1), (2, 0), (2, 1))}}),
        p=3,
        c=2,
    )
    residency = {"p": None}
    indices = menu_indices(graph)
    indices["p"] = [0, 1]
    assert producer_division_pairs(graph, "c", ["p"], indices, residency) == {
        "p": [(0, 0), (1, 1)]
    }
    indices["p"] = [2]
    assert producer_division_pairs(graph, "c", ["p"], indices, residency) == {
        "p": [(0, 0), (0, 1)]
    }
    # The consumer's own pin is renumbered the same way.
    indices["p"], indices["c"] = [0, 1, 2], [1]
    assert producer_division_pairs(graph, "c", ["p"], indices, residency) == {
        "p": [(1, 0), (2, 0)]
    }


def carry_graph(**writes: CarryWrite) -> SpyreOptimizationGraph:
    graph = graph_with_pairs(
        DivisionPairs(
            carry_writes=dict(writes),
            carry_reads={"reader": {"storage": ((0, 0),)}},
        ),
        storage=1,
        update=1,
        reader=1,
        copy_back=1,
    )
    return graph


def test_a_carry_storage_is_tied_to_its_update_and_its_other_writers():
    graph = carry_graph(
        update=CarryWrite("storage", True, True, ((0, 0),)),
        copy_back=CarryWrite("storage", False, True, ((0, 0),)),
    )
    residency: dict[str, str | None] = {"storage": None}
    carry = carry_ownership(graph, menu_indices(graph), residency)
    assert carry.writer_pairs == {
        "update": ("storage", [(0, 0)]),
        "copy_back": ("storage", [(0, 0)]),
    }
    assert carry.writers == {"storage": ["copy_back"]}
    assert residency == {"storage": None}
    assert carry_read_pairs(graph, carry, "reader", menu_indices(graph)) == {
        "storage": [(0, 0)]
    }


def test_an_update_without_an_ownership_edge_keeps_its_storage_in_hbm():
    graph = carry_graph(update=CarryWrite("storage", True, True, None))
    residency: dict[str, str | None] = {"storage": None}
    carry = carry_ownership(graph, menu_indices(graph), residency)
    assert carry.writer_pairs == {}
    assert residency == {"storage": "loop carry update ownership unavailable"}
    assert carry_read_pairs(graph, carry, "reader", menu_indices(graph)) == {}


def test_a_writer_without_an_edge_takes_every_edge_off_its_storage():
    graph = carry_graph(
        update=CarryWrite("storage", True, True, ((0, 0),)),
        copy_back=CarryWrite("storage", False, True, None),
    )
    residency: dict[str, str | None] = {"storage": None}
    carry = carry_ownership(graph, menu_indices(graph), residency)
    assert carry.writer_pairs == {} and carry.writers == {}
    assert residency == {"storage": "loop carry writer ownership unavailable"}


def test_a_carry_storage_is_appended_to_the_parents_after_the_producers():
    # The allocator folds the carry's pairs in after the producers' own: the keys
    # of the pair table keep that order.
    graph = graph_with_pairs(
        DivisionPairs(
            producers={"update": {"x": ((0, 0),)}},
            carry_writes={"update": CarryWrite("storage", True, True, ((0, 0),))},
        ),
        x=1,
        storage=1,
        update=1,
    )
    indices = menu_indices(graph)
    residency: dict[str, str | None] = {"x": None, "storage": None}
    carry = carry_ownership(graph, indices, residency)
    matches = producer_division_pairs(graph, "update", ["x"], indices, residency)
    storage, pairs = carry.writer_pairs["update"]
    matches[storage] = pairs
    assert list(matches) == ["x", "storage"]


def test_a_collective_drain_names_the_accesses_it_takes_over():
    graph = graph_of()
    assert graph.solve is not None
    graph.solve.drains = {
        "plain": DrainFacts("update", frozenset({"all_reduce", "wait"})),
        "output_only": DrainFacts("update_2"),
    }
    assert drained_accesses(graph) == {"plain": frozenset({"all_reduce", "wait"})}


def test_an_input_clone_has_one_division_per_slicing_its_consumers_read_it_by():
    x, y = sympy.Symbol("x"), sympy.Symbol("y")
    graph = graph_with_pairs(
        DivisionPairs(
            clone_reads={
                "inp": (
                    CloneConsumerRead(
                        "first",
                        (
                            CloneReadEntry(0, ((x, 4),)),
                            None,
                            CloneReadEntry(1, ((x, 2),)),
                        ),
                    ),
                    CloneConsumerRead("unread", ()),
                    CloneConsumerRead(
                        "second",
                        (CloneReadEntry(1, ((y, 2),)), CloneReadEntry(2, ((y, 8),))),
                    ),
                )
            }
        ),
        first=3,
        unread=1,
        second=2,
    )
    divisions, matches = input_clone_divisions(graph, "inp", menu_indices(graph))
    # The second consumer reads partition 1 as the first does: it opens no division.
    assert [cd.splits for cd in divisions] == [{x: 4}, {x: 2}, {y: 8}]
    assert all(cd.reduction_syms == frozenset() for cd in divisions)
    assert matches == {
        "first": [(0, 0), (1, 2)],
        "unread": [],
        "second": [(1, 0), (2, 1)],
    }
    # With the first consumer's second entry dropped from its menu, the rest is
    # renumbered and the partitions are found again.
    indices = menu_indices(graph)
    indices["first"] = [2]
    divisions, matches = input_clone_divisions(graph, "inp", indices)
    assert [cd.splits for cd in divisions] == [{x: 2}, {y: 8}]
    assert matches["first"] == [(0, 0)] and matches["second"] == [(0, 0), (1, 1)]


def test_an_input_nothing_can_clone_has_no_divisions():
    graph = graph_with_pairs(DivisionPairs(), first=1)
    assert input_clone_divisions(graph, "inp", menu_indices(graph)) == ([], {})


def core_view(slot: int, owners: int = 4) -> PerCoreView:
    """``owners`` ways of device dim 1, rotated by ``slot``: distinct slots are
    distinct partitions, equal slots one partition."""
    core = sympy.Symbol("core_id")
    return PerCoreView(((1, owners),), ((1, sympy.Mod(core + slot, owners)),), 4)


def relayout_option(i: int, j: int, slot: int, cost: float = 1.0) -> RelayoutOption:
    return RelayoutOption(i, j, core_view(0), core_view(slot), cost, 16, 16)


def graph_with_relayouts(
    relayouts: dict[str, dict[str, RelayoutEdge]], **menus: int
) -> SpyreOptimizationGraph:
    graph = graph_with_pairs(DivisionPairs(), **menus)
    assert graph.solve is not None
    graph.solve.relayouts = relayouts
    return graph


def test_a_pinned_menu_entry_renumbers_the_relayout_options_and_their_prices():
    # ``p`` lists its pin last (index 2), ``c`` offers three entries.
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
    graph = graph_with_relayouts({"c": {"p": edge}}, p=3, c=3)
    kept = relayout_edge_over_kept_divisions(
        graph, "c", "p", {"p": [0, 1], "c": [1, 2]}
    )
    assert kept is not None
    assert [(o.source_division, o.consumer_division) for o in kept.options] == [
        (0, 0),
        (1, 1),
    ]
    assert kept.consumer_costs == {0: 11.0, 1: 12.0}
    assert kept.parent_coarse_tiled
    # Taking the pin leaves the options of the pin alone, in their order.
    kept = relayout_edge_over_kept_divisions(
        graph, "c", "p", {"p": [2], "c": [0, 1, 2]}
    )
    assert kept is not None
    assert [(o.source_division, o.consumer_division) for o in kept.options] == [
        (0, 0),
        (0, 2),
    ]
    # A consumer pinned to an entry none of the options reach has nothing left.
    assert (
        relayout_edge_over_kept_divisions(graph, "c", "p", {"p": [0, 1], "c": [0]})
        is None
    )
    assert relayout_edge_over_kept_divisions(graph, "c", "other", {}) is None


def relayout_allocator(graph: SpyreOptimizationGraph) -> CoOptimizingAllocator:
    allocator = CoOptimizingAllocator(OrToolsFamily, size=1 << 20)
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
        },
        p=2,
        c1=2,
        c2=2,
    )
    indices = {name: [0, 1] for name in ("p", "c1", "c2")}
    allocator = relayout_allocator(graph)
    view_groups: dict[str, dict[object, int]] = {}
    with config.patch(lx_solver_relayout_groups_per_edge=0):
        divisions = [CoreDivision(), CoreDivision()]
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
    graph = graph_with_relayouts(
        {"c": {"a": edge, "b": edge, "d": edge}}, a=1, b=1, c=1, d=1
    )
    indices = {name: [0] for name in "abcd"}
    allocator = relayout_allocator(graph)
    offered = allocator._cd_parent_relayouts(
        "c",
        [CoreDivision()],
        ["a", "b", "d", "missing"],
        indices,
        {"a": None, "b": "no room", "d": None},
        carry_writers={"d": ["copy_back"]},
        view_groups={},
    )
    assert list(offered) == ["a"]


def test_the_shortlist_keeps_the_cheapest_group_by_the_renumbered_consumer_price():
    # Two groups; the cap keeps one. Raw copy costs favour group 0, the consumer
    # prices (keyed by the full menu, renumbered with it) favour group 1.
    edge = RelayoutEdge(
        (relayout_option(0, 1, 1, 100.0), relayout_option(0, 2, 2, 200.0)),
        False,
        consumer_costs={1: 9000.0, 2: 10.0},
    )
    graph = graph_with_relayouts({"c": {"p": edge}}, p=1, c=3)
    allocator = relayout_allocator(graph)
    with config.patch(lx_solver_relayout_groups_per_edge=1):
        kept = allocator._cd_parent_relayouts(
            "c",
            [CoreDivision()] * 2,
            ["p"],
            {"p": [0], "c": [1, 2]},
            {"p": None},
            carry_writers={},
            view_groups={},
        )
    assert [(c.consumer_division, c.group) for c in kept["p"]] == [(1, 1)]


def test_the_copies_follow_the_groups_and_skip_one_past_the_capacity():
    graph = graph_with_relayouts(
        {
            "c1": {
                "p": RelayoutEdge(
                    (relayout_option(0, 0, 2), relayout_option(0, 0, 1)), False
                )
            },
            "c2": {"p": RelayoutEdge((relayout_option(0, 0, 1),), False)},
        },
        p=1,
        c1=1,
        c2=1,
    )
    indices = {name: [0] for name in ("p", "c1", "c2")}
    allocator = relayout_allocator(graph)
    view_groups: dict[str, dict[object, int]] = {}
    with config.patch(lx_solver_relayout_groups_per_edge=0):
        by_consumer = {
            name: allocator._cd_parent_relayouts(
                name,
                [CoreDivision()],
                ["p"],
                indices,
                {"p": None},
                carry_writers={},
                view_groups=view_groups,
            )
            for name in ("c1", "c2")
        }
    producer = CoreDivisionBuffer(
        "p", 64, [0, 3], core_divisions=[CoreDivision(splits={sympy.Symbol("x"): 4})]
    )
    consumers = [
        CoreDivisionBuffer(
            name,
            64,
            [tick, tick + 1],
            core_divisions=[CoreDivision()],
            parents=["p"],
            cd_parent_relayouts=by_consumer[name],
        )
        for name, tick in (("c1", 1), ("c2", 2))
    ]
    copies = CoOptimizingAllocator._relayout_copy_buffers([producer, *consumers])
    assert [(copy.relayout_parent, copy.group) for copy in copies] == [
        ("p", 0),
        ("p", 1),
    ]
    assert [c.consumer for c in copies[1].candidates] == ["c1", "c2"]
    assert [c.consumer for c in copies[0].candidates] == ["c1"]
    # Every destination spans 16 bytes per core: a budget below that drops them all.
    assert (
        CoOptimizingAllocator._relayout_copy_buffers([producer, *consumers], capacity=8)
        == []
    )
