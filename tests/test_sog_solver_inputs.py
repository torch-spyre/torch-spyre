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

from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.optimizer import buffer_reader as reader_module
from torch_spyre._inductor.optimizer import solver_inputs as solver_inputs_module
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.solve_facts import (
    BufferFacts,
    CarryWrite,
    CloneConsumerRead,
    CloneReadEntry,
    DivisionPairs,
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
    residency_by_buffer,
)
from torch_spyre._inductor.scratchpad.lx_relayout import LXRelayoutPlan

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
