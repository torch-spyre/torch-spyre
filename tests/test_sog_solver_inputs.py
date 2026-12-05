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

from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.scratchpad.lx_relayout import LXRelayoutPlan
from torch_spyre._inductor.scratchpad.sog.graph import SpyreOptimizationGraph
from torch_spyre._inductor.scratchpad.sog.solve_facts import BufferFacts, SolveFacts
from torch_spyre._inductor.scratchpad.sog.solver_inputs import (
    append_lx_relayout_destinations,
    in_place_candidates,
    op_buffer_names,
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
        "          'torch_spyre._inductor.scratchpad.greedy_solver',\n"
        "          'torch_spyre._inductor.scratchpad.ilp_solver_ortools')\n"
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
