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

"""The annealer as a solver family: what ``encode`` makes of hand-built buffers,
what ``solve`` returns, and how the plan reaches the buffers and the cost dump.
No device and no compile."""

from dataclasses import replace

import pytest

from torch_spyre._inductor import config
from torch_spyre._inductor.optimizer.family import (
    FAMILIES,
    NodeDecision,
    Solution,
    SolveSettings,
    family_for,
)
from torch_spyre._inductor.optimizer.family_buffers import (
    BufferedFamily,
    write_decisions,
)
from torch_spyre._inductor.optimizer.hardware import SPYRE_V1
from torch_spyre._inductor.optimizer.sa_family import AnnealNode, SAFamily
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivisionAndTiling,
    CoreDivisionBuffer,
    LifetimeBoundBuffer,
)

HARDWARE = replace(SPYRE_V1, lx_bytes=1 << 20, alignment=1)


def _buffers() -> list[CoreDivisionBuffer]:
    """``a -> b``, each offered 1, 2 and 4 cores, a's divisions matching b's."""
    menu = [CoreDivisionAndTiling(splits={1: cores}) for cores in (1, 2, 4)]
    return [
        CoreDivisionBuffer("a", 1024, [0, 1], core_divisions=list(menu)),
        CoreDivisionBuffer(
            "b",
            1024,
            [1, 2],
            core_divisions=list(menu),
            parents=["a"],
            cd_parent_matches={"a": [(0, 0), (1, 1), (2, 2)]},
        ),
    ]


def test_family_for_gives_the_annealer_for_its_config_value():
    assert FAMILIES["simulated_annealing"] is SAFamily
    family = family_for("simulated_annealing", HARDWARE)
    assert isinstance(family, SAFamily)
    assert family.hardware is HARDWARE
    assert (family.limit, family.alignment) == (1 << 20, 1)
    assert family.chooses_core_divisions() and family.chooses_tilings()
    assert family.ranks_auto_tilings_by_cost() and not family.tilings_from_menu()


def test_encode_reads_the_buffers_into_nodes_without_solving():
    buffers = _buffers()
    family = SAFamily(HARDWARE)
    model = family.encode(buffers, None)
    assert [node.name for node in model.nodes] == ["a", "b"]
    assert all(isinstance(node, AnnealNode) for node in model.nodes)
    assert model.nodes[1].parents == ("a",)
    assert model.nodes[1].pairs == {"a": ((0, 0), (1, 1), (2, 2))}
    assert model.capacity == 1 << 20
    assert (model.provenance, model.pruned) == ([], [])
    assert family.last_solve_stats == {}  # nothing was solved
    assert all(b.address is None and b.chosen_division is None for b in buffers)


def test_encode_refuses_paired_buffers():
    buffers = _buffers()
    buffers[0].paired_with = [buffers[1]]
    with pytest.raises(AssertionError, match="paired-buffer"):
        SAFamily(HARDWARE).encode(buffers, None)


def test_solve_decides_each_buffer_and_leaves_the_buffers_alone():
    buffers = _buffers()
    family = SAFamily(HARDWARE)
    solution = family.solve(family.encode(buffers, None), SolveSettings())
    assert set(solution.decisions) == {"a", "b"}
    for decision in solution.decisions.values():
        assert decision.division in range(3) and decision.appended_division is None
        assert decision.address is not None and decision.spill_reason is None
    assert solution.stats["winner_seed"] == 0
    assert all(b.address is None and b.chosen_division is None for b in buffers)


def test_the_solution_carries_what_the_cost_dump_reports():
    family = SAFamily(HARDWARE)
    solution = family.solve(family.encode(_buffers(), None), SolveSettings())
    assert set(solution.off_expression_ns) == {"companions"}
    assert solution.score_ns is not None and solution.score_ns >= 0


def test_a_buffered_family_hands_the_cost_dump_both_terms():
    buffers = _buffers()
    planned = BufferedFamily(SAFamily(HARDWARE), buffers)
    assert planned.score_ns() is None and planned.off_expression_ns() == {}
    assert planned.plan(None, SolveSettings()) is buffers
    assert planned.solution is not None
    assert planned.score_ns() == planned.solution.score_ns is not None
    assert planned.off_expression_ns() == planned.solution.off_expression_ns
    assert [b.chosen_division for b in buffers] == [
        d.division for d in planned.solution.decisions.values()
    ]
    assert all(b.address is not None for b in buffers)


def test_the_seed_names_the_first_restart():
    for seed in (0, 7):
        family = SAFamily(HARDWARE, seed=seed)
        solution = family.solve(family.encode(_buffers(), None), SolveSettings())
        assert solution.stats["winner_seed"] == seed


def test_the_settings_do_not_change_the_solve():
    def decide(settings):
        family = SAFamily(HARDWARE)
        solution = family.solve(family.encode(_buffers(), None), settings)
        return {name: (d.division, d.address) for name, d in solution.decisions.items()}

    assert decide(None) == decide(SolveSettings(1, 8, deterministic=True))


def test_an_empty_model_decides_nothing():
    family = SAFamily(HARDWARE)
    assert family.solve(family.encode([], None), SolveSettings()) == Solution()


def test_a_non_positive_restart_count_is_refused():
    family = SAFamily(HARDWARE)
    model = family.encode(_buffers(), None)
    with config.patch(sa_coopt_restarts=0), pytest.raises(ValueError, match="restarts"):
        family.solve(model, SolveSettings())


def test_write_decisions_appends_a_division_the_menu_lacks():
    buffer = _buffers()[0]
    tiled = CoreDivisionAndTiling(splits={1: 8})
    solution = Solution(
        decisions={
            "a": NodeDecision(name="a", address=0, division=3, appended_division=tiled)
        }
    )
    write_decisions(solution, [buffer])
    assert buffer.core_divisions[3] is tiled and buffer.chosen_division == 3


def test_write_decisions_refuses_an_index_the_menu_did_not_reach():
    buffer = _buffers()[0]
    solution = Solution(
        decisions={
            "a": NodeDecision(
                name="a",
                address=0,
                division=5,
                appended_division=CoreDivisionAndTiling(splits={1: 8}),
            )
        }
    )
    with pytest.raises(AssertionError, match="appends a division at 5"):
        write_decisions(solution, [buffer])


def test_a_plain_lifetime_buffer_takes_the_address_and_no_division():
    buffer = LifetimeBoundBuffer("p", 64, [0, 1])
    write_decisions(
        Solution(decisions={"p": NodeDecision(name="p", address=0)}), [buffer]
    )
    assert buffer.address == 0
