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

"""Implied relayouts (``lx_solver_relayout_mode == "implied"``), driven
without a graph.

In implied mode the allocator hands CP-SAT no ``RelayoutCopyBuffer``s. Each
read edge with priced pairs gets a literal the residency gate defines
(resident source, no match, not the copied-out full buffer), a rectangle for
its own copy at the consumer's tick, and an ``EdgeRelayoutCharge`` price over
both ends' divisions. The plan's relayouts are then read off the plan
(``relayouts_implied_by_plan``), and the solver's choice must agree.

The buffers are the decision suite's: P (uses [0, 1]) feeds C (uses [1, 2]),
4-way divisions, an empty match table.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import sympy

pytest.importorskip("ortools")

from torch_spyre._inductor import config
from torch_spyre._inductor.scratchpad.allocator import CoOptimizingAllocator
from torch_spyre._inductor.scratchpad.cost_expr_numpy import numpy_eval
from torch_spyre._inductor.scratchpad.ilp_solver_ortools import CpSatLayoutSolver
from torch_spyre._inductor.scratchpad.lx_relayout import (
    ChosenRelayout,
    FiredRelayoutGroup,
    relayouts_implied_by_plan,
)
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivision,
    CoreDivisionBuffer,
    EdgeRelayoutCharge,
    RelayoutCopyBuffer,
    edge_relayout_cost_term,
    solved_bindings,
)
from test_solver_relayout_decision import (  # noqa: E402
    _SPILL_NS,
    _PER_CORE,
    _candidate,
    _consumer,
    _disjoint,
    _producer,
)


@pytest.fixture(autouse=True)
def implied_mode():
    with config.patch(lx_solver_relayout_mode="implied"):
        yield


def _objective(buffers, spill_ns=None) -> sympy.Expr:
    """Spilling a source costs its ``spill_ns`` entry (P: _SPILL_NS); every
    edge with priced pairs adds its ``EdgeRelayoutCharge``, as the allocator
    composes it in implied mode."""
    spill_ns = {"P": _SPILL_NS, **(spill_ns or {})}
    expr = sympy.Integer(0)
    for b in buffers:
        if b.name in spill_ns:
            expr = expr + (1 - b.sym_is_lx) * spill_ns[b.name]
    return expr + CoOptimizingAllocator._implied_relayout_cost(buffers)


def _solve(buffers, size=64, expr="default", **spill_ns):
    if expr == "default":
        expr = _objective(buffers, spill_ns)
    solver = CpSatLayoutSolver(buffers, size, alignment=1)
    result = {b.name: b for b in solver.plan_layout_and_core_divisions(expr)}
    assert not any(isinstance(b, RelayoutCopyBuffer) for b in result.values())
    return result, expr


def _pc(relayout_cost_ns):
    return [
        _producer([0, 1]),
        _consumer("C", 1, 2, [_candidate("C", 0, relayout_cost_ns)]),
    ]


def _assert_plan_agrees(result):
    """What the plan implies is exactly what the solver chose."""
    implied = relayouts_implied_by_plan(result.values())
    chosen = {
        (parent, name): ch.candidate
        for name, b in result.items()
        for parent, ch in getattr(b, "chosen_relayouts", {}).items()
    }
    assert implied == chosen


# ---------------------------------------------------------------------------
# The price node
# ---------------------------------------------------------------------------


def test_edge_charge_reads_the_pair_row_major():
    lit, i, j = sympy.symbols("lit i j", integer=True, nonnegative=True)
    charge = EdgeRelayoutCharge(lit, i, j, 2, 0, 65, 147, 0)
    assert charge.subs({lit: 1, i: 0, j: 1}) == 65
    assert charge.subs({lit: 1, i: 1, j: 0}) == 147
    assert charge.subs({lit: 0, i: 1, j: 0}) == 0
    assert charge.subs(lit, 0) == 0
    assert "prices={(0, 1): 65, (1, 0): 147}" in str(charge)


def test_edge_term_evaluates_the_same_prices_in_numpy():
    candidates = [_candidate("C", 0, 5000.0, j=0), _candidate("C", 1, 3000.0, j=0)]
    term = edge_relayout_cost_term("P", "C", 2, 1, candidates)
    lit = np.array([1, 1, 0])
    src = np.array([0, 1, 1])
    dst = np.array([0, 0, 0])
    _, _, _, n_dst, *prices = term.args
    values = [lit, src, dst, int(n_dst), *(float(p) for p in prices)]
    assert list(numpy_eval(term, values)) == [5000.0, 3000.0, 0.0]


# ---------------------------------------------------------------------------
# The CP-SAT decision
# ---------------------------------------------------------------------------


def test_relayout_fires_when_cheaper_than_the_spill():
    r, expr = _solve(_pc(5000.0))
    p, c = r["P"], r["C"]
    assert p.address is not None, "P must reside: relayout beats the spill"
    chosen = c.chosen_relayouts["P"]
    assert chosen.candidate == _candidate("C", 0, 5000.0)
    assert 0 <= chosen.destination_address <= 64 - _PER_CORE
    assert _disjoint(chosen.destination_address, p.address), "copy overlaps P"
    _assert_plan_agrees(r)
    assert expr.subs(solved_bindings(list(r.values()))) == 5000


def test_relayout_declines_when_dearer_than_the_spill():
    r, _ = _solve(_pc(50000.0))
    assert r["P"].address is None and r["C"].chosen_relayouts == {}
    _assert_plan_agrees(r)


def test_capacity_vetoes_a_profitable_relayout():
    # P's per-core footprint fills the 16-byte LX, so its copy cannot sit
    # beside it at C's tick, and P without a relayout cannot reside.
    r, _ = _solve(_pc(5000.0), size=16)
    assert r["P"].address is None and r["C"].chosen_relayouts == {}


def test_fallback_objective_never_decides_a_relayout():
    r, _ = _solve(_pc(5000.0), expr=None)
    assert r["P"].address is None and r["C"].chosen_relayouts == {}


def test_a_barred_source_never_relayouts():
    p = _producer([0, 1])
    p.residency_reason = "barred for the test"
    r, _ = _solve([p, _consumer("C", 1, 2, [_candidate("C", 0, 1.0)])])
    assert r["P"].address is None and r["C"].chosen_relayouts == {}


def test_a_matching_edge_is_read_directly_not_copied():
    # The edge both matches under (0, 0) and is priced there: a match is
    # free, so the plan implies no relayout and the solver must choose none.
    bufs = [
        _producer([0, 1]),
        _consumer("C", 1, 2, [_candidate("C", 0, 1.0)], matches=[(0, 0)]),
    ]
    r, _ = _solve(bufs)
    assert r["P"].address is not None and r["C"].chosen_relayouts == {}
    _assert_plan_agrees(r)


def test_charge_follows_both_chosen_divisions():
    bufs = [
        _producer([0, 3], divisions=2),
        _consumer("C", 1, 2, [_candidate("C", 0, 5000.0), _candidate("C", 1, 3000.0)]),
    ]
    r, expr = _solve(bufs, P=4000.0)
    assert r["P"].address is not None and r["P"].chosen_division == 1
    assert r["C"].chosen_relayouts["P"].candidate == _candidate("C", 1, 3000.0)
    _assert_plan_agrees(r)
    assert expr.subs(solved_bindings(list(r.values()))) == 3000


def test_an_unpriced_pair_spills_the_source():
    # Division 1 of P is unpriced into C; division 0 is dearer than the spill.
    bufs = [
        _producer([0, 3], divisions=2),
        _consumer("C", 1, 2, [_candidate("C", 0, 50000.0)]),
    ]
    r, _ = _solve(bufs)
    assert r["P"].address is None and r["C"].chosen_relayouts == {}


def test_each_consumer_pays_for_its_own_copy():
    """Two consumers on the same destination view. Candidates mode shares one
    copy and one charge (12000 beats the 20000 spill); implied mode copies
    per edge, so the pair costs 24000 and P spills. At 8000 each both fire,
    each with its own copy at its own tick."""

    def fanout(cost):
        return [
            _producer([0, 3]),
            _consumer("C1", 1, 2, [_candidate("C1", 0, cost)]),
            _consumer("C2", 2, 3, [_candidate("C2", 0, cost)]),
        ]

    r, _ = _solve(fanout(12000.0))
    assert r["P"].address is None
    r, expr = _solve(fanout(8000.0))
    assert r["P"].address is not None
    for name in ("C1", "C2"):
        chosen = r[name].chosen_relayouts["P"]
        assert _disjoint(chosen.destination_address, r["P"].address)
    _assert_plan_agrees(r)
    assert expr.subs(solved_bindings(list(r.values()))) == 16000


def test_a_chain_of_relayouts_fires_both_links():
    m = CoreDivisionBuffer(
        "M",
        64,
        [1, 2],
        core_divisions=[CoreDivision(splits={1 - d: 4}) for d in range(2)],
        parents=["P"],
        cd_parent_matches={"P": []},
        cd_parent_relayouts={"P": [_candidate("M", 0, 1000.0, j=1)]},
    )
    c = CoreDivisionBuffer(
        "C",
        64,
        [2, 3],
        core_divisions=[CoreDivision(splits={1: 4})],
        parents=["M"],
        cd_parent_matches={"M": []},
        cd_parent_relayouts={
            "M": [
                _candidate("C", 0, 1000.0, parent="M"),
                _candidate("C", 1, 1000.0, parent="M"),
            ]
        },
    )
    r, _ = _solve([_producer([0, 1]), m, c], M=20000.0)
    assert r["P"].address is not None and r["M"].address is not None
    assert r["M"].chosen_division == 1
    assert r["M"].chosen_relayouts["P"].candidate.consumer_division == 1
    assert r["C"].chosen_relayouts["M"].candidate.source_division == 1
    _assert_plan_agrees(r)


def test_the_copy_rectangle_is_the_destination_span():
    # A 48-byte destination span cannot sit beside P's 16 bytes in 56 bytes
    # of LX (16 + 48 = 64 > 56); a 32-byte span can.
    def bufs(span):
        return [
            _producer([0, 1]),
            _consumer("C", 1, 2, [_candidate("C", 0, 1.0, destination_span=span)]),
        ]

    r, _ = _solve(bufs(48), size=56)
    assert r["P"].address is None
    r, _ = _solve(bufs(32), size=56)
    assert r["P"].address is not None and "P" in r["C"].chosen_relayouts


# ---------------------------------------------------------------------------
# Reading relayouts off a plan, and committing them
# ---------------------------------------------------------------------------


def _plan(address, i, j, matches=()):
    candidate = _candidate("C", 0, 1.0, j=0)
    source = SimpleNamespace(name="P", address=address, chosen_division=i)
    consumer = SimpleNamespace(
        name="C",
        address=None,
        chosen_division=j,
        cd_parent_matches={"P": list(matches)},
        cd_parent_relayouts={"P": [candidate]},
    )
    return [source, consumer], candidate


@pytest.mark.parametrize(
    "address, i, j, matches, fires",
    [
        (0, 0, 0, (), True),
        (None, 0, 0, (), False),  # the source is spilled
        (0, 0, 0, [(0, 0)], False),  # the pair matches
        (0, 1, 0, (), False),  # the pair is unpriced
    ],
    ids=["priced", "spilled", "matches", "unpriced"],
)
def test_plan_implies_a_relayout_only_for_a_resident_priced_mismatch(
    address, i, j, matches, fires
):
    plan, candidate = _plan(address, i, j, matches)
    expected = {("P", "C"): candidate} if fires else {}
    assert relayouts_implied_by_plan(plan) == expected


@pytest.mark.parametrize("shared, groups", [(True, 1), (False, 2)])
def test_implied_edges_are_each_their_own_group(shared, groups):
    chosen = [
        ChosenRelayout(_candidate("C1", 0, 1.0), 0),
        ChosenRelayout(_candidate("C2", 0, 1.0), 0),
    ]
    fired = FiredRelayoutGroup.from_chosen(chosen, shared=shared)
    assert len(fired) == groups
