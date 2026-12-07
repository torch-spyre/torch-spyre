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

"""What makes a relayout implied: the price node one read edge's relayout
adds to the objective, and the reading of a solved plan that says which
edges relayout. The engines' decisions are ``test_solver_relayout_decision``'s.

Each read edge with priced pairs gets an ``EdgeRelayoutCharge`` over both
ends' divisions, charged while the edge relayouts; a plan relayouts an edge
exactly when its source is resident and the two chosen divisions are a
priced pair that does not match (``relayouts_implied_by_plan``). Each fired
edge commits as a group of its own.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import sympy

pytest.importorskip("ortools")

from torch_spyre._inductor.scratchpad.cost_expr_numpy import numpy_eval
from torch_spyre._inductor.scratchpad.lx_relayout import (
    ChosenRelayout,
    FiredRelayoutGroup,
    relayouts_implied_by_plan,
)
from torch_spyre._inductor.scratchpad.plan_solver import (
    EdgeRelayoutCharge,
    edge_relayout_cost_term,
)
from test_solver_relayout_decision import _candidate  # noqa: E402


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


def test_implied_edges_are_each_their_own_group():
    chosen = [
        ChosenRelayout(_candidate("C1", 0, 1.0), 0),
        ChosenRelayout(_candidate("C2", 0, 1.0), 0),
    ]
    fired = FiredRelayoutGroup.from_chosen(chosen)
    assert [g.consumer_names for g in fired] == [("C1",), ("C2",)]
