# Copyright 2025 IBM Corporation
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
"""The cost-expression dump (``SPYRE_DUMP_COST_EXPR_FILE``): the objective's
per-bundle terms, the solved symbol bindings and the evaluated prices, written
as one JSON record per solve. No device, no graph: the record is
built from handcrafted buffers and terms."""

import json

import pytest
import sympy

from torch_spyre._inductor import config
from torch_spyre._inductor.cost_model import CostParams
from torch_spyre._inductor.dump_common import emit_json_line
from torch_spyre._inductor.optimizer.builder import add_relayout_copies
from torch_spyre._inductor.optimizer.cost import (
    extra_tile_tiebreak,
    idle_core_tiebreak,
    relayout_charge,
)
from torch_spyre._inductor.pass_utils import PerCoreView
from torch_spyre._inductor.scratchpad.lx_relayout import RelayoutCandidate
from torch_spyre._inductor.optimizer.cost_record import (
    cost_expr_record,
    solved_bindings,
)
from torch_spyre._inductor.optimizer.steps import RelayoutCharge
from torch_spyre._inductor.optimizer.tiling import (
    CoreDivisionAndTiling,
    TileAxis,
    TileSpec,
)
from torch_spyre._inductor.work_division import OpSplitSpace
from torch_spyre._inductor.wsr.enumerate_tilings import TilingSpace
from torch_spyre._inductor.optimizer.symbols import Sym

from sog_nodes import make_node, edge, graph_of

_CORE = sympy.Symbol("core_id")


def _view(slot: int) -> PerCoreView:
    return PerCoreView(((1, 4),), ((1, sympy.Mod(_CORE + slot, 4)),), 4)


def _buffers():
    p = make_node(
        "P",
        64,
        [0, 2],
        core_divisions=[
            CoreDivisionAndTiling.create(splits={1: 4}),
            CoreDivisionAndTiling.create(splits={0: 4}),
        ],
    )
    c = make_node(
        "C",
        64,
        [1, 2],
        core_divisions=[CoreDivisionAndTiling.create(splits={1: 4})],
    )
    edge(
        p,
        c,
        relayouts=[
            RelayoutCandidate(
                parent="P",
                consumer="C",
                source_division=1,
                consumer_division=0,
                group=0,
                source_view=_view(0),
                destination_view=_view(1),
                cost_ns=3000.0,
                source_footprint_bytes=16,
                destination_footprint_bytes=16,
            )
        ],
    )
    return p, c


def test_solved_bindings_read_the_plan_like_the_annealer():
    p, c = _buffers()
    p.memory_block.address, p.chosen_division = 0, 1
    c.memory_block.address, c.chosen_division = None, 0
    b = solved_bindings([p, c])
    assert b[Sym.is_lx(p.name)] == 1 and b[Sym.is_lx(c.name)] == 0
    assert b[Sym.division(p.name)] == 1 and b[Sym.division(c.name)] == 0
    # division 1 of P splits axis 0 four ways and leaves axis 1 whole.
    splits = {str(k): b[sym] for k, sym in Sym.core_divs(p).items()}
    assert set(splits.values()) == {4, 1}


def test_solved_bindings_bind_the_chosen_tiling_per_axis():
    d0, d1 = sympy.symbols("d0 d1")
    space = OpSplitSpace(
        op=None,
        context=None,
        output_axes=frozenset({d0, d1}),
        factor_domains={},
        tiling=TilingSpace(max_dims=2, output_counts={0: [4], 1: [2]}),
    )
    tiling = TileSpec((TileAxis(host_dim=0, count=4),))
    t = make_node(
        "T",
        64,
        [0, 1],
        core_divisions=[CoreDivisionAndTiling.create(splits={d1: 2}, tiling=tiling)],
        division_space=space,
    )
    t.memory_block.address, t.chosen_division = 0, 0
    tiles = Sym.tile_counts(t)
    b = solved_bindings([t])
    assert b[tiles[0, False]] == 4 and b[tiles[1, False]] == 1, "d1 is split, not tiled"
    rec = cost_expr_record(10 * tiles[0, False] + tiles[1, False], [], [t])
    assert rec["objective_ns"] == 41.0


def test_solved_bindings_bind_the_padding_of_the_chosen_tiling():
    # An uneven count runs the op past the device extent (#741 stage 2): 3
    # tiles of 4 over a range of 10 make 12, 2 past it, which the replay binds,
    # and the footprint is the predicted tile, not size / count.
    tiling = TileSpec((TileAxis(host_dim=0, count=3),))
    t = make_node(
        "T",
        640,
        [0, 1],
        core_divisions=[
            CoreDivisionAndTiling(),
            CoreDivisionAndTiling.create(splits={1: 2}, tiling=tiling),
        ],
    )
    t.padded_extents = {0: (10, 10)}
    t.tile_sizes = {tiling: 256}
    (padding,) = Sym.paddings(t).values()
    t.memory_block.address = 0
    for division, excess, per_core in ((0, 0, 640), (1, 2, 128)):
        t.chosen_division = division
        assert solved_bindings([t])[padding] == excess
        assert t.per_core_size(division) == per_core


def test_record_evaluates_every_term_under_the_solved_plan():
    p, c = _buffers()
    (copy,) = add_relayout_copies([p, c])
    p.memory_block.address, p.chosen_division = 0, 1
    c.memory_block.address, c.chosen_division = 16, 0
    copy.memory_block.address = 32
    spill = 4000 * (1 - Sym.is_lx(p.name)) + 2000 * (1 - Sym.is_lx(c.name))
    bundle_terms = [
        (["P"], 4000 * (1 - Sym.is_lx(p.name))),
        (["C"], 2000 * (1 - Sym.is_lx(c.name))),
    ]
    cost_expr = spill + relayout_charge(copy)
    rec = cost_expr_record(cost_expr, bundle_terms, [p, c, copy], CostParams())
    assert rec["buffers"] == ["P", "C"]
    assert [b["value_ns"] for b in rec["bundles"]] == [0.0, 0.0]
    (rt,) = rec["relayout_terms"]
    assert rt["source"] == "P" and rt["resident"] is True
    assert rt["value_ns"] == 3000.0, "P chose division 1, priced 3000 ns"
    assert rec["objective_ns"] == 3000.0
    assert rec["params"]["bw_peak_gbps"] == CostParams().bw_peak_gbps
    # srepr round-trips, including the RelayoutCharge node.
    back = sympy.parse_expr(rt["expr"], local_dict={"RelayoutCharge": RelayoutCharge})
    assert back.free_symbols == {Sym.is_lx(copy.name), Sym.division(p.name)}


def test_relayout_charge_prints_only_the_priced_divisions():
    """``str()`` keys each nonzero price by its division; ``srepr`` keeps the
    full positional table, so the dump still round-trips."""
    is_lx = sympy.Symbol("is_lx_copy", integer=True, nonnegative=True)
    division = sympy.Symbol("division_P", integer=True, nonnegative=True)
    charge = RelayoutCharge(is_lx, division, 0, 0, 65, 0, 147)
    assert str(charge) == (
        "RelayoutCharge(is_lx_copy, division_P, prices={2: 65, 4: 147})"
    )
    assert str(2 * charge + 1) == (
        "2*RelayoutCharge(is_lx_copy, division_P, prices={2: 65, 4: 147}) + 1"
    )
    assert str(RelayoutCharge(is_lx, division, 0, 0)) == (
        "RelayoutCharge(is_lx_copy, division_P, prices={})"
    )
    back = sympy.parse_expr(
        sympy.srepr(charge), local_dict={"RelayoutCharge": RelayoutCharge}
    )
    assert back == charge


def test_a_bundle_names_its_buffers_after_the_boundary_rewrite(monkeypatch):
    """The dump's join key survives ``charge_boundary_reads_once``.

    That pass rebuilds any op whose graph-input read an earlier bundle already
    paid for (``dataclasses.replace``), which gives the copy a new ``id()``.
    Naming the ops by identity against the caller's features then missed and
    fell back to ``OpFeatures.name`` -- the op KIND ("sub"), not the buffer --
    for exactly the shape the dump exists to explain: several bundles reading
    one graph input. The terms are named by the graph's bundled nodes, so the
    rewrite cannot rename them.

    ``estimate_bundles`` is stubbed because the shape needs TWO bundles sharing
    a graph input, and the real scheduler is what decides that.
    """
    from torch_spyre._inductor import fusion
    from torch_spyre._inductor.cost_model import ArgTraffic, OpFeatures, bundle_members
    from torch_spyre._inductor.optimizer.cost import bundle_terms

    def reader(out, op_kind):
        return OpFeatures(
            name=op_kind,
            is_reduction=False,
            out_elems=64,
            cores=32,
            dtype_bytes=2,
            args=[
                ArgTraffic(out, "output", False, 64, is_boundary=False),
                ArgTraffic("arg0_1", "input", False, 64, is_boundary=True),
            ],
        )

    class _Op:
        def __init__(self, name):
            self.name = name

    operations = [_Op("buf0"), _Op("buf1")]
    features = {"buf0": reader("buf0", "amax"), "buf1": reader("buf1", "sub")}
    monkeypatch.setattr(fusion, "estimate_bundles", lambda ops: [[o] for o in ops])

    members = bundle_members(operations, features)
    assert members == [["buf0"], ["buf1"]]
    nodes = {
        name: make_node(name, 64, [0, 1], features=features[name]) for name in features
    }
    graph = graph_of(nodes.values(), 1 << 20)
    graph.bundles = tuple(tuple(nodes[name] for name in bundle) for bundle in members)
    named = [names for names, _ in bundle_terms(graph)]
    assert named == [["buf0"], ["buf1"]], (
        "the second bundle's op was renamed to its op kind by the rewrite"
    )


def test_the_record_carries_the_context_the_buffers_cannot_show():
    """Graph identity, environment and solve stats ride along with the plan.

    Occupancy means nothing without the LX budget it is measured against, and
    the kernel's name and directory hash do not exist yet at solve time, so the
    graph's output names are the identity a reader joins on.
    """
    p, c = _buffers()
    p.memory_block.address, p.chosen_division = 0, 1
    c.memory_block.address, c.chosen_division = 16, 0
    context = {
        "op_names": {"C": "amax_1"},
        "op_ids": {"C": "op1"},
        "env": {"sencores": 8, "lx_capacity": 1234, "solver": "OrToolsFamily"},
        "solve": {"status": "OPTIMAL", "solve_s": 0.4},
    }
    rec = cost_expr_record(sympy.Integer(0), [], [p, c], CostParams(), context=context)
    assert rec["env"]["lx_capacity"] == 1234 and rec["env"]["sencores"] == 8
    assert rec["solve"]["status"] == "OPTIMAL"
    assert rec["op_names"]["C"] == "amax_1", "the readable name"
    assert rec["op_ids"]["C"] == "op1", "the key the numeric dump joins on"
    # And a record built without context is unchanged, so old readers still work.
    plain = cost_expr_record(sympy.Integer(0), [], [p, c], CostParams())
    assert "env" not in plain and "solve" not in plain


def test_context_may_not_redefine_the_record():
    """Context describes the record; it does not get to replace it. Without the
    guard a caller key named ``bundles`` would silently drop the terms."""
    p, c = _buffers()
    p.memory_block.address, p.chosen_division = 0, 1
    c.memory_block.address, c.chosen_division = 16, 0
    with pytest.raises(AssertionError, match="bundles"):
        cost_expr_record(
            sympy.Integer(0), [], [p, c], CostParams(), context={"bundles": "oops"}
        )


def test_a_buffer_carries_the_reason_it_never_reached_the_solver():
    """Three outcomes a reader must not conflate: excluded before the solve,
    weighed and declined, resident. ``reason`` separates the first."""
    p, c = _buffers()
    p.memory_block.residency_reason = "op not allowed"
    p.memory_block.address, p.chosen_division = None, 1
    c.memory_block.address, c.chosen_division = 16, 0
    divs = cost_expr_record(sympy.Integer(0), [], [p, c], CostParams())["divisions"]
    assert divs["P"]["reason"] == "op not allowed"
    assert divs["C"]["reason"] is None, "C reached the solver; bindings say the rest"


def test_priced_relayouts_record_the_copies_that_were_not_taken():
    """``relayout_terms`` holds what fired. Without the priced candidates a
    reader cannot tell "relayout was never on the table" from "it was available
    and lost"."""
    p, c = _buffers()
    p.memory_block.address, p.chosen_division = 0, 1
    c.memory_block.address, c.chosen_division = 16, 0
    rec = cost_expr_record(sympy.Integer(0), [], [p, c], CostParams())
    priced = rec["priced_relayouts"]
    assert list(priced) == ["C"], "keyed by the consumer, as divisions are"
    (cand,) = priced["C"]["P"]
    assert cand["cost_ns"] == 3000.0
    assert (cand["source_division"], cand["consumer_division"]) == (1, 0)


def test_emit_json_line_appends_one_record_per_call(tmp_path):
    path = tmp_path / "dump.jsonl"
    emit_json_line(str(path), {"a": 1})
    emit_json_line(str(path), {"b": sympy.Integer(2)})
    lines = path.read_text().splitlines()
    assert [json.loads(line) for line in lines] == [{"a": 1}, {"b": "2"}]


def test_record_carries_the_divisions_the_choice_was_made_over():
    p, c = _buffers()
    # The gate admits only P's axis-1 split as a per-core match for C.
    c.parents()[0].division_pairs = ((0, 0),)
    (copy,) = add_relayout_copies([p, c])
    p.memory_block.address, p.chosen_division = 0, 1
    c.memory_block.address, c.chosen_division = 16, 0
    copy.memory_block.address = 32
    rec = cost_expr_record(sympy.Integer(0), [], [p, c, copy], CostParams())
    divs = rec["divisions"]
    # Relayout copies carry a single division each and are left out.
    assert list(divs) == ["P", "C"]
    assert divs["P"]["cores"] == [4, 4] and divs["P"]["chosen"] == 1
    assert divs["P"]["labels"] == ["s1/4", "s0/4"]
    # P's chosen division (1, splitting axis 0) is not one the gate admits,
    # so the record shows the residency C lost and the alternative it had.
    assert divs["C"]["matches"] == {"P": [[0, 0]]}
    assert divs["C"]["chosen"] == 0
    # ``parents`` separates "the gate weighed this edge and admitted nothing"
    # from "no edge was built at all", which have the same empty ``matches``.
    assert divs["C"]["parents"] == ["P"] and divs["P"]["parents"] == []


def test_a_parent_the_gate_refused_outright_is_still_listed():
    """The louder of the two silences, and the one issue #4655 turned on.

    ``build_residency_edge`` returning None drops the producer from
    ``cd_parent_matches`` entirely -- no ``division_pairs`` on the edge at all --
    so without ``parents`` the record cannot tell "this edge was weighed and
    admitted nothing" from "this source was refused before any division pair
    was considered". Only the second means a residency reason on the producer
    kept it out of the running.
    """
    p, c = _buffers()
    c.parents()[0].division_pairs = None  # the gate built no edge for P at all
    (copy,) = add_relayout_copies([p, c])
    p.memory_block.address, p.chosen_division = 0, 1
    c.memory_block.address, c.chosen_division = 16, 0
    copy.memory_block.address = 32
    divs = cost_expr_record(sympy.Integer(0), [], [p, c, copy], CostParams())[
        "divisions"
    ]
    assert divs["C"]["parents"] == ["P"], "the edge exists in the graph"
    assert "P" not in divs["C"]["matches"], "and the gate refused it outright"
    # The weighed-but-empty case is the other one, and must stay distinguishable.
    c.parents()[0].division_pairs = ()
    divs = cost_expr_record(sympy.Integer(0), [], [p, c, copy], CostParams())[
        "divisions"
    ]
    assert divs["C"]["matches"] == {"P": []}


# ------------------------------------------------- the idle-core tie-break term


def _tied_buffer(name="T"):
    """A buffer no residency can help, with divisions of 1, 2, 4 and 4 cores."""
    return make_node(
        name,
        64,
        [0, 1],
        core_divisions=[
            CoreDivisionAndTiling(),
            CoreDivisionAndTiling.create(splits={1: 2}),
            CoreDivisionAndTiling.create(splits={1: 4}),
            CoreDivisionAndTiling.create(splits={0: 2, 1: 2}),
        ],
        residency_reason="no consumer reads it from LX",
    )


def test_the_tiebreak_charges_each_idle_core(monkeypatch):
    monkeypatch.setattr(config, "sencores", 32)
    p, c = _buffers()
    per_core = CostParams().idle_core_tiebreak_ns
    term = idle_core_tiebreak([p, c])
    p.memory_block.address, p.chosen_division = 0, 1
    c.memory_block.address, c.chosen_division = 16, 0
    rec = cost_expr_record(term, [], [p, c], CostParams(), core_tiebreak=term)
    # Both ops run on 4 of the 32 cores.
    assert rec["core_tiebreak"]["value_ns"] == pytest.approx(2 * 28 * per_core)
    assert rec["objective_ns"] == rec["core_tiebreak"]["value_ns"]
    assert term.free_symbols == set(Sym.core_divs(p).values()) | set(
        Sym.core_divs(c).values()
    )


def test_the_tiebreak_stays_below_a_nanosecond_per_op(monkeypatch):
    monkeypatch.setattr(config, "sencores", 32)
    buffer = _tied_buffer()
    term = idle_core_tiebreak([buffer])
    worst = term.xreplace({sym: 1 for sym in term.free_symbols})
    assert 0 < float(worst) < 1.0


def test_no_tiebreak_term_without_a_rate(monkeypatch):
    from torch_spyre._inductor.optimizer import pricing

    monkeypatch.setattr(pricing, "COST_PARAMS", CostParams(idle_core_tiebreak_ns=0.0))
    assert idle_core_tiebreak([_tied_buffer()]) == 0


def test_a_record_without_a_tiebreak_says_so():
    p, c = _buffers()
    p.memory_block.address, p.chosen_division = 0, 1
    c.memory_block.address, c.chosen_division = 16, 0
    rec = cost_expr_record(sympy.Integer(0), [], [p, c], CostParams())
    assert rec["core_tiebreak"] is None
    assert rec["tile_tiebreak"] is None


def _tiled_buffer():
    """A buffer offered 2 or 8 tiles on dim 0, as a span-overflow menu is."""
    return make_node(
        "tiled",
        64,
        [0, 1],
        core_divisions=[
            CoreDivisionAndTiling(tiling=TileSpec((TileAxis(host_dim=0, count=count),)))
            for count in (2, 8)
        ],
        residency_reason="no consumer reads it from LX",
    )


def test_the_tile_tiebreak_charges_each_extra_trip():
    buffer = _tiled_buffer()
    per_trip = CostParams().extra_tile_tiebreak_ns
    term = extra_tile_tiebreak([buffer])
    (count,) = Sym.tile_counts(buffer).values()
    assert term.free_symbols == {count}
    assert float(term.xreplace({count: 8})) == pytest.approx(7 * per_trip)
    # Under a nanosecond per op at the most trips a tiling level offers (64),
    # and one idle core still outweighs one trip.
    assert 0 < float(term.xreplace({count: 64})) < 1.0
    assert CostParams().idle_core_tiebreak_ns > per_trip


def test_no_tile_tiebreak_term_without_a_rate(monkeypatch):
    from torch_spyre._inductor.optimizer import pricing

    monkeypatch.setattr(pricing, "COST_PARAMS", CostParams(extra_tile_tiebreak_ns=0.0))
    assert extra_tile_tiebreak([_tiled_buffer()]) == 0


def test_the_record_lists_the_tile_tiebreak_apart():
    buffer = _tiled_buffer()
    buffer.memory_block.address, buffer.chosen_division = 0, 1
    term = extra_tile_tiebreak([buffer])
    rec = cost_expr_record(term, [], [buffer], CostParams(), tile_tiebreak=term)
    per_trip = CostParams().extra_tile_tiebreak_ns
    assert rec["tile_tiebreak"]["value_ns"] == pytest.approx(7 * per_trip)
    assert rec["objective_ns"] == rec["tile_tiebreak"]["value_ns"]
