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

"""Unit tests for ``loop_queries.LoopProgram`` (CPU, stub ops)."""

from types import SimpleNamespace

import pytest
import sympy
import torch
from torch._inductor.dependencies import MemoryDep, ReadWrites, StarDep
from torch._inductor.ir import (
    Buffer,
    ExternKernel,
    FixedLayout,
    MutationLayoutSHOULDREMOVE,
)
from torch.utils._ordered_set import OrderedSet

from torch_spyre._inductor.loop_node import (
    collapse,
    LoopCarryRecord,
    LoopMember,
    LoopNode,
    OpsView,
)
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.pass_utils import trip_count_estimate

from loop_stub_ops import _dep, _Op, _U


class _Extern(ExternKernel):
    """A stub extern kernel (not an allocation)."""

    def __init__(self, name, device=None):  # noqa: D107 - dataclass init unwanted
        self._name = name
        self._device = device

    def get_name(self):
        return self._name

    def get_operation_name(self):
        return self._name

    def get_device(self):
        return self._device  # None (unknown) counts as Spyre

    def get_read_writes(self):
        return ReadWrites(OrderedSet(), OrderedSet([_dep(self._name)]), OrderedSet())

    def __repr__(self):
        return f"_Extern({self._name})"

    __hash__ = object.__hash__

    def __eq__(self, other):
        return self is other


class _Alloc(_Extern):
    """A zero-element allocation: an extern kernel whose ``is_no_op()`` is true."""

    def is_no_op(self):
        return True


def _mutation(target):
    """A ``MutationLayoutSHOULDREMOVE`` onto ``target`` (a ``Buffer``), built
    without the ``V.graph`` its constructor marks the mutation on."""
    layout = MutationLayoutSHOULDREMOVE.__new__(MutationLayoutSHOULDREMOVE)
    layout.target = target
    return layout


def _storage(name, layout=None):
    """A buffer an in-place write can target; ``layout`` makes it an alias too."""
    if layout is None:
        layout = FixedLayout(torch.device("cpu"), torch.float16, [4])
    return Buffer(name=name, layout=layout)


def _node(name, body, trip=4, induction=None, carries=()):
    return LoopNode(name, body, induction=induction, trip_count=trip, carries=carries)


def _Op_in(p, name):
    return next(op for op in p.ops() if op.get_name() == name)


def test_slots_follow_program_order_through_nested_nodes():
    a, b, c, d = _Op("a"), _Op("b"), _Op("c"), _Op("d")
    tree = [a, _node("n0", [b, _node("n1", [c], trip=3)], trip=4), d]
    p = LoopProgram(tree)
    assert [x.get_name() for x in p.ops()] == ["a", "b", "c", "d"]
    assert [p.slot(x) for x in (a, b, c, d)] == [0, 1, 2, 3]


def test_view_list_and_graph_give_the_same_program():
    tree = [_Op("a"), _node("n0", [_Op("b")])]
    for src in (tree, OpsView(tree), SimpleNamespace(operations=tree)):
        assert [x.get_name() for x in LoopProgram(src).ops()] == ["a", "b"]


def test_executions_multiply_the_trip_counts_of_the_enclosing_nodes():
    c = _Op("c")
    p = LoopProgram([_node("n0", [_node("n1", [c], trip=3)], trip=4)])
    assert p.executions(c) == 12 and p.executions_estimate(c) == 12
    assert [lp.node.get_name() for lp in p.loops_of(c)] == ["n0", "n1"]


def test_an_allocation_and_a_non_member_in_a_body_run_every_trip():
    alloc, clone = _Alloc("buf"), _Op("clone")  # clone has no loop_member
    p = LoopProgram([_node("n0", [alloc, clone, _Op("k")], trip=4)])
    assert p.executions(alloc) == 4 and p.executions(clone) == 4


def test_a_cpu_extern_in_a_body_runs_every_trip():
    # Spyre's rule does not cover an extern kernel on another device: it stays where
    # it is placed and runs like any body op.
    pre, ext = _Op("pre"), _Extern("ext", device=torch.device("cpu"))
    n1 = _node("n1", [ext], trip=2)
    p = LoopProgram([pre, _node("n0", [_Op("k0"), n1], trip=4)], input_names=())
    assert [lp.node.get_name() for lp in p.loops_of(ext)] == ["n0", "n1"]
    assert p.executions(ext) == 8 and not hasattr(p, "time")


@pytest.mark.parametrize("device", [torch.device("spyre"), None])
def test_a_spyre_or_unknown_device_extern_in_a_body_raises(device):
    # Node build keeps a Spyre extern kernel out of bodies; one in a body means a
    # pass bypassed the loop_node helpers. An unknown device counts as Spyre.
    ext = _Extern("ext", device=device)
    n1 = _node("n1", [ext], trip=2)
    tree = [_Op("pre"), _node("n0", [_Op("k0"), n1], trip=4)]
    with pytest.raises(RuntimeError, match=r"extern kernel ext in the body of n1:"):
        LoopProgram(tree, input_names=())


def test_shared_loops_and_same_iteration():
    b, c, e = _Op("b"), _Op("c"), _Op("e")
    n1 = _node("n1", [c], trip=3)
    p = LoopProgram([_node("n0", [b, n1], trip=4), e])
    assert [lp.node for lp in p.shared_loops(b, c)] == [p.loops_of(b)[0].node]
    assert p.shared_loops(b, e) == ()
    assert p.same_iteration(b, b) and not p.same_iteration(b, c)


def test_a_pending_loop_is_answered_from_the_lowerings_record():
    x, y = _Op("x", gid=(0,), counts=[5]), _Op("y", gid=(0,), counts=[5])
    p = LoopProgram([_Op("a"), x, y])
    (loop,) = p.loops_of(x)
    assert loop.node is None and loop.path == (0,) and loop is p.loops_of(y)[0]
    assert p.span(loop) == (1, 2) and p.executions(x) == 5


# Spans, symbolic counts and unknown ops.
def test_an_empty_node_has_no_span():
    n = _node("n0", [])
    p = LoopProgram([_Op("a"), n])
    assert p.span(p.loop_for(n)) is None


def test_a_symbolic_count_stays_symbolic_and_its_estimate_resolves():
    s = sympy.Symbol("s0", positive=True, integer=True)
    c = _Op("c")
    p = LoopProgram([_node("n0", [c], trip=s)])
    assert p.executions(c) == s and p.executions_estimate(c) == trip_count_estimate(s)


def test_an_op_not_in_the_program_raises_with_its_name():
    with pytest.raises(KeyError, match="ghost"):
        LoopProgram([_Op("a")]).slot(_Op("ghost"))


# Pending loops: a top-level op carrying a lowering's record.
def test_a_pending_spyre_extern_runs_once_outside_loops():
    ext = _Extern("ext")
    ext.loop_member = LoopMember(
        loop_group_id=(0,),
        loop_count=[5],
        loop_tiled_dims=[[]],
        loop_tiled_reduction_dims=[[]],
    )
    p = LoopProgram([_Op("a"), ext])
    assert p.loops_of(ext) == () and p.executions(ext) == 1


def test_nested_pending_loops_are_shared_by_group_path():
    a = _Op("a", gid=(0, 1), counts=[2, 3])
    b = _Op("b", gid=(0, 1), counts=[2, 3])
    c = _Op("c", gid=(0,), counts=[2])
    p = LoopProgram([a, b, c])
    outer = p.loops_of(a)[0]
    assert outer is p.loops_of(b)[0] and outer is p.loops_of(c)[0]
    inner = p.loops_of(a)[1]
    assert inner is p.loops_of(b)[1] and p.loops_of(c) == (outer,)
    assert [p.executions(x) for x in (a, b, c)] == [6, 6, 2]
    assert p.span(inner) == (0, 1) and p.span(outer) == (0, 2)


# Buffer queries
def test_a_value_born_outside_and_read_inside_lives_for_the_whole_loop():
    x = _Op("x", writes=["x"])
    r = _Op("r", reads=["x"])
    p = LoopProgram(
        [x, _node("n0", [_Op("k0"), r, _Op("k2")], trip=4), _Op("z")], input_names=()
    )
    assert p.uses("x") == [0, 2] and p.live_interval("x") == (0, 3)


def test_a_body_temporary_keeps_a_per_trip_lifetime():
    alloc = _Alloc("t")
    w = _Op("w", writes=["t"])
    r = _Op("r", reads=["t"])
    p = LoopProgram(
        [_node("n0", [_Op("k"), alloc, w, r, _Op("k2")], trip=4)], input_names=()
    )
    assert p.live_interval("t") == (1, 3)


def test_a_write_inside_a_loop_does_not_widen():
    x, w = _Op("x", writes=["x"]), _Op("w", writes=["x"])
    p = LoopProgram([x, _node("n0", [_Op("k"), w, _Op("k2")], trip=4)], input_names=())
    assert p.live_interval("x") == (0, 2)


def test_a_carry_storage_covers_its_loop():
    init = _Op("init", writes=["acc"])
    upd = _Op("upd", reads=["acc"], writes=["acc"])
    rec = LoopCarryRecord(storage_name="acc", update_name="upd")
    n = _node("n0", [_Op("k"), upd, _Op("k2")], trip=4, carries=[rec])
    assert LoopProgram([init, n], input_names=()).live_interval("acc") == (0, 3)


def test_runtime_reads_count_each_reading_op_per_execution():
    x, r = _Op("x", writes=["x"]), _Op("r", reads=["x"])
    inner = _node("n1", [r], trip=3)
    p = LoopProgram(
        [x, _node("n0", [inner], trip=4), _Op("z", reads=["x"])], input_names=()
    )
    assert p.runtime_reads("x") == 13


def test_an_unused_buffer_has_no_uses_and_no_lifetime():
    p = LoopProgram(SimpleNamespace(operations=[_Op("a")], graph_input_names=["in0"]))
    assert p.uses("in0") == [] and p.live_interval("in0") is None
    assert p.live_interval("nope") is None
    assert p.input_names() == ("in0",)
    assert LoopProgram([], input_names=()).input_names() == ()


def test_one_op_reaching_a_buffer_twice_counts_once():
    r = _Op("r", reads=["x", "x@512"])
    p = LoopProgram([_Op("x", writes=["x"]), _node("n0", [r], trip=4)], input_names=())
    assert p.uses("x") == [0, 1] and p.runtime_reads("x") == 4


def test_a_carry_alone_widens_a_storage_that_is_only_written_in_the_loop():
    init = _Op("init", writes=["acc"])
    upd = _Op("upd", writes=["acc"])
    rec = LoopCarryRecord(storage_name="acc", update_name="upd")
    n = _node("n0", [_Op("k"), upd, _Op("k2")], trip=4, carries=[rec])
    assert LoopProgram([init, n], input_names=()).live_interval("acc") == (0, 3)
    # Without the carry, a write inside the loop does not widen.
    plain = _node("n0", [_Op("k"), _Op("upd", writes=["acc"]), _Op("k2")], trip=4)
    assert LoopProgram(
        [_Op("init", writes=["acc"]), plain], input_names=()
    ).live_interval("acc") == (
        0,
        2,
    )


def test_an_inner_carry_reset_every_outer_trip_does_not_cover_the_outer_loop():
    # As _carries_of builds them on nested_split_m_then_k: the outer node lists the
    # inner accumulator because its init sits directly in the outer body, and the
    # inner node because the update does. Only the inner back edge carries it.
    rec = LoopCarryRecord(storage_name="acc", update_name="upd")
    upd = _Op("upd", reads=["acc"], writes=["acc"])
    inner = _node("n1", [_Op("k"), upd], trip=4, carries=[rec])
    outer = _node(
        "n0",
        [_Op("a"), _Op("init", writes=["acc"]), inner, _Op("r", reads=["acc"])],
        trip=4,
        carries=[rec],
    )
    assert LoopProgram([outer], input_names=()).live_interval("acc") == (1, 4)


def test_a_carry_first_written_in_its_own_loop_still_covers_the_loop():
    # No initializer before the loop: the in-place update is the first write, so
    # the storage's birth is in the carry's own loop. Its back edge still holds it.
    rec = LoopCarryRecord(storage_name="acc", update_name="upd")
    upd = _Op("upd", reads=["acc"], writes=["acc"])
    n = _node("n0", [_Op("k"), upd, _Op("k2")], trip=4, carries=[rec])
    assert LoopProgram([_Op("a"), n, _Op("z")], input_names=()).live_interval(
        "acc"
    ) == (1, 3)
    # An initializer placed in the carry loop's own body (a non-member clone, say).
    upd2 = _Op("upd", reads=["acc"], writes=["acc"])
    n2 = _node(
        "n0",
        [_Op("k"), _Op("init", writes=["acc"]), upd2, _Op("k2")],
        trip=4,
        carries=[rec],
    )
    assert LoopProgram([_Op("a"), n2, _Op("z")], input_names=()).live_interval(
        "acc"
    ) == (1, 4)


def test_a_graph_input_mutated_in_a_loop_is_born_outside_it():
    w = _Op("w", reads=["in0"], writes=["in0"])
    r = _Op("r", reads=["in0"])
    n = _node("n0", [_Op("k"), w, r, _Op("k2")], trip=4)
    p = LoopProgram(
        SimpleNamespace(operations=[_Op("a"), n], graph_input_names=["in0"])
    )
    assert p.live_interval("in0") == (1, 4)


def test_an_unresolved_carry_widens_to_its_listing_node_in_either_order():
    # n0 carries two storages: r1's update sits in the inner node n1, r2's update
    # op does not exist. The unresolved one must widen to n0's own span whatever
    # the order the carries are listed in.
    upd1 = _Op("upd1", reads=["b1"], writes=["b1"])
    for order in ((0, 1), (1, 0)):
        recs = [
            LoopCarryRecord(storage_name="b1", update_name="upd1"),
            LoopCarryRecord(storage_name="b2", update_name="missing"),
        ]
        inner = _node("n1", [_Op("k1"), upd1], trip=2)
        outer = _node(
            "n0",
            [_Op("k0"), inner, _Op("k2")],
            trip=4,
            carries=[recs[i] for i in order],
        )
        p = LoopProgram([_Op("a"), _Op("b2", writes=["b2"]), outer], input_names=())
        assert p.span(p.loop_for(outer)) == (2, 5)
        assert p.live_interval("b2") == (1, 5), order


def test_span_of_a_node_is_its_loops_span_and_a_foreign_loop_raises():
    n = _node("n0", [_Op("k"), _Op("k2")])
    p = LoopProgram([_Op("a"), n])
    assert p.span(n) == p.span(p.loop_for(n)) == (1, 2)
    n9 = _node("n9", [_Op("z")])
    foreign = LoopProgram([n9]).loop_for(n9)
    with pytest.raises(KeyError, match="not from this program"):
        p.span(foreign)
    with pytest.raises(KeyError):
        p.span(_node("stranger", [_Op("q")]))


def test_input_names_keyword_gives_the_graph_answer_from_operations():
    w = _Op("w", reads=["in0"], writes=["in0"])
    r = _Op("r", reads=["in0"])
    n = _node("n0", [_Op("k"), w, r, _Op("k2")], trip=4)
    ops = [_Op("a"), n]
    assert LoopProgram(ops, input_names=["in0"]).live_interval("in0") == (1, 4)
    assert LoopProgram(OpsView(ops), input_names=["in0"]).input_names() == ("in0",)
    with pytest.raises(ValueError, match="input_names"):
        LoopProgram(
            SimpleNamespace(operations=ops, graph_input_names=["in0"]),
            input_names=["in0"],
        )


def test_a_buffer_query_without_input_names_raises_but_loop_queries_work():
    # Built from a list, the program cannot tell a graph input from a buffer born
    # in the loop, so a buffer query must not guess.
    x = _Op("x")
    p = LoopProgram([_node("n0", [x], trip=4)])
    assert p.executions(x) == 4 and p.slot(x) == 0
    for query in (p.uses, p.live_interval, p.runtime_reads):
        with pytest.raises(ValueError, match="input_names"):
            query("x")
    with pytest.raises(ValueError, match="input_names"):
        p.input_names()


def test_placement_and_execution_agree_for_a_built_body():
    k, ext = _Op("k"), _Extern("ext", device=torch.device("cpu"))
    n = _node("n0", [k, ext], trip=4)
    p = LoopProgram([n], input_names=())
    assert p.placement(ext) == p.loops_of(ext) == (p.loop_for(n),)


def test_executions_is_a_sympy_integer_with_no_loops():
    p = LoopProgram([_Op("a")])
    assert isinstance(p.executions(_Op_in(p, "a")), sympy.Integer)
    assert p.executions(_Op_in(p, "a")) == 1


# A buffer written tile by tile lives over the loop whose trips advance the write.
def test_a_buffer_written_tile_by_tile_lives_over_its_loop():
    # Loop x4 [ k0, k1, w -> OUT[tile u0] ]; r reads OUT after the loop.
    k0, k1 = _Op("k0", gid=(0,), counts=[4]), _Op("k1", gid=(0,), counts=[4])
    w = _Op("w", gid=(0,), counts=[4], writes=["OUT"], advance={0: 64})
    r = _Op("r", reads=["OUT"])
    p = LoopProgram([k0, k1, w, r], input_names=())
    assert p.span(p.loops_of(w)[0]) == (0, 2)
    assert p.live_interval("OUT") == (0, 3)  # the narrower rule gave (2, 3)


def test_a_whole_buffer_overwrite_each_trip_still_does_not_widen():
    k0, k1 = _Op("k0", gid=(0,), counts=[4]), _Op("k1", gid=(0,), counts=[4])
    w = _Op("w", gid=(0,), counts=[4], writes=["OUT"])  # index has no u0
    r = _Op("r", reads=["OUT"])
    p = LoopProgram([k0, k1, w, r], input_names=())
    assert p.live_interval("OUT") == (2, 3)


def test_an_inner_level_advance_widens_to_the_inner_loop_only():
    a = _Op("a", gid=(0,), counts=[2])
    k = _Op("k", gid=(0, 1), counts=[2, 3])
    w = _Op("w", gid=(0, 1), counts=[2, 3], writes=["OUT"], advance={1: 64})
    z = _Op("z", gid=(0,), counts=[2])
    p = LoopProgram([a, k, w, z, _Op("r", reads=["OUT"])], input_names=())
    inner = p.loops_of(w)[1]
    assert p.span(inner) == (1, 2)
    assert p.live_interval("OUT") == (1, 4)
    assert p.span(p.loops_of(w)[0]) == (0, 3)  # the outer loop is wider


def test_the_outermost_advancing_level_decides():
    a = _Op("a", gid=(0,), counts=[2])
    w = _Op("w", gid=(0, 1), counts=[2, 3], writes=["OUT"], advance={0: 128, 1: 64})
    p = LoopProgram([_Op("pre"), a, w, _Op("r", reads=["OUT"])], input_names=())
    assert p.live_interval("OUT") == (1, 3)


def test_one_advancing_writer_decides_the_widening():
    k = _Op("k", gid=(0,), counts=[4])
    w1 = _Op("w1", gid=(0,), counts=[4], writes=["OUT"])  # whole-buffer overwrite
    w2 = _Op("w2", gid=(0,), counts=[4], writes=["OUT"], advance={0: 64})
    r = _Op("r", reads=["OUT"])
    p = LoopProgram([k, w1, w2, r], input_names=())
    assert p.live_interval("OUT") == (0, 3)
    # Only a write that advances widens: B's index has no loop variable.
    k2 = _Op("k", gid=(0,), counts=[4])
    w3 = _Op("w3", gid=(0,), counts=[4], writes=["A", "B"], advance={0: 64})
    q = LoopProgram([k2, w3, _Op("r", reads=["A", "B"])], input_names=())
    assert q.live_interval("A") == (0, 2) and q.live_interval("B") == (1, 2)


# A write that cannot be read as an affine step still depends on the loop.
def test_a_non_affine_write_widens_and_does_not_raise():
    k = _Op("k", gid=(0,), counts=[4])
    # 64 * floor(u0 / 2): output_advance refuses this index.
    w = _Op(
        "w",
        gid=(0,),
        counts=[4],
        writes=["OUT"],
        index=64 * sympy.floor(_U[0] / 2),
    )
    other = _Op("o", writes=["other"])
    p = LoopProgram([other, k, w, _Op("r", reads=["OUT"])], input_names=())
    assert p.live_interval("OUT") == (1, 3)
    # One bad op does not make a query on an unrelated buffer raise.
    assert p.live_interval("other") == (0, 0)
    assert p.uses("other") == [0] and p.runtime_reads("other") == 0


def test_a_variable_and_depth_mismatch_widens_to_the_outermost_loop():
    a = _Op("a", gid=(0,), counts=[2])
    w = _Op(
        "w",
        gid=(0, 1),
        counts=[2, 3],
        writes=["OUT"],
        advance={1: 64},
        hints=1,  # one loop variable listed for two levels
    )
    p = LoopProgram([_Op("pre"), a, w, _Op("r", reads=["OUT"])], input_names=())
    assert p.live_interval("OUT") == (1, 3)
    assert p.live_interval("pre") == (0, 0)


def test_a_strict_op_that_lists_no_variable_widens_to_the_outermost_loop():
    k = _Op("k", gid=(0,), counts=[4])
    w = _Op("w", gid=(0,), counts=[4], writes=["OUT"], hints=0, strict=True)
    p = LoopProgram([k, w, _Op("r", reads=["OUT"])], input_names=())
    assert p.live_interval("OUT") == (0, 2)
    # A loop that is not strict, with no variable listed, does not advance.
    w2 = _Op("w", gid=(0,), counts=[4], writes=["OUT"], hints=0)
    q = LoopProgram(
        [_Op("k", gid=(0,), counts=[4]), w2, _Op("r", reads=["OUT"])], input_names=()
    )
    assert q.live_interval("OUT") == (1, 2)


# An advancing in-place write widens its alias and the storage it lands in.
def test_an_advancing_in_place_write_widens_its_alias_and_the_target():
    # Loop x4 [ k, alias -> target[tile u0] ]; nothing reads target after the loop,
    # as on a real compile, so its own uses end at its birth.
    init = _Op("target", writes=["target"])
    k = _Op("k", gid=(0,), counts=[4])
    # The alias op's write dep is its own name; its layout lands it in "target".
    w = _Op("alias", gid=(0,), counts=[4], writes=["alias"], advance={0: 64})
    w.layout = _mutation(_storage("target"))
    p = LoopProgram([init, k, w], input_names=())
    assert p.span(p.loops_of(w)[0]) == (1, 2)
    assert p.live_interval("alias") == (1, 2)
    assert p.live_interval("target") == (0, 2)  # its own uses give (0, 0)
    assert p.uses("target") == [0]  # widening adds span, not uses


def test_an_advancing_write_through_a_chain_of_aliases_widens_every_name():
    # alias -> mid -> target: mid is itself an in-place write into target.
    init = _Op("target", writes=["target"])
    k = _Op("k", gid=(0,), counts=[4])
    w = _Op("alias", gid=(0,), counts=[4], writes=["alias"], advance={0: 64})
    w.layout = _mutation(_storage("mid", _mutation(_storage("target"))))
    p = LoopProgram([init, k, w, _Op("z")], input_names=())
    assert p.live_interval("target") == (0, 2)
    # No op names mid, yet the write lands in it every trip.
    assert p.live_interval("mid") == (1, 2) and p.uses("mid") == []
    # A graph input that no op names is live over the loop that writes it.
    w2 = _Op("alias", gid=(0,), counts=[4], writes=["alias"], advance={0: 64})
    w2.layout = _mutation(_storage("arg"))
    q = LoopProgram(
        [_Op("pre"), _Op("k", gid=(0,), counts=[4]), w2], input_names=["arg"]
    )
    assert q.live_interval("arg") == (1, 2)


def test_a_non_advancing_in_place_write_does_not_widen_the_target():
    init = _Op("target", writes=["target"])
    k = _Op("k", gid=(0,), counts=[4])
    w = _Op("alias", gid=(0,), counts=[4], writes=["alias"])  # index has no u0
    w.layout = _mutation(_storage("target"))
    p = LoopProgram([init, k, w], input_names=())
    assert p.live_interval("target") == (0, 0)
    assert p.live_interval("alias") == (2, 2)
    # Nor does an advancing write whose first write is not the op's own buffer.
    w2 = _Op("alias", gid=(0,), counts=[4], writes=["other"], advance={0: 64})
    w2.layout = _mutation(_storage("target"))
    init2 = _Op("target", writes=["target"])
    q = LoopProgram([init2, _Op("k", gid=(0,), counts=[4]), w2], input_names=())
    assert q.live_interval("target") == (0, 0) and q.live_interval("other") == (1, 2)


# A built node: facts recorded and the chain set, not a pending loop.
def test_an_advancing_write_in_a_built_node_widens():
    k = _Op("k", gid=(0,), counts=[4])
    w = _Op("w", gid=(0,), counts=[4], writes=["OUT"], advance={0: 64})
    r = _Op("r", reads=["OUT"])
    graph = SimpleNamespace(operations=[_Op("pre"), k, w, r], graph_input_names=[])
    collapse(graph, inductions={0: _U[0]})
    assert isinstance(graph.operations[1], LoopNode)
    assert w._loop_chain and w._loop_chain[0].facts_recorded
    p = LoopProgram(graph)
    assert p.live_interval("OUT") == (1, 3)
    # The same loop with a whole-buffer overwrite does not widen.
    k2 = _Op("k", gid=(0,), counts=[4])
    w2 = _Op("w", gid=(0,), counts=[4], writes=["OUT"])
    g2 = SimpleNamespace(
        operations=[_Op("pre"), k2, w2, _Op("r", reads=["OUT"])], graph_input_names=[]
    )
    collapse(g2, inductions={0: _U[0]})
    assert LoopProgram(g2).live_interval("OUT") == (2, 3)


# A pending extern on another device stays in its loops; on Spyre it is hoisted.
def test_a_pending_cpu_extern_is_in_its_loops_and_runs_every_trip():
    def pending(device):
        ext = _Extern("ext", device=device)
        ext.loop_member = LoopMember(
            loop_group_id=(0,),
            loop_count=[5],
            loop_tiled_dims=[[]],
            loop_tiled_reduction_dims=[[]],
        )
        k = _Op("k", gid=(0,), counts=[5])
        return ext, LoopProgram([_Op("a"), k, ext], input_names=())

    ext, p = pending(torch.device("cpu"))
    (loop,) = p.loops_of(ext)
    assert loop.node is None and loop.path == (0,)
    assert p.span(loop) == (1, 2) and p.executions(ext) == 5
    # The same extern on Spyre runs once outside the loop.
    spyre_ext, q = pending(torch.device("spyre"))
    assert q.loops_of(spyre_ext) == () and q.executions(spyre_ext) == 1


# A carry and an advancing write on one buffer, in different loops: the union.
def test_a_carry_and_an_advancing_write_take_the_union():
    # Loop A x4 [ ka, upd(acc), kb ]  then  Loop B x4 [ kc, w -> acc[tile u0], kd ].
    upd = _Op("upd", gid=(0,), counts=[4], reads=["acc"], writes=["acc"])
    w = _Op("w", gid=(1,), counts=[4], writes=["acc"], advance={0: 64})
    ops = [
        _Op("pre"),
        _Op("ka", gid=(0,), counts=[4]),
        upd,
        _Op("kb", gid=(0,), counts=[4]),
        _Op("kc", gid=(1,), counts=[4]),
        w,
        _Op("kd", gid=(1,), counts=[4]),
    ]
    graph = SimpleNamespace(operations=ops, graph_input_names=[])
    collapse(graph, inductions={0: _U[0], 1: _U[0]})
    loop_a, loop_b = graph.operations[1], graph.operations[2]
    loop_a.carries = (LoopCarryRecord(storage_name="acc", update_name="upd"),)
    p = LoopProgram(graph)
    assert p.span(p.loop_for(loop_a)) == (1, 3)
    assert p.span(p.loop_for(loop_b)) == (4, 6)
    assert p.uses("acc") == [2, 5]
    # The carry adds the start of loop A, the advance the end of loop B.
    assert p.live_interval("acc") == (1, 6)


# Every MemoryDep write of an op is judged, not only the first.
def test_a_later_write_that_advances_widens_its_buffer():
    k = _Op("k", gid=(0,), counts=[4])
    w = _Op("w", gid=(0,), counts=[4], writes=["A", "B"])
    w._writes[1] = MemoryDep("B", _U[0] * 64, (), ())  # only the second advances
    p = LoopProgram([k, w, _Op("r", reads=["A", "B"])], input_names=())
    assert p.live_interval("A") == (1, 2)
    assert p.live_interval("B") == (0, 2)
    # A later write that is the op's own in-place write widens its storage too.
    init = _Op("target", writes=["target"])
    a = _Op("alias", gid=(0,), counts=[4], writes=["other", "alias"])
    a._writes[1] = MemoryDep("alias", _U[0] * 64, (), ())
    a.layout = _mutation(_storage("target"))
    q = LoopProgram([init, _Op("k", gid=(0,), counts=[4]), a], input_names=())
    assert q.live_interval("alias") == (1, 2) and q.live_interval("target") == (0, 2)
    assert q.live_interval("other") == (2, 2)


# Membership and placement must agree on an op's depth.
def test_a_member_whose_loop_depth_is_not_its_placement_raises():
    # Two levels recorded, one node around it: which loop a variable names is
    # unknown, and pipeline-built nodes never get here (loop checker rule 6).
    w = _Op("w", gid=(0, 1), counts=[2, 3], writes=["OUT"], advance={1: 64})
    p = LoopProgram([_Op("pre"), _node("n0", [_Op("k"), w], trip=2)], input_names=())
    with pytest.raises(RuntimeError, match=r"w: 2 loop level\(s\).* 1 loop"):
        p.live_interval("OUT")


def test_depth_exemption_skips_the_check():
    # The same mismatch, exempted: the adapter over scheduled nodes exempts an
    # allocation-only op the schedule placed outside the loops it belongs to.
    w = _Op("w", gid=(0, 1), counts=[2, 3], writes=["OUT"], advance={1: 64})
    p = LoopProgram(
        [_Op("pre"), _node("n0", [_Op("k"), w], trip=2)],
        input_names=(),
        exempt_from_depth_check=lambda op: op is w,
    )
    assert p.live_interval("OUT") == (2, 2)


# An adapter can supply the accesses the engine reads.
def _with_extra_read(extra_op, name):
    def accesses(op):
        rw = op.get_read_writes()
        if op is not extra_op:
            return rw
        return ReadWrites(
            OrderedSet([*rw.reads, StarDep(name)]), rw.writes, rw.index_exprs
        )

    return accesses


def test_accesses_hook_adds_a_read():
    a, b, c = _Op("a", writes=["buf0"]), _Op("b", reads=["buf0"]), _Op("c")
    plain = LoopProgram([a, b, c], input_names=())
    assert plain.live_interval("buf0") == (0, 1)
    p = LoopProgram([a, b, c], input_names=(), accesses=_with_extra_read(c, "buf0"))
    assert p.live_interval("buf0")[1] == p.slot(c)
    assert p.uses("buf0") == [0, 1, 2]


def test_accesses_hook_read_inside_a_loop_widens():
    # The hook's read goes through the engine's rules: a value born outside and
    # read inside a loop lives for the whole loop.
    a, k, m = _Op("a", writes=["c"]), _Op("k"), _Op("m")
    p = LoopProgram(
        [a, _node("n0", [k, m], trip=4)],
        input_names=(),
        accesses=_with_extra_read(k, "c"),
    )
    assert p.live_interval("c") == (0, 2)


def test_accesses_hook_defaults_to_op_read_writes():
    tree = [_Op("a"), _node("n0", [_Op("b", reads=["a"]), _Op("c", reads=["b"])])]
    p = LoopProgram(tree, input_names=())
    q = LoopProgram(tree, input_names=(), accesses=lambda op: op.get_read_writes())
    assert all(p.live_interval(n) == q.live_interval(n) for n in ("a", "b", "c"))


def test_check_current_passes_on_an_unchanged_graph(monkeypatch):
    monkeypatch.setenv("TORCH_SPYRE_CHECK_LOOPS", "1")
    tree = [_Op("a"), _node("n0", [_Op("b")]), _Op("c")]
    graph = SimpleNamespace(operations=tree)
    p = LoopProgram(graph)
    p.check_current(graph, where="site")
    p.check_current(tree, where="site")
    p.check_current(OpsView(tree), where="site")


@pytest.mark.parametrize("edit", ["insert", "swap", "body_insert", "remove"])
def test_check_current_raises_after_the_graph_changed(edit, monkeypatch):
    monkeypatch.setenv("TORCH_SPYRE_CHECK_LOOPS", "1")
    a, b, c = _Op("a"), _Op("b"), _Op("c")
    node = _node("n0", [b])
    tree = [a, node, c]
    graph = SimpleNamespace(operations=tree)
    p = LoopProgram(graph)
    if edit == "insert":
        tree.insert(1, _Op("x"))
    elif edit == "swap":
        tree[0], tree[2] = tree[2], tree[0]
    elif edit == "body_insert":
        node.body.append(_Op("y"))
    else:
        tree.remove(c)
    with pytest.raises(RuntimeError, match=r"my_site.*stale"):
        p.check_current(graph, where="my_site")


def test_check_current_raises_after_ops_are_rewrapped(monkeypatch):
    monkeypatch.setenv("TORCH_SPYRE_CHECK_LOOPS", "1")
    a, b, c = _Op("a"), _Op("b"), _Op("c")
    tree = [a, b, c]
    graph = SimpleNamespace(operations=tree)
    p = LoopProgram(graph)
    tree[1] = _node("n0", [b])  # the same leaf order, a new loop around b
    with pytest.raises(RuntimeError, match=r"my_site.*stale"):
        p.check_current(graph, where="my_site")


def test_check_current_raises_after_an_op_moves_out_of_a_body(monkeypatch):
    monkeypatch.setenv("TORCH_SPYRE_CHECK_LOOPS", "1")
    a, b, c = _Op("a"), _Op("b"), _Op("c")
    node = _node("n0", [a, b])
    tree = [node, c]
    p = LoopProgram(tree)
    node.body.remove(b)
    tree.insert(1, b)  # [n0[a], b, c]: the same leaf order
    with pytest.raises(RuntimeError, match=r"my_site.*stale"):
        p.check_current(tree, where="my_site")


def test_check_current_raises_stale_when_the_walk_itself_fails(monkeypatch):
    monkeypatch.setenv("TORCH_SPYRE_CHECK_LOOPS", "1")
    node = _node("n0", [_Op("a")])
    tree = [node]
    p = LoopProgram(tree)
    node.body.append(_Extern("ext"))  # a Spyre extern in a body: the walk raises
    with pytest.raises(
        RuntimeError, match=r"my_site.*stale, or the graph can no longer be walked"
    ) as info:
        p.check_current(tree, where="my_site")
    assert "extern kernel ext" in str(info.value.__cause__)


def test_check_current_passes_for_pending_loops(monkeypatch):
    monkeypatch.setenv("TORCH_SPYRE_CHECK_LOOPS", "1")
    a = _Op("a", gid=(0, 1), counts=[2, 3])
    b = _Op("b", gid=(0,), counts=[2])
    tree = [a, b, _Op("c")]
    p = LoopProgram(tree)
    assert p.loops_of(a)[0].node is None  # pending, identified by path
    p.check_current(tree, where="site")


def test_check_current_does_not_walk_when_checks_are_off(monkeypatch):
    tree = [_Op("a")]
    p = LoopProgram(tree)
    tree.append(_Op("b"))

    def boom(*_):
        raise AssertionError("walked")

    monkeypatch.setenv("TORCH_SPYRE_CHECK_LOOPS", "0")
    # The on path walks a fresh program; patch that walk so a walk here fails.
    monkeypatch.setattr(LoopProgram, "_walk", boom)
    p.check_current(tree, where="site")


def test_scratchpad_liveness_of_a_program_lists_every_use_in_slot_order():
    from torch_spyre._inductor.scratchpad.utils import liveness

    x = _Op("x", writes=["x"], reads=["in0"])
    many = _Op("many", writes=["m"], reads=["c0", "c1", "c2", "c3", "c4"])
    alloc = _Alloc("t")
    w = _Op("w", writes=["t"], reads=["x"])
    r = _Op("r", reads=["t", "x", "x@512"], writes=["y"])
    ops = [x, many, _node("n0", [alloc, w, r], trip=4), _Op("z", reads=["y"])]
    # in1 is a graph input no op names.
    graph = SimpleNamespace(operations=ops, graph_input_names=["in0", "in1"])
    got = liveness(LoopProgram(graph))
    # One distinct slot per accessing op: r reads x through two indexes, once.
    want = {
        "in0": [0],
        "in1": [],
        "x": [0, 3, 4],
        "c0": [1],
        "c1": [1],
        "c2": [1],
        "c3": [1],
        "c4": [1],
        "m": [1],
        "t": [2, 3, 4],
        "y": [4, 5],
        "z": [5],
    }
    assert got == want
    assert list(got) == list(want)  # the key order, whatever PYTHONHASHSEED is
    assert got["in1"] == [] and got["t"] == [2, 3, 4]
    assert list(got)[:2] == ["in0", "in1"]  # inputs first, as today
    accessed = LoopProgram(graph).accessed_buffers()
    assert "in1" not in accessed and set(accessed) == set(want) - {"in1"}


def _stamped(name, gid=(0,), counts=(4,), **kw):
    return _Op(name, gid=gid, counts=list(counts), **kw)


def _program_ops(specs, built, path=()):
    """Ops from ``specs``: ``(name, kw)`` is an op, ``[...]`` a loop around its
    specs (trip 4, then 3 when nested), whose ops carry a stamped
    ``loop_member``. ``built`` then collapses the loops into ``LoopNode``s."""
    trips = (4, 3)
    out = []
    for spec in specs:
        if isinstance(spec, list):
            out.extend(_program_ops(spec, False, path + (len(path),)))
        elif not path:
            out.append(_Op(spec[0], **spec[1]))
        else:
            counts = trips[: len(path)]
            out.append(_stamped(spec[0], gid=path, counts=counts, **spec[1]))
    if built:
        graph = SimpleNamespace(operations=out)
        collapse(graph, inductions={0: _U[0], 1: _U[1]})
        assert any(isinstance(op, LoopNode) for op in out)
    return out


_LOOP_CASES = [
    # An input read in a loop: alive from the loop's entry to its end.
    (
        [("pre", {}), [("k0", {}), ("r", {"reads": ["in0"]}), ("k1", {})]],
        ["in0"],
        {"in0": (1, 4)},
    ),
    # A value born before the loop and read inside it.
    (
        [("v", {}), [("k0", {}), ("r", {"reads": ["v"]}), ("k1", {})]],
        [],
        {"v": (0, 4)},
    ),
    # A value read inside the loop and after it: only the start moves.
    (
        [
            ("pre", {}),
            [("k0", {}), ("r", {"reads": ["in0"]}), ("k1", {})],
            ("z", {"reads": ["in0"]}),
        ],
        ["in0"],
        {"in0": (1, 5)},
    ),
    # Born in the outer loop, read in the inner one: the inner loop decides.
    (
        [
            ("pre", {}),
            [
                ("v", {}),
                [("k0", {}), ("r", {"reads": ["v"]}), ("k1", {})],
                ("z", {}),
            ],
        ],
        [],
        {"v": (1, 5)},
    ),
]
_LOOP_CASE_IDS = ["input", "born-before", "read-after", "nested"]


def _lifetimes(ops, inputs=()):
    """``buffer_lifetimes`` of the program over ``ops``."""
    from torch_spyre._inductor.scratchpad.utils import buffer_lifetimes

    graph = SimpleNamespace(operations=ops, graph_input_names=list(inputs))
    return buffer_lifetimes(LoopProgram(graph))


@pytest.mark.parametrize("built", [False, True], ids=["stamped", "node"])
@pytest.mark.parametrize("specs, inputs, want", _LOOP_CASES, ids=_LOOP_CASE_IDS)
def test_buffer_lifetimes_widen_by_the_read_rule(specs, inputs, want, built):
    ops = _program_ops(specs, built)
    got = _lifetimes(ops, inputs)
    # Every op's own buffer lives over its slot, as (start, exclusive end); the
    # read rule widens the buffers in ``want``, and nothing else.
    slots = LoopProgram(ops, input_names=list(inputs)).ops()
    expected = {op.get_name(): (i, i + 1) for i, op in enumerate(slots)}
    assert got == {**expected, **want}


def test_buffer_lifetimes_skip_a_storage_reached_only_in_place():
    # alias -> mid -> target: mid is live over the loop, but no op names it.
    init = _Op("target", writes=["target"])
    k = _stamped("k")
    w = _stamped("alias", writes=["alias"], advance={0: 64})
    w.layout = _mutation(_storage("mid", _mutation(_storage("target"))))
    ops = [init, k, w, _Op("z")]
    got = _lifetimes(ops)
    assert LoopProgram(ops, input_names=()).live_interval("mid") == (1, 2)
    assert "mid" not in got
    assert got["alias"] == (1, 3)  # live from the loop's entry
    assert got["target"] == (0, 3)  # the storage some op names is widened


def test_buffer_lifetimes_widen_an_advancing_write_over_its_loop():
    # Each trip writes the next tile of w, so w stays live to the loop span's
    # end, plus 1 (exclusive), not only over its own slot (1, 2).
    ops = [_Op("pre"), _stamped("w", writes=["w"], advance={0: 64}), _stamped("k")]
    assert _lifetimes(ops) == {"pre": (0, 1), "w": (1, 3), "k": (2, 3)}


# ------------------------------------------------------- served_reads_by_buffer


def _served(ops, inputs=()):
    """``served_reads_by_buffer`` of the program over ``ops``."""
    from torch_spyre._inductor.scratchpad.utils import served_reads_by_buffer

    graph = SimpleNamespace(operations=ops, graph_input_names=list(inputs))
    return served_reads_by_buffer(LoopProgram(graph))


def test_served_reads_of_a_loop_free_program_are_the_flat_count():
    ops = [_Op("p"), _Op("a", reads=["p", "in0"]), _Op("b", reads=["p", "in0"])]
    got = _served(ops, ["in0"])
    # p: two reads after its write; in0: two reads less the clone-in.
    assert got["p"] == 2 and got["in0"] == 1


def test_a_read_fixed_across_the_loop_is_served_every_trip():
    ops = [_Op("p"), _stamped("k", reads=["p", "in0"])]
    got = _served(ops, ["in0"])
    assert got["p"] == 4 and got["in0"] == 3


def test_a_read_that_walks_the_buffer_is_served_once():
    walk = {"p": 64 * _U[0], "in0": 64 * _U[0]}
    ops = [_Op("p"), _stamped("k", reads=["p", "in0"], read_index=walk)]
    got = _served(ops, ["in0"])
    assert got["p"] == 1 and got["in0"] == 0


def test_two_reads_of_one_buffer_by_one_op_count_once_at_the_larger_count():
    # One read walks p, the other (at offset 512) is fixed: the op is one
    # accessing op, priced at its larger transfer count.
    k = _stamped("k", reads=["p", "p@512"], read_index={"p": 64 * _U[0]})
    assert _served([_Op("p"), k])["p"] == 4


def test_a_declared_trip_count_serves_its_maximum():
    from torch._inductor.virtualized import V

    from torch_spyre._inductor.pass_utils import declared_dims

    s70 = sympy.Symbol("s70", integer=True, positive=True)
    ops = [_stamped("k", counts=(s70,), reads=["in0"])]
    # The planner runs under a graph; this one has no hint to compare against.
    graph = SimpleNamespace(sizevars=SimpleNamespace())
    with declared_dims({"s70": (1, 8, 1)}), V.set_graph_handler(graph):
        assert _served(ops, ["in0"])["in0"] == 7  # 8 trips less the clone-in


def test_an_unbacked_trip_count_serves_one_read():
    ops = [_stamped("k", counts=(_U[2],), reads=["in0"])]
    assert _served(ops, ["in0"])["in0"] == 0


def test_each_level_estimates_its_own_trip_count():
    # An unbacked outer count (one trip, estimated) around a known inner one
    # (4 trips): the read is fixed at both levels, so it is served 1 * 4 times,
    # as cost_features prices it, not 1 for the unresolved product.
    ops = [_stamped("k", gid=(0, 1), counts=(_U[2], 4), reads=["in0"])]
    assert _served(ops, ["in0"])["in0"] == 3


def test_flat_served_reads_count_every_use_but_the_first():
    # The co-optimizing planner's count until #7373: one read per use after the
    # first (the producing write, or an input's clone-in), however many trips.
    from torch_spyre._inductor.scratchpad.utils import flat_served_reads

    assert flat_served_reads({"a": [0, 3, 5], "b": [2], "c": []}) == {
        "a": 2,
        "b": 0,
        "c": 0,
    }


def test_a_carry_updated_in_place_every_trip_is_served_every_trip():
    # c is produced before the loop, then read and rewritten in place by k on
    # each of the loop's 4 trips (an accumulator). Its first use is the
    # producing write; k reads the same addresses every trip, all from LX.
    ops = [_Op("c"), _stamped("k", reads=["c"], writes=["c"])]
    assert _served(ops)["c"] == 4


def test_estimated_access_transfers_estimates_each_level():
    # The one statement of the estimate that cost_features and the LX planner
    # share: each level's count estimated on its own, then multiplied. The exact
    # count (access_transfers) stays the symbolic product.
    from torch_spyre._inductor.loop_facts import access_transfers
    from torch_spyre._inductor.pass_utils import (
        estimated_access_transfers,
        op_read_writes,
    )

    op = _stamped("k", gid=(0, 1), counts=(_U[2], 4), reads=["in0"])
    (dep,) = [d for d in op_read_writes(op).reads if isinstance(d, MemoryDep)]
    assert estimated_access_transfers(op, dep) == 4
    assert access_transfers(op, dep) == 4 * _U[2]


def test_a_refused_advance_counts_one_read_and_is_counted():
    from torch_spyre._inductor import pass_counters
    from torch_spyre._inductor.pass_counters import COUNTERS

    # A loop-tiling (strict) op that lists none of its loop variables raises
    # LoopVariablePairingError when its advance is read.
    ops = [_Op("p"), _stamped("k", reads=["p"], hints=0, strict=True)]
    with pass_counters.counting():
        before = COUNTERS.snapshot()
        assert _served(ops)["p"] == 1
        refusals = COUNTERS.since(before).get(pass_counters.SERVED_READS_REFUSALS)
    assert refusals == 1


def test_served_reads_have_the_keys_of_liveness():
    from torch_spyre._inductor.scratchpad.utils import liveness

    ops = [_Op("p", reads=["in0"]), _stamped("k", reads=["p"])]
    graph = SimpleNamespace(operations=ops, graph_input_names=["in0", "in1"])
    program = LoopProgram(graph)
    assert list(_served(ops, ["in0", "in1"])) == list(liveness(program))
