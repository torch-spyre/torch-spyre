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


"""Unit tests for ``scheduled_queries.ScheduledProgram`` (CPU, stub scheduler
nodes over the stub ops of ``test_loop_queries``)."""

from types import SimpleNamespace

import pytest
import sympy
from torch._inductor.dependencies import ReadWrites, StarDep
from torch._inductor.ir import NopKernel
from torch._inductor.scheduler import (
    FusedSchedulerNode,
    NopKernelSchedulerNode,
)
from torch.utils._ordered_set import OrderedSet

from loop_stub_ops import _Op
from test_loop_queries import _mutation, _storage
from torch_spyre._inductor.loop_node import LoopCarryRecord, LoopNode
from torch_spyre._inductor.scheduled_queries import ScheduledProgram
from torch_spyre._inductor.scheduler import CountedLoopSchedulerNode


def _rw(reads=(), writes=()):
    return ReadWrites(OrderedSet(reads), OrderedSet(writes), OrderedSet())


def _leaf(op, renames=None, extra_reads=()):
    """A scheduler node for ``op``: its reads renamed by ``renames`` (IR name ->
    scheduler name), as ``update_mutated_names`` leaves them, plus
    ``extra_reads`` the scheduler alone records."""
    renames = dict(renames or {})
    rw = op.get_read_writes()
    reads = [d.rename(renames) for d in rw.reads] + list(extra_reads)
    return SimpleNamespace(
        node=op, read_writes=_rw(reads, rw.writes), mutation_renames=renames
    )


def _loop(name, children, trip=4, carries=(), reads=(), count_source=None):
    """A ``CountedLoopSchedulerNode`` over ``children``; ``reads`` are the loop
    node's own (external and fake) reads."""
    node = LoopNode(f"ir_{name}", [], induction=None, trip_count=trip, carries=carries)
    node.count_source = count_source
    loop = CountedLoopSchedulerNode.__new__(CountedLoopSchedulerNode)
    loop.snodes = list(children)
    loop.loop_count = trip
    loop.loop_node = node
    loop.read_writes = _rw(reads)
    loop.mutation_renames = {}
    return loop


def _fused(children):
    fused = FusedSchedulerNode.__new__(FusedSchedulerNode)
    fused.snodes = list(children)
    fused.read_writes = _rw()
    fused.mutation_renames = {}
    return fused


def _program(nodes, **kw):
    kw.setdefault("graph_inputs", ())
    kw.setdefault("alloc_id_of", lambda name: None)
    return ScheduledProgram(nodes, **kw)


def test_flat_bundle_matches_loop_program():
    a = _leaf(_Op("x"))
    b = _leaf(_Op("y", reads=["x"]))
    c = _leaf(_Op("z", reads=["y"]))
    p = _program([a, b, c])
    assert p.ops() == [a, b, c]
    assert p.live_interval("x") == (0, 1)
    assert p.live_interval("y") == (1, 2)


def test_counted_loop_children_get_slots():
    pre, l1, l2, q = (_leaf(_Op(n)) for n in ("p", "l1", "l2", "q"))
    loop = _loop("loop", [l1, l2], trip=6)
    p = _program([pre, loop, q])
    assert [p.slot(s) for s in (pre, l1, l2, q)] == [0, 1, 2, 3]
    assert p.step_of(0) == 0 and p.step_of(2) == 1 and p.step_of(3) == 2
    assert p.loops_of(l1) == (loop,) and p.loops_of(pre) == ()
    assert p.executions(l1) == 6 and p.executions(q) == 1


def test_nested_loops_and_fused_children_flatten():
    inner_op = _leaf(_Op("i"))
    inner = _loop("inner", [inner_op], trip=3)
    outer = _loop("outer", [_fused([_leaf(_Op("f"))]), inner], trip=2)
    p = _program([outer])
    assert [s.node.get_name() for s in p.ops()] == ["f", "i"]
    assert p.loops_of(inner_op) == (outer, inner)
    assert p.executions(inner_op) == 6


def test_a_bare_loop_bundle_is_one_step():
    l1, l2 = _leaf(_Op("t")), _leaf(_Op("u", reads=["t"]))
    p = _program([_loop("loop", [l1, l2])])
    assert p.step_of(0) == 0 and p.step_of(1) == 0
    assert p.live_interval("t") == (0, 1)


def test_body_temporary_ends_with_its_loop():
    pre, q = _leaf(_Op("p")), _leaf(_Op("q"))
    l1, l2 = _leaf(_Op("t")), _leaf(_Op("l2", reads=["t"]))
    p = _program([pre, _loop("loop", [l1, l2]), q])
    assert p.live_interval("t") == (1, 2)


def test_carry_spans_the_loop():
    # acc is made by l1 and read by l2; the carry keeps it to the loop's end.
    l1 = _leaf(_Op("acc"))
    l2 = _leaf(_Op("l2", reads=["acc"]))
    l3 = _leaf(_Op("l3"))
    rec = LoopCarryRecord(storage_name="acc", update_name="acc")
    p = _program([_leaf(_Op("p")), _loop("loop", [l1, l2, l3], carries=(rec,))])
    assert p.live_interval("acc") == (1, 3)


def test_count_source_lives_through_the_loop():
    # Only the loop node reads its count buffer (a fake StarDep).
    pre = _leaf(_Op("c"))
    body = [_leaf(_Op("l1")), _leaf(_Op("l2"))]
    p = _program([pre, _loop("loop", body, reads=[StarDep("c")])])
    assert p.live_interval("c") == (0, 2)


def test_a_loop_node_read_of_a_body_temporary_stays_in_the_body():
    # t is made by l1 and read by l2 every trip. Its read survives in the loop
    # node's merged reads (a dep unequal to the write), but the value never
    # leaves the trip, so it is not filed under the first leaf.
    l0 = _leaf(_Op("l0"))
    l1 = _leaf(_Op("t"))
    l2 = _leaf(_Op("l2", reads=["t"]))
    p = _program([_loop("loop", [l0, l1, l2], reads=[StarDep("t")])])
    assert p.live_interval("t") == (1, 2)


def test_a_loop_node_read_of_a_value_updated_in_place_still_widens():
    # l1 reads t and writes it again every trip, so t is read before the loop
    # makes it: the loop node's read keeps it live over the whole loop.
    l0 = _leaf(_Op("l0"))
    l1 = _leaf(_Op("t", reads=["t"]))
    l2 = _leaf(_Op("l2"))
    p = _program([_loop("loop", [l0, l1, l2], reads=[StarDep("t")])])
    assert p.live_interval("t") == (0, 2)


def test_a_scheduler_only_read_is_kept():
    a = _leaf(_Op("x"))
    b = _leaf(_Op("y"))
    c = _leaf(_Op("z"), extra_reads=[StarDep("x")])
    p = _program([a, b, c])
    assert p.live_interval("x") == (0, 2)
    assert p.uses("x") == [0, 2]


def test_mutation_renames_share_the_ir_interval():
    # buf3 is made by l1 and mutated in place by buf5 (scheduler name); a later
    # reader reads buf5 in scheduler names and buf3 in IR names.
    l1 = _leaf(_Op("buf3"))
    l2_op = _Op("buf5", reads=["buf3"])
    l2_op.layout = _mutation(_storage("buf3"))
    l2 = _leaf(l2_op)
    r = _leaf(_Op("r", reads=["buf3"]), renames={"buf3": "buf5"})
    p = _program([l1, l2, r, _leaf(_Op("q"))])
    assert p.live_interval("buf3") == p.live_interval("buf5") == (0, 2)
    assert p.storage_live_interval("buf5") == (0, 2)


def test_a_scheduler_rename_alone_joins_the_names():
    # No mutation layout on the writer: only the reader's rename says that the
    # scheduler's buf5 is the IR's buf3.
    l1, l2 = _leaf(_Op("buf3")), _leaf(_Op("buf5"))
    r = _leaf(_Op("r", reads=["buf3"]), renames={"buf3": "buf5"})
    p = _program([l1, l2, r])
    assert p.live_interval("buf5") == (0, 2)
    assert p.uses("buf5") == [0, 1, 2]


def test_alias_group_unions_storage():
    a, b = _leaf(_Op("a")), _leaf(_Op("b", reads=["a"]))
    c, d = _leaf(_Op("c")), _leaf(_Op("d", reads=["c"]))
    shared = {"a": 1, "c": 1}
    p = _program([a, b, c, d], alloc_id_of=shared.get)
    assert p.live_interval("a") == (0, 1) and p.live_interval("c") == (2, 3)
    assert p.storage_live_interval("a") == p.storage_live_interval("c") == (0, 3)
    assert p.storage_live_interval("b") == p.live_interval("b")


def test_storage_closes_over_renames_and_aliases():
    # buf5 renames buf3 (one class); buf5 shares an allocation with c, buf3
    # does not. Every name of the storage answers the same, from any side.
    l1, l2 = _leaf(_Op("buf3")), _leaf(_Op("buf5"))
    r = _leaf(_Op("r", reads=["buf3"]), renames={"buf3": "buf5"})
    c, d = _leaf(_Op("c")), _leaf(_Op("d", reads=["c"]))
    shared = {"buf5": 1, "c": 1}
    p = _program([l1, l2, r, c, d], alloc_id_of=shared.get)
    assert p.storage_live_interval("buf3") == (0, 4)
    assert p.storage_live_interval("buf5") == (0, 4)
    assert p.storage_live_interval("c") == (0, 4)


def test_written_never_read_has_an_interval():
    p = _program([_leaf(_Op(n)) for n in ("p", "l1", "l2", "out")])
    assert p.live_interval("out") == (3, 3)
    assert p.storage_live_interval("out") == (3, 3)


def test_unknown_name_is_none():
    p = _program([_leaf(_Op("x"))])
    assert p.live_interval("nope") is None
    assert p.storage_live_interval("nope") is None
    assert p.uses("nope") == []


def test_a_read_from_an_earlier_bundle_is_born_outside():
    # "e" is made by an earlier bundle. No op here writes it, so the engine finds it
    # born outside (not a graph input, and no adapter rule), and its read in the
    # loop widens over the loop.
    body = [_leaf(_Op("l1", reads=["e"])), _leaf(_Op("l2"))]
    p = _program([_loop("loop", body)])
    assert p.live_interval("e") == (0, 1)


class _Nop(NopKernel):
    """A stub allocation-only op (``fusion._is_vetted_nop``) with loop levels."""

    def __init__(self, name, gid, counts):  # noqa: D107 - dataclass init unwanted
        stub = _Op(name, gid=gid, counts=counts)
        self._name = name
        self.loop_member = stub.loop_member
        self._rw = stub.get_read_writes()

    def get_name(self):
        return self._name

    def get_operation_name(self):
        return self._name

    def get_read_writes(self):
        return self._rw

    __hash__ = object.__hash__

    def __eq__(self, other):
        return self is other


def test_hoisted_allocation_inside_loop_is_exempt():
    nop_op = _Nop("alloc", gid=(0, 1), counts=[2, 3])
    nop = NopKernelSchedulerNode.__new__(NopKernelSchedulerNode)
    nop.node = nop_op
    nop.read_writes = nop_op.get_read_writes()
    nop.mutation_renames = {}
    body = [_leaf(_Op("k")), nop]
    p = _program([_loop("loop", body, trip=2)])
    assert p.live_interval("alloc") == (1, 1)


def test_a_depth_mismatch_on_a_kernel_still_raises():
    w = _leaf(_Op("w", gid=(0, 1), counts=[2, 3]))
    p = _program([_loop("loop", [_leaf(_Op("k")), w], trip=2)])
    with pytest.raises(RuntimeError, match=r"w: 2 loop level\(s\)"):
        p.live_interval("w")


def test_executions_take_a_symbolic_trip_count():
    s = sympy.Symbol("s0", integer=True, positive=True)
    l1 = _leaf(_Op("l1"))
    p = _program([_loop("loop", [l1], trip=s)])
    assert p.executions(l1) == s
