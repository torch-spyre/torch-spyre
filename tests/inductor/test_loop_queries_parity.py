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

"""``LoopProgram``'s lifetimes on real compiles, checked against the graph itself.

Each case of ``test_loop_scheduler_review`` (plus two more, below) is compiled on
the device exactly as that file compiles it. At the hand-off
(``passes._hand_off_loop_nodes``, where ``graph.operations`` holds the nested
list) a program is built over every graph, and for every buffer:

- ``uses`` is the slots of the ops whose reads or writes name it, found by a
  walk over the ops apart from the program's index;
- every slot that accesses it (``uses``) lies inside its ``live_interval``;
- a buffer made before a loop (a graph input, or first used before it) that an op
  in the loop reads is live over the whole loop, and a carry is live over the innermost loop that
  holds its update (the value must survive the back edge);
- the interval lies inside the hull of the uses, the advancing spans, the spans of
  every loop holding a read and of every node listing it as a carry, so an
  interval that widens past every reason to is caught;
- every loop a write of it advances in (:func:`advancing_spans`, read with
  ``loop_facts``' affine reading rather than the program's own check) lies inside
  its ``live_interval``, so earlier tiles survive the later trips;
- a buffer written tile by tile is not LX-resident: the allocator's ``advancing``
  residency rule refuses it (an LX address cannot advance per tile), so it stays
  in HBM, where the pool merges aliases.

The hand-off is after the pass loop, so the graphs include what LX planning added
(clones, pad buffers, relayouts). ``test_scheduled_queries_parity`` imports the
cases and :func:`advancing_spans`.
"""

import contextlib
from unittest import mock

import pytest
from torch._inductor.dependencies import MemoryDep
from torch._inductor.ir import MutationLayoutSHOULDREMOVE

from torch_spyre._inductor import config
from torch_spyre._inductor import passes as ts_passes
from torch_spyre._inductor.loop_facts import _index_advance, is_looped
from torch_spyre._inductor.loop_node import LoopNode, top_level
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.pass_utils import op_read_writes
from torch_spyre._inductor.scratchpad.lx_context_switching import _is_lx_resident

from for_each_tile_fixtures import (
    paged_gather_kv_inputs,
    paged_gather_kv_one_hinted_fn,
)
from loop_stub_ops import _Op, _U
from test_loop_queries import _mutation, _storage
from test_loop_scheduler_review import (
    _CASES as _REVIEW_CASES,
    _compile,
    _cumsum_split_k_fn,
    _matmul_inputs,
)

# The review file's cases, plus cumsum_split_k (kept as a cumsum graph; since #4647
# it has no extern kernel in a loop body), and the two-scan paged gather, whose
# LX input clones the allocator hoists before their loops
# (``test_lx_input_clone_hoisted_before_a_loop_runs_once``; placement-only LX
# planning, as there, because the co-optimizing solve varies between compiles).
_CASES = {
    **_REVIEW_CASES,
    "cumsum_split_k": (_cumsum_split_k_fn, _matmul_inputs, None),
    "paged_gather_kv_lx_clones": (
        paged_gather_kv_one_hinted_fn,
        paged_gather_kv_inputs,
        lambda: config.patch({"co_optimizing_lx_planning": False}),
    ),
}


def advancing_spans(program: LoopProgram, name: str) -> list[tuple[int, int]]:
    """The spans an advancing write keeps ``name`` live over, one per write.

    For every ``MemoryDep`` write of every op that advances at some level (a
    nonzero ``_index_advance`` coefficient), the span of the outermost loop it
    advances in, when the write is ``name``, or when the write is the op's own
    name and ``name`` is down its target chain (:func:`_storages_written_through`).
    Read with ``loop_facts``' affine reading, apart from the model's own check."""
    spans = []
    for op in program.ops():
        loops = program.loops_of(op)
        if not loops or not is_looped(op):
            continue
        for dep in op_read_writes(op).writes:
            if not isinstance(dep, MemoryDep):
                continue
            levels = [i for i, a in enumerate(_index_advance(op, dep)) if a != 0]
            if not levels:
                continue
            names = {dep.name}
            if dep.name == op.get_name():
                names |= set(_storages_written_through(op))
            span = program.span(loops[levels[0]])
            if name in names and span is not None:
                spans.append(span)
    return spans


def _storages_written_through(op) -> list[str]:
    """The buffers an in-place write by ``op`` lands in: its target, then that
    buffer's target while it is itself an in-place write."""
    names = []
    layout = getattr(op, "layout", None)
    while isinstance(layout, MutationLayoutSHOULDREMOVE) and len(names) < 8:
        buf = layout.get_buffer()
        names.append(buf.get_name())
        layout = getattr(buf, "layout", None)
    return names


def _nodes(entries):
    for entry in entries:
        if isinstance(entry, LoopNode):
            yield entry
            yield from _nodes(entry.body)


def _answers(graph) -> dict:
    """For every buffer some op of ``graph`` names, or a graph input: the
    program's ``live_interval`` and ``uses``, and, found apart from the program's
    index (from ``op_read_writes``, its loops and spans, and the nodes' carry
    records), the slots that name it, the spans it must be live over, the spans
    it may be widened to, and its LX residency."""
    program = LoopProgram(graph)
    inputs = set(program.input_names())
    names = set(inputs)
    named: dict[str, set[int]] = {}
    read_loops: dict[str, list] = {}
    for op in program.ops():
        rw = op_read_writes(op)
        for name in {d.name for d in rw.reads | rw.writes}:
            named.setdefault(name, set()).add(program.slot(op))
        for name in {d.name for d in rw.reads}:
            read_loops.setdefault(name, []).extend(program.loops_of(op))
        names |= set(named)
        names |= set(_storages_written_through(op))
    by_name = {op.get_name(): op for op in program.ops()}
    carry_must: dict[str, list] = {}
    carry_may: dict[str, list] = {}
    for node in _nodes(top_level(graph.operations)):
        for carry in node.carries:
            carry_may.setdefault(carry.storage_name, []).append(program.span(node))
            update = by_name.get(carry.update_name)
            if update is not None and program.loops_of(update):
                carry_must.setdefault(carry.storage_name, []).append(
                    program.span(program.loops_of(update)[-1])
                )
    answers = {}
    for name in sorted(names):
        uses = sorted(named.get(name, ()))
        reads = [s for s in map(program.span, read_loops.get(name, ())) if s]
        spans = advancing_spans(program, name)
        # A graph input exists before every slot; anything else from its first use.
        born = -1 if name in inputs else (uses[0] if uses else None)
        must = [s for s in reads if born is not None and born < s[0]]
        must += [s for s in carry_must.get(name, ()) if s]
        may = [(u, u) for u in uses] + spans + reads
        may += [s for s in carry_may.get(name, ()) if s]
        answers[name] = {
            "interval": program.live_interval(name),
            "uses": program.uses(name),
            "named": uses,
            "spans": spans,
            "must": must,
            "hull": (min(s[0] for s in may), max(s[1] for s in may)) if may else None,
            "resident": _is_lx_resident(graph, name),
        }
    return answers


_RESULTS: dict[str, list[dict]] = {}


def _at_hand_off(case: str) -> list[dict]:
    """Compile ``case`` once per session; per graph handed off, the answers for
    every buffer."""
    if case in _RESULTS:
        return _RESULTS[case]
    graphs: list[dict] = []
    real = ts_passes._hand_off_loop_nodes

    def hand_off(graph):
        graphs.append(_answers(graph))
        real(graph)

    fn, make_args, extra_patch = _CASES[case]
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            mock.patch.object(ts_passes, "_hand_off_loop_nodes", hand_off)
        )
        _compile(fn, make_args(), extra_patch)
    assert graphs, "no graph reached the hand-off"
    _RESULTS[case] = graphs
    return graphs


def _covers(interval, lo, hi) -> bool:
    return interval is not None and interval[0] <= lo and interval[1] >= hi


@pytest.mark.parametrize("case", sorted(_CASES))
def test_uses_are_the_slots_whose_ops_name_the_buffer(case):
    differ = {
        f"{i}:{name}": (a["uses"], a["named"])
        for i, graph in enumerate(_at_hand_off(case))
        for name, a in graph.items()
        if a["uses"] != a["named"]
    }
    assert not differ, f"uses differ from the ops that name the buffer: {differ}"


@pytest.mark.parametrize("case", sorted(_CASES))
def test_live_interval_covers_every_loop_a_value_must_survive(case):
    """A read inside a loop of a value made before it, and a carry, keep the value
    live over that loop: each trip reads it again."""
    uncovered = {
        f"{i}:{name}": (a["interval"], a["must"])
        for i, graph in enumerate(_at_hand_off(case))
        for name, a in graph.items()
        if any(not _covers(a["interval"], lo, hi) for lo, hi in a["must"])
    }
    assert not uncovered, f"reads or carries outside the live interval: {uncovered}"
    assert any(a["must"] for graph in _at_hand_off(case) for a in graph.values()), (
        "no buffer of this case is read in a loop it was made before"
    )


@pytest.mark.parametrize("case", sorted(_CASES))
def test_live_interval_widens_only_for_a_use_a_read_a_carry_or_an_advance(case):
    wider = {
        f"{i}:{name}": (a["interval"], a["hull"])
        for i, graph in enumerate(_at_hand_off(case))
        for name, a in graph.items()
        if a["interval"] is not None
        and (a["hull"] is None or not _covers(a["hull"], *a["interval"]))
    }
    assert not wider, f"live intervals wider than any reason: {wider}"


@pytest.mark.parametrize("case", sorted(_CASES))
def test_live_interval_covers_every_use(case):
    outside = {
        f"{i}:{name}": (a["interval"], a["uses"])
        for i, graph in enumerate(_at_hand_off(case))
        for name, a in graph.items()
        if a["uses"] and not _covers(a["interval"], a["uses"][0], a["uses"][-1])
    }
    assert not outside, f"uses outside the live interval: {outside}"


@pytest.mark.parametrize("case", sorted(_CASES))
def test_live_interval_covers_every_advancing_write_loop(case):
    uncovered = {
        f"{i}:{name}": (a["interval"], a["spans"])
        for i, graph in enumerate(_at_hand_off(case))
        for name, a in graph.items()
        if any(not _covers(a["interval"], lo, hi) for lo, hi in a["spans"])
    }
    assert not uncovered, f"advancing writes outside the live interval: {uncovered}"


@pytest.mark.parametrize("case", sorted(_CASES))
def test_advancing_write_buffers_stay_out_of_lx(case):
    """A buffer written tile by tile stays in HBM: the allocator's ``advancing``
    residency rule refuses it, since an LX address cannot advance per tile. The
    correctness of a mutation alias written that way rests on the refusal too: the
    HBM pool merges aliases, and LX does not.

    A positive control makes the pin non-vacuous: where a case has such a buffer,
    some buffer of the same graphs is LX-resident, so ``_is_lx_resident`` is live
    there and "not resident" means the allocator refused it."""
    graphs = _at_hand_off(case)
    resident = {
        f"{i}:{name}": a["interval"]
        for i, graph in enumerate(graphs)
        for name, a in graph.items()
        if a["spans"] and a["resident"]
    }
    assert not resident, f"advancing-write buffers placed in LX: {resident}"
    if any(a["spans"] for graph in graphs for a in graph.values()):
        assert any(a["resident"] for graph in graphs for a in graph.values()), (
            "no buffer of this case is LX-resident at the hand-off, so the "
            "residency check cannot tell refused from unplaceable"
        )


# The helper on a hand-built tree (CPU, stub ops).


def test_advancing_spans_takes_the_outermost_advancing_loop_of_every_write():
    # Two pending loops; the second write of w advances at the inner level only,
    # and the alias write lands in its target.
    w = _Op("w", gid=(0, 1), counts=[2, 3], writes=["A", "B"])
    w._writes[1] = MemoryDep("B", _U[1] * 64, (), ())
    k = _Op("k", gid=(0,), counts=[2])
    alias = _Op("alias", gid=(2,), counts=[4], writes=["alias"], advance={0: 64})
    alias.layout = _mutation(_storage("target"))
    ops = [_Op("target"), k, w, _Op("z", gid=(0,), counts=[2]), alias]
    program = LoopProgram(ops, input_names=())
    assert advancing_spans(program, "A") == []  # A's index has no loop variable
    assert advancing_spans(program, "B") == [(2, 2)]  # the inner loop, not (1, 3)
    assert advancing_spans(program, "target") == [(4, 4)]
    assert advancing_spans(program, "alias") == [(4, 4)]
