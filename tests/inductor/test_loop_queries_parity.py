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

"""``LoopProgram``'s lifetimes against today's liveness, on real compiles.

Each case of ``test_loop_scheduler_review`` is compiled on the device exactly as
that file compiles it, and at the hand-off (``passes._hand_off_loop_nodes``, where
``graph.operations`` is the real nested list) two answers are computed for every
buffer: the model's ``live_interval`` and ``uses``, and today's
``calculate_liveness`` with ``counted_loop_lifetime_overrides`` applied (both
now live in the test oracle ``legacy_loop_lifetimes``). They must
agree, except where :func:`classified` names a difference the design expects: the
model answers *execution*, today's liveness answers *membership* (the design's
"Three relations, kept apart"). A classified difference must still be the one its
class predicts (:func:`difference_is_expected`; for an advancing write, exactly
today's interval widened over the write's loop), and ``uses`` must agree for every
buffer.

The hand-off is after the pass loop, so the graphs include what LX planning added
(clones, pad buffers, relayouts).
"""

import contextlib
from types import SimpleNamespace
from unittest import mock

import pytest
from torch._inductor.dependencies import MemoryDep
from torch._inductor.ir import MutationLayoutSHOULDREMOVE

from torch_spyre._inductor import config
from torch_spyre._inductor import passes as ts_passes
from torch_spyre._inductor.loop_facts import (
    _index_advance,
    counted_loop_path,
    is_looped,
)
from torch_spyre._inductor.loop_node import LoopNode, OpsView
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.pass_utils import op_read_writes
from torch_spyre._inductor.scratchpad.lx_context_switching import _is_lx_resident

from for_each_tile_fixtures import (
    paged_gather_kv_inputs,
    paged_gather_kv_one_hinted_fn,
)
from legacy_loop_lifetimes import (
    calculate_liveness,
    counted_loop_lifetime_overrides,
)
from loop_stub_ops import _Op, _U
from test_loop_queries import _Alloc, _mutation, _storage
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


def legacy_interval(
    liveness: dict[str, list[int]],
    starts: dict[str, int],
    ends: dict[str, int],
    name: str,
) -> tuple[int, int] | None:
    """Today's lifetime of ``name`` as inclusive slots, comparable with
    ``LoopProgram.live_interval``; ``None`` when ``name`` has no use.

    ``liveness`` is ``calculate_liveness(graph)``; ``starts`` and ``ends`` are
    ``counted_loop_lifetime_overrides(graph)``, whose ends are exclusive. Without an
    override the interval is the uses' range."""
    uses = liveness.get(name)
    if not uses:
        return None
    start = starts.get(name, uses[0])
    end = ends.get(name, uses[-1] + 1) - 1
    return (start, end)


def classified(program: LoopProgram, name: str) -> str | None:
    """Why ``program``'s answer for ``name`` may differ from today's liveness, or
    ``None`` when the two must agree.

    The model answers execution; ``calculate_liveness`` and
    ``counted_loop_lifetime_overrides`` place every op at its program position and
    take its loops from membership (``counted_loop_path``). The two differ exactly
    for an op whose execution is not its membership, so a buffer that such an op
    reads or writes is classified by the first such op, in program order:

    * ``"non-member-in-body"``: an op placed in a body whose membership differs from
      its placement (an LX clone the allocator puts beside a body consumer, an
      allocation for a pad target). It runs every trip where it is placed, so the
      model counts it in its loops; today's liveness treats it as outside them.

    * ``"advancing-write"``: some op's write of the buffer advances per trip, or
      an in-place write (``MutationLayoutSHOULDREMOVE``) of the op's own name
      advances and the buffer is the storage down its target chain, where its
      tiles land (:func:`advancing_spans` is not empty). The model keeps the
      buffer live over that loop (earlier tiles survive); today's liveness does
      not.

    Stage A3 uses this to tell an expected difference from one it must classify."""
    for op in program.ops():
        placement = program.placement(op)
        if not placement:
            continue
        rw = op_read_writes(op)
        if name not in {d.name for d in rw.reads | rw.writes}:
            continue
        if counted_loop_path(op) != tuple(loop.node.group_id for loop in placement):
            return "non-member-in-body"
    # Checked after the non-member case, so a buffer with both is named by that.
    if advancing_spans(program, name):
        return "advancing-write"
    return None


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


def difference_is_expected(
    classification: str | None,
    model: tuple[int, int] | None,
    legacy: tuple[int, int] | None,
    spans: list[tuple[int, int]] | tuple = (),
) -> bool:
    """Whether the model's lifetime differs from today's the way ``classification``
    predicts (equal is always fine).

    * ``"non-member-in-body"``: the op runs every trip, so the model's interval
      covers today's (the loop widening can only add).
    * ``"advancing-write"``: the tile-by-tile write widens today's interval over
      the loop it advances in, and nothing more: the model's interval is exactly
      the hull of today's and of ``spans`` (:func:`advancing_spans`), so a model
      that widens too far is rejected as well as one that does not cover.

    Anything else, including an unclassified difference, is not expected."""
    if model == legacy:
        return True
    if classification == "advancing-write":
        parts = list(spans) + ([legacy] if legacy is not None else [])
        if not parts:
            return False
        return model == (min(p[0] for p in parts), max(p[1] for p in parts))
    if model is None or legacy is None:
        return False
    if classification == "non-member-in-body":
        return model[0] <= legacy[0] and model[1] >= legacy[1]
    return False


def _answers(graph) -> dict:
    """Both answers for every buffer of ``graph``, at this point of the pipeline."""
    flat = SimpleNamespace(
        operations=OpsView(graph.operations),
        graph_input_names=graph.graph_input_names,
    )
    liveness = calculate_liveness(flat)
    starts, ends = counted_loop_lifetime_overrides(flat)
    program = LoopProgram(graph)
    names = set(liveness) | set(program.input_names())
    for op in program.ops():
        rw = op_read_writes(op)
        names |= {d.name for d in rw.reads | rw.writes}
    out = {}
    for name in sorted(names):
        legacy_uses = list(liveness.get(name, ()))
        out[name] = {
            "model": program.live_interval(name),
            "legacy": legacy_interval(liveness, starts, ends, name),
            "model_uses": program.uses(name),
            "legacy_uses": legacy_uses,
            "classification": classified(program, name),
            "spans": advancing_spans(program, name),
            "resident": _is_lx_resident(graph, name),
        }
    return out


_RESULTS: dict[str, list[dict]] = {}


def _at_hand_off(case: str) -> list[dict]:
    """Compile ``case`` once per session; per graph handed off, both answers for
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


def _diffs_at_hand_off(case: str) -> dict:
    """``{name: (model, legacy, classification, spans)}`` for every buffer whose
    live interval differs, over the graphs ``case`` hands off."""
    diffs = {}
    for i, graph in enumerate(_at_hand_off(case)):
        for name, a in graph.items():
            if a["model"] != a["legacy"]:
                diffs[f"{i}:{name}"] = (
                    a["model"],
                    a["legacy"],
                    a["classification"],
                    a["spans"],
                )
    return diffs


@pytest.mark.parametrize("case", sorted(_CASES))
def test_live_intervals_match_todays_liveness_except_classified_differences(case):
    # A classified difference must be exactly the one its classification predicts.
    diffs = _diffs_at_hand_off(case)
    wrong = {
        n: d
        for n, d in diffs.items()
        if not difference_is_expected(d[2], d[0], d[1], d[3])
    }
    assert not wrong, wrong


@pytest.mark.parametrize("case", sorted(_CASES))
def test_uses_match_calculate_liveness(case):
    # Every buffer, classified or not: the model's uses are today's.
    mismatched = {
        f"{i}:{name}": (a["model_uses"], a["legacy_uses"])
        for i, graph in enumerate(_at_hand_off(case))
        for name, a in graph.items()
        if a["model_uses"] != a["legacy_uses"]
    }
    assert not mismatched, mismatched


@pytest.mark.parametrize("case", sorted(_CASES))
def test_advancing_write_differences_stay_out_of_lx(case):
    """``live_interval`` is what the allocator uses for loop lifetimes, and for a
    buffer written tile by tile it is wider than the legacy interval. Every such
    buffer is a mutation target or alias, which the allocator refuses for LX, so it
    stays in HBM. Correctness of mutation aliases rests on that refusal: the HBM
    pool merges aliases, and LX does not. If one of these buffers became
    LX-resident, the widened interval would no longer be the whole story.

    A positive control makes the pin non-vacuous: where a case has such a buffer,
    some buffer of the same graphs is LX-resident, so ``_is_lx_resident`` is live
    there and "not resident" means the allocator refused it."""
    resident = {
        f"{i}:{name}": {
            "model": a["model"],
            "legacy": a["legacy"],
            "classification": a["classification"],
        }
        for i, graph in enumerate(_at_hand_off(case))
        for name, a in graph.items()
        if a["model"] != a["legacy"]
        and a["classification"] == "advancing-write"
        and a["resident"]
    }
    assert not resident, f"advancing-write buffers placed in LX: {resident}"
    graphs = _at_hand_off(case)
    if any(
        a["model"] != a["legacy"] and a["classification"] == "advancing-write"
        for graph in graphs
        for a in graph.values()
    ):
        assert any(a["resident"] for graph in graphs for a in graph.values()), (
            "no buffer of this case is LX-resident at the hand-off, so the "
            "residency check cannot tell refused from unplaceable"
        )


# The helpers on hand-built trees (CPU, stub ops). None of the compiled cases above
# has a non-member op in a body, so these exercise it.


def _body(*ops):
    return LoopNode("n0", list(ops), induction=None, trip_count=4, group_id=0)


def test_legacy_interval_applies_the_overrides_with_an_exclusive_end():
    liveness = {"x": [2, 5], "in0": []}
    assert legacy_interval(liveness, {}, {}, "x") == (2, 5)
    assert legacy_interval(liveness, {"x": 1}, {"x": 8}, "x") == (1, 7)
    assert legacy_interval(liveness, {}, {}, "in0") is None
    assert legacy_interval(liveness, {}, {}, "nope") is None


def test_difference_is_expected_accepts_only_the_predicted_direction():
    assert difference_is_expected(None, (1, 4), (1, 4))
    assert not difference_is_expected(None, (1, 4), (2, 4))
    # A non-member runs every trip: the model may only cover more.
    assert difference_is_expected("non-member-in-body", (0, 5), (1, 4))
    assert not difference_is_expected("non-member-in-body", (2, 4), (1, 4))
    assert not difference_is_expected("non-member-in-body", (1, 3), (1, 4))
    # An advancing write: exactly today's interval widened over the write's loops.
    assert difference_is_expected("advancing-write", (0, 5), (2, 5), [(0, 3)])
    assert difference_is_expected("advancing-write", (0, 9), (2, 5), [(0, 3), (4, 9)])
    assert not difference_is_expected("advancing-write", (2, 4), (2, 5), [(0, 3)])
    # Widened past the write's loop, or with no loop to widen over: rejected.
    assert not difference_is_expected("advancing-write", (0, 9), (2, 5), [(0, 3)])
    assert not difference_is_expected("advancing-write", (0, 5), (2, 5))
    # A storage no op names is live over the write's loop alone.
    assert difference_is_expected("advancing-write", (1, 2), None, [(1, 2)])
    assert not difference_is_expected("advancing-write", (0, 2), None, [(1, 2)])


def test_classified_names_a_non_member_op_in_a_body():
    member = _Op("m", gid=(0,), counts=[4], reads=["x"])
    clone = _Op("clone", reads=["x"])  # no loop_member: placed, not a member
    program = LoopProgram([_Op("x"), _body(member, clone)])
    assert classified(program, "x") == "non-member-in-body"
    assert classified(program, "clone") == "non-member-in-body"
    assert classified(program, "m") is None


def test_classified_names_an_allocation_in_a_body_a_non_member():
    # It runs every trip where it is placed; today's liveness, by membership,
    # puts it outside the loop.
    reader = _Op("r", gid=(0,), counts=[4], reads=["buf"])
    program = LoopProgram([_body(_Alloc("buf"), reader)])
    assert classified(program, "buf") == "non-member-in-body"


def test_classified_names_an_advancing_write():
    w = _Op("w", gid=(0,), counts=[4], writes=["OUT"], advance={0: 64})
    whole = _Op("whole", gid=(0,), counts=[4], writes=["T"])
    program = LoopProgram([w, whole, _Op("r", reads=["OUT"])], input_names=())
    assert classified(program, "OUT") == "advancing-write"
    assert classified(program, "T") is None


def test_classified_names_the_storage_of_an_advancing_alias_write():
    w = _Op("alias", gid=(0,), counts=[4], writes=["alias"], advance={0: 64})
    w.layout = _mutation(_storage("mid", _mutation(_storage("target"))))
    plain = _Op("plain", gid=(0,), counts=[4], writes=["plain"])
    plain.layout = _mutation(_storage("other"))
    program = LoopProgram([_Op("target"), _Op("other"), w, plain], input_names=())
    assert classified(program, "target") == "advancing-write"
    assert classified(program, "mid") == "advancing-write"
    assert classified(program, "alias") == "advancing-write"
    assert classified(program, "other") is None  # its write does not advance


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
    assert classified(program, "B") == "advancing-write"
    assert classified(program, "A") is None
