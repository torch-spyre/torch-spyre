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


"""``ScheduledProgram``'s storage intervals, as the HBM pool takes them, against
the scheduler's own accesses, on real compiles.

The cases of ``test_loop_queries_parity`` are compiled on the device with LX
planning on and off. At the pool's call site (``_bundle_live_ranges``, once per
bundle) a ``ScheduledProgram`` is built over the same nodes, and for every pool
candidate:

- the pool's range is the program's ``storage_live_interval``, in slots;
- every access the scheduler records to the candidate's storage (the names that
  share it through a scheduler rename, an in-place write, or one allocation)
  must lie inside its ``storage_live_interval``, in slots: a
  leaf's ``read_writes`` at its slot, and a loop node's own reads over the loop's
  whole span, except a read of a body temporary (a name the loop's leaves write
  before any of them reads it, in scheduler names). This check does not go
  through the engine, so a read the program loses or files under the wrong name
  fails it;
- every storage a loop reads again on its next trip must be live over the loop's
  whole span: one the loop node itself reads (its count buffer, reads from
  outside; not a body temporary), one whose first access in the body is a read
  (born outside the loop),
  and a carry of the loop that holds its update directly. Also judged from the
  scheduler's records, so a widening the program drops fails it. A storage
  written tile by tile must be live over the outermost loop the write advances
  in, read with ``loop_facts``' affine reading (``advancing_spans``) rather than
  the engine's own check.

- the interval is no wider than that: each of its ends is a slot where the
  scheduler records an access to the storage, or an end of a loop span one of
  the widenings above requires of it. A too-wide interval is safe but wastes
  pool bytes, and only this check sees it.

Together these are what A4b relies on, since the pool frees a block at the
interval's end. ``test_live_storages_never_share_pool_bytes`` checks the
placement against those intervals: the allocator and alias grouping, not the
intervals themselves.

It also checks that no allocation-only op is scheduled inside a loop of a pool
bundle, and that a program over the whole schedule answers: where it holds an
allocation the scheduler hoisted out of its loop, only because of the depth
exemption. Every run must reach a pool bundle with a candidate, unless it is
declared in ``_NO_POOL_BUNDLE``: otherwise the checks above would pass with
nothing to check.
"""

import contextlib
from unittest import mock

import pytest
from torch._inductor.scheduler import FusedSchedulerNode
from torch._inductor.virtualized import V

from torch_spyre._inductor import config
from torch_spyre._inductor import hbm_pool_planning as hbm
from torch_spyre._inductor import passes as ts_passes
from torch_spyre._inductor.fusion import _is_hoistable_node
from torch_spyre._inductor.loop_facts import is_looped, loop_depth
from torch_spyre._inductor.pass_utils import op_read_writes
from torch_spyre._inductor.scheduled_queries import ScheduledProgram
from torch_spyre._inductor.scheduler import CountedLoopSchedulerNode

from test_loop_queries_parity import (
    _CASES,
    _storages_written_through,
    advancing_spans,
)
from test_loop_scheduler_review import _compile


_RESULTS: dict[tuple[str, bool], list[dict]] = {}
_WHOLE: dict[tuple[str, bool], dict] = {}


class _NoExemption(ScheduledProgram):
    def _exempt(self, op):
        return False


def _whole_schedule_record(nodes) -> dict:
    """A program over the whole post-fusion list (every bundle), as a pass that
    asks about the schedule as a whole would build it: whether it answers, the
    allocation-only ops whose loop depth is not where the schedule put them (the
    ones the depth exemption admits), and whether it answers without it."""
    record: dict = {}
    try:
        program = ScheduledProgram(nodes)
        names = program._program.accessed_buffers()
        for name in names:
            program.storage_live_interval(name)
        record["misplaced_allocations"] = sorted(
            leaf.get_name()
            for leaf in program.ops()
            if _is_hoistable_node(leaf)
            and is_looped(leaf.node)
            and loop_depth(leaf.node) != len(program.loops_of(leaf))
        )
    except Exception as e:  # noqa: BLE001 - recorded and asserted on below
        record["error"] = f"{type(e).__name__}: {e}"
        return record
    try:
        bare = _NoExemption(nodes)
        for name in names:
            bare.live_interval(name)
        record["without_exemption"] = "answers"
    except RuntimeError as e:
        record["without_exemption"] = f"raises: {e}"
    return record


def _bundle_record(nodes, alloc_id_of, taken) -> dict:
    """For every candidate of one bundle, the range the pool took (``taken``) and
    the program's interval, or the error the program raised (reported by the test
    rather than failing the compile)."""
    try:
        program = ScheduledProgram(nodes, alloc_id_of=alloc_id_of)
        candidates = {}
        for name in taken:
            candidates[name] = {
                "slots": program.storage_live_interval(name),
                "taken": taken[name],
            }
        accesses = _scheduler_accesses(nodes, program)
        required: dict[str, list[tuple[int, int]]] = {}
        uncovered = _widening_misses(nodes, program, alloc_id_of, required)
        storage_of = _storages(nodes, accesses, alloc_id_of)
        for name, c in candidates.items():
            storage = storage_of(name)
            iv = program.storage_live_interval(name)
            touched = {t for n in storage for t in accesses.get(n, ())}
            c["missed"] = sorted(
                t for t in touched if iv is None or not iv[0] <= t <= iv[1]
            )
            # An end is an access, or an end of a span a widening requires.
            ends = set(touched)
            for n in storage:
                for lo, hi in required.get(n, ()):
                    ends.update((lo, hi))
            # A candidate the scheduler records no access to fails with both ends,
            # even where a widening span covers them: the program and the
            # scheduler disagree about its names.
            if iv is None:
                c["loose"] = []
            elif not touched:
                c["loose"] = list(iv)
            else:
                c["loose"] = [t for t in iv if t not in ends]
        nops = [
            leaf.get_name()
            for leaf in program.ops()
            if _is_hoistable_node(leaf) and program.loops_of(leaf)
        ]
    except Exception as e:  # noqa: BLE001 - recorded and asserted on below
        return {"error": f"{type(e).__name__}: {e}"}
    return {
        "candidates": candidates,
        "uncovered": uncovered,
        "nops_in_loops": nops,
        "steps": len(nodes),
    }


def _leaves(snode):
    """The leaf scheduler nodes under ``snode``, in schedule order."""
    if isinstance(snode, (CountedLoopSchedulerNode, FusedSchedulerNode)):
        children = (
            snode.snodes
            if isinstance(snode, CountedLoopSchedulerNode)
            else snode.get_nodes()
        )
        for child in children:
            yield from _leaves(child)
    else:
        yield snode


def _storages(nodes, accesses, alloc_id_of):
    """``name`` -> every name that shares its storage, read from the scheduler's
    records, not the engine: a leaf's ``mutation_renames`` (the IR name and its
    scheduler rename), an in-place write and the buffers it lands in, and names
    with one allocation (``alloc_id_of``)."""
    parent: dict[str, str] = {}

    def find(n):
        parent.setdefault(n, n)
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    def join(a, b):
        parent[find(a)] = find(b)

    for snode in nodes:
        for leaf in _leaves(snode):
            for ir_name, sched_name in leaf.mutation_renames.items():
                join(ir_name, sched_name)
            if leaf.node is not None:
                for target in _storages_written_through(leaf.node):
                    join(target, leaf.node.get_name())
    by_alloc: dict[int, str] = {}
    for n in accesses:
        alloc_id = alloc_id_of(n)
        if alloc_id is not None:
            join(n, by_alloc.setdefault(alloc_id, n))

    def storage_of(name):
        alloc_id = alloc_id_of(name)
        if alloc_id is not None and alloc_id in by_alloc:
            join(name, by_alloc[alloc_id])
        root = find(name)
        return {n for n in list(parent) if find(n) == root}

    return storage_of


def _made_each_trip(loop) -> set[str]:
    """Scheduler names the loop's leaves write before any of them reads (a leaf
    that reads and writes a name reads it first): body temporaries. A loop node's
    read of one does not cross the trip."""
    read: set[str] = set()
    made: set[str] = set()
    for leaf in _leaves(loop):
        rw = leaf.read_writes
        read.update(d.name for d in rw.reads)
        made.update(d.name for d in rw.writes if d.name not in read)
    return made


def _widening_misses(nodes, program, alloc_id_of, required=None) -> dict[str, tuple]:
    """Storages a loop must keep alive over its whole span, but whose
    ``storage_live_interval`` does not cover it. Judged from the scheduler's own
    records, not the engine: a storage the loop node itself reads (its count
    buffer, external reads; not a body temporary), one whose first access in the body is a read (born
    outside the loop, or carried round the back edge), and a carry the IR loop
    declares, are read again on the next trip. A storage written tile by tile is
    live over the outermost loop its write advances in (``advancing_spans``, read
    through ``loop_facts``, not the engine). Each span required of a name is
    added to ``required[name]``, if given."""
    slots = {id(leaf): program.slot(leaf) for leaf in program.ops()}
    spans: dict[int, list[int]] = {}
    for leaf in program.ops():
        for loop in program.loops_of(leaf):
            spans.setdefault(id(loop), []).append(slots[id(leaf)])

    def storage(name):
        alloc_id = alloc_id_of(name)
        return ("alloc", alloc_id) if alloc_id is not None else ("name", name)

    misses: dict[str, tuple] = {}
    # By the IR op's (buffer) name: a carry's update_name names the buffer.
    by_name = {leaf.node.get_name(): leaf for leaf in program.ops()}

    def require(name, span, why):
        iv = program.storage_live_interval(name)
        lo, hi = min(span), max(span)
        if required is not None:
            required.setdefault(name, []).append((lo, hi))
        if iv is None or iv[0] > lo or iv[1] < hi:
            misses[f"{name}@{lo}-{hi}"] = (why, iv)

    def visit(snode):
        if isinstance(snode, CountedLoopSchedulerNode):
            span = spans.get(id(snode))
            if span:
                made = _made_each_trip(snode)
                for dep in snode.read_writes.reads:
                    if dep.name not in made:
                        require(dep.name, span, "loop-node read")
                ir_loop = getattr(snode, "loop_node", None)
                for carry in getattr(ir_loop, "carries", ()):
                    # The loop whose body holds the update directly carries the
                    # value round its back edge; an outer loop that also lists
                    # the carry resets it every trip (see LoopProgram).
                    update = by_name.get(carry.update_name)
                    holder = (
                        program.loops_of(update)[-1]
                        if update is not None and program.loops_of(update)
                        else snode
                    )
                    if holder is snode:
                        require(carry.storage_name, span, "carry")
                seen: set = set()
                for leaf in _leaves(snode):
                    rw = leaf.read_writes
                    read = {d.name for d in rw.reads}
                    for name in dict.fromkeys(d.name for d in (*rw.reads, *rw.writes)):
                        key = storage(name)
                        if key in seen:
                            continue
                        seen.add(key)
                        if name in read:
                            require(name, span, "first access is a read")
            for child in snode.snodes:
                visit(child)
        elif isinstance(snode, FusedSchedulerNode):
            for child in snode.get_nodes():
                visit(child)

    for snode in nodes:
        visit(snode)
    # The engine program over the loop shells: its slots are the scheduled ones.
    engine = program._program
    written: set[str] = set()
    for op in engine.ops():
        if engine.loops_of(op) and not program._exempt(op):
            written.update(d.name for d in op_read_writes(op).writes)
            written.update(_storages_written_through(op))
    for name in sorted(written):
        for span in advancing_spans(engine, name):
            require(name, span, "advancing write")
    return misses


def _scheduler_accesses(nodes, program) -> dict[str, set[int]]:
    """Scheduler name -> the slots of every access the scheduler records: a leaf's
    reads and writes at its slot, a loop node's own reads over its span (but not
    a read of a body temporary, which its leaves record at their own slots)."""
    slots = {id(leaf): program.slot(leaf) for leaf in program.ops()}
    spans: dict[int, list[int]] = {}
    for leaf in program.ops():
        for loop in program.loops_of(leaf):
            spans.setdefault(id(loop), []).append(slots[id(leaf)])
    out: dict[str, set[int]] = {}

    def visit(snode):
        if isinstance(snode, CountedLoopSchedulerNode):
            span = spans.get(id(snode), [])
            made = _made_each_trip(snode)
            for dep in snode.read_writes.reads:
                if dep.name not in made:
                    out.setdefault(dep.name, set()).update(span)
            for child in snode.snodes:
                visit(child)
        elif isinstance(snode, FusedSchedulerNode):
            for child in snode.get_nodes():
                visit(child)
        else:
            rw = snode.read_writes
            for dep in (*rw.reads, *rw.writes):
                out.setdefault(dep.name, set()).add(slots[id(snode)])

    for snode in nodes:
        visit(snode)
    return out


def _at_pool(case: str, lx: bool) -> list[dict]:
    """Compile ``case`` once per session per LX setting; one record per bundle the
    pool computed live ranges for."""
    key = (case, lx)
    if key in _RESULTS:
        return _RESULTS[key]
    records: list[dict] = []
    real = hbm._bundle_live_ranges

    def live_ranges(nodes, pool_candidates, alloc_id_of):
        taken = real(nodes, pool_candidates, alloc_id_of)
        record = _bundle_record(nodes, alloc_id_of, taken)
        # What the byte check needs: the pool writes "hbm_pool" into each
        # allocation dict after this returns, so the dict is read after compile.
        record["placement"] = {
            name: (
                iv,
                hbm._compute_size_bytes(name),
                V.graph.get_buffer(name).get_layout().allocation,
            )
            for name, iv in taken.items()
        }
        records.append(record)
        return taken

    post_fusion = ts_passes.CustomPostFusionPasses.__call__

    def whole_schedule(self, nodes):
        out = post_fusion(self, nodes)
        _WHOLE[key] = _whole_schedule_record(out)
        return out

    fn, make_args, extra_patch = _CASES[case]

    @contextlib.contextmanager
    def patches():
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                config.patch({"lx_planning": lx, "hbm_pool_planning": True})
            )
            stack.enter_context(
                mock.patch.object(hbm, "_bundle_live_ranges", live_ranges)
            )
            stack.enter_context(
                mock.patch.object(
                    ts_passes.CustomPostFusionPasses, "__call__", whole_schedule
                )
            )
            if extra_patch is not None:
                stack.enter_context(extra_patch())
            yield

    _compile(fn, make_args(), patches)
    _RESULTS[key] = records
    return records


_PARAMS = [
    pytest.param(case, lx, id=f"{case}-{'lx' if lx else 'nolx'}")
    for case in sorted(_CASES)
    for lx in (True, False)
]


# Runs in which the pool computes no live ranges, because no bundle has a pool
# candidate: with LX planning on, these cases' intermediates are placed in LX, and
# the buffers left in HBM are not pool-eligible.
_NO_POOL_BUNDLE = {
    ("split_k", True): "no pool candidate with LX planning on",
}


@pytest.mark.parametrize("case, lx", _PARAMS)
def test_case_reaches_the_pool(case, lx):
    """The record-based tests check nothing in a run that reaches no pool bundle, so
    every run must reach one with a candidate, except those in ``_NO_POOL_BUNDLE``.
    A listed run must still reach none, so a stale entry fails too."""
    records = _at_pool(case, lx)
    candidates = sum(len(r.get("candidates", {})) for r in records)
    if (case, lx) in _NO_POOL_BUNDLE:
        assert not records, (
            f"{case} (lx={lx}) now reaches {len(records)} pool bundle(s) with "
            f"{candidates} candidate(s): remove it from _NO_POOL_BUNDLE"
        )
    else:
        assert records and candidates, (
            f"{case} (lx={lx}) reaches {len(records)} pool bundle(s) with "
            f"{candidates} candidate(s): the parity checks see nothing"
        )


@pytest.mark.parametrize("case, lx", _PARAMS)
def test_pool_takes_the_programs_interval(case, lx):
    """The pool's range for every candidate is the program's
    ``storage_live_interval``, so the other checks judge what the pool used."""
    records = _at_pool(case, lx)
    errors = [r["error"] for r in records if "error" in r]
    assert not errors, errors
    not_taken = {
        f"bundle{i}:{name}": (c["taken"], c["slots"])
        for i, r in enumerate(records)
        for name, c in r["candidates"].items()
        if c["taken"] != c["slots"]
    }
    assert not not_taken, (
        f"{case} (lx={lx}): pool range is not the program's: {not_taken}"
    )


@pytest.mark.parametrize("case, lx", _PARAMS)
def test_live_storages_never_share_pool_bytes(case, lx):
    """Two pooled storages whose slot intervals overlap are live at once, so their
    pool bytes ``[offset, offset + size)`` must be disjoint. Aliases share one
    allocation dict and are one storage."""
    clashes = []
    for i, r in enumerate(_at_pool(case, lx)):
        storages: dict[int, tuple] = {}
        for name, (iv, size, allocation) in r.get("placement", {}).items():
            offset = allocation.get("hbm_pool")
            if offset is not None:
                storages.setdefault(id(allocation), (name, iv, offset, size))
        placed = sorted(storages.values())
        for j, (a, a_iv, a_off, a_size) in enumerate(placed):
            for b, b_iv, b_off, b_size in placed[j + 1 :]:
                live_together = a_iv[0] <= b_iv[1] and b_iv[0] <= a_iv[1]
                share_bytes = a_off < b_off + b_size and b_off < a_off + a_size
                if live_together and share_bytes:
                    clashes.append((f"bundle{i}", a, a_iv, b, b_iv))
    assert not clashes, f"{case} (lx={lx}): {clashes}"


@pytest.mark.parametrize("case, lx", _PARAMS)
def test_every_scheduler_access_inside_storage_interval(case, lx):
    records = _at_pool(case, lx)
    errors = [r["error"] for r in records if "error" in r]
    assert not errors, errors
    missed = {
        f"bundle{i}:{name}": c["missed"]
        for i, r in enumerate(records)
        for name, c in r["candidates"].items()
        if c["missed"]
    }
    assert not missed, f"{case} (lx={lx}): accesses outside the interval: {missed}"


@pytest.mark.parametrize("case, lx", _PARAMS)
def test_every_interval_ends_on_an_access_or_its_loop(case, lx):
    """The other checks catch an interval that is too narrow; this one catches one
    that is too wide, which would only waste pool bytes. Each end of a
    candidate's ``storage_live_interval`` must be a slot where the scheduler
    records an access to the storage, or an end of a loop span that
    ``_widening_misses`` requires of it. A candidate the scheduler records no
    access to fails too, rather than going unchecked by every access test."""
    records = _at_pool(case, lx)
    errors = [r["error"] for r in records if "error" in r]
    assert not errors, errors
    loose = {
        f"bundle{i}:{name}": (c["slots"], c["loose"])
        for i, r in enumerate(records)
        for name, c in r["candidates"].items()
        if c["loose"]
    }
    assert not loose, f"{case} (lx={lx}): interval ends on no access: {loose}"


@pytest.mark.parametrize("case, lx", _PARAMS)
def test_loop_widening_covers_the_span(case, lx):
    records = _at_pool(case, lx)
    errors = [r["error"] for r in records if "error" in r]
    assert not errors, errors
    uncovered = {
        f"bundle{i}:{k}": v
        for i, r in enumerate(records)
        for k, v in r["uncovered"].items()
    }
    assert not uncovered, f"{case} (lx={lx}): loop spans not covered: {uncovered}"


@pytest.mark.parametrize("case, lx", _PARAMS)
def test_no_allocation_only_op_inside_a_scheduled_loop(case, lx):
    found = {
        f"bundle{i}": r["nops_in_loops"]
        for i, r in enumerate(_at_pool(case, lx))
        if r.get("nops_in_loops")
    }
    assert not found, found


@pytest.mark.parametrize("case, lx", _PARAMS)
def test_whole_schedule_answers(case, lx):
    """A program over every bundle at once answers. Where it holds an allocation the
    scheduler hoisted out of its loop (a top-level nop whose loop depth is not its
    placement), it answers only because of the depth exemption: without it the
    engine raises."""
    _at_pool(case, lx)
    record = _WHOLE[(case, lx)]
    assert "error" not in record, record["error"]
    if record["misplaced_allocations"]:
        assert record["without_exemption"].startswith("raises"), record
    else:
        assert record["without_exemption"] == "answers", record
