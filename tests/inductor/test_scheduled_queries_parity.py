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


"""``ScheduledProgram``'s storage intervals against the HBM pool's live ranges and
the scheduler's own accesses, on real compiles.

The cases of ``test_loop_queries_parity`` are compiled on the device with LX
planning on and off. At the pool's call site (``_compute_live_ranges``, once per
bundle) a ``ScheduledProgram`` is built over the same nodes, and for every pool
candidate:

- its ``storage_live_interval``, projected from slots onto the bundle's direct
  children (``step_of``), must lie inside today's range. Today's rule treats a
  counted loop as one opaque step, so the program may only narrow it: an interval
  that reaches outside would keep a lifetime the pool does not, a sign the
  program sees accesses the pool's rule misses;
- every access the scheduler records to the candidate's storage (the names that
  share its allocation) must lie inside its ``storage_live_interval``, in slots: a
  leaf's ``read_writes`` at its slot, and a loop node's own reads over the loop's
  whole span. This check does not go through the engine, so a read the program
  loses or files under the wrong name fails it. It is what A4b relies on: the
  pool will free a block at the interval's end.

It also checks the open question of the design's rule 2: no allocation-only op is
scheduled inside a loop of a pool bundle, so the depth-check exemption is not
needed there.
"""

import contextlib
from unittest import mock

import pytest
from torch._inductor.scheduler import FusedSchedulerNode

from torch_spyre._inductor import config
from torch_spyre._inductor import hbm_pool_planning as hbm
from torch_spyre._inductor.fusion import _is_hoistable_node
from torch_spyre._inductor.scheduled_queries import ScheduledProgram
from torch_spyre._inductor.scheduler import CountedLoopSchedulerNode

from test_loop_queries_parity import _CASES
from test_loop_scheduler_review import _compile


_RESULTS: dict[tuple[str, bool], list[dict]] = {}


def _bundle_record(nodes, ranges, alloc_id_of) -> dict:
    """Both answers for every candidate of one bundle, or the error the program
    raised (reported by the test rather than failing the compile)."""
    try:
        program = ScheduledProgram(nodes, alloc_id_of=alloc_id_of)
        candidates = {}
        for name, (start, end) in ranges.items():
            iv = program.storage_live_interval(name)
            projected = (
                None if iv is None else (program.step_of(iv[0]), program.step_of(iv[1]))
            )
            candidates[name] = {"pool": (start, end), "program": projected}
        accesses = _scheduler_accesses(nodes, program)
        for name, c in candidates.items():
            alloc_id = alloc_id_of(name)
            storage = {name} | {
                n
                for n in accesses
                if alloc_id is not None and alloc_id_of(n) == alloc_id
            }
            iv = program.storage_live_interval(name)
            c["missed"] = sorted(
                t
                for n in storage
                for t in accesses.get(n, ())
                if iv is None or not iv[0] <= t <= iv[1]
            )
        nops = [
            leaf.get_name()
            for leaf in program.ops()
            if _is_hoistable_node(leaf) and program.loops_of(leaf)
        ]
    except Exception as e:  # noqa: BLE001 - recorded and asserted on below
        return {"error": f"{type(e).__name__}: {e}"}
    return {"candidates": candidates, "nops_in_loops": nops, "steps": len(nodes)}


def _scheduler_accesses(nodes, program) -> dict[str, set[int]]:
    """Scheduler name -> the slots of every access the scheduler records: a leaf's
    reads and writes at its slot, a loop node's own reads over its span."""
    slots = {id(leaf): program.slot(leaf) for leaf in program.ops()}
    spans: dict[int, list[int]] = {}
    for leaf in program.ops():
        for loop in program.loops_of(leaf):
            spans.setdefault(id(loop), []).append(slots[id(leaf)])
    out: dict[str, set[int]] = {}

    def visit(snode):
        if isinstance(snode, CountedLoopSchedulerNode):
            span = spans.get(id(snode), [])
            for dep in snode.read_writes.reads:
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
    real = hbm._compute_live_ranges

    def live_ranges(nodes, pool_candidates, alloc_id_of):
        ranges = real(nodes, pool_candidates, alloc_id_of)
        records.append(_bundle_record(nodes, ranges, alloc_id_of))
        return ranges

    fn, make_args, extra_patch = _CASES[case]

    @contextlib.contextmanager
    def patches():
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                config.patch({"lx_planning": lx, "hbm_pool_planning": True})
            )
            stack.enter_context(
                mock.patch.object(hbm, "_compute_live_ranges", live_ranges)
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


@pytest.mark.parametrize("case, lx", _PARAMS)
def test_storage_interval_inside_pool_range(case, lx):
    records = _at_pool(case, lx)
    errors = [r["error"] for r in records if "error" in r]
    assert not errors, errors
    outside = {
        f"bundle{i}:{name}": c
        for i, r in enumerate(records)
        for name, c in r["candidates"].items()
        if c["program"] is None
        or not (c["pool"][0] <= c["program"][0] and c["program"][1] <= c["pool"][1])
    }
    assert not outside, f"{case} (lx={lx}): program interval outside pool: {outside}"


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
def test_no_allocation_only_op_inside_a_scheduled_loop(case, lx):
    found = {
        f"bundle{i}": r["nops_in_loops"]
        for i, r in enumerate(_at_pool(case, lx))
        if r.get("nops_in_loops")
    }
    assert not found, found
