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


"""Deterministic counts of the frontend's analysis calls, and of its solve's size.

Timing says a pass is slow. A counter says *why*: how many times it asked the
same question. The two answer different things and fail differently -- a
stopwatch is noisy and unassertable, while a count is reproducible to a fraction
of a percent and can carry a test bound. The ``cpsat.*`` counters do the same for
the CP-SAT solve in LX planning: they say how big a model it was given.
The #4113 fix was confirmed by a call count, not by a stopwatch, and the
complexity audit (#4220) needs one falsifying counter per claim.

Counters are read two ways:

* From a timing record. ``passes.py`` snapshots before each pass and writes the
  non-zero deltas into that pass's event ``meta``, so a sweep gets counts and
  time side by side. Pipeline events carry the inclusive total, the same way
  ``inclusive_ns`` does.
* From a test. ``with counted_region() as counts: ...`` installs the wrappers
  regardless of the timing config and hands back what the region counted, so a
  regression guard can assert a bound without turning on recording.

Two mechanisms, split by who owns the code. For Spyre helpers the count lives
in the function body (every consumer imports them by name, so wrapping the
module attribute would miss them). For upstream's
``ComputedBuffer.get_read_writes`` -- which we cannot edit, and which 100-odd
sites call directly, bypassing our memo -- :func:`counting` installs a wrapper
and restores it on exit.

Counts are per-process and unsynchronized: the passes this is aimed at run on
the compiling thread, but a concurrently compiling worker would land in the
same totals. One consequence to know: if the region that installed the counters
exits while another thread's pipeline is still running, the reset leaves that
pipeline's :meth:`PassCounters.since` deltas negative. A reader should treat a
negative delta as "another compile owned the region", not as a measurement.

New counter names need no ``RECORDER_VERSION`` bump; they are event ``meta``,
which readers already treat as open.
"""

from __future__ import annotations

import contextlib
import functools
import time
from typing import Any, Iterator

from torch._inductor.ir import ComputedBuffer


# Calls to pass_utils.op_read_writes, i.e. how many times a pass asked.
READ_WRITES_REQUESTS = "read_writes.requests"
# Of those, the ones the per-op memo could not serve.
READ_WRITES_MISSES = "read_writes.misses"
# ComputedBuffer.get_read_writes invocations: the sympy dependency extraction
# that actually costs something, counting the direct callers that skip the memo.
# How much the memo absorbs is requests against *misses*, not against this:
# most extractions come from direct callers, so extractions far above misses is
# the normal state rather than a finding. Read this against a baseline record of
# the same workload; a change in the relationship is what means something.
READ_WRITES_EXTRACTIONS = "read_writes.extractions"
# Coordinate construction, the second analysis tier: every call of
# pass_utils.device_coordinates / host_coordinates, so the count is the work.
# The cost-feature extractor asks for device coordinates through a per-op memo
# (cost_features._read_device_coordinates), which reaches device_coordinates only
# on a miss; every other caller calls it directly.
DEVICE_COORDINATES = "device_coordinates"
HOST_COORDINATES = "host_coordinates"
# Asks to that memo, hits and misses alike. Its misses are among the
# DEVICE_COORDINATES constructions; the direct callers are not counted here.
DEVICE_COORDINATES_REQUESTS = "device_coordinates.requests"
# Nanoseconds spent inside ComputedBuffer.get_read_writes. The call count alone
# cannot size the waste: extraction cost varies with body complexity, so a pass
# doing 200 extractions per op is not necessarily dominated by them. Measured at
# ~143 us a call, which made that distinction decidable.
READ_WRITES_EXTRACT_NS = "read_writes.extract_ns"
# The size of the CP-SAT solve in LX planning. Each solve adds one to
# CPSAT_SOLVES, and its model's variables and constraints to the next two. The
# cost objective is minimized in one solve per graph. The ladder objective, which
# a solve falls back to, solves once per stage, so its sizes add up over the
# stages: read the sizes against the solves.
CPSAT_SOLVES = "cpsat.solves"
CPSAT_VARIABLES = "cpsat.variables"
CPSAT_CONSTRAINTS = "cpsat.constraints"
# The entries of each model's look-up constraints, which CPSAT_CONSTRAINTS counts
# once each, however long their lists. An element constraint (a cost-objective
# table, or a division tied to its per-core size) adds its list. A table
# constraint (the division pairs a producer and its consumer may take) adds rows.
CPSAT_TABLE_ENTRIES = "cpsat.table_entries"
# The menu the joint solve chooses from: each buffer's candidate core divisions,
# tiled ones included, counted once per joint solve. Step 2 of #5682 adds menus
# for the ops a stick-layout pass adds after the solve, and Step 3 adds a stick
# choice; this counter shows that growth.
CPSAT_DIVISION_CANDIDATES = "cpsat.division_candidates"
# Accesses of a looped op whose advance the cost-feature extractor could not read
# (cost_features._committed_access): each is priced as re-transferred at every
# level. Expected to stay 0; a nonzero count means some loop prices at its maximum.
ACCESS_ADVANCE_REFUSALS = "cost_features.access_advance_refusals"

# Reads whose advance loop_facts refused to read while the LX planner counted the
# reads residency serves (scratchpad.utils.served_reads_by_buffer): each counts
# as one read, the flat count. Expected to stay 0.
SERVED_READS_REFUSALS = "scratchpad.served_reads_refusals"
# Tile loops refused because an operand's per-trip advance cannot be addressed
# (spyre_kernel._check_tile_advance_is_expressible), so that a model that starts
# failing there can be traced to the check.
TILE_ADVANCE_REFUSALS = "tile_advance.refusals"


class PassCounters:
    """One counting region's counts, keyed by counter name."""

    __slots__ = ("enabled", "counts")

    def __init__(self) -> None:
        self.enabled = False
        self.counts: dict[str, int] = {}

    def bump(self, name: str, n: int = 1) -> None:
        """Add to a counter; a no-op while counting is off.

        Hot call sites should still test ``COUNTERS.enabled`` themselves, so the
        disabled path is an attribute load and a branch rather than a call.
        """
        if self.enabled:
            self.counts[name] = self.counts.get(name, 0) + n

    def snapshot(self) -> dict[str, int]:
        """Totals so far, to be handed to :meth:`since`."""
        return dict(self.counts) if self.enabled else {}

    def since(self, before: dict[str, int]) -> dict[str, int]:
        """What accrued since ``before``, omitting counters that did not move.

        Omitting zeros is what keeps a pass that touches no IR (an FX-graph
        pass, say) from carrying five empty keys in every record.
        """
        if not self.enabled:
            return {}
        deltas: dict[str, int] = {}
        for name, total in self.counts.items():
            delta = total - before.get(name, 0)
            if delta:
                deltas[name] = delta
        return deltas

    def reset(self) -> None:
        self.counts = {}


COUNTERS = PassCounters()


@contextlib.contextmanager
def counting(install: bool = True) -> Iterator[PassCounters]:
    """Count analysis calls for the duration, then restore what was patched.

    ``install=False`` is the disabled path and does nothing at all -- no
    wrapper, so an uninstrumented compile pays nothing rather than paying a
    branch per call. Nesting is safe: an inner region sees the wrapper already
    installed and leaves it alone, since wrapping twice would double every
    count.

    The outermost region clears the totals on the way in and on the way out, so
    counts exist only inside a region and read as "this compile" rather than
    "this process". Nothing needs them afterwards: the pass loops take their
    deltas while the region is still open.
    """
    if not install or COUNTERS.enabled:
        yield COUNTERS
        return

    original = ComputedBuffer.get_read_writes

    @functools.wraps(original)
    def counted(self: ComputedBuffer, *args: Any, **kwargs: Any) -> Any:
        COUNTERS.bump(READ_WRITES_EXTRACTIONS)
        start = time.perf_counter_ns()
        try:
            return original(self, *args, **kwargs)
        finally:
            COUNTERS.bump(READ_WRITES_EXTRACT_NS, time.perf_counter_ns() - start)

    ComputedBuffer.get_read_writes = counted  # type: ignore[method-assign]
    COUNTERS.reset()
    COUNTERS.enabled = True
    try:
        yield COUNTERS
    finally:
        COUNTERS.enabled = False
        COUNTERS.reset()
        # Leave a wrapper someone installed over ours inside the region alone.
        if ComputedBuffer.get_read_writes is counted:
            ComputedBuffer.get_read_writes = original  # type: ignore[method-assign]


@contextlib.contextmanager
def paused() -> Iterator[None]:
    """Stop counting for the duration, then resume if counting was on.

    For work that is not part of what the counters describe, such as a
    validation check that re-extracts every operation's read set. Counting it
    would charge the check to the enclosing pass or pipeline and move the
    bounds in ``test_frontend_work_bounds.py``. Like the counters themselves
    this is per-process: another thread compiling meanwhile is not counted
    either.
    """
    was_enabled = COUNTERS.enabled
    COUNTERS.enabled = False
    try:
        yield
    finally:
        COUNTERS.enabled = was_enabled


@contextlib.contextmanager
def counted_region() -> Iterator[dict[str, int]]:
    """Yield a dict that, on exit, holds the counts accrued inside the region.

    Installs the wrappers if nothing has already, and reports a delta rather
    than absolute totals -- so a test reads its own region's numbers even when
    an enclosing compile is counting too, which absolute totals would silently
    pollute. This is the same snapshot-and-subtract the pass loops do.
    """
    deltas: dict[str, int] = {}
    with counting():
        before = COUNTERS.snapshot()
        try:
            yield deltas
        finally:
            deltas.update(COUNTERS.since(before))


__all__ = [
    "ACCESS_ADVANCE_REFUSALS",
    "COUNTERS",
    "CPSAT_CONSTRAINTS",
    "CPSAT_DIVISION_CANDIDATES",
    "CPSAT_SOLVES",
    "CPSAT_TABLE_ENTRIES",
    "CPSAT_VARIABLES",
    "DEVICE_COORDINATES",
    "DEVICE_COORDINATES_REQUESTS",
    "HOST_COORDINATES",
    "PassCounters",
    "READ_WRITES_EXTRACTIONS",
    "READ_WRITES_EXTRACT_NS",
    "READ_WRITES_MISSES",
    "READ_WRITES_REQUESTS",
    "SERVED_READS_REFUSALS",
    "TILE_ADVANCE_REFUSALS",
    "counted_region",
    "counting",
    "paused",
]
