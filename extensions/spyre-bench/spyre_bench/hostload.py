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

"""Observed host load: the CPU and memory a benchmark's own process tree used.

The third observer beside placement.py (affinity masks) and throttling.py (cgroup bandwidth), and the
only one that needs a SERIES rather than a pair. A quota is a setting and a mask is a setting, so two
snapshots settle them; load varies through a case, so mean, p99 and peak are three different answers
and a reader comparing two runs wants all three. The run loop already wakes every `run.POLL_S` to
verify pinning, so these samples ride that tick rather than starting a thread of their own.

Linux and /proc only. Anywhere else, or when a read fails, the sample is skipped and the reading is
absent -- never zero, which would read as an idle run rather than an unwatched one. That is the rule
placement.py and throttling.py already follow, for the same reason.

The metric names are the vLLM serving harness's own (`host_cpu_pct_total_*` and `host_mem_mb_*`, which
it writes to `*.host_resources.json` and clickhouse-ingest reads in `vllm.extract_host_resource_metrics`)
because the two routes measure the same thing on the same cases. spyre-inference's serve benchmarks
moved from that route to the bench bundle on 26 Dec 2026 and these readings stopped: on 2 Jan 2027 the
dashboard still showed `serve_granite33-8b_tp4_cics` with a host CPU figure dated 24 Dec, the last
night a vLLM-route run of that case carried `run.purpose`. Keeping the keys identical puts both routes'
rows on one metric, so the series runs through the changeover instead of restarting beside it.

CPU is TOTAL across cores and not normalised: a tree spanning twelve busy cores reads about 1200 %,
which is how the harness reported it and what makes `run.exec.cpu_oversubscribed` legible next to it.
Memory is the summed RSS of the tree, so pages shared between its processes are counted once per
process -- an upper bound on the footprint, not a measure of distinct pages.
"""

import math
import os
import time
from pathlib import Path

# Both are per-host constants, read once: sysconf is a syscall and the poll loop is hot.
CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
BYTES_PER_MB = 1024 * 1024
PAGE_MB = (os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096) / BYTES_PER_MB

CPU_METRIC = "host_cpu_pct_total"
MEM_METRIC = "host_mem_mb"


def stat_fields(proc, pid):
    """(ppid, pgrp, session, utime, stime, rss_pages) from /proc/<pid>/stat.

    Sliced past the comm field, which may itself contain spaces and parens, exactly as
    `placement._stat` does it; the indices are the man-page field numbers less three.
    """
    text = (proc / str(pid) / "stat").read_text()
    f = text[text.rindex(")") + 1 :].split()
    if len(f) < 22:
        raise ValueError(f"short stat for pid {pid}")
    return int(f[1]), int(f[2]), int(f[3]), float(f[11]), float(f[12]), int(f[21])


def _quantile(ordered, q):
    """Nearest-rank quantile of a sorted series; the maximum for one too short to hold it.

    Nearest-rank rather than interpolated: a case polled eight times has no 99th percentile to
    interpolate, and inventing one between the top two samples would read as a measurement.
    """
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]


def reduce_series(metric, series):
    """{metric_mean, metric_p99, metric_peak} for a series, or {} when nothing was sampled."""
    if not series:
        return {}
    ordered = sorted(series)
    return {
        f"{metric}_mean": sum(series) / len(series),
        f"{metric}_p99": _quantile(ordered, 0.99),
        f"{metric}_peak": ordered[-1],
    }


class Watch:
    """A running observation of one process tree's CPU and memory.

    Constructed at spawn and polled by the caller; `readings()` reduces what was collected. CPU is a
    DELTA between consecutive polls -- /proc reports cumulative ticks -- so the first poll establishes
    a baseline and contributes no percentage, which is why a case shorter than two polls reports a
    memory footprint and no CPU share.
    """

    def __init__(self, root_pid, proc="/proc", clock=time.monotonic):
        self._proc, self._root, self._clock = Path(proc), int(root_pid), clock
        self._cpu_pct, self._mem_mb, self._prev = [], [], None
        # Through poll(), not a snapshot of its own: memory is an instantaneous reading, so the
        # baseline is a footprint sample like any other and only the CPU delta has nothing to compare
        # against yet. Taken separately it was dropped, and a case that ended inside one poll then
        # reported no memory at all.
        self.poll()

    def poll(self):
        """Take one sample; a tree that cannot be read contributes nothing and is not an error."""
        got = self._snapshot()
        if got is None:
            return
        ticks, mem_mb, at = got
        self._mem_mb.append(mem_mb)
        if self._prev is not None:
            elapsed = at - self._prev[2]
            # A tick count that went backwards is a tree whose membership changed under the scan, not
            # a negative load: dropped rather than recorded as a dip nothing measured.
            if elapsed > 0 and ticks >= self._prev[0]:
                self._cpu_pct.append((ticks - self._prev[0]) / CLK_TCK / elapsed * 100.0)
        self._prev = got

    def readings(self):
        """{metric: value} for what was observed, and {} when nothing was."""
        return {**reduce_series(CPU_METRIC, self._cpu_pct), **reduce_series(MEM_METRIC, self._mem_mb)}

    def _snapshot(self):
        """(cpu_ticks, mem_mb, at) over the tree, or None when its root cannot be read.

        Membership is `placement`'s own rule -- the root, plus anything sharing its process group or
        session -- because the engine spawns the case with `start_new_session=True` and a benchmark
        that re-parents a worker keeps the session. A process that exits mid-scan is skipped, as
        placement skips it; only an unreadable ROOT makes the whole sample absent.
        """
        try:
            root = stat_fields(self._proc, self._root)
        except (OSError, ValueError):
            return None
        ticks, pages = root[3] + root[4], root[5]
        for pid in self._pids():
            if pid == self._root:
                continue
            try:
                f = stat_fields(self._proc, pid)
            except (OSError, ValueError):
                continue
            if f[1] == root[1] or f[2] == root[2]:
                ticks += f[3] + f[4]
                pages += f[5]
        return ticks, pages * PAGE_MB, self._clock()

    def _pids(self):
        try:
            return [int(p.name) for p in self._proc.iterdir() if p.name.isdigit()]
        except OSError:
            return []
