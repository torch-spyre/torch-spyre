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

"""Observed host load: CPU deltas and memory over a process tree, against a fake /proc.
python -m pytest -q -p no:cacheprovider tests/test_hostload.py
"""

import shutil
import tempfile
import unittest
from pathlib import Path

from spyre_bench import hostload

TMP = Path(tempfile.mkdtemp(prefix="spyre-bench-hostload-tests-"))


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def stat_line(pid, ppid=1, pgrp=None, session=None, utime=0, stime=0, rss=0, comm="bench"):
    """One /proc/<pid>/stat line. `comm` carries a space and parens on purpose: the parser slices past
    the LAST ')' precisely because a command can be named `(my prog) x`."""
    pgrp = pid if pgrp is None else pgrp
    session = pid if session is None else session
    # 1 pid, 2 comm, 3 state, 4 ppid, 5 pgrp, 6 session; 7..13 unused here; 14 utime, 15 stime;
    # 16..21 unused; 22 starttime, 23 vsize, 24 rss. Miscount one and the parser reads the wrong
    # column, which is the whole reason the field numbers are spelled out.
    fields = [str(pid), f"(we (are) {comm})", "R", str(ppid), str(pgrp), str(session)]
    fields += ["0"] * 7 + [str(utime), str(stime)] + ["0"] * 6 + ["1234", "0", str(rss)]
    assert len(fields) == 24, f"a stat line has 24 fields up to rss, not {len(fields)}"
    return " ".join(fields) + "\n"


def proc_tree(procs):
    """A fake /proc holding {pid: stat kwargs}."""
    root = Path(tempfile.mkdtemp(dir=TMP))
    for pid, kw in procs.items():
        (root / str(pid)).mkdir(parents=True, exist_ok=True)
        (root / str(pid) / "stat").write_text(stat_line(pid, **kw))
    return root


class Clock:
    """A monotonic clock the test advances by hand, so a rate is exact rather than timing-dependent."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class HostLoadTest(unittest.TestCase):
    def test_cpu_is_the_delta_over_the_tree_not_the_cumulative_count(self):
        """/proc reports ticks since the process started, so a run that inherits a busy tree must not
        read as having spent them. One second of one full core is 100 %."""
        procs = {7: dict(utime=0, stime=0, rss=0)}
        root = proc_tree(procs)
        clock = Clock()
        watch = hostload.Watch(7, root, clock)
        # A whole second passes and the tree spends one core-second across user and system.
        (root / "7" / "stat").write_text(stat_line(7, utime=hostload.CLK_TCK // 2, stime=hostload.CLK_TCK // 2))
        clock.now += 1.0
        watch.poll()
        got = watch.readings()
        self.assertAlmostEqual(got["host_cpu_pct_total_peak"], 100.0, places=3)
        self.assertAlmostEqual(got["host_cpu_pct_total_mean"], 100.0, places=3)

    def test_cpu_totals_every_member_of_the_tree_and_is_not_normalised_per_core(self):
        """Twelve busy cores read as ~1200 %, which is what the vLLM harness reported and what makes
        the figure comparable across the route change."""
        procs = {7: dict(utime=0, stime=0), 8: dict(pgrp=7, session=7), 9: dict(pgrp=7, session=7)}
        root = proc_tree(procs)
        clock = Clock()
        watch = hostload.Watch(7, root, clock)
        for pid in (7, 8, 9):
            kw = dict(utime=4 * hostload.CLK_TCK) | ({} if pid == 7 else dict(pgrp=7, session=7))
            (root / str(pid) / "stat").write_text(stat_line(pid, **kw))
        clock.now += 1.0
        watch.poll()
        self.assertAlmostEqual(watch.readings()["host_cpu_pct_total_peak"], 1200.0, places=3)

    def test_a_process_outside_the_group_or_session_is_not_the_tree(self):
        """A neighbour on the same box is somebody else's load; counting it would blame this case."""
        procs = {7: dict(utime=0), 99: dict(pgrp=99, session=99, utime=0)}
        root = proc_tree(procs)
        clock = Clock()
        watch = hostload.Watch(7, root, clock)
        (root / "99" / "stat").write_text(stat_line(99, pgrp=99, session=99, utime=50 * hostload.CLK_TCK))
        clock.now += 1.0
        watch.poll()
        self.assertEqual(watch.readings().get("host_cpu_pct_total_peak"), 0.0)

    def test_memory_is_the_summed_rss_of_the_tree_in_megabytes(self):
        pages = int(64 / hostload.PAGE_MB)  # 64 MB each
        procs = {7: dict(rss=pages), 8: dict(pgrp=7, session=7, rss=pages)}
        root = proc_tree(procs)
        watch = hostload.Watch(7, root, Clock())
        self.assertAlmostEqual(watch.readings()["host_mem_mb_peak"], 128.0, places=1)

    def test_an_unreadable_proc_records_nothing_rather_than_zero(self):
        """An unwatched run must not read as an idle one -- the rule placement and throttling follow."""
        watch = hostload.Watch(7, proc_tree({}), Clock())
        self.assertEqual(watch.readings(), {})

    def test_a_member_that_exits_mid_scan_is_skipped_but_the_tree_is_still_read(self):
        procs = {7: dict(utime=0), 8: dict(pgrp=7, session=7, utime=0)}
        root = proc_tree(procs)
        clock = Clock()
        watch = hostload.Watch(7, root, clock)
        shutil.rmtree(root / "8")
        (root / "7" / "stat").write_text(stat_line(7, utime=hostload.CLK_TCK))
        clock.now += 1.0
        watch.poll()
        self.assertAlmostEqual(watch.readings()["host_cpu_pct_total_peak"], 100.0, places=3)

    def test_a_case_shorter_than_two_polls_reports_memory_and_no_cpu_share(self):
        """The first sample is the baseline a delta needs, so there is no percentage to report yet --
        and reporting 0 % would say the case used no CPU."""
        watch = hostload.Watch(7, proc_tree({7: dict(rss=int(8 / hostload.PAGE_MB))}), Clock())
        got = watch.readings()
        self.assertNotIn("host_cpu_pct_total_mean", got)
        self.assertAlmostEqual(got["host_mem_mb_mean"], 8.0, places=1)

    def test_a_tick_count_that_went_backwards_is_dropped_not_recorded_as_a_dip(self):
        procs = {7: dict(utime=10 * hostload.CLK_TCK)}
        root = proc_tree(procs)
        clock = Clock()
        watch = hostload.Watch(7, root, clock)
        (root / "7" / "stat").write_text(stat_line(7, utime=0))
        clock.now += 1.0
        watch.poll()
        self.assertNotIn("host_cpu_pct_total_mean", watch.readings())

    def test_the_quantile_is_nearest_rank_so_a_short_series_reports_its_maximum(self):
        """Eight samples hold no 99th percentile; interpolating one between the top two would invent a
        number the case did not produce."""
        got = hostload.reduce_series("m", [1.0, 2.0, 3.0, 100.0])
        self.assertEqual((got["m_p99"], got["m_peak"]), (100.0, 100.0))
        self.assertAlmostEqual(got["m_mean"], 26.5)

    def test_a_long_series_separates_its_p99_from_its_peak(self):
        got = hostload.reduce_series("m", [1.0] * 199 + [500.0])
        self.assertEqual((got["m_p99"], got["m_peak"]), (1.0, 500.0))

    def test_the_metric_names_are_the_vllm_routes_own(self):
        """Both routes measure the same thing on the same cases, so the rows must land on one metric:
        spyre-inference's serve benchmarks moved route on 26 Dec 2026 and the dashboard then showed a
        24 Dec host figure as a case's newest."""
        got = hostload.reduce_series(hostload.CPU_METRIC, [1.0]) | hostload.reduce_series(hostload.MEM_METRIC, [1.0])
        self.assertEqual(
            sorted(got),
            ["host_cpu_pct_total_mean", "host_cpu_pct_total_p99", "host_cpu_pct_total_peak",
             "host_mem_mb_mean", "host_mem_mb_p99", "host_mem_mb_peak"],
        )  # fmt: skip


if __name__ == "__main__":
    unittest.main()
