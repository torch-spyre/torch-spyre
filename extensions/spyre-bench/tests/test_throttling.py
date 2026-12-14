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

"""Observed CPU bandwidth: cgroup quota resolution, throttle deltas, and the validity cap they feed.
python -m pytest -q -p no:cacheprovider tests/test_throttling.py
"""

import shutil
import tempfile
import unittest
from pathlib import Path

from spyre_bench import engine, throttling as th

TMP = Path(tempfile.mkdtemp(prefix="spyre-bench-throttle-tests-"))


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def tree(spec):
    """A directory holding each {relative path: contents}; the fake /proc or /sys of one case."""
    root = Path(tempfile.mkdtemp(dir=TMP))
    for rel, text in spec.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def v2_stat(periods, throttled, usec):
    return f"nr_periods {periods}\nnr_throttled {throttled}\nthrottled_usec {usec}\n"


def v1_stat(periods, throttled, nsec):
    return f"nr_periods {periods}\nnr_throttled {throttled}\nthrottled_time {nsec}\n"


def proc_v2(pid, path, cpus="0-63"):
    return tree({f"{pid}/cgroup": f"0::/{path}\n", f"{pid}/status": f"Name:\tx\nCpus_allowed_list:\t{cpus}\n"})


class CgroupResolution(unittest.TestCase):
    def test_v2_is_unified_and_needs_no_controller_prefix(self):
        proc = proc_v2(7, "kubepods/pod1")
        self.assertEqual(th.cgroup_of(7, proc), (True, "kubepods/pod1"))

    def test_v1_takes_the_path_of_the_cpu_controller_line(self):
        proc = tree({"7/cgroup": "9:memory:/other\n11:cpu,cpuacct:/pod\n2:blkio:/nope\n"})
        self.assertEqual(th.cgroup_of(7, proc), (False, "pod"))

    def test_v1_without_a_cpu_controller_is_unobservable(self):
        proc = tree({"7/cgroup": "9:memory:/other\n2:blkio:/nope\n"})
        self.assertIsNone(th.cgroup_of(7, proc))

    def test_a_namespaced_root_is_the_empty_path(self):
        self.assertEqual(th.cgroup_of(9, tree({"9/cgroup": "0::/\n"})), (True, ""))

    def test_an_unreadable_proc_entry_is_unobservable(self):
        self.assertIsNone(th.cgroup_of(7, tree({})))

    def test_malformed_lines_are_skipped(self):
        proc = tree({"7/cgroup": "garbage\n\n11:cpu:/pod\n"})
        self.assertEqual(th.cgroup_of(7, proc), (False, "pod"))

    def test_either_v1_controller_directory_spelling_is_found(self):
        for name in ("cpu", "cpu,cpuacct"):
            sysd = tree({f"fs/cgroup/{name}/cpu.stat": v2_stat(1, 0, 0)})
            self.assertEqual(th.cpu_base(False, sysd), sysd / "fs/cgroup" / name, name)

    def test_v1_with_no_controller_directory_mounted_has_no_base(self):
        self.assertIsNone(th.cpu_base(False, tree({"fs/cgroup/cpu.max": "max 100000\n"})))


class QuotaReading(unittest.TestCase):
    def test_v2_quota_is_the_ratio_of_quota_to_period(self):
        sysd = tree({"fs/cgroup/pod/cpu.max": "937500 100000\n"})
        self.assertEqual(th.effective_quota(sysd / "fs/cgroup", "pod"), 9.375)

    def test_v2_max_means_unlimited(self):
        sysd = tree({"fs/cgroup/pod/cpu.max": "max 100000\n"})
        self.assertIsNone(th.effective_quota(sysd / "fs/cgroup", "pod"))

    def test_a_parent_limit_binds_a_leaf_that_sets_none(self):
        """The pod case: the limit sits on the kubepods slice, not on the container."""
        sysd = tree(
            {
                "fs/cgroup/cpu.max": "max 100000\n",
                "fs/cgroup/kubepods/cpu.max": "937500 100000\n",
                "fs/cgroup/kubepods/pod1/cpu.max": "max 100000\n",
            }
        )
        self.assertEqual(th.effective_quota(sysd / "fs/cgroup", "kubepods/pod1"), 9.375)

    def test_the_minimum_over_the_chain_wins(self):
        sysd = tree(
            {
                "fs/cgroup/a/cpu.max": "400000 100000\n",
                "fs/cgroup/a/b/cpu.max": "200000 100000\n",
                "fs/cgroup/a/b/c/cpu.max": "800000 100000\n",
            }
        )
        self.assertEqual(th.effective_quota(sysd / "fs/cgroup", "a/b/c"), 2.0)

    def test_v1_quota_comes_from_the_cfs_pair(self):
        sysd = tree({"fs/cgroup/pod/cpu.cfs_quota_us": "937500\n", "fs/cgroup/pod/cpu.cfs_period_us": "100000\n"})
        self.assertEqual(th.effective_quota(sysd / "fs/cgroup", "pod"), 9.375)

    def test_v1_minus_one_means_unlimited(self):
        sysd = tree({"fs/cgroup/pod/cpu.cfs_quota_us": "-1\n", "fs/cgroup/pod/cpu.cfs_period_us": "100000\n"})
        self.assertIsNone(th.effective_quota(sysd / "fs/cgroup", "pod"))

    def test_malformed_quota_files_read_as_no_limit(self):
        for body in ("\n", "nonsense\n", "100000\n", "abc 100000\n", "100000 0\n", "0 100000\n"):
            sysd = tree({"fs/cgroup/pod/cpu.max": body})
            self.assertIsNone(th.effective_quota(sysd / "fs/cgroup", "pod"), body)


class ThrottleCounters(unittest.TestCase):
    def test_v2_reports_microseconds(self):
        sysd = tree({"fs/cgroup/pod/cpu.stat": v2_stat(100, 7, 210000)})
        self.assertEqual(th.throttle_counters(sysd / "fs/cgroup", "pod"), (210000, 7))

    def test_v1_nanoseconds_are_converted(self):
        sysd = tree({"fs/cgroup/pod/cpu.stat": v1_stat(10, 2, 5_000_000)})
        self.assertEqual(th.throttle_counters(sysd / "fs/cgroup", "pod"), (5000.0, 2))

    def test_a_stat_without_the_throttle_keys_is_unobservable(self):
        sysd = tree({"fs/cgroup/pod/cpu.stat": "usage_usec 5\nnr_periods 3\n"})
        self.assertIsNone(th.throttle_counters(sysd / "fs/cgroup", "pod"))

    def test_an_absent_stat_is_unobservable(self):
        self.assertIsNone(th.throttle_counters(tree({}) / "fs/cgroup", "pod"))


class Sampling(unittest.TestCase):
    def setUp(self):
        self.sysd = tree(
            {
                "fs/cgroup/kubepods/cpu.max": "937500 100000\n",
                "fs/cgroup/kubepods/pod1/cpu.max": "max 100000\n",
                "fs/cgroup/kubepods/pod1/cpu.stat": v2_stat(100, 7, 210000),
            }
        )
        self.stat = self.sysd / "fs/cgroup/kubepods/pod1/cpu.stat"
        self.proc = proc_v2(7, "kubepods/pod1")

    def test_a_sample_carries_the_quota_mask_and_counters(self):
        got = th.sample(7, self.proc, self.sysd)
        self.assertEqual(
            {k: got[k] for k in ("path", "cpu_set", "quota_cores", "throttled_usec", "periods")},
            {
                "path": "kubepods/pod1",
                "cpu_set": "0-63",
                "quota_cores": 9.375,
                "throttled_usec": 210000,
                "periods": 7,
            },
        )

    def test_resample_reads_the_same_cgroup_by_path_not_by_pid(self):
        """The command is reaped before a case ends, so /proc/<pid> has gone but its cgroup has not."""
        before = th.sample(7, self.proc, self.sysd)
        shutil.rmtree(self.proc / "7")
        self.stat.write_text(v2_stat(140, 10, 240000))
        after = th.resample(before)
        self.assertEqual((after["path"], after["throttled_usec"], after["periods"]), ("kubepods/pod1", 240000, 10))

    def test_resample_of_a_removed_cgroup_is_unobservable(self):
        before = th.sample(7, self.proc, self.sysd)
        self.stat.unlink()
        self.assertIsNone(th.resample(before))

    def test_resample_of_nothing_is_nothing(self):
        self.assertIsNone(th.resample(None))

    def test_only_the_delta_describes_the_case(self):
        before = th.sample(7, self.proc, self.sysd)
        self.stat.write_text(v2_stat(140, 10, 240000))
        got = th.props(before, th.resample(before), window_s=10.0)
        self.assertEqual(got["run.clean.throttle_periods"], "3")  # 10 - 7, not 10
        self.assertEqual(got["run.clean.throttled_pct"], "0.300")  # 30ms of 10s
        self.assertEqual(got["run.clean.throttled"], "true")

    def test_an_unchanged_counter_is_not_throttled(self):
        before = th.sample(7, self.proc, self.sysd)
        got = th.props(before, th.resample(before), window_s=10.0)
        self.assertEqual(got["run.clean.throttled"], "false")
        self.assertEqual(got["run.clean.throttle_periods"], "0")

    def test_a_missing_mask_leaves_oversubscription_unknown(self):
        proc = tree({"7/cgroup": "0::/kubepods/pod1\n"})
        before = th.sample(7, proc, self.sysd)
        self.assertIsNone(before["cpu_set"])
        self.assertEqual(th.props(before, before)["run.exec.cpu_oversubscribed"], th.UNKNOWN)

    def test_a_host_without_cgroups_is_unknown_never_false(self):
        self.assertIsNone(th.sample(7, tree({}), tree({})))
        got = th.props(None, None)
        self.assertEqual(got["run.clean.throttled"], th.UNKNOWN)
        self.assertEqual(got["run.exec.cpu_oversubscribed"], th.UNKNOWN)
        self.assertNotIn("run.exec.cpu_quota_cores", got)

    def test_a_pair_from_different_cgroups_is_not_a_delta(self):
        a = {"base": "/b", "path": "a", "cpu_set": "0-3", "quota_cores": 2, "throttled_usec": 0, "periods": 0}
        got = th.props(a, {**a, "path": "b", "throttled_usec": 9, "periods": 1}, window_s=1.0)
        self.assertEqual(got["run.clean.throttled"], th.UNKNOWN)
        self.assertNotIn("run.clean.throttle_periods", got)

    def test_counters_that_went_backwards_do_not_read_as_negative(self):
        a = {"base": "/b", "path": "p", "cpu_set": "0-3", "quota_cores": 2, "throttled_usec": 50, "periods": 5}
        got = th.props(a, {**a, "throttled_usec": 10, "periods": 1}, window_s=1.0)
        self.assertEqual((got["run.clean.throttled"], got["run.clean.throttled_pct"]), ("false", "0.000"))

    def test_no_window_leaves_the_share_out_but_keeps_the_verdict(self):
        a = {"base": "/b", "path": "p", "cpu_set": "0-3", "quota_cores": 2, "throttled_usec": 0, "periods": 0}
        got = th.props(a, {**a, "throttled_usec": 9, "periods": 1})
        self.assertEqual(got["run.clean.throttled"], "true")
        self.assertNotIn("run.clean.throttled_pct", got)


class Oversubscription(unittest.TestCase):
    """The bug the findings came from: threads sized off a mask the quota cannot pay for."""

    def props(self, quota, cpu_set):
        a = {"base": "/b", "path": "p", "cpu_set": cpu_set, "quota_cores": quota, "throttled_usec": 0, "periods": 0}
        return th.props(a, a)["run.exec.cpu_oversubscribed"]

    def test_a_mask_wider_than_the_quota_is_oversubscribed(self):
        self.assertEqual(self.props(9.375, "0-63"), "true")

    def test_a_mask_the_quota_can_pay_for_is_not(self):
        self.assertEqual(self.props(9.375, "0-7"), "false")

    def test_a_mask_exactly_the_quota_is_not(self):
        self.assertEqual(self.props(8, "0-7"), "false")

    def test_no_quota_means_nothing_to_contradict_the_mask(self):
        self.assertEqual(self.props(None, "0-63"), th.UNKNOWN)

    def test_a_malformed_mask_is_unknown(self):
        self.assertEqual(self.props(2, "not-a-list"), th.UNKNOWN)

    def test_an_explicit_mask_overrides_the_one_recorded_at_spawn(self):
        a = {"base": "/b", "path": "p", "cpu_set": "0-63", "quota_cores": 9.375, "throttled_usec": 0, "periods": 0}
        self.assertEqual(th.props(a, a, cpu_set="0-3")["run.exec.cpu_oversubscribed"], "false")


class ValidityFacts(unittest.TestCase):
    def test_the_worst_repeat_wins(self):
        reps = [{"run.clean.throttled": "false"}, {"run.clean.throttled": "true"}]
        self.assertEqual(th.validity_facts("none", reps)["throttled"], "true")

    def test_a_repeat_without_the_property_counts_as_unknown(self):
        self.assertEqual(th.validity_facts("none", [{"run.clean.throttled": "false"}, {}])["throttled"], th.UNKNOWN)

    def test_all_false_is_false(self):
        reps = [{"run.clean.throttled": "false"}] * 3
        self.assertEqual(th.validity_facts("none", reps)["throttled"], "false")

    def test_no_repeats_is_unknown(self):
        self.assertEqual(th.validity_facts("none", [])["throttled"], th.UNKNOWN)

    def test_one_props_map_is_accepted_like_a_list(self):
        self.assertEqual(th.validity_facts("none", {"run.clean.throttled": "true"})["throttled"], "true")

    def test_only_the_none_requirement_asks_for_anything(self):
        self.assertTrue(th.validity_facts("none", [])["throttle_required"])
        for req in ("any", None, ""):
            self.assertFalse(th.validity_facts(req, [])["throttle_required"], req)


class ValidityCap(unittest.TestCase):
    def test_an_observed_throttle_caps_a_requiring_purpose_at_suspect(self):
        self.assertEqual(
            engine.throttle_cap({"throttle_required": True, "throttled": "true"}), ("suspect", "cpu_throttled")
        )

    def test_an_unknown_observation_never_caps(self):
        """Pre-change runs and hosts without a readable cgroup keep the validity they had."""
        self.assertIsNone(engine.throttle_cap({"throttle_required": True, "throttled": th.UNKNOWN}))
        self.assertIsNone(engine.throttle_cap({"throttle_required": True}))

    def test_no_throttle_never_caps(self):
        self.assertIsNone(engine.throttle_cap({"throttle_required": True, "throttled": "false"}))

    def test_a_purpose_that_does_not_require_it_never_caps(self):
        self.assertIsNone(engine.throttle_cap({"throttle_required": False, "throttled": "true"}))

    def test_the_requirement_is_read_off_the_policy_row(self):
        policy = {"purposes": {"nightly": {"requires": {"throttle": "none"}}, "pr": {"requires": {}}}}
        self.assertEqual(engine.throttle_requirement(policy, "nightly"), "none")
        self.assertEqual(engine.throttle_requirement(policy, "pr"), "any")
        self.assertEqual(engine.throttle_requirement(policy, "absent"), "any")
        self.assertEqual(engine.throttle_requirement(None, "nightly"), "any")

    def test_capping_lowers_the_state_and_records_the_reason_once(self):
        reps = [{"props": {"run.clean.throttled": "true"}}]
        got = engine.throttle_capped(("valid", [], "nightly", "internal"), "none", reps)
        self.assertEqual(got, ("suspect", ["cpu_throttled"], "nightly", "internal"))
        again = engine.throttle_capped(got, "none", reps)
        self.assertEqual(again[1], ["cpu_throttled"])

    def test_capping_never_raises_a_worse_state(self):
        got = engine.throttle_capped(
            ("invalid", ["not_measured"], "pr", "internal"), "none", [{"props": {"run.clean.throttled": "true"}}]
        )
        self.assertEqual(got[0], "invalid")

    def test_without_a_validity_there_is_nothing_to_cap(self):
        self.assertIsNone(engine.throttle_capped(None, "none", [{"props": {"run.clean.throttled": "true"}}]))

    def test_a_throttled_run_is_suspected_in_a_verdict_whatever_the_floor(self):
        """A throttled number must never read as a clean regression or improvement."""
        exp = {
            "baseline": {"kind": "rolling", "purposes": ["nightly"], "min_n": 1},
            "tolerance": {"pct": 5.0},
            "severity": "advisory",
        }
        args = (exp, "e" * 32, "v" * 32, "lower_is_better", [100.0] * 3, [100.0] * 10)
        got = engine.judge(*args, reasons=["cpu_throttled"])
        self.assertEqual((got["status"], got["reason"]), ("suspected", "cpu_throttled"))
        self.assertEqual(engine.judge(*args, reasons=[])["status"], "pass")
