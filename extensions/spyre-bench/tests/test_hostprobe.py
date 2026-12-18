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

"""The host probe against fake /proc and /sys trees: every field readable, each field missing or odd on its own, cgroup
v1 and v2, offline CPUs, memory-only NUMA nodes, and a probe that never raises."""

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from spyre_bench import hostprobe

TMP = Path(tempfile.mkdtemp(prefix="hostprobe-"))
DEV_A, DEV_B = "0000:1d:00.0", "0000:ab:00.0"


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def put(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def make_host(label, packages=2, cores=2, threads=2, online=None, nodes=None, cgroup="v2", quota="150000 100000"):
    """packages x cores x threads CPUs; CPU ids run package-major, core, then thread."""
    root = TMP / label
    sys_, proc = root / "sys", root / "proc"
    cpus = [(p, c, t) for p in range(packages) for c in range(cores) for t in range(threads)]
    for n, (p, c, _) in enumerate(cpus):
        topo = sys_ / f"devices/system/cpu/cpu{n}/topology"
        put(topo / "physical_package_id", f"{p}\n")
        put(topo / "core_id", f"{c}\n")
    total = len(cpus)
    put(sys_ / "devices/system/cpu/online", online or f"0-{total - 1}\n")
    freq = sys_ / "devices/system/cpu/cpu0/cpufreq"
    put(freq / "scaling_governor", "performance\n")
    put(freq / "base_frequency", "2100000\n")
    per = total // packages
    for n in range(packages):
        put(sys_ / f"devices/system/node/node{n}/cpulist", f"{n * per}-{(n + 1) * per - 1}\n")
    for n, text in (nodes or {}).items():
        put(sys_ / f"devices/system/node/node{n}/cpulist", text)
    put(
        proc / "cpuinfo", "processor\t: 0\nvendor_id\t: V\nmodel name\t:   Fake   CPU  @ 2.10GHz\ncpu MHz\t\t: 1999.0\n"
    )
    put(proc / "sys/kernel/osrelease", "6.1.0-test\n")
    if cgroup == "v2":
        put(proc / "self/cgroup", "0::/pod/leaf\n")
        put(sys_ / "fs/cgroup/pod/cpu.max", f"{quota}\n")
        put(sys_ / "fs/cgroup/pod/leaf/cpu.max", "max 100000\n")
    else:
        put(proc / "self/cgroup", "4:cpu,cpuacct:/pod/leaf\n3:memory:/pod/leaf\n")
        base = sys_ / "fs/cgroup/cpu,cpuacct/pod"
        put(base / "cpu.cfs_quota_us", "150000\n")
        put(base / "cpu.cfs_period_us", "100000\n")
        put(base / "leaf/cpu.cfs_quota_us", "-1\n")
        put(base / "leaf/cpu.cfs_period_us", "100000\n")
    return sys_, proc


def make_pci(sys_, addr, numa="1", cur=("16.0 GT/s PCIe", "8"), top=("32.0 GT/s PCIe", "16"), ids=("0xabcd", "0x1234")):
    d = sys_ / "bus/pci/devices" / addr
    put(d / "vendor", ids[0] + "\n")
    put(d / "device", ids[1] + "\n")
    if numa is not None:
        put(d / "numa_node", numa + "\n")
    if cur:
        put(d / "current_link_speed", cur[0] + "\n")
        put(d / "current_link_width", cur[1] + "\n")
    if top:
        put(d / "max_link_speed", top[0] + "\n")
        put(d / "max_link_width", top[1] + "\n")


class FullHostTests(unittest.TestCase):
    def test_every_field_of_a_readable_host(self):
        sys_, proc = make_host("full")
        make_pci(sys_, DEV_A)
        make_pci(sys_, DEV_B, numa="0", cur=("32.0 GT/s PCIe", "16"))
        out = hostprobe.collect(sys_, proc, pci=[DEV_A, DEV_B])
        self.assertEqual(
            out["fingerprint"],
            {
                "env.fp.cpu.model": "Fake CPU @ 2.10GHz",
                "env.fp.kernel": "6.1.0-test",
                "env.fp.governor": "performance",
                "env.fp.cpu.base_ghz": "2.1",
                "env.fp.host.sockets": "2",
                "env.fp.host.cores_per_socket": "2",
                "env.fp.host.smt": "2",
                "env.fp.host.numa_nodes": "2",
                "env.fp.device.numa_node": "1,0",
                "env.fp.device.pcie_gen": "5,5",
                "env.fp.device.pcie_width": "16,16",
            },
        )
        props = out["placement_props"]
        self.assertEqual(props["cpu.threads"], "8")
        self.assertEqual(props["cpu.cgroup_quota_cores"], "1.5")
        self.assertEqual(props["dev.pci"], f"{DEV_A},{DEV_B}")
        self.assertEqual(
            {k: v for k, v in props.items() if k.startswith(f"dev.{DEV_A}.")},
            {
                f"dev.{DEV_A}.numa": "1",
                f"dev.{DEV_A}.link_speed": "16 GT/s",
                f"dev.{DEV_A}.link_width": "8",
                f"dev.{DEV_A}.max_link_speed": "32 GT/s",
                f"dev.{DEV_A}.max_link_width": "16",
            },
        )

    def test_the_fingerprint_follows_the_maximum_link_not_the_current_one(self):
        sys_, proc = make_host("retrained")
        make_pci(sys_, DEV_A, cur=("2.5 GT/s PCIe", "1"))
        fp = hostprobe.collect(sys_, proc, pci=[DEV_A])["fingerprint"]
        self.assertEqual((fp["env.fp.device.pcie_gen"], fp["env.fp.device.pcie_width"]), ("5", "16"))

    def test_the_output_is_json_and_stringly_typed(self):
        sys_, proc = make_host("json")
        out = hostprobe.collect(sys_, proc)
        self.assertEqual(json.loads(json.dumps(out)), out)
        for part in out.values():
            self.assertTrue(all(isinstance(v, str) for v in part.values()))


class AbsentFieldTests(unittest.TestCase):
    def collect(self, label, remove=(), **kw):
        sys_, proc = make_host(label, **kw)
        for rel in remove:
            target = (proc.parent if rel.startswith("proc/") else sys_) / rel
            shutil.rmtree(target) if target.is_dir() else target.unlink()
        return hostprobe.collect(sys_, proc)

    def test_each_field_is_absent_when_only_its_source_is_missing(self):
        cases = {
            "env.fp.cpu.model": "proc/cpuinfo",
            "env.fp.kernel": "proc/sys/kernel/osrelease",
            "env.fp.governor": "devices/system/cpu/cpu0/cpufreq/scaling_governor",
            "env.fp.cpu.base_ghz": "devices/system/cpu/cpu0/cpufreq/base_frequency",
        }
        for key, rel in cases.items():
            with self.subTest(key=key):
                out = self.collect(f"gone-{key}", remove=(rel,))
                self.assertNotIn(key, out["fingerprint"])
                self.assertIn("env.fp.host.sockets", out["fingerprint"])

    def test_no_online_list_leaves_out_everything_that_needs_it(self):
        out = self.collect("no-online", remove=("devices/system/cpu/online",))
        for key in (
            "env.fp.host.sockets",
            "env.fp.host.numa_nodes",
            "env.fp.governor",
            "env.fp.cpu.base_ghz",
        ):
            self.assertNotIn(key, out["fingerprint"])
        self.assertNotIn("cpu.threads", out["placement_props"])
        self.assertEqual(out["fingerprint"]["env.fp.cpu.model"], "Fake CPU @ 2.10GHz")

    def test_a_malformed_online_list_is_treated_as_unreadable(self):
        sys_, proc = make_host("bad-online")
        put(sys_ / "devices/system/cpu/online", "0-x\n")
        out = hostprobe.collect(sys_, proc)
        self.assertNotIn("env.fp.host.sockets", out["fingerprint"])
        self.assertIn("env.fp.kernel", out["fingerprint"])

    def test_one_cpu_without_topology_drops_the_three_topology_fields_only(self):
        out = self.collect("one-cpu", remove=("devices/system/cpu/cpu3/topology/core_id",))
        for key in ("env.fp.host.sockets", "env.fp.host.cores_per_socket", "env.fp.host.smt"):
            self.assertNotIn(key, out["fingerprint"])
        self.assertEqual(out["fingerprint"]["env.fp.host.numa_nodes"], "2")
        self.assertEqual(out["placement_props"]["cpu.threads"], "8")

    def test_garbage_topology_values_are_unreadable_not_zero(self):
        for label, rel, value in (
            ("core-neg", "core_id", "-1"),
            ("core-text", "core_id", "x"),
            ("pkg-neg", "physical_package_id", "-1"),
            ("pkg-text", "physical_package_id", "x"),
            ("pkg-empty", "physical_package_id", ""),
        ):
            with self.subTest(label=label):
                sys_, proc = make_host(f"garbage-{label}")
                put(sys_ / f"devices/system/cpu/cpu1/topology/{rel}", value + "\n")
                self.assertNotIn("env.fp.host.sockets", hostprobe.collect(sys_, proc)["fingerprint"])

    def test_the_governor_comes_from_the_first_online_cpu(self):
        sys_, proc = make_host("cpu0-offline", online="1-7")
        shutil.move(sys_ / "devices/system/cpu/cpu0/cpufreq", sys_ / "devices/system/cpu/cpu1/cpufreq")
        put(sys_ / "devices/system/cpu/cpu1/cpufreq/scaling_governor", "powersave\n")
        fp = hostprobe.collect(sys_, proc)["fingerprint"]
        self.assertEqual((fp["env.fp.governor"], fp["env.fp.cpu.base_ghz"]), ("powersave", "2.1"))

    def test_an_empty_or_odd_file_is_absent(self):
        sys_, proc = make_host("odd")
        put(proc / "cpuinfo", "processor : 0\nmodel name :\n")
        put(sys_ / "devices/system/cpu/cpu0/cpufreq/scaling_governor", "\n")
        put(sys_ / "devices/system/cpu/cpu0/cpufreq/base_frequency", "fast\n")
        fp = hostprobe.collect(sys_, proc)["fingerprint"]
        for key in ("env.fp.cpu.model", "env.fp.governor", "env.fp.cpu.base_ghz"):
            self.assertNotIn(key, fp)
        put(sys_ / "devices/system/cpu/cpu0/cpufreq/base_frequency", "0\n")
        self.assertNotIn("env.fp.cpu.base_ghz", hostprobe.collect(sys_, proc)["fingerprint"])

    def test_the_model_line_of_a_power_host(self):
        sys_, proc = make_host("power")
        put(proc / "cpuinfo", "processor\t: 0\ncpu\t\t: POWER-x (architected)\nclock\t: 3000MHz\n")
        self.assertEqual(hostprobe.collect(sys_, proc)["fingerprint"]["env.fp.cpu.model"], "POWER-x (architected)")


class TopologyTests(unittest.TestCase):
    def test_offline_cpus_are_not_counted_and_never_read(self):
        sys_, proc = make_host("offline", online="0-3,6-7")
        for n in (4, 5):  # an offline CPU has no topology directory
            shutil.rmtree(sys_ / f"devices/system/cpu/cpu{n}/topology")
        put(sys_ / "devices/system/node/node0/cpulist", "0-3\n")
        put(sys_ / "devices/system/node/node1/cpulist", "4-7\n")
        out = hostprobe.collect(sys_, proc)
        fp = out["fingerprint"]
        self.assertEqual(out["placement_props"]["cpu.threads"], "6")
        self.assertEqual((fp["env.fp.host.sockets"], fp["env.fp.host.numa_nodes"]), ("2", "2"))
        self.assertNotIn("env.fp.host.cores_per_socket", fp)  # package 0 has 2 cores, package 1 has 1

    def test_uneven_threads_per_core_leave_smt_out(self):
        sys_, proc = make_host("uneven", online="0-6")
        fp = hostprobe.collect(sys_, proc)["fingerprint"]
        self.assertNotIn("env.fp.host.smt", fp)
        self.assertEqual(fp["env.fp.host.sockets"], "2")

    def test_one_thread_per_core_is_smt_one(self):
        sys_, proc = make_host("nosmt", threads=1)
        self.assertEqual(hostprobe.collect(sys_, proc)["fingerprint"]["env.fp.host.smt"], "1")

    def test_a_node_whose_cpus_are_all_offline_is_not_counted(self):
        sys_, proc = make_host("node-offline", online="0-3")
        self.assertEqual(hostprobe.collect(sys_, proc)["fingerprint"]["env.fp.host.numa_nodes"], "1")

    def test_a_memory_only_numa_node_is_not_counted(self):
        sys_, proc = make_host("memnode", nodes={2: "\n"})
        self.assertEqual(hostprobe.collect(sys_, proc)["fingerprint"]["env.fp.host.numa_nodes"], "2")

    def test_numa_is_absent_without_a_node_directory_or_with_an_unreadable_node(self):
        sys_, proc = make_host("nonuma")
        shutil.rmtree(sys_ / "devices/system/node")
        self.assertNotIn("env.fp.host.numa_nodes", hostprobe.collect(sys_, proc)["fingerprint"])
        sys_, proc = make_host("badnode")
        (sys_ / "devices/system/node/node1/cpulist").unlink()
        self.assertNotIn("env.fp.host.numa_nodes", hostprobe.collect(sys_, proc)["fingerprint"])


class CgroupTests(unittest.TestCase):
    def test_v2_takes_the_binding_limit_over_the_chain(self):
        sys_, proc = make_host("v2")
        self.assertEqual(hostprobe.collect(sys_, proc)["placement_props"]["cpu.cgroup_quota_cores"], "1.5")

    def test_v1_takes_the_binding_limit_over_the_chain(self):
        sys_, proc = make_host("v1", cgroup="v1")
        self.assertEqual(hostprobe.collect(sys_, proc)["placement_props"]["cpu.cgroup_quota_cores"], "1.5")

    def test_unlimited_or_unreadable_is_absent(self):
        for label, kw in (("unlimited2", {"quota": "max 100000"}), ("unlimited1", {"cgroup": "v1"})):
            sys_, proc = make_host(label, **kw)
            if kw.get("cgroup") == "v1":
                put(sys_ / "fs/cgroup/cpu,cpuacct/pod/cpu.cfs_quota_us", "-1\n")
            with self.subTest(label=label):
                self.assertNotIn("cpu.cgroup_quota_cores", hostprobe.collect(sys_, proc)["placement_props"])
        sys_, proc = make_host("nocgroup")
        (proc / "self/cgroup").unlink()
        self.assertNotIn("cpu.cgroup_quota_cores", hostprobe.collect(sys_, proc)["placement_props"])
        sys_, proc = make_host("garbage-quota", quota="lots 100000")
        self.assertNotIn("cpu.cgroup_quota_cores", hostprobe.collect(sys_, proc)["placement_props"])


class DeviceTests(unittest.TestCase):
    def test_a_missing_or_malformed_address_is_left_out(self):
        sys_, proc = make_host("dev-missing")
        make_pci(sys_, DEV_A)
        out = hostprobe.collect(sys_, proc, pci=[DEV_A, DEV_B, "not-an-address", "0000-1d-00-0"])
        self.assertEqual(out["placement_props"]["dev.pci"], DEV_A)
        self.assertEqual(out["fingerprint"]["env.fp.device.numa_node"], "1")

    def test_a_path_is_not_a_pci_address(self):
        sys_, proc = make_host("dev-path")
        make_pci(sys_, DEV_A)
        out = hostprobe.collect(sys_, proc, pci=["../../../devices/system/cpu", "..", f"{DEV_A}/", "", DEV_A])
        self.assertEqual(out["placement_props"]["dev.pci"], DEV_A)

    def test_an_address_is_matched_case_insensitively_once(self):
        sys_, proc = make_host("dev-case")
        make_pci(sys_, DEV_B)
        out = hostprobe.collect(sys_, proc, pci=[DEV_B.upper(), DEV_B])
        self.assertEqual(out["placement_props"]["dev.pci"], DEV_B)

    def test_a_device_with_no_numa_file_blocks_the_list_but_not_its_other_facts(self):
        sys_, proc = make_host("dev-nonuma")
        make_pci(sys_, DEV_A)
        make_pci(sys_, DEV_B, numa=None)
        out = hostprobe.collect(sys_, proc, pci=[DEV_A, DEV_B])
        self.assertNotIn("env.fp.device.numa_node", out["fingerprint"])
        self.assertEqual(out["fingerprint"]["env.fp.device.pcie_gen"], "5,5")
        self.assertNotIn(f"dev.{DEV_B}.numa", out["placement_props"])
        self.assertEqual(out["placement_props"][f"dev.{DEV_A}.numa"], "1")

    def test_numa_minus_one_is_recorded_as_it_is(self):
        sys_, proc = make_host("dev-numa-1")
        make_pci(sys_, DEV_A, numa="-1")
        out = hostprobe.collect(sys_, proc, pci=[DEV_A])
        self.assertEqual(out["fingerprint"]["env.fp.device.numa_node"], "-1")
        self.assertEqual(out["placement_props"][f"dev.{DEV_A}.numa"], "-1")

    def test_odd_link_values_are_absent_not_guessed(self):
        sys_, proc = make_host("dev-odd")
        make_pci(sys_, DEV_A, cur=("Unknown speed", "0"), top=("12.5 GT/s PCIe", "99"))
        out = hostprobe.collect(sys_, proc, pci=[DEV_A])
        props = {k for k in out["placement_props"] if k.startswith(f"dev.{DEV_A}.")}
        self.assertEqual(props, {f"dev.{DEV_A}.numa", f"dev.{DEV_A}.max_link_speed"})
        self.assertEqual(out["placement_props"][f"dev.{DEV_A}.max_link_speed"], "12.5 GT/s")
        for key in ("env.fp.device.pcie_gen", "env.fp.device.pcie_width"):
            self.assertNotIn(key, out["fingerprint"])

    def test_old_kernel_link_speed_without_a_fraction(self):
        sys_, proc = make_host("dev-old")
        make_pci(sys_, DEV_A, top=("8 GT/s", "4"))
        self.assertEqual(hostprobe.collect(sys_, proc, pci=[DEV_A])["fingerprint"]["env.fp.device.pcie_gen"], "3")

    def test_devices_found_by_vendor_and_device_id(self):
        sys_, proc = make_host("dev-id")
        make_pci(sys_, DEV_A)
        make_pci(sys_, DEV_B, ids=("0xabcd", "0x1234"))
        make_pci(sys_, "0000:00:01.0", ids=("0x5678", "0x1234"))
        put(sys_ / "bus/pci/devices/0000:00:02.0/vendor", "0xabcd\n")  # no device file
        out = hostprobe.collect(sys_, proc, pci_ids=["abcd:1234"])
        self.assertEqual(out["placement_props"]["dev.pci"], f"{DEV_A},{DEV_B}")
        self.assertEqual(hostprobe.collect(sys_, proc, pci_ids=["abcd:ffff"])["placement_props"].get("dev.pci"), None)

    def test_a_malformed_id_matches_nothing(self):
        sys_, proc = make_host("dev-badid")
        make_pci(sys_, DEV_A)
        for bad in ("abcd", "abcd:12", "xyz:1234", ""):
            self.assertNotIn("dev.pci", hostprobe.collect(sys_, proc, pci_ids=[bad])["placement_props"])

    def test_emitted_keys_are_registered(self):
        sys_, proc = make_host("registered")
        make_pci(sys_, DEV_A)
        keys = set(hostprobe.collect(sys_, proc, pci=[DEV_A])["fingerprint"])
        text = (Path(hostprobe.__file__).parent / "core/pack.yaml").read_text()
        for k in keys:
            self.assertIn(f"key: {k},", text)

    def test_no_devices_asked_means_no_device_fields(self):
        sys_, proc = make_host("dev-none")
        make_pci(sys_, DEV_A)
        out = hostprobe.collect(sys_, proc)
        self.assertFalse([k for k in {**out["fingerprint"], **out["placement_props"]} if "device" in k or "dev." in k])


class NeverRaisesTests(unittest.TestCase):
    def test_a_missing_root_yields_empty_parts(self):
        out = hostprobe.collect(TMP / "nowhere/sys", TMP / "nowhere/proc", pci=[DEV_A], pci_ids=["abcd:1234"])
        self.assertEqual(out, {"fingerprint": {}, "placement_props": {}})

    def test_unreadable_binary_and_directory_sources_are_absent(self):
        sys_, proc = make_host("hostile")
        (proc / "cpuinfo").write_bytes(b"\xff\xfe\x00model name : x\n")
        (proc / "sys/kernel/osrelease").unlink()
        (proc / "sys/kernel/osrelease").mkdir()
        (sys_ / "devices/system/cpu/cpu0/cpufreq/scaling_governor").unlink()
        (sys_ / "devices/system/cpu/cpu0/cpufreq/scaling_governor").mkdir()
        out = hostprobe.collect(sys_, proc)
        for key in ("env.fp.cpu.model", "env.fp.kernel", "env.fp.governor"):
            self.assertNotIn(key, out["fingerprint"])
        self.assertIn("env.fp.host.sockets", out["fingerprint"])

    def test_a_failing_section_does_not_stop_the_others(self):
        sys_, proc = make_host("boom")
        original = hostprobe._topology

        def boom(*a):
            raise RuntimeError("boom")

        hostprobe._topology = boom
        try:
            out = hostprobe.collect(sys_, proc)
        finally:
            hostprobe._topology = original
        self.assertNotIn("env.fp.host.sockets", out["fingerprint"])
        self.assertEqual(out["fingerprint"]["env.fp.kernel"], "6.1.0-test")
        self.assertIn("cpu.cgroup_quota_cores", out["placement_props"])


class CliTests(unittest.TestCase):
    def test_stdout_and_out_file_carry_the_same_document(self):
        sys_, proc = make_host("cli")
        make_pci(sys_, DEV_A)
        args = ["--sys-root", str(sys_), "--proc-root", str(proc), "--pci", DEV_A]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(hostprobe.main(args), 0)
        out = TMP / "cli-out.json"
        self.assertEqual(hostprobe.main([*args, "--out", str(out)]), 0)
        self.assertEqual(json.loads(buf.getvalue()), json.loads(out.read_text()))
        self.assertEqual(hostprobe.main(["--sys-root", str(TMP / "nowhere")]), 0)

    def test_the_output_is_a_valid_probe_file(self):
        from spyre_bench import run as run_cmd

        sys_, proc = make_host("cli-valid")
        out = TMP / "probe.json"
        hostprobe.main(["--sys-root", str(sys_), "--proc-root", str(proc), "--out", str(out)])
        doc = run_cmd.load_env_file(str(out))
        self.assertIn("env.fp.kernel", doc["fingerprint"])


if __name__ == "__main__":
    unittest.main()
