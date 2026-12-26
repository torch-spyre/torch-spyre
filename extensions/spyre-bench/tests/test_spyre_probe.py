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

"""The host environment probe: what it reads off a faked /proc and /sys, and what it leaves absent.
python -m pytest -q -p no:cacheprovider tests/test_spyre_probe.py
"""

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from spyre_bench import engine, pinning_plan as pp
from spyre_bench.spyre import probe

TMP = Path(tempfile.mkdtemp(prefix="spyre-bench-probe-tests-"))

CPUINFO = "processor\t: 0\nvendor_id\t: GenuineIntel\nmodel name\t: Intel(R) Xeon(R) Gold 6338 CPU @ 2.00GHz\n"
OS_RELEASE = 'NAME="Red Hat Enterprise Linux"\nID="rhel"\nVERSION_ID="9.4"\nPRETTY_NAME="RHEL 9.4 (Plow)"\n'
TWO_SOCKET = {0: "0-3,8-11", 1: "4-7,12-15"}
SUB_NUMA = {0: "0-3", 1: "4-7", 2: "8-11", 3: "12-15"}
DEVICE_KEYS = [
    "env.fp.device.driver",
    "env.fp.device.firmware",
    "env.fp.device.numa_node",
    "env.fp.device.pcie_gen",
    "env.fp.device.pcie_width",
]


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def make_sys(root, nodes=None, online="0-15", package=lambda c: (c % 8) // 4, siblings=True):
    s = root / "devices/system"
    (s / "cpu").mkdir(parents=True)
    (s / "cpu/online").write_text(online + "\n")
    for n, cl in (nodes or TWO_SOCKET).items():
        (s / f"node/node{n}").mkdir(parents=True)
        (s / f"node/node{n}/cpulist").write_text(cl + "\n")
    for c in sorted(pp.parse_cpu_list(online)):
        cd = s / f"cpu/cpu{c}"
        (cd / "topology").mkdir(parents=True)
        (cd / "topology/thread_siblings_list").write_text((f"{c % 8},{c % 8 + 8}" if siblings else str(c)) + "\n")
        (cd / "topology/physical_package_id").write_text(f"{package(c)}\n")
        (cd / "cache/index0").mkdir(parents=True)
        (cd / "cache/index0/level").write_text("3\n")
        (cd / "cache/index0/shared_cpu_list").write_text(("0-3,8-11" if c % 8 < 4 else "4-7,12-15") + "\n")
        (cd / "cpufreq").mkdir()
        (cd / "cpufreq/scaling_governor").write_text("performance\n")
        (cd / "cpufreq/base_frequency").write_text("2000000\n")


def host(**kwargs):
    """A full fake host: (sys_root, proc_root, etc_root), every fact readable."""
    root = Path(tempfile.mkdtemp(dir=TMP))
    sysd, procd, etcd = root / "sys", root / "proc", root / "etc"
    make_sys(sysd, **kwargs)
    (procd / "sys/kernel").mkdir(parents=True)
    (procd / "sys/kernel/osrelease").write_text("6.8.0-45-generic\n")
    (procd / "cpuinfo").write_text(CPUINFO)
    etcd.mkdir()
    (etcd / "os-release").write_text(OS_RELEASE)
    return sysd, procd, etcd


def drop(root, *patterns):
    for pattern in patterns:
        for p in sorted(root.glob(pattern)):
            shutil.rmtree(p) if p.is_dir() else p.unlink()


def run(roots):
    """(exit status, the parsed JSON object the probe printed)."""
    sysd, procd, etcd = roots
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = probe.main(["--sys-root", str(sysd), "--proc-root", str(procd), "--etc-root", str(etcd)])
    return code, json.loads(out.getvalue())


class FullHost(unittest.TestCase):
    def test_every_readable_fact_is_reported(self):
        code, doc = run(host())
        self.assertEqual(code, 0)
        self.assertEqual(doc["observations"], {})
        self.assertEqual(
            doc["fingerprint"],
            {
                "env.fp.kernel": "6.8.0-45-generic",
                "env.fp.os.version": "rhel-9.4",
                "env.fp.governor": "performance",
                "env.fp.cpu.model": "Intel(R) Xeon(R) Gold 6338 CPU @ 2.00GHz",
                "env.fp.cpu.base_ghz": 2.0,
                "env.fp.host.sockets": "2",
                "env.fp.host.numa_nodes": "2",
                "env.fp.host.cores_per_socket": "4",
                "env.fp.host.smt": "2",
                "env.fp.host.llc_domains": "2",
                "env.fp.host.sub_numa": "false",
            },
        )

    def test_only_base_ghz_is_a_number(self):
        fp = run(host())[1]["fingerprint"]
        self.assertIsInstance(fp.pop("env.fp.cpu.base_ghz"), float)
        self.assertTrue(all(isinstance(v, str) for v in fp.values()))

    def test_more_numa_nodes_than_sockets_is_sub_numa_clustering(self):
        fp = run(host(nodes=SUB_NUMA, package=lambda c: 0, siblings=False))[1]["fingerprint"]
        self.assertEqual(fp["env.fp.host.sub_numa"], "true")
        self.assertEqual(fp["env.fp.host.numa_nodes"], "4")
        self.assertEqual(fp["env.fp.host.sockets"], "1")
        self.assertEqual(fp["env.fp.host.smt"], "1")


class MissingFacts(unittest.TestCase):
    """A fact that cannot be read is absent, never an empty string and never a guess."""

    def absent(self, *patterns, root="sys"):
        roots = host()
        drop({"sys": roots[0], "proc": roots[1], "etc": roots[2]}[root], *patterns)
        code, doc = run(roots)
        self.assertEqual(code, 0)
        return set(run(host())[1]["fingerprint"]) - set(doc["fingerprint"]), doc["fingerprint"]

    def test_no_osrelease_means_no_kernel(self):
        gone, fp = self.absent("sys/kernel/osrelease", root="proc")
        self.assertEqual(gone, {"env.fp.kernel"})
        self.assertEqual(fp["env.fp.host.sockets"], "2")

    def test_no_os_release_file_means_no_os_version(self):
        self.assertEqual(self.absent("os-release", root="etc")[0], {"env.fp.os.version"})

    def test_no_cpufreq_governor_means_no_governor(self):
        self.assertEqual(self.absent("devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor")[0], {"env.fp.governor"})

    def test_no_cpuinfo_means_no_model_but_cpufreq_still_gives_the_clock(self):
        gone, fp = self.absent("cpuinfo", root="proc")
        self.assertEqual(gone, {"env.fp.cpu.model"})
        self.assertEqual(fp["env.fp.cpu.base_ghz"], 2.0)

    def test_without_cpufreq_the_clock_comes_from_the_model_name(self):
        self.assertEqual(self.absent("devices/system/cpu/cpu[0-9]*/cpufreq/base_frequency")[0], set())

    def test_neither_source_means_no_clock(self):
        roots = host()
        drop(roots[0], "devices/system/cpu/cpu[0-9]*/cpufreq/base_frequency")
        drop(roots[1], "cpuinfo")
        self.assertEqual({"env.fp.cpu.base_ghz", "env.fp.cpu.model"} & set(run(roots)[1]["fingerprint"]), set())

    def test_a_malformed_base_frequency_is_not_a_clock(self):
        roots = host()
        for p in sorted(roots[0].glob("devices/system/cpu/cpu[0-9]*/cpufreq/base_frequency")):
            p.write_text("unknown\n")
        drop(roots[1], "cpuinfo")
        self.assertNotIn("env.fp.cpu.base_ghz", run(roots)[1]["fingerprint"])

    def test_an_unreadable_topology_leaves_every_host_key_absent(self):
        gone, fp = self.absent("devices/system/cpu/online")
        self.assertEqual(gone, {k for k in gone if k.startswith("env.fp.host.")})
        self.assertEqual(len(gone), 6)
        self.assertEqual(fp["env.fp.kernel"], "6.8.0-45-generic")

    def test_partial_package_ids_leave_the_socket_facts_absent(self):
        gone, fp = self.absent("devices/system/cpu/cpu[0-9]*/topology/physical_package_id")
        self.assertEqual(gone, {"env.fp.host.sockets", "env.fp.host.cores_per_socket", "env.fp.host.sub_numa"})
        self.assertEqual(fp["env.fp.host.numa_nodes"], "2")

    def test_no_cache_information_means_no_llc_domains(self):
        self.assertEqual(self.absent("devices/system/cpu/cpu[0-9]*/cache")[0], {"env.fp.host.llc_domains"})

    def test_no_sibling_lists_read_as_one_thread_per_core(self):
        gone, fp = self.absent("devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list")
        self.assertEqual(gone, set())
        self.assertEqual(fp["env.fp.host.smt"], "1")
        self.assertEqual(fp["env.fp.host.cores_per_socket"], "8")


class OsRelease(unittest.TestCase):
    def test_pretty_name_stands_in_for_a_missing_version_id(self):
        roots = host()
        (roots[2] / "os-release").write_text('ID="rhel"\nPRETTY_NAME="RHEL 9.4 (Plow)"\n')
        self.assertEqual(run(roots)[1]["fingerprint"]["env.fp.os.version"], "RHEL 9.4 (Plow)")

    def test_a_file_naming_neither_has_no_version(self):
        roots = host()
        (roots[2] / "os-release").write_text("# nothing useful\nNAME=linux\n")
        self.assertNotIn("env.fp.os.version", run(roots)[1]["fingerprint"])


class UnreadableHost(unittest.TestCase):
    def test_nothing_readable_is_empty_maps_and_exit_zero(self):
        root = Path(tempfile.mkdtemp(dir=TMP))
        code, doc = run((root / "sys", root / "proc", root / "etc"))
        self.assertEqual(code, 0)
        self.assertEqual(doc, {"fingerprint": {}, "observations": {}})

    def test_a_non_linux_host_does_not_traceback(self):
        root = Path(tempfile.mkdtemp(dir=TMP))
        out = io.StringIO()
        with mock.patch.object(pp.sys, "platform", "darwin"), contextlib.redirect_stdout(out):
            code = probe.main(["--proc-root", str(root), "--etc-root", str(root)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue()), {"fingerprint": {}, "observations": {}})


class RegistryAgreement(unittest.TestCase):
    def test_every_emitted_key_is_a_declared_fingerprint_attribute(self):
        reg = engine.Registry()
        emitted = set(run(host())[1]["fingerprint"])
        self.assertTrue(emitted <= reg.fingerprint_keys())
        self.assertTrue(all(reg.lookup(k)["fingerprint"] for k in emitted))

    def test_the_device_facts_are_the_only_ones_left_unread(self):
        # A complete host: the chassis keys need SMBIOS, which a bare fake root does not have, and
        # nothing here reads card firmware, driver or PCIe.
        missing = engine.Registry().fingerprint_keys() - set(run(with_dmi(host()))[1]["fingerprint"])
        self.assertEqual(sorted(missing), DEVICE_KEYS)


def with_dmi(roots, vendor="Supermicro", product="SYS-821GE-TNHR"):
    """The same fake host, with SMBIOS naming the machine."""
    sysd, procd, etcd = roots
    d = sysd / "class/dmi/id"
    d.mkdir(parents=True, exist_ok=True)
    if vendor is not None:
        (d / "sys_vendor").write_text(vendor + "\n")
    if product is not None:
        (d / "product_name").write_text(product + "\n")
    return sysd, procd, etcd


class Chassis(unittest.TestCase):
    """Who built the machine. Two hosts can agree on CPU, kernel, OS and topology and still be a
    Supermicro and a Foxconn, which cool and clock differently; without these the fingerprint cannot
    tell them apart."""

    def test_dmi_names_the_machine(self):
        code, doc = run(with_dmi(host()))
        self.assertEqual(code, 0)
        fp = doc["fingerprint"]
        self.assertEqual(fp["env.fp.host.vendor"], "Supermicro")
        self.assertEqual(fp["env.fp.host.product"], "SYS-821GE-TNHR")

    def test_a_host_with_no_dmi_leaves_both_absent(self):
        """Absent, never guessed: the probe's whole contract is that an unreadable fact is missing."""
        code, doc = run(host())
        self.assertEqual(code, 0)
        self.assertNotIn("env.fp.host.vendor", doc["fingerprint"])
        self.assertNotIn("env.fp.host.product", doc["fingerprint"])
        # And the facts that ARE readable still arrive.
        self.assertEqual(doc["fingerprint"]["env.fp.os.version"], "rhel-9.4")

    def test_a_dmi_placeholder_is_not_a_fact(self):
        """A board that was never flashed reports 'To Be Filled By O.E.M.', which is not a vendor."""
        for junk in ("To Be Filled By O.E.M.", "Default string", "System manufacturer", "unknown", ""):
            with self.subTest(junk=junk):
                code, doc = run(with_dmi(host(), vendor=junk, product=junk))
                self.assertEqual(code, 0)
                self.assertNotIn("env.fp.host.vendor", doc["fingerprint"], junk)
                self.assertNotIn("env.fp.host.product", doc["fingerprint"], junk)

    def test_one_readable_half_is_still_reported(self):
        code, doc = run(with_dmi(host(), vendor="Foxconn", product="To Be Filled By O.E.M."))
        self.assertEqual(doc["fingerprint"]["env.fp.host.vendor"], "Foxconn")
        self.assertNotIn("env.fp.host.product", doc["fingerprint"])

    def test_the_device_tree_names_a_power_machine(self):
        """ppc64le has no SMBIOS; its device tree NUL-pads the strings it carries."""
        sysd, procd, etcd = host()
        (procd / "device-tree").mkdir(parents=True)
        (procd / "device-tree/vendor").write_text("IBM\x00")
        (procd / "device-tree/model").write_text("IBM,9080-HEX\x00")
        code, doc = run((sysd, procd, etcd))
        self.assertEqual(code, 0)
        self.assertEqual(doc["fingerprint"]["env.fp.host.vendor"], "IBM")
        self.assertEqual(doc["fingerprint"]["env.fp.host.product"], "IBM,9080-HEX")

    def test_sysinfo_names_a_z_machine(self):
        """s390x names itself in /proc/sysinfo, with the model split across two fields."""
        sysd, procd, etcd = host()
        (procd / "sysinfo").write_text(
            "Manufacturer:         IBM\nType:                 8561\nModel:                701  T01\n"
        )
        code, doc = run((sysd, procd, etcd))
        self.assertEqual(doc["fingerprint"]["env.fp.host.vendor"], "IBM")
        self.assertEqual(doc["fingerprint"]["env.fp.host.product"], "8561 701  T01")

    def test_dmi_wins_over_the_other_sources(self):
        """One machine must not be named twice; the first source that answers is the only one read."""
        sysd, procd, etcd = with_dmi(host())
        (procd / "device-tree").mkdir(parents=True)
        (procd / "device-tree/vendor").write_text("IBM\x00")
        code, doc = run((sysd, procd, etcd))
        self.assertEqual(doc["fingerprint"]["env.fp.host.vendor"], "Supermicro")
