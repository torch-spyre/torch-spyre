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

"""env.fp.* host facts for a leg's `--env-file`, from /proc, /sys and os-release; an unreadable fact is absent.

Prints {"fingerprint": {...}, "observations": {}}, strings apart from the float env.fp.cpu.base_ghz; exit 0 either way.

  python -m spyre_bench.spyre.probe [--sys-root /sys] [--proc-root /proc] [--etc-root /etc]
"""

import argparse
import json
import sys
from pathlib import Path

from spyre_bench import pinning_plan

KHZ_PER_GHZ = 1_000_000
CPU_MODEL_KEYS = ("model name", "cpu", "Model")  # x86_64/aarch64, ppc64le, device-tree arm
# DMI's stand-ins for a field the board never had flashed; a placeholder is not a fact.
DMI_PLACEHOLDERS = frozenset(
    (
        "to be filled by o.e.m.",
        "default string",
        "system product name",
        "system manufacturer",
        "not specified",
        "not applicable",
        "unknown",
        "none",
        "n/a",
        "o.e.m.",
        "oem",
    )
)


def _text(path):
    """The stripped contents of a sysfs/procfs file, or None when unreadable."""
    try:
        return Path(path).read_text().strip()
    except (OSError, ValueError):
        return None


def host_facts(sys_root="/sys"):
    """env.fp.host.* from `pinning_plan.read_topology`; {} when the topology is unreadable, a non-Linux host
    included."""
    try:
        topo = pinning_plan.read_topology(sys_root)
    except pinning_plan.PinningError:
        return {}
    widths = {len(g) for g in topo.smt_groups} or {1}
    out = {
        "env.fp.host.numa_nodes": str(len(topo.numa_cpus)),
        "env.fp.host.smt": ",".join(str(w) for w in sorted(widths)),
    }
    if topo.llc_groups:
        out["env.fp.host.llc_domains"] = str(len(topo.llc_groups))
    # Partial package ids would under-count cores and fake sub-NUMA clustering.
    if set(topo.node_socket) != set(topo.numa_cpus):
        return out
    cores = {s: 0 for s in topo.node_socket.values()}
    for node, socket in topo.node_socket.items():
        cores[socket] += len(topo.cores(node))
    out["env.fp.host.sockets"] = str(len(cores))
    out["env.fp.host.sub_numa"] = "true" if topo.sub_numa else "false"
    per_socket = set(cores.values())
    if len(per_socket) == 1:
        out["env.fp.host.cores_per_socket"] = str(per_socket.pop())
    return out


def _named(value):
    """A DMI/device-tree string, or None when it is blank, NUL-padded empty or a known placeholder."""
    got = (value or "").replace("\x00", "").strip()
    return got if got and got.lower() not in DMI_PLACEHOLDERS else None


def _dmi(sys_root):
    """(vendor, product) from SMBIOS, which x86_64 and aarch64 hosts expose."""
    root = Path(sys_root) / "class/dmi/id"
    return _named(_text(root / "sys_vendor")), _named(_text(root / "product_name"))


def _device_tree(proc_root):
    """(vendor, product) from the device tree, which is where ppc64le names the machine."""
    root = Path(proc_root) / "device-tree"
    return _named(_text(root / "vendor")), _named(_text(root / "model"))


def _sysinfo(proc_root):
    """(vendor, product) from /proc/sysinfo, which is where s390x names the machine."""
    fields = {}
    for line in (_text(Path(proc_root) / "sysinfo") or "").splitlines():
        key, sep, value = line.partition(":")
        if sep:
            fields.setdefault(key.strip(), value.strip())
    model = " ".join(x for x in (fields.get("Type"), fields.get("Model")) if x)
    return _named(fields.get("Manufacturer")), _named(model)


def chassis_facts(sys_root="/sys", proc_root="/proc"):
    """env.fp.host.vendor and env.fp.host.product: who built the machine, and which model it is.

    Two hosts can agree on CPU model, kernel, OS and topology and still be different machines --
    a Supermicro and a Foxconn chassis cool and clock differently -- so without these the fingerprint
    cannot tell them apart. Each architecture names itself somewhere else, so the first source that
    answers wins; a host where none does leaves both keys absent rather than guessing.
    """
    for vendor, product in (_dmi(sys_root), _device_tree(proc_root), _sysinfo(proc_root)):
        if vendor or product:
            return {k: v for k, v in (("env.fp.host.vendor", vendor), ("env.fp.host.product", product)) if v}
    return {}


def os_facts(sys_root="/sys", proc_root="/proc", etc_root="/etc"):
    """env.fp.kernel, env.fp.os.version, env.fp.governor and env.fp.cpu.*; each key absent when its source is
    silent."""
    facts = {
        "env.fp.kernel": _text(Path(proc_root) / "sys/kernel/osrelease"),
        "env.fp.os.version": _os_version(etc_root),
        "env.fp.governor": _governor(sys_root),
        "env.fp.cpu.model": _cpu_model(proc_root),
    }
    out = {k: v for k, v in facts.items() if v}
    ghz = _base_ghz(sys_root, facts["env.fp.cpu.model"])
    if ghz:
        out["env.fp.cpu.base_ghz"] = ghz
    return out


def _os_version(etc_root):
    """`ID-VERSION_ID` from os-release, else its PRETTY_NAME; None when the file names neither."""
    fields = {}
    for line in (_text(Path(etc_root) / "os-release") or "").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            fields[key.strip()] = value.strip().strip("\"'")
    if fields.get("VERSION_ID"):
        return "-".join(x for x in (fields.get("ID"), fields["VERSION_ID"]) if x)
    return fields.get("PRETTY_NAME") or None


def _governor(sys_root):
    """The cpufreq governors in force, comma-joined, which on a uniform host is the one value the gate compares;
    None when no CPU reports one."""
    root = Path(sys_root) / "devices/system/cpu"
    found = {g for p in root.glob("cpu[0-9]*/cpufreq/scaling_governor") if (g := _text(p))}
    return ",".join(sorted(found)) or None


def _cpu_model(proc_root):
    """The model from /proc/cpuinfo under whichever key the architecture uses; None when none is present."""
    fields = {}
    for line in (_text(Path(proc_root) / "cpuinfo") or "").splitlines():
        key, sep, value = line.partition(":")
        if sep:
            fields.setdefault(key.strip(), value.strip())
    return next((fields[k] for k in CPU_MODEL_KEYS if fields.get(k)), None)


def _base_ghz(sys_root, model):
    """Base clock in GHz from cpufreq, else the `@ 2.00GHz` suffix of the model name; None when neither states one."""
    root = Path(sys_root) / "devices/system/cpu"
    for path in sorted(root.glob("cpu[0-9]*/cpufreq/base_frequency")):
        khz = _text(path)
        if khz and khz.isascii() and khz.isdigit():
            return int(khz) / KHZ_PER_GHZ
    _, at, tail = (model or "").rpartition("@")
    tail = tail.strip().lower()
    if not at or not tail.endswith("ghz"):
        return None
    try:
        return float(tail[:-3])
    except ValueError:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m spyre_bench.spyre.probe", description=__doc__.split("\n")[0])
    ap.add_argument("--sys-root", default="/sys")
    ap.add_argument("--proc-root", default="/proc")
    ap.add_argument("--etc-root", default="/etc")
    ns = ap.parse_args(argv)
    # No env.fp.device.* keys: nothing here reads card firmware, driver or PCIe.
    # A failed probe must not cost the leg its measurements: exit 0 regardless.
    try:
        fingerprint = {
            **host_facts(ns.sys_root),
            **chassis_facts(ns.sys_root, ns.proc_root),
            **os_facts(ns.sys_root, ns.proc_root, ns.etc_root),
        }
    except (OSError, ValueError):
        fingerprint = {}
    print(json.dumps({"fingerprint": fingerprint, "observations": {}}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
