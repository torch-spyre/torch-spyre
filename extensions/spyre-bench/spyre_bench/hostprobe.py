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

"""Host facts for the probe file (`--env-file`): CPU, topology, cgroup CPU limit and, for named PCI devices, NUMA node
and link.

Linux only (/proc, /sys). Every field is read on its own: one that cannot be read (missing file, odd format, another OS)
is left out, never guessed, and `collect` never raises. No device is opened. The cgroup limit is read from a pure v2 or
pure v1 layout; a hybrid mount whose process sits in a v2 group reports none.

The output is a probe file fragment: `fingerprint` holds registered `env.fp.*` keys and `placement_props` the facts that
are not identity. PCI link generation and width enter the fingerprint from the MAXIMUM the link supports, so a power
state that retrains the link down does not change the environment id; both current and maximum are in the props.
"""

import argparse
import json
import sys
from pathlib import Path

import regex as re

from spyre_bench import placement, throttling

PCI_ADDR = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")
PCI_ID = re.compile(r"[0-9a-f]{4}:[0-9a-f]{4}")
LINK_SPEED = re.compile(r"([0-9]{1,3}(?:\.[0-9]{1,3})?) GT/s")
PCIE_GEN = {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5, 64.0: 6}
MAX_LINK_WIDTH = 32


def _read(path):
    try:
        return Path(path).read_text().strip()
    except (OSError, ValueError):
        return None


def _int(path):
    text = _read(path)
    try:
        return int(text)
    except (TypeError, ValueError):
        return None


def _cpu(sys_root, proc, online):
    fp = {}
    for line in (_read(Path(proc) / "cpuinfo") or "").splitlines():
        key, _, value = line.partition(":")
        if key.strip() in ("model name", "cpu") and value.strip():
            fp["env.fp.cpu.model"] = " ".join(value.split())
            break
    kernel = _read(Path(proc) / "sys/kernel/osrelease")
    if kernel:
        fp["env.fp.kernel"] = kernel
    if online:
        freq = Path(sys_root) / f"devices/system/cpu/cpu{min(online)}/cpufreq"
        governor = _read(freq / "scaling_governor")
        if governor:
            fp["env.fp.governor"] = governor
        base = _int(freq / "base_frequency")  # kHz
        if base and base > 0:
            fp["env.fp.cpu.base_ghz"] = f"{base / 1e6:g}"
    return fp


def _topology(sys_root, online):
    """sockets, cores per socket and threads per core, only when every online CPU reports its package and core."""
    where = {}
    for c in online:
        topo = Path(sys_root) / f"devices/system/cpu/cpu{c}/topology"
        pkg, core = _int(topo / "physical_package_id"), _int(topo / "core_id")
        if pkg is None or core is None or pkg < 0 or core < 0:
            return {}
        where.setdefault((pkg, core), []).append(c)
    sockets = {}
    for pkg, core in where:
        sockets.setdefault(pkg, []).append(core)
    threads = {len(v) for v in where.values()}
    cores = {len(v) for v in sockets.values()}
    return {
        "env.fp.host.sockets": str(len(sockets)),
        **({"env.fp.host.cores_per_socket": str(cores.pop())} if len(cores) == 1 else {}),
        **({"env.fp.host.smt": str(threads.pop())} if len(threads) == 1 else {}),
    }


def _numa_nodes(sys_root, online):
    """The NUMA nodes that hold online CPUs; a memory-only node (empty cpulist) is not counted."""
    root = Path(sys_root) / "devices/system/node"
    count = 0
    for node in sorted(root.glob("node[0-9]*")):
        text = _read(node / "cpulist")
        if text is None:
            return {}
        if text and placement.parse_cpu_list(text) & online:
            count += 1
    return {"env.fp.host.numa_nodes": str(count)} if count else {}


def _quota(sys_root, proc):
    found = throttling.cgroup_of("self", proc)
    base = found and throttling.cpu_base(found[0], sys_root)
    quota = base and throttling.effective_quota(base, found[1])
    return {"cpu.cgroup_quota_cores": f"{quota:g}"} if quota else {}


def _discover(sys_root, pci_ids):
    wanted = {i.lower() for i in pci_ids if PCI_ID.fullmatch(i.lower())}
    found = []
    for dev in sorted((Path(sys_root) / "bus/pci/devices").glob("*")):
        vendor, device = _read(dev / "vendor"), _read(dev / "device")
        if vendor and device and f"{vendor.removeprefix('0x')}:{device.removeprefix('0x')}".lower() in wanted:
            found.append(dev.name)
    return found


def _link(speed, width):
    """('<n> GT/s', PCIe generation or None, width) from sysfs link files; each part None when odd or unreadable."""
    m = LINK_SPEED.match(speed or "")
    gt = float(m.group(1)) if m else None
    return (
        f"{gt:g} GT/s" if m else None,
        PCIE_GEN.get(gt),
        width if width is not None and 0 < width <= MAX_LINK_WIDTH else None,
    )


def _devices(sys_root, addresses):
    """Per-device props, and fingerprint lists (one entry per device, in address order) only when every device has the
    value."""
    props, columns, found = {}, {"numa_node": [], "pcie_gen": [], "pcie_width": []}, []
    for addr in addresses:
        dev = Path(sys_root) / "bus/pci/devices" / addr
        if not dev.is_dir():
            continue
        found.append(addr)
        numa = _int(dev / "numa_node")
        if numa is not None:
            props[f"dev.{addr}.numa"] = str(numa)
        cur = _link(_read(dev / "current_link_speed"), _int(dev / "current_link_width"))
        top = _link(_read(dev / "max_link_speed"), _int(dev / "max_link_width"))
        for name, (speed, _, width) in (("", cur), ("max_", top)):
            if speed:
                props[f"dev.{addr}.{name}link_speed"] = speed
            if width:
                props[f"dev.{addr}.{name}link_width"] = str(width)
        for key, value in (("numa_node", numa), ("pcie_gen", top[1]), ("pcie_width", top[2])):
            columns[key].append(None if value is None else str(value))
    if found:
        props["dev.pci"] = ",".join(found)
    return (
        {f"env.fp.device.{k}": ",".join(v) for k, v in columns.items() if v and None not in v},
        props,
    )


def collect(sys_root="/sys", proc="/proc", pci=(), pci_ids=()):
    """The probe file fragment for this host. `pci` are PCI addresses, `pci_ids` are `vendor:device` ids whose devices
    are all probed; a device that is not there is left out."""
    fingerprint, props = {}, {}
    try:
        online = placement.parse_cpu_list(_read(Path(sys_root) / "devices/system/cpu/online") or "")
    except ValueError:
        online = frozenset()
    sections = (
        lambda: (_cpu(sys_root, proc, online), {}),
        lambda: (_topology(sys_root, online) if online else {}, {"cpu.threads": str(len(online))} if online else {}),
        lambda: (_numa_nodes(sys_root, online) if online else {}, {}),
        lambda: ({}, _quota(sys_root, proc)),
        lambda: _devices(
            sys_root,
            sorted({a.lower() for a in pci if PCI_ADDR.fullmatch(a.lower())} | set(_discover(sys_root, pci_ids))),
        ),
    )
    for section in sections:
        try:
            fp, extra = section()
        except Exception:  # noqa: BLE001 - the probe must never fail the run: a field it cannot read is left out
            continue
        fingerprint.update(fp)
        props.update(extra)
    return {"fingerprint": fingerprint, "placement_props": props}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m spyre_bench.hostprobe", description=__doc__.split("\n")[0])
    ap.add_argument("--pci", action="append", default=[], metavar="ADDR", help="PCI address (0000:1a:00.0), repeatable")
    ap.add_argument(
        "--pci-id", action="append", default=[], metavar="VENDOR:DEVICE", help="probe every device with this id"
    )
    ap.add_argument("--out", help="write the probe file here (default: stdout)")
    ap.add_argument("--sys-root", default="/sys")
    ap.add_argument("--proc-root", default="/proc")
    ns = ap.parse_args(argv)
    doc = json.dumps(collect(ns.sys_root, ns.proc_root, ns.pci, ns.pci_id), indent=2, sort_keys=True)
    if ns.out:
        Path(ns.out).write_text(doc + "\n")
    else:
        print(doc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
