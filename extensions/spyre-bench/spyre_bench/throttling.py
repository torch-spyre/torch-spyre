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

"""Observed CPU bandwidth: the cgroup quota a benchmark ran under, and
whether the kernel throttled it.

This is the bandwidth half of CPU placement; `placement.py` judges affinity
masks and says so. A mask says which CPUs a thread may use, a quota says how
much CPU time the group may spend per period, and the two disagree often: a
pod with a 64-CPU mask and a 9.375-core quota lets a stack size its thread
pools from the mask and then be throttled in periodic freezes.
`cpu_oversubscribed` names exactly that gap.

Linux and cgroups only (/proc, /sys); anywhere else, or when any part of the
read fails, the answer is `unknown`, never `false` - the rule placement.py
follows, for the same reason: an unobservable run must not pass as a clean one.

Quotas nest, and a parent may hold a limit its leaf does not, so the effective
quota is the MINIMUM over the chain from the process's own cgroup up to the
root. Throttle counters are cumulative since the group was created, so a case
is judged on the DELTA between two samples: `sample()` before and after the
command, `props()` to reduce the pair. The output keys are the run.clean.* /
run.exec.* run properties (strings, as stored).

cgroup v2 is one unified hierarchy, so its `/proc/<pid>/cgroup` path resolves
directly under the mount. v1 mounts each controller in its own directory which
is NOT part of that path, so a process in "/pod" reads its quota under
/sys/fs/cgroup/cpu/pod; `cpu_base` finds whichever of V1_CPU_DIRS is mounted.
"""

from pathlib import Path

from spyre_bench import placement

V2_UNLIMITED = "max"  # cpu.max quota field when bandwidth is unlimited
V1_UNLIMITED = -1  # cpu.cfs_quota_us when bandwidth is unlimited
V1_CPU_DIRS = ("cpu", "cpu,cpuacct")  # either spelling of the v1 mount
USEC_PER_SEC = 1_000_000
NSEC_PER_USEC = 1_000
UNKNOWN = "unknown"  # never "false": an unobservable run is not a clean one


def _text(path):
    """The stripped contents of a sysfs/procfs file, or None when unreadable."""
    try:
        return Path(path).read_text().strip()
    except (OSError, ValueError):
        return None


def cgroup_of(pid, proc="/proc"):
    """(unified, path): the process's cgroup for CPU accounting, or None when
    /proc/<pid>/cgroup cannot be read.

    cgroup v2 writes one `0::<path>` line and is `unified`. v1 writes one line
    per controller; the quota lives on the `cpu` controller, so its path comes
    from the line whose controller list contains `cpu`. "" is the root.
    """
    text = _text(Path(proc) / str(pid) / "cgroup")
    if text is None:
        return None
    v1 = None
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, path = parts
        if controllers == "":  # v2: the unified hierarchy has no controller
            return True, path.strip("/")
        if v1 is None and "cpu" in controllers.split(","):
            v1 = path.strip("/")
    return None if v1 is None else (False, v1)


def cpu_base(unified, sys_root="/sys"):
    """The directory a cgroup path resolves under, or None when no v1 CPU
    controller directory is mounted."""
    root = Path(sys_root) / "fs/cgroup"
    if unified:
        return root
    return next((root / name for name in V1_CPU_DIRS if (root / name).is_dir()), None)


def _chain(base, path):
    """Every cgroup directory from `path` up to `base`, leaf first: where a
    nested quota may be set."""
    base = Path(base)
    out, cur = [base / path] if path else [base], path
    while cur:
        cur = str(Path(cur).parent) if "/" in cur else ""
        out.append(base / cur if cur else base)
    return out


def _v2_quota(directory):
    """Quota in cores from a cgroup v2 `cpu.max`, or None when unlimited,
    absent or malformed."""
    text = _text(Path(directory) / "cpu.max")
    if text is None:
        return None
    parts = text.split()
    if len(parts) != 2 or parts[0] == V2_UNLIMITED:
        return None
    try:
        quota, period = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    return quota / period if quota > 0 and period > 0 else None


def _v1_quota(directory):
    """Quota in cores from cgroup v1 `cpu.cfs_quota_us` / `cpu.cfs_period_us`,
    or None when unlimited or malformed."""
    quota, period = _text(Path(directory) / "cpu.cfs_quota_us"), _text(Path(directory) / "cpu.cfs_period_us")
    if quota is None or period is None:
        return None
    try:
        q, p = int(quota), int(period)
    except ValueError:
        return None
    if q == V1_UNLIMITED or q <= 0 or p <= 0:
        return None
    return q / p


def quota_cores(directory):
    """Quota in cores set on one cgroup directory, v2 first then v1, or None
    when that level sets none."""
    v2 = _v2_quota(directory)
    return v2 if v2 is not None else _v1_quota(directory)


def effective_quota(base, path):
    """The binding quota in cores over the cgroup chain, or None when no level
    limits bandwidth.

    The minimum wins: a parent's limit constrains its children whatever the
    leaf says.
    """
    found = [q for d in _chain(base, path) if (q := quota_cores(d)) is not None]
    return min(found) if found else None


def throttle_counters(base, path):
    """(throttled_usec, nr_throttled) from the leaf cgroup's `cpu.stat`, or
    None when it cannot be read.

    v2 reports `throttled_usec`, v1 `throttled_time` in nanoseconds; both
    report `nr_throttled`. The counters are cumulative, so only a difference
    between two reads describes one case.
    """
    leaf = Path(base) / path if path else Path(base)
    text = _text(leaf / "cpu.stat")
    if text is None:
        return None
    fields = {}
    for line in text.splitlines():
        key, _, value = line.partition(" ")
        try:
            fields[key] = int(value)
        except ValueError:
            continue
    if "throttled_usec" in fields:
        usec = fields["throttled_usec"]
    elif "throttled_time" in fields:
        usec = fields["throttled_time"] / NSEC_PER_USEC
    else:
        return None
    if "nr_throttled" not in fields:
        return None
    return usec, fields["nr_throttled"]


def own_cpu_set(pid, proc="/proc"):
    """The process's own affinity mask as a CPU list, or None when unreadable.

    What a stack reads through sched_getaffinity to size its thread pools, so
    it is the width `cpu_oversubscribed` weighs against the quota. Read whether
    or not pinning was requested: an unpinned pod is the usual throttled case.
    """
    text = _text(Path(proc) / str(pid) / "status")
    if text is None:
        return None
    for line in text.splitlines():
        if line.startswith("Cpus_allowed_list:"):
            return line.split(":", 1)[1].strip() or None
    return None


def sample(pid, proc="/proc", sys_root="/sys"):
    """A snapshot of one process's CPU bandwidth state, or None when it cannot
    be observed.

    Taken before a command and re-read with `resample()` after; `props()` turns
    the pair into run properties. None at either end makes it unknown.
    """
    found = cgroup_of(pid, proc)
    if found is None:
        return None
    unified, path = found
    base = cpu_base(unified, sys_root)
    if base is None:
        return None
    counters = throttle_counters(base, path)
    if counters is None:
        return None
    usec, periods = counters
    return {
        "base": str(base),
        "path": path,
        "cpu_set": own_cpu_set(pid, proc),
        "quota_cores": effective_quota(base, path),
        "throttled_usec": usec,
        "periods": periods,
    }


def resample(prev):
    """A second snapshot at the cgroup `prev` resolved, or None when that
    cgroup has gone.

    Read by path, not by pid: the command is reaped by the time a case ends, so
    /proc/<pid> is gone, but the cgroup it ran in outlives it.
    """
    if not prev:
        return None
    counters = throttle_counters(prev["base"], prev["path"])
    if counters is None:
        return None
    usec, periods = counters
    return {
        **prev,
        "quota_cores": effective_quota(prev["base"], prev["path"]),
        "throttled_usec": usec,
        "periods": periods,
    }


def props(start, end, window_s=None, cpu_set=None):
    """run.clean.* / run.exec.* properties for one case from two samples;
    unknown facts are reported as such.

    A sample pair from different cgroups (the command moved, or pid reuse) is
    not a delta and reads as unknown. `window_s` turns the throttled time into
    a share of the case; `cpu_set` overrides the mask recorded at spawn, which
    is what decides `cpu_oversubscribed`.
    """
    quota = (end or start or {}).get("quota_cores")
    cpu_set = cpu_set or (start or {}).get("cpu_set") or (end or {}).get("cpu_set")
    out = {}
    if quota is not None:
        out["run.exec.cpu_quota_cores"] = f"{quota:g}"
    out["run.exec.cpu_oversubscribed"] = _oversubscribed(quota, cpu_set)
    if not start or not end or start["path"] != end["path"]:
        return {**out, "run.clean.throttled": UNKNOWN}
    usec = max(0.0, end["throttled_usec"] - start["throttled_usec"])
    periods = max(0, end["periods"] - start["periods"])
    out["run.clean.throttled"] = "true" if periods or usec else "false"
    out["run.clean.throttle_periods"] = str(periods)
    if window_s and window_s > 0:
        out["run.clean.throttled_pct"] = f"{usec / (window_s * USEC_PER_SEC) * 100:.3f}"
    return out


def _oversubscribed(quota, cpu_set):
    """Whether the affinity mask is wider than the quota allows, as
    "true" / "false" / "unknown".

    Unknown without a quota (no limit, or unreadable) or without an observed
    mask: a stack sizing its thread pools from a mask it is allowed to use is
    only a mistake when a narrower quota exists to contradict it.
    """
    if quota is None or not cpu_set:
        return UNKNOWN
    try:
        width = len(placement.parse_cpu_list(cpu_set))
    except ValueError:
        return UNKNOWN
    return "true" if width > quota else "false"


def validity_facts(requirement, props_):
    """validity_of() facts from a ValidityPolicy `requires.throttle` and the
    props of one run or of every repeat.

    The worst repeat wins: true, then unknown (a repeat without the property
    counts as unknown), then false.
    """
    reps = list(props_) if isinstance(props_, (list, tuple)) else [props_]
    seen = [(p or {}).get("run.clean.throttled", UNKNOWN) for p in reps] or [UNKNOWN]
    worst = "true" if "true" in seen else "false" if all(v == "false" for v in seen) else UNKNOWN
    return {"throttle_required": requirement == "none", "throttled": worst}
