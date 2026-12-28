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

"""Read CI crashes and failures from pytest-xdist console output.

Sources are console logs (files or Jenkins build URLs) and plain lists of test
ids. A source may carry a platform label (``power=build-url``); that is how a
crash seen on only some platforms is excluded only there. Failures that look
like a device or environment fault (the same message in many tests) are
singled out by ``systemic_failures``, so they are not excluded as test bugs.
"""

import base64
import http.client
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import regex as re


SIGNALS = {
    "segmentation fault": "SIGSEGV",
    "aborted": "SIGABRT",
    "floating point exception": "SIGFPE",
    "bus error": "SIGBUS",
    "illegal instruction": "SIGILL",
}


# ---------------------------------------------------------------------------
# 1. Crashes from Jenkins output
# ---------------------------------------------------------------------------

# Line prefixes CI adds: Jenkins' timestamper `[2026-12-09T13:50:29.643Z] `, and
# GitHub Actions' `<job>\t<step>\t2026-12-23T11:13:53.2984417Z ` (or the bare
# timestamp in a raw job log).
_TS = re.compile(r"^(?:[^\t\n]*\t[^\t\n]*\t)?\s*\[?\d{4}-\d{2}-\d{2}T[\d:.]+Z?\]?\s*")


_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")  # color codes in Jenkins consoles


def _clean(raw):
    """A console line without color codes or the Jenkins timestamp."""
    return _TS.sub("", _ANSI.sub("", raw)).rstrip()


def _norm(node):
    """One spelling per test: CI prints the same id with and without its
    directory (tests/inductor/test_x__oot_wrapper.py::... vs test_x__oot_wrapper.py::...)."""
    head, sep, rest = node.partition("::")
    return head.rsplit("/", 1)[-1] + sep + rest


def _truncated(node):
    """pytest shortens long ids in its summary (`TestCommonSPY...`)."""
    return node.endswith("...") or "\u2026" in node


_NODE = r"(?P<node>[\w./-]+\.py::[\w.:\[\]-]+)"


_FATAL = re.compile(_NODE + r"\s+Fatal Python error:\s*(?P<sig>[^:\n]+)")


_DOWN = re.compile(r"\[(?P<w>gw\d+)\]\s+node down")


_WFAIL = re.compile(r"\[(?P<w>gw\d+)\].*?\bFAILED\b.*?" + _NODE)


_WCRASH = re.compile(r"worker '?(?P<w>gw\d+)'? crashed while running '?" + _NODE)


_WERR = re.compile(r"\[(?P<w>gw\d+)\].*?\bERROR\b.*?" + _NODE)


# pytest's short summary: `FAILED <id> - <message>` / `ERROR <id> - <message>`
# Jenkins adds bracketed fields before the id: `FAILED [0.0199s] <id> - ...`
_SUMMARY = re.compile(
    r"^(?P<kind>FAILED|ERROR)\s+(?:\[[^\]]*\]\s+)*"
    + _NODE
    + r"(?:\s+-\s+(?P<msg>.*))?$"
)


# A failure that isn't the test's own: the card or the runtime is down.
_SYSTEMIC = re.compile(
    r'"RAS"|/dev/vfio|StreamInErrorState|device (?:is )?(?:lost|hung|not respond)'
    r"|Device or resource busy|card (?:fault|reset)",
    re.I,
)


SYSTEMIC_COUNT = 20  # this many failures with the same message: one cause, not N tests


# a test id in a pasted list: node id, or the dotted form CI tables use
# (test_ops__oot_wrapper.TestCommonSPYRE.test_x)
_DOTTED = re.compile(r"\b(?P<mod>test_\w+)\.(?P<cls>[A-Z]\w*)\.(?P<meth>test_\w+)\b")


@dataclass
class Crash:
    node: str  # test_ops__oot_wrapper.py::TestCommonSPYRE::test_x_spyre_float16
    signal: str = "worker crash"  # SIGSEGV / SIGABRT / ... when the log names it
    kind: str = "crash"  # crash / failed / error (pytest ERROR) / xpass (strict)
    message: str = ""  # failure message from pytest's summary
    workers: set = field(default_factory=set)
    sources: set = field(default_factory=set)
    evidence: list = field(default_factory=list)


def _signal_name(text):
    t = text.strip().lower()
    for k, v in SIGNALS.items():
        if t.startswith(k):
            return v
    return text.strip()


def parse_log(text, source, crashes=None, failures=False):
    """Crashes in a Jenkins console log, keyed by node id. A test counts as
    crashed when the log shows `worker 'gwN' crashed while running <test>`, or
    `[gwN] node down` followed by `[gwN] ... FAILED <test>`. A preceding
    `<test> Fatal Python error: <signal>` line gives the signal.

    With failures=True, tests that fail (FAILED) or error (pytest ERROR) without
    crashing are recorded too (kind failed / error, with pytest's message); a
    strict xfail that passes is recorded as xpass. A crash wins over a failure
    of the same test."""
    crashes = {} if crashes is None else crashes
    fatal = {}
    down = set()
    fails = {}

    def fail(node, kind, msg, line):
        if _truncated(node):
            return
        node = _norm(node)
        if msg and "XPASS" in msg:
            kind = "xpass"
        f = fails.setdefault(node, Crash(node, "", kind))
        if kind != "failed" or f.kind == "failed":
            f.kind = kind if f.kind != "xpass" else f.kind
        if msg and not f.message:
            f.message = msg.strip()
        if line not in f.evidence and len(f.evidence) < 4:
            f.evidence.append(line)

    def add(node, worker, line):
        if _truncated(node):
            return
        node = _norm(node)
        c = crashes.setdefault(node, Crash(node))
        if worker:
            c.workers.add(worker)
        c.sources.add(source)
        if node in fatal:
            c.signal = fatal[node][0]
            if fatal[node][1] not in c.evidence:
                c.evidence.append(fatal[node][1])
        if line not in c.evidence and len(c.evidence) < 6:
            c.evidence.append(line)

    for raw in text.splitlines():
        line = _clean(raw)
        m = _FATAL.search(line)
        if m:
            fatal[_norm(m["node"])] = (
                _signal_name(m["sig"]),
                _ANSI.sub("", raw).strip(),
            )
            continue
        m = _WCRASH.search(line)
        if m:
            add(m["node"], m["w"], _ANSI.sub("", raw).strip())
            continue
        m = _DOWN.search(line)
        if m:
            down.add(m["w"])
            continue
        m = _WFAIL.search(line)
        if m and m["w"] in down:
            down.discard(m["w"])
            add(m["node"], m["w"], _ANSI.sub("", raw).strip())
            continue
        if not failures:
            continue
        clean = _ANSI.sub("", raw).strip()
        m = _SUMMARY.match(line)
        if m:
            fail(m["node"], m["kind"].lower(), m["msg"] or "", clean)
            continue
        m = _WFAIL.search(line) or _WERR.search(line)
        if m:
            fail(m["node"], "error" if _WERR.search(line) else "failed", "", clean)
    for node, f in fails.items():
        if node in crashes and crashes[node].kind == "crash":
            # the crash is what matters, but the test also failed on this
            # platform, so the exclude must cover it here too
            crashes[node].sources.add(source)
            continue
        c = crashes.setdefault(node, f)
        if c is not f:  # the same failure from another log
            c.evidence += [e for e in f.evidence if e not in c.evidence][:2]
            c.message = c.message or f.message
        c.sources.add(source)
    return crashes


def parse_list(text, source, crashes=None):
    """Every test id in a pasted list counts as crashed (you assert it)."""
    crashes = {} if crashes is None else crashes
    for raw in text.splitlines():
        raw = _ANSI.sub("", raw)
        m = re.search(_NODE, raw)
        if m and not _truncated(m["node"]):
            node = _norm(m["node"])
        elif m:
            continue
        else:
            d = _DOTTED.search(raw)
            if not d:
                continue
            node = f"{d['mod']}.py::{d['cls']}::{d['meth']}"
        c = crashes.setdefault(node, Crash(node))
        c.sources.add(source)
        for w in re.findall(r"\bgw\d+\b", raw):
            c.workers.add(w)
        if raw.strip() not in c.evidence and len(c.evidence) < 6:
            c.evidence.append(raw.strip())
    return crashes


def fetch_jenkins(url):
    """A Jenkins build's console text. Auth: JENKINS_USER + JENKINS_TOKEN."""
    u = url.rstrip("/")
    if not u.endswith("consoleText"):
        u += "/consoleText"
    req = urllib.request.Request(u)
    user, token = os.environ.get("JENKINS_USER"), os.environ.get("JENKINS_TOKEN")
    if user and token:
        cred = base64.b64encode(f"{user}:{token}".encode()).decode()
        req.add_header("Authorization", f"Basic {cred}")
    # Console logs are tens of MB; a dropped connection mid-download raises
    # (IncompleteRead) rather than return a partial log, so retry, and never
    # work from a partial one.
    last = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read().decode("utf-8", "replace")
        except (
            http.client.IncompleteRead,
            ConnectionError,
            TimeoutError,
            urllib.error.URLError,
        ) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code < 500:
                raise  # 401/403/404: retrying won't help
            last = e
            time.sleep(10 * (attempt + 1))
    sys.exit(f"could not download {u} completely after 4 tries: {last}")


def labelled(arg):
    """'power=path' -> ('power', 'path'); 'path' -> (basename, 'path')."""
    head, sep, tail = arg.partition("=")
    if sep and head and not re.search(r"[/:\\]", head):
        return head, tail
    return Path(arg.rstrip("/")).name or arg, arg


# ---------------------------------------------------------------------------
# 3. Platforms and the configs
# ---------------------------------------------------------------------------

# platform.machine() names, as torch-spyre's framework tags entries
# (`platform__<arch>`, oot_test_utilities._filter_entries_by_platform).
ARCH_ALIASES = {
    "ppc64le": "ppc64le",
    "ppc64": "ppc64le",
    "ppc": "ppc64le",
    "power": "ppc64le",
    "power10": "ppc64le",
    "p10": "ppc64le",
    "s390x": "s390x",
    "s390": "s390x",
    "z": "s390x",
    "ibmz": "s390x",
    "x86_64": "x86_64",
    "x86": "x86_64",
    "amd64": "x86_64",
}


def arch_of(label):
    """The platform a source label names (power-build-12 -> ppc64le), or None."""
    for tok in re.split(r"[^a-z0-9_]+", label.lower()):
        if tok in ARCH_ALIASES:
            return ARCH_ALIASES[tok]
    return None


def crash_platforms(c, all_platforms=False):
    """The platforms a crash was seen on, or () for "every platform": when
    --all-platforms is given or any of its sources names no platform."""
    if all_platforms:
        return ()
    archs = {arch_of(s) for s in c.sources}
    return () if None in archs else tuple(sorted(archs))


def _signature(msg):
    """A failure message without its variable parts (numbers, ids, paths)."""
    s = re.sub(r"0x[0-9a-f]+|\d+", "N", msg or "")
    # pytest cuts summary messages at different lengths (it fits each line to
    # the terminal), so compare only their start
    return re.sub(r"\s+", " ", s)[:40]


def systemic_failures(crashes):
    """Failures that point at the machine, not the test: a device / RAS
    fault in the message, or the same message in many tests (one cause). They
    are reported, not excluded: hiding them would hide real coverage."""
    fails = [c for c in crashes.values() if c.kind in ("failed", "error")]
    counts = Counter(_signature(c.message) for c in fails if c.message)
    out = {}
    for c in fails:
        if _SYSTEMIC.search(c.message or ""):
            out[c.node] = "its failure is a device/runtime fault, not the test"
        elif c.message and counts[_signature(c.message)] >= SYSTEMIC_COUNT:
            out[c.node] = (
                f"{counts[_signature(c.message)]} tests fail with the same message: "
                "one shared cause, not this test"
            )
    return out
