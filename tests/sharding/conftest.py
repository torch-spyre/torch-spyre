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

"""Suite-wide guard for the sharding device tests (see device_suite.py).

Counts the tests marked ``sharding_device`` / ``sharding_device_suite`` and,
at the end of the session, checks that they actually executed. On a host
with bound VFs a plain ``pytest tests/sharding/`` runs them through the
subprocess wrappers; if that does not happen the session fails. On a host
that cannot run them (device-less, or PF mode without VFs) the session
stays green but says so in the terminal summary, so the skip is visible in
every log instead of silent.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from device_env import (
    device_available,
    mode_usable,
    num_shards,
    promote_vf_mode_to_emulation,
    session_promoted,
)
from device_suite import (
    DEVICE_MODES,
    device_coverage_verdict,
    promoted_uncovered_cases,
    session_is_sharding_only,
)

_GUARD_MARKERS = ("sharding_device", "sharding_device_suite")


# Node ids of the guard-marked tests this session collected and executed,
# per marker (the device tests themselves, and the subprocess wrappers).
# A module-level registry is safe here: one pytest process runs one session.
_device_collected: set[str] = set()
_device_executed: set[str] = set()
_suite_collected: set[str] = set()
_suite_executed: set[str] = set()
# Wrapper cases that reached their body (a call-phase report, any outcome):
# in a promoted session these are the second shard shape's only chance to
# run, so the guard must be able to tell "ran and skipped in its body" from
# "never ran" (a skipif skip produces no call-phase report).
_suite_called: set[str] = set()


def pytest_configure(config):
    for marker in _GUARD_MARKERS:
        config.addinivalue_line(
            "markers",
            f"{marker}: internal to tests/sharding — tags tests the "
            f"coverage guard counts (see device_suite.py)",
        )
    # Before collection imports any test module (and so before anything
    # loads the Flex runtime): a sharding-only session on a VF-mode host
    # runs the emulation device instead. In a mixed session (e.g.
    # ``pytest tests/``) the rewrite is skipped — other directories keep
    # the ambient environment, and the wrapper subprocesses still force
    # their own shape for the device tests.
    if session_is_sharding_only(
        config.args, Path(config.invocation_params.dir).resolve()
    ):
        promote_vf_mode_to_emulation()


def pytest_collection_modifyitems(items):
    for item in items:
        if "sharding_device" in item.keywords:
            _device_collected.add(item.nodeid)
        if "sharding_device_suite" in item.keywords:
            _suite_collected.add(item.nodeid)


def pytest_collection_finish(session):
    if session_promoted():
        # A promoted session runs the device tests in-process at the
        # ambient shape and covers the other shapes and modes through the
        # wrappers' subprocess children. Those children must open the VFIO
        # device, which this process excludes from the moment its first
        # in-process device test opens the runtime — so every wrapper (a
        # stable sort keeps the rest of the order) runs before any device
        # test does.
        #
        # This runs in pytest_collection_finish, not modifyitems, because
        # ordering plugins (--ff, --nf) reorder in their own
        # pytest_collection_modifyitems implementations, which would undo
        # a sort done there; collection_finish runs after all of them.
        session.items[:] = sorted(
            session.items,
            key=lambda item: "sharding_device_suite" not in item.keywords,
        )


def pytest_deselected(items):
    # A -k/-m selection that filters tests out is user intent, not silent
    # rot: the guard only judges the tests the session actually selected.
    for item in items:
        _device_collected.discard(item.nodeid)
        _suite_collected.discard(item.nodeid)


def pytest_runtest_logreport(report):
    # Count executions, not passes: a session whose device tests all
    # failed has real failures to show; the guard's "none executed"
    # message would only mislead next to them.
    if report.when == "call" and report.outcome in ("passed", "failed"):
        if report.nodeid in _device_collected:
            _device_executed.add(report.nodeid)
        if report.nodeid in _suite_collected:
            _suite_executed.add(report.nodeid)
            _suite_called.add(report.nodeid)
    elif report.when == "call" and report.nodeid in _suite_collected:
        # A body skip (unusable mode, or the ambient shape this session
        # runs in-process): the case still ran, which is what the
        # promoted-session check below cares about.
        _suite_called.add(report.nodeid)


def _vf_capable() -> bool:
    """Whether this host could run the device suite right now.

    Mirrors the wrapper's own gate: a device is present and the EMUL1p5
    mode can open it (bound VFs, not a PF-only host). Probed lazily, only
    when the session executed no device tests, because it opens the card
    in a throwaway process (mode_usable caches one probe per shape).
    """
    if not device_available():
        return False
    return mode_usable(DEVICE_MODES["EMUL1p5"], 8)[0]


def pytest_sessionfinish(session, exitstatus):
    import torch

    # Under pytest-xdist every worker collects the whole suite but executes
    # only its share, so a worker that drew no wrapper test would look like
    # "nothing executed" and falsely fail. The controller process runs no
    # tests, so it cannot judge either: the guard is a no-op under xdist.
    # (CI's OOT --parallel is per-file pytest processes across cards, not
    # xdist, so the guard does apply there.)
    if hasattr(session.config, "workerinput"):
        return

    # An early stop (-x, --maxfail, Ctrl-C) is user intent or an already
    # reported failure, not silent rot: the wrapper cases that never got
    # to run must not pile onto the "none executed ... fix the wrapper"
    # banner (which would also run the lazy vf_capable probe — up to
    # 180 s, possibly against a card the interrupted run just gave up
    # waiting for — and turn pytest's own interrupted exit code into
    # TESTS_FAILED). Judged before anything else: a Ctrl-C during the
    # first owed child of a promoted run leaves no call-phase report,
    # so the base verdict would otherwise look like "nothing executed".
    early_stop = (
        bool(getattr(session, "shouldfail", None))
        or bool(getattr(session, "shouldstop", None))
        or exitstatus == pytest.ExitCode.INTERRUPTED
    )
    if early_stop:
        return

    # TORCH_DEVICE_BACKEND_AUTOLOAD=0 (a supported mode, see device_env)
    # leaves torch.spyre unregistered; is_initialized would raise there.
    try:
        runtime_open = torch.spyre.is_initialized()
    except AttributeError:
        runtime_open = False

    verdict, message = device_coverage_verdict(
        device_collected=len(_device_collected),
        device_executed=len(_device_executed),
        suite_collected=len(_suite_collected),
        suite_executed=len(_suite_executed),
        # Lazy: the probe opens the card in a subprocess, so it must not
        # run on a session whose verdict cannot use it (--collect-only,
        # everything executed, an empty selection, or an open runtime —
        # the parent may still hold the card).
        vf_capable=_vf_capable,
        runtime_open=runtime_open,
        collect_only=session.config.option.collectonly,
    )
    if session_promoted() and not session.config.option.collectonly:
        # The promotion ran the device tests in-process at one shape only;
        # the wrappers owe a child run for every other shape and mode. A
        # case that never reached its body means the second shape silently
        # disappeared from a plain VF run (issue #6498) — fail the run.
        uncovered = promoted_uncovered_cases(
            _suite_collected, _suite_called, num_shards()
        )
        if uncovered:
            verdict = "fail"
            message = (
                f"promoted session ran {num_shards()} shards in-process but "
                f"never ran the wrapper case(s) {', '.join(uncovered)} for "
                f"the other shapes/modes — fix the wrapper gating instead "
                f"of skipping"
            )
    if verdict == "pass":
        return
    terminalreporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if terminalreporter is not None:
        bold = verdict == "fail"
        terminalreporter.write_sep(
            "=" if bold else "-", message.upper(), red=bold, bold=bold
        )
    if verdict == "fail":
        # Not an assertion in a test (the session is over): fail the run
        # itself, with the message above as the only trace of why.
        # wrap_session returns session.exitstatus after this hook, so the
        # assignment reaches the process exit code.
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
