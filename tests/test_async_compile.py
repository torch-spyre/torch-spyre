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

"""Device-free tests for parallel backend compilation."""

from concurrent.futures import Future
import importlib.util
import itertools
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch, MagicMock

import pytest
import torch
from torch._inductor.codecache import CodeCacheFuture
from torch._inductor.async_compile import shutdown_compile_workers

from torch_spyre._inductor import config as spyre_config
from torch_spyre._inductor.codegen.compute_ops import SymbolKind
from torch_spyre.execution import async_compile as async_compile_mod
from torch_spyre.execution import kernel_cache

FIXED_UUID_HEX = "ab12cd34ef56ab12cd34ef56ab12cd34"


@pytest.fixture(autouse=True)
def _backend_pass_timing_off(tmp_path):
    """A SPYRE_BACKEND_PASS_TIMING in the environment must not reach these tests:
    no real dbo-opt probe, no records in the real temp dir, and no profiler hook
    left installed for the rest of the session. A test that wants it on turns it
    on itself, and records under ``tmp_path / "records"``."""
    with (
        spyre_config.patch(backend_pass_timing=False),
        patch.object(async_compile_mod._dbo_opt_trace, "install"),
        patch.object(async_compile_mod, "_pass_timing_root", str(tmp_path / "records")),
    ):
        yield


class _RecordingPool:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, tuple[Any, ...]]] = []
        self.futures: list[Future[str]] = []

    def submit(self, fn, *args):
        future = Future[str]()
        self.calls.append((fn, args))
        self.futures.append(future)
        return future


def _runner(
    name,
    code_dir,
    kernel_provenance=None,
    symbol_kinds=None,
    sdsc_bundle_dir_prefix=None,
):
    return name, code_dir, kernel_provenance, symbol_kinds, sdsc_bundle_dir_prefix


def _load_config(monkeypatch):
    # Exercise import-time environment resolution without replacing the config
    # module used by other tests or launching a fresh Python for every spelling.
    name = "_test_async_compile_config"
    spec = importlib.util.spec_from_file_location(name, spyre_config.__file__)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return sys.modules[name]


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, True),
        ("0", False),
        ("false", False),
        (" NO ", False),
        ("1", True),
        ("TRUE", True),
        ("yes", True),
    ],
)
def test_loop_unroll_environment_and_cache_key(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("SPYRE_BACKEND_LOOP_UNROLL", raising=False)
    else:
        monkeypatch.setenv("SPYRE_BACKEND_LOOP_UNROLL", value)
    config = _load_config(monkeypatch)
    assert config.backend_loop_unroll is expected

    with (
        patch.object(
            kernel_cache, "_get_backend_compiler_version", return_value="test"
        ),
        patch.object(kernel_cache, "_get_torch_spyre_version", return_value="test"),
        spyre_config.patch(backend_loop_unroll=config.backend_loop_unroll),
    ):
        resolved = kernel_cache.compute_specs_hash([])
        assert resolved == kernel_cache.compute_specs_hash(
            [], backend_loop_unroll=expected
        )
        assert resolved != kernel_cache.compute_specs_hash(
            [], backend_loop_unroll=not expected
        )


@pytest.mark.parametrize("value", ["", "2", "invalid"])
def test_loop_unroll_rejects_invalid_environment(monkeypatch, value):
    monkeypatch.setenv("SPYRE_BACKEND_LOOP_UNROLL", value)
    with pytest.raises(ValueError, match="SPYRE_BACKEND_LOOP_UNROLL must be"):
        _load_config(monkeypatch)


@pytest.mark.parametrize(
    "value,expected", [(None, 60.0), ("90", 90.0), ("0", 0.0), ("-5", -5.0)]
)
def test_backend_compile_timeout_environment(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("SPYRE_BACKEND_COMPILE_TIMEOUT_SECONDS", raising=False)
    else:
        monkeypatch.setenv("SPYRE_BACKEND_COMPILE_TIMEOUT_SECONDS", value)
    assert _load_config(monkeypatch).backend_compile_timeout_seconds == expected


@pytest.mark.parametrize(
    "value", ["", "abc", "nan", "inf", "-inf", "1e400", "1e-400", "-1e-400"]
)
def test_backend_compile_timeout_rejects_invalid_environment(monkeypatch, value):
    monkeypatch.setenv("SPYRE_BACKEND_COMPILE_TIMEOUT_SECONDS", value)
    with pytest.raises(
        ValueError,
        match="SPYRE_BACKEND_COMPILE_TIMEOUT_SECONDS must be",
    ):
        _load_config(monkeypatch)


def test_bundle_cache_key_includes_resolved_device_mlir():
    with (
        patch.object(
            kernel_cache, "_get_backend_compiler_version", return_value="test"
        ),
        patch.object(kernel_cache, "_get_torch_spyre_version", return_value="test"),
    ):
        default = kernel_cache.compute_specs_hash([], ktir_device_mlir="")
        custom = kernel_cache.compute_specs_hash(
            [], ktir_device_mlir="/some/device.mlir"
        )
    assert default != custom


@pytest.mark.parametrize("unroll", [False, True])
@pytest.mark.parametrize("timeout", [60.0, None])
def test_backend_compiler_forwards_loop_unroll_control(tmp_path, unroll, timeout):
    code_dir = tmp_path / "spyreCodeDir"
    code_dir.mkdir()
    (code_dir / "spyrecode.json").write_text("{}")
    # A worker's environment and imported config may disagree with the parent.
    env = {"SPYRE_BACKEND_LOOP_UNROLL": str(int(not unroll))}
    with (
        spyre_config.patch(
            backend_loop_unroll=not unroll, ktir_device_mlir="/worker/device.mlir"
        ),
        patch.object(async_compile_mod, "_check_backend_compiler_on_path"),
        patch.object(async_compile_mod.subprocess, "run") as run,
    ):
        assert async_compile_mod._run_backend_compiler(
            "kernel", str(tmp_path), env, unroll, "/parent/device.mlir", timeout
        ) == str(tmp_path)
    args = run.call_args.args[0]
    flags = [arg for arg in args if arg.startswith("--enable-loop-unroll=")]
    assert flags == [f"--enable-loop-unroll={int(unroll)}"]
    assert "--device=/parent/device.mlir" in args
    assert run.call_args.kwargs["env"] == env
    assert run.call_args.kwargs["timeout"] == timeout


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, False),
        ("0", False),
        ("false", False),
        (" NO ", False),
        ("1", True),
        ("TRUE", True),
        ("yes", True),
    ],
)
def test_backend_pass_timing_environment(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("SPYRE_BACKEND_PASS_TIMING", raising=False)
    else:
        monkeypatch.setenv("SPYRE_BACKEND_PASS_TIMING", value)
    assert _load_config(monkeypatch).backend_pass_timing is expected


@pytest.mark.parametrize("value", ["", "2", "on"])
def test_backend_pass_timing_rejects_invalid_environment(monkeypatch, value):
    monkeypatch.setenv("SPYRE_BACKEND_PASS_TIMING", value)
    with pytest.raises(ValueError, match="SPYRE_BACKEND_PASS_TIMING must be"):
        _load_config(monkeypatch)


def _compiled_dir(tmp_path: Path, name: str = "abcd1234_sdsc_fused_0_xyz") -> Path:
    """A bundle dir in the state dbo-opt leaves it after a successful run."""
    bundle_dir = tmp_path / "cache" / name
    (bundle_dir / "spyreCodeDir").mkdir(parents=True)
    (bundle_dir / "spyreCodeDir" / "spyrecode.json").write_text("{}")
    return bundle_dir


def _pass_timing(root: Path, trace: bool = True):
    return async_compile_mod._PassTiming(root=str(root), trace=trace)


def _run_with_pass_timing(
    bundle_dir: Path, env, pass_timing, run=None
) -> tuple[list[str], RuntimeError | None]:
    """Run the backend compile with ``subprocess.run`` faked by ``run`` (default:
    dbo-opt exits 0); return the dbo-opt command and the error the compile
    raised, if any. The worker must take the parent's decision, never probe
    dbo-opt itself: a probe here fails the test."""

    def ok(cmd, **kwargs):
        return async_compile_mod.subprocess.CompletedProcess(cmd, 0, "", "")

    with (
        patch.object(async_compile_mod, "_check_backend_compiler_on_path"),
        patch.object(async_compile_mod, "try_collect"),
        patch.object(
            async_compile_mod,
            "_dbo_opt_supports_pass_trace",
            side_effect=AssertionError("probed in the worker"),
        ),
        patch.object(
            async_compile_mod.subprocess, "run", side_effect=run or ok
        ) as fake_run,
    ):
        error = None
        try:
            async_compile_mod._run_backend_compiler(
                "sdsc_fused_0", str(bundle_dir), env, True, "", 60.0, pass_timing
            )
        except RuntimeError as exc:
            error = exc
    return fake_run.call_args.args[0], error


def _trace_flags(cmd) -> list[str]:
    return [a for a in cmd if a.startswith("--dbo-pass-trace-to")]


def test_backend_pass_timing_off_adds_no_flags_and_writes_nothing(tmp_path):
    bundle_dir = _compiled_dir(tmp_path)
    cmd, error = _run_with_pass_timing(bundle_dir, {"RANK": "0"}, None)
    assert error is None
    assert _trace_flags(cmd) == []
    assert not (tmp_path / "timing").exists()


@pytest.mark.parametrize("env,rank", [({}, "0"), ({"RANK": "2"}, "2")])
def test_backend_pass_trace_requested_in_the_record_dir(tmp_path, env, rank):
    """dbo-opt is asked for its pass trace in the run's record dir -- under the
    kernel name and the bundle dir's name, and the worker environment's RANK --
    which exists before dbo-opt runs, since dbo-opt writes the file there
    itself. The bundle dir (which may become a kernel-cache entry) is untouched."""
    bundle_dir = _compiled_dir(tmp_path)
    out = tmp_path / "timing" / "sdsc_fused_0" / bundle_dir.name
    seen = {}

    def run(cmd, **kwargs):
        seen["dir_existed"] = out.is_dir()
        return async_compile_mod.subprocess.CompletedProcess(cmd, 0, "", "")

    cmd, error = _run_with_pass_timing(
        bundle_dir, env, _pass_timing(tmp_path / "timing"), run
    )
    assert error is None
    flag = f"--dbo-pass-trace-to={out / f'dbo-opt.passes.rank{rank}.json'}"
    assert _trace_flags(cmd) == [flag]
    # An option, so before the positional bundle path.
    assert cmd.index(flag) < cmd.index(str(bundle_dir / "bundle.mlir"))
    assert seen["dir_existed"]
    assert sorted(p.name for p in bundle_dir.iterdir()) == ["spyreCodeDir"]


def _fails(exc):
    def run(cmd, **kwargs):
        raise exc

    return run


@pytest.mark.parametrize(
    "outcome,returncode,timed_out",
    [
        ("ok", 0, False),
        ("exit 3", 3, False),
        ("timeout", None, True),
        ("no spyrecode", 0, False),
    ],
)
@pytest.mark.parametrize("trace", [True, False])
def test_backend_run_span_recorded_for_every_outcome(
    tmp_path, outcome, returncode, timed_out, trace
):
    """The span is written whatever dbo-opt did, and whether or not it can
    write a pass trace; a failed compile still fails."""
    sp = async_compile_mod.subprocess
    if outcome == "no spyrecode":
        bundle_dir = tmp_path / "cache" / "abcd1234_sdsc_fused_0_xyz"
        bundle_dir.mkdir(parents=True)
    else:
        bundle_dir = _compiled_dir(tmp_path)
    run = {
        "ok": None,
        "exit 3": _fails(sp.CalledProcessError(3, "dbo-opt", "", "boom")),
        "timeout": _fails(sp.TimeoutExpired("dbo-opt", 60.0)),
        "no spyrecode": None,
    }[outcome]
    timing = _pass_timing(tmp_path / "timing", trace)
    cmd, error = _run_with_pass_timing(bundle_dir, {"RANK": "1"}, timing, run)
    assert (error is None) is (outcome == "ok")
    assert bool(_trace_flags(cmd)) is trace
    out = tmp_path / "timing" / "sdsc_fused_0" / bundle_dir.name
    span = json.loads((out / "dbo-opt.span.rank1.json").read_text())
    assert span["returncode"] == returncode
    assert span["timed_out"] is timed_out
    assert span["kernel"] == "sdsc_fused_0"
    assert span["pid"] == os.getpid()
    assert span["start_ns"] <= span["end_ns"]
    assert span["duration_ns"] >= 0


def test_backend_run_span_duration_is_monotonic(tmp_path):
    """Start and end from the wall clock, the duration from the monotonic one:
    here the wall clock steps by 1000 and the monotonic one by 150."""
    with (
        patch.object(
            async_compile_mod.subprocess,
            "run",
            side_effect=lambda cmd, **k: async_compile_mod.subprocess.CompletedProcess(
                cmd, 0
            ),
        ),
        patch.object(
            async_compile_mod.time, "time_ns", side_effect=itertools.count(10**6, 1000)
        ),
        patch.object(
            async_compile_mod.time, "monotonic_ns", side_effect=itertools.count(0, 150)
        ),
    ):
        async_compile_mod._run_recorded(["dbo-opt"], str(tmp_path), "0", "k")
    span = json.loads((tmp_path / "dbo-opt.span.rank0.json").read_text())
    assert span["duration_ns"] == 150
    assert span["end_ns"] - span["start_ns"] == 1000


def test_backend_run_unrecordable_does_not_fail_compile(tmp_path):
    """A record dir that cannot be made: no trace flag and no span, one warning,
    and the compile still succeeds."""
    bundle_dir = _compiled_dir(tmp_path)
    root = tmp_path / "timing"
    root.write_text("not a directory")  # makes makedirs() below it fail
    with patch.object(async_compile_mod, "logger") as logger:
        cmd, error = _run_with_pass_timing(bundle_dir, {}, _pass_timing(root))
    assert error is None
    assert _trace_flags(cmd) == []
    logger.warning.assert_called_once()
    assert "dbo-opt run not recorded" in logger.warning.call_args.args[0]


def test_backend_run_span_write_failure_does_not_fail_compile(tmp_path):
    """The record dir vanishing while dbo-opt runs: a warning, no exception."""
    bundle_dir = _compiled_dir(tmp_path)
    root = tmp_path / "timing"

    def run(cmd, **kwargs):
        shutil.rmtree(root)
        return async_compile_mod.subprocess.CompletedProcess(cmd, 0, "", "")

    with patch.object(async_compile_mod, "logger") as logger:
        _, error = _run_with_pass_timing(bundle_dir, {}, _pass_timing(root), run)
    assert error is None
    logger.warning.assert_called_once()
    assert "run span not saved" in logger.warning.call_args.args[0]


def test_dbo_opt_supports_pass_trace_probe():
    """Read from --help once per binary. An option that is absent, or a probe
    that fails, counts as no and says which, once, since only the spans are then
    recorded; no dbo-opt on PATH counts as no without a word, since the compile
    reports that itself."""
    probe = async_compile_mod._dbo_opt_supports_pass_trace
    help_with = MagicMock(stdout="  --dbo-pass-trace-to=<filename> - Record ...\n")
    help_without = MagicMock(stdout="  --export-dir=<string> - Export ...\n")
    probe.cache_clear()
    try:
        with (
            patch.object(async_compile_mod, "logger") as logger,
            patch.object(
                async_compile_mod.subprocess, "run", return_value=help_with
            ) as run,
        ):
            assert probe("/new/dbo-opt") is True
            assert probe("/new/dbo-opt") is True
            assert run.call_count == 1  # cached
            assert run.call_args.args[0] == ["/new/dbo-opt", "--help"]
        logger.warning.assert_not_called()
        for result, said in (
            (help_without, "has no --dbo-pass-trace-to"),
            (OSError("no such file"), "could not run /old/dbo-opt --help"),
        ):
            with (
                patch.object(async_compile_mod, "logger") as logger,
                patch.object(
                    async_compile_mod.subprocess,
                    "run",
                    **(
                        {"side_effect": result}
                        if isinstance(result, Exception)
                        else {"return_value": result}
                    ),
                ),
            ):
                assert probe("/old/dbo-opt") is False
                assert probe("/old/dbo-opt") is False
            logger.warning.assert_called_once()
            message = (
                logger.warning.call_args.args[0] % logger.warning.call_args.args[1:]
            )
            assert said in message and "no pass trace" in message
            probe.cache_clear()
        with (
            patch.object(async_compile_mod, "logger") as logger,
            patch.object(async_compile_mod.subprocess, "run") as run,
        ):
            assert probe(None) is False
        run.assert_not_called()
        logger.warning.assert_not_called()
    finally:
        probe.cache_clear()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("threads", [1, 2])
def test_backend_pass_timing_is_resolved_in_the_parent(tmp_path, enabled, threads):
    """The parent resolves the record root and probes dbo-opt, and passes both
    down, inline or to a pool worker."""
    pool = _RecordingPool()
    compiler = async_compile_mod.SpyreAsyncCompile()
    with (
        torch._inductor.config.patch({"compile_threads": threads}),
        spyre_config.patch(backend_pass_timing=enabled),
        patch.object(async_compile_mod.shutil, "which", return_value="/bin/dbo-opt"),
        patch.object(
            async_compile_mod, "_dbo_opt_supports_pass_trace", return_value=True
        ) as probe,
        patch.object(async_compile_mod._dbo_opt_trace, "install") as install,
        patch.object(compiler, "wait_pool_ready"),
        patch.object(compiler, "use_process_pool", return_value=True),
        patch.object(compiler, "process_pool", return_value=pool),
        patch.object(async_compile_mod, "_run_backend_compiler") as compile_backend,
    ):
        compiler._submit_backend_compile(
            "sdsc_0",
            "/tmp/kernel",
            backend_loop_unroll=True,
            ktir_device_mlir="",
            timeout=60.0,
        )
    args = pool.calls[-1][1] if threads > 1 else compile_backend.call_args.args
    if enabled:
        assert args[6] == _pass_timing(tmp_path / "records", True)
        probe.assert_called_once_with("/bin/dbo-opt")
        # Exported profiler traces get the runs, from where they are recorded.
        install.assert_called_once_with(async_compile_mod._trace_records)
    else:
        assert args[6] is None
        probe.assert_not_called()
        install.assert_not_called()


def test_trace_records_follow_the_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("RANK", "3")
    with spyre_config.patch(backend_pass_timing=False):
        assert async_compile_mod._trace_records() is None
    with spyre_config.patch(backend_pass_timing=True):
        assert async_compile_mod._trace_records() == (str(tmp_path / "records"), "3")


def test_records_root_is_this_process_and_outlives_a_fresh_cache(tmp_path, monkeypatch):
    """The records root is chosen once per process, under the temp dir and named
    after the process, not under the Inductor cache dir: a compile run under a
    fresh cache dir (as TORCHINDUCTOR_FORCE_DISABLE_CACHES makes every compile)
    records where the export outside it reads, and a fresh_cache that deletes its
    dir deletes no record."""
    from torch._inductor.utils import fresh_cache

    monkeypatch.setattr(async_compile_mod, "_pass_timing_root", None)
    monkeypatch.setattr(async_compile_mod.tempfile, "tempdir", str(tmp_path))
    (tmp_path / "kept").mkdir()
    (tmp_path / "deleted").mkdir()
    with (
        spyre_config.patch(backend_pass_timing=True),
        patch.object(
            async_compile_mod, "_dbo_opt_supports_pass_trace", return_value=True
        ),
    ):
        with fresh_cache(dir=str(tmp_path / "kept"), delete=False):
            first = async_compile_mod._backend_pass_timing()
        with fresh_cache(dir=str(tmp_path / "deleted")):
            second = async_compile_mod._backend_pass_timing()
        exported, _ = async_compile_mod._trace_records()
    assert first.root == second.root == exported
    root = Path(exported)
    assert root.parent == tmp_path / f"spyre-pass-timing-{os.getuid()}"
    assert root.name.startswith(f"{os.getpid()}-")
    # Both this user's alone.
    assert (root.parent.stat().st_mode & 0o777) == 0o700
    assert (root.stat().st_mode & 0o777) == 0o700


def _fresh_root(monkeypatch, tmp_path):
    monkeypatch.setattr(async_compile_mod, "_pass_timing_root", None)
    monkeypatch.setattr(async_compile_mod.tempfile, "tempdir", str(tmp_path))
    return tmp_path / f"spyre-pass-timing-{os.getuid()}"


def test_records_root_closes_this_users_open_dir(tmp_path, monkeypatch):
    """A spyre-pass-timing-<uid> this user left open to others is closed."""
    shared = _fresh_root(monkeypatch, tmp_path)
    shared.mkdir()
    shared.chmod(0o755)
    root = Path(async_compile_mod._pass_timing_records_root())
    assert root.parent == shared
    assert (shared.stat().st_mode & 0o777) == 0o700


@pytest.mark.parametrize("planted", ["symlink", "file"])
def test_records_root_not_followed_into_a_planted_path(tmp_path, monkeypatch, planted):
    """A spyre-pass-timing-<uid> that is not a dir of this user's (here a symlink
    to elsewhere, or a file; another user's dir is refused the same way) is not
    used: the runs go to a fresh mkdtemp dir, with a warning."""
    shared = _fresh_root(monkeypatch, tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    if planted == "symlink":
        shared.symlink_to(elsewhere)
    else:
        shared.write_text("")
    with patch.object(async_compile_mod, "logger") as logger:
        root = Path(async_compile_mod._pass_timing_records_root())
    assert root.parent == tmp_path
    assert root.name.startswith(f"spyre-pass-timing-{os.getpid()}-")
    assert (root.stat().st_mode & 0o777) == 0o700
    assert list(elsewhere.iterdir()) == []
    logger.warning.assert_called_once()
    assert "recording the runs in" in logger.warning.call_args.args[0]


def test_forked_child_records_apart(tmp_path, monkeypatch):
    """A child forked after the parent chose its records root chooses its own, so
    neither one's export gets the other's runs."""
    _fresh_root(monkeypatch, tmp_path)
    parent_root = async_compile_mod._pass_timing_records_root()
    read_end, write_end = os.pipe()
    pid = os.fork()
    if pid == 0:  # the child: report its root and leave at once
        try:
            os.write(write_end, async_compile_mod._pass_timing_records_root().encode())
        finally:
            os._exit(0)
    os.close(write_end)
    child_root = os.read(read_end, 4096).decode()
    os.close(read_end)
    os.waitpid(pid, 0)
    assert child_root and child_root != parent_root
    assert Path(child_root).name.startswith(f"{pid}-")
    assert async_compile_mod._pass_timing_records_root() == parent_root


def test_dbo_opt_probed_once_when_first_compiles_race():
    """Threads whose first compiles ask at the same time run dbo-opt --help once."""
    probe = async_compile_mod._dbo_opt_supports_pass_trace
    probe.cache_clear()

    def slow_help(cmd, **kwargs):
        time.sleep(0.05)
        return MagicMock(stdout="  --dbo-pass-trace-to=<filename> - Record ...\n")

    start = threading.Barrier(8)
    results = []

    def first_compile():
        start.wait()
        results.append(async_compile_mod._backend_pass_timing())

    try:
        with (
            # A plain object: what config.patch sets is not seen by other threads.
            patch.object(
                async_compile_mod,
                "_spyre_config",
                SimpleNamespace(backend_pass_timing=True),
            ),
            patch.object(
                async_compile_mod.shutil, "which", return_value="/bin/dbo-opt"
            ),
            patch.object(
                async_compile_mod.subprocess, "run", side_effect=slow_help
            ) as run,
        ):
            threads = [threading.Thread(target=first_compile) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        assert run.call_count == 1
        assert len(results) == 8 and all(r.trace for r in results)
    finally:
        probe.cache_clear()


def test_a_kernel_cache_hit_installs_the_trace_hook():
    """A process whose kernels all come from the Spyre kernel cache runs no
    backend compile, but its exports are still hooked, so that an export with no
    run says where runs are recorded."""
    compiler = async_compile_mod.SpyreAsyncCompile()
    with (
        spyre_config.patch({"spyre_kernel_cache": True, "backend_pass_timing": True}),
        patch.object(async_compile_mod, "compute_specs_hash", return_value="k" * 64),
        patch.object(
            async_compile_mod, "get_cached_kernel_dir", return_value="/cache/key"
        ),
        patch.object(async_compile_mod, "find_unimplemented", return_value=None),
        patch.object(
            async_compile_mod, "build_kernel_provenance_descriptor", return_value=None
        ),
        patch.object(async_compile_mod, "SpyreSDSCKernelRunner"),
        patch.object(async_compile_mod, "save_symbol_kinds"),
        patch.object(async_compile_mod, "load_symbol_kinds"),
        patch.object(async_compile_mod, "_run_backend_compiler") as compile_backend,
        patch.object(async_compile_mod._dbo_opt_trace, "install") as install,
    ):
        compiler.sdsc("sdsc_0", [])
    compile_backend.assert_not_called()
    install.assert_called_once_with(async_compile_mod._trace_records)


@pytest.mark.parametrize("unroll", [False, True])
def test_single_worker_compiles_inline_without_starting_pool(unroll):
    compiler = async_compile_mod.SpyreAsyncCompile()

    with (
        torch._inductor.config.patch({"compile_threads": 1}),
        spyre_config.patch(
            backend_loop_unroll=unroll,
            backend_compile_timeout_seconds=123.0,
            ktir_device_mlir="/parent/device.mlir",
            backend_pass_timing=False,
        ),
        patch.object(compiler, "wait_pool_ready") as wait_ready,
        patch.object(compiler, "process_pool") as pool,
        patch.object(async_compile_mod, "_run_backend_compiler") as compile_backend,
    ):
        task = compiler._submit_backend_compile(
            "sdsc_0",
            "/tmp/kernel",
            backend_loop_unroll=spyre_config.backend_loop_unroll,
            ktir_device_mlir=spyre_config.ktir_device_mlir,
            timeout=async_compile_mod._backend_compile_timeout(),
        )

    assert task is None
    wait_ready.assert_not_called()
    pool.assert_not_called()
    compile_backend.assert_called_once_with(
        "sdsc_0",
        "/tmp/kernel",
        dict(os.environ),
        unroll,
        "/parent/device.mlir",
        123.0,
        None,
    )


def test_backend_settings_are_forwarded_to_pool_workers():
    """The pool gets resolved settings, not its own config module's values."""
    pool = _RecordingPool()
    compiler = async_compile_mod.SpyreAsyncCompile()

    for configured, expected in ((900.0, 900.0), (0.0, None)):
        with (
            torch._inductor.config.patch({"compile_threads": 2}),
            spyre_config.patch(
                {
                    "backend_compile_timeout_seconds": configured,
                    "backend_loop_unroll": False,
                }
            ),
            patch.object(compiler, "wait_pool_ready"),
            patch.object(compiler, "use_process_pool", return_value=True),
            patch.object(compiler, "process_pool", return_value=pool),
        ):
            compiler._submit_backend_compile(
                "sdsc_0",
                "/tmp/kernel",
                backend_loop_unroll=spyre_config.backend_loop_unroll,
                ktir_device_mlir="/parent/device.mlir",
                timeout=async_compile_mod._backend_compile_timeout(),
            )

        fn, args = pool.calls[-1]
        assert fn is async_compile_mod._run_backend_compiler
        assert args[3] is False
        assert args[4] == "/parent/device.mlir"
        assert args[5] == expected


def test_sdsc_submits_all_backend_jobs_before_wait():
    pool = _RecordingPool()
    compiler = async_compile_mod.SpyreAsyncCompile()
    events = []
    provenance = object()

    def generate_bundle(name, output_dir, specs, pool_size=0):
        events.append(("bundle", name))
        return []

    real_submit = pool.submit

    def submit(fn, *args):
        events.append(("submit", args[0]))
        return real_submit(fn, *args)

    fake_uuid = MagicMock()
    fake_uuid.hex = FIXED_UUID_HEX

    with (
        torch._inductor.config.patch({"compile_threads": 2}),
        spyre_config.patch({"spyre_kernel_cache": False}),
        patch.object(compiler, "wait_pool_ready"),
        patch.object(compiler, "use_process_pool", return_value=True),
        patch.object(compiler, "process_pool", return_value=pool),
        patch.object(pool, "submit", side_effect=submit),
        patch.object(
            async_compile_mod,
            "get_output_dir",
            side_effect=["/tmp/k0", "/tmp/k1"],
        ),
        patch.object(async_compile_mod, "generate_bundle", side_effect=generate_bundle),
        patch.object(async_compile_mod, "find_unimplemented", return_value=None),
        patch.object(
            async_compile_mod,
            "build_kernel_provenance_descriptor",
            return_value=provenance,
        ),
        patch.object(
            async_compile_mod, "SpyreSDSCKernelRunner", side_effect=_runner
        ) as runner_type,
        patch("torch_spyre.execution.async_compile.uuid.uuid4", return_value=fake_uuid),
    ):
        scope = {
            "kernel0": compiler.sdsc("sdsc_0", []),
            "kernel1": compiler.sdsc("sdsc_1", []),
        }

        assert all(isinstance(value, CodeCacheFuture) for value in scope.values())
        assert events == [
            ("bundle", "sdsc_0"),
            ("submit", "sdsc_0"),
            ("bundle", "sdsc_1"),
            ("submit", "sdsc_1"),
        ]
        runner_type.assert_not_called()

        for future in pool.futures:
            future.set_result("compiled")
        compiler.wait(scope)

    assert scope == {
        "kernel0": ("sdsc_0", "/tmp/k0", provenance, [], FIXED_UUID_HEX[:8]),
        "kernel1": ("sdsc_1", "/tmp/k1", provenance, [], FIXED_UUID_HEX[:8]),
    }


def test_async_cache_commit_is_deferred_until_wait():
    pool = _RecordingPool()
    compiler = async_compile_mod.SpyreAsyncCompile()
    fake_symbol_kinds = [SymbolKind.kernel(0), SymbolKind.kernel(1)]

    def generate_bundle(*args, **kwargs):
        # Changing config after hashing must not change the submitted setting.
        spyre_config.backend_loop_unroll = True
        spyre_config.ktir_device_mlir = "/changed/device.mlir"
        spyre_config.backend_compile_timeout_seconds = 1.0
        return fake_symbol_kinds

    with (
        torch._inductor.config.patch({"compile_threads": 2}),
        spyre_config.patch(
            {
                "spyre_kernel_cache": True,
                "backend_loop_unroll": False,
                "ktir_device_mlir": "/parent/device.mlir",
                "backend_compile_timeout_seconds": 123.0,
                "backend_pass_timing": False,
            }
        ),
        patch.object(compiler, "wait_pool_ready"),
        patch.object(compiler, "use_process_pool", return_value=True),
        patch.object(compiler, "process_pool", return_value=pool),
        patch.object(
            async_compile_mod, "compute_specs_hash", return_value="key"
        ) as hash_specs,
        patch.object(async_compile_mod, "get_cached_kernel_dir", return_value=None),
        patch.object(
            async_compile_mod, "allocate_compile_dir", return_value="/tmp/key.tmp"
        ),
        patch.object(
            async_compile_mod, "commit_compile_dir", return_value="/cache/key"
        ) as commit,
        patch.object(async_compile_mod, "generate_bundle", side_effect=generate_bundle),
        patch.object(async_compile_mod, "save_symbol_kinds"),
        patch.object(async_compile_mod, "find_unimplemented", return_value=None),
        patch.object(
            async_compile_mod, "build_kernel_provenance_descriptor", return_value=None
        ),
        patch.object(async_compile_mod, "SpyreSDSCKernelRunner", side_effect=_runner),
    ):
        scope = {"kernel": compiler.sdsc("sdsc_0", [])}
        assert hash_specs.call_args.kwargs["backend_loop_unroll"] is False
        assert hash_specs.call_args.kwargs["ktir_device_mlir"] == (
            "/parent/device.mlir"
        )
        assert pool.calls[0][1][3:] == (
            False,
            "/parent/device.mlir",
            123.0,
            None,
        )
        commit.assert_not_called()

        pool.futures[0].set_result("compiled")
        compiler.wait(scope)

    commit.assert_called_once_with("/tmp/key.tmp", "key")
    assert scope["kernel"] == ("sdsc_0", "/cache/key", None, fake_symbol_kinds, "key")


def test_cache_hit_reloads_symbol_kinds_from_miss(tmp_path: Path):
    compiler = async_compile_mod.SpyreAsyncCompile()
    compile_dir = str(tmp_path / "key.tmp")
    Path(compile_dir).mkdir()
    fake_symbol_kinds = [SymbolKind.kernel(0), SymbolKind.kernel(2)]

    with (
        torch._inductor.config.patch({"compile_threads": 1}),
        spyre_config.patch({"spyre_kernel_cache": True}),
        patch.object(async_compile_mod, "compute_specs_hash", return_value="key"),
        patch.object(
            async_compile_mod,
            "get_cached_kernel_dir",
            side_effect=[None, compile_dir],
        ),
        patch.object(
            async_compile_mod, "allocate_compile_dir", return_value=compile_dir
        ),
        patch.object(async_compile_mod, "commit_compile_dir", return_value=compile_dir),
        patch.object(
            async_compile_mod, "generate_bundle", return_value=fake_symbol_kinds
        ) as generate_bundle,
        patch.object(async_compile_mod, "save_symbol_kinds"),
        patch.object(
            async_compile_mod,
            "load_symbol_kinds",
            return_value=fake_symbol_kinds,
        ),
        patch.object(async_compile_mod, "_run_backend_compiler"),
        patch.object(async_compile_mod, "find_unimplemented", return_value=None),
        patch.object(
            async_compile_mod, "build_kernel_provenance_descriptor", return_value=None
        ),
        patch.object(async_compile_mod, "SpyreSDSCKernelRunner", side_effect=_runner),
    ):
        miss_runner = compiler.sdsc("sdsc_0", [])
        hit_runner = compiler.sdsc("sdsc_0", [])

    generate_bundle.assert_called_once()
    assert miss_runner[3] == fake_symbol_kinds
    assert hit_runner[3] == fake_symbol_kinds


def test_async_compile_failure_moves_cache_entry_at_wait():
    pool = _RecordingPool()
    compiler = async_compile_mod.SpyreAsyncCompile()

    with (
        torch._inductor.config.patch({"compile_threads": 2}),
        spyre_config.patch({"spyre_kernel_cache": True}),
        patch.object(compiler, "wait_pool_ready"),
        patch.object(compiler, "use_process_pool", return_value=True),
        patch.object(compiler, "process_pool", return_value=pool),
        patch.object(async_compile_mod, "compute_specs_hash", return_value="key"),
        patch.object(async_compile_mod, "get_cached_kernel_dir", return_value=None),
        patch.object(
            async_compile_mod, "allocate_compile_dir", return_value="/tmp/key.tmp"
        ),
        patch.object(async_compile_mod, "generate_bundle", return_value=[]),
        patch.object(async_compile_mod, "save_symbol_kinds"),
        patch.object(async_compile_mod, "find_unimplemented", return_value=None),
        patch.object(
            async_compile_mod, "build_kernel_provenance_descriptor", return_value=None
        ),
        patch.object(async_compile_mod, "_move_to_failed_dir") as move_failed,
    ):
        scope = {"kernel": compiler.sdsc("sdsc_0", [])}
        pool.futures[0].set_exception(RuntimeError("backend compile failed"))

        with pytest.raises(RuntimeError, match="backend compile failed"):
            compiler.wait(scope)

    move_failed.assert_called_once_with("/tmp/key.tmp")


def test_wait_drains_remaining_spyre_futures_after_failure():
    pool = _RecordingPool()
    compiler = async_compile_mod.SpyreAsyncCompile()
    fake_symbol_kinds = [SymbolKind.kernel(0), SymbolKind.kernel(1)]

    with (
        torch._inductor.config.patch({"compile_threads": 2}),
        spyre_config.patch({"spyre_kernel_cache": True}),
        patch.object(compiler, "wait_pool_ready"),
        patch.object(compiler, "use_process_pool", return_value=True),
        patch.object(compiler, "process_pool", return_value=pool),
        patch.object(
            async_compile_mod,
            "compute_specs_hash",
            side_effect=["key0", "key1", "key2"],
        ),
        patch.object(async_compile_mod, "get_cached_kernel_dir", return_value=None),
        patch.object(
            async_compile_mod,
            "allocate_compile_dir",
            side_effect=["/tmp/key0.tmp", "/tmp/key1.tmp", "/tmp/key2.tmp"],
        ),
        patch.object(
            async_compile_mod, "commit_compile_dir", return_value="/cache/key1"
        ) as commit,
        patch.object(
            async_compile_mod, "generate_bundle", return_value=fake_symbol_kinds
        ),
        patch.object(async_compile_mod, "save_symbol_kinds"),
        patch.object(async_compile_mod, "find_unimplemented", return_value=None),
        patch.object(
            async_compile_mod, "build_kernel_provenance_descriptor", return_value=None
        ),
        patch.object(async_compile_mod, "SpyreSDSCKernelRunner", side_effect=_runner),
        patch.object(async_compile_mod, "_move_to_failed_dir") as move_failed,
    ):
        scope = {
            f"kernel{index}": compiler.sdsc(f"sdsc_{index}", []) for index in range(3)
        }
        pool.futures[0].set_exception(RuntimeError("first backend failure"))
        pool.futures[1].set_result("compiled")
        pool.futures[2].set_exception(RuntimeError("later backend failure"))

        with pytest.raises(RuntimeError, match="first backend failure"):
            compiler.wait(scope)

        commit.assert_called_once_with("/tmp/key1.tmp", "key1")
        assert scope["kernel1"].result() == (
            "sdsc_1",
            "/cache/key1",
            None,
            fake_symbol_kinds,
            "key1",
        )
        assert [call.args[0] for call in move_failed.call_args_list] == [
            "/tmp/key0.tmp",
            "/tmp/key2.tmp",
        ]


def test_compile_to_dir_allows_loop_dimension_symbols(tmp_path: Path):
    """A loop bound passes _compile_to_dir and comes back unchanged.

    A loop bound never enters an SDSC: the loop is explicit, the body is a
    static tile, and the runtime reads the value from the launch tensor's shape.
    """
    fake_symbol_kinds = [
        SymbolKind.loop_dimension(
            granularity=64, max_value=512, pytorch_sym="s0", arg_index=0, dim_index=0
        ),
        SymbolKind.kernel(0),
    ]

    with patch.object(
        async_compile_mod, "generate_bundle", return_value=fake_symbol_kinds
    ):
        # Returns the kinds it was given rather than raising. Anything beyond
        # that is the backend compiler's job, which this helper does not reach.
        got = async_compile_mod._compile_to_dir("test_kernel", str(tmp_path), [], 0)

    assert got == fake_symbol_kinds


def test_real_subprocess_pool_runs_backend_jobs_concurrently(tmp_path: Path):
    """Two backend compiles must overlap, not run serially in the parent.

    Each fake compiler touches a marker named for its own compile dir, then
    blocks until it can see two markers.  That is a mutual deadlock unless both
    processes are running at once: a serialized pool leaves the first job waiting
    for a marker the second cannot yet write, and it exits non-zero at the
    deadline.  Both finish only if the pool really ran them concurrently."""
    bin_dir = tmp_path / "bin"
    marker_dir = tmp_path / "markers"
    compile_dirs = [tmp_path / "kernel0", tmp_path / "kernel1"]
    bin_dir.mkdir()
    marker_dir.mkdir()
    for compile_dir in compile_dirs:
        compile_dir.mkdir()

    fake_compiler = bin_dir / "dbo-opt"
    fake_compiler.write_text(
        "#!/usr/bin/env python3\n"
        "import os\n"
        "from pathlib import Path\n"
        "import sys\n"
        "import time\n"
        "marker_dir = Path(os.environ['FAKE_BACKEND_COMPILER_MARKER_DIR'])\n"
        # Read the compile dir off --export-dir rather than a positional index:
        # the argv layout depends on whether --device is passed.
        "export_dir = next(\n"
        "    a.split('=', 1)[1] for a in sys.argv[1:]\n"
        "    if a.startswith('--export-dir=')\n"
        ")\n"
        "(marker_dir / Path(export_dir).name).write_text('\\n'.join(sys.argv[1:]))\n"
        # The caller treats a missing spyrecode.json as a failure even on exit 0.
        "code_dir = Path(export_dir) / 'spyreCodeDir'\n"
        "code_dir.mkdir(parents=True, exist_ok=True)\n"
        "(code_dir / 'spyrecode.json').write_text('{}')\n"
        "deadline = time.monotonic() + 10\n"
        "while len(list(marker_dir.iterdir())) < 2:\n"
        "    if time.monotonic() >= deadline:\n"
        "        raise SystemExit('backend compile jobs did not overlap')\n"
        "    time.sleep(0.05)\n"
    )
    fake_compiler.chmod(0o755)

    shutdown_compile_workers()
    try:
        with (
            torch._inductor.config.patch(
                {"compile_threads": 2, "worker_start_method": "subprocess"}
            ),
            patch.dict(
                os.environ,
                {
                    "PATH": f"{bin_dir}:{os.environ['PATH']}",
                    "FAKE_BACKEND_COMPILER_MARKER_DIR": str(marker_dir),
                },
            ),
        ):
            compiler = async_compile_mod.SpyreAsyncCompile()
            tasks = []
            for index, compile_dir in enumerate(compile_dirs):
                with spyre_config.patch(backend_loop_unroll=bool(index)):
                    tasks.append(
                        compiler._submit_backend_compile(
                            f"sdsc_{index}",
                            str(compile_dir),
                            backend_loop_unroll=spyre_config.backend_loop_unroll,
                            ktir_device_mlir=spyre_config.ktir_device_mlir,
                            timeout=async_compile_mod._backend_compile_timeout(),
                        )
                    )
            assert all(task is not None for task in tasks)
            for task in tasks:
                assert task is not None
                task.result(timeout=30)
    finally:
        shutdown_compile_workers()

    assert {path.name for path in marker_dir.iterdir()} == {"kernel0", "kernel1"}

    for index in range(2):
        args = (marker_dir / f"kernel{index}").read_text().splitlines()
        assert f"--enable-loop-unroll={index}" in args


def test_cache_hit_runner_gets_16char_prefix():
    """On a cache hit, SpyreSDSCKernelRunner is returned immediately from sdsc()
    (no future, no pool interaction) with sdsc_bundle_dir_prefix=cache_key[:16].
    """
    cache_key = "f4e9c2a1d3b7e6c2a9f1b4e8d2c5a7f3b1d9e4c8a6f2b5d0e3c7a9f1b8d4e2c6"
    compiler = async_compile_mod.SpyreAsyncCompile()
    runners_created = []

    def record_runner(
        name,
        code_dir,
        kernel_provenance=None,
        symbol_kinds=None,
        sdsc_bundle_dir_prefix=None,
    ):
        runners_created.append(sdsc_bundle_dir_prefix)
        return (name, code_dir, kernel_provenance, symbol_kinds, sdsc_bundle_dir_prefix)

    with (
        spyre_config.patch({"spyre_kernel_cache": True}),
        patch.object(async_compile_mod, "compute_specs_hash", return_value=cache_key),
        patch.object(
            async_compile_mod, "get_cached_kernel_dir", return_value="/cache/key"
        ),
        patch.object(async_compile_mod, "find_unimplemented", return_value=None),
        patch.object(
            async_compile_mod, "build_kernel_provenance_descriptor", return_value=None
        ),
        patch.object(
            async_compile_mod, "SpyreSDSCKernelRunner", side_effect=record_runner
        ),
        patch.object(async_compile_mod, "save_symbol_kinds"),
        patch.object(async_compile_mod, "load_symbol_kinds"),
    ):
        scope = {"kernel": compiler.sdsc("sdsc_0", [])}

        # Cache hit: Runner created immediately inside sdsc(), no wait() needed.
        # Prefix must be the first 16 characters of the cache key.
        assert runners_created == [cache_key[:16]]
        assert scope["kernel"][4] == cache_key[:16]


def test_cache_miss_async_runner_gets_16char_prefix():
    """_SpyreCompileFuture resolves with sdsc_bundle_dir_prefix=cache_key[:16]
    on a cache miss (caching enabled, async DBO pool in use).
    """
    cache_key = "f4e9c2a1d3b7e6c2a9f1b4e8d2c5a7f3b1d9e4c8a6f2b5d0e3c7a9f1b8d4e2c6"
    pool = _RecordingPool()
    compiler = async_compile_mod.SpyreAsyncCompile()
    runners_created = []

    def record_runner(
        name,
        code_dir,
        kernel_provenance=None,
        symbol_kinds=None,
        sdsc_bundle_dir_prefix=None,
    ):
        runners_created.append(sdsc_bundle_dir_prefix)
        return (name, code_dir, kernel_provenance, symbol_kinds, sdsc_bundle_dir_prefix)

    with (
        torch._inductor.config.patch({"compile_threads": 2}),
        spyre_config.patch({"spyre_kernel_cache": True}),
        patch.object(compiler, "wait_pool_ready"),
        patch.object(compiler, "use_process_pool", return_value=True),
        patch.object(compiler, "process_pool", return_value=pool),
        patch.object(async_compile_mod, "compute_specs_hash", return_value=cache_key),
        patch.object(async_compile_mod, "get_cached_kernel_dir", return_value=None),
        patch.object(
            async_compile_mod, "allocate_compile_dir", return_value="/tmp/key.tmp"
        ),
        patch.object(
            async_compile_mod, "commit_compile_dir", return_value="/cache/key"
        ),
        patch.object(async_compile_mod, "generate_bundle"),
        patch.object(async_compile_mod, "save_symbol_kinds"),
        patch.object(async_compile_mod, "load_symbol_kinds"),
        patch.object(async_compile_mod, "find_unimplemented", return_value=None),
        patch.object(
            async_compile_mod, "build_kernel_provenance_descriptor", return_value=None
        ),
        patch.object(
            async_compile_mod, "SpyreSDSCKernelRunner", side_effect=record_runner
        ),
    ):
        scope = {"kernel": compiler.sdsc("sdsc_0", [])}

        # Before wait(): Future not yet resolved, runner not yet created.
        assert not runners_created

        pool.futures[0].set_result("compiled")
        compiler.wait(scope)

    # After wait(): Prefix must be the first 16 characters of the cache key.
    assert runners_created == [cache_key[:16]]
    assert scope["kernel"][4] == cache_key[:16]


def test_cache_miss_sync_runner_gets_16char_prefix():
    """On a cache miss with caching enabled and sync DBO, SpyreSDSCKernelRunner
    is created immediately (no future) with sdsc_bundle_dir_prefix=cache_key[:16].
    """
    cache_key = "f4e9c2a1d3b7e6c2a9f1b4e8d2c5a7f3b1d9e4c8a6f2b5d0e3c7a9f1b8d4e2c6"
    compiler = async_compile_mod.SpyreAsyncCompile()
    runners_created = []

    def record_runner(
        name,
        code_dir,
        kernel_provenance=None,
        symbol_kinds=None,
        sdsc_bundle_dir_prefix=None,
    ):
        runners_created.append(sdsc_bundle_dir_prefix)
        return (name, code_dir, kernel_provenance, symbol_kinds, sdsc_bundle_dir_prefix)

    with (
        torch._inductor.config.patch({"compile_threads": 1}),
        spyre_config.patch({"spyre_kernel_cache": True}),
        patch.object(async_compile_mod, "compute_specs_hash", return_value=cache_key),
        patch.object(async_compile_mod, "get_cached_kernel_dir", return_value=None),
        patch.object(
            async_compile_mod, "allocate_compile_dir", return_value="/tmp/key.tmp"
        ),
        patch.object(
            async_compile_mod, "commit_compile_dir", return_value="/cache/key"
        ),
        patch.object(async_compile_mod, "generate_bundle"),
        patch.object(async_compile_mod, "save_symbol_kinds"),
        patch.object(async_compile_mod, "load_symbol_kinds"),
        patch.object(async_compile_mod, "find_unimplemented", return_value=None),
        patch.object(
            async_compile_mod, "build_kernel_provenance_descriptor", return_value=None
        ),
        patch.object(compiler, "_submit_backend_compile", return_value=None),
        patch.object(
            async_compile_mod, "SpyreSDSCKernelRunner", side_effect=record_runner
        ),
    ):
        scope = {"kernel": compiler.sdsc("sdsc_0", [])}

        # Sync path: Runner is created immediately, no wait() needed.
        # Prefix must be the first 16 characters of the cache key.
        assert runners_created == [cache_key[:16]]
        assert scope["kernel"][4] == cache_key[:16]


def test_cache_disabled_async_runner_gets_8char_uuid():
    """_SpyreCompileFuture resolves with sdsc_bundle_dir_prefix=uuid[:8] (caching disabled, async DBO)."""
    pool = _RecordingPool()
    compiler = async_compile_mod.SpyreAsyncCompile()
    runners_created = []

    fake_uuid = MagicMock()
    fake_uuid.hex = FIXED_UUID_HEX

    def record_runner(
        name,
        code_dir,
        kernel_provenance=None,
        symbol_kinds=None,
        sdsc_bundle_dir_prefix=None,
    ):
        runners_created.append(sdsc_bundle_dir_prefix)
        return (name, code_dir, kernel_provenance, symbol_kinds, sdsc_bundle_dir_prefix)

    with (
        torch._inductor.config.patch({"compile_threads": 2}),
        spyre_config.patch({"spyre_kernel_cache": False}),
        patch.object(compiler, "wait_pool_ready"),
        patch.object(compiler, "use_process_pool", return_value=True),
        patch.object(compiler, "process_pool", return_value=pool),
        patch.object(async_compile_mod, "generate_bundle"),
        patch.object(async_compile_mod, "find_unimplemented", return_value=None),
        patch.object(
            async_compile_mod, "build_kernel_provenance_descriptor", return_value=None
        ),
        patch.object(
            async_compile_mod, "SpyreSDSCKernelRunner", side_effect=record_runner
        ),
        patch.object(async_compile_mod.uuid, "uuid4", return_value=fake_uuid),
    ):
        scope = {"kernel": compiler.sdsc("sdsc_0", [])}

        # Before wait(): Future not yet resolved, runner not yet created.
        assert not runners_created

        pool.futures[0].set_result("compiled")
        compiler.wait(scope)

    # After wait(): Prefix must be the first 8 hex characters of the UUID.
    expected_prefix = FIXED_UUID_HEX[:8]
    assert runners_created == [expected_prefix]
    assert scope["kernel"][4] == expected_prefix


def test_cache_disabled_sync_runner_gets_8char_uuid():
    """With caching disabled and sync DBO, SpyreSDSCKernelRunner
    is created immediately (no future) with sdsc_bundle_dir_prefix=uuid[:8].
    """
    compiler = async_compile_mod.SpyreAsyncCompile()
    runners_created = []

    fake_uuid = MagicMock()
    fake_uuid.hex = FIXED_UUID_HEX

    def record_runner(
        name,
        code_dir,
        kernel_provenance=None,
        symbol_kinds=None,
        sdsc_bundle_dir_prefix=None,
    ):
        runners_created.append(sdsc_bundle_dir_prefix)
        return (name, code_dir, kernel_provenance, symbol_kinds, sdsc_bundle_dir_prefix)

    with (
        torch._inductor.config.patch({"compile_threads": 1}),
        spyre_config.patch({"spyre_kernel_cache": False}),
        patch.object(async_compile_mod, "generate_bundle"),
        patch.object(async_compile_mod, "find_unimplemented", return_value=None),
        patch.object(
            async_compile_mod, "build_kernel_provenance_descriptor", return_value=None
        ),
        patch.object(compiler, "_submit_backend_compile", return_value=None),
        patch.object(
            async_compile_mod, "SpyreSDSCKernelRunner", side_effect=record_runner
        ),
        patch.object(async_compile_mod.uuid, "uuid4", return_value=fake_uuid),
    ):
        scope = {"kernel": compiler.sdsc("sdsc_0", [])}

        # Sync path: Runner is created immediately, no wait() needed.
        # Prefix must be the first 8 hex characters of the UUID.
        expected_prefix = FIXED_UUID_HEX[:8]
        assert runners_created == [expected_prefix]
        assert scope["kernel"][4] == expected_prefix
