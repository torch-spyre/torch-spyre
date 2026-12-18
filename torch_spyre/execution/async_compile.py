# Copyright 2025-2026 The Torch-Spyre Authors.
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

import contextlib
import functools
import json
import os
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Sequence
from concurrent.futures import Future, TimeoutError as FuturesTimeoutError
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import torch
from torch._inductor.async_compile import AsyncCompile, get_compile_threads
from torch._inductor.codecache import CodeCacheFuture
from torch._inductor.compile_worker.subproc_pool import SubprocException
from torch._inductor.runtime.runtime_utils import cache_dir
from torch_spyre._inductor import config as _spyre_config
from torch_spyre._inductor import timing_recorder
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.op_spec import (
    LoopSpec,
    OpSpec,
    UnimplementedOp,
    find_unimplemented,
)
from torch_spyre._inductor.kernel_cost import record_kernel_cost
from torch_spyre._inductor.kernel_provenance import (
    build_kernel_provenance_descriptor,
)
from torch_spyre._inductor.codegen.bundle import generate_bundle
from torch_spyre.profiler import _dbo_opt_trace
from torch_spyre.profiler._ffdc import CATEGORY_COMPILE_BACKEND, try_collect
from .kernel_runner import (
    SpyreFrontendOnlyRunner,
    SpyreSDSCKernelRunner,
    SpyreUnimplementedRunner,
)
from .kernel_cache import (
    PrecomputedKernelKeyMismatch,
    allocate_compile_dir,
    commit_compile_dir,
    compute_specs_hash,
    get_cached_kernel_dir,
    get_kernel_registry,
    load_symbol_kinds,
    log_stale_key_counts,
    lookup_stale_precomputed_key,
    record_kernel_name,
    register_precomputed_key,
    resolve_precomputed_key,
    save_symbol_kinds,
    _move_to_failed_dir,
)

if TYPE_CHECKING:
    from torch_spyre._inductor.codegen.compute_ops import SymbolKind
    from torch_spyre._inductor.kernel_provenance import KernelProvenanceDescriptor

logger = get_inductor_logger("sdsc_compile")


def _backend_compile_timeout() -> float | None:
    """The dbo-opt timeout for ``subprocess.run``: None when the knob is <= 0.

    See ``backend_compile_timeout_seconds`` in ``_inductor/config``.
    """
    timeout = _spyre_config.backend_compile_timeout_seconds
    return timeout if timeout > 0 else None


def _timeout_message(timeout: float | None) -> str:
    return (
        f"dbo-opt timed out after {timeout}s; raise "
        "SPYRE_BACKEND_COMPILE_TIMEOUT_SECONDS (config "
        "backend_compile_timeout_seconds, <= 0 disables) if this kernel "
        "legitimately needs longer."
    )


def _check_ktir_device_prerequisites() -> None:
    """Raise unless the environment can compile emitted KTIR for the device.

    ``ktir_device_mlir`` is deliberately not a prerequisite: dbo-opt defaults
    ``--device`` on its own, so leaving it unset is a valid configuration.
    """
    missing = []

    if shutil.which("dbo-opt") is None:
        missing.append("put dbo-opt on PATH")

    if missing:
        raise RuntimeError(
            "OpSpec->KTIR: cannot compile for the device:\n"
            + "\n".join(f"  - {m}" for m in missing)
        )


# One event name for every backend invocation, whichever emitter selected it, so
# a frontend total stays a single subtraction as emitters come and go. The tool
# is in the event's meta. Defined in timing_recorder so a reader computing that
# subtraction has one name to match rather than a copy of this string.
_BACKEND_STAGE = timing_recorder.BACKEND_COMPILE_EVENT

# The frontend-only warning is per process, not per kernel: a large model emits
# hundreds of kernels and the record already names each skipped one.
_warned_frontend_only = False


def _skip_backend(kernel_name: str, output_dir: str, tool: str):
    """Frontend-only boundary: record the skip and hand back a raising stub.

    Shared by every emitter so the mode means one thing, and so a new backend
    cannot quietly bypass it -- the marker region times nothing, it only fixes
    where the boundary fell in the timeline.
    """
    global _warned_frontend_only
    if not _warned_frontend_only:
        logger.warning(
            "TORCH_SPYRE_FRONTEND_ONLY=1: skipping %s for every kernel; this "
            "process produces no runnable kernels. Skipped kernels are named in "
            "the timing record.",
            tool,
        )
        _warned_frontend_only = True
    with timing_recorder.stage(
        "stage:SpyreAsyncCompile:backend_skipped", kernel=kernel_name, tool=tool
    ):
        pass
    timing_recorder.append_run_meta("backend_skipped_kernels", kernel_name)
    return SpyreFrontendOnlyRunner(kernel_name, output_dir)


# Linux caps a single path component at NAME_MAX bytes (255 on ext4/xfs/tmpfs).
# Deeply fused kernels (e.g. Gemma-4 MoE decode) produce kernel names >250
# chars; left whole they overflow the per-kernel dir/file name and mkdtemp
# raises [Errno 36] ENAMETOOLONG. Truncate to a readable head: the uuid digest
# below and mkdtemp's random suffix already guarantee uniqueness, so the tail is
# only a human-readable aid.
_NAME_MAX = 255
# Budget leaves room for the longest wrapper around the name:
#   dir:  f"{digest(8)}_{name}_" + mkdtemp's 8 random chars  => name + 18
#   file: f"{name}.ktir"                                     => name + 5
# 18 is the larger fixed overhead; keep a safety margin.
_KERNEL_NAME_BUDGET = _NAME_MAX - 24


def _safe_kernel_name(kernel_name: str) -> str:
    """Truncate a kernel name so it fits a single NAME_MAX path component."""
    if len(kernel_name) <= _KERNEL_NAME_BUDGET:
        return kernel_name
    return kernel_name[:_KERNEL_NAME_BUDGET]


# Widths of the sdsc_bundle_dir_prefix passed to the runner and emitted as
# args.sdsc_bundle_dir_prefix in profiler traces.
#   cached path   — First 16 characters of the base32 SHA-256 cache key
#                   (80 bits; birthday bound ~2^40 kernels).
#   no-cache path — First 8 hex characters of a UUID (32 bits); enough for the
#                   few ephemeral bundles of a single process run.
_CACHED_BUNDLE_DIR_PREFIX_LEN = 16
_UNCACHED_BUNDLE_DIR_PREFIX_LEN = 8


def _cached_bundle_dir_prefix(cache_key: str) -> str:
    """Prefix of a cached SDSC bundle directory, derived from its cache key."""
    return cache_key[:_CACHED_BUNDLE_DIR_PREFIX_LEN]


def _new_uncached_bundle_dir_prefix() -> str:
    """Fresh random prefix for a uncached bundle directory."""
    return uuid.uuid4().hex[:_UNCACHED_BUNDLE_DIR_PREFIX_LEN]


def _check_backend_compiler_on_path() -> None:
    """Raise unless ``dbo-opt`` can be found, before a bundle is emitted.

    Deliberately narrower than ``_check_ktir_device_prerequisites``: the bundle
    path treats ``KTIR_DEVICE_MLIR`` as optional (dbo-opt falls back to the
    spyre_dd2_basic under DEEPTOOLS_PATH), so requiring it here would reject a
    working setup.

    ``dxp_standalone`` was invoked with no such check, so a missing binary
    surfaced as a bare FileNotFoundError from subprocess.run. Now that dbo-opt
    is on the path of every compile, say what to do about it instead.
    """
    if shutil.which("dbo-opt") is None:
        raise RuntimeError(
            "cannot compile the bundle: dbo-opt not found.\n  - put dbo-opt on PATH"
        )


def get_output_dir(kernel_name: str, sdsc_bundle_dir_prefix: str | None = None):
    if sdsc_bundle_dir_prefix is None:
        sdsc_bundle_dir_prefix = _new_uncached_bundle_dir_prefix()
    spyre_dir = os.path.join(cache_dir(), "inductor-spyre")
    os.makedirs(spyre_dir, exist_ok=True)
    safe_name = _safe_kernel_name(kernel_name)
    kernel_output_dir = tempfile.mkdtemp(
        dir=spyre_dir, prefix=f"{sdsc_bundle_dir_prefix}_{safe_name}_"
    )
    return kernel_output_dir


def _compile_to_dir(
    kernel_name: str,
    compile_dir: str,
    specs,
    pool_size: int,
):
    """Run generate_bundle for ``specs`` into ``compile_dir``.

    Shared by the cache-miss path and the no-cache path so that any change to
    the compilation sequence is applied in both places automatically.

    Returns:
        The list of ``SymbolKind`` values produced by ``generate_bundle``,
        describing the kind of each symbol in the compiled bundle.
    """
    with timing_recorder.stage(
        "stage:SpyreAsyncCompile:generate_bundle",
        kernel=kernel_name,
        specs=len(specs),
    ):
        symbol_kinds = generate_bundle(
            kernel_name, compile_dir, specs, pool_size=pool_size
        )
    return symbol_kinds


# dbo-opt's own pass trace (newer deeptools only): when each pass ran, on which
# thread, as Chrome-trace JSON written by dbo-opt when it exits. See
# ``backend_pass_timing`` in _inductor/config.
_PASS_TRACE_FLAG = "--dbo-pass-trace-to"
# Outside the Inductor cache dir, which is no fixed place: with
# TORCHINDUCTOR_FORCE_DISABLE_CACHES Inductor points it at a new temporary dir for
# each compile, and fresh_cache() deletes its dir on exit. A measurement belongs
# to the run that made it, not to the reusable kernel, so it is not kept in the
# Spyre kernel cache either.
_PASS_TIMING_DIRNAME = "spyre-pass-timing"
_pass_timing_root: str | None = None
_pass_timing_root_lock = threading.Lock()
# Threads whose first compiles race would otherwise each run dbo-opt --help.
_pass_timing_probe_lock = threading.Lock()


def _forget_pass_timing_root() -> None:
    """In a forked child: it is a process of its own, so it records apart."""
    global _pass_timing_root, _pass_timing_root_lock
    _pass_timing_root = None
    _pass_timing_root_lock = threading.Lock()


os.register_at_fork(after_in_child=_forget_pass_timing_root)


def _private_dir(path: str) -> bool:
    """Make ``path`` a directory only this user can enter, or check that it is
    one: a directory, not a symlink, owned by this user. One of this user's that
    others can enter is closed to them. False when it is someone else's."""
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        return False
    if st.st_mode & 0o077:
        os.chmod(path, 0o700)
    return True


def _pass_timing_records_root() -> str:
    """Where this process records its dbo-opt runs:
    ``<temp dir>/spyre-pass-timing-<uid>/<pid>-<ns>``.

    Chosen once per process, and again in a forked child, so that every compile
    writes where every export reads, and of its own: an export adds only this
    process's runs, however many processes share the machine, and reads no more
    records than this process made. Compile-pool workers write where the parent
    tells them (``_PassTiming.root``).

    ``spyre-pass-timing-<uid>`` is this user's alone (mode 0700). If another
    user made it first, or it cannot be made, the runs are recorded in a new
    ``spyre-pass-timing-<pid>-<ns>-*`` dir from ``mkdtemp`` instead, with a
    warning.
    """
    global _pass_timing_root
    with _pass_timing_root_lock:
        if _pass_timing_root is None:
            name = f"{os.getpid()}-{time.time_ns()}"
            try:
                shared = os.path.join(
                    tempfile.gettempdir(), f"{_PASS_TIMING_DIRNAME}-{os.getuid()}"
                )
                if not _private_dir(shared):
                    raise PermissionError(f"{shared} is not this user's")
                root = os.path.join(shared, name)
                os.mkdir(root, 0o700)
            except OSError as exc:
                try:
                    root = tempfile.mkdtemp(prefix=f"{_PASS_TIMING_DIRNAME}-{name}-")
                except OSError:
                    # No usable temp dir at all: each run then fails to make its
                    # record dir, and says so (_pass_timing_record_dir).
                    root = os.path.join("/tmp", f"{_PASS_TIMING_DIRNAME}-{name}")
                logger.warning(
                    "SPYRE_BACKEND_PASS_TIMING: %s; recording the runs in %s", exc, root
                )
            _pass_timing_root = root
        return _pass_timing_root


class _PassTiming(NamedTuple):
    """What ``SPYRE_BACKEND_PASS_TIMING`` asks of one backend compile."""

    root: str  # this process's records root, _pass_timing_records_root()
    trace: bool  # whether the dbo-opt on PATH can write its pass trace


@functools.lru_cache(maxsize=None)
def _dbo_opt_supports_pass_trace(dbo_opt: str | None) -> bool:
    """Whether this dbo-opt binary has ``--dbo-pass-trace-to``, from its ``--help``.

    An older deeptools rejects the option as unknown, which would fail every
    compile. Probed once per binary, in the parent (see ``_backend_pass_timing``).
    No dbo-opt on PATH counts as no without a word, since the compile reports
    that itself; an option that is absent, or a probe that fails, counts as no
    and is warned about once, since only the runs' spans are then recorded.
    """
    if not dbo_opt:
        return False
    try:
        proc = subprocess.run(
            [dbo_opt, "--help"], capture_output=True, text=True, timeout=10
        )
    except Exception as exc:  # noqa: BLE001 - a probe must not fail the compile
        logger.warning(
            "SPYRE_BACKEND_PASS_TIMING: could not run %s --help to look for %s "
            "(%s); only each run's span is recorded, no pass trace",
            dbo_opt,
            _PASS_TRACE_FLAG,
            exc,
        )
        return False
    if f"{_PASS_TRACE_FLAG}=" not in proc.stdout:
        logger.warning(
            "SPYRE_BACKEND_PASS_TIMING: dbo-opt (%s) has no %s; only each "
            "run's span is recorded, no pass trace",
            dbo_opt,
            _PASS_TRACE_FLAG,
        )
        return False
    return True


def _backend_pass_timing() -> _PassTiming | None:
    """What to record for each backend compile, or None when the setting is off.

    Resolved in the parent and handed to the backend compile, like the other
    settings, so a pool worker neither reads config nor probes dbo-opt. The
    worker runs dbo-opt with the parent's PATH, so it is the binary probed here.
    Also makes the profiler traces this process exports carry the runs (see
    ``_dbo_opt_trace``).
    """
    if not _spyre_config.backend_pass_timing:
        return None
    _dbo_opt_trace.install(_trace_records)
    with _pass_timing_probe_lock:
        trace = _dbo_opt_supports_pass_trace(shutil.which("dbo-opt"))
    return _PassTiming(root=_pass_timing_records_root(), trace=trace)


def _install_pass_timing_hook() -> None:
    """With the setting on, make the profiler traces this process exports carry
    its runs. Done for every kernel, cache hit or not, so that an export from a
    process whose kernels all came from the Spyre kernel cache still says where
    runs are recorded (see ``_dbo_opt_trace``)."""
    if _spyre_config.backend_pass_timing:
        _dbo_opt_trace.install(_trace_records)


def _trace_records() -> tuple[str, str] | None:
    """Where this process's dbo-opt runs are recorded, and under which rank: what
    an exported profiler trace is given. None when the setting is off."""
    if not _spyre_config.backend_pass_timing:
        return None
    return _pass_timing_records_root(), os.environ.get("RANK", "0")


def _pass_timing_record_dir(
    pass_timing: _PassTiming, kernel_name: str, bundle_dir: str
) -> str | None:
    """Make ``<root>/<kernel name>/<bundle dir name>``, one dbo-opt run's record.

    The kernel name, since the pass trace does not carry it and a kernel-cache
    bundle dir is named after its cache key; the bundle dir's name, since it is
    unique per compile (a fresh mkdtemp, or the cache key plus a uuid), so two
    ranks racing for one key, or a recompile, never overwrite each other's
    record. Made before dbo-opt runs, since dbo-opt writes its trace there
    itself. None, with a warning, when it cannot be made: nothing is recorded.
    """
    out_dir = os.path.join(
        pass_timing.root,
        _safe_kernel_name(kernel_name),
        os.path.basename(os.path.normpath(bundle_dir)),
    )
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        logger.warning("dbo-opt run not recorded in %s: %s", out_dir, exc)
        return None
    return out_dir


def _pass_trace_flags(
    record_dir: str | None, rank: str, pass_timing: _PassTiming | None
) -> list[str]:
    """``[--dbo-pass-trace-to=<record dir>/dbo-opt.passes.rank<rank>.json]``, or
    nothing when there is no record dir or this dbo-opt has no such option."""
    if record_dir is None or pass_timing is None or not pass_timing.trace:
        return []
    trace = os.path.join(record_dir, f"dbo-opt.passes.rank{rank}.json")
    return [f"{_PASS_TRACE_FLAG}={trace}"]


def _run_recorded(
    cmd: list[str],
    record_dir: str | None,
    rank: str,
    kernel_name: str,
    **run_kwargs: Any,
) -> subprocess.CompletedProcess:
    """``subprocess.run(cmd, **run_kwargs)``, recording the run's span when
    ``record_dir`` is given.

    The span, ``<record_dir>/dbo-opt.span.rank<rank>.json``, is written whatever
    the outcome: ``start_ns``/``end_ns`` on the wall clock (epoch nanoseconds,
    the clock a profiler trace and dbo-opt's pass trace are on), ``duration_ns``
    on the monotonic clock, dbo-opt's ``returncode`` (null when it did not
    finish), ``timed_out``, the kernel, and the pid of the process that ran it
    (a compile-pool worker, or this process). It covers what the pass trace
    cannot: dbo-opt's start-up before the first pass and its exit after the
    last. A failure to write it is logged and otherwise ignored.
    """
    start_ns, t0 = time.time_ns(), time.monotonic_ns()
    returncode: int | None = None
    timed_out = False
    try:
        proc = subprocess.run(cmd, **run_kwargs)
        returncode = proc.returncode
        return proc
    except subprocess.CalledProcessError as exc:
        returncode = exc.returncode
        raise
    except subprocess.TimeoutExpired:
        timed_out = True
        raise
    finally:
        if record_dir is not None:
            span = {
                "start_ns": start_ns,
                "end_ns": time.time_ns(),
                "duration_ns": time.monotonic_ns() - t0,
                "returncode": returncode,
                "timed_out": timed_out,
                "kernel": kernel_name,
                "pid": os.getpid(),
            }
            path = os.path.join(record_dir, f"dbo-opt.span.rank{rank}.json")
            # Through a temporary file, so that an export never reads half a span.
            tmp = f"{path}.{os.getpid()}.tmp"
            try:
                with open(tmp, "w") as fh:
                    json.dump(span, fh)
                os.replace(tmp, path)
            except Exception as exc:  # a measurement must never fail a compile
                logger.warning("dbo-opt run span not saved in %s: %s", path, exc)
                with contextlib.suppress(OSError):
                    os.unlink(tmp)


def _run_backend_compiler(
    kernel_name: str,
    compile_dir: str,
    env: dict[str, str],
    backend_loop_unroll: bool,
    ktir_device_mlir: str,
    timeout: float | None,
    pass_timing: _PassTiming | None = None,
) -> str:
    """Compile one materialized bundle with dbo-opt and return its directory.

    This function is module-level and its arguments are intentionally simple so
    Inductor's subprocess compile pool can pickle and execute it.  Bundle
    generation remains in the parent process; workers only invoke the backend
    compiler and never construct a runner or touch the device runtime.

    ``env`` is the parent's os.environ snapshot, so PATH reaches the worker and
    the dbo-opt lookup below resolves the same binary the parent would.
    ``backend_loop_unroll`` is the resolved parent config used for the cache key;
    workers must not re-read it from their own config or environment.
    ``ktir_device_mlir`` is the same parent-side device override used for the key.
    ``timeout`` is likewise resolved in the parent (``_backend_compile_timeout``)
    so a runtime config change reaches pool workers too.
    ``pass_timing`` is the parent's ``_backend_pass_timing()``: when not None,
    the run is recorded (see ``_run_recorded`` and ``_pass_trace_flags``) under
    the ``RANK`` in ``env`` (default 0).
    """
    _check_backend_compiler_on_path()

    cmd = ["dbo-opt"]
    # Only when configured: with no --device the dataflow scheduler falls back
    # to the spyre_dd2_basic under DEEPTOOLS_PATH, so passing an empty value
    # would be worse than omitting the flag.  KTIR_DEVICE_MLIR is reused rather
    # than given a bundle-path spelling of its own.
    if ktir_device_mlir:
        cmd.append(f"--device={ktir_device_mlir}")
    # Always pass the resolved value, including the default, so compilation
    # matches the cache key instead of depending on dbo-opt's own default.
    cmd.append(f"--enable-loop-unroll={int(backend_loop_unroll)}")
    rank = env.get("RANK", "0")
    record_dir = (
        _pass_timing_record_dir(pass_timing, kernel_name, compile_dir)
        if pass_timing is not None
        else None
    )
    cmd += _pass_trace_flags(record_dir, rank, pass_timing)
    cmd += [
        f"--export-dir={compile_dir}",
        "-kEmitSpyreCode",
        os.path.join(compile_dir, "bundle.mlir"),
    ]

    with torch.profiler.record_function(f"dbo-opt:{kernel_name}"):
        try:
            # capture_output: dbo-opt is an MLIR *-opt tool, so it prints the
            # transformed module to stdout as a matter of course.
            # ``dxp_standalone -d`` did not, which is why nothing captured it
            # before -- left uncaptured, every kernel dumps its whole bundle
            # module into the user's terminal.  Capturing also makes the
            # compiler's own diagnostics available to the error paths below.
            proc = _run_recorded(
                cmd,
                record_dir,
                rank,
                kernel_name,
                capture_output=True,
                text=True,
                check=True,
                env=env,
                timeout=timeout,
            )
            # The KTIR path (#3651) reports that dbo-opt can exit 0 having
            # written nothing, so treat the artifact -- not the return code --
            # as the success condition. Not independently confirmed for the
            # bundle frontend, but the check is cheap either way.
            spyrecode = os.path.join(compile_dir, "spyreCodeDir", "spyrecode.json")
            if not os.path.exists(spyrecode):
                raise RuntimeError(
                    f"dbo-opt exited 0 but wrote no {spyrecode}.\n"
                    f"command: {' '.join(cmd)}\n"
                    f"stderr:\n{proc.stderr}"
                )
        except subprocess.TimeoutExpired as exc:
            # Would otherwise land in the broad handler below, which collects
            # correctly but re-raises a TimeoutExpired whose message says
            # nothing about which knob relaxes it.
            try_collect(
                exc,
                logger=logger,
                failure_category=CATEGORY_COMPILE_BACKEND,
                kernel_name=kernel_name,
                code_dir=compile_dir,
            )
            raise RuntimeError(
                f"{_timeout_message(timeout)}\ncommand: {' '.join(cmd)}"
            ) from exc
        except subprocess.CalledProcessError as exc:
            try_collect(
                exc,
                logger=logger,
                failure_category=CATEGORY_COMPILE_BACKEND,
                kernel_name=kernel_name,
                code_dir=compile_dir,
            )
            # Re-raised as RuntimeError rather than bare: with capture_output
            # the compiler's diagnostics no longer reach the terminal on their
            # own, so a bare CalledProcessError would report only an exit code.
            raise RuntimeError(
                f"dbo-opt failed with exit code {exc.returncode}.\n"
                f"command: {' '.join(cmd)}\nstderr:\n{exc.stderr}"
            ) from exc
        except Exception as exc:
            try_collect(
                exc,
                logger=logger,
                failure_category=CATEGORY_COMPILE_BACKEND,
                kernel_name=kernel_name,
                code_dir=compile_dir,
            )
            raise
    return compile_dir


def _prepare_kernel(
    kernel_name: str,
    output_dir: str,
    kernel_provenance: "KernelProvenanceDescriptor | None",
    symbol_kinds: "list[SymbolKind] | None" = None,
    sdsc_bundle_dir_prefix: str | None = None,
) -> SpyreSDSCKernelRunner:
    with timing_recorder.stage(
        "stage:SpyreAsyncCompile:prepare_kernel", kernel=kernel_name
    ):
        return SpyreSDSCKernelRunner(
            kernel_name,
            output_dir,
            kernel_provenance=kernel_provenance,
            symbol_kinds=symbol_kinds,
            sdsc_bundle_dir_prefix=sdsc_bundle_dir_prefix,
        )


class _SpyreCompileFuture(CodeCacheFuture):
    """Resolve one backend compile task and build its runner in the parent."""

    def __init__(
        self,
        task: Future[str],
        kernel_name: str,
        compile_dir: str,
        kernel_provenance,
        symbol_kinds,
        cache_key: str | None = None,
        sdsc_bundle_dir_prefix: str | None = None,
    ) -> None:
        self._task = task
        self._kernel_name = kernel_name
        self._compile_dir = compile_dir
        self._kernel_provenance = kernel_provenance
        self._symbol_kinds = symbol_kinds
        self._cache_key = cache_key
        self._sdsc_bundle_dir_prefix = sdsc_bundle_dir_prefix
        self._runner: SpyreSDSCKernelRunner | None = None
        self._failure_dir_moved = False

    def result(self, timeout: float | None = None):
        if self._runner is not None:
            return self._runner

        try:
            self._task.result(timeout=timeout)
        except FuturesTimeoutError:
            # The worker is still active; do not move its directory out from
            # underneath it.  AsyncCompile.wait() adds the timeout diagnostic.
            raise
        except SubprocException as exc:
            self._move_failed_cache_entry()
            raise exc.with_name(self._kernel_name) from exc
        except Exception:
            self._move_failed_cache_entry()
            raise

        code_dir = self._compile_dir
        if self._cache_key is not None:
            code_dir = commit_compile_dir(self._compile_dir, self._cache_key)

        # sdsc_bundle_dir_prefix selection: See the _CACHED_BUNDLE_DIR_PREFIX_LEN
        # and _UNCACHED_BUNDLE_DIR_PREFIX_LEN. The (activity base name, prefix)
        # pair identifies the SDSC bundle directory of a kernel event.
        self._runner = _prepare_kernel(
            self._kernel_name,
            code_dir,
            self._kernel_provenance,
            self._symbol_kinds,
            _cached_bundle_dir_prefix(self._cache_key)
            if self._cache_key
            else self._sdsc_bundle_dir_prefix,
        )
        return self._runner

    def _move_failed_cache_entry(self) -> None:
        if self._cache_key is not None and not self._failure_dir_moved:
            _move_to_failed_dir(self._compile_dir)
            self._failure_dir_moved = True


class SpyreAsyncCompile(AsyncCompile):
    """Spyre kernel compilation (`sdsc`), plus the upstream AsyncCompile.

    A graph mixing Spyre and CPU work emits `async_compile.cpp_pybinding(...)`
    against this same object, so we inherit AsyncCompile for `cpp_pybinding`/
    `wait` rather than stubbing them -- a no-op `wait()` alone can't compile a
    CPU kernel it was never given.

    """

    def __init__(self):
        super().__init__()
        self._provenance_attempt_count = 0
        self._provenance_failure_count = 0
        self._pending_spyre_futures: list[_SpyreCompileFuture] = []

    def triton(self, *args, **kwargs):
        raise NotImplementedError(
            "SpyreAsyncCompile does not support Triton kernels; only "
            "cpp_pybinding (CPU) and sdsc (Spyre) are validated."
        )

    def cpp(self, *args, **kwargs):
        raise NotImplementedError(
            "SpyreAsyncCompile does not support the cpp() path; CPU kernels "
            "go through cpp_pybinding (cpu_backend='cpp')."
        )

    def _submit_backend_compile(
        self,
        kernel_name: str,
        compile_dir: str,
        *,
        backend_loop_unroll: bool,
        ktir_device_mlir: str,
        timeout: float | None,
    ) -> Future[str] | None:
        """Submit the backend compile to Inductor's pool, or compile inline."""
        # Everything before this call is frontend work and _run_backend_compiler
        # is the whole of the backend, so every backend compile passes through
        # here. The frontend-only boundary is taken by the caller; a path that
        # reaches this point with the mode on has routed around it.
        assert not _spyre_config.frontend_only, (
            "frontend-only must stop before the backend is submitted"
        )
        # Resolved here, in the parent, like the other settings: workers do not
        # re-read config.
        pass_timing = _backend_pass_timing()
        if get_compile_threads() > 1:
            # The first use creates the pool and submits its readiness probe.
            # Waiting for that short probe guarantees the first Spyre kernel is
            # parallel too, rather than accidentally compiling it inline.
            self.wait_pool_ready()
            if self.use_process_pool():
                return self.process_pool().submit(
                    _run_backend_compiler,
                    kernel_name,
                    compile_dir,
                    dict(os.environ),
                    backend_loop_unroll,
                    ktir_device_mlir,
                    timeout,
                    pass_timing,
                )

        with timing_recorder.stage(_BACKEND_STAGE, kernel=kernel_name, tool="dbo-opt"):
            _run_backend_compiler(
                kernel_name,
                compile_dir,
                dict(os.environ),
                backend_loop_unroll,
                ktir_device_mlir,
                timeout,
                pass_timing,
            )
        return None

    def _compile_future(
        self,
        task: Future[str],
        kernel_name: str,
        compile_dir: str,
        kernel_provenance,
        symbol_kinds,
        cache_key: str | None = None,
        sdsc_bundle_dir_prefix: str | None = None,
    ) -> _SpyreCompileFuture:
        future = _SpyreCompileFuture(
            task,
            kernel_name,
            compile_dir,
            kernel_provenance,
            symbol_kinds,
            cache_key=cache_key,
            sdsc_bundle_dir_prefix=sdsc_bundle_dir_prefix,
        )
        self._pending_spyre_futures.append(future)
        return future

    def _kernel_cache_key(
        self,
        kernel_name: str,
        specs: Sequence[OpSpec | LoopSpec | UnimplementedOp],
        pool_size: int,
        backend_loop_unroll: bool,
        ktir_device_mlir: str,
        precomputed_key: str | None,
    ) -> str | None:
        """Return the kernel-cache key, or None to compile without the cache.

        With config.precomputed_kernel_key == "1" the key codegen stored in the
        wrapper is used when its fingerprint matches this process; a cache miss
        then compiles and commits under it exactly as under a computed key,
        since it is the value compute_specs_hash() returns for these specs.
        Otherwise the key is computed; with "verify" both are and a difference
        raises PrecomputedKernelKeyMismatch.

        A stored key whose fingerprint is stale (an upgrade that kept the FX
        graph cache) is looked up in the refresh table first; on a miss the
        computed key is recorded there, so the next start does not compute it.
        """
        mode = _spyre_config.precomputed_kernel_key
        trusted_key = None
        refresh = None
        if mode in ("1", "verify"):
            trusted_key = resolve_precomputed_key(
                precomputed_key,
                pool_size,
                backend_loop_unroll=backend_loop_unroll,
                ktir_device_mlir=ktir_device_mlir,
            )
            if trusted_key is None:
                refresh = lookup_stale_precomputed_key(
                    precomputed_key,
                    specs,
                    pool_size,
                    backend_loop_unroll=backend_loop_unroll,
                    ktir_device_mlir=ktir_device_mlir,
                )
                if refresh is not None:
                    trusted_key = refresh.key
        if trusted_key is not None and mode == "1":
            register_precomputed_key(trusted_key, kernel_name, specs)
            return trusted_key
        if trusted_key is None and mode == "verify" and precomputed_key:
            logger.debug(
                "Precomputed kernel key not verified  kernel=%s: its fingerprint "
                "does not match this process",
                kernel_name,
            )

        cache_key = None
        try:
            cache_key = compute_specs_hash(
                specs,
                kernel_name=kernel_name,
                pool_size=pool_size,
                backend_loop_unroll=backend_loop_unroll,
                ktir_device_mlir=ktir_device_mlir,
            )
        except RuntimeError as e:
            logger.warning(
                "Kernel cache disabled for %s: could not compute cache key: %s. "
                "Set SPYRE_KERNEL_CACHE=0 to suppress this warning.",
                kernel_name,
                e,
            )
        if refresh is not None and refresh.key is None and cache_key is not None:
            refresh.record(cache_key)
        # A key that could not be computed (warned above) leaves nothing to
        # compare with; that is not a mismatch.
        if trusted_key is not None and cache_key is not None:
            if trusted_key != cache_key:
                raise PrecomputedKernelKeyMismatch(
                    f"precomputed kernel key {trusted_key} for {kernel_name} "
                    f"differs from compute_specs_hash() = {cache_key}"
                )
            logger.info(
                "Precomputed kernel key verified  kernel=%s  key=%s",
                kernel_name,
                cache_key,
            )
        return cache_key

    def sdsc(
        self,
        kernel_name: str,
        specs: Sequence[OpSpec | LoopSpec | UnimplementedOp],
        pool_size: int = 0,
        precomputed_key: str | None = None,
    ):
        _install_pass_timing_hook()
        unimp = find_unimplemented(list(specs))
        if unimp is not None:
            logger.warning(
                "WARNING: Compiling unimplemented %s to runtime exception", unimp.op
            )
            return SpyreUnimplementedRunner(kernel_name, unimp.op)

        self._provenance_attempt_count += 1

        try:
            # This is the common fresh-compile/cache-reload boundary: generated
            # wrappers have reconstructed the finalized OpSpecs before calling
            # sdsc(). Derive the transport-neutral identity here without changing
            # the generated wrapper call ABI.
            finalized_specs = cast(Sequence[OpSpec | LoopSpec], specs)
            with timing_recorder.stage(
                "stage:SpyreAsyncCompile:kernel_provenance", kernel=kernel_name
            ):
                kernel_provenance = build_kernel_provenance_descriptor(finalized_specs)
        except Exception:  # noqa: BLE001 - provenance must never fail the build
            # Keep canonicalization strict rather than issuing an ambiguous
            # fallback key. Log the first traceback, then report the complete
            # failure count at the generated wrapper's wait() boundary.
            self._provenance_failure_count += 1
            if self._provenance_failure_count == 1:
                logger.warning(
                    "kernel provenance descriptor construction failed for kernel "
                    "%s; continuing without kernel provenance; additional "
                    "failures in this compilation will be summarized",
                    kernel_name,
                    exc_info=True,
                )
            kernel_provenance = None

        if _spyre_config.kernel_cost_dir:
            record_kernel_cost(kernel_name, specs, kernel_provenance)

        # Keep cache identity and the worker's compiler argument on the same
        # config snapshot, including overrides made with config.patch.
        backend_loop_unroll = _spyre_config.backend_loop_unroll
        ktir_device_mlir = _spyre_config.ktir_device_mlir
        timeout = _backend_compile_timeout()
        use_cache = (
            _spyre_config.spyre_kernel_cache
            and not torch._inductor.config.force_disable_caches
            # A cache hit runs neither generate_bundle nor the backend compiler,
            # so a frontend-only process would measure no frontend work and still
            # hand back a runnable kernel. Committing a bundle-only dir is worse:
            # commit_compile_dir treats an existing dir as a lost race, so that
            # key would discard every later complete compile.
            and not _spyre_config.frontend_only
        )

        if use_cache:
            # Hash the specs in-memory before compiling.  On a cache hit
            # neither generate_bundle nor the backend compiler runs at all
            # (only the kernel_name.txt marker is touched).
            cache_key = self._kernel_cache_key(
                kernel_name,
                specs,
                pool_size,
                backend_loop_unroll,
                ktir_device_mlir,
                precomputed_key,
            )
            if cache_key is not None:
                logger.debug("Bundle cache key: %s", cache_key)

                cached_dir = get_cached_kernel_dir(cache_key)
                if cached_dir is not None:
                    logger.debug("Cache HIT: Using cached kernel from: %s", cached_dir)
                    get_kernel_registry().record_hit(cache_key)
                    record_kernel_name(cached_dir, kernel_name)
                    return _prepare_kernel(
                        kernel_name,
                        cached_dir,
                        kernel_provenance,
                        load_symbol_kinds(cached_dir),
                        _cached_bundle_dir_prefix(cache_key),
                    )

                logger.debug("Cache MISS: Compiling kernel")
                get_kernel_registry().record_miss(cache_key)

                # Allocate a temp dir INSIDE the cache root (same filesystem)
                # so the rename in commit_compile_dir is atomic on POSIX.
                compile_dir: str = allocate_compile_dir(
                    cache_key, kernel_name=kernel_name
                )
                try:
                    symbol_kinds = _compile_to_dir(
                        kernel_name, compile_dir, specs, pool_size
                    )
                    save_symbol_kinds(compile_dir, symbol_kinds)
                    task = self._submit_backend_compile(
                        kernel_name,
                        compile_dir,
                        backend_loop_unroll=backend_loop_unroll,
                        ktir_device_mlir=ktir_device_mlir,
                        timeout=timeout,
                    )
                    if task is not None:
                        return self._compile_future(
                            task,
                            kernel_name,
                            compile_dir,
                            kernel_provenance,
                            symbol_kinds,
                            cache_key=cache_key,
                        )
                    cached_dir = commit_compile_dir(compile_dir, cache_key)
                    logger.debug("Kernel compiled and cached at: %s", cached_dir)

                    return _prepare_kernel(
                        kernel_name,
                        cached_dir,
                        kernel_provenance,
                        symbol_kinds,
                        _cached_bundle_dir_prefix(cache_key),
                    )
                except Exception:  # subprocess.CalledProcessError:
                    # Move the failed dir to failed/ for manual debugging
                    # rather than leaving .tmp. dirs accumulating in the root.
                    _move_to_failed_dir(compile_dir)
                    raise

        # Caching disabled (SPYRE_KERNEL_CACHE=0, force_disable_caches, or
        # frontend-only). Compile into a fresh, uncached directory.
        sdsc_bundle_dir_prefix = _new_uncached_bundle_dir_prefix()
        output_dir = get_output_dir(kernel_name, sdsc_bundle_dir_prefix)
        symbol_kinds = _compile_to_dir(kernel_name, output_dir, specs, pool_size)
        if _spyre_config.frontend_only:
            return _skip_backend(kernel_name, output_dir, "dbo-opt")
        task = self._submit_backend_compile(
            kernel_name,
            output_dir,
            backend_loop_unroll=backend_loop_unroll,
            ktir_device_mlir=ktir_device_mlir,
            timeout=timeout,
        )
        if task is not None:
            return self._compile_future(
                task,
                kernel_name,
                output_dir,
                kernel_provenance,
                symbol_kinds,
                sdsc_bundle_dir_prefix=sdsc_bundle_dir_prefix,
            )

        return _prepare_kernel(
            kernel_name,
            output_dir,
            kernel_provenance,
            symbol_kinds,
            sdsc_bundle_dir_prefix,
        )

    def ktir(
        self, kernel_name: str, specs: Sequence[OpSpec | LoopSpec | UnimplementedOp]
    ):
        """Emit KTDP-dialect MLIR for ``specs`` (OpSpec->KTIR path).

        Mirrors ``sdsc`` but emits KTIR directly instead of an SDSC bundle: the
        emitted KTIR is persisted to disk for inspection and then compiled by
        ``dbo-opt``, which writes a ``spyreCodeDir`` in the same layout the
        bundle path produces, so the result is loaded and launched by the same
        ``SpyreSDSCKernelRunner``.
        """
        _install_pass_timing_hook()
        # Upfront, before anything is emitted: what device execution needs is a
        # matter of configuration, so there is no reason to emit first. Skipped
        # under frontend_only: these are the backend's prerequisites, and a
        # frontend measurement must not require a toolchain it never invokes.
        if not _spyre_config.frontend_only:
            _check_ktir_device_prerequisites()

        unimp = find_unimplemented(list(specs))
        if unimp is not None:
            logger.warning(
                "WARNING: Compiling unimplemented %s to runtime exception", unimp.op
            )
            return SpyreUnimplementedRunner(kernel_name, unimp.op)

        from torch_spyre._inductor.codegen.ktir import generate_ktir

        # Emit before opening the file: if generate_ktir raises we must not
        # leave a truncated/empty .ktir behind.
        #
        # Canonical KTIR spells base addresses as func arguments.  dbo-opt needs
        # them baked into constants (dataflow-scheduler#65), so this path -- the
        # one that runs dbo-opt -- asks for that form; the emitter itself has no
        # opinion about the backend.  Drop the argument when #65 is fixed.
        #
        # The same predicate ``call_kernel`` passes a pool tensor by, so the
        # signature opens with a matching slot.  Read from config here: the
        # emitter reads no config.
        with timing_recorder.stage(
            "stage:SpyreAsyncCompile:generate_ktir",
            kernel=kernel_name,
            specs=len(specs),
        ):
            ktir_text = generate_ktir(
                kernel_name,
                specs,
                bake_addresses=not _spyre_config.bundle_symbolic_args,
                frontend_pool_allocation=_spyre_config.pool_allocated_by_frontend(),
            )

        # Persist the emitted KTIR as a text file in a fresh, uncached per-kernel
        # directory (the same directory sdsc's bundle goes in).
        sdsc_bundle_dir_prefix = _new_uncached_bundle_dir_prefix()
        output_dir = get_output_dir(kernel_name, sdsc_bundle_dir_prefix)
        ktir_path = os.path.join(output_dir, f"{_safe_kernel_name(kernel_name)}.ktir")
        with open(ktir_path, "w") as fh:
            fh.write(ktir_text)
        logger.debug("OpSpec->KTIR: wrote %s", ktir_path)

        return self._compile_ktir_with_dbo(
            kernel_name, ktir_path, output_dir, sdsc_bundle_dir_prefix
        )

    def _compile_ktir_with_dbo(
        self,
        kernel_name: str,
        ktir_path: str,
        output_dir: str,
        sdsc_bundle_dir_prefix: str,
    ):
        """Compile ``ktir_path`` with ``dbo-opt`` and return a runner for it.

        ``--export-dir`` receives the per-kernel output dir, under which dbo-opt
        writes ``spyreCodeDir/{spyrecode.json, init_binary.bin}`` -- exactly the
        layout ``prepare_kernel`` loads, so no new runner is needed.
        """
        # dbo-opt is this emitter's backend, so the boundary is here -- ahead of
        # its prerequisites, which only the invocation needs. Both emitters are
        # guarded rather than rejecting the combination at config read, so the
        # mode means the same thing whichever one is selected.
        if _spyre_config.frontend_only:
            return _skip_backend(kernel_name, output_dir, "dbo-opt")

        # Re-checked here, not only in ``ktir``: this is also reached directly
        # (tests, callers compiling a .ktir off disk), and the check is a cheap
        # idempotent read of config plus one PATH lookup.
        _check_ktir_device_prerequisites()

        # --device is omitted rather than defaulted here: unset, dbo-opt takes
        # sys-arch-spec/KTDFArchGraphDevice/spyre_dd2_basic.mlir from under
        # DEEPTOOLS_PATH, so passing a path would only duplicate that knowledge
        # in a second place for it to drift from.
        cmd = ["dbo-opt", "--from-ktir"]
        if _spyre_config.ktir_device_mlir:
            cmd.append(f"--device={_spyre_config.ktir_device_mlir}")
        # This path runs in the parent, so the setting is resolved directly.
        pass_timing = _backend_pass_timing()
        rank = os.environ.get("RANK", "0")
        record_dir = (
            _pass_timing_record_dir(pass_timing, kernel_name, output_dir)
            if pass_timing is not None
            else None
        )
        cmd += _pass_trace_flags(record_dir, rank, pass_timing)
        cmd += [
            f"--export-dir={output_dir}",
            "--kEmitSpyreCode",
            ktir_path,
        ]

        # No environment override: dbo-opt inherits ours, so whatever library
        # search path was exported for this process is what it resolves against.
        # A build that cannot find its own libraries that way is a deployment
        # problem to fix in the shell, not something to paper over per-child --
        # and a child-only path stopped being separable once a process commits
        # to one backend for its lifetime via ``ktir_emitter``.
        timeout = _backend_compile_timeout()
        with torch.profiler.record_function(f"dbo-opt:{kernel_name}"):
            try:
                with timing_recorder.stage(
                    _BACKEND_STAGE, kernel=kernel_name, tool="dbo-opt"
                ):
                    proc = _run_recorded(
                        cmd,
                        record_dir,
                        rank,
                        kernel_name,
                        capture_output=True,
                        text=True,
                        check=True,
                        timeout=timeout,
                    )
                # dbo-opt can exit 0 having written nothing, so the artifact
                # itself -- not the return code -- is the success condition.
                spyrecode = os.path.join(output_dir, "spyreCodeDir", "spyrecode.json")
                if not os.path.exists(spyrecode):
                    raise RuntimeError(
                        "OpSpec->KTIR: dbo-opt exited 0 but wrote no "
                        f"{spyrecode}.\ncommand: {' '.join(cmd)}\n"
                        f"stderr:\n{proc.stderr}"
                    )
            except subprocess.TimeoutExpired as exc:
                # Would otherwise land in the broad handler below, which collects
                # correctly but re-raises a TimeoutExpired whose message says
                # nothing about which knob relaxes it.
                try_collect(
                    exc,
                    logger=logger,
                    failure_category=CATEGORY_COMPILE_BACKEND,
                    kernel_name=kernel_name,
                    code_dir=output_dir,
                )
                raise RuntimeError(
                    f"OpSpec->KTIR: {_timeout_message(timeout)}\n"
                    f"command: {' '.join(cmd)}"
                ) from exc
            except subprocess.CalledProcessError as exc:
                try_collect(
                    exc,
                    logger=logger,
                    failure_category=CATEGORY_COMPILE_BACKEND,
                    kernel_name=kernel_name,
                    code_dir=output_dir,
                )
                raise RuntimeError(
                    f"OpSpec->KTIR: dbo-opt failed with exit code "
                    f"{exc.returncode}.\ncommand: {' '.join(cmd)}\n"
                    f"stderr:\n{exc.stderr}"
                ) from exc
            except Exception as exc:
                try_collect(
                    exc,
                    logger=logger,
                    failure_category=CATEGORY_COMPILE_BACKEND,
                    kernel_name=kernel_name,
                    code_dir=output_dir,
                )
                raise

        return SpyreSDSCKernelRunner(
            kernel_name,
            output_dir,
            kernel_provenance=None,
            sdsc_bundle_dir_prefix=sdsc_bundle_dir_prefix,
        )

    def wait(self, scope: dict[str, Any]) -> None:
        try:
            super().wait(scope)
        except Exception:
            # Upstream stops at the first failed future. Resolve every submitted
            # Spyre future so successful cache entries are committed and every
            # other failed .tmp entry is moved aside before preserving the first
            # exception for the caller. Track the underlying futures directly:
            # debugging helpers may wrap them in another CodeCacheFuture.
            wait_timeout = torch._inductor.config.compile_worker_wait_timeout or None
            for future in self._pending_spyre_futures:
                try:
                    future.result(timeout=wait_timeout)
                except Exception:
                    pass
            raise
        finally:
            self._pending_spyre_futures.clear()
            if self._provenance_failure_count:
                logger.warning(
                    "kernel provenance disabled for %d/%d compiled Spyre kernels",
                    self._provenance_failure_count,
                    self._provenance_attempt_count,
                )
            self._provenance_attempt_count = 0
            self._provenance_failure_count = 0
            log_stale_key_counts()
