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

import os
import threading
import types
import importlib

# True until the last line of this file has run. See _autoload().
_initializing = True
# Set when torch called _autoload() while _initializing was True.
_autoload_deferred = False
# Attribute of the torch module that holds the exception of a failed load.
_LOAD_ERROR_ATTR = "_torch_spyre_load_error"


def _autoload():
    """Entry point for torch's ``torch.backends`` device-backend autoload.

    Defined before ``import torch`` because of import order (#2925). When
    ``torch_spyre`` is imported before ``torch``, the ``import torch`` below runs
    torch's backend autoload, which looks this function up on the
    partially-initialized ``torch_spyre`` module and calls it straight away.
    At that point most of this module has not run yet, so the call is only
    recorded, and the end of this file does the load. When ``torch`` is
    imported first, or with ``TORCH_DEVICE_BACKEND_AUTOLOAD=0``, the end of
    this file does nothing: torch calls this function after the module is
    complete, or never.
    """
    global _autoload_deferred
    if _initializing:
        _autoload_deferred = True
        return
    _load(log_failure=True)


def _load(*, log_failure: bool):
    """Run the backend load once per module object.

    ``log_failure`` is for a call from torch, which wraps the error: see the
    comment below. A failed load is not retried (see the end of this file).
    """
    # guard if autoload may run more than once
    if getattr(_autoload, "_ran", False):
        return
    _autoload._ran = True

    try:
        _autoload_impl()
    except BaseException as exc:
        # Kept on torch, which outlives this module when Python drops a module
        # that failed to import from sys.modules. The end of this file chains it
        # onto the error a second import raises.
        setattr(torch, _LOAD_ERROR_ATTR, exc)
        # When torch calls _autoload(), PyTorch's _import_device_backends()
        # catches whatever it raises and re-raises a generic "Failed to load the
        # backend extension: torch_spyre" RuntimeError. In CI logs the chained
        # cause is often not printed, so the real reason (e.g. an ImportError
        # for an undefined symbol in a native runtime library such as
        # libspyre_comms / libflex) is hidden and the failure looks like a
        # mystery. Log the full traceback here, before control returns to
        # PyTorch, then re-raise so behaviour is otherwise unchanged. A load
        # deferred to the end of this file raises out of ``import torch_spyre``
        # unwrapped, and Python prints that traceback itself, unless the caller
        # catches it; a later import then shows it (see the end of this file).
        if log_failure:
            import sys
            import traceback

            print(
                "torch_spyre backend autoload failed; underlying error follows:",
                file=sys.stderr,
            )
            traceback.print_exc()
        raise


import torch  # noqa: E402

from .constants import DEVICE_NAME, DISTRIBUTED_BACKEND_NAME  # noqa: E402
from . import memory  # noqa: E402
from . import profiler  # noqa: E402


_runtime_init_lock = threading.Lock()


class _SpyreImpl:
    def __init__(self):
        self._initialized = False
        self._in_bad_fork = False
        self._pending_device_idx = None

        # When spawning a supprocess from inductor, ensure that IS_INDUCTOR_SPAWNED_SUBPROCESS=1
        # This will avoid additional initialization when processes are spawned from torch inductor (This happens in Triton pathway)
        # TODO: This may require monkey-patching the method where torch-inductor spawns a subprocess
        if int(os.getenv("IS_INDUCTOR_SPAWNED_SUBPROCESS", "0")):
            # NOTE (tmhoangt): currently, Spyre can't be used by more than one process
            # so, we want only the main process can have access to the actual device
            self._in_bad_fork = True
            self._initialized = True
        try:
            os.register_at_fork(after_in_child=self._mark_after_fork)
        except Exception:
            pass

    def __getattr__(self, name):
        if name == "_C":
            return self.__dict__.get(name, None)
        self._lazy_init()
        return super().__getattribute__(name)

    def _lazy_init(self):
        if self._initialized:
            return
        with _runtime_init_lock:
            if self._initialized:
                return
            # Start the device runtime. This is the ONLY thing _lazy_init does:
            # all runtime-independent setup (tensor monkey-patch, inductor backend
            # registration, dispatch-key kernels) is applied at import time in the
            # top-level _autoload() so it is available before the first device op.
            # The C++ startRuntime() is std::call_once, so eager device ops trigger
            # it independently of this Python path; this remains for callers that
            # want explicit runtime init.
            self._C = importlib.import_module("torch_spyre._C")
            from torch_spyre import logging_config

            logging_config._sync_cpp_config()
            # Apply pending device index before runtime init
            pending = self._pending_device_idx
            if pending is not None:
                self._C.set_device(pending)
            # this will create the allocator
            self._C.start_runtime()
            self._initialized = True

    def _is_in_bad_fork(self) -> bool:
        return self._in_bad_fork

    def manual_seed(self, seed: int, device: int | None = None) -> None:
        self._lazy_init()
        _C = self._C

        idx = -1 if device is None else int(device)
        default_generator = _C._get_default_generator(idx)
        default_generator.manual_seed(seed)

    def manual_seed_all(self, seed: int) -> None:
        self._lazy_init()
        _C = self._C

        for idx in range(self.device_count()):
            default_generator = _C._get_default_generator(idx)
            default_generator.manual_seed(seed)

    def set_rng_state(
        self, new_state: torch.Tensor, device: int | str | torch.device = "spyre"
    ) -> None:
        self._lazy_init()
        _C = self._C

        if isinstance(device, str):
            device = torch.device(device)
        elif isinstance(device, int):
            device = torch.device(DEVICE_NAME, device)

        idx = self.current_device() if device.index is None else device.index
        default_generator = _C._get_default_generator(idx)
        default_generator.set_state(new_state)

    def get_rng_state(self, device: int | str | torch.device = "spyre") -> torch.Tensor:
        self._lazy_init()
        _C = self._C

        if isinstance(device, str):
            device = torch.device(device)
        elif isinstance(device, int):
            device = torch.device(DEVICE_NAME, device)

        idx = self.current_device() if device.index is None else device.index
        default_generator = _C._get_default_generator(idx)
        return default_generator.get_state()

    def initial_seed(self, device: int | str | torch.device = "spyre") -> int:
        self._lazy_init()
        _C = self._C

        if isinstance(device, str):
            device = torch.device(device)
        elif isinstance(device, int):
            device = torch.device(DEVICE_NAME, device)

        idx = self.current_device() if device.index is None else device.index
        default_generator = _C._get_default_generator(idx)
        return default_generator.initial_seed()

    def is_available(self) -> bool:
        # A process that doesn't own the card (forked, or started with
        # IS_INDUCTOR_SPAWNED_SUBPROCESS=1) never starts the runtime, so it has
        # no usable device. Reporting one makes torch.accelerator callers (e.g.
        # Dynamo's stream tracking on every compile) reach stream code that
        # needs the runtime, and the process aborts even for CPU-only code.
        if self._is_in_bad_fork():
            return False
        return self.device_count() > 0

    def is_initialized(self):
        return self._initialized and not self._is_in_bad_fork()

    def device_count(self) -> int:
        from . import _C

        return _C.device_count()

    def current_device(self) -> int:
        return getattr(self._C, "current_device", lambda: 0)()

    def set_device(self, idx: int) -> None:
        self._pending_device_idx = int(idx)
        # If runtime is already initialized, also set it on the C++ side.
        if self._initialized:
            fn = getattr(self._C, "set_device", None)
            if fn:
                fn(int(idx))

    def _mark_after_fork(self):
        self._initialized = True
        self._in_bad_fork = True


def make_spyre_module() -> types.ModuleType:
    """Return a real module object backed by a single _SpyreImpl instance."""
    impl = _SpyreImpl()

    mod = types.ModuleType(DEVICE_NAME)
    mod.__doc__ = "Spyre backend module (wrapped around a stateful implementation)."

    # Expose bound methods directly — they look like plain functions on the module.
    # These are *bound* to `impl`, so `self` is already captured.
    mod._is_in_bad_fork = lambda: impl._is_in_bad_fork()
    mod.manual_seed = lambda s: impl.manual_seed(s)
    mod.manual_seed_all = lambda s: impl.manual_seed_all(s)
    mod.get_rng_state = lambda device=DEVICE_NAME: impl.get_rng_state(device)
    mod.set_rng_state = lambda new_state, device=DEVICE_NAME: impl.set_rng_state(
        new_state, device
    )
    mod.initial_seed = lambda device=DEVICE_NAME: impl.initial_seed(device)
    mod.is_available = lambda: impl.is_available()
    mod.is_initialized = lambda: impl.is_initialized()
    mod.device_count = lambda: impl.device_count()
    mod.current_device = lambda: impl.current_device()
    mod.set_device = lambda idx: impl.set_device(idx)
    from torch_spyre._sharded_api import (
        is_replicated,
        is_sharded,
        sharding_info,
        to_sharded,
    )

    mod.to_sharded = to_sharded
    mod.is_sharded = is_sharded
    mod.is_replicated = is_replicated
    mod.sharding_info = sharding_info
    mod._is_compiled = lambda: True
    mod.memory = memory
    # Public profiler API (eagerly imported above); avoid private _ffdc import.
    mod.get_diagnostic_report = profiler.get_diagnostic_report

    # WARNING: does not make sense until upstream issue #203190
    # Once that issue is resolved, ensure the names match
    # and revert the rest of the monkey patch logic in PR: 5887
    mod._fake_avoid_device_init = lambda: True

    import torch  # noqa: E402

    mod.get_amp_supported_dtype = lambda: [torch.float16, torch.bfloat16]

    # Optional: forward unknown attrs to the impl or _C for convenience
    def __getattr__(name):
        if name in ["__file__", "_C"]:
            # Important: raising AttributeError ensures hasattr() returns False
            # without triggering our lazy loader.
            raise AttributeError(name)
        if hasattr(impl, name):
            return getattr(impl, name)
        if not hasattr(impl, "_C"):
            impl._lazy_init()
        if name in {
            "Stream",
            "stream",
            "current_stream",
            "default_stream",
            "synchronize",
        }:
            impl._lazy_init()
            from torch_spyre.streams import (
                Stream,
                stream,
                current_stream,
                default_stream,
                synchronize,
            )

            streams_map = {
                "Stream": Stream,
                "stream": stream,
                "current_stream": current_stream,
                "default_stream": default_stream,
                "synchronize": synchronize,
            }
            return streams_map[name]
        if hasattr(impl._C, name):
            return getattr(impl._C, name)
        raise AttributeError(name)

    mod.__getattr__ = __getattr__
    _OPTIONAL_HOOKS = {
        "Scheduling",
        "GraphLowering",
        "Lowering",
        "Codegen",
        "Compile",
    }
    for _name in _OPTIONAL_HOOKS:
        setattr(mod, _name, None)

    # Keep a hidden handle to the impl (handy for tests/debugging)
    mod._impl = impl

    return mod


def _early_init_requested() -> bool:
    """Whether ``TORCH_SPYRE_EARLY_INIT`` asks this process to open the device early.

    ``1`` means this process. Any other value except ``0`` or empty names a
    process: only the process whose ``multiprocessing`` name is exactly that
    value opens the device early. A spawned child gets its name before it
    imports anything, so the check works at ``import torch``.
    """
    value = os.getenv("TORCH_SPYRE_EARLY_INIT", "0").strip()
    if value in ("", "0"):
        return False
    if value == "1":
        return True
    import multiprocessing

    return multiprocessing.current_process().name == value


def _maybe_start_runtime_early() -> None:
    """Open the Spyre device on a background thread right after ``import torch``.

    Off by default. ``TORCH_SPYRE_EARLY_INIT=1`` opens it in every process that
    imports torch with the variable set, so set it only in the one process that
    uses the card. A process name instead (``TORCH_SPYRE_EARLY_INIT=EngineCore``
    for vLLM's engine process at tensor parallel size 1) can be set for a whole
    multi-process program: only that process opens the card early, and the
    others, which inherit the variable, leave it alone. Opening the device
    (``start_runtime``) takes about 6 s and waits on the device, not the CPU; it
    releases the GIL, so the rest of the imports and the model setup run while it
    happens. The C++ start is a call-once, so the first device operation waits
    for it to finish. A forked child does not own the device, as before.

    Only a process that sees exactly one card starts early. The early start
    picks the card at import (``LOCAL_RANK``, or 0), before the program can call
    ``torch.spyre.set_device()``. With one visible card 0 is the only valid
    index, so that choice is always right. A process that sees several cards
    keeps the normal lazy start, which honours ``set_device()``.
    """
    if not _early_init_requested():
        return
    import torch

    impl = getattr(torch.spyre, "_impl", None)
    if impl is None or impl._initialized or impl._is_in_bad_fork():
        return
    # Reads the device list only, it opens no device.
    try:
        cards = impl.device_count()
    except Exception:
        cards = -1
    if cards != 1:
        import logging

        logging.getLogger(__name__).debug(
            "TORCH_SPYRE_EARLY_INIT: %d visible cards, keeping the lazy start", cards
        )
        return

    def _start():
        try:
            impl._lazy_init()
        except Exception:
            import logging

            logging.getLogger(__name__).warning(
                "TORCH_SPYRE_EARLY_INIT: background device start failed; "
                "the first device operation will start it",
                exc_info=True,
            )

    threading.Thread(target=_start, name="spyre-early-init", daemon=True).start()


def _autoload_impl():
    import torch  # noqa: E402

    # Set all the appropriate state on PyTorch
    torch.utils.rename_privateuse1_backend(DEVICE_NAME)
    torch._register_device_module(DEVICE_NAME, make_spyre_module())

    import torch_spyre.ops.eager  # noqa: F401
    from torch_spyre._inductor import _light_autoload

    _light_autoload()

    # Apply runtime-independent setup at autoload (import) time so it is in place
    # before the first device op. None of this starts the device runtime: the
    # C++ startRuntime() is std::call_once and self-triggers on the first real
    # device op (e.g. an H2D copy via the stream pool). _C is not imported here
    # at all; the monkey-patch defers its _C imports into the patched method
    # bodies, so the .so is only loaded when a Spyre tensor is first used.
    #
    # The tensor monkey-patch adds to(device_layout=), device_tensor_layout(),
    # the spyre-aware repr, torch.empty(device_layout=), and the dynamo/FxGraph
    # cache guards. It must be available before any .to("spyre") /
    # .to(device_layout=...) call -- including when that call is the very first
    # mention of the device (e.g. moving model weights onto Spyre).
    from ._monkey_patch import _patch_fake_tensor_device_init, _patch_tensor_for_spyre

    _patch_tensor_for_spyre()

    # FakeTensorMode device-init opt-out for the Spyre backend: keeps
    # torch.tensor(..., device="spyre") under FakeTensorMode from
    # materializing real device storage (78 one-stick DMAs + memsets per
    # cold compile from Inductor's SDPA pattern init). See
    # _monkey_patch._patch_fake_tensor_device_init.
    try:
        _patch_fake_tensor_device_init()
    except Exception as e:  # pragma: no cover - defensive during torch import
        import warnings

        warnings.warn(f"Failed to install FakeTensorMode device-init patch: {e}")

    # Inductor backend registration (scheduler / codegen / op-overrides).
    from torch_spyre._inductor import _autoload as ts_inductor_autoload

    ts_inductor_autoload()

    # Permanently register PrivateUse1 kernels for DispatchKeys so that eager-mode
    # dispatch reaches the Spyre implementations without global monkey-patching.
    # Customops must be imported here because decompositions.py references
    # torch.ops.spyre.* at module level (e.g. torch.ops.spyre.rms_norm).
    import torch_spyre._inductor.customops  # noqa: F401

    # lowering.py is normally imported lazily, only when enable_spyre_context()
    # actually runs (i.e. only for compiles Inductor detects as Spyre-bound).
    # tile_dim_marker's lowering is registered directly into the real global
    # torch._inductor.lowering.lowerings dict (not the CM-scoped
    # spyre_lowerings dict most Spyre lowerings use) precisely so it is always
    # present -- including for device-agnostic compiles that never enter Spyre
    # context, e.g. for_each_tile exercised directly on CPU tensors. That
    # registration only takes effect once this module has actually executed,
    # so import it eagerly here rather than leaving it to the lazy path.
    import torch_spyre._inductor.lowering  # noqa: F401
    from torch_spyre._inductor.decompositions import (
        _register_spyre_dispatchkey_kernels_permanently,
    )

    _register_spyre_dispatchkey_kernels_permanently()

    # Register the Spyre CCL distributed backend.
    # The creator function is a lazy proxy — _C is not imported until
    # someone actually calls init_process_group(backend="spyreccl").
    try:
        import torch.distributed as dist

        def _create_spyre_ccl_backend(store, rank, size, timeout):
            # Ensure the Spyre runtime is initialized before the CCL
            # backend constructor accesses the runtime and default stream.
            if not torch.spyre.is_initialized():
                torch.spyre._impl._lazy_init()
            from torch_spyre._C import createSpyreCCLBackend

            return createSpyreCCLBackend(store, rank, size, timeout)

        dist.Backend.register_backend(
            DISTRIBUTED_BACKEND_NAME,
            _create_spyre_ccl_backend,
            devices=[DEVICE_NAME],
        )
    except ImportError:
        pass

    # Register Spyre Profiler
    try:
        import torch.profiler

        _orig_init = torch.profiler.profile.__init__

        def _init_with_spyre_profiler(self, *args, **kwargs):
            try:
                import torch_spyre._C  # noqa: F401
            except ImportError:
                pass
            torch.profiler.profile.__init__ = _orig_init
            return _orig_init(self, *args, **kwargs)

        torch.profiler.profile.__init__ = _init_with_spyre_profiler
    except ImportError:
        pass

    # Set correct state for dynamo to support eager ops
    import torch._dynamo.config

    # Increasing the default number of graphs from 8 to 1024
    # to have enough cache space for all eager ops
    # You'll get recursion errors if this is exceeded
    torch._dynamo.config.recompile_limit = 1024
    # A second, independent cap that dynamo checks before the per-op limit
    # above, so at its default of 256 it caps the cache whatever
    # recompile_limit says.
    torch._dynamo.config.accumulated_recompile_limit = 1024

    # torch keeps these for this thread only, so a worker thread that compiles would
    # run without them.
    from torch_spyre._thread_config import set_for_all_threads

    set_for_all_threads(
        torch._dynamo.config, ("recompile_limit", "accumulated_recompile_limit")
    )

    # Report recompiles that break a declared range (TORCH_SPYRE_RECOMPILE_CHECK).
    from torch_spyre._inductor.recompile_check import install_recompile_check

    install_recompile_check()

    _orig_isAllocatorInitialized = torch._C._accelerator_isAllocatorInitialized

    def _patched_isAllocatorInitialized():
        try:
            return _orig_isAllocatorInitialized()
        except RuntimeError as e:
            if "not a DeviceAllocator" in str(e):
                return False
            raise
            return False

    torch._C._accelerator_isAllocatorInitialized = _patched_isAllocatorInitialized

    # set the default backend debugging to quiet
    # enable these if you would like to see runtime/compiler logging
    os.environ.setdefault("TORCH_SENDNN_LOG", "CRITICAL")
    os.environ.setdefault("DT_DEEPRT_VERBOSE", "-1")
    os.environ.setdefault("DTLOG_LEVEL", "error")

    # Enable spyre code with symbolic args by default
    os.environ.setdefault("BUNDLE_SYMBOLIC_ARGS", "1")

    _maybe_start_runtime_early()


# Keep this last: the module is complete, so a load torch asked for during
# ``import torch`` above can run now (see _autoload()).
_initializing = False
if _autoload_deferred:
    _load(log_failure=False)
elif torch._C._get_privateuse1_backend_name() == DEVICE_NAME:
    # A deferred load failed earlier in this process. Python then dropped
    # torch_spyre from sys.modules, so this import runs the module again, but
    # torch's one-time autoload hook has already run, and the failed load had
    # already registered the device with torch. Without this check the import
    # would return quietly with the backend half set up. In the torch-first
    # order, torch calls _autoload() only after this line has run, when the
    # backend is not renamed yet. A retry after a failure in that order is
    # not supported either: the failure makes ``import torch`` itself fail,
    # and torch_spyre stays cached with _autoload._ran set.
    #
    # The first failure is chained on, because its traceback may never have
    # been printed: a caller such as ``try: import torch_spyre`` /
    # ``except ImportError:`` swallows it.
    _first_error = getattr(torch, _LOAD_ERROR_ATTR, None)
    _message = (
        "torch_spyre failed to load earlier in this process and cannot be "
        "loaded again; restart the interpreter."
    )
    if _first_error is not None:
        _message += " The error that made it fail is shown above."
    raise ImportError(_message) from _first_error
