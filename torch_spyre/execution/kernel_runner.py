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

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch_spyre._C import (
    SymbolicArg,
    SymbolicArgKind,
    launch_jobplan,
    prepare_kernel,
    register_kernel_provenance,
)
from torch_spyre._inductor.codegen.compute_ops import SymbolKind
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.kernel_provenance import KernelProvenanceDescriptor
from torch_spyre._inductor.profiler_event import (
    format_kernel_provenance_event_name,
)
from torch_spyre.profiler._ffdc import (
    CATEGORY_RUNTIME_LAUNCH,
    CATEGORY_UNIMPLEMENTED,
    with_ffdc,
)

logger = get_inductor_logger("kernel_runner")


def check_indirect_index_bounds(
    index: torch.Tensor, size: int, kernel_name: str
) -> None:
    """Raise IndexError if a value in ``index`` is outside ``[0, size)``.

    The generated wrapper calls this before launching a kernel that gathers
    or scatters through ``index``. The device does not bounds-check indirect
    addresses, so an out-of-range value faults it and leaves the stream in an
    error state (issue #6763). Negative values are rejected too: the compiled
    path does not wrap them. The check runs on a host copy because Spyre has
    no integer min/max reduction (issue #6878). That copy waits for all queued
    device work, so an index uploaded from the CPU and not written since uses
    the range recorded at upload instead (record_uploaded_index_range).
    """
    if index.numel() == 0:
        return
    known = _uploaded_range(index)
    if known is not None:
        lo, hi = known
    else:
        host = index.detach().cpu()
        lo, hi = int(host.min()), int(host.max())
    if lo < 0 or hi >= size:
        bad = hi if hi >= size else lo
        raise IndexError(
            f"index {bad} is out of bounds for dimension with size {size} "
            f"[kernel {kernel_name}]"
        )


# Value range of each integer tensor uploaded from the CPU, keyed by its
# storage, so every view of the same memory sees it (inference-mode views have
# no ``_base``): {data_ptr: (weakref, {(offset, numel): (lo, hi, version)})}.
# Writes to a Spyre tensor other than an upload drop its storage's entries
# (forget_uploaded_range): compiled kernels that mutate a graph input,
# device-to-device copies (which every eager in-place op ends in) and fills.
# The version counter guards a non-inference tensor as well; vLLM serves in
# inference_mode, where tensors have none (version None).
_uploaded_ranges: dict[int, tuple[StorageWeakRef, dict]] = {}
_RANGE_DTYPES = (torch.int32, torch.int64)
_MAX_RANGE_NUMEL = 1 << 20  # index tensors are small; skip bulk uploads


def _regions(t: torch.Tensor, create: bool = False) -> dict | None:
    """The recorded regions of ``t``'s storage, dropping a freed storage's."""
    storage = t.untyped_storage()
    ptr = storage.data_ptr()
    entry = _uploaded_ranges.get(ptr)
    if entry is not None and entry[0].expired():
        del _uploaded_ranges[ptr]
        entry = None
    if entry is None:
        if not create:
            return None
        entry = _uploaded_ranges[ptr] = (StorageWeakRef(storage), {})
    return entry[1]


def record_uploaded_index_range(src: torch.Tensor, dst: torch.Tensor) -> None:
    """Remember the value range of ``src`` for ``dst`` after a host-to-Spyre
    copy, so a bounds check of ``dst`` needs no device-to-host copy."""
    regions = _regions(dst, create=True)
    assert regions is not None  # create=True always returns a dict
    start, end = dst.storage_offset(), dst.storage_offset() + dst.numel()
    for key in [k for k in regions if start < k[0] + k[1] and k[0] < end]:
        del regions[key]  # overwritten, at least in part
    if (
        src.dtype in _RANGE_DTYPES
        and src.numel() <= _MAX_RANGE_NUMEL
        and dst.is_contiguous()
    ):
        lo, hi = torch.aminmax(src)
        # ``.to()`` fills a fresh tensor (version 0) and does not bump it;
        # copy_ bumps it after this copy returns. A fresh copy_ target is
        # thus recorded one short, and its check uses the device copy.
        version = None
        if not dst.is_inference():
            version = dst._version + (1 if dst._version else 0)
        regions[(start, dst.numel())] = (int(lo), int(hi), version)


def forget_uploaded_range(t: torch.Tensor) -> None:
    """Drop the recorded ranges of ``t``'s storage before a write to it."""
    _uploaded_ranges.pop(t.untyped_storage().data_ptr(), None)


def _uploaded_range(index: torch.Tensor) -> tuple[int, int] | None:
    """The recorded range of an upload that ``index`` lies within, if no
    write has touched its storage since."""
    regions = _regions(index)
    if not regions or not index.is_contiguous():
        return None
    start, end = index.storage_offset(), index.storage_offset() + index.numel()
    for (offset, numel), (lo, hi, version) in regions.items():
        if (
            offset <= start
            and end <= offset + numel
            and (version is None or version == index._version)
        ):
            return lo, hi
    return None


def _symbolic_arg(sk: SymbolKind, arg_offset: int) -> SymbolicArg:
    """The launch-time resolution of one bundle input_arg."""
    if sk.is_shard_kernel:
        # Core sk.core_idx's own shard of a sharded tensor (non-unified HBM).
        return SymbolicArg(
            kind=SymbolicArgKind.kShardAddress,
            tensor_id=sk.arg_index + arg_offset,
            dim_index=sk.core_idx,
            value=sk.offset,
            num_shards=sk.split_count,
        )
    if sk.is_loop_dimension:
        # The varying dimension behind a symbolic loop bound. The descriptor
        # stays invariant across launches; what varies is the value read through
        # it, which is the tensor's LOGICAL size along that dim. Under a
        # max-strided reservation (#5179) that is deliberately smaller than the
        # allocated extent, and reading the allocated one would run the maximum
        # number of trips on every call while appearing to work. The declared
        # contract rides along so the launch can refuse a size the bundle was
        # not built for, and so does whether the launch may cut this
        # dimension's correction upload to the trip count.
        return SymbolicArg(
            kind=SymbolicArgKind.kDimension,
            tensor_id=sk.arg_index + arg_offset,
            dim_index=sk.dim_index,
            granularity=sk.granularity,
            max_value=sk.max_value,
            outermost_loop=sk.outermost_loop,
        )
    return SymbolicArg(
        kind=SymbolicArgKind.kAddress, tensor_id=sk.arg_index + arg_offset
    )


class SpyreUnimplementedRunner:
    def __init__(self, name: str, op: str):
        self.kernel_name = name
        self.op = op

    @with_ffdc(CATEGORY_UNIMPLEMENTED, logger, code_dir_attr=None)
    def run(self, *args, **kwargs):
        raise RuntimeError(
            f"Invoked {self.kernel_name} which contains"
            f" unimplemented operation {self.op}"
        )


class SpyreFrontendOnlyRunner:
    """Stands in for a kernel whose backend compile was deliberately skipped.

    ``config.frontend_only`` stops a compile before the backend compiler, so there
    is no spyreCodeDir to prepare and nothing to launch. Failing at call time
    rather than at compile time is the point: the frontend runs to completion and
    is measured, and only an attempt to actually execute reports the gap.
    """

    def __init__(self, name: str, code_dir: str):
        self.kernel_name = name
        self.code_dir = code_dir
        self.profiler_event_name = None

    # No @with_ffdc, unlike every other runner here: this failure is the mode
    # working as asked, not a first failure worth capturing diagnostics for.
    def run(self, *args, **kw_args):
        raise RuntimeError(
            f"{self.kernel_name} was compiled with TORCH_SPYRE_FRONTEND_ONLY=1: "
            "the backend compiler never ran, so there is no kernel to launch. "
            f"Backend input was left in {self.code_dir}. Unset "
            "TORCH_SPYRE_FRONTEND_ONLY to produce a runnable kernel."
        )


class SpyreSDSCKernelRunner:
    """Kernel runner for a compiled SDSC bundle.

    The jobplan handle is initialised lazily on first call to :meth:`run`.
    This avoids calling ``prepare_kernel`` (which requires a live C++
    RuntimeContext) in the compiling process; the context is only guaranteed
    to be available on the process that actually launches the kernel.
    """

    def __init__(
        self,
        name: str,
        code_dir: str,
        kernel_provenance: KernelProvenanceDescriptor | None = None,
        symbol_kinds: list[SymbolKind] | None = None,
        sdsc_bundle_dir_prefix: str | None = None,
    ):
        self.kernel_name = name
        self.code_dir = code_dir
        self.kernel_provenance = kernel_provenance
        # Canonical symbol order returned by generate_bundle()
        self.symbol_kinds: list[SymbolKind] = (
            symbol_kinds if symbol_kinds is not None else []
        )
        self.profiler_event_name: str | None
        self.sdsc_bundle_dir_prefix = sdsc_bundle_dir_prefix or ""
        self._jobplan = None  # initialised lazily, not pickled

        if kernel_provenance is None:
            self.profiler_event_name = None
        else:
            self.profiler_event_name = format_kernel_provenance_event_name(
                kernel_provenance
            )
            # Rejection is intentionally fail-open: C++ warns and counts
            # conflicts while the key-bearing name remains the compatibility
            # join.
            register_kernel_provenance(
                self.profiler_event_name,
                list(kernel_provenance.debug_handle_ids),
            )

        # Build the SymbolicArg payload from the canonical symbol order
        # that generate_bundle() returned and stored on this runner.
        # symbol_kinds matches the MLIR input_arg slot order: pool first
        # (when frontend_pool_allocation is active), then kernel tensor
        # args in arg_index order. The payload is invariant across launches.
        if self.symbol_kinds:
            if self.symbol_kinds[0].is_pool:
                # call_kernel prepends the pool tensor to args, so it sits at
                # args[0].  Kernel tensor arg_indices are 0-based among kernel
                # tensors only, so add 1 to account for the pool.
                self._symbolic_args: list[SymbolicArg] | None = (
                    [SymbolicArg(kind=SymbolicArgKind.kAddress, tensor_id=0)]
                ) + ([_symbolic_arg(sk, 1) for sk in self.symbol_kinds[1:]])
            else:
                # No pool param — arg_index maps directly to args position.
                self._symbolic_args = [_symbolic_arg(sk, 0) for sk in self.symbol_kinds]
        else:
            self._symbolic_args = None

    @property
    def jobplan(self):
        if self._jobplan is None:
            logger.debug(
                "Initialising jobplan for %s from %s", self.kernel_name, self.code_dir
            )
            # _lazy_init() ensures the C++ RuntimeContext is initialised before
            # prepare_kernel(), which calls into JobPlanBuilder/getDefaultStream().
            torch.spyre._impl._lazy_init()
            spyrecode_dir = self.code_dir + "/spyreCodeDir"
            with torch.profiler.record_function(f"prepare_kernel:{self.kernel_name}"):
                if self.profiler_event_name is None:
                    self._jobplan = prepare_kernel(
                        spyrecode_dir,
                        sdsc_bundle_dir_prefix=self.sdsc_bundle_dir_prefix,
                    )
                else:
                    self._jobplan = prepare_kernel(
                        spyrecode_dir,
                        profiler_event_name=self.profiler_event_name,
                        sdsc_bundle_dir_prefix=self.sdsc_bundle_dir_prefix,
                    )
        return self._jobplan

    @with_ffdc(CATEGORY_RUNTIME_LAUNCH, logger)
    def run(self, *args):
        logger.info("RUN: %s %s", self.kernel_name, self.code_dir)
        with torch.profiler.record_function(f"launch_jobplan:{self.kernel_name}"):
            if self._symbolic_args is not None:
                launch_jobplan(self.jobplan, args, self._symbolic_args)
            else:
                launch_jobplan(self.jobplan, args)
