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
    index: torch.Tensor,
    size: int,
    kernel_name: str,
    access: tuple[tuple[int, ...], tuple[int, ...], int] | None = None,
) -> None:
    """Raise IndexError if a value the kernel reads from ``index`` is outside
    ``[0, size)``.

    The generated wrapper calls this before launching a kernel that gathers
    or scatters through ``index``. The device does not bounds-check indirect
    addresses: an out-of-range value reads or writes outside the indexed
    tensor, which faults the device and leaves the stream in an error state
    (issue #6763).

    ``access`` is the kernel's ``(sizes, strides, offset)`` read pattern into
    ``index``'s flat storage. Only those elements are checked: a kernel that
    reads ``idx[:n]`` must not be rejected for values past ``n``, which are
    often padding. The pattern is applied to the host copy, so no extra
    device op runs.

    The check copies ``index`` to the host. It stays on the host because
    Spyre has no integer min/max reduction; an on-device compare-and-``any``
    measured 3-10x slower than the copy for index tensors of 32-1024 elements.

    Negative values are rejected too. Python-style wrapping (``-1`` meaning
    the last row) is not applied on the compiled path, so a negative index
    would address memory before the start of the tensor.
    """
    if index.numel() == 0:
        return
    host = index.detach().to("cpu").contiguous().reshape(-1)
    if access is not None:
        sizes, strides, offset = access
        host = host.as_strided(sizes, strides, offset)
        if host.numel() == 0:
            return
    lo = int(host.min())
    hi = int(host.max())
    if lo >= 0 and hi < size:
        return
    bad = hi if hi >= size else lo
    hint = (
        " (negative indices are not supported by compiled Spyre gather/scatter)"
        if bad < 0
        else ""
    )
    raise IndexError(
        f"index {bad} is out of bounds for dimension with size {size}{hint} "
        f"[kernel {kernel_name}]"
    )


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
        # not built for.
        return SymbolicArg(
            kind=SymbolicArgKind.kDimension,
            tensor_id=sk.arg_index + arg_offset,
            dim_index=sk.dim_index,
            granularity=sk.granularity,
            max_value=sk.max_value,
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
