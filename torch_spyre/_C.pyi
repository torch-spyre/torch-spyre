"""
Spyre C++ bindings
"""

from __future__ import annotations
import collections.abc
import torch
import typing

__all__: list[str] = [
    "AIUPTI_ACTIVITY_NAME_MAX_BYTES",
    "DataFormats",
    "JobPlan",
    "ElementArrangement",
    "SpyreStreamError",
    "SpyreDeviceState",
    "SpyreTensorLayout",
    "SymbolicArg",
    "SymbolicArgKind",
    "_SpyreStreamBase",
    "_resolve_symbolic_args",
    "_spyre_empty_sharded",
    "_spyre_is_replicated",
    "_spyre_is_sharded",
    "_spyre_mark_replicated",
    "_spyre_sharding_info",
    "current_stream",
    "default_stream",
    "get_device_state",
    "get_hazard_tracker_enabled",
    "get_stream_from_pool",
    "host_compute_stream",
    "host_compute_stream_by_id",
    "num_memory_domains",
    "set_current_stream",
    "stream_get_error",
    "stream_get_error_string",
    "synchronize",
    "as_strided_with_layout",
    "reinterpret_tensor_with_layout",
    "CompositeChunkInfo",
    "CompositeAddressHandle",
    "get_composite_address",
    "empty_with_layout",
    "copy_tensor",
    "copy_kv_page_raw",
    "fill_tensor",
    "encode_constant",
    "extract_kernel_provenance_key",
    "free_runtime",
    "get_device_dtype",
    "get_downcast_warning",
    "get_elem_in_stick",
    "get_reserved_dims",
    "get_spyre_tensor_layout",
    "get_device_size_in_bytes",
    "kernel_provenance_registry_stats",
    "launch_jobplan",
    "lookup_kernel_provenance",
    "prepare_kernel",
    "register_kernel_provenance",
    "set_downcast_warning",
    "set_spyre_tensor_layout",
    "spyre_empty_reserved",
    "spyre_empty_with_layout",
    "start_runtime",
    "to_with_layout",
    "PoolBackend",
    "PoolConfig",
    "PoolDescriptor",
    "PoolState",
    "PoolStatus",
    "SharedPool",
    "attach_pool",
    "create_pool",
    "destroy_pool",
    "detach_pool",
    "open_pool",
    "AttachResult",
    "SlotStatus",
    "SlotRef",
    "SlotUtilized",
    "SlotReservation",
    "PoolFull",
    "PoolUnavailable",
    "ChunkEntry",
    "SharedMetadata",
]

AIUPTI_ACTIVITY_NAME_MAX_BYTES: int

def _spyre_empty_sharded(
    size: collections.abc.Sequence[typing.SupportsInt],
    dtype: torch.dtype,
    shard_dim: typing.SupportsInt,
    num_shards: typing.SupportsInt,
    device: torch.device | None = None,
) -> torch.Tensor: ...
def _spyre_is_sharded(tensor: torch.Tensor) -> bool: ...
def _spyre_mark_replicated(tensor: torch.Tensor) -> None: ...
def _spyre_is_replicated(tensor: torch.Tensor) -> bool: ...
def _spyre_sharding_info(tensor: torch.Tensor) -> dict[str, object]: ...
def _correction_upload_stats() -> dict[str, int]: ...
def _correction_reads_inputs(hcm_json: str) -> list[bool]: ...

class _SpyreLayoutGuard:
    def __call__(self, tensor: torch.Tensor) -> bool: ...

def _spyre_layout_guard(tensor: torch.Tensor) -> _SpyreLayoutGuard | None:
    """
    The layout, storage offset, sharding and dynamic= reservation of a
    Spyre tensor, as a callable that is True for a tensor that matches
    them (or is not on Spyre). None for a tensor not on Spyre; raises
    for a Spyre tensor without a SpyreTensorLayout, a fake one included.
    """

def num_memory_domains() -> int: ...
def extract_kernel_provenance_key(event_name: str) -> str | None: ...
def kernel_provenance_registry_stats() -> dict[str, int]: ...
def lookup_kernel_provenance(key: str) -> list[str] | None: ...
def register_kernel_provenance(
    event_base_name: str, debug_handle_ids: collections.abc.Sequence[str]
) -> bool: ...

class DataFormats:
    """
    Members:

      SEN169_FP16

      IEEE_FP32

      INVALID

      SEN143_FP8

      SEN152_FP8

      SEN153_FP9

      SENINT2

      SENINT4

      SENINT8

      SENINT16

      SENINT24

      IEEE_INT64

      IEEE_INT32

      SENUINT32

      SENUINT2

      IEEE_FP16

      BOOL

      BFLOAT16

      SEN18F_FP24
    """

    BFLOAT16: typing.ClassVar[DataFormats]  # value = <DataFormats.BFLOAT16: 17>
    BOOL: typing.ClassVar[DataFormats]  # value = <DataFormats.BOOL: 16>
    IEEE_FP16: typing.ClassVar[DataFormats]  # value = <DataFormats.IEEE_FP16: 15>
    IEEE_FP32: typing.ClassVar[DataFormats]  # value = <DataFormats.IEEE_FP32: 1>
    IEEE_INT32: typing.ClassVar[DataFormats]  # value = <DataFormats.IEEE_INT32: 12>
    IEEE_INT64: typing.ClassVar[DataFormats]  # value = <DataFormats.IEEE_INT64: 11>
    INVALID: typing.ClassVar[DataFormats]  # value = <DataFormats.INVALID: 2>
    SEN143_FP8: typing.ClassVar[DataFormats]  # value = <DataFormats.SEN143_FP8: 3>
    SEN152_FP8: typing.ClassVar[DataFormats]  # value = <DataFormats.SEN152_FP8: 4>
    SEN153_FP9: typing.ClassVar[DataFormats]  # value = <DataFormats.SEN153_FP9: 5>
    SEN169_FP16: typing.ClassVar[DataFormats]  # value = <DataFormats.SEN169_FP16: 0>
    SEN18F_FP24: typing.ClassVar[DataFormats]  # value = <DataFormats.SEN18F_FP24: 18>
    SENINT16: typing.ClassVar[DataFormats]  # value = <DataFormats.SENINT16: 9>
    SENINT2: typing.ClassVar[DataFormats]  # value = <DataFormats.SENINT2: 6>
    SENINT24: typing.ClassVar[DataFormats]  # value = <DataFormats.SENINT24: 10>
    SENINT4: typing.ClassVar[DataFormats]  # value = <DataFormats.SENINT4: 7>
    SENINT8: typing.ClassVar[DataFormats]  # value = <DataFormats.SENINT8: 8>
    SENUINT2: typing.ClassVar[DataFormats]  # value = <DataFormats.SENUINT2: 14>
    SENUINT32: typing.ClassVar[DataFormats]  # value = <DataFormats.SENUINT32: 13>
    __members__: typing.ClassVar[
        dict[str, DataFormats]
    ]  # value = {'SEN169_FP16': <DataFormats.SEN169_FP16: 0>, 'IEEE_FP32': <DataFormats.IEEE_FP32: 1>, 'INVALID': <DataFormats.INVALID: 2>, 'SEN143_FP8': <DataFormats.SEN143_FP8: 3>, 'SEN152_FP8': <DataFormats.SEN152_FP8: 4>, 'SEN153_FP9': <DataFormats.SEN153_FP9: 5>, 'SENINT2': <DataFormats.SENINT2: 6>, 'SENINT4': <DataFormats.SENINT4: 7>, 'SENINT8': <DataFormats.SENINT8: 8>, 'SENINT16': <DataFormats.SENINT16: 9>, 'SENINT24': <DataFormats.SENINT24: 10>, 'IEEE_INT64': <DataFormats.IEEE_INT64: 11>, 'IEEE_INT32': <DataFormats.IEEE_INT32: 12>, 'SENUINT32': <DataFormats.SENUINT32: 13>, 'SENUINT2': <DataFormats.SENUINT2: 14>, 'IEEE_FP16': <DataFormats.IEEE_FP16: 15>, 'BOOL': <DataFormats.BOOL: 16>, 'BFLOAT16': <DataFormats.BFLOAT16: 17>, 'SEN18F_FP24': <DataFormats.SEN18F_FP24: 18>}
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt) -> None: ...
    def __int__(self) -> int: ...
    def __ne__(self, other: typing.Any) -> bool: ...
    def __repr__(self) -> str: ...
    def __setstate__(self, state: typing.SupportsInt) -> None: ...
    def __str__(self) -> str: ...
    def elems_per_stick(self) -> int: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class ElementArrangement:
    """
    Members:

      STANDARD

      DL16_TO_FP32

      QFP8CH

      EXX2

      QFP8WT
    """

    DL16_TO_FP32: typing.ClassVar[
        ElementArrangement
    ]  # value = <ElementArrangement.DL16_TO_FP32: 1>
    QFP8CH: typing.ClassVar[
        ElementArrangement
    ]  # value = <ElementArrangement.QFP8CH: 2>
    EXX2: typing.ClassVar[ElementArrangement]  # value = <ElementArrangement.EXX2: 3>
    FP32_TO_DL16: typing.ClassVar[
        ElementArrangement
    ]  # value = <ElementArrangement.FP32_TO_DL16: 4>
    QFP8WT: typing.ClassVar[
        ElementArrangement
    ]  # value = <ElementArrangement.QFP8WT: 5>
    STANDARD: typing.ClassVar[
        ElementArrangement
    ]  # value = <ElementArrangement.STANDARD: 0>
    __members__: typing.ClassVar[
        dict[str, ElementArrangement]
    ]  # value = {'STANDARD': <ElementArrangement.STANDARD: 0>, 'DL16_TO_FP32': <ElementArrangement.DL16_TO_FP32: 1>, 'QFP8CH': <ElementArrangement.QFP8CH: 2>, 'EXX2': <ElementArrangement.EXX2: 3>, 'QFP8WT': <ElementArrangement.QFP8WT: 5>}
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class SpyreTensorLayout:
    def __hash__(self) -> int: ...
    def __eq__(self, arg0: SpyreTensorLayout) -> bool: ...  # type: ignore[override]
    @typing.overload
    def __init__(
        self,
        host_size: collections.abc.Sequence[typing.SupportsInt],
        dtype: torch.dtype,
    ) -> None: ...
    @typing.overload
    def __init__(
        self,
        host_size: collections.abc.Sequence[typing.SupportsInt],
        host_strides: collections.abc.Sequence[typing.SupportsInt],
        dtype: torch.dtype,
        dim_order: collections.abc.Sequence[typing.SupportsInt],
        element_arrangement: ElementArrangement = ElementArrangement.STANDARD,
    ) -> None: ...
    @typing.overload
    def __init__(
        self,
        device_size: collections.abc.Sequence[typing.SupportsInt],
        stride_map: collections.abc.Sequence[typing.SupportsInt],
        device_dtype: DataFormats,
        valid_elements: dict[tuple[int, ...], int],
        element_arrangement: ElementArrangement = ElementArrangement.STANDARD,
    ) -> None: ...
    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...
    def elems_per_stick(self) -> int: ...
    def equals_ignoring_valid_elements(self, other: SpyreTensorLayout) -> bool: ...
    def with_element_arrangement(
        self, element_arrangement: ElementArrangement
    ) -> SpyreTensorLayout: ...
    @property
    def device_dtype(self) -> DataFormats: ...
    @property
    def device_size(self) -> list[int]: ...
    @property
    def element_arrangement(self) -> ElementArrangement: ...
    @property
    def stride_map(self) -> list[int]: ...
    @property
    def valid_elements(self) -> dict[tuple[int, ...], int]: ...

class _SpyreStreamBase:
    """
    C++ SpyreStream wrapper class.

    Represents a stream of execution on a Spyre device.
    """
    def synchronize(self) -> None:
        """Wait for all operations on this stream to complete"""
        ...

    def query(self) -> bool:
        """Check if all operations on this stream have completed"""
        ...

    def device(self) -> torch.device:
        """Get the device associated with this stream"""
        ...

    def id(self) -> int:
        """Get the stream ID"""
        ...

    def priority(self) -> int:
        """Get the stream priority"""
        ...

    def __repr__(self) -> str: ...

def get_stream_from_pool(device: torch.device, priority: int = 0) -> _SpyreStreamBase:
    """
    Get a stream from the pool for the specified device and priority.

    Args:
        device: The device for which to get a stream
        priority: Stream priority (lower = higher priority). Default: 0

    Returns:
        A SpyreStream object from the pool
    """
    ...

def current_stream(device: torch.device) -> _SpyreStreamBase:
    """
    Get the current stream for a device.

    Args:
        device: The device to query

    Returns:
        The current stream for the device
    """
    ...

def default_stream(device: torch.device) -> _SpyreStreamBase:
    """
    Get the default stream for a device.

    Args:
        device: The device to query

    Returns:
        The default stream (stream ID 0) for the device
    """
    ...

def set_current_stream(stream: _SpyreStreamBase) -> None:
    """
    Set the current stream for the stream's device.

    Args:
        stream: The stream to set as current
    """
    ...

def synchronize(device: torch.device | None = None) -> None:
    """
    Synchronize all streams on a device or all devices.

    Args:
        device: The device to synchronize. If None, synchronizes all devices.
    """
    ...

def as_strided_with_layout(
    arg0: torch.Tensor,
    arg1: tuple[int, ...],
    arg2: tuple[int, ...],
    arg3: typing.SupportsInt | None,
    arg4: SpyreTensorLayout,
) -> torch.Tensor: ...
def reinterpret_tensor_with_layout(
    arg0: torch.Tensor,
    arg1: tuple[int, ...],
    arg2: tuple[int, ...],
    arg3: typing.SupportsInt,
    arg4: SpyreTensorLayout,
) -> torch.Tensor: ...

class CompositeChunkInfo:
    """
    One device chunk of a composite address
    """
    @property
    def region_id(self) -> int: ...
    @property
    def offset(self) -> int: ...
    @property
    def size(self) -> int: ...
    @property
    def domain_id(self) -> int: ...

class CompositeAddressHandle:
    """
    Read-only handle over the device address backing a Spyre tensor's storage
    """
    @property
    def total_size(self) -> int:
        """
        Total physical (padded/tiled) byte size of the allocation
        """
    @property
    def num_chunks(self) -> int:
        """
        Number of device chunks the allocation spans
        """
    def chunks(self) -> list[CompositeChunkInfo]:
        """
        Per-chunk geometry, in order
        """
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...

def get_composite_address(tensor: torch.Tensor) -> CompositeAddressHandle:
    """
    Return a read-only handle over the device address backing a Spyre
    tensor's storage; the handle keeps that allocation alive
    """
    ...

def copy_tensor(
    self: torch.Tensor, dst: torch.Tensor, non_blocking: bool = False
) -> None:
    """
    Copy tensor

    Args:
        self or dst: one of that must be on spyre device
    """
    ...

def copy_kv_page_raw(
    cache: torch.Tensor,
    block_id: int,
    pool: SharedPool,
    slot_id: int,
    to_device: bool,
) -> None:
    """
    Copy one KV cache page between a shared pool slot and the device.

    The copy is byte-exact (no dtype or layout conversion) and blocks until
    the DMA finishes.

    Args:
        cache: the full KV cache on Spyre, slot-major, rank 4 and row-major
        block_id: index of the page to copy
        pool: attached SharedPool that holds the slot
        slot_id: slot to copy to or from
        to_device: True copies the slot into the page (H2D), False copies
            the page into the slot (D2H)
    """
    ...

def fill_tensor(self: torch.Tensor, value: float) -> torch.Tensor:
    """
    Fill a spyre tensor with a scalar value using device-side FillDMA.

    Args:
        self: the spyre tensor to fill (in-place)
        value: the fill value (converted to the tensor's dtype pattern)
    """
    ...

def empty_with_layout(
    arg0: tuple[int, ...],
    arg1: SpyreTensorLayout,
    arg2: torch.dtype | None,
    arg3: torch.device | None,
    arg4: bool | None,
    arg5: torch.memory_format | None,
) -> torch.Tensor: ...
def encode_constant(arg0: typing.SupportsFloat, arg1: DataFormats) -> int: ...
def free_runtime() -> None: ...
def get_device_dtype(arg0: torch.dtype) -> DataFormats: ...
def get_downcast_warning() -> bool:
    """
    Return whether downcast warnings are enabled.
    """

def get_elem_in_stick(arg0: torch.dtype) -> int: ...
def get_reserved_dims(
    tensor: torch.Tensor,
) -> dict[int, dict[str, int]] | None:
    """
    Return {dim: {'min', 'max', 'granularity'}} for a tensor.to(
    "spyre", dynamic=...) reservation, or None. Never raises, even
    for a non-Spyre tensor.
    """

@typing.overload
def get_device_size_in_bytes(layout: SpyreTensorLayout) -> int: ...
@typing.overload
def get_device_size_in_bytes(
    device_size: typing.Sequence[int], device_dtype: DataFormats
) -> int: ...
def get_spyre_tensor_layout(arg0: torch.Tensor) -> SpyreTensorLayout: ...

class SymbolicArgKind:
    """
    Members:

      kAddress

      kDimension

      kShardAddress
    """

    kAddress: typing.ClassVar[SymbolicArgKind]
    kDimension: typing.ClassVar[SymbolicArgKind]
    kShardAddress: typing.ClassVar[SymbolicArgKind]
    __members__: typing.ClassVar[dict[str, SymbolicArgKind]]
    def __eq__(self, other: typing.Any) -> bool: ...
    def __hash__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt) -> None: ...
    def __int__(self) -> int: ...
    def __repr__(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class SymbolicArg:
    kind: SymbolicArgKind
    value: int
    tensor_id: int
    dim_index: int
    num_shards: int
    granularity: int
    max_value: int
    outermost_loop: bool
    def __init__(
        self,
        kind: SymbolicArgKind,
        tensor_id: int,
        dim_index: int = -1,
        value: int = -1,
        num_shards: int = -1,
        granularity: int = -1,
        max_value: int = -1,
        outermost_loop: bool = False,
    ) -> None: ...
    def __repr__(self) -> str: ...

class JobPlan:
    """
    A torch-spyre internal container for executing a unit of work.

    Produced by prepare_kernel() and consumed by launch_jobplan().
    """
    def num_steps(self) -> int:
        """Get the number of steps in the JobPlan"""
        ...

    def job_allocation_size(self) -> int:
        """Get the size of the job allocation"""
        ...

    def get_step_type(self, idx: int) -> str:
        """Get the type of step at the given index (H2D, D2H, Compute, or HostCompute)"""
        ...

    def get_step_name(self, idx: int) -> str | None:
        """Get the profiler-visible name for a compute step, or None"""
        ...

    def get_step_stream_role(self, idx: int) -> str:
        """Get the stream role for the step at the given index.

        Returns "Prep" for steps routed to S_prep (host-compute stream 65)
        when SPYRE_HAZARD_TRACKER is on, or "Dev" for steps that run on the
        launch stream (S_dev, stream 0 by default).
        """
        ...

    def get_step_pipeline_barrier(self, idx: int) -> bool:
        """Get the pipeline_barrier flag for the step at the given index.

        True means the step issues a pipeline barrier before executing,
        ensuring strict in-order execution on its stream.  Every step in
        the split triple (HostCompute, H2D, Compute) carries True.
        """
        ...

def launch_jobplan(
    job_plan: JobPlan,
    args: collections.abc.Sequence[torch.Tensor],
    symbolic_args: list[SymbolicArg] = ...,
) -> None:
    """
    Launch a prepared JobPlan with the given tensor arguments.

    Args:
        job_plan: The JobPlan to execute
        args: Sequence of input/output tensors
        symbolic_args: Optional typed per-symbol payload. Defaults to empty.
    """
    ...

def prepare_kernel(
    spyrecode_dir: str,
    stream: _SpyreStreamBase | None = None,
    profiler_event_name: str | None = None,
    sdsc_bundle_dir_prefix: str | None = "",
) -> JobPlan:
    """
    Prepare a kernel from a SpyreCode directory and return a JobPlan.

    Args:
        spyrecode_dir: Path to the SpyreCode directory
        stream: Stream to use for initialization transfers.
            If None, uses the current stream. Defaults to None.
        profiler_event_name: Bounded base name for profiler-visible compute events.
            If None, uses the existing SpyreCode or directory-derived name.
        sdsc_bundle_dir_prefix: Prefix of the SDSC bundle directory.
            16 characters on the cached path (first 16 of the base32-encoded
            SHA-256 cache key), 8 hex characters on the no-cache/KTIR path
            (first 8 of the UUID). Emitted as ``args.sdsc_bundle_dir_prefix`` in
            profiler traces. Empty string disables registration. Defaults to "".

    Returns:
        Prepared JobPlan ready for execution
    """
    ...

def set_downcast_warning(arg0: bool) -> None:
    """
    Enable/disable downcast warnings for this process.
    """

def set_spyre_tensor_layout(arg0: torch.Tensor, arg1: SpyreTensorLayout) -> None: ...
def spyre_empty_reserved(
    size: tuple[int, ...],
    stride: tuple[int, ...],
    dtype: torch.dtype,
    dim: int,
    min_size: int,
    max_size: int,
    granularity: int,
) -> torch.Tensor:
    """
    Allocate a Spyre tensor whose physical layout/storage are sized for
    dim `dim` == `max_size`, while its logical (PyTorch-visible)
    size/stride stay at `size`/`stride`. `min_size`/`granularity` are
    stored on the tensor for the runtime resize_ guard to check. Backs
    tensor.to("spyre", dynamic={dim: {min, max, granularity}}).
    """

def spyre_empty_reserved_with_layout(
    size: tuple[int, ...],
    stride: tuple[int, ...],
    dtype: torch.dtype,
    device_layout: SpyreTensorLayout,
    dim: int,
    min_size: int,
    max_size: int,
    granularity: int,
) -> torch.Tensor:
    """
    spyre_empty_reserved with an explicit device layout. The layout
    describes the buffer at `max_size`: the reserved host dimension must
    occupy one whole device dimension, not the stick-elements one, with
    extent `max_size`. Backs tensor.to("spyre", dynamic={...},
    device_layout=...).
    """

def spyre_empty_with_layout(
    size: tuple[int, ...],
    stride: tuple[int, ...],
    dtype: torch.dtype,
    device_layout: SpyreTensorLayout,
    device: torch.device | None = None,
) -> torch.Tensor: ...

class SpyreStreamError:
    Success: typing.ClassVar[SpyreStreamError]  # value = <SpyreStreamError.Success: 0>
    Shutdown: typing.ClassVar[
        SpyreStreamError
    ]  # value = <SpyreStreamError.Shutdown: 1>
    __members__: typing.ClassVar[dict[str, SpyreStreamError]]
    def __eq__(self, other: typing.Any) -> bool: ...
    def __hash__(self) -> int: ...
    def __int__(self) -> int: ...
    def __repr__(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class SpyreDeviceState:
    Ok: typing.ClassVar[SpyreDeviceState]  # value = <SpyreDeviceState.Ok: 0>
    NotInitialized: typing.ClassVar[
        SpyreDeviceState
    ]  # value = <SpyreDeviceState.NotInitialized: 1>
    StreamError: typing.ClassVar[
        SpyreDeviceState
    ]  # value = <SpyreDeviceState.StreamError: 2>
    __members__: typing.ClassVar[dict[str, SpyreDeviceState]]
    def __eq__(self, other: typing.Any) -> bool: ...
    def __hash__(self) -> int: ...
    def __int__(self) -> int: ...
    def __repr__(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

def stream_get_error(stream: _SpyreStreamBase) -> SpyreStreamError: ...
def stream_get_error_string(error: SpyreStreamError) -> str: ...
def get_device_state() -> SpyreDeviceState: ...
def start_runtime() -> None: ...
def set_device(idx: int) -> None: ...
def current_device() -> int: ...
def get_hazard_tracker_enabled() -> bool:
    """Return True if SPYRE_HAZARD_TRACKER was set to a truthy value at startup.

    When True, SpyreStream::launch routes HostCompute steps to S_prep and
    Compute steps to S_dev (the two-stream split).  When False (the default),
    every step runs on S_dev.
    """
    ...

def to_with_layout(arg0: torch.Tensor, arg1: SpyreTensorLayout) -> torch.Tensor: ...
def host_compute_stream(device: torch.device) -> _SpyreStreamBase:
    """Get a host-compute stream for a device (round-robin across the pool).

    S_prep (stream ID 65 by default) is the stream that HostCompute steps are
    routed to when SPYRE_HAZARD_TRACKER is enabled.  Calling this repeatedly
    cycles through all host-compute streams and wraps back to the first.

    Args:
        device: The Spyre device to query.

    Returns:
        A _SpyreStreamBase for the next host-compute stream in the pool.
    """
    ...

def host_compute_stream_by_id(id: int, device: torch.device) -> _SpyreStreamBase:
    """Return the host-compute stream with the given stream ID.

    Args:
        id: The stream ID to look up (e.g. 65 for the default S_prep).
        device: The Spyre device that owns the stream.

    Returns:
        The _SpyreStreamBase whose id() == id.
    """
    ...

def _resolve_symbolic_args(
    tensors: list[torch.Tensor],
    symbolic_args: list[SymbolicArg],
) -> list[int]:
    """Test-only: resolve a symbolic_args payload to a list of address integers.

    Calls JobPlanStepHostCompute::resolveSymbolicArgs and returns one
    uintptr_t (CompositeAddress* cast) per resolved slot.  The same tensor
    always yields the same integer; a different tensor yields a different one,
    making ordering bugs directly visible as a mismatched int vector.

    Args:
        tensors: The tensor list to resolve addresses from.
        symbolic_args: The typed payload produced by the compiler.

    Returns:
        List of resolved address integers, one per symbolic_arg entry.
    """
    ...

class SharedPool:
    def slot_count(self) -> int: ...
    def slot_bytes(self) -> int: ...
    def name(self) -> str: ...
    def total_bytes(self) -> int: ...

class PoolBackend:
    HostDram: typing.ClassVar[PoolBackend]

class PoolState:
    Initializing: typing.ClassVar[PoolState]
    Ready: typing.ClassVar[PoolState]
    Destroying: typing.ClassVar[PoolState]

class PoolStatus:
    Ok: typing.ClassVar[PoolStatus]
    NotFound: typing.ClassVar[PoolStatus]
    AlreadyExists: typing.ClassVar[PoolStatus]
    Initializing: typing.ClassVar[PoolStatus]
    Destroying: typing.ClassVar[PoolStatus]
    PoolBusy: typing.ClassVar[PoolStatus]
    StaleGeneration: typing.ClassVar[PoolStatus]
    ConfigurationMismatch: typing.ClassVar[PoolStatus]
    ResourceError: typing.ClassVar[PoolStatus]

class PoolConfig:
    name: str
    backend: PoolBackend
    num_slots: int
    slot_bytes: int
    compatibility: bytes
    def __init__(
        self,
        name: str,
        num_slots: int,
        slot_bytes: int,
        backend: PoolBackend = ...,
        compatibility: bytes = ...,
    ) -> None: ...

class PoolDescriptor:
    @property
    def name(self) -> str: ...
    @property
    def generation(self) -> int: ...
    @property
    def state(self) -> PoolState: ...
    @property
    def config(self) -> PoolConfig: ...
    def __getstate__(self) -> tuple[typing.Any, ...]: ...
    def __setstate__(self, state: tuple[typing.Any, ...]) -> None: ...

def create_pool(config: PoolConfig) -> tuple[PoolStatus, PoolDescriptor | None]: ...
def open_pool(name: str) -> tuple[PoolStatus, PoolDescriptor | None]: ...
def destroy_pool(descriptor: PoolDescriptor) -> PoolStatus: ...
def attach_pool(
    descriptor: PoolDescriptor,
) -> AttachResult: ...
def detach_pool(pool: SharedPool) -> None: ...

class AttachResult:
    @property
    def status(self) -> PoolStatus: ...
    @property
    def pool(self) -> SharedPool | None: ...
    @property
    def metadata(self) -> SharedMetadata | None: ...

class SlotStatus:
    EMPTY: typing.ClassVar[SlotStatus]
    RESERVED: typing.ClassVar[SlotStatus]
    VALID: typing.ClassVar[SlotStatus]

class SlotRef:
    @property
    def pool_id(self) -> int: ...
    @property
    def slot_id(self) -> int: ...

class SlotUtilized:
    @property
    def slot(self) -> SlotRef: ...
    @property
    def status(self) -> SlotStatus: ...

class SlotReservation:
    @property
    def slot(self) -> SlotRef: ...
    @property
    def status(self) -> SlotStatus: ...
    @property
    def generation(self) -> int: ...

class PoolFull:
    @property
    def pool_id(self) -> int: ...

class PoolUnavailable:
    def __init__(self) -> None: ...

class ChunkEntry:
    def __init__(self, domain_id: int, size: int) -> None: ...
    @property
    def domain_id(self) -> int: ...
    @property
    def size(self) -> int: ...

# flex's ChunkSpan is a view, whereas Python receives and passes a list copy
ChunkSpan: typing.TypeAlias = list[ChunkEntry]

ClaimResponse: typing.TypeAlias = (
    SlotReservation | SlotUtilized | PoolFull | PoolUnavailable
)

class SharedMetadata:
    def claim(self, hash: int, pool_id: int) -> ClaimResponse: ...
    def publish(
        self,
        hash: int,
        pool_id: int,
        slot_id: int,
        generation: int,
        chunks: ChunkSpan = [],
    ) -> None: ...
    def abort(self, hash: int, pool_id: int, slot_id: int, generation: int) -> None: ...
    def lookup(self, hash: int) -> SlotRef | None: ...
    def chunk_desc_at(self, slot_id: int) -> ChunkSpan: ...
    def release_slot(self, slot_id: int) -> None: ...
    def evict(self, hash: int) -> bool: ...
