# Copyright 2025 The Torch-Spyre Authors.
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


from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Mapping
import dataclasses
import functools
import math
import threading
from typing import Any, Literal, Sequence

from sympy import Symbol, Expr, Function, Integer, sympify
from sympy.core.parameters import global_parameters
from torch_spyre._C import DataFormats, ElementArrangement
import torch
from torch_spyre import _C

from .constants import IDENTITY_OP
from .optimizer.work_division import CoreDivision


LX_RELAYOUT_INFO_KEY = "lx_relayout_certified"


class IndirectAccess(Function):
    """Sympy function: IndirectAccess(tensor_name) — runtime index read from that tensor at the current iteration point.

    Used in TensorArg.device_coordinates to encode indirect access: as a coordinate of an
    input arg (gather) or an output arg (scatter).
    IndexedBase was not used because sympify('arg1_1[i]') fails: the parser reconstructs
    arg1_1 as a Symbol, and Symbol.__getitem__ raises TypeError.
    """

    @classmethod
    def eval(cls, name):  # noqa: ARG003
        return None  # keep unevaluated


# Bounded so that a long-lived process compiling many shapes cannot grow it
# without limit; a Granite 3.3 8B start parses about 105 distinct strings.
@functools.lru_cache(maxsize=4096)
def _cached_sympify(text: str, flags: tuple[bool, bool, bool]) -> Any:
    # ``flags`` only keys the cache: sympify reads the same global parameters
    # (evaluate, distribute, exp_is_pow), and each one changes its result.
    return sympify(text)


def wrapper_sympify(a: Any, *args: Any, **kwargs: Any) -> Any:
    """``sympify`` as imported by generated Spyre wrapper modules.

    The wrapper emits ``sympify('<expr>')`` for every index expression, and each
    load of a cached wrapper module re-parses those strings. A plain ``str``
    argument is parsed once per process and the parsed expression is shared;
    sympy expressions are immutable, so sharing them is safe. Anything else
    goes straight to ``sympy.sympify``.
    """
    if not args and not kwargs and type(a) is str:
        return _cached_sympify(
            a,
            (
                global_parameters.evaluate,
                global_parameters.distribute,
                global_parameters.exp_is_pow,
            ),
        )
    return sympify(a, *args, **kwargs)


# --- Source-to-kernel provenance schema -------------------------------------
# These dataclasses live here with the other IR-op schema types; the logic that
# builds them from Inductor IR lives in ``provenance.py``. They serialize into
# the current OpSpec/SuperDSC JSON path, with field names lined up to MLIR
# location attributes so the future KTIR (MLIR) migration is a low-friction
# serializer change rather than a redesign.


@dataclasses.dataclass(frozen=True)
class SourceLoc:
    """Structured source location attached to provenance handles.

    Serialized into the current OpSpec/SuperDSC JSON path; the field names
    mirror MLIR ``FileLineColRange`` (start/end line and column) so a future
    KTIR (MLIR) migration maps 1:1 rather than requiring a reshape.
    """

    file: str
    start_line: int
    start_col: int = 0
    end_line: int | None = None
    end_col: int | None = None

    def to_str(self) -> str:
        return f"{self.file}:{self.start_line}:{self.start_col}"

    def to_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)


ProvenanceTransformKind = Literal[
    "rewrite", "fusion", "decomposition", "clone", "remap"
]


@dataclasses.dataclass(frozen=True)
class ProvenanceTransform:
    """One structured lower-IR transformation in a provenance history.

    ``kind`` identifies the rewrite shape (for example ``fusion`` or
    ``decomposition``); ``pass_name`` and optional ``reason`` are deliberately
    separate so the record maps cleanly to MLIR location metadata.

    Histories are immutable tuples so reconstructed buffers cannot accidentally
    share and mutate provenance state.
    """

    kind: ProvenanceTransformKind
    pass_name: str
    reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "pass_name": self.pass_name,
            "reason": self.reason,
        }


@dataclasses.dataclass(frozen=True)
class DebugHandle:
    """Source-to-kernel provenance handle.

    Nestable to map onto MLIR locations: ``NameLoc(aten_op) -> SourceLoc``,
    ``fused_from -> FusedLoc``, and ``ir_chain -> CallSiteLoc`` lineage.
    ``transform_history`` retains structured lower-IR rewrite metadata rather
    than overloading one scalar fusion label.

    A ``None`` ``source`` or ``aten_op`` is a *normal, expected* value, not a
    missing-data error: when an op fuses origins from several distinct source
    lines there is no single honest headline, so both are set to ``None`` and the
    full set is preserved in ``fused_from``. Consumers should fall back to
    ``fused_from`` rather than treating a null headline as an error.
    """

    id: int
    source: SourceLoc | None
    aten_op: str | None
    ir_chain: tuple[str, ...]
    fused_from: tuple["DebugHandle", ...] = ()
    transform_history: tuple[ProvenanceTransform, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            # id is serialized as a string: a 63-bit value exceeds JS
            # Number.MAX_SAFE_INTEGER (2**53-1), and JSON.parse would round it to
            # float64 before a consumer could act. The dataclass field stays int
            # for the MLIR/protobuf mapping (a separate serializer).
            "id": str(self.id),
            "source": self.source.to_dict() if self.source is not None else None,
            "aten_op": self.aten_op,
            "ir_chain": list(self.ir_chain),
            "fused_from": [h.to_dict() for h in self.fused_from],
            "transform_history": [t.to_dict() for t in self.transform_history],
        }


class CoreAssignment(ABC):
    """How physical cores take the slices of a ``CoreDivision``: the
    strategy an :class:`AssignedCoreDivision` derives its owner expressions
    with."""

    @abstractmethod
    def owners(self, division: CoreDivision, num_cores: int) -> dict[Symbol, Expr]:
        """The slice of each entry of ``division`` that core ``core_id`` owns,
        over ``num_cores`` physical cores."""


@dataclasses.dataclass(frozen=True)
class RadixAssignment(CoreAssignment):
    """Cores count through the slices of ``order``, its first loop fastest
    (``core_mapping.core_to_slice_mapping``). ``contiguous`` names one loop of
    ``order`` to count first instead, so that its slices land on adjacent
    cores."""

    order: tuple[Symbol, ...]
    contiguous: Symbol | None = None

    def owners(self, division: CoreDivision, num_cores: int) -> dict[Symbol, Expr]:
        # core_mapping imports this module.
        from .core_mapping import core_to_slice_mapping

        splits = division.by_symbol()
        return core_to_slice_mapping(
            self.order,
            tuple(int(splits.get(symbol, 1)) for symbol in self.order),
            num_cores,
            contiguous_dim=(
                None if self.contiguous is None else self.order.index(self.contiguous)
            ),
        )


@dataclasses.dataclass(frozen=True)
class PartitionAssignment(CoreAssignment):
    """Each slice of the loops in ``order`` is owned by one contiguous group of
    ``num_cores // slices`` cores, the first loop of ``order`` varying fastest
    (``core_mapping.derive_partition_mapping``). A loop that is not in
    ``order`` has one slice, which every core owns."""

    order: tuple[Symbol, ...]

    def owners(self, division: CoreDivision, num_cores: int) -> dict[Symbol, Expr]:
        # core_mapping imports this module.
        from .core_mapping import derive_partition_mapping

        splits = division.by_symbol()
        mapping = derive_partition_mapping(
            self.order,
            tuple(int(splits[symbol]) for symbol in self.order),
            num_cores,
        )
        return {symbol: mapping.get(symbol, Integer(0)) for symbol in splits}


@dataclasses.dataclass(frozen=True)
class ExplicitAssignment(CoreAssignment):
    """The owner expression of each loop, as given. For an ownership that no
    other assignment derives: one read back from a physical view, composed with
    another (a fused or realigned loop), or restricted to some of its loops."""

    slots: tuple[tuple[Symbol, Expr], ...]

    def owners(self, division: CoreDivision, num_cores: int) -> dict[Symbol, Expr]:
        return dict(self.slots)


@dataclasses.dataclass(frozen=True)
class AssignedCoreDivision:
    """A core division committed to cores: a tensor's ownership, expressed in
    operation-loop symbols.

    ``division`` gives each loop its split count; ``work_slices`` reads it by
    loop symbol. An ownership committed on an op has a count for every loop of
    the op, 1 included. One read from a physical view has only the loops that
    divide the tensor. ``assignment`` is how the cores take those slices, and
    ``core_id_to_work_slice`` is what it derives: for each loop, the slice that
    core ``core_id`` owns. Both mappings have the same symbol keys.
    ``num_cores`` is the physical domain of that mapping; ``None`` means the
    product of the split counts, and it can exceed that product when several
    cores own the same slice."""

    division: CoreDivision
    assignment: CoreAssignment
    num_cores: int | None = None

    @classmethod
    def create(
        cls,
        work_slices: Mapping[Symbol, int],
        core_id_to_work_slice: Mapping[Symbol, Expr],
        num_cores: int | None = None,
    ) -> AssignedCoreDivision:
        """The ownership that symbol-keyed split counts and owner expressions
        describe, with an :class:`ExplicitAssignment`."""
        return cls(
            CoreDivision.create(work_slices),
            ExplicitAssignment(tuple(core_id_to_work_slice.items())),
            num_cores,
        )

    @functools.cached_property
    def work_slices(self) -> dict[Symbol, int]:
        """Each loop's split count, keyed by its symbol. Every read returns the
        same dict, so it must not be changed."""
        return self.division.by_symbol()

    @functools.cached_property
    def core_id_to_work_slice(self) -> dict[Symbol, Expr]:
        """The slice of each loop that core ``core_id`` owns, as the assignment
        derives it, once. Every read returns the same dict, so it must not be
        changed."""
        return self.assignment.owners(self.division, self.physical_core_count)

    @property
    def physical_core_count(self) -> int:
        """Physical core domain over which the owner expressions are defined."""

        return (
            self.num_cores
            if self.num_cores is not None
            else math.prod(int(split) for split in self.work_slices.values())
        )

    def same_ownership(self, other: object) -> bool:
        """Whether both values assign every physical core the same slice.

        Structural equality remains the dataclass value-syntax comparison.
        Ownership decisions use this evaluated comparison instead, so equivalent
        SymPy spellings compare equal. Unsplit dimensions do not describe
        ownership and are ignored.
        """

        if not isinstance(other, AssignedCoreDivision):
            return False
        key = self.ownership_key
        return key is not None and key == other.ownership_key

    @functools.cached_property
    def ownership_key(self) -> tuple | None:
        """This division's :func:`~.core_mapping.ownership_key`, computed once."""
        # core_mapping imports this module.
        from .core_mapping import ownership_key

        return ownership_key(
            self.work_slices, self.core_id_to_work_slice, self.physical_core_count
        )

    def remap_symbols(
        self, symbol_mapping: dict[Symbol, Symbol]
    ) -> AssignedCoreDivision:
        """Return this ownership expressed in remapped loop symbols."""

        return AssignedCoreDivision.create(
            {
                symbol_mapping.get(dim, dim): split
                for dim, split in self.work_slices.items()
            },
            {
                symbol_mapping.get(dim, dim): sympify(slot).xreplace(symbol_mapping)
                for dim, slot in self.core_id_to_work_slice.items()
            },
            num_cores=self.num_cores,
        )

    def to_core_slices(self, num_cores: int) -> dict[str, dict[str, int]]:
        """Expand symbolic ownership into DeepTools' per-core slice map."""

        if num_cores <= 0:
            raise ValueError(f"physical core count must be positive, got {num_cores}")
        core_id = Symbol("core_id")
        result = {}
        for core in range(num_cores):
            slots = {}
            for dim, expression in self.core_id_to_work_slice.items():
                value = sympify(expression).xreplace({core_id: Integer(core)})
                if value.free_symbols or value.is_integer is not True:
                    raise ValueError(
                        f"core {core} owns non-integral {dim} slot {value}"
                    )
                slot = int(value)
                split = self.work_slices[dim]
                if not 0 <= slot < split:
                    raise ValueError(
                        f"core {core} owns invalid {dim} slot {slot} for split {split}"
                    )
                slots[str(dim)] = slot
            result[str(core)] = slots
        return result


@dataclasses.dataclass
class TensorArg:
    """
    A class representing a Tensor argument to an OpSpec

    Attributes:
        is_input: Is the Tensor used as an input to the operation?
        arg_index: The index of the Tensor in the argument array of the Kernel.
        device_dtype: The device dtype of the tensor elements.
        device_size: The device size (as per SpyreTensorLayout) of the Tensor
        device_coordinates: The sympy Exprs that describe how elements in the Tensor are accessed.
                Free variables in device_coordinates refer to entries in the OpSpec's iteration_space.
        stride_map: The ``stride_map`` of the SpyreTensorLayout the coordinates were
                derived from: each device dim's host stride, 0 for a dim holding no
                host elements.  ``None`` when the arg was not built from a layout.
        allocation: dict tagging where this Tensor's data lives. Mirrors
                layout.allocation and carries exactly one of three
                mutually-exclusive keys:
                - "hbm": graph input/output or fallback-kernel input/output,
                  addressed directly in HBM.
                - "lx": placed in on-chip LX scratchpad by LX planning
                  (scratchpad/allocator.py).
                - "hbm_pool": intermediate that didn't fit in LX, bump-
                  allocated into the off-chip HBM intermediates segment by
                  hbm_pool_planning.py. See
                  docs/source/compiler/hbm_pool_planning.md.
        device_tile_advance_expr: This arg's own device-*element*-offset sympy.Expr for one
            unit step of each tiled Inductor iteration symbol (d0, d1, ...), built by
            SpyreKernel._index_tile_advance from the coefficient of each loop's
            variable in the access's index: one term per nesting level, in that
            level's own symbol, reprojected to
            device-element space via views.tiling_expr_to_device_expr, and summed into a
            single combined Expr. This is the sole tile-advance mechanism. ``None`` for
            ops in no counted loop.
        work_division: Optional tensor-specific ownership used when it differs
            from the operation's work division.
        kernel_local: True when nothing outside the kernel that produced this
            buffer reads it. The KTIR plan-time fuser deletes a producer op only
            for such a buffer; only the scheduler can see a buffer's users, so
            it is filled there and defaults to False.
        replicated_scalar: True when EVERY element of this buffer's device
            allocation holds the same value, so a reader may take any element
            and get the scalar. Only a producer knows this, which is why it
            travels here rather than being inferred: a degenerate buffer's
            shape does not say it -- a full reduction to a 0-dim tensor has the
            same one-stick, all-constant-coordinate description and holds the
            answer at lane 0 only, with partial sums in the other lanes.
            Set for ``spyre.constant`` buffers, whose whole stick is covered by
            one MEMORY_FILL (``spyre_constant_tensor`` -> ``spyre_fill_tensor``),
            and False everywhere else. The KTIR emitter reads it to widen a
            scalar operand's read to its whole stick; see ``_reads_every_lane``.
        non_unified_shard_bytes: Device bytes of one shard when the tensor is
            sharded storage (core c reads or writes only chunk c, through its
            own start address, ``nonUnifiedAllocInHBM_``; see sharded_hbm.py);
            0 for ordinary storage. Checked against the real tensor at launch.
        non_unified_shard_dim: The iteration-space symbol of the shard dim of
            this tensor's sharding, when the tensor is sharded storage; None
            otherwise. The sharded planner pins the work split on the shard
            dim, and the codegen guard (``verify_non_unified_split``) checks
            the committed split against this symbol, so a later pass that
            re-divides the op on any other dim is rejected. Derived from the
            tensor's placement against the same iteration space the SDSC is
            emitted from (Inductor mints fresh index symbols per trace, so a
            symbol captured at planning time can be renamed by scheduling);
            the SDSC layer maps it to the emitted dim label alongside every
            other symbol.
        non_unified_offset_bytes: Device bytes from the start of each core's
            chunk to the start of its read, when the tensor is sharded
            storage read as a box (an in-graph slice on non-shard dims; see
            ``sharded_hbm.shard_box_offset_bytes``); 0 otherwise. The same on
            every core: each chunk holds its shard in one layout.
        mask_value: value to be used for coordinate masking, if not None
    """

    is_input: bool
    arg_index: int
    device_dtype: DataFormats
    device_size: list[int]
    device_coordinates: list[Expr]
    allocation: dict[str, Any]
    name: str | None = None
    device_tile_advance_expr: Expr | None = None
    element_arrangement: ElementArrangement = dataclasses.field(
        default_factory=lambda: ElementArrangement.STANDARD
    )
    work_division: AssignedCoreDivision | None = None
    kernel_local: bool = False
    replicated_scalar: bool = False
    non_unified_shard_bytes: int = 0
    non_unified_shard_dim: Symbol | None = None
    non_unified_offset_bytes: int = 0
    stride_map: list[int] | None = None
    mask_value: float | None = None


def is_lx_relayout_identity(
    op: str,
    args: Sequence[TensorArg],
    op_info: dict[str, Any] | None = None,
    completed_producer_cores: Sequence[int] = (),
) -> bool:
    """A planner-certified LX identity moving between different owners.

    A completed-reduction copy names the cores that hold its source values in
    ``completed_producer_cores``. Those cores, not the two ownerships alone, tell
    the shuffle which data moves, so the ownerships may be equal.
    """

    if not op_info or not op_info.get(LX_RELAYOUT_INFO_KEY):
        return False
    if op != IDENTITY_OP or len(args) != 2:
        raise ValueError("certified LX relayout must be a two-argument identity")
    source, destination = args
    if "lx" not in source.allocation or "lx" not in destination.allocation:
        raise ValueError("certified LX relayout lost an LX allocation")
    if source.work_division is None or destination.work_division is None:
        raise ValueError("certified LX relayout lost a tensor work division")
    if not completed_producer_cores and source.work_division.same_ownership(
        destination.work_division
    ):
        raise ValueError("certified LX relayout ownership collapsed")
    return True


@dataclasses.dataclass
class OpSpec:
    """
    A class representing a single operation to perform on the device

    Attributes:
        op: The name of the operation.
        is_reduction: Is the operation a reduction?
        iteration_space: The iteration space of the operation. The values are tuples of (range, work_division).
        core_id_to_work_slice: The final core assignment derived from the
            aligned iteration space. Codegen serializes this mapping but does
            not choose or reconstruct it.
        args: The input and output arguments to the operation.
        op_info: A dictionary of auxiliary information whose content is operation-specific.
        tiled_symbols: Per-loop-level iteration-space symbols, innermost first.
            ``tiled_symbols[0]`` lists the symbols tiled by the innermost enclosing
            loop; ``tiled_symbols[1]`` lists those tiled by the next-outer loop; etc.
            Empty for ops not inside any loop.
            **Invariant:** every enclosing loop level must have an entry, even if
            empty (``[]``).  An empty entry means the op is loop-invariant at that
            level.  This keeps level indices aligned with nesting depth so that
            ``compile_op_spec``'s reversal maps each level to the correct
            ``loop_var_depth`` index in ``_collect_affine_maps``.
            The unroller reads ``tiled_symbols[0]`` at each level and removes it
            from the list after processing, leaving outer-level entries intact.
            The bundle path (compile_op_spec / generate_sdsc) reverses this list to
            outermost-first and builds per-level affine.apply stride maps, mapping
            each level's strides to the correct loop variable by explicit index.
        tiled_symbol_trip_counts: Maps each symbol appearing in tiled_symbols
            to its own nesting level's trip count (LoopMember.loop_count
            for that level). Used by SDSC codegen to compute each tiled
            tensor's full pre-tiling extent as
            (per-unit-step device element advance) * trip_count, without
            needing a separately tracked full-extent field on TensorArg.
            Only correct when a symbol belongs to exactly one nesting level
            -- a symbol tiled at more than one level has no single trip
            count this field could hold, so this is scoped to the common
            one-level-per-symbol case -- empty for non-tiled ops.
    """

    op: str
    is_reduction: bool
    iteration_space: dict[Symbol, tuple[Expr, int]]
    args: Sequence[TensorArg]
    op_info: dict[str, Any]
    tiled_symbols: list[list[Symbol]] = dataclasses.field(default_factory=list)
    core_id_to_work_slice: dict[Symbol, Expr] | None = None
    tiled_symbol_trip_counts: dict[Symbol, int] = dataclasses.field(
        default_factory=dict
    )
    # Full logical output ranges of the write/reduction node (NCHW for pools),
    # including unit dims.  Distinct from the squeezed, permuted iteration_space:
    # pool codegen derives which dim roles survived (and the channel count) from
    # these live ranges rather than a lowering-time size snapshot.  None when the
    # node exposes no data.ranges.
    node_output_ranges: tuple[Expr, ...] | None = None
    debug_handle: DebugHandle | None = None
    # Producer cores holding finished reduction values. Other producer cores
    # must not be exposed as holders to the ordinary LX copy machinery.
    completed_producer_cores: tuple[int, ...] = ()
    # Each source core's position in its reduction, from 0, one entry per source
    # core. The core at the last position of its group is the one finishing core
    # of the group, so validation can prove ``completed_producer_cores``.
    completed_reduction_positions: tuple[int, ...] = ()


# --- Module-level constant tensor cache --------------------------------------
#
# LRU cache for Spyre constant tensors to avoid redundant tensor creation across
# multiple forward passes. Uses OrderedDict for least-recently-used eviction
# with a maximum size limit to bound memory usage.
#
# Thread-safe for concurrent inference workloads.
#
_CACHE_MAX_SIZE = 1000  # Maximum number of cached constants (~128KB)
_CONSTANT_TENSOR_CACHE: OrderedDict[tuple, torch.Tensor] = OrderedDict()
_CACHE_LOCK = threading.Lock()


def clear_constant_tensor_cache():
    """Clear the constant tensor cache.

    Should be called when:
    - Running torch.compiler.reset() to ensure test isolation
    - Manually reclaiming device memory
    - Starting a new inference session with different constants

    Example:
        >>> torch.compiler.reset()
        >>> clear_constant_tensor_cache()  # Clear Spyre constants
    """
    _CONSTANT_TENSOR_CACHE.clear()


@dataclasses.dataclass
class UnimplementedOp:
    op: str


@dataclasses.dataclass(frozen=True)
class CountSource:
    """Where a loop reads its trip count from device memory at run time.

    The count stays in device memory, so the host never needs to see it. It is
    an FP32 value holding a whole number of trips. Only a count stored in the
    bundle's pool is supported for now, as the first value of a stick, typically
    written by an earlier op in the same bundle. The code that builds a
    CountSource checks that stick alignment from the count buffer's layout.

    Plain integers only, so the record survives the generated-code round trip.

    Attributes:
        pool_offset: Byte offset of the count in the bundle's pool.
        max_value: Largest count that can be read. The loop is planned for this
            many trips, so it equals the owning ``LoopSpec.count``.
        granularity: A number the count is always a multiple of.
        outer_strides: Bytes the count moves per trip of each enclosing loop,
            outermost first, one per enclosing loop. Empty reads one count for
            every trip (as in decode). Prefill's expert loop over its tile loop
            is ``(128,)``: one stick per expert, ``pool_offset + 128 * e``.
            Under a chunk loop as well, ``(E * 128, 128)`` reads chunk b,
            expert e at ``pool_offset + E*128 * b + 128 * e``. A 0 keeps the
            count fixed across that loop.
    """

    pool_offset: int
    max_value: int
    granularity: int = 1
    outer_strides: tuple[int, ...] = ()


@dataclasses.dataclass
class LoopSpec:
    """A counted loop whose body is a sequence of ops, possibly nested.

    Attributes:
        count: Trip count of the loop. May be a symbolic shape expression.
        body: The operations to execute each iteration. Each element may be
            an OpSpec, UnimplementedOp, or a nested LoopSpec.
        count_symbol_bounds: For a symbolic ``count``, the ``(max_value,
            tile_size)`` of each symbol in it, keyed by name. Resolved by the
            scheduler while the ShapeEnv exists and carried from there, because
            codegen also runs in a reload phase where it is gone. Empty for a
            concrete count.
        count_symbol_sources: For a symbolic ``count``, the ``(arg_index,
            dim_index)`` each symbol's value is read from at launch, keyed by
            name. Resolved during kernel codegen, where the launch argument
            ordering is still live. A symbol that cannot be placed is left out,
            and bundle generation then refuses to declare a parameter for it.
        count_from_buffer: When set, the loop runs as many trips as a count
            read from device memory right before the loop starts. ``count``
            then stays the static maximum, so every pass that reads it is
            unchanged. None for every other loop.
        pending_count_source: Compile time only. The ``(LoopCountSource,
            enclosing induction variables)`` pair ``SpyreKernel.counted_loop``
            records before pooling has placed the count buffer;
            ``scheduler.resolve_count_sources`` turns it into
            ``count_from_buffer`` and clears it. Always None in a finished
            kernel: codegen refuses a loop that still has one.

    Each OpSpec in the body carries its own ``tiled_symbols`` list identifying
    which of its iteration-space symbols are tiled by the loop that directly
    contains it.  The unroller reads these per-op symbols rather than a shared
    list, so ops with different iteration-space layouts in the same loop are
    each advanced by the correct stride.
    """

    count: Expr
    # list[OpSpec | UnimplementedOp | LoopSpec], typed as Any to accommodate
    # the two distinct UnimplementedOp types (op_spec vs spyre_kernel).
    body: list[Any]
    count_symbol_bounds: dict[str, tuple[int, int]] = dataclasses.field(
        default_factory=dict
    )
    count_symbol_sources: dict[str, tuple[int, int]] = dataclasses.field(
        default_factory=dict
    )
    count_from_buffer: CountSource | None = None
    pending_count_source: tuple | None = dataclasses.field(
        default=None, repr=False, compare=False
    )


def walk_loop_specs(specs):
    """Every LoopSpec in a spec tree, outer before inner.

    Lives here rather than in either consumer because kernel codegen and bundle
    generation both walk the same tree for the same reason, and a second copy is
    a second thing to keep in step.
    """
    for spec in specs:
        if isinstance(spec, LoopSpec):
            yield spec
            yield from walk_loop_specs(spec.body)


def spyre_constant_tensor(const_val, device, dtype=torch.float16):
    """Create or retrieve a cached constant tensor for Spyre device.

    Uses module-level LRU cache that persists across forward passes with a
    maximum size limit (default: 1000 entries, ~128KB). Least-recently-used
    entries are automatically evicted when the cache exceeds the limit.

    For test isolation, call clear_constant_tensor_cache() after
    torch.compiler.reset().

    WARNING: Returns a shared tensor that MUST NEVER be mutated in-place.

    The returned tensor is reused across multiple calls with matching
    (value, device, dtype). In-place mutation would corrupt all callers.

    Inductor enforces immutability via:
      - SpyreConstantFallback's buffer in V.graph.never_reuse_buffers, so no
        later buffer or kernel output takes its storage
      - SpyreConstantFallback.get_mutation_names() == []
      - SpyreConstantFallback.should_allocate() == False, so Inductor never
        allocates a buffer of its own for the cached tensor

    Any pass that modifies this contract MUST update this function.

    Args:
        const_val: Scalar constant value
        device: Target device (e.g., "spyre", "cpu", or torch.device(...))
        dtype: Data type (default: torch.float16)

    Returns:
        Immutable constant tensor (DO NOT MUTATE)

    Note:
        For non-Spyre devices (e.g., CPU), uses standard torch.tensor path
        without caching as these tensors are cheap to create.

        float(const_val) makes NaN values always miss the cache because
        float('nan') != float('nan'). This is intentional - it falls back to
        creating a fresh tensor for each NaN request rather than attempting
        cache matching.
    """
    # Normalize device to torch.device object if string is passed
    if isinstance(device, str):
        device = torch.device(device)

    # For non-Spyre devices (e.g., CPU), use standard PyTorch path without caching
    if device.type != "spyre":
        return torch.tensor(const_val, dtype=dtype).to(device)

    # Create cache key with normalized device (device.type, device.index)
    device_key = (device.type, device.index)
    cache_key = (float(const_val), device_key, dtype)

    # Thread-safe cache lookup and insertion with LRU eviction
    with _CACHE_LOCK:
        if cache_key in _CONSTANT_TENSOR_CACHE:
            # Cache hit: move to end (most recently used)
            _CONSTANT_TENSOR_CACHE.move_to_end(cache_key)
            return _CONSTANT_TENSOR_CACHE[cache_key]

        # Cache miss: create new tensor with device-side fill
        t = torch.empty((), dtype=dtype, device=device)
        _C.fill_tensor(t, float(const_val))

        _CONSTANT_TENSOR_CACHE[cache_key] = t

        # Evict least-recently-used entries if over limit
        while len(_CONSTANT_TENSOR_CACHE) > _CACHE_MAX_SIZE:
            _CONSTANT_TENSOR_CACHE.popitem(last=False)  # Remove oldest (LRU)

        return t


# Smallest coordinate buffer built, in elements.  Growth starts here and
# doubles, so every cached length is a whole number of sticks at either served
# width and a shorter request slices out of one without narrowing a stick.  Set
# above one stick because a coordinate is small next to what reads it: 256
# elements is 512 bytes at fp16, and starting there spares the doublings a mask
# of ordinary extent would otherwise walk through on its first pass.
_ARANGE_SEED_LEN = 256

# Longest coordinate kept, per form.  A cached buffer lives for the process, so
# without a bound one long request would pin its memory for good.  A longer
# coordinate is assembled in the graph from the bound's, so it is never
# requested here (``_arange_ramp`` in decompositions.py).  The
# column is the costly form: a ``[N, 1]`` buffer spends a whole stick on each
# element (128 bytes), against 2 or 4 for the ramp.  Its readers are mask rows,
# which float16 and bfloat16 tile into blocks of at most 1024, so a few blocks'
# worth covers them; the ramp's bound is 4 MB at float32.  Both are a seed
# multiple by a power of two, so growth by doubling lands on them exactly.
_ARANGE_MAX_LEN = {False: 1 << 20, True: 1 << 13}

# One entry per (device, dtype, form), each holding the longest coordinate built
# so far, up to its form's ``_ARANGE_MAX_LEN``.  Requests shorter than that are
# served as slices, so an entry only ever grows: a coordinate buffer is a
# prefix of every longer one, which a per-length cache cannot exploit.  The
# ramp and the column are kept apart so a plain ``arange`` never builds the
# costlier column.
_ARANGE_TENSOR_CACHE: dict[tuple, tuple[int, torch.Tensor]] = {}


def clear_arange_tensor_cache():
    """Release every cached coordinate buffer.

    Companion to ``clear_constant_tensor_cache`` for test isolation: a cached
    coordinate outlives ``torch.compiler.reset()`` the same way a scalar
    constant does.
    """
    _ARANGE_TENSOR_CACHE.clear()


def _build_arange_tensor(length, device, dtype, column):
    host = torch.arange(length, dtype=dtype)
    if column:
        host = host.unsqueeze(-1).clone()
    return host.to(device)


def spyre_arange_tensor(length, device, dtype=torch.float16, column=False):
    """A cached coordinate of ``length``: the ramp, or a mask's row coordinate.

    ``column=False`` gives the ``[length]`` ramp ``[0, length)``; ``column=True``
    gives the ``[length, 1]`` form ``out[i][0] = i``.  The column is a distinct
    buffer rather than a view of the ramp because a ``[N]`` vector admits exactly
    one device layout (stick on its only dim), leaving ``ramp[:, None]`` against
    ``ramp[None, :]`` with no feasible assignment.

    WARNING: returns a view of a buffer shared across every forward pass, which
    MUST NEVER be mutated in place.  Inductor upholds this via
    ``SpyreArangeFallback``'s buffer in ``V.graph.never_reuse_buffers``, so no
    later buffer or kernel output takes its storage, its empty
    ``get_mutation_names()``, and ``should_allocate() == False``, so Inductor
    never allocates a buffer of its own for it; any pass that changes that
    contract must update this function.

    The slice is taken here rather than left to the caller because
    ``SpyreArangeFallback`` declares its device layout from the requested
    length, so the result must be exactly that long while the buffer behind it
    may be longer.  Slicing the column's leading dim keeps its trailing stick
    dim whole.

    Each form keeps only its longest request, up to ``_ARANGE_MAX_LEN``, and a
    shorter one is served as a slice of it.  A request past that bound is
    refused: the decomposition assembles a longer coordinate on device instead.
    """
    if isinstance(device, str):
        device = torch.device(device)
    if device.type != "spyre":
        # Reached only from generated wrapper code, which emits the device the
        # node was laid out for.
        raise ValueError(f"spyre_arange_tensor requires a spyre device, got {device}")

    length = int(length)
    column = bool(column)
    max_len = _ARANGE_MAX_LEN[column]
    if length > max_len:
        raise ValueError(
            f"spyre_arange_tensor serves at most {max_len} elements, got {length}"
        )

    cache_key = ((device.type, device.index), dtype, column)

    with _CACHE_LOCK:
        cached = _ARANGE_TENSOR_CACHE.get(cache_key)

    if cached is None or cached[0] < length:
        # Build outside the lock: the host arange and the H2D copy are the
        # expensive part and need no exclusion, and a duplicate build on a race
        # is wasteful but correct.
        grown = _ARANGE_SEED_LEN
        while grown < length:
            grown *= 2
        entry = (grown, _build_arange_tensor(grown, device, dtype, column))

        with _CACHE_LOCK:
            cached = _ARANGE_TENSOR_CACHE.get(cache_key)
            if cached is None or cached[0] < grown:
                # A shorter entry is replaced rather than kept: any slice already
                # handed out keeps its own reference, so the old buffer lives
                # exactly as long as it is still read.
                _ARANGE_TENSOR_CACHE[cache_key] = entry
                cached = entry

    return cached[1][:length]


def find_unimplemented(specs: list) -> UnimplementedOp | None:
    """Return the first UnimplementedOp in specs (recursing into LoopSpec), or None."""
    for entry in specs:
        if isinstance(entry, UnimplementedOp):
            return entry
        if isinstance(entry, LoopSpec):
            found = find_unimplemented(entry.body)
            if found is not None:
                return found
    return None


def format_op_spec_list(specs: list, indent: int = 0) -> str:
    """Format an op spec list for structured logging output.

    Uses an explicit stack to avoid recursion-depth issues with deeply
    nested LoopSpecs.
    """
    lines: list[str] = []
    stack: list[tuple[list, int, int]] = [(specs, indent, 0)]
    while stack:
        current_specs, cur_indent, idx = stack.pop()
        if idx >= len(current_specs):
            continue
        # Push remainder back for later processing.
        stack.append((current_specs, cur_indent, idx + 1))
        item = current_specs[idx]
        prefix = "  " * cur_indent
        if isinstance(item, LoopSpec):
            lines.append(f"{prefix}LoopSpec(count={item.count})")
            lines.append(f"{prefix}  body=[")
            # Push a sentinel to close the body bracket after children.
            stack.append(([_LoopClose(prefix)], cur_indent, 0))
            # Push the body for processing at deeper indent.
            stack.append((item.body, cur_indent + 2, 0))
        elif isinstance(item, OpSpec):
            it_space_str = ", ".join(
                f"{k}: ({v[0]}, {v[1]})" for k, v in item.iteration_space.items()
            )
            lines.append(
                f"{prefix}OpSpec(op={item.op!r}, "
                f"is_reduction={item.is_reduction}, "
                f"iteration_space={{{it_space_str}}})"
            )
            for arg in item.args:
                lines.append(
                    f"{prefix}  TensorArg("
                    f"{'input' if arg.is_input else 'output'}, "
                    f"arg_index={arg.arg_index}, "
                    f"device_size={arg.device_size}, "
                    f"device_coordinates={arg.device_coordinates}, "
                    f"device_tile_advance_expr={arg.device_tile_advance_expr}, "
                    f"allocation={arg.allocation})"
                )
            if item.tiled_symbols:
                lines.append(f"{prefix}  tiled_symbols={item.tiled_symbols}")
        elif isinstance(item, UnimplementedOp):
            lines.append(f"{prefix}UnimplementedOp(op={item.op!r})")
        elif isinstance(item, _LoopClose):
            lines.append(f"{item.prefix}  ]")
        else:
            lines.append(f"{prefix}{item!r}")
    return "\n".join(lines)


class _LoopClose:
    """Sentinel used by format_op_spec_list to emit closing brackets."""

    __slots__ = ("prefix",)

    def __init__(self, prefix: str):
        self.prefix = prefix
