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

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

from torch._inductor.dependencies import MemoryDep
from torch._inductor.ir import (
    ComputedBuffer,
    ExternKernel,
    InputBuffer,
    MutationLayoutSHOULDREMOVE,
    NopKernel,
    Operation,
    Pointwise,
    Reduction,
    Scatter,
)

from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.loop_node import LoopCarryRecord
from torch_spyre._inductor.pass_utils import (
    _is_matmul_op,
    is_cpu_host_buffer,
    indirect_store_entry_syms,
    is_scan,
    op_read_writes,
)
from torch_spyre._inductor.work_division import Axis, CoreDivision, op_axes

if TYPE_CHECKING:
    from torch._inductor.ir import Buffer

    from torch_spyre._inductor.optimizer.hardware import OpFactory


@dataclass(eq=False, kw_only=True)
class OpNode(ABC):
    """What every node has. Never instantiated: every node is a concrete subclass.

    ``matches`` tests an IR op with the predicates codegen uses; ``from_ir`` reads
    the node from it.
    """

    name: str  # the op's buffer name in the GraphLowering
    layout: FixedTiledLayout | None

    @classmethod
    @abstractmethod
    def matches(cls, op: "Operation | Buffer") -> bool: ...

    @classmethod
    @abstractmethod
    def from_ir(cls, op: "Operation | Buffer", factory: "OpFactory") -> "OpNode": ...


def _tiled_layout_or_none(op: "Operation | Buffer") -> FixedTiledLayout | None:
    layout = op.maybe_get_layout()
    return layout if isinstance(layout, FixedTiledLayout) else None


@dataclass(eq=False, kw_only=True)
class InputNode(OpNode):
    @classmethod
    def matches(cls, op: "Operation | Buffer") -> bool:
        return isinstance(op, InputBuffer)

    @classmethod
    def from_ir(cls, op: "Operation | Buffer", factory: "OpFactory") -> "InputNode":
        return cls(name=op.get_name(), layout=_tiled_layout_or_none(op))


def is_loop_carry_update(op: "Operation | Buffer") -> bool:
    """Whether a loop carry names ``op`` as the update that writes its storage."""
    record = getattr(op, "_loop_carry_record", None)
    return isinstance(record, LoopCarryRecord) and record.update_name == op.get_name()


def _is_unmodelled_mutation(op: "Operation | Buffer") -> bool:
    """An in-place write that is neither a loop-carry update nor a scatter."""
    return (
        isinstance(op, ComputedBuffer)
        and isinstance(op.layout, MutationLayoutSHOULDREMOVE)
        and not isinstance(op.data, Scatter)
        and not is_loop_carry_update(op)
    )


@dataclass(eq=False, kw_only=True)
class OpaqueNode(OpNode):
    """An op the solve does not plan: its output stays in HBM."""

    @classmethod
    def matches(cls, op: "Operation | Buffer") -> bool:
        return (
            isinstance(op, (ExternKernel, NopKernel))
            or (isinstance(op, ComputedBuffer) and op.is_no_op())
            or is_cpu_host_buffer(op)
            or _is_unmodelled_mutation(op)
        )

    @classmethod
    def from_ir(cls, op: "Operation | Buffer", factory: "OpFactory") -> "OpaqueNode":
        return cls(name=op.get_name(), layout=_tiled_layout_or_none(op))


def _memory_reads(op: ComputedBuffer) -> list[MemoryDep]:
    return [dep for dep in op_read_writes(op).reads if isinstance(dep, MemoryDep)]


def _write(op: ComputedBuffer) -> MemoryDep:
    (write,) = op_read_writes(op).writes
    assert isinstance(write, MemoryDep)
    return write


@dataclass(eq=False, kw_only=True)
class ComputeNode(OpNode):
    """An op that runs. Never instantiated; each subclass says which IR ops it
    represents (``matches``)."""

    axes: tuple[Axis, ...]
    core_division: CoreDivision | None = None
    # The factors each axis may take, ``None`` for an op with no work division.
    split_domain: dict[Axis, tuple[int, ...]] | None = None

    @classmethod
    def from_ir(cls, op: "Operation | Buffer", factory: "OpFactory") -> "ComputeNode":
        assert isinstance(op, ComputedBuffer)
        axes = op_axes(op)
        return cls(name=op.get_name(), layout=_tiled_layout_or_none(op), axes=axes)


@dataclass(eq=False, kw_only=True)
class PointwiseNode(ComputeNode):
    @classmethod
    def matches(cls, op: "Operation | Buffer") -> bool:
        return isinstance(op, ComputedBuffer) and isinstance(op.data, Pointwise)


@dataclass(eq=False, kw_only=True)
class ScanNode(PointwiseNode):
    """A prefix scan: it reads and writes as a pointwise op does."""

    @classmethod
    def matches(cls, op: "Operation | Buffer") -> bool:
        return is_scan(op)


@dataclass(eq=False, kw_only=True)
class MatmulNode(ComputeNode):
    @classmethod
    def matches(cls, op: "Operation | Buffer") -> bool:
        return isinstance(op, ComputedBuffer) and _is_matmul_op(op)


@dataclass(eq=False, kw_only=True)
class ReductionNode(ComputeNode):
    @classmethod
    def matches(cls, op: "Operation | Buffer") -> bool:
        return isinstance(op, ComputedBuffer) and isinstance(op.data, Reduction)


@dataclass(eq=False, kw_only=True)
class GatherNode(ComputeNode):
    @classmethod
    def matches(cls, op: "Operation | Buffer") -> bool:
        return (
            isinstance(op, ComputedBuffer)
            and isinstance(op.data, Pointwise)
            and any(dep.is_indirect() for dep in _memory_reads(op))
        )


@dataclass(eq=False, kw_only=True)
class ScatterNode(ComputeNode):
    # The axes that walk the index's entries. The write index lacks them, as it lacks
    # a reduction axis, but each entry writes a row of its own: no split of them
    # leaves partial results to combine.
    entry_axes: tuple[Axis, ...] = ()

    @classmethod
    def from_ir(cls, op: "Operation | Buffer", factory: "OpFactory") -> "ScatterNode":
        node = super().from_ir(op, factory)
        assert isinstance(node, ScatterNode) and isinstance(op, ComputedBuffer)
        entries = indirect_store_entry_syms(op)
        node.entry_axes = tuple(a for a in node.axes if a.symbol in entries)
        return node

    @classmethod
    def matches(cls, op: "Operation | Buffer") -> bool:
        return isinstance(op, ComputedBuffer) and isinstance(op.data, Scatter)
