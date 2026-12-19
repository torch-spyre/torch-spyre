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

"""The program's ops as graph nodes. Each node is the box of the op's output."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar, TypeVar

from sympy import Symbol
from torch._inductor.ir import Buffer, ComputedBuffer, Operation, Reduction

from torch_spyre._inductor.constants import (
    BATCH_MATMUL_FP8_OP,
    BATCH_MATMUL_OP,
    CONV2D_FWD_OP,
    CONV_OPS,
    POOL_OPS,
)
from torch_spyre._inductor.optimizer.flags import Restriction
from torch_spyre._inductor.optimizer.graph import Box
from torch_spyre._inductor.pass_utils import (
    find_scan_var,
    indirect_forbidden_split_syms,
    indirect_index_entry_stick_sizes,
    is_index_masking_op,
    is_scan,
    is_topk,
    op_read_writes,
)

_T = TypeVar("_T")


def derived(derive: Callable[[], _T]) -> _T | Exception:
    """What ``derive`` finds, or the exception it raises. A rule that reads the
    field raises it then, when the function the rule replaced did, so making a
    node never raises where the old order did not."""
    try:
        return derive()
    except Exception as error:  # noqa: BLE001 -- re-raised by the rule
        return error


def known(value: _T | Exception) -> _T:
    """A ``derived`` field's value; raises the exception deriving it raised."""
    if isinstance(value, Exception):
        raise value
    return value


@dataclass
class OpNode(Box):
    """A graph input or an op of the program, as the box of its output. Never
    instantiated: every node is a concrete subclass, which
    :class:`~torch_spyre._inductor.optimizer.hardware.OpFactory` picks."""

    #: The work-division rules of ``optimizer/rules.py`` the op kind is held to.
    RESTRICTIONS: ClassVar[Restriction] = Restriction(0)


@dataclass
class InputNode(OpNode):
    """A graph input. As a box it is the input's LX clone, so every use of it is
    a read (``first_use_is_read``)."""


@dataclass
class ComputeNode(OpNode):
    """An op that runs as a Spyre kernel (a ``ComputedBuffer``)."""

    RESTRICTIONS: ClassVar[Restriction] = (
        Restriction.PADDED_REDUCTION_UNSPLIT
        | Restriction.QFP8WT_UNSPLIT
        | Restriction.INDIRECT_ACCESS
    )

    # Set from the op's IR by ``OpFactory.make``, each as ``derived`` returns it.
    # The iteration vars an indirect access keeps on one core: a shared table's
    # data dims and a partial index stick's entry dim.
    indirect_unsplit: frozenset[Symbol] | Exception = field(
        default=frozenset(), kw_only=True
    )
    # Elements per index stick of each index entry dim that divides by entries.
    index_entry_stick_sizes: dict[Symbol, int] | Exception = field(
        default_factory=dict, kw_only=True
    )

    @classmethod
    def matches(cls, op: Operation | Buffer) -> bool:
        """Whether ``op`` is of this class's kind."""
        return isinstance(op, ComputedBuffer)

    @classmethod
    def fields_from_ir(cls, op: ComputedBuffer) -> dict[str, Any]:
        """The fields ``op``'s IR sets, for ``OpFactory.make``."""
        return {
            "indirect_unsplit": derived(
                lambda: frozenset(indirect_forbidden_split_syms(op))
            ),
            "index_entry_stick_sizes": derived(
                lambda: indirect_index_entry_stick_sizes(op)
            ),
        }


@dataclass
class MatmulNode(ComputeNode):
    """A batched matmul: a reduction over K."""

    RESTRICTIONS: ClassVar[Restriction] = (
        ComputeNode.RESTRICTIONS | Restriction.ENCODED_K_UNSPLIT
    )

    @classmethod
    def matches(cls, op: Operation | Buffer) -> bool:
        return (
            isinstance(op, ComputedBuffer)
            and isinstance(op.data, Reduction)
            and op.data.reduction_type in (BATCH_MATMUL_OP, BATCH_MATMUL_FP8_OP)
        )


@dataclass
class TopKNode(ComputeNode):
    """A top-k: the search axes stay whole, and the output K axis splits only to
    factors that leave a core few enough results."""

    RESTRICTIONS: ClassVar[Restriction] = (
        ComputeNode.RESTRICTIONS | Restriction.TOPK_SPLITS
    )

    @classmethod
    def matches(cls, op: Operation | Buffer) -> bool:
        return isinstance(op, Operation) and is_topk(op)


@dataclass
class ScanNode(ComputeNode):
    """A prefix scan (an ``ir.Scan``): it carries state along the dim it scans."""

    RESTRICTIONS: ClassVar[Restriction] = (
        ComputeNode.RESTRICTIONS | Restriction.SCAN_AXIS_UNSPLIT
    )

    # The iteration var of the scanned dim, as ``derived`` returns it; None on a
    # node made with no IR.
    scan_var: Symbol | Exception | None = field(default=None, kw_only=True)

    @classmethod
    def matches(cls, op: Operation | Buffer) -> bool:
        return isinstance(op, Operation) and is_scan(op)

    @classmethod
    def fields_from_ir(cls, op: ComputedBuffer) -> dict[str, Any]:
        return {
            **super().fields_from_ir(op),
            "scan_var": derived(lambda: find_scan_var(op)),
        }


def _write_index_syms(op: ComputedBuffer) -> frozenset[Symbol] | None:
    """The vars of ``op``'s first write's index; None when it writes nothing."""
    writes = op_read_writes(op).writes
    if not writes:
        return None
    return frozenset(
        sym for sym in next(iter(writes)).index.free_symbols if isinstance(sym, Symbol)
    )


@dataclass
class KeepByIndexNode(ComputeNode):
    """A keep_by_index or mask_by_index: it keeps the values at K selected
    indices along a search axis."""

    RESTRICTIONS: ClassVar[Restriction] = (
        ComputeNode.RESTRICTIONS
        | Restriction.KEEP_BY_INDEX_K_SPLIT
        | Restriction.KEEP_BY_INDEX_SEARCH_UNSPLIT
        | Restriction.KEEP_BY_INDEX_ADJACENT_UNSPLIT
    )

    # The vars of the output's index, as ``derived`` returns them; None when the
    # op writes nothing, or on a node made with no IR.
    write_index_syms: frozenset[Symbol] | Exception | None = field(
        default=None, kw_only=True
    )

    @classmethod
    def matches(cls, op: Operation | Buffer) -> bool:
        return isinstance(op, Operation) and is_index_masking_op(op)

    @classmethod
    def fields_from_ir(cls, op: ComputedBuffer) -> dict[str, Any]:
        return {
            **super().fields_from_ir(op),
            "write_index_syms": derived(lambda: _write_index_syms(op)),
        }


def _conv_kernel_dims(op: ComputedBuffer) -> int:
    """How many of a forward conv's kernel dims are wider than one; 0 for any
    other windowed op."""
    assert isinstance(op.data, Reduction)
    if op.data.reduction_type != CONV2D_FWD_OP:
        return 0
    op_info = getattr(op.data, "op_info", None)
    conv_params = op_info.get("conv_params", {}) if isinstance(op_info, dict) else {}
    return sum(int(conv_params.get(name, 1)) > 1 for name in ("kernel_h", "kernel_w"))


@dataclass
class WindowedReductionNode(ComputeNode):
    """A pool or a convolution: a reduction over a kernel window that slides
    across the output's spatial dims."""

    RESTRICTIONS: ClassVar[Restriction] = (
        ComputeNode.RESTRICTIONS | Restriction.REDUCTION_WINDOW_UNSPLIT
    )

    # The op's reduction type (a pool or a conv); empty on a node made with no IR.
    reduction_type: str = field(default="", kw_only=True)
    # A forward conv's kernel dims wider than one, as ``derived`` returns them.
    kernel_dims: int | Exception = field(default=0, kw_only=True)

    @classmethod
    def matches(cls, op: Operation | Buffer) -> bool:
        return (
            isinstance(op, ComputedBuffer)
            and isinstance(op.data, Reduction)
            and op.data.reduction_type in POOL_OPS | CONV_OPS
        )

    @classmethod
    def fields_from_ir(cls, op: ComputedBuffer) -> dict[str, Any]:
        assert isinstance(op.data, Reduction)
        return {
            **super().fields_from_ir(op),
            "reduction_type": op.data.reduction_type,
            "kernel_dims": derived(lambda: _conv_kernel_dims(op)),
        }


@dataclass
class OpaqueNode(OpNode):
    """An op that is no ``ComputedBuffer`` (an extern kernel, a fallback): the
    solve has no kernel to divide, and its output has no device size."""


#: The kinds of compute op with rules of their own, each a ``ComputeNode``
#: subclass. No op matches two of them.
COMPUTE_KINDS: tuple[type[ComputeNode], ...] = (
    MatmulNode,
    TopKNode,
    ScanNode,
    KeepByIndexNode,
    WindowedReductionNode,
)
