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

import copy
import dataclasses
from dataclasses import dataclass, field
import itertools
import math
from collections import Counter
from typing import Any, Callable, NoReturn, Self, Sequence, Tuple, Union
from abc import ABC

import torch
import sympy

from torch_spyre._C import DataFormats, ElementArrangement, SpyreTensorLayout

from torch._inductor.scheduler import SchedulerNode
from torch._inductor.codegen.common import (
    CSEVariable,
    Kernel,
    REMOVED,
)
from torch_spyre._inductor.dtype_ops import DtypeOpTable
from torch._inductor.ir import ComputedBuffer, Pointwise, Operation
from torch._inductor.dependencies import MemoryDep, ReadWrites
from torch._inductor.ops_handler import DefaultHandler, StoreMode
from torch._inductor.utils import IndentedBuffer, sympy_index_symbol, sympy_subs
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import CeilDiv
from torch._inductor.virtualized import V


from .constants import (
    BATCH_MATMUL_OP,
    SPYRE_FP32_OPS,
    INT16_WORDS_KEY,
    SPYRE_INT16_OPS,
    SPYRE_I16_TO_FP32_OPS,
    SPYRE_BITWISE_OPS,
    check_bit_view,
    SPYRE_INT32_OPS,
    CONV_OPS,
    DEPTHWISE_CONV_REDUCTION_OPS,
    FLOAT32_EXACT_LIMIT,
    is_fp32_held_index,
    IDENTITY_OP,
    MATMUL_REDUCTION_OPS,
    NON_ZERO_POS_TO_IDX_OP,
    POOL_OPS,
    RESTICKIFY_OP,
    RESTICKIFY_SUPPORTED_DEVICE_DTYPES,
    SCAN_OPS,
    SEGMENT_OFFSETS,
    TWO_INPUT_REDUCTION_OPS,
    SHUFFLE_OP,
    STAGGERED_EAS,
    TOPK_OPS,
)
from . import config as _spyre_config
from .core_mapping import (
    PerCoreView,
    derive_operation_mapping,
    finalize_tensor_work_divisions,
    matmul_reduction_dim,
    remap_work_division,
    split_reduction_dim,
    work_division_from_view,
)
from .device_agnostic import device_expr
from .errors import Unsupported
from .lx_read_contracts import (
    LocalReadEmission,
    has_partial_read,
    normalize_local_read as normalize_local_lx_subrange,
)
from .ir import FixedTiledLayout, SpyreConstantFallback
from .padding import write_group_elems
from .sharded_hbm import placement_of, shard_box_offset_bytes
from .scratchpad.lx_relayout import (
    materialized_lx_relayout_for_destination,
)
from .pass_counters import COUNTERS, TILE_ADVANCE_REFUSALS
from .pass_utils import (
    concretize_expr,
    declared_dims_in,
    finite_upper_or_none,
    op_read_writes,
    max_trip_count,
    require_declared_count,
    find_scan_var,
    symbolic_count_bounds,
    with_shape_env_replacements,
    iteration_space,
    iteration_space_with_splits,
    indirect_access_subs_from_kernel,
    indirect_index_entry_syms,
    indirect_index_range,
    input_layout_for_operation,
    is_k_fast_reduction,
    is_restickify_coords,
    restickify_sweep_dim,
    alignment_coordinates,
    loop_var_ranges_from_dim_hints,
    per_trip_index,
)
from .views import (
    align_tensors,
    stick_dims_from_size,
    tile_step_device_dim,
    tiling_expr_to_device_expr,
)
from .logging_utils import get_inductor_logger
from .loop_facts import (
    _loop_coefficient,
    advancing_levels,
    enclosing_loops,
    is_looped,
    strict_loop_vars,
)
from .op_spec import (
    IndirectAccess,
    LX_RELAYOUT_INFO_KEY,
    LoopSpec,
    OpSpec,
    TensorArg,
    TensorWorkDivision,
    UnimplementedOp as OpSpecUnimplementedOp,
    format_op_spec_list,
    is_lx_relayout_identity,
    walk_loop_specs,
)
from .op_spec_validation import check_staggered_stick_reduction, validate_op_specs
from .provenance import build_debug_handle
from .padding import pad_iteration_space
import logging

logger = get_inductor_logger("spyre_kernel")

_ALL_EAS = frozenset({ElementArrangement.STANDARD, *STAGGERED_EAS})


class RValue(ABC):
    """
    An RValue is an expression that can appear on the right hand side of an assignment.
    """


@dataclass
class TensorAccess(RValue):
    name: str
    index: sympy.Expr
    layout: FixedTiledLayout


@dataclass
class Constant(RValue):
    value: Union[bool, float, int]
    dtype: torch.dtype


@dataclass
class PointwiseOp(RValue):
    op: str
    arguments: list[RValue]
    op_info: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReductionOp(RValue):
    op: str
    arguments: list[RValue]
    op_info: dict[str, Any] = field(default_factory=dict)


@dataclass
class UnimplementedOp(RValue):
    op: str


def _serialize_value(v):
    """Serialize a value for code generation, handling symbolic expressions.

    Produces valid Python source text that can appear in the generated kernel
    wrapper code.  All sympy expressions—including symbolic ones with free
    symbols—are concretized to Python ``int`` / ``float`` so the generated
    code never depends on sympy names (``Mul``, ``Float``, ``Pow``, etc.)
    being in scope.

    This is needed because ``op_info`` dicts may contain symbolic scalars
    (e.g. ``1.0 / s97``) that came from Inductor's symbolic analysis.
    """
    if isinstance(v, sympy.Integer):
        return repr(int(v))
    elif isinstance(v, sympy.Basic):
        # Concretize: first try direct float conversion for concrete numerics,
        # then fall back to substituting hints for symbolic expressions.
        if hasattr(v, "free_symbols") and v.free_symbols:
            # Substitute each symbol individually (guarding_hint_or_throw handles
            # simple Symbol lookups reliably), then evaluate.  This works for float
            # expressions like 1.0/s97 where a hint on the whole expression might
            # not handle the float division correctly.  This value is baked into
            # generated kernel source, so use the strict hint: resolve backed
            # symbols to their true value and raise on unbacked ones rather than
            # emitting an optimization fallback.
            subs = {
                s: V.graph.sizevars.guarding_hint_or_throw(s) for s in v.free_symbols
            }
            concrete = float(v.xreplace(subs))
            return repr(concrete)
        try:
            return repr(float(v))
        except (TypeError, ValueError):
            return repr(V.graph.sizevars.guarding_hint_or_throw(v))
    elif isinstance(v, dict):
        items = ", ".join(f"{repr(k)}: {_serialize_value(val)}" for k, val in v.items())
        return "{" + items + "}"
    else:
        return repr(v)


def _has_int32_operands(*operands: RValue) -> bool:
    """Whether the operands are loaded IEEE_INT32 tensors.

    The add/mul lowerings apply default type promotion, so int32 never meets
    another format here; a mix means that invariant was broken upstream.
    """
    kinds = [
        x.layout.device_layout.device_dtype if isinstance(x, TensorAccess) else None
        for x in operands
    ]
    if DataFormats.IEEE_INT32 not in kinds:
        return False
    if any(kind != DataFormats.IEEE_INT32 for kind in kinds):
        described = [
            str(kind) if kind is not None else f"non-tensor {type(x).__name__}"
            for kind, x in zip(kinds, operands)
        ]
        raise Unsupported(f"IEEE_INT32 operand mixed with other operands: {described}")
    return True


# Device formats of the dtypes in SPYRE_RAW_BITS_DTYPES, which a same-width view
# relabels an operand with. _LANE_BITS gives the formats a bitwise op takes.
_RAW_BITS_FORMATS = {
    torch.float32: DataFormats.IEEE_FP32,
    torch.int32: DataFormats.IEEE_INT32,
    torch.float16: DataFormats.SEN169_FP16,
    torch.int16: DataFormats.SENINT16,
}
# TODO: 16-bit lanes (int16, and fp16 data through an int16 view) need the
# backend compiler's SENINT16 restickify and identity; until then they raise.
_LANE_BITS = {
    DataFormats.IEEE_FP32: 32,
    DataFormats.IEEE_INT32: 32,
}


def _i16_to_fp32_format(is_input: bool) -> DataFormats:
    """The format an i16-to-fp32 op binds: int32 elements in, fp32 out."""
    return DataFormats.IEEE_INT32 if is_input else DataFormats.IEEE_FP32


def _require_bitwise_operands(op: str, *operands: RValue) -> None:
    """Refuse a bitwise op unless its operands are 32-bit tensors.

    A bitwise op only sees bits, so int32 and fp32 operands (through an int32
    view) mix freely. bool takes the logical ops in the decompositions.
    """
    # A Python scalar operand (x & 0x7FFFFFFF) arrives as a TensorAccess too:
    # split_multi_ops materializes the constant as a 0-dim buffer before codegen.
    kinds = [
        x.layout.device_layout.device_dtype if isinstance(x, TensorAccess) else None
        for x in operands
    ]
    widths = {_LANE_BITS.get(k) if k is not None else None for k in kinds}
    if None in widths or len(widths) != 1:
        # TODO: 8-bit integers and mixed formats have no device bitwise op;
        # 16-bit lanes wait on SENINT16 support (see _LANE_BITS).
        raise Unsupported(f"{op} on operands of formats {[str(k) for k in kinds]}")


def _shift_lane_bits(op: str, x: RValue) -> int:
    """The lane width a shift works on, refusing operands a bitwise op refuses."""
    _require_bitwise_operands(op, x)
    return _LANE_BITS[x.layout.device_layout.device_dtype]


def _shift_amount(amount: Union[int, RValue], lane_bits: int) -> int:
    """The constant amount of a shift, as the int the back end encodes."""
    value = amount.value if isinstance(amount, Constant) else amount
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value < lane_bits
    ):
        raise Unsupported(
            f"shift by {amount!r}: needs a constant int in [0, {lane_bits - 1}]"
        )
    return value


class SpyreOpFuncs:
    """
    Pointwise torch ops that are directly supported by the backend compiler for the Spyre device.

    Keep these methods sorted in alphabetical order!
    """

    @staticmethod
    def abs(x):
        return PointwiseOp("abs", [x])

    @staticmethod
    def add(a, b):
        if _has_int32_operands(a, b):
            return PointwiseOp("addi32toi32", [a, b])
        return PointwiseOp("add", [a, b])

    @staticmethod
    def bitwise_and(a, b):
        _require_bitwise_operands("bitwise_and", a, b)
        return PointwiseOp("bitwiseand", [a, b])

    @staticmethod
    def bitwise_left_shift(a, b):
        # TODO: a tensor shift amount; the device shift takes a constant only.
        raise Unsupported("bitwise_left_shift by a tensor amount")

    @staticmethod
    def bitwise_not(x):
        _require_bitwise_operands("bitwise_not", x)
        return PointwiseOp("bitwisenot", [x])

    @staticmethod
    def bitwise_or(a, b):
        _require_bitwise_operands("bitwise_or", a, b)
        return PointwiseOp("bitwiseor", [a, b])

    @staticmethod
    def bitwise_right_shift(a, b):
        # TODO: a tensor shift amount; the device shift takes a constant only.
        raise Unsupported("bitwise_right_shift by a tensor amount")

    @staticmethod
    def bitwise_xor(a, b):
        _require_bitwise_operands("bitwise_xor", a, b)
        return PointwiseOp("bitwisexor", [a, b])

    @staticmethod
    def clamp(x, min, max):
        op_info = {
            "constants": {
                "clipMin": min,
                "clipMax": max,
            }
        }
        return PointwiseOp("clip", [x], op_info)

    @staticmethod
    def eq(a, b):
        return PointwiseOp("equal", [a, b])

    @staticmethod
    def exp(x):
        return PointwiseOp("exp", [x])

    @staticmethod
    def exx2(a, b, c):
        return f"spyre.exx2({a} {b} {c})"

    @staticmethod
    def floor(x):
        return PointwiseOp("floor", [x])

    @staticmethod
    def ge(a, b):
        return PointwiseOp("greaterequal", [a, b])

    @staticmethod
    def gelu(x):
        return PointwiseOp("gelufwd", [x])

    @staticmethod
    def gt(a, b):
        return PointwiseOp("greaterthan", [a, b])

    @staticmethod
    def keep_by_index(x, indices):
        return ReductionOp("keepbyindex", [x, indices])

    @staticmethod
    def mask_by_index(x, indices):
        return ReductionOp("maskbyindex", [x, indices])

    @staticmethod
    def layernormnorm(*args):
        return PointwiseOp("layernormnorm", list(args))

    @staticmethod
    def layernormscale(x, eps):
        op_info = {"constants": {"eps": eps}}
        return PointwiseOp("layernormscale", [x], op_info)

    @staticmethod
    def le(a, b):
        return PointwiseOp("lesserequal", [a, b])

    @staticmethod
    def log(x):
        return PointwiseOp("log", [x])

    @staticmethod
    def log1p(x):
        return PointwiseOp("log1p", [x])

    @staticmethod
    def logical_and(x, y):
        return PointwiseOp("mul", [x, y])

    @staticmethod
    def logical_or(x, y):
        # Upstream Inductor's logical_or lowering casts operands to 0/1 bool
        # (convert_input_to_bool=True), and on 0/1 values maximum(a, b) == a OR b.
        # This mirrors logical_and above, which uses mul for the same reason.
        return PointwiseOp("maximum", [x, y])

    @staticmethod
    def lt(a, b):
        return PointwiseOp("lesserthan", [a, b])

    @staticmethod
    def maximum(a, b):
        return PointwiseOp("maximum", [a, b])

    @staticmethod
    def minimum(a, b):
        return PointwiseOp("minimum", [a, b])

    @staticmethod
    def mul(a, b):
        if _has_int32_operands(a, b):
            return PointwiseOp("muli32toi32", [a, b])
        return PointwiseOp("mul", [a, b])

    @staticmethod
    def ne(a, b):
        return PointwiseOp("notequal", [a, b])

    @staticmethod
    def neg(a):
        # NOTE (follow-up): int64 neg has the same fp32 round-trip limitation as
        # sub (see lower_sub); it could be expressed as mul by -1 on the native
        # muli32toi32 path together with the sub rewrite.
        return PointwiseOp("neg", [a])

    @staticmethod
    def reciprocal(x):
        return PointwiseOp("reciprocal", [x])

    @staticmethod
    def qfp8ch(x):
        return PointwiseOp("qfp8ch", [x])

    @staticmethod
    def qfp8wt(x):
        return PointwiseOp("qfp8wt", [x])

    @staticmethod
    def quantscalepertokenfp8(x, scale_ub):
        # scale_ub must remain in the signature: Inductor dispatches this method via
        # SpyreKernelOpsHandler._default(name, args, kwargs) passing all op arguments,
        # so dropping it would cause a TypeError at codegen time.
        #
        # It is intentionally unused here: scale_ub is already baked into `mulConst`
        # inside SpyreReduction.op_info at lowering time (lower_quantscalepertokenfp8).
        # For reductions, kernel_store_reduction reads op_info exclusively from
        # ir_node.data.op_info (the SpyreReduction), not from ReductionOp.op_info.
        _ = scale_ub
        return ReductionOp("quantscalepertokenfp8", [x])

    @staticmethod
    def non_zero_pos_to_idx(x, carry, padval):
        # Combiner of the ``spyre::non_zero_pos_to_idx`` scan. ``scan`` below
        # reads the op name and constants from the combiner and emits one op over
        # the whole scan dim; the combiner is never expanded into a loop.
        op_info = {"constants": {"padval": padval}}
        return PointwiseOp(NON_ZERO_POS_TO_IDX_OP, [x, carry], op_info)

    @staticmethod
    def relu(x):
        return PointwiseOp("relufwd", [x])

    @staticmethod
    def rsqrt(x):
        return PointwiseOp("rsqrt", [x])

    @staticmethod
    def sigmoid(x):
        return PointwiseOp("sigmoid", [x])

    @staticmethod
    def addi16(a, b):
        return PointwiseOp("add", [a, b], {INT16_WORDS_KEY: True})

    @staticmethod
    def i16_low24_to_fp32(x):
        return PointwiseOp("i16_low24_to_fp32", [x])

    @staticmethod
    def i16_top3_to_fp32(a, b, c):
        return PointwiseOp("i16_top3_to_fp32", [a, b, c])

    @staticmethod
    def rotlxori16(x, y, n):
        return PointwiseOp("rotlxori16", [x, y], {"constants": {"shiftAmount": int(n)}})

    @staticmethod
    def softplus(x, beta, threshold):
        op_info = {
            "constants": {
                "softplusBeta": beta,
                "softplusThresh": threshold,
            }
        }
        return PointwiseOp("softplus", [x], op_info)

    @staticmethod
    def shift_left(x, amount):
        lane_bits = _shift_lane_bits("shift_left", x)
        op_info = {"constants": {"shiftAmount": _shift_amount(amount, lane_bits)}}
        return PointwiseOp("bitwiseleftshift", [x], op_info)

    @staticmethod
    def shift_right(x, amount):
        lane_bits = _shift_lane_bits("shift_right", x)
        op_info = {"constants": {"shiftAmount": _shift_amount(amount, lane_bits)}}
        return PointwiseOp("bitwiserightshift", [x], op_info)

    @staticmethod
    def sqrt(x):
        return PointwiseOp("sqrt", [x])

    @staticmethod
    def square(x):
        return SpyreOpFuncs.mul(x, x)

    @staticmethod
    def sub(a, b):
        return PointwiseOp("sub", [a, b])

    @staticmethod
    def tanh(x):
        return PointwiseOp("tanh", [x])

    @staticmethod
    def to_dtype_bitcast(x, dtype, src_dtype):
        # Inductor emits this only between dtypes of one width (wider or narrower
        # views run eagerly), so the device bits are already the result; only the
        # format the operand is described with changes.
        check_bit_view(src_dtype, dtype)
        if not isinstance(x, TensorAccess):
            # TODO: a bitcast of a value computed in this kernel, or of a
            # constant. split_multi_ops gives such values a buffer first, so a
            # bitcast reads a loaded tensor; passing x through would keep its
            # old format.
            raise Unsupported(f"bitcast to {dtype} of a {type(x).__name__}")
        old = x.layout.device_layout
        layout = copy.copy(x.layout)
        layout.device_layout = SpyreTensorLayout(
            old.device_size,
            old.stride_map,
            _RAW_BITS_FORMATS[dtype],
            old.valid_elements,
            old.element_arrangement,
        )
        return dataclasses.replace(x, layout=layout)

    @staticmethod
    def to_dtype(x, dtype, src_dtype=None, use_compute_types=False):
        # PT 2.12 passes a new `use_compute_types` kwarg through OpsHandler.
        # Spyre maps directly to fixed hardware ops via DtypeOpTable and
        # cannot honor compute-type promotion, so accept and ignore.
        if src_dtype is None:
            # OpsHandler.to_dtype declares src_dtype optional, and some upstream
            # Inductor lowerings omit it. The hardware op is chosen from the
            # (src_dtype, dtype) pair, so the conversion cannot be lowered (#5783).
            raise Unsupported(f"type conversion to {dtype} without a source dtype")
        assert dtype != src_dtype

        if src_dtype == torch.bool:
            # A bool's physical format (fp16 vs fp32) depends on how it was
            # produced, so resolve the op from its propagated device dtype.
            # That format only survives on a materialized buffer's layout, so an
            # inlined bool producer has no format to read. Unreachable today
            # (nothing fuses into this position), but vertical fusion (#826)
            # would make it reachable, and the invariant is not locally obvious.
            if not isinstance(x, TensorAccess):
                raise Unsupported(
                    f"conversion from an inlined torch.bool value to {dtype}: "
                    f"a bool's physical format is only recoverable from a "
                    f"materialized buffer's layout"
                )
            op = DtypeOpTable.get_bool_src_operator(
                x.layout.device_layout.device_dtype, dtype
            )
        else:
            if isinstance(x, TensorAccess) and is_fp32_held_index(
                src_dtype, x.layout.device_layout.device_dtype
            ):
                # An index held in fp32 on the device (host int32, the result of
                # spyre::non_zero_pos_to_idx or topkvalue(host_int32=True))
                # already is the float32 value. Only that conversion is exact:
                # a wider integer would be labelled int64 over fp32 bits, which
                # reads back as the bit pattern or faults the device.
                if dtype != torch.float32:
                    raise Unsupported(
                        f"conversion of an fp32-held int32 index to {dtype}: "
                        f"use it as given, or add to it as float32"
                    )
                op = IDENTITY_OP
            else:
                op = DtypeOpTable.get_operator(src_dtype, dtype)

        if op is None:
            raise Unsupported(f"type conversion from {src_dtype} to {dtype}")

        return PointwiseOp(op, [x])

    @staticmethod
    def truediv(a, b):
        return PointwiseOp("realdiv", [a, b])

    @staticmethod
    def silu(a):
        return PointwiseOp("silu", [a])

    @staticmethod
    def where(x, y, z):
        return PointwiseOp("where3", [x, y, z])


class SpyreKernelOpsHandler(DefaultHandler):
    """
    This class plays the same role for SpyreKernel as common.CSEProxy does for Kernel.
    """

    name = "SpyreKernelOpsHandler"

    def __init__(self, kernel: Kernel[Any], parent_handler: SpyreOpFuncs):
        super().__init__()
        self.kernel = kernel
        self.parent_handler = parent_handler

    def _default(
        self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> RValue:
        if hasattr(self.parent_handler, name):
            return getattr(self.parent_handler, name)(*args, **kwargs)
        else:
            return UnimplementedOp(name)

    def constant(self, value: Union[bool, float, int], dtype: torch.dtype) -> RValue:
        return Constant(value, dtype)

    def load(self, name: str, index: sympy.Expr) -> RValue:
        self.kernel.num_load += 1
        return self.kernel.load(name, index)

    def store(
        self, name: str, index: sympy.Expr, value: RValue, mode: StoreMode = None
    ) -> None:
        self.kernel.store_buffer_names.add(name)
        self.kernel.store(name, index, value, mode=mode)

    def store_reduction(
        self, name: str, index: sympy.Expr, value: ReductionOp | UnimplementedOp
    ) -> None:
        self.kernel.store_buffer_names.add(name)
        self.kernel.store_reduction(name, index, value)

    def reduction(
        self,
        dtype: torch.dtype,
        src_dtype: torch.dtype,
        reduction_type: str,
        value: Union[RValue, tuple[RValue, ...]],
    ) -> RValue:
        self.kernel.num_reduction += 1
        if reduction_type in [
            "welford_reduce",
            "welford_combine",
            "xor_sum",
        ]:
            return UnimplementedOp(reduction_type)
        elif isinstance(value, tuple):
            return ReductionOp(reduction_type, list(value))
        else:
            return ReductionOp(reduction_type, [value])

    def indirect_indexing(
        self,
        index_var: Any,
        size: Any,
        check: bool = True,
        wrap_neg: bool = True,
    ) -> sympy.Symbol:
        if isinstance(index_var, TensorAccess):
            extent = indirect_index_range(size)
            # An index is int32 on the host, so its device format alone tells an
            # fp32-held one apart (see is_fp32_held_index).
            if (
                is_fp32_held_index(None, index_var.layout.device_layout.device_dtype)
                and extent > FLOAT32_EXACT_LIMIT
            ):
                raise Unsupported(
                    f"float32 index into a dim of {extent} elements: at most "
                    f"{FLOAT32_EXACT_LIMIT} have an exact float32 index"
                )
            sym = sympy_index_symbol(f"indirect{self.kernel._indirect_var_count}")
            self.kernel._indirect_var_count += 1
            self.kernel.indirect_vars[sym] = index_var
            # A symbolic source extent (a gathered pool reserved with
            # dynamic=) resolves to its declared maximum: a table length
            # bounds the index values, it is never a trip count.
            self.kernel.indirect_sizes[sym] = extent
            return sym
        return sympy_index_symbol(str(index_var))

    def scan(
        self,
        dtypes: tuple[torch.dtype, ...],
        combine_fn: Callable[
            [tuple[RValue, ...], tuple[RValue, ...]],
            tuple[RValue, ...],
        ],
        values: tuple[RValue, ...],
    ) -> tuple[RValue, ...]:
        """Lower ``ir.Scan`` to one op over the whole scan dim (no loop).

        The scan axis is not an argument here: ``ir.Scan`` splices the scan
        symbol into the load and store indices, so the op's iteration space
        carries it. The combiner only names the scan (``SCAN_OPS``).
        """
        if len(values) != 1:
            raise Unsupported(f"scan with {len(values)} inputs")
        (combined,) = combine_fn(values, values)
        # ``ops.<name>(...)`` in the combiner returns an OpsValue wrapper.
        combined = getattr(combined, "value", combined)
        if not isinstance(combined, PointwiseOp) or combined.op not in SCAN_OPS:
            raise Unsupported(f"unsupported scan combiner {combined}")
        return (PointwiseOp(combined.op, list(values), combined.op_info),)


def _check_tile_advance_is_expressible(
    layout: Any, step: sympy.Expr, trips: Any, name: str, op_name: str = ""
) -> None:
    """Refuse a loop whose per-trip advance of ``name`` the device cannot address.

    This applies to every tile loop, not only to one decomposition: each refusal
    names an advance whose trips would otherwise read the wrong elements. A
    refusal is logged at debug level and counted as
    ``pass_counters.TILE_ADVANCE_REFUSALS``, so that a model that starts failing
    here can be traced to this check.

    ``tiling_expr_to_device_expr`` puts a level's whole per-trip step on one device
    dim (``tile_step_device_dim``), as one coefficient per level. Two cases cannot
    be expressed that way, and the trips would read the wrong elements:

    - the step lands on the stick, the last device dim: a later trip would start
      inside a stick, which is not addressable (a tile of the stick dim smaller
      than a stick);
    - ``step * trips`` exceeds the dim's extent: a later trip would have to carry
      into an outer device dim, as for a dim that a reshape merged from several
      dims whose blocks the device lays out apart (the batch of
      ``x.reshape(-1, K)`` for a ``[N, H, W, K]`` ``x``).
    """
    if not (isinstance(trips, int) and trips > 1 and step.is_Integer and step > 0):
        return
    device_size, stride_map = layout.device_size, layout.stride_map
    dim = tile_step_device_dim(device_size, stride_map, step)
    if dim < 0 or not (
        sympy.sympify(stride_map[dim]).is_Integer
        and sympy.sympify(device_size[dim]).is_Integer
    ):
        return
    extent = f"device dim {dim} ({int(device_size[dim])} x {int(stride_map[dim])})"
    if dim == len(device_size) - 1:
        # TODO(#7275): lay the tiled dim out of the stick, or tile whole sticks.
        _refuse_tile_advance(
            f"tile loop over {name}: a step of {int(step)} elements lands inside "
            f"the stick, {extent}; a tile of the stick dim needs whole sticks",
            layout,
            op_name,
        )
    if int(step) * trips > int(stride_map[dim]) * int(device_size[dim]):
        # TODO(#7275): carry the advance into the outer device dim with a second
        # loop level (an outer level over the block, an inner one over its tiles).
        _refuse_tile_advance(
            f"tile loop over {name}: {trips} trips of {int(step)} elements overrun "
            f"{extent}; a tiled dim merged from several device dims needs a tile "
            "that covers whole blocks of its outer dim",
            layout,
            op_name,
        )


def _refuse_tile_advance(message: str, layout: Any, op_name: str) -> NoReturn:
    COUNTERS.bump(TILE_ADVANCE_REFUSALS)
    logger.debug(
        "refusing a tile advance in %s: %s (device_size %s, stride_map %s)",
        op_name or "<unknown op>",
        message,
        list(layout.device_size),
        list(layout.stride_map),
    )
    raise Unsupported(message)


def _tile_advance_expr_from_dep(
    dep: MemoryDep,
    tiled_dim_extents: dict[int, sympy.Expr],
) -> sympy.Expr:
    """Element-offset advance of ``dep`` for one step of each tiled dim.

    ``tiled_dim_extents`` maps a host-range positional index (the same
    indices used in ``loop_tiled_dims`` / ``loop_tiled_reduction_dims``) to
    the tile extent one loop step advances that dim's ``d{i}`` symbol by
    (the product of ``loop_count`` for every level tiling that dim).

    Built by substituting, in ``dep.index``, each tiled dim's ``d{dim}``
    with ``extent * d{dim}`` (staying symbolic in ``d{dim}`` -- the
    expression is meant to stay unevaluated until a later compilation stage
    substitutes a concrete tile-index value for each ``d{dim}``) and every
    other free symbol in ``dep.index`` with ``0`` (dims that never advance:
    untiled dims, and broadcast dims ``dep`` does not depend on).  Because
    this is a direct substitution rather than coefficient extraction,
    ``dep.index`` need not be affine in the tiled symbols -- a tiled dim
    wrapped in ``Mod``/``FloorDiv``/``ModularIndexing`` (reshape-split or
    gather/indirect-indexing dims; ``_loop_var_to_ranges_pos`` only checks
    for a single free symbol, so such a dim still reaches this function)
    produces the exact non-linear term rather than an approximation.
    Returns ``sympy.Integer(0)`` when every tiled dim's substituted term
    also evaluates to ``0`` (this dependency never advances).

    Moved here (from coarse_tile.py) so index substitution happens once
    the tensor's get_read_writes().index is guaranteed final -- capturing
    the advance expression any earlier risks reading a stale, not-yet-final
    index.
    """
    subs = {
        sympy_index_symbol(f"d{dim}"): extent * sympy_index_symbol(f"d{dim}")
        for dim, extent in tiled_dim_extents.items()
    }
    subs.update(
        {sym: sympy.Integer(0) for sym in dep.index.free_symbols if sym not in subs}
    )
    return dep.index.xreplace(subs)


def _layout_addresses_same_bytes(stl, other) -> bool:
    """Whether the two *device* layouts place every element at the same device
    byte offset, comparing their device dims positionally.

    This is the order-sensitive comparison ``_pointwise_shard_dim``
    (sharded_hbm.py) uses to admit a size-1 dim view of a sharded operand:
    the default layouts of the operand's shape and the op's shape must match
    dim for dim once size-1 dims are dropped, so a leading size-1 dim or one
    after the stick dim -- which reorders the device dims -- fails closed
    (#7048). It is deliberately NOT the predicate for a committed layout
    against the default of the same shape: that one must admit device-dim
    permutations (``nonstick_dim_order``), and is
    ``_committed_layout_addresses_default_bytes`` below.

    A device dim of size 1 is never advanced (its index is always 0),
    so it contributes nothing to any element's offset whatever its stride, and
    two layouts that differ only in where their size-1 device dims sit (or
    what stride they carry) address the same bytes. Every other part -- the
    sizes, strides, valid-element groups, dtype and element arrangement of
    the remaining dims -- must match exactly.
    """

    def canonical(layout):
        sizes, strides = [], []
        remap = {}
        for dim, (size, stride) in enumerate(
            zip(layout.device_size, layout.stride_map)
        ):
            if size == 1:
                continue
            remap[dim] = len(sizes)
            sizes.append(size)
            strides.append(stride)
        # Keep the group's non-size-1 members, not drop the whole group when
        # one member is size 1: a stick host dim maps to two device dims (the
        # stick count and the 64-wide inner dim), and for a stick dim of <= 64
        # elements the stick count is size 1 -- dropping the whole group would
        # skip comparing that stick dim's extent, which is exactly the shape
        # class this predicate guards. Keys cannot collide after this: each
        # device dim belongs to exactly one host dim, so two groups cannot
        # produce the same key. A group made only of size-1 dims is a host dim
        # of size 1 (extent 1); dropping it is safe.
        valid = {
            key: extent
            for group, extent in layout.valid_elements.items()
            if (key := tuple(remap[dim] for dim in group if dim in remap))
        }
        return (
            tuple(sizes),
            tuple(strides),
            valid,
            layout.device_dtype,
            layout.element_arrangement,
        )

    return canonical(stl) == canonical(other)


def _default_host_side(layout: FixedTiledLayout, default):
    """The host-side facts both chunk-addressing rules share, or ``None``.

    ``None`` when the layout cannot use chunk addressing under any rule:
    device dtype or arrangement differs, a size or stride is symbolic, the
    host strides are not the default contiguous ones, or a non-size-1
    device dim sits outside the valid-element groups. Otherwise returns
    ``(stl, size, stride, expected)``, where ``expected`` counts every
    non-size-1 host dim's ``(extent, default stride)``.
    """
    stl = layout.device_layout
    if (
        stl.device_dtype != default.device_dtype
        or stl.element_arrangement != default.element_arrangement
    ):
        return None
    try:
        size = [int(s) for s in layout.size]
        stride = [int(s) for s in layout.stride]
    except (TypeError, ValueError):
        # A symbolic size or stride cannot be proven byte-equivalent.
        return None

    # The host strides must be the default contiguous ones: a transpose or
    # an expand is not admitted even when its device dims are a bijection
    # of the default's. A size-1 host dim's index is always 0, so its
    # stride is irrelevant.
    inner = 1
    expected: Counter[tuple[int, int]] = Counter()
    for dim in reversed(range(len(size))):
        if size[dim] == 1:
            continue
        if stride[dim] != inner:
            return None
        expected[(size[dim], inner)] += 1
        inner *= size[dim]

    # Every non-size-1 device dim must be covered by exactly one group.
    grouped = {
        dim
        for group in stl.valid_elements
        for dim in group
        if stl.device_size[dim] != 1
    }
    if grouped != {
        dim for dim in range(len(stl.device_size)) if stl.device_size[dim] != 1
    }:
        return None
    return stl, size, stride, expected


def _groups_match_default_host_dims(stl, expected) -> bool:
    """Whether the groups' natural factorization reproduces the default's
    host dims: the multiset of ``(extent, coefficient)`` over all groups
    equals ``expected``.

    This makes the host-to-device map injective and pins each group to one
    host dim (among non-size-1 host dims the contiguous strides are
    distinct). It does not pin the arrangement inside a group or a shard:
    the #7017 transpose copy passes it with a different address function.
    """
    seen: Counter[tuple[int, int]] = Counter()
    for group, extent in stl.valid_elements.items():
        # Keep the group's non-size-1 members: a stick host dim maps to two
        # device dims, and at <= 64 elements the stick count is size 1 --
        # dropping the whole group would skip that dim's extent.
        members = sorted(
            (stl.stride_map[dim], stl.device_size[dim])
            for dim in group
            if stl.device_size[dim] != 1
        )
        if not members:
            if int(extent) != 1:
                return False
            continue
        if int(extent) == 1:
            # A host dim of size 1: its index is always 0, so the group
            # contributes nothing whatever strides its members carry (a
            # broadcast operand's 64-wide stick dim has stride 0).
            continue
        # Natural factorization, innermost first: stride j is the
        # coefficient times the product of the sizes inner to it. The sizes
        # may multiply past the extent (a sub-stick host dim uses only the
        # low slots) but never short of it.
        coefficient = members[0][0]
        product = 1
        for stride_j, size_j in members:
            if stride_j != coefficient * product:
                return False
            product *= size_j
        if int(extent) > product:
            return False
        seen[(int(extent), coefficient)] += 1
    return seen == expected


def _device_dim_permutation_of_default(stl, default) -> "dict[int, int] | None":
    """The bijection from committed to default non-size-1 device dims by
    (size, ``stride_map``), or ``None``.

    A restickify changes the sizes or the strides (it merges the
    stick-count dim into a wider stride-1 dim, or splits one), so it cannot
    get past this even with contiguous host strides and natural groups.
    """
    pool: dict[tuple[int, int], list[int]] = {}
    for dim in range(len(default.device_size)):
        if int(default.device_size[dim]) == 1:
            continue
        pool.setdefault(
            (int(default.device_size[dim]), int(default.stride_map[dim])), []
        ).append(dim)
    perm: dict[int, int] = {}
    for dim in range(len(stl.device_size)):
        if int(stl.device_size[dim]) == 1:
            continue
        candidates = pool.get((int(stl.device_size[dim]), int(stl.stride_map[dim])))
        if not candidates:
            return None
        perm[dim] = candidates.pop()
    if any(pool.values()):
        return None
    return perm


def _groups_correspond_through_perm(stl, default, perm) -> bool:
    """Whether the valid-element groups correspond through ``perm``: each
    committed group's non-size-1 members are exactly one default group's
    non-size-1 members, with the same extent. Size-1 members may sit
    anywhere (a size-1 dim's index is always 0).
    """
    default_groups = {
        tuple(sorted(dim for dim in group if int(default.device_size[dim]) != 1)): int(
            extent
        )
        for group, extent in default.valid_elements.items()
    }
    for group, extent in stl.valid_elements.items():
        image = tuple(
            sorted(perm[dim] for dim in group if int(stl.device_size[dim]) != 1)
        )
        if not image:
            if int(extent) != 1:
                return False
            continue
        if default_groups.get(image) != int(extent):
            return False
    return True


def _committed_layout_addresses_default_bytes(
    layout: FixedTiledLayout, default
) -> bool:
    """Whether ``layout``'s committed device layout is a *permutation* of
    ``default``, the default layout of the same shape.

    What this admits, and why: every kernel in the graph addresses its
    tensors through the committed layout, so a writer and a reader inside
    one graph agree by construction, and a permutation of the default's
    device dims and valid-element groups keeps each chunk's byte count
    (the same dims with the same sizes and strides). The
    ``nonstick_dim_order`` pass produces exactly such permutations (the
    matmul perf reorder swaps a non-stick dim into the stick slot), and
    real graphs hit it: the mlp_3d expert chain's activation intermediate
    ([16, 64, 256] commits [16, 4, 64, 64] where the default is
    [64, 4, 16, 64]; test_mlp_3d_expert_chain_matches_cpu fails closed
    without this admission). This
    predicate does NOT claim a permutation preserves each element's
    device offset -- whether it does depends on the hardware addressing
    convention (stride_map walks vs row-major over device_size), which
    torch-spyre alone does not settle -- and it does not by itself make
    the host readback of a sharded graph output sound: that is the
    boundary guard in ``_non_unified_shard_bytes``, which requires a
    buffer that leaves the graph to carry the default layout itself.

    Everything else fails closed here. The host strides must be the default
    contiguous ones (a transpose or an expand addresses different bytes
    even when its device dims match the default's), and the committed
    device dims must be a permutation of the default's -- the same
    non-size-1 dims with the same size and stride each, and the same
    valid-element groups through the permutation. A restickify that keeps
    the host strides contiguous and the groups natural but merges or
    splits device dims is not a permutation (its device footprint can
    exceed the chunk: a [32, 64] fp16 restickify with a 64-slot dim at
    stride 64 spans 8192 device bytes where the default's chunk holds
    4096), and the host-side checks alone cannot catch it.

    ``_committed_layout_fits_default_chunks`` below is the relaxed rule for
    one exception: an internal intermediate whose re-factorized committed
    layout still keeps every shard inside its core's chunk.
    """
    host = _default_host_side(layout, default)
    if host is None:
        return False
    stl, _size, _stride, expected = host
    perm = _device_dim_permutation_of_default(stl, default)
    if perm is None:
        return False
    if not _groups_correspond_through_perm(stl, default, perm):
        return False
    return _groups_match_default_host_dims(stl, expected)


def _device_strides(stl) -> list[int]:
    """The device strides the runtime walks with: dim ``i`` advances the
    product of the ``device_size`` entries inner to it (device dims are in
    decreasing stride order; ``get_device_stride_infos`` computes exactly
    these)."""
    out = [1] * len(stl.device_size)
    acc = 1
    for dim in reversed(range(len(stl.device_size))):
        out[dim] = acc
        acc *= int(stl.device_size[dim])
    return out


def _group_members(stl, group) -> "list[int]":
    """The group's non-size-1 device dims, innermost (smallest stride_map)
    first. Size-1 dims never advance, so they contribute nothing."""
    members = [dim for dim in group if int(stl.device_size[dim]) != 1]
    members.sort(key=lambda dim: int(stl.stride_map[dim]))
    return members


def _committed_layout_fits_default_chunks(
    layout: FixedTiledLayout,
    default,
    shard_dim: int,
    num_shards: int,
    shard_device_bytes: int,
) -> bool:
    """Whether a re-factorized committed layout keeps every shard of the
    placement inside its core's chunk (#7017). Reached only for internal
    intermediates (``_is_internal_computed_buffer``): a buffer that leaves
    the graph must carry the default layout (``_non_unified_shard_bytes``).

    On top of the shared host-side facts, which make the host-to-device
    map injective and pin each group to one host dim:

    - the committed device footprint is no larger than the default's (the
      non-unified allocation is sized from the default's per-core
      datastage, so a padded restickify must not write past the chunk);
    - for every shard ``t``, conservative digit-range bounds put its
      addresses inside ``[t*chunk, (t+1)*chunk)``: the shard dim's lower
      bound, plus every other host dim's maximal contribution for the
      upper bound. Each bound errs toward rejection.

    At 8 shards the [64, 512] transpose copy commits ``[1, 512, 64]`` at
    ``stride_map`` ``[32768, 1, 512]``, which maps shard ``t`` to exactly
    chunk ``t`` even though the arrangement inside the chunk differs.
    """
    host = _default_host_side(layout, default)
    if host is None:
        return False
    stl, size, stride, expected = host
    if not _groups_match_default_host_dims(stl, expected):
        return False
    if not 0 <= shard_dim < len(size):
        return False
    extent = size[shard_dim]
    if extent <= 1 or extent % num_shards:
        return False
    elem_bytes = torch.empty((), dtype=layout.dtype).element_size()
    if shard_device_bytes <= 0 or shard_device_bytes % elem_bytes:
        return False
    chunk = shard_device_bytes // elem_bytes

    # The committed footprint may not exceed the default's.
    if math.prod(int(s) for s in stl.device_size) > math.prod(
        int(s) for s in default.device_size
    ):
        return False

    dev_strides = _device_strides(stl)

    # The shard dim's group: the one anchored at its host stride. A second
    # group with that anchor, or a mismatched extent, is not modelled.
    anchor = stride[shard_dim]
    shard_group: tuple[int, ...] | None = None
    for group, group_extent in stl.valid_elements.items():
        members = _group_members(stl, group)
        if not members:
            continue
        if min(int(stl.stride_map[dim]) for dim in members) != anchor:
            continue
        if shard_group is not None or int(group_extent) != extent:
            return False
        shard_group = group
    if shard_group is None:
        return False

    # Radix facts of the shard dim's group, innermost first: digit ``j`` of
    # host index h is (h // prefix_j) % size_j, contributing stride_j.
    radix: list[tuple[int, int, int]] = []
    prefix = 1
    for dim in _group_members(stl, shard_group):
        size_j = int(stl.device_size[dim])
        radix.append((prefix, size_j, dev_strides[dim]))
        prefix *= size_j

    # Every other host dim's maximal address contribution (a group of a
    # size-1 host dim never leaves index 0 and contributes nothing).
    others_max = 0
    for group, group_extent in stl.valid_elements.items():
        if group == shard_group or int(group_extent) <= 1:
            continue
        others_max += sum(
            (int(stl.device_size[dim]) - 1) * dev_strides[dim]
            for dim in _group_members(stl, group)
        )

    per_shard = extent // num_shards
    for t in range(num_shards):
        lo, hi = t * per_shard, t * per_shard + per_shard - 1
        contribution_min = 0
        contribution_max = 0
        for prefix_j, size_j, stride_j in radix:
            q0, q1 = lo // prefix_j, hi // prefix_j
            if q0 == q1:
                d0 = d1 = q0 % size_j
            else:
                r0, r1 = q0 % size_j, q1 % size_j
                if q1 - q0 >= size_j or r0 > r1:
                    d0, d1 = 0, size_j - 1
                else:
                    d0, d1 = r0, r1
            contribution_min += d0 * stride_j
            contribution_max += d1 * stride_j
        if contribution_min < t * chunk:
            return False
        if contribution_max + others_max >= (t + 1) * chunk:
            return False
    return True


def _has_extern_reader(scheduler, name: str) -> bool:
    """Whether any scheduler node reading ``name`` wraps an extern kernel.

    Checked on the underlying IR node (``ir.ExternKernel``), so it covers
    every scheduler-node wrapper -- a bare ``ExternKernelSchedulerNode``
    and an extern op inside a ``FusedSchedulerNode`` (the
    template/MultiOutput fusion and ``FusedExternTritonKernelSchedulerNode``).
    """
    from torch._inductor import ir

    for node in scheduler.nodes:
        if not any(
            getattr(dep, "name", None) == name for dep in node.read_writes.reads
        ):
            continue
        for sub in node.get_nodes():
            if isinstance(getattr(sub, "node", None), ir.ExternKernel):
                return True
    return False


def _is_internal_computed_buffer(name: str) -> bool:
    """Whether every reader of ``name`` is a kernel in this graph.

    The boundary of the relaxed chunk rule. A graph *output* is read back
    by the host through the default layout of its shard-local shape (the
    wrapper allocates it with ``_spyre_empty_sharded``, and the per-shard
    copy in spyre_mem reads through ``SpyreTensorLayout(shard_size)`` --
    the default), and a graph *input* was written by whatever produced it
    under the layout it arrived with, so a permuted committed layout on
    either could hand those readers a different arrangement of the bytes
    than the kernels wrote. A mutation alias writes another buffer in
    place under that buffer's layout; fail closed on those too.

    An in-graph EXTERN reader is excluded the same way
    (``_has_extern_reader``): a collective or a host fallback reads the
    buffer's bytes on its own terms, not through the committed layout --
    an elementwise all-reduce is layout-indifferent only when every rank
    agrees on the arrangement, an all-gather or a fallback is not. No
    path today gives such a reader a permuted sharded buffer; this fails
    closed ahead of the collectives work making them reachable.
    """
    if name in V.graph.get_output_names():
        return False
    if name in V.graph.graph_inputs:
        return False
    scheduler = getattr(V.graph, "scheduler", None)
    if scheduler is not None:
        if name in scheduler.mutation_real_name:
            return False
        if _has_extern_reader(scheduler, name):
            return False
    return True


def _non_unified_shard_bytes(name: str, layout: FixedTiledLayout) -> int:
    """Per-shard device bytes of a sharded kernel tensor, else 0.

    The chunks hold shards in the default layout of the shard-local shape:
    the chunk start and byte count are computed in default-layout terms,
    and so is the host readback of a sharded graph output. Whether a
    committed layout other than the default may use chunk addressing
    depends on who reads the buffer:

    - a buffer that LEAVES the graph -- an output, a graph input, or a
      mutation alias (``_is_internal_computed_buffer`` is False) -- must
      carry the default layout itself, up to size-1 device dims
      (``_layout_addresses_same_bytes``): the host-side readers see the
      default layout's bytes and nothing else. This is the order-
      sensitive rule main used at this gate before #7121.
    - an internal intermediate -- every reader is a kernel in this graph,
      and kernels address the buffer through the committed layout, so
      writers and readers agree by construction -- may instead commit a
      PERMUTATION of the default: same device dims, sizes, strides and
      groups, reordered, so each chunk's byte count is kept
      (``_committed_layout_addresses_default_bytes``). The
      ``nonstick_dim_order`` matmul perf reorder produces exactly those.

    A restickified or otherwise relaid tensor -- device dims that are not
    the default's, reordered -- cannot use chunk addressing under either
    rule. Not layout equality, though: a shard-local reduction with
    ``keepdim=True`` leaves a size-1 reduced dim in the output, and the
    layout chosen for that output places the size-1 device dim elsewhere
    than the default layout does (#6170) -- same bytes under both rules.

    One further exception, on the internal side only (#7017): an internal
    intermediate may commit a re-factorized layout that is not a
    permutation but still keeps every shard inside its core's chunk
    (``_committed_layout_fits_default_chunks``). The in-graph transpose
    copy of ``F.linear``'s stored-transposed [N, K] weight needs exactly
    that: the copy's committed layout arranges each chunk transposed,
    which the matmul's B loader reads consistently, but is not a
    permutation of the default's dims.
    """
    placement = placement_of(name)
    if placement is None:
        return 0
    from torch_spyre._C import SpyreTensorLayout

    size = [int(s) for s in layout.size]
    default = SpyreTensorLayout(size, layout.dtype)
    if _is_internal_computed_buffer(name):
        if not _committed_layout_addresses_default_bytes(layout, default) and not (
            _committed_layout_fits_default_chunks(
                layout,
                default,
                placement.shard_dim,
                placement.num_shards,
                placement.shard_device_bytes,
            )
        ):
            raise Unsupported(
                f"{name}: non-unified kernels need sharded tensors whose device "
                f"layout addresses the same bytes as the default layout of their "
                f"shape (or, for an internal intermediate, keeps every shard "
                f"inside its core's chunk); got {layout.device_layout}"
            )
    elif not _layout_addresses_same_bytes(layout.device_layout, default):
        raise Unsupported(
            f"{name}: a sharded tensor that leaves the graph (a graph "
            f"output, a graph input, a mutation alias, or an extern "
            f"reader's operand -- a collective or a host fallback) is read "
            f"back through the default layout of its shard-local shape, so "
            f"its committed layout must be that default layout; got "
            f"{layout.device_layout}"
        )
    return placement.shard_device_bytes


def _non_unified_offset_bytes(
    name: str, layout: FixedTiledLayout, index: sympy.Expr
) -> int:
    """Device bytes from each core's chunk start to its read of ``name``.

    Non-zero only for a box read of sharded storage (an in-graph slice on
    non-shard dims, admitted by the sharded planner); 0 for ordinary
    storage and for whole-shard reads and writes.
    """
    placement = placement_of(name)
    if placement is None:
        return 0
    return shard_box_offset_bytes(
        name, [int(s) for s in layout.size], layout.dtype, placement, index
    )


# TODO(#7023): share one symbol finder with sharded_hbm._plain_pointwise_index
# (and fold _reduced_input_dims in) when the matmul work shapes it.
def _non_unified_shard_dim(
    name: str,
    layout: FixedTiledLayout,
    it_space: dict[sympy.Symbol, sympy.Expr],
    index: sympy.Expr,
) -> sympy.Symbol | None:
    """The shard-dim symbol of ``name``'s sharding in ``it_space``'s namespace.

    The sharded planner pins the op's work split on the shard dim's iteration
    symbol, but it traces read/writes before scheduling, and Inductor mints
    fresh index symbols on every trace -- the planner's symbol and the
    scheduler-node iteration space's symbol for the same dim can differ in
    name (measured: planner ``d0`` vs iteration space ``c0``). So the symbol
    is re-derived here, against the same iteration space the SDSC is emitted
    from, by the shard dim's coefficient and extent in this tensor's access
    index -- the same identification ``sharded_hbm._plain_pointwise_index`` uses when
    pinning the split. ``None`` when the tensor is not sharded storage.
    """
    placement = placement_of(name)
    if placement is None:
        return None
    size = [int(s) for s in layout.size]
    s = placement.shard_dim
    if not 0 <= s < len(size):
        raise Unsupported(f"{name}: shard dim {s} out of range for shape {size}")
    stride = sympy.Integer(math.prod(size[s + 1 :]))
    matches = [
        sym
        for sym, extent in it_space.items()
        if index.coeff(sym) == stride and int(extent) == size[s]
    ]
    if len(matches) != 1:
        raise Unsupported(
            f"{name}: cannot identify the shard dim {s} in the iteration space "
            f"by its stride {stride} and extent {size[s]} (candidates: {matches})"
        )
    return matches[0]


def _matching_read_deps(
    read_deps: "list[MemoryDep]", name: str, mutation_real_name: "dict[str, str]"
) -> "list[tuple[int, MemoryDep]]":
    """The reads of ``name``, as (position in ``read_deps``, dependency) pairs.

    ``name`` has already been resolved through ``mutation_real_name`` by load()
    (e.g. ``coarse_tile_copy_buf19``'s dependency is named ``buf19``, tiled_op's own
    output identity, but load() passes in ``buf2``, buf19's MutationLayoutSHOULDREMOVE
    target, the actual underlying buffer). A dependency's name is the
    pre-resolution identity, so it goes through the same resolution before it is
    compared, or a dependency on a mutation alias never matches its own resolved
    name and the access falls through to "no advance" (issue: flash-v2's B-tiled
    denominator/output copy-out reads silently pinned to tile 0).

    Both the stored-record builder and the index-based builder pick their read
    from this list, so the two cannot disagree about which read an access is.
    """
    return [
        (i, dep)
        for i, dep in enumerate(read_deps)
        if mutation_real_name.get(dep.name, dep.name) == name
    ]


def _is_shuffle(in_ea, out_ea) -> bool:
    return in_ea != out_ea and {in_ea, out_ea} <= _ALL_EAS


class SpyreKernel(Kernel[CSEVariable]):
    overrides = SpyreOpFuncs  # type: ignore[assignment]

    def __init__(self, pool_size: int = 0) -> None:
        super().__init__()
        self.op_specs: list[OpSpec | UnimplementedOp | LoopSpec] = []
        self.spyre_kernel_args: list[Tuple[str, TensorArg]] = []
        self.indirect_vars: dict[sympy.Symbol, TensorAccess] = {}
        self.indirect_sizes: dict[sympy.Symbol, int] = {}
        self._indirect_var_count: int = 0
        self._tile_advance_seen: dict[str, int] = {}
        self._pending_lx_ownership: list[tuple[TensorArg, PerCoreView]] = []
        self._output_valid_elements: dict[tuple[int, ...], int] | None = None
        # (node, its read/writes): the tile-advance builders run once per
        # argument of a node, so trace the node once. Keyed by identity,
        # holding the node.
        self._tile_advance_rw: "tuple[Any, ReadWrites] | None" = None
        self._tile_advance_symbols: dict[int, sympy.Symbol] = {}
        self._alignment_repeat_info: dict[sympy.Symbol, dict[str, Any]] = {}
        self.scheduled_nodes: list[SchedulerNode] = []
        self.failed_node: SchedulerNode | None = None
        self.pool_size: int = pool_size
        self.local_read_contract_factory: (
            Callable[[str, Any], LocalReadEmission | None] | None
        ) = None
        # Live call args, deduped and filtered to names in spyre_kernel_args.
        # Set by codegen_kernel(); used by call_kernel() to ensure arg_index
        # values match .run() positional args.
        self._live_call_arg_names: list[str] | None = None
        # The op names of the scheduler nodes codegenned into this kernel, set by
        # the scheduler before any spec is built; empty means "unknown", which
        # makes every buffer look non-local.  Read by create_tensor_arg for
        # TensorArg.kernel_local.
        self.fused_node_names: OrderedSet[str] = OrderedSet()

    def indirect_var_names(self) -> "frozenset[str] | None":
        if not self.indirect_vars:
            return None
        return frozenset(t.name for t in self.indirect_vars.values())

    def __enter__(self) -> Self:
        super().__enter__()
        self.exit_stack.enter_context(
            V.set_ops_handler(SpyreKernelOpsHandler(self, SpyreOpFuncs()))
        )
        return self

    def _get_or_mint_level_symbol(self, level_idx: int, op_name: str) -> sympy.Symbol:
        """Fresh, distinct symbol for one nesting level of the current op.

        Minted once per (op, level) and cached in self._tile_advance_symbols
        (reset at the start of every op by store()/store_reduction()) so
        every TensorArg built for this op, plus create_op_spec's own
        tiled_symbols/tiled_symbol_trip_counts, resolve to the exact same
        Symbol object for a given level -- required for
        device_tile_advance_expr.coeff(sym) lookups in compute_ops.py /
        superdsc.py to find the term each level contributed.

        Distinct from the real Inductor d{i} symbols by construction (the
        name embeds the op name and level index, which never collides with
        Inductor's own "d0", "d1", ... convention) -- this is what fixes
        the same-real-symbol-tiled-at-2+-levels collapse bug: two levels
        tiling the same host dim get two different minted symbols here,
        so their sympy.Add terms never combine into one coefficient.
        """
        if level_idx not in self._tile_advance_symbols:
            self._tile_advance_symbols[level_idx] = self._induction_symbol(
                level_idx
            ) or sympy.Symbol(f"_tile_adv_{op_name}_lvl{level_idx}")
        return self._tile_advance_symbols[level_idx]

    def _induction_symbol(self, level_idx: int) -> "sympy.Symbol | None":
        """The loop's own induction variable for level ``level_idx``, if known.

        An op inside a counted loop lists the loop's variable in its ``dim_hints``
        (level ``i`` is the ``i``-th loop-variable hint, outermost first), and that
        variable is what ``dep.index`` carries, so the advance is expressed in it
        directly. Returns ``None`` for an op with no loop-variable hint, and when the
        hint count differs from the loop depth (the pairing is then unknown, the same
        rule as ``_index_tile_advance``); the caller mints a per-(op, level) symbol.
        """
        node = getattr(self, "current_node", None)
        ir_node = getattr(node, "node", None)
        if ir_node is None:
            return None
        hinted = list(loop_var_ranges_from_dim_hints(ir_node))
        if not hinted or len(hinted) != len(enclosing_loops(ir_node)):
            return None
        return hinted[level_idx] if level_idx < len(hinted) else None

    @staticmethod
    def _host_dim_to_index_symbol(ir_node: Any, dim: int) -> sympy.Symbol:
        """Map a host-range positional dim index to its dep.index d{i} symbol.

        A host-range positional index is an index into op.data.ranges, or
        n_output_dims + reduction_pos for a reduction dim (``loop_tiled_dims`` /
        ``loop_tiled_reduction_dims`` hold these, in two lists).
        But dep.index's own free symbols are minted by Inductor's
        extract_read_writes -> index_vars_squeeze, which -- via
        SqueezeView.squeezer -- drops unit-size (==1) dims from op.data.ranges/
        reduction_ranges before numbering d0, d1, ... densely over the
        *remaining* dims. So d{dim} in dep.index is only the correct symbol
        when no unit dims precede it; whenever a unit dim is skipped, the
        host-range index and the d{i} symbol index diverge (e.g. BHLD with
        B=1: host-range dim 1 (H) is squeezed d0, not d1).

        This mirrors create_op_spec's own host_to_it construction (same
        squeeze arithmetic, same n_output_it_syms reduction-dim offset).
        """
        n_output_dims = 0
        it_idx = 0
        mapped: "int | None" = None
        if hasattr(ir_node, "data") and hasattr(ir_node.data, "ranges"):
            for host_idx, r in enumerate(ir_node.data.ranges):
                if r != 1:
                    if host_idx == dim:
                        mapped = it_idx
                    it_idx += 1
            n_output_dims = it_idx
        else:
            mapped = dim
        if mapped is None and hasattr(ir_node, "data"):
            # Reduction dim: dim >= n_output_dims: offset is n_output_dims
            # (post-squeeze) plus the squeezed position within
            # reduction_ranges.
            reduction_pos = dim - (
                len(ir_node.data.ranges) if hasattr(ir_node.data, "ranges") else 0
            )
            reduction_ranges = getattr(ir_node.data, "reduction_ranges", None)
            if reduction_ranges is not None and reduction_pos >= 0:
                red_it_idx = 0
                for host_idx, r in enumerate(reduction_ranges):
                    if r != 1:
                        if host_idx == reduction_pos:
                            mapped = n_output_dims + red_it_idx
                            break
                        red_it_idx += 1
        if mapped is None:
            # Fallback: identity mapping (no unit dims to skip, or ir_node
            # lacks a `data` attribute -- e.g. in unit tests using bare
            # fixtures).
            mapped = dim
        return sympy_index_symbol(f"d{mapped}")

    def _tile_advance_read_writes(self, ir_node: Any) -> ReadWrites:
        """``ir_node.get_read_writes()``, traced once per kernel node.

        ``_tile_advance`` and ``_index_tile_advance`` each run once per
        argument of a node; both share this trace.
        """
        cached = self._tile_advance_rw
        if cached is not None and cached[0] is ir_node:
            return cached[1]
        rw = ir_node.get_read_writes()
        self._tile_advance_rw = (ir_node, rw)
        return rw

    def _index_tile_advance(
        self, tensor: TensorAccess, is_input: bool, name: str
    ) -> "tuple[sympy.Expr, MemoryDep] | None":
        """The advance read from the INDEX alone: each level's loop variable's
        coefficient in ``dep.index``, projected to device elements.

        Level ``i``'s variable is the ``i``-th loop-variable hint of the op's
        ``dim_hints`` (``loop_var_ranges_from_dim_hints``, outermost first), which
        is what ``per_trip_index`` already reads; every op in a loop node that
        indexes with a node's induction variable lists it there (measured on 1,545
        ops, none disagrees). Returns ``None`` when the op lists no loop variable
        (it is in a loop but nothing it indexes moves with it) or has no matching
        dependency; otherwise the advance and the dependency it was read from. A
        count of loop variables that differs from the loop depth leaves the pairing
        of variable to level unknown, which nothing can guess: that raises.
        """
        ir_node = self.current_node.node
        hinted = list(loop_var_ranges_from_dim_hints(ir_node))
        if not hinted:
            return None
        if len(hinted) != len(enclosing_loops(ir_node)):
            # Level i's variable is the i-th hint only if there is one hint per
            # level.
            raise RuntimeError(
                f"{ir_node.get_operation_name()} lists {len(hinted)} loop "
                f"variable(s) for {len(enclosing_loops(ir_node))} loop level(s): its "
                "advances cannot be read from the index"
            )
        reads_writes = self._tile_advance_read_writes(ir_node)
        if is_input:
            scheduler = getattr(V.graph, "scheduler", None)
            mutation_real_name = (
                scheduler.mutation_real_name if scheduler is not None else {}
            )
            read_deps = [d for d in reads_writes.reads if isinstance(d, MemoryDep)]
            matches = _matching_read_deps(read_deps, name, mutation_real_name)
            # _tile_advance has already consumed one match for this call.
            consumed = self._tile_advance_seen.get(name, 0)
            dep = matches[consumed - 1][1] if 0 < consumed <= len(matches) else None
        else:
            writes = [d for d in reads_writes.writes if isinstance(d, MemoryDep)]
            dep = writes[0] if writes else None
        if dep is None:
            return None
        layout = tensor.layout.device_layout
        op_name = ir_node.get_operation_name()
        loops = enclosing_loops(ir_node)
        # An indirect index operand has its own check, _check_indirect_index_step.
        is_indirect_index = name in (self.indirect_var_names() or ())
        total: "sympy.Expr" = sympy.S.Zero
        for level, variable in enumerate(hinted):
            coefficient = _loop_coefficient(dep.index, variable)
            if coefficient == 0:
                continue
            if not is_indirect_index:
                _check_tile_advance_is_expressible(
                    layout,
                    coefficient,
                    max_trip_count(loops[level].trip_count),
                    name,
                    op_name,
                )
            total += tiling_expr_to_device_expr(
                layout.device_size,
                layout.stride_map,
                coefficient * self._get_or_mint_level_symbol(level, op_name),
            )
        return total, dep

    def _tile_advance(
        self, tensor: TensorAccess, is_input: bool, name: str
    ) -> "sympy.Expr | None":
        """This arg's per-trip device-element advance, read from the index alone.

        Each level's loop variable's coefficient in ``dep.index`` (see
        ``_index_tile_advance``); ``None`` for an op in no loop, an op that lists no
        loop variable, and an arg that does not move.

        The kernel counts the reads of a buffer (``_tile_advance_seen``) so that
        ``_index_tile_advance`` picks the dependency of THIS read: the k-th load of
        a buffer takes the k-th ``MemoryDep`` read of it, and a repeat load that
        consumes no new read (``x + x`` is one dependency) answers ``None``.
        """
        ir_node = self.current_node.node
        if not is_looped(ir_node):
            return None
        if is_input:
            scheduler = getattr(V.graph, "scheduler", None)
            mutation_real_name = (
                scheduler.mutation_real_name if scheduler is not None else {}
            )
            read_deps = [
                d
                for d in self._tile_advance_read_writes(ir_node).reads
                if isinstance(d, MemoryDep)
            ]
            matches = _matching_read_deps(read_deps, name, mutation_real_name)
            consumed = self._tile_advance_seen.get(name, 0)
            if consumed >= len(matches):
                return None
            self._tile_advance_seen[name] = consumed + 1
        indexed = self._index_tile_advance(tensor, is_input, name)
        if indexed is None:
            if strict_loop_vars(ir_node):
                # The lowering lists the variable of every level on every member,
                # so a shim op with no advance in its index is a bug, not a zero.
                raise RuntimeError(
                    f"{ir_node.get_operation_name()} is a loop shim op but its "
                    f"{'read' if is_input else 'write'} of {name} has no advance in "
                    "the index: the op lists no loop variable for its levels"
                )
            return None
        from_index, _ = indexed
        # "No advance" is None, not a zero: consumers test ``is not None``.
        return None if from_index == 0 else from_index

    @staticmethod
    def _is_partial_lx_read(
        name: str, is_input: bool, in_lx: bool, operation: Operation
    ) -> bool:
        """Return whether ``operation`` reads only part of LX input ``name``.

        Such an input is rebased onto its compact local subrange by
        ``normalize_local_lx_subrange``, which checks the rebased ownership
        against the arg's ``work_division``. ``create_tensor_arg`` therefore
        computes that ownership at once, from the unpadded iteration space,
        instead of deferring it to ``create_op_spec``. The unpadded space gives
        the right answer: a compact coordinate is never a bare identity onto a
        larger ``device_size``, so padding never grows a var it uses.

        Only Pointwise ops have local read contracts, and only with
        ``lx_planner_relayout`` on and the KTIR emitter off.

        Args:
            name: The buffer the arg reads.
            is_input: Whether the arg is an input of ``operation``.
            in_lx: Whether the buffer is allocated in LX.
            operation: The op being emitted.
        """
        if not (
            _spyre_config.lx_planner_relayout
            and not _spyre_config.ktir_emitter
            and is_input
            and in_lx
            and isinstance(operation, ComputedBuffer)
            and isinstance(operation.data, Pointwise)
        ):
            return False

        reads = [dep for dep in op_read_writes(operation).reads if dep.name == name]
        return has_partial_read(V.graph.get_buffer(name).layout.size, reads)

    def create_tensor_arg(
        self,
        is_input: bool,
        name: str,
        tensor: TensorAccess,
        opspec_name: "str | None" = None,
    ) -> TensorArg:
        current_node = self.current_node
        if current_node is None or current_node.node is None:
            raise RuntimeError("TensorArg construction requires a current operation")
        operation = current_node.node
        # OpSpec->KTIR needs a stable per-buffer identity for register-threaded
        # fused intermediates (all arg_index == -1): _buf_id keys on TensorArg.name,
        # which is serialized into the emitted op-spec literal and read back by
        # generate_ktir.  The SDSC/flex literal identifies buffers by arg_index +
        # allocation address and only needs name for gather indices, so populate it
        # from the buffer name only when the KTIR emitter is enabled
        # (config.ktir_emitter, i.e. TORCH_SPYRE_KTIR=1) -- leaving the default
        # SDSC literal byte-identical.
        if opspec_name is None and _spyre_config.ktir_emitter:
            opspec_name = name
        # Same gate, and for the same reason: the KTIR plan-time fuser deletes a
        # producer op only for a buffer nothing outside this kernel reads, and
        # the emitter is handed one kernel's specs and cannot ask.  The upstream
        # predicate covers every user; a graph output can have no user at all,
        # which it does not cover.  False without a scheduler, so the fuser
        # declines.
        #
        # This resolves to Scheduler.can_buffer_be_removed_through_fusion, NOT to
        # SuperDSCScheduling's same-named override, which answers a different
        # question (may the allocation be elided -- always no here, issue #1266).
        kernel_local = bool(
            _spyre_config.ktir_emitter
            and (sched := getattr(V.graph, "scheduler", None))
            and sched.can_buffer_be_removed_through_fusion(name, self.fused_node_names)
            and name not in V.graph.get_output_names()
        )
        # Same gate again, and the same reason as ``kernel_local``: the fact is
        # only read by the KTIR emitter, so the SDSC literal stays byte-identical.
        #
        # It is asked of the BUFFER, not of the arg's shape, because the shape
        # cannot answer it -- see TensorArg.replicated_scalar.  A
        # ``SpyreConstantFallback`` is the one producer that fills a whole stick
        # with one value (``spyre_constant_tensor`` allocates ``torch.empty(())``,
        # one stick, and ``spyre_fill_tensor`` covers it with a single
        # MEMORY_FILL over the composite address), so it is the one producer
        # that may claim this.
        replicated_scalar = bool(
            _spyre_config.ktir_emitter
            and isinstance(V.graph.try_get_buffer(name), SpyreConstantFallback)
        )
        it_space = iteration_space(current_node)

        # insert_post_mutation_restickify may override the input layout for this input tensor.
        # Restore it here because the tensor data was uploaded as orig_stl.
        if is_input:
            tensor.layout = input_layout_for_operation(operation, name, tensor.layout)

        in_lx = "lx" in tensor.layout.allocation
        if in_lx and tensor.layout.lx_view is None:
            raise ValueError(f"LX buffer {name} has no physical ownership")

        stl = tensor.layout.device_layout
        if not is_input:
            self._output_valid_elements = dict(stl.valid_elements)

        is_partial_lx_read = self._is_partial_lx_read(name, is_input, in_lx, operation)
        defer_ownership = in_lx and not is_partial_lx_read

        # A loop variable describes the address advance from one counted-loop trip to
        # the next, not an in-tile iteration axis. The advance is the variable's
        # coefficient in the index, folded into device_tile_advance_expr below. Pin
        # every loop variable to trip zero in the base coordinates so the raw
        # unbacked symbol neither leaks into the OpSpec iteration space nor applies
        # the same advance a second time.
        device_tile_advance_expr = self._tile_advance(tensor, is_input, name)
        base_index = per_trip_index(operation, tensor.index)
        device_coords = alignment_coordinates(
            stl,
            base_index,
            it_space,
            self.indirect_sizes,
            repeat_info_out=self._alignment_repeat_info,
        )
        if defer_ownership:
            work_division = None
        else:
            work_division = work_division_from_view(
                tensor.layout.lx_view if in_lx else None,
                stl.device_size,
                device_coords,
                it_space,
                allow_extended=_spyre_config.lx_extended_ownership,
            )
        tensor_arg = TensorArg(
            is_input,
            -1,
            stl.device_dtype,
            stl.device_size,
            device_coords,
            tensor.layout.allocation,
            element_arrangement=stl.element_arrangement,
            name=opspec_name,
            device_tile_advance_expr=device_tile_advance_expr,
            work_division=work_division,
            kernel_local=kernel_local,
            replicated_scalar=replicated_scalar,
            non_unified_shard_bytes=_non_unified_shard_bytes(name, tensor.layout),
            non_unified_shard_dim=_non_unified_shard_dim(
                name, tensor.layout, it_space, tensor.index
            ),
            non_unified_offset_bytes=_non_unified_offset_bytes(
                name, tensor.layout, tensor.index
            ),
            stride_map=list(stl.stride_map),
        )
        if is_partial_lx_read:
            if self.local_read_contract_factory is None:
                raise ValueError(f"{name}: local LX contract provider is missing")
            contract = self.local_read_contract_factory(name, operation)
            tensor_arg = normalize_local_lx_subrange(
                contract,
                name,
                tensor_arg,
                it_space,
                allow_extended=_spyre_config.lx_extended_ownership,
            )
        elif defer_ownership:
            lx_view = tensor.layout.lx_view
            assert lx_view is not None  # an LX buffer without a view raised above
            self._pending_lx_ownership.append((tensor_arg, lx_view))
        if (
            "lx" not in tensor.layout.allocation
            and "hbm_pool" not in tensor.layout.allocation
        ):
            self.spyre_kernel_args.append((name, tensor_arg))
        return tensor_arg

    def _check_indirect_index_step(self, idx_arg: TensorArg) -> None:
        """Require aligned starts and adjacent sticks in counted-loop index rows.

        Scoped to indirect index operands: their per-trip start must remain
        stick-aligned. Reuses ``coeff_through_floor`` on
        ``device_tile_advance_expr`` -- the same device-element per-trip step the
        emitted byte stride is built from -- so there is no second address
        calculation. ``coeff_through_floor`` already raises ``Unsupported`` for a
        non-integer (sub-stick) coefficient, so an unknown advance is never
        silently accepted. Whole-stick advances pass untouched.
        """
        from torch_spyre._inductor.pass_utils import coeff_through_floor
        from torch_spyre._inductor.views import UnalignedStickSplit

        expr = idx_arg.device_tile_advance_expr
        if expr is None:
            return
        # The indirect row walker advances through adjacent physical sticks.
        # An interleaved trip/batch axis between the row's outer-stick and
        # inner-stick axes introduces a gap that the walker does not encode.
        coords = idx_arg.device_coordinates
        if coords:
            for axis, coord in enumerate(coords[:-1]):
                for symbol in coord.free_symbols & coords[-1].free_symbols:
                    if any(
                        size != 1 and symbol not in middle.free_symbols
                        for size, middle in zip(
                            idx_arg.device_size[axis + 1 : -1],
                            coords[axis + 1 : -1],
                        )
                    ):
                        raise Unsupported(
                            "counted-loop indirect index rows require adjacent "
                            "physical sticks; put the trip/batch axes outside "
                            "all index-row axes in SpyreTensorLayout"
                        )
        # Read the index's committed device format rather than assuming int32
        # (same query as pass_utils' dev_layout.device_dtype.elems_per_stick()).
        elems_per_stick = idx_arg.device_dtype.elems_per_stick()
        for sym in sorted(expr.free_symbols, key=str):
            step = coeff_through_floor(expr, sym)
            if step == 0:
                continue
            if int(step) % elems_per_stick != 0:
                # Only a step of exactly 1 is really "one element per trip"; a
                # larger sub-stick step (e.g. a Kind.SLICE operand tiled narrower
                # than a stick) is a different advance, so the specific remedy
                # below only applies to the former. Either way, point at the one
                # documented fix (the counted-loop index-table layout note) rather
                # than restating it here with different wording, so the two don't
                # drift out of sync.
                hint = (
                    "See the counted-loop index-table layout note in "
                    "docs/source/compiler/working_set_reduction.md for the "
                    "supported SpyreTensorLayout."
                )
                if step == 1:
                    hint = (
                        "A bare index read one element per trip can't be "
                        "stick-aligned. If this operand's per-trip row is really "
                        "just the next contiguous chunk, use Slice(dim, extent) "
                        "instead of Gather so no index table is needed. "
                    ) + hint
                raise UnalignedStickSplit(
                    idx_arg.arg_index,
                    sym,
                    int(step),
                    elems_per_stick,
                    hint=hint,
                )

    def create_op_spec(
        self,
        op: str,
        is_reduction: bool,
        args: Sequence[TensorArg],
        op_info: dict[str, Any],
        indirect_var_names: "frozenset[str] | None" = None,
    ) -> OpSpec:
        from torch_spyre._inductor.constants import SPYRE_FP8_OPS

        for arg in args:
            if _is_indirect_index_arg(arg, indirect_var_names):
                continue
            # Check if operation supports the argument's dtype
            if not (
                op in (IDENTITY_OP, SHUFFLE_OP)
                or (
                    op == RESTICKIFY_OP
                    and arg.device_dtype in RESTICKIFY_SUPPORTED_DEVICE_DTYPES
                )
                or DtypeOpTable.is_dtype_op(op)
                or (op in SPYRE_FP32_OPS and arg.device_dtype == DataFormats.IEEE_FP32)
                or (
                    op in SPYRE_INT32_OPS and arg.device_dtype == DataFormats.IEEE_INT32
                )
                or (
                    (op in SPYRE_INT16_OPS or op_info.get(INT16_WORDS_KEY))
                    and arg.device_dtype == DataFormats.SENINT16
                )
                or (
                    op in SPYRE_I16_TO_FP32_OPS
                    and arg.device_dtype == _i16_to_fp32_format(arg.is_input)
                )
                or (op in SPYRE_BITWISE_OPS and arg.device_dtype in _LANE_BITS)
                or arg.device_dtype == DataFormats.SEN169_FP16
                or (
                    op in SPYRE_FP8_OPS
                    and arg.device_dtype
                    in [DataFormats.SEN143_FP8, DataFormats.SEN152_FP8]
                )
                or _is_sen1p5_bf16_matmul_input(op, arg)
            ):
                raise Unsupported(f"{op} on {arg.device_dtype}")
        _check_sen1p5_matmul_inputs(op, args)

        it_space = iteration_space(self.current_node)

        output_args = [arg for arg in args if not arg.is_input]
        assert len(output_args) == 1, (
            f"{op} has {len(output_args)} output args; an OpSpec should have "
            f"exactly one"
        )
        ir_node = self.current_node.node  # ComputedBuffer

        assert self._output_valid_elements is not None, (
            "self._output_valid_elements should have been set by the "
            "output's create_tensor_arg"
        )
        it_space = pad_iteration_space(
            it_space,
            output_args[0].device_coordinates,
            self._output_valid_elements,
            [(arg.device_coordinates, arg.device_size) for arg in args],
        )
        self._output_valid_elements = None

        for arg, view in self._pending_lx_ownership:
            assert any(a is arg for a in args), (
                f"deferred LX arg {arg.name} is not an argument of {op}"
            )
            arg.work_division = work_division_from_view(
                view,
                arg.device_size,
                arg.device_coordinates,
                it_space,
                allow_extended=_spyre_config.lx_extended_ownership,
            )
        self._pending_lx_ownership = []

        it_space_extended = iteration_space_with_splits(
            ir_node, self.current_node.read_writes, it_space
        )
        # Build per-level tiled_symbols (innermost first) for this op.
        # loop_tiled_dims / loop_tiled_reduction_dims are lists of per-level
        # dim-index lists, outermost first — so we build outermost-first then
        # reverse to get innermost-first for tiled_symbols storage.
        #
        # Each level at which something moves gets a single minted symbol via
        # _get_or_mint_level_symbol, shared with the same (op, level) symbol
        # _index_tile_advance mints when building each TensorArg's
        # device_tile_advance_expr -- so device_tile_advance_expr.coeff(sym)
        # resolves to that level's own contribution regardless of how many host dims
        # it tiles.
        loops = enclosing_loops(ir_node)
        raw_tiled_dims = [loop.tiled_dims for loop in loops]
        raw_tiled_red_dims = [loop.tiled_reduction_dims for loop in loops]
        # A dim tiled down to a per-tile extent of 1 is squeezed out of the op's own
        # iteration space entirely (no d{i} symbol survives), so it is invisible to
        # loop_tiled_dims/loop_tiled_reduction_dims and only advances through the
        # index. A level is named if anything advances at it, whether the op tiles
        # a dim there or not: otherwise the minted symbol shows up in
        # device_tile_advance_expr but never in OpSpec.tiled_symbols, and
        # superdsc.py's affine-stride extraction (which only walks tiled_symbols)
        # silently drops the advance, leaving the tensor's address pinned across
        # that level's iterations instead of stepping through it.
        advancing = advancing_levels(ir_node)
        n_levels = max(len(raw_tiled_dims), len(raw_tiled_red_dims))

        tiled_symbol_trip_counts: dict = {}
        tiled_syms: list[list] = []
        if n_levels > 0:
            loop_count = [loop.trip_count for loop in loops]

            op_name = ir_node.get_operation_name()
            tiled_syms_per_level_outermost: list[list] = []
            for lvl in range(n_levels):
                level_syms: list = []
                has_any_tiled_dim = (
                    lvl in advancing
                    or (lvl < len(raw_tiled_dims) and raw_tiled_dims[lvl])
                    or (lvl < len(raw_tiled_red_dims) and raw_tiled_red_dims[lvl])
                )
                if has_any_tiled_dim:
                    level_syms.append(self._get_or_mint_level_symbol(lvl, op_name))
                tiled_syms_per_level_outermost.append(level_syms)
                if lvl < len(loop_count):
                    # Not int(): a symbolic count has no single value and int()
                    # on one raises. What the SDSC needs here is the dimension's
                    # largest extent. See max_trip_count.
                    trip_count = max_trip_count(loop_count[lvl])
                    for sym in level_syms:
                        tiled_symbol_trip_counts[sym] = trip_count
            # Reverse so index 0 = innermost level.
            tiled_syms = list(reversed(tiled_syms_per_level_outermost))

        for _, (size_expr, _) in it_space_extended.items():
            if not (hasattr(size_expr, "free_symbols") and size_expr.free_symbols):
                continue
            declared = declared_dims_in(size_expr)
            if declared:
                # A declared dimension reaches a kernel only as the trip count of
                # a for_each_tile loop over it: the body is one static tile and
                # the loop runs for the size the launch reads. An op whose own
                # iteration space depends on it has no such loop, so it would be
                # built at one size, right there and silently wrong at every
                # other (#5937), or at the maximum and writing past an output
                # allocated at the real size. Refuse instead.
                raise Unsupported(
                    f"{op} ({ir_node.get_operation_name()}): its iteration space "
                    f"has size {size_expr}, which depends on the dimension(s) "
                    f"{sorted(declared)} declared with "
                    'tensor.to("spyre", dynamic=...), outside any for_each_tile '
                    "loop. A declared dimension is consumed by a for_each_tile "
                    "loop over it (dims=(d,), tile_size=granularity), whose body "
                    "sees one tile and whose trip count is bound at launch."
                )
            if finite_upper_or_none(size_expr) is None:
                logger.debug(
                    f"[create_op_spec] {size_expr} has no maximum and is specialised "
                    "to this compile's size; to vary it at runtime, declare it with "
                    'tensor.to("spyre", dynamic=...) and loop over it with for_each_tile'
                )
                continue
            # A size with a finite maximum (mark_dynamic(max=...) or torch._check)
            # but no declaration has no for_each_tile loop to carry it, and the
            # SDSC can only be built at one concrete size, so it is refused here.
            raise Unsupported(
                f"{op} ({ir_node.get_operation_name()}): its iteration space "
                f"has size {size_expr}, which has a finite maximum "
                "(mark_dynamic(max=...) or torch._check) but no declaration. A "
                'varying size is declared with tensor.to("spyre", dynamic=...) '
                "and consumed by a for_each_tile loop over it (dims=(d,), "
                "tile_size=granularity)."
            )

        # Provenance is a debug-only feature: a failure building the handle must
        # never break a compile. build_debug_handle is best-effort, but guard the
        # call site too so an unexpected node shape can't fail create_op_spec.
        try:
            debug_handle = build_debug_handle(ir_node)
        except Exception:  # noqa: BLE001 - provenance must never fail the build
            logger.warning(
                "debug_handle construction failed for op %s; continuing without "
                "provenance",
                op,
                exc_info=True,
            )
            debug_handle = None

        # Carry the node's full logical output ranges (NCHW, incl. unit dims)
        # so codegen can derive surviving dim roles and the channel count from
        # live IR instead of a lowering-time size snapshot.  Store raw ranges
        # (no int(): ranges may be symbolic); consumers convert only static
        # dims.  Populated for pools and convs (forward + depthwise) — the only
        # consumers — so other kernels' generated source is unchanged.
        node_output_ranges = (
            tuple(ir_node.data.ranges)
            if op in POOL_OPS | CONV_OPS
            and hasattr(ir_node, "data")
            and hasattr(ir_node.data, "ranges")
            else None
        )
        # The registry is keyed by the inserted destination buffer (``buf3``),
        # while scheduler nodes have operation names (``op3``). Certify the
        # identity from its write, which is the stable link between them.
        # Other writers of the destination, such as an LX context-switch
        # restore from its HBM dump, do not read the plan's source.
        written = V.graph.scheduler.mutation_real_name
        read_names = {
            written.get(dep.name, dep.name)
            for dep in self.current_node.read_writes.reads
            if isinstance(dep, MemoryDep)
        }
        relayout_plans = [
            plan
            for dep in self.current_node.read_writes.writes
            if isinstance(dep, MemoryDep)
            and (
                plan := materialized_lx_relayout_for_destination(
                    V.graph, written.get(dep.name, dep.name)
                )
            )
            is not None
            and plan.source_name in read_names
        ]
        if len(relayout_plans) > 1:
            raise RuntimeError("one operation writes multiple LX relayout destinations")
        if LX_RELAYOUT_INFO_KEY in op_info and not relayout_plans:
            raise RuntimeError("LX relayout marker has no matching registered plan")
        if relayout_plans:
            op_info = {**op_info, LX_RELAYOUT_INFO_KEY: True}

        op_spec = OpSpec(
            op,
            is_reduction,
            it_space_extended,
            args,
            op_info,
            tiled_symbols=tiled_syms,
            tiled_symbol_trip_counts=tiled_symbol_trip_counts,
            node_output_ranges=node_output_ranges,
            completed_producer_cores=(
                relayout_plans[0].completed_producer_cores if relayout_plans else ()
            ),
            completed_reduction_positions=(
                relayout_plans[0].completed_reduction_positions
                if relayout_plans
                else ()
            ),
            debug_handle=debug_handle,
        )
        # Finish the operation here, while its inputs and its node are live.
        # Every indirect symbol it can reference was bound by its own loads,
        # so the substitution known now is the one it needs.
        simplify_op_spec(
            op_spec,
            self.indirect_sizes,
            indirect_access_subs_from_kernel(self.indirect_vars)
            if self.indirect_vars
            else None,
            repeat_info=self._alignment_repeat_info,
            # The same answer work division used (``indirect_index_entry_syms``),
            # so alignment cannot count an index dim in entries where the plan
            # split it in sticks, as in a counted loop.
            # Named by the scheduler node's variables, which key the spec's
            # iteration space (work division names them by the op's own).
            entry_vars=(
                indirect_index_entry_syms(ir_node, self.current_node.read_writes)
                if self.indirect_vars
                else frozenset()
            ),
        )
        return op_spec

    def remove_kernel_local_buffers(self) -> None:
        """Remove scratchpad and pool buffers from the kernel's argument list.

        HBM pooling runs after the kernel is prepared, so this runs again at
        emission for the intermediates pooled in between. ``KernelArgs.output``
        resolves mutation aliases, so its real destination may appear only in
        ``output_buffers``, not in the recorded stores or inputs.
        """
        for name in OrderedSet(
            [
                *self.store_buffer_names,
                *self.args.input_buffers,
                *self.args.output_buffers,
            ]
        ):
            buf = V.graph.get_buffer(name)
            if buf is None:
                continue
            layout = buf.get_layout()
            if isinstance(layout, FixedTiledLayout) and (
                "lx" in layout.allocation or "hbm_pool" in layout.allocation
            ):
                # A name can be registered on several legs; each is pruned alone.
                if name in self.store_buffer_names:
                    self.remove_buffer(name)
                if name in self.args.input_buffers:
                    self.args.input_buffers[name] = REMOVED  # type: ignore[assignment]
                if name in self.args.output_buffers:
                    self.args.output_buffers[name] = REMOVED

    def load(self, name: str, index: sympy.Expr):
        """Codegen a load from an InputBuffer"""
        scheduler = getattr(V.graph, "scheduler", None)
        if scheduler is not None:
            name = scheduler.mutation_real_name.get(name, name)
        buf = V.graph.get_buffer(name)
        layout = buf.get_layout()
        if not isinstance(layout, FixedTiledLayout):
            raise Unsupported(f"{name} does not have FixedTiledLayout")
        index = sympy_subs(index, V.graph.sizevars.precomputed_replacements)
        if "lx" not in layout.allocation and "hbm_pool" not in layout.allocation:
            _ = self.args.input(name)

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                f"kernel_load: {name}, shape={[concretize_expr(s) for s in layout.size]}, "
                f"device_size={list(layout.device_layout.device_size)}"
            )

        return TensorAccess(name, index, layout)

    def store(
        self,
        name: str,
        index: sympy.Expr,
        value: RValue,
        mode: StoreMode = None,
    ) -> None:
        self._tile_advance_seen = {}
        self._tile_advance_symbols = {}
        self._alignment_repeat_info = {}
        self._pending_lx_ownership = []
        self._output_valid_elements = None
        # mutation_real_name maps mutation aliases to their real destination buffer. Resolve that here,
        # and mark the buf name as removed so the wrapper does not allocate it separately.
        real_dst_name = V.graph.scheduler.mutation_real_name.get(name, name)
        if real_dst_name != name:
            V.graph.removed_buffers.add(name)
        buf = V.graph.get_buffer(real_dst_name)
        layout = buf.get_layout()
        if not isinstance(layout, FixedTiledLayout):
            raise Unsupported(f"{real_dst_name} does not have FixedTiledLayout")
        # HBM-pool buffers are intermediates whose address is baked into the TensorArg
        # allocation dict; registering them as outputs would overflow SEGMENT_OFFSETS.
        # (lx buffers are already excluded from spyre_kernel_args in _tensor_arg.)
        # Also skip buffers marked as removed by Inductor's optimizer (e.g., by LX )
        # This can occur when SDPA decomposition creates intermediate
        # buffers that later get marked as dead code.
        real_dst_name = V.graph.scheduler.mutation_real_name.get(name, name)
        is_removed = real_dst_name in V.graph.removed_buffers
        if "hbm_pool" not in layout.allocation and not is_removed:
            # Pass the alias here, not real_dst_name: args.output resolves the
            # mutation alias internally. (load() passes the pre-resolved real
            # name to args.input, which does not resolve.)
            _ = self.args.output(name)
        index = sympy_subs(index, V.graph.sizevars.precomputed_replacements)
        dst = TensorAccess(name, index, layout)
        if real_dst_name != name:
            # Skip allocating an output buffer; this name is an alias to another buffer
            V.graph.removed_buffers.add(name)
        op_info: dict[str, Any] = {}
        if logger.isEnabledFor(logging.DEBUG):
            value_type = type(value).__name__
            logger.debug(
                f"kernel_store: {name} (type: {value_type}), shape={[concretize_expr(s) for s in layout.size]}, "
                f"device_size={list(layout.device_layout.device_size)}, op_info={op_info}"
            )

        if isinstance(value, UnimplementedOp):
            self.op_specs.append(value)
        elif isinstance(value, PointwiseOp):
            # Pointwise compute ops
            args: list[TensorArg] = []
            indirect_syms = _indirect_syms_used(value, self.indirect_vars)
            if indirect_syms:
                for sym in sorted(indirect_syms, key=str):
                    idx_tensor = self.indirect_vars[sym]
                    idx_arg = self.create_tensor_arg(
                        True,
                        idx_tensor.name,
                        idx_tensor,
                        opspec_name=idx_tensor.name,
                    )
                    self._check_indirect_index_step(idx_arg)
                    args.append(idx_arg)
            for input in value.arguments:
                if isinstance(input, TensorAccess):
                    args.append(self.create_tensor_arg(True, input.name, input))
                else:
                    raise Unsupported(f"unexpected argument {input} to {value.op}")
            args.append(self.create_tensor_arg(False, real_dst_name, dst))
            op_info.update(value.op_info)
            if value.op in SCAN_OPS:
                # Name of the scanned iteration symbol (a string, so it survives
                # op-spec cloning and serializes like other op_info values).
                op_info["scan_dim"] = str(
                    find_scan_var(
                        self.current_node.node,  # type: ignore[arg-type]
                        self.current_node.read_writes,
                    )
                )
            self.op_specs.append(
                self.create_op_spec(
                    value.op, False, args, op_info, self.indirect_var_names()
                )
            )
        elif isinstance(value, TensorAccess):
            # Reshapes, transposes, and other dataops.
            # Compute which indirect variables THIS operation actually uses:
            # - For gather: check source index for indirect symbols
            # - For scatter: check destination index for indirect symbols
            # Use the same filtering logic as PointwiseOp to avoid duplication.
            indirect_syms_used = (
                _indirect_syms_used(
                    value,
                    self.indirect_vars,
                    src_index=value.index,
                    dst_index=dst.index,
                )
                if self.indirect_vars
                else set()
            )

            if indirect_syms_used:
                # Gather/scatter: coordinates are built with raw indirect symbols here;
                # create_op_spec applies indirect_access_subs during simplification.
                # Only add the indirect tensors that this specific operation uses.
                args = []
                for sym in sorted(indirect_syms_used, key=str):
                    idx_tensor = self.indirect_vars[sym]
                    idx_arg = self.create_tensor_arg(
                        True,
                        idx_tensor.name,
                        idx_tensor,
                        opspec_name=idx_tensor.name,
                    )
                    self._check_indirect_index_step(idx_arg)
                    args.append(idx_arg)
                args += [
                    self.create_tensor_arg(True, value.name, value),
                    self.create_tensor_arg(False, real_dst_name, dst),
                ]
                # Only pass indirect var names that this operation uses
                op_indirect_var_names = frozenset(
                    self.indirect_vars[sym].name for sym in indirect_syms_used
                )
            else:
                args = [
                    self.create_tensor_arg(True, value.name, value),
                    self.create_tensor_arg(False, real_dst_name, dst),
                ]
                op_indirect_var_names = None

            in_coords = args[-2].device_coordinates
            out_coords = args[-1].device_coordinates
            in_ea = args[-2].element_arrangement
            out_ea = args[-1].element_arrangement
            if is_restickify_coords(in_coords, out_coords):
                op = RESTICKIFY_OP
            elif _is_shuffle(in_ea, out_ea) and not indirect_syms_used:
                op = SHUFFLE_OP
            else:
                op = IDENTITY_OP
            op_spec = self.create_op_spec(
                op, False, args, op_info, op_indirect_var_names
            )
            self.op_specs.append(op_spec)
        else:
            raise Unsupported(f"store value of unexpected type {type(value)}")

    def store_reduction(
        self, name: str, index: sympy.Expr, value: ReductionOp | UnimplementedOp
    ) -> None:
        """Convert an RValue"""
        self._tile_advance_seen = {}
        self._tile_advance_symbols = {}
        self._alignment_repeat_info = {}
        self._pending_lx_ownership = []
        self._output_valid_elements = None
        buf = V.graph.get_buffer(name)
        layout = buf.get_layout()
        if not isinstance(layout, FixedTiledLayout):
            raise Unsupported(f"{name} does not have FixedTiledLayout")
        # HBM-pool buffers are intermediates whose address is baked into the TensorArg
        # allocation dict; registering them as outputs would overflow SEGMENT_OFFSETS.
        # (lx buffers are already excluded from spyre_kernel_args in _tensor_arg.)
        if "hbm_pool" not in layout.allocation:
            _ = self.args.output(name)
        index = sympy_subs(index, V.graph.sizevars.precomputed_replacements)
        dst = TensorAccess(name, index, layout)
        real_dst_name = V.graph.scheduler.mutation_real_name.get(name, name)
        if real_dst_name != name:
            # Skip allocating an output buffer; this name is an alias to another buffer
            V.graph.removed_buffers.add(name)
        if isinstance(value, UnimplementedOp):
            self.op_specs.append(value)
            return

        op_info = {}
        if hasattr(self.current_node.node.data, "op_info"):  # type: ignore[union-attr]
            op_info.update(self.current_node.node.data.op_info)  # type: ignore[union-attr]

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                f"kernel_store_reduction: {name} (op: {value.op}), shape={[concretize_expr(s) for s in layout.size]}, "
                f"device_size={list(layout.device_layout.device_size)}, op_info={op_info}"
            )

        if value.op in TWO_INPUT_REDUCTION_OPS:
            # Two-input reductions: matmul (activation @ weight) and conv2d
            # (activation * weight, reduced over in/ki/kj). Both build
            # [input, weight, output] tensor args.
            if (
                len(value.arguments) != 2
                or (not isinstance(value.arguments[0], TensorAccess))
                or (not isinstance(value.arguments[1], TensorAccess))
            ):
                raise Unsupported(f"invalid {value.op} arguments {value.arguments}")
            x = value.arguments[0]
            y = value.arguments[1]
            args = [
                self.create_tensor_arg(True, x.name, x),
                self.create_tensor_arg(True, y.name, y),
                self.create_tensor_arg(False, real_dst_name, dst),
            ]
            self.op_specs.append(self.create_op_spec(value.op, True, args, op_info))
        elif value.op in DEPTHWISE_CONV_REDUCTION_OPS:
            if (
                len(value.arguments) < 2
                or (not isinstance(value.arguments[0], TensorAccess))
                or (not isinstance(value.arguments[1], TensorAccess))
            ):
                raise Unsupported(
                    f"invalid depthwiseconv2dnative arguments {value.arguments}"
                )
            x = value.arguments[0]
            w = value.arguments[1]
            args = [
                self.create_tensor_arg(True, x.name, x),
                self.create_tensor_arg(True, w.name, w),
                self.create_tensor_arg(False, real_dst_name, dst),
            ]
            self.op_specs.append(self.create_op_spec(value.op, True, args, op_info))
        else:
            # All other reductions have exactly one input which is a tensor
            if (not len(value.arguments) == 1) or (
                not isinstance(value.arguments[0], TensorAccess)
            ):
                raise Unsupported(f"reduction operands: {value.arguments}")
            x = value.arguments[0]
            args = [
                self.create_tensor_arg(True, x.name, x),
                self.create_tensor_arg(False, real_dst_name, dst),
            ]
            self.op_specs.append(self.create_op_spec(value.op, True, args, op_info))

    def wrap_op_specs_in_loop(
        self, count: sympy.Expr, source: Any = None, enclosing: tuple = ()
    ) -> None:
        """Replace the current op_specs list with a single LoopSpec of the given count."""
        self.op_specs = [self.counted_loop(count, self.op_specs, source, enclosing)]

    @staticmethod
    def counted_loop(
        count: sympy.Expr, body: list, source: Any = None, enclosing: tuple = ()
    ) -> LoopSpec:
        """The one place a LoopSpec is built from a trip count.

        The outermost loop (wrap_op_specs_in_loop) and every nested level (the
        scheduler's _codegen_loop_body) both come through here, so each level's
        per-symbol bounds are resolved exactly once, and at codegen time, the
        last point the ShapeEnv is available.

        The ShapeEnv's replacements are applied to the count here, once, so a
        pair tied with ``torch._check(a == b)`` reaches the LoopSpec, its
        bounds, its sources and the bundle as the one surviving symbol. A count
        over a dimension nobody declared is refused here, the one place every
        level passes (see ``require_declared_count``).

        ``source`` is the ``LoopNode``'s ``count_source`` when the trip count is
        read on the device, and ``enclosing`` the induction variables of the
        loops around this one in the kernel, outermost first. The count buffer
        has no pool offset yet (pooling runs after this), so the source is kept
        on the LoopSpec and ``scheduler.resolve_count_sources`` turns it into the
        ``CountSource`` once pooling has run.
        """
        count = with_shape_env_replacements(count)
        require_declared_count(count)
        loop = LoopSpec(
            count=count,
            body=body,
            count_symbol_bounds=symbolic_count_bounds(count),
            pending_count_source=(
                None if source is None else (source, tuple(enclosing))
            ),
        )
        return loop

    def check_op_specs(self) -> None:
        """Validate and log the finished operation sequence after loop wrapping."""

        if _spyre_config.validate_op_specs:
            validate_op_specs(self.op_specs, stage="after_simplification")
        if logger.isEnabledFor(logging.INFO):
            logger.info(
                "OP SPECS AFTER SIMPLIFICATION\n%s",
                format_op_spec_list(self.op_specs),
            )

    def _logical_size_for(self, name: str) -> "list | None":
        """The LOGICAL, PyTorch-visible size of a launch argument, or None.

        Not the device geometry. Under a max-strided reservation the two differ
        deliberately, and it is the logical size that varies per call, which is
        what a loop bound has to track. Reading the device size here would make
        every launch run the maximum number of trips while appearing to work.
        """
        node = getattr(V.graph, "graph_inputs", {}).get(name)
        if node is None:
            # The name may not be a buffer at all. try_get_buffer says so with
            # None, where get_buffer raises.
            node = V.graph.try_get_buffer(name)
            if node is None:
                return None
        try:
            return list(node.get_size())
        except NotImplementedError:
            # A nameless IRNode, e.g. a shape expression rather than a buffer.
            return None

    def _resolve_loop_dimension_sources(self, actuals: list[str]) -> None:
        """Record which launch argument and dim each symbolic count reads from.

        The bundle declares one ``input_arg`` per varying dimension and the
        runtime fills it from ``inputs_outputs[arg_index].size(dim_index)`` on
        every launch. Nothing downstream can work that mapping out: ``TensorArg``
        carries device geometry rather than logical sizes, and by bundle
        generation the FX graph is gone. Here both the argument ordering and the
        buffer layouts are still live, and ``actuals`` is the same list
        ``arg_index`` is assigned from just above, so the indices agree by
        construction.

        A symbol that cannot be placed is LEFT OUT rather than guessed, and
        bundle generation then refuses to declare a parameter for it. That is the
        right failure: a wrong ``(arg_index, dim_index)`` would bind the wrong
        number and be silently wrong on every launch rather than once.

        Matched by symbol NAME, because that is what survives the reload. See
        pass_utils.decompose_tiled_count.
        """
        loops = [
            loop for loop in walk_loop_specs(self.op_specs) if loop.count_symbol_bounds
        ]
        if not loops:
            return

        sizes = {name: self._logical_size_for(name) for name in actuals}
        for loop in loops:
            sources: dict[str, tuple[int, int]] = {}
            for sym_name in loop.count_symbol_bounds:
                placed = _place_symbol(sym_name, actuals, sizes)
                if placed is None:
                    logger.warning(
                        "[symbolic-loop] could not place symbol %s on any launch "
                        "argument, so the runtime has nothing to bind and the "
                        "bundle will refuse to declare a parameter for it. "
                        "Looked at %s",
                        sym_name,
                        {
                            name: [str(e) for e in (size or [])]
                            for name, size in sizes.items()
                        },
                    )
                    continue
                sources[sym_name] = placed
            loop.count_symbol_sources = sources
            if sources:
                logger.info(
                    "[symbolic-loop] count=%s reads its dimension(s) from %s",
                    loop.count,
                    {name: f"args[{a}].size({d})" for name, (a, d) in sources.items()},
                )

    def codegen_kernel(self):
        """Bind the argument list and HBM addresses, then print the finalized OpSpecs.

        Everything else was final at preparation; only what HBM pooling decided
        afterwards is bound here.
        """

        sympy_str = _sympy_literal
        self.remove_kernel_local_buffers()
        # Compute live, deduped call-arg list from names in spyre_kernel_args.
        # python_argdefs() includes all registered names from load()/store(),
        # but spyre_kernel_args only has those surviving to the final op specs
        # (excludes dead names like gather indices folded away by simplify_op_spec).
        # Use this list for arg_index assignment so positional .run() args match.
        live_names = {name for name, _ in self.spyre_kernel_args}
        actuals = []
        seen_actuals: set[str] = set()
        for name in self.args.python_argdefs()[1]:
            if name in live_names and name not in seen_actuals:
                seen_actuals.add(name)
                actuals.append(name)
        self._live_call_arg_names = actuals
        has_pool_allocations = self.pool_size > 0

        for name, tensor_arg in self.spyre_kernel_args:
            if "hbm_pool" in tensor_arg.allocation:
                continue  # pooled after preparation; addressed inside the pool
            tensor_arg.arg_index = actuals.index(name)
            if _spyre_config.bundle_symbolic_args:
                # On the symbolic path the HBM address is provided at runtime
                # via input_arg_extract; start_address is never used as a
                # literal address.  Use the arg_index itself as a small,
                # positive, human-readable sentinel that is clearly not a
                # real HBM address (which are O(16 GB) apart).
                tensor_arg.allocation["hbm"] = tensor_arg.arg_index
            else:
                tensor_arg.allocation["hbm"] = SEGMENT_OFFSETS[
                    tensor_arg.arg_index + 1
                    if has_pool_allocations
                    else tensor_arg.arg_index
                ]

        self._resolve_loop_dimension_sources(actuals)

        buf = IndentedBuffer()
        buf.writeline("[")
        with buf.indent():
            _codegen_op_spec_list(self.op_specs, buf, sympy_str)
        buf.writeline("]")
        return buf.getvalue()

    def _kernel_uses_hbm_pool(self) -> bool:
        """Return True if any op in this kernel references an HBM-pool-allocated tensor."""
        return uses_hbm_pool(self.op_specs)

    def call_kernel(self, name: str, node=None):
        """Codegen a call to this kernel.

        When config.frontend_pool_allocation is False (default), this
        kernel's own HBM pool tensor (if any) is allocated by the generated
        MLIR itself, via sdscbundle.device_mem_allocate -- there is no
        Python-side pool tensor to allocate or free here. When True, a
        real pool tensor is allocated immediately before and freed
        immediately after this kernel's .run() call, scoping its lifetime
        tightly to this one bundle's execution.

        The pool tensor, when there is one, is call argument 0, ahead of the
        tensor arguments. The KTIR emitter opens the kernel's signature with a
        matching leading slot (``KernelPlan.parameters``).
        """
        wrapper = V.graph.wrapper_code
        call_args = []

        uses_pool = self._kernel_uses_hbm_pool()
        # name is unique across kernels per Inductor's wrapper codegen --
        # kernels are deduped by src_code, but each kept kernel still gets
        # its own unique name -- so deriving the pool variable name from it
        # is collision-free without any extra bookkeeping here.
        pool_var_name = f"_pool_{name}"
        emit_pool_tensor = uses_pool and _spyre_config.pool_allocated_by_frontend()
        if emit_pool_tensor:
            device = V.graph.get_current_device_or_throw()
            wrapper.writeline(
                f"{pool_var_name} = spyre_empty_with_layout("
                f"({self.pool_size},), (1,), torch.uint8, "
                f"SpyreTensorLayout(device_size=[{self.pool_size}], "
                f"stride_map=[1], device_dtype=DataFormats.SENINT8, "
                f"valid_elements={{(0,): {self.pool_size}}}), "
                f"device={device_expr(device)})"
            )
            call_args.append(pool_var_name)

        # Use live call args computed in codegen_kernel() to keep positional
        # .run() args in sync with arg_index values baked into op specs.
        assert self._live_call_arg_names is not None, (
            "call_kernel() requires codegen_kernel() to have run first"
        )
        call_args.extend(self._live_call_arg_names)

        call_args_str = ", ".join(call_args)
        wrapper.writeline(f"{name}.run({call_args_str})")
        if emit_pool_tensor:
            wrapper.writeline(f"del {pool_var_name}")

    def emit_layout_restores(self, restores) -> None:
        """Emit set_spyre_tensor_layout wrapper calls after this kernel's run.

        The scheduler selects and dedups the restores; this kernel just writes
        them into the wrapper alongside its own call, using the same wrapper.
        """
        wrapper = V.graph.wrapper_code
        for target_name, alt_stl in restores:
            wrapper.writeline(f"set_spyre_tensor_layout({target_name}, {alt_stl!r})")


def _indirect_syms_used(
    value,
    indirect_vars: "dict[sympy.Symbol, TensorAccess]",
    src_index: "sympy.Expr | None" = None,
    dst_index: "sympy.Expr | None" = None,
) -> "set[sympy.Symbol]":
    """Return the subset of indirect_vars keys that appear in value's indices.

    For PointwiseOp: checks all argument indices (via value.arguments).
    If src_index is provided (for gather source indices), also checks it.
    If dst_index is provided (for scatter destination indices), also checks it.
    """
    syms = set()
    if hasattr(value, "arguments"):
        syms = {
            s
            for inp in value.arguments
            if isinstance(inp, TensorAccess)
            for s in inp.index.free_symbols
            if s in indirect_vars
        }
    if src_index is not None:
        syms.update(s for s in src_index.free_symbols if s in indirect_vars)
    if dst_index is not None:
        syms.update(s for s in dst_index.free_symbols if s in indirect_vars)
    return syms


def _is_sen1p5_bf16_matmul_input(op: str, arg: TensorArg) -> bool:
    """A BFLOAT16 matmul input on 1p5 (the output stays DLFloat16)."""
    return (
        _spyre_config.sen1p5
        and op == BATCH_MATMUL_OP
        and arg.is_input
        and arg.device_dtype == DataFormats.BFLOAT16
    )


def _check_sen1p5_matmul_inputs(op: str, args: Sequence[TensorArg]) -> None:
    """On 1p5 a matmul takes BFLOAT16 inputs only. An input that is already
    BFLOAT16 on the device (a graph input or weight copied with
    ``.to("spyre", device_layout=...)`` and a BFLOAT16 SpyreTensorLayout) is
    used as it is. Any other input is refused here with a message, instead of
    failing later in the backend compiler. The backend compiler does support
    a DLFloat16-to-BFLOAT16 conversion op, but torch-spyre does not yet insert
    it automatically before a 1p5 matmul."""
    if not (_spyre_config.sen1p5 and op == BATCH_MATMUL_OP):
        return
    for arg in args:
        if arg.is_input and arg.device_dtype != DataFormats.BFLOAT16:
            raise Unsupported(
                f"{op} on {arg.device_dtype} for sen1p5: matmul inputs must "
                "be BFLOAT16 on the device; copy each operand with "
                '.to("spyre", device_layout=...) and device_dtype '
                "DataFormats.BFLOAT16 (an operand computed by another kernel "
                "is not supported yet)"
            )


def _is_indirect_index_arg(
    arg: TensorArg, indirect_var_names: "frozenset[str] | None"
) -> bool:
    """Return True if arg is an indirect index tensor (i.e. a gather index buffer).

    Uses the kernel-level indirect_var_names set, which is populated before
    create_op_spec is called and is always ground truth regardless of whether
    IndirectAccess substitution has run.
    """
    return arg.name is not None and bool(
        indirect_var_names and arg.name in indirect_var_names
    )


def _iter_op_specs(specs):
    """Yield every OpSpec in a (possibly nested) op-spec list, depth-first."""
    for item in specs:
        if isinstance(item, LoopSpec):
            yield from _iter_op_specs(item.body)
        elif isinstance(item, OpSpec):
            yield item


def uses_hbm_pool(specs) -> bool:
    """Return True if any op in ``specs`` references an HBM-pool-allocated tensor.

    This decides whether ``call_kernel`` passes the pool ahead of the kernel
    args when ``config.frontend_pool_allocation`` is set, so anything reading
    a kernel's ``.run()`` arguments has to agree with it -- hence a shared
    function rather than a copy per caller.
    """
    return any(
        "hbm_pool" in arg.allocation
        for op in _iter_op_specs(specs)
        for arg in op.args
        if isinstance(arg, TensorArg)
    )


def _place_symbol(sym_name: str, actuals: list[str], sizes: dict) -> "tuple | None":
    """The first ``(arg_index, dim_index)`` whose extent is this symbol.

    First rather than only: a dimension tied across two arguments is one symbol
    and either position binds the same value, so the first is as good as any.
    ``actuals`` order is what ``arg_index`` means, so it is iterated rather than
    the dict.

    Only an extent that IS the symbol matches. An argument whose dimension is a
    derived expression such as ``2*s0`` carries the size, but the runtime reads
    one dimension as is and cannot divide it back, so it is not a place to read
    ``s0`` from. With no exact match this returns None and bundle generation
    refuses the symbol, which is the safe failure.
    """
    for arg_index, name in enumerate(actuals):
        for dim_index, extent in enumerate(sizes.get(name) or ()):
            if str(extent) == sym_name:
                return arg_index, dim_index
    return None


def _sympy_literal(x: sympy.Expr) -> str:
    """One expression as a line of the generated kernel source.

    Module level rather than a closure so a round-trip test can serialize
    through the same function the real codegen uses. Note what this costs on the
    way back: ``sympify`` re-parses ``//`` into ``floor`` and drops the symbol's
    assumptions, so anything reading these back accepts both spellings and keys
    by name. See pass_utils.decompose_tiled_count.
    """
    if isinstance(x, IndirectAccess):
        name_sym = x.args[0]
        return f"IndirectAccess('{name_sym}')"
    return "sympify('" + str(x) + "')"


def _codegen_op_spec_list(specs, buf: IndentedBuffer, sympy_str) -> None:
    """Emit Python source for a list of OpSpec / UnimplementedOp / LoopSpec entries."""
    for op_spec in specs:
        if isinstance(op_spec, LoopSpec):
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"op_spec: LoopSpec(count={op_spec.count})")
            if op_spec.pending_count_source is not None:
                # Written out as is, the loop would run its maximum every time.
                raise RuntimeError(
                    f"LoopSpec(count={op_spec.count}) reached codegen with an "
                    "unresolved device-read count; resolve_count_sources must "
                    "run after pooling"
                )
            buf.writeline("LoopSpec(")
            with buf.indent():
                buf.writeline(f"count={sympy_str(op_spec.count)},")
                # Plain ints keyed by name, so this survives the round trip that
                # the count expression itself does not.
                if op_spec.count_symbol_bounds:
                    buf.writeline(
                        "count_symbol_bounds="
                        f"{_serialize_value(op_spec.count_symbol_bounds)},"
                    )
                if op_spec.count_symbol_sources:
                    buf.writeline(
                        "count_symbol_sources="
                        f"{_serialize_value(op_spec.count_symbol_sources)},"
                    )
                if op_spec.count_from_buffer is not None:
                    buf.writeline(
                        "count_from_buffer="
                        f"{_serialize_value(op_spec.count_from_buffer)},"
                    )
                buf.writeline("body=[")
                with buf.indent():
                    _codegen_op_spec_list(op_spec.body, buf, sympy_str)
                buf.writeline("],")
            buf.writeline("),")
        elif isinstance(op_spec, (UnimplementedOp, OpSpecUnimplementedOp)):
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"op_spec: UnimplementedOp({op_spec.op})")
            buf.writeline(f"UnimplementedOp(op='{op_spec.op}'),")
        else:
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    f"op_spec: {op_spec.op}, is_reduction={op_spec.is_reduction}, "
                    f"iteration_space={op_spec.iteration_space}, op_info={op_spec.op_info}"
                )
            buf.writeline("OpSpec(")
            with buf.indent():
                buf.writeline(f"op='{op_spec.op}',")
                buf.writeline(f"is_reduction={op_spec.is_reduction},")
                buf.writeline(
                    "iteration_space={"
                    + ", ".join(
                        [
                            sympy_str(k)
                            + ": ("
                            + sympy_str(v[0])
                            + ", "
                            + str(v[1])
                            + ")"
                            for k, v in op_spec.iteration_space.items()
                        ]
                    )
                    + "},"
                )
                buf.writeline(f"op_info={_serialize_value(op_spec.op_info)},")
                if op_spec.tiled_symbols:
                    buf.writeline(
                        "tiled_symbols=["
                        + ", ".join(
                            "[" + ", ".join(sympy_str(s) for s in level) + "]"
                            for level in op_spec.tiled_symbols
                        )
                        + "],"
                    )
                if op_spec.tiled_symbol_trip_counts:
                    trip_counts_str = ", ".join(
                        f"{sympy_str(sym)}: {count}"
                        for sym, count in op_spec.tiled_symbol_trip_counts.items()
                    )
                    buf.writeline(f"tiled_symbol_trip_counts={{{trip_counts_str}}},")
                if op_spec.core_id_to_work_slice is not None:
                    core_map = ", ".join(
                        f"{sympy_str(dim)}: {sympy_str(slot)}"
                        for dim, slot in op_spec.core_id_to_work_slice.items()
                    )
                    buf.writeline(f"core_id_to_work_slice={{{core_map}}},")
                if op_spec.node_output_ranges is not None:
                    # Must survive the OpSpec -> generated-source -> exec
                    # round-trip: pool/conv codegen reads it to align dim labels
                    # and the channel-count fallback.  Ranges are sympy Exprs;
                    # sympy_str emits eval-able sympify(...) calls.
                    buf.writeline(
                        "node_output_ranges=("
                        + "".join(
                            sympy_str(r) + ", " for r in op_spec.node_output_ranges
                        )
                        + "),"
                    )
                if op_spec.completed_producer_cores:
                    buf.writeline(
                        f"completed_producer_cores={op_spec.completed_producer_cores!r},"
                    )
                if op_spec.completed_reduction_positions:
                    buf.writeline(
                        "completed_reduction_positions="
                        f"{op_spec.completed_reduction_positions!r},"
                    )
                if op_spec.debug_handle is not None:
                    # Source-to-kernel provenance must survive the OpSpec ->
                    # generated-source -> exec round-trip. DebugHandle/SourceLoc
                    # are frozen dataclasses, so repr() is eval-able; the
                    # generated wrapper header imports both names.
                    buf.writeline(f"debug_handle={op_spec.debug_handle!r},")
                buf.writeline("args=[")
                with buf.indent():
                    for arg in op_spec.args:
                        buf.writeline("TensorArg(")
                        with buf.indent():
                            buf.writeline(
                                f"is_input={arg.is_input}, arg_index={arg.arg_index}, device_dtype={arg.device_dtype},"
                            )
                            buf.writeline(f"device_size={arg.device_size},")
                            buf.writeline(
                                "device_coordinates=["
                                + ", ".join(
                                    [sympy_str(e) for e in arg.device_coordinates]
                                )
                                + "],"
                            )
                            buf.writeline(f"allocation={arg.allocation!r},")
                            if arg.name is not None:
                                buf.writeline(f"name={arg.name!r},")
                            if arg.kernel_local:
                                buf.writeline("kernel_local=True,")
                            if arg.replicated_scalar:
                                buf.writeline("replicated_scalar=True,")
                            if arg.non_unified_shard_bytes:
                                buf.writeline(
                                    "non_unified_shard_bytes="
                                    f"{arg.non_unified_shard_bytes},"
                                )
                            if arg.non_unified_offset_bytes:
                                buf.writeline(
                                    "non_unified_offset_bytes="
                                    f"{arg.non_unified_offset_bytes},"
                                )
                            if arg.non_unified_shard_dim is not None:
                                buf.writeline(
                                    "non_unified_shard_dim="
                                    f"{sympy_str(arg.non_unified_shard_dim)},"
                                )
                            if arg.device_tile_advance_expr is not None:
                                buf.writeline(
                                    "device_tile_advance_expr="
                                    f"{sympy_str(arg.device_tile_advance_expr)},"
                                )
                            if arg.element_arrangement != ElementArrangement.STANDARD:
                                buf.writeline(
                                    f"element_arrangement={arg.element_arrangement},"
                                )
                            if arg.work_division is not None:
                                splits = ", ".join(
                                    f"{sympy_str(dim)}: {split}"
                                    for dim, split in arg.work_division.work_slices.items()
                                )
                                core_map = ", ".join(
                                    f"{sympy_str(dim)}: {sympy_str(slot)}"
                                    for dim, slot in arg.work_division.core_id_to_work_slice.items()
                                )
                                buf.writeline(
                                    "work_division=TensorWorkDivision("
                                    f"work_slices={{{splits}}}, "
                                    f"core_id_to_work_slice={{{core_map}}}"
                                    + (
                                        f", num_cores={arg.work_division.num_cores}"
                                        if arg.work_division.num_cores is not None
                                        else ""
                                    )
                                    + "),"
                                )
                        buf.writeline("),")
                buf.writeline("]")
            buf.writeline("),")


def _restickify_restore_elided_dim(op_spec) -> None:
    """Restore a restickify's elided size-1 dim BEFORE align_tensors (in place).

    A restickify swaps which host dim lands inside the 128-byte stick.  When the
    dim on EITHER side of the swap has host size 1, upstream Inductor squeezes it
    away and never emits a loop symbol for it, so exactly one operand's
    within-stick (last) coordinate collapses to the constant ``0`` -- the
    "elided" operand (the other, unaffected operand is "intact"). With no
    iteration symbol the two operands disagree on which dim carries the stick and
    the backend cannot build a dimension mapping.

    align_tensors matches operands by shared symbol, so we restore the dim here,
    just before align runs -- creating one fresh symbol ``new_sym`` shared by both
    operands reduces the size-1 case to the ordinary N>=2 path where both carry a
    within-stick symbol. Doing it later (e.g. at SDSC time, or in the scheduler's
    ``mark_run``) is too late to affect the descriptor align has already built.
    The two operands are rebuilt to share ``new_sym`` (64 = fp16 stick elements):

    - ELIDED operand: its stick is rebuilt as
      ``[floor(new_sym/64)] + real_dims + [Mod(new_sym, 64)]``.
    - INTACT operand: ``new_sym`` binds to the size-64 gap dim that covers the
      64-plane sweep (``restickify_sweep_dim``), the one the padding pass
      (``_pad_elided_dim``) adds just outside the stick dim.  ``new_sym`` has
      iteration RANGE 1, so it only ever takes the value 0: SDSC codegen's
      back-gap mechanism absorbs the size-64-vs-range-1 gap and it contributes
      no real stride to either operand.
    """
    assert len(op_spec.args) == 2, f"restickify op_spec has {len(op_spec.args)} args"
    in_arg, out_arg = op_spec.args[0], op_spec.args[1]

    def _stick_sym(arg):
        syms = tuple(arg.device_coordinates[-1].free_symbols)
        assert len(syms) <= 1, f"expected 0 or 1 free symbols, got {len(syms)}"
        return syms[0] if syms else None

    in_sym = _stick_sym(in_arg)
    out_sym = _stick_sym(out_arg)
    # Both-intact is the ordinary N>=2 case; nothing to restore.
    if in_sym is not None and out_sym is not None:
        return
    # Both-elided would mean neither operand's within-stick coord carries a
    # free symbol, contradicting is_restickify_coords's own free-symbol-mismatch test.
    assert not (in_sym is None and out_sym is None), "both operands elided"

    stick_size = in_arg.device_dtype.elems_per_stick()

    def _restore(new_sym, elided_arg, intact_arg) -> None:
        # Rebuild the elided stick as [floor(new_sym/64)] + reals + [Mod(new_sym, 64)].
        elided_coords = list(elided_arg.device_coordinates)
        elided_size = list(elided_arg.device_size)
        real_coords, real_sizes = [], []
        for i in range(len(elided_coords) - 1):  # exclude within-stick
            if elided_coords[i].free_symbols:
                real_coords.append(elided_coords[i])
                real_sizes.append(elided_size[i])
        new_elided_coords = (
            [sympy.floor(new_sym / stick_size)]
            + real_coords
            + [sympy.Mod(new_sym, stick_size)]
        )
        new_elided_size = [1] + real_sizes + [stick_size]

        # Bind new_sym to the size-64 gap dim, so the descriptor's total size
        # matches the grown allocation. The grow always targets the intact
        # operand, so that dim is present here (asserted before we overwrite it).
        # Work division found it by the same rule to count its sweep in the span.
        intact_coords = list(intact_arg.device_coordinates)
        intact_size = list(intact_arg.device_size)
        gap = restickify_sweep_dim(
            intact_size, intact_arg.stride_map, intact_coords, stick_size
        )
        assert gap is not None, (
            f"restickify restore: expected padding-prepended size-{stick_size} "
            f"gap dim on the intact operand, got size={intact_size} "
            f"coords={intact_coords}"
        )
        intact_coords[gap] = new_sym

        # Range 1, not 64: new_sym only ever takes value 0, so it contributes
        # no real stride and the size-64 device slot is just back-gap padding.
        op_spec.iteration_space = {new_sym: (stick_size, 1), **op_spec.iteration_space}
        elided_arg.device_coordinates = new_elided_coords
        elided_arg.device_size = new_elided_size
        intact_arg.device_coordinates = intact_coords
        intact_arg.device_size = intact_size

    # Pick an unused name; new_sym is shared by both operands below so align
    # matches them as the same iteration var.
    used = set(op_spec.iteration_space.keys())
    for idx in itertools.count():
        new_sym = sympy.Symbol(f"rs{idx}")
        if new_sym not in used:
            break

    if in_sym is None:
        _restore(new_sym, in_arg, out_arg)
    else:
        # out_sym is None
        _restore(new_sym, out_arg, in_arg)


def _check_relayout_boundary(
    iteration_space: dict, source: TensorWorkDivision, destination: TensorWorkDivision
) -> None:
    """Domain divisibility and extent limits stay at the preparation boundary."""
    logical_cores = math.prod(int(split) for _, split in iteration_space.values())
    domains = {
        "operation": logical_cores,
        "source": source.physical_core_count,
        "destination": destination.physical_core_count,
    }
    execution_cores = max(domains.values())
    owners = {
        "source": math.prod(int(s) for s in source.work_slices.values()),
        "destination": math.prod(int(s) for s in destination.work_slices.values()),
    }
    if any(d <= 0 or execution_cores % d for d in domains.values()) or any(
        n <= 0 or domains[name] % n for name, n in owners.items()
    ):
        raise ValueError(
            "LX relayout operation and tensor core domains must divide the "
            f"execution domain; domains={domains}, owners={owners}"
        )
    oversized = {
        name: {
            str(dim): (int(split), int(iteration_space[dim][0]))
            for dim, split in division.work_slices.items()
            if sympy.sympify(iteration_space[dim][0]).is_number
            and int(split) > int(iteration_space[dim][0])
        }
        for name, division in (("source", source), ("destination", destination))
    }
    oversized = {name: dims for name, dims in oversized.items() if dims}
    if oversized:
        raise ValueError(
            f"LX relayout tensor split exceeds its aligned extent: {oversized}"
        )


def _has_staggered_ea(op_spec: OpSpec) -> bool:
    """Whether this op reads or writes a staggered arrangement, as padding decides.

    Mirrors ``insert_staggered_ea_padding``: a typecast, one input and one output
    differing in elements per stick, an op writing a DL16_TO_FP32 value, or a
    shuffle out of one.  A reduction is never a typecast: it keeps its input
    dtype, and a separate pointwise op converts the result.
    """
    if not op_spec.args:
        return False
    in_arg, out_arg = op_spec.args[0], op_spec.args[-1]
    in_eps = _arg_eps(in_arg)
    out_eps = _arg_eps(out_arg)
    is_typecast = (
        not op_spec.is_reduction and len(op_spec.args) == 2 and in_eps != out_eps
    )
    is_unstagger = op_spec.op == SHUFFLE_OP and any(
        arg.element_arrangement == ElementArrangement.DL16_TO_FP32
        for arg in op_spec.args
    )
    return (
        is_typecast
        or is_unstagger
        or out_arg.element_arrangement == ElementArrangement.DL16_TO_FP32
    )


def _arg_eps(arg: TensorArg) -> int:
    """Elements per stick of ``arg``'s layout.

    A multi-dim stick (such as ``[.., 64, 2]``) spans several device dims, so its
    element count is their product, not the last device dim. A single-dim stick
    is its last device dim.
    """
    dims = stick_dims_from_size(arg.device_size, arg.device_dtype.elems_per_stick())
    if len(dims) > 1:
        return math.prod(int(arg.device_size[d]) for d in dims)
    return int(arg.device_size[-1])


def _holds_stick_pair(arg: TensorArg, max_eps: int) -> bool:
    """Whether ``arg`` keeps a stick pair on the gap dim ``_pad_num_sticks`` prepends."""
    return (
        _arg_eps(arg) < max_eps
        and arg.stride_map is not None
        and arg.stride_map[0] == 0
        and arg.device_size[0] > 1
    )


def _add_size1_stick_var(op_spec: OpSpec, max_eps: int) -> None:
    """Give a size-1 stick dim a stick var, so its stick pair can be bound.

    A size-1 stick dim has no loop var, so no operand's stick coordinate names
    one and the pair's gap dim stays unbound.  SDSC codegen would then pad the
    stick dim to a whole wide stick, spanning the pair, and treat the unbound gap
    dim as a back gap besides: the pair counted twice, the access overruns the
    buffer.  The new var spans one stick of the side with more elements per
    stick; it is given to the operands holding the pair and, for a typecast, to
    both operands.  Other operands are broadcasts and keep their constant stick
    coordinate.
    """
    if any(arg.device_coordinates[-1].free_symbols for arg in op_spec.args):
        return
    pair_args = [arg for arg in op_spec.args if _holds_stick_pair(arg, max_eps)]
    if not pair_args:
        return
    is_typecast = (
        not op_spec.is_reduction
        and len(op_spec.args) == 2
        and len({_arg_eps(arg) for arg in op_spec.args}) == 2
    )
    targets = op_spec.args if is_typecast else pair_args
    stick_var = next(
        sym
        for idx in itertools.count()
        if (sym := sympy.Symbol(f"st{idx}")) not in op_spec.iteration_space
    )
    op_spec.iteration_space[stick_var] = (sympy.Integer(max_eps), 1)
    for arg in targets:
        arg.device_coordinates = [*arg.device_coordinates[:-1], stick_var]


def _adjust_for_staggered_ea(op_spec: OpSpec) -> None:
    """Make an op with a staggered arrangement iterate whole sticks.

    ``insert_staggered_ea_padding`` pads such an op's buffers to whole write
    groups (``write_group_elems``), but the op's iteration space still spans only
    the live elements.  This rounds the range of each stick var up to match, binds
    the stick index of an operand with fewer elements per stick to the dim holding
    its stick pair, and raises ``Unsupported`` when the rounded range reaches past
    a buffer padding could not grow.

    Runs before ``align_tensors``, which re-intersects the split work division
    planned with each stick var's stick count on the first operand.  On an
    unrounded range the two can share no factor, e.g. 96 FP32 elements are 3 FP32
    sticks against a 2-way split of 2 FP16 sticks.  The op then drops to one core
    on that dim, so its core mapping no longer matches the cores its LX operands
    were placed on, and kernel preparation moves those operands to HBM and
    prepares the kernels again.
    """
    max_eps = write_group_elems(
        {arg.element_arrangement for arg in op_spec.args},
        [_arg_eps(arg) for arg in op_spec.args],
    )
    _add_size1_stick_var(op_spec, max_eps)

    rounded_stick_vars = set()
    for arg in op_spec.args:
        coords = list(arg.device_coordinates)
        stick_coord = coords[-1]
        if not stick_coord.free_symbols:
            # A broadcast or size-1 stick dim has no stick var.
            continue
        # The stick-expression check upstream admits only one stick var.
        assert len(stick_coord.free_symbols) == 1, stick_coord
        (stick_var,) = stick_coord.free_symbols
        # Round the stick var's extent up to whole write groups, e.g. 96 -> 128 for
        # an FP32 <-> FP16 typecast.
        if stick_var in op_spec.iteration_space and stick_var not in rounded_stick_vars:
            extent, split = op_spec.iteration_space[stick_var]
            op_spec.iteration_space[stick_var] = (
                CeilDiv(extent, max_eps) * max_eps,
                split,
            )
            rounded_stick_vars.add(stick_var)

        eps = _arg_eps(arg)
        if eps == max_eps:
            # The rounded stick var spans exactly one of the operand's sticks.
            continue
        if any(stick_var in c.free_symbols for c in coords[:-1]):
            # Indexing already puts the stick index on an outer dim, as for a read
            # of whole pairs.
            continue
        # Every supported typecast halves or doubles the elements per stick.
        assert max_eps == 2 * eps, (max_eps, arg)

        # Find the dim holding the pair, to take the stick index.
        stride_map, size = arg.stride_map, arg.device_size
        assert stride_map is not None, arg
        if stride_map[0] == 0 and size[0] > 1:
            # The gap dim ``_pad_num_sticks`` prepends when the num-sticks dim holds
            # a single stick.  A size-1 dim with ``stride_map`` 0 is an elided
            # host dim instead.
            stick_index_dim = 0
        else:
            # The num-sticks dim, which steps the host by one stick.  Of the padded
            # operands, only a read of one stick of a wider buffer gets here, e.g.
            # ``x32[..., 64:96]``; a read of more sticks already indexes this dim.
            stick_stride = eps * stride_map[-1]
            candidate_dims = [
                d
                for d in range(len(size) - 1)
                if stride_map[d] == stick_stride and size[d] > 1
            ]
            if len(candidate_dims) != 1:
                # TODO: bind an operand whose stick pair is on no single dim,
                # e.g. one that padding left alone or with a folded num-sticks dim.
                raise Unsupported(
                    f"staggered read with no unique num-sticks dim {candidate_dims}: "
                    f"{arg}"
                )
            (stick_index_dim,) = candidate_dims
        stick_index_offset = coords[stick_index_dim]
        if not stick_index_offset.is_Integer:
            # TODO: support a pair whose position varies over the iteration.
            raise Unsupported(
                f"staggered read starting at a varying stick {stick_index_offset}: {arg}"
            )
        if stick_index_offset % 2 != 0:
            # A slice starting at the second stick of a pair, e.g.
            # ``x32[..., 32:64]``, unlike ``64:96``, is not supported (#7299): its
            # lanes run into the next pair.
            raise Unsupported(
                f"staggered read starting at stick {stick_index_offset}, inside a stick "
                f"pair: {arg}"
            )

        # The rounded stick var spans a pair of the operand's sticks, so its stick
        # coordinate becomes two: the stick index, on the dim holding the pair, and
        # the offset within the stick, innermost.  Otherwise lanes past the first
        # stick read beyond it, and a gap dim is left for align to treat as a
        # separate back gap.
        coords[stick_index_dim] = stick_index_offset + sympy.floor(stick_coord / eps)
        coords[-1] = sympy.Mod(stick_coord, eps)
        arg.device_coordinates = coords

    _check_rounded_extent_fits(op_spec, rounded_stick_vars)


def _check_rounded_extent_fits(op_spec: OpSpec, stick_vars: set) -> None:
    """Raise unless each operand holds every stick the rounded iteration reaches.

    ``_adjust_for_staggered_ea`` rounds the stick vars up to whole write groups,
    which the padding passes allocate for the buffers they own. A buffer they
    cannot pad, e.g. a graph input written by ``copy_``, ends at its live sticks,
    and an op iterating past them would read or write the memory behind it.
    Checks each device coordinate that varies only with one stick var, at the
    last value of that var. It covers static extents only: a coordinate or
    device size that is still symbolic passes unchecked.
    """
    for arg in op_spec.args:
        for dim, coord in enumerate(arg.device_coordinates):
            if len(coord.free_symbols) != 1:
                continue
            (var,) = coord.free_symbols
            if var not in stick_vars:
                continue
            last = coord.subs(var, op_spec.iteration_space[var][0] - 1)
            size = sympy.sympify(arg.device_size[dim])
            if last.is_Integer and size.is_Integer and last >= size:
                raise Unsupported(
                    f"{op_spec.op} iterates whole write groups up to device index "
                    f"{last} of dim {dim}, past the {size} of argument "
                    f"{arg.arg_index}: {arg}"
                )


def simplify_op_spec(
    op_spec,
    indirect_sizes=None,
    indirect_access_subs=None,
    *,
    repeat_info=None,
    entry_vars: "frozenset[sympy.Symbol]" = frozenset(),
):
    # Both parameters must be provided together for gather kernels — indirect_sizes
    # decomposes symbols in align_tensors; indirect_access_subs replaces them with IndirectAccess.

    if op_spec.op == RESTICKIFY_OP:
        # Restore a restickify's elided size-1 stick, creating a shared iteration
        # symbol on both operands, so align_tensors matches them by that symbol.
        _restickify_restore_elided_dim(op_spec)

    check_staggered_stick_reduction(op_spec, stage="before_simplification")
    if _has_staggered_ea(op_spec):
        # Iterate whole sticks before align_tensors re-intersects the planned split
        # with the first operand's stick count, so the split and LX placement survive.
        _adjust_for_staggered_ea(op_spec)

    # ``entry_vars`` (``indirect_index_entry_syms``) divide by entries, not sticks
    # (a core may own fewer than one stick of one), so alignment must not round
    # them up. They come from work division's own predicate, never rebuilt here.

    new_op_space_splits, new_tensors, work_division_remap = align_tensors(
        op_spec.iteration_space,
        [
            {
                "size": arg.device_size,
                "coordinates": arg.device_coordinates,
                "elems_per_stick": arg.device_dtype.elems_per_stick(),
            }
            for arg in op_spec.args
        ],
        indirect_sizes,
        repeat_info=repeat_info,
        entry_vars=entry_vars,
    )
    op_spec.iteration_space = new_op_space_splits

    for arg, t in zip(op_spec.args, new_tensors):
        if arg.work_division is not None:
            arg.work_division = remap_work_division(
                arg.work_division, work_division_remap
            )
        arg.device_size = t["size"]
        arg.device_coordinates = t["coordinates"]

        # Apply indirect_access_subs after align_tensors, so that indirect symbols
        # are decomposed as regular variables before substitution.
        if indirect_access_subs:
            arg.device_coordinates = [
                c.xreplace(indirect_access_subs) for c in arg.device_coordinates
            ]

    if op_spec.op in MATMUL_REDUCTION_OPS:
        _restore_matmul_loop_order(op_spec)
    _finalize_tensor_work_divisions(op_spec)
    is_relayout = is_lx_relayout_identity(
        op_spec.op,
        op_spec.args,
        op_spec.op_info,
        completed_producer_cores=op_spec.completed_producer_cores,
    )
    if is_relayout:
        source, destination = (arg.work_division for arg in op_spec.args)
        assert source is not None and destination is not None
        _check_relayout_boundary(op_spec.iteration_space, source, destination)
        op_spec.core_id_to_work_slice = dict(destination.core_id_to_work_slice)
    else:
        _finalize_core_mapping(op_spec, use_tensor_constraints=True)
        for arg in op_spec.args:
            arg.work_division = None


def _restore_matmul_loop_order(op_spec: OpSpec) -> None:
    """Make a matmul's reduction loop K its last loop again after alignment.

    Inductor orders matmul loops batch, M, N, K. The K-fast core order, the SDSC
    dim labels and the kernel provenance take K as the last loop. Alignment adds
    a range-1 loop after K for each elided device dimension, and it puts this
    loop in every tensor. Such a loop is a batch loop, so this step moves it to
    the front. ``matmul_reduction_dim`` finds K from its role. The order does not
    change when there is no single K, or when a tensor does not index a loop
    after K. The readers then take the last loop as K.
    """
    reduction = matmul_reduction_dim(op_spec.iteration_space, op_spec.args)
    if reduction is None:
        logger.debug("%s: no single reduction loop; loop order kept", op_spec.op)
        return
    dims = list(op_spec.iteration_space)
    trailing = dims[dims.index(reduction) + 1 :]
    if not trailing:
        return
    for arg in op_spec.args:
        indexed = {
            symbol
            for coordinate in arg.device_coordinates
            for symbol in sympy.sympify(coordinate).free_symbols
        }
        if not indexed.issuperset(trailing):
            logger.debug(
                "%s: loops %s after K are not in every tensor; loop order kept",
                op_spec.op,
                trailing,
            )
            return
    op_spec.iteration_space = {
        dim: op_spec.iteration_space[dim]
        for dim in trailing + dims[: dims.index(reduction) + 1]
    }


def _finalize_tensor_work_divisions(op_spec: OpSpec) -> None:
    """Verify committed tensor owners in the final aligned iteration space."""
    finalized = finalize_tensor_work_divisions(
        op_spec.iteration_space,
        [arg.work_division for arg in op_spec.args],
    )
    for arg, division in zip(op_spec.args, finalized):
        arg.work_division = division


def _finalize_core_mapping(
    op_spec: OpSpec, *, use_tensor_constraints: bool = False
) -> None:
    """Assign physical cores from an OpSpec's final aligned dimensions."""

    contiguous_dim = None
    if op_spec.iteration_space:
        if op_spec.op in MATMUL_REDUCTION_OPS:
            contiguous_dim = next(reversed(op_spec.iteration_space))
        elif is_k_fast_reduction(op_spec.op):
            # The planner's rule (pass_utils._k_fast_indexed): the inputs' loops
            # for topk, the output's for the others, so the two maps agree.
            topk = op_spec.op in TOPK_OPS
            indexed = {
                symbol
                for arg in op_spec.args
                if arg.is_input == topk
                for coordinate in arg.device_coordinates
                for symbol in sympy.sympify(coordinate).free_symbols
            }
            splits = {dim: split for dim, (_, split) in op_spec.iteration_space.items()}
            contiguous_dim = split_reduction_dim(splits, indexed)
    op_spec.core_id_to_work_slice = derive_operation_mapping(
        op_spec.iteration_space,
        [arg.work_division for arg in op_spec.args] if use_tensor_constraints else (),
        contiguous_dim=contiguous_dim,
    )
