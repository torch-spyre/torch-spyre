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

import dataclasses
import math
import struct
from collections import Counter
from collections.abc import Iterable
from typing import Any

from sympy import Expr, Integer, Mod, Symbol
from torch._inductor.virtualized import V

from torch_spyre._C import DataFormats, ElementArrangement
from torch_spyre._inductor import config as _spyre_config
from torch_spyre._inductor.constants import (
    is_fp32_held_index,
    BATCH_MATMUL_OP,
    CONV2D_DIM_LABELS,
    CONV2D_FWD_OP,
    CONV2D_LAYOUT_LABELS,
    CONV_DIM_LABELS,
    CONV_OPS,
    DEPTHWISE_CONV2D_OP,
    FP16_MAX,
    FP16_MIN,
    FP32TOINT32_OP,
    COUNT_NON_ZERO_OPS,
    FP8TODL16_OP,
    IDENTITY_OP,
    INPUT_DIM_LABELS,
    INT32TOFP32_OP,
    LAYOUT_LABELS,
    MATMUL_DIM_LABELS,
    MATMUL_LAYOUT_LABELS,
    MATMUL_REDUCTION_OPS,
    OUTPUT_DIM_LABELS,
    POOL_DIM_LABELS,
    POOL_OPS,
    QUANTSCALEPERTOKENFP8_OP,
    RESTICKIFY_OP,
    SCAN_OPS,
    SHUFFLE_OP,
    SPYRE_INT32_OPS,
    SPYRE_I16_TO_FP32_OPS,
    TOPK_OPS,
    INDEX_MASKING_OPS,
)
from torch_spyre._inductor.core_mapping import matmul_reduction_dim
from torch_spyre._inductor.dtype_ops import DtypeOpTable
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.indirect_access import (
    compute_indirect_max_dim_sizes,
    get_index_tensor_for_value,
    get_indirect_dim_symbols,
    get_indirect_layout_label,
    get_value_tensor_idx_for_index,
    is_index_tensor,
    is_indirect_value_tensor,
)
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.op_spec import (
    DebugHandle,
    IndirectAccess,
    OpSpec,
    TensorArg,
    TensorWorkDivision,
    is_lx_relayout_identity,
)
from torch_spyre._inductor.pass_utils import coeff_through_floor

from .compute_ops import SymbolKind, generate_sdsc, num_bytes

logger = get_inductor_logger("codegen.superdsc")


@dataclasses.dataclass
class SDSCArgs:
    layout: str
    dim_order: list[Symbol]
    data_format: DataFormats
    scales: dict[Symbol, Any]
    strides: dict[Symbol, Any]
    offsets: dict[Symbol, Any]
    max_dim_sizes: dict[Symbol, Any]
    allocation: dict[str, Any]
    start_address: int | Symbol
    backGap: dict[Symbol, int]
    work_division: TensorWorkDivision | None = None
    arg_index: int = -1
    is_index_tensor: bool = False
    related_value_tensor_idx: int = -1
    device_tile_advance_expr: Expr | None = None
    element_arrangement: ElementArrangement = dataclasses.field(
        default_factory=lambda: ElementArrangement.STANDARD
    )
    # Sharded storage: each core addresses its own chunk (see sharded_hbm.py).
    non_unified_shard_bytes: int = 0
    # SDSC-dim symbol of the shard dim (already mapped to the dim label),
    # when this arg is sharded storage; None otherwise. Read only by the
    # codegen guard verify_non_unified_split.
    non_unified_shard_dim: Symbol | None = None
    # Device bytes from each core's chunk start to its read, for a box read of
    # sharded storage (TensorArg.non_unified_offset_bytes); 0 otherwise.
    non_unified_offset_bytes: int = 0

    @property
    def bundle_local(self) -> bool:
        """Kept in the bundle's HBM pool or in LX, not a kernel argument."""
        return "hbm_pool" in self.allocation or "lx" in self.allocation

    @property
    def non_unified(self) -> bool:
        return self.non_unified_shard_bytes > 0 and not self.bundle_local

    def __str__(self) -> str:
        scales = ", ".join(f"{k}={v}" for k, v in self.scales.items())
        strides = ", ".join(f"{k}={v}" for k, v in self.strides.items())
        offsets = ", ".join(f"{k}={v}" for k, v in self.offsets.items())
        max_dim_sizes = ", ".join(f"{k}={v}" for k, v in self.max_dim_sizes.items())
        allocation = ", ".join(f"{k}={v}" for k, v in self.allocation.items())
        return (
            f"SDSCArgs(\n"
            f"  layout={self.layout},\n"
            f"  dim_order={self.dim_order}, \n"
            f"  data_format={self.data_format.name},\n"
            f"  scales=[{scales}],\n"
            f"  strides=[{strides}],\n"
            f"  offsets=[{offsets}],\n"
            f"  max_dim_sizes=[{max_dim_sizes}],\n"
            f"  allocation=[{allocation}],\n"
            f"  start_address={self.start_address}\n"
            f"  backGap={self.backGap}\n"
            f"  is_index_tensor={self.is_index_tensor}\n"
            f"  related_value_tensor_idx={self.related_value_tensor_idx}\n"
            f"  work_division={self.work_division}\n"
            f")"
        )


@dataclasses.dataclass
class SDSCSpec:
    opfunc: str
    execution_unit: str
    data_format: DataFormats
    num_inputs: int
    iteration_space: dict[Symbol, Any]
    num_cores: int
    work_slices: dict[Symbol, Any]
    core_id_to_work_slice: dict[Symbol, Any]
    padding: dict[Symbol, Any]
    layouts: dict[int, Any]
    args: list[SDSCArgs]
    constants: dict[str, Any]
    coordinate_masking: dict[Symbol, Any]
    conv_params: dict[str, Any] = dataclasses.field(default_factory=dict)
    indirect_access_indices: list[int] = dataclasses.field(default_factory=list)
    debug_handle: DebugHandle | None = None
    # Index of "samv-maskvalue" in constants_. Constant ids are assigned by
    # insertion order, so this is only 0 when the op carries no other constants;
    # ops that do (mean/avgpool add scaling_factor first) shift it (see #4390).
    masking_const_id: int = -1
    # Generic pool/window fields.  Neutral defaults mean generate_sdsc treats a
    # non-pool op exactly as before; parse_op_spec fills these for pool ops via
    # _avgpool_sdsc_fields, so compute_ops.py stays free of op-specific logic.
    padding_sizes: dict = dataclasses.field(default_factory=dict)
    padding_sizes_per_core: dict = dataclasses.field(default_factory=dict)
    pds_reuse: bool = False
    stick_replication: bool = False
    window_dims: frozenset = dataclasses.field(default_factory=frozenset)
    input_coord_padding: dict = dataclasses.field(default_factory=dict)
    input_coord_sizes: dict = dataclasses.field(default_factory=dict)
    emit_memorg_padding: bool = False
    completed_producer_cores: tuple[int, ...] = ()
    # SDSC label of the scanned dim (scanDim_); None for non-scan ops.
    scan_dim: Symbol | None = None

    def __str__(self) -> str:
        iter_space = ", ".join(f"{k}={v}" for k, v in self.iteration_space.items())
        slices = ", ".join(f"{k}={v}" for k, v in self.work_slices.items())
        layouts = "\n".join(
            f"    {label}: dim_order=[{', '.join(str(d) for d in info['dim_order'])}],"
            f" stick_dim_order={info['stick_dim_order']},"
            f" stick_size={info['stick_size']}"
            for label, info in self.layouts.items()
        )
        core_slice_map = ", ".join(
            f"{k}={v}" for k, v in self.core_id_to_work_slice.items()
        )
        psizes = ", ".join(f"{k}={v}" for k, v in self.padding_sizes.items())
        psizes_per_core = ", ".join(
            f"{k}={v}" for k, v in self.padding_sizes_per_core.items()
        )
        args = "\n".join("  " + line for a in self.args for line in str(a).splitlines())
        parts = [
            f"  opfunc={self.opfunc}",
            f"  exec_unit={self.execution_unit}",
            f"  data_format={self.data_format.name}",
            f"  num_inputs={self.num_inputs}",
            f"  iteration_space=[{iter_space}]",
            f"  work_slices=[{slices}]",
            f"  core_id_to_work_slice=[{core_slice_map}]",
            f"  padding_sizes=[{psizes}]",
            f"  padding_sizes_per_core=[{psizes_per_core}]",
            f"  layouts=[\n{layouts}\n  ]",
            f"  args=[\n{args}\n  ]",
        ]
        if self.padding:
            parts.append(
                f"  padding=[{', '.join(f'{k}={v}' for k, v in self.padding.items())}]"
            )
        if self.coordinate_masking:
            parts.append(
                "  coordinate_masking=["
                + ", ".join(f"{k}={v}" for k, v in self.coordinate_masking.items())
                + "]"
            )
        if self.constants:
            parts.append(
                f"  constants=[{', '.join(f'{k}={v}' for k, v in self.constants.items())}]"
            )
        return "SDSCSpec(\n" + "\n".join(parts) + "\n)"


# Pointwise ops whose *output* padding lanes are seeded to a deterministic value
# rather than left as allocator garbage. The mask covers the out-of-logical-range
# padding lanes of every padded output dim of the op (see _get_coordinate_mask:
# for an allowlisted op it masks each dim with padding > 0, not only the stick
# dim), so seeding them is safe for ANY consumer:
#   - a downstream contraction (matmul) reads them as an operand → the value is
#     chosen contraction-neutral so they add nothing;
#   - a downstream reduction masks its own padding anyway;
#   - a direct host read-out never includes padding lanes.
#
# The motivating case is the flash-attention numerator matmul (exp_scores @
# value): with an unpadded kv sequence (seqlen_kv % stick_size != 0) the final
# kv-stick's padding lanes are uninitialized, exp() of that garbage overflows
# fp16, and the overflow poisons the matmul. Value: SAMV substitutes it at the
# masked input coordinate before the op runs (same semantics as the reduction
# path, where "max" uses -inf), so exp(-inf) = 0 → the padded lanes contribute
# nothing.
#
# BANDAGE — scope is deliberately narrow, do not read this as general support:
#   - Only "exp" is covered: it is the one pointwise op on the SDPA kv axis that
#     turns garbage into a non-finite value. Other overflow-prone ops
#     (reciprocal, rsqrt, ...) are NOT handled and CANNOT be by this mechanism —
#     SAMV masks the op's INPUT, and for those ops no finite input maps to a
#     neutral output (there is no x with 1/x == 0). See #3290.
#   - Multi-dim masking is UNTESTED. SDPA only pads the stick dim, so in practice
#     _get_coordinate_mask emits a single-dim mask here. The comprehension will
#     emit a mask per padded dim if an op ever has more than one, but that path
#     has no test coverage — treat multi-padded-dim pointwise ops as unverified.
#   - Masking is unconditional by op-name, not gated on whether the output
#     actually feeds a contraction (that consumer analysis is not available at
#     this point in codegen). Safe (padding lanes are never valid data), but
#     broader than necessary. TODO(consumer-gating).
#
# STOPGAP: this op allowlist bakes a consumer-specific neutral value at
# production time because SpyreTensorLayout carries no record of the padded-stick
# state. The principled replacement is a padded-stick-state enum on the layout
# (set at DMA-in and at buffer allocation), which would let the compiler pick the
# right neutral value per consumer and elide pad/zero copies — tracked in #3290.
# Retire this dict once that lands.
#
# NOTE: the mask value is a large finite negative, not -inf. encode_constant()
# (module.cpp -> deeptools::FloatToFp16Bin) mis-encodes IEEE +-inf as a NaN bit
# pattern instead of the fp16 infinity encoding (confirmed empirically: -inf
# round-trips to NaN, not 0xFC00), so exp(-inf) never reaches the runtime as
# exp(-inf) -- it reaches it as exp(NaN), which poisons the output instead of
# masking it to 0. -1e4 is finite (encodes correctly) and still underflows
# exp() to exactly 0 in fp16 (fp16's smallest positive value is ~6e-8; anything
# below about -12 already underflows), so it produces the same masking effect
# without going through the broken infinity path.
#
# The max/min reduction identities below have the same encode_constant bug:
# _get_mask_value("max") fed float("-inf") through the same broken path, so a
# max-reduction's padded lanes were seeded with NaN instead of -inf. Unlike
# exp's poisoned-but-locally-contained NaN, max(x, NaN) == NaN -- the identity
# failure propagates through the whole reduction result, not just the padded
# lanes, which would poison any block_max = torch.amax(scores, dim=-1) whose
# padded lanes get reduced over. _FP16_MAX/_FP16_MIN are the most extreme
# finite fp16 values, so they lose (max)/win (min) against any real fp16 score
# while still encoding correctly.
# Aliases for the shared definitions in constants.py, which the pool lowering
# also needs (it cannot import codegen).  See the rationale for the finite
# extremes recorded alongside them there.
_FP16_MAX = FP16_MAX
_FP16_MIN = FP16_MIN

# 32-bit coordinate masking uses a repeating 16-bit pattern for the mask
# value. 0.0 (used for sum/mean) already satisfies this requirement.
# For max and min, the largest finite values with matching upper and lower
# 16-bit halves are constructed directly from their bit patterns.
_FP32_MIN = struct.unpack("<f", struct.pack("<I", 0xFF7FFF7F))[0]  # -3.40279751e38
_FP32_MAX = struct.unpack("<f", struct.pack("<I", 0x7F7F7F7F))[0]  # 3.39617752e38
_FP32_ALMOST_1 = struct.unpack("<f", struct.pack("<I", 0x3F803F80))[
    0
]  # 1.0019378662109375

_PADDING_MASK_VALUES: dict[str, dict[DataFormats, float]] = {
    "max": {
        DataFormats.SEN169_FP16: _FP16_MIN,
        DataFormats.IEEE_FP32: _FP32_MIN,
    },
    "min": {
        DataFormats.SEN169_FP16: _FP16_MAX,
        DataFormats.IEEE_FP32: _FP32_MAX,
    },
    "exp": {
        DataFormats.SEN169_FP16: -1e4,  # exp(-1e4) underflows to 0 in fp16; see NOTE above.
        DataFormats.IEEE_FP32: _FP32_MIN,
    },
    "reciprocal": {
        DataFormats.SEN169_FP16: float("inf"),
        DataFormats.IEEE_FP32: _FP32_MAX,
    },
    "rsqrt": {
        DataFormats.SEN169_FP16: float("inf"),
        DataFormats.IEEE_FP32: _FP32_MAX,
    },
    "log": {
        DataFormats.SEN169_FP16: 1,
        DataFormats.IEEE_FP32: _FP32_ALMOST_1,
    },
    "realdiv": {
        DataFormats.SEN169_FP16: float("inf"),
        DataFormats.IEEE_FP32: _FP32_MAX,
    },
}

_POINTWISE_PADDING_OPS: set[str] = {"exp", "reciprocal", "rsqrt", "log", "realdiv"}


def _get_mask_value(
    op: str, data_format: DataFormats = DataFormats.SEN169_FP16
) -> float:
    return _PADDING_MASK_VALUES.get(op, {}).get(data_format, 0.0)


def _get_matmul_coordinate_mask(
    iteration_space: dict,
    arg: SDSCArgs,
    dim_padding: dict,
    inputs: list[SDSCArgs],
) -> dict:
    """Mask the pure-padding lanes of a matmul's padded dim with 0.

    Either of two dims can be masked:

    - the output column dim N (``out``): iterated by the output and the kernel
      (second operand) but not by the activation. The backend masks every LXLU
      load whose stick holds it -- the kernel and the output read back for
      accumulation -- so the padding lanes are 0 rather than allocator garbage.
    - the reduction dim K: iterated by both inputs but not the output. The
      kernel's K rows are zero-padded by explicit copies ahead of the matmul,
      but the activation's K padding lanes hold whatever its producer left
      there (e.g. ``reciprocal`` of garbage = inf), and inf * 0 = NaN. Masking
      K zeroes those lanes. K is rounded up by ``_extend_matmul_k_to_padded``,
      which reports the padding it added.

    When both qualify, both are masked: the backend gives the activation's
    loads the K mask and the kernel's and output's the N mask. A symbolic dim
    is never masked (the iteration space holds its maximum, so a mask computed
    from it would not match the runtime extent).
    """
    if len(inputs) < 2:
        return {}
    activation, kernel = inputs[0], inputs[1]
    mask = {
        dim: [[iteration_space[dim] - padding, padding]]
        for dim, padding in dim_padding.items()
        if padding > 0
        and kernel.scales.get(dim) == 1
        and (
            # N: output column dim, not iterated by the activation.
            (arg.scales.get(dim) == 1 and dim not in activation.scales)
            # K: reduction dim, iterated by both inputs but not the output.
            or (activation.scales.get(dim) == 1 and dim not in arg.scales)
        )
    }
    return mask


def _get_coordinate_mask(
    iteration_space: dict,
    arg: SDSCArgs,
    dim_padding: dict,
    op: str = "",
    inputs: list[SDSCArgs] | None = None,
) -> dict:
    # Matmul path: mask the kernel's pure-padding columns (N) with 0, see
    # _get_matmul_coordinate_mask.
    if op == BATCH_MATMUL_OP:
        return _get_matmul_coordinate_mask(
            iteration_space, arg, dim_padding, inputs or []
        )
    # Reduction path: mask the stick dim being reduced (scale == -2), so the
    # padding lanes take the reduction identity.
    # Pointwise path: for allowlisted ops (e.g. exp feeding a matmul), also mask
    # EVERY padded output dim so its lanes are contraction-neutral. In practice
    # SDPA pads only the stick dim, so this emits a single-dim mask; the multi-dim
    # case is unexercised (see the BANDAGE note on _PADDING_MASK_VALUES).
    #
    # Skip the pointwise mask when an input is broadcast along a padded dim
    # (scale != 1, e.g. x / x.sum(-1, keepdim=True)). SAMV then substitutes the
    # mask value only into the inputs that iterate the dim, so realdiv computes
    # inf / y == inf instead of 0. Worse, for some widths (e.g. 6 sticks) the
    # backend applies the mask to valid lanes and corrupts the result,
    # whatever the mask value. Unmasked, the valid lanes are correct.
    mask_pointwise = op in _POINTWISE_PADDING_OPS and all(
        inp.scales.get(dim) == 1
        for inp in inputs or []
        for dim, padding in dim_padding.items()
        if padding > 0
    )
    return {
        dim: [[iteration_space[dim] - padding, padding]]
        for dim, padding in dim_padding.items()
        if padding > 0
        and dim in arg.scales
        and (arg.scales[dim] == -2 or mask_pointwise)
    }


# Pool spatial dim -> its window dim (POOL_DIM_LABELS order mb,i,j,out,ki,kj).
_POOL_WINDOW_OF = {
    Symbol(POOL_DIM_LABELS[1]): Symbol(POOL_DIM_LABELS[4]),
    Symbol(POOL_DIM_LABELS[2]): Symbol(POOL_DIM_LABELS[5]),
}


def _insert_unit_spatial_dim(
    dim_order: list[Symbol], dim: Symbol, ref_order: list[Symbol] | None
) -> list[Symbol]:
    """Insert a reinstated size-1 pool spatial ``dim`` at its physical position.

    ``dim_order`` runs innermost first.  A pool input addresses a spatial axis as
    ``out * stride + window``, so the spatial dim sits immediately OUTSIDE its
    window dim.  An arg without that window dim (the output) follows
    ``ref_order`` -- the input's order -- placing ``dim`` after the nearest dim
    that precedes it there.  Innermost is only the fallback when neither applies.
    """
    window = _POOL_WINDOW_OF.get(dim)
    if window in dim_order:
        pos = dim_order.index(window) + 1
        return dim_order[:pos] + [dim] + dim_order[pos:]
    if ref_order is not None and dim in ref_order:
        for prev in reversed(ref_order[: ref_order.index(dim)]):
            if prev in dim_order:
                pos = dim_order.index(prev) + 1
                return dim_order[:pos] + [dim] + dim_order[pos:]
    return [dim] + dim_order


def _calculate_device_stride(dev_dim_idx: int, device_size: list) -> int:
    return math.prod(device_size[-dev_dim_idx - 2 :])


def _pool_spatial_pitch_scale(
    arg, op_spec, symbol_mapping, window_symbols=()
) -> dict[int, tuple[int, int]]:
    """``{physical_axis: (numerator, denominator)}`` correcting a short W pitch.

    ``arg.device_size`` is BOTH the read set AND the stride basis (a stride is
    ``prod(device_size[axis+1:])``).  A windowed read factorizes a spatial axis
    into (outer, window) factors covering only the positions the window visits:
    a 128-wide axis pooled ``k=5 s=5`` becomes ``25 * 5 = 125``.  That read set is
    correct, and ``device_size`` cannot express the 3-element remainder -- 128 is
    not a multiple of the 5-wide window, which is exactly why ``paddingSizes_``
    carries ``totalSize_``/``unneededPad_`` separately.

    Only the INNERMOST spatial axis (W) matters, and only for strides whose
    product SPANS its whole (outer, window) pair.  W's own two strides are already
    right; the H strides above it are short because W's pitch is a factor in them:

        ki (H window) = W_pitch * C        8000 vs 8192
        i  (H out)    = s_h * W_pitch * C  40000 vs 40960

    H slack is harmless; W slack alone corrupts BOTH the column advance and the
    row advance, because W's pitch is a factor in every stride above it.

    Returns an empty dict when there is nothing to scale, so non-pool ops and
    exactly-tiling geometries are untouched.  Pairs with the residual clamp in
    views.py normalize_coordinates: the clamp raises the SPLIT dim's residual
    so the loop range fits; this scales the STRIDES that span the pair.
    """
    pool_params = (op_spec.op_info or {}).get("pool_params") or {}
    try:
        # Lowering stores the extent from ``x.get_size()`` (a sympy Integer); a
        # symbolic extent raises here and is left unscaled.
        in_w = int(pool_params["in_w"])
    except (KeyError, TypeError):
        return {}
    device_size = [int(v) for v in arg.device_size]

    # Identify W's (outer, window) pair from the COORDINATES, not from sizes.
    # Matching on ``device_size[axis] == kernel_w`` alone is unsafe: any unrelated
    # axis of that size collides, and a batch of 2 pooled with kernel_w 2 did
    # exactly that (device_size [1,4,2,4,2,2,64] for 2x3x8x8 k2 s2, where the
    # batch axis at index 5 equals kernel_w) -- the scan matched the batch and
    # rescaled strides on a geometry with no slack at all.
    #
    # The window axis is the one whose coordinate is the pool's *window* symbol.
    # The pair is (outer, window) adjacent with the window inside, and the SDSC
    # emits the W pair innermost of the two spatial pairs, so take the last such
    # pair before the stick.
    window_syms = {str(sym) for sym in (window_symbols or ())}
    if not window_syms:
        return {}
    pair_outer = None
    for outer in range(len(device_size) - 2, -1, -1):
        # device_coordinates carry the kernel's raw loop symbols; map them to the
        # SDSC dim labels the same way the surrounding code does.
        coord = arg.device_coordinates[outer + 1].subs(symbol_mapping)
        if {str(sym) for sym in coord.free_symbols} & window_syms:
            pair_outer = outer
            break
    if pair_outer is None:
        return {}
    covered = device_size[pair_outer] * device_size[pair_outer + 1]
    # ``covered`` may sit on EITHER side of the true extent, and both directions
    # corrupt the strides built above the pair by the same ratio:
    #   under (covered < in_w): windows tile a 128-wide axis as 25*5 = 125, so
    #     every enclosing stride is short by the 3-element remainder;
    #   over  (covered > in_w): a stride > kernel pool declares its window half as
    #     the STRIDE, so 13*10 = 130 overshoots 128 and the strides run long --
    #     measured as a 20-column-per-output-row drift on 1x64x128x128 k5 s10
    #     (``s * (covered - in_w) = 10 * 2``).
    # Only an exactly-tiling axis needs no correction.
    if covered <= 0 or covered == in_w:
        return {}

    # Only strides formed strictly OUTSIDE the pair span it.
    return {axis: (in_w, covered) for axis in range(pair_outer)}


def _unambiguous_physical_axis(
    arg: TensorArg, dim: Symbol, symbol_mapping: dict
) -> int | None:
    """Return the sole physical axis carrying ``dim``, if there is one.

    Coarse tiling can leave a constant physical axis in ``device_size`` after
    its loop role has moved to a ``LoopSpec``. Positional alignment between
    the remaining logical dimensions and physical axes is then invalid. A
    dimension carried by one non-lane coordinate still has an unambiguous
    physical axis, which is authoritative for its extent and stride.
    Dimensions factorized across multiple non-lane coordinates return
    ``None`` here and keep the established positional handling.
    """
    positions = [
        index
        for index, coordinate in enumerate(arg.device_coordinates[:-1])
        if dim in coordinate.xreplace(symbol_mapping).free_symbols
    ]
    return positions[0] if len(positions) == 1 else None


# SDSC dim labels for the conv2d padding (output-spatial) and window (kernel)
# axes. These labels are owned by codegen -- see the note on CONV2D_DIM_LABELS in
# constants.py -- so they are defined here rather than plumbed down from
# ``lower_convolution`` through ``op_info``.
_CONV2D_PAD_DIM_I = CONV2D_DIM_LABELS[2]
_CONV2D_PAD_DIM_J = CONV2D_DIM_LABELS[3]
_CONV2D_WINDOW_DIM_I = CONV2D_DIM_LABELS[-2]
_CONV2D_WINDOW_DIM_J = CONV2D_DIM_LABELS[-1]


def _is_conv2d_kernel_tensor(arg: TensorArg, tensor_position: int | None) -> bool:
    """Check if a tensor is a kernel tensor for conv2d ops.

    A conv2d kernel tensor is identified by its position in op_spec.args.
    This function centralizes the kernel identification logic.
    Called only for tensors in op_spec.args (via enumerate), so tensor_position is never -1.
    """
    return tensor_position == 1


def _get_device_dim_order(
    arg: TensorArg,
    symbol_mapping: dict,
    op_spec: OpSpec | None = None,
    tensor_position: int | None = None,
) -> tuple[list[Symbol], Symbol | None]:
    """Return (dim_order, stick_dim) for the arg's device layout after symbol substitution.

    For kernel tensors in conv ops (tensor_position==1):
    - Excludes size-1 output-spatial dimensions (i, j) since kernels have no spatial-output dependence.
    - Explicitly includes kernel dimensions (ki, kj) even if they don't appear in device_coordinates
      (e.g., when kernel_size=1, they don't iterate naturally but are still structural dimensions).
    """
    last_coord = arg.device_coordinates[-1].xreplace(symbol_mapping)
    free = sorted(last_coord.free_symbols, key=str)
    stick_dim = free[0] if free else None

    dim_order: list[Symbol] = []
    for i in range(len(arg.device_coordinates) - 2, -1, -1):
        coord = arg.device_coordinates[i]
        # Handle coordinates containing IndirectAccess — extract symbols from index tensor.
        if hasattr(coord, "has") and coord.has(IndirectAccess):
            if op_spec is not None and is_indirect_value_tensor(arg):
                index_arg = get_index_tensor_for_value(op_spec, arg)
                if index_arg is not None:
                    indirect_dims = get_indirect_dim_symbols(
                        arg, index_arg, symbol_mapping
                    )
                    for sym in indirect_dims:
                        if sym not in dim_order:
                            dim_order.append(sym)
            continue
        expr = coord.xreplace(symbol_mapping)
        if expr == 0 and stick_dim is not None and stick_dim not in dim_order:
            dim_order.append(stick_dim)
        for sym in sorted(expr.free_symbols, key=str):
            # For kernel tensors in conv ops, exclude size-1 output-spatial dimensions.
            # Kernels don't depend on output spatial position, so i and j (when size-1)
            # are synthetic placeholders that shouldn't affect kernel layout.
            skip_sym = False
            if (
                op_spec is not None
                and _is_depthwise_conv(op_spec.op)
                and _is_conv2d_kernel_tensor(arg, tensor_position)
                and str(sym) in ("i", "j")
            ):
                # sym is already mapped to "i" or "j", but iteration_space has the original c2/c3/z0/z1 names.
                # Find which original symbol maps to this i/j by looking up the reverse mapping.
                orig_sym = None
                for orig, mapped in symbol_mapping.items():
                    if str(mapped) == str(sym):
                        orig_sym = orig
                        break

                if orig_sym is not None and orig_sym in op_spec.iteration_space:
                    size_expr, _ = op_spec.iteration_space[orig_sym]
                    sym_size = _concretize_for_sdsc(size_expr)
                    if sym_size == 1:
                        # Skip this synthetic placeholder
                        skip_sym = True

            if not skip_sym and sym not in dim_order:
                dim_order.append(sym)

    # For kernel tensors in conv ops, always explicitly add ki/kj dimensions.
    # These are spatial dimensions of the kernel tensor and should be part of its layout.
    # They may not appear in device_coordinates when kernel_size=1, but they should still
    # be in layoutDimOrder and coordinates_.
    if (
        op_spec is not None
        and _is_depthwise_conv(op_spec.op)
        and _is_conv2d_kernel_tensor(arg, tensor_position)
        and op_spec.op_info
        and "conv_params" in op_spec.op_info
    ):
        conv_params = op_spec.op_info["conv_params"]
        # Add ki and kj to dim_order if they have non-zero kernel sizes
        for window_sym_name, kernel_key in [("ki", "kernel_h"), ("kj", "kernel_w")]:
            kernel_size = conv_params.get(kernel_key, 1)
            if kernel_size > 0:
                window_sym = Symbol(window_sym_name)
                if window_sym not in dim_order:
                    dim_order.insert(0, window_sym)

    return dim_order, stick_dim


def _get_layout_label(
    layouts: dict,
    dim_order: list,
    stick_dim_order: list,
    stick_size: list,
    layout_labels: list[str],
) -> str:
    for label, layout in layouts.items():
        if (
            layout["stick_dim_order"] == stick_dim_order
            and Counter(layout["dim_order"]) == Counter(dim_order)
            and layout["stick_size"] == stick_size
        ):
            return label
    label = layout_labels[len(layouts)]
    layouts[label] = {
        "dim_order": dim_order,
        "stick_dim_order": stick_dim_order,
        "stick_size": stick_size,
    }
    return label


def _get_padded_iteration_space(
    op_spec_args: list[TensorArg],
    sdsc_args: list[SDSCArgs],
    sdsc_iteration_space: dict,
    layouts: dict,
    dim_order,
) -> dict:
    """
    Compute padding per dim when device size exceeds iteration space.

    Update sdsc_iteration_space when padding is needed.
    Returns a mapping of dim -> padding amount, measured from the dim's extent
    before any arg padded it: args of different stick widths can each round
    the same dim up in turn.
    """
    padding: dict = {}
    unpadded_extent = dict(sdsc_iteration_space)
    for sdsc_arg, op_spec_arg, dim_order in zip(sdsc_args, op_spec_args, dim_order):
        layout = layouts[sdsc_arg.layout]
        stick_dim_order = layout["stick_dim_order"]
        stick_size = layout["stick_size"]
        for dim in dim_order:
            if dim not in stick_dim_order:
                continue
            if len(stick_size) == 1:
                # 1D stick: round up to the single stick granularity.
                effective_stick_size = stick_size[0]
            else:
                # 2D stick (e.g. QFP8WT [2, 64]): each dimension has its own
                # independent granularity — use stick_size[i] per dimension rather
                # than the product, which would over-pad the inner dim.
                stick_idx = stick_dim_order.index(dim)
                effective_stick_size = stick_size[stick_idx]
            unaligned = sdsc_iteration_space[dim] % effective_stick_size
            if unaligned > 0:
                sdsc_iteration_space[dim] += effective_stick_size - unaligned
                padding[dim] = sdsc_iteration_space[dim] - unpadded_extent[dim]
    return padding


def _is_matmul(op: str) -> bool:
    return op in MATMUL_REDUCTION_OPS


def _is_topk(op: str) -> bool:
    return op in TOPK_OPS


def _is_pool(op: str) -> bool:
    return op in POOL_OPS


def _is_conv(op: str) -> bool:
    # CONV_OPS covers both the forward conv2d (aten.convolution direct lowering,
    # PR #3284) and depthwise conv2d (spyre.conv2d, PR #3510) op strings.
    return op in CONV_OPS


def _is_depthwise_conv(op: str) -> bool:
    return op == DEPTHWISE_CONV2D_OP


def _is_index_masking_op(op: str) -> bool:
    """True for keepbyindex and maskbyindex."""
    return op in INDEX_MASKING_OPS


# Canonical avgpool iteration-space order (NHWC) -> SDSC labels.  Codegen owns
# these label strings; survival of each role is read from the node's live output
# ranges (see _align_pool_dim_labels), so no size info leaks above codegen.
# Order matches POOL_DIM_LABELS and the emitted (NHWC) iteration space.
_POOL_ROLE_LABELS = list(
    zip(["batch", "out_h", "out_w", "channel", "win_h", "win_w"], POOL_DIM_LABELS)
)

# Canonical conv2d iteration-space order -> SDSC labels, mirroring
# _POOL_ROLE_LABELS.  Conv adds the ``in_channel`` contraction role between the
# output channel and the kernel taps.  Codegen owns these strings; each role is
# recovered structurally from the args' access expressions (see
# _match_labels_by_structure), never from sizes.  Order matches CONV_DIM_LABELS.
_CONV_ROLE_LABELS = list(
    zip(
        ["batch", "out_h", "out_w", "channel", "in_channel", "win_h", "win_w"],
        CONV_DIM_LABELS,
    )
)


def _is_static_one(sz) -> bool:
    try:
        return int(sz) == 1
    except (TypeError, ValueError):
        return False  # symbolic/dynamic dim: never dropped


def _try_static_int(sz) -> int | None:
    """Return sz as a concrete int, or None if it is symbolic/dynamic."""
    try:
        return int(sz)
    except (TypeError, ValueError):
        return None


def _align_pool_dim_labels(node_output_ranges, ndim: int) -> list[str]:
    """Return the pool dim labels aligned to the (possibly squeezed) iteration space.

    ``node_output_ranges`` is the reduction node's full logical output ranges in
    **NCHW** order ``[N, C, H_out, W_out]`` (live IR, incl. unit dims) — see
    ``OpSpec.node_output_ranges``.  Codegen owns the SDSC label for each role
    (``_POOL_ROLE_LABELS``, in **NHWC** order).  The compilation pipeline drops
    statically size-1 output dims (e.g. batch N=1) before parse_op_spec runs, so
    a role whose live range is 1 has no surviving iteration-space dim and its
    label is filtered out.  Survival is keyed by role name and emitted in NHWC
    order; the window dims (win_h/win_w) always survive because the lowering
    delegates to the in-tree path when kH==1 or kW==1, so a SpyreReduction always
    has kH>1 and kW>1.  This keeps labels aligned to the real iteration space
    using live node ranges rather than a lowering-time size snapshot.
    """
    if node_output_ranges is None or len(node_output_ranges) != 4:
        raise ValueError(
            "pool node_output_ranges must be NCHW [N, C, H_out, W_out]; got "
            f"{node_output_ranges!r}"
        )
    # NCHW positions: 0=batch, 1=channel, 2=out_h, 3=out_w.
    survives = {
        "batch": not _is_static_one(node_output_ranges[0]),
        "channel": not _is_static_one(node_output_ranges[1]),
        "out_h": not _is_static_one(node_output_ranges[2]),
        "out_w": not _is_static_one(node_output_ranges[3]),
        "win_h": True,  # kH>1 guaranteed by the lowering delegation guard
        "win_w": True,  # kW>1 guaranteed by the lowering delegation guard
    }
    labels = [label for role, label in _POOL_ROLE_LABELS if survives[role]]
    if len(labels) != ndim:
        raise ValueError(
            f"pool dim label count {len(labels)} ({labels}) does not match "
            f"iteration-space rank {ndim}; node_output_ranges {node_output_ranges!r} "
            "are out of sync with the emitted iteration space"
        )
    return labels


def _arg_stick_symbol(arg) -> Symbol | None:
    """The iteration symbol on ``arg``'s stick (innermost) device coordinate.

    Spyre lays the stick dim last, so ``device_coordinates[-1]`` is the stick
    lane (e.g. ``Mod(c3, 64)``).  Returns its single free symbol, or ``None``
    when the arg has no coordinates or the stick coordinate is not driven by
    exactly one symbol (so callers can bail to a positional mapping).  Mirrors
    the stick-var read in ``spyre_kernel.create_op_spec``.
    """
    if not arg.device_coordinates:
        return None
    free = arg.device_coordinates[-1].free_symbols
    return next(iter(free)) if len(free) == 1 else None


def _ordered_arg_symbols(arg, exclude: tuple = ()) -> list[Symbol]:
    """Free symbols across ``arg``'s device coordinates, first-appearance order.

    Deduplicates and skips ``exclude``; within a single coordinate the symbols
    are ordered by name so the walk is deterministic (conv coordinates carry at
    most one free symbol each, so this only matters defensively).
    """
    seen, ordered = set(exclude), []
    for coord in arg.device_coordinates:
        for sym in sorted(coord.free_symbols, key=str):
            if sym not in seen:
                seen.add(sym)
                ordered.append(sym)
    return ordered


def _match_labels_by_structure(op_spec: "OpSpec") -> dict | None:
    """Map each conv2d iteration symbol to its SDSC dim label, structurally.

    A Reduction's iteration space appends its reduction axes in data-dependent
    read-dep access order (see ``iteration_space`` in pass_utils), so the
    contraction dim (``in``) and the kernel taps (``ki``/``kj``) cannot be told
    apart positionally.  Rather than reconstruct the canonical ordering from a
    carried size snapshot, recover each role from what the args' access
    expressions already encode -- set membership and co-occurrence, never sizes
    or positions:

      * ``out`` (C_out): the *output* arg's stick symbol -- also the weight's
        stick symbol, which is how the weight input is told from the activation.
      * ``in`` (C_in, contraction): the *activation's* stick symbol.  Reading
        only the two inputs' stick symbols (never the weight's permuted
        non-stick dim order) keeps this robust to the weight's channel-last
        layout.
      * ``i``/``j``/``mb`` (out_h/out_w/batch): the output arg's non-stick
        symbols in device-coordinate order -- batch trails the spatial dims.
      * ``ki``/``kj`` (win_h/win_w): the weight's symbols other than its stick
        and the contraction, paired to a spatial axis by adjacency in the
        activation window (a tap immediately follows its output-spatial dim).

    Squeezed size-1 dims (batch N=1, a 1xN / Nx1 kernel's collapsed tap) simply
    never appear as a symbol, so they drop out for free -- no per-role size-1
    filtering and no ``C_in`` vs tap size-collision guard are needed.

    Returns ``None`` (caller falls back to a positional mapping) whenever the
    arg structure is not the expected two-input reduction, so nothing else is
    affected.  Unlike the former size-matching this has no static-shape
    requirement, so dynamic spatial dims are handled too.
    """
    role_label = dict(_CONV_ROLE_LABELS)
    inputs = [a for a in op_spec.args if a.is_input]
    outputs = [a for a in op_spec.args if not a.is_input]
    if len(inputs) != 2 or len(outputs) != 1:
        return None
    out_arg = outputs[0]
    channel = _arg_stick_symbol(out_arg)
    if channel is None:
        return None
    weight = next((a for a in inputs if _arg_stick_symbol(a) == channel), None)
    activation = next((a for a in inputs if a is not weight), None)
    if weight is None or activation is None:
        return None
    contraction = _arg_stick_symbol(activation)
    if contraction is None or contraction == channel:
        return None

    # Output roles: non-stick output symbols in coordinate order are
    # [out_h, out_w, batch] (batch trails the spatial dims in the output layout).
    out_spatial = _ordered_arg_symbols(out_arg, exclude=(channel,))
    # When the output height is degenerate (H_out == 1) the surviving spatial
    # symbol is a **width** axis, so ``out_h`` must not be offered as a role.
    # Two shapes reach here that way: a rank-3 conv1d, which
    # ``lower_convolution`` models as a conv2d with H_in = kH = sH = 1 and whose
    # real geometry therefore lives in the ``w`` slot; and a rank-4 conv2d whose
    # H_out simplified to 1.  Zipping the canonical ``[out_h, out_w, batch]``
    # order would hand the lone axis ``out_h`` -> ``i``, whose SDSC padding entry
    # is then built from ``stride_h``/``kernel_h`` (1 for a conv1d) instead of the
    # true width geometry, so ``totalSize_`` collapses to the output extent and
    # every tap past the first reads the wrong element.  Measured wrong by ~55
    # (conv1d) and ~48 (rank-4 H_out==1) at stride 2; stride 1 was correct only
    # because stride_h == stride_w there.
    #
    # Keyed on H_out rather than on the rank, so both shapes are covered: rank is
    # only a proxy, and a rank-4 conv2d with H_out == 1 has the same defect.
    ranges = op_spec.node_output_ranges
    height_is_degenerate = ranges is not None and (
        len(ranges) == 3  # conv1d: no height axis at all
        or (len(ranges) == 4 and _is_static_one(ranges[2]))  # NCHW, H_out == 1
    )
    spatial_roles = (
        ["out_w", "batch"] if height_is_degenerate else ["out_h", "out_w", "batch"]
    )
    if len(out_spatial) > len(spatial_roles):
        return None
    role_of = dict(zip(out_spatial, spatial_roles))

    # Taps are the weight's symbols other than its stick (channel) and the
    # contraction; pair each to a spatial axis by activation-window adjacency.
    act_order = _ordered_arg_symbols(activation)
    tap_role = {}
    for tap in _ordered_arg_symbols(weight, exclude=(channel, contraction)):
        if tap not in act_order:
            return None
        i = act_order.index(tap)
        prev_spatial = next(
            (
                act_order[k]
                for k in range(i - 1, -1, -1)
                if role_of.get(act_order[k]) in ("out_h", "out_w")
            ),
            None,
        )
        if prev_spatial is None:
            return None
        tap_role[tap] = "win_h" if role_of[prev_spatial] == "out_h" else "win_w"

    mapping = {
        channel: Symbol(role_label["channel"]),
        contraction: Symbol(role_label["in_channel"]),
    }
    for sym, role in role_of.items():
        mapping[sym] = Symbol(role_label[role])
    for sym, role in tap_role.items():
        mapping[sym] = Symbol(role_label[role])
    # Every iteration symbol must have received a label; otherwise fall back so
    # the positional path assigns a complete mapping.
    if any(sym not in mapping for sym in op_spec.iteration_space):
        return None
    return mapping


_CONV2D_ROLE_LABELS = list(
    zip(
        ["batch", "channel", "out_h", "out_w"],
        [
            CONV2D_DIM_LABELS[0],
            CONV2D_DIM_LABELS[1],
            _CONV2D_PAD_DIM_I,
            _CONV2D_PAD_DIM_J,
        ],
    )
)


def _align_conv2d_dim_labels(
    node_output_ranges,
    ndim: int,
    kernel_h,
    kernel_w,
) -> list[str]:
    """Return conv2d dim labels aligned to the (possibly squeezed) iteration space.

    ``node_output_ranges`` is the reduction node's full logical output ranges in
    **NCHW** order ``[N, C, H_out, W_out]`` (live IR, incl. unit dims) -- see
    ``OpSpec.node_output_ranges``.  Codegen owns the SDSC label for each role
    (``_CONV2D_ROLE_LABELS``, emitted in canonical ``mb, out, i, j`` order).

    A role whose live range is 1 is a *candidate* for having been squeezed out of
    the iteration space, but the squeeze is **not unconditional**, so candidacy
    alone cannot decide survival.  Two behaviours have to be reconciled:

    - ``N == 1``  and ``kernel_size == 1`` really are
      dropped, and the squeeze can land at the front, at the back, or in the
      **middle** (``H_out == 1`` with ``mb`` surviving, dw-15).  No suffix slice
      or count-from-one-end scheme can express a middle squeeze, which is why
      survival is keyed per role rather than positionally.
    - A **fully collapsed 1x1 output** *keeps*
      its unit output-spatial dims: the iteration space stays rank 6 with the
      kernel extents live and ``i``/``j`` present as size-1 dims.

    So unit-range roles are dropped only in *reverse canonical order*, and only
    as many as the iteration-space rank requires.  ``ndim`` is the ground truth;
    the ranges only say which roles are *eligible* to be dropped.  Unlike
    ``_align_pool_dim_labels`` this must also consider the **window** roles:
    ``lower_avg_pool2d`` delegates to the in-tree lowering when
    ``kH == 1 or kW == 1``, so a pool ``SpyreReduction`` always has both window
    dims, but conv2d explicitly supports 1x1 / 1xN / Nx1 kernels.

    A **depthwise conv1d** arrives at rank 3, ``[N, C, W_out]``, with no height
    entry.
    """
    if node_output_ranges is None or len(node_output_ranges) not in (3, 4):
        raise ValueError(
            "conv2d node_output_ranges must be NCHW [N, C, H_out, W_out], or "
            f"[N, C, W_out] for a rank-3 conv1d; got {node_output_ranges!r}"
        )
    is_1d = len(node_output_ranges) == 3
    if is_1d and not _is_static_one(kernel_h):
        raise ValueError(
            "conv1d node_output_ranges [N, C, W_out] implies a degenerate "
            f"height, but kernel_h is {kernel_h!r}, not 1"
        )
    # Full canonical label list with each entry's unit-ness, in iteration-space
    # order: output roles (mb, out, i, j) then window roles (ki, kj).
    range_of_role = {
        "batch": node_output_ranges[0],
        "channel": node_output_ranges[1],
        "out_h": Integer(1) if is_1d else node_output_ranges[2],
        "out_w": node_output_ranges[-1],
    }
    candidates: list[tuple[str, bool]] = [
        (label, _is_static_one(range_of_role[role]))
        for role, label in _CONV2D_ROLE_LABELS
    ]
    candidates.append((_CONV2D_WINDOW_DIM_I, _is_static_one(kernel_h)))
    candidates.append((_CONV2D_WINDOW_DIM_J, _is_static_one(kernel_w)))

    n_to_drop = len(candidates) - ndim
    if n_to_drop < 0:
        raise ValueError(
            f"conv2d iteration-space rank {ndim} exceeds the {len(candidates)} "
            f"canonical dim labels {[label for label, _ in candidates]}; "
            f"node_output_ranges {node_output_ranges!r}, kernel "
            f"{kernel_h}x{kernel_w}"
        )
    # Drop unit-range roles from the back: the pipeline squeezes the innermost
    # eligible dims first, and a 1x1 output keeps i/j rather than dropping them.
    dropped: set[int] = set()
    for idx in range(len(candidates) - 1, -1, -1):
        if len(dropped) == n_to_drop:
            break
        if candidates[idx][1]:
            dropped.add(idx)
    if len(dropped) != n_to_drop:
        unit_labels = [label for label, is_unit in candidates if is_unit]
        raise ValueError(
            f"conv2d needs to drop {n_to_drop} dim label(s) to reach "
            f"iteration-space rank {ndim}, but only {len(unit_labels)} "
            f"unit-range role(s) {unit_labels} are eligible; node_output_ranges "
            f"{node_output_ranges!r} and kernel {kernel_h}x{kernel_w} are out of "
            "sync with the emitted iteration space"
        )
    return [label for idx, (label, _) in enumerate(candidates) if idx not in dropped]


def _absorbed_window_padding(
    total: int, span: int, pad: int, stride: int, window: str
) -> dict:
    """``paddingSizes_`` entry for a symmetrically padded pool window axis.

    ``total`` is the padded extent ``in + 2*pad`` and ``span`` the extent the
    windows actually read.  The difference is ``unneededPad_``, which the
    backend absorbs from padBack_, then the valid region, then padFront_ (same
    order as ``_conv2d_sdsc_fields``), so the
    emitted padFront_/padBack_ are the post-absorption residuals.  E.g. in=128
    k4 s4 p1: total 130, span 128 -> padFront_ 1, padBack_ 0, unneededPad_ 2,
    unneededPadBack_ 1.
    """
    unneeded = total - span
    if unneeded < 0:
        # Unreachable from _lower_pool2d (out = (total - k)//s + 1 keeps
        # span = (out-1)*s + k <= total), but reported as Unsupported, not a
        # crash, should another caller reach it.
        raise Unsupported(
            f"pool window span {span} exceeds the padded input extent {total}"
        )
    pad_front, pad_back = pad, pad
    valid = total - 2 * pad
    unneeded_front = unneeded_back = 0
    remaining = unneeded
    take = min(pad_back, remaining)
    pad_back -= take
    unneeded_back += take
    remaining -= take
    remaining -= min(valid, remaining)
    take = min(pad_front, remaining)
    pad_front -= take
    unneeded_front += take
    return {
        "padFront_": pad_front,
        "padBack_": pad_back,
        "unneededPad_": unneeded,
        "unneededPadFront_": unneeded_front,
        "unneededPadBack_": unneeded_back,
        "totalSize_": total,
        "stride_": stride,
        "dilation_": 1,
        "windowDim_": window,
    }


def _avgpool_sdsc_fields(
    iteration_space: dict, pool_params: dict, dim_splits: dict | None = None
) -> dict:
    """Compute the pool-specific SDSC field values for an avgpool op.

    Returns plain data that is threaded onto ``SDSCSpec`` and consumed
    generically by ``generate_sdsc`` in compute_ops.py, which keeps no
    pool-specific knowledge (see the generic ``padding``/``num_inputs``
    fields for the established pattern).  ``iteration_space`` is the renamed
    SDSC iteration space, so the spatial dims are keyed by ``Symbol("i")`` and
    ``Symbol("j")``.
    """
    kH = int(pool_params["kernel_h"])
    kW = int(pool_params["kernel_w"])
    sH = int(pool_params.get("stride_h", 1))
    sW = int(pool_params.get("stride_w", 1))
    pH = int(pool_params.get("pad_h", 0))
    pW = int(pool_params.get("pad_w", 0))
    fullspan = "padded_fullspan_wunneeded"

    # One entry per spatial axis whose pooling window actually survives in the
    # iteration space.  kernel_size==1 makes that axis' reduction dim size-1,
    # which the pipeline squeezes out (so its label was already dropped by
    # _align_pool_dim_labels).  Such an axis is a plain pass-through: emitting a
    # paddingSizes_/windowDim_ entry for it would reference a dim the SDSC no
    # longer has, which the backend rejects -- dxp_standalone aborted with
    # "Missing window size for padded size calculation".  So skip any axis whose
    # window dim is absent.
    axes = [
        ("i", "ki", kH, sH, pH),
        ("j", "kj", kW, sW, pW),
    ]
    padding_sizes: dict = {}
    window_dims: set = set()
    input_coord_padding: dict = {}
    input_coord_sizes: dict = {}
    for spatial, window, k, s, p in axes:
        if Symbol(window) not in iteration_space:
            continue
        out = int(iteration_space.get(Symbol(spatial), 1))
        span = (out - 1) * s + k
        # totalSize_ is the real input extent, which the window span only equals
        # when the windows tile it exactly.  With stride > kernel the span
        # UNDERRUNS the input (k=4 s=6 on 8: span 4 of 8), and the unread
        # remainder must be declared as unneededPad_ (there: totalSize_=8,
        # unneededPad_=4).  Fall back to the span when the lowering supplied no
        # extent (older callers, conv paths).
        in_declared = pool_params.get(f"in_{'h' if spatial == 'i' else 'w'}")
        window_dims.add(window)
        if p > 0:
            # A padded axis follows the backend's contract for windowed
            # padding: the HBM input
            # stays UNPADDED and is tagged padded_nozeropad, while totalSize_ and
            # the input coordinates span the padded extent ``in + 2p``.  The
            # backend fills the LX pad lanes from the ``padval`` constant (see
            # isZeroPadded in compute_ops._memorg_extra).
            # The lowering's in_h/in_w may be sympy Integers; the padded extent
            # cannot be recovered from the span, so require it.
            if in_declared is None:
                raise Unsupported(
                    f"padded pool axis {spatial} needs the input extent "
                    "(pool_params in_h/in_w)"
                )
            try:
                in_size = int(in_declared)
            except TypeError as e:
                # A symbolic (dynamic-shape) extent.
                raise Unsupported(
                    f"padded pool axis {spatial} needs a static input extent, "
                    f"got {in_declared!r}"
                ) from e
            padding_sizes[spatial] = _absorbed_window_padding(
                in_size + 2 * p, span, p, s, window
            )
            input_coord_padding[spatial] = "padded_nozeropad"
            input_coord_sizes[spatial] = in_size + 2 * p
            continue
        in_size = span
        # Coerce like the padded branch: the lowering stores x.get_size()
        # entries (sympy Integers), so an int-only check depends on them being
        # converted on the way here.  A symbolic extent falls back to the span.
        try:
            declared = int(in_declared) if in_declared is not None else None
        except TypeError:
            declared = None
        if declared is not None and declared > span:
            in_size = declared
        unneeded = in_size - span
        padding_sizes[spatial] = {
            "padFront_": p,
            "padBack_": p,
            **({"unneededPad_": unneeded} if unneeded else {}),
            "totalSize_": in_size,
            "stride_": s,
            "dilation_": 1,
            "windowDim_": window,
        }
        input_coord_padding[spatial] = fullspan
        input_coord_sizes[spatial] = in_size

    # Per-core variant.  ``dataStageParam_[*].ss_/el_.paddingSizes_`` describes ONE
    # core's slice, so totalSize_ there must be that core's input extent, not the
    # whole axis: e.g. a 22-wide axis split so each core owns 7 outputs of a k=9
    # s=1 window carries totalSize_ 22 globally but 15 ((7-1)*1+9) per core.
    # Emitting the full extent per core makes the descriptor internally
    # inconsistent with the per-core output count and the elem_arr factor derived
    # from it.
    padding_sizes_per_core: dict = {}
    if dim_splits and any(
        int(dim_splits.get(Symbol(sp), 1)) > 1 for sp in padding_sizes
    ):
        for spatial, entry in padding_sizes.items():
            nsplit = int(dim_splits.get(Symbol(spatial), 1))
            if nsplit <= 1:
                padding_sizes_per_core[spatial] = dict(entry)
                continue
            out_pc = int(iteration_space.get(Symbol(spatial), 1)) // nsplit
            s_ = int(entry["stride_"])
            k_ = int(iteration_space.get(Symbol(entry["windowDim_"]), 1))
            span_pc = (out_pc - 1) * s_ + k_
            # A split axis' per-core entry covers exactly that core's read span,
            # with no unread slack: e.g. 1x64x16x16 k4 s5, i split 3 ways, gives
            #   pc i: padFront_=-1 padBack_=-1 totalSize_=4 unneededPad_=0
            # The axis' global slack (the rows/columns after the last window)
            # lies only past the LAST core's slice, so it is not repeated on
            # every core.  Carrying it per core (totalSize_ = span + slack) is
            # also rejected by the backend scheduler once a batch dim is present:
            # 2x64x128x128 k5 s5 failed "initial chunk parameters must fit in
            # LX".  The -1 front/back sentinels mark an interior slice whose halo
            # comes from its neighbours; a real 0 would claim this slice starts
            # the axis.
            per_core = dict(entry)
            per_core["padFront_"] = -1
            per_core["padBack_"] = -1
            if input_coord_padding.get(spatial) == "padded_nozeropad":
                # A padded split axis reads exactly its window span, halo
                # included (e.g. 7 outputs per core, k9 s1: totalSize_ 15 =
                # (7-1)*1 + 9, unneededPad_ 0).
                per_core["unneededPadFront_"] = 0
                per_core["unneededPadBack_"] = 0
            per_core["totalSize_"] = span_pc
            per_core["unneededPad_"] = 0
            padding_sizes_per_core[spatial] = per_core

    return {
        "padding_sizes": padding_sizes,
        "padding_sizes_per_core": padding_sizes_per_core,
        "pds_reuse": True,
        "stick_replication": True,
        "window_dims": frozenset(window_dims),
        "input_coord_padding": input_coord_padding,
        "input_coord_sizes": input_coord_sizes,
        "emit_memorg_padding": True,
    }


def _conv2d_sdsc_fields(
    iteration_space: dict, conv_params: dict, dim_splits: dict
) -> dict:
    """Compute conv2d-specific SDSC field values for depthwise conv2d.

    Computes paddingSizes_ for both top-level (full-size) and per-core (split-size)
    variants, storing them in the returned dict as padding_sizes and
    padding_sizes_per_core respectively. Both variants use the same inner structure
    (flat dict keyed by spatial dim label), matching the shape already used by avgpool.
    """
    if not conv_params:
        return {}

    def compute_padding_for_dim(
        suffix,
        pad_dim,
        kernel_key,
        stride_key,
        window_dim,
        total_size_key,
        dim_sizes=None,
    ):
        """Compute padding fields for a single dimension (i or j).

        ``pad_dim`` and ``window_dim`` are SDSC dim labels supplied by codegen,
        not keys to look up in ``conv_params``.
        """
        stride = conv_params[stride_key]
        kernel_size = conv_params[kernel_key]
        pad_amount = conv_params.get(f"pad_{suffix}", 0)

        if dim_sizes is None:
            total_size = conv_params[total_size_key]
            full_output = (total_size - kernel_size) // stride + 1
            per_core_output = full_output
        else:
            per_core_output = dim_sizes[Symbol(pad_dim)] // dim_splits[Symbol(pad_dim)]
            num_splits = dim_splits[Symbol(pad_dim)]
            if num_splits == 1:
                total_size = conv_params[total_size_key]
            else:
                total_size = (per_core_output) * stride + kernel_size - 1

        min_required_input = (per_core_output - 1) * stride + kernel_size
        unneeded_pad = total_size - min_required_input

        padFront = pad_amount
        padBack = pad_amount
        valid_size = total_size - padFront - padBack

        unneeded_remaining = unneeded_pad
        unneeded_pad_front = 0
        unneeded_pad_back = 0

        if padBack > 0 and unneeded_remaining > 0:
            reduce_amount = min(padBack, unneeded_remaining)
            unneeded_pad_back += reduce_amount
            padBack -= reduce_amount
            unneeded_remaining -= reduce_amount

        if valid_size > 0 and unneeded_remaining > 0:
            reduce_amount = min(valid_size, unneeded_remaining)
            unneeded_remaining -= reduce_amount

        if padFront > 0 and unneeded_remaining > 0:
            reduce_amount = min(padFront, unneeded_remaining)
            unneeded_pad_front += reduce_amount
            padFront -= reduce_amount
            unneeded_remaining -= reduce_amount

        return {
            "padFront_": padFront,
            "padBack_": padBack,
            "unneededPad_": unneeded_pad,
            "unneededPadFront_": unneeded_pad_front,
            "unneededPadBack_": unneeded_pad_back,
            "totalSize_": total_size,
            "stride_": stride,
            "dilation_": conv_params.get(f"dilation_{suffix}", 1),
            "windowDim_": window_dim,
        }

    def build_padding_sizes_variant(dim_sizes=None):
        """Build paddingSizes_ for one variant (top-level or per-core).

        Emits one entry per spatial axis whose output dim actually survives in
        the iteration space, mirroring ``_avgpool_sdsc_fields``.  A collapsed
        window (kernel extent 1) leaves its output-spatial label unassigned --
        e.g. K=1x1 with N=1 yields no ``j`` -- and subscripting ``dim_sizes``
        for the absent label would raise ``KeyError``.  Such an axis has no
        pooling/conv window to describe, so it is correctly omitted rather than
        defaulted.
        """
        variant = {}
        for suffix, pad_dim, kernel_key, stride_key, window_dim, total_key in (
            (
                "i",
                _CONV2D_PAD_DIM_I,
                "kernel_h",
                "stride_i",
                _CONV2D_WINDOW_DIM_I,
                "total_size_i",
            ),
            (
                "j",
                _CONV2D_PAD_DIM_J,
                "kernel_w",
                "stride_j",
                _CONV2D_WINDOW_DIM_J,
                "total_size_j",
            ),
        ):
            if dim_sizes is not None and Symbol(pad_dim) not in dim_sizes:
                continue
            variant[str(pad_dim)] = compute_padding_for_dim(
                suffix,
                pad_dim,
                kernel_key,
                stride_key,
                window_dim,
                total_key,
                dim_sizes,
            )
        return variant

    return {
        "padding_sizes": build_padding_sizes_variant(dim_sizes=None),
        "padding_sizes_per_core": build_padding_sizes_variant(
            dim_sizes=iteration_space
        ),
        "emit_memorg_padding": True,
    }


def _build_conv2d_symbol_mapping(
    op_spec: OpSpec,
    dim_labels: list[str],
) -> dict[Any, Symbol]:
    """Build the symbol mapping for depthwise conv2d from live dim roles.

    Labels come from ``_align_conv2d_dim_labels``, which derives which roles
    survived the pipeline's size-1 squeeze from the node's live NCHW output
    ranges plus the kernel extents.  Those labels are already in
    iteration-space order (output roles in canonical ``mb, out, i, j`` order,
    then the surviving window dims), so symbols map onto them positionally.

    This deliberately does **not** identify kernel dims by matching their extent
    against ``kernel_h``/``kernel_w``.  An extent of 1 both collapses the dim
    away and collides with any other unit dim, so extent matching cannot
    distinguish a kernel dim from a unit spatial dim -- and a squeeze that lands
    in the middle of the canonical order (``H_out == 1`` dropping ``i`` while
    ``mb`` survives) is invisible to any positional or count-based scheme.

    Falls back to the caller's positional labels only when the kernel extents
    or live ranges are unavailable, which is the pre-existing behaviour for
    op_specs that carry no ``conv_params``.
    """
    conv_params = op_spec.op_info.get("conv_params", {})
    kernel_h = conv_params.get("kernel_h")
    kernel_w = conv_params.get("kernel_w")
    sym_list = list(op_spec.iteration_space.keys())
    ranges = op_spec.node_output_ranges

    if kernel_h is None or kernel_w is None or ranges is None:
        # No kernel sizes or no live output ranges: keep the caller's positional
        # mapping rather than guessing.
        return {sym: Symbol(dim_labels[i]) for i, sym in enumerate(sym_list)}

    labels = _align_conv2d_dim_labels(ranges, len(sym_list), kernel_h, kernel_w)

    # The label list is in canonical order (mb, out, i, j, ki, kj minus the
    # squeezed roles), but the *iteration space* is not guaranteed to be.  It is
    # built write-dep-first and then extended with read-only symbols, so when the
    # output spatial dims collapse to 1x1 they drop out of the write dep and are
    # re-appended AFTER the kernel dims.
    # Assigning canonical labels positionally would swap i/j with ki/kj.
    #
    # Only a fully collapsed 1x1 output can reorder this way (a surviving spatial
    # dim stays in the write dep and keeps its slot), so handle exactly that case:
    # the unit-extent symbols are the output spatial dims and the kernel-extent
    # symbols are the window.
    window_labels = (_CONV2D_WINDOW_DIM_I, _CONV2D_WINDOW_DIM_J)
    spatial_labels = (_CONV2D_PAD_DIM_I, _CONV2D_PAD_DIM_J)
    needs_reorder = all(lbl in labels for lbl in window_labels) and all(
        lbl in labels for lbl in spatial_labels
    )
    # Rank 3 (conv1d) has no H_out entry, and position 2 there is W_out -- but a
    # conv1d also drops i/ki, so needs_reorder is already False. Gate on the rank
    # anyway so the index below is only ever taken against a real NCHW tuple,
    # rather than depending on that short-circuit.
    if needs_reorder and len(ranges) == 4 and _is_static_one(ranges[2]):
        sym_to_size = {
            sym: _concretize_for_sdsc(size)
            for sym, (size, _) in op_spec.iteration_space.items()
        }
        # Symbols whose extent is 1 are the collapsed spatial dims; the rest, in
        # order, take the remaining canonical labels.
        unit_syms = [sym for sym in sym_list if sym_to_size.get(sym) == 1]
        if len(unit_syms) == 2:
            non_spatial = [lbl for lbl in labels if lbl not in spatial_labels]
            non_spatial_iter = iter(non_spatial)
            spatial_iter = iter(spatial_labels)
            return {
                sym: Symbol(
                    next(spatial_iter) if sym in unit_syms else next(non_spatial_iter)
                )
                for sym in sym_list
            }

    return {sym: Symbol(labels[i]) for i, sym in enumerate(sym_list)}


def _get_op_dim_labels(ndim: int, is_matmul: bool, is_conv2d: bool) -> list[str]:
    if is_matmul:
        return MATMUL_DIM_LABELS[len(MATMUL_DIM_LABELS) - ndim :]
    elif is_conv2d:
        return CONV2D_DIM_LABELS[len(CONV2D_DIM_LABELS) - ndim :]
    else:
        return INPUT_DIM_LABELS[: ndim - 1] + OUTPUT_DIM_LABELS[:1]


def _first_free_dim_label(taken: Iterable[Symbol]) -> Symbol:
    names = {sym.name for sym in taken}
    return Symbol(next(lbl for lbl in INPUT_DIM_LABELS if lbl not in names))


def _get_tensor_layout_labels(use_op_dims: bool, op_name: str) -> list[str]:
    # use_op_dims is False only for matmul and conv (see the caller's
    # `not (_is_matmul or _is_conv)`), so the non-use_op_dims branch is reached
    # by those two families alone. CONV2D_LAYOUT_LABELS is the depthwise-conv
    # (#3510) layout; forward conv2d (#3284) uses MATMUL_LAYOUT_LABELS, the same
    # INPUT/KERNEL/OUTPUT tensor-role order it shipped with. Gating on
    # _is_depthwise_conv keeps forward conv (and matmul) on that order.
    if use_op_dims:
        return LAYOUT_LABELS
    if _is_depthwise_conv(op_name):
        return CONV2D_LAYOUT_LABELS
    return MATMUL_LAYOUT_LABELS


def _get_data_format(op, device_dtype):
    """Return the SDSC descriptor format for a tensor.

    This is metadata relabeling only; the underlying 32-bit data is unchanged.
    Native integer add/mul (``addi32toi32`` / ``muli32toi32``) use SENUINT32
    tensor descriptors in the SDSC DDL.
    """
    if device_dtype == DataFormats.IEEE_INT32 and op in SPYRE_INT32_OPS:
        return DataFormats.SENUINT32
    return device_dtype


def _get_sdsc_spec_data_format(op, arg_data_format):
    """Return the SDSC compute format for an operation.

    dtype-conversion ops (fp32↔int32), native int32 ops (addi32toi32,
    muli32toi32) and the int16-word-to-fp32 ops (i16_low24_to_fp32,
    i16_top3_to_fp32) are bound to IEEE_FP32.  All other ops pass the tensor
    format through unchanged.
    """
    if op in (
        FP32TOINT32_OP,
        INT32TOFP32_OP,
        *SPYRE_INT32_OPS,
        *SPYRE_I16_TO_FP32_OPS,
    ):
        return DataFormats.IEEE_FP32
    return arg_data_format


def _collect_index_tensor_layouts(
    op_spec: OpSpec,
    symbol_mapping: dict,
    index_tensor_indices: set[int],
    logger: object,
    mb_sym: Symbol | None = None,
    index_stick_syms: dict[int, Symbol] | None = None,
) -> tuple[dict, dict]:
    """First pass: compute (dim_order, stick_dim) for each index tensor.

    For P=1 gathers (mb_sym present, dim_order empty), override to ([mb_sym], mb_sym).
    For absent stick coordinate, append the pre-registered placeholder symbol.

    Returns:
        index_tensor_layouts: dict mapping tensor_idx -> (dim_order, stick_dim)
        index_active_dims: dict mapping tensor_idx -> set of active (non-stick) dims
    """
    index_tensor_layouts: dict[int, tuple[list, object]] = {}
    index_active_dims: dict[int, set] = {}
    index_stick_syms = index_stick_syms or {}

    for i in index_tensor_indices:
        arg = op_spec.args[i]
        dim_order, stick_dim = _get_device_dim_order(arg, symbol_mapping)
        if mb_sym is not None and not dim_order:
            # P=1: all-constant coords; use injected mb_sym.
            dim_order = [mb_sym]
            stick_dim = mb_sym
        elif dim_order and stick_dim is None and i in index_stick_syms:
            # Absent stick coordinate; append pre-registered placeholder.
            stick_dim = index_stick_syms[i]
            dim_order = dim_order + [stick_dim]
        index_tensor_layouts[i] = (dim_order, stick_dim)
        active_dims = {d for d in dim_order if d != stick_dim}
        index_active_dims[i] = active_dims
        logger.debug(
            f"Index tensor {i}: dim_order={dim_order}, stick_dim={stick_dim}, "
            f"active_dims={sorted(map(str, active_dims))}"
        )

    return index_tensor_layouts, index_active_dims


# A QFP8WT 2D stick packs 2 K rows x 64 N columns into 128 bytes, so a K row is
# 64 bytes, while dim_device_stride counts 128. A K start offset is therefore
# halved; K is device coordinate -2, directly outside the stick.
_QFP8WT_ROWS_PER_STICK = 2


def _is_qfp8wt_2d_stick(arg: TensorArg, op_spec: OpSpec) -> bool:
    """True if op_spec reads or writes arg as QFP8WT [2, 64] sticks."""
    if arg.element_arrangement != ElementArrangement.QFP8WT:
        return False
    if op_spec.op == FP8TODL16_OP:
        return False
    # A plain copy between a QFP8WT tensor and one of another arrangement (the
    # clone of a QFP8WT weight into a fresh tensor) cannot move 2D sticks into
    # 1D ones: both sides keep a 1D stick, as before QFP8WT scatters.
    return not (
        op_spec.op == IDENTITY_OP
        and not any(is_index_tensor(a, op_spec) for a in op_spec.args)
        and any(
            a.element_arrangement != ElementArrangement.QFP8WT for a in op_spec.args
        )
    )


def _check_qfp8wt_offset(arg: TensorArg, reject_column_offset: bool) -> None:
    """Reject a QFP8WT offset that cannot be addressed.

    An odd K start falls inside a stick, and offsets on other axes (column
    slices) are modelled only for plain copies; either would read the wrong
    data.
    """
    origin = [
        None
        if isinstance(c, IndirectAccess)
        else c.xreplace({s: Integer(0) for s in c.free_symbols})
        for c in arg.device_coordinates
    ]
    k_axis = len(origin) - 2
    if k_axis < 0:
        return
    if reject_column_offset and any(
        o is not None and o != 0 for axis, o in enumerate(origin) if axis != k_axis
    ):
        raise Unsupported(
            f"a column offset into a QFP8WT weight (device origin {origin}); "
            "only a row slice of a QFP8WT weight is supported"
        )
    k_origin = origin[k_axis]
    if k_origin is not None and k_origin % _QFP8WT_ROWS_PER_STICK:
        raise Unsupported(
            f"a slice starting at row {k_origin} of a QFP8WT weight; a "
            f"row slice must start on a multiple of {_QFP8WT_ROWS_PER_STICK} rows"
        )


def _qfp8wt_k_sticks(rows: int, what: str) -> int:
    """K rows of a QFP8WT layout as sticks: a [2, 64] stick holds 2 rows.

    Shared by the slice start (#6212) and the loop step (#6741). An odd row
    count starts inside a stick and is refused.
    """
    if rows % _QFP8WT_ROWS_PER_STICK:
        raise Unsupported(
            f"{what} of {rows} rows into a QFP8WT weight; it must be a multiple "
            f"of {_QFP8WT_ROWS_PER_STICK} rows"
        )
    return rows // _QFP8WT_ROWS_PER_STICK


def _check_qfp8wt_loop_layout(arg: TensorArg) -> None:
    """Refuse a loop step whose QFP8WT address is not modelled.

    Refused: K not directly outside the stick, and any dim of extent > 1
    outside [N/128, K, 128] (a batched weight's matrices interleave inside each
    64-column strip, which device_size does not record, #5761). Not refused: a
    batch dim in the N/128 slot, which looks like a column group here.
    stride_map is not used: a p.t() weight's host strides would look batched.
    """
    sizes = [int(s) for s in arg.device_size]
    k_coord = arg.device_coordinates[-2] if len(sizes) >= 3 else None
    if (
        k_coord is None
        or isinstance(k_coord, IndirectAccess)
        or sizes[-2] <= 1
        or len(k_coord.free_symbols) != 1
    ):
        raise Unsupported(
            "a loop step over a QFP8WT weight whose K dim is not the device dim "
            f"directly outside the stick (device_size {sizes})"
        )
    if any(size > 1 for size in sizes[:-3]):
        raise Unsupported(
            "a loop step over a batched QFP8WT weight; its matrices interleave "
            f"inside each 64-column strip (device_size {sizes}, see #5761)"
        )


def _qfp8wt_tile_advance(arg: TensorArg, op_spec: OpSpec) -> Expr | None:
    """arg's per-trip advance with the K part halved (#6741).

    The layout counts one stick per K row but a stick holds two, so a K step is
    halved; 128-column group steps are already right. Loops that run once are
    left as they are. Refused: a step inside a 128-column group, past the last
    group, or of groups and rows at once.
    """
    expr = arg.device_tile_advance_expr
    if expr is None:
        return None
    symbols = sorted(expr.free_symbols, key=str)
    moving = [
        sym
        for sym in symbols
        if op_spec.tiled_symbol_trip_counts.get(sym) != 1
        and coeff_through_floor(expr, sym)
    ]
    if not moving:
        return expr
    _check_qfp8wt_loop_layout(arg)
    sizes = [int(s) for s in arg.device_size]
    stick, k_extent = sizes[-1], sizes[-2]
    groups = math.prod(sizes[:-2])
    result = expr.subs({sym: 0 for sym in symbols})
    for sym in symbols:
        coeff = int(coeff_through_floor(expr, sym))
        if sym not in moving:
            result += coeff * sym
            continue
        column_step = coeff % stick
        k_rows = coeff // stick % k_extent
        group_step = coeff // (stick * k_extent)
        if column_step:
            raise Unsupported(
                f"a loop step of {column_step} columns inside a 128-column group "
                "of a QFP8WT weight; step whole 128-column groups"
            )
        if group_step >= groups:
            raise Unsupported(
                f"a loop step of {group_step} 128-column groups over a QFP8WT "
                f"weight of {groups} groups"
            )
        if group_step and k_rows:
            raise Unsupported(
                f"a loop step of {group_step} 128-column groups and {k_rows} rows "
                "at once over a QFP8WT weight; step one of them per loop"
            )
        k_sticks = _qfp8wt_k_sticks(k_rows, "a loop step")
        result += (group_step * k_extent + k_sticks) * stick * sym
    return result


def _create_sdsc_tensors(
    op_spec: OpSpec,
    symbol_mapping: dict,
    iteration_space: dict,
    op_dim_order: list[Symbol],
    op_stick_dim: Symbol | None,
    injected_dims: dict[str, Any] | None = None,
) -> tuple[list[SDSCArgs], dict, Symbol | None]:
    dims = list(iteration_space.keys())
    if injected_dims is None:
        injected_dims = {}
    mb_sym = injected_dims.get("mb_sym")
    index_stick_syms = injected_dims.get("index_stick_syms")
    indirect_stick_sym = injected_dims.get("indirect_stick_sym")
    unit_spatial_dims: list[Symbol] = injected_dims.get("unit_spatial_dims") or []
    # The pool input's dim order after reinstating unit spatial dims; the output
    # (which has no window dims to anchor on) is ordered consistently with it.
    unit_spatial_ref_order: list[Symbol] | None = None
    # Spatial dims of a pool that carry a paddingSizes_ window entry; their
    # device-vs-iteration gap is described by totalSize_/unneededPad_, so they
    # must not also get a backGap (see the emit site below).
    pool_window_spatial_dims: set[str] = (
        set(injected_dims.get("pool_window_spatial_dims") or ())
        if _is_pool(op_spec.op)
        else set()
    )
    layouts: dict = {}
    # matmul and conv share the two-input tensor treatment: each arg keeps its
    # own natural (per-tensor) dim order and the weight gets the KERNEL layout
    # label. Reduced-dim appending (below) is a single-input-reduction concern.
    is_matmul = _is_matmul(op_spec.op)
    use_op_dims = not (is_matmul or _is_conv(op_spec.op))
    matmul_x_reuse_dims: list[Symbol] = []
    # Detect indirect access from device_coordinates: index tensors are those
    # whose name is referenced by an IndirectAccess in another tensor's coordinates,
    # and value tensors are those that contain IndirectAccess in their coordinates.
    index_tensor_indices = {
        i for i, arg in enumerate(op_spec.args) if is_index_tensor(arg, op_spec)
    }
    has_indirect_access = bool(index_tensor_indices)

    # For indirect access: pre-compute index tensor layouts (first pass).
    # mb_sym injects a dimension for P=1 gathers (all-constant coords).
    index_tensor_layouts: dict[int, tuple[list, Any]] = {}
    index_active_dims: dict[int, set] = {}
    if has_indirect_access:
        index_tensor_layouts, index_active_dims = _collect_index_tensor_layouts(
            op_spec,
            symbol_mapping,
            index_tensor_indices,
            logger,
            mb_sym=mb_sym,
            index_stick_syms=index_stick_syms,
        )

    missing_dim = None
    sdsc_args: list[SDSCArgs] = []
    matmul_n_dim = injected_dims.get("matmul_n_dim")

    # An indirect store's destination dim order, for broadcasting its data
    # inputs in Step 2b below; the same for every input, so computed once.
    scatter_dest_order: list[Symbol] | None = None
    if has_indirect_access and is_indirect_value_tensor(op_spec.args[-1]):
        scatter_dest_order, _ = _get_device_dim_order(
            op_spec.args[-1],
            symbol_mapping,
            op_spec,
            tensor_position=len(op_spec.args) - 1,
        )

    for i, arg in enumerate(op_spec.args):
        is_qfp8wt_2d_stick = _is_qfp8wt_2d_stick(arg, op_spec)
        if is_qfp8wt_2d_stick:
            _check_qfp8wt_offset(arg, op_spec.op != IDENTITY_OP)
        tile_advance = (
            _qfp8wt_tile_advance(arg, op_spec)
            if is_qfp8wt_2d_stick
            else arg.device_tile_advance_expr
        )
        # Step 1: Determine dimension order and stick dimension.
        # Index tensors use their pre-computed layout (their coords have no IndirectAccess).
        if has_indirect_access and i in index_tensor_layouts:
            dim_order, stick_dim = index_tensor_layouts[i]
        else:
            dim_order, stick_dim = _get_device_dim_order(
                arg, symbol_mapping, op_spec, tensor_position=i
            )

        if is_matmul and i == 0 and len(op_spec.args) >= 3 and matmul_n_dim is None:
            matmul_x_reuse_dims = _matmul_reuse_dims(op_spec, symbol_mapping, dim_order)

        # Case 2 (MutationLayoutSHOULDREMOVE) ops carry an authoritative
        # device-stride sympy.Expr for each coarse-tiled dim's per-iteration
        # advance, stamped by loop_tiling_lowering.lower_loop_tiling (host-stride
        # terms) and substituted to device-stride terms, per-arg, by
        # spyre_kernel.create_tensor_arg. The per-iteration *advance* across
        # levels is handled later, in compute_ops.generate_sdsc's
        # affine_strides construction (which is structured per level). Here
        # we only need the **iteration-0 base** fact -- the actual
        # (innermost) tile extent this arg is written/read at per
        # iteration, and the full extent it sits within -- to compute a
        # correct base offset/backGap, since device_coordinates cannot
        # represent "which supertile" for these ops (see "Invariants and
        # failure modes" in docs/source/compiler/loop_nodes.md). The innermost
        # level that tiles a given dim owns its true per-iteration
        # tile_size; the full extent is that tile_size times every level's
        # supertile_count for that dim.
        sdsc_dim_advance: dict[Symbol, tuple[int, int]] = {}
        tiled_constant_axes: set[int] = set()
        if arg.device_tile_advance_expr is not None:
            arg_elem_bytes = num_bytes(arg.device_dtype)
            for level_syms in op_spec.tiled_symbols:
                for sym in level_syms:
                    if sym not in symbol_mapping:
                        continue
                    coeff = coeff_through_floor(arg.device_tile_advance_expr, sym)
                    if not coeff:
                        continue
                    tile_size = int(coeff) * arg_elem_bytes
                    trip_count = op_spec.tiled_symbol_trip_counts.get(sym, 1)
                    sdsc_sym = symbol_mapping[sym]
                    sdsc_dim_advance[sdsc_sym] = (tile_size, trip_count)
                    element_advance = int(coeff)
                    candidates = [
                        axis
                        for axis, coordinate in enumerate(arg.device_coordinates[:-1])
                        if int(arg.device_size[axis]) > 1
                        and not coordinate.xreplace(symbol_mapping).free_symbols
                        and math.prod(arg.device_size[axis + 1 :]) == element_advance
                    ]
                    if len(candidates) == 1:
                        tiled_constant_axes.add(candidates[0])

        # A loop dimension tiled down to one disappears from the op's
        # iteration space but may remain as a non-unit constant axis in the
        # backing device layout. Fold that axis into the next inner logical
        # dimension so SDSC emits the required gap between repetitions of the
        # next outer role. The tile-advance coefficient identifies precisely
        # which constant axis belongs to the surrounding LoopSpec.
        gap_factor_by_inner_axis: dict[int, int] = {}
        for tiled_axis in tiled_constant_axes:
            for inner_axis in range(tiled_axis + 1, len(arg.device_coordinates) - 1):
                coordinate = arg.device_coordinates[inner_axis].xreplace(symbol_mapping)
                if coordinate.free_symbols:
                    gap_factor_by_inner_axis[inner_axis] = gap_factor_by_inner_axis.get(
                        inner_axis, 1
                    ) * int(arg.device_size[tiled_axis])
                    break

        pool_pitch_scale = (
            _pool_spatial_pitch_scale(
                arg,
                op_spec,
                symbol_mapping,
                # kj is the W window symbol (POOL_DIM_LABELS order mb,i,j,out,ki,kj).
                window_symbols=(Symbol(POOL_DIM_LABELS[5]),),
            )
            if _is_pool(op_spec.op) and arg.is_input
            else {}
        )

        scales: dict = {}
        strides: dict = {}
        offsets: dict = {}
        backGap: dict[Symbol, int] = {}
        max_dim_sizes: dict = {}
        reduced_dims: list = []

        # Reinstated unit output-spatial dims (see the pool 1x1 block in
        # parse_op_spec) are absent from the tensor's device_coordinates because
        # the buffer genuinely has no extent > 1 there.  They must still appear in
        # layoutDimOrder_: each window dim is mapped through its spatial dim's
        # paddingSizes_ entry, so a spatial dim missing from the layout leaves its
        # window dim unmappable.  They are ordinary size-1 data dims (scale_ 1),
        # NOT reductions, so insert them here, ahead of Step 2, rather than letting
        # them fall into reduced_dims (scale -1).
        #
        # Their POSITION matters even though their extent is 1: the backend walks
        # the tensor in layoutDimOrder_ order, and a spatial dim placed innermost
        # (the old behavior) is declared inside every dim that is physically
        # inside it.  For 2x64x8x8 k8 s8 that declared [j, i, mb] where memory
        # holds mb innermost, so each core walked 64 consecutive sticks as one
        # 8x8 window -- rows 0-3 of BOTH images -- and every batch read the wrong
        # image.  Placing i innermost ([i, j]) likewise declared H inside W for
        # H_out == 1, so each W output read a transposed window.
        if unit_spatial_dims and not (
            has_indirect_access and i in index_tensor_indices
        ):
            for _usd in unit_spatial_dims:
                if _usd not in dim_order:
                    dim_order = _insert_unit_spatial_dim(
                        dim_order, _usd, unit_spatial_ref_order
                    )
            if unit_spatial_ref_order is None and any(
                w in dim_order for w in _POOL_WINDOW_OF.values()
            ):
                unit_spatial_ref_order = list(dim_order)

        # Step 2: Handle reduced dimensions — skip for index tensors.
        if (
            use_op_dims
            and dim_order != dims
            and not _is_topk(op_spec.op)
            and not _is_index_masking_op(op_spec.op)
        ):
            if not (has_indirect_access and i in index_tensor_indices):
                reduced_dims = [
                    d for d in op_dim_order if d not in dim_order and d != mb_sym
                ]
                dim_order = dim_order + reduced_dims

        # Step 2b: an indirect store's data input is broadcast over the
        # destination dims it lacks: take the destination's dim order and
        # read those dims with scale -1 (#6719). When Step 2 ran, it already
        # appended every missing op dim, so this only acts when it did not.
        # Inputs that carry all the destination's dims (the usual scatter
        # source) are left as they are.
        if (
            scatter_dest_order is not None
            and i not in index_tensor_indices
            and not is_indirect_value_tensor(arg)
        ):
            broadcast_dims = [d for d in scatter_dest_order if d not in dim_order]
            if broadcast_dims:
                dim_order = scatter_dest_order + [
                    d for d in dim_order if d not in scatter_dest_order
                ]
                reduced_dims = reduced_dims + broadcast_dims

        if is_matmul and i == 0 and matmul_x_reuse_dims:
            # Two cases for reuse dims on x:
            #
            # Batch-broadcast (normal): E is in x, y, and output but y sticks
            # on N — E is a genuine outer-loop dim x iterates over and should
            # appear in x's layout with scale=-1 (reduced_dim).
            #
            # M=1 (coarse-tiling GEMV): N leaks into x's physical dep index,
            # so x_dim_order already contains y_stick (N).  The backend
            # computes x's reuse dim by set-subtraction (KERNEL - INPUT); if N is
            # in both, the result is empty and the backend asserts
            # inp0_reuse_dim.size() == 1.  Strip N from x's layout so INPUT stays
            # K-only and the backend correctly identifies N as x's broadcast
            # dim.
            # Partition matmul_x_reuse_dims into two mutually exclusive,
            # exhaustive subsets based on membership in x's current dim_order.
            x_dim_order_set = set(dim_order)
            m1_reuse = [d for d in matmul_x_reuse_dims if d in x_dim_order_set]
            batch_reuse = [d for d in matmul_x_reuse_dims if d not in x_dim_order_set]
            # Strip M=1 reuse dims (already in dim_order due to N leak).
            dim_order = [d for d in dim_order if d not in m1_reuse]
            # Append batch-broadcast reuse dims as reduced_dims (scale=-1).
            reduced_dims = reduced_dims + batch_reuse
            dim_order = dim_order + batch_reuse

        # Step 3: Handle missing stick dimension — skip for index tensors.
        topk_stick_fallback_sym = injected_dims.get("topk_stick_fallback_sym")
        if op_stick_dim is None and not (
            has_indirect_access and i in index_tensor_indices
        ):
            if indirect_stick_sym is not None:
                # Sub-stick indirect scatter: the stick sym was injected into the
                # iteration space by compile_op_spec (e.g. "y":64).  Use it directly
                # as the stick dim for value/destination tensors.  The first-missing-dim
                # fallback below would wrongly pick the outer loop variable (e.g. mb=T)
                # as the stick, causing the token loop to be treated as the stick
                # and padded up to stick size — which then mismatches the physical
                # device layout and triggers a dimension mismatch.
                stick_dim = indirect_stick_sym
            elif topk_stick_fallback_sym is not None:
                # Use the same op-level fallback stick for every arg
                # (topk's input/output would otherwise pick different symbols).
                stick_dim = topk_stick_fallback_sym
            else:
                stick_dim = next((d for d in dims if d not in op_dim_order), None)
                if stick_dim is None:
                    raise ValueError(
                        f"{op_spec.op}: no free dimension available as the stick "
                        f"dimension of argument {i}"
                    )
            # The stick dim is absent from the *op*'s dim_order, but an
            # individual arg may already carry it: a conv2d kernel tensor
            # gets ki/kj added explicitly by _get_device_dim_order (they are
            # structural for the weight even when they do not appear in its
            # device_coordinates). Appending unconditionally would repeat the
            # dim -- e.g. a single-channel depthwise weight [1, 1, 3, 3] has
            # dim_order [kj, ki] and became [kj, ki, ki], which the scheduler
            # rejects with "external allocations with repeated dimensions".
            if stick_dim not in dim_order:
                dim_order = dim_order + [stick_dim]

        # layernormscale is unary on one value per stick. For fp32 the stick dim
        # is reduced on the input and on the output; otherwise only on the input.
        if op_spec.op == "layernormscale" and (
            arg.device_dtype == DataFormats.IEEE_FP32 or len(sdsc_args) == 0
        ):
            reduced_dims = [stick_dim]
        stride_dim_order = [
            d for d in dim_order if d not in reduced_dims
        ] + reduced_dims

        # The K axis of a QFP8WT 2D stick is device coordinate -2.
        qfp8wt_k_sym = None
        if is_qfp8wt_2d_stick and len(arg.device_coordinates) >= 2:
            _k_syms = arg.device_coordinates[-2].xreplace(symbol_mapping).free_symbols
            if len(_k_syms) == 1:
                qfp8wt_k_sym = next(iter(_k_syms))

        for dim in dim_order:
            stride_idx = stride_dim_order.index(dim)
            # A tiled-away loop role may survive as a constant physical axis.
            # Locate live roles by coordinate identity so that slot cannot
            # shift an outer role onto the wrong device extent.
            physical_axis = _unambiguous_physical_axis(arg, dim, symbol_mapping)
            if (
                dim == stick_dim
                and physical_axis not in gap_factor_by_inner_axis
                and not any(
                    physical_axis is not None and axis > physical_axis
                    for axis in gap_factor_by_inner_axis
                )
            ):
                # Keep the positional handling for ordinary stick dimensions.
                # When a tiled-away axis precedes the stick's block axis,
                # however, include its gap just as for a non-stick dimension:
                # [Hkv, G, D/64, D%64] with G tiled to one still has a G*D
                # stride between heads, even if one core handles several heads.
                # Likewise when a tiled-away role's gap folds into a live axis
                # inside the block axis: in [D/64, Hkv, G, S, D%64] the
                # positional lookup would read G's extent as the stick count.
                physical_axis = None

            if has_indirect_access and (
                i in index_tensor_indices or is_indirect_value_tensor(arg)
            ):
                scales[dim] = 1
            elif dim in reduced_dims and op_spec.op != "layernormscale":
                scales[dim] = -2 if (stick_dim is None and dim == op_stick_dim) else -1
            elif dim in reduced_dims and op_spec.op == "layernormscale":
                scales[dim] = -2 if (dim == stick_dim) else -1
            else:
                scales[dim] = 1

            if physical_axis is not None:
                # Coarse-tiled layouts may contain constant physical axes that
                # have no live loop role. Use the role's actual coordinate
                # position so those axes contribute to its physical stride
                # without being mistaken for a neighboring logical role.
                physical_gap_factor = gap_factor_by_inner_axis.get(physical_axis, 1)
                strides[dim] = (
                    math.prod(arg.device_size[physical_axis:]) * physical_gap_factor
                )
                dim_device_stride = math.prod(arg.device_size[physical_axis + 1 :])
                # A pool input's innermost spatial axis under-reports the
                # physical pitch; scale the strides that span it (see
                # _pool_spatial_pitch_scale).  dim_device_stride is deliberately
                # NOT rescaled: it feeds the coordinate fold's own extent, and
                # overriding it collapses the H advance.
                pitch_scale = pool_pitch_scale.get(physical_axis)
                if pitch_scale is not None:
                    num, den = pitch_scale
                    # The stride contains the (outer, window) pair's product as a
                    # factor by construction; a miss means a broken invariant, so
                    # raise rather than silently keep a known-short stride.
                    if strides[dim] % den != 0:
                        raise ValueError(
                            f"pool pitch scale {num}/{den} does not divide "
                            f"stride {strides[dim]} of dim {dim}"
                        )
                    strides[dim] = strides[dim] // den * num
            # Injected stick dims don't exist in device_size; use stride=1.
            elif (
                has_indirect_access
                and i in index_tensor_indices
                and dim in (index_stick_syms.values() if index_stick_syms else [])
            ):
                strides[dim] = 1
                dim_device_stride = 1
            else:
                strides[dim] = _calculate_device_stride(stride_idx, arg.device_size)
                dim_device_stride = math.prod(arg.device_size[-stride_idx - 1 :])
            offsets[dim] = 0

            if dim == stick_dim and dim in sdsc_dim_advance:
                # Authoritative fact from coarse_tile.py: the stick dim's
                # iteration-0 tile is tile_size elements out of
                # supertile_count tiles total (supertile_count already folds
                # in every nesting level that tiles this dim, when there is
                # more than one -- see the accumulation above).
                # _get_device_dim_order's dim_order walk can place the stick
                # dim at a different position for this (Case 2 / mutated) arg
                # than for its sibling args, which makes the stride_idx-based
                # arg.device_size[-stride_idx-2] lookup below read the wrong
                # slot for this arg specifically (see "Invariants and failure
                # modes" in docs/source/compiler/loop_nodes.md). Use the
                # authoritative supertile count for dev_dim_size instead of
                # trusting that slot. Scoped to the stick dim only: other
                # coarse-tiled dims (e.g. mb) already read the correct slot
                # via the existing device_size lookup for every arg in this
                # op, and overriding them too double-applies the tile split
                # baked into arg.device_size, corrupting an already-correct
                # stride (see the input mb regression this scoping fixes).
                # This establishes only the iteration-0 base offset/backGap;
                # the per-iteration advance across nesting levels is applied
                # separately in compute_ops.generate_sdsc's affine_strides.
                tile_size, supertile_count = sdsc_dim_advance[dim]
                dev_dim_size = tile_size * supertile_count
                it_dim_size = tile_size
            else:
                # A reduced dim (e.g. a conv's ki/kj on the output arg) has no
                # physical axis here, so stride_idx can run past device_size once
                # enough unit dims are squeezed out; fall back to the iteration
                # extent, which skips the padding corrections below.
                size_idx = -stride_idx - 2
                if physical_axis is not None:
                    dev_dim_size = arg.device_size[
                        physical_axis
                    ] * gap_factor_by_inner_axis.get(physical_axis, 1)
                elif -size_idx > len(arg.device_size):
                    dev_dim_size = iteration_space[dim]
                else:
                    dev_dim_size = arg.device_size[size_idx]
                it_dim_size = iteration_space[dim]
                if dim == stick_dim:
                    stick_size = arg.device_dtype.elems_per_stick()
                    dev_dim_size *= stick_size
                    it_dim_size = ((it_dim_size - 1) // stick_size + 1) * stick_size

            if has_indirect_access:
                max_dim_sizes[dim] = compute_indirect_max_dim_sizes(
                    i,
                    dim,
                    stick_dim,
                    stride_idx,
                    dev_dim_size,
                    op_spec,
                    symbol_mapping,
                    index_tensor_indices,
                    index_active_dims,
                    logger,
                )
            else:
                max_dim_sizes[dim] = -1

            # Same out-of-range case as the device_size lookup above: such a dim
            # has no device coordinate either, and this subscript would raise
            # before the size comparison below could skip it.
            coord_idx = physical_axis if physical_axis is not None else -stride_idx - 2
            dim_coord = (
                arg.device_coordinates[coord_idx]
                if (
                    physical_axis is not None
                    or -coord_idx <= len(arg.device_coordinates)
                )
                else None
            )
            if (
                dim_coord is not None
                and not isinstance(dim_coord, IndirectAccess)
                and dev_dim_size != it_dim_size
            ):
                dim_offset = int(dim_coord.as_coeff_Add()[0])
                coord_without_offset = dim_coord.as_coeff_Add()[1]
                n_coords = len(arg.device_coordinates)
                if is_qfp8wt_2d_stick and coord_idx % n_coords == n_coords - 2:
                    dim_offset = _qfp8wt_k_sticks(dim_offset, "a slice start")
                offsets[dim] = dim_offset * dim_device_stride
                # conv2d addresses the difference between device and iteration space sizes
                # through the window/padding machinery in _conv2d_sdsc_fields, which already
                # accounts for the gap between the device extent and the
                # iteration extent. Emitting a backGap for a conv op double-counts
                # that gap and corrupts the generated addressing.
                #
                # The same holds for a pool's windowed spatial dims: their
                # paddingSizes_ entry declares totalSize_ (the real extent) and
                # unneededPad_ (the unread slack), so the device-vs-iteration gap
                # is already described.  A 1x1 pool output made this visible --
                # dev extent 8 against iteration extent 1 emitted a spurious
                # backGap 7 on both axes, where none belongs.  Only the
                # dims that actually carry a window entry are suppressed; a pool's
                # other dims (mb/out) keep the normal backGap.
                _pool_window_dim = str(dim) in pool_window_spatial_dims
                # A QFP8WT block axis (neither K nor the stick) that an identity
                # op visits one block of: the block's start address is already in
                # offsets[dim].  In a 2D-stick layout the stick dim's 64-column
                # groups are the outermost axis, so a gap here would stretch
                # the stride between those groups.  Limited to identity ops, the
                # ones that newly take the 2D stick; matmul kernels keep their
                # existing gaps.
                _qfp8wt_single_block = (
                    op_spec.op == IDENTITY_OP
                    and qfp8wt_k_sym is not None
                    and dim != qfp8wt_k_sym
                    and dim != stick_dim
                    and it_dim_size == 1
                )
                if (
                    not _is_conv(op_spec.op)
                    and not _pool_window_dim
                    and dev_dim_size > it_dim_size
                ):
                    if not _qfp8wt_single_block:
                        backGap[dim] = dev_dim_size - it_dim_size
                elif (
                    dim != stick_dim
                    and dim not in reduced_dims
                    and not (_is_conv(op_spec.op) or _is_pool(op_spec.op))
                    and coord_without_offset.xreplace(symbol_mapping) == dim
                    and coord_without_offset in op_spec.iteration_space
                    and -(
                        -it_dim_size
                        // int(op_spec.iteration_space[coord_without_offset][1])
                    )
                    <= dev_dim_size
                ):
                    # Keep the per-core extent guard above in sync with
                    # work_division_constraints.overlapping_window_split_domains.
                    # An overlapping read (``x.unfold(d, 4, 2)``: device row
                    # ``2*w + k``) gives the window variable a device dimension
                    # smaller than its range; it spills into the next outer
                    # dimension. The backend lays dimensions out by iteration
                    # extent, so shrink this one back to its physical size with
                    # a negative backGap, or every outer stride is scaled by
                    # it/dev. Only when the work division leaves at most
                    # ``dev_dim_size`` values per core (see
                    # overlapping_window_split_domains): the backend also caps
                    # in-core iteration at the layout extent, so no core
                    # iterates into the gap (issue #5347). Otherwise the
                    # division pins the overlapping outer variable to one value
                    # per core instead and the iteration-extent layout is
                    # already exact.
                    backGap[dim] = dev_dim_size - it_dim_size
                # Overlapping views can iterate beyond an aligned physical
                # axis (e.g. unfold's window is wider than its step). Core
                # offsets divide this span by the work split, so use the
                # iteration extent even when it exceeds the device extent.
                strides[dim] = strides[dim] // dev_dim_size * it_dim_size

        # Injected dimensions (mb_sym for P=1, stick symbols for absent coords)
        # require explicit max_dim_size: 1 for value/output, -1 for others.
        injected_dim_sizes: dict[Symbol, int] = {}

        # P=1 gather: mb_sym prepended to value/output tensors only (index
        # tensors already have it from _collect_index_tensor_layouts).
        is_index_p1 = (
            mb_sym is not None and has_indirect_access and i in index_tensor_indices
        )
        if mb_sym is not None and not is_index_p1:
            dim_order = [mb_sym] + dim_order
            scales[mb_sym] = 1
            strides[mb_sym] = _calculate_device_stride(0, arg.device_size)
            offsets[mb_sym] = 0
            injected_dim_sizes[mb_sym] = 1 if is_indirect_value_tensor(arg) else -1

        # Injected stick dims: set max_dim_size=1 for all tensors
        # that carry them in dim_order.
        if index_stick_syms:
            for idx, stick_sym in index_stick_syms.items():
                if stick_sym in dim_order:
                    injected_dim_sizes[stick_sym] = 1

        for dim, size in injected_dim_sizes.items():
            max_dim_sizes[dim] = size

        # For topk: inject topk_missing_dim only into output tensor's dim_order.
        topk_missing_dim = injected_dims.get("topk_missing_dim")
        if topk_missing_dim is not None and i == len(op_spec.args) - 1:
            dim_order = dim_order + [topk_missing_dim]
            scales[topk_missing_dim] = 1
            strides[topk_missing_dim] = _calculate_device_stride(
                len(dim_order) - 1, arg.device_size
            )
            offsets[topk_missing_dim] = 0
            max_dim_sizes[topk_missing_dim] = -1

        # For matmul N=1: inject matmul_n_dim into y (i==1) and output (i==-1) tensors.
        if (
            matmul_n_dim is not None
            and is_matmul
            and (i == 1 or i == len(op_spec.args) - 1)
        ):
            dim_order = dim_order + [matmul_n_dim]
            stick_dim = (
                matmul_n_dim  # Override stick_dim to be the injected N dimension
            )
            scales[matmul_n_dim] = 1
            strides[matmul_n_dim] = _calculate_device_stride(
                len(dim_order) - 1, arg.device_size
            )
            offsets[matmul_n_dim] = 0
            max_dim_sizes[matmul_n_dim] = -1

        real_stick = op_stick_dim if stick_dim is None else stick_dim
        effective_stick = [real_stick]
        layout_labels = _get_tensor_layout_labels(use_op_dims, op_spec.op)

        # Special handling for QFP8WT KERNEL tensors: the element arrangement
        # alone selects the 2D stick [2, stick_size/2], whatever the op (matmul
        # weight, quantization, or an identity op such as a scatter or gather
        # with or without indirect access). The one exception is fp8todl16,
        # which carries a QFP8WT-arranged tensor as input but uses a 1D flat FP8
        # input.
        # Both sides of a scatter (source and destination) must use the 2D
        # stick, so that both treat pairs of K-elements as one 2-element outer
        # stick; otherwise the 1D-stick source wins the OUTPUT-label race in
        # get_indirect_layout_label and the destination records the wrong size.
        dtype_stick_size = arg.device_dtype.elems_per_stick()
        layout_stick_size = [dtype_stick_size]
        if _is_qfp8wt_2d_stick(arg, op_spec):
            # FP8 KERNEL needs 2D stick: [2, stick_size/2]
            layout_stick_size = [2, dtype_stick_size // 2]
            # The 2D stick packs 2 values of the weight's K dim against 64 of
            # its N (stick) dim, so stickDimOrder_ is [K, N] with the real
            # stick dim last. K sits directly outside the stick, at device
            # coordinate -2, for every rank and every reader, including
            # through a view: nonstick_dim_order puts it there for a matmul
            # weight (from the matmul's reduction variable), and
            # qfp8wt_dim_order does by default otherwise.
            companion = None
            k_syms = arg.device_coordinates[-2].xreplace(symbol_mapping).free_symbols
            if len(k_syms) == 1:
                companion = next(iter(k_syms))
            if (
                companion is not None
                and companion in dim_order
                and companion != real_stick
            ):
                effective_stick = [companion, real_stick]
            else:
                # K not identifiable (e.g. a rank-1 weight): keep the
                # positional behaviour.
                effective_stick = dim_order[-2:]

        if has_indirect_access:
            label = get_indirect_layout_label(
                i,
                index_tensor_indices,
                layouts,
                dim_order,
                effective_stick,
                layout_stick_size,
                layout_labels,
                _get_layout_label,
                logger,
            )
        else:
            label = _get_layout_label(
                layouts,
                dim_order,
                effective_stick,
                layout_stick_size,
                layout_labels,
            )

        # Index tensors carry 32-bit integer indices; the backend's index
        # conversion reads SENUINT32 or IEEE_FP32 (integers held in a float).
        # Keep fp32 as it is: relabelling it would read the float bits as
        # integers. An index is int32 on the host (PyTorch refuses a float
        # one), so its device format alone tells an fp32-held one apart.
        if has_indirect_access and i in index_tensor_indices:
            if is_fp32_held_index(None, arg.device_dtype):
                arg_data_format = DataFormats.IEEE_FP32
            else:
                arg_data_format = DataFormats.SENUINT32
        else:
            arg_data_format = _get_data_format(op_spec.op, arg.device_dtype)

        # allocation keys are mutually exclusive (see TensorArg.allocation
        # docstring in op_spec.py); this chain just reads whichever one is
        # present. Priority order here is cosmetic, not semantic.
        start_addr = (
            arg.allocation.get("hbm_pool")
            if "hbm_pool" in arg.allocation
            else arg.allocation.get("lx")
            if "lx" in arg.allocation
            else arg.allocation.get("hbm")
        )

        is_idx_tensor = has_indirect_access and i in index_tensor_indices
        related_val_idx = (
            get_value_tensor_idx_for_index(op_spec, i) if is_idx_tensor else -1
        )

        sdsc_arg = SDSCArgs(
            layout=label,
            dim_order=dim_order,
            data_format=arg_data_format,
            scales=scales,
            strides=strides,
            offsets=offsets,
            max_dim_sizes=max_dim_sizes,
            allocation=arg.allocation,
            start_address=start_addr,
            backGap=backGap,
            arg_index=arg.arg_index,
            is_index_tensor=is_idx_tensor,
            related_value_tensor_idx=related_val_idx,
            device_tile_advance_expr=tile_advance,
            element_arrangement=arg.element_arrangement,
            non_unified_shard_bytes=arg.non_unified_shard_bytes,
            non_unified_offset_bytes=arg.non_unified_offset_bytes,
            non_unified_shard_dim=(
                # Map the planner's raw pinned symbol to the emitted dim
                # label, the same rename every other symbol gets, so the
                # guard can compare it against work_slices' keys.
                symbol_mapping.get(arg.non_unified_shard_dim, arg.non_unified_shard_dim)
                if arg.non_unified_shard_dim is not None
                else None
            ),
        )
        if arg.work_division is not None:
            sdsc_arg.work_division = arg.work_division.remap_symbols(symbol_mapping)
        sdsc_args.append(sdsc_arg)

    return sdsc_args, layouts, missing_dim


def _get_op_func(
    op: str,
    is_reduction: bool,
    output_scales: dict,
) -> str:
    """Return the SDSC opfunc string for an operation.

    Non-stick reductions append the ``nonstick`` suffix.  All other ops map to
    their op name unchanged.
    """
    if _is_pool(op) or _is_conv(op):
        return op
    # quantscalepertokenfp8 maps directly to deeptools operator (no "nonstick" suffix)
    if op == QUANTSCALEPERTOKENFP8_OP:
        return op
    # count_non_zero_* are nonstick reductions, but deeptools names the opfunc
    # without the suffix (SuperDSC-Bundle spec: "count_non_zero_round_up").
    if op in COUNT_NON_ZERO_OPS:
        return op
    if (
        is_reduction
        and not _is_matmul(op)
        and not _is_topk(op)
        and not _is_conv(op)
        and -2 not in output_scales.values()
        and not _is_index_masking_op(op)
    ):
        return op + "nonstick"
    return op


def _concretize_for_sdsc(expr: Expr) -> int:
    """Concretize a symbolic expression at the SDSC generation boundary.

    Every SDSC is fully concrete, so this is the final concretization point in
    the pipeline. A declared dimension never reaches it: outside a
    ``for_each_tile`` loop it is refused in ``create_op_spec``, and inside one
    the body is a static tile. Any other size symbol is resolved to this
    compile's size by ``guarding_hint_or_throw``, which raises when it cannot.
    """
    if isinstance(expr, int):
        return expr
    if isinstance(expr, Integer):
        return int(expr)
    if hasattr(expr, "free_symbols") and expr.free_symbols:
        # This is a correctness-critical boundary: the SDSC JSON / DeepTools
        # backend needs the *true* concrete size, not an optimization heuristic.
        # guarding_hint_or_throw resolves backed symbols and raises on unbacked
        # ones, rather than silently emitting a fallback (e.g. sys.maxsize) size.
        return V.graph.sizevars.guarding_hint_or_throw(expr)
    return int(expr)


def _merged_reduction_dim_order(op_spec, symbol_mapping):
    """Union op_dim_order/op_stick_dim across every reduction operand.

    A broadcast operand (e.g. an expand()'d reduction input) collapses the
    dims it does not vary over to a constant, dropping them from its own
    dim_order; a reduction's destination/accumulator likewise elides its own
    stick to a constant. Basing op_dim_order on a single operand can
    therefore miss dims that only appear on another operand, so this merges
    the per-operand dim orders instead, keeping the first non-None stick
    symbol seen.

    Operands are visited in op_spec.args order. A dim shared by two operands
    is assumed to appear in the same relative order in both; if they
    disagree, the order from the first operand to mention it wins.
    """
    merged_order: list[Symbol] = []
    merged_stick: Symbol | None = None
    for arg in op_spec.args:
        order, stick = _get_device_dim_order(arg, symbol_mapping)
        if merged_stick is None:
            merged_stick = stick
        for sym in order:
            if sym not in merged_order:
                merged_order.append(sym)
    return merged_order, merged_stick


def _round_up_to_stick(
    sdsc_iteration_space: dict,
    sym,
    stick_size: int,
    caller: str,
) -> int:
    """Round ``sdsc_iteration_space[sym]`` up to the next stick boundary.

    Returns the number of padding elements added.
    """
    cur = sdsc_iteration_space[sym]
    padded = ((cur + stick_size - 1) // stick_size) * stick_size
    if padded > cur:
        logger.debug("%s: extending %s %d -> %d", caller, sym, cur, padded)
        sdsc_iteration_space[sym] = padded
    return padded - cur


def _extend_matmul_k_to_padded(
    op_spec: OpSpec,
    sdsc_iteration_space: dict,
    symbol_mapping: dict,
) -> dict:
    """Extend sdsc_iteration_space[K] to K_padded for matmul ops.

    Returns ``{K_sym: K_padded - K}`` (empty if K is not extended), since the
    later ``_get_padded_iteration_space`` no longer sees K as padded.

    The IR-level padding pass pads y's K dimension to K_padded rows but keeps
    the host iteration space (and op_spec.iteration_space) at K.  This function
    computes K_padded = round_up(K, stick_size) and updates
    sdsc_iteration_space[K_sym] before _create_sdsc_tensors runs.

    With sdsc_iteration_space[K_sym] = K_padded:
    - y's dev_dim_size for K == it_dim_size → backGap branch never fires for y.
    - Strides are computed against K_padded → correct for K_padded-extended iteration.
    - _get_padded_iteration_space becomes a no-op for K (already aligned).
    """
    # y is always args[1] for matmul.
    y_arg = op_spec.args[1]
    reduction = matmul_reduction_dim(op_spec.iteration_space, op_spec.args)
    k_sym = symbol_mapping.get(reduction)

    # Collect non-stick symbols in y's device_coordinates (after symbol_mapping).
    y_dim_order, y_stick_dim = _get_device_dim_order(y_arg, symbol_mapping)
    # y_stick_dim is the within-stick symbol; the remaining dims include K.
    y_non_stick_syms: set = set(y_dim_order) - ({y_stick_dim} if y_stick_dim else set())
    if k_sym not in y_non_stick_syms:
        logger.warning(
            "_extend_matmul_k_to_padded: K symbol %s is not a non-stick dim of y "
            "(y_non_stick=%s), skipping",
            k_sym,
            y_non_stick_syms,
        )
        return {}

    if k_sym not in sdsc_iteration_space:
        logger.warning(
            "_extend_matmul_k_to_padded: K symbol %s not in sdsc_iteration_space %s, skipping",
            k_sym,
            list(sdsc_iteration_space.keys()),
        )
        return {}

    # Compute K_padded by rounding K up to the next stick boundary.
    # Reading K_padded from y_arg.device_size would be wrong when y is a view
    # (e.g. a slice) of a larger buffer: device_size reflects the underlying
    # allocation's K extent, not the slice's logical K, so it can be larger
    # than the matmul's actual K and would over-extend the iteration space.
    stick_size = y_arg.device_dtype.elems_per_stick()
    added = _round_up_to_stick(
        sdsc_iteration_space, k_sym, stick_size, "_extend_matmul_k_to_padded"
    )
    return {k_sym: added} if added > 0 else {}


def _matmul_reuse_dims(
    op_spec: OpSpec,
    symbol_mapping: dict,
    x_dim_order: list[Symbol],
) -> list[Symbol]:
    """Dims x is broadcast over (in y/output, not in x, excluding N).

    matmul broadcasts x over batch dims it doesn't index (issue #3888/#3927).
    These are indistinguishable from the true generated dim N by set membership
    alone. Use layout policy to disambiguate: y and output always stick on N,
    broadcast-batch dims never do. N = y's stick dim; others are reuse dims.

    M=1 exception: when M=1, the M loop symbol is size-folded away and N leaks
    into x's index expression (x iterates over both N and K).  Consequently
    y_stick (N) appears in x_dim_order.  In this case x genuinely reuses over N
    (a GEMV broadcasts x over all output columns), so return [y_stick].
    """
    y_arg = op_spec.args[1]
    out_arg = op_spec.args[-1]
    y_dim_order, y_stick = _get_device_dim_order(y_arg, symbol_mapping)
    out_dim_order, out_stick = _get_device_dim_order(out_arg, symbol_mapping)
    if y_stick is None:
        return []
    if y_stick in set(x_dim_order):
        # M=1: N leaked into x's dim_order; N is x's reuse dim.
        return [y_stick]
    y_syms = set(y_dim_order) | {y_stick}
    out_syms = set(out_dim_order) | ({out_stick} if out_stick is not None else set())
    reuse_syms = (y_syms & out_syms) - set(x_dim_order) - {y_stick}
    return [d for d in y_dim_order if d in reuse_syms]


def _extend_restickify_to_padded(
    op_spec: OpSpec,
    sdsc_iteration_space: dict,
    symbol_mapping: dict,
) -> None:
    """Round sdsc_iteration_space[stick_sym] up to a stick boundary for each
    restickify arg.  Both input (old stick) and output (new stick) may carry
    the unaligned iter, so we extend per-arg.

    Running before ``_create_sdsc_tensors`` keeps backGap correct: the
    unaligned-stick arg gets dev_dim_size==it_dim_size on the within-stick
    axis (no backGap), and the other arg's outer-split strides are computed
    against the padded extent (no stale-stride mismatch with the later
    widening done by ``_get_padded_iteration_space``).
    """
    for arg in op_spec.args:
        _, stick_sym = _get_device_dim_order(arg, symbol_mapping)
        if stick_sym is None or stick_sym not in sdsc_iteration_space:
            continue
        stick_size = arg.device_dtype.elems_per_stick()
        _round_up_to_stick(
            sdsc_iteration_space, stick_sym, stick_size, "_extend_restickify_to_padded"
        )


def _inject_implicit_conv_kernel_dims(
    is_conv2d: bool,
    op_spec: OpSpec,
    sdsc_iteration_space: dict,
    dim_splits: dict,
    work_slices: dict,
) -> None:
    """Inject implicit kernel dimensions (ki, kj) for conv2d when kernel_size=1.

    When kernel_size=1, the kernel dimensions don't iterate naturally (they'd be
    0..0), so they don't appear in op_spec.iteration_space. We inject them here
    with their actual kernel sizes so they appear in sdsc_iteration_space and
    can be included in the kernel tensor's layoutDimOrder and coordinates_.
    """
    if not is_conv2d:
        return

    conv_params = op_spec.op_info.get("conv_params", {})
    kernel_h = conv_params.get("kernel_h", 1)
    kernel_w = conv_params.get("kernel_w", 1)

    ki_sym = Symbol("ki")
    kj_sym = Symbol("kj")

    # Inject missing kernel dimensions. For 1xN or Nx1 kernels, one dimension iterates
    # naturally (already in iteration_space) and the other is implicit (needs injection).
    if ki_sym not in sdsc_iteration_space:
        sdsc_iteration_space[ki_sym] = kernel_h
        dim_splits[ki_sym] = 1
        work_slices[ki_sym] = 1

    if kj_sym not in sdsc_iteration_space:
        sdsc_iteration_space[kj_sym] = kernel_w
        dim_splits[kj_sym] = 1
        work_slices[kj_sym] = 1


def _finalize_tensor_work_divisions(
    args: list[SDSCArgs],
    mapping_dims: tuple[Symbol, ...],
    work_slices: dict[Symbol, Any],
    core_map: dict[Symbol, Expr],
    num_cores: int,
    is_lx_relayout: bool,
    completed_producer_cores: tuple[int, ...],
) -> None:
    """Give every tensor one effective ownership after SDSC normalization."""

    operation_work_division = TensorWorkDivision(
        {dim: work_slices[dim] for dim in mapping_dims},
        {dim: core_map[dim] for dim in mapping_dims},
        num_cores=num_cores,
    )
    assert is_lx_relayout or all(arg.work_division is None for arg in args), (
        "per-tensor ownership is supported only for LX relayout identities"
    )
    for index, arg in enumerate(args):
        override = arg.work_division
        # A relayout tensor can override the operation-wide split on selected
        # dimensions; unsplit dimensions inherit one slice owned by core zero.
        effective = (
            operation_work_division
            if override is None
            else TensorWorkDivision(
                {dim: int(override.work_slices.get(dim, 1)) for dim in mapping_dims},
                {
                    dim: override.core_id_to_work_slice.get(dim, Integer(0))
                    for dim in mapping_dims
                },
                num_cores=override.num_cores or num_cores,
            )
        )
        active_core_ids = (
            completed_producer_cores
            if completed_producer_cores and index == 0
            else None
        )
        tensor_cores = effective.num_cores or num_cores
        tensor_owners = math.prod(effective.work_slices.values())
        valid = (
            tensor_cores == num_cores == tensor_owners
            if not is_lx_relayout
            else num_cores % tensor_cores == 0
            and tensor_cores % tensor_owners == 0
            and (active_core_ids is None or tensor_owners == len(active_core_ids))
        )
        if not valid:
            raise ValueError(
                f"tensor ownership uses {tensor_owners} slices across "
                f"{tensor_cores} of {num_cores} operation cores"
            )
        arg.work_division = effective


def _topk_injected_dims(
    op_spec: OpSpec,
    op_stick_fallback_sym: Symbol | None,
    symbol_mapping: dict,
    sdsc_iteration_space: dict,
    dim_splits: dict,
    work_slices: dict,
) -> dict[str, Symbol]:
    """Dims the topk kernel needs that the generic SDSC layout does not give it.

    - ``topk_stick_fallback_sym``: when topk has no real stick dim, every arg
      takes this one op-level fallback stick. Step 3 of _create_sdsc_tensors
      would otherwise pick it per arg, and could give the input and the output
      different symbols.
    - ``topk_missing_dim``: when every output dim is already in the input, a
      size-1 output-only dim for the k results, added to the iteration space
      here and to the output's dim_order by _create_sdsc_tensors.
    """
    injected: dict[str, Symbol] = {}
    if op_stick_fallback_sym is not None:
        injected["topk_stick_fallback_sym"] = op_stick_fallback_sym
    if len(op_spec.args) >= 2:
        input_arg = op_spec.args[0]
        output_arg = op_spec.args[-1]
        input_dim_order, _ = _get_device_dim_order(input_arg, symbol_mapping, op_spec)
        output_dim_order, _ = _get_device_dim_order(output_arg, symbol_mapping, op_spec)
        output_only_dims = [d for d in output_dim_order if d not in input_dim_order]
        if not output_only_dims:
            # No new output dimension; add one to the iteration space with size 1.
            idx = len(sdsc_iteration_space)
            if idx < len(INPUT_DIM_LABELS):
                missing_dim_label = INPUT_DIM_LABELS[idx]
                topk_missing_dim = Symbol(missing_dim_label)
                sdsc_iteration_space[topk_missing_dim] = 1
                dim_splits[topk_missing_dim] = 1
                work_slices[topk_missing_dim] = 1
                injected["topk_missing_dim"] = topk_missing_dim
    return injected


def _scan_dim_label(op_spec: OpSpec, symbol_mapping: dict) -> Symbol:
    """SDSC label of the dim a scan op runs along, from its iteration space.

    The label comes from ``symbol_mapping``, never from the host position: the
    iteration-space order is not the host order (a 64x128 scan over dim 0 emits
    ``mb_=128, out_=64``).
    """
    name = op_spec.op_info.get("scan_dim")
    if name is None:
        raise Unsupported(f"{op_spec.op}: op_info has no scan_dim")
    for sym in op_spec.iteration_space:
        if sym.name == name:
            return symbol_mapping[sym]
    raise Unsupported(f"{op_spec.op}: scan dim {name} is not in the iteration space")


def _changes_element_arrangement(spec, is_ea_shuffle: bool) -> bool:
    """True for ops that reorder elements within a stick."""
    if is_ea_shuffle:
        return True
    if spec.op == IDENTITY_OP:
        return False
    return DtypeOpTable.is_dtype_op(spec.op) or spec.op in ("qfp8ch", "qfp8wt")


def parse_op_spec(op_spec: OpSpec) -> tuple["SDSCSpec", "dict"]:
    is_matmul = _is_matmul(op_spec.op)
    is_conv2d = _is_conv(op_spec.op)
    is_relayout = is_lx_relayout_identity(
        op_spec.op,
        op_spec.args,
        op_spec.op_info,
        completed_producer_cores=op_spec.completed_producer_cores,
    )
    is_restickify = op_spec.op == RESTICKIFY_OP
    is_ea_shuffle = op_spec.op == SHUFFLE_OP
    is_pool = _is_pool(op_spec.op)
    is_conv = _is_conv(op_spec.op)
    ndim = len(op_spec.iteration_space)
    # Detect indirect access from device_coordinates: index tensors are those
    # whose name is referenced by an IndirectAccess in another tensor's coordinates,
    # and value tensors are those that contain IndirectAccess in their coordinates.
    index_tensor_indices = {
        i for i, arg in enumerate(op_spec.args) if is_index_tensor(arg, op_spec)
    }
    has_indirect_access = bool(index_tensor_indices)

    symbol_mapping = None
    if op_spec.op == CONV2D_FWD_OP:
        # Forward conv2d (#3284) is a Reduction whose iteration space appends its
        # reduction axes (in/ki/kj) in data-dependent read-dep access order, so
        # the contraction dim and the kernel taps cannot be told apart
        # positionally.  Recover each dim's role from what the args' access
        # expressions already carry -- set membership and co-occurrence
        # (_match_labels_by_structure) -- rather than from a size snapshot.  This
        # needs no live IR ranges, drops squeezed size-1 dims for free, and has
        # no C_in-vs-tap size-collision constraint.  Falls back to the positional
        # mapping below only if the arg structure is unexpected.
        dim_labels = [label for _role, label in _CONV_ROLE_LABELS][-ndim:]
        symbol_mapping = _match_labels_by_structure(op_spec)
    elif is_pool:
        # Pool survival is read from the node's live output ranges (NCHW); the
        # lowering supplies no size snapshot.  Positional mapping (below) is
        # correct because pool is a single-input reduction with a fixed
        # iteration-space order.
        dim_labels = _align_pool_dim_labels(op_spec.node_output_ranges, ndim)
    else:
        dim_labels = _get_op_dim_labels(ndim, is_matmul, is_conv2d)
        # Depthwise conv2d (#3510): size-based label matching. Forward conv2d is
        # handled by the CONV2D_FWD_OP branch above; matmul/elementwise stay
        # positional (falls through to the None-guard below).
        if is_conv2d and op_spec.op_info and "conv_params" in op_spec.op_info:
            symbol_mapping = _build_conv2d_symbol_mapping(op_spec, dim_labels)
    # Forward conv (structural recovery) and depthwise (above) may already have
    # set symbol_mapping; everything else gets a positional mapping.
    if symbol_mapping is None:
        symbol_mapping = {
            sym: Symbol(dim_labels[i]) for i, sym in enumerate(op_spec.iteration_space)
        }
    logger.debug(
        "symbol mapping: %s",
        ", ".join(f"{k} -> {v}" for k, v in symbol_mapping.items()),
    )
    # Tile-advance symbols (see spyre_kernel.py's _get_or_mint_level_symbol) are
    # not iteration-space dimensions -- they are loop-nesting-level markers -- so
    # they have no dim label to rename to. They are a loop's own induction
    # variable (`u{n}`) or, for an op with no loop variable (span-overflow, the
    # allocator's tiling), a minted `_tile_adv_{op_name}_lvl{n}`.
    # Register each as an identity mapping instead, so compile_op_spec's
    # `symbol_mapping[s]` lookup for op_spec.tiled_symbols does not silently
    # drop them. setdefault never overwrites a real-symbol entry above, and
    # collides with none: neither form can equal a dim label or a real Inductor
    # `d{i}` symbol name.
    for level in op_spec.tiled_symbols:
        for sym in level:
            symbol_mapping.setdefault(sym, sym)
    logger.debug(
        "symbol mapping: %s",
        ", ".join(f"{k} -> {v}" for k, v in symbol_mapping.items()),
    )

    sdsc_iteration_space = {
        symbol_mapping[sym]: _concretize_for_sdsc(size)
        for sym, (size, _) in op_spec.iteration_space.items()
    }

    dim_splits = {
        symbol_mapping[dim]: value[-1] for dim, value in op_spec.iteration_space.items()
    }
    num_cores = math.prod(dim_splits.values())

    work_slices = {
        symbol_mapping[sym]: wk_slice
        for sym, (_, wk_slice) in op_spec.iteration_space.items()
    }
    scan_dim = None
    if op_spec.op in SCAN_OPS:
        scan_dim = _scan_dim_label(op_spec, symbol_mapping)
    if op_spec.core_id_to_work_slice is None:
        raise ValueError("OpSpec is missing its finalized core mapping")
    core_id_to_work_slice = {
        symbol_mapping[sym]: expression
        for sym, expression in op_spec.core_id_to_work_slice.items()
    }

    reinstated_unit_spatial: list[Symbol] = []
    # Reinstate pool output-spatial dims that the pipeline squeezed away.
    #
    # Inductor drops statically size-1 dims from ``ir_node.data.ranges`` before
    # codegen sees them, so a pool whose output is 1x1 -- which happens when
    # stride > kernel, e.g. k=4 s=6 on an 8x8 input gives H_out=W_out=1 -- loses
    # ``i`` and/or ``j`` while ``ki``/``kj`` survive (they are the kernel
    # extents).  ``_align_pool_dim_labels`` faithfully reports that, but the SDSC
    # still needs the spatial dims: ``paddingSizes_`` keys its window entries by
    # them, and each window dim is mapped through its spatial dim's
    # ``paddingSizes_`` entry, so compilation aborts with "[Error in
    # dimension-mapping] Unknown primary dimension kind found for a window
    # dimension" when it is absent.  Keep them as ``i_: 1, j_: 1`` with full
    # paddingSizes_.
    #
    # Restored in canonical POOL_DIM_LABELS order so the SDSC dim order stays
    # ``mb, i, j, out, ki, kj``; unsplit and owned at slice 0, like every other
    # injected unit dim (see the mb_sym injection below).
    if is_pool:
        for _spatial, _window in (("i", "ki"), ("j", "kj")):
            _sp, _wd = Symbol(_spatial), Symbol(_window)
            if _wd not in sdsc_iteration_space or _sp in sdsc_iteration_space:
                continue
            _rebuilt: dict = {}
            for _lbl in POOL_DIM_LABELS:
                _cand = Symbol(_lbl)
                if _cand == _sp:
                    _rebuilt[_sp] = 1
                elif _cand in sdsc_iteration_space:
                    _rebuilt[_cand] = sdsc_iteration_space[_cand]
            # Preserve any dim not covered by the canonical label list.
            for _k, _v in sdsc_iteration_space.items():
                _rebuilt.setdefault(_k, _v)
            sdsc_iteration_space = _rebuilt
            dim_splits[_sp] = 1
            work_slices[_sp] = 1
            core_id_to_work_slice[_sp] = Integer(0)
            # _create_sdsc_tensors must also add it to every pool tensor's
            # dim_order so it reaches layoutDimOrder_ (see the block there).
            reinstated_unit_spatial.append(_sp)

    # Inject implicit kernel dimensions for conv2d when kernel_size=1. This is
    # the depthwise-conv (#3510) path only: forward conv2d (#3284) sources its
    # kernel dims from the node's live ranges via the CONV2D_FWD_OP branch and
    # must not have ki/kj injected here (that would add dims it never emitted).
    _inject_implicit_conv_kernel_dims(
        _is_depthwise_conv(op_spec.op),
        op_spec,
        sdsc_iteration_space,
        dim_splits,
        work_slices,
    )

    if op_spec.is_reduction:
        if (
            not (is_matmul or is_pool or has_indirect_access)
            and not is_conv
            and not _is_topk(op_spec.op)
            and not _is_index_masking_op(op_spec.op)
        ):
            op_dim_order, op_stick_dim = _merged_reduction_dim_order(
                op_spec, symbol_mapping
            )
        else:
            op_dim_order, op_stick_dim = _get_device_dim_order(
                op_spec.args[0], symbol_mapping
            )
    else:
        op_dim_order, op_stick_dim = _get_device_dim_order(
            op_spec.args[-1], symbol_mapping
        )

    # A dtype conversion that changes the elements per stick (DL16TOFP32,
    # FP32TODL16, FP8TODL16, qfp8ch, qfp8wt) and an EA shuffle both reorder
    # elements within a stick, and require at least one outer spatial dim beyond
    # the stick; inject a virtual mb=1 row when the op's tensor has only the
    # stick dim.
    # op_dim_order is empty for a degenerate stick dim, which has no loop symbol.
    changes_stick_width = len(op_spec.args) == 2 and (
        op_spec.args[0].device_dtype.elems_per_stick()
        != op_spec.args[1].device_dtype.elems_per_stick()
    )
    stick_only = op_dim_order in ([], [op_stick_dim])
    mb_sym: Symbol | None = None
    if stick_only and (changes_stick_width or is_ea_shuffle):
        assert _changes_element_arrangement(op_spec, is_ea_shuffle), (
            f"{op_spec.op} changes the elements per stick but is not a "
            "type conversion or shuffle"
        )
        mb_sym = Symbol(INPUT_DIM_LABELS[0])
        sdsc_iteration_space = {mb_sym: 1, **sdsc_iteration_space}
        dim_splits = {mb_sym: 1, **dim_splits}
        work_slices = {mb_sym: 1, **work_slices}
        op_dim_order = [mb_sym] + op_dim_order

    # Inject missing dimensions into index tensors: P=1 (no loops) or
    # absent stick coordinate (size-1 logical dim).
    def _inject_index_dim(sym: Symbol, prepend: bool = False) -> None:
        """Register injected dimension into iteration space and dim_order."""
        sdsc_iteration_space[sym] = 1
        dim_splits[sym] = 1
        work_slices[sym] = 1
        nonlocal op_dim_order
        if prepend:
            op_dim_order = [sym] + op_dim_order
        elif sym not in op_dim_order:
            op_dim_order = op_dim_order + [sym]

    if has_indirect_access and mb_sym is None:
        for idx in index_tensor_indices:
            idx_arg = op_spec.args[idx]
            idx_dim_order, _ = _get_device_dim_order(idx_arg, symbol_mapping)
            if not idx_dim_order:
                # P=1: all-constant coords, no loop variable.
                mb_sym = _first_free_dim_label(op_dim_order)
                _inject_index_dim(mb_sym, prepend=True)
                logger.debug(
                    "P=1 gather detected (index tensor %d): injecting virtual %s=1",
                    idx,
                    mb_sym.name,
                )
                break

    # Absent stick coordinate: batch dim present but stick collapsed to 0.
    index_stick_syms: dict[int, Symbol] = {}
    if has_indirect_access:
        for idx in index_tensor_indices:
            idx_arg = op_spec.args[idx]
            idx_dim_order, idx_stick_dim = _get_device_dim_order(
                idx_arg, symbol_mapping
            )
            if idx_dim_order and idx_stick_dim is None:
                stick_sym = _first_free_dim_label([*op_dim_order, *idx_dim_order])
                _inject_index_dim(stick_sym, prepend=False)
                index_stick_syms[idx] = stick_sym
                logger.debug(
                    "Index tensor %d: stick coordinate absent; injecting %s",
                    idx,
                    stick_sym.name,
                )

    indirect_stick_sym: Symbol | None = None
    # Set below whenever op_stick_dim is None (pool/conv/generic fallback), but
    # only ever consumed for topk (see _topk_injected_dims) -- other ops recompute
    # their own per-arg fallback independently in _create_sdsc_tensors's Step 3.
    op_stick_fallback_sym: Symbol | None = None
    if op_stick_dim is None:
        if is_pool or _is_depthwise_conv(op_spec.op):
            # Pool/depthwise-conv op where C fits in one stick (e.g. C=1): the
            # "out" (channel) dimension was dropped from the iteration space
            # because its size is 1, but the SDSC still needs it.  Take the
            # channel count from the node's live NCHW output ranges (position 1)
            # rather than the physical device layout, which rounds channel up to
            # a full stick and so cannot recover C when C < elems_per_stick.
            # The channel is the op's "out" dim, so it takes that label rather
            # than a free one.  Forward conv2d (#3284) is not diverted here:
            # its C_in stick-alignment gate guarantees a real stick dim, so it
            # takes the else-branch below.
            stick_sym = Symbol("out")
            # _align_pool_dim_labels / _align_conv2d_dim_labels already rejected a
            # None here; restate the invariant so the index is well-typed.
            assert op_spec.node_output_ranges is not None
            if _is_depthwise_conv(op_spec.op):
                # Front-insert for conv2d, append for pool.  ``_create_sdsc_tensors``
                # step 3 takes the stick as the FIRST iteration-space dim missing
                # from ``op_dim_order``.  Both ops have ki/kj in the iteration
                # space, but they differ in the reference arg (args[0], the input):
                #   pool  op_dim_order = [kj, j, ki, i]  -- window dims present
                #   conv  op_dim_order = [j, i]          -- window dims absent
                # So pool skips ki/kj and reaches "out" wherever it sits, while for
                # conv an appended "out" loses to ki -- whose cardinality is the
                # kernel extent (e.g. 3), and the scheduler then aborts with
                # "[distributeElemArrToTemporalLoops] Not enough elements to
                # distribute ... requires 64 elements".  Front-inserting makes the
                # channel dim the first candidate, so the input and the weight both
                # get a full-width channel stick.
                sdsc_iteration_space = {
                    stick_sym: int(op_spec.node_output_ranges[1]),
                    **sdsc_iteration_space,
                }
            else:
                sdsc_iteration_space[stick_sym] = int(op_spec.node_output_ranges[1])
        else:
            stick_sym = _first_free_dim_label(sdsc_iteration_space)
            if has_indirect_access:
                # For indirect-access ops (scatter/gather) with a sub-stick last
                # dim (op_stick_dim is None because the 1-element logical dim was
                # squeezed out of the iteration space), args[0] is the KERNEL_IDX
                # (int32, 32 elems/stick) — not the fp16 value tensor (64
                # elems/stick).  Using the wrong stick size produces an incorrect
                # stick dimension in N_ (e.g. "y:32" instead of "y:64").
                # Find the value tensor arg (the one with IndirectAccess coords).
                val_arg = next(
                    (
                        op_spec.args[j]
                        for j in range(len(op_spec.args))
                        if j not in index_tensor_indices
                        and is_indirect_value_tensor(op_spec.args[j])
                    ),
                    None,
                )
                if val_arg is None:
                    raise ValueError(
                        f"{op_spec.op}: sub-stick indirect access has no value "
                        "tensor to take the stick extent from"
                    )
                # The stick extent applies to gathers as well as scatters.
                sdsc_iteration_space[stick_sym] = val_arg.device_dtype.elems_per_stick()
                # Remember which sym is the stick so _create_sdsc_tensors step 3
                # can use it for value/destination tensors instead of mistakenly
                # picking the first outer loop dim (e.g. mb=T) as the stick.
                # Only for scatter (args[-1] has IndirectAccess) — not for gather
                # (args[-1] is a fresh output without IndirectAccess).
                if is_indirect_value_tensor(op_spec.args[-1]):
                    indirect_stick_sym = stick_sym
            else:
                # A degenerate dim has logical size 1; _get_padded_iteration_space
                # later pads it up to a full stick, per arg by that arg's own width.
                sdsc_iteration_space[stick_sym] = 1
        work_slices[stick_sym] = 1
        dim_splits[stick_sym] = 1
        op_stick_fallback_sym = stick_sym

    matmul_k_padding: dict = {}
    if is_matmul:
        matmul_k_padding = _extend_matmul_k_to_padded(
            op_spec, sdsc_iteration_space, symbol_mapping
        )
    elif is_restickify:
        _extend_restickify_to_padded(op_spec, sdsc_iteration_space, symbol_mapping)

    injected_dims = {"mb_sym": mb_sym} if mb_sym else {}
    if reinstated_unit_spatial:
        injected_dims["unit_spatial_dims"] = reinstated_unit_spatial
    if is_pool:
        # Which spatial dims will carry a paddingSizes_ window entry.  Mirrors the
        # axis filter in _avgpool_sdsc_fields (an axis is described only when its
        # window dim survives); that runs after tensor creation, so the condition
        # is restated rather than shared.  Consumed by _create_sdsc_tensors to
        # suppress the double-counted backGap on those dims.
        injected_dims["pool_window_spatial_dims"] = [
            spatial
            for spatial, window in (("i", "ki"), ("j", "kj"))
            if Symbol(window) in sdsc_iteration_space
            and Symbol(spatial) in sdsc_iteration_space
        ]
    if index_stick_syms:
        injected_dims["index_stick_syms"] = index_stick_syms
    # For sub-stick indirect scatter/gather (op_stick_dim is None, has_indirect_access),
    # the stick sym (e.g. "y") was added to sdsc_iteration_space above but is absent from
    # every value/destination tensor's layoutDimOrder_ unless _create_sdsc_tensors step 3
    # is told which sym IS the stick.  Pass it explicitly so step 3 can use it instead of
    # picking the first outer iteration dim (which is wrong).
    if indirect_stick_sym is not None:
        injected_dims["indirect_stick_sym"] = indirect_stick_sym
    if _is_topk(op_spec.op):
        injected_dims.update(
            _topk_injected_dims(
                op_spec,
                op_stick_fallback_sym,
                symbol_mapping,
                sdsc_iteration_space,
                dim_splits,
                work_slices,
            )
        )
    elif _is_index_masking_op(op_spec.op) and op_stick_fallback_sym is not None:
        # keep/mask_by_index share the same fallback-stick need as topk: when the
        # op has no real stick dim, _create_sdsc_tensors Step 3 would pick an
        # independent fallback symbol per arg (values vs. output), causing
        # mismatched stick variables and a dbo-opt DtException.  Inject the
        # op-level symbol so both args share one fallback stick.
        # Unlike topk, keep/mask_by_index need no topk_missing_dim.
        injected_dims["topk_stick_fallback_sym"] = op_stick_fallback_sym

    # For matmul N=1: inject N dimension into iteration space so y and output have it.
    if is_matmul:
        y_arg = op_spec.args[1]
        out_arg = op_spec.args[-1]
        y_stick_coord = (
            y_arg.device_coordinates[-1] if len(y_arg.device_coordinates) > 0 else None
        )
        out_stick_coord = (
            out_arg.device_coordinates[-1]
            if len(out_arg.device_coordinates) > 0
            else None
        )
        if y_stick_coord == 0 and out_stick_coord == 0:
            idx = len(sdsc_iteration_space)
            if idx < len(INPUT_DIM_LABELS):
                n_dim_label = INPUT_DIM_LABELS[idx]
                n_dim = Symbol(n_dim_label)
                sdsc_iteration_space[n_dim] = 1
                dim_splits[n_dim] = 1
                work_slices[n_dim] = 1
                injected_dims["matmul_n_dim"] = n_dim

    args, layouts, missing_dim = _create_sdsc_tensors(
        op_spec,
        symbol_mapping,
        sdsc_iteration_space,
        op_dim_order,
        op_stick_dim,
        injected_dims=injected_dims,
    )
    if missing_dim is not None:
        # A dimension was added to the iteration space, update splits and work slices
        dim_splits[missing_dim] = 1
        work_slices[missing_dim] = 1

    # In case of same type conversion (identity op) user gets compile time error & avoid
    # changing the padding logic here to fix errors with torch.split() for 3d shapes.
    is_dtype_op = DtypeOpTable.is_dtype_op(op_spec.op) and op_spec.op != IDENTITY_OP
    if is_matmul or is_conv or is_dtype_op:
        # Two-input reductions pad every arg so the activation (INPUT), weight
        # (KERNEL) and output stick dims are each rounded to the stick boundary.
        pad_args, pad_sdsc_args, dim_order = (
            list(op_spec.args),
            args,
            [arg.dim_order for arg in args],
        )
    elif op_spec.is_reduction:
        pad_args, pad_sdsc_args, dim_order = (
            [op_spec.args[0]],
            [args[0]],
            [args[0].dim_order],
        )
    elif is_restickify or is_ea_shuffle:
        # Pad iteration space using all args so both the old stick (input) and
        # new stick (output) are rounded up to the nearest stick boundary.
        # SHUFFLE_OP (element-arrangement shuffle) also has potentially
        # different arrangements on input and output and needs both padded.
        pad_args, pad_sdsc_args, dim_order = (
            list(op_spec.args),
            args,
            [arg.dim_order for arg in args],
        )
    else:
        pad_args, pad_sdsc_args, dim_order = (
            [op_spec.args[-1]],
            [args[-1]],
            [args[-1].dim_order],
        )
    padding = _get_padded_iteration_space(
        pad_args, pad_sdsc_args, sdsc_iteration_space, layouts, dim_order
    )
    # K was rounded up before _get_padded_iteration_space ran, so it reports
    # no padding for K; restore it so the coordinate mask can cover K.
    for dim, amount in matmul_k_padding.items():
        padding[dim] = padding.get(dim, 0) + amount

    # For restickify, update backGaps based on the padded iteration space,
    # since non-stick dimensions may now have it_dim_size > dev_dim_size.
    if is_restickify:
        for sdsc_arg, op_spec_arg in zip(args, op_spec.args):
            layout = layouts[sdsc_arg.layout]
            stick_dim = layout["stick_dim_order"]
            for coord_idx, coord in enumerate(op_spec_arg.device_coordinates):
                mapped_coord = coord.xreplace(symbol_mapping)
                dim_sym = next(
                    (
                        s
                        for s in symbol_mapping.values()
                        if s in mapped_coord.free_symbols
                    ),
                    None,
                )
                if dim_sym is None or dim_sym in stick_dim:
                    continue
                padded_it_size = sdsc_iteration_space[dim_sym]
                dev_dim_size = op_spec_arg.device_size[coord_idx]
                # The earlier negative gap describes an overlapping read, not
                # restickify padding. Preserve it when the padded space is
                # revisited here, or outer strides become inflated again.
                if (
                    dev_dim_size < padded_it_size
                    and sdsc_arg.backGap.get(dim_sym, 0) >= 0
                ):
                    sdsc_arg.backGap[dim_sym] = padded_it_size - dev_dim_size
        for dim in padding:
            if dim_splits[dim] != 1:
                raise ValueError(
                    f"restickify padding dimension {dim} must be unsplit before codegen"
                )

    conv_params = (
        dict(op_spec.op_info.get("conv_params", {})) if op_spec.op_info else {}
    )
    # Pool geometry lives under pool_params (like conv_params); "constants"
    # carries only the SDSC-level op constants, as for every other op.
    pool_params_out: dict = (
        dict(op_spec.op_info.get("pool_params", {}))
        if is_pool and op_spec.op_info
        else {}
    )
    constants = dict(op_spec.op_info.get("constants", {})) if op_spec.op_info else {}
    coordinate_masking = _get_coordinate_mask(
        sdsc_iteration_space,
        args[-1],
        padding,
        op_spec.op,
        args[:-1],
    )
    masking_const_id = -1
    if coordinate_masking:
        # Constant ids follow insertion order, so capture the index here rather
        # than assuming 0 -- ops with their own constants shift it (see #4390).
        masking_const_id = len(constants)
        constants["samv-maskvalue"] = _get_mask_value(op_spec.op, args[0].data_format)

    # Forward conv2d (#3284), like matmul, counts only the non-output args as
    # inputs. Depthwise conv2d (#3510) is a reduction that feeds its output
    # tensor back as an accumulator input, so it must fall through to the
    # reduction branch (len(args)); using `is_conv` here would wrongly drop that
    # third labeled input for depthwise.
    num_inputs = (
        len(args[:-1])
        if is_matmul or op_spec.op == CONV2D_FWD_OP or not op_spec.is_reduction
        else len(args)
    )

    if _is_topk(op_spec.op) or op_spec.op in COUNT_NON_ZERO_OPS:
        # topk and the count ops have exactly 1 input tensor and 1 output tensor
        num_inputs = 1

    if _is_index_masking_op(op_spec.op):
        # keep/mask_by_index have exactly 2 input tensors (values, indices)
        num_inputs = 2

    if is_pool:
        num_inputs = 1  # avgpool has exactly 1 input tensor and 1 output tensor
        # The pool hardware accumulates the full kernel window on each core.
        # Splitting ki/kj across cores produces partial sums, giving wrong results.
        for _k_sym in (Symbol("ki"), Symbol("kj")):
            if dim_splits.get(_k_sym, 1) != 1:
                raise ValueError(
                    f"pool kernel dimension {_k_sym} must be unsplit before codegen"
                )

    if is_conv:
        # Both conv paths accumulate the full kernel window per core; splitting
        # ki/kj gives partial sums (same constraint as pool). The in-channel
        # reduction MAY be core-split (matmul K via psum), so it is left to the
        # default work division.
        for _k_sym in (Symbol("ki"), Symbol("kj")):
            if dim_splits.get(_k_sym, 1) != 1:
                raise ValueError(
                    f"convolution kernel dimension {_k_sym} must be unsplit before codegen"
                )

        if _spyre_config.disable_conv2d_spatial_split:
            # Strided convs cannot split the output spatial dims (i/j): a strided
            # window's per-core output coordinates do not map to a contiguous
            # input span, so a spatial split shuffles the result. That constraint
            # is enforced during the work-split pass -- conv_spatial_blocked_vars
            # in work_division_constraints.py, for both the forward (#3284) and
            # depthwise (#3510) paths -- so it is NOT overridden here. Span
            # reduction outranks the flag: if the hardware span limit forced a
            # spatial split, work division kept it -- warn if so.
            _sI = _try_static_int(
                conv_params.get("stride_i", conv_params.get("stride_h", 1))
            )
            _sJ = _try_static_int(
                conv_params.get("stride_j", conv_params.get("stride_w", 1))
            )
            if (_sI or 1) > 1 or (_sJ or 1) > 1:
                for _spatial_sym in (Symbol("i"), Symbol("j")):
                    if dim_splits.get(_spatial_sym, 1) > 1:
                        logger.warning(
                            f"strided conv2d {op_spec.op}: spatial dim "
                            f"{_spatial_sym} is split {dim_splits[_spatial_sym]} "
                            f"ways; expected work division to block it unless the "
                            f"memory-span limit required the split."
                        )
    # quantscalepertokenfp8 requires only input tensor (not output) to match DDL template
    if op_spec.op == QUANTSCALEPERTOKENFP8_OP:
        num_inputs = 1

    # Pool-specific SDSC field values (#3510).  Empty for non-pool ops.
    pool_sdsc_fields = (
        _avgpool_sdsc_fields(sdsc_iteration_space, pool_params_out, work_slices)
        if is_pool
        else {}
    )
    # Forward-conv2d windowed SDSC fields (#3284): the windowed-input half is the
    # same sliding-window pattern as pool (dilation==1 guaranteed by the
    # direct-lowering gate), so it reuses the avgpool builder.  Depthwise conv2d
    # uses _conv2d_sdsc_fields (below) instead, so this stays empty for it and
    # the two field dicts never both populate the same keys.
    if op_spec.op == CONV2D_FWD_OP and op_spec.op_info:
        window_sdsc_fields = _avgpool_sdsc_fields(
            sdsc_iteration_space,
            op_spec.op_info.get("conv_params", {}),
        )
    else:
        window_sdsc_fields = {}

    # Unit dimensions may be injected while translating the completed OpSpec
    # into backend labels. They are unsplit and therefore owned at slice zero.
    # Every non-unit dimension must already have a final assignment.
    mapping_dims = tuple(sdsc_iteration_space)
    if is_relayout:
        destination_division = args[-1].work_division
        assert destination_division is not None, "relayout lost its destination"
        destination_cores = destination_division.physical_core_count
        num_cores = max(
            num_cores,
            *(arg.work_division.num_cores or 1 for arg in args if arg.work_division),
        )
        if num_cores > destination_cores:
            # Extend the destination frame over source-only scheduling cores.
            # Its period is the physical destination domain, not its slice count:
            # several destination cores can hold the same slice.
            core_id_to_work_slice = {
                dim: owner.xreplace(
                    {Symbol("core_id"): Mod(Symbol("core_id"), destination_cores)}
                )
                for dim, owner in core_id_to_work_slice.items()
            }
    for dim in mapping_dims:
        if dim not in core_id_to_work_slice:
            if int(dim_splits[dim]) != 1:
                raise ValueError(f"final core mapping is missing split dimension {dim}")
            core_id_to_work_slice[dim] = Integer(0)
    _finalize_tensor_work_divisions(
        args,
        mapping_dims,
        work_slices,
        core_id_to_work_slice,
        num_cores,
        is_relayout,
        op_spec.completed_producer_cores,
    )
    # Collect index tensor indices for indirect access
    indirect_access_indices = [
        i for i, arg in enumerate(op_spec.args) if is_index_tensor(arg, op_spec)
    ]

    # Depthwise-conv2d-specific SDSC fields (#3510): top-level and per-core
    # padding sizes.  Gated to depthwise only -- forward conv2d uses
    # window_sdsc_fields instead, so the two never populate overlapping keys.
    conv2d_sdsc_fields = (
        _conv2d_sdsc_fields(sdsc_iteration_space, conv_params, work_slices)
        if _is_depthwise_conv(op_spec.op) and conv_params
        else {}
    )

    # Indirect operations place the index tensor first.
    value_arg_index = 1 if indirect_access_indices else 0
    opfunc = (
        "shuffle"
        if is_relayout or is_ea_shuffle
        else _get_op_func(
            op_spec.op,
            op_spec.is_reduction,
            args[-1].scales,
        )
    )

    return (
        SDSCSpec(
            opfunc=opfunc,
            # Forward conv2d (#3284) is a native "pt" (processing-tile) op like
            # matmul; depthwise conv2d (#3510) runs on the "sfp" unit. `is_conv`
            # matches both, so dispatch forward explicitly and leave depthwise
            # (and every non-matmul op) on "sfp".
            execution_unit="pt"
            if (is_matmul or op_spec.op == CONV2D_FWD_OP)
            else "sfp",
            data_format=_get_sdsc_spec_data_format(
                opfunc,
                args[value_arg_index].data_format,
            ),
            num_inputs=num_inputs,
            iteration_space=sdsc_iteration_space,
            num_cores=num_cores,
            work_slices=work_slices,
            core_id_to_work_slice=core_id_to_work_slice,
            padding=padding,
            layouts=layouts,
            args=args,
            constants=constants,
            masking_const_id=masking_const_id,
            conv_params=conv_params,
            coordinate_masking=coordinate_masking,
            indirect_access_indices=indirect_access_indices,
            completed_producer_cores=op_spec.completed_producer_cores,
            scan_dim=scan_dim,
            debug_handle=op_spec.debug_handle,
            # At most one of these is non-empty for a given op (pool / depthwise
            # / forward-conv are mutually exclusive), so the keys never collide.
            **pool_sdsc_fields,
            **conv2d_sdsc_fields,
            **window_sdsc_fields,
        ),
        symbol_mapping,
    )


def compile_op_spec(
    idx: int,
    op_spec: OpSpec,
    symbols: list[int],
    symbol_id_offset: int = 0,
) -> tuple[Any, list[int], list[list[dict]], list[SymbolKind]]:
    sdsc_spec, symbol_mapping = parse_op_spec(op_spec)
    logger.debug("%s", sdsc_spec)
    # Translate tiled_symbols from OpSpec's per-level inductor symbols (innermost-
    # first) to the renamed SDSC symbols via the same mapping used to build
    # sdsc_spec.  generate_sdsc expects outermost-first, so reverse.
    tiled_symbols_per_level = [
        [symbol_mapping[s] for s in level if s in symbol_mapping]
        for level in reversed(op_spec.tiled_symbols)
    ]
    result = generate_sdsc(
        idx,
        sdsc_spec,
        symbols,
        symbol_id_offset,
        tiled_symbols=tiled_symbols_per_level,
    )
    return result
