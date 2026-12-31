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

import torch

from torch_spyre._C import DataFormats, ElementArrangement

BATCH_MATMUL_OP = "batchmatmul"
IDENTITY_OP = "identity"
SHUFFLE_OP = "shuffle"
RESTICKIFY_OP = "ReStickifyOpHBM"

# The card's physical figures.
SPYRE_LX_BYTES = 2 << 20  # per core
SPYRE_LX_ALLOCATION_GRANULARITY_BYTES = 128
SPYRE_STICK_BYTES = 128  # for every DataFormats

# Relative restickify cost per device byte, by device dtype. The restickify cost
# is (device size in bytes) x this weight. 32-bit formats take 2 passes per stick,
# so they are 2x slower than fp16 for the same number of bytes (and therefore 4x
# per element, since they also have 2x the bytes). Single source of truth for the
# supported dtypes below.
RESTICKIFY_DEVICE_DTYPE_COST_WEIGHT = {
    DataFormats.SEN169_FP16: 1,
    DataFormats.IEEE_FP32: 2,
    DataFormats.IEEE_INT32: 2,
    DataFormats.SENUINT32: 2,
}
RESTICKIFY_SUPPORTED_DEVICE_DTYPES = frozenset(RESTICKIFY_DEVICE_DTYPE_COST_WEIGHT)
DEPTHWISE_CONV2D_OP = "depthwiseconv2dnative"
BATCH_MATMUL_FP8_OP = "batchmatmulfp8"
KEEP_BY_INDEX_OP = "keepbyindex"
MASK_BY_INDEX_OP = "maskbyindex"
# keep_by_index / mask_by_index share layout, work-division and codegen rules.
INDEX_MASKING_OPS = frozenset({KEEP_BY_INDEX_OP, MASK_BY_INDEX_OP})
MATMUL_REDUCTION_OPS = frozenset({BATCH_MATMUL_OP, BATCH_MATMUL_FP8_OP})

# Reduction ops that cannot reduce along the stick dimension.
# Native prod reduction is not currently available in the backend.
# See backend issue #4409.
REDUCTIONS_NON_STICK_DIM_ONLY = {
    "prod",
    "count_non_zero_round_up",
    "count_non_zero_div_ceil",
}

# Type casting operators from deeptools
DL16TOFP32_OP = "dl16tofp32"
FP32TODL16_OP = "fp32todl16"
FP8TODL16_OP = "fp8todl16"
QFP8CH_OP = "qfp8ch"
FP32TOINT32_OP = "fp32toint32"
INT32TOFP32_OP = "int32tofp32"

DEVICE_NAME = "spyre"

# The staggered EAs produced by the bidirectional fp16<->fp32 on-device
# conversions, whose device coordinates are non-sequential and (unlike QFP8CH)
# can be restored by the reverse conversion. propagate_layouts uses this set for
# two things: (1) deciding a dtype conversion must PRESERVE the input device
# layout (rescale in place) rather than reconstruct a dense one, and (2) picking
# the output EA / gating the broadcast handling in a multi-arg pointwise.
#
# NOTE: this is deliberately narrower than "all non-STANDARD EAs". is_ea_compatible
# does NOT use this set — it treats any single non-STANDARD EA (except EXX2) as
# broadcastable. QFP8CH is intentionally excluded here because membership also
# forces the convert-preserve path, and the fp8->fp16 convert after qfp8ch
# rebuilds a dense layout instead.
STAGGERED_EAS = frozenset(
    {
        ElementArrangement.DL16_TO_FP32,
        ElementArrangement.FP32_TO_DL16,
    }
)


def is_ea_compatible(eas) -> bool:
    """Return True if the given ElementArrangements can co-exist on one multi-arg
    pointwise op.

    Compatible when either:
      1. Every operand shares a single EA (any EA, including all-STANDARD), or
      2. The broadcast pattern: exactly one distinct *non-STANDARD* EA is present
         (on one or more operands) and every remaining operand is STANDARD. The
         STANDARD operands broadcast against the non-STANDARD ("staggered")
         element ordering, so a single such ordering is fine but two different
         ones are not.

    EXX2 is excluded from the broadcast pattern: it is a reduction mode (two
    values per stick), not a broadcastable ordering. It is only valid when *all*
    operands share it (case 1); layernorm ops carrying EXX2 are handled by a
    separate skip in ``validate_ops``.

    This predicate governs EA-*set* membership only. The additional device-layout
    constraint that STANDARD operands in the mixed case must broadcast at the
    stick dim (stick size 1) is enforced separately in
    ``_multi_arg_pointwise_layouts`` where the concrete layouts are available.

    Args:
        eas: An iterable of ElementArrangement values (duplicates allowed).
    """
    unique = set(eas)

    # Case 1: every operand shares a single EA (covers all-STANDARD too).
    if len(unique) <= 1:
        return True

    # Case 2: mixed EAs are only the broadcast pattern — exactly one distinct
    # non-STANDARD EA (and it must not be EXX2), with the rest STANDARD.
    #
    # NOTE: this accepts QFP8CH + STANDARD, but no current graph produces that
    # combination — QFP8CH tensors are consumed by an fp8 matmul or the fp8->fp16
    # convert, never a multi-arg pointwise. So QFP8CH is intentionally kept OUT of
    # STAGGERED_EAS (which doubles as the "convert must preserve the device
    # layout" gate; adding QFP8CH there would send the fp8->fp16 convert down
    # the preserve path). If QFP8CH broadcast ever becomes real, split those two
    # uses rather than widening STAGGERED_EAS.
    non_standard = unique - {ElementArrangement.STANDARD}
    return len(non_standard) == 1 and ElementArrangement.EXX2 not in non_standard


# Marker on a ComputedBuffer that should be considered for copy-back removal.
# ``aten.copy_`` lowering sets this on the explicit copy-back mutation op; layout
# propagation later proves feasibility and either removes the copy or leaves it
# intact.
COPY_BACK_CANDIDATE_ATTR = "_spyre_copy_back_candidate"

# Marker on a ComputedBuffer whose layout was retargeted so that the producer
# writes a graph input directly. Downstream passes use this to distinguish a
# compute mutation op from a pure-copy mutation op.
ELIDED_COPY_BACK_ATTR = "_spyre_writes_copy_back_target"

# Set on the relayout copy enforce_indirect_access_layout inserts ahead of a
# gather. The copy touches the whole value tensor, so for a large table it is
# the copy, not the gather, whose per-core span overflows.
INDIRECT_RELAYOUT_ATTR = "_spyre_indirect_access_relayout"

SEGMENT_OFFSETS = [
    0x0,
    0x400000000,
    0x800000000,
    0xC00000000,
    0x1000000000,
    0x1400000000,
    0x1800000000,
]

INTERMEDIATES_SEGMENT = 0x0
SEGMENT_SIZE = 0x400000000

# The intermediates pool must leave headroom below the full segment size --
# 2 GiB is reserved for other segment-7 consumers (e.g. kernel-address/dim
# symbol bookkeeping), so the pool itself may never grow to claim the whole
# segment.
MAX_POOL_SIZE_BYTES = SEGMENT_SIZE - 2 * 1024**3

SPYRE_FP32_OPS = [
    "add",
    "sub",
    "mul",
    "where3",
    "realdiv",
    "relufwd",
    "reciprocal",
    "mean",
    "sum",
    "max",
    "min",
    "layernormscale",
    "abs",
    "neg",
    "exp",
    "sigmoid",
    "silu",
    "exx2",
    "layernormnorm",
    "identity",
    "sqrt",
    "rsqrt",
    "topkvalue",
    "topkindex",
    "non_zero_pos_to_idx",
    "floor",
    "to_dtype",
    "maximum",
    "minimum",
    "clip",
    "greaterthan",
    "greaterequal",
    "lesserthan",
    "lesserequal",
    "equal",
    "notequal",
    "prod",
    "keepbyindex",
    "maskbyindex",
    "log",
    "count_non_zero_round_up",
    "count_non_zero_div_ceil",
    "log1p",
]

# Native integer op names.  SpyreOpFuncs.add/mul emit these names directly when
# their operands are IEEE_INT32 tensors.  Every check that needs to recognise a
# native int32 op uses this set as its single source of truth.
ADDI32TOI32_OP = "addi32toi32"
MULI32TOI32_OP = "muli32toi32"
SPYRE_INT32_OPS: frozenset[str] = frozenset({ADDI32TOI32_OP, MULI32TOI32_OP})
# The device RNG's ops (torch_spyre/ops/_stateless_rng.py). Its 16-bit add is the back
# end's "add" on int16 data; only an op carrying INT16_WORDS_KEY in its op_info may
# use it, so aten ops on int16 tensors stay unsupported.
ROTLXORI16_OP = "rotlxori16"
I16_LOW24_TO_FP32_OP = "i16_low24_to_fp32"
I16_TOP3_TO_FP32_OP = "i16_top3_to_fp32"
INT16_WORDS_KEY = "int16_words"
SPYRE_INT16_OPS: frozenset[str] = frozenset({ROTLXORI16_OP})
# Ops reading int32 elements (two 16-bit cipher words each) and writing fp32.
SPYRE_I16_TO_FP32_OPS: frozenset[str] = frozenset(
    {I16_LOW24_TO_FP32_OP, I16_TOP3_TO_FP32_OP}
)
# The bitwise ops, constant shifts included, work on the bits of each 32-bit lane.
# The operands they take are checked in spyre_kernel._require_bitwise_operands.
SPYRE_BITWISE_OPS: frozenset[str] = frozenset(
    {
        "bitwiseand",
        "bitwiseor",
        "bitwisexor",
        "bitwisenot",
        "bitwiseleftshift",
        "bitwiserightshift",
    }
)
SPYRE_SHIFT_OPS: frozenset[str] = frozenset({"bitwiseleftshift", "bitwiserightshift"})
# Dtypes a same-width view(dtype) may join. The device holds each at PyTorch's
# element size, so the view reads the device's bytes unchanged. For float32 and
# int32 these are PyTorch's bits. float16 is held as DLFloat16, so a view of
# float16 data sees DLFloat16 bit patterns, not the IEEE fp16 bits a view on
# the CPU sees; int16 is here for code that works on the device's own words,
# such as the RNG reading int32 words as int16. int64 (kept in 32 bits), bool
# (DLFloat16 0.0/1.0) and uint8 (32 bits) are not held at PyTorch's element
# size, and bfloat16 (held as DLFloat16) is left out.
SPYRE_RAW_BITS_DTYPES: frozenset = frozenset(
    {torch.float32, torch.int32, torch.float16, torch.int16}
)
# The device format a same-width view reads each of SPYRE_RAW_BITS_DTYPES as.
RAW_BITS_FORMATS: dict[torch.dtype, DataFormats] = {
    torch.float32: DataFormats.IEEE_FP32,
    torch.int32: DataFormats.IEEE_INT32,
    torch.float16: DataFormats.SEN169_FP16,
    torch.int16: DataFormats.SENINT16,
}


def check_bit_view(src: torch.dtype, dst: torch.dtype) -> None:
    """Refuse a view(dtype) outside SPYRE_RAW_BITS_DTYPES.

    The view reads the device's bytes: PyTorch's bits for float32 and int32, and
    DLFloat16 bit patterns for float16 data.
    """
    if src == dst:
        return
    if src not in SPYRE_RAW_BITS_DTYPES or dst not in SPYRE_RAW_BITS_DTYPES:
        # TODO: views of int8 may be sound (one byte on both sides) once checked.
        from .errors import Unsupported

        raise Unsupported(
            f"view of a {src} tensor as {dst}: a same-width view is supported "
            "only between float32, int32, float16 and int16"
        )


# DLFloat16's largest finite value (0x7FFE); 0x7FFF is NaN-Infinity.
DLFLOAT16_MAX = (1.0 + 510.0 / 512.0) * float(2**32)

# FP8 E4M3 numeric limits
FP8_E4M3FN_INFO = torch.finfo(torch.float8_e4m3fn)
FP8_E4M3FN_MAX = float(FP8_E4M3FN_INFO.max)
FP8_E4M3FN_MIN = float(FP8_E4M3FN_INFO.min)

# clipMin for quantscalepertokenfp8: lower clamp bound for the computed scale.
# Passed as a float; encode_constant will encode it to SEN169_FP16 (== 4096 / 0x1000).
QUANTSCALEPERTOKENFP8_CLIP_MIN = 1.1920928955078125e-07

# clipMax for quantscalepertokenfp8: upper clamp bound for the computed scale.
# float32 max saturates to SEN169_FP16's maximum finite value (32255 / 0x7DFF).
# Passed as a float; encode_constant will encode it via the normal path.
QUANTSCALEPERTOKENFP8_CLIP_MAX = float(torch.finfo(torch.float32).max)


# Operation name for per-token FP8 quantization scale computation
# NOTE: quantscalepertokenfp8 is NOT in SPYRE_FP8_OPS because it takes FP16 input
# and produces FP16 scales (not FP8 data). SPYRE_FP8_OPS contains only ops that
# produce or consume FP8 tensors.
QUANTSCALEPERTOKENFP8_OP = "quantscalepertokenfp8"

# Operations that directly handle FP8 dtypes (SEN143_FP8)
SPYRE_FP8_OPS = {
    "qfp8ch",  # Channel-wise FP8 quantization (output: FP8)
    "fp8todl16",  # FP8 to FP16 conversion (input: FP8)
    "batchmatmulfp8",  # FP8 bmm (inputs: FP8)
    "qfp8wt",  # FP8 quantization (output: FP8)
}

# Ops whose QFP8WT-arranged weight/output tensor requires a 2D stick [2, 64].
# Used in compute_ops._layout_info_for_tensor to restore 2D-stick metadata
# that was erased by device-size flattening when an op is compiled individually.
# Other ops (e.g. identity copies and index_copy_ scatters) are not gated here:
# superdsc selects the 2D stick from the tensor's element arrangement alone, so
# their metadata is never flattened away.
FP8_2D_STICK_OPS = ("batchmatmulfp8", "qfp8wt")

TOPK_OPS = {"topkvalue", "topkindex"}
_MAX_K_PER_CORE = 4
TOPK_MAX_K_PER_CORE = _MAX_K_PER_CORE
# Largest k topkvalue/topkindex accept.
TOPK_MAX_K = 128
# topkindex counts in the input dtype, so we limit input size based on dtype integer precision
FP16_TOPK_MAX_DIM = 1024
BF16_TOPK_MAX_DIM = 256

NON_ZERO_POS_TO_IDX_OP = "non_zero_pos_to_idx"
SCAN_OPS = frozenset({NON_ZERO_POS_TO_IDX_OP})
# The counter is held in the input dtype. A float16 tensor lives on the device in
# DL16, whose 10-bit significand holds integers exactly only up to 2**10 (the
# same limit as FP16_TOPK_MAX_DIM, #5847); float32 is exact up to 2**24.
NON_ZERO_POS_TO_IDX_MAX_LEN = 1024
NON_ZERO_POS_TO_IDX_MAX_LEN_FP32 = 2**24

# count_non_zero_{round_up,div_ceil}: count the non-zeros along the reduction
# dim, then round the count up to a multiple of `roundup` or divide it by
# `divisor` and round up. The output keeps the reduced dim with size 1.
COUNT_NON_ZERO_ROUND_UP_OP = "count_non_zero_round_up"
COUNT_NON_ZERO_DIV_CEIL_OP = "count_non_zero_div_ceil"
COUNT_NON_ZERO_OPS = frozenset({COUNT_NON_ZERO_ROUND_UP_OP, COUNT_NON_ZERO_DIV_CEIL_OP})
# In fp16 at most this many elements can be reduced (the count must stay exact),
# and `roundup` / `divisor` can be at most FP16_COUNT_NON_ZERO_MAX_CONSTANT.
FP16_COUNT_NON_ZERO_MAX_REDUCED = 1023
FP16_COUNT_NON_ZERO_MAX_CONSTANT = 1024

LAYOUT_LABELS = ["OUTPUT", "KERNEL", "INPUT", "KERNEL_IDX"]
MATMUL_LAYOUT_LABELS = ["INPUT", "KERNEL", "OUTPUT", "KERNEL_IDX"]
CONV2D_LAYOUT_LABELS = ["OUTPUT", "INPUT", "KERNEL", "KERNEL_IDX"]

# Most extreme *finite* fp16 values, used as max/min reduction identities.
#
# Finite rather than +/-inf: inf encodes as NaN through these paths, and
# max(x, NaN) == NaN would poison the whole reduction, not just the padded
# lanes (see padding.py, _FP16_MAX).  Used by padding analysis for reduction
# padding masks (padding.get_pad_value) and by the max_pool2d lowering as the
# ``padval`` the backend fills the LX pad lanes with (_MAX_POOL_PAD_VALUE in
# lowering.py).
FP16_MAX = 65504.0
FP16_MIN = -65504.0

AVGPOOL2D_OP = "avgpoolfwd"
MAXPOOL2D_OP = "maxpoolfwd"
# Pool opfunc names, mirroring TOPK_OPS. Add minpool here as it lands so
# max(|x|) reduction; torch.any/all lower to it (see lowering.lower_any_*).
ABSMAX_OP = "absmax"
# Pool opfunc names, mirroring TOPK_OPS. Add maxpool/minpool here as they land so
# _is_pool stays a single membership test rather than a growing chain of ==.
POOL_OPS = {AVGPOOL2D_OP, MAXPOOL2D_OP}

# Conv opfunc names. conv2d is a two-input reduction (activation + weight) with
# windowed spatial dims -- a hybrid of the matmul and pool patterns. Kept as a
# set so _is_conv is a single membership test as fp8/int8/int4 variants land.
CONV2D_FWD_OP = "conv2d"
# Both the forward conv2d (aten.convolution direct lowering, PR #3284) and the
# depthwise conv2d (spyre.conv2d, PR #3510) op strings are convolutions for the
# purposes of codegen dispatch (_is_conv). DEPTHWISE_CONV2D_OP is defined above.
CONV_OPS = {CONV2D_FWD_OP, DEPTHWISE_CONV2D_OP}

# Two-input reductions dispatched together in spyre_kernel.store_reduction:
# matmul (activation @ weight) and conv2d (activation * weight, reduced over
# in/ki/kj) both build [input, weight, output] tensor args.
TWO_INPUT_REDUCTION_OPS = frozenset(
    {BATCH_MATMUL_OP, BATCH_MATMUL_FP8_OP, CONV2D_FWD_OP} | INDEX_MASKING_OPS
)

# Depthwise conv is a two-input reduction like TWO_INPUT_REDUCTION_OPS but is
# dispatched in its own branch in spyre_kernel.store_reduction because it
# builds its tensor args differently (one filter per input channel).
DEPTHWISE_CONV_REDUCTION_OPS = frozenset({DEPTHWISE_CONV2D_OP})

# Single-input reductions: everything store_reduction dispatches to its
# fallback branch (exactly one input TensorArg). These are PyTorch/Inductor
# reduction_type strings (sum/mean/max/min/prod) plus Spyre-specific reduction
# ops (exx2, topkvalue/topkindex, avgpoolfwd, absmax, quantscalepertokenfp8) --
# there is no upstream registry of supported reduction_type strings to derive
# this from, so it is written down here explicitly.
SINGLE_INPUT_REDUCTION_OPS = frozenset(
    {
        "sum",
        "mean",
        "max",
        "min",
        "prod",
        "exx2",
        *TOPK_OPS,
        *POOL_OPS,
        *COUNT_NON_ZERO_OPS,
        ABSMAX_OP,
        QUANTSCALEPERTOKENFP8_OP,
    }
)

# Plain reductions that also get the K-fast core order of split-K matmuls.
K_FAST_REDUCTION_OPS = frozenset(
    {"sum", "mean", "max", "min", "prod", "exx2", ABSMAX_OP, QUANTSCALEPERTOKENFP8_OP}
)

# Ops that split k (work_division_constraints) and get the same order over it.
K_FAST_TOPK_OPS = frozenset({*TOPK_OPS, *INDEX_MASKING_OPS})

# Populate more valid labels from deeptools here if needed
INPUT_DIM_LABELS = ["mb", "x", "y", "i", "j", "ki", "kj"]
OUTPUT_DIM_LABELS = ["out"]
MATMUL_DIM_LABELS = ["ki", "kj", "y", "x", "mb", "out", "in"]
CONV2D_DIM_LABELS = ["mb", "out", "i", "j", "ki", "kj"]
# Canonical avgpool iteration-space order: batch, out-H, out-W, channel,
# kernel-H, kernel-W. These SDSC labels are owned by the codegen layer; dim-role
# survival is derived from the node's live output ranges
# (OpSpec.node_output_ranges), never from these strings, so SDSC naming does not
# leak above codegen.
POOL_DIM_LABELS = ["mb", "i", "j", "out", "ki", "kj"]
# Canonical conv2d iteration-space order, mirroring POOL_DIM_LABELS: batch,
# out-H, out-W, out-channel, in-channel (the contraction dim), kernel-H,
# kernel-W. Like the pool labels, these SDSC strings are owned by the codegen
# layer. Codegen maps each iteration symbol to a role structurally, from the
# args' access expressions (set membership and co-occurrence in
# device_coordinates), never from sizes or positions -- see
# _match_labels_by_structure and _CONV_ROLE_LABELS in codegen/superdsc.py.
# Squeezed size-1 roles (e.g. batch N==1) never appear as symbols and drop out
# for free, so the mapping stays aligned with the surviving iteration-space
# dims.
CONV_DIM_LABELS = ["mb", "i", "j", "out", "in", "ki", "kj"]

# Largest magnitude below which float32 holds every integer exactly.
FLOAT32_EXACT_LIMIT = 1 << 24


def is_fp32_held_index(
    host_dtype: torch.dtype | None, device_dtype: DataFormats
) -> bool:
    """True for an fp32-held int32 index: host int32 over an IEEE_FP32 device format.

    ``host_dtype=None`` is for a caller that knows the tensor is an index, hence
    int32 on the host (PyTorch refuses a float one), and has only its device format.

    ``spyre::non_zero_pos_to_idx`` (fp32 input, integral ``padval``) and
    ``topkvalue(host_int32=True)`` return one, so it reaches the backend, which
    reads an fp32 tensor of integers as an index, with no conversion. Every value
    is an integer of magnitude at most ``FLOAT32_EXACT_LIMIT``. Data movement and
    a conversion to float32 keep the format; any other conversion would label the
    fp32 bits as another integer type. Test for it here, not by hand.
    """
    return host_dtype in (None, torch.int32) and device_dtype == DataFormats.IEEE_FP32
