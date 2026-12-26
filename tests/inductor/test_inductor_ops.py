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

import functools
import math
import os
import platform
import sys
import warnings
import pytest
import unittest
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from torch import fx
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import FixedLayout, InputBuffer, Pointwise
from torch._inductor.virtualized import V


from torch._dynamo.exc import BackendCompilerFailed, TorchRuntimeError
from torch._inductor.exc import InductorError
from torch_spyre.ops import fft as spyre_fft
from torch_spyre.ops import fft2 as spyre_fft2
from torch_spyre.ops import fftn as spyre_fftn
from torch_spyre.ops import ifft as spyre_ifft
from torch_spyre.ops import ifftn as spyre_ifftn
from torch_spyre.ops.fallbacks import FallbackWarning
from torch_spyre.ops.warning_types import DeclaredRangeNarrowedWarning
from utils_inductor import (
    ParameterizedTestMeta,
    _compile_and_run,
    cached_randn,
    cached_randint,
    cached_xavier,
    compare_with_cpu,
    expects_raise,
    make_param_dict,
    unique_randn_along_dim,
    shapes2key,
    compare_with_pytorch,
)
import utils_inductor
from unittest import mock
from torch_spyre._inductor import config as inductor_config
from torch._inductor.utils import fresh_inductor_cache, run_and_get_code
from torch_spyre._C import DataFormats
from torch_spyre._inductor.dtype_ops import DtypeOpTable, bool_equivalent_dtype
from torch_spyre._inductor.constants import IDENTITY_OP
from torch_spyre._inductor.decompositions import _fp32_matmul_product_budget_bytes
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.op_spec import spyre_arange_tensor
from torch_spyre._inductor.loop_node import flat_view
from torch_spyre._inductor.split_multi_ops import (
    _index_syms,
    _unused_load_redirects,
    _validate_split_supported,
)

POINTWISE_UNARY_OPS_DICT = {
    "abs": torch.abs,
    "cos": torch.cos,
    "exp": torch.exp,
    "floor": torch.floor,
    "neg": torch.neg,
    "reciprocal": torch.reciprocal,
    "relu": torch.relu,
    "sign": torch.sign,
    "signbit": torch.signbit,
    "silu": torch.ops.aten.silu,
    "sin": torch.sin,
    "tanh": torch.tanh,
    "trunc": torch.trunc,
}

POINTWISE_UNARY_OPS_FP32_DICT = {
    "ceil": torch.ceil,
    "floor": torch.floor,
    "trunc": torch.trunc,
}

POINTWISE_BINARY_OPS_DICT = {
    "add": torch.add,
    "mul": torch.mul,
    "sub": torch.sub,
    "div": torch.div,
    "minimum": torch.minimum,
    "maximum": torch.maximum,
}

# Ops with a dedicated native-integer intrinsic on Spyre (addi32toi32 / muli32toi32).
_NATIVE_INT32_OPS_DICT = {
    "add": torch.add,
    "mul": torch.mul,
}

# 2**24 + 1 = 16_777_217 — the first integer not exactly representable in fp32.
_FIRST_INT32_BEYOND_FP32 = 2**24 + 1

# 2**31 - 1 = 2_147_483_647 — INT32_MAX.
_INT32_MAX = 2**31 - 1


def _distinct_ints_up_to_fp32_limit(rows, cols, dtype):
    """Distinct integers of magnitude up to 2**24, the largest float32 still holds
    exactly, negative in odd rows.

    Each row takes its own range of magnitudes, so the values are distinct along
    both dims and an index compare has no ties.
    """
    gen = torch.Generator().manual_seed(rows * cols)
    rows_list = [
        (torch.randperm(cols, generator=gen) + 2**24 - (r + 1) * cols + 1) * (-1) ** r
        for r in range(rows)
    ]
    return torch.stack(rows_list).to(dtype)


def _distinct_ints_with_int32_limits(dtype):
    """Distinct small integers with INT32_MAX and INT32_MIN at a few positions.

    INT32_MAX rounds to 2**31 in float32, which int32 cannot hold; the device
    converts it back to INT32_MAX. Each limit appears once along both dims, so
    the index stays unambiguous.
    """
    x = torch.arange(4 * 256).reshape(4, 256) - 512
    x[0, 5] = _INT32_MAX
    x[1, 77] = -_INT32_MAX - 1
    x[2, 200] = _INT32_MAX
    x[3, 3] = -_INT32_MAX - 1
    return x.to(dtype)


CORE_REDUCTION_OPS_DICT = {
    "sum": torch.sum,
    "mean": torch.mean,
    "amin": torch.amin,
    "amax": torch.amax,
}


COMMON_REDUCTION_KEEPDIM_PARAM_SETS = {
    # Regular single-dim coverage. Use moderate scale to reduce FP16 noise
    # without pushing values into the quantization floor.
    "2d_dim_0": (0, cached_randn((67, 256), scale=0.1)),
    "2d_dim_neg1": (-1, cached_randn((67, 256), scale=0.1)),
    "3d_dim_0": (0, cached_randn((3, 5, 256), scale=0.1)),
    "3d_dim_1": (1, cached_randn((67, 71, 256), scale=0.1)),
    "3d_dim_neg1": (-1, cached_randn((67, 71, 256), scale=0.1)),
    "4d_dim_0": (0, cached_randn((6, 7, 12, 256), scale=0.1)),
    "4d_dim_1": (1, cached_randn((6, 7, 12, 256), scale=0.1)),
    "4d_dim_2": (2, cached_randn((6, 7, 12, 256), scale=0.1)),
    "4d_dim_neg1": (-1, cached_randn((6, 7, 12, 256), scale=0.1)),
    "5d_dim_0": (0, cached_randn((2, 3, 5, 7, 256), scale=0.1)),
    "5d_dim_1": (1, cached_randn((2, 3, 5, 7, 256), scale=0.1)),
    "5d_dim_2": (2, cached_randn((2, 3, 5, 7, 256), scale=0.1)),
    "5d_dim_3": (3, cached_randn((2, 3, 5, 7, 256), scale=0.1)),
    "5d_dim_neg1": (-1, cached_randn((2, 3, 5, 7, 256), scale=0.1)),
    # SDSC padding-path coverage.
    "pad_2d_dim_0": (0, cached_randn((63, 129), scale=0.1)),
    "pad_2d_dim_1": (1, cached_randn((63, 129), scale=0.1)),
    "pad_3d_dim_0": (0, cached_randn((3, 7, 9), scale=0.1)),
    "pad_3d_dim_1": (1, cached_randn((3, 7, 9), scale=0.1)),
    # TODO: compiled mean(dim=2) on padded 3D tensors mismatches on spyre (issue #1706)
    # "pad_3d_dim_2": (2, cached_randn((3, 7, 9), scale=0.1)),
    "pad_4d_dim_0": (0, cached_randn((3, 7, 9, 32), scale=0.1)),
    "pad_4d_dim_1": (1, cached_randn((3, 7, 9, 32), scale=0.1)),
    "pad_4d_dim_2": (2, cached_randn((3, 7, 9, 32), scale=0.1)),
    "pad_4d_dim_3": (3, cached_randn((3, 7, 9, 32), scale=0.1)),
}


# Shapes for the shared-input two-reduction regression (see
# SHARED_INPUT_TWO_REDUCTION_PAIRS). The reduced dim is deliberately never the
# trailing one: the hazard needs a *non-trailing* reduction, since only then do
# the per-core work slices of the shared input carry more than one split dim.
SHARED_INPUT_TWO_REDUCTION_PARAM_SETS = {
    # The three geometries whose aminmax cases regressed on 2.13 before the
    # producer-alignment fix (test_aminmax_keepdim{0,1}_aminmax_pad_{2,3,4}d_dim_0).
    # Unaligned trailing dims put these on the SDSC padding path.
    "pad_2d_dim_0": (0, cached_randn((63, 129), scale=0.1)),
    "pad_3d_dim_0": (0, cached_randn((3, 7, 9), scale=0.1)),
    "pad_4d_dim_0": (0, cached_randn((3, 7, 9, 32), scale=0.1)),
    # Stick-aligned trailing dim, so the padding path is not involved.
    "3d_dim_0": (0, cached_randn((3, 5, 256), scale=0.1)),
    # Interior dim rather than dim 0, so the split that must agree is not the
    # outermost one either.
    "4d_dim_1": (1, cached_randn((6, 7, 12, 256), scale=0.1)),
}


CORE_REDUCTION_EDGE_KEEPDIM_PARAM_SETS = {
    # TODO: empty tensors currently segfault during CPU->Spyre copy (issue #992)
    # "empty_2d_dim_0": (0, torch.empty((0, 256), dtype=torch.float16)),
    "large_2d_dim_0": (0, cached_randn((2048, 4096), scale=0.01)),
    "large_2d_dim_neg1": (-1, cached_randn((2048, 4096), scale=0.01)),
    "large_2d_4096_dim_0": (0, cached_randn((4096, 4096), scale=0.01)),
}


COMMON_REDUCTION_MULTIDIM_KEEPDIM_PARAM_SETS = {
    # Regular multidim coverage. Use lower scale to limit FP16 accumulation
    # noise across multiple reduced axes.
    "2d_dim_01_all": ((0, 1), cached_randn((67, 256), scale=0.01)),
    "3d_dim_01": ((0, 1), cached_randn((67, 71, 256), scale=0.01)),
    "3d_dim_02": ((0, 2), cached_randn((67, 71, 256), scale=0.01)),
    "3d_dim_12": ((1, 2), cached_randn((67, 71, 256), scale=0.01)),
    "3d_dim_012_all": ((0, 1, 2), cached_randn((67, 71, 256), scale=0.01)),
    "3d_neg_21": ((-2, -1), cached_randn((5, 7, 64), scale=0.01)),
    "3d_mixed_1_neg1": ((1, -1), cached_randn((5, 7, 64), scale=0.01)),
    "4d_dim_01": ((0, 1), cached_randn((6, 7, 12, 256), scale=0.01)),
    "4d_dim_02": ((0, 2), cached_randn((6, 7, 12, 256), scale=0.01)),
    "4d_dim_03": ((0, 3), cached_randn((6, 7, 12, 256), scale=0.01)),
    "4d_dim_12": ((1, 2), cached_randn((6, 7, 12, 256), scale=0.01)),
    "4d_dim_13": ((1, 3), cached_randn((6, 7, 12, 256), scale=0.01)),
    "4d_dim_23": ((2, 3), cached_randn((6, 7, 12, 64), scale=0.01)),
    "4d_dim_012": ((0, 1, 2), cached_randn((6, 7, 12, 256), scale=0.01)),
    "4d_dim_013": ((0, 1, 3), cached_randn((6, 7, 12, 256), scale=0.01)),
    "4d_dim_023": ((0, 2, 3), cached_randn((6, 7, 12, 256), scale=0.01)),
    "4d_dim_123": ((1, 2, 3), cached_randn((6, 7, 12, 256), scale=0.01)),
    "4d_dim_0123_all": ((0, 1, 2, 3), cached_randn((6, 7, 12, 64), scale=0.01)),
    "4d_unsorted_30": ((3, 0), cached_randn((4, 6, 8, 64), scale=0.01)),
    "4d_size1_23": ((2, 3), cached_randn((4, 6, 1, 64), scale=0.01)),
    "5d_dim_04": ((0, 4), cached_randn((2, 3, 5, 7, 256), scale=0.01)),
    "5d_dim_024": ((0, 2, 4), cached_randn((2, 3, 5, 7, 256), scale=0.01)),
    "5d_dim_1234": ((1, 2, 3, 4), cached_randn((2, 3, 5, 7, 256), scale=0.01)),
    "5d_mixed_1_neg1": ((1, -1), cached_randn((2, 3, 5, 7, 256), scale=0.01)),
    "5d_size1_34": ((3, 4), cached_randn((2, 3, 5, 1, 64), scale=0.01)),
    # SDSC padding-path coverage.
    "pad_2d_dim_01_all": ((0, 1), cached_randn((63, 129), scale=0.01)),
    "pad_3d_dim_01": ((0, 1), cached_randn((3, 7, 9), scale=0.01)),
    "pad_3d_dim_12": ((1, 2), cached_randn((3, 7, 9), scale=0.01)),
    "pad_3d_dim_012_all": ((0, 1, 2), cached_randn((3, 7, 9), scale=0.01)),
    "pad_4d_dim_23": ((2, 3), cached_randn((3, 7, 9, 32), scale=0.01)),
    "pad_4d_dim_0123_all": ((0, 1, 2, 3), cached_randn((3, 7, 9, 32), scale=0.01)),
    "pad_5d_dim_234": ((2, 3, 4), cached_randn((2, 3, 5, 7, 9), scale=0.01)),
}


CORE_REDUCTION_EDGE_MULTIDIM_KEEPDIM_PARAM_SETS = {
    # TODO: 5D all-dims sum/mean reduction is incorrect on spyre (issue #1707)
    # "5d_dim_01234_all": ((0, 1, 2, 3, 4), cached_randn((2, 3, 5, 7, 256), scale=0.1)),
    # "large_2d_dim_01_all": ((0, 1), cached_randn((2048, 4096), scale=0.01)),
    "large_3d_dim_12": ((1, 2), cached_randn((32, 64, 512), scale=0.01)),
}


# Integer reductions run in float32. Values are distinct along the reduced dim
# (no ties, so an index compare is unambiguous) and stay exact up to 2**24, the
# largest magnitude float32 holds exactly; INT32_MAX and INT32_MIN convert back.
INT_REDUCTION_KEEPDIM_PARAM_SETS = {
    f"{name}_{str(dtype).removeprefix('torch.')}": (
        dim,
        unique_randn_along_dim(
            shape, dim=dim, min_val=-1000, max_val=1000, dtype=dtype
        ),
    )
    for name, dim, shape in [
        ("2d_dim_0", 0, (67, 256)),
        ("2d_dim_1", 1, (67, 256)),
        ("3d_dim_1", 1, (3, 71, 256)),
    ]
    for dtype in [torch.int32, torch.int64]
} | {
    f"2d_dim_{dim}_{case}_{str(dtype).removeprefix('torch.')}": (dim, make(dtype))
    for case, make in [
        ("up_to_2pow24", lambda dtype: _distinct_ints_up_to_fp32_limit(4, 256, dtype)),
        ("int32_limits", _distinct_ints_with_int32_limits),
    ]
    for dim in [0, 1]
    for dtype in [torch.int32, torch.int64]
}

INDEX_REDUCTION_KEEPDIM_PARAM_SETS = {
    name: (
        dim,
        unique_randn_along_dim(tuple(x.shape), dim=dim, dtype=x.dtype),
    )
    for name, (dim, x) in COMMON_REDUCTION_KEEPDIM_PARAM_SETS.items()
}


VECTOR_NORM_KEEPDIM_PARAM_SETS = {
    "ord1_2d_dim_0": (1, 0, cached_randn((67, 256))),
    "ord2_2d_dim_neg1": (2, -1, cached_randn((67, 256))),
    "ord2_3d_dim_12": (2, (1, 2), cached_randn((5, 7, 64))),
    "ord2_4d_size1_dim_2": (2, 2, cached_randn((4, 6, 1, 64))),
    "ordinf_4d_dim_neg1": (float("inf"), -1, cached_randn((6, 7, 12, 64))),
    "ordneginf_4d_dim_23": (
        -float("inf"),
        (2, 3),
        cached_randn((4, 6, 8, 64)),
    ),
    "ord2_5d_dim_1234": (2, (1, 2, 3, 4), cached_randn((2, 3, 5, 7, 64))),
    "ord2_5d_mixed_1_neg1": (2, (1, -1), cached_randn((2, 3, 5, 7, 64))),
    "ord1_pad_2d_dim_1": (1, 1, cached_randn((63, 129))),
    "ord2_pad_5d_dim_234": (2, (2, 3, 4), cached_randn((2, 3, 5, 7, 9))),
    "ord2_fp32_pad_2d_dim_1": (2, 1, cached_randn((67, 31), dtype=torch.float32)),
    "ord1_fp32_pad_2d_dim_1": (1, 1, cached_randn((67, 31), dtype=torch.float32)),
    "ord2_fp32_pad_3d_dim_neg1": (2, -1, cached_randn((3, 7, 9), dtype=torch.float32)),
    "ord1_fp32_pad_3d_dim_neg1": (1, -1, cached_randn((3, 7, 9), dtype=torch.float32)),
    "ordinf_fp32_pad_3d_dim_neg1": (
        float("inf"),
        -1,
        cached_randn((3, 7, 9), dtype=torch.float32),
    ),
    "ordneginf_fp32_pad_3d_dim_neg1": (
        -float("inf"),
        -1,
        cached_randn((3, 7, 9), dtype=torch.float32),
    ),
}


CUMSUM_PARAM_SETS = {
    # 1-D
    "1d_4": (0, cached_randn((4,))),
    "1d_64": (0, cached_randn((64,))),
    "1d_256": (0, cached_randn((256,))),
    "1d_512": (0, cached_randn((512,), scale=0.1)),  # small values avoid fp16 overflow
    "1d_explicit": (
        0,
        torch.tensor([1.0, 2.0, 3.0, 4.0, -1.0, 0.5, -0.5, 1.5], dtype=torch.float16),
    ),
    # 0-D: no dim to scan, so CPU fallback
    "0d": (0, cached_randn(())),
    # Empty: nothing to scan, so CPU fallback
    "empty_2d_dim_1": (1, cached_randn((4, 0))),
    "empty_3d_dim_1": (1, cached_randn((2, 0, 64))),
    # 2-D
    "2d_dim_0": (0, cached_randn((67, 256))),
    "2d_dim_0_n1": (0, cached_randn((1, 256))),  # n=1 edge case: identity cumsum
    "2d_dim_0_b2": (0, cached_randn((256, 2))),
    "2d_dim_0_b3": (0, cached_randn((256, 3))),
    "2d_dim_1_b1": (1, cached_randn((1, 256))),
    "2d_dim_1_b2": (1, cached_randn((2, 256))),
    "2d_dim_1_b3": (1, cached_randn((3, 256))),
    "2d_dim_1_b4": (1, cached_randn((4, 256))),
    "2d_dim_1_b8": (1, cached_randn((8, 256))),
    "2d_dim_neg1": (-1, cached_randn((8, 256))),  # negative dim alias
    # 3-D
    "3d_dim_1": (1, cached_randn((4, 67, 256))),
    "3d_dim_1_b2": (1, cached_randn((1, 67, 2))),
    "3d_dim_2_b1": (2, cached_randn((1, 1, 256))),
    "3d_dim_2_b2": (2, cached_randn((1, 2, 256))),
    "3d_dim_2_b4": (2, cached_randn((2, 2, 256))),
    # 4-D
    "4d_dim_neg1": (-1, cached_randn((1, 48, 1, 256))),
    "4d_dim_2": (2, cached_randn((4, 5, 67, 256))),
    "4d_dim_0": (0, cached_randn((9, 2, 3, 128))),
    "4d_dim_1": (1, cached_randn((2, 9, 3, 128))),
    "4d_dim_3": (3, cached_randn((2, 3, 4, 256))),
    # 5-D
    "5d_dim_0": (0, cached_randn((4, 2, 3, 4, 128))),
    "5d_dim_1": (1, cached_randn((2, 9, 3, 4, 128))),
    "5d_dim_2": (2, cached_randn((2, 3, 9, 4, 128))),
    "5d_dim_neg1": (-1, cached_randn((2, 3, 4, 5, 128))),
    "5d_dim_neg2": (-2, cached_randn((2, 3, 4, 128, 5))),
    # n not a stick multiple
    "pad_2d_dim_0": (0, cached_randn((63, 129))),
    "pad_2d_dim_1": (1, cached_randn((63, 129))),
    "pad_2d_dim_1_b1": (1, cached_randn((1, 129))),
    "pad_2d_dim_1_b2": (1, cached_randn((2, 9))),
    "pad_3d_dim_1": (1, cached_randn((3, 7, 9))),
    "pad_3d_dim_2": (2, cached_randn((3, 7, 9))),
    "pad_4d_dim_2": (2, cached_randn((3, 7, 9, 32))),
    "pad_4d_dim_3": (3, cached_randn((3, 7, 9, 32))),
    "pad_5d_dim_2": (2, cached_randn((2, 3, 7, 4, 128))),
    "pad_5d_dim_neg1": (-1, cached_randn((2, 3, 4, 5, 129))),
    # -----------------------------------------------------------------------
    # bf16 (same device format as fp16, so the same matmul path)
    "1d_256_bf16": (0, cached_randn((256,), dtype=torch.bfloat16)),
    "2d_dim_0_bf16": (0, cached_randn((67, 256), dtype=torch.bfloat16)),
    "2d_dim_1_b2_bf16": (1, cached_randn((2, 256), dtype=torch.bfloat16)),
    "3d_dim_1_bf16": (1, cached_randn((4, 67, 256), dtype=torch.bfloat16)),
    "4d_dim_neg1_bf16": (-1, cached_randn((1, 48, 1, 256), dtype=torch.bfloat16)),
    # bf16, n not a stick multiple
    "pad_2d_dim_1_bf16": (1, cached_randn((63, 129), dtype=torch.bfloat16)),
    "pad_3d_dim_2_bf16": (2, cached_randn((3, 7, 9), dtype=torch.bfloat16)),
    "empty_2d_dim_1_bf16": (1, cached_randn((4, 0), dtype=torch.bfloat16)),
    # -----------------------------------------------------------------------
    # fp32
    # 2-D
    "2d_dim_0_fp32": (0, cached_randn((67, 256), dtype=torch.float32)),
    "2d_dim_1_fp32": (1, cached_randn((4, 256), dtype=torch.float32)),
    "2d_dim_neg1_fp32": (-1, cached_randn((4, 64), dtype=torch.float32)),
    # 3-D
    "3d_dim_0_fp32": (0, cached_randn((9, 3, 64), dtype=torch.float32)),
    "3d_dim_1_fp32": (1, cached_randn((4, 9, 64), dtype=torch.float32)),
    "3d_dim_2_fp32": (2, cached_randn((4, 3, 64), dtype=torch.float32)),
    "3d_dim_neg1_fp32": (-1, cached_randn((4, 3, 32), dtype=torch.float32)),
    "3d_dim_neg2_fp32": (-2, cached_randn((4, 9, 64), dtype=torch.float32)),
    # 4-D
    "4d_dim_0_fp32": (0, cached_randn((4, 2, 3, 64), dtype=torch.float32)),
    "4d_dim_1_fp32": (1, cached_randn((2, 9, 3, 64), dtype=torch.float32)),
    "4d_dim_2_fp32": (2, cached_randn((2, 3, 7, 64), dtype=torch.float32)),
    "4d_dim_3_fp32": (3, cached_randn((2, 3, 4, 32), dtype=torch.float32)),
    "4d_dim_neg1_fp32": (-1, cached_randn((2, 3, 4, 64), dtype=torch.float32)),
    "4d_dim_neg2_fp32": (-2, cached_randn((2, 3, 9, 32), dtype=torch.float32)),
    # 5-D
    "5d_dim_0_fp32": (0, cached_randn((4, 2, 3, 4, 32), dtype=torch.float32)),
    "5d_dim_2_fp32": (2, cached_randn((2, 3, 9, 4, 32), dtype=torch.float32)),
    "5d_dim_neg1_fp32": (-1, cached_randn((2, 3, 4, 5, 32), dtype=torch.float32)),
    "5d_dim_neg2_fp32": (-2, cached_randn((2, 3, 4, 32, 5), dtype=torch.float32)),
    # fp32, n not a stick multiple
    "pad_2d_dim_0_fp32": (0, cached_randn((9, 17), dtype=torch.float32)),
    "pad_2d_dim_1_fp32": (1, cached_randn((4, 17), dtype=torch.float32)),
    "pad_3d_dim_1_fp32": (1, cached_randn((3, 7, 17), dtype=torch.float32)),
    "pad_3d_dim_2_fp32": (2, cached_randn((3, 7, 17), dtype=torch.float32)),
    "2d_dim_0_b1_fp32": (0, cached_randn((17, 1), dtype=torch.float32)),
    # -----------------------------------------------------------------------
    # int32 (accumulates in int64; int32 -> int64 converts on Spyre)
    "2d_dim_0_int32": (0, cached_randint((9, 64))),
    "2d_dim_1_int32": (1, cached_randint((4, 64))),
    "2d_dim_neg1_int32": (-1, cached_randint((4, 32))),
    "3d_dim_0_int32": (0, cached_randint((4, 3, 32))),
    "3d_dim_1_int32": (1, cached_randint((4, 9, 32))),
    "3d_dim_2_int32": (2, cached_randint((4, 3, 32))),
    "4d_dim_1_int32": (1, cached_randint((2, 9, 3, 32))),
    "4d_dim_3_int32": (3, cached_randint((2, 3, 4, 32))),
    # int32, n not a stick multiple
    "pad_2d_dim_0_int32": (0, cached_randint((9, 17))),
    "pad_2d_dim_1_int32": (1, cached_randint((4, 17))),
    "pad_3d_dim_1_int32": (1, cached_randint((3, 7, 17))),
    "pad_3d_dim_2_int32": (2, cached_randint((3, 7, 17))),
    "1d_17_int32": (0, cached_randint((17,))),
    # -----------------------------------------------------------------------
    # int64 (stored as IEEE_INT32 on Spyre; prefix scan uses addi32toi32)
    "2d_dim_0_int64": (0, cached_randint((9, 64), dtype=torch.int64)),
    "2d_dim_1_int64": (1, cached_randint((4, 64), dtype=torch.int64)),
    "2d_dim_neg1_int64": (-1, cached_randint((4, 32), dtype=torch.int64)),
    "3d_dim_0_int64": (0, cached_randint((4, 3, 32), dtype=torch.int64)),
    "3d_dim_1_int64": (1, cached_randint((4, 9, 32), dtype=torch.int64)),
    "3d_dim_2_int64": (2, cached_randint((4, 3, 32), dtype=torch.int64)),
    "4d_dim_1_int64": (1, cached_randint((2, 9, 3, 32), dtype=torch.int64)),
    "4d_dim_3_int64": (3, cached_randint((2, 3, 4, 32), dtype=torch.int64)),
    # int64, n not a stick multiple
    "pad_2d_dim_0_int64": (0, cached_randint((9, 17), dtype=torch.int64)),
    "pad_2d_dim_1_int64": (1, cached_randint((4, 17), dtype=torch.int64)),
    "pad_3d_dim_1_int64": (1, cached_randint((3, 7, 17), dtype=torch.int64)),
    "pad_3d_dim_2_int64": (2, cached_randint((3, 7, 17), dtype=torch.int64)),
    "1d_17_int64": (0, cached_randint((17,), dtype=torch.int64)),
    "2d_dim_0_neg_int64": (
        0,
        cached_randint((9, 64), low=-512, high=512, dtype=torch.int64),
    ),
    # Partial sums pass 2**24, which fp32 cannot hold exactly, and stay < 2**31.
    "2d_dim_1_big_int64": (
        1,
        cached_randint((4, 128), low=2**22, high=2**23, dtype=torch.int64),
    ),
    # -----------------------------------------------------------------------
    # bool (torch.cumsum returns int64, so these fall back to CPU)
    "2d_dim_1_bool": (1, cached_randint((4, 64), high=2) > 0),
    "3d_dim_0_bool": (0, cached_randint((4, 3, 32), high=2) > 0),
    # -----------------------------------------------------------------------
    # Multiple seeds: validates fp16 precision at natural scale (1.0).
    "2d_dim_1_b2_seed1": (1, cached_randn((2, 256), differentiation=1)),
    "2d_dim_1_b2_seed2": (1, cached_randn((2, 256), differentiation=2)),
    "3d_dim_2_b2_seed1": (2, cached_randn((1, 2, 256), differentiation=1)),
    "3d_dim_2_b2_seed2": (2, cached_randn((1, 2, 256), differentiation=2)),
    "3d_dim_2_b2_seed3": (2, cached_randn((1, 2, 256), differentiation=3)),
    "3d_dim_2_b3_seed1": (2, cached_randn((1, 3, 256), differentiation=1)),
    "4d_dim_neg1_seed1": (-1, cached_randn((1, 48, 1, 256), differentiation=1)),
    # Alternating +1/-1: cumsum oscillates near zero, stressing fp16 precision.
    "2d_alternating_b1": (
        1,
        torch.tensor([[1.0, -1.0] * 128], dtype=torch.float16),
    ),
    "2d_alternating_b2": (
        1,
        torch.tensor([[1.0, -1.0] * 128, [-1.0, 1.0] * 128], dtype=torch.float16),
    ),
    # Positive block followed by equal negative block.
    "2d_ramp_drop": (
        1,
        torch.tensor([[0.5] * 128 + [-0.5] * 128], dtype=torch.float16),
    ),
    # 3-D alternating pattern, A=2.
    "3d_alternating_b2": (
        2,
        torch.tensor([[[1.0, -1.0] * 128], [[-1.0, 1.0] * 128]], dtype=torch.float16),
    ),
}


SPYRE_MODE_SUPPORT_OVERRIDES_BY_OP = {
    torch.min: {
        "compiled": True,
        "eager": False,
        "reason": "Spyre eager aten::min.dim_min is not supported yet",
    },
    torch.aminmax: {
        "compiled": True,
        "eager": False,
        "reason": "Spyre eager aten::aminmax.out is not supported yet",
    },
    torch.linalg.vector_norm: {
        "compiled": True,
        "eager": False,
        "reason": "Spyre eager linalg.vector_norm misroutes ord on Spyre",
    },
    torch.linalg.matrix_norm: {
        "compiled": True,
        "eager": False,
        "reason": "Spyre eager linalg.matrix_norm misroutes ord on Spyre",
    },
    torch.linalg.norm: {
        "compiled": True,
        "eager": False,
        "reason": "Spyre eager linalg.norm misroutes ord on Spyre",
    },
}


def _valid_elements_from_host(sizes, strides, device_size, stride_map):
    """Compute valid_elements by mapping device dims to host dims.

    Mirrors the C++ get_dim_map logic: maps each device dim to the host dim
    with the largest host stride <= stride_map[j], then groups device dims
    by their host dim.  The value for each group is the host dimension's
    element count.  Use this for manually-constructed device layouts where
    the 4-arg dim_order constructor is not available.
    """
    host_rank = len(sizes)
    device_rank = len(stride_map)
    stick_dim_index = max(0, device_rank - 3)

    max_stride_le = [0] * device_rank
    dim_map = [-1] * device_rank

    for i in range(host_rank):
        if sizes[i] == 1:
            continue
        hst = strides[i]
        if hst == 0:
            continue
        for j in range(device_rank):
            if device_size[j] == 1:
                continue
            dst = stride_map[j]
            if hst > max_stride_le[j] and hst <= dst:
                max_stride_le[j] = hst
                dim_map[j] = i

    if dim_map[stick_dim_index] != -1:
        dim_map[stick_dim_index] = dim_map[device_rank - 1]

    groups: dict[int, list[int]] = {}
    for j in range(device_rank):
        h = dim_map[j]
        if h == -1:
            continue
        groups.setdefault(h, []).append(j)

    return {tuple(sorted(dims)): sizes[h] for h, dims in groups.items()}


def _get_spyre_mode_support(op):
    return SPYRE_MODE_SUPPORT_OVERRIDES_BY_OP.get(
        op,
        {"compiled": True, "eager": True, "reason": None},
    )


# How an LX-resident buffer appears in generated code, e.g. "allocation={'lx': 0}".
_LX_ALLOCATION_MARKER = "allocation={'lx'"


def _assert_keeps_lx_residency(fn, x, case):
    """Assert the compiled graph still pins at least one buffer into LX.

    Comparing values cannot detect a residency regression: if the clone cannot
    commit the consumers' agreed physical ownership, preflight clears its LX
    allocation and the results come out correct anyway -- just served from HBM.
    Assert residency directly as well as values.

    Measured on the shapes in SHARED_INPUT_TWO_REDUCTION_PARAM_SETS: with the
    aligner in place every case keeps 3 LX allocations (4 for the three-consumer
    pair); with it removed the pad_* cases drop to 0.
    """
    torch._dynamo.reset_code_caches()
    torch._inductor.codecache.FxGraphCache.clear()
    _, source_codes = run_and_get_code(
        torch.compile(fn, dynamic=False), x.to(utils_inductor.DEVICE)
    )
    assert source_codes, f"{case}: no generated source captured"
    assert source_codes[0].count(_LX_ALLOCATION_MARKER) > 0, (
        f"{case}: no buffer left in LX. The values may still be correct, but an "
        f"LX buffer whose users disagree on core->slice gets demoted to HBM -- so "
        f"this is the signature of clone ownership or finalization preflight "
        f"regressing (see #3374/#3387)."
    )


# Pairs of reductions applied to the *same* input over the same dim. Each pair is
# built from two separately-dispatched ops rather than from a single fused op such
# as aminmax, so the graph shape under test survives any change to how a tuple
# reduction decomposes.
SHARED_INPUT_TWO_REDUCTION_PAIRS = {
    # Closest analogue to aminmax, the op that originally surfaced this.
    "amin_amax": lambda x, dim: (torch.amin(x, dim=dim), torch.amax(x, dim=dim)),
    # Mixed reduction kinds: an accumulating reduction beside a comparing one.
    "sum_amax": lambda x, dim: (torch.sum(x, dim=dim), torch.amax(x, dim=dim)),
    "mean_amin": lambda x, dim: (torch.mean(x, dim=dim), torch.amin(x, dim=dim)),
    # Three consumers, so a single mismatched pair cannot be masked by the other
    # two happening to agree.
    "amin_amax_sum": lambda x, dim: (
        torch.amin(x, dim=dim),
        torch.amax(x, dim=dim),
        torch.sum(x, dim=dim),
    ),
}


def _exact_for_integers(x):
    """Tolerance kwargs that compare the results of a non-float input exactly."""
    return {} if x.dtype.is_floating_point else {"atol": 0, "rtol": 0}


def _compare_op_with_cpu(fn, op, *args, **kwargs):
    support = _get_spyre_mode_support(op)
    if not support["compiled"] and not support["eager"]:
        pytest.skip(support["reason"] or f"{op} is not supported on Spyre yet")
    kwargs.setdefault("cpu_compile", True)
    compare_with_cpu(
        fn,
        *args,
        run_compile=support["compiled"],
        run_eager=support["eager"],
        **kwargs,
    )


ALL_DTYPES = [
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.bool,
]

ALL_DTYPE_PAIRS = [(src, dst) for src in ALL_DTYPES for dst in ALL_DTYPES if src != dst]

TO_DTYPE_OP_SHAPES_UNALIGNED = [
    (100,),  # 1D unaligned, past the first run of a stick: shuffled before a sum
    (68,),  # 1D unaligned, 4 past a stick: one tail run of padding, so it is correct
    (60,),  # 1D unaligned, 4 short of a stick
    (65,),  # 1D unaligned, 1 past a stick
    (4, 60),  # 2D unaligned, 4 short of a stick
    (4, 16),
    (4, 68),
    (4, 32),  # exactly 1 fp32 stick -- shape[-1] < 32 check should NOT apply here
    (4, 63),  # just under 1 fp16 stick, but > 1 fp32 stick (not a multiple of 32)
]

TO_DTYPE_OP_SHAPES_ALIGNED = [
    (64,),  # 1D aligned: exactly 1 fp16 stick — regression for 1D dtype-conv crash
    (5120,),  # 1D aligned: 80 fp16 sticks — exact repro shape from the bug report
    (4, 64),
    (4, 8, 128),
    (2, 4, 8, 64),
]

TO_DTYPE_OP_SHAPES = TO_DTYPE_OP_SHAPES_UNALIGNED + TO_DTYPE_OP_SHAPES_ALIGNED


def _dtype_name(dt):
    return str(dt).split(".")[-1]


@functools.lru_cache(maxsize=None)
def _cached_randint(shape, dtype):
    gen = utils_inductor._make_generator(shape, dtype)
    return torch.randint(0, 512, shape, dtype=dtype, generator=gen)


def _distinct_rows(rows, n, dtype):
    # Every row holds 0..n-1 in its own random order: no ties, and exact in
    # DL16 (which holds integers exactly up to 1024), so values and indices
    # must both match the CPU.
    g = torch.Generator().manual_seed(0)
    return torch.stack([torch.randperm(n, generator=g) for _ in range(rows)]).to(dtype)


@functools.lru_cache(maxsize=None)
def _counts_4754():
    """The #4754 repro's counts input, verbatim: 128 experts, the first 8
    with a count of 8 rows each, the rest 0.

    The slice assignment runs on a fresh tensor before it is shared with any
    test, so the no-mutation-of-shared-inputs invariant holds; the lru_cache
    matches the other param-input builders.
    """
    counts = torch.zeros(128, dtype=torch.int64)
    counts[:8] = 8
    return counts


@functools.lru_cache(maxsize=None)
def _cached_fp32_for_int32_cast(shape):
    """Generate fp32 tensor from truncated int32 values for testing fp32->int32.

    Avoids pathological cases where random fp32 all truncate to 0. Instead,
    we generate int32 values (0-512), cast to fp32, ensuring the truncation
    test covers meaningful value ranges.
    """
    gen = utils_inductor._make_generator(shape, torch.int32)
    src_int = torch.randint(0, 512, shape, dtype=torch.int32, generator=gen)
    return src_int.to(torch.float32)


_INT32_BIT_PATTERNS = (
    0,
    -1,
    -(2**31),
    2**31 - 1,
    0x0000FFFF,
    -65536,  # 0xFFFF0000
    0x55555555,
    -0x55555556,  # 0xAAAAAAAA
)


@functools.lru_cache(maxsize=None)
def _cached_int32_bits(shape, differentiation=None):
    """int32 words over the full 32-bit range, edge bit patterns first.

    Bitwise ops must not depend on how a word reads as a number, so the values
    cover every bit; the leading elements pair each edge pattern with each
    other one once the second operand is drawn with another ``differentiation``.
    """
    gen = utils_inductor._make_generator(shape, differentiation, torch.int32)
    t = torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32, generator=gen)
    edges = torch.tensor(_INT32_BIT_PATTERNS, dtype=torch.int32)
    flat = t.view(-1)
    n = min(len(edges), flat.numel())
    flat[:n] = (edges if differentiation is None else edges.flip(0))[:n]
    return t


@functools.lru_cache(maxsize=None)
def _cached_grouped_mm_offs(num_experts: int, total: int, seed: int = 500123):
    """Return deterministic cumsum offsets for grouped_mm tests.

    Mirrors oot_test_config_models cumsum_offsets(seed=123+500000) used by
    the gemma-4-26B-A4B-it model ops tests.  seed=500123 = 123 + 500000.
    Uses fork_rng so the global RNG state is not affected.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        counts = torch.zeros(num_experts, dtype=torch.int32)
        counts.scatter_add_(
            0,
            torch.randint(0, num_experts, (total,)),
            torch.ones(total, dtype=torch.int32),
        )
    t = torch.cumsum(counts, dim=0, dtype=torch.int32)
    assert int(t[-1]) == total
    return t


@functools.lru_cache(maxsize=None)
def _grouped_mm_ramp_a(T: int, K: int, dtype=torch.bfloat16):
    """Return mat_a [T, K] where row t is filled with (t+1)/T."""
    scales = torch.arange(1, T + 1, dtype=torch.float32) / T  # [T]
    a = scales.unsqueeze(1).expand(T, K).to(dtype).contiguous()
    return a


@functools.lru_cache(maxsize=None)
def _grouped_mm_ones_b_scaled(shape, expert_scale: float = 1.0, dtype=torch.bfloat16):
    """Return a mat_b filled with expert_scale/K so each output entry equals
    the input row's mean value.  Combined with _grouped_mm_ramp_a, output[t]
    is exactly (t+1)/T (in exact arithmetic), which is >> 0.005 for T>=2.

    WARNING: every expert gets the same weight matrix, so routing errors
    (wrong expert selected) go undetected.  Use _grouped_mm_distinct_b when
    the test must validate expert ownership.
    """
    if len(shape) == 3:
        E, K, N = shape
        val = expert_scale / K
    else:
        K, N = shape
        val = expert_scale / K
    return torch.full(shape, val, dtype=dtype)


@functools.lru_cache(maxsize=None)
def _grouped_mm_distinct_b(
    E: int, K: int, N: int, dtype=torch.bfloat16, transposed: bool = False
):
    """Return mat_b [E, K, N] where expert e has weight (e+1)/(K*E) per entry.

    Combined with _grouped_mm_ramp_a(T, K), output[t] = (t+1)/T * (e+1)/E.
    A wrong-expert assignment shifts the output by (t+1)/T * |delta_e|/E, which
    is at most 1/E and shrinks towards 0 for small t.

    transposed=True returns a [E, K, N] *view* of a contiguous [E, N, K] tensor
    (stride [N*K, 1, K]), the layout real MoE weights have
    (``weight.transpose(-1, -2)`` of nn.Linear-layout experts).
    """
    if transposed:
        slabs = [
            torch.full((1, N, K), float(e + 1) / (K * E), dtype=dtype) for e in range(E)
        ]
        return torch.cat(slabs, dim=0).transpose(-1, -2)
    slabs = [
        torch.full((1, K, N), float(e + 1) / (K * E), dtype=dtype) for e in range(E)
    ]
    return torch.cat(slabs, dim=0)


@functools.lru_cache(maxsize=None)
def _grouped_mm_distinct_b_2d(E: int, K_total: int, N: int, dtype=torch.bfloat16):
    """Return mat_b [K_total, N] for 2D×2D grouped_mm where expert e's K-block
    has weight (e+1)/(K_block*E) per entry (K_block = K_total // E).

    Combined with _grouped_mm_ramp_a(M, K_total), output[m, n] = sum_e of
    (m+1)/M * K_block * (e+1)/(K_block*E) = (m+1)/M * sum_e (e+1)/E.
    Any K-block routing error (swapped or dropped expert blocks) shifts the
    output by at least (m+1)/M * 1/E >= 1/(M*E) >> 0.005 for typical M, E.
    """
    assert K_total % E == 0, f"K_total={K_total} must be divisible by E={E}"
    K_block = K_total // E
    slabs = [
        torch.full((K_block, N), float(e + 1) / (K_block * E), dtype=dtype)
        for e in range(E)
    ]
    return torch.cat(slabs, dim=0)


def _cached_to_dtype_input(shape, src):
    if src.is_floating_point:
        return cached_randn(shape, dtype=src)
    return _cached_randint(shape, src)


# The device has no integer compare, so integers are compared as fp32 and two that
# differ by less than the fp32 spacing at that magnitude read as equal. See the
# test_cmp_bigint comment for why this is recorded and not fixed.
_CMP_BIGINT_REASON = (
    "integers above 2**24 are compared as fp32, so near neighbours collapse"
)

# The device represents torch.bool using both torch.float16 & torch.float32
# depending on the source dtype, so operands to an op must be of same source
# i.e. torch.eq(x, y) x & y must be torch.bool dtypes from same source dtype
# either torch.float16 or torch.float32 but not mixed.
_BOOL_RESULT_MIXED_DTYPES_REASON = "torch.bool result from operands with device format"

TO_DTYPE_OP_MAP_PARAMS_SETS = {
    f"{_dtype_name(src)}_to_{_dtype_name(dst)}": (src, dst)
    for src, dst in ALL_DTYPE_PAIRS
}

TO_DTYPE_OP_PARAMS_SETS = {
    f"{_dtype_name(src)}_to_{_dtype_name(dst)}_{shapes2key((shape,))}": (
        _cached_fp32_for_int32_cast(shape)
        if (src, dst) in ((torch.float32, torch.int32), (torch.float32, torch.int64))
        else _cached_to_dtype_input(shape, src),
        dst,
    )
    for src, dst in DtypeOpTable.get_dtype_pairs()
    for shape in TO_DTYPE_OP_SHAPES
    if src != torch.float8_e4m3fn
}


TO_DTYPE_OP_ROUND_TRIP_PARAMS_SETS = {
    f"{_dtype_name(src)}_to_{_dtype_name(dst)}_{shapes2key((shape,))}": (
        cached_randn(shape, dtype=src),
        dst,
    )
    for src in [torch.float16, torch.bfloat16, torch.float32]
    for dst in [torch.float16, torch.float32]
    if src != dst
    for shape in TO_DTYPE_OP_SHAPES
}

TO_DTYPE_REDUCTION_DTYPES = [torch.float16, torch.float32]

TO_DTYPE_REDUCTION_PARAMS_SETS = {
    f"{_dtype_name(src)}_to_{_dtype_name(dst)}_{shapes2key((shape,))}": (
        cached_randn(shape, dtype=src),
        dst,
    )
    for src in TO_DTYPE_REDUCTION_DTYPES
    for dst in TO_DTYPE_REDUCTION_DTYPES
    if src != dst
    for shape in TO_DTYPE_OP_SHAPES_ALIGNED
}

# fp16 -> fp32 -> sum over the stick dim (keepdim) -> fp16 (#2619). After the
# sum each row is one value in its own fp32 stick, and the cast back has to
# rescale that layout. The 3D and 4D shapes used to be rejected with "cannot
# rescale device layout", or (2x4x8x64) to return wrong values, because a
# stride of 32 was taken for a stick count by coincidence. 3x4x8x64 covers an
# odd number (3) of coincidental stride-32 slices under a contiguous stick.
TO_DTYPE_REDUCTION_ROUND_TRIP_SHAPES = [
    (64,),
    (5120,),
    (4, 64),
    (1, 8, 128),
    (2, 8, 128),
    (4, 8, 64),
    (4, 8, 128),
    (4, 8, 256),
    (2, 4, 8, 64),
    (3, 4, 8, 64),
]
TO_DTYPE_REDUCTION_ROUND_TRIP_PARAMS_SETS = {
    f"float16_via_float32_{shapes2key((shape,))}": (
        cached_randn(shape, dtype=torch.float16),
        torch.float32,
    )
    for shape in TO_DTYPE_REDUCTION_ROUND_TRIP_SHAPES
}

# Mixed element arrangements across a graph boundary: one operand is a native
# fp32 (STANDARD) input, the other is fp16 upcast to fp32 in-graph (staggered
# DL16_TO_FP32). The op then sees two different EAs on operands whose stick
# dimension has more than one element, which is unsupported and rejected at
# compile time.
#
# NOTE: the deciding factor is the *stick dimension size*, NOT alignment. Every
# shape here (aligned AND unaligned) has a non-broadcast stick (> 1 element) and
# is rejected identically; alignment is irrelevant. The op is only allowed when
# the STANDARD operand broadcasts at the stick dim (stick size 1) — see
# TO_DTYPE_OP_MIXED_EA_BROADCAST_PARAMS_SETS below.
TO_DTYPE_OP_ROUND_TRIP_INVALID_PARAMS_SETS = {
    f"{_dtype_name(src)}_to_{_dtype_name(dst)}_{shapes2key((shape,))}": (
        cached_randn(shape, dtype=src),
        dst,
    )
    for src, dst in [(torch.float16, torch.float32)]
    for shape in TO_DTYPE_OP_SHAPES  # aligned + unaligned; all have stick > 1
}

# Positive counterpart to the INVALID set: a mixed-EA op IS supported when the
# STANDARD operand broadcasts at the stick dim (stick size 1) — a one-element
# stick carries no ordering for the EA to disagree on.
#
# Only the aligned config below is supported today: the non-broadcast (converted,
# staggered) operand is fp16 with a stick aligned to 64, and the broadcast
# operand is fp32 with a trailing size-1 dim. This is the RMSNorm shape
# (weight/scale broadcast against the upcast hidden states).
#
# KNOWN LATENT GAPS (issue-worthy, out of scope for this feature):
#   - fp16[..., 1] + fp32[..., N>1] (fp16 is the broadcaster): SILENTLY
#     miscomputes when N is a multiple of the fp32 stick (e.g. (4,1)+(4,64) →
#     wrong result, no error) and otherwise errors (BAD-LAYOUT / "unexpected
#     stick expression").
#   - Unaligned non-broadcast operand (e.g. (4,32)+(4,1)): fails with
#     "Invalid device sizes and stride map".
TO_DTYPE_OP_MIXED_EA_BROADCAST_PARAMS_SETS = {
    f"fp16_{shapes2key((big,))}_bcast_fp32_{shapes2key((small,))}": (
        cached_randn(big, dtype=torch.float16),
        cached_randn(small, dtype=torch.float32),
    )
    for big, small in [((4, 128), (4, 1)), ((2, 4, 64), (2, 4, 1))]
}

# M x K x N -> [M, K] @ [K, N]
_SCALED_MM_SHAPES = [
    (128, 128, 128),
    (1, 128, 128),
    (2, 128, 128),
    (3, 128, 128),
    (4, 128, 1024),
    (1, 4096, 4096),
    (2, 4096, 4096),
    (4, 4096, 4096),
]

# scale_a, scale_b
_SCALED_MM_PARAMS = [
    (1.0, 1.0, 0.0),  # unit scales, no bias — baseline
    (2.0, 1.0, 0.0),  # non-unit scale_a
    (1.0, 3.0, 0.0),  # non-unit scale_b
    (2.0, 3.0, 0.0),  # both non-unit scales
    (1.0, 1.0, 5.0),  # unit scales with bias
    (2.0, 3.0, 0.5),  # non-unit scales with bias
]

SCALED_MM_TESTS = {
    f"{shapes2key([shape])}_{sa}_{sb}_{b}": (
        torch.rand((shape[0], shape[1]), dtype=torch.float16),
        torch.rand((shape[1], shape[2]), dtype=torch.float16),
        torch.tensor(sa, dtype=torch.float16),
        torch.tensor(sb, dtype=torch.float16),
        torch.tensor(b, dtype=torch.float16),
    )
    for shape in _SCALED_MM_SHAPES
    for sa, sb, b in _SCALED_MM_PARAMS
}

# Operand shapes spyre.scaled_mm rejects: it is 2D only, like torch._scaled_mm.
_SCALED_MM_NON_2D_SHAPES = {
    "3d_3d": ((8, 4, 128), (8, 128, 128)),
    "3d_2d": ((8, 4, 128), (128, 128)),
    "2d_3d": ((4, 128), (8, 128, 128)),
}

# Operand shapes spyre.scaled_bmm rejects: it takes 3D@2D, 3D@3D and 4D@4D.
_SCALED_BMM_REJECTED_SHAPES = {
    "2d_2d": ((4, 128), (128, 128)),
    "4d_2d": ((2, 8, 4, 128), (128, 128)),
    "3d_4d": ((8, 4, 128), (2, 8, 128, 128)),
    "3d_2d_k_mismatch": ((8, 4, 128), (256, 128)),
    "3d_3d_batch_mismatch": ((8, 4, 128), (2, 128, 128)),
}

# One FP8 operand and one fp16 operand. Default dtype promotion would cast the fp16
# one to FP8 before the lowering's FP8 operand check (#6203).
# (op, mat1_shape, mat2_shape, fp16_operand)
_FP8_SCALED_MM_FP16_OPERAND = {
    "mat1": ("scaled_mm", (128, 128), (128, 128), "mat1"),
    "mat2": ("scaled_mm", (128, 128), (128, 128), "mat2"),
}
_FP8_SCALED_BMM_FP16_OPERAND = {
    "mat1": ("scaled_bmm", (1, 32, 128, 128), (1, 32, 128, 128), "mat1"),
    "mat2": ("scaled_bmm", (1, 32, 128, 128), (1, 32, 128, 128), "mat2"),
}
_FP16_OPERAND_REJECTED = {
    "mat1": "Expected FP8 input for mat1, got torch.float16",
    "mat2": "Expected FP8 input for mat2, got torch.float16",
}


_SCALED_BMM_SHAPES = {
    # 3D @ 2D, one mat2 shared across the batch
    "3d_2d_8x4x128x128": ((8, 4, 128), (128, 128)),
    "3d_2d_2x64x128x128": ((2, 64, 128), (128, 128)),
    "3d_2d_2x4x128x256": ((2, 4, 128), (128, 256)),
    # 3D @ 2D with batch size 1
    "3d_2d_1x64x128x128": ((1, 64, 128), (128, 128)),
    # 3D
    "3d_4x64x128x64": ((4, 64, 128), (4, 128, 64)),
    "3d_2x64x128x128": ((2, 64, 128), (2, 128, 128)),
    # 3D with batch size 1
    "3d_1x64x128x128": ((1, 64, 128), (1, 128, 128)),
    # 4D
    "4d_1x32x64x128x64": ((1, 32, 64, 128), (1, 32, 128, 64)),
    "4d_2x8x64x128x128": ((2, 8, 64, 128), (2, 8, 128, 128)),
    # 4D, every dim a full FP8 stick, with and without a live batch dim
    "4d_2x12x128x128x128": ((2, 12, 128, 128), (2, 12, 128, 128)),
    "4d_1x12x128x128x128": ((1, 12, 128, 128), (1, 12, 128, 128)),
    # 4D, K a multiple of the FP8 stick
    "4d_aligned_qk_2x12x384x128x384": ((2, 12, 384, 128), (2, 12, 128, 384)),
    "4d_aligned_qk_1x12x384x256x384": ((1, 12, 384, 256), (1, 12, 256, 384)),
    # Granite attention QK (32 heads, head_dim 128): Q[1,32,S,128] @ K^T[1,32,128,S]
    "4d_granite_qk_1x32x128x128x128": ((1, 32, 128, 128), (1, 32, 128, 128)),
    "4d_granite_qk_1x32x256x128x256": ((1, 32, 256, 128), (1, 32, 128, 256)),
    "4d_granite_qk_1x32x512x128x512": ((1, 32, 512, 128), (1, 32, 128, 512)),
}

# spyre.scaled_bmm applies the scales itself (scaled_bmm_decomp), so every
# shape runs with unit scales and one representative shape additionally runs
# the non-unit combinations -- without those, a decomposition that dropped the
# scales entirely would still pass every case.
_SCALED_BMM_SCALED_SHAPE = "4d_2x12x128x128x128"
_SCALED_BMM_SCALES = [(2.0, 1.0), (1.0, 3.0), (2.0, 3.0)]


def _scaled_bmm_case(mat1_shape, mat2_shape, scale_a=1.0, scale_b=1.0):
    return (
        torch.rand(mat1_shape, dtype=torch.float16),
        torch.rand(mat2_shape, dtype=torch.float16),
        torch.tensor(scale_a, dtype=torch.float16),
        torch.tensor(scale_b, dtype=torch.float16),
    )


SCALED_BMM_TESTS = {
    key: _scaled_bmm_case(mat1_shape, mat2_shape)
    for key, (mat1_shape, mat2_shape) in _SCALED_BMM_SHAPES.items()
}
SCALED_BMM_TESTS.update(
    {
        f"{_SCALED_BMM_SCALED_SHAPE}_{sa}_{sb}": _scaled_bmm_case(
            *_SCALED_BMM_SHAPES[_SCALED_BMM_SCALED_SHAPE], sa, sb
        )
        for sa, sb in _SCALED_BMM_SCALES
    }
)
# Attention QK^T: q and k are both [B, H, S, D]; the weight is k^T = [B, H, D, S],
# so D (head dim) is K and S (sequence) is N.
_SCALED_BMM_QK_SHAPES = {
    "qk_1x32x128x128": (1, 32, 128, 128),
    "qk_1x32x256x128": (1, 32, 256, 128),
    "qk_2x12x128x128": (2, 12, 128, 128),
    "qk_1x12x384x128": (1, 12, 384, 128),
}
SCALED_BMM_QK_TESTS = {
    key: _scaled_bmm_case(shape, shape, 2.0, 3.0)
    for key, shape in _SCALED_BMM_QK_SHAPES.items()
}
FP32_EPS = torch.finfo(torch.float32).eps  # 1.1920928955078125e-07

FP16_EPS = torch.finfo(torch.float16).eps  # 0.0009765625


def _clamp_tol(dtype):
    """Exact for integers; epsilon-scale (FP16_EPS / FP32_EPS) for fp16 / fp32.

    clamp only selects between the input and a bound, so no arithmetic error
    accumulates -- the default 0.1 tolerance would hide real bugs.
    """
    if not dtype.is_floating_point:
        return 0, 0
    eps = FP16_EPS if dtype == torch.float16 else FP32_EPS
    return eps, eps


# DLFloat16's largest finite.  0x7FFF is the NaN-Infinity symbol, so the largest
# finite is 0x7FFE -- mantissa 0x1FE, not 0x1FF.
DLFLOAT16_MAX = (1.0 + 510.0 / 512.0) * float(2**32)  # 0x7FFE, ~8.573e9
DLFLOAT16_INF_SENTINEL = float(2**32)  # 0x7E00; finite on device


def _dlfloat16_saturating_ref(result):
    """Model arithmetic overflow for the explicit DLFloat16 references below.

    Keep the reference in fp64 until all LX wrapper operations have run: an
    fp16 cast would lose the distinction between fp16 and DLFloat16 overflow.
    This models the range, not DLFloat16 mantissa rounding or underflow.
    """
    # Device arithmetic overflows to NINF (0x7FFF), decoded as NaN. Host INF
    # conversion instead uses the finite 0x7E00 sentinel; callers model that
    # separately. Only explicitly opted-in tests use this reference.
    return result.masked_fill(result.abs() > DLFLOAT16_MAX, float("nan"))


def _bound_divisor(t: torch.Tensor, numerator: torch.Tensor = None) -> torch.Tensor:
    """Return a copy of *t* with near-zero values replaced to avoid
    division-by-zero and out-of-range integer quotients.

    The threshold (EPS) is chosen per dtype:
      - int64   → 1
      - float32 → FP32_EPS
      - other   → FP16_EPS

    When *numerator* is provided and *t* is a floating-point tensor, enforce a
    minimum divisor magnitude so |numerator / t| <= exact_int_max (1024 for
    fp16, 2**24 for fp32).
    """
    if t.dtype == torch.int64:
        eps = 1
    elif t.dtype == torch.float32:
        eps = FP32_EPS
    else:
        eps = FP16_EPS

    if numerator is not None and t.dtype.is_floating_point:
        exact_int_max = 1024 if t.dtype == torch.float16 else 2**24
        eps = max(eps, float(numerator.abs().max()) / exact_int_max)

    t = t.clone()
    t[torch.abs(t) < eps] = eps
    return t


def _floor_div(a, b):
    return torch.div(a, b, rounding_mode="floor")


def _trunc_div(a, b):
    return torch.div(a, b, rounding_mode="trunc")


def _random_sign(shape, seed, dtype=torch.float16):
    """A seeded tensor of +1 and -1 values."""
    gen = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 2, shape, generator=gen) * 2 - 1).to(dtype)


# fmod and remainder decompose to x - div(x, y, rounding_mode=trunc|floor) * y.
_MOD_OPS = (torch.fmod, torch.remainder)


def _div_tol_kwargs(op, x, y):
    """Tolerance for a torch.div variant compared against CPU.

    floor/trunc division produces an integer quotient, so it is exact.

    fmod/remainder are also exact for integer dtypes, and for integer-valued
    float inputs whose magnitudes the result format holds exactly (1024 in
    DLFloat16, 2**24 in fp32), because then q*y and x - q*y are exact.

    Otherwise the device rounds q*y once, by at most half an ulp of max|x|.
    DLFloat16 also re-rounds fp16 inputs on transfer, which the exact CPU
    reference does not see, and that error reaches the result through q*y.
    So allow two ulps of max|x| in the device format (9 fraction bits for
    DLFloat16, 23 for fp32). A wrong quotient shifts the result by |y|,
    which is larger than this for every divisor in these tests.
    True division keeps the default tolerance.

    With an fp32 result the fp32 tolerance does not cover an fp16 operand's
    re-rounding, which is a DLFloat16 ulp; pair it with
    ``_dl16_operand_ref_kwargs`` so the reference sees that rounding.
    """
    if op in (_floor_div, _trunc_div):
        return {"atol": 0, "rtol": 0}
    if op not in _MOD_OPS:
        return {}
    result_dtype = torch.result_type(x, y)
    if not result_dtype.is_floating_point:
        return {"atol": 0, "rtol": 0}
    exact_int_max = 1024 if result_dtype == torch.float16 else 2**24
    # In float64, which holds every fp16/fp32/int32 value and has abs for bool.
    x64, y64 = (t.double() if isinstance(t, torch.Tensor) else float(t) for t in (x, y))
    max_x = float(x64.abs().max()) if isinstance(x64, torch.Tensor) else abs(x64)
    integer_valued = all(
        torch.equal(t, t.trunc()) if isinstance(t, torch.Tensor) else t.is_integer()
        for t in (x64, y64)
    )
    if integer_valued and max_x <= exact_int_max:
        return {"atol": 0, "rtol": 0}
    fraction_bits = 9 if result_dtype == torch.float16 else 23
    ulp = 2.0 ** (math.floor(math.log2(max_x)) - fraction_bits) if max_x else 0.0
    return {"atol": 2 * ulp, "rtol": 0}


def _dl16_transfer_round(t: torch.Tensor) -> torch.Tensor:
    """Round an fp16 tensor as a host-to-device copy stores it in DLFloat16.

    DLFloat16 keeps 9 fraction bits to fp16's 10, and the copy rounds the
    dropped bit half away from zero (not to even). This matches the device on
    every finite fp16 value except +-65504, which the device saturates and this
    overflows; keep inputs below that.
    """
    m, e = torch.frexp(t.double())
    m = torch.sign(m) * torch.floor(torch.ldexp(m.abs(), torch.full_like(e, 10)) + 0.5)
    return torch.ldexp(m, e - 10).to(t.dtype)


def _dl16_operand_ref_kwargs(op, x, y):
    """CPU reference for a mixed fp16/fp32 division, on the device's operands.

    An fp16 operand is re-rounded to DLFloat16 on transfer, then promoted to
    the fp32 result, so the device computes on a value up to half a DLFloat16
    ulp away from the host's. An fp32 tolerance cannot absorb that without
    also hiding a wrong quotient for small divisors, so compute the reference
    from the rounded operands instead. Other dtype pairs get the exact
    reference (an fp16 result is checked at DLFloat16 tolerance already).
    """
    tensors = [t for t in (x, y) if isinstance(t, torch.Tensor)]
    if torch.result_type(x, y) != torch.float32 or not any(
        t.dtype == torch.float16 for t in tensors
    ):
        return {}

    def rounded(t):
        if isinstance(t, torch.Tensor) and t.dtype == torch.float16:
            return _dl16_transfer_round(t)
        return t

    return {"cpu_eager_result": op(rounded(x), rounded(y))}


def _floordiv_inplace(x, y):
    # ``x //= y`` -> aten::floor_divide_.{Scalar,Tensor}; work on a clone so the
    # shared param tensor is not mutated across eager/CPU runs.
    x = x.clone()
    x //= y
    return x


def _attention_fn(q, k, v, scale=True):
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1)
    if scale:
        scores = scores / (d_k**0.5)
    attn = scores.softmax(dim=-1)
    return attn @ v


_PATTERN_TOL = {
    "attn_scaled_dot_product": (1e-2, 1e-1),
    # Encoder path adds transpose(1,2) after attention; compiled fp16 vs CPU can exceed 1e-2 abs
    # on ~0.4% of elements (softmax tails / small refs inflate rtol without loosening atol).
    "transformer_encoder_attention": (1e-1, 5e-1),
    "transformer_decoder_cross_attention": (1e-1, 1e-1),
    "vit_attention_cls_token": (1e-2, 1e-1),
    "pos_encoding_broadcast": (2e-3, 1e-2),
    # Pure transpose / view+transpose / transpose+contiguous+view.
    "vit_patch_transpose": (1e-3, 1e-2),
    "attn_multi_head_split": (1e-3, 1e-2),
    "attn_head_concat": (1e-3, 1e-2),
}


def _stick_splitting_read_param_sets():
    """``{case: (view, x)}`` for reads that split a stick."""
    reads = {
        "flat_8x65": ((8, 65), lambda a: a.reshape(-1)),
        "flat_2x3x65": ((2, 3, 65), lambda a: a.reshape(-1)),
        "flat_4x100": ((4, 100), lambda a: a.reshape(-1)),
        "split_1x4x800_to_1x4x5x160": ((1, 4, 800), lambda a: a.reshape(1, 4, 5, 160)),
        "merge_1x4x5x160_to_1x4x800": ((1, 4, 5, 160), lambda a: a.reshape(1, 4, 800)),
        "reshape_1x2x4x8x7_to_1x8x56": (
            (1, 2, 4, 8, 7),
            lambda a: a.reshape(1, 8, 56),
        ),
    }
    return {
        name: (view, cached_randn(shape, differentiation="ssr"))
        for name, (shape, view) in reads.items()
    }


def _pattern_param_sets():
    out = {}

    def pair(key, variant, *tensor_args):
        out[f"{key}_eager"] = (variant, "eager", *tensor_args)
        out[f"{key}_compiled"] = (variant, "compiled", *tensor_args)

    torch.manual_seed(0xAFFE)

    qa = cached_randn((2, 8, 128, 64), dtype=torch.float16, differentiation=1)
    ka = cached_randn((2, 8, 128, 64), dtype=torch.float16, differentiation=2)
    va = cached_randn((2, 8, 128, 64), dtype=torch.float16, differentiation=3)
    pair("pattern_scaled_dot_product", "attn_scaled_dot_product", qa, ka, va)

    pair(
        "pattern_multi_head_split",
        "attn_multi_head_split",
        cached_randn((2, 128, 512), dtype=torch.float16),
    )
    pair(
        "pattern_head_concat",
        "attn_head_concat",
        cached_randn((2, 8, 128, 64), dtype=torch.float16),
    )
    pair(
        "pattern_qkv_split",
        "attn_qkv_projection",
        cached_randn((2, 128, 3, 8, 64), dtype=torch.float16),
    )

    pair("pattern_encoder_attention", "transformer_encoder_attention", qa, ka, va)
    qd = cached_randn((2, 8, 64, 64), dtype=torch.float16, differentiation=10)
    kd = cached_randn((2, 8, 128, 64), dtype=torch.float16, differentiation=11)
    vd = cached_randn((2, 8, 128, 64), dtype=torch.float16, differentiation=12)
    pair(
        "pattern_decoder_cross_attention",
        "transformer_decoder_cross_attention",
        qd,
        kd,
        vd,
    )

    xpos = cached_randn((2, 128, 512), dtype=torch.float16)
    pos = cached_randn((128, 512), dtype=torch.float16)
    pair("pattern_pos_encoding_broadcast", "pos_encoding_broadcast", xpos, pos)

    pair(
        "pattern_vit_patch_transpose",
        "vit_patch_transpose",
        cached_randn((2, 196, 768), dtype=torch.float16),
    )
    qv = cached_randn((2, 12, 197, 64), dtype=torch.float16, differentiation=13)
    kv = cached_randn((2, 12, 197, 64), dtype=torch.float16, differentiation=14)
    vv = cached_randn((2, 12, 197, 64), dtype=torch.float16, differentiation=15)
    pair("pattern_vit_cls_attention", "vit_attention_cls_token", qv, kv, vv)
    return out


def _pattern_resolve(variant, args):
    a = args
    if variant == "attn_scaled_dot_product":
        q, k, v = a
        return (
            lambda q2, k2, v2: _attention_fn(q2, k2, v2, scale=True),
            (q, k, v),
        )
    if variant == "attn_multi_head_split":
        (x,) = a

        def _mhsplit(t):
            b, s, d_model = t.shape
            num_heads, d_k = 8, 64
            t2 = t.view(b, s, num_heads, d_k)
            return t2.transpose(1, 2)

        return _mhsplit, (x,)
    if variant == "attn_head_concat":
        (x,) = a

        def _concat(t):
            t2 = t.transpose(1, 2)
            b_, seq_len, heads, d_k = t2.shape
            return t2.contiguous().view(b_, seq_len, heads * d_k)

        return _concat, (x,)
    if variant == "attn_qkv_projection":
        (qkv,) = a

        def _split(qkv_tensor):
            p = qkv_tensor.permute(2, 0, 3, 1, 4)
            return p[0], p[1], p[2]

        return _split, (qkv,)
    if variant == "transformer_encoder_attention":
        q, k, v = a

        def _enc(q2, k2, v2):
            out = _attention_fn(q2, k2, v2, scale=False)
            return out.transpose(1, 2)

        return _enc, (q, k, v)
    if variant == "transformer_decoder_cross_attention":
        q, k, v = a
        return (
            lambda q2, k2, v2: _attention_fn(q2, k2, v2, scale=False),
            (q, k, v),
        )
    if variant == "pos_encoding_broadcast":
        x, p = a
        # Transpose to (batch, hidden, seq), add pos encoding in that space, then
        # transpose back — a real pattern where positional bias is applied channel-first.
        return (
            lambda t, u: (t.transpose(1, 2) + u.transpose(0, 1).unsqueeze(0)).transpose(
                1, 2
            ),
            (x, p),
        )
    if variant == "vit_patch_transpose":
        (x,) = a
        return lambda t: t.transpose(1, 2), (x,)
    if variant == "vit_attention_cls_token":
        q, k, v = a
        return (
            lambda q2, k2, v2: _attention_fn(q2, k2, v2, scale=True),
            (q, k, v),
        )
    raise ValueError(f"unknown transpose suite variant {variant}")


# Scope gate for fp32→fp16 proxy CPU refs (s390x/ppc64): param keys under
# TestOps.PARAMS[("test_large_matmul", "test_mm_relaxed")]. Shapes are derived
# from PARAMS after TestOps is defined so the allow-list cannot drift.
_TEST_LARGE_MATMUL_FP32_PROXY_PARAM_KEYS = frozenset(
    {
        "2d_M2048_K2048_N65536",
        "4d_B2_H2_M2048_K2048_N65536",
    }
)

# Populated from TestOps.PARAMS after the class body runs (see bottom of module).
_TEST_LARGE_MATMUL_FP32_PROXY_SHAPES = set()


def _derive_test_large_matmul_fp32_proxy_shapes(param_sets) -> set:
    missing = _TEST_LARGE_MATMUL_FP32_PROXY_PARAM_KEYS - param_sets.keys()
    if missing:
        raise RuntimeError(
            "test_large_matmul fp32-proxy param keys missing from "
            'TestOps.PARAMS[("test_large_matmul", "test_mm_relaxed")]: '
            f"{sorted(missing)}"
        )
    return {
        (tuple(param_sets[key][0].shape), tuple(param_sets[key][1].shape))
        for key in _TEST_LARGE_MATMUL_FP32_PROXY_PARAM_KEYS
    }


# Cached once: platform.machine() is stable for the process.
_ARCH_NEEDS_FP32_PROXY_CPU_REF = (
    platform.machine().lower().startswith(("s390x", "ppc64"))
)


def _arch_needs_fp32_proxy_cpu_ref() -> bool:
    return _ARCH_NEEDS_FP32_PROXY_CPU_REF


def _is_test_large_matmul_fp32_proxy_shape(a: torch.Tensor, b: torch.Tensor) -> bool:
    # Gated by tensor shapes only. Today these shapes are unique to test_large_matmul;
    # if another test_mm_relaxed case reused them on s390x/ppc64, it would also take
    # the fp32→fp16 CPU ref path. Intended coverage is _TEST_LARGE_MATMUL_FP32_PROXY_PARAM_KEYS.
    return (tuple(a.shape), tuple(b.shape)) in _TEST_LARGE_MATMUL_FP32_PROXY_SHAPES


def _build_fp32_proxy_cpu_refs(
    op,
    a: torch.Tensor,
    b: torch.Tensor,
    wrap=None,
) -> dict:
    """Build compare_with_cpu kwargs using fp32 execution + cast to input dtype.

    Run on fp32 CPU inputs and cast the result to the input dtype (typically fp16).
    Skips live fp16 CPU work that is extremely slow on s390x/ppc64. Spyre still
    runs on the original tensors.

    When ``wrap`` is None (TestOps), ``cpu_eager_result`` is ``op(a32, b32)``.
    When ``wrap`` is set (LX planning), ``cpu_eager_result`` is
    ``wrap(op_fp32_proxy)(a, b)`` to match ``compare_with_cpu(wrap(op), ...)``.

    Gate on arch + ``_is_test_large_matmul_fp32_proxy_shape`` before calling.

    Proxy gold for CI wall-time under ``test_mm_relaxed`` tolerances, not fp16-CPU
    parity vs x86.
    """

    def op_fp32_proxy(a, b):
        return op(a.float(), b.float()).to(dtype=a.dtype)

    kwargs = {}
    with torch.no_grad():
        if wrap is None:
            a32, b32 = a.float(), b.float()
            kwargs["cpu_eager_result"] = op(a32, b32).to(dtype=a.dtype)
            if bool(os.getenv("TEST_COMPARE_CPU_COMPILE")):
                out32 = _compile_and_run(op, (a32, b32), "cpu", compile=True)
                kwargs["cpu_compile_result"] = out32.to(dtype=a.dtype)
        else:
            kwargs["cpu_eager_result"] = wrap(op_fp32_proxy)(a, b)
    return kwargs


def _nonzero_pattern(shape, density, seed, dtype=torch.float16):
    """Non-zero integers in ``dtype`` at ``density`` of positions, zeros elsewhere.

    Integer values keep the counter exact; the zero pattern is what the scan
    depends on, so ``density`` 0 and 1 give the all-zero and all-non-zero cases.
    """
    g = torch.Generator().manual_seed(seed)
    vals = torch.randint(1, 100, shape, generator=g).to(dtype)
    keep = torch.rand(shape, generator=g) < density
    return torch.where(keep, vals, torch.zeros_like(vals))


def _pool_ramp(shape):
    """Positional ramp for pool tests: distinct neighbouring values (steps of
    7/64), so a window read from the wrong position or image changes the
    result.  Every value is k/64 with k < 1021, exact in fp16, so max pools
    compare exactly."""
    return ((torch.arange(math.prod(shape)) * 7 % 1021) / 64).reshape(shape).half()


def _sort_ties(shape, mod, dtype):
    # Repeats a few small integers so every row has ties (exercising stability)
    # and fp16 holds every value exactly.
    return (torch.arange(math.prod(shape)) * 7 % mod).reshape(shape).to(dtype)


def _sort_inf_input(dim, dtype=torch.float16):
    # One inf near the front of every line along the sort dim (67 is
    # unsplittable): +inf in half the lines, -inf in the rest.
    shape = (67, 16) if dim == 0 else (16, 67)
    x = (torch.arange(67 * 16) * 7 % 5).reshape(shape).to(dtype)
    lines = x.movedim(dim, -1)
    lines[:8, 0] = float("inf")
    lines[8:, 5] = float("-inf")
    return x


# topk, sort, argmax and argmin of an input that is staggered on the device. A cast
# between a 16-bit float and fp32 leaves the data in a staggered order (DL16_TO_FP32
# after an upcast, FP32_TO_DL16 after a downcast). Each case makes its input with
# such a cast, runs the op, and compares exactly with a stable CPU sort (or argmax)
# of the same values. Every value is a small integer, exact in fp16, bfloat16 (up to
# 256), DLFloat16 and fp32, so no tolerance is needed. A tag is "up", "down",
# "up_bf16" or "down_bf16": the cast direction, and the 16-bit side of it.
_STAG_BF16_EXACT_MAX = 256


def _stag_unique(shape, dim):
    """A random permutation of -n//2 .. n - n//2 - 1 along ``dim`` (float32)."""
    n = shape[dim]
    g = torch.Generator().manual_seed(math.prod(shape) + n)
    perm = torch.argsort(torch.rand(shape, generator=g), dim=dim)
    return (perm - n // 2).float()


def _stag_arg_input(shape, dim, kind, low):
    # A permutation of more than 256 integers is not exact in bfloat16.
    if kind == "unique" and not (
        low == torch.bfloat16 and shape[dim] > _STAG_BF16_EXACT_MAX
    ):
        return _stag_unique(shape, dim)
    return _sort_ties(shape, 11, torch.float32)


def _stag_prepare(x, mode, low):
    """(tensor for the device, host reference as the device sees it, cast).

    An fp16 infinity is +/-2**32 after the device fp16 -> fp32 cast, and an fp32
    infinity is NaN after the device fp32 -> fp16 cast (each measured on the cast
    alone, with no topk, sort or argmax), so the reference holds those values.
    """
    if mode == "up":
        src = x.to(low)
        ref = src.float()
        ref = torch.where(torch.isinf(ref), ref.sign() * DLFLOAT16_INF_SENTINEL, ref)
        return src, ref, lambda t: t.to(torch.float32)
    src = x.float()
    ref = torch.where(torch.isinf(src), float("nan"), src).to(low).float()
    return src, ref, lambda t: t.to(low)


def _stag_check(dev_v, dev_i, ref_in, dim, k, descending=True):
    """Compare ``(values, ids)`` with a stable sort of ``ref_in`` (float32, host).

    The message of a failure says which layer broke: VALUES (not the k largest),
    IDS (an id points at the wrong value), or TIE ORDER (right elements, equal
    values in another order; the device puts the lowest index first, as a stable
    sort does).
    """
    dev_v, dev_i = dev_v.cpu().float(), dev_i.cpu()
    n = ref_in.size(dim)
    sv, si = torch.sort(ref_in, dim=dim, descending=descending, stable=True)
    ref_v, ref_i = sv.narrow(dim, 0, k), si.narrow(dim, 0, k)
    assert dev_v.shape == ref_v.shape, f"SHAPE: {dev_v.shape} != {ref_v.shape}"
    assert torch.equal(
        torch.nan_to_num(dev_v, nan=7e30), torch.nan_to_num(ref_v, nan=7e30)
    ), "VALUES: the device did not return the expected values"
    assert int(dev_i.min()) >= 0 and int(dev_i.max()) < n, "IDS: an id is out of range"
    gathered = torch.gather(ref_in, dim, dev_i)
    wrong = (gathered != ref_v) & ~(gathered.isnan() & ref_v.isnan())
    assert not wrong.any(), (
        f"IDS: {int(wrong.sum())}/{wrong.numel()} ids point at a value that is not "
        "the value returned for that rank"
    )
    assert torch.equal(dev_i, ref_i), (
        f"TIE ORDER: {int((dev_i != ref_i).sum())}/{ref_i.numel()} ids differ from "
        "the stable order"
    )


def _stag_topk_param_sets():
    """(x, mode, dim, k, low, scale) per case."""
    sets = {}

    def add(tag, name, x, dim, k, scale=False):
        low = torch.bfloat16 if tag.endswith("bf16") else torch.float16
        sets[f"{tag}_{name}"] = (x, tag.split("_")[0], dim, k, low, scale)

    # The shapes of #5856: one stick per core, rows <= 32, and more. The multiply by
    # 2 adds a pointwise op after the cast.
    for name, shape, k in (
        ("12x128", (12, 128), 8),
        ("64x128", (64, 128), 8),
        ("4x64x128", (4, 64, 128), 4),
        ("64x100_unaligned", (64, 100), 8),
        ("4x64x100_unaligned", (4, 64, 100), 8),
    ):
        for tag in ("up", "down"):
            add(tag, f"{name}_k{k}", _stag_unique(shape, -1), -1, k, scale=True)
    # The same dims as the sort cases, with unique values or with ties.
    for name, shape, dim in (
        ("2d_dim0_asc", (8, 64), 0),
        ("2d_ties_dim0", (128, 64), 0),
        ("3d_ties_dim1", (2, 16, 64), 1),
        ("2d_size1_dim0", (1, 64), 0),
        ("1d_ties", (64,), 0),
        ("1d_unsplittable", (35,), 0),
        ("2d_ties_last_dim_w60", (16, 60), 1),
        ("2d_ties_dim1_desc", (8, 64), 1),
        ("2d_ties_unsplittable_n127_last_dim", (16, 127), 1),
        ("2d_ties_peeling_n165_dim0_desc", (165, 32), 0),
        ("stick_dim_peeling", (16, 192), 1),
        ("2d_dim0_n999", (999, 32), 0),
        ("2d_dim0_n1024", (1024, 32), 0),
        ("2d_dim0_n1024_c64", (1024, 64), 0),
        ("1d_n999", (999,), 0),
        ("1d_n1024", (1024,), 0),
    ):
        if "ties" in name:
            mod = 3 if "3d" in name else (7 if "dim0" in name else 5)
            x = _sort_ties(shape, mod, torch.float32)
        else:
            x = _stag_unique(shape, dim)
        for tag in ("up", "down"):
            add(tag, name, x, dim, min(8, shape[dim]))
    # One infinity per line: +inf in 8 lines, -inf in the others.
    for dim in (0, 1):
        x = _sort_inf_input(dim, torch.float32)
        for tag in ("up", "down"):
            add(tag, f"inf_dim{dim}", x, dim, 8)
    # bfloat16 is exact for integers up to 256 and its topk index only up to 256.
    for name, shape, dim in (
        ("2d_12x128", (12, 128), 1),
        ("2d_64x128", (64, 128), 1),
        ("2d_64x100_unaligned", (64, 100), 1),
        ("3d_4x64x128", (4, 64, 128), 2),
        ("3d_4x64x100_unaligned", (4, 64, 100), 2),
        ("2d_dim0_asc", (8, 64), 0),
        ("2d_dim0_n200", (200, 32), 0),
        ("1d_64", (64,), 0),
        ("1d_unsplittable_35", (35,), 0),
    ):
        for tag in ("up_bf16", "down_bf16"):
            add(tag, name, _stag_unique(shape, dim), dim, min(8, shape[dim]))
    for tag in ("up_bf16", "down_bf16"):
        add(tag, "ties_16x128", _sort_ties((16, 128), 5, torch.float32), 1, 8)
        # Past the bfloat16 index limit: "down" is ranked in float32 by spyre_topk.
        add(
            tag, "past_index_limit_8x512", _sort_ties((8, 512), 11, torch.float32), 1, 8
        )
    return sets


def _stag_sort_param_sets():
    """(x, mode, dim, descending, low) per case, and the cases that do not pass.

    Returns the sets, the cases the backend compiler rejects, and the cases that
    return wrong values.
    """
    sets, backend_chunk, nan_first = {}, [], []

    def add(tag, name, x, dim, descending):
        low = torch.bfloat16 if tag.endswith("bf16") else torch.float16
        sets[f"{tag}_{name}"] = (x, tag.split("_")[0], dim, descending, low)

    # (name, input, dim, descending), run up and down.
    for name, x, dim, descending in (
        ("2d_dim0_asc", _stag_unique((8, 64), 0), 0, False),
        ("2d_ties_dim0", _sort_ties((128, 64), 7, torch.float32), 0, False),
        ("3d_ties_dim1", _sort_ties((2, 16, 64), 3, torch.float32), 1, False),
        ("2d_size1_dim0", _stag_unique((1, 64), 1), 0, False),
        ("1d_ties", _sort_ties((64,), 4, torch.float32), 0, False),
        ("2d_ties_last_dim_w60", _sort_ties((16, 60), 5, torch.float32), 1, False),
        ("2d_ties_dim1_desc", _sort_ties((8, 64), 5, torch.float32), 1, True),
        ("2d_dim0_n1024", _sort_ties((1024, 32), 11, torch.float32), 0, False),
        ("2d_dim0_n1024_c64", _sort_ties((1024, 64), 11, torch.float32), 0, False),
        ("1d_n1024", _sort_ties((1024,), 11, torch.float32), 0, False),
    ):
        for tag in ("up", "down"):
            add(tag, name, x, dim, descending)
    stick_peel = _sort_ties((16, 192), 11, torch.float32)
    n165 = _sort_ties((165, 32), 11, torch.float32)
    n999 = _sort_ties((999, 32), 11, torch.float32)
    n127 = _sort_ties((16, 127), 5, torch.float32)
    for tag in ("up", "down"):
        add(tag, "stick_dim_peeling", stick_peel, 1, False)
        add(tag, "2d_ties_peeling_n165_dim0_desc", n165, 0, True)
        add(tag, "2d_dim0_n999", n999, 0, False)
        add(tag, "2d_ties_unsplittable_n127_last_dim", n127, 1, False)
        # 1-D sorts that need padding: the pad of a staggered input to a size-1 stick
        # is shuffled back to STANDARD first (compute_restickify_needed).
        add(tag, "1d_unsplittable", _stag_unique((35,), 0), 0, False)
        add(tag, "1d_n999", _sort_ties((999,), 11, torch.float32), 0, False)
    # n=999 pads to 1024, past TOPK_MAX_K, so the pad is followed by the peel. The up
    # case fails in dbo-opt; the down case compiles. Why they differ is not known.
    # TODO(#7214): when the backend accepts it, drop this and let the case pass.
    backend_chunk.append("up_1d_n999")
    add("up", "inf_dim0", _sort_inf_input(0, torch.float32), 0, False)
    add("up", "inf_dim1", _sort_inf_input(1, torch.float32), 1, False)
    # The fp32 -> fp16 cast turns the infinities into NaN, and an ascending fp16 sort
    # puts a NaN first where torch puts it last. The same sort fails with no cast and
    # no stagger (a STANDARD fp16 input with a NaN), so this is not a staggered bug.
    # See #7012.
    add("down", "inf_dim0", _sort_inf_input(0, torch.float32), 0, False)
    nan_first.append("down_inf_dim0")
    add("down", "inf_dim1", _sort_inf_input(1, torch.float32), 1, False)
    nan_first.append("down_inf_dim1")
    # bfloat16 on the 16-bit side. A sort dim past 256 is ranked in float32.
    for name, x, dim, descending in (
        ("2d_dim0", _sort_ties((128, 64), 7, torch.float32), 0, False),
        ("2d_dim1_desc", _sort_ties((8, 64), 5, torch.float32), 1, True),
        ("3d_dim1", _sort_ties((2, 16, 64), 3, torch.float32), 1, False),
        ("1d", _sort_ties((64,), 4, torch.float32), 0, False),
        ("last_dim_w60", _sort_ties((16, 60), 5, torch.float32), 1, False),
        ("past_index_limit", _sort_ties((257, 8), 11, torch.float32), 0, False),
        ("wide_last_dim", _sort_ties((8, 512), 11, torch.float32), 1, False),
    ):
        for tag in ("up_bf16", "down_bf16"):
            add(tag, name, x, dim, descending)
    return sets, backend_chunk, nan_first


def _stag_arg_param_sets():
    """(x, mode, dim, low, keepdim, scale) per case, and the cases that are rejected."""
    sets, rejected = {}, []

    def add(tag, name, shape, dim, kind, keepdim=False, scale=False, x=None):
        low = torch.bfloat16 if tag.endswith("bf16") else torch.float16
        if x is None:
            x = _stag_arg_input(shape, dim, kind, low)
        sets[f"{tag}_{name}"] = (x, tag.split("_")[0], dim, low, keepdim, scale)

    # The shapes of #5856, reduced along the last dim.
    for name, shape in (
        ("12x128", (12, 128)),
        ("8x256", (8, 256)),
        ("64x128", (64, 128)),
        ("4x64x128", (4, 64, 128)),
        ("64x100_unaligned", (64, 100)),
        ("4x64x100_unaligned", (4, 64, 100)),
    ):
        for tag in ("up", "down"):
            add(tag, name, shape, -1, "unique", scale=True)
    for name, shape in (("12x128", (12, 128)), ("64x100_unaligned", (64, 100))):
        for tag in ("up_bf16", "down_bf16"):
            add(tag, name, shape, -1, "unique", scale=True)
    for name, shape, dim, kind in (
        ("2d_dim0_unique", (8, 64), 0, "unique"),
        ("2d_ties_dim0", (128, 64), 0, "ties"),
        ("3d_ties_dim1", (2, 16, 64), 1, "ties"),
        ("2d_size1_dim0", (1, 64), 0, "unique"),
        ("1d_ties", (64,), 0, "ties"),
        ("1d_unsplittable", (35,), 0, "unique"),
        ("2d_ties_last_dim_w60", (16, 60), 1, "ties"),
        ("2d_ties_dim1", (8, 64), 1, "ties"),
        ("2d_ties_unsplittable_n127_last_dim", (16, 127), 1, "ties"),
        ("2d_ties_peeling_n165_dim0", (165, 32), 0, "ties"),
        ("stick_dim_16x192", (16, 192), 1, "ties"),
        ("2d_dim0_n999", (999, 32), 0, "unique"),
        ("2d_dim0_n1024", (1024, 32), 0, "unique"),
        ("2d_dim0_n1024_c64", (1024, 64), 0, "unique"),
        ("1d_n999", (999,), 0, "unique"),
        ("1d_n1024", (1024,), 0, "unique"),
    ):
        for tag in ("up", "down"):
            add(tag, name, shape, dim, kind)
    # A dim past 1024 is ranked in chunks, with and without a tail. On a staggered
    # upcast with a tail the chunk hint splits by fp32 sticks (32 elements) but the
    # tensor is counted in stick pairs (16 of them in 1024 elements), so the work
    # division rejects it ("size=16 is not evenly divisible by split=32").
    # TODO(#7215): fix the chunk hint of a DL16_TO_FP32 tensor. Then the tail cases
    # must become positive tests: remove them from expect_raise.
    for name, shape, upcast_rejected in (
        ("2d_last_n2048_chunks", (8, 2048), False),
        ("2d_last_n1025_tail", (8, 1025), True),
    ):
        for tag in ("up", "down", "up_bf16", "down_bf16"):
            add(tag, name, shape, 1, "ties")
            if upcast_rejected and tag.startswith("up"):
                rejected.append(f"{tag}_{name}")
    for tag in ("up", "down_bf16"):
        for keepdim in (False, True):
            add(tag, f"keepdim{int(keepdim)}_16x100", (16, 100), 1, "unique", keepdim)
    # dim=None ranks the tensor as rows of its last long dim.
    for tag in ("up", "down"):
        add(
            tag, "dim_none_1x256", (1, 256), None, "unique", x=_stag_unique((1, 256), 1)
        )
    for dim in (0, 1):
        for tag in ("up", "down", "up_bf16"):
            add(
                tag,
                f"inf_dim{dim}",
                None,
                dim,
                None,
                x=_sort_inf_input(dim, torch.float32),
            )
    return sets, rejected


_STAG_TOPK_SETS = _stag_topk_param_sets()
(
    _STAG_SORT_SETS,
    _STAG_SORT_BACKEND_CHUNK,
    _STAG_SORT_NAN_FIRST,
) = _stag_sort_param_sets()
_STAG_ARG_SETS, _STAG_ARG_REJECTED = _stag_arg_param_sets()


# torch.sort cases as (make_input(dtype), dim, descending). Each runs in fp16 and
# fp32 (names suffixed _fp16 / _fp32): see _SORT_DTYPES and test_sort_cpu.
_SORT_DTYPES = ((torch.float16, "fp16"), (torch.float32, "fp32"))
_SORT_CASES = {
    # Random columns, so each column's indices differ and a permuted readback
    # is caught.
    "2d_dim0_asc": (
        lambda dt: unique_randn_along_dim((8, 64), dim=0, dtype=dt),
        0,
        False,
    ),
    "2d_ties_dim0": (lambda dt: _sort_ties((128, 64), 7, dt), 0, False),
    "3d_ties_dim1": (lambda dt: _sort_ties((2, 16, 64), 3, dt), 1, False),
    "2d_size1_dim0": (
        lambda dt: unique_randn_along_dim((1, 64), dim=1, dtype=dt),
        0,
        False,
    ),
    "1d_ties": (lambda dt: _sort_ties((64,), 4, dt), 0, False),
    # n=35 cannot be split across cores, so spyre_topk pads it with -inf.
    "1d_unsplittable": (
        lambda dt: unique_randn_along_dim((35,), dim=0, dtype=dt),
        0,
        False,
    ),
    # Sort along the stick dim, width not a whole number of sticks.
    "2d_ties_last_dim_w60": (lambda dt: _sort_ties((16, 60), 5, dt), 1, False),
    "2d_ties_dim1_desc": (lambda dt: _sort_ties((8, 64), 5, dt), 1, True),
    # Sort-dim size topk can't split across cores: padded to the next size
    # that can (127 -> 128).
    "2d_ties_unsplittable_n127_last_dim": (
        lambda dt: _sort_ties((16, 127), 5, dt),
        1,
        False,
    ),
    # Sort dims over TOPK_MAX_K (128): spyre_topk peels them in chunks of 128.
    # 165 is rounded up to 256 (the input back-padded with -inf), peels as
    # 128 + 128, and is narrowed back to 165.
    "2d_ties_peeling_n165_dim0_desc": (
        lambda dt: _sort_ties((165, 32), 11, dt),
        0,
        True,
    ),
    "stick_dim_peeling": (lambda dt: _sort_ties((16, 192), 11, dt), 1, False),
    # The pad for an unsplittable sort dim is -inf in topk's key space and sits
    # at the back, so it loses every tie with a real +-inf element. The indices
    # show it: a pad winning a tie would put an index past the end.
    "unsplittable_with_inf_dim0": (lambda dt: _sort_inf_input(0, dt), 0, False),
    "unsplittable_with_inf_dim1": (lambda dt: _sort_inf_input(1, dt), 1, False),
}

# keep_by_index / mask_by_index cases, as (shape, k, dim, fill value). Each runs
# in fp16 (plain names) and fp32 (names suffixed _fp32) - see _masking_ops_params.
_MASKING_OPS_CASES = {
    # 1-D
    "1d_aligned": ((64,), 8, 0, -1.0),
    "1d_unaligned": ((67,), 8, 0, 0.0),
    "1d_small": ((32,), 4, 0, -1.0),
    # Stick-aligned
    "2d_aligned_dim0": ((64, 128), 8, 0, -1.0),
    "3d_aligned_dim0": ((64, 64, 128), 2, 0, 0.0),
    "4d_aligned_dim2": ((2, 4, 64, 64), 16, 2, -1.0),
    # Unaligned.
    "2d_dim0": ((67, 256), 8, 0, -1.0),
    "2d_dim1": ((256, 64), 12, 1, -1.0),
    "3d_dim0": ((67, 71, 256), 2, 0, 0.0),
    "4d_dim0": ((6, 17, 7, 64), 2, 0, -1.0),
    "4d_dim2": ((6, 17, 64, 64), 16, 2, 0.0),
    # Other fill values
    "2d_aligned_dim0_fill_neginf": ((64, 128), 8, 0, float("-inf")),
    "2d_dim0_fill_neginf": ((67, 256), 8, 0, float("-inf")),
    "2d_aligned_dim0_fill_pos": ((64, 128), 8, 0, 5.0),
    "2d_dim0_fill_pos": ((67, 256), 8, 0, 5.0),
}


def _masking_ops_params(dtype):
    """Param sets for _MASKING_OPS_CASES, with values generated in ``dtype``."""
    suffix = {torch.float16: "", torch.float32: "_fp32"}[dtype]
    return {
        f"{name}{suffix}": (
            unique_randn_along_dim(shape, dim=dim, dtype=dtype),
            k,
            dim,
            fill,
        )
        for name, (shape, k, dim, fill) in _MASKING_OPS_CASES.items()
    }


def _sparse_randn(shape, dtype=torch.float16, zero_col=None, dim=0):
    """Random tensor with ~half zeros and values of both signs.

    ``dim`` is the dim a count op reduces over. If ``zero_col`` is given, the
    slice at that index along another axis (the last, or the first if ``dim`` is
    the last) is all zero, so every reduction over ``dim`` there counts zero.
    Built with ``torch.where`` so the cached inputs are never mutated.
    """
    values = cached_randn(shape, differentiation="sparse_values", dtype=dtype)
    keep = cached_randn(shape, differentiation="sparse_mask", dtype=dtype) > 0
    out = torch.where(keep, values, torch.zeros_like(values))
    if zero_col is not None:
        ndim = len(shape)
        axis = 0 if dim % ndim == ndim - 1 else ndim - 1
        out = out.clone()
        out.select(axis, zero_col).zero_()
    return out


def _histc_counted_on_cpu(caught):
    """Whether the recorded warnings show histc's CPU fallback (spyre::histc_cpu)."""
    return any(
        issubclass(w.category, FallbackWarning) and "histc_cpu" in str(w.message)
        for w in caught
    )


def _linear_of_kn(x, y):
    """``F.linear`` with the weight given as ``[K, N]``, as a matmul's ``y``."""
    return F.linear(x, y.transpose(-1, -2).contiguous())


def _upcast_matmul(x, y):
    return x.float() @ y.float()


def _mm_fp32_out(x, y):
    return torch.mm(x, y, out_dtype=torch.float32)


def _bmm_fp32_out(x, y):
    return torch.bmm(x, y, out_dtype=torch.float32)


class TestOps(unittest.TestCase, metaclass=ParameterizedTestMeta):
    torch.manual_seed(0xAFFE)  # seeds cached_randn/cached_xavier calls in PARAMS below

    def setUp(self):
        super().setUp()
        torch.manual_seed(0xAFFE)

    # Define parameter sets for each base test method
    # If parameterized, the base test method will not be invoked
    # The test methods that are not parameterized will be invoked
    # as usual (i.e. no change in their behaviors)
    # If using unittest.skip decorator on a base function that is
    # parameterized, the parameterized functions are skipped too
    # See utils_inductor.py for more details.
    PARAMS = {
        (
            "test_sqrt",
            "test_unary_op",
        ): {
            "ops_dict": {
                "sqrt": torch.sqrt,  # undefined for negative input
            },
            "param_sets": {
                "1d_abs": (cached_randn((64,), abs=True),),
                "2d_abs": (cached_randn((67, 256), abs=True),),
            },
        },
        (
            "test_rsqrt",
            "test_unary_op",
        ): {
            "ops_dict": {
                "rsqrt": torch.rsqrt,  # undefined for zero or negative input
            },
            "param_sets": {
                "1d_abs_nz": (cached_randn((64,), abs=True) + FP16_EPS,),
                "2d_abs_nz": (cached_randn((67, 256), abs=True) + FP16_EPS,),
                # Intentionally FP32_EPS (1.19e-7), not FP16_EPS: in fp16 this is
                # ~2 subnormal steps, so the case covers rsqrt on subnormal inputs.
                "4d_abs_nz": (cached_randn((8, 64, 128, 128), abs=True) + FP32_EPS,),
                "5d_abs_nz": (cached_randn((1, 2, 3, 4, 5), abs=True) + FP16_EPS,),
                "4d_zero": (torch.zeros((8, 64, 128, 128), dtype=torch.float16),),
                "4d_nan": (
                    torch.full((2, 3, 4, 5), float("nan"), dtype=torch.float16),
                ),
                "5d_ones": (torch.ones((1, 2, 3, 4, 5), dtype=torch.float16),),
                "5d_neg": (-cached_randn((1, 2, 3, 4, 5), dtype=torch.float16).abs(),),
                "5d_inf": (
                    torch.full((1, 2, 3, 4, 5), float("inf"), dtype=torch.float16),
                ),
                "4d_inf": (
                    torch.full((8, 64, 128, 128), float("inf"), dtype=torch.float16),
                ),
            },
            "expect_fail": {
                "rsqrt_4d_zero": "torch.rsqrt generates incorrect result(#707)",
                "rsqrt_4d_nan": "torch.rsqrt generates incorrect result(#707)",
            },
        },
        (
            "test_sqrt_fp32",
            "test_unary_op",
        ): {
            "ops_dict": {
                "sqrt": torch.sqrt,  # undefined for negative input
            },
            "param_sets": {
                "1d_abs_fp32": (cached_randn((64,), abs=True, dtype=torch.float32),),
                "2d_abs_fp32": (
                    cached_randn((67, 256), abs=True, dtype=torch.float32),
                ),
                "3d_abs_fp32": (
                    cached_randn((32, 64, 128), abs=True, dtype=torch.float32),
                ),
            },
        },
        (
            "test_rsqrt_fp32",
            "test_unary_op",
        ): {
            "ops_dict": {
                "rsqrt": torch.rsqrt,  # undefined for zero or negative input
            },
            "param_sets": {
                "1d_abs_nz_fp32": (
                    cached_randn((64,), abs=True, dtype=torch.float32) + FP32_EPS,
                ),
                "2d_abs_nz_fp32": (
                    cached_randn((67, 256), abs=True, dtype=torch.float32) + FP32_EPS,
                ),
                "3d_abs_nz_fp32": (
                    cached_randn((32, 64, 128), abs=True, dtype=torch.float32)
                    + FP32_EPS,
                ),
            },
        },
        (
            "test_log",
            "test_log_op",
        ): {
            "ops_dict": {
                "log": torch.log,  # undefined for zero or negative input
            },
            "param_sets": {
                "1d_abs_nz": (cached_randn((64,), abs=True) + FP16_EPS,),
                "2d_abs_nz": (cached_randn((67, 256), abs=True) + FP16_EPS,),
                "1d_aligned_256": (cached_randn((256,), abs=True) + FP16_EPS,),
                "2d_pad_shape": (
                    cached_randn((67, 256), abs=True, differentiation="log_2d")
                    + FP16_EPS,
                ),
                "3d": (cached_randn((67, 71, 256), abs=True) + FP16_EPS,),
                "4d": (cached_randn((7, 12, 32, 64), abs=True) + FP16_EPS,),
                "1d_unaligned": (cached_randn((67,), abs=True) + FP16_EPS,),
                "2d_pad": (cached_randn((63, 129), abs=True) + FP16_EPS,),
                "3d_pad": (cached_randn((3, 7, 9), abs=True) + FP16_EPS,),
                "tiny_vals": (
                    cached_randn((64,), abs=True, differentiation="log_tiny") * FP16_EPS
                    + FP16_EPS,
                ),
                "near_one": (
                    torch.ones((64,), dtype=torch.float16)
                    + cached_randn((64,), differentiation="log_near_one") * 0.1,
                ),
                "large_vals": (
                    torch.full(
                        (64,), torch.finfo(torch.float16).max, dtype=torch.float16
                    ),
                ),
                "ones": (torch.ones((256,), dtype=torch.float16),),
                "negative_vals": (
                    -cached_randn((64,), abs=True, differentiation="log_neg")
                    - FP16_EPS,
                ),
                "zero_val": (torch.zeros((64,), dtype=torch.float16),),
                "5d_abs_nz": (cached_randn((2, 3, 4, 8, 8), abs=True) + FP16_EPS,),
                "5d_fp16_eps": (
                    torch.zeros((1, 1, 1, 1, 1), dtype=torch.float16) + FP16_EPS,
                ),
                "5d_ones": (torch.ones((2, 3, 4, 8, 8), dtype=torch.float16),),
                "5d_neg": (-cached_randn((2, 3, 4, 8, 8), dtype=torch.float16).abs(),),
                "5d_nan": (
                    torch.full((1, 1, 2, 2, 3), float("nan"), dtype=torch.float16),
                ),
            },
        },
        (
            "test_log_fp32",
            "test_log_op",
        ): {
            "ops_dict": {
                "log": torch.log,
            },
            "param_sets": {
                "1d_abs_nz_fp32": (
                    cached_randn((64,), abs=True, dtype=torch.float32) + FP32_EPS,
                ),
                "2d_abs_nz_fp32": (
                    cached_randn((67, 256), abs=True, dtype=torch.float32) + FP32_EPS,
                ),
                "3d_abs_nz_fp32": (
                    cached_randn((32, 64, 128), abs=True, dtype=torch.float32)
                    + FP32_EPS,
                ),
                "ones_fp32": (torch.ones((256,), dtype=torch.float32),),
                "tiny_vals_fp32": (
                    cached_randn(
                        (64,),
                        abs=True,
                        differentiation="log_tiny_fp32",
                        dtype=torch.float32,
                    )
                    * FP32_EPS
                    + FP32_EPS,
                ),
                "negative_vals_fp32": (
                    -cached_randn(
                        (64,),
                        abs=True,
                        differentiation="log_neg_fp32",
                        dtype=torch.float32,
                    )
                    - FP32_EPS,
                ),
                "zero_val_fp32": (torch.zeros((64,), dtype=torch.float32),),
            },
        },
        (
            "test_log_int",
            "test_log_op",
        ): {
            "ops_dict": {
                "log": torch.log,
            },
            "param_sets": {
                "1d_int32": (torch.randint(1, 100, (256,), dtype=torch.int32),),
                "2d_int32": (torch.randint(1, 100, (67, 256), dtype=torch.int32),),
                "3d_int32": (torch.randint(1, 100, (3, 7, 64), dtype=torch.int32),),
                "int32_ones": (torch.ones((256,), dtype=torch.int32),),
                "int32_large": (
                    torch.full((256,), torch.iinfo(torch.int32).max, dtype=torch.int32),
                ),
                "1d_int64": (torch.randint(1, 100, (256,), dtype=torch.int64),),
                "2d_int64": (torch.randint(1, 100, (67, 256), dtype=torch.int64),),
                "3d_int64": (torch.randint(1, 100, (3, 7, 64), dtype=torch.int64),),
                "int64_ones": (torch.ones((256,), dtype=torch.int64),),
            },
        },
        (
            "test_log1p_fp32",
            "test_log1p_op",
        ): {
            "ops_dict": {
                "log1p": torch.log1p,
            },
            "param_sets": {
                "2d_near_zero": (cached_randn((67, 256), dtype=torch.float32) * 0.01,),
                "3d_pad_near_zero": (
                    cached_randn((3, 7, 9), dtype=torch.float32) * 0.01,
                ),
                "tiny": (
                    cached_randn(
                        (64,), differentiation="log1p_tiny", dtype=torch.float32
                    )
                    * 1e-20,
                ),
                "wide": (
                    cached_randn(
                        (256,), differentiation="log1p_wide", dtype=torch.float32
                    )
                    * 4,
                ),
                "near_minus_one": (
                    cached_randn(
                        (64,),
                        abs=True,
                        differentiation="log1p_near_minus_one",
                        dtype=torch.float32,
                    )
                    * 1e-3
                    - 1,
                ),
                "large": (
                    cached_randn(
                        (64,),
                        abs=True,
                        differentiation="log1p_large",
                        dtype=torch.float32,
                    )
                    * 1e30,
                ),
                "special": (
                    torch.tensor(
                        [0.0, -0.0, -1.0, -1.5, -math.inf, math.inf, math.nan, 3e38],
                        dtype=torch.float32,
                    ),
                ),
            },
        },
        (
            "test_log1p_fp16",
            "test_log1p_op",
        ): {
            "ops_dict": {
                "log1p": torch.log1p,
            },
            # Rounded through bfloat16 so that the inputs are exact in DLFloat16 too.
            "param_sets": {
                "2d_near_zero_fp16": (
                    (cached_randn((67, 256), differentiation="log1p_2d_fp16") * 0.01)
                    .bfloat16()
                    .half(),
                ),
                "3d_pad_fp16": (
                    (cached_randn((3, 7, 9), differentiation="log1p_3d_fp16") * 0.1)
                    .bfloat16()
                    .half(),
                ),
                "tiny_fp16": (
                    (cached_randn((64,), differentiation="log1p_tiny_fp16") * 1e-4)
                    .bfloat16()
                    .half(),
                ),
                # In the domain, so that the sum over dim 0 in the LX reduction
                # copy is finite and compares values, not NaN.
                "wide_fp16": (
                    (
                        cached_randn(
                            (256,), abs=True, differentiation="log1p_wide_fp16"
                        )
                        * 4
                        - 0.99
                    )
                    .bfloat16()
                    .half(),
                ),
                "near_minus_one_fp16": (
                    torch.arange(1, 65, dtype=torch.float16) / 256 - 1,
                ),
                "large_fp16": (
                    (
                        cached_randn(
                            (64,), abs=True, differentiation="log1p_large_fp16"
                        )
                        * 1e4
                    )
                    .bfloat16()
                    .half(),
                ),
                # No +inf: DLFloat16 holds it as its largest value, so log1p(+inf)
                # is finite on device, as log(+inf) is. The row of zeros keeps
                # each value in its own column of the LX reduction copy's sum over
                # dim 0, so a NaN does not hide the other columns.
                "special_fp16": (
                    torch.tensor(
                        [
                            [0.0, -0.0, -1.0, -1.5, -math.inf, math.nan],
                            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        ],
                        dtype=torch.float16,
                    ),
                ),
            },
        },
        (
            "test_pointwise_unary_op",
            "test_unary_op",
        ): {
            "ops_dict": POINTWISE_UNARY_OPS_DICT,
            "param_sets": make_param_dict(
                [
                    ((256,),),
                    ((67, 256),),
                    ((67, 71, 256),),
                ]
            ),
        },
        (
            "test_5d_neg",
            "test_unary_op",
        ): {
            "ops_dict": {
                "neg": torch.neg,
            },
            "param_sets": make_param_dict(
                [
                    ((2, 5, 4, 3, 6),),
                ]
            ),
        },
        (
            "test_cos_sin",
            "test_unary_op",
        ): {
            "ops_dict": {
                "cos": torch.cos,
                "sin": torch.sin,
            },
            "param_sets": {
                "5d_pi_by_2": (
                    torch.full((2, 5, 4, 3, 6), torch.pi / 2, dtype=torch.float32),
                ),
                "5d_pi": (
                    torch.full((1, 1, 4, 16, 16), torch.pi, dtype=torch.float32),
                ),
                "5d_3pi_by2": (
                    torch.full(
                        (1, 1, 4, 16, 16), torch.pi * 3 / 2, dtype=torch.float32
                    ),
                ),
                "5d_2pi": (
                    torch.full((2, 3, 8, 32, 32), torch.pi * 2, dtype=torch.float32),
                ),
                "5d_zeros": (torch.zeros((1, 1, 1, 1, 1)),),
                "5d_neg": (
                    -cached_randn((1, 3, 1, 64, 64), dtype=torch.float32).abs(),
                ),
                "5d_nan": (
                    torch.full((2, 3, 4, 5, 6), float("nan"), dtype=torch.float16),
                ),
                "5d_inf": (
                    torch.full((1, 1, 4, 4, 4), float("inf"), dtype=torch.float32),
                ),
            },
        },
        (
            "test_pointwise_binary_op",
            "test_binary_op",
        ): {
            "ops_dict": POINTWISE_BINARY_OPS_DICT,
            "param_sets": make_param_dict(
                [
                    ((256,),) * 2,
                    ((67, 256),) * 2,
                    ((67, 71, 256),) * 2,
                    ((7, 12, 32, 64),) * 2,
                    # broadcasting case
                    ((2880,), (1, 11, 2880)),
                ]
            ),
        },
        # The second operand has no zeros: a device division by zero gives NaN
        # for int32 and int64 alike, where torch gives +-inf.
        (
            "test_pointwise_binary_op_int32",
            "test_binary_op",
        ): {
            "ops_dict": POINTWISE_BINARY_OPS_DICT,
            "param_sets": {
                "1d": (
                    torch.randint(-100, 100, (256,), dtype=torch.int32),
                    torch.randint(1, 100, (256,), dtype=torch.int32),
                ),
                "2d_stick_bcast": (
                    torch.randint(-100, 100, (67, 1), dtype=torch.int32),
                    torch.randint(1, 100, (67, 256), dtype=torch.int32),
                ),
                "3d": (
                    torch.randint(-100, 100, (67, 71, 256), dtype=torch.int32),
                    -torch.randint(1, 100, (67, 71, 256), dtype=torch.int32),
                ),
            },
        },
        (
            "test_pointwise_binary_op_int64",
            "test_binary_op",
        ): {
            "ops_dict": POINTWISE_BINARY_OPS_DICT,
            "param_sets": {
                "1d": (
                    torch.randint(-100, 100, (256,), dtype=torch.int64),
                    torch.randint(-100, 100, (256,), dtype=torch.int64),
                ),
                "1d_bcast": (
                    torch.randint(-100, 100, (1,), dtype=torch.int64),
                    torch.randint(-100, 100, (256,), dtype=torch.int64),
                ),
                "2d": (
                    torch.randint(-100, 100, (67, 256), dtype=torch.int64),
                    torch.randint(-100, 100, (67, 256), dtype=torch.int64),
                ),
                "2d_batch_bcast": (
                    torch.randint(-100, 100, (1, 256), dtype=torch.int64),
                    torch.randint(-100, 100, (67, 256), dtype=torch.int64),
                ),
                "2d_stick_bcast": (
                    torch.randint(-100, 100, (67, 1), dtype=torch.int64),
                    torch.randint(-100, 100, (67, 256), dtype=torch.int64),
                ),
                "3d": (
                    torch.randint(-100, 100, (67, 71, 256), dtype=torch.int64),
                    torch.randint(-100, 100, (67, 71, 256), dtype=torch.int64),
                ),
            },
        },
        # Large-value int64 add/mul (physically IEEE_INT32 on device):
        # same _FIRST_INT32_BEYOND_FP32 boundary proof for the int64 native path.
        # test_binary_op compares integer results exactly (atol=0, rtol=0), so
        # an fp32 round-trip (e.g. 2**24 + 1 + 1) fails these cases.
        (
            "test_native_int64_large_values",
            "test_binary_op",
        ): {
            "ops_dict": _NATIVE_INT32_OPS_DICT,
            "param_sets": {
                "1d_int64": (
                    torch.full((256,), _FIRST_INT32_BEYOND_FP32, dtype=torch.int64),
                    torch.full((256,), 1, dtype=torch.int64),
                ),
                "2d_int64": (
                    torch.full((67, 256), _FIRST_INT32_BEYOND_FP32, dtype=torch.int64),
                    torch.full((67, 256), 1, dtype=torch.int64),
                ),
                "1d_int64_mul_large_both": (
                    torch.full((256,), _FIRST_INT32_BEYOND_FP32, dtype=torch.int64),
                    torch.full((256,), 3, dtype=torch.int64),
                ),
            },
        },
        # int64 operands beyond INT32_MAX (> 2**31-1): on Spyre, int64 is
        # physically stored as IEEE_INT32, so values exceeding _INT32_MAX
        # cannot be represented and all param sets are expected to fail.
        (
            "test_native_int64_beyond_int32_large_values",
            "test_binary_op",
        ): {
            "ops_dict": _NATIVE_INT32_OPS_DICT,
            "param_sets": {
                # add: _INT32_MAX + 1 overflows the physical int32 storage.
                "1d_int64": (
                    torch.full((256,), _INT32_MAX + 1, dtype=torch.int64),
                    torch.full((256,), 1, dtype=torch.int64),
                ),
                "2d_int64": (
                    torch.full((67, 256), _INT32_MAX + 1, dtype=torch.int64),
                    torch.full((67, 256), 1, dtype=torch.int64),
                ),
                # mul: (_INT32_MAX + 1) * 3 also exceeds representable range.
                "1d_int64_mul_large_both": (
                    torch.full((256,), _INT32_MAX + 1, dtype=torch.int64),
                    torch.full((256,), 3, dtype=torch.int64),
                ),
            },
            "expect_fail": [
                "1d_int64",
                "2d_int64",
                "1d_int64_mul_large_both",
            ],
        },
        # addi32toi32/muli32toi32 use a SENUINT32 (unsigned) SDSC descriptor.
        # Verify that negative broadcast operands are not mis-interpreted as
        # unsigned when SDSC fills the broadcast lanes.
        (
            "test_native_int64_negative_broadcast",
            "test_binary_op",
        ): {
            "ops_dict": _NATIVE_INT32_OPS_DICT,
            "param_sets": {
                # Stick-broadcaster (axis -1, size 1) holds a fixed negative value.
                "2d_stick_bcast_neg": (
                    torch.full((67, 1), -7, dtype=torch.int64),
                    torch.randint(-100, 100, (67, 256), dtype=torch.int64),
                ),
                # Batch-dimension broadcaster (axis 0, size 1) with a negative value.
                "2d_batch_bcast_neg": (
                    torch.randint(-100, 100, (1, 256), dtype=torch.int64),
                    torch.full((67, 256), -3, dtype=torch.int64),
                ),
                # Both operands negative, stick broadcast.
                "2d_stick_bcast_both_neg": (
                    torch.full((67, 1), -50, dtype=torch.int64),
                    torch.full((67, 256), -1, dtype=torch.int64),
                ),
            },
        },
        ("test_add_broadcast", "test_add_broadcast"): {
            "param_sets": make_param_dict(
                [
                    ((256,), (67, 256)),
                ]
            ),
        },
        ("test_add_broadcast_cpu", "test_add_broadcast_cpu"): {
            "param_sets": make_param_dict(
                [
                    ((256,), (67, 256)),
                ]
            ),
        },
        ("test_add_broadcast_multidim", "test_binary_op_cpu"): {
            "ops_dict": {"add": torch.add},
            "param_sets": {
                "1d_2d": (
                    cached_randn((256,)),
                    cached_randn((67, 256)),
                ),
                "2d_3d": (
                    cached_randn((71, 256)),
                    cached_randn((67, 71, 256)),
                ),
                "scalar_broadcast": (
                    cached_randn((1,)),
                    cached_randn((67, 256)),
                ),
                "3d_4d": (
                    cached_randn((12, 32, 64)),
                    cached_randn((7, 12, 32, 64)),
                ),
            },
        },
        # pow translates to a single exact op: ones_like at 0, the input itself
        # at 1, reciprocal at -1, sqrt at 0.5, rsqrt at -0.5.
        ("test_pow_primitive", "test_pow"): {
            "param_sets": {
                "0_fp16_1d": ((80,), 0, 0.005),
                "0_fp16_2d": ((67, 80), 0, 0.005),
                "0_fp16_3d": ((67, 71, 80), 0, 0.005),
                "1_fp16_1d": ((80,), 1, 0.005),
                "1_fp16_2d": ((67, 80), 1, 0.005),
                "1_fp16_3d": ((67, 71, 80), 1, 0.005),
                "neg1_fp16_1d": ((80,), -1, 0.005),
                "neg1_fp16_2d": ((67, 80), -1, 0.005),
                "neg1_fp16_3d": ((67, 71, 80), -1, 0.005),
                "half_fp16_1d": ((80,), 0.5, 0.005),
                "half_fp16_2d": ((67, 80), 0.5, 0.005),
                "half_fp16_3d": ((67, 71, 80), 0.5, 0.005),
                "neg_half_fp16_1d": ((80,), -0.5, 0.005),
                "neg_half_fp16_2d": ((67, 80), -0.5, 0.005),
                "neg_half_fp16_3d": ((67, 71, 80), -0.5, 0.005),
            },
        },
        # pow translates to a chain of mul ops by square-and-multiply, with
        # reciprocal on top when n < 0; n = +-2 is the chain of length one. Each
        # multiply costs about one ULP, so the tolerance tracks |n|. Measured
        # maxima are roughly half of each value; re-measure before adding an
        # exponent.
        ("test_pow_int", "test_pow"): {
            "param_sets": {
                "2_fp16_1d": ((80,), 2, 0.005),
                "2_fp16_2d": ((67, 80), 2, 0.005),
                "2_fp16_3d": ((67, 71, 80), 2, 0.005),
                "neg2_fp16_1d": ((80,), -2, 0.005),
                "neg2_fp16_2d": ((67, 80), -2, 0.005),
                "neg2_fp16_3d": ((67, 71, 80), -2, 0.005),
                "3_fp16_1d": ((80,), 3, 0.006),
                "3_fp16_2d": ((67, 80), 3, 0.006),
                "3_fp16_3d": ((67, 71, 80), 3, 0.006),
                "neg3_fp16_1d": ((80,), -3, 0.005),
                "neg3_fp16_2d": ((67, 80), -3, 0.005),
                "neg3_fp16_3d": ((67, 71, 80), -3, 0.005),
                "4_fp16_1d": ((80,), 4, 0.01),
                "4_fp16_2d": ((67, 80), 4, 0.01),
                "4_fp16_3d": ((67, 71, 80), 4, 0.01),
                "5_fp16_1d": ((80,), 5, 0.012),
                "5_fp16_2d": ((67, 80), 5, 0.012),
                "5_fp16_3d": ((67, 71, 80), 5, 0.012),
                "8_fp16_1d": ((80,), 8, 0.02),
                "8_fp16_2d": ((67, 80), 8, 0.02),
                "8_fp16_3d": ((67, 71, 80), 8, 0.02),
                "15_fp16_1d": ((80,), 15, 0.04),
                "15_fp16_2d": ((67, 80), 15, 0.04),
                "15_fp16_3d": ((67, 71, 80), 15, 0.04),
            },
        },
        # pow translates to exp(n * log(x)), the branch for a non-integer
        # exponent -- one ULP either way, since a single exp and log cost far less
        # than a mul chain of the same |n|. Stick-aligned here, since exp is the
        # one branch an unaligned extent breaks.
        ("test_pow_nonint", "test_pow"): {
            "param_sets": {
                "0.3_fp16_1d": ((256,), 0.3, 0.005),
                "0.3_fp16_2d": ((67, 256), 0.3, 0.005),
                "0.3_fp16_3d": ((67, 71, 256), 0.3, 0.005),
                "2.5_fp16_1d": ((256,), 2.5, 0.005),
                "2.5_fp16_2d": ((67, 256), 2.5, 0.005),
                "2.5_fp16_3d": ((67, 71, 256), 2.5, 0.005),
                "0.3_fp16_2d_unaligned": ((67, 80), 0.3, 0.005),
                "2.5_fp16_2d_unaligned": ((67, 80), 2.5, 0.005),
            },
            # exp miscompiles on an unaligned trailing extent (issue #3799);
            # the same extent passes through a mul chain in test_pow_int.
            # These fail because the work-division planner splits the unaligned
            # dimension across cores, which the backend cannot mask, but the
            # generated program differs on some runs and then compiles and can
            # pass (#5285). A strict xfail would turn that into a flaky failure,
            # so they are non-strict: a pass is reported, not an error.
            "expect_fail_unstable": {
                "0.3_fp16_2d_unaligned": "planner splits the unaligned dim, #5285",
                "2.5_fp16_2d_unaligned": "planner splits the unaligned dim, #5285",
            },
        },
        ("test_add_scalar", "test_unary_op_cpu"): {
            "ops_dict": {
                "add_scalar_5": lambda x: torch.add(x, 5.0),
                "add_scalar_neg": lambda x: torch.add(x, -3.5),
                "add_scalar_zero": lambda x: torch.add(x, 0.0),
            },
            "param_sets": make_param_dict(
                [
                    ((256,),),
                    ((67, 256),),
                    ((67, 71, 256),),
                ]
            ),
        },
        # A unary op on a view with reordered non-stick dims miscompiled in
        # deeptools (issue #4869).
        ("test_pointwise_unary_permuted_view", "test_unary_op_cpu"): {
            "ops_dict": {
                "abs": lambda x: torch.abs(x.permute(1, 0, 2, 3)),
                "neg": lambda x: torch.neg(x.permute(1, 0, 2, 3)),
                "abs_add": lambda x: torch.abs(x.permute(1, 0, 2, 3)) + 1,
            },
            "param_sets": make_param_dict(
                [
                    ((4, 4, 64, 64),),
                    ((8, 8, 64, 512),),
                ]
            ),
        },
        ("test_add_alpha", "test_binary_op_cpu"): {
            "ops_dict": {
                "add_alpha_2": lambda a, b: torch.add(a, b, alpha=2.0),
                "add_alpha_0.5": lambda a, b: torch.add(a, b, alpha=0.5),
                "add_alpha_neg": lambda a, b: torch.add(a, b, alpha=-1.0),
            },
            "param_sets": make_param_dict(
                [
                    ((256,),) * 2,
                    ((67, 256),) * 2,
                    ((67, 71, 256),) * 2,
                    ((6, 7, 12, 256),) * 2,
                ]
            ),
        },
        ("test_addmm", "test_addmm_cpu"): {
            "param_sets": make_param_dict(
                [
                    ((1152,), (10, 1152), (1152, 1152)),
                ],
            ),
        },
        ("test_mm", "test_mm_relaxed"): {
            "ops_dict": {
                "mm": torch.mm,
            },
            "param_sets": make_param_dict(
                [
                    ((67, 256), (256, 128)),
                    # Padding
                    ((55, 2), (2, 99)),
                    ((67, 67), (67, 67)),
                    ((67, 255), (255, 128)),
                ],
                rand_type="xavier",
            ),
        },
        ("test_mm_autocast", "test_mm_autocast_cpu"): {
            "param_sets": {
                "fp32_enabled": (
                    True,
                    cached_randn((64, 64), dtype=torch.float32),
                    cached_randn((64, 64), differentiation=1, dtype=torch.float32),
                ),
                "f16_enabled": (
                    True,
                    cached_randn((64, 64), dtype=torch.float16),
                    cached_randn((64, 64), differentiation=1, dtype=torch.float16),
                ),
                "f16_disabled": (
                    False,
                    cached_randn((64, 64), differentiation=2, dtype=torch.float16),
                    cached_randn((64, 64), differentiation=3, dtype=torch.float16),
                ),
            },
        },
        ("test_einsum", "test_mm_relaxed"): {
            "ops_dict": {
                "einsum": lambda a, b: torch.einsum("mk, kn -> mn", a, b),
            },
            "param_sets": make_param_dict(
                [
                    ((67, 256), (256, 128)),
                    ((55, 2), (2, 99)),
                    ((67, 67), (67, 67)),
                    ((67, 255), (255, 128)),
                ]
            ),
        },
        ("test_bmm", "test_mm_relaxed"): {
            "ops_dict": {"bmm": torch.bmm},
            "param_sets": make_param_dict(
                [
                    ((3, 1, 256), (3, 256, 128)),
                    ((3, 17, 256), (3, 256, 128)),
                    ((2, 256, 1), (2, 1, 128)),
                    # Padding
                    ((2, 55, 2), (2, 2, 99)),
                    ((2, 99, 65), (2, 65, 55)),
                    # Previous fail cases
                    # issue 502
                    ((32, 1, 2880), (32, 2880, 2880)),
                    # issue 1349
                    ((44, 1, 2880), (44, 2880, 2880)),
                    ((256, 1, 128), (256, 128, 512)),
                ],
                rand_type="xavier",
            ),
        },
        ("test_matmul", "test_binary_op_cpu"): {
            "ops_dict": {
                "matmul": torch.matmul,
            },
            "param_sets": make_param_dict(
                [
                    ((512, 256), (256, 128)),
                    ((3, 1, 256), (3, 256, 128)),
                    ((3, 17, 256), (3, 256, 128)),
                    # Modify the second dimension from 17 to 18 to avoid the issue of a prime
                    # tensor shape until https://github.com/torch-spyre/torch-spyre/issues/399
                    # is resolved.
                    ((3, 18, 128, 256), (3, 18, 256, 128)),
                    ((2, 64, 128), (128, 16384)),
                    ((99, 1), (1, 55)),
                    ((2, 99, 1), (2, 1, 55)),
                    ((2, 99, 1), (1, 55)),
                    ((2, 3, 99, 1), (2, 3, 1, 55)),
                    # Test padding for mm/bmm.
                    ((55, 2), (2, 99)),
                    ((99, 65), (65, 55)),
                    ((2, 55, 2), (2, 2, 99)),
                    ((2, 99, 65), (2, 65, 55)),
                    ((2, 3, 55, 2), (2, 3, 2, 99)),
                    ((2, 3, 99, 65), (2, 3, 65, 55)),
                ],
                rand_type="xavier",
            ),
        },
        ("test_mm_fp32", "test_mm_fp32_cpu"): {
            # (op, operand dtype, x shape, y shape)
            "param_sets": {
                "mm_aligned": (torch.mm, torch.float32, (64, 128), (128, 96)),
                "mm_unaligned_mn": (torch.mm, torch.float32, (67, 128), (128, 99)),
                "mm_k1": (torch.mm, torch.float32, (99, 1), (1, 55)),
                "bmm_unaligned_mn": (
                    torch.bmm,
                    torch.float32,
                    (2, 99, 128),
                    (2, 128, 55),
                ),
                "matmul_3d_2d": (
                    torch.matmul,
                    torch.float32,
                    (2, 64, 128),
                    (128, 96),
                ),
                "linear": (_linear_of_kn, torch.float32, (64, 2048), (2048, 256)),
                # A 512 MiB [M, N, K] product, computed in M tiles that fit LX.
                "mm_tiled": (torch.mm, torch.float32, (512, 512), (512, 512)),
                # An mm over x.reshape(-1, K), whose M merges dims the device lays
                # out apart, tiled in steps smaller than one batch.
                "matmul_4d_2d_tiled": (
                    torch.matmul,
                    torch.float32,
                    (2, 128, 128, 64),
                    (64, 64),
                ),
                "upcast_mm": (_upcast_matmul, torch.float16, (64, 2048), (2048, 256)),
                "upcast_bmm_unaligned_n": (
                    _upcast_matmul,
                    torch.float16,
                    (4, 64, 128),
                    (4, 128, 96),
                ),
                "mm_out_dtype": (_mm_fp32_out, torch.float16, (64, 2048), (2048, 256)),
                "bmm_out_dtype_unaligned_n": (
                    _bmm_fp32_out,
                    torch.float16,
                    (4, 64, 128),
                    (4, 128, 96),
                ),
                "mm_unaligned_k": (torch.mm, torch.float32, (67, 255), (255, 99)),
                "bmm_unaligned_k": (torch.bmm, torch.float32, (2, 99, 65), (2, 65, 55)),
                "upcast_mm_unaligned_k": (
                    _upcast_matmul,
                    torch.float16,
                    (64, 96),
                    (96, 64),
                ),
                "mm_out_dtype_unaligned_k": (
                    _mm_fp32_out,
                    torch.float16,
                    (64, 100),
                    (100, 64),
                ),
            },
        },
        ("test_addmm_fp32", "test_addmm_fp32_cpu"): {
            # (input shape, mat1 shape, mat2 shape, beta, alpha)
            "param_sets": {
                "bias_row": ((256,), (64, 2048), (2048, 256), 1, 1),
                "full_input_scaled": ((67, 99), (67, 128), (128, 99), 0.5, 2.0),
                "beta0_ignores_nan": ((64, 96), (64, 128), (128, 96), 0, 1),
                # A 512 MiB [M, N, K] product, computed in M tiles that fit LX.
                "tiled": ((512,), (512, 512), (512, 512), 1, 1),
            },
        },
        ("test_matmul_noncontiguous", "test_mm_relaxed"): {
            "ops_dict": {"matmul": torch.matmul},
            "param_sets": {
                "3d": (
                    cached_xavier((128, 2, 128)).transpose(0, 1),
                    cached_xavier((128, 2, 256)).transpose(0, 1),
                ),
                "4d": (
                    cached_xavier((2, 8, 128, 128)),
                    cached_xavier((2, 128, 8, 128)).transpose(1, 2),
                ),
            },
        },
        ("test_large_matmul", "test_mm_relaxed"): {
            "ops_dict": {"matmul": torch.matmul},
            "param_sets": {
                "2d_M2048_K2048_N65536": (
                    cached_randn((2048, 2048)),
                    cached_xavier((2048, 65536)),
                ),
                "3d_M3_K11_N2880": (
                    cached_randn((3, 11, 2880)),
                    cached_xavier((3, 2880, 2880)),
                ),
                "3d2d_M3_K11_N2880": (
                    cached_randn((3, 11, 2880)),
                    cached_xavier((2880, 2880)),
                ),
                "4d_B2_H2_M2048_K2048_N65536": (
                    cached_randn((2, 2, 2048, 2048)),
                    cached_xavier((2, 2, 2048, 65536)),
                ),
            },
        },
        ("test_max_sub_broadcast", "test_max_sub_broadcast"): {
            "param_sets": {
                "2d_dim_0": (0, cached_randn((128, 256))),
                "2d_dim_1": (1, cached_randn((128, 256))),
                "4d_dim_0": (0, cached_randn((12, 8, 25, 64))),
                "4d_dim_1": (1, cached_randn((12, 8, 25, 64))),
                "4d_dim_2": (2, cached_randn((12, 8, 25, 64))),
                "4d_dim_3": (3, cached_randn((12, 8, 25, 64))),
            },
        },
        ("test_sub_scalar", "test_unary_op_cpu"): {
            "ops_dict": {
                "sub_scalar_5": lambda x: torch.sub(x, 5.0),
                "sub_scalar_neg": lambda x: torch.sub(x, -3.5),
                "sub_scalar_zero": lambda x: torch.sub(x, 0.0),
            },
            "param_sets": make_param_dict(
                [
                    ((256,),),
                    ((67, 256),),
                    ((67, 71, 256),),
                ]
            ),
        },
        # A pointwise op over y.expand_as(x), where y has a size-1 last dim, is its
        # own FX node and so is realized at x's size. Its consumer pairs it with
        # x, which needs no restickify.
        ("test_expand_size1_pointwise", "test_expand_size1_pointwise_cpu"): {
            "ops_dict": {
                "abs": lambda x, y: x + y.expand_as(x).abs(),
                "add_then_gt": lambda x, y: x > y.expand_as(x) + 1,
                # Both operands of the inner add are expanded.
                "add_two_expanded": lambda x, y: (
                    x - (y.expand_as(x) + (y - 3).expand_as(x))
                ),
            },
            # Small integers keep the op exact in float16; y is shifted so it differs
            # from x.
            "param_sets": {
                f"{name}_{_dtype_name(dtype)}": (
                    _cached_randint(x_shape, dtype),
                    _cached_randint(y_shape, dtype) - 200,
                )
                for name, x_shape, y_shape in [
                    ("3x5x128", (3, 5, 128), (3, 5, 1)),
                    ("3x5x100_unaligned", (3, 5, 100), (3, 5, 1)),
                    ("4d_mask", (1, 1, 8, 64), (1, 1, 8, 1)),
                    # Controls: the size-1 last dim is not expanded.
                    ("3x5x1_unexpanded", (3, 5, 1), (3, 5, 1)),
                    ("100x1_unexpanded", (100, 1), (100, 1)),
                    ("3x5x1_non_stick_dim_expanded", (3, 5, 1), (3, 1, 1)),
                ]
                for dtype in [torch.float16, torch.float32]
            },
        },
        ("test_sub_broadcast", "test_binary_op_cpu"): {
            "ops_dict": {"sub": torch.sub},
            "param_sets": {
                "1d_2d": (
                    cached_randn((256,)),
                    cached_randn((67, 256)),
                ),
                "2d_3d": (
                    cached_randn((71, 256)),
                    cached_randn((67, 71, 256)),
                ),
                "scalar_broadcast": (
                    cached_randn((1,)),
                    cached_randn((67, 256)),
                ),
                "3d_4d": (
                    cached_randn((12, 32, 64)),
                    cached_randn((7, 12, 32, 64)),
                ),
            },
        },
        ("test_sub_alpha", "test_binary_op_cpu"): {
            "ops_dict": {
                "sub_alpha_2": lambda a, b: torch.sub(a, b, alpha=2.0),
                "sub_alpha_0.5": lambda a, b: torch.sub(a, b, alpha=0.5),
                "sub_alpha_neg": lambda a, b: torch.sub(a, b, alpha=-1.0),
            },
            "param_sets": make_param_dict(
                [
                    ((256,),) * 2,
                    ((67, 256),) * 2,
                ]
            ),
        },
        # int32 sub has no native intrinsic, so lower_sub computes it as
        # x + (-alpha) * y with addi32toi32 / muli32toi32. Integer results are
        # exact, so compare_with_cpu's tolerance does not hide an off-by-one.
        ("test_sub_alpha_int32", "test_exact_op_cpu"): {
            "ops_dict": {
                "sub": torch.sub,
                "sub_alpha_3": lambda a, b: torch.sub(a, b, alpha=3),
                "sub_alpha_neg2": lambda a, b: torch.sub(a, b, alpha=-2),
            },
            "param_sets": {
                "67x256": (
                    torch.randint(
                        -1000,
                        1001,
                        (67, 256),
                        dtype=torch.int32,
                        generator=torch.Generator().manual_seed(0x5B00),
                    ),
                    torch.randint(
                        -1000,
                        1001,
                        (67, 256),
                        dtype=torch.int32,
                        generator=torch.Generator().manual_seed(0x5B01),
                    ),
                ),
                "broadcast": (
                    torch.randint(
                        -1000,
                        1001,
                        (2880,),
                        dtype=torch.int32,
                        generator=torch.Generator().manual_seed(0x5B02),
                    ),
                    torch.randint(
                        -1000,
                        1001,
                        (1, 11, 2880),
                        dtype=torch.int32,
                        generator=torch.Generator().manual_seed(0x5B03),
                    ),
                ),
            },
        },
        # The same int32 rewrite with a Python scalar y: x + (-alpha * y).
        ("test_sub_scalar_int32", "test_exact_op_cpu"): {
            "ops_dict": {
                "sub_scalar_5": lambda x: torch.sub(x, 5),
                "sub_scalar_neg7_alpha_3": lambda x: torch.sub(x, -7, alpha=3),
                "sub_scalar_4_alpha_neg2": lambda x: torch.sub(x, 4, alpha=-2),
            },
            "param_sets": {
                "67x256": (
                    torch.randint(
                        -1000,
                        1001,
                        (67, 256),
                        dtype=torch.int32,
                        generator=torch.Generator().manual_seed(0x5B04),
                    ),
                ),
            },
        },
        (
            "test_alias_operands",
            "test_unary_op",
        ): {
            "ops_dict": {
                "double": lambda x: x + x,
                "square": lambda x: x * x,
                "cube": lambda x: x * x * x,
                "triple": lambda x: x + x + x,
            },
            "param_sets": make_param_dict(
                [
                    ((256,),),
                    ((67, 256),),
                    ((67, 71, 256),),
                ]
            ),
        },
        (
            "test_alias_operands_cpu",
            "test_unary_op_cpu",
        ): {
            "ops_dict": {
                "pow": lambda x: torch.pow(x, 2),
            },
            "param_sets": make_param_dict(
                [
                    ((256,),),
                    ((67, 256),),
                    ((67, 71, 256),),
                    ((2, 3, 8, 32, 32),),
                ]
            ),
        },
        ("test_max_default", "test_reduce_cpu"): {
            "ops_dict": {
                "max": torch.max,
            },
            "param_sets": {
                "1d_float16": (unique_randn_along_dim((64,), dtype=torch.float16),),
                "2d_float16": (unique_randn_along_dim((8, 64), dtype=torch.float16),),
                "3d_float16": (
                    unique_randn_along_dim((2, 4, 64), dtype=torch.float16),
                ),
                "1d_int64": (unique_randn_along_dim((64,), dtype=torch.int64),),
                "2d_int64": (unique_randn_along_dim((67, 256), dtype=torch.int64),),
                "3d_int64": (unique_randn_along_dim((4, 8, 16), dtype=torch.int64),),
                "1d_int32": (unique_randn_along_dim((64,), dtype=torch.int32),),
                "2d_int32": (unique_randn_along_dim((67, 256), dtype=torch.int32),),
                "1d_float32": (unique_randn_along_dim((64,), dtype=torch.float32),),
                "2d_float32": (unique_randn_along_dim((8, 64), dtype=torch.float32),),
            },
        },
        ("test_min_default", "test_reduce_cpu"): {
            "ops_dict": {
                "min": torch.min,
            },
            "param_sets": {
                "2d_float16": (unique_randn_along_dim((8, 64), dtype=torch.float16),),
                "2d_float32": (unique_randn_along_dim((8, 64), dtype=torch.float32),),
                "1d_int32": (unique_randn_along_dim((64,), dtype=torch.int32),),
                "2d_int32": (unique_randn_along_dim((67, 256), dtype=torch.int32),),
                "1d_int64": (unique_randn_along_dim((64,), dtype=torch.int64),),
                "3d_int64": (unique_randn_along_dim((4, 8, 16), dtype=torch.int64),),
            },
        },
        # Compare with cpu for now to avoid hitting eager mode coverage issue
        ("test_max_keepdim0", "test_reduce_keepdim0_cpu"): {
            "ops_dict": {
                "max": torch.max,
            },
            "param_sets": {
                "2d_dim_0": (0, unique_randn_along_dim((67, 256), dim=0)),
                "2d_dim_1": (
                    1,
                    unique_randn_along_dim((67, 256), dim=1),
                ),  #  sparse tensor output
                "3d_dim_0": (
                    0,
                    unique_randn_along_dim((67, 71, 256), dim=0),
                ),  # layout needs repermutation
                "3d_dim_1": (1, unique_randn_along_dim((67, 71, 256), dim=1)),
                "3d_dim_2": (
                    2,
                    unique_randn_along_dim((67, 71, 256), dim=2),
                ),  # sparse tensor output
                "4d_dim_0": (0, unique_randn_along_dim((6, 17, 7, 64), dim=0)),
                "4d_dim_1": (1, unique_randn_along_dim((6, 17, 7, 64), dim=1)),
                "4d_dim_2": (2, unique_randn_along_dim((6, 17, 7, 64), dim=2)),
                "4d_dim_3": (
                    3,
                    unique_randn_along_dim((6, 17, 7, 64), dim=3),
                ),  # sparse tensor output
                "4d_dim_gpt0": (
                    -1,
                    unique_randn_along_dim((1, 64, 1, 129), dim=-1),
                ),  # gpt_oss
                "4d_dim_gpt1": (
                    -1,
                    unique_randn_along_dim((1, 64, 11, 129), dim=-1),
                ),  # gpt_oss
                "2d_dim_0_int64": (
                    0,
                    unique_randn_along_dim(
                        (67, 256), dim=0, min_val=0, max_val=100, dtype=torch.int64
                    ),
                ),
                "2d_dim_1_int64": (
                    1,
                    unique_randn_along_dim(
                        (67, 256), dim=1, min_val=0, max_val=100, dtype=torch.int64
                    ),
                ),
            },
        },
        ("test_max_keepdim1", "test_reduce_keepdim1_cpu"): {
            "ops_dict": {
                "max": torch.max,
            },
            "param_sets": {
                "2d_dim_0": (0, unique_randn_along_dim((67, 256), dim=0)),
                "2d_dim_1": (
                    1,
                    unique_randn_along_dim((67, 256), dim=1),
                ),  # sparse tensor output
                "3d_dim_0": (0, unique_randn_along_dim((67, 71, 256), dim=0)),
                "3d_dim_1": (1, unique_randn_along_dim((67, 71, 256), dim=1)),
                "3d_dim_2": (
                    2,
                    unique_randn_along_dim((67, 71, 256), dim=2),
                ),  # sparse tensor output
                "4d_dim_0": (0, unique_randn_along_dim((6, 7, 12, 256), dim=0)),
                "4d_dim_1": (1, unique_randn_along_dim((6, 7, 12, 256), dim=1)),
                "4d_dim_2": (2, unique_randn_along_dim((6, 7, 12, 256), dim=2)),
                "4d_dim_3": (3, unique_randn_along_dim((6, 7, 12, 256), dim=3)),
                "2d_dim_0_int64": (
                    0,
                    unique_randn_along_dim(
                        (67, 256), dim=0, min_val=0, max_val=100, dtype=torch.int64
                    ),
                ),
                "2d_dim_1_int64": (
                    1,
                    unique_randn_along_dim(
                        (67, 256), dim=1, min_val=0, max_val=100, dtype=torch.int64
                    ),
                ),
            },
        },
        ("test_topk_fused_softmax", "test_topk_fused_softmax_router"): {
            "param_sets": {
                # Stick-aligned (64 fp16 per 128-byte stick) and unaligned.
                "w64": (64,),
                "w96": (96,),
                "w128": (128,),
                "w160": (160,),
                "w192": (192,),
            },
        },
        ("test_topk_wide_dim", "test_topk_wide_dim_int64_indices"): {
            "param_sets": {
                "n2048_k16": (2048, 16, torch.float32),
                "n8192_k64": (8192, 64, torch.float32),
                "n128256_k4": (128256, 4, torch.float32),
                # Past the float16/bfloat16 index limit the topk ranks in float32.
                **{
                    f"n{n}_k{k}_{suffix}": (n, k, dtype)
                    for n, k in ((2048, 16), (32000, 1), (128256, 4), (262144, 50))
                    for dtype, suffix in (
                        (torch.float16, "fp16"),
                        (torch.bfloat16, "bf16"),
                    )
                },
                # float32 rows that fill a stick when the dim is split into
                # chunks stacked as rows; k is rounded up to whole sticks there.
                "n131072_k128_one_row": (131072, 128, torch.float32, 1),
                "n131072_k20_one_row": (131072, 20, torch.float32, 1),
                "n131072_k128_rows2": (131072, 128, torch.float32, 2),
                "n128256_k50_rows8": (128256, 50, torch.float32, 8),
                "n131072_k64_rows16": (131072, 64, torch.float32, 16),
                # One row, as for a batch-1 sampler.
                **{
                    f"n262144_k{k}_{suffix}_one_row": (262144, k, dtype, 1)
                    for k in (1, 50)
                    for dtype, suffix in (
                        (torch.float16, "fp16"),
                        (torch.bfloat16, "bf16"),
                    )
                },
            },
        },
        ("test_topk_split", "test_topk_split_ties_lowest_index_first"): {
            "param_sets": {
                "one_row_k50": (1, 50),
                "rows8_k128": (8, 128),
            },
        },
        ("test_topk_one_row_upcast", "test_topk_of_upcast_one_row"): {
            "param_sets": {
                "1x1024": ((1, 1024),),
                "1x2048": ((1, 2048),),
                "1d_2048": ((2048,),),
            },
        },
        ("test_topk_rows", "test_topk_rows_past_lx"): {
            "param_sets": {
                "k16_rows256_row_split": (256, 16),
                "k22_rows384_two_cores": (384, 22),
                "k17_rows256_one_core": (256, 17),
                "k22_rows602_padded_tiles": (602, 22),
            },
        },
        ("test_count_non_zero_round_up", "test_count_non_zero_round_up_cpu"): {
            "param_sets": {
                "2d_dim0_roundup1": (_sparse_randn((64, 256)), 1, 0),
                "2d_dim0_roundup4": (_sparse_randn((64, 256)), 4, 0),
                "2d_dim0_roundup16_zero_col": (
                    _sparse_randn((64, 256), zero_col=3, dim=0),
                    16,
                    0,
                ),
                "3d_dim1_roundup8": (_sparse_randn((6, 71, 128)), 8, 1),
                "fp32_tq_by_e_dim0": (
                    _sparse_randn((128, 32), dtype=torch.float32, zero_col=5, dim=0),
                    4,
                    0,
                ),
                "fp16_max_reduced_1023": (_sparse_randn((1023, 64)), 16, 0),
                # The reduced dim is the stick dim: restickified, like prod.
                "2d_dim1_stick_roundup4": (_sparse_randn((64, 256)), 4, -1),
                "1x64_dim1_stick_roundup4": (_sparse_randn((1, 64)), 4, -1),
                # Rank 1: the only dim is the stick dim.
                "1d_dim0_roundup4": (_sparse_randn((256,)), 4, 0),
            },
        },
        ("test_count_non_zero_div_ceil", "test_count_non_zero_div_ceil_cpu"): {
            "param_sets": {
                "2d_dim0_divisor1": (_sparse_randn((64, 256)), 1, 0),
                "2d_dim0_divisor4": (_sparse_randn((64, 256)), 4, 0),
                "2d_dim0_divisor16_zero_col": (
                    _sparse_randn((64, 256), zero_col=3, dim=0),
                    16,
                    0,
                ),
                "3d_dim1_divisor8": (_sparse_randn((6, 71, 128)), 8, 1),
                # score[Tq, E] -> nc[1, E]; a zero count gives 1.
                "fp32_tq_by_e_dim0": (
                    _sparse_randn((128, 32), dtype=torch.float32, zero_col=5, dim=0),
                    4,
                    0,
                ),
                "fp16_max_reduced_1023": (_sparse_randn((1023, 64)), 16, 0),
                # The reduced dim is the stick dim: restickified, like prod.
                "2d_dim1_stick_divisor4": (_sparse_randn((64, 256)), 4, -1),
                "1x64_dim1_stick_divisor4": (_sparse_randn((1, 64)), 4, -1),
                # Rank 1: the only dim is the stick dim.
                "1d_dim0_divisor4": (_sparse_randn((256,)), 4, 0),
            },
        },
        ("test_topk", "test_topk_cpu"): {
            "param_sets": {
                "2d_k1_dim0": (unique_randn_along_dim((64, 256), dim=0), 1, 0),
                "2d_k4_dim0": (unique_randn_along_dim((64, 256), dim=0), 4, 0),
                "2d_k4_dim_minusone": (
                    unique_randn_along_dim((64, 256), dim=-1),
                    4,
                    -1,
                ),
                "3d_k2_dim1": (
                    unique_randn_along_dim((64, 71, 256), dim=1),
                    2,
                    1,
                ),
                "3d_k3_dim1": (
                    unique_randn_along_dim((67, 71, 256), dim=1),
                    3,
                    1,
                ),
                # #5846 reported wrong values here at k=4 while k=1 and k=8 were fine.
                "3d_k4_dim1": (
                    unique_randn_along_dim((64, 71, 256), dim=1),
                    4,
                    1,
                ),
                "3d_k4_dim0": (
                    unique_randn_along_dim((67, 71, 256), dim=0),
                    4,
                    0,
                ),
                "4d_k2_dim1": (
                    unique_randn_along_dim((6, 17, 7, 64), dim=1),
                    2,
                    1,
                ),
                "4d_k3_dim2": (
                    unique_randn_along_dim((6, 17, 7, 64), dim=2),
                    3,
                    2,
                ),
                "4d_k4_dim0": (
                    unique_randn_along_dim((6, 17, 7, 64), dim=0),
                    4,
                    0,
                ),
                "2d_k8_dim0": (
                    unique_randn_along_dim((256, 256), dim=0),
                    8,
                    0,
                ),
                "2d_k32_dim0": (
                    unique_randn_along_dim((256, 32), dim=0, dtype=torch.float32),
                    32,
                    0,
                ),
                "3d_k12_dim1": (
                    unique_randn_along_dim((2, 64, 32), dim=1, dtype=torch.float32),
                    12,
                    1,
                ),
                "3d_k20_dim1": (
                    unique_randn_along_dim((6, 256, 32), dim=1, dtype=torch.float32),
                    20,
                    1,
                ),
                "4d_k32_dim2": (
                    unique_randn_along_dim((2, 8, 128, 32), dim=2, dtype=torch.float32),
                    32,
                    2,
                ),
                "2d_k8_dim_0_fp16": (
                    unique_randn_along_dim((32, 192), dim=0),
                    8,
                    0,
                ),
                "3d_k16_dim_1_fp16": (
                    unique_randn_along_dim((4, 64, 192), dim=1),
                    16,
                    1,
                ),
                "4d_k10_dim2_fp16": (
                    unique_randn_along_dim((2, 4, 64, 64), dim=2),
                    10,
                    2,
                ),
                "2d_k128_dim_0": (
                    unique_randn_along_dim((256, 64), dim=0),
                    128,
                    0,
                ),
                # Along the stick dim, k over TOPK_MAX_K: masking works here.
                "2d_k192_dim_1_peeling": (
                    unique_randn_along_dim((16, 256), dim=1),
                    192,
                    1,
                ),
                # k=35's divisors are 1, 5, 7, 35: none give k // d <= 4 with
                # d <= SENCORES (32), so spyre_topk runs k=36 and keeps 35. With
                # the dim also 35, the input is back-padded with -inf first.
                "2d_k35_n35_dim_0_padded": (
                    unique_randn_along_dim((35, 64), dim=0),
                    35,
                    0,
                ),
                "2d_k35_n256_dim_0_narrowed": (
                    unique_randn_along_dim((256, 64), dim=0),
                    35,
                    0,
                ),
                # k over TOPK_MAX_K (128): spyre_topk peels in chunks of 128
                # (256 is two full chunks).
                "2d_k256_dim_0_peeling_fp32": (
                    unique_randn_along_dim((320, 32), dim=0, dtype=torch.float32),
                    256,
                    0,
                ),
                # k=165 is rounded up to 256, peels as 128 + 128, and is narrowed
                # back to 165. fp16, along the non-stick dim.
                "2d_k165_dim_0_peeling_padded_fp16": (
                    unique_randn_along_dim((256, 64), dim=0),
                    165,
                    0,
                ),
                # 1-D inputs: spyre_topk views them as (1, n) so back-padding and
                # peeled masking have an outer dim to carry the stick.
                "1d_k4": (unique_randn_along_dim((256,), dim=0), 4, 0),
                "1d_k35_n35_padded": (unique_randn_along_dim((35,), dim=0), 35, 0),
                "2d_k8193_dim0_fp32": (
                    unique_randn_along_dim((8193, 8), dim=0, dtype=torch.float32),
                    8193,
                    0,
                ),
                "2d_k8193_dim0_smallest_fp32": (
                    unique_randn_along_dim((8193, 8), dim=0, dtype=torch.float32),
                    8193,
                    0,
                    False,
                ),
                # The search dim is the stick, so the loop swaps it with dim 0.
                "2d_k4097_dim1_fp32": (
                    unique_randn_along_dim((16, 4200), dim=1, dtype=torch.float32),
                    4097,
                    1,
                ),
                "1d_k192_peeling": (unique_randn_along_dim((320,), dim=0), 192, 0),
                "1d_k165_peeling_padded_fp32": (
                    unique_randn_along_dim((256,), dim=0, dtype=torch.float32),
                    165,
                    0,
                ),
                # largest=False runs topk on the negated input.
                "2d_k4_dim0_smallest": (
                    unique_randn_along_dim((64, 256), dim=0),
                    4,
                    0,
                    False,
                ),
                # Smallest: k=165 rounded up to 256, peeled as 128 + 128 and
                # narrowed back to 165.
                "2d_k165_dim_0_peeling_padded_smallest_fp32": (
                    unique_randn_along_dim((256, 64), dim=0, dtype=torch.float32),
                    165,
                    0,
                    False,
                ),
                "2d_k8_dim1_fp16": (
                    unique_randn_along_dim((128, 64), dim=1),
                    8,
                    1,
                ),
                "2d_k32_dim1_fp16": (
                    unique_randn_along_dim((128, 64), dim=1),
                    32,
                    1,
                ),
                "2d_k32_dim1_bf16": (
                    unique_randn_along_dim((128, 64), dim=1, dtype=torch.bfloat16),
                    32,
                    1,
                ),
                "2d_k8_dim0_fp32": (
                    unique_randn_along_dim((128, 64), dim=0, dtype=torch.float32),
                    8,
                    0,
                ),
                "3d_k8_dim1_fp32": (
                    unique_randn_along_dim((4, 128, 64), dim=1, dtype=torch.float32),
                    8,
                    1,
                ),
                "3d_k32_dim1_fp32": (
                    unique_randn_along_dim((4, 128, 64), dim=1, dtype=torch.float32),
                    32,
                    1,
                ),
                "3d_k8_dim2_fp16": (
                    unique_randn_along_dim((4, 128, 64), dim=2),
                    8,
                    2,
                ),
                # Leading-dim-1 shapes where the reduction dim is the
                # tensor's only non-trivial axis, so the natural device
                # layout would otherwise stick the reduction dim itself.
                "2d_batch1_k4_dim1_lt64": (
                    unique_randn_along_dim((1, 32), dim=1),
                    4,
                    1,
                ),
                "2d_batch1_k4_dim1_gt64": (
                    unique_randn_along_dim((1, 128), dim=1),
                    4,
                    1,
                ),
                # A single candidate: index 0, not the value.
                "3d_k1_size1_dim1": (
                    unique_randn_along_dim((8, 1, 256), dim=1),
                    1,
                    1,
                ),
                "3d_batch1x1_k4_dim2_lt64": (
                    unique_randn_along_dim((1, 1, 32), dim=2),
                    4,
                    2,
                ),
                "3d_batch1x1_k4_dim2_gt64": (
                    unique_randn_along_dim((1, 1, 128), dim=2),
                    4,
                    2,
                ),
                "2d_batch1_k6_dim1_gt64": (
                    unique_randn_along_dim((1, 128), dim=1),
                    6,
                    1,
                ),
                "3d_batch1x1_k6_dim2_gt64": (
                    unique_randn_along_dim((1, 1, 128), dim=2),
                    6,
                    2,
                ),
                "2d_batch1_k8_dim1_gt64": (
                    unique_randn_along_dim((1, 128), dim=1),
                    8,
                    1,
                ),
                "3d_batch1x1_k8_dim2_gt64": (
                    unique_randn_along_dim((1, 1, 128), dim=2),
                    8,
                    2,
                ),
                # N not a multiple of the 64-element stick size.
                "2d_batch1_k4_dim1_non_multiple_of_64": (
                    unique_randn_along_dim((1, 100), dim=1),
                    4,
                    1,
                ),
                "3d_batch1x1_k4_dim2_non_multiple_of_64": (
                    unique_randn_along_dim((1, 1, 100), dim=2),
                    4,
                    2,
                ),
                "2d_batch1_k6_dim1_non_multiple_of_64": (
                    unique_randn_along_dim((1, 100), dim=1),
                    6,
                    1,
                ),
                "3d_batch1x1_k6_dim2_non_multiple_of_64": (
                    unique_randn_along_dim((1, 1, 100), dim=2),
                    6,
                    2,
                ),
                "2d_batch1_k8_dim1_non_multiple_of_64": (
                    unique_randn_along_dim((1, 100), dim=1),
                    8,
                    1,
                ),
                "3d_batch1x1_k8_dim2_non_multiple_of_64": (
                    unique_randn_along_dim((1, 1, 100), dim=2),
                    8,
                    2,
                ),
                # Mirror of the (1, N) case: the size-1 dim is last instead
                # of first, so the reduction dim (0) is the tensor's first
                # dim rather than its last.
                "2d_nx1_k4_dim0_lt64": (
                    unique_randn_along_dim((32, 1), dim=0),
                    4,
                    0,
                ),
                "2d_nx1_k4_dim0_gt64": (
                    unique_randn_along_dim((128, 1), dim=0),
                    4,
                    0,
                ),
                "2d_nx1_k4_dim0_non_multiple_of_64": (
                    unique_randn_along_dim((100, 1), dim=0),
                    4,
                    0,
                ),
                # k=8 variant to catch any backend-side assumption that the
                # reduction dim of a degenerate topk sits last rather than
                # first (dim=0 here, vs. dim=1/2 for the (1, N)-family above).
                "2d_nx1_k8_dim0_gt64": (
                    unique_randn_along_dim((128, 1), dim=0),
                    8,
                    0,
                ),
                # Reduction dim sandwiched between two size-1 dims.
                "3d_1xnx1_k4_dim1_lt64": (
                    unique_randn_along_dim((1, 32, 1), dim=1),
                    4,
                    1,
                ),
                "3d_1xnx1_k4_dim1_gt64": (
                    unique_randn_along_dim((1, 128, 1), dim=1),
                    4,
                    1,
                ),
                "3d_1xnx1_k8_dim1_gt64": (
                    unique_randn_along_dim((1, 128, 1), dim=1),
                    8,
                    1,
                ),
                # Every dim is size 1: reduction dim, k dim, and the only
                # "surviving" dim all collapse onto the same trivial axis.
                # dim doesn't matter here -- (1, 1, 1) is the same degenerate
                # tensor regardless of which axis is picked as the reduction.
                "3d_1x1x1_k1_dim0": (
                    unique_randn_along_dim((1, 1, 1), dim=0),
                    1,
                    0,
                ),
            },
        },
        ("test_argmax_of_staggered_input", "test_argmax_of_staggered_input_base"): {
            # With 8 rows the upcast's stick dim holds them in one stick.
            "param_sets": {"8_rows": (8,), "128_rows": (128,)},
        },
        ("test_topk_of_staggered", "test_topk_of_staggered_base"): {
            "param_sets": _STAG_TOPK_SETS,
        },
        ("test_sort_of_staggered", "test_sort_of_staggered_base"): {
            "param_sets": _STAG_SORT_SETS,
            "expect_raise": {
                # dbo-opt rejects a padded 1-D staggered sort that is then peeled
                # (#7214).
                c: "Incorrect chunk size in bytes"
                for c in _STAG_SORT_BACKEND_CHUNK
            },
            # An ascending fp16 sort ranks a NaN first where torch ranks it last. It
            # fails the same way with no cast and no stagger (#7012).
            "expect_fail": {
                c: "#7012: ascending fp16 sort ranks NaN first, not last (not "
                "staggered specific)"
                for c in _STAG_SORT_NAN_FIRST
            },
        },
        ("test_arg_reduce_of_staggered", "test_arg_reduce_of_staggered_base"): {
            "ops_dict": {"argmax": torch.argmax, "argmin": torch.argmin},
            "param_sets": _STAG_ARG_SETS,
            # The chunk hint of a DL16_TO_FP32 tensor splits by fp32 sticks, but the
            # tensor is counted in stick pairs (#7215).
            "expect_raise": {
                c: "is not evenly divisible by split" for c in _STAG_ARG_REJECTED
            },
        },
        ("test_to_int_floored", "test_to_int_floored_base"): {
            "param_sets": {
                f"{_dtype_name(src)}_to_{_dtype_name(dst)}": (src, dst)
                for src in (torch.float32, torch.float16, torch.bfloat16)
                for dst in (torch.int32, torch.int64)
            },
        },
        ("test_spyre_topk", "test_spyre_topk_dtype"): {
            "param_sets": {
                f"{rows}x{v}_{_dtype_name(dtype)}_{_dtype_name(index_dtype)}": (
                    rows,
                    v,
                    dtype,
                    index_dtype,
                )
                for rows, v, dtype, index_dtype in (
                    (4, 32, torch.float32, torch.int64),
                    (4, 32, torch.float32, torch.int32),
                    (4, 32, torch.float32, torch.float32),
                    (4, 32, torch.float16, torch.int64),
                    (4, 32, torch.float16, torch.float16),
                    (4, 32, torch.bfloat16, torch.int64),
                    (4, 32, torch.bfloat16, torch.bfloat16),
                )
            },
        },
        ("test_arg_reduce", "test_arg_reduce_base"): {
            "ops_dict": {"argmax": torch.argmax, "argmin": torch.argmin},
            # (shape, dtype, view, ((dim, keepdim), ...)): the base builds the
            # input from shape and view, and compares each reduction of it.
            "param_sets": {
                # One topk with the index under a stick (8x256) or filling one
                # (64x256); chunks without a tail (128x2048, 8x262144) and with
                # one (64x32000, 8x128256); a single chunk (8x1536) and a tail of
                # one element (1025 columns, and 2049 in float16), where a topk
                # scans a size-1 dim; rows that do not fill whole sticks (5344x768).
                # bfloat16 shares float16's device format, so it takes fewer.
                **{
                    f"{_dtype_name(dtype)}_{rows}x{v}": (
                        (rows, v),
                        dtype,
                        "rows",
                        ((-1, False), (1, True)),
                    )
                    for dtype, shapes in (
                        (
                            torch.float32,
                            (
                                (8, 256),
                                (64, 256),
                                (128, 2048),
                                (64, 32000),
                                (8, 128256),
                                (8, 262144),
                                (8, 1025),
                                (8, 1536),
                                (5344, 768),
                            ),
                        ),
                        (
                            torch.float16,
                            (
                                (8, 256),
                                (64, 256),
                                (128, 2048),
                                (64, 32000),
                                (8, 262144),
                                (64, 1025),
                                (64, 2049),
                                (5344, 768),
                            ),
                        ),
                        (
                            torch.bfloat16,
                            ((8, 256), (64, 32000), (8, 262144)),
                        ),
                    )
                    for rows, v in shapes
                },
                **{
                    f"{_dtype_name(dtype)}_dim_0_64": (
                        (64, 256),
                        dtype,
                        "transposed",
                        ((0, False), (0, True)),
                    )
                    for dtype in (torch.float32, torch.float16, torch.bfloat16)
                },
                # A non-last dim of exactly 1024, off the stick, ranked by one topk
                # whose output LX planning may keep (#6652): [1024, 128] over dim
                # 0, and [8, 1024, 128] over dim 1.
                **{
                    f"{_dtype_name(dtype)}_{name}": (shape, dtype, view, reductions)
                    for dtype in (torch.float32, torch.float16)
                    for name, shape, view, reductions in (
                        (
                            "dim_0_1024",
                            (128, 1024),
                            "transposed",
                            ((0, False), (0, True)),
                        ),
                        (
                            "dim_1_1024_of_3d",
                            (8192, 128),
                            "batches_of_1024",
                            ((1, False), (1, True)),
                        ),
                    )
                },
                # A dim 0 longer than 1024, ranked in chunks, with the stick on
                # the other dim (transposed) and on dim 0 itself (the transpose
                # taken in the graph). 63 chunks and a tail of 256.
                **{
                    f"{_dtype_name(dtype)}_dim_0_long{suffix}": (
                        (64, 64768),
                        dtype,
                        view,
                        ((0, False), (0, True)),
                    )
                    for dtype in (torch.float32, torch.float16)
                    for view, suffix in (
                        ("transposed", ""),
                        ("transposed_in_graph", "_stick"),
                    )
                },
                # A long last dim of a transposed view, the stick on the other
                # dim: the same load as dim_0_long. 63 chunks and a tail of 256.
                **{
                    f"{_dtype_name(dtype)}_long_dim_of_transposed": (
                        (64, 64768),
                        dtype,
                        "transposed_back_in_graph",
                        ((1, False), (1, True)),
                    )
                    for dtype in (torch.float32, torch.float16)
                },
                # The last position of [B, 4, V] logits, as a sampler takes it: a
                # select at an offset that is not a multiple of the 1024 chunks.
                **{
                    f"{_dtype_name(dtype)}_last_position_{rows}x32000": (
                        (rows, 32000),
                        dtype,
                        "last_position",
                        ((-1, False), (-1, True)),
                    )
                    for dtype, rows in ((torch.float32, 64), (torch.float16, 256))
                },
                "float32_dim_none_1d": (
                    (8, 768),
                    torch.float32,
                    "tied_row",
                    ((None, False), (None, True)),
                ),
                "float32_dim_none_1d_nan": (
                    (8, 768),
                    torch.float32,
                    "nan_row",
                    ((None, False),),
                ),
                "float32_size1_dim": (
                    (8, 256),
                    torch.float32,
                    "first_column",
                    ((-1, False), (-1, True)),
                ),
                "float32_0dim": (
                    (),
                    torch.float32,
                    "scalar",
                    ((None, False), (0, False)),
                ),
                # dim=None of a tensor whose dims other than one have size 1, as
                # [1, V] logits: ranked along that dim. Row 2 holds two NaN and
                # a +inf; 32000 is chunked with a tail.
                **{
                    f"float32_dim_none_{name}_{v}": (
                        (8, v),
                        torch.float32,
                        view,
                        ((None, False), (None, True)),
                    )
                    for name, view in (("1xv", "nan_row_2d"), ("1x1xv", "nan_row_3d"))
                    for v in (256, 32000)
                },
                "float16_dim_none_1xv_32000": (
                    (8, 32000),
                    torch.float16,
                    "nan_row_2d",
                    ((None, False),),
                ),
                # dim=None of a 2-D tensor: ranked whole, its rows the chunks of
                # the flattened dim. Float16/bfloat16 longer than 1024 rows or
                # columns are ranked in float32. The rows hold ties, NaN and a
                # negative NaN in different rows.
                **{
                    f"{_dtype_name(dtype)}_dim_none_2d_{rows}x{v}": (
                        (rows, v),
                        dtype,
                        "rows",
                        ((None, False), (None, True)),
                    )
                    for dtype, shapes in (
                        (torch.float32, ((8, 256), (8, 32000), (64, 128256))),
                        (torch.float16, ((8, 256), (8, 32000))),
                        (torch.bfloat16, ((8, 256), (8, 32000))),
                    )
                    for rows, v in shapes
                },
                # The last of each 4 rows: a 2-D view at an offset.
                **{
                    f"{_dtype_name(dtype)}_dim_none_last_position_{rows}x32000": (
                        (rows, 32000),
                        dtype,
                        "last_position",
                        ((None, False),),
                    )
                    for dtype, rows in ((torch.float32, 64), (torch.float16, 256))
                },
                "float32_dim_none_3d": (
                    (8, 256),
                    torch.float32,
                    "rows_3d",
                    ((None, False),),
                ),
                "float16_dim_none_2d_2048x16": (
                    (2048, 16),
                    torch.float16,
                    "rows",
                    ((None, False),),
                ),
            },
        },
        ("test_sort", "test_sort_cpu"): {
            "param_sets": {
                **{
                    f"{name}_{suffix}": (make(dtype), dim, descending)
                    for dtype, suffix in _SORT_DTYPES
                    for name, (make, dim, descending) in _SORT_CASES.items()
                },
                # Sort-dim sizes 999 (rounded up to 1024) and 1024 (the fp16
                # limit, FP16_TOPK_MAX_DIM). 1-D and sort along the stick dim are
                # fp32 only: a 1-D fp16 sort of 1024 exceeds the per-core span.
                **{
                    f"2d_dim0_n{n}_{suffix}": (
                        _sort_ties((n, 32), 11, dtype),
                        0,
                        False,
                    )
                    for n in (999, 1024)
                    for dtype, suffix in _SORT_DTYPES
                },
                # Past the float16/bfloat16 index limit (1024, 256) the sort ranks
                # in float32.
                **{
                    f"2d_dim0_n{n}_{suffix}": (_sort_ties((n, 32), 11, dtype), 0, False)
                    for n, dtype, suffix in (
                        (1025, torch.float16, "fp16"),
                        (2048, torch.float16, "fp16"),
                        (257, torch.bfloat16, "bf16"),
                        (1025, torch.bfloat16, "bf16"),
                    )
                },
                **{
                    f"{ndim}d_n{n}_fp32": (
                        _sort_ties((n,) if ndim == 1 else (32, n), 11, torch.float32),
                        ndim - 1,
                        False,
                    )
                    for n in (999, 1024)
                    for ndim in (1, 2)
                },
                # Two sticks of columns at the largest size.
                "2d_dim0_n1024_c64_fp32": (
                    _sort_ties((1024, 64), 11, torch.float32),
                    0,
                    False,
                ),
                # topkvalue/topkindex only bind fp16/fp32, so the decomposition
                # sorts integers as fp32 and casts the values back; the indices
                # come from the fp32 sort, so they are exact.
                "int64_negative_dim0": (
                    ((torch.arange(64 * 8) * 7 % 11) - 5).reshape(64, 8),
                    0,
                    False,
                ),
                "int32_dim0_desc": (_sort_ties((64, 8), 11, torch.int32), 0, True),
                # n=192 is rounded up to 256 and peels as 128 + 128.
                "int64_peeling_n192_dim0": (
                    _sort_ties((192, 32), 11, torch.int64),
                    0,
                    False,
                ),
                # bf16 at its largest sort dim (BF16_TOPK_MAX_DIM), peeled as 2 x 128.
                "bf16_n256_c64_dim0": (
                    unique_randn_along_dim((256, 64), dim=0, dtype=torch.bfloat16),
                    0,
                    False,
                ),
                "2d_dim0_n8193_fp32": (
                    unique_randn_along_dim((8193, 8), dim=0, dtype=torch.float32),
                    0,
                    True,
                ),
                # n=129 is rounded up to 256 and peels as 128 + 128. The last chunk
                # reaches the real -inf and re-takes an element already taken, so
                # the index is duplicated.
                "2d_dim0_n129_peeled_neginf_desc_fp32": (
                    unique_randn_along_dim(
                        (129, 32), dim=0, dtype=torch.float32
                    ).index_fill(0, torch.tensor([5]), float("-inf")),
                    0,
                    True,
                ),
                # n=257 is rounded up to 384 and peels as 3 x 128. Ascending, the
                # NaN ranks last and a masked element takes its place: +inf with a
                # duplicated index.
                "2d_dim0_n257_peeled_nan_asc_fp32": (
                    unique_randn_along_dim(
                        (257, 32), dim=0, dtype=torch.float32
                    ).index_fill(0, torch.tensor([5]), float("nan")),
                    0,
                    False,
                ),
            },
            "expect_fail": {
                "2d_dim0_n129_peeled_neginf_desc_fp32": (
                    "peeled sort masks taken elements to -inf, so the last chunk "
                    "re-takes one when it reaches a real -inf: its index is "
                    "duplicated and the real one's lost (#7012)"
                ),
                "2d_dim0_n257_peeled_nan_asc_fp32": (
                    "ascending peeled sort: the NaN ranks last and a masked element "
                    "takes its place, so the last value is +inf with a duplicated "
                    "index (#7012)"
                ),
            },
        },
        ("test_non_zero_pos_to_idx", "test_non_zero_pos_to_idx_cpu"): {
            "param_sets": {
                "2d_dim0_padm1": (
                    _nonzero_pattern((64, 256), 0.5, seed=1),
                    0,
                    -1.0,
                ),
                "2d_dim1_pad0": (
                    _nonzero_pattern((64, 256), 0.5, seed=2),
                    1,
                    0.0,
                ),
                "2d_dimlast_padm1": (
                    _nonzero_pattern((64, 256), 0.3, seed=3),
                    -1,
                    -1.0,
                ),
                "3d_dim1_padm1": (
                    _nonzero_pattern((4, 64, 128), 0.5, seed=4),
                    1,
                    -1.0,
                ),
                "3d_dimlast_pad0": (
                    _nonzero_pattern((4, 64, 128), 0.5, seed=5),
                    -1,
                    0.0,
                ),
                "2d_all_zero": (
                    _nonzero_pattern((64, 256), 0.0, seed=6),
                    1,
                    -1.0,
                ),
                "2d_all_nonzero": (
                    _nonzero_pattern((64, 256), 1.0, seed=7),
                    1,
                    -1.0,
                ),
                # Scan dim not a multiple of the 64-element stick.
                "2d_dim1_unaligned": (
                    _nonzero_pattern((64, 200), 0.5, seed=8),
                    1,
                    -1.0,
                ),
                "2d_dim0_unaligned": (
                    _nonzero_pattern((130, 64), 0.5, seed=9),
                    0,
                    -1.0,
                ),
                # Scan dim wider than one stick.
                "2d_dim1_wide": (
                    _nonzero_pattern((8, 1024), 0.5, seed=10),
                    1,
                    -1.0,
                ),
                "3d_dim0_padm1": (
                    _nonzero_pattern((64, 4, 128), 0.5, seed=11),
                    0,
                    -1.0,
                ),
                # A float16 tensor is DL16 on the device (10-bit significand), so
                # its counter is exact only up to 1024. All non-zero makes every
                # counter 0..1023 appear, which is what catches a wrong limit.
                "dim1_at_dl16_limit": (
                    _nonzero_pattern((8, 1024), 1.0, seed=12),
                    1,
                    -1.0,
                ),
                "dim0_at_dl16_limit": (
                    _nonzero_pattern((1024, 64), 1.0, seed=16),
                    0,
                    -1.0,
                ),
                # One past the limit is rejected.
                "dim_over_dl16_limit": (
                    _nonzero_pattern((2, 1025), 0.5, seed=13),
                    1,
                    -1.0,
                ),
                # The only off-scan dim (200) is not a multiple of the stick, so the
                # stick moves there and is padded (_dims_by_alignment's fallback).
                "2d_dim0_padded_stick": (
                    _nonzero_pattern((64, 200), 0.5, seed=14),
                    0,
                    -1.0,
                ),
                "3d_dim1_padded_stick": (
                    _nonzero_pattern((4, 64, 100), 0.5, seed=15),
                    1,
                    0.0,
                ),
                # fp32 input: the counter is exact and matches the fp32 CPU
                # reference.
                "2d_dim0_fp32": (
                    _nonzero_pattern((64, 256), 0.5, seed=31, dtype=torch.float32),
                    0,
                    -1.0,
                ),
                "2d_dim1_fp32": (
                    _nonzero_pattern((64, 256), 0.5, seed=32, dtype=torch.float32),
                    1,
                    0.0,
                ),
                "3d_dim1_fp32": (
                    _nonzero_pattern((4, 64, 128), 0.5, seed=33, dtype=torch.float32),
                    1,
                    -1.0,
                ),
                # Past the fp16 limit of 1024 the fp32 counter is still exact (all
                # non-zero, so every counter up to 2111 appears).
                "dim_over_dl16_limit_fp32": (
                    _nonzero_pattern((2, 2112), 1.0, seed=35, dtype=torch.float32),
                    1,
                    -1.0,
                ),
                "2d_dim0_padded_stick_fp32": (
                    _nonzero_pattern((64, 200), 0.5, seed=34, dtype=torch.float32),
                    0,
                    -1.0,
                ),
                # A non-finite padval cannot be held by the int32 an fp32 input
                # otherwise gives, so the result keeps the fp32 dtype (the RFC's
                # prefill pads with -inf).
                "2d_dim0_neg_inf_fp32": (
                    _nonzero_pattern((64, 256), 0.5, seed=36, dtype=torch.float32),
                    0,
                    float("-inf"),
                ),
                # The RFC's decode pads with E, a finite value that stays int32.
                "2d_dim0_padval_e_fp32": (
                    _nonzero_pattern((128, 32), 0.5, seed=37, dtype=torch.float32),
                    0,
                    128.0,
                ),
                # A length-1 scan dim is rejected: Scan.create would copy the input.
                # TODO: lower it as where(x != 0, 0, padval) and make this positive.
                "dim_len1": (
                    _nonzero_pattern((64, 1), 0.5, seed=17),
                    1,
                    -1.0,
                ),
            },
            "expect_raise": {
                "dim_over_dl16_limit": "largest exact counter",
                "dim_len1": "did not lower to a single scan",
            },
        },
        ("test_non_zero_pos_to_idx_fused", "test_non_zero_pos_to_idx_fused_cpu"): {
            # A producer feeds the scan and a consumer reads it, so the loader
            # rewrites (restickify, dedup, scratchpad) run on a Scan.
            "param_sets": {
                "2d_dim0": (_nonzero_pattern((64, 256), 0.5, seed=21), 0, -1.0),
                "2d_dim1": (_nonzero_pattern((64, 256), 0.5, seed=22), 1, -1.0),
                "3d_dim1": (_nonzero_pattern((4, 64, 128), 0.5, seed=23), 1, 0.0),
                "2d_dim0_fp32": (
                    _nonzero_pattern((64, 256), 0.5, seed=24, dtype=torch.float32),
                    0,
                    -1.0,
                ),
            },
        },
        # (x, bins, min, max). The MoE router case is int32 expert ids with min=0,
        # max=bins-1 (gemma-4-26B-A4B: 24 tokens x top-8 = 192 ids, 128 experts).
        ("test_histc", "test_histc_cpu"): {
            "param_sets": {
                "int32_gemma_192_sorted": (
                    torch.randint(0, 128, (192,), dtype=torch.int32).sort().values,
                    128,
                    0,
                    127,
                ),
                # One decode token: a partial stick.
                "int32_decode_8": (
                    torch.randint(0, 128, (8,), dtype=torch.int32),
                    128,
                    0,
                    127,
                ),
                # Off the 64-element boundary, with ids >= bins (expert-parallel
                # sentinels) that histc must drop.
                "int32_65_with_sentinels": (
                    torch.randint(0, 136, (65,), dtype=torch.int32),
                    128,
                    0,
                    127,
                ),
                # One bin past 1024 (beyond exact 16-bit counting), at value == max.
                "int32_4096_all_in_last_bin": (
                    torch.full((4096,), 127, dtype=torch.int32),
                    128,
                    0,
                    127,
                ),
                # The general rule for integers: several values per bin, and
                # values below min and above max.
                "int32_range_0_50": (
                    torch.randint(-5, 60, (192,), dtype=torch.int32),
                    10,
                    0,
                    50,
                ),
                # Every bin edge, one float step either side of it, NaN and +-inf.
                # With min=0 and max=1 the subtraction and division are exact; in
                # other ranges an edge value can land in the neighbouring bin
                # (see spyre_histc).
                "fp32_edges_nan_inf": (
                    torch.cat(
                        [
                            torch.linspace(0, 1, 11),
                            torch.linspace(0, 1, 11).nextafter(torch.tensor(2.0)),
                            torch.linspace(0, 1, 11).nextafter(torch.tensor(-2.0)),
                            torch.tensor([float("nan"), float("inf"), -float("inf")]),
                        ]
                    ),
                    10,
                    0,
                    1,
                ),
                # min == max: the data's own range.
                "fp32_auto_range": (torch.randn((256,)), 20, 0, 0),
                # Integer data sits on the bin edges of its own range (5..20 in 10
                # bins: every third value), where the scaled position is a whole
                # number.
                "int32_auto_range": (
                    (torch.arange(192) % 16 + 5).to(torch.int32),
                    10,
                    0,
                    0,
                ),
                # topk indices are int64 in most router code.
                "int64_192": (
                    torch.randint(0, 128, (192,), dtype=torch.int64),
                    128,
                    0,
                    127,
                ),
                "int32_bins_2048": (
                    torch.randint(0, 2048, (512,), dtype=torch.int32),
                    2048,
                    0,
                    2047,
                ),
                # TODO: N-D input. Flattening on the device works compiled for
                # int32/int64/float32, but not in eager mode or for unaligned
                # float16; when histc accepts N-D this becomes a positive case.
                "2d_input": (torch.rand((4, 64)), 10, 0, 1),
                # No elements: every count is zero.
                "empty_input": (torch.empty((0,)), 8, 0, 1),
                # fp16 inputs are multiples of 1/16, exact in device fp16, with
                # values below min and above max.
                "fp16_192": (
                    (torch.randint(-4, 21, (192,)) / 16).to(torch.float16),
                    8,
                    0,
                    1,
                ),
                "fp16_8": (
                    (torch.randint(-4, 21, (8,)) / 16).to(torch.float16),
                    8,
                    0,
                    1,
                ),
                "fp16_65": (
                    (torch.randint(-4, 21, (65,)) / 16).to(torch.float16),
                    8,
                    0,
                    1,
                ),
                # NaN, +-inf, both edges and values outside the range.
                "fp16_nan_inf": (
                    torch.tensor(
                        [float("nan"), float("inf"), -float("inf")]
                        + [0.5, 1.0, 0.0, -0.25, 1.25],
                        dtype=torch.float16,
                    ).repeat(16),
                    10,
                    0,
                    1,
                ),
                "fp16_auto_range": (
                    (torch.randint(-4, 21, (128,)) / 16).to(torch.float16),
                    20,
                    0,
                    0,
                ),
                # All positive and off the stick boundary: a padding zero read as
                # data would move the range's minimum.
                "fp16_auto_range_positive_100": (
                    ((torch.arange(100) % 13 + 8) / 16).to(torch.float16),
                    7,
                    0,
                    0,
                ),
                "fp16_auto_range_negative_100": (
                    (-(torch.arange(100) % 13 + 8) / 16).to(torch.float16),
                    7,
                    0,
                    0,
                ),
                # The most elements fp16 allows, all in one bin: the largest count.
                "fp16_1024_in_one_bin": (
                    torch.full((1024,), 0.5, dtype=torch.float16),
                    8,
                    0,
                    1,
                ),
                # The most bins fp16 allows.
                "fp16_bins_1024": (
                    (torch.randint(-4, 21, (192,)) / 16).to(torch.float16),
                    1024,
                    0,
                    1,
                ),
                "fp16_bins_1025": (
                    (torch.randint(-4, 21, (192,)) / 16).to(torch.float16),
                    1025,
                    0,
                    1,
                ),
                # The count compares every element with every bin. 32768 x 128
                # fp32 values is a 16 MB table, the largest the device counts.
                "int32_table_16mb": (
                    torch.randint(0, 128, (32768,), dtype=torch.int32),
                    128,
                    0,
                    127,
                ),
                # One element more: counted on the CPU (spyre::histc_cpu).
                "int32_table_over_16mb": (
                    torch.randint(0, 128, (32769,), dtype=torch.int32),
                    128,
                    0,
                    127,
                ),
                # On the CPU the bins are torch's own, so random values are exact.
                "fp32_table_over_16mb": (
                    torch.rand((32769,), dtype=torch.float32),
                    128,
                    0,
                    1,
                ),
                "fp32_table_over_16mb_auto_range": (
                    torch.rand((4097,), dtype=torch.float32),
                    1024,
                    0,
                    0,
                ),
                # TODO: an fp16 input is counted in fp16, exact only up to 1024.
                # When it is counted in fp32 this becomes a positive case.
                "fp16_1025_elements": (
                    (torch.randint(-4, 21, (1025,)) / 16).to(torch.float16),
                    8,
                    0,
                    1,
                ),
            },
            "expect_raise": {
                "2d_input": "histc: only 1-D input is supported",
                "fp16_bins_1025": "histc: float16 input supports at most 1024 bins",
                "fp16_1025_elements": (
                    "histc: float16 input supports at most 1024 elements"
                ),
            },
        },
        ("test", "test_masking_ops_cpu"): {
            "ops_dict": {
                "keep_by_index": torch.ops.spyre.keep_by_index,
                "mask_by_index": torch.ops.spyre.mask_by_index,
            },
            "param_sets": {
                **_masking_ops_params(torch.float16),
                **_masking_ops_params(torch.float32),
            },
        },
        ("test_reduce_keepdim0", "test_reduce_keepdim0_cpu"): {
            "ops_dict": CORE_REDUCTION_OPS_DICT,
            "param_sets": COMMON_REDUCTION_KEEPDIM_PARAM_SETS,
        },
        ("test_reduce_keepdim1", "test_reduce_keepdim1_cpu"): {
            "ops_dict": CORE_REDUCTION_OPS_DICT,
            "param_sets": COMMON_REDUCTION_KEEPDIM_PARAM_SETS,
        },
        ("test_reduce_edge_keepdim0", "test_reduce_keepdim0_cpu"): {
            "ops_dict": CORE_REDUCTION_OPS_DICT,
            "param_sets": CORE_REDUCTION_EDGE_KEEPDIM_PARAM_SETS,
        },
        ("test_reduce_edge_keepdim1", "test_reduce_keepdim1_cpu"): {
            "ops_dict": CORE_REDUCTION_OPS_DICT,
            "param_sets": CORE_REDUCTION_EDGE_KEEPDIM_PARAM_SETS,
        },
        ("test_reduce_multidim_keepdim0", "test_reduce_multidim_keepdim0_cpu"): {
            "ops_dict": CORE_REDUCTION_OPS_DICT,
            "param_sets": COMMON_REDUCTION_MULTIDIM_KEEPDIM_PARAM_SETS,
        },
        ("test_reduce_multidim_keepdim1", "test_reduce_multidim_keepdim1_cpu"): {
            "ops_dict": CORE_REDUCTION_OPS_DICT,
            "param_sets": COMMON_REDUCTION_MULTIDIM_KEEPDIM_PARAM_SETS,
        },
        ("test_reduce_edge_multidim_keepdim0", "test_reduce_multidim_keepdim0_cpu"): {
            "ops_dict": CORE_REDUCTION_OPS_DICT,
            "param_sets": CORE_REDUCTION_EDGE_MULTIDIM_KEEPDIM_PARAM_SETS,
        },
        ("test_reduce_edge_multidim_keepdim1", "test_reduce_multidim_keepdim1_cpu"): {
            "ops_dict": CORE_REDUCTION_OPS_DICT,
            "param_sets": CORE_REDUCTION_EDGE_MULTIDIM_KEEPDIM_PARAM_SETS,
        },
        ("test_mean_layout_multidim_keepdim0", "test_reduce_multidim_keepdim0_cpu"): {
            "ops_dict": {
                "mean": torch.mean,
            },
            "param_sets": {
                "5d_permuted_dim_1_neg1": (
                    (1, -1),
                    cached_randn((2, 48, 2, 256, 65), scale=0.01).permute(
                        0, 2, 3, 4, 1
                    ),
                ),
            },
        },
        ("test_mean_layout_multidim_keepdim1", "test_reduce_multidim_keepdim1_cpu"): {
            "ops_dict": {
                "mean": torch.mean,
            },
            "param_sets": {
                "5d_permuted_dim_1_neg1": (
                    (1, -1),
                    cached_randn((2, 48, 2, 256, 65), scale=0.01).permute(
                        0, 2, 3, 4, 1
                    ),
                ),
            },
        },
        ("test_int_reduce_keepdim0", "test_reduce_keepdim0_cpu"): {
            "ops_dict": {
                "amax": torch.amax,
                "amin": torch.amin,
            },
            "param_sets": INT_REDUCTION_KEEPDIM_PARAM_SETS,
        },
        ("test_int_reduce_keepdim1", "test_reduce_keepdim1_cpu"): {
            "ops_dict": {
                "amax": torch.amax,
                "amin": torch.amin,
            },
            "param_sets": INT_REDUCTION_KEEPDIM_PARAM_SETS,
        },
        # The (values, indices) tuple, so the argmax/argmin half compiles too.
        ("test_int_max_min_keepdim0", "test_tuple_reduce_keepdim0_cpu"): {
            "ops_dict": {
                "max": torch.max,
                "min": torch.min,
            },
            "param_sets": INT_REDUCTION_KEEPDIM_PARAM_SETS,
        },
        ("test_int_max_min_keepdim1", "test_tuple_reduce_keepdim1_cpu"): {
            "ops_dict": {
                "max": torch.max,
                "min": torch.min,
            },
            "param_sets": INT_REDUCTION_KEEPDIM_PARAM_SETS,
        },
        ("test_min_keepdim0", "test_reduce_keepdim0_cpu"): {
            "ops_dict": {
                "min": torch.min,
            },
            "param_sets": INDEX_REDUCTION_KEEPDIM_PARAM_SETS,
        },
        ("test_min_keepdim1", "test_reduce_keepdim1_cpu"): {
            "ops_dict": {
                "min": torch.min,
            },
            "param_sets": INDEX_REDUCTION_KEEPDIM_PARAM_SETS,
        },
        ("test_aminmax_keepdim0", "test_tuple_reduce_keepdim0_cpu"): {
            "ops_dict": {
                "aminmax": torch.aminmax,
            },
            "param_sets": INDEX_REDUCTION_KEEPDIM_PARAM_SETS,
        },
        ("test_aminmax_keepdim1", "test_tuple_reduce_keepdim1_cpu"): {
            "ops_dict": {
                "aminmax": torch.aminmax,
            },
            "param_sets": INDEX_REDUCTION_KEEPDIM_PARAM_SETS,
        },
        # Regression guard for LX producer/consumer physical ownership
        # (#3374, #3387). Two reductions over one pinned input may read it in a
        # different loop order from the boundary clone. The clone must commit
        # the consumers' accepted physical view before scheduling; otherwise a
        # core can read a slice another core wrote. aminmax was merely the first
        # op to expose the general shape.
        (
            "test_shared_input_two_reductions",
            "test_shared_input_two_reductions_base",
        ): {
            "ops_dict": SHARED_INPUT_TWO_REDUCTION_PAIRS,
            "param_sets": SHARED_INPUT_TWO_REDUCTION_PARAM_SETS,
        },
        ("test_vector_norm_keepdim0", "test_norm_keepdim0_cpu"): {
            "ops_dict": {
                "vector_norm": torch.linalg.vector_norm,
            },
            "param_sets": VECTOR_NORM_KEEPDIM_PARAM_SETS,
        },
        ("test_vector_norm_keepdim1", "test_norm_keepdim1_cpu"): {
            "ops_dict": {
                "vector_norm": torch.linalg.vector_norm,
            },
            "param_sets": VECTOR_NORM_KEEPDIM_PARAM_SETS,
        },
        ("test_matrix_norm_keepdim0", "test_norm_keepdim0_cpu"): {
            "ops_dict": {
                "matrix_norm": torch.linalg.matrix_norm,
            },
            "param_sets": {
                "fro_3d_dim_12": ("fro", (1, 2), cached_randn((2, 3, 4))),
                "ord1_4d_dim_23": (1, (2, 3), cached_randn((2, 5, 7, 8))),
                "ordinf_5d_dim_34": (
                    float("inf"),
                    (3, 4),
                    cached_randn((2, 3, 5, 7, 8)),
                ),
            },
        },
        ("test_matrix_norm_keepdim1", "test_norm_keepdim1_cpu"): {
            "ops_dict": {
                "matrix_norm": torch.linalg.matrix_norm,
            },
            "param_sets": {
                "fro_3d_dim_12": ("fro", (1, 2), cached_randn((2, 3, 4))),
                "ord1_4d_dim_23": (1, (2, 3), cached_randn((2, 5, 7, 8))),
                "ordinf_5d_dim_34": (
                    float("inf"),
                    (3, 4),
                    cached_randn((2, 3, 5, 7, 8)),
                ),
            },
        },
        ("test_linalg_norm_keepdim0", "test_norm_keepdim0_cpu"): {
            "ops_dict": {
                "linalg_norm": torch.linalg.norm,
            },
            "param_sets": {
                "vector_2d_dim_1": (2, 1, cached_randn((67, 256))),
                "matrix_3d_dim_12": ("fro", (1, 2), cached_randn((2, 3, 4))),
                "matrix_4d_dim_23": ("fro", (2, 3), cached_randn((2, 5, 7, 8))),
            },
        },
        ("test_linalg_norm_keepdim1", "test_norm_keepdim1_cpu"): {
            "ops_dict": {
                "linalg_norm": torch.linalg.norm,
            },
            "param_sets": {
                "vector_2d_dim_1": (2, 1, cached_randn((67, 256))),
                "matrix_3d_dim_12": ("fro", (1, 2), cached_randn((2, 3, 4))),
                "matrix_4d_dim_23": ("fro", (2, 3), cached_randn((2, 5, 7, 8))),
            },
        },
        ("test_t_1d", "test_t_1d_cpu"): {
            "param_sets": make_param_dict(
                [
                    ((3,),),
                ]
            ),
        },
        ("test_t_1d_contiguous", "test_t_1d_contiguous_cpu"): {
            "param_sets": make_param_dict(
                [
                    ((3,),),
                ]
            ),
        },
        ("test_t_2d", "test_t_2d_cpu"): {
            "param_sets": {
                **make_param_dict(
                    [
                        ((1088, 320),),
                        ((320, 320),),
                        ((49159, 4096),),
                        ((64, 128),),
                        ((128, 256),),
                        ((256, 512),),
                        ((64, 64),),
                        ((1, 64),),
                        ((64, 1),),
                        ((127, 131),),
                        ((1, 1),),
                    ]
                ),
                "16x32_f32": (cached_randn((16, 32), dtype=torch.float32),),
                "16x16_f32": (cached_randn((16, 16), dtype=torch.float32),),
            },
        },
        ("test_t_2d_contiguous", "test_t_2d_contiguous_cpu"): {
            "param_sets": make_param_dict(
                [
                    ((1088, 320),),
                    ((320, 320),),
                    ((49280, 4096),),
                    ((4096, 49280),),
                    ((49159, 4096),),
                    ((64, 128),),
                    ((128, 256),),
                    ((256, 512),),
                    ((64, 64),),
                    ((1, 64),),
                    ((64, 1),),
                    ((1, 1),),
                ]
            ),
            # Same per-core span limit as the large transposes above.
            "expect_raise": {"49159x4096": "per-core tensor span"},
        },
        # Reversal along a non-stick dim works; the stick (last) dim needs a
        # gather along the stick dimension, which the backend cannot do, and
        # a rank-1 flip is always a stick-dim flip. Before issue #3558 the
        # dim-0 cases compiled clean and returned the last slice broadcast
        # over the whole axis.
        ("test_flip", "test_flip_cpu"): {
            "param_sets": {
                "2d_dim_0": ([0], cached_randn((67, 256))),
                "2d_dim_neg2": ([-2], cached_randn((67, 256))),
                "2d_dim_0_aligned": ([0], cached_randn((64, 256))),
                "3d_dim_0": ([0], cached_randn((3, 5, 256))),
                "3d_dim_1": ([1], cached_randn((3, 5, 256))),
                "3d_dim_0_1": ([0, 1], cached_randn((3, 5, 256))),
                "4d_dim_0_2": ([0, 2], cached_randn((2, 3, 5, 256))),
                "2d_size1_dim_0": ([0], cached_randn((1, 256))),
                "2d_no_dims": ([], cached_randn((67, 256))),
                # Stick-dim reversals are unsupported and, rather than raising,
                # fault the card, so they cannot run as xfails.
                "2d_dim_1_stick": ([1], cached_randn((67, 256))),
                "1d_stick": ([0], cached_randn((256,))),
            },
            "device_fault": {
                "2d_dim_1_stick": "RAS::RUNTIMESCHEDULER::ComputeHardwareError (0x7b1b) "
                "leaves the card in StreamError",
                "1d_stick": "RAS::RUNTIMESCHEDULER::ComputeHardwareError (0x7b1b) leaves "
                "the card in StreamError",
            },
        },
        ("test_transpose_2d", "test_transpose_2d_cpu"): {
            "param_sets": {
                "dim_0_2": (
                    0,
                    2,
                    cached_randn((512, 256, 128), abs=True),
                ),
                "dim_1_2": (
                    1,
                    2,
                    cached_randn((512, 256, 128), abs=True),
                ),
                "dim_0_2_same_dim": (
                    0,
                    2,
                    cached_randn((128, 128, 128), abs=True),
                ),
                "dim_0_1": (
                    0,
                    1,
                    cached_randn((128, 64, 128), abs=True),
                ),
                "large_dim_0_1_nopad": (
                    0,
                    1,
                    cached_randn((769, 4096, 63), abs=True),
                ),
                "large_dim_0_2_nopad": (
                    0,
                    2,
                    cached_randn((769, 4096, 63), abs=True),
                ),
                "large_dim_1_2_nopad": (
                    1,
                    2,
                    cached_randn((769, 4096, 63), abs=True),
                ),
                "large_dim_0_1": (
                    0,
                    1,
                    cached_randn((769, 4096, 64), abs=True),
                ),
                "large_dim_0_2": (
                    0,
                    2,
                    cached_randn((769, 4096, 64), abs=True),
                ),
                "large_dim_1_2": (
                    1,
                    2,
                    cached_randn((769, 4096, 64), abs=True),
                ),
            },
        },
        ("test_transpose_2d_contiguous", "test_transpose_2d_contiguous_cpu"): {
            "param_sets": {
                "dim_0_2": (
                    0,
                    2,
                    cached_randn((512, 256, 128), abs=True),
                ),
                "dim_1_2": (
                    1,
                    2,
                    cached_randn((512, 256, 128), abs=True),
                ),
                "dim_0_2_same_dim": (
                    0,
                    2,
                    cached_randn((128, 128, 128), abs=True),
                ),
                "dim_0_1": (
                    0,
                    1,
                    cached_randn((128, 64, 128), abs=True),
                ),
                "large_dim_0_1_nopad": (
                    0,
                    1,
                    cached_randn((769, 4096, 63), abs=True),
                ),
                "large_dim_0_2_nopad": (
                    0,
                    2,
                    cached_randn((769, 4096, 63), abs=True),
                ),
                "large_dim_1_2_nopad": (
                    1,
                    2,
                    cached_randn((769, 4096, 63), abs=True),
                ),
                "large_dim_0_1": (
                    0,
                    1,
                    cached_randn((769, 4096, 64), abs=True),
                ),
                "large_dim_0_2": (
                    0,
                    2,
                    cached_randn((769, 4096, 64), abs=True),
                ),
                "large_dim_1_2": (
                    1,
                    2,
                    cached_randn((769, 4096, 64), abs=True),
                ),
            },
            # The per-core span of the 384.5 MB result exceeds the 256 MB hardware
            # limit; the lowering rejects it (raise_if_per_core_overflow).
            "expect_raise": {
                "large_dim_0_1": "per-core tensor span",
                "large_dim_0_1_nopad": "per-core tensor span",
                "large_dim_1_2": "per-core tensor span",
                "large_dim_1_2_nopad": "per-core tensor span",
            },
        },
        ("test_transpose_3d", "test_transpose_3d_cpu"): {
            "param_sets": {
                "dim_0_2": (
                    0,
                    2,
                    cached_randn((512, 256, 128), abs=True),
                ),
                "dim_1_2": (
                    1,
                    2,
                    cached_randn((512, 256, 128), abs=True),
                ),
                "dim_0_2_same_dim": (
                    0,
                    2,
                    cached_randn((128, 128, 128), abs=True),
                ),
                "dim_0_1": (
                    0,
                    1,
                    cached_randn((128, 64, 128), abs=True),
                ),
            }
        },
        ("test_transpose_3d_contiguous", "test_transpose_3d_contiguous_cpu"): {
            "param_sets": {
                "dim_0_2": (
                    0,
                    2,
                    cached_randn((512, 256, 128), abs=True),
                ),
                "dim_1_2": (
                    1,
                    2,
                    cached_randn((512, 256, 128), abs=True),
                ),
                "dim_0_2_same_dim": (
                    0,
                    2,
                    cached_randn((128, 128, 128), abs=True),
                ),
                "dim_0_1": (
                    0,
                    1,
                    cached_randn((128, 64, 128), abs=True),
                ),
            }
        },
        ("test_transpose_4d", "test_transpose_4d_cpu"): {
            "param_sets": {
                "dim_0_3": (
                    0,
                    3,
                    cached_randn((256, 3, 17, 64), abs=True),
                ),
                "dim_2_3": (
                    2,
                    3,
                    cached_randn((3, 17, 128, 256), abs=True),
                ),
                "dim_1_3": (
                    1,
                    3,
                    cached_randn((3, 256, 17, 64), abs=True),
                ),
                "dim_1_2": (
                    1,
                    2,
                    cached_randn((3, 256, 64, 64), abs=True),
                ),
                "dim_0_1": (
                    0,
                    1,
                    cached_randn((64, 25, 7, 64), abs=True),
                ),
            }
        },
        ("test_transpose_4d_contiguous", "test_transpose_4d_contiguous_cpu"): {
            "param_sets": {
                "dim_0_3": (
                    0,
                    3,
                    cached_randn((256, 3, 17, 64), abs=True),
                ),
                "dim_2_3": (
                    2,
                    3,
                    cached_randn((3, 17, 128, 256), abs=True),
                ),
                "dim_1_3": (
                    1,
                    3,
                    cached_randn((3, 256, 17, 64), abs=True),
                ),
                "dim_1_2": (
                    1,
                    2,
                    cached_randn((3, 256, 64, 64), abs=True),
                ),
                "dim_0_1": (
                    0,
                    1,
                    cached_randn((64, 25, 7, 64), abs=True),
                ),
            }
        },
        ("test_restickify_add_transpose", "test_restickify_add_transpose_cpu"): {
            "param_sets": {
                "10x20_add_transpose": (
                    cached_randn((10, 20)),
                    cached_randn((20, 10)),
                ),
                "7x13_add_transpose": (
                    cached_randn((7, 13)),
                    cached_randn((13, 7)),
                ),
                "64x129_add_transpose": (
                    cached_randn((64, 129)),
                    cached_randn((129, 64)),
                ),
                "10x20_add_transpose_fp32": (
                    cached_randn((10, 20), dtype=torch.float32),
                    cached_randn((20, 10), dtype=torch.float32),
                ),
                "7x13_add_transpose_fp32": (
                    cached_randn((7, 13), dtype=torch.float32),
                    cached_randn((13, 7), dtype=torch.float32),
                ),
                "64x129_add_transpose_fp32": (
                    cached_randn((64, 129), dtype=torch.float32),
                    cached_randn((129, 64), dtype=torch.float32),
                ),
                "10x20_add_transpose_int32": (
                    torch.randint(0, 100, (10, 20), dtype=torch.int32),
                    torch.randint(0, 100, (20, 10), dtype=torch.int32),
                ),
                "7x13_add_transpose_int32": (
                    torch.randint(0, 100, (7, 13), dtype=torch.int32),
                    torch.randint(0, 100, (13, 7), dtype=torch.int32),
                ),
                "64x129_add_transpose_int32": (
                    torch.randint(0, 100, (64, 129), dtype=torch.int32),
                    torch.randint(0, 100, (129, 64), dtype=torch.int32),
                ),
                "10x20_add_transpose_int64": (
                    torch.randint(0, 100, (10, 20), dtype=torch.int64),
                    torch.randint(0, 100, (20, 10), dtype=torch.int64),
                ),
                "7x13_add_transpose_int64": (
                    torch.randint(0, 100, (7, 13), dtype=torch.int64),
                    torch.randint(0, 100, (13, 7), dtype=torch.int64),
                ),
                "64x129_add_transpose_int64": (
                    torch.randint(0, 100, (64, 129), dtype=torch.int64),
                    torch.randint(0, 100, (129, 64), dtype=torch.int64),
                ),
            },
        },
        ("test_restickify_clone", "test_restickify_clone_cpu"): {
            "param_sets": {
                "10x20_clone_fp16": (cached_randn((10, 20)),),
                "7x13_clone_fp16": (cached_randn((7, 13)),),
                "64x129_clone_fp16": (cached_randn((64, 129)),),
                "10x20_clone_fp32": (cached_randn((10, 20), dtype=torch.float32),),
                "7x13_clone_fp32": (cached_randn((7, 13), dtype=torch.float32),),
                "64x129_clone_fp32": (cached_randn((64, 129), dtype=torch.float32),),
                "10x20_clone_int32": (
                    torch.randint(0, 100, (10, 20), dtype=torch.int32),
                ),
                "7x13_clone_int32": (
                    torch.randint(0, 100, (7, 13), dtype=torch.int32),
                ),
                "64x129_clone_int32": (
                    torch.randint(0, 100, (64, 129), dtype=torch.int32),
                ),
                "10x20_clone_int64": (
                    torch.randint(0, 100, (10, 20), dtype=torch.int64),
                ),
                "7x13_clone_int64": (
                    torch.randint(0, 100, (7, 13), dtype=torch.int64),
                ),
                "64x129_clone_int64": (
                    torch.randint(0, 100, (64, 129), dtype=torch.int64),
                ),
            }
        },
        ("test_cmp", "test_binary_op_cpu"): {
            "ops_dict": {
                "eq": torch.eq,
                "ne": torch.ne,
                "ge": torch.ge,
                "le": torch.le,
                "gt": torch.gt,
                "lt": torch.lt,
            },
            "param_sets": {
                "1d": (
                    torch.ceil(cached_randn((256,), abs=True, scale=10.0)).to(
                        dtype=torch.float16
                    ),
                    torch.ceil(cached_randn((256,), abs=True, scale=9.9)).to(
                        dtype=torch.float16
                    ),
                ),
                "2d": (
                    torch.ceil(cached_randn((64, 128), abs=True, scale=10.0)).to(
                        dtype=torch.float16
                    ),
                    torch.ceil(cached_randn((64, 128), abs=True, scale=9.9)).to(
                        dtype=torch.float16
                    ),
                ),
                "3d": (
                    torch.ceil(cached_randn((2, 32, 128), abs=True, scale=10.0)).to(
                        dtype=torch.float16
                    ),
                    torch.ceil(cached_randn((2, 32, 128), abs=True, scale=9.9)).to(
                        dtype=torch.float16
                    ),
                ),
                "broadcast": (
                    torch.ceil(cached_randn((256, 256), abs=True, scale=10.0)).to(
                        dtype=torch.float16
                    ),
                    torch.ceil(cached_randn((256,), abs=True, scale=9.9)).to(
                        dtype=torch.float16
                    ),
                ),
                "signed_zero": (
                    torch.tensor([-0.0, 0.0, -0.0, 0.0], dtype=torch.float16),
                    torch.tensor([0.0, -0.0, 0.0, -0.0], dtype=torch.float16),
                ),
                "fp32_1d": (
                    torch.ceil(
                        cached_randn((256,), abs=True, scale=10.0, dtype=torch.float32)
                    ),
                    torch.ceil(
                        cached_randn((256,), abs=True, scale=9.9, dtype=torch.float32)
                    ),
                ),
                "fp32_2d": (
                    torch.ceil(
                        cached_randn(
                            (64, 128), abs=True, scale=10.0, dtype=torch.float32
                        )
                    ),
                    torch.ceil(
                        cached_randn(
                            (64, 128), abs=True, scale=9.9, dtype=torch.float32
                        )
                    ),
                ),
                "fp32_3d": (
                    torch.ceil(
                        cached_randn(
                            (2, 32, 128), abs=True, scale=10.0, dtype=torch.float32
                        )
                    ),
                    torch.ceil(
                        cached_randn(
                            (2, 32, 128), abs=True, scale=9.9, dtype=torch.float32
                        )
                    ),
                ),
                "fp32_broadcast": (
                    torch.ceil(
                        cached_randn(
                            (256, 256), abs=True, scale=10.0, dtype=torch.float32
                        )
                    ),
                    torch.ceil(
                        cached_randn((256,), abs=True, scale=9.9, dtype=torch.float32)
                    ),
                ),
                "fp32_signed_zero": (
                    torch.tensor([-0.0, 0.0, -0.0, 0.0], dtype=torch.float32),
                    torch.tensor([0.0, -0.0, 0.0, -0.0], dtype=torch.float32),
                ),
                "4d": (
                    torch.ceil(
                        cached_randn((8, 64, 128, 128), abs=True, scale=10.0)
                    ).to(dtype=torch.float16),
                    torch.ceil(cached_randn((8, 64, 128, 128), abs=True, scale=9.9)).to(
                        dtype=torch.float16
                    ),
                ),
                "5d": (
                    torch.ceil(cached_randn((1, 2, 3, 4, 5), abs=True, scale=10.0)).to(
                        dtype=torch.float16
                    ),
                    torch.ceil(cached_randn((1, 2, 3, 4, 5), abs=True, scale=9.9)).to(
                        dtype=torch.float16
                    ),
                ),
                "5d_equal_tensors": (
                    torch.ones((1, 1, 7, 13, 19), dtype=torch.float16),
                    torch.ones((1, 1, 7, 13, 19), dtype=torch.float16),
                ),
                "5d_unequal_tensors": (
                    torch.ones((2, 3, 16, 112, 112), dtype=torch.float16),
                    torch.zeros((2, 3, 16, 112, 112), dtype=torch.float16),
                ),
                "5d_inf": (
                    torch.full((2, 3, 4, 5, 6), float("inf"), dtype=torch.float16),
                    torch.ceil(cached_randn((2, 3, 4, 5, 6), abs=True, scale=9.9)).to(
                        dtype=torch.float16
                    ),
                ),
            },
        },
        # -----------------------------------------------------------------------
        # int64 scalar comparisons: all 6 ops, multiple shapes.
        # The int64→fp32 conversion falls back to CPU (FallbackWarning expected);
        # the comparison itself runs compiled on Spyre.
        # -----------------------------------------------------------------------
        ("test_cmp_int64_scalar", "test_cmp_int64_scalar_cpu"): {
            "ops_dict": {
                "eq": torch.eq,
                "ne": torch.ne,
                "lt": torch.lt,
                "le": torch.le,
                "gt": torch.gt,
                "ge": torch.ge,
            },
            "param_sets": {
                # 1-D: model case — e.g. expert_ids_g >= num_experts
                # (grouped_mm_experts_forward in HuggingFace Transformers MoE)
                # https://github.com/huggingface/transformers/blob/v5.14.1/src/transformers/integrations/moe.py#L426
                "1d_272_scalar128": (
                    torch.randint(0, 1000, (272,), dtype=torch.int64),
                    128,
                ),
                # 1-D: stick-aligned
                "1d_256_scalar128": (
                    torch.randint(0, 1000, (256,), dtype=torch.int64),
                    128,
                ),
                # 1-D: small non-aligned
                "1d_44_scalar32": (
                    torch.randint(0, 1000, (44,), dtype=torch.int64),
                    32,
                ),
                # 2-D: stick-aligned last dim
                "2d_4x64_scalar500": (
                    torch.randint(0, 1000, (4, 64), dtype=torch.int64),
                    500,
                ),
                # 2-D: non-aligned last dim (restickified by layout propagation)
                "2d_7x44_scalar32": (
                    torch.randint(0, 1000, (7, 44), dtype=torch.int64),
                    32,
                ),
                # 2-D: non-contiguous int64 (stride (64,1)) vs scalar
                "2d_1x64_noncontig_scalar0": (
                    torch.randint(0, 100, (1, 64), dtype=torch.int64).as_strided(
                        (1, 64), (64, 1)
                    ),
                    0,
                ),
                # 3-D: stick-aligned
                "3d_2x4x64_scalar500": (
                    torch.randint(0, 1000, (2, 4, 64), dtype=torch.int64),
                    500,
                ),
                # 3-D: non-aligned
                "3d_3x5x44_scalar32": (
                    torch.randint(0, 1000, (3, 5, 44), dtype=torch.int64),
                    32,
                ),
                # 4-D: stick-aligned
                "4d_2x3x4x64_scalar500": (
                    torch.randint(0, 1000, (2, 3, 4, 64), dtype=torch.int64),
                    500,
                ),
                # 4-D: non-aligned
                "4d_2x3x4x44_scalar32": (
                    torch.randint(0, 1000, (2, 3, 4, 44), dtype=torch.int64),
                    32,
                ),
                # 0-dim: regression guard for rank-0 integer compare promotion.
                # INT_TO_FLOAT promotes int64 to fp32 before the compare, so the
                # scalar must be < 2^24 to be represented exactly in fp32.
                # Two fixed pairs: one equal, one not, so every op has a
                # meaningful expected result (randint vs a constant can only
                # ever hit one branch for eq/ne).
                "0dim_scalar_eq": (
                    torch.tensor(500, dtype=torch.int64),
                    500,
                ),
                "0dim_scalar_ne": (
                    torch.tensor(499, dtype=torch.int64),
                    500,
                ),
            },
        },
        # -----------------------------------------------------------------------
        # int64 tensor-vs-tensor comparisons: all 6 ops, multiple shapes.
        # -----------------------------------------------------------------------
        ("test_cmp_int64_tensor", "test_cmp_int64_tensor_cpu"): {
            "ops_dict": {
                "eq": torch.eq,
                "ne": torch.ne,
                "lt": torch.lt,
                "le": torch.le,
                "gt": torch.gt,
                "ge": torch.ge,
            },
            "param_sets": {
                "1d_64": (
                    torch.randint(0, 1000, (64,), dtype=torch.int64),
                    torch.randint(0, 1000, (64,), dtype=torch.int64),
                ),
                # 1-D: non-stick-aligned (CPU fallback for int32tofp32 on 1D non-32-aligned)
                "1d_272": (
                    torch.randint(0, 1000, (272,), dtype=torch.int64),
                    torch.randint(0, 1000, (272,), dtype=torch.int64),
                ),
                "1d_44": (
                    torch.randint(0, 1000, (44,), dtype=torch.int64),
                    torch.randint(0, 1000, (44,), dtype=torch.int64),
                ),
                "2d_4x64": (
                    torch.randint(0, 1000, (4, 64), dtype=torch.int64),
                    torch.randint(0, 1000, (4, 64), dtype=torch.int64),
                ),
                "2d_7x44": (
                    torch.randint(0, 1000, (7, 44), dtype=torch.int64),
                    torch.randint(0, 1000, (7, 44), dtype=torch.int64),
                ),
                "3d_2x4x64": (
                    torch.randint(0, 1000, (2, 4, 64), dtype=torch.int64),
                    torch.randint(0, 1000, (2, 4, 64), dtype=torch.int64),
                ),
                "3d_3x5x44": (
                    torch.randint(0, 1000, (3, 5, 44), dtype=torch.int64),
                    torch.randint(0, 1000, (3, 5, 44), dtype=torch.int64),
                ),
                # broadcast: [1,1,1,2048] vs [1,1,heads,1] — typical attention mask pattern
                "4d_broadcast_12heads": (
                    torch.randint(0, 1000, (2048,), dtype=torch.int64).as_strided(
                        [1, 1, 1, 2048], [2048, 2048, 2048, 1]
                    ),
                    torch.randint(0, 1000, (12,), dtype=torch.int64).as_strided(
                        [1, 1, 12, 1], [12, 12, 1, 1]
                    ),
                ),
                "4d_broadcast_14heads": (
                    torch.randint(0, 1000, (2048,), dtype=torch.int64).as_strided(
                        [1, 1, 1, 2048], [2048, 2048, 2048, 1]
                    ),
                    torch.randint(0, 1000, (14,), dtype=torch.int64).as_strided(
                        [1, 1, 14, 1], [14, 14, 1, 1]
                    ),
                ),
                "4d_broadcast_855heads": (
                    torch.randint(0, 1000, (2048,), dtype=torch.int64).as_strided(
                        [1, 1, 1, 2048], [2048, 2048, 2048, 1]
                    ),
                    torch.randint(0, 1000, (855,), dtype=torch.int64).as_strided(
                        [1, 1, 855, 1], [855, 855, 1, 1]
                    ),
                ),
                "4d_broadcast_41heads": (
                    torch.randint(0, 1000, (2048,), dtype=torch.int64).as_strided(
                        [1, 1, 1, 2048], [2048, 2048, 2048, 1]
                    ),
                    torch.randint(0, 1000, (41,), dtype=torch.int64).as_strided(
                        [1, 1, 41, 1], [41, 41, 1, 1]
                    ),
                ),
                "4d_broadcast_29heads": (
                    torch.randint(0, 1000, (2048,), dtype=torch.int64).as_strided(
                        [1, 1, 1, 2048], [2048, 2048, 2048, 1]
                    ),
                    torch.randint(0, 1000, (29,), dtype=torch.int64).as_strided(
                        [1, 1, 29, 1], [29, 29, 1, 1]
                    ),
                ),
                # 0-dim tensor-vs-tensor: regression for #5093.
                "0dim_tensor_eq": (
                    torch.tensor(500, dtype=torch.int64),
                    torch.tensor(500, dtype=torch.int64),
                ),
                "0dim_tensor_ne": (
                    torch.tensor(499, dtype=torch.int64),
                    torch.tensor(500, dtype=torch.int64),
                ),
            },
        },
        # -----------------------------------------------------------------------
        # int32 scalar comparisons: all 6 ops, multiple shapes.
        # int32 inputs are cast to fp32 inside the lowering (int32tofp32 OpFunc).
        # -----------------------------------------------------------------------
        ("test_cmp_int32_scalar", "test_cmp_int32_scalar_cpu"): {
            "ops_dict": {
                "eq": torch.eq,
                "ne": torch.ne,
                "lt": torch.lt,
                "le": torch.le,
                "gt": torch.gt,
                "ge": torch.ge,
            },
            "param_sets": {
                # 1-D: stick-aligned
                "1d_256_scalar128": (
                    torch.randint(0, 1000, (256,), dtype=torch.int32),
                    128,
                ),
                # 1-D: non-aligned
                "1d_44_scalar32": (
                    torch.randint(0, 1000, (44,), dtype=torch.int32),
                    32,
                ),
                # 2-D: stick-aligned last dim
                "2d_4x64_scalar500": (
                    torch.randint(0, 1000, (4, 64), dtype=torch.int32),
                    500,
                ),
                # 2-D: non-aligned last dim
                "2d_7x44_scalar32": (
                    torch.randint(0, 1000, (7, 44), dtype=torch.int32),
                    32,
                ),
                # 3-D
                "3d_2x4x64_scalar500": (
                    torch.randint(0, 1000, (2, 4, 64), dtype=torch.int32),
                    500,
                ),
                # 4-D
                "4d_2x3x4x64_scalar500": (
                    torch.randint(0, 1000, (2, 3, 4, 64), dtype=torch.int32),
                    500,
                ),
                # 0-dim: regression guard for rank-0 integer compare promotion.
                # INT_TO_FLOAT promotes int32 to fp32 before the compare, so the
                # scalar must be < 2^24 to be represented exactly in fp32; 500 < 2^24.
                # Two fixed pairs: one equal, one not.
                "0dim_scalar_eq": (
                    torch.tensor(500, dtype=torch.int32),
                    500,
                ),
                "0dim_scalar_ne": (
                    torch.tensor(499, dtype=torch.int32),
                    500,
                ),
            },
        },
        # -----------------------------------------------------------------------
        # int32 tensor-vs-tensor comparisons: all 6 ops, multiple shapes.
        # -----------------------------------------------------------------------
        ("test_cmp_int32_tensor", "test_cmp_int32_tensor_cpu"): {
            "ops_dict": {
                "eq": torch.eq,
                "ne": torch.ne,
                "lt": torch.lt,
                "le": torch.le,
                "gt": torch.gt,
                "ge": torch.ge,
            },
            "param_sets": {
                # 1-D: stick-aligned
                "1d_64": (
                    torch.randint(0, 1000, (64,), dtype=torch.int32),
                    torch.randint(0, 1000, (64,), dtype=torch.int32),
                ),
                # 1-D: non-aligned
                "1d_44": (
                    torch.randint(0, 1000, (44,), dtype=torch.int32),
                    torch.randint(0, 1000, (44,), dtype=torch.int32),
                ),
                # 2-D
                "2d_4x64": (
                    torch.randint(0, 1000, (4, 64), dtype=torch.int32),
                    torch.randint(0, 1000, (4, 64), dtype=torch.int32),
                ),
                "2d_7x44": (
                    torch.randint(0, 1000, (7, 44), dtype=torch.int32),
                    torch.randint(0, 1000, (7, 44), dtype=torch.int32),
                ),
                # 3-D
                "3d_2x4x64": (
                    torch.randint(0, 1000, (2, 4, 64), dtype=torch.int32),
                    torch.randint(0, 1000, (2, 4, 64), dtype=torch.int32),
                ),
                # broadcast: [1,1,1,64] vs [1,1,8,1]
                "4d_broadcast": (
                    torch.randint(0, 1000, (64,), dtype=torch.int32).as_strided(
                        [1, 1, 1, 64], [64, 64, 64, 1]
                    ),
                    torch.randint(0, 1000, (8,), dtype=torch.int32).as_strided(
                        [1, 1, 8, 1], [8, 8, 1, 1]
                    ),
                ),
                # 0-dim tensor-vs-tensor: regression for #5093.
                "0dim_tensor_eq": (
                    torch.tensor(500, dtype=torch.int32),
                    torch.tensor(500, dtype=torch.int32),
                ),
                "0dim_tensor_ne": (
                    torch.tensor(499, dtype=torch.int32),
                    torch.tensor(500, dtype=torch.int32),
                ),
            },
        },
        # -----------------------------------------------------------------------
        # Python scalar operands, across tensor dtypes and scalar KINDS.
        #
        # A Python number dispatches the .Scalar overload, and
        # type_promotion_kind=None means Inductor does not wrap it: it reaches the
        # lowering as a bare int/float with no get_dtype, so to_dtype cannot be
        # applied and only its kind is coerced (int -> float). The operand dtype
        # therefore comes from the TENSOR alone.
        #
        # That is safe because a Python scalar is torch's weakest promotion
        # category and never widens the tensor it is compared against -- fp16 x
        # 2.5 stays an fp16 compare, as in eager. The one case where this file's
        # helper deliberately disagrees with torch is a bool tensor (torch would
        # promote to fp32; a device bool is already stored in a numeric fp16/fp32
        # format and compares directly), which is why bool x scalar is covered
        # here: the existing scalar families are int32/int64/float only.
        #
        # Scalars that do not survive the operand dtype are included on purpose --
        # 1e5 overflows fp16 to inf, and eager does the same, so they agree.
        # -----------------------------------------------------------------------
        ("test_cmp_scalar_dtypes", "test_cmp_scalar_dtypes_cpu"): {
            "ops_dict": {
                "eq": torch.eq,
                "ne": torch.ne,
                "lt": torch.lt,
                "le": torch.le,
                "gt": torch.gt,
                "ge": torch.ge,
            },
            "param_sets": {
                # bool tensor: the all-bool short-circuit in _cmp_operand_dtype
                "bool_int_scalar": (torch.tensor([True, False] * 128), 1),
                "bool_float_scalar": (torch.tensor([True, False] * 128), 0.5),
                # float tensor vs the OTHER kind of scalar than its own
                "fp16_int_scalar": (
                    torch.ceil(cached_randn((256,), abs=True, scale=10.0)).to(
                        dtype=torch.float16
                    ),
                    3,
                ),
                "fp32_int_scalar": (
                    torch.ceil(
                        cached_randn((256,), abs=True, scale=10.0, dtype=torch.float32)
                    ),
                    3,
                ),
                # scalar not representable in the operand dtype: fp16 -> inf
                "fp16_overflow_scalar": (
                    torch.ceil(cached_randn((256,), abs=True, scale=10.0)).to(
                        dtype=torch.float16
                    ),
                    100000.0,
                ),
                # int tensor vs a float scalar: promotes to fp32 either way
                "int32_float_scalar": (
                    torch.randint(0, 100, (256,), dtype=torch.int32),
                    2.5,
                ),
            },
        },
        # -----------------------------------------------------------------------
        # Mixed-dtype comparisons: the two operands do not share a dtype, so the
        # lowering has to promote them to a common one (torch semantics: the wider
        # float wins, an integer promotes to the other side's float type).
        #
        # How each promotion is executed differs, and the distinction matters more
        # than the pass/fail column suggests:
        #
        #   int32 x fp32 -> fp32 : int32tofp32 is 4B -> 4B, so the EA is unchanged
        #                          and this runs entirely on device. The only
        #                          genuinely on-device mixed case here.
        #
        # Promoting to fp16 also inherits fp16's 11-bit significand, so integers
        # above 2048 lose their distinction. That is not a divergence: eager does
        # the identical promotion, so CPU and device agree on the same rounded
        # answer. Operands here stay small; the analogous fp32 boundary is covered
        # by the bigint family below.
        # -----------------------------------------------------------------------
        ("test_cmp_mixed_dtype", "test_cmp_mixed_dtype_cpu"): {
            "ops_dict": {
                "eq": torch.eq,
                "ne": torch.ne,
                "lt": torch.lt,
                "le": torch.le,
                "gt": torch.gt,
                "ge": torch.ge,
            },
            "expect_raise": {
                "int32_fp16_1d256": _BOOL_RESULT_MIXED_DTYPES_REASON,
                "fp16_int32_1d256": _BOOL_RESULT_MIXED_DTYPES_REASON,
                "int32_fp16_2d4x64": _BOOL_RESULT_MIXED_DTYPES_REASON,
                "int64_fp16_1d256": _BOOL_RESULT_MIXED_DTYPES_REASON,
                "fp16_int64_1d256": _BOOL_RESULT_MIXED_DTYPES_REASON,
            },
            "param_sets": {
                "fp16_fp32_1d256": (
                    torch.ceil(cached_randn((256,), abs=True, scale=10.0)).to(
                        dtype=torch.float16
                    ),
                    torch.ceil(
                        cached_randn((256,), abs=True, scale=9.9, dtype=torch.float32)
                    ),
                ),
                "fp32_fp16_1d256": (
                    torch.ceil(
                        cached_randn((256,), abs=True, scale=10.0, dtype=torch.float32)
                    ),
                    torch.ceil(cached_randn((256,), abs=True, scale=9.9)).to(
                        dtype=torch.float16
                    ),
                ),
                "fp16_fp32_2d4x64": (
                    torch.ceil(cached_randn((4, 64), abs=True, scale=10.0)).to(
                        dtype=torch.float16
                    ),
                    torch.ceil(
                        cached_randn((4, 64), abs=True, scale=9.9, dtype=torch.float32)
                    ),
                ),
                "fp32_fp16_2d4x64": (
                    torch.ceil(
                        cached_randn((4, 64), abs=True, scale=10.0, dtype=torch.float32)
                    ),
                    torch.ceil(cached_randn((4, 64), abs=True, scale=9.9)).to(
                        dtype=torch.float16
                    ),
                ),
                # fp16 vs a broadcaster at the stick dim: skipped, result incorrect
                "fp16_fp32_bcast_stick": (
                    torch.ceil(cached_randn((4, 64), abs=True, scale=10.0)).to(
                        dtype=torch.float16
                    ),
                    torch.ceil(
                        cached_randn((4, 1), abs=True, scale=9.9, dtype=torch.float32)
                    ),
                ),
                "fp16_fp32_bcast_0dim": (
                    torch.ceil(cached_randn((4, 64), abs=True, scale=10.0)).to(
                        dtype=torch.float16
                    ),
                    torch.tensor(2.0, dtype=torch.float32),
                ),
                # int32 -> fp16 gives a staggered operand (see the header above)
                "int32_fp16_1d256": (
                    torch.randint(0, 100, (256,), dtype=torch.int32),
                    torch.ceil(cached_randn((256,), abs=True, scale=50.0)).to(
                        dtype=torch.float16
                    ),
                ),
                "fp16_int32_1d256": (
                    torch.ceil(cached_randn((256,), abs=True, scale=50.0)).to(
                        dtype=torch.float16
                    ),
                    torch.randint(0, 100, (256,), dtype=torch.int32),
                ),
                "int32_fp16_2d4x64": (
                    torch.randint(0, 100, (4, 64), dtype=torch.int32),
                    torch.ceil(cached_randn((4, 64), abs=True, scale=50.0)).to(
                        dtype=torch.float16
                    ),
                ),
                # int32 -> fp32: 4B->4B, EA unchanged, genuinely on device
                "int32_fp32_1d256": (
                    torch.randint(0, 100, (256,), dtype=torch.int32),
                    torch.ceil(
                        cached_randn((256,), abs=True, scale=50.0, dtype=torch.float32)
                    ),
                ),
                "int32_fp32_2d4x64": (
                    torch.randint(0, 100, (4, 64), dtype=torch.int32),
                    torch.ceil(
                        cached_randn((4, 64), abs=True, scale=50.0, dtype=torch.float32)
                    ),
                ),
                # int64 x float16 -> float16: staggered, as for int32
                "int64_fp16_1d256": (
                    torch.randint(0, 100, (256,), dtype=torch.int64),
                    torch.ceil(cached_randn((256,), abs=True, scale=50.0)).to(
                        dtype=torch.float16
                    ),
                ),
                "fp16_int64_1d256": (
                    torch.ceil(cached_randn((256,), abs=True, scale=50.0)).to(
                        dtype=torch.float16
                    ),
                    torch.randint(0, 100, (256,), dtype=torch.int64),
                ),
                # int64 x float32 -> float32: int64->fp32 falls back to CPU,
                # compare on device in fp32
                "int64_fp32_1d256": (
                    torch.randint(0, 100, (256,), dtype=torch.int64),
                    torch.ceil(
                        cached_randn((256,), abs=True, scale=50.0, dtype=torch.float32)
                    ),
                ),
                "fp32_int64_1d256": (
                    torch.ceil(
                        cached_randn((256,), abs=True, scale=50.0, dtype=torch.float32)
                    ),
                    torch.randint(0, 100, (256,), dtype=torch.int64),
                ),
                # int64 x int32 -> float32: both cast to fp32
                "int64_int32_1d256": (
                    torch.randint(0, 100, (256,), dtype=torch.int64),
                    torch.randint(0, 100, (256,), dtype=torch.int32),
                ),
                "int32_int64_1d256": (
                    torch.randint(0, 100, (256,), dtype=torch.int32),
                    torch.randint(0, 100, (256,), dtype=torch.int64),
                ),
            },
        },
        # -----------------------------------------------------------------------
        # Large integers: int -> fp32 is LOSSY. fp32 carries a 24-bit significand,
        # so above 2**24 the gaps between representable values exceed 1 and two
        # distinct integers can round to the same float. Once they do, they
        # compare EQUAL on device, which inverts the answer for every op.
        #
        # At 2e9 the fp32 ulp is 128, so operands 1 apart always collapse. The
        # operands below interleave a>b and a<b so that all six ops are wrong
        # (with a single ordering, two of the six would agree by coincidence:
        # collapsing a>b to a==b leaves `lt` and `ge` unchanged).
        #
        # The hardware has no integer compare, so a single fp32 element cannot be
        # exact. These cases are expect_fail to record the boundary rather than to
        # demand a fix; anything relying on exact large-int compares must stay off
        # device for now.
        #
        # Exactness over the full integer range is reachable as a future extension
        # -- split the integer into 24-bit-or-less limbs across the mantissas of
        # several fp32 elements and compare limb by limb -- but a single element is
        # already exact for every integer an LLM actually compares (token ids,
        # positions, sequence lengths, mask indices), so the single-element form is
        # a deliberate choice. If that changes, these three cases are the ones that
        # will XPASS.
        # -----------------------------------------------------------------------
        ("test_cmp_bigint", "test_cmp_bigint_cpu"): {
            "ops_dict": {
                "eq": torch.eq,
                "ne": torch.ne,
                "lt": torch.lt,
                "le": torch.le,
                "gt": torch.gt,
                "ge": torch.ge,
            },
            "expect_fail": {
                "int32_2e9": _CMP_BIGINT_REASON,
                "int64_2e9": _CMP_BIGINT_REASON,
                "int32_max": _CMP_BIGINT_REASON,
            },
            "param_sets": {
                "int32_2e9": (
                    torch.tensor([2000000000, 2000000001] * 32, dtype=torch.int32),
                    torch.tensor([2000000001, 2000000000] * 32, dtype=torch.int32),
                ),
                "int64_2e9": (
                    torch.tensor([2000000000, 2000000001] * 32, dtype=torch.int64),
                    torch.tensor([2000000001, 2000000000] * 32, dtype=torch.int64),
                ),
                "int32_max": (
                    torch.tensor([2147483647, 2147483646] * 32, dtype=torch.int32),
                    torch.tensor([2147483646, 2147483647] * 32, dtype=torch.int32),
                ),
                # control: below 2**24 every integer is exact in fp32
                "int32_small": (
                    torch.tensor([1000, 1001] * 32, dtype=torch.int32),
                    torch.tensor([1001, 1000] * 32, dtype=torch.int32),
                ),
                "int64_small": (
                    torch.tensor([1000, 1001] * 32, dtype=torch.int64),
                    torch.tensor([1001, 1000] * 32, dtype=torch.int64),
                ),
            },
        },
        ("test_ne_scalar_eager", "test_ne_scalar_eager_cpu"): {
            "expect_fail": {
                "int64_above_2e24": _CMP_BIGINT_REASON,
                "fp16_nan": (
                    "a NaN operand gives False for ne on device, True on CPU: "
                    "spyreop.compare predicates are IEEE-ordered, same as "
                    "torch.compile (#5190)"
                ),
            },
            "param_sets": {
                "fp16_int_scalar": (torch.arange(8, dtype=torch.float16), 3),
                "fp16_float_scalar": (torch.arange(8, dtype=torch.float16), 3.0),
                "int64_int_scalar": (torch.arange(8, dtype=torch.int64), 3),
                "int32_int_scalar": (torch.arange(8, dtype=torch.int32), 3),
                "int64_float_scalar": (torch.arange(8, dtype=torch.int64), 3.0),
                "bool_int_scalar": (torch.tensor([True, False] * 4), 1),
                "int64_unaligned_130": (torch.arange(130, dtype=torch.int64), 3),
                "fp16_2d": (torch.arange(128, dtype=torch.float16).reshape(8, 16), 3),
                "fp16_transposed": (
                    torch.arange(128, dtype=torch.float16).reshape(8, 16),
                    3,
                    lambda x, s: x.t() != s,
                ),
                "fp16_0dim": (torch.tensor(3.0, dtype=torch.float16), 3),
                "fp16_inf": (
                    torch.tensor([1.0, float("inf"), float("-inf"), 3.0] * 16).to(
                        torch.float16
                    ),
                    float("inf"),
                ),
                "fp16_out": (
                    torch.arange(8, dtype=torch.float16),
                    3.0,
                    lambda x, s: torch.ne(
                        x,
                        s,
                        out=torch.empty(x.shape, dtype=torch.bool, device=x.device),
                    ),
                ),
                "fp16_inplace": (
                    torch.arange(8, dtype=torch.float16),
                    3,
                    lambda x, s: x.clone().ne_(s),
                ),
                "int64_above_2e24": (
                    torch.tensor(
                        [2**24, 2**24 + 1, 2**24 + 2, 5, 3, 3] * 11, dtype=torch.int64
                    )[:64],
                    2**24 + 1,
                ),
                "fp16_nan": (
                    torch.tensor([0.5, float("nan"), 3.0, 1.0] * 16).to(torch.float16),
                    3,
                ),
                "fp16_offset_view": (
                    torch.arange(128, dtype=torch.float16).reshape(8, 16),
                    3,
                    lambda x, s: x[1:] != s,
                ),
                "fp16_unaligned_slice_32": (
                    torch.arange(256, dtype=torch.float16).reshape(2, 128),
                    40,
                    lambda x, s: x[:, 32:] != s,
                ),
                "fp16_aligned_slice_64": (
                    torch.arange(256, dtype=torch.float16).reshape(2, 128),
                    3,
                    lambda x, s: x[:, 64:] != s,
                ),
            },
        },
        # -----------------------------------------------------------------------
        # Regression: 0-dim integer compare inside a torch.cond branch.
        #
        # Every compare promotes the integer operand through INT_TO_FLOAT before
        # comparing, so all six run on device.
        # -----------------------------------------------------------------------
        ("test_cmp_cond_subgraph", "test_cmp_cond_subgraph_cpu"): {
            "ops_dict": {
                "eq": torch.eq,
                "ne": torch.ne,
                "lt": torch.lt,
                "le": torch.le,
                "gt": torch.gt,
                "ge": torch.ge,
            },
            "param_sets": {
                # int32 0-dim inside a torch.cond branch.
                "int32_eq": (
                    torch.tensor(500, dtype=torch.int32),
                    torch.ones(64, dtype=torch.float16),
                ),
                "int32_ne": (
                    torch.tensor(499, dtype=torch.int32),
                    torch.ones(64, dtype=torch.float16),
                ),
                # int64 0-dim inside a torch.cond branch.
                # int64 is stored as int32 on Spyre, then INT_TO_FLOAT promotes
                # it to fp32 on device -- exercises the non-lt subgraph path.
                # Two pairs so every op has both a True and a False expected result.
                "int64_eq": (
                    torch.tensor(500, dtype=torch.int64),
                    torch.ones(64, dtype=torch.float16),
                ),
                "int64_ne": (
                    torch.tensor(499, dtype=torch.int64),
                    torch.ones(64, dtype=torch.float16),
                ),
            },
        },
        (
            "test_where",
            "test_where_cpu",
        ): {
            "ops_dict": {
                "eq": lambda x, y: x == y,
                "ne": lambda x, y: x != y,
                "ge": lambda x, y: x >= y,
                "le": lambda x, y: x <= y,
                "gt": lambda x, y: x > y,
                "lt": lambda x, y: x < y,
            },
            "param_sets": {
                "1d256": (
                    torch.ceil(cached_randn((256,), abs=True, scale=10.0)).to(
                        dtype=torch.float16
                    ),
                    torch.ceil(cached_randn((256,), abs=True, scale=9.9)).to(
                        dtype=torch.float16
                    ),
                ),
            },
        },
        (
            "test_pointwise_binary_op_fp32",
            "test_binary_op",
        ): {
            "ops_dict": POINTWISE_BINARY_OPS_DICT,
            "param_sets": {
                "fp32": (
                    cached_randn((67, 256), dtype=torch.float32),
                    cached_randn((67, 256), dtype=torch.float32),
                ),
            },
        },
        # -----------------------------------------------------------------------
        # int64 clamp: all clamp variants across 1D/2D/3D/4D shapes.
        # int64 inputs fall back to CPU for int64->int32/fp32 casting,
        # and the clamp computation runs compiled on Spyre.
        # -----------------------------------------------------------------------
        ("test_clamp_int64", "test_clamp_int64_cpu"): {
            "ops_dict": {
                "clamp": torch.clamp,
                "clamp_min": torch.clamp_min,
                "clamp_max": torch.clamp_max,
            },
            "param_sets": {
                # 1-D: MoE model case — expert_ids.clamp(0, self.num_experts - 1)
                # (e.g. HuggingFace Transformers MoE, 272 tokens, 128 experts)
                "1d_272_moe": (
                    torch.randint(0, 1000, (272,), dtype=torch.int64),
                    0,
                    127,
                ),
                # 1-D: stick-aligned (256 elements)
                "1d_256": (
                    torch.randint(0, 1000, (256,), dtype=torch.int64),
                    0,
                    127,
                ),
                # 1-D: non-stick-aligned (> 32 elements)
                "1d_44": (
                    torch.randint(0, 1000, (44,), dtype=torch.int64),
                    0,
                    31,
                ),
                # 2-D: stick-aligned last dim
                "2d_4x64": (
                    torch.randint(0, 1000, (4, 64), dtype=torch.int64),
                    10,
                    500,
                ),
                # 2-D: non-aligned last dim (44 elements)
                "2d_7x44": (
                    torch.randint(0, 1000, (7, 44), dtype=torch.int64),
                    0,
                    31,
                ),
                # 2-D: small last dim (4 elements, supported because outer dim > 1)
                "2d_2x4": (
                    torch.randint(0, 1000, (2, 4), dtype=torch.int64),
                    0,
                    127,
                ),
                # 3-D
                "3d_2x4x64": (
                    torch.randint(0, 1000, (2, 4, 64), dtype=torch.int64),
                    10,
                    500,
                ),
                # 4-D
                "4d_2x3x4x64": (
                    torch.randint(0, 1000, (2, 3, 4, 64), dtype=torch.int64),
                    10,
                    500,
                ),
            },
        },
        # -----------------------------------------------------------------------
        # int32 clamp: all clamp variants across 1D/2D/3D/4D shapes.
        # int32 inputs promote to fp32 in the lowering and run on device.
        # -----------------------------------------------------------------------
        ("test_clamp_int32", "test_clamp_int32_cpu"): {
            "ops_dict": {
                "clamp": torch.clamp,
                "clamp_min": torch.clamp_min,
                "clamp_max": torch.clamp_max,
            },
            "param_sets": {
                # 1-D: Gemma MoE histc bin index clamp pattern (non-32-aligned: 272 % 32 = 16)
                "1d_272_gemma": (
                    torch.randint(0, 1000, (272,), dtype=torch.int32),
                    0,
                    127,
                ),
                # 1-D: stick-aligned (64 % 32 == 0)
                "1d_64": (
                    torch.randint(0, 1000, (64,), dtype=torch.int32),
                    0,
                    127,
                ),
                # 1-D: non-stick-aligned (44 % 32 != 0)
                "1d_44": (
                    torch.randint(0, 1000, (44,), dtype=torch.int32),
                    0,
                    31,
                ),
                # 1-D: < 32 elements triggers DtException (no valid schedule candidate)
                "1d_8_small": (
                    torch.randint(0, 1000, (8,), dtype=torch.int32),
                    0,
                    127,
                ),
                # 2-D: stick-aligned last dim
                "2d_4x64": (
                    torch.randint(0, 1000, (4, 64), dtype=torch.int32),
                    10,
                    500,
                ),
                # 2-D: non-aligned last dim
                "2d_7x44": (
                    torch.randint(0, 1000, (7, 44), dtype=torch.int32),
                    0,
                    31,
                ),
                # 2-D: small last dim (4 elements, 2D tiling handles small inner dim)
                "2d_2x4": (
                    torch.randint(0, 1000, (2, 4), dtype=torch.int32),
                    0,
                    127,
                ),
                # 3-D
                "3d_2x4x64": (
                    torch.randint(0, 1000, (2, 4, 64), dtype=torch.int32),
                    10,
                    500,
                ),
            },
        },
        # -----------------------------------------------------------------------
        # clamp mixed dtype: tensor vs float/int scalar or mixed precision bounds.
        # Following torch promotion semantics:
        #   - fp16 tensor with float scalar -> fp16 clamp
        #   - fp32 tensor with int scalar -> fp32 clamp
        #   - int32 tensor with float scalar -> fp32 clamp -> int32
        #   - int64 tensor with float scalar -> fp32 clamp -> int64 (via CPU cast fallback)
        # -----------------------------------------------------------------------
        ("test_clamp_mixed_dtype", "test_clamp_mixed_dtype_cpu"): {
            "ops_dict": {
                "clamp": torch.clamp,
                "clamp_min": torch.clamp_min,
                "clamp_max": torch.clamp_max,
            },
            "param_sets": {
                "fp16_float_scalar": (
                    torch.randn(256, dtype=torch.float16) * 100.0,
                    -10.5,
                    10.5,
                ),
                "fp16_int_scalar": (
                    torch.randn(256, dtype=torch.float16) * 100.0,
                    -10,
                    10,
                ),
                "fp32_int_scalar": (
                    torch.randn(256, dtype=torch.float32) * 100.0,
                    -10,
                    10,
                ),
                "int32_float_scalar": (
                    torch.randint(-1000, 1000, (256,), dtype=torch.int32),
                    -50.5,
                    50.5,
                ),
                "int64_float_scalar": (
                    torch.randint(-1000, 1000, (256,), dtype=torch.int64),
                    -50.5,
                    50.5,
                ),
            },
        },
        # -----------------------------------------------------------------------
        # fp16 / fp32 clamp: native float clamp across 1D/2D/3D/4D shapes.
        # fp16 sticks are 64 elements wide; fp32 sticks are 32 elements wide.
        # Shapes cover stick-aligned, non-aligned, and ragged inner dims.
        # -----------------------------------------------------------------------
        ("test_clamp_fp16_fp32", "test_clamp_fp16_fp32_cpu"): {
            "ops_dict": {
                "clamp": torch.clamp,
                "clamp_min": torch.clamp_min,
                "clamp_max": torch.clamp_max,
            },
            "param_sets": {
                "fp16_1d_256": (
                    cached_randn((256,), dtype=torch.float16),
                    0.1,
                    0.9,
                ),
                "fp16_1d_44": (
                    cached_randn((44,), dtype=torch.float16),
                    0.1,
                    0.9,
                ),
                "fp16_2d_128x256": (
                    cached_randn((128, 256), dtype=torch.float16),
                    0.1,
                    0.9,
                ),
                "fp16_2d_7x44": (
                    cached_randn((7, 44), dtype=torch.float16),
                    0.1,
                    0.9,
                ),
                "fp16_3d_2x4x64": (
                    cached_randn((2, 4, 64), dtype=torch.float16),
                    0.1,
                    0.9,
                ),
                "fp16_4d_2x3x4x64": (
                    cached_randn((2, 3, 4, 64), dtype=torch.float16),
                    0.1,
                    0.9,
                ),
                "fp32_1d_256": (
                    cached_randn((256,), dtype=torch.float32),
                    0.1,
                    0.9,
                ),
                "fp32_1d_44": (
                    cached_randn((44,), dtype=torch.float32),
                    0.1,
                    0.9,
                ),
                "fp32_2d_128x256": (
                    cached_randn((128, 256), dtype=torch.float32),
                    0.1,
                    0.9,
                ),
                "fp32_2d_7x44": (
                    cached_randn((7, 44), dtype=torch.float32),
                    0.1,
                    0.9,
                ),
                "fp32_3d_2x4x64": (
                    cached_randn((2, 4, 64), dtype=torch.float32),
                    0.1,
                    0.9,
                ),
                "fp32_4d_2x3x4x64": (
                    cached_randn((2, 3, 4, 64), dtype=torch.float32),
                    0.1,
                    0.9,
                ),
            },
        },
        # -----------------------------------------------------------------------
        # clamp_min / clamp_max eager dispatch (#6340): the ``.out`` variants and
        # the functional ones go through the standalone-compiled kernel.
        # -----------------------------------------------------------------------
        ("test_clamp_eager", "test_clamp_eager"): {
            "ops_dict": {
                "clamp_min": torch.clamp_min,
                "clamp_max": torch.clamp_max,
            },
            "param_sets": {
                "fp16": (torch.tensor([0.0, 1.0, -1.0], dtype=torch.float16), 0.5),
                "fp32": (torch.tensor([0.0, 1.0, -1.0], dtype=torch.float32), 0.5),
                "int32": (torch.tensor([0, 1, -1], dtype=torch.int32), 0),
                # Unaligned inner dims: fp16 sticks hold 64 elements, fp32 32.
                "fp16_1d_100": (cached_randn((100,), dtype=torch.float16), 0.1),
                "fp16_2d_7x44": (cached_randn((7, 44), dtype=torch.float16), 0.1),
                "fp16_3d_2x3x70": (cached_randn((2, 3, 70), dtype=torch.float16), 0.1),
                "fp32_1d_44": (cached_randn((44,), dtype=torch.float32), 0.1),
                "fp32_2d_7x44": (cached_randn((7, 44), dtype=torch.float32), 0.1),
                "fp32_3d_2x3x70": (cached_randn((2, 3, 70), dtype=torch.float32), 0.1),
                "int32_2d_7x44": (torch.randint(-5, 5, (7, 44), dtype=torch.int32), 0),
            },
        },
        # F.normalize calls clamp_min on the norm (#6340 case 4).
        ("test_normalize_eager", "test_normalize_eager"): {
            "param_sets": {
                "fp32": (cached_randn((32, 128), dtype=torch.float32),),
            },
        },
        # -----------------------------------------------------------------------
        # clamp bigint: large integers where int -> fp32 promotion may lose precision.
        # Below 2**24 (16.7M) every integer is exact in fp32.
        # Above 2**24, gaps between consecutive integers occur.
        # -----------------------------------------------------------------------
        ("test_clamp_bigint", "test_clamp_bigint_cpu"): {
            "ops_dict": {
                "clamp": torch.clamp,
                "clamp_min": torch.clamp_min,
                "clamp_max": torch.clamp_max,
            },
            "expect_fail": ["int32_2e9", "int64_2e9"],
            "param_sets": {
                # Control: values below 2**24 are exact
                "int32_small": (
                    torch.tensor([1000, 2000, 3000, 4000] * 16, dtype=torch.int32),
                    1500,
                    3500,
                ),
                "int64_small": (
                    torch.tensor([1000, 2000, 3000, 4000] * 16, dtype=torch.int64),
                    1500,
                    3500,
                ),
                # Large integers: lose lower bits during int32/int64 -> fp32 cast
                "int32_2e9": (
                    torch.tensor([2000000000, 2000000001] * 32, dtype=torch.int32),
                    2000000000,
                    2000000001,
                ),
                "int64_2e9": (
                    torch.tensor([2000000000, 2000000001] * 32, dtype=torch.int64),
                    2000000000,
                    2000000001,
                ),
            },
        },
        ("test_trunc", "test_trunc_cpu"): {
            "param_sets": {
                "fp32": (torch.float32,),
                "fp16": (torch.float16,),
                "bf16": (torch.bfloat16,),
                "fp32_special": (torch.float32, "special"),
                "fp16_special": (torch.float16, "special"),
                "bf16_special": (torch.bfloat16, "special"),
                # An integer tensor is already truncated.
                "int32": (torch.int32, "integers"),
                "int64": (torch.int64, "integers"),
                # trunc_ and out= write into a destination.
                "trunc_": (torch.float32, "fractions", lambda x: x.clone().trunc_()),
                "out": (
                    torch.float32,
                    "fractions",
                    lambda x: torch.trunc(x, out=torch.empty_like(x)),
                ),
                # The truncation reads its source twice, so over a view it must
                # still compile. The stick-aligned slice starts at a whole stick.
                "select": (
                    torch.float32,
                    "grid",
                    lambda x: torch.trunc(x.select(0, 1)),
                ),
                "transpose": (torch.float32, "grid", lambda x: torch.trunc(x.t())),
                "expand": (
                    torch.float32,
                    "grid",
                    lambda x: torch.trunc(x[:, :1].expand(4, 64)),
                ),
                "aligned_slice": (
                    torch.float32,
                    "grid",
                    lambda x: torch.trunc(x[:, 32:64]),
                ),
            },
        },
        ("test_clamp_inplace", "test_clamp_inplace_cpu"): {
            "ops_dict": {
                "clamp_": torch.Tensor.clamp_,
                "clamp_min_": torch.Tensor.clamp_min_,
                "clamp_max_": torch.Tensor.clamp_max_,
            },
            "param_sets": {
                # fp32 in-place: basic device correctness
                "fp32_256": (
                    torch.randn(256, dtype=torch.float32) * 100.0,
                    -10,
                    10,
                ),
                # int32 in-place: stick-aligned
                "int32_64": (
                    torch.randint(0, 1000, (64,), dtype=torch.int32),
                    0,
                    127,
                ),
                # int64 in-place: Gemma MoE pattern (192 elements, int64)
                "int64_192": (
                    torch.randint(0, 1000, (192,), dtype=torch.int64),
                    0,
                    127,
                ),
                "5d_min_max": (
                    cached_randn((2, 3, 4, 5, 6), dtype=torch.float16),
                    -1.0,
                    1.0,
                ),
                "5d_asymmetric_mingtmax": (
                    cached_randn((2, 4, 6, 8, 10), dtype=torch.float16),
                    1.5,
                    0.8,
                ),
                "5d_negative_range": (
                    cached_randn((1, 3, 5, 7, 9), dtype=torch.float16),
                    -5.0,
                    -1.0,
                ),
                "5d_same_min_max": (
                    torch.ones((2, 3, 4, 5, 6), dtype=torch.float16),
                    0,
                    0,
                ),
                "5d_nan": (
                    torch.full((2, 3, 4, 5, 6), float("nan"), dtype=torch.float16),
                    0.0,
                    100,
                ),
                "5d_inf": (
                    torch.full((2, 3, 4, 5, 6), float("inf"), dtype=torch.float16),
                    1.0,
                    -100,
                ),
            },
        },
        ("test_clamp_without_min_or_max", "test_clamp_inplace_cpu"): {
            "ops_dict": {
                "clamp_": torch.Tensor.clamp_,
            },
            "param_sets": {
                # without max
                "5d_min_only": (
                    cached_randn((1, 2, 3, 4, 5), dtype=torch.float16),
                    -0.5,
                    None,
                ),
                # without min
                "5d_max_only": (
                    cached_randn((4, 8, 16, 32, 64), dtype=torch.float16),
                    None,
                    2.0,
                ),
            },
        },
        (
            "test_pointwise_clamp_preserves_unspecified_bound",
            "test_clamp_preserves_unspecified_bound",
        ): {
            "param_sets": {
                f"{operation}_{dtype_name}": (operation, dtype)
                for operation in (
                    "clamp_min",
                    "clamp_max",
                    "lower_only",
                    "upper_only",
                    "both",
                )
                for dtype_name, dtype in (
                    ("fp16", torch.float16),
                    ("bf16", torch.bfloat16),
                    ("fp32", torch.float32),
                )
            },
        },
        (
            "test_activation_cls",
            "test_activation_cls",
        ): {
            "ops_dict": {
                "gelu": torch.nn.GELU,
            },
            "param_sets": {
                "fp16": (
                    cached_randn((128, 128), dtype=torch.float16),
                    {
                        "approximate": "tanh",
                    },
                    0.01,
                ),
                "5d_tanh": (
                    cached_randn((8, 8, 8, 8, 8), dtype=torch.float16),
                    {
                        "approximate": "tanh",
                    },
                    0.01,
                ),
                "5d_asymmetric": (
                    cached_randn((2, 4, 6, 8, 10), dtype=torch.float16),
                    {
                        "approximate": "none",
                    },
                    0.01,
                ),
                "5d_zeros": (
                    torch.zeros((1, 1, 2, 4, 4), dtype=torch.float16),
                    {
                        "approximate": "tanh",
                    },
                    0.01,
                ),
                "5d_min_point": (
                    torch.full((1, 1, 1, 1, 1), -0.75, dtype=torch.float16),
                    {
                        "approximate": "tanh",
                    },
                    0.01,
                ),
                "5d_positive_linear_asymptote": (
                    torch.full((1, 1, 2, 8, 8), 10.0, dtype=torch.float16),
                    {
                        "approximate": "tanh",
                    },
                    0.01,
                ),
                "5d_negative_zero_asymptote": (
                    torch.full((1, 1, 2, 8, 8), -10.0, dtype=torch.float16),
                    {
                        "approximate": "none",
                    },
                    0.01,
                ),
                "5d_extreme_values": (
                    torch.tensor([[[[[-100.0, 0.0, 100.0]]]]], dtype=torch.float16),
                    {
                        "approximate": "tanh",
                    },
                    0.01,
                ),
            },
        },
        (
            "test_activation_fn",
            "test_activation_fn",
        ): {
            "ops_dict": {
                "silu": torch.nn.functional.silu,
                "sigmoid": torch.sigmoid,
                "mish": torch.nn.functional.mish,
            },
            "param_sets": {
                "fp16": (
                    cached_randn((128, 128), dtype=torch.float16),
                    0.01,
                ),
                "4d": (
                    cached_randn((8, 16, 32, 64), dtype=torch.float16),
                    0.01,
                ),
                "4d_zeros": (
                    torch.zeros((8, 16, 32, 64), dtype=torch.float16),
                    0.01,
                ),
                "4d_mixed_size": (
                    cached_randn((1, 64, 1, 128), dtype=torch.float16),
                    0.01,
                ),
                "4d_nan": (
                    torch.full((2, 3, 4, 5), float("nan"), dtype=torch.float16),
                    0.01,
                ),
                "4d_extreme_positive": (
                    torch.full((1, 3, 224, 224), 100.0, dtype=torch.float16),
                    0.01,
                ),
                "5d": (
                    cached_randn((2, 4, 8, 16, 32), dtype=torch.float16),
                    0.01,
                ),
                "5d_ones": (
                    torch.ones((1, 1, 1, 1, 1), dtype=torch.float16),
                    0.01,
                ),
                "5d_neg_inf": (
                    torch.full((1, 2, 3, 4, 5), float("-inf"), dtype=torch.float16),
                    0.01,
                ),
                "5d_neg": (
                    torch.full((1, 3, 2, 64, 64), -100.0, dtype=torch.float16),
                    0.01,
                ),
            },
            "expect_fail": {
                "silu_5d_neg_inf": "CPU and spyre mismatch with torch.functional.silu and mish for 5d tensor with -inf (#1831)",
                "mish_5d_neg_inf": "CPU and spyre mismatch with torch.functional.silu and mish for 5d tensor with -inf (#1831)",
                "sigmoid_4d_nan": "torch.sigmoid with NaN returns tensors of ones (#1774)",
            },
        },
        (
            "test_clone",
            "test_clone",
        ): {
            "param_sets": {
                "fp16_1d": (cached_randn((2,), dtype=torch.float16),),
                "fp16_2d": (cached_randn((256, 100), dtype=torch.float16),),
                "fp16_3d": (cached_randn((8, 16, 256), dtype=torch.float16),),
                "fp16_4d": (cached_randn((8, 2, 16, 250), dtype=torch.float16),),
                "fp32_1d": (cached_randn((128,), dtype=torch.float32),),
                "fp32_2d": (cached_randn((256, 128), dtype=torch.float32),),
                "fp32_3d": (cached_randn((8, 16, 26), dtype=torch.float32),),
                "int32_1d": (torch.randint(0, 100, (128,), dtype=torch.int32),),
                "int32_2d": (torch.randint(0, 100, (256, 128), dtype=torch.int32),),
                "int32_3d": (torch.randint(0, 100, (8, 16, 26), dtype=torch.int32),),
                "bool_1d": (torch.rand((128,)) > 0.5,),
                "bool_2d": (torch.rand((256, 128)) > 0.5,),
                "bool_3d": (torch.rand((8, 16, 256)) > 0.5,),
            },
        },
        (
            "test_permute",
            "test_permute",
        ): {
            "param_sets": {
                "2d_1_0": ((2, 3), (1, 0)),
                "4d_0_2_1_3": ((2, 3, 16, 64), (0, 2, 1, 3)),
                "3d_0_2_1": ((2, 1024, 844), (0, 2, 1)),
                "3d_021_common": (
                    (64, 128, 256),
                    (0, 2, 1),
                ),
                "3d_210": ((64, 128, 256), (2, 1, 0)),
                "3d_102": ((64, 128, 256), (1, 0, 2)),
                "3d_201": ((64, 128, 256), (2, 0, 1)),
                "3d_120": ((64, 128, 256), (1, 2, 0)),
                "4d_attn_0213": (
                    (2, 8, 128, 64),
                    (0, 2, 1, 3),
                ),
                "4d_attn_0132": (
                    (2, 8, 128, 64),
                    (0, 1, 3, 2),
                ),
                "4d_attn_0231": (
                    (2, 8, 128, 64),
                    (0, 2, 3, 1),
                ),
                "4d_attn_2013": (
                    (2, 8, 128, 64),
                    (2, 0, 1, 3),
                ),
                "3d_stick_large": (
                    (64, 128, 192),
                    (0, 2, 1),
                ),
                "3d_stick_small": (
                    (16, 32, 48),
                    (0, 2, 1),
                ),
                "sz1_perm_a": ((1, 64, 1), (0, 2, 1)),
                "sz1_perm_b": ((1, 1, 64), (2, 1, 0)),
                "prime_perm": ((17, 19, 23), (2, 0, 1)),
                "4d_0_3_1_2": ((2, 2, 256, 48), (0, 3, 1, 2)),
                "4d_0_m2_m1_1": ((2, 48, 2, 256), (0, -2, -1, 1)),
                "5d_0_2_3_4_1": ((2, 48, 2, 256, 265), (0, 2, 3, 4, 1)),
                "3d_prime_201": ((11, 13, 17), (2, 0, 1)),
                "3d_prime_120": ((17, 19, 23), (1, 2, 0)),
                "4d_odd_0213": ((2, 7, 11, 13), (0, 2, 1, 3)),
                "4d_odd_3120": ((2, 7, 11, 13), (3, 1, 2, 0)),
                "perm_mixed_signs": (
                    (2, 5, 7, 11),
                    (0, -1, -3, -2),
                ),
            },
        },
        ("test_flatten", "test_flatten_cpu"): {
            "param_sets": {
                # 0D and 1D (identity cases)
                "0d_scalar": (0, -1, torch.tensor(42, dtype=torch.float16)),
                "1d_identity": (
                    0,
                    -1,
                    torch.tensor([10, 20, 30, 40, 50], dtype=torch.float16),
                ),
                # 2D tensors
                "2d_full": (
                    0,
                    -1,
                    torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.float16),
                ),
                "2d_noop_dim0": (
                    0,
                    0,
                    torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float16),
                ),
                "2d_noop_dim1": (
                    1,
                    1,
                    torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float16),
                ),
                # 3D tensors - contiguous
                "3d_full": (0, -1, cached_randn((2, 3, 4))),
                "3d_leading": (0, 1, cached_randn((2, 3, 4))),
                "3d_trailing": (1, 2, cached_randn((2, 3, 4))),
                # 4D tensors - contiguous
                "4d_full": (0, -1, cached_randn((2, 3, 4, 5))),
                "4d_middle": (1, 2, cached_randn((2, 3, 4, 5))),
                "4d_leading": (0, 2, cached_randn((2, 3, 4, 5))),
                "4d_trailing": (1, 3, cached_randn((2, 3, 4, 5))),
                # Negative dimensions
                "3d_neg_dims": (-2, -1, cached_randn((2, 3, 4))),
                "3d_neg_full": (-3, -1, cached_randn((2, 3, 4))),
                "3d_mixed_dims": (-3, 2, cached_randn((2, 3, 4))),
                # Non-contiguous tensors (after permute)
                "3d_noncontig_partial": (
                    1,
                    2,
                    torch.arange(24, dtype=torch.float16)
                    .reshape(2, 3, 4)
                    .permute(0, 2, 1),
                ),
                "3d_noncontig_full": (
                    0,
                    -1,
                    torch.arange(24, dtype=torch.float16)
                    .reshape(2, 3, 4)
                    .permute(2, 0, 1),
                ),
                # Edge cases
                "single_elem_1d": (0, -1, torch.ones((1,), dtype=torch.float16)),
                "single_elem_2d": (0, -1, torch.ones((1, 1), dtype=torch.float16)),
                "single_elem_3d": (0, -1, torch.ones((1, 1, 1), dtype=torch.float16)),
                # Large tensor
                "4d_large_middle": (1, 2, cached_randn((2, 8, 16, 32))),
                "4d_large_full": (0, -1, cached_randn((2, 8, 16, 32))),
            },
        },
        (
            "test_overwrite",
            "test_overwrite_cpu",
        ): {
            "param_sets": {
                "1d_dim0_single": (
                    cached_randn((64,), dtype=torch.float16),
                    cached_randn((256,), dtype=torch.float16),
                    [0],
                    [128],
                ),
                "1d_dim0_multi": (
                    cached_randn((128,), dtype=torch.float16),
                    cached_randn((256,), dtype=torch.float16),
                    [0],
                    [64],
                ),
                "2d_dim0_single": (
                    cached_randn((1, 256), dtype=torch.float16),
                    cached_randn((16, 256), dtype=torch.float16),
                    [0],
                    [8],
                ),
                "2d_dim0_multi": (
                    cached_randn((4, 256), dtype=torch.float16),
                    cached_randn((16, 256), dtype=torch.float16),
                    [0],
                    [3],
                ),
                "2d_dim1_single": (
                    cached_randn((8, 64), dtype=torch.float16),
                    cached_randn((8, 256), dtype=torch.float16),
                    [1],
                    [128],
                ),
                "2d_dim1_multi": (
                    cached_randn((8, 128), dtype=torch.float16),
                    cached_randn((8, 256), dtype=torch.float16),
                    [1],
                    [64],
                ),
                "3d_dim0_single": (
                    cached_randn((1, 4, 256), dtype=torch.float16),
                    cached_randn((8, 4, 256), dtype=torch.float16),
                    [0],
                    [3],
                ),
                "3d_dim0_multi": (
                    cached_randn((5, 4, 256), dtype=torch.float16),
                    cached_randn((8, 4, 256), dtype=torch.float16),
                    [0],
                    [2],
                ),
                "4d_dim0_single": (
                    cached_randn((1, 8, 4, 256), dtype=torch.float16),
                    cached_randn((4, 8, 4, 256), dtype=torch.float16),
                    [0],
                    [2],
                ),
                "4d_dim1_single": (
                    cached_randn((4, 1, 4, 256), dtype=torch.float16),
                    cached_randn((4, 8, 4, 256), dtype=torch.float16),
                    [1],
                    [3],
                ),
                "4d_dims01_multi": (
                    cached_randn((4, 3, 4, 128), dtype=torch.float16),
                    cached_randn((4, 8, 4, 256), dtype=torch.float16),
                    [1, 3],
                    [2, 128],
                ),
            },
        },
        (
            "test_cat",
            "test_cat_cpu",
        ): {
            "param_sets": {
                "1d_dim0": (
                    0,
                    cached_randn((64,), dtype=torch.float16),
                    cached_randn((128,), dtype=torch.float16),
                ),
                "1d_dim0_three_tensors": (
                    0,
                    cached_randn((64,), dtype=torch.float16),
                    cached_randn((128,), dtype=torch.float16),
                    cached_randn((192,), dtype=torch.float16),
                ),
                "2d_dim0_diff_size": (
                    0,
                    cached_randn((64, 128), dtype=torch.float16),
                    cached_randn((128, 128), dtype=torch.float16),
                ),
                "2d_dim0_three_tensors": (
                    0,
                    cached_randn((64, 64), dtype=torch.float16),
                    cached_randn((128, 64), dtype=torch.float16),
                    cached_randn((192, 64), dtype=torch.float16),
                ),
                "2d_dim1_diff_size": (
                    1,
                    cached_randn((128, 64), dtype=torch.float16),
                    cached_randn((128, 128), dtype=torch.float16),
                ),
                "3d_dim0": (
                    0,
                    cached_randn((2, 32, 64), dtype=torch.float16),
                    cached_randn((3, 32, 64), dtype=torch.float16),
                ),
                "3d_dim1": (
                    1,
                    cached_randn((2, 32, 64), dtype=torch.float16),
                    cached_randn((2, 16, 64), dtype=torch.float16),
                ),
                "3d_dim2": (
                    2,
                    cached_randn((2, 32, 64), dtype=torch.float16),
                    cached_randn((2, 32, 128), dtype=torch.float16),
                ),
                "3d_dim1_size1": (
                    1,
                    cached_randn((8, 64, 128), dtype=torch.float16),
                    cached_randn((8, 1, 128), dtype=torch.float16),
                ),
                "4d_dim0": (
                    0,
                    cached_randn((2, 4, 8, 64), dtype=torch.float16),
                    cached_randn((3, 4, 8, 64), dtype=torch.float16),
                ),
                "4d_dim1": (
                    1,
                    cached_randn((2, 4, 8, 64), dtype=torch.float16),
                    cached_randn((2, 6, 8, 64), dtype=torch.float16),
                ),
                "4d_dim2": (
                    2,
                    cached_randn((2, 4, 8, 64), dtype=torch.float16),
                    cached_randn((2, 4, 12, 64), dtype=torch.float16),
                ),
                "4d_dim2_zero": (
                    2,
                    cached_randn((0)),
                    cached_randn((1, 8, 14, 64), dtype=torch.float16),
                ),
                "4d_dim3": (
                    3,
                    cached_randn((2, 4, 8, 64), dtype=torch.float16),
                    cached_randn((2, 4, 8, 128), dtype=torch.float16),
                ),
                "4d_dim3_fp32": (
                    3,
                    cached_randn((2, 4, 3, 64), dtype=torch.float32),
                    cached_randn((2, 4, 3, 32), dtype=torch.float32),
                ),
                "4d_dim_m2_empty_first": (
                    -2,
                    torch.zeros(0, dtype=torch.float16),
                    cached_randn((1, 8, 14, 64), dtype=torch.float16),
                ),
                "2d_dim1_unaligned_fp16": (
                    1,
                    cached_randn((1, 24608), dtype=torch.float16),
                    cached_randn((1, 32), dtype=torch.float16),
                ),
                "2d_dim1_unaligned_small_fp16": (
                    1,
                    cached_randn((4, 100), dtype=torch.float16),
                    cached_randn((4, 28), dtype=torch.float16),
                ),
                "2d_dim1_unaligned_fp32": (
                    1,
                    cached_randn((1, 993), dtype=torch.float32),
                    cached_randn((1, 31), dtype=torch.float32),
                ),
                "2d_dim1_unaligned_three_tensors": (
                    1,
                    cached_randn((2, 100), dtype=torch.float16),
                    cached_randn((2, 100), dtype=torch.float16),
                    cached_randn((2, 56), dtype=torch.float16),
                ),
                # 1-D targets with no alternative stick dim (issue #3916): the
                # second piece starts mid-stick and the target's only dim
                # already produces the offset stick, so the layout falls back
                # to a synthetic size-1 stick (_make_sparse_output_stl).
                "1d_dim0_unaligned_fp16": (
                    0,
                    cached_randn((33,), dtype=torch.float16),
                    cached_randn((33,), dtype=torch.float16, differentiation="b"),
                ),
                "1d_dim0_unaligned_bfloat16": (
                    0,
                    cached_randn((33,), dtype=torch.bfloat16),
                    cached_randn((33,), dtype=torch.bfloat16, differentiation="b"),
                ),
                "1d_dim0_unaligned_fp32": (
                    0,
                    cached_randn((33,), dtype=torch.float32),
                    cached_randn((33,), dtype=torch.float32, differentiation="b"),
                ),
                # Both writes after the first land mid-stick (offsets 33 and
                # 66), so the mutation writers must agree on one alt layout.
                "1d_dim0_unaligned_three_tensors": (
                    0,
                    cached_randn((33,), dtype=torch.float16),
                    cached_randn((33,), dtype=torch.float16, differentiation="b"),
                    cached_randn((33,), dtype=torch.float16, differentiation="c"),
                ),
                # The original #3916 length as a cat: the second piece starts
                # 384.5 sticks in.  Scaled down for the LX-planning reduction
                # wrap, which sums the whole [24640] fp16 output on device:
                # at unit variance the chunked fp16 accumulation error (~1.6)
                # exceeds the wrap's atol floor (1.0).  The error scales with
                # the values; the layout under test does not.
                "1d_dim0_unaligned_large_fp16": (
                    0,
                    cached_randn((24608,), dtype=torch.float16, scale=0.1),
                    cached_randn((32,), dtype=torch.float16, scale=0.1),
                ),
            },
        },
        (
            "test_cat_unaligned_1d_consumer",
            "test_cat_unaligned_1d_consumer_cpu",
        ): {
            # The consumer half of issue #3916's 12-combination matrix: 3
            # dtypes x 2 consumers x {eager, compiled} (compare_with_cpu runs
            # both modes). The unconsumed cat is test_cat's
            # 1d_dim0_unaligned_* params above.
            "ops_dict": {
                "pointwise": lambda t: t * 1.0,
                # keepdim keeps the output [1]: the LX-planning reduction wrap
                # sums dim 0 of the result, which a 0-d tensor rejects.
                "sum": lambda t: t.sum(dim=-1, keepdim=True),
            },
            "param_sets": {
                "fp16": (
                    cached_randn((33,), dtype=torch.float16),
                    cached_randn((33,), dtype=torch.float16, differentiation="b"),
                ),
                "bfloat16": (
                    cached_randn((33,), dtype=torch.bfloat16),
                    cached_randn((33,), dtype=torch.bfloat16, differentiation="b"),
                ),
                "fp32": (
                    cached_randn((33,), dtype=torch.float32),
                    cached_randn((33,), dtype=torch.float32, differentiation="b"),
                ),
            },
        },
        (
            "test_cat_dtype_cast_consumer",
            "test_cat_dtype_cast_consumer_cpu",
        ): {
            "ops_dict": {
                "int32": torch.int32,
                "int64": torch.int64,
            },
            "param_sets": {
                "192x32": (
                    torch.randint(0, 100, (192, 32)).to(torch.float16),
                    torch.randint(0, 100, (192, 32)).to(torch.float16),
                ),
            },
        },
        (
            "test_cat_fp32_promotion_consumer",
            "test_cat_fp32_promotion_consumer_cpu",
        ): {
            "param_sets": {
                "1x16x64x128": (
                    cached_randn((1, 16, 64, 128), dtype=torch.float16),
                    cached_randn((1, 1, 64, 128), dtype=torch.float32),
                ),
            },
        },
        (
            "test_stack_after_unaligned_split",
            "test_stack_after_unaligned_split_cpu",
        ): {
            # Regression test for #3916: torch.stack lowers to a mutate_to
            # writing the second piece at offset 8 into a flat [16] target,
            # mid-stick at every dtype, with no alternative stick dim.
            "param_sets": {
                "fp16": (cached_randn((8, 130), dtype=torch.float16),),
                "bfloat16": (cached_randn((8, 130), dtype=torch.bfloat16),),
                "fp32": (cached_randn((8, 130), dtype=torch.float32),),
                # Three chunks: the writes at offsets 8 and 16 both land
                # mid-stick, so the mutation writers must agree on one alt
                # layout.
                "fp16_three_chunks": (cached_randn((8, 195), dtype=torch.float16),),
            },
        },
        (
            "test_stack_after_gather_chunk_sum",
            "test_stack_after_gather_chunk_sum_cpu",
        ): {
            # Regression test for #3916: the gathered row-block's chunks sum
            # to [32] pieces stacked into a flat [128] target, where every
            # write is an offset-free sub-stick write (write stick d0, extent
            # 32 inside a 64-wide stick) sharing sticks with its neighbour.
            "param_sets": {
                "fp16": (
                    cached_randn((64, 256), dtype=torch.float16),
                    torch.randint(0, 64, (32,), dtype=torch.int64),
                ),
            },
        },
        (
            "test_cat_int64_pad_offsets",
            "test_cat_int64_pad_offsets_cpu",
        ): {
            # Regression test for #4754: the Gemma 4 MoE tile-metadata
            # construction, cat([zeros(1), padded.cumsum(0)]) into a [129]
            # int64 target.  The cumsum piece starts 1 element into a stick
            # (the issue's write stick Mod(d0, 32) + 1; int64 is stored as
            # IEEE_INT32, a 32-element stick), and the 1-D target has no
            # alternative stick dim, so it takes the synthetic size-1 stick.
            "param_sets": {
                "experts128_first8_count8": (_counts_4754(),),
            },
        },
        # Case 1 of #6163: each piece is a reshape that leaves no dim to take the
        # stick, so the cat buffer takes the sparse layout of its own shape and
        # each piece is copied into its slice without a restickify. The yolo26
        # Detect head and the cat on the stick dim are in
        # test_stick_relocation.py (test_cat_of_sparse_reads).
        (
            "test_cat_of_reshapes",
            "test_cat_of_reshapes_cpu",
        ): {
            "param_sets": {
                "split_32x25600_to_32x160x160_dim1": (
                    cached_randn((1, 32, 25600), dtype=torch.float16),
                    cached_randn((1, 32, 25600), dtype=torch.float16),
                ),
            },
        },
        (
            "test_cat_reduce_size1_trailing_dim",
            "test_cat_reduce_size1_trailing_dim_cpu",
        ): {
            # Regression test for #5196: cat on a trailing size-1 dim writes a
            # bare constant (e.g. 1) as the stick coordinate, with no loop
            # variable to make it offset-free; a downstream reduction forces
            # layout propagation to resolve that write.
            "param_sets": {
                "fp16": (
                    cached_randn((32, 8, 16, 1), dtype=torch.float16),
                    cached_randn(
                        (32, 8, 16, 1), dtype=torch.float16, differentiation="b"
                    ),
                ),
                "bfloat16": (
                    cached_randn((32, 8, 16, 1), dtype=torch.bfloat16),
                    cached_randn(
                        (32, 8, 16, 1), dtype=torch.bfloat16, differentiation="b"
                    ),
                ),
                "fp32": (
                    cached_randn((32, 8, 16, 1), dtype=torch.float32),
                    cached_randn(
                        (32, 8, 16, 1), dtype=torch.float32, differentiation="b"
                    ),
                ),
            },
        },
        (
            "test_cat_stack_last_dim",
            "test_cat_stack_last_dim_cpu",
        ): {
            # #5196 through torch.stack(parts, dim=-1).flatten(-2), the re-interleave
            # of GPT-J style RoPE: stack lowers to a cat into a new size-1 last dim,
            # so part i writes the bare constant i as the stick coordinate.
            "param_sets": {
                "2_parts_32x8x32": (
                    2,
                    cached_randn((32, 8, 32), differentiation="stack_a"),
                ),
                "2_parts_17x4x32": (
                    2,
                    cached_randn((17, 4, 32), differentiation="stack_b"),
                ),
                "2_parts_64x32": (2, cached_randn((64, 32), differentiation="stack_c")),
                "2_parts_32x8x16": (
                    2,
                    cached_randn((32, 8, 16), differentiation="stack_d"),
                ),
                "3_parts_32x8x32": (
                    3,
                    cached_randn((32, 8, 32), differentiation="stack_e"),
                ),
            },
        },
        (
            "test_pad",
            "test_pad_cpu",
        ): {
            "param_sets": {
                "2d_last_dim_right": (
                    cached_randn((3, 64), dtype=torch.float16),
                    (0, 64),
                ),
                "2d_both_dims": (
                    cached_randn((3, 64), dtype=torch.float16),
                    (0, 64, 0, 2),
                ),
                "3d_last_dim_right": (
                    cached_randn((2, 3, 64), dtype=torch.float16),
                    (0, 64),
                ),
                "3d_dim1_right": (
                    cached_randn((2, 3, 64), dtype=torch.float16),
                    (0, 0, 0, 2),
                ),
                "2d_last_dim_left_stick_aligned": (
                    cached_randn((3, 64), dtype=torch.float16),
                    (64, 0),
                ),
                "2d_last_dim_left_two_sticks": (
                    cached_randn((3, 64), dtype=torch.float16),
                    (128, 0),
                ),
                "2d_last_dim_left_and_right_stick_aligned": (
                    cached_randn((3, 64), dtype=torch.float16),
                    (64, 64),
                ),
                "2d_dim0_left": (
                    cached_randn((3, 64), dtype=torch.float16),
                    (0, 0, 2, 0),
                ),
                "2d_dim0_left_only": (
                    cached_randn((3, 64), dtype=torch.float16),
                    (0, 0, 1, 0),
                ),
                "3d_dim0_left": (
                    cached_randn((2, 3, 64), dtype=torch.float16),
                    (0, 0, 0, 0, 2, 0),
                ),
                "3d_dim1_left": (
                    cached_randn((2, 3, 64), dtype=torch.float16),
                    (0, 0, 1, 0),
                ),
                "4d_dim0_left": (
                    cached_randn((2, 3, 4, 64), dtype=torch.float16),
                    (0, 0, 0, 0, 0, 0, 1, 0),
                ),
                "2d_last_dim_negative_right": (
                    cached_randn((3, 256), dtype=torch.float16),
                    (0, -64),
                ),
                "2d_last_dim_negative_left": (
                    cached_randn((5, 256), dtype=torch.float16),
                    (-64, 0),
                ),
                "2d_last_dim_negative_both": (
                    cached_randn((5, 256), dtype=torch.float16),
                    (-64, -64),
                ),
                "2d_last_dim_mixed": (
                    cached_randn((5, 256), dtype=torch.float16),
                    (-64, 64),
                ),
                "2d_dim0_negative": (
                    cached_randn((5, 256), dtype=torch.float16),
                    (0, 0, -2, 0),
                ),
                "2d_dim0_mixed": (
                    cached_randn((5, 64), dtype=torch.float16),
                    (0, 0, -1, 2),
                ),
                "3d_last_dim_negative_right": (
                    cached_randn((2, 5, 128), dtype=torch.float16),
                    (0, -64),
                ),
                "3d_last_dim_mixed": (
                    cached_randn((2, 5, 128), dtype=torch.float16),
                    (64, -32),
                ),
                "3d_dim1_negative": (
                    cached_randn((2, 5, 128), dtype=torch.float16),
                    (0, 0, -2, 0),
                ),
                "3d_dim1_negative_both": (
                    cached_randn((2, 5, 128), dtype=torch.float16),
                    (0, 0, -2, -2),
                ),
                "3d_dim1_mixed": (
                    cached_randn((2, 5, 128), dtype=torch.float16),
                    (0, 0, -1, 2),
                ),
                "4d_dim1_mixed": (
                    cached_randn((2, 5, 8, 64), dtype=torch.float16),
                    (0, 0, 0, 0, -1, 2),
                ),
                "4d_dim2_negative_both": (
                    cached_randn((2, 5, 8, 64), dtype=torch.float16),
                    (0, 0, -2, -2),
                ),
                "2d_last_dim_unaligned_fp16": (
                    cached_randn((1, 24608), dtype=torch.float16),
                    (0, 32),
                ),
                # The original #3916 repro shape: a 1-D target has no
                # alternative stick dim, so the mid-stick fill write at offset
                # 24608 takes the synthetic size-1 stick.
                "1d_last_dim_unaligned_fp16": (
                    cached_randn((24608,), dtype=torch.float16),
                    (0, 32),
                ),
                "1d_last_dim_unaligned_fp32": (
                    cached_randn((993,), dtype=torch.float32),
                    (0, 31),
                ),
                # Left pad: here it is the input copy, not the constant fill,
                # that writes mid-stick (at offset 32) and picks the alt.
                "1d_last_dim_unaligned_left_fp16": (
                    cached_randn((24608,), dtype=torch.float16),
                    (32, 0),
                ),
                "2d_last_dim_unaligned_fp16_small_pad": (
                    cached_randn((1, 24608), dtype=torch.float16),
                    (0, 64),
                ),
                "2d_last_dim_unaligned_fp32": (
                    cached_randn((1, 993), dtype=torch.float32),
                    (0, 31),
                ),
                "2d_both_dims_unaligned": (
                    cached_randn((3, 100), dtype=torch.float16),
                    (0, 28),
                ),
                "3d_last_dim_unaligned": (
                    cached_randn((2, 4, 100), dtype=torch.float16),
                    (0, 28),
                ),
            },
        },
        (
            "test_fallback",
            "test_fallback_cpu",
        ): {
            "param_sets": {
                "1d": (cached_randn((128,), dtype=torch.float16),),
                "2d": (cached_randn((256, 128), dtype=torch.float16),),
                "3d": (cached_randn((8, 16, 256), dtype=torch.float16),),
            },
            # The 3D fp16 (8, 16, 256) shape used to drift a single element
            # (~0.34 abs, 1/32768 elems) past tolerance and was xfailed in
            # commit 3a2d482 as a PT 2.12 CPU-reference numerics change. That
            # drift came from the ``sin`` in the chain; the fallback vehicle is
            # ``isin`` now (``sin`` and ``cumsum`` both have Spyre decompositions
            # and no longer fall back), and all three shapes pass, so the entry
            # is gone.
        },
        (
            "test_arange",
            "test_arange_cpu",
        ): {
            "param_sets": {
                "end": (64.0,),
                "start_end": (64.0, 128.0),
                "start_end_step": (0.0, 128.0, 2.0),
                # float32 is what the dtype-less spelling resolves to.
                "end_fp32": (64.0, torch.float32),
                "start_end_step_fp32": (5.0, 133.0, 3.0, torch.float32),
                "end_bf16": (256.0, torch.bfloat16),
                # An integer type computes in float32 and converts once, so any
                # length is served, including one that ends inside a stick.
                "end_int64": (64, torch.int64),
                "start_end_int64": (5, 69, torch.int64),
                "start_end_step_int64": (0, 192, 3, torch.int64),
                "end_int64_part_stick": (65, torch.int64),
                "start_end_int64_part_stick": (5, 64, torch.int64),
                "end_int32": (64, torch.int32),
                "start_end_step_int32": (-5, 60, 3, torch.int32),
                "end_int32_part_stick": (10, torch.int32),
                "start_end_int64_past_2p24": (2**24 - 64, 2**24 + 64, torch.int64),
                "start_end_step_int32_past_2p24": (
                    0,
                    2**24 + 2**16 + 1,
                    2**16,
                    torch.int32,
                ),
                # An integer dtype truncates a fractional start and step toward
                # zero, while the length still comes from the bounds as given.
                "start_end_step_int64_frac_step": (0, 10, 2.5, torch.int64),
                "start_end_step_int32_frac_start_step": (-5.5, 5, 1.5, torch.int32),
                "start_end_step_int64_step_truncates_to_zero": (0, 1, 0.5, torch.int64),
                # Past the cache bound (2**20) the ramp is assembled on device from
                # the cached one; the partial last step ends inside a stick.
                "end_fp32_past_cache_bound": (float(3 * 2**20 + 100), torch.float32),
                "start_end_step_int32_past_cache_bound": (
                    -7,
                    2 * 2**20 + 33,
                    1,
                    torch.int32,
                ),
            },
            # TODO: past 2**24 float32 no longer holds every integer, so an integer
            # arange there is refused rather than rounded; serving it needs integer
            # arithmetic on device.
            "expect_raise": dict.fromkeys(
                ["start_end_int64_past_2p24", "start_end_step_int32_past_2p24"],
                "the float32 it computes in cannot hold exactly",
            ),
        },
        (
            "test_empty_like",
            "test_empty_like_cpu",
        ): {
            "param_sets": {
                "1d_fp16": (cached_randn((64,), dtype=torch.float16),),
                "2d_fp16": (cached_randn((4, 8), dtype=torch.float16),),
                "2d_fp32": (cached_randn((4, 8), dtype=torch.float32),),
                "3d_fp16": (cached_randn((2, 4, 8), dtype=torch.float16),),
            },
        },
        (
            "test_empty_like_dtype_override",
            "test_empty_like_dtype_override_cpu",
        ): {
            "param_sets": {
                "fp16_to_fp32": (cached_randn((64, 128), dtype=torch.float16),),
                "fp32_to_fp16": (cached_randn((64, 128), dtype=torch.float32),),
            },
        },
        (
            "test_empty_like_memory_format",
            "test_empty_like_memory_format_cpu",
        ): {
            "param_sets": {
                "transposed_2d": (cached_randn((4, 8), dtype=torch.float16),),
            },
        },
        (
            "test_new_ones",
            "test_new_ones_cpu",
        ): {
            "param_sets": {
                "size_1": (
                    cached_randn((64, 256)),
                    ([64, 256]),
                ),
            },
        },
        (
            "test_ones",
            "test_ones_cpu",
        ): {
            "param_sets": {
                "1d": ((64,),),
                "2d_square": ((64, 64),),
                "2d": ((64, 128),),
                "3d": ((4, 3, 64),),
                "2d_padded": ((3, 50),),
            },
        },
        (
            "test_numel",
            "test_numel_cpu",
        ): {
            "param_sets": {
                "size_1": (cached_randn((64, 128)),),
            },
        },
        (
            "test_full",
            "test_full_cpu",
        ): {
            "param_sets": {
                "value_1": (([64, 128]), -65472.0),
                "value_2": (([64, 128]), -65504.0),
                "tuple": (((64, 64)), 1024.0),
                "size": (torch.Size([64, 128]), 1024.0),
            },
        },
        (
            "test_full_int32",
            "test_full_int32_cpu",
        ): {
            "param_sets": {
                "neg_fp16_limit": (([64, 128]), -65472),
                "tuple_shape": (((64, 64)), 1024),
                "size_object": (torch.Size([64, 128]), 1024),
                # Not exact in fp16/DL16: would expose rounding on the cached
                # scalar or the broadcast kernel.
                "odd_past_2048": (([64, 128]), 8191),
                "router_pad_token": (([64, 128]), 8193),
                "past_2_24": (([64, 128]), 16777217),
                "int32_max": (([64, 128]), 2**31 - 1),
                "int32_min": (([64, 128]), -(2**31)),
                "negative_odd": (([64, 128]), -8193),
            },
        },
        (
            "test_dropout_functional",
            "test_dropout_functional",
        ): {
            "param_sets": {
                "value_3d": (
                    cached_randn((64, 11, 2048)),
                    {
                        "p": 0.5,
                        "training": False,
                        "inplace": False,
                    },
                ),
                "value_4d": (
                    cached_randn((1, 64, 11, 512)),
                    {
                        "p": 0.0,
                        "training": False,
                        "inplace": False,
                    },
                ),
            },
        },
        ("test_softmax", "test_softmax_cpu_eager"): {
            "ops_dict": {
                "softmax": lambda dim, x: torch.softmax(x, dim=dim),
            },
            "param_sets": {
                "1d_aligned": (-1, cached_randn((256,), dtype=torch.float16)),
                "1d_unaligned": (-1, cached_randn((68,), dtype=torch.float16)),
                "2d_dim0": (0, cached_randn((512, 1024), dtype=torch.float16)),
                "2d_dim1": (1, cached_randn((512, 1024), dtype=torch.float16)),
                "2d_dim0_unaligned": (0, cached_randn((67, 129), dtype=torch.float16)),
                "2d_dim1_unaligned": (1, cached_randn((67, 129), dtype=torch.float16)),
                "3d_dim0": (0, cached_randn((256, 64, 128), dtype=torch.float16)),
                "3d_dim1": (1, cached_randn((256, 64, 128), dtype=torch.float16)),
                "3d_dim2": (2, cached_randn((256, 64, 128), dtype=torch.float16)),
                "3d_dim0_unaligned": (
                    0,
                    cached_randn((3, 7, 100), dtype=torch.float16),
                ),
                "3d_dim1_unaligned": (
                    1,
                    cached_randn((3, 7, 100), dtype=torch.float16),
                ),
                "3d_dim2_unaligned": (
                    2,
                    cached_randn((3, 7, 100), dtype=torch.float16),
                ),
                "4d_dim0": (0, cached_randn((6, 17, 32, 64), dtype=torch.float16)),
                "4d_dim1": (1, cached_randn((6, 17, 32, 64), dtype=torch.float16)),
                "4d_dim2": (2, cached_randn((6, 17, 32, 64), dtype=torch.float16)),
                "4d_dim3": (3, cached_randn((6, 17, 32, 64), dtype=torch.float16)),
                "4d_dim0_aligned": (
                    0,
                    cached_randn((6, 32, 32, 64), dtype=torch.float16),
                ),
                "4d_dim1_aligned": (
                    1,
                    cached_randn((6, 32, 32, 64), dtype=torch.float16),
                ),
                "4d_dim2_aligned": (
                    2,
                    cached_randn((6, 32, 32, 64), dtype=torch.float16),
                ),
                "4d_dim3_aligned": (
                    3,
                    cached_randn((6, 32, 32, 64), dtype=torch.float16),
                ),
                "4d_dim0_unaligned": (
                    0,
                    cached_randn((6, 17, 32, 100), dtype=torch.float16),
                ),
                "4d_dim1_unaligned": (
                    1,
                    cached_randn((6, 17, 32, 100), dtype=torch.float16),
                ),
                "4d_dim2_unaligned": (
                    2,
                    cached_randn((6, 17, 32, 100), dtype=torch.float16),
                ),
                "4d_dim3_unaligned": (
                    3,
                    cached_randn((6, 17, 32, 100), dtype=torch.float16),
                ),
                "attn_decode": (
                    -1,
                    cached_randn((2, 8, 1, 128), dtype=torch.float16),
                ),
                "attn_prefill": (
                    -1,
                    cached_randn((2, 8, 64, 64), dtype=torch.float16),
                ),
                "singleton_dim": (
                    -1,
                    cached_randn((32, 1), dtype=torch.float16),
                ),
                "sub_stick_16": (
                    -1,
                    cached_randn((4, 16), dtype=torch.float16),
                ),
                "negative_dim2": (
                    -2,
                    cached_randn((2, 8, 16, 128), dtype=torch.float16),
                ),
            },
        },
        ("test_softmax_bf16", "test_softmax_bf16_cpu_eager"): {
            "ops_dict": {
                "softmax_bf16": lambda dim, x: torch.softmax(x, dim=dim),
            },
            "param_sets": {
                "1d_aligned": (-1, cached_randn((256,), dtype=torch.bfloat16)),
                "1d_unaligned": (-1, cached_randn((68,), dtype=torch.bfloat16)),
                "2d_dim0": (0, cached_randn((512, 1024), dtype=torch.bfloat16)),
                "2d_dim1": (1, cached_randn((512, 1024), dtype=torch.bfloat16)),
                "2d_dim0_unaligned": (
                    0,
                    cached_randn((67, 129), dtype=torch.bfloat16),
                ),
                "2d_dim1_unaligned": (
                    1,
                    cached_randn((67, 129), dtype=torch.bfloat16),
                ),
                "3d_dim0": (0, cached_randn((256, 64, 128), dtype=torch.bfloat16)),
                "3d_dim1": (1, cached_randn((256, 64, 128), dtype=torch.bfloat16)),
                "3d_dim2": (2, cached_randn((256, 64, 128), dtype=torch.bfloat16)),
                "3d_dim0_unaligned": (
                    0,
                    cached_randn((3, 7, 100), dtype=torch.bfloat16),
                ),
                "3d_dim1_unaligned": (
                    1,
                    cached_randn((3, 7, 100), dtype=torch.bfloat16),
                ),
                "3d_dim2_unaligned": (
                    2,
                    cached_randn((3, 7, 100), dtype=torch.bfloat16),
                ),
                "4d_dim0": (0, cached_randn((6, 32, 32, 64), dtype=torch.bfloat16)),
                "4d_dim1": (1, cached_randn((6, 32, 32, 64), dtype=torch.bfloat16)),
                "4d_dim2": (2, cached_randn((6, 32, 32, 64), dtype=torch.bfloat16)),
                "4d_dim3": (3, cached_randn((6, 32, 32, 64), dtype=torch.bfloat16)),
                "attn_decode": (
                    -1,
                    cached_randn((2, 8, 1, 128), dtype=torch.bfloat16),
                ),
            },
        },
        ("test_softmax_b2f", "test_softmax_b2f_cpu_eager"): {
            # b2f: bfloat16 input -> fp32 output softmax
            "ops_dict": {
                "softmax_b2f": lambda dim, x: torch.softmax(
                    x, dim=dim, dtype=torch.float32
                ),
            },
            "param_sets": {
                "1d_aligned": (-1, cached_randn((256,), dtype=torch.bfloat16)),
                "1d_unaligned": (-1, cached_randn((68,), dtype=torch.bfloat16)),
                "2d_dim0": (0, cached_randn((512, 1024), dtype=torch.bfloat16)),
                "2d_dim1": (1, cached_randn((512, 1024), dtype=torch.bfloat16)),
                "3d_dim0": (0, cached_randn((256, 64, 128), dtype=torch.bfloat16)),
                "3d_dim1": (1, cached_randn((256, 64, 128), dtype=torch.bfloat16)),
                "3d_dim2": (2, cached_randn((256, 64, 128), dtype=torch.bfloat16)),
                "3d_dim2_unaligned": (
                    2,
                    cached_randn((3, 7, 100), dtype=torch.bfloat16),
                ),
                "4d_dim0": (0, cached_randn((6, 32, 32, 64), dtype=torch.bfloat16)),
                "4d_dim3": (3, cached_randn((6, 32, 32, 64), dtype=torch.bfloat16)),
            },
        },
        ("test_softmax_numerical_stability", "test_softmax_cpu_eager"): {
            "ops_dict": {
                "softmax": lambda dim, x: torch.softmax(x, dim=dim),
            },
            "param_sets": {
                "large_positive": (
                    -1,
                    cached_randn((4, 64), dtype=torch.float16) + 100.0,
                ),
                "large_negative": (
                    -1,
                    cached_randn((4, 64), dtype=torch.float16) - 100.0,
                ),
                "all_zeros": (-1, torch.zeros((4, 64), dtype=torch.float16)),
                "all_ones": (-1, torch.ones((4, 64), dtype=torch.float16)),
            },
        },
        ("test_softmax_fp32", "test_softmax_fp32_cpu_eager"): {
            "ops_dict": {
                "softmax_fp32": lambda dim, x: torch.softmax(
                    x, dim=dim, dtype=torch.float32
                ),
            },
            "param_sets": {
                # fp32 -> fp32 softmax
                "1d_aligned": (-1, cached_randn((256,), dtype=torch.float32)),
                "1d_unaligned": (-1, cached_randn((68,), dtype=torch.float32)),
                "2d_dim0": (0, cached_randn((512, 1024), dtype=torch.float32)),
                "2d_dim1": (1, cached_randn((512, 1024), dtype=torch.float32)),
                "2d_dim0_unaligned": (0, cached_randn((67, 100), dtype=torch.float32)),
                "2d_dim1_unaligned": (1, cached_randn((67, 100), dtype=torch.float32)),
                "3d_dim0": (0, cached_randn((256, 64, 128), dtype=torch.float32)),
                "3d_dim1": (1, cached_randn((256, 64, 128), dtype=torch.float32)),
                "3d_dim2": (2, cached_randn((256, 64, 128), dtype=torch.float32)),
                "3d_dim0_unaligned": (
                    0,
                    cached_randn((3, 7, 100), dtype=torch.float32),
                ),
                "3d_dim1_unaligned": (
                    1,
                    cached_randn((3, 7, 100), dtype=torch.float32),
                ),
                "3d_dim2_unaligned": (
                    2,
                    cached_randn((3, 7, 100), dtype=torch.float32),
                ),
                "4d_dim0": (0, cached_randn((6, 32, 32, 64), dtype=torch.float32)),
                "4d_dim1": (1, cached_randn((6, 32, 32, 64), dtype=torch.float32)),
                "4d_dim2": (2, cached_randn((6, 32, 32, 64), dtype=torch.float32)),
                "4d_dim3": (3, cached_randn((6, 32, 32, 64), dtype=torch.float32)),
                "4d_dim0_unaligned": (
                    0,
                    cached_randn((6, 17, 32, 100), dtype=torch.float32),
                ),
                "4d_dim1_unaligned": (
                    1,
                    cached_randn((6, 17, 32, 100), dtype=torch.float32),
                ),
                "4d_dim2_unaligned": (
                    2,
                    cached_randn((6, 17, 32, 100), dtype=torch.float32),
                ),
                "4d_dim3_unaligned": (
                    3,
                    cached_randn((6, 17, 32, 100), dtype=torch.float32),
                ),
            },
        },
        ("test_softmax_h2f", "test_softmax_h2f_cpu_eager"): {
            # h2f: fp16 input -> fp32 output softmax
            "ops_dict": {
                "softmax_h2f": lambda dim, x: torch.softmax(
                    x, dim=dim, dtype=torch.float32
                ),
            },
            "param_sets": {
                "1d_aligned": (-1, cached_randn((256,), dtype=torch.float16)),
                "2d_dim0": (0, cached_randn((512, 1024), dtype=torch.float16)),
                "2d_dim1": (1, cached_randn((512, 1024), dtype=torch.float16)),
                "3d_dim0": (0, cached_randn((256, 64, 128), dtype=torch.float16)),
                "3d_dim1": (1, cached_randn((256, 64, 128), dtype=torch.float16)),
                "3d_dim2": (2, cached_randn((256, 64, 128), dtype=torch.float16)),
                "4d_dim0": (0, cached_randn((6, 32, 32, 64), dtype=torch.float16)),
                "4d_dim1": (1, cached_randn((6, 32, 32, 64), dtype=torch.float16)),
                "4d_dim2": (2, cached_randn((6, 32, 32, 64), dtype=torch.float16)),
                "4d_dim3": (3, cached_randn((6, 32, 32, 64), dtype=torch.float16)),
                "1d_unaligned": (-1, cached_randn((68,), dtype=torch.float16)),
                "2d_dim0_unaligned": (0, cached_randn((67, 129), dtype=torch.float16)),
                "2d_dim1_unaligned": (1, cached_randn((67, 129), dtype=torch.float16)),
                "3d_dim0_unaligned": (
                    0,
                    cached_randn((3, 7, 100), dtype=torch.float16),
                ),
                "3d_dim1_unaligned": (
                    1,
                    cached_randn((3, 7, 100), dtype=torch.float16),
                ),
                "3d_dim2_unaligned": (
                    2,
                    cached_randn((3, 7, 100), dtype=torch.float16),
                ),
                "4d_dim0_unaligned": (
                    0,
                    cached_randn((6, 17, 32, 100), dtype=torch.float16),
                ),
                "4d_dim1_unaligned": (
                    1,
                    cached_randn((6, 17, 32, 100), dtype=torch.float16),
                ),
                "4d_dim2_unaligned": (
                    2,
                    cached_randn((6, 17, 32, 100), dtype=torch.float16),
                ),
                "4d_dim3_unaligned": (
                    3,
                    cached_randn((6, 17, 32, 100), dtype=torch.float16),
                ),
            },
        },
        (
            "test_size_one",
            "test_unary_op_cpu",
        ): {
            "ops_dict": {
                "exp": torch.exp,
            },
            "param_sets": {
                "1d0": {cached_randn((1,), dtype=torch.float16)},
                "2d0": {cached_randn((1, 3), dtype=torch.float16)},
                "2d1": {cached_randn((2, 1), dtype=torch.float16)},
                "3d0": {cached_randn((1, 3, 4), dtype=torch.float16)},
                "3d1": {cached_randn((2, 1, 4), dtype=torch.float16)},
                "3d2": {cached_randn((2, 3, 1), dtype=torch.float16)},
                "3d01": {cached_randn((1, 1, 4), dtype=torch.float16)},
                "3d02": {cached_randn((2, 3, 1), dtype=torch.float16)},
                "3d12": {cached_randn((1, 1, 4), dtype=torch.float16)},
                "4d0": {cached_randn((1, 3, 4, 5), dtype=torch.float16)},
                "4d1": {cached_randn((2, 1, 4, 5), dtype=torch.float16)},
                "4d2": {cached_randn((2, 3, 1, 5), dtype=torch.float16)},
                "4d3": {cached_randn((2, 3, 4, 1), dtype=torch.float16)},
                "4d01": {cached_randn((1, 1, 4, 5), dtype=torch.float16)},
                "4d02": {cached_randn((1, 3, 1, 5), dtype=torch.float16)},
                "4d03": {cached_randn((1, 3, 4, 1), dtype=torch.float16)},
                "4d12": {cached_randn((2, 1, 1, 1), dtype=torch.float16)},
                "4d13": {cached_randn((2, 1, 4, 1), dtype=torch.float16)},
                "4d23": {cached_randn((2, 3, 1, 1), dtype=torch.float16)},
                "4d012": {cached_randn((1, 1, 1, 5), dtype=torch.float16)},
                "4d013": {cached_randn((1, 1, 4, 1), dtype=torch.float16)},
                "4d023": {cached_randn((1, 3, 1, 1), dtype=torch.float16)},
                "4d123": {cached_randn((2, 1, 1, 1), dtype=torch.float16)},
            },
        },
        (
            "test_bitwise_not",
            "test_bitwise_unary_op",
        ): {
            "ops_dict": {
                "bitwise_not": torch.bitwise_not,
            },
            "param_sets": {
                "bool_1d": (cached_randn((256), dtype=torch.float16) > 0,),
                "bool_2d": (cached_randn((128, 256), dtype=torch.float16) > 0,),
                "bool_3d": (cached_randn((8, 32, 128), dtype=torch.float16) > 0,),
                "bool_4d": (cached_randn((2, 8, 32, 64), dtype=torch.float16) > 0,),
                "int32_1d": (_cached_int32_bits((256,)),),
                "int32_2d": (_cached_int32_bits((67, 256)),),
                "int32_3d": (_cached_int32_bits((8, 32, 128)),),
                "int32_4d": (_cached_int32_bits((2, 8, 32, 64)),),
                "int32_pad_2d": (_cached_int32_bits((4, 17)),),
                # int64 is held in 32-bit words on device, so its values stay in range.
                "int64_2d": (_cached_int32_bits((67, 256)).to(torch.int64),),
                "int8_2d": (torch.randint(-128, 127, (128, 256), dtype=torch.int8),),
            },
            # TODO: int8 has no device bitwise op; when one exists this must pass.
            "expect_raise": {
                "int8_2d": "bitwise_not on operands of formats",
            },
        },
        (
            "test_bitwise_shift",
            "test_bitwise_unary_op",
        ): {
            # int32 words over the full 32-bit range, negative ones included.
            # -1, 32 and 40 are outside the device immediate's 0..31: torch gives
            # 0 for `<<` and the sign fill for `>>`.
            "ops_dict": {
                "lshift_0": lambda x: x << 0,
                "lshift_1": lambda x: x << 1,
                "lshift_15": lambda x: x << 15,
                "lshift_31": lambda x: x << 31,
                "lshift_32": lambda x: x << 32,
                "lshift_neg1": lambda x: x << -1,
                "rshift_1": lambda x: x >> 1,
                "rshift_16": lambda x: x >> 16,
                "rshift_31": lambda x: x >> 31,
                "rshift_40": lambda x: x >> 40,
                "rshift_neg1": lambda x: x >> -1,
            },
            "param_sets": {
                "int32_2d": (cached_randint((67, 256), low=-(2**31), high=2**31 - 1),),
                "int32_pad_2d": (
                    cached_randint((4, 17), low=-(2**31), high=2**31 - 1),
                ),
            },
        },
        (
            "test_bitwise_shift_unsupported",
            "test_bitwise_unary_op",
        ): {
            "ops_dict": {
                "lshift_3": lambda x: x << 3,
                "rshift_by_tensor": lambda x: x >> x,
            },
            "param_sets": {
                "int8": (torch.randint(-128, 127, (4, 64), dtype=torch.int8),),
                "int64": (torch.randint(0, 1000, (4, 64), dtype=torch.int64),),
                "int32": (cached_randint((4, 64), low=0, high=31),),
            },
            # TODO: the device shift serves 32-bit lanes (16-bit ones wait on
            # SENINT16 support) and takes a constant amount; when either grows,
            # the matching case must pass.
            "expect_raise": {
                "lshift_3_int8": "bitwise_left_shift on torch.int8",
                "lshift_3_int64": "bitwise_left_shift on torch.int64",
                "rshift_by_tensor_int8": "bitwise_right_shift by a tensor amount",
                "rshift_by_tensor_int64": "bitwise_right_shift by a tensor amount",
                "rshift_by_tensor_int32": "bitwise_right_shift by a tensor amount",
            },
        },
        (
            "test_bitwise_and",
            "test_bitwise_binary_op",
        ): {
            "ops_dict": {
                "bitwise_and": torch.bitwise_and,
            },
            "param_sets": {
                "bool_1d": (
                    cached_randn((256), dtype=torch.float16) > 0,
                    cached_randn((256), dtype=torch.float16) > 0,
                ),
                "bool_2d": (
                    cached_randn((128, 256), dtype=torch.float16) > 0,
                    cached_randn((128, 256), dtype=torch.float16) > 0,
                ),
                "bool_3d": (
                    cached_randn((8, 32, 128), dtype=torch.float16) > 0,
                    cached_randn((8, 32, 128), dtype=torch.float16) > 0,
                ),
                "bool_4d": (
                    cached_randn((2, 8, 32, 64), dtype=torch.float16) > 0,
                    cached_randn((2, 8, 32, 64), dtype=torch.float16) > 0,
                ),
                "int8_2d": (
                    torch.randint(-128, 127, (128, 256), dtype=torch.int8),
                    torch.randint(-128, 127, (128, 256), dtype=torch.int8),
                ),
            },
            # TODO: int8 has no device bitwise op; when one exists this must pass.
            "expect_raise": {
                "int8_2d": "bitwise_and on operands of formats",
            },
        },
        (
            "test_bitwise_bool",
            "test_bitwise_binary_op",
        ): {
            # bool takes logical_or, and ne for xor.
            "ops_dict": {
                "or": torch.bitwise_or,
                "xor": torch.bitwise_xor,
            },
            "param_sets": {
                "2d": (
                    cached_randn((128, 256), dtype=torch.float16) > 0,
                    cached_randn((128, 256), differentiation=1, dtype=torch.float16)
                    > 0,
                ),
                "bcast_4d": (
                    cached_randn((2, 8, 32, 64), dtype=torch.float16) > 0,
                    cached_randn((2, 1, 32, 64), dtype=torch.float16) > 0,
                ),
            },
        },
        (
            "test_bitwise_int32",
            "test_bitwise_binary_op",
        ): {
            "ops_dict": {
                "and": torch.bitwise_and,
                "or": torch.bitwise_or,
                "xor": torch.bitwise_xor,
            },
            "param_sets": {
                "1d": (_cached_int32_bits((256,)), _cached_int32_bits((256,), 1)),
                "2d": (
                    _cached_int32_bits((67, 256)),
                    _cached_int32_bits((67, 256), 1),
                ),
                "3d": (
                    _cached_int32_bits((8, 32, 128)),
                    _cached_int32_bits((8, 32, 128), 1),
                ),
                "4d": (
                    _cached_int32_bits((2, 8, 32, 64)),
                    _cached_int32_bits((2, 8, 32, 64), 1),
                ),
                "pad_2d": (
                    _cached_int32_bits((4, 17)),
                    _cached_int32_bits((4, 17), 1),
                ),
                # int64 is held in 32-bit words on device, so its values stay in range.
                "int64_2d": (
                    _cached_int32_bits((67, 256)).to(torch.int64),
                    _cached_int32_bits((67, 256), 1).to(torch.int64),
                ),
                # a cipher-style 16-bit mask
                "mask_scalar": (_cached_int32_bits((67, 256)), 0xFFFF),
                "bcast_row": (
                    _cached_int32_bits((67, 256)),
                    _cached_int32_bits((67, 1), 1),
                ),
            },
        },
        (
            # Integer comparisons give fp32-backed bools (32 elems/stick); combining
            # two of them must not assume the 64-elem stick of an fp16 bool.
            "test_logical_int_mask",
            "test_logical_int_mask_compiled",
        ): {
            "ops_dict": {
                "and": lambda a, b: torch.logical_and(a >= 0, a < b),
                "or": lambda a, b: torch.logical_or(a < 0, a >= b),
                "where_and": lambda a, b: torch.where(
                    torch.logical_and(a >= 0, a < b), a, torch.zeros_like(a)
                ),
            },
            "param_sets": {
                f"{str(dtype).split('.')[-1]}_{n}": (
                    torch.randint(-50, 1050, (n,), dtype=dtype),
                    torch.full((n,), 1000, dtype=dtype),
                )
                for dtype in (torch.int64, torch.int32)
                for n in (1, 7, 64, 512)
            },
        },
        (
            # An fp16-backed and an fp32-backed bool are converted to one format.
            "test_logical_mixed_bool_mask",
            "test_logical_int_mask_compiled",
        ): {
            "ops_dict": {
                "and": lambda x, a: torch.logical_and(x >= 0, a < 1000),
            },
            "param_sets": {
                f"fp16_int32_{n}": (
                    cached_randn((n,), dtype=torch.float16),
                    # About half are below the 1000 the op compares with.
                    torch.randint(950, 1050, (n,), dtype=torch.int32),
                )
                for n in (64, 130)
            },
        },
        (
            "test_logical_not",
            "test_fallback_unary_op_cpu",
        ): {
            "ops_dict": {
                "logical_not": torch.logical_not,
            },
            "param_sets": {
                "1d_fp16": (cached_randn(128, dtype=torch.float16),),
                "1d_bool": (cached_randn(128, dtype=torch.float16) > 0,),
                "2d_fp16": (cached_randn((4, 128), dtype=torch.float16),),
                "2d_bool": (cached_randn((4, 128), dtype=torch.float16) > 0,),
                "3d_fp16": (cached_randn((2, 4, 128), dtype=torch.float16),),
                "3d_bool": (cached_randn((2, 4, 128), dtype=torch.float16) > 0,),
                "4d_fp16": (cached_randn((1, 2, 4, 128), dtype=torch.float16),),
                "4d_bool": (cached_randn((1, 2, 4, 128), dtype=torch.float16) > 0,),
                "fp16_single_elem": (cached_randn(1, dtype=torch.float16),),
                "bool_single_elem": (cached_randn(1, dtype=torch.float16) > 0,),
                "fp16_signed_0": (
                    torch.tensor([0.0, -0.0, 1.0, -1.0], dtype=torch.float16),
                ),
            },
        },
        (
            "test_inplace_op",
            "test_inplace_op_cpu",
        ): {
            "ops_dict": {
                "add": torch.Tensor.add_,
                "mul": torch.Tensor.mul_,
            },
            "param_sets": {
                "1d": (
                    torch.zeros(128, dtype=torch.float16),
                    cached_randn((128,)),
                ),
                "2d": (
                    torch.zeros(4, 128, dtype=torch.float16),
                    cached_randn((4, 128)),
                ),
                "3d": (
                    torch.zeros(3, 4, 128, dtype=torch.float16),
                    cached_randn((3, 4, 128)),
                ),
                "4d": (
                    cached_randn((2, 3, 4, 5), dtype=torch.float32),
                    cached_randn((1, 3, 4, 5), dtype=torch.float32),
                ),
                "4d_with_zeros": (
                    torch.zeros(2, 3, 16, 16, dtype=torch.float16),
                    cached_randn((2, 3, 16, 16), dtype=torch.float16),
                ),
                "4d_with_nan": (
                    cached_randn((2, 3, 4, 5), dtype=torch.float32),
                    torch.full((2, 3, 4, 5), float("nan")),
                ),
                "5d": (
                    cached_randn((2, 3, 4, 8, 8), dtype=torch.float16),
                    cached_randn(
                        (2, 3, 4, 8, 8), dtype=torch.float16, differentiation=1
                    ),
                ),
                "5d_with_ones": (
                    torch.ones(2, 10, 3, 32, 32, dtype=torch.float32),
                    torch.ones(2, 10, 3, 32, 32, dtype=torch.float32),
                ),
                "5d_with_inf": (
                    cached_randn((2, 3, 4, 8, 8), dtype=torch.float16),
                    torch.full((2, 3, 4, 8, 8), float("inf"), dtype=torch.float16),
                ),
            },
            "expect_fail": {
                "mul_4d_with_nan": "cpu and spyre result mismatch for torch.mul_ with 4d tensor of NaN (#1829)",
                "mul_5d_with_inf": "cpu and spyre result mismatch for torch.mul_ with 5d tensor of inf (#1830)",
            },
        },
        (
            "test_inplace_copy",
            "test_inplace_op_cpu",
        ): {
            "ops_dict": {
                "copy": torch.Tensor.copy_,
            },
            "param_sets": {
                "1d": (
                    torch.zeros(128, dtype=torch.float16),
                    cached_randn((128,)),
                ),
                "2d": (
                    torch.zeros(4, 128, dtype=torch.float16),
                    cached_randn((4, 128)),
                ),
                "3d": (
                    torch.zeros(3, 4, 128, dtype=torch.float16),
                    cached_randn((3, 4, 128)),
                ),
                "bool": (
                    torch.zeros(128, dtype=torch.bool),  # bool tensor
                    (cached_randn((128,)) > 0),  # bool tensor
                ),
                "float2bool": (
                    torch.zeros(128, dtype=torch.bool),  # bool tensor
                    (cached_randn((128,)) > 0).to(dtype=torch.float16),  # float tensor
                ),
                "bool2float": (
                    torch.zeros(128, dtype=torch.float16),  # float tensor
                    cached_randn((128,)) > 0,  # bool tensor
                ),
                "2d_transposed_src": (
                    torch.zeros(128, 256, dtype=torch.float16),
                    cached_randn((256, 128)).t(),
                ),
                # (dst, src): the smallest normal fp16 value is copied into zeros.
                "5d_small_values": (
                    torch.zeros(2, 3, 4, 5, 6, dtype=torch.float16),
                    torch.full(
                        (2, 3, 4, 5, 6),
                        torch.finfo(torch.float16).tiny,
                        dtype=torch.float16,
                    ),
                ),
                # (dst, src): a quarter of the fp16 max (16376) is copied from a
                # non-contiguous source into zeros. The LX wraps add the value
                # to itself ((x + x) / 2, sum(dim=0)), so it must stay well
                # below the fp16 max: 65504 overflows the CPU reference, and
                # 32752 overflows on the device, where it rounds up to 32768
                # and the sum reaches 65536.
                "5d_large_strided": (
                    torch.zeros(2, 3, 4, 8, 16, dtype=torch.float16),
                    torch.full(
                        (4, 6, 8, 16, 32),
                        torch.finfo(torch.float16).max / 4,
                        dtype=torch.float16,
                    )[::2, ::2, ::2, ::2, ::2],
                ),
                "5d_nan_with_inf": (
                    torch.full((2, 3, 4, 8, 8), float("inf")),
                    torch.full((2, 3, 4, 8, 8), float("nan")),
                ),
            },
        },
        (
            "test_inplace_copy_noncontiguous",
            "test_inplace_copy_noncontiguous_cpu",
        ): {
            "param_sets": {
                "transposed_dst": (
                    torch.zeros(256, 128, dtype=torch.float16),
                    cached_randn((128, 256)),
                ),
                "transposed_src_and_dst": (
                    torch.zeros(256, 128, dtype=torch.float16),
                    cached_randn((256, 128)).t(),
                ),
            },
        },
        (
            "test_squeeze",
            "test_dim_op_cpu_eager",
        ): {
            "ops_dict": {
                "single": lambda dim, x: torch.squeeze(x, dim),
            },
            "param_sets": {
                "2d0": (0, cached_randn((1, 128))),
                "2d1": (1, cached_randn((4, 1))),
                "3d0": (0, cached_randn((1, 4, 128))),
                "3d1": (1, cached_randn((3, 1, 128))),
                "3d2": (2, cached_randn((3, 4, 1))),
                "4d0": (0, cached_randn((1, 3, 4, 128))),
                "4d1": (1, cached_randn((2, 1, 4, 128))),
                "4d2": (2, cached_randn((2, 3, 1, 128))),
                "4d3": (3, cached_randn((2, 3, 4, 1))),
            },
        },
        (
            "test_squeeze",
            "test_dim_op_cpu",
        ): {
            "ops_dict": {
                # exp(squeeze(x)) triggers internal compile in eager mode that
                # fails on shapes where the squeezed dim is the last dimension
                "combined": lambda dim, x: torch.exp(torch.squeeze(x, dim)),
            },
            "param_sets": {
                "2d0": (0, cached_randn((1, 128))),
                "2d1": (1, cached_randn((4, 1))),
                "3d0": (0, cached_randn((1, 4, 128))),
                "3d1": (1, cached_randn((3, 1, 128))),
                "3d2": (2, cached_randn((3, 4, 1))),
                "4d0": (0, cached_randn((1, 3, 4, 128))),
                "4d1": (1, cached_randn((2, 1, 4, 128))),
                "4d2": (2, cached_randn((2, 3, 1, 128))),
                "4d3": (3, cached_randn((2, 3, 4, 1))),
            },
        },
        (
            "test_squeeze_reduction",
            "test_dim_op_cpu_eager",
        ): {
            "ops_dict": {
                "sum": lambda dim, x: torch.squeeze(
                    torch.sum(x, dim, keepdim=True), dim
                ),
            },
            "param_sets": {
                "2d0": (0, cached_randn((4, 128))),
                "3d0": (0, cached_randn((3, 4, 128))),
                "3d1": (1, cached_randn((3, 4, 128))),
                "4d0": (0, cached_randn((2, 3, 4, 128))),
                "4d1": (1, cached_randn((2, 3, 4, 128))),
                "4d2": (2, cached_randn((2, 3, 4, 128))),
                "3d2": (2, cached_randn((3, 4, 128))),
                "2d1": (1, cached_randn((4, 128))),
                "4d3": (3, cached_randn((2, 3, 4, 128))),
            },
        },
        (
            "test_unsqueeze",
            "test_dim_op_cpu_eager",
        ): {
            "ops_dict": {
                "single": lambda dim, x: torch.unsqueeze(x, dim),
            },
            "param_sets": {
                "1d0": (0, cached_randn((128,))),
                "1d1": (1, cached_randn((128,))),
                "2d0": (0, cached_randn((4, 128))),
                "2d1": (1, cached_randn((4, 128))),
                "2d2": (2, cached_randn((4, 128))),
                "3d0": (0, cached_randn((3, 4, 128))),
                "3d1": (1, cached_randn((3, 4, 128))),
                "3d2": (2, cached_randn((3, 4, 128))),
                "3d3": (3, cached_randn((3, 4, 128))),
                "4d0": (0, cached_randn((2, 3, 4, 128))),
                "4d1": (1, cached_randn((2, 3, 4, 128))),
                "4d2": (2, cached_randn((2, 3, 4, 128))),
                "4d3": (3, cached_randn((2, 3, 4, 128))),
                "4d4": (4, cached_randn((2, 3, 4, 128))),
            },
        },
        (
            "test_unsqueeze",
            "test_dim_op_cpu",
        ): {
            "ops_dict": {
                # exp(unsqueeze(x)) triggers internal compile in eager mode that
                # fails with host dimension lookup errors
                "combined": lambda dim, x: torch.exp(torch.unsqueeze(x, dim)),
            },
            "param_sets": {
                "1d0": (0, cached_randn((128,))),
                "1d1": (1, cached_randn((128,))),
                "2d0": (0, cached_randn((4, 128))),
                "2d1": (1, cached_randn((4, 128))),
                "2d2": (2, cached_randn((4, 128))),
                "3d0": (0, cached_randn((3, 4, 128))),
                "3d1": (1, cached_randn((3, 4, 128))),
                "3d2": (2, cached_randn((3, 4, 128))),
                "3d3": (3, cached_randn((3, 4, 128))),
                "4d0": (0, cached_randn((2, 3, 4, 128))),
                "4d1": (1, cached_randn((2, 3, 4, 128))),
                "4d2": (2, cached_randn((2, 3, 4, 128))),
                "4d3": (3, cached_randn((2, 3, 4, 128))),
                "4d4": (4, cached_randn((2, 3, 4, 128))),
            },
        },
        (
            "test_unsqueeze_broadcast",
            "test_dim_op_cpu",
        ): {
            "ops_dict": {
                "add": lambda dim, x, y: torch.add(x, torch.unsqueeze(y, dim)),
            },
            "param_sets": {
                "1d0": (0, cached_randn((4, 128)), cached_randn((128,))),
                "2d0": (0, cached_randn((3, 4, 128)), cached_randn((4, 128))),
                "2d1": (1, cached_randn((3, 4, 128)), cached_randn((3, 128))),
                "3d0": (0, cached_randn((2, 3, 4, 128)), cached_randn((3, 4, 128))),
                "3d1": (1, cached_randn((2, 3, 4, 128)), cached_randn((2, 4, 128))),
                "3d2": (2, cached_randn((2, 3, 4, 128)), cached_randn((2, 3, 128))),
                "1d1": (1, cached_randn((4, 128)), cached_randn((4,))),
                "2d2": (2, cached_randn((3, 4, 128)), cached_randn((3, 4))),
                "3d3": (3, cached_randn((2, 3, 4, 128)), cached_randn((2, 3, 4))),
            },
        },
        ("test_attention", "test_attention_cpu"): {
            "param_sets": {
                "3d": (
                    cached_randn((4, 256, 128), dtype=torch.float16),  # q
                    cached_randn((4, 256, 128), dtype=torch.float16),  # k
                    cached_randn((4, 256, 128), dtype=torch.float16),  # v
                    torch.tensor(1 / (128**0.5), dtype=torch.float16).repeat(
                        4, 256, 256
                    ),  # sm_scale
                ),
                "3d_batch_size_1": (
                    cached_randn((1, 4, 256, 128), dtype=torch.float16),  # q
                    cached_randn((1, 4, 256, 128), dtype=torch.float16),  # k
                    cached_randn((1, 4, 256, 128), dtype=torch.float16),  # v
                    torch.tensor(1 / (128**0.5), dtype=torch.float16).repeat(
                        4, 256, 256
                    ),  # sm_scale
                ),
                "4d": (
                    cached_randn((8, 4, 128, 64), dtype=torch.float16),  # q
                    cached_randn((8, 4, 128, 64), dtype=torch.float16),  # k
                    cached_randn((8, 4, 128, 64), dtype=torch.float16),  # v
                    torch.tensor(1 / (128**0.5), dtype=torch.float16).repeat(
                        8, 4, 128, 128
                    ),  # sm_scale
                ),
            },
        },
        ("test_layernorm", "test_layernorm_cpu"): {
            "param_sets": {
                "2d": (
                    cached_randn((256, 128), dtype=torch.float16),  # input
                    cached_randn((128), dtype=torch.float16),  # weight
                    torch.zeros([128], dtype=torch.float16),  # bias
                ),
                "2d_transposed": (
                    cached_randn((128, 256), dtype=torch.float16).transpose(0, 1),
                    cached_randn((128), dtype=torch.float16),
                    torch.zeros([128], dtype=torch.float16),
                ),
                "2d_fp32": (
                    cached_randn((256, 128), dtype=torch.float32),
                    cached_randn((128), dtype=torch.float32),
                    cached_randn((128), dtype=torch.float32, differentiation=1),
                ),
                "2d_fp32_transposed": (
                    cached_randn((128, 256), dtype=torch.float32).transpose(0, 1),
                    cached_randn((128), dtype=torch.float32),
                    cached_randn((128), dtype=torch.float32, differentiation=1),
                ),
            },
        },
        ("test_rmsnorm", "test_rmsnorm_cpu"): {
            "param_sets": {
                "2d": (cached_randn((256, 128), dtype=torch.float16),),
                "3d": (cached_randn((64, 256, 128), dtype=torch.float16),),
                "4d": (cached_randn((4, 17, 256, 128), dtype=torch.float16),),
            },
        },
        ("test_layernorm_functional", "test_layernorm_functional_cpu"): {
            "param_sets": {
                "weight_and_bias": (
                    cached_randn((64, 256), dtype=torch.float16),
                    torch.zeros((64, 256), dtype=torch.float16),
                    cached_randn((256,), dtype=torch.float16),
                    cached_randn((256,), dtype=torch.float16),
                    None,
                ),
                "weight_bias_eps": (
                    cached_randn((64, 256), dtype=torch.float16, differentiation=1),
                    torch.zeros((64, 256), dtype=torch.float16),
                    cached_randn((256,), dtype=torch.float16, differentiation=1),
                    cached_randn((256,), dtype=torch.float16, differentiation=1),
                    1e-3,
                ),
                "fused_residual": (
                    cached_randn((64, 256), dtype=torch.float16, differentiation=2),
                    cached_randn((64, 256), dtype=torch.float16, differentiation=3),
                    cached_randn((256,), dtype=torch.float16, differentiation=2),
                    cached_randn((256,), dtype=torch.float16, differentiation=2),
                    None,
                ),
            },
        },
        ("test_rmsnorm_manual", "test_rmsnorm_manual_cpu"): {
            "param_sets": {
                "2d": (
                    cached_randn((64, 256), dtype=torch.float16),
                    torch.ones((256,), dtype=torch.float16),
                ),
            },
        },
        # TODO: aten::native_batch_norm not implemented for the 'spyre' backend
        # (runtime NotImplementedError before compilation) (issue #1889)
        ("test_batch_norm_functional", "test_batch_norm_functional_cpu"): {
            "param_sets": {
                "eval_mode": (
                    cached_randn((64, 256), dtype=torch.float16),
                    torch.zeros((256,), dtype=torch.float16),
                    torch.ones((256,), dtype=torch.float16),
                    torch.ones((256,), dtype=torch.float16),
                    torch.zeros((256,), dtype=torch.float16),
                ),
            },
            # TODO: a missing feature, not a design limit. When aten::native_batch_norm
            # is registered this stops raising, and the case has to become a positive one.
            "expect_raise": {"eval_mode": "Could not run 'aten::native_batch_norm'"},
        },
        # TODO: group_norm fails layout propagation with a stick incompatibility
        # (issue #3287).
        ("test_group_norm_functional", "test_group_norm_functional_cpu"): {
            "param_sets": {
                "8_groups": (
                    cached_randn((64, 256, 16), dtype=torch.float16),
                    cached_randn((256,), dtype=torch.float16),
                    cached_randn((256,), dtype=torch.float16),
                ),
            },
            "expect_fail": {
                "8_groups": "compile fails in split_multi_ops with KeyError: 'No FX "
                "node for buf...', #3287"
            },
        },
        # beta is a Python constant folded into the traced graph. beta=2 stays
        # on the log branch; beta=50 pushes most elements past the threshold;
        # beta=0 is legal in aten and saturates every element to +inf.
        ("test_softplus", "test_softplus_cpu"): {
            "param_sets": {
                "2d": (cached_randn((256, 128), dtype=torch.float16), 1.0),
                "3d": (cached_randn((64, 256, 128), dtype=torch.float16), 1.0),
                "4d": (cached_randn((4, 17, 256, 128), dtype=torch.float16), 1.0),
                "5d": (cached_randn((1, 1, 7, 13, 19), dtype=torch.float16), 1.0),
                "2d_beta_0p5": (cached_randn((256, 128), dtype=torch.float16), 0.5),
                "2d_beta_50": (cached_randn((256, 128), dtype=torch.float16), 50.0),
                "2d_beta_0": (cached_randn((256, 128), dtype=torch.float16), 0.0),
                # One/two softplus(0) * 2^32 values fit DLFloat16; three do
                # not. Exercise both sides of the LX reduction boundary.
                **{
                    f"{rows}x64_beta_0": (
                        cached_randn((rows, 64), dtype=torch.float16),
                        0.0,
                    )
                    for rows in (1, 2, 3)
                },
                "5d_beta_0p5": (
                    cached_randn((1, 1, 7, 13, 19), dtype=torch.float16),
                    0.5,
                ),
                "5d_beta_2": (
                    cached_randn((1, 1, 7, 13, 19), dtype=torch.float16),
                    2.0,
                ),
                "5d_beta_50": (
                    cached_randn((1, 1, 7, 13, 19), dtype=torch.float16),
                    50.0,
                ),
                "5d_zeros": (torch.zeros((1, 1, 1, 1, 1), dtype=torch.float16),),
                "5d_linear_asymptote": (
                    torch.full((2, 3, 4, 5, 6), 25.0, dtype=torch.float16),
                ),
                "5d_negative_saturation": (
                    torch.full((2, 3, 4, 5, 6), -50.0, dtype=torch.float16),
                ),
                "5d_nan": (
                    torch.full((2, 3, 4, 5, 6), float("nan"), dtype=torch.float16),
                ),
                "5d_pos_inf": (
                    torch.full((2, 3, 4, 5, 6), float("inf"), dtype=torch.float16),
                ),
                "5d_neg_inf": (
                    torch.full((2, 3, 4, 5, 6), float("-inf"), dtype=torch.float16),
                ),
                # Below about -4 the runtime primitive drifts and from -7 returns
                # 0, while softplus(x) ~= e^x is still a normal fp16 value. Mamba's
                # dt = softplus(dt + dt_bias) sits in [-12, -4]. The clamp keeps
                # the result above the fp16 normal minimum (e^-9.7).
                "2d_negative": (
                    (
                        cached_randn((256, 128), dtype=torch.float16, scale=2.0) - 6.0
                    ).clamp(-9.5, -2.0),
                    1.0,
                ),
                # The clamp applies before the scaling, so beta * x stays in
                # [-9.5, -2] and the result above the fp16 normal minimum. Widened
                # further, the expected values underflow and all zeros would pass.
                "2d_negative_beta_0p5": (
                    (
                        cached_randn((256, 128), dtype=torch.float16, scale=4.0) - 12.0
                    ).clamp(-19.0, -4.0),
                    0.5,
                ),
            },
        },
        # --- Migrated from test_ops.py ---
        ("test_copy_roundtrip", "test_copy_roundtrip"): {
            "param_sets": {
                # Aligned shapes
                "1d": (cached_randn((256,), dtype=torch.float16),),
                "2d": (cached_randn((256, 128), dtype=torch.float16),),
                "3d": (cached_randn((256, 128, 512), dtype=torch.float16),),
                "4d": (cached_randn((2, 6, 3, 128), dtype=torch.float16),),
                "5d": (cached_randn((4, 8, 3, 64, 256), dtype=torch.float16),),
                "6d": (cached_randn((4, 8, 16, 12, 64, 128), dtype=torch.float16),),
                # Padded (non-stick-aligned last dim)
                "1d_padded": (cached_randn((511,), dtype=torch.float16),),
                "2d_padded": (cached_randn((2, 205), dtype=torch.float16),),
                "3d_padded": (cached_randn((2, 2, 72), dtype=torch.float16),),
                "4d_padded": (cached_randn((2, 2, 2, 120), dtype=torch.float16),),
                # Small tensors requiring stick padding
                "1d_stick": (torch.tensor([1, 2, 3], dtype=torch.float16),),
                "2d_stick": (
                    torch.tensor([[1, -2, 3], [4, 5, 6]], dtype=torch.float16),
                ),
                "3d_stick": (
                    torch.tensor(
                        [[[1, -2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]],
                        dtype=torch.float16,
                    ),
                ),
                "4d_stick": (torch.rand(2, 2, 2, 3, dtype=torch.float16),),
                "5d_stick": (torch.rand(1, 2, 3, 4, 5, dtype=torch.float16),),
                "6d_stick": (torch.rand(1, 3, 5, 2, 4, 62, dtype=torch.float16),),
            },
        },
        ("test_mean_default", "test_mean_default_cpu"): {
            "param_sets": {
                "1d": (cached_randn((512,)),),
                "2d": (cached_randn((32, 64)),),
                "3d": (cached_randn((1, 11, 4096)),),
            },
        },
        ("test_mean", "test_mean_cpu"): {
            "param_sets": {
                "3d_dim0": (
                    0,
                    False,
                    torch.tensor(
                        [
                            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                            [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
                        ],
                        dtype=torch.float16,
                    ),
                ),
                "3d_dim1": (
                    1,
                    False,
                    torch.tensor(
                        [
                            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                            [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
                        ],
                        dtype=torch.float16,
                    ),
                ),
                "3d_dim0_keepdim": (
                    0,
                    True,
                    torch.tensor(
                        [
                            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                            [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
                        ],
                        dtype=torch.float16,
                    ),
                ),
            },
        },
        ("test_zeros", "test_zeros_cpu"): {
            "param_sets": {
                "aligned": ((3, 64),),
                "padded": ((3, 50),),
            },
        },
        ("test_fill_scalar", "test_fill_scalar_cpu"): {
            "param_sets": {
                "1d_eager": (
                    5.0,
                    torch.tensor([1, -2, 3], dtype=torch.float16),
                    "eager",
                ),
                "1d_compiled": (
                    5.0,
                    torch.tensor([1, -2, 3], dtype=torch.float16),
                    "compiled",
                ),
            },
        },
        ("test_addmm_scaled", "test_addmm_scaled_cpu"): {
            "param_sets": {
                "alpha_0_5": (
                    0.5,
                    cached_randn((67, 128), dtype=torch.float16),
                    cached_randn((67, 256), dtype=torch.float16),
                    cached_randn((256, 128), dtype=torch.float16),
                ),
            },
        },
        ("test_addmm_out", "test_addmm_out_cpu"): {
            "param_sets": {
                "basic": (
                    cached_randn((67, 128), dtype=torch.float16),
                    cached_randn((67, 256), dtype=torch.float16),
                    cached_randn((256, 128), dtype=torch.float16),
                ),
            },
        },
        ("test_embedding", "test_embedding_cpu"): {
            "param_sets": {
                "basic": (
                    torch.tensor([[1, 2, 4, 5], [4, 3, 2, 9]], dtype=torch.int64),
                    torch.rand(10, 3, dtype=torch.float16),
                    None,
                ),
                "padding_idx": (
                    torch.tensor([[1, 2, 4, 5], [4, 3, 2, 9]], dtype=torch.int64),
                    torch.rand(10, 3, dtype=torch.float16),
                    0,
                ),
            },
        },
        ("test_isin", "test_isin_cpu"): {
            "param_sets": {
                "tensor_tensor": (
                    torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64),
                    torch.tensor([2, 4], dtype=torch.int64),
                ),
            },
        },
        ("test_isin_out", "test_isin_out_cpu"): {
            "param_sets": {
                "tensor_tensor": (
                    torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64),
                    torch.tensor([2, 4], dtype=torch.int64),
                ),
            },
        },
        ("test_scalar_cpu", "test_scalar_cpu"): {
            "ops_dict": {
                "add": torch.add,
                "sub": torch.sub,
                "mul": torch.mul,
                "div": torch.div,
                "true_divide": torch.true_divide,
                "combined": lambda scalar, x: (
                    a := torch.add(x, scalar),
                    b := torch.add(scalar, a),
                    c := torch.add(b, scalar),
                    d := torch.sub(c, scalar),
                    e := torch.mul(5, d),
                    out := torch.add(e, e),
                    out,
                ),
            },
            "param_sets": {
                "1d": (cached_randn((1024,), dtype=torch.float16), 3.0),
                "1d_fp32": (cached_randn((1024,), dtype=torch.float32), 3.0),
                "1d_int64": (torch.randint(-100, 100, (1024,), dtype=torch.int64), 3),
                "2d": (cached_randn((512, 1024), dtype=torch.float16), 1.0),
                "2d_fp32": (cached_randn((512, 1024), dtype=torch.float32), 1.0),
                "2d_int64": (
                    torch.randint(-100, 100, (512, 1024), dtype=torch.int64),
                    1,
                ),
                "3d": (cached_randn((8, 64, 1024), dtype=torch.float16), 1.5),
                "4d": (cached_randn((2, 4, 64, 1024), dtype=torch.float16), 2.4),
                "5d": (cached_randn((2, 3, 4, 8, 8), dtype=torch.float16), 2.4),
                "5d_zeros": (torch.zeros((2, 3, 4, 8, 8), dtype=torch.float16), 0.0),
                "5d_negative": (
                    -torch.ones((2, 3, 4, 8, 8), dtype=torch.float16),
                    -0.5,
                ),
                "3d_fp32": (cached_randn((8, 64, 1024), dtype=torch.float32), 1.5),
                "4d_fp32": (cached_randn((2, 4, 64, 1024), dtype=torch.float32), 2.4),
            },
            "expect_fail": {
                "true_divide_5d_zeros": "torch.div returns wrong value when divided by 0 on spyre(#1867)",
                "div_5d_zeros": "torch.div returns wrong value when divided by 0 on spyre(#1867)",
            },
        },
        ("test_linear", "test_linear_fn"): {
            "param_sets": {
                "2d_no_bias": (
                    cached_randn((67, 256)),
                    cached_xavier((128, 256)),
                    None,
                ),
                "2d_bias": (
                    cached_randn((67, 256)),
                    cached_xavier((128, 256)),
                    cached_randn((128,)),
                ),
                "3d_no_bias": (
                    cached_randn((3, 17, 256)),
                    cached_xavier((128, 256)),
                    None,
                ),
                "3d_bias": (
                    cached_randn((3, 17, 256)),
                    cached_xavier((128, 256)),
                    cached_randn((128,)),
                ),
                # down_proj-shaped cases : large reduction dim
                # (32768) is numerically unstable with plain randn weights.
                "down_proj_prefill_12800": (
                    cached_randn((1, 11, 32768)),
                    cached_xavier((12800, 32768)),
                    cached_randn((12800,)),
                ),
                "down_proj_prefill_4096": (
                    cached_randn((1, 11, 32768)),
                    cached_xavier((4096, 32768)),
                    cached_randn((4096,)),
                ),
                "down_proj_decode_12800": (
                    cached_randn((1, 1, 32768)),
                    cached_xavier((12800, 32768)),
                    cached_randn((12800,)),
                ),
                "down_proj_decode_4096": (
                    cached_randn((1, 1, 32768)),
                    cached_xavier((4096, 32768)),
                    cached_randn((4096,)),
                ),
            }
        },
        ("test_tril_bool", "test_tril_bool_cpu"): {
            "ops_dict": {
                "tril": lambda b: b.tril(),
                "triu1": lambda b: b.triu(1),
            },
            "param_sets": {
                # A bool from the host or from a float16 compare is stored in the
                # float16 format, which the mask is built in.
                "host_64": ("host", 64),
                "host_unaligned": ("host", 70),
                "host_multi_block": ("host", 1100),
                "f16cmp_64": ("f16cmp", 64),
                "f16cmp_unaligned": ("f16cmp", 70),
                # A bool from a float32 or integer compare is stored in the float32
                # format, which the decomposition cannot see: it converts to a
                # staggered float16 that meets the standard mask in the select.
                "f32cmp_64": ("f32cmp", 64),
                "i32cmp_64": ("i32cmp", 64),
                "f32cmp_unaligned": ("f32cmp", 70),
                "i32cmp_unaligned": ("i32cmp", 70),
                "f32cmp_multi_block": ("f32cmp", 1100),
            },
        },
        ("test_tril", "test_tril_cpu"): {
            "param_sets": {
                "2d": (cached_randn((64, 64)),),
                "3d": (cached_randn((32, 64, 64)),),
                # Past one stick, and past one mask block: 2048 needs the mask
                # tiled from block-local coordinates, since a 2048-valued
                # coordinate is not representable in DLFloat16.
                "2d_128": (cached_randn((128, 128)),),
                "2d_1024": (cached_randn((1024, 1024)),),
                "2d_2048": (cached_randn((2048, 2048)),),
                "2d_nonsquare": (cached_randn((2048, 1024)),),
                # A partial trailing block, 1152 = 1024 + 128.
                "2d_partial_block": (cached_randn((1152, 1152)),),
                # A trailing extent that is not a whole number of sticks, served
                # by rounding the stick dim up and slicing the mask back.
                "2d_unaligned": (cached_randn((1000, 1032)),),
                # float32 builds the mask from the same cached ramp and
                # comparison as float16, so both widths are served at any extent. Natively
                # float32 on both operands, since an in-graph upcast is
                # staggered and would compare an Element Arrangement rather
                # than the mask.
                "2d_fp32": (cached_randn((64, 64), dtype=torch.float32),),
                "2d_fp32_unaligned": (cached_randn((100, 100), dtype=torch.float32),),
                # More rows than the cached row coordinate holds (2**13), so it is
                # assembled on device.
                "2d_fp32_past_row_bound": (
                    cached_randn((2**13 + 128, 64), dtype=torch.float32),
                ),
                # bfloat16 holds integers exactly only to 256, which bounds a
                # block's coordinates, not the values the mask keeps.
                "2d_bf16": (cached_randn((64, 64), dtype=torch.bfloat16),),
                "2d_bf16_unaligned": (cached_randn((100, 100), dtype=torch.bfloat16),),
                "2d_bf16_multi_block": (
                    cached_randn((512, 512), dtype=torch.bfloat16),
                ),
                # The integer types at their default payload;
                # test_tril_int_exact checks values past 2**24 bit for bit.
                "2d_int64": (cached_randint((64, 64)),),
                "2d_int64_unaligned": (cached_randint((100, 100)),),
                "2d_int32": (cached_randint((64, 64), dtype=torch.int32),),
                "2d_int32_unaligned": (cached_randint((100, 100), dtype=torch.int32),),
            }
        },
        ("test_triu", "test_triu_cpu"): {
            "param_sets": {
                "2d_diag0": (cached_randn((64, 64)), 0),
                "2d_diag1": (cached_randn((64, 64)), 1),
                "2d_diag_neg1": (cached_randn((64, 64)), -1),
                "2d_unaligned": (cached_randn((65, 70)), 0),
                "3d_diag0": (cached_randn((32, 64, 64)), 0),
                "3d_diag1": (cached_randn((32, 64, 64)), 1),
                "4d_diag0": (cached_randn((2, 4, 64, 64)), 0),
                "4d_diag1": (cached_randn((2, 4, 64, 64)), 1),
                "4d_unaligned": (cached_randn((2, 4, 65, 70)), 1),
                "nonfinite": (
                    torch.full((64, 64), float("-inf"), dtype=torch.float16),
                    1,
                ),
                "nonfinite_positive": (
                    torch.full((64, 64), float("inf"), dtype=torch.float16),
                    1,
                ),
                "2d_2048": (
                    cached_randn((2048, 2048)),
                    0,
                ),
                "2d_partial_block": (
                    cached_randn((1152, 1152)),
                    0,
                ),
                # A trailing extent that is not a whole number of sticks, served
                # by rounding the stick dim up and slicing the mask back.
                "2d_unaligned_multiblock": (
                    cached_randn((1000, 1032)),
                    0,
                ),
                # A non-zero diagonal shifts the band off the block
                # diagonal, so past one block it straddles a block column and
                # every block carries its own local diagonal.
                "2d_1024_diagonal": (
                    cached_randn((1024, 1024)),
                    5,
                ),
                "2d_2048_diagonal": (
                    cached_randn((2048, 2048)),
                    5,
                ),
                # float32 with a shifted band, so the ``sub`` on the column ramp
                # runs at the wider element type too.
                "2d_fp32_diagonal": (
                    cached_randn((128, 128), dtype=torch.float32),
                    3,
                ),
                # A shifted band runs the column ramp's ``sub`` at both types.
                "2d_bf16_diagonal": (
                    cached_randn((128, 128), dtype=torch.bfloat16),
                    3,
                ),
                "2d_bf16_multi_block_diagonal": (
                    cached_randn((512, 512), dtype=torch.bfloat16),
                    -3,
                ),
                "2d_int64_diagonal": (
                    cached_randint((128, 128)),
                    3,
                ),
                "2d_int64_unaligned_diagonal": (
                    cached_randint((100, 100)),
                    -3,
                ),
                "2d_int32_diagonal": (
                    cached_randint((128, 128), dtype=torch.int32),
                    3,
                ),
            }
        },
        ("test_eye", "test_eye_cpu"): {
            "param_sets": {
                # eye is the same row/column index mask, keeping col == row, so the
                # served extents follow tril's, with 2048 needing the mask tiled
                # from block-local coordinates.
                "64": (64,),
                "1024": (1024,),
                "2048": (2048,),
                "nonsquare": (2048, 1024),
                "nonsquare_wide": (1024, 2048),
                # A partial trailing block, 1152 = 1024 + 128.
                "partial_block": (1152,),
                # Extents that are not a whole number of sticks, served by
                # rounding the stick dim up and slicing the mask back.
                "non_stick": (100,),
                "non_stick_nonsquare": (1000, 1032),
                # A trailing dtype selects the other served element types.
                "bf16": (64, torch.bfloat16),
                "bf16_non_stick": (100, torch.bfloat16),
                "bf16_multi_block": (512, torch.bfloat16),
                "int64": (64, torch.int64),
                "int64_non_stick": (100, torch.int64),
                "int32": (64, torch.int32),
                "int32_non_stick": (100, torch.int32),
                "fp32": (64, torch.float32),
                # bool builds its mask in float16, the format it takes on device.
                "bool": (64, torch.bool),
                "bool_non_stick": (100, torch.bool),
            }
        },
        ("test_tril_nonfinite", "test_tril_nonfinite_cpu"): {
            "param_sets": {
                f"{op}_{name}": (op, dtype)
                for op in ("tril", "triu")
                for name, dtype in (
                    ("fp16", torch.float16),
                    ("bf16", torch.bfloat16),
                    ("fp32", torch.float32),
                )
            }
        },
        ("test_tril_int_exact", "test_tril_int_exact_cpu"): {
            "param_sets": {
                f"{op}_{name}_{dtype_name}": (op, shape, diagonal, dtype)
                for op in ("tril", "triu")
                for name, shape, diagonal in (
                    ("2d", (128, 128), 0),
                    ("unaligned_diagonal", (100, 100), -3),
                    ("3d_diagonal", (2, 64, 64), 5),
                )
                for dtype_name, dtype in (
                    ("int32", torch.int32),
                    ("int64", torch.int64),
                )
            }
        },
        ("test_tril_triu_out", "test_tril_triu_out_cpu"): {
            "param_sets": {
                f"{op}_{dtype_name}{'_alias' if alias else ''}": (op, dtype, alias)
                for op in ("tril", "triu")
                for dtype_name, dtype in (
                    ("fp16", torch.float16),
                    ("fp32", torch.float32),
                    ("int32", torch.int32),
                )
                for alias in (False, True)
            }
        },
        ("test_arange_out", "test_arange_out_cpu"): {
            "param_sets": {
                "end_fp16": ((100,), torch.float16),
                "start_step_fp32": ((3, 203, 2), torch.float32),
                "end_int32": ((100,), torch.int32),
                "start_int64": ((-50, 50), torch.int64),
            }
        },
        ("test_arange_reduce_unaligned", "test_arange_reduce_unaligned_cpu"): {
            "param_sets": {
                # 100 is not a whole number of sticks, so the cached ramp's slice
                # holds more ramp values in its padding lanes.
                "sum_fp32": ("sum", torch.float32),
                "max_fp32": ("max", torch.float32),
                "min_fp32": ("min", torch.float32),
                "cumsum_fp32": ("cumsum", torch.float32),
                "scaled_sum_fp32": ("scaled_sum", torch.float32),
                "max_fp16": ("max", torch.float16),
                "min_fp16": ("min", torch.float16),
            }
        },
        ("test_triu_int", "test_triu_int_cpu"): {
            "param_sets": {
                "int32_2d": (torch.randint(0, 100, (64, 64), dtype=torch.int32), 1),
            }
        },
        ("test_item", "test_item_cpu"): {
            "param_sets": {
                "float16": (torch.tensor([3.14], dtype=torch.float16),),
                "float32": (torch.tensor([2.71828], dtype=torch.float32),),
                "scalar_float": (torch.tensor(3.14, dtype=torch.float32),),
                "int64": (torch.tensor([5], dtype=torch.int64),),
                "from_computation": (
                    torch.tensor([2.0], dtype=torch.float16),
                    torch.tensor([3.0], dtype=torch.float16),
                ),
            },
        },
        ("test_is_nonzero", "test_is_nonzero_cpu"): {
            "param_sets": {
                "float16_true": (torch.tensor([3.14], dtype=torch.float16),),
                "float16_false": (torch.tensor([0.0], dtype=torch.float16),),
                "float32_true": (torch.tensor([2.71828], dtype=torch.float32),),
                "float32_false": (torch.tensor([0.0], dtype=torch.float32),),
                "negative_true": (torch.tensor([-1.0], dtype=torch.float32),),
                "bf16_true": (torch.tensor([3.14], dtype=torch.bfloat16),),
                "bf16_false": (torch.tensor([0.0], dtype=torch.bfloat16),),
                "bool_true": (torch.tensor([True]),),
                "bool_false": (torch.tensor([False]),),
                "from_computation_true": (
                    torch.tensor([2.0], dtype=torch.float16),
                    torch.tensor([3.0], dtype=torch.float16),
                ),
                "int_true": (torch.tensor([1], dtype=torch.int64),),
                "int_false": (torch.tensor([0], dtype=torch.int64),),
            },
        },
        ("test_sdpa", "test_sdpa_cpu"): {
            "param_sets": {
                "mha_prefill": (
                    cached_randn(
                        (2, 256, 32, 128), differentiation=1, dtype=torch.float16
                    ).transpose(1, 2),
                    cached_randn(
                        (2, 256, 32, 128), differentiation=2, dtype=torch.float16
                    ).transpose(1, 2),
                    cached_randn(
                        (2, 256, 32, 128), differentiation=3, dtype=torch.float16
                    ).transpose(1, 2),
                    None,
                    False,
                    False,
                ),
                "mha_prefill_causal": (
                    cached_randn(
                        (2, 256, 32, 128), differentiation=1, dtype=torch.float16
                    ).transpose(1, 2),
                    cached_randn(
                        (2, 256, 32, 128), differentiation=2, dtype=torch.float16
                    ).transpose(1, 2),
                    cached_randn(
                        (2, 256, 32, 128), differentiation=3, dtype=torch.float16
                    ).transpose(1, 2),
                    None,
                    True,
                    False,
                ),
                "mha_prefill_mask": (
                    cached_randn(
                        (2, 256, 32, 128), differentiation=1, dtype=torch.float16
                    ).transpose(1, 2),
                    cached_randn(
                        (2, 256, 32, 128), differentiation=2, dtype=torch.float16
                    ).transpose(1, 2),
                    cached_randn(
                        (2, 256, 32, 128), differentiation=3, dtype=torch.float16
                    ).transpose(1, 2),
                    torch.triu(
                        torch.ones((256, 256), dtype=torch.float16) * -float("inf"),
                        diagonal=1,
                    ),
                    False,
                    False,
                ),
                "gqa_prefill": (
                    cached_randn(
                        (2, 256, 32, 128), differentiation=1, dtype=torch.float16
                    ).transpose(1, 2),
                    cached_randn(
                        (2, 256, 8, 128), differentiation=2, dtype=torch.float16
                    ).transpose(1, 2),
                    cached_randn(
                        (2, 256, 8, 128), differentiation=3, dtype=torch.float16
                    ).transpose(1, 2),
                    None,
                    False,
                    True,
                ),
                "gqa_prefill_causal": (
                    cached_randn(
                        (2, 256, 32, 128), differentiation=1, dtype=torch.float16
                    ).transpose(1, 2),
                    cached_randn(
                        (2, 256, 8, 128), differentiation=2, dtype=torch.float16
                    ).transpose(1, 2),
                    cached_randn(
                        (2, 256, 8, 128), differentiation=3, dtype=torch.float16
                    ).transpose(1, 2),
                    None,
                    True,
                    True,
                ),
                "mha_decode": (
                    cached_randn(
                        (2, 1, 32, 128), differentiation=1, dtype=torch.float16
                    ).transpose(1, 2),
                    cached_randn(
                        (2, 257, 32, 128), differentiation=2, dtype=torch.float16
                    ).transpose(1, 2),
                    cached_randn(
                        (2, 257, 32, 128), differentiation=3, dtype=torch.float16
                    ).transpose(1, 2),
                    None,
                    False,
                    False,
                ),
                "gqa_decode": (
                    cached_randn(
                        (2, 1, 32, 128), differentiation=1, dtype=torch.float16
                    ).transpose(1, 2),
                    cached_randn(
                        (2, 257, 8, 128), differentiation=2, dtype=torch.float16
                    ).transpose(1, 2),
                    cached_randn(
                        (2, 257, 8, 128), differentiation=3, dtype=torch.float16
                    ).transpose(1, 2),
                    None,
                    False,
                    True,
                ),
            },
        },
        ("test_split", "test_split_cpu"): {
            "ops_dict": {
                "exp": (
                    lambda dim, index, x: (
                        torch.exp(torch.split(x, x.size()[dim] // 3, dim=dim)[index]),
                    )
                ),
                "add": (
                    lambda dim, index, x: (
                        y := torch.split(x, x.size()[dim] // 3, dim=dim),
                        index2 := (index + 1) % 3,
                        torch.add(y[index], y[index2]),
                    )[-1]
                ),
                "sum": (
                    lambda dim, index, x: (
                        torch.sum(
                            torch.split(x, x.size()[dim] // 3, dim=dim)[index],
                            dim=dim,
                            keepdim=True,
                        ),
                    )
                ),
                "amax": (
                    lambda dim, index, x: (
                        torch.amax(
                            torch.split(x, x.size()[dim] // 3, dim=dim)[index],
                            dim=dim,
                            keepdim=False,
                        ),
                    )
                ),
                "copy_": (
                    lambda dim, index, x: (
                        y := torch.split(x, x.size()[dim] // 3, dim=dim)[index],
                        y.copy_(torch.ones_like(y))._base,
                    )[-1]
                ),
                "chunk": (lambda dim, index, x: x.chunk(3, dim=dim)[index].clone()),
            },
            "param_sets": {
                "1d0s0": (0, 0, cached_randn((384,), dtype=torch.float16)),
                "1d0s1": (0, 1, cached_randn((384,), dtype=torch.float16)),
                "1d0s2": (0, 2, cached_randn((384,), dtype=torch.float16)),
                "2d0s0": (0, 0, cached_randn((9, 384), dtype=torch.float16)),
                "2d0s1": (0, 1, cached_randn((9, 384), dtype=torch.float16)),
                "2d0s2": (0, 2, cached_randn((9, 384), dtype=torch.float16)),
                "2d1s0": (1, 0, cached_randn((9, 384), dtype=torch.float16)),
                "2d1s1": (1, 1, cached_randn((9, 384), dtype=torch.float16)),
                "2d1s2": (1, 2, cached_randn((9, 384), dtype=torch.float16)),
                "3d0s0": (0, 0, cached_randn((9, 15, 384), dtype=torch.float16)),
                "3d0s1": (0, 1, cached_randn((9, 15, 384), dtype=torch.float16)),
                "3d0s2": (0, 2, cached_randn((9, 15, 384), dtype=torch.float16)),
                "3d1s0": (1, 0, cached_randn((9, 15, 384), dtype=torch.float16)),
                "3d1s1": (1, 1, cached_randn((9, 15, 384), dtype=torch.float16)),
                "3d1s2": (1, 2, cached_randn((9, 15, 384), dtype=torch.float16)),
                "3d2s0": (2, 0, cached_randn((9, 15, 384), dtype=torch.float16)),
                "3d2s1": (2, 1, cached_randn((9, 15, 384), dtype=torch.float16)),
                "3d2s2": (2, 2, cached_randn((9, 15, 384), dtype=torch.float16)),
            },
        },
        ("test_slice", "test_slice_cpu"): {
            "ops_dict": {
                "exp": lambda dim, x: torch.exp(x),
                "add": lambda dim, x: torch.add(x.clone(), x),
                "sum": lambda dim, x: torch.sum(x, dim=dim, keepdim=True),
                "amax": lambda dim, x: torch.amax(x, dim=dim, keepdim=False),
                "copy_": lambda dim, x: x.copy_(torch.ones_like(x))._base,
            },
            "param_sets": {
                "1d0s0": (0, 0, 64, cached_randn((192,))),
                "1d0s1": (0, 64, 128, cached_randn((192,))),
                "1d0s2": (0, 128, 192, cached_randn((192,))),
                "2d0s0": (0, 0, 1, cached_randn((3, 192))),
                "2d0s1": (0, 1, 2, cached_randn((3, 192))),
                "2d0s2": (0, 2, 3, cached_randn((3, 192))),
                "2d1s0": (1, 0, 64, cached_randn((3, 192))),
                "2d1s1": (1, 64, 128, cached_randn((3, 192))),
                "2d1s2": (1, 128, 192, cached_randn((3, 192))),
                "3d0s0": (0, 0, 1, cached_randn((3, 5, 192))),
                "3d0s1": (0, 1, 2, cached_randn((3, 5, 192))),
                "3d0s2": (0, 2, 3, cached_randn((3, 5, 192))),
                "3d1s0": (1, 0, 1, cached_randn((5, 3, 192))),
                "3d1s1": (1, 1, 2, cached_randn((5, 3, 192))),
                "3d1s2": (1, 2, 3, cached_randn((5, 3, 192))),
                "3d2s0": (2, 0, 64, cached_randn((3, 3, 192))),
                "3d2s1": (2, 64, 128, cached_randn((3, 3, 192))),
                "3d2s2": (2, 128, 192, cached_randn((3, 3, 192))),
            },
        },
        ("test_slice_stick", "test_slice_cpu"): {
            "ops_dict": {
                "clone": lambda _, x: torch.clone(x),
                "exp": lambda _, x: torch.exp(x),
                "add1": lambda _, x: torch.add(x.clone(), x),
                "add2": lambda _, x: torch.add(x, x),
                "to_dtype": lambda _, x: x.to(dtype=torch.bool),
                "double_read": lambda _, x: (
                    (x + 1) + torch.amax(x, dim=-1, keepdim=True)
                ),
            },
            "param_sets": {
                "2d64": (1, 32, 96, cached_randn((128, 256))),
                "2d128": (1, 32, 160, cached_randn((128, 256))),
                "3d64_0": (2, 32, 96, cached_randn((128, 3, 256))),
                "3d64_1": (2, 32, 96, cached_randn((2, 192, 256))),
                "3d64_01": (2, 32, 96, cached_randn((128, 192, 256))),
                "3d128_0": (2, 32, 160, cached_randn((128, 3, 256))),
                "3d128_1": (2, 32, 160, cached_randn((2, 192, 256))),
                "3d128_01": (2, 32, 160, cached_randn((128, 192, 256))),
            },
        },
        ("test_slice_stick_reduce_dim0", "test_slice_cpu"): {
            "ops_dict": {
                "sum": lambda _, x: torch.sum(x, dim=0, keepdim=True),
                "amax": lambda _, x: torch.amax(x, dim=0, keepdim=False),
            },
            "param_sets": {
                "2d64": (1, 32, 96, cached_randn((128, 256))),
                "2d128": (1, 32, 160, cached_randn((128, 256))),
                "3d64_0": (2, 32, 96, cached_randn((128, 3, 256))),
                "3d64_1": (2, 32, 96, cached_randn((2, 192, 256))),
                "3d64_01": (2, 32, 96, cached_randn((128, 192, 256))),
                "3d128_0": (2, 32, 160, cached_randn((128, 3, 256))),
                "3d128_1": (2, 32, 160, cached_randn((2, 192, 256))),
                "3d128_01": (2, 32, 160, cached_randn((128, 192, 256))),
            },
        },
        ("test_slice_stick_reduce_dim1", "test_slice_cpu"): {
            "ops_dict": {
                "sum": lambda _, x: torch.sum(x, dim=1, keepdim=True),
                "amax": lambda _, x: torch.amax(x, dim=1, keepdim=False),
            },
            "param_sets": {
                "2d64": (1, 32, 96, cached_randn((128, 256))),
                "2d128": (1, 32, 160, cached_randn((128, 256))),
                "3d64_0": (2, 32, 96, cached_randn((128, 3, 256))),
                "3d64_1": (2, 32, 96, cached_randn((2, 192, 256))),
                "3d64_01": (2, 32, 96, cached_randn((128, 192, 256))),
                "3d128_0": (2, 32, 160, cached_randn((128, 3, 256))),
                "3d128_1": (2, 32, 160, cached_randn((2, 192, 256))),
                "3d128_01": (2, 32, 160, cached_randn((128, 192, 256))),
            },
            # PT 2.12: the fp16 sum-reduction over the sliced (128, 192, 256)
            # input drifts a single element (1/16384) by ~0.11 (>0.1 tol). The
            # reduction path is byte-identical to main; PT 2.12 shifted the CPU
            # reference numerics enough to push an already-marginal fp16
            # accumulation over the line. Same class as the cases xfailed in
            # commit 3a2d482. amax on the same shape passes, so target sum only.
            "expect_fail": {
                "sum_3d128_01": "one element of 16384 drifts by 0.11 against the "
                "0.1 tolerance since PT 2.12 changed the CPU reference numerics"
            },
        },
        ("test_slice_stick_reduce_dim2", "test_slice_cpu"): {
            "ops_dict": {
                "sum": lambda _, x: torch.sum(x, dim=2, keepdim=True),
                "amax": lambda _, x: torch.amax(x, dim=2, keepdim=False),
            },
            "param_sets": {
                "3d64_0": (2, 32, 96, cached_randn((128, 3, 256))),
                "3d64_1": (2, 32, 96, cached_randn((2, 192, 256))),
                "3d64_01": (2, 32, 96, cached_randn((128, 192, 256))),
                "3d128_0": (2, 32, 160, cached_randn((128, 3, 256))),
                "3d128_1": (2, 32, 160, cached_randn((2, 192, 256))),
                "3d128_01": (2, 32, 160, cached_randn((128, 192, 256))),
            },
        },
        ("test_slice_stick_mutation", "test_slice_cpu"): {
            "ops_dict": {
                "input": lambda _, x, y: x.copy_(y)._base,
                "square": lambda _, x, y: x.copy_(y.square())._base,
                "ones": lambda _, x, _y: x.copy_(torch.ones_like(x))._base,
                "arange": lambda _, x, _y: (
                    x.copy_(
                        torch.arange(
                            x.shape[-1], dtype=x.dtype, device=x.device
                        ).repeat(*x.shape[:-1], 1)
                    )._base
                ),
                "double_read": lambda _, x, y: (
                    z := x.copy_(y)._base,
                    (z + 1) + torch.amax(z, dim=-1, keepdim=True),
                )[-1],
            },
            "param_sets": {
                "2d64": (1, 32, 96, cached_randn((128, 256)), cached_randn((128, 64))),
                # Offset sub-stick write: cols 32:64 land inside the first of
                # the four 64-wide sticks spanning this 256-wide dim. start != 0,
                # so relocation onto the dim-0 stick candidate handles it without
                # needing stick-tail preserve.
                "2d_substick_off32": (
                    1,
                    32,
                    64,
                    cached_randn((128, 256)),
                    cached_randn((128, 32)),
                ),
                "2d128": (
                    1,
                    1,
                    129,
                    cached_randn((128, 256)),
                    cached_randn((128, 128)),
                ),
                "3d64_0": (
                    2,
                    32,
                    96,
                    cached_randn((128, 3, 256)),
                    cached_randn((128, 3, 64)),
                ),
                "3d64_1": (
                    2,
                    32,
                    96,
                    cached_randn((2, 192, 256)),
                    cached_randn((2, 192, 64)),
                ),
                "3d64_01": (
                    2,
                    32,
                    96,
                    cached_randn((128, 192, 256)),
                    cached_randn((128, 192, 64)),
                ),
                "3d128_0": (
                    2,
                    1,
                    129,
                    cached_randn((128, 3, 256)),
                    cached_randn((128, 3, 128)),
                ),
                "3d128_1": (
                    2,
                    1,
                    129,
                    cached_randn((2, 192, 256)),
                    cached_randn((2, 192, 128)),
                ),
                "3d128_01": (
                    2,
                    1,
                    129,
                    cached_randn((128, 192, 256)),
                    cached_randn((128, 192, 128)),
                ),
            },
        },
        (
            "test_slice_stick_mutation_layout_update",
            "test_slice_stick_mutation_layout_update_cpu",
        ): {
            "param_sets": {
                "2d64": (1, 32, 96, cached_randn((128, 256)), cached_randn((128, 64))),
                "2d128": (
                    1,
                    1,
                    129,
                    cached_randn((128, 256)),
                    cached_randn((128, 128)),
                ),
                "3d64_2": (
                    2,
                    32,
                    96,
                    cached_randn((128, 192, 256)),
                    cached_randn((128, 192, 64)),
                ),
                "3d128_2": (
                    2,
                    1,
                    129,
                    cached_randn((128, 192, 256)),
                    cached_randn((128, 192, 128)),
                ),
            },
        },
        ("test_slice_synthetic_dims", "test_slice_synthetic_dims_cpu"): {
            "param_sets": {
                "5d": (cached_randn((2, 3, 4, 5, 192), dtype=torch.float16),),
            },
        },
        ("test_slice_scatter", "test_slice_scatter_cpu"): {
            "ops_dict": {
                # Functional slice_scatter into an INTERNAL base (x + 1.0).
                "internal": lambda dim, start, end, x, src: torch.slice_scatter(
                    x + 1.0, src, dim, start, end
                ),
                # Functional slice_scatter with the GRAPH INPUT as the base
                # (the mutation is copied back into the placeholder).
                "graph_input": lambda dim, start, end, x, src: torch.slice_scatter(
                    x, src, dim, start, end
                ),
                # ``copy_`` into a slice view.
                "view_copy": lambda dim, start, end, x, src: (
                    base := x + 1.0,
                    base.narrow(dim, start, end - start).copy_(src),
                    base,
                )[-1],
            },
            "param_sets": {
                # Non-stick (non-last) dim: full sticks, no stick offset.
                "nonstick_3d": (
                    1,
                    1,
                    3,
                    cached_randn((8, 4, 64)),
                    cached_randn((8, 2, 64)),
                ),
                "nonstick_4d": (
                    2,
                    1,
                    3,
                    cached_randn((2, 8, 4, 64)),
                    cached_randn((2, 8, 2, 64)),
                ),
                # Stick (last) dim aligned to a full stick (64).
                "stick_1d": (
                    0,
                    0,
                    64,
                    cached_randn((128,)),
                    cached_randn((64,)),
                ),
                "stick_2d": (
                    1,
                    0,
                    64,
                    cached_randn((8, 128)),
                    cached_randn((8, 64)),
                ),
                "stick_3d": (
                    2,
                    0,
                    64,
                    cached_randn((2, 8, 128)),
                    cached_randn((2, 8, 64)),
                ),
                "stick_4d": (
                    3,
                    0,
                    64,
                    cached_randn((2, 8, 4, 128)),
                    cached_randn((2, 8, 4, 64)),
                ),
                # Stick (last) dim, offset by a full stick (cols 64:128).
                "stick_off_1d": (
                    0,
                    64,
                    128,
                    cached_randn((128,)),
                    cached_randn((64,)),
                ),
                "stick_off_2d": (
                    1,
                    64,
                    128,
                    cached_randn((8, 128)),
                    cached_randn((8, 64)),
                ),
                "stick_off_4d": (
                    3,
                    64,
                    128,
                    cached_randn((2, 8, 4, 128)),
                    cached_randn((2, 8, 4, 64)),
                ),
                # Offset sub-stick write on the stick (last) dim: cols 32:64 are
                # the upper half of this dim's single 64-wide stick. The write is
                # offset (start != 0), so relocation moves it off the stick dim.
                # (The offset-free sub-stick start=0 case additionally needs
                # stick-tail preserve and is out of scope.)
                "substick_off32_3d": (
                    2,
                    32,
                    64,
                    cached_randn((3, 8, 64)),
                    cached_randn((3, 8, 32)),
                ),
            },
        },
        # ``out=`` writes. Torch Inductor only supports a CONTIGUOUS ``out=``
        # tensor, which for a slice means slicing the outermost dim (dim 0).
        ("test_slice_scatter_out", "test_slice_scatter_cpu"): {
            "ops_dict": {
                # ``out=`` write into a slice view, e.g.
                # torch.add(a, b, out=base[...]).
                "out_arg": lambda dim, start, end, x, src: (
                    base := x + 1.0,
                    torch.add(src, src, out=base.narrow(dim, start, end - start)),
                    base,
                )[-1],
            },
            "param_sets": {
                # dim 0 aligned (start 0), across 1d/2d/3d/4d.
                "dim0_1d": (
                    0,
                    0,
                    64,
                    cached_randn((128,)),
                    cached_randn((64,)),
                ),
                "dim0_2d": (
                    0,
                    0,
                    4,
                    cached_randn((8, 128)),
                    cached_randn((4, 128)),
                ),
                "dim0_3d": (
                    0,
                    0,
                    2,
                    cached_randn((4, 8, 64)),
                    cached_randn((2, 8, 64)),
                ),
                "dim0_4d": (
                    0,
                    0,
                    2,
                    cached_randn((4, 8, 2, 64)),
                    cached_randn((2, 8, 2, 64)),
                ),
                # dim 0 offset (start != 0) -- contiguous, nonzero storage
                # offset, across 1d/2d/3d/4d.
                "dim0_off_1d": (
                    0,
                    64,
                    128,
                    cached_randn((128,)),
                    cached_randn((64,)),
                ),
                "dim0_off_2d": (
                    0,
                    4,
                    8,
                    cached_randn((8, 128)),
                    cached_randn((4, 128)),
                ),
                "dim0_off_3d": (
                    0,
                    2,
                    4,
                    cached_randn((4, 8, 64)),
                    cached_randn((2, 8, 64)),
                ),
                "dim0_off_4d": (
                    0,
                    2,
                    4,
                    cached_randn((4, 8, 2, 64)),
                    cached_randn((2, 8, 2, 64)),
                ),
            },
        },
        ("test_rope_fms", "test_rope_cpu"): {
            "param_sets": {
                "prefill_bs1": (
                    cached_randn((1, 256, 4096), dtype=torch.float16),
                    cached_randn((1, 256, 2, 2, 64), dtype=torch.float16),
                ),
                "prefill": (
                    cached_randn((2, 256, 4096), dtype=torch.float16),
                    cached_randn((1, 256, 2, 2, 64), dtype=torch.float16),
                ),
                "decode_bs1": (
                    cached_randn((1, 1, 4096), dtype=torch.float16),
                    cached_randn((1, 1, 2, 2, 64), dtype=torch.float16),
                ),
                "decode": (
                    cached_randn((2, 1, 4096), dtype=torch.float16),
                    cached_randn((1, 1, 2, 2, 64), dtype=torch.float16),
                ),
            },
        },
        ("test_qkv_attn_paths_fms", "test_attn_qkv_paths"): {
            "param_sets": {
                "prefill_mha": (
                    cached_randn(
                        (1, 256, 32, 2, 1, 64), differentiation=1, dtype=torch.bfloat16
                    ),
                    cached_randn(
                        (1, 256, 32, 2, 1, 64), differentiation=2, dtype=torch.bfloat16
                    ),
                    cached_randn((1, 256, 4096), dtype=torch.bfloat16),
                ),
                "prefill_gqa": (
                    cached_randn((1, 256, 32, 2, 1, 64), dtype=torch.bfloat16),
                    cached_randn((1, 256, 8, 2, 1, 64), dtype=torch.bfloat16),
                    cached_randn((1, 256, 1024), dtype=torch.bfloat16),
                ),
                "fms_decode_mha": (
                    cached_randn((1, 64, 32, 2, 1, 64), dtype=torch.bfloat16),
                    cached_randn((1, 320, 32, 2, 1, 64), dtype=torch.bfloat16),
                    cached_randn((1, 320, 4096), dtype=torch.bfloat16),
                ),
                "fms_decode_gqa": (
                    cached_randn((1, 64, 32, 2, 1, 64), dtype=torch.bfloat16),
                    cached_randn((1, 320, 8, 2, 1, 64), dtype=torch.bfloat16),
                    cached_randn((1, 320, 1024), dtype=torch.bfloat16),
                ),
                "decode_mha": (
                    cached_randn((1, 1, 32, 2, 1, 64), dtype=torch.bfloat16),
                    cached_randn((1, 257, 32, 2, 1, 64), dtype=torch.bfloat16),
                    cached_randn((1, 257, 4096), dtype=torch.bfloat16),
                ),
                "decode_gqa": (
                    cached_randn((1, 1, 32, 2, 1, 64), dtype=torch.bfloat16),
                    cached_randn((1, 257, 8, 2, 1, 64), dtype=torch.bfloat16),
                    cached_randn((1, 257, 1024), dtype=torch.bfloat16),
                ),
            },
        },
        ("test_sum_keepdim1", "test_sum_eager"): {
            "ops_dict": {"sum": torch.sum},
            "param_sets": {
                "fp16_1d_dim_0": (0, True, cached_randn((64,), dtype=torch.float16)),
                "fp16_2d_dim_0": (
                    0,
                    True,
                    cached_randn((67, 256), dtype=torch.float16),
                ),
                "fp16_2d_dim_1": (
                    1,
                    True,
                    cached_randn((67, 256), dtype=torch.float16),
                ),
                "fp16_3d_dim_0": (
                    0,
                    True,
                    cached_randn((3, 5, 256), dtype=torch.float16, scale=0.1),
                ),
                "fp16_3d_dim_1": (
                    1,
                    True,
                    cached_randn((67, 71, 256), dtype=torch.float16, scale=0.1),
                ),
                "fp16_3d_dim_2": (
                    2,
                    True,
                    cached_randn((67, 71, 256), dtype=torch.float16, scale=0.1),
                ),
                "fp16_4d_dim_0": (
                    0,
                    True,
                    cached_randn((6, 7, 12, 256), dtype=torch.float16, scale=0.1),
                ),
                "fp16_4d_dim_1": (
                    1,
                    True,
                    cached_randn((6, 7, 12, 256), dtype=torch.float16, scale=0.1),
                ),
                "fp16_4d_dim_2": (
                    2,
                    True,
                    cached_randn((6, 7, 12, 256), dtype=torch.float16, scale=0.1),
                ),
                "fp16_4d_dim_3": (
                    3,
                    True,
                    cached_randn((6, 7, 12, 256), dtype=torch.float16, scale=0.1),
                ),
                "fp16_3d_dim_neg1": (
                    -1,
                    True,
                    cached_randn((3, 7, 9), dtype=torch.float16, scale=0.1),
                ),
                "fp16_3d_dim_neg2": (
                    -2,
                    True,
                    cached_randn((3, 7, 9), dtype=torch.float16, scale=0.1),
                ),
                "fp32_1d_dim_0": (0, True, cached_randn((64,), dtype=torch.float32)),
                "fp32_2d_dim_0": (
                    0,
                    True,
                    cached_randn((67, 256), dtype=torch.float32),
                ),
                "fp32_2d_dim_1": (
                    1,
                    True,
                    cached_randn((67, 256), dtype=torch.float32),
                ),
                "fp32_3d_dim_0": (
                    0,
                    True,
                    cached_randn((3, 5, 256), dtype=torch.float32, scale=0.1),
                ),
                "fp32_3d_dim_1": (
                    1,
                    True,
                    cached_randn((67, 71, 256), dtype=torch.float32, scale=0.1),
                ),
                "fp32_3d_dim_2": (
                    2,
                    True,
                    cached_randn((67, 71, 256), dtype=torch.float32, scale=0.1),
                ),
                "fp32_4d_dim_0": (
                    0,
                    True,
                    cached_randn((6, 7, 12, 256), dtype=torch.float32, scale=0.1),
                ),
                "fp32_4d_dim_1": (
                    1,
                    True,
                    cached_randn((6, 7, 12, 256), dtype=torch.float32, scale=0.1),
                ),
                "fp32_4d_dim_2": (
                    2,
                    True,
                    cached_randn((6, 7, 12, 256), dtype=torch.float32, scale=0.1),
                ),
                "fp32_4d_dim_3": (
                    3,
                    True,
                    cached_randn((6, 7, 12, 256), dtype=torch.float32, scale=0.1),
                ),
                "fp32_3d_dim_neg1": (
                    -1,
                    True,
                    cached_randn((3, 7, 9), dtype=torch.float32, scale=0.1),
                ),
                "fp32_3d_dim_neg2": (
                    -2,
                    True,
                    cached_randn((3, 7, 9), dtype=torch.float32, scale=0.1),
                ),
                "fp32_pad_1d_dim_0": (
                    0,
                    True,
                    cached_randn((31,), dtype=torch.float32),
                ),
                "fp32_pad_2d_dim_0": (
                    0,
                    True,
                    cached_randn((67, 31), dtype=torch.float32),
                ),
                "fp32_pad_2d_dim_1": (
                    1,
                    True,
                    cached_randn((67, 31), dtype=torch.float32),
                ),
                "fp32_pad_4d_dim_0": (
                    0,
                    True,
                    cached_randn((3, 7, 9, 31), dtype=torch.float32, scale=0.1),
                ),
                "fp32_pad_4d_dim_3": (
                    3,
                    True,
                    cached_randn((3, 7, 9, 31), dtype=torch.float32, scale=0.1),
                ),
                "bool_1d_dim_0": (
                    0,
                    True,
                    cached_randint((64,), high=2) > 0,
                ),
                "bool_2d_dim_0": (
                    0,
                    True,
                    cached_randint((67, 256), high=2) > 0,
                ),
                "bool_2d_dim_1": (
                    1,
                    True,
                    cached_randint((67, 256), high=2) > 0,
                ),
                "int32_2d_dim_0": (
                    0,
                    True,
                    cached_randint((67, 256), dtype=torch.int32),
                ),
                "int32_2d_dim_1": (
                    1,
                    True,
                    cached_randint((67, 256), dtype=torch.int32),
                ),
                "int64_2d_dim_0": (
                    0,
                    True,
                    cached_randint((67, 256), dtype=torch.int64),
                ),
                "int64_2d_dim_1": (
                    1,
                    True,
                    cached_randint((67, 256), dtype=torch.int64),
                ),
            },
        },
        ("test_sum_keepdim0", "test_sum_eager"): {
            "ops_dict": {"sum": torch.sum},
            "param_sets": {
                "fp16_2d_dim_0": (
                    0,
                    False,
                    cached_randn((67, 256), dtype=torch.float16),
                ),
                "fp16_2d_dim_1": (
                    1,
                    False,
                    cached_randn((67, 256), dtype=torch.float16),
                ),
                "fp16_3d_dim_1": (
                    1,
                    False,
                    cached_randn((67, 71, 256), dtype=torch.float16, scale=0.01),
                ),
                "fp16_3d_dim_2": (
                    2,
                    False,
                    cached_randn((67, 71, 256), dtype=torch.float16, scale=0.01),
                ),
                "fp16_4d_dim_0": (
                    0,
                    False,
                    cached_randn((6, 7, 12, 64), dtype=torch.float16, scale=0.01),
                ),
                "fp16_4d_dim_1": (
                    1,
                    False,
                    cached_randn((6, 7, 12, 64), dtype=torch.float16, scale=0.01),
                ),
                "fp16_4d_dim_2": (
                    2,
                    False,
                    cached_randn((6, 7, 12, 64), dtype=torch.float16, scale=0.01),
                ),
                "fp16_4d_dim_3": (
                    3,
                    False,
                    cached_randn((6, 7, 12, 64), dtype=torch.float16, scale=0.01),
                ),
                "fp32_2d_dim_0": (
                    0,
                    False,
                    cached_randn((67, 256), dtype=torch.float32),
                ),
                "fp32_2d_dim_1": (
                    1,
                    False,
                    cached_randn((67, 256), dtype=torch.float32),
                ),
                "fp32_3d_dim_1": (
                    1,
                    False,
                    cached_randn((67, 71, 256), dtype=torch.float32, scale=0.01),
                ),
                "fp32_3d_dim_2": (
                    2,
                    False,
                    cached_randn((67, 71, 256), dtype=torch.float32, scale=0.01),
                ),
                "fp32_4d_dim_0": (
                    0,
                    False,
                    cached_randn((6, 7, 12, 64), dtype=torch.float32, scale=0.01),
                ),
                "fp32_4d_dim_1": (
                    1,
                    False,
                    cached_randn((6, 7, 12, 64), dtype=torch.float32, scale=0.01),
                ),
                "fp32_4d_dim_2": (
                    2,
                    False,
                    cached_randn((6, 7, 12, 64), dtype=torch.float32, scale=0.01),
                ),
                "fp32_4d_dim_3": (
                    3,
                    False,
                    cached_randn((6, 7, 12, 64), dtype=torch.float32, scale=0.01),
                ),
                "fp32_3d_dim_neg1": (
                    -1,
                    False,
                    cached_randn((3, 7, 9), dtype=torch.float32, scale=0.1),
                ),
                "fp32_pad_1d_dim_0": (
                    0,
                    False,
                    cached_randn((31,), dtype=torch.float32),
                ),
                "fp32_pad_2d_dim_0": (
                    0,
                    False,
                    cached_randn((67, 31), dtype=torch.float32),
                ),
                "fp32_pad_2d_dim_1": (
                    1,
                    False,
                    cached_randn((67, 31), dtype=torch.float32),
                ),
                "fp32_pad_3d_dim_0": (
                    0,
                    False,
                    cached_randn((3, 7, 9), dtype=torch.float32, scale=0.1),
                ),
                "fp32_pad_4d_dim_0": (
                    0,
                    False,
                    cached_randn((3, 7, 9, 31), dtype=torch.float32, scale=0.1),
                ),
                "fp32_pad_4d_dim_3": (
                    3,
                    False,
                    cached_randn((3, 7, 9, 31), dtype=torch.float32, scale=0.1),
                ),
                "bool_2d_dim_0": (
                    0,
                    False,
                    cached_randint((67, 256), high=2) > 0,
                ),
                "bool_2d_dim_1": (
                    1,
                    False,
                    cached_randint((67, 256), high=2) > 0,
                ),
                "int32_2d_dim_0": (
                    0,
                    False,
                    cached_randint((67, 256), dtype=torch.int32),
                ),
                "int32_2d_dim_1": (
                    1,
                    False,
                    cached_randint((67, 256), dtype=torch.int32),
                ),
                "int64_2d_dim_0": (
                    0,
                    False,
                    cached_randint((67, 256), dtype=torch.int64),
                ),
                "int64_2d_dim_1": (
                    1,
                    False,
                    cached_randint((67, 256), dtype=torch.int64),
                ),
            },
        },
        # Integer and bool sums are deterministic counts — compare exactly.
        ("test_sum_default", "test_reduce_exact_cpu"): {
            "ops_dict": {
                "sum": torch.sum,
            },
            "param_sets": {
                # bool_1d (64) and bool_2d (last dim 256) are aligned to the
                # fp16 stick size (64 elements); they pass after the bool→fp32
                # upcast because the staggered DL16_TO_FP32 input is aligned.
                "bool_1d": (cached_randint((64,), high=2) > 0,),
                "bool_2d": (cached_randint((67, 256), high=2) > 0,),
                # Unaligned bool: the bool→fp32 upcast produces a staggered
                # DL16_TO_FP32 tensor whose stick-dim size is not within 4 of a
                # multiple of 64, so it is shuffled to STANDARD before the sum.
                "bool_1d_unaligned": (cached_randint((100,), high=2) > 0,),
                "bool_2d_unaligned": (cached_randint((1, 855), high=2) > 0,),
                # Full sum() of a 2-D tensor has two reduction variables, one of
                # them along the stick.
                "bool_2d_unaligned_multi": (cached_randint((4, 100), high=2) > 0,),
                # Same problem from an fp16 compare intermediate (not a host
                # bool, but still fp16-backed → DL16_TO_FP32 after upcast).
                "bool_2d_unaligned_cmp": (
                    cached_randn((1, 100), dtype=torch.float16) > 0,
                ),
                "int32_1d": (cached_randint((64,), dtype=torch.int32),),
                "int32_2d": (cached_randint((67, 256), dtype=torch.int32),),
                "int64_1d": (cached_randint((64,), dtype=torch.int64),),
                "int64_2d": (cached_randint((67, 256), dtype=torch.int64),),
            },
        },
        # Float sums use default tolerance (fp16/fp32 results are not exact).
        ("test_sum_default", "test_reduce_cpu"): {
            "ops_dict": {
                "sum": torch.sum,
            },
            "param_sets": {
                "fp16_1d": (cached_randn((64,), dtype=torch.float16),),
                "fp16_2d": (cached_randn((67, 256), dtype=torch.float16),),
                "fp32_1d": (cached_randn((64,), dtype=torch.float32),),
                "fp32_2d": (cached_randn((67, 256), dtype=torch.float32),),
            },
        },
        # Reductions over an expand()-broadcast operand, across dim alignment,
        # op, and operand-order variations.
        ("test_expand_broadcast_reduction", "test_expand_broadcast_reduction_base"): {
            "param_sets": {
                "fp16_70_to_2x32x70": (
                    (2, 32, 70),
                    cached_randn((70,), dtype=torch.float16).round().clamp(-3, 3),
                ),
                "fp16_1x2x1x4x1x256_to_8x2x4x4x16x256": (
                    (8, 2, 4, 4, 16, 256),
                    cached_randn((1, 2, 1, 4, 1, 256), dtype=torch.float16)
                    .round()
                    .clamp(-3, 3),
                ),
                "fp16_70_to_2x32x70_amax": (
                    (2, 32, 70),
                    cached_randn((70,), dtype=torch.float16).round().clamp(-3, 3),
                    torch.amax,
                ),
                "fp16_70_to_2x32x70_amin": (
                    (2, 32, 70),
                    cached_randn((70,), dtype=torch.float16).round().clamp(-3, 3),
                    torch.amin,
                ),
                "fp16_70_to_2x32x70_transposed": (
                    (2, 32, 70),
                    cached_randn((70,), dtype=torch.float16).round().clamp(-3, 3),
                    torch.sum,
                    -1,
                    (0, 1),
                ),
                "fp16_3x5x1_to_3x5x100_unaligned_expand_dim": (
                    (3, 5, 100),
                    cached_randn((3, 5, 1), dtype=torch.float16).round().clamp(-3, 3),
                    torch.sum,
                    1,
                ),
            },
        },
        # x.sum(1) + y.expand_as(x).sum(1) fuses into one op with two reduction
        # operands sharing output dims: a plain operand (x) and a broadcast
        # operand (y, expanded along dim -1). Checks that the merged dim order
        # accounts for both, including an unaligned (non-stick-multiple) last
        # dim.
        (
            "test_expand_broadcast_reduction_fused",
            "test_expand_broadcast_reduction_fused_base",
        ): {
            "param_sets": {
                "fp16_3x5x128": (
                    cached_randn((3, 5, 128), dtype=torch.float16).round().clamp(-3, 3),
                    cached_randn((3, 5, 1), dtype=torch.float16).round().clamp(-3, 3),
                ),
                "fp16_3x5x100_unaligned": (
                    cached_randn((3, 5, 100), dtype=torch.float16).round().clamp(-3, 3),
                    cached_randn((3, 5, 1), dtype=torch.float16).round().clamp(-3, 3),
                ),
            },
        },
        ("test_mean_keepdim1", "test_mean_eager"): {
            "ops_dict": {"mean": torch.mean},
            "param_sets": {
                "fp16_2d_dim_0": (
                    0,
                    True,
                    cached_randn((67, 256), dtype=torch.float16),
                ),
                "fp16_2d_dim_1": (
                    1,
                    True,
                    cached_randn((67, 256), dtype=torch.float16),
                ),
                "fp16_3d_dim_0": (
                    0,
                    True,
                    torch.tensor(
                        [
                            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                            [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
                        ],
                        dtype=torch.float16,
                    ),
                ),
                "fp16_3d_dim_1": (
                    1,
                    True,
                    torch.tensor(
                        [
                            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                            [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
                        ],
                        dtype=torch.float16,
                    ),
                ),
                "fp16_3d_dim_2": (
                    2,
                    True,
                    torch.tensor(
                        [
                            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                            [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
                        ],
                        dtype=torch.float16,
                    ),
                ),
                "fp16_3d_dim_neg1": (
                    -1,
                    True,
                    cached_randn((3, 7, 9), dtype=torch.float16),
                ),
                "fp32_2d_dim_0": (
                    0,
                    True,
                    cached_randn((67, 256), dtype=torch.float32),
                ),
                "fp32_2d_dim_1": (
                    1,
                    True,
                    cached_randn((67, 256), dtype=torch.float32),
                ),
                "fp32_3d_dim_0": (
                    0,
                    True,
                    torch.tensor(
                        [
                            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                            [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
                        ],
                        dtype=torch.float32,
                    ),
                ),
                "fp32_3d_dim_1": (
                    1,
                    True,
                    torch.tensor(
                        [
                            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                            [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
                        ],
                        dtype=torch.float32,
                    ),
                ),
                "fp32_3d_dim_2": (
                    2,
                    True,
                    torch.tensor(
                        [
                            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                            [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
                        ],
                        dtype=torch.float32,
                    ),
                ),
                "fp32_3d_dim_neg1": (
                    -1,
                    True,
                    cached_randn((3, 7, 9), dtype=torch.float32),
                ),
                "fp32_pad_1d_dim_0": (
                    0,
                    True,
                    cached_randn((31,), dtype=torch.float32),
                ),
                "fp32_pad_2d_dim_0": (
                    0,
                    True,
                    cached_randn((67, 31), dtype=torch.float32),
                ),
                "fp32_pad_2d_dim_1": (
                    1,
                    True,
                    cached_randn((67, 31), dtype=torch.float32),
                ),
                "fp32_pad_4d_dim_0": (
                    0,
                    True,
                    cached_randn((3, 7, 9, 31), dtype=torch.float32, scale=0.1),
                ),
                "fp32_pad_4d_dim_3": (
                    3,
                    True,
                    cached_randn((3, 7, 9, 31), dtype=torch.float32, scale=0.1),
                ),
            },
        },
        ("test_mean_keepdim0", "test_mean_eager"): {
            "ops_dict": {"mean": torch.mean},
            "param_sets": {
                "fp16_3d_dim_0": (
                    0,
                    False,
                    torch.tensor(
                        [
                            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                            [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
                        ],
                        dtype=torch.float16,
                    ),
                ),
                "fp16_3d_dim_1": (
                    1,
                    False,
                    torch.tensor(
                        [
                            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                            [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
                        ],
                        dtype=torch.float16,
                    ),
                ),
                "fp16_2d_dim_0": (
                    0,
                    False,
                    cached_randn((67, 256), dtype=torch.float16),
                ),
                "fp16_2d_dim_1": (
                    1,
                    False,
                    cached_randn((67, 256), dtype=torch.float16),
                ),
                "fp32_3d_dim_0": (
                    0,
                    False,
                    torch.tensor(
                        [
                            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                            [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
                        ],
                        dtype=torch.float32,
                    ),
                ),
                "fp32_3d_dim_1": (
                    1,
                    False,
                    torch.tensor(
                        [
                            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                            [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
                        ],
                        dtype=torch.float32,
                    ),
                ),
                "fp32_2d_dim_0": (
                    0,
                    False,
                    cached_randn((67, 256), dtype=torch.float32),
                ),
                "fp32_2d_dim_1": (
                    1,
                    False,
                    cached_randn((67, 256), dtype=torch.float32),
                ),
                "fp32_3d_dim_neg1": (
                    -1,
                    False,
                    cached_randn((3, 7, 9), dtype=torch.float32),
                ),
                "fp32_pad_1d_dim_0": (
                    0,
                    False,
                    cached_randn((31,), dtype=torch.float32),
                ),
                "fp32_pad_2d_dim_0": (
                    0,
                    False,
                    cached_randn((67, 31), dtype=torch.float32),
                ),
                "fp32_pad_2d_dim_1": (
                    1,
                    False,
                    cached_randn((67, 31), dtype=torch.float32),
                ),
                "fp32_pad_3d_dim_0": (
                    0,
                    False,
                    cached_randn((3, 7, 9), dtype=torch.float32, scale=0.1),
                ),
                "fp32_pad_4d_dim_0": (
                    0,
                    False,
                    cached_randn((3, 7, 9, 31), dtype=torch.float32, scale=0.1),
                ),
                "fp32_pad_4d_dim_3": (
                    3,
                    False,
                    cached_randn((3, 7, 9, 31), dtype=torch.float32, scale=0.1),
                ),
            },
        },
        ("test_max_keepdim1", "test_max_eager"): {
            "ops_dict": {"max": torch.max},
            "param_sets": {
                "fp16_2d_dim_0": (
                    0,
                    True,
                    unique_randn_along_dim(
                        (67, 256), dim=0, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_2d_dim_1": (
                    1,
                    True,
                    unique_randn_along_dim(
                        (67, 256), dim=1, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_3d_dim_0": (
                    0,
                    True,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=0, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_3d_dim_1": (
                    1,
                    True,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=1, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_3d_dim_2": (
                    2,
                    True,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=2, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_4d_dim_0": (
                    0,
                    True,
                    unique_randn_along_dim(
                        (6, 7, 12, 256), dim=0, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_4d_dim_1": (
                    1,
                    True,
                    unique_randn_along_dim(
                        (6, 7, 12, 256), dim=1, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_4d_dim_2": (
                    2,
                    True,
                    unique_randn_along_dim(
                        (6, 7, 12, 256), dim=2, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_4d_dim_3": (
                    3,
                    True,
                    unique_randn_along_dim(
                        (6, 7, 12, 256), dim=3, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp32_2d_dim_0": (
                    0,
                    True,
                    unique_randn_along_dim(
                        (67, 256), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_2d_dim_1": (
                    1,
                    True,
                    unique_randn_along_dim(
                        (67, 256), dim=1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_3d_dim_0": (
                    0,
                    True,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_3d_dim_1": (
                    1,
                    True,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_3d_dim_2": (
                    2,
                    True,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=2, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_4d_dim_0": (
                    0,
                    True,
                    unique_randn_along_dim(
                        (6, 7, 12, 256), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_4d_dim_1": (
                    1,
                    True,
                    unique_randn_along_dim(
                        (6, 7, 12, 256), dim=1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_4d_dim_2": (
                    2,
                    True,
                    unique_randn_along_dim(
                        (6, 7, 12, 256), dim=2, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_4d_dim_3": (
                    3,
                    True,
                    unique_randn_along_dim(
                        (6, 7, 12, 256), dim=3, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_3d_dim_neg1": (
                    -1,
                    True,
                    unique_randn_along_dim(
                        (3, 7, 9), dim=-1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_1d_dim_0": (
                    0,
                    True,
                    unique_randn_along_dim(
                        (31,), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_2d_dim_0": (
                    0,
                    True,
                    unique_randn_along_dim(
                        (67, 31), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_2d_dim_1": (
                    1,
                    True,
                    unique_randn_along_dim(
                        (67, 31), dim=1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_4d_dim_0": (
                    0,
                    True,
                    unique_randn_along_dim(
                        (3, 7, 9, 31), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_4d_dim_3": (
                    3,
                    True,
                    unique_randn_along_dim(
                        (3, 7, 9, 31), dim=3, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
            },
        },
        ("test_max_keepdim0", "test_max_eager"): {
            "ops_dict": {"max": torch.max},
            "param_sets": {
                "fp16_2d_dim_0": (
                    0,
                    False,
                    unique_randn_along_dim(
                        (67, 256), dim=0, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_2d_dim_1": (
                    1,
                    False,
                    unique_randn_along_dim(
                        (67, 256), dim=1, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_3d_dim_1": (
                    1,
                    False,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=1, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_3d_dim_2": (
                    2,
                    False,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=2, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_4d_dim_0": (
                    0,
                    False,
                    unique_randn_along_dim(
                        (6, 17, 7, 64), dim=0, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_4d_dim_1": (
                    1,
                    False,
                    unique_randn_along_dim(
                        (6, 17, 7, 64), dim=1, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_4d_dim_2": (
                    2,
                    False,
                    unique_randn_along_dim(
                        (6, 17, 7, 64), dim=2, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_4d_dim_3": (
                    3,
                    False,
                    unique_randn_along_dim(
                        (6, 17, 7, 64), dim=3, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp32_2d_dim_0": (
                    0,
                    False,
                    unique_randn_along_dim(
                        (67, 256), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_2d_dim_1": (
                    1,
                    False,
                    unique_randn_along_dim(
                        (67, 256), dim=1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_3d_dim_1": (
                    1,
                    False,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_3d_dim_2": (
                    2,
                    False,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=2, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_4d_dim_0": (
                    0,
                    False,
                    unique_randn_along_dim(
                        (6, 17, 7, 64), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_4d_dim_1": (
                    1,
                    False,
                    unique_randn_along_dim(
                        (6, 17, 7, 64), dim=1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_4d_dim_2": (
                    2,
                    False,
                    unique_randn_along_dim(
                        (6, 17, 7, 64), dim=2, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_4d_dim_3": (
                    3,
                    False,
                    unique_randn_along_dim(
                        (6, 17, 7, 64), dim=3, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_3d_dim_neg1": (
                    -1,
                    False,
                    unique_randn_along_dim(
                        (3, 7, 9), dim=-1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_1d_dim_0": (
                    0,
                    False,
                    unique_randn_along_dim(
                        (31,), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_2d_dim_0": (
                    0,
                    False,
                    unique_randn_along_dim(
                        (67, 31), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_2d_dim_1": (
                    1,
                    False,
                    unique_randn_along_dim(
                        (67, 31), dim=1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_3d_dim_0": (
                    0,
                    False,
                    unique_randn_along_dim(
                        (3, 7, 9), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_4d_dim_0": (
                    0,
                    False,
                    unique_randn_along_dim(
                        (3, 7, 9, 31), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_4d_dim_3": (
                    3,
                    False,
                    unique_randn_along_dim(
                        (3, 7, 9, 31), dim=3, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
            },
        },
        ("test_min_keepdim1", "test_min_eager"): {
            "ops_dict": {"min": torch.min},
            "param_sets": {
                "fp16_2d_dim_0": (
                    0,
                    True,
                    unique_randn_along_dim(
                        (67, 256), dim=0, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_2d_dim_1": (
                    1,
                    True,
                    unique_randn_along_dim(
                        (67, 256), dim=1, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_3d_dim_0": (
                    0,
                    True,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=0, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_3d_dim_1": (
                    1,
                    True,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=1, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_3d_dim_2": (
                    2,
                    True,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=2, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_4d_dim_0": (
                    0,
                    True,
                    unique_randn_along_dim(
                        (6, 7, 12, 256), dim=0, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_4d_dim_1": (
                    1,
                    True,
                    unique_randn_along_dim(
                        (6, 7, 12, 256), dim=1, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_4d_dim_2": (
                    2,
                    True,
                    unique_randn_along_dim(
                        (6, 7, 12, 256), dim=2, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_4d_dim_3": (
                    3,
                    True,
                    unique_randn_along_dim(
                        (6, 7, 12, 256), dim=3, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp32_2d_dim_0": (
                    0,
                    True,
                    unique_randn_along_dim(
                        (67, 256), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_2d_dim_1": (
                    1,
                    True,
                    unique_randn_along_dim(
                        (67, 256), dim=1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_3d_dim_0": (
                    0,
                    True,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_3d_dim_1": (
                    1,
                    True,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_3d_dim_2": (
                    2,
                    True,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=2, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_4d_dim_0": (
                    0,
                    True,
                    unique_randn_along_dim(
                        (6, 7, 12, 256), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_4d_dim_1": (
                    1,
                    True,
                    unique_randn_along_dim(
                        (6, 7, 12, 256), dim=1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_4d_dim_2": (
                    2,
                    True,
                    unique_randn_along_dim(
                        (6, 7, 12, 256), dim=2, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_4d_dim_3": (
                    3,
                    True,
                    unique_randn_along_dim(
                        (6, 7, 12, 256), dim=3, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_3d_dim_neg1": (
                    -1,
                    True,
                    unique_randn_along_dim(
                        (3, 7, 9), dim=-1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_1d_dim_0": (
                    0,
                    True,
                    unique_randn_along_dim(
                        (31,), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_2d_dim_0": (
                    0,
                    True,
                    unique_randn_along_dim(
                        (67, 31), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_2d_dim_1": (
                    1,
                    True,
                    unique_randn_along_dim(
                        (67, 31), dim=1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_4d_dim_0": (
                    0,
                    True,
                    unique_randn_along_dim(
                        (3, 7, 9, 31), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_4d_dim_3": (
                    3,
                    True,
                    unique_randn_along_dim(
                        (3, 7, 9, 31), dim=3, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
            },
        },
        ("test_min_keepdim0", "test_min_eager"): {
            "ops_dict": {"min": torch.min},
            "param_sets": {
                "fp16_2d_dim_0": (
                    0,
                    False,
                    unique_randn_along_dim(
                        (67, 256), dim=0, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_2d_dim_1": (
                    1,
                    False,
                    unique_randn_along_dim(
                        (67, 256), dim=1, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_3d_dim_1": (
                    1,
                    False,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=1, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_3d_dim_2": (
                    2,
                    False,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=2, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_4d_dim_0": (
                    0,
                    False,
                    unique_randn_along_dim(
                        (6, 17, 7, 64), dim=0, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_4d_dim_1": (
                    1,
                    False,
                    unique_randn_along_dim(
                        (6, 17, 7, 64), dim=1, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_4d_dim_2": (
                    2,
                    False,
                    unique_randn_along_dim(
                        (6, 17, 7, 64), dim=2, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp16_4d_dim_3": (
                    3,
                    False,
                    unique_randn_along_dim(
                        (6, 17, 7, 64), dim=3, dtype=torch.float16, seed=0xAFFE
                    ),
                ),
                "fp32_2d_dim_0": (
                    0,
                    False,
                    unique_randn_along_dim(
                        (67, 256), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_2d_dim_1": (
                    1,
                    False,
                    unique_randn_along_dim(
                        (67, 256), dim=1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_3d_dim_1": (
                    1,
                    False,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_3d_dim_2": (
                    2,
                    False,
                    unique_randn_along_dim(
                        (67, 71, 256), dim=2, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_4d_dim_0": (
                    0,
                    False,
                    unique_randn_along_dim(
                        (6, 17, 7, 64), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_4d_dim_1": (
                    1,
                    False,
                    unique_randn_along_dim(
                        (6, 17, 7, 64), dim=1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_4d_dim_2": (
                    2,
                    False,
                    unique_randn_along_dim(
                        (6, 17, 7, 64), dim=2, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_4d_dim_3": (
                    3,
                    False,
                    unique_randn_along_dim(
                        (6, 17, 7, 64), dim=3, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_3d_dim_neg1": (
                    -1,
                    False,
                    unique_randn_along_dim(
                        (3, 7, 9), dim=-1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_1d_dim_0": (
                    0,
                    False,
                    unique_randn_along_dim(
                        (31,), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_2d_dim_0": (
                    0,
                    False,
                    unique_randn_along_dim(
                        (67, 31), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_2d_dim_1": (
                    1,
                    False,
                    unique_randn_along_dim(
                        (67, 31), dim=1, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_3d_dim_0": (
                    0,
                    False,
                    unique_randn_along_dim(
                        (3, 7, 9), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_4d_dim_0": (
                    0,
                    False,
                    unique_randn_along_dim(
                        (3, 7, 9, 31), dim=0, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
                "fp32_pad_4d_dim_3": (
                    3,
                    False,
                    unique_randn_along_dim(
                        (3, 7, 9, 31), dim=3, dtype=torch.float32, seed=0xAFFE
                    ),
                ),
            },
        },
        (
            "test_pointwise_unary_op_fp32",
            "test_unary_op",
        ): {
            "ops_dict": POINTWISE_UNARY_OPS_FP32_DICT,
            "param_sets": {
                "256": (cached_randn((256,), dtype=torch.float32),),
                "67x256": (cached_randn((67, 256), dtype=torch.float32),),
                "67x71x256": (cached_randn((67, 71, 256), dtype=torch.float32),),
            },
        },
        # sign, signbit and ceil on the non-fp16 dtypes their decompositions
        # special-case: integer sign is a clamp to [-1, 1] and ceil of an integer
        # input is a copy (bool inputs are tested below).
        # The inputs hold zeros, so sign(0) and signbit(0) are checked, and the
        # int32 extremes check that the clamp does not overflow. -0.0 is not
        # tested: the device cannot tell it from 0.0 (see spyre_signbit).
        (
            "test_pointwise_unary_op_dtypes",
            "test_exact_op_cpu",
        ): {
            "ops_dict": {
                "sign": torch.sign,
                "signbit": torch.signbit,
                "ceil": torch.ceil,
            },
            "param_sets": {
                # Multiples of 0.25, so ceil also sees fractions of both signs.
                "fp32_67x256": (
                    torch.randint(
                        -400,
                        401,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0x51A0),
                    ).to(torch.float32)
                    / 4,
                ),
                "int32_67x256": (
                    torch.randint(
                        -100,
                        101,
                        (67, 256),
                        dtype=torch.int32,
                        generator=torch.Generator().manual_seed(0x51A1),
                    ),
                ),
                "int32_large_256": (
                    torch.tensor(
                        [0, 1, -1, 70000, -70000, 2**31 - 1, -(2**31)] * 36
                        + [0, 5, -5, 0],
                        dtype=torch.int32,
                    ),
                ),
                "int64_67x256": (
                    torch.randint(
                        -100,
                        101,
                        (67, 256),
                        dtype=torch.int64,
                        generator=torch.Generator().manual_seed(0x51A2),
                    ),
                ),
            },
        },
        # Bool sign is a copy and bool signbit is all False. ceil is left out:
        # CPU has no bool ceil kernel to compare against.
        (
            "test_pointwise_unary_op_bool",
            "test_exact_op_cpu",
        ): {
            "ops_dict": {
                "sign": torch.sign,
                "signbit": torch.signbit,
            },
            "param_sets": {
                "256": (
                    torch.randint(
                        0,
                        2,
                        (256,),
                        generator=torch.Generator().manual_seed(0x51A7),
                    ).to(torch.bool),
                ),
            },
        },
        # with_int_as_float32 computes int64 operands in fp32 and converts the
        # output to the promoted dtype: fp32 when the other operand is fp32, not
        # int64. compare_with_cpu checks the result dtype as well as the values.
        (
            "test_pointwise_int64_fp32_promotion",
            "test_exact_op_cpu",
        ): {
            "ops_dict": {
                "sub": torch.sub,
                "sub_alpha_3": lambda a, b: torch.sub(a, b, alpha=3),
                "maximum": torch.maximum,
                "minimum": torch.minimum,
            },
            "param_sets": {
                "int64_fp32_67x256": (
                    torch.randint(
                        -100,
                        101,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0x51A3),
                    ),
                    torch.randint(
                        -400,
                        401,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0x51A4),
                    ).to(torch.float32)
                    / 4,
                ),
                "fp32_int64_67x256": (
                    torch.randint(
                        -400,
                        401,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0x51A5),
                    ).to(torch.float32)
                    / 4,
                    torch.randint(
                        -100,
                        101,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0x51A6),
                    ),
                ),
            },
        },
        # The same promotion for int32, which with_int_as_float32 converts too.
        (
            "test_pointwise_int32_fp32_promotion",
            "test_exact_op_cpu",
        ): {
            "ops_dict": {
                "sub": torch.sub,
                "sub_alpha_3": lambda a, b: torch.sub(a, b, alpha=3),
                "maximum": torch.maximum,
                "minimum": torch.minimum,
            },
            "param_sets": {
                "int32_fp32_67x256": (
                    torch.randint(
                        -100,
                        101,
                        (67, 256),
                        dtype=torch.int32,
                        generator=torch.Generator().manual_seed(0x51A7),
                    ),
                    torch.randint(
                        -400,
                        401,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0x51A8),
                    ).to(torch.float32)
                    / 4,
                ),
                "fp32_int32_67x256": (
                    torch.randint(
                        -400,
                        401,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0x51A9),
                    ).to(torch.float32)
                    / 4,
                    torch.randint(
                        -100,
                        101,
                        (67, 256),
                        dtype=torch.int32,
                        generator=torch.Generator().manual_seed(0x51AA),
                    ),
                ),
            },
        },
        (
            "test_exp_fp16",
            "test_unary_op",
        ): {
            "ops_dict": {"exp": torch.exp},
            "param_sets": {
                "256": (
                    cached_randn(
                        (256,),
                    ),
                ),
                "67x256": (
                    cached_randn(
                        (67, 256),
                    ),
                ),
                "67x71x256": (
                    cached_randn(
                        (67, 71, 256),
                    ),
                ),
                # Stick dims shorter than one stick; size 1 has no loop variable.
                "67x1": (cached_randn((67, 1)),),
                "67x2": (cached_randn((67, 2)),),
                "1": (cached_randn((1,)),),
                "nearmax": (torch.tensor([[10.0, 10.5, 11.0]], dtype=torch.float16),),
                "overflow": (torch.tensor([[15.0, 20.0, 50.0]], dtype=torch.float16),),
                # Only exp(23) overflows DLFloat16 itself. The LX pointwise
                # wrapper's addition also overflows for exp(22.25).
                "dlfloat16_boundary": (
                    torch.tensor([[22.0, 22.25, 23.0]], dtype=torch.float16),
                ),
                "underflow": (
                    torch.tensor([[-50.0, -100.0, -200.0]], dtype=torch.float16),
                ),
                "mixed": (torch.tensor([[-20.0, 0.0, 10.0]], dtype=torch.float16),),
            },
        },
        (
            "test_exp_fp32",
            "test_unary_op",
        ): {
            "ops_dict": {"exp": torch.exp},
            "param_sets": {
                "256": (cached_randn((256,), dtype=torch.float32),),
                "67x256": (cached_randn((67, 256), dtype=torch.float32),),
                "67x71x256": (cached_randn((67, 71, 256), dtype=torch.float32),),
                "31": (cached_randn((31,), dtype=torch.float32),),
                "67x31": (cached_randn((67, 31), dtype=torch.float32),),
                "3x7x31": (cached_randn((3, 7, 31), dtype=torch.float32),),
                "nearmax": (
                    torch.tensor([[85.0, 86.0, 87.0, 88.0]], dtype=torch.float32),
                ),
                "underflow": (torch.tensor([[-100.0, -200.0]], dtype=torch.float32),),
                "mixed": (
                    torch.tensor([[-50.0, 0.0, 50.0, 88.0]], dtype=torch.float32),
                ),
            },
        },
        ("test_eq_scalar", "test_scalar_comparison_base"): {
            "param_sets": {
                "int_42": (
                    42,
                    torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float16),
                ),
                "int_10": (
                    10,
                    torch.tensor([1.0, 10.0, 5.0, 10.0, 3.0], dtype=torch.float16),
                ),
                "float_3_5": (
                    3.5,
                    torch.tensor([1.0, 3.5, 2.5, 3.1, 5.0], dtype=torch.float16),
                ),
                "negative_5": (
                    -5,
                    torch.tensor([-5, 0.0, 5.0, -5.0, 10.0], dtype=torch.float16),
                ),
                "zero": (
                    0,
                    torch.tensor([0.0, 1.0, -1.0, 0.0, 5.0], dtype=torch.float16),
                ),
            },
        },
        ("test_eq_scalar_multidim", "test_scalar_multidim_base"): {
            "param_sets": {
                "2d": (
                    7,
                    torch.tensor(
                        [[1.0, 7.0, 3.0], [7.0, 5.0, 7.0]], dtype=torch.float16
                    ),
                ),
                "3d": (7, torch.randint(0, 15, (3, 4, 5)).to(torch.float16)),
                "4d": (7, torch.randint(0, 15, (2, 3, 4, 5)).to(torch.float16)),
                "large": (42, torch.randn(100, 50, dtype=torch.float16)),
            },
        },
        ("test_eq_scalar_vs_tensor", "test_scalar_vs_tensor_base"): {
            "param_sets": {
                "mixed": (
                    torch.tensor([1.0, 5.0, 3.0, 5.0], dtype=torch.float16),
                    torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float16),
                    5,
                ),
            },
        },
        ("test_where_default", "test_where_eager_default_fallback"): {
            "ops_dict": {"where": torch.where},
            "param_sets": {
                "fp16_2d": (cached_randn((10, 10), dtype=torch.float16) > 1,),
                "fp16_3d": (cached_randn((5, 10, 10), dtype=torch.float16) > 1,),
            },
        },
        ("test_where_self", "test_where_eager"): {
            "ops_dict": {"where": torch.where},
            "param_sets": {
                "fp16_2d": (
                    cached_randn((10, 10), dtype=torch.float16) > 1,
                    cached_randn((10, 10), dtype=torch.float16),
                    cached_randn((10, 10), dtype=torch.float16),
                ),
                "fp16_3d": (
                    cached_randn((5, 10, 10), dtype=torch.float16) > 1,
                    cached_randn((5, 10, 10), dtype=torch.float16),
                    cached_randn((5, 10, 10), dtype=torch.float16),
                ),
                "fp16_broadcast": (
                    cached_randn((10,), dtype=torch.float16) > 1,
                    cached_randn((5, 10), dtype=torch.float16),
                    cached_randn((5, 10), dtype=torch.float16),
                ),
                # Matches Mistral-Small-3.2 masked_scatter pattern (bool, fp16, fp16)
                "fp16_col_broadcast_3d": (
                    torch.zeros(1, 855, 1, dtype=torch.bool),
                    cached_randn((1, 855, 5120), dtype=torch.float16),
                    cached_randn((1, 855, 5120), dtype=torch.float16),
                ),
                "fp16_col_broadcast_3d_mixed": (
                    cached_randn((2, 16, 1), dtype=torch.float16) > 0,
                    cached_randn((2, 16, 64), dtype=torch.float16),
                    cached_randn((2, 16, 64), dtype=torch.float16),
                ),
                # int32: INT32TOFP32 on Spyre; result cast back to int32
                "int32_2d": (
                    cached_randn((4, 32), dtype=torch.float16) > 0,
                    torch.randint(0, 1000, (4, 32), dtype=torch.int32),
                    torch.randint(0, 1000, (4, 32), dtype=torch.int32),
                ),
                "int32_3d": (
                    cached_randn((2, 8, 64), dtype=torch.float16) > 0,
                    torch.randint(0, 1000, (2, 8, 64), dtype=torch.int32),
                    torch.randint(0, 1000, (2, 8, 64), dtype=torch.int32),
                ),
                "bool_2d": (
                    cached_randn((4, 64), dtype=torch.float16) > 0,
                    cached_randn((4, 64), dtype=torch.float16, differentiation=1) > 0,
                    cached_randn((4, 64), dtype=torch.float16, differentiation=2) > 0,
                ),
            },
        },
        ("test_where_scalarother", "test_where_eager"): {
            "ops_dict": {"where": torch.where},
            "param_sets": {
                "fp16_2d": (
                    cached_randn((10, 10), dtype=torch.float16) > 1,
                    cached_randn((10, 10), dtype=torch.float16),
                    0,
                ),
                "fp16_3d": (
                    cached_randn((5, 10, 10), dtype=torch.float16) > 1,
                    cached_randn((5, 10, 10), dtype=torch.float16),
                    0,
                ),
                "fp16_broadcast": (
                    cached_randn((10,), dtype=torch.float16) > 1,
                    cached_randn((5, 10), dtype=torch.float16),
                    0,
                ),
            },
        },
        ("test_where_scalarself", "test_where_eager"): {
            "ops_dict": {"where": torch.where},
            "param_sets": {
                "fp16_2d": (
                    cached_randn((10, 10), dtype=torch.float16) > 1,
                    0,
                    cached_randn((10, 10), dtype=torch.float16),
                ),
                "fp16_3d": (
                    cached_randn((5, 10, 10), dtype=torch.float16) > 1,
                    0,
                    cached_randn((5, 10, 10), dtype=torch.float16),
                ),
                "fp16_broadcast": (
                    cached_randn((10,), dtype=torch.float16) > 1,
                    0,
                    cached_randn((5, 10), dtype=torch.float16),
                ),
                # Matches gemma-4 model pattern: bool condition, scalar fill, int64 tensor
                "int64_1x1": (
                    torch.zeros(1, 1, dtype=torch.bool),
                    0,
                    torch.randint(0, 1000, (1, 1), dtype=torch.int64),
                ),
                "int64_1x24": (
                    cached_randn((1, 24), dtype=torch.float16) > 0,
                    0,
                    torch.randint(0, 1000, (1, 24), dtype=torch.int64),
                ),
            },
        },
        ("test_where_scalar", "test_where_eager_scalar"): {
            "ops_dict": {"where": torch.where},
            "param_sets": {
                "fp16_2d": (
                    cached_randn((10, 10), dtype=torch.float16) > 1,
                    0,
                    0,
                ),
                "fp16_3d": (
                    cached_randn((5, 10, 10), dtype=torch.float16) > 1,
                    0,
                    0,
                ),
                "fp16_broadcast": (
                    cached_randn((10,), dtype=torch.float16) > 1,
                    0,
                    0,
                ),
            },
        },
        ("test_where_self_out", "test_where_eager_selfout"): {
            "ops_dict": {"where": torch.where},
            "param_sets": {
                "fp16_2d": (
                    cached_randn((10, 10), dtype=torch.float16) > 1,
                    cached_randn((10, 10), dtype=torch.float16),
                    cached_randn((10, 10), dtype=torch.float16),
                    cached_randn((10, 10), dtype=torch.float16),
                ),
                "fp16_3d": (
                    cached_randn((5, 10, 10), dtype=torch.float16) > 1,
                    cached_randn((5, 10, 10), dtype=torch.float16),
                    cached_randn((5, 10, 10), dtype=torch.float16),
                    cached_randn((5, 10, 10), dtype=torch.float16),
                ),
                "fp16_broadcast": (
                    cached_randn((10,), dtype=torch.float16) > 1,
                    cached_randn((5, 10), dtype=torch.float16),
                    cached_randn((5, 10), dtype=torch.float16),
                    cached_randn((5, 10), dtype=torch.float16),
                ),
            },
        },
        ("test_masked_fill_scalar", "test_masked_fill_scalar_eager"): {
            "ops_dict": {
                "masked_fill": lambda x, mask, value: x.masked_fill(mask, value),
                "masked_fill_": lambda x, mask, value: x.masked_fill_(mask, value),
            },
            "param_sets": {
                "fp16_2d_zero": (
                    cached_randn((4, 64), dtype=torch.float16) > 0,
                    cached_randn((4, 64), dtype=torch.float16),
                    0.0,
                ),
                # Passes here, but the LX-planning wrappers (x + x) / 2 and
                # sum(x, dim=0) turn the -inf result into NaN on device (#5190),
                # so its LX copies are strict xfails in
                # test_inductor_ops_lx_misc_compute_b_config.yaml.
                "fp16_2d_neginf": (
                    cached_randn((5, 10), dtype=torch.float16) > 0,
                    cached_randn((5, 10), dtype=torch.float16),
                    float("-inf"),
                ),
                "fp16_3d": (
                    cached_randn((2, 8, 32), dtype=torch.float16) > 0,
                    cached_randn((2, 8, 32), dtype=torch.float16),
                    -1.0e4,
                ),
                "fp16_broadcast": (
                    cached_randn((64,), dtype=torch.float16) > 0,
                    cached_randn((4, 64), dtype=torch.float16),
                    0.0,
                ),
                "fp16_empty": (
                    cached_randn((4, 0), dtype=torch.float16) > 0,
                    cached_randn((4, 0), dtype=torch.float16),
                    0.0,
                ),
                "fp32_2d": (
                    cached_randn((4, 64), dtype=torch.float32) > 0,
                    cached_randn((4, 64), dtype=torch.float32),
                    0.0,
                ),
                "fp32_3d": (
                    cached_randn((2, 8, 32), dtype=torch.float32) > 0,
                    cached_randn((2, 8, 32), dtype=torch.float32),
                    -1.0e4,
                ),
                "int32_2d": (
                    cached_randn((4, 32), dtype=torch.float16) > 0,
                    torch.randint(0, 1000, (4, 32), dtype=torch.int32),
                    0,
                ),
                "int32_3d": (
                    cached_randn((2, 8, 64), dtype=torch.float16) > 0,
                    torch.randint(0, 1000, (2, 8, 64), dtype=torch.int32),
                    -1,
                ),
            },
        },
        ("test_to_dtype_op_map", "test_to_dtype_op_map"): {
            "param_sets": TO_DTYPE_OP_MAP_PARAMS_SETS,
        },
        ("test_to_dtype", "test_to_dtype_cpu"): {
            "param_sets": TO_DTYPE_OP_PARAMS_SETS,
        },
        ("test_round_trip_to_dtype", "test_round_trip_to_dtype_cpu"): {
            "ops_dict": {"add": torch.add},
            "param_sets": TO_DTYPE_OP_ROUND_TRIP_PARAMS_SETS,
        },
        # storage_offset support for graph-input placeholders, non-stick dims.
        # `slicer` runs after .to("spyre") and before compile, so the offset
        # lives on the placeholder itself, not an intra-graph slice.
        ("test_storage_offset_placeholder", "test_storage_offset_placeholder"): {
            "ops_dict": {
                "add": lambda x: x + x,
                "exp": torch.exp,
                # Asymmetric operands (one fresh clean buffer, one the
                # offset-bearing placeholder itself) -- regression coverage
                # for the _multi_arg_pointwise_layouts fallback path, which
                # doesn't get exercised by symmetric x+x at all.
                "add_asymmetric": lambda x: x.clone() + x,
            },
            "param_sets": {
                "2d_offset_dim0": (
                    lambda t: t[1:, :],
                    cached_randn((5, 128), differentiation="ph_2d_offset0"),
                ),
                "3d_offset_dim0": (
                    lambda t: t[1:, :, :],
                    cached_randn((5, 4, 128), differentiation="ph_3d_offset0"),
                ),
                "3d_offset_dim1": (
                    lambda t: t[:, 1:, :],
                    cached_randn((4, 5, 128), differentiation="ph_3d_offset1"),
                ),
                "3d_gap_dim1": (
                    # offset+gap: view [9,192,32] over base [9,256,32]
                    lambda t: t[:, 32:224, :],
                    cached_randn((9, 256, 32), differentiation="ph_3d_gap1"),
                ),
                # Transpose then slice on dim0 (non-stick). _base is the
                # pre-transpose tensor, so strides differ and this takes the
                # offset-only branch (permutation preserved, offset attached).
                "3d_transposed_then_offset_dim0": (
                    lambda t: t.transpose(0, 1)[1:, :, :],
                    cached_randn((5, 3, 128), differentiation="ph_3d_t01_sliced"),
                ),
            },
        },
        # Offset on a non-stick dim of a PADDED base -- row width 100 is not a
        # multiple of elem_in_stick, so each row pads to two sticks and the flat
        # offset 100 is a whole row. compute_coordinates now decomposes that
        # positionally, keeping the stick coordinate offset-free; before the fix
        # it leaked Mod(i1,64)+36 and the placeholder was rejected outright.
        #
        # Deliberately narrower than the group above -- compiled only, and only
        # layout-preserving ops -- because two unrelated defects still bound
        # this shape on current main. Neither is caused by the offset:
        #   - eager: every eager op on an offset view is cloned via
        #     spyre::copy_from_d2d, which rejects on the flat-offset heuristic
        #     `offset % elems_per_stick != 0` (100 % 64 = 36). Same
        #     padding-blind assumption this fix removes, in another location.
        #   - exp (and other ops that re-select the output layout): miscomputes
        #     or fails to compile on any padded-row fp16 tensor, including
        #     UNSLICED ones with no offset at all. Measured: (3,100) unsliced
        #     fails identically to (4,100)[1:, :], in both core counts.
        # x + x stays correct because it reuses the input layout verbatim.
        (
            "test_storage_offset_placeholder_padded_row",
            "test_storage_offset_placeholder_compiled_only",
        ): {
            "ops_dict": {"add": lambda x: x + x},
            "param_sets": {
                "2d_offset_dim0_nonstick_multiple": (
                    lambda t: t[1:, :],
                    cached_randn((4, 100), differentiation="ph_2d_offset0_nonstick"),
                ),
                # Same padded row, but dim0 IS a multiple of elem_in_stick, so
                # the leaked residual would have looked resolvable by a stick
                # move rather than rejected outright.
                "2d_offset_dim0_nonstick_multiple_alt_dim": (
                    lambda t: t[1:, :],
                    cached_randn((64, 100), differentiation="ph_2d_offset0_nsalt"),
                ),
            },
        },
        # Stick-dim offset at rank 1: no other dimension for the restickify
        # pass to move the stick to, so it can never be resolved.
        (
            "test_storage_offset_placeholder_stick_dim",
            "test_storage_offset_placeholder_stick_dim_rejected",
        ): {
            "param_sets": {
                "1d_offset": (
                    lambda t: t[3:],
                    cached_randn((259,), differentiation="ph_1d_offset"),
                ),
            },
        },
        # Stick-dim offsets, resolved by the restickify pass moving the stick
        # to another dimension.  Compiled only: eager materializes an offset
        # view through copy_from_d2d, whose flat offset % stick check is
        # unreliable for these shapes (#3798, #3264).
        #
        # x + x reuses the input layout verbatim and skips address generation,
        # so add_asym/clone/exp are the load-bearing ops here.
        (
            "test_storage_offset_placeholder_stick_dim_resolved",
            "test_storage_offset_placeholder_compiled_only",
        ): {
            "ops_dict": {
                "add_sym": lambda x: x + x,
                "add_asym": lambda x: x.clone() + x,
                "clone": torch.clone,
                "exp": torch.exp,
                "sum_stick": lambda x: torch.sum(x, dim=-1, keepdim=True),
                "amax_stick": lambda x: torch.amax(x, dim=-1, keepdim=False),
                "sum_dim0": lambda x: torch.sum(x, dim=0, keepdim=True),
                "amax_dim0": lambda x: torch.amax(x, dim=0, keepdim=False),
            },
            "param_sets": {
                "2d_off32": (
                    lambda t: t[:, 32:96],
                    cached_randn((128, 256), differentiation="ph_2d_off32"),
                ),
                "2d_off32_span128": (
                    lambda t: t[:, 32:160],
                    cached_randn((128, 256), differentiation="ph_2d_off32_s128"),
                ),
                "3d_off32": (
                    lambda t: t[:, :, 32:96],
                    cached_randn((128, 192, 256), differentiation="ph_3d_off32"),
                ),
                "3d_off32_span128": (
                    lambda t: t[:, :, 32:160],
                    cached_randn((128, 192, 256), differentiation="ph_3d_off32_s128"),
                ),
                # Only dim0 is a stick multiple, so the restickify must land
                # there; the mirrored shape below leaves only dim1.
                "3d_off32_dim0_alt": (
                    lambda t: t[:, :, 32:96],
                    cached_randn((128, 3, 256), differentiation="ph_3d_d0alt"),
                ),
                "3d_off32_dim1_alt": (
                    lambda t: t[:, :, 32:96],
                    cached_randn((2, 192, 256), differentiation="ph_3d_d1alt"),
                ),
                # dim0=5 is the only alternative and isn't a stick multiple,
                # so restickify padding has to grow it (5 -> 64).
                "2d_off1_unaligned_alt": (
                    lambda t: t[:, 1:],
                    cached_randn((5, 128), differentiation="ph_2d_last_offset"),
                ),
            },
        },
        # sum/amax over dim1, on the two shapes that isolate which dim the
        # restickify targets.  The wide (128,192,*) shapes are deliberately not
        # here: a 192-deep fp16 sum carries an error floor near 0.3 whatever
        # the offset -- the same reduction on an unsliced tensor is bit-
        # identical -- and their 16k outputs make a near-zero sum, where atol
        # sits below that floor, near-certain.
        (
            "test_storage_offset_placeholder_stick_dim_reduce_dim1",
            "test_storage_offset_placeholder_compiled_only",
        ): {
            "ops_dict": {
                "sum_dim1": lambda x: torch.sum(x, dim=1, keepdim=True),
                "amax_dim1": lambda x: torch.amax(x, dim=1, keepdim=False),
            },
            "param_sets": {
                "3d_off32_dim0_alt": (
                    lambda t: t[:, :, 32:96],
                    cached_randn((128, 3, 256), differentiation="ph_3d_d0alt_r1"),
                ),
                "3d_off32_dim1_alt": (
                    lambda t: t[:, :, 32:96],
                    cached_randn((2, 192, 256), differentiation="ph_3d_d1alt_r1"),
                ),
            },
        },
        # Stick-dim offset on a PADDED base (row width 100 is not a stick
        # multiple), so the offset decomposition and the stick move have to
        # work together.  Layout-preserving ops only: exp miscomputes on any
        # padded-row fp16 tensor, sliced or not (#3799).
        (
            "test_storage_offset_placeholder_stick_dim_padded",
            "test_storage_offset_placeholder_compiled_only",
        ): {
            "ops_dict": {
                "add_sym": lambda x: x + x,
                "add_asym": lambda x: x.clone() + x,
                "clone": torch.clone,
            },
            "param_sets": {
                "2d_off1_padded": (
                    lambda t: t[:, 1:],
                    cached_randn((5, 100), differentiation="ph_2d_off1_padded"),
                ),
            },
        },
        # Stick dim, aligned offset (multiple of 64): works without Step 2,
        # since Mod(c+64, 64) simplifies to Mod(c, 64).
        (
            "test_storage_offset_placeholder_stick_dim_aligned",
            "test_storage_offset_placeholder",
        ): {
            "ops_dict": {
                "add": lambda x: x + x,
                "exp": torch.exp,
                # Asymmetric operands (one fresh clean buffer, one the
                # offset-bearing placeholder itself) -- regression coverage
                # for the _multi_arg_pointwise_layouts fallback path, which
                # doesn't get exercised by symmetric x+x at all.
                "add_asymmetric": lambda x: x.clone() + x,
            },
            "param_sets": {
                "2d_aligned_stick_offset": (
                    lambda t: t[:, 64:],
                    cached_randn((5, 128), differentiation="ph_2d_aligned_stick"),
                ),
            },
        },
        ("test_round_trip_to_dtype_copy", "test_round_trip_to_dtype_copy_cpu"): {
            "param_sets": TO_DTYPE_OP_ROUND_TRIP_PARAMS_SETS,
        },
        (
            "test_round_trip_to_dtype_implicit",
            "test_round_trip_to_dtype_implicit_cpu",
        ): {
            "ops_dict": {"add": torch.add},
            "param_sets": TO_DTYPE_OP_ROUND_TRIP_PARAMS_SETS,
        },
        (
            "test_reduction_with_to_dtype",
            "test_reduction_with_to_dtype_cpu",
        ): {
            "ops_dict": {"sum": torch.sum},
            "param_sets": TO_DTYPE_REDUCTION_PARAMS_SETS,
        },
        (
            "test_reduction_with_to_dtype_round_trip",
            "test_reduction_with_to_dtype_round_trip_cpu",
        ): {
            "ops_dict": {"sum": torch.sum},
            "param_sets": TO_DTYPE_REDUCTION_ROUND_TRIP_PARAMS_SETS,
        },
        # EA propagation through reduction ops (#5553).
        #
        # Two staggered EA cases × two reduction directions (10 combinations
        # from the table in docs/source/compiler/element_arrangement.md):
        #
        # DL16_TO_FP32 input: fp16 upcast to fp32 in-graph (x.to(fp32)).
        # Case A: reduce stick → stagger consumed → STANDARD output.
        # Case B: reduce non-stick → stagger preserved → DL16_TO_FP32 output;
        #         D2H restore (#5484) must un-shuffle the elements correctly.
        (
            "test_ea_reduction_dl16tofp32",
            "test_ea_reduction_dl16tofp32_cpu",
        ): {
            "ops_dict": {
                "sum": torch.sum,
                "amax": torch.amax,
            },
            "param_sets": {
                # Case A: reduce stick dim → STANDARD output
                "2d_stick": (-1, cached_randn((8, 128), dtype=torch.float16)),
                "3d_stick": (-1, cached_randn((4, 8, 128), dtype=torch.float16)),
                # Case B: reduce non-stick dim → DL16_TO_FP32 output
                "2d_dim0": (0, cached_randn((8, 128), dtype=torch.float16)),
                "3d_dim0": (0, cached_randn((4, 8, 128), dtype=torch.float16)),
                "3d_dim1": (1, cached_randn((4, 8, 128), dtype=torch.float16)),
                # Several dims at once: reducing the stick dim among them gives a
                # STANDARD output, reducing only non-stick dims keeps the EA.
                "3d_dims01": ((0, 1), cached_randn((4, 8, 128), dtype=torch.float16)),
                "3d_dims12": ((1, 2), cached_randn((4, 8, 128), dtype=torch.float16)),
                "3d_dims02": ((0, 2), cached_randn((4, 8, 128), dtype=torch.float16)),
            },
        },
        # FP32_TO_DL16 input: fp32 downcast to fp16 in-graph (x.to(fp16)).
        # Case A: reduce stick → stagger consumed → STANDARD output.
        # Case B: reduce non-stick → stagger preserved → FP32_TO_DL16 output;
        #         D2H restore (#5484) must un-shuffle the elements correctly.
        (
            "test_ea_reduction_fp32todl16",
            "test_ea_reduction_fp32todl16_cpu",
        ): {
            "ops_dict": {
                "sum": torch.sum,
                "amax": torch.amax,
            },
            "param_sets": {
                # Case A: reduce stick dim → STANDARD output
                "2d_stick": (-1, cached_randn((8, 128), dtype=torch.float32)),
                "3d_stick": (-1, cached_randn((4, 8, 128), dtype=torch.float32)),
                # Case B: reduce non-stick dim → FP32_TO_DL16 output
                "2d_dim0": (0, cached_randn((8, 128), dtype=torch.float32)),
                "3d_dim0": (0, cached_randn((4, 8, 128), dtype=torch.float32)),
                "3d_dim1": (1, cached_randn((4, 8, 128), dtype=torch.float32)),
                # Several dims at once, as for DL16_TO_FP32 above.
                "3d_dims01": ((0, 1), cached_randn((4, 8, 128), dtype=torch.float32)),
                "3d_dims12": ((1, 2), cached_randn((4, 8, 128), dtype=torch.float32)),
                "3d_dims02": ((0, 2), cached_randn((4, 8, 128), dtype=torch.float32)),
            },
        },
        # Case A row 4/5 and Case B row 4/5: staggered EA with stick on a
        # non-trailing dim.  softmax(dim=0) forces the stick onto dim=0,
        # then a second reduction exercises both reduce directions.
        #
        # DL16_TO_FP32 (non-stick dim): fp16 → fp32 softmax along dim=0.
        # Case A (reduce stick dim=0): order-independent → STANDARD output.
        # Case B (reduce non-stick dim=-1): intra-stick preserved → DL16_TO_FP32 output.
        (
            "test_ea_reduction_dl16tofp32_nonstick",
            "test_ea_reduction_dl16tofp32_nonstick_cpu",
        ): {
            "ops_dict": {
                "sum": torch.sum,
                "amax": torch.amax,
            },
            "param_sets": {
                # Case A: reduce stick dim (dim=0) → STANDARD output
                "2d_reduce_stick": (0, cached_randn((8, 128), dtype=torch.float16)),
                "3d_reduce_stick": (0, cached_randn((4, 8, 128), dtype=torch.float16)),
                # Case B: reduce non-stick dim (dim=-1) → DL16_TO_FP32 output
                "2d_reduce_nonstick": (-1, cached_randn((8, 128), dtype=torch.float16)),
                "3d_reduce_nonstick": (
                    -1,
                    cached_randn((4, 8, 128), dtype=torch.float16),
                ),
            },
        },
        # FP32_TO_DL16 (non-stick dim): fp32 → fp16 softmax along dim=0.
        # Case A (reduce stick dim=0): order-independent → STANDARD output.
        # Case B (reduce non-stick dim=-1): intra-stick preserved → FP32_TO_DL16 output.
        (
            "test_ea_reduction_fp32todl16_nonstick",
            "test_ea_reduction_fp32todl16_nonstick_cpu",
        ): {
            "ops_dict": {
                "sum": torch.sum,
                "amax": torch.amax,
            },
            "param_sets": {
                # Case A: reduce stick dim (dim=0) → STANDARD output
                "2d_reduce_stick": (0, cached_randn((8, 128), dtype=torch.float32)),
                "3d_reduce_stick": (0, cached_randn((4, 8, 128), dtype=torch.float32)),
                # Case B: reduce non-stick dim (dim=-1) → FP32_TO_DL16 output
                "2d_reduce_nonstick": (-1, cached_randn((8, 128), dtype=torch.float32)),
                "3d_reduce_nonstick": (
                    -1,
                    cached_randn((4, 8, 128), dtype=torch.float32),
                ),
            },
        },
        # A non-stick reduction of a DL16_TO_FP32 value, then a pointwise op with a
        # STANDARD operand. The sum is tagged DL16_TO_FP32 (#5553), so the add mixes
        # EAs; de-staggering it first is #5495's insert_ea_shuffle. Until #5495
        # lands, the add reads the staggered sum as STANDARD and returns permuted
        # values with no error.
        (
            "test_ea_reduction_dl16tofp32_then_standard_add",
            "test_ea_reduction_dl16tofp32_then_standard_add_cpu",
        ): {
            "param_sets": {
                "sum_dim0": (
                    cached_randn((64, 128), dtype=torch.float16),
                    cached_randn((128,), dtype=torch.float32),
                ),
            },
        },
        # A mean pool over each sequence's tokens: the staggered sum is divided by a
        # per-sequence fp32 length broadcast across the stick dim, then cast back.
        (
            "test_ea_reduction_dl16tofp32_mean_pool",
            "test_ea_reduction_dl16tofp32_mean_pool_cpu",
        ): {
            "param_sets": {
                "2x64x384": (
                    cached_randn((2, 64, 384), dtype=torch.float16),
                    torch.tensor([[5.0], [64.0]], dtype=torch.float32),
                ),
                "4x8x128": (
                    cached_randn((4, 8, 128), dtype=torch.float16),
                    torch.tensor([[1.0], [3.0], [8.0], [8.0]], dtype=torch.float32),
                ),
            },
        },
        (
            "test_round_trip_to_dtype_mixed_ea_broadcast",
            "test_round_trip_to_dtype_mixed_ea_broadcast_cpu",
        ): {
            "ops_dict": {"add": torch.add},
            # Positive complement to the INVALID set: mixed-EA IS supported when
            # the STANDARD operand broadcasts at the stick dim (stick size 1).
            "param_sets": TO_DTYPE_OP_MIXED_EA_BROADCAST_PARAMS_SETS,
        },
        ("test_add_constant", "test_add_constant_cpu"): {
            "ops_dict": {"add": torch.add},
            "param_sets": {
                "1d_fp16_4": (cached_randn((4), dtype=torch.float16),),
                "2d_fp16_4x64": (cached_randn((4, 64), dtype=torch.float16),),
                "3d_fp16_2x4x16": (cached_randn((2, 4, 16), dtype=torch.float16),),
                "4d_fp16_2x4x16": (cached_randn((2, 4, 16, 64), dtype=torch.float16),),
            },
        },
        ("test_conv2d", "test_conv2d_cpu"): {
            "param_sets": {
                # Patch-embed conv with bias: stride-16 kernel gives a sub-stick
                # spatial output (W_out == 8 < 64) whose flat H_out*W_out == 64 is
                # stick-aligned. Regression for the bias broadcast layout bug --
                # every other case below uses bias=None.
                "1x6x128_patch16_bias": (
                    cached_randn((1, 6, 128, 128)),
                    cached_randn((64, 6, 16, 16)),
                    cached_randn((64,)),
                    (0, 0),
                    (16, 16),
                    1,
                ),
                "1x3x32_ksize3_no_pad": (
                    cached_randn((1, 3, 32, 32)),
                    cached_randn((16, 3, 3, 3)),
                    None,
                    (0, 0),
                    (1, 1),
                    1,
                ),
                "1x3x64_ksize3_pad1": (
                    cached_randn((1, 3, 64, 64)),
                    cached_randn((16, 3, 3, 3)),
                    None,
                    (1, 1),
                    (1, 1),
                    1,
                ),
                "2x3x32_ksize1": (
                    cached_randn((2, 3, 32, 32)),
                    cached_randn((8, 3, 1, 1)),
                    None,
                    (0, 0),
                    (1, 1),
                    1,
                ),
                "1x16x64_ksize3_pad1": (
                    cached_randn((1, 16, 64, 64)),
                    cached_randn((32, 16, 3, 3)),
                    None,
                    (1, 1),
                    (1, 1),
                    1,
                ),
                "mistral_model": (
                    cached_randn((1, 3, 392, 532)),
                    cached_randn((1024, 3, 14, 14)),
                    None,
                    (0, 0),
                    (1, 1),
                    1,
                ),
                "2x32_ksize1_stride2": (
                    cached_randn((2, 32, 64, 64)),
                    cached_randn((16, 32, 1, 1)),
                    None,
                    (0, 0),
                    (2, 2),
                    1,
                ),
                "1x3x128_ksize5": (
                    cached_randn((1, 3, 128, 128)),
                    cached_randn((8, 3, 5, 5)),
                    None,
                    (2, 2),
                    (1, 1),
                    1,
                ),
                # Genuinely grouped (non-depthwise) conv2d: groups=2 with
                # C_in=16 -> C_in_per_group=8 and C_out=32 -> C_out_per_group=16.
                # Since C_in != groups (not depthwise) and groups != 1, this
                # rides conv2d_via_bmm_decomp's im2col+matmul branch as one
                # dense conv with a block-diagonal weight, the path that
                # "can also handle groups != 1".
                "1x16x32_ksize3_groups2": (
                    cached_randn((1, 16, 32, 32)),
                    cached_randn((32, 8, 3, 3)),
                    None,
                    (1, 1),
                    (1, 1),
                    2,
                ),
                # Strided conv whose windows do not cover the input exactly
                # (33 and 31 rows/columns at stride 2), with bias.
                "2x64x33x31_ksize3_stride2_pad1_bias": (
                    cached_randn((2, 64, 33, 31)),
                    cached_randn((96, 64, 3, 3)),
                    cached_randn((96,)),
                    (1, 1),
                    (2, 2),
                    1,
                ),
                # Unequal kernel and stride per axis.
                "1x64x16x16_ksize2x3_stride2x1_bias": (
                    cached_randn((1, 64, 16, 16)),
                    cached_randn((64, 64, 2, 3)),
                    cached_randn((64,)),
                    (0, 1),
                    (2, 1),
                    1,
                ),
                # H == 1 (a conv1d as conv2d): the im2col gathers its taps
                # channel-last rather than through an H stick.
                "2x16x1x64_ksize1x3_pad_bias": (
                    cached_randn((2, 16, 1, 64)),
                    cached_randn((32, 16, 1, 3)),
                    cached_randn((32,)),
                    (0, 1),
                    (1, 1),
                    1,
                ),
                # H == 1 with K (2 taps x 64 channels) and C_out both more than
                # one stick: the matmul weight must be one K dim, not (K_w, C).
                "1x3x1x64_ksize1x2_cout128": (
                    cached_randn((1, 3, 1, 64)),
                    cached_randn((128, 3, 1, 2)),
                    None,
                    (0, 0),
                    (1, 1),
                    1,
                ),
                # The same with H > 1: K_w * C = 128 is whole sticks, so the K
                # pad is dropped and, with kH == 1, the weight is still a view.
                "1x64x4x64_ksize1x2_cout128": (
                    cached_randn((1, 64, 4, 64)),
                    cached_randn((128, 64, 1, 2)),
                    None,
                    (0, 0),
                    (1, 1),
                    1,
                ),
            },
        },
        # conv_transpose1d/2d via conv_transpose2d_via_matmul_col2im: one
        # channel-last matmul plus an on-device col2im (shifted, summed slabs).
        # Params: (x, weight[C_in, C_out, kH, kW], bias, stride, padding,
        # output_padding, dilation, groups). Weights are scaled by 0.1 so the
        # output stays O(1) at a C_in*taps contraction of up to 64*9.
        ("test_conv_transpose", "test_conv_transpose_base"): {
            "param_sets": {
                # k == s: one slab, the col2im is a pure depth-to-space (UNet).
                "k2s2": (
                    cached_randn((1, 64, 16, 16)),
                    cached_randn((64, 64, 2, 2), scale=0.1),
                    None,
                    (2, 2),
                    (0, 0),
                    (0, 0),
                    (1, 1),
                    1,
                ),
                "k2s2_n2_bias": (
                    cached_randn((2, 128, 8, 8)),
                    cached_randn((128, 64, 2, 2), scale=0.1),
                    cached_randn((64,)),
                    (2, 2),
                    (0, 0),
                    (0, 0),
                    (1, 1),
                    1,
                ),
                # Partial-stick C_in and C_out are zero-padded to a stick.
                "k2s2_cin48_cout32": (
                    cached_randn((1, 48, 16, 16)),
                    cached_randn((48, 32, 2, 2), scale=0.1),
                    None,
                    (2, 2),
                    (0, 0),
                    (0, 0),
                    (1, 1),
                    1,
                ),
                # A lone slab with a crop (padding == s).
                "k2s2_pad2": (
                    cached_randn((1, 64, 16, 16)),
                    cached_randn((64, 64, 2, 2), scale=0.1),
                    None,
                    (2, 2),
                    (2, 2),
                    (0, 0),
                    (1, 1),
                    1,
                ),
                # k < s: missing phases are zero.
                "k1s2_outpad1": (
                    cached_randn((1, 64, 16, 16)),
                    cached_randn((64, 64, 1, 1), scale=0.1),
                    None,
                    (2, 2),
                    (0, 0),
                    (1, 1),
                    (1, 1),
                    1,
                ),
                # k > s: overlapping taps, summed shifted slabs.
                "k3s2_pad1_outpad1": (
                    cached_randn((1, 64, 16, 16)),
                    cached_randn((64, 64, 3, 3), scale=0.1),
                    None,
                    (2, 2),
                    (1, 1),
                    (1, 1),
                    (1, 1),
                    1,
                ),
                "k3s2_cout32_bias": (
                    cached_randn((1, 64, 16, 16)),
                    cached_randn((64, 32, 3, 3), scale=0.1),
                    cached_randn((32,)),
                    (2, 2),
                    (1, 1),
                    (1, 1),
                    (1, 1),
                    1,
                ),
                # DCGAN / VAE-decoder upsampling block.
                "k4s2_pad1_n2_bias": (
                    cached_randn((2, 64, 8, 12)),
                    cached_randn((64, 128, 4, 4), scale=0.1),
                    cached_randn((128,)),
                    (2, 2),
                    (1, 1),
                    (0, 0),
                    (1, 1),
                    1,
                ),
                # Even crop start (pad 2): regression for the fused-dim offset
                # in normalize_coordinates.
                "k5s2_pad2_outpad1": (
                    cached_randn((1, 64, 16, 16)),
                    cached_randn((64, 64, 5, 5), scale=0.1),
                    None,
                    (2, 2),
                    (2, 2),
                    (1, 1),
                    (1, 1),
                    1,
                ),
                "k3s1_pad1": (
                    cached_randn((1, 64, 16, 16)),
                    cached_randn((64, 64, 3, 3), scale=0.1),
                    None,
                    (1, 1),
                    (1, 1),
                    (0, 0),
                    (1, 1),
                    1,
                ),
                "k3s2_dil2": (
                    cached_randn((1, 64, 16, 16)),
                    cached_randn((64, 64, 3, 3), scale=0.1),
                    None,
                    (2, 2),
                    (2, 2),
                    (1, 1),
                    (2, 2),
                    1,
                ),
                "k2x3_s2x1_pad0x1": (
                    cached_randn((1, 64, 16, 16)),
                    cached_randn((64, 64, 2, 3), scale=0.1),
                    None,
                    (2, 1),
                    (0, 1),
                    (0, 0),
                    (1, 1),
                    1,
                ),
                # Unit W: the input's default stick is on the size-1 W dim (a
                # sparse layout), which the decomposition pads away.
                "w1_k2x1": (
                    cached_randn((1, 64, 8, 1)),
                    cached_randn((64, 64, 2, 1), scale=0.1),
                    None,
                    (1, 1),
                    (0, 0),
                    (0, 0),
                    (1, 1),
                    1,
                ),
                # Unit H with an odd crop: H_out == s, so the crop is a slice
                # of length s at an odd start on a merged (H, s) dim, which
                # compute_coordinates used to place on the inner dim alone.
                "h1_k3s2_pad1_outpad1": (
                    cached_randn((1, 64, 1, 8)),
                    cached_randn((64, 64, 3, 3), scale=0.1),
                    None,
                    (2, 2),
                    (1, 1),
                    (1, 1),
                    (1, 1),
                    1,
                ),
                "w1_k2s2_cin32": (
                    cached_randn((1, 32, 8, 1)),
                    cached_randn((32, 48, 2, 2), scale=0.1),
                    None,
                    (2, 2),
                    (0, 0),
                    (0, 0),
                    (1, 1),
                    1,
                ),
                "1d_k4s2_pad1_bias": (
                    cached_randn((2, 64, 32)),
                    cached_randn((64, 64, 4), scale=0.1),
                    cached_randn((64,)),
                    (2,),
                    (1,),
                    (0,),
                    (1,),
                    1,
                ),
                "k2s2_groups2": (
                    cached_randn((1, 64, 8, 8)),
                    cached_randn((64, 32, 2, 2), scale=0.1),
                    None,
                    (2, 2),
                    (0, 0),
                    (0, 0),
                    (1, 1),
                    2,
                ),
            },
            # TODO: grouped conv_transpose is a missing feature (a batched
            # matmul over the groups); when it lands this becomes a positive case.
            "expect_raise": {"k2s2_groups2": "groups != 1 is not supported"},
        },
        # conv_transpose2d_via_matmul_col2im's banding, forced on small shapes
        # by lowering _CONV_IM2COL_BAND_BYTES (real shapes need > 64 MiB). For
        # 2x64x8x8 -> k4 s2 p1 each (image, output channel) needs 2048 bytes
        # (the cols matmul output, 8*8*4*4 fp16), so 2 images x 1 stick is
        # 262144 bytes and 1 image x 1 stick is 131072. Params as in
        # test_conv_transpose, plus the band limit.
        ("test_conv_transpose_banded", "test_conv_transpose_banded_base"): {
            "param_sets": {
                # Two 64-channel bands, all images in each, concatenated on C.
                "channel_bands": (
                    cached_randn((2, 64, 8, 8)),
                    cached_randn((64, 128, 4, 4), scale=0.1),
                    None,
                    (2, 2),
                    (1, 1),
                    (0, 0),
                    (1, 1),
                    1,
                    262144,
                ),
                # One image x one stick per band (2 x 2 bands); C_out = 96 is
                # padded to two sticks and cropped after the concat.
                "image_and_channel_bands_cout96_bias": (
                    cached_randn((2, 64, 8, 8)),
                    cached_randn((64, 96, 4, 4), scale=0.1),
                    cached_randn((96,)),
                    (2, 2),
                    (1, 1),
                    (0, 0),
                    (1, 1),
                    1,
                    131072,
                ),
                # k == s (one slab per band): 1x64x16x16 also needs 2048 bytes
                # per (image, channel), so 131072 gives two channel bands.
                "channel_bands_k2s2": (
                    cached_randn((1, 64, 16, 16)),
                    cached_randn((64, 128, 2, 2), scale=0.1),
                    None,
                    (2, 2),
                    (0, 0),
                    (0, 0),
                    (1, 1),
                    1,
                    131072,
                ),
                # Even one image x one stick exceeds the limit: rejected.
                "too_large": (
                    cached_randn((1, 64, 8, 8)),
                    cached_randn((64, 64, 4, 4), scale=0.1),
                    None,
                    (2, 2),
                    (1, 1),
                    (0, 0),
                    (1, 1),
                    1,
                    1024,
                ),
            },
            "expect_raise": {"too_large": "over the 1024-byte band limit"},
        },
        ("test_dwise_conv2d", "test_dwise_conv2d_cpu"): {
            # Non-zero padding lowers on the direct depthwise path: the pad is
            # not materialized (the input stays unpadded in HBM; the backend
            # fills the LX pad lanes on chip via "padded_nozeropad").  8x64_
            # ksize3_pad1 was a passing test_conv2d case before depthwise gained
            # its own lowering, then an expect_raise while padding was
            # unsupported there, and is a positive case again.
            "param_sets": {
                "1x64_ksize3": (
                    cached_randn((1, 64, 32, 32)),
                    cached_randn((64, 1, 3, 3)),
                    None,
                    (0, 0),
                    (1, 1),
                    64,
                    [[32, 32, 1, 1, 64], [3, 3, 1, 1, 64]],
                    [[32, 1, 0, 65536, 1024], [1, 3, 0, 9, 9]],
                ),
                # Same shape/layouts as 1x64_ksize3, padding=(1, 1): the input
                # stays unpadded in HBM, so its device layout is unchanged.
                "1x64_ksize3_pad1": (
                    cached_randn((1, 64, 32, 32)),
                    cached_randn((64, 1, 3, 3)),
                    None,
                    (1, 1),
                    (1, 1),
                    64,
                    [[32, 32, 1, 1, 64], [3, 3, 1, 1, 64]],
                    [[32, 1, 0, 65536, 1024], [1, 3, 0, 9, 9]],
                ),
                "2x64_ksize5_stride2": (
                    cached_randn((2, 64, 32, 32)),
                    cached_randn((64, 1, 5, 5)),
                    None,
                    (0, 0),
                    (2, 2),
                    64,
                    [[32, 32, 1, 2, 64], [5, 5, 1, 1, 64]],
                    [[32, 1, 0, 65536, 1024], [1, 5, 0, 25, 25]],
                ),
                "8x64_ksize3": (
                    cached_randn((8, 64, 128, 128)),
                    cached_randn((64, 1, 3, 3)),
                    None,
                    (0, 0),
                    (1, 1),
                    64,
                    [[128, 128, 1, 8, 64], [3, 3, 1, 1, 64]],
                    [[128, 1, 0, 1048576, 16384], [1, 3, 0, 9, 9]],
                ),
                # Same shape/layouts as 8x64_ksize3, padding=(1, 1).  The layouts
                # are inherited from the zero-padding case: the input stays
                # unpadded in HBM, so its device layout is unchanged by the pad.
                "8x64_ksize3_pad1": (
                    cached_randn((8, 64, 128, 128)),
                    cached_randn((64, 1, 3, 3)),
                    None,
                    (1, 1),
                    (1, 1),
                    64,
                    [[128, 128, 1, 8, 64], [3, 3, 1, 1, 64]],
                    [[128, 1, 0, 1048576, 16384], [1, 3, 0, 9, 9]],
                ),
                "1x3x64_ksize3": (
                    cached_randn((1, 3, 64, 64)),
                    cached_randn((3, 1, 3, 3)),
                    None,
                    (0, 0),
                    (1, 1),
                    3,
                    [[64, 64, 1, 1, 64], [3, 3, 1, 1, 64]],
                    [[64, 1, 0, 12288, 4096], [1, 3, 0, 9, 9]],
                ),
                # C == 1 (single-channel depthwise), strided.  The activation's
                # channel axis is size 1, so its device stick is degenerate (stick
                # stride -1) and its stick coordinate collapses to the constant 0.
                # Covers layout propagation when no output dim can be matched to
                # the stick from the activation's coordinates.
                "8x1_ksize3_stride2": (
                    cached_randn((8, 1, 128, 128)),
                    cached_randn((1, 1, 3, 3)),
                    None,
                    (0, 0),
                    (2, 2),
                    1,
                    [[128, 128, 1, 8, 64], [3, 3, 1, 1, 64]],
                    [[128, 1, 0, 16384, 0], [1, 3, 0, 9, 0]],
                ),
                "1x3x64_ksize_1x3": (
                    cached_randn((1, 3, 64, 64)),
                    cached_randn((3, 1, 1, 3)),
                    None,
                    (0, 0),
                    (1, 1),
                    3,
                    [[64, 64, 1, 1, 64], [3, 1, 1, 1, 64]],
                    [[64, 1, 0, 12288, 4096], [1, 3, 0, 3, 3]],
                ),
                "1x3x64_ksize_3x1": (
                    cached_randn((1, 3, 64, 64)),
                    cached_randn((3, 1, 3, 1)),
                    None,
                    (0, 0),
                    (1, 1),
                    3,
                    [[64, 64, 1, 1, 64], [1, 3, 1, 1, 64]],
                    [[64, 1, 0, 12288, 4096], [1, 1, 0, 3, 3]],
                ),
                "1x3x64x1_ksize_3x1": (
                    cached_randn((1, 3, 64, 1)),
                    cached_randn((3, 1, 3, 1)),
                    None,
                    (0, 0),
                    (1, 1),
                    3,
                    [[1, 64, 1, 1, 64], [1, 3, 1, 1, 64]],
                    [[1, 1, 0, 192, 64], [1, 1, 0, 3, 3]],
                ),
                "1x3x64x1_ksize_1x1": (
                    cached_randn((1, 3, 64, 1)),
                    cached_randn((3, 1, 1, 1)),
                    None,
                    (0, 0),
                    (1, 1),
                    3,
                    [[1, 64, 1, 1, 64], [1, 1, 1, 1, 64]],
                    [[1, 1, 0, 192, 64], [1, 1, 0, 1, 1]],
                ),
                "2x3x32_ksize1": (
                    cached_randn((2, 3, 32, 32)),
                    cached_randn((3, 1, 1, 1)),
                    None,
                    (0, 0),
                    (1, 1),
                    3,
                    [[32, 32, 1, 2, 64], [1, 1, 1, 1, 64]],
                    [[32, 1, 0, 3072, 1024], [1, 1, 0, 1, 1]],
                ),
                "1x16x64_ksize3": (
                    cached_randn((1, 16, 64, 64)),
                    cached_randn((16, 1, 3, 3)),
                    None,
                    (0, 0),
                    (1, 1),
                    16,
                    [[64, 64, 1, 1, 64], [3, 3, 1, 1, 64]],
                    [[64, 1, 0, 65536, 4096], [1, 3, 0, 9, 9]],
                ),
                "2x32_ksize1_stride2": (
                    cached_randn((2, 32, 64, 64)),
                    cached_randn((32, 1, 1, 1)),
                    None,
                    (0, 0),
                    (2, 2),
                    32,
                    [[64, 64, 1, 2, 64], [1, 1, 1, 1, 64]],
                    [[64, 1, 0, 131072, 4096], [1, 1, 0, 1, 1]],
                ),
                "1x3x128_ksize5": (
                    cached_randn((1, 3, 128, 128)),
                    cached_randn((3, 1, 5, 5)),
                    None,
                    (0, 0),
                    (1, 1),
                    3,
                    [[128, 128, 1, 1, 64], [5, 5, 1, 1, 64]],
                    [[128, 1, 0, 49152, 16384], [1, 5, 0, 25, 25]],
                ),
                # With bias, conv2d_with_bias decomposes to spyre.conv2d + add, so
                # the depthwise output is an intermediate the add reads rather than
                # the graph output -- the path on which LX planning can pin it.
                # Every case above has bias=None, so none of them exercise it.
                "1x64_ksize3_bias": (
                    cached_randn((1, 64, 32, 32)),
                    cached_randn((64, 1, 3, 3)),
                    cached_randn((64,)),
                    (0, 0),
                    (1, 1),
                    64,
                    [[32, 32, 1, 1, 64], [3, 3, 1, 1, 64]],
                    [[32, 1, 0, 65536, 1024], [1, 3, 0, 9, 9]],
                ),
                "2x32_ksize1_stride2_bias": (
                    cached_randn((2, 32, 64, 64)),
                    cached_randn((32, 1, 1, 1)),
                    cached_randn((32,)),
                    (0, 0),
                    (2, 2),
                    32,
                    [[64, 64, 1, 2, 64], [1, 1, 1, 1, 64]],
                    [[64, 1, 0, 131072, 4096], [1, 1, 0, 1, 1]],
                ),
            },
        },
        ("test_conv1d", "test_conv1d_cpu"): {
            "param_sets": {
                "1x6x128_patch16_bias": (
                    cached_randn((1, 6, 128)),
                    cached_randn((64, 6, 16)),
                    cached_randn((64,)),
                    0,
                    16,
                    1,
                ),
                "1x3x32_ksize3_no_pad": (
                    cached_randn((1, 3, 32)),
                    cached_randn((16, 3, 3)),
                    None,
                    0,
                    1,
                    1,
                ),
                "1x3x64_ksize3_pad1": (
                    cached_randn((1, 3, 64)),
                    cached_randn((16, 3, 3)),
                    None,
                    1,
                    1,
                    1,
                ),
                "2x3x32_ksize1": (
                    cached_randn((2, 3, 32)),
                    cached_randn((8, 3, 1)),
                    None,
                    0,
                    1,
                    1,
                ),
                "1x16x64_ksize3_pad1": (
                    cached_randn((1, 16, 64)),
                    cached_randn((32, 16, 3)),
                    None,
                    1,
                    1,
                    1,
                ),
                "mistral_model": (
                    cached_randn((1, 3, 532)),
                    cached_randn((1024, 3, 14)),
                    None,
                    0,
                    1,
                    1,
                ),
                "2x32_ksize1_stride2": (
                    cached_randn((2, 32, 64)),
                    cached_randn((16, 32, 1)),
                    None,
                    0,
                    2,
                    1,
                ),
                "1x3x128_ksize5": (
                    cached_randn((1, 3, 128)),
                    cached_randn((8, 3, 5)),
                    None,
                    2,
                    1,
                    1,
                ),
            },
        },
        ("test_dwise_conv1d", "test_dwise_conv1d_cpu"): {
            # Non-zero padding lowers on the direct depthwise path, as for
            # test_dwise_conv2d (a depthwise conv1d lowers through the same
            # spyre.conv2d): the input stays unpadded in HBM and the backend
            # fills the LX pad lanes on chip.
            "param_sets": {
                "1x64_ksize3": (
                    cached_randn((1, 64, 32)),
                    cached_randn((64, 1, 3)),
                    None,
                    0,
                    1,
                    64,
                    [[32, 1, 1, 64], [3, 1, 1, 64]],
                    [[1, 0, 2048, 32], [1, 0, 3, 3]],
                ),
                "8x64_ksize3": (
                    cached_randn((8, 64, 128)),
                    cached_randn((64, 1, 3)),
                    None,
                    0,
                    1,
                    64,
                    [[128, 1, 8, 64], [3, 1, 1, 64]],
                    [[1, 0, 8192, 128], [1, 0, 3, 3]],
                ),
                # Same shape/layouts as 8x64_ksize3, padding=1.  The layouts are
                # inherited from the zero-padding case: the input stays unpadded
                # in HBM, so its device layout is unchanged by the pad.
                "8x64_ksize3_pad1": (
                    cached_randn((8, 64, 128)),
                    cached_randn((64, 1, 3)),
                    None,
                    1,
                    1,
                    64,
                    [[128, 1, 8, 64], [3, 1, 1, 64]],
                    [[1, 0, 8192, 128], [1, 0, 3, 3]],
                ),
                # The Conformer convolution module's geometry (kernel 9, padding
                # 4, groups = channels) at a one-stick channel count; the exact
                # issue-#6924 shape [1, 1024, 128] is exercised by the issue's
                # repro script with compiler-propagated layouts.
                "1x64x128_ksize9_pad4": (
                    cached_randn((1, 64, 128)),
                    cached_randn((64, 1, 9)),
                    None,
                    4,
                    1,
                    64,
                    [[128, 1, 1, 64], [9, 1, 1, 64]],
                    [[1, 0, 8192, 128], [1, 0, 9, 9]],
                ),
                # Multi-stick channels under padding (C=128 = 2 channel
                # sticks): the channel dim must stay unsplit while padded
                # (padded_conv_spatial_blocked_vars) -- a channel-split padded
                # conv reads its input slice from the wrong HBM address on
                # every core past the first.  The weight arrives with the
                # kernel in the stick ([128, 1, 1, 64]) and is restickified.
                "1x128x128_ksize3_pad1": (
                    cached_randn((1, 128, 128)),
                    cached_randn((128, 1, 3)),
                    None,
                    1,
                    1,
                    128,
                    [[128, 2, 1, 64], [128, 1, 1, 64]],
                    [[1, 8192, 0, 128], [3, 3, 0, 1]],
                ),
                "1x3x64_ksize3": (
                    cached_randn((1, 3, 64)),
                    cached_randn((3, 1, 3)),
                    None,
                    0,
                    1,
                    3,
                    [[64, 1, 1, 64], [3, 1, 1, 64]],
                    [[1, 0, 4096, 64], [1, 0, 3, 3]],
                ),
                "1x3x64_ksize_1": (
                    cached_randn((1, 3, 64)),
                    cached_randn((3, 1, 1)),
                    None,
                    0,
                    1,
                    3,
                    [[64, 1, 1, 64], [1, 1, 1, 64]],
                    [[1, 0, 192, 64], [1, 0, 1, 1]],
                ),
                "2x3x32_ksize1": (
                    cached_randn((2, 3, 32)),
                    cached_randn((3, 1, 1)),
                    None,
                    0,
                    1,
                    3,
                    [[32, 1, 2, 64], [1, 1, 1, 64]],
                    [[1, 0, 96, 32], [1, 0, 1, 1]],
                ),
                "1x16x64_ksize3": (
                    cached_randn((1, 16, 64)),
                    cached_randn((16, 1, 3)),
                    None,
                    0,
                    1,
                    16,
                    [[64, 1, 1, 64], [3, 1, 1, 64]],
                    [[1, 0, 1024, 64], [1, 0, 3, 3]],
                ),
                "2x32_ksize1_stride2": (
                    cached_randn((2, 32, 64)),
                    cached_randn((32, 1, 1)),
                    None,
                    0,
                    2,
                    32,
                    [[64, 1, 2, 64], [1, 1, 1, 64]],
                    [[1, 0, 2048, 64], [1, 0, 1, 1]],
                ),
                "1x3x128_ksize5": (
                    cached_randn((1, 3, 128)),
                    cached_randn((3, 1, 5)),
                    None,
                    0,
                    1,
                    3,
                    [[128, 1, 1, 64], [5, 1, 1, 64]],
                    [[1, 0, 384, 128], [1, 0, 5, 5]],
                ),
            },
        },
        # conv2d exercising the native conv2d SDSC path (lower_convolution) with
        # the direct-lowering flag on (config.conv2d_direct_lowering). Only a
        # true 1x1 kernel falls back: it has size-1 window taps on *both* axes,
        # so the SDSC carries no window dim and the backend rejects it. A
        # 1xN / Nx1 kernel keeps one window dim and direct-lowers (see the k1x3
        # / k3x1 cases below) -- 1x1 is covered by the ("test_conv2d", ...) case
        # "2x3x32_ksize1" above (with NCHW input), so it is intentionally not
        # duplicated here (this test feeds channel-last input, which suits direct
        # lowering but not the decomposition's reshape path). Supported direct
        # cases: fp16, groups==1, non-transposed, zero padding, dilation==1.
        # Params are standard NCHW (x, weight[C_out,C_in,kH,kW], bias, stride);
        # the test builds the channel-last device tensors and toggles the flag.
        ("test_conv2d_direct", "test_conv2d_direct_base"): {
            "param_sets": {
                # 2x2 kernel, zero padding -- smallest direct-lowered window.
                "1x64x8x8_k2": (
                    cached_randn((1, 64, 8, 8)),
                    cached_randn((64, 64, 2, 2)),
                    None,
                    (1, 1),
                ),
                # 3x3 kernel, zero padding -- the reference "working conv with
                # zero padding" shape.
                "1x64x8x8_k3": (
                    cached_randn((1, 64, 8, 8)),
                    cached_randn((64, 64, 3, 3)),
                    None,
                    (1, 1),
                ),
                # Batch N>1 with a 3x3 kernel.
                "2x64x8x8_k3": (
                    cached_randn((2, 64, 8, 8)),
                    cached_randn((64, 64, 3, 3)),
                    None,
                    (1, 1),
                ),
                # Bias present: lowered as a separate channel-wise pointwise add.
                "1x64x8x8_k3_bias": (
                    cached_randn((1, 64, 8, 8)),
                    cached_randn((64, 64, 3, 3)),
                    cached_randn((64,)),
                    (1, 1),
                ),
                # C_out != C_in (32 output channels), 3x3 kernel.
                "1x64x8x8_k3_cout32": (
                    cached_randn((1, 64, 8, 8)),
                    cached_randn((32, 64, 3, 3)),
                    None,
                    (1, 1),
                ),
                # 1xN kernel (kH==1, kW==3): a 1-D conv along width. The kH tap
                # is size-1 and squeezed out, so the SDSC carries only the kW
                # window dim -- the backend accepts a single window dim, so
                # this direct-lowers (a 1-D conv) rather than falling back.
                "1x64x8x8_k1x3": (
                    cached_randn((1, 64, 8, 8)),
                    cached_randn((64, 64, 1, 3)),
                    None,
                    (1, 1),
                ),
                # Nx1 kernel (kH==3, kW==1): a 1-D conv along height. Mirror of
                # the 1xN case on the other spatial axis.
                "1x64x8x8_k3x1": (
                    cached_randn((1, 64, 8, 8)),
                    cached_randn((64, 64, 3, 1)),
                    None,
                    (1, 1),
                ),
                # --- Strided convolutions (stride 2). Correctness needs two
                # things: (1) the output spatial dims i/j must not be split
                # across cores, or the per-core input span shuffles -- so
                # disable_conv2d_spatial_split clamps i/j splits to 1 (see
                # superdsc parse_op_spec is_conv); and (2) the input WIDTH must
                # be evenly tiled by the strided windows. The fp16 conv opfunc
                # tiles the output width (Tj=4) but processes height row-by-row
                # (Ti=1), so when (W_in - kW) % sW != 0 the dangling partial
                # column is mis-accumulated. Clean-width cases direct-lower;
                # ragged-width cases fall back to im2col+matmul (declined in
                # _is_direct_conv_supported). Verified on Spyre HW.
                #
                # Clean width ((W_in-kW) % sW == 0) -> direct lowering. 13x13
                # (->6x6, not tile-aligned) and 17x17 (->8x8, tile-aligned)
                # cover both output alignments.
                "1x64x13x13_k3_s2": (
                    cached_randn((1, 64, 13, 13)),
                    cached_randn((64, 64, 3, 3)),
                    None,
                    (2, 2),
                ),
                "1x64x1x13_k1x3_s2": (
                    cached_randn((1, 64, 1, 13)),
                    cached_randn((64, 64, 1, 3)),
                    None,
                    (1, 2),
                ),
                "1x64x17x17_k3_s2": (
                    cached_randn((1, 64, 17, 17)),
                    cached_randn((64, 64, 3, 3)),
                    None,
                    (2, 2),
                ),
                "1x64x1x17_k1x3_s2": (
                    cached_randn((1, 64, 1, 17)),
                    cached_randn((64, 64, 1, 3)),
                    None,
                    (1, 2),
                ),
                # Ragged HEIGHT, clean width (H:(8-3)%2=1, W:(9-3)%2=0). Height
                # is untiled, so a ragged height is harmless -- this still
                # direct-lowers and matches CPU (proves the width-tiling
                # constraint is on width only, not either spatial dim).
                "1x64x8x9_k3_s2": (
                    cached_randn((1, 64, 8, 9)),
                    cached_randn((64, 64, 3, 3)),
                    None,
                    (2, 2),
                ),
                # H_out == 1 with a strided width. The lone surviving spatial
                # symbol is a WIDTH axis, so _match_labels_by_structure must give
                # it out_w/win_w; offering out_h first built the SDSC padding
                # entry from stride_h/kernel_h and was wrong by ~48. Same defect
                # as the rank-3 conv1d sets below, reached at rank 4 instead --
                # which is why the guard keys on H_out, not on the rank.
                "1x64x1x9_k1x3_s2": (
                    cached_randn((1, 64, 1, 9)),
                    cached_randn((64, 64, 1, 3)),
                    None,
                    (1, 2),
                ),
                # The declined corners -- ragged input width ((W_in-kW)%sW != 0)
                # and kernel > 3 -- are covered by the pure-Python predicate test
                # (test_conv2d_direct_support_predicate), not end-to-end here:
                # once declined they route to the im2col+matmul decomposition,
                # whose custom-op reshape does not handle this test's
                # channel-last weight layout (a separate, pre-existing issue
                # unrelated to direct lowering).
            },
        },
        ("test_conv1d_direct", "test_conv1d_direct_base"): {
            # Strided conv1d used to be wrong here (~55 abs error at stride 2):
            # a rank-3 conv1d's lone spatial axis was labelled ``i`` (out_h) by
            # _match_labels_by_structure, while lower_convolution puts a conv1d's
            # real geometry in the ``w`` slot, so its SDSC padding entry was built
            # from stride_h == 1. Fixed by giving a rank-3 conv1d the ``out_w``
            # role; stride 1 passed before only because stride_h == stride_w == 1.
            "param_sets": {
                # k2, zero padding -- smallest direct-lowered window.
                "1x64x8_k2": (
                    cached_randn((1, 64, 8)),
                    cached_randn((64, 64, 2)),
                    None,
                    1,
                ),
                # k3, zero padding -- the reference "working conv with
                # zero padding" shape.
                "1x64x8_k3": (
                    cached_randn((1, 64, 8)),
                    cached_randn((64, 64, 3)),
                    None,
                    1,
                ),
                # Batch N>1 with k3
                "2x64x8_k3": (
                    cached_randn((2, 64, 8)),
                    cached_randn((64, 64, 3)),
                    None,
                    1,
                ),
                # Bias present: lowered as a separate channel-wise pointwise add.
                "1x64x8_k3_bias": (
                    cached_randn((1, 64, 8)),
                    cached_randn((64, 64, 3)),
                    cached_randn((64,)),
                    1,
                ),
                # C_out != C_in (32 output channels), k3
                "1x64x8_k3_cout32": (
                    cached_randn((1, 64, 8)),
                    cached_randn((32, 64, 3)),
                    None,
                    1,
                ),
                # --- Strided convolutions (stride 2).
                "1x64x13_k3_s2": (
                    cached_randn((1, 64, 13)),
                    cached_randn((64, 64, 3)),
                    None,
                    2,
                ),
                "1x64x17_k3_s2": (
                    cached_randn((1, 64, 17)),
                    cached_randn((64, 64, 3)),
                    None,
                    2,
                ),
                # Smallest strided width here. A rank-3 conv1d has no height
                # axis at all, so (unlike the conv2d group's same-named set)
                # there is no ragged height in play: all three strided widths
                # above are clean, (W-3)%2 == 0 for 9, 13 and 17.
                "1x64x9_k3_s2": (
                    cached_randn((1, 64, 9)),
                    cached_randn((64, 64, 3)),
                    None,
                    2,
                ),
            },
        },
        # Conv3D with a unit temporal (depth) kernel, folded to a batched
        # Conv2d by conv2d_via_bmm_decomp (input.dim()==5 branch): each depth
        # slice is convolved independently with the same [C_out,C_in,kH,kW]
        # weight, so (N,C,D,H,W) -> (N*D,C,H,W) -> conv2d -> unfold. The inner
        # 2D conv reuses the direct-lowering path when the flag is on (these
        # cases mirror the supported corners of test_conv2d_direct: fp16,
        # groups==1, zero pad, dilation 1, C_in stick-aligned, kH/kW<=3). Params
        # are standard NCDHW (x, weight[C_out,C_in,kD=1,kH,kW], bias, stride);
        # the test builds channel-last device tensors and toggles the flag.
        ("test_conv3d_via_conv2d", "test_conv3d_via_conv2d_base"): {
            "param_sets": {
                # D==1: degenerate depth -- the fold is a single-slice batch.
                "1x64x1x8x8_k3": (
                    cached_randn((1, 64, 1, 8, 8)),
                    cached_randn((64, 64, 1, 3, 3)),
                    None,
                    (1, 1, 1),
                ),
                # D>1: the batched fold over multiple depth slices, 3x3 kernel.
                "1x64x4x8x8_k3": (
                    cached_randn((1, 64, 4, 8, 8)),
                    cached_randn((64, 64, 1, 3, 3)),
                    None,
                    (1, 1, 1),
                ),
                # NOTE: N>1 AND D>1 together (e.g. 2x64x3x8x8) is deliberately
                # rejected as Unsupported by the fold -- see
                # test_conv3d_via_conv2d_temporal1_gate -- so no such success
                # case appears here. N==1 (any D) and D==1 (any N) are covered.
                # 2x2 kernel -- smallest direct-lowered window.
                "1x64x4x8x8_k2": (
                    cached_randn((1, 64, 4, 8, 8)),
                    cached_randn((64, 64, 1, 2, 2)),
                    None,
                    (1, 1, 1),
                ),
                # Bias present: added once on C_out inside the inner 2D conv.
                "1x64x4x8x8_k3_bias": (
                    cached_randn((1, 64, 4, 8, 8)),
                    cached_randn((64, 64, 1, 3, 3)),
                    cached_randn((64,)),
                    (1, 1, 1),
                ),
                # C_out != C_in (32 output channels).
                "1x64x4x8x8_k3_cout32": (
                    cached_randn((1, 64, 4, 8, 8)),
                    cached_randn((32, 64, 1, 3, 3)),
                    None,
                    (1, 1, 1),
                ),
            },
        },
        ("test_conv3d_via_conv2d_im2col", "test_conv3d_via_conv2d_im2col_base"): {
            "param_sets": {
                # Small non-overlapping patchify: kernel==stride==4, C_in=6.
                # Both kernel>3 and C_in not 64-aligned put the folded 2D conv
                # outside the direct SDSC envelope, so it rides im2col+matmul.
                "1x6x2x8x8_k4s4": (
                    cached_randn((1, 6, 2, 8, 8)),
                    cached_randn((16, 6, 1, 4, 4)),
                    None,
                    (1, 4, 4),
                ),
                # Large non-overlapping patchify (kernel==stride==16, C_in=6 ->
                # C_out=1024) over a 224x224 x 4-depth cube -- a ViT-style 3D
                # patch embed. Exercises im2col at scale: stick-aligned
                # contraction (6*16*16=1536) and a large token count
                # (H_out*W_out=14*14) that pads to stick boundaries.
                "1x6x4x224x224_k16s16": (
                    cached_randn((1, 6, 4, 224, 224)),
                    cached_randn((1024, 6, 1, 16, 16)),
                    None,
                    (1, 16, 16),
                ),
            },
        },
        ("test_avg_pool2d", "test_avg_pool2d_base"): {
            "ops_dict": {
                "k2s2": lambda x: F.avg_pool2d(x, kernel_size=2, stride=2),
                "k4s4": lambda x: F.avg_pool2d(x, kernel_size=4, stride=4),
                # count_include_pad (the default): pad lanes are 0 and count
                # toward the divisor.
                "k2s2p1": lambda x: F.avg_pool2d(x, kernel_size=2, stride=2, padding=1),
                "k4s4p1": lambda x: F.avg_pool2d(x, kernel_size=4, stride=4, padding=1),
                # batch>1 with a size-1 spatial output: the old wrong-batch
                # guard rejected this; the reinstated unit spatial dim now
                # places the batch dim physically and the read is correct.
                "k8s8": lambda x: F.avg_pool2d(x, kernel_size=8, stride=8),
                # stride > kernel: the windowed read under-reports the W pitch
                # (13*10 = 130 covers 128), exercising the residual clamp in
                # views.py and the pitch scale in codegen/superdsc.py.
                "k5s10": lambda x: F.avg_pool2d(x, kernel_size=5, stride=10),
                # batch>1 with only ONE size-1 spatial output: the removed guard
                # fired on H_out == 1 or W_out == 1, so cover each alone (with
                # 2x64x8x8: k8x2s8x2 gives 1x4, k2x8s2x8 gives 4x1).
                "k8x2s8x2": lambda x: F.avg_pool2d(
                    x, kernel_size=(8, 2), stride=(8, 2)
                ),
                "k2x8s2x8": lambda x: F.avg_pool2d(
                    x, kernel_size=(2, 8), stride=(2, 8)
                ),
            },
            "param_sets": {
                "1x3x8x8": (cached_randn((1, 3, 8, 8)),),
                "1x3x24x24": (cached_randn((1, 3, 24, 24)),),
                "2x3x8x8": (cached_randn((2, 3, 8, 8)),),
                # batch>1 with H_out == W_out == 1 under k8s8 (see ops_dict).
                "2x64x8x8": (cached_randn((2, 64, 8, 8)),),
                # W=128 is not a multiple of the k5 s10 window: 13*10 covers
                # 130 > 128, the over-covering pitch-scale branch.
                "1x64x128x128": (cached_randn((1, 64, 128, 128)),),
            },
            # k2s2p1 always has out * stride > in on a padded axis, which the
            # pool lowering rejects (see _lower_pool2d).  TODO: make these
            # positive cases once views.py supports per-dim window coordinates.
            "expect_raise": {
                "k2s2p1_1x3x8x8": "padded H axis reads past the input",
                "k2s2p1_1x3x24x24": "padded H axis reads past the input",
                "k2s2p1_2x3x8x8": "padded H axis reads past the input",
                "k2s2p1_2x64x8x8": "padded H axis reads past the input",
                "k2s2p1_1x64x128x128": "padded H axis reads past the input",
            },
        },
        # max_pool2d lowers to a native maxpoolfwd SDSC (lower_max_pool2d_with_indices).
        # Coverage mirrors avg_pool2d because both share the one pool datapath.
        # These cases keep stride >= kernel (k5s10 covers stride > kernel via the
        # pitch-scale path); overlapping windows (stride < kernel) and the other
        # per-geometry padded cases are in test_pool2d_geometry below.
        # Non-square k/s is exercised since the H and W window dims are independent
        # SDSC fields.  The padded cases check that the pad lanes are filled with
        # the max identity (padval) on chip, not with 0 or adjacent HBM data.
        ("test_max_pool2d", "test_max_pool2d_base"): {
            "ops_dict": {
                "k2s2": lambda x: F.max_pool2d(x, kernel_size=2, stride=2),
                "k4s4": lambda x: F.max_pool2d(x, kernel_size=4, stride=4),
                "k2s2p1": lambda x: F.max_pool2d(x, kernel_size=2, stride=2, padding=1),
                "k4s4p1": lambda x: F.max_pool2d(x, kernel_size=4, stride=4, padding=1),
                "k2x4s2x4": lambda x: F.max_pool2d(
                    x, kernel_size=(2, 4), stride=(2, 4)
                ),
                # batch>1 with a size-1 spatial output: the old wrong-batch
                # guard rejected this; the reinstated unit spatial dim now
                # places the batch dim physically and the read is correct.
                "k8s8": lambda x: F.max_pool2d(x, kernel_size=8, stride=8),
                # stride > kernel: the windowed read under-reports the W pitch
                # (13*10 = 130 covers 128), exercising the residual clamp in
                # views.py and the pitch scale in codegen/superdsc.py.
                "k5s10": lambda x: F.max_pool2d(x, kernel_size=5, stride=10),
                # batch>1 with only ONE size-1 spatial output: the removed guard
                # fired on H_out == 1 or W_out == 1, so cover each alone (with
                # 2x64x8x8: k8x2s8x2 gives 1x4, k2x8s2x8 gives 4x1).
                "k8x2s8x2": lambda x: F.max_pool2d(
                    x, kernel_size=(8, 2), stride=(8, 2)
                ),
                "k2x8s2x8": lambda x: F.max_pool2d(
                    x, kernel_size=(2, 8), stride=(2, 8)
                ),
            },
            "param_sets": {
                "1x3x8x8": (cached_randn((1, 3, 8, 8)),),
                "1x3x24x24": (cached_randn((1, 3, 24, 24)),),
                "2x3x8x8": (cached_randn((2, 3, 8, 8)),),
                # C=64 == one full stick, the aligned-channel case.
                "1x64x8x8": (cached_randn((1, 64, 8, 8)),),
                # batch>1 with H_out == W_out == 1 under k8s8 (see ops_dict):
                # 2 images of one full stick each, the exact geometry the old
                # wrong-batch guard rejected.
                "2x64x8x8": (cached_randn((2, 64, 8, 8)),),
                # W=128 is not a multiple of the k5 s10 window: 13*10 covers
                # 130 > 128, the over-covering pitch-scale branch.
                "1x64x128x128": (cached_randn((1, 64, 128, 128)),),
            },
            # k2s2p1 always has out * stride > in on a padded axis, which the
            # pool lowering rejects (see _lower_pool2d).  TODO: make these
            # positive cases once views.py supports per-dim window coordinates.
            "expect_raise": {
                "k2s2p1_1x3x8x8": "padded H axis reads past the input",
                "k2s2p1_1x3x24x24": "padded H axis reads past the input",
                "k2s2p1_2x3x8x8": "padded H axis reads past the input",
                "k2s2p1_1x64x8x8": "padded H axis reads past the input",
                "k2s2p1_2x64x8x8": "padded H axis reads past the input",
                "k2s2p1_1x64x128x128": "padded H axis reads past the input",
            },
        },
        # One pool geometry per case (no ops_dict cross product), on a positional
        # ramp input (_pool_ramp) so a read from the wrong position or the wrong
        # image changes the result; random data can hide such a read.  Params:
        # (kind, x, kernel, stride, padding).  max is compared exactly.
        ("test_pool2d_geometry", "test_pool2d_geometry_base"): {
            "param_sets": {
                # --- Overlapping windows (stride < kernel).
                # YOLO SPPF: k5 s1 p2 (hf-adapters#374), at the channel counts
                # it runs with, batch > 1, and a size that splits across cores.
                "max_k5s1p2_1x64x20x20": ("max", _pool_ramp((1, 64, 20, 20)), 5, 1, 2),
                "max_k5s1p2_1x256x20x20": (
                    "max",
                    _pool_ramp((1, 256, 20, 20)),
                    5,
                    1,
                    2,
                ),
                "max_k5s1p2_2x64x20x20": ("max", _pool_ramp((2, 64, 20, 20)), 5, 1, 2),
                "max_k5s1p2_1x64x40x40": ("max", _pool_ramp((1, 64, 40, 40)), 5, 1, 2),
                "avg_k5s1p2_1x64x20x20": ("avg", _pool_ramp((1, 64, 20, 20)), 5, 1, 2),
                "max_k3s1p1_1x64x8x8": ("max", _pool_ramp((1, 64, 8, 8)), 3, 1, 1),
                "avg_k3s1p1_1x64x8x8": ("avg", _pool_ramp((1, 64, 8, 8)), 3, 1, 1),
                "max_k3s1_1x64x8x8": ("max", _pool_ramp((1, 64, 8, 8)), 3, 1, 0),
                "max_k3s2_1x64x16x16": ("max", _pool_ramp((1, 64, 16, 16)), 3, 2, 0),
                # ResNet stem max pool (k3 s2 p1, even input).
                "max_k3s2p1_1x64x16x16": ("max", _pool_ramp((1, 64, 16, 16)), 3, 2, 1),
                "max_k3s2p1_1x64x112x112": (
                    "max",
                    _pool_ramp((1, 64, 112, 112)),
                    3,
                    2,
                    1,
                ),
                # Odd input: out 8 * stride 2 > in 15 on a padded axis (rejected).
                "max_k3s2p1_1x64x15x15": ("max", _pool_ramp((1, 64, 15, 15)), 3, 2, 1),
                # --- Padding beyond square k == s.
                # Non-square kernel and padding, overlapping on both axes.
                "max_k3x5s1p1x2_1x64x8x8": (
                    "max",
                    _pool_ramp((1, 64, 8, 8)),
                    (3, 5),
                    (1, 1),
                    (1, 2),
                ),
                # Non-square input with a padded k == s window.
                "max_k4s4p1_1x64x8x16": ("max", _pool_ramp((1, 64, 8, 16)), 4, 4, 1),
                "avg_k4s4p1_1x64x8x16": ("avg", _pool_ramp((1, 64, 8, 16)), 4, 4, 1),
                # Non-square stride (H k == s, W overlapping).
                "max_k4s4x2p1_1x64x8x8": (
                    "max",
                    _pool_ramp((1, 64, 8, 8)),
                    4,
                    (4, 2),
                    1,
                ),
                # Padding on one axis only, each way round.
                "max_k4s4p1x0_1x64x8x8": (
                    "max",
                    _pool_ramp((1, 64, 8, 8)),
                    4,
                    4,
                    (1, 0),
                ),
                "max_k4s4p0x1_1x64x8x8": (
                    "max",
                    _pool_ramp((1, 64, 8, 8)),
                    4,
                    4,
                    (0, 1),
                ),
                "avg_k4s4p1x0_1x64x8x8": (
                    "avg",
                    _pool_ramp((1, 64, 8, 8)),
                    4,
                    4,
                    (1, 0),
                ),
                # Multi-core padded: the padded spatial dims stay whole
                # (padded_pool_spatial_blocked_vars), leaving the batch (4) and
                # channels (128 = 2 sticks) for work division to split.
                "max_k3s1p1_4x128x16x16": (
                    "max",
                    _pool_ramp((4, 128, 16, 16)),
                    3,
                    1,
                    1,
                ),
                "avg_k4s4p1_4x128x16x16": (
                    "avg",
                    _pool_ramp((4, 128, 16, 16)),
                    4,
                    4,
                    1,
                ),
                # --- Batch > 2 with a size-1 spatial output (the geometry the
                # removed wrong-batch guard rejected): H_out == 1 with
                # W_out > 1, the reverse, and both, at batch 3 and 4.
                "max_k8x2s8x2_4x64x8x8": (
                    "max",
                    _pool_ramp((4, 64, 8, 8)),
                    (8, 2),
                    (8, 2),
                    0,
                ),
                "max_k2x8s2x8_4x64x8x8": (
                    "max",
                    _pool_ramp((4, 64, 8, 8)),
                    (2, 8),
                    (2, 8),
                    0,
                ),
                "max_k8s8_4x64x8x8": ("max", _pool_ramp((4, 64, 8, 8)), 8, 8, 0),
                "max_k8x2s8x2_3x64x8x8": (
                    "max",
                    _pool_ramp((3, 64, 8, 8)),
                    (8, 2),
                    (8, 2),
                    0,
                ),
                "avg_k8x2s8x2_4x64x8x8": (
                    "avg",
                    _pool_ramp((4, 64, 8, 8)),
                    (8, 2),
                    (8, 2),
                    0,
                ),
                "avg_k2x8s2x8_3x64x8x8": (
                    "avg",
                    _pool_ramp((3, 64, 8, 8)),
                    (2, 8),
                    (2, 8),
                    0,
                ),
            },
            "expect_raise": {
                "max_k3s2p1_1x64x15x15": "padded H axis reads past the input",
            },
        },
        ("test_repeat", "test_repeat_cpu"): {
            "ops_dict": {
                "default": lambda x, repeats, shape: x.repeat(*repeats),
                "out": lambda x, repeats, shape: torch.ops.aten.repeat.out(
                    x, list(repeats), out=x.new_empty(shape)
                ),
            },
            "param_sets": {
                "1d_1": (cached_randn((64), dtype=torch.float16), (1,)),
                "1d_1_int32": (torch.randint(0, 100, (64,), dtype=torch.int32), (1,)),
                "1d_1_size1": (cached_randn((1), dtype=torch.float16), (1,)),
                "1d_1_size1_int32": (
                    torch.randint(0, 100, (1,), dtype=torch.int32),
                    (1,),
                ),
                "1d_fp32": (cached_randn((64), dtype=torch.float32), (4,)),
                "2d_3x2": (cached_randn((2, 64), dtype=torch.float16), (3, 2)),
                "2d_4x6": (cached_randn((2, 64), dtype=torch.float16), (4, 6)),
                "2d_1x1": (cached_randn((2, 64), dtype=torch.float16), (1, 1)),
                "2d_fp32": (cached_randn((2, 64), dtype=torch.float32), (3, 2)),
                "2d_int64": (
                    torch.randint(0, 100, (2, 64), dtype=torch.int64),
                    (3, 2),
                ),
                # A single position id repeated along the stick (fms positions).
                "2d_1x1_int64": (torch.tensor([[382]], dtype=torch.int64), (1, 64)),
                "3d_8x6x4": (cached_randn((2, 3, 64), dtype=torch.float16), (8, 6, 4)),
            },
        },
        # TODO: torch.prod(x) (reduction over all tensor elements) is not yet
        # supported. Once support for all torch.prod forms is implemented, we
        # can register `prod` in CORE_REDUCTION_OPS_DICT like other reduction ops.
        ("test_prod", "test_prod_cpu"): {
            "param_sets": {
                "int64_dim0": ((1, 2), torch.int64, 0, False),
                "int64_dim0_keepdim": ((1, 2), torch.int64, 0, True),
                "int64_dim1": ((1, 2), torch.int64, -1, False),
                "int64_dim1_2x2": ((2, 2), torch.int64, -1, False),
                "int64_dim1_keepdim": ((1, 2), torch.int64, -1, True),
                "int64_dim0_2": ((64, 32), torch.int64, 0, False),
                "int64_dim0_2_keepdim": ((64, 32), torch.int64, 0, True),
                "int64_dim1_2": ((64, 32), torch.int64, -1, False),
                "int64_dim1_2_keepdim": ((64, 32), torch.int64, -1, True),
                # The only other dim has size 1 (Mistral-Small-3.2 position ids).
                "fp16_1x64_dim1": ((1, 64), torch.float16, -1, False),
                "fp16_1x64_dim1_keepdim": ((1, 64), torch.float16, -1, True),
                "fp16_1x1x128_dim2": ((1, 1, 128), torch.float16, -1, False),
                # 1-D input: the output keeps no dim at all.
                "fp16_64_dim0": ((64,), torch.float16, 0, False),
                "fp16_64_dim0_keepdim": ((64,), torch.float16, 0, True),
                "int64_2_dim0": ((2,), torch.int64, 0, False),
                "int32_dim1_2x2": ((2, 2), torch.int32, -1, False),
                "int32_dim0_2": ((64, 32), torch.int32, 0, False),
                "int32_dim1_2_keepdim": ((64, 32), torch.int32, -1, True),
                "fp16_dim0": ((128, 64), torch.float16, 0, False),
                "fp16_dim0_keepdim": ((128, 64), torch.float16, 0, True),
                "fp16_dim1": ((128, 64), torch.float16, -1, False),
                "fp16_dim1_keepdim": ((128, 64), torch.float16, -1, True),
            },
        },
        ("test_unfold", "test_unfold_cpu"): {
            "param_sets": {
                # 1D: Basic cases
                "1d_step1": (0, 3, 1, torch.arange(10, dtype=torch.float16)),
                "1d_step2": (0, 3, 2, torch.arange(20, dtype=torch.float16)),
                "1d_no_overlap": (0, 4, 4, torch.arange(16, dtype=torch.float16)),
                "1d_large": (0, 10, 5, cached_randn((100,))),
                # 2D: Different dimensions
                "2d_dim0": (0, 3, 1, cached_randn((10, 8))),
                "2d_dim1": (1, 4, 2, cached_randn((8, 16))),
                "2d_dim_neg": (-1, 3, 1, cached_randn((8, 12))),
                "2d_square": (0, 4, 2, cached_randn((8, 8))),
                # 3D: Each dimension
                "3d_dim0": (0, 3, 1, cached_randn((10, 8, 6))),
                "3d_dim1": (1, 4, 2, cached_randn((8, 16, 6))),
                "3d_dim2": (2, 3, 1, cached_randn((8, 6, 10))),
                # 4D: Deep learning typical
                "4d_batch": (0, 3, 1, cached_randn((8, 4, 6, 6))),
                "4d_spatial": (2, 3, 1, cached_randn((4, 8, 12, 6))),
                "4d_cnn": (2, 3, 1, cached_randn((2, 64, 28, 28))),
                # Edge cases
                "edge_window_1": (0, 1, 1, cached_randn((10,))),
                "edge_single_window": (0, 5, 1, torch.arange(5, dtype=torch.float16)),
                "edge_large_step": (0, 3, 7, cached_randn((30,))),
                "edge_pow2_64": (0, 16, 8, cached_randn((64,))),
                "edge_nopad_37": (0, 7, 3, cached_randn((37,))),
                "edge_nopad_2d": (1, 5, 2, cached_randn((16, 33))),
            },
        },
        # F.unfold / nn.Unfold dispatch to aten::im2col; spyre_im2col
        # (decompositions.py) gathers the taps as conv2d does (#5642), or in
        # two copies when the windows tile the input ("tiled" below).
        # (x, kernel_size, dilation, padding, stride)
        ("test_im2col", "test_im2col_cpu"): {
            "param_sets": {
                # Mistral-Small-3.2 patch merger: the patch conv's channel-last
                # output, 2x2 windows, stride 2. Tiled.
                "mistral_bf16": (
                    cached_randn((1, 1024, 28, 38), dtype=torch.bfloat16).contiguous(
                        memory_format=torch.channels_last
                    ),
                    (2, 2),
                    (1, 1),
                    (0, 0),
                    (2, 2),
                ),
                # Odd grid: the last row/column is dropped.
                "mistral_odd_bf16": (
                    cached_randn((1, 1024, 27, 37), dtype=torch.bfloat16).contiguous(
                        memory_format=torch.channels_last
                    ),
                    (2, 2),
                    (1, 1),
                    (0, 0),
                    (2, 2),
                ),
                # Tiled, C not a whole stick.
                "small_c_fp16": (
                    cached_randn((1, 3, 8, 8)),
                    (2, 2),
                    (1, 1),
                    (0, 0),
                    (2, 2),
                ),
                # Tiled: batch of two, C of two sticks, 4x4 windows.
                "batch2_k4_bf16": (
                    cached_randn((2, 128, 8, 8), dtype=torch.bfloat16),
                    (4, 4),
                    (1, 1),
                    (0, 0),
                    (4, 4),
                ),
                # Tiled in fp32 (32 elements to a stick), kH != kW.
                "tile_2x4_fp32": (
                    cached_randn((1, 64, 8, 16), dtype=torch.float32),
                    (2, 4),
                    (1, 1),
                    (0, 0),
                    (2, 4),
                ),
                # Tiled, W of one and a half sticks: the channel-last
                # restickify pads W to two.
                "tile_wide_bf16": (
                    cached_randn((1, 64, 4, 96), dtype=torch.bfloat16),
                    (2, 2),
                    (1, 1),
                    (0, 0),
                    (2, 2),
                ),
                # Tiled: a ViT patch embedding's 16x16 patches of an RGB image.
                "tile16_rgb_fp16": (
                    cached_randn((1, 3, 32, 48)),
                    (16, 16),
                    (1, 1),
                    (0, 0),
                    (16, 16),
                ),
                # Tiled, a single row of windows (H_out == 1).
                "tile_one_row_fp16": (
                    cached_randn((1, 64, 2, 8)),
                    (2, 2),
                    (1, 1),
                    (0, 0),
                    (2, 2),
                ),
                # Windows that tile the input but stay on the tap path: a width
                # of 3 does not divide a stick, a single channel cannot carry
                # the stick, and one tap per row is not a gather.
                "tile3_fp16": (
                    cached_randn((1, 64, 12, 12)),
                    (3, 3),
                    (1, 1),
                    (0, 0),
                    (3, 3),
                ),
                "tile_c1_fp16": (
                    cached_randn((1, 1, 8, 8)),
                    (2, 2),
                    (1, 1),
                    (0, 0),
                    (2, 2),
                ),
                "tile_kw1_fp16": (
                    cached_randn((1, 64, 8, 4)),
                    (2, 1),
                    (1, 1),
                    (0, 0),
                    (2, 1),
                ),
                # Tap path with a batch of two and C not a whole stick: C is
                # padded to one inside the op and trimmed at the end.
                "batch2_small_c_overlap_fp16": (
                    cached_randn((2, 3, 8, 8)),
                    (3, 3),
                    (1, 1),
                    (0, 0),
                    (1, 1),
                ),
                # 1x1 kernel: one tap per axis, so neither phase concatenates.
                "k1_fp16": (
                    cached_randn((1, 64, 8, 8)),
                    (1, 1),
                    (1, 1),
                    (0, 0),
                    (1, 1),
                ),
                # kW == 1 with padding: the single W tap is a view of the padded
                # buffer, not a concatenation.
                "kw1_padded_fp16": (
                    cached_randn((1, 64, 8, 8)),
                    (2, 1),
                    (1, 1),
                    (1, 1),
                    (2, 1),
                ),
                # Overlapping windows (stride < kernel), in fp32.
                "overlap_fp32": (
                    cached_randn((1, 64, 8, 8), dtype=torch.float32),
                    (3, 3),
                    (1, 1),
                    (0, 0),
                    (1, 1),
                ),
                # Padding with dilation, on an odd grid.
                "padded_dilated_bf16": (
                    cached_randn((1, 64, 9, 9), dtype=torch.bfloat16),
                    (3, 3),
                    (2, 2),
                    (2, 2),
                    (1, 1),
                ),
                # Each axis differs: H overlaps (k3 s1) and is padded, W is
                # gapped (k2 s3) and is not.
                "asymmetric_fp16": (
                    cached_randn((1, 64, 8, 12)),
                    (3, 2),
                    (1, 1),
                    (1, 0),
                    (1, 3),
                ),
                # Tiled, L a whole number of sticks (128).
                "l128_fp16": (
                    cached_randn((1, 64, 32, 16)),
                    (2, 2),
                    (1, 1),
                    (0, 0),
                    (2, 2),
                ),
                # Tiled, unbatched (C, H, W) input.
                "input_3d_fp16": (
                    cached_randn((64, 8, 8)),
                    (2, 2),
                    (1, 1),
                    (0, 0),
                    (2, 2),
                ),
                # aten.im2col takes floating-point and bool inputs only. Tiled.
                "bool": (
                    cached_randn((1, 64, 8, 8)) > 0,
                    (2, 2),
                    (1, 1),
                    (0, 0),
                    (2, 2),
                ),
                # H == 1 (a conv1d-shaped input), both on the tap path: windows
                # that tile, then overlapping windows with padding on both axes
                # (kH = 3 over the one padded row).
                "h1_fp16": (
                    cached_randn((1, 64, 1, 16)),
                    (1, 2),
                    (1, 1),
                    (0, 0),
                    (1, 2),
                ),
                "h1_padded_bf16": (
                    cached_randn((1, 64, 1, 8), dtype=torch.bfloat16),
                    (3, 3),
                    (1, 1),
                    (1, 1),
                    (1, 1),
                ),
                # Tap path with an unbatched bool input; the padding is False.
                "padded_3d_bool": (
                    cached_randn((64, 8, 8)) > 0,
                    (2, 2),
                    (1, 1),
                    (1, 1),
                    (2, 2),
                ),
            },
        },
        ("test_unbind", "test_unbind_cpu"): {
            "param_sets": {
                # 1D — produces 0-D scalar tensors
                "1d_dim0": (0, cached_randn((8,))),
                # 2D — unbind along each axis
                "2d_dim0": (0, cached_randn((4, 64))),
                "2d_dim1": (1, cached_randn((4, 64))),
                "2d_dimneg1": (-1, cached_randn((4, 64))),
                # 3D — all three axes, including negative index
                "3d_dim0": (0, cached_randn((4, 8, 64))),
                "3d_dim1": (1, cached_randn((4, 8, 64))),
                "3d_dim2": (2, cached_randn((4, 8, 64))),
                "3d_dimneg1": (-1, cached_randn((4, 8, 64))),
                # 4D — innermost and non-innermost axes
                "4d_dim0": (0, cached_randn((2, 4, 8, 64))),
                "4d_dim3": (3, cached_randn((2, 4, 8, 64))),
            },
        },
        ("test_fp8_scaled_mm", "test_fp8_scaled_mm_cpu"): {
            "param_sets": SCALED_MM_TESTS,
        },
        ("test_fp8_scaled_mm_rejects", "test_fp8_scaled_mm_rejects_cpu"): {
            "param_sets": _SCALED_MM_NON_2D_SHAPES,
            "expect_raise": dict.fromkeys(_SCALED_MM_NON_2D_SHAPES, "is 2D only"),
        },
        ("test_fp8_scaled_bmm", "test_fp8_scaled_bmm_cpu"): {
            "param_sets": SCALED_BMM_TESTS,
        },
        (
            "test_fp8_scaled_bmm_per_row_scale",
            "test_fp8_scaled_bmm_per_row_scale_cpu",
        ): {
            # Shapes: (mat1_shape, mat2_shape)
            "param_sets": {
                "3d_8x4x128x128": ((8, 4, 128), (8, 128, 128)),
                "3d_2x64x128x128": ((2, 64, 128), (2, 128, 128)),
                "3d_2d_8x4x128x128": ((8, 4, 128), (128, 128)),
                "3d_2d_2x64x128x128": ((2, 64, 128), (128, 128)),
                # Batch size 1
                "3d_1x64x128x128": ((1, 64, 128), (1, 128, 128)),
                "3d_2d_1x64x128x128": ((1, 64, 128), (128, 128)),
            },
        },
        ("test_fp8_scaled_bmm_rejects", "test_fp8_scaled_bmm_rejects_cpu"): {
            "param_sets": _SCALED_BMM_REJECTED_SHAPES,
            "expect_raise": dict.fromkeys(
                _SCALED_BMM_REJECTED_SHAPES, "bmm_fp8 with shapes"
            ),
        },
        (
            "test_fp8_scaled_mm_rejects_fp16_operand",
            "test_fp8_matmul_rejects_fp16_operand_cpu",
        ): {
            "param_sets": _FP8_SCALED_MM_FP16_OPERAND,
            "expect_raise": _FP16_OPERAND_REJECTED,
        },
        (
            "test_fp8_scaled_bmm_rejects_fp16_operand",
            "test_fp8_matmul_rejects_fp16_operand_cpu",
        ): {
            "param_sets": _FP8_SCALED_BMM_FP16_OPERAND,
            "expect_raise": _FP16_OPERAND_REJECTED,
        },
        ("test_fp8_scaled_bmm_kt_view", "test_fp8_scaled_bmm_kt_view_cpu"): {
            "param_sets": SCALED_BMM_QK_TESTS,
        },
        (
            "test_fp8_scaled_bmm_weight_permute",
            "test_fp8_scaled_bmm_weight_permute_cpu",
        ): {
            "param_sets": SCALED_BMM_QK_TESTS,
        },
        (
            "test_fp8_scaled_bmm_separate_quantize",
            "test_fp8_scaled_bmm_separate_quantize_cpu",
        ): {
            "param_sets": SCALED_BMM_QK_TESTS,
        },
        (
            "test_multiops_split",
            "test_view_permute_mul",
        ): {
            "param_sets": {
                "3d_to_4d_view_permute_mul": (cached_randn((2, 3, 4)),),
            },
        },
        # int64 arithmetic over rows of one tensor. The rows hold distinct values,
        # so combining a row with the wrong one gives a wrong answer.
        ("test_split_multi_ops_view_loads", "test_split_multi_ops_view_loads_cpu"): {
            "ops_dict": {
                "mul_2_rows": lambda x: x.select(0, 0) * x.select(0, 1),
                "mul_3_rows": lambda x: (
                    x.select(0, 0) * x.select(0, 1) * x.select(0, 2)
                ),
                "add_3_rows": lambda x: (
                    x.select(0, 0) + x.select(0, 1) + x.select(0, 2)
                ),
            },
            "param_sets": {
                "3x32": (
                    torch.tensor([[2] * 32, [3] * 32, [5] * 32], dtype=torch.int64),
                ),
            },
        },
        # glu reads its input twice in one body, a * sigmoid(b) over the two
        # halves of ``dim``. Only the read under the sigmoid may move to the
        # sigmoid's buffer when the body is split (issue #6921).
        ("test_glu", "test_glu_cpu"): {
            "param_sets": {
                "last_dim": (-1, cached_randn((4, 128))),
                "first_dim": (0, cached_randn((4, 128))),
                "rank3_wide": (-1, cached_randn((1, 64, 2048))),
            },
        },
        # A view that splits the stick dim into (heads, D) and then slices or
        # strides D makes the read walk the stick-tile dim in steps (``2*d1``).
        # That stride used to inflate the dim's footprint and double every
        # outer stride, so output row l read input row 2*l (issue #4050).
        ("test_view_split_stick_slice", "test_view_split_stick_slice_cpu"): {
            "param_sets": {
                "head_half_lo": (
                    (1, 8, 4, 128),
                    lambda t: t[..., :64],
                    cached_randn((1, 8, 512), differentiation="vss_lo"),
                ),
                "head_half_hi_offset": (
                    (1, 8, 4, 128),
                    lambda t: t[..., 64:],
                    cached_randn((1, 8, 512), differentiation="vss_hi"),
                ),
                "head_sub_stick": (
                    (1, 8, 4, 128),
                    lambda t: t[..., :32],
                    cached_randn((1, 8, 512), differentiation="vss_sub"),
                ),
                "transposed_head_half_lo": (
                    (1, 8, 4, 128),
                    lambda t: t.transpose(1, 2)[..., :64],
                    cached_randn((1, 8, 512), differentiation="vss_tlo"),
                ),
                "transposed_head_half_hi_offset": (
                    (1, 8, 4, 128),
                    lambda t: t.transpose(1, 2)[..., 64:],
                    cached_randn((1, 8, 512), differentiation="vss_thi"),
                ),
                "batched_head_half_lo": (
                    (4, 8, 4, 128),
                    lambda t: t[..., :64],
                    cached_randn((4, 8, 512), differentiation="vss_b4"),
                ),
                "quarter_of_4_stick_head": (
                    (1, 8, 4, 256),
                    lambda t: t[..., :64],
                    cached_randn((1, 8, 1024), differentiation="vss_q"),
                ),
                "step2_over_sticks": (
                    (1, 8, 8, 64),
                    lambda t: t[:, :, ::2, :],
                    cached_randn((1, 8, 512), differentiation="vss_s2"),
                ),
                "step2_over_sticks_offset": (
                    (1, 8, 8, 64),
                    lambda t: t[:, :, 1::2, :],
                    cached_randn((1, 8, 512), differentiation="vss_s2o"),
                ),
            },
        },
        # A row slice of two dims merged by a reshape: the buffer is stored as
        # (1, A=8, s=2, W, C) and read as (1, 16, W, C)[:, lo:hi]. Row r is
        # stored at (r // 2, r % 2), so the slice offset must be split across
        # both dims and recombined when they fuse back into one.
        ("test_merged_row_slice", "test_merged_row_slice_cpu"): {
            "param_sets": {
                # Outer offset 1 fuses as 1*2 + 0 = 2 rows, not 1 + 0.
                "even_start": (2, 16, cached_randn((1, 8, 8, 2, 64))),
                # Odd starts past row s are affected too: 1*2 + 1 = 3, not 2.
                "odd_start": (3, 15, cached_randn((1, 8, 8, 2, 64))),
                # The row var fits the inner dim (2 rows), but with the offset
                # rows 1..2 cross into the next outer index and must carry.
                "carry": (1, 3, cached_randn((1, 8, 8, 2, 64))),
                # Outer offset 0: the fused offset is right without scaling.
                "start_below_s": (1, 15, cached_randn((1, 8, 8, 2, 64))),
                # One outer index: the dims stay separate and nothing carries.
                "aligned": (2, 4, cached_randn((1, 8, 8, 2, 64))),
            },
        },
        # A stride inside the stick (the even/odd split of GPT-J style RoPE) is
        # gathered. The views are those of q/k off a projection: [T, H*D] viewed
        # [T, H, D], and the rope part of a [T, H, 192] head split [128 | 64].
        ("test_strided_stick_slice", "test_strided_stick_slice_cpu"): {
            "param_sets": {
                "step2": (
                    lambda t: t[..., ::2],
                    cached_randn((32, 8, 64), differentiation="sss_x"),
                ),
                "step2_offset": (
                    lambda t: t[..., 1::2],
                    cached_randn((32, 8, 64), differentiation="sss_x"),
                ),
                "step3_bounded": (
                    lambda t: t[..., 2:40:3],
                    cached_randn((32, 8, 64), differentiation="sss_x"),
                ),
                "step4_offset_2_sticks": (
                    lambda t: t[..., 3::4],
                    cached_randn((32, 4, 128), differentiation="sss_w"),
                ),
                "step2_2d": (
                    lambda t: t[:, ::2],
                    cached_randn((4, 128), differentiation="sss_2d"),
                ),
                "step2_of_head_view": (
                    lambda t: t.view(32, 8, 64)[..., ::2],
                    cached_randn((32, 512), differentiation="sss_v"),
                ),
                "step2_offset_of_head_split": (
                    lambda t: t.view(32, 8, 192).split([128, 64], -1)[1][..., 1::2],
                    cached_randn((32, 1536), differentiation="sss_s"),
                ),
            },
        },
        # GPT-J style RoPE on a single key head ([T, 1, D], as MLA's shared key),
        # with cos and sin gathered per position. A size-1 dim must not become the
        # stick of the transposed copy: the restickify of the gathered cos and sin
        # then grows with T and overflows a dbo-opt immediate at T=1024.
        ("test_interleaved_rope_single_head", "test_interleaved_rope_cpu"): {
            "param_sets": {
                "t1024": (
                    cached_randn((1024, 1, 64), differentiation="irs_x"),
                    cached_randn((4096, 32), differentiation="irs_cos"),
                    cached_randn((4096, 32), differentiation="irs_sin"),
                ),
            },
        },
        # A stick-dim gather written at an offset inside a wider stick: the
        # restickify of the gather output must target the consumer's stick, or
        # it writes at stick position 0 and over the neighbouring lanes.
        ("test_stick_gather_at_offset", "test_stick_gather_at_offset_cpu"): {
            "param_sets": {
                "cat_after": (
                    lambda x, a, i: torch.cat((a, torch.index_select(x, -1, i)), -1),
                    cached_randn((32, 8, 64), differentiation="sgo_x"),
                    cached_randn((32, 8, 32), differentiation="sgo_a"),
                ),
                # The odd gather is the one written at the offset.
                "cat_even_odd": (
                    lambda x, i: torch.cat(
                        (
                            torch.index_select(x, -1, i),
                            torch.index_select(x, -1, i + 1),
                        ),
                        -1,
                    ),
                    cached_randn((32, 8, 64), differentiation="sgo_x"),
                ),
                "cat_after_2d": (
                    lambda x, a, i: torch.cat((a, torch.index_select(x, -1, i)), -1),
                    cached_randn((8, 64), differentiation="sgo_x2"),
                    cached_randn((8, 32), differentiation="sgo_a2"),
                ),
                "pad_left": (
                    lambda x, i: torch.nn.functional.pad(
                        torch.index_select(x, -1, i), (32, 0)
                    ),
                    cached_randn((32, 8, 64), differentiation="sgo_x"),
                ),
                # The fill value must survive next to the gathered lanes.
                "pad_right_fill": (
                    lambda x, i: torch.nn.functional.pad(
                        torch.index_select(x, -1, i), (0, 32), value=7.0
                    ),
                    cached_randn((32, 8, 64), differentiation="sgo_x"),
                ),
                "pad_both_fill": (
                    lambda x, i: torch.nn.functional.pad(
                        torch.index_select(x, -1, i), (16, 16), value=7.0
                    ),
                    cached_randn((32, 8, 64), differentiation="sgo_x"),
                ),
            },
        },
        # rotate_half on q/k built by view + transpose of the projection output:
        # the HF attention pattern issue #4050 was reported against.
        ("test_rope_on_split_stick_view", "test_rope_on_split_stick_view_cpu"): {
            "param_sets": {
                "b1_l8_h4_d128": (
                    cached_randn((1, 8, 512), differentiation="rope_h"),
                    cached_randn((1, 8, 128), differentiation="rope_cos"),
                    cached_randn((1, 8, 128), differentiation="rope_sin"),
                ),
            },
        },
        # Reads whose row or slice boundary falls inside a stick (64 fp16
        # elements): issues #5197, #5198, #5227, #5872. A row of 160 elements is
        # 2.5 sticks, as in the (1, 64, 25600) <-> (1, 64, 160, 160) reshape of
        # #5227; a smaller tensor with the same row length exercises the same
        # split and merge.
        (
            "test_stick_splitting_read_pointwise",
            "test_stick_splitting_read_pointwise_cpu",
        ): {"param_sets": _stick_splitting_read_param_sets()},
        (
            "test_stick_splitting_read_reduction",
            "test_stick_splitting_read_reduction_cpu",
        ): {"param_sets": _stick_splitting_read_param_sets()},
        # #2851: a dtype conversion that reads a strided slice (stick coordinate
        # 2*Mod(d1, 32)).
        (
            "test_stick_splitting_read_strided_to_dtype",
            "test_stick_splitting_read_strided_to_dtype_cpu",
        ): {
            "param_sets": {
                "step2_8x128_float_half": (
                    cached_randn((8, 128), differentiation="ssr_2851"),
                ),
            },
        },
        ("test_transpose_patterns", "test_transpose_patterns_cpu"): {
            "param_sets": _pattern_param_sets(),
        },
        ("test_cumsum", "test_cumsum_cpu"): {
            "param_sets": CUMSUM_PARAM_SETS,
        },
        # torch.cumsum(..., dtype=...). The last value says whether it runs on
        # Spyre (same dtype, or a native same-width conversion) or on CPU.
        ("test_cumsum_dtype", "test_cumsum_dtype_cpu"): {
            "param_sets": {
                "2d_int32_to_int32": (1, torch.int32, cached_randint((4, 64)), True),
                "2d_int32_to_int64": (1, torch.int64, cached_randint((4, 64)), True),
                "2d_dim_0_int64_to_fp32": (
                    0,
                    torch.float32,
                    cached_randint((9, 64), dtype=torch.int64),
                    True,
                ),
                # Halves in [-8, 8): the conversion truncates toward zero.
                "2d_dim_0_fp32_to_int64": (
                    0,
                    torch.int64,
                    cached_randint((9, 64), low=-16, high=16).to(torch.float32) / 2,
                    True,
                ),
                "2d_dim_0_fp16_to_bf16": (
                    0,
                    torch.bfloat16,
                    cached_randint((9, 64), high=8).to(torch.float16),
                    True,
                ),
                "1d_int64_to_int32": (
                    0,
                    torch.int32,
                    cached_randint((8,), dtype=torch.int64),
                    True,
                ),
                # 16 -> 32 bit conversion: CPU fallback.
                "2d_dim_0_fp16_to_fp32": (
                    0,
                    torch.float32,
                    cached_randint((9, 64), high=8).to(torch.float16),
                    False,
                ),
            },
        },
        # torch.any / torch.all: single-dim reduction
        ("test_any_single_dim", "test_reduce_keepdim0_cpu"): {
            "ops_dict": {"any": torch.any},
            "param_sets": {
                "bool_2d_dim_0": (0, torch.rand((67, 256)) > 0.5),
                "bool_2d_dim_1": (1, torch.rand((67, 256)) > 0.5),
                "bool_3d_dim_0": (0, torch.rand((3, 5, 256)) > 0.5),
                "bool_3d_dim_1": (1, torch.rand((67, 71, 256)) > 0.5),
                "bool_3d_dim_neg1": (-1, torch.rand((67, 71, 256)) > 0.5),
                "bool_4d_dim_2": (2, torch.rand((6, 7, 12, 256)) > 0.5),
                "fp16_2d_dim_0": (0, cached_randn((67, 256), dtype=torch.float16)),
                "fp16_2d_dim_1": (1, cached_randn((67, 256), dtype=torch.float16)),
                "fp16_3d_dim_0": (0, cached_randn((3, 5, 256), dtype=torch.float16)),
                "fp16_3d_dim_1": (1, cached_randn((67, 71, 256), dtype=torch.float16)),
                "fp16_3d_dim_neg1": (
                    -1,
                    cached_randn((67, 71, 256), dtype=torch.float16),
                ),
                "fp16_4d_dim_2": (
                    2,
                    cached_randn((6, 7, 12, 256), dtype=torch.float16),
                ),
            },
        },
        ("test_all_single_dim", "test_reduce_keepdim0_cpu"): {
            "ops_dict": {"all": torch.all},
            "param_sets": {
                "bool_2d_dim_0": (0, torch.rand((67, 256)) > 0.5),
                "bool_2d_dim_1": (1, torch.rand((67, 256)) > 0.5),
                "bool_3d_dim_0": (0, torch.rand((3, 5, 256)) > 0.5),
                "bool_3d_dim_1": (1, torch.rand((67, 71, 256)) > 0.5),
                "bool_3d_dim_neg1": (-1, torch.rand((67, 71, 256)) > 0.5),
                "bool_4d_dim_2": (2, torch.rand((6, 7, 12, 256)) > 0.5),
                "fp16_2d_dim_0": (0, cached_randn((67, 256), dtype=torch.float16)),
                "fp16_2d_dim_1": (1, cached_randn((67, 256), dtype=torch.float16)),
                "fp16_3d_dim_0": (0, cached_randn((3, 5, 256), dtype=torch.float16)),
                "fp16_3d_dim_1": (1, cached_randn((67, 71, 256), dtype=torch.float16)),
                "fp16_3d_dim_neg1": (
                    -1,
                    cached_randn((67, 71, 256), dtype=torch.float16),
                ),
                "fp16_4d_dim_2": (
                    2,
                    cached_randn((6, 7, 12, 256), dtype=torch.float16),
                ),
            },
        },
        # torch.any / torch.all: multi-dim reduction
        ("test_any_multidim", "test_reduce_multidim_keepdim0_cpu"): {
            "ops_dict": {"any": torch.any},
            "param_sets": {
                "bool_2d_dim_01": ((0, 1), torch.rand((67, 256)) > 0.5),
                "bool_3d_dim_01": ((0, 1), torch.rand((67, 71, 256)) > 0.5),
                "bool_3d_dim_12": ((1, 2), torch.rand((67, 71, 256)) > 0.5),
                "bool_3d_dim_012": ((0, 1, 2), torch.rand((67, 71, 256)) > 0.5),
                "bool_4d_dim_23": ((2, 3), torch.rand((6, 7, 12, 64)) > 0.5),
                "fp16_2d_dim_01": (
                    (0, 1),
                    cached_randn((67, 256), dtype=torch.float16),
                ),
                "fp16_3d_dim_01": (
                    (0, 1),
                    cached_randn((67, 71, 256), dtype=torch.float16),
                ),
                "fp16_3d_dim_12": (
                    (1, 2),
                    cached_randn((67, 71, 256), dtype=torch.float16),
                ),
                "fp16_3d_dim_012": (
                    (0, 1, 2),
                    cached_randn((67, 71, 256), dtype=torch.float16),
                ),
                "fp16_4d_dim_23": (
                    (2, 3),
                    cached_randn((6, 7, 12, 64), dtype=torch.float16),
                ),
            },
        },
        ("test_all_multidim", "test_reduce_multidim_keepdim0_cpu"): {
            "ops_dict": {"all": torch.all},
            "param_sets": {
                "bool_2d_dim_01": ((0, 1), torch.rand((67, 256)) > 0.5),
                "bool_3d_dim_01": ((0, 1), torch.rand((67, 71, 256)) > 0.5),
                "bool_3d_dim_12": ((1, 2), torch.rand((67, 71, 256)) > 0.5),
                "bool_3d_dim_012": ((0, 1, 2), torch.rand((67, 71, 256)) > 0.5),
                "bool_4d_dim_23": ((2, 3), torch.rand((6, 7, 12, 64)) > 0.5),
                "fp16_2d_dim_01": (
                    (0, 1),
                    cached_randn((67, 256), dtype=torch.float16),
                ),
                "fp16_3d_dim_01": (
                    (0, 1),
                    cached_randn((67, 71, 256), dtype=torch.float16),
                ),
                "fp16_3d_dim_12": (
                    (1, 2),
                    cached_randn((67, 71, 256), dtype=torch.float16),
                ),
                "fp16_3d_dim_012": (
                    (0, 1, 2),
                    cached_randn((67, 71, 256), dtype=torch.float16),
                ),
                "fp16_4d_dim_23": (
                    (2, 3),
                    cached_randn((6, 7, 12, 64), dtype=torch.float16),
                ),
            },
        },
        # torch.any / torch.all: full reduction (no dim)
        ("test_any_full", "test_reduce_cpu"): {
            "ops_dict": {"any": torch.any},
            "param_sets": {
                "bool_1d": (torch.rand((256,)) > 0.5,),
                "bool_2d": (torch.rand((67, 256)) > 0.5,),
                "bool_3d": (torch.rand((3, 5, 256)) > 0.5,),
                "fp16_1d": (cached_randn((256,), dtype=torch.float16),),
                "fp16_2d": (cached_randn((67, 256), dtype=torch.float16),),
                "fp16_3d": (cached_randn((3, 5, 256), dtype=torch.float16),),
            },
        },
        ("test_all_full", "test_reduce_cpu"): {
            "ops_dict": {"all": torch.all},
            "param_sets": {
                "bool_1d": (torch.rand((256,)) > 0.5,),
                "bool_2d": (torch.rand((67, 256)) > 0.5,),
                "bool_3d": (torch.rand((3, 5, 256)) > 0.5,),
                "fp16_1d": (cached_randn((256,), dtype=torch.float16),),
                "fp16_2d": (cached_randn((67, 256), dtype=torch.float16),),
                "fp16_3d": (cached_randn((3, 5, 256), dtype=torch.float16),),
            },
        },
        # grouped_mm — torch._grouped_mm parameterized tests
        ("test_grouped_mm", "test_grouped_mm_base"): {
            "param_sets": {
                # The Gemma-shaped cases use transposed [E, K, N] views of
                # contiguous [E, N, K] weights, the layout HF's
                # grouped_mm_experts_forward passes (stride [N*K, 1, K]).
                "model_ops_case1": (
                    _grouped_mm_ramp_a(192, 2816),
                    _grouped_mm_distinct_b(128, 2816, 1408, transposed=True),
                    _cached_grouped_mm_offs(128, 192),
                ),
                "model_ops_case2": (
                    _grouped_mm_ramp_a(192, 704),
                    _grouped_mm_distinct_b(128, 704, 2816, transposed=True),
                    _cached_grouped_mm_offs(128, 192),
                ),
                "large_batch_T4096": (
                    _grouped_mm_ramp_a(4096, 2816),
                    _grouped_mm_distinct_b(128, 2816, 1408, transposed=True),
                    _cached_grouped_mm_offs(128, 4096),
                ),
                "large_batch_T8192": (
                    _grouped_mm_ramp_a(8192, 2816),
                    _grouped_mm_distinct_b(128, 2816, 1408, transposed=True),
                    _cached_grouped_mm_offs(128, 8192),
                ),
                "small_tokens_T64_E16": (
                    _grouped_mm_ramp_a(64, 512),
                    _grouped_mm_distinct_b(16, 512, 256),
                    _cached_grouped_mm_offs(16, 64),
                ),
                "skewed_dist_T128_E8": (
                    _grouped_mm_ramp_a(128, 256),
                    _grouped_mm_distinct_b(8, 256, 128),
                    torch.cumsum(
                        torch.tensor([64, 32, 32, 0, 0, 0, 0, 0], dtype=torch.int32),
                        dim=0,
                        dtype=torch.int32,
                    ),
                ),
                "uniform_1tok_per_expert_T32_E32": (
                    _grouped_mm_ramp_a(32, 256),
                    _grouped_mm_distinct_b(32, 256, 128),
                    torch.arange(1, 33, dtype=torch.int32),
                ),
                "boundary_63_65_E3": (
                    _grouped_mm_ramp_a(128, 64),
                    _grouped_mm_distinct_b(3, 64, 32),
                    torch.tensor([63, 128, 128], dtype=torch.int32),
                ),
                "all_tokens_one_expert_T128_E4": (
                    _grouped_mm_ramp_a(128, 64),
                    _grouped_mm_distinct_b(4, 64, 32),
                    torch.tensor([128, 128, 128, 128], dtype=torch.int32),
                ),
                "3d_x_2d_E4": (
                    torch.cat(
                        [
                            (_grouped_mm_ramp_a(16, 64) / 4).unsqueeze(0) * float(e + 1)
                            for e in range(4)
                        ],
                        dim=0,
                    ),
                    _grouped_mm_ones_b_scaled((64, 32)),
                    torch.cumsum(
                        torch.tensor([8, 8, 8, 8], dtype=torch.int32),
                        dim=0,
                        dtype=torch.int32,
                    ),
                ),
                # 2D×2D: mat_b uses distinct K-block weights so routing errors
                # (swapped expert K-blocks) shift outputs by >=1/(M*E)>>0.005.
                "2d_x_2d_E4": (
                    _grouped_mm_ramp_a(16, 64),
                    _grouped_mm_distinct_b_2d(4, 64, 32),
                    torch.cumsum(
                        torch.tensor([16, 16, 16, 16], dtype=torch.int32),
                        dim=0,
                        dtype=torch.int32,
                    ),
                ),
                "3d_x_3d_no_offs_E8_M32": (
                    torch.stack([_grouped_mm_ramp_a(32, 256) for _ in range(8)]),
                    _grouped_mm_distinct_b(8, 256, 128),
                    None,
                ),
                "3d_x_3d_no_offs_E64_M16": (
                    torch.stack([_grouped_mm_ramp_a(16, 512) for _ in range(64)]),
                    _grouped_mm_distinct_b(64, 512, 256),
                    None,
                ),
                # Random-normal inputs (a ~ N(0,1), b ~ N(0,1/K)): unlike the
                # ramp / per-expert-constant cases above, these vary along K
                # and N, so a permutation along either (e.g. a transpose /
                # restickify bug) changes the output. Uneven groups include an
                # empty expert and a segment over 64.
                "randn_2d3d_T128_E4": (
                    cached_randn((128, 128), differentiation="a", dtype=torch.bfloat16),
                    cached_randn(
                        (4, 128, 64),
                        differentiation="b",
                        dtype=torch.bfloat16,
                        scale=128**-0.5,
                    ),
                    torch.tensor([30, 95, 95, 128], dtype=torch.int32),
                    0.02,
                ),
                "randn_3d2d_T128_E4": (
                    cached_randn(
                        (4, 16, 64), differentiation="a", dtype=torch.bfloat16
                    ),
                    cached_randn(
                        (64, 128),
                        differentiation="b",
                        dtype=torch.bfloat16,
                        scale=64**-0.5,
                    ),
                    torch.tensor([30, 95, 95, 128], dtype=torch.int32),
                    0.02,
                ),
                "randn_2d2d_K128_E4": (
                    cached_randn((16, 128), differentiation="a", dtype=torch.bfloat16),
                    cached_randn(
                        (128, 32),
                        differentiation="b",
                        dtype=torch.bfloat16,
                        scale=128**-0.5,
                    ),
                    torch.tensor([30, 95, 95, 128], dtype=torch.int32),
                    0.02,
                ),
                # Overflow cases: T=192, E=4 → capacity=128; offs gives expert 0
                # exactly 129 tokens (one above capacity) in each ragged variant.
                # The overflow guard in compute_grouped_mm_routing_tables
                # deliberately rejects this until multi-tile overflow support
                # lands (see the TODO there), so these are expect_raise cases.
                "overflow_2d3d_T192_E4": (
                    _grouped_mm_ramp_a(192, 32),
                    _grouped_mm_distinct_b(4, 32, 16),
                    torch.tensor([129, 192, 192, 192], dtype=torch.int32),
                ),
                "overflow_3d2d_T192_E4": (
                    torch.stack([_grouped_mm_ramp_a(16, 32) for _ in range(4)]),
                    _grouped_mm_ones_b_scaled((32, 192)),
                    torch.tensor([129, 192, 192, 192], dtype=torch.int32),
                ),
                "overflow_2d2d_T192_E4": (
                    _grouped_mm_ramp_a(16, 192),
                    _grouped_mm_ones_b_scaled((192, 16)),
                    torch.tensor([129, 192, 192, 192], dtype=torch.int32),
                ),
            },
            "expect_raise": {
                "overflow_2d3d_T192_E4": "capacity=128",
                "overflow_3d2d_T192_E4": "capacity=128",
                "overflow_2d2d_T192_E4": "capacity=128",
            },
        },
        ("test_div_rounding_mode", "test_div_rounding_mode_cpu"): {
            "param_sets": {
                # fp16: use integer-valued inputs (randint cast to fp16) so the
                # quotient can be computed exactly.
                "floor_fp16_rand_2d": (
                    "floor",
                    torch.randint(
                        -100,
                        101,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0xAF01),
                    ).to(torch.float16),
                    torch.randint(
                        2,
                        11,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0xAF02),
                    ).to(torch.float16),
                ),
                "floor_fp32_rand_2d": (
                    "floor",
                    cached_randn((67, 256), dtype=torch.float32, scale=50.0),
                    cached_randn(
                        (67, 256),
                        dtype=torch.float32,
                        abs=True,
                        scale=10.0,
                        differentiation=1,
                    ),
                ),
                "floor_int64_rand_2d": (
                    "floor",
                    cached_randn(
                        (67, 256), dtype=torch.float16, scale=200.0, differentiation=2
                    ).to(torch.int64),
                    cached_randn(
                        (67, 256),
                        dtype=torch.float16,
                        abs=True,
                        scale=20.0,
                        differentiation=3,
                    ).to(torch.int64),
                ),
                "floor_fp16_tensor_scalar": (
                    "floor",
                    torch.tensor([-10.5, -20.3, 30.7, -5.2], dtype=torch.float16),
                    2.0,
                ),
                "floor_fp32_tensor_scalar": (
                    "floor",
                    torch.tensor([-10.5, -20.3, 30.7, -5.2], dtype=torch.float32),
                    2.0,
                ),
                "floor_int64_tensor_scalar": (
                    "floor",
                    torch.tensor([-11, -21, 31, -7], dtype=torch.int64),
                    2,
                ),
                "trunc_int64_rand_2d": (
                    "trunc",
                    cached_randn(
                        (67, 256), dtype=torch.float16, scale=200.0, differentiation=6
                    ).to(torch.int64),
                    cached_randn(
                        (67, 256),
                        dtype=torch.float16,
                        abs=True,
                        scale=20.0,
                        differentiation=7,
                    ).to(torch.int64),
                ),
                # ── NEGATIVE divisors ────────────────────────────────────────────
                # Every other divisor in this group is positive (abs=True /
                # randint(2, 11) / scalar 2), so the sign handling in the
                # quotient-correction step is otherwise untested.
                "floor_int64_negdiv_2d": (
                    "floor",
                    cached_randn(
                        (67, 256), dtype=torch.float16, scale=200.0, differentiation=2
                    ).to(torch.int64),
                    -cached_randn(
                        (67, 256),
                        dtype=torch.float16,
                        abs=True,
                        scale=20.0,
                        differentiation=3,
                    ).to(torch.int64),
                ),
                "floor_int64_mixedsign_2d": (
                    "floor",
                    torch.randint(
                        -200,
                        201,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0xAF11),
                    ),
                    torch.where(
                        torch.randint(
                            0,
                            2,
                            (67, 256),
                            generator=torch.Generator().manual_seed(0xAF12),
                        ).bool(),
                        1,
                        -1,
                    )
                    * torch.randint(
                        1,
                        21,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0xAF13),
                    ),
                ),
                "floor_fp32_negdiv_2d": (
                    "floor",
                    cached_randn((67, 256), dtype=torch.float32, scale=50.0),
                    -cached_randn(
                        (67, 256),
                        dtype=torch.float32,
                        abs=True,
                        scale=10.0,
                        differentiation=1,
                    ),
                ),
                "floor_fp32_negscalar": (
                    "floor",
                    torch.tensor([-10.0, -20.3, 30.7, -5.2], dtype=torch.float32),
                    -2.0,
                ),
                "floor_int64_negscalar": (
                    "floor",
                    torch.tensor([-12, -21, 31, -7], dtype=torch.int64),
                    -2,
                ),
                # ── trunc fp16/fp32 ──────────────────────────────────────────────
                # fp16: integer-valued inputs, as for floor_fp16_rand_2d. With
                # random fractional fp16, DL16 re-rounds inputs on transfer and
                # the fp16 residual can round to 0, so neither the host-fp16
                # reference nor the device result is the exact quotient.
                "trunc_fp16_rand_2d": (
                    "trunc",
                    torch.randint(
                        -100,
                        101,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0xAF03),
                    ).to(torch.float16),
                    torch.randint(
                        2,
                        11,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0xAF04),
                    ).to(torch.float16),
                ),
                # Mixed-sign divisors exercise the sign(y) select.
                "trunc_fp16_mixed_sign_2d": (
                    "trunc",
                    torch.randint(
                        -100,
                        101,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0xAF05),
                    ).to(torch.float16),
                    (
                        torch.randint(
                            2,
                            11,
                            (67, 256),
                            generator=torch.Generator().manual_seed(0xAF06),
                        )
                        * (
                            torch.randint(
                                0,
                                2,
                                (67, 256),
                                generator=torch.Generator().manual_seed(0xAF07),
                            )
                            * 2
                            - 1
                        )
                    ).to(torch.float16),
                ),
                "trunc_fp32_rand_2d": (
                    "trunc",
                    cached_randn((67, 256), dtype=torch.float32, scale=50.0),
                    cached_randn((67, 256), dtype=torch.float32, abs=True, scale=10.0),
                ),
            },
        },
        # -----------------------------------------------------------------------
        # fmod and remainder: x - div(x, y, rounding_mode="trunc" / "floor") * y.
        # fmod takes the sign of x and remainder the sign of y, so most cases mix
        # the signs of both operands. fp16 inputs are integer-valued so that the
        # result is exact (see _div_tol_kwargs); fp32 inputs are random.
        # -----------------------------------------------------------------------
        ("test_div_mod", "test_div_mod_cpu"): {
            "ops_dict": {
                "fmod": torch.fmod,
                "remainder": torch.remainder,
            },
            "param_sets": {
                "fp16_rand_2d": (
                    torch.randint(
                        -100,
                        101,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0xAF21),
                    ).to(torch.float16),
                    torch.randint(
                        2,
                        11,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0xAF22),
                    ).to(torch.float16),
                ),
                "fp16_mixed_sign_2d": (
                    torch.randint(
                        -100,
                        101,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0xAF23),
                    ).to(torch.float16),
                    _random_sign((67, 256), 0xAF24)
                    * torch.randint(
                        2,
                        11,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0xAF25),
                    ).to(torch.float16),
                ),
                # 4-D, and a divisor broadcast against a lower-rank dividend.
                "fp16_mixed_sign_4d": (
                    torch.randint(
                        -100,
                        101,
                        (7, 12, 32, 64),
                        generator=torch.Generator().manual_seed(0xAF26),
                    ).to(torch.float16),
                    _random_sign((7, 12, 32, 64), 0xAF27)
                    * torch.randint(
                        2,
                        11,
                        (7, 12, 32, 64),
                        generator=torch.Generator().manual_seed(0xAF28),
                    ).to(torch.float16),
                ),
                "fp16_mixed_sign_broadcast": (
                    torch.randint(
                        -100,
                        101,
                        (2880,),
                        generator=torch.Generator().manual_seed(0xAF29),
                    ).to(torch.float16),
                    _random_sign((1, 11, 2880), 0xAF2A)
                    * torch.randint(
                        2,
                        11,
                        (1, 11, 2880),
                        generator=torch.Generator().manual_seed(0xAF2B),
                    ).to(torch.float16),
                ),
                "fp32_rand_2d": (
                    cached_randn((67, 256), dtype=torch.float32, scale=50.0),
                    cached_randn(
                        (67, 256),
                        dtype=torch.float32,
                        abs=True,
                        scale=10.0,
                        differentiation=1,
                    ),
                ),
                "fp32_negdiv_2d": (
                    cached_randn((67, 256), dtype=torch.float32, scale=50.0),
                    -cached_randn(
                        (67, 256),
                        dtype=torch.float32,
                        abs=True,
                        scale=10.0,
                        differentiation=1,
                    ),
                ),
                "int64_mixed_sign_2d": (
                    torch.randint(
                        -200,
                        201,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0xAF2C),
                    ),
                    _random_sign((67, 256), 0xAF2D, dtype=torch.int64)
                    * torch.randint(
                        1,
                        21,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0xAF2E),
                    ),
                ),
                "fp16_tensor_scalar": (
                    torch.tensor([-10.5, -20.25, 30.75, -5.0], dtype=torch.float16),
                    2.0,
                ),
                "fp16_tensor_negscalar": (
                    torch.tensor([-10.5, -20.25, 30.75, -5.0], dtype=torch.float16),
                    -2.0,
                ),
                "fp32_tensor_scalar": (
                    torch.tensor([-10.5, -20.3, 30.7, -5.2], dtype=torch.float32),
                    2.0,
                ),
                "fp32_tensor_negscalar": (
                    torch.tensor([-10.0, -20.3, 30.7, -5.2], dtype=torch.float32),
                    -2.0,
                ),
                "int64_tensor_scalar": (
                    torch.tensor([-11, -21, 31, -7], dtype=torch.int64),
                    2,
                ),
                "int64_tensor_negscalar": (
                    torch.tensor([-12, -21, 31, -7], dtype=torch.int64),
                    -2,
                ),
            },
        },
        # -----------------------------------------------------------------------
        # Eager floor division: Tensor.__floordiv__ / torch.floor_divide dispatch
        # aten::floor_divide, which needs its own eager kernel (compile mode
        # decomposes it to div.Tensor_mode and never reaches that dispatch).
        # -----------------------------------------------------------------------
        ("test_floor_divide_eager", "test_floor_divide_eager_cpu"): {
            "param_sets": {
                # issue 4643: ceil-division idiom on an int64 count tensor
                "int64_floordiv_scalar": (
                    torch.tensor(
                        [0, 1, 31, 32, 33, 63, 64] + [0] * 121, dtype=torch.int64
                    )
                    + 31,
                    32,
                    lambda x, s: x // s,
                ),
                # floor_divide.out
                "int64_floor_divide_out": (
                    torch.tensor([0, 1, 31, 32, 33, 63, 64, 100], dtype=torch.int64),
                    torch.tensor([32, 32, 32, 32, 32, 32, 32, 7], dtype=torch.int64),
                    lambda x, y: torch.floor_divide(x, y, out=torch.empty_like(x)),
                ),
                "int64_floordiv_neg": (
                    torch.tensor([-12, -21, 31, -7], dtype=torch.int64),
                    4,
                    lambda x, s: x // s,
                ),
                "int64_floordiv_tensor": (
                    torch.tensor([0, 1, 31, 32, 33, 63, 64, 100], dtype=torch.int64),
                    torch.tensor([32, 32, 32, 32, 32, 32, 32, 7], dtype=torch.int64),
                    lambda x, y: x // y,
                ),
                # fp16: negative dividends/divisors exercise rounding toward -inf
                "fp16_floor_divide_neg": (
                    torch.tensor([-7, 7, -12, 9, -9, 0, 5, -1], dtype=torch.float16),
                    torch.tensor([2, -2, 4, -4, 3, 5, -3, 8], dtype=torch.float16),
                    torch.floor_divide,
                ),
                # in-place: floor_divide_.Scalar / floor_divide_.Tensor
                "int64_floordiv_inplace_scalar": (
                    torch.tensor([-12, -21, 31, 32, 33, 63, 64, 0], dtype=torch.int64),
                    4,
                    _floordiv_inplace,
                ),
                "int64_floordiv_inplace_tensor": (
                    torch.tensor([0, 1, 31, 32, 33, 63, 64, 100], dtype=torch.int64),
                    torch.tensor([32, 32, 32, 32, 32, 32, 32, 7], dtype=torch.int64),
                    _floordiv_inplace,
                ),
            },
        },
        # remainder with a Python scalar dividend (aten.remainder.Scalar_Tensor,
        # ``5 % y``). fmod has no such overload. The divisors mix signs, so the
        # result takes the sign of y; integer-valued fp16 keeps it exact.
        ("test_div_mod_scalar_dividend", "test_div_mod_scalar_dividend_cpu"): {
            "ops_dict": {"remainder": torch.remainder},
            "param_sets": {
                **{
                    f"fp16_{name}": (
                        scalar,
                        _random_sign((67, 256), 0xAF30)
                        * torch.randint(
                            2,
                            11,
                            (67, 256),
                            generator=torch.Generator().manual_seed(0xAF31),
                        ).to(torch.float16),
                    )
                    for name, scalar in [("37", 37.0), ("neg37", -37.0)]
                },
                "fp32_frac": (
                    -12.75,
                    # |y| >= 0.5 keeps the quotient far inside the 2**24 bound.
                    _random_sign((67, 256), 0xAF32, dtype=torch.float32)
                    * (
                        cached_randn(
                            (67, 256),
                            dtype=torch.float32,
                            abs=True,
                            scale=10.0,
                            differentiation=2,
                        )
                        + 0.5
                    ),
                ),
                **{
                    f"{_dtype_name(dtype)}_{name}": (
                        scalar,
                        _random_sign((67, 256), 0xAF33, dtype=dtype)
                        * torch.randint(
                            1,
                            21,
                            (67, 256),
                            dtype=dtype,
                            generator=torch.Generator().manual_seed(0xAF34),
                        ),
                    )
                    for dtype in [torch.int32, torch.int64]
                    for name, scalar in [("101", 101), ("neg101", -101)]
                },
                # An int scalar with a float divisor promotes to the float dtype.
                "fp16_int_scalar": (
                    37,
                    _random_sign((67, 256), 0xAF35)
                    * torch.randint(
                        2,
                        11,
                        (67, 256),
                        generator=torch.Generator().manual_seed(0xAF36),
                    ).to(torch.float16),
                ),
            },
        },
        # -----------------------------------------------------------------------
        # Mixed-dtype division (true, floor and trunc division, fmod and
        # remainder): tests type promotion across operand dtype combinations.
        # -----------------------------------------------------------------------
        ("test_div_mixed_dtype", "test_div_mixed_dtype_cpu"): {
            "ops_dict": {
                "true_div": lambda a, b: torch.div(a, b),
                "floor_div": _floor_div,
                "trunc_div": _trunc_div,
                "fmod": torch.fmod,
                "remainder": torch.remainder,
            },
            # TODO: make these positive cases once a bool result from an int
            # operand promoted to fp16 is supported (see test_cmp_mixed_dtype).
            # floor_div and remainder raise only with an int divisor; trunc_div
            # and fmod raise in every int/fp16 case.
            "expect_raise": {
                **{
                    f"{op}_{case}": _BOOL_RESULT_MIXED_DTYPES_REASON
                    for op in ("floor_div", "remainder")
                    for case in ("fp16_int32_1d256", "fp16_int64_1d256")
                },
                **{
                    f"{op}_{case}": _BOOL_RESULT_MIXED_DTYPES_REASON
                    for op in ("trunc_div", "fmod")
                    for case in (
                        "fp16_int32_1d256",
                        "fp16_int64_1d256",
                        "int32_fp16_1d256",
                        "int32_fp16_2d4x64",
                        "int64_fp16_1d256",
                    )
                },
            },
            "expect_fail": {
                # fp16 intermediate product rounding can zero the residual and
                # blind the +-1 correction: when qf*y rounds back to x exactly,
                # rem=0 and neither over_est nor under_est fires. Affects ~2.7%
                # of random fp16 pairs that are exact on device and have
                # |q|<=1024. This case pins the uniform pair 72.0 / 0.314453125
                # (device 229, correct 228); #5605
                "floor_div_fp16_fp16_1d256": (
                    "fp16 intermediate product rounding can zero the residual "
                    "and blind the +-1 correction; this case pins the pair "
                    "72.0 / 0.314453125 from that class, #5605"
                ),
                # remainder subtracts the same wrong floor quotient (229, not
                # 228), so it returns about 72 - 229 * 0.3145 = -0.01 instead of
                # 0.305; #5605
                "remainder_fp16_fp16_1d256": (
                    "remainder uses the floor quotient, which #5605 makes 229 "
                    "instead of 228 for 72.0 / 0.314453125"
                ),
                # fmod subtracts the trunc quotient, which for positive operands
                # is the same wrong 229, so it returns 0 instead of 0.305; #5605
                "fmod_fp16_fp16_1d256": (
                    "fmod uses the trunc quotient, which #5605 makes 229 "
                    "instead of 228 for 72.0 / 0.314453125"
                ),
                # int32 -> fp16 runs on the host, then the division is a plain
                # fp16/fp16 floor_div on device, the same blinded correction as
                # the case above; the seeded inputs hit it at one element
                # (index 176, device is 1 above CPU); #5605
                "floor_div_int32_fp16_1d256": (
                    "fp16 intermediate product rounding can zero the residual "
                    "and blind the +-1 correction; the seeded inputs hit it at "
                    "1 of 256 elements (index 176), #5605"
                ),
                # remainder subtracts that floor quotient, 1 too high at index
                # 176, so the result there is off by |y|; #5605
                "remainder_int32_fp16_1d256": (
                    "remainder uses the floor quotient, which #5605 makes 1 too "
                    "high at 1 of 256 elements (index 176)"
                ),
            },
            "param_sets": {
                "fp16_fp32_1d256": (
                    cached_randn((256,), abs=True, scale=10.0, dtype=torch.float16),
                    cached_randn((256,), abs=True, scale=9.9, dtype=torch.float32),
                ),
                "fp32_fp16_1d256": (
                    cached_randn((256,), abs=True, scale=10.0, dtype=torch.float32),
                    cached_randn((256,), abs=True, scale=9.9, dtype=torch.float16),
                ),
                "fp16_fp32_2d4x64": (
                    cached_randn((4, 64), abs=True, scale=10.0, dtype=torch.float16),
                    cached_randn((4, 64), abs=True, scale=9.9, dtype=torch.float32),
                ),
                "fp32_fp16_2d4x64": (
                    cached_randn((4, 64), abs=True, scale=10.0, dtype=torch.float32),
                    cached_randn((4, 64), abs=True, scale=9.9, dtype=torch.float16),
                ),
                # Plain fp16/fp16 exhibit for #5605: no int operand, so no cast,
                # no stagger and no EA question. Both values round-trip DL16
                # exactly, and |q| = 228.97 is inside the 1024 ceiling, so the
                # correct answer is representable. Uniform fill: every element
                # is affected.
                "fp16_fp16_1d256": (
                    torch.full((256,), 72.0, dtype=torch.float16),
                    torch.full((256,), 0.314453125, dtype=torch.float16),
                ),
                # int32 -> fp16 is unsupported on device: cast runs on the HOST
                # (eager_fallback), the division then runs on device in fp16
                "int32_fp16_1d256": (
                    torch.randint(0, 100, (256,), dtype=torch.int32),
                    cached_randn((256,), abs=True, scale=10.0, dtype=torch.float16),
                ),
                "fp16_int32_1d256": (
                    cached_randn((256,), abs=True, scale=10.0, dtype=torch.float16),
                    torch.randint(1, 100, (256,), dtype=torch.int32),
                ),
                "int32_fp16_2d4x64": (
                    torch.randint(0, 100, (4, 64), dtype=torch.int32),
                    cached_randn((4, 64), abs=True, scale=50.0, dtype=torch.float16),
                ),
                # int32 -> fp32: 4B->4B, EA unchanged, genuinely on device
                "int32_fp32_1d256": (
                    torch.randint(0, 100, (256,), dtype=torch.int32),
                    cached_randn((256,), abs=True, scale=50.0, dtype=torch.float32),
                ),
                "int32_fp32_2d4x64": (
                    torch.randint(0, 100, (4, 64), dtype=torch.int32),
                    cached_randn((4, 64), abs=True, scale=50.0, dtype=torch.float32),
                ),
                # int64 x float16 -> float16: int64->fp16 absent from DtypeOpTable,
                # cast runs on HOST (eager_fallback), division on device in fp16
                "int64_fp16_1d256": (
                    torch.randint(0, 100, (256,), dtype=torch.int64),
                    cached_randn((256,), abs=True, scale=50.0, dtype=torch.float16),
                ),
                "fp16_int64_1d256": (
                    cached_randn((256,), abs=True, scale=50.0, dtype=torch.float16),
                    torch.randint(1, 100, (256,), dtype=torch.int64),
                ),
                # int64 x float32 -> float32: int64->fp32 falls back to CPU,
                # division on device in fp32
                "int64_fp32_1d256": (
                    torch.randint(0, 100, (256,), dtype=torch.int64),
                    cached_randn((256,), abs=True, scale=50.0, dtype=torch.float32),
                ),
                "fp32_int64_1d256": (
                    cached_randn((256,), abs=True, scale=50.0, dtype=torch.float32),
                    torch.randint(1, 100, (256,), dtype=torch.int64),
                ),
                # int64 x int32 -> float32: both cast to fp32
                "int64_int32_1d256": (
                    torch.randint(0, 100, (256,), dtype=torch.int64),
                    torch.randint(1, 100, (256,), dtype=torch.int32),
                ),
                "int32_int64_1d256": (
                    torch.randint(0, 100, (256,), dtype=torch.int32),
                    torch.randint(1, 100, (256,), dtype=torch.int64),
                ),
            },
        },
        # -----------------------------------------------------------------------
        # Scalar division across tensor dtypes and Python scalar types:
        # tests tensor-scalar type promotion for div, fmod and remainder.
        # -----------------------------------------------------------------------
        ("test_div_scalar_dtypes", "test_div_scalar_dtypes_cpu"): {
            "ops_dict": {
                "true_div": lambda a, b: torch.div(a, b),
                "floor_div": _floor_div,
                "trunc_div": _trunc_div,
                "fmod": torch.fmod,
                "remainder": torch.remainder,
            },
            "param_sets": {
                # bool tensor vs int/float scalars
                "bool_int_scalar": (torch.tensor([True, False] * 128), 1),
                "bool_float_scalar": (torch.tensor([True, False] * 128), 0.5),
                # float tensor vs int scalar
                "fp16_int_scalar": (
                    cached_randn((256,), abs=True, scale=10.0, dtype=torch.float16),
                    8,
                ),
                "fp32_int_scalar": (
                    cached_randn((256,), abs=True, scale=10.0, dtype=torch.float32),
                    8,
                ),
                # int tensor vs float scalar: promotes to fp32
                "int32_float_scalar": (
                    torch.randint(0, 100, (256,), dtype=torch.int32),
                    2.5,
                ),
                "int64_float_scalar": (
                    torch.randint(0, 100, (256,), dtype=torch.int64),
                    2.5,
                ),
                # int tensor vs int scalar
                "int32_int_scalar": (
                    torch.randint(0, 100, (256,), dtype=torch.int32),
                    2,
                ),
                "int64_int_scalar": (
                    torch.randint(0, 100, (256,), dtype=torch.int64),
                    2,
                ),
            },
        },
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def compare_with_cpu(self, *args, dlfloat16_reference=None, **kwargs):
        if dlfloat16_reference is not None:
            ref = _dlfloat16_saturating_ref(dlfloat16_reference).to(torch.float16)
            kwargs["cpu_eager_result"] = ref
            # IEEE CPU compilation cannot reproduce DLFloat16 overflow either.
            kwargs["cpu_compile_result"] = ref
        return utils_inductor.compare_with_cpu(*args, **kwargs)

    def compare_values_and_indices(self, fn, x, ref=None):
        """Compare a ``(values, int64 indices)`` function with CPU.

        This allows tighter tolerance for indices while allowing floating point
        precision errors for values. fp16 values round through DLFloat16, so
        they need the default tolerance; the indices are integers and must match
        exactly, which the default tolerance would not enforce.

        ``ref`` is the reference ``(values, indices)``. Its values may be fp64,
        which is cast to the device dtype only for the comparison, so that a
        subclass can run more ops on it first.
        """
        ref_values, ref_indices = fn(x) if ref is None else ref
        # Eager and compiled: the eager kernel compiles the same decomposition.
        for compile in (True, False):
            values, indices = _compile_and_run(
                fn, [x], utils_inductor.DEVICE, compile=compile
            )
            torch.testing.assert_close(
                values, ref_values.to(values.dtype), atol=0.1, rtol=0.1, equal_nan=True
            )
            torch.testing.assert_close(indices, ref_indices, atol=0, rtol=0)

    def compare(self, *args, **kwargs):
        return utils_inductor.compare(*args, **kwargs)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    @pytest.mark.filterwarnings("ignore:Backend Spyre does not support int64")
    def test_scalar_comparison_base(self, scalar, x):
        """Base method for testing equality comparison with scalar constants"""

        def fn(tensor, scalar_val):
            return tensor == scalar_val

        _compare_op_with_cpu(fn, None, x, scalar)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    @pytest.mark.filterwarnings("ignore:Backend Spyre does not support int64")
    def test_scalar_multidim_base(self, scalar, x):
        """Base method for testing equality comparison on multi-dimensional tensors"""

        def fn(tensor, scalar_val):
            return tensor == scalar_val

        _compare_op_with_cpu(fn, None, x, scalar)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    @pytest.mark.filterwarnings("ignore:Backend Spyre does not support int64")
    def test_scalar_vs_tensor_base(self, x, y, scalar):
        """Base method for testing both scalar and tensor comparisons work"""

        def fn(tensor_x, tensor_y, scalar_val):
            scalar_result = tensor_x == scalar_val
            tensor_result = tensor_x == tensor_y
            return scalar_result, tensor_result

        _compare_op_with_cpu(fn, None, x, y, scalar)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_unary_op(self, op, x):
        if op == torch.reciprocal:
            # TODO: Division by 0 or near-zero differs on Spyre from CPU, sidestep for now.
            tiny_value_mask = torch.abs(x) < FP16_EPS
            x[tiny_value_mask] = FP16_EPS
        elif op in [torch.floor, torch.trunc]:
            # To avoid cpu mismatch due to a negative fp16 having a fraction 0b0000000001
            x = x.to("spyre").cpu()

        if op == torch.exp and x.dtype == torch.float16:
            # exp(15/20) exceeds fp16 but fits DLFloat16; exp(50) overflows
            # DLFloat16 to NINF. Preserve this distinction for LX wrappers too.
            self.compare_with_cpu(op, x, dlfloat16_reference=op(x.to(torch.float64)))
        else:
            self.compare_with_cpu(op, x)

    def test_log_op(self, op, x):
        if x.dtype == torch.float16:
            self.compare_with_cpu(op, x, atol=1e-2, rtol=1e-2)
        else:
            self.compare_with_cpu(op, x, atol=1e-5, rtol=1e-5)

    def test_log1p_op(self, op, x):
        # Relative, with no absolute slack: near t = 0 the result is about t, so
        # an absolute tolerance would accept log(1 + t), which is 0 there. The
        # largest errors measured: fp32 5.9e-6, where log1p(t) reaches 1/64 and
        # the log steps take over with their absolute error of about 1e-7; fp16
        # 2.9e-3, about 1.5 DLFloat16 steps, where |t| passes 1/4.
        rtol = 5e-3 if x.dtype == torch.float16 else 1e-5
        self.compare_with_cpu(op, x, atol=0, rtol=rtol)

    def test_bool(self):
        dtype = torch.bool
        x = torch.randint(0, 2, (2, 64), dtype=dtype)
        x_spyre = x.to("spyre")
        y = torch.randint(0, 2, (2, 64), dtype=dtype)
        y_spyre = y.to("spyre")
        result = torch.compile(torch.eq, dynamic=False)(x_spyre, y_spyre).cpu()
        torch.testing.assert_close(result, torch.eq(x, y))

    def test_bool_logical_or(self):
        dtype = torch.bool
        x = torch.randint(0, 2, (2, 64), dtype=dtype)
        x_spyre = x.to("spyre")
        y = torch.randint(0, 2, (2, 64), dtype=dtype)
        y_spyre = y.to("spyre")
        result = torch.compile(torch.logical_or, dynamic=False)(x_spyre, y_spyre).cpu()
        torch.testing.assert_close(result, torch.logical_or(x, y))

    def test_bool_mixed_formats(self):
        # A host bool is stored as fp16 and an fp32 comparison's result as fp32
        # (#6514). 130 columns would expose a wrong element order within a stick.
        mask = torch.arange(260).view(2, 130) % 5 != 1
        x = (torch.arange(260).view(2, 130) % 3).to(torch.float32)
        for op in (torch.logical_and, torch.logical_or):

            def fn(mask, x, op=op):
                return op(mask, x > 0)

            result = torch.compile(fn, dynamic=False)(
                mask.to("spyre"), x.to("spyre")
            ).cpu()
            torch.testing.assert_close(result, fn(mask, x))

    @expects_raise
    def test_bool_mixed_formats_into_fp16_slice(self):
        # The result goes into part of an fp16 bool, which cannot be widened. This
        # must be a clear error, not a backend compiler crash.
        # TODO: a missing feature. When a mixed result can be written into an fp16
        # slice this stops raising, and the test has to become a positive one.
        a = torch.arange(260).view(2, 130) % 5 != 1
        b = (torch.arange(260).view(2, 130) % 3).to(torch.float32)

        def direct(a, b):
            m = a.clone()
            m[:, 0:64] = m[:, 0:64] & (b[:, 0:64] > 0)
            return m

        def through_another_op(a, b):
            m = a.clone()
            both = torch.logical_and(m[:, 0:64], b[:, 0:64] > 0)
            m[:, 0:64] = torch.logical_or(both, b[:, 0:64] > 1)
            return m

        for fn in (direct, through_another_op):
            with self.subTest(fn=fn.__name__):
                with pytest.raises(
                    InductorError,
                    match="Unsupported: .*torch.bool result from operands with device",
                ):
                    torch.compile(fn, dynamic=False)(a.to("spyre"), b.to("spyre"))

    def test_bool_add(self):
        # torch.add(bool, bool) is routed to logical_or by upstream Inductor
        # (override_fn_when_input_bool="logical_or" on aten.add), so this
        # exercises SpyreOpFuncs.logical_or indirectly.
        dtype = torch.bool
        x = torch.randint(0, 2, (2, 64), dtype=dtype)
        x_spyre = x.to("spyre")
        y = torch.randint(0, 2, (2, 64), dtype=dtype)
        y_spyre = y.to("spyre")
        result = torch.compile(torch.add, dynamic=False)(x_spyre, y_spyre).cpu()
        torch.testing.assert_close(result, torch.add(x, y))

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_scalar_cpu(self, op, *args):
        def fn(*tensor_args):
            # Scalar args are preserved as scalars
            tensor_args = list(tensor_args)
            updated_args = [
                tensor_args.pop(0) if isinstance(arg, torch.Tensor) else arg
                for arg in args
            ]
            return op(*updated_args)

        tensor_args = [arg for arg in args if isinstance(arg, torch.Tensor)]

        self.compare_with_cpu(fn, *tensor_args)

    def test_unary_op_cpu(self, op, x):
        self.compare_with_cpu(op, x)

    @pytest.mark.filterwarnings("ignore:Backend Spyre does not support int64")
    def test_exact_op_cpu(self, op, *args):
        """Compare with CPU exactly, for ops whose result is exact on Spyre.

        The default tolerance (atol=rtol=0.1) would accept an off-by-one integer
        result. assert_close also checks the result dtype.
        """
        self.compare_with_cpu(op, *args, atol=0, rtol=0)

    def test_pow(self, shape, exponent, err):
        """``pow`` over a positive base near 1, where x**n stays in DLFloat16's
        normal range across the whole exponent sweep -- a wider base underflows
        the CPU reference itself, charging the backend for its error.
        """
        base = cached_randn(shape, differentiation="pow_base", abs=True, scale=0.15)
        self.compare_with_cpu(
            lambda x: torch.pow(x, exponent), base + 0.9, atol=err, rtol=err
        )

    def test_pow_int_base_is_unsupported(self):
        """An integer base fails at compile time rather than silently."""
        x = torch.randint(1, 5, (64,), dtype=torch.int32).to("spyre")
        # Inductor wraps a decomposition's exception, so match on the message
        # rather than on Unsupported itself.
        with self.assertRaisesRegex(Exception, "non-floating-point base"):
            torch.compile(lambda t: torch.pow(t, 2), dynamic=False)(x)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_fallback_unary_op_cpu(self, op, x):
        self.compare_with_cpu(op, x)

    def test_bitwise_unary_op(self, op, x):
        self.compare_with_cpu(op, x, atol=0, rtol=0)

    def test_bitwise_binary_op(self, op, a, b):
        self.compare_with_cpu(op, a, b, atol=0, rtol=0)

    def test_logical_int_mask_compiled(self, op, a, b):
        # Exercise compiled layouts without requiring eager logical kernels.
        # LX wrappers leave bool/int outputs unchanged, but the reduction wrapper
        # relaxes atol. Bypass them to keep these checks exact under LX too.
        utils_inductor.compare_with_cpu(op, a, b, atol=0, rtol=0, run_eager=False)

    def test_binary_op(self, op, a, b):
        if op == torch.div:
            # TODO: Division by 0 or near-zero differs on Spyre from CPU, sidestep for now.
            if isinstance(b, torch.Tensor):
                b = _bound_divisor(
                    b, numerator=a if isinstance(a, torch.Tensor) else None
                )

        # Integer (and bool) results must match exactly. With the default
        # atol/rtol of 0.1 an fp32 round-trip error of a few units on values
        # near 2**24 would still pass, so the native addi32toi32/muli32toi32
        # path would not be distinguishable from the lossy one.
        # Check the actual result dtype: e.g. torch.div on integer inputs
        # returns float32 (true division), so exact comparison is wrong there.
        result_dtype = op(a, b).dtype
        integral_result = not (
            result_dtype.is_floating_point or result_dtype.is_complex
        )
        if integral_result:
            self.compare_with_cpu(op, a, b, atol=0, rtol=0)
        else:
            self.compare_with_cpu(op, a, b)

    def test_storage_offset_placeholder(self, op, slicer, base):
        # slicer runs after .to("spyre") and before compile, so the
        # offset lives on the placeholder's FakeTensor, not an intra-graph
        # slice node. Verified in both compiled and eager modes.
        cpu_view = slicer(base.clone())
        expected = op(cpu_view).float()

        dev_view = slicer(base.clone().to("spyre"))

        for mode_name, compile_mode in (("compiled", True), ("eager", False)):
            result = _compile_and_run(op, [dev_view], "spyre", compile=compile_mode)
            assert torch.allclose(result.float(), expected, atol=0.1, rtol=0.1), (
                f"{mode_name}: max abs diff: "
                f"{(result.float() - expected).abs().max().item()}"
            )

    def test_storage_offset_placeholder_view_then_contiguous(self):
        """A view created in-graph inherits its input's storage offset."""
        B, H, L, D = 1, 8, 64, 64
        base = cached_randn(
            (B, L, 3 * H * D), differentiation="ph_offset_view_contiguous"
        )

        def packed_k(x):
            return x.chunk(3, dim=-1)[1].reshape(B, L, H, D).transpose(1, 2)

        def fn(x):
            return x.transpose(-1, -2).contiguous()

        cpu_view = packed_k(base.clone())
        expected = fn(cpu_view).float()
        dev_view = packed_k(base.clone().to("spyre"))
        assert dev_view.storage_offset() == H * D

        result = _compile_and_run(fn, [dev_view], "spyre", compile=True)
        assert torch.allclose(result.float(), expected, atol=0.1, rtol=0.1), (
            f"max abs diff: {(result.float() - expected).abs().max().item()}"
        )

    def test_storage_offset_placeholder_compiled_only(self, op, slicer, base):
        # Same as test_storage_offset_placeholder, minus the eager arm: eager
        # materializes an offset view through spyre::copy_from_d2d, which
        # rejects any storage_offset that is not a whole number of sticks --
        # unrelated to whether the offset itself decomposes correctly.
        cpu_view = slicer(base.clone())
        expected = op(cpu_view).float()

        dev_view = slicer(base.clone().to("spyre"))
        result = _compile_and_run(op, [dev_view], "spyre", compile=True)
        assert torch.allclose(result.float(), expected, atol=0.1, rtol=0.1), (
            f"max abs diff: {(result.float() - expected).abs().max().item()}"
        )

    def test_storage_offset_placeholder_stick_dim_rejected(self, slicer, base):
        # No dimension for the restickify pass to move the stick to, so
        # compile must raise rather than silently miscompute.  Matches the
        # pass's own message: a generic "Unsupported" would also pass if the
        # input were rejected earlier for an unrelated reason.
        def fn(x):
            return x + x

        dev_view = slicer(base.clone().to("spyre"))

        with pytest.raises(
            Exception, match="no mechanism to resolve stick incompatibility"
        ):
            _compile_and_run(fn, [dev_view], "spyre", compile=True)

    def test_storage_offset_placeholder_vs_internal_equivalence(self):
        # The same slice, once with the offset baked in BEFORE compile
        # (placeholder case) and once constructed INSIDE the traced
        # function (intra-graph case) -- both must produce identical
        # results for a non-stick-dim offset.
        def fn_placeholder(x):
            return x + x

        def fn_intragraph(x):
            return x[1:] + x[1:]

        t = cached_randn((5, 128), differentiation="ss_ph_equiv")
        t_dev = t.to("spyre")
        a_dev = t_dev[1:]

        placeholder_result = _compile_and_run(fn_placeholder, [a_dev], "spyre")
        intragraph_result = _compile_and_run(fn_intragraph, [t_dev], "spyre")

        assert torch.allclose(
            placeholder_result.float(), intragraph_result.float(), atol=0.1, rtol=0.1
        ), (
            "placeholder-origin and intra-graph-origin views diverged: "
            f"max abs diff: {(placeholder_result.float() - intragraph_result.float()).abs().max().item()}"
        )

    def test_storage_offset_placeholder_buffer_reuse(self):
        # Regression test: make_buffer_reuse must propagate the offset
        # *delta* between reused buffers, not the old buffer's raw offset
        # (which double-counts it). `y = x + x` then `y.sum(dim=0)` forces a
        # differently-shaped buffer to reuse y's offset-carrying allocation
        # via the reinterpret_tensor_with_layout path.
        def fn(x):
            y = x + x
            return y.sum(dim=0, keepdim=False)

        base = cached_randn((5, 128), differentiation="ph_reuse_offset")
        dev_view = base.clone().to("spyre")[1:, :]
        cpu_view = base.clone()[1:, :]
        expected = fn(cpu_view).float()

        for mode_name, compile_mode in (("compiled", True), ("eager", False)):
            result = _compile_and_run(fn, [dev_view], "spyre", compile=compile_mode)
            assert torch.allclose(result.float(), expected, atol=0.1, rtol=0.1), (
                f"{mode_name}: max abs diff: "
                f"{(result.float() - expected).abs().max().item()}"
            )

    def test_storage_offset_placeholder_matmul(self):
        # mm where the LHS is a non-stick-dim offset-bearing placeholder.
        # Exercises the two-argument path (offset on x, clean w) that the
        # symmetric x+x param_sets cannot reach.
        def fn(x, w):
            return torch.mm(x, w)

        base = cached_randn((5, 128), differentiation="ph_mm_base")
        w = cached_randn((128, 64), differentiation="ph_mm_w")

        cpu_view = base.clone()[1:, :]
        expected = fn(cpu_view, w.clone()).float()

        dev_view = base.clone().to("spyre")[1:, :]
        dev_w = w.clone().to("spyre")

        for mode_name, compile_mode in (("compiled", True), ("eager", False)):
            result = _compile_and_run(
                fn, [dev_view, dev_w], "spyre", compile=compile_mode
            )
            assert torch.allclose(result.float(), expected, atol=0.1, rtol=0.1), (
                f"{mode_name}: max abs diff: "
                f"{(result.float() - expected).abs().max().item()}"
            )

    def test_storage_offset_placeholder_lo4_fresh_trace_pointwise(self):
        def fn(x):
            return x + x

        base = cached_randn((8, 128), differentiation="ph_lo4_pointwise")
        cpu_view = base.clone()[4:6, :]
        expected = fn(cpu_view).float()

        dev_view = base.clone().to("spyre")[4:6, :]
        result = _compile_and_run(fn, [dev_view], "spyre", compile=True)
        assert torch.allclose(result.float(), expected, atol=0.1, rtol=0.1), (
            f"max abs diff: {(result.float() - expected).abs().max().item()} -- "
            "fresh-trace offset-4 layout computation itself is broken (see #3770)"
        )

    def test_storage_offset_placeholder_lo4_fresh_trace_bmm(self):
        def fn(w_chunk, x):
            # [Ec, H, F] x [Ec, F, N] -> [Ec, H, N], one matmul per expert
            # in the chunk -- shaped like the chunked expert FFN.
            return torch.bmm(w_chunk, x)

        E, H, F, N = 8, 32, 64, 32
        Ec = 2
        lo = 4
        base_w = cached_randn((E, H, F), differentiation="ph_moe_expert_w_lo4")
        x = cached_randn((Ec, F, N), differentiation="ph_moe_expert_x_lo4").to("spyre")
        cpu_w_chunk = base_w.clone()[lo : lo + Ec]
        expected = fn(cpu_w_chunk, x.cpu()).float()

        dev_w_chunk = base_w.clone().to("spyre")[lo : lo + Ec]
        result = _compile_and_run(fn, [dev_w_chunk, x], "spyre", compile=True)
        mean_rel = (
            (result.float() - expected).abs().mean()
            / expected.abs().mean().clamp(min=1e-6)
        ).item()
        assert torch.allclose(result.float(), expected, atol=0.1, rtol=0.1), (
            f"mean_rel={mean_rel:.4f}, max abs diff: "
            f"{(result.float() - expected).abs().max().item()} -- single "
            "fresh-trace bmm on an outer/batch-dim offset chunk is wrong "
            "with NO reuse involved (see #3770)"
        )

    def test_storage_offset_placeholder_reused_graph_distinct_offsets(self):
        def fn(x):
            return x + x

        base = cached_randn((8, 128), differentiation="ph_reuse_graph_offsets")
        dev_base = base.clone().to("spyre")
        comp = torch.compile(fn, dynamic=False)

        for lo in (0, 4, 1, 6):
            with self.subTest(lo=lo):
                dev_view = dev_base[lo : lo + 1, :]
                cpu_view = base.clone()[lo : lo + 1, :]
                expected = fn(cpu_view).float()
                result = comp(dev_view).cpu()
                assert torch.allclose(result.float(), expected, atol=0.1, rtol=0.1), (
                    f"lo={lo}: max abs diff: "
                    f"{(result.float() - expected).abs().max().item()} -- "
                    "compiled graph likely reused a stale storage_offset=0 "
                    "trace (see #3770)"
                )

    def test_storage_offset_placeholder_moe_expert_chunk_matmul(self):
        def fn(w_chunk, x):
            # [Ec, H, F] x [Ec, F, N] -> [Ec, H, N], one matmul per expert
            # in the chunk -- shaped like the chunked expert FFN.
            return torch.bmm(w_chunk, x)

        E, H, F, N = 8, 32, 64, 32
        Ec = 2
        base_w = cached_randn((E, H, F), differentiation="ph_moe_expert_w")
        x = cached_randn((Ec, F, N), differentiation="ph_moe_expert_x").to("spyre")
        dev_base_w = base_w.clone().to("spyre")
        comp = torch.compile(fn, dynamic=False)

        for lo in (0, 4):
            with self.subTest(lo=lo):
                w_chunk = dev_base_w[lo : lo + Ec]
                cpu_w_chunk = base_w.clone()[lo : lo + Ec]
                expected = fn(cpu_w_chunk, x.cpu()).float()
                result = comp(w_chunk, x).cpu()
                mean_rel = (
                    (result.float() - expected).abs().mean()
                    / expected.abs().mean().clamp(min=1e-6)
                ).item()
                assert torch.allclose(result.float(), expected, atol=0.1, rtol=0.1), (
                    f"lo={lo}: mean_rel={mean_rel:.4f}, max abs diff: "
                    f"{(result.float() - expected).abs().max().item()} -- "
                    "expert chunk at nonzero storage_offset read the wrong "
                    "storage (see #3770)"
                )

    @expects_raise
    def test_storage_offset_placeholder_fixed_layout_rejected(self):
        # Fixed-layout ops need their inputs' sticks where the op dictates, so
        # an offset stick would need a restickify before the op and another to
        # restore the layout after.  Not implemented, so these reject.  The
        # stick-dim counterpart of test_storage_offset_placeholder_matmul,
        # which offsets a non-stick dim and succeeds.
        base = cached_randn((128, 256), differentiation="ph_fixed_layout_base")
        w = cached_randn((64, 64), differentiation="ph_fixed_layout_w")

        dev_view = base.clone().to("spyre")[:, 32:96]
        dev_w = w.clone().to("spyre")

        msg = "requires a fixed input layout and double-restickify is not yet supported"

        with pytest.raises(Exception, match=msg):
            _compile_and_run(
                lambda x, y: torch.mm(x, y), [dev_view, dev_w], "spyre", compile=True
            )

        with pytest.raises(Exception, match=msg):
            _compile_and_run(
                lambda x: torch.topk(x, 4, dim=-1)[0],
                [dev_view],
                "spyre",
                compile=True,
            )

    def test_binary_op_stick_crossing_last_dim(self):
        """A pointwise binary op whose stick (last) dim spans multiple sticks
        with an extent coprime with the committed core split must stay
        bit-exact.

        When the stick dim occupies S>1 sticks and the outer dims are too small
        to absorb the core split, work division splits the stick dim across S
        cores. If the element count N is coprime with S (e.g. N=67 over S=2
        sticks, or N=130 over S=3), the iteration-space realignment used to
        re-intersect that split against N instead of S and collapse it to a
        single core -- the layout the backend then miscompiled, corrupting
        every element past the first stick.
        """

        # neg keeps both add operands LX-resident: the collapsed single-core
        # layout only misaddresses the second stick when its operands come from
        # LX (single per-core base). Feeding the add plain graph inputs would
        # keep them in HBM, whose per-core addressing masks the bug even when
        # the split still collapses.
        def fn(x, y):
            return torch.neg(x) + torch.neg(y)

        # Last dim > 64 and coprime with the core split; outer dims kept small
        # so work division divides the stick dim, not the outer.
        shapes = [
            (67,),  # 1D, 2 sticks, odd -> gcd(2,67)=1
            (127,),  # 1D, 2 sticks, odd
            (130,),  # 1D, 3 sticks, gcd(3,130)=1
            (193,),  # 1D, 4 sticks, gcd(4,193)=1
            (3, 67),  # 2D, stick dim split across cores
            (4, 193),  # 2D, 4-stick coprime last dim
            (2, 3, 67),  # 3D
            (3, 5, 127),  # 3D
            (2, 3, 2, 127),  # 4D
        ]

        for shape in shapes:
            with self.subTest(shape=shape):
                n = math.prod(shape)
                # Distinct exact-fp16 integer patterns so a per-element
                # permutation or a dropped trailing stick shows up as a value
                # mismatch rather than washing out.
                x = (torch.arange(n) % 251).to(torch.float16).reshape(shape)
                y = ((torch.arange(n) + 100) % 251).to(torch.float16).reshape(shape)

                result = torch.compile(fn, dynamic=False)(
                    x.to("spyre"), y.to("spyre")
                ).cpu()
                torch.testing.assert_close(result, fn(x, y))

    # Increased mm test tolerance for splitk
    def test_mm_relaxed(self, op, a, b):
        K = b.shape[-2]
        kwargs = {}
        if K > (128 // b.element_size()):  # multiple sticks
            kwargs.update(atol=0.1, rtol=0.1)

        # Large matmul on s390x/ppc64: live fp16 CPU GEMM can be extremely slow
        # (no optimized fp16 BLAS). Use fp32→fp16 CPU references for allow-listed
        # shapes only; Spyre still executes on the original fp16 inputs.
        # Skip when compare_with_cpu is overridden (e.g. LX planning wraps fn with
        # a second op); a bare-matmul CPU ref would not match wrap(fn) on Spyre.
        if (
            type(self).compare_with_cpu is TestOps.compare_with_cpu
            and _arch_needs_fp32_proxy_cpu_ref()
            and _is_test_large_matmul_fp32_proxy_shape(a, b)
        ):
            kwargs.update(_build_fp32_proxy_cpu_refs(op, a, b))

        self.compare_with_cpu(op, a, b, **kwargs)

    def test_mm_fp32_cpu(self, op, dtype, x_shape, y_shape):
        x = cached_randn(x_shape, dtype=dtype, scale=0.1)
        y = cached_randn(y_shape, differentiation=1, dtype=dtype, scale=0.1)
        # fp32 accumulation, so compare with an fp32 matmul of the values the
        # device holds: an fp16 operand is stored as DLFloat16 on the device.
        x_held, y_held = (t.to(utils_inductor.DEVICE).cpu().float() for t in (x, y))
        torch._dynamo.reset()
        device_x, device_y = x.to(utils_inductor.DEVICE), y.to(utils_inductor.DEVICE)
        out, code = run_and_get_code(
            torch.compile(op, dynamic=False), device_x, device_y
        )
        *batch, m, k = x_shape
        product_bytes = math.prod(batch) * m * y_shape[-1] * k * 4
        tiled = k > 1 and product_bytes > _fp32_matmul_product_budget_bytes()
        self.assertEqual("LoopSpec(" in "\n".join(code), tiled)
        self.assertEqual(out.dtype, torch.float32)
        torch.testing.assert_close(out.cpu(), x_held @ y_held, atol=1e-5, rtol=1e-5)

    def test_addmm_fp32_cpu(self, input_shape, x_shape, y_shape, beta, alpha):
        bias = cached_randn(
            input_shape, differentiation=2, dtype=torch.float32, scale=0.1
        )
        if beta == 0:
            bias = torch.full(input_shape, float("nan"))
        x = cached_randn(x_shape, dtype=torch.float32, scale=0.1)
        y = cached_randn(y_shape, differentiation=1, dtype=torch.float32, scale=0.1)
        torch._dynamo.reset()
        out = torch.compile(torch.addmm, dynamic=False)(
            *(t.to(utils_inductor.DEVICE) for t in (bias, x, y)), beta=beta, alpha=alpha
        )
        ref = torch.addmm(bias, x, y, beta=beta, alpha=alpha)
        self.assertEqual(out.dtype, torch.float32)
        torch.testing.assert_close(out.cpu(), ref, atol=1e-5, rtol=1e-5)

    def test_mm_autocast_cpu(self, enabled, a, b):
        def fn(a, b):
            with torch.autocast(device_type="spyre", enabled=enabled):
                return a @ b

        if enabled and a.dtype == torch.float32:
            # Autocast runs this matmul in fp16 on the device. The CPU does not
            # autocast for the spyre device type, so the reference casts itself.
            compare_with_pytorch(fn, lambda x, y: x.half() @ y.half(), a, b)
            return
        self.compare_with_cpu(fn, a, b)

    def test_expand_size1_pointwise_cpu(self, op, x, y):
        # A restickify here means the expanded operand kept its
        # one-element-per-stick layout.
        with self.assertLogs("spyre.inductor.spyre_kernel", level="DEBUG") as logs:
            self.compare_with_cpu(
                op, x, y, atol=0.005, rtol=0.005, cpu_compile=False, run_eager=False
            )
        self.assertFalse(
            any("op_spec: ReStickifyOpHBM," in message for message in logs.output),
            "compiled with a restickify",
        )

    def test_binary_op_cpu(self, op, x, y):
        # Eager mode support varies by op:
        # - torch.eq, torch.ge, torch.gt, torch.lt: work eagerly
        # - torch.matmul: numerical divergence (close=False) in eager 2d case
        eager_supported = op in (
            torch.eq,
            torch.ge,
            torch.gt,
            torch.lt,
            torch.ne,
            torch.le,
        )
        self.compare_with_cpu(op, x, y, run_eager=eager_supported)

    def test_cmp_int64_scalar_cpu(self, op, x, scalar):
        # int64 scalar comparison (int64→fp32 falls back to CPU for the cast).
        # run_eager stays on: the eager path passes for these, and the family this
        # replaced (test_cmp_scalar_int64) was eager-only, so turning it off would
        # drop working coverage rather than add any.
        self.compare_with_cpu(op, x, scalar, run_eager=True)

    def test_cmp_int64_tensor_cpu(self, op, x, y):
        # int64 tensor-vs-tensor comparison.
        self.compare_with_cpu(op, x, y, run_eager=True)

    def test_cmp_int32_scalar_cpu(self, op, x, scalar):
        # int32 scalar comparison (int32→fp32 cast in the lowering).
        self.compare_with_cpu(op, x, scalar, run_eager=True)

    def test_cmp_int32_tensor_cpu(self, op, x, y):
        # int32 tensor-vs-tensor comparison.
        self.compare_with_cpu(op, x, y, run_eager=True)

    def test_cmp_scalar_dtypes_cpu(self, op, x, scalar):
        # Python scalar operands: the scalar is coerced by kind, not converted.
        self.compare_with_cpu(op, x, scalar, run_eager=True)

    def test_cmp_mixed_dtype_cpu(self, op, x, y):
        # Operands with different dtypes: the lowering promotes both to one dtype.
        self.compare_with_cpu(op, x, y, run_eager=True)

    def test_cmp_bigint_cpu(self, op, x, y):
        # Integers large enough that int→fp32 loses the distinction between them.
        self.compare_with_cpu(op, x, y, run_eager=True)

    def test_ne_scalar_eager_cpu(self, x, scalar, fn=None):
        # Eager x != scalar must run on device. A CPU fallback gives the right
        # values, so FallbackWarning is an error here; compile is off because
        # this test focuses specifically on eager execution.
        fn = fn or (lambda x, s: x != s)

        def no_fallback(x, s):
            with warnings.catch_warnings():
                warnings.simplefilter("error", FallbackWarning)
                return fn(x, s)

        self.compare_with_cpu(
            no_fallback,
            x,
            scalar,
            atol=0.0,
            rtol=0.0,
            run_compile=False,
            run_eager=True,
            cpu_eager_result=fn(x, scalar),
        )

    def test_cmp_cond_subgraph_cpu(self, op, n, x):
        # A 0-dim integer compare inside a torch.cond branch runs on the device
        # like a top-level one: it is promoted through INT_TO_FLOAT, since Spyre
        # has no integer compare.
        def fn(n, x):
            return torch.cond(
                x.sum() > 0,
                lambda n: op(n, 500),
                lambda n: op(n, 500),
                (n,),
            )

        self.compare_with_cpu(fn, n, x, run_eager=False)

    def test_linear_fn(self, x, weight, bias):
        # NOTE: relaxing atol from 2e-1 to 3e-1 for multi-dim work division, single element fails without
        self.compare_with_cpu(
            torch.nn.functional.linear, x, weight, bias, atol=3e-1, rtol=2e-1
        )

    # Example where base function is not parameterized
    def test_add_broadcast_cpu(self, x, y):
        self.compare_with_cpu(lambda x, y: torch.add(x[None, :], y), x, y)

    def test_addmm_cpu(self, input, mat1, mat2):
        # NOTE: relaxing atol from 2e-1 to 3e-1 for multi-dim work division
        self.compare_with_cpu(torch.addmm, input, mat1, mat2, atol=3e-1, rtol=2e-1)

    def test_matmul_tiled_y(self):
        # Inspired by granite code that broke with no covering tests.
        # GQA pattern: y is a 5D contiguous buffer from clone(expand(...))
        # giving tiled host coords where the reduction dim decomposes as
        # floor(...) and Mod(...) over a single loop variable.
        B, H_KV, GQA, S, D = 2, 8, 4, 128, 128
        H = H_KV * GQA

        def fn(x, kv_cache):
            y = kv_cache.view(B, S, H_KV, D)
            y = y.permute(0, 2, 1, 3)
            y = y.unsqueeze(2)
            y = y.expand(-1, -1, GQA, -1, -1)
            y = y.clone()
            return torch.bmm(
                x.reshape(B * H, S, D),
                y.reshape(B * H, S, D).transpose(1, 2),
            )

        x = torch.randn(B, H, S, D, dtype=torch.float16)
        kv = torch.randn(B, S * H_KV, D, dtype=torch.float16)
        self.compare_with_cpu(fn, x, kv, atol=0.5, rtol=0.1)

    def test_matmul_tiled_x(self):
        # Inspired by granite code that broke with no covering tests.
        # x is a 4D contiguous buffer [B,S,H,D] giving tiled host coords
        # where the reduction dim decomposes as floor(...) and Mod(...)
        # over a single flat loop variable.
        B, S, H, D = 2, 128, 32, 128

        def fn(x_base, y):
            x = x_base.clone()
            return torch.matmul(x.reshape(B, S, H * D), y)

        x = torch.randn(B, S, H, D, dtype=torch.float16) * 0.01
        y = torch.randn(H * D, H * D, dtype=torch.float16) * 0.01
        self.compare_with_cpu(fn, x, y, atol=0.5, rtol=0.1)

    def test_matmul_1d_view_x(self):
        # x is a 1D buffer viewed as 2D: inductor keeps the 1D buffer and uses
        # a compound index, so reduction var must be found via symbol-set arithmetic.
        A, B, C = 64, 128, 256

        def fn(x, y):
            return x.view(A, B) @ y

        x = torch.rand(A * B, dtype=torch.float16) * 0.01
        y = torch.rand(B, C, dtype=torch.float16) * 0.01
        self.compare_with_cpu(fn, x, y, atol=0.5, rtol=0.1)

    def test_matmul_1d_view_y(self):
        # y is a 1D buffer viewed as 2D: same compound-index case but on y.
        A, B, C = 64, 128, 256

        def fn(x, y):
            return x @ y.view(B, C)

        x = torch.rand(A, B, dtype=torch.float16) * 0.01
        y = torch.rand(B * C, dtype=torch.float16) * 0.01
        self.compare_with_cpu(fn, x, y, atol=0.5, rtol=0.1)

    def test_matmul_1d_view_xy(self):
        # Both x and y are 1D buffers viewed as 2D.
        A, B, C = 64, 128, 256

        def fn(x, y):
            return x.view(A, B) @ y.view(B, C)

        x = torch.rand(A * B, dtype=torch.float16) * 0.01
        y = torch.rand(B * C, dtype=torch.float16) * 0.01
        self.compare_with_cpu(fn, x, y, atol=0.5, rtol=0.1)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    @pytest.mark.filterwarnings("ignore:Backend Spyre does not support int64")
    def test_reduce_cpu(self, op, x):
        self.compare_with_cpu(lambda x: op(x), x, **_exact_for_integers(x))

    def test_reduce_exact_cpu(self, op, x):
        """Like test_reduce_cpu but with exact (atol=0, rtol=0) comparison.

        Used for integer/bool reductions whose results are deterministic counts.
        atol=rtol=0.1 (the compare_with_cpu default) would accept 436 vs 442.
        """
        self.compare_with_cpu(lambda x: op(x), x, atol=0, rtol=0)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    @pytest.mark.filterwarnings("ignore:Backend Spyre does not support int64")
    def test_reduce_keepdim0_cpu(self, op, dim: int, x):
        tol = _exact_for_integers(x)
        # torch.max returns a tuple (values, indices); keep just the values tensor.
        if op == torch.max:
            self.compare_with_cpu(
                lambda x: op(x, dim=dim, keepdim=False)[0],
                x,
                run_eager=False,
                cpu_compile=True,
                **tol,
            )
        elif op == torch.min:
            _compare_op_with_cpu(
                lambda x: op(x, dim=dim, keepdim=False)[0], op, x, **tol
            )
        else:
            _compare_op_with_cpu(lambda x: op(x, dim=dim, keepdim=False), op, x, **tol)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    @pytest.mark.filterwarnings("ignore:Backend Spyre does not support int64")
    def test_reduce_keepdim1_cpu(self, op, dim: int, x):
        tol = _exact_for_integers(x)
        # torch.max returns a tuple (values, indices); keep just the values tensor.
        if op == torch.max:
            self.compare_with_cpu(
                lambda x: op(x, dim=dim, keepdim=True)[0],
                x,
                run_eager=False,
                cpu_compile=True,
                **tol,
            )
        elif op == torch.min:
            _compare_op_with_cpu(
                lambda x: op(x, dim=dim, keepdim=True)[0], op, x, **tol
            )
        else:
            _compare_op_with_cpu(lambda x: op(x, dim=dim, keepdim=True), op, x, **tol)

    def test_reduce_multidim_keepdim0_cpu(self, op, dims: tuple[int, ...], x):
        _compare_op_with_cpu(lambda x: op(x, dim=dims, keepdim=False), op, x)

    def test_reduce_multidim_keepdim1_cpu(self, op, dims: tuple[int, ...], x):
        _compare_op_with_cpu(lambda x: op(x, dim=dims, keepdim=True), op, x)

    def test_tuple_reduce_keepdim0_cpu(self, op, dim, x):
        _compare_op_with_cpu(
            lambda x: op(x, dim=dim, keepdim=False), op, x, **_exact_for_integers(x)
        )

    def test_tuple_reduce_keepdim1_cpu(self, op, dim, x):
        _compare_op_with_cpu(
            lambda x: op(x, dim=dim, keepdim=True), op, x, **_exact_for_integers(x)
        )

    def test_shared_input_two_reductions_base(self, op, dim, x):
        """Two or more reductions over one shared input, reducing a non-trailing dim.

        A wrong core->slice agreement shows up as values from another core's
        slice, so this compares every output element rather than just a shape.

        Compiled path only: LX planning is an Inductor-side pass, and Spyre eager
        does not implement these reductions (they return NotImplemented).

        Values are only half the guard -- see _assert_keeps_lx_residency for why
        the LX allocation itself has to be asserted too.
        """

        def fn(t):
            return op(t, dim)

        self.compare_with_cpu(fn, x, run_eager=False, cpu_compile=True)
        _assert_keeps_lx_residency(fn, x, self.id().rsplit(".", 1)[-1])

    def test_norm_keepdim0_cpu(self, op, ord, dim, x):
        _compare_op_with_cpu(lambda x: op(x, ord=ord, dim=dim, keepdim=False), op, x)

    def test_norm_keepdim1_cpu(self, op, ord, dim, x):
        _compare_op_with_cpu(lambda x: op(x, ord=ord, dim=dim, keepdim=True), op, x)

    def test_cumsum_cpu(self, dim: int, x):
        # Integer cumsum is exact; float inputs keep the default tolerance.
        tol = {} if x.dtype.is_floating_point else {"atol": 0, "rtol": 0}
        self.compare_with_cpu(
            lambda t: torch.cumsum(t, dim=dim), x, run_eager=False, **tol
        )

    def test_cumsum_dtype_cpu(self, dim: int, dtype: torch.dtype, x, on_device: bool):
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            self.compare_with_cpu(
                lambda t: torch.cumsum(t, dim=dim, dtype=dtype),
                x,
                atol=0,
                rtol=0,
                run_eager=False,
            )
        fell_back = any(
            "cumsum_cpu_fallback" in str(w.message)
            for w in captured
            if issubclass(w.category, FallbackWarning)
        )
        assert fell_back != on_device, f"on_device={on_device}, fell_back={fell_back}"

    def test_cumsum_int64_on_device(self):
        # The value tests would also pass via the CPU fallback; check that
        # int64 runs on Spyre.
        x = cached_randint((4, 64), dtype=torch.int64)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            self.compare_with_cpu(
                lambda t: torch.cumsum(t, dim=1), x, atol=0, rtol=0, run_eager=False
            )
        fallbacks = [
            str(w.message) for w in captured if issubclass(w.category, FallbackWarning)
        ]
        assert not any("cumsum_cpu_fallback" in m for m in fallbacks), fallbacks

    def test_cumsum_permuted_view(self):
        # cumsum over a permuted view, scanning a leading dim and the
        # innermost one.
        exact = {"atol": 0, "rtol": 0}
        for x, tol in (
            (cached_randn((4, 64, 32)), {}),
            (cached_randn((4, 64, 32), dtype=torch.float32), {}),
            (cached_randint((4, 64, 32), dtype=torch.int64), exact),
        ):
            for dim in (0, 2):

                def fn(t, dim=dim):
                    # (4, 64, 32) -> (64, 32, 4)
                    return torch.cumsum(t.permute(1, 2, 0), dim=dim)

                self.compare_with_cpu(fn, x, run_eager=False, **tol)

    def test_cumsum_sliced_view(self):
        # cumsum over sliced views: an offset on the innermost dim, a
        # stick-aligned offset, an offset on an outer dim, and a narrow.
        exact = {"atol": 0, "rtol": 0}
        views = {
            "inner": lambda t: t[:, 2:],
            "inner_stick_aligned": lambda t: t[:, 32:],
            "outer": lambda t: t[2:, :],
            "narrow": lambda t: t.narrow(1, 2, 32),
        }
        for x, tol in (
            (cached_randn((64, 64)), {}),
            (cached_randn((64, 64), dtype=torch.float32), {}),
            (cached_randint((64, 64), dtype=torch.int64), exact),
        ):
            for dim in (0, 1):
                for slicer in views.values():

                    def fn(t, dim=dim, slicer=slicer):
                        return torch.cumsum(slicer(t), dim=dim)

                    self.compare_with_cpu(fn, x, run_eager=False, **tol)

    def test_cumsum_out(self):
        exact = {"atol": 0, "rtol": 0}
        for x, tol in (
            (cached_randn((4, 64)), {}),
            (cached_randint((4, 64), dtype=torch.int64), exact),
        ):

            def fn(t):
                out = torch.empty(t.shape, dtype=t.dtype, device=t.device)
                torch.cumsum(t, 1, out=out)
                return out

            self.compare_with_cpu(fn, x, **tol)

        def fn_view(t):
            # out= a view: only its rows change.
            base = torch.zeros(8, 64, dtype=t.dtype, device=t.device)
            torch.cumsum(t, 1, out=base[4:])
            return base

        self.compare_with_cpu(fn_view, cached_randn((4, 64)), run_compile=False)

    def test_cumsum_inplace(self):
        # Clone first so the cached input is not mutated.
        exact = {"atol": 0, "rtol": 0}
        for x, dim, tol in (
            (cached_randn((4, 64)), 1, {}),
            (cached_randint((4, 64), dtype=torch.int64), 1, exact),
            (cached_randn((4, 3, 64)), 0, {}),
        ):

            def fn(t, dim=dim):
                y = t.clone()
                y.cumsum_(dim)
                return y

            self.compare_with_cpu(fn, x, **tol)

        def fn_view(t):
            # In place on a view: only its rows change.
            y = t.clone()
            y[2:6].cumsum_(1)
            return y

        self.compare_with_cpu(fn_view, cached_randn((8, 64)), run_compile=False)

    @expects_raise
    def test_cumsum_dim_out_of_range_rejected(self):
        # Like torch.cumsum on CPU, a dim outside [-ndim, ndim - 1] raises, in
        # eager and compiled mode.
        x = cached_randn((4, 64)).to(utils_inductor.DEVICE)
        for dim in (2, -3):
            with pytest.raises(IndexError, match="Dimension out of range"):
                torch.cumsum(x, dim)
            with pytest.raises(IndexError, match="Dimension out of range"):
                torch.compile(lambda t, d=dim: torch.cumsum(t, d))(x)

    def _get_core_reduction_invalid_dim_cases(self):
        x = cached_randn((3, 5, 64))
        ops = CORE_REDUCTION_OPS_DICT
        shared_cases = {
            "single_dim_oob_positive": lambda op, x: op(x, dim=4, keepdim=False),
            "single_dim_oob_negative": lambda op, x: op(x, dim=-4, keepdim=False),
            "duplicate_dims_tuple": lambda op, x: op(x, dim=(1, 1), keepdim=False),
            # After normalization, 2 and -1 alias the same dimension on a 3D tensor.
            "duplicate_dims_after_normalization_tuple": lambda op, x: op(
                x, dim=(2, -1), keepdim=False
            ),
            "multidim_oob_positive_tuple": lambda op, x: op(
                x, dim=(1, 4), keepdim=False
            ),
            "multidim_oob_negative_tuple": lambda op, x: op(
                x, dim=(1, -4), keepdim=False
            ),
        }
        api_only_cases = {
            "single_dim_non_integer_float": lambda op, x: op(x, dim=1.5, keepdim=False),
            "single_dim_non_integer_string": lambda op, x: op(
                x, dim="1", keepdim=False
            ),
            "multidim_non_integer_float": lambda op, x: op(
                x, dim=(1, 1.5), keepdim=False
            ),
            "multidim_non_integer_string": lambda op, x: op(
                x, dim=(1, "2"), keepdim=False
            ),
            "multidim_non_integer_none": lambda op, x: op(
                x, dim=(1, None), keepdim=False
            ),
            "multidim_invalid_container_set": lambda op, x: op(
                x, dim={1, 2}, keepdim=False
            ),
        }
        return x, ops, shared_cases, api_only_cases

    def _get_single_dim_reduction_invalid_dim_cases(self):
        x = cached_randn((3, 5, 64), dtype=torch.float32)
        ops = {
            "min": torch.min,
            "aminmax": torch.aminmax,
        }
        shared_cases = {
            "single_dim_oob_positive": lambda op, x: op(x, dim=3, keepdim=False),
            "single_dim_oob_negative": lambda op, x: op(x, dim=-4, keepdim=False),
        }
        api_only_cases = {
            "tuple_dim_not_supported": lambda op, x: op(x, dim=(1, 2), keepdim=False),
            "single_dim_non_integer_float": lambda op, x: op(x, dim=1.5, keepdim=False),
            "single_dim_non_integer_string": lambda op, x: op(
                x, dim="1", keepdim=False
            ),
        }
        return x, ops, shared_cases, api_only_cases

    @expects_raise
    def test_core_reduction_invalid_dims_api(self):
        x, ops, shared_cases, api_only_cases = (
            self._get_core_reduction_invalid_dim_cases()
        )

        for op_name, op in ops.items():
            for case_name, case_fn in {**shared_cases, **api_only_cases}.items():
                with self.subTest(op=op_name, case=case_name):
                    with pytest.raises(Exception) as exc_info:
                        case_fn(op, x)
                    print(
                        f"{op_name}/{case_name}: "
                        f"{exc_info.type.__name__}: {exc_info.value!r}"
                    )

    @expects_raise
    def test_core_reduction_invalid_dims_spyre(self):
        x, ops, shared_cases, _ = self._get_core_reduction_invalid_dim_cases()

        for op_name, op in ops.items():
            for case_name, case_fn in shared_cases.items():
                with self.subTest(op=op_name, case=case_name):
                    with pytest.raises(Exception) as exc_info:
                        _compile_and_run(
                            lambda x, _op=op, _case_fn=case_fn: _case_fn(_op, x),
                            (x,),
                            "spyre",
                        )
                    print(
                        f"{op_name}/{case_name}: "
                        f"{exc_info.type.__name__}: {exc_info.value!r}"
                    )

    @expects_raise
    def test_single_dim_reduction_invalid_dims_api(self):
        x, ops, shared_cases, api_only_cases = (
            self._get_single_dim_reduction_invalid_dim_cases()
        )

        for op_name, op in ops.items():
            for case_name, case_fn in {**shared_cases, **api_only_cases}.items():
                with self.subTest(op=op_name, case=case_name):
                    with pytest.raises(Exception) as exc_info:
                        case_fn(op, x)
                    print(
                        f"{op_name}/{case_name}: "
                        f"{exc_info.type.__name__}: {exc_info.value!r}"
                    )

    @expects_raise
    def test_single_dim_reduction_invalid_dims_spyre(self):
        x, ops, shared_cases, _ = self._get_single_dim_reduction_invalid_dim_cases()

        for op_name, op in ops.items():
            for case_name, case_fn in shared_cases.items():
                with self.subTest(op=op_name, case=case_name):
                    with pytest.raises(Exception) as exc_info:
                        _compile_and_run(
                            lambda x, _op=op, _case_fn=case_fn: _case_fn(_op, x),
                            (x,),
                            "spyre",
                        )
                    print(
                        f"{op_name}/{case_name}: "
                        f"{exc_info.type.__name__}: {exc_info.value!r}"
                    )

    def test_count_non_zero_round_up_cpu(self, x, roundup: int, dim: int):
        # Custom op with no aten counterpart, so there is no eager path.
        self.compare_with_cpu(
            lambda x: torch.ops.spyre.count_non_zero_round_up(x, roundup, dim),
            x,
            run_eager=False,
            atol=0,
            rtol=0,  # counts are integers; any per-core rounding bug must show
        )

    def test_count_non_zero_div_ceil_cpu(self, x, divisor: int, dim: int):
        self.compare_with_cpu(
            lambda x: torch.ops.spyre.count_non_zero_div_ceil(x, divisor, dim),
            x,
            run_eager=False,
            atol=0,
            rtol=0,  # counts are integers; any per-core rounding bug must show
        )

    @expects_raise
    def test_count_non_zero_non_power_of_two_rejected(self):
        x = _sparse_randn((64, 256))
        with pytest.raises(RuntimeError, match="must be a power of two"):
            _compile_and_run(
                lambda x: torch.ops.spyre.count_non_zero_round_up(x, 3, 0),
                [x],
                "spyre",
            )

    @expects_raise
    def test_count_non_zero_fp16_reduced_dim_too_long_rejected(self):
        # fp16 can reduce at most 1023 elements (spec limit).
        x = _sparse_randn((1024, 64))
        with pytest.raises(RuntimeError, match="at most 1023 elements"):
            _compile_and_run(
                lambda x: torch.ops.spyre.count_non_zero_div_ceil(x, 4, 0),
                [x],
                "spyre",
            )

    @expects_raise
    def test_count_non_zero_fp16_constant_too_large_rejected(self):
        x = _sparse_randn((64, 256))
        with pytest.raises(RuntimeError, match="exceeds 1024"):
            _compile_and_run(
                lambda x: torch.ops.spyre.count_non_zero_round_up(x, 2048, 0),
                [x],
                "spyre",
            )

    def test_topk_cpu(self, x, k: int, dim: int, largest: bool = True):
        # Values and indices both. The inputs are unique along dim, so there is
        # a single correct index (tie-breaking can differ between backends).
        def fn(x):
            return torch.topk(x, k, dim=dim, largest=largest)

        self.compare_values_and_indices(fn, x)

    def test_histc_cpu(self, x, bins: int, min: float, max: float):
        # CPU histc has no integer kernel, so the reference counts the fp32 copy
        # and is cast back; counts are whole numbers, so the comparison is exact.
        counts = torch.histc(x.float(), bins=bins, min=min, max=max)
        if x.dtype == torch.float16:
            # The lx wraps append an op to an fp16 result, so they need a
            # reference they can apply the same op to.
            ref = {"dlfloat16_reference": counts.double()}
        else:
            ref = {"cpu_eager_result": counts.to(x.dtype)}
        self.compare_with_cpu(
            lambda x: torch.histc(x, bins=bins, min=min, max=max),
            x,
            atol=0,
            rtol=0,
            cpu_compile=False,
            **ref,
        )

    def test_histc_bin_ids_stay_intact(self):
        # The bin ids are the cached device ramp, shared between calls. With 128 bins
        # the count has their shape and dtype, the case a memory planner would reuse
        # a buffer for, so check the shared ramp after each of two calls.
        x = torch.randint(0, 128, (192,), dtype=torch.int32)
        ref = torch.histc(x.float(), bins=128, min=0, max=127).to(torch.int32)
        device = torch.empty(1, device="spyre").device
        for _ in range(2):
            out = _compile_and_run(
                lambda x: torch.histc(x, bins=128, min=0, max=127), [x], "spyre"
            )
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            ids = spyre_arange_tensor(128, device, torch.float32)
            torch.testing.assert_close(
                ids.cpu(), torch.arange(128, dtype=torch.float32), rtol=0, atol=0
            )

    def test_histc_path_by_table_size(self):
        # N x 128 bins x 4 bytes is exactly 16 MB at N = 32768, the largest table
        # the device counts. One element more is counted on the CPU.
        for n, on_cpu in ((32768, False), (32769, True)):
            x = torch.randint(0, 128, (n,), dtype=torch.int32)
            ref = torch.histc(x.float(), bins=128, min=0, max=127).to(torch.int32)
            for compile_mode in (True, False):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    out = _compile_and_run(
                        lambda x: torch.histc(x, bins=128, min=0, max=127),
                        [x],
                        "spyre",
                        compile=compile_mode,
                    )
                torch.testing.assert_close(out, ref, rtol=0, atol=0)
                self.assertEqual(
                    _histc_counted_on_cpu(caught),
                    on_cpu,
                    f"N={n}, compile={compile_mode}",
                )

    def test_histc_second_length_counted_on_cpu(self):
        # A second input length makes Dynamo recompile with a symbolic length.
        # The count needs the length at compile time, so that program counts on
        # the CPU, for every later length too.
        torch._dynamo.reset()
        compiled = torch.compile(lambda x: torch.histc(x, bins=128, min=0, max=127))
        for n, on_cpu in ((192, False), (256, True), (320, True)):
            x = torch.randint(0, 128, (n,), dtype=torch.int32)
            ref = torch.histc(x.float(), bins=128, min=0, max=127).to(torch.int32)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out = compiled(x.to(utils_inductor.DEVICE)).cpu()
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            self.assertEqual(_histc_counted_on_cpu(caught), on_cpu, f"N={n}")

    def test_histc_declared_dynamic_length_counted_on_cpu(self):
        # A 1-D tensor's only dim is its stick dim, which cannot be declared
        # dynamic, so a symbolic length reaches histc through a flatten. It is
        # counted on the CPU: one program for the whole declared range.
        torch._dynamo.reset()
        spec = {0: {"min": 64, "max": 512, "granularity": 64}}
        compiled = torch.compile(
            lambda x: torch.histc(x.flatten(), bins=128, min=0, max=127),
            fullgraph=True,
        )
        # Caches off: a hit on the FX graph cache adds the cached graph's guards.
        with torch._inductor.config.patch(force_disable_caches=True):
            for rows in (192, 320):
                x = torch.randint(0, 128, (rows, 64), dtype=torch.int32)
                ref = torch.histc(x.flatten().float(), bins=128, min=0, max=127)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    out = compiled(x.to(utils_inductor.DEVICE, dynamic=spec)).cpu()
                torch.testing.assert_close(out, ref.to(torch.int32), rtol=0, atol=0)
                self.assertTrue(_histc_counted_on_cpu(caught), f"rows={rows}")
                narrowed = [
                    str(w.message)
                    for w in caught
                    if issubclass(w.category, DeclaredRangeNarrowedWarning)
                ]
                self.assertFalse(narrowed, "\n".join(narrowed))

    @expects_raise
    def test_histc_argument_errors(self):
        # torch's own argument checks. Compiled, torch's meta function raises
        # them; eager dispatch skips it, so spyre_histc repeats them.
        x = torch.rand((64,))
        # Message fragment: (the error compiled, the arguments). Eager, each is a
        # plain RuntimeError. torch's meta function has no finite-range check, so
        # compiled that one is raised by spyre_histc, inside the backend compile.
        cases = {
            "bins must be > 0": (TorchRuntimeError, {"bins": 0, "min": 0, "max": 1}),
            "max must be larger than min": (
                TorchRuntimeError,
                {"bins": 8, "min": 1, "max": 0},
            ),
            "is not finite": (
                BackendCompilerFailed,
                {"bins": 8, "min": 0, "max": float("inf")},
            ),
        }
        for fragment, (compiled_error, kwargs) in cases.items():
            for compile_mode in (True, False):
                expected = compiled_error if compile_mode else RuntimeError
                with pytest.raises(expected, match=fragment) as excinfo:
                    _compile_and_run(
                        lambda x, _kw=kwargs: torch.histc(x, **_kw),
                        [x],
                        "spyre",
                        compile=compile_mode,
                    )
                self.assertIs(excinfo.type, expected)
        # An eager call that raised must leave the next eager call working. Called
        # directly: _compile_and_run resets the compile caches between calls.
        x_dev = x.to("spyre")
        with pytest.raises(RuntimeError, match="bins must be > 0"):
            torch.histc(x_dev, bins=0)
        out = torch.histc(x_dev, bins=8, min=0, max=1)
        assert out is not None
        torch.testing.assert_close(
            out.cpu(), torch.histc(x, bins=8, min=0, max=1), rtol=0, atol=0
        )

    def test_topk_sparse_input(self):
        # amax over the stick dim produces a sparse output (constant 0 in the
        # rightmost device coord). topk.ddl does not accept sparse inputs
        # (#4732), so the input is restickified onto a size-1 dim first.
        x = unique_randn_along_dim((32, 32, 64), dim=-1)
        self.compare_with_cpu(
            lambda x: torch.topk(torch.amax(x, dim=-1), 4, dim=-1)[0],
            x,
            run_eager=False,
        )

    def test_topk_reshaped_view_input(self):
        # Issue #5850: A view/reshape feeding topk inside the compiled graph,
        # 3D topk, 3D transposed topk, and single-row 2D topk must compile and
        # produce correct values and indices.
        x = unique_randn_along_dim((8, 768), dim=-1, dtype=torch.float16).view(
            2, 4 * 768
        )
        self.compare_with_cpu(
            lambda t: t.view(8, 768).topk(8, dim=-1)[0],
            x,
            run_eager=False,
        )
        self.compare_with_cpu(
            lambda t: t.view(8, 768).contiguous().topk(8, dim=-1)[0],
            x,
            run_eager=False,
        )

        # 3D view feeding topk
        x3d_view = unique_randn_along_dim(
            (2, 4, 768), dim=-1, dtype=torch.float16
        ).view(8, 768)
        self.compare_with_cpu(
            lambda t: t.view(2, 4, 768).topk(8, dim=-1)[0],
            x3d_view,
            run_eager=False,
        )

        # 3D topk(dim=-1) on [B, n, C]
        x3d = unique_randn_along_dim((8, 4, 768), dim=-1, dtype=torch.float16)
        self.compare_with_cpu(
            lambda t: t.topk(8, dim=-1)[0],
            x3d,
            run_eager=False,
        )

        # 3D transposed topk(dim=1)
        self.compare_with_cpu(
            lambda t: t.transpose(1, 2).topk(8, dim=1)[0],
            x3d,
            run_eager=False,
        )

        # Single-row 2D input [1, 256] with k=3
        x_single = unique_randn_along_dim((1, 256), dim=-1, dtype=torch.float16)
        self.compare_with_cpu(
            lambda t: t.topk(3, dim=-1)[0],
            x_single,
            run_eager=False,
        )

        # Check values and exact indices on float32 without ties
        x32 = unique_randn_along_dim(
            (8, 256), dim=-1, dtype=torch.float32, min_val=-50.0, max_val=50.0
        ).view(2, 4 * 256)
        self.compare_with_cpu(
            lambda t: t.view(8, 256).topk(8, dim=-1)[0],
            x32,
            run_eager=False,
        )
        self.compare_with_cpu(
            lambda t: t.view(8, 256).topk(8, dim=-1)[1],
            x32,
            run_eager=False,
        )

    def test_topk_view_exact_values_and_indices(self):
        # #5850: topk over a view whose non-reduction dim is split across two host
        # dims. Distinct rows, so a row that reads another row's data, or a wrong
        # index, cannot pass. The synthetic-stick output makes the size-1 input
        # restickify valid; a real-stick output with that input gives wrong rows.
        for dtype in (torch.float16, torch.float32):
            x = _distinct_rows(8, 768, dtype).reshape(2, 3072)
            self.compare_with_cpu(
                lambda t: t.view(8, 768).topk(8, dim=-1)[0], x, run_eager=False
            )
            self.compare_with_cpu(
                lambda t: t.view(8, 768).topk(8, dim=-1)[1],
                x,
                run_eager=False,
            )

    def test_topk_view_not_materialized(self):
        # #5850 / #6584: a view must not cost an extra full-tensor copy. Counts the
        # Pointwise buffers after restickify insertion; a view input must add none
        # beyond what the same data as a plain tensor needs.
        import torch_spyre._inductor.passes as _passes
        from torch._inductor.ir import ComputedBuffer, Pointwise as _Pointwise

        def pointwise_count(fn, x):
            counts = []
            insert_restickify = _passes.insert_restickify

            def capturing(graph):
                insert_restickify(graph)
                counts.append(
                    sum(
                        isinstance(op, ComputedBuffer)
                        and isinstance(op.data, _Pointwise)
                        for op in flat_view(graph.operations)
                    )
                )

            with mock.patch.object(_passes, "insert_restickify", capturing):
                torch.compile(fn, dynamic=False, fullgraph=True)(
                    x.to(utils_inductor.DEVICE)
                )
            return counts[-1]

        plain = _distinct_rows(8, 768, torch.float16)
        plain_count = pointwise_count(lambda t: t.topk(8, dim=-1)[0], plain)
        for src_shape, view_fn in (
            ((2, 3072), lambda t: t.view(8, 768).topk(8, dim=-1)[0]),
            ((8, 768), lambda t: t.view(2, 4, 768).topk(8, dim=-1)[0]),
        ):
            x = plain.reshape(src_shape)
            self.assertLessEqual(pointwise_count(view_fn, x), plain_count)

    def test_prod_over_split_view(self):
        # #5850: the view that stops topk is fine for prod, whose output is already
        # a synthetic stick, so the failure is specific to topk's output candidates.
        # Row r holds r + 1 twos among ones, so the products 2, 4, ... 256 differ.
        x = torch.ones(8, 768)
        for r in range(8):
            x[r, r * 37 : r * 37 + r + 1] = 2.0
        self.compare_with_cpu(
            lambda t: t.view(8, 768).prod(-1),
            x.reshape(2, 3072).to(torch.float16),
            run_eager=False,
        )

    def test_topk_fused_softmax_router(self, width: int):
        # Fused softmax->topk: the producer's layout reaches topk through the
        # restickify graph, so the reduction dim must be pushed off the stick
        # instead of inherited. Stick-aligned and unaligned widths both covered.
        x = unique_randn_along_dim((64, width), dim=-1)
        self.compare_with_cpu(
            lambda x: torch.topk(torch.softmax(x, dim=-1), 4, dim=-1)[0],
            x,
            run_eager=False,
        )

    def test_non_zero_pos_to_idx_cpu(self, x, dim: int, padval: float):
        # Reference is the registered CPU kernel; exact match since the counter
        # is an integer below the scan dim, which the lowering caps at 1024 for fp16.
        def fn(x):
            return torch.ops.spyre.non_zero_pos_to_idx(x, dim, padval)

        self.compare_with_cpu(fn, x, run_eager=False, atol=0, rtol=0)

    def test_non_zero_pos_to_idx_fused_cpu(self, x, dim: int, padval: float):
        # Doubling keeps the zero pattern and stays exact in fp16 (at most 198);
        # the consumer adds 1.0 to every counter and pad value. A float constant:
        # an fp32 input gives an int32 result, whose int constant would be a real
        # int32 buffer that the fp32-held counter cannot be added to.
        def fn(x):
            return torch.ops.spyre.non_zero_pos_to_idx(x * 2, dim, padval) + 1.0

        self.compare_with_cpu(fn, x, run_eager=False, atol=0, rtol=0)

    def test_sort_cpu(self, x, dim: int, descending: bool):
        # A sort only permutes its input, so values and indices are compared
        # exactly (the default tolerance would let integer indices through off by
        # ~10%). The decomposition is always stable, so the indices must match
        # CPU's stable sort, ties included.
        def fn(x):
            return torch.sort(x, dim=dim, descending=descending, stable=True)

        if x.dtype != torch.float16:
            self.compare_with_cpu(fn, x, atol=0, rtol=0)
            return
        # fp16 values go through DLFloat16, so they get a tolerance (the indices
        # are still exact). Host infinities are finite +/-2^32 on device. The sort
        # preserves them, but the additional LX arithmetic may overflow to NINF.
        ref_input = x.to(torch.float64)
        ref_input = torch.where(
            torch.isinf(ref_input),
            ref_input.sign() * DLFLOAT16_INF_SENTINEL,
            ref_input,
        )
        ref_values, ref_indices = fn(ref_input)
        ref_values = _dlfloat16_saturating_ref(ref_values)
        self.compare_values_and_indices(fn, x, (ref_values, ref_indices))

    def test_masking_ops_cpu(self, op, x, k: int, dim: int, fill_value: float):
        _, indices = torch.topk(x, k, dim=dim, largest=True)
        indices = indices.to(x.dtype)

        def fn(x, indices):
            return op(x, indices, dim, fill_value)

        compiled_fn = torch.compile(fn)
        result_spyre = compiled_fn(x.to("spyre"), indices.to("spyre")).cpu()
        expected = fn(x, indices)

        torch.testing.assert_close(result_spyre, expected, atol=0.1, rtol=0.1)

    def test_keep_by_index_moe_router(self):
        """Repro: keep_by_index router mask -> SpyreReduction stick clash.

        Isolates the blocker from Gemma-4 MoE prefill router with keep_by_index.
        The reduction on k-dimension needs to find the indices read (which has k)
        instead of the values read to encode splits correctly.
        Real shapes: T=64 tokens, E=128 experts, K=8 top-K.
        """
        T, E, K = 64, 128, 8

        def keep_by_index_tail(probs, sel):
            mask = torch.ops.spyre.keep_by_index(probs, sel, -1, 0.0)
            return mask / mask.sum(-1, keepdim=True)

        probs = torch.rand(T, E, dtype=torch.float16)
        sel = (torch.rand(T, K) * E).floor().to(torch.float16)

        probs_dev = probs.to("spyre")
        sel_dev = sel.to("spyre")

        out = torch.compile(keep_by_index_tail, dynamic=False)(probs_dev, sel_dev)
        out_c = out.cpu()

        ref_mask = torch.ops.spyre.keep_by_index(probs, sel, -1, 0.0)
        ref = ref_mask / ref_mask.sum(-1, keepdim=True)

        assert out.shape == (T, E)
        torch.testing.assert_close(out_c.float(), ref.float(), atol=1e-2, rtol=1e-2)

    def test_topk_keep_by_index_moe_router(self):
        T, E, K = 64, 128, 8

        def route(probs):
            _, indices = torch.topk(probs, K, dim=-1)
            weights = torch.ops.spyre.keep_by_index(probs, indices, -1, 0.0)
            return weights / weights.sum(-1, keepdim=True)

        levels = torch.arange(E, dtype=torch.float16) / 16
        signs = torch.where(torch.arange(T) % 2 == 0, 1, -1)
        probs = torch.softmax(signs[:, None] * levels, dim=-1)

        expected = route(probs)
        result = torch.compile(route, dynamic=False)(probs.to("spyre")).cpu()

        torch.testing.assert_close(result, expected, atol=1e-2, rtol=1e-2)

    def test_topk_rows_past_lx(self, rows: int, k: int):
        x = torch.sigmoid(
            torch.randn(rows, 512, generator=torch.Generator().manual_seed(rows))
        ).half()
        values, indices = torch.compile(
            lambda x: torch.topk(x, k, dim=-1), dynamic=False
        )(x.to("spyre"))
        values, indices = values.cpu().float(), indices.cpu().long()
        expected = torch.topk(x.float(), k, dim=-1).values
        assert ((indices >= 0) & (indices < 512)).all()
        torch.testing.assert_close(
            x.float().gather(1, indices), values, atol=2e-3, rtol=0
        )
        torch.testing.assert_close(
            values.sort(-1).values, expected.sort(-1).values, atol=2e-3, rtol=0
        )

    def test_topk_long_scan_read_by_pointwise(self):
        # A k=1 topk over a dim of 1024 off the stick, each output read by a
        # pointwise op, so LX planning could keep the topk outputs in LX (#6652).
        # randn has no ties, and doubling is exact.
        x = torch.randn(8, 1024, 128, generator=torch.Generator().manual_seed(1024))

        def fn(t):
            values, indices = torch.topk(t, 1, dim=1)
            return values * 2.0, indices.to(torch.float32) * 2.0

        values, indices = torch.compile(fn, dynamic=False)(x.to("spyre"))
        want_values, want_indices = torch.max(x, dim=1, keepdim=True)
        assert torch.equal(values.cpu(), want_values * 2.0)
        assert torch.equal(indices.cpu(), want_indices.to(torch.float32) * 2.0)

    def test_topk_wide_dim_int64_indices(
        self, n: int, k: int, dtype: torch.dtype, rows: int = 4
    ):
        # float32 indices are exact to 2**24, so a float32 topk gives exact int64
        # indices at any width up to a full vocabulary (#5847); a float16/bfloat16
        # dim past its index limit is ranked in float32. Each row holds k, k-1,
        # ..., 1 at random positions on a zero background.
        g = torch.Generator().manual_seed(n)
        x = torch.zeros(rows, n)
        positions = torch.stack(
            [torch.randperm(n, generator=g)[:k] for _ in range(rows)]
        )
        want = torch.arange(k, 0, -1).float().expand(rows, k).contiguous()
        x.scatter_(1, positions, want)
        x, want = x.to(dtype), want.to(dtype)

        def fn(x):
            return torch.topk(x, k, dim=-1)

        values, indices = torch.compile(fn, dynamic=False)(x.to("spyre"))
        assert indices.dtype == torch.int64
        assert torch.equal(values.cpu(), want)
        assert torch.equal(indices.cpu(), positions)

    def test_topk_split_ties_lowest_index_first(self, rows: int, k: int):
        # A float32 dim of 131,072 over a few rows is ranked in chunks stacked as
        # rows, then over the candidates. 64 distinct small integers make ties
        # everywhere; among equal values the lowest index must still come first,
        # as a stable descending sort gives.
        n = 131072
        g = torch.Generator().manual_seed(rows * k)
        x = torch.randint(0, 64, (rows, n), generator=g).float()

        def fn(x):
            values, indices = torch.topk(x, k, dim=-1)
            return values, indices.to(torch.int64)

        values, indices = torch.compile(fn, dynamic=False)(x.to("spyre"))
        want = torch.sort(x, dim=-1, descending=True, stable=True)
        assert torch.equal(values.cpu(), want.values[:, :k])
        assert torch.equal(indices.cpu(), want.indices[:, :k])

    def test_topk_of_upcast_one_row(self, shape):
        # With one row the topk's reduced stick can move only onto the size-1 dim,
        # so a restickify reads the staggered float16 -> float32 upcast; it must
        # be restored to STANDARD first. 1-D runs as one row.
        n = shape[-1]
        x = ((torch.arange(n) * 7 % 1000) - 500).half().reshape(shape)

        def fn(x):
            return torch.topk(x.float(), 4, dim=-1)

        values, indices = torch.compile(fn, dynamic=False)(x.to("spyre"))
        values, indices = values.cpu(), indices.cpu()
        want = torch.topk(x.float(), 4, dim=-1).values
        assert torch.equal(values, want)
        assert torch.equal(x.float().gather(-1, indices), want)

    def test_topk_fp16_wide_dim_nan_and_ties(self):
        # Ranked in float32 past the float16 index limit, a topk still ranks a
        # NaN of either sign first, and equal values lowest index first, as the
        # float16 topk does. A host-made NaN can carry the sign bit, which the
        # float32 topk would rank last.
        n = 2048
        x = torch.full((3, n), -5.0)
        x[0, [n // 3, n - 1]] = 20.0
        x[1, n // 2] = -float("nan")
        x[1, n // 4] = 20.0
        x[2] = 1.0
        x = x.half()

        def fn(x):
            return torch.topk(x, 2, dim=-1)

        values, indices = torch.compile(fn, dynamic=False)(x.to("spyre"))
        values, indices = values.cpu(), indices.cpu()
        assert indices.tolist() == [[n // 3, n - 1], [n // 2, n // 4], [0, 1]]
        assert values[1, 0].isnan()
        assert values[[0, 2]].tolist() == [[20.0, 20.0], [1.0, 1.0]]

    @expects_raise
    def test_sort_one_row_past_index_limit_rejected(self):
        # A topk past the float16/bfloat16 index limit is ranked in float32, but a
        # one-row sort (k = n, so peeled) then fails in padding.py with an
        # assertion. Until that compiles, the sort is rejected with a clear error.
        # TODO: when it compiles, replace this with a positive test.
        for dtype, n in ((torch.float16, 1025), (torch.bfloat16, 257)):
            for shape, dim in (((1, n), 1), ((n, 1), 0), ((n,), 0)):
                x = torch.randperm(n).to(dtype).reshape(shape)
                with pytest.raises(Exception, match="the indices are held in"):
                    _compile_and_run(lambda x: torch.sort(x, dim=dim), [x], "spyre")

    def test_min_tuple_output_keepdim0(self):
        x = unique_randn_along_dim((5, 7), dim=1)
        self.compare_with_cpu(
            lambda x: torch.min(x, dim=1, keepdim=False),
            x,
            run_eager=False,
        )

    def test_to_int_floored_base(self, src, dst):
        # Integers, and fractions of both signs: floor rounds -0.5 to -1 where a
        # cast truncates it to 0. Every value is exact in float16 and bfloat16.
        values = torch.tensor([-3.0, -2.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.5, 3.0, 1000.0])
        x = values.repeat(8, 7)[:, :64].contiguous().to(src)
        # A compiled-graph op with no CPU kernel, so the reference is given.
        ref = torch.floor(x).to(dst)
        self.compare_with_cpu(
            lambda t: torch.ops.spyre.to_int_floored(t, dst),
            x,
            atol=0,
            rtol=0,
            run_eager=False,
            cpu_eager_result=ref,
            cpu_compile_result=ref,
        )

    def test_argmax_of_staggered_input_base(self, rows):
        # A float32 upcast of a float16 input is staggered on the device; the
        # topk reads it through an element-arrangement shuffle.
        x = cached_randn((rows, 256))
        self.compare_with_cpu(
            lambda t: torch.argmax(t.float(), dim=-1),
            x,
            atol=0,
            rtol=0,
            run_eager=False,
        )

    def test_topk_of_staggered_base(self, x, mode, dim, k, low, scale):
        # The input reaches topk through a cast that leaves it staggered ("up":
        # 16-bit -> fp32, "down": fp32 -> 16-bit). The reference is a stable CPU sort
        # of what the device holds, so values, ids and tie order are checked exactly.
        src, ref_in, cast = _stag_prepare(x, mode, low)
        if scale:
            ref_in = ref_in * 2.0

        def fn(t):
            y = cast(t)
            if scale:
                y = y * 2.0
            values, indices = torch.topk(y, k, dim=dim)
            return values, indices.to(torch.int64)

        torch._dynamo.reset()
        dev_v, dev_i = torch.compile(fn, dynamic=False)(src.to(utils_inductor.DEVICE))
        _stag_check(dev_v, dev_i, ref_in, dim, k)

    def test_sort_of_staggered_base(self, x, mode, dim, descending, low):
        # Same idea as the topk case, for a stable sort of the whole dim.
        src, ref_in, cast = _stag_prepare(x, mode, low)

        def fn(t):
            return torch.sort(cast(t), dim=dim, descending=descending, stable=True)

        torch._dynamo.reset()
        dev_v, dev_i = torch.compile(fn, dynamic=False)(src.to(utils_inductor.DEVICE))
        _stag_check(dev_v, dev_i, ref_in, dim, ref_in.size(dim), descending)

    def test_arg_reduce_of_staggered_base(self, op, x, mode, dim, low, keepdim, scale):
        # argmax / argmin of a staggered input. The lowest index wins a tie, as in
        # PyTorch, so the index is compared exactly with the host one.
        src, ref_in, cast = _stag_prepare(x, mode, low)
        if scale:
            ref_in = ref_in * 2.0

        def fn(t):
            y = cast(t)
            if scale:
                y = y * 2.0
            return op(y, dim=dim, keepdim=keepdim).to(torch.int64)

        want = op(ref_in, dim=dim, keepdim=keepdim)
        torch._dynamo.reset()
        got = torch.compile(fn, dynamic=False)(src.to(utils_inductor.DEVICE)).cpu()
        assert got.shape == want.shape
        assert torch.equal(got, want), (
            f"{mode} {tuple(x.shape)} dim={dim}: "
            f"{(got != want).sum().item()}/{want.numel()} indices differ"
        )

    def test_arg_reduce_base(self, op, shape, dtype, view, reductions):
        # The rows hold the cases argmax must break like PyTorch, where the
        # lowest index wins a tie and a NaN of either sign wins over any number:
        # row 0 ties its max at three columns, row 1 ties +inf, row 2 holds two
        # NaN and a +inf, row 3 is all -inf, row 4 all equal, row 5 holds one NaN
        # with the sign bit set, and row 6 a negative NaN before a positive one;
        # the rest are random. The device topk ranks a negative NaN last in
        # float32; float16/bfloat16 rank every NaN first, lowest index first.
        # view takes them as they are, down dim 0 ("transposed", or
        # "transposed_in_graph" with the transpose taken in the compiled graph),
        # along them through a transpose of the transposed input taken in the graph
        # ("transposed_back_in_graph"), the last of each 4 rows ("last_position"),
        # row 0 or row 2 alone (row 2 also as [1, v] or [1, 1, v]), or only their
        # first column; "rows_3d" views them as [2, rows / 2, v] in the graph,
        # "batches_of_1024" takes them as [rows / 1024, 1024, v], and "scalar" is a
        # 0-dim input.
        if view == "scalar":
            x = torch.tensor(2.5)
        else:
            rows, v = shape
            x = torch.randn(shape, generator=torch.Generator().manual_seed(rows * v))
            x[0, [3, v // 2, v - 1]] = 9.0
            x[1, [5, 9]] = float("inf")
            x[2, [v - 1, 11]] = float("nan")
            x[2, 4] = float("inf")
            x[3] = float("-inf")
            x[4] = 1.0
            x[5, 13] = -float("nan")
            x[6, [7, v - 2]] = torch.tensor([-float("nan"), float("nan")])
            if view in ("transposed", "transposed_back_in_graph"):
                x = x.T.contiguous()
            elif view == "tied_row":
                x = x[0]
            elif view == "nan_row":
                x = x[2]
            elif view == "nan_row_2d":
                x = x[2:3]
            elif view == "nan_row_3d":
                x = x[2:3].unsqueeze(0)
            elif view == "first_column":
                x = x[:, :1].contiguous()
            elif view == "batches_of_1024":
                x = x.view(rows // 1024, 1024, v)
        # Indices are exact, so compare them exactly. The CPU reference reads the
        # card-rounded input, as float16 and bfloat16 round to DLFloat16 on the
        # device and make more ties.
        x = x.to(dtype).to("spyre").cpu()

        def fn(t):
            if view in ("transposed_in_graph", "transposed_back_in_graph"):
                t = t.T
            elif view == "last_position":
                t = t.view(t.shape[0] // 4, 4, t.shape[1])[:, -1, :]
            elif view == "rows_3d":
                t = t.view(2, t.shape[0] // 2, t.shape[1])
            return tuple(op(t, dim=dim, keepdim=keepdim) for dim, keepdim in reductions)

        self.compare_with_cpu(fn, x, atol=0, rtol=0)

    @expects_raise
    def test_argmax_of_too_long_dim_rejected(self):
        # TODO: positive once a dim longer than 2**24 elements is ranked with an
        # exact index (a second level of chunks, or an int32 index).
        x = torch.zeros(1, (1 << 24) + 1)
        # The decomposition refuses it, so the error surfaces from the backend
        # compile rather than from a lowering.
        with pytest.raises(BackendCompilerFailed, match=r"at most 16777216 have an"):
            self.compare_with_cpu(lambda t: torch.argmax(t, dim=-1), x, run_eager=False)

    def test_arg_reduce_longest_reduced_precision_dim(self):
        # The longest float16/bfloat16 dim ranked exactly: 1024 chunks, so chunk
        # indices l past 256 (exact in DLFloat16 but not in bfloat16), and a tail
        # of 1023. Each row's max is planted at a different l, and in the tail.
        rows, v = 64, 1025 * 1024 - 1
        x = torch.randn(rows, v, generator=torch.Generator().manual_seed(v))
        for r in range(rows):
            x[r, (r * 16411 + 1023) % v] = 100.0
        x[0, v - 1] = 100.0  # a tie in the tail: the head's earlier index wins
        x[1, v - 2] = 200.0  # a tail that wins
        for dtype in (torch.float16, torch.bfloat16):
            xd = x.to(dtype).to("spyre").cpu()
            self.compare_with_cpu(
                lambda t: (torch.argmax(t, dim=-1), torch.argmin(t, dim=-1)),
                xd,
                atol=0,
                rtol=0,
            )

    def test_arg_reduce_longer_reduced_precision_dim(self):
        # A float16/bfloat16 dim past 1025 chunks, whose chunk index would pass
        # 1024, is ranked in float32. Rows plant their max past the old cap, tie
        # it with an earlier one, or hold a NaN: a positive one, a NaN with the
        # sign bit set before a positive one, one alone, or two of them. The upcast
        # keeps a NaN's sign bit, so the rank key makes every NaN positive first.
        rows, v, nan = 8, 1025 * 1024, float("nan")
        x = torch.randn(rows, v, generator=torch.Generator().manual_seed(v))
        x[0, v - 1] = 100.0
        x[1, [5, v - 2]] = 100.0
        x[2, v // 2] = nan
        x[3, [700_000, 900_000]] = torch.tensor([-nan, nan])
        x[4, 1_000_000] = -nan
        x[5, [600_000, 1_040_000]] = -nan
        for dtype in (torch.float16, torch.bfloat16):
            xd = x.to(dtype).to("spyre").cpu()
            self.compare_with_cpu(
                lambda t: (torch.argmax(t, dim=-1), torch.argmin(t, dim=-1)),
                xd,
                atol=0,
                rtol=0,
            )

    @expects_raise
    def test_arg_reduce_longer_reduced_precision_dim_with_tail_rejected(self):
        # TODO(#6686): positive once a float16/bfloat16 dim past 1,049,599
        # elements with a tail is ranked; today its upcast's head and tail are
        # read out of order, so it is refused.
        x = torch.zeros(8, 1025 * 1024 + 300, dtype=torch.float16)
        torch._dynamo.reset()
        with pytest.raises(BackendCompilerFailed, match=r"only a multiple of 1024"):
            torch.compile(lambda t: torch.argmax(t, dim=-1), dynamic=False)(
                x.to("spyre")
            )

    def test_arg_reduce_of_merged_view(self):
        # A reduction over a dim of a view that merges dims, taken in the graph,
        # which a topk can read from the wrong rows (#6880): one topk (8 rows),
        # and a chunked dim with a tail (2200 rows), whose head and tail get
        # buffers of their own.
        for shape, dtype in (
            ((2, 4, 256), torch.float16),
            ((2, 4, 256), torch.float32),
            ((2, 1100, 64), torch.float16),
            ((2, 1100, 64), torch.float32),
        ):
            x = torch.randn(shape, generator=torch.Generator().manual_seed(shape[1]))
            x[1, shape[1] - 1, :] = 50.0  # the max in the last merged row
            xd = x.to(dtype).to("spyre").cpu()
            rows = shape[0] * shape[1]
            self.compare_with_cpu(
                lambda t: (
                    torch.argmax(t.view(rows, shape[2]), dim=0),
                    torch.argmin(t.view(rows, shape[2]), dim=0, keepdim=True),
                ),
                xd,
                atol=0,
                rtol=0,
            )

    def test_arg_reduce_of_merged_view_input(self):
        # The view merging dims taken on the device before the call, eager and
        # compiled, so the input keeps the device layout of [a, b, c]: over dim 0
        # (#6880), one topk and a chunked dim with a tail, and over the last dim,
        # as a sampler takes logits.view(-1, v).argmax(-1): with a tail (#6738),
        # whole chunks (Gemma-4's 262144), and one topk (#5850).
        for shape, dtype, dim in (
            ((2, 4, 256), torch.float16, 0),
            ((2, 4, 256), torch.float32, 0),
            ((2, 1100, 64), torch.float32, 0),
            ((8, 8, 32000), torch.float16, -1),
            ((8, 8, 32000), torch.float32, -1),
            ((8, 8, 262144), torch.float16, -1),
            ((8, 8, 1000), torch.float16, -1),
        ):
            x = torch.randn(shape, generator=torch.Generator().manual_seed(shape[2]))
            xd = x.to(dtype).to("spyre")
            view = xd.view(-1, shape[2])
            view_host = xd.cpu().view(-1, shape[2])
            for op in (torch.argmax, torch.argmin):
                want = op(view_host, dim=dim)
                torch._dynamo.reset()
                compiled = torch.compile(lambda t: op(t, dim=dim), dynamic=False)
                assert torch.equal(op(view, dim=dim).cpu(), want), (shape, dtype, op)
                assert torch.equal(compiled(view).cpu(), want), (shape, dtype, op)

    @expects_raise
    def test_spyre_arg_reduce_dim_out_of_range_rejected(self):
        # As torch.argmax: a dim out of range raises when the graph is traced.
        x = torch.zeros(8, 256)
        torch._dynamo.reset()
        with pytest.raises(Exception, match=r"Dimension out of range"):
            torch.compile(lambda t: torch.ops.spyre.argmax(t, 5), dynamic=False)(
                x.to("spyre")
            )

    def test_arg_reduce_integer(self):
        # Integer inputs are ranked in float32, exact for values of
        # magnitude up to 2**24: values near both ends of that range, ties
        # across rows and within a row, over the last dim, dim 0 and dim=None.
        cases = (
            ((8, 256), torch.int32),
            ((8, 32000), torch.int32),
            ((8, 256), torch.int64),
            ((64, 1025), torch.int64),
        )
        for shape, dtype in cases:
            g = torch.Generator().manual_seed(shape[0] * shape[1])
            x = torch.randint(-(1 << 20), 1 << 20, shape, generator=g)
            x[0, [3, shape[1] - 1]] = (1 << 24) - 1  # a tie at the top
            x[1, 7] = -(1 << 24) + 1
            x = x.to(dtype)
            self.compare_with_cpu(
                lambda t: (
                    torch.argmax(t, dim=-1),
                    torch.argmin(t, dim=0, keepdim=True),
                    torch.argmax(t),
                ),
                x,
                atol=0,
                rtol=0,
            )

    def test_arg_reduce_middle_dim(self):
        # A chunked dim with dims both before and after it, the one case where
        # the chunk topk hint orders more than one other dim: float32 with a tail
        # (the head is copied), and float16 without one.
        for shape, dtype in (
            ((4, 4100, 16), torch.float32),
            ((4, 4096, 64), torch.float16),
        ):
            x = torch.randn(shape, generator=torch.Generator().manual_seed(shape[1]))
            x[1, shape[1] - 1, :] = 50.0  # the max in the last row of the dim
            x[2, 3, 5] = float("nan")
            xd = x.to(dtype).to("spyre").cpu()
            self.compare_with_cpu(
                lambda t: (
                    torch.argmax(t, dim=1),
                    torch.argmin(t, dim=1, keepdim=True),
                ),
                xd,
                atol=0,
                rtol=0,
            )

    def test_spyre_arg_reduce_dtype(self):
        # spyre::argmax/argmin return the index in the dtype asked for. The eager
        # op raises by design, so the reference is torch.argmax on the host,
        # converted to that dtype.
        cases = (
            # (rows, v, input dtype, index dtype): chunked and single-topk dims
            (8, 32000, torch.float32, torch.float32),
            (8, 32000, torch.float32, torch.int32),
            (64, 32000, torch.float16, torch.float32),
            (64, 1000, torch.float16, torch.float16),
            (64, 1000, torch.float16, torch.float32),
            (64, 256, torch.bfloat16, torch.bfloat16),
        )
        for rows, v, dtype, index_dtype in cases:
            x = torch.randn(rows, v, generator=torch.Generator().manual_seed(rows * v))
            x[0, [3, v - 1]] = 9.0  # a tie: the lower index wins
            x[1, v // 2] = float("nan")
            xd = x.to(dtype).to("spyre").cpu()  # the card-rounded input

            def fn(t):
                return (
                    torch.ops.spyre.argmax(t, -1, False, index_dtype),
                    torch.ops.spyre.argmin(t, -1, True, index_dtype),
                )

            torch._dynamo.reset()
            got = torch.compile(fn, dynamic=False)(xd.to("spyre"))
            want = (
                torch.argmax(xd, -1).to(index_dtype),
                torch.argmin(xd, -1, keepdim=True).to(index_dtype),
            )
            for g, w in zip(got, want):
                g = g.cpu()
                assert g.dtype == w.dtype, (rows, v, dtype, index_dtype)
                assert torch.equal(g, w), (rows, v, dtype, index_dtype)

    def test_spyre_arg_reduce_nan_first_off(self):
        # nan_first=False skips the float32 NaN pass: still exact for argmax of an
        # input whose NaNs are positive (float("nan"), as the device makes them),
        # and for argmin of an input with no NaN. A single topk, a chunked dim
        # without a tail, and one with a tail.
        for v in (1000, 131072, 32000):
            x = torch.randn(8, v, generator=torch.Generator().manual_seed(v))
            x[0, [3, v - 1]] = 9.0  # a tie: the lower index wins
            x[2, v - 2] = float("inf")
            x_nan = x.clone()
            x_nan[1, v // 2] = float("nan")

            def fn(with_nan, no_nan):
                return (
                    torch.ops.spyre.argmax(with_nan, -1, False, torch.int64, False),
                    torch.ops.spyre.argmin(no_nan, -1, False, torch.int64, False),
                )

            torch._dynamo.reset()
            got = torch.compile(fn, dynamic=False)(x_nan.to("spyre"), x.to("spyre"))
            assert torch.equal(got[0].cpu(), torch.argmax(x_nan, -1)), v
            assert torch.equal(got[1].cpu(), torch.argmin(x, -1)), v

    @expects_raise
    def test_spyre_arg_reduce_inexact_dtype_rejected(self):
        # A float16 index is exact only up to 1024 elements, a bfloat16 one up to
        # 256; spyre::argmax refuses a longer dim rather than round the index,
        # and refuses a dtype that is neither an integer nor a float it can hold.
        cases = (
            (2048, torch.float16, torch.float16, r"exact only up to 1024"),
            (512, torch.bfloat16, torch.bfloat16, r"exact only up to 256"),
            (512, torch.float32, torch.bool, r"returning torch.bool"),
        )
        for v, dtype, index_dtype, message in cases:
            x = torch.zeros(64, v, dtype=dtype)
            torch._dynamo.reset()
            with pytest.raises(BackendCompilerFailed, match=message):
                torch.compile(
                    lambda t: torch.ops.spyre.argmax(t, -1, False, index_dtype),
                    dynamic=False,
                )(x.to("spyre"))

    def test_spyre_topk_dtype(
        self, rows: int, v: int, dtype: torch.dtype, index_dtype: torch.dtype
    ):
        x = torch.randn(rows, v, generator=torch.Generator().manual_seed(rows * v))
        xd = x.to(dtype).to("spyre").cpu()

        def fn(t):
            return torch.ops.spyre.topk(t, 4, -1, True, True, index_dtype)

        torch._dynamo.reset()
        got_v, got_i = torch.compile(fn, dynamic=False)(xd.to("spyre"))
        want_v, want_i = torch.topk(xd, 4, -1)
        assert got_i.dtype == index_dtype
        assert torch.equal(got_v.cpu(), want_v)
        assert torch.equal(got_i.cpu(), want_i.to(index_dtype))

    @expects_raise
    def test_spyre_topk_inexact_dtype_rejected(self):
        cases = (
            (2048, torch.float16, torch.float16, r"exact only up to 1024"),
            (512, torch.bfloat16, torch.bfloat16, r"exact only up to 256"),
            (512, torch.float32, torch.bool, r"returning torch.bool"),
        )
        for v, dtype, index_dtype, message in cases:
            x = torch.zeros(64, v, dtype=dtype)
            torch._dynamo.reset()
            with pytest.raises(BackendCompilerFailed, match=message):
                torch.compile(
                    lambda t: torch.ops.spyre.topk(t, 4, -1, True, True, index_dtype),
                    dynamic=False,
                )(x.to("spyre"))

    def test_topk_wide_dim_against_cpu(self):
        cases = (
            (4, 2048, torch.float16, 4),
            (1, 2048, torch.float16, 4),
            (4, 512, torch.bfloat16, 4),
            (4, 1024, torch.bfloat16, 8),
            (1, 512, torch.bfloat16, 4),
        )
        for rows, n, dtype, k in cases:
            g = torch.Generator().manual_seed(rows * n + k)
            x = torch.zeros(rows, n, dtype=dtype)
            positions = torch.stack(
                [torch.randperm(n, generator=g)[:k] for _ in range(rows)]
            )
            values = torch.arange(k, 0, -1, dtype=dtype).expand(rows, k).contiguous()
            x.scatter_(1, positions, values)

            def fn(t):
                return torch.topk(t, k, dim=-1)

            torch._dynamo.reset()
            got_v, got_i = torch.compile(fn, dynamic=False)(x.to("spyre"))
            want_v, want_i = torch.topk(x, k, dim=-1)
            assert got_i.dtype == torch.int64
            assert torch.equal(got_v.cpu(), want_v)
            assert torch.equal(got_i.cpu(), want_i)

    def test_argmin_keepdim0(self):
        x = unique_randn_along_dim((5, 7), dim=1)
        self.compare_with_cpu(
            lambda x: torch.argmin(x, dim=1, keepdim=False),
            x,
            run_eager=False,
        )

    def test_count_nonzero_float_dim0(self):
        # count_nonzero is (x != 0).sum(0). The reduction runs over a non-stick dim.
        x = cached_randint((67, 256), high=2).to(torch.float16)
        self.compare_with_cpu(
            lambda x: torch.count_nonzero(x, dim=0),
            x,
            run_eager=False,
        )

    def test_count_nonzero_float_dim1(self):
        # Same input, reduced over the stick dim. The reduction consumes the stick, so
        # the staggered element arrangement does not reach the output.
        x = cached_randint((67, 256), high=2).to(torch.float16)
        self.compare_with_cpu(
            lambda x: torch.count_nonzero(x, dim=1),
            x,
            run_eager=False,
        )

    def test_count_nonzero_bool_dim0(self):
        # count_nonzero on a host bool, reduced over a non-stick dim.
        x = cached_randint((67, 256), high=2) > 0
        self.compare_with_cpu(
            lambda x: torch.count_nonzero(x, dim=0),
            x,
            run_eager=False,
        )

    def test_logsumexp_keepdim0(self):
        x = cached_randn((67, 256), scale=0.1)
        self.compare_with_cpu(
            lambda x: torch.logsumexp(x, dim=0, keepdim=False),
            x,
            run_eager=False,
        )

    @expects_raise
    def test_nanmean_all_dims_rejected(self):
        # nanmean decomposes to a sum over where(isnan(x), 0, x), so it contains isnan,
        # which has no Spyre lowering.
        # TODO: a missing feature. When isnan is implemented this stops raising, and
        # the test has to become a positive one.
        x = torch.tensor(
            [
                [float("nan"), 1.0, -2.0, 3.0],
                [4.0, float("nan"), -5.0, 6.0],
                [7.0, 8.0, float("nan"), -9.0],
            ],
            dtype=torch.float32,
        )
        with pytest.raises(Exception, match=r"unimplemented operation isnan"):
            self.compare_with_cpu(lambda x: torch.nanmean(x), x, run_eager=False)

    # fp32 max, min and softmax over a stick dim that needs padding (100 is not a
    # multiple of the 32 elements in an fp32 stick). With coordinate masking
    # selecting the padding value per dtype (#2534), these compile and pass.
    def test_amax_fp32_padded_stick_dim(self):
        x = cached_randn((67, 100), dtype=torch.float32)
        self.compare_with_cpu(
            lambda x: torch.amax(x, dim=-1),
            x,
            atol=1e-3,
            rtol=1e-3,
            run_eager=False,
        )

    def test_amin_fp32_padded_stick_dim(self):
        x = cached_randn((67, 100), dtype=torch.float32)
        self.compare_with_cpu(
            lambda x: torch.amin(x, dim=-1),
            x,
            atol=1e-3,
            rtol=1e-3,
            run_eager=False,
        )

    def test_softmax_fp32_padded_stick_dim(self):
        x = cached_randn((67, 100), dtype=torch.float32)
        self.compare_with_cpu(
            lambda x: torch.softmax(x, dim=-1),
            x,
            atol=1e-3,
            rtol=1e-3,
            run_eager=False,
        )

    @pytest.mark.xfail(
        reason=(
            "Spyre compiled backend has no lowering for the isnan in "
            "torch.nansum (stable error signature: RuntimeError: Invoked "
            "<kernel> which contains unimplemented operation isnan)"
        ),
        raises=RuntimeError,
        strict=True,
    )
    def test_nansum_all_dims_known_xfail(self):
        x = torch.tensor(
            [
                [float("nan"), 1.0, -2.0, 3.0],
                [4.0, float("nan"), -5.0, 6.0],
                [7.0, 8.0, float("nan"), -9.0],
            ],
            dtype=torch.float32,
        )
        self.compare_with_cpu(lambda x: torch.nansum(x), x, run_eager=False)

    @pytest.mark.xfail(
        reason=(
            "Spyre compiled backend does not support torch.std yet (stable "
            "error signature: InductorError: KeyError: 'No FX node for buf...', "
            "the failure of #3287)"
        ),
        raises=InductorError,
        strict=True,
    )
    def test_std_dim0_known_xfail(self):
        x = cached_randn((67, 256), dtype=torch.float32)
        self.compare_with_cpu(
            lambda x: torch.std(x, dim=0, keepdim=False), x, run_eager=False
        )

    @pytest.mark.xfail(
        reason=(
            "Spyre compiled backend does not support torch.var yet (stable "
            "error signature: InductorError: KeyError: 'No FX node for buf...', "
            "the failure of #3287)"
        ),
        raises=InductorError,
        strict=True,
    )
    def test_var_dim0_known_xfail(self):
        x = cached_randn((67, 256), dtype=torch.float32)
        self.compare_with_cpu(
            lambda x: torch.var(x, dim=0, keepdim=False), x, run_eager=False
        )

    @pytest.mark.xfail(
        reason=(
            "Spyre compiled backend does not support torch.std_mean yet "
            "(stable error signature: InductorError: KeyError: "
            "'No FX node for buf...', the failure of #3287)"
        ),
        raises=InductorError,
        strict=True,
    )
    def test_std_mean_dim0_known_xfail(self):
        x = cached_randn((67, 256), dtype=torch.float32)
        self.compare_with_cpu(
            lambda x: torch.std_mean(x, dim=0, keepdim=False), x, run_eager=False
        )

    @pytest.mark.xfail(
        reason=(
            "Spyre compiled backend does not support torch.var_mean yet "
            "(stable error signature: InductorError: NotImplementedError: "
            "Pointwise)"
        ),
        raises=InductorError,
        strict=True,
    )
    def test_var_mean_dim0_known_xfail(self):
        x = cached_randn((67, 256), dtype=torch.float32)
        self.compare_with_cpu(
            lambda x: torch.var_mean(x, dim=0, keepdim=False), x, run_eager=False
        )

    @expects_raise
    def test_cumprod_dim0_rejected(self):
        # TODO: a missing feature, not a design limit. When torch.cumprod is
        # implemented this stops raising, and the test has to become a positive one.
        x = cached_randn((67, 256), scale=0.1)
        with pytest.raises(
            NotImplementedError, match=r"Could not run 'aten::cumprod\.out'"
        ):
            self.compare_with_cpu(lambda x: torch.cumprod(x, dim=0), x, run_eager=False)

    @expects_raise
    def test_logcumsumexp_dim0_rejected(self):
        # TODO: a missing feature, not a design limit. When torch.logcumsumexp is
        # implemented this stops raising, and the test has to become a positive one.
        x = cached_randn((67, 256), scale=0.1)
        with pytest.raises(
            NotImplementedError, match=r"Could not run 'aten::_logcumsumexp'"
        ):
            self.compare_with_cpu(
                lambda x: torch.logcumsumexp(x, dim=0), x, run_eager=False
            )

    @expects_raise
    def test_cummax_dim0_rejected(self):
        # TODO: a missing feature, not a design limit. When torch.cummax is
        # implemented this stops raising, and the test has to become a positive one.
        x = unique_randn_along_dim((67, 256), dim=0)
        with pytest.raises(
            NotImplementedError, match=r"Could not run 'aten::_cummax_helper'"
        ):
            self.compare_with_cpu(lambda x: torch.cummax(x, dim=0), x, run_eager=False)

    @expects_raise
    def test_cummin_dim0_rejected(self):
        # TODO: a missing feature, not a design limit. When torch.cummin is
        # implemented this stops raising, and the test has to become a positive one.
        x = unique_randn_along_dim((67, 256), dim=0)
        with pytest.raises(
            NotImplementedError, match=r"Could not run 'aten::_cummin_helper'"
        ):
            self.compare_with_cpu(lambda x: torch.cummin(x, dim=0), x, run_eager=False)

    @expects_raise
    def test_quantile_q050_dim0_rejected(self):
        # TODO(#1228): 2.14 constant folding materializes quantile's internal
        # float64 conversion of q on device. When Double is supported, replace
        # this rejection assertion with a numerical check.
        x = cached_randn((67, 256), dtype=torch.float32)
        with pytest.raises(RuntimeError, match="does not support dtype Double"):
            self.compare_with_cpu(
                lambda x: torch.quantile(x, 0.5, dim=0, keepdim=False),
                x,
                run_eager=False,
            )

    @expects_raise
    def test_nanquantile_q050_dim0_rejected(self):
        # TODO(#1228): nanquantile has the same internal float64 conversion of
        # q as quantile. Make this a numerical check once Double is supported.
        x = torch.tensor(
            [
                [float("nan"), 1.0, -2.0, 3.0],
                [4.0, float("nan"), -5.0, 6.0],
                [7.0, 8.0, float("nan"), -9.0],
                [2.0, 3.0, 4.0, 5.0],
            ],
            dtype=torch.float32,
        )
        with pytest.raises(RuntimeError, match="does not support dtype Double"):
            self.compare_with_cpu(
                lambda x: torch.nanquantile(x, 0.5, dim=0, keepdim=False),
                x,
                run_eager=False,
            )

    @expects_raise
    def test_median_dim1_rejected(self):
        # TODO: a missing feature, not a design limit. When torch.median is
        # implemented this stops raising, and the test has to become a positive one.
        x = unique_randn_along_dim((67, 71, 256), dim=1)
        with pytest.raises(
            NotImplementedError, match=r"Could not run 'aten::median\.dim_values'"
        ):
            self.compare_with_cpu(
                lambda x: torch.median(x, dim=1, keepdim=False), x, run_eager=False
            )

    @expects_raise
    def test_nanmedian_dim0_rejected(self):
        # TODO: a missing feature, not a design limit. When torch.nanmedian is
        # implemented this stops raising, and the test has to become a positive one.
        x = torch.tensor(
            [
                [float("nan"), 1.0, -2.0, 3.0],
                [4.0, float("nan"), -5.0, 6.0],
                [7.0, 8.0, float("nan"), -9.0],
            ],
            dtype=torch.float32,
        )
        with pytest.raises(
            NotImplementedError, match=r"Could not run 'aten::nanmedian\.dim_values'"
        ):
            self.compare_with_cpu(
                lambda x: torch.nanmedian(x, dim=0, keepdim=False),
                x,
                run_eager=False,
            )

    @expects_raise
    def test_mode_dim1_rejected(self):
        # TODO: a missing feature, not a design limit. When torch.mode is
        # implemented this stops raising, and the test has to become a positive one.
        x = torch.tensor(
            [
                [0.0, 0.0, 2.0, 3.0],
                [1.0, 1.0, 4.0, 5.0],
                [2.0, 2.0, 6.0, 7.0],
            ],
            dtype=torch.float16,
        )
        with pytest.raises(NotImplementedError, match=r"Could not run 'aten::mode'"):
            self.compare_with_cpu(
                lambda x: torch.mode(x, dim=1, keepdim=False), x, run_eager=False
            )

    def test_max_sub_broadcast(self, dim: int, x):
        def fn(x):
            x_max = torch.max(x, dim=dim).values
            z = x - torch.unsqueeze(x_max, dim=dim)
            return z

        self.compare_with_cpu(fn, x)

    def test_relu_inplace(self):
        """Test in-place ReLU operation on Spyre device."""
        x = torch.tensor([[-1.0, 2.0], [3.0, -4.0]], device="spyre")
        x.relu_()
        expected = torch.tensor([[0.0, 2.0], [3.0, 0.0]])
        torch.testing.assert_close(x.cpu(), expected)

    def test_t_1d_cpu(self, x):
        self.compare_with_cpu(lambda x: x.t(), x)

    def test_t_1d_contiguous_cpu(self, x):
        # Note: .contiguous() causes issues with eager mode, see https://github.com/torch-spyre/torch-spyre/issues/1149
        self.compare_with_cpu(lambda x: x.t().contiguous(), x, run_eager=False)

    def test_t_2d_cpu(self, x):
        self.compare_with_cpu(lambda x: x.t(), x)

    def test_t_2d_contiguous_cpu(self, x):
        # Note: .contiguous() causes issues with eager mode, see https://github.com/torch-spyre/torch-spyre/issues/1149
        self.compare_with_cpu(lambda x: x.t().contiguous(), x, run_eager=False)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_flip_cpu(self, dims, x):
        # Spyre decomposes aten.flip into index_select gathers with a
        # descending index (see spyre_flip).
        self.compare_with_cpu(lambda x: torch.flip(x, dims), x)

    def test_transpose_2d_cpu(self, dim0: int, dim1: int, x):
        self.compare_with_cpu(lambda x: torch.transpose(x, dim0, dim1), x)

    def test_transpose_2d_contiguous_cpu(self, dim0: int, dim1: int, x):
        self.compare_with_cpu(lambda x: torch.transpose(x, dim0, dim1).contiguous(), x)

    def test_transpose_3d_cpu(self, dim0: int, dim1: int, x):
        self.compare_with_cpu(lambda x: torch.transpose(x, dim0, dim1), x)

    def test_transpose_3d_contiguous_cpu(self, dim0: int, dim1: int, x):
        self.compare_with_cpu(lambda x: torch.transpose(x, dim0, dim1).contiguous(), x)

    def test_transpose_4d_cpu(self, dim0: int, dim1: int, x):
        self.compare_with_cpu(lambda x: torch.transpose(x, dim0, dim1), x)

    def test_transpose_4d_contiguous_cpu(self, dim0: int, dim1: int, x):
        self.compare_with_cpu(lambda x: torch.transpose(x, dim0, dim1).contiguous(), x)

    def test_restickify_add_transpose_cpu(self, a, b):
        def fn(a, b):
            return a + b.t()

        self.compare_with_cpu(fn, a, b, run_eager=False)

    def test_restickify_clone_cpu(self, a):
        def fn(a):
            return a.t().clone()

        self.compare_with_cpu(fn, a, run_eager=False)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_transpose_patterns_cpu(self, variant, execution_mode, *args):
        if variant == "attn_qkv_projection":
            pytest.skip(
                "Issue #1800: Memory corruption in indexed views of permuted tensors "
                "(torch-spyre GitHub)"
            )

        fn, call_args = _pattern_resolve(variant, args)
        atol, rtol = _PATTERN_TOL.get(variant, (0.1, 0.1))
        compare_with_cpu(
            fn,
            *call_args,
            atol=atol,
            rtol=rtol,
            run_compile=(execution_mode == "compiled"),
            run_eager=(execution_mode == "eager"),
        )

    def test_where_cpu(self, cond_op, x, y):
        # aten::where.self is not registered for the Spyre backend
        self.compare_with_cpu(
            lambda x, y: torch.where(cond_op(x, y), x, y), x, y, run_eager=False
        )

    def _run_clamp_cpu(self, op, x, min_val, max_val, **kwargs):
        """Shared body for all integer-clamp tests.

        Integer results must be compared exactly (atol=0, rtol=0); the default
        tolerance of 0.1 is far too loose — a clamp to 127 that returned 139
        would still pass with 10% relative tolerance.
        """
        if op is torch.clamp:
            self.compare_with_cpu(
                lambda a: op(a, min=min_val, max=max_val),
                x,
                **kwargs,
            )
        elif op is torch.clamp_min:
            self.compare_with_cpu(lambda a: op(a, min=min_val), x, **kwargs)
        elif op is torch.clamp_max:
            self.compare_with_cpu(lambda a: op(a, max=max_val), x, **kwargs)

    @pytest.mark.filterwarnings(
        "ignore:Backend Spyre does not support int64:UserWarning"
    )
    def test_clamp_int64_cpu(self, op, x, min_val, max_val):
        """int64 clamp (int64->fp32 cast fallback, clamp compiled on device)."""
        self._run_clamp_cpu(op, x, min_val, max_val, atol=0, rtol=0)

    def test_clamp_int32_cpu(self, op, x, min_val, max_val):
        """int32 clamp (int32->fp32 promotion inside lowering, fully on device)."""
        self._run_clamp_cpu(op, x, min_val, max_val, atol=0, rtol=0)

    @pytest.mark.filterwarnings(
        "ignore:Backend Spyre does not support int64:UserWarning"
    )
    def test_clamp_mixed_dtype_cpu(self, op, x, min_val, max_val):
        """clamp with mixed dtype operands (tensor vs float/int scalars).

        Integer-tensor cases (int32/int64) use exact tolerance; float-tensor
        cases use a tight per-dtype epsilon (FP16_EPS / FP32_EPS).
        """
        atol, rtol = _clamp_tol(x.dtype)
        self._run_clamp_cpu(op, x, min_val, max_val, atol=atol, rtol=rtol)

    def test_clamp_fp16_fp32_cpu(self, op, x, min_val, max_val):
        """fp16 and fp32 clamp across 1D/2D/3D/4D shapes (native float path)."""
        atol, rtol = _clamp_tol(x.dtype)
        self._run_clamp_cpu(op, x, min_val, max_val, atol=atol, rtol=rtol)

    @pytest.mark.filterwarnings(
        "ignore:Backend Spyre does not support int64:UserWarning"
    )
    def test_clamp_bigint_cpu(self, op, x, min_val, max_val):
        """clamp on large integers around 2**24 float32 precision limits.

        Uses exact tolerance (atol=0, rtol=0) so that int→fp32 precision loss
        is actually detected.  The *_2e9 param-sets are marked xfail because
        the device really does collapse 2e9+1 → 2e9 after the cast.
        """
        self._run_clamp_cpu(op, x, min_val, max_val, atol=0, rtol=0)

    def test_clamp_eager(self, op, x, bound):
        """Eager clamp_min/clamp_max: scalar & float tensor bounds, ``out=``, and in-place (#6340)."""
        atol, rtol = _clamp_tol(x.dtype)
        inplace_op = (
            torch.Tensor.clamp_min_
            if op is torch.clamp_min
            else torch.Tensor.clamp_max_
        )
        # Scalar bound: functional, out=, and in-place (fp16/fp32/int32)
        self.compare_with_cpu(
            lambda a: op(a, bound), x, run_compile=False, atol=atol, rtol=rtol
        )
        self.compare_with_cpu(
            lambda a: op(a, bound, out=torch.empty_like(a)),
            x,
            run_compile=False,
            atol=atol,
            rtol=rtol,
        )
        self.compare_with_cpu(
            lambda a: inplace_op(a, bound),
            x,
            run_compile=False,
            atol=atol,
            rtol=rtol,
            clone_inputs=True,
        )
        # Tensor bound lowers to maximum/minimum, which Spyre supports on
        # floating-point dtypes (not IEEE_INT32).
        if x.is_floating_point():
            bound_t = torch.full_like(x, bound)
            self.compare_with_cpu(
                lambda a, b: op(a, b),
                x,
                bound_t,
                run_compile=False,
                atol=atol,
                rtol=rtol,
            )
            self.compare_with_cpu(
                lambda a, b: op(a, b, out=torch.empty_like(a)),
                x,
                bound_t,
                run_compile=False,
                atol=atol,
                rtol=rtol,
            )
            self.compare_with_cpu(
                lambda a, b: inplace_op(a, b),
                x,
                bound_t,
                run_compile=False,
                atol=atol,
                rtol=rtol,
                clone_inputs=True,
            )

    def test_normalize_eager(self, x):
        """Eager F.normalize, which calls clamp_min on the norm (#6340)."""
        self.compare_with_cpu(
            lambda a: torch.nn.functional.normalize(a, dim=-1),
            x,
            run_compile=False,
            atol=1e-3,
            rtol=1e-3,
        )

    def test_clamp_inplace_cpu(self, op, x, min_val, max_val):
        """in-place clamp_ variants mutating a graph input (fixes #4069).

        The input itself is clamped in place and returned, so the compiled
        graph must write the result back into its input buffer. (Clamping
        ``a.clone()`` would be functionalized into a plain out-of-place clamp
        and never exercise the write-back.)
        """
        atol, rtol = _clamp_tol(x.dtype)
        if op is torch.Tensor.clamp_:

            def fn(a):
                a.clamp_(min=min_val, max=max_val)
                return a

        elif op is torch.Tensor.clamp_min_:

            def fn(a):
                a.clamp_min_(min_val)
                return a

        elif op is torch.Tensor.clamp_max_:

            def fn(a):
                a.clamp_max_(max_val)
                return a

        # clone_inputs: fn mutates its input, so the CPU reference and the
        # Spyre run must each get a fresh copy.
        self.compare_with_cpu(
            fn, x, run_eager=False, atol=atol, rtol=rtol, clone_inputs=True
        )

    def test_clamp_preserves_unspecified_bound(self, operation, dtype):
        """Missing bounds must preserve the input device format's full range."""
        scale = 1.0 if dtype == torch.float32 else float(2**18)

        def fn(x):
            large = x if dtype == torch.float32 else x * scale
            if operation == "clamp_min":
                bounded = large.clamp_min(1.0)
            elif operation == "clamp_max":
                bounded = large.clamp_max(-1.0)
            elif operation == "lower_only":
                bounded = large.clamp(min=1.0)
            elif operation == "upper_only":
                bounded = large.clamp(max=-1.0)
            else:
                bounded = large.clamp(min=-1.0, max=1.0)
            return bounded if dtype == torch.float32 else bounded * (1.0 / scale)

        # fp16 reaches DLFloat16's largest finite intermediate (0x7FFE).
        # bf16 rounds 32704 up, so use its next smaller representable value.
        largest = {
            torch.float16: 32704,
            torch.bfloat16: 32640,
            torch.float32: torch.finfo(torch.float32).max / scale,
        }[dtype]
        values = torch.tensor(
            [-largest, -24576, -8192, -1, 0, 1, 8192, 24576, largest], dtype=dtype
        )
        if dtype == torch.float32:
            values = torch.cat((values, torch.tensor([-float("inf"), float("inf")])))
        values = values[:, None].expand(-1, 64).contiguous()
        # Compute the reference in fp32 so the enlarged intermediate stays finite.
        expected = fn(values.float()).to(dtype)
        with fresh_inductor_cache(), torch.inference_mode():
            actual, source_codes = run_and_get_code(
                torch.compile(fn, fullgraph=True, dynamic=False), values.to("spyre")
            )
        generated = "\n".join(source_codes)
        self.assertIn("op='clip'", generated)
        self.assertNotIn("op='minimum'", generated)
        self.assertNotIn("op='maximum'", generated)
        actual = actual.cpu()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0.002)

    def test_activation_cls(self, op, input, kwargs, err):
        # Spyre activation custom ops (e.g. spyre::gelu) have a pass-through
        # implementation that returns None in eager mode; they only work inside
        # torch.compile where the inductor lowering handles them
        self.compare_with_cpu(
            lambda x: op(**kwargs)(x), input, atol=err, rtol=err, run_eager=False
        )

    def test_activation_fn(self, op, input, err):
        self.compare_with_cpu(lambda x: op(x), input, atol=err, rtol=err)

    @pytest.mark.filterwarnings(
        "ignore:Backend Spyre does not support int64:UserWarning"
    )
    def test_clone(self, x):
        # Eager clone + .cpu() causes heap corruption (invalid fastbin / corrupted
        # double-linked list) in libsenlib for fp16/fp32 small tensors, and SIGBUS
        # for bool tensors.  Disable eager mode for all dtypes.
        self.compare_with_cpu(lambda a: torch.clone(a).contiguous(), x, run_eager=False)

    @pytest.mark.filterwarnings(
        "ignore:Backend Spyre does not support int64:UserWarning"
    )
    def test_clone_int_identity_cpu(self):
        # A copy of an integer tensor is an identity op on its int32 storage
        # (int64 is stored as int32), which must keep every bit, including
        # values a float32 relabeling would round. A bare clone and a same-dtype
        # cast are elided without an op, so use the forms that emit the copy.
        values = [0, 1, -1, 2, -3, 7, -7, 255, 2**24 - 1, 2**24 + 1, -(2**24 + 1)]
        values += [2**30, -(2**30), 2**31 - 1, -(2**31)]
        copies = {
            "contiguous_clone": lambda x: torch.clone(x).contiguous(),
            "copy_into_empty": lambda x: torch.empty_like(x).copy_(x),
        }
        for shape in ((256,), (44,), (7, 44), (2, 4, 64)):
            numel = math.prod(shape)
            x = torch.tensor((values * (numel // len(values) + 1))[:numel])
            x = x.reshape(shape)
            for dtype in (torch.int32, torch.int64):
                for name, fn in copies.items():
                    with self.subTest(shape=shape, dtype=dtype, copy=name):
                        self._assert_conversion_on_device("identity", fn, x.to(dtype))

    def test_clone_lowering(self):
        """Calling the Spyre clone lowering directly (no aten.clone FX node)
        must still yield clone's standard row-major layout, matching a real
        aten.clone on the same input.
        """
        from torch_spyre._inductor.lowering import (
            clone as spyre_clone_lowering,
            register_spyre_lowering,
            spyre_lowerings,
        )
        import torch._inductor.lowering as inductor_lowering
        from torch._inductor.utils import fresh_cache

        lib = torch.library.Library("spyre_test", "FRAGMENT")
        lib.define("clone_identity(Tensor x) -> Tensor")
        op = torch.ops.spyre_test.clone_identity.default
        lib.impl("clone_identity", lambda x: x.clone(), "CPU")
        lib.impl("clone_identity", lambda x: torch.empty_like(x), "Meta")

        @register_spyre_lowering(op, type_promotion_kind=None)
        def _lower_clone_identity(x):
            return spyre_clone_lowering(x)

        def fn(a):
            return torch.ops.spyre_test.clone_identity(a.permute(1, 0))

        def ref_fn(a):
            return a.permute(1, 0).clone()

        try:
            x_cpu = cached_randn((128, 192))
            expected = fn(x_cpu)

            # fresh_cache() prevents a cached graph from masking a regression.
            with fresh_cache():
                out = torch.compile(fn, backend="inductor")(x_cpu.to("spyre"))
                ref = torch.compile(ref_fn, backend="inductor")(x_cpu.to("spyre"))

            torch.testing.assert_close(out.cpu(), expected, atol=1e-3, rtol=1e-3)

            out_layout = out.device_tensor_layout()
            ref_layout = ref.device_tensor_layout()
            self.assertIsNotNone(out_layout)
            self.assertEqual(list(out_layout.device_size), list(ref_layout.device_size))
            self.assertEqual(list(out_layout.stride_map), list(ref_layout.stride_map))
        finally:
            spyre_lowerings.pop(op, None)
            inductor_lowering.lowerings.pop(op, None)
            lib._destroy()

    def test_permute(self, input_dims, dims):
        self.compare_with_cpu(
            lambda input: torch.permute(input, dims),
            cached_randn(input_dims, dtype=torch.float16),
        )

    @pytest.mark.filterwarnings(
        "ignore:torch\\.ops\\.spyre\\.overwrite is deprecated.*:FutureWarning"
    )
    def test_overwrite_cpu(self, input, output, dims, offsets):
        def fn(input, output):
            torch.ops.spyre.overwrite(input, output, dims, offsets)
            return output

        self.compare_with_cpu(fn, input, output, clone_inputs=True)

    def test_flatten_cpu(self, start_dim, end_dim, x):
        """Test flatten operation with various dimension ranges."""
        self.compare_with_cpu(lambda x: x.flatten(start_dim, end_dim), x)

    def test_dropout_functional(self, input, kwargs):
        self.compare_with_cpu(lambda a: torch.nn.functional.dropout(a, **kwargs), input)

    def test_inplace_op_cpu(self, op, dst, src):
        def fn(dst, src):
            dst = dst.clone()
            result = op(dst, src)
            assert result.data_ptr() == dst.data_ptr()
            return result

        # Eager mode hangs/crashes when executing inplace operations on Spyre tensors
        self.compare_with_cpu(fn, dst, src, run_eager=False)

    def test_inplace_copy_noncontiguous_cpu(self, dst, src):
        def fn(dst, src):
            dst_t = dst.t()
            dst_t.copy_(src)
            return dst_t.contiguous()

        self.compare_with_cpu(fn, dst, src, run_eager=False)

    def test_fallback_cpu(self, x):
        """
        Verify that a CPU-fallback op emits a FallbackWarning and still gives
        correct results in the middle of an otherwise on-device graph.

        aten.isin has no Spyre lowering (torch_spyre/ops/fallbacks.py). cumsum
        used to be the vehicle here; its Spyre decomposition now stays on device.
        """

        def fn(t):
            # Every element of t is in t, so hits is all ones however the values
            # round -- the check stays exact while isin still runs on CPU.
            hits = torch.isin(t, t).to(t.dtype)
            return torch.exp(t.clamp(-1, 1)) + hits

        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            self.compare_with_cpu(fn, x, cpu_compile=True, run_eager=False)

        fallback_warnings = [
            w
            for w in captured
            if issubclass(w.category, FallbackWarning) and "isin" in str(w.message)
        ]
        assert len(fallback_warnings) > 0, (
            f"Expected FallbackWarning from aten.isin. "
            f"All captured: {[str(w.message) for w in captured]}"
        )

    @pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_arange_cpu(self, *args):
        # A trailing dtype is optional, so a bounds-only entry reads as float16.
        if args and isinstance(args[-1], torch.dtype):
            *bounds, dtype = args
        else:
            bounds, dtype = args, torch.float16

        def fn(device=None):
            return torch.arange(*bounds, dtype=dtype, device=device)

        # The ramp holds exact integers, so the values must match exactly.
        self.compare_with_cpu(fn, needs_device=True, atol=0.0, rtol=0.0)

    @expects_raise
    def test_arange_inconsistent_step_sign_raises(self):
        """An eager ``arange`` whose bounds contradict its step raises, as aten does."""
        with pytest.raises(RuntimeError, match="inconsistent with step sign"):
            torch.arange(5, 0, dtype=torch.float32, device="spyre")

    @pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_arange_result_is_writable_cpu(self):
        """``torch.arange`` owes its caller a tensor the caller may write to.

        The coordinate behind it is cached and shared across calls, so a result
        that aliased the cache would let one caller's write change what a later
        call returns.  Two compiled calls with a mutation between them see the
        aliasing if it is there: the second call reads the same cache entry.

        Values stay at or below 1024 so the compare cannot trip on DLFloat16
        rounding.
        """

        def fn(device=None):
            return torch.arange(512.0, dtype=torch.float16, device=device)

        compiled = torch.compile(fn, backend="inductor")
        expected = fn()

        first = compiled(device="spyre")
        first.add_(1000.0)

        second = compiled(device="spyre")
        assert torch.equal(second.cpu(), expected), (
            f"mutating an arange result changed a later call: "
            f"max={second.cpu().max().item()} expected={expected.max().item()}"
        )

    def test_empty_like_cpu(self, x):
        def fn(x):
            y = torch.empty_like(x)
            y.fill_(1.0)
            return y

        self.compare_with_cpu(fn, x)

    def test_empty_like_dtype_override_cpu(self, x):
        """Test empty_like with dtype override (fp16->fp32 or fp32->fp16)."""
        # Determine target dtype (opposite of input)
        target_dtype = torch.float32 if x.dtype == torch.float16 else torch.float16

        def fn(x):
            y = torch.empty_like(x, dtype=target_dtype)
            y.fill_(1.0)
            return y

        self.compare_with_cpu(fn, x)

    def test_empty_like_memory_format_cpu(self, x):
        """Test empty_like with memory_format on non-contiguous (transposed) input."""

        def fn(x):
            # Create non-contiguous input via transpose
            x_t = x.t()
            # empty_like with contiguous_format should create contiguous output
            y = torch.empty_like(x_t, memory_format=torch.contiguous_format)
            y.fill_(1.0)
            return y

        # Note: .contiguous() causes issues with eager mode per existing patterns
        self.compare_with_cpu(fn, x, run_eager=False)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_new_ones_cpu(self, x, y):
        self.compare_with_cpu(lambda x: x.new_ones((x.size())), x)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_ones_cpu(self, size):
        """Compiled torch.ones(size) on Spyre (identity broadcast) matches CPU."""

        def fn(device=None):
            return torch.ones(size, dtype=torch.float16, device=device)

        self.compare_with_cpu(fn, needs_device=True, cpu_compile=False)

    def test_numel_cpu(self, x):
        self.compare_with_cpu(lambda x: torch.numel(x), x)

    def test_cat_cpu(self, dim, *tensors):
        def fn(*tensors):
            return torch.cat(tensors, dim=dim)

        self.compare_with_cpu(fn, *tensors)

    def test_cat_of_reshapes_cpu(self, a, b):
        """``cat(1)`` of two reshapes that cut the stick dim (issue #5227's
        ``(1, N, 25600) -> (1, N, 160, 160)``)."""

        def fn(a, b):
            return torch.cat(
                [a.reshape(1, 32, 160, 160), b.reshape(1, 32, 160, 160)], dim=1
            )

        self.compare_with_cpu(fn, a, b, run_eager=False)

    def test_cat_reduce_size1_trailing_dim_cpu(self, a, b):
        def fn(a, b):
            return torch.cat([a, b], dim=-1).sum(dim=-1)

        self.compare_with_cpu(fn, a, b)

    def test_cat_stack_last_dim_cpu(self, parts, x):
        """Stack ``parts`` tensors on a new last dim and flatten it into the stick."""

        def fn(x):
            return torch.stack([x * (i + 1) for i in range(parts)], dim=-1).flatten(-2)

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_cat_unaligned_1d_consumer_cpu(self, op, a, b):
        """A 1-D cat whose second piece starts mid-stick, read by a consumer
        (issue #3916).

        The [66] target has no other dim to move the stick to, so the layout
        falls back to a synthetic size-1 stick (one element per stick), where
        the write at offset 33 lands on whole sticks. The consumer then reads
        that sparse buffer pointwise or reduces it.
        """

        def fn(a, b):
            return op(torch.cat([a, b]))

        self.compare_with_cpu(fn, a, b)

    @pytest.mark.filterwarnings("ignore:Backend Spyre does not support int64")
    def test_cat_dtype_cast_consumer_cpu(self, op, a, b):
        def fn(a, b):
            return torch.cat([a, b], dim=0).to(op).to(torch.float16)

        self.compare_with_cpu(fn, a, b, run_eager=False, atol=0, rtol=0)

    def test_cat_fp32_promotion_consumer_cpu(self, x, scale):
        def fn(x, scale):
            rotated = torch.cat((-x[..., 64:], x[..., :64]), dim=-1)
            return (rotated * scale).to(x.dtype)

        self.compare_with_cpu(fn, x, scale, run_eager=False)

    def test_stack_after_unaligned_split_cpu(self, x):
        """``torch.stack`` of per-chunk sums after an unaligned split (#3916).

        The stack target is a flat buffer whose second piece is written at
        offset 8 — mid-stick at every dtype — again with no alternative stick
        dim.
        """

        def fn(t):
            return torch.stack([c.sum(dim=-1) for c in t.split(65, dim=-1)])

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_stack_after_gather_chunk_sum_cpu(self, t, i):
        """``torch.stack`` of per-chunk sums of a gathered row-block (#3916).

        The stack target is a flat [128] buffer whose pieces are sub-stick
        writes: the write stick is a bare ``d0`` (no offset), but each piece's
        extent (32) sits inside a 64-wide stick that the neighbouring piece
        also writes, so writing one natively would zero the other's lanes. The
        1-D target has no alternative stick dim, so it takes the synthetic
        size-1 stick, where no two pieces share a stick.
        """

        def fn(t, i):
            return torch.stack([c.sum(dim=-1) for c in torch.chunk(t[i], 4, dim=-1)])

        self.compare_with_cpu(fn, t, i, run_eager=False)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    @pytest.mark.filterwarnings("ignore:Backend Spyre does not support int64")
    def test_cat_int64_pad_offsets_cpu(self, counts):
        """``cat([zeros(1), padded.cumsum(0)])`` tile-metadata offsets (#4754).

        The Gemma 4 MoE pad-offset construction the issue reports: the cumsum
        piece is written 1 element into a stick of the flat [129] target (write
        stick ``Mod(d0, 32) + 1``), which has no alternative stick dim, so the
        target takes the synthetic size-1 stick.  The values are integer
        metadata offsets that index tiles, so the match must be exact.

        Eager is skipped: ``aten::floor_divide`` has no eager Spyre kernel (the
        compiled path falls back per-op instead).
        """

        def fn(counts):
            tiles = (counts + 31) // 32
            padded = tiles * 32
            return torch.cat(
                [
                    torch.zeros(1, dtype=counts.dtype, device=counts.device),
                    padded.cumsum(0),
                ]
            )

        self.compare_with_cpu(fn, counts, run_eager=False, atol=0, rtol=0)

    def test_pad_cpu(self, x, pad):
        """Compiled torch.nn.functional.pad (constant zero) on Spyre matches CPU."""

        def fn(x):
            return torch.nn.functional.pad(x, pad)

        self.compare_with_cpu(fn, x)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_full_cpu(self, *args):
        def fn(device=None):
            return torch.full(*args, dtype=torch.float16, device=device)

        # -65504 is the fp16 limit: the pointwise lx wrap's (x + x) / 2 overflows
        # fp16 on the CPU but not in DLFloat16, so give the lx wraps an fp64
        # reference to transform.
        self.compare_with_cpu(
            fn,
            needs_device=True,
            cpu_compile=False,
            dlfloat16_reference=torch.full(*args, dtype=torch.float64),
        )

    def test_full_int32_cpu(self, size, value):
        """Compiled int32 ``full`` runs natively and is bit-exact for every value."""

        def fn():
            return torch.full(
                size, value, dtype=torch.int32, device=utils_inductor.DEVICE
            )

        with fresh_inductor_cache():
            actual, source_codes = run_and_get_code(torch.compile(fn, dynamic=False))
        self.assertEqual(actual.dtype, torch.int32)
        # Exact: any rounding (fp16, DL16, float32) must fail.
        torch.testing.assert_close(
            actual.cpu(),
            torch.full(size, value, dtype=torch.int32),
            atol=0,
            rtol=0,
        )
        generated = "\n".join(source_codes)
        self.assertIn("spyre_constant_tensor(", generated)
        self.assertIn("async_compile.sdsc(", generated)
        self.assertFalse(
            any(
                " = torch.ops.aten.full.default(" in line
                for line in generated.splitlines()
            )
        )

    def test_full_bfloat16_cpu(self):
        """Compiled BF16 ``full`` stays in native Spyre lowering."""

        def fn():
            return torch.full(
                (4, 64), 1.5, dtype=torch.bfloat16, device=utils_inductor.DEVICE
            )

        with fresh_inductor_cache():
            actual, source_codes = run_and_get_code(torch.compile(fn, dynamic=False))
        self.assertEqual(actual.dtype, torch.bfloat16)
        torch.testing.assert_close(
            actual.cpu(), torch.full((4, 64), 1.5, dtype=torch.bfloat16)
        )
        generated = "\n".join(source_codes)
        self.assertIn("async_compile.sdsc(", generated)
        self.assertFalse(
            any(
                " = torch.ops.aten.full.default(" in line
                for line in generated.splitlines()
            )
        )

    def test_dim_op_cpu(self, op, dim, *args):
        def fn(*args):
            return op(dim, *args)

        # Combined ops (exp+squeeze, exp+unsqueeze, add+unsqueeze) fail in eager
        # because the eager exp/add dispatch internally triggers torch.compile on
        # shapes that the Spyre backend compiler cannot handle
        self.compare_with_cpu(fn, *args, run_eager=False)

    def test_dim_op_cpu_eager(self, op, dim, *args):
        def fn(*args):
            return op(dim, *args)

        # Simple dim ops (softmax, squeeze, unsqueeze, sum+squeeze) work in eager
        self.compare_with_cpu(fn, *args)

    # Softmax outputs lie in [0, 1], so the default atol=0.1 of compare_with_cpu
    # would hide a wrong row. The bounds below are chosen based on measured errors
    # against the CPU result (fp16 output: 3.4e-3 abs / 1.6% rel; bf16 output:
    # 3.9e-3 abs / 1.86% rel; fp32 output: 2.2e-4 abs / 9e-4 rel;
    # fp16 -> fp32: 1.0e-3 abs / 5.7e-3 rel; bf16 -> fp32: 2.1e-4 abs / 9e-4 rel).
    def test_softmax_cpu_eager(self, op, dim, *args):
        self.compare_with_cpu(lambda *a: op(dim, *a), *args, atol=5e-3, rtol=2e-2)

    def test_softmax_fp32_cpu_eager(self, op, dim, *args):
        self.compare_with_cpu(lambda *a: op(dim, *a), *args, atol=5e-4, rtol=2e-3)

    def test_softmax_h2f_cpu_eager(self, op, dim, *args):
        self.compare_with_cpu(lambda *a: op(dim, *a), *args, atol=2e-3, rtol=1e-2)

    def test_softmax_bf16_cpu_eager(self, op, dim, *args):
        self.compare_with_cpu(lambda *a: op(dim, *a), *args, atol=2e-2, rtol=3e-2)

    def test_softmax_b2f_cpu_eager(self, op, dim, *args):
        self.compare_with_cpu(lambda *a: op(dim, *a), *args, atol=5e-3, rtol=1e-2)

    def test_attention_cpu(self, *args):
        def fn(q, k, v, sm_scale):
            qk = q @ k.transpose(-1, -2).contiguous()
            p = qk.softmax(dim=-1) * sm_scale
            return p @ v

        # mm/bmm on Spyre tensors segfaults in libsenlib without the torch.compile
        # execution context that normally initialises the hardware session
        self.compare_with_cpu(fn, *args, run_eager=False)

    def test_layernorm_cpu(self, input, weight, bias):
        def fn(input, weight, bias):
            return torch.nn.functional.layer_norm(
                input, input.shape[1:], weight=weight, bias=bias
            )

        self.compare_with_cpu(fn, input, weight, bias)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_rmsnorm_cpu(self, x):
        def fn(input):
            return torch.nn.functional.rms_norm(input, [input.shape[-1]], eps=1e-6)

        self.compare_with_cpu(fn, x)

    def test_softplus_cpu(self, x, beta=1.0):
        threshold = 20.0

        def fn(input):
            return torch.nn.functional.softplus(input, beta, threshold)

        if beta == 0.0 and x.dtype == torch.float16:
            # The decomposition multiplies softplus(0) by 1/beta. Its infinite
            # scalar is encoded as the finite DLFloat16 sentinel, so the
            # result fits DLFloat16, but summing a row of these can overflow.
            ref = torch.full_like(
                x,
                math.log(2) * math.copysign(DLFLOAT16_INF_SENTINEL, beta),
                dtype=torch.float64,
            )
            self.compare_with_cpu(fn, x, dlfloat16_reference=ref)
        elif beta * x.max() <= -2.0:
            # Every output here is below 0.13, under the default atol of 0.1, so an
            # all-zero result would pass. Bound the error relative to the value
            # instead: 1% covers fp16 rounding of e^x and of log1p.
            self.compare_with_cpu(fn, x, atol=1e-7, rtol=1e-2)
        else:
            self.compare_with_cpu(fn, x)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_layernorm_functional_cpu(self, x, residual, weight, bias, eps):
        # residual is a real (zero-filled where unused) tensor input so every
        # variant traces the same add+layernorm shape; eps is a Python
        # constant that only changes the kwargs passed to F.layer_norm.
        def fn(x, residual, weight, bias):
            x = x + residual
            kwargs = {} if eps is None else {"eps": eps}
            return F.layer_norm(x, x.shape[1:], weight=weight, bias=bias, **kwargs)

        self.compare_with_cpu(fn, x, residual, weight, bias)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_rmsnorm_manual_cpu(self, x, weight):
        def fn(x, weight):
            rms = torch.sqrt((x**2).mean(dim=-1, keepdim=True) + 1e-5)
            return x / rms * weight

        self.compare_with_cpu(fn, x, weight)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_batch_norm_functional_cpu(
        self, x, running_mean, running_var, weight, bias
    ):
        def fn(x, running_mean, running_var, weight, bias):
            return torch.nn.functional.batch_norm(
                x, running_mean, running_var, weight=weight, bias=bias, training=False
            )

        self.compare_with_cpu(fn, x, running_mean, running_var, weight, bias)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_group_norm_functional_cpu(self, x, weight, bias):
        def fn(x, weight, bias):
            return torch.nn.functional.group_norm(x, 8, weight=weight, bias=bias)

        self.compare_with_cpu(fn, x, weight, bias)

    def test_view_permute_mul(self, x):
        """Create 3D tensor, view as 4D, permute, multiply by constant."""

        def fn(x):
            return x.view(*x.shape, 1).permute(0, 3, 1, 2).mul(5.0)

        self.compare_with_cpu(fn, x)

    def test_split_multi_ops_view_loads_cpu(self, op, x):
        # Small integers convert to fp32 exactly, so any difference is a wrong row.
        self.compare_with_cpu(op, x, atol=0, rtol=0)

    def test_glu_cpu(self, dim, x):
        # Compiled path only: eager aten::glu is not registered (issue #496).
        self.compare_with_cpu(
            lambda x: torch.nn.functional.glu(x, dim), x, run_eager=False
        )

    def test_split_multi_ops_redirects_unused_loads_only(self):
        """A load moves to an intermediate's buffer only if nothing else uses it."""

        def load(vid, name, index):
            return ("load", vid, (), {"_name": name, "_index": index})

        (i0,) = _index_syms(1)
        cases = {
            # glu: the load under the sigmoid moves, the multiply's own does not.
            "one_buffer_loaded_twice": (
                [
                    load(0, "arg", i0),
                    load(1, "arg", i0 + 32),
                    ("sigmoid", 2, (1,), {}),
                    ("mul", 3, (0, 2), {}),
                ],
                {2: "buf_sigmoid"},
                {1: "buf_sigmoid"},
            ),
            # One loaded value feeds both the intermediate and the final op.
            "one_load_used_twice": (
                [
                    load(0, "arg", i0),
                    ("sigmoid", 1, (0,), {}),
                    ("mul", 2, (0, 1), {}),
                ],
                {1: "buf_sigmoid"},
                {},
            ),
            # Every load feeds an intermediate; the final op reads none directly.
            "all_loads_under_intermediates": (
                [
                    load(0, "a", i0),
                    ("to_dtype", 1, (0,), {}),
                    load(2, "b", i0),
                    ("abs", 3, (2,), {}),
                    ("add", 4, (1, 3), {}),
                ],
                {1: "buf_cast", 3: "buf_abs"},
                {0: "buf_cast", 2: "buf_abs"},
            ),
            # A constant is not a buffer the load can move to.
            "constant_is_not_an_intermediate": (
                [
                    load(0, "arg", i0),
                    ("constant", 1, (), {"fill_value": 2.0, "dtype": torch.float32}),
                    ("mul", 2, (0, 1), {}),
                    ("abs", 3, (2,), {}),
                ],
                {2: "buf_mul"},
                {0: "buf_mul"},
            ),
        }
        for case, (trace, bufnames, expected) in cases.items():
            with self.subTest(case):
                compute = [e for e in trace if e[0] != "load"]
                self.assertEqual(
                    _unused_load_redirects(trace, compute[:-1], bufnames), expected
                )

    def test_split_multi_ops_view_loads_guard(self):
        """split_multi_ops refuses an intermediate only if it combines view loads."""

        def load(vid, name, index):
            return ("load", vid, (), {"_name": name, "_index": index})

        def validate(sizes, trace):
            """Run the guard on a hand-built trace over one output dim of 32."""
            with V.set_graph_handler(GraphLowering(fx.symbolic_trace(lambda: None))):
                for name, size in sizes.items():
                    V.graph.name_to_buffer[name] = InputBuffer(
                        name=name,
                        layout=FixedLayout(
                            torch.device("cpu"),
                            torch.float32,
                            size,
                            [32, 1][-len(size) :],
                        ),
                    )
                pointwise = Pointwise.create(
                    device=torch.device("cpu"),
                    dtype=torch.float32,
                    inner_fn=lambda index: None,
                    ranges=[32],
                ).data.data
                op = SimpleNamespace(data=pointwise, get_name=lambda: "buf0")
                intermediate_ops = [e for e in trace if e[0] != "load"][:-1]
                _validate_split_supported(op, trace, intermediate_ops)

        (i0,) = _index_syms(1)
        cases = {
            # The split rebuilds the op over whole buffers, which would pair each
            # element with itself.
            "two_rows_of_one_buffer": (
                {"arg": [3, 32]},
                [
                    load(0, "arg", i0),
                    load(1, "arg", i0 + 32),
                    ("mul", 2, (0, 1), {}),
                    ("to_dtype", 3, (2,), {}),
                ],
                True,
            ),
            # A single tensor operand is reloaded at its own index on replay.
            "one_view_load": (
                {"arg": [3, 32]},
                [
                    load(0, "arg", i0 + 32),
                    ("constant", 1, (), {"fill_value": 2.0, "dtype": torch.float32}),
                    ("add", 2, (0, 1), {}),
                    ("to_dtype", 3, (2,), {}),
                ],
                False,
            ),
            # Two buffers read at their own positions combine correctly.
            "whole_buffers": (
                {"a": [32], "b": [32]},
                [
                    load(0, "a", i0),
                    load(1, "b", i0),
                    ("mul", 2, (0, 1), {}),
                    ("to_dtype", 3, (2,), {}),
                ],
                False,
            ),
        }
        for case, (sizes, trace, refused) in cases.items():
            with self.subTest(case):
                if refused:
                    with self.assertRaises(Unsupported):
                        validate(sizes, trace)
                else:
                    validate(sizes, trace)

    def test_view_split_stick_slice_cpu(self, view_shape, slicer, x):
        """View the stick dim as (heads, D), then slice or stride D.

        Compiled path only: the eager path materialises such views through
        copy_from_d2d, which rejects sub-stick offsets for unrelated reasons.
        """

        def fn(x):
            return slicer(x.view(*view_shape)) * 1.0

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_merged_row_slice_cpu(self, lo, hi, x):
        """Slice rows of a (A, s) pair merged into A*s rows by a reshape.

        x is (1, A, W, s, C); the permute makes the compiled graph store it as
        (1, A, s, W, C), and the add is a real kernel that reads the view.
        """

        def fn(x):
            n, a, w, s, c = x.shape
            y = torch.permute(x, (0, 1, 3, 2, 4)).reshape(n, a * s, w, c)
            return y[:, lo:hi] + 1.0

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_strided_stick_slice_cpu(self, slicer, x):
        """Read a strided slice of the stick dim into real compute.

        The slice is scaled by a tensor, not a constant: a lone slice, or one times a
        constant, is folded into a view of the input and never reaches the device.
        """
        scale = torch.linspace(0.5, 1.5, slicer(x).shape[-1], dtype=x.dtype)

        def fn(x, scale):
            return slicer(x) * scale

        self.compare_with_cpu(fn, x, scale, run_eager=False)

    def test_interleaved_rope_cpu(self, x, cos_cache, sin_cache):
        """Interleaved RoPE as vLLM's ``ApplyRotaryEmb.forward_static`` reads it."""
        positions = torch.arange(x.shape[0]) * 7 % cos_cache.shape[0]

        def fn(x, cos_cache, sin_cache, positions):
            cos = cos_cache.index_select(0, positions).unsqueeze(1)
            sin = sin_cache.index_select(0, positions).unsqueeze(1)
            x1, x2 = x[..., ::2], x[..., 1::2]
            return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), -1)

        self.compare_with_cpu(fn, x, cos_cache, sin_cache, positions, run_eager=False)

    def test_stick_gather_at_offset_cpu(self, build, x, *partners):
        """Write a gather of ``x``'s stick dim at an offset inside a wider stick.

        ``index`` holds the even positions; ``partners`` are the tensors ``build``
        writes beside the gather, if any.
        """
        index = torch.arange(0, x.shape[-1], 2)
        self.compare_with_cpu(build, x, *partners, index, run_eager=False)

    def test_rope_on_split_stick_view_cpu(self, hidden, cos, sin):
        """rotate_half on q and k that are view + transpose of one buffer."""
        B, L, H, D = 1, 8, 4, 128

        def rotate_half(t):
            half = t.shape[-1] // 2
            return torch.cat((-t[..., half:], t[..., :half]), dim=-1)

        def fn(hidden, cos, sin):
            q = hidden.view(B, L, H, D).transpose(1, 2)
            k = hidden.view(B, L, H, D).transpose(1, 2)
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)
            return q.contiguous(), k.contiguous()

        self.compare_with_cpu(fn, hidden, cos, sin, run_eager=False)

    def test_stick_splitting_read_pointwise_cpu(self, view, x):
        """A read whose row or slice boundary falls inside a stick (issues #5197,
        #5198, #5227, #5872), compiled and eager.

        ``(view * 2).exp()``, not ``view * 1.0``: the latter already passed on main.
        """
        self.compare_with_cpu(lambda a: (view(a) * 2).exp(), x, atol=0.5, rtol=0.1)

    def test_stick_splitting_read_reduction_cpu(self, view, x):
        self.compare_with_cpu(lambda a: (view(a) * 2).sum(), x, rtol=0.1)

    def test_stick_splitting_read_strided_to_dtype_cpu(self, x):
        """``t[:, ::2].float().half()`` (issue #2851), compiled only.

        The eager result of ``.float()`` is not comparable with the CPU even for
        a dense tensor (see the D2H element-arrangement TODO in ``eager.py``).
        """
        self.compare_with_cpu(lambda a: a[:, ::2].float().half(), x, run_eager=False)

    # --- Migrated from test_ops.py ---

    def test_copy_roundtrip(self, x):
        self.compare_with_cpu(lambda x: x, x)

    def test_mean_default_cpu(self, x):
        self.compare_with_cpu(lambda x: torch.mean(x), x)

    def test_mean_cpu(self, dim, keepdim, x):
        self.compare_with_cpu(lambda x: torch.mean(x, dim=dim, keepdim=keepdim), x)

    def test_zeros_cpu(self, size):
        def fn(device=None):
            return torch.zeros(*size, dtype=torch.float16, device=device)

        self.compare_with_cpu(fn, needs_device=True, cpu_compile=False)

    def test_fill_scalar_cpu(self, value, x, execution_mode):
        def fn(x):
            x = x.clone()
            x.fill_(value)
            return x

        self.compare_with_cpu(
            fn,
            x,
            run_compile=(execution_mode == "compiled"),
            run_eager=(execution_mode == "eager"),
        )

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_addmm_scaled_cpu(self, alpha, input, mat1, mat2):
        self.compare_with_cpu(
            lambda input, mat1, mat2: torch.addmm(input, mat1, mat2, alpha=alpha),
            input,
            mat1,
            mat2,
            atol=2e-1,
            rtol=2e-1,
        )

    def test_addmm_out_cpu(self, input, mat1, mat2):
        def fn(input, mat1, mat2):
            out = torch.empty(
                mat1.shape[0], mat2.shape[1], dtype=input.dtype, device=input.device
            )
            torch.addmm(input, mat1, mat2, out=out)
            return out

        self.compare_with_cpu(fn, input, mat1, mat2, atol=2e-1, rtol=2e-1)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_embedding_cpu(self, indices, weight, padding_idx):
        self.compare_with_cpu(
            lambda indices, weight: torch.nn.functional.embedding(
                indices, weight, padding_idx=padding_idx
            ),
            indices,
            weight,
        )

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_isin_cpu(self, elements, test_elements):
        self.compare_with_cpu(torch.isin, elements, test_elements)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_isin_out_cpu(self, elements, test_elements):
        def fn(elements, test_elements):
            out = torch.empty(elements.shape, dtype=torch.bool, device=elements.device)
            torch.isin(elements, test_elements, out=out)
            return out

        self.compare_with_cpu(fn, elements, test_elements)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_isin_tensor_scalar_cpu(self):
        """Test aten.isin.Tensor_Scalar: test_elements is a Python scalar."""
        elements = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64)
        expected = torch.isin(elements, 3)

        elements_spyre = elements.to("spyre")
        actual = torch.isin(elements_spyre, 3).cpu()
        torch.testing.assert_close(actual, expected)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_isin_tensor_scalar_out_cpu(self):
        """Test aten.isin.Tensor_Scalar_out: test_elements is a scalar, out-variant."""
        elements = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64)
        out_cpu = torch.empty(elements.shape, dtype=torch.bool)
        torch.isin(elements, 3, out=out_cpu)

        elements_spyre = elements.to("spyre")
        out_spyre = torch.empty(elements.shape, dtype=torch.bool, device="spyre")
        torch.isin(elements_spyre, 3, out=out_spyre)
        torch.testing.assert_close(out_spyre.cpu(), out_cpu)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_isin_scalar_tensor_cpu(self):
        """Test torch.isin with scalar element and tensor test_elements."""
        test_elements = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64)
        expected = torch.isin(3, test_elements)

        test_elements_spyre = test_elements.to("spyre")
        actual = torch.isin(3, test_elements_spyre).cpu()
        assert actual.item() == expected.item()

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_isin_scalar_tensor_out_cpu(self):
        """Test torch.isin with scalar element, tensor test_elements, and out param."""
        test_elements = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64)
        out_cpu = torch.empty(0, dtype=torch.bool)
        torch.isin(3, test_elements, out=out_cpu)

        test_elements_spyre = test_elements.to("spyre")
        out_spyre = torch.empty((), dtype=torch.bool, device="spyre")
        torch.isin(3, test_elements_spyre, out=out_spyre)
        assert out_spyre.cpu().item() == out_cpu.item()

    def test_normal_randn_cpu(self):
        """Test that torch.randn with a seeded generator produces matching results."""
        gen = torch.manual_seed(42)
        y_spyre = torch.randn(3, 5, device="spyre", generator=gen)
        gen.manual_seed(42)
        y_cpu = torch.randn(3, 5, device="cpu", generator=gen)
        torch.testing.assert_close(y_spyre.to("cpu"), y_cpu, rtol=0.1, atol=0.1)

    def test_compiled_randn_fallback_cpu(self):
        """Test that compiled torch.randn with a seeded generator produces matching results."""

        def fn(x):
            return x * 2 + torch.randn(64, 256, dtype=torch.float16, device=x.device)

        compiled = torch.compile(fn)
        x_spyre = torch.full((64, 256), 3.0, dtype=torch.float16, device="spyre")
        compiled(x_spyre)  # warmup: compile before seeding so RNG state matches
        torch.manual_seed(42)
        y_spyre = compiled(x_spyre)

        x_cpu = torch.full((64, 256), 3.0, dtype=torch.float16)
        torch.manual_seed(42)
        y_cpu = fn(x_cpu)
        torch.testing.assert_close(y_spyre.cpu(), y_cpu, rtol=0.1, atol=0.1)

    def test_uniform_cpu(self):
        """Test that tensor.uniform_() produces values in [0, 1)."""
        x_spyre = torch.tensor(
            [[1, 2, 3], [4, 5, 6]], dtype=torch.float16, device="spyre"
        )
        x_spyre.uniform_()
        x_cpu = x_spyre.to("cpu")
        assert torch.all(x_cpu >= 0.0) and torch.all(x_cpu < 1.0), (
            f"uniform_ values out of range [0, 1): {x_cpu}"
        )
        assert not torch.all(x_cpu == x_cpu[0, 0]), (
            "uniform_ produced all identical values"
        )

    def test_uniform_custom_range_cpu(self):
        """Test that tensor.uniform_(-5, 5) produces values in [-5, 5)."""
        x_spyre = torch.tensor(
            [1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float16, device="spyre"
        )
        x_spyre.uniform_(-5.0, 5.0)
        x_cpu = x_spyre.to("cpu")
        assert torch.all(x_cpu >= -5.0) and torch.all(x_cpu < 5.0), (
            f"uniform_ values out of range [-5, 5): {x_cpu}"
        )
        assert not torch.all(x_cpu == x_cpu[0]), (
            "uniform_ produced all identical values"
        )

    def test_random_from_cpu(self):
        """Test that tensor.random_(-5, 5) fills a tensor with random values in [-5, 5)."""
        gen = torch.manual_seed(42)
        x_spyre = torch.zeros(3, 5, dtype=torch.float16, device="spyre")
        y_cpu = torch.zeros(3, 5, dtype=torch.float16, device="cpu")
        y_cpu.random_(-5, 5, generator=gen)
        gen.manual_seed(42)
        x_spyre.random_(-5, 5, generator=gen)
        x_cpu = x_spyre.to("cpu")

        assert torch.all(x_cpu >= -5) and torch.all(x_cpu < 5), (
            f"random_ values out of range [-5, 5): {x_cpu}"
        )
        assert not torch.all(x_cpu == x_cpu[0]), "random_ produced all identical values"
        torch.testing.assert_close(x_cpu, y_cpu, rtol=0.0, atol=0.0)

    @pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_tril_bool_cpu(self, op, source, n):
        """Bool tril/triu on device, the bool taken from ``source``."""
        values = ((torch.arange(n * n) * 7) % 5).reshape(n, n)
        if source == "host":
            self.compare_with_cpu(op, values > 1, atol=0, rtol=0)
            return
        operand = {
            "f16cmp": torch.float16,
            "f32cmp": torch.float32,
            "i32cmp": torch.int32,
        }[source]
        self.compare_with_cpu(
            lambda t: op(t > 1), values.to(operand), atol=0, rtol=0, run_eager=False
        )

    @pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_tril_cpu(self, x):
        def fn(input):
            return torch.tril(input)

        self.compare_with_cpu(fn, x)

    @pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_triu_cpu(self, x, diagonal):
        def fn(input, diagonal):
            return torch.triu(input, diagonal)

        if x.dtype == torch.float16 and torch.isinf(x).any():
            # Host infinities are finite +/-2^32 on device. triu preserves
            # them, but the additional LX arithmetic may overflow to NINF.
            ref_input = x.to(torch.float64)
            ref_input = torch.where(
                torch.isinf(ref_input),
                ref_input.sign() * DLFLOAT16_INF_SENTINEL,
                ref_input,
            )
            self.compare_with_cpu(
                fn, x, diagonal, dlfloat16_reference=fn(ref_input, diagonal)
            )
        else:
            self.compare_with_cpu(fn, x, diagonal)

    @pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_triu_int_cpu(self, x, diagonal):
        def fn(input, diagonal):
            return torch.triu(input, diagonal)

        self.compare_with_cpu(fn, x, diagonal)

    @pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_eye_cpu(self, *args):
        # A trailing dtype is optional, so a shape-only entry reads as float16.
        if args and isinstance(args[-1], torch.dtype):
            *shape, dtype = args
        else:
            shape, dtype = args, torch.float16

        def fn(device=None):
            return torch.eye(*shape, dtype=dtype, device=device)

        # 0 and 1 are exact in every served type, so agreement is bit for bit.
        self.compare_with_cpu(fn, needs_device=True, atol=0.0, rtol=0.0)

    @pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_tril_nonfinite_cpu(self, op, dtype):
        """``tril`` and ``triu`` drop inf and NaN to 0 and keep them where kept."""
        fn = getattr(torch, op)
        x = ((torch.arange(64 * 64) % 7) + 1).to(torch.float32).reshape(64, 64)
        specials = {
            (0, 5): float("inf"),
            (5, 0): float("inf"),
            (1, 9): float("-inf"),
            (9, 1): float("-inf"),
            (2, 11): float("nan"),
            (11, 2): float("nan"),
        }
        for (i, j), value in specials.items():
            x[i, j] = value
        x = x.to(dtype)
        if dtype == torch.float32:
            self.compare_with_cpu(fn, x, atol=0.0, rtol=0.0)
            return
        # Neither 16-bit format has inf on device: a host infinity comes back as
        # +/-2**32, so the reference holds that instead.
        wide = x.to(torch.float64)
        ref = fn(
            torch.where(torch.isinf(wide), wide.sign() * DLFLOAT16_INF_SENTINEL, wide)
        )
        if dtype == torch.float16:
            self.compare_with_cpu(fn, x, atol=0.0, rtol=0.0, dlfloat16_reference=ref)
        else:
            self.compare_with_cpu(
                fn, x, atol=0.0, rtol=0.0, cpu_eager_result=ref.to(dtype)
            )

    @pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_tril_int_exact_cpu(self, op, shape, diagonal, dtype):
        """Integer ``tril`` and ``triu`` keep values past 2**24 exactly.

        float32 holds integers exactly only to 2**24, so the payload spans
        +/-2**30 and is compared bit for bit.
        """
        x = cached_randint(shape, low=-(2**30), high=2**30, dtype=dtype)

        def fn(input):
            return getattr(torch, op)(input, diagonal)

        self.compare_with_cpu(fn, x, atol=0, rtol=0)

    @pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_tril_triu_out_cpu(self, op, dtype, alias):
        """``tril``/``triu`` with ``out=``, into a fresh tensor or into the input."""
        x = ((torch.arange(100 * 100) % 257) - 128).reshape(100, 100).to(dtype)

        def fn(input):
            out = input.clone() if alias else torch.empty_like(input)
            getattr(torch, op)(out if alias else input, 1, out=out)
            return out

        self.compare_with_cpu(fn, x, atol=0, rtol=0)

    @pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_arange_out_cpu(self, bounds, dtype):
        """``arange`` with ``out=`` fills ``out`` in its own dtype."""
        length = len(range(*bounds))

        def fn(device=None):
            out = torch.empty(length, dtype=dtype, device=device)
            torch.arange(*bounds, out=out)
            return out

        self.compare_with_cpu(fn, needs_device=True, atol=0, rtol=0)

    @pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_arange_reduce_unaligned_cpu(self, reduce, dtype):
        """A reduction over an ``arange`` of a length that ends inside a stick.

        Every result is an exact integer: float32 holds the sums, and float16
        is checked only through ``max`` and ``amin``, whose results are inputs.
        So agreement is bit for bit.
        """

        def fn(device=None):
            ramp = torch.arange(100, dtype=dtype, device=device)
            if reduce == "cumsum":
                return ramp.cumsum(0)
            if reduce == "scaled_sum":
                return (ramp * 2).sum()
            if reduce == "min":
                # amin rather than min: eager x.min() has no Spyre kernel.
                return (ramp - 200).amin()
            return getattr(ramp, reduce)()

        self.compare_with_cpu(fn, needs_device=True, atol=0.0, rtol=0.0)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    @inductor_config.patch({"cpsat_time_limit_seconds": 30})
    def test_sdpa_cpu(self, q, k, v, attn_mask, is_causal, enable_gqa):
        def fn(q, k, v, attn_mask, is_causal, enable_gqa):
            return torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask, is_causal=is_causal, enable_gqa=enable_gqa
            )

        self.compare_with_cpu(fn, q, k, v, attn_mask, is_causal, enable_gqa)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_sdpa_bf16_gqa_noncontiguous_query_pool_planning(self):
        """Regression test for issue #3775: a bf16 GQA SDPA result with a
        non-contiguous query (the `view(...).transpose(1, 2)` layout normal
        transformer attention blocks produce) and an in-bundle consumer (the
        trailing `+ 0`) previously returned finite but catastrophically wrong
        values under HBM pool planning, because the SDPA output buffer's
        cross-bundle allocation-dict aliasing was not detected as pool-
        ineligible. Adapted from the standalone reproducer posted on PR #3707
        by arielge, which traced this to 0/5 matching generation tokens on
        Qwen2.5-1.5B in bf16."""
        generator = torch.Generator().manual_seed(1337)
        q_source = (
            torch.randn((1, 64, 1536), dtype=torch.bfloat16, generator=generator) * 0.1
        )
        k_source = (
            torch.randn((1, 64, 256), dtype=torch.bfloat16, generator=generator) * 0.1
        )
        v_source = (
            torch.randn((1, 64, 256), dtype=torch.bfloat16, generator=generator) * 0.1
        )
        q = q_source.view(1, 64, 12, 128).transpose(1, 2)
        k = k_source.view(1, 64, 2, 128).transpose(1, 2).contiguous()
        v = v_source.view(1, 64, 2, 128).transpose(1, 2).contiguous()
        mask = torch.zeros((1, 1, 64, 64), dtype=torch.bfloat16)
        upper = torch.triu(torch.ones(64, 64, dtype=torch.bool), 1)
        mask[:, :, upper] = torch.finfo(torch.bfloat16).min

        def fn(q, k, v, mask):
            attention = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                dropout_p=0.0,
                scale=1 / 128**0.5,
                enable_gqa=True,
            )
            return attention + 0

        expected = fn(q, k, v, mask)
        actual = torch.compile(fn, dynamic=False)(
            q.to("spyre"), k.to("spyre"), v.to("spyre"), mask.to("spyre")
        ).cpu()

        expected = expected.float().flatten()
        actual = actual.float().flatten()
        cosine = F.cosine_similarity(actual, expected, dim=0).item()
        assert torch.isfinite(actual).all() and cosine >= 0.99, (
            f"cosine={cosine:.8f} max_abs={(actual - expected).abs().max().item():.8f}"
        )

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_sdpa_bf16_gqa_decode_heads_inner_query(self):
        """Decode SDPA must correctly consume a physically heads-inner query."""
        num_heads, num_kv_heads, head_dim = 16, 1, 512
        generator = torch.Generator().manual_seed(1337)
        query = (
            torch.randn(
                (1, num_heads, 1, head_dim),
                dtype=torch.bfloat16,
                generator=generator,
            )
            * 0.1
        )
        key = (
            torch.randn(
                (1, num_kv_heads, 64, head_dim),
                dtype=torch.bfloat16,
                generator=generator,
            )
            * 0.1
        )
        value = (
            torch.randn(
                (1, num_kv_heads, 64, head_dim),
                dtype=torch.bfloat16,
                generator=generator,
            )
            * 0.1
        )
        mask = torch.zeros((1, 1, 1, 64), dtype=torch.bfloat16)

        def fn(query, key, value, mask):
            return F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=mask,
                dropout_p=0.0,
                scale=1 / head_dim**0.5,
                enable_gqa=True,
            )

        # This is the exact device tiling emitted for Gemma's in-graph RoPE
        # query at decode: logical [B, H, 1, D], but heads nested after the
        # stick axis.  Construct it explicitly so the regression does not
        # depend on hash-sensitive LX allocation decisions.
        layout_type = sys.modules["torch_spyre._C"].SpyreTensorLayout
        heads_inner = layout_type(
            list(query.size()),
            list(query.stride()),
            query.dtype,
            [1, 0, 2, 3],
        )
        assert list(heads_inner.device_size) == [1, 1, 8, num_heads, 64]
        query_spyre = query.to("spyre", device_layout=heads_inner)

        with fresh_inductor_cache():
            actual = torch.compile(fn, dynamic=False)(
                query_spyre,
                key.to("spyre"),
                value.to("spyre"),
                mask.to("spyre"),
            ).cpu()

        expected = fn(query, key, value, mask)
        cosine = F.cosine_similarity(
            actual.float().flatten(), expected.float().flatten(), dim=0
        ).item()
        assert torch.isfinite(actual).all() and cosine >= 0.99, (
            f"cosine={cosine:.8f} "
            f"max_abs={(actual.float() - expected.float()).abs().max().item():.8f}"
        )

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_sdpa_bf16_gqa_decode_with_in_graph_rope_query(self):
        """An LX-resident RoPE result must retain its ownership into SDPA."""
        num_heads, num_kv_heads, head_dim = 16, 1, 512
        generator = torch.Generator().manual_seed(1337)
        query = (
            torch.randn(
                (1, num_heads, 1, head_dim),
                dtype=torch.bfloat16,
                generator=generator,
            )
            * 0.1
        )
        key = (
            torch.randn(
                (1, num_kv_heads, 128, head_dim),
                dtype=torch.bfloat16,
                generator=generator,
            )
            * 0.1
        )
        value = (
            torch.randn(
                (1, num_kv_heads, 128, head_dim),
                dtype=torch.bfloat16,
                generator=generator,
            )
            * 0.1
        )
        mask = torch.zeros((1, 1, 1, 128), dtype=torch.bfloat16)
        freqs = torch.zeros((1, 1, 2, 2, head_dim // 2), dtype=torch.bfloat16)
        freqs[:, :, 0, 0, :] = 1
        freqs[:, :, 1, 1, :] = 1

        def fn(query, key, value, mask, freqs):
            batch, heads, length, dim = query.shape
            query_pairs = query.transpose(1, 2).reshape(
                batch, length, heads, 2, dim // 2
            )
            query = (
                freqs[:, :, None, :, :, :]
                .mul(query_pairs.unsqueeze(-3))
                .sum(4, keepdim=True)
                .flatten(3)
                .transpose(1, 2)
            )
            return F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=mask,
                dropout_p=0.0,
                scale=1.0,
                enable_gqa=True,
            )

        expected = fn(query, key, value, mask, freqs)
        with fresh_inductor_cache():
            actual = torch.compile(fn, dynamic=False)(
                query.to("spyre"),
                key.to("spyre"),
                value.to("spyre"),
                mask.to("spyre"),
                freqs.to("spyre"),
            ).cpu()

        cosine = F.cosine_similarity(
            actual.float().flatten(), expected.float().flatten(), dim=0
        ).item()
        assert torch.isfinite(actual).all() and cosine >= 0.99, (
            f"cosine={cosine:.8f} "
            f"max_abs={(actual.float() - expected.float()).abs().max().item():.8f}"
        )

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_implicit_loading(self):
        def test(end, device=None):
            return torch.arange(end, device=device, dtype=torch.float16)

        compiled = torch.compile(test, backend="inductor")
        output = compiled(64.0, device="spyre")

        _ = output.cpu()

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_item_cpu(self, *args):
        """Test .item() operation on Spyre tensors"""
        if len(args) == 1:
            x = args[0]

            def fn(t):
                return t.item()

            self.compare_with_cpu(fn, x, cpu_compile=False)

        elif len(args) == 2:
            x, y = args

            def fn(a, b):
                result = a * b
                return result.item()

            self.compare_with_cpu(fn, x, y, cpu_compile=False)

    def test_split_cpu(self, op, dim, index, x):
        def fn(x):
            return op(dim, index, x)

        self.compare_with_cpu(fn, x, clone_inputs=True, run_eager=False)

    @pytest.mark.filterwarnings(
        "ignore:aten.arange.*:torch_spyre.ops.fallbacks.FallbackWarning"
    )
    def test_slice_cpu(self, op, dim, start, end, x, *args):
        def fn(x, *args):
            if dim == 0:
                return op(dim, x[start:end], *args)
            elif dim == 1:
                return op(dim, x[:, start:end], *args)
            elif dim == 2:
                return op(dim, x[:, :, start:end], *args)

        self.compare_with_cpu(fn, x, *args, clone_inputs=True, run_eager=False)

    def test_slice_stick_mutation_layout_update_cpu(self, dim, start, end, x, y):
        """Test that device_tensor_layout() updates to alt STL after slice-mutation."""

        def fn(x, y):
            if dim == 1:
                z = x[:, start:end].copy_(y)
            elif dim == 2:
                z = x[:, :, start:end].copy_(y)
            return y + z

        x_spyre = x.clone().to("spyre")
        y_spyre = y.clone().to("spyre")
        pre = x_spyre.device_tensor_layout()

        compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False)
        compiled(x_spyre, y_spyre)

        post = x_spyre.device_tensor_layout()
        self.assertNotEqual(
            (list(pre.device_size), list(pre.stride_map)),
            (list(post.device_size), list(post.stride_map)),
            msg=(
                "device_tensor_layout was not updated after slice mutation; "
                "set_spyre_tensor_layout did not run. "
                f"pre={pre}, post={post}"
            ),
        )

        expected = x.clone()
        if dim == 1:
            expected[:, start:end].copy_(y)
        elif dim == 2:
            expected[:, :, start:end].copy_(y)
        torch.testing.assert_close(x_spyre.cpu(), expected, atol=0.1, rtol=0.1)

    @expects_raise
    def test_slice_stick_mutation_no_alt_dim_raises(self):
        """Test that offset-stick slice mutation raises Unsupported when no alt dim is divisible by stick_size."""

        def fn(x, y):
            x[32:96].copy_(y)
            return x.clone()

        x = torch.randn(128, dtype=torch.float16, device="spyre")
        y = torch.randn(64, dtype=torch.float16, device="spyre")

        compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False)
        with pytest.raises(Exception) as exc_info:
            compiled(x, y)
        assert "no offset-free alternative stick dim" in str(exc_info.value)

    def test_slice_stick_mutation_size1_alt_dim(self):
        """An offset-stick slice write into [1, N] moves the stick to the size-1 dim.

        Regression test for #3916, which raised "no offset-free alternative
        stick dim" because the size-1 row could not be a stick candidate.
        """

        def fn(src):
            out = torch.zeros(1, 256, dtype=src.dtype, device=src.device)
            out[:, 32:160].copy_(src)
            return out

        self.compare_with_cpu(fn, cached_randn((1, 128)), run_eager=False)

    def test_slice_synthetic_dims_cpu(self, x):
        def fn(x):
            return x[:, 1:2, :, :, :] + x[:, :, 2:3, :, :]

        self.compare_with_cpu(fn, x, clone_inputs=True, run_eager=False)

    def test_slice_scatter_cpu(self, op, dim, start, end, x, src):
        """Slice writes lowered by ``lower_slice_scatter``."""

        self.compare_with_cpu(
            lambda x, src: op(dim, start, end, x, src),
            x,
            src,
            clone_inputs=True,
            run_eager=False,
            atol=0.005,
            rtol=0.005,
        )

    @expects_raise
    def test_slice_scatter_step_raises(self):
        """A strided (non-unit-step) slice_scatter raises Unsupported."""

        def fn(x, src):
            base = x + 1.0
            return torch.slice_scatter(base, src, dim=0, start=0, end=128, step=2)

        x = torch.randn(128, 128, dtype=torch.float16, device="spyre")
        src = torch.randn(64, 128, dtype=torch.float16, device="spyre")

        compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False)
        with pytest.raises(Exception) as exc_info:
            compiled(x, src)
        assert "step" in str(exc_info.value)

    def test_rope_cpu(self, q, freqs):
        def fn(q, freqs):
            B, S, E = q.shape
            D = freqs.shape[-1] * 2
            H = E // D
            q_ = q.view(B, S, H, D).view(B, S, H, 2, D // 2)
            mul_out = freqs[:, :, None, :, :, :] * q_.unsqueeze(-3)
            sum_out = mul_out.sum(4, keepdim=True)
            q_out = sum_out.flatten(3)
            return q_out

        self.compare_with_cpu(fn, q, freqs, cpu_compile=False)

    def test_sum_eager(self, op, dim: int, keepdim: bool, x):
        self.compare_with_cpu(lambda x: op(x, dim=dim, keepdim=keepdim), x)

    def test_expand_broadcast_reduction_base(
        self, expand_shape, x, op=torch.sum, dim=-1, transpose=None
    ):
        # Whole-number inputs let a zero-tolerance assert_close catch a dropped/
        # double-counted term that a loose tolerance (or shape-broadcasting allclose)
        # would hide.
        def fn(t):
            t = t.expand(expand_shape)
            if transpose is not None:
                t = t.transpose(*transpose)
            return op(t, dim=dim)

        self.compare_with_cpu(fn, x, atol=0, rtol=0)

    def test_expand_broadcast_reduction_fused_base(self, x, y):
        self.compare_with_cpu(
            lambda x, y: x.sum(1) + y.expand_as(x).sum(1), x, y, atol=0, rtol=0
        )

    def test_mean_eager(self, op, dim: int, keepdim: bool, x):
        self.compare_with_cpu(lambda x: op(x, dim=dim, keepdim=keepdim), x)

    def test_max_eager(self, op, dim: int, keepdim: bool, x):
        self.compare_with_cpu(lambda x: op(x, dim=dim, keepdim=keepdim)[0], x)

    def test_min_eager(self, op, dim: int, keepdim: bool, x):
        self.compare_with_cpu(lambda x: op(x, dim=dim, keepdim=keepdim)[0], x)

    def test_where_eager_default_fallback(self, op, condition):
        self.compare_with_cpu(lambda condition: op(condition), condition)

    def test_where_eager(self, op, condition, x, y):
        self.compare_with_cpu(
            lambda condition, x, y: op(condition, x, y), condition, x, y
        )

    def test_where_eager_scalar(self, op, condition, x, y):
        x = torch.tensor(x, dtype=torch.float16)
        y = torch.tensor(y, dtype=torch.float16)
        self.compare_with_cpu(
            lambda condition, x, y: op(condition, x, y), condition, x, y
        )

    def test_where_eager_selfout(self, op, condition, x, y, z):
        self.compare_with_cpu(
            lambda condition, x, y, z: op(condition, x, y, out=z), condition, x, y, z
        )

    def test_masked_fill_scalar_eager(self, op, mask, x, value):
        # clone_inputs: the in-place op mutates x, so the CPU reference and the
        # Spyre run must each get a fresh copy.
        self.compare_with_cpu(
            lambda mask, x: op(x, mask, value), mask, x, clone_inputs=True
        )

    def test_attn_qkv_paths(self, q, k, v):
        # This tests the dataflows between rope/qkv projection and SDPA for q, k, and v
        def fn(q, k, v):
            B, Sq, Hq = q.shape[0:3]
            D = q.shape[-1] * 2
            Sk, Hk = k.shape[1:3]
            expansion = Hq // Hk
            # (post-rope) B S Hq 2 1 D/2 --(view)-> B S Hq D --(transpose)-> B Hq S D -> identity (contiguous)
            q_attn = q.view(B, Sq, Hq, D).transpose(1, 2).contiguous()
            # (post-rope) B S Hk 2 1 D/2 --(view)-> B S Hk D --(transpose)-> B Hk S D --(unsqueeze)-> B Hk 1 S D --(expand)-> B Hk 4 S D --(flatten)-> B 4Hk S D --(transpose)-> B 4Hk D S -> restickify
            k_attn = (
                k.view(B, Sk, Hk, D)
                .transpose(1, 2)
                .unsqueeze(2)
                .expand(-1, -1, expansion, -1, -1)
                .flatten(1, 2)
                .transpose(2, 3)
                .contiguous()
            )
            # (post-v proj) B S Hv*D --(view)-> B S Hv D --(transpose)-> B Hv S D --(unsqueeze)-> B Hv 1 S D --(expand)-> B Hv 4 S D --(flatten)-> B 4Hk S D -> identity (contiguous)
            v_attn = (
                v.view(B, Sk, Hk, D)
                .transpose(1, 2)
                .unsqueeze(2)
                .expand(-1, -1, expansion, -1, -1)
                .flatten(1, 2)
                .contiguous()
            )
            return q_attn, k_attn, v_attn

        # TODO(aviros): Add support for missing eager ops and debug remaining issues to match eager results
        self.compare_with_cpu(fn, q, k, v, cpu_compile=False, run_eager=False)

    def test_to_dtype_op_map(self, src, dst):
        result = DtypeOpTable.get_operator(src, dst)
        conversions = DtypeOpTable.get_table()
        if (src, dst) in conversions:
            expected = conversions[(src, dst)]
            assert result == expected, (
                f"Expected {expected} for {src}->{dst}, got {result}"
            )
        else:
            assert result is None, (
                f"Expected None for unsupported {src}->{dst}, got {result}"
            )

    def test_dtype_op_table_keys_are_torch_dtypes(self):
        """DtypeOpTable keys use torch.dtype objects, not internal SEN names."""
        table = DtypeOpTable.get_table()
        for src, dst in table.keys():
            assert isinstance(src, torch.dtype), (
                f"Expected torch.dtype key, got {type(src)}: {src}"
            )
            assert isinstance(dst, torch.dtype), (
                f"Expected torch.dtype key, got {type(dst)}: {dst}"
            )
        for src, dst in DtypeOpTable.get_dtype_pairs():
            assert isinstance(src, torch.dtype), (
                f"Expected torch.dtype in pairs, got {type(src)}: {src}"
            )
            assert isinstance(dst, torch.dtype), (
                f"Expected torch.dtype in pairs, got {type(dst)}: {dst}"
            )

    def test_dtype_op_table_identity_pairs_symmetric(self):
        """Identity pairs are symmetric — (A,B) identity iff (B,A) identity.

        X→bool pairs are excluded: bool sources use get_bool_src_operator
        (keyed on the physical DataFormats, not torch.dtype), so they are
        intentionally absent from the regular get_operator table.
        """
        identity_pairs = [
            (src, dst)
            for src, dst in DtypeOpTable.get_dtype_pairs()
            if DtypeOpTable.get_operator(src, dst) == IDENTITY_OP
            and dst != torch.bool  # bool-src uses get_bool_src_operator
        ]
        for src, dst in identity_pairs:
            rev = DtypeOpTable.get_operator(dst, src)
            assert rev == IDENTITY_OP, (
                f"({src},{dst}) is identity but ({dst},{src}) returned {rev}"
            )

    def test_dtype_op_table_bool_gate_matches_codegen(self):
        """A bool conversion the lowering accepts has an op in every bool format.

        The lowering decides from torch dtypes alone, before a bool has its
        device format, and the codegen resolves the op from that format. Each
        destination it accepts must therefore resolve under every format a bool
        can take, or a conversion compiles to an Unsupported error.
        """
        bool_formats = [
            fmt
            for fmt in DataFormats.__members__.values()
            if bool_equivalent_dtype(fmt) is not None
        ]
        assert bool_formats
        dtypes = {dtype for pair in DtypeOpTable.get_dtype_pairs() for dtype in pair}
        for dst in dtypes:
            if not DtypeOpTable.is_supported(torch.bool, dst):
                continue
            for fmt in bool_formats:
                assert DtypeOpTable.get_bool_src_operator(fmt, dst) is not None, (
                    f"bool -> {dst} is accepted but has no op from {fmt}"
                )

    def test_to_dtype_cpu(self, x, dst_dtype):
        def fn(x, dst_dtype):
            return x.to(dtype=dst_dtype)

        self.compare_with_cpu(
            fn,
            x,
            dst_dtype,
            cpu_compile=False,
            run_eager=False,
        )

    def test_round_trip_to_dtype_copy_cpu(self, s, dst_dtype):
        d = torch.zeros_like(s, dtype=dst_dtype)

        def fn(d, s):
            d.copy_(s)
            return d.to(s.dtype), d

        self.compare_with_cpu(
            fn,
            d,
            s,
            cpu_compile=False,
            run_eager=False,
        )

    def test_round_trip_to_dtype_cpu(self, op, x, dst_dtype):
        def fn(op, x, dst_dtype):
            y = x.to(dst_dtype)
            z = op(y, y)
            return z.to(x.dtype)

        self.compare_with_cpu(
            fn,
            op,
            x,
            dst_dtype,
            cpu_compile=False,
            run_eager=False,
        )

    def test_round_trip_to_dtype_implicit_cpu(self, op, x, dst_dtype):
        y = x.clone()

        def fn(op, x, y, dst_dtype):
            x_dst = x.to(dst_dtype)
            z = op(x_dst, y)
            return z.to(x.dtype)

        self.compare_with_cpu(
            fn,
            op,
            x,
            y,
            dst_dtype,
            cpu_compile=False,
            run_eager=False,
        )

    def test_reduction_with_to_dtype_cpu(self, op, x, dst_dtype):
        def fn(op, x, dst_dtype):
            return op(x, dtype=dst_dtype)

        self.compare_with_cpu(
            fn,
            op,
            x,
            dst_dtype,
            cpu_compile=False,
            run_eager=False,
        )

    def test_reduction_with_to_dtype_round_trip_cpu(self, op, x, mid_dtype):
        def fn(op, x, mid_dtype):
            return op(x.to(mid_dtype), dim=-1, keepdim=True).to(x.dtype)

        self.compare_with_cpu(
            fn,
            op,
            x,
            mid_dtype,
            cpu_compile=False,
            run_eager=False,
        )

    def test_ea_reduction_dl16tofp32_cpu(self, op, dim, x):
        # DL16_TO_FP32 input: fp16 upcast to fp32 in-graph.
        # Case A (dim=-1, stick): stagger consumed → STANDARD output.
        # Case B (dim=0/1, non-stick): stagger preserved → DL16_TO_FP32 output;
        #   D2H restore (#5484) un-shuffles the staggered output.
        def fn(op, dim, x):
            z = x.to(torch.float32)
            return op(z, dim=dim)

        self.compare_with_cpu(fn, op, dim, x, cpu_compile=False, run_eager=False)

    def test_ea_reduction_fp32todl16_cpu(self, op, dim, x):
        # FP32_TO_DL16 input: fp32 downcast to fp16 in-graph.
        # Case A (dim=-1, stick): stagger consumed → STANDARD output.
        # Case B (dim=0/1, non-stick): stagger preserved → FP32_TO_DL16 output;
        #   D2H restore (#5484) un-shuffles the staggered output.
        def fn(op, dim, x):
            z = x.to(torch.float16)
            return op(z, dim=dim)

        self.compare_with_cpu(fn, op, dim, x, cpu_compile=False, run_eager=False)

    def test_ea_reduction_dl16tofp32_nonstick_cpu(self, op, dim, x):
        # DL16_TO_FP32 with stick on a non-trailing dim: produced by
        # softmax(fp16, dim=0, dtype=fp32), whose stick is on dim=0.
        # Case A (reduce_dim=0, stick dim): order-independent → STANDARD output.
        # Case B (reduce_dim=-1, non-stick dim): intra-stick preserved → DL16_TO_FP32 output.
        def fn(op, dim, x):
            z = torch.softmax(x, dim=0, dtype=torch.float32)
            return op(z, dim=dim)

        self.compare_with_cpu(fn, op, dim, x, cpu_compile=False, run_eager=False)

    def test_ea_reduction_fp32todl16_nonstick_cpu(self, op, dim, x):
        # FP32_TO_DL16 with stick on a non-trailing dim: produced by
        # softmax(fp32, dim=0, dtype=fp16), whose stick is on dim=0.
        # Case A (reduce_dim=0, stick dim): order-independent → STANDARD output.
        # Case B (reduce_dim=-1, non-stick dim): intra-stick preserved → FP32_TO_DL16 output.
        def fn(op, dim, x):
            z = torch.softmax(x, dim=0, dtype=torch.float16)
            return op(z, dim=dim)

        self.compare_with_cpu(fn, op, dim, x, cpu_compile=False, run_eager=False)

    def test_ea_reduction_dl16tofp32_then_standard_add_cpu(self, x, y):
        # The reduction output keeps the DL16_TO_FP32 EA (#5553) and meets a
        # STANDARD operand in the add. Correct only once the staggered sum is
        # shuffled to STANDARD first (#5495).
        def fn(x, y):
            return x.float().sum(0) + y

        self.compare_with_cpu(fn, x, y, cpu_compile=False, run_eager=False)

    def test_ea_reduction_dl16tofp32_mean_pool_cpu(self, x, lens):
        def fn(x, lens):
            return (x.to(torch.float32).sum(dim=1) / lens).to(torch.float16)

        self.compare_with_cpu(fn, x, lens, cpu_compile=False, run_eager=False)

    def test_round_trip_to_dtype_mixed_ea_broadcast_cpu(self, op, x, w):
        # Positive complement to _invalid: a mixed-EA op IS supported when the
        # STANDARD operand broadcasts at the stick dim. x is fp16 with a stick
        # aligned to 64; w is fp32 with a trailing size-1 dim, so op(x, w) upcasts
        # x to a staggered fp32 (DL16_TO_FP32) combined with the STANDARD fp32
        # operand w. This is allowed because w's stick has a single element, so
        # there is no ordering for the two EAs to disagree on.
        #
        # The result is round-tripped back to fp16 so it is de-staggered: a
        # staggered fp32 device tensor is not re-arranged on CPU readback and
        # therefore cannot be compared to CPU directly.
        def fn(op, x, w):
            z = op(x, w)
            return z.to(x.dtype)

        self.compare_with_cpu(
            fn,
            op,
            x,
            w,
            cpu_compile=False,
            run_eager=False,
        )

    def test_add_constant_cpu(self, op, x):
        def fn(op, x):
            return op(x, 1.0)

        self.compare_with_cpu(fn, op, x, cpu_compile=False, run_eager=False)

    def test_bool_conversion_from_spyre(self):
        torch.manual_seed(42)

        def test_fn(input):
            tmp = torch.mul(input, input)
            tmp = tmp.to(dtype=torch.bool)
            return tmp

        input_cpu = (torch.randn(64) > 0.0).to(dtype=torch.float16)
        expected_output = test_fn(input_cpu)

        input_spyre = input_cpu.to("spyre")
        compiled_fn = torch.compile(test_fn, backend="inductor")
        output_spyre = compiled_fn(input_spyre)
        output_cpu = output_spyre.cpu()

        assert torch.equal(output_cpu, expected_output), (
            f"Bool conversion failed: got {output_cpu.sum().item()}/{64} True, expected {expected_output.sum().item()}/{64}"
        )

    def test_bool_fp16_src_to_fp32_cpu(self):
        # A bool produced from an fp16 comparison is physically SEN169_FP16.
        # Converting it to fp32 must resolve via DL16TOFP32_OP (issue #1482).
        def fn(x, y):
            return (x > y).to(dtype=torch.float32)

        x = cached_randn((64,), dtype=torch.float16)
        y = cached_randn((64,), dtype=torch.float16)
        self.compare_with_cpu(fn, x, y, cpu_compile=False, run_eager=False)

    def test_bool_fp32_src_to_fp32_cpu(self):
        # A bool produced from an fp32 comparison is physically IEEE_FP32.
        # Converting it to fp32 is an identity reinterpret. Asserting on the
        # op_spec debug log (not just numeric correctness) confirms Spyre
        # actually emits IDENTITY_OP for this conversion, rather than e.g.
        # silently falling back to CPU and happening to match.
        def fn(x, y):
            return (x > y).to(dtype=torch.float32)

        x = cached_randn((64,), dtype=torch.float32)
        y = cached_randn((64,), dtype=torch.float32)
        with self.assertLogs("spyre.inductor.spyre_kernel", level="DEBUG") as logs:
            self.compare_with_cpu(fn, x, y, cpu_compile=False, run_eager=False)
        self.assertTrue(
            any("op_spec: identity," in message for message in logs.output),
            f"Expected an identity op_spec, got: {logs.output}",
        )

    def test_bool_fp32_src_to_fp16_cpu(self):
        # A bool produced from an fp32 comparison is physically IEEE_FP32.
        # Converting it to fp16 must resolve via FP32TODL16_OP.
        def fn(x, y):
            return (x > y).to(dtype=torch.float16)

        x = cached_randn((64,), dtype=torch.float32)
        y = cached_randn((64,), dtype=torch.float32)
        self.compare_with_cpu(fn, x, y, cpu_compile=False, run_eager=False)

    def test_bool_host_to_fp32_cpu(self):
        # Literal repro from issue #1482: a host bool converted to fp32 and read
        # back directly, as a staggered float32 like any float16 source's.
        def fn(x):
            return x.to(dtype=torch.float32)

        x = torch.randint(0, 2, (64,), dtype=torch.bool)
        self.compare_with_cpu(fn, x, cpu_compile=False, run_eager=False)

    def test_bool_host_reshaped_to_fp32_cpu(self):
        # Same as test_bool_host_to_fp32_cpu, but through a reshape view first,
        # which leaves 8 elements on the stick dim. The only input layout folds
        # rows into one stick (stick expression 8*d0 + d1), which the conversion
        # cannot read; it found no output layout until #6557, and now reads the
        # input relocated or sparse like any other unservable read.
        def fn(x):
            return x.reshape(8, 8).to(dtype=torch.float32)

        x = torch.randint(0, 2, (64,), dtype=torch.bool)
        self.compare_with_cpu(fn, x, cpu_compile=False, run_eager=False)

    def test_bool_host_to_fp32_consumed_cpu(self):
        # A host bool is float16-format like a computed one: its float32 is
        # staggered, and converting the result back to float16 in-graph restores
        # the order.
        def fn(x):
            return (x.to(dtype=torch.float32) * 3).to(torch.float16)

        x = (torch.arange(4 * 128) % 3 == 0).reshape(4, 128)
        self.compare_with_cpu(
            fn, x, atol=0.0, rtol=0.0, cpu_compile=False, run_eager=False
        )

    def test_bool_host_to_fp16_cpu(self):
        # A host bool is float16-format on device, so converting it to float16
        # is an identity byte copy.
        def fn(x):
            return x.to(dtype=torch.float16)

        x = torch.randint(0, 2, (64,), dtype=torch.bool)
        self.compare_with_cpu(fn, x, cpu_compile=False, run_eager=False)

    def _assert_conversion_on_device(self, op, fn, *args, dsts=None):
        """Compare fn exactly with CPU, asserting the device op ``op`` ran.

        With ``dsts``, run one subtest per destination dtype, passing it to ``fn``
        as ``dst``.
        """
        if dsts is not None:
            for dst in dsts:
                with self.subTest(dst=dst):
                    self._assert_conversion_on_device(
                        op, functools.partial(fn, dst=dst), *args
                    )
            return
        with self.assertLogs("spyre.inductor.spyre_kernel", level="DEBUG") as logs:
            self.compare_with_cpu(
                fn, *args, atol=0.0, rtol=0.0, cpu_compile=False, run_eager=False
            )
        self.assertTrue(
            any(f"op_spec: {op}," in m for m in logs.output),
            f"Expected a {op} op_spec, got: {logs.output}",
        )

    def test_float32_to_int_truncates_cpu(self):
        # A cast to an integer truncates, including a negative value with a
        # fraction, which the device op alone floors.
        x = torch.tensor(
            [0.4, 0.6, 1.5, 2.5, -0.4, -0.6, -1.5, -2.9] * 8, dtype=torch.float32
        )
        for dst in (torch.int32, torch.int64):
            with self.subTest(dst=dst):
                self.compare_with_cpu(
                    lambda x, dst=dst: x.to(dst),
                    x,
                    atol=0.0,
                    rtol=0.0,
                    cpu_compile=False,
                    run_eager=False,
                )

    def test_float32_to_int_truncates_views_cpu(self):
        # The trunc reads its source twice, so over a view it must still compile.
        # The stick-aligned slice starts at a whole stick (32 float32 elements).
        x = (((torch.arange(4 * 64) * 7) % 23) - 11.5).reshape(4, 64)
        views = {
            "select": lambda x: x.select(0, 1),
            "transpose": lambda x: x.t(),
            "expand": lambda x: x[:, :1].expand(4, 64),
            "aligned_slice": lambda x: x[:, 32:64],
        }
        for name, view in views.items():
            for dst in (torch.int32, torch.int64):
                with self.subTest(view=name, dst=dst):
                    self.compare_with_cpu(
                        lambda x, view=view, dst=dst: view(x).to(dst),
                        x,
                        atol=0.0,
                        rtol=0.0,
                        cpu_compile=False,
                        run_eager=False,
                    )

    def test_trunc_cpu(self, dtype, values="fractions", op=torch.trunc):
        """torch.trunc, which lowers to floor(|x|) * clip(x, -1, 1), checked exactly.

        TODO: a negative fraction truncates to 0.0, not -0.0, since the device
        multiply makes no negative zero; the comparison cannot tell them apart.
        """
        if values == "fractions":
            # Fractions of both signs, exact in every dtype, DLFloat16 included.
            fractions = [0.25, 0.5, 0.75, 1.5, 2.5, 3.75, 7.5, 100.5, 0.0, 1.0, 3.0]
            x = torch.tensor((fractions + [-v for v in fractions]) * 3)[:64]
        elif values == "special" and dtype == torch.float32:
            # NaN and the infinities pass through, and values at the ends of the
            # float32 range truncate exactly.
            special = [float("nan"), float("inf"), float("-inf"), 8388607.5]
            special += [-8388607.5, 1.0e20, -1.0e20, 1.5e-38, -1.5e-38]
            special += [0.99999994, -0.99999994]
            x = torch.tensor(special * 6)[:64]
        elif values == "special":
            # Values exact in float16, bfloat16 and DLFloat16, so neither the host
            # cast nor storing them on device rounds them first: 0.99609375 is the
            # largest fraction below 1 in both half formats, and the powers of two
            # are small fractions. They stay small enough that the LX planning
            # copies, which add the result to itself, fit.
            special = [float("nan"), 24576.0, -24576.0, 127.5, -127.5, 0.99609375]
            special += [-0.99609375, 2.0**-16, -(2.0**-16), 2.0**-14, -(2.0**-14)]
            x = torch.tensor(special * 6)[:64]
        elif values == "integers":
            x = (torch.arange(64) % 17) - 8
        elif values == "grid":
            x = (((torch.arange(4 * 64) * 7) % 23) - 11.5).reshape(4, 64)
        else:
            raise ValueError(f"unknown trunc value set {values!r}")
        self.compare_with_cpu(op, x.to(dtype), atol=0.0, rtol=0.0)
        if not dtype.is_floating_point:
            # An integer input is already truncated, but the result must still be
            # a new tensor: writing to it must not change the input.
            device_x = x.to(dtype).to(utils_inductor.DEVICE)
            for fn in (op, torch.compile(op, dynamic=False)):
                assert fn(device_x).data_ptr() != device_x.data_ptr()

    def test_gather_staggered_index_amax_cpu(self):
        # A float16 index widened onto a stick converts to int32 through a
        # staggered float32 (hf-adapters' MoE expert indices). Every lane holds
        # the index, so it is read as the max over the stick: a reduction reads
        # the stick pair whole, where a slice would split it.
        T, top_k, stick, experts, rows, cols = 4, 8, 64, 16, 64, 64
        ids = (torch.arange(T * top_k) * 5 % experts).reshape(T, top_k)
        idx_wide = ids[..., None].expand(T, top_k, stick).to(torch.float16)
        weights = torch.arange(experts * rows * cols).reshape(experts, rows, cols)
        weights = (weights % 251).to(torch.bfloat16)

        def fn(idx_wide, weights):
            addr = idx_wide.to(torch.float32).amax(-1, keepdim=True).to(torch.int32)
            return weights[addr[..., 0]].reshape(T * top_k, rows, cols)

        self.compare_with_cpu(
            fn,
            idx_wide.contiguous(),
            weights,
            atol=0.0,
            rtol=0.0,
            # Compiled only, as hf-adapters runs it. TODO: eager indexing converts
            # the int32 index to int64 by a copy into a new tensor, which cannot
            # gather the index's one-element sticks into a dense stick (#4883).
            run_eager=False,
        )

    def test_float32_to_int_saturates(self):
        # Where a cast has no defined result in C (NaN, an infinity, a value
        # outside int32 cast to int32), the CPU returns the minimum integer and
        # the device saturates to the int32 range. A float32 is exact as an
        # integer up to 2**24 and converts exactly within the int32 range.
        values = [
            float("nan"),
            float("inf"),
            float("-inf"),
            2.0**31,
            -3.0e9,
            1.0e20,
            2.0**31 - 128,
            -(2.0**31),
            2.0**24 + 2,
            -7.0,
        ]
        expected = [
            2**31 - 1,
            2**31 - 1,
            -(2**31),
            2**31 - 1,
            -(2**31),
            2**31 - 1,
            2**31 - 128,
            -(2**31),
            2**24 + 2,
            -7,
        ]
        x = torch.tensor(values, dtype=torch.float32)
        cast = torch.compile(lambda x: x.to(torch.int32))
        torch.testing.assert_close(
            cast(x.to(utils_inductor.DEVICE)).cpu(),
            torch.tensor(expected, dtype=torch.int32),
        )

    def test_bool_fp32_src_to_int_cpu(self):
        # A float32-format bool converts through float32 by an identity, so the
        # integer result keeps the standard order and reads back directly.
        def fn(x, y, dst):
            return (x > y).to(dtype=dst)

        x = (torch.arange(64) % 7).to(torch.float32)
        y = (torch.arange(64) % 5).to(torch.float32)
        self._assert_conversion_on_device(
            "fp32toint32", fn, x, y, dsts=(torch.int32, torch.int64)
        )

    def test_bool_fp16_src_to_int_cpu(self):
        # A float16-format bool converts through float32 by DL16TOFP32, so the
        # integer result is staggered; converting it back to float16 restores
        # the order before the readback.
        def fn(x, y, dst):
            return (x > y).to(dtype=dst).to(torch.float32).to(torch.float16)

        x = (torch.arange(128) % 7).to(torch.float16)
        y = (torch.arange(128) % 5).to(torch.float16)
        self._assert_conversion_on_device(
            "fp32toint32", fn, x, y, dsts=(torch.int32, torch.int64)
        )

    def test_bool_fp16_src_to_int_consumed_cpu(self):
        # The DL16TOFP32 result is staggered, and so is the integer cast of it;
        # converting back to float16 restores the order, so the comparison
        # measures the values rather than the readback.
        def fn(x, dst):
            return (x > 2).to(dtype=dst).to(torch.float32).to(torch.float16)

        x = (torch.arange(128) % 7).to(torch.float16)
        self._assert_conversion_on_device(
            "fp32toint32", fn, x, dsts=(torch.int32, torch.int64)
        )

    def test_bool_fp16_src_to_int64_readback_known_xfail(self):
        def fn(x):
            return (x > 2).to(dtype=torch.int64)

        x = (torch.arange(128) % 7).to(torch.float16)
        self.compare_with_cpu(
            fn, x, atol=0.0, rtol=0.0, cpu_compile=False, run_eager=False
        )

    def test_bool_host_to_int_cpu(self):
        # A host bool is float16-format, so its integer result is staggered like
        # a float16 compare's; converting it back to float16 restores the order.
        def fn(x, dst):
            return x.to(dtype=dst).to(torch.float32).to(torch.float16)

        x = (torch.arange(4 * 128) % 3 == 0).reshape(4, 128)
        self._assert_conversion_on_device(
            "fp32toint32", fn, x, dsts=(torch.int32, torch.int64)
        )

    def test_float16_to_int_cpu(self):
        # float16 and bfloat16 convert through float32 by DL16TOFP32, so the
        # integer result is staggered; converting it back restores the order.
        # Quarter steps of both signs check the truncation toward zero.
        for src in (torch.float16, torch.bfloat16):
            with self.subTest(src=src):

                def fn(x, dst):
                    return x.to(dtype=dst).to(torch.float32).to(src)

                x = (((torch.arange(4 * 128) * 7) % 49) * 0.25 - 6.0).reshape(4, 128)
                self._assert_conversion_on_device(
                    "fp32toint32", fn, x.to(src), dsts=(torch.int32, torch.int64)
                )

    def test_float16_to_int_readback(self):
        def fn(x):
            return x.to(dtype=torch.int32)

        x = (((torch.arange(128) * 7) % 49) * 0.25 - 6.0).to(torch.float16)
        self.compare_with_cpu(
            fn, x, atol=0.0, rtol=0.0, cpu_compile=False, run_eager=False
        )

    def test_int_to_float16_cpu(self):
        # An integer converts to float32 by INT32TOFP32, then to the float16
        # format by FP32TODL16, so the result is staggered; converting it back
        # restores the order. Values stay within DLFloat16's exact integers.
        x = ((torch.arange(4 * 128) * 37) % 2049 - 1024).reshape(4, 128)
        for src in (torch.int32, torch.int64):
            for dst in (torch.float16, torch.bfloat16):
                with self.subTest(src=src, dst=dst):

                    def fn(x):
                        return x.to(dst).to(torch.float32).to(src)

                    values = x if dst == torch.float16 else x // 8 * 8
                    self._assert_conversion_on_device("fp32todl16", fn, values.to(src))

    def test_int_to_float16_readback(self):
        def fn(x):
            return x.to(torch.float16)

        x = (torch.arange(128) % 9 - 4).to(torch.int32)
        self.compare_with_cpu(
            fn, x, atol=0.0, rtol=0.0, cpu_compile=False, run_eager=False
        )

    def test_int32_int64_cpu(self):
        # Both are stored as int32 on device, so either cast is an identity.
        x = torch.tensor([0, 1, -1, 7, -7, 2**30, -(2**30), 2**31 - 1] * 8)
        for src, dst in ((torch.int32, torch.int64), (torch.int64, torch.int32)):
            with self.subTest(src=src, dst=dst):
                self._assert_conversion_on_device(
                    "identity",
                    lambda x: x.to(dst),
                    x.to(src),
                )

    def test_int32_int64_shapes_values_cpu(self):
        # The identity cast between the two integer types is a bit copy of the
        # int32 storage, so it must keep every value exact, including those a
        # float32 relabeling of the data would round (2**24 + 1) or flush (small
        # magnitudes), across stick-aligned and unaligned shapes of each rank.
        values = [0, 1, -1, 2, -3, 7, -7, 255, 2**24 - 1, 2**24 + 1, -(2**24 + 1)]
        values += [2**30, -(2**30), 2**31 - 1, -(2**31)]
        for shape in ((256,), (44,), (4, 64), (7, 44), (2, 4, 64)):
            numel = math.prod(shape)
            x = torch.tensor((values * (numel // len(values) + 1))[:numel])
            x = x.reshape(shape)
            for src, dst in ((torch.int32, torch.int64), (torch.int64, torch.int32)):
                with self.subTest(shape=shape, src=src, dst=dst):
                    self._assert_conversion_on_device(
                        "identity",
                        lambda x, dst=dst: x.to(dst),
                        x.to(src),
                    )

    def test_int32_int64_native_op_round_trip_cpu(self):
        # The identity cast feeds the native integer add and multiply, which read
        # their operands as SENUINT32. The result must be exact, including a
        # sum above 2**24 that a float32 relabeling of the data would round.
        base = torch.arange(256) * 37 % 1000 - 500
        other = torch.arange(256) * 11 % 700 - 300
        cases = {
            "add": (torch.add, "addi32toi32", base + 2**24 + 1),
            "mul": (torch.mul, "muli32toi32", base),
        }
        for name, (op, native_op, lhs) in cases.items():
            for src, mid in ((torch.int32, torch.int64), (torch.int64, torch.int32)):
                with self.subTest(op=name, src=src, mid=mid):

                    def fn(x, y, op=op, src=src, mid=mid):
                        return op(x.to(mid), y.to(mid)).to(src)

                    with self.assertLogs(
                        "spyre.inductor.spyre_kernel", level="DEBUG"
                    ) as logs:
                        self.compare_with_cpu(
                            fn,
                            lhs.to(src),
                            other.to(src),
                            atol=0.0,
                            rtol=0.0,
                            cpu_compile=False,
                            run_eager=False,
                        )
                    for expected in ("identity", native_op):
                        self.assertTrue(
                            any(f"op_spec: {expected}," in m for m in logs.output),
                            f"Expected a {expected} op_spec, got: {logs.output}",
                        )

    def test_int32_int64_views_cpu(self):
        # The identity cast reads a view of the source, so it must follow the
        # view's strides and offset without disturbing the integer values.
        views = {
            "select": lambda x: x.select(0, 1),
            "transpose": lambda x: x.t(),
            "expand": lambda x: x[:, :1].expand(4, 64),
            "aligned_slice": lambda x: x[:, 32:64],
            "row_slice": lambda x: x[1:3],
        }
        values = [0, 1, -1, 2, -3, 7, -7, 2**24 + 1, -(2**24 + 1), 2**30, 2**31 - 1]
        x = torch.tensor((values * (4 * 64 // len(values) + 1))[: 4 * 64])
        x = x.reshape(4, 64)
        for name, view in views.items():
            for src, dst in ((torch.int32, torch.int64), (torch.int64, torch.int32)):
                with self.subTest(view=name, src=src, dst=dst):
                    self._assert_conversion_on_device(
                        "identity",
                        lambda x, view=view, dst=dst: view(x).to(dst),
                        x.to(src),
                    )

    def test_int_to_bool_cpu(self):
        # A cast to bool is a test against zero, so every nonzero value maps to
        # True, including those a float32 cannot hold exactly.
        x = torch.tensor([0, 1, -1, 2, -3, 2**24 + 1, -(2**30), 0] * 8)
        for src in (torch.int32, torch.int64):
            with self.subTest(src=src):
                self._assert_conversion_on_device(
                    "notequal", lambda x: x.to(torch.bool), x.to(src)
                )

    def test_float_to_bool_cpu(self):
        # A bool made from a float holds 0 or 1, not the float. logical_and multiplies
        # its operands, so 1e-5 kept as it is would underflow to False, and logical_or
        # takes their maximum, so a negative value would lose to 0.
        values = [1e-5, 0.0, -2.0, float("nan"), float("inf"), -0.0, 1.0] * 10
        fns = {
            "to_float": lambda x, y: x.bool().float(),
            "bool_and": lambda x, y: x.bool() & y.bool(),
            "logical_and": torch.logical_and,
            "logical_or": lambda x, y: torch.logical_or(x, torch.zeros_like(x)),
            "any": lambda x, y: torch.logical_and(x.any(dim=0), y.any(dim=0)),
            "any_full": lambda x, y: torch.logical_and(x[:, :2].any(), y[:, :2].any()),
            "all": lambda x, y: torch.logical_and(x.all(dim=0), y.all(dim=0)),
        }
        for dtype in (torch.float16, torch.float32):
            x = torch.tensor([values, values], dtype=dtype)
            for name, fn in fns.items():
                with self.subTest(dtype=dtype, fn=name):
                    self.compare_with_cpu(
                        fn, x, x.clone(), atol=0.0, rtol=0.0, run_eager=False
                    )

    def test_bool_staggered_ea_src_to_fp16_cpu(self):
        # Both operands upcast in-graph, so the bool carries a DL16_TO_FP32 EA
        # as well as IEEE_FP32; casting back to fp16 must de-stagger it.
        def fn(x, y):
            return (x.to(torch.float32) > y.to(torch.float32)).to(torch.float16)

        x = cached_randn((64,), dtype=torch.float16)
        y = cached_randn((64,), dtype=torch.float16)
        self.compare_with_cpu(fn, x, y, cpu_compile=False, run_eager=False)

    def test_avg_pool2d_base(self, op, x):
        # Spyre stores C as the stick (innermost) dim, so the op must see a
        # physically-NHWC tensor viewed as NCHW.  Pass an NHWC-contiguous input
        # (its layout is preserved by .to("spyre")) and do the NHWC→NCHW permute
        # inside fn so the compiled graph carries it — this lets us use the
        # standard compare_with_cpu harness (cpu fn(x_nhwc) == op(x)).
        #
        # run_eager=False: Spyre has no eager avg_pool2d kernel
        # (aten::avg_pool2d.out is unregistered for the 'spyre' backend), so only
        # the compiled path is valid for this op.
        def fn(t):
            return op(t.permute(0, 3, 1, 2))

        x_nhwc = x.permute(0, 2, 3, 1).contiguous()
        self.compare_with_cpu(fn, x_nhwc, atol=0.1, rtol=0.1, run_eager=False)

    def test_max_pool2d_base(self, op, x):
        # Same NHWC-in / permute-inside-fn setup as test_avg_pool2d_base: a Spyre
        # pool needs C as the stick (innermost) dim, so pass a physically-NHWC
        # tensor and let the compiled graph carry the NHWC->NCHW permute.
        #
        # run_eager=False: Spyre has no eager max_pool2d kernel, so only the
        # compiled path is valid here.
        def fn(t):
            return op(t.permute(0, 3, 1, 2))

        x_nhwc = x.permute(0, 2, 3, 1).contiguous()
        self.compare_with_cpu(fn, x_nhwc, atol=0.1, rtol=0.1, run_eager=False)

    def test_pool2d_geometry_base(self, kind, x, kernel, stride, padding):
        # Same NHWC-in / permute-inside-fn setup as test_max_pool2d_base.
        op = F.max_pool2d if kind == "max" else F.avg_pool2d

        def fn(t):
            return op(
                t.permute(0, 3, 1, 2),
                kernel_size=kernel,
                stride=stride,
                padding=padding,
            )

        x_nhwc = x.permute(0, 2, 3, 1).contiguous()
        # max selects an input value, so it is exact; avg accumulates in fp16.
        tol = 0.0 if kind == "max" else 0.05
        self.compare_with_cpu(fn, x_nhwc, atol=tol, rtol=tol, run_eager=False)

    def test_conv1d_cpu(self, x, weight, bias, padding, stride, groups):
        def fn(x, weight, bias, padding, stride, groups):
            return torch.conv1d(
                x, weight, bias, stride=stride, padding=padding, groups=groups
            )

        # Reference accumulated in fp32, as in test_conv2d_cpu: CPU fp16
        # torch.conv1d is lossy on the 1x6x128_patch16_bias case (fp16 vs fp32
        # max|d| ~= 40), while the device matches fp32 (max|d| ~= 0.08, 0/512
        # over atol). For the small-K cases fp32 and fp16 agree.
        bias_f = bias.float() if bias is not None else None
        ref = torch.conv1d(
            x.float(),
            weight.float(),
            bias_f,
            stride=stride,
            padding=padding,
            groups=groups,
        )

        self.compare_with_cpu(
            fn,
            x,
            weight,
            bias,
            padding,
            stride,
            groups,
            atol=0.5,
            rtol=0.1,
            dlfloat16_reference=ref,
        )

    # The im2col+matmul decomposition runs on the device; any CPU fallback is a
    # regression (#3053, #5134).
    @pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_conv2d_cpu(self, x, weight, bias, padding, stride, groups):
        def fn(x, weight, bias, padding, stride, groups):
            return torch.conv2d(
                x, weight, bias, stride=stride, padding=padding, groups=groups
            )

        # Reference accumulated in fp32. A patch-embed conv (e.g. the
        # 1x6x128_patch16_bias case) contracts over a large K (6*16*16 = 1536);
        # CPU fp16 torch.conv2d accumulates that reduction in fp16 and loses
        # ~150 abs of precision, while Spyre accumulates in higher precision and
        # matches the fp32 result (verified: device vs fp32 max|d| = 0.5, 0/4096
        # over atol). The default fp16 CPU reference would fail the correct
        # device output against CPU's own lossy accumulation. For the small-K
        # cases fp32 and fp16 agree, so the fp32 reference is a no-op there.
        bias_f = bias.float() if bias is not None else None
        ref = torch.conv2d(
            x.float(),
            weight.float(),
            bias_f,
            stride=stride,
            padding=padding,
            groups=groups,
        )

        self.compare_with_cpu(
            fn,
            x,
            weight,
            bias,
            padding,
            stride,
            groups,
            atol=0.5,
            rtol=0.1,
            dlfloat16_reference=ref,
        )

    def test_conv_transpose_base(
        self, x, weight, bias, stride, padding, output_padding, dilation, groups
    ):
        self._run_conv_transpose(
            x, weight, bias, stride, padding, output_padding, dilation, groups
        )

    def _run_conv_transpose(
        self, x, weight, bias, stride, padding, output_padding, dilation, groups
    ):
        # Shared by test_conv_transpose_base and test_conv_transpose_banded_base
        # (the *_base methods are consumed by ParameterizedTestMeta, so one
        # cannot call the other).
        conv = F.conv_transpose1d if x.dim() == 3 else F.conv_transpose2d

        def fn(x, weight, bias):
            return conv(
                x,
                weight,
                bias,
                stride=stride,
                padding=padding,
                output_padding=output_padding,
                groups=groups,
                dilation=dilation,
            )

        # Reference accumulated in fp32, as in test_conv2d_cpu: an overlapping
        # tap sums up to C_in * ceil(k/s)^2 products, which CPU fp16 rounds
        # more coarsely than the device.
        ref = fn(x.float(), weight.float(), bias.float() if bias is not None else None)
        self.compare_with_cpu(fn, x, weight, bias, dlfloat16_reference=ref)

    def test_conv_transpose_banded_base(
        self,
        x,
        weight,
        bias,
        stride,
        padding,
        output_padding,
        dilation,
        groups,
        band_bytes,
    ):
        from torch_spyre._inductor import decompositions

        with mock.patch.object(decompositions, "_CONV_IM2COL_BAND_BYTES", band_bytes):
            self._run_conv_transpose(
                x, weight, bias, stride, padding, output_padding, dilation, groups
            )

    def test_conv2d_direct_base(self, x, weight, bias, stride):
        # Exercises the native conv2d SDSC (lower_convolution), not the
        # im2col+matmul decomposition. Enabled via config.conv2d_direct_lowering
        # so aten.convolution survives decomposition and reaches the lowering.
        #
        # Spyre stores C as the stick (innermost) dim, so the activation must be
        # physically channel-last (NHWC) and the weight must stick on C_out.  We
        # hand the harness channel-last-contiguous tensors (their layout is
        # preserved by .to("spyre")) and permute back to the logical NCHW /
        # [C_out,C_in,kH,kW] layouts inside fn, so the standard compare_with_cpu
        # harness holds (cpu fn(x_nhwc, w_dev, b) == spyre fn(...)).
        #
        # run_eager=False: Spyre has no eager conv2d kernel; only the compiled
        # (direct-lowering) path is valid here.
        x_nhwc = x.permute(0, 2, 3, 1).contiguous()  # [N, H, W, C_in]
        w_dev = weight.permute(1, 2, 3, 0).contiguous()  # [C_in, kH, kW, C_out]

        def fn(xc, wc, b):
            xn = xc.permute(0, 3, 1, 2)  # NHWC -> NCHW
            wn = wc.permute(3, 0, 1, 2)  # [C_in,kH,kW,C_out] -> [C_out,C_in,kH,kW]
            out = torch.conv2d(xn, wn, b, stride=stride, padding=0, groups=1)
            return out.permute(0, 2, 3, 1)  # NCHW -> NHWC

        with mock.patch.object(inductor_config, "conv2d_direct_lowering", True):
            self.compare_with_cpu(
                fn,
                x_nhwc,
                w_dev,
                bias,
                atol=0.5,
                rtol=0.1,
                run_eager=False,
            )

    def test_conv1d_direct_base(self, x, weight, bias, stride):
        x_nwc = x.permute(0, 2, 1).contiguous()  # [N, W, C_in]
        w_dev = weight.permute(1, 2, 0).contiguous()  # [C_in, kW, C_out]

        def fn(xc, wc, b):
            xn = xc.permute(0, 2, 1)  # NWC -> NCW
            wn = wc.permute(2, 0, 1)  # [C_in,kW,C_out] -> [C_out,C_in,kW]
            out = torch.conv1d(xn, wn, b, stride=stride, padding=0, groups=1)
            return out.permute(0, 2, 1)  # NCW -> NWC

        with mock.patch.object(inductor_config, "conv2d_direct_lowering", True):
            self.compare_with_cpu(
                fn,
                x_nwc,
                w_dev,
                bias,
                atol=0.5,
                rtol=0.1,
                run_eager=False,
            )

    def _run_conv3d_via_conv2d(self, x, weight, bias, stride, direct_flag):
        # Shared body for the conv3d-via-conv2d cases. A Conv3D with a unit
        # temporal (depth) kernel is folded to a batched Conv2d by
        # conv2d_via_bmm_decomp (input.dim()==5 branch); the folded 4D conv then
        # rides whichever 2D path fits -- the native conv2d SDSC when
        # direct_flag is on and the case is in the SDSC envelope, else
        # im2col+matmul. direct_flag pins config.conv2d_direct_lowering so a case
        # can target a specific inner path.
        #
        # Same channel-last convention as test_conv2d_direct_base, extended to
        # 5D: Spyre sticks C innermost, so the activation is handed to the
        # harness as channel-last NDHWC and the weight sticks on C_out. fn
        # permutes back to the logical NCDHW / [C_out,C_in,kD,kH,kW] layouts and
        # calls torch.conv3d, so the standard compare_with_cpu harness holds.
        #
        # run_eager=False: Spyre has no eager conv3d kernel; only the compiled
        # (fold + lowering) path is valid here.
        x_ndhwc = x.permute(0, 2, 3, 4, 1).contiguous()  # [N, D, H, W, C_in]
        # [C_out,C_in,kD,kH,kW] -> [C_in,kD,kH,kW,C_out]
        w_dev = weight.permute(1, 2, 3, 4, 0).contiguous()

        def fn(xc, wc, b):
            xn = xc.permute(0, 4, 1, 2, 3)  # NDHWC -> NCDHW
            wn = wc.permute(4, 0, 1, 2, 3)  # [C_in,kD,kH,kW,C_out] -> [C_out,...]
            out = torch.conv3d(xn, wn, b, stride=stride, padding=0, groups=1)
            return out.permute(0, 2, 3, 4, 1)  # NCDHW -> NDHWC

        with mock.patch.object(inductor_config, "conv2d_direct_lowering", direct_flag):
            self.compare_with_cpu(
                fn,
                x_ndhwc,
                w_dev,
                bias,
                atol=0.5,
                rtol=0.1,
                run_eager=False,
            )

    def test_conv3d_via_conv2d_base(self, x, weight, bias, stride):
        # Temporal-1 Conv3D whose folded 2D conv is in the direct SDSC envelope
        # (C_in 64-aligned, kernel <= 3): direct-lowering flag on -> native
        # conv2d SDSC.
        self._run_conv3d_via_conv2d(x, weight, bias, stride, direct_flag=True)

    # The im2col+matmul decomposition runs on the device; any CPU fallback is a
    # regression (#3053, #5134).
    @pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_conv3d_via_conv2d_im2col_base(self, x, weight, bias, stride):
        # Temporal-1 Conv3D whose folded 2D conv is OUTSIDE the direct SDSC
        # envelope (kernel > 3 and/or C_in not 64-aligned, e.g. a ViT/Prithvi
        # patch-embed) so it decomposes to im2col+matmul. The direct-lowering
        # flag is OFF, proving the fold rides the im2col path too (the "allow
        # im2col for Conv3D" policy) rather than requiring the direct path.
        #
        # Unlike the direct base test, inputs are plain row-major NCDHW /
        # [C_out,C_in,kD,kH,kW] -- the natural layout a real model (e.g. Prithvi)
        # hands to conv3d, and the one the im2col path wants. The direct path
        # needs channel-last so C lands on the stick; im2col instead linearizes
        # the channels into the matmul contraction, so it wants the ordinary
        # contiguous layout. Handing im2col a channel-last weight (C_out on the
        # stick as the outermost logical dim) is unrepresentable for the
        # reshape/d2h that flattens it, so it is deliberately not tested here.
        #
        # run_eager=False: Spyre has no eager conv3d kernel; only the compiled
        # (fold + im2col) path is valid here.
        def fn(xc, wc, b):
            return torch.conv3d(xc, wc, b, stride=stride, padding=0, groups=1)

        # Reference accumulated in fp32. A patch-embed conv contracts over a
        # large K (here 6*16*16 = 1536); CPU fp16 torch.conv3d accumulates that
        # reduction in fp16 and loses ~200 abs of precision, while Spyre
        # accumulates in higher precision and matches the fp32 result (verified:
        # device vs fp32 max|d| < 0.7). The default fp16 CPU reference would
        # fail the correct device output against CPU's own lossy accumulation.
        #
        # Hand the fp32 reference to the harness via dlfloat16_reference (NOT
        # cpu_eager_result): it keeps the reference high-precision until the LX
        # wrapper ops have run, then casts once to fp16. In the base harness
        # that is just the single fp16 round; under LX planning it also routes
        # the reference through the same wrap as the device side (e.g.
        # sum(dim=0) for the reduction variant), so rank and value match. A raw
        # cpu_eager_result would skip that wrap and mismatch the summed device
        # output in both shape and precision.
        bias_f = bias.float() if bias is not None else None
        ref = torch.conv3d(
            x.float(), weight.float(), bias_f, stride=stride, padding=0, groups=1
        )

        with mock.patch.object(inductor_config, "conv2d_direct_lowering", False):
            self.compare_with_cpu(
                fn,
                x,
                weight,
                bias,
                atol=0.5,
                rtol=0.1,
                run_eager=False,
                dlfloat16_reference=ref,
            )

    def test_conv3d_via_conv2d_grouped(self):
        # Routing policy for a temporal-1 Conv3D, with direct lowering ON (the
        # realistic config): groups == 1 uses the native conv2d SDSC (direct),
        # but a genuinely grouped (groups != 1) conv CANNOT -- the direct
        # predicate requires groups == 1 -- so it is NOT rejected; it folds
        # through into conv2d_via_bmm_decomp's grouped im2col+matmul branch.
        #
        # This pins conv2d_direct_lowering ON and runs a groups=2 conv3d
        # (C_in=6 -> C_in_per_group=3, C_out=16) to prove the grouped fold-through
        # works end-to-end even when direct lowering is enabled: the grouped conv
        # predicts will_direct=False, folds row-major (the layout im2col wants),
        # and the recursive 4D conv lands in the grouped-matmul branch.
        #
        # Inputs are plain row-major NCDHW: im2col linearizes the channels into
        # the matmul contraction and wants the ordinary contiguous layout (a
        # channel-last weight is unrepresentable for the im2col reshape, see
        # test_conv3d_via_conv2d_im2col_base).
        #
        # run_eager=False: Spyre has no eager conv3d kernel; only the compiled
        # (fold + im2col) path is valid here.
        x = cached_randn((1, 6, 2, 8, 8))
        weight = cached_randn((16, 3, 1, 4, 4))

        def fn(xc, wc, b):
            return torch.conv3d(xc, wc, b, stride=(1, 4, 4), padding=0, groups=2)

        with mock.patch.object(inductor_config, "conv2d_direct_lowering", True):
            self.compare_with_cpu(
                fn,
                x,
                weight,
                None,
                atol=0.5,
                rtol=0.1,
                run_eager=False,
            )

    def test_conv3d_via_conv2d_temporal1_gate(self):
        # Pure-Python guard check (no compile/hardware) of the
        # conv2d_via_bmm_decomp 5D branch. Only the *temporal* geometry gates the
        # fold: a unit temporal kernel (kD==1 with unit depth stride, zero depth
        # pad, unit depth dilation) makes Conv3D a batched Conv2d and folds; a
        # genuinely 3-D conv (kD>1 or non-trivial depth geometry) is out of scope
        # and must raise Unsupported. This gate is independent of
        # config.conv2d_direct_lowering -- the flag only steers the *inner* 2D op
        # (direct SDSC vs im2col+matmul), it no longer gates Conv3D on/off. The
        # rejection fires before any Spyre-device op, so it is checkable on CPU
        # tensors here; the accepted path is exercised end-to-end in
        # test_conv3d_via_conv2d_base.
        from torch_spyre._inductor.decompositions import conv2d_via_bmm_decomp
        from torch_spyre._inductor.errors import Unsupported

        def _call(kD=1, stride_d=1, pad_d=0, dil_d=1, groups=1, N=1, D=2):
            x = torch.zeros(N, 64, D, 8, 8, dtype=torch.float16)
            w = torch.zeros(64, 64 // groups, kD, 3, 3, dtype=torch.float16)
            return conv2d_via_bmm_decomp(
                x,
                w,
                None,
                [stride_d, 1, 1],
                [pad_d, 0, 0],
                [dil_d, 1, 1],
                False,
                [0, 0, 0],
                groups,
            )

        # The temporal gate holds regardless of the direct-lowering flag.
        for flag in (False, True):
            with mock.patch.object(inductor_config, "conv2d_direct_lowering", flag):
                # Non-temporal-1 depth geometry is genuinely 3-D -> rejected.
                with self.assertRaises(Unsupported):
                    _call(kD=2)
                with self.assertRaises(Unsupported):
                    _call(stride_d=2)
                with self.assertRaises(Unsupported):
                    _call(pad_d=1)
                with self.assertRaises(Unsupported):
                    _call(dil_d=2)
                # A temporal-1 fold with BOTH batch N>1 and depth D>1 cannot
                # express the N*D merge as a pure view, so it is rejected up
                # front (not currently supported). N==1 (any D) and D==1 (any N)
                # fold to a single batch range and are accepted (below).
                with self.assertRaises(Unsupported):
                    _call(N=2, D=3)
                # Note: a grouped (groups != 1) temporal-1 conv3d is NO LONGER
                # rejected here -- it folds through into conv2d_via_bmm_decomp's
                # grouped im2col+matmul branch (see the 5D branch comment and the
                # end-to-end test_conv3d_via_conv2d_grouped case), so it is
                # intentionally not asserted to raise.

                # Temporal-1 passes the gate: it must NOT raise Unsupported. It
                # proceeds into the fold, whose device ops have no CPU kernel
                # in this pure-Python test, so a non-Unsupported error there is
                # expected and ignored (the fold runs for real on hardware in the
                # base test).
                try:
                    _call(kD=1)
                except Unsupported as e:  # noqa: F841
                    self.fail(f"temporal-1 conv3d should pass the gate, got: {e}")
                except Exception:
                    pass

    def test_conv2d_direct_support_predicate(self):
        # Pure-Python guard check (no compile/hardware): the direct-lowering
        # support predicate must decline the corners the Spyre conv SDSC / fp16
        # opfunc cannot handle, so those convs stay on the im2col+matmul
        # decomposition. Covered here:
        #  - C_in not a multiple of the fp16 stick width (the direct SDSC
        #    contracts over C_in with no partial-stick handling);
        #  - kernel tap > 3 (the dense C_in*kH*kW contraction overflows the
        #    LX scratchpad budget);
        #  - ragged input width under stride, (W_in - kW) % sW != 0 (the fp16
        #    opfunc tiles the output width and mis-accumulates the dangling
        #    column; a ragged height is untiled and harmless).
        from torch_spyre._inductor.decompositions import _is_direct_conv_supported
        from torch_spyre._C import get_elem_in_stick

        eps = get_elem_in_stick(torch.float16)  # 64 at fp16
        common = dict(
            stride=[1, 1],
            transposed=False,
            output_padding=[0, 0],
            padding=[0, 0],
            dilation=[1, 1],
            groups=1,
        )

        def _supported(c_in, k=3, hw=8, **overrides):
            return _is_direct_conv_supported(
                (1, c_in, hw, hw),
                torch.float16,
                (eps, c_in, k, k),
                **{**common, **overrides},
            )

        # C_in stick alignment.
        self.assertTrue(_supported(eps), f"C_in={eps} should direct-lower")
        self.assertTrue(_supported(2 * eps), f"C_in={2 * eps} should direct-lower")
        self.assertFalse(
            _supported(eps // 2), f"C_in={eps // 2} must fall back (not stick-aligned)"
        )
        self.assertFalse(_supported(3), "C_in=3 must fall back (not stick-aligned)")

        # Kernel > 3 (dense contraction overflows LX).
        self.assertTrue(_supported(eps, k=3), "k=3 should direct-lower")
        self.assertFalse(_supported(eps, k=5), "k=5 must fall back (LX overflow)")

        # Ragged input width under stride: (W_in - kW) % sW != 0.
        self.assertTrue(
            _supported(eps, k=3, hw=9, stride=[2, 2]),  # (9-3)%2==0, clean
            "clean strided width should direct-lower",
        )
        self.assertFalse(
            _supported(eps, k=3, hw=8, stride=[2, 2]),  # (8-3)%2==1, ragged
            "ragged strided width must fall back",
        )

    def test_dwise_conv2d_cpu(
        self, x, weight, bias, padding, stride, groups, dev_layout, dev_stride
    ):
        from torch_spyre._C import SpyreTensorLayout, get_device_dtype

        torch._dynamo.reset()
        torch._inductor.codecache.FxGraphCache.clear()

        device_dtype_fp16 = get_device_dtype(torch.float16)

        x_layout = SpyreTensorLayout(
            dev_layout[0],
            dev_stride[0],
            device_dtype_fp16,
            _valid_elements_from_host(
                list(x.shape), list(x.stride()), dev_layout[0], dev_stride[0]
            ),
        )
        weight_layout = SpyreTensorLayout(
            dev_layout[1],
            dev_stride[1],
            device_dtype_fp16,
            _valid_elements_from_host(
                list(weight.shape), list(weight.stride()), dev_layout[1], dev_stride[1]
            ),
        )

        x_dev = x.to(device_layout=x_layout)
        weight_dev = weight.to(device_layout=weight_layout)
        bias_dev = None if bias is None else bias.to("spyre")

        def fn(x, weight, bias, padding, stride, groups):
            return torch.conv2d(
                x, weight, bias, stride=stride, padding=padding, groups=groups
            )

        cpu_result = fn(x, weight, bias, padding, stride, groups)

        spyre_compiled = torch.compile(fn)(
            x_dev, weight_dev, bias_dev, padding, stride, groups
        ).cpu()
        spyre_eager = fn(x_dev, weight_dev, bias_dev, padding, stride, groups).cpu()
        torch.testing.assert_close(
            spyre_compiled,
            cpu_result,
            equal_nan=True,
            atol=0.5,
            rtol=0.1,
            msg=lambda msg: f"compiled spyre <-> cpu mismatch\n\n{msg}\n",
        )
        torch.testing.assert_close(
            spyre_eager,
            cpu_result,
            equal_nan=True,
            atol=0.5,
            rtol=0.1,
            msg=lambda msg: f"eager mode spyre <-> cpu mismatch\n\n{msg}\n",
        )

    def test_dwise_conv1d_cpu(
        self, x, weight, bias, padding, stride, groups, dev_layout, dev_stride
    ):
        from torch_spyre._C import SpyreTensorLayout, get_device_dtype

        torch._dynamo.reset()
        torch._inductor.codecache.FxGraphCache.clear()

        device_dtype_fp16 = get_device_dtype(torch.float16)

        x_layout = SpyreTensorLayout(
            dev_layout[0],
            dev_stride[0],
            device_dtype_fp16,
            _valid_elements_from_host(
                list(x.shape), list(x.stride()), dev_layout[0], dev_stride[0]
            ),
        )
        weight_layout = SpyreTensorLayout(
            dev_layout[1],
            dev_stride[1],
            device_dtype_fp16,
            _valid_elements_from_host(
                list(weight.shape), list(weight.stride()), dev_layout[1], dev_stride[1]
            ),
        )

        x_dev = x.to(device_layout=x_layout)
        weight_dev = weight.to(device_layout=weight_layout)

        def fn(x, weight, bias, padding, stride, groups):
            return torch.conv1d(
                x, weight, bias, stride=stride, padding=padding, groups=groups
            )

        cpu_result = fn(x, weight, bias, padding, stride, groups)

        spyre_compiled = torch.compile(fn)(
            x_dev, weight_dev, bias, padding, stride, groups
        ).cpu()
        spyre_eager = fn(x_dev, weight_dev, bias, padding, stride, groups).cpu()
        torch.testing.assert_close(
            spyre_compiled,
            cpu_result,
            equal_nan=True,
            atol=0.5,
            rtol=0.1,
            msg=lambda msg: f"compiled spyre <-> cpu mismatch\n\n{msg}\n",
        )
        torch.testing.assert_close(
            spyre_eager,
            cpu_result,
            equal_nan=True,
            atol=0.5,
            rtol=0.1,
            msg=lambda msg: f"eager mode spyre <-> cpu mismatch\n\n{msg}\n",
        )

    @pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_index_copy_cpu(self):
        """Eager torch.index_copy runs on Spyre (no CPU fallback) and matches CPU.

        Compile is off: it is covered by test_indirect_access_scatter.py, and
        these cases need the eager path (index_copy -> index_copy.out) anyway.
        """

        def fn(dst, dim, index, src):
            return torch.index_copy(dst, dim, index, src)

        # Copy along dim 0 of a 2D tensor
        self.compare_with_cpu(
            fn,
            torch.randn(5, 3),
            0,
            torch.tensor([0, 2, 4]),
            torch.randn(3, 3),
            run_compile=False,
            run_eager=True,
        )

        # 3D tensor, copy along dim 0
        self.compare_with_cpu(
            fn,
            torch.randn(4, 3, 2),
            0,
            torch.tensor([0, 2]),
            torch.randn(2, 3, 2),
            run_compile=False,
            run_eager=True,
        )

        # Non-stick dim of a stick-aligned 4D KV cache (negative dim)
        self.compare_with_cpu(
            fn,
            cached_randn((1, 8, 64, 128)),
            -2,
            torch.tensor([3, 7, 9]),
            cached_randn((1, 8, 3, 128), differentiation="src"),
            run_compile=False,
            run_eager=True,
        )

    @pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_index_copy_out_cpu(self):
        """index_copy(..., out=) writes into ``out`` on Spyre and returns it."""

        def fn(dst, index, src):
            out = torch.empty_like(dst)
            res = torch.index_copy(dst, 0, index, src, out=out)
            assert res.data_ptr() == out.data_ptr(), "out= result is not `out`"
            return out

        self.compare_with_cpu(
            fn,
            cached_randn((256, 1024)),
            torch.tensor([1, 10, 100]),
            cached_randn((3, 1024), differentiation="src"),
            run_compile=False,
            run_eager=True,
        )

    @pytest.mark.xfail(
        strict=True,
        raises=InductorError,
        reason="scattering along the stick (last) dimension does not compile (#4404)",
    )
    def test_index_copy_stick_dim_xfail(self):
        """index_copy along the stick (last) dim is unsupported and raises InductorError.

        Once a stick-dim scatter compiles, this xfail will fail (due to strict=True)
        and should be converted to a positive test.
        """

        def fn(dst, dim, index, src):
            return torch.index_copy(dst, dim, index, src)

        dst = torch.randn(4, 128)
        index = torch.tensor([0, 64])
        src = torch.randn(4, 2)
        self.compare_with_cpu(fn, dst, 1, index, src, run_compile=False, run_eager=True)

    def test_index_copy_zero_sized(self):
        """A write into an empty tensor compiles as a no-op (#4929).

        The scatter has zero elements, so it is scheduled as a no-op and needs
        no stick layout for its empty target.
        """

        def fn(dst, index, src):
            out = dst.clone()
            out.index_copy_(1, index, src)
            return out

        self.compare_with_cpu(
            fn,
            torch.zeros(4, 8, 0),
            torch.tensor([1, 4]),
            torch.zeros(4, 2, 0),
            run_eager=False,
        )

    def test_index_put_zero_sized(self):
        """``index_put_`` into an empty tensor compiles as a no-op (#4929)."""

        def fn(dst, index, values):
            out = dst.clone()
            out.index_put_((index,), values, accumulate=False)
            return out

        self.compare_with_cpu(
            fn,
            torch.zeros(4, 0),
            torch.tensor([0, 2]),
            torch.zeros(2, 0),
            run_eager=False,
        )

    def test_index_copy_compiled_cpu(self):
        """torch.compile'd index_copy / index_copy_ / index_copy(out=) match CPU.

        Dropping index_copy.out from fallback_ops compiles the op on Spyre
        via Inductor rather than falling back to CPU, so the compiled path
        is covered here as well as the eager one. compare_with_cpu runs
        compiled, then eager.
        """

        def functional(dst, index, src):
            return torch.index_copy(dst, 2, index, src)

        def inplace(dst, index, src):
            dst = dst.clone()
            dst.index_copy_(2, index, src)
            return dst

        def with_out(dst, index, src):
            out = torch.empty_like(dst)
            torch.index_copy(dst, 2, index, src, out=out)
            return out

        dst = cached_randn((1, 8, 64, 128))
        index = torch.tensor([3, 7, 9])
        src = cached_randn((1, 8, 3, 128), differentiation="src")
        for fn in (functional, inplace, with_out):
            with self.subTest(fn=fn.__name__):
                torch._dynamo.reset()
                self.compare_with_cpu(fn, dst, index, src)

    @pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_index_copy_inplace_prefill(self):
        """Test Tensor.index_copy_ prefill pattern from Ministral-3-14B-Instruct-2512.

        Prefill: writes 14 tokens into KV-cache at positions 0-13.
          cache:  [1, 8, 2048, 128] float16
          dim:    2
          index:  [14] int64 (arange 0-13)
          source: [1, 8, 14, 128] float16
        """

        def index_copy_fn(cache, index, source):
            cache = cache.clone()
            result = cache.index_copy_(2, index, source)
            assert result.data_ptr() == cache.data_ptr(), (
                "index_copy_: return value is not the same tensor as self"
            )
            return result

        cache = cached_randn((1, 8, 2048, 128))
        index = torch.arange(14, dtype=torch.int64)
        source = cached_randn((1, 8, 14, 128), differentiation="prefill")

        self.compare_with_cpu(
            index_copy_fn,
            cache,
            index,
            source,
            run_compile=False,
            run_eager=True,
        )

    @pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_index_copy_inplace_decode(self):
        """Test Tensor.index_copy_ decode pattern from Ministral-3-14B-Instruct-2512.

        Decode: writes 1 token into KV-cache at position 14.
          cache:  [1, 8, 2048, 128] float16
          dim:    2
          index:  [1] int64 (contains 14)
          source: [1, 8, 1, 128] float16
        """

        def index_copy_fn(cache, index, source):
            cache = cache.clone()
            result = cache.index_copy_(2, index, source)
            assert result.data_ptr() == cache.data_ptr(), (
                "index_copy_: return value is not the same tensor as self"
            )
            return result

        cache = cached_randn((1, 8, 2048, 128))
        index = torch.tensor([14], dtype=torch.int64)
        source = cached_randn((1, 8, 1, 128), differentiation="decode")

        self.compare_with_cpu(
            index_copy_fn,
            cache,
            index,
            source,
            run_compile=False,
            run_eager=True,
        )

    @expects_raise
    def test_index_put_bool_mask(self):
        """``out[mask] = values`` with a boolean mask.

        Upstream lowers a mask to a mutating fallback, which Spyre rejects.
        TODO(issue#692): compare against CPU once this lowers on device.
        """

        def fn(x, mask, values):
            out = x.clone()
            out.index_put_((mask,), values, accumulate=False)
            return out

        with pytest.raises(InductorError, match="has no Spyre kernel"):
            _compile_and_run(
                fn,
                [
                    torch.zeros(4, 4, dtype=torch.float32),
                    torch.eye(4, dtype=torch.bool),
                    torch.tensor([1.0, 2.0, 3.0, 4.0]),
                ],
                "spyre",
            )

    @pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_index_put_integer_index(self):
        """``out[index] = values`` with an integer index.

        Compiled, this form lowers to a device scatter, so a host fallback is
        a regression and fails the test. Eager is not run: it has no device
        kernel for this op. Indices are distinct and the tolerance exact.
        """

        def fn(x, index, values):
            out = x.clone()
            out.index_put_((index,), values, accumulate=False)
            return out

        self.compare_with_cpu(
            fn,
            torch.zeros(4, 8, dtype=torch.float32),
            torch.tensor([0, 2]),
            torch.ones(2, 8, dtype=torch.float32),
            run_eager=False,
            atol=0,
            rtol=0,
        )

    @expects_raise
    def test_scatter_reduce_non_sum_modes(self):
        """``scatter_reduce_`` with a reduction other than sum.

        Upstream lowers these modes to a mutating fallback, which Spyre
        rejects.
        TODO(issue#4361): compare against CPU once they lower on device.
        """

        def fn(out, src, index, reduce):
            o = out.clone()
            o.scatter_reduce_(0, index, src, reduce)
            return o

        out = torch.full((128, 256), 2.0, dtype=torch.float16)
        src = torch.full((3, 256), 4.0, dtype=torch.float16)
        index = torch.arange(3).unsqueeze(1).expand(3, 256).contiguous()
        for reduce in ("amax", "amin", "prod", "mean"):
            with self.subTest(reduce=reduce):
                with pytest.raises(InductorError, match="has no Spyre kernel"):
                    _compile_and_run(fn, [out, src, index, reduce], "spyre")

    def _index_reduce_all_modes(self, dst, dim, index, src):
        """Compiled and eager index_reduce_ match CPU for every reduce mode.

        amax/amin are exact and prod/mean combine at most a few fp16 values,
        so 0.01 covers the DL16 rounding of the device result.
        """
        for reduce in ("amax", "amin", "prod", "mean"):
            for include_self in (True, False):

                def fn(d, i, s):
                    return d.clone().index_reduce_(
                        dim, i, s, reduce, include_self=include_self
                    )

                with self.subTest(reduce=reduce, include_self=include_self):
                    torch._dynamo.reset()
                    self.compare_with_cpu(fn, dst, index, src, atol=0.01, rtol=0.01)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_index_reduce_2d_dim0(self):
        """The #4634 repro shape (dim 0 of a 4x8 tensor) with unique indices."""
        dst = (torch.arange(4 * 8, dtype=torch.float32) / 7.0).reshape(4, 8)
        src = (torch.arange(3 * 8, dtype=torch.float32) / 3.0).reshape(3, 8)
        self._index_reduce_all_modes(
            dst.to(torch.float16),
            0,
            torch.tensor([2, 0, 3]),
            src.to(torch.float16),
        )

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_index_reduce_3d_middle_dim(self):
        """A non-leading, non-stick dim; slot 1 is never hit and keeps self."""
        self._index_reduce_all_modes(
            cached_randn((2, 4, 64), abs=True),
            1,
            torch.tensor([3, 0, 2]),
            cached_randn((2, 3, 64), abs=True, differentiation="src"),
        )

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_index_reduce_multi_stick_index(self):
        """K = 70 unique indices span two sticks of the padded index column."""
        self._index_reduce_all_modes(
            cached_randn((140, 64), abs=True) + 0.5,
            0,
            torch.arange(0, 140, 2),
            cached_randn((70, 64), abs=True, differentiation="src") + 0.5,
        )

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_index_reduce_inplace_returns_self(self):
        """Eager index_reduce_ writes into ``self`` and returns that tensor."""
        dst = cached_randn((4, 64)).to("spyre")
        src = cached_randn((3, 64), differentiation="src")
        index = torch.tensor([2, 0, 3])
        expected = dst.cpu().index_reduce_(0, index, src, "amax")
        res = dst.index_reduce_(0, index.to("spyre"), src.to("spyre"), "amax")
        assert res.data_ptr() == dst.data_ptr(), "index_reduce_ did not return self"
        torch.testing.assert_close(dst.cpu(), expected, atol=0.01, rtol=0.01)

    @expects_raise
    def test_index_reduce_stick_dim_raises(self):
        """index_reduce along the stick (last) dim is rejected with Unsupported.

        TODO(#4404): make this a positive test once a stick-dim scatter lowers.
        """
        dst = torch.randn(4, 64, dtype=torch.float16, device="spyre")
        src = torch.randn(4, 3, dtype=torch.float16, device="spyre")
        index = torch.tensor([1, 5, 1], device="spyre")
        with pytest.raises(Exception, match="stick \\(last\\) dim"):
            dst.index_reduce(1, index, src, "amax")

    def test_repeat_cpu(self, op, x, repeats):
        shape = x.repeat(*repeats).shape
        self.compare_with_cpu(lambda a: op(a, repeats, shape), x)

    def test_unfold_cpu(self, dimension, size, step, x):
        """Test unfold operation (view only, no contiguous).

        NOTE: .contiguous() is not tested as it currently fails.
        This test verifies the unfold VIEW operation works correctly.
        """
        self.compare_with_cpu(lambda x: x.unfold(dimension, size, step), x)

    def test_unfold_sliced_reduction(self):
        """A row offset before an overlapping unfold must keep exact reads."""
        x = torch.arange(17, dtype=torch.float16).view(1, 17, 1)
        x = x.expand(8, 17, 6).clone()

        def fn(t):
            return t[:, 1:17].unfold(1, 4, 2).sum(dim=0)

        self.compare_with_cpu(fn, x, atol=0, rtol=0, run_eager=False)

    def test_unfold_window_reduction(self):
        """A whole window per core must pin every larger-stride input axis."""
        x = torch.arange(16, dtype=torch.float16).view(1, 16, 1)
        x = x.expand(4, 16, 6).clone()

        def fn(t):
            return t.unfold(1, 4, 2).sum(dim=-1)

        self.compare_with_cpu(fn, x, atol=0, rtol=0, run_eager=False)

    def test_unfold_step_one_window_reduction(self):
        """A step-one unfold reduces each complete window on one core."""
        rows = torch.arange(10, dtype=torch.float16).view(10, 1)
        cols = torch.arange(6, dtype=torch.float16).view(1, 6)
        x = rows * 8 + cols

        def fn(t):
            return t.unfold(0, 3, 1).sum(dim=-1)

        self.compare_with_cpu(fn, x, atol=0, rtol=0, run_eager=False)

    def test_im2col_cpu(self, x, kernel_size, dilation, padding, stride):
        """F.unfold (aten::im2col) against the CPU reference.

        The op only moves data, so bf16, fp32 and bool are compared exactly.
        fp16 differs by at most one ulp where the device's dlfloat16 rounding
        does: 2**-10 relative, and absolute below the smallest normal (2**-14).
        """

        def fn(a):
            return F.unfold(
                a,
                kernel_size=kernel_size,
                dilation=dilation,
                padding=padding,
                stride=stride,
            )

        one_ulp = (2**-14, 2**-10) if x.dtype == torch.float16 else (0, 0)
        self.compare_with_cpu(fn, x, atol=one_ulp[0], rtol=one_ulp[1])

    def test_im2col_resized_input(self):
        """One compiled F.unfold called with three input sizes.

        After the first size Dynamo makes the shape dynamic. spyre_im2col
        specializes on it, so each size recompiles; without that the pad
        amounts are symbolic and lower_constant_pad_nd rejects them. Compiled
        without dynamic=False on purpose. The odd grid takes the tap path.
        """

        def fn(a):
            return F.unfold(a, kernel_size=2, stride=2)

        compiled = torch.compile(fn)
        for h, w in ((8, 12), (7, 11), (8, 12)):
            x = cached_randn((1, 64, h, w), dtype=torch.bfloat16)
            out = compiled(x.to(utils_inductor.DEVICE)).cpu()
            torch.testing.assert_close(out, fn(x), rtol=0, atol=0)

    def test_im2col_patch_merger(self):
        """Mistral-Small-3.2's Mistral3PatchMerger, end to end.

        tokens (h*w, d) -> grid (1, d, h, w) -> F.unfold k=2 s=2 -> (d*4, L).t()
        -> Linear(d*4 -> d). The unfold's input is a view of a merged dim and its
        output feeds a transpose and a matmul, which is what the op's final
        copy exists for (see spyre_im2col). The even grids are the model's and
        are tiled, the second at a full 4096 patches; the odd one takes the tap
        path.

        Tolerance: the op itself is exact (test_im2col_mistral_bf16); the
        Linear accumulates over K = 4096 in bf16 on both sides. Outputs reach
        |4|, where a bf16 ulp is 2**-5. Against an fp32 result the device
        measured within about one ulp (0.033) and the CPU reference within a
        half (0.015), so 0.1 allows three.
        """
        d = 1024
        weight = cached_randn((d, d * 4), dtype=torch.bfloat16, scale=1 / 64)
        for h, w in ((28, 38), (64, 64), (27, 37)):
            tokens = cached_randn((h * w, d), dtype=torch.bfloat16)

            def fn(t, wt, h=h, w=w):
                grid = t.view(h, w, d).permute(2, 0, 1).unsqueeze(0)
                cols = F.unfold(grid, kernel_size=2, stride=2)
                return F.linear(cols.view(d * 4, -1).t(), wt)

            with self.subTest(grid=(h, w)):
                self.compare_with_cpu(fn, tokens, weight, atol=0.1, rtol=0)

    def test_im2col_path_selection(self):
        """Which of spyre_im2col's two paths a call takes, and that both agree
        with aten on the host.

        Nothing else tells the paths apart: a guard that sent the patch merger
        to the tap path would still return the right values, more slowly.
        """
        from torch_spyre._inductor import decompositions

        tiled = {
            "mistral": ((1, 1024, 28, 38), (2, 2)),
            "channel-last": ((1, 64, 8, 8), (2, 2)),
            "kH != kW": ((1, 64, 8, 16), (2, 4)),
            "16x16 patches": ((1, 3, 32, 48), (16, 16)),
            "one window row": ((1, 64, 2, 8), (2, 2)),
        }
        taps = {
            "window of 3": ((1, 64, 12, 12), (3, 3)),
            "window height of 3": ((1, 64, 12, 8), (3, 2)),
            "one channel": ((1, 1, 8, 8), (2, 2)),
            "one tap per row": ((1, 64, 8, 4), (2, 1)),
            "one tap per column": ((1, 64, 4, 8), (1, 2)),
            "one window column": ((1, 64, 8, 2), (2, 2)),
            "odd grid": ((1, 64, 7, 11), (2, 2)),
        }
        for expect_tiled, cases in ((True, tiled), (False, taps)):
            for name, (shape, kernel) in cases.items():
                x = cached_randn(shape, dtype=torch.float32)
                if name == "channel-last":
                    x = x.contiguous(memory_format=torch.channels_last)
                with (
                    self.subTest(name),
                    mock.patch.object(
                        decompositions,
                        "_im2col_tiled",
                        wraps=decompositions._im2col_tiled,
                    ) as tiled_path,
                ):
                    out = decompositions.spyre_im2col(x, kernel, (1, 1), (0, 0), kernel)
                    self.assertEqual(tiled_path.called, expect_tiled)
                    self.assertTrue(
                        torch.equal(out, F.unfold(x, kernel_size=kernel, stride=kernel))
                    )
        # A slice or an expand of a buffer is not read in place.
        x = cached_randn((2, 64, 8, 12), dtype=torch.float32)
        for name, view in (
            ("offset", x[1:, :, :, 2:10]),
            ("prefix", x[:1, :, :, :8]),
            ("expand", x[:1, :1, :, :8].expand(1, 64, 8, 8)),
        ):
            with (
                self.subTest(name),
                mock.patch.object(decompositions, "_im2col_tiled") as tiled_path,
            ):
                out = decompositions.spyre_im2col(view, (2, 2), (1, 1), (0, 0), (2, 2))
                tiled_path.assert_not_called()
                self.assertTrue(
                    torch.equal(out, F.unfold(view, kernel_size=2, stride=2))
                )

    def test_im2col_sliced_input(self):
        """F.unfold of a slice taken in the same graph: the op reads a view at
        an offset, which the tap path copies first."""
        x = cached_randn((1, 64, 12, 12), dtype=torch.bfloat16)
        self.compare_with_cpu(
            lambda a: F.unfold(a[:, :, 2:10, 4:], kernel_size=2, stride=2),
            x,
            atol=0,
            rtol=0,
        )

    def test_im2col_computed_input(self):
        """F.unfold of a tensor computed in the same graph: the tiled path reads
        another op's output buffer, not a graph input."""
        x = cached_randn((1, 64, 8, 8), dtype=torch.bfloat16)
        self.compare_with_cpu(
            lambda a: F.unfold(torch.relu(a), kernel_size=2, stride=2),
            x,
            atol=0,
            rtol=0,
        )

    def test_im2col_view_cutting_the_stick(self):
        """F.unfold of an in-graph view whose rows cross the input's sticks (W = 6
        is the stick dim; each 12-wide row spans two). Tiled, then the tap path.
        Compiled only; the next test covers eager."""
        x = cached_randn((1, 64, 8, 6), dtype=torch.bfloat16)
        for kernel in ((2, 2), (2, 3)):
            with self.subTest(kernel=kernel):
                self.compare_with_cpu(
                    lambda a, k=kernel: F.unfold(a.view(1, 64, 4, 12), k, stride=k),
                    x,
                    atol=0,
                    rtol=0,
                    run_eager=False,
                )

    @expects_raise
    def test_im2col_eager_view_cutting_the_stick(self):
        """The same view made eagerly cannot be read by a compiled copy yet;
        ``view.permute(0, 2, 3, 1).contiguous()`` raises the same error.

        TODO(#5872): when it can, make this the eager run of the test above.
        """
        x = cached_randn((1, 64, 8, 6), dtype=torch.bfloat16)
        view = x.to(utils_inductor.DEVICE).view(1, 64, 4, 12)
        for kernel in ((2, 2), (2, 3)):
            with (
                self.subTest(kernel=kernel),
                pytest.raises(InductorError, match="Unexpected stick expression"),
            ):
                F.unfold(view, kernel, stride=kernel)

    def test_im2col_columns_into_matmul(self):
        """unfold -> transpose -> matmul with a column count that is not a whole
        number of sticks (C*kH*kW = 48 tiled, 27 on the tap path): the op's
        final copy must leave the consumer's restickify a whole-stick buffer.
        Tolerance: an fp16 dot product over at most 48 terms.
        """
        for (shape, k), cols in ((((1, 3, 16, 16), 4), 48), (((1, 3, 12, 12), 3), 27)):
            x = cached_randn(shape)
            w = cached_randn((cols, 64), scale=1 / 8)
            with self.subTest(columns=cols):
                self.compare_with_cpu(
                    lambda a, b, k=k: F.unfold(a, k, stride=k).transpose(1, 2) @ b,
                    x,
                    w,
                )

    @expects_raise
    def test_im2col_rejects_invalid_arguments(self):
        """spyre_im2col repeats aten.im2col's argument checks, with its errors."""
        x = cached_randn((1, 64, 8, 8)).to(utils_inductor.DEVICE)
        for kwargs, message in (
            ({"kernel_size": 9}, "is too small"),
            ({"kernel_size": 0}, "kernel_size must be positive"),
            ({"kernel_size": 2, "dilation": 0}, "dilation must be positive"),
            ({"kernel_size": 2, "padding": -1}, "padding must be non-negative"),
            ({"kernel_size": 2, "stride": 0}, "stride must be positive"),
        ):
            with self.subTest(**kwargs), pytest.raises(RuntimeError, match=message):
                F.unfold(x, **kwargs)
        with pytest.raises(RuntimeError, match="expected 3D or 4D input"):
            F.unfold(x[0, 0], kernel_size=2)
        with pytest.raises(RuntimeError, match="kernel_size to have 2 elements"):
            torch._C._nn.im2col(x, (2, 2, 2), (1, 1), (0, 0), (1, 1))

    def test_unbind_cpu(self, dim: int, x):
        self.compare_with_cpu(lambda a: torch.unbind(a, dim=dim), x)

    def test_fp8_scaled_mm_cpu(self, a, b, scale_a, scale_b, bias):
        """Test _scaled_mm with FP8 inputs."""

        def spyre_fn(a, b, scale_a, scale_b, bias):
            q_a = torch.ops.spyre.quantize_fp8_with_scale(a, scale_a)
            q_b = torch.ops.spyre.quantize_weight_fp8_with_scale(b, scale_b)
            return torch.ops.aten._scaled_mm(
                q_a,
                q_b,
                scale_a=scale_a,
                scale_b=scale_b,
                bias=bias,
                out_dtype=torch.float16,
            )

        def pytorch_fn(a, b, scale_a, scale_b, bias):
            q_a = (
                (a / scale_a)
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
                .to(torch.float16)
            )
            q_b = (
                (b / scale_b)
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
                .to(torch.float16)
            )
            return (q_a @ q_b) * (scale_a * scale_b) + bias

        compare_with_pytorch(
            spyre_fn, pytorch_fn, a, b, scale_a, scale_b, bias, atol=0.1, rtol=0.1
        )

    def test_fp8_scaled_bmm_cpu(self, a, b, scale_a, scale_b):
        """Test spyre.scaled_bmm (FP8 batched matmul) with 3D and 4D inputs."""

        def spyre_fn(a, b, scale_a, scale_b):
            q_a = torch.ops.spyre.quantize_fp8_with_scale(a, scale_a)
            q_b = torch.ops.spyre.quantize_weight_fp8_with_scale(b, scale_b)
            return torch.ops.spyre.scaled_bmm(
                q_a,
                q_b,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.float16,
            )

        def pytorch_fn(a, b, scale_a, scale_b):
            q_a = (
                (a / scale_a)
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
                .to(torch.float16)
            )
            q_b = (
                (b / scale_b)
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
                .to(torch.float16)
            )
            return (q_a @ q_b) * (scale_a * scale_b)

        compare_with_pytorch(
            spyre_fn, pytorch_fn, a, b, scale_a, scale_b, atol=0.1, rtol=0.1
        )

    @staticmethod
    def _fp8_ref(x, scale):
        """CPU reference for quantize_*_fp8_with_scale, returned in fp16."""
        return (
            (x / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float16)
        )

    def test_fp8_scaled_bmm_kt_view_cpu(self, q, k, scale_a, scale_b):
        """Attention QK^T with a view before qfp8wt: k is transposed, then quantized.

        qfp8wt writes a new [B, H, D, S] buffer, so K (the head dim D) is its
        host dim -2 and also the matmul's reduction dim.
        """

        def spyre_fn(q, k, scale_a, scale_b):
            q_fp8 = torch.ops.spyre.quantize_fp8_with_scale(q, scale_a)
            w = torch.ops.spyre.quantize_weight_fp8_with_scale(
                k.transpose(-1, -2), scale_b
            )
            return torch.ops.spyre.scaled_bmm(
                q_fp8, w, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.float16
            )

        def pytorch_fn(q, k, scale_a, scale_b):
            w = self._fp8_ref(k.transpose(-1, -2), scale_b)
            return (self._fp8_ref(q, scale_a) @ w) * (scale_a * scale_b)

        compare_with_pytorch(
            spyre_fn, pytorch_fn, q, k, scale_a, scale_b, atol=0.1, rtol=0.1
        )

    def test_fp8_scaled_bmm_weight_permute_cpu(self, q, k, scale_a, scale_b):
        """qfp8wt writes the weight as [B, D, H, S]; the matmul reads it permuted.

        K (the head dim D) is host dim 1 of the qfp8wt output, not dim -2, so
        only the matmul's reduction variable identifies it. nonstick_dim_order
        reorders the qfp8wt output layout to put D next to the stick.
        """

        def spyre_fn(q, k, scale_a, scale_b):
            q_fp8 = torch.ops.spyre.quantize_fp8_with_scale(q, scale_a)
            # [B, D, H, S]: K (D) is host dim 1 of the qfp8wt output
            w = torch.ops.spyre.quantize_weight_fp8_with_scale(
                k.permute(0, 3, 1, 2), scale_b
            )
            return torch.ops.spyre.scaled_bmm(
                q_fp8,
                w.permute(0, 2, 1, 3),  # view: [B, H, D, S]
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.float16,
            )

        def pytorch_fn(q, k, scale_a, scale_b):
            w = self._fp8_ref(k.permute(0, 3, 1, 2), scale_b).permute(0, 2, 1, 3)
            return (self._fp8_ref(q, scale_a) @ w) * (scale_a * scale_b)

        compare_with_pytorch(
            spyre_fn, pytorch_fn, q, k, scale_a, scale_b, atol=0.1, rtol=0.1
        )

    @expects_raise
    def test_fp8_scaled_bmm_rejects_reduction_over_stick(self):
        """quantize, then transpose: the matmul's K is the QFP8WT stick dim.

        The matmul needs N on the weight's stick, and a QFP8WT tensor cannot be
        restickified, so layout propagation rejects it instead of computing with
        the wrong pairing. (nonstick_dim_order's own stick check is a second
        guard; test_qfp8wt_k_constraint.py covers its message.)
        TODO: supporting it needs a restickify of the QFP8WT tensor.
        """
        q, k, scale_a, scale_b = SCALED_BMM_QK_TESTS["qk_1x32x128x128"]

        def spyre_fn(q, k, scale_a, scale_b):
            q_fp8 = torch.ops.spyre.quantize_fp8_with_scale(q, scale_a)
            w = torch.ops.spyre.quantize_weight_fp8_with_scale(k, scale_b)
            return torch.ops.spyre.scaled_bmm(
                q_fp8,
                w.transpose(-1, -2),  # [B, H, D, S]: D is w's stick dim
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.float16,
            )

        with pytest.raises(
            Exception, match="batchmatmulfp8: cannot restickify any input layout of y"
        ):
            _compile_and_run(spyre_fn, [q, k, scale_a, scale_b], "spyre")

    @staticmethod
    def _scaled_bmm_on_device_weight(q, w_dev, scale_a, scale_b, permute=None):
        """Compile q quantization + scaled_bmm against an already-quantized weight."""

        def spyre_fn(q, w, scale_a, scale_b):
            q_fp8 = torch.ops.spyre.quantize_fp8_with_scale(q, scale_a)
            if permute is not None:
                w = w.permute(*permute)
            return torch.ops.spyre.scaled_bmm(
                q_fp8, w, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.float16
            )

        return _compile_and_run(spyre_fn, (q, w_dev, scale_a, scale_b), "spyre")

    def test_fp8_scaled_bmm_separate_quantize_cpu(self, q, k, scale_a, scale_b):
        """Standalone qfp8wt (eager), then scaled_bmm in a compiled graph.

        The quantize runs alone, with no matmul to say which dim is K, so its
        layout uses the default (host dim -2 = D next to the stick). The second
        graph's nonstick_dim_order checks that weight, a graph input, against
        the matmul's reduction variable.
        """
        k_t = k.transpose(-1, -2).contiguous()  # [B, H, D, S]
        w_dev = torch.ops.spyre.quantize_weight_fp8_with_scale(
            k_t.to("spyre"), scale_b.to("spyre")
        )
        target = self._scaled_bmm_on_device_weight(q, w_dev, scale_a, scale_b)

        def pytorch_fn(q, k, scale_a, scale_b):
            w = self._fp8_ref(k.transpose(-1, -2), scale_b)
            return (self._fp8_ref(q, scale_a) @ w) * (scale_a * scale_b)

        compare_with_pytorch(
            None,
            pytorch_fn,
            q,
            k,
            scale_a,
            scale_b,
            atol=0.1,
            rtol=0.1,
            target=target,
        )

    @expects_raise
    def test_fp8_scaled_bmm_separate_quantize_rejects_bad_orientation(self):
        """Standalone qfp8wt on [B, D, H, S], then read through a permute.

        The default puts host dim -2 (H) next to the stick, but the matmul's K
        is D. The weight is a graph input in the second graph, so its layout
        cannot be reordered there: rejected instead of computing wrongly.
        TODO: an explicit K argument to quantize_weight_fp8_with_scale would
        let the standalone quantize build the right layout.
        """
        q, k, scale_a, scale_b = SCALED_BMM_QK_TESTS["qk_1x32x128x128"]
        w_dev = torch.ops.spyre.quantize_weight_fp8_with_scale(
            k.permute(0, 3, 1, 2).contiguous().to("spyre"),  # [B, D, H, S]
            scale_b.to("spyre"),
        )
        with pytest.raises(Exception, match="graph input with K"):
            self._scaled_bmm_on_device_weight(
                q, w_dev, scale_a, scale_b, permute=(0, 2, 1, 3)
            )

    def test_fp8_scaled_mm_rejects_cpu(self, mat1_shape, mat2_shape):
        """spyre.scaled_mm rejects non-2D operands at trace time (#5424).

        Its fake used to trace [B, M, K] operands as [B, N], so the failure
        only surfaced later, as a broadcast error in the op using the result.
        """
        a = torch.rand(mat1_shape, dtype=torch.float16)
        b = torch.rand(mat2_shape, dtype=torch.float16)
        scale = torch.tensor(1.0, dtype=torch.float16)

        def spyre_fn(a, b, scale):
            q_a = torch.ops.spyre.quantize_fp8_with_scale(a, scale)
            q_b = torch.ops.spyre.quantize_weight_fp8_with_scale(b, scale)
            return torch.ops.spyre.scaled_mm(q_a, q_b, out_dtype=torch.float16)

        _compile_and_run(spyre_fn, [a, b, scale], "spyre")

    def test_fp8_scaled_bmm_rejects_cpu(self, mat1_shape, mat2_shape):
        """spyre.scaled_bmm rejects any shape outside 3D@2D, 3D@3D and 4D@4D."""
        a = torch.rand(mat1_shape, dtype=torch.float16)
        b = torch.rand(mat2_shape, dtype=torch.float16)
        scale = torch.tensor(1.0, dtype=torch.float16)

        def spyre_fn(a, b, scale):
            q_a = torch.ops.spyre.quantize_fp8_with_scale(a, scale)
            q_b = torch.ops.spyre.quantize_weight_fp8_with_scale(b, scale)
            return torch.ops.spyre.scaled_bmm(
                q_a, q_b, scale_a=scale, scale_b=scale, out_dtype=torch.float16
            )

        _compile_and_run(spyre_fn, [a, b, scale], "spyre")

    def test_fp8_matmul_rejects_fp16_operand_cpu(
        self, op, mat1_shape, mat2_shape, fp16_operand
    ):
        """An FP8 matmul given one fp16 operand rejects it by name (#6203).

        The other operand is quantized in the graph. promote(float16,
        float8_e4m3fn) is float8_e4m3fn, so with default dtype promotion Inductor
        cast the fp16 operand to FP8 before the lowering ran, the lowering's FP8
        operand check never fired, and the caller got an unrelated stick
        incompatibility error from the inserted cast.

        The scaled_bmm cases overlap test_rejections[mat1_fp16 / mat2_fp16] in
        fp8/test_scaled_bmm_semantics.py. They are kept because the path differs:
        here the FP8 operand is quantized in the graph, there it is a graph input
        that is already FP8.
        """
        a = torch.rand(mat1_shape, dtype=torch.float16)
        b = torch.rand(mat2_shape, dtype=torch.float16)
        scale = torch.tensor(1.0, dtype=torch.float16)

        def spyre_fn(a, b, scale):
            if fp16_operand != "mat1":
                a = torch.ops.spyre.quantize_fp8_with_scale(a, scale)
            if fp16_operand != "mat2":
                b = torch.ops.spyre.quantize_weight_fp8_with_scale(b, scale)
            if op == "scaled_mm":
                return torch.ops.spyre.scaled_mm(a, b, out_dtype=torch.float16)
            return torch.ops.spyre.scaled_bmm(
                a, b, scale_a=scale, scale_b=scale, out_dtype=torch.float16
            )

        _compile_and_run(spyre_fn, [a, b, scale], "spyre")

    def test_fp8_scaled_bmm_per_row_scale_cpu(self, mat1_shape, mat2_shape):
        """spyre.bmm_fp8 output rescaled by a per-row [B, M, 1] scale (#5424).

        This is the batched route now that spyre.scaled_mm is 2D only, with a
        batched mat2 and with one mat2 shared across the batch. Every row must
        match the trusted 2D path exactly, batch by batch.

        The inputs sit on the FP8 grid: every row is FP8 codes times a power of two
        and holds 448, so its scale is that power of two and quantization recovers
        the codes. Neighbouring rows differ by a factor of 2, so a scale applied to
        the wrong row fails against the fp32 reference too. That check needs a
        tolerance because 2D scaled_mm itself runs about 0.2% high against fp32 and
        carries rounding noise peaking near 16 per unit of row scale, on outputs of
        rms 850. Both paths share that error, so only the reference check allows it.
        """
        b, m, k = mat1_shape
        rows = torch.arange(b * m)
        shapes = (*mat1_shape, *mat2_shape)
        codes = self._fp8_ref(
            64.0 * cached_randn(mat1_shape, differentiation=("a", *shapes)), 1.0
        )
        codes.view(-1, k)[rows, rows % k] = 448.0
        gain = (2.0 ** (rows % 4)).to(torch.float16).reshape(b, m, 1)
        a = codes * gain
        w = self._fp8_ref(cached_randn(mat2_shape, differentiation=("w", *shapes)), 1.0)

        def rescaled(mm):
            def spyre_fn(a, w):
                scale = torch.ops.spyre.quantscalepertokenfp8(a)
                q_a = torch.ops.spyre.quantize_fp8_with_scale(a, scale)
                q_w = torch.ops.spyre.qfp8wt(w)
                return mm(q_a, q_w, out_dtype=torch.float16) * scale

            return spyre_fn

        actual = _compile_and_run(rescaled(torch.ops.spyre.bmm_fp8), (a, w), "spyre")
        batch_weights = w if w.dim() == 3 else w.expand(b, -1, -1)
        trusted = torch.stack(
            [
                _compile_and_run(
                    rescaled(torch.ops.spyre.scaled_mm),
                    (a[i], batch_weights[i]),
                    "spyre",
                )
                for i in range(b)
            ]
        )
        torch.testing.assert_close(actual, trusted, atol=0, rtol=0)

        # Normalized by row scale, so one absolute tolerance fits every row.
        gain = gain.to(torch.float32)
        reference = a.to(torch.float32) @ w.to(torch.float32)
        torch.testing.assert_close(
            actual.to(torch.float32) / gain, reference / gain, atol=32.0, rtol=0.01
        )

    def test_is_nonzero_cpu(self, *args):
        """Test torch.is_nonzero on Spyre tensors"""
        if len(args) == 1:
            x = args[0]

            def fn(t):
                return torch.is_nonzero(t)

            self.compare_with_cpu(fn, x, cpu_compile=False, run_eager=False)

        elif len(args) == 2:
            x, y = args

            def fn(a, b):
                result = a * b
                return torch.is_nonzero(result)

            self.compare_with_cpu(fn, x, y, cpu_compile=False, run_eager=False)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    @expects_raise
    def test_is_nonzero_error_cases(self):
        """Test that multi-element tensors raise RuntimeError in compiled context."""
        # Multi-element tensor - compiled path
        x_multi = torch.tensor([1.0, 2.0], dtype=torch.float16)

        def fn(t):
            return torch.is_nonzero(t)

        compiled = torch.compile(fn)

        with pytest.raises(
            RuntimeError,
            match="Boolean value of Tensor with more than one value is ambiguous",
        ):
            compiled(x_multi.to("spyre"))

    def test_prod_cpu(self, shape, dtype, dim, keepdim):
        # Entries in {-1, 1}: every product is exact, and its sign depends on every
        # element, so a dropped or repeated element changes the result.
        x = (torch.randint(0, 2, shape) * 2 - 1).to(dtype)

        def fn(a):
            return torch.prod(a, dim=dim, keepdim=keepdim)

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_matmul_bs1_3d_linear(self):
        def fn(x, w):
            return torch.matmul(x, w.T)

        x = cached_xavier((1, 16, 4096))
        w = cached_xavier((6144, 4096))
        self.compare_with_cpu(fn, x, w, atol=0.5, rtol=0.1)

    def test_index_select_reshape_matmul_4033(self):
        """Regression test for issue #4033: fused index_select + reshape + matmul.

        Verifies that the specific kernel pattern (multi-index gather + reshape
        + matmul with NKV=4, NQ=4, D=128, PAGES=2, BLOCK=128) compiles and
        runs correctly. This was the exact configuration that triggered
        the dead arguments bug where gather indices were still passed to kernel
        .run() calls despite being simplified away.
        See: https://github.com/torch-spyre/torch-spyre/issues/4033
        """
        NKV = 4
        NQ = 4
        D = 128
        PAGES = 2
        BLOCK = 128
        H = NKV * NQ

        def fn(query, query_idx, k_pages, page_idx):
            q = query.index_select(0, query_idx).reshape(NKV, NQ, 1, D)
            k = k_pages.index_select(0, page_idx).reshape(NKV, 1, BLOCK, D)
            return torch.matmul(q, k)

        torch.manual_seed(0)
        k_pages = torch.randn(PAGES, BLOCK, NKV, D, dtype=torch.float16).mul_(0.1)
        query = torch.randn(1, H * D, dtype=torch.float16).reshape(1, H, D).contiguous()
        query_idx = torch.zeros(1, dtype=torch.int32)
        page_idx = torch.zeros(1, dtype=torch.int32)

        self.compare_with_cpu(
            fn, query, query_idx, k_pages, page_idx, atol=0.2, rtol=0.2, run_eager=False
        )

    def test_grouped_mm_base(self, mat_a, mat_b, offs, tol=0.005):
        """Base method for parameterized torch._grouped_mm tests.

        offs is a cumsum int32 offsets tensor for the 2D/3D-with-offs variants,
        or None for the 3D×3D no-offs variant.  tol is the atol/rtol; the
        random-normal cases pass a larger value because their outputs reach
        magnitude ~4, where one bf16 ulp is 2**-6 (0.0156).  Routing errors
        change outputs by O(1), so this still rejects them.
        """
        if offs is None:

            def fn(a, b):
                return torch._grouped_mm(a, b)

            self.compare_with_cpu(fn, mat_a, mat_b, atol=tol, rtol=tol, run_eager=False)
        else:

            def fn(a, b, o):
                return torch._grouped_mm(a, b, offs=o)

            self.compare_with_cpu(
                fn, mat_a, mat_b, offs, atol=tol, rtol=tol, run_eager=False
            )

    def test_grouped_mm_different_offs(self):
        """Single compiled callable with changing offsets crossing multiple distributions.

        Compiles fn once and retains the callable across multiple runs without
        resetting the Dynamo/FX cache:
          1. offs_dist1 — uniform distribution [32, 64, 96, 128]
          2. offs_dist2 — highly skewed distribution [65, 96, 112, 128] (expert 0 > 64)
          3. offs_dist3 — empty expert distribution [64, 128, 128, 128]
          4. offs_dist4 — another skewed distribution [10, 20, 30, 128]

        Uses _grouped_mm_distinct_b so wrong-expert assignment is detected.

        Capacity is computed purely from the static input shapes T and E, not from
        the runtime offsets.  For T=128 and E=4, capacity is always 128, so all four
        distributions land in the same compiled graph with zero recompilation.
        A capacity change only occurs when T or E changes (i.e., the input tensor
        shapes change), which triggers standard Dynamo recompilation under
        dynamic=False — the same as any other shape change.
        """
        E, K, N = 4, 32, 16
        T = 128
        mat_b = _grouped_mm_distinct_b(E, K, N)
        mat_a = _grouped_mm_ramp_a(T, K)

        offs_dist1 = torch.tensor([32, 64, 96, 128], dtype=torch.int32)
        offs_dist2 = torch.tensor([65, 96, 112, 128], dtype=torch.int32)
        offs_dist3 = torch.tensor([64, 128, 128, 128], dtype=torch.int32)
        offs_dist4 = torch.tensor([10, 20, 30, 128], dtype=torch.int32)

        def fn(a, b, o):
            return torch._grouped_mm(a, b, offs=o)

        torch._dynamo.reset_code_caches()
        torch._inductor.codecache.FxGraphCache.clear()
        torch._dynamo.utils.counters.clear()
        compiled_fn = torch.compile(fn, backend="inductor", dynamic=False)
        device = torch.device("spyre")

        for offs in (offs_dist1, offs_dist2, offs_dist3, offs_dist4):
            cpu_ref = fn(mat_a, mat_b, offs)
            spyre_out = compiled_fn(
                mat_a.to(device), mat_b.to(device), offs.to(device)
            ).cpu()
            torch.testing.assert_close(spyre_out, cpu_ref, atol=0.005, rtol=0.005)

        # All four distributions share the same T/E/K/N shapes, so capacity is
        # identical across all calls.  Exactly one unique graph should be compiled.
        unique_graphs = torch._dynamo.utils.counters["stats"].get("unique_graphs", 0)
        assert unique_graphs == 1, (
            f"Expected 1 compiled graph for same-shape offs variations, got {unique_graphs}"
        )

    def test_grouped_mm_routing_invariant(self):
        """Verify routing-table invariants using the production custom op directly.

        Calls torch.ops.spyre.compute_grouped_mm_routing_tables and checks:
          1. src_indices[dst_indices[t]] == t for every real token
          2. Every padding slot points to total_tokens (the zero-row index)
          3. dst_indices values are in [0, E * capacity)
          4. src_indices values are in [0, total_tokens]
          5. Expert ownership: dst_indices[t] // capacity is the expert whose
             offs segment contains t

        Uses uneven groups (counts 30/65/0/33), which includes an empty expert
        and a segment of 65 tokens crossing the 64-element block boundary.
        Uses _grouped_mm_distinct_b to catch wrong-expert selection.
        """
        import torch_spyre  # noqa: F401 — registers spyre custom ops

        # uneven: expert 0=30, expert 1=65 (crosses block boundary), 2=empty, 3=33
        T, E, K, N = 128, 4, 64, 32
        counts = torch.tensor([30, 65, 0, 33], dtype=torch.int32)
        offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
        assert int(offs[-1]) == T

        tokens_per_expert = (T + E - 1) // E
        capacity = max(64, min(T, max(64, ((tokens_per_expert + 63) // 64) * 64 * 2)))

        # --- call the production custom op ---
        # It returns one packed int32 tensor [E * capacity + T]:
        # src_indices followed by dst_indices.
        packed = torch.ops.spyre.compute_grouped_mm_routing_tables(offs, T, E, capacity)
        assert packed.dtype == torch.int32
        src = packed[: E * capacity].tolist()
        dst = packed[E * capacity :].tolist()

        assert len(src) == E * capacity, f"src length {len(src)} != {E * capacity}"
        assert len(dst) == T, f"dst length {len(dst)} != {T}"

        # (1) inverse mapping
        for t in range(T):
            assert src[dst[t]] == t, (
                f"src[dst[{t}]]={src[dst[t]]}, expected {t} (dst[{t}]={dst[t]})"
            )

        # (2) padding slots → T
        counts_list = counts.tolist()
        for e in range(E):
            for s in range(counts_list[e], capacity):
                slot = e * capacity + s
                assert src[slot] == T, (
                    f"padding slot {slot} (expert {e} pos {s}) = {src[slot]}, expected dummy index {T}"
                )

        # (3) dst in range
        for t in range(T):
            assert 0 <= dst[t] < E * capacity, (
                f"dst[{t}]={dst[t]} out of [0, {E * capacity})"
            )

        # (4) src in range [0, T]
        for i, v in enumerate(src):
            assert 0 <= v <= T, f"src[{i}]={v} out of [0, {T}]"

        # (5) expert ownership of the tables themselves
        start = 0
        for e in range(E):
            for t in range(start, start + counts_list[e]):
                assert dst[t] // capacity == e, (
                    f"token {t} belongs to expert {e} but dst[{t}]={dst[t]} "
                    f"is in expert slot block {dst[t] // capacity}"
                )
            start += counts_list[e]

        # --- expert-ownership numerical check ---
        mat_a = _grouped_mm_ramp_a(T, K)
        mat_b = _grouped_mm_distinct_b(E, K, N)

        def fn(a, b, o):
            return torch._grouped_mm(a, b, offs=o)

        cpu_ref = fn(mat_a, mat_b, offs)
        offs_list = offs.tolist()
        start = 0
        for e in range(E):
            end = offs_list[e]
            for t in range(start, end):
                expected = float(t + 1) / T * float(e + 1) / E
                actual = float(cpu_ref[t, 0])
                assert abs(actual - expected) < 0.005, (
                    f"expert {e} token {t}: expected {expected:.4f} got {actual:.4f}"
                )
            start = end

        self.compare_with_cpu(
            fn, mat_a, mat_b, offs, atol=0.005, rtol=0.005, run_eager=False
        )

    @expects_raise
    def test_grouped_mm_routing_rejects_invalid_offs(self):
        """The routing op gives clear errors for malformed offs."""
        import torch_spyre  # noqa: F401 — registers spyre custom ops

        op = torch.ops.spyre.compute_grouped_mm_routing_tables
        cases = [
            (torch.tensor([32, 64, 96], dtype=torch.int32), "offs has 3"),
            (torch.tensor([64, 32, 96, 128], dtype=torch.int32), "non-decreasing"),
            (
                torch.tensor([32, 64, 96, 129], dtype=torch.int32),
                "exceeds total_tokens",
            ),
        ]
        for offs, fragment in cases:
            with pytest.raises(ValueError, match=fragment):
                op(offs, 128, 4, 128)

    def test_grouped_mm_fullgraph(self):
        """All three ragged grouped_mm variants compile with fullgraph=True.

        fullgraph=True raises immediately on any graph break, proving that
        the decomposition is traceable end-to-end without data-dependent
        .item() calls on offs.  offs is a graph input, not a constant.
        """
        device = torch.device("spyre")

        def _run(fn, *cpu_args):
            torch._dynamo.reset_code_caches()
            torch._inductor.codecache.FxGraphCache.clear()
            compiled = torch.compile(
                fn, backend="inductor", dynamic=False, fullgraph=True
            )
            dev_args = [
                a.to(device) if isinstance(a, torch.Tensor) else a for a in cpu_args
            ]
            spyre_out = compiled(*dev_args).cpu()
            torch.testing.assert_close(fn(*cpu_args), spyre_out, atol=0.005, rtol=0.005)

        # 2D×3D
        T, E, K, N = 64, 4, 32, 16
        offs_2d3d = torch.tensor([16, 32, 48, 64], dtype=torch.int32)

        def fn_2d3d(a, b, o):
            return torch._grouped_mm(a, b, offs=o)

        _run(
            fn_2d3d,
            _grouped_mm_ramp_a(T, K),
            _grouped_mm_distinct_b(E, K, N),
            offs_2d3d,
        )

        # 3D×2D
        E2, M, K2, T2 = 4, 8, 32, 32
        offs_3d2d = torch.cumsum(
            torch.tensor([8, 8, 8, 8], dtype=torch.int32), dim=0, dtype=torch.int32
        )

        def fn_3d2d(a, b, o):
            return torch._grouped_mm(a, b, offs=o)

        _run(
            fn_3d2d,
            torch.cat(
                [
                    (_grouped_mm_ramp_a(M, K2) / E2).unsqueeze(0) * float(e + 1)
                    for e in range(E2)
                ],
                dim=0,
            ),
            _grouped_mm_ones_b_scaled((K2, T2)),
            offs_3d2d,
        )

        # 2D×2D: use distinct K-block weights so any K-block routing error
        # (swapped expert slices) is detectable (shifts output by >=1/(M*E)).
        M2, K_total, N2, E3 = 8, 64, 16, 4
        offs_2d2d = torch.cumsum(
            torch.tensor([16, 16, 16, 16], dtype=torch.int32), dim=0, dtype=torch.int32
        )

        def fn_2d2d(a, b, o):
            return torch._grouped_mm(a, b, offs=o)

        _run(
            fn_2d2d,
            _grouped_mm_ramp_a(M2, K_total),
            _grouped_mm_distinct_b_2d(E3, K_total, N2),
            offs_2d2d,
        )

    @pytest.mark.filterwarnings("ignore:Backend Spyre does not support int64")
    def test_div_rounding_mode_cpu(self, rounding_mode, x, y):
        """Test torch.div with different rounding modes."""

        def fn(a, b):
            return torch.div(a, b, rounding_mode=rounding_mode)

        if isinstance(y, torch.Tensor):
            y = _bound_divisor(y, numerator=x if isinstance(x, torch.Tensor) else None)

        # floor/trunc division is exact integer arithmetic, so compare exactly.
        # At the default atol=rtol=0.1 an off-by-one quotient is tolerated for
        # every |quotient| >= 9 -- i.e. the default tolerances hide precisely
        # the class of error the quotient-correction step exists to fix.
        self.compare_with_cpu(fn, x, y, atol=0, rtol=0)

    @pytest.mark.filterwarnings("ignore:Backend Spyre does not support int64")
    def test_div_mixed_dtype_cpu(self, op, x, y):
        """Test torch.div, fmod and remainder type promotion across tensor dtypes."""
        if isinstance(y, torch.Tensor):
            y = _bound_divisor(y, numerator=x if isinstance(x, torch.Tensor) else None)
        self.compare_with_cpu(
            op,
            x,
            y,
            **_div_tol_kwargs(op, x, y),
            **_dl16_operand_ref_kwargs(op, x, y),
        )

    @pytest.mark.filterwarnings("ignore:Backend Spyre does not support int64")
    def test_div_scalar_dtypes_cpu(self, op, x, scalar):
        """Test torch.div, fmod and remainder promotion with Python scalars."""
        if isinstance(scalar, (int, float)) and abs(scalar) < FP16_EPS:
            scalar = 1.0
        self.compare_with_cpu(op, x, scalar, **_div_tol_kwargs(op, x, scalar))

    @pytest.mark.filterwarnings("ignore:Backend Spyre does not support int64")
    def test_div_mod_cpu(self, op, x, y):
        """torch.fmod and torch.remainder: x minus a trunc or floor quotient times y.

        fmod takes the sign of x and remainder the sign of y, so the cases mix
        the signs of both operands.
        """
        if isinstance(y, torch.Tensor):
            y = _bound_divisor(y, numerator=x if isinstance(x, torch.Tensor) else None)
        self.compare_with_cpu(op, x, y, **_div_tol_kwargs(op, x, y))

    @pytest.mark.filterwarnings("ignore:Backend Spyre does not support int64")
    def test_div_mod_scalar_dividend_cpu(self, op, scalar, y):
        """op(scalar, y) for a Python scalar dividend and a tensor divisor."""
        y = _bound_divisor(y)
        self.compare_with_cpu(
            lambda t: op(scalar, t), y, **_div_tol_kwargs(op, scalar, y)
        )

    @pytest.mark.filterwarnings("ignore:Backend Spyre does not support int64")
    def test_floor_divide_eager_cpu(self, x, y, fn):
        # Eager-only: `//` / torch.floor_divide must have a spyre eager kernel.
        # Floor division is exact integer arithmetic, so compare exactly.
        self.compare_with_cpu(
            fn, x, y, atol=0, rtol=0, run_compile=False, run_eager=True
        )


_TEST_LARGE_MATMUL_FP32_PROXY_SHAPES = _derive_test_large_matmul_fp32_proxy_shapes(
    TestOps.PARAMS[("test_large_matmul", "test_mm_relaxed")]["param_sets"]
)


class TestFFT(unittest.TestCase):
    """DFT via matmul: the fft/ifft host wrappers run a real interleaved
    ``u @ W`` on device and are checked end-to-end against ``torch.fft``; a few
    host-only cases check the matrix builder and the device-matrix cache in
    ``torch_spyre.ops._fft`` directly.
    """

    def setUp(self):
        super().setUp()
        torch.manual_seed(0xAFFE)

    def test_fft_matches_reference(self):
        # End-to-end vs torch.fft (validates the interleaved DFT matrix), for
        # powers of two and a prime. Bounded against the spectrum peak: fp16
        # cancellation hurts per-element accuracy on near-zero outputs, so the
        # standard FFT-roundoff measure is relative to peak magnitude. Measured
        # on device: ~0.2-0.3% at these sizes, up to ~1.7% for a direct
        # transform at n=32768, and <=0.6% for the four-step path at n=65536; a
        # wrong transform is >100%. The 2e-2 gate keeps margin over the worst.
        for n in (64, 97, 256):
            with self.subTest(n=n):
                x = torch.randn(3, n, dtype=torch.complex64)
                ref = torch.fft.fft(x)
                err = (spyre_fft(x) - ref).abs().max().item()
                self.assertLessEqual(err, 2e-2 * ref.abs().max().item())

    def test_ifft_roundtrip(self):
        x = torch.randn(2, 128, dtype=torch.complex64)
        err = (spyre_ifft(spyre_fft(x)) - x).abs().max().item()
        self.assertLessEqual(err, 2e-2 * x.abs().max().item())

    def test_fft2_matches_reference(self):
        # N-D DFT is separable: fft along each of the last two axes.
        x = torch.randn(32, 48, dtype=torch.complex64)
        ref = torch.fft.fft2(x)
        err = (spyre_fft2(x) - ref).abs().max().item()
        self.assertLessEqual(err, 2e-2 * ref.abs().max().item())

    def test_fftn_matches_reference(self):
        x = torch.randn(8, 16, 32, dtype=torch.complex64)
        ref = torch.fft.fftn(x)
        err = (spyre_fftn(x) - ref).abs().max().item()
        self.assertLessEqual(err, 2e-2 * ref.abs().max().item())

    def test_ifftn_roundtrip(self):
        x = torch.randn(8, 16, 32, dtype=torch.complex64)
        err = (spyre_ifftn(spyre_fftn(x)) - x).abs().max().item()
        self.assertLessEqual(err, 2e-2 * x.abs().max().item())

    def test_fft_large_fourstep(self):
        # Above the direct ceiling (32768) a composite length uses the
        # four-step factorization (two sub-DFTs + twiddle), which also lets a
        # transform too large for one direct matmul complete.
        x = torch.randn(2, 65536, dtype=torch.complex64)
        ref = torch.fft.fft(x)
        err = (spyre_fft(x) - ref).abs().max().item()
        self.assertLessEqual(err, 2e-2 * ref.abs().max().item())

    def test_ifft_large_roundtrip(self):
        x = torch.randn(2, 65536, dtype=torch.complex64)
        err = (spyre_ifft(spyre_fft(x)) - x).abs().max().item()
        self.assertLessEqual(err, 2e-2 * x.abs().max().item())

    def test_fft_large_prime_unsupported(self):
        # A prime above the ceiling cannot be factored for four-step and
        # would need an O(n^2) matrix; it is rejected rather than attempted.
        with self.assertRaisesRegex(NotImplementedError, "prime factor"):
            spyre_fft(torch.randn(65537, dtype=torch.complex64))

    def test_fft_direct_max_env_forces_fourstep(self):
        # TORCH_SPYRE_FFT_DIRECT_MAX lowers the direct/four-step boundary, so a
        # small composite length takes the four-step path and still matches.
        x = torch.randn(3, 128, dtype=torch.complex64)
        ref = torch.fft.fft(x)
        with mock.patch.dict(os.environ, {"TORCH_SPYRE_FFT_DIRECT_MAX": "64"}):
            err = (spyre_fft(x) - ref).abs().max().item()
        self.assertLessEqual(err, 2e-2 * ref.abs().max().item())

    def test_fft_overflow_prescaled(self):
        # The unnormalized DC term reaches n*|x| and an |x| > 65504 input
        # overflows the fp16 cast; the host max-abs prescale keeps both in
        # range, so a large-magnitude signal is finite and still matches.
        x = torch.randn(2, 128, dtype=torch.complex64) * 1e5
        ref = torch.fft.fft(x)
        y = spyre_fft(x)
        self.assertTrue(torch.isfinite(y).all())
        err = (y - ref).abs().max().item()
        self.assertLessEqual(err, 2e-2 * ref.abs().max().item())

    def test_fft_per_row_prescale(self):
        # The prescale is per row, not per tensor: a batch with a large row and
        # a tiny row (here ~1e-5 apart in magnitude) must not cost the tiny row
        # precision. Each row is checked against its own spectrum peak.
        big = torch.randn(256, dtype=torch.complex64)
        small = torch.randn(256, dtype=torch.complex64) * 1e-5
        x = torch.stack([big, small])
        ref = torch.fft.fft(x)
        y = spyre_fft(x)
        for r in range(x.shape[0]):
            peak = ref[r].abs().max().item()
            err = (y[r] - ref[r]).abs().max().item()
            self.assertLessEqual(err, 2e-2 * peak)

    def test_inverse_matrix_unit_magnitude(self):
        # The inverse matrix stays unit-magnitude (1/n applied on the host in
        # fp32, not baked in): baked entries would be ~1/n, subnormal below the
        # fp16 normal minimum (~6.1e-5) for n>16384. A baked matrix would
        # already be far below 1 at these small n, so max|W| ~= 1 shows the
        # 1/n is not in the matrix.
        from torch_spyre.ops import _fft

        for n in (256, 4096):
            w = _fft._build_device_dft_matrix(n, inverse=True, device="cpu")
            self.assertAlmostEqual(w.abs().max().item(), 1.0, places=2)

    def test_w_cache_lru_eviction(self):
        # _W_CACHE is bounded by total bytes: building distinct lengths past the
        # budget evicts the least-recently-used entry and stays within budget.
        from torch_spyre.ops import _fft

        _fft._W_CACHE.clear()
        budget = 8 * 128 * 128 + 8 * 160 * 160  # room for the two largest
        with mock.patch.dict(
            os.environ, {"TORCH_SPYRE_FFT_W_CACHE_BYTES": str(budget)}
        ):
            for n in (64, 96, 128, 160):
                _fft._device_dft_matrix(n, False, "cpu")
            cached = {k[1] for k in _fft._W_CACHE}
            total = sum(_fft._entry_bytes(k) for k in _fft._W_CACHE)
        self.assertLessEqual(total, budget)
        self.assertNotIn(64, cached)  # least-recently-used, evicted
        self.assertIn(160, cached)  # most recent, kept
        _fft._W_CACHE.clear()

    def test_dft_matrix_block_boundary(self):
        # Row-block assembly must be independent of the block size.
        from torch_spyre.ops import _fft

        for inv in (False, True):
            ref = _fft._build_device_dft_matrix(200, inv, "cpu", block=200)
            small = _fft._build_device_dft_matrix(200, inv, "cpu", block=7)
            self.assertTrue(torch.equal(ref, small))


if __name__ == "__main__":
    unittest.main()
