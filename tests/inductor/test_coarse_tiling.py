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

"""Unit tests for the coarse-tiling loop IR infrastructure.

Covers six areas, each in its own class group:
  1. LoopSpec data structure and codegen_kernel serialization (TestLoopSpec*,
     TestIterOpSpecs, TestCodegenOpSpecListRoundtrip)
  2. coarse_tile IR pass: range rewriting, attribute stamping, nested groups,
     and consumer-redirect index rewriting (TestDivideRanges,
     TestUnevenTileArithmetic, TestCoarseTile,
     TestCoarseTileNested, TestRetileLoadIndexFromStrides,
     TestSqueezedRetileDims, TestIndexVarPrefix, TestConsumerOwnDimSymbol,
     TestRetileLoadIndexWithConsumer)
  3. CountedLoopSchedulerNode,
     _tiled_syms_for_sched_node_at_depth, and spyre_fuse_nodes loop fusion
     (TestTiledSymsForSchedNode, TestSpyreFuseNodesLoopFusion)
  4. generate_sdsc and compile_op_spec symbol/affine-stride paths
     (TestGenerateSdscTiledSymbols,
      TestCompileOpSpecTwoTiledSymbols, TestCompileOpSpecSymbolMapping)
  5. generate_bundle MLIR output: loop structure, affine maps, symbol constants
     (TestGenerateBundleMlir, TestFindUnimplemented,
      TestGenerateBundleMlirSnapshot, TestGenerateBundleMlirWithAffineStrides,
      TestGenerateBundleNestedTiling, TestGenerateBundleAffineLoopPath)
  6. Buffer propagation: consumer analysis helpers for tiling propagation
     (TestCoarseTileBufferPropagation)

No Spyre device or backend compiler is required.
"""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import sympy
from sympy import Integer, Mod, Symbol, floor, simplify, sympify  # noqa: F401

import torch
from torch import fx
from torch._inductor import dependencies as inductor_deps
from torch._inductor.graph import GraphLowering
from torch._inductor.utils import IndentedBuffer, sympy_index_symbol
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from torch_spyre._C import DataFormats
from torch_spyre._inductor import loop_queries as loop_queries_module
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor import config
from torch_spyre._inductor.codegen.bundle import generate_bundle
from torch_spyre._inductor.codegen.compute_ops import SymbolKind
from torch_spyre._inductor.codegen.compute_ops import generate_sdsc
from torch_spyre._inductor.codegen.superdsc import (
    SDSCArgs,
    SDSCSpec,
    compile_op_spec,
    parse_op_spec,
)
from torch_spyre._inductor.core_mapping import derive_operation_mapping
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.loop_node import LoopMember
from torch_spyre._inductor.pass_utils import copy_op_metadata
from torch_spyre._inductor.pass_utils import coeff_through_floor
from torch_spyre._inductor.propagate_hints import DimHint
from torch_spyre._inductor.wsr.loop_tiling_common import UNDIVIDED_EXTENTS_ATTR
from torch_spyre._inductor.wsr.coarse_tile import (
    _LOOPS_FREE_SYMS_KEY,
    _REDUCTION_FREE_SYMS_KEY,
    _RetiledBufferInfo,
    _apply_work_div_symbol_remap,
    _consumer_own_dim_symbol,
    _divide_reduction_ranges,
    _divide_ranges,
    _index_var_prefix,
    _loop_var_to_reduction_ranges_pos,
    _patch_consumers,
    _replace_group_op,
    _rescale_index,
    _retile_load_index,
    _should_patch_retiled_load_indexes,
    _squeezed_retile_dims,
    reduction_loop_vars,
)

from torch_spyre._inductor.wsr.loop_tiling_lowering import (
    build_loop_tiling_plan,
    tile_groups,
)
from torch_spyre._inductor.wsr.tile_prediction import (
    _rejection_reason,
    predict_frame,
)
from torch_spyre._inductor.scratchpad import coarse_tiling as coarse_tiling_module
from torch_spyre._inductor.scratchpad.coarse_tiling import (
    _derive_group_idx_offset,
    _derive_hint_id_base,
    apply_tilings,
    derive_tiling_groups,
    tile_spec_to_dim_hints,
    try_resolve_tile_axis_loop_vars,
)
from torch_spyre._inductor.optimizer.graph import ceil_div
from torch_spyre._inductor.optimizer.hardware import SPYRE_V1
from torch_spyre._inductor.optimizer.tiling import (
    CoreDivisionAndTiling,
    TileAxis,
    TileSpec,
)
from torch_spyre._inductor.op_spec import LoopSpec, OpSpec, TensorArg, UnimplementedOp
from torch_spyre._inductor.fusion import spyre_fuse_nodes
from torch_spyre._inductor.scheduler import CountedLoopSchedulerNode
from torch_spyre._inductor.spyre_kernel import (
    _codegen_op_spec_list,
    _iter_op_specs,
)
from torch_spyre._inductor.wsr.tile import (
    compute_tile_offset,
    compute_tile_index,
    compute_tile_stride,
)
from sog_boxes import box
from utils_inductor import (
    assert_layout_equal,
    expects_raise,
    ir_computed_buffer,
    ir_input_loader,
    patch_tiling_helper,
)


_FP16 = DataFormats.SEN169_FP16


def _in_place_of(*parents: object) -> tuple[SimpleNamespace, ...]:
    """Stand-in ``in_place`` edges from ``parents``, for the checks that read
    each edge's parent."""
    return tuple(SimpleNamespace(parent=p) for p in parents)


# ===========================================================================
# Shared helpers
# ===========================================================================

# Eval namespace for LoopSpec/OpSpec round-trip tests.
_EVAL_NS = {
    "LoopSpec": LoopSpec,
    "OpSpec": OpSpec,
    "TensorArg": TensorArg,
    "UnimplementedOp": UnimplementedOp,
    "DataFormats": DataFormats,
    "sympify": sympify,
}


def _make_tensor_arg(arg_index: int = 0, is_input: bool = True) -> TensorArg:
    x = Symbol("x0")
    return TensorArg(
        is_input=is_input,
        arg_index=arg_index,
        device_dtype=DataFormats.SEN169_FP16,
        device_size=[4, 64],
        device_coordinates=[x, Integer(0)],
        allocation=None,
    )


def _make_op_spec(op: str = "add", arg_index: int = 0) -> OpSpec:
    """Full OpSpec with tensor args — used by LoopSpec round-trip tests."""
    x0 = Symbol("x0")
    return OpSpec(
        op=op,
        is_reduction=False,
        iteration_space={x0: (Integer(128), 1)},
        args=[
            _make_tensor_arg(arg_index=arg_index, is_input=True),
            _make_tensor_arg(arg_index=arg_index + 1, is_input=False),
        ],
        op_info={},
    )


def _make_minimal_op_spec(name: str) -> OpSpec:
    """Minimal OpSpec with empty args — used by bundle.mlir tests."""
    return OpSpec(op=name, is_reduction=False, iteration_space={}, args=[], op_info={})


def _roundtrip(specs):
    """Serialize specs to Python source and eval back."""

    def sympy_str(x):
        return "sympify('" + str(x) + "')"

    buf = IndentedBuffer()
    buf.writeline("[")
    with buf.indent():
        _codegen_op_spec_list(specs, buf, sympy_str)
    buf.writeline("]")
    return eval(buf.getvalue(), _EVAL_NS)  # noqa: S307


# ---------------------------------------------------------------------------
# coarse_tile pass helpers
# ---------------------------------------------------------------------------


def _make_pointwise(ranges):
    """Return a fake Pointwise with the given ranges."""
    from torch._inductor.ir import Pointwise

    pw = MagicMock(spec=Pointwise)
    pw.ranges = list(ranges)
    return pw


def _make_reduction(ranges, reduction_ranges):
    """Return a fake Reduction with the given ranges and reduction_ranges."""
    from torch._inductor.ir import Reduction

    red = MagicMock(spec=Reduction)
    red.ranges = list(ranges)
    red.reduction_ranges = list(reduction_ranges)
    return red


def _make_op(data, name="op0"):
    """Return a fake ComputedBuffer wrapping data."""
    from torch._inductor.ir import ComputedBuffer

    op = MagicMock(spec=ComputedBuffer)
    op.data = data
    op.layout = MagicMock()
    op.get_operation_name.return_value = name
    op.get_name.return_value = name
    del op.loop_member
    return op


def _make_hinted_op(data, name="op0", hints=((0, 0),)):
    """Return a fake ComputedBuffer with DimHints for use with coarse_tile().

    ``hints`` is a sequence of ``(hint_id, dim_index)`` pairs, one per tiling
    level.  Each pair produces a DimHint whose ``loop_var`` is the symbol
    ``c{dim_index}``, matching the mock output coords built by this helper
    (``coords[i] = c{i}``).  This convention is valid for mock ops where no
    size-1 dims precede the tiled dimension.
    """
    import sympy
    from torch_spyre._inductor.propagate_hints import DimHint

    op = _make_op(data, name)

    # Build loop_var symbols. coords[i] = cI so _loop_var_to_ranges_pos
    # resolves correctly for mock ops (no size-1 dims in test data).
    n_ranges = len(data.ranges)
    op._test_out_coords = [sympy.Symbol(f"c{i}") for i in range(n_ranges)]

    op.dim_hints = [
        DimHint(
            dim_names=[f"dim{dim_index}"],
            split_count=1,
            loop_var=sympy.Symbol(f"c{dim_index}"),
            is_reduction=False,
            hint_id=hint_id,
        )
        for hint_id, dim_index in hints
    ]
    return op


def _real_pointwise_core(name, ranges, input_layouts, out_layout, *, device, dtype):
    """Build a genuine ComputedBuffer(Pointwise) over real InputBuffers.

    The construction both ``_make_real_pointwise_op`` and ``_ftl_pointwise``
    share, with the parts that genuinely differ between them -- device, dtype and
    every layout -- passed in already built. One ``InputBuffer`` per entry of
    ``input_layouts`` (named ``in{i}_{name}``); the op's ``inner_fn`` sums a load
    from each at the op's own iteration index, so every input's
    ``MemoryDep.index`` reflects that input's own stride and carries Inductor's
    real dep symbols. Inputs and the op are registered on
    ``V.graph.name_to_buffer``, and ``operation_name`` is set directly rather
    than through ``GraphLowering.register_operation``, which would mint its own
    ``op{N}`` name instead of ``name``.

    Requires an active graph handler: ``InputBuffer.make_loader()`` reads
    ``V.graph.sizevars`` lazily, at every later ``get_read_writes()`` as well as
    here.
    """
    from torch._inductor.ir import (
        ComputedBuffer,
        InputBuffer,
        Pointwise,
        StorageBox,
        TensorBox,
    )

    input_boxes = []
    for i, layout in enumerate(input_layouts):
        inp = InputBuffer(name=f"in{i}_{name}", layout=layout)
        V.graph.name_to_buffer[inp.get_name()] = inp
        input_boxes.append(TensorBox(StorageBox(inp)))

    def inner_fn(index):
        loaders = [box.make_loader()(index) for box in input_boxes]
        result = loaders[0]
        for loader in loaders[1:]:
            result = result + loader
        return result

    pw = Pointwise.create(
        device=device,
        dtype=dtype,
        inner_fn=inner_fn,
        ranges=list(ranges),
    )
    buf = ComputedBuffer(
        name=name,
        layout=out_layout,
        data=pw.data.data,  # TensorBox -> StorageBox -> Pointwise
    )
    buf.operation_name = name
    V.graph.name_to_buffer[name] = buf
    return buf


def _make_real_pointwise_op(
    ranges,
    input_shapes_strides,
    name="op0",
    hints=((0, 0),),
):
    """Build a genuine ComputedBuffer(Pointwise) reading real InputBuffers.

    ``input_shapes_strides`` is a list of (shape, stride) pairs, one per
    input; the returned op's inner_fn sums a load from each input at the
    op's own iteration index, so every input's MemoryDep.index reflects
    that input's own (never-divided-by-this-op) stride.  Unlike
    ``_make_op``, ``op.get_read_writes()`` on the returned op produces real
    MemoryDep objects with genuine d0, d1, ... index expressions.

    ``hints`` follows the same (hint_id, dim_index) convention as
    ``_make_hinted_op``.  The caller must have an active graph handler
    (``V.set_graph_handler(...)``) around both this call and any later
    ``op.get_read_writes()`` / ``build_loop_tiling_plan(...)``+
    ``lower_loop_tiling(...)`` call on the returned op -- ``InputBuffer.
    make_loader()`` reads ``V.graph.sizevars`` lazily, not just at
    construction time.  ``lower_loop_tiling`` itself additionally requires the op
    to have a real ``operation_name`` (normally assigned by
    ``GraphLowering.register_operation``) for its internal
    ``_validate_contiguous`` position lookup -- set directly below rather
    than going through the full ``register_operation`` machinery (which
    auto-generates its own ``op{N}``-style name instead of using the name
    we pass in).  Each input ``InputBuffer`` is also registered on
    ``V.graph.name_to_buffer`` for consistency with real IR, though neither
    ``build_loop_tiling_plan`` nor ``lower_loop_tiling`` resolves buffers by name
    (that only happens in the buffer-propagation pass, which these tests
    bypass by calling the plan/apply pair directly instead of the full
    ``coarse_tile()`` entry point -- see
    ``TestCoarseTileTileAdvanceExprs``'s docstring).
    """
    from torch._inductor.ir import FixedLayout
    from torch_spyre._inductor.propagate_hints import DimHint

    cpu = torch.device("cpu")
    buf = _real_pointwise_core(
        name,
        ranges,
        [
            FixedLayout(cpu, torch.float32, shape, stride)
            for shape, stride in input_shapes_strides
        ],
        FixedLayout(cpu, torch.float32, list(ranges), None),
        device=cpu,
        dtype=torch.float32,
    )
    n_ranges = len(ranges)
    buf._test_out_coords = [sympy.Symbol(f"c{i}") for i in range(n_ranges)]
    buf.dim_hints = [
        DimHint(
            dim_names=[f"dim{dim_index}"],
            split_count=1,
            loop_var=sympy.Symbol(f"c{dim_index}"),
            is_reduction=False,
            hint_id=hint_id,
        )
        for hint_id, dim_index in hints
    ]
    return buf


def _make_real_reduction_op(
    ranges,
    reduction_ranges,
    input_shape_stride,
    name="op0",
    hints=((0, 0),),
):
    """Build a genuine ComputedBuffer(Reduction) reading one real InputBuffer.

    Mirrors ``_make_real_pointwise_op`` but for a ``Reduction`` op, so the
    resulting op's ``get_read_writes()`` produces a read ``MemoryDep`` whose
    index depends on BOTH output-dim d{i} symbols and reduction-dim d{i}
    symbols (numbered continuously after the output dims, per Inductor's own
    ``Loops.get_reads()`` convention) -- exercising the
    ``n_output_dims``-offset path in ``build_loop_tiling_plan``/
    ``lower_loop_tiling`` that the two ``Pointwise``-only tests above never touch
    (both have zero reduction dims).

    ``hints`` follows the same (hint_id, dim_index) convention as
    ``_make_hinted_op``, with ``dim_index >= len(ranges)`` denoting a
    reduction dim (position ``dim_index - len(ranges)`` in
    ``reduction_ranges``).

    Unlike the non-reduction ``DimHint``s (matched against
    ``_test_out_coords`` via the patched ``op_out_coords``, so any synthetic
    symbol works), ``build_loop_tiling_plan``'s reduction-dim lookup
    (``_loop_var_to_reduction_ranges_pos``) matches ``dim_hint.loop_var``
    directly against the *real* ``d{i}`` symbols found in the op's own
    ``get_read_writes()`` reduction dep -- it does not go through
    ``op_out_coords`` at all. So reduction ``DimHint``s here MUST use the
    real ``sympy_index_symbol(f"d{{i}}")`` (imported from
    ``torch._inductor.utils``, same import as elsewhere in this file) as
    their ``loop_var``, not a synthetic ``c{{i}}`` placeholder -- a synthetic
    symbol would never match and the reduction dim would silently fail to
    tile (``op_tiled_reduction_dims`` would stay ``[[]]``).

    Like ``_make_real_pointwise_op``, the caller must have an active graph
    handler around both this call and any later ``get_read_writes()`` /
    ``build_loop_tiling_plan(...)``+``lower_loop_tiling(...)`` call on the
    returned op, and this helper likewise registers the input and output
    buffers directly on ``V.graph.name_to_buffer`` (see
    ``_make_real_pointwise_op``'s docstring for why
    ``register_buffer``/``register_operation`` aren't used here, and why
    neither ``build_loop_tiling_plan`` nor ``lower_loop_tiling`` -- unlike the
    full ``coarse_tile()`` -- ever needs to resolve them by name).
    """
    from torch._inductor.ir import (
        ComputedBuffer,
        FixedLayout,
        InputBuffer,
        Reduction,
        StorageBox,
        TensorBox,
    )
    from torch_spyre._inductor.propagate_hints import DimHint

    shape, stride = input_shape_stride
    inp = InputBuffer(
        name=f"in0_{name}",
        layout=FixedLayout(torch.device("cpu"), torch.float32, shape, stride),
    )
    V.graph.name_to_buffer[inp.get_name()] = inp
    input_box = TensorBox(StorageBox(inp))

    def inner_fn(index, reduction_index):
        full_index = list(index) + list(reduction_index)
        return input_box.make_loader()(full_index)

    red = Reduction.create(
        device=torch.device("cpu"),
        dst_dtype=torch.float32,
        src_dtype=torch.float32,
        inner_fn=inner_fn,
        ranges=list(ranges),
        reduction_ranges=list(reduction_ranges),
        reduction_type="sum",
    )
    red_data = red.data.data  # TensorBox -> StorageBox -> Reduction
    buf = ComputedBuffer(
        name=name,
        layout=FixedLayout(torch.device("cpu"), torch.float32, list(ranges), None),
        data=red_data,
    )
    buf.operation_name = name
    V.graph.name_to_buffer[name] = buf
    n_ranges = len(ranges)
    buf._test_out_coords = [sympy.Symbol(f"c{i}") for i in range(n_ranges)]
    buf.dim_hints = [
        DimHint(
            dim_names=[f"dim{dim_index}"],
            split_count=1,
            loop_var=(
                sympy_index_symbol(f"d{dim_index}")
                if dim_index >= n_ranges
                else sympy.Symbol(f"c{dim_index}")
            ),
            is_reduction=(dim_index >= n_ranges),
            hint_id=hint_id,
        )
        for hint_id, dim_index in hints
    ]
    return buf


def _divide_like_the_lowering(op, levels):
    """Divide ``op`` the way the lowering does: the builder says which dim the level
    tiles, and the same functions divide the output range or the reduction range. One
    level only: the plan refuses a nest."""
    (group,) = build_loop_tiling_plan([op], [([op], levels)]).groups
    (planned,) = group.ops
    if planned.tiled is None:
        return
    count = Integer(group.trip_count)
    if planned.tiled.in_reduction:
        remap = _divide_reduction_ranges(op, count, [planned.tiled.position])
    else:
        # build_loop_tiling_plan checked any uneven dim, as the lowering's does.
        remap = _divide_ranges(
            op, count, [planned.tiled.position], allow_uneven=True
        ).symbol_remap
    _apply_work_div_symbol_remap(op, remap)


def _graph(operations):
    """Wrap an ops list as the GraphLowering-like object coarse_tile() expects.

    coarse_tile() only reads ``graph.operations`` and mutates that list in
    place, so a namespace over the same list reproduces the real GraphLowering
    behavior for these unit tests.
    """
    return SimpleNamespace(operations=operations)


# ---------------------------------------------------------------------------
# Scheduler node helpers
# ---------------------------------------------------------------------------


def _make_scheduler():
    """Return a minimal fake Scheduler."""
    sched = MagicMock()
    sched.name_to_fused_node = {}
    sched.removed_ops = set()
    return sched


def _make_ir_op(loop_group_id=None, loop_count=None, name="op"):
    """Return a fake ir.Operation optionally stamped with loop_member.

    loop_count must be a list of trip counts (one per nesting level), matching
    the contract stamped by coarse_tile().  A bare Expr is accepted as a
    convenience shorthand and is wrapped in a 1-element list.
    """
    op = MagicMock()
    op.name = name
    if loop_group_id is not None:
        counts = loop_count if isinstance(loop_count, list) else [loop_count]
        op.loop_member = LoopMember(
            loop_group_id=loop_group_id,
            loop_count=counts,
            loop_tiled_dims=[],
        )
    else:
        del op.loop_member
    return op


def _make_snode(scheduler, ir_op, name="buf0"):
    """Return a fake SchedulerNode wrapping ir_op."""
    from torch._inductor.scheduler import SchedulerNode

    snode = MagicMock(spec=SchedulerNode)
    snode.scheduler = scheduler
    snode.node = ir_op
    snode.get_device.return_value = torch.device("spyre")
    snode.get_name.return_value = name
    snode.get_nodes.return_value = [snode]
    snode.ancestors = OrderedSet()
    snode.min_order = 0
    snode.max_order = 0
    # PT 2.12 added min/max_input_distance to BaseSchedulerNode (set in __init__,
    # so absent from MagicMock(spec=...)); init_group_node reads them when fusing.
    snode.min_input_distance = 0
    snode.max_input_distance = 0
    snode.unmet_dependencies = OrderedSet()
    snode.is_reduction.return_value = False
    snode.group = (None, None)
    snode.read_writes = inductor_deps.ReadWrites(
        reads=OrderedSet(),
        writes=OrderedSet(),
        index_exprs=OrderedSet(),
    )
    snode.outputs_by_name = {}
    return snode


# ---------------------------------------------------------------------------
# SDSC helpers
# ---------------------------------------------------------------------------


def _make_sdsc_spec(
    s: Symbol,
    *,
    iter_range: int = 64,
    device_stride: int = 128,
    start_address: int = 0x1000,
    allocation: dict | None = None,
    num_cores: int = 1,
) -> SDSCSpec:
    """Build a minimal SDSCSpec with one HBM tensor and one iteration-space symbol."""
    if allocation is None:
        allocation = {"hbm": start_address}
    tensor = SDSCArgs(
        layout="A",
        dim_order=[s],
        data_format=_FP16,
        scales={s: 1},
        strides={s: device_stride},
        offsets={s: 0},
        max_dim_sizes={s: -1},
        allocation=allocation,
        start_address=start_address,
        backGap={},
        arg_index=0,
    )
    return SDSCSpec(
        opfunc="add",
        execution_unit="sfp",
        data_format=_FP16,
        num_inputs=1,
        iteration_space={s: iter_range},
        num_cores=num_cores,
        work_slices={s: 1},
        core_id_to_work_slice={s: Integer(0)},
        padding={},
        layouts={
            "A": {
                "dim_order": [s],
                "stick_dim_order": [s],
                "stick_size": [64],
            }
        },
        args=[tensor],
        constants={},
        conv_params={},
        coordinate_masking={},
    )


def _make_tiled_op_spec() -> OpSpec:
    """Minimal OpSpec with tiled_symbols that compile_op_spec can process."""
    c0 = Symbol("c0")
    # compile_op_spec (superdsc.parse_op_spec) renames the sole iteration-
    # space symbol c0 to OUTPUT_DIM_LABELS[0] == "out" for this 1-dim
    # non-matmul op (constants.py); device_tile_advance_expr must be
    # expressed in terms of "out", not "c0" -- see
    # TestCompileOpSpecTwoTiledSymbols._make_3d_op_spec and
    # TestGenerateBundleMlirWithAffineStrides.
    # test_tiled_snapshot_via_device_tile_advance_expr for the same renaming
    # rule with worked examples.
    out = Symbol("out")
    fp16 = _FP16
    # device-element-offset advance per unit step of out, for a device_size=
    # [2, 64] layout with c0/out in the last (stick) position. generate_sdsc's
    # affine-stride filter (_tensor_tiled_by_symbol) requires a nonzero coeff
    # on device_tile_advance_expr to treat a tensor as tiled/advancing at
    # all, so this must be set for these tests' tensors to produce any
    # affine stride.
    tile_advance_expr = 64 * out
    tensor_in = TensorArg(
        is_input=True,
        arg_index=0,
        device_dtype=fp16,
        device_size=[2, 64],
        device_coordinates=[Integer(0), c0],
        allocation={"hbm": 0x1000},
        device_tile_advance_expr=tile_advance_expr,
    )
    tensor_out = TensorArg(
        is_input=False,
        arg_index=1,
        device_dtype=fp16,
        device_size=[2, 64],
        device_coordinates=[Integer(0), c0],
        allocation={"hbm": 0x2000},
        device_tile_advance_expr=tile_advance_expr,
    )
    iteration_space = {c0: (Integer(128), 1)}
    return OpSpec(
        op="abs",
        is_reduction=False,
        iteration_space=iteration_space,
        core_id_to_work_slice=derive_operation_mapping(iteration_space),
        args=[tensor_in, tensor_out],
        op_info={},
        tiled_symbols=[[c0]],
        tiled_symbol_trip_counts={c0: 128},
    )


# ---------------------------------------------------------------------------
# bundle.mlir test helpers
# ---------------------------------------------------------------------------


def _fake_compile_op_spec(
    idx: int,
    op_spec: OpSpec,
    symbols: list,
    symbol_id_offset: int = 0,
):
    """Stub that returns (json, [], [], []) — no real SDSC compilation."""
    return {f"{idx}_{op_spec.op}": {"op": op_spec.op}}, [], [], []


def _read_mlir(output_dir: str) -> str:
    with open(os.path.join(output_dir, "bundle.mlir")) as f:
        return f.read()


def _make_tiled_json(idx: int, sym_id: int) -> dict:
    """Return a minimal SDSC JSON with one HBM tensor whose symbol ID is sym_id."""
    return {
        f"{idx}_add": {
            "numCoresUsed_": 1,
            "dscs_": [
                {
                    "add": {
                        "scheduleTree_": [
                            {
                                "component_": "hbm",
                                "startAddressCoreCorelet_": {
                                    "data_": {"[0, 0, 0]": str(sym_id)}
                                },
                            }
                        ]
                    }
                }
            ],
        }
    }


# ===========================================================================
# 0. LoopMember dataclass
# ===========================================================================


class TestLoopInfo(unittest.TestCase):
    def test_fields(self):
        info = LoopMember(
            loop_group_id=(0,),
            loop_count=[Integer(4)],
            loop_tiled_dims=[[0]],
        )
        self.assertEqual(info.loop_group_id, (0,))
        self.assertEqual(info.loop_count, [Integer(4)])
        self.assertEqual(info.loop_tiled_dims, [[0]])

    def test_nested(self):
        info = LoopMember(
            loop_group_id=(0, 0),
            loop_count=[Integer(4), Integer(2)],
            loop_tiled_dims=[[0], [1]],
        )
        self.assertEqual(info.loop_group_id, (0, 0))
        self.assertEqual(info.loop_count, [Integer(4), Integer(2)])
        self.assertEqual(info.loop_tiled_dims, [[0], [1]])


class TestConfigFlags(unittest.TestCase):
    """Test configuration flags."""

    def test_enable_reduction_tiling_default_and_patch(self):
        """enable_reduction_tiling defaults to True and is patchable."""
        self.assertTrue(config.enable_reduction_tiling)
        with config.patch({"enable_reduction_tiling": False}):
            self.assertFalse(config.enable_reduction_tiling)
        self.assertTrue(config.enable_reduction_tiling)


class TestTileAdvanceExprFromDep(unittest.TestCase):
    """Unit tests for _tile_advance_expr_from_dep's symbolic substitution.

    _tile_advance_expr_from_dep substitutes extent * d{i} for each tiled
    dim's d{i} in dep.index, and 0 for every other free symbol, then
    returns the result as-is -- it is only resolved once a later
    compilation stage substitutes a concrete tile-index value for each
    d{i}.
    """

    def _dep(self, index_expr, ranges):
        return inductor_deps.MemoryDep(
            "t0", index_expr, ranges, size=list(ranges.values())
        )

    def test_extracts_coefficient_for_tiled_dim(self):
        from torch_spyre._inductor.spyre_kernel import _tile_advance_expr_from_dep

        d0 = sympy_index_symbol("d0")
        d1 = sympy_index_symbol("d1")
        dep = self._dep(Integer(4096) * d0 + d1, {d0: 512, d1: 1024})
        expr = _tile_advance_expr_from_dep(dep, {0: Integer(512)})
        self.assertEqual(simplify(expr - Integer(4096) * Integer(512) * d0), 0)

    def test_untiled_dim_contributes_zero(self):
        from torch_spyre._inductor.spyre_kernel import _tile_advance_expr_from_dep

        d0 = sympy_index_symbol("d0")
        d1 = sympy_index_symbol("d1")
        dep = self._dep(Integer(4096) * d0 + d1, {d0: 512, d1: 1024})
        expr = _tile_advance_expr_from_dep(dep, {})
        self.assertEqual(expr, Integer(0))

    def test_broadcast_dim_not_in_index_contributes_zero(self):
        from torch_spyre._inductor.spyre_kernel import _tile_advance_expr_from_dep

        d0 = sympy_index_symbol("d0")
        d1 = sympy_index_symbol("d1")
        # dep does not depend on d1 at all (broadcast along that dim).
        dep = self._dep(Integer(4096) * d0, {d0: 512, d1: 1024})
        expr = _tile_advance_expr_from_dep(dep, {0: Integer(512), 1: Integer(1024)})
        self.assertEqual(simplify(expr - Integer(4096) * Integer(512) * d0), 0)

    def test_sums_multiple_tiled_dims(self):
        from torch_spyre._inductor.spyre_kernel import _tile_advance_expr_from_dep

        d0 = sympy_index_symbol("d0")
        d1 = sympy_index_symbol("d1")
        dep = self._dep(Integer(4096) * d0 + d1, {d0: 512, d1: 1024})
        expr = _tile_advance_expr_from_dep(dep, {0: Integer(512), 1: Integer(1024)})
        expected = Integer(4096) * Integer(512) * d0 + Integer(1) * Integer(1024) * d1
        self.assertEqual(simplify(expr - expected), 0)

    def test_non_polynomial_index_substitutes_exactly(self):
        """A Mod/FloorDiv-wrapped tiled-dim symbol must not crash, and the
        substitution should produce the exact (non-linear) term rather than
        an approximation.

        Reshape-split and gather/indirect-indexing dims can leave a tiled
        dim's d{i} symbol wrapped in Mod/FloorDiv/ModularIndexing.
        _loop_var_to_ranges_pos only checks for a single free symbol, so
        such a dim is still accepted as "tiled" upstream and this function
        must not crash the whole coarse-tiling pass when it sees one.
        Because the implementation substitutes directly into dep.index
        rather than extracting a linear coefficient, it needs no special
        casing for non-affine forms: it produces the exact substituted
        expression.
        """
        from torch_spyre._inductor.spyre_kernel import _tile_advance_expr_from_dep

        d0 = sympy_index_symbol("d0")
        d1 = sympy_index_symbol("d1")
        # d0 only ever appears wrapped in Mod -- non-polynomial in d0.
        dep = self._dep(Integer(4096) * sympy.Mod(d0, 8) + d1, {d0: 512, d1: 1024})
        expr = _tile_advance_expr_from_dep(dep, {0: Integer(512), 1: Integer(1024)})
        expected = Integer(4096) * sympy.Mod(Integer(512) * d0, 8) + Integer(1024) * d1
        self.assertEqual(simplify(expr - expected), 0)

        # FloorDiv (a//b) is likewise non-polynomial in the wrapped symbol.
        dep2 = self._dep(Integer(4096) * (d0 // Integer(8)) + d1, {d0: 512, d1: 1024})
        expr2 = _tile_advance_expr_from_dep(dep2, {0: Integer(512), 1: Integer(1024)})
        expected2 = (
            Integer(4096) * ((Integer(512) * d0) // Integer(8)) + Integer(1024) * d1
        )
        self.assertEqual(simplify(expr2 - expected2), 0)

    def test_transposed_index_keeps_its_own_coefficient_per_dim(self):
        """A dep whose stride is transposed relative to the "usual" d0-major
        layout must keep each dim's own coefficient, not the row-major one.

        Coefficient extraction is per-dependency (this dep's own .index),
        so a transposed dep (here d1's coefficient, 4096, is larger than
        d0's, 1) must produce that exact pairing rather than assuming d0
        always carries the larger stride.
        """
        from torch_spyre._inductor.spyre_kernel import _tile_advance_expr_from_dep

        d0 = sympy_index_symbol("d0")
        d1 = sympy_index_symbol("d1")
        # Transposed: d0's coefficient (1) is smaller than d1's (4096),
        # the opposite of the row-major convention used elsewhere in this
        # test class.
        dep = self._dep(d0 + Integer(4096) * d1, {d0: 512, d1: 1024})
        expr = _tile_advance_expr_from_dep(dep, {0: Integer(512), 1: Integer(1024)})
        expected = Integer(1) * Integer(512) * d0 + Integer(4096) * Integer(1024) * d1
        self.assertEqual(simplify(expr - expected), 0)


class TestRetileLoadIndexFromStrides(unittest.TestCase):
    """Unit tests for converting stale full-buffer load indexes to tile indexes."""

    def test_rewrites_stale_full_stride_to_tile_stride(self):
        # Row-major [8, 4096]: old stride (4096, 1), divided to tile [4, 512].
        c0, c1 = sympy.symbols("c0 c1")
        info = _RetiledBufferInfo(
            old_stride=(Integer(4096), Integer(1)),
            new_stride=(Integer(512), Integer(1)),
            old_size=(Integer(4), Integer(512)),
            new_size=(Integer(4), Integer(512)),
        )
        result = _retile_load_index("buf", 4096 * c0 + c1, info)

        self.assertEqual(simplify(result - (512 * c0 + c1)), 0)

    def test_mixed_loop_variable_terms_raises(self):
        # Index with a product of two loop vars is not decomposable; raises.
        c0, c1, c2 = sympy.symbols("c0 c1 c2")
        index = c0 * c1 + 128 * c0 + c2
        info = _RetiledBufferInfo(
            old_stride=(Integer(128), Integer(1)),
            new_stride=(Integer(64), Integer(1)),
            old_size=(Integer(2), Integer(128)),
            new_size=(Integer(2), Integer(64)),
        )
        from torch_spyre._inductor.errors import Unsupported

        with self.assertRaises(Unsupported):
            _retile_load_index("buf", index, info)

    def test_dim_that_becomes_size1_after_tiling_is_still_rewritten(self):
        # A dim with old_size=2 tiled to new_size=1 must still have its stride
        # coefficient rewritten. compute_tile_index excludes dims where size==1
        # from matching, so passing new_size (1) instead of old_size (2) would
        # cause the stride 2 coefficient to go unmatched — wrong result.
        # This test verifies the fix: _RetiledBufferInfo.size holds old_size.
        c0, c1 = sympy.symbols("c0 c1")
        info = _RetiledBufferInfo(
            old_stride=(Integer(2), Integer(1)),
            new_stride=(Integer(1), Integer(1)),
            old_size=(Integer(2), Integer(2)),
            new_size=(Integer(2), Integer(1)),
        )
        result = _retile_load_index("buf", 2 * c0 + c1, info)

        self.assertEqual(simplify(result - (c0 + c1)), 0)

    def test_distinct_old_strides_are_each_rewritten_correctly(self):
        # Two dims with distinct old strides: compute_tile_index maps each via
        # paired-stride resolution, producing independent correct rewrites.
        c0, c1 = sympy.symbols("c0 c1")
        info = _RetiledBufferInfo(
            old_stride=(Integer(256), Integer(128)),
            new_stride=(Integer(64), Integer(32)),
            old_size=(Integer(2), Integer(4)),
            new_size=(Integer(2), Integer(4)),
        )
        result_c0 = _retile_load_index("buf", 256 * c0, info)
        result_c1 = _retile_load_index("buf", 128 * c1, info)

        self.assertEqual(simplify(result_c0 - 64 * c0), 0)
        self.assertEqual(simplify(result_c1 - 32 * c1), 0)

    def test_index_already_at_new_scale_is_left_unchanged(self):
        # Reproduces test_copy_running_max_4d_H4_Lq4: a [2,32,4096] buffer
        # tiled on two coarse-tile levels (H then Lq) down to old_stride
        # (131072, 4096, 1) -> new_stride (4096, 1024, 1). A same-group
        # consumer resynced to a Pass-1/2/3 replacement object (see
        # _coarse_tile_common's by-name resync) can have its load index
        # already retraced at new_stride scale. Rewriting it again against
        # old_stride would silently collide two dims' coefficients (dim 1's
        # old_stride 4096 equals dim 0's new_stride 4096) instead of raising
        # or leaving it alone.
        d0, d1, d2 = sympy.symbols("d0 d1 d2")
        info = _RetiledBufferInfo(
            old_stride=(Integer(131072), Integer(4096), Integer(1)),
            new_stride=(Integer(4096), Integer(1024), Integer(1)),
            old_size=(Integer(2), Integer(32), Integer(4096)),
            new_size=(Integer(2), Integer(4), Integer(1024)),
        )
        already_fresh_index = 4096 * d0 + 1024 * d1 + d2

        result = _retile_load_index("buf", already_fresh_index, info)

        self.assertEqual(simplify(result - already_fresh_index), 0)

    def test_genuinely_stale_index_at_old_scale_still_rewritten(self):
        # Same buffer/info as test_index_already_at_new_scale_is_left_unchanged,
        # but with a genuinely stale index (coefficients at old_stride scale)
        # -- must still be rewritten to new_stride, not skipped.
        d0, d1, d2 = sympy.symbols("d0 d1 d2")
        info = _RetiledBufferInfo(
            old_stride=(Integer(131072), Integer(4096), Integer(1)),
            new_stride=(Integer(4096), Integer(1024), Integer(1)),
            old_size=(Integer(2), Integer(32), Integer(4096)),
            new_size=(Integer(2), Integer(4), Integer(1024)),
        )
        stale_index = 131072 * d0 + 4096 * d1 + d2

        result = _retile_load_index("buf", stale_index, info)

        self.assertEqual(simplify(result - (4096 * d0 + 1024 * d1 + d2)), 0)

    def test_nested_tile_fresh_index_ignores_final_zero_stride(self):
        """A later squeezed axis contributes no atom to a fresh index.

        The GQA head nest tiles ``[Hkv=8, group=4]`` to ``[4, 1]``.  By the
        time a consumer is retraced, its Hkv coefficient is already the final
        4096 stride and the squeezed group has no index term.  The zero group
        stride must therefore not prevent detection of the fresh index.
        """
        hkv, row, column = sympy.symbols("hkv row column")
        info = _RetiledBufferInfo(
            old_stride=(
                Integer(131072),
                Integer(16384),
                Integer(4096),
                Integer(64),
                Integer(1),
            ),
            new_stride=(
                Integer(0),
                Integer(4096),
                Integer(0),
                Integer(64),
                Integer(1),
            ),
            old_size=(
                Integer(1),
                Integer(8),
                Integer(4),
                Integer(64),
                Integer(64),
            ),
            new_size=(
                Integer(1),
                Integer(4),
                Integer(1),
                Integer(64),
                Integer(64),
            ),
        )
        already_fresh_index = 4096 * hkv + 64 * row + column

        result = _retile_load_index("gqa_scores", already_fresh_index, info)

        self.assertEqual(simplify(result - already_fresh_index), 0)

    def test_tile_to_full_preserves_atom_already_using_full_stride(self):
        """An outside view may already express one axis in the full layout."""
        lq, head, dim = sympy.symbols("lq head dim")
        info = _RetiledBufferInfo(
            old_stride=(
                Integer(0),
                Integer(262144),
                Integer(128),
                Integer(1),
            ),
            new_stride=(
                Integer(33554432),
                Integer(1048576),
                Integer(128),
                Integer(1),
            ),
            old_size=(Integer(1), Integer(4), Integer(2048), Integer(128)),
            new_size=(Integer(1), Integer(32), Integer(8192), Integer(128)),
        )
        index = 128 * lq + 1048576 * head + dim

        result = _retile_load_index(
            "sdpa_output",
            index,
            info,
            preserve_target_stride_atoms=True,
        )

        self.assertEqual(simplify(result - index), 0)

    def test_tile_to_full_retiles_source_stride_that_overlaps_target_stride(self):
        """A source stride wins when its value is also another target stride."""
        outer = sympy.symbols("outer")
        info = _RetiledBufferInfo(
            old_stride=(Integer(64), Integer(16), Integer(1)),
            new_stride=(Integer(256), Integer(64), Integer(1)),
            old_size=(Integer(4), Integer(4), Integer(16)),
            new_size=(Integer(4), Integer(4), Integer(16)),
        )

        result = _retile_load_index(
            "retiled",
            64 * outer,
            info,
            preserve_target_stride_atoms=True,
        )

        self.assertEqual(simplify(result - 256 * outer), 0)

    def test_tile_to_full_retiles_composite_view_step_equal_to_target_stride(self):
        """A source-local view step is not evidence of target addressing."""
        row, column = sympy.symbols("row column")
        info = _RetiledBufferInfo(
            old_stride=(Integer(64), Integer(1)),
            new_stride=(Integer(256), Integer(1)),
            old_size=(Integer(512), Integer(64)),
            new_size=(Integer(512), Integer(256)),
        )

        result = _retile_load_index(
            "retiled",
            256 * row + column,
            info,
            preserve_target_stride_atoms=True,
        )

        self.assertEqual(simplify(result - (1024 * row + column)), 0)


def _make_consumer_with_ranges(ranges):
    """Return a fake ComputedBuffer whose ``.data.ranges`` is ``ranges``.

    Used to drive ``_squeezed_retile_dims``/``_consumer_own_dim_symbol``,
    which only inspect ``consumer.data.ranges`` -- no other ComputedBuffer
    attribute is touched by either function.
    """
    return _make_op(_make_pointwise(ranges))


class TestSqueezedRetileDims(unittest.TestCase):
    """Unit tests for which raw dims need a re-minted symbol on redirect.

    A dim only needs a minted term when it was squeezed out of the old
    tile-local buffer and actually grows in the new full buffer. Positional
    consumer symbols are used only when producer and consumer shapes align.
    """

    def test_squeezed_dim_with_nonunit_consumer_output_included(self):
        # old_size=1 (squeezed out of the read), new_stride != 0 (real in the
        # new buffer), consumer's own dim 0 is non-unit (size 8) -- a real
        # loop var exists for this dim, so it belongs in the result.
        info = _RetiledBufferInfo(
            old_stride=(Integer(0), Integer(1)),
            new_stride=(Integer(256), Integer(1)),
            old_size=(Integer(1), Integer(256)),
            new_size=(Integer(8), Integer(256)),
        )
        consumer = _make_consumer_with_ranges([8, 256])

        self.assertEqual(_squeezed_retile_dims(info, consumer), [0])

    def test_unit_consumer_output_dim_excluded(self):
        # Same squeeze/stride shape as above, but the consumer's own output
        # for dim 0 is ALSO unit-size (e.g. B=1 when only H is tiled) -- no
        # real loop variable exists for this dim anywhere in the trace, so
        # it must be excluded. This is the exact regression this guard
        # fixes: omitting it causes _consumer_own_dim_symbol to mint a
        # symbol that collides with an unrelated, already-present symbol
        # under sympy's automatic term-merging (see _retile_load_index's
        # already_present comment).
        info = _RetiledBufferInfo(
            old_stride=(Integer(0), Integer(1)),
            new_stride=(Integer(256), Integer(1)),
            old_size=(Integer(1), Integer(256)),
            new_size=(Integer(8), Integer(256)),
        )
        consumer = _make_consumer_with_ranges([1, 256])

        self.assertEqual(_squeezed_retile_dims(info, consumer), [])

    def test_nonsqueezed_dim_excluded(self):
        # old_size != 1: this dim was never squeezed out of the read in the
        # first place, so compute_tile_index already rescales its existing
        # coefficient -- no term needs to be added back.
        info = _RetiledBufferInfo(
            old_stride=(Integer(128), Integer(1)),
            new_stride=(Integer(64), Integer(1)),
            old_size=(Integer(2), Integer(256)),
            new_size=(Integer(2), Integer(256)),
        )
        consumer = _make_consumer_with_ranges([2, 256])

        self.assertEqual(_squeezed_retile_dims(info, consumer), [])

    def test_strideless_new_dim_excluded(self):
        # new_stride == 0: the dim stays size-1/strideless in the new buffer
        # too, so it contributes nothing regardless of the consumer's shape.
        info = _RetiledBufferInfo(
            old_stride=(Integer(0), Integer(1)),
            new_stride=(Integer(0), Integer(1)),
            old_size=(Integer(1), Integer(256)),
            new_size=(Integer(8), Integer(256)),
        )
        consumer = _make_consumer_with_ranges([8, 256])

        self.assertEqual(_squeezed_retile_dims(info, consumer), [])

    def test_true_growth_through_rank_changing_consumer_is_rejected(self):
        info = _RetiledBufferInfo(
            old_stride=(Integer(512), Integer(128), Integer(0), Integer(1)),
            new_stride=(Integer(4096), Integer(128), Integer(4096), Integer(1)),
            old_size=(Integer(1), Integer(4), Integer(1), Integer(128)),
            new_size=(Integer(1), Integer(32), Integer(8), Integer(128)),
        )
        consumer = _make_consumer_with_ranges([1, 1, 4096])

        with self.assertRaisesRegex(Unsupported, "rank-changing consumer view"):
            _squeezed_retile_dims(info, consumer)


class TestIndexVarPrefix(unittest.TestCase):
    """Unit tests for inferring the live loop-var naming prefix from an index."""

    def test_infers_d_prefix(self):
        d0, d1 = sympy.symbols("d0 d1")
        self.assertEqual(_index_var_prefix({d0, d1}), "d")

    def test_infers_q_prefix(self):
        q0, q2 = sympy.symbols("q0 q2")
        self.assertEqual(_index_var_prefix({q0, q2}), "q")

    def test_infers_underscore_i_prefix(self):
        i0 = sympy.Symbol("_i0")
        self.assertEqual(_index_var_prefix({i0}), "_i")

    def test_empty_set_falls_back_to_d(self):
        self.assertEqual(_index_var_prefix(set()), "d")

    def test_symbol_with_no_trailing_digits_falls_back_to_d(self):
        # A symbol with no trailing digits at all (e.g. a shape symbol, not
        # a dense loop var) never matches "name[:i] with i < len(name)", so
        # it contributes nothing usable and the function falls back to "d".
        s = sympy.Symbol("s")
        self.assertEqual(_index_var_prefix({s}), "d")


class TestConsumerOwnDimSymbol(unittest.TestCase):
    """Unit tests for mapping a raw output dim to the consumer's own loop var."""

    def test_no_preceding_unit_dim_maps_identity(self):
        # No unit dims at all: dense numbering over non-unit dims is just
        # the identity, so raw dim 1 maps to loop var d1.
        consumer = _make_consumer_with_ranges([8, 256])

        sym = _consumer_own_dim_symbol(consumer, dim=1, prefix="d")

        self.assertEqual(sym, sympy_index_symbol("d1"))

    def test_preceding_unit_dim_shifts_mapping(self):
        # ranges=[1, 8, 256]: dim 0 is unit-size and squeezed out of the
        # dense numbering entirely, so raw dim 1 (the first non-unit dim)
        # maps to loop var d0, not d1.
        consumer = _make_consumer_with_ranges([1, 8, 256])

        sym = _consumer_own_dim_symbol(consumer, dim=1, prefix="d")

        self.assertEqual(sym, sympy_index_symbol("d0"))

    def test_uses_given_prefix(self):
        consumer = _make_consumer_with_ranges([8, 256])

        sym = _consumer_own_dim_symbol(consumer, dim=0, prefix="q")

        self.assertEqual(sym, sympy_index_symbol("q0"))


class TestRetileLoadIndexWithConsumer(unittest.TestCase):
    """End-to-end unit tests for _retile_load_index's consumer-aware path.

    Covers the two real bugs fixed in this area: a foreign loop-var prefix
    surviving into the rewritten index (bug 1), and a minted symbol
    colliding with an unrelated symbol already present in the index when
    the consumer's own output dim is unit-size (bug 2).
    """

    def test_squeezed_dim_added_back_with_matching_prefix(self):
        # old_size[0]==1: dim 0 was squeezed out of the incoming index
        # entirely (no c0 term at all). The consumer's own dim 0 is
        # non-unit (size 4), so a term must be added back, using whatever
        # prefix is already live in the index (here "q", not the default
        # "d") -- this is bug 1's fix.
        info = _RetiledBufferInfo(
            old_stride=(Integer(0), Integer(1)),
            new_stride=(Integer(256), Integer(1)),
            old_size=(Integer(1), Integer(256)),
            new_size=(Integer(4), Integer(256)),
        )
        q1 = sympy.Symbol("q1")
        consumer = _make_consumer_with_ranges([4, 256])

        result = _retile_load_index("buf", q1, info, consumer)

        self.assertEqual(simplify(result - (256 * sympy_index_symbol("q0") + q1)), 0)

    def test_squeezed_dim_not_added_for_a_consumer_with_loop_info(self):
        # The squeeze shape of the test above, but the consumer sits in a loop
        # nest of its own, which already supplies a term for every real dim.
        info = _RetiledBufferInfo(
            old_stride=(Integer(0), Integer(1)),
            new_stride=(Integer(256), Integer(1)),
            old_size=(Integer(1), Integer(256)),
            new_size=(Integer(4), Integer(256)),
        )
        q1 = sympy.Symbol("q1")
        consumer = _make_consumer_with_ranges([4, 256])
        consumer.loop_member = LoopMember(
            loop_group_id=(0,),
            loop_count=[2],
            loop_tiled_dims=[[]],
            loop_tiled_reduction_dims=[[]],
        )

        result = _retile_load_index("buf", q1, info, consumer)

        self.assertEqual(result, q1)

    def test_unit_consumer_dim_adds_no_term_and_does_not_collide(self):
        # Same squeeze shape as above, but the consumer's own dim 0 is ALSO
        # unit-size (e.g. B=1 when only H is tiled) -- no real loop variable
        # exists for it, so no term must be added. Before the fix, this
        # minted a d0 that collided with the unrelated, already-present d0
        # below (coefficient 16384) via sympy's automatic term-merging,
        # silently corrupting it to 16384*d0 + 256*d0 instead of raising or
        # leaving 16384*d0 alone -- this is bug 2's exact regression.
        info = _RetiledBufferInfo(
            old_stride=(Integer(0), Integer(256), Integer(1)),
            new_stride=(Integer(2048), Integer(256), Integer(1)),
            old_size=(Integer(1), Integer(8), Integer(256)),
            new_size=(Integer(8), Integer(8), Integer(256)),
        )
        d0 = sympy_index_symbol("d0")
        consumer = _make_consumer_with_ranges([1, 8, 256])

        result = _retile_load_index("buf", 16384 * d0, info, consumer)

        self.assertEqual(simplify(result - 16384 * d0), 0)

    def test_no_consumer_leaves_squeezed_dim_unaugmented(self):
        # consumer=None (the _RetileLoadIndexHandler / full->tile direction)
        # skips the whole squeezed-dim augmentation path unconditionally --
        # confirms the default argument's behavior matches every existing
        # call site that never passes consumer at all.
        info = _RetiledBufferInfo(
            old_stride=(Integer(0), Integer(1)),
            new_stride=(Integer(256), Integer(1)),
            old_size=(Integer(1), Integer(256)),
            new_size=(Integer(4), Integer(256)),
        )
        q1 = sympy.Symbol("q1")

        result = _retile_load_index("buf", q1, info)

        self.assertEqual(simplify(result - q1), 0)

    def test_unit_bhld_axis_is_not_minted_into_flattened_projection(self):
        """A persistent Lq=1 axis is not an extent lost to coarse tiling."""
        info = _RetiledBufferInfo(
            old_stride=(Integer(512), Integer(128), Integer(128), Integer(1)),
            new_stride=(Integer(4096), Integer(128), Integer(4096), Integer(1)),
            old_size=(Integer(1), Integer(4), Integer(1), Integer(128)),
            new_size=(Integer(1), Integer(32), Integer(1), Integer(128)),
        )
        d1 = sympy_index_symbol("d1")
        consumer = _make_consumer_with_ranges([1, 1, 4096])

        result = _retile_load_index("buf", d1, info, consumer)

        self.assertEqual(result, d1)

    def test_dense_gqa_head_flatten_is_already_full_scale(self):
        """A full GQA ``Hkv*group`` view must not be retiled a second time."""
        info = _RetiledBufferInfo(
            old_stride=(
                Integer(0),
                Integer(32768),
                Integer(0),
                Integer(128),
                Integer(1),
            ),
            new_stride=(
                Integer(2097152),
                Integer(262144),
                Integer(65536),
                Integer(128),
                Integer(1),
            ),
            old_size=(
                Integer(1),
                Integer(4),
                Integer(1),
                Integer(256),
                Integer(128),
            ),
            new_size=(
                Integer(1),
                Integer(8),
                Integer(4),
                Integer(512),
                Integer(128),
            ),
        )
        consumer = _make_consumer_with_ranges([1, 512, 32, 128])

        for symbols in (("d0", "d1", "d2"), ("_i1", "_i2", "_i3")):
            lq, head, column = map(sympy_index_symbol, symbols)
            index = 128 * lq + 65536 * head + column
            result = _retile_load_index(
                "gqa_output",
                index,
                info,
                consumer,
                preserve_target_stride_atoms=True,
            )
            self.assertEqual(result, index)

    def test_dense_decode_gqa_flatten_in_matmul_reduction_is_full_scale(self):
        info = _RetiledBufferInfo(
            old_stride=(
                Integer(0),
                Integer(128),
                Integer(0),
                Integer(0),
                Integer(1),
            ),
            new_stride=(
                Integer(4096),
                Integer(512),
                Integer(128),
                Integer(128),
                Integer(1),
            ),
            old_size=(
                Integer(1),
                Integer(4),
                Integer(1),
                Integer(1),
                Integer(128),
            ),
            new_size=(
                Integer(1),
                Integer(8),
                Integer(4),
                Integer(1),
                Integer(128),
            ),
        )
        consumer = _make_op(_make_reduction([1, 1, 4096], [4096]))
        contraction = sympy_index_symbol("d1")

        result = _retile_load_index(
            "gqa_decode_output",
            contraction,
            info,
            consumer,
            preserve_target_stride_atoms=True,
        )

        self.assertEqual(result, contraction)

    def test_regrouped_full_scale_view_from_a_consumer_tiled_elsewhere(self):
        # q [1, 32, 64, 128], tiled on seq by 2, read as [1, 8, 4, s, 128] by
        # a consumer tiled on s in a loop group of its own. A full-scale
        # trace (32768 per kv head) is kept; a tile-scale one is rescaled.
        info = _RetiledBufferInfo(
            old_stride=(Integer(0), Integer(4096), Integer(128), Integer(1)),
            new_stride=(Integer(262144), Integer(8192), Integer(128), Integer(1)),
            old_size=(Integer(1), Integer(32), Integer(32), Integer(128)),
            new_size=(Integer(1), Integer(32), Integer(64), Integer(128)),
        )
        consumer = _make_consumer_with_ranges([1, 8, 4, 32, 128])
        consumer.loop_member = SimpleNamespace(
            loop_group_id=(0,),
            loop_count=[2],
            loop_tiled_dims=[[3]],
            loop_tiled_reduction_dims=[[]],
        )
        kv, group, seq, column = map(sympy_index_symbol, ("d0", "d1", "d2", "d3"))
        full_scale = 32768 * kv + 8192 * group + 128 * seq + column

        for index in (full_scale, 16384 * kv + 4096 * group + 128 * seq + column):
            result = _retile_load_index(
                "q", index, info, consumer, preserve_target_stride_atoms=True
            )
            self.assertEqual(simplify(result - full_scale), 0)


class TestPatchConsumersReadsThroughFullBuffer(unittest.TestCase):
    """An outside consumer redirected to a copy-out buffer derives its load
    index from that buffer's layout, not from the producer's tile.

    The producer, 64 x 64 x 128, is divided to one row per trip, so its own
    layout becomes (1, 64, 128), and a consumer traced against it would lose
    its row term. After the redirect each
    consumer's index must equal its index before the division, on the full
    buffer's name, and the producer must be the tile again afterwards.
    """

    FULL = [64, 64, 128]
    STRIDE = [8192, 128, 1]

    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        self._graph_ctx = V.set_graph_handler(GraphLowering(gm))
        self._graph_ctx.__enter__()
        load_x = ir_input_loader("x", self.FULL)
        # A producer that reads nothing is inlined into its consumers by
        # ComputedBuffer.make_loader instead of being loaded by name.
        self.load0, self.buf0 = ir_computed_buffer(
            "buf0", self.FULL, lambda i: load_x(i)
        )
        self.buf0.dim_hints = ()
        ir_input_loader("full", self.FULL)
        self.full = V.graph.name_to_buffer["full"]
        self.d0, self.d1, self.d2 = (sympy_index_symbol(f"d{i}") for i in range(3))

    def tearDown(self):
        self._graph_ctx.__exit__(None, None, None)

    @staticmethod
    def _indexes(op, name):
        from torch_spyre._inductor.pass_utils import invalidate_op_read_writes

        invalidate_op_read_writes(op)
        return [r.index for r in op.get_read_writes().reads if r.name == name]

    def _redirect(self, consumers, tiled_dims=(0,), loop_count=64):
        """Indexes of ``buf0`` before the division, and of ``full`` after the
        redirect, keyed by consumer name."""
        before = {c.get_name(): self._indexes(c, "buf0") for c in consumers}
        _divide_ranges(self.buf0, Integer(loop_count), list(tiled_dims))
        operations = list(consumers)
        _patch_consumers(
            consumers,
            "buf0",
            "full",
            operations,
            producer_layout=self.buf0.layout,
            read_layout=self.full.layout,
        )
        after = {op.get_name(): self._indexes(op, "full") for op in operations}
        return before, after

    def test_an_in_step_read_keeps_its_row_term(self):
        _, c = ir_computed_buffer("c", self.FULL, lambda i: self.load0(i))

        before, after = self._redirect([c])

        self.assertEqual(after["c"], [8192 * self.d0 + 128 * self.d1 + self.d2])
        self.assertEqual(after, before)

    def test_a_broadcast_read_stays_a_broadcast(self):
        _, c = ir_computed_buffer("c", self.FULL, lambda i: self.load0([0, i[1], i[2]]))

        before, after = self._redirect([c])

        self.assertEqual(after["c"], [128 * self.d1 + self.d2])
        self.assertEqual(after, before)

    def test_permuted_stepped_and_offset_reads_are_addressed_as_before(self):
        _, permuted = ir_computed_buffer(
            "permuted", self.FULL, lambda i: self.load0([i[1], i[0], i[2]])
        )
        _, stepped = ir_computed_buffer(
            "stepped", [32, 64, 128], lambda i: self.load0([2 * i[0], i[1], i[2]])
        )
        _, offset = ir_computed_buffer(
            "offset", [32, 64, 128], lambda i: self.load0([i[0] + 32, i[1], i[2]])
        )

        before, after = self._redirect([permuted, stepped, offset])

        self.assertEqual(after["permuted"], [128 * self.d0 + 8192 * self.d1 + self.d2])
        self.assertEqual(after["stepped"], [16384 * self.d0 + 128 * self.d1 + self.d2])
        self.assertEqual(
            after["offset"], [8192 * self.d0 + 128 * self.d1 + self.d2 + 262144]
        )
        self.assertEqual(after, before)

    def test_a_narrowing_view_keeps_its_own_layout(self):
        from torch._inductor.ir import (
            FixedLayout,
            ReinterpretView,
            StorageBox,
            TensorBox,
        )

        view = TensorBox(
            ReinterpretView(
                data=StorageBox(self.buf0),
                layout=FixedLayout(
                    torch.device("cpu"), torch.float32, [16, 64, 128], self.STRIDE
                ),
            )
        ).make_loader()
        _, c = ir_computed_buffer("c", [16, 64, 128], lambda i: view(i))

        before, after = self._redirect([c])

        self.assertEqual(after["c"], [8192 * self.d0 + 128 * self.d1 + self.d2])
        self.assertEqual(after, before)

    def test_two_reads_that_disagree_each_keep_their_index(self):
        _, c = ir_computed_buffer(
            "c",
            self.FULL,
            lambda i: self.load0(i) + self.load0([0, i[1], i[2]]),
        )

        before, after = self._redirect([c])

        self.assertEqual(
            sorted(after["c"], key=str),
            sorted(
                [8192 * self.d0 + 128 * self.d1 + self.d2, 128 * self.d1 + self.d2],
                key=str,
            ),
        )
        self.assertEqual(after, before)

    def test_a_tile_along_an_inner_dim_reads_the_full_strides(self):
        # The tile (64, 16, 128) has its own row stride, 2048; the consumer
        # reads the full buffer and must use 8192.
        _, c = ir_computed_buffer("c", self.FULL, lambda i: self.load0(i))

        before, after = self._redirect([c], tiled_dims=(1,), loop_count=4)

        self.assertEqual(list(self.buf0.layout.stride), [2048, 128, 1])
        self.assertEqual(after["c"], [8192 * self.d0 + 128 * self.d1 + self.d2])
        self.assertEqual(after, before)

    def test_the_producer_is_the_tile_again_after_every_trace(self):
        _, c = ir_computed_buffer("c", self.FULL, lambda i: self.load0(i))
        _divide_ranges(self.buf0, Integer(64), [0])
        tile = (list(self.buf0.layout.size), list(self.buf0.layout.stride))
        operations = [c]
        _patch_consumers(
            [c],
            "buf0",
            "full",
            operations,
            producer_layout=self.buf0.layout,
            read_layout=self.full.layout,
        )

        for _ in range(2):
            self._indexes(operations[0], "full")
            self.assertEqual(
                (list(self.buf0.layout.size), list(self.buf0.layout.stride)), tile
            )
        self.assertEqual(tile[0], [1, 64, 128])

    def test_read_through_a_mutation_layout_presents_on_its_target(self):
        from torch._inductor.ir import MutationLayoutSHOULDREMOVE, StorageBox, TensorBox

        from torch_spyre._inductor.wsr.loop_tiling_common import _ReadThroughLayout

        self.buf0.layout.size = [1, 64, 128]
        mutation = MutationLayoutSHOULDREMOVE(TensorBox(StorageBox(self.buf0)))

        with _ReadThroughLayout(mutation, self.full.layout):
            self.assertEqual(list(self.buf0.layout.size), self.FULL)
        self.assertEqual(list(self.buf0.layout.size), [1, 64, 128])


class TestPatchConsumersLoopInfo(unittest.TestCase):
    """``_patch_consumers`` redirecting a tiled buffer's ``loop_member`` readers.

    The tile [1024, 128] (stride [128, 1]) of a [1024, 256] buffer (stride
    [256, 1]) is redirected to the full buffer.
    """

    _INFO = _RetiledBufferInfo(
        old_stride=(Integer(128), Integer(1)),
        new_stride=(Integer(256), Integer(1)),
        old_size=(Integer(1024), Integer(128)),
        new_size=(Integer(1024), Integer(256)),
    )

    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        self._graph_ctx = V.set_graph_handler(GraphLowering(gm))
        self._graph_ctx.__enter__()

    def tearDown(self):
        self._graph_ctx.__exit__(None, None, None)

    def _redirected_index(self, consumer, old_name: str) -> sympy.Expr:
        consumer.loop_member = SimpleNamespace(
            loop_count=[],
            loop_tiled_dims=[],
            loop_tiled_reduction_dims=[],
        )
        operations = [consumer]
        _patch_consumers([consumer], old_name, "full", operations, self._INFO)
        (read,) = [r for r in operations[0].get_read_writes().reads if r.name == "full"]
        return read.index

    def test_full_scale_read_from_another_loop_group_is_preserved(self):
        # A matmul in a loop group of its own reads the whole weight every
        # iteration, so its index is traced at the full buffer's scale;
        # decomposing 256 against the tile's row stride of 128 would turn it
        # into 512.
        loader = ir_input_loader("weight", [1024, 256])
        _, mm = ir_computed_buffer(
            "mm",
            [1024, 1024],
            lambda i, r: loader([i[1], r[0]]),
            reduction_ranges=[256],
        )
        d1, d2 = sympy_index_symbol("d1"), sympy_index_symbol("d2")

        self.assertEqual(self._redirected_index(mm, "weight"), 256 * d1 + d2)

    def test_tile_local_read_in_the_same_loop_group_is_rescaled(self):
        # A same-group reader iterates the tile, so its index is tile-local.
        op = _make_real_pointwise_op(
            ranges=[Integer(1024), Integer(128)],
            input_shapes_strides=[([1024, 128], [128, 1])],
            name="pw",
            hints=(),
        )
        d0, d1 = sympy_index_symbol("d0"), sympy_index_symbol("d1")

        self.assertEqual(self._redirected_index(op, "in0_pw"), 256 * d0 + d1)


class TestShouldPatchRetiledLoadIndexes(unittest.TestCase):
    """Unit tests for selecting exact-loop consumers of retiled buffers."""

    def test_requires_exact_loop_group_id(self):
        op = _make_inside_consumer_op("consumer", "retiled", loop_group_id=(0,))

        result = _should_patch_retiled_load_indexes(op, (0, 0), {"retiled"})

        self.assertFalse(result)

    def test_requires_reading_retiled_buffer(self):
        op = _make_inside_consumer_op("consumer", "other", loop_group_id=(0, 0))

        result = _should_patch_retiled_load_indexes(op, (0, 0), {"retiled"})

        self.assertFalse(result)

    def test_accepts_same_group_consumer_of_retiled_buffer(self):
        op = _make_inside_consumer_op("consumer", "retiled", loop_group_id=(0, 0))

        result = _should_patch_retiled_load_indexes(op, (0, 0), {"retiled"})

        self.assertTrue(result)


class TestReplaceGroupOp(unittest.TestCase):
    """Unit tests for keeping coarse-tile group op references current."""

    def test_replaces_by_identity(self):
        old_op = _make_op(_make_pointwise([4]), "old")
        new_op = _make_op(_make_pointwise([4]), "new")
        group_ops = [old_op]

        _replace_group_op(group_ops, old_op, new_op)

        self.assertIs(group_ops[0], new_op)

    def test_replaces_by_operation_name_when_identity_changed(self):
        stale_op = _make_op(_make_pointwise([4]), "old")
        current_op = _make_op(_make_pointwise([4]), "old")
        new_op = _make_op(_make_pointwise([4]), "new")
        group_ops = [stale_op]

        _replace_group_op(group_ops, current_op, new_op)

        self.assertIs(group_ops[0], new_op)


# ===========================================================================
# 1. LoopSpec data structure and codegen serialization
# ===========================================================================


class TestLoopSpecDataclass(unittest.TestCase):
    def test_flat_body(self):
        op = _make_op_spec()
        loop = LoopSpec(count=Integer(4), body=[op])
        self.assertEqual(loop.count, Integer(4))
        self.assertEqual(len(loop.body), 1)
        self.assertIs(loop.body[0], op)

    def test_nested_body(self):
        inner = LoopSpec(count=Integer(2), body=[_make_op_spec("mul")])
        outer = LoopSpec(count=Integer(4), body=[_make_op_spec("add"), inner])
        self.assertEqual(len(outer.body), 2)
        self.assertIsInstance(outer.body[1], LoopSpec)

    def test_empty_body(self):
        loop = LoopSpec(count=Integer(8), body=[])
        self.assertEqual(loop.body, [])


class TestIterOpSpecs(unittest.TestCase):
    def test_flat_list(self):
        specs = [_make_op_spec("add"), _make_op_spec("mul")]
        result = list(_iter_op_specs(specs))
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].op, "add")
        self.assertEqual(result[1].op, "mul")

    def test_skips_unimplemented(self):
        specs = [UnimplementedOp(op="foo"), _make_op_spec("add")]
        result = list(_iter_op_specs(specs))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].op, "add")

    def test_single_level_loop(self):
        inner = [_make_op_spec("add"), _make_op_spec("mul")]
        specs = [LoopSpec(count=Integer(4), body=inner)]
        result = list(_iter_op_specs(specs))
        self.assertEqual([s.op for s in result], ["add", "mul"])

    def test_nested_loop_depth_first(self):
        innermost = [_make_op_spec("c")]
        middle = [_make_op_spec("b"), LoopSpec(count=Integer(2), body=innermost)]
        specs = [_make_op_spec("a"), LoopSpec(count=Integer(4), body=middle)]
        result = list(_iter_op_specs(specs))
        self.assertEqual([s.op for s in result], ["a", "b", "c"])

    def test_empty(self):
        self.assertEqual(list(_iter_op_specs([])), [])


class TestCodegenOpSpecListRoundtrip(unittest.TestCase):
    def test_flat_op_spec(self):
        original = [_make_op_spec("add")]
        result = _roundtrip(original)
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], OpSpec)
        self.assertEqual(result[0].op, "add")

    def test_unimplemented_op(self):
        original = [UnimplementedOp(op="unknown")]
        result = _roundtrip(original)
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], UnimplementedOp)
        self.assertEqual(result[0].op, "unknown")

    def test_single_loop_wrapping_two_ops(self):
        body = [_make_op_spec("add"), _make_op_spec("mul")]
        original = [LoopSpec(count=Integer(4), body=body)]
        result = _roundtrip(original)
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], LoopSpec)
        self.assertEqual(result[0].count, Integer(4))
        self.assertEqual(len(result[0].body), 2)
        self.assertEqual(result[0].body[0].op, "add")
        self.assertEqual(result[0].body[1].op, "mul")

    def test_nested_loop(self):
        inner_loop = LoopSpec(count=Integer(2), body=[_make_op_spec("inner")])
        original = [
            LoopSpec(count=Integer(8), body=[_make_op_spec("outer"), inner_loop])
        ]
        result = _roundtrip(original)
        outer = result[0]
        self.assertIsInstance(outer, LoopSpec)
        self.assertEqual(outer.count, Integer(8))
        self.assertEqual(outer.body[0].op, "outer")
        inner = outer.body[1]
        self.assertIsInstance(inner, LoopSpec)
        self.assertEqual(inner.count, Integer(2))
        self.assertEqual(inner.body[0].op, "inner")

    def test_symbolic_count(self):
        s = Symbol("s0")
        original = [LoopSpec(count=s, body=[_make_op_spec("add")])]
        result = _roundtrip(original)
        self.assertIsInstance(result[0], LoopSpec)
        self.assertEqual(result[0].count, s)

    def test_mixed_flat_and_loop(self):
        original = [
            _make_op_spec("before"),
            LoopSpec(count=Integer(4), body=[_make_op_spec("body")]),
            _make_op_spec("after"),
        ]
        result = _roundtrip(original)
        self.assertEqual(len(result), 3)
        self.assertIsInstance(result[0], OpSpec)
        self.assertIsInstance(result[1], LoopSpec)
        self.assertIsInstance(result[2], OpSpec)

    def test_arg_index_preserved(self):
        arg = _make_tensor_arg(arg_index=3)
        op = OpSpec(
            op="relu",
            is_reduction=False,
            iteration_space={Symbol("x0"): (Integer(64), 1)},
            args=[arg],
            op_info={},
        )
        original = [LoopSpec(count=Integer(2), body=[op])]
        result = _roundtrip(original)
        self.assertEqual(result[0].body[0].args[0].arg_index, 3)

    def test_tiled_symbol_trip_counts_preserved(self):
        sym = Symbol("_tile_adv_op0_lvl0")
        op = OpSpec(
            op="add",
            is_reduction=False,
            iteration_space={Symbol("x0"): (Integer(128), 1)},
            args=[],
            op_info={},
            tiled_symbol_trip_counts={sym: 4},
        )
        original = [op]
        result = _roundtrip(original)
        self.assertEqual(result[0].tiled_symbol_trip_counts, {sym: 4})


# ===========================================================================
# 2. coarse_tile IR pass
# ===========================================================================


class TestIterationSpaceDependencies(unittest.TestCase):
    def test_ordering_reads_preserve_dimensions_and_dependencies(self):
        from torch._inductor.ir import ComputedBuffer

        from torch_spyre._inductor.pass_utils import (
            iteration_space,
            iteration_space_from_op,
        )

        x, y, r = sympy.symbols("x y r", integer=True)
        write = inductor_deps.MemoryDep("out", x * 16 + y, (x, y), (8, 16))
        # Deliberately list the reduction dimension first in the read: output
        # dimensions must still come first, in write order, with no duplicates.
        read = inductor_deps.MemoryDep(
            "in", r * 128 + x * 16 + y, (r, y, x), (32, 16, 8)
        )
        weak = inductor_deps.WeakDep("prior", "out")
        star = inductor_deps.StarDep("whole_buffer")
        for data, expected in (
            (_make_reduction([8, 16], [32]), [(x, 8), (y, 16), (r, 32)]),
            (_make_pointwise([8, 16]), [(x, 8), (y, 16)]),
        ):
            for reads in ((read,), (weak, read), (star, read), (read, star, weak)):
                with self.subTest(reduction=len(expected) == 3, reads=reads):
                    rw = inductor_deps.ReadWrites(
                        reads=OrderedSet(reads),
                        writes=OrderedSet([write]),
                        index_exprs=OrderedSet(),
                    )
                    op = MagicMock(spec=ComputedBuffer)
                    op.data = data
                    op.get_read_writes.return_value = rw
                    node = SimpleNamespace(node=op, read_writes=rw)
                    original_reads, original_writes = rw.reads, rw.writes
                    for result in (iteration_space(node), iteration_space_from_op(op)):
                        self.assertEqual(list(result.items()), expected)
                    self.assertIs(rw.reads, original_reads)
                    self.assertIs(rw.writes, original_writes)
                    self.assertEqual(tuple(rw.reads), reads)
                    self.assertEqual(tuple(rw.writes), (write,))
                    for actual, original in zip(rw.reads, reads):
                        self.assertIs(actual, original)


class TestDivideRanges(unittest.TestCase):
    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        self._graph_ctx = V.set_graph_handler(GraphLowering(gm))
        self._graph_ctx.__enter__()

    def tearDown(self):
        self._graph_ctx.__exit__(None, None, None)

    def _make_named_pointwise(self, ranges, names):
        from torch._inductor.ir import ComputedBuffer, FixedLayout, Pointwise

        from torch_spyre._inductor.pass_utils import iteration_space_from_op

        data = Pointwise(
            device=torch.device("cpu"),
            dtype=torch.float16,
            inner_fn=lambda index: sympy.Integer(0),
            ranges=list(ranges),
        )
        op = ComputedBuffer(
            name="named_pointwise",
            layout=FixedLayout(torch.device("cpu"), torch.float16, list(ranges), None),
            data=data,
        )
        symbols = tuple(iteration_space_from_op(op))
        self.assertEqual(len(symbols), len(names))
        op.work_div_loop_info = {  # type: ignore[attr-defined]
            symbol: [name] for symbol, name in zip(symbols, names)
        }
        return op

    def test_pointwise_single_dim_divided(self):
        data = _make_pointwise([Integer(64)])
        op = _make_op(data)
        _divide_ranges(op, Integer(4), tiled_dims=[0])
        self.assertEqual(data.ranges[0], Integer(16))

    def test_pointwise_non_dividing_count_raises(self):
        # Uneven tiling is opt-in (allow_uneven): only a caller that checked
        # every buffer holds the last tile's padding may ask for it.
        data = _make_pointwise([Integer(100)])
        op = _make_op(data)
        with self.assertRaisesRegex(
            Unsupported,
            "range 100 is not divisible by loop_count 3, and this tiling of it "
            "must divide evenly",
        ):
            _divide_ranges(op, Integer(3), tiled_dims=[0])
        self.assertEqual(data.ranges[0], Integer(100))

    def test_pointwise_symbolic_count(self):
        k = Symbol("K", positive=True)
        n = Symbol("N", positive=True)
        data = _make_pointwise([n])
        op = _make_op(data)
        _divide_ranges(op, k, tiled_dims=[0])
        self.assertEqual(simplify(data.ranges[0] - n / k), 0)

    def test_pointwise_multidim_default_tiles_outermost_only(self):
        data = _make_pointwise([Integer(32), Integer(8)])
        op = _make_op(data)
        _divide_ranges(op, Integer(4), tiled_dims=[0])
        self.assertEqual(data.ranges[0], Integer(8))
        self.assertEqual(data.ranges[1], Integer(8))

    def test_named_token_split_survives_expert_dim_squeeze(self):
        from torch_spyre._inductor.pass_utils import iteration_space_from_op
        from torch_spyre._inductor.wsr.coarse_tile import (
            _apply_work_div_symbol_remap,
        )

        op = self._make_named_pointwise(
            [Integer(128), Integer(512), Integer(704)], ["E", "T", "F"]
        )

        result = _divide_ranges(op, Integer(128), tiled_dims=[0])
        _apply_work_div_symbol_remap(op, result.symbol_remap)

        iteration_space = iteration_space_from_op(op)
        self.assertEqual(tuple(iteration_space.values()), (Integer(512), Integer(704)))
        names_by_extent = {
            iteration_space[symbol]: names
            for symbol, names in op.work_div_loop_info.items()  # type: ignore[attr-defined]
        }
        self.assertEqual(names_by_extent, {Integer(512): ["T"], Integer(704): ["F"]})

    def test_named_dims_compose_across_two_size_one_squeezes(self):
        from torch_spyre._inductor.pass_utils import iteration_space_from_op
        from torch_spyre._inductor.wsr.coarse_tile import (
            _apply_work_div_symbol_remap,
        )

        op = self._make_named_pointwise(
            [Integer(8), Integer(16), Integer(32)], ["E0", "E1", "T"]
        )

        first = _divide_ranges(op, Integer(8), tiled_dims=[0])
        _apply_work_div_symbol_remap(op, first.symbol_remap)
        second = _divide_ranges(op, Integer(16), tiled_dims=[1])
        _apply_work_div_symbol_remap(op, second.symbol_remap)

        iteration_space = iteration_space_from_op(op)
        self.assertEqual(tuple(iteration_space.values()), (Integer(32),))
        self.assertEqual(
            list(op.work_div_loop_info.values()),  # type: ignore[attr-defined]
            [["T"]],
        )

    def test_fused_symbol_fallback_invalidates_and_preserves_stable_symbols(self):
        from torch_spyre._inductor.pass_utils import iteration_space_from_op
        from torch_spyre._inductor.wsr.coarse_tile import (
            _apply_work_div_symbol_remap,
        )

        op = self._make_named_pointwise([Integer(128), Integer(64)], ["T", "H"])
        symbols = tuple(iteration_space_from_op(op))
        before_space = dict(zip(symbols, (Integer(128), Integer(64))))
        after_space = dict(zip(symbols, (Integer(64), Integer(64))))

        with (
            patch_tiling_helper(
                "_capture_logical_iteration_symbols",
                side_effect=Unsupported("fused dimensions"),
            ),
            patch_tiling_helper(
                "iteration_space_from_op",
                side_effect=(before_space, after_space),
            ),
            patch_tiling_helper("invalidate_op_read_writes") as invalidate,
        ):
            result = _divide_ranges(op, Integer(2), tiled_dims=[0])

        invalidate.assert_called_once_with(op)
        _apply_work_div_symbol_remap(op, result.symbol_remap)
        self.assertEqual(
            op.work_div_loop_info,  # type: ignore[attr-defined]
            {symbols[0]: ["T"], symbols[1]: ["H"]},
        )

    def test_fused_symbol_fallback_rejects_output_rank_change(self):
        from torch_spyre._inductor.pass_utils import iteration_space_from_op

        op = self._make_named_pointwise([Integer(2), Integer(64)], ["E", "H"])
        before_symbols = tuple(iteration_space_from_op(op))
        after_symbols = before_symbols[:1]

        with (
            patch_tiling_helper(
                "_capture_logical_iteration_symbols",
                side_effect=Unsupported("fused dimensions"),
            ),
            patch_tiling_helper(
                "iteration_space_from_op",
                side_effect=(
                    dict(zip(before_symbols, (Integer(2), Integer(64)))),
                    {after_symbols[0]: Integer(64)},
                ),
            ),
            self.assertRaisesRegex(
                Unsupported, "cannot safely preserve fused work-division symbols"
            ),
        ):
            _divide_ranges(op, Integer(2), tiled_dims=[0])

    def test_non_monotone_symbol_mapping_fails_visibly(self):
        from torch_spyre._inductor.wsr.coarse_tile import (
            _LogicalIterationSymbol,
            _order_preserving_symbol_remap,
        )

        op = MagicMock()
        op.get_name.return_value = "reordered"
        before = (
            _LogicalIterationSymbol(("output", 0), Integer(8), Symbol("d0")),
            _LogicalIterationSymbol(("output", 1), Integer(16), Symbol("d1")),
        )
        after = (
            _LogicalIterationSymbol(("output", 1), Integer(16), Symbol("d0")),
            _LogicalIterationSymbol(("output", 0), Integer(8), Symbol("d1")),
        )

        with self.assertRaisesRegex(Unsupported, "order-preserving dimension mapping"):
            _order_preserving_symbol_remap(op, before, after)

    def test_tiled_dims_indices_0_1(self):
        data = _make_pointwise([Integer(32), Integer(16), Integer(4)])
        op = _make_op(data)
        _divide_ranges(op, Integer(4), tiled_dims=[0, 1])
        self.assertEqual(data.ranges[0], Integer(8))
        self.assertEqual(data.ranges[1], Integer(4))
        self.assertEqual(data.ranges[2], Integer(4))

    def test_tiled_dims_empty_no_change(self):
        data = _make_pointwise([Integer(32)])
        op = _make_op(data)
        original = list(data.ranges)
        _divide_ranges(op, Integer(4), tiled_dims=[])
        self.assertEqual(data.ranges, original)

    def test_empty_ranges_no_change(self):
        data = _make_pointwise([])
        op = _make_op(data)
        _divide_ranges(op, Integer(4), tiled_dims=[0])
        self.assertEqual(data.ranges, [])

    def test_reduction_outer_dims_divided_inner_untouched(self):
        data = _make_reduction([Integer(64)], [Integer(128)])
        op = _make_op(data)
        _divide_ranges(op, Integer(4), tiled_dims=[0])
        self.assertEqual(data.ranges[0], Integer(16))
        self.assertEqual(data.reduction_ranges[0], Integer(128))

    def test_non_loops_type_skipped(self):
        from torch._inductor.ir import Operation

        op = _make_op(MagicMock(spec=Operation))
        _divide_ranges(op, Integer(4), tiled_dims=[0])

    def test_cache_invalidated_after_divide_pointwise(self):
        from torch._inductor.ir import ComputedBuffer, FixedLayout, Pointwise

        N = sympy.Symbol("N", positive=True, integer=True)
        pw = Pointwise(
            device=torch.device("cpu"),
            dtype=torch.float16,
            inner_fn=lambda index: sympy.Integer(1),
            ranges=[4 * N, Integer(32)],
        )
        layout = FixedLayout(torch.device("cpu"), torch.float16, [4 * N, Integer(32)])
        op = ComputedBuffer(name="buf0", layout=layout, data=pw)

        pw.get_free_symbol_uses()  # prime the cache
        self.assertTrue(hasattr(pw, _LOOPS_FREE_SYMS_KEY))

        _divide_ranges(op, N, tiled_dims=[0])

        self.assertFalse(hasattr(pw, _LOOPS_FREE_SYMS_KEY))

    def test_cache_invalidated_after_divide_reduction(self):
        from torch._inductor.ir import (
            ComputedBuffer,
            FixedLayout,
            Reduction,
            ReductionHint,
        )

        N = sympy.Symbol("N", positive=True, integer=True)
        red = Reduction(
            device=torch.device("cpu"),
            dtype=torch.float16,
            inner_fn=lambda index, rindex: sympy.Integer(1),
            ranges=[4 * N],
            reduction_ranges=[Integer(128)],
            reduction_type="sum",
            src_dtype=torch.float16,
            reduction_hint=ReductionHint.DEFAULT,
        )
        layout = FixedLayout(torch.device("cpu"), torch.float16, [4 * N])
        op = ComputedBuffer(name="buf0", layout=layout, data=red)

        red.get_free_symbol_uses()  # prime both Loops and Reduction cache entries
        self.assertTrue(hasattr(red, _LOOPS_FREE_SYMS_KEY))
        self.assertTrue(hasattr(red, _REDUCTION_FREE_SYMS_KEY))

        _divide_ranges(op, N, tiled_dims=[0])

        self.assertFalse(hasattr(red, _LOOPS_FREE_SYMS_KEY))
        self.assertFalse(hasattr(red, _REDUCTION_FREE_SYMS_KEY))

    # ------------------------------------------------------------------
    # Device-layout reconstruction tests (FixedTiledLayout path)
    # ------------------------------------------------------------------

    def _make_ftl_op(self, host_size, dim_order, dtype=torch.float16, elem_arr=None):
        """Build a ComputedBuffer with a FixedTiledLayout for testing _divide_ranges.

        Returns (op, layout) where layout.device_layout is a SpyreTensorLayout
        constructed from (host_size, contiguous_strides, dtype, dim_order, elem_arr).
        """
        from torch._inductor.ir import ComputedBuffer, FlexibleLayout, Pointwise

        from torch_spyre._C import ElementArrangement, SpyreTensorLayout
        from torch_spyre._inductor.ir import FixedTiledLayout

        if elem_arr is None:
            elem_arr = ElementArrangement.STANDARD

        strides = [int(s) for s in FlexibleLayout.contiguous_strides(host_size)]
        device_layout = SpyreTensorLayout(
            host_size, strides, dtype, dim_order, elem_arr
        )
        layout = FixedTiledLayout(
            torch.device("cpu"),
            dtype,
            [Integer(s) for s in host_size],
            [Integer(s) for s in strides],
            device_layout,
        )
        pw = Pointwise(
            device=torch.device("cpu"),
            dtype=dtype,
            inner_fn=lambda index: sympy.Integer(1),
            ranges=[Integer(s) for s in host_size],
        )
        op = ComputedBuffer(name="buf0", layout=layout, data=pw)
        return op, layout

    def test_divide_ranges_transposed_stick_preserved(self):
        """Tiling a non-stick dim of a transposed-stick layout rebuilds
        device_layout correctly (headline regression from code review)."""
        from torch._inductor.ir import FlexibleLayout

        from torch_spyre._C import SpyreTensorLayout

        # [256, 128] with stick on dim0: dim_order=[1, 0].  This is the layout
        # produced for a transposed Linear weight (model_utils.py restickify).
        op, layout = self._make_ftl_op([256, 128], dim_order=[1, 0])

        # Tile non-stick dim1 by 2: [256, 128] -> [256, 64].
        _divide_ranges(op, Integer(2), tiled_dims=[1])

        # Expected: from-scratch SpyreTensorLayout([256, 64], ..., [1, 0]).
        expected_strides = [
            int(s) for s in FlexibleLayout.contiguous_strides([256, 64])
        ]
        expected = SpyreTensorLayout([256, 64], expected_strides, torch.float16, [1, 0])

        self.assertEqual(layout.device_layout, expected)

        # Also assert it differs from the buggy heuristic result.
        buggy = SpyreTensorLayout(
            [1, 256, 64],
            [64, 64, 1],
            expected.device_dtype,
            {(0,): 1, (1,): 256, (2,): 64},
            expected.element_arrangement,
        )
        self.assertNotEqual(layout.device_layout, buggy)

    def test_divide_ranges_preserves_element_arrangement(self):
        """element_arrangement is copied verbatim — not silently reset to STANDARD."""
        from torch._inductor.ir import FlexibleLayout

        from torch_spyre._C import ElementArrangement, SpyreTensorLayout

        op, layout = self._make_ftl_op(
            [256, 128], dim_order=[1, 0], elem_arr=ElementArrangement.EXX2
        )

        _divide_ranges(op, Integer(2), tiled_dims=[1])

        self.assertEqual(
            layout.device_layout.element_arrangement, ElementArrangement.EXX2
        )

        # Confirm the rebuilt layout also has the right shape.
        expected_strides = [
            int(s) for s in FlexibleLayout.contiguous_strides([256, 64])
        ]
        expected = SpyreTensorLayout(
            [256, 64], expected_strides, torch.float16, [1, 0], ElementArrangement.EXX2
        )
        self.assertEqual(layout.device_layout, expected)

    def test_divide_ranges_stride_collision(self):
        """Tiling an outer dim when stride_map has two entries with the same
        value (device_size tiebreak case) produces the correct device_layout."""
        from torch._inductor.ir import FlexibleLayout

        from torch_spyre._C import SpyreTensorLayout

        # [2, 2, 2, 16] contiguous, stick on dim3 (last).  host_stride[0]=64
        # equals 64*host_stride[3], so the stick tile-count and a non-stick dim
        # share a stride_map value; stride check must break the tie.
        op, layout = self._make_ftl_op([2, 2, 2, 16], dim_order=[0, 1, 2, 3])

        # Tile dim0: [2,2,2,16] -> [1,2,2,16].
        _divide_ranges(op, Integer(2), tiled_dims=[0])

        expected_strides = [
            int(s) for s in FlexibleLayout.contiguous_strides([1, 2, 2, 16])
        ]
        expected = SpyreTensorLayout(
            [1, 2, 2, 16], expected_strides, torch.float16, [0, 1, 2, 3]
        )
        self.assertEqual(layout.device_layout, expected)

    def test_divide_ranges_tile_count_size_collision(self):
        """Tile-count device_size equals a non-stick host dim size — the stride
        check (not size alone) must classify it correctly.

        [2, 128] with stick on dim1: tile-count device_size = ceil(128/64) = 2,
        which equals old_host_size[0] = 2.  Without the stride check, Pass 1
        misclassifies the tile-count dim as non-stick and never updates it."""
        from torch._inductor.ir import FlexibleLayout

        from torch_spyre._C import SpyreTensorLayout

        op, layout = self._make_ftl_op([2, 128], dim_order=[0, 1])

        # Tile dim0: [2, 128] -> [1, 128].
        _divide_ranges(op, Integer(2), tiled_dims=[0])

        expected_strides = [int(s) for s in FlexibleLayout.contiguous_strides([1, 128])]
        expected = SpyreTensorLayout([1, 128], expected_strides, torch.float16, [0, 1])
        self.assertEqual(layout.device_layout, expected)

    def test_resize_device_layout_refuses_to_grow(self):
        """Growing back is ambiguous where the tile has two host dims of
        extent 1, so a grow raises rather than return a stale layout."""
        from torch_spyre._C import SpyreTensorLayout
        from torch_spyre._inductor.wsr.coarse_tile import _resize_device_layout

        stl = SpyreTensorLayout([1, 128], [128, 1], torch.float16, [0, 1])
        with self.assertRaisesRegex(ValueError, "only shrinks"):
            _resize_device_layout(stl, [1, 128], [4, 128])

    def test_resize_device_layout_keeps_a_broadcast_stick_sparse(self):
        """A broadcast stick compacted to stride_map 0 stays 0 when another
        dim shrinks, so the tile's layout is the one compaction gives the tile."""
        from torch_spyre._C import SpyreTensorLayout
        from torch_spyre._inductor.propagate_layouts import (
            _compact_broadcast_device_dims,
        )
        from torch_spyre._inductor.wsr.coarse_tile import _resize_device_layout

        # (size, stride, tile_size): x[:, :1].expand(4, 64) tiled on dim 0, and
        # a 3-d broadcast tiled on a non-stick dim with a smaller stride.
        cases = (
            ([4, 64], [64, 0], [2, 64]),
            ([4, 8, 64], [8, 1, 0], [4, 2, 64]),
        )
        for size, stride, tile_size in cases:
            with self.subTest(size=size):
                order = list(range(len(size)))
                stl = _compact_broadcast_device_dims(
                    SpyreTensorLayout(size, stride, torch.float16, order)
                )
                self.assertEqual(stl.stride_map[-1], 0)
                result = _resize_device_layout(
                    stl,
                    size,
                    tile_size,
                    old_host_stride=stride,
                    new_host_stride=stride,
                )
                expected = _compact_broadcast_device_dims(
                    SpyreTensorLayout(tile_size, stride, torch.float16, order)
                )
                self.assertEqual(result, expected)

    def test_resize_device_layout_sub_stick_tile_count(self):
        """A stick host dim shorter than a stick: its size-1 tile-count dim
        steps the whole dim (stride_map 32 here), not a stick (64), and size-1
        host dims are left over, so only that stride identifies it."""
        from torch_spyre._C import SpyreTensorLayout
        from torch_spyre._inductor.wsr.coarse_tile import _resize_device_layout

        size, stride = [1, 20, 1, 32], [640, 32, 32, 1]
        order = [0, 1, 2, 3]
        stl = SpyreTensorLayout(size, stride, torch.float16, order)
        self.assertEqual(list(stl.device_size), [20, 1, 1, 1, 64])
        self.assertEqual(list(stl.stride_map), [32, 0, 32, 0, 1])

        tile_size, tile_stride = [1, 10, 1, 32], [320, 32, 32, 1]
        result = _resize_device_layout(
            stl,
            size,
            tile_size,
            stick_host_dim=3,
            old_host_stride=stride,
            new_host_stride=tile_stride,
        )
        self.assertEqual(
            result, SpyreTensorLayout(tile_size, tile_stride, torch.float16, order)
        )

    def test_resize_device_layout_permuted_same_size_dims(self):
        """A permuted layout whose two size-8 dims both miss the contiguous
        strides: only the buffer's own strides tell which device dim is d0.

        Attention scores [8, 8, 512, 512] with host strides (512, 4096, 32768, 1);
        the tile count ceil(512/64) = 8 collides with both. Tiling d0 by 2 must
        halve device dim 0 (stride_map 512), not leave the layout full size."""
        from torch_spyre._C import SpyreTensorLayout
        from torch_spyre._inductor.wsr.coarse_tile import _resize_device_layout

        size, stride = [8, 8, 512, 512], [512, 4096, 32768, 1]
        stl = SpyreTensorLayout(size, stride, torch.float16, [1, 0, 2, 3])
        self.assertEqual(list(stl.device_size), [8, 512, 8, 8, 64])
        self.assertEqual(list(stl.stride_map), [512, 32768, 64, 4096, 1])

        # The per-tile buffer's compact strides, in the full buffer's dim order.
        tile_size, tile_stride = [4, 8, 512, 512], [512, 2048, 16384, 1]
        result = _resize_device_layout(
            stl,
            size,
            tile_size,
            stick_host_dim=3,
            old_host_stride=stride,
            new_host_stride=tile_stride,
        )
        self.assertEqual(list(result.device_size), [4, 512, 8, 8, 64])
        # The stride_map follows the tile's host strides, as a layout built from
        # them directly would.
        self.assertEqual(
            result,
            SpyreTensorLayout(tile_size, tile_stride, torch.float16, [1, 0, 2, 3]),
        )

    def test_resize_device_layout_ignores_a_coincident_contiguous_stride(self):
        """[2, 128, 2, 64] with the stick on dim 1, at host strides
        (16384, 1, 8192, 128): the tile-count dim (size 2, stride_map 64) ties
        dims 0 and 2 in size and misses both their strides, but equals dim 2's
        contiguous stride. Given the actual strides, that coincidence must not
        make it dim 2's."""
        from torch_spyre._C import SpyreTensorLayout
        from torch_spyre._inductor.wsr.coarse_tile import _resize_device_layout

        size, stride, order = [2, 128, 2, 64], [16384, 1, 8192, 128], [0, 2, 3, 1]
        stl = SpyreTensorLayout(size, stride, torch.float16, order)
        self.assertEqual(list(stl.device_size), [2, 64, 2, 2, 64])
        self.assertEqual(list(stl.stride_map), [8192, 128, 64, 16384, 1])

        tile_size, tile_stride = [2, 128, 2, 32], [8192, 1, 4096, 128]
        result = _resize_device_layout(
            stl,
            size,
            tile_size,
            stick_host_dim=1,
            old_host_stride=stride,
            new_host_stride=tile_stride,
        )
        self.assertEqual(
            result,
            SpyreTensorLayout(tile_size, tile_stride, torch.float16, order),
        )

    def test_resize_device_layout_refuses_a_tile_count_dim_at_a_foreign_stride(
        self,
    ):
        """The same layout without its strides: the two size-8 dims tie the
        tile count in size, but not in stride, so they are not the tile count.
        Taking them for it returned the layout unresized."""
        from torch_spyre._C import SpyreTensorLayout
        from torch_spyre._inductor.wsr.coarse_tile import _resize_device_layout

        size, stride = [8, 8, 512, 512], [512, 4096, 32768, 1]
        stl = SpyreTensorLayout(size, stride, torch.float16, [1, 0, 2, 3])
        for tile_size in ([4, 8, 512, 512], [8, 4, 512, 512]):
            with self.subTest(tile_size=tile_size):
                with self.assertRaisesRegex(RuntimeError, "not the tile-count dim"):
                    _resize_device_layout(stl, size, tile_size, stick_host_dim=3)

    def test_resize_device_layout_raises_on_unsupported(self):
        """_resize_device_layout raises RuntimeError when the stick host dim
        cannot be uniquely identified from stride_map[-1].

        This guards against unsupported layouts (e.g. future multi-host-dim
        sticks) rather than silently producing a wrong result.
        """
        from torch_spyre._C import SpyreTensorLayout
        from torch_spyre._inductor.wsr.coarse_tile import _resize_device_layout

        # Build a real [2, 2] STL (stick on dim1, stride_map[-1] == 1).
        # Then call the helper with a synthetic old_host_size=[1, 1] whose
        # contiguous strides are both 1 — two dims share stride_map[-1], so
        # p* cannot be identified uniquely.
        stl = SpyreTensorLayout([2, 2], [2, 1], torch.float16, [0, 1])
        with self.assertRaises(RuntimeError):
            _resize_device_layout(stl, [1, 1], [1, 1])

    def test_resize_device_layout_reduction_output(self):
        """Reduction output: stick host dim has been eliminated, so old_host_size
        has no unmatched dim.  _resize_device_layout must handle this gracefully
        by leaving the tile-count and inner-stick entries frozen."""
        from torch_spyre._C import SpyreTensorLayout
        from torch_spyre._inductor.wsr.coarse_tile import _resize_device_layout

        # [128] reduction output: SpyreTensorLayout([128], [1], fp16, [0]).
        # device_size=[1, 128, 64], stride_map=[0, 1, 0] — tile-count dim is
        # frozen at 1 (stick collapsed), inner stick frozen at 0.
        stl = SpyreTensorLayout([128], [1], torch.float16, [0])
        # Tile the non-stick dim: [128] -> [64].
        result = _resize_device_layout(stl, [128], [64])

        # Non-stick device dim (j=1, size 128) updates to size 64, stride 1.
        # Tile-count (j=0, size 1) and inner stick (j=2, size 64) are frozen.
        expected = SpyreTensorLayout([64], [1], torch.float16, [0])
        self.assertEqual(result, expected)

    def test_resize_device_layout_transposed_same_size_dims(self):
        """Issue #3116: two host dims of the same size in a transposed layout.

        Flash-attention QK^T output: logical [B, H, Sq, Skv] with Sq == Skv,
        stored transposed.  The device layout is byte-identical whether Sq or
        Skv is the stick dim (device_size=[32,512,8,1,64],
        stride_map=[512,16384,64,0,1]), so size-based elimination cannot tell
        the two size-512 host dims apart.

        Without identity (``stick_host_dim=None``) this is genuinely ambiguous
        and must raise.  With the authoritative stick host dim threaded in
        (named-dim identity), it reconstructs correctly: tiling Sq 512 -> 256
        shrinks the non-stick Sq device dim and leaves the transposed
        stride_map / stick untouched.
        """
        from torch_spyre._C import SpyreTensorLayout
        from torch_spyre._inductor.wsr.coarse_tile import _resize_device_layout

        dev = SpyreTensorLayout([1, 1], torch.float16).device_dtype
        # Transposed QK^T output: Skv (host dim 3) is the stick; Sq (host dim 2)
        # is a non-stick dim of the same size (512), so they collide by size.
        stl = SpyreTensorLayout(
            [32, 512, 8, 1, 64],
            [512, 16384, 64, 0, 1],
            dev,
            {(0,): 32, (1,): 512, (2, 4): 512, (3,): 1},
        )
        host_size = [1, 32, 512, 512]

        # Fallback (no identity): size-based elimination is ambiguous -> raise.
        with self.assertRaises(RuntimeError):
            _resize_device_layout(stl, host_size, [1, 32, 256, 512])

        # With authoritative stick host dim (Skv == host dim 3): unambiguous.
        result = _resize_device_layout(
            stl, host_size, [1, 32, 256, 512], stick_host_dim=3
        )
        self.assertEqual(list(result.device_size), [32, 256, 8, 1, 64])
        self.assertEqual(list(result.stride_map), [512, 16384, 64, 0, 1])

    def test_resize_device_layout_follows_permuted_host_strides(self):
        """A buffer written in a permuted order: host dim 1 is the outer one,
        as on the output of ``(x + y).permute(1, 0, 2) * 2``.

        The contiguous strides of its size put the outer stride on host dim 0
        instead. Standing in for the real ones, they name the wrong host dim
        for a device dim where two host dims are the same size, and leave the
        outer dim's stride as it was where an inner dim shrinks under it. With
        the buffer's own strides, the resized layout is the one the tile would
        be given if it were laid out directly.
        """
        from torch_spyre._C import SpyreTensorLayout
        from torch_spyre._inductor.wsr.coarse_tile import _resize_device_layout
        from torch_spyre._inductor.wsr.tile import compute_tile_stride

        cases = [
            # (size, stride, tile size)
            (
                "same size, outer dim tiled",
                [64, 64, 128],
                [128, 8192, 1],
                [64, 16, 128],
            ),
            (
                "same size, inner dim tiled",
                [64, 64, 128],
                [128, 8192, 1],
                [16, 64, 128],
            ),
            ("inner dim tiled", [32, 64, 128], [128, 4096, 1], [8, 64, 128]),
        ]
        for name, size, stride, tile_size in cases:
            with self.subTest(name):
                tile_stride = [
                    int(s) for s in compute_tile_stride(size, stride, tile_size)
                ]
                stl = SpyreTensorLayout(size, stride, torch.float16, [0, 1, 2])
                result = _resize_device_layout(
                    stl,
                    size,
                    tile_size,
                    old_host_stride=stride,
                    new_host_stride=tile_stride,
                )
                expected = SpyreTensorLayout(
                    tile_size, tile_stride, torch.float16, [0, 1, 2]
                )
                self.assertEqual(result, expected)

    # Padded layouts (#6824).

    @staticmethod
    def _padded(stl, padded):
        """``stl`` with device dims ``padded`` (``{device dim: extent}``)
        padded, keeping its valid_elements."""
        from torch_spyre._C import SpyreTensorLayout

        device_size = list(stl.device_size)
        for dim, extent in padded.items():
            assert device_size[dim] < extent, (device_size, padded)
            device_size[dim] = extent
        return SpyreTensorLayout(
            device_size, stl.stride_map, stl.device_dtype, stl.valid_elements
        )

    def _divide_padded(self, host_size, padded, tiled_dim, count):
        """Divide host dim ``tiled_dim`` of a buffer with ``padded`` device
        dims by ``count``; return the identity map and the tile's layout."""
        from torch_spyre._inductor.wsr.loop_tiling_common import _non_stick_host_dims

        op, layout = self._make_ftl_op(host_size, list(range(len(host_size))))
        layout.device_layout = self._padded(layout.device_layout, padded)
        known = _non_stick_host_dims(op, layout.device_layout)
        _divide_ranges(op, Integer(count), tiled_dims=[tiled_dim])
        return known, layout.device_layout

    def test_divide_ranges_shrinks_a_padded_dim(self):
        """The issue's case: 60 rows padded to 64, tiled 4 ways. The tile is
        15 rows on the device too; its padding was past the last tile."""
        from torch_spyre._C import SpyreTensorLayout

        known, tile = self._divide_padded([60, 64], {1: 64}, tiled_dim=0, count=4)
        self.assertEqual(known, {1: 0})
        expected = SpyreTensorLayout(
            [1, 15, 64], [64, 64, 1], _FP16, {(0, 2): 64, (1,): 15}
        )
        assert_layout_equal(self, tile, expected)

    def test_divide_ranges_keeps_an_untiled_dims_padding(self):
        """d1's 60 padded to 64 stays padded when d0 is tiled."""
        from torch_spyre._C import SpyreTensorLayout

        known, tile = self._divide_padded([4, 60, 128], {0: 64}, tiled_dim=0, count=4)
        self.assertEqual(known, {0: 1, 2: 0})
        expected = SpyreTensorLayout(
            [64, 2, 1, 64],
            [128, 64, 0, 1],
            _FP16,
            {(0,): 60, (1, 3): 128, (2,): 1},
        )
        assert_layout_equal(self, tile, expected)

    def test_divide_ranges_padded_dim_the_size_of_another(self):
        """d1 padded to 64 has d0's size, so two device dims of extent 64
        could each be d0. Coordinate identity names both."""
        from torch_spyre._C import SpyreTensorLayout

        known, tile = self._divide_padded([64, 60, 128], {0: 64}, tiled_dim=0, count=4)
        self.assertEqual(known, {0: 1, 2: 0})
        expected = SpyreTensorLayout(
            [64, 2, 16, 64],
            [128, 64, 7680, 1],
            _FP16,
            {(0,): 60, (1, 3): 128, (2,): 16},
        )
        assert_layout_equal(self, tile, expected)

    def test_resize_device_layout_matches_a_padded_dim_by_count(self):
        """Without coordinate identity, a padded dim is matched by its valid
        count, not its device extent. A map that does not fit the layout (here
        naming the inner stick) is ignored the same way."""
        from torch_spyre._C import SpyreTensorLayout
        from torch_spyre._inductor.wsr.coarse_tile import _resize_device_layout

        stl = self._padded(SpyreTensorLayout([60, 64], torch.float16), {1: 64})
        expected = SpyreTensorLayout(
            [1, 15, 64], [64, 64, 1], _FP16, {(0, 2): 64, (1,): 15}
        )
        for known in (None, {2: 0}):
            with self.subTest(known=known):
                tile = _resize_device_layout(
                    stl, [60, 64], [15, 64], non_stick_host_dims=known
                )
                assert_layout_equal(self, tile, expected)

    def test_resize_device_layout_padded_sticks(self):
        """A stick dim padded past ceil(host / 64) sticks keeps its padding
        when another dim shrinks, and loses it when the stick dim does."""
        from torch_spyre._C import SpyreTensorLayout
        from torch_spyre._inductor.wsr.coarse_tile import _resize_device_layout

        size = [4, 60, 256]
        base = SpyreTensorLayout(size, torch.float16)
        self.assertEqual(list(base.device_size), [60, 4, 4, 64])
        stl = self._padded(base, {1: 5})
        # (name, tile host size, the tile's device layout)
        cases = (
            (
                "other dim",
                [1, 60, 256],
                SpyreTensorLayout(
                    [60, 5, 1, 64],
                    [256, 64, 0, 1],
                    _FP16,
                    {(0,): 60, (1, 3): 256, (2,): 1},
                ),
            ),
            (
                "stick dim",
                [4, 60, 128],
                SpyreTensorLayout(
                    [60, 2, 4, 64],
                    [128, 64, 7680, 1],
                    _FP16,
                    {(0,): 60, (1, 3): 128, (2,): 4},
                ),
            ),
        )
        for name, tile_size, expected in cases:
            with self.subTest(name):
                tile_stride = [
                    int(s)
                    for s in compute_tile_stride(size, [15360, 256, 1], tile_size)
                ]
                tile = _resize_device_layout(
                    stl,
                    size,
                    tile_size,
                    old_host_stride=[15360, 256, 1],
                    new_host_stride=tile_stride,
                )
                assert_layout_equal(self, tile, expected)

    # Uneven tiling (#741 stage 2).

    def _divide_unevenly(self, host_size, padded, tiled_dim, count):
        """Divide host dim ``tiled_dim`` of a buffer with ``padded`` device dims
        into ``count`` tiles that do not divide it; return the op and its
        layout."""
        op, layout = self._make_ftl_op(host_size, list(range(len(host_size))))
        layout.device_layout = self._padded(layout.device_layout, padded)
        _divide_ranges(op, Integer(count), tiled_dims=[tiled_dim], allow_uneven=True)
        return op, layout

    def test_divide_ranges_rounds_an_uneven_tile_up(self):
        """7 rows padded to 8, in 2 tiles: each tile is 4 rows, all valid, and
        the last one runs into the padding. The op records the 7 rows it was
        divided from, which ``tile * count`` no longer gives."""
        from torch_spyre._C import SpyreTensorLayout

        op, layout = self._divide_unevenly([7, 64], {1: 8}, tiled_dim=0, count=2)
        self.assertEqual(list(op.data.ranges), [4, 64])
        self.assertEqual([int(s) for s in layout.stride], [64, 1])
        expected = SpyreTensorLayout(
            [1, 4, 64], [64, 64, 1], _FP16, {(0, 2): 64, (1,): 4}
        )
        assert_layout_equal(self, layout.device_layout, expected)
        self.assertEqual(getattr(op, UNDIVIDED_EXTENTS_ATTR), {0: 7})

    def test_divide_ranges_uneven_middle_dim(self):
        """[4, 7, 128] with d1 padded to 8, in 2 tiles of 4 rows. The tile is a
        buffer of its own, dense in the tensor's dim order: [4, 4, 128] has
        strides [512, 128, 1], which scaling [896, 128, 1] by tile counts
        cannot give."""
        from torch_spyre._C import SpyreTensorLayout

        op, layout = self._divide_unevenly([4, 7, 128], {0: 8}, tiled_dim=1, count=2)
        self.assertEqual(list(op.data.ranges), [4, 4, 128])
        self.assertEqual([int(s) for s in layout.stride], [512, 128, 1])
        expected = SpyreTensorLayout(
            [4, 2, 4, 64],
            [128, 64, 512, 1],
            _FP16,
            {(0,): 4, (1, 3): 128, (2,): 4},
        )
        assert_layout_equal(self, layout.device_layout, expected)

    def test_divide_ranges_uneven_keeps_an_untiled_dims_padding(self):
        """d0's 5 (padded to 6) in 2 tiles of 3; d1's 60 padded to 64 is not
        tiled and stays padded."""
        from torch_spyre._C import SpyreTensorLayout

        _, layout = self._divide_unevenly(
            [5, 60, 128], {0: 64, 2: 6}, tiled_dim=0, count=2
        )
        expected = SpyreTensorLayout(
            [64, 2, 3, 64],
            [128, 64, 7680, 1],
            _FP16,
            {(0,): 60, (1, 3): 128, (2,): 3},
        )
        assert_layout_equal(self, layout.device_layout, expected)

    def test_undivided_ranges_reads_the_recorded_extent(self):
        """In a loop of 2 trips, a 4-row tile was 8 rows if the tiling was
        even, but the 7 recorded if it was not."""
        from torch_spyre._inductor.loop_node import LoopMember
        from torch_spyre._inductor.wsr.loop_tiling_common import _undivided_ranges

        for padded, host_rows, expected_rows in (({}, 8, 8), ({1: 8}, 7, 7)):
            with self.subTest(host_rows=host_rows):
                op, _ = self._make_ftl_op([host_rows, 64], [0, 1])
                if padded:
                    op.layout.device_layout = self._padded(
                        op.layout.device_layout, padded
                    )
                _divide_ranges(op, Integer(2), tiled_dims=[0], allow_uneven=True)
                op.loop_member = LoopMember(
                    loop_group_id=(0,),
                    loop_count=[Integer(2)],
                    loop_tiled_dims=[[0]],
                    loop_tiled_reduction_dims=[[]],
                    strict_loop_vars=True,
                )
                ranges, _ = _undivided_ranges(op)
                self.assertEqual(list(ranges), [expected_rows, 64])

    def test_undivided_ranges_restores_a_tiled_reduction_dim(self):
        """A reduction dim tiled 4 ways, outside an output dim tiled 2 ways:
        each is multiplied back by its own level's count, with or without an
        uneven output dim recorded on the op."""
        from torch_spyre._inductor.loop_node import LoopMember
        from torch_spyre._inductor.wsr.loop_tiling_common import _undivided_ranges

        for recorded, expected_rows in (({}, 8), ({0: 7}, 7)):
            with self.subTest(recorded=recorded):
                op = _make_op(_make_reduction([Integer(4)], [Integer(8)]))
                if recorded:
                    setattr(op, UNDIVIDED_EXTENTS_ATTR, recorded)
                op.loop_member = LoopMember(
                    loop_group_id=(0, 0),
                    loop_count=[Integer(4), Integer(2)],
                    loop_tiled_dims=[[], [0]],
                    loop_tiled_reduction_dims=[[0], []],
                    strict_loop_vars=True,
                )
                ranges, reduction_ranges = _undivided_ranges(op)
                self.assertEqual(list(ranges), [expected_rows])
                self.assertEqual(list(reduction_ranges), [32])

    def test_padded_full_device_layout_grows_to_whole_tiles(self):
        """7 rows in 2 tiles of 4: the full buffer holds 8 rows, 7 valid. A
        layout already padded to 8 is returned as is."""
        from torch_spyre._C import SpyreTensorLayout
        from torch_spyre._inductor.wsr.coarse_tile import padded_full_device_layout

        op, layout = self._make_ftl_op([7, 64], [0, 1])
        full = padded_full_device_layout(op, layout.device_layout, 0, 2)
        expected = SpyreTensorLayout(
            [1, 8, 64], [64, 64, 1], _FP16, {(0, 2): 64, (1,): 7}
        )
        assert_layout_equal(self, full, expected)
        self.assertIs(padded_full_device_layout(op, full, 0, 2), full)

    def test_padded_full_device_layout_refuses_the_stick_dim(self):
        """192 columns in 5 tiles: the range is the stick dim, which it cannot
        pad. It raises the reason ``uneven_tiling_reason`` gives, not an
        assertion."""
        from torch_spyre._inductor.wsr.coarse_tile import (
            padded_full_device_layout,
            uneven_tiling_reason,
        )

        op, layout = self._make_ftl_op([8, 192], [0, 1])
        reason = uneven_tiling_reason(op, 1, 5, set())
        self.assertIn("is not one non-stick device dim of its output", reason)
        with self.assertRaises(Unsupported) as raised:
            padded_full_device_layout(op, layout.device_layout, 1, 5)
        self.assertIn(reason, str(raised.exception))


class TestUnevenTileArithmetic(unittest.TestCase):
    """The tile extent and tile strides of an uneven coarse tiling (#741)."""

    def test_tile_extent_rounds_up(self):
        from torch_spyre._inductor.wsr.loop_tiling_common import (
            is_uneven_tiling,
            tile_extent,
        )

        for extent, count, tile, uneven in (
            (8, 2, 4, False),
            (7, 2, 4, True),
            (61, 4, 16, True),
            (13, 3, 5, True),
        ):
            with self.subTest(extent=extent, count=count):
                self.assertEqual(tile_extent(Integer(extent), Integer(count)), tile)
                self.assertEqual(
                    is_uneven_tiling(Integer(extent), Integer(count)), uneven
                )
        n, k = Symbol("N", positive=True), Symbol("K", positive=True)
        self.assertEqual(simplify(tile_extent(n, k) - n / k), 0)
        self.assertFalse(is_uneven_tiling(n, k))

    def test_compute_uneven_tile_stride_is_dense_in_the_tensors_order(self):
        from torch_spyre._inductor.wsr.tile import compute_uneven_tile_stride

        cases = (
            # (name, size, stride, tile size, tile stride)
            ("rows", [7, 64], [64, 1], [4, 64], [64, 1]),
            ("middle dim", [4, 7, 128], [896, 128, 1], [4, 4, 128], [512, 128, 1]),
            ("transposed", [7, 64], [1, 7], [4, 64], [1, 4]),
            ("unit dim", [1, 7, 64], [448, 64, 1], [1, 4, 64], [0, 64, 1]),
        )
        for name, size, stride, tile_size, expected in cases:
            with self.subTest(name):
                self.assertEqual(
                    [
                        int(s)
                        for s in compute_uneven_tile_stride(size, stride, tile_size)
                    ],
                    expected,
                )


def _mock_op_out_coords(op):
    """Return pre-built coords stored on op by _make_hinted_op, or empty list."""
    return getattr(op, "_test_out_coords", [])


def _mock_iteration_space(op):
    """The loop vars ``_mock_op_out_coords`` names, over the op's own ranges."""
    return dict(zip(getattr(op, "_test_out_coords", []), op.data.ranges))


class TestCoarseTile(unittest.TestCase):
    def setUp(self):
        self._patch = patch_tiling_helper(
            "op_out_coords",
            side_effect=_mock_op_out_coords,
        )
        self._patch.start()

    def tearDown(self):
        self._patch.stop()

    def test_counted_loop_protects_start_of_value_read_after_the_loop(self):
        """A crossing value read after the loop still needs its start widened.

        Its nominal end already covers the loop, so the end override is not
        required -- but its first in-loop read can fall after the loop's start,
        leaving a loop-local born earlier disjoint from it under plain liveness.
        Sharing one LX address then lets the next iteration's write of that local
        clobber the value before the next iteration reads it. This is why the
        start bound is decided independently of the end bound, and for every
        crossing value rather than only a tagged carry.
        """
        from types import SimpleNamespace

        from sog_boxes import box
        from torch_spyre._inductor.scratchpad import utils as utils_module

        class _Dep:
            def __init__(self, name):
                self.name = name

            def __hash__(self):
                return hash(self.name)

            def __eq__(self, other):
                return self.name == other.name

        def _op(name, reads, writes, loop=None):
            rw = SimpleNamespace(
                reads={_Dep(n) for n in reads}, writes={_Dep(n) for n in writes}
            )
            op = SimpleNamespace(name=name)
            op.get_read_writes = lambda rw=rw: rw
            op.get_operation_name = lambda n=name: n
            op.get_name = lambda n=name: n
            op.get_mutation_names = list
            if loop is not None:
                op.loop_member = SimpleNamespace(
                    loop_group_id=loop, loop_count=[2] * len(loop)
                )
            return op

        # Loop is indices 1..4. ``local`` lives [1, 3); ``v`` is first read at 3,
        # inside the loop, and again at 5, after it -- so its nominal end already
        # clears the loop end and only the start needs widening.
        operations = [
            _op("pre", ["arg0"], ["pre"]),
            _op("local_w", ["arg1"], ["local"], loop=(0,)),
            _op("local_r", ["local"], ["r1"], loop=(0,)),
            _op("v_r", ["v"], ["r2"], loop=(0,)),
            _op("filler", ["sink"], ["r3"], loop=(0,)),
            _op("post", ["v"], ["r4"]),
        ]
        graph = SimpleNamespace(
            operations=operations,
            graph_input_names=["arg0", "arg1", "v", "sink"],
        )
        lifetimes = utils_module.buffer_lifetimes(LoopProgram(graph))
        # v: first read at 3 in the loop (1..4), again at 5 after it, so only
        # the start widens, to the loop's entry.
        self.assertEqual(lifetimes["v"], (1, 6))
        self.assertEqual(lifetimes["local"], (1, 3))

        def interval(name, uses, lifetime=None):
            buffer = box(
                name=name,
                size=64,
                uses=uses,
                first_use_is_read=True,
                lifetime=lifetime,
            )
            return buffer.start_time, buffer.end_time

        # v carries its widened lifetime; local, whose lifetime is its uses'
        # own span, carries none and takes its times from its uses.
        v_start, v_end = interval("v", [3, 5], lifetime=(1, 6))
        local_start, local_end = interval("local", [1, 2])
        self.assertEqual((v_start, v_end), (1, 6))
        self.assertEqual((local_start, local_end), (1, 3))
        self.assertTrue(
            v_start < local_end and local_start < v_end,
            "the crossing value must overlap the loop-local it could be aliased with",
        )

    def test_counted_loop_ignores_hoisted_extern_kernel_loop_info(self):
        """A loop-body constant hoisted to the graph head is not in the loop.

        ``dedup_and_promote_constants`` moves every ``SpyreConstantFallback`` to
        the front of ``graph.operations`` but leaves its ``loop_member``. The
        scheduler only groups SchedulerNodes into counted loops, so the extern
        kernel runs once before the loop. Counting it as a loop member would
        start the loop at index 0 and widen the start of every value born before
        the real loop, breaking in-place handoffs such as ``buf5 -> buf6``.
        """
        from types import SimpleNamespace

        from torch._inductor.ir import ExternKernel

        from torch_spyre._inductor.scratchpad import utils as utils_module

        class _Dep:
            def __init__(self, name):
                self.name = name

            def __hash__(self):
                return hash(self.name)

            def __eq__(self, other):
                return self.name == other.name

        class _HoistedConstant(ExternKernel):
            def get_device(self):  # a Spyre extern: runs once, outside the loop
                return torch.device("spyre")

            def get_mutation_names(self):
                return []

        def _op(name, reads, writes, loop=None, cls=None):
            rw = SimpleNamespace(
                reads={_Dep(n) for n in reads}, writes={_Dep(n) for n in writes}
            )
            if cls is None:
                op = SimpleNamespace(get_name=lambda: name, get_mutation_names=list)
            else:
                op = cls.__new__(cls)
                object.__setattr__(op, "name", name)
            op.get_read_writes = lambda rw=rw: rw
            if loop is not None:
                op.loop_member = SimpleNamespace(
                    loop_group_id=loop, loop_count=[2] * len(loop)
                )
            return op

        # The loop is really indices 3..4; ``const`` at 0 still carries its
        # loop-body ``loop_member``. ``child`` is born before the loop, in place
        # over ``parent``, and is read inside the loop.
        operations = [
            _op("const", [], ["const"], loop=(0,), cls=_HoistedConstant),
            _op("parent", ["arg0"], ["parent"]),
            _op("child", ["parent"], ["child"]),
            _op("body", ["child", "const"], ["body"], loop=(0,)),
            _op("tail", ["body"], ["tail"], loop=(0,)),
        ]
        graph = SimpleNamespace(operations=operations, graph_input_names=["arg0"])
        lifetimes = utils_module.buffer_lifetimes(LoopProgram(graph))
        # The constant is born outside the loop and read on every iteration, so
        # it lives to the loop's end; child likewise. No start is widened.
        self.assertEqual(lifetimes["child"], (2, 5))
        self.assertEqual(lifetimes["const"], (0, 5))


class TestCoarseTileNested(unittest.TestCase):
    """Verify that the nested group format [(hint_id, K1), ...] works."""

    def setUp(self):
        self._patch = patch_tiling_helper(
            "op_out_coords",
            side_effect=_mock_op_out_coords,
        )
        self._patch.start()

    def tearDown(self):
        self._patch.stop()

    def test_planned_tile_extents_per_level_same_dim_two_levels(self):
        from torch_spyre._inductor.wsr.coarse_tile import (
            _planned_tile_extents_per_level,
        )

        data = _make_pointwise([Integer(256)])
        op = _make_hinted_op(data, "op0", hints=((1, 0), (2, 0)))
        levels = [(1, Integer(4)), (2, Integer(2))]
        op_tiled_dims = [[0], [0]]
        op_tiled_reduction_dims = [[], []]
        per_level = _planned_tile_extents_per_level(
            op, op_tiled_dims, op_tiled_reduction_dims, levels
        )
        self.assertEqual(len(per_level), 2)
        # Outer level (count 4): extent = final_extent(32) * inner_count(2) = 64.
        self.assertEqual(per_level[0], {0: Integer(64)})
        # Inner level (count 2): extent = final_extent(32).
        self.assertEqual(per_level[1], {0: Integer(32)})

    def test_planned_tile_extents_per_level_non_dividing_count_rounds_up(self):
        # #741 stage 2: 100 in 3 tiles of 34, the last running into padding.
        from torch_spyre._inductor.wsr.coarse_tile import (
            _planned_tile_extents_per_level,
        )

        data = _make_pointwise([Integer(100)])
        op = _make_hinted_op(data, "op0", hints=((1, 0),))
        self.assertEqual(
            _planned_tile_extents_per_level(op, [[0]], [[]], [(1, Integer(3))]),
            [{0: Integer(34)}],
        )

    @expects_raise
    def test_planned_tile_extents_per_level_non_dividing_reduction_raises(self):
        # A reduction dim still tiles evenly only: its padding would be summed.
        from torch_spyre._inductor.wsr.coarse_tile import (
            _planned_tile_extents_per_level,
        )

        data = _make_reduction([Integer(8)], [Integer(100)])
        op = _make_hinted_op(data, "op0", hints=((1, 0),))
        with self.assertRaisesRegex(
            Unsupported, "reduction dimensions must be evenly divisible"
        ):
            _planned_tile_extents_per_level(op, [[]], [[0]], [(1, Integer(3))])


# ===========================================================================
# 3b. spyre_fuse_nodes — CountedLoopSchedulerNode fusion
# ===========================================================================


def _make_counted_loop(scheduler, name="loop0", loop_count=sympy.Integer(4)):
    """Return a MagicMock CountedLoopSchedulerNode for use in fusion tests."""
    node = MagicMock(spec=CountedLoopSchedulerNode)
    node.scheduler = scheduler
    node.get_device.return_value = torch.device("spyre")
    node.get_name.return_value = name
    node.get_nodes.return_value = [node]
    node.loop_count = loop_count
    node.ancestors = OrderedSet()
    node.min_order = 0
    node.max_order = 0
    # PT 2.12 added min/max_input_distance to BaseSchedulerNode (set in __init__,
    # so absent from MagicMock(spec=...)); init_group_node reads them when fusing.
    node.min_input_distance = 0
    node.max_input_distance = 0
    node.unmet_dependencies = OrderedSet()
    node.is_reduction.return_value = False
    node.group = (None, None)
    node.read_writes = inductor_deps.ReadWrites(
        reads=OrderedSet(),
        writes=OrderedSet(),
        index_exprs=OrderedSet(),
    )
    node.outputs_by_name = {}
    return node


class TestSpyreFuseNodesLoopFusion(unittest.TestCase):
    def test_lone_loop_node_is_own_bundle(self):
        """A lone CountedLoopSchedulerNode produces exactly one bundle."""
        sched = _make_scheduler()
        loop = _make_counted_loop(sched, "loop0")
        result = spyre_fuse_nodes([loop])
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], CountedLoopSchedulerNode)

    def test_plain_then_loop_fuses_into_one_bundle(self):
        """SchedulerNode followed by CountedLoopSchedulerNode → one FusedSchedulerNode."""
        from torch._inductor.scheduler import FusedSchedulerNode

        sched = _make_scheduler()
        plain = _make_snode(sched, _make_ir_op(), "plain0")
        loop = _make_counted_loop(sched, "loop0")
        result = spyre_fuse_nodes([plain, loop])
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], FusedSchedulerNode)

    def test_loop_then_plain_fuses_into_one_bundle(self):
        """CountedLoopSchedulerNode followed by SchedulerNode → one FusedSchedulerNode."""
        from torch._inductor.scheduler import FusedSchedulerNode

        sched = _make_scheduler()
        loop = _make_counted_loop(sched, "loop0")
        plain = _make_snode(sched, _make_ir_op(), "plain0")
        result = spyre_fuse_nodes([loop, plain])
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], FusedSchedulerNode)

    def test_plain_loop_plain_fuses_into_one_bundle(self):
        """plain → loop → plain sequence → one FusedSchedulerNode."""
        from torch._inductor.scheduler import FusedSchedulerNode

        sched = _make_scheduler()
        plain_a = _make_snode(sched, _make_ir_op(), "plain_a")
        loop = _make_counted_loop(sched, "loop0")
        plain_b = _make_snode(sched, _make_ir_op(), "plain_b")
        result = spyre_fuse_nodes([plain_a, loop, plain_b])
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], FusedSchedulerNode)

    def test_fallback_still_forces_boundary(self):
        """An ExternKernelSchedulerNode between two fusable nodes creates two bundles."""
        from torch._inductor.scheduler import ExternKernelSchedulerNode

        sched = _make_scheduler()
        plain_a = _make_snode(sched, _make_ir_op(), "plain_a")
        fallback = MagicMock(spec=ExternKernelSchedulerNode)
        fallback.scheduler = sched
        fallback.get_name.return_value = "fallback0"
        plain_b = _make_snode(sched, _make_ir_op(), "plain_b")
        result = spyre_fuse_nodes([plain_a, fallback, plain_b])
        # plain_a fuses alone before fallback; fallback forces boundary;
        # plain_b is a separate bundle after fallback.
        self.assertEqual(len(result), 3)
        # First entry is plain_a (single SchedulerNode, returned as-is by _make_fused).
        self.assertIs(result[1], fallback)


# ===========================================================================
# 4. generate_sdsc and compile_op_spec — symbol/affine-stride paths
# ===========================================================================


class TestGenerateSdscTiledSymbols(unittest.TestCase):
    def test_tiled_tensor_affine_strides_correct(self):
        s = Symbol("s")
        sdsc_spec = _make_sdsc_spec(s, iter_range=64, device_stride=128)
        # _make_sdsc_spec predates device_tile_advance_expr and never sets it,
        # so generate_sdsc's `if arg.device_tile_advance_expr is not None`
        # guard (compute_ops.py) is never entered unless we set it here.
        # coeff(s) == 128 matches device_stride=128's semantics: tile_size =
        # int(coeff) * arg_elem_bytes = 128 * 2 == the stride asserted below.
        sdsc_spec.args[0].device_tile_advance_expr = 128 * s
        symbols: list[int] = []
        _, _, affine_strides, _ = generate_sdsc(
            0,
            sdsc_spec,
            symbols,
            symbol_id_offset=0,
            tiled_symbols=[[s]],
        )
        # affine_strides[tensor_idx] is list[dict] (per level, outermost first).
        # With one tiling level, affine_strides[0] = [{s: stride}].
        self.assertEqual(len(affine_strides), 1)
        self.assertIn(s, affine_strides[0][0])
        self.assertEqual(affine_strides[0][0][s], 128 * 2)

    def test_tiled_tensor_affine_strides_correct_via_device_tile_advance_expr(self):
        s = Symbol("s")
        sdsc_spec = _make_sdsc_spec(s, iter_range=64, device_stride=128)
        sdsc_spec.args[0].device_tile_advance_expr = 128 * s
        symbols: list[int] = []
        _, _, affine_strides, _ = generate_sdsc(
            0,
            sdsc_spec,
            symbols,
            symbol_id_offset=0,
            tiled_symbols=[[s]],
        )
        self.assertEqual(len(affine_strides), 1)
        self.assertIn(s, affine_strides[0][0])
        self.assertEqual(affine_strides[0][0][s], 128 * 2)

    def test_tiled_tensor_base_address_registered(self):
        s = Symbol("s")
        # On the symbolic path start_address is set to arg_index (0) as a sentinel.
        # The raw base stored in symbols[] is the sentinel, not a real HBM address.
        sdsc_spec = _make_sdsc_spec(s, start_address=0)
        symbols: list[int] = []
        generate_sdsc(
            0,
            sdsc_spec,
            symbols,
            symbol_id_offset=0,
            tiled_symbols=[[s]],
        )
        self.assertEqual(len(symbols), 1)
        self.assertEqual(symbols[0], 0)  # kernel sentinel = arg_index = 0

    def test_tiled_tensor_json_stores_symbol_id(self):
        s = Symbol("s")
        sdsc_spec = _make_sdsc_spec(s)
        symbols: list[int] = []
        sdsc_json, _, _, _ = generate_sdsc(
            0,
            sdsc_spec,
            symbols,
            symbol_id_offset=0,
            tiled_symbols=[[s]],
        )
        top_val = next(iter(sdsc_json.values()))
        node = top_val["dscs_"][0]["add"]["scheduleTree_"][0]
        data = node["startAddressCoreCorelet_"]["data_"]
        for v in data.values():
            self.assertLess(int(v), 0, f"Expected negative symbol ID, got {v!r}")

    def test_non_tiled_tensor_empty_affine_strides(self):
        s = Symbol("s")
        sdsc_spec = _make_sdsc_spec(s)
        symbols: list[int] = []
        _, _, affine_strides, _ = generate_sdsc(
            0,
            sdsc_spec,
            symbols,
            symbol_id_offset=0,
            tiled_symbols=[],
        )
        self.assertEqual(affine_strides, [[]])

    def test_lx_tensor_not_in_symbols(self):
        s = Symbol("s")
        lx_addr = 0xABC0
        sdsc_spec = _make_sdsc_spec(
            s, start_address=lx_addr, allocation={"lx": lx_addr}
        )
        symbols: list[int] = []
        _, local_sym_values, affine_strides, _ = generate_sdsc(
            0,
            sdsc_spec,
            symbols,
            symbol_id_offset=0,
            tiled_symbols=[[s]],
        )
        self.assertEqual(symbols, [])
        self.assertEqual(local_sym_values, [])
        # lx tensor: one level of tiled_symbols, but lx allocation is always non-tiled.
        self.assertEqual(affine_strides, [[{}]])

    def test_symbol_id_offset_applied(self):
        s = Symbol("s")
        sdsc_spec = _make_sdsc_spec(s)
        symbols: list[int] = []
        sdsc_json, local_sym_values, _, _ = generate_sdsc(
            0,
            sdsc_spec,
            symbols,
            symbol_id_offset=5,
            tiled_symbols=[[s]],
        )
        top_val = next(iter(sdsc_json.values()))
        node = top_val["dscs_"][0]["add"]["scheduleTree_"][0]
        data = node["startAddressCoreCorelet_"]["data_"]
        ids = [int(v) for v in data.values()]
        self.assertTrue(all(i <= -6 for i in ids), f"Expected ids ≤ -6, got {ids}")

    def test_multi_core_tiled_per_core_symbols(self):
        s = Symbol("s")
        core_id = Symbol("core_id")
        # On the symbolic path start_address = arg_index (0) as a sentinel; the
        # loop unroller advances it by tile_offset_bytes for later tiles.  For tile 0
        # start_address == arg_index == 0.
        tensor = SDSCArgs(
            layout="A",
            dim_order=[s],
            data_format=_FP16,
            scales={s: 1},
            strides={s: 128},
            offsets={s: 0},
            max_dim_sizes={s: -1},
            allocation={"hbm": 0},
            start_address=0,
            backGap={},
            arg_index=0,
            # device_tile_advance_expr drives generate_sdsc's affine-stride
            # filter (_tensor_tiled_by_symbol); without it the tensor never
            # advances regardless of tensor.strides. coeff(s) == 128 matches
            # this tensor's declared stride=128 above.
            device_tile_advance_expr=128 * s,
        )
        sdsc_spec = SDSCSpec(
            opfunc="add",
            execution_unit="sfp",
            data_format=_FP16,
            num_inputs=1,
            iteration_space={s: 32},
            num_cores=2,
            work_slices={s: 2},
            core_id_to_work_slice={s: core_id},
            padding={},
            layouts={
                "A": {"dim_order": [s], "stick_dim_order": [s], "stick_size": [64]}
            },
            args=[tensor],
            constants={},
            conv_params={},
            coordinate_masking={},
        )
        symbols: list[int] = []
        _, local_sym_values, affine_strides, _ = generate_sdsc(
            0,
            sdsc_spec,
            symbols,
            symbol_id_offset=0,
            tiled_symbols=[[s]],
        )
        self.assertEqual(len(symbols), 2)
        self.assertEqual(symbols[0], 0)  # kernel sentinel = arg_index = 0
        self.assertEqual(symbols[1], 128)  # core-1 derived = sentinel + per-core stride
        # affine_strides[0] = [{s: stride}] (one level, one tensor)
        self.assertIn(s, affine_strides[0][0])

    def test_generate_sdsc_same_dim_tiled_two_levels_distinct_strides(self):
        """Two levels tiling the same host dim must produce two distinct
        per-level strides in generate_sdsc's output, not one collapsed
        term -- this is the multi-level-collapse bug this plan fixes."""
        # Mirrors test_nested_same_dim_different_counts's fixture shape:
        # ranges=[Integer(256)], hints=((1, 0), (2, 0)) tiling dim 0 at
        # level 0 (outer, count 4) and level 1 (inner, count 2).
        # Per test_planned_tile_extents_per_level_same_dim_two_levels:
        # level 0 (outer) extent = 64, level 1 (inner) extent = 32.
        d0 = Symbol("d0")
        lvl0 = Symbol("_tile_adv_add_lvl0")
        lvl1 = Symbol("_tile_adv_add_lvl1")
        # device_tile_advance_expr: this tensor's own device-element-offset
        # advance per unit step of each minted level symbol -- one term per
        # level, with the level's own extent as its coefficient (elements).
        tile_advance_expr = 64 * lvl0 + 32 * lvl1
        tensor = SDSCArgs(
            layout="A",
            dim_order=[d0],
            data_format=_FP16,
            scales={d0: 1},
            strides={d0: 1},
            offsets={d0: 0},
            max_dim_sizes={d0: -1},
            allocation={"hbm": 0x1000},
            start_address=0,
            backGap={},
            arg_index=0,
            device_tile_advance_expr=tile_advance_expr,
        )
        sdsc_spec = SDSCSpec(
            opfunc="add",
            execution_unit="sfp",
            data_format=_FP16,
            num_inputs=1,
            iteration_space={d0: 256},
            num_cores=1,
            work_slices={d0: 1},
            core_id_to_work_slice={d0: Integer(0)},
            padding={},
            layouts={
                "A": {"dim_order": [d0], "stick_dim_order": [d0], "stick_size": [64]}
            },
            args=[tensor],
            constants={},
            coordinate_masking={},
        )
        symbols: list[int] = []
        # tiled_symbols is outermost-first (see generate_sdsc's own comment,
        # compute_ops.py:526) -- level 0 (outer) first, level 1 (inner) second.
        _, _, affine_strides, _ = generate_sdsc(
            0,
            sdsc_spec,
            symbols,
            symbol_id_offset=0,
            tiled_symbols=[[lvl0], [lvl1]],
        )
        self.assertEqual(len(affine_strides), 1)
        per_level = affine_strides[0]
        self.assertEqual(len(per_level), 2)
        nb = 2  # fp16 byte size
        self.assertEqual(per_level[0].get(lvl0), 64 * nb)
        self.assertEqual(per_level[1].get(lvl1), 32 * nb)
        self.assertNotEqual(per_level[0].get(lvl0), per_level[1].get(lvl1))

    def test_generate_sdsc_floor_wrapped_tile_advance_produces_stride(self):
        """Real stick-layout tensors wrap their tile-advance term in
        floor() (views.tiling_expr_to_device_expr) -- generate_sdsc must
        still detect the tensor as tiled and extract the correct byte
        stride, not silently treat it as non-advancing (the exact bug
        Task 6 of the deferred-tile-advance-capture plan found and
        deferred)."""
        d0 = Symbol("d0")
        lvl0 = Symbol("_tile_adv_add_lvl0")
        # floor() wrapping is what views.tiling_expr_to_device_expr emits
        # when a level's host-stride step isn't a multiple of the device
        # dim's own stride_map entry; coeff(lvl0) on this expr is 0 via
        # plain sympy .coeff(), which is exactly the bug this task fixes.
        tile_advance_expr = sympy.floor(64 * lvl0)
        tensor = SDSCArgs(
            layout="A",
            dim_order=[d0],
            data_format=_FP16,
            scales={d0: 1},
            strides={d0: 1},
            offsets={d0: 0},
            max_dim_sizes={d0: -1},
            allocation={"hbm": 0x1000},
            start_address=0,
            backGap={},
            arg_index=0,
            device_tile_advance_expr=tile_advance_expr,
        )
        sdsc_spec = SDSCSpec(
            opfunc="add",
            execution_unit="sfp",
            data_format=_FP16,
            num_inputs=1,
            iteration_space={d0: 256},
            num_cores=1,
            work_slices={d0: 1},
            core_id_to_work_slice={d0: Integer(0)},
            padding={},
            layouts={
                "A": {"dim_order": [d0], "stick_dim_order": [d0], "stick_size": [64]}
            },
            args=[tensor],
            constants={},
            coordinate_masking={},
        )
        symbols: list[int] = []
        _, _, affine_strides, _ = generate_sdsc(
            0,
            sdsc_spec,
            symbols,
            symbol_id_offset=0,
            tiled_symbols=[[lvl0]],
        )
        self.assertEqual(len(affine_strides), 1)
        per_level = affine_strides[0]
        self.assertEqual(len(per_level), 1)
        nb = 2  # fp16 byte size
        self.assertEqual(per_level[0].get(lvl0), 64 * nb)


class TestCompileOpSpecTwoTiledSymbols(unittest.TestCase):
    def _make_3d_op_spec(self) -> OpSpec:
        c0 = Symbol("c0")
        c1 = Symbol("c1")
        c2 = Symbol("c2")
        fp16 = _FP16
        # compile_op_spec (superdsc.parse_op_spec) renames the 3 iteration-space
        # symbols, in insertion order, to INPUT_DIM_LABELS[:2] + OUTPUT_DIM_LABELS[:1]
        # == ["mb", "x", "out"] for a 3-dim non-matmul op (constants.py). i.e.
        # c0 -> mb, c1 -> x, c2 -> out. generate_sdsc's per-level affine-stride
        # loop looks up device_tile_advance_expr.coeff(s) using these *renamed*
        # symbols (it receives tiled_symbols already translated through
        # symbol_mapping), so device_tile_advance_expr must be expressed in the
        # renamed space here to produce nonzero strides through this call path.
        mb = Symbol("mb")
        x = Symbol("x")
        # device-element-offset expression for a C-contiguous [2, 4, 64] device
        # layout: offset = mb*(4*64) + x*64 + out. Only the tiled dims (mb, x)
        # need nonzero coefficients here since device_tile_advance_expr.coeff(s)
        # is only consulted for symbols in op_spec.tiled_symbols (translated).
        tile_advance_expr = 4 * 64 * mb + 64 * x
        tensor_in = TensorArg(
            is_input=True,
            arg_index=0,
            device_dtype=fp16,
            device_size=[2, 4, 64],
            device_coordinates=[c0, c1, c2],
            allocation={"hbm": 0x1000},
            device_tile_advance_expr=tile_advance_expr,
        )
        tensor_out = TensorArg(
            is_input=False,
            arg_index=1,
            device_dtype=fp16,
            device_size=[2, 4, 64],
            device_coordinates=[c0, c1, c2],
            allocation={"hbm": 0x2000},
            device_tile_advance_expr=tile_advance_expr,
        )
        iteration_space = {
            c0: (Integer(2), 1),
            c1: (Integer(4), 1),
            c2: (Integer(64), 1),
        }
        return OpSpec(
            op="add",
            is_reduction=False,
            iteration_space=iteration_space,
            core_id_to_work_slice=derive_operation_mapping(iteration_space),
            args=[tensor_in, tensor_out],
            op_info={},
            tiled_symbols=[[c0, c1]],
            # Trip counts for the tiled symbols, taken from iteration_space above
            # (c0's range is 2, c1's range is 4). Used by _create_sdsc_tensors /
            # generate_sdsc to compute each tiled tensor's full pre-tiling extent.
            tiled_symbol_trip_counts={c0: 2, c1: 4},
        )

    def test_two_tiled_symbols_produce_two_stride_entries(self):
        op_spec = self._make_3d_op_spec()
        symbols: list[int] = []
        _, _, affine_strides, _ = compile_op_spec(0, op_spec, symbols)
        # affine_strides[tensor_idx] = list[dict] (per level, outermost first).
        # Both tensors have one tiling level with two symbols.
        # Find tensors with non-empty strides at any level.
        hbm_strides = [
            per_level
            for per_level in affine_strides
            if any(len(d) > 0 for d in per_level)
        ]
        self.assertGreater(len(hbm_strides), 0)
        for per_level in hbm_strides:
            total_strides = sum(len(d) for d in per_level)
            self.assertEqual(total_strides, 2)

    def test_two_tiled_symbols_strides_are_positive(self):
        op_spec = self._make_3d_op_spec()
        symbols: list[int] = []
        _, _, affine_strides, _ = compile_op_spec(0, op_spec, symbols)
        for per_level in affine_strides:
            for level_strides in per_level:
                for sym, stride in level_strides.items():
                    self.assertGreater(stride, 0)

    def test_two_tiled_symbols_strides_match_device_tile_advance_expr(self):
        # Direct before/after value check: the fixture's device_tile_advance_expr
        # is 4*64*mb + 64*x elements for a C-contiguous [2, 4, 64] device layout,
        # so with fp16 (2 bytes/elem) the expected byte strides are
        # mb -> 4*64*2 == 512 and x -> 64*2 == 128, for both tensors' single
        # tiling level.
        op_spec = self._make_3d_op_spec()
        symbols: list[int] = []
        _, _, affine_strides, _ = compile_op_spec(0, op_spec, symbols)
        mb = Symbol("mb")
        x = Symbol("x")
        self.assertEqual(len(affine_strides), 2)
        for per_level in affine_strides:
            self.assertEqual(len(per_level), 1)
            level_strides = per_level[0]
            self.assertEqual(level_strides.get(mb), 512)
            self.assertEqual(level_strides.get(x), 128)


class TestCompileOpSpecSymbolMapping(unittest.TestCase):
    def test_affine_strides_non_empty_for_tiled_op(self):
        op_spec = _make_tiled_op_spec()
        symbols: list[int] = []
        _, _, affine_strides, _ = compile_op_spec(0, op_spec, symbols)
        # affine_strides[tensor_idx] = list[dict] (per level, outermost first).
        has_strides = any(
            any(len(level_d) > 0 for level_d in per_level)
            for per_level in affine_strides
        )
        self.assertTrue(
            has_strides,
            f"Expected non-empty affine_strides; got {affine_strides}.",
        )

    def test_generate_bundle_emits_affine_apply_for_tiled_loop(self):
        op_spec = _make_tiled_op_spec()
        loop = LoopSpec(count=Integer(4), body=[op_spec])
        tmpdir = tempfile.mkdtemp()
        generate_bundle("test_kernel", tmpdir, [loop])

        with open(os.path.join(tmpdir, "bundle.mlir")) as f:
            mlir = f.read()

        self.assertIn("affine.apply", mlir)
        self.assertIn("affine_map", mlir)
        self.assertIn("scf.for", mlir)

    def test_symbol_mapping_preserves_minted_tile_advance_symbols(self):
        """A minted _tile_adv_* symbol must survive parse_op_spec's
        symbol_mapping translation, not be silently dropped -- this is
        the root cause of every tiled op failing past tile 0 in the e2e
        suite (see task-5-report.md's root-cause trace)."""
        op_spec = _make_tiled_op_spec()
        minted = Symbol("_tile_adv_add_lvl0")
        # Minted symbols are, by construction, never members of
        # iteration_space -- they name a loop-nesting level, not a
        # dimension. Swap _make_tiled_op_spec's real-symbol tiled_symbols
        # (c0, which IS in iteration_space) for a minted symbol to exercise
        # exactly the case symbol_mapping used to drop.
        op_spec.tiled_symbols = [[minted]]

        _, symbol_mapping = parse_op_spec(op_spec)

        for level in op_spec.tiled_symbols:
            for sym in level:
                self.assertIn(
                    sym,
                    symbol_mapping,
                    f"Minted symbol {sym} missing from symbol_mapping; it "
                    "will be silently dropped by compile_op_spec's "
                    "tiled_symbols_per_level translation.",
                )

        # compile_op_spec's own translation of tiled_symbols must retain the
        # minted symbol too (as an identity mapping -- Site 1's fix), not
        # just parse_op_spec's returned symbol_mapping dict in isolation.
        symbols: list[int] = []
        compile_op_spec(0, op_spec, symbols)
        tiled_symbols_per_level = [
            [symbol_mapping[s] for s in level if s in symbol_mapping]
            for level in reversed(op_spec.tiled_symbols)
        ]
        self.assertEqual(
            tiled_symbols_per_level,
            [[minted]],
            "compile_op_spec's tiled_symbols_per_level translation dropped "
            f"the minted symbol; got {tiled_symbols_per_level}.",
        )

    def test_sdsc_dim_advance_detects_floor_wrapped_minted_symbol(self):
        """superdsc._create_sdsc_tensors's sdsc_dim_advance computation
        must extract a tile_size from a floor-wrapped minted symbol's
        device_tile_advance_expr, not silently skip it (the same bug
        class as compute_ops.py's _tensor_tiled_by_symbol, in the
        sibling backGap/base-offset computation)."""
        minted = Symbol("_tile_adv_add_lvl0")
        op_spec = _make_tiled_op_spec()
        # _make_tiled_op_spec's own tensor(s) carry device_tile_advance_expr
        # in terms of the real dim symbol (see Task 6's fixture repair in
        # task-6-report.md) -- swap it for a floor-wrapped minted symbol to
        # exercise this task's fix.
        op_spec.tiled_symbols = [[minted]]
        for arg in op_spec.args:
            if arg.device_tile_advance_expr is not None:
                arg.device_tile_advance_expr = sympy.floor(64 * minted)
        symbols: list[int] = []
        # Must not raise, and must not silently produce empty affine_strides.
        _, _, affine_strides, _ = compile_op_spec(0, op_spec, symbols)
        has_strides = any(
            any(len(level_d) > 0 for level_d in per_level)
            for per_level in affine_strides
        )
        self.assertTrue(
            has_strides,
            f"Expected non-empty affine_strides; got {affine_strides}.",
        )
        # NOTE: affine_strides above is computed entirely by
        # compute_ops.generate_sdsc (already fixed independently in the
        # prior commit) and does not depend on this task's superdsc.py
        # line -- _create_sdsc_tensors's sdsc_dim_advance dict is keyed by
        # symbol_mapping[sym], and with a *minted* tiled symbol that key is
        # the minted symbol itself, never a device dim in dim_order, so the
        # `dim in sdsc_dim_advance` branch this task's fix feeds is
        # structurally unreachable for this fixture shape (confirmed by
        # running this exact assertion with the pre-fix `.coeff(sym)` --
        # it still passes). See
        # test_sdsc_dim_advance_backgap_uses_floor_wrapped_coefficient
        # below for a fixture that actually distinguishes the two.

    def test_sdsc_dim_advance_backgap_uses_floor_wrapped_coefficient(self):
        """Direct regression test for the superdsc.py line this task fixes.

        _create_sdsc_tensors's sdsc_dim_advance branch (~line 448) is only
        consulted when `dim in sdsc_dim_advance`, which requires
        symbol_mapping[sym] to equal an actual device dim in dim_order --
        true for a *real* tiled dim symbol (e.g. "out"), never for a
        minted level symbol (see the note in the test above). It is also
        only observable in the emitted SDSC (via backGapCore_) when the
        tile is a genuine sub-slice of a larger extent, i.e.
        supertile_count = tiled_symbol_trip_counts[sym] > 1 and the
        tensor's device_size exceeds one tile along that dim -- this
        fixture sets both up explicitly (device_size doubled to 128,
        trip count 2), unlike _make_tiled_op_spec's default (trip count 1,
        no supertile). With a floor-wrapped device_tile_advance_expr on
        "out" and the buggy plain `.coeff()`, the coefficient silently
        comes back 0, sdsc_dim_advance stays empty, and backGapCore_ is
        omitted entirely from the SDSC JSON -- a silently wrong (missing)
        base-offset/backGap for every tile past the first.
        """
        out = Symbol("out")
        op_spec = _make_tiled_op_spec()
        op_spec.tiled_symbols = [[out]]
        op_spec.tiled_symbol_trip_counts = {out: 2}
        for arg in op_spec.args:
            # Double the stick-dim device_size so the tile (64 elements,
            # from device_tile_advance_expr below) is half the full
            # extent -- i.e. dev_dim_size (128) > it_dim_size (64),
            # the condition that makes backGap/offsets nonempty.
            arg.device_size = [2, 128]
            if arg.device_tile_advance_expr is not None:
                arg.device_tile_advance_expr = sympy.floor(64 * out)
        symbols: list[int] = []
        sdsc_json, _, _, _ = compile_op_spec(0, op_spec, symbols)
        found_backgap = False
        for entry in sdsc_json.values():
            for dsc in entry.get("dscs_", []):
                for op_dsc in dsc.values():
                    for node in op_dsc.get("scheduleTree_", []):
                        back_gap = node.get("backGapCore_", {})
                        if "out" in back_gap:
                            found_backgap = True
                            self.assertEqual(
                                back_gap["out"].get("-1"),
                                "128",
                                f"Expected backGapCore_['out']['-1'] == "
                                f"'128' (dev_dim_size - it_dim_size = "
                                f"128 - 64 = 64 elements = 128 bytes at "
                                f"2 bytes/elem); got {back_gap}.",
                            )
        self.assertTrue(
            found_backgap,
            "Expected backGapCore_['out'] present in the emitted SDSC JSON "
            "-- its absence means sdsc_dim_advance was silently left empty "
            f"by a floor-wrapped coefficient extraction bug; got {sdsc_json}.",
        )


# ===========================================================================
# 5. generate_bundle MLIR output
# ===========================================================================


class TestGenerateBundleMlir(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.patch = patch(
            "torch_spyre._inductor.codegen.bundle.compile_op_spec",
            side_effect=_fake_compile_op_spec,
        )
        self.patch.start()

    def tearDown(self):
        self.patch.stop()

    def _bundle(self, specs):
        generate_bundle("test_kernel", self.tmpdir, specs)
        return _read_mlir(self.tmpdir)

    def test_flat_ops_no_loop(self):
        a, b = _make_minimal_op_spec("a"), _make_minimal_op_spec("b")
        mlir = self._bundle([a, b])
        self.assertIn("sdscbundle.sdsc_execute", mlir)
        self.assertNotIn("scf.for", mlir)
        self.assertNotIn("arith.constant", mlir)
        self.assertEqual(mlir.count("sdsc_execute"), 2)

    def test_single_loop_emits_scf_for(self):
        a, b = _make_minimal_op_spec("a"), _make_minimal_op_spec("b")
        loop = LoopSpec(count=Integer(4), body=[a, b])
        mlir = self._bundle([loop])
        self.assertIn("scf.for", mlir)
        self.assertIn("arith.constant 4 : index", mlir)
        self.assertIn("%c0", mlir)
        self.assertIn("%c1", mlir)
        self.assertEqual(mlir.count("sdsc_execute"), 2)

    def test_single_loop_structure(self):
        a = _make_minimal_op_spec("a")
        loop = LoopSpec(count=Integer(3), body=[a])
        mlir = self._bundle([loop])
        for_pos = mlir.index("scf.for")
        exec_pos = mlir.index("sdsc_execute")
        close_pos = mlir.rindex("}")
        self.assertLess(for_pos, exec_pos)
        self.assertLess(exec_pos, close_pos)

    def test_flat_op_before_and_after_loop(self):
        before = _make_minimal_op_spec("before")
        body = _make_minimal_op_spec("body")
        after = _make_minimal_op_spec("after")
        loop = LoopSpec(count=Integer(2), body=[body])
        mlir = self._bundle([before, loop, after])
        self.assertIn("scf.for", mlir)
        self.assertEqual(mlir.count("sdsc_execute"), 3)

    def test_nested_loops(self):
        a = _make_minimal_op_spec("a")
        b = _make_minimal_op_spec("b")
        inner = LoopSpec(count=Integer(2), body=[b])
        outer = LoopSpec(count=Integer(4), body=[a, inner])
        mlir = self._bundle([outer])
        self.assertEqual(mlir.count("scf.for"), 2)
        self.assertIn("arith.constant 4 : index", mlir)
        self.assertIn("arith.constant 2 : index", mlir)
        self.assertEqual(mlir.count("sdsc_execute"), 2)
        outer_pos = mlir.index("scf.for")
        inner_pos = mlir.index("scf.for", outer_pos + 1)
        self.assertLess(outer_pos, inner_pos)

    def test_sdsc_json_files_written_depth_first(self):
        a = _make_minimal_op_spec("a")
        b = _make_minimal_op_spec("b")
        loop = LoopSpec(count=Integer(2), body=[a, b])
        generate_bundle("test_kernel", self.tmpdir, [loop])
        written = sorted(f for f in os.listdir(self.tmpdir) if f.endswith(".json"))
        self.assertEqual(len(written), 2)

    def test_empty_specs_writes_minimal_bundle(self):
        mlir = self._bundle([])
        self.assertIn("func.func @sdsc_bundle", mlir)
        self.assertIn("return", mlir)
        self.assertNotIn("sdsc_execute", mlir)
        self.assertNotIn("scf.for", mlir)

    def test_symbolic_count_raises(self):
        k = Symbol("K")
        a = _make_minimal_op_spec("a")
        loop = LoopSpec(count=k, body=[a])
        with self.assertRaises(Unsupported):
            self._bundle([loop])


class TestFindUnimplemented(unittest.TestCase):
    def test_no_unimplemented(self):
        from torch_spyre._inductor.op_spec import find_unimplemented

        a = _make_minimal_op_spec("a")
        self.assertIsNone(find_unimplemented([a]))

    def test_flat_unimplemented(self):
        from torch_spyre._inductor.op_spec import find_unimplemented

        unimp = UnimplementedOp(op="missing")
        a = _make_minimal_op_spec("a")
        result = find_unimplemented([a, unimp])
        self.assertIs(result, unimp)

    def test_unimplemented_inside_loop(self):
        from torch_spyre._inductor.op_spec import find_unimplemented

        unimp = UnimplementedOp(op="missing")
        loop = LoopSpec(count=Integer(4), body=[unimp])
        result = find_unimplemented([loop])
        self.assertIs(result, unimp)

    def test_unimplemented_in_nested_loop(self):
        from torch_spyre._inductor.op_spec import find_unimplemented

        unimp = UnimplementedOp(op="missing")
        inner = LoopSpec(count=Integer(2), body=[unimp])
        outer = LoopSpec(count=Integer(4), body=[inner])
        result = find_unimplemented([outer])
        self.assertIs(result, unimp)

    def test_returns_first_found(self):
        from torch_spyre._inductor.op_spec import find_unimplemented

        u1 = UnimplementedOp(op="first")
        u2 = UnimplementedOp(op="second")
        result = find_unimplemented([u1, u2])
        self.assertIs(result, u1)


class TestGenerateBundleMlirSnapshot(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.patch = patch(
            "torch_spyre._inductor.codegen.bundle.compile_op_spec",
            side_effect=_fake_compile_op_spec,
        )
        self.patch.start()

    def tearDown(self):
        self.patch.stop()

    def _bundle(self, specs):
        generate_bundle("test_kernel", self.tmpdir, specs)
        return _read_mlir(self.tmpdir)

    def test_single_loop_snapshot(self):
        a = _make_minimal_op_spec("a")
        loop = LoopSpec(count=Integer(8), body=[a])
        mlir = self._bundle([loop])
        expected = (
            "module {\n"
            "\tfunc.func @sdsc_bundle() {\n"
            "\t\t%c0 = arith.constant 0 : index\n"
            "\t\t%c1 = arith.constant 1 : index\n"
            "\t\t%loop_bound_0 = arith.constant 8 : index\n"
            "\t\tscf.for %i_0 = %c0 to %loop_bound_0 step %c1 {\n"
            '\t\t\tsdscbundle.sdsc_execute () {sdsc_filename="sdsc_0.json", "symbol_ids"=[]}\n'
            "\t\t}\n"
            "\t\treturn\n"
            "\t}\n"
            "}\n"
        )
        self.assertEqual(mlir, expected)

    def test_flat_snapshot(self):
        a = _make_minimal_op_spec("a")
        mlir = self._bundle([a])
        expected = (
            "module {\n"
            "\tfunc.func @sdsc_bundle() {\n"
            '\t\tsdscbundle.sdsc_execute () {sdsc_filename="sdsc_0.json", "symbol_ids"=[]}\n'
            "\t\treturn\n"
            "\t}\n"
            "}\n"
        )
        self.assertEqual(mlir, expected)


class TestGenerateBundleMlirWithAffineStrides(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self._s = Symbol("s")

    def _bundle(self, specs, fake_compile):
        with patch(
            "torch_spyre._inductor.codegen.bundle.compile_op_spec",
            side_effect=fake_compile,
        ):
            generate_bundle(
                "test_kernel",
                self.tmpdir,
                specs,
            )
        return _read_mlir(self.tmpdir)

    def test_tiled_tensor_emits_affine_apply(self):
        s = self._s
        stride = 16384

        def fake_compile(idx, op_spec, symbols, symbol_id_offset=0):
            sym_id = -(symbol_id_offset + 1)
            symbols.append(0x1000)
            # affine_strides: list[list[dict]] — one tensor, one level, one stride.
            return _make_tiled_json(idx, sym_id), [0x1000], [[{s: stride}]], []

        op = _make_minimal_op_spec("a")
        op.tiled_symbols = [[s]]
        loop = LoopSpec(count=Integer(4), body=[op])
        mlir = self._bundle([loop], fake_compile)

        self.assertIn("affine_map", mlir)
        self.assertIn(str(stride), mlir)
        self.assertIn("affine.apply", mlir)
        self.assertIn("%addr_0", mlir)
        self.assertIn(
            'sdscbundle.sdsc_execute (%addr_0) {sdsc_filename="sdsc_0.json"', mlir
        )
        self.assertIn('"symbol_ids"=[-1]', mlir)

    def test_non_tiled_tensor_in_loop_no_affine_apply(self):
        def fake_compile(idx, op_spec, symbols, symbol_id_offset=0):
            sym_id = -(symbol_id_offset + 1)
            symbols.append(0x2000)
            return _make_tiled_json(idx, sym_id), [0x2000], [[{}]], []

        op = _make_minimal_op_spec("b")
        loop = LoopSpec(count=Integer(2), body=[op])
        mlir = self._bundle([loop], fake_compile)

        self.assertNotIn("affine.apply", mlir)
        self.assertNotIn("affine_map", mlir)
        self.assertIn("%sym_1", mlir)
        self.assertIn("sdscbundle.sdsc_execute (%sym_1)", mlir)

    def test_affine_map_stride_at_module_level(self):
        s = self._s
        stride = 8192

        def fake_compile(idx, op_spec, symbols, symbol_id_offset=0):
            sym_id = -(symbol_id_offset + 1)
            symbols.append(0x3000)
            return _make_tiled_json(idx, sym_id), [0x3000], [[{s: stride}]], []

        op = _make_minimal_op_spec("c")
        op.tiled_symbols = [[s]]
        loop = LoopSpec(count=Integer(4), body=[op])
        mlir = self._bundle([loop], fake_compile)

        map_pos = mlir.index("affine_map")
        module_pos = mlir.index("module {")
        self.assertLess(map_pos, module_pos)

    def test_affine_apply_inside_scf_for(self):
        s = self._s

        def fake_compile(idx, op_spec, symbols, symbol_id_offset=0):
            sym_id = -(symbol_id_offset + 1)
            symbols.append(0x4000)
            return _make_tiled_json(idx, sym_id), [0x4000], [[{s: 512}]], []

        op = _make_minimal_op_spec("d")
        op.tiled_symbols = [[s]]
        loop = LoopSpec(count=Integer(4), body=[op])
        mlir = self._bundle([loop], fake_compile)

        for_pos = mlir.index("scf.for")
        apply_pos = mlir.index("affine.apply")
        execute_pos = mlir.index("sdsc_execute")
        self.assertLess(for_pos, apply_pos)
        self.assertLess(apply_pos, execute_pos)

    def test_tiled_snapshot(self):
        s = self._s

        def fake_compile(idx, op_spec, symbols, symbol_id_offset=0):
            sym_id = -(symbol_id_offset + 1)
            symbols.append(0x1000)
            return _make_tiled_json(idx, sym_id), [0x1000], [[{s: 256}]], []

        op = _make_minimal_op_spec("a")
        op.tiled_symbols = [[s]]
        loop = LoopSpec(count=Integer(4), body=[op])
        mlir = self._bundle([loop], fake_compile)

        expected = (
            "#map_0 = affine_map<(d0)[s0] -> (s0 + 256*d0)>\n"
            "module {\n"
            "\tfunc.func @sdsc_bundle() {\n"
            "\t\t%c0 = arith.constant 0 : index\n"
            "\t\t%c1 = arith.constant 1 : index\n"
            "\t\t%loop_bound_0 = arith.constant 4 : index\n"
            "\t\t%sym_1 = arith.constant 4096 : index\n"
            "\t\tscf.for %i_0 = %c0 to %loop_bound_0 step %c1 {\n"
            "\t\t\t%addr_0 = affine.apply #map_0(%i_0)[%sym_1]\n"
            '\t\t\tsdscbundle.sdsc_execute (%addr_0) {sdsc_filename="sdsc_0.json",'
            ' "symbol_ids"=[-1]}\n'
            "\t\t}\n"
            "\t\treturn\n"
            "\t}\n"
            "}\n"
        )
        self.assertEqual(mlir, expected)

    def test_tiled_snapshot_via_device_tile_advance_expr(self):
        # Same MLIR shape as test_tiled_snapshot above, but exercises the real
        # (unmocked) compile_op_spec -> _create_sdsc_tensors -> generate_sdsc
        # pipeline via device_tile_advance_expr + tiled_symbol_trip_counts,
        # instead of stubbing compile_op_spec's return value directly.
        #
        # compile_op_spec (superdsc.parse_op_spec) renames the sole
        # iteration-space symbol c0 to OUTPUT_DIM_LABELS[0] == "out" for this
        # 1-dim non-matmul op (constants.py), so device_tile_advance_expr must
        # be expressed in terms of "out" (see
        # TestCompileOpSpecTwoTiledSymbols._make_3d_op_spec for the same
        # renaming rule with a worked multi-dim example). device_size=[2, 64]
        # with device_coordinates=[0, c0] and a device_tile_advance_expr of
        # 64*out (elements) gives a byte stride of 64*2 == 128 at fp16.
        c0 = Symbol("c0")
        out = Symbol("out")
        tensor_in0 = TensorArg(
            is_input=True,
            arg_index=0,
            device_dtype=_FP16,
            device_size=[2, 64],
            device_coordinates=[Integer(0), c0],
            allocation={"hbm": 0x1000},
            device_tile_advance_expr=64 * out,
        )
        tensor_in1 = TensorArg(
            is_input=True,
            arg_index=1,
            device_dtype=_FP16,
            device_size=[2, 64],
            device_coordinates=[Integer(0), c0],
            allocation={"hbm": 0x2000},
            device_tile_advance_expr=64 * out,
        )
        tensor_out = TensorArg(
            is_input=False,
            arg_index=2,
            device_dtype=_FP16,
            device_size=[2, 64],
            device_coordinates=[Integer(0), c0],
            allocation={"hbm": 0x3000},
            device_tile_advance_expr=64 * out,
        )
        iteration_space = {c0: (Integer(128), 1)}
        op = OpSpec(
            op="add",
            is_reduction=False,
            iteration_space=iteration_space,
            core_id_to_work_slice=derive_operation_mapping(iteration_space),
            args=[tensor_in0, tensor_in1, tensor_out],
            op_info={},
            tiled_symbols=[[c0]],
            tiled_symbol_trip_counts={c0: 128},
        )
        loop = LoopSpec(count=Integer(4), body=[op])
        generate_bundle("test_kernel", self.tmpdir, [loop])
        mlir = _read_mlir(self.tmpdir)

        # Verify the MLIR references all three args and uses affine maps
        # for tile advancement.
        self.assertIn("arg_0_base_addr", mlir)
        self.assertIn("arg_1_base_addr", mlir)
        self.assertIn("arg_2_base_addr", mlir)
        self.assertIn("scf.for", mlir)
        self.assertIn("affine.apply", mlir)


class TestGenerateBundleNestedTiling(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.s0 = Symbol("s0")
        self.s1 = Symbol("s1")

    def _bundle(self, specs, fake_compile):
        with patch(
            "torch_spyre._inductor.codegen.bundle.compile_op_spec",
            side_effect=fake_compile,
        ):
            generate_bundle(
                "test_kernel",
                self.tmpdir,
                specs,
            )
        return _read_mlir(self.tmpdir)

    def _fake_compile_two_strides(self, outer_stride, inner_stride):
        s0, s1 = self.s0, self.s1

        def fake_compile(idx, op_spec, symbols, symbol_id_offset=0):
            sym_id = -(symbol_id_offset + 1)
            symbols.append(0x1000)
            # per_level_strides: outermost-first. Level 0 (outer) has s0 stride,
            # level 1 (inner) has s1 stride.  One tensor, two levels.
            return (
                _make_tiled_json(idx, sym_id),
                [0x1000],
                [[{s0: outer_stride}, {s1: inner_stride}]],
                [],
            )

        return fake_compile

    def test_nested_loop_emits_two_scf_for(self):
        op = _make_minimal_op_spec("add")
        inner = LoopSpec(count=Integer(2), body=[op])
        outer = LoopSpec(count=Integer(4), body=[inner])
        mlir = self._bundle(
            [outer], self._fake_compile_two_strides(outer_stride=512, inner_stride=64)
        )
        self.assertEqual(mlir.count("scf.for"), 2)

    def test_nested_tiling_emits_2d_affine_map(self):
        op = _make_minimal_op_spec("add")
        inner = LoopSpec(count=Integer(2), body=[op])
        outer = LoopSpec(count=Integer(4), body=[inner])
        mlir = self._bundle(
            [outer], self._fake_compile_two_strides(outer_stride=512, inner_stride=64)
        )
        self.assertIn("affine_map<(d0, d1)[s0]", mlir)
        self.assertIn("512*d0", mlir)
        self.assertIn("64*d1", mlir)

    def test_nested_tiling_affine_apply_uses_both_loop_vars(self):
        op = _make_minimal_op_spec("add")
        inner = LoopSpec(count=Integer(2), body=[op])
        outer = LoopSpec(count=Integer(4), body=[inner])
        mlir = self._bundle(
            [outer], self._fake_compile_two_strides(outer_stride=512, inner_stride=64)
        )
        self.assertIn("affine.apply", mlir)
        apply_line = next(line for line in mlir.splitlines() if "affine.apply" in line)
        self.assertIn("%i_0", apply_line)
        self.assertIn("%i_1", apply_line)

    def test_nested_tiling_snapshot(self):
        op = _make_minimal_op_spec("add")
        inner = LoopSpec(count=Integer(2), body=[op])
        outer = LoopSpec(count=Integer(4), body=[inner])
        mlir = self._bundle(
            [outer], self._fake_compile_two_strides(outer_stride=512, inner_stride=64)
        )
        expected = (
            "#map_0 = affine_map<(d0, d1)[s0] -> (s0 + 512*d0 + 64*d1)>\n"
            "module {\n"
            "\tfunc.func @sdsc_bundle() {\n"
            "\t\t%c0 = arith.constant 0 : index\n"
            "\t\t%c1 = arith.constant 1 : index\n"
            "\t\t%loop_bound_0 = arith.constant 4 : index\n"
            "\t\t%loop_bound_1 = arith.constant 2 : index\n"
            "\t\t%sym_1 = arith.constant 4096 : index\n"
            "\t\tscf.for %i_0 = %c0 to %loop_bound_0 step %c1 {\n"
            "\t\t\tscf.for %i_1 = %c0 to %loop_bound_1 step %c1 {\n"
            "\t\t\t\t%addr_0 = affine.apply #map_0(%i_0, %i_1)[%sym_1]\n"
            '\t\t\t\tsdscbundle.sdsc_execute (%addr_0) {sdsc_filename="sdsc_0.json",'
            ' "symbol_ids"=[-1]}\n'
            "\t\t\t}\n"
            "\t\t}\n"
            "\t\treturn\n"
            "\t}\n"
            "}\n"
        )
        self.assertEqual(mlir, expected)


class TestGenerateBundleAffineLoopPath(unittest.TestCase):
    """Verify affine-map correctness for the scf.for / affine.apply path.

    Key invariants:
      - ops tiled only by the inner loop var emit affine.apply with that var only
      - ops not tiled (fixed address, no advancing dims) emit no affine.apply
      - the copy op (outer-B tiled) emits affine.apply with the outer loop var
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self._s = Symbol("s")
        self._c_k = Symbol("c_k")
        self._c_b = Symbol("c_b")

    def _bundle(self, specs, fake_compile):
        with config.patch({"sdsc_cache": False}):
            with patch(
                "torch_spyre._inductor.codegen.bundle.compile_op_spec",
                side_effect=fake_compile,
            ):
                generate_bundle(
                    "test_kernel",
                    self.tmpdir,
                    specs,
                )
        return _read_mlir(self.tmpdir)

    # --- Group 1: flat row-tiling ---

    def test_flat_loop_tiled_tensor_emits_affine_apply(self):
        s = self._s

        def fake(idx, op_spec, symbols, symbol_id_offset=0):
            sym_id = -(symbol_id_offset + 1)
            symbols.append(0x1000)
            # One tensor, one level (the enclosing loop), one stride.
            return _make_tiled_json(idx, sym_id), [0x1000], [[{s: 256}]], []

        op = _make_minimal_op_spec("a")
        loop = LoopSpec(count=Integer(4), body=[op])
        mlir = self._bundle([loop], fake)

        self.assertIn("affine_map", mlir)
        self.assertIn("affine.apply", mlir)
        self.assertIn("256", mlir)

    def test_flat_loop_non_tiled_tensor_no_affine_apply(self):
        def fake(idx, op_spec, symbols, symbol_id_offset=0):
            sym_id = -(symbol_id_offset + 1)
            symbols.append(0x2000)
            return _make_tiled_json(idx, sym_id), [0x2000], [[{}]], []

        op = _make_minimal_op_spec("b")
        loop = LoopSpec(count=Integer(4), body=[op])
        mlir = self._bundle([loop], fake)

        self.assertNotIn("affine_map", mlir)
        self.assertNotIn("affine.apply", mlir)
        self.assertIn("%sym_1", mlir)

    def test_flat_loop_snapshot(self):
        s = self._s

        def fake(idx, op_spec, symbols, symbol_id_offset=0):
            sym_id = -(symbol_id_offset + 1)
            symbols.append(0x1000)
            return _make_tiled_json(idx, sym_id), [0x1000], [[{s: 256}]], []

        op = _make_minimal_op_spec("a")
        loop = LoopSpec(count=Integer(4), body=[op])
        mlir = self._bundle([loop], fake)

        expected = (
            "#map_0 = affine_map<(d0)[s0] -> (s0 + 256*d0)>\n"
            "module {\n"
            "\tfunc.func @sdsc_bundle() {\n"
            "\t\t%c0 = arith.constant 0 : index\n"
            "\t\t%c1 = arith.constant 1 : index\n"
            "\t\t%loop_bound_0 = arith.constant 4 : index\n"
            "\t\t%sym_1 = arith.constant 4096 : index\n"
            "\t\tscf.for %i_0 = %c0 to %loop_bound_0 step %c1 {\n"
            "\t\t\t%addr_0 = affine.apply #map_0(%i_0)[%sym_1]\n"
            '\t\t\tsdscbundle.sdsc_execute (%addr_0) {sdsc_filename="sdsc_0.json",'
            ' "symbol_ids"=[-1]}\n'
            "\t\t}\n"
            "\t\treturn\n"
            "\t}\n"
            "}\n"
        )
        self.assertEqual(mlir, expected)

    # --- Group 2: nested outer-B + inner-K reduction ---
    #
    # Strides match the geometry previously verified against the deleted
    # flat-unroll path's TestNestedReductionUnroll:
    #   k_input: device_size=[2,64,64]; device_stride[0]=prod([64,64])=4096
    #     128 K-elems/tile → 2 sticks; byte_stride = (128//64)*4096*2 = 16384
    #   accum_buf: device_size=[1,2,64]; device_stride[1]=prod([64])=64
    #     2 batches/tile; byte_stride = 2*64*2 = 256
    # Only K_STRIDE appears in the affine map (accum_buf not tiled on K).

    _GRP2_K_STRIDE = 16384  # (128//64) * prod([64,64]) * 2

    def _fake_nested_reduction(self, k_stride):
        c_k = self._c_k
        call_count = [0]

        def fake(idx, op_spec, symbols, symbol_id_offset=0):
            i = call_count[0]
            call_count[0] += 1
            sym_id = -(symbol_id_offset + 1)
            symbols.append(0x1000 * (i + 1))
            if i == 0:
                # bmm: tiled on inner K var only (level 1 in outer>inner nesting).
                # per_level_strides: outermost first — outer has no K stride, inner has it.
                return (
                    _make_tiled_json(idx, sym_id),
                    [0x1000],
                    [[{}, {c_k: k_stride}]],
                    [],
                )
            else:
                # combine: accum_buf not tiled on K at any level.
                return _make_tiled_json(idx, sym_id), [0x2000], [[{}, {}]], []

        return fake

    def _make_nested_reduction_specs(self):
        bmm = _make_minimal_op_spec("batchmatmul")
        combine = _make_minimal_op_spec("add")
        inner = LoopSpec(count=Integer(4), body=[bmm, combine])
        outer = LoopSpec(count=Integer(2), body=[inner])
        return [outer]

    def test_nested_reduction_bmm_emits_affine_apply(self):
        mlir = self._bundle(
            self._make_nested_reduction_specs(),
            self._fake_nested_reduction(self._GRP2_K_STRIDE),
        )
        self.assertIn("affine.apply", mlir)
        self.assertIn(str(self._GRP2_K_STRIDE), mlir)

    def test_nested_reduction_combine_no_affine_apply(self):
        """combine's accum_buf (not tiled on K) must not get an affine.apply."""
        mlir = self._bundle(
            self._make_nested_reduction_specs(),
            self._fake_nested_reduction(self._GRP2_K_STRIDE),
        )
        # Only one affine.apply (for the bmm); the combine uses %sym_2 directly.
        self.assertEqual(mlir.count("affine.apply"), 1)
        execute_lines = [ln for ln in mlir.splitlines() if "sdsc_execute" in ln]
        combine_line = execute_lines[1]
        self.assertIn("%sym_2", combine_line)
        self.assertNotIn("addr", combine_line)

    def test_nested_reduction_loop_structure(self):
        mlir = self._bundle(
            self._make_nested_reduction_specs(),
            self._fake_nested_reduction(self._GRP2_K_STRIDE),
        )
        self.assertEqual(mlir.count("scf.for"), 2)

    def test_nested_reduction_snapshot(self):
        mlir = self._bundle(
            self._make_nested_reduction_specs(),
            self._fake_nested_reduction(self._GRP2_K_STRIDE),
        )
        expected = (
            f"#map_0 = affine_map<(d0)[s0] -> (s0 + {self._GRP2_K_STRIDE}*d0)>\n"
            "module {\n"
            "\tfunc.func @sdsc_bundle() {\n"
            "\t\t%c0 = arith.constant 0 : index\n"
            "\t\t%c1 = arith.constant 1 : index\n"
            "\t\t%loop_bound_0 = arith.constant 2 : index\n"
            "\t\t%loop_bound_1 = arith.constant 4 : index\n"
            "\t\t%sym_1 = arith.constant 4096 : index\n"
            "\t\t%sym_2 = arith.constant 8192 : index\n"
            "\t\tscf.for %i_0 = %c0 to %loop_bound_0 step %c1 {\n"
            "\t\t\tscf.for %i_1 = %c0 to %loop_bound_1 step %c1 {\n"
            "\t\t\t\t%addr_0 = affine.apply #map_0(%i_1)[%sym_1]\n"
            '\t\t\t\tsdscbundle.sdsc_execute (%addr_0) {sdsc_filename="sdsc_0.json",'
            ' "symbol_ids"=[-1]}\n'
            '\t\t\t\tsdscbundle.sdsc_execute (%sym_2) {sdsc_filename="sdsc_1.json",'
            ' "symbol_ids"=[-2]}\n'
            "\t\t\t}\n"
            "\t\t}\n"
            "\t\treturn\n"
            "\t}\n"
            "}\n"
        )
        self.assertEqual(mlir, expected)

    # --- Group 3: tile-accum copy pattern ---
    #
    # Strides match the geometry previously verified against the deleted
    # flat-unroll path's TestNestedReductionTileAccum:
    #   bmm K-input: same geometry as Group 2 → K_STRIDE = 16384
    #   accum_full (copy output): device_size=[1,128,32]
    #     device_stride[0]=prod([128,32])=4096; 1 tile advances c_b by 1
    #     byte_stride = 1 * 4096 * 2 = 8192  (_OUTER_TILE_STRIDE_BYTES)

    _GRP3_K_STRIDE = 16384  # (128//64) * prod([64,64]) * 2
    _GRP3_B_STRIDE = 8192  # 1 * prod([128,32]) * 2

    def _fake_tile_accum(self, k_stride, b_stride):
        c_k, c_b = self._c_k, self._c_b
        call_count = [0]

        def fake(idx, op_spec, symbols, symbol_id_offset=0):
            i = call_count[0]
            call_count[0] += 1
            sym_id = -(symbol_id_offset + 1)
            symbols.append(0x1000 * (i + 1))
            if i == 0:
                # fill: inside outer loop only, not tiled.
                return _make_tiled_json(idx, sym_id), [0x1000], [[{}]], []
            elif i == 1:
                # bmm: inside outer>inner; K-input tiled at inner level (level 1).
                return (
                    _make_tiled_json(idx, sym_id),
                    [0x2000],
                    [[{}, {c_k: k_stride}]],
                    [],
                )
            elif i == 2:
                # combine: inside outer>inner, accum_tile address fixed, not tiled.
                return _make_tiled_json(idx, sym_id), [0x3000], [[{}, {}]], []
            else:
                # copy: inside outer loop only; accum_full tiled at outer level (level 0).
                return _make_tiled_json(idx, sym_id), [0x4000], [[{c_b: b_stride}]], []

        return fake

    def _make_tile_accum_specs(self):
        fill = _make_minimal_op_spec("fill")
        bmm = _make_minimal_op_spec("batchmatmul")
        combine = _make_minimal_op_spec("add")
        copy = _make_minimal_op_spec("copy")
        inner = LoopSpec(count=Integer(4), body=[bmm, combine])
        outer = LoopSpec(count=Integer(2), body=[fill, inner, copy])
        return [outer]

    def test_tile_accum_copy_advances_per_outer_tile(self):
        """copy op (tiled on outer B) emits affine.apply with outer loop var %i_0."""
        mlir = self._bundle(
            self._make_tile_accum_specs(),
            self._fake_tile_accum(self._GRP3_K_STRIDE, self._GRP3_B_STRIDE),
        )
        apply_lines = [ln for ln in mlir.splitlines() if "affine.apply" in ln]
        # bmm uses %i_1 (inner K); copy uses %i_0 (outer B)
        self.assertTrue(
            any("%i_1" in ln for ln in apply_lines),
            "Expected bmm affine.apply to use inner loop var %i_1",
        )
        self.assertTrue(
            any("%i_0" in ln and "%i_1" not in ln for ln in apply_lines),
            "Expected copy affine.apply to use only outer loop var %i_0",
        )

    def test_tile_accum_fill_no_affine_apply(self):
        """fill op (fixed, non-advancing output) must not get an affine.apply."""
        mlir = self._bundle(
            self._make_tile_accum_specs(),
            self._fake_tile_accum(self._GRP3_K_STRIDE, self._GRP3_B_STRIDE),
        )
        execute_lines = [ln for ln in mlir.splitlines() if "sdsc_execute" in ln]
        # fill is the first sdsc_execute inside the outer loop
        fill_line = execute_lines[0]
        self.assertIn("%sym_1", fill_line)
        self.assertNotIn("addr", fill_line)

    def test_tile_accum_snapshot(self):
        mlir = self._bundle(
            self._make_tile_accum_specs(),
            self._fake_tile_accum(self._GRP3_K_STRIDE, self._GRP3_B_STRIDE),
        )
        expected = (
            f"#map_0 = affine_map<(d0)[s0] -> (s0 + {self._GRP3_K_STRIDE}*d0)>\n"
            f"#map_1 = affine_map<(d0)[s0] -> (s0 + {self._GRP3_B_STRIDE}*d0)>\n"
            "module {\n"
            "\tfunc.func @sdsc_bundle() {\n"
            "\t\t%c0 = arith.constant 0 : index\n"
            "\t\t%c1 = arith.constant 1 : index\n"
            "\t\t%loop_bound_0 = arith.constant 2 : index\n"
            "\t\t%loop_bound_1 = arith.constant 4 : index\n"
            "\t\t%sym_1 = arith.constant 4096 : index\n"
            "\t\t%sym_2 = arith.constant 8192 : index\n"
            "\t\t%sym_3 = arith.constant 12288 : index\n"
            "\t\t%sym_4 = arith.constant 16384 : index\n"
            "\t\tscf.for %i_0 = %c0 to %loop_bound_0 step %c1 {\n"
            '\t\t\tsdscbundle.sdsc_execute (%sym_1) {sdsc_filename="sdsc_0.json",'
            ' "symbol_ids"=[-1]}\n'
            "\t\t\tscf.for %i_1 = %c0 to %loop_bound_1 step %c1 {\n"
            "\t\t\t\t%addr_0 = affine.apply #map_0(%i_1)[%sym_2]\n"
            '\t\t\t\tsdscbundle.sdsc_execute (%addr_0) {sdsc_filename="sdsc_1.json",'
            ' "symbol_ids"=[-2]}\n'
            '\t\t\t\tsdscbundle.sdsc_execute (%sym_3) {sdsc_filename="sdsc_2.json",'
            ' "symbol_ids"=[-3]}\n'
            "\t\t\t}\n"
            "\t\t\t%addr_1 = affine.apply #map_1(%i_0)[%sym_4]\n"
            '\t\t\tsdscbundle.sdsc_execute (%addr_1) {sdsc_filename="sdsc_3.json",'
            ' "symbol_ids"=[-4]}\n'
            "\t\t}\n"
            "\t\treturn\n"
            "\t}\n"
            "}\n"
        )
        self.assertEqual(mlir, expected)

    # --- Group 4: two-tensor op — one tiled, one not ---
    #
    # Directly exercises per_tensor_lv_indices[tensor_idx] for both tensor_idx=0
    # (tiled, non-empty index list) and tensor_idx=1 (non-tiled, empty list).
    # Uses a single flat loop so the setup stays minimal.

    def test_two_tensor_op_only_tiled_tensor_gets_affine_apply(self):
        """Op with two tensors: first tiled (affine.apply), second not (sym direct)."""
        s = self._s

        def _make_two_tensor_json(idx, sym_id0, sym_id1):
            return {
                f"{idx}_mm": {
                    "numCoresUsed_": 1,
                    "dscs_": [
                        {
                            "mm": {
                                "scheduleTree_": [
                                    {
                                        "component_": "hbm",
                                        "startAddressCoreCorelet_": {
                                            "data_": {"[0, 0, 0]": str(sym_id0)}
                                        },
                                    },
                                    {
                                        "component_": "hbm",
                                        "startAddressCoreCorelet_": {
                                            "data_": {"[0, 0, 0]": str(sym_id1)}
                                        },
                                    },
                                ]
                            }
                        }
                    ],
                }
            }

        def fake(idx, op_spec, symbols, symbol_id_offset=0):
            sid0 = -(symbol_id_offset + 1)
            sid1 = -(symbol_id_offset + 2)
            symbols.append(0x1000)
            symbols.append(0x2000)
            # tensor 0: tiled at the enclosing loop level (level 0).
            # tensor 1: not tiled.
            return (
                _make_two_tensor_json(idx, sid0, sid1),
                [0x1000, 0x2000],
                [[{s: 256}], [{}]],
                [],
            )

        op = _make_minimal_op_spec("mm")
        loop = LoopSpec(count=Integer(4), body=[op])
        mlir = self._bundle([loop], fake)

        # Exactly one affine.apply (for tensor 0 only)
        self.assertEqual(mlir.count("affine.apply"), 1)
        apply_line = next(ln for ln in mlir.splitlines() if "affine.apply" in ln)
        self.assertIn("%i_0", apply_line)

        # tensor 1 (sym_2) appears directly in sdsc_execute, not via an %addr_N
        execute_line = next(ln for ln in mlir.splitlines() if "sdsc_execute" in ln)
        self.assertIn("%sym_2", execute_line)


# ===========================================================================
# 6. coarse_tile buffer propagation pass
# ===========================================================================


def _make_rw_with_reads(*names):
    """Return a fake ReadWrites whose reads set contains MemoryDep mocks for names."""
    from torch._inductor.dependencies import MemoryDep

    reads = []
    for name in names:
        dep = MagicMock(spec=MemoryDep)
        dep.name = name
        reads.append(dep)
    rw = MagicMock()
    rw.reads = reads
    return rw


def _make_tiled_op(name, ranges, loop_group_id, loop_count, loop_tiled_dims):
    """Return a ComputedBuffer mock that looks like a stamped tiled Pointwise op."""
    from torch._inductor.ir import ComputedBuffer, FixedLayout, Pointwise

    data = MagicMock(spec=Pointwise)
    data.ranges = list(ranges)

    # Build row-major strides for the default layout.
    strides: list[sympy.Expr] = []
    stride: sympy.Expr = sympy.Integer(1)
    for s in reversed(ranges):
        strides.insert(0, stride)
        stride = stride * s
    layout = MagicMock(spec=FixedLayout)
    layout.stride = strides

    op = MagicMock(spec=ComputedBuffer)
    op.data = data
    op.layout = layout
    op.get_operation_name.return_value = name
    op.get_name.return_value = name
    op.loop_member = LoopMember(
        loop_group_id=loop_group_id,
        loop_count=list(loop_count),
        loop_tiled_dims=[list(d) for d in loop_tiled_dims],
    )
    op.get_read_writes.return_value = _make_rw_with_reads()
    op.origins = OrderedSet()
    return op


def _make_consumer_op(name, reads_buf):
    """Return a ComputedBuffer mock that reads reads_buf, with no loop_group_id."""
    from torch._inductor.ir import ComputedBuffer, Pointwise

    data = MagicMock(spec=Pointwise)
    data.ranges = [Integer(64)]
    data.inner_fn = MagicMock()

    op = MagicMock(spec=ComputedBuffer)
    op.data = data
    op.get_operation_name.return_value = name
    op.get_name.return_value = name
    del op.loop_member
    op.get_read_writes.return_value = _make_rw_with_reads(reads_buf)
    op.origins = OrderedSet()
    return op


def _make_inside_consumer_op(name, reads_buf, loop_group_id):
    """Return a ComputedBuffer mock inside the same loop group that reads reads_buf."""
    from torch._inductor.ir import ComputedBuffer, FixedLayout, Pointwise

    data = MagicMock(spec=Pointwise)
    data.ranges = [Integer(16)]
    data.inner_fn = MagicMock()

    op = MagicMock(spec=ComputedBuffer)
    op.data = data
    # Ordinary (non-mutation) layout, so lower_loop_tiling's
    # isinstance(op.layout, MutationLayoutSHOULDREMOVE) check on this op
    # resolves to False instead of raising AttributeError -- layout is an
    # instance attribute ComputedBuffer sets in __init__, not a class
    # attribute, so spec=ComputedBuffer alone doesn't expose it.
    op.layout = MagicMock(spec=FixedLayout)
    op.get_operation_name.return_value = name
    op.get_name.return_value = name
    op.loop_member = LoopMember(
        loop_group_id=loop_group_id,
        loop_count=[Integer(4)],
        loop_tiled_dims=[[0]],
    )
    op.get_read_writes.return_value = _make_rw_with_reads(reads_buf)
    op.origins = OrderedSet()
    return op


class TestCoarseTileBufferPropagation(unittest.TestCase):
    """Tests for tiling propagation — consumer analysis helpers."""

    def setUp(self):
        # Only test_case2_condition_now_produces_copy_op below needs a real
        # graph handler (it drives lower_loop_tiling end to end with real
        # IR, which calls V.graph.qualify_name/run_node); the helper-level
        # tests above it use mocks and never touch V.graph, so this setup is
        # a no-op for them.
        gm = fx.symbolic_trace(lambda: None)
        self._graph_ctx = V.set_graph_handler(GraphLowering(gm))
        self._graph_ctx.__enter__()

    def tearDown(self):
        self._graph_ctx.__exit__(None, None, None)

    # ------------------------------------------------------------------
    # Tests for _find_outside_consumers
    # (this helper doesn't call V.graph, so no mocking needed)
    # ------------------------------------------------------------------

    def test_no_consumers_returns_empty(self):
        from torch_spyre._inductor.wsr.coarse_tile import _find_outside_consumers

        op = _make_tiled_op("op0", [Integer(16)], (0,), [Integer(4)], [[0]])
        with patch(
            "torch_spyre._inductor.wsr.coarse_tile._graph_output_names",
            return_value=set(),
        ):
            consumers, is_out = _find_outside_consumers("op0", (0,), [op])
        self.assertEqual(consumers, [])
        self.assertFalse(is_out)

    def test_outside_consumer_detected(self):
        from torch_spyre._inductor.wsr.coarse_tile import _find_outside_consumers

        tiled = _make_tiled_op("op0", [Integer(16)], (0,), [Integer(4)], [[0]])
        consumer = _make_consumer_op("out0", "op0")  # no loop_group_id → outside
        with patch(
            "torch_spyre._inductor.wsr.coarse_tile._graph_output_names",
            return_value=set(),
        ):
            consumers, is_out = _find_outside_consumers("op0", (0,), [tiled, consumer])
        self.assertEqual(consumers, [consumer])
        self.assertFalse(is_out)

    def test_graph_output_detected(self):
        from torch_spyre._inductor.wsr.coarse_tile import _find_outside_consumers

        tiled = _make_tiled_op("op0", [Integer(16)], (0,), [Integer(4)], [[0]])
        with patch(
            "torch_spyre._inductor.wsr.coarse_tile._graph_output_names",
            return_value={"op0"},
        ):
            consumers, is_out = _find_outside_consumers("op0", (0,), [tiled])
        self.assertEqual(consumers, [])
        self.assertTrue(is_out)

    def test_inside_consumer_not_counted_as_outside(self):
        from torch_spyre._inductor.wsr.coarse_tile import _find_outside_consumers

        tiled = _make_tiled_op("op0", [Integer(16)], (0,), [Integer(4)], [[0]])
        inside = _make_inside_consumer_op("op1", "op0", (0,))
        with patch(
            "torch_spyre._inductor.wsr.coarse_tile._graph_output_names",
            return_value=set(),
        ):
            consumers, is_out = _find_outside_consumers("op0", (0,), [tiled, inside])
        self.assertEqual(consumers, [])
        self.assertFalse(is_out)

    def test_different_loop_group_id_is_outside(self):
        """Op in loop group 1 should be seen as outside consumer of group 0."""
        from torch_spyre._inductor.wsr.coarse_tile import _find_outside_consumers

        tiled = _make_tiled_op("op0", [Integer(16)], (0,), [Integer(4)], [[0]])
        other_group = _make_tiled_op("op1", [Integer(16)], (1,), [Integer(4)], [[0]])
        # Make op1 read op0
        other_group.get_read_writes.return_value = _make_rw_with_reads("op0")
        with patch(
            "torch_spyre._inductor.wsr.coarse_tile._graph_output_names",
            return_value=set(),
        ):
            consumers, _ = _find_outside_consumers("op0", (0,), [tiled, other_group])
        self.assertEqual(consumers, [other_group])


class TestReadCopyElisionProof(unittest.TestCase):
    def test_record_is_frozen(self):
        from torch_spyre._inductor.read_copy_elision import ReadCopyElisionRecord

        record = ReadCopyElisionRecord(
            consumer_name="op0",
            copy_name="copy0",
            source_name="weight",
            direct_inner_fn=lambda: None,
        )

        with self.assertRaises(Exception):
            record.copy_name = "other"

    def test_graph_output_copy_is_not_elided(self):
        from torch._inductor.ir import ComputedBuffer

        from torch_spyre._inductor.read_copy_elision import ReadCopyElisionRecord
        from torch_spyre._inductor.read_copy_elision import elide_proven_read_copies

        copy_op = MagicMock(spec=ComputedBuffer)
        copy_op.get_name.return_value = "copy0"
        consumer = MagicMock(spec=ComputedBuffer)
        consumer.get_name.return_value = "consumer0"
        consumer._read_copy_elision_record = ReadCopyElisionRecord(
            consumer_name="consumer0",
            copy_name="copy0",
            source_name="input0",
            direct_inner_fn=lambda: None,
        )
        graph = SimpleNamespace(
            operations=[copy_op, consumer],
            get_output_names=lambda: ["copy0"],
            removed_buffers=set(),
        )

        with patch(
            "torch_spyre._inductor.read_copy_elision._prove_matmul_direct_read"
        ) as prove:
            elide_proven_read_copies(graph)

        prove.assert_not_called()
        self.assertEqual(graph.operations, [copy_op, consumer])

    def test_non_memory_dependency_prevents_copy_elision(self):
        from torch._inductor.dependencies import StarDep
        from torch._inductor.ir import ComputedBuffer

        from torch_spyre._inductor.read_copy_elision import ReadCopyElisionRecord
        from torch_spyre._inductor.read_copy_elision import elide_proven_read_copies

        copy_op = MagicMock(spec=ComputedBuffer)
        copy_op.get_name.return_value = "copy0"
        consumer = MagicMock(spec=ComputedBuffer)
        consumer.get_name.return_value = "consumer0"
        consumer.get_read_writes.return_value.reads = []
        consumer._read_copy_elision_record = ReadCopyElisionRecord(
            consumer_name="consumer0",
            copy_name="copy0",
            source_name="input0",
            direct_inner_fn=lambda: None,
        )
        star_reader = MagicMock()
        star_reader.get_read_writes.return_value.reads = [StarDep("copy0")]
        graph = SimpleNamespace(
            operations=[copy_op, consumer, star_reader],
            get_output_names=lambda: [],
            removed_buffers=set(),
        )

        with patch(
            "torch_spyre._inductor.read_copy_elision._prove_matmul_direct_read"
        ) as prove:
            elide_proven_read_copies(graph)

        prove.assert_not_called()
        self.assertEqual(graph.operations, [copy_op, consumer, star_reader])

    def test_local_bounds_are_measured_in_source_elements(self):
        from torch._inductor.dependencies import MemoryDep
        from torch_spyre._inductor.read_copy_elision import _affine_bounds

        d0, d1, d2 = sympy.symbols("d0 d1 d2", integer=True)
        dep = MemoryDep(
            name="weight",
            index=4096 * d0 + 64 * d1 + d2,
            var_names=(d0, d1, d2),
            size=(Integer(1), Integer(64), Integer(64)),
        )

        self.assertEqual(_affine_bounds(dep), (0, 4095))

    def test_local_bounds_measure_trip_zero_of_the_enclosing_loops(self):
        # A direct read of an enclosing loop's tile keeps the loop term in its
        # index; one invocation is measured at trip 0, the advance separately.
        from torch._inductor.dependencies import MemoryDep
        from torch_spyre._inductor.read_copy_elision import _affine_bounds

        d1, d2 = sympy.symbols("d1 d2", integer=True)
        u0 = sympy.Symbol("u0", integer=True, nonnegative=True)
        dep = MemoryDep(
            name="weight",
            index=4096 * u0 + 64 * d1 + d2,
            var_names=(d1, d2),
            size=(Integer(64), Integer(64)),
        )

        self.assertIsNone(_affine_bounds(dep))
        self.assertEqual(_affine_bounds(dep, frozenset({u0})), (0, 4095))

    def test_loop_bound_ignores_a_level_the_read_does_not_move_at(self):
        # Nested for_each_tile: an expert tile advances with the outer loop, and
        # the inner loop's trip count is read from the device (active_count), so
        # it has no bound. The read does not move with the inner loop, so the
        # inner level adds nothing and the outer advance alone bounds it.
        from torch._inductor.dependencies import MemoryDep
        from torch_spyre._inductor.read_copy_elision import _loop_advance_bound

        u0 = sympy.Symbol("u0", integer=True, nonnegative=True)
        u1 = sympy.Symbol("u1", integer=True, nonnegative=True)
        unbounded = sympy.Symbol("n_tiles", integer=True, positive=True)
        dep = MemoryDep(name="weight", index=4096 * u0, var_names=(), size=())
        info = LoopMember(
            loop_group_id=(0, 1),
            loop_count=[Integer(3), unbounded],
            loop_tiled_dims=[[], []],
        )
        op = SimpleNamespace(
            loop_member=info,
            dim_hints=[
                DimHint(
                    dim_names=[],
                    split_count=1,
                    loop_var=var,
                    is_reduction=False,
                    loop_var_range=trips,
                )
                for var, trips in ((u0, Integer(3)), (u1, unbounded))
            ],
            get_read_writes=lambda: SimpleNamespace(
                reads=OrderedSet([dep]), writes=OrderedSet()
            ),
        )

        self.assertEqual(_loop_advance_bound(op, dep), (0, 8192))

    # Device layouts of the reads the post-layout proof sees, as recorded on Spyre.
    # A [T=128, E=4] fp16 route: one stick per token holds every expert.
    _ROUTE_2D = ([1, 128, 64], [4, 4, 1], {(0, 2): 4, (1,): 128})
    # The same route uploaded as [T, E, 1]: each weight starts its own stick.
    _ROUTE_3D = ([4, 1, 128, 64], [1, 0, 4, 0], {(0,): 4, (1, 3): 1, (2,): 128})
    # A [E=4, K=128, N=128] expert pool from dma_moe_expert_weight_to_spyre.
    _EXPERT_POOL = (
        [4, 128, 2, 64],
        [16384, 128, 64, 1],
        {(0,): 4, (1,): 128, (2, 3): 128},
    )

    # The fp32 [2, 128, 128, 64] input of test_mm_fp32_matmul_4d_2d_tiled: its
    # batch is a device dim laid out apart from the rows it is merged with.
    _MERGED_BATCH = (
        [128, 128, 2, 2, 32],
        [8192, 64, 32, 1048576, 1],
        {(0,): 128, (1,): 128, (2, 4): 64, (3,): 2},
    )

    @staticmethod
    def _layout(device_size, stride_map, valid, dtype=DataFormats.SEN169_FP16):
        from torch_spyre._C import SpyreTensorLayout

        return SpyreTensorLayout(device_size, stride_map, dtype, valid)

    def test_loop_advance_overrunning_its_device_dim_is_rejected(self):
        # 16 trips of 131072 elements walk the merged rows of the fp32 matmul's
        # input past device dim 0 (128 x 8192) into its batch dim, which codegen
        # cannot carry into (spyre_kernel._check_tile_advance_is_expressible).
        from torch_spyre._inductor.read_copy_elision import (
            _direct_read_advance_refusal,
        )

        d0, d1, d2 = sympy.symbols("d0 d1 d2", integer=True)
        op, dep, _ = self._looped_read(
            lambda u: 131072 * u + 64 * d0 + d2,
            Integer(16),
            var_names=(d0, d1, d2),
            size=(Integer(2048), Integer(64), Integer(64)),
        )
        layout = self._layout(*self._MERGED_BATCH, dtype=DataFormats.IEEE_FP32)

        self.assertIsNotNone(_direct_read_advance_refusal(op, dep, layout))

    def test_unpairable_loop_variables_decline_the_direct_read(self):
        # An op listing more loop variables than it has levels cannot have its
        # advances read; the proof declines the elision instead of failing the
        # compile with the pairing error.
        from torch_spyre._inductor.read_copy_elision import (
            _direct_read_advance_refusal,
        )

        d0 = sympy.Symbol("d0", integer=True)
        op, dep, _ = self._looped_read(
            lambda u: 4096 * u + d0, Integer(3), var_names=(d0,), size=(Integer(64),)
        )
        op.dim_hints.append(
            DimHint(
                dim_names=[],
                split_count=1,
                loop_var=sympy.Symbol("u1", integer=True, nonnegative=True),
                is_reduction=False,
                loop_var_range=Integer(2),
            )
        )

        self.assertIsNotNone(
            _direct_read_advance_refusal(op, dep, self._layout(*self._ROUTE_2D))
        )

    def test_sub_stick_loop_advance_is_rejected(self):
        # Each expert trip reads the next column of the route, one element along
        # its stick. Codegen applies a loop advance in whole sticks only (a stick
        # dim is never coarse-tiled), so every trip would read expert 0 (#7339).
        from torch_spyre._inductor.read_copy_elision import (
            _direct_read_advance_refusal,
        )

        d0 = sympy.Symbol("d0", integer=True)
        op, dep, _ = self._looped_read(
            lambda u: 4 * d0 + u, Integer(4), var_names=(d0,), size=(Integer(128),)
        )

        self.assertIsNotNone(
            _direct_read_advance_refusal(op, dep, self._layout(*self._ROUTE_2D))
        )

    def test_whole_stick_loop_advances_are_accepted(self):
        # The same host index advances whole sticks when each weight has its own
        # stick, and an expert-pool slice advances whole experts: both stay
        # elidable (the RFC48 sparse-MoE expert weights).
        from torch_spyre._inductor.read_copy_elision import (
            _direct_read_advance_refusal,
        )

        d0, d1 = sympy.symbols("d0 d1", integer=True)
        op, dep, _ = self._looped_read(
            lambda u: 4 * d0 + u, Integer(4), var_names=(d0,), size=(Integer(128),)
        )
        self.assertIsNone(
            _direct_read_advance_refusal(op, dep, self._layout(*self._ROUTE_3D))
        )

        op, dep, _ = self._looped_read(
            lambda u: 16384 * u + 128 * d0 + d1,
            Integer(4),
            var_names=(d0, d1),
            size=(Integer(128), Integer(128)),
        )
        self.assertIsNone(
            _direct_read_advance_refusal(op, dep, self._layout(*self._EXPERT_POOL))
        )

    @staticmethod
    def _looped_read(index, trips, *, var_names=(), size=()):
        """A stub op in a one-level loop (variable ``u0``) and its read of ``weight``
        at ``index``: what ``_loop_advance_bound`` reads the step from."""
        from torch._inductor.dependencies import MemoryDep

        u0 = sympy.Symbol("u0", integer=True, nonnegative=True)
        dep = MemoryDep(name="weight", index=index(u0), var_names=var_names, size=size)
        info = LoopMember(loop_group_id=(0,), loop_count=[trips], loop_tiled_dims=[[]])
        op = SimpleNamespace(
            loop_member=info,
            dim_hints=[
                DimHint(
                    dim_names=[],
                    split_count=1,
                    loop_var=u0,
                    is_reduction=False,
                    loop_var_range=trips,
                )
            ],
            get_read_writes=lambda: SimpleNamespace(
                reads=OrderedSet([dep]), writes=OrderedSet()
            ),
        )
        return op, dep, info

    def test_loop_bound_covers_every_expert_step(self):
        from torch_spyre._inductor.read_copy_elision import _loop_advance_bound

        op, dep, info = self._looped_read(lambda u: 4096 * u, Integer(3))

        self.assertEqual(_loop_advance_bound(op, dep), (0, 8192))

    def test_loop_bound_takes_the_declared_maximum_for_a_symbolic_count(self):
        # A for_each_tile over a dim declared {min 8, max 64, granularity 8}
        # walks FloorDiv(s0, 8) trips. The proof bounds the advance at the
        # declared maximum, 64 // 8 = 8 trips, the conservative count: the
        # reach at any admissible size is inside it (#6433).
        from torch_spyre._inductor.pass_utils import declared_dims
        from torch_spyre._inductor.read_copy_elision import _loop_advance_bound

        s0 = sympy.Symbol("s0", integer=True, positive=True)
        op, dep, info = self._looped_read(lambda u: 4096 * u, sympy.floor(s0 / 8))

        with declared_dims({"s0": (8, 64, 8)}):
            self.assertEqual(_loop_advance_bound(op, dep), (0, 4096 * (8 - 1)))

    def test_loop_bound_declines_a_symbolic_count_without_a_declaration(self):
        # The same count with no declaration has no finite bound, so the proof
        # declines as it did for every symbolic count before #6433.
        from torch._inductor.virtualized import V
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        from torch_spyre._inductor.pass_utils import declared_dims
        from torch_spyre._inductor.read_copy_elision import _loop_advance_bound

        shape_env = ShapeEnv()
        # A symbol the ShapeEnv knows but nothing bounds: an unbacked size.
        s1 = shape_env.create_unbacked_symint().node.expr
        op, dep, info = self._looped_read(lambda u: 4096 * u, sympy.floor(s1 / 8))
        graph = SimpleNamespace(sizevars=SimpleNamespace(shape_env=shape_env))

        with declared_dims({}), V.set_graph_handler(graph):
            self.assertIsNone(_loop_advance_bound(op, dep))

    def test_loop_step_is_the_loop_variables_coefficient_in_the_index(self):
        d0, d1 = sympy.symbols("d0 d1", integer=True)
        from torch_spyre._inductor.read_copy_elision import _loop_advance_bound

        op, dep, info = self._looped_read(
            lambda u: 128 * d0 + d1 + 8192 * u,
            Integer(3),
            var_names=(d0, d1),
            size=(Integer(64), Integer(128)),
        )

        self.assertEqual(_loop_advance_bound(op, dep), (0, 16384))

    def test_a_read_that_does_not_move_with_the_loop_has_no_bound(self):
        from torch_spyre._inductor.read_copy_elision import _loop_advance_bound

        op, dep, info = self._looped_read(lambda u: Integer(0), Integer(3))

        self.assertIsNone(_loop_advance_bound(op, dep))

    def test_direct_read_storage_encoding_must_match(self):
        from torch_spyre._C import ElementArrangement
        from torch_spyre._inductor.read_copy_elision import _same_storage_encoding

        def layout(*, dtype=torch.float16, device_dtype=_FP16, ea=None):
            return SimpleNamespace(
                dtype=dtype,
                device_layout=SimpleNamespace(
                    device_dtype=device_dtype,
                    element_arrangement=ea or ElementArrangement.STANDARD,
                ),
            )

        standard = layout()
        self.assertTrue(_same_storage_encoding(standard, layout()))
        self.assertFalse(
            _same_storage_encoding(standard, layout(ea=ElementArrangement.DL16_TO_FP32))
        )
        self.assertFalse(
            _same_storage_encoding(standard, layout(device_dtype=DataFormats.IEEE_FP32))
        )
        self.assertFalse(_same_storage_encoding(standard, layout(dtype=torch.float32)))

    def test_logical_split_ownership_ignores_physical_layout_axes(self):
        from torch._inductor.dependencies import MemoryDep
        from torch_spyre._inductor.pass_utils import PerCoreView
        from torch_spyre._inductor.read_copy_elision import (
            _direct_source_ownership_matches,
            _logical_split_ownership,
        )

        head, query, feature = sympy.symbols("head query feature", integer=True)
        core_id = sympy.Symbol("core_id", integer=True)
        ownership = SimpleNamespace(
            work_slices={head: 2, query: 16, feature: 1},
            core_id_to_work_slice={
                head: Mod(core_id, 2),
                query: Mod(floor(core_id / 2), 16),
                feature: Integer(0),
            },
        )
        op = SimpleNamespace(iteration_space_ownership=ownership)
        full = MemoryDep(
            name="full",
            index=1048576 * head + feature,
            var_names=(head, query, feature),
            size=(Integer(2), Integer(64), Integer(128)),
        )
        transposed_tile = MemoryDep(
            name="tile",
            index=head + 2 * feature,
            var_names=(head, query, feature),
            size=(Integer(2), Integer(64), Integer(128)),
        )
        different_slice = MemoryDep(
            name="other",
            index=query + 64 * feature,
            var_names=(head, query, feature),
            size=(Integer(2), Integer(64), Integer(128)),
        )

        self.assertEqual(
            _logical_split_ownership(op, full),
            _logical_split_ownership(op, transposed_tile),
        )
        self.assertNotEqual(
            _logical_split_ownership(op, full),
            _logical_split_ownership(op, different_slice),
        )

        staged_view = PerCoreView((), (), num_cores=2)
        direct_view = PerCoreView((), (), num_cores=4)
        self.assertTrue(
            _direct_source_ownership_matches(
                op, op, transposed_tile, full, staged_view, direct_view
            )
        )
        self.assertFalse(
            _direct_source_ownership_matches(
                op, op, different_slice, full, staged_view, direct_view
            )
        )


def _make_full_buffer_read_fixture():
    """Build a real tiled Pointwise op that reads a full-size SpyreEmptyFallback.

    Mirrors ``_make_real_pointwise_op`` (real IR, not mocks) but the input is
    a genuine ``SpyreEmptyFallback`` buffer (constructed directly, bypassing
    FX-node lowering) rather than a plain ``InputBuffer`` -- this is what
    the tiled-op-reads-full-buffer shape.  The op's own
    ranges are smaller than the full buffer's shape (8 rows out of 64),
    modeling the tile-vs-full-buffer mismatch.

    Caller must have an active graph handler (``V.set_graph_handler(...)``)
    around this call, matching every other real-IR helper in this file.
    Returns ``(tiled_op, full_deps, operations)`` ready to pass straight into
    ``_insert_all_read_copy_ops``.
    """
    from torch._inductor.ir import (
        ComputedBuffer,
        FixedLayout,
        Pointwise,
        StorageBox,
        TensorBox,
    )

    from torch_spyre._inductor.ir import SpyreEmptyFallback

    device = torch.device("cpu")
    dtype = torch.float32

    full_buf = SpyreEmptyFallback(
        torch.ops.spyre.empty.default, [64, 128], device, dtype
    )
    full_buf.layout = FixedLayout(device, dtype, [64, 128], [128, 1])
    full_box = TensorBox(StorageBox(full_buf))

    def inner_fn(index):
        return full_box.make_loader()(index)

    pw = Pointwise.create(
        device=device,
        dtype=dtype,
        inner_fn=inner_fn,
        ranges=[Integer(8), Integer(128)],
    )
    pw_data = pw.data.data  # TensorBox -> StorageBox -> Pointwise
    tiled_op = ComputedBuffer(
        name="tiled_op0",
        layout=FixedLayout(device, dtype, [Integer(8), Integer(128)], None),
        data=pw_data,
    )
    tiled_op.operation_name = "tiled_op0"
    tiled_op.origins = OrderedSet()
    tiled_op.loop_member = LoopMember(
        loop_group_id=(0,), loop_count=[Integer(8)], loop_tiled_dims=[[0]]
    )
    V.graph.name_to_buffer["tiled_op0"] = tiled_op

    operations = [full_buf, tiled_op]
    full_deps = [
        dep
        for dep in tiled_op.get_read_writes().reads
        if dep.name == full_buf.get_name()
    ]
    return tiled_op, full_deps, operations


class TestIsReadAdvancingAnywhere(unittest.TestCase):
    """A buffer with a fixed write can still be barred from LX by a reader.

    ``_is_tiled_advancing`` only asks whether a buffer's own *producing*
    write advances; it says nothing about whether some other op *reads*
    that buffer via a reference that advances across the reader's own
    coarse-tile loop (e.g. a full HBM buffer with a fixed write, copied
    into a nested tile every outer iteration -- exactly the shape
    ``_make_full_buffer_read_fixture`` builds). ``compute_ops.py``'s
    ``is_tiled_lx`` check applies to every ``TensorArg`` -- reads and the
    write -- so missing this at allocation time only defers the same
    ``NotImplementedError`` to codegen. This class exercises
    ``_get_buffer_user_deps`` + ``_is_read_advancing_anywhere`` together,
    against real IR and real ``MemoryDep`` objects (via
    ``_make_full_buffer_read_fixture``), not mocks.
    """

    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        self._graph_ctx = V.set_graph_handler(GraphLowering(gm))
        self._graph_ctx.__enter__()

    def tearDown(self):
        self._graph_ctx.__exit__(None, None, None)

    def _reader_with_index(self, index):
        """The fixture's tiled op, listing loop variable ``u0`` for its one level, with
        its read of the full buffer indexed by ``index``.

        Returns ``(full buffer name, user deps)``. The op is real IR; only its
        dependencies are replaced, so the index can carry (or lack) ``u0``.
        """
        from torch._inductor.dependencies import MemoryDep

        from torch_spyre._inductor.scratchpad.utils import _get_buffer_user_deps

        tiled_op, full_deps, operations = _make_full_buffer_read_fixture()
        name = full_deps[0].name
        d0, d1 = sympy_index_symbol("d0"), sympy_index_symbol("d1")
        u0 = sympy.Symbol("u0", integer=True, nonnegative=True)
        tiled_op.dim_hints = [
            DimHint(
                dim_names=[],
                split_count=1,
                loop_var=u0,
                is_reduction=False,
                loop_var_range=Integer(8),
            )
        ]
        dep = MemoryDep(name, index(u0, d0, d1), (d0, d1), (8, 128))
        tiled_op.get_read_writes = lambda: SimpleNamespace(
            reads=OrderedSet([dep]), writes=OrderedSet()
        )
        return name, _get_buffer_user_deps(SimpleNamespace(operations=operations))

    def test_advancing_copy_in_read_detected(self):
        """The reader's copy-in moves with its loop: ``u0`` is in the index."""
        from torch_spyre._inductor.scratchpad.utils import _is_read_advancing_anywhere

        name, buf_user_deps = self._reader_with_index(
            lambda u0, d0, d1: 128 * d0 + d1 + 8 * u0
        )
        self.assertTrue(_is_read_advancing_anywhere(name, buf_user_deps))

    def test_fixed_copy_in_read_not_detected(self):
        """Same shape, but the reader's copy-in is fixed: the loop variable is not in
        its index, so the read is re-entered at the same address every trip."""
        from torch_spyre._inductor.scratchpad.utils import _is_read_advancing_anywhere

        name, buf_user_deps = self._reader_with_index(lambda u0, d0, d1: 128 * d0 + d1)
        self.assertFalse(_is_read_advancing_anywhere(name, buf_user_deps))

    def test_unrelated_buffer_not_detected(self):
        from torch_spyre._inductor.scratchpad.utils import _is_read_advancing_anywhere

        _, buf_user_deps = self._reader_with_index(
            lambda u0, d0, d1: 128 * d0 + d1 + 8 * u0
        )
        self.assertFalse(_is_read_advancing_anywhere("no_such_buffer", buf_user_deps))


class TestRescaleIndex(unittest.TestCase):
    """Direct unit coverage for _rescale_index's coefficient matching.

    Other tests exercise _rescale_index only indirectly, through whatever
    index shapes their fixtures happen to produce. These tests call it directly with hand-built indexes so the
    matching rules documented on _rescale_index itself -- largest-stride-
    first, and the sympy.simplify fallback for non-structurally-equal but
    symbolically-equal coefficients -- are locked in cheaply.
    """

    def test_plain_concrete_strides(self):
        # full_strides/tile_strides are always sympy Expr in the real
        # calling convention (dep.index.coeff(...) and a
        # sympy.Integer(1)-seeded running product) -- never raw Python ints. Use
        # sympy.Integer throughout so these tests match that convention.
        c0, c1 = sympy.symbols("c0 c1")
        index = c0 * 128 + c1 * 4
        result = _rescale_index(
            index,
            [sympy.Integer(128), sympy.Integer(4)],
            [sympy.Integer(32), sympy.Integer(4)],
        )
        self.assertEqual(sympy.expand(result), sympy.expand(c0 * 32 + c1 * 4))

    def test_constant_offset_term_is_preserved(self):
        c0 = sympy.symbols("c0")
        index = c0 * 128 + 5
        result = _rescale_index(index, [sympy.Integer(128)], [sympy.Integer(32)])
        self.assertEqual(sympy.expand(result), sympy.expand(c0 * 32 + 5))

    def test_symbolic_stride_structurally_equal(self):
        c0, c1 = sympy.symbols("c0 c1")
        s0 = sympy.Symbol("s0", positive=True)
        index = c0 * s0 + c1
        result = _rescale_index(
            index, [s0, sympy.Integer(1)], [sympy.Integer(4), sympy.Integer(1)]
        )
        self.assertEqual(sympy.expand(result), sympy.expand(c0 * 4 + c1))

    def test_symbolic_stride_simplify_fallback(self):
        # coeff and full_stride describe the same dimension but are not
        # structurally identical sympy expressions (2*(s0 + 1) vs
        # 2*s0 + 2) -- only equal after simplification. Exercises the
        # sympy.simplify(coeff - full_stride) == 0 fallback.
        c0 = sympy.symbols("c0")
        s0 = sympy.Symbol("s0", positive=True)
        full_stride = 2 * (s0 + 1)
        coeff_form = 2 * s0 + 2
        index = coeff_form * c0
        result = _rescale_index(index, [full_stride], [sympy.Integer(4)])
        self.assertEqual(sympy.expand(result), sympy.expand(4 * c0))

    def test_duplicate_stride_matches_largest_dimension_first(self):
        # A size-[1, 16] shape's dim-0 stride (16) coincides with a
        # size-[M, 16] shape's dim-1 full extent (also 16) -- both 16 here,
        # but the two entries must still be told apart. Largest-first
        # matching consumes the larger/earlier dimension's entry before the
        # degenerate extent-1 one, so each loop variable's term lands on the
        # tile_stride for its own dimension rather than swapping with the
        # other.
        c0, c1 = sympy.symbols("c0 c1")
        index = c0 * 16 + c1 * 16
        result = _rescale_index(
            index,
            [sympy.Integer(16), sympy.Integer(16)],
            [sympy.Integer(8), sympy.Integer(2)],
        )
        # Both full_strides are equal (16), so which tile_stride pairs with
        # which term is only distinguished by iteration/removal order, not
        # by any property of c0 vs c1 -- assert the invariant _rescale_index
        # actually guarantees: every term is rescaled by *some* consumed
        # tile_stride, each tile_stride used exactly once, and no term is
        # dropped or duplicated.
        expected_options = {
            sympy.expand(c0 * 8 + c1 * 2),
            sympy.expand(c0 * 2 + c1 * 8),
        }
        self.assertIn(sympy.expand(result), expected_options)

    def test_no_matching_stride_raises(self):
        c0 = sympy.symbols("c0")
        index = c0 * 128
        with self.assertRaises(RuntimeError):
            _rescale_index(index, [sympy.Integer(4)], [sympy.Integer(4)])


def _make_tiled_reduction_op(
    name,
    ranges,
    reduction_ranges,
    reduction_type,
    loop_group_id,
    loop_count,
    loop_tiled_dims,
):
    """Return a ComputedBuffer mock that looks like a stamped tiled Reduction op.

    Builds a real output write dep (output dims only) and a real input read
    dep (output dims + reduction dims, using sympy_index_symbol's d{i}
    convention so reduction_loop_vars/_loop_var_to_reduction_ranges_pos can
    find the reduction symbols -- see op_out_coords and reduction_loop_vars
    in wsr/coarse_tile.py). Also stamps one reduction DimHint per reduction
    dim at hint_id=0, matching TestPlanTilingPropagation._plan_for's levels
    (which pair every level with literal hint_id 0), so
    _group_reduction_tiled_levels_in_group/lower_loop_tiling's
    has_tiled_reduction check (added by a462da6d) can recognize the tiled
    reduction dim instead of seeing an empty dim_hints list.
    """
    from torch._inductor.dependencies import MemoryDep
    from torch._inductor.ir import ComputedBuffer, FixedLayout, Reduction
    from torch_spyre._inductor.propagate_hints import DimHint

    data = MagicMock(spec=Reduction)
    data.ranges = list(ranges)
    data.reduction_ranges = list(reduction_ranges)
    data.reduction_type = reduction_type

    # Row-major strides for the output shape (ranges).
    strides = []
    s = sympy.Integer(1)
    for r in reversed(ranges):
        strides.insert(0, s)
        s = s * r
    layout = MagicMock(spec=FixedLayout)
    layout.size = list(ranges)
    layout.stride = strides

    op = MagicMock(spec=ComputedBuffer)
    op.data = data
    op.layout = layout
    op.get_layout.return_value = layout
    op.get_operation_name.return_value = name
    op.get_name.return_value = name
    op.loop_member = LoopMember(
        loop_group_id=loop_group_id,
        loop_count=list(loop_count),
        loop_tiled_dims=[list(d) for d in loop_tiled_dims],
    )

    n_out = len(ranges)
    out_syms = [sympy_index_symbol(f"d{i}") for i in range(n_out)]
    red_syms = [
        sympy_index_symbol(f"d{n_out + i}") for i in range(len(reduction_ranges))
    ]

    # Output dep: index/ranges cover only the output dims, matching
    # op_out_coords's expectation of a real write dep -- reduction_ranges
    # dims never appear in the output index.
    out_dep = MagicMock(spec=MemoryDep)
    out_dep.name = name
    out_dep.index = (
        sympy.Add(*out_syms)
        if len(out_syms) > 1
        else (out_syms[0] if out_syms else sympy.Integer(0))
    )
    out_dep.index = sympy.sympify(out_dep.index)
    out_dep.ranges = dict(zip(out_syms, ranges))
    out_dep.is_indirect.return_value = False

    # Input dep: index/ranges cover output dims + reduction dims, so
    # reduction_loop_vars can set-subtract out_syms from in_dep.ranges to
    # recover the reduction symbols, in reduction_ranges order.
    all_syms = out_syms + red_syms
    in_dep = MagicMock(spec=MemoryDep)
    in_dep.name = f"{name}_in"
    in_dep.index = sympy.Add(*all_syms) if len(all_syms) > 1 else all_syms[0]
    in_dep.index = sympy.sympify(in_dep.index)
    in_dep.ranges = dict(zip(all_syms, list(ranges) + list(reduction_ranges)))
    in_dep.is_indirect.return_value = False

    rw = _make_rw_with_reads()
    rw.reads = [in_dep]
    rw.writes = [out_dep]
    op.get_read_writes.return_value = rw

    op.dim_hints = [
        DimHint(
            dim_names=[f"R{i}"],
            split_count=1,
            loop_var=red_syms[i],
            is_reduction=True,
            hint_id=0,
        )
        for i in range(len(reduction_ranges))
    ]
    op.origins = OrderedSet()
    return op


class TestCoarseTileReductionPropagation(unittest.TestCase):
    """Tests for tiling propagation Reduction support."""

    def test_reduction_tiled_reduction_dim_nested_ok(self):
        from torch_spyre._inductor.wsr.coarse_tile import (
            _validate_planned_reduction_tiling,
        )

        # Nested: outer tiles output dim, inner tiles reduction dim — now supported
        op = _make_tiled_reduction_op(
            "red0",
            ranges=[Integer(128)],
            reduction_ranges=[Integer(256)],
            reduction_type="sum",
            loop_group_id=(0, 0),
            loop_count=[Integer(2), Integer(4)],
            loop_tiled_dims=[[0], []],
        )
        op.loop_member.loop_tiled_reduction_dims = [[], [0]]
        _validate_planned_reduction_tiling(
            op, op.loop_member.loop_tiled_dims, op.loop_member.loop_tiled_reduction_dims
        )  # must not raise

    def test_reduction_output_dim_tiled_ok(self):
        from torch_spyre._inductor.wsr.coarse_tile import (
            _validate_planned_reduction_tiling,
        )

        # ranges=[M], reduction_ranges=[K]; tiled_dim=0 is an output dim → no error
        op = _make_tiled_reduction_op(
            "red0",
            ranges=[Integer(128)],
            reduction_ranges=[Integer(64)],
            reduction_type="sum",
            loop_group_id=(0,),
            loop_count=[Integer(4)],
            loop_tiled_dims=[[0]],
        )
        # output-dim-only tiling should not raise
        _validate_planned_reduction_tiling(
            op, op.loop_member.loop_tiled_dims, op.loop_member.loop_tiled_reduction_dims
        )


class TestValidatePlannedReductionTiling(unittest.TestCase):
    """Tests for _validate_planned_reduction_tiling: raising on unsupported
    cases, passing on supported ones. Called from build_loop_tiling_plan
    (planning time) with the op's own per-level tiled-dims lists, before any
    loop_member is stamped."""

    def _make_op(self, loop_tiled_dims, loop_tiled_reduction_dims):
        from torch._inductor.ir import ComputedBuffer, Reduction

        data = MagicMock(spec=Reduction)
        data.ranges = [Integer(128)]
        data.reduction_ranges = [Integer(256)]
        data.reduction_type = "sum"
        op = MagicMock(spec=ComputedBuffer)
        op.data = data
        op.get_name.return_value = "test_op"
        op.loop_member = LoopMember(
            loop_group_id=(0,),
            loop_count=[Integer(4)],
            loop_tiled_dims=loop_tiled_dims,
            loop_tiled_reduction_dims=loop_tiled_reduction_dims,
        )
        return op

    def test_pure_reduction_tile_ok(self):
        """Single level, only reduction dim tiled — supported case."""
        from torch_spyre._inductor.wsr.coarse_tile import (
            _validate_planned_reduction_tiling,
        )

        op = self._make_op(loop_tiled_dims=[[]], loop_tiled_reduction_dims=[[0]])
        _validate_planned_reduction_tiling(op, [[]], [[0]])  # must not raise

    def test_pure_output_tile_ok(self):
        """Single level, only output dim tiled — existing supported case."""
        from torch_spyre._inductor.wsr.coarse_tile import (
            _validate_planned_reduction_tiling,
        )

        op = self._make_op(loop_tiled_dims=[[0]], loop_tiled_reduction_dims=[[]])
        _validate_planned_reduction_tiling(op, [[0]], [[]])  # must not raise

    def test_no_tiled_dims_ok(self):
        """No dims tiled at all — no error."""
        from torch._inductor.ir import ComputedBuffer, Reduction
        from torch_spyre._inductor.wsr.coarse_tile import (
            _validate_planned_reduction_tiling,
        )

        data = MagicMock(spec=Reduction)
        data.ranges = [Integer(128)]
        data.reduction_ranges = [Integer(256)]
        op = MagicMock(spec=ComputedBuffer)
        op.data = data
        _validate_planned_reduction_tiling(op, [[]], [[]])  # must not raise

    def test_mixed_same_level_raises(self):
        """Both output and reduction dim tiled at the same level — raises."""
        from torch_spyre._inductor.wsr.coarse_tile import (
            _validate_planned_reduction_tiling,
        )

        op = self._make_op(loop_tiled_dims=[[0]], loop_tiled_reduction_dims=[[0]])
        with self.assertRaises(Unsupported, msg="mixed same-level should raise"):
            _validate_planned_reduction_tiling(op, [[0]], [[0]])

    def test_mixed_different_levels_allowed(self):
        """Outer output-dim tiling + inner reduction-dim tiling — now supported."""
        from torch._inductor.ir import ComputedBuffer, Reduction
        from torch_spyre._inductor.wsr.coarse_tile import (
            _validate_planned_reduction_tiling,
        )

        data = MagicMock(spec=Reduction)
        data.ranges = [Integer(128)]
        data.reduction_ranges = [Integer(256)]
        data.reduction_type = "sum"
        op = MagicMock(spec=ComputedBuffer)
        op.data = data
        op.get_name.return_value = "test_op"
        tiled_dims = [[0], []]
        tiled_rdims = [[], [0]]
        # Must not raise: outer output-dim + inner reduction-dim is now supported.
        _validate_planned_reduction_tiling(op, tiled_dims, tiled_rdims)

    def test_multiple_output_levels_outer_to_reduction_allowed(self):
        """Every output level may remain outer to the inner reduction tile."""
        from torch._inductor.ir import ComputedBuffer, Reduction
        from torch_spyre._inductor.wsr.coarse_tile import (
            _validate_planned_reduction_tiling,
        )

        data = MagicMock(spec=Reduction)
        data.ranges = [Integer(4), Integer(128), Integer(32)]
        data.reduction_ranges = [Integer(512)]
        data.reduction_type = "sum"
        op = MagicMock(spec=ComputedBuffer)
        op.data = data
        op.get_name.return_value = "combined_bmm"

        tiled_dims = [[0], [1], []]
        tiled_rdims = [[], [], [0]]
        _validate_planned_reduction_tiling(op, tiled_dims, tiled_rdims)

    def test_multiple_reduction_dims_same_level_raises(self):
        """Multiple reduction dims tiled at one level — raises."""
        from torch._inductor.ir import ComputedBuffer, Reduction
        from torch_spyre._inductor.wsr.coarse_tile import (
            _validate_planned_reduction_tiling,
        )

        data = MagicMock(spec=Reduction)
        data.ranges = [Integer(128)]
        data.reduction_ranges = [Integer(64), Integer(64)]
        op = MagicMock(spec=ComputedBuffer)
        op.data = data
        op.get_name.return_value = "test_op"
        with self.assertRaises(Unsupported, msg="multiple reduction dims should raise"):
            _validate_planned_reduction_tiling(op, [[]], [[0, 1]])

    def test_stick_dim_reduction_tiling_allowed(self):
        """Tiling a reduction over the stick dimension is now supported."""
        from torch._inductor.ir import ComputedBuffer, Reduction
        from torch_spyre._inductor.wsr.coarse_tile import (
            _validate_planned_reduction_tiling,
        )

        data = MagicMock(spec=Reduction)
        data.ranges = [Integer(64)]  # [B] output
        data.reduction_ranges = [Integer(512)]  # [D] stick dim
        data.reduction_type = "sum"
        op = MagicMock(spec=ComputedBuffer)
        op.data = data
        op.get_name.return_value = "test_sum"
        # Must not raise: stick-dim reduction tiling is now supported.
        _validate_planned_reduction_tiling(op, [[]], [[0]])


class TestGenerateBundleMlirSymbolicArgs(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        # These tests check MLIR symbol/argument plumbing with synthetic
        # one-tensor specs and made-up op names, which are not valid specs
        # for any real op, so skip OpSpec validation.
        patcher = config.patch({"validate_op_specs": False})
        patcher.__enter__()
        self.addCleanup(patcher.__exit__, None, None, None)

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _bundle(self, specs, fake_compile=None, pool_size=0):
        if fake_compile is None:
            fake_compile = _fake_compile_op_spec
        with config.patch({"sdsc_cache": False}):
            with patch(
                "torch_spyre._inductor.codegen.bundle.compile_op_spec",
                side_effect=fake_compile,
            ):
                generate_bundle(
                    "test_kernel",
                    self.tmpdir,
                    specs,
                    pool_size=pool_size,
                )
        return _read_mlir(self.tmpdir)

    def _make_op_spec_with_hbm_args(self, name: str, arg_indices: list) -> OpSpec:
        """Minimal OpSpec whose TensorArgs have the given arg_indices and hbm allocation."""
        c0 = Symbol("c0")
        args = [
            TensorArg(
                is_input=(i == 0),
                arg_index=idx,
                device_dtype=_FP16,
                device_size=[2, 64],
                device_coordinates=[Integer(0), c0],
                allocation={"hbm": 0x400000000 * (idx + 1)},
            )
            for i, idx in enumerate(arg_indices)
        ]
        return OpSpec(
            op=name,
            is_reduction=False,
            iteration_space={c0: (Integer(128), 1)},
            args=args,
            op_info={},
        )

    def test_func_signature_has_params_for_tensor_args(self):
        a = self._make_op_spec_with_hbm_args("a", [0, 1])

        def fake(idx, op_spec, symbols, symbol_id_offset=0):
            for i, arg in enumerate(op_spec.args):
                symbols.append(arg.allocation["hbm"])
            ids = [-(symbol_id_offset + i + 1) for i in range(len(op_spec.args))]
            json_out = {
                f"{idx}_{op_spec.op}": {
                    "numCoresUsed_": 1,
                    "dscs_": [
                        {
                            "op": {
                                "scheduleTree_": [
                                    {
                                        "component_": "hbm",
                                        "startAddressCoreCorelet_": {
                                            "data_": {"[0, 0, 0]": str(ids[j])}
                                        },
                                    }
                                    for j in range(len(op_spec.args))
                                ]
                            }
                        }
                    ],
                }
            }
            return (
                json_out,
                [arg.allocation["hbm"] for arg in op_spec.args],
                [{} for _ in op_spec.args],
                [SymbolKind.kernel(arg.arg_index) for arg in op_spec.args],
            )

        mlir = self._bundle([a], fake_compile=fake)

        self.assertIn(
            "func.func @sdsc_bundle("
            "%arg_0_base_addr: !sdscbundle.input_arg<index>,"
            " %arg_1_base_addr: !sdscbundle.input_arg<index>)",
            mlir,
        )
        self.assertIn(
            "%arg_0 = sdscbundle.input_arg_extract value from"
            " %arg_0_base_addr : !sdscbundle.input_arg<index> -> index",
            mlir,
        )
        self.assertIn(
            "%arg_1 = sdscbundle.input_arg_extract value from"
            " %arg_1_base_addr : !sdscbundle.input_arg<index> -> index",
            mlir,
        )
        self.assertNotIn("arith.constant 17179869184", mlir)
        self.assertNotIn("arith.constant 34359738368", mlir)

    def test_sdsc_execute_uses_extracted_names(self):
        a = self._make_op_spec_with_hbm_args("a", [0])

        def fake(idx, op_spec, symbols, symbol_id_offset=0):
            sym_id = -(symbol_id_offset + 1)
            symbols.append(op_spec.args[0].allocation["hbm"])
            return (
                _make_tiled_json(idx, sym_id),
                [op_spec.args[0].allocation["hbm"]],
                [{}],
                [SymbolKind.kernel(0)],
            )

        mlir = self._bundle([a], fake_compile=fake)

        self.assertIn("sdscbundle.sdsc_execute (%arg_0)", mlir)
        self.assertNotIn("sdsc_execute (%sym_0_1)", mlir)
        self.assertNotIn("sdsc_execute (%sym_1)", mlir)

    @config.patch({"frontend_pool_allocation": False})
    def test_non_tensor_arg_symbols_remain_as_constants(self):
        c0 = Symbol("c0")
        op_a = self._make_op_spec_with_hbm_args("a", [0])
        # op_b: arg_index=-1, pool-allocated (fake returns "pool" kind).
        # allocation is hbm_pool to reflect the state after hbm_pool_planning,
        # which runs before bundle generation in production.
        op_b = OpSpec(
            op="b",
            is_reduction=False,
            iteration_space={c0: (Integer(128), 1)},
            args=[
                TensorArg(
                    is_input=True,
                    arg_index=-1,
                    device_dtype=_FP16,
                    device_size=[2, 64],
                    device_coordinates=[Integer(0), c0],
                    allocation={"hbm_pool": 0x0},
                )
            ],
            op_info={},
        )
        call_count = [0]
        values = [0x400000000, 0x0]

        def fake(idx, op_spec, symbols, symbol_id_offset=0):
            i = call_count[0]
            call_count[0] += 1
            sym_id = -(symbol_id_offset + 1)
            symbols.append(values[i])
            kind = (
                SymbolKind.kernel(0) if i == 0 else SymbolKind.pool()
            )  # op_b has pool allocation
            return _make_tiled_json(idx, sym_id), [values[i]], [{}], [kind]

        mlir = self._bundle([op_a, op_b], fake_compile=fake, pool_size=1024)

        # First sym → parameter (kernel tensor arg)
        self.assertIn("%arg_0_base_addr: !sdscbundle.input_arg<index>", mlir)
        self.assertNotIn("arith.constant 17179869184", mlir)
        # Second sym → pool: arith.addi %pool, <offset>
        self.assertNotIn("%pool_base_addr", mlir)
        self.assertIn("sdscbundle.device_mem_allocate", mlir)
        self.assertIn("%pool_addr_0 = arith.addi %pool", mlir)

    def test_multi_sdsc_two_tensor_args_snapshot(self):
        """Two tensor args shared across multiple SDSCs emit exactly two input_arg params.

        Simulates a bundle where every SDSC operates on the same two logical
        kernel tensors (arg_index 0 and 1) but at different per-SDSC addresses.
        Only two function parameters should be emitted — one per unique arg_index.
        """
        op0 = self._make_op_spec_with_hbm_args("op0", [0, 1])
        ops_rest = [_make_minimal_op_spec(f"op{i}") for i in range(1, 5)]
        call_count = [0]
        # Each SDSC registers 2 kernel-arg symbols for arg_index 0 and 1 at
        # different per-SDSC addresses (simulating different tile slices).
        sdsc_addr_pairs = [
            (0x400000000, 0x800000000),
            (0x400010000, 0x800010000),
            (0x400020000, 0x800020000),
            (0x400030000, 0x800030000),
            (0x400040000, 0x800040000),
        ]

        def fake(idx, op_spec, symbols, symbol_id_offset=0):
            i = call_count[0]
            call_count[0] += 1
            a0, a1 = sdsc_addr_pairs[i]
            local_ids = [-(symbol_id_offset + 1), -(symbol_id_offset + 2)]
            symbols.append(a0)
            symbols.append(a1)
            json_out = {
                f"{idx}_{op_spec.op}": {
                    "numCoresUsed_": 1,
                    "dscs_": [
                        {
                            "op": {
                                "scheduleTree_": [
                                    {
                                        "component_": "hbm",
                                        "startAddressCoreCorelet_": {
                                            "data_": {"[0, 0, 0]": str(local_ids[j])}
                                        },
                                    }
                                    for j in range(2)
                                ]
                            }
                        }
                    ],
                }
            }
            # Both tensors have the same arg_index across all SDSCs.
            kinds = [SymbolKind.kernel(0), SymbolKind.kernel(1)]
            return json_out, [a0, a1], [{}, {}], kinds

        mlir = self._bundle([op0] + ops_rest, fake_compile=fake)

        # 10 symbols across 5 SDSCs but only 2 unique arg_indices → 2 params
        self.assertIn("%arg_0_base_addr: !sdscbundle.input_arg<index>", mlir)
        self.assertIn("%arg_1_base_addr: !sdscbundle.input_arg<index>", mlir)
        # Exactly 2 input_arg params (each appears twice: param + extract)
        self.assertEqual(mlir.count("!sdscbundle.input_arg<index>"), 2 * 2)
        # First sdsc_execute uses first two extracted names
        self.assertIn("sdscbundle.sdsc_execute (%arg_0, %arg_1)", mlir)

    def test_returned_symbol_kinds_match_input_arg_order(self):
        """generate_bundle returns SymbolKind list matching input_arg<index> signature order."""
        # op_b uses arg_index=2, op_a uses arg_index=0
        op_b = self._make_op_spec_with_hbm_args("b", [2])
        op_a = self._make_op_spec_with_hbm_args("a", [0])

        arg_map = {"b": 2, "a": 0}

        def fake(idx, op_spec, symbols, symbol_id_offset=0):
            ai = arg_map[op_spec.op]
            addr = 0x400000000 * (ai + 1)
            sym_id = -(symbol_id_offset + 1)
            symbols.append(addr)
            return _make_tiled_json(idx, sym_id), [addr], [{}], [SymbolKind.kernel(ai)]

        with patch(
            "torch_spyre._inductor.codegen.bundle.compile_op_spec",
            side_effect=fake,
        ):
            symbol_kinds = generate_bundle(
                "test_kernel",
                self.tmpdir,
                [op_b, op_a],
            )

        # Returned list must be sorted by arg_index: [SymbolKind.kernel(0), SymbolKind.kernel(2)]
        self.assertEqual(len(symbol_kinds), 2)
        self.assertEqual(symbol_kinds[0].arg_index, 0)
        self.assertEqual(symbol_kinds[1].arg_index, 2)
        self.assertEqual([sk.arg_index for sk in symbol_kinds], [0, 2])

        # Verify against emitted MLIR function signature order
        mlir = _read_mlir(self.tmpdir)
        self.assertIn(
            "func.func @sdsc_bundle(%arg_0_base_addr: !sdscbundle.input_arg<index>, %arg_2_base_addr: !sdscbundle.input_arg<index>)",
            mlir,
        )

    def test_symbol_kinds_positionally_equal_to_mlir_input_arg_order(self):
        """symbol_kinds[i].arg_index equals the i-th input_arg parameter index
        in the emitted MLIR signature slot-for-slot.

        This pins the invariant a wrong-order/right-count bug would silently
        violate: the returned SymbolKind list must match the MLIR parameter
        order positionally, which is the same order the backend stores in
        inputSym_.
        """
        import regex as re

        # Three specs with arg_indices 2, 0, 1 — deliberately out of order.
        op_c = self._make_op_spec_with_hbm_args("c", [2])
        op_a = self._make_op_spec_with_hbm_args("a", [0])
        op_b = self._make_op_spec_with_hbm_args("b", [1])

        arg_map = {"c": 2, "a": 0, "b": 1}

        def fake(idx, op_spec, symbols, symbol_id_offset=0):
            ai = arg_map[op_spec.op]
            addr = 0x400000000 * (ai + 1)
            sym_id = -(symbol_id_offset + 1)
            symbols.append(addr)
            return _make_tiled_json(idx, sym_id), [addr], [{}], [SymbolKind.kernel(ai)]

        with patch(
            "torch_spyre._inductor.codegen.bundle.compile_op_spec",
            side_effect=fake,
        ):
            symbol_kinds = generate_bundle(
                "test_kernel",
                self.tmpdir,
                [op_c, op_a, op_b],
            )

        returned_arg_indices = [sk.arg_index for sk in symbol_kinds]
        # generate_bundle sorts by arg_index ascending.
        self.assertEqual(returned_arg_indices, [0, 1, 2])

        # Parse the MLIR signature to get the input_arg parameter order.
        mlir = _read_mlir(self.tmpdir)
        sig_match = re.search(r"func\.func @sdsc_bundle\(([^)]*)\)", mlir, re.DOTALL)
        self.assertIsNotNone(sig_match, "No @sdsc_bundle signature in MLIR")
        mlir_arg_indices = [
            int(m) for m in re.findall(r"%arg_(\d+)_base_addr", sig_match.group(1))
        ]

        # Positional equality: slot i of symbol_kinds matches slot i of the
        # MLIR signature — the invariant inputSym_[i] depends on.
        self.assertEqual(
            returned_arg_indices,
            mlir_arg_indices,
            "generate_bundle() return order does not match MLIR input_arg order",
        )

    def test_pool_param_prepended_to_returned_symbol_kinds(self):
        """When frontend_pool_allocation=True and a pool symbol is present,
        generate_bundle() prepends a pool SymbolKind at index 0 of the returned
        list, matching the %pool_base_addr input_arg<0> slot in the MLIR signature.

        This is the regression test for the off-by-one crash:
            symbolic_args count (N) does not match compiled symbol count (N+1)
        which occurred because the pool input_arg slot was emitted in the MLIR
        signature but absent from the returned SymbolKind list.
        """
        op_a = self._make_op_spec_with_hbm_args("a", [0])
        op_pool = OpSpec(
            op="pool_op",
            is_reduction=False,
            iteration_space={Symbol("c0"): (Integer(128), 1)},
            args=[
                TensorArg(
                    is_input=True,
                    arg_index=-1,
                    device_dtype=_FP16,
                    device_size=[2, 64],
                    device_coordinates=[Integer(0), Symbol("c0")],
                    allocation={"hbm_pool": 0x0},
                )
            ],
            op_info={},
        )
        call_count = [0]
        values = [0x400000000, 0x0]

        def fake(idx, op_spec, symbols, symbol_id_offset=0):
            i = call_count[0]
            call_count[0] += 1
            sym_id = -(symbol_id_offset + 1)
            symbols.append(values[i])
            kind = SymbolKind.kernel(0) if i == 0 else SymbolKind.pool()
            return _make_tiled_json(idx, sym_id), [values[i]], [{}], [kind]

        with (
            config.patch({"sdsc_cache": False}),
            patch(
                "torch_spyre._inductor.codegen.bundle.compile_op_spec",
                side_effect=fake,
            ),
            patch(
                "torch_spyre._inductor.codegen.bundle._spyre_config.frontend_pool_allocation",
                True,
            ),
        ):
            symbol_kinds = generate_bundle(
                "test_kernel",
                self.tmpdir,
                [op_a, op_pool],
                pool_size=1024,
            )

        # Pool SymbolKind must be first — matching input_arg<0> = %pool_base_addr.
        self.assertGreaterEqual(len(symbol_kinds), 1)
        self.assertTrue(symbol_kinds[0].is_pool, "Expected pool SymbolKind at index 0")

        # Kernel tensor SymbolKind follows at index 1.
        self.assertEqual(len(symbol_kinds), 2)
        self.assertEqual(symbol_kinds[1].arg_index, 0)

        # MLIR signature must have pool param first, then kernel tensor param.
        mlir = _read_mlir(self.tmpdir)
        self.assertIn("%pool_base_addr: !sdscbundle.input_arg<index>", mlir)
        self.assertIn("%arg_0_base_addr: !sdscbundle.input_arg<index>", mlir)
        sig_start = mlir.index("func.func @sdsc_bundle(")
        pool_pos = mlir.index("%pool_base_addr", sig_start)
        arg0_pos = mlir.index("%arg_0_base_addr", sig_start)
        self.assertLess(
            pool_pos,
            arg0_pos,
            "%pool_base_addr must precede %arg_0_base_addr in signature",
        )

    def test_same_kernel_arg_across_sdsc_deduped(self):
        """The same kernel arg address appearing in two SDSCs maps to one input_arg param."""
        # Simulates softmax: arg_index=0 appears in both op0 and op1.
        a = _make_minimal_op_spec("a")
        b = _make_minimal_op_spec("b")
        base = 0x400000000  # SEGMENT_OFFSETS[1], arg_index=0
        call_count = [0]

        def fake(idx, op_spec, symbols, symbol_id_offset=0):
            call_count[0] += 1
            sym_id = -(symbol_id_offset + 1)
            symbols.append(base)
            return _make_tiled_json(idx, sym_id), [base], [{}], [SymbolKind.kernel(0)]

        mlir = self._bundle([a, b], fake_compile=fake)

        # Only one input_arg param (deduped cross-SDSC)
        self.assertIn("%arg_0_base_addr: !sdscbundle.input_arg<index>", mlir)
        self.assertNotIn("%sym_0_2:", mlir)
        # Both sdsc_execute ops reference the same extracted name
        execute_lines = [ln for ln in mlir.splitlines() if "sdsc_execute" in ln]
        self.assertEqual(execute_lines[0].split("(")[1].split(")")[0], "%arg_0")
        self.assertEqual(execute_lines[1].split("(")[1].split(")")[0], "%arg_0")

    def test_same_arg_index_different_addresses_deduped(self):
        """Two SDSCs with the same arg_index but different addresses emit one param.

        Simulates a tiled kernel where each SDSC operates on a different slice
        of the same tensor (arg_index=0 at addr0 in op0, addr1 in op1).  The
        function signature must not repeat %arg_0_base_addr.
        """
        a = _make_minimal_op_spec("a")
        b = _make_minimal_op_spec("b")
        addr0 = 0x400000000
        addr1 = 0x400010000  # different address, same logical arg_index=0
        addrs = [addr0, addr1]
        call_count = [0]

        def fake(idx, op_spec, symbols, symbol_id_offset=0):
            i = call_count[0]
            call_count[0] += 1
            sym_id = -(symbol_id_offset + 1)
            symbols.append(addrs[i])
            return (
                _make_tiled_json(idx, sym_id),
                [addrs[i]],
                [{}],
                [SymbolKind.kernel(0)],
            )

        mlir = self._bundle([a, b], fake_compile=fake)

        # Only one input_arg param — no duplicate %arg_0_base_addr
        self.assertEqual(
            mlir.count("%arg_0_base_addr: !sdscbundle.input_arg<index>"), 1
        )
        self.assertEqual(
            mlir.count("!sdscbundle.input_arg<index>"), 2
        )  # param + extract
        # Both sdsc_execute ops reference the canonical extracted name %arg_0
        execute_lines = [ln for ln in mlir.splitlines() if "sdsc_execute" in ln]
        self.assertEqual(execute_lines[0].split("(")[1].split(")")[0], "%arg_0")
        self.assertEqual(execute_lines[1].split("(")[1].split(")")[0], "%arg_0")

    def test_pool_offset_constants_deduped(self):
        """Pool symbols with the same offset share one arith.addi SSA variable."""
        # Three pool symbols: offsets 0, 2048, 0.
        # Expected: 2 arith.constant + 2 arith.addi; sdsc_execute for op[2] reuses %sym_1.
        a = _make_minimal_op_spec("a")
        b = _make_minimal_op_spec("b")
        c = _make_minimal_op_spec("c")
        call_count = [0]
        pool_values = [0, 2048, 0]

        def fake(idx, op_spec, symbols, symbol_id_offset=0):
            i = call_count[0]
            call_count[0] += 1
            sym_id = -(symbol_id_offset + 1)
            symbols.append(pool_values[i])
            return (
                _make_tiled_json(idx, sym_id),
                [pool_values[i]],
                [{}],
                [SymbolKind.pool()],
            )

        mlir = self._bundle([a, b, c], fake_compile=fake, pool_size=4096)

        # Exactly two arith.constant / arith.addi pairs (offsets 0 and 2048)
        self.assertEqual(mlir.count("arith.constant 0 : index"), 1)
        self.assertEqual(mlir.count("arith.constant 2048 : index"), 1)
        self.assertEqual(mlir.count("arith.addi %pool"), 2)
        # op[0] and op[2] both use %pool_addr_0; op[1] uses %pool_addr_2048
        self.assertIn("sdscbundle.sdsc_execute (%pool_addr_0)", mlir)
        self.assertIn("sdscbundle.sdsc_execute (%pool_addr_2048)", mlir)
        execute_lines = [ln for ln in mlir.splitlines() if "sdsc_execute" in ln]
        self.assertEqual(execute_lines[0].split("(")[1].split(")")[0], "%pool_addr_0")
        self.assertEqual(
            execute_lines[1].split("(")[1].split(")")[0], "%pool_addr_2048"
        )
        self.assertEqual(execute_lines[2].split("(")[1].split(")")[0], "%pool_addr_0")


class TestGenerateBundleRequiresSymbolicArgs(unittest.TestCase):
    """generate_bundle must fail fast when bundle_symbolic_args is False.

    The SDSC path always emits symbolic HBM addresses; baked addressing is
    only meaningful on the (separately-gated) KTIR emitter path. Without
    this guard, disabling the flag on the default path would silently
    miscompile addresses instead of erroring.
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_raises_when_bundle_symbolic_args_false(self):
        a = _make_minimal_op_spec("a")
        with patch(
            "torch_spyre._inductor.codegen.bundle._spyre_config.bundle_symbolic_args",
            False,
        ):
            with self.assertRaises(AssertionError):
                generate_bundle("test_kernel", self.tmpdir, [a])


class TestSymbolKind(unittest.TestCase):
    """Unit tests for the SymbolKind dataclass."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_import(self):
        _ = SymbolKind  # importable as a top-level name

    def test_kernel_base_kind(self):
        sk = SymbolKind.kernel(0)
        self.assertEqual(sk.kind, "kernel")
        self.assertFalse(sk.is_derived)
        self.assertFalse(sk.is_pool)

    def test_kernel_derived_kind_carries_base_index_and_offset(self):
        sk = SymbolKind.kernel_derived(base_sym_idx=3, offset=512, arg_index=0)
        self.assertEqual(sk.kind, "kernel_derived")
        self.assertEqual(sk.base_sym_idx, 3)
        self.assertEqual(sk.offset, 512)
        self.assertTrue(sk.is_derived)
        self.assertFalse(sk.is_pool)

    def test_pool_kind(self):
        sk = SymbolKind.pool()
        self.assertEqual(sk.kind, "pool")
        self.assertFalse(sk.is_derived)
        self.assertTrue(sk.is_pool)

    def test_generate_sdsc_two_cores_emits_kernel_derived_with_base_idx(self):
        """With num_cores=2, the second per-core tiled symbol should be kernel_derived
        and carry the index of the first (kernel base) symbol."""

        s = Symbol("s")
        core_id = Symbol("core_id")

        # Mirror the existing TestGenerateSdscTiledSymbols multi-core test but
        # with arg_index=0 to exercise the kernel/kernel_derived kind path.
        # Use sym-path sentinel convention: start_address = arg_index = 0 for tile 0.
        tensor = SDSCArgs(
            layout="A",
            dim_order=[s],
            data_format=_FP16,
            scales={s: 1},
            strides={s: 128},
            offsets={s: 0},
            max_dim_sizes={s: -1},
            allocation={"hbm": 0},
            start_address=0,
            backGap={},
            arg_index=0,  # kernel arg → kinds should be kernel + kernel_derived
        )
        sdsc_spec = SDSCSpec(
            opfunc="add",
            execution_unit="sfp",
            data_format=_FP16,
            num_inputs=1,
            iteration_space={s: 32},
            num_cores=2,
            work_slices={s: 2},
            core_id_to_work_slice={s: Mod(core_id, 2)},
            padding={},
            layouts={
                "A": {"dim_order": [s], "stick_dim_order": [s], "stick_size": [64]}
            },
            args=[tensor],
            constants={},
            conv_params={},
            coordinate_masking={},
        )
        symbols: list[int] = []
        _, _, _, kinds = generate_sdsc(
            0,
            sdsc_spec,
            symbols,
            symbol_id_offset=0,
            tiled_symbols=[[s]],
        )
        self.assertEqual(len(kinds), 2)
        self.assertIsInstance(kinds[0], SymbolKind)
        self.assertEqual(kinds[0].kind, "kernel")
        self.assertIsInstance(kinds[1], SymbolKind)
        self.assertEqual(kinds[1].kind, "kernel_derived")
        self.assertEqual(kinds[1].base_sym_idx, 0)  # base is symbols[0]
        self.assertEqual(kinds[1].offset, symbols[1] - symbols[0])

    def test_generate_sdsc_derived_symbols_not_shared_across_tensors(self):
        """Two kernel tensors whose arg_index differs by one core's byte offset
        (64) give the same bare-int c>0 address (0 + 128 == 64 + 64); their c>0
        startAddressCoreCorelet_ entries must still get different symbol ids."""
        s = Symbol("s")
        core_id = Symbol("core_id")

        def tensor(arg_index):
            return SDSCArgs(
                layout="A",
                dim_order=[s],
                data_format=_FP16,
                scales={s: 1},
                strides={s: 128},
                offsets={s: 0},
                max_dim_sizes={s: -1},
                allocation={"hbm": arg_index},
                start_address=arg_index,
                backGap={},
                arg_index=arg_index,
            )

        sdsc_spec = SDSCSpec(
            opfunc="add",
            execution_unit="sfp",
            data_format=_FP16,
            num_inputs=1,
            iteration_space={s: 64},
            num_cores=4,
            work_slices={s: 4},
            core_id_to_work_slice={s: Mod(core_id, 4)},
            padding={},
            layouts={
                "A": {"dim_order": [s], "stick_dim_order": [s], "stick_size": [64]}
            },
            args=[tensor(0), tensor(64)],
            constants={},
            conv_params={},
            coordinate_masking={},
        )
        sdsc_json, _, _, _ = generate_sdsc(0, sdsc_spec, [])
        nodes = next(iter(sdsc_json.values()))["dscs_"][0]["add"]["scheduleTree_"]
        a_ids, b_ids = (
            {
                v
                for k, v in n["startAddressCoreCorelet_"]["data_"].items()
                if k != "[0, 0, 0]"
            }
            for n in nodes
        )
        self.assertFalse(a_ids & b_ids)

    def test_bundle_kernel_derived_no_backward_scan(self):
        """bundle.py uses SymbolKind.base_sym_idx directly — no backward scan needed.
        Two ops, same kernel arg but different per-core offsets share one param."""
        a = _make_minimal_op_spec("a")
        b = _make_minimal_op_spec("b")

        call_count = [0]

        def fake(idx, op_spec, symbols, symbol_id_offset=0):
            i = call_count[0]
            call_count[0] += 1
            base = 0x400000000
            off = 1024
            if i == 0:
                # op0: sym 0 = kernel base, sym 1 = kernel_derived +1024
                symbols.append(base)
                symbols.append(base + off)
                kinds = [SymbolKind.kernel(0), SymbolKind.kernel_derived(0, off, 0)]
                json0 = _make_tiled_json(idx, -(symbol_id_offset + 1))
                return json0, [base, base + off], [{}, {}], kinds
            else:
                # op1: reuses same derived offset — sym 2
                symbols.append(base + off)
                kinds = [SymbolKind.kernel_derived(0, off, 0)]
                json1 = _make_tiled_json(idx, -(symbol_id_offset + 1))
                return json1, [base + off], [{}], kinds

        with config.patch({"sdsc_cache": False}):
            with patch(
                "torch_spyre._inductor.codegen.bundle.compile_op_spec",
                side_effect=fake,
            ):
                generate_bundle(
                    "test_kernel",
                    self.tmpdir,
                    [a, b],
                )
        mlir = _read_mlir(self.tmpdir)

        # Only one input_arg param (the kernel base)
        self.assertIn("%arg_0_base_addr: !sdscbundle.input_arg<index>", mlir)
        self.assertNotIn("%sym_0_2:", mlir)
        # Derived address emitted once as arith.addi (deduped across both ops)
        self.assertEqual(mlir.count("arith.constant 1024"), 1)
        self.assertEqual(mlir.count("arith.addi %arg_0"), 1)
        # op0's execute has the kernel base; op1's execute has the derived %sym_N
        # Both refer to the same canonical derived SSA — no second arith.addi for op1
        self.assertIn("sdscbundle.sdsc_execute (%arg_0)", mlir)
        # op1 operand is the canonical derived var (%arg_0_core_1024), not a new addi
        execute_lines = [ln for ln in mlir.splitlines() if "sdsc_execute" in ln]
        op1_operand = execute_lines[1].split("(")[1].split(")")[0].strip()
        self.assertIn("arg_0_core", op1_operand)  # derived from arg_0 with offset
        self.assertNotIn("input_arg_extract", op1_operand)


class TestLoopInfoReductionField(unittest.TestCase):
    """LoopMember carries loop_tiled_reduction_dims parallel to loop_tiled_dims."""

    def test_field_present_and_defaults_to_empty(self):
        from torch_spyre._inductor.loop_node import LoopMember

        info = LoopMember(
            loop_group_id=(0,),
            loop_count=[Integer(4)],
            loop_tiled_dims=[[0]],
        )
        self.assertEqual(info.loop_tiled_reduction_dims, [])

    def test_field_can_be_set(self):
        from torch_spyre._inductor.loop_node import LoopMember

        info = LoopMember(
            loop_group_id=(0,),
            loop_count=[Integer(4)],
            loop_tiled_dims=[[]],
            loop_tiled_reduction_dims=[[0]],
        )
        self.assertEqual(info.loop_tiled_reduction_dims, [[0]])

    def test_nested_parallel_shape(self):
        """For a two-level nest, both fields have two sub-lists."""
        from torch_spyre._inductor.loop_node import LoopMember

        info = LoopMember(
            loop_group_id=(0, 0),
            loop_count=[Integer(2), Integer(4)],
            loop_tiled_dims=[[0], []],
            loop_tiled_reduction_dims=[[], [0]],
        )
        self.assertEqual(len(info.loop_tiled_dims), 2)
        self.assertEqual(len(info.loop_tiled_reduction_dims), 2)
        self.assertEqual(info.loop_tiled_reduction_dims[0], [])
        self.assertEqual(info.loop_tiled_reduction_dims[1], [0])


class TestDivideReductionRanges(unittest.TestCase):
    """_divide_reduction_ranges divides reduction_ranges, leaves ranges intact."""

    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        self._graph_ctx = V.set_graph_handler(GraphLowering(gm))
        self._graph_ctx.__enter__()

    def tearDown(self):
        self._graph_ctx.__exit__(None, None, None)

    def _make_reduction_op(self, ranges, reduction_ranges, reduction_type="sum"):
        from torch._inductor.ir import ComputedBuffer, Reduction, ReductionHint
        import torch

        data = Reduction(
            device=torch.device("cpu"),
            dtype=torch.float16,
            inner_fn=lambda idx, ridx: None,
            ranges=list(ranges),
            reduction_ranges=list(reduction_ranges),
            reduction_type=reduction_type,
            src_dtype=torch.float16,
            reduction_hint=ReductionHint.DEFAULT,
        )
        op = MagicMock(spec=ComputedBuffer)
        op.data = data
        op.get_name.return_value = "test_op"
        return op

    def test_basic_halves_reduction_range(self):
        from torch_spyre._inductor.wsr.coarse_tile import _divide_reduction_ranges

        op = self._make_reduction_op(
            ranges=[Integer(128)], reduction_ranges=[Integer(256)]
        )
        _divide_reduction_ranges(op, Integer(2), [0])
        self.assertEqual(op.data.reduction_ranges[0], Integer(128))
        self.assertEqual(op.data.ranges[0], Integer(128))  # output ranges untouched

    def test_empty_tiled_dims_is_noop(self):
        from torch_spyre._inductor.wsr.coarse_tile import _divide_reduction_ranges

        op = self._make_reduction_op(
            ranges=[Integer(128)], reduction_ranges=[Integer(64)]
        )
        _divide_reduction_ranges(op, Integer(4), [])
        self.assertEqual(op.data.reduction_ranges[0], Integer(64))  # unchanged

    def test_not_divisible_raises(self):
        from torch_spyre._inductor.wsr.coarse_tile import _divide_reduction_ranges

        op = self._make_reduction_op(
            ranges=[Integer(128)], reduction_ranges=[Integer(100)]
        )
        with self.assertRaises(Unsupported, msg="not divisible should raise"):
            _divide_reduction_ranges(op, Integer(3), [0])

    def test_divides_second_reduction_dim(self):
        from torch_spyre._inductor.wsr.coarse_tile import _divide_reduction_ranges

        op = self._make_reduction_op(
            ranges=[Integer(32)], reduction_ranges=[Integer(64), Integer(128)]
        )
        _divide_reduction_ranges(op, Integer(4), [1])
        self.assertEqual(op.data.reduction_ranges[0], Integer(64))  # untouched
        self.assertEqual(op.data.reduction_ranges[1], Integer(32))  # divided

    def test_named_output_dims_survive_reduction_dim_squeeze(self):
        from torch_spyre._inductor.wsr.coarse_tile import (
            _LogicalIterationSymbol,
            _apply_work_div_symbol_remap,
            _divide_reduction_ranges,
        )

        op = self._make_reduction_op(
            ranges=[Integer(512), Integer(704)],
            reduction_ranges=[Integer(128)],
        )
        before = (
            _LogicalIterationSymbol(("output", 0), Integer(512), Symbol("d0")),
            _LogicalIterationSymbol(("output", 1), Integer(704), Symbol("d1")),
            _LogicalIterationSymbol(("reduction", 0), Integer(128), Symbol("d2")),
        )
        after = (
            _LogicalIterationSymbol(("output", 0), Integer(512), Symbol("d0")),
            _LogicalIterationSymbol(("output", 1), Integer(704), Symbol("d1")),
        )
        op.work_div_loop_info = {  # type: ignore[attr-defined]
            Symbol("d0"): ["T"],
            Symbol("d1"): ["F"],
            Symbol("d2"): ["E"],
        }

        with patch_tiling_helper(
            "_capture_logical_iteration_symbols",
            side_effect=(before, after),
        ):
            remap = _divide_reduction_ranges(op, Integer(128), [0])
        _apply_work_div_symbol_remap(op, remap)

        self.assertEqual(
            op.work_div_loop_info,  # type: ignore[attr-defined]
            {Symbol("d0"): ["T"], Symbol("d1"): ["F"]},
        )

    def test_named_reduction_dim_is_captured_when_read_index_ignores_it(self):
        from torch._inductor.dependencies import MemoryDep, ReadWrites
        from torch_spyre._inductor.wsr.coarse_tile import (
            _apply_work_div_symbol_remap,
            _divide_reduction_ranges,
        )

        op = self._make_reduction_op(
            ranges=[Integer(16), Integer(2816)],
            reduction_ranges=[Integer(128)],
        )
        d0, d1, d2 = Symbol("d0"), Symbol("d1"), Symbol("d2")
        dep_ranges = {d0: Integer(16), d1: Integer(2816)}
        var_names = tuple(dep_ranges)
        size = tuple(dep_ranges.values())
        rw_before = ReadWrites(
            reads=OrderedSet([MemoryDep("input", 2816 * d0 + d1, var_names, size)]),
            writes=OrderedSet([MemoryDep("output", 2816 * d0 + d1, var_names, size)]),
            index_exprs=OrderedSet(),
            range_vars=[d0, d1, d2],
            var_ranges={**dep_ranges, d2: Integer(128)},
        )
        rw_after = ReadWrites(
            reads=rw_before.reads,
            writes=rw_before.writes,
            index_exprs=OrderedSet(),
            range_vars=[d0, d1],
            var_ranges=dep_ranges,
        )
        op.work_div_loop_info = {  # type: ignore[attr-defined]
            d0: ["T"],
            d1: ["H"],
            d2: ["E"],
        }

        with (
            patch_tiling_helper(
                "op_read_writes",
                side_effect=(rw_before, rw_after),
            ),
            patch_tiling_helper("invalidate_op_read_writes"),
        ):
            remap = _divide_reduction_ranges(op, Integer(128), [0])
        _apply_work_div_symbol_remap(op, remap)

        self.assertEqual(
            op.work_div_loop_info,  # type: ignore[attr-defined]
            {d0: ["T"], d1: ["H"]},
        )

    def test_fused_output_dims_allow_trailing_reduction_symbol_squeeze(self):
        from torch_spyre._inductor.wsr.coarse_tile import (
            _apply_work_div_symbol_remap,
            _divide_reduction_ranges,
        )

        output_sym = Symbol("d0")
        reduction_sym = Symbol("r0")
        op = self._make_reduction_op(
            ranges=[Integer(512), Integer(704)],
            reduction_ranges=[Integer(128)],
        )
        op.work_div_loop_info = {  # type: ignore[attr-defined]
            output_sym: ["T", "H"],
            reduction_sym: ["E"],
        }

        with (
            patch_tiling_helper(
                "_capture_logical_iteration_symbols",
                side_effect=Unsupported("fused output dimensions"),
            ),
            patch_tiling_helper(
                "iteration_space_from_op",
                side_effect=(
                    {output_sym: Integer(512 * 704), reduction_sym: Integer(128)},
                    {output_sym: Integer(512 * 704)},
                ),
            ),
            patch_tiling_helper("invalidate_op_read_writes") as invalidate,
        ):
            remap = _divide_reduction_ranges(op, Integer(128), [0])

        invalidate.assert_called_once_with(op)
        _apply_work_div_symbol_remap(op, remap)
        self.assertEqual(
            op.work_div_loop_info,  # type: ignore[attr-defined]
            {output_sym: ["T", "H"]},
        )


class TestLoopVarToReductionRangesPos(unittest.TestCase):
    """_loop_var_to_reduction_ranges_pos finds the position of a symbol in reduction_ranges."""

    def _make_op_with_rw(self, out_syms, red_syms):
        """Return a mock ComputedBuffer whose get_read_writes() reflects the given symbols.

        out_syms: list of sympy.Symbol appearing in both the input and output index
        red_syms: list of sympy.Symbol appearing only in the input index (reduction dims)
        """
        from torch._inductor.ir import ComputedBuffer, Reduction
        from torch._inductor.dependencies import MemoryDep

        data = MagicMock(spec=Reduction)
        data.reduction_ranges = [Integer(64)] * len(red_syms)

        op = MagicMock(spec=ComputedBuffer)
        op.data = data
        op.get_name.return_value = "test_op"

        # Output dep: index contains only out_syms
        out_dep = MagicMock(spec=MemoryDep)
        out_dep.index = (
            sympy.Add(*out_syms)
            if len(out_syms) > 1
            else (out_syms[0] if out_syms else sympy.Integer(0))
        )
        out_dep.index = sympy.sympify(out_dep.index)

        # Input dep: index contains out_syms + red_syms; ranges preserves insertion order
        in_dep = MagicMock(spec=MemoryDep)
        all_syms = out_syms + red_syms
        in_dep.index = sympy.Add(*all_syms) if len(all_syms) > 1 else all_syms[0]
        in_dep.index = sympy.sympify(in_dep.index)
        # dict preserves insertion order in Python 3.7+ — out dims first, then red dims
        in_dep.ranges = {s: Integer(64) for s in all_syms}

        rw = MagicMock()
        rw.reads = [in_dep]
        rw.writes = iter([out_dep])
        # Make iter(rw.writes) work for next()
        out_dep_list = [out_dep]
        rw.writes = out_dep_list
        op.get_read_writes.return_value = rw
        return op, red_syms

    def test_finds_reduction_symbol(self):
        from torch_spyre._inductor.wsr.coarse_tile import (
            _loop_var_to_reduction_ranges_pos,
        )

        i0 = sympy.Symbol("i0")
        r0 = sympy.Symbol("r0")
        op, red_syms = self._make_op_with_rw(out_syms=[i0], red_syms=[r0])
        result = _loop_var_to_reduction_ranges_pos(op, r0)
        self.assertEqual(result, 0)

    def test_returns_none_for_output_symbol(self):
        from torch_spyre._inductor.wsr.coarse_tile import (
            _loop_var_to_reduction_ranges_pos,
        )

        i0 = sympy.Symbol("i0")
        r0 = sympy.Symbol("r0")
        op, _ = self._make_op_with_rw(out_syms=[i0], red_syms=[r0])
        result = _loop_var_to_reduction_ranges_pos(op, i0)
        self.assertIsNone(result)


class TestReductionIdentityValues(unittest.TestCase):
    """_reduction_identity_value returns the correct monoid identity per reduction type."""

    def _identity(self, reduction_type):
        from torch_spyre._inductor.wsr.coarse_tile import _reduction_identity_value
        import torch

        return _reduction_identity_value(reduction_type, torch.float16)

    def test_sum(self):
        self.assertEqual(self._identity("sum"), 0)

    def test_xor_sum(self):
        self.assertEqual(self._identity("xor_sum"), 0)

    def test_any(self):
        self.assertEqual(self._identity("any"), 0)

    def test_prod(self):
        self.assertEqual(self._identity("prod"), 1)

    def test_max(self):
        self.assertEqual(self._identity("max"), float("-inf"))

    def test_min(self):
        self.assertEqual(self._identity("min"), float("inf"))

    def test_unknown_raises(self):
        from torch_spyre._inductor.wsr.coarse_tile import _reduction_identity_value
        import torch

        with self.assertRaises(RuntimeError):
            _reduction_identity_value("welford_reduce", torch.float16)

    def test_batchmatmul(self):
        """BATCH_MATMUL_OP identity value is 0 — partial products are summed."""
        from torch_spyre._inductor.constants import BATCH_MATMUL_OP

        self.assertEqual(self._identity(BATCH_MATMUL_OP), 0)


class TestCopyOpMetadataAttrCoverage(unittest.TestCase):
    """Unit test for pass_utils' _SPYRE_METADATA_ATTRS coverage."""

    def test_copy_op_metadata_no_longer_carries_old_attr_name(self):
        src = SimpleNamespace()
        src._coarse_tile_dim_advance = [{0: (64, 4)}]
        dst = SimpleNamespace()
        copy_op_metadata(src, dst)
        self.assertFalse(hasattr(dst, "_coarse_tile_dim_advance"))

    def test_copy_op_metadata_invalidates_read_copy_elision_record(self):
        from torch_spyre._inductor.read_copy_elision import ReadCopyElisionRecord

        src = SimpleNamespace()
        src._read_copy_elision_record = ReadCopyElisionRecord(
            consumer_name="op0",
            copy_name="copy0",
            source_name="weight",
            direct_inner_fn=lambda: None,
        )
        dst = SimpleNamespace()

        copy_op_metadata(src, dst)

        self.assertFalse(hasattr(dst, "_read_copy_elision_record"))

    def test_copy_op_metadata_keeps_undivided_extents(self):
        """A rebuild of an unevenly tiled op keeps the extents it was divided
        from; without them ``_undivided_ranges`` takes the rounded-up tile."""
        src = SimpleNamespace()
        setattr(src, UNDIVIDED_EXTENTS_ATTR, {0: 7})
        dst = SimpleNamespace()

        copy_op_metadata(src, dst)

        self.assertEqual(getattr(dst, UNDIVIDED_EXTENTS_ATTR), {0: 7})


class TestCoeffThroughFloor(unittest.TestCase):
    """Unit tests for pass_utils.coeff_through_floor.

    coeff_through_floor extends sympy.Expr.coeff(sym) to also find sym's
    coefficient when sym only appears inside a floor(...) wrapper -- the
    shape device_tile_advance_expr takes for stick-layout tensors (see
    views.tiling_expr_to_device_expr). Plain sympy.Expr.coeff(sym) returns 0
    for a symbol wrapped in floor(), even though it is a genuine free symbol.
    """

    def test_plain_mul_term_matches_coeff(self):
        """Non-floor-wrapped case: behaves exactly like .coeff(sym)."""
        s = Symbol("s")
        expr = 64 * s
        self.assertEqual(coeff_through_floor(expr, s), 64)
        self.assertEqual(coeff_through_floor(expr, s), expr.coeff(s))

    def test_floor_wrapped_term_extracts_coeff(self):
        """The exact shape from Task 6's investigation:
        floor(65536*sym) -- plain .coeff(sym) returns 0 here, this must
        return 65536."""
        s = Symbol("_tile_adv_op0_lvl0")
        expr = floor(65536 * s)
        self.assertEqual(expr.coeff(s), 0)  # the bug this helper fixes
        self.assertEqual(coeff_through_floor(expr, s), 65536)

    def test_multi_level_sum_with_one_floor_wrapped_term(self):
        """device_tile_advance_expr is a sum of one term per level; only
        the symbol actually queried should be extracted, regardless of
        whether its own term or a sibling term is floor-wrapped."""
        lvl0 = Symbol("_tile_adv_add_lvl0")
        lvl1 = Symbol("_tile_adv_add_lvl1")
        expr = floor(65536 * lvl0) + 32 * lvl1
        self.assertEqual(coeff_through_floor(expr, lvl0), 65536)
        self.assertEqual(coeff_through_floor(expr, lvl1), 32)

    def test_symbol_absent_returns_zero(self):
        s = Symbol("s")
        other = Symbol("other")
        expr = 64 * other
        self.assertEqual(coeff_through_floor(expr, s), sympy.S.Zero)

    def test_floor_wrapped_non_integer_coeff_raises_unsupported(self):
        """Tiles are always a whole number of sticks, so floor()'s
        division inside device_tile_advance_expr must always be exact.
        A non-integer extracted coefficient means an earlier pass or
        spyre_hint produced an invalid sub-stick tile boundary -- this
        must fail loudly, not silently truncate via int()."""
        s = Symbol("s")
        expr = floor(4 * s / 3)  # 4/3 does not reduce to an integer
        with self.assertRaises(Unsupported):
            coeff_through_floor(expr, s)

    def test_floor_wrapped_integer_reducing_division(self):
        """floor(k*sym/d) where d evenly divides k must return the
        reduced integer coefficient, not raise."""
        s = Symbol("s")
        expr = floor(128 * s / 2)
        self.assertEqual(coeff_through_floor(expr, s), 64)


# ===========================================================================
# Coarse tiling — the predicted frame and tiling-aware per-core views
# ===========================================================================


def _ftl_pointwise(shape, name="buf0", dtype=torch.float16, host_stride=None):
    """A genuine ComputedBuffer(Pointwise) with a FixedTiledLayout, built from a
    real ``inner_fn`` over a real ``InputBuffer`` -- so its deps carry Inductor's
    own ``sympy_index_symbol`` symbols and survive IR mutation.

    ``host_stride`` defaults to contiguous.  Pass a non-contiguous stride to
    build a transposed layout; the within-stick dim is then the innermost
    (stride-1) host dim rather than the last one.

    Requires an active graph handler (it registers buffers on
    ``V.graph.name_to_buffer``), which is why every class using it sets one up.
    This used to be a ``MagicMock(spec=Pointwise)`` with a mocked
    ``get_read_writes`` carrying plain ``sympy.symbols``. Those lack the
    ``integer``/``nonnegative`` assumptions real dep symbols have, so
    ``_stick_host_dim`` could never resolve the stick dim by coordinate identity
    and every caller silently fell back to size-based inference in
    ``_resize_device_layout`` -- including ``test_transposed_layout_host_strides``,
    whose whole point is a layout that defeats that inference.
    """
    from torch._inductor.ir import FlexibleLayout
    from torch_spyre._C import SpyreTensorLayout
    from torch_spyre._inductor.ir import FixedTiledLayout

    size = [int(s) for s in shape]
    if host_stride is None:
        stride = [int(s) for s in FlexibleLayout.contiguous_strides(size)]
    else:
        stride = [int(s) for s in host_stride]
    within_stick = stride.index(min(stride))
    dim_order = [i for i in range(len(size)) if i != within_stick] + [within_stick]

    return _real_pointwise_core(
        name,
        size,
        [
            FixedTiledLayout(
                "spyre:0",
                dtype,
                size,
                stride,
                SpyreTensorLayout(size, stride, dtype, list(range(len(size)))),
            )
        ],
        FixedTiledLayout(
            "spyre:0",
            dtype,
            size,
            stride,
            SpyreTensorLayout(size, stride, dtype, dim_order),
        ),
        device=torch.device("spyre:0"),
        dtype=dtype,
    )


def _ftl_pointwise_reading_twice(shape, permutation, name="buf0"):
    """``_ftl_pointwise`` whose op reads its one input a second time with its
    index permuted: ``in0[d0, d1, ...] + in0[d[p] for p in permutation]``.

    The two reads carry the same ``MemoryDep.name`` and differ only in index,
    which is what the resolver's per-axis read comparison looks at.
    """
    from torch._inductor.ir import ComputedBuffer, Pointwise, StorageBox, TensorBox

    template = _ftl_pointwise(shape, name=name)
    loader = TensorBox(StorageBox(V.graph.name_to_buffer[f"in0_{name}"])).make_loader()

    def inner_fn(index):
        return loader(index) + loader([index[p] for p in permutation])

    pw = Pointwise.create(
        device=template.get_device(),
        dtype=template.get_dtype(),
        inner_fn=inner_fn,
        ranges=list(template.data.ranges),
    )
    op = ComputedBuffer(name=name, layout=template.layout, data=pw.data.data)
    op.operation_name = name
    V.graph.name_to_buffer[name] = op
    return op


class TestPredictFrame(unittest.TestCase):
    """predict_frame == what coarse_tile actually applies, and mutates no IR."""

    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        self._graph_ctx = V.set_graph_handler(GraphLowering(gm))
        self._graph_ctx.__enter__()

    def tearDown(self):
        self._graph_ctx.__exit__(None, None, None)

    def _apply_and_compare(self, shape, tiling, levels, host_stride=None, op=None):
        if op is None:
            op = _ftl_pointwise(shape, host_stride=host_stride)

        # the predictor must not mutate the op.
        ranges_before = list(op.data.ranges)
        size_before = list(op.layout.size)
        frame = predict_frame(op, tiling)
        self.assertEqual(list(op.data.ranges), ranges_before)
        self.assertEqual(list(op.layout.size), size_before)

        pred_ranges = [int(r) for r in frame.ranges]
        pred_devsize = list(frame.layout.device_layout.device_size)
        pred_stride = [int(s) for s in frame.layout.stride]
        # stride_map too: it is the half of the device layout that carries the
        # ``-1`` singleton sentinel, and two frames can agree on device_size
        # while disagreeing on which dims are steppable.
        pred_stridemap = list(frame.layout.device_layout.stride_map)

        # mutate the IR and check that the mutation matches the predicted values
        op.dim_hints = tile_spec_to_dim_hints(op, tiling, list(range(len(tiling.axes))))
        _divide_like_the_lowering(op, levels)

        self.assertEqual(pred_ranges, [int(r) for r in op.data.ranges])
        self.assertEqual(pred_devsize, list(op.layout.device_layout.device_size))
        self.assertEqual(pred_stride, [int(s) for s in op.layout.stride])
        self.assertEqual(pred_stridemap, list(op.layout.device_layout.stride_map))

    def test_a_symbolic_dim_refuses_a_tiling_on_a_static_dim(self):
        """A dim left symbolic by a recompile for a second shape leaves the op
        untileable even on its static dims: the applier reads every extent of
        a tiled op as an int. Prediction returns ``None`` and lowering raises
        ``Unsupported`` for it, both on the resolver's reason."""
        from torch._dynamo.source import ConstantSource

        shape, tiling = (4, 8, 256), TileSpec((TileAxis(1, 2),))
        static = _ftl_pointwise(shape, name="static")
        self.assertIsNotNone(predict_frame(static, tiling))  # non-vacuity
        s0 = V.graph.sizevars.shape_env.create_symbol(4, ConstantSource("s0"))
        op = _ftl_pointwise(shape, name="symbolic")
        object.__setattr__(op.data, "ranges", [s0, Integer(8), Integer(256)])
        op.layout.size = [s0, Integer(8), Integer(256)]

        self.assertIsNone(predict_frame(op, tiling))
        _, reason = try_resolve_tile_axis_loop_vars(op, tiling)
        self.assertIn(f"symbolic output range {s0}", reason)
        with self.assertRaisesRegex(Unsupported, f"symbolic output range {s0}"):
            tile_spec_to_dim_hints(op, tiling, [0])
        # The untiled frame is still the op's own.
        self.assertIsNotNone(predict_frame(op, TileSpec()))

    def test_a_symbolic_stride_refuses_a_tiling_over_static_sizes(self):
        """A mutation op inherits its target view's strides, so its stride can
        be symbolic while every size and range is static. The applier orders
        strides by value, so the op is untileable all the same."""
        from torch._dynamo.source import ConstantSource

        shape, tiling = (4, 8, 256), TileSpec((TileAxis(1, 2),))
        s0 = V.graph.sizevars.shape_env.create_symbol(8, ConstantSource("s0"))
        op = _ftl_pointwise(shape, name="symbolic_stride")
        self.assertIsNotNone(predict_frame(op, tiling))  # non-vacuity
        op.layout.stride = [256 * s0, Integer(256), Integer(1)]

        self.assertIsNone(predict_frame(op, tiling))
        _, reason = try_resolve_tile_axis_loop_vars(op, tiling)
        self.assertIn("symbolic layout metadata", reason)
        with self.assertRaisesRegex(Unsupported, "symbolic layout metadata"):
            tile_spec_to_dim_hints(op, tiling, [0])
        self.assertIsNotNone(predict_frame(op, TileSpec()))

    def test_single_output_axis(self):
        self._apply_and_compare(
            (512, 256, 128), TileSpec((TileAxis(0, 4),)), [(0, Integer(4))]
        )

    @staticmethod
    def _reading_rows(shape, held, name):
        """A pointwise op over ``shape`` whose one input holds ``held`` rows
        on the device, so dim 0 may be tiled into padding up to ``held``."""
        from torch._inductor.ir import FlexibleLayout
        from torch_spyre._C import SpyreTensorLayout
        from torch_spyre._inductor.ir import FixedTiledLayout

        dtype = torch.float16
        size = [int(s) for s in shape]
        stride = [int(s) for s in FlexibleLayout.contiguous_strides(size)]
        held_size = [held, *size[1:]]
        dims = list(range(len(size)))
        return _real_pointwise_core(
            name,
            size,
            [
                FixedTiledLayout(
                    "spyre:0",
                    dtype,
                    held_size,
                    stride,
                    SpyreTensorLayout(held_size, stride, dtype, dims),
                )
            ],
            FixedTiledLayout(
                "spyre:0",
                dtype,
                size,
                stride,
                SpyreTensorLayout(size, stride, dtype, dims),
            ),
            device=torch.device("spyre:0"),
            dtype=dtype,
        )

    def test_an_uneven_output_axis(self):
        """3 tiles of 4 over 10 rows (#741 stage 2): the frame is one tile of
        4 rows, as the lowering divides it, over a source holding 12."""
        tiling = TileSpec((TileAxis(0, 3),))
        op = self._reading_rows((10, 64), held=12, name="uneven")
        self.assertEqual([int(r) for r in predict_frame(op, tiling).ranges], [4, 64])
        self._apply_and_compare(None, tiling, [(0, Integer(3))], op=op)

    def test_the_allocator_sizes_an_uneven_tile_and_its_padding(self):
        """What the solve prices an uneven tiling by: its footprint is the
        predicted tile of 4 rows, not 10 / 3 of them, and it runs the op over
        12 rows of a device extent of 10."""
        from torch_spyre._inductor.scratchpad.allocator import (
            _uneven_padded_extents,
            _uneven_tile_sizes,
        )
        from torch_spyre._inductor.optimizer.tiling import CoreDivisionAndTiling

        op = self._reading_rows((10, 64), held=12, name="sized")
        even, uneven = (TileSpec((TileAxis(0, count),)) for count in (2, 3))
        buffer = box(
            "sized",
            10 * 64 * 2,
            [0, 1],
            core_divisions=[
                CoreDivisionAndTiling(),
                CoreDivisionAndTiling(tiling=even),
                CoreDivisionAndTiling(tiling=uneven),
            ],
        )
        buffer.tile_sizes = _uneven_tile_sizes(op, buffer)
        self.assertEqual(buffer.tile_sizes, {uneven: 4 * 64 * 2})
        self.assertEqual([buffer.per_core_size(i) for i in range(3)], [1280, 640, 512])
        buffer.padded_extents = _uneven_padded_extents(op, buffer)
        self.assertEqual(buffer.padded_extents, {0: (10, 10)})
        self.assertEqual(
            [buffer.padded_extent(0, cd.tiling) for cd in buffer.core_divisions],
            [10, 10, 12],
        )
        self.assertEqual(
            [buffer.padding(0, cd.tiling) for cd in buffer.core_divisions], [0, 0, 2]
        )
        self.assertEqual(
            [buffer.padded_size(cd.tiling) for cd in buffer.core_divisions],
            [1280, 1280, 1536],
        )

    def test_an_uneven_output_axis_over_an_unpadded_source_is_refused(self):
        tiling = TileSpec((TileAxis(0, 3),))
        op = self._reading_rows((10, 64), held=10, name="unpadded")
        self.assertIsNone(predict_frame(op, tiling))
        self.assertIn("arrive padded", _rejection_reason(op, tiling))
        self.assertIsNotNone(predict_frame(op, TileSpec((TileAxis(0, 2),))))

    def test_non_outermost_axis(self):
        self._apply_and_compare(
            (256, 512, 64), TileSpec((TileAxis(1, 8),)), [(0, Integer(8))]
        )

    def test_transposed_layout_host_strides(self):
        """A non-contiguous committed layout must predict ``compute_tile_stride``
        strides, not ``contiguous_strides(new_size)``.

        Shape [4, 128, 128] stored with dim1 innermost: tiling dim1 by 2 gives
        applied strides [8192, 1, 64], while contiguous strides over the tiled
        size would be [8192, 128, 1] -- a silent reordering that ``predict_frame``
        would then feed to ``_rescale_index`` as the tile strides.
        """
        self._apply_and_compare(
            (4, 128, 128),
            TileSpec((TileAxis(1, 2),)),
            [(0, Integer(2))],
            host_stride=[16384, 1, 128],
        )

    def test_untiled_frame_is_the_committed_layout(self):
        op = _ftl_pointwise((256, 128))
        frame = predict_frame(op, TileSpec())
        self.assertIs(frame.layout, op.layout)
        self.assertEqual([int(r) for r in frame.ranges], [256, 128])

    def test_outer_axis_tiled_to_unit_extent(self):
        """A dim tiled down to a per-tile extent of 1 still predicts exactly.

        Applying such a tiling squeezes that dim out of the op's *iteration
        space* (``index_vars_squeeze`` drops size-1 dims and renumbers the
        survivors), which is why ``_predict_iter_space`` documents a pre-tiling
        symbol namespace. The layout is untouched by that: ``_divide_ranges``
        keeps the unit dim at full rank, so size, stride and ``device_size``
        must still match the applied op exactly.
        """
        self._apply_and_compare(
            (4, 256, 128), TileSpec((TileAxis(0, 4),)), [(0, Integer(4))]
        )

    def test_middle_axis_tiled_to_unit_extent(self):
        """Same, with the collapsed dim in the middle.

        The sharper case: the applied op renumbers the *trailing* symbols
        around the hole, so a predictor that squeezed would have to renumber
        too. Layout parity must hold regardless.
        """
        self._apply_and_compare(
            (512, 256, 128), TileSpec((TileAxis(1, 256),)), [(0, Integer(256))]
        )


class TestPredictFrameReduction(unittest.TestCase):
    """``predict_frame`` == what the applier does, for *reduction* axes.

    ``TestPredictFrame`` covers only output axes, so until this class every
    reduction assertion in the predictor suite compared the predictor against
    itself and none against the applier. A reduction ``host_dim`` is resolved
    against the squeezed ``reduction_loop_vars`` but divides an entry of
    ``reduction_ranges``, and only the applier says which entry, so only a test
    that pairs the two can catch the frames drifting apart.

    Applies via ``build_loop_tiling_plan`` + ``lower_loop_tiling`` rather than
    ``tile_groups``: the full entry point also runs
    ``_lower_reduction``, whose accumulator construction lowers a real
    ``spyre.empty`` FX node that this harness cannot provide (see
    ``TestApplyPlanTiledDims``' docstring). That is the right scope anyway --
    ``predict_frame`` predicts the *frame*, and deliberately does not predict
    the accumulator/fill/combine buffers.
    """

    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        self._graph_ctx = V.set_graph_handler(GraphLowering(gm))
        self._graph_ctx.__enter__()

    def tearDown(self):
        self._graph_ctx.__exit__(None, None, None)

    @staticmethod
    def _op(ranges, reduction_ranges, shape, stride, name, hints):
        return _make_real_reduction_op(
            ranges=[Integer(r) for r in ranges],
            reduction_ranges=[Integer(r) for r in reduction_ranges],
            input_shape_stride=(shape, stride),
            name=name,
            hints=hints,
        )

    def _apply_and_compare(self, op, tiling, hint_id=1):
        """Predict, apply, and require the two to agree on the whole frame.

        The hints are lowered from ``tiling`` through ``tile_spec_to_dim_hints``
        rather than taken from ``_make_real_reduction_op``'s ``hints``
        parameter. That parameter mints ``d{len(ranges) + red_pos}``, which
        assumes the reduction symbols are numbered densely over
        ``reduction_ranges`` -- false as soon as a size-1 reduction dim is
        squeezed away, and the hint then names a symbol the op does not carry,
        so the applier silently tiles nothing. Going through the real lowering
        is both faithful (it is what ``apply_tilings`` does) and immune to
        that, and it mirrors ``TestPredictFrame._apply_and_compare``.
        """
        ranges_before = list(op.data.ranges)
        red_before = list(op.data.reduction_ranges)
        frame = predict_frame(op, tiling)
        self.assertIsNotNone(frame)
        # prediction mutates nothing
        self.assertEqual(list(op.data.ranges), ranges_before)
        self.assertEqual(list(op.data.reduction_ranges), red_before)

        pred_ranges = [int(r) for r in frame.ranges]
        pred_red = [int(r) for r in frame.reduction_ranges]

        op.dim_hints = tile_spec_to_dim_hints(op, tiling, [hint_id])
        levels = [(hint_id, Integer(tiling.axes[0].count))]
        _divide_like_the_lowering(op, levels)

        # the applier must actually have tiled something
        self.assertNotEqual(
            [int(r) for r in op.data.reduction_ranges],
            [int(r) for r in red_before],
            "the applier left reduction_ranges untouched -- the hint did not "
            "resolve onto a reduction dim, so this compares nothing",
        )
        self.assertEqual(pred_red, [int(r) for r in op.data.reduction_ranges])
        self.assertEqual(pred_ranges, [int(r) for r in op.data.ranges])
        return frame

    def test_reduction_axis_matches_the_applied_reduction_ranges(self):
        # out[d0] = sum_{d1} in[d0, d1]; tile the reduction dim by 4.
        op = self._op([8], [16], [8, 16], [16, 1], "pfr_basic", ((1, 1),))
        self._apply_and_compare(op, TileSpec((TileAxis(0, 4, is_reduction=True),)))

    def test_reduction_axis_leaves_output_ranges_alone(self):
        """A reduction axis shrinks ``reduction_ranges`` only -- the op's own
        output buffer is the accumulator and keeps its full output extent."""
        op = self._op([8], [16], [8, 16], [16, 1], "pfr_outonly", ((1, 1),))
        frame = self._apply_and_compare(
            op, TileSpec((TileAxis(0, 2, is_reduction=True),))
        )
        self.assertEqual([int(r) for r in frame.ranges], [8])
        self.assertEqual([int(r) for r in frame.reduction_ranges], [8])

    def test_second_reduction_dim_matches_the_applier(self):
        """A reduction axis past position 0, so a prediction that divided a
        different ``reduction_ranges`` entry than the applier would disagree."""
        op = self._op([8], [8, 16], [8, 8, 16], [128, 16, 1], "pfr_second", ((1, 2),))
        frame = self._apply_and_compare(
            op, TileSpec((TileAxis(1, 4, is_reduction=True),))
        )
        self.assertEqual([int(r) for r in frame.reduction_ranges], [8, 4])

    def test_unit_reduction_dim_matches_the_applier(self):
        """With a size-1 reduction dim the squeezed and unsqueezed frames differ.

        ``reduction_ranges=[1, 8, 16]`` squeezes to two loop variables, so
        ``host_dim`` 0 names the extent-8 dim and ``host_dim`` 1 the extent-16
        dim, at ``reduction_ranges`` entries 1 and 2. A prediction that divided
        the entry at ``host_dim`` would disagree with the applier on both.
        """
        for host_dim, count, expected in ((0, 2, [1, 4, 16]), (1, 4, [1, 8, 4])):
            with self.subTest(host_dim=host_dim):
                op = self._op(
                    [8],
                    [1, 8, 16],
                    [8, 1, 8, 16],
                    [128, 128, 16, 1],
                    f"pfr_unit{host_dim}",
                    ((1, 2),),
                )
                spec = TileSpec((TileAxis(host_dim, count, is_reduction=True),))
                frame = self._apply_and_compare(op, spec)
                self.assertEqual([int(r) for r in frame.reduction_ranges], expected)


class TestPredictIterSpaceNamespace(unittest.TestCase):
    """``_predict_iter_space`` reports the *pre-tiling* symbol namespace.

    Pinning both halves, because the divergence is silent: the two namespaces
    overlap, so pairing a predicted frame with a post-apply dep reads the wrong
    dim instead of raising. Squeezing the predictor to "match" the applied op
    would break its real contract -- ``_prepare_per_core_view`` builds
    ``dep_coeff`` as ``{sym: dep.index.coeff(sym) for sym in iter_space}``
    against the op's *committed*, untiled ``MemoryDep``.
    """

    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        self._graph_ctx = V.set_graph_handler(GraphLowering(gm))
        self._graph_ctx.__enter__()

    def tearDown(self):
        self._graph_ctx.__exit__(None, None, None)

    def _extents(self, space):
        return {str(sym): int(extent) for sym, extent in space.items()}

    def test_unit_extent_symbol_is_kept_and_not_renumbered(self):
        from torch_spyre._inductor.pass_utils import (
            invalidate_op_read_writes,
            iteration_space_from_op,
        )
        from torch_spyre._inductor.wsr.tile_prediction import _predict_iter_space

        ranges = [4, 128, 256]
        op = _make_real_pointwise_op(ranges, [(ranges, None)], name="pred_ns")
        self.assertEqual(
            self._extents(iteration_space_from_op(op)),
            {"d0": 4, "d1": 128, "d2": 256},
        )

        # Predicted: keys unchanged, only the tiled extent divides -- the
        # collapsed dim keeps its symbol at extent 1.
        predicted = _predict_iter_space(op, TileSpec((TileAxis(1, 128),)))
        self.assertEqual(self._extents(predicted), {"d0": 4, "d1": 1, "d2": 256})

        # Applied: the unit dim loses its symbol and d2 renumbers to d1, so
        # ``d1`` means a different dim in each namespace.
        _divide_ranges(op, Integer(128), tiled_dims=[1])
        invalidate_op_read_writes(op)
        self.assertEqual(
            self._extents(iteration_space_from_op(op)), {"d0": 4, "d1": 256}
        )

    def test_namespaces_agree_when_no_dim_collapses(self):
        from torch_spyre._inductor.pass_utils import (
            invalidate_op_read_writes,
            iteration_space_from_op,
        )
        from torch_spyre._inductor.wsr.tile_prediction import _predict_iter_space

        ranges = [4, 128, 256]
        op = _make_real_pointwise_op(ranges, [(ranges, None)], name="pred_ns_ok")
        predicted = _predict_iter_space(op, TileSpec((TileAxis(0, 2),)))
        _divide_ranges(op, Integer(2), tiled_dims=[0])
        invalidate_op_read_writes(op)
        self.assertEqual(
            self._extents(predicted), self._extents(iteration_space_from_op(op))
        )


class TestValidateTiling(unittest.TestCase):
    """``_rejection_reason`` gates ``predict_frame`` on exactly the conditions
    ``tile_spec_to_dim_hints`` refuses to lower, plus the ones only prediction
    reaches.

    Before this gate the predictors skipped an unresolvable axis silently while
    ``predict_frame`` divided ``ranges`` and the output layout for it anyway --
    yielding a frame whose ranges said "tiled" and whose ``iter_space`` said
    "untiled", priced by the solver as if consistent and only refused later at
    apply time. Each case below must return ``None`` instead of that frame:
    prediction rejects by value, since a caller enumerating candidates drops an
    unpredictable one rather than failing the compile.
    """

    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        self._graph_ctx = V.set_graph_handler(GraphLowering(gm))
        self._graph_ctx.__enter__()

    def tearDown(self):
        self._graph_ctx.__exit__(None, None, None)

    def _reduction_op(self, ranges, reduction_ranges, shape, stride, name):
        return _make_real_reduction_op(
            ranges=[Integer(r) for r in ranges],
            reduction_ranges=[Integer(r) for r in reduction_ranges],
            input_shape_stride=(shape, stride),
            name=name,
            hints=((len(ranges), 0),),
        )

    def test_reduction_axis_on_pointwise_rejected(self):
        # Previously swallowed: reduction_loop_vars' own
        # ``assert isinstance(op.data, Reduction)`` was caught as AssertionError
        # and the axis skipped -- which also made the guard dead under ``-O``.
        op = _ftl_pointwise((512, 256), name="val_pw_red")
        spec = TileSpec((TileAxis(0, 2, is_reduction=True),))
        self.assertIsNone(predict_frame(op, spec))

    def test_an_uneven_reduction_count_is_refused(self):
        # Only an output range may run into padding (#741 stage 2): the
        # padding of a reduced input would be summed into the result.
        op = self._reduction_op([8], [10], [8, 10], [10, 1], "val_red_uneven")
        spec = TileSpec((TileAxis(0, 2, is_reduction=True),))
        self.assertIsNotNone(predict_frame(op, spec))  # non-vacuity
        spec = TileSpec((TileAxis(0, 3, is_reduction=True),))
        self.assertIsNone(predict_frame(op, spec))

    def test_reduction_host_dim_out_of_bounds_rejected(self):
        op = self._reduction_op([8], [16], [8, 16], [16, 1], "val_red_oob")
        spec = TileSpec((TileAxis(1, 2, is_reduction=True),))  # only 1 red var
        self.assertIsNone(predict_frame(op, spec))

    def test_reduction_host_dim_indexes_the_squeezed_loop_vars(self):
        """``host_dim`` counts reduction loop variables, and a size-1 dim has
        none: ``reduction_ranges=[1, 16]`` has one, so host_dim 1 does not
        lower."""
        op = self._reduction_op([8], [1, 16], [8, 1, 16], [16, 16, 1], "val_red_sq")
        spec = TileSpec((TileAxis(1, 2, is_reduction=True),))
        self.assertIsNone(predict_frame(op, spec))

    def test_axis_rejection_is_the_resolvers(self):
        """Prediction does not restate axis legality: it reports the shared
        resolver's own reason, so it refuses exactly what lowering refuses.

        host_dim 2 on ``[1, 8, 16]`` is inside its three ``reduction_ranges``
        entries but past its two reduction loop variables, so a check that
        counted raw entries would accept it.
        """
        from torch_spyre._inductor.scratchpad.coarse_tiling import (
            try_resolve_tile_axis_loop_vars,
        )

        op = self._reduction_op(
            [8], [1, 8, 16], [8, 1, 8, 16], [128, 128, 16, 1], "val_red_unit"
        )
        spec = TileSpec((TileAxis(2, 2, is_reduction=True),))
        loop_vars, reason = try_resolve_tile_axis_loop_vars(op, spec)
        self.assertIsNone(loop_vars)
        self.assertEqual(_rejection_reason(op, spec), reason)
        self.assertIsNone(predict_frame(op, spec))

    def test_reduction_ranges_and_iter_space_agree_on_the_tiled_dim(self):
        """Divide the dim ``host_dim`` names in both halves of the frame.

        ``reduction_ranges`` and ``iter_space`` are divided separately, so a
        prediction that resolved ``host_dim`` in one frame and divided in the
        other would report one dim tiled in ``reduction_ranges`` and a different
        one in ``iter_space``.
        """
        op = self._reduction_op([8], [8, 16], [8, 8, 16], [128, 16, 1], "val_red_agree")
        red_vars = reduction_loop_vars(op)
        frame = predict_frame(op, TileSpec((TileAxis(1, 4, is_reduction=True),)))
        self.assertIsNotNone(frame)
        # position 1 (extent 16) quartered; the extent-8 dim untouched ...
        self.assertEqual([int(r) for r in frame.reduction_ranges], [8, 4])
        # ... and iter_space agrees about *which* dim moved.
        self.assertEqual(int(frame.iter_space[red_vars[0]]), 8)
        self.assertEqual(int(frame.iter_space[red_vars[1]]), 4)

    def test_output_host_dim_out_of_bounds_rejected(self):
        op = _ftl_pointwise((512, 256), name="val_out_oob")
        spec = TileSpec((TileAxis(4, 2),))
        self.assertIsNone(predict_frame(op, spec))

    def test_multi_symbol_output_coord_rejected(self):
        """A host coordinate that is a compound expression has no single loop
        var to tile -- the one guard nothing upstream filters on."""
        op = _ftl_pointwise((512, 256), name="val_multi_sym")
        d0, d1 = sympy.symbols("d0 d1")
        with patch(
            "torch_spyre._inductor.scratchpad.coarse_tiling.op_out_coords",
            return_value=[d0 * 4 + d1, d1],
        ):
            self.assertIsNone(predict_frame(op, TileSpec((TileAxis(0, 2),))))

    def test_output_coord_outside_iteration_space_rejected(self):
        """A coordinate whose one symbol the op does not loop over -- an
        indirect-index symbol, or an enclosing ``for_each_tile`` loop's
        variable, both of which ``op_out_coords`` can surface -- has no loop of
        the op's own to tile. Lowering, enumeration and prediction all refuse
        it, through the one resolver."""
        from torch_spyre._inductor.scratchpad.coarse_tiling import (
            try_resolve_tile_axis_loop_vars,
        )
        from torch_spyre._inductor.wsr.enumerate_tilings import _lowering_rejection

        op = _ftl_pointwise((512, 256), name="val_not_iter_var")
        spec = TileSpec((TileAxis(0, 2),))
        # Not vacuous: with its real coordinates the same axis resolves.
        self.assertIsNotNone(try_resolve_tile_axis_loop_vars(op, spec)[0])
        with patch(
            "torch_spyre._inductor.scratchpad.coarse_tiling.op_out_coords",
            return_value=[sympy_index_symbol("indirect0"), sympy_index_symbol("d1")],
        ):
            loop_vars, reason = try_resolve_tile_axis_loop_vars(op, spec)
            self.assertIsNone(loop_vars)
            with self.assertRaises(Unsupported):
                tile_spec_to_dim_hints(op, spec, [0])
            self.assertIsNotNone(_lowering_rejection(op, TileAxis(0, 2)))
            self.assertEqual(_rejection_reason(op, spec), reason)
            self.assertIsNone(predict_frame(op, spec))

    def test_untiled_spec_accepted(self):
        op = _ftl_pointwise((512, 256), name="val_untiled")
        self.assertIsNone(_rejection_reason(op, TileSpec()))
        self.assertIsNotNone(predict_frame(op, TileSpec()))

    def test_accepted_frame_divides_ranges_and_iter_space_together(self):
        """The positive half: on a spec that validates, the two halves of the
        frame agree. This is what a silently-skipped axis used to break."""
        op = _ftl_pointwise((512, 256), name="val_consistent")
        frame = predict_frame(op, TileSpec((TileAxis(0, 4),)))
        self.assertEqual([int(r) for r in frame.ranges], [128, 256])
        d0 = sympy_index_symbol("d0")
        self.assertEqual(int(frame.iter_space[d0]), int(frame.ranges[0]))

    def test_non_tiled_output_layout_rejected(self):
        """A plain ``FixedLayout`` output carries no ``device_layout``.

        ``_divide_ranges`` skips the device-layout rebuild for one and tiles the
        op anyway, so this is a case application accepts and prediction must
        refuse. It used to escape as ``AttributeError: 'FixedLayout' object has
        no attribute 'device_layout'``, which a caller pruning candidates on a
        ``None`` return would not survive.
        """
        from torch._inductor.ir import FixedLayout

        op = _ftl_pointwise((512, 256), name="val_plain_layout")
        op.layout = FixedLayout(
            torch.device("spyre:0"), torch.float16, [512, 256], [256, 1]
        )
        self.assertIsNone(predict_frame(op, TileSpec((TileAxis(0, 4),))))

    def test_unresizable_device_layout_rejected(self):
        """A device dim folding two host dims -- the attention output
        ``[1, 64, hq, 128]`` lays heads and head_dim's outer stick out as one --
        cannot be resized to any tile. ``_resize_device_layout`` raises on it,
        which used to escape ``predict_frame``."""
        from torch_spyre._C import SpyreTensorLayout

        op = _ftl_pointwise((1, 64, 40, 128), name="val_folded")
        spec = TileSpec((TileAxis(1, 2),))
        self.assertIsNotNone(predict_frame(op, spec))  # non-vacuity
        dl = op.layout.device_layout
        op.layout.device_layout = SpyreTensorLayout(
            [64, 80, 1, 64],
            [5120, 64, 0, 1],
            dl.device_dtype,
            {(0,): 64, (1,): 80, (2, 3): 64},
            dl.element_arrangement,
        )
        self.assertIsNone(predict_frame(op, spec))

    def test_underivable_tile_stride_rejected(self):
        """A padded outer stride the cumulative tile count does not divide --
        ``[3, 3, 128]`` at strides ``[512, 128, 1]``, dim 1 split three ways --
        has no tile stride. ``compute_tile_stride`` raises on it, which used to
        escape ``predict_frame``."""
        spec = TileSpec((TileAxis(1, 3),))
        contiguous = _ftl_pointwise((3, 3, 128), name="val_contiguous")
        self.assertIsNotNone(predict_frame(contiguous, spec))  # non-vacuity
        op = _ftl_pointwise(
            (3, 3, 128), name="val_padded_stride", host_stride=(512, 128, 1)
        )
        self.assertIsNone(predict_frame(op, spec))

    def test_indivisible_extent_over_an_unpadded_source_returns_none(self):
        """Coarse tiling emits equal-sized tiles, so a count that does not
        divide its extent runs the last tile into padding (#741 stage 2). Its
        input holds only the extent, so the gate refuses it with
        ``uneven_tiling_reason``'s reason, as the lowering would."""
        op = _ftl_pointwise((300, 256), name="val_indivisible")
        self.assertIn(
            "arrive padded", _rejection_reason(op, TileSpec((TileAxis(0, 8),)))
        )
        self.assertIsNone(predict_frame(op, TileSpec((TileAxis(0, 8),))))
        # ... and the divisible neighbour on the same op still predicts.
        frame = predict_frame(op, TileSpec((TileAxis(0, 4),)))
        self.assertIsNotNone(frame)
        self.assertEqual([int(r) for r in frame.ranges], [75, 256])

    def test_layout_gate_is_scoped_to_output_axes(self):
        """The gate mirrors ``_divide_ranges``: only an output axis rebuilds the
        layout, so a reduction-only spec must still predict on a plain
        ``FixedLayout``.

        ``_make_real_reduction_op`` builds exactly that, which is why gating
        every tiled spec on ``FixedTiledLayout`` would reject ops that predict
        fine today. The frame's ``layout`` is then whatever the op committed --
        untouched, and never read as a per-tile layout, since a reduction axis
        leaves the output buffer at full extent.
        """
        from torch._inductor.ir import FixedLayout
        from torch_spyre._inductor.ir import FixedTiledLayout

        op = self._reduction_op([8], [16], [8, 16], [16, 1], "val_red_plain")
        self.assertIsInstance(op.layout, FixedLayout)
        self.assertNotIsInstance(op.layout, FixedTiledLayout)

        frame = predict_frame(op, TileSpec((TileAxis(0, 2, is_reduction=True),)))
        self.assertIs(frame.layout, op.layout)
        self.assertEqual([int(r) for r in frame.reduction_ranges], [8])

    def test_two_reads_of_one_input_are_compared_per_axis(self):
        """``a + a.permute(0, 2, 1, 3)`` reads one input two ways. Dim 0 is
        walked the same way by both reads, so it tiles; dims 1 and 2 are each
        walked at the other's stride, so each is refused -- by the resolver, and
        so by prediction and lowering alike.

        Along the shared axis both reads need the same per-tile advance, which
        is why agreeing reads are safe however they differ elsewhere; along a
        swapped axis they need two different advances of one buffer, which is
        the case that returns wrong values on the device.
        """
        op = _ftl_pointwise_reading_twice(
            (32, 16, 16, 128), (0, 2, 1, 3), name="val_two_reads"
        )
        shared = TileSpec((TileAxis(0, 4),))
        loop_vars, reason = try_resolve_tile_axis_loop_vars(op, shared)
        self.assertIsNone(reason)
        self.assertEqual(len(loop_vars), 1)
        self.assertIsNotNone(predict_frame(op, shared))

        for axis in (1, 2):
            with self.subTest(axis=axis):
                swapped = TileSpec((TileAxis(axis, 2),))
                loop_vars, reason = try_resolve_tile_axis_loop_vars(op, swapped)
                self.assertIsNone(loop_vars)
                self.assertIn(f"along d{axis} two ways", reason)
                self.assertEqual(_rejection_reason(op, swapped), reason)
                self.assertIsNone(predict_frame(op, swapped))
                with self.assertRaisesRegex(Unsupported, "two ways"):
                    tile_spec_to_dim_hints(op, swapped, [0])


class TestTileHelpers(unittest.TestCase):
    """Tests for tile.py."""

    def test_compute_tile_stride_1d(self):
        self.assertEqual(compute_tile_stride([1024], [1], [256]), [1])

    def test_compute_tile_stride_2d(self):
        self.assertEqual(
            compute_tile_stride([1024, 4096], [4096, 1], [512, 1024]), [1024, 1]
        )

    def test_compute_tile_stride_2d_padding(self):
        self.assertEqual(
            compute_tile_stride([1024, 4096], [4104, 1], [512, 1024]), [1026, 1]
        )

    def test_compute_tile_stride_3d_row_major(self):
        self.assertEqual(
            compute_tile_stride([8, 16, 32], [512, 32, 1], [2, 4, 8]), [32, 8, 1]
        )

    def test_compute_tile_stride_3d_col_major(self):
        self.assertEqual(
            compute_tile_stride([8, 16, 32], [1, 8, 128], [2, 4, 8]), [1, 2, 8]
        )

    def test_compute_tile_stride_3d_min_stride_64(self):
        self.assertEqual(
            compute_tile_stride([4, 8, 16], [8192, 1024, 64], [2, 4, 8]),
            [2048, 512, 64],
        )

    def test_compute_tile_stride_3d_unit_tile_middle_dim(self):
        self.assertEqual(
            compute_tile_stride([8, 16, 32], [512, 32, 1], [2, 1, 8]), [8, 0, 1]
        )

    def test_compute_tile_stride_3d_size1_outermost(self):
        self.assertEqual(
            compute_tile_stride([1, 16, 32], [512, 32, 1], [1, 4, 8]), [0, 8, 1]
        )

    def test_compute_tile_stride_3d_size1_middle(self):
        self.assertEqual(
            compute_tile_stride([8, 1, 32], [32, 32, 1], [2, 1, 8]), [8, 0, 1]
        )

    def test_compute_tile_stride_3d_size1_innermost(self):
        self.assertEqual(
            compute_tile_stride([8, 16, 1], [16, 1, 1], [2, 4, 1]), [4, 1, 0]
        )

    def test_compute_tile_stride_3d_expanded_outermost(self):
        self.assertEqual(
            compute_tile_stride([8, 16, 32], [0, 32, 1], [2, 4, 8]), [0, 8, 1]
        )

    def test_compute_tile_stride_3d_expanded_middle(self):
        self.assertEqual(
            compute_tile_stride([8, 16, 32], [32, 0, 1], [2, 4, 8]), [8, 0, 1]
        )

    def test_compute_tile_stride_3d_expanded_innermost(self):
        self.assertEqual(
            compute_tile_stride([8, 16, 32], [16, 1, 0], [2, 4, 8]), [4, 1, 0]
        )

    def test_compute_tile_stride_3d_padding(self):
        self.assertEqual(
            compute_tile_stride([8, 16, 32], [544, 32, 1], [2, 4, 8]), [34, 8, 1]
        )

    def test_compute_tile_offset_1d(self):
        self.assertEqual(compute_tile_offset(0, [(1, 1)]), 0)
        self.assertEqual(compute_tile_offset(1, [(1, 1)]), 1)
        self.assertEqual(compute_tile_offset(256, [(1, 1)]), 256)

    def test_compute_tile_offset_2d(self):
        self.assertEqual(compute_tile_offset(0, [(4096, 1024), (1, 1)]), 0)
        self.assertEqual(compute_tile_offset(1, [(4096, 1024), (1, 1)]), 1)
        self.assertEqual(compute_tile_offset(4096, [(4096, 1024), (1, 1)]), 1024)
        self.assertEqual(compute_tile_offset(4097, [(4096, 1024), (1, 1)]), 1025)
        self.assertEqual(compute_tile_offset(8192, [(4096, 1024), (1, 1)]), 2048)
        self.assertEqual(compute_tile_offset(4104, [(4104, 1026), (1, 1)]), 1026)

    def test_compute_tile_offset_3d(self):
        self.assertEqual(compute_tile_offset(512, [(512, 32), (32, 8), (1, 1)]), 32)
        self.assertEqual(compute_tile_offset(32, [(512, 32), (32, 8), (1, 1)]), 8)
        self.assertEqual(compute_tile_offset(545, [(512, 32), (32, 8), (1, 1)]), 41)

    def test_compute_tile_offset_3d_min_stride_64(self):
        self.assertEqual(
            compute_tile_offset(0, [(8192, 2048), (1024, 512), (64, 64)]), 0
        )
        self.assertEqual(
            compute_tile_offset(64, [(8192, 2048), (1024, 512), (64, 64)]), 64
        )
        self.assertEqual(
            compute_tile_offset(1024, [(8192, 2048), (1024, 512), (64, 64)]), 512
        )
        self.assertEqual(
            compute_tile_offset(8192, [(8192, 2048), (1024, 512), (64, 64)]), 2048
        )
        self.assertEqual(
            compute_tile_offset(9280, [(8192, 2048), (1024, 512), (64, 64)]), 2624
        )

    def test_compute_tile_index_2d(self):
        p0, p1 = sympy.symbols("p0 p1", integer=True)
        self.assertEqual(
            compute_tile_index(
                4096 * p0 + p1, {p0: 1024, p1: 4096}, [1024, 4096], [4096, 1], [1024, 1]
            ),
            1024 * p0 + p1,
        )
        self.assertEqual(
            compute_tile_index(
                p0 + 1024 * p1, {p0: 4096, p1: 1024}, [4096, 1024], [1024, 1], [512, 1]
            ),
            p0 + 512 * p1,
        )

    def test_compute_tile_index_2d_diagonal(self):
        p0 = sympy.Symbol("p0", integer=True)
        self.assertEqual(
            compute_tile_index(
                1025 * p0, {p0: 1024}, [1024, 1024], [1024, 1], [512, 1]
            ),
            513 * p0,
        )

    def test_compute_tile_index_2d_col_major(self):
        p0, p1 = sympy.symbols("p0 p1", integer=True)
        self.assertEqual(
            compute_tile_index(
                p0 + 1024 * p1, {p0: 4096, p1: 1024}, [1024, 4096], [1, 1024], [1, 512]
            ),
            p0 + 512 * p1,
        )

    def test_compute_tile_index_2d_constant_offset(self):
        p0 = sympy.Symbol("p0", integer=True)
        self.assertEqual(
            compute_tile_index(
                4096 + p0, {p0: 1024}, [1024, 4096], [4096, 1], [1024, 1]
            ),
            1024 + p0,
        )

    def test_compute_tile_index_2d_no_tiling(self):
        p0 = sympy.Symbol("p0", integer=True)
        self.assertEqual(
            compute_tile_index(
                4096 * p0 + 2048, {p0: 1024}, [1024, 4096], [4096, 1], [4096, 1]
            ),
            4096 * p0 + 2048,
        )


class TestCustomPostFusionPassesOrder(unittest.TestCase):
    def test_hbm_pool_planning_runs_after_fusion(self):
        """Kernels are prepared before HBM placement."""
        from torch_spyre._inductor.passes import CustomPostFusionPasses

        pipeline = CustomPostFusionPasses()
        names = [p.__name__ for p in pipeline.passes]
        self.assertEqual(
            names,
            [
                "sink_collective_waits",
                "spyre_fuse_nodes",
                "prepare_spyre_kernels",
                "hbm_pool_planning",
            ],
        )


class TestSpyreKernelPoolSize(unittest.TestCase):
    def test_spyre_kernel_accepts_pool_size(self):
        """SpyreKernel must accept a per-bundle pool_size, defaulting to 0."""
        from torch_spyre._inductor.spyre_kernel import SpyreKernel

        kernel = SpyreKernel(pool_size=2048)
        self.assertEqual(kernel.pool_size, 2048)

        default_kernel = SpyreKernel()
        self.assertEqual(default_kernel.pool_size, 0)


def _is_clean(spec: TileSpec) -> bool:
    """True when no reduction axis is tiled."""
    return not any(a.is_reduction for a in spec.axes)


class TestTileSpecRepresentation(unittest.TestCase):
    """TileAxis/TileSpec/CoreDivisionAndTiling.tiling and the min_footprint win."""

    def test_empty_spec_is_untiled_and_inert(self):
        u = TileSpec()
        self.assertTrue(u.is_untiled)
        self.assertEqual(u.depth, 0)
        self.assertEqual(u.tile_count, 1)
        self.assertEqual(u.output_tile_count, 1)
        self.assertTrue(_is_clean(u))
        self.assertEqual(u.label, "untiled")

    def test_ordered_and_hashable_equality_is_same_shape(self):
        a = TileSpec((TileAxis(0, 4), TileAxis(1, 2)))
        b = TileSpec((TileAxis(0, 4), TileAxis(1, 2)))
        swapped = TileSpec((TileAxis(1, 2), TileAxis(0, 4)))
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))
        # Levels nest, so swapping them is a different plan (unlike divisions).
        self.assertNotEqual(a, swapped)
        # Hashable: usable as a dict/set key (the group-derivation key).
        self.assertEqual(len({a, b, swapped}), 2)

    def test_output_axis_scalars(self):
        a = TileSpec((TileAxis(0, 4), TileAxis(1, 2)))
        self.assertEqual(a.depth, 2)
        self.assertEqual(a.tile_count, 8)
        self.assertEqual(a.output_tile_count, 8)
        self.assertTrue(_is_clean(a))
        self.assertEqual(a.label, "d0:4/d1:2")

    def test_reduction_axis_excluded_from_output_tile_count(self):
        r = TileSpec((TileAxis(0, 4), TileAxis(2, 3, is_reduction=True)))
        # Reduction level counts in tile_count but not in output_tile_count.
        self.assertEqual(r.tile_count, 12)
        self.assertEqual(r.output_tile_count, 4)
        self.assertFalse(_is_clean(r))
        self.assertEqual(r.label, "d0:4/~d2:3")

    def test_core_division_tiling_defaults_untiled_and_inert(self):
        cd = CoreDivisionAndTiling(splits={0: 2})
        self.assertEqual(cd.tiling, TileSpec())
        self.assertTrue(cd.tiling.is_untiled)
        # Distinct CoreDivisions do not share one mutable default.
        self.assertIsNot(CoreDivisionAndTiling().tiling, CoreDivisionAndTiling().tiling)

    def test_min_footprint_inert_when_untiled(self):
        buf = box(
            name="x",
            size=1024,
            uses=[0, 1],
            core_divisions=[CoreDivisionAndTiling(splits={0: 2})],
        )
        self.assertEqual(buf.min_footprint, ceil_div(1024, 2))

    def test_min_footprint_shrinks_by_output_tile_count(self):
        spec = TileSpec((TileAxis(0, 4), TileAxis(1, 2)))  # 8 output tiles
        buf = box(
            name="y",
            size=1024,
            uses=[0, 1],
            core_divisions=[CoreDivisionAndTiling(splits={0: 2}, tiling=spec)],
        )
        self.assertEqual(buf.min_footprint, ceil_div(1024, 2 * spec.output_tile_count))

    def test_min_footprint_reduction_level_does_not_shrink_accumulator(self):
        # The reduction-tiled op's own buffer is the accumulator: full extent.
        spec = TileSpec((TileAxis(0, 4), TileAxis(1, 3, is_reduction=True)))
        buf = box(
            name="z",
            size=1024,
            uses=[0, 1],
            core_divisions=[CoreDivisionAndTiling(splits={0: 2}, tiling=spec)],
        )
        self.assertEqual(buf.min_footprint, ceil_div(1024, 2 * spec.output_tile_count))


class TestTileSpecLoweringOutput(unittest.TestCase):
    """tile_spec_to_dim_hints on output axes — same DimHints as the hint path."""

    def setUp(self):
        self.enterContext(
            patch(
                "torch_spyre._inductor.scratchpad.coarse_tiling.op_out_coords",
                side_effect=_mock_op_out_coords,
            )
        )
        self.enterContext(
            patch(
                "torch_spyre._inductor.scratchpad.coarse_tiling."
                "iteration_space_from_op",
                side_effect=_mock_iteration_space,
            )
        )

    def _op(self, n_dims, name="op0"):
        op = _make_op(_make_pointwise([Integer(64)] * n_dims), name)
        op._test_out_coords = [sympy.Symbol(f"c{i}") for i in range(n_dims)]
        return op

    def test_single_output_axis(self):
        op = self._op(2)
        spec = TileSpec((TileAxis(0, 4),))
        hints = tile_spec_to_dim_hints(op, spec, [7])
        self.assertEqual(len(hints), 1)
        h = hints[0]
        self.assertEqual(h.split_count, 4)
        self.assertEqual(h.loop_var, sympy.Symbol("c0"))
        self.assertFalse(h.is_reduction)
        self.assertEqual(h.hint_id, 7)

    def test_nested_output_axes_get_their_own_loop_vars(self):
        op = self._op(3)
        spec = TileSpec((TileAxis(0, 4), TileAxis(2, 2)))
        hints = tile_spec_to_dim_hints(op, spec, [0, 1])
        self.assertEqual(
            [h.loop_var for h in hints], [sympy.Symbol("c0"), sympy.Symbol("c2")]
        )
        self.assertEqual([h.split_count for h in hints], [4, 2])
        self.assertEqual([h.hint_id for h in hints], [0, 1])

    def test_hint_id_count_must_match_axis_count(self):
        op = self._op(2)
        spec = TileSpec((TileAxis(0, 4),))
        with self.assertRaises(ValueError):
            tile_spec_to_dim_hints(op, spec, [0, 1])

    def test_host_dim_out_of_bounds_raises(self):
        op = self._op(2)
        spec = TileSpec((TileAxis(5, 4),))
        # unsupported because too few loop ids are provided
        with self.assertRaises(Unsupported):
            tile_spec_to_dim_hints(op, spec, [0])

    def test_output_coord_outside_iteration_space_raises(self):
        # op_out_coords can surface a symbol the op does not loop over -- an
        # indirect-index symbol, or an enclosing for_each_tile loop's variable
        # -- which leaves no loop of the op's own to tile.
        op = self._op(2)
        with patch(
            "torch_spyre._inductor.scratchpad.coarse_tiling.op_out_coords",
            return_value=[sympy.Symbol("indirect0"), sympy.Symbol("c1")],
        ):
            with self.assertRaises(Unsupported):
                tile_spec_to_dim_hints(op, TileSpec((TileAxis(0, 4),)), [0])
            # Not vacuous: the other coordinate is an iteration variable.
            hints = tile_spec_to_dim_hints(op, TileSpec((TileAxis(1, 4),)), [0])
        self.assertEqual(hints[0].loop_var, sympy.Symbol("c1"))


class TestTileSpecLoweringReduction(unittest.TestCase):
    """The reduction-axis lowering is the inverse of reduction_loop_vars."""

    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        self._graph_ctx = V.set_graph_handler(GraphLowering(gm))
        self._graph_ctx.__enter__()

    def tearDown(self):
        self._graph_ctx.__exit__(None, None, None)

    def test_reduction_axis_resolves_via_reduction_loop_vars(self):
        # out[d0] = sum_{d1} in[d0, d1]; one reduction loop var.
        op = _make_real_reduction_op(
            ranges=[Integer(8)],
            reduction_ranges=[Integer(16)],
            input_shape_stride=([8, 16], [16, 1]),
            name="buf0",
            hints=((1, 0),),
        )
        red_vars = reduction_loop_vars(op)
        self.assertEqual(len(red_vars), 1)
        spec = TileSpec((TileAxis(0, 4, is_reduction=True),))
        hints = tile_spec_to_dim_hints(op, spec, [3])
        self.assertEqual(len(hints), 1)
        h = hints[0]
        self.assertTrue(h.is_reduction)
        self.assertEqual(h.split_count, 4)
        self.assertEqual(h.hint_id, 3)
        # The inverse relationship: the lowered loop_var is exactly the one
        # reduction_loop_vars reports at that position.
        self.assertEqual(h.loop_var, red_vars[0])
        self.assertEqual(_loop_var_to_reduction_ranges_pos(op, h.loop_var), 0)

    def test_reduction_host_dim_out_of_bounds_raises(self):
        op = _make_real_reduction_op(
            ranges=[Integer(8)],
            reduction_ranges=[Integer(16)],
            input_shape_stride=([8, 16], [16, 1]),
            name="buf0",
            hints=((1, 0),),
        )
        spec = TileSpec((TileAxis(3, 4, is_reduction=True),))  # only 1 red var
        with self.assertRaises(Unsupported):
            tile_spec_to_dim_hints(op, spec, [0])

    def test_reduction_axis_on_pointwise_raises(self):
        op = _make_real_pointwise_op(
            ranges=[Integer(8), Integer(16)],
            input_shapes_strides=[([8, 16], [16, 1])],
            name="buf0",
            hints=((0, 0),),
        )
        spec = TileSpec((TileAxis(0, 4, is_reduction=True),))
        with self.assertRaises(Unsupported):
            tile_spec_to_dim_hints(op, spec, [0])

    def _unit_dim_op(self, name="buf0"):
        # reduction_ranges [1, 8, 16]: the size-1 dim gets no loop variable.
        return _make_real_reduction_op(
            ranges=[Integer(8)],
            reduction_ranges=[Integer(1), Integer(8), Integer(16)],
            input_shape_stride=([8, 1, 8, 16], [128, 128, 16, 1]),
            name=name,
            hints=((1, 2),),
        )

    def test_unit_reduction_index_offset(self):
        """_loop_var_to_reduction_ranges_pos returns the unsqueezed position when a
        size-1 reduction dim is squeezed out."""
        op = self._unit_dim_op()
        self.assertEqual(
            [
                _loop_var_to_reduction_ranges_pos(op, var)
                for var in reduction_loop_vars(op)
            ],
            [1, 2],
        )

    def test_loop_vars_that_do_not_pair_raise(self):
        """Loop variables that do not pair one-to-one with the non-size-1
        reduction dims (a leaked broadcast symbol, say) leave the applier no
        position to divide, so lowering refuses them."""
        op = self._unit_dim_op()
        leaked = [*reduction_loop_vars(op), sympy_index_symbol("d9")]
        spec = TileSpec((TileAxis(0, 2, is_reduction=True),))
        with (
            patch_tiling_helper(
                "reduction_loop_vars",
                common_only=True,
                return_value=leaked,
            ),
            patch(
                "torch_spyre._inductor.scratchpad.coarse_tiling.reduction_loop_vars",
                return_value=leaked,
            ),
        ):
            self.assertIsNone(_loop_var_to_reduction_ranges_pos(op, leaked[0]))
            with self.assertRaises(Unsupported):
                tile_spec_to_dim_hints(op, spec, [0])

    def test_resolver_reports_what_lowering_raises(self):
        # Out of bounds: [1, 8, 16] has two reduction loop variables.
        spec = TileSpec((TileAxis(2, 2, is_reduction=True),))
        loop_vars, reason = try_resolve_tile_axis_loop_vars(self._unit_dim_op(), spec)
        self.assertIsNone(loop_vars)
        with self.assertRaises(Unsupported) as ctx:
            tile_spec_to_dim_hints(self._unit_dim_op(), spec, [0])
        self.assertIn(reason, str(ctx.exception))

        op = self._unit_dim_op("buf1")
        spec = TileSpec((TileAxis(1, 2, is_reduction=True),))
        self.assertEqual(
            try_resolve_tile_axis_loop_vars(op, spec),
            ([reduction_loop_vars(op)[1]], None),
        )

    def test_no_write_dep_raises(self):
        # reduction_loop_vars raises StopIteration on an op with no write dep;
        # lowering reports it as Unsupported rather than letting it escape.
        op = _make_real_reduction_op(
            ranges=[Integer(8)],
            reduction_ranges=[Integer(16)],
            input_shape_stride=([8, 16], [16, 1]),
            name="buf0",
            hints=((1, 0),),
        )
        spec = TileSpec((TileAxis(0, 4, is_reduction=True),))
        with (
            patch(
                "torch_spyre._inductor.scratchpad.coarse_tiling.reduction_loop_vars",
                side_effect=StopIteration,
            ),
            self.assertRaises(Unsupported),
        ):
            tile_spec_to_dim_hints(op, spec, [0])

    def test_no_indexed_read_dep_raises(self):
        """``out[i] = sum_r r`` loads no buffer, so ``reduction_loop_vars`` has
        no read dep to take loop variables from and returns none. The refusal
        must name that, not the size-1-dim misalignment an empty list also
        looks like."""
        from torch._inductor.ir import ComputedBuffer, FixedLayout, Reduction
        from torch._inductor.virtualized import ops

        node = Reduction.create(
            device=torch.device("cpu"),
            dst_dtype=torch.int64,
            src_dtype=torch.int64,
            inner_fn=lambda index, rindex: ops.index_expr(rindex[0], torch.int64),
            ranges=[Integer(8)],
            reduction_ranges=[Integer(16)],
            reduction_type="sum",
        )
        op = ComputedBuffer(
            name="buf0",
            layout=FixedLayout(torch.device("cpu"), torch.int64, [8], [1]),
            data=node.data.data,  # TensorBox -> StorageBox -> Reduction
        )
        op.operation_name = "buf0"
        self.assertEqual(reduction_loop_vars(op), [])
        spec = TileSpec((TileAxis(0, 4, is_reduction=True),))
        loop_vars, reason = try_resolve_tile_axis_loop_vars(op, spec)
        self.assertIsNone(loop_vars)
        self.assertIn("read dep", reason)
        with self.assertRaises(Unsupported):
            tile_spec_to_dim_hints(op, spec, [0])


def _make_real_tiled_op(name, ranges, reduction_ranges=()):
    """A genuine Pointwise or Reduction ComputedBuffer carrying device layouts.

    ``_make_real_pointwise_op``/``_make_real_reduction_op`` give their buffers a
    plain ``FixedLayout``, which ``enumerate_tile_options`` cannot read: its
    stick checks need ``device_layout``. Here the output and its one input carry
    a ``FixedTiledLayout`` with the stick on the last host dim, as
    stickification leaves them, so the enumerator runs its real output and input
    stick checks. With ``reduction_ranges`` the op is ``out[i] = sum(in[i, r])``;
    without, ``out[i] = in[i]``. The caller must hold a graph handler, as for
    ``_make_real_pointwise_op``.
    """
    from torch._inductor.ir import (
        ComputedBuffer,
        FlexibleLayout,
        InputBuffer,
        Pointwise,
        Reduction,
        StorageBox,
        TensorBox,
    )

    from torch_spyre._C import SpyreTensorLayout
    from torch_spyre._inductor.ir import FixedTiledLayout

    dtype = torch.float16

    def tiled_layout(shape):
        stride = [int(s) for s in FlexibleLayout.contiguous_strides(shape)]
        device_layout = SpyreTensorLayout(
            list(shape), stride, dtype, list(range(len(shape)))
        )
        return FixedTiledLayout(
            torch.device("cpu"),
            dtype,
            [Integer(s) for s in shape],
            [Integer(s) for s in stride],
            device_layout,
        )

    inp = InputBuffer(
        name=f"in0_{name}", layout=tiled_layout([*ranges, *reduction_ranges])
    )
    V.graph.name_to_buffer[inp.get_name()] = inp
    load = TensorBox(StorageBox(inp)).make_loader()
    if reduction_ranges:
        node = Reduction.create(
            device=torch.device("cpu"),
            dst_dtype=dtype,
            src_dtype=dtype,
            inner_fn=lambda index, rindex: load([*index, *rindex]),
            ranges=[Integer(r) for r in ranges],
            reduction_ranges=[Integer(r) for r in reduction_ranges],
            reduction_type="sum",
        )
    else:
        node = Pointwise.create(
            device=torch.device("cpu"),
            dtype=dtype,
            inner_fn=load,
            ranges=[Integer(r) for r in ranges],
        )
    buf = ComputedBuffer(
        name=name,
        layout=tiled_layout(ranges),
        data=node.data.data,  # TensorBox -> StorageBox -> Pointwise/Reduction
    )
    buf.operation_name = name
    V.graph.name_to_buffer[name] = buf
    return buf


class TestEnumeratedOptionsLower(unittest.TestCase):
    """Every option ``enumerate_tile_options`` offers is one lowering accepts.

    The solver will pick among these options and hand its pick to
    ``tile_spec_to_dim_hints``, which raises ``Unsupported`` on anything it
    cannot lower. So each option must lower, and must lower to the dim it was
    sized for: every axis's loop variable must range over exactly the extent at
    ``host_dim`` in that axis's frame, and the axis count must divide it. The
    second check is what catches a split sized in one frame and applied in
    another. Lowering every finished spec -- where the enumerator checks one
    axis per dim -- is also what fails if lowering ever starts to depend on an
    axis's count.

    A reduction axis's frame is the op's *squeezed* reduction dims: Inductor
    mints no loop variable for a size-1 dim, so ``reduction_loop_vars`` -- which
    ``tile_spec_to_dim_hints`` indexes -- has no entry for one.

    Real IR throughout, with no MagicMock: the ops come from ``Pointwise.create``
    and ``Reduction.create``, so loop variables are squeezed exactly as Inductor
    squeezes them.
    """

    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        self._graph_ctx = V.set_graph_handler(GraphLowering(gm))
        self._graph_ctx.__enter__()
        self.addCleanup(self._graph_ctx.__exit__, None, None, None)
        self.enterContext(patch.object(config, "enable_reduction_tiling", True))

    def _assert_every_option_lowers(self, op):
        from torch_spyre._inductor.pass_utils import iteration_space_from_op
        from torch_spyre._inductor.wsr.enumerate_tilings import (
            enumerate_tile_options,
        )

        options = enumerate_tile_options(op)
        extents = iteration_space_from_op(op)
        output_frame = [int(r) for r in op.data.ranges]
        reduction_frame = [
            int(r) for r in getattr(op.data, "reduction_ranges", ()) if int(r) != 1
        ]
        for spec in options:
            with self.subTest(op=op.get_name(), spec=spec):
                hints = tile_spec_to_dim_hints(op, spec, list(range(spec.depth)))
                for axis, hint in zip(spec.axes, hints):
                    frame = reduction_frame if axis.is_reduction else output_frame
                    extent = int(extents[hint.loop_var])
                    self.assertEqual(extent, frame[axis.host_dim])
                    self.assertEqual(extent % axis.count, 0)
        return options

    def test_pointwise_options_lower(self):
        options = self._assert_every_option_lowers(
            _make_real_tiled_op("pw", [6, 4, 128])
        )
        # Not vacuous: single and nested output tilings were both offered.
        self.assertTrue(any(spec.depth == 1 for spec in options))
        self.assertTrue(any(spec.depth == 2 for spec in options))

    def test_pointwise_with_unit_dim_options_lower(self):
        # The unit dim's output coordinate carries no loop variable; the dims
        # after it must still resolve to their own.
        options = self._assert_every_option_lowers(
            _make_real_tiled_op("pw_unit", [4, 1, 6, 128])
        )
        self.assertEqual(
            {axis.host_dim for spec in options for axis in spec.axes}, {0, 2}
        )

    def test_unit_reduction_dim_withholds_reduction_options(self):
        # An op with a size-1 reduction dim is offered no reduction tilings,
        # wherever the unit dim sits. The output [64] is the stick dim, so such
        # an op is left with the untiled option alone.
        control = self._assert_every_option_lowers(
            _make_real_tiled_op("red_ctl", [64], [6, 16, 128])
        )
        for reduction_ranges in ([1, 6, 16, 128], [6, 1, 16, 128], [1, 6, 1, 16, 128]):
            with self.subTest(reduction_ranges=reduction_ranges):
                unit = self._assert_every_option_lowers(
                    _make_real_tiled_op("red_unit", [64], reduction_ranges)
                )
                self.assertEqual(unit, [TileSpec()])
        # Not vacuous: without a unit dim every reduction dim is offered.
        self.assertEqual(
            {
                axis.host_dim
                for spec in control
                for axis in spec.axes
                if axis.is_reduction
            },
            {0, 1, 2},
        )

    def test_every_option_predicts(self):
        # Enumeration and prediction read one resolver, so nothing the
        # enumerator offers is a spec the predictor then drops.
        for op in (
            _make_real_tiled_op("pw_pred", [6, 4, 128]),
            _make_real_tiled_op("pw_unit_pred", [4, 1, 6, 128]),
            _make_real_tiled_op("red_pred", [64], [6, 16, 128]),
            _make_real_tiled_op("red_unit_pred", [64], [1, 6, 1, 16, 128]),
        ):
            for spec in self._assert_every_option_lowers(op):
                with self.subTest(op=op.get_name(), spec=spec):
                    self.assertIsNotNone(predict_frame(op, spec))

    def test_lowering_rejection_consults_the_lowering(self):
        # _lowering_rejection rejects exactly what the shared resolver rejects.
        from torch_spyre._inductor.wsr.enumerate_tilings import _lowering_rejection

        pw = _make_real_tiled_op("pw_acc", [6, 128])
        red = _make_real_tiled_op("red_acc", [4, 64], [8])
        red_unit = _make_real_tiled_op("red_unit_acc", [4, 64], [1, 8])
        self.assertIsNone(_lowering_rejection(pw, TileAxis(0, 2)))
        self.assertIsNone(_lowering_rejection(red, TileAxis(0, 2, is_reduction=True)))
        # Out of bounds for the output frame.
        self.assertIsNotNone(_lowering_rejection(pw, TileAxis(2, 2)))
        # A reduction axis on an op with no reduction.
        self.assertIsNotNone(_lowering_rejection(pw, TileAxis(0, 2, is_reduction=True)))
        # Out of bounds for the one reduction loop variable.
        self.assertIsNotNone(
            _lowering_rejection(red, TileAxis(1, 2, is_reduction=True))
        )
        # [1, 8] has one reduction loop variable, for the 8: host_dim 0 names
        # it, and host_dim 1 is out of bounds though [1, 8] has two entries.
        self.assertIsNone(
            _lowering_rejection(red_unit, TileAxis(0, 2, is_reduction=True))
        )
        self.assertIsNotNone(
            _lowering_rejection(red_unit, TileAxis(1, 2, is_reduction=True))
        )


class TestPlannedFullBufferLayout(unittest.TestCase):
    """A buffer the tiles are gathered into -- a copy-out's full buffer, a
    reduction's full accumulator -- takes the device layout the op's output had
    before tiling. Grown back from the tile it would keep the tile's extent
    wherever the tile has two device dims of extent 1."""

    def setUp(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        from torch_spyre._inductor.lowering import enable_spyre_lowerings

        gm = fx.symbolic_trace(lambda: None)
        # _allocate_full_buffer lowers a real spyre.empty node, which needs a
        # fake mode and the Spyre lowering table besides the graph handler.
        for ctx in (
            V.set_graph_handler(GraphLowering(gm)),
            V.set_fake_mode(FakeTensorMode()),
            enable_spyre_lowerings(),
        ):
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)

    def _tile(self, op, axes):
        """Tile ``op`` by ``axes`` post-stickify, with a reader outside the
        loop group, and return the operations list."""
        from torch._inductor.ir import ComputedBuffer, Pointwise, StorageBox, TensorBox

        load = TensorBox(StorageBox(op)).make_loader()
        reader = ComputedBuffer(
            name="reader",
            layout=op.layout,
            data=Pointwise.create(
                device=torch.device("cpu"),
                dtype=op.layout.dtype,
                inner_fn=load,
                ranges=list(op.data.ranges),
            ).data.data,
        )
        reader.operation_name = "reader"
        V.graph.name_to_buffer["reader"] = reader
        hint_ids = list(range(1, len(axes) + 1))
        op.dim_hints = tile_spec_to_dim_hints(op, TileSpec(axes), hint_ids)
        levels = [(h, Integer(a.count)) for h, a in zip(hint_ids, axes)]
        # The live graph's own list: _allocate_full_buffer lowers into it.
        operations = V.graph.operations
        operations.extend([op, reader])
        tile_groups(V.graph, [([op], levels)])
        return operations

    def _assert_full_buffers_keep(self, operations, op, size, device_layout):
        from torch_spyre._inductor.ir import FixedTiledLayout

        # The buffers the apply allocated at the op's full size; the copy ops
        # that write into them carry a mutation layout instead.
        full = [
            o
            for o in operations
            if o is not op
            and o.get_name() != "reader"
            and isinstance(o.layout, FixedTiledLayout)
            and [int(s) for s in o.layout.size] == size
        ]
        self.assertTrue(full)  # non-vacuity
        for buf in full:
            with self.subTest(buf=buf.get_name()):
                self.assertEqual(
                    list(buf.layout.device_layout.device_size),
                    list(device_layout.device_size),
                )
                self.assertEqual(
                    list(buf.layout.device_layout.stride_map),
                    list(device_layout.stride_map),
                )

    def test_full_buffer_without_a_planned_layout_raises(self):
        # Post-stickify, the full buffer's layout is not grown back from the
        # tile's: with no layout given, the allocation raises before it lowers
        # anything into the graph.
        from torch._inductor.ir import FlexibleLayout

        from torch_spyre._inductor.wsr.coarse_tile import _allocate_full_buffer

        size = [64, 64, 128]
        op = _make_real_tiled_op("pw", size)
        _divide_ranges(op, Integer(4), tiled_dims=[0])

        operations = V.graph.operations
        operations.append(op)
        before = (len(operations), len(V.graph.graph.nodes))
        with self.assertRaisesRegex(RuntimeError, "no device_layout was given"):
            _allocate_full_buffer(
                op,
                [Integer(s) for s in size],
                tuple(Integer(s) for s in FlexibleLayout.contiguous_strides(size)),
                operations,
                op,
            )
        self.assertEqual((len(operations), len(V.graph.graph.nodes)), before)


class TestDeriveTilingGroups(unittest.TestCase):
    """derive_tiling_groups — consecutive runs of ops running one loop nest."""

    def _graph_of(self, names):
        return _graph([_make_op(_make_pointwise([Integer(64)]), n) for n in names])

    def _names(self, groups):
        return [[o.get_operation_name() for o in ops] for ops, _ in groups]

    def test_consecutive_run_grouped_untiled_breaks(self):
        g = self._graph_of(["op0", "op1", "op2", "op3", "op4"])
        spec = TileSpec((TileAxis(0, 4),))
        # op1,op2 tiled and consecutive -> one group; op4 tiled alone; op0/op3
        # untiled -> break the runs.
        choices = {"op1": spec, "op2": spec, "op4": spec}
        groups = derive_tiling_groups(g, choices)
        self.assertEqual(self._names(groups), [["op1", "op2"], ["op4"]])
        self.assertEqual([nest for _, nest in groups], [(4,), (4,)])

    def test_nest_change_breaks_the_run(self):
        g = self._graph_of(["op0", "op1"])
        s1 = TileSpec((TileAxis(0, 4),))
        s2 = TileSpec((TileAxis(0, 2),))
        groups = derive_tiling_groups(g, {"op0": s1, "op1": s2})
        self.assertEqual([len(ops) for ops, _ in groups], [1, 1])
        self.assertEqual([nest for _, nest in groups], [(4,), (2,)])

    def test_equal_nests_on_different_dims_share_a_run(self):
        # host_dim is positional in each op's own output, so the run keys on the
        # loop nest alone; which dims line up is checked per edge at apply.
        g = self._graph_of(["op0", "op1"])
        groups = derive_tiling_groups(
            g,
            {"op0": TileSpec((TileAxis(0, 4),)), "op1": TileSpec((TileAxis(1, 4),))},
        )
        self.assertEqual(self._names(groups), [["op0", "op1"]])
        self.assertEqual([nest for _, nest in groups], [(4,)])

    def test_empty_and_all_untiled_produce_no_groups(self):
        g = self._graph_of(["op0", "op1"])
        self.assertEqual(derive_tiling_groups(g, {}), [])
        self.assertEqual(derive_tiling_groups(g, {"op0": TileSpec()}), [])


class TestDeriveTilingGroupsMisreads(unittest.TestCase):
    """A run of one nest breaks at a consumer that does not read a producer of
    its stretch tile by tile; the stretch outlives the break and ends where the
    nest changes. ``tile_misread`` is the per-edge test (covered on the card
    in ``test_solver_auto_coarse_tiling``); here it is a table."""

    def _groups(self, nests, reads, misreads):
        """``nests``: op name -> nest; ``reads``: op name -> producers it
        reads; ``misreads``: the ``(producer, consumer)`` pairs that misread."""
        ops = []
        for name in nests:
            op = MagicMock()
            op.get_name.return_value = name
            op.get_operation_name.return_value = name
            ops.append(op)
        choices = {
            name: TileSpec(tuple(TileAxis(i, c) for i, c in enumerate(nest)))
            for name, nest in nests.items()
            if nest
        }

        def read_writes(op):
            names = reads.get(op.get_name(), ())
            return SimpleNamespace(reads=[SimpleNamespace(name=n) for n in names])

        def misread(graph, producer, _ps, consumer, _cs, _read):
            pair = (producer.get_name(), consumer.get_name())
            return "misread" if pair in misreads else None

        with (
            patch.object(coarse_tiling_module, "op_read_writes", read_writes),
            patch.object(coarse_tiling_module, "tile_misread", misread),
        ):
            groups = derive_tiling_groups(_graph(ops), choices)
        return [[o.get_name() for o in group] for group, _ in groups]

    def test_a_misread_starts_a_new_group(self):
        self.assertEqual(
            self._groups({"p": (2,), "c": (2,)}, {"c": ["p"]}, {("p", "c")}),
            [["p"], ["c"]],
        )

    def test_a_reader_in_step_shares_the_group(self):
        self.assertEqual(
            self._groups({"p": (2,), "c": (2,)}, {"c": ["p"]}, set()), [["p", "c"]]
        )

    def test_the_stretch_outlives_a_split(self):
        # c misreads a, which is already in an earlier group; c still breaks.
        self.assertEqual(
            self._groups(
                {"a": (2,), "b": (2,), "c": (2,)},
                {"b": ["a"], "c": ["a", "b"]},
                {("a", "b"), ("a", "c")},
            ),
            [["a"], ["b"], ["c"]],
        )

    def test_a_nest_change_ends_the_stretch(self):
        self.assertEqual(
            self._groups(
                {"a": (2,), "b": (4,), "c": (2,), "d": (2,)},
                {"d": ["a", "c"]},
                {("a", "d")},
            ),
            [["a"], ["b"], ["c", "d"]],
        )


class TestDerivedBases(unittest.TestCase):
    """Hint-id and group-idx bases are derived off the graph, never reserved."""

    def test_hint_id_base_avoids_existing_hints(self):
        op = _make_op(_make_pointwise([Integer(64)]), "op0")
        op.dim_hints = []
        self.assertEqual(_derive_hint_id_base(_graph([op])), 0)
        op.dim_hints = [
            DimHint(
                dim_names=["a"],
                split_count=2,
                loop_var=None,
                is_reduction=False,
                hint_id=10005,
            )
        ]
        self.assertEqual(_derive_hint_id_base(_graph([op])), 10006)

    def test_group_idx_offset_avoids_existing_loop_group_ids(self):
        op = _make_op(_make_pointwise([Integer(64)]), "op0")
        self.assertEqual(_derive_group_idx_offset(_graph([op])), 0)
        op.loop_member = LoopMember(
            loop_group_id=(3,), loop_count=[Integer(2)], loop_tiled_dims=[[0]]
        )
        self.assertEqual(_derive_group_idx_offset(_graph([op])), 4)


class TestApplyTilingsEquivalence(unittest.TestCase):
    """``apply_tilings`` builds the groups, hint ids and dim hints from a TileSpec
    and hands them to ``tile_groups``; these tests pin what it leaves on the ops
    (hint ids, group ids, divided ranges, ``symbols_on_tile``) and what it refuses.
    """

    def setUp(self):
        self.enterContext(
            patch_tiling_helper(
                "op_out_coords",
                side_effect=_mock_op_out_coords,
            )
        )
        self.enterContext(
            patch(
                "torch_spyre._inductor.scratchpad.coarse_tiling.op_out_coords",
                side_effect=_mock_op_out_coords,
            )
        )
        self.enterContext(
            patch(
                "torch_spyre._inductor.scratchpad.coarse_tiling."
                "iteration_space_from_op",
                side_effect=_mock_iteration_space,
            )
        )

    def _bare(self, ranges, name):
        op = _make_op(_make_pointwise([Integer(r) for r in ranges]), name)
        op._test_out_coords = [sympy.Symbol(f"c{i}") for i in range(len(ranges))]
        op.dim_hints = []
        return op

    def test_two_equal_spec_runs_become_two_groups_with_distinct_hint_ids(self):
        spec = TileSpec((TileAxis(0, 4),))
        ops = [self._bare([256], n) for n in ("op0", "op1", "op2")]
        g = _graph(ops)
        apply_tilings({"op0": spec, "op2": spec}, g)
        # The tiling hints; the lowering also lists the loop variable as a hint.
        hint_ids = [
            [h.hint_id for h in op.dim_hints if h.loop_var_range is None]
            for op in (ops[0], ops[2])
        ]
        self.assertEqual(hint_ids, [[0], [1]])
        self.assertNotEqual(
            tuple(ops[0].loop_member.loop_group_id),
            tuple(ops[2].loop_member.loop_group_id),
        )
        # op1 was never in a group, so it is untiled and unhinted.
        self.assertEqual(getattr(ops[1], "dim_hints", []), [])
        self.assertEqual(ops[1].data.ranges[0], Integer(256))

    def test_pass_inputs_match_hint_path_structurally(self):
        # Two independent ops in one group: prove the group derivation and
        # hint-id minting produce exactly the coarse_tile inputs the hint path
        # would, without running the mutation (robust against mock read-edges).
        got0 = self._bare([256], "op0")
        got1 = self._bare([256], "op1")
        g = _graph([got0, got1])
        spec = TileSpec((TileAxis(0, 4),))
        groups_specs = derive_tiling_groups(g, {"op0": spec, "op1": spec})
        self.assertEqual(len(groups_specs), 1)
        group_ops, nest = groups_specs[0]
        self.assertEqual([o.get_operation_name() for o in group_ops], ["op0", "op1"])
        self.assertEqual(nest, (4,))
        # One group, base 0 -> hint_ids [0], every op in the group shares it.
        base = _derive_hint_id_base(g)
        self.assertEqual(base, 0)
        hints0 = tile_spec_to_dim_hints(got0, spec, [base])
        hints1 = tile_spec_to_dim_hints(got1, spec, [base])
        self.assertEqual(hints0[0].hint_id, hints1[0].hint_id)
        self.assertEqual(hints0[0].split_count, 4)

    def test_empty_choices_is_a_noop(self):
        # The pass leaves op count unchanged when it does nothing
        # (untiled/absent choices).
        ops = [self._bare([64], "op0"), self._bare([64], "op1")]
        g = _graph(ops)
        apply_tilings({}, g)
        self.assertEqual(len(g.operations), 2)
        for op in ops:
            self.assertFalse(hasattr(op, "loop_member"))
            self.assertEqual(op.data.ranges[0], Integer(64))

    def test_a_single_level_spec_divides_the_range_and_keeps_its_symbol(self):
        got = self._bare([256], "op0")
        apply_tilings({"op0": TileSpec((TileAxis(0, 4),))}, _graph([got]))
        self.assertEqual(got.data.ranges[0], Integer(64))
        self.assertEqual(tuple(got.loop_member.loop_group_id), (0,))
        self.assertEqual(list(got.loop_member.loop_count), [Integer(4)])
        # The tile still iterates dim 0, so its one symbol is the one it had.
        c0 = sympy.Symbol("c0")
        self.assertEqual(got.symbols_on_tile, {c0: c0})

    @expects_raise
    def test_a_nest_is_refused_by_apply_tilings(self):
        """The lowering builds one standalone loop per group (#6088).

        TODO(#6088): when nested loops are supported this becomes a positive test:
        ranges ``[64, 64]`` and two loop levels."""
        got = self._bare([256, 128], "op0")
        with self.assertRaisesRegex(
            Unsupported, r"allocator coarse tiling: nested loop tiling.*#6088"
        ):
            apply_tilings(
                {"op0": TileSpec((TileAxis(0, 4), TileAxis(1, 2)))}, _graph([got])
            )

    @expects_raise
    def test_a_group_that_is_not_contiguous_is_refused(self):
        """A gap in the operation list means a dependency crosses the group; the
        lowering says so before it divides anything."""
        ops = [
            _make_hinted_op(_make_pointwise([Integer(32)]), f"op{i}", hints=((0, 0),))
            for i in range(3)
        ]
        with self.assertRaisesRegex(RuntimeError, "not contiguous"):
            tile_groups(_graph(ops), [([ops[0], ops[2]], [(0, Integer(4))])])
        self.assertEqual([op.data.ranges[0] for op in ops], [Integer(32)] * 3)


class TestApplyTilingsRegionRefusal(unittest.TestCase):
    """``apply_tilings`` refuses to tile an op inside a ``for_each_tile`` region.

    A region spans every op between the first and last op one outermost loop
    stamped (see ``prescribed_regions``), so the refusal covers the ops the loop
    stamped and any op sitting between them unstamped.  The pass must raise
    before it touches the graph.
    """

    _SPEC = TileSpec((TileAxis(0, 4),))

    def setUp(self):
        self.enterContext(
            patch_tiling_helper(
                "op_out_coords",
                side_effect=_mock_op_out_coords,
            )
        )
        self.enterContext(
            patch(
                "torch_spyre._inductor.scratchpad.coarse_tiling.op_out_coords",
                side_effect=_mock_op_out_coords,
            )
        )
        self.enterContext(
            patch(
                "torch_spyre._inductor.scratchpad.coarse_tiling."
                "iteration_space_from_op",
                side_effect=_mock_iteration_space,
            )
        )

    def _bare(self, name):
        op = _make_op(_make_pointwise([Integer(256)]), name)
        op._test_out_coords = [Symbol("c0")]
        op.dim_hints = []
        return op

    def _stamped(self, name):
        """An op stamped the way ``_stamp_direct_loop_info`` stamps a loop body
        op: ``loop_member`` plus a DimHint carrying the trip count."""
        op = self._bare(name)
        op.loop_member = LoopMember(
            loop_group_id=(0,), loop_count=[Integer(2)], loop_tiled_dims=[[0]]
        )
        op.dim_hints = [
            DimHint(
                dim_names=[],
                split_count=1,
                loop_var=Symbol("u0"),
                is_reduction=False,
                loop_var_range=2,
            )
        ]
        return op

    def _state(self, ops):
        return [
            (list(op.dim_hints), getattr(op, "loop_member", None), list(op.data.ranges))
            for op in ops
        ]

    def test_refuses_op_the_loop_stamped(self):
        ops = [self._stamped("op0"), self._stamped("op1")]
        before = self._state(ops)
        with self.assertRaisesRegex(
            Unsupported, "would re-tile op0, which a for_each_tile loop already tiles"
        ):
            apply_tilings({"op0": self._SPEC}, _graph(ops))
        self.assertEqual(self._state(ops), before)

    def test_refuses_unstamped_op_inside_the_loop(self):
        """op1 has no ``loop_member``; only its position puts it in the loop."""
        ops = [self._stamped("op0"), self._bare("op1"), self._stamped("op2")]
        before = self._state(ops)
        with self.assertRaisesRegex(
            Unsupported, "would re-tile op1, which a for_each_tile loop already tiles"
        ):
            apply_tilings({"op1": self._SPEC}, _graph(ops))
        self.assertEqual(self._state(ops), before)

    def test_tiles_op_after_the_loop(self):
        ops = [self._stamped("op0"), self._bare("op1")]
        loop_before = self._state(ops[:1])
        apply_tilings({"op1": self._SPEC}, _graph(ops))
        self.assertTrue(ops[1].loop_member.strict_loop_vars)
        self.assertEqual(ops[1].loop_member.loop_count, [Integer(4)])
        self.assertEqual(ops[1].data.ranges[0], Integer(64))
        self.assertEqual(self._state(ops[:1]), loop_before)


class _SentinelOp:
    """Identity-only stand-in for an ``ir.Operation`` in push-branch tests."""

    def __init__(self, name):
        self.name = name
        self.operation_name = name

    def get_name(self):
        return self.name

    def __repr__(self):
        return f"_SentinelOp({self.name!r})"


class TestDrainPlanPushAndLifetime(unittest.TestCase):
    """Post-loop drain plan: lifetime extension and the push branch.

    The drain-map validator itself is exercised on a real captured
    ``for_each_tile`` graph in ``test_for_each_tile_lowering.py``; here the
    plan is an input, and the tests pin the lifetime extension arithmetic, the
    no-late-decline assertion, and the exact push call shape (drain vs
    ordinary output clone vs HBM fallback) with mocked graph-editor
    machinery, following this module's existing mock conventions.
    """

    def test_drain_lifetime_extension_reaches_graph_exit(self):
        from torch_spyre._inductor.scratchpad.allocator import (
            _extend_drained_lifetimes,
        )

        plan = SimpleNamespace(storage_name="buf2", collective=None)
        live_ranges = {"buf2": (1, 3), "other": (2, 9)}
        _extend_drained_lifetimes(live_ranges, {"buf2": plan}, 7)
        self.assertEqual(live_ranges, {"buf2": (1, 7), "other": (2, 9)})

    def test_drain_lifetime_extension_keeps_an_end_past_the_graph_exit(self):
        """max(): an end already past ``graph_end`` is kept, not shortened."""
        from torch_spyre._inductor.scratchpad.allocator import (
            _extend_drained_lifetimes,
        )

        plan = SimpleNamespace(storage_name="buf2", collective=None)
        live_ranges = {"buf2": (1, 7)}
        _extend_drained_lifetimes(live_ranges, {"buf2": plan}, 5)
        self.assertEqual(live_ranges, {"buf2": (1, 7)})

    def test_drain_lifetime_extension_skips_a_name_with_no_range(self):
        """A drained storage with no uses has no range and no buffer to extend."""
        from torch_spyre._inductor.scratchpad.allocator import (
            _extend_drained_lifetimes,
        )

        plan = SimpleNamespace(storage_name="buf2", collective=None)
        live_ranges = {"other": (2, 4)}
        _extend_drained_lifetimes(live_ranges, {"buf2": plan}, 7)
        self.assertEqual(live_ranges, {"other": (2, 4)})

    def test_collective_drain_keeps_the_storage_lifetime(self):
        """The collective reads the storage after the drain, so the storage's
        own lifetime already covers the drain; extending it to the graph exit
        would hold every layer's carry in LX until the last layer."""
        from torch_spyre._inductor.scratchpad.allocator import (
            _extend_drained_lifetimes,
        )

        plan = SimpleNamespace(storage_name="buf2", collective=_SentinelOp("ar"))
        live_ranges = {"buf2": (1, 3)}
        _extend_drained_lifetimes(live_ranges, {"buf2": plan}, 7)
        self.assertEqual(live_ranges, {"buf2": (1, 3)})

    def test_drain_lifetime_extension_rejects_stale_in_place_handoff(self):
        """A post-loop reader cannot reuse a carry kept live for its drain."""
        from collections import namedtuple

        from torch_spyre._inductor.optimizer import builder as builder_module
        from torch_spyre._inductor.scratchpad import allocator as allocator_module
        from torch_spyre._inductor.scratchpad import utils as utils_module
        from torch_spyre._inductor.scratchpad.allocator import CoOptimizingAllocator
        from torch_spyre._inductor.optimizer.solver.plan_solver import (
            _check_in_place_relationships,
        )
        from torch_spyre._inductor.optimizer.tiling import CoreDivisionAndTiling

        ops = [
            _LoopOp("carry"),
            _LoopOp("update", (0,)),
            _LoopOp("reader"),
            _LoopOp("tail"),
        ]
        inputs = {
            "carry": [],
            "update": ["carry"],
            "reader": ["carry"],
            "tail": ["reader"],
        }
        layout = SimpleNamespace(device_layout=object())
        for op in ops:
            op.layout = layout
        by_name = {op.name: op for op in ops}
        graph = SimpleNamespace(
            operations=ops,
            graph_input_names=[],
            get_buffer=by_name.get,
            get_output_names=lambda: ["carry", "tail"],
        )
        dep = namedtuple("dep", ["name"])

        def read_writes(op):
            return SimpleNamespace(
                reads={dep(name) for name in inputs[op.name]},
                writes={dep(op.name)},
            )

        from torch_spyre._inductor.optimizer.solver.ilp_solver_ortools import (
            CpSatLayoutSolver,
        )

        allocator = CoOptimizingAllocator(CpSatLayoutSolver, size=4096)
        allocator._validated_drain_plans = {
            "carry": SimpleNamespace(storage_name="carry", collective=None)
        }
        divisions = {op.name: [CoreDivisionAndTiling(splits={})] for op in ops}
        mem_usage = {
            name: {"size": 128, "op_inputs": reads} for name, reads in inputs.items()
        }
        with (
            patch.object(utils_module, "op_read_writes", side_effect=read_writes),
            patch.object(allocator_module, "op_read_writes", side_effect=read_writes),
            # The program reads each op's accesses through its own import.
            patch.object(
                loop_queries_module, "op_read_writes", side_effect=read_writes
            ),
            patch.object(
                allocator_module, "clone_at_graph_boundaries", return_value=False
            ),
            patch.object(
                builder_module, "clone_at_graph_boundaries", return_value=False
            ),
            patch.object(allocator_module, "mem_usage_by_buf", return_value=mem_usage),
            patch.object(builder_module, "mem_usage_by_buf", return_value=mem_usage),
            patch.object(
                allocator,
                "_op_inputs_good_for_lx_inplace",
                side_effect=lambda op: inputs[op.name],
            ),
            patch.object(
                allocator, "_residency_by_buf", return_value=dict.fromkeys(by_name)
            ),
            patch.object(allocator, "_parent_residency_edges", return_value={}),
            patch.object(allocator, "_cd_parent_matches", return_value={}),
            patch.object(allocator, "_cd_parent_relayouts", return_value={}),
        ):
            in_place = allocator._determine_in_place_division_invariant(
                graph, program=LoopProgram(graph.operations, input_names=())
            )
            self.assertEqual(in_place["reader"], ["carry"])
            built = (
                builder_module.Builder(SPYRE_V1)
                .build_pass(
                    graph,
                    program=LoopProgram(graph.operations, input_names=()),
                    planner=allocator,
                    in_place=in_place,
                    division_map=allocator_module._DivisionMap(divisions, set()),
                )
                .boxes
            )

        # Before the fix this raises: carry.end_time=4 != reader.start_time+1=3.
        _check_in_place_relationships(built)
        buffers = {b.name: b for b in built}
        self.assertEqual(buffers["carry"].end_time, len(ops))
        self.assertEqual(buffers["reader"].in_place, ())
        self.assertEqual([e.parent.name for e in buffers["tail"].in_place], ["reader"])

    def test_in_place_division_invariant_rejects_a_stale_program(self):
        """The site checks its program: an op inserted after the program was
        built raises, naming the site, instead of pricing the old graph."""
        from torch_spyre._inductor.scratchpad import allocator as allocator_module
        from torch_spyre._inductor.scratchpad.allocator import CoOptimizingAllocator
        from torch_spyre._inductor.optimizer.solver.ilp_solver_ortools import (
            CpSatLayoutSolver,
        )

        ops = [_LoopOp("a"), _LoopOp("b")]
        graph = SimpleNamespace(operations=ops, graph_input_names=[])
        program = LoopProgram(graph.operations, input_names=())
        ops.insert(1, _LoopOp("x"))
        allocator = CoOptimizingAllocator(CpSatLayoutSolver, size=4096)
        with (
            patch.dict(os.environ, {"TORCH_SPYRE_CHECK_LOOPS": "1"}),
            patch.object(allocator_module, "mem_usage_by_buf", return_value={}),
            patch.object(allocator, "_op_inputs_good_for_lx_inplace", return_value=[]),
            self.assertRaisesRegex(
                RuntimeError, "_determine_in_place_division_invariant.*stale"
            ),
        ):
            allocator._determine_in_place_division_invariant(graph, program=program)

    def test_generate_buffers_rejects_a_stale_program(self):
        """The placement path's site checks its program before reading uses."""
        from torch_spyre._inductor.scratchpad.allocator import ScratchpadAllocator
        from torch_spyre._inductor.optimizer.solver.firstfit_bestfit_solver import (
            FirstFitLayoutSolver,
        )

        ops = [_LoopOp("a"), _LoopOp("b")]
        graph = SimpleNamespace(operations=ops, graph_input_names=[])
        program = LoopProgram(graph.operations, input_names=())
        ops.insert(1, _LoopOp("x"))
        allocator = ScratchpadAllocator(FirstFitLayoutSolver, size=4096)
        with (
            patch.dict(os.environ, {"TORCH_SPYRE_CHECK_LOOPS": "1"}),
            self.assertRaisesRegex(RuntimeError, "_generate_buffers.*stale"),
        ):
            allocator._generate_buffers(graph, program=program)

    def test_build_pass_rejects_a_stale_program(self):
        """The co-opt path's per-plan site checks its program before reading
        uses."""
        from torch_spyre._inductor.optimizer.builder import Builder
        from torch_spyre._inductor.scratchpad.allocator import CoOptimizingAllocator
        from torch_spyre._inductor.optimizer.solver.ilp_solver_ortools import (
            CpSatLayoutSolver,
        )

        ops = [_LoopOp("a"), _LoopOp("b")]
        graph = SimpleNamespace(operations=ops, graph_input_names=[])
        program = LoopProgram(graph.operations, input_names=())
        ops[0], ops[1] = ops[1], ops[0]
        allocator = CoOptimizingAllocator(CpSatLayoutSolver, size=4096)
        with (
            patch.dict(os.environ, {"TORCH_SPYRE_CHECK_LOOPS": "1"}),
            self.assertRaisesRegex(RuntimeError, "Builder.build_pass.*stale"),
        ):
            Builder(SPYRE_V1).build_pass(
                graph,
                program=program,
                planner=allocator,
                in_place=None,
                division_map=SimpleNamespace(divisions={}),
            )

    def test_missing_drain_anchor_raises_instead_of_falling_back(self):
        """After LX is committed there is no late decline."""
        from torch_spyre._inductor.optimizer.apply_plan import (
            _assert_drain_plan_committed,
        )
        from torch_spyre._inductor.scratchpad.boundary_clones import DrainPlan

        plan = DrainPlan(
            storage_name="buf2",
            update_name="buf2_update",
            anchor_op=_SentinelOp("no_longer_present"),
            loop_origin=_SentinelOp("while_loop_hop"),
        )
        graph = SimpleNamespace(operations=[], graph=object())
        with self.assertRaisesRegex(AssertionError, "no longer in graph.operations"):
            _assert_drain_plan_committed(graph, None, plan)

    def _isolation_plan(self):
        from torch_spyre._inductor.scratchpad.boundary_clones import DrainPlan

        return DrainPlan(
            storage_name="buf2",
            update_name="buf2_update",
            anchor_op=_SentinelOp("loop_last_member"),
            loop_origin=_SentinelOp("while_loop_hop"),
        )

    def _run_push(self, *, with_plan, address=0x4000):
        from torch_spyre._inductor.scratchpad import allocator as allocator_module
        from torch_spyre._inductor.scratchpad.allocator import ScratchpadAllocator
        from torch_spyre._inductor.optimizer.solver.firstfit_bestfit_solver import (
            FirstFitLayoutSolver,
        )

        allocator = ScratchpadAllocator(FirstFitLayoutSolver, 2**20)
        storage_op = _SentinelOp("buf2")
        update_op = _SentinelOp("buf2_update")
        plan = self._isolation_plan()
        graph = MagicMock()
        graph.operations = [storage_op, update_op, plan.anchor_op]
        graph.get_output_names.return_value = ["buf2"]
        graph.graph_input_names = []
        graph.get_buffer.return_value = storage_op
        buffer = SimpleNamespace(
            name="buf2",
            address=address,
            lx_view=object(),
            in_place=(),
            drain=plan if with_plan else None,
        )
        clone = SimpleNamespace(
            loop_member=object(),
            _loop_carry_record=object(),
        )
        with (
            patch.object(
                allocator_module, "get_buffer_users", return_value={"buf2": [update_op]}
            ),
            patch.object(allocator_module, "GraphEditor") as graph_editor_cls,
            patch.object(allocator_module, "materialize_lx_relayouts"),
            patch.object(
                allocator_module, "_assert_drain_plan_committed"
            ) as check_committed,
            patch.object(allocator, "_set_one_allocation"),
        ):
            editor = graph_editor_cls.return_value
            editor.push_allocation_with_clone.return_value = clone
            allocator._push_allocation(graph, [buffer], [])
        return SimpleNamespace(
            editor=editor,
            clone=clone,
            check_committed=check_committed,
            storage_op=storage_op,
            update_op=update_op,
            plan=plan,
            with_plan=with_plan,
        )

    def test_push_emits_post_loop_drain_only_with_plan(self):
        """Drain branch: output-only clone after the loop's last member."""
        result = self._run_push(with_plan=True)
        result.check_committed.assert_called_once()
        result.editor.push_allocation_with_clone.assert_called_once_with(
            result.storage_op,
            [],
            input=False,
            private=True,
            after_fx=result.plan.loop_origin,
            lower_anchor=result.plan.anchor_op,
        )
        # The real clearing helper ran; the clone loses exactly the
        # loop/carry metadata.
        self.assertFalse(hasattr(result.clone, "loop_member"))
        self.assertFalse(hasattr(result.clone, "_loop_carry_record"))
        result.editor.change_graph_output.assert_called_once_with(
            result.storage_op, result.clone
        )

    def test_push_ordinary_output_clone_is_unchanged_without_plan(self):
        """Default-call differential: no plan -> today's exact call."""
        result = self._run_push(with_plan=False)
        result.check_committed.assert_not_called()
        result.editor.push_allocation_with_clone.assert_called_once_with(
            result.storage_op, [result.update_op], input=False
        )
        # The ordinary clone path is not touched by the drain-only clearing.
        self.assertTrue(hasattr(result.clone, "loop_member"))
        self.assertTrue(hasattr(result.clone, "_loop_carry_record"))

    def test_push_emits_no_copy_when_solver_chose_hbm(self):
        result = self._run_push(with_plan=True, address=None)
        result.editor.push_allocation_with_clone.assert_not_called()
        result.editor.change_graph_output.assert_not_called()
        # Nothing touched the clone: the HBM fallback emits no copy and no
        # metadata rewrite.
        self.assertTrue(hasattr(result.clone, "loop_member"))
        self.assertTrue(hasattr(result.clone, "_loop_carry_record"))

    def test_second_output_clone_in_same_push_keeps_the_drain_anchor(self):
        """Anchors are Operation objects, not indices.

        An earlier ordinary output clone in the same ``_push_allocation``
        call only inserts ops around existing ones, so the drain's anchor
        identity must still resolve.  The editor is mocked here; the real
        insertion (``operations.index(lower_anchor) + 1``) is exercised on a
        real captured graph in ``test_for_each_tile_lowering.py``.
        """
        from torch_spyre._inductor.scratchpad import allocator as allocator_module
        from torch_spyre._inductor.scratchpad.allocator import (
            ScratchpadAllocator,
        )
        from torch_spyre._inductor.optimizer.solver.firstfit_bestfit_solver import (
            FirstFitLayoutSolver,
        )

        allocator = ScratchpadAllocator(FirstFitLayoutSolver, 2**20)
        plan = self._isolation_plan()
        storage_op = _SentinelOp("buf2")
        update_op = _SentinelOp("buf2_update")
        other_op = _SentinelOp("outA")
        other_consumer = _SentinelOp("outA_consumer")
        graph = MagicMock()
        graph.operations = [other_op, storage_op, update_op, plan.anchor_op]
        graph.get_output_names.return_value = ["buf2", "outA"]
        graph.graph_input_names = []
        graph.get_buffer.side_effect = {
            "buf2": storage_op,
            "outA": other_op,
        }.get
        buffer = SimpleNamespace(
            name="buf2", address=0x4000, lx_view=object(), in_place=(), drain=plan
        )
        # Ordinary output clone first, then the drain: the drain's anchor is
        # the same object, whatever the ordinary push did to the list.
        buffers = [
            SimpleNamespace(
                name="outA", address=0x2000, lx_view=object(), in_place=(), drain=None
            ),
            buffer,
        ]
        clone = SimpleNamespace(
            loop_member=object(),
            _loop_carry_record=object(),
        )
        with (
            patch.object(
                allocator_module,
                "get_buffer_users",
                return_value={"buf2": [update_op], "outA": [other_consumer]},
            ),
            patch.object(allocator_module, "GraphEditor") as graph_editor_cls,
            patch.object(allocator_module, "materialize_lx_relayouts"),
            patch.object(allocator_module, "_assert_drain_plan_committed"),
            patch.object(allocator, "_set_one_allocation"),
        ):
            editor = graph_editor_cls.return_value
            editor.push_allocation_with_clone.return_value = clone
            allocator._push_allocation(graph, buffers, [])
        calls = editor.push_allocation_with_clone.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].args, (other_op, [other_consumer]))
        self.assertEqual(calls[1].args, (storage_op, []))
        self.assertEqual(calls[1].kwargs["lower_anchor"], plan.anchor_op)
        self.assertIs(plan.anchor_op, graph.operations[-1])


class TestDrainedCollective(unittest.TestCase):
    """A loop carry consumed after its loop by an in-place collective.

    The collective's result lives in its operand, so the plan accepts only the
    shape the push can rewrite whole -- every post-loop access repointable, at
    least one a collective reading the storage directly, all after the loop --
    and the rewrite moves every one of them onto the drain.  The solve around it
    is exercised in ``test_work_division.py``.
    """

    @staticmethod
    def _buffer(name, size=(8, 64)):
        from torch._inductor.ir import ComputedBuffer

        buf = MagicMock(spec=ComputedBuffer)
        buf.get_name.return_value = name
        buf.get_layout.return_value = SimpleNamespace(
            dtype=torch.float16,
            size=list(size),
            stride=[size[1], 1],
            offset=0,
            device_layout="device_layout",
        )
        return buf

    @staticmethod
    def _kernel(cls, operand, name, mutated="carry"):
        """A bare in-place kernel as ``create_inplace``/``create_wait`` leave it."""
        op = cls.__new__(cls)
        op.name = name
        op.inputs = [operand]
        op.mutation_outputs = [SimpleNamespace(mutation_names=[mutated])]
        op.alias_names = [mutated]
        return op

    def _collective(self, operand, cls=None, name="all_reduce"):
        from torch_spyre._inductor.ir import AllReduceKernel

        return self._kernel(cls or AllReduceKernel, operand, name)

    def _wait(self, operand, name="wait"):
        from torch_spyre._inductor.ir import WaitKernel

        return self._kernel(WaitKernel, operand, name)

    def _reader(self, name="reader", mutates=()):
        """A Pointwise loop reading the carry after the loop, writing ``mutates`` in place."""
        from torch._inductor.ir import Pointwise

        op = self._buffer(name)
        op.data = MagicMock(spec=Pointwise)
        op.get_mutation_names.return_value = list(mutates)
        return op

    def test_only_fully_repointable_post_loop_accesses_are_planned(self):
        from torch._inductor.ir import ReinterpretView, StorageBox, TensorBox

        from torch_spyre._inductor.ir import AllGatherKernel
        from torch_spyre._inductor.scratchpad.boundary_clones import (
            _post_loop_collective_accesses,
        )

        carry = self._buffer("carry")
        anchor = _LoopOp("anchor", (0,))
        all_reduce = self._collective(TensorBox(StorageBox(carry)))
        wait = self._wait(TensorBox(StorageBox(carry)))
        reader = self._reader()

        def plan(operations, accessors):
            # Names, not ops: IR ops are dataclasses whose __eq__ reads every
            # field, which these bare stand-ins do not have.
            graph = SimpleNamespace(operations=operations)
            accesses = _post_loop_collective_accesses(graph, "carry", accessors, anchor)
            return tuple(op.get_name() for op in accesses)

        with self.subTest("all_reduce after the loop"):
            self.assertEqual(
                plan([carry, anchor, all_reduce], [all_reduce]), ("all_reduce",)
            )
        with self.subTest("all_reduce, its wait and a reader of the result"):
            ops = [carry, anchor, all_reduce, wait, reader]
            accessors = [all_reduce, wait, reader]
            self.assertEqual(plan(ops, accessors), ("all_reduce", "wait", "reader"))
        with self.subTest("a post-loop access that cannot be repointed"):
            opaque = _extern_op("opaque")
            ops = [carry, anchor, all_reduce, wait, opaque]
            self.assertEqual(plan(ops, [all_reduce, wait, opaque]), ())
        with self.subTest("a loop that writes the carry in place"):
            # Only its loads would be renamed, so it would read the drain and
            # still write the carry.
            writer = self._reader("writer", mutates=["carry"])
            ops = [carry, anchor, all_reduce, wait, writer]
            self.assertEqual(plan(ops, [all_reduce, wait, writer]), ())
        with self.subTest("a loop that writes another buffer in place"):
            other_writer = self._reader("other_writer", mutates=["other"])
            ops = [carry, anchor, all_reduce, wait, other_writer]
            self.assertEqual(
                plan(ops, [all_reduce, wait, other_writer]),
                ("all_reduce", "wait", "other_writer"),
            )
        with self.subTest("all_reduce before the loop ends"):
            self.assertEqual(plan([carry, all_reduce, anchor], [all_reduce]), ())
        with self.subTest("no collective among the accesses"):
            self.assertEqual(plan([carry, anchor, reader], [reader]), ())
        with self.subTest("the operand is a view of the carry"):
            view = MagicMock(spec=ReinterpretView)
            through_view = self._collective(TensorBox(view))
            self.assertEqual(plan([carry, anchor, through_view], [through_view]), ())
        with self.subTest("all_gather is not rewritten yet"):
            gather = self._collective(TensorBox(StorageBox(carry)), cls=AllGatherKernel)
            self.assertEqual(plan([carry, anchor, gather], [gather]), ())

    def test_rewrite_moves_every_post_loop_access_onto_the_drain(self):
        """The all_reduce and its wait read and mutate the drain, the reader
        loads it; the carry's own wrappers and its other users are untouched."""
        from collections import defaultdict

        from torch._inductor.ir import StorageBox, TensorBox

        from torch_spyre._inductor.scratchpad.graph_editor import GraphEditor

        carry, drain = self._buffer("carry"), self._buffer("drain")
        operand = TensorBox(StorageBox(carry))
        all_reduce = self._collective(operand)
        wait = self._wait(TensorBox(StorageBox(carry)))
        reader = self._reader()
        as_user = TensorBox(StorageBox(all_reduce))
        reader_user = TensorBox(StorageBox(reader))
        other_user = TensorBox(StorageBox(self._buffer("other")))
        editor = GraphEditor.__new__(GraphEditor)
        editor.lowering = SimpleNamespace(
            name_to_users=defaultdict(
                list, {"carry": [as_user, reader_user, other_user]}
            ),
            mutated_buffers=set(),
        )

        with patch.object(editor, "_replace_loop_input") as replace_loop_input:
            editor.replace_post_loop_accesses(
                (all_reduce, wait, reader), "carry", drain
            )

        replace_loop_input.assert_called_once_with(reader, "carry", "drain")
        for kernel in (all_reduce, wait):
            self.assertEqual(GraphEditor._sole_operand_name(kernel), "drain")
            self.assertEqual(kernel.mutation_outputs[0].mutation_names, ["drain"])
            self.assertEqual(kernel.alias_names, ["drain"])
        self.assertEqual(GraphEditor.collective_operand_name(all_reduce), "drain")
        self.assertIn("drain", editor.lowering.mutated_buffers)
        self.assertIsNot(all_reduce.inputs[0], operand)
        self.assertIs(operand.data.data, carry)
        self.assertEqual(editor.lowering.name_to_users["carry"], [other_user])
        self.assertEqual(editor.lowering.name_to_users["drain"], [as_user, reader_user])

    def test_rewrite_rejects_a_drain_with_another_layout(self):
        """The collective's plan is sized from its operand's layout."""
        from collections import defaultdict

        from torch._inductor.ir import StorageBox, TensorBox

        from torch_spyre._inductor.scratchpad.graph_editor import GraphEditor

        carry = self._buffer("carry")
        operand = TensorBox(StorageBox(carry))
        all_reduce = self._collective(operand)
        editor = GraphEditor.__new__(GraphEditor)
        editor.lowering = SimpleNamespace(
            name_to_users=defaultdict(list),
            mutated_buffers=set(),
            name_to_buffer={"carry": carry},
        )
        with self.assertRaises(ValueError) as caught:
            editor.replace_post_loop_accesses(
                (all_reduce,), "carry", self._buffer("drain", size=(16, 64))
            )
        self.assertEqual(
            str(caught.exception),
            "drain is not addressing-equivalent to carry, the operand of "
            "all_reduce: size operand=[8, 64] replacement=[16, 64]",
        )
        self.assertIs(all_reduce.inputs[0], operand)

    def test_rewrite_rejection_names_an_operand_the_graph_no_longer_holds(self):
        """spyre-inference#1942: a pass rebuilt the operand's buffer without
        repointing the collective, so the collective holds an old copy. The
        rejection says so, since that, not the drain, is the bug. An operand the
        graph holds no buffer for (a graph input) is not called an old copy."""
        from collections import defaultdict

        from torch._inductor.ir import StorageBox, TensorBox

        from torch_spyre._inductor.scratchpad.graph_editor import GraphEditor

        stale = self._buffer("carry")
        stale.get_layout.return_value.device_layout = None
        all_reduce = self._collective(TensorBox(StorageBox(stale)))
        editor = GraphEditor.__new__(GraphEditor)
        editor.lowering = SimpleNamespace(
            name_to_users=defaultdict(list),
            mutated_buffers=set(),
            name_to_buffer={"carry": self._buffer("carry")},
        )
        with self.assertRaises(ValueError) as caught:
            editor.replace_post_loop_accesses(
                (all_reduce,), "carry", self._buffer("drain")
            )
        self.assertEqual(
            str(caught.exception),
            "drain is not addressing-equivalent to carry, the operand of "
            "all_reduce: device_layout operand=None replacement=device_layout. "
            "The operand is not the buffer the graph holds as carry; most likely a "
            "pass replaced carry without repointing all_reduce. To find which, "
            "rerun with SPYRE_VALIDATE_EVERY_PASS=1, which names the pass that "
            "left the old copy",
        )

        editor.lowering.name_to_buffer = {}
        with self.assertRaises(ValueError) as caught:
            editor.replace_post_loop_accesses(
                (all_reduce,), "carry", self._buffer("drain")
            )
        self.assertNotIn("not the buffer the graph holds", str(caught.exception))

    def test_output_stage_rejects_overwrite_hidden_from_liveness(self):
        """A no-read mutation names its own write, not its storage target."""
        from torch._inductor.ir import (
            ComputedBuffer,
            FixedLayout,
            MutationLayoutSHOULDREMOVE,
            Pointwise,
            StorageBox,
            TensorBox,
        )
        from torch._inductor.virtualized import ops
        from torch._subclasses.fake_tensor import FakeTensorMode

        from torch_spyre._inductor.ir import AllReduceKernel
        from torch_spyre._inductor.pass_utils import op_read_writes
        from torch_spyre._inductor.scratchpad.boundary_clones import (
            _collective_stage_storage_is_private,
        )
        from torch_spyre._inductor.loop_queries import LoopProgram
        from torch_spyre._inductor.scratchpad.utils import liveness

        # create_inplace runs the op's Meta impl under the graph's fake mode,
        # and process_kernel reads the FX node being lowered (newer torch
        # checks its target); a lowering always has one, so provide the graph's.
        gm = fx.symbolic_trace(lambda: None)
        with (
            V.set_graph_handler(GraphLowering(gm)),
            V.set_fake_mode(FakeTensorMode()),
            V.set_current_node(next(iter(gm.graph.nodes))),
        ):

            def constant(name):
                buf = ComputedBuffer(
                    name=name,
                    layout=FixedLayout(torch.device("cpu"), torch.float32, [8], [1]),
                    data=Pointwise(
                        device=torch.device("cpu"),
                        dtype=torch.float32,
                        inner_fn=lambda index: ops.constant(1, torch.float32),
                        ranges=[8],
                    ),
                )
                V.graph.name_to_buffer[name] = buf
                return buf

            result = constant("result")
            AllReduceKernel.create_inplace(
                torch.ops._c10d_functional.all_reduce_.default,
                TensorBox(StorageBox(result)),
                "sum",
                "group",
            )
            collective = V.graph.operations[-1]
            V.graph.operations = [result, collective]
            self.assertTrue(
                _collective_stage_storage_is_private(V.graph, result, collective)
            )
            overwrite = constant("overwrite")
            overwrite.layout = MutationLayoutSHOULDREMOVE(result)
            V.graph.operations.insert(1, overwrite)
            self.assertEqual(overwrite.get_mutation_names(), ["result"])
            self.assertEqual(op_read_writes(overwrite).reads, OrderedSet())
            self.assertEqual(
                {dep.name for dep in op_read_writes(overwrite).writes}, {"overwrite"}
            )
            # The scratchpad's liveness, from the graph's loop program, sees
            # ``result`` at the collective and its producer only.
            self.assertEqual(liveness(LoopProgram(V.graph))["result"], [0, 2])
            self.assertFalse(
                _collective_stage_storage_is_private(V.graph, result, collective)
            )


class TestCollectiveStageCurrentUses(unittest.TestCase):
    """Post-solve staging uses current accesses, not saved operation positions."""

    def _run_stage(
        self,
        extra_reader=False,
        *,
        placed=(),
        span=64,
        real_gaps=False,
        in_loop=None,
        extern_after=False,
    ):
        """``in_loop`` is ``"producer"`` or ``"consumer"``: that op sits in a
        LoopNode body in the program the staging builds after the solve.
        ``extern_after`` puts an extern kernel after the collective and a
        repointable reader of the result after that, and runs the real extern
        check."""
        from contextlib import nullcontext

        from torch_spyre._inductor.loop_node import LoopNode
        from torch_spyre._inductor.loop_queries import LoopProgram

        from torch._inductor.ir import ComputedBuffer

        from torch_spyre._inductor.ir import FixedTiledLayout
        from torch_spyre._inductor.scratchpad import allocator as allocator_module
        from torch_spyre._inductor.scratchpad import (
            boundary_clones as boundary_clones_module,
        )
        from torch_spyre._inductor.scratchpad.allocator import CoOptimizingAllocator
        from sog_boxes import box

        def access(name, reads=(), writes=()):
            deps = inductor_deps.ReadWrites(
                OrderedSet(
                    inductor_deps.MemoryDep(n, sympy.S.Zero, (), ()) for n in reads
                ),
                OrderedSet(
                    inductor_deps.MemoryDep(n, sympy.S.Zero, (), ()) for n in writes
                ),
                OrderedSet(),
            )
            return SimpleNamespace(
                get_name=lambda: name,
                get_read_writes=lambda: deps,
                origins=(),
            )

        inserted = access("inserted", writes=("other",))
        producer = MagicMock(spec=ComputedBuffer)
        producer.get_name.return_value = "result"
        producer.layout = MagicMock(spec=FixedTiledLayout)
        producer.origins = ()
        producer.get_read_writes.return_value = access(
            "result", writes=("result",)
        ).get_read_writes()
        collective = access("all_reduce", reads=("result",))
        operations = [inserted, producer, collective]
        if extra_reader:
            operations.insert(2, access("reader", reads=("result",)))
        if extern_after:
            from torch._inductor.ir import ExternKernel

            extern = MagicMock(spec=ExternKernel)
            extern.get_name.return_value = "extern"
            extern.origins = ()
            extern.get_read_writes.return_value = access("extern").get_read_writes()
            operations += [extern, access("late_reader", reads=("result",))]
        graph = SimpleNamespace(
            operations=operations,
            graph_input_names=[],
            get_output_names=lambda: [],
            get_buffer=lambda name: producer,
            graph=object(),
        )
        # The flat list the liveness reads stays as it is; the program the staging
        # builds from the graph sees the chosen op inside a loop body.
        looped = {"producer": producer, "consumer": collective}.get(in_loop)
        entries = [
            LoopNode("loop0", [op], induction=None, trip_count=2)
            if op is looped
            else op
            for op in operations
        ]
        buffer = box("result", 64, [0, 1])
        allocator = CoOptimizingAllocator.__new__(CoOptimizingAllocator)
        allocator.size = 1024
        gap_solver = MagicMock()
        gap_solver.alignment = 64
        gap_solver._pick_gap.return_value = SimpleNamespace(start=0)
        with (
            allocator_module.config.patch(lx_collective_output_staging=True),
            patch.object(
                allocator_module, "clone_at_graph_boundaries", return_value=True
            ),
            patch.object(
                allocator_module, "_is_matmul_op", side_effect=lambda op: op is producer
            ),
            patch.object(allocator_module, "_is_tiled_advancing", return_value=False),
            patch.object(
                allocator_module,
                "LoopProgram",
                side_effect=lambda g: LoopProgram(entries, input_names=()),
            ),
            patch.object(
                allocator_module.GraphEditor,
                "collective_operand_name",
                side_effect=lambda op: "result" if op is collective else None,
            ),
            patch.object(allocator_module, "origin_in_graph", return_value=object()),
            patch.object(
                allocator_module,
                "_extern_kernel_in_live_range",
                **(
                    {"wraps": boundary_clones_module._extern_kernel_in_live_range}
                    if extern_after
                    else {"return_value": False}
                ),
            ) as external,
            patch.object(
                allocator_module.GraphEditor,
                "is_repointable_access",
                return_value=True,
            )
            if extern_after
            else nullcontext(),
            patch.object(
                allocator_module,
                "_collective_stage_storage_is_private",
                return_value=True,
            ),
            patch.object(
                allocator_module, "buffer_not_read_in_full", return_value=False
            ),
            patch.object(
                allocator_module, "_would_produce_lx_back_gap", return_value=False
            ) as gap,
            patch.object(
                allocator_module,
                "get_ncores_for_buffers",
                return_value=({}, {}, {"result": object()}),
            ) as views,
            patch.object(allocator_module, "partition_footprint", return_value=span),
            nullcontext()
            if real_gaps
            else patch.object(
                allocator_module, "FirstFitLayoutSolver", return_value=gap_solver
            ),
        ):
            allocator._stage_collective_outputs(
                graph, [*placed, buffer], [SimpleNamespace(consumer_names=("result",))]
            )
        self.assertEqual(buffer.uses, [0, 1])
        return allocator, buffer, graph, collective, external, gap, views

    def test_staging_switch_declines_before_placement(self):
        from torch_spyre._inductor.scratchpad import allocator as allocator_module
        from torch_spyre._inductor.scratchpad.allocator import CoOptimizingAllocator
        from sog_boxes import box

        allocator = CoOptimizingAllocator.__new__(CoOptimizingAllocator)
        allocator.size = 1024
        allocator._collective_output_stages = {"stale": object()}
        held = box("held", 128, [0], address=64)
        with (
            allocator_module.config.patch(lx_collective_output_staging=False),
            patch.object(allocator_module, "liveness", return_value={}) as live,
            patch.object(allocator_module, "FirstFitLayoutSolver") as gaps,
            patch.object(
                allocator_module, "clone_at_graph_boundaries", return_value=True
            ) as clone,
        ):
            self.assertFalse(
                allocator_module.config.save_config_portable()[
                    "lx_collective_output_staging"
                ]
            )
            allocator._stage_collective_outputs(
                SimpleNamespace(get_output_names=lambda: []), [held], []
            )
        self.assertEqual(allocator._collective_output_stages, {})
        self.assertEqual(held.address, 64)
        live.assert_not_called()
        gaps.assert_not_called()
        clone.assert_not_called()
        with allocator_module.config.patch(lx_collective_output_staging=True):
            self.assertTrue(
                allocator_module.config.save_config_portable()[
                    "lx_collective_output_staging"
                ]
            )

    def test_inserted_operation_does_not_hide_eligible_stage(self):
        allocator, buffer, graph, collective, external, gap, views = self._run_stage()
        self.assertEqual(allocator._collective_output_stages, {"result": (collective,)})
        self.assertEqual(buffer.address, 0)
        external.assert_called_once_with(graph, (1, 2), excluded_op=collective)
        gap.assert_called_once_with(graph, "result", [1, 2])
        views.assert_called_once()

    def test_collective_check_keeps_the_producer_to_collective_range(self):
        """The LX value lives only from the producer to the collective: an
        extern kernel after the collective, before a later reader that moves to
        the HBM drain, does not block staging."""
        from torch_spyre._inductor.scratchpad.boundary_clones import (
            _extern_kernel_in_live_range,
        )

        allocator, buffer, graph, collective, external, *_ = self._run_stage(
            extern_after=True
        )
        self.assertEqual(allocator._collective_output_stages["result"][0], collective)
        self.assertEqual(buffer.address, 0)
        external.assert_called_once_with(graph, (1, 2), excluded_op=collective)
        # The buffer's whole range, to the late reader, reaches the extern kernel.
        self.assertTrue(
            _extern_kernel_in_live_range(graph, (1, 4), excluded_op=collective)
        )

    def test_an_op_inside_a_loop_body_is_not_staged(self):
        # The loop-free twin is staged, so the declines below can fail.
        allocator, buffer, _, collective, *_ = self._run_stage()
        self.assertEqual(allocator._collective_output_stages, {"result": (collective,)})
        self.assertEqual(buffer.address, 0)
        for in_loop in ("producer", "consumer"):
            with self.subTest(in_loop=in_loop):
                allocator, buffer, _, _, external, gap, views = self._run_stage(
                    in_loop=in_loop
                )
                self.assertEqual(allocator._collective_output_stages, {})
                self.assertIsNone(buffer.address)
                external.assert_not_called()
                gap.assert_not_called()
                views.assert_not_called()

    def test_new_current_reader_prevents_stage(self):
        allocator, buffer, _, _, external, gap, views = self._run_stage(
            extra_reader=True
        )
        self.assertEqual(allocator._collective_output_stages, {})
        self.assertIsNone(buffer.address)
        external.assert_not_called()
        gap.assert_not_called()
        views.assert_not_called()

    def test_real_gap_solver_keeps_stages_disjoint_or_declines(self):
        from sog_boxes import box
        from torch_spyre._inductor.optimizer.steps import Relayout

        out, reduction = sympy.symbols("out reduction", integer=True)
        placed = [
            box(
                "split_k",
                512,
                [90],
                address=0,
                core_divisions=[
                    CoreDivisionAndTiling(
                        splits={out: 2, reduction: 4},
                        reduction_syms=frozenset({reduction}),
                    )
                ],
                chosen_division=0,
            ),
            Relayout(
                "__spyre_lx_relayout__:copy",
                128,
                [91],
                address=384,
                core_divisions=[CoreDivisionAndTiling()],
                chosen_division=0,
            ),
            box("late", 256, [92], address=768),
        ]
        # Reduction cores retain the full output part. Lifetimes do not
        # overlap the candidate, but staging must still avoid every span.
        self.assertEqual(placed[0].per_core_size(0), 256)
        spans = ((0, 256), (384, 512), (768, 1024))
        for span in (256, 384):
            with self.subTest(span=span):
                allocator, staged, _, collective, *_ = self._run_stage(
                    placed=placed,
                    span=span,
                    real_gaps=True,
                )
                self.assertEqual([b.address for b in placed], [0, 384, 768])
                if span == 384:
                    self.assertIsNone(staged.address)
                    self.assertEqual(allocator._collective_output_stages, {})
                else:
                    self.assertEqual(staged.address, 512)
                    self.assertEqual(
                        allocator._collective_output_stages, {"result": (collective,)}
                    )
                    for start, end in spans:
                        self.assertTrue(
                            staged.address + span <= start or end <= staged.address
                        )

    def test_stage_push_rewrites_a_captured_matmul_collective(self):
        from torch._inductor.ir import ComputedBuffer, StorageBox, TensorBox
        from torch.fx.experimental.proxy_tensor import make_fx

        from torch_spyre._C import SpyreTensorLayout
        from torch_spyre._inductor.ir import (
            AllReduceKernel,
            FixedTiledLayout,
            WaitKernel,
        )
        from torch_spyre._inductor.lowering import enable_spyre_lowerings
        from torch_spyre._inductor.pass_utils import (
            _is_matmul_op,
            op_read_writes,
            origin_in_graph,
        )
        from torch_spyre._inductor.scratchpad.allocator import (
            ScratchpadAllocator,
        )
        from torch_spyre._inductor.scratchpad.boundary_clones import (
            _post_loop_collective_accesses,
        )
        from torch_spyre._inductor.scratchpad.graph_editor import (
            GraphEditor,
            unwrapped_buffer_name,
        )
        from torch_spyre._inductor.optimizer.solver.firstfit_bestfit_solver import (
            FirstFitLayoutSolver,
        )
        from sog_boxes import box

        c10d = torch.ops._c10d_functional

        def fn(x, weight):
            # The in-place form Inductor's reinplace pass produces; the
            # functional all_reduce lowers onto a clone of the matmul instead.
            reduced = c10d.all_reduce_.default(x @ weight, "sum", "test_staging")
            return c10d.wait_tensor.default(reduced) * 2.0

        args = (
            torch.empty(8, 16, dtype=torch.float16),
            torch.empty(16, 64, dtype=torch.float16),
        )
        gm = make_fx(fn, tracing_mode="fake")(*args)
        inputs = [n.meta["val"] for n in gm.graph.nodes if n.op == "placeholder"]
        fake_mode = inputs[0].fake_mode
        graph = GraphLowering(gm, example_inputs=inputs, shape_env=fake_mode.shape_env)
        with (
            V.set_graph_handler(graph),
            V.set_fake_mode(fake_mode),
            enable_spyre_lowerings(),
        ):
            graph.run(*inputs)
            (collective,) = [
                op for op in graph.operations if isinstance(op, AllReduceKernel)
            ]
            source = graph.get_buffer(GraphEditor.collective_operand_name(collective))
            self.assertIsInstance(source, ComputedBuffer)
            self.assertTrue(_is_matmul_op(source))
            size, stride = list(source.layout.size), list(source.layout.stride)
            source.layout = FixedTiledLayout(
                torch.device("cpu"),
                torch.float16,
                size,
                stride,
                SpyreTensorLayout(size, stride, torch.float16, [0, 1]),
            )
            (wait,) = [op for op in graph.operations if isinstance(op, WaitKernel)]
            (reader,) = [
                op
                for op in graph.operations
                if isinstance(op, ComputedBuffer)
                and op is not source
                and source.get_name() in {dep.name for dep in op_read_writes(op).reads}
            ]
            # The in-place result lives in the matmul's storage, so the wait
            # and the reader access it too, and all three move to the drain.
            accesses = _post_loop_collective_accesses(
                graph, source.get_name(), [collective, wait, reader], source
            )
            self.assertEqual(accesses, (collective, wait, reader))
            # CPU lowering does not index the extern operands' users. Include
            # the real collective and wait to test the editor's index update.
            for op in (collective, wait):
                user = TensorBox(StorageBox(op))
                self.assertEqual(unwrapped_buffer_name(user), op.get_name())
                if user not in graph.name_to_users[source.get_name()]:
                    graph.name_to_users[source.get_name()].append(user)
            original_operand = collective.inputs[0]
            old_users = list(graph.name_to_users[source.get_name()])
            moved_names = {op.get_name() for op in accesses}
            moved_users = [
                user for user in old_users if unwrapped_buffer_name(user) in moved_names
            ]
            kept_users = [user for user in old_users if user not in moved_users]
            self.assertTrue(moved_users)
            allocator = ScratchpadAllocator(FirstFitLayoutSolver, 4096)
            allocator._collective_output_stages = {source.get_name(): accesses}
            view = object()
            allocator._push_allocation(
                graph,
                [
                    box(
                        source.get_name(),
                        1024,
                        [0, 1],
                        address=128,
                        lx_view=view,
                    )
                ],
                [],
            )

            drain_name = GraphEditor.collective_operand_name(collective)
            self.assertNotEqual(drain_name, source.get_name())
            drain = graph.get_buffer(drain_name)
            self.assertIs(graph.operations[graph.operations.index(source) + 1], drain)
            self.assertLess(
                graph.operations.index(drain), graph.operations.index(collective)
            )
            # create_inplace records the mutation on a MutationOutput.
            self.assertEqual(
                [m.mutation_names for m in collective.mutation_outputs], [[drain_name]]
            )
            self.assertIn(
                drain_name, {dep.name for dep in op_read_writes(collective).reads}
            )
            # The wait and the later reader follow the result onto the drain.
            self.assertEqual(GraphEditor._sole_operand_name(wait), drain_name)
            reader_reads = {dep.name for dep in op_read_writes(reader).reads}
            self.assertIn(drain_name, reader_reads)
            self.assertNotIn(source.get_name(), reader_reads)
            self.assertEqual(original_operand.get_name(), source.get_name())
            self.assertEqual(graph.name_to_users[drain_name], moved_users)
            self.assertEqual(graph.name_to_users[source.get_name()], kept_users)
            self.assertEqual(source.layout.allocation, {"lx": 128})
            self.assertIs(source.layout.lx_view, view)
            self.assertEqual(drain.layout.allocation, {})
            self.assertIsNone(drain.layout.lx_view)
            self.assertEqual(drain.layout.stride, source.layout.stride)
            self.assertIs(
                drain.origin_node.args[0], origin_in_graph(source.origins, gm.graph)
            )
            self.assertIs(
                origin_in_graph(collective.origins, gm.graph).args[0], drain.origin_node
            )
            gm.graph.lint()

    def test_rebuilding_a_collective_operand_repoints_the_collective(self):
        """spyre-inference#1942: ``insert_bmm_padding`` rebuilds a matmul whose K
        is not stick-aligned as a new object. The all_reduce and the wait that
        read it must follow the rebuild, whether they hold it bare (as lowered)
        or inside a ``TensorBox``; otherwise they keep the pre-rebuild object,
        which never gets a device layout."""
        from torch._inductor.ir import Buffer, StorageBox, TensorBox
        from torch.fx.experimental.proxy_tensor import make_fx

        from torch_spyre._inductor.ir import AllReduceKernel, WaitKernel
        from torch_spyre._inductor.lowering import enable_spyre_lowerings
        from torch_spyre._inductor.pass_utils import replace_computed_buffer_body
        from torch_spyre._inductor.scratchpad.graph_editor import GraphEditor

        c10d = torch.ops._c10d_functional

        def fn(x, weight):
            reduced = c10d.all_reduce_.default(x @ weight, "sum", "test_rebuild")
            return c10d.wait_tensor.default(reduced) * 2.0

        def operand(kernel):
            node = kernel.inputs[0]
            while not isinstance(node, Buffer):
                node = node.data
            return node

        args = (
            torch.empty(8, 16, dtype=torch.float16),
            torch.empty(16, 64, dtype=torch.float16),
        )
        for holding in ("bare", "TensorBox"):
            gm = make_fx(fn, tracing_mode="fake")(*args)
            inputs = [n.meta["val"] for n in gm.graph.nodes if n.op == "placeholder"]
            fake_mode = inputs[0].fake_mode
            graph = GraphLowering(
                gm, example_inputs=inputs, shape_env=fake_mode.shape_env
            )
            with (
                V.set_graph_handler(graph),
                V.set_fake_mode(fake_mode),
                enable_spyre_lowerings(),
            ):
                graph.run(*inputs)
                kernels = [
                    op
                    for op in graph.operations
                    if isinstance(op, (AllReduceKernel, WaitKernel))
                ]
                self.assertEqual(len(kernels), 2)
                (collective,) = [
                    op for op in kernels if isinstance(op, AllReduceKernel)
                ]
                name = GraphEditor.collective_operand_name(collective)
                source = graph.get_buffer(name)
                for kernel in kernels:
                    self.assertIs(operand(kernel), source)
                    if holding == "bare":
                        # The lowering hands the kernels the buffer itself.
                        self.assertIs(kernel.inputs[0], source)
                    else:
                        kernel.inputs[0] = TensorBox(StorageBox(source))
                rebuilt = replace_computed_buffer_body(
                    source, source.data, graph.operations, pass_name="test"
                )
                self.assertIsNot(rebuilt, source)
                self.assertIs(graph.get_buffer(name), rebuilt)
                for kernel in kernels:
                    with self.subTest(kernel=type(kernel).__name__, holding=holding):
                        self.assertIs(operand(kernel), rebuilt)
                        if holding == "bare":
                            self.assertIs(kernel.inputs[0], rebuilt)
                        elif holding == "TensorBox":
                            self.assertIsInstance(kernel.inputs[0], TensorBox)

    def test_validation_names_a_kernel_left_on_a_replaced_buffer(self):
        """The opt-in check after every pass reports an extern kernel still holding
        a buffer the graph replaced (spyre-inference#1942), and nothing for a
        freshly lowered graph or a rebuild that repoints its readers."""
        import copy

        from torch.fx.experimental.proxy_tensor import make_fx

        from torch_spyre._inductor.ir import AllReduceKernel
        from torch_spyre._inductor.lowering import enable_spyre_lowerings
        from torch_spyre._inductor.pass_utils import replace_computed_buffer_body
        from torch_spyre._inductor.passes import (
            InvalidGraphError,
            check_buffer_references,
            stale_buffer_references,
        )
        from torch_spyre._inductor.scratchpad.graph_editor import GraphEditor

        c10d = torch.ops._c10d_functional

        def fn(x, weight):
            reduced = c10d.all_reduce_.default(x @ weight, "sum", "test_check")
            return c10d.wait_tensor.default(reduced) * 2.0

        def lowered():
            args = (
                torch.empty(8, 16, dtype=torch.float16),
                torch.empty(16, 64, dtype=torch.float16),
            )
            gm = make_fx(fn, tracing_mode="fake")(*args)
            inputs = [n.meta["val"] for n in gm.graph.nodes if n.op == "placeholder"]
            fake_mode = inputs[0].fake_mode
            graph = GraphLowering(
                gm, example_inputs=inputs, shape_env=fake_mode.shape_env
            )
            return graph, inputs, fake_mode

        for repoint in (False, True):
            graph, inputs, fake_mode = lowered()
            with (
                V.set_graph_handler(graph),
                V.set_fake_mode(fake_mode),
                enable_spyre_lowerings(),
            ):
                graph.run(*inputs)
                self.assertEqual(stale_buffer_references(graph), [])
                (collective,) = [
                    op for op in graph.operations if isinstance(op, AllReduceKernel)
                ]
                name = GraphEditor.collective_operand_name(collective)
                source = graph.get_buffer(name)
                if repoint:
                    replace_computed_buffer_body(
                        source, source.data, graph.operations, pass_name="test"
                    )
                    self.assertEqual(stale_buffer_references(graph), [])
                    continue
                # A rebuild that forgets the kernels, as before the #1942 fix.
                rebuilt = copy.copy(source)
                graph.name_to_buffer[name] = rebuilt
                position = next(
                    i for i, op in enumerate(graph.operations) if op is source
                )
                graph.operations[position] = rebuilt
                problems = stale_buffer_references(graph)
                self.assertEqual(len(problems), 2, problems)
                self.assertTrue(
                    all(f"input is an old copy of {name}" in p for p in problems),
                    problems,
                )
                with self.assertRaisesRegex(
                    InvalidGraphError, "after pre-scheduling pass padding"
                ):
                    check_buffer_references(graph, "padding")


class _LoopOp:
    """Operation stand-in with an optional counted-loop path and mutations."""

    def __init__(self, name, path=None, mutates=()):
        self.name = name
        self.operation_name = name
        if path is not None:
            # loop_count lets LoopProgram read each level's trip count.
            self.loop_member = SimpleNamespace(
                loop_group_id=path, loop_count=[2] * len(path)
            )
        self._mutates = list(mutates)

    def get_name(self):
        return self.name

    def get_mutation_names(self):
        return list(self._mutates)

    def __repr__(self):
        return f"_LoopOp({self.name!r})"


def _extern_op(name, path=None):
    """A real ``ExternKernel`` instance (isinstance is what the guards test)."""
    from torch._inductor.ir import ExternKernel

    class _Extern(ExternKernel):
        def __init__(self):  # bypass IR construction; identity only
            pass

        def get_mutation_names(self):
            return []

        def get_device(self):  # a Spyre extern: runs once, outside the loop
            return torch.device("spyre")

    op = _Extern()
    object.__setattr__(op, "name", name)
    if path is not None:
        object.__setattr__(op, "loop_member", SimpleNamespace(loop_group_id=path))
    return op


class TestHoistedInputClone(unittest.TestCase):
    """An LX clone of a graph input read inside a counted loop runs once, before it.

    The clone copies the whole input, so re-running it every trip rewrites the
    same LX bytes; the input's lifetime (``buffer_lifetimes``) already reserves
    its address from the loop's entry.  These tests pin the entry choice,
    the decline cases and the push call shape.
    """

    def _graph(self, ops):
        return SimpleNamespace(operations=list(ops))

    def test_entry_is_the_loop_start_the_lifetime_reserves_from(self):
        """The hoist position and the reserved interval are the same index."""
        from torch_spyre._inductor import loop_queries as loop_queries_module
        from torch_spyre._inductor.loop_queries import LoopProgram
        from torch_spyre._inductor.scratchpad import utils as utils_module

        x_dep = SimpleNamespace(name="x")
        pre = _LoopOp("pre")
        head = _LoopOp("head", (0,))
        reader = _LoopOp("reader", (0,))
        tail = _LoopOp("tail", (0,))
        ops = [pre, head, reader, tail]
        rw = {
            "pre": SimpleNamespace(reads=[], writes=[SimpleNamespace(name="pre")]),
            "head": SimpleNamespace(reads=[], writes=[SimpleNamespace(name="head")]),
            "reader": SimpleNamespace(
                reads=[x_dep], writes=[SimpleNamespace(name="reader")]
            ),
            "tail": SimpleNamespace(reads=[], writes=[SimpleNamespace(name="tail")]),
        }
        graph = SimpleNamespace(operations=ops, graph_input_names=["x"])
        with (
            patch.object(
                utils_module, "op_read_writes", side_effect=lambda op: rw[op.name]
            ),
            patch.object(
                loop_queries_module,
                "op_read_writes",
                side_effect=lambda op: rw[op.name],
            ),
        ):
            live_ranges = utils_module.buffer_lifetimes(LoopProgram(graph))
        entry = utils_module.loop_entry(LoopProgram(graph), reader)
        self.assertEqual(live_ranges["x"], (ops.index(entry), len(ops)))

    def test_loop_entry_is_the_first_op_of_the_outermost_loop(self):
        from torch_spyre._inductor.scratchpad.utils import loop_entry

        pre = _LoopOp("pre")
        head = _LoopOp("head", (0,))
        inner = _LoopOp("inner", (0, 1))
        later = _LoopOp("later", (0,))
        other = _LoopOp("other", (1,))
        program = LoopProgram(self._graph([pre, head, inner, later, other]))
        self.assertIs(loop_entry(program, inner), head)
        self.assertIs(loop_entry(program, later), head)
        self.assertIs(loop_entry(program, other), other)
        self.assertIsNone(loop_entry(program, pre))

    def test_hoist_allowed_when_a_non_member_op_follows_the_last_reader(self):
        """In a built loop body, an op after the last reader keeps the hoist.

        ``clone`` has no ``loop_member`` but runs in the body, after ``reader``,
        so ``reader`` is not the loop's last op: x's lifetime reaches past its
        last read to the loop's end and the reverse-parent edge cannot take its slot.
        """
        from torch_spyre._inductor.loop_node import LoopNode, OpsView
        from torch_spyre._inductor.scratchpad import utils as utils_module
        from torch_spyre._inductor.scratchpad.boundary_clones import (
            _hoisted_input_clone_entry,
        )

        pre = _LoopOp("pre")
        head = _LoopOp("head")
        reader = _LoopOp("reader")
        clone = _LoopOp("clone")
        loop = LoopNode("loop", [head, reader, clone], induction=None, trip_count=4)
        rw = {
            "pre": SimpleNamespace(reads=[], writes=[SimpleNamespace(name="pre")]),
            "head": SimpleNamespace(reads=[], writes=[SimpleNamespace(name="head")]),
            "reader": SimpleNamespace(
                reads=[SimpleNamespace(name="x")],
                writes=[SimpleNamespace(name="reader")],
            ),
            "clone": SimpleNamespace(reads=[], writes=[SimpleNamespace(name="clone")]),
        }
        graph = SimpleNamespace(
            operations=OpsView([pre, loop]), graph_input_names=["x"]
        )
        with (
            patch.object(
                utils_module, "op_read_writes", side_effect=lambda op: rw[op.name]
            ),
            patch.object(
                loop_queries_module,
                "op_read_writes",
                side_effect=lambda op: rw[op.name],
            ),
        ):
            program = LoopProgram(graph)
            self.assertIs(
                _hoisted_input_clone_entry(graph, "x", [reader], program=program),
                head,
            )
            uses = program.uses("x")
            live_ranges = utils_module.buffer_lifetimes(program)
            self.assertGreater(live_ranges["x"][1], uses[-1] + 1)

    def test_an_unmerged_reader_that_ends_the_loop_is_hoisted(self):
        """A reader that ends the loop no longer declines the hoist by itself.

        ``reader`` is the body's last op, so x's lifetime ends at its last read
        and the reverse-parent edge may give x's slot to ``reader``.  The old
        last-reader rule declined the hoist for that alone.  The hoist now asks
        the solve: with no child at x's address (``handoff_child=None``) nothing
        reuses x's bytes inside the loop, and the clone runs once before it.
        """
        from torch_spyre._inductor.loop_node import LoopNode, OpsView
        from torch_spyre._inductor.scratchpad.boundary_clones import (
            _hoisted_input_clone_entry,
        )

        pre = _LoopOp("pre")
        head = _LoopOp("head")
        reader = _LoopOp("reader")
        loop = LoopNode("loop", [head, reader], induction=None, trip_count=4)
        graph = SimpleNamespace(
            operations=OpsView([pre, loop]), graph_input_names=["x"]
        )
        program = LoopProgram(graph)
        self.assertIs(
            _hoisted_input_clone_entry(
                graph, "x", [reader], program=program, handoff_child=None
            ),
            head,
        )

    def test_no_hoist_when_the_merged_child_runs_in_the_loop(self):
        """The solve gave x's address to ``reader``, which runs in the loop: on
        trip 1 it overwrites x, so a once-only clone would leave trip 2 reading
        ``reader``'s bytes."""
        from torch_spyre._inductor.scratchpad.boundary_clones import (
            _hoisted_input_clone_entry,
        )

        pre = _LoopOp("pre")
        head = _LoopOp("head", (0,))
        reader = _LoopOp("reader", (0,))
        graph = self._graph([pre, head, reader])
        program = LoopProgram(graph)
        self.assertIsNone(
            _hoisted_input_clone_entry(
                graph, "x", [reader], program=program, handoff_child="reader"
            )
        )
        self.assertIs(
            _hoisted_input_clone_entry(
                graph, "x", [reader], program=program, handoff_child=None
            ),
            head,
        )

    def test_no_hoist_when_a_post_solve_op_follows_the_merged_child(self):
        """#7053: a post-solve edit puts an op after the merged child in the body.

        The reader no longer ends the loop in the program after the edit, which
        the old graph question would have read as "no handoff".  The solve did
        merge it, so the hoist is still declined.
        """
        from torch_spyre._inductor.loop_node import LoopNode, OpsView, insert_after
        from torch_spyre._inductor.scratchpad.boundary_clones import (
            _hoisted_input_clone_entry,
        )

        pre = _LoopOp("pre")
        head = _LoopOp("head")
        reader = _LoopOp("reader")
        later = _LoopOp("coarse_tile_copy")
        loop = LoopNode("loop", [head, reader], induction=None, trip_count=4)
        graph = SimpleNamespace(
            operations=OpsView([pre, loop]), graph_input_names=["x"]
        )
        insert_after(graph.operations, reader, later)
        self.assertEqual(loop.body, [head, reader, later])
        program = LoopProgram(graph)
        self.assertIsNone(
            _hoisted_input_clone_entry(
                graph, "x", [reader], program=program, handoff_child="reader"
            )
        )
        self.assertIs(
            _hoisted_input_clone_entry(
                graph, "x", [reader], program=program, handoff_child=None
            ),
            head,
        )

    def test_hoist_when_the_merged_child_runs_after_the_loop(self):
        """x is read in the loop and last by ``tail`` after it, which takes x's
        address in place.  The overwrite happens after the loop's last trip, so
        the clone still runs once before the loop."""
        from torch_spyre._inductor.scratchpad.boundary_clones import (
            _hoisted_input_clone_entry,
        )

        pre = _LoopOp("pre")
        head = _LoopOp("head", (0,))
        r1 = _LoopOp("r1", (0,))
        tail = _LoopOp("tail")
        graph = self._graph([pre, head, r1, tail])
        self.assertIs(
            _hoisted_input_clone_entry(
                graph,
                "x",
                [r1, tail],
                program=LoopProgram(graph),
                handoff_child="tail",
            ),
            head,
        )

    def test_no_hoist_when_the_merged_child_is_not_in_the_program(self):
        """A merged child the current program does not hold (a post-solve edit
        replaced its op) declines: whether it runs in the loop is unknown."""
        from torch_spyre._inductor.scratchpad.boundary_clones import (
            _hoisted_input_clone_entry,
        )

        pre = _LoopOp("pre")
        head = _LoopOp("head", (0,))
        reader = _LoopOp("reader", (0,))
        graph = self._graph([pre, head, reader])
        self.assertIsNone(
            _hoisted_input_clone_entry(
                graph,
                "x",
                [reader],
                program=LoopProgram(graph),
                handoff_child="gone",
            )
        )

    def test_handoff_children_maps_a_parent_to_the_child_at_its_address(self):
        from torch_spyre._inductor.optimizer.apply_plan import (
            _in_place_handoff_children,
        )

        def buf(name, address, *parents):
            return SimpleNamespace(
                name=name, address=address, size=0x1000, in_place=_in_place_of(*parents)
            )

        x = buf("x", 0x4000)
        self.assertEqual(
            _in_place_handoff_children([x, buf("reader", 0x4000, x)], {"x"}),
            {"x": "reader"},
        )
        self.assertEqual(
            _in_place_handoff_children([x, buf("reader", 0x8000, x)], {"x"}), {}
        )
        self.assertEqual(
            _in_place_handoff_children([x, buf("reader", None, x)], {"x"}), {}
        )
        unplaced = buf("x", None)
        self.assertEqual(
            _in_place_handoff_children([unplaced, buf("r", None, unplaced)], {"x"}),
            {},
        )
        self.assertEqual(_in_place_handoff_children([x, buf("t", 0x4000)], {"x"}), {})
        self.assertEqual(
            _in_place_handoff_children([x, buf("reader", 0x4000, x)], set()), {}
        )

    def test_handoff_children_rejects_two_children_at_one_parent_s_address(self):
        from torch_spyre._inductor.optimizer.apply_plan import (
            _in_place_handoff_children,
        )

        x = SimpleNamespace(name="x", address=0x4000, in_place=())
        buffers = [
            x,
            SimpleNamespace(name="a", address=0x4000, in_place=_in_place_of(x)),
            SimpleNamespace(name="b", address=0x4000, in_place=_in_place_of(x)),
        ]
        with self.assertRaisesRegex(RuntimeError, "x"):
            _in_place_handoff_children(buffers, {"x"})

    def test_handoff_children_rejects_a_child_partly_over_its_parent(self):
        """The hoist trusts that a declared child is either merged (same
        address) or in disjoint bytes; a solve that broke that would make a
        hoisted clone read overwritten bytes on trip 2, so it fails loudly."""
        from torch_spyre._inductor.optimizer.apply_plan import (
            _in_place_handoff_children,
        )

        x = SimpleNamespace(name="x", address=0x4000, size=0x1000, in_place=())

        def child(address):
            return SimpleNamespace(
                name="reader", address=address, size=0x1000, in_place=_in_place_of(x)
            )

        with self.assertRaisesRegex(RuntimeError, "x.*reader|reader.*x"):
            _in_place_handoff_children([x, child(0x4800)], {"x"})
        with self.assertRaisesRegex(RuntimeError, "x.*reader|reader.*x"):
            _in_place_handoff_children([x, child(0x3800)], {"x"})
        # Touching, not overlapping: disjoint bytes, no merge.
        self.assertEqual(_in_place_handoff_children([x, child(0x5000)], {"x"}), {})
        self.assertEqual(_in_place_handoff_children([x, child(0x3000)], {"x"}), {})

    def test_handoff_children_sizes_a_division_buffer_by_its_chosen_division(self):
        """A division box's ``size`` is its total footprint; the bytes
        it holds per core are ``per_core_size(chosen_division)``."""
        from torch_spyre._inductor.optimizer.apply_plan import (
            _in_place_handoff_children,
        )

        x = SimpleNamespace(name="x", address=0x4000, size=0x1000, in_place=())
        reader = box(
            name="reader",
            size=0x4000,
            uses=[3],
            in_place=_in_place_of(x),
            core_divisions=[CoreDivisionAndTiling(splits={0: 16})],
            address=0x5000,
        )
        reader.chosen_division = 0
        self.assertEqual(reader.per_core_size(0), 0x400)
        # Its total size (0x4000) would overlap x's bytes; its per-core
        # footprint does not.
        self.assertEqual(_in_place_handoff_children([x, reader], {"x"}), {})
        reader.address = 0x4C00
        with self.assertRaisesRegex(RuntimeError, "reader"):
            _in_place_handoff_children([x, reader], {"x"})

    def test_no_hoist_when_an_extern_kernel_is_the_first_op_of_the_body(self):
        """An off-Spyre extern kernel first in a built body is the loop entry.

        The clone would be live across it from the entry to the consumer, so the
        extern-kernel gate declines the hoist.
        """
        from torch_spyre._inductor.loop_facts import runs_once_outside_loops
        from torch_spyre._inductor.loop_node import LoopNode, OpsView
        from torch_spyre._inductor.scratchpad.boundary_clones import (
            _hoisted_input_clone_entry,
        )
        from torch_spyre._inductor.scratchpad.utils import loop_entry

        extern = _extern_op("fallback")
        # Off Spyre: rule 7 keeps a Spyre extern kernel out of a loop body.
        object.__setattr__(extern, "get_device", lambda: torch.device("cpu"))
        self.assertFalse(runs_once_outside_loops(extern))
        consumer = _LoopOp("bmm")
        tail = _LoopOp("add")
        loop = LoopNode("loop", [extern, consumer, tail], induction=None, trip_count=4)
        graph = SimpleNamespace(operations=OpsView([_LoopOp("pre"), loop]))
        program = LoopProgram(graph)
        self.assertIs(loop_entry(program, consumer), extern)
        self.assertIsNone(
            _hoisted_input_clone_entry(graph, "x", [consumer], program=program)
        )

    def test_hoist_check_raises_on_a_program_from_before_an_edit(self):
        from torch_spyre._inductor.scratchpad.boundary_clones import (
            _hoisted_input_clone_entry,
        )

        head = _LoopOp("head", (0,))
        consumer = _LoopOp("bmm", (0,))
        tail = _LoopOp("add", (0,))
        graph = self._graph([_LoopOp("pre"), head, consumer, tail])
        program = LoopProgram(graph)
        graph.operations.insert(1, _LoopOp("inserted"))
        with (
            patch.dict(os.environ, {"TORCH_SPYRE_CHECK_LOOPS": "1"}),
            self.assertRaisesRegex(RuntimeError, r"_hoisted_input_clone_entry.*stale"),
        ):
            _hoisted_input_clone_entry(graph, "x", [consumer], program=program)

    def test_hoist_entry_for_an_in_loop_first_consumer(self):
        from torch_spyre._inductor.scratchpad.boundary_clones import (
            _hoisted_input_clone_entry,
        )

        pre = _LoopOp("pre")
        head = _LoopOp("head", (0,))
        consumer = _LoopOp("bmm", (0,))
        tail = _LoopOp("add", (0,))  # loop ends with an op that does not read x
        graph = self._graph([pre, head, consumer, tail])
        self.assertIs(
            _hoisted_input_clone_entry(
                graph, "x", [consumer], program=LoopProgram(graph)
            ),
            head,
        )

    def test_no_hoist_when_the_first_consumer_is_outside_any_loop(self):
        from torch_spyre._inductor.scratchpad.boundary_clones import (
            _hoisted_input_clone_entry,
        )

        consumer = _LoopOp("add")
        in_loop = _LoopOp("bmm", (0,))
        graph = self._graph([consumer, in_loop])
        program = LoopProgram(graph)
        self.assertIsNone(
            _hoisted_input_clone_entry(graph, "x", [consumer, in_loop], program=program)
        )
        self.assertIsNone(_hoisted_input_clone_entry(graph, "x", [], program=program))

    def test_no_hoist_when_any_op_mutates_the_input(self):
        from torch_spyre._inductor.scratchpad.boundary_clones import (
            _hoisted_input_clone_entry,
        )

        consumer = _LoopOp("bmm", (0,))
        writer = _LoopOp("copy_", (0,), mutates=["x"])
        graph = self._graph([consumer, writer, _LoopOp("add", (0,))])
        self.assertIsNone(
            _hoisted_input_clone_entry(
                graph, "x", [consumer, writer], program=LoopProgram(graph)
            )
        )

    def test_no_hoist_across_an_extern_kernel_before_the_first_use(self):
        from torch_spyre._inductor.scratchpad.boundary_clones import (
            _hoisted_input_clone_entry,
        )

        head = _LoopOp("head", (0,))
        extern = _extern_op("fallback")
        consumer = _LoopOp("bmm", (0,))
        graph = self._graph([head, extern, consumer, _LoopOp("add", (0,))])
        self.assertIsNone(
            _hoisted_input_clone_entry(
                graph, "x", [consumer], program=LoopProgram(graph)
            )
        )

    def test_no_hoist_across_multi_output_fallback_after_the_last_use(self):
        from torch._inductor.ir import FallbackKernel
        from torch_spyre._inductor.scratchpad.boundary_clones import (
            _hoisted_input_clone_entry,
        )

        class _Fallback(FallbackKernel):
            def __init__(self):
                self.name = "fallback"
                self.outputs = [_SentinelOp("out0"), _SentinelOp("out1")]

            def get_mutation_names(self):
                return []

            def get_device(self):  # a Spyre extern: runs once, outside the loop
                return torch.device("spyre")

        head = _LoopOp("head", (0,))
        reader = _LoopOp("reader", (0,))
        fallback = _Fallback()
        # The fallback is after x's last read, but the whole loop must wait
        # for its output. A hoisted clone could run before this unbracketed
        # fallback; the per-trip clone remains inside that waiting loop.
        tail = _make_inside_consumer_op("tail", "out0", (0,))
        tail.get_mutation_names.return_value = []
        ops = [head, reader, fallback, tail]
        with config.patch({"enable_lx_context_switching": True}):
            graph = self._graph(ops)
            self.assertIsNone(
                _hoisted_input_clone_entry(
                    graph, "x", [reader], program=LoopProgram(graph)
                )
            )
            result = self._run_input_push(ops, [reader])
        result.editor.push_allocation_with_clone.assert_called_once_with(
            result.source,
            [reader],
            input=True,
            lx_view=result.lx_view,
            lower_before=None,
        )
        for attr in ("loop_member", "_loop_carry_record"):
            self.assertTrue(hasattr(result.clone, attr), attr)
        result.set_alloc.assert_called_once_with(result.clone, 0x4000, result.lx_view)

    def _run_input_push(self, ops, users, extra_buffers=lambda x: ()):
        """Push the LX-resident input ``x`` with ``extra_buffers(x)``, the
        other solved boxes, which may name ``x`` as their in-place parent."""
        from torch_spyre._inductor.scratchpad import allocator as allocator_module
        from torch_spyre._inductor.scratchpad.allocator import ScratchpadAllocator
        from torch_spyre._inductor.optimizer.solver.firstfit_bestfit_solver import (
            FirstFitLayoutSolver,
        )

        allocator = ScratchpadAllocator(FirstFitLayoutSolver, 2**20)
        graph = MagicMock()
        graph.operations = list(ops)
        graph.get_output_names.return_value = []
        graph.graph_input_names = ["x"]
        source = _SentinelOp("x")
        graph.get_buffer.return_value = source
        lx_view = object()
        buffer = SimpleNamespace(
            name="x", address=0x4000, size=0x1000, lx_view=lx_view, in_place=()
        )
        clone = SimpleNamespace(
            loop_member=object(),
            _loop_carry_record=object(),
        )
        with (
            patch.object(
                allocator_module, "get_buffer_users", return_value={"x": list(users)}
            ),
            patch.object(allocator_module, "GraphEditor") as graph_editor_cls,
            patch.object(allocator_module, "materialize_lx_relayouts"),
            patch.object(allocator, "_set_one_allocation") as set_alloc,
        ):
            editor = graph_editor_cls.return_value
            editor.push_allocation_with_clone.return_value = clone
            allocator._push_allocation(graph, [buffer, *extra_buffers(buffer)], [])
        return SimpleNamespace(
            editor=editor,
            clone=clone,
            source=source,
            lx_view=lx_view,
            set_alloc=set_alloc,
        )

    def _push_two_inputs(self, path):
        """Push two LX-resident inputs, ``x`` and ``y``, read by ops on loop
        ``path`` (``None``: no loop), with the loop checks on. The mocked editor
        does not edit the graph, so this records the call shape only: each hoist
        decision with the program it got, every ``LoopProgram`` push built, and
        the editor."""
        from torch_spyre._inductor.scratchpad import allocator as allocator_module
        from torch_spyre._inductor.scratchpad import (
            boundary_clones as boundary_clones_module,
        )
        from torch_spyre._inductor.scratchpad.allocator import ScratchpadAllocator
        from torch_spyre._inductor.optimizer.solver.firstfit_bestfit_solver import (
            FirstFitLayoutSolver,
        )

        allocator = ScratchpadAllocator(FirstFitLayoutSolver, 2**20)
        head = _LoopOp("head", path)
        rx = _LoopOp("rx", path)
        ry = _LoopOp("ry", path)
        tail = _LoopOp("tail", path)
        graph = MagicMock()
        graph.operations = [head, rx, ry, tail]
        graph.get_output_names.return_value = []
        graph.graph_input_names = ["x", "y"]
        graph.get_buffer.side_effect = lambda name: _SentinelOp(name)
        buffers = [
            SimpleNamespace(
                name=n, address=a, lx_view=object(), in_place=(), drain=None
            )
            for n, a in (("x", 0x4000), ("y", 0x8000), ("tmp", 0xC000))
        ]
        users = {"x": [rx], "y": [ry], "tmp": [tail]}
        built = []
        seen = []
        real_program = allocator_module.LoopProgram
        real_entry = boundary_clones_module._hoisted_input_clone_entry

        def counting_program(g):
            program = real_program(g)
            built.append(program)
            return program

        def recording_entry(g, name, us, *, program, handoff_child):
            seen.append((name, program, handoff_child, len(built)))
            return real_entry(g, name, us, program=program, handoff_child=handoff_child)

        with (
            patch.dict("os.environ", {"TORCH_SPYRE_CHECK_LOOPS": "1"}),
            patch.object(allocator_module, "get_buffer_users", return_value=users),
            patch.object(allocator_module, "GraphEditor") as graph_editor_cls,
            patch.object(allocator_module, "materialize_lx_relayouts"),
            patch.object(allocator_module, "LoopProgram", counting_program),
            patch.object(
                allocator_module, "_hoisted_input_clone_entry", recording_entry
            ),
            patch.object(allocator, "_set_one_allocation"),
        ):
            editor = graph_editor_cls.return_value
            editor.push_allocation_with_clone.return_value = SimpleNamespace()
            allocator._push_allocation(graph, buffers, [])
        return seen, built, editor

    def test_push_builds_a_program_per_input_clone(self):
        """Each input clone is decided on a program built after the previous edit
        (the mocked editor does not edit the graph: this pins the call shape), and
        none is built for a buffer that is not an input."""
        seen, built, editor = self._push_two_inputs((0,))
        self.assertEqual([name for name, *_ in seen], ["x", "y"])
        # One program to see whether the graph has a loop, then one per input,
        # built just before its own clone decision.
        self.assertEqual([count for *_, count in seen], [2, 3])
        self.assertIsNot(seen[0][1], seen[1][1])
        self.assertEqual([program for _, program, _, _ in seen], built[1:])
        # No solved buffer took either input's address in place.
        self.assertEqual([child for _, _, child, _ in seen], [None, None])
        self.assertEqual(len(built), 3)
        self.assertEqual(editor.push_allocation_with_clone.call_count, 2)

    def test_push_builds_one_program_for_a_graph_with_no_loop(self):
        """Push never adds a loop, so once the first program shows the graph has
        none, no later input clone needs a program or a hoist decision."""
        seen, built, editor = self._push_two_inputs(None)
        self.assertEqual(seen, [])
        self.assertEqual(len(built), 1)
        self.assertEqual(editor.push_allocation_with_clone.call_count, 2)
        for call in editor.push_allocation_with_clone.call_args_list:
            self.assertIsNone(call.kwargs["lower_before"])

    def test_push_hoists_an_in_loop_input_clone_and_clears_membership(self):
        head = _LoopOp("head", (0,))
        consumer = _LoopOp("bmm", (0,))
        tail = _LoopOp("add", (0,))
        result = self._run_input_push(
            [_LoopOp("pre"), head, consumer, tail], [consumer]
        )
        result.editor.push_allocation_with_clone.assert_called_once_with(
            result.source,
            [consumer],
            input=True,
            lx_view=result.lx_view,
            lower_before=head,
        )
        self.assertFalse(hasattr(result.clone, "loop_member"))
        self.assertFalse(hasattr(result.clone, "_loop_carry_record"))
        result.set_alloc.assert_called_once_with(result.clone, 0x4000, result.lx_view)

    def _push_with_a_reader_at(self, reader_address):
        """Push x, read last by the loop's last op ``reader``, which declares x
        as its in-place parent and was placed at ``reader_address``."""
        head = _LoopOp("head", (0,))
        reader = _LoopOp("reader", (0,))

        def child(x):
            return [
                SimpleNamespace(
                    name="reader",
                    address=reader_address,
                    size=0x1000,
                    lx_view=None,
                    in_place=_in_place_of(x),
                    drain=None,
                )
            ]

        result = self._run_input_push(
            [_LoopOp("pre"), head, reader], [reader], extra_buffers=child
        )
        return result, head

    def test_push_passes_the_merged_child_to_the_hoist(self):
        """The solve put ``reader`` at x's address: x's clone stays per trip."""
        result, _ = self._push_with_a_reader_at(0x4000)
        self.assertIsNone(
            result.editor.push_allocation_with_clone.call_args.kwargs["lower_before"]
        )

    def test_push_hoists_when_the_edge_was_not_merged(self):
        """The edge was legal but the solve placed ``reader`` elsewhere: the
        clone runs once, before the loop."""
        result, head = self._push_with_a_reader_at(0x8000)
        self.assertIs(
            result.editor.push_allocation_with_clone.call_args.kwargs["lower_before"],
            head,
        )

    def test_push_keeps_todays_input_clone_outside_loops(self):
        consumer = _LoopOp("add")
        result = self._run_input_push([consumer], [consumer])
        result.editor.push_allocation_with_clone.assert_called_once_with(
            result.source,
            [consumer],
            input=True,
            lx_view=result.lx_view,
            lower_before=None,
        )
        # No hoist, no metadata change: the clone keeps whatever it copied.
        self.assertTrue(hasattr(result.clone, "loop_member"))

    def test_no_hoist_when_the_last_reader_can_take_the_slot_in_place(self):
        """A hoisted clone's LX slot is never handed off in place.

        When x's last reader is the loop's last member, x's lifetime ends at
        that read, so the reverse-parent edge (#3212) is legal: if the solve
        merges it, that reader writes its output over x on trip 1 and trip 2
        would read the overwritten bytes.  A per-trip clone re-copies x after
        it; a hoisted one would not, so the hoist declines when the solve
        merged the edge (``handoff_child``), and is allowed when it did not.
        The MoE shape (the loop ends with the accumulator add, which does not
        read x) keeps the hoist, and there the edge is illegal, so no solve can
        merge it.  Real lifetime, handoff and edge helpers.
        """
        from collections import namedtuple

        from torch_spyre._inductor import loop_queries as loop_queries_module
        from torch_spyre._inductor.loop_queries import LoopProgram
        from torch_spyre._inductor.scratchpad import utils as utils_module
        from torch_spyre._inductor.scratchpad.allocator import (
            ScratchpadAllocator,
            _handoff_child_start,
            _handoff_parent_end,
        )
        from torch_spyre._inductor.scratchpad.boundary_clones import (
            _hoisted_input_clone_entry,
        )

        dep = namedtuple("dep", ["name"])

        def ns(*names):  # dep sets, unioned by the program's read_writes
            return {dep(n) for n in names}

        layout = object()
        for shape, tail_reads_x in (
            ("x read by the loop's last op", True),
            ("MoE F1: loop ends with the acc add", False),
        ):
            with self.subTest(shape):
                pre = _LoopOp("pre")
                head = _LoopOp("head", (0,))
                gate = _LoopOp("gate", (0,))
                tail = _LoopOp("tail", (0,))
                ops = [pre, head, gate, tail]
                rw = {
                    "pre": SimpleNamespace(reads=ns(), writes=ns("pre")),
                    "head": SimpleNamespace(reads=ns(), writes=ns("head")),
                    "gate": SimpleNamespace(reads=ns("x"), writes=ns("gate")),
                    "tail": SimpleNamespace(
                        reads=ns("x", "gate") if tail_reads_x else ns("acc", "gate"),
                        writes=ns("tail"),
                    ),
                }
                graph = SimpleNamespace(operations=ops, graph_input_names=["x"])
                with (
                    patch.object(
                        utils_module,
                        "op_read_writes",
                        side_effect=lambda op: rw[op.name],
                    ),
                    patch.object(
                        loop_queries_module,
                        "op_read_writes",
                        side_effect=lambda op: rw[op.name],
                    ),
                ):
                    program = LoopProgram(graph)
                    uses = program.uses("x")
                    live_ranges = utils_module.buffer_lifetimes(program)
                last_reader = ops[uses[-1]]
                edge = ScratchpadAllocator._inplace_edge_ok(
                    child_pointwise_inputs=["x"],
                    parent_name="x",
                    child_device_layout=layout,
                    parent_device_layout=layout,
                    child_start=_handoff_child_start(last_reader.name, live_ranges),
                    parent_end=_handoff_parent_end("x", live_ranges),
                    child_size_per_core=2048,
                    parent_size_per_core=2048,
                )
                users = [gate, tail] if tail_reads_x else [gate]
                self.assertEqual(edge, tail_reads_x)
                # Only a legal edge can be merged by a solve.
                merged_cases = (True, False) if edge else (False,)
                for merged in merged_cases:
                    entry = _hoisted_input_clone_entry(
                        graph,
                        "x",
                        users,
                        program=LoopProgram(graph),
                        handoff_child=last_reader.name if merged else None,
                    )
                    if merged:
                        self.assertEqual(live_ranges["x"][1], uses[-1] + 1)
                        self.assertIsNone(entry)
                    else:
                        self.assertIs(entry, head)
                    # Invariant: whenever the clone is hoisted, no solved child
                    # took its slot in place.
                    self.assertFalse(entry is not None and merged)
                if not tail_reads_x:
                    self.assertEqual(live_ranges["x"][1], len(ops))

    def test_reverse_parent_edge_uses_the_input_s_live_range(self):
        """The handoff ticks are the interval's first and inclusive last tick.

        Both shapes read x inside a loop over ``head``..``tail`` (slots 1..3), so
        x's range is ``(1, 4)`` and its handoff end is 3.  When ``tail`` (slot 3)
        reads x, it is x's last reader and is born at 3: the edge is legal.
        When only ``gate`` (slot 2) reads x, x's range reaches past that read,
        so ``gate``, born at 2, gets no edge.
        """
        from collections import namedtuple

        from torch_spyre._inductor import loop_queries as loop_queries_module
        from torch_spyre._inductor.loop_queries import LoopProgram
        from torch_spyre._inductor.scratchpad import utils as utils_module
        from torch_spyre._inductor.scratchpad.allocator import (
            ScratchpadAllocator,
            _handoff_child_start,
            _handoff_parent_end,
        )

        dep = namedtuple("dep", ["name"])

        def ns(*names):
            return {dep(n) for n in names}

        layout = object()
        for shape, tail_reads_x, reader, want_edge in (
            ("x read by the loop's last op", True, "tail", True),
            ("x's range reaches past its last read", False, "gate", False),
        ):
            with self.subTest(shape):
                ops = [
                    _LoopOp("pre"),
                    _LoopOp("head", (0,)),
                    _LoopOp("gate", (0,)),
                    _LoopOp("tail", (0,)),
                ]
                rw = {
                    "pre": SimpleNamespace(reads=ns(), writes=ns("pre")),
                    "head": SimpleNamespace(reads=ns(), writes=ns("head")),
                    "gate": SimpleNamespace(reads=ns("x"), writes=ns("gate")),
                    "tail": SimpleNamespace(
                        reads=ns("x", "gate") if tail_reads_x else ns("acc", "gate"),
                        writes=ns("tail"),
                    ),
                }
                graph = SimpleNamespace(operations=ops, graph_input_names=["x"])
                with (
                    patch.object(
                        utils_module,
                        "op_read_writes",
                        side_effect=lambda op: rw[op.name],
                    ),
                    patch.object(
                        loop_queries_module,
                        "op_read_writes",
                        side_effect=lambda op: rw[op.name],
                    ),
                ):
                    program = LoopProgram(graph)
                    uses = program.uses("x")
                    live_ranges = utils_module.buffer_lifetimes(program)
                self.assertEqual(ops[uses[-1]].name, reader)
                self.assertEqual(live_ranges["x"], (1, 4))
                parent_end = _handoff_parent_end("x", live_ranges)
                child_start = _handoff_child_start(reader, live_ranges)
                self.assertEqual(parent_end, 3)
                self.assertEqual(child_start, uses[-1])
                edge = ScratchpadAllocator._inplace_edge_ok(
                    child_pointwise_inputs=["x"],
                    parent_name="x",
                    child_device_layout=layout,
                    parent_device_layout=layout,
                    child_start=child_start,
                    parent_end=parent_end,
                    child_size_per_core=2048,
                    parent_size_per_core=2048,
                )
                self.assertEqual(edge, want_edge)
                # The range reaches past the last read exactly when no edge.
                self.assertEqual(live_ranges["x"][1] > uses[-1] + 1, not want_edge)

    def test_graph_editor_rejects_two_positions(self):
        """A clone is either a post-loop drain or a hoisted input clone."""
        from torch_spyre._inductor.scratchpad import graph_editor as ge

        editor = ge.GraphEditor.__new__(ge.GraphEditor)
        head = _LoopOp("head", (0,))
        with self.assertRaisesRegex(AssertionError, "exclude each other"):
            editor.push_allocation_with_clone(
                MagicMock(),
                [_LoopOp("bmm", (0,))],
                input=True,
                lx_view=object(),
                lower_anchor=head,
                lower_before=head,
            )


class _RegionOp(_LoopOp):
    """A ``_LoopOp`` that ``_is_spliced`` can read: ``spliced`` gives it the
    ``DimHint`` ``_stamp_direct_loop_info`` appends to every op of a level."""

    def __init__(self, name, path=None, *, spliced=False):
        super().__init__(name, path)
        self.dim_hints = (
            [
                DimHint(
                    dim_names=[],
                    split_count=1,
                    loop_var=Symbol("u0"),
                    is_reduction=False,
                    loop_var_range=4,
                )
            ]
            if spliced
            else []
        )

    def get_operation_name(self):
        return self.name


class TestPrescribedRegions(unittest.TestCase):
    """A ``for_each_tile`` region is the span of its outermost loop.

    Spliced ops seed the regions; each region covers its loop's whole span in the
    program, so an op of the loop body that no level stamped is held with it even
    at the body's edges.
    """

    def test_region_is_the_outermost_loop_span(self):
        from torch_spyre._inductor.loop_node import (
            LoopNode,
            OpsView,
            _set_chain,
            record_member,
        )
        from torch_spyre._inductor.scratchpad.coarse_tiling import (
            prescribed_regions,
        )

        head = _RegionOp("unstamped_head")
        a = _RegionOp("spliced_a", spliced=True)
        b = _RegionOp("spliced_b", spliced=True)
        tail = _RegionOp("unstamped_tail")
        loop = LoopNode(
            "loop", [head, a, b, tail], induction=None, trip_count=4, group_id=7
        )
        loop.facts_recorded = True
        _set_chain(loop, ())
        for op in (a, b):
            record_member(op, [((), ())])
        ops = OpsView([_RegionOp("pre"), loop, _RegionOp("post")])
        (region,) = prescribed_regions(LoopProgram(ops))
        self.assertEqual(region.loop_group_id, 7)
        self.assertEqual((region.start, region.stop), (1, 5))
        self.assertEqual(
            region.names,
            frozenset({"unstamped_head", "spliced_a", "spliced_b", "unstamped_tail"}),
        )
        self.assertEqual(region.unstamped, ("unstamped_head", "unstamped_tail"))

    def test_region_of_nested_loops_is_the_outer_span(self):
        """A seed in an inner node gives the region of its outermost node, over
        the outer body's whole span."""
        from torch_spyre._inductor.loop_node import (
            LoopNode,
            OpsView,
            _set_chain,
            record_member,
        )
        from torch_spyre._inductor.scratchpad.coarse_tiling import (
            prescribed_regions,
        )

        seed = _RegionOp("spliced_inner", spliced=True)
        inner = LoopNode("inner", [seed], induction=None, trip_count=2, group_id=0)
        before = _RegionOp("outer_before")
        after = _RegionOp("outer_after")
        outer = LoopNode(
            "outer", [before, inner, after], induction=None, trip_count=4, group_id=7
        )
        outer.facts_recorded = inner.facts_recorded = True
        _set_chain(outer, ())
        record_member(seed, [((), ()), ((), ())])
        ops = OpsView([_RegionOp("pre"), outer, _RegionOp("post")])
        regions = prescribed_regions(LoopProgram(ops))
        self.assertEqual(len(regions), 1, regions)
        (region,) = regions
        self.assertEqual(region.loop_group_id, 7)
        self.assertEqual((region.start, region.stop), (1, 4))
        self.assertEqual(
            region.names, frozenset({"outer_before", "spliced_inner", "outer_after"})
        )
        self.assertEqual(region.unstamped, ("outer_before", "outer_after"))

    def test_an_extern_outside_its_node_does_not_stretch_the_region(self):
        """A Spyre extern kernel the node build moved out of its loop keeps its
        ``loop_member`` and splice ``DimHint``, but runs once, before the loop: it
        seeds no region, and neither it nor the op between it and the node is
        held with the loop's region."""
        from torch_spyre._inductor.loop_facts import (
            counted_loop_path,
            runs_once_outside_loops,
        )
        from torch_spyre._inductor.loop_node import (
            LoopNode,
            OpsView,
            _set_chain,
            record_member,
        )
        from torch_spyre._inductor.scratchpad.coarse_tiling import (
            _is_spliced,
            prescribed_regions,
        )

        extern = _extern_op("extern", (0,))
        object.__setattr__(extern, "operation_name", "extern")
        object.__setattr__(extern.loop_member, "loop_count", [4])
        object.__setattr__(extern, "dim_hints", _RegionOp("x", spliced=True).dim_hints)
        object.__setattr__(extern, "get_operation_name", lambda: "extern")
        self.assertTrue(runs_once_outside_loops(extern))
        self.assertTrue(_is_spliced(extern))
        self.assertEqual(counted_loop_path(extern, include_extern=True), (0,))
        plain = _RegionOp("plain")
        a = _RegionOp("spliced_a", spliced=True)
        b = _RegionOp("spliced_b", spliced=True)
        loop = LoopNode("loop", [a, b], induction=None, trip_count=4, group_id=0)
        loop.facts_recorded = True
        _set_chain(loop, ())
        for op in (a, b):
            record_member(op, [((), ())])
        program = LoopProgram(OpsView([extern, plain, loop]))
        self.assertEqual(program.loops_of(extern), ())
        regions = prescribed_regions(program)
        self.assertEqual(len(regions), 1, regions)
        (region,) = regions
        self.assertEqual(region.loop_group_id, 0)
        self.assertEqual((region.start, region.stop - 1), program.span(loop))
        self.assertEqual((region.start, region.stop), (2, 4))
        self.assertEqual(region.names, frozenset({"spliced_a", "spliced_b"}))
        self.assertNotIn("extern", region.names)
        self.assertNotIn("plain", region.names)

    def test_region_of_a_pending_loop(self):
        from torch_spyre._inductor.scratchpad.coarse_tiling import (
            prescribed_regions,
        )

        ops = [
            _RegionOp("pre"),
            _RegionOp("spliced_a", (3, 0), spliced=True),
            _RegionOp("unstamped"),
            _RegionOp("spliced_b", (3,), spliced=True),
            _RegionOp("post"),
        ]
        (region,) = prescribed_regions(LoopProgram(ops))
        self.assertEqual(region.loop_group_id, 3)
        self.assertEqual((region.start, region.stop), (1, 4))
        self.assertEqual(
            region.names, frozenset({"spliced_a", "unstamped", "spliced_b"})
        )
        self.assertEqual(region.unstamped, ("unstamped",))

    def test_regions_are_in_operation_order(self):
        from torch_spyre._inductor.scratchpad.coarse_tiling import (
            prescribed_regions,
        )

        ops = [
            _RegionOp("first", (5,), spliced=True),
            _RegionOp("second", (2,), spliced=True),
        ]
        regions = prescribed_regions(LoopProgram(ops))
        self.assertEqual([r.loop_group_id for r in regions], [5, 2])
        self.assertEqual([(r.start, r.stop) for r in regions], [(0, 1), (1, 2)])

    def test_no_region_for_a_coarse_tile_loop(self):
        """A coarse-tile loop's ops are looped but carry no ``loop_var_range``."""
        from torch_spyre._inductor.loop_facts import is_looped
        from torch_spyre._inductor.scratchpad.coarse_tiling import (
            prescribed_regions,
        )

        ops = [_RegionOp("op0", (0,)), _RegionOp("op1", (0,))]
        self.assertTrue(all(is_looped(op) for op in ops))
        self.assertEqual(prescribed_regions(LoopProgram(ops)), [])


if __name__ == "__main__":
    unittest.main()
