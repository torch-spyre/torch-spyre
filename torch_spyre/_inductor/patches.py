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

import inspect
from contextlib import contextmanager
from functools import wraps
from unittest import mock

import torch
from torch._inductor import ir
from torch._inductor.dependencies import (
    MemoryDep,
    extract_read_writes,
    is_indirect,
)
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    FixedLayout,
    MutationLayoutSHOULDREMOVE,
    TensorBox,
)
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.utils import InputType
from torch._inductor.virtualized import V

from . import pass_counters
from .constants import DEVICE_NAME
from .errors import Unsupported
from .logging_utils import get_inductor_logger

logger = get_inductor_logger("patches")

_DYNAMIC_TRUE_MESSAGE = (
    "torch.compile(dynamic=True). To enable dynamism, declare the varying "
    "dimension on the tensor and compile with the default dynamic=None:\n"
    '    x = x.to("spyre", dynamic={0: dict(min=32, max=576, granularity=32)})\n'
    "    compiled = torch.compile(model, dynamic=None)"
)


def _refuse_dynamic_true() -> None:
    """Refuse a Spyre compile requested with ``torch.compile(dynamic=True)``.

    ``dynamic=True`` makes every dimension of every input symbolic, with no
    declared range. Spyre resolves such a symbol to the size of the call being
    compiled, so the result is a fixed-size binary and a recompile for every new
    shape: it never provides dynamism, only the appearance of it.

    ``torch.compile(dynamic=True)`` is the only thing that clears
    ``assume_static_by_default`` for the compile. The default ``dynamic=None``
    keeps it set, and a dimension marked per tensor (``mark_dynamic``, or
    ``.to("spyre", dynamic=...)``) never touches it, so neither is refused.
    """
    if not torch._dynamo.config.assume_static_by_default:
        raise Unsupported(_DYNAMIC_TRUE_MESSAGE)


@contextmanager
def spyre_data_types():
    """Keep elementwise computation at the input width for the whole compile.

    Upstream ``_computation_dtype_map`` sends fp16 / bf16 / complex32 to a wider
    computation dtype, so aten refs upcast to fp32 before computing.  Spyre
    lowers these widths natively and does not want that implicit upcast, so the
    map is replaced with identity entries for the duration of the compile:
    inside this CM ``get_computation_dtype(torch.float16)`` is fp16, not fp32.

    Action at a distance worth knowing before you touch this: a decomposition
    that genuinely needs a wider evaluation width can no longer get it from
    ``elementwise_dtypes(...)[0]`` here, and must spell it with an explicit
    ``.to(...)``.  ``_taylor_dtypes`` in ``decompositions.py`` (cos / sin) does
    exactly that and documents why -- its Cody-Waite range reduction resolves
    the argument against pi and loses ~0.75 absolute at a 10-bit mantissa.
    """
    saved = torch._prims_common._computation_dtype_map
    torch._prims_common._computation_dtype_map = {
        torch.bfloat16: torch.bfloat16,
        torch.float16: torch.float16,
        torch.complex32: torch.complex32,
    }
    try:
        yield
    finally:
        torch._prims_common._computation_dtype_map = saved


# Gather fusion. Spyre realizes every op right after it is lowered
# (``has_large_inner_fn`` is True), except a gather, and a producer whose only user
# is a gather, which stay inlineable so Inductor splices their ``inner_fn`` into the
# consumer. Before each node is lowered, ``_run_node`` realizes any inlineable input
# that would give the node a second indirect access. Gathers are recognized from the
# lowered IR (indirect reads) and from the shape of the call, never from op names.


def _inputs(node) -> list:
    """Input nodes of ``node``, once per use (``g * g`` lists ``g`` twice)."""
    found: list = []
    torch.fx.node.map_arg((node.args, node.kwargs), found.append)
    return found


# Dtype casts. A gather fused into a cast gives wrong values (``x[i].float()`` is off
# by about 1), so the gather is realized first. The ops are fx-level names because
# the spyre cast lowering is registered by target.
_DTYPE_CAST_TARGETS = frozenset(
    {"prims.convert_element_type.default", "aten._to_copy.default"}
)


def _is_dtype_cast(node) -> bool:
    return str(node.target) in _DTYPE_CAST_TARGETS


def _is_elementwise_or_reduction(node) -> bool:
    """Whether ``node`` is a pointwise or reduction op, which has no indirect access
    of its own and so can inline one gather."""
    tags = node.target.tags if isinstance(node.target, torch._ops.OpOverload) else ()
    return torch.Tag.pointwise in tags or torch.Tag.reduction in tags


# Matmul-family targets, by name: the spyre ops are registered after this module
# loads. They lower to a two-input reduction and may inline one gather into their
# left operand (see ``_run_node``).
_MATMUL_TARGETS = frozenset(
    {"aten.mm.default", "aten.bmm.default", "spyre.batched_matmul.default"}
)


def _is_matmul(node) -> bool:
    return str(node.target) in _MATMUL_TARGETS


def _unrealized_pointwise(box, through_views: bool = True):
    """The inlineable ``Pointwise`` behind ``box``, or None if it was realized."""
    while isinstance(box, (ir.TensorBox, ir.BaseView)):
        if isinstance(box, ir.BaseView) and not through_views:
            return None
        box = box.data
    if isinstance(box, ir.StorageBox) and isinstance(box.data, ir.Pointwise):
        return box.data
    return None


def _indirect_reads(pw: ir.Pointwise):
    """Reads of ``pw`` (inlined producers included) and its loop variables."""
    with mock.patch.object(ir.FlexibleLayout, "allow_indexing", True):
        rw = extract_read_writes(pw.make_loader(), pw.get_size())
    return [d for d in rw.reads if isinstance(d, MemoryDep)], rw.range_vars


def _indirect_symbols(pw: ir.Pointwise) -> int:
    """Number of distinct indirect indices ``pw`` reads through."""
    reads, _ = _indirect_reads(pw)
    return len(
        {
            sym
            for dep in reads
            for sym in dep.index.free_symbols
            if is_indirect(sym.name)
        }
    )


def _inlined_indirect_loads(box) -> int:
    """Indirect accesses a consumer of ``box`` would inline (0 once realized)."""
    pw = _unrealized_pointwise(box)
    return 0 if pw is None else _indirect_symbols(pw)


def _reads_indirectly(box) -> bool:
    """Whether ``box`` is a pointwise op that performs an indirect access, whether
    or not it was realized."""
    while isinstance(box, (ir.TensorBox, ir.BaseView)):
        box = box.data
    data = box.data if isinstance(box, ir.StorageBox) else None
    if isinstance(data, ir.ComputedBuffer):
        data = data.data
    return isinstance(data, ir.Pointwise) and _indirect_symbols(data) > 0


def _adds_indirect_load(lowering: GraphLowering, pw: ir.Pointwise, node) -> bool:
    """Whether ``pw``, just built for ``node``, performs an indirect access beyond
    those inlined from its inputs, i.e. whether ``node`` is itself a gather."""
    inherited = sum(_inlined_indirect_loads(lowering.env.get(a)) for a in _inputs(node))
    return _indirect_symbols(pw) > inherited


def _reduces_index_dims(reduction, box) -> bool:
    """Whether ``reduction`` reduces an axis of the gather ``box`` that comes from
    its index tensor: a loop variable that the non-indirect reads (the index
    tensors) are indexed by. True whenever that cannot be told."""
    pw = _unrealized_pointwise(box, through_views=False)
    dims = reduction.args[1] if len(reduction.args) > 1 else None
    if isinstance(dims, int):
        dims = [dims]
    if pw is None or not isinstance(dims, (list, tuple)) or not dims:
        return True  # a full reduction touches every axis
    reads, loop_vars = _indirect_reads(pw)
    if not loop_vars:
        return True
    index_vars = {
        sym for dep in reads if not dep.is_indirect() for sym in dep.index.free_symbols
    }
    return any(loop_vars[d % len(loop_vars)] in index_vars for d in dims)


def keep_gather_inlined(box) -> None:
    """Realize ``box`` unless it is an unrealized gather, which a matmul consumer
    may inline (``_run_node`` realizes it again if the matmul's budget is spent)."""
    pw = _unrealized_pointwise(box)
    if pw is None or _indirect_symbols(pw) == 0:
        box.realize()


def _is_integer(dtype: torch.dtype) -> bool:
    return not (dtype.is_floating_point or dtype.is_complex or dtype == torch.bool)


def _feeds_a_gather(node) -> bool:
    """Whether ``node``'s only use looks like a gather reading it as the value tensor.

    Such a use is not elementwise or a reduction, takes ``node`` as its first
    argument, once, does not mutate, and every other tensor it takes is an integer
    index. (Views, casts and matmuls have no integer tensor input; a scatter either
    mutates or takes a float values tensor.) ``_run_node`` checks the guess against
    the lowered IR.
    """
    if len(node.users) != 1:
        return False
    (user,) = node.users
    if (
        not isinstance(user.target, torch._ops.OpOverload)
        or user.target._schema.is_mutable
    ):
        return False
    if _is_elementwise_or_reduction(user) or not user.args or user.args[0] is not node:
        return False
    inputs = _inputs(user)
    if inputs.count(node) != 1:
        return False
    others = [
        a.meta["val"]
        for a in inputs
        if a is not node and isinstance(a.meta.get("val"), torch.Tensor)
    ]
    return bool(others) and all(_is_integer(t.dtype) for t in others)


@contextmanager
def _gather_fusion_patches():
    """Let a gather fuse into its consumer, with one indirect access per op."""
    old_run_node = GraphLowering.run_node

    def _has_large_inner_fn(self, threshold=None):
        node = V.get_current_node()
        keep = (
            isinstance(self, ir.Pointwise)
            and node is not None
            and (_adds_indirect_load(V.graph, self, node) or _feeds_a_gather(node))
        )
        return not keep

    def _run_node(self, n):
        # An elementwise op or reduction may inline one indirect access. Any other
        # op (a gather, a scatter, a matmul, ...) may inline none.
        budget = (
            0
            if _is_dtype_cast(n)
            else int(_is_elementwise_or_reduction(n) or _is_matmul(n))
        )
        is_reduction = (
            isinstance(n.target, torch._ops.OpOverload)
            and torch.Tag.reduction in n.target.tags
        )
        takes_producer = False
        for inp in _inputs(n):
            box = self.env.get(inp)
            loads = _inlined_indirect_loads(box)
            takes_producer |= _feeds_a_gather(inp) and (
                _unrealized_pointwise(box) is not None
            )
            if not loads:
                continue
            # The backend cannot chunk an axis that is both paged (indexed) and
            # reduced: deeptools finds no valid chunk parameter.
            if (is_reduction and _reduces_index_dims(n, box)) or loads > budget:
                box.realize()
            else:
                budget -= loads
        result = old_run_node(self, n)
        if takes_producer and not _reads_indirectly(result):
            raise Unsupported(
                f"{n.target} was given an inlined producer but is not a gather"
            )
        return result

    with (
        mock.patch.object(ir.Loops, "has_large_inner_fn", _has_large_inner_fn),
        mock.patch.object(GraphLowering, "run_node", _run_node),
    ):
        yield


@contextmanager
def _preserve_spyre_input_storage_offsets():
    """Attach graph-input offsets before lowering creates dependent views.

    Upstream ``GraphLowering.placeholder`` records ``storage_offset`` beside
    the graph input, but initializes the input's ``FixedLayout`` with offset
    zero.  Spyre repairs that layout during pre-scheduling layout propagation;
    by then, however, a view lowered from the input has already copied the
    zero offset into its own ``FixedLayout``.  Put the recorded offset on the
    input immediately so every subsequently constructed view inherits it.
    """
    old_placeholder = GraphLowering.placeholder

    # Always returns upstream's result by design: the work is the in-place layout
    # fix below, and the caller must get exactly what placeholder() returned.
    def _spyre_placeholder(self: GraphLowering, target, args, kwargs):  # NOSONAR
        result = old_placeholder(self, target, args, kwargs)
        if not isinstance(result, TensorBox):
            return result

        input_buffer = result.data.data
        layout = input_buffer.layout
        if not isinstance(layout, FixedLayout) or layout.device.type != DEVICE_NAME:
            return result

        name = self.graph_input_names[-1]
        input_buffer.layout = FixedLayout(
            layout.device,
            layout.dtype,
            layout.size,
            layout.stride,
            self.graph_input_storage_offsets[name],
        )
        return result

    GraphLowering.placeholder = _spyre_placeholder  # type: ignore[method-assign]
    try:
        yield
    finally:
        GraphLowering.placeholder = old_placeholder  # type: ignore[method-assign]


@contextmanager
def _unique_operation_names():
    """Name every operation as ``register_operation_after_graph_edit`` does.

    Upstream ``GraphLowering.register_operation`` names an op
    ``op{len(graph.operations)}``.  Pre-scheduling passes that lower new nodes
    (``insert_restickify``, ``insert_bmm_padding``, ``coarse_tile``) register
    them after earlier passes have shortened the list, so the name can already
    belong to a live op and ``name_to_op`` is overwritten.  Anything that then
    looks the op up by name gets the newcomer.  While lowering only appends, the
    first free name is the upstream one.

    Additionally, ``dedup_and_promote_constants`` pops merged constants from
    ``name_to_op`` entirely, freeing their name slots.  Checking ``name_to_op``
    alone would allow those freed names to be reissued.  This wrapper stamps
    ``_spyre_issued_op_names`` on the graph at first registration; that set
    accumulates every name ever handed out and is never pruned by graph passes.
    """
    from torch_spyre._inductor.pass_utils import register_operation_after_graph_edit

    old_register_operation = GraphLowering.register_operation

    def _register(graph, op):
        if not hasattr(graph, "_spyre_issued_op_names"):
            graph._spyre_issued_op_names = set(graph.name_to_op.keys())
        return register_operation_after_graph_edit(graph, op)

    GraphLowering.register_operation = _register  # type: ignore[method-assign]
    try:
        yield
    finally:
        GraphLowering.register_operation = old_register_operation  # type: ignore[method-assign]


# The upstream report for the gap _resolve_scan_shapes_by_expression patches,
# and the signature the patch was written against.
RESOLVE_SHAPE_ISSUE = "https://github.com/pytorch/pytorch/issues/203212"
RESOLVE_SHAPE_PARAMS = ("shape", "bound_symbols")


@contextmanager
def _resolve_scan_shapes_by_expression():
    """Let upstream rebuild a scan output shape whose extent is an expression.

    ``decompose_scan_to_while_loop`` rebuilds the scan output's shape through
    ``resolve_shape_to_proxy``, against an env keyed ``{arg.node.expr: arg}``
    over the scan's SymInt args plus the scan length. ``sympy_interp`` only
    consults that env for a bare ``sympy.Symbol`` leaf, so an expression key
    such as ``FloorDiv(s97, 64)`` sits in the dict unread: it recurses into
    ``s97`` and raises ``KeyError(s97)``.

    That fires exactly when the body is fully static and only the trip count is
    derived from a dynamic dim, which is the shape a symbolic loop bound has.
    The proxy for the whole expression is already in the dict as the scan
    length, so matching the expression before upstream's symbol walk covers
    every for_each_tile loop: it moves the tiled dim to 0, trims to whole tiles
    and scans along dim 0, whichever operand dim it tiles. A size that contains
    the bare base symbol, such as the extent ``s//(s//64)`` of a ``scan`` called
    directly along dim 1 on an untrimmed unflatten, still goes to upstream and
    raises: the base symbol is never bound, the root cause the upstream issue
    tracks.

    An upstream gap, not a Spyre one, tracked as RESOLVE_SHAPE_ISSUE. Remove it
    once that is fixed. Everything else takes the original path, one element at
    a time so upstream keeps its own type checking and error messages.

    The module attribute is the only hook, so the wrapper is in place for the
    whole Spyre compile and main's map decomposition reaches it too. It answers
    differently from upstream only where upstream would raise ``KeyError``.
    Wherever upstream resolves a size, the result is the same value.

    The wrapper is installed only over the signature it was written against.
    A PyTorch upgrade that changes or removes the function leaves upstream in
    place and warns, rather than wrapping something it no longer matches.
    """
    from torch._inductor.fx_passes import post_grad as _post_grad

    original = getattr(_post_grad, "resolve_shape_to_proxy", None)
    if original is None:
        logger.warning(
            "post_grad.resolve_shape_to_proxy is absent, so its expression-key "
            "gap (%s) is not patched. Upstream may have fixed it or moved it. "
            "A symbolic trip count may fail in the scan decomposition with "
            "KeyError until this patch is updated or removed",
            RESOLVE_SHAPE_ISSUE,
        )
        yield
        return
    try:
        params = tuple(inspect.signature(original).parameters)
    except (TypeError, ValueError):
        params = None
    if params != RESOLVE_SHAPE_PARAMS:
        logger.warning(
            "post_grad.resolve_shape_to_proxy has parameters %s, the patch for "
            "its expression-key gap (%s) was written for %s, so it is not "
            "installed. A symbolic trip count may fail in the scan "
            "decomposition with KeyError until this patch is updated or removed",
            params,
            RESOLVE_SHAPE_ISSUE,
            RESOLVE_SHAPE_PARAMS,
        )
        yield
        return

    @wraps(original)
    def resolve_shape_to_proxy(shape, bound_symbols):
        resolved = []
        for size in shape:
            expr = getattr(getattr(size, "node", None), "expr", None)
            # A dict lookup on sympy structural equality, the same equality
            # upstream's own env keys use. An equal value built another way
            # (FloorDiv(s97, 64) against a simplified form) misses and goes to
            # upstream, which raises KeyError exactly as it would unpatched.
            if expr is not None and expr in bound_symbols:
                resolved.append(bound_symbols[expr])
            else:
                resolved.append(original([size], bound_symbols)[0])
        return resolved

    _post_grad.resolve_shape_to_proxy = resolve_shape_to_proxy
    try:
        yield
    finally:
        _post_grad.resolve_shape_to_proxy = original


def _contiguous_stride_first(sizes, strides, false_if_dde=False):
    """torch's check_contiguous_sizes_strides, but compares the stride before
    asking size == 1, so a correct stride installs no Ne(size, 1) guard (#6018).
    Remove if upstream does the same (pytorch/pytorch#203781).
    tests/inductor/test_contiguity_patch.py checks it against upstream."""
    from torch.fx.experimental.symbolic_shapes import (
        guard_or_false,
        guard_or_true,
        is_nested_int,
        statically_known_true,
    )

    maybe_false = guard_or_false if false_if_dde else bool
    maybe_true = guard_or_true if false_if_dde else bool
    expected, expected_max = 1, 1
    for x, y in reversed(tuple(zip(sizes, strides))):
        if statically_known_true(y == expected) or statically_known_true(
            y == expected_max
        ):
            pass  # stride as expected: keep checking
        elif maybe_false(x == 1):
            continue
        elif maybe_true(y != expected) and maybe_true(y != expected_max):
            return False
        expected_max *= x if is_nested_int(x) else torch.sym_max(x, 1)
        expected *= x
    return True


@contextmanager
def _contiguity_stride_first():
    # Replaces the module attribute, so it reaches only callers that look it up
    # at call time: the callers inside torch._prims_common do. A caller that
    # imported the name earlier keeps upstream's version, and torch's C++
    # contiguity path never calls it.
    import torch._prims_common as prims_common

    original = prims_common.check_contiguous_sizes_strides
    prims_common.check_contiguous_sizes_strides = _contiguous_stride_first
    try:
        yield
    finally:
        prims_common.check_contiguous_sizes_strides = original


@contextmanager
def enable_spyre_context(
    example_inputs: list[InputType],
    declared_dims: "dict[str, tuple[int, int, int]] | None" = None,
):
    """
    Context manager that sets up the complete Spyre compilation environment.

    ``declared_dims`` maps the ShapeEnv symbol name of every graph input
    dimension declared with ``tensor.to("spyre", dynamic=...)`` to its
    ``(min, max, granularity)``. It is made the compile's declared set for the
    whole block (``pass_utils.declared_dims``), so ``concretize_expr`` builds a
    declared dimension's geometry at its declared maximum from the first
    lowering call on.

    This CM configures PyTorch Inductor to compile graphs for the Spyre device by:
      - Enabling Spyre-specific data type handling
      - Activating Spyre lowerings
      - Configuring Inductor settings optimized for Spyre
      - Setting up custom pre/post compilation passes
      - Disabling incompatible optimizations (e.g., reduction splitting, permute fusion)

    Spyre-specific decompositions are *not* installed by this CM. They are
    threaded into Inductor via ``get_decomp_fn`` (see ``_spyre_inner_compile``,
    which re-binds it to ``get_spyre_decomp_table`` in
    ``torch_spyre._inductor``), which keeps the FX graph cache key picklable
    and avoids mutating PyTorch's global decomposition registry.

    Args:
        example_inputs: List of example inputs to the graph being compiled. Used to
            set real inputs in the virtualized context for shape inference and
            optimization decisions.
    """
    _refuse_dynamic_true()

    from torch_spyre._inductor.lowering import enable_spyre_lowerings  # your CM

    # Ensure decorators run (custom ops/lowerings modules)
    import torch_spyre._inductor.customops  # noqa: F401
    import torch_spyre._inductor.lowering  # noqa: F401
    from torch_spyre._inductor.choices import SpyreHeuristics
    from torch_spyre._inductor.passes import (
        CustomPreGradPasses,
        CustomPrePasses,
        CustomPostPasses,
        CustomPreFusionPasses,
        CustomPostFusionPasses,
        CustomPreSchedulingPasses,
    )
    from torch_spyre._inductor import timing_recorder
    from torch_spyre._inductor.loop_scheduler import (
        loop_scheduler_patches_for_compile,
    )
    from torch_spyre._inductor.propagate_hints import recover_spyre_hints

    # *) Inductor config tweaks (saved/restored)
    new_config = {
        "split_reductions": False,
        "benchmark_harness": False,
        "pre_grad_custom_pass": CustomPreGradPasses(),
        "post_grad_custom_pre_pass": CustomPrePasses(),
        "post_grad_custom_post_pass": CustomPostPasses(),
        "_pre_fusion_custom_pass": CustomPreFusionPasses(),
        "_post_fusion_custom_pass": CustomPostFusionPasses(),
        # Adding this configuration in so as to avoid the optimization of turning small matmuls into non-matmuls
        # found here: https://github.com/pytorch/pytorch/blob/main/torch/_inductor/ir.py#L1580
        "unroll_reductions_threshold": 1,
        # Disable fusing of mm + permute/transpose for now.
        "permute_fusion": False,
        "allow_buffer_reuse": False,  # For now, as buffer reuse does not consider stride_map.
        "reorder_for_locality": False,  # Prevents unhinted ops from being moved into hinted regions.
        # Spyre has no device-side RNG: replace_random would rewrite aten RNG ops
        # into prims.inductor_random, whose index_expr lowering Spyre cannot codegen.
        "fallback_random": True,
        # Spyre never fuses (SpyreHeuristics.can_fuse is False), and the reindex
        # analysis asserts on a for_each_tile loop node (#6496).
        "loop_reindexing_after_fusion": False,
    }

    from torch._inductor.fx_passes import joint_graph

    origin_pass = list(joint_graph.pass_patterns)
    # disable mul_softmax_pattern and div_softmax_pattern for now
    joint_graph.pass_patterns.pop()

    old_update_scheduler = GraphLowering._update_scheduler

    _pre_scheduling_pass = CustomPreSchedulingPasses()

    def _spyre_update_scheduler(self: GraphLowering) -> None:
        # Nested compiler contexts may wrap this hook more than once. The
        # graph-mutating pre-scheduling pipeline runs once per GraphLowering.
        if not getattr(self, "_spyre_pre_scheduling_complete", False):
            # recover_spyre_hints runs here (after all post-grad FX passes including
            # decompose_auto_functionalized) rather than in CustomPostPasses.
            # decompose_auto_functionalized replaces auto_functionalized_v2 nodes
            # via make_fx retracing, which creates new FX nodes whose meta["custom"]
            # only contains hints from the innermost scope. Running recovery here
            # ensures the final FX graph (post-decomposition) gets the full hint set.
            gm = self.graph.owning_module
            if gm is not None and "__spyre_dim_hints" in gm.meta:
                recover_spyre_hints(self.graph)
            _pre_scheduling_pass(self)
            setattr(self, "_spyre_pre_scheduling_complete", True)
        # Upstream scheduler construction, which the pre-scheduling pipeline runs
        # immediately before. Timed separately so the two are not conflated.
        with timing_recorder.stage("stage:GraphLowering:update_scheduler"):
            old_update_scheduler(self)

    GraphLowering._update_scheduler = _spyre_update_scheduler  # type: ignore[method-assign]

    # coarse_tile.py's nested output-dim + reduction-dim tiling
    # (lower_loop_tiling) inserts a copy-out op
    # (_lower_reduction) that mutates a pre-loop accumulation buffer
    # (accum_full) so its updated value is visible to the NEXT outer-tile
    # iteration's copy-in. That cross-iteration read has no representation in
    # the single-pass, pre-unroll IR the scheduler's own dead_node_elimination
    # walks, so a copy-out with no other downstream reader looks dead and is
    # removed — even though it is required for correctness. Mark such ops
    # with _coarse_tile_force_live (see _lower_reduction) and force
    # SchedulerNode.has_side_effects() to report True for them, mirroring how
    # upstream itself protects effectful FallbackKernels from the same DCE
    # pass (torch/_inductor/lowering.py, effectful op handling).
    old_scheduler_node_has_side_effects = SchedulerNode.has_side_effects

    def _spyre_scheduler_node_has_side_effects(self: SchedulerNode) -> bool:
        if getattr(self.node, "_coarse_tile_force_live", False):
            return True
        # ComputedBuffers with MutationLayoutSHOULDREMOVE write into a
        # pre-existing buffer (e.g. copy_forced dst). The scheduler's own DCE
        # doesn't know about this layout convention and marks them dead when
        # no downstream op reads the output name. Keep them live.
        if isinstance(self.node, ComputedBuffer) and isinstance(
            self.node.layout, MutationLayoutSHOULDREMOVE
        ):
            return True
        return old_scheduler_node_has_side_effects(self)

    SchedulerNode.has_side_effects = _spyre_scheduler_node_has_side_effects  # type: ignore[method-assign]

    # A LoopNode reaching the scheduler becomes one LoopSchedulerNode
    # (loop_scheduler.py).  On a torch release the patch does not support,
    # entering does NOT raise: a compile with no loop must keep working on any
    # release, so only a LoopNode handed to the scheduler is refused there
    # (CustomPreSchedulingPasses refuses one earlier, naming the release).
    # On a graph with no LoopNode each patched method takes its original path.
    # Local import: pass_utils pulls in the lowering machinery, which this module
    # is imported ahead of.
    from .pass_utils import declared_dims as _declared_dims_for_compile

    with (
        # First in the header: the same ``with`` closes it however the body, or
        # the entry of a later manager, exits.
        loop_scheduler_patches_for_compile(),
        _gather_fusion_patches(),
        _declared_dims_for_compile(declared_dims),
        spyre_data_types(),
        _preserve_spyre_input_storage_offsets(),
        _unique_operation_names(),
        _resolve_scan_shapes_by_expression(),
        _contiguity_stride_first(),
        enable_spyre_lowerings(),
        # Analysis-call counters ride the timing gate: they exist to annotate
        # timing records, and a second knob would let the two disagree.
        pass_counters.counting(install=timing_recorder.is_enabled()),
        V.set_real_inputs(example_inputs),
        V.set_choices_handler(SpyreHeuristics()),
        torch._inductor.config.patch(new_config),
    ):
        try:
            yield
        finally:
            joint_graph.pass_patterns[:] = origin_pass
            GraphLowering._update_scheduler = old_update_scheduler  # type: ignore[method-assign]
            SchedulerNode.has_side_effects = old_scheduler_node_has_side_effects  # type: ignore[method-assign]


OBSERVER_HOOKS_KEY = "__spyre_hooks_meta"


def patch_inductor_fusions():
    import torch._inductor.fx_passes.post_grad

    # disable addmm fusion. The fusion will be undone by the decomposition that is
    # registered in torch-spyre, but the hints are lost in the process
    addmm_fusion_found = False
    for entries in torch._inductor.fx_passes.post_grad.pass_patterns[
        2
    ].patterns.values():
        for entry in entries:
            if (
                entry.extra_check
                == torch._inductor.fx_passes.post_grad.is_valid_addmm_fusion
            ):
                entry.extra_check = lambda x: False
                addmm_fusion_found = True

    assert addmm_fusion_found, (
        "Couldn't find addmm fusion. This patch needs to be reviewed."
    )

    # Install observer patch
    from torch.fx.passes.graph_transform_observer import GraphTransformObserver

    _original = GraphTransformObserver.apply_graph_pass

    @wraps(GraphTransformObserver.apply_graph_pass)
    def apply_graph_pass(self, pass_fn):
        meta = self.gm.meta.get(OBSERVER_HOOKS_KEY, {})
        self.gm.meta[OBSERVER_HOOKS_KEY] = meta
        meta["pass"] = self.passname
        meta["subsystem"] = self.subsystem
        try:
            return _original(self, pass_fn)
        finally:
            meta.pop("pass", None)
            meta.pop("subsystem", None)

    GraphTransformObserver.apply_graph_pass = apply_graph_pass
