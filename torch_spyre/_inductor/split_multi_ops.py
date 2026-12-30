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

import collections
import dataclasses
import sympy
import torch
import torch.fx as fx
from torch._inductor.ir import (
    ComputedBuffer,
    FixedLayout,
    FlexibleLayout,
    MutationLayoutSHOULDREMOVE,
    Pointwise,
    Reduction,
    Scan,
)
from torch._inductor.graph import GraphLowering
from torch.fx.traceback import NodeSource, NodeSourceAction
from torch._inductor.ops_handler import WrapperHandler
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.symbol import SymT, symbol_is_type
from .logging_utils import get_inductor_logger
from .read_copy_elision import ReadCopyElisionRecord
from .loop_node import flat_view, move_before
from .op_spec import scalar_fill_key
from .errors import Unsupported
from .pass_utils import (
    replace_computed_buffer_body,
    origin_in_graph,
    patch_env,
    find_fx_node,
    inner_fn_fields,
)
from .provenance import decompose_provenance
from torch_spyre.constants import DEVICE_NAME

logger = get_inductor_logger("split_multi_ops")

# Operations that don't perform computation but manage data flow
# A same-width to_dtype_bitcast changes only the dtype a value is read as, not
# its bits, so it is no compute op of its own; see _TracingHandler.to_dtype_bitcast.
_STRUCTURAL_OPS = frozenset({"load", "store", "get_index", "to_dtype_bitcast"})

# Operations that involve dtype conversion
_DTYPE_OPS = frozenset({"to_dtype", "convert_element_type"})

# Operations whose scalar constant parameters must be passed as compile-time constants
# via op_info["constants"] (not as 1-d tensor buffers) in SDSC codegen.
# When the final op is one of these, intermediate constant ops must NOT be materialized
# as SpyreConstantFallback buffers — they must remain as V.ops.constant() scalars so
# SpyreOpFuncs.clamp / layernormscale / rotlxori16 / shift_left / shift_right /
# softplus can read them out of the RValue tree.
_OPS_WITH_CONSTANT_ARGS = frozenset(
    {"clamp", "layernormscale", "rotlxori16", "shift_left", "shift_right", "softplus"}
)

# Mapping of operation names to their FX graph targets when there is no 1-1 mapping.
_OP_TARGET_TABLE = {
    "to_dtype": torch.ops.prims.convert_element_type.default,
    "convert_element_type": torch.ops.prims.convert_element_type.default,
}


def _constant_key(fill_value, dtype) -> tuple:
    """Key of a materialized constant in a constant_map.

    ``scalar_fill_key`` keys NaN by a string (NaN is not equal to itself, so a
    NaN fill value would never find its own entry) and keeps ``-0.0`` apart
    from ``0.0`` (they compare and hash equal).
    """
    return (scalar_fill_key(fill_value), dtype)


class _SplitOpsHandler(WrapperHandler):
    """Redirect materialized constants to their buffers.

    After split_multi_ops materializes intermediates, this handler intercepts
    constant() calls to reroute them. Index expressions are never touched — the original
    inner_fn's index computations are preserved exactly, avoiding stale-index bugs.
    """

    def __init__(
        self,
        inner,
        constant_map: dict[tuple, str] | None = None,
    ):
        super().__init__(inner)
        self._constant_map = constant_map or {}

    def constant(self, fill_value, dtype):
        key = _constant_key(fill_value, dtype)
        if key in self._constant_map:
            # Load from the materialized constant buffer at index 0 (0-dim tensor)
            return super().load(self._constant_map[key], sympy.Integer(0))
        return super().constant(fill_value, dtype)


class _IntermediateOpHandler(WrapperHandler):
    """Replace materialized compute ops with buffer loads.

    When a compute op like to_dtype is materialized into a buffer, this handler intercepts
    the original op call and returns a load from that buffer instead. Tracks _last_index
    across loads so the returned load uses the correct (current) iteration index.

    For multiple ops of the same name, op_queues uses deques to consume materialized
    buffers in trace order (deterministic replay of original inner_fn).

    It also redirects the body's loads that nothing uses after the split. A
    load is redirected by its position among the body's loads, not by its
    buffer name: a body can load one buffer more than once, and only some of
    those loads may be redirected. A replay makes the body's loads in the order
    the trace recorded them. The expected name is checked, so a body that makes
    other loads (a saved direct-read form) is left as it is.
    """

    def __init__(
        self,
        inner,
        op_queues: dict[str, collections.deque],
        load_redirects: dict[int, tuple[str, str]] | None = None,
    ):
        super().__init__(inner)
        self._op_queues = op_queues
        self._load_redirects = load_redirects or {}
        self._loads_seen = 0
        self._last_index = sympy.Integer(0)

    def load(self, name, index):
        self._last_index = index
        redirect = self._load_redirects.get(self._loads_seen)
        self._loads_seen += 1
        if redirect is not None and redirect[0] == name:
            name = redirect[1]
        return super().load(name, index)

    def _default(self, name, args, kwargs):
        queue = self._op_queues.get(name)
        if queue:
            buf_name = queue.popleft()
            return super().load(buf_name, self._last_index)
        return super()._default(name, args, kwargs)


class _Val:
    __slots__ = ("handler", "vid")

    def __init__(self, handler, vid):
        self.handler, self.vid = handler, vid


class _TracingHandler:
    """Context manager that traces operations into a list of operation records.

    This handler intercepts all V.ops calls during tracing and records them
    as tuples of (op_name, vid, input_vids, kwargs). It's used to analyze
    the structure of fused operations before splitting them.

    Attributes:
        ops: List of traced operations as (op_name, vid, input_vids, kwargs)
        _next_vid: Counter for generating unique value IDs
    """

    def __init__(self, prev_handler):
        self._prev = prev_handler
        self.ops = []
        self._next_vid = 0

    def __enter__(self):
        """Install this handler as the active V.ops handler."""
        self._saved = V.ops
        V.set_ops_handler(self)
        return self

    def __exit__(self, *args):
        """Restore the previous V.ops handler."""
        V.set_ops_handler(self._saved)

    def __getattr__(self, name):
        """Dynamically create recording functions for any operation name.

        Args:
            name: Operation name to record

        Returns:
            A function that records the operation and returns a _Val
        """
        if name.startswith("_"):
            raise AttributeError(name)

        def _record(*args, **kwargs):
            # Separate _Val arguments from other arguments
            vids = []
            extra = []
            for a in args:
                if isinstance(a, _Val):
                    vids.append(a.vid)
                elif isinstance(a, (bool, int, float)):
                    # Special case: Wrap literals as constants
                    vids.append(self._wrap_literal(a).vid)
                else:
                    extra.append(a)
            # Store non _Val args with _p prefix to avoid name conflicts
            merged = dict(kwargs)
            for i, v in enumerate(extra):
                merged[f"_p{i}"] = v
            vid = self._alloc_vid()
            self.ops.append((name, vid, tuple(vids), merged))
            return _Val(self, vid)

        return _record

    def to_dtype_bitcast(self, x, dtype, src_dtype):
        """Record a bitcast: the same bits read as ``dtype``, not a compute op.

        A split child that reads it gets an ``aten.view.dtype`` node of its source
        (_make_intermediate_bufs); the final op keeps it in its own inner_fn.
        """
        vid = self._alloc_vid()
        self.ops.append(("to_dtype_bitcast", vid, (x.vid,), {"dtype": dtype}))
        return _Val(self, vid)

    def load(self, name, index):
        """Record a load operation from a named buffer.

        Args:
            name: Buffer name to load from
            index: Index expression for the load

        Returns:
            _Val representing the loaded value
        """
        vid = self._alloc_vid()
        self.ops.append(("load", vid, (), {"_name": name, "_index": index}))
        return _Val(self, vid)

    def store(self, name, index, value, mode=None):
        """Record a store operation to a named buffer.

        Args:
            name: Buffer name to store to
            index: Index expression for the store
            value: _Val to store
            mode: Optional store mode (e.g., 'atomic_add')

        Returns:
            _Val representing the store operation
        """
        vid = self._alloc_vid()
        self.ops.append(
            (
                "store",
                vid,
                (value.vid,),
                {"_name": name, "_index": index, "_mode": mode},
            )
        )
        return _Val(self, vid)

    def constant(self, fill_value, dtype):
        """Record a constant value creation."""
        vid = self._alloc_vid()
        self.ops.append(
            ("constant", vid, (), {"fill_value": fill_value, "dtype": dtype})
        )
        return _Val(self, vid)

    def _alloc_vid(self):
        """Allocate a new unique value ID."""
        v = self._next_vid
        self._next_vid += 1
        return v

    def _wrap_literal(self, value):
        """Wrap a Python literal as a constant operation."""
        dtype = (
            torch.bool
            if isinstance(value, bool)
            else (torch.int64 if isinstance(value, int) else torch.float32)
        )
        return self.constant(value, dtype)


def _is_invalid_compute_op(op, allow_flexible=False) -> bool:
    if not isinstance(op, ComputedBuffer):
        return True
    if not isinstance(op.data, (Pointwise, Scan, Reduction)):
        return True
    # An intermediate this pass lowered has not had its layout frozen yet.
    layouts: tuple[type, ...] = (FixedLayout, MutationLayoutSHOULDREMOVE)
    if allow_flexible:
        layouts += (FlexibleLayout,)
    if not isinstance(op.layout, layouts):
        return True

    return False


# In case of reduction op with single to_dtype e.g. torch.sum(t, dtype=dst_dtype)
def _is_reduction_with_to_dtype(op, compute_ops) -> bool:
    is_reduction = isinstance(op.data, Reduction)
    has_type_conversion = any(record[0] in _DTYPE_OPS for record in compute_ops)
    return is_reduction and has_type_conversion


def _skip_splitting(op, compute_ops) -> bool:
    if _is_reduction_with_to_dtype(op, compute_ops):
        return False

    if len(compute_ops) > 1:
        return False

    return True


def _infer_output_dtype(input_dtypes, kwargs, fallback):
    if "dtype" in kwargs:
        return kwargs["dtype"]
    if not input_dtypes:
        return fallback
    result = input_dtypes[0]
    for dt in input_dtypes[1:]:
        result = torch.result_type(
            torch.empty(0, dtype=result), torch.empty(0, dtype=dt)
        )
    return result


def _reads_a_size_symbol(expr) -> bool:
    """True if ``expr`` reads a size symbol (``s33``), a size given at each call."""
    free = getattr(sympy.sympify(expr), "free_symbols", ())
    return any(symbol_is_type(s, SymT.SIZE) for s in free)


def lone_cast_target(op):
    """``convert_element_type`` if ``op``'s body computes one cast and nothing else.

    split_multi_ops stamps each cast it splits out of a multi-op body with
    ``convert_element_type`` (``_OP_TARGET_TABLE``), but leaves a single-op body
    alone (``_skip_splitting``), so a lone cast keeps its lowering's origin. This
    names the op for that case, so that layout propagation can treat the buffer
    as the conversion it is whatever lowering built it. None otherwise.
    """
    if not isinstance(op.data, Pointwise):
        return None
    trace = _trace_inner_fn(op)
    if not trace:
        return None
    compute_ops = _get_compute_ops(trace)
    if len(compute_ops) != 1 or compute_ops[0][0] not in _DTYPE_OPS:
        return None
    return _OP_TARGET_TABLE[compute_ops[0][0]]


def _resolve_fx_target(op_name):
    if op_name in _OP_TARGET_TABLE:
        return _OP_TARGET_TABLE[op_name]
    for ns in (torch.ops.aten, torch.ops.prims, getattr(torch.ops, DEVICE_NAME, None)):
        if ns is None:
            continue
        target = getattr(ns, op_name, None)
        if target is not None:
            default = getattr(target, "default", None)
            return default or target
    return None


def _set_split_child_provenance(
    orig_node: fx.Node,
    new_node: fx.Node,
    target: torch.fx.node.Target,
) -> None:
    """Attach parent source lineage and the child's semantic op identity."""
    if "stack_trace" in orig_node.meta:
        new_node.meta["stack_trace"] = orig_node.meta["stack_trace"]

    # This lower-IR pass creates FX nodes after upstream's graph-pass observer
    # has finished, so record the exact derivation explicitly. NodeSource nests
    # the parent's prior from_node chain rather than flattening or duplicating it.
    new_node.meta["from_node"] = [
        NodeSource(
            orig_node,
            "split_multi_ops",
            NodeSourceAction.CREATE,
        )
    ]

    # The source line belongs to the parent, while the operation identity belongs
    # to this distinct decomposed child.
    new_node.meta["original_aten"] = target


def _normalize_op_args(op_name, input_fx_nodes, kwargs, out_dtype, device=None):
    """Normalize operation arguments for FX graph node creation.

    Special cases:
    1. _DTYPE_OPS: Ensure dtype is first positional arg after input
    2. Positional args stored with '_p' prefix are extracted and appended
    3. Internal kwargs (starting with '_') are filtered out

    Args:
        op_name: Name of the operation
        input_fx_nodes: List of input FX nodes
        kwargs: Operation keyword arguments (may include _p0, _p1, etc.)
        out_dtype: Default output dtype
        device: Optional device

    Returns:
        Tuple of (args, clean_kwargs, final_dtype)
    """
    pos_keys = sorted(k for k in kwargs if k.startswith("_p"))
    pos_vals = [kwargs[k] for k in pos_keys]
    clean_kw = {
        k: v
        for k, v in kwargs.items()
        if not k.startswith("_") and k not in ("dtype", "src_dtype")
    }
    args = list(input_fx_nodes)

    if op_name in _DTYPE_OPS:
        target_dtype = pos_vals[0] if pos_vals else kwargs.get("dtype", out_dtype)
        extra_pos = pos_vals[1:] if pos_vals else []
        args = [input_fx_nodes[0], target_dtype] if input_fx_nodes else [target_dtype]
        args.extend(extra_pos)
        out_dtype = target_dtype
    else:
        args.extend(pos_vals)
        if "dtype" in kwargs:
            clean_kw["dtype"] = kwargs["dtype"]
            out_dtype = kwargs["dtype"]
    return tuple(args), clean_kw, out_dtype


def _index_syms(n: int) -> tuple[sympy.Symbol, ...]:
    """The index symbols _trace_inner_fn passes to a traced inner_fn."""
    return tuple(sympy.Symbol(f"_i{k}") for k in range(n))


def _trace_inner_fn(op):
    """Trace the inner_fn of an operation to extract its structure.

    Returns None if tracing fails (e.g., unsupported ops)

    Args:
        op: ComputedBuffer operation to trace

    Returns:
        List of traced operations or None if tracing failed
    """
    ranges = op.data.ranges
    syms = _index_syms(len(ranges))
    tracer = _TracingHandler(V.ops)
    try:
        with tracer:
            if isinstance(op.data, Reduction):
                r_ranges = op.data.reduction_ranges
                r_syms = tuple(sympy.Symbol(f"_r{k}") for k in range(len(r_ranges)))
                # Reduction inner_fn expects (index, rindex)
                op.data.inner_fn(syms, r_syms)
            elif isinstance(op.data, Scan):
                # A Scan's inner_fn takes one full index; its reindex splices the
                # scan symbol in among the pointwise ones.
                s_syms = [
                    sympy.Symbol(f"_s{k}") for k in range(len(op.data.scan_ranges))
                ]
                op.data.inner_fn(op.data.reindex(syms, s_syms))
            else:
                op.data.inner_fn(syms)
    except Exception:
        return None
    return tracer.ops


def _get_compute_ops(trace):
    """Compute ops from a trace other than structural ops."""
    return [e for e in trace if e[0] not in _STRUCTURAL_OPS]


def _propagate_dtypes(trace, fallback):
    """Propagate dtypes through a trace of operations.

    Special cases:
    1. 'load' ops: Get dtype from buffer layout
    2. 'store' ops: No dtype propagation needed
    3. Other ops: Infer dtype from inputs

    Args:
        trace: List of traced operations
        fallback: Default dtype if inference fails

    Returns:
        Dictionary mapping value IDs to their dtypes
    """
    dtype_map = {}
    for op, vid, inputs, kwargs in trace:
        if op == "load":
            buf_name = kwargs["_name"]
            dtype_map[vid] = V.graph.get_buffer(buf_name).get_layout().dtype
        elif op == "store":
            pass  # a store yields no value to type
        else:
            in_dtypes = [dtype_map[v] for v in inputs if v in dtype_map]
            dtype_map[vid] = _infer_output_dtype(in_dtypes, kwargs, fallback)
    return dtype_map


def _init_vid_to_bufname(trace):
    """Extract buffer names from load operations in a trace.

    Args:
        trace: List of traced operations

    Returns:
        Dictionary mapping value IDs to buffer names
    """
    return {vid: kwargs["_name"] for op, vid, _, kwargs in trace if op == "load"}


def _make_name_stable_loader(name: str):
    """A ``make_loader()`` replacement that re-resolves ``name`` on every call.

    ``ir.Buffer.make_loader()`` (upstream) returns a closure over ``self`` --
    reading ``self.name``/``self.get_layout()`` straight off the captured
    object every time the loader runs, with no indirection through
    ``V.graph.get_buffer(name)`` in between. That is fine as long as the
    object is only ever mutated in place afterwards (as ``finalize_layouts``
    does: ``op.layout = ...``). ``ComputedBuffer`` is a frozen dataclass,
    though, so some passes (e.g. a read redirect, or inlining a tile marker)
    replace the object outright instead -- correctly repointing every
    NAME-based reference (``V.graph.name_to_buffer``, ``name_to_op``), but
    never a closure another buffer's loader already captured over the old
    object.

    Re-resolving ``name`` via ``V.graph.get_buffer`` on every call sidesteps
    this regardless of how many times the object is replaced afterwards:
    whichever object is current when the loader actually runs is the one
    used. Outside a loop body, where split_multi_ops's own intermediates are
    never replaced after creation, this is a no-op -- the name always
    resolves to the same object either way.
    """

    def make_loader():
        def loader(index):
            resolved = V.graph.get_buffer(name)
            # Bypass any instance-level override (this function's own, or a
            # future one) on the resolved object: call the unbound method so
            # a chain of re-resolved buffers can't recurse into itself.
            return type(resolved).make_loader(resolved)(index)

        return loader

    return make_loader


def _lower_fx_node(node, gl, ops, before):
    """Lower an FX node to a buffer and insert it into operations list.

    A lowering may register more than one operation: a host fallback registers
    a FallbackKernel and then the MultiOutput that reads it, and a lowering can
    realize helper buffers before its result. register_operation appends them
    all at the end of gl.operations, after the consumer being split, so all of
    them are moved to just before ``before`` in registration order to keep the list
    in topological order.

    Args:
        node: FX node to lower
        gl: GraphLowering instance
        ops: Operations list to insert into
        before: The op being split; the new ops go right before it, in the list
            that holds it (the loop body, when it is in one)

    Returns:
        The created buffer
    """
    start = len(gl.operations)
    tb = gl.run_node(node)
    gl.env[node] = tb  # run_node does not record it in the env
    # buf is the lowering's result, not every operation it registered: for a
    # host fallback it is the MultiOutput, registered after its FallbackKernel.
    # new_ops below holds all of them, so the whole group moves together.
    buf = tb.data.data
    new_ops = gl.operations[start:]
    for new_op in new_ops:
        move_before(ops, before, new_op)
    gl.name_to_buffer[buf.get_name()] = buf
    # A later intermediate built in this same call may read buf via
    # make_loader() -- see _make_name_stable_loader's own docstring.
    buf.make_loader = _make_name_stable_loader(buf.get_name())
    return buf


def _make_intermediate_bufs(
    intermediate_ops,
    vid_to_dtype,
    vid_to_bufname,
    layout,
    operations,
    before,
    gl,
    orig_node,
    orig_buffer,
    final_op_name="",
    bitcasts=None,
) -> tuple[dict[tuple, str], dict[str, collections.deque]]:
    """Create intermediate buffers for operations.

    For each intermediate operation in a fused computation, this creates:
    1. An FX graph node with the appropriate target and arguments
    2. A lowered buffer from that node
    3. Updates vid_to_bufname mapping for subsequent operations

    Constants that are direct scalar inputs to _OPS_WITH_CONSTANT_ARGS (clamp, softplus,
    layernormscale) are skipped — they must remain as V.ops.constant() scalars so that
    SpyreOpFuncs can place them in op_info["constants"] for SDSC codegen.  All other
    constants are materialized as SpyreConstantFallback buffers via
    torch.ops.spyre.constant.default.

    Args:
        intermediate_ops: List of (op_name, vid, inputs, kwargs) tuples
        vid_to_dtype: Mapping from value ID to dtype
        vid_to_bufname: Mapping from value ID to buffer name (updated)
        layout: Layout of the original fused operation
        operations: List of operations to insert into
        before: The op being split; the new buffers go right before it
        gl: GraphLowering instance
        orig_node: Original FX node being split
        orig_buffer: Original ComputedBuffer being split
        final_op_name: Name of the final (consumer) op, used to skip constant
            materialization for _OPS_WITH_CONSTANT_ARGS.

    Returns:
        constant_map: Mapping from (fill_value, dtype) to materialized constant buffer name
        op_queues: Mapping from op_name to deque of materialized buffer names in trace order
    """
    constant_map: dict[tuple, str] = {}
    op_queues: dict[str, collections.deque] = {}
    bitcast_nodes: dict[int, torch.fx.Node] = {}
    for op_name, vid, inputs, kwargs in intermediate_ops:
        out_dtype = vid_to_dtype.get(vid, layout.dtype)

        if op_name == "constant":
            # Constants that feed _OPS_WITH_CONSTANT_ARGS ops (clamp, softplus,
            # layernormscale) must remain as Python scalars — do not materialize.
            if final_op_name in _OPS_WITH_CONSTANT_ARGS:
                continue
            # All other constants: lower as SpyreConstantFallback via the registered
            # torch.ops.spyre.constant lowering so they can be loaded from a buffer.
            fill_value = float(kwargs["fill_value"])
            out_dtype = kwargs.get("dtype", layout.dtype)
            # Reuse an already-materialized buffer for duplicate (value, dtype) pairs
            # rather than creating a second identical SpyreConstantFallback.
            key = _constant_key(fill_value, out_dtype)
            if key in constant_map:
                vid_to_bufname[vid] = constant_map[key]
                continue
            with gl.graph.inserting_before(orig_node):
                new_node = gl.graph.create_node(
                    "call_function",
                    torch.ops.spyre.constant.default,
                    (fill_value, out_dtype, layout.device),
                    {},
                )
            _set_split_child_provenance(orig_node, new_node, new_node.target)
            new_node.meta["val"] = torch.tensor(
                fill_value, dtype=out_dtype, device="meta"
            )
            # Lower the FX node; run_node registers in gl.operations.
            # For ExternKernel like SpyreConstantFallback, extract the raw buffer
            # only for positioning — don't replace it with raw buffer in operations.
            tb = gl.run_node(new_node)
            gl.env[new_node] = tb  # run_node does not record it in the env
            # tb.data.data is the SpyreConstantFallback, but keep it wrapped as TensorBox
            # in operations to preserve proper attribute initialization.
            new_buf = tb.data.data
            # This child node is the sole semantic origin of the new buffer.
            object.__setattr__(new_buf, "origins", OrderedSet([new_node]))
            decompose_provenance(
                orig_buffer,
                (new_buf,),
                pass_name="split_multi_ops",
                reason=f"materialize {op_name}",
                inherit_origins=False,
            )
            # Move the buffer to our desired position, then continue with it wrapped.
            move_before(operations, before, new_buf)
            buf_name = new_buf.get_name()
            vid_to_bufname[vid] = buf_name
            # Track this materialized constant for the handler's constant_map.
            constant_map[key] = buf_name
            continue

        if op_name == "index_expr" and _reads_a_size_symbol(kwargs["_p0"]):
            # TODO: a size read as a value could be passed as a one-element
            # tensor that the host fills at each call; for now it is refused.
            raise Unsupported(
                f"split_multi_ops: {orig_buffer.get_name()}: a declared dynamic "
                "size used as a value (e.g. x / x.shape[0]) is not supported"
            )

        def assert_fx_node(v):
            if bitcasts and v in bitcasts:
                return _bitcast_fx_node(v)
            if (_node := find_fx_node(vid_to_bufname[v], gl)) is not None:
                return _node
            raise KeyError(f"No FX node for {vid_to_bufname[v]}")

        def _bitcast_fx_node(v):
            if v not in bitcast_nodes:
                src, dtype = bitcasts[v]
                src_node = assert_fx_node(src)
                with gl.graph.inserting_before(orig_node):
                    node = gl.graph.create_node(
                        "call_function", torch.ops.aten.view.dtype, (src_node, dtype)
                    )
                node.meta["val"] = src_node.meta["val"].view(dtype)
                gl.env[node] = gl.run_node(node)
                bitcast_nodes[v] = node
            return bitcast_nodes[v]

        input_nodes = [assert_fx_node(v) for v in inputs]
        target = _resolve_fx_target(op_name)
        if target is None:
            raise RuntimeError(f"Cannot resolve target for '{op_name}'")

        args, clean_kw, out_dtype = _normalize_op_args(
            op_name, input_nodes, kwargs, out_dtype, layout.device
        )

        with gl.graph.inserting_before(orig_node):
            new_node = gl.graph.create_node("call_function", target, args, clean_kw)
        _set_split_child_provenance(orig_node, new_node, target)

        # Propagate metadata for shape inference. The input's val is a tuple
        # when the input is a multi-output op (aten.sort for argsort, topk,
        # min/max with indices); fall back to the original node's val then.
        input_val = input_nodes[0].meta.get("val") if input_nodes else None
        if isinstance(input_val, torch.Tensor):
            new_node.meta["val"] = input_val.to(out_dtype)
        elif "val" in orig_node.meta:
            new_node.meta["val"] = orig_node.meta["val"].to(out_dtype)

        # Lower the FX node; _lower_fx_node moves what it registers before ``before``.
        new_buf = _lower_fx_node(new_node, gl, operations, before)
        # This child node is the sole semantic origin of the new buffer.
        object.__setattr__(new_buf, "origins", OrderedSet([new_node]))
        decompose_provenance(
            orig_buffer,
            (new_buf,),
            pass_name="split_multi_ops",
            reason=f"materialize {op_name}",
            inherit_origins=False,
        )
        buf_name = new_buf.get_name()
        vid_to_bufname[vid] = buf_name
        # Track materialized compute intermediates so _IntermediateOpHandler can
        # intercept inline calls to this op and load from the buffer instead.
        # Use a deque so multiple ops of the same name are consumed in trace order.
        if op_name not in op_queues:
            op_queues[op_name] = collections.deque()
        op_queues[op_name].append(buf_name)

    return constant_map, op_queues


def _patch_original_buf(
    op: ComputedBuffer,
    orig_load_names: dict[int, str],
    operations: list,
    constant_map: dict[tuple, str] | None = None,
    op_queues: dict[str, collections.deque] | None = None,
    load_redirects: dict[int, str] | None = None,
) -> None:
    """Wrap original inner_fn with handlers to use intermediate buffers.

    Builds a handler stack that preserves all original index logic while redirecting
    buffer loads and ops to materialized intermediates:
    - _SplitOpsHandler: redirects materialized constants to buffers
    - _IntermediateOpHandler: intercepts materialized ops and returns buffer
      loads, and redirects the loads those ops used

    Args:
        op: ComputedBuffer to patch
        orig_load_names: vid → buffer name (from original trace loads), in
            trace order
        operations: list of buffers in graph
        constant_map: (fill_value, dtype) → buf_name for materialized constants
        op_queues: op_name → deque[buf_name] to intercept materialized ops
        load_redirects: load_vid → output_buf_name, for the loads that only
            materialized intermediates use (see _unused_load_redirects).
            Redirecting them removes the original input buffers from the final
            op's read dependencies, so validate_ops sees uniform
            ElementArrangement across inputs.
    """
    # Key the redirects by each load's position among the body's loads.
    redirects = {
        position: (name, load_redirects[v])
        for position, (v, name) in enumerate(orig_load_names.items())
        if load_redirects and v in load_redirects
    }

    orig_inner = op.data.inner_fn
    read_copy_record = getattr(op, "_read_copy_elision_record", None)
    _cm = constant_map or {}
    _oq_snapshot = {k: collections.deque(v) for k, v in (op_queues or {}).items()}

    def new_inner_fn(*args, _lr=redirects, _orig=orig_inner):
        # inner_fn is called multiple times (e.g., get_default_sizes_body). Each call
        # needs a fresh copy of the deques so popleft() resets for each replay of the trace.
        fresh_queues = {k: collections.deque(v) for k, v in _oq_snapshot.items()}
        inner = _SplitOpsHandler(V.ops, _cm)
        with V.set_ops_handler(_IntermediateOpHandler(inner, fresh_queues, _lr)):
            return _orig(*args)

    direct_inner_fn = None
    if isinstance(read_copy_record, ReadCopyElisionRecord):

        def direct_inner_fn(
            *args,
            _lr=redirects,
            _orig=read_copy_record.direct_inner_fn,
        ):
            fresh_queues = {k: collections.deque(v) for k, v in _oq_snapshot.items()}
            inner = _SplitOpsHandler(V.ops, _cm)
            with V.set_ops_handler(_IntermediateOpHandler(inner, fresh_queues, _lr)):
                return _orig(*args)

    new_data = dataclasses.replace(op.data, **inner_fn_fields(op.data, new_inner_fn))
    # Preserve origins from the original data object (dataclasses.replace creates
    # a fresh object with empty origins; we must restore it).
    object.__setattr__(new_data, "origins", op.data.origins)
    new_op = replace_computed_buffer_body(
        op,
        new_data,
        operations,
        pass_name="split_multi_ops",
        reason="rewrite original buffer body",
    )
    if isinstance(read_copy_record, ReadCopyElisionRecord):
        new_op._read_copy_elision_record = dataclasses.replace(  # type: ignore[attr-defined]
            read_copy_record,
            direct_inner_fn=direct_inner_fn,
        )
    V.graph.name_to_buffer[new_op.get_name()] = new_op


def _unused_load_redirects(
    trace, intermediate_ops, vid_to_bufname: dict[int, str]
) -> dict[int, str]:
    """Loads that only materialized intermediates use, and where to send them.

    Once an intermediate is a buffer of its own, the replayed body still makes
    the loads that fed it, though nothing uses their values. Each such load is
    sent to the intermediate's buffer so the final op no longer depends on the
    original input.

    A load that any other op uses must keep reading its own buffer. In
    ``glu``, ``x[..., :C] * sigmoid(x[..., C:])``, both loads read ``x``: the
    one under the sigmoid is unused after the split, the other is the first
    operand of the multiply (#6921).

    Args:
        trace: List of traced operations
        intermediate_ops: The compute ops that became buffers
        vid_to_bufname: vid → buffer name, with the intermediates' buffers

    Returns:
        load_vid → name of the buffer of an intermediate that used the load
    """
    materialized = {vid for name, vid, _, _ in intermediate_ops if name != "constant"}
    load_vids = {vid for name, vid, _, _ in trace if name == "load"}
    used_elsewhere: set[int] = set()
    redirects: dict[int, str] = {}
    for _, vid, inputs, _ in trace:
        for v_in in inputs:
            if v_in not in load_vids:
                continue
            if vid in materialized:
                redirects[v_in] = vid_to_bufname[vid]
            else:
                used_elsewhere.add(v_in)
    return {v: buf for v, buf in redirects.items() if v not in used_elsewhere}


def _validate_split_supported(op, trace, intermediate_ops) -> None:
    """Refuse to split ``op`` when an intermediate would combine view loads.

    An intermediate is materialized as an FX op over the base buffers, which
    reproduces a load only at its buffer's canonical position: the buffer's
    strides on the trailing output index symbols, aligned as for broadcasting.
    A load at an offset or through a view (e.g. one select() row) is elsewhere.
    A single such operand is still reloaded at its own index on replay, but two
    tensor operands are combined over the base buffers and pair the wrong
    elements.
    """
    # A reduction's loads also index the reduction symbols, which the canonical
    # position does not model, so only pointwise bodies are checked.
    if not isinstance(op.data, Pointwise):
        return
    syms = _index_syms(len(op.data.ranges))
    tensors: set[int] = set()  # values derived from any load
    from_view: set[int] = set()  # values derived from a view load
    for name, vid, inputs, kwargs in trace:
        if name == "load":
            tensors.add(vid)
            layout = V.graph.get_buffer(kwargs["_name"]).get_layout()
            lead = len(syms) - len(layout.size)
            # A buffer of higher rank than the output is read through a view.
            is_view = lead < 0
            if not is_view:
                canonical = layout.offset + sum(
                    st * syms[lead + k]
                    for k, (sz, st) in enumerate(zip(layout.size, layout.stride))
                    if sz != 1
                )
                is_view = sympy.expand(kwargs["_index"] - canonical) != 0
            if is_view:
                from_view.add(vid)
        elif any(v in tensors for v in inputs):
            tensors.add(vid)
            if any(v in from_view for v in inputs):
                from_view.add(vid)
    for name, _, inputs, _ in intermediate_ops:
        operands = [v for v in inputs if v in tensors]
        if len(operands) > 1 and any(v in from_view for v in operands):
            raise Unsupported(
                f"split_multi_ops: {op.get_name()}: intermediate '{name}' combines "
                "loads through a view, which split_multi_ops does not support"
            )


def split_multi_ops(graph: GraphLowering):
    """Split multi-ops in a single loop body into separate buffers.

    Splits fused multi-op loop bodies (e.g., type conversion + clamp) into individual
    ComputedBuffer ops by creating FX graph nodes, lowering them, and patching the
    original buffer's inner_fn to load from the new intermediates.

    Scalar constants are materialized as SpyreConstantFallback buffers via
    torch.ops.spyre.constant.default.

    The final (original) buffer's inner_fn is wrapped with _SplitOpsHandler rather
    than rebuilt from scratch.  This preserves all index computations exactly — only
    buffer names are redirected — avoiding stale-index substitution bugs.

    Algorithm:
    1. Build FX node environment from name_to_users.
    2. For each eligible ComputedBuffer (Pointwise, FixedLayout):
       a. Trace inner_fn to detect multi-op structure.
       b. Skip if only 1 compute op and not Reduction with type conversion.
       c. Create intermediate buffers (including SpyreConstantFallback for constants).
       d. Wrap the original inner_fn with _SplitOpsHandler to redirect buffer names.

    Args:
        graph: GraphLowering instance containing operations to process
    """
    gl = V.graph
    # Skip if in graph lowering context
    if not (hasattr(gl, "graph") and hasattr(gl, "run_node")):
        return

    patch_env(gl)

    operations = flat_view(graph.operations)
    pending = collections.deque(operations)
    # Track operations by name, not id(). A split replaces the op it splits with
    # a new object of the same name, which must not be queued again, and the id
    # of a freed object can be reused by a new one.
    known = {o.get_operation_name() for o in operations}
    known_len = len(operations)
    added_names: set[str] = set()
    while True:
        # An intermediate lowered by a split can itself be a multi-op body: an
        # int32 -> float16 cast lowers to int32 -> float32 -> float16. Split the
        # operations a split added as well, before moving on.
        if len(operations) != known_len:
            added = [o for o in operations if o.get_operation_name() not in known]
            known.update(o.get_operation_name() for o in added)
            added_names.update(o.get_operation_name() for o in added)
            pending.extendleft(reversed(added))
            known_len = len(operations)
        if not pending:
            break
        op = pending.popleft()
        allow_flexible = op.get_operation_name() in added_names
        if _is_invalid_compute_op(op, allow_flexible=allow_flexible):
            continue

        trace = _trace_inner_fn(op)
        if not trace:
            continue

        compute_ops = _get_compute_ops(trace)
        if _skip_splitting(op, compute_ops):
            continue

        # Use real_layout() for MutationLayoutSHOULDREMOVE so _make_intermediate_bufs
        # gets a valid device and dtype from the underlying FixedLayout.
        layout = (
            op.layout.real_layout()
            if isinstance(op.layout, MutationLayoutSHOULDREMOVE)
            else op.layout
        )
        dtype_map = _propagate_dtypes(trace, layout.dtype)
        bufname_map = _init_vid_to_bufname(trace)

        if op not in operations:
            continue

        # Skip if no FX graph origin node in the current (sub)graph. A buffer
        # lowered inside an invoke_subgraph HOP carries origins from both the
        # parent graph and the subgraph; only the subgraph-local origin is a
        # valid inserting_before anchor here. origin_in_graph already enforces
        # node-ness and current-graph membership.
        orig_node = origin_in_graph(op.origins, gl.graph)
        if orig_node is None:
            # Left fused. That is fine for an op like clamp, whose scalar
            # bounds stay in the body, but codegen may refuse other fused
            # bodies. Spliced for_each_tile bodies, split before splicing by
            # split_multi_ops_in_while_loop_bodies, come through here again.
            logger.debug(
                "split_multi_ops: '%s' not split, no origin in the current graph: [%s]",
                op.get_name(),
                ", ".join(op_name for op_name, *_ in compute_ops),
            )
            continue

        intermediate_ops = compute_ops[:-1]
        final_op_name = compute_ops[-1][0]

        # An intermediate in a multi-op body that combines a view load with
        # another tensor operand is refused; replaying it over the base buffers
        # would pair the wrong elements.
        # TODO: support views. A view load needs a buffer of its own, which can
        # come from two places:
        # - here, by rebuilding the intermediate from traced index expressions.
        #   That reconstructs inner_fn, against the rule that a pass wraps inner_fn
        #   and never reconstructs it (#2797), so it means revisiting that rule.
        # - in the lowering that builds the body, by realizing the viewed operand
        #   before it is inlined into another op and giving it an FX origin with
        #   _ensure_synthetic_origin. It costs a kernel per operand and covers
        #   only operands a lowering builds itself.
        _validate_split_supported(op, trace, intermediate_ops)

        if _is_reduction_with_to_dtype(op, compute_ops):
            intermediate_ops = compute_ops
            final_op_name = "reduction"

        logger.debug(
            "split_multi_ops: '%s' has %d compute ops: [%s] -> final: %s",
            op.get_name(),
            len(compute_ops),
            ", ".join(op_name for op_name, *_ in intermediate_ops),
            final_op_name,
        )

        # Snapshot the original load-buffer names before _make_intermediate_bufs
        # updates bufname_map.  This lets _patch_original_buf build the redirect
        # map: orig_name → new_intermediate_name.
        orig_load_names = dict(bufname_map)

        constant_map, op_queues = _make_intermediate_bufs(
            intermediate_ops,
            dtype_map,
            bufname_map,
            layout,
            operations,
            op,
            gl,
            orig_node,
            op,
            final_op_name=final_op_name,
            bitcasts={
                vid: (inputs[0], kwargs["dtype"])
                for name, vid, inputs, kwargs in trace
                if name == "to_dtype_bitcast"
            },
        )

        # Redirect the loads that only the new intermediates used. This removes
        # original inputs from read dependencies, fixing validate_ops when ops
        # change dtype (e.g. add(x_fp32, to_dtype(y_fp16→fp32))).
        load_redirects = _unused_load_redirects(trace, intermediate_ops, bufname_map)

        _patch_original_buf(
            op,
            orig_load_names,
            operations,
            constant_map=constant_map,
            op_queues=op_queues,
            load_redirects=load_redirects,
        )
        logger.info(
            "split_multi_op: '%s' -> %d intermediate buffers",
            op.get_name(),
            len(intermediate_ops),
        )
