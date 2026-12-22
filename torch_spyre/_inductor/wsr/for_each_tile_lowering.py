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

"""for_each_tile WhileLoop recognition, splicing, and direct loop-info stamping.

This module recognizes the exact WhileLoop shape torch-spyre#4136's
for_each_tile frontend (via decompose_scan_to_while_loop) produces, and owns
every step of turning one into tiled, schedulable ops:

1. Prove: try_prove_for_each_tile inspects a WhileLoop's cond_subgraph and
   decides whether it is for_each_tile-shaped, deriving a provable trip
   count. Every for_each_tile-specific assumption lives in this module;
   while_loop_bridge.py (the generic splice mechanism) knows none of them.

2. Split: split_multi_ops_in_while_loop_bodies runs just before splice_while_loops,
   splitting any fused multi-op body (e.g. lower_trunc's floor(abs(x))) inside
   each still-unspliced WhileLoop's own body_subgraph.graph. It must run before
   the splice below: split_multi_ops needs the body's own FX graph, still
   intact, to find where a fused op's new intermediates go.

3. Splice: once accepted, splice_while_loops hands the WhileLoop to
   while_loop_bridge.splice_while_loop, which flattens the loop body into
   graph.operations in place. For a nested for_each_tile, splicing runs to a
   fixed point, outermost level first -- an inner WhileLoop only becomes
   visible once the outer splice has flattened its body in.

4. Identify the tile: each tile's real read/write is marked by a
   tile_dim_marker op (lowering.py's lower_tile_dim_marker).
   _consume_tile_dim_markers finds every marker's consuming op(s), inlines
   the marker's own per-iteration coordinate transform directly into each
   ComputedBuffer consumer (or, for a StarDep-shaped consumer with no
   inner_fn to inline into, redirects the reference and keeps the marker
   materialized), and erases the marker where possible. This produces the
   ground truth lookup_marker_dim later uses to say which read/write of an
   op is the tile and which of its own index variables is the tiled one.

5. Stamp: _stamp_direct_loop_info directly constructs and stamps a
   LoopMember on every op in a spliced group, one nesting level at a
   time, from ground truth already available at this point -- trip count
   (from the prover), loop var (from the spliced body), and tiled-dim
   position (from lookup_marker_dim, or a structural fallback anchored on
   the op's own output coordinates when no marker resolves it). This never
   goes through coarse_tile.py's group planning: re-deriving tiling from index
   coefficients independently at each nesting level risks a level's already-
   committed metadata going stale once a later-spliced, more-deeply-nested
   level renames or rewires the buffers that metadata depended on.
   splice_while_loops defers every stamp call to a single final phase, after
   every level of a nested for_each_tile has been spliced, so every op that
   will ever exist for this compile is present before any stamping happens
   -- see splice_while_loops's own docstring for why per-iteration stamping
   cannot work for a nested for_each_tile.

Real cond-graph shape (against a live compiled graph for both split_m_fn
(map mode) and split_k_fn (carry mode)): decompose_scan_to_while_loop always
lowers for_each_tile's cond_fn to a cond_subgraph.graph with exactly one
ir.Operation -- a scalar (size=[]) bool ComputedBuffer -- whose inner_fn
does exactly:

    tmp0 = ops.load(<cond graph's own first placeholder>, 0)
    tmp1 = ops.constant(N, torch.int64)
    tmp2 = tmp0 < tmp1
    return tmp2

i.e. `lt(iteration_sym, N)` with N a plain Python int/constant baked in by
the tracer, or, for a symbolic trip count, an `ops.index_expr` carrying the
count expression in place of the constant (for_each_tile.py's
`_step_counter`/`count_mode` logic always
carries the trip counter as carried_inputs[0], and the cond subgraph's own
first placeholder is that same carry positionally). `N` is not exposed as a
separate symbolic node anywhere reachable from the IR level -- it only shows
up as the literal second operand of the `<` -- so rather than parse
inner_fn's closure cells (an internal, unstable implementation detail of
torch._inductor.ir.make_pointwise/ops_wrapper), this module *runs* inner_fn
once under a small recording ops handler that intercepts `load`/`constant`
and returns opaque placeholders for everything else. This is the same "wrap
the ops handler, don't reconstruct index expressions" pattern AGENTS.md
mandates for ComputedBuffer.inner_fn elsewhere in this codebase (see issue
#2797), applied here for read-only shape recognition rather than mutation.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import logging
from typing import TYPE_CHECKING, Any

import sympy
import torch

from torch._inductor.ops_handler import DefaultHandler, WrapperHandler
from torch._inductor.index_propagation import SymPyOps, TypedExpr
from torch._prims_common import is_integer_dtype
from torch._inductor.virtualized import V

from .. import timing_recorder
from ..deadcode_elimination import deadcode_elimination
from ..logging_utils import get_inductor_logger
from ..loop_node import (
    OpsView,
    flat_view,
    remove_buffer_op,
    remove_op,
    storage_id,
    top_level,
    walk_ops,
)
from ..pass_utils import (
    format_operations,
    identity_load,
    invalidate_op_read_writes,
    set_inner_fn,
)

if TYPE_CHECKING:
    from torch._inductor import ir
    from torch._inductor.dependencies import Dep, ReadWrites

logger = get_inductor_logger("wsr.for_each_tile_lowering")


@dataclasses.dataclass(frozen=True)
class ProverResult:
    """Outcome of trying to recognize a WhileLoop as a for_each_tile loop."""

    accepted: bool
    trip_count: sympy.Expr | None = None
    reason: str = ""


class _CondInnerFnRecorder(DefaultHandler):
    """Records the loads/bounds/comparison op a cond inner_fn issues.

    Every other ops call (there should be none for the shape this prover
    recognizes) is routed through `_default` and answered with an opaque
    placeholder string so `inner_fn` can run to completion without needing a
    real kernel-codegen context.
    """

    def __init__(self) -> None:
        self.loads: list[tuple[str, Any]] = []
        self.bounds: list[Any] = []
        self.compare_ops: list[str] = []

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if name == "load":
            self.loads.append((args[0], args[1]))
            return f"__load_{len(self.loads) - 1}__"
        # A concrete trip count reaches the cond graph as `constant`, a symbolic
        # one as `index_expr` carrying the sympy expression. Both are the loop's
        # bound, so both land in one list and the caller checks it saw exactly one.
        if name in ("constant", "index_expr"):
            self.bounds.append(args[0])
            return f"__bound_{len(self.bounds) - 1}__"
        if name in ("lt", "le", "gt", "ge", "eq", "ne"):
            self.compare_ops.append(name)
            return f"__cmp_{name}__"
        # Anything else means this cond graph does not match the known
        # for_each_tile shape (a single load-vs-constant comparison); record
        # the op name so the caller can decline with a useful reason.
        self.compare_ops.append(f"unexpected:{name}")
        return f"__unexpected_{name}__"


class _CounterStepRecorder(DefaultHandler):
    """Records the ops a body's counter-update inner_fn issues.

    The counter update the frontend produces is exactly
    ``ops.load(<body's first placeholder>, 0) + ops.constant(1, int64)``.
    Anything else is routed through ``_default`` and recorded as an
    unexpected op so the caller can decline with a useful reason, mirroring
    ``_CondInnerFnRecorder``.

    This one records only ``constants``, where ``_CondInnerFnRecorder`` records
    ``bounds`` from both ``constant`` and ``index_expr``. That is on purpose:
    the trip count can be symbolic, but the counter's step is always the
    literal 1, so an ``index_expr`` here is not a step and declines.
    """

    def __init__(self) -> None:
        self.loads: list[tuple[str, Any]] = []
        self.constants: list[Any] = []
        self.ops: list[str] = []

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if name == "load":
            self.loads.append((args[0], args[1]))
            return f"__load_{len(self.loads) - 1}__"
        if name == "constant":
            self.constants.append(args[0])
            return f"__constant_{len(self.constants) - 1}__"
        self.ops.append(name)
        return f"__{name}__"


def _first_placeholder_name(cond_graph) -> str | None:
    """The cond subgraph's own first graph input -- the iteration carry."""
    graph_inputs = getattr(cond_graph, "graph_inputs", None)
    if not graph_inputs:
        return None
    return next(iter(graph_inputs), None)


def _extract_trip_count(cond_graph) -> ProverResult:
    """Find the single lt(iteration_sym, N)-shaped comparison cond_graph computes.

    for_each_tile's cond_fn (after decompose_scan_to_while_loop) reduces to
    exactly one boolean scalar ComputedBuffer computing
    `ops.load(<first placeholder>, 0) < N`, where N is a constant for a concrete
    trip count and an index_expr for a symbolic one.

    Returns an accepted result carrying N, or a declined one whose reason names
    what it saw instead. splice_while_loops refuses every declined loop with
    Unsupported, so the reason is the error message a user sees.
    """

    def declined(reason: str) -> ProverResult:
        return ProverResult(accepted=False, reason=f"cond_subgraph {reason}")

    graph_outputs = getattr(cond_graph, "graph_outputs", None)
    if not graph_outputs or len(graph_outputs) != 1:
        return declined(
            f"has {len(graph_outputs) if graph_outputs else 0} outputs, expected 1"
        )
    operations = getattr(cond_graph, "operations", None)
    if not operations or len(operations) != 1:
        return declined(
            f"has {len(operations) if operations else 0} operations, expected 1"
        )

    op = operations[0]
    data = getattr(op, "data", None)
    inner_fn = getattr(data, "inner_fn", None)
    if inner_fn is None:
        return declined("operation has no inner_fn to replay")
    # The comparison is a scalar bool -- no output ranges to index over.
    get_size = getattr(data, "get_size", None)
    if get_size is None or list(get_size()) != []:
        return declined("operation is not a scalar, so it is not the comparison")
    if getattr(data, "dtype", None) != torch.bool:
        return declined(f"operation has dtype {getattr(data, 'dtype', None)}, not bool")

    first_placeholder = _first_placeholder_name(cond_graph)
    if first_placeholder is None:
        return declined("has no first placeholder to compare against")

    recorder = _CondInnerFnRecorder()
    with V.set_ops_handler(recorder):
        inner_fn(())

    if recorder.compare_ops != ["lt"]:
        return declined(f"issued comparisons {recorder.compare_ops}, expected ['lt']")
    if len(recorder.loads) != 1:
        return declined(f"issued {len(recorder.loads)} loads, expected 1")
    if len(recorder.bounds) != 1:
        return declined(
            f"offered {len(recorder.bounds)} candidate bounds "
            f"({recorder.bounds}), expected 1"
        )

    (loaded_name, loaded_index) = recorder.loads[0]
    if loaded_name != first_placeholder:
        return declined(
            f"loads {loaded_name!r}, not the first placeholder {first_placeholder!r}"
        )
    if loaded_index != 0:
        return declined(f"loads at index {loaded_index}, expected 0")

    bound = recorder.bounds[0]
    # bool before int: bool subclasses int, and `while True` is not a trip count.
    if isinstance(bound, bool):
        return declined("compares against a bool, which is not a trip count")
    if not isinstance(bound, (int, sympy.Expr)):
        return declined(f"compares against a {type(bound).__name__}, not a number")
    return ProverResult(accepted=True, trip_count=sympy.sympify(bound))


def _unwrap_to_buffer(node: Any) -> Any:
    """Peel TensorBox/StorageBox wrappers down to the underlying IR node."""
    from torch._inductor import ir

    seen = 0
    while (
        hasattr(node, "data")
        and not isinstance(
            node,
            (ir.ComputedBuffer, ir.MultiOutput, ir.InputBuffer, ir.ExternKernel),
        )
        and seen < 8
    ):
        node = node.data
        seen += 1
    return node


def _pointwise_zero_failure(init: Any) -> str | None:
    """Why a scalar Pointwise buffer is not provably the constant 0, or None.

    Without Spyre's lowerings (the CPU re-lowering the unit tests use) the
    frontend's ``torch.zeros([], int64)`` becomes a scalar Pointwise computing
    ``ops.constant(0)`` instead of an ``aten.full`` fallback kernel. Same value,
    different IR, so both forms are proven.
    """
    data = getattr(init, "data", None)
    inner_fn = getattr(data, "inner_fn", None)
    if inner_fn is None or list(init.get_size()) != []:
        return "counter init is not a scalar pointwise constant"
    recorder = _CounterStepRecorder()
    with V.set_ops_handler(recorder):
        inner_fn(())
    if recorder.ops or recorder.loads or len(recorder.constants) != 1:
        return "counter init is not a single constant"
    fill = recorder.constants[0]
    if isinstance(fill, bool) or not isinstance(fill, (int, sympy.Integer)):
        return f"counter init fill value {fill!r} is not an integer"
    if int(fill) != 0:
        return f"counter init fill value is {int(fill)}, not 0"
    return None


def _counter_init_failure(while_op: "ir.WhileLoop", carry: int = 0) -> str | None:
    """Why ``carried_inputs[carry]`` is not provably initialized to 0, or None.

    The trip count ``N`` of ``lt(counter, N)`` is the number of iterations only
    if the counter starts at 0. The loop's counter (``carried_inputs[0]``), and
    the step counter for_each_tile carries itself, are always
    ``torch.zeros([], int64)``, which reaches the IR as an
    ``aten.full.default`` ``FallbackKernel`` with no tensor inputs. Before
    PyTorch 2.14 its output was wrapped in a ``MultiOutput``; 2.14 returns the
    kernel directly. Both representations must satisfy the same checks.
    A caller-provided tensor, a different fill value, or a non-scalar is not proven.
    """
    from torch._inductor import ir

    carried = getattr(while_op, "carried_inputs", None)
    if not carried:
        return "loop has no carried inputs, so no counter to prove"
    if len(carried) <= carry:
        return f"loop has no carried input {carry}, so no counter to prove"
    init = _unwrap_to_buffer(carried[carry])
    get_dtype = getattr(init, "get_dtype", None)
    dtype = get_dtype() if get_dtype is not None else None
    if dtype != torch.int64:
        return (
            f"counter init dtype {dtype} is not the int64 the frontend's counter uses"
        )
    if isinstance(init, ir.ComputedBuffer):
        return _pointwise_zero_failure(init)
    if isinstance(init, ir.FallbackKernel):
        kernel = init
    elif isinstance(init, ir.MultiOutput):
        kernel = init.inputs[0] if init.inputs else None
    else:
        return (
            "counter init is a "
            f"{type(init).__name__}, not a constant fill the prover can read"
        )
    if not isinstance(kernel, ir.FallbackKernel):
        return "counter init is not produced by a fallback kernel"
    if getattr(kernel, "op_overload", None) is not torch.ops.aten.full.default:
        return (
            "counter init is produced by "
            f"{getattr(kernel, 'op_overload', None)}, not aten.full"
        )
    if kernel.inputs:
        return "counter init fill takes tensor inputs, so it is not a constant"
    try:
        args, _kwargs = kernel.unflatten_args(kernel.inputs, kernel.constant_args)
    except Exception as exc:  # noqa: BLE001 -- any failure means "not proven"
        return f"could not read the counter init arguments ({type(exc).__name__})"
    if len(args) != 2 or list(args[0]) != []:
        return f"counter init is not a scalar fill (args={args})"
    fill = args[1]
    if isinstance(fill, bool) or not isinstance(fill, (int, sympy.Integer)):
        return f"counter init fill value {fill!r} is not an integer"
    if int(fill) != 0:
        return f"counter init fill value is {int(fill)}, not 0"
    return None


def _counter_step_failure(while_op: "ir.WhileLoop", carry: int = 0) -> str | None:
    """Why the body does not provably advance a counter by exactly 1, or None.

    The body's output ``carry`` is the next value of ``carried_inputs[carry]``.
    A counter's update is ``counter + 1``, a scalar ComputedBuffer computing
    ``ops.load(<the carry's placeholder>, 0) + ops.constant(1)``. This runs
    that ``inner_fn`` under a recorder (the same read-only pattern as
    ``_extract_trip_count``) and requires exactly that shape.
    """
    from torch._inductor import ir

    body_subgraph = getattr(while_op, "body_subgraph", None)
    body_graph = getattr(body_subgraph, "graph", None) if body_subgraph else None
    if body_graph is None:
        return "no body_subgraph.graph to inspect"
    outputs = getattr(body_graph, "graph_outputs", None)
    graph_inputs = getattr(body_graph, "graph_inputs", None)
    if not outputs or not graph_inputs or len(outputs) <= carry:
        return "body subgraph has no outputs or inputs"
    placeholder = list(graph_inputs)[carry]

    out0 = _unwrap_to_buffer(outputs[carry])
    if not isinstance(out0, ir.ComputedBuffer):
        return (
            "body does not compute a new counter in a ComputedBuffer "
            f"(first output is a {type(out0).__name__})"
        )
    data = getattr(out0, "data", None)
    inner_fn = getattr(data, "inner_fn", None)
    if inner_fn is None or list(out0.get_size()) != []:
        return "body's counter update is not a scalar pointwise computation"

    recorder = _CounterStepRecorder()
    with V.set_ops_handler(recorder):
        inner_fn(())
    if recorder.ops != ["add"]:
        return f"body's counter update is {recorder.ops}, not a single add"
    if len(recorder.loads) != 1 or len(recorder.constants) != 1:
        return "body's counter update is not load(counter) + constant"
    loaded_name, loaded_index = recorder.loads[0]
    if loaded_name != placeholder or loaded_index != 0:
        return "body's counter update does not read its own counter input"
    step = recorder.constants[0]
    if isinstance(step, bool) or not isinstance(step, (int, sympy.Integer)):
        return f"body's counter step {step!r} is not an integer"
    if int(step) != 1:
        return f"body advances the counter by {int(step)}, not 1"
    return None


def try_prove_for_each_tile(while_op: "ir.WhileLoop") -> ProverResult:
    """Decide whether while_op is exactly the counted loop for_each_tile builds.

    Accepts only a loop whose counter (``carried_inputs[0]``) provably

    * starts at 0 (``_counter_init_failure``),
    * is advanced by exactly 1 each iteration (``_counter_step_failure``), and
    * is compared ``counter < N`` for a provable ``N`` (``_extract_trip_count``),

    so that ``N`` is the iteration count. The caller treats any declined loop as
    ``Unsupported``: this backend does not run WhileLoops in general, and a
    declined loop that is left in the graph compiles to wrong results.
    """
    cond_subgraph = getattr(while_op, "cond_subgraph", None)
    cond_graph = getattr(cond_subgraph, "graph", None) if cond_subgraph else None
    if cond_graph is None:
        return ProverResult(accepted=False, reason="no cond_subgraph.graph to inspect")

    result = _extract_trip_count(cond_graph)
    if not result.accepted:
        return result
    for failure in (_counter_init_failure(while_op), _counter_step_failure(while_op)):
        if failure is not None:
            return ProverResult(accepted=False, reason=failure)
    return result


class _ScatterPositionRecorder(DefaultHandler):
    """Evaluates a Scatter's ``output_indexer`` as sympy, outside a kernel.

    Index arithmetic goes through Inductor's ``SymPyOps``, the typed sympy ops of its
    index propagation, and ``indirect_indexing`` returns the expression. A load of
    one of ``buffers``, the small Pointwise buffers the body computes the position
    in, is evaluated through that buffer's ``inner_fn``, and a load of a cached ramp
    or integer constant among them is its value (``_cached_value``). Any other load
    is recorded and returns a fresh symbol, so a position read from a buffer comes
    back in terms of that load. An op ``SymPyOps`` cannot express is recorded in
    ``unexpected``.
    """

    def __init__(self, buffers: dict[str, Any]) -> None:
        self.buffers = buffers
        self.loads: list[tuple[str, Any, sympy.Symbol]] = []
        self.unexpected: list[str] = []

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if name == "load":
            buffer = self.buffers.get(args[0])
            if buffer is not None:
                if _is_cached(buffer):
                    return _cached_value(buffer, args[1])
                value = buffer.data.inner_fn([args[1]] if buffer.get_size() else [])
                return getattr(value, "value", value)  # an OpsValue from ops.*
            symbol = sympy.Symbol(f"__load{len(self.loads)}__", integer=True)
            self.loads.append((args[0], args[1], symbol))
            return TypedExpr(symbol, torch.int64)
        if name == "indirect_indexing" and isinstance(args[0], TypedExpr):
            return args[0].expr
        op = getattr(SymPyOps, name, None)
        if op is not None and name != "indirect_indexing":
            try:
                value = op(*args, **kwargs)
            except Exception:  # noqa: BLE001 -- an operand that is not a TypedExpr
                value = NotImplemented
            if isinstance(value, TypedExpr):
                return value
        self.unexpected.append(name)
        symbol = sympy.Symbol(f"__{name}{len(self.unexpected)}__", integer=True)
        return symbol if name == "indirect_indexing" else TypedExpr(symbol, torch.int64)


def _is_cached(buffer) -> bool:
    """Whether ``buffer`` is the cached ``[0, length)`` ramp or an integer constant."""
    from torch_spyre._inductor.ir import SpyreArangeFallback, SpyreConstantFallback

    if isinstance(buffer, SpyreArangeFallback):
        return len(buffer.get_size()) == 1
    if isinstance(buffer, SpyreConstantFallback):
        value = buffer.constant_args[0]
        return is_integer_dtype(buffer.get_dtype()) and float(value).is_integer()
    return False


def _cached_value(buffer, index) -> TypedExpr:
    """What a load of the ``_is_cached`` ``buffer`` at ``index`` reads."""
    from torch_spyre._inductor.ir import SpyreArangeFallback

    if isinstance(buffer, SpyreArangeFallback):
        return TypedExpr(index, buffer.get_dtype())
    value = sympy.Integer(int(buffer.constant_args[0]))
    return TypedExpr(value, buffer.get_dtype())


def _index_buffers(body_graph) -> dict[str, Any]:
    """The body's 0-d and 1-d dense Pointwise buffers and cached values, by name.

    The frontend computes an ``out_dim=int`` write's rows, ``step * extent +
    arange(extent)``, in such buffers; the arange reads the cached ramp, and
    ``split_multi_ops`` moves ``extent`` into a cached constant.
    """
    from torch._inductor import ir

    buffers = {}
    for op in body_graph.operations:
        if _is_cached(op):
            buffers[op.get_name()] = op
            continue
        data = getattr(op, "data", None)
        if not isinstance(op, ir.ComputedBuffer) or type(data) is not ir.Pointwise:
            continue
        layout = op.get_layout()
        if len(layout.size) > 1 or list(layout.stride) not in ([], [1]):
            continue
        if layout.offset != 0:
            continue
        buffers[op.get_name()] = op
    return buffers


def _scatter_position(
    scatter: "ir.Scatter", buffers: dict[str, Any]
) -> tuple[list[sympy.Symbol], list[Any], _ScatterPositionRecorder]:
    """The loop index, the position the Scatter writes it to, and the recorder."""
    index = [
        sympy.Symbol(f"__i{k}__", integer=True, nonnegative=True)
        for k in range(len(scatter.ranges))
    ]
    recorder = _ScatterPositionRecorder(buffers)
    with V.set_ops_handler(recorder):
        position = list(scatter.output_indexer(index))
    return index, position, recorder


def _counter_indexed_writes(
    while_op: "ir.WhileLoop",
) -> list[tuple["ir.ComputedBuffer", list[int]]]:
    """Scatters into an additional input at a position read from an evolving carry.

    ``for_each_tile(out=..., out_dim=int)`` writes step ``i``'s tile at the
    position its step counter holds, a carry the body advances every trip. Each
    such write is returned with the indices of the carries its position reads.
    ``out_dim=Gather``'s rows come from a tensor the loop slices, so its writes
    are not among them.
    """
    from torch._inductor import ir

    from torch_spyre._inductor.wsr.while_loop_bridge import (
        _body_fx_carry_is_passthrough,
    )

    body_graph = while_op.body_subgraph.graph
    placeholders = list(body_graph.graph_inputs.keys())
    num_carried = len(while_op.carried_inputs)
    additional = set(placeholders[num_carried:])
    evolving = {
        name: i
        for i, (name, output) in enumerate(
            zip(placeholders[:num_carried], body_graph.graph_outputs)
        )
        if getattr(output, "get_name", lambda: None)() != name
        and not _body_fx_carry_is_passthrough(while_op, i)
    }
    buffers = _index_buffers(body_graph)
    writes = []
    for op in body_graph.operations:
        layout = getattr(op, "layout", None)
        if not isinstance(layout, ir.MutationLayoutSHOULDREMOVE):
            continue
        if not isinstance(getattr(op, "data", None), ir.Scatter):
            continue
        if layout.get_buffer().get_name() not in additional:
            continue
        _, _, recorder = _scatter_position(op.data, buffers)
        carries = sorted({evolving[n] for n, _, _ in recorder.loads if n in evolving})
        if carries:
            writes.append((op, carries))
    return writes


def _counter_write_dim(
    while_op: "ir.WhileLoop", op: "ir.ComputedBuffer", carry: int, trip_count
) -> "tuple[int | None, str | None]":
    """``(dim, None)`` for the dim ``op`` writes at the counter, else ``(None, why)``.

    Lowered only when the carry is a counter (starts at 0, steps by 1), and the
    Scatter writes one tile of extent ``e`` along one dim at rows
    ``counter * e + [0, e)`` and in place along every other dim, as the frontend's
    ``out_dim=int`` write does. The destination must hold a tile for every trip:
    Spyre does not check the write's bounds.
    """
    from torch._inductor import ir

    failure = _counter_init_failure(while_op, carry) or _counter_step_failure(
        while_op, carry
    )
    if failure is not None:
        return None, f"carry {carry} is not a step counter: {failure}"
    scatter = op.data
    if scatter.scatter_mode is not None:
        return None, f"it accumulates ({scatter.scatter_mode}) instead of writing"
    body_graph = while_op.body_subgraph.graph
    index, position, recorder = _scatter_position(scatter, _index_buffers(body_graph))
    counter = list(body_graph.graph_inputs)[carry]
    if recorder.unexpected or len(recorder.loads) != 1:
        return None, (
            f"its position is computed with {recorder.unexpected} and "
            f"{len(recorder.loads)} loads, not from the counter alone"
        )
    name, load_index, value = recorder.loads[0]
    if name != counter or load_index != 0:
        return None, f"its position reads {name} at {load_index}, not the counter"
    dims = [k for k, e in enumerate(position) if e.has(value)]
    if len(dims) != 1 or len(position) != len(index):
        return None, f"it writes the counter at positions {dims}, not along one dim"
    (dim,) = dims
    extent = scatter.ranges[dim]
    rest_in_place = all(
        e == i for k, (e, i) in enumerate(zip(position, index)) if k != dim
    )
    if (
        not rest_in_place
        or sympy.expand(position[dim] - extent * value - index[dim]) != 0
    ):
        return None, (
            "it does not write step i at rows i * extent + [0, extent), as under "
            "reverse=True, which is not supported"
        )
    target = op.layout.target
    storage = target.data if isinstance(target, ir.TensorBox) else target
    if (
        not isinstance(storage, ir.StorageBox)
        or storage.data is not op.layout.get_buffer()
    ):
        return None, "it writes through a view of the destination"
    sizes = op.layout.real_layout().size
    covers = all(
        V.graph.sizevars.statically_known_equals(r, s)
        for k, (r, s) in enumerate(zip(scatter.ranges, sizes))
        if k != dim
    )
    if len(sizes) != len(scatter.ranges) or not covers:
        return None, "its tile does not span the destination outside the counter's dim"
    if not V.graph.sizevars.statically_known_leq(trip_count * extent, sizes[dim]):
        return None, (
            f"its destination has size {sizes[dim]} along dim {dim}, less than the "
            f"{trip_count} tiles of {extent} it writes"
        )
    return dim, None


def _write_at_loop_var(
    while_op: "ir.WhileLoop", op: "ir.ComputedBuffer", dim: int, loop_var: sympy.Symbol
) -> None:
    """Replace a counter-indexed Scatter by the same write at ``loop_var``.

    The replacement is what ``decompose_scan_to_while_loop`` emits for a stacked
    output: a Pointwise over the tile, stored through a view of the destination
    one tile further along ``dim`` per trip.
    """
    from torch._inductor import ir

    from torch_spyre._inductor.pass_utils import replace_computed_buffer_body

    body_graph = while_op.body_subgraph.graph
    scatter = op.data
    storage = op.layout.target
    if isinstance(storage, ir.TensorBox):
        storage = storage.data
    dest = op.layout.real_layout()
    tile = ir.ReinterpretView(
        data=storage,
        layout=ir.FixedLayout(
            dest.device,
            dest.dtype,
            list(scatter.ranges),
            list(dest.stride),
            dest.offset + loop_var * scatter.ranges[dim] * dest.stride[dim],
        ),
    )
    pointwise = ir.Pointwise(
        device=scatter.device,
        dtype=scatter.dtype,
        inner_fn=scatter.inner_fn,
        ranges=list(scatter.ranges),
    )
    with V.set_graph_handler(body_graph):
        new_op = replace_computed_buffer_body(
            op,
            pointwise,
            body_graph.operations,
            pass_name="splice_while_loops",
            reason="write the out_dim=int tile at the loop variable",
        )
        new_op.layout = ir.MutationLayoutSHOULDREMOVE(tile)


def _lower_counter_indexed_writes(
    while_op: "ir.WhileLoop", loop_var: sympy.Symbol, trip_count: sympy.Expr
) -> str | None:
    """Lower each ``out_dim=int`` write as a tile-advancing write, or say why not.

    ``for_each_tile(out=..., out_dim=int)`` writes step ``i``'s tile at the
    position its step counter holds, a carry read as a runtime index, which the
    indirect-access path cannot index by. The counter starts at 0 and steps by 1,
    like the loop's own counter, so it equals ``loop_var``: the write becomes the
    one at ``loop_var``. Returns None once every such write is rewritten.
    """
    for op, carries in _counter_indexed_writes(while_op):
        dim, failure = (
            _counter_write_dim(while_op, op, carries[0], trip_count)
            if len(carries) == 1
            else (None, f"its position reads several carries {carries}")
        )
        if dim is None:
            return (
                f"{op.get_name()} writes {op.layout.get_buffer().get_name()} at a "
                f"position read from a carry, and {failure}"
            )
        _write_at_loop_var(while_op, op, dim, loop_var)
    return None


def _body_loop_var(while_op: "ir.WhileLoop") -> sympy.Symbol | None:
    """Find the real per-iteration index symbol the spliced body already uses.

    for_each_tile's frontend always carries the trip counter as
    carried_inputs[0] (see for_each_tile.py's _step_counter/count_mode
    logic), so the body subgraph's own first graph input is that same carry
    positionally. decompose_scan_to_while_loop's body lowers each tile's
    scan-index arithmetic to a leading DynamicScalar op that reads that
    first placeholder (via ops.load/.item()) and defines a fresh unbacked
    symbol (e.g. ``u0``); every tiled op's real index expressions
    (ExternKernelOut offsets, ComputedBuffer write indices, ...) are then
    written in terms of that symbol -- confirmed against a live compiled
    graph for both split_m_fn (map mode) and split_k_fn (carry mode).

    _stamp_direct_loop_info's loop_var parameter must be exactly this
    symbol: lookup_marker_dim/coarse_tile.py's op_out_coords/
    reduction_loop_vars resolve loop_var by searching for it inside an
    op's own index expressions, so a freshly-minted, disconnected
    sympy.Symbol would never resolve and every op would land with empty
    tiled dims.

    Returns None if the body subgraph does not have this exact shape (no
    DynamicScalar reading the first placeholder), signaling the caller to
    decline rather than stamp loop_member nothing will ever resolve against.
    """
    from torch._inductor import ir

    body_subgraph = getattr(while_op, "body_subgraph", None)
    body_graph = getattr(body_subgraph, "graph", None) if body_subgraph else None
    if body_graph is None:
        return None

    graph_inputs = getattr(body_graph, "graph_inputs", None)
    if not graph_inputs:
        return None
    first_placeholder = next(iter(graph_inputs), None)
    if first_placeholder is None:
        return None

    for op in getattr(body_graph, "operations", None) or ():
        if not isinstance(op, ir.DynamicScalar):
            continue
        defs = op.get_unbacked_symbol_defs()
        if len(defs) != 1:
            continue
        inputs = getattr(op, "inputs", None) or []
        input_names = [i.get_name() for i in inputs if hasattr(i, "get_name")]
        if input_names == [first_placeholder]:
            return next(iter(defs))
    return None


_MARKER_MAPS: dict[int, dict[tuple[str, "Dep"], int]] = {}
"""Per-compile marker-map registry, keyed by id(operations).

splice_while_loops edits graph.operations in place (through the loop_node
helpers), so every loop's map, sibling or nested, merges under the one key
lookup_marker_dim reads: the live list's. A pass that put a new list in
graph.operations here would strand the maps recorded before it.

NOT safe to let outlive one compile: CPython aggressively reuses a freed
list's id, so a stale entry left behind by a prior compile can collide
with -- and be silently mistaken for -- a live compile's own entry sharing
the same buffer-name/dep-shape key. clear_marker_maps() must be called once
per compile, before _consume_tile_dim_markers runs, to guarantee this never
happens -- passes.py's per-compile pipeline entry point does this, alongside
the analogous reset_provenance_warnings() call, for the same "each compile
starts from a clean slate" reason.
"""


def clear_marker_maps() -> None:
    """Discard every entry in the module-level _MARKER_MAPS registry.

    Must be called exactly once per compile, before _consume_tile_dim_markers
    runs for that compile (passes.py's per-compile pipeline __call__ does
    this). See _MARKER_MAPS's own docstring for why skipping this is unsafe,
    not just leaky: id(operations) can be reused by CPython for an unrelated
    later compile's operations list, letting that later compile silently
    resolve against a dead compile's stale entry instead of raising or
    returning None.
    """
    _MARKER_MAPS.clear()


def _stacking_carry_indices(
    while_op: "ir.WhileLoop",
    loop_var: sympy.Symbol,
    trip_count: "sympy.Expr | int | None" = None,
) -> frozenset[int]:
    """Which carry positions are ``scan``-``ys`` stacking carries, not accumulators.

    ``for_each_tile``'s map mode has no user carry at all: ``scan`` requires
    one, so the frontend threads a step counter as the carry and puts the
    per-tile output in ``ys`` (see for_each_tile.py's ``map_mode`` branch and
    ``_stacked_to_full``). ``decompose_scan_to_while_loop`` then materializes
    that ``ys`` accumulation as ANOTHER ``carried_inputs`` entry, so at the
    ``ir.WhileLoop`` level it is positionally indistinguishable from a real
    accumulator carry -- yet it needs the opposite treatment (see
    while_loop_bridge.py's ``CarryBinding.stacking``).

    The distinguishing evidence, taken from the IR rather than from the
    frontend's own metadata (which does not survive to this point):

    1. The body does not compute a new value for this carry position -- its
       ``body_output`` IS the body's own placeholder for it, threaded
       through unchanged. A real accumulator's ``body_output`` is a
       different, op-produced buffer (``split_k_fn``: ``buf6``, its own
       ``acc + x @ y`` result).
    2. Some body op nonetheless WRITES it, in place, through a
       ``MutationLayoutSHOULDREMOVE`` whose target is a view of that
       placeholder -- so the carry is not merely a read-only pass-through
       leaf (``split_m_fn``'s X ``xs`` leaf is exactly that, and must NOT be
       folded).
    3. That write's per-iteration position depends on ``loop_var``: the
       target view's own offset mentions it. This is what makes it a stack
       of tiles rather than one whole-buffer overwrite, and it is the fact
       the fold arithmetic relies on. EXCEPT when ``trip_count == 1``: a
       single-trip loop's write offset has only one possible value, so
       Inductor's own symbolic simplification legitimately drops
       ``loop_var`` from it entirely, leaving offset=0 rather than an
       expression mentioning ``loop_var``. Treat that case as
       satisfying evidence 3 too, rather than falling through to the
       pass-through-leaf classification -- ``fold_stacked_carry_layout``
       already documents and handles this same trip_count=1 degeneracy on
       the fold-arithmetic side (its ``size[1] == 1`` branch), so detection
       must recognize the same shape or the fold never runs at all.

    Requiring all three keeps every other carry shape -- accumulator,
    read-only pass-through leaf, scalar step counter -- on the pre-existing
    path untouched.
    """
    from torch._inductor import ir
    from torch._inductor.ir import MutableBox

    body_graph = while_op.body_subgraph.graph
    placeholder_names = list(body_graph.graph_inputs.keys())
    body_outputs = body_graph.graph_outputs

    single_trip = (
        trip_count is not None and sympy.simplify(sympy.sympify(trip_count) - 1) == 0
    )

    # Placeholders written in place, per iteration, at a loop_var-dependent
    # offset (evidence 2 + 3).
    tile_written: set[str] = set()
    for op in body_graph.operations:
        layout = getattr(op, "layout", None)
        if not isinstance(layout, ir.MutationLayoutSHOULDREMOVE):
            continue
        target = layout.target
        while isinstance(target, MutableBox):
            target = target.data
        target_layout = getattr(target, "layout", None)
        if target_layout is None:
            continue
        offset = sympy.sympify(getattr(target_layout, "offset", 0))
        if loop_var not in offset.free_symbols and not single_trip:
            continue
        name = getattr(layout.get_buffer(), "get_name", lambda: None)()
        if name is not None:
            tile_written.add(name)

    stacking: set[int] = set()
    for i, placeholder_name in enumerate(placeholder_names):
        if i >= len(body_outputs):
            break
        out_name = getattr(body_outputs[i], "get_name", lambda: None)()
        if out_name != placeholder_name:  # evidence 1
            continue
        if placeholder_name in tile_written:
            stacking.add(i)
    return frozenset(stacking)


def _marker_dim(op: "ir.Operation") -> "int | None":
    """Return op's tile_marker_dim if it carries one, else None.

    lower_tile_dim_marker (lowering.py) stamps ``tile_marker_dim`` directly
    on the realized ``ComputedBuffer`` -- ``pw.data.data`` there, where
    ``pw`` is the ``TensorBox`` it returns, ``pw.data`` its ``StorageBox``,
    and ``pw.data.data`` the ``ComputedBuffer`` that ends up as this exact
    ``op`` object in ``graph.operations``/``group_ops``. So the attribute
    lives on ``op`` itself, not on ``op.data`` (``op.data`` is one level
    deeper still -- the ``Pointwise``/``Reduction`` IR expression node, which
    never carries it).
    """
    return getattr(op, "tile_marker_dim", None)


class MarkerResolution(enum.Enum):
    """How _consume_tile_dim_markers resolved one tile_dim_marker op.

    INLINE_ERASED: every one of the marker's consumers is a ComputedBuffer
    (or was inlined into one) -- the marker's transform was fused directly
    into each such consumer's inner_fn and the marker op was removed from
    both operations and group_ops.

    STAR_DEP_KEPT: at least one of the marker's consumers reaches it via a
    StarDep, not an ordinary MemoryDep -- the marker cannot be fused away
    and stays live as a real, addressable buffer (see
    _consume_tile_dim_markers's own comment on why removing it from
    operations would break coarse_tile.py's _validate_contiguous
    gapless-block invariant), even if other consumers of the same marker
    were inlined.

    MUTATED_KEPT: some OTHER op in the group mutates the marker's own
    buffer in place (e.g. an index_copy_/Scatter write into the exact tile
    this marker reads), so inlining would substitute the marker's
    pre-mutation input and silently discard that write. Like STAR_DEP_KEPT,
    the marker stays live and every consumer's existing read is left as is,
    so Inductor's own mutation ordering (not this pass) makes it observe
    the write (#6412).
    """

    INLINE_ERASED = "inline_erased"
    STAR_DEP_KEPT = "star_dep_kept"
    MUTATED_KEPT = "mutated_kept"


def _marker_resolution(op: "ir.Operation") -> "MarkerResolution | None":
    """Return op's tile_marker_resolution if it carries one, else None.

    Stamped by _consume_tile_dim_markers at the same branch point that
    decides whether to erase the marker from operations (INLINE_ERASED) or
    keep it materialized (STAR_DEP_KEPT). Like tile_marker_dim, this lives
    as a plain attribute on the op itself, not on op.data.
    """
    return getattr(op, "tile_marker_resolution", None)


def _marker_axis_is_consumed(axis_coords: "list[sympy.Expr] | None") -> bool:
    """True iff the marker's tiled-axis load-site coordinate is consumed at the consumer.

    True iff the captured coordinate(s) are non-empty and carry no free symbols at
    all (all pure constants) -- stricter than "no iteration variable", so a
    dynamic-size symbol conservatively keeps the existing resolution path. A
    surviving tiled coordinate always carries a free symbol (d0/i0/q0/...), so it is
    never misclassified. A kept size-1 tiled axis is classified consumed: harmless,
    it cannot be split and the per-trip advance still comes from
    the index.
    """
    if not axis_coords:
        return False
    return all(not c.free_symbols for c in axis_coords)


def _delinearize_index(
    index: sympy.Expr, size, stride, offset, *, fold_into_any_dim: bool = False
) -> list[sympy.Expr]:
    """Invert a FixedLayout-style flat index back into per-dim coordinates.

    ``ops.load(name, index)`` receives ``index`` already flattened by the
    loaded buffer's own indexer into ``sum(idx[i] * stride[i]) + offset``;
    this undoes that. Every per-dim loop-index symbol appears in exactly
    one additive term (the same one-symbol-per-term linearity every
    coordinate-recovery helper in this package already assumes), usually
    with coefficient ``stride[i]``, so dividing each matched term by its
    own stride recovers ``idx[i]`` directly; a size-1 dim contributes no
    term, so its coordinate is simply 0. A coefficient can also be a
    multiple of a stride: a reduction variable flattened through a
    contiguous reshape of the marker enters as ``512*d2`` against the
    marker's dim stride 64 (issue #6407). Such a term is folded into the
    dim with the largest stride, which must divide it (``8*d2``). With
    ``fold_into_any_dim`` -- the caller composes the coordinates through
    these same strides, so any exact split gives the same address -- it is
    folded into the largest stride that divides it, which may be an inner
    dim's and leave that coordinate out of range.

    A dim's coordinate can also be a compile-time-constant integer rather
    than a loop-index symbol -- e.g. an unrolled Python-level ``t[j]``
    select. ``sympy.expand`` folds such a term into a bare integer, so
    ``.coeff(stride[i])`` can't find it: ``Expr.coeff(n)`` for a plain
    integer ``n`` only recognizes an explicit multiplicative term, e.g.
    ``(16384).coeff(8192)`` is ``0``, not ``2``. Left unguarded, every such
    dim would recover coordinate 0 regardless of its true value (issue
    #5311: ``t[1][j]`` for ``j >= 2`` read ``t[1][0]``'s data instead).
    Only dims with no surviving free symbol need their constant decomposed
    separately -- peeled apart in decreasing-stride order, the same
    mixed-radix approach ``tile.py``'s ``compute_tile_offset`` uses.

    A dim's coordinate can also combine a loop-index symbol AND a
    compile-time constant together: a tile body's own offset slice along a
    dimension that stays symbolic -- e.g. the upper half of
    ``t.chunk(2, dim=-1)`` reads column ``d1 + 12800`` -- adds a same-dim
    constant on top of the loop symbol (issue #6329). The mixed-radix
    peeling above runs across every live dim, not just symbol-free ones, so
    such a dim's digit is added onto its already-matched symbol instead of
    only ever being assigned a bare digit; a dim needing no part of the
    constant simply gets digit 0 added, so a symbol-only dim decomposes the
    same way as before. A large enough digit can land on a dim with a
    LARGER stride than the one its constant conceptually "belongs to" --
    e.g. a dim-2 constant big enough to carry into dim-1's stride -- which
    is exactly the same mixed-radix carry a dense index already relies on
    (digit 2 of 37, base 10, carries into digit 1); it is not a new kind of
    answer, just the same peeling reaching one dim further than before.

    Landing a nonzero digit onto a dim that already carries a symbol is
    gated on ``fold_into_any_dim`` -- the same gate the coeff-multiple-of-
    stride fold below already uses, and for the same reason. The one call
    site (``_InlineMarkerHandler.load``) only guarantees that ``index`` is
    a genuine Inductor load-site index into a buffer shaped exactly like
    ``size``/``stride``/``offset``, which by Inductor's own indexing
    invariant keeps the FLAT index in bounds for every concrete value the
    symbol takes -- it says nothing about any one per-dim coordinate, which
    is simply whatever split this function happens to produce. So the
    combined symbol-plus-digit coordinate can carry past its own dim's
    size for some values the symbol takes, the same way an inner dim can
    overflow in the coeff-multiple-of-stride fold below (e.g. ``128*r``
    into ``[2, 4, 64]`` gives ``b + 2*r``, up to 7). That is harmless only
    when the caller recomposes the coordinates through the marker's own
    strides afterward -- every exact split then sums back to the same flat
    address regardless of any one coordinate's range -- which is exactly
    what ``fold_into_any_dim`` (``_reads_at_own_strides``) establishes for
    this call site. Without it, this function refuses rather than hand
    back a coordinate whose range nothing here can vouch for. A digit
    landing on a dim with no symbol match is unaffected by this gate: its
    own value is fully bounds-checked below (``digit >= size[i]``), so it
    is sound regardless of ``fold_into_any_dim`` -- the same way the
    pre-existing symbol-only branch's coordinate was never bounds-checked
    either and did not need to be.

    Raises ``AssertionError`` if two dims share a non-zero stride, if the
    constant portion doesn't decompose evenly across the live dims, if
    a recovered digit is out of bounds for its dim's size, if a nonzero
    digit would land on a dim that already carries a symbol while
    ``fold_into_any_dim`` is false, or if a leftover symbolic term is not
    an integer multiple of a single symbol or its coefficient is not a
    multiple of a stride it may be folded into -- all of which indicate
    the one-symbol/one-stride-per-term assumption above doesn't hold for
    this index, or that combining a digit with a symbol on the same dim
    is not safe for this caller.
    """
    remaining = sympy.expand(index - offset)
    free_syms = remaining.free_symbols
    # The portion of `remaining` not tied to any loop-index symbol: every
    # constant-coordinate dim's own contribution lives somewhere in here.
    const_total_expr = remaining.xreplace({s: sympy.S.Zero for s in free_syms})
    if not const_total_expr.is_Integer:
        raise AssertionError(
            f"_delinearize_index: constant portion of index {index!r} "
            f"(offset {offset!r}) is {const_total_expr!r}, not an integer; "
            "cannot decompose it into per-dim coordinates."
        )
    const_total = int(const_total_expr)
    symbolic_remaining = sympy.expand(remaining - const_total)

    coords: list[sympy.Expr | None] = []
    seen_strides: dict[sympy.Expr, int] = {}
    live_dims: list[int] = []
    for i, (sz, st) in enumerate(zip(size, stride)):
        if sz == 1:
            coords.append(sympy.Integer(0))
            continue
        if st != 0 and st in seen_strides:
            raise AssertionError(
                f"_delinearize_index: dims {seen_strides[st]} and {i} both "
                f"have stride {st!r} (sizes {size!r}); cannot recover "
                "distinct coordinates for both from a single flattened "
                "index without conflating them."
            )
        if st != 0:
            seen_strides[st] = i
        if st == 0:
            # A size>1 broadcast dim contributes no term to `remaining` and
            # its coordinate is always 0 -- special-cased because sympy's
            # `.coeff(0)` does not mean "coefficient of the constant term"
            # here, it returns the WHOLE expression unchanged.
            coords.append(sympy.Integer(0))
            continue
        live_dims.append(i)
        sym_coeff = symbolic_remaining.coeff(st)
        if sym_coeff != 0:
            coords.append(sym_coeff)
        else:
            # No surviving symbol carries this dim's stride: either it is
            # genuinely absent (coordinate 0) or its coordinate is a literal
            # constant folded into const_total above. Resolved below by
            # peeling const_total apart from the largest stride down.
            coords.append(None)

    # Peel const_total apart across every live dim, largest stride first --
    # not only the dims with no symbol match. A dim can carry a loop symbol
    # AND a same-dim compile-time offset together: the upper half of
    # `t.chunk(2, dim=-1)` inside a for_each_tile body reads column
    # `d1 + 12800`, a symbol plus a constant within the SAME marker
    # dimension, produced by the tile body's own slicing on top of the
    # marker's write index (issue #6329). A symbol-free dim absorbs its
    # digit outright, as before; a symbol-matched dim gets its digit added
    # on top of the symbol instead of only ever being assigned a bare
    # digit -- both are positions in the same mixed-radix decomposition
    # `tile.py`'s compute_tile_offset uses, just no longer restricted to
    # symbol-free dims. A dim that doesn't need any part of const_total
    # simply gets digit 0 added, so previously-passing cases decompose the
    # same way as before. Combining a NONZERO digit onto an already-matched
    # symbol is only in-bounds once composed through the marker's own
    # strides (see the docstring), so it requires fold_into_any_dim; a zero
    # digit changes nothing and is never gated.
    const_residual = const_total
    for i in sorted(live_dims, key=lambda d: stride[d], reverse=True):
        st = int(stride[i])
        digit, const_residual = divmod(const_residual, st)
        if digit < 0 or digit >= size[i]:
            raise AssertionError(
                f"_delinearize_index: recovered coordinate {digit} for dim "
                f"{i} is out of bounds for size {size[i]!r} (index "
                f"{index!r}, offset {offset!r}, const_total {const_total!r})."
            )
        existing_coord = coords[i]
        if digit != 0 and existing_coord is not None and not fold_into_any_dim:
            raise AssertionError(
                f"_delinearize_index: a compile-time offset of {digit} for "
                f"dim {i} would land on top of that dim's own loop symbol "
                f"{existing_coord!r} (index {index!r}, offset {offset!r}); "
                "combining them is only safe when the caller composes "
                "coordinates through the marker's own strides "
                "(fold_into_any_dim=True)."
            )
        coords[i] = (
            existing_coord if existing_coord is not None else sympy.Integer(0)
        ) + digit
    if const_residual != 0:
        raise AssertionError(
            f"_delinearize_index: {const_residual} left over after "
            f"decomposing the constant portion of index {index!r} (offset "
            f"{offset!r}) across dims {live_dims!r}; cannot recover "
            "distinct per-dim coordinates for this index."
        )
    assert all(c is not None for c in coords), (
        f"_delinearize_index: unresolved coordinate for index {index!r} "
        f"(size {size!r}, stride {stride!r}, offset {offset!r})"
    )

    # .coeff(st) only matches a term whose numeric factor is exactly st, so
    # a term at a multiple of a stride (512*d2 against 64) is still missing
    # from coords here. The largest-stride dim can take it: in a dense layout
    # a valid flat index keeps that coordinate below its size whatever the
    # loop variables' ranges, which the ops handler never receives. An inner
    # dim can overflow (128*r into [2, 4, 64] gives b + 2*r, up to 7). That
    # only matters if the caller composes the coordinates through other
    # strides, so an inner dim takes a term only with fold_into_any_dim.
    recovered = sum(
        (coords[i] * stride[i] for i in range(len(coords)) if stride[i] != 0),
        sympy.S.Zero,
    )
    leftover = sympy.expand(remaining - recovered)
    if leftover == 0:
        # S.Zero.as_ordered_terms() is [0], which would raise below for a
        # layout with no foldable dim (all size-1 or broadcast).
        return coords
    live = [i for i in range(len(coords)) if stride[i] != 0 and size[i] != 1]
    if not fold_into_any_dim:
        # A symbolic stride hides which dim has the largest one.
        live = (
            [max(live, key=lambda i: int(stride[i]))]
            if live and all(sympy.sympify(stride[i]).is_Integer for i in live)
            else []
        )
    for term in leftover.as_ordered_terms():
        coeff = term.as_coeff_Mul()[0]
        # Only an integer times one bare symbol is folded. A product like
        # 512*s0*d2 is a coordinate only if s0 is a size, which nothing here
        # can tell, so it raises instead.
        if not (coeff.is_Integer and (term / coeff).is_Symbol):
            raise AssertionError(
                f"_delinearize_index: leftover term {term!r} of index "
                f"{index!r} is not an integer multiple of a single symbol "
                f"(size {size!r}, stride {stride!r}, offset {offset!r}); "
                "cannot fold it into a dim coordinate."
            )
        eligible = [i for i in live if coeff % stride[i] == 0]
        if not eligible:
            raise AssertionError(
                f"_delinearize_index: term {term!r} of index {index!r} is "
                f"not a multiple of a stride it may be folded into (size "
                f"{size!r}, stride {stride!r}, offset {offset!r}); an inner "
                "dim could put that coordinate out of bounds."
            )
        best = max(eligible, key=lambda i: stride[i])
        coords[best] = coords[best] + term / stride[best]
    return coords


@functools.lru_cache(maxsize=1024)
def _reads_at_own_strides(read_index, var_names, size, stride) -> bool:
    """True iff a marker reads its input at its own layout strides.

    Then composing the consumer's coordinates into the marker's read gives
    the consumer's flat index plus a var-free offset, so every exact split of
    that index across the marker's dims, in range or not, reads the same
    element. ``var_names`` align with the non-size-1 dims, as in
    ``_InlineMarkerHandler.load``.
    """
    strides = [st for sz, st in zip(size, stride) if sz != 1]
    if len(strides) != len(var_names):
        return False
    linear = sum((v * st for v, st in zip(var_names, strides)), sympy.S.Zero)
    rest = sympy.expand(read_index - linear)
    return not (rest.free_symbols & set(var_names))


def _marker_substitution(
    marker_op: "ir.Operation",
) -> tuple[str, sympy.Expr, tuple[sympy.Symbol, ...], tuple[sympy.Expr, ...]]:
    """Get (marker's own input name, marker's own read index expr, var_names, size).

    The marker's ``inner_fn`` (``lower_tile_dim_marker``, lowering.py) is
    always exactly ``return loader(index)`` -- a single load of the
    marker's own upstream input at some index that is generally NOT the
    identity (it can carry an extra per-iteration advance term, e.g.
    ``+ 24*u0``). Rather than re-executing that ``inner_fn`` live (which
    would replay a stale FX ``Proxy``/``OpsValue`` captured from whatever
    trace built the marker in the first place -- crashing
    (``LightTracer.create_arg`` raises ``NotImplementedError`` on the
    leaked ``OpsValue``) or silently reusing the wrong graph node when
    spliced into a different consumer's live retrace), extract the
    marker's own read as a pure symbolic expression via
    ``get_read_writes()`` and let the caller substitute into it -- the same
    "index expressions are symbolic, substitute don't re-execute"
    discipline this module and ``coarse_tile.py`` already follow
    everywhere else (see AGENTS.md's "wrap, never reconstruct").

    Returns the marker's own single MemoryDep read's ``(name, index)``,
    where ``index`` is expressed in terms of the marker's own WRITE dep's
    ``var_names`` (its own output-coordinate symbols, ``d0, d1, ...`` in
    positional order) -- the caller substitutes its own load-site
    coordinates for those symbols positionally. Also returns that same
    WRITE dep's own ``size``, positionally aligned with ``var_names``: both
    have size-1 dims already squeezed out by Inductor's
    ``index_vars_squeeze``/canonicalize machinery, so the caller can use
    ``size`` to tell which of the marker's *layout* dims (``_InlineMarkerHandler``'s
    own ``self._size``, which does NOT have size-1 dims squeezed out) a
    given ``var_names`` entry actually corresponds to.
    """
    from torch._inductor.dependencies import MemoryDep

    rw = marker_op.get_read_writes()
    write_deps = [d for d in rw.writes if isinstance(d, MemoryDep)]
    read_deps = [d for d in rw.reads if isinstance(d, MemoryDep)]
    if len(write_deps) != 1 or len(read_deps) != 1:
        raise AssertionError(
            f"tile_dim_marker op {marker_op.get_name()!r} has "
            f"{len(write_deps)} MemoryDep writes and {len(read_deps)} "
            "MemoryDep reads; expected exactly 1 of each to inline its "
            "body into a consumer."
        )
    write_dep, read_dep = write_deps[0], read_deps[0]
    return read_dep.name, read_dep.index, write_dep.var_names, write_dep.size


def _host_layout_key(node: Any) -> "tuple | None":
    """Host size/stride/offset of ``node``'s layout, or None if it has none.

    A node with no layout (a ``TorchBindObject``, or a ``Buffer`` whose output
    spec is not a ``Layout``) has no key, so its marker is not cached. Any other
    error from ``get_layout`` propagates.
    """
    get_layout = getattr(node, "get_layout", None)
    if get_layout is None:
        return None
    try:
        layout = get_layout()
    except NotImplementedError:
        return None
    return (tuple(layout.size), tuple(layout.stride), layout.offset)


def _buffer_host_layout_key(name: str) -> "tuple | None":
    """``_host_layout_key`` of the current graph's buffer ``name``, or None."""
    graph = V.graph
    if not hasattr(graph, "try_get_buffer"):  # no graph installed
        return None
    buf = graph.try_get_buffer(name)
    return None if buf is None else _host_layout_key(buf)


def _cached_marker_substitution(
    marker_op: "ir.Operation",
) -> tuple[str, sympy.Expr, tuple[sympy.Symbol, ...], tuple[sympy.Expr, ...]]:
    """``_marker_substitution`` cached on the marker.

    ``_InlineMarkerHandler`` is built on every trace of an inlined consumer's
    ``inner_fn``, and each trace would otherwise re-extract the erased marker's
    read/writes. The entry is reused only while what the extraction depends on
    is unchanged: the marker's body object and ``inner_fn`` (a pass patches
    ``inner_fn`` in place), its ``ranges`` (its write var names and size), its
    host layout (its write index), and its input's host layout (its read index).
    """
    data = getattr(marker_op, "data", None)
    inner_fn = getattr(data, "inner_fn", None)
    layout_key = _host_layout_key(marker_op)
    marker_key = (
        None if layout_key is None else (layout_key, tuple(getattr(data, "ranges", ())))
    )
    cached = marker_op.__dict__.get("_ts_marker_substitution")
    if cached is not None:
        cached_data, cached_inner_fn, cached_keys, result = cached
        input_key = _buffer_host_layout_key(result[0])
        if (
            cached_data is data
            and cached_inner_fn is inner_fn
            and cached_keys == (marker_key, input_key)
            and input_key is not None
        ):
            return result
    result = _marker_substitution(marker_op)
    input_key = _buffer_host_layout_key(result[0])
    if marker_key is not None and input_key is not None:
        marker_op.__dict__["_ts_marker_substitution"] = (
            data,
            inner_fn,
            (marker_key, input_key),
            result,
        )
    return result


class _InlineMarkerHandler(WrapperHandler):
    """Intercept a load of one erased tile_dim_marker, inlining its own body.

    A plain name-swap (``pass_utils.NameSwapHandler``, via
    ``redirect_computed_buffer_reads``) is wrong here: it rewrites
    ``load(marker_name, index)`` to ``load(marker_input_name, index)``,
    reusing the CONSUMER's own (already-flattened) index expression
    unchanged. That index was computed by flattening the CONSUMER's
    coordinate list through the MARKER's OWN layout indexer (e.g. index
    ``12*d0 + d2`` into the marker's own ``[2, 12]``-shaped write) -- it is
    not, and must not be reused as, an index into the marker's raw,
    unsliced INPUT (e.g. ``arg0_1``, the whole per-trip-invariant operand,
    whose corresponding read is ``12*d0 + d1 + 24*u0`` -- note the extra
    ``+ 24*u0`` term the marker's own body contributes, encoding exactly the
    per-iteration tile offset _hint_ranges_pos/lookup_marker_dim need to
    see). Swapping only the name and keeping the consumer's own flat index
    silently drops that offset term entirely -- every trip reads the SAME
    window of the underlying tensor instead of advancing, a silent
    wrong-answer bug rather than a crash.

    The correct erasure substitutes the CONSUMER's own load-site index
    (delinearized back into per-dim coordinates by ``_delinearize_index``,
    since ``ops.load`` always hands us an already-flattened single
    expression, not the coordinate list the marker's own index is
    parameterized by) for the marker's own output-coordinate symbols
    inside the marker's own read-index expression (``_marker_substitution``)
    -- a pure sympy substitution, never a live re-execution of the
    marker's ``inner_fn`` (see ``_marker_substitution``'s docstring for why
    that would be wrong). This keeps the "wrap, never reconstruct"
    convention (AGENTS.md, issue #2797): the marker's ORIGINAL index
    expression is reused verbatim, never re-derived by hand -- only the
    free variables are substituted, exactly as any other index-composition
    in this codebase already does.
    """

    def __init__(
        self, inner, marker_name: str, marker_op: "ir.Operation", capture=None
    ):
        super().__init__(inner)
        self._marker_name = marker_name
        # Marker operand's tiled axis + a one-shot collector for the load-site
        # coordinate along it (feeds the consumed-axis classification).
        self._marker_dim = _marker_dim(marker_op)
        self._capture = capture
        layout = marker_op.layout
        self._size = layout.size
        self._stride = layout.stride
        self._offset = layout.offset
        (
            self._marker_input_name,
            self._marker_read_index,
            self._marker_var_names,
            self._marker_write_size,
        ) = _cached_marker_substitution(marker_op)

    def load(self, name, index):
        if name == self._marker_name:
            coords = _delinearize_index(
                index,
                self._size,
                self._stride,
                self._offset,
                fold_into_any_dim=_reads_at_own_strides(
                    self._marker_read_index,
                    tuple(self._marker_var_names),
                    tuple(self._size),
                    tuple(self._stride),
                ),
            )
            if (
                self._capture is not None
                and self._marker_dim is not None
                and 0 <= self._marker_dim < len(coords)
            ):
                # Key by the consumer load-site index and REPLACE, so a
                # re-evaluated inner_fn yields one record per distinct read rather
                # than accumulating. The coordinate is in the marker's own
                # unsqueezed axes: a pure constant means the axis was consumed
                # (sliced base); a free symbol means genuine tiling.
                self._capture[index] = coords[self._marker_dim]
            # self._size (this handler's own layout.size) has NOT had size-1
            # dims squeezed out, but self._marker_var_names/
            # self._marker_write_size (from the marker's own WRITE dep) HAVE
            # -- Inductor's index_vars_squeeze/canonicalize already dropped
            # them. Zipping coords (one per self._size slot) directly against
            # var_names (one per squeezed slot) would silently misalign and
            # truncate the moment the two lists differ in length -- e.g. a
            # size-1 dim anywhere but the position(s) every current fixture
            # happens to put it at. Filter coords down to only the positions
            # whose size is not 1 before zipping, so the two lists are
            # positionally comparable by construction rather than by
            # coincidence of today's fixture shapes.
            non_unit_coords = [c for c, sz in zip(coords, self._size) if sz != 1]
            if len(non_unit_coords) != len(self._marker_var_names):
                raise AssertionError(
                    f"tile_dim_marker {self._marker_name!r}: "
                    f"{len(non_unit_coords)} non-size-1 load-site coordinates "
                    f"(from size {self._size!r}) but "
                    f"{len(self._marker_var_names)} marker var_names (from "
                    f"write size {self._marker_write_size!r}); cannot "
                    "substitute positionally."
                )
            subs = dict(zip(self._marker_var_names, non_unit_coords))
            # xreplace substitutes simultaneously, which is required: a
            # sequential substitution of {d0: d1, d1: d2} applied to
            # `d0 + 2*d1` yields `3*d1` instead of `d1 + 2*d2` whenever the
            # target set overlaps the source set, which a coordinate
            # permutation (e.g. a transposed tile read) does.
            composed = self._marker_read_index.xreplace(subs)
            return super().load(self._marker_input_name, composed)
        return super().load(name, index)


def _inline_marker_into_consumer(
    consumer_op: "ir.Operation",
    marker_op: "ir.Operation",
    operations: list["ir.Operation"] | OpsView,
) -> "tuple[ir.Operation, list[sympy.Expr]]":
    """Erase marker_op by inlining its body into consumer_op's load of it.

    See _InlineMarkerHandler for why a plain name-swap
    (pass_utils.redirect_computed_buffer_reads) is wrong for this case.
    Patches consumer_op.data.inner_fn in place (Loops is a frozen dataclass,
    hence object.__setattr__ -- same as redirect_computed_buffer_reads does),
    then delegates the reconstruct-and-swap-into-`operations` step to
    ``pass_utils.replace_computed_buffer_body``, which already performs
    exactly that (metadata copy, provenance, cache invalidation, mutation-
    target/nested-WhileLoop repointing) for a caller supplying a full new
    body object rather than a bare name map.

    Returns ``(new_consumer, axis_coords)``: the replacement buffer, and one
    captured tiled-axis coordinate per load site, in inlining order, so the
    caller can pair each with its own newly-inlined read and classify it
    individually (#6479's ``tile - tile[:1]``: one site stays tiled, the
    other is a constant). The one-shot collector is filled by materializing
    the new read/write info once, then closed (``capture`` rebound to None)
    so later re-evaluations of this long-lived inner_fn stop recording.
    """
    from torch._inductor.ir import Scatter
    from torch._inductor.virtualized import V

    from torch_spyre._inductor.pass_utils import (
        _invalidate_body_caches,
        invalidate_op_read_writes,
        replace_computed_buffer_body,
    )

    marker_name = marker_op.get_name()

    orig_inner = consumer_op.data.inner_fn
    capture: "dict | None" = {}

    def new_inner_fn(*args, _orig_inner=orig_inner):
        with V.set_ops_handler(
            _InlineMarkerHandler(V.ops, marker_name, marker_op, capture)
        ):
            return _orig_inner(*args)

    set_inner_fn(consumer_op.data, new_inner_fn)
    if isinstance(consumer_op.data, Scatter):
        orig_indexer = consumer_op.data.output_indexer

        def new_output_indexer(*args, _orig_indexer=orig_indexer):
            with V.set_ops_handler(
                _InlineMarkerHandler(V.ops, marker_name, marker_op, capture)
            ):
                return _orig_indexer(*args)

        object.__setattr__(consumer_op.data, "output_indexer", new_output_indexer)
    _invalidate_body_caches(consumer_op.data)
    # As in redirect_computed_buffer_reads: the replacement starts unmemoized,
    # but consumer_op already reads through the patched data.
    invalidate_op_read_writes(consumer_op)

    result = replace_computed_buffer_body(
        consumer_op,
        consumer_op.data,
        operations,
        pass_name="_consume_tile_dim_markers",
        reason=f"inline erased tile_dim_marker {marker_name!r} body",
    )
    # Fill the one-shot collector once (this evaluates the replacement body),
    # snapshot it, then close it by rebinding the closed-over `capture` to
    # None: later re-evaluations of this long-lived inner_fn pass None to the
    # handler. `capture` is keyed by each load site's own pre-substitution
    # index, so repeated evaluations within this one call REPLACE a given
    # site's entry in place rather than appending a duplicate (see
    # _InlineMarkerHandler.load) -- dict order is otherwise insertion order,
    # i.e. first-encounter order of each distinct load site.
    result.get_read_writes()
    # The guard is for the type checker: capture is typed `dict | None` because it is
    # rebound to None below, so it is always the {} bound above at this point.
    axis_coords = list(capture.values()) if capture is not None else []  # NOSONAR
    capture = None
    return result, axis_coords


def _consume_tile_dim_markers(
    group_ops: list["ir.Operation"],
    operations: list["ir.Operation"] | OpsView,
) -> dict[tuple[str, "Dep"], int]:
    """Find every tile_dim_marker-tagged op in group_ops, erase it, map its dim.

    For each marker op (an op whose realized ComputedBuffer carries
    tile_marker_dim -- see lowering.py's lower_tile_dim_marker): find every
    consuming use among group_ops, record (op.get_name(), dep) -> dim in
    the returned map for each one, then erase the marker and remove the
    marker op from `operations`.

    A marker can have more than one consuming use: e.g. torch.softmax's
    default decomposition (amax, sub, exp, sum, div) reads its input tensor
    directly from two sibling ops (amax and sub both read the
    pre-decomposition value, per torch._inductor.decomposition's aten
    softmax decomp), so a for_each_tile tile whose body calls softmax on
    the whole tile produces a marker read by two independent ComputedBuffer
    consumers rather than one op chained through another. Each consuming
    read is resolved independently -- inlining the
    marker's transform into each ComputedBuffer consumer in turn, or
    redirecting each StarDep-shaped consumer's reference -- and the marker
    itself is erased only once every consuming read has been resolved (see
    below on why any StarDep consumer forces STAR_DEP_KEPT for the whole
    marker, even when other consumers were inlined).

    A marker's consumer can hold its read in either of two shapes (both
    already handled elsewhere in this package for the analogous WAR-hazard
    carry-snapshot redirect -- see while_loop_bridge.py's
    ``_snapshot_carry_placeholder``, whose ``hasattr(reader, "data")``
    branch is the same test used below):

    - A ``ComputedBuffer`` consumer (has ``.data``, an inner_fn-backed
      Pointwise/Reduction/Scan/Sort body): the read surfaces as a
      ``MemoryDep`` named after the marker in ``get_read_writes().reads``.
      Erased via ``_inline_marker_into_consumer``, which wraps (never
      reconstructs, per AGENTS.md) the inner_fn with ``_InlineMarkerHandler``
      so every load of the marker re-issues the MARKER'S OWN inner_fn
      (``marker_op.data.make_loader()``) at the consumer's load-site index,
      rather than merely renaming past it. A plain name-swap
      (``pass_utils.redirect_computed_buffer_reads``/``NameSwapHandler``) is
      NOT used here: the marker's own body performs a genuine, non-identity
      per-iteration coordinate transform (the tile's slice offset -- e.g. an
      extra ``+ 24*u0`` advance term baked into the marker's own read index
      by ``lower_tile_dim_marker``), which a bare name-swap would silently
      drop, since ``NameSwapHandler.load`` passes the consumer's own index
      straight through unchanged. A plain rename produces silently wrong
      device-side numerics: every loop trip ends up reading the identical
      (tile-0-only) slice of the underlying tensor instead of advancing
      through it.
    - An ``InputsKernel``-family consumer (``ExternKernelOut``,
      ``FallbackKernel``, ``ConcatKernel``, ... -- no inner_fn, e.g. the CPU
      aten-fallback matmul for a for_each_tile tile read on a
      device-less/CPU fixture): the read surfaces as a ``StarDep`` (name
      only, no index/ranges) named after the marker, and is held as a
      direct Python object reference in the consumer's ``.inputs`` list (or
      ``.layout.target`` for a MutationLayoutSHOULDREMOVE write) rather than
      through any named load. Erased via
      ``while_loop_bridge._substitute_direct_input_refs``, which patches
      that reference in place to point at the marker's own input object
      instead -- the same helper (and the same object-identity-preserving
      unwrap-one-StorageBox-level care it documents) that
      ``_snapshot_carry_placeholder`` already relies on for this exact read
      shape.

    Zero consuming uses (of either shape) is an unrecognized shape and
    raises -- this pass runs on a freshly spliced body whose only consumers
    of a marker's output should be the op(s) for_each_tile's frontend wrote
    to read that tile, so no consumer at all means an assumption this
    module owns (see the module docstring) no longer holds and a silent
    guess would be worse than a loud failure. More than one StarDep-shaped
    consuming use also raises (see the dedicated check above) -- that shape
    (sibling for_each_tile loops sharing one outer tile, issue #4581) is not
    yet handled correctly, unlike multiple ComputedBuffer consuming uses.

    Must run before any hint synthesis -- callers of _hint_ranges_pos
    consult the module-level _MARKER_MAPS registry this function populates,
    and must see every marker already resolved and erased.

    Internally keyed by ``consumer_op.get_name()`` rather than
    ``consumer_op`` itself or ``id(consumer_op)``: ``ir.Operation``/
    ``ComputedBuffer`` are ``(unsafe_hash=False, eq=True)`` dataclasses, so
    Python sets their ``__hash__`` to ``None`` and they cannot be dict/set
    keys directly (see ``coarse_tile.py``'s ``plan: dict[int,
    LoopMember]`` docstring for the same, already-established
    convention in this codebase for using ``id()`` instead of the object).
    But ``id(op)`` itself is NOT safe here the way it is for that other
    convention's own single-pass, single-object lifetime: a *later*
    coarse-tiling sub-pass (e.g. ``_patch_consumers``) can rebuild this exact consumer
    AGAIN via ``replace_computed_buffer_body`` -- for a completely
    unrelated read of the same op -- minting a new object with a new
    ``id()`` before ``lookup_marker_dim`` is ever called from
    ``_hint_ranges_pos`` -- silently orphaning an otherwise-still-matching
    map entry keyed by the old ``id()``, even when the rebuild was for a
    completely unrelated read of the same op. ``op.get_name()`` (the
    buffer name) is what stays
    stable across such a reconstruction -- every rebuild-via-
    ``replace_computed_buffer_body`` site in this package (this one
    included) preserves the original name, and other Spyre metadata
    (the carry records' storage and update names, etc.) already keys by name
    for exactly this reason. The returned map is keyed by ``(op.get_name(), dep)`` --
    ``lookup_marker_dim`` (the map's only reader) recomputes ``op.get_name()``
    itself, so callers never need the key's ``str`` half spelled out
    explicitly. For a StarDep-shaped consumer the dep stored is the StarDep
    itself (not a MemoryDep) --
    lookup_marker_dim's own read-walk already iterates every read
    regardless of type when matching by identity/equality against the map,
    and only special-cases MemoryDep for the (inapplicable to StarDep,
    which has no index) reduction-coordinate check.
    """
    from torch._inductor.dependencies import MemoryDep, StarDep
    from torch._inductor.ir import MutableBox, MutationLayoutSHOULDREMOVE

    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.wsr.while_loop_bridge import (
        _substitute_direct_input_refs,
    )

    marker_map: dict[tuple[str, Dep], int] = {}
    group_op_ids = {id(op) for op in group_ops}

    # Every marker scans every op's reads, so trace each op once. An entry holds
    # its op, so the id cannot be reused while the entry lives; a consumer whose
    # inner_fn is patched in place is evicted below.
    read_writes_cache: dict[int, tuple[ir.Operation, ReadWrites]] = {}

    def read_writes(op: "ir.Operation") -> ReadWrites:
        entry = read_writes_cache.get(id(op))
        if entry is not None and entry[0] is op:
            return entry[1]
        rw = op.get_read_writes()
        read_writes_cache[id(op)] = (op, rw)
        return rw

    # Names of every buffer some op in group_ops mutates in place (see
    # MarkerResolution.MUTATED_KEPT, #6412). Raises rather than silently
    # skipping an unresolved target: skipping would fall through to the
    # unsafe inline-and-erase path below instead of failing loud.
    mutated_buffer_names: set[str] = set()
    for op in group_ops:
        layout = getattr(op, "layout", None)
        if not isinstance(layout, MutationLayoutSHOULDREMOVE):
            continue
        target = layout.target
        while isinstance(target, MutableBox):
            target = target.data
        target_name = getattr(target, "get_name", lambda: None)()
        if target_name is None:
            raise Unsupported(
                f"a for_each_tile group whose mutation target {target!r} on "
                f"{op.get_name()!r} cannot be resolved to a buffer name "
                "(unrecognized shape for the MUTATED_KEPT check, #6412)"
            )
        mutated_buffer_names.add(target_name)

    for marker_op in list(group_ops):
        dim = _marker_dim(marker_op)
        if dim is None:
            continue
        marker_name = marker_op.get_name()
        marker_is_mutated = marker_name in mutated_buffer_names

        consumers: list[tuple[ir.Operation, Dep]] = []
        # One `consumers` entry per op (`break` on the first matching read),
        # not per read: an op can load the same marker from more than one
        # site (issue #6479, e.g. `x @ x.T`), and inlining resolves every
        # site in one pass, so a second entry would re-inline an already-
        # replaced op. The stored dep is unused except on the StarDep
        # branch, which is name-only.
        for candidate in group_ops:
            # No `id(candidate) not in group_op_ids` check here: every
            # candidate iterated is, by construction, an element of
            # group_ops itself, so it is trivially always present in
            # group_op_ids (which this loop never mutates) -- that
            # disjunct could never be True and would only mislead a
            # future reader into thinking group_ops/group_op_ids can
            # desync mid-loop here. (group_op_ids IS mutated later in
            # this function, once a marker/consumer is actually erased
            # or replaced -- see below -- just not during this scan.)
            if candidate is marker_op:
                continue
            rw = read_writes(candidate)
            for dep in rw.reads:
                if isinstance(dep, (MemoryDep, StarDep)) and dep.name == marker_name:
                    consumers.append((candidate, dep))
                    break

        if len(consumers) == 0:
            raise AssertionError(
                f"tile_dim_marker op {marker_name!r} has 0 consuming reads "
                "within its spliced body; expected at least one. This is "
                "an unrecognized for_each_tile shape -- "
                "_consume_tile_dim_markers only knows how to erase a marker "
                "whose output is read by one or more downstream ops."
            )

        # More than one StarDep-shaped consumer of the SAME marker is a
        # distinct, still-unhandled shape from the multi-ComputedBuffer case
        # above (e.g. torch.softmax's amax/sub siblings): it arises when two
        # independent sibling for_each_tile loops (each lowering to its own
        # ir.WhileLoop) are both handed the same outer tile directly -- see
        # sibling_nested_fn/sibling_nested_stardep_fn in
        # for_each_tile_fixtures.py (issue #4581). Redirecting each StarDep
        # consumer's reference to marker_op independently (the StarDep branch
        # below) is only proven correct for a single such consumer; the
        # two-sibling-WhileLoop shape produces silently wrong numerics, not a
        # crash, if this guard is bypassed -- so this must keep raising
        # rather than silently accept a shape the resolution logic doesn't
        # actually handle correctly. Only count StarDep consumers here; multiple
        # ComputedBuffer consumers remain supported by the loop below.
        star_dep_consumer_count = sum(
            1 for consumer_op, _ in consumers if not hasattr(consumer_op, "data")
        )
        if star_dep_consumer_count > 1:
            raise AssertionError(
                f"tile_dim_marker op {marker_name!r} has "
                f"{star_dep_consumer_count} StarDep-shaped consuming reads "
                "within its spliced body; expected at most one. Multiple "
                "sibling for_each_tile loops consuming the same outer tile "
                "directly (issue #4581) are not yet supported -- see this "
                "function's docstring."
            )

        # ComputedBuffer has no plain `.inputs` list attribute (that
        # attribute belongs to the InputsKernel family -- FallbackKernel,
        # ConcatKernel, etc). A ComputedBuffer's own upstream reads instead
        # come from its inner_fn, surfaced via get_read_writes().reads. A
        # tile_dim_marker op has exactly one MemoryDep read (the tile it
        # marks).
        marker_reads = [
            dep for dep in read_writes(marker_op).reads if isinstance(dep, MemoryDep)
        ]
        if len(marker_reads) != 1:
            raise AssertionError(
                f"tile_dim_marker op {marker_name!r} has "
                f"{len(marker_reads)} MemoryDep reads; expected exactly 1 "
                "(the tile it marks)."
            )
        marker_input_name = marker_reads[0].name

        # A marker CAN have more than one consuming read: e.g.
        # torch.softmax's default decomposition (amax, sub, exp, sum, div)
        # reads its own input tensor directly from two sibling ops (amax
        # and sub both read the pre-decomposition placeholder), so a
        # for_each_tile tile whose body calls softmax on the whole, untiled
        # tile produces a marker with two independent ComputedBuffer
        # consumers rather than one op chained through another. Each
        # consuming read is
        # resolved independently below -- inlining the marker's transform
        # into each ComputedBuffer consumer in turn, or (for a StarDep
        # consumer) redirecting each such reference -- and the marker
        # itself is erased only once every consuming read has been
        # resolved.
        any_star_dep_consumer = False
        for consumer_op, consumer_dep in consumers:
            if marker_is_mutated:
                # Some other op in the group mutates marker_op's own buffer
                # in place (see mutated_buffer_names above /
                # MarkerResolution.MUTATED_KEPT) -- inlining would silently
                # substitute the marker's pre-mutation input for this read,
                # discarding that write. Leave the read exactly as it is,
                # whether it is a MemoryDep (ops.load(marker_name, ...)
                # already resolves correctly as long as marker_op stays a
                # live buffer) or a StarDep (no different from the existing
                # StarDep branch below, which this condition also implies
                # keeping materialized): no object reconstruction, no
                # re-pointing, nothing to patch.
                new_consumer = consumer_op
                new_deps = [consumer_dep]
                # No captured load-site coordinate when the marker is kept
                # materialized rather than inlined (same reasoning as the
                # StarDep branch below), so it is never classified consumed.
                consumed_flags = [False]
            elif hasattr(consumer_op, "data"):
                # A consumer can independently read marker_input_name BEFORE
                # inlining too -- e.g. a body op shaped like
                # `x @ tile_dim_marker(x)` reads the marker's own input
                # directly as one operand and through the marker as the
                # other. Snapshot those pre-existing reads so the check below
                # only requires exactly one NEW read of marker_input_name
                # (the ones _inline_marker_into_consumer just composed in),
                # not exactly that many in total.
                pre_inline_reads = [
                    d
                    for d in read_writes(consumer_op).reads
                    if isinstance(d, MemoryDep) and d.name == marker_input_name
                ]
                # Snapshot how many distinct load sites actually named the
                # MARKER itself before inlining, so the check below can
                # verify inlining resolved every one of them -- not just
                # that it resolved "at least one" -- catching a load site
                # silently dropped or coalesced by _inline_marker_into_consumer
                # (e.g. an unintended CSE of two structurally-different
                # load-site indices) as loudly as the zero-reads case.
                marker_load_sites = [
                    d
                    for d in read_writes(consumer_op).reads
                    if isinstance(d, MemoryDep) and d.name == marker_name
                ]
                new_consumer, axis_coords = _inline_marker_into_consumer(
                    consumer_op, marker_op, operations
                )
                # Its inner_fn now reads through the inlined marker.
                read_writes_cache.pop(id(consumer_op), None)
                # _inline_marker_into_consumer swaps `operations[op_idx]` in
                # place but returns a new object whose reads no longer include
                # `consumer_dep` at all -- the marker's own inner_fn (its
                # genuine per-iteration coordinate transform, e.g. an extra
                # `+ 24*u0` advance term) is now composed directly into the
                # consumer's read of `marker_input_name`, replacing the old,
                # marker-relative read. lookup_marker_dim looks up entries
                # keyed by the CURRENT read it finds on `op` at lookup time, so
                # the map must be keyed by that post-inline dep (the one now
                # naming `marker_input_name`, with the marker's own index
                # composed in), not by the stale pre-inline `consumer_dep`
                # (which named the marker itself and will never appear among
                # new_consumer's reads again).
                new_reads = [
                    d
                    for d in read_writes(new_consumer).reads
                    if isinstance(d, MemoryDep) and d.name == marker_input_name
                ]
                brand_new_reads = [d for d in new_reads if d not in pre_inline_reads]
                if len(brand_new_reads) != len(marker_load_sites):
                    raise AssertionError(
                        f"consumer {consumer_op.get_name()!r} read erased "
                        f"marker {marker_name!r} from {len(marker_load_sites)} "
                        f"load site(s) but inlining produced "
                        f"{len(brand_new_reads)} newly-inlined MemoryDep "
                        f"read(s) named {marker_input_name!r} (of "
                        f"{len(new_reads)} total, {len(pre_inline_reads)} "
                        "pre-existing); expected exactly one new read per "
                        f"original load site of erased marker {marker_name!r}."
                    )
                # One new MemoryDep per distinct load site (#6479, e.g.
                # `x @ x.T`), in the same order as axis_coords -- both come
                # from the one evaluation of the replacement body -- so
                # zipping pairs each read with its own coordinate below.
                new_deps = brand_new_reads
                if len(axis_coords) != len(new_deps):
                    raise AssertionError(
                        f"consumer {consumer_op.get_name()!r}: "
                        f"{len(axis_coords)} captured load-site coordinates "
                        f"but {len(new_deps)} newly-inlined reads for erased "
                        f"marker {marker_name!r}; cannot pair them to "
                        "classify each read's own consumed-ness."
                    )
                # Classified per load site, not as a per-op aggregate: a
                # mixed op's retained site (e.g. `tile - tile[:1]`'s plain
                # read) still enters marker_map even when another site on
                # the same op is consumed.
                consumed_flags = [
                    _marker_axis_is_consumed([coord]) for coord in axis_coords
                ]
            else:
                # StarDep-shaped consumer (ExternKernelOut/FallbackKernel/
                # ConcatKernel/... -- including a nested ir.WhileLoop, whose own
                # .carried_inputs/.additional_inputs are the read shape
                # _substitute_direct_input_refs's docstring calls its "fourth
                # read shape"): no inner_fn to wrap, so
                # redirect_computed_buffer_reads does not apply, and there is no
                # load index to compose the marker's own transform into the way
                # _inline_marker_into_consumer does for a ComputedBuffer
                # consumer above.
                #
                # The marker's own ComputedBuffer performs a genuine,
                # non-identity per-iteration coordinate transform (the tile's
                # slice/offset -- see lower_tile_dim_marker's docstring), the
                # same as for the ComputedBuffer-consumer branch above.
                # Pointing the consumer's reference at the marker's own
                # upstream input (marker_input_name) instead of at the
                # marker itself discards that transform entirely: every
                # consumer read then sees the raw, untiled operand with no
                # per-iteration offset at all -- on a nested for_each_tile
                # (map/map), the inner loop's captured outer-tile operand
                # stays pinned to outer trip 0's slice on every trip,
                # corrupting every outer iteration after the first. This is
                # Spyre-codegen-specific and stays invisible on CPU
                # eager/CPU Inductor, which never exercises a StarDep-shaped
                # nested-WhileLoop marker consumer's codegen.
                #
                # The correct erasure-equivalent for this read shape is to keep
                # the marker's ComputedBuffer materialized (never remove it from
                # group_ops/operations) and redirect the consumer's reference to
                # the marker ITSELF rather than to its upstream input --
                # equivalent in effect to _inline_marker_into_consumer's
                # per-load composition, just realized as a standalone buffer
                # instead of fused into the consumer's own body, since a
                # StarDep-shaped consumer has no body to fuse into. Only a
                # stale-by-identity, same-name reference (splice_while_loop's
                # own upstream passes can leave a consumer's direct object
                # reference pointing at an object that predates the marker's
                # final reconstruction, even though it already names the
                # marker correctly) needs patching at all --
                # _substitute_direct_input_refs's name-based resolve() is a
                # no-op for any reference that already points at marker_op by
                # identity, and safely repoints any reference that doesn't.
                _substitute_direct_input_refs([consumer_op], {marker_name: marker_op})
                # Edited in place; its read names do not change, but evict it
                # anyway so no later scan relies on that.
                read_writes_cache.pop(id(consumer_op), None)
                new_consumer = consumer_op
                # No object reconstruction happened (unlike the ComputedBuffer
                # branch) -- consumer_op's own identity is unchanged, and its
                # dep still names marker_name (the marker is not erased, so
                # nothing renamed it) -- unlike the erase-and-redirect path this
                # replaced, there is no post-substitution name change to
                # re-derive a new dep from.
                new_deps = [consumer_dep]
                # No captured load-site coordinate for a StarDep consumer
                # (no inner_fn to intercept a load within), so it is never
                # classified consumed.
                consumed_flags = [False]
                any_star_dep_consumer = True

            # Skip a consumed read: its `dim` names a marker axis that no longer
            # exists in that read, and recording it is what would let
            # lookup_marker_dim's coefficient coincidence mis-resolve it. A
            # retained read is still entered and still resolves, even when
            # another load site on the SAME op was consumed (e.g. `tile -
            # tile[:1]`).
            for new_dep, is_consumed in zip(new_deps, consumed_flags):
                if not is_consumed:
                    marker_map[(new_consumer.get_name(), new_dep)] = dim
            if id(consumer_op) in group_op_ids:
                group_op_ids.discard(id(consumer_op))
                group_op_ids.add(id(new_consumer))
                group_ops[group_ops.index(consumer_op)] = new_consumer

        # Only erase the marker once every consuming read has been resolved
        # above -- with multiple consumers, erasing after the first would
        # leave later consumers' MemoryDep/StarDep reads dangling (naming a
        # marker no longer present in `operations`).
        #
        # If the marker's own buffer is mutated elsewhere in the group, it
        # must stay materialized for every consumer's sake, the same way a
        # StarDep consumer forces it to -- see mutated_buffer_names and
        # MarkerResolution.MUTATED_KEPT above; marker_is_mutated being True
        # already routed every consumer through the keep-as-is branch, so
        # none of them were inlined to begin with. Checked before
        # any_star_dep_consumer only because it is the more specific reason
        # when both happen to hold; either alone is sufficient to keep.
        #
        # If ANY consumer reached the marker via a StarDep, the marker must
        # stay materialized for that consumer's sake (see the StarDep branch
        # above) -- even when OTHER consumers were ComputedBuffers and had
        # the marker's transform inlined into them directly. Erasing here
        # would only be safe if every consumer was inlined.
        if marker_is_mutated:
            marker_op.tile_marker_resolution = MarkerResolution.MUTATED_KEPT
        elif any_star_dep_consumer:
            marker_op.tile_marker_resolution = MarkerResolution.STAR_DEP_KEPT
        else:
            # Only the ComputedBuffer/inline branch actually fuses the
            # marker's transform into the consumer and erases the marker;
            # the StarDep branch below deliberately keeps marker_op alive
            # in BOTH group_ops and operations (see its comment) -- it must
            # still codegen as a real, addressable buffer for the StarDep
            # consumer to read, and _validate_contiguous (coarse_tile.py)
            # requires every group's ops to occupy a gapless block of
            # `operations`, so removing it from `operations` while keeping
            # it out of `group_ops` breaks that contiguity check for any
            # group whose block the marker sits inside. Passes that must not treat a
            # surviving marker as an ordinary tile op instead guard on
            # `_marker_dim(op) is not None` individually -- or, where the finer INLINE_ERASED/STAR_DEP_KEPT distinction
            # matters, on `_marker_resolution(op)`.
            # TODO(PR #7345 follow-up): migrate this multi-consumer INLINE_ERASED
            # marker removal once remove_buffer_op supports multiple takeovers.
            marker_op.tile_marker_resolution = MarkerResolution.INLINE_ERASED
            remove_op(operations, marker_op)
            if marker_op in group_ops:
                group_ops.remove(marker_op)
            group_op_ids.discard(id(marker_op))

    _MARKER_MAPS.setdefault(storage_id(operations), {}).update(marker_map)
    return marker_map


def lookup_marker_dim(
    op: "ir.Operation", loop_var: sympy.Symbol
) -> "tuple[int, bool] | None":
    """Resolve loop_var's tiled-dim position for op via the marker map.

    Walks op's own reads and looks each one up in whichever _MARKER_MAPS
    entry was populated for the operations list this op belongs to, to
    confirm the read the marker map recorded for `op` is still present and
    to identify which of THAT read's own index variables carries loop_var's
    per-trip advance. Returns None if no mapped read resolves, signaling the
    caller (coarse_tile.py's _hint_ranges_pos) to raise rather than guess.
    `op` can have more than one mapped read (e.g. a self-contraction's
    plain and transposed loads, issue #6479) that legitimately resolve to
    DIFFERENT positions -- both are correct, since the loop advances both
    of the op's own output coordinates -- so this returns the FIRST one
    that resolves, in `.reads`' own (load-site) order, rather than treating
    a cross-read disagreement as an error.

    The marker map's stored int (see _consume_tile_dim_markers) is NOT the
    position this function returns -- it is tile_dim_marker's own `dim`
    argument (for_each_tile.py's `spec.dim`), a position in the MARKER's
    OWN tensor shape (the tile operand's layout), unrelated to the
    consumer op's `data.ranges`/`data.reduction_ranges` numbering that every
    caller of _hint_ranges_pos requires (see its own docstring: "The
    position indexes op.data.ranges when the second element is False and
    op.data.reduction_ranges when it is True"). Passing the marker's raw
    dim straight through silently mis-selects the tiled position whenever
    the tile's own shape ordering differs from the consumer's -- e.g. a
    matmul reading a stacked tile leaf, where the marker's dim indexes the
    2-D tile [rows, cols] but the matmul's own output/reduction dims are
    numbered differently. A CPU aten-fallback matmul never surfaces this
    because it is a StarDep consumer (see below), which never reaches this
    position-mapping code at all -- so this class of bug is only visible
    on real Spyre-device codegen paths.

    So instead of trusting the map's stored int, re-derive the consumer's
    own position directly, scoped to exactly the one dep the marker map
    already identified as the tile read: find the read's own index
    variable `var` whose extent matches loop_var's per-trip advance
    (dep.index.coeff(loop_var) == dep.index.coeff(var) * dep.ranges[var]),
    then map `var` into op's own output coordinates
    (_loop_var_to_ranges_pos) or, if that misses and op is a Reduction,
    into op's own reduction vars (reduction_loop_vars.index).

    More than one var in dep.ranges can satisfy the same coefficient-
    coincidence equation on the SAME read -- e.g. a reduction dim whose
    extent numerically coincides with the tile size (flash-attention's
    online-softmax body, where D == SOFTMAX_TILE_SIZE). Because markers are
    authoritative and there is no fallback heuristic once a marker has
    identified the read, this ambiguity cannot be resolved by guessing:
    collect EVERY candidate var on the marker-identified dep (don't return
    on the first one found), and if more than one survives, raise rather
    than silently pick one. (This has not been observed to trigger against
    any fixture in this repo, including online-softmax's own D ==
    SOFTMAX_TILE_SIZE coincidence -- that coincidence lands on a read the
    marker map does NOT identify as the tile, so it never reaches this
    per-dep candidate collection at all -- but the check must still exist
    so a future shape that does collide on the marker's own dep fails
    loudly instead of guessing.)

    A mapped dep can be either a MemoryDep (ComputedBuffer/inner_fn-backed
    consumer) or a StarDep (InputsKernel-family consumer, e.g.
    ExternKernelOut -- see _consume_tile_dim_markers). StarDep has no
    .index/.ranges (.index raises NotImplementedError) and no coordinate
    space to resolve a position in at all -- but this is moot, not a gap:
    build_loop_tiling_plan (loop_tiling_lowering.py, this function's only real
    caller path) already skips every non-ComputedBuffer op before ever
    calling _hint_ranges_pos, and every StarDep-shaped consumer
    (ExternKernelOut and the rest of the InputsKernel family) has no
    `.data`/inner_fn and so is never a ComputedBuffer. A StarDep-mapped
    entry therefore never needs a resolved position in practice; return
    None for it rather than guess.

    Scoped to ONLY the marker map belonging to the CURRENT compile's own
    ``V.graph.operations`` list -- never every entry in the module-level
    ``_MARKER_MAPS`` registry (see ``_MARKER_MAPS``'s own docstring for why
    searching every entry in the registry would be unsafe). ``V.graph`` is
    the live ``GraphLowering`` for whichever compile is currently running
    this pass pipeline, so ``V.graph.operations`` is guaranteed to be the
    SAME list object ``_consume_tile_dim_markers`` was given for this exact
    compile.
    """
    from torch._inductor.dependencies import Dep, MemoryDep
    from torch._inductor.ir import Reduction
    from torch._inductor.virtualized import V

    from torch_spyre._inductor.pass_utils import op_out_coords
    from torch_spyre._inductor.wsr.loop_tiling_common import (
        _loop_var_to_ranges_pos,
        reduction_loop_vars,
    )

    rw = op.get_read_writes()
    op_name = op.get_name()
    # Keyed by the real list, whichever view or container the writer and this
    # reader were handed.
    marker_map = _MARKER_MAPS.get(storage_id(V.graph.operations))
    if marker_map is not None:
        for dep in rw.reads:
            if not isinstance(dep, Dep):
                continue
            if (op_name, dep) not in marker_map:
                continue
            if not isinstance(dep, MemoryDep):
                # StarDep-shaped mapped entry: no index/ranges to resolve a
                # position from, and (per docstring) never actually reached
                # by a real caller. Keep searching other reads rather than
                # claim a position that doesn't exist.
                continue

            index = dep.index
            if not isinstance(index, sympy.Basic):
                continue
            sym_coeff = index.coeff(loop_var)
            if sym_coeff == 0:
                continue

            out_coords = op_out_coords(op)
            red_vars = (
                reduction_loop_vars(op)
                if isinstance(getattr(op, "data", None), Reduction)
                else []
            )
            # Collect EVERY var on this one dep that satisfies the
            # coefficient-coincidence equation -- do not return on the
            # first match. More than one candidate here is the narrow,
            # within-one-dep ambiguity the deleted _loop_var_pos_from_reads
            # guarded via cross-read corroboration (see this function's
            # own docstring); with a single ground-truth dep and no second
            # read to corroborate against, the only safe response to
            # multiple candidates is to raise, not to silently pick one.
            candidates: list[tuple[int, bool, sympy.Symbol]] = []
            for var, rng in dep.ranges.items():
                var_coeff = index.coeff(var)
                if var_coeff == 0:
                    continue
                if sympy.simplify(sym_coeff - var_coeff * rng) != 0:
                    continue
                pos = _loop_var_to_ranges_pos(out_coords, var)
                if pos is not None:
                    candidates.append((pos, False, var))
                elif var in red_vars:
                    candidates.append((red_vars.index(var), True, var))
            if len(candidates) > 1:
                names = ", ".join(str(c[2]) for c in candidates)
                raise AssertionError(
                    f"WhileLoop-splice hint's loop_var {loop_var} resolved "
                    f"to {len(candidates)} candidate index variables "
                    f"({names}) on op {op_name!r}'s marker-identified read "
                    f"{dep!r}, all equally satisfying the coefficient-"
                    "coincidence check. The marker map identifies WHICH "
                    "read is the tile, but not which of that read's own "
                    "index variables is the one loop_var actually "
                    "advances -- a numeric coincidence between two dims' "
                    "extents (e.g. a reduction dim's size matching the "
                    "tile size) can satisfy the same equation for more "
                    "than one variable. Markers are authoritative and "
                    "there is no fallback heuristic for this: raising "
                    "here surfaces the gap instead of silently picking "
                    "one candidate over the other."
                )
            # `op` can have a second mapped read (e.g. a self-contraction's
            # transposed load, issue #6479) that resolves to a DIFFERENT
            # position than this one -- both are correct, since the loop
            # genuinely advances both of the op's own output coordinates.
            # `.reads` is an OrderedSet filled in load order, so returning
            # on the first one that resolves is deterministic by program
            # order, not an arbitrary pick -- it is the plain read for
            # `tile + tile.T`, but would be the transposed read for
            # `tile.T + tile`. Either way the choice only affects the cost
            # model's loop factors and the padding copy -- both reads carry
            # every advance term that actually matters -- not kernel
            # codegen (stage 7.4 part A: an access's advance comes from its
            # own index, not this position).
            if candidates:
                pos, is_reduction, _ = candidates[0]
                return pos, is_reduction
    return None


def _stamp_direct_loop_info(
    group_ops: list["ir.Operation"],
    loop_var: sympy.Symbol,
    trip_count: sympy.Expr,
    group_idx: int,
) -> None:
    """Directly construct and stamp one LoopMember level per op.

    NOTE (stage 7.4): the stored per-read / output advance lists stamped below are
    read by nothing since part A (``LoopMember`` documents this); the kernel and
    every other reader take the advance from the index, and part B deletes the
    lists. Comments below that say ``SpyreKernel._index_tile_advance`` re-derives
    from them describe the code before part A and go with them.

    Ground truth only -- trip count from try_prove_for_each_tile, loop_var
    from _body_loop_var, per-op tiled-dim resolution from
    lookup_marker_dim. Never goes through coarse_tile.py's group planning: the program
    already states trip count, loop var, tile dim, and carry roles as
    ground truth, so re-deriving them via double-blind per-level
    inference is unnecessary and unsafe.

    Called once per while_loop nesting level, in group_idx-ascending
    (outermost-first) order -- see splice_while_loops's own docstring for
    why stamping is deferred to a single final phase in this order. Each
    call extends whatever single LoopMember a strictly-outer level's
    own call already stamped, never overwriting it. ``op.loop_member`` is
    ALWAYS a single ``LoopMember`` (never a list of them): its per-level
    list fields (loop_group_id/loop_count/loop_tiled_dims/
    loop_tiled_reduction_dims) encode every nesting level inside ONE object,
    outermost first. An access's per-trip advance is not recorded: it is the
    loop variable's coefficient in the access's index, read where it is needed.

    Also appends a minimal ``DimHint(loop_var=loop_var,
    loop_var_range=trip_count)`` onto ``op.dim_hints``. This is NOT a
    revival of ``_synthesize_dim_hints_for_group`` (no hint_id minting, no
    is_reduction/dim_names/split_count advisory content -- those fields are
    left at their dataclass defaults and unread by any consumer on this
    path). It exists only to keep ``loop_var_ranges_from_dim_hints`` (see
    pass_utils.py) working: that helper -- and its callers
    ``op_out_coords`` and ``_indirect_store_side`` -- reads
    ``{h.loop_var: h.loop_var_range for h in op.dim_hints}`` to recognize a
    WhileLoop-splice loop_var that is deliberately not a ``dep.ranges`` key.
    Without this, ``_indirect_store_side`` misclassifies loop_var as
    a runtime scatter-row symbol (its only signal is "not a loop range
    key"), which crashed as "indirect symbol not found in indirect_sizes
    {}" once this function stopped populating dim_hints. See
    _indirect_store_side's own docstring for the identical bug this
    once already fixed for the old mechanism.
    """
    from torch._inductor.dependencies import MemoryDep
    from torch._inductor.ir import Reduction

    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.loop_node import LoopMember
    from torch_spyre._inductor.propagate_hints import DimHint
    from torch_spyre._inductor.pass_utils import op_out_coords
    from torch_spyre._inductor.wsr.loop_tiling_common import (
        _loop_var_to_ranges_pos,
        reduction_loop_vars,
    )

    def _structural_resolve(
        dep: "MemoryDep", prior_levels: "list[tuple[int, sympy.Expr]] | None"
    ) -> "tuple[int, sympy.Expr] | None":
        """Structural fallback: resolve (pos, extent) for dep without a
        marker, when lookup_marker_dim's op-level resolution didn't apply
        or didn't cover this particular dep.

        Only attempted when dep.index actually carries loop_var (per-dep,
        not per-op, since reads and the write can each independently need
        it). Uses op's own output coordinates (ground truth for the op's
        own tiled-dim positions) to find loop_var's ranges position, then
        derives this dep's own per-trip extent from its own coefficient on
        loop_var divided by the mapped symbol's coefficient in this SAME
        dep's index -- reusing trip_count here would be wrong whenever this
        dep's own per-trip step differs from loop_var's per-trip step.

        op_out_coords can raise Unsupported for >=3 levels of nesting, when
        an outer level's own loop_var is not yet covered by this op's
        dim_hints -- caught here and treated identically to "no structural
        match", i.e. no stamp for this dep, not a crash. This is strictly
        more permissive than the no-fallback behavior (every dep hit the
        no-stamp outcome before this fallback existed), so it cannot
        regress a case that worked before.

        `prior_levels` is the ``(pos, None)`` positions this op already tiles at
        every strictly-inner level a prior call stamped (``existing.loop_tiled_dims``
        flattened, before this level's own entry is appended -- None/empty on the
        first, outermost call). Reject a candidate `structural_pos` only when the op
        already tiles that same position from a strictly-inner call -- that is a
        genuine collision: two independent levels both claiming the same device
        dim. Rejecting merely because `loop_var` shares free symbols with another
        coordinate is NOT safe: a WhileLoop-splice-folded write index (e.g.
        coordinate ``d0 + 2*u5``, where ``d0`` is this op's own local tile
        coordinate) can legitimately have that shape with no real collision at all
        -- rejecting unconditionally there leaves loop_tiled_dims empty and breaks
        codegen addressing. So the check is scoped precisely to "this op already
        tiles this exact position at another level," never to "this coordinate has
        extra free symbols."
        """
        dep_loop_var_coeff = dep.index.coeff(loop_var)
        if dep_loop_var_coeff == 0:
            return None
        try:
            out_coords = op_out_coords(op)
        except Unsupported:
            return None
        structural_pos = _loop_var_to_ranges_pos(out_coords, loop_var)
        if structural_pos is None:
            return None
        # Reject only a genuine collision: this dep already carries a
        # stamped level at structural_pos from a strictly-inner call -- see
        # this function's own docstring. A coordinate where loop_var shares
        # free symbols with another var is NOT by itself a reason to
        # reject -- see the same docstring.
        if prior_levels and any(pos == structural_pos for pos, _ in prior_levels):
            return None
        # mapped_sym: this SAME dep's own index variable occupying
        # structural_pos -- resolved the same convention
        # _loop_var_to_ranges_pos itself uses (a var's position is where it
        # is found in op_out_coords), scanning dep.ranges (this dep's own
        # iteration variables, positionally aligned with op.data.ranges by
        # construction) rather than loop_var, mirroring lookup_marker_dim's
        # own dep.ranges.items() scan above.
        mapped_sym = None
        for var in dep.ranges:
            if _loop_var_to_ranges_pos(out_coords, var) == structural_pos:
                mapped_sym = var
                break
        if mapped_sym is None:
            return None
        mapped_coeff = dep.index.coeff(mapped_sym)
        if mapped_coeff == 0:
            return None
        # sympy.Mod(a, b) only evaluates to a concrete integer when both a
        # and b are numeric; with a symbolic coefficient (e.g. an
        # as-yet-unbound trip-count symbol) it stays an unevaluated Mod
        # expression, which is truthy under `!= 0` and would reject a
        # structurally valid resolution. Only apply the divisibility check
        # when both coefficients are actually numbers; otherwise fall
        # through and accept the structural resolution as-is.
        mod_check = sympy.Mod(dep_loop_var_coeff, mapped_coeff)
        if mod_check.is_number and mod_check != 0:
            return None
        extent = dep_loop_var_coeff / mapped_coeff
        return structural_pos, extent

    def _extent_at_pos(
        dep: "MemoryDep", pos: int, is_reduction: bool
    ) -> "sympy.Expr | None":
        """This dep's own per-trip tile extent at marker-resolved `pos`.

        lookup_marker_dim resolves POSITION only (via a coefficient-
        coincidence match against loop_var, then discards the matched
        var/range -- see its own docstring). The actual extent to stamp
        is that matched var's own range in THIS dep (dep.ranges[var]),
        not trip_count: trip_count is the loop's iteration count, while
        the extent a tiled dim carries is the tile's own per-trip size in
        the dim's host-range units -- these coincide
        only when tile_size==1. Stamping trip_count instead of the real
        per-trip extent doubles (or otherwise miscomputes) the read-side
        device advance, silently reading past/aliasing wrong rows on
        later trips whenever tile_size != 1.

        `pos` is in the same namespace lookup_marker_dim resolved it in:
        op_out_coords positions when is_reduction is False, or this op's
        own reduction_loop_vars positions when True (mirrors
        lookup_marker_dim's own out_coords/red_vars split). Using
        op_out_coords unconditionally here would always miss for a
        reduction-position resolution -- op_out_coords is scoped to the
        op's WRITE dep only (see pass_utils.op_out_coords) and never
        contains a reduction position -- so a dep that genuinely tiles
        along a reduction dim (e.g. a K/V tile read inside an
        online-softmax reduction) would fall through to the
        squeezed-advance fallback below, which is only valid for
        point-shaped reads (see that branch's comment), silently
        producing a wrong device advance for a real, multi-element tiled
        read.

        Re-derives the same coefficient-coincidence equation
        lookup_marker_dim used to find pos in the first place
        (dep.index.coeff(var) * dep.ranges[var] == dep.index.coeff(
        loop_var)), scoped to dep's own ranges rather than trusting
        `pos` alone -- `pos` is a position in the relevant namespace, and
        more than one dep.ranges var can share it only when they're
        genuinely the same tiled dim, so re-matching here is safe and
        mirrors _structural_resolve's identical pattern just above.
        """
        if is_reduction:
            red_vars = (
                reduction_loop_vars(op)
                if isinstance(getattr(op, "data", None), Reduction)
                else []
            )
            if pos >= len(red_vars):
                return None
            target_var = red_vars[pos]
        else:
            out_coords = op_out_coords(op)
            if pos >= len(out_coords):
                return None
            target_var = None
        dep_loop_var_coeff = dep.index.coeff(loop_var)
        for var, rng in dep.ranges.items():
            if is_reduction:
                if var != target_var:
                    continue
            elif _loop_var_to_ranges_pos(out_coords, var) != pos:
                continue
            var_coeff = dep.index.coeff(var)
            if var_coeff == 0:
                continue
            if sympy.simplify(dep_loop_var_coeff - var_coeff * rng) == 0:
                return rng
        return None

    for op in group_ops:
        existing: LoopMember | None = getattr(op, "loop_member", None)

        prior_hints = list(getattr(op, "dim_hints", None) or [])
        op.dim_hints = [
            *prior_hints,
            DimHint(
                dim_names=[],
                split_count=1,
                loop_var=loop_var,
                is_reduction=False,
                loop_var_range=trip_count,
            ),
        ]

        resolved = lookup_marker_dim(op, loop_var)
        loop_tiled_dims: list[int] = []
        loop_tiled_reduction_dims: list[int] = []
        resolved_pos: int | None = None
        resolved_is_reduction = False
        # loop_tiled_dims/loop_tiled_reduction_dims are separate lists and
        # always store a raw op.data.reduction_ranges index. The structural
        # resolution below uses ONE shared position space where a reduction dim
        # is offset by n_output_dims == len(op.data.ranges), which
        # spyre_kernel.py's _host_dim_to_index_symbol decodes.
        # _extent_at_pos operates in this same shared space (its
        # is_reduction branch indexes reduction_loop_vars directly, which
        # is reduction_pos, not the offset value), so resolved_pos must be
        # converted here before being passed to it or stored below.
        shared_pos: int | None = None
        if resolved is not None:
            ranges_pos, is_reduction = resolved
            resolved_pos = ranges_pos
            resolved_is_reduction = is_reduction
            if is_reduction:
                loop_tiled_reduction_dims.append(ranges_pos)
                n_output_dims = len(op.data.ranges) if hasattr(op.data, "ranges") else 0
                shared_pos = n_output_dims + ranges_pos
            else:
                loop_tiled_dims.append(ranges_pos)
                shared_pos = ranges_pos
        elif (marker_dim := _marker_dim(op)) is not None:
            # op is itself a tile_dim_marker (not a marker CONSUMER, which
            # lookup_marker_dim above already covers) that survived splicing
            # as a real, addressable op -- e.g. a StarDep-consumed marker
            # kept materialized as a still-nested WhileLoop's carried input
            # (MarkerResolution.STAR_DEP_KEPT; see splice_while_loops's own
            # docstring on _recordable_op_names). Such an op's own write
            # never carries loop_var (only its READ of the underlying
            # tensor does), so lookup_marker_dim's marker-map lookup (keyed
            # by CONSUMER op name) finds no entry, and _structural_resolve's
            # op_out_coords-anchored fallback below also can't resolve it.
            # tile_marker_dim is ground truth for this op's own tiled
            # position (for_each_tile.py's spec.dim, stamped by
            # lower_tile_dim_marker onto this exact op/tensor -- no
            # cross-shape translation risk here, unlike lookup_marker_dim's
            # marker-to-consumer case, since the marker IS this op).
            resolved_pos = marker_dim
            loop_tiled_dims.append(resolved_pos)
            shared_pos = marker_dim

        # Only the write needs resolving here: a stacking-carry write-out op that is
        # neither a marker nor a marker's consumer has no tiled position from the
        # marker, but its write can still resolve structurally, and
        # ``loop_tiled_dims`` must record that position (it feeds
        # ``create_op_spec``, which names the loop level's symbol from it). The
        # advance itself is the index's: nothing here records it.
        rw = op.get_read_writes()
        writes = [dep for dep in rw.writes if isinstance(dep, MemoryDep)]
        if len(writes) > 1:
            raise Unsupported(
                f"op {op.get_name()!r} has {len(writes)} MemoryDep writes; "
                "_stamp_direct_loop_info assumes at most one"
            )
        if writes:
            write_dep = writes[0]
            write_extent = (
                _extent_at_pos(write_dep, resolved_pos, resolved_is_reduction)
                if resolved_pos is not None and write_dep.index.coeff(loop_var) != 0
                else None
            )
            if write_extent is None or shared_pos is None:
                # Positions this op already tiles at its strictly-inner levels: a
                # structural position that repeats one would make two levels claim
                # the same device dim.
                prior_output_levels = (
                    [(pos, None) for level in existing.loop_tiled_dims for pos in level]
                    if existing
                    else None
                )
                structural = _structural_resolve(write_dep, prior_output_levels)
                if structural is not None:
                    structural_pos, _ = structural
                    if structural_pos not in loop_tiled_dims:
                        loop_tiled_dims.append(structural_pos)

        # Outermost-first append convention: ``_stamp_direct_loop_info`` is called
        # once per while_loop nesting level in group_idx-ascending order
        # (``splice_while_loops`` defers every call to a final phase that iterates
        # the levels in acceptance order, and an outer while_loop is accepted before a
        # nested one becomes visible). The first call for an op is the outermost
        # level and occupies index 0; each later, strictly-inner call appends, so
        # ``loop_group_id[0]`` agrees across an outer loop's members and
        # ``scheduler.py`` groups siblings, not nests.
        if existing is None:
            op.loop_member = LoopMember(
                loop_group_id=(group_idx,),
                loop_count=[trip_count],
                loop_tiled_dims=[loop_tiled_dims],
                loop_tiled_reduction_dims=[loop_tiled_reduction_dims],
            )
        else:
            op.loop_member = dataclasses.replace(
                existing,
                loop_group_id=(*existing.loop_group_id, group_idx),
                loop_count=[*existing.loop_count, trip_count],
                loop_tiled_dims=[*existing.loop_tiled_dims, loop_tiled_dims],
                loop_tiled_reduction_dims=[
                    *existing.loop_tiled_reduction_dims,
                    loop_tiled_reduction_dims,
                ],
            )


def _recordable_op_names(group_ops: list["ir.Operation"]) -> list[str]:
    """Names group_ops will resolve to by the time every level is spliced.

    A nested (not-yet-accepted-this-iteration) for_each_tile's own
    ir.WhileLoop can still be sitting inside group_ops here, unspliced --
    it only becomes visible to try_prove_for_each_tile on a LATER iteration
    of splice_while_loops's `while True:` driver, once ITS nesting level
    gets accepted and spliced in turn. Recording group_ops's own names
    verbatim would therefore include this WhileLoop's name and its
    MultiOutput children's names -- neither of which survive that later
    splice_while_loop call, which replaces the WhileLoop wholesale with its
    body_subgraph's own ops (under entirely different names) and drops the
    WhileLoop's MultiOutput children from graph.operations outright (see
    splice_while_loop's own docstring and its trailing graph.operations
    filter). A name recorded for either would never resolve at stamp time.

    But every op that a later splice of this nested WhileLoop will
    eventually materialize -- including an accumulator-add op that does not
    exist as a distinct object yet -- already has a fixed, predictable name:
    while_op.body_subgraph.graph.operations is the body subgraph's own op
    list, already carrying its final (fully-prefixed) names before its own
    splice ever runs -- e.g. a doubly-nested body's ops already read as
    "..._while_loop_body_graph_0_0_while_loop_body_graph_0_bufN" even before
    the inner WhileLoop's own splice_while_loop call. So this level's
    op_names must recurse into any nested ir.WhileLoop's own
    body_subgraph.graph.operations (arbitrarily deep, for >2 nesting
    levels) and record ITS names instead of the WhileLoop's own -- that is
    what gives an op materialized only by a later, inner splice a chance to
    receive this (outer) level's own stamped contribution too, which is the
    entire point of deferring stamping in the first place. The WhileLoop's
    own MultiOutput children (which never survive its splice either way)
    are dropped with no replacement.

    One more staleness gap this recursion must account for: a nested,
    not-yet-spliced body's own operations snapshot (taken here, before that
    body's OWN splice_while_loop/`_consume_tile_dim_markers` calls ever run)
    still includes its own tile_dim_marker op(s) -- see `_marker_dim`. Most
    of those are erased outright (not rebuilt under the same name, unlike a
    marker's *consumer*, which _consume_tile_dim_markers rebuilds via
    replace_computed_buffer_body and which therefore DOES keep a stable,
    recordable name -- see splice_while_loops's own docstring) once that
    nested level's own `_consume_tile_dim_markers` call actually runs, on a
    LATER iteration of the `while True:` driver. A marker's name recorded
    here would therefore usually never resolve at stamp time, so markers are
    excluded from the RECURSED (still-nested, not-yet-consumed) branch the
    same way the WhileLoop's own MultiOutput children are.

    This exclusion must NOT apply to the top-level `group_ops` this function
    is originally called with (as opposed to a nested body's operations,
    reached only via the recursive call above): `splice_while_loops` always
    calls `_consume_tile_dim_markers(group_ops, flat_view(graph.operations))` for
    THIS level's own group_ops before calling this function, so by the time
    this function sees them, every one of this level's own markers has
    already been resolved one of two ways (see MarkerResolution): a
    ComputedBuffer-consumer marker is INLINE_ERASED and no longer present in
    group_ops at all (nothing to exclude), but a StarDep-consumer marker
    (e.g. one whose sole consumer is a still-nested inner WhileLoop's
    carried input -- exactly the outer-M/inner-K shape this module exists
    for) is deliberately kept materialized (STAR_DEP_KEPT) as a real,
    addressable buffer that group_ops still legitimately contains and that
    DOES need this level's own stamp -- excluding it here silently drops it
    from `pending_levels`, leaving its `dim_hints`/`loop_member` unstamped and
    producing a codegen-time "indirect symbol ... not found in
    indirect_sizes" failure. So the marker check below only fires while
    recursing into a still-nested WhileLoop's own body (`nested`), never at
    this function's own top-level `group_ops`.
    """
    from torch._inductor import ir

    def _walk(ops: list["ir.Operation"], nested: bool) -> list[str]:
        names: list[str] = []
        for op in ops:
            if isinstance(op, ir.WhileLoop):
                nested_ops = list(op.body_subgraph.graph.operations)
                names.extend(_walk(nested_ops, nested=True))
                continue
            nested_inputs = getattr(op, "inputs", None) or ()
            if any(isinstance(inp, ir.WhileLoop) for inp in nested_inputs):
                # MultiOutput child of a still-nested WhileLoop; dropped by
                # its later splice, not replaced -- see this function's
                # docstring.
                continue
            if nested and _marker_dim(op) is not None:
                # tile_dim_marker op belonging to a still-nested level;
                # usually erased outright by that level's own (not yet run)
                # marker consumption -- see this function's docstring. Not
                # applied at the top level, where group_ops's own markers
                # have already been resolved (INLINE_ERASED removed them
                # already; STAR_DEP_KEPT ones are real ops that must still
                # be recorded).
                continue
            names.append(op.get_name())
        return names

    return _walk(group_ops, nested=False)


class _IdentityChainLoadHandler(WrapperHandler):
    """Inline a chain of affine identity loads into one consumer load."""

    def __init__(
        self,
        inner,
        transforms,
        loop_specs,
        rescale_index,
        iteration_symbols: set[sympy.Symbol] | None = None,
    ):
        super().__init__(inner)
        self._transforms = transforms
        self._loop_specs = loop_specs
        self._rescale_index = rescale_index
        self._iteration_symbols = iteration_symbols

    def load(self, name, index):
        visited = set()
        while name in self._transforms:
            if name in visited:
                raise RuntimeError(f"cyclic identity chain through {name!r}")
            visited.add(name)
            (
                source_name,
                full_sizes,
                full_strides,
                source_strides,
                source_base,
            ) = self._transforms[name]

            loop_terms = sympy.S.Zero
            mapped_loop_terms = sympy.S.Zero
            for loop_var, trip_count in self._loop_specs:
                coefficient = sympy.simplify(index.coeff(loop_var))
                if coefficient == 0:
                    continue
                axes = []
                for axis, (size, stride) in enumerate(
                    zip(full_sizes, full_strides, strict=True)
                ):
                    extent = sympy.simplify(size / trip_count)
                    if (
                        extent.is_integer is not False
                        and sympy.simplify(size - trip_count * extent) == 0
                        and sympy.simplify(stride * extent - coefficient) == 0
                    ):
                        axes.append((axis, extent))
                if len(axes) != 1:
                    raise RuntimeError(
                        f"cannot map loop step {coefficient} for {loop_var} "
                        f"through identity {name!r}"
                    )
                axis, extent = axes[0]
                loop_terms += coefficient * loop_var
                mapped_loop_terms += source_strides[axis] * extent * loop_var

            local_index = sympy.simplify(index - loop_terms)
            iteration_symbols = self._iteration_symbols
            if iteration_symbols is None:
                parameter_symbols: set[sympy.Symbol] = set()
                for expr in (
                    *full_sizes,
                    *full_strides,
                    *source_strides,
                    *(trip_count for _loop_var, trip_count in self._loop_specs),
                ):
                    parameter_symbols.update(sympy.sympify(expr).free_symbols)
                iteration_symbols = local_index.free_symbols - parameter_symbols
            local_constant = sympy.simplify(
                local_index.xreplace(
                    {symbol: sympy.S.Zero for symbol in iteration_symbols}
                )
            )
            if local_constant != 0:
                # A flat offset in the identity's output layout cannot in
                # general be reused in its source layout.  Decomposing that
                # offset into source coordinates would need a separate proof;
                # this speculative optimization instead retains the staged
                # path.
                raise RuntimeError(
                    f"cannot compose constant offset {local_constant} "
                    f"through identity {name!r}"
                )
            rescaled_source_strides = list(source_strides)
            for axis, full_stride in enumerate(full_strides):
                equal_axes = [
                    other_axis
                    for other_axis, other_stride in enumerate(full_strides)
                    if sympy.simplify(full_stride - other_stride) == 0
                ]
                non_unit_axes = [
                    other_axis
                    for other_axis in equal_axes
                    if sympy.simplify(full_sizes[other_axis] - 1) != 0
                ]
                if len(non_unit_axes) == 1:
                    # A size-one coordinate cannot contribute to the flat
                    # index.  Treat duplicate strides belonging to such dims
                    # as the one non-degenerate dimension rather than as an
                    # ambiguity in the inverse layout map.
                    rescaled_source_strides[axis] = source_strides[non_unit_axes[0]]
            index = sympy.simplify(
                source_base
                + mapped_loop_terms
                + self._rescale_index(
                    local_index,
                    full_strides,
                    rescaled_source_strides,
                    strip_constant=True,
                    reject_ambiguous=True,
                )
            )
            name = source_name
        return super().load(name, index)


def _identity_chain_has_valid_loop_advances(
    graph: Any,
    chain_names: list[str],
    final_consumer: "ir.ComputedBuffer",
    loop_by_group: dict[int, tuple[sympy.Symbol, sympy.Expr]],
) -> bool:
    """Prove that each identity edge stays within one nested-loop path.

    Entering a deeper loop is valid when the edge either selects exactly one
    equal producer slice per trip on one physical axis, or is invariant in that
    loop.  The latter is how K/V pass unchanged through the enclosing Lq loop
    before advancing in the inner Lk loop.
    """
    from torch._inductor.dependencies import MemoryDep
    from torch._inductor.ir import FixedLayout

    from torch_spyre._inductor.loop_node import LoopMember

    final_info = getattr(final_consumer, "loop_member", None)
    # for_each_tile ops only: splice_while_loops runs before the loop-tiling
    # lowering, so no strict_loop_vars op exists yet.
    if not isinstance(final_info, LoopMember):
        return False

    def memory_reads(op):
        return [dep for dep in op.get_read_writes().reads if isinstance(dep, MemoryDep)]

    previous_group: tuple[int, ...] = ()
    previous_name = chain_names[0]
    readers = [
        *(graph.try_get_buffer(name) for name in chain_names[1:]),
        final_consumer,
    ]
    root = graph.try_get_buffer(chain_names[0])
    root_info = getattr(root, "loop_member", None)
    if isinstance(root_info, LoopMember):
        # An enclosing level's materialized tile (a nested for_each_tile keeps
        # the outer marker as a buffer, since the inner WhileLoop consumed it
        # as an operand). Its own read of the graph input carries the outer
        # advance; prove that part of the edge like any other, from the input.
        source_reads = [
            dep
            for dep in memory_reads(root)
            if dep.name != chain_names[0] and graph.try_get_buffer(dep.name) is not None
        ]
        if len(source_reads) != 1:
            return False
        readers = [root, *readers]
        previous_name = source_reads[0].name
    for reader in readers:
        reader_info = getattr(reader, "loop_member", None)
        # for_each_tile ops only: splice_while_loops runs before the loop-tiling
        # lowering, so no strict_loop_vars op exists yet.
        if not isinstance(reader_info, LoopMember):
            return False
        reader_group = reader_info.loop_group_id
        if (
            reader_group[: len(previous_group)] != previous_group
            or final_info.loop_group_id[: len(reader_group)] != reader_group
        ):
            return False
        reads = memory_reads(reader)
        matching = [dep for dep in reads if dep.name == previous_name]
        producer = graph.try_get_buffer(previous_name)
        if len(matching) != 1 or not isinstance(
            getattr(producer, "layout", None), FixedLayout
        ):
            return False
        dep = matching[0]
        for group_idx in reader_group[len(previous_group) :]:
            loop_spec = loop_by_group.get(group_idx)
            if loop_spec is None:
                return False
            loop_var, trip_count = loop_spec
            coefficient = sympy.simplify(dep.index.coeff(loop_var))
            if coefficient == 0:
                # Invariant in this loop.
                continue
            matching_axes = []
            for axis, (size, stride) in enumerate(
                zip(producer.layout.size, producer.layout.stride, strict=True)
            ):
                extent = sympy.simplify(size / trip_count)
                if (
                    coefficient != 0
                    and extent.is_integer is not False
                    and sympy.simplify(size - trip_count * extent) == 0
                    and sympy.simplify(stride * extent - coefficient) == 0
                ):
                    matching_axes.append(axis)
            if len(matching_axes) != 1:
                return False
        previous_group = reader_group
        previous_name = reader.get_name()
    return True


def _prune_unsafe_identity_selections(
    selected: dict[str, tuple[int, sympy.Expr, bool]],
    identity_sources: dict[str, str],
    readers_by_source: dict[str, set[tuple[str, object]]],
    advancing_reads: dict[str, set[tuple[str, object]]],
) -> dict[str, tuple[int, sympy.Expr, bool]]:
    """Keep only identity contractions whose complete use graph is covered.

    Shrinking an identity is safe when every reader either selects the same
    advancing tile or is another identity that will be shrunk with it.  Apply
    this to a fixed point because removing one unsafe parent also invalidates
    every descendant selected solely by propagation from that parent.
    """
    selected = dict(selected)
    while True:
        unsafe = set()
        selected_names = set(selected)
        for name, (_axis, _source_step, owns_advance) in selected.items():
            source_name = identity_sources.get(name)
            if not owns_advance and source_name not in selected_names:
                unsafe.add(name)
                continue

            safe_reads = set(advancing_reads.get(name, ()))
            safe_reads.update(
                (reader_name, dep)
                for reader_name, dep in readers_by_source.get(name, ())
                if reader_name in selected_names
                and identity_sources.get(reader_name) == name
            )
            if readers_by_source.get(name, set()) - safe_reads:
                unsafe.add(name)

        if not unsafe:
            return selected
        for name in unsafe:
            selected.pop(name, None)


def _is_declared_carry_update(op: Any) -> bool:
    """True for an op that is the update of a declared loop carry.

    Until ``apply_loop_carries`` puts it in place, a carry update has a plain
    ``FixedLayout``; before that pass existed it carried the mutation layout
    from the splice on, and so no contraction pass below could pick it up. These
    passes must still leave it alone: they remove or shrink ops, and the update
    has to keep its full size and name for the pass that writes it in place.

    No known graph reaches this check: it restores the earlier behaviour (a
    carry update was never a candidate) and has no test that depends on it.
    """
    from torch_spyre._inductor.loop_node import LoopCarryRecord

    record = getattr(op, "_loop_carry_record", None)
    return isinstance(record, LoopCarryRecord) and record.update_name == op.get_name()


def _contract_cross_scope_input_materializations(
    graph: Any,
    pending_levels: list[tuple[sympy.Symbol, sympy.Expr, int, list[str]]],
) -> None:
    """Compose loop-external input copies through nested identity slices.

    A full graph can normalize a non-contiguous graph input before an outer
    ``for_each_tile`` and then select successively smaller tiles in nested
    loops.  The loop-external normalization intentionally has no
    :class:`LoopMember`; it is not a loop operation.  Instead of assigning
    it fictitious loop membership, bypass the intervening pure identities,
    make the final consumer read that normalization with the composed loop
    address, and save the equivalent graph-input read for the post-layout
    safety proof.
    """
    from torch._inductor import ir
    from torch._inductor.dependencies import MemoryDep
    from torch._inductor.ir import FixedLayout

    from torch_spyre._inductor import config
    from torch_spyre._inductor.constants import MATMUL_REDUCTION_OPS
    from torch_spyre._inductor.loop_facts import loop_depth
    from torch_spyre._inductor.loop_node import LoopMember
    from torch_spyre._inductor.loop_queries import LoopProgram
    from torch_spyre._inductor.read_copy_elision import ReadCopyElisionRecord
    from torch_spyre._inductor.pass_utils import replace_computed_buffer_body
    from torch_spyre._inductor.wsr.loop_tiling_common import (
        _rescale_index,
    )

    loop_by_group = {
        group_idx: (loop_var, sympy.sympify(trip_count))
        for loop_var, trip_count, group_idx, _op_names in pending_levels
    }
    loop_specs = tuple(loop_by_group.values())
    graph_output_names = set(graph.get_output_names())

    def memory_reads(op):
        return [dep for dep in op.get_read_writes().reads if isinstance(dep, MemoryDep)]

    def clone_with_inner(op, inner_fn):
        data = dataclasses.replace(op.data, inner_fn=inner_fn)
        clone = ir.ComputedBuffer(
            name=op.get_name(),
            layout=op.layout,
            data=data,
            _split_size=op._split_size,
            _original_inner_fn=op._original_inner_fn,
            _original_ranges=op._original_ranges,
            _original_reduction_ranges=op._original_reduction_ranges,
        )
        clone.operation_name = op.operation_name
        clone.origins = op.origins
        return clone

    def one_target_dep(op, inner_fn, target_name):
        candidate = clone_with_inner(op, inner_fn)
        try:
            deps = [dep for dep in memory_reads(candidate) if dep.name == target_name]
        except Exception:  # noqa: BLE001
            # Affine-chain composition is speculative.  If an identity's
            # body or physical strides cannot represent the composed index,
            # leave the original materialization path intact.
            return None
        return deps[0] if len(deps) == 1 else None

    def loop_steps_for_target(info, unrebased_dep):
        """The loop variable's coefficient at each level of ``info`` in the
        composed read, or ``None`` when the read cannot be described that way
        (a level the graph does not know, a coefficient that itself contains a
        loop variable, or a loop variable left outside a level's term)."""
        loop_vars = {loop_var for loop_var, _trip_count in loop_specs}
        residual = sympy.expand(unrebased_dep.index)
        steps = []
        for group_idx in info.loop_group_id:
            loop_spec = loop_by_group.get(group_idx)
            if loop_spec is None:
                return None
            loop_var, _trip_count = loop_spec
            coefficient = sympy.simplify(unrebased_dep.index.coeff(loop_var))
            residual -= coefficient * loop_var
            if coefficient.has(*loop_vars):
                return None
            steps.append(coefficient)
        if sympy.expand(residual).has(*loop_vars):
            return None
        return steps

    def nested_tile_root(name, programs):
        """An enclosing level's per-trip tile copy of a graph input.

        A nested for_each_tile hands each outer tile to the inner WhileLoop as
        an operand, so the outer marker stays a materialized copy (see
        _consume_tile_dim_markers). Once the inner level is spliced, the copy's
        readers are ordinary ComputedBuffers one level deeper; the copy is then
        a candidate exactly like a loop-external one, and the post-layout proof
        decides whether the reader may address the input directly.
        """
        if not config.read_copy_elision:
            return False
        root = graph.try_get_buffer(name)
        if not isinstance(getattr(root, "loop_member", None), LoopMember):
            return False
        if not programs:
            # Built once per pass over the graph, and only when a candidate needs it.
            programs.append(LoopProgram(graph))
        program = programs[0]
        ops = program.ops()
        readers = [
            ops[slot]
            for slot in program.uses(name)
            if ops[slot] is not root
            and any(
                getattr(dep, "name", None) == name
                for dep in ops[slot].get_read_writes().reads
            )
        ]
        # Every reader runs in all of the copy's loops and in a deeper one.
        depth = loop_depth(root)
        return bool(readers) and all(
            loop_depth(reader) > depth
            and len(program.shared_loops(root, reader)) == depth
            for reader in readers
        )

    while True:
        operations = flat_view(graph.operations)
        programs: list = []
        identities = {
            op.get_name(): identity
            for op in operations
            if (identity := identity_load(op)) is not None
        }
        roots = [
            name
            for name, (source_name, _index, _indices) in identities.items()
            if source_name in graph.graph_input_names
            and (
                getattr(graph.try_get_buffer(name), "loop_member", None) is None
                or nested_tile_root(name, programs)
            )
        ]
        transformed = False

        for root_name in roots:
            chain_names = [root_name]
            cursor = root_name
            terminal_consumer = None
            terminal_dep = None
            valid_chain = True

            while True:
                if cursor in graph_output_names:
                    valid_chain = False
                    break
                users = []
                for op in operations:
                    deps = [
                        dep
                        for dep in op.get_read_writes().reads
                        if getattr(dep, "name", None) == cursor
                    ]
                    if deps:
                        users.append((op, deps))
                if len(users) != 1 or len(users[0][1]) != 1:
                    valid_chain = False
                    break
                reader, (dep,) = users[0]
                if not isinstance(reader, ir.ComputedBuffer) or not isinstance(
                    dep, MemoryDep
                ):
                    valid_chain = False
                    break
                if reader.get_name() in identities:
                    if reader.get_name() in chain_names:
                        valid_chain = False
                        break
                    chain_names.append(reader.get_name())
                    cursor = reader.get_name()
                    continue
                terminal_consumer, terminal_dep = reader, dep
                break

            if not valid_chain or terminal_consumer is None or terminal_dep is None:
                continue
            terminal_info = getattr(terminal_consumer, "loop_member", None)
            # for_each_tile ops only: splice_while_loops runs before the loop-tiling
            # lowering, so no strict_loop_vars op exists yet.
            if not isinstance(terminal_info, LoopMember):
                continue

            # Keep the deepest identity that already belongs to the terminal
            # consumer's complete loop nest.  It is the tile-sized staging op
            # whose storage encoding the final proof must compare against the
            # graph input (notably K's restickified matmul operand).  If no
            # such identity exists, the terminal pointwise/matmul itself is
            # the direct-read candidate, as on V's path.
            target_idx = next(
                (
                    idx
                    for idx in range(len(chain_names) - 1, 0, -1)
                    if getattr(
                        getattr(
                            graph.try_get_buffer(chain_names[idx]), "loop_member", None
                        ),
                        "loop_group_id",
                        None,
                    )
                    == terminal_info.loop_group_id
                ),
                None,
            )
            if target_idx is None:
                final_consumer = terminal_consumer
            else:
                final_consumer = graph.try_get_buffer(chain_names[target_idx])
                chain_names = chain_names[:target_idx]
                previous_name = chain_names[-1]
                matching = [
                    dep
                    for dep in memory_reads(final_consumer)
                    if dep.name == previous_name
                ]
                if len(matching) != 1:
                    continue

            final_info = getattr(final_consumer, "loop_member", None)
            # for_each_tile ops only: splice_while_loops runs before the loop-tiling
            # lowering, so no strict_loop_vars op exists yet.
            if not isinstance(final_info, LoopMember):
                continue
            if isinstance(
                getattr(final_consumer, "_read_copy_elision_record", None),
                ReadCopyElisionRecord,
            ):
                # This fixed-point loop revisits every still-live root after
                # each successful rewrite.  A consumer already carrying a
                # proposal has reached its canonical fallback form; wrapping
                # it again would overwrite the proof and can otherwise loop
                # forever for an input invariant at every nesting level.
                continue
            if not (
                isinstance(final_consumer.data, ir.Pointwise)
                or (
                    isinstance(final_consumer.data, ir.Reduction)
                    and final_consumer.data.reduction_type in MATMUL_REDUCTION_OPS
                )
            ):
                continue

            if not _identity_chain_has_valid_loop_advances(
                graph, chain_names, final_consumer, loop_by_group
            ):
                continue

            transforms = {}
            for name in chain_names:
                op = graph.try_get_buffer(name)
                if (
                    not isinstance(op, ir.ComputedBuffer)
                    or not isinstance(op.layout, FixedLayout)
                    or _is_declared_carry_update(op)
                ):
                    valid_chain = False
                    break
                source_name, source_index, identity_indices = identities[name]
                source_strides = [
                    sympy.simplify(source_index.coeff(index))
                    for index in identity_indices
                ]
                source_base = sympy.simplify(
                    source_index.xreplace(
                        {index: sympy.S.Zero for index in identity_indices}
                    )
                )
                residual = sympy.simplify(
                    source_index
                    - source_base
                    - sum(
                        (
                            stride * index
                            for stride, index in zip(
                                source_strides, identity_indices, strict=True
                            )
                        ),
                        sympy.S.Zero,
                    )
                )
                if residual != 0:
                    valid_chain = False
                    break
                transforms[name] = (
                    source_name,
                    list(op.layout.size),
                    list(op.layout.stride),
                    source_strides,
                    source_base,
                )
            if not valid_chain:
                continue

            fallback_transforms = {
                name: transform
                for name, transform in transforms.items()
                if name != root_name
            }
            source_name = identities[root_name][0]
            original_inner = final_consumer.data.inner_fn

            def composed_inner(
                *args,
                _inner=original_inner,
                _transforms=fallback_transforms,
            ):
                iteration_symbols = {
                    symbol
                    for arg_group in args
                    for arg in arg_group
                    for symbol in sympy.sympify(arg).free_symbols
                }
                with V.set_ops_handler(
                    _IdentityChainLoadHandler(
                        V.ops,
                        _transforms,
                        loop_specs,
                        _rescale_index,
                        iteration_symbols,
                    )
                ):
                    return _inner(*args)

            def direct_composed_inner(
                *args,
                _inner=original_inner,
                _transforms=transforms,
            ):
                iteration_symbols = {
                    symbol
                    for arg_group in args
                    for arg in arg_group
                    for symbol in sympy.sympify(arg).free_symbols
                }
                with V.set_ops_handler(
                    _IdentityChainLoadHandler(
                        V.ops,
                        _transforms,
                        loop_specs,
                        _rescale_index,
                        iteration_symbols,
                    )
                ):
                    return _inner(*args)

            fallback_dep = one_target_dep(final_consumer, composed_inner, root_name)
            direct_dep = one_target_dep(
                final_consumer, direct_composed_inner, source_name
            )
            fallback_steps = (
                loop_steps_for_target(final_info, fallback_dep)
                if fallback_dep is not None
                else None
            )
            direct_steps = (
                loop_steps_for_target(final_info, direct_dep)
                if direct_dep is not None
                else None
            )
            if fallback_steps is None or direct_steps is None:
                continue
            if not any(direct_steps):
                # There is no loop-varying read to stream.  Rewriting a wholly
                # invariant input cannot remove a per-iteration materialization,
                # and the post-layout proof requires a nonzero loop advance.
                continue

            # The loop term stays in these reads' indexes (stage 7.2b): the consumer
            # lists the loop variable in its dim_hints, so per_trip_index pins it in
            # the base coordinates and the step comes from the index.
            fallback_inner = composed_inner
            direct_inner = direct_composed_inner

            replacement = replace_computed_buffer_body(
                final_consumer,
                dataclasses.replace(final_consumer.data, inner_fn=fallback_inner),
                operations,
                pass_name="for_each_tile_lowering",
                reason="compose nested exact-stride input identities",
            )
            replacement._read_copy_elision_record = ReadCopyElisionRecord(  # type: ignore[attr-defined]
                consumer_name=replacement.get_name(),
                copy_name=root_name,
                source_name=source_name,
                direct_inner_fn=direct_inner,
            )

            for name in chain_names[1:]:
                dead_identity = next(
                    (
                        op
                        for op in operations
                        if isinstance(op, ir.ComputedBuffer) and op.get_name() == name
                    ),
                    None,
                )
                if dead_identity is not None:
                    # The chain's work was absorbed into ``replacement`` (the
                    # rebuilt final consumer, not ``final_consumer`` itself).
                    remove_buffer_op(graph, dead_identity, taken_over_by=replacement)
            transformed = True
            break

        if not transformed:
            return


def _split_loop_term(
    source_index: sympy.Expr,
    loop_vars: "set[sympy.Symbol]",
) -> "tuple[sympy.Expr, sympy.Expr] | None":
    """Split a staged copy's source index into (loop term, index without it).

    The loop term is the part that depends on the loop variables ``loop_vars`` (and
    only those): the direct read that replaces the copy adds it back to its own
    source load. Returns ``None`` when the index is not of that shape, so the caller
    keeps the staged copy:

    * a symbol other than the copy's own iteration variables and the loop
      variables (an indirect or unbacked symbol) stays in the index, so the
      caller's pure-identity check fails on it as it did before the term was
      carried in the index;
    * the loop term must not contain the copy's own iteration variables (a cross
      term such as ``c*i*u``): they do not exist in the consumer's frame, so adding
      such a term there would be wrong code.
    """
    present = {s for s in source_index.free_symbols if s in loop_vars}
    rest = sympy.simplify(source_index.xreplace({s: sympy.S.Zero for s in present}))
    loop_term = sympy.simplify(source_index - rest)
    # Anything in the loop term that is not a loop variable is refused: the copy's
    # own iteration variables (a cross term c*i*u) and any other symbol alike.
    if loop_term.free_symbols - loop_vars:
        return None
    return loop_term, rest


class _ReadsCache:
    """``op.get_read_writes().reads`` traced once per op for one scan window.

    Unlike ``op_read_writes``, nothing is stored on the op: a cache lives only as
    long as its caller can show that no op it covers is edited. Ops are keyed by
    identity and held, so a rebuilt op is a miss and an id is never reused.
    """

    def __init__(self) -> None:
        self._reads: dict[int, tuple[Any, Any]] = {}

    def __call__(self, op: Any) -> Any:
        entry = self._reads.get(id(op))
        if entry is None:
            entry = (op, op.get_read_writes().reads)
            self._reads[id(op)] = entry
        return entry[1]


def _contract_exact_stride_input_materializations(
    graph: Any,
    pending_levels: list[tuple[sympy.Symbol, sympy.Expr, int, list[str]]],
) -> None:
    """Turn loop-local whole-input copies into one-tile streaming copies.

    Upstream ``WhileLoop.create`` requires exact strides for a body input.  A
    non-contiguous K/V prefix therefore arrives in the spliced graph as a pure
    identity with shape ``[trip_count, tile, ...]``.  Merely splicing the loop
    leaves that full materialization inside every counted-loop trip, although
    its consumer selects exactly one leading slice with the loop variable.

    Prove that relationship from the consumer dependency, shrink the identity's
    trip axis to one, transfer the loop advance to the identity's source read,
    and pin the consumer to the reusable tile-local result.  Pure identity
    copies chained after the first materialization (the matching exact-stride
    repair on a pass-through body output) are contracted along with it.

    The recognition is deliberately narrow.  Any ambiguous axis, non-identity
    producer, non-affine source step, or mismatched loop scope is left unchanged.
    """
    from torch._inductor import ir
    from torch._inductor.dependencies import MemoryDep
    from torch._inductor.ir import FixedLayout

    from torch_spyre._inductor.read_copy_elision import ReadCopyElisionRecord
    from torch_spyre._inductor.wsr.loop_tiling_common import (
        _AddLoopTermHandler,
        _NameSwapHandler,
        _divide_ranges,
        _loop_var_hinted_ranges,
        _patch_retiled_load_indexes,
    )

    _contract_cross_scope_input_materializations(graph, pending_levels)

    operations = flat_view(graph.operations)
    direct_read_roots: list[str] = []
    contracted_names: set[str] = set()

    for loop_var, trip_count, group_idx, _op_names in reversed(pending_levels):
        # Earlier (deeper) levels can rewrite identity bodies and layouts.
        # Recompute the behavioral description so every level reasons from
        # the current IR rather than stale pre-rewrite strides/indexes.
        identities = {
            op.get_name(): identity
            for op in operations
            if (identity := identity_load(op)) is not None
        }
        if not identities:
            continue

        # The consumer scan and the readers_by_source scan below trace the same
        # ops, and nothing edits an op until the selected links are divided.
        # Trace each op once for both; the divide and retile steps that follow
        # change indexes, so they re-trace.
        level_reads = _ReadsCache()

        # Every op carrying this level records its absolute group index in the
        # corresponding loop_group_id slot.  Different top-level HOPs can have
        # different tuple lengths, so resolve the slot per op instead of using
        # group_idx as a positional index.
        def level_index(op: "ir.Operation") -> int | None:
            loop_member = getattr(op, "loop_member", None)
            group_ids = getattr(loop_member, "loop_group_id", ())
            try:
                return group_ids.index(group_idx)
            except ValueError:
                return None

        selected: dict[str, tuple[int, sympy.Expr, bool]] = {}
        conflicting_selections: set[str] = set()
        advancing_reads: dict[str, set[tuple[str, object]]] = {}

        # Roots are identities whose consumer explicitly selects one slice
        # with this loop's variable.  The coefficient has to equal exactly one
        # producer-axis stride, and that axis has to have trip_count elements.
        for consumer in operations:
            if not isinstance(consumer, ir.ComputedBuffer):
                continue
            consumer_level = level_index(consumer)
            consumer_info = getattr(consumer, "loop_member", None)
            if consumer_level is None or consumer_info is None:
                continue
            reads = [dep for dep in level_reads(consumer) if isinstance(dep, MemoryDep)]
            for dep_idx, dep in enumerate(reads):
                producer = graph.try_get_buffer(dep.name)
                if dep.name not in identities or not isinstance(
                    producer, ir.ComputedBuffer
                ):
                    continue
                producer_level = level_index(producer)
                if producer_level != consumer_level:
                    continue
                coefficient = sympy.simplify(dep.index.coeff(loop_var))
                layout = getattr(producer, "layout", None)
                if (
                    coefficient == 0
                    or not isinstance(layout, FixedLayout)
                    or _is_declared_carry_update(producer)
                ):
                    continue
                axes = [
                    dim
                    for dim, (size, stride) in enumerate(
                        zip(layout.size, layout.stride, strict=True)
                    )
                    if sympy.simplify(size - trip_count) == 0
                    and sympy.simplify(stride - coefficient) == 0
                ]
                # Repeated extents/strides can make more than one producer
                # axis fit the arithmetic.  The dependency then does not prove
                # which axis the loop selects, so do not guess: retaining the
                # full materialization is the correctness-preserving fallback.
                if len(axes) != 1:
                    continue
                axis = axes[0]
                source_name, source_index, identity_indices = identities[dep.name]
                source_step = sympy.simplify(source_index.coeff(identity_indices[axis]))
                if source_step == 0:
                    continue
                selection = (axis, source_step, True)
                previous = selected.get(dep.name)
                if previous is not None and previous != selection:
                    # One staging identity cannot be shrunk along two
                    # different axes (or advanced by two different source
                    # steps) for different consumers.  The old last-writer-
                    # wins behavior made the result depend on operation order.
                    conflicting_selections.add(dep.name)
                    continue
                selected[dep.name] = selection
                advancing_reads.setdefault(dep.name, set()).add(
                    (consumer.get_name(), dep)
                )

        for name in conflicting_selections:
            selected.pop(name, None)

        # Exact-stride normalization can also add a second whole-size identity
        # on the pass-through body output.  Contract a pure identity chain as
        # long as its source has already been selected and its matching local
        # axis is unambiguous.  Only the root reads the external source with an
        # advancing address; descendants read the root's rewritten tile-local
        # scratch at a fixed address.
        changed = True
        while changed:
            changed = False
            for name, (
                source_name,
                source_index,
                identity_indices,
            ) in identities.items():
                if name in selected or source_name not in selected:
                    continue
                op = graph.try_get_buffer(name)
                source = graph.try_get_buffer(source_name)
                if not isinstance(op, ir.ComputedBuffer) or not isinstance(
                    source, ir.ComputedBuffer
                ):
                    continue
                if level_index(op) != level_index(source):
                    continue
                source_axis = selected[source_name][0]
                source_layout = getattr(source, "layout", None)
                layout = getattr(op, "layout", None)
                if (
                    not isinstance(source_layout, FixedLayout)
                    or not isinstance(layout, FixedLayout)
                    or _is_declared_carry_update(op)
                    or _is_declared_carry_update(source)
                ):
                    continue
                source_stride = source_layout.stride[source_axis]
                axes = [
                    dim
                    for dim, size in enumerate(layout.size)
                    if sympy.simplify(size - trip_count) == 0
                    and sympy.simplify(
                        source_index.coeff(identity_indices[dim]) - source_stride
                    )
                    == 0
                ]
                # A chain link must identify exactly one matching local axis.
                # Choosing the first of several matches could contract a
                # different dimension and silently change the copied values.
                if len(axes) != 1:
                    continue
                selected[name] = (axes[0], sympy.S.Zero, False)
                changed = True

        # Prove every selected link can actually be shrunk before mutating any
        # of them.  A loop-var-hinted range is already per-iteration, and a
        # coincidental size match must not make it look like a whole-loop
        # materialization.  Removing such a link here also removes descendants
        # that depended solely on its contraction in the fixed-point pruning
        # below, preventing a partially contracted identity chain.
        for name, (axis, _source_step, _owns_advance) in list(selected.items()):
            producer = graph.try_get_buffer(name)
            if (
                not isinstance(producer, ir.ComputedBuffer)
                or not isinstance(producer.data, (ir.Pointwise, ir.Reduction))
                or axis >= len(producer.data.ranges)
                or axis in _loop_var_hinted_ranges(producer)
                or sympy.simplify(producer.data.ranges[axis] - trip_count) != 0
                or sympy.simplify(producer.layout.size[axis] - 1) == 0
            ):
                selected.pop(name)

        readers_by_source: dict[str, set[tuple[str, object]]] = {}
        for reader in operations:
            for dep in level_reads(reader):
                dependency_name = getattr(dep, "name", None)
                if dependency_name in selected:
                    readers_by_source.setdefault(dependency_name, set()).add(
                        (reader.get_name(), dep)
                    )
        for name in set(selected).intersection(graph.get_output_names()):
            # A graph output has no reader operation, but it is still an
            # externally observable use of the full buffer.
            readers_by_source.setdefault(name, set()).add(("<graph output>", None))
        selected = _prune_unsafe_identity_selections(
            selected,
            {name: identity[0] for name, identity in identities.items()},
            readers_by_source,
            advancing_reads,
        )

        if not selected:
            continue

        group_ids = {
            getattr(graph.try_get_buffer(name), "loop_member").loop_group_id
            for name in selected
        }
        if len(group_ids) != 1:
            continue
        group_id = next(iter(group_ids))
        group_ops = [
            op
            for op in operations
            if getattr(getattr(op, "loop_member", None), "loop_group_id", None)
            == group_id
        ]

        contracted_level_names: set[str] = set()
        retiled_infos = {}
        for name, (axis, source_step, owns_advance) in selected.items():
            producer = graph.try_get_buffer(name)
            assert isinstance(producer, ir.ComputedBuffer)
            old_size = tuple(producer.layout.size)
            divide_result = _divide_ranges(producer, trip_count, [axis])
            if tuple(producer.layout.size) == old_size:
                continue
            contracted_level_names.add(name)
            contracted_names.add(name)
            if divide_result.retiled_info is not None:
                retiled_infos[name] = divide_result.retiled_info

            if owns_advance:
                source_name = identities[name][0]
                if (
                    source_name in graph.graph_input_names
                    and name not in direct_read_roots
                ):
                    direct_read_roots.append(name)
                producer_level = level_index(producer)
                assert producer_level is not None
                reads = [
                    dep
                    for dep in producer.get_read_writes().reads
                    if isinstance(dep, MemoryDep)
                ]
                if len(reads) != 1:
                    continue
                # The source read carries the step in its index too: ``source_step`` times
                # the loop variable. Bound as defaults, because the wrapped inner_fn runs
                # later, after this loop has moved on to the next producer.
                _orig_inner = producer.data.inner_fn

                def _inner_with_loop_term(
                    *args,
                    _o=_orig_inner,
                    _src=identities[name][0],
                    _term=source_step * loop_var,
                ):
                    with V.set_ops_handler(_AddLoopTermHandler(V.ops, _src, _term)):
                        return _o(*args)

                set_inner_fn(producer.data, _inner_with_loop_term)
                invalidate_op_read_writes(producer)

        if not contracted_level_names:
            continue

        if retiled_infos:
            _patch_retiled_load_indexes(
                group_id,
                group_ops,
                retiled_infos,
                operations,
            )

    # Preserve the direct source form for the existing post-layout proof.
    # Until layout selection has proved that the source's device encoding and
    # per-core ownership are compatible, the contracted copy remains the
    # authoritative fallback.  Attaching these records only after every
    # retile rewrite is important: replace_computed_buffer_body deliberately
    # drops a saved record whenever it changes a consumer body.
    identities = {
        op.get_name(): identity
        for op in operations
        if (identity := identity_load(op)) is not None
    }
    # Each root scans every op's reads. The loop only attaches
    # _read_copy_elision_record, which no trace reads, so trace each op once.
    final_reads = _ReadsCache()
    for copy_name in direct_read_roots:
        copy_op = graph.try_get_buffer(copy_name)
        identity = identities.get(copy_name)
        if not isinstance(copy_op, ir.ComputedBuffer) or identity is None:
            continue
        source_name, source_index, identity_indices = identity
        # The staged copy's source read carries the loop term in its index (stage
        # 7.2b). The shape check below is about the copy's own iteration variables,
        # so set the loop term apart: it is what the direct read adds back to its
        # source load, read from the copy's index and not from the record.
        split = _split_loop_term(source_index, {lv for lv, *_ in pending_levels})
        if split is None:
            continue
        loop_term, source_index = split
        source_base = sympy.simplify(
            source_index.xreplace({index: sympy.S.Zero for index in identity_indices})
        )
        source_strides = [
            sympy.simplify(source_index.coeff(index)) for index in identity_indices
        ]
        residual = sympy.simplify(
            source_index
            - source_base
            - sum(
                (
                    stride * index
                    for stride, index in zip(source_strides, identity_indices)
                ),
                sympy.S.Zero,
            )
        )
        if residual != 0 or source_base != 0:
            continue

        readers = []
        for op in operations:
            if not isinstance(op, ir.ComputedBuffer):
                continue
            matching_reads = [
                dep
                for dep in final_reads(op)
                if isinstance(dep, MemoryDep) and dep.name == copy_name
            ]
            if matching_reads:
                readers.append((op, matching_reads))
        candidate_readers = [
            reader for reader in readers if reader[0].get_name() not in contracted_names
        ]
        if len(candidate_readers) != 1 or len(candidate_readers[0][1]) != 1:
            continue
        consumer, (copy_dep,) = candidate_readers[0]
        if isinstance(
            getattr(consumer, "_read_copy_elision_record", None),
            ReadCopyElisionRecord,
        ):
            # A consumer can have multiple eligible staged inputs, but the IR
            # stores one deferred rewrite.  Keep the first stable proposal
            # rather than overwriting it according to incidental traversal
            # order; the remaining copy is still the safe fallback.
            continue
        # _NameSwapHandler intentionally discards the compact copy's constant
        # offset.  A nonzero one would need coordinate decomposition rather
        # than stride substitution, so retain the staging fallback for it.
        copy_offset = sympy.simplify(
            copy_dep.index.xreplace(
                {symbol: sympy.S.Zero for symbol in copy_dep.index.free_symbols}
            )
        )
        if copy_offset != 0:
            continue

        copy_info = getattr(copy_op, "loop_member", None)
        copy_reads = [dep for dep in final_reads(copy_op) if isinstance(dep, MemoryDep)]
        if copy_info is None or len(copy_reads) != 1:
            continue
        full_strides = list(copy_op.layout.stride)
        name_map = {copy_name: (source_name, full_strides, source_strides)}
        consumer_inner = consumer.data.inner_fn

        def direct_inner_fn(
            *args,
            _inner=consumer_inner,
            _map=name_map,
            _loop_terms={copy_name: loop_term},
        ):
            # The swapped-in read keeps the staged copy's loop term in its index
            # (stage 7.2b): the consumer's dim_hints list the loop variable, so
            # per_trip_index pins it in the base coordinates, and the step comes
            # from the index. Only the loads that were swapped get the term.
            with V.set_ops_handler(_NameSwapHandler(V.ops, _map, _loop_terms)):
                return _inner(*args)

        consumer._read_copy_elision_record = ReadCopyElisionRecord(  # type: ignore[attr-defined]
            consumer_name=consumer.get_name(),
            copy_name=copy_name,
            source_name=source_name,
            direct_inner_fn=direct_inner_fn,
        )


def split_multi_ops_in_while_loop_bodies(graph) -> None:
    """CustomPreSchedulingPasses entry point: split fused ops inside WhileLoop bodies.

    Runs split_multi_ops (split_multi_ops.py) against each still-unspliced
    for_each_tile WhileLoop's own body_subgraph.graph, before splice_while_loops
    (the next pass) flattens that body into graph.operations.

    Must run before splice_while_loops: split_multi_ops's origin_in_graph
    lookup finds the FX node that anchors where a new intermediate's node is
    inserted, by searching V.graph.graph -- the FX graph of whichever
    GraphLowering is currently active. A for_each_tile body's ops carry
    origins in body_subgraph.graph's own FX graph, a different object from
    the top-level graph's; splicing flattens the body's IR ops into
    graph.operations but does not re-parent their FX origins into the
    top-level graph. Running split_multi_ops here, while body and FX graph
    still match, lets it find that anchor and split every fused op before
    splicing happens.

    The resulting intermediate ComputedBuffers become ordinary members of
    body_subgraph.graph.operations, so splice_while_loop picks them up like
    any other body op.

    A nested for_each_tile's inner WhileLoop is only reachable through the
    outer body's own body_subgraph.graph.operations (it has not been spliced
    to the top level yet either), so this recurses into a body's operations
    before running split_multi_ops on that body itself. Each level is its own
    independent GraphLowering with its own FX graph, so the relative order
    between an inner and an outer level's split_multi_ops call does not affect
    correctness -- recursing innermost-first here simply mirrors
    splice_while_loops's own nesting discipline.
    """
    from torch._inductor import ir

    from ..split_multi_ops import split_multi_ops

    def visit(ops) -> None:
        for op in list(ops):
            if not isinstance(op, ir.WhileLoop):
                continue
            body_subgraph = getattr(op, "body_subgraph", None)
            body_graph = (
                getattr(body_subgraph, "graph", None) if body_subgraph else None
            )
            if body_graph is None:
                continue
            visit(body_graph.operations)
            with V.set_graph_handler(body_graph):
                split_multi_ops(body_graph)

    visit(flat_view(graph.operations))


def splice_while_loops(graph) -> None:
    """CustomPreSchedulingPasses entry point: splice every for_each_tile WhileLoop.

    Runs to a fixed point (handles nested for_each_tile, whose inner
    WhileLoop only appears after the outer one's body has been spliced in).
    Directly constructs and stamps LoopMember per accepted group from
    ground truth (trip count, loop var, tile_dim_marker resolution, carry
    roles) via _stamp_direct_loop_info -- never hands the group to
    coarse_tile.py's planner for re-inference, since its
    index-coefficient inference runs once per nesting level, blind to prior
    runs, and a level's committed metadata can go stale once a later-spliced
    nested level renames or rewires the buffers it depended on (see
    _stamp_direct_loop_info's own docstring for the full rationale).

    Splicing itself runs outermost-first for a nested for_each_tile: the
    outer WhileLoop is visible in graph.operations immediately, while an
    inner WhileLoop only becomes visible once the outer splice flattens its
    body in on a later iteration of the `while True:` loop below. But ALL
    stamping is deferred to a single final phase, run only after every level
    has been spliced -- i.e. after this function's own `while True:` driver
    has exited. This is necessary, not merely convenient: an op materialized
    only by an INNER level's splice (e.g. an accumulator-add whose write
    buffer is a fresh per-outer-trip allocation) does not exist yet at the
    time an outer level's splice iteration finishes, so stamping outer-first
    per-iteration (the old structure) would call _stamp_direct_loop_info for
    the outer level before that op exists -- it can never receive the outer
    level's tiling contribution, silently corrupting its device-address
    advance. Deferring every _stamp_direct_loop_info call to after the last
    splice guarantees every op that will ever exist for this compile is
    already present before any stamping happens.

    Per-level ops are recorded by NAME (`op.get_name()`, via
    `_recordable_op_names`), never by object reference:
    `_consume_tile_dim_markers`, invoked here on a LATER splice iteration
    for a different, still-nested level, can replace a ComputedBuffer
    object in `graph.operations` via `pass_utils.replace_computed_buffer_body`
    (see `_inline_marker_into_consumer` above), which mints a brand-new
    object at the same list index under the SAME name. An object reference
    collected on an earlier splice iteration would silently go stale by the
    time the stamp phase runs; the name stays stable across such a rebuild
    (the same convention `_consume_tile_dim_markers`'s own docstring
    documents for its marker map). `_recordable_op_names` additionally
    recurses into any still-nested (not yet accepted this iteration)
    ir.WhileLoop found in group_ops, recording its body_subgraph's own
    (already fixed, pre-splice) op names instead of the WhileLoop's own --
    otherwise an op materialized only once THAT WhileLoop is itself spliced
    on a later iteration (e.g. the accumulator-add) would never be recorded
    for this (outer) level at all, since it does not exist as a distinct
    object yet. See `_recordable_op_names`'s own docstring for why those
    names are already fixed and predictable ahead of that later splice.

    Some operations have no predictable pre-splice name: a nested level's
    splice can create carry snapshots, and a marker excluded from an
    ancestor's prospective names can survive as STAR_DEP_KEPT. Each nested
    WhileLoop therefore carries the indices of its accepted ancestors. When
    that loop is later spliced, its final recordable names are appended to
    every ancestor's pending name list. This makes those late-created ops
    members of the complete loop nest instead of a sibling group containing
    only their immediate level. A pre-loop carry copy that the splice
    inserts before the loop (carry ownership, #4838) is appended to the
    ancestors only: it runs once per enclosing trip, outside its own loop.

    Stamping itself still proceeds level-0-first (outermost first) within
    the single final phase: level 0's call stamps first (existing=None,
    loop_group_id=(0,)), and a strictly-inner level's later call resolves
    the SAME live object again by name and APPENDS -- e.g. level 1 onto
    level 0 yields loop_group_id=(0, 1). See the `existing is not None`
    branch inside _stamp_direct_loop_info for why append, not prepend, is
    required here.
    """
    from torch._inductor import ir

    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.wsr.while_loop_bridge import (
        carry_bindings_for,
        elide_forwarded_carry_copies,
        splice_while_loop,
    )

    if logger.isEnabledFor(logging.INFO):
        with timing_recorder.stage("stage:splice_while_loops:log_before"):
            logger.info(
                "BEFORE SPLICE_WHILE_LOOPS\n%s",
                format_operations(top_level(graph.operations)),
            )

    group_idx = 0
    pending_levels: list[tuple[sympy.Symbol, sympy.Expr, int, list[str]]] = []

    while True:
        while_ops = [
            op for op in flat_view(graph.operations) if isinstance(op, ir.WhileLoop)
        ]
        if not while_ops:
            break

        for while_op in while_ops:
            result = try_prove_for_each_tile(while_op)
            if not result.accepted:
                # This backend does not run WhileLoop in general, and a loop left
                # in the graph compiles to wrong results, so refuse it here.
                raise Unsupported(
                    f"WhileLoop {while_op.get_name()} is not a counted for_each_tile "
                    f"loop this backend can run: {result.reason}"
                )

            loop_var = _body_loop_var(while_op)
            if loop_var is None:
                raise Unsupported(
                    f"WhileLoop {while_op.get_name()}: the body has no scalar read of "
                    "its counter to take the loop variable from, so it is not a "
                    "for_each_tile loop this backend can run"
                )

            failure = _lower_counter_indexed_writes(
                while_op, loop_var, result.trip_count
            )
            if failure is not None:
                raise Unsupported(
                    f"WhileLoop {while_op.get_name()}: a write at a position read "
                    "from a carry (as for_each_tile(out=..., out_dim=int) makes) "
                    f"cannot be lowered: {failure}. For out_dim=int, use "
                    "out_dim=Gather with a [trip count, rows] index table, or leave "
                    "out=None."
                )

            # Operations synthesized while splicing this loop (notably a
            # carry snapshot and STAR_DEP_KEPT tile markers) did not exist
            # when any enclosing level recorded its prospective body names.
            # Remember the actual ancestor chain on each still-nested
            # WhileLoop so these late-created operations can be added to all
            # enclosing levels before the final stamping phase.
            ancestor_level_indices = tuple(
                getattr(while_op, "_for_each_tile_ancestor_level_indices", ())
            )

            carries = carry_bindings_for(
                while_op,
                _stacking_carry_indices(while_op, loop_var, result.trip_count),
            )
            names_before_splice = {op.get_name() for op in flat_view(graph.operations)}
            group_ops = splice_while_loop(
                graph,
                while_op,
                carries,
                trip_count=result.trip_count,
            )
            # The splice can also add an op OUTSIDE this loop's body: a
            # carry's pre-loop ownership copy. It runs once per trip of every
            # enclosing level, never per trip of this one, so it joins the
            # ancestors' names below but not this level's.
            group_names = {op.get_name() for op in group_ops}
            pre_loop_names = [
                op.get_name()
                for op in flat_view(graph.operations)
                if op.get_name() not in names_before_splice
                and op.get_name() not in group_names
            ]

            _consume_tile_dim_markers(group_ops, flat_view(graph.operations))

            recordable_names = _recordable_op_names(group_ops)
            for ancestor_idx in ancestor_level_indices:
                ancestor_names = pending_levels[ancestor_idx][3]
                ancestor_name_set = set(ancestor_names)
                for name in (*pre_loop_names, *recordable_names):
                    if name not in ancestor_name_set:
                        ancestor_names.append(name)
                        ancestor_name_set.add(name)

            for op in group_ops:
                if isinstance(op, ir.WhileLoop):
                    op._for_each_tile_ancestor_level_indices = (
                        *ancestor_level_indices,
                        group_idx,
                    )

            pending_levels.append(
                (
                    loop_var,
                    result.trip_count,
                    group_idx,
                    recordable_names,
                )
            )

            group_idx += 1

    # Stamp phase: every level has been spliced, so every op that will ever
    # exist for this compile is present in graph.operations now. Resolve each
    # level's recorded names back to LIVE ir.Operation objects -- never the
    # objects recorded during the splice phase above, which may have gone
    # stale (see this function's own docstring) -- and stamp in level order
    # (group_idx ascending, i.e. outermost first).
    name_to_op = {op.get_name(): op for op in flat_view(graph.operations)}
    for loop_var, trip_count, level_group_idx, op_names in pending_levels:
        missing = [name for name in op_names if name not in name_to_op]
        if missing:
            raise Unsupported(
                f"for_each_tile level {level_group_idx} recorded op(s) "
                f"{missing} that no longer exist in graph.operations at "
                "stamp time"
            )
        resolved_ops = [name_to_op[name] for name in op_names]
        _stamp_direct_loop_info(resolved_ops, loop_var, trip_count, level_group_idx)

    # ``WhileLoop.create`` may have compacted a non-contiguous sliced operand
    # into a full ``[trip_count, tile, ...]`` temporary.  It was outside the
    # loop before splicing but is now an ordinary member of every counted
    # iteration.  Stream one tile through that temporary instead of copying
    # the complete K/V cache on each trip.
    elide_forwarded_carry_copies(graph)
    _contract_exact_stride_input_materializations(graph, pending_levels)

    # A point read keeps its loop term in the index (not rebased to iteration 0).

    if pending_levels:
        # Splicing/unrolling leaves dead carry-snapshot and marker scaffolding
        # behind. The pipeline's deadcode_elimination pass runs before this one,
        # so nothing downstream would otherwise clean this up until scheduling --
        # run it here too so the AFTER dump below reflects the IR later passes
        # actually see, not transient splice debris. Idempotent: a later
        # deadcode_elimination call finds nothing new to remove.
        deadcode_elimination(graph)

    if logger.isEnabledFor(logging.INFO):
        if pending_levels:
            with timing_recorder.stage("stage:splice_while_loops:log_after"):
                logger.info(
                    "AFTER SPLICE_WHILE_LOOPS\n%s",
                    format_operations(top_level(graph.operations)),
                )
        else:
            logger.info("SPLICE_WHILE_LOOPS: no while_loops spliced")

    # Final step: wrap each spliced loop's ops into a LoopNode (nested per
    # level), so every later pass sees the loop as one structural unit. Built
    # here, after the stamp phase, because only then does every op of every
    # level exist and carry its complete loop_group_id (see the docstring).
    # The loop variable of each level is the body's own counter symbol that
    # the stamp phase consumed; the node keeps it. Later passes run against
    # loop_node.OpsView and the nodes are expanded again before scheduling.
    if pending_levels:
        from torch_spyre._inductor.loop_node import collapse

        collapse(
            graph,
            inductions={
                level_group_idx: loop_var
                for loop_var, _trip, level_group_idx, _names in pending_levels
            },
        )
        _take_active_counts(graph)


def _take_active_counts(graph) -> None:
    """Record each ``for_each_tile(active_count=...)`` count on its loop.

    The marker (``spyre::active_count_marker``) is a one-element read of the
    count in the body of the loop it counts. Its read, the count buffer and the
    index over the enclosing loop variables, becomes the ``LoopNode``'s
    ``count_source``, and the marker is removed: it is compile-time only.

    #6506: a loop whose count is read on the device holds no collective. Under
    tensor parallelism each rank reads its own count, so a collective in the
    body could hang or combine tiles of different trips.
    """
    from torch._inductor.dependencies import MemoryDep

    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.ir import SpyreCollectiveKernel
    from torch_spyre._inductor.loop_node import (
        LoopCountSource,
        LoopNode,
        all_ops,
        remove_buffer_op,
    )

    def is_marker(op) -> bool:
        return getattr(op, "active_count_max", None) is not None

    def visit(entries) -> None:
        for node in [e for e in entries if isinstance(e, LoopNode)]:
            visit(node.body)
            markers = [op for op in node.body if is_marker(op)]
            if not markers:
                continue
            if len(markers) > 1:
                raise Unsupported(
                    f"loop {node.get_name()} has {len(markers)} active_count "
                    "markers; a loop has one trip count"
                )
            (marker,) = markers
            reads = [
                d for d in marker.get_read_writes().reads if isinstance(d, MemoryDep)
            ]
            if len(reads) != 1:
                raise Unsupported(
                    f"active_count marker {marker.get_name()} should read exactly "
                    f"one buffer, reads {[d.name for d in reads]}"
                )
            (read,) = reads
            node.count_source = LoopCountSource(
                buffer=read.name,
                index=read.index,
                max_value=int(marker.active_count_max),
            )
            # The enclosing LoopNode now reads the count via ``count_source``
            # (reported as a StarDep read in LoopSchedulerNode), so it takes
            # over the marker's key-role ordering deps. LoopNode.get_operation_name()
            # matches LoopSchedulerNode.get_name(), so resolve_ordering_deps keys
            # the entry directly on the loop.
            remove_buffer_op(graph, marker, taken_over_by=node)
            for op in all_ops(node.body):
                if isinstance(op, SpyreCollectiveKernel):
                    raise Unsupported(
                        f"collective {op.get_name()} inside loop {node.get_name()}, "
                        "whose trip count is read from device memory: every rank "
                        "would run its own count; move the collective before or "
                        "after the loop"
                    )

    # The top-level loops in program order; a loop with no leaf has no marker.
    visit(dict.fromkeys(chain[0] for _, chain in walk_ops(graph.operations) if chain))
    stray = [op.get_name() for op in all_ops(graph.operations) if is_marker(op)]
    if stray:
        raise Unsupported(f"active_count marker(s) {stray} outside any loop")
