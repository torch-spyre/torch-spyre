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

"""Element arrangement contracts, validation, shuffle insertion, and verification.

Operations are classified by how they interact with the stick dimension's
within-stick element order (``StickEABehavior``):

- ``LANE_INDEPENDENT``: output lane ``i`` depends only on input lane ``i`` (or
  a stick broadcast). All non-broadcast full operands must share one EA and the
  output inherits it; mismatched operands in ``{STANDARD, DL16_TO_FP32,
  FP32_TO_DL16}`` can be reconciled by inserting an EA shuffle.
- ``COMMUTATIVE_REDUCE``: reduces across the stick dimension (order-insensitive
  for aligned/masked sticks; eliminates any input stagger so output is STANDARD).
- ``ORDER_SENSITIVE``: depends on absolute lane positions or physical layout
  (``topk``, non-lane-0 indirect indices, ``ReStickifyOpHBM``). Requires
  ``STANDARD`` on the sensitive input edge(s).
- ``GENERATOR``: explicitly changes or defines the element arrangement
  (``dl16tofp32``, ``fp32todl16``, ``qfp8ch``, ``qfp8wt``, ``exx2``,
  ``layernormnorm``/``layernormscale``, or a pure-copy ``shuffle``).

Passes in this module:

- ``validate_ops`` runs after ``propagate_spyre_tensor_layouts`` and rejects
  incompatible EA combinations (e.g. two distinct staggered EAs).
- ``insert_ea_shuffle`` runs after ``finalize_layouts`` and ``insert_restickify``.
  Driven by ``classify_op_ea_contract``, it inserts a ``shuffle`` op for any
  operand whose committed EA does not satisfy the consumer's contract or
  committed output EA (both ``staggered -> STANDARD`` and
  ``STANDARD -> staggered``).
- ``verify_element_arrangements`` runs after all layout, restickify, shuffle,
  and padding passes to verify that no inconsistent EA survived to codegen.
"""

from dataclasses import dataclass, field
from enum import Enum

import sympy

from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    MutationLayoutSHOULDREMOVE,
    Pointwise,
    Reduction,
    Scatter,
    StorageBox,
    TensorBox,
)
from torch._inductor.virtualized import V
from torch_spyre._C import DataFormats, ElementArrangement, SpyreTensorLayout

from .constants import (
    MATMUL_REDUCTION_OPS,
    STAGGERED_EAS,
    is_ea_compatible,
)
from .errors import Unsupported
from .ir import FixedTiledLayout, SpyreConstantFallback
from .logging_utils import get_inductor_logger
from .loop_facts import enclosing_loops, is_looped
from .loop_node import move_before
from .pass_utils import (
    concretize_expr,
    drop_loop_terms,
    indirect_info_from_op,
    is_restickify_coords,
    is_topk,
    origin_in_graph,
    place_copy_in_consumer_loops,
    redirect_computed_buffer_reads,
    try_device_coordinates,
)
from .provenance import decompose_provenance

logger = get_inductor_logger("element_arrangement")

EA = ElementArrangement

_PASS_NAME = "insert_ea_shuffle"
_ALL_EAS = frozenset({EA.STANDARD, *STAGGERED_EAS})
_EXX2_OPS = frozenset({"layernormnorm", "layernormscale"})
_FP8_GENERATOR_OPS = frozenset({"qfp8ch", "qfp8wt", "fp8todl16"})


class StickEABehavior(Enum):
    """How an op interacts with the stick dimension's within-stick element order."""

    LANE_INDEPENDENT = "lane_independent"
    COMMUTATIVE_REDUCE = "commutative_reduce"
    ORDER_SENSITIVE = "order_sensitive"
    GENERATOR = "generator"


@dataclass(frozen=True)
class OpEAContract:
    """Declarative ElementArrangement contract for one IR operation.

    Attributes:
        behavior: Coarse stick-axis EA behavior class.
        required_input_eas: Per-operand hard EA requirements (e.g. ``topk``
            operands, restickify inputs, or non-lane-0 indirect indices that
            must be restored to ``STANDARD``).
        allow_mixed_shuffle: Whether full operands in ``_ALL_EAS`` whose EA
            differs from the op's committed output EA may be reconciled by
            inserting an EA shuffle.
        reason: Concise diagnostic label for logging.
    """

    behavior: StickEABehavior
    required_input_eas: dict[str, ElementArrangement] = field(default_factory=dict)
    allow_mixed_shuffle: bool = False
    reason: str = ""


# ---------------------------------------------------------------------------
# Graph helpers
# ---------------------------------------------------------------------------
def _memory_reads(op) -> list[MemoryDep]:
    return [d for d in op.get_read_writes().reads if isinstance(d, MemoryDep)]


def _has_indirect_access(op, indirect_names) -> bool:
    """True if ``op`` is an indirect scatter/gather (index read or index write)."""
    if isinstance(op.data, Scatter) or indirect_names:
        return True
    read_writes = op.get_read_writes()
    return any(
        isinstance(d, MemoryDep)
        and any(str(s).startswith(("indirect", "tmp")) for s in d.index.free_symbols)
        for d in (*read_writes.reads, *read_writes.writes)
    )


def _committed_layout(graph: GraphLowering, name: str) -> FixedTiledLayout | None:
    buf = graph.try_get_buffer(name)
    if buf is None:
        buf = graph.graph_inputs.get(name)
    if buf is None:
        return None
    layout = buf.get_layout()
    if isinstance(layout, MutationLayoutSHOULDREMOVE):
        layout = layout.real_layout()
    return layout if isinstance(layout, FixedTiledLayout) else None


def _committed_stl(graph: GraphLowering, name: str) -> SpyreTensorLayout | None:
    layout = _committed_layout(graph, name)
    return None if layout is None else layout.device_layout


def _operand_stls(
    graph: GraphLowering, op, indirect_names
) -> dict[str, SpyreTensorLayout]:
    """Committed layout of each non-indirect operand of ``op``, in read order."""
    stls: dict[str, SpyreTensorLayout] = {}
    for dep in _memory_reads(op):
        if dep.name not in indirect_names and dep.name not in stls:
            stl = _committed_stl(graph, dep.name)
            if stl is not None:
                stls[dep.name] = stl
    return stls


def _is_broadcast(stl: SpyreTensorLayout) -> bool:
    """True if every element of a stick is the same (sparse stick dim)."""
    return stl.stride_map[-1] <= 0


def _with_ea(layout: FixedTiledLayout, ea: ElementArrangement) -> FixedTiledLayout:
    """``layout`` with only its element arrangement changed to ``ea``."""
    return FixedTiledLayout(
        layout.device,
        layout.dtype,
        list(layout.size),
        list(layout.stride),
        layout.device_layout.with_element_arrangement(ea),
    )


def _get_compact_buf_info(
    graph: GraphLowering, name: str, stl: SpyreTensorLayout | None
) -> str:
    """Returns compact string: name:shape:ea[flags] for easy grep debugging."""
    layout = _committed_layout(graph, name)
    if stl is None and layout is not None:
        stl = layout.device_layout

    buf = graph.try_get_buffer(name) or graph.graph_inputs.get(name)
    shape = (
        list(layout.size)
        if layout
        else (list(buf.get_size()) if buf and hasattr(buf, "get_size") else "?")
    )
    ea = stl.element_arrangement.name if stl else "NONE"

    flags = []
    if stl and _is_broadcast(stl):
        flags.append("bcast")
    if isinstance(buf, SpyreConstantFallback):
        flags.append("const")
    if isinstance(shape, list) and 1 in shape:
        flags.append("size1")

    flag_str = f"[{','.join(flags)}]" if flags else ""
    return f"{name}:{shape}:{ea}{flag_str}"


def _log_ea_decision(
    op_name: str,
    op_type: str,
    out_shape: list | str,
    out_ea: str,
    in_str: str,
    targets: dict,
    reason: str,
) -> None:
    """Compact, grep-friendly logging for EA shuffle decisions."""
    action = "SELECT" if targets else "SKIP"
    target_str = (
        ", ".join(f"{n}->{ea.name}" for n, ea in targets.items()) if targets else "none"
    )
    logger.debug(
        "[EA-SHUFFLE] %s | op=%s type=%s out=%s:%s | in=[%s] | targets=[%s] | reason=%s",
        action,
        op_name,
        op_type,
        out_shape,
        out_ea,
        in_str,
        target_str,
        reason,
    )
    if action == "SELECT":
        logger.info(
            "[EA-SHUFFLE] INSERT | op=%s | targets=[%s] | in=[%s]",
            op_name,
            target_str,
            in_str,
        )


def _insert_shuffle_op(
    graph: GraphLowering,
    src_name: str,
    target_ea: ElementArrangement,
    before_op,
) -> ComputedBuffer:
    """Insert, just before ``before_op``, a copy of ``src_name`` in ``target_ea``.

    The copy is an ``aten.clone`` lowered from the buffer itself (one FX node
    can lower to several buffers, so the FX node is not a reliable source). Its
    layout is the committed input layout with the EA changed, because a shuffle
    only reorders elements within sticks, padded to whole stick pairs when either
    side is ``DL16_TO_FP32`` so both sides have the same device size. Codegen emits a ``shuffle`` because
    input and output arrangements differ. The copy is tagged ``ea_shuffle``.
    """
    from .lowering import clone as lower_clone

    def _fail(why: str):
        return Unsupported(f"Cannot shuffle {src_name} to {target_ea.name}: {why}")

    src_layout = _committed_layout(graph, src_name)
    if src_layout is None:
        raise _fail("it has no device layout")
    if src_name in graph.graph_inputs:
        src_tb = graph.graph_inputs[src_name]
    else:
        buf = graph.get_buffer(src_name)
        if not isinstance(buf, ComputedBuffer):
            raise _fail(f"it is a {type(buf).__name__}, not a computed buffer")
        src_tb = TensorBox(StorageBox(buf))
    src = src_tb.data.data

    clone_tb = lower_clone(src_tb)
    clone_tb.realize()  # make it a named ComputedBuffer in graph.operations
    shuffle_buf = clone_tb.data.data
    assert isinstance(shuffle_buf, ComputedBuffer), type(shuffle_buf).__name__
    # A buffer with no reads of its own is inlined by make_loader()
    if src_name not in shuffle_buf.get_read_names():
        raise _fail("the copy does not read it")
    shuffle_buf.layout = _with_ea(src_layout, target_ea)
    if EA.DL16_TO_FP32 in (src_layout.device_layout.element_arrangement, target_ea):
        # insert_staggered_ea_padding pads the DL16_TO_FP32 side to whole stick
        # pairs; the shuffle only reorders within sticks, so both sides must match.
        from .padding import _pad_upcast_output

        _pad_upcast_output(
            shuffle_buf,
            shuffle_buf.layout,
            DataFormats.SEN169_FP16.elems_per_stick(),
        )
    shuffle_buf.ea_shuffle = True  # type: ignore[attr-defined]
    if isinstance(src, ComputedBuffer):
        decompose_provenance(
            src,
            (shuffle_buf,),
            pass_name=_PASS_NAME,
            reason="insert EA shuffle",
            inherit_origins=False,
        )
    # Move the copy to just before ``before_op``.
    move_before(graph.operations, before_op, shuffle_buf)

    logger.debug(
        "[EA-SHUFFLE] INSERT_OP | buf=%s src=%s shape=%s %s->%s before=%s",
        shuffle_buf.get_name(),
        src_name,
        list(src_layout.size),
        src_layout.device_layout.element_arrangement.name,
        target_ea.name,
        before_op.get_name(),
    )
    return shuffle_buf


# ---------------------------------------------------------------------------
# validate_ops
# ---------------------------------------------------------------------------
def _get_op_name(op) -> str:
    """Extract the operation name from a node for validation."""
    if not hasattr(op.data, "origins") or not op.data.origins:
        return ""

    # Prefer the origin in the current lowering graph (subgraph-safe); fall back
    # to an arbitrary origin when no graph context is available. That fallback
    # may yield a parent-graph node for a subgraph buffer, which is safe *here*
    # because this function only extracts a name string and never inserts into
    # or mutates a graph. Do not gate graph-mutating logic on the result.
    gl = V.graph
    origin_node = None
    if hasattr(gl, "graph"):
        origin_node = origin_in_graph(op.data.origins, gl.graph)
    if origin_node is None:
        origin_node = next(iter(op.data.origins))

    target = getattr(origin_node, "target", None)
    if target and hasattr(target, "name"):
        full_name = target.name()
        if "::" in full_name:
            # Extract just the operation name (e.g., "add" from "aten::add.Tensor")
            return full_name.split("::")[1].split(".")[0]
        return full_name
    return str(target) if target else str(origin_node)


def validate_ops(graph: GraphLowering) -> None:
    """Validate inputs to ops have compatible ElementArrangements.

    This pass needs to be run after propagate_spyre_tensor_layouts so that it
    has all the required SpyreTensorLayouts. It only reads the graph. A mixed
    STANDARD/staggered pointwise op is accepted here; ``insert_ea_shuffle``
    later shuffles the operands that broadcast cannot reconcile.
    """
    for op in graph.operations:
        if not isinstance(getattr(op, "data", None), Pointwise):
            continue

        inputs = _memory_reads(op)
        if len(inputs) <= 1:
            continue

        names, layouts = [], []
        for inp in inputs:
            # Skip buffers without layouts
            for layout in getattr(V.graph.get_buffer(inp.name), "layouts", ()):
                if isinstance(layout, SpyreTensorLayout):
                    names.append(inp.name)
                    layouts.append(layout)
        if len(layouts) <= 1:
            continue

        eas = [layout.element_arrangement for layout in layouts]
        op_name = _get_op_name(op)

        # layernormnorm/scale legitimately mix in an EXX2 operand
        if op_name in _EXX2_OPS and EA.EXX2 in eas:
            continue

        # Valid patterns (see is_ea_compatible): all operands share one EA, or
        # one non-STANDARD EA is mixed with STANDARD operands (broadcast).
        if not is_ea_compatible(eas):
            args = ", ".join(f'"{n}": {ea}' for n, ea in zip(names, eas))
            raise Unsupported(
                f"Incompatible ElementArrangement in multi-arg op. "
                f"Valid patterns: all inputs share one EA, or one non-STANDARD EA "
                f"broadcast against STANDARD inputs. "
                f"op: {op_name}, args: {args}"
            )


# ---------------------------------------------------------------------------
# EA contract classification (3 stick-axis behaviors + generators)
# ---------------------------------------------------------------------------
class _PureCopyProbe:
    """Minimal OpsHandler that detects whether a Pointwise inner_fn is load-only."""

    def load(self, name, index):
        return ("load", name)

    def __getattr__(self, op_name: str):
        def _op(*args, **kwargs):
            return ("op", op_name)

        return _op


def _is_load_only_pointwise(op: ComputedBuffer) -> bool:
    """True if ``op`` is a pure load/copy Pointwise with no compute ops.

    Mirrors ``SpyreKernel.store``: only a bare ``TensorAccess`` (load-only
    ``inner_fn``) lowers to ``IDENTITY_OP`` / ``SHUFFLE_OP`` / ``RESTICKIFY_OP``.
    """
    if not isinstance(op.data, Pointwise):
        return False
    inner_fn = getattr(op.data, "inner_fn", None)
    ranges = getattr(op.data, "ranges", None)
    if inner_fn is None or ranges is None:
        return False
    try:
        idx = [sympy.Symbol(f"_ea_probe_{i}") for i in range(len(ranges))]
        with V.set_ops_handler(_PureCopyProbe()):
            res = inner_fn(idx)
        return isinstance(res, tuple) and len(res) == 2 and res[0] == "load"
    except Exception:
        # Conservative fallback for symbolic/mock ops so verification never crashes.
        return True


def _write_dep(op: ComputedBuffer) -> MemoryDep | None:
    writes = [d for d in op.get_read_writes().writes if isinstance(d, MemoryDep)]
    return writes[0] if len(writes) == 1 else None


def _has_size1_stick(stl: SpyreTensorLayout, dep: MemoryDep | None) -> bool:
    """True if ``stl`` has a broadcast or single-element stick under ``dep``."""
    if _is_broadcast(stl):
        return True
    if dep is None:
        return False
    coords = try_device_coordinates(stl, dep, None)
    if not coords:
        return False
    stick_vars = coords[-1].free_symbols
    return all(concretize_expr(dep.ranges[v]) == 1 for v in stick_vars)


def _is_restickify_buffer(
    graph: GraphLowering, op: ComputedBuffer, out_stl: SpyreTensorLayout
) -> bool:
    """True if ``op`` is a single-input Pointwise that changes the stick dim."""
    if not isinstance(op.data, Pointwise):
        return False
    reads = _memory_reads(op)
    if len(reads) != 1:
        return False
    in_dep = reads[0]
    in_stl = _committed_stl(graph, in_dep.name)
    out_dep = _write_dep(op)
    if in_stl is None or out_dep is None:
        return False
    in_coords = try_device_coordinates(in_stl, in_dep, None)
    out_coords = try_device_coordinates(out_stl, out_dep, None)
    if not in_coords or not out_coords:
        return False
    return is_restickify_coords(in_coords, out_coords)


def _is_dtype_conversion(
    graph: GraphLowering,
    op: ComputedBuffer,
    out_layout: FixedTiledLayout,
    stls: dict[str, SpyreTensorLayout],
) -> bool:
    """True if ``op`` is a single-input dtype/format conversion."""
    if (
        not isinstance(op.data, Pointwise)
        or isinstance(op.data, Scatter)
        or len(stls) != 1
    ):
        return False
    in_name, in_stl = next(iter(stls.items()))
    in_layout = _committed_layout(graph, in_name)
    if in_layout is None:
        return False
    if in_stl.device_dtype != out_layout.device_layout.device_dtype:
        return True
    return in_layout.dtype != out_layout.dtype


def _is_stick_dim_reduction(
    graph: GraphLowering, op: ComputedBuffer, stls: dict[str, SpyreTensorLayout]
) -> bool:
    """True if ``op`` reduces across the stick dimension of its input."""
    if not isinstance(op.data, Reduction) or len(stls) != 1:
        return False
    reads = _memory_reads(op)
    out_dep = _write_dep(op)
    if len(reads) != 1 or out_dep is None:
        return False
    in_dep = reads[0]
    in_stl = stls.get(in_dep.name)
    if in_stl is None:
        return False
    in_coords = try_device_coordinates(in_stl, in_dep, None)
    if not in_coords:
        return False
    reduction_vars = in_dep.index.free_symbols - out_dep.index.free_symbols
    return bool(reduction_vars & in_coords[-1].free_symbols)


def _indirect_index_required_eas(
    graph: GraphLowering, op: ComputedBuffer, indirect_names: set[str]
) -> dict[str, ElementArrangement]:
    """Return ``{idx_name: STANDARD}`` for staggered indirect indices not at lane 0.

    An indirect index tensor read only at lane 0 of each stick is invariant under
    staggered arrangements (#4714). Any other staggered indirect index is
    order-sensitive and must be restored to ``STANDARD`` before gather/scatter
    (#6849).
    """
    required: dict[str, ElementArrangement] = {}
    if not indirect_names:
        return required
    for dep in _memory_reads(op):
        if dep.name not in indirect_names or dep.name in required:
            continue
        if isinstance(graph.try_get_buffer(dep.name), SpyreConstantFallback):
            continue
        stl = _committed_stl(graph, dep.name)
        if stl is None or stl.element_arrangement not in STAGGERED_EAS:
            continue
        if _is_broadcast(stl):
            continue
        coords = try_device_coordinates(stl, dep, None)
        if coords is not None and coords[-1] == sympy.S.Zero:
            continue
        required[dep.name] = EA.STANDARD
    return required


def classify_op_ea_contract(graph: GraphLowering, op: ComputedBuffer) -> OpEAContract:
    """Classify ``op`` into its stick-axis EA contract.

    Every ``ComputedBuffer`` (``Pointwise`` or ``Reduction``) falls into one of
    four behaviors: ``GENERATOR``, ``ORDER_SENSITIVE``, ``COMMUTATIVE_REDUCE``,
    or ``LANE_INDEPENDENT``. Both ``insert_ea_shuffle`` and
    ``verify_element_arrangements`` consume this contract as their single source
    of truth.
    """
    out_layout = _committed_layout(graph, op.get_name())
    if out_layout is None:
        return OpEAContract(StickEABehavior.LANE_INDEPENDENT, reason="no_out_layout")
    out_stl = out_layout.device_layout
    out_ea = out_stl.element_arrangement

    indirect_names, _, _ = indirect_info_from_op(op)
    stls = _operand_stls(graph, op, indirect_names)
    stls_no_const = _without_constants(graph, stls)
    op_name = _get_op_name(op)

    # 1. Explicit EA generators / special formats.
    if op_name in _EXX2_OPS or op_name in _FP8_GENERATOR_OPS:
        return OpEAContract(StickEABehavior.GENERATOR, reason=f"special_op:{op_name}")
    if isinstance(op.data, Reduction) and op.data.reduction_type == "exx2":
        return OpEAContract(StickEABehavior.GENERATOR, reason="exx2_reduction")
    if (
        isinstance(op.data, Reduction)
        and op.data.reduction_type in MATMUL_REDUCTION_OPS
    ):
        return OpEAContract(StickEABehavior.GENERATOR, reason="matmul_reduction")

    # 2. Order-sensitive ops: topk, restickify, and non-lane-0 indirect indices.
    if is_topk(op):
        required = {n: EA.STANDARD for n in stls_no_const}
        return OpEAContract(
            StickEABehavior.ORDER_SENSITIVE,
            required_input_eas=required,
            allow_mixed_shuffle=False,
            reason="topk_requires_STANDARD",
        )

    if _is_restickify_buffer(graph, op, out_stl):
        required = {n: EA.STANDARD for n in stls_no_const}
        return OpEAContract(
            StickEABehavior.ORDER_SENSITIVE,
            required_input_eas=required,
            allow_mixed_shuffle=False,
            reason="restickify_requires_STANDARD",
        )

    if _is_dtype_conversion(graph, op, out_layout, stls):
        return OpEAContract(StickEABehavior.GENERATOR, reason="dtype_conversion")

    if _has_indirect_access(op, indirect_names):
        idx_required = _indirect_index_required_eas(graph, op, indirect_names)
        return OpEAContract(
            StickEABehavior.ORDER_SENSITIVE,
            required_input_eas=idx_required,
            allow_mixed_shuffle=False,
            reason=(
                "indirect_index_requires_STANDARD"
                if idx_required
                else "indirect_access_skip"
            ),
        )

    # Pure load-only copy changing EA within _ALL_EAS is itself a SHUFFLE_OP
    # (only when not indirect, matching SpyreKernel.store).
    if _is_load_only_pointwise(op) and len(stls) == 1:
        in_ea = next(iter(stls.values())).element_arrangement
        if in_ea != out_ea and {in_ea, out_ea} <= _ALL_EAS:
            return OpEAContract(StickEABehavior.GENERATOR, reason="ea_shuffle_copy")

    # 3. Stick-dim reductions are commutative (eliminate stick stagger).
    if _is_stick_dim_reduction(graph, op, stls_no_const):
        return OpEAContract(
            StickEABehavior.COMMUTATIVE_REDUCE,
            allow_mixed_shuffle=False,
            reason="stick_dim_reduction",
        )

    # 4. Lane-independent ops (pointwise and non-stick reductions).
    return OpEAContract(
        StickEABehavior.LANE_INDEPENDENT,
        allow_mixed_shuffle=True,
        reason="lane_independent",
    )


# ---------------------------------------------------------------------------
# mark the ops that need a shuffle
# ---------------------------------------------------------------------------
def _check_staggered_eas(op, stls: dict[str, SpyreTensorLayout]) -> None:
    staggered = {s.element_arrangement for s in stls.values()} & STAGGERED_EAS
    if len(staggered) > 1:
        raise Unsupported(
            f"Cannot shuffle {op.get_name()}: multi-arg op with multiple "
            f"staggered EAs not supported: {sorted(e.name for e in staggered)}"
        )


def _check_indirect_op(op, stls: dict[str, SpyreTensorLayout]) -> None:
    distinct = {s.element_arrangement for s in stls.values() if not _is_broadcast(s)}
    if len(distinct) > 1:
        raise Unsupported(
            f"Cannot shuffle {op.get_name()}: mixed element arrangements "
            f"({sorted(e.name for e in distinct)}) in an indirect access op"
        )


def _shuffle_targets_with_reason(
    stls: dict[str, SpyreTensorLayout], out_ea: ElementArrangement
) -> tuple[dict[str, ElementArrangement], str]:
    """Operands to shuffle, mapped to the EA to shuffle them to (``out_ea``).

    Broadcast operands are ignored: a sparse stick has a single element, so its
    arrangement is unobservable. Supports both directions (``staggered -> STANDARD``
    and ``STANDARD -> staggered``) whenever every involved EA is in ``_ALL_EAS``
    and no operand needs to jump directly between two distinct staggered EAs.
    """
    if not stls:
        return {}, "no_operands"

    full = {n: s for n, s in stls.items() if not _is_broadcast(s)}
    full_eas = {s.element_arrangement for s in full.values()}

    if not full:
        return {}, "all_broadcast"
    if not ({out_ea, *full_eas} <= _ALL_EAS):
        return {}, "invalid_ea"
    if len(full_eas & STAGGERED_EAS) > 1:
        return {}, "multiple_staggered_eas"
    if out_ea in STAGGERED_EAS and any(
        ea in STAGGERED_EAS and ea != out_ea for ea in full_eas
    ):
        return {}, "conflicting_staggered_ea"

    targets = {n: out_ea for n, s in full.items() if s.element_arrangement != out_ea}
    if not targets:
        return {}, "already_matched"

    reason = (
        "mixed_ea_needs_shuffle"
        if (EA.STANDARD in full_eas and bool(full_eas & STAGGERED_EAS))
        else "operand_ea_differs_from_output"
    )
    return targets, reason


def _without_constants(
    graph: GraphLowering, stls: dict[str, SpyreTensorLayout]
) -> dict[str, SpyreTensorLayout]:
    return {
        n: s
        for n, s in stls.items()
        if not isinstance(graph.try_get_buffer(n), SpyreConstantFallback)
    }


def _mark_mismatched_ea(
    graph: GraphLowering,
) -> list[tuple[ComputedBuffer, dict[str, ElementArrangement]]]:
    """Mark ops with operands whose EA must be shuffled to satisfy their contract.

    Returns ``(op, {operand name: target EA})`` for each such op.
    """
    marked = []
    for op in graph.operations:
        if not (
            isinstance(op, ComputedBuffer)
            and isinstance(op.data, (Pointwise, Reduction))
        ):
            continue
        out_stl = _committed_stl(graph, op.get_name())
        if out_stl is None:
            continue

        indirect_names, _, _ = indirect_info_from_op(op)
        stls = _operand_stls(graph, op, indirect_names)
        stls_no_const = _without_constants(graph, stls)
        contract = classify_op_ea_contract(graph, op)

        op_name = op.get_name()
        op_type = type(op.data).__name__
        out_shape = (
            list(op.layout.size)
            if hasattr(op, "layout") and hasattr(op.layout, "size")
            else (list(op.get_size()) if hasattr(op, "get_size") else "?")
        )
        out_ea_name = out_stl.element_arrangement.name
        in_str = ", ".join(_get_compact_buf_info(graph, n, s) for n, s in stls.items())

        if contract.behavior in (
            StickEABehavior.GENERATOR,
            StickEABehavior.COMMUTATIVE_REDUCE,
        ):
            continue

        if contract.behavior == StickEABehavior.ORDER_SENSITIVE:
            if _has_indirect_access(op, indirect_names):
                _check_indirect_op(op, stls)
            targets: dict[str, ElementArrangement] = {}
            for name, req_ea in contract.required_input_eas.items():
                stl = _committed_stl(graph, name)
                if stl is not None and stl.element_arrangement != req_ea:
                    targets[name] = req_ea
            reason = contract.reason if targets else f"{contract.reason}_already_ok"
            _log_ea_decision(
                op_name, op_type, out_shape, out_ea_name, in_str, targets, reason
            )
            if targets:
                marked.append((op, targets))
            continue

        # LANE_INDEPENDENT
        if not stls_no_const:
            continue
        _check_staggered_eas(op, stls_no_const)
        if _has_size1_stick(out_stl, _write_dep(op)):
            # Output has a single-element/broadcast stick; element order is
            # unobservable as long as full operands agree with each other.
            full = {n: s for n, s in stls_no_const.items() if not _is_broadcast(s)}
            if len({s.element_arrangement for s in full.values()}) <= 1:
                continue
        targets, reason = _shuffle_targets_with_reason(
            stls_no_const, out_stl.element_arrangement
        )
        _log_ea_decision(
            op_name, op_type, out_shape, out_ea_name, in_str, targets, reason
        )
        if targets:
            marked.append((op, targets))
    return marked


# ---------------------------------------------------------------------------
# insert the shuffles at the marked locations
# ---------------------------------------------------------------------------
def _loop_info_for_shuffle(op, src: str, shuffle_buf: ComputedBuffer):
    """Make ``shuffle_buf`` a member of ``op``'s loops; return the term it takes.

    The same placement as a restickify (``pass_utils.place_copy_in_consumer_loops``):
    the copy tiles what the consumer tiles when its source is a tiled stage of a
    shared loop, and otherwise is a fixed whole-operand copy. When the consumer's
    read of ``src`` advances with a shared loop, that term moves to the copy. Returns None when no term moves.
    """
    if not enclosing_loops(op):
        return None
    reads = [d for d in _memory_reads(op) if d.name == src]
    if len(reads) > 1 and len({sympy.sympify(d.index) for d in reads}) > 1:
        raise Unsupported(
            f"Cannot shuffle {src} for {op.get_name()} inside a loop: it is read "
            "at several indices, so its per-trip advance cannot be assigned to "
            "one read"
        )
    return place_copy_in_consumer_loops(
        shuffle_buf, src, op, reads[0] if reads else None
    )


def insert_ea_shuffle(graph: GraphLowering) -> None:
    """Insert a shuffle before every op marked by ``_mark_mismatched_ea``.

    A (buffer, EA) pair is shuffled once and the shuffle is shared by all the
    ops that read it. A consumer inside a loop gets its own shuffle, which joins
    the consumer's loops (see ``_loop_info_for_shuffle``).
    """
    marked = _mark_mismatched_ea(graph)
    shuffles: dict[tuple, str] = {}
    for op, targets in marked:
        looped = is_looped(op)
        name_map: dict[str, str] = {}
        moved_terms: dict = {}
        for src, ea in targets.items():
            key = (src, ea, op.get_name() if looped else None)
            if key not in shuffles:
                shuffle_buf = _insert_shuffle_op(graph, src, ea, op)
                shuffles[key] = shuffle_buf.get_name()
                term = _loop_info_for_shuffle(op, src, shuffle_buf)
                if term is not None:
                    moved_terms[src] = term
            name_map[src] = shuffles[key]
        drop_loop_terms(op, moved_terms)
        redirect_computed_buffer_reads(
            op,
            name_map,
            graph.operations,
            pass_name=_PASS_NAME,
            reason="read EA-shuffled operands",
        )
    if shuffles:
        logger.info(
            "[EA-SHUFFLE] SUMMARY | ops_marked=%d shuffles_inserted=%d",
            len(marked),
            len(shuffles),
        )


# ---------------------------------------------------------------------------
# Post-pass EA invariant verifier
# ---------------------------------------------------------------------------
def verify_element_arrangements(graph: GraphLowering) -> None:
    """Verify that every op in ``graph`` satisfies its ElementArrangement contract.

    Runs after ``insert_restickify``, ``insert_ea_shuffle``,
    ``enforce_indirect_access_layout``, ``insert_post_mutation_restickify``, and
    ``insert_staggered_ea_padding`` so that any silent EA drop or unresolved
    mismatch fails loudly at compile time instead of producing permuted values
    on device.
    """
    for op in graph.operations:
        if not (
            isinstance(op, ComputedBuffer)
            and isinstance(op.data, (Pointwise, Reduction))
        ):
            continue
        out_stl = _committed_stl(graph, op.get_name())
        if out_stl is None:
            continue

        contract = classify_op_ea_contract(graph, op)
        if contract.behavior in (
            StickEABehavior.GENERATOR,
            StickEABehavior.COMMUTATIVE_REDUCE,
        ):
            continue

        indirect_names, _, _ = indirect_info_from_op(op)
        stls = _operand_stls(graph, op, indirect_names)
        stls_no_const = _without_constants(graph, stls)

        if contract.behavior == StickEABehavior.ORDER_SENSITIVE:
            for name, req_ea in contract.required_input_eas.items():
                stl = _committed_stl(graph, name)
                if stl is not None and stl.element_arrangement != req_ea:
                    raise Unsupported(
                        f"verify_element_arrangements: op {op.get_name()} "
                        f"({contract.reason}) requires {name} to have "
                        f"{req_ea.name}, got {stl.element_arrangement.name}"
                    )
            if _has_indirect_access(op, indirect_names):
                _check_indirect_op(op, stls)
            continue

        # LANE_INDEPENDENT: all non-broadcast full operands must share a single
        # EA, and for non-broadcast outputs that EA must match the output EA
        # (unless an operand carries a special non-staggered EA like QFP8WT).
        full = {n: s for n, s in stls_no_const.items() if not _is_broadcast(s)}
        if not full:
            continue
        full_eas = {s.element_arrangement for s in full.values()}
        if not (full_eas <= _ALL_EAS):
            continue
        if len(full_eas) > 1:
            args = ", ".join(
                f"{n}:{s.element_arrangement.name}" for n, s in full.items()
            )
            raise Unsupported(
                f"verify_element_arrangements: lane-independent op "
                f"{op.get_name()} still has mixed full-operand EAs [{args}] "
                f"after insert_ea_shuffle"
            )
        (input_ea,) = full_eas
        out_ea = out_stl.element_arrangement
        if (
            out_ea in _ALL_EAS
            and input_ea != out_ea
            and not _has_size1_stick(out_stl, _write_dep(op))
        ):
            raise Unsupported(
                f"verify_element_arrangements: lane-independent op "
                f"{op.get_name()} reads {input_ea.name} operand(s) "
                f"{sorted(full)} but writes {out_ea.name} output"
            )
