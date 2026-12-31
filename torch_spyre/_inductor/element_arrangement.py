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

"""Element arrangement passes.

``validate_ops`` validates the operands of a multi-arg op are compatible and
raises Unsupported when not compatible. It runs after
``propagate_spyre_tensor_layouts`` pass.

``insert_ea_shuffle`` runs after ``finalize_layouts`` commits the layouts and
after ``insert_restickify``. It finds the ops that mix STANDARD and
staggered operands and not broadcast (layout propagation case 3.3), the copies
from a DL16_TO_FP32 operand into a mutation target short of whole stick pairs,
the reductions along the stick of a staggered operand whose live elements
coordinate masking cannot select, the matmuls whose staggered operands cannot
be read in place, the staggered index of an indirect access, and the one-operand
copies that un-stagger an operand while moving its stick. It inserts a shuffle op
for each EA mismatched operand. The committed output EA is retained, so layouts
are not re-propagated. It first marks all such ops, then inserts the shuffles.
"""

import sympy
import torch

from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    MutationLayoutSHOULDREMOVE,
    Pointwise,
    Reduction,
    Scan,
    Scatter,
    StorageBox,
    TensorBox,
)
from torch._inductor.virtualized import V
from torch_spyre._C import ElementArrangement, SpyreTensorLayout

from .constants import BATCH_MATMUL_OP, STAGGERED_EAS, is_ea_compatible
from .errors import Unsupported
from .ir import FixedTiledLayout, SpyreConstantFallback
from .logging_utils import get_inductor_logger
from .loop_facts import enclosing_loops, is_looped
from .loop_node import all_ops, flat_view, move_before
from .pass_utils import (
    concretize_expr,
    drop_loop_terms,
    identify_matmul_inputs,
    indirect_info_from_op,
    is_scan,
    is_topk,
    place_copy_in_consumer_loops,
    redirect_computed_buffer_reads,
    reduced_loop_vars,
    try_device_coordinates,
)
from .nonstick_dim_order import redirect_deferred_reorders
from .optimizer.graph import GraphNode, SpyreOptimizationGraph
from .provenance import decompose_provenance

logger = get_inductor_logger("element_arrangement")

EA = ElementArrangement

_PASS_NAME = "insert_ea_shuffle"
_ALL_EAS = frozenset({EA.STANDARD, *STAGGERED_EAS})
_EXX2_OPS = frozenset({"layernormnorm", "layernormscale"})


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


def _committed_layout(node: GraphNode) -> FixedTiledLayout | None:
    """The layout ``finalize_layouts`` committed for ``node``'s output, as its
    op (or graph input) holds it; through a mutation, its target's."""
    layout = node.op.get_layout()
    if isinstance(layout, MutationLayoutSHOULDREMOVE):
        layout = layout.real_layout()
    return layout if isinstance(layout, FixedTiledLayout) else None


def _committed_stl(node: GraphNode) -> SpyreTensorLayout | None:
    layout = _committed_layout(node)
    return None if layout is None else layout.device_layout


def _operands(sog: SpyreOptimizationGraph, node: GraphNode) -> dict[str, GraphNode]:
    """The node each read of ``node`` reads, by the name its op loads."""
    return {dep.name: parent for parent, dep in sog.reads(node)}


def _operand_stls(
    sog: SpyreOptimizationGraph, node: GraphNode, indirect_names
) -> dict[str, SpyreTensorLayout]:
    """Committed layout of each non-indirect operand of ``node``, in read order."""
    stls: dict[str, SpyreTensorLayout] = {}
    for parent, dep in sog.reads(node):
        name = dep.name
        if isinstance(dep, MemoryDep) and name not in indirect_names:
            if name not in stls and (stl := _committed_stl(parent)) is not None:
                stls[name] = stl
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


def _get_compact_buf_info(node: GraphNode, stl: SpyreTensorLayout | None) -> str:
    """Returns compact string: name:shape:ea[flags] for easy grep debugging."""
    layout = _committed_layout(node)
    if stl is None and layout is not None:
        stl = layout.device_layout

    buf = node.op
    shape = (
        list(layout.size)
        if layout
        else (list(buf.get_size()) if hasattr(buf, "get_size") else "?")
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
    return f"{node.name}:{shape}:{ea}{flag_str}"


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


def _no_log(*args, **kwargs) -> None:
    pass


def _insert_shuffle_op(
    graph: GraphLowering,
    source: GraphNode,
    target_ea: ElementArrangement,
    before_op,
) -> ComputedBuffer:
    """Insert, just before ``before_op``, a copy of ``source`` in ``target_ea``.

    The copy is an ``aten.clone`` lowered from the buffer itself (one FX node
    can lower to several buffers, so the FX node is not a reliable source). Its
    layout is the committed input layout with the EA changed, because a shuffle
    only reorders elements within sticks. Codegen emits a ``shuffle`` because
    input and output arrangements differ. The copy is tagged ``ea_shuffle``.
    ``insert_staggered_ea_padding`` pads it to whole write groups, like any copy
    out of ``DL16_TO_FP32``.
    """
    from .lowering import clone as lower_clone

    src_name = source.name

    def _fail(why: str):
        return Unsupported(f"Cannot shuffle {src_name} to {target_ea.name}: {why}")

    src_layout = _committed_layout(source)
    if src_layout is None:
        raise _fail("it has no device layout")
    if isinstance(source.op, TensorBox):  # a graph input
        src_tb = source.op
    else:
        buf = source.op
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
    origins = getattr(op.data, "origins", None)
    if not origins:
        return ""

    # A buffer lowered inside a HOP's subgraph (a ``while_loop`` body from
    # for_each_tile, or a reused invoke_subgraph / nested_compile_region)
    # inherits the ambient origins of the enclosing lowering context -- the
    # HOP call node itself and its subgraph get_attr nodes, which all live in
    # the *parent* graph -- in addition to its own subgraph's compute node.
    # Matching against the current lowering graph (``V.graph``) is not a safe
    # way to pick the real one out: after splicing, the parent graph that
    # holds the HOP *is* the current lowering graph, while the subgraph's own
    # compute node still points at its original (pre-splice) graph object, so
    # a graph-identity match would select the enclosing HOP node instead.
    # Skip origins whose graph holds a HOP call and take the first of what
    # remains; when every origin belongs to such a graph (no subgraph node
    # survived, or there was no HOP at all -- the common, non-loop case),
    # fall back to the first origin overall. That matches what the non-loop
    # case has always resolved to: the old origin_in_graph's own fallback was
    # also the first origin. Taking the *last* candidate instead broke that
    # case -- a reshape fused right after a layer_norm picks the reshape's
    # own node as last, not the layernormnorm node that produced the EXX2
    # buffer, so the EXX2 exemption below stopped matching.
    hop_graphs = {
        n.graph
        for n in origins
        if isinstance(getattr(n, "target", None), torch._ops.HigherOrderOperator)
    }
    candidates = [n for n in origins if n.graph not in hop_graphs]
    origin_node = (candidates or list(origins))[0]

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
    for op in all_ops(graph.operations):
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
    arrangement is unobservable. Only the full operands decide whether the
    arrangements are mixed.
    """
    if not stls:
        return {}, "no_operands"

    full = {n: s for n, s in stls.items() if not _is_broadcast(s)}
    full_eas = {s.element_arrangement for s in full.values()}

    if not full:
        return {}, "all_broadcast"
    if EA.STANDARD not in full_eas or not (full_eas & STAGGERED_EAS):
        return {}, "no_mixed_ea"
    if not ({out_ea, *full_eas} <= _ALL_EAS):
        return {}, "invalid_ea"

    targets = {n: out_ea for n, s in full.items() if s.element_arrangement != out_ea}
    if not targets:
        return {}, "already_matched"

    return targets, "mixed_ea_needs_shuffle"


def _staggered_stick_reductions(op, stls: dict[str, SpyreTensorLayout]) -> set[str]:
    """Staggered operands that ``op`` reduces along their stick, past masking's reach.

    Coordinate masking keeps the live elements of a stick-unaligned dim as one run at
    its end, which a staggered arrangement breaks up unless the last write group
    holds at most its first run or lacks only its last run
    (``stick_reduction_reads_padding``). In STANDARD order they are that run, so
    these operands are shuffled first.

    A matmul is not one of these: whether its staggered operand needs a shuffle
    depends on whether it is x or y, for every K, not on masking.
    """
    from .padding import stick_reduction_reads_padding

    if not isinstance(op.data, Reduction) or op.data.reduction_type == BATCH_MATMUL_OP:
        return set()
    (out_dep,) = op.get_read_writes().writes
    names = set()
    for dep in _memory_reads(op):
        stl = stls.get(dep.name)
        if stl is None or stl.element_arrangement not in STAGGERED_EAS:
            continue
        coords = try_device_coordinates(stl, dep, None)
        if coords is None:
            continue
        stick_vars = coords[-1].free_symbols & reduced_loop_vars((dep,), out_dep)
        if any(
            stick_reduction_reads_padding(
                stl.element_arrangement,
                stl.device_size[-1],
                concretize_expr(dep.ranges[var]),
            )
            for var in stick_vars
        ):
            names.add(dep.name)
    return names


def _copies_into_partial_stick_pair(
    node: GraphNode, stls: dict[str, SpyreTensorLayout]
) -> bool:
    """True if ``op`` copies a DL16_TO_FP32 operand into a mutation target that
    ends inside a write group (``write_group_elems``), e.g. at an odd FP32 stick.

    Such a copy un-staggers whole stick pairs, so it writes past the target. A
    buffer the op owns is padded to whole pairs instead
    (``insert_staggered_ea_padding``), but a mutation target, e.g. a graph input
    written by ``copy_``, cannot be: the operand is shuffled into a padded buffer
    first, and the op copies the sticks the target holds.
    """
    from .padding import write_group_elems, write_group_shortfall

    op = node.op
    if not isinstance(op.data, Pointwise) or len(stls) != 1:
        return False
    if not isinstance(op.get_layout(), MutationLayoutSHOULDREMOVE):
        return False
    (stl,) = stls.values()
    if stl.element_arrangement != EA.DL16_TO_FP32 or _is_broadcast(stl):
        return False
    out_layout = _committed_layout(node)
    if (
        out_layout is None
        or out_layout.device_layout.element_arrangement != EA.STANDARD
    ):
        return False
    out_stl = out_layout.device_layout
    group_elems = write_group_elems(
        (stl.element_arrangement, out_stl.element_arrangement),
        (stl.device_size[-1], out_stl.device_size[-1]),
    )
    return write_group_shortfall(op, out_layout, group_elems) is not None


def _matmul_shuffle_targets(
    op, stls: dict[str, SpyreTensorLayout], out_ea: ElementArrangement
) -> dict[str, ElementArrangement]:
    """Operands of a matmul to shuffle to STANDARD.

    A staggered x is shuffled: its K order would pair its elements with the wrong
    rows of y. A y staggered along N is read in place when the output carries its
    arrangement (``_matmul_output_arrangement`` in layout propagation), since each
    output column comes from one column of y; otherwise it is shuffled too.
    """
    (out_dep,) = op.get_read_writes().writes
    x_dep, y_dep = identify_matmul_inputs(_memory_reads(op), out_dep)
    targets = {}
    for dep in (x_dep, y_dep):
        stl = stls.get(dep.name)
        if stl is None or stl.element_arrangement == EA.STANDARD or _is_broadcast(stl):
            continue
        keeps_order = (
            dep is y_dep
            and dep.name != x_dep.name
            and stl.element_arrangement == out_ea
        )
        if not keeps_order:
            targets[dep.name] = EA.STANDARD
    # Layout propagation gives the output y's arrangement only when y is read in
    # place (``_matmul_output_arrangement``), so the two must agree here.
    y_stl = stls.get(y_dep.name)
    assert out_ea == EA.STANDARD or (
        y_dep.name not in targets
        and y_stl is not None
        and y_stl.element_arrangement == out_ea
    ), f"{op.get_name()}: a {out_ea.name} matmul output needs y in {out_ea.name}"
    return targets


def _staggered_index_targets(
    operands: dict[str, GraphNode], indirect_names
) -> dict[str, ElementArrangement]:
    """Staggered index operands of an indirect access, mapped to STANDARD.

    A gather or scatter reads its index element by element as an address, so a
    staggered index (the int64 index of a float16 ``topk``, which goes through
    float32) would give each position another position's index.
    """
    return {
        name: EA.STANDARD
        for name in indirect_names
        if name in operands
        and (stl := _committed_stl(operands[name])) is not None
        and stl.element_arrangement in STAGGERED_EAS
    }


def _stick_moving_pointwise_targets(
    op, out_stl: SpyreTensorLayout, stls: dict[str, SpyreTensorLayout]
) -> dict[str, ElementArrangement]:
    """Staggered operand of a one-operand pointwise that moves its stick, to STANDARD.

    A one-operand pointwise from a staggered operand into a STANDARD output of the
    same device dtype changes the EA itself, as a ``shuffle`` that reorders elements
    within the sticks it reads, so the operand's stick must advance with the
    output's. When the op moves or broadcasts the stick instead (widening a
    staggered index with ``x[..., None].expand(..., n)``), the operand is shuffled
    first and the op runs on STANDARD data. That holds whatever the op computes, so
    a copy and an elementwise op alike are covered. A restickify
    (``is_restickify_op``) is marked earlier; this covers the broadcast onto a new
    stick dim, which is not one.
    """
    if not isinstance(op.data, Pointwise) or len(stls) != 1:
        return {}
    ((name, stl),) = stls.items()
    if (
        stl.element_arrangement not in STAGGERED_EAS
        or out_stl.element_arrangement != EA.STANDARD
        or stl.device_dtype != out_stl.device_dtype
        or _is_broadcast(stl)
    ):
        return {}
    (out_dep,) = op.get_read_writes().writes
    out_coords = try_device_coordinates(out_stl, out_dep, None, op=op)
    for dep in _memory_reads(op):
        coords = try_device_coordinates(stl, dep, None, op=op)
        if out_coords and (
            coords is None or coords[-1].free_symbols != out_coords[-1].free_symbols
        ):
            return {name: EA.STANDARD}
    return {}


def _without_constants(
    operands: dict[str, GraphNode], stls: dict[str, SpyreTensorLayout]
) -> dict[str, SpyreTensorLayout]:
    return {
        n: s
        for n, s in stls.items()
        if not isinstance(operands[n].op, SpyreConstantFallback)
    }


def _mark_mismatched_ea(
    sog: SpyreOptimizationGraph, graph: GraphLowering, log: bool = True
) -> list[tuple[GraphNode, dict[str, ElementArrangement]]]:
    """Mark the nodes with operands whose EA must be shuffled to the output EA,
    walking the optimization graph: each operand's layout is its parent's.

    Returns ``(node, {operand name: target EA})`` for each such node.
    ``log=False`` skips the decision logs, for a caller that only reads the plan
    (see ``shuffle_plan``).
    """
    log_decision = _log_ea_decision if log else _no_log
    from .padding import is_restickify_op

    marked = []
    for node in sog.nodes:
        op = node.op
        if not (
            isinstance(op, ComputedBuffer)
            and isinstance(op.data, (Pointwise, Scan, Reduction))
        ):
            continue
        out_stl = _committed_stl(node)
        indirect_names = indirect_info_from_op(op).layout_side.names
        operands = _operands(sog, node)
        stls = _operand_stls(sog, node, indirect_names)
        if out_stl is None:
            continue

        op_name = op.get_name()
        op_type = type(op.data).__name__
        out_shape = (
            list(op.layout.size)
            if hasattr(op, "layout") and hasattr(op.layout, "size")
            else (list(op.get_size()) if hasattr(op, "get_size") else "?")
        )
        out_ea = out_stl.element_arrangement.name

        in_str = ", ".join(
            _get_compact_buf_info(operands[n], s) for n, s in stls.items()
        )
        stls_no_const = _without_constants(operands, stls)

        if is_topk(op) or is_scan(op):
            # topk and scan (non_zero_pos_to_idx) only accept STANDARD inputs.
            kind = "topk" if is_topk(op) else "scan"
            targets = {
                n: EA.STANDARD
                for n, s in stls_no_const.items()
                if s.element_arrangement != EA.STANDARD
            }
            reason = (
                f"{kind}_requires_STANDARD" if targets else f"{kind}_already_STANDARD"
            )
            log_decision(op_name, op_type, out_shape, out_ea, in_str, targets, reason)
            if targets:
                marked.append((node, targets))
            continue
        staggered_reduced = _staggered_stick_reductions(op, stls_no_const)
        if staggered_reduced:
            targets = {name: EA.STANDARD for name in staggered_reduced}
            log_decision(
                op_name,
                op_type,
                out_shape,
                out_ea,
                in_str,
                targets,
                "stick_reduction_reads_padding",
            )
            marked.append((node, targets))
            continue
        if out_stl.element_arrangement == EA.STANDARD and is_restickify_op(op, graph):
            # ReStickifyOpHBM moves each element as if its stick were in STANDARD
            # order, so a staggered operand is restored before it is moved.
            targets = {
                n: EA.STANDARD
                for n, s in stls_no_const.items()
                if s.element_arrangement in STAGGERED_EAS
            }
            if targets:
                log_decision(
                    op_name,
                    op_type,
                    out_shape,
                    out_ea,
                    in_str,
                    targets,
                    "restickify_requires_STANDARD",
                )
                marked.append((node, targets))
                continue
        if _copies_into_partial_stick_pair(node, stls_no_const):
            targets = {name: EA.STANDARD for name in stls_no_const}
            log_decision(
                op_name,
                op_type,
                out_shape,
                out_ea,
                in_str,
                targets,
                "output_holds_partial_stick_pair",
            )
            marked.append((node, targets))
            continue
        if isinstance(op.data, Reduction) and op.data.reduction_type == BATCH_MATMUL_OP:
            targets = _matmul_shuffle_targets(
                op, stls_no_const, out_stl.element_arrangement
            )
            reason = "matmul_needs_STANDARD" if targets else "matmul_no_shuffle"
            log_decision(op_name, op_type, out_shape, out_ea, in_str, targets, reason)
            if targets:
                marked.append((node, targets))
            continue
        targets = _staggered_index_targets(operands, indirect_names)
        if targets:
            _check_indirect_op(op, stls)
            log_decision(
                op_name,
                op_type,
                out_shape,
                out_ea,
                in_str,
                targets,
                "indirect_index_requires_STANDARD",
            )
            marked.append((node, targets))
            continue
        if len(stls) < 2:
            targets = _stick_moving_pointwise_targets(op, out_stl, stls_no_const)
            if targets:
                log_decision(
                    op_name,
                    op_type,
                    out_shape,
                    out_ea,
                    in_str,
                    targets,
                    "stick_moving_copy_requires_STANDARD",
                )
                marked.append((node, targets))
            continue
        if _has_indirect_access(op, indirect_names):
            _check_indirect_op(op, stls)
            log_decision(
                op_name, op_type, out_shape, out_ea, in_str, {}, "indirect_access_skip"
            )
            continue
        _check_staggered_eas(op, stls_no_const)
        targets, reason = _shuffle_targets_with_reason(
            stls_no_const, out_stl.element_arrangement
        )
        log_decision(op_name, op_type, out_shape, out_ea, in_str, targets, reason)
        if not targets:
            continue
        marked.append((node, targets))
    return marked


def shuffle_plan(
    sog: SpyreOptimizationGraph, graph: GraphLowering
) -> dict[str, dict[str, ElementArrangement]]:
    """The EA each operand of each op is shuffled to by ``insert_ea_shuffle``.

    Maps op name -> {operand name: target EA}. For a pass that runs before the
    shuffles are inserted and needs the arrangement an op will read.
    """
    return {
        node.name: targets
        for node, targets in _mark_mismatched_ea(sog, graph, log=False)
    }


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


def insert_ea_shuffle(graph: GraphLowering, sog: SpyreOptimizationGraph) -> None:
    """Insert a shuffle before every op marked by ``_mark_mismatched_ea``.

    A (buffer, EA) pair is shuffled once and the shuffle is shared by all the
    ops that read it. A consumer inside a loop gets its own shuffle, which joins
    the consumer's loops (see ``_loop_info_for_shuffle``).
    """
    marked = _mark_mismatched_ea(sog, graph)
    shuffles: dict[tuple, str] = {}
    for node, targets in marked:
        op = node.op
        looped = is_looped(op)
        name_map: dict[str, str] = {}
        moved_terms: dict = {}
        # Not the operands it was marked with: a shuffle inserted for an earlier
        # node may have rebuilt one.
        operands = _operands(sog, node)
        for src, ea in targets.items():
            key = (src, ea, op.get_name() if looped else None)
            if key not in shuffles:
                shuffle_buf = _insert_shuffle_op(graph, operands[src], ea, op)
                shuffles[key] = shuffle_buf.get_name()
                term = _loop_info_for_shuffle(op, src, shuffle_buf)
                if term is not None:
                    moved_terms[src] = term
            name_map[src] = shuffles[key]
        drop_loop_terms(op, moved_terms)
        new_op = redirect_computed_buffer_reads(
            op,
            name_map,
            flat_view(graph.operations),
            pass_name=_PASS_NAME,
            reason="read EA-shuffled operands",
        )
        # The rebuilt op still makes the relocated write.
        sog.node(new_op).pins.relocated_write = node.pins.relocated_write
        redirect_deferred_reorders(
            graph,
            op,
            new_op,
            {src: (name_map[src], ea) for src, ea in targets.items()},
        )
    if shuffles:
        logger.info(
            "[EA-SHUFFLE] SUMMARY | ops_marked=%d shuffles_inserted=%d",
            len(marked),
            len(shuffles),
        )
