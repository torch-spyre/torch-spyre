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

"""Writes a solved, checked optimization graph into the ``GraphLowering``. It is the
only writer of the lowering after the solve, and depends on its arguments alone: it
finds each op by the node's name and keeps no map from the builder."""

import math
from collections.abc import Collection, Iterable, Mapping, Sequence

import sympy
from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import ComputedBuffer, Operation

from torch_spyre._C import get_device_size_in_bytes
from torch_spyre._inductor import config, timing_recorder
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.insert_restickify import _fixed_tiled
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.optimize_restickify import EdgeCostMap
from torch_spyre._inductor.propagate_layouts import LayoutCandidate
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.loop_node import all_ops
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.pass_utils import (
    _is_matmul_op,
    _per_core_view_on_buf,
    op_read_writes,
    origin_in_graph,
)
from torch_spyre._inductor.scratchpad.boundary_clones import (
    DrainPlan,
    _clear_loop_membership_metadata,
    _collective_stage_storage_is_private,
    _drained_accesses,
    _extern_kernel_in_live_range,
    _hoisted_input_clone_entry,
    _post_loop_collective_accesses,
    assert_drain_plan_applicable,
    validated_drain_plans,
)
from torch_spyre._inductor.scratchpad.coarse_tiling import splits_on_tile
from torch_spyre._inductor.wsr.loop_tiling_lowering import CUT_COPY_OF_ATTR
from torch_spyre._inductor.scratchpad.graph_editor import GraphEditor
from torch_spyre._inductor.scratchpad.lx_relayout import (
    LXRelayoutPlan,
    materialize_lx_relayouts,
    partition_footprint,
)
from torch_spyre._inductor.scratchpad.sog.builder import restickify_fields
from torch_spyre._inductor.scratchpad.sog.check import RuleViolation, check_decisions
from torch_spyre._inductor.scratchpad.sog.graph import (
    DataEdge,
    InPort,
    SpyreOptimizationGraph,
    WorkSplit,
)
from torch_spyre._inductor.scratchpad.sog.hardware import Hardware
from torch_spyre._inductor.scratchpad.sog.nodes import (
    OpaqueNode,
    ComputeNode,
    InputNode,
    OpNode,
    stick_host_dim,
)
from torch_spyre._inductor.scratchpad.sog.sticks import candidate_for_stick
from torch_spyre._inductor.scratchpad.sog.steps import (
    CopyOut,
    Restickify,
    Step,
)
from torch_spyre._inductor.scratchpad.sog.tiling import TileSpec
from torch_spyre._inductor.scratchpad.utils import (
    _is_tiled_advancing,
    _would_produce_lx_back_gap,
    buffer_not_read_in_full,
    clone_at_graph_boundaries,
    get_buffer_users,
    get_ncores_for_buffers,
    liveness,
    round_up_to_alignment,
)
from torch_spyre._inductor.work_division import (
    _DEFERRED_WORK_DIVISION,
    deferred_work_division,
    hard_domain_violation,
    work_division_splits_are_legal,
)
from torch_spyre._inductor.loop_facts import JOINT_TILING_AND_DIVISION_ATTR

logger = get_inductor_logger("scratchpad.apply_plan")


def apply_plan(
    graph: SpyreOptimizationGraph, lowering: GraphLowering, hardware: Hardware
) -> None:
    """Write the plan ``graph`` holds into ``lowering``, in phases: the sticks the
    solve chose, the restickifies it placed, coarse tilings, work divisions, LX
    views, then the check, the collective staging, the clones that carry the
    offsets, and the relayout copies. A plan the check rejects raises
    ``RuleViolation``."""
    with timing_recorder.stage("stage:Scratchpad:apply_plan"):
        _assert_same_ops(graph, lowering)
        drain_plans = validated_drain_plans(lowering, program=LoopProgram(lowering))
        editor = GraphEditor(lowering)
        _write_sticks(graph, lowering)
        _insert_restickify_steps(graph, lowering, editor)
        copy_sources = _apply_tilings(graph, lowering, editor)
        _commit_divisions(graph, lowering, editor, copy_sources)
        _write_views(graph, lowering, drain_plans)
        _write_read_views(graph, lowering)
        with timing_recorder.stage("stage:Scratchpad:check_plan"):
            violations = check_decisions(graph, hardware)
        if violations:
            raise RuleViolation(violations)
        stage_collective_outputs(graph, lowering, hardware)
        write_offsets_and_clones(graph, lowering, editor, drain_plans)
        materialize_lx_relayouts(lowering, _relayout_plans(graph))


def _unplaced_restickifies(edge: DataEdge) -> list[Restickify]:
    """The edge's restickify steps that are not yet ops, in the order the data passes
    through them."""
    return [
        step
        for step in edge.ordered_steps()
        if isinstance(step, Restickify) and step.name is None
    ]


def _write_sticks(graph: SpyreOptimizationGraph, lowering: GraphLowering) -> None:
    """Give each op the layout of the stick the solve chose for it, and each
    restickify the solve placed the layout its consumer reads.

    The layouts are the stick rules' own candidates for the layouts the op's inputs
    have by now (``candidate_for_stick``), so an op the solve leaves on its stick keeps
    its layout. A consumer of an op whose layout changed is checked in turn: it needs
    a restickify exactly where its rules require one."""
    ops = _ops_by_name(lowering)
    changed: set[str] = set()
    for node in graph.nodes:
        op = ops.get(node.name)
        if (
            not isinstance(node, ComputeNode)
            or not isinstance(op, ComputedBuffer)
            or not isinstance(op.layout, FixedTiledLayout)
            or node.stick is None
        ):
            continue
        in_edges = [
            port.edge
            for port in node.in_ports()
            if port.edge is not None and port.edge.src.node is not None
        ]
        moved = node.stick != stick_host_dim(op.layout)
        placed = [edge for edge in in_edges if _unplaced_restickifies(edge)]
        if not (
            moved or placed or any(edge.src.node.name in changed for edge in in_edges)  # type: ignore[union-attr]
        ):
            continue
        read_as = {
            edge.dst.source: layout.device_layout
            for edge in placed
            if edge.dst.source is not None
            and (layout := _unplaced_restickifies(edge)[-1].layout) is not None
        }
        candidate = candidate_for_stick(op, node.stick, read_as)
        if candidate is None:
            raise Unsupported(
                f"{node.name}: the stick rules offer no layout with the stick on "
                f"host dim {node.stick}"
            )
        if moved:
            op.layout = _fixed_tiled(op.layout, candidate.layout)
            node.layout = op.layout
            changed.add(node.name)
        _write_restickify_layouts(node, op, candidate, in_edges)


def _write_restickify_layouts(
    node: ComputeNode,
    op: ComputedBuffer,
    candidate: LayoutCandidate,
    in_edges: Sequence[DataEdge],
) -> None:
    """Set the layout of each restickify the solve placed on an edge into ``node``,
    from what ``candidate`` requires of the input; refuse a placement that disagrees
    with the rules."""
    for cost_map, required in candidate.required_inputs:
        edge = next(
            (
                e
                for e in in_edges
                if e.dst.source == cost_map.dep.name
                and e.dst.index == cost_map.dep.index
            ),
            None,
        )
        if edge is None or (edge.steps and not _unplaced_restickifies(edge)):
            continue
        source = edge.src.node
        assert source is not None and source.layout is not None
        needed = cost_map.layout(source.layout.device_layout, required)
        placed = _unplaced_restickifies(edge)
        if needed is EdgeCostMap.INFEASIBLE:
            raise Unsupported(
                f"{node.name}: its input {edge.dst.source} cannot be restickified "
                "to what the chosen stick requires"
            )
        if needed is None and placed:
            raise Unsupported(
                f"{node.name}: the solve placed a restickify on {edge.dst.source}, "
                "whose stick the chosen stick accepts"
            )
        if needed is not None and not placed:
            raise Unsupported(
                f"{node.name}: the chosen stick needs {edge.dst.source} "
                "restickified and the solve placed no restickify"
            )
        if needed is not None:
            last = placed[-1]
            required_layout = _fixed_tiled(source.layout, needed)
            if last.layout is None:
                last.layout = required_layout
            elif last.layout.device_layout != needed:
                raise Unsupported(
                    f"{node.name}: the restickify the solve placed on "
                    f"{edge.dst.source} writes a layout other than the one the "
                    "chosen stick reads"
                )


def _insert_restickify_steps(
    graph: SpyreOptimizationGraph, lowering: GraphLowering, editor: GraphEditor
) -> None:
    """Insert each restickify step the solve placed as an op before the op that reads
    it, in the order of its positions, and make it a pinned step of the graph."""
    ops = _ops_by_name(lowering)
    for node in list(graph.nodes):
        for port in node.in_ports():
            edge = port.edge
            placed = _unplaced_restickifies(edge) if edge is not None else []
            if not placed:
                continue
            assert edge is not None and edge.src.node is not None
            consumer = ops[node.name]
            if not isinstance(consumer, ComputedBuffer):
                raise Unsupported(
                    f"{node.name}: a restickify the solve placed needs a compute op "
                    "to read it"
                )
            if any(step.pinned for step in edge.steps):
                raise Unsupported(
                    f"{node.name}: a restickify the solve placed beside one already "
                    f"on {edge.dst.source} is not supported"
                )
            source_name = edge.src.node.name
            earlier = sum(
                1
                for other in node.in_ports()
                if other.operand < port.operand
                and other.source == port.source
                and other.index == port.index
            )
            for step in placed:
                assert step.layout is not None, (
                    f"{node.name}: a placed step has no layout"
                )
                inserted = editor.insert_restickify(
                    consumer,
                    source_name,
                    port.index if source_name == port.source else None,
                    earlier if source_name == port.source else 0,
                    step.layout,
                )
                step.name = inserted.get_name()
                step.pinned = True
                for field, value in restickify_fields(inserted).items():
                    setattr(step, field, value)
                graph.place_step_before(step, node)
                deferred = deferred_work_division(lowering)
                if hasattr(lowering, _DEFERRED_WORK_DIVISION):
                    deferred.add(step.name)
                ops[step.name] = inserted
                source_name = step.name


def _assert_same_ops(graph: SpyreOptimizationGraph, lowering: GraphLowering) -> None:
    """Refuse a graph built from another lowering, or from one a pass changed."""
    lowered = [op.get_name() for op in all_ops(lowering.operations)]
    planned = [entry.name for entry in graph.order if not isinstance(entry, InputNode)]
    if lowered != planned:
        raise AssertionError(
            "the optimization graph was not built from this lowering: its ops are "
            f"{planned}, the lowering's are {lowered}"
        )


def _ops_by_name(lowering: GraphLowering) -> dict[str, Operation]:
    return {op.get_name(): op for op in all_ops(lowering.operations)}


def _division_label(work_split: WorkSplit) -> str:
    """The division as ``CoreDivision.label`` writes it."""

    def parts(reduction: bool, prefix: str) -> str:
        return ",".join(
            f"{prefix}s{axis.symbol}/{factor}"
            for axis, factor in sorted(
                work_split.factors, key=lambda item: str(item[0].symbol)
            )
            if axis.reduction == reduction
        )

    return " ".join(p for p in (parts(False, ""), parts(True, "~")) if p) or "whole"


def _splits(work_split: WorkSplit, *, output_only: bool = False) -> dict:
    return {
        axis.symbol: factor
        for axis, factor in work_split.factors
        if not (output_only and axis.reduction)
    }


def chosen_tilings(
    lowering: GraphLowering, graph: SpyreOptimizationGraph
) -> dict[str, TileSpec]:
    """The non-empty tiling the graph holds for each op, by operation name (the key
    ``apply_tilings`` consumes)."""
    ops = _ops_by_name(lowering)
    return {
        ops[node.name].get_operation_name(): node.tiling
        for node in graph.nodes
        if isinstance(node, ComputeNode)
        and node.tiling is not None
        and not node.tiling.is_untiled
        and not node.loop_path
    }


def _apply_tilings(
    graph: SpyreOptimizationGraph, lowering: GraphLowering, editor: GraphEditor
) -> dict[str, str]:
    """Apply the tilings the solve chose; the op each cut copy drains, by the copy's
    name. Each copy takes the name of the graph's ``CopyOut`` steps it stands for."""
    ops = _ops_by_name(lowering)
    choices = chosen_tilings(lowering, graph)
    if not choices:
        return {}
    for name, spec in choices.items():
        logger.debug("chosen_tiling: %s -> %s", name, spec.label)
    # The copy of a tiled graph output becomes the output, so read the names first.
    outputs = set(lowering.get_output_names())
    try:
        editor.apply_tilings(choices)
    except Unsupported as exc:
        chosen = ", ".join(
            f"{name}={spec.label}" for name, spec in sorted(choices.items())
        )
        exc.add_note(f"auto_coarse_tiling chose: {chosen}")
        raise
    after = _ops_by_name(lowering)
    assert len(after) >= len(ops), "coarse tiling apply must not drop operations"
    copy_sources = _name_copy_outs(
        graph, [after[n] for n in after if n not in ops], outputs
    )
    _check_tiled_footprints(graph, lowering)
    return copy_sources


def _name_copy_outs(
    graph: SpyreOptimizationGraph, added: Sequence[Operation], outputs: Collection[str]
) -> dict[str, str]:
    """Match each cut copy among the ops the tiling inserted to the producer's
    ``CopyOut`` steps, one to one, and give the steps its name. Every step's source
    has a copy; a copy has steps unless its source is a graph output with no
    crossing edge."""
    drained: dict[str, Operation] = {}
    for op in added:
        source = getattr(op, CUT_COPY_OF_ATTR, None)
        if source is None:
            continue
        assert source not in drained, f"{source} has two cut copies"
        drained[source] = op
    copy_outs: dict[str, list[CopyOut]] = {}
    for edge in graph.data_edges:
        steps = [step for step in edge.steps if isinstance(step, CopyOut)]
        if steps:
            assert edge.src.node is not None
            copy_outs.setdefault(edge.src.node.name, []).extend(steps)
    assert set(copy_outs) <= set(drained), (
        f"the graph copies out {sorted(copy_outs)}, the tiling inserted copies of "
        f"{sorted(drained)}"
    )
    assert set(drained) - set(copy_outs) <= set(outputs), (
        f"the tiling copied out {sorted(set(drained) - set(copy_outs) - set(outputs))}"
        ", which the graph does not copy out"
    )
    for source, steps in copy_outs.items():
        for step in steps:
            step.name = drained[source].get_name()
    return {op.get_name(): source for source, op in drained.items()}


def _check_tiled_footprints(
    graph: SpyreOptimizationGraph, lowering: GraphLowering
) -> None:
    """Every resident tiled op's applied per-core footprint fits the one it was
    placed at, or this raises.

    The solve divides the buffer's total size by the output partition times the
    tile count; the apply divides the op's ranges per dim and rebuilds the device
    layout. An applied footprint larger than the placed one would overlap whatever
    was packed above it.
    """
    for node in graph.nodes:
        if (
            not isinstance(node, ComputeNode)
            or node.tiling is None
            or node.tiling.is_untiled
            or node.loop_path
            or not node.resident
            or node.footprint is None
            or node.work_split is None
        ):
            continue
        device_layout = getattr(
            lowering.get_buffer(node.name).layout, "device_layout", None
        )
        if device_layout is None:
            raise Unsupported(
                f"{node.name}: tiled as {node.tiling.label} but carries no device "
                "layout to check the applied footprint against"
            )
        partition = math.prod(
            factor for axis, factor in node.work_split.factors if not axis.reduction
        )
        applied = -(-get_device_size_in_bytes(device_layout) // partition)
        if applied > node.footprint:
            raise Unsupported(
                f"{node.name}: placed at a per-core footprint of {node.footprint} "
                f"bytes under tiling {node.tiling.label} over {partition} cores, "
                f"but the applied graph gives {applied}; its LX address is spaced "
                "for a footprint the graph does not have"
            )


def _division_commits(
    graph: SpyreOptimizationGraph,
    ops: Mapping[str, Operation],
    deferred: set[str],
    copy_sources: Mapping[str, str],
) -> list[tuple[Operation, dict[sympy.Symbol, int], str]]:
    """The divisions to write: each op the solve divided, and each cut copy, which
    takes its source's division over the output. Each comes with a description of
    the division it restates, for an error."""
    work_splits = {
        entry.name: entry.work_split
        for entry in graph.order
        if isinstance(entry, (ComputeNode, Restickify)) and entry.work_split is not None
    }
    tiling = {
        node.name: node.tiling
        for node in graph.nodes
        if isinstance(node, ComputeNode) and node.tiling is not None
    }
    # An op the graph does not model keeps its division by symbol only.
    divisions = {
        node.name: node.division
        for node in graph.nodes
        if isinstance(node, OpaqueNode) and node.division is not None
    }
    commits = []
    violations = []
    for name, op in ops.items():
        if name in copy_sources:
            source = copy_sources[name]
            if source not in work_splits:
                continue
            origin, work_split = ops[source], work_splits[source]
            wanted = _splits(work_split, output_only=True)
            label = _division_label(work_split)
        elif name in work_splits:
            origin, work_split = op, work_splits[name]
            wanted = _splits(work_split)
            label = _division_label(work_split)
        elif name in divisions:
            origin, wanted = op, divisions[name]
            label = (
                ",".join(f"s{sym}/{f}" for sym, f in wanted.items() if f > 1) or "whole"
            )
        else:
            continue
        op_splits = splits_on_tile(origin, wanted)
        if op_splits is None:
            violations.append(
                f"{name}: the division {label} the solve "
                "chose splits a dim its tile no longer iterates"
            )
            continue
        if not hasattr(op, "iteration_space_ownership") and name not in deferred:
            # A fallback op has no iteration space to own; a cut copy was never
            # offered ownership, so it takes one when its source is split.
            if not isinstance(op, ComputedBuffer) or not op_splits:
                continue
        described = (
            ""
            if name in copy_sources
            else f"division {label}, tiling "
            f"{tiling[name].label if name in tiling else 'untiled'}, "
        )
        commits.append((op, op_splits, described))
    if violations:
        raise Unsupported("; ".join(violations))
    return commits


def _commit_divisions(
    graph: SpyreOptimizationGraph,
    lowering: GraphLowering,
    editor: GraphEditor,
    copy_sources: Mapping[str, str],
) -> None:
    """Commit each division the solve decided, in the default core order, then divide
    what the solve left to the work-division passes."""
    deferred = deferred_work_division(lowering)
    commits = _division_commits(graph, _ops_by_name(lowering), deferred, copy_sources)
    for op, op_splits, described in commits:
        # The solve judged a tiled op's division in the per-tile frame it predicted
        # for the tiling, so the applied ranges are not judged again.
        if (
            isinstance(op, ComputedBuffer)
            and not getattr(op, JOINT_TILING_AND_DIVISION_ATTR, False)
            and not work_division_splits_are_legal(op, op_splits)
        ):
            raise Unsupported(hard_domain_violation(op, op_splits, described))
    for op, op_splits, _ in commits:
        editor.commit_division(op, op_splits)
        deferred.discard(op.get_name())
    editor.divide_deferred_ops()


def _write_views(
    graph: SpyreOptimizationGraph,
    lowering: GraphLowering,
    drain_plans: Mapping[str, DrainPlan],
) -> None:
    """Give each resident node and step the view LX holds it under, where the solve
    left none. A relayout source keeps the view its copy was priced from."""
    open_entries = [
        entry for entry in graph.order if entry.resident and entry.view is None
    ]
    if not open_entries:
        return
    source_views = {step.source_name: step.source_view for step in graph.relayouts}
    _, reasons, views = get_ncores_for_buffers(
        lowering, drained_readers=_drained_accesses(drain_plans)
    )
    for entry in open_entries:
        assert entry.name is not None
        view = source_views.get(entry.name) or views.get(entry.name)
        if view is None:
            reason = reasons.get(entry.name, "physical ownership was not accepted")
            raise Unsupported(f"{entry.name}: {reason}")
        entry.view = view


def _read_dependency(op: ComputedBuffer, port: InPort) -> MemoryDep | None:
    """The op's read of the port's buffer: the one at the port's index, else the
    only one (tiling rewrites the index)."""
    reads = [
        dep
        for dep in op_read_writes(op).reads
        if isinstance(dep, MemoryDep) and dep.name == port.source
    ]
    exact = [dep for dep in reads if dep.index == port.index]
    return exact[0] if exact else reads[0] if len(reads) == 1 else None


def _write_restickify_read_views(
    graph: SpyreOptimizationGraph, ops: Mapping[str, Operation], cache: dict
) -> None:
    for step in graph.order:
        if not isinstance(step, Restickify) or step.name is None:
            continue
        op = ops.get(step.name)
        if not isinstance(op, ComputedBuffer) or step.read_view is not None:
            continue
        reads = [dep for dep in op_read_writes(op).reads if isinstance(dep, MemoryDep)]
        if len(reads) != 1 or reads[0].is_indirect():
            continue
        view, partial, representable = _per_core_view_on_buf(
            op, reads[0], reads[0].name, cache
        )
        if representable and not partial:
            step.read_view = view


def _write_read_views(graph: SpyreOptimizationGraph, lowering: GraphLowering) -> None:
    """Give each restickify step and each consumer port the view it reads its source
    under, in the division the lowering has now."""
    ops = {op.get_name(): op for op in lowering.operations}
    cache: dict = {}
    _write_restickify_read_views(graph, ops, cache)
    for node in graph.nodes:
        op = ops.get(node.name)
        if not isinstance(op, ComputedBuffer):
            continue
        for port in node.in_ports():
            if port.view is not None or port.edge is None:
                continue
            dep = _read_dependency(op, port)
            if dep is None:
                continue
            view, _, representable = _per_core_view_on_buf(op, dep, dep.name, cache)
            if representable:
                port.view = view


def _subtract(
    gaps: list[tuple[int, int]], taken: tuple[int, int], size: int
) -> list[tuple[int, int]]:
    """``gaps`` without the ``taken`` interval, dropping pieces under ``size``."""
    left, right = taken
    kept = []
    for start, end in gaps:
        if start < left:
            if end < left:
                if end - start >= size:
                    kept.append((start, end))
            elif left - start >= size:
                kept.append((start, left))
        if end > right:
            if start > right:
                if end - start >= size:
                    kept.append((start, end))
            elif end - right >= size:
                kept.append((right, end))
    return kept


def first_free_address(
    occupied: Iterable[tuple[int, int]], size: int, limit: int, alignment: int
) -> int | None:
    """The lowest aligned address in ``[0, limit)`` where ``size`` bytes miss every
    occupied ``(start, end)`` interval, or ``None``."""
    gaps = [(0, limit)]
    for taken in occupied:
        gaps = _subtract(gaps, taken, size)
    for start, end in gaps:
        address = round_up_to_alignment(start, alignment)
        if address + size <= end:
            return address
    return None


def in_place_handoff_children(
    graph: SpyreOptimizationGraph, parents: Collection[str]
) -> dict[str, str]:
    """Map each parent in ``parents`` to the node that took its LX address in place.

    The decoded plan marks a merge on the edge it took: ``DataEdge.in_place`` is
    true when the child reads the parent itself and got exactly its address at the
    handoff tick (``_read_in_place``, which also refuses a declared pair whose
    bytes partly overlap). Push passes the graph inputs as ``parents``: only an
    input clone can be hoisted. An input has at most one declared child, the op of
    its last read, so two children of one parent raise ``RuntimeError``.
    """
    children: dict[str, str] = {}
    for edge in graph.data_edges:
        parent, child = edge.src.node, edge.dst.node
        if (
            not edge.in_place
            or parent is None
            or child is None
            or parent.name not in parents
        ):
            continue
        if children.get(parent.name, child.name) != child.name:
            raise RuntimeError(
                f"in-place parent {parent.name} has two children at its "
                f"address: {children[parent.name]} and {child.name}"
            )
        children[parent.name] = child.name
    return children


def _placed_entries(graph: SpyreOptimizationGraph) -> list[OpNode | Step]:
    """Every node and step the plan holds in LX."""
    return [entry for entry in (*graph.order, *graph.relayouts) if entry.resident]


def stage_collective_outputs(
    graph: SpyreOptimizationGraph, lowering: GraphLowering, hardware: Hardware
) -> None:
    """Use otherwise unused frontend LX for a matmul's collective drain.

    A matmul with an LX operand can still need backend scratch for its HBM result.
    Producing that result in a separate frontend allocation and draining it once
    gives the backend more room for its streaming inputs, without changing either
    reservation or the collective's HBM traffic.

    This conservative completion moves no chosen allocation and uses only gaps
    unused for the entire graph, including all relayout copies. Stages also have
    distinct addresses from each other. Thus it needs no lifetime relaxation,
    in-place alias, synthetic spill saving, or backend reservation hint. No free gap
    means no change. Only a fresh, untiled matmul result whose first consumer is a
    bare in-place collective qualifies. The collective's result lives in its
    operand, so its wait and every later reader move onto the drain with it (see
    :func:`_post_loop_collective_accesses`); a reader before the collective, an
    unrepointable access, an alias or a graph output retains HBM.
    """
    if not config.lx_collective_output_staging or not clone_at_graph_boundaries():
        return
    placed = _placed_entries(graph)
    if any(entry.footprint is None for entry in placed):
        logger.debug("collective output staging stopped: a placed entry has no size")
        return
    occupied = [
        (entry.offset, entry.offset + entry.footprint)
        for entry in placed
        if entry.offset is not None and entry.footprint is not None
    ]
    # Chosen tilings can insert operations after the solve: read the current graph.
    # Not the solve's program: the graph has been edited since it was built.
    program = LoopProgram(lowering)
    current_uses = liveness(program)
    outputs = set(lowering.get_output_names())
    copy_readers = {name for step in graph.relayouts for name in step.consumer_names}
    resident_names = {entry.name for entry in placed if entry.name is not None}
    candidates: dict[str, tuple[Operation, ...]] = {}
    for node in graph.nodes:
        uses = current_uses.get(node.name, [])
        if node.resident is not False or node.name in outputs or len(uses) < 2:
            continue
        op, consumer = (lowering.operations[i] for i in uses[:2])
        accesses = _post_loop_collective_accesses(
            lowering, node.name, [lowering.operations[i] for i in uses[1:]], op
        )
        if (
            not accesses
            # The collective must be the first access after the producer: an
            # earlier reader would need the un-drained value in LX.
            or accesses[0] is not consumer
            or not isinstance(op, ComputedBuffer)
            or op.get_name() != node.name
            or not _is_matmul_op(op)
            or not isinstance(op.layout, FixedTiledLayout)
        ):
            continue
        if (
            program.loops_of(op)
            or program.loops_of(consumer)
            or _is_tiled_advancing(op)
            or GraphEditor.collective_operand_name(consumer) != node.name
            or origin_in_graph(op.origins, lowering.graph) is None
            or origin_in_graph(consumer.origins, lowering.graph) is None
        ):
            continue
        # The collective and every later access read the HBM drain, so the LX value
        # lives only from the producer to the collective.
        lx_uses = uses[:2]
        # A deliberate position-derived sub-range, not the live interval: the
        # producer-to-collective stretch, both outside every loop.
        if _extern_kernel_in_live_range(
            lowering, (lx_uses[0], lx_uses[-1]), excluded_op=consumer
        ):
            continue
        if not _collective_stage_storage_is_private(lowering, op, accesses):
            continue
        if buffer_not_read_in_full(lowering, node.name) or _would_produce_lx_back_gap(
            lowering, node.name, lx_uses
        ):
            continue
        if node.name not in copy_readers and not any(
            dep.name in resident_names for dep in op_read_writes(op).reads
        ):
            continue
        candidates[node.name] = accesses
    if not candidates:
        return
    _, _, views = get_ncores_for_buffers(
        lowering,
        drained_readers={
            name: {op.get_name() for op in accesses}
            for name, accesses in candidates.items()
        },
    )
    nodes = {node.name: node for node in graph.nodes}
    for name, accesses in candidates.items():
        view = views.get(name)
        if view is None:
            # The ownership judge also rejects K-split writers: only the last
            # reduction cores hold the complete result.
            logger.debug(
                "collective output staging skipped: %s has no accepted ownership",
                name,
            )
            continue
        try:
            span = partition_footprint(lowering.get_buffer(name).layout, view)
        except (ValueError, TypeError):
            continue
        address = first_free_address(
            occupied, span, hardware.lx_bytes, hardware.alignment
        )
        if address is None:
            continue
        occupied.append((address, address + span))
        node = nodes[name]
        node.resident = True
        node.offset = address
        node.footprint = round_up_to_alignment(span, hardware.alignment)
        node.view = view
        node.drain_readers = tuple(op.get_name() for op in accesses)
        logger.debug(
            "collective output stage: %s LX [%d, %d), HBM drain before %s",
            name,
            address,
            address + span,
            accesses[0].get_name(),
        )


def write_offsets_and_clones(
    graph: SpyreOptimizationGraph,
    lowering: GraphLowering,
    editor: GraphEditor,
    drain_plans: Mapping[str, DrainPlan],
) -> None:
    """Write each resident node's offset and view into its buffer's layout, cloning
    at the graph's boundaries:

    - A graph input B in LX is cloned; call the clone C. The downstream users of B
      read C, and C carries the LX allocation.
    - A graph output B in LX is cloned; call the clone C. Nothing changes for the
      downstream users. B itself carries the LX allocation, and C is the output.
    - Another buffer carries the LX allocation itself. If it is a loop carry whose
      drain plan names a collective, or a staged collective operand, a clone C in
      HBM is inserted after the loop (or before the collective) and the collective
      and the accesses after it read C.
    """
    outputs = set(lowering.get_output_names())
    inputs = set(lowering.graph_input_names)
    buffer_users = get_buffer_users(lowering)
    ops = _ops_by_name(lowering)
    nodes = {node.name: node for node in graph.nodes}
    # Whether any input clone may be hoisted. Push inserts clones and rewires
    # their readers; it never adds a loop, so a graph with no loop here has none
    # later and no clone can be hoisted.
    graph_has_loops = False
    if any(
        entry.resident
        and entry.name in inputs
        and entry.name is not None
        and buffer_users[entry.name]
        for entry in graph.order
    ):
        first = LoopProgram(lowering)
        graph_has_loops = any(first.loops_of(op) for op in first.ops())
    # The node that took each input's LX address in place: the hoist asks the
    # plan, not the graph (#7053).
    handoff = in_place_handoff_children(graph, inputs)

    for entry in graph.order:
        if not entry.resident:
            continue
        name = entry.name
        assert name is not None and entry.offset is not None
        buf = lowering.get_buffer(name)
        if name in inputs:
            # A loop-invariant input clone runs once, before the counted loop its
            # consumers run in, instead of on every trip. A fresh program per
            # clone: the previous clone's push edited the graph.
            hoist_before = None
            users = buffer_users[name]
            if users and graph_has_loops:
                hoist_before = _hoisted_input_clone_entry(
                    lowering,
                    name,
                    users,
                    program=LoopProgram(lowering),
                    handoff_child=handoff.get(name),
                )
            new_buffer = editor.push_allocation_with_clone(
                buf,
                buffer_users[name],
                input=True,
                lx_view=entry.view,
                lower_before=hoist_before,
            )
            if hoist_before is not None:
                _clear_loop_membership_metadata(new_buffer)
            editor.set_allocation(new_buffer, entry.offset, entry.view)
        elif name in outputs:
            drain_plan = drain_plans.get(name)
            if drain_plan is not None:
                # Post-loop materialization of a resident carry that is also the
                # graph output. The plan was validated before the solve and the
                # solver committed this buffer to LX, so every fact it relies on
                # must still hold: a missing anchor or ownership is an internal
                # error, never a late fallback that would return the pre-loop value.
                assert_drain_plan_applicable(lowering, drain_plan)
                new_buffer = editor.push_allocation_with_clone(
                    buf,
                    [],
                    input=False,
                    private=True,
                    after_fx=drain_plan.loop_origin,
                    lower_anchor=drain_plan.anchor_op,
                )
                # The clone copied the storage's attributes, but it is neither a
                # loop member nor a carry.
                _clear_loop_membership_metadata(new_buffer)
                if drain_plan.collective is not None:
                    # An in-place collective's result is the output: it and every
                    # later access move onto the drain with it.
                    editor.replace_post_loop_accesses(
                        drain_plan.post_loop_accesses, name, new_buffer
                    )
            else:
                new_buffer = editor.push_allocation_with_clone(
                    buf, buffer_users[name], input=False
                )
            editor.set_allocation(buf, entry.offset, entry.view)
            editor.change_graph_output(buf, new_buffer)
        else:
            node = nodes.get(name)
            if node is not None and node.drain_readers:
                # The result has private, disjoint frontend storage. Keep the
                # collective's required HBM operand and its mutation on a separate
                # ordinary clone with identical addressing. The in-place result
                # lives in that operand, so the wait and every later reader move
                # onto the clone too.
                accesses = tuple(ops[reader] for reader in node.drain_readers)
                drained = editor.push_allocation_with_clone(
                    buf,
                    list(accesses),
                    input=False,
                    private=True,
                    lower_anchor=buf,
                )
                editor.replace_post_loop_accesses(accesses, name, drained)
            drain_plan = drain_plans.get(name)
            if drain_plan is not None and drain_plan.collective is not None:
                # The collective needs an HBM operand: give it a post-loop copy of
                # the resident carry, exactly like the graph-output drain above, and
                # leave the carry itself in LX.
                assert_drain_plan_applicable(lowering, drain_plan)
                drained = editor.push_allocation_with_clone(
                    buf,
                    [],
                    input=False,
                    private=True,
                    after_fx=drain_plan.loop_origin,
                    lower_anchor=drain_plan.anchor_op,
                )
                _clear_loop_membership_metadata(drained)
                editor.replace_post_loop_accesses(
                    drain_plan.post_loop_accesses, name, drained
                )
            editor.set_allocation(buf, entry.offset, entry.view)


def _relayout_plans(graph: SpyreOptimizationGraph) -> list[LXRelayoutPlan]:
    """One plan per relayout copy the solve chose."""
    plans = []
    for step in graph.relayouts:
        assert step.source_name is not None and step.view is not None
        assert step.source_view is not None
        plans.append(
            LXRelayoutPlan(
                source_name=step.source_name,
                consumer_names=step.consumer_names,
                source_view=step.source_view,
                destination_view=step.view,
                num_cores=step.num_cores,
                source_footprint_bytes=step.source_footprint_bytes,
                destination_footprint_bytes=step.destination_footprint_bytes,
                completed_producer_cores=step.completed_producer_cores,
                source_address=step.source_address,
                destination_address=step.offset,
            )
        )
    return plans
