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


"""How the co-optimizing planner's graph is built (:class:`Builder`): a box per
cloned graph input and per op output, then reads as data edges, which carry the
division pairs the residency gate admits, the residency relations, tile reads
and priced relayouts built for them, and in-place permissions name those edges.
The relayout copies the solve may fire are added last, as :class:`Relayout`
steps."""

import functools
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from torch._inductor.ir import ComputedBuffer

from torch_spyre._C import get_device_size_in_bytes
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor import config
from torch_spyre._inductor.loop_node import LoopCarryRecord, all_ops, flat_view
from torch_spyre._inductor.optimizer.graph import (
    Box,
    BufferType,
    DataEdge,
    InPort,
    SpyreOptimizationGraph,
)
from torch_spyre._inductor.optimizer.hardware import Hardware, OpFactory, SPYRE_V1
from torch_spyre._inductor.optimizer.nodes import ComputeNode, InputNode
from torch_spyre._inductor.optimizer.pins import optimization_graph
from torch_spyre._inductor.optimizer.steps import Relayout, Restickify
from torch_spyre._inductor.optimizer.symbols import Sym
from torch_spyre._inductor.optimizer.tiling import (
    CoreDivisionAndTiling,
    TileAxis,
    TileSpec,
)
from torch_spyre._inductor.padding import is_restickify_op
from torch_spyre._inductor.scratchpad.boundary_clones import _drained_accesses
from torch_spyre._inductor.scratchpad.graph_editor import (
    input_clone_view_failure,
    preview_input_clone,
)
from torch_spyre._inductor.scratchpad.utils import (
    buffer_lifetimes,
    clone_at_graph_boundaries,
    flat_served_reads,
    get_buffer_users,
    get_ncores_for_buffers,
    liveness,
    mem_usage_by_buf,
    partial_lx_read_names,
    served_reads_by_buffer,
)

if TYPE_CHECKING:
    from torch._inductor.graph import GraphLowering

    from torch_spyre._inductor.loop_queries import LoopProgram
    from torch_spyre._inductor.scratchpad.allocator import (
        ScratchpadAllocator,
        _DivisionMap,
    )
    from torch_spyre._inductor.scratchpad.coarse_tiling import TileReads
    from torch_spyre._inductor.scratchpad.lx_relayout import (
        RelayoutCandidate,
        RelayoutPrice,
    )
    from torch_spyre._inductor.cost_model import OpFeatures
    from torch_spyre._inductor.work_division import ResidencyEdge

logger = get_inductor_logger("optimizer.builder")
# The allocator's: the cost objective was built there, and its debug lines keep
# the logger they were written under.
cost_logger = get_inductor_logger("scratchpad.allocator")


def connect(parent: Box, child: Box, *, drained: bool = False) -> DataEdge:
    """Add a read of ``parent``'s output to ``child``'s reads."""
    port = InPort(child)
    edge = DataEdge(parent.out, port, drained)
    port.edge = edge
    child.in_ports.append(port)
    parent.out.edges.append(edge)
    return edge


def connect_reads(
    child: Box,
    names: Iterable[str],
    nodes: dict[str, Box],
    *,
    drained: Collection[str] = (),
) -> None:
    """Connect a read of each of ``names`` to ``child``, in order: one edge per
    name, a repeated name included. ``nodes`` holds the graph's nodes by name; a
    read of one it lacks (an uncloned graph input, a constant) gets an
    :class:`InputNode` there that is no box, since the solve places nothing for
    it. A name in ``drained`` is read after its post-loop drain."""
    for name in names:
        parent = nodes.get(name)
        if parent is None:
            parent = nodes[name] = InputNode(name, 0, [], first_use_is_read=True)
        connect(parent, child, drained=name in drained)


def set_in_place(child: Box, parents: Iterable[str]) -> None:
    """Let ``child`` take each of ``parents``' LX slot in place, in that order:
    through its first read of the parent the drain leaves alone, else its first.

    Raises ``RuntimeError`` for a parent ``child`` does not read: the in-place
    candidates come from the op's reads, so that is a broken premise.
    """
    in_place = []
    for name in parents:
        read = child.read_of(name)
        if read is None:
            raise RuntimeError(
                f"in-place parent {name} of {child.name} is not one of its reads"
            )
        in_place.append(read)
    child.in_place = tuple(in_place)


def _undrained_reads(
    child: Box, names: Iterable[str], what: str
) -> dict[str, list[DataEdge]]:
    """``child.parents()`` by parent name. Raises ``RuntimeError`` for a name
    in ``names`` that is none of them: ``what`` is computed over the op's
    undrained reads, so that is a broken premise."""
    reads: dict[str, list[DataEdge]] = {}
    for edge in child.parents():
        reads.setdefault(edge.parent.name, []).append(edge)
    for name in names:
        if name not in reads:
            raise RuntimeError(
                f"{what} for {name}, which {child.name} does not read before a drain"
            )
    return reads


def set_division_pairs(
    child: Box, pairs: Mapping[str, Sequence[tuple[int, int]]]
) -> None:
    """Put each parent's ``(parent division, child division)`` pairs on every
    read of it in ``child.parents()``. A parent ``pairs`` leaves out keeps
    ``None``: the gate built no edge for it.

    Raises ``RuntimeError`` for a name that is none of those reads: the pairs
    are computed over the op's undrained reads, so that is a broken premise.
    """
    reads = _undrained_reads(child, pairs, "division pairs")
    for name, matches in pairs.items():
        for edge in reads[name]:
            edge.division_pairs = tuple((a, b) for a, b in matches)


def set_residency(child: Box, relations: Mapping[str, "ResidencyEdge"]) -> None:
    """Put each parent's residency relation on every read of it in
    ``child.parents()``. Raises ``RuntimeError`` as :func:`set_division_pairs`
    does."""
    reads = _undrained_reads(child, relations, "a residency relation")
    for name, relation in relations.items():
        for edge in reads[name]:
            edge.residency = relation


def set_relayouts(
    child: Box, candidates: Mapping[str, Sequence["RelayoutCandidate"]]
) -> None:
    """Put each parent's priced relayout candidates on ``child``'s first read of
    it the drain leaves alone (:meth:`Box.read_of`): a parent with candidates
    is read once (``solver_relayout_edge_context``). Raises ``RuntimeError`` as
    :func:`set_division_pairs` does."""
    reads = _undrained_reads(child, candidates, "relayout candidates")
    for name, priced in candidates.items():
        reads[name][0].relayouts = tuple(priced)


def set_tile_reads(child: Box, tile_reads: Mapping[str, "TileReads"]) -> None:
    """Put each parent's :class:`TileReads` on every read of it, the drained
    ones included. Raises ``RuntimeError`` for a parent ``child`` does not read:
    they are computed over the op's reads."""
    for name in tile_reads:
        if child.read_of(name) is None:
            raise RuntimeError(
                f"tile reads for {name}, which {child.name} does not read"
            )
    for edge in child.reads():
        if edge.parent.name in tile_reads:
            edge.tile_reads = tile_reads[edge.parent.name]


RELAYOUT_COPY_PREFIX = "__spyre_lx_relayout__:copy:"


def relayout_copy_name(parent: str, group: int) -> str:
    """Name of the copy buffer for relayout group ``group`` of ``parent``.

    Shares the ``__spyre_lx_relayout__:`` prefix of the materialized
    destination buffers so every synthetic-name gate in the allocator (nothing
    to push, nothing to commit) applies, and differs from them so a copy can
    never be mistaken for the buffer ``materialize_lx_relayouts`` creates."""
    return f"{RELAYOUT_COPY_PREFIX}{parent}:g{group}"


def build_relayout_copy(
    parent: Box,
    group: int,
    candidates: Sequence["RelayoutCandidate"],
    consumer_ticks: dict[str, int],
) -> Relayout:
    """The copy buffer for one relayout group, live from the group's first
    consumer tick to its last. ``consumer_ticks`` maps each consumer to the
    schedule position at which it reads (its own ``start_time``); the shuffle
    that fills the copy is scheduled directly before the first of them."""
    ordered = tuple(
        sorted(
            candidates,
            key=lambda c: (c.consumer, c.source_division, c.consumer_division),
        )
    )
    assert ordered, f"relayout group {parent.name}/g{group} has no candidates"
    # The copy is the destination: its geometry is the destination view's span on
    # the destination's cores. Candidates on one destination view may come from
    # source divisions on DIFFERENT core counts (a producer's menu spans 1..32
    # cores; every one of them may broadcast to a 32-core matmul consumer), each
    # priced by its own source division, so only the destination count must agree.
    cores = {c.destination_num_cores for c in ordered}
    assert len(cores) == 1, (
        f"relayout group {parent.name}/g{group} mixes destination core counts "
        f"{sorted(cores)}"
    )
    assert all(c.parent == parent.name and c.group == group for c in ordered)
    # One destination view per group, hence one span; the candidates were
    # measured against the same layout, so a disagreement is an enumeration
    # error, not something to take the max of.
    spans = {c.destination_footprint_bytes for c in ordered}
    assert len(spans) == 1, (
        f"relayout group {parent.name}/g{group} mixes destination spans {sorted(spans)}"
    )
    num_cores = cores.pop()
    return Relayout(
        name=relayout_copy_name(parent.name, group),
        size=spans.pop() * num_cores,
        uses=sorted({consumer_ticks[c.consumer] for c in ordered}),
        # A copy has no reduction axis.
        core_divisions=[
            CoreDivisionAndTiling(
                splits={"relayout_copy": num_cores}, reduction_syms=frozenset()
            )
        ],
        relayout_parent=parent.name,
        group=group,
        candidates=ordered,
    )


def add_relayout_copies(
    boxes: list[Box], capacity: int | None = None
) -> list[Relayout]:
    """Append one :class:`Relayout` per relayout group enumerated on the reads
    of ``boxes`` and return them: the destination the solver places, live from
    the group's first consumer to its last, carrying every priced candidate
    that lands on it. A group whose source is not among the boxes has nothing
    to shuffle from and gets no copy; the solver then ignores its candidates.

    ``capacity`` is the planner's per-core LX budget. A group whose
    destination span alone exceeds it can never be resident, so building a
    copy for it only adds a buffer the solver must place and prove out; such
    groups get no copy either (the residency gate ignores candidates whose
    group has none). On the 304-op decode attention graph these copies are a
    measurable share of a model whose presolve alone outlived the time limit.
    """
    by_name = {b.name: b for b in boxes}
    groups: dict[tuple[str, int], list["RelayoutCandidate"]] = {}
    for consumer in boxes:
        for read in consumer.parents():
            for candidate in read.relayouts:
                groups.setdefault(candidate.group_key, []).append(candidate)
    ticks = {b.name: b.start_time for b in boxes}
    copies: list[Relayout] = []
    oversized = 0
    for (parent, group), candidates in sorted(groups.items()):
        source = by_name.get(parent)
        if source is None:
            logger.debug(
                "[lx solver relayout] %s/g%d: source is not in the solve; "
                "no copy built",
                parent,
                group,
            )
            continue
        copy = build_relayout_copy(source, group, candidates, ticks)
        if capacity is not None and copy.per_core_footprint > capacity:
            oversized += 1
            continue
        copies.append(copy)
    if oversized:
        logger.debug(
            "[lx solver relayout] %d relayout group(s) skipped: destination "
            "span exceeds the %d-byte LX budget",
            oversized,
            capacity,
        )
    boxes.extend(copies)
    return copies


def node_features(
    node: "ComputeNode | Restickify",
    op: Any,
    is_lx: Mapping[str, Any],
    *,
    program: "LoopProgram",
    stands_in_for: Any = None,
) -> "OpFeatures":
    """The symbolic features of ``op``, the op of ``node``.

    Same extraction as ``dump_cost_model.extract_op_features``, but keyed off
    the node's *symbolic* core-division vars (``Sym.core_divs``) instead of
    concrete values, so the resulting features price over the solver's own
    decision variables. The extractor reads each arg's symbolic residency from
    ``is_lx`` (built once over the graph's boxes, not per op); the node supplies
    its own candidate divisions.

    Candidate coarse tilings enter the same way: each tiled axis's symbolic
    count (``Sym.tile_counts``) is keyed on the op's own loop variable for that
    axis. With no tiled candidate there are none, and the extractor reads the
    op's committed tiling (its enclosing loops) as before. A node with a
    ``span_overflow_menu`` is priced tiled whatever ``auto_coarse_tiling``
    says: with its concrete tile counts when the menu holds one tiling, so the
    expression keeps no tile-count symbol, and by the same symbolic counts when
    it holds several. An output axis a candidate may tile unevenly also carries
    its padded extent over the device extent, ``1 + padding / device`` over the
    padding symbol (``Sym.paddings``): the extra output the last tile computes
    and writes (#741 stage 2).

    ``program`` is the graph's; ``stands_in_for`` is the graph's op when ``op``
    is a pricing view's stand-in for it (see ``extract_op_features``).
    """
    import sympy

    from torch_spyre._inductor.cost_features import extract_op_features
    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.scratchpad.coarse_tiling import (
        try_resolve_tile_axis_loop_vars,
    )
    from torch_spyre._inductor.scratchpad.sa_cooptimizer import _work_slices
    from torch_spyre._inductor.work_division import _reduction_syms

    menu = node.span_overflow_menu
    splits = Sym.core_divs(node)
    division = CoreDivisionAndTiling(
        splits=splits, reduction_syms=_reduction_syms(op, splits)
    )
    ws = _work_slices(op, division)
    sym_tiling: dict = {}
    sym_padding: dict = {}
    if menu is not None and len(menu) == 1:
        (only,) = menu
        loop_vars, reason = try_resolve_tile_axis_loop_vars(op, only)
        if loop_vars is None:
            raise Unsupported(reason)
        for var, axis in zip(loop_vars, only.axes):
            sym_tiling[var] = sym_tiling.get(var, 1) * axis.count
            if not axis.is_reduction and axis.host_dim in node.padded_extents:
                _, device = node.padded_extents[axis.host_dim]
                padded = node.padded_extent(axis.host_dim, only)
                sym_padding[var] = sympy.Rational(padded, device)
    elif menu is not None or config.auto_coarse_tiling:
        for (host_dim, is_reduction), symbol in Sym.tile_counts(node).items():
            spec = TileSpec((TileAxis(host_dim, 1, is_reduction),))
            loop_vars, reason = try_resolve_tile_axis_loop_vars(op, spec)
            if loop_vars is None:
                raise Unsupported(reason)
            (var,) = loop_vars
            sym_tiling[var] = sym_tiling.get(var, 1) * symbol
            padding = Sym.paddings(node).get(host_dim)
            if not is_reduction and padding is not None:
                _, device = node.padded_extents[host_dim]
                sym_padding[var] = 1 + padding / device
    return extract_op_features(
        op,
        ws,
        program=program,
        stands_in_for=stands_in_for,
        is_lx=is_lx,
        sym_tiling=sym_tiling or None,
        sym_padding=sym_padding or None,
        candidate_work_slices=[
            _work_slices(op, candidate) for candidate in node.core_divisions
        ],
    )


def price_nodes(
    graph: SpyreOptimizationGraph,
    lowering: "GraphLowering",
    *,
    program: "LoopProgram",
    planner: "ScratchpadAllocator",
) -> None:
    """Set the features of each of ``graph``'s nodes the cost prices, and the
    bundles they are expected to fuse into (``graph.bundles``), or the error
    that stopped them (``graph.cost_error``).

    A node is priced when its op is a computed buffer of ``lowering`` and its
    pricing view (``_pricing_operations``) holds it. Nothing is priced for a
    family that ranks the tilings of the ``auto_coarse_tiling`` search by an
    objective of its own and would set the cost aside (CP-SAT, by its ladder):
    pricing extracts features over every tiled candidate, and a candidate that
    raises would log "cost objective unavailable" for an objective nothing
    uses.
    """
    from torch_spyre._inductor.cost_model import bundle_members
    from torch_spyre._inductor.scratchpad.allocator import _stood_in_for

    family = planner.layout_planning
    assert family is not None
    if (
        config.auto_coarse_tiling
        and family.chooses_tilings()
        and not family.ranks_auto_tilings_by_cost()
    ):
        cost_logger.debug(
            "cost objective not built: under auto_coarse_tiling %s ranks "
            "tilings by its own objective",
            family.__name__,
        )
        return
    boxes = {box.name: box for box in graph.boxes}
    # Built once here, not per op: every op's residency lookup is against this
    # same whole-graph map, and rebuilding it per op turns an O(boxes) cost
    # into O(ops * boxes) on the full graph.
    is_lx = {name: Sym.is_lx(name) for name in boxes}
    pricing_ops = planner._pricing_operations(lowering, graph.boxes)
    pricing_by_name = {op.get_name(): op for op in pricing_ops}
    # The pricing view swaps a projected direct read in for its consumer
    # (``project_transport_read_copies``). The program holds the graph's op,
    # so a stand-in's trip is asked of the op of the same name here.
    operations = flat_view(lowering.operations)
    graph_op_by_name = {op.get_name(): op for op in operations}
    # ``mem_usage_by_buf`` keys on ``op.name`` over ``graph.operations``, so
    # every node priced here belongs to an op the grouping will see -- a node
    # whose buffer is absent from ``graph.operations`` would silently drop out
    # of the objective.
    names = [
        name
        for name in mem_usage_by_buf(lowering)
        if isinstance(lowering.get_buffer(name), ComputedBuffer)
        and name in boxes
        and name in pricing_by_name
    ]
    # Logged, not asserted: dropping a node from the objective changes what
    # the solver optimizes without failing anything, so it has to be visible,
    # but it is not worth killing a plan over. Empty today.
    unscored = set(names) - {getattr(op, "name", None) for op in operations}
    if unscored:
        cost_logger.debug(
            "cost objective omits %d buffer(s) absent from graph.operations: %s",
            len(unscored),
            sorted(unscored),
        )
    nodes: dict[str, ComputeNode | Restickify] = {}
    for name in names:
        node = boxes[name]
        assert isinstance(node, (ComputeNode, Restickify)), name
        nodes[name] = node
    # A candidate tiling can raise Unsupported (an axis with no resolvable loop
    # variable) or ValueError (candidates on an already coarse-tiled op), and
    # either costs the objective, not the compile: the cost reports it.
    try:
        features = {
            name: node_features(
                node,
                pricing_by_name[name],
                is_lx,
                program=program,
                stands_in_for=_stood_in_for(pricing_by_name[name], graph_op_by_name),
            )
            for name, node in nodes.items()
        }
        bundles = bundle_members(pricing_ops, features)
    except (ValueError, RuntimeError, TypeError) as e:
        graph.cost_error = e
        return
    for name, node in nodes.items():
        node.features = features[name]
    graph.bundles = tuple(tuple(nodes[name] for name in members) for members in bundles)


class Builder:
    """Builds the :class:`SpyreOptimizationGraph` the co-optimizing planner
    solves over a lowering.

    Every box carries its candidate divisions and is sized by its *total*
    device footprint plus its producer edges; the solver picks a division and
    divides by its ``output_partition``. Counted-loop lifetimes still filter
    unsafe in-place handoffs before the solver compares those total footprints.

    Each read also carries the same two relations *per candidate*, for a solver
    that generates divisions rather than indexing the list: the residency edge
    to each divided producer, and -- where the division map allows one and the
    solver is one that generates -- its op's split space.
    """

    def __init__(self, hardware: Hardware = SPYRE_V1) -> None:
        self.hardware = hardware

    def build(
        self,
        lowering: "GraphLowering",
        *,
        program: "LoopProgram",
        planner: "ScratchpadAllocator",
        menus: Mapping[str, tuple["TileSpec", ...]] | None = None,
    ) -> SpyreOptimizationGraph:
        """The graph of ``lowering``, whose loops ``program`` describes, over
        the division menus ``planner`` offers (``menus`` adds span-overflow
        tilings).

        A restickify whose read-copy elision offers direct-read divisions keeps
        them only if the built graph prices each of them; one it does not is
        pinned to its upstream division and the graph is built again.
        """
        if not planner.joint:
            # Placement: every division is already committed, so one build
            # has nothing to price and no menu to pin.
            return self.build_pass(lowering, program=program, planner=planner)
        # Local import: the allocator imports this module.
        from torch_spyre._inductor.scratchpad.allocator import (
            _legal_fixed_division,
            _stood_in_for,
            _upstream_core_division,
        )

        division_map = planner._division_map(
            lowering,
            program=program,
            allow_deferred_read_candidates=True,
            span_overflow_menus=menus,
        )
        divisions = division_map.divisions
        pending = {
            op.name: op
            for op in all_ops(lowering.operations)
            if hasattr(op, "_read_copy_elision_record")
            and is_restickify_op(op, lowering)
            and divisions[op.name] != [_upstream_core_division(lowering, op)]
        }
        graph_op_by_name = {op.get_name(): op for op in all_ops(lowering.operations)}
        while True:
            graph = self.build_pass(
                lowering,
                program=program,
                planner=planner,
                division_map=division_map,
                menus=menus,
            )
            if not pending:
                break
            buffers = graph.boxes
            pricing = {
                op.get_name(): op
                for op in planner._pricing_operations(lowering, buffers)
            }
            rejected = [
                name
                for name, op in pending.items()
                if pricing.get(name) is None
                or pricing.get(name) is op
                # The priced op is the projection's stand-in for ``op``, which is
                # the one the program holds.
                or not planner._direct_read_candidates_priced(
                    pricing[name],
                    divisions[name],
                    buffers,
                    program=program,
                    stands_in_for=_stood_in_for(pricing[name], graph_op_by_name),
                )
            ]
            if not rejected:
                break
            for name in rejected:
                op = pending.pop(name)
                fixed = _upstream_core_division(lowering, op)
                assert fixed.cores_used <= config.sencores, (
                    f"{name}: fixed direct-read division over the "
                    f"{config.sencores}-core budget"
                )
                divisions[name] = _legal_fixed_division(
                    op, [fixed], "unproved or unpriced direct read"
                )
                division_map.enumerated.discard(name)
            # Menus affect input clones and relayouts. Rebuild their actual
            # allocation context and recheck the remaining expanded reads.
            # Rejection is monotonic, so this terminates after at most one pin
            # per deferred read, without changing the graph or the late proof.
        price_nodes(graph, lowering, program=program, planner=planner)
        return graph

    def build_pass(
        self,
        lowering: "GraphLowering",
        *,
        program: "LoopProgram",
        planner: "ScratchpadAllocator",
        division_map: "_DivisionMap | None" = None,
        menus: Mapping[str, tuple["TileSpec", ...]] | None = None,
        in_place: Mapping[str, list[str]] | None = None,
    ) -> SpyreOptimizationGraph:
        """One build of :meth:`build` over fixed menus: ``division_map`` each
        op's division menu (none on the placement path, whose divisions are
        committed), ``menus`` the span-overflow tilings of the ops that have
        them, and ``in_place``, when given, the in-place candidates of each op
        output in place of the ones the build finds.

        ``planner`` supplies the solver family's choices, the validated drain
        plans and the per-core LX budget.
        """
        program.check_current(lowering, where="Builder.build_pass")
        build = BuildPass(
            self.hardware, lowering, program, planner, division_map, menus or {}
        )
        return build.run(in_place)


class BuildPass:
    """One build of the planner's graph over a lowering: the facts its steps
    share. The boxes of an op output or a graph input are the nodes of the
    lowering's optimization graph, built anew for the solve.

    ``planner`` supplies the solver family's choices, the validated drain plans
    and the per-core LX budget; ``division_map`` each op's division menu. A
    placement planner (not ``joint``) has every division committed: its boxes
    are per-core sized with no menu, and the build adds no loop-carry edges,
    division pairs, relayouts or prices.
    """

    def __init__(
        self,
        hardware: Hardware,
        lowering: "GraphLowering",
        program: "LoopProgram",
        planner: "ScratchpadAllocator",
        division_map: "_DivisionMap | None",
        menus: Mapping[str, tuple["TileSpec", ...]],
    ) -> None:
        self.hardware = hardware
        self.menus = menus
        self.lowering = lowering
        self.program = program
        self.planner = planner
        self.fixed = not planner.joint
        self.divisions = {} if division_map is None else division_map.divisions
        self.enumerated = set() if division_map is None else division_map.enumerated
        self.factory = OpFactory(hardware)
        self.graph = optimization_graph(lowering)
        self.boxes: list[Box] = []
        self.nodes: dict[str, Box] = {}
        self.prep_cache: dict = {}
        # Per-plan interning of relayout destination views, per parent (see
        # _cd_parent_relayouts): group ids are only meaningful within one plan.
        self.view_groups: dict[str, dict[object, int]] = {}
        # Relayout prices by geometry, shared by every consumer of this plan
        # (see _cd_parent_relayouts).
        self.pair_costs: dict[tuple, "RelayoutPrice | None"] = {}
        self.mem_usage = mem_usage_by_buf(lowering)
        self.flat_ops = flat_view(lowering.operations)
        self.op_by_name = {op.name: op for op in self.flat_ops}
        self.graph_output_names = set(lowering.get_output_names())
        self.input_clone_matches: dict[str, dict[str, list[tuple[int, int]]]] = {}
        # Consumer op name -> input clones for which it is the last reader, and
        # so may reuse the clone's LX slot in place (reverse-parent, #3212).
        # Only a clone that may reside is listed.
        self.last_consumer_clones: dict[str, list[str]] = {}

    def run(
        self, in_place: Mapping[str, list[str]] | None = None
    ) -> SpyreOptimizationGraph:
        """The lowering's optimization graph, holding every box joined by its
        reads, then the relayout copies the solve may fire. ``in_place``
        replaces the in-place candidates the build finds
        (:meth:`_in_place_candidates`)."""
        self.add_boxes()
        if in_place is None:
            in_place = self._in_place_candidates()
        built = {box.name for box in self.boxes}
        for name, info in self.mem_usage.items():
            if name in built:
                self._connect(name, info["op_inputs"], in_place.get(name, []))
        add_relayout_copies(self.boxes, self.planner.size)
        graph = self.graph
        graph.boxes, graph.capacity = self.boxes, self.planner.size
        graph.hardware, graph.bundles, graph.cost_error = self.hardware, None, None
        return graph

    def _node(self, cls: type[Box], name: str, *args: Any, **fields: Any) -> Box:
        """The optimization graph's node of buffer ``name``, of ``cls``, built
        for this solve from ``args`` and ``fields``; it keeps its op and pins.
        A name with no buffer of its own gets a box outside the graph."""
        buffer = self.lowering.get_buffer(name)
        if buffer is None or buffer.get_name() != name:
            return cls(name, *args, **fields)
        node = self.graph.node(buffer, cls)
        fields.update(op=buffer, pins=node.pins, divisible=node.divisible)
        cls.__init__(node, name, *args, **fields)
        return node

    def add_boxes(self) -> None:
        """Every box. Joint: an :class:`InputNode` per cloned graph input, then
        per op output the class :class:`OpFactory` picks. Placement: the op
        outputs something uses, then every graph input something reads, barred
        or not."""
        self._set_lifetimes()
        self._set_residency()
        if self.fixed:
            self._add_nodes()
            self._add_inputs()
        else:
            self._add_carry_edges()
            if clone_at_graph_boundaries():
                self._add_clones()
            self._add_nodes()
        self.nodes = {box.name: box for box in self.boxes}

    def _set_lifetimes(self) -> None:
        """Each buffer's access ticks, served reads and live interval, and the
        reads that come after a post-loop drain."""
        # Local import: the allocator imports this module.
        from torch_spyre._inductor.scratchpad.allocator import (
            _extend_drained_lifetimes,
        )

        self.uses_by_buffer = liveness(self.program)
        # The joint planner counts flat, not served_reads_by_buffer: it trades
        # core divisions for residency, and prices that trade wrong for a read
        # repeated across a loop's trips (#7373).
        self.served_reads = (
            served_reads_by_buffer(self.program)
            if self.fixed
            else flat_served_reads(self.uses_by_buffer)
        )
        # The in-place candidates' handoff ticks: before any drain extension,
        # which _set_in_place rechecks against.
        self.handoff_ranges = buffer_lifetimes(self.program)
        self.live_ranges = dict(self.handoff_ranges)
        # A planned drain is a new post-solve op that reads the carry storage
        # after the loop, so a graph-output storage must stay live to the graph
        # exit.  This is inside the solve, so the extension only removes reuse
        # and stays priced -- it adds no cost term and no capacity.
        self.drain_plans = self.planner._validated_drain_plans
        if self.drain_plans:
            _extend_drained_lifetimes(
                self.live_ranges, self.drain_plans, len(self.lowering.operations)
            )
        # A collective has no division pair with any resident buffer, so its
        # edge to a carry would force the carry into HBM.  A planned drain is
        # what that collective (and every later access) reads instead, so those
        # edges do not exist.
        self.drained_accesses = _drained_accesses(self.drain_plans)

    def _set_residency(self) -> None:
        """Why each buffer may not reside, if it may not.

        Every buffer is handed to the solver so it participates in the slicing
        match, but participation is not residency. The joint planner *chooses*
        each op's core division (``division_is_fixed=False``), so pre-rejecting
        a buffer whose users disagree under the upstream-committed division
        would be premature: the solver's ``division_pairs`` slicing gate
        decides that instead. On the placement path the divisions are
        committed, so a core-division mismatch between a buffer's users is
        fatal and is checked here.
        """
        self.ncores: dict[str, int] = {}
        self.ncores_reasons: dict[str, str] = {}
        self.lx_views: dict[str, Any] = {}
        if self.fixed:
            self.ncores, self.ncores_reasons, self.lx_views = get_ncores_for_buffers(
                self.lowering
            )
        # Ops whose menu offers a tiling: the solve decides their untiled-only
        # bars (``untiled_bar``) instead of the allocator.
        self.tileable = {
            name
            for name, divs in self.divisions.items()
            if any(not cd.tiling.is_untiled for cd in divs)
        }
        self.residency_by_buf = self.planner._residency_reasons(
            self.lowering,
            list(self.mem_usage),
            division_is_fixed=self.fixed,
            uses_by_buffer=self.uses_by_buffer,
            served_reads=self.served_reads,
            program=self.program,
            ncores=self.ncores if self.fixed else None,
            ncores_reasons=self.ncores_reasons if self.fixed else None,
            drain_plans=self.drain_plans,
            tileable=self.tileable,
        )

    def _add_carry_edges(self) -> None:
        """The ownership edge of each loop-carry update, and the carries' extra
        writers."""
        planner, lowering = self.planner, self.lowering
        # Resolve every compiler-tagged carry before constructing any buffer.
        # If its aliased update cannot be represented as a physical-ownership
        # edge, fail closed by leaving the storage in HBM.  The storage usually
        # precedes its update in graph order, so doing this up front avoids
        # discovering the malformed contract after its solver record is built.
        self.carry_update_edges: dict[str, "ResidencyEdge"] = {}
        for update_op in self.flat_ops:
            record = getattr(update_op, "_loop_carry_record", None)
            if not isinstance(record, LoopCarryRecord):
                continue
            if record.update_name != update_op.get_name():
                continue
            edge = planner._loop_carry_update_edge(
                update_op, self.op_by_name.get, self.prep_cache, graph=lowering
            )
            if edge is None:
                if self.residency_by_buf.get(record.storage_name) is None:
                    self.residency_by_buf[record.storage_name] = (
                        "loop carry update ownership unavailable"
                    )
                continue
            if self.residency_by_buf.get(record.storage_name) is None:
                self.carry_update_edges[record.update_name] = edge
        self.carry_writers = planner._add_carry_writer_edges(
            lowering,
            self.op_by_name,
            self.prep_cache,
            self.residency_by_buf,
            self.carry_update_edges,
        )

    def _input_reasons(self) -> dict[str, str | None]:
        """Why each graph input something reads may not be cloned into LX, if
        it may not: :meth:`ScratchpadAllocator._input_residency_reason`, and on
        the placement path whether the clone can own the view its readers
        accepted. The joint planner defers the core division to the solver,
        since a clone can take any division for which some valid choice
        satisfies all its children."""
        # Local import: the allocator imports this module.
        from torch_spyre._inductor.scratchpad.allocator import _mutation_target_names

        planner, lowering = self.planner, self.lowering
        mutated_buffers = _mutation_target_names(lowering)
        partial_lx_reads = partial_lx_read_names(lowering)
        self.buffer_users = get_buffer_users(lowering)
        reasons: dict[str, str | None] = {}
        for name in lowering.graph_input_names:
            uses = self.uses_by_buffer.get(name, [])
            if not uses:
                continue
            reason = planner._input_residency_reason(
                lowering,
                name,
                uses,
                served_reads=self.served_reads.get(name, 0),
                partial_lx_reads=partial_lx_reads,
                span=self.program.live_interval(name),
                mutated_buffers=mutated_buffers,
                ncores=self.ncores,
                ncores_reasons=self.ncores_reasons,
                division_is_fixed=self.fixed,
            )
            if reason is None and self.fixed:
                # The readers accepted this view through their own loops; the
                # clone writes it through a loop over the input's own shape.
                failure = input_clone_view_failure(
                    preview_input_clone(
                        lowering,
                        lowering.get_buffer(name),
                        self.buffer_users[name],
                    ),
                    self.lx_views[name],
                )
                if failure is not None:
                    reason = f"clone ownership: {failure}"
            reasons[name] = reason
        return reasons

    def _add_inputs(self) -> None:
        """Placement: an :class:`InputNode` box per graph input something reads,
        sized by its per-core footprint (0 when it has none, in which case its
        reason already bars it)."""
        for name, reason in self._input_reasons().items():
            layout = getattr(self.lowering.get_buffer(name), "layout", None)
            dev_layout = getattr(layout, "device_layout", None)
            num_cores = self.ncores.get(name, -1)
            self.boxes.append(
                self._node(
                    InputNode,
                    name,
                    0
                    if dev_layout is None or num_cores < 1
                    else get_device_size_in_bytes(dev_layout) // num_cores,
                    self.uses_by_buffer[name],
                    first_use_is_read=True,
                    residency_reason=reason,
                    lifetime=self.live_ranges[name],
                    lx_view=self.lx_views.get(name),
                    served_reads=self.served_reads.get(name, 0),
                )
            )
            if reason is None:
                self._note_last_consumer(name)

    def _note_last_consumer(self, input_name: str) -> None:
        # Only the op at the clone's last-use tick both reads the clone and
        # writes its own output, so only it satisfies the single handoff tick
        # for reusing the clone's slot in place.
        last_use = self.uses_by_buffer[input_name][-1]
        self.last_consumer_clones.setdefault(self.flat_ops[last_use].name, []).append(
            input_name
        )

    def _add_clones(self) -> None:
        """An :class:`InputNode` box per graph input the planner clones into LX."""
        for input_name, reason in self._input_reasons().items():
            if reason is None:
                self._add_clone(input_name, list(self.buffer_users.get(input_name, [])))

    def _add_clone(self, input_name: str, consumers: list[Any]) -> None:
        lowering = self.lowering
        # The preview takes its loop metadata from the first consumer, as the
        # push will after the solve. ``apply_chosen_tilings`` runs in between
        # and restamps the ops it tiles, but ``_views_for_divs`` reports a tiled
        # division unrepresentable, so an input with a tiled consumer is never
        # placed and the push sees the consumer this preview saw.
        clone = preview_input_clone(
            lowering, lowering.get_buffer(input_name), consumers
        )
        divs, matches = self.planner._clone_divisions_and_matches(
            input_name,
            consumers,
            self.divisions,
            self.prep_cache,
            clone_view_failure=functools.partial(input_clone_view_failure, clone),
        )
        # No division matched any consumer, or the clone can own none of the
        # views they accept -> the clone has no valid core division and could
        # never reside, so don't hand an unplaceable buffer to the solver (it
        # would trip the >=1-division invariant). The input simply stays in
        # HBM, as it would uncloned.
        if not divs:
            return
        self.input_clone_matches[input_name] = matches
        self.residency_by_buf[input_name] = None
        self._note_last_consumer(input_name)
        dev_layout = lowering.get_buffer(input_name).layout.device_layout
        self.boxes.append(
            self._node(
                InputNode,
                input_name,
                get_device_size_in_bytes(dev_layout),
                self.uses_by_buffer[input_name],
                first_use_is_read=True,
                core_divisions=divs,
                residency_reason=None,
                lifetime=self.live_ranges[input_name],
                boundary=BufferType.Input,
                served_reads=self.served_reads.get(input_name, 0),
            )
        )

    def _add_nodes(self) -> None:
        """A box per op output, of the class :class:`OpFactory` picks."""
        if self.fixed:
            self.boxes.extend(
                self._placed_node(name, info)
                for name, info in self.mem_usage.items()
                if self.uses_by_buffer.get(name)
            )
            return
        position_by_name = {op.name: index for index, op in enumerate(self.flat_ops)}
        served_reads, outputs = self.served_reads, self.graph_output_names
        readers_by_name: dict[str, list[ComputedBuffer]] = {}
        if self.planner._solver_chooses_tilings:
            for reader in self.flat_ops:
                if isinstance(reader, ComputedBuffer):
                    for read in {r.name for r in reader.get_read_writes().reads}:
                        readers_by_name.setdefault(read, []).append(reader)
        for name, info in self.mem_usage.items():
            box = self._node(
                self.factory.box_class(self.lowering.get_buffer(name)),
                name,
                info["size"],  # total footprint; solver divides per chosen cd
                self.uses_by_buffer[name],
                # An op output is a computed buffer: ``uses[0]`` is the
                # producing write, as on the placement path. (Only an input
                # clone sets this True.)
                first_use_is_read=False,
                core_divisions=self.divisions[name],
                residency_reason=self.residency_by_buf[name],
                untiled_bar=self.planner._untiled_residency_bar(
                    name,
                    served_reads=served_reads.get(name, 0),
                    graph_output_names=outputs,
                )
                if name in self.tileable
                else None,
                lifetime=self.live_ranges[name],
                op_position=position_by_name.get(name),
                served_reads=served_reads.get(name, 0),
                boundary=BufferType.Output
                if name in outputs
                else BufferType.Intermediate,
                drain=self.drain_plans.get(name),
                carry_writers=tuple(self.carry_writers.get(name, ())),
            )
            self._set_division_menus(
                box, self.op_by_name.get(name), readers_by_name.get(name, ())
            )
            if name in self.menus:
                assert isinstance(box, (ComputeNode, Restickify)), name
                box.span_overflow_menu = self.menus[name]
            self.boxes.append(box)

    def _placed_node(self, name: str, info: Mapping[str, Any]) -> Box:
        """Placement: the box of op output ``name``, sized per core."""
        return self._node(
            self.factory.box_class(self.lowering.get_buffer(name)),
            name,
            # An unsized (-1) or core-div-mismatched (negative) entry is
            # always barred, so its footprint is never used; clamp it so a
            # nonsense size can never look placeable.
            max(0, info["size_per_core"]),
            self.uses_by_buffer[name],
            first_use_is_read=False,
            residency_reason=self.residency_by_buf.get(name),
            lifetime=self.live_ranges[name],
            lx_view=self.lx_views.get(name),
            served_reads=self.served_reads.get(name, 0),
        )

    def _set_division_menus(
        self, box: Box, op: Any, readers: Sequence[ComputedBuffer]
    ) -> None:
        """The op's split space (``readers`` read its output), for a solver
        that generates divisions from it; ``core_divisions`` is the menu."""
        if (
            op is not None
            and box.name in self.enumerated
            and self.planner._solver_generates_divisions
        ):
            box.division_space = self.planner._division_space(op, readers)

    def _connect(
        self, name: str, op_inputs: list[str], in_place_candidates: list[str]
    ) -> None:
        """Join ``name``'s box to the boxes it reads: its reads in order (the
        drained ones flagged), then the carry storages a carry update or read
        reaches through an alias; per read the division pairs the residency gate
        admits, the residency relation and the priced relayouts; its in-place
        parents; and its tile facts."""
        box, op = self.nodes[name], self.op_by_name.get(name)
        if self.fixed:
            connect_reads(box, op_inputs, self.nodes)
            self._set_in_place(box, op, in_place_candidates)
            return
        drained = {
            parent
            for parent in op_inputs
            if name in self.drained_accesses.get(parent, ())
        }
        parent_proj = [parent for parent in op_inputs if parent not in drained]
        relations, pairs, carry_storages = self._division_pairs(name, op, parent_proj)
        connect_reads(box, op_inputs, self.nodes, drained=drained)
        connect_reads(
            box, [s for s in carry_storages if s not in parent_proj], self.nodes
        )
        set_division_pairs(box, pairs)
        set_residency(box, relations)
        self._set_relayouts(box, op, parent_proj, carry_storages, pairs)
        self._set_in_place(box, op, in_place_candidates)
        self._set_tile_facts(box, op)

    def _division_pairs(
        self, name: str, op: Any, parent_proj: list[str]
    ) -> tuple[dict[str, "ResidencyEdge"], dict[str, list], list[str]]:
        """Per undrained read of ``name``: the residency relation and the
        ``(parent division, child division)`` pairs the residency gate admits,
        and the carry storages the op updates or reads through an alias."""
        planner, divisions = self.planner, self.divisions
        buf_divisions = divisions[name]
        residency_edges = planner._parent_residency_edges(
            op,
            parent_proj,
            self.op_by_name,
            self.prep_cache,
            self.residency_by_buf,
            graph=self.lowering,
        )
        cd_parent_matches = planner._cd_parent_matches(
            residency_edges, buf_divisions, divisions
        )

        # A for_each_tile update writes through a MutationLayout whose
        # dependency is named after the update op, even though the bytes
        # belong to the persistent carry storage.  Model that write as a
        # producer -> consumer edge so a resident carry is legal only when
        # the solver chooses identical physical ownership for the initial
        # storage and every update.  A relayout cannot satisfy an in-place
        # write, so this edge deliberately has match pairs only.
        #
        # Folded into cd_parent_matches BEFORE _cd_parent_relayouts runs
        # (not after, as a prior version of this did): a sibling parent's
        # own relayout candidates get capped against cd_parent_matches
        # inside that call, and a cap that ran before the carry's matches
        # existed could prune away the one candidate that would have let
        # that sibling land on a division the carry already occupies for
        # free (cyang49's PR #5057 review). parent_proj (the op's own
        # undrained reads) is what every "already a direct read" membership
        # check below is against, so a storage this same op also reads
        # directly keeps getting the intersected (update AND read) match
        # pairs either block alone would have produced, independent of which
        # block runs first. No carry-touched storage name is offered to
        # _cd_parent_relayouts as a relayout candidate at all (a relayout copy
        # taken before the update would be stale, whether or not the storage
        # happens to also be an ordinary read). Carry-touched names not read
        # directly become reads after the op's own.
        carry_storage_names: list[str] = []
        carry_edge = self.carry_update_edges.get(name)
        if carry_edge is not None:
            storage_name = carry_edge.buf_name
            update_matches = carry_edge.match_pairs(
                divisions[storage_name],
                buf_divisions,
            )
            if storage_name in parent_proj:
                # If the update also reads the carry directly, both that
                # read and the aliased write must agree with its storage.
                read_matches = cd_parent_matches.get(storage_name)
                if read_matches is None:
                    update_matches = []
                else:
                    update_set = set(update_matches)
                    update_matches = [p for p in read_matches if p in update_set]
            carry_storage_names.append(storage_name)
            cd_parent_matches[storage_name] = update_matches

        # A read of a carry update reads the storage's bytes, so it must
        # agree with the storage's ownership too; otherwise a resident
        # carry reaches a reader that slices it differently, and kernel
        # preparation demotes it (#4990). A relayout copy taken before the
        # update would be stale, so this edge also has match pairs only.
        for storage_name, read_edge in planner._loop_carry_read_edges(
            op, self.carry_update_edges, self.prep_cache, graph=self.lowering
        ).items():
            read_matches = read_edge.match_pairs(
                divisions[storage_name],
                buf_divisions,
            )
            # Also checks carry_storage_names, not just parent_proj: a storage
            # that is THIS op's own carry-update target (recorded above) but
            # not a direct read is not in parent_proj, so without this a
            # self-overlap -- two sequential mutations of one carry, where this
            # op both updates storage S and reads another update that also
            # writes S -- would overwrite the update-edge's match_pairs with
            # the unfiltered read-edge ones instead of intersecting them, same
            # loss of constraint the direct-read branch above exists to
            # prevent.
            if storage_name in parent_proj or storage_name in carry_storage_names:
                known = set(cd_parent_matches.get(storage_name, []))
                read_matches = [p for p in read_matches if p in known]
            if storage_name not in carry_storage_names:
                carry_storage_names.append(storage_name)
            cd_parent_matches[storage_name] = read_matches

        # Merge clone-supplied free divisions BEFORE the relayouts are
        # enumerated: the cap-and-rank step inside _cd_parent_relayouts pins
        # the candidate group that would let a parent join a division another
        # parent already occupies for free, and an input clone's reusable slot
        # (#3212) is one such free division -- merged only after the call, a
        # positive lx_solver_relayout_groups_per_edge cap could prune the one
        # group matching it and silently drop a residency option (cyang49's
        # PR #5057 review). The carry branch above has already run, so the
        # intersection it applies to a carry storage's match_pairs is
        # unaffected by this merge: a carry storage is an op, never a cloned
        # graph input.
        for input_name in parent_proj:
            if input_name in self.input_clone_matches:
                cd_parent_matches[input_name] = self.input_clone_matches[input_name][
                    name
                ]
        return residency_edges, cd_parent_matches, carry_storage_names

    def _set_relayouts(
        self,
        box: Box,
        op: Any,
        parent_proj: list[str],
        carry_storages: list[str],
        pairs: dict[str, list],
    ) -> None:
        """The priced relayouts of each read the carries leave alone."""
        set_relayouts(
            box,
            self.planner._cd_parent_relayouts(
                self.lowering,
                op,
                self.divisions[box.name],
                [parent for parent in parent_proj if parent not in carry_storages],
                self.divisions,
                self.op_by_name,
                self.prep_cache,
                self.residency_by_buf,
                pairs,
                carry_writers=self.carry_writers,
                pair_costs=self.pair_costs,
                view_groups=self.view_groups,
                program=self.program,
            ),
        )

    def _set_in_place(self, box: Box, op: Any, candidates: list[str]) -> None:
        """The parents whose LX slot ``box`` may take in place, in order."""
        # Local import: the allocator imports this module.
        from torch_spyre._inductor.scratchpad.allocator import (
            _handoff_child_start,
            _handoff_parent_end,
        )

        name, live_ranges, lowering = box.name, self.live_ranges, self.lowering
        # Drain plans can extend a parent's lifetime after the in-place
        # candidates were computed. Recheck adjacency with the same final
        # bounds handed to the solver so stale handoffs cannot reach it.
        parents = [
            parent
            for parent in candidates
            if _handoff_parent_end(parent, live_ranges)
            == _handoff_child_start(name, live_ranges)
        ]
        # Reverse-parent edge (#3212): when this op is an input clone's last
        # reader, let it reuse the clone's LX slot in place. The gate is
        # _inplace_edge_ok's: pointwise child reading the clone, matching
        # device layout, single tick (guaranteed by "last reader"), and on the
        # placement path matching per-core size and no core-division mismatch.
        # The joint solver enforces those two itself and also gates the merge
        # on the read's division pairs. Multi-output ops carry a
        # MultiOutputLayout with no single device_layout and cannot alias one
        # clone, so they are skipped.
        out_layout = lowering.get_buffer(name).layout
        for clone_name in self.last_consumer_clones.get(name, []):
            if clone_name in parents:
                continue
            clone_layout = lowering.get_buffer(clone_name).layout
            if (
                op is None
                or not hasattr(out_layout, "device_layout")
                or not hasattr(clone_layout, "device_layout")
            ):
                continue
            if self.planner._inplace_edge_ok(
                child_pointwise_inputs=self.planner._op_inputs_good_for_lx_inplace(op),
                parent_name=clone_name,
                child_device_layout=out_layout.device_layout,
                parent_device_layout=clone_layout.device_layout,
                child_start=_handoff_child_start(name, live_ranges),
                parent_end=_handoff_parent_end(clone_name, live_ranges),
                child_size_per_core=box.size,
                parent_size_per_core=self.nodes[clone_name].size,
                child_core_div_mismatch=self.mem_usage[name].get(
                    "core_div_mismatch", False
                ),
                division_invariant=not self.fixed,
            ):
                parents.append(clone_name)
        set_in_place(box, parents)

    def _in_place_candidates(self) -> dict[str, list[str]]:
        """In-place reuse candidates: ``buf -> [inputs whose slot it may take]``,
        by :meth:`ScratchpadAllocator._inplace_edge_ok` over the handoff ticks
        before any drain extension.

        The joint planner keeps only the *division-invariant* preconditions
        here: the per-core size match and core-division compatibility depend
        on the division the solver has not yet chosen, so it enforces them
        itself (``eff_size`` equality + the ``division_pairs`` gate). On the
        placement path only buffers that may actually reside are considered on
        either side of the pair: a barred buffer has no LX slot to hand over or
        inherit, and two unsized (-1) sentinels would match each other on size.
        """
        # Local import: the allocator imports this module.
        from torch_spyre._inductor.scratchpad.allocator import (
            _handoff_child_start,
            _handoff_parent_end,
        )

        planner, lowering, ranges = self.planner, self.lowering, self.handoff_ranges
        uses, reasons = self.uses_by_buffer, self.residency_by_buf
        pointwise = {
            op.name: planner._op_inputs_good_for_lx_inplace(op) for op in self.flat_ops
        }
        candidates: dict[str, list[str]] = {}
        for name, info in self.mem_usage.items():
            candidates[name] = []
            if not pointwise.get(name):
                continue
            if self.fixed and (reasons.get(name) is not None or not uses.get(name)):
                continue
            # Unplaceable producers (e.g. a ``MultiOutputLayout`` tuple op like
            # max-with-indices) carry no ``device_layout``: their storage cannot
            # alias an input.
            out_layout = lowering.get_buffer(name).layout
            if not hasattr(out_layout, "device_layout"):
                continue
            for parent in info["op_inputs"]:
                # Graph inputs and constants are not op outputs, so they are no
                # candidate here; an input clone's reuse is _set_in_place's
                # reverse-parent edge.
                if parent not in self.mem_usage or not uses[parent]:
                    continue
                if self.fixed and reasons.get(parent) is not None:
                    continue
                in_layout = lowering.get_buffer(parent).layout
                if not hasattr(in_layout, "device_layout"):
                    continue
                # For a non-tagged Pointwise op the pointwise inputs drop a
                # read at a different index than the output write, which must
                # not be aliased over the output.
                if planner._inplace_edge_ok(
                    child_pointwise_inputs=pointwise[name],
                    parent_name=parent,
                    child_device_layout=out_layout.device_layout,
                    parent_device_layout=in_layout.device_layout,
                    child_start=_handoff_child_start(name, ranges),
                    parent_end=_handoff_parent_end(parent, ranges),
                    child_size_per_core=info.get("size_per_core"),
                    parent_size_per_core=self.mem_usage[parent].get("size_per_core"),
                    child_core_div_mismatch=info.get("core_div_mismatch", False),
                    division_invariant=not self.fixed,
                ):
                    candidates[name].append(parent)
        return candidates

    def _set_tile_facts(self, box: Box, op: Any) -> None:
        """An uneven tiling's per-tile bytes and padded extents, and the tile
        reads of a solver that picks tilings, off its split space or off the
        menu: where a run of one nest breaks."""
        if not isinstance(op, ComputedBuffer):
            return
        # Local import: the allocator imports this module.
        from torch_spyre._inductor.scratchpad.allocator import (
            _uneven_padded_extents,
            _uneven_tile_sizes,
        )

        box.tile_sizes = _uneven_tile_sizes(op, box)
        box.padded_extents = _uneven_padded_extents(op, box)
        if self.planner._solver_chooses_tilings or self.planner._tilings_from_menu:
            set_tile_reads(
                box, self.planner._tile_reads(self.lowering, op, self.op_by_name)
            )
