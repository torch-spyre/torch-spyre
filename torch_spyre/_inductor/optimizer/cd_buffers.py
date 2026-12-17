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


"""The buffers the joint solve is handed: one per op, with the divisions it
chooses from, the residency edges to its producers, and the relayout copies."""

from torch_spyre._inductor.logging_utils import get_inductor_logger


from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.optimizer.solver_inputs import in_place_candidates
from torch_spyre._inductor.optimizer.division_inputs import (
    core_division,
    division_map as division_map_of,
    menus_by_name,
    pending_pin_menus,
)
from torch_spyre._inductor.optimizer.cost_inputs import pricing_operations, stood_in_for
from torch_spyre._inductor.loop_node import all_ops


from torch_spyre._C import get_device_size_in_bytes
from torch_spyre._inductor.optimizer.tiling import TileSpec
from torch_spyre._inductor.wsr.coarse_tile import _uneven_output_dim
from torch_spyre._inductor.wsr.loop_tiling_common import is_uneven_tiling
from torch_spyre._inductor.wsr.tile_prediction import predict_frame


from torch_spyre._inductor.optimizer.solver_inputs import (
    carry_read_pairs,
    cd_parent_relayout_candidates,
    producer_division_pairs,
    relayout_copy_buffers,
    tile_reads,
)
from torch_spyre._inductor.optimizer.division_pairs import parent_residency_edges


from collections.abc import Sequence
from typing import Any, Optional
from torch._inductor.ir import ComputedBuffer, Operation
from torch._inductor.graph import GraphLowering
from torch_spyre._inductor.work_division import OpSplitSpace, build_op_split_space
from torch_spyre._inductor.scratchpad.plan_solver import CoreDivisionBuffer, BufferType
from torch_spyre._inductor.optimizer.buffer_reader import (
    handoff_child_start,
    handoff_parent_end,
)
from torch_spyre._inductor.optimizer.solver_inputs import (
    CarryOwnership,
    carry_ownership,
    eligible_clone_inputs,
    input_clone_divisions,
    lifetimes_by_name,
    op_buffer_names,
    residency_by_buffer,
    solve_facts,
    uses_by_name,
)
from torch_spyre._inductor.scratchpad.boundary_clones import _drained_accesses
from torch_spyre._inductor.optimizer.division_inputs import DivisionMap
from torch_spyre._inductor.cost_model import CostParams
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.scratchpad.utils import clone_at_graph_boundaries
from torch_spyre._inductor.scratchpad.coarse_tiling import MAX_SEARCH_TILE_DEPTH
from torch_spyre._inductor import config
from torch_spyre._inductor.loop_node import flat_view
from torch_spyre._inductor.loop_queries import LoopProgram


logger = get_inductor_logger("scratchpad.allocator")


def _uneven_tile_sizes(
    op: ComputedBuffer, buffer: CoreDivisionBuffer
) -> dict[TileSpec, int]:
    """``CoreDivisionBuffer.tile_sizes`` for ``op``'s output: the device bytes
    of one tile under each tiling the solve may choose -- one on the menu, or
    one the SA co-optimizer may generate from the division space -- whose count
    does not divide the output range it tiles (#741 stage 2). Each tile is
    ``ceil(extent / count)`` long, which ``size / count`` would understate;
    the bytes are read off the tile layout ``predict_frame`` predicts, the one
    the apply builds, so ``apply_plan``'s footprint check agrees with them.
    """
    sizes: dict[TileSpec, int] = {}
    for tiling in _solvable_tilings(buffer):
        if not any(
            not axis.is_reduction
            and is_uneven_tiling(op.data.ranges[axis.host_dim], axis.count)
            for axis in tiling.axes
        ):
            continue
        frame = predict_frame(op, tiling)
        if frame is not None:
            sizes[tiling] = get_device_size_in_bytes(frame.layout.device_layout)
    return sizes


def _solvable_tilings(buffer: CoreDivisionBuffer) -> list[TileSpec]:
    """Every tiling the solve may choose for ``buffer``: one on its menu, or
    one the SA co-optimizer may generate from its division space (every spec
    the space admits, nested ones included)."""
    tilings = dict.fromkeys(cd.tiling for cd in buffer.core_divisions)
    space = buffer.division_space
    if space is not None and space.tiling is not None:
        tilings.update(dict.fromkeys(space.tiling.enumerate()))
    return list(tilings)


def _uneven_padded_extents(
    op: ComputedBuffer, buffer: CoreDivisionBuffer
) -> dict[int, tuple[int, int]]:
    """``CoreDivisionBuffer.padded_extents`` for ``op``'s output: for each
    output range a tiling the solve may choose divides unevenly (#741 stage 2),
    the range's extent and the device extent of the dim it tiles. That dim is
    the one ``padded_full_device_layout`` grows (``_uneven_output_dim``); a
    range with none cannot be tiled unevenly, so it is left out."""
    dims = dict.fromkeys(
        axis.host_dim
        for tiling in _solvable_tilings(buffer)
        for axis in tiling.axes
        if not axis.is_reduction
        and is_uneven_tiling(op.data.ranges[axis.host_dim], axis.count)
    )
    layout = op.get_layout()
    device_layout = getattr(layout, "device_layout", None)
    if device_layout is None:
        return {}
    extents: dict[int, tuple[int, int]] = {}
    for dim in dims:
        device_dim, _ = _uneven_output_dim(op, dim, device_layout)
        if device_dim is None:
            continue
        extents[dim] = (
            int(op.data.ranges[dim]),
            int(device_layout.device_size[device_dim]),
        )
    return extents


def solver_generates_divisions(layout_planning: Any) -> bool:
    """Whether the solver the allocator feeds generates divisions at all
    (``generates_divisions()``).

    The others read ``core_divisions`` and ``cd_parent_matches`` exactly as
    before and would never look at a space. Building one is not free -- a
    ``WorkDivisionContext`` and a factor domain per axis, per buffer -- so an
    engine that would ignore the answer does not pay for it.
    """
    return layout_planning.generates_divisions()


def solver_chooses_tilings(layout_planning: Any) -> bool:
    """Whether the solver this allocator feeds picks coarse tilings that
    this allocator applies: off the split space of a solver that generates
    its divisions. CP-SAT takes its tilings off the menu instead
    (``tilings_from_menu()``); ``apply_plan`` applies either.
    """
    return (
        config.auto_coarse_tiling
        and layout_planning.chooses_tilings()
        and layout_planning.generates_divisions()
    )


def division_space(
    op: Operation,
    readers: Sequence[ComputedBuffer] = (),
    *,
    chooses_tilings: bool,
) -> Optional[OpSplitSpace]:
    """The op's split space; ``readers`` are the ops reading its output.

    The tiling half is attached only for the solver that can use it (see
    :func:`solver_chooses_tilings`): deriving it costs a stick-alignment
    analysis per output dim, so an engine that would ignore the answer does
    not pay for it.
    """
    # Local: enumerate_tilings imports scratchpad.coarse_tiling, which
    # imports this module.
    from torch_spyre._inductor.wsr.enumerate_tilings import build_tiling_space

    tiling = (
        build_tiling_space(op, max_dims=MAX_SEARCH_TILE_DEPTH, readers=readers)
        if chooses_tilings
        else None
    )
    return build_op_split_space(op, config.sencores, tiling=tiling)


def build_cd_bound_buffers(
    optimization_graph: SpyreOptimizationGraph,
    graph: GraphLowering,
    in_place: Optional[dict[str, list[str]]],
    division_map: DivisionMap,
    *,
    program: LoopProgram,
    size: int,
    layout_planning: Any,
) -> tuple[list[CoreDivisionBuffer], CarryOwnership]:
    """Build the ``CoreDivisionBuffer``s handed to the solver.

    Every buffer carries its candidate divisions and is sized by its
    *total* device footprint plus its producer edges (``parent_proj``); the
    solver picks a division and divides by its ``output_partition``.
    Counted-loop lifetimes still filter unsafe in-place handoffs before the
    solver compares those total footprints.

    Each buffer also carries the same two relations *per candidate*, for a
    solver that generates divisions rather than indexing the list: the
    residency edge to each divided producer, and -- where
    :class:`DivisionMap` allows one and the solver is one that generates
    (see :func:`solver_generates_divisions`) -- its op's split space.
    """
    divisions = division_map.divisions
    indices = (
        {name: list(range(len(divs))) for name, divs in divisions.items()}
        if division_map.menu_indices is None
        else division_map.menu_indices
    )
    # Per-plan interning of relayout destination views, per parent (see
    # cd_parent_relayout_candidates): group ids are only meaningful within one plan.
    relayout_view_groups: dict[str, dict[object, int]] = {}
    program.check_current(graph, where="_build_cd_bound_buffers")
    generates_divisions = solver_generates_divisions(layout_planning)
    chooses_tilings = solver_chooses_tilings(layout_planning)
    facts = solve_facts(optimization_graph).buffers
    uses_by_buffer = uses_by_name(optimization_graph)
    live_ranges = lifetimes_by_name(optimization_graph)
    drain_plans = solve_facts(optimization_graph).drain_plans
    # A collective has no division pair with any resident buffer, so its
    # edge to a carry would force the carry into HBM.  A planned drain is
    # what that collective (and every later access) reads instead, so those
    # edges do not exist.
    drained_accesses = _drained_accesses(drain_plans)
    in_place = {} if in_place is None else in_place
    operations = flat_view(graph.operations)
    op_by_name = {op.name: op for op in operations}
    graph_output_names = solve_facts(optimization_graph).output_names
    readers_by_name: dict[str, list[ComputedBuffer]] = {}
    if chooses_tilings:
        for reader in operations:
            if isinstance(reader, ComputedBuffer):
                for name in {read.name for read in reader.get_read_writes().reads}:
                    readers_by_name.setdefault(name, []).append(reader)

    prep_cache: dict = {}
    buffers: list[CoreDivisionBuffer] = []
    # Ops whose menu offers a tiling: the solve decides their untiled-only
    # bars (``untiled_bar``) instead of the allocator.
    tileable = {
        name
        for name, divs in divisions.items()
        if any(not cd.tiling.is_untiled for cd in divs)
    }
    residency_by_buf = residency_by_buffer(optimization_graph, tileable)

    # Resolve every compiler-tagged carry before constructing any buffer.
    # If its aliased update cannot be represented as a physical-ownership
    # edge, fail closed by leaving the storage in HBM.  The storage usually
    # precedes its update in graph order, so doing this up front avoids
    # discovering the malformed contract after its solver record is built.
    carry = carry_ownership(optimization_graph, indices, residency_by_buf)

    input_clone_matches: dict[str, dict[str, list[tuple[int, int]]]] = {}
    # Consumer op name -> input clones for which it is the last reader, and so
    # may reuse the clone's LX slot in place (reverse-parent, #3212). Stays
    # empty unless cloning is on, making the reverse-parent block in the output
    # loop a no-op otherwise.
    last_consumer_clones: dict[str, list[str]] = {}
    if clone_at_graph_boundaries():
        for input_name in eligible_clone_inputs(optimization_graph):
            divs, matches = input_clone_divisions(
                optimization_graph, input_name, indices
            )
            # No division matched any consumer, or the clone can own none of the
            # views they accept -> the clone has no valid core division and
            # could never reside, so don't hand an unplaceable
            # buffer to the solver (it would trip the >=1-division invariant).
            # The input simply stays in HBM, as it would uncloned.
            if not divs:
                continue
            input_clone_matches[input_name] = matches
            residency_by_buf[input_name] = None
            # Only the op at the clone's last-use tick both reads the clone and
            # writes its own output, so only it satisfies the single handoff
            # tick for reusing the clone's slot in place.
            last_use = uses_by_buffer[input_name][-1]
            last_consumer_clones.setdefault(operations[last_use].name, []).append(
                input_name
            )
            buffers.append(
                CoreDivisionBuffer(
                    input_name,
                    facts[input_name].size,
                    uses_by_buffer[input_name],
                    first_use_is_read=True,
                    in_place_parents=[],
                    core_divisions=divs,
                    parents=[],
                    cd_parent_matches={},
                    residency_reason=None,
                    lifetime=live_ranges[input_name],
                    boundary=BufferType.Input,
                )
            )

    for output_name in op_buffer_names(optimization_graph):
        info = facts[output_name]
        uses = uses_by_buffer[output_name]

        op = op_by_name.get(output_name)
        residency_reason = residency_by_buf[output_name]

        buf_divisions = divisions[output_name]
        # Drain plans can extend a parent's lifetime after the in-place
        # candidates were computed. Recheck adjacency with the same final
        # bounds handed to the solver so stale handoffs cannot reach it.
        parents = [
            parent
            for parent in in_place.get(output_name, [])
            if handoff_parent_end(parent, live_ranges)
            == handoff_child_start(output_name, live_ranges)
        ]
        footprint = info.size  # total footprint; solver divides per chosen cd
        parent_proj = [
            parent
            for parent in info.read_names
            if output_name not in drained_accesses.get(parent, ())
        ]
        # Only the annealer reads the edges, and they hold IR, so they are
        # built from the lowering here; the pairs come from the graph.
        residency_edges = (
            parent_residency_edges(
                op,
                parent_proj,
                op_by_name,
                prep_cache,
                residency_by_buf,
                graph=graph,
            )
            if generates_divisions
            else {}
        )
        cd_parent_matches = producer_division_pairs(
            optimization_graph,
            output_name,
            parent_proj,
            indices,
            residency_by_buf,
        )

        # A for_each_tile update writes through a MutationLayout whose
        # dependency is named after the update op, even though the bytes
        # belong to the persistent carry storage.  Model that write as a
        # producer -> consumer edge so a resident carry is legal only when
        # the solver chooses identical physical ownership for the initial
        # storage and every update.  A relayout cannot satisfy an in-place
        # write, so this edge deliberately has match pairs only.
        #
        # Folded into cd_parent_matches BEFORE cd_parent_relayout_candidates runs
        # (not after, as a prior version of this did): a sibling parent's
        # own relayout candidates get capped against cd_parent_matches
        # inside that call, and a cap that ran before the carry's matches
        # existed could prune away the one candidate that would have let
        # that sibling land on a division the carry already occupies for
        # free (cyang49's PR #5057 review). original_parent_proj (the
        # pre-carry snapshot) is what every "already a direct read"
        # membership check below is against, so a storage this same op
        # also reads directly keeps getting the intersected (update AND
        # read) match pairs either block alone would have produced,
        # independent of which block runs first -- and is what
        # cd_parent_relayout_candidates is called with: no carry-touched storage
        # name is ever added to parent_proj before that call, so it is
        # never offered as a relayout candidate at all (a relayout copy
        # taken before the update would be stale, whether or not the
        # storage happens to also be an ordinary read). Carry-touched
        # names are appended to the real parent_proj only afterward.
        original_parent_proj = list(parent_proj)
        carry_storage_names: list[str] = []
        carry_edge = carry.writer_pairs.get(output_name)
        if carry_edge is not None:
            storage_name, update_matches = carry_edge
            update_matches = list(update_matches)
            if storage_name in original_parent_proj:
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
        for storage_name, read_matches in carry_read_pairs(
            optimization_graph, carry, output_name, indices
        ).items():
            # Also checks carry_storage_names, not just original_parent_proj:
            # a storage that is THIS op's own carry-update target (recorded
            # above) but not a direct read never enters original_parent_proj,
            # so without this a self-overlap -- two sequential mutations of
            # one carry, where this op both updates storage S and reads
            # another update that also writes S -- would overwrite the
            # update-edge's match_pairs with the unfiltered read-edge ones
            # instead of intersecting them, same loss of constraint the
            # direct-read branch above exists to prevent.
            if storage_name in original_parent_proj or storage_name in (
                carry_storage_names
            ):
                known = set(cd_parent_matches.get(storage_name, []))
                read_matches = [p for p in read_matches if p in known]
            if storage_name not in carry_storage_names:
                carry_storage_names.append(storage_name)
            cd_parent_matches[storage_name] = read_matches

        relayout_parent_names = [
            parent for parent in parent_proj if parent not in carry_storage_names
        ]
        # Merge clone-supplied free divisions BEFORE the call: the
        # cap-and-rank step inside cd_parent_relayout_candidates pins the candidate
        # group that would let a parent join a division another parent
        # already occupies for free, and an input clone's reusable slot
        # (#3212) is one such free division -- merged only after the call,
        # a positive lx_solver_relayout_groups_per_edge cap could prune the
        # one group matching it and silently drop a residency option
        # (cyang49's PR #5057 review). The carry branch above has already
        # run, so the intersection it applies to a carry storage's
        # match_pairs is unaffected by this merge; the re-merge after
        # the call below stays for carry storages that only join
        # parent_proj between the two points.
        for input_name in parent_proj:
            if input_name in input_clone_matches:
                cd_parent_matches[input_name] = input_clone_matches[input_name][
                    output_name
                ]
        cd_parent_relayouts = cd_parent_relayout_candidates(
            optimization_graph,
            output_name,
            buf_divisions,
            relayout_parent_names,
            indices,
            residency_by_buf,
            cd_parent_matches,
            carry_writers=carry.writers,
            view_groups=relayout_view_groups,
        )
        for storage_name in carry_storage_names:
            if storage_name not in parent_proj:
                parent_proj.append(storage_name)

        for input_name in parent_proj:
            if input_name in input_clone_matches:
                cd_parent_matches[input_name] = input_clone_matches[input_name][
                    output_name
                ]

        # Reverse-parent edge (#3212): when this op is an input clone's last
        # reader, let it reuse the clone's LX slot in place. Division-invariant
        # gate (pointwise child reading the clone + matching device layout;
        # single tick guaranteed by "last reader"); per-core size and core
        # division are deferred to the solver, which also gates the merge on the
        # cd_parent_matches entry set just above. Multi-output ops carry a
        # MultiOutputLayout with no single device_layout and cannot alias one
        # clone, so they are skipped.
        for clone_name in last_consumer_clones.get(output_name, []):
            if clone_name in parents:
                continue
            if clone_name in info.in_place_input_clones and handoff_parent_end(
                clone_name, live_ranges
            ) == handoff_child_start(output_name, live_ranges):
                parents.append(clone_name)

        buffer = CoreDivisionBuffer(
            output_name,
            footprint,
            uses,
            # An op output is a computed buffer: ``uses[0]`` is the
            # producing write, as on the placement path above. (Only the
            # input-clone loop above sets this True.)
            first_use_is_read=False,
            in_place_parents=parents,
            core_divisions=buf_divisions,
            parents=parent_proj,
            cd_parent_matches=cd_parent_matches,
            cd_parent_relayouts=cd_parent_relayouts,
            residency_edges=residency_edges,
            residency_reason=residency_reason,
            untiled_bar=info.untiled_bar if output_name in tileable else None,
            lifetime=live_ranges[output_name],
            op_position=info.tick,
            boundary=BufferType.Output
            if output_name in graph_output_names
            else BufferType.Intermediate,
        )
        if (
            op is not None
            and output_name in division_map.enumerated
            and generates_divisions
        ):
            buffer.division_space = division_space(
                op,
                readers_by_name.get(output_name, ()),
                chooses_tilings=chooses_tilings,
            )
        if isinstance(op, ComputedBuffer):
            buffer.tile_sizes = _uneven_tile_sizes(op, buffer)
            buffer.padded_extents = _uneven_padded_extents(op, buffer)
        # Where a run of one nest breaks, for whichever solver picks tilings:
        # off its split space or off the menu.
        if (chooses_tilings or layout_planning.tilings_from_menu()) and isinstance(
            op, ComputedBuffer
        ):
            buffer.tile_reads = tile_reads(graph, op, op_by_name)
        buffers.append(buffer)
    buffers.extend(relayout_copy_buffers(buffers, size))
    return buffers, carry


def direct_read_candidates_priced(
    op,
    divisions,
    buffers,
    *,
    program: LoopProgram,
    stands_in_for: Operation | None,
    cost_params: CostParams,
) -> bool:
    """Whether every candidate division of ``op``, the projected direct read
    standing in for ``stands_in_for`` (the graph's op), has a transport
    price. The trip is asked of ``stands_in_for``: ``program`` does not hold
    ``op``."""
    from torch_spyre._inductor.cost_model import transport_dma_cost_available
    from torch_spyre._inductor.cost_features import extract_op_features
    from torch_spyre._inductor.optimizer.sa_family import _work_slices

    if op is None or not any(buf.name == op.get_name() for buf in buffers):
        return False
    is_lx = {buf.name: buf.sym_is_lx for buf in buffers}
    return all(
        transport_dma_cost_available(
            extract_op_features(
                op,
                _work_slices(op, division),
                program=program,
                stands_in_for=stands_in_for,
                is_lx=is_lx,
            ),
            cost_params,
        )
        for division in divisions
    )


def prepare_buffers(
    optimization_graph: SpyreOptimizationGraph,
    graph: GraphLowering,
    *,
    program: LoopProgram,
    size: int,
    layout_planning: Any,
    cost_params: CostParams,
) -> tuple[list[CoreDivisionBuffer], CarryOwnership]:
    """The solve's buffers, and the loop carries they were tied to.

    A division pinned for a direct read whose candidates are unproved or
    unpriced is kept at the upstream division and the buffers are built again."""
    # Joint selection derives its own divisions; fixed-division plans do not apply.
    # The post-loop drain plans were validated exactly once, by the read of the
    # solve: the residency gate, the lifetime extension and the push must all
    # consume this same object.  Re-deriving it after the solve could disagree
    # with what residency actually admitted.
    in_place = in_place_candidates(optimization_graph)
    division_map = division_map_of(menus_by_name(optimization_graph))
    divisions = division_map.divisions
    graph_op_by_name = {op.get_name(): op for op in all_ops(graph.operations)}
    pins = pending_pin_menus(optimization_graph)
    pending = {name: graph_op_by_name[name] for name in pins}
    while True:
        buffers, carry = build_cd_bound_buffers(
            optimization_graph,
            graph,
            in_place,
            division_map,
            program=program,
            size=size,
            layout_planning=layout_planning,
        )
        if not pending:
            return buffers, carry
        pricing = {op.get_name(): op for op in pricing_operations(graph, buffers)}
        rejected = [
            name
            for name, op in pending.items()
            if pricing.get(name) is None
            or pricing.get(name) is op
            # The priced op is the projection's stand-in for ``op``, which is
            # the one the program holds.
            or not direct_read_candidates_priced(
                pricing[name],
                divisions[name],
                buffers,
                program=program,
                stands_in_for=stood_in_for(pricing[name], graph_op_by_name),
                cost_params=cost_params,
            )
        ]
        if not rejected:
            return buffers, carry
        for name in rejected:
            pending.pop(name)
            menu = pins[name]
            assert menu.pin_index is not None
            fixed = core_division(menu.options[menu.pin_index])
            assert fixed.cores_used <= config.sencores, (
                f"{name}: fixed direct-read division over the "
                f"{config.sencores}-core budget"
            )
            if menu.pin_violation is not None:
                raise Unsupported(menu.pin_violation)
            logger.debug(
                "keep upstream division for %s: unproved or unpriced direct read",
                name,
            )
            divisions[name] = [fixed]
            if division_map.menu_indices is not None:
                division_map.menu_indices[name] = [menu.pin_index]
            division_map.enumerated.discard(name)
        # Menus affect input clones and relayouts. Rebuild their actual
        # allocation context and recheck the remaining expanded reads.
        # Rejection is monotonic, so this terminates after at most one pin
        # per deferred read, without changing the graph or the late proof.
