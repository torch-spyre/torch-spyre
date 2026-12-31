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

"""``SpyreScheduler``: Inductor's ``Scheduler`` with Spyre's own build pipeline.

Spyre uses none of Inductor's fusion, fission or reordering: it groups ops into
kernels itself (``fusion.spyre_fuse_nodes``), plans LX before scheduling and
plans the HBM pool after grouping. So this subclass replaces ``Scheduler._init``,
the build pipeline, and inherits everything after it: ``codegen``, the wrapper's
interaction, buffer freeing.

The pipeline, in order:

1. Codegen state: every attribute upstream codegen reads, with Spyre's values
   (``_init_codegen_state``).
2. One scheduler node per leaf operation, in emission order: a loop body's
   no-op allocations and non-Spyre extern kernels come immediately before its
   outermost loop, everything else in program order (``_build_leaves``).
   ``graph.operations`` becomes the leaf list (``expand``).
3. Upstream bookkeeping: zero-dim CPU inputs, ``prune_deps``, donated buffers,
   the name tables, the traced order of collectives.
4. ``compute_dependencies`` (upstream) on the flat list, with each device-read
   trip count filed as a dependency of its loop's first leaf.
4a. Dead-node elimination with a loop as one unit (``dead_node_elimination``).
5. Order fields on every node (``init_group_node`` reads them when
   ``spyre_fuse_nodes`` builds a bundle).
6. Each ``LoopNode`` becomes one ``LoopSchedulerNode``, built bottom-up from the
   loop tree after dependency analysis (``_group_loops``).
7. Spyre's node passes, in order: ``CustomPreFusionPasses`` then
   ``CustomPostFusionPasses`` (wait sinking, ``spyre_fuse_nodes``, kernel
   preparation, HBM-pool planning).
8. ``compute_last_usage`` (upstream).

The order the pre-scheduling passes hand over is program order and must already
be topological; it is checked, not sorted (step 4).

Not run, because Spyre needs none of them: the topological sorts, upstream
dead-node elimination, ``compute_ancestors``, ``compute_input_distances``,
foreach and combo kernels, ``fuse_nodes``, ``merge_loops``, multi-template
finalization, stream and mempool assignment, distributed autotune, switch
ordering, ``reorder_for_peak_memory``, comm-overlap reordering and
``simple_overlap``, partition reordering, ``process_grouped_nodes``. So these
Inductor settings have no effect on a Spyre graph: ``reorder_for_peak_memory``,
``aten_distributed_optimizations.enable_simple_overlap``,
``reorder_for_compute_comm_overlap``, ``combo_kernels``, graph-partition
reordering, ``test_configs.track_memory_lifecycle``, distributed autotune (the
first two were measured to leave every Spyre graph unchanged; the rest are
CUDA/Triton features). ``use_dce`` is honoured.

On a torch release outside ``loop_scheduler.SUPPORTED_RELEASES`` the build warns
once and proceeds (``warn_if_unsupported_release``); the attribute test and the
``UPSTREAM_SURFACE`` diff are the upgrade gate.

Building the loop nodes after dependency analysis is what lets the dependency
code be upstream's unchanged: renames, users and mutation ordering are computed
the way Inductor computes them for any flat list, and the loop's dependencies are
its children's union.

Design: ``docs/superpowers/specs/2026-12-31-spyre-scheduler-subclass-design.md``
(local) and ``docs/source/compiler/inductor_frontend.md``.
"""

from __future__ import annotations

import dataclasses
import itertools
from typing import Any

import torch
from torch._inductor import comms, ir
from torch._inductor import config as inductor_config
from torch._inductor import scheduler as scheduler_module
from torch._inductor.scheduler import (
    BaseScheduling,
    BaseSchedulerNode,
    ExternKernelSchedulerNode,
    NopKernelSchedulerNode,
    Scheduler,
)
from torch._inductor.debug import log_ir_post_fusion, log_ir_pre_fusion
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from . import loop_scheduler
from .constants import DEVICE_NAME
from .errors import Unsupported
from .logging_utils import get_inductor_logger, warn_once
from .loop_facts import runs_once_outside_loops
from .loop_node import LoopNode, all_ops, expand, has_loop_nodes, top_level
from .loop_scheduler import LoopSchedulerNode, _check_members, _descendants

logger = get_inductor_logger("spyre_scheduler")

# Attributes stock ``Scheduler._init`` sets that SpyreScheduler does not, each
# with why: only a stage SpyreScheduler does not run reads it. The attribute test
# (test_spyre_scheduler.py) fails when upstream adds one that is in neither set.
ALLOWED_MISSING: dict[str, str] = {
    "seen_template_fusions": "template fusion only (fuse_nodes)",
    "logged_slow_fusion": "fusion benchmarking only (fuse_nodes)",
}

# The upstream code SpyreScheduler calls or inherits and relies on, for the
# torch-upgrade diff. ``Scheduler._init`` is listed although it is replaced: a
# change there means upstream added or moved a stage, which may set state codegen
# reads (the attribute test) or change what a stage we call expects.
UPSTREAM_SURFACE: tuple[str, ...] = (
    "Scheduler._init -- diffed so a new upstream stage is seen",
    "Scheduler.create_scheduler_node -- one node per leaf operation",
    "Scheduler.update_zero_dim_cpu_tensor -- records zero-dim CPU inputs",
    "Scheduler.get_donated_buffers -- name_to_donated_buffer",
    "Scheduler.compute_dependencies -- renames, users, mutation StarDeps, "
    "additional deps, on a flat topological list",
    "Scheduler.compute_last_usage -- last_usage per node, recursively",
    "Scheduler.codegen -- inherited, with _codegen_partitions / _codegen",
    "Scheduler.free_buffers -- inherited",
    "Scheduler.get_buf_stream -- defaults to stream 0 for an unknown name",
    "Scheduler.get_buf_mempool -- defaults to None for an unknown name",
    "BaseSchedulerNode.prune_deps -- called on every node after creation",
    "comms.decide_global_ordering_of_comms -- keeps traced collective order",
    "scheduler.refresh_group_node_dependencies -- a loop node's dependencies "
    "are its children's union, unmet ones minus the loop's own buffers",
    "FusedSchedulerNode.get_nodes -- a loop node's children, inherited",
)


@dataclasses.dataclass
class _LoopShape:
    """The loop tree of the graph, over scheduler nodes.

    ``top``: the top-level entries in emission order, a ``LoopNode`` standing for
    its whole loop. ``children``: each loop's direct children in body order (leaf
    scheduler nodes and nested ``LoopNode``s; hoisted ops are not children).
    ``outermost``: each body leaf's name to its outermost loop. ``leaves``: every
    leaf under each loop, nested ones included, in body order.
    """

    top: list[BaseSchedulerNode | LoopNode] = dataclasses.field(default_factory=list)
    children: dict[LoopNode, list[BaseSchedulerNode | LoopNode]] = dataclasses.field(
        default_factory=dict
    )
    outermost: dict[str, LoopNode] = dataclasses.field(default_factory=dict)
    leaves: dict[LoopNode, list[BaseSchedulerNode]] = dataclasses.field(
        default_factory=dict
    )


class SpyreScheduler(Scheduler):
    """Inductor's scheduler with Spyre's build pipeline (see the module docstring).

    Code generation is inherited unchanged.
    """

    def _init(self, nodes: list[ir.Operation]) -> None:
        warn_if_unsupported_release()
        self._init_codegen_state()
        self.nodes, self._loop_shape = self._build_leaves(nodes)
        # Scheduler-time readers of graph.operations (kernel preparation's LX
        # read contracts) expect leaf ops; each LoopNode keeps its body.
        expand(V.graph)
        self.update_zero_dim_cpu_tensor()
        # Creating nodes can add constants, as upstream notes.
        self.available_buffer_names.update(V.graph.constants.keys())
        for node in self.nodes:
            node.prune_deps()
        self.name_to_donated_buffer = self.get_donated_buffers()
        self.name_to_node = {n.get_name(): n for n in self.nodes}
        self.name_to_buf = {
            buf.get_name(): buf for node in self.nodes for buf in node.get_outputs()
        }
        self.name_to_fused_node = dict(self.name_to_node)
        self.nodes = comms.decide_global_ordering_of_comms(
            self.nodes, self.name_to_buf, self.name_to_fused_node
        )
        self._add_count_source_deps(self._loop_shape)
        self.compute_dependencies()
        self._check_topological()
        self.dead_node_elimination()
        _set_order_fields(self.nodes)
        self.num_orig_nodes = len(self.nodes)
        self.nodes = self._group_loops(self._loop_shape)
        log_ir_pre_fusion(self.nodes)
        self.nodes = self._run_spyre_node_passes(self.nodes)
        self.compute_last_usage()
        log_ir_post_fusion(self.nodes)
        V.debug.graph_diagram(self.nodes)
        self.debug_draw_graph()

    def _check_topological(self) -> None:
        """Raise when a node depends on a buffer a later node writes.

        Program order is topological by construction of the pre-scheduling
        pipeline; a violation is a pass bug, and sorting would hide it (and move
        nodes after LX planning has placed them)."""
        producer = {
            name: index
            for index, node in enumerate(self.nodes)
            for name in node.get_buffer_names()
        }
        for index, node in enumerate(self.nodes):
            for dep in node.unmet_dependencies:
                later = producer.get(dep.name)
                if later is not None and later > index:
                    raise RuntimeError(
                        f"{node.get_name()} depends on {dep.name}, which "
                        f"{self.nodes[later].get_name()} writes later: the "
                        "pre-scheduling passes must hand over a topological order"
                    )

    @staticmethod
    def _run_spyre_node_passes(
        nodes: list[BaseSchedulerNode],
    ) -> list[BaseSchedulerNode]:
        """Spyre's node-pass pipelines, which return early on a graph with no
        Spyre node. Looked up on the passes module when called, so a test can
        replace them there."""
        from . import passes

        nodes = passes.CustomPreFusionPasses()(nodes)
        return passes.CustomPostFusionPasses()(nodes)

    def _build_leaves(
        self, operations: list[ir.Operation]
    ) -> tuple[list[BaseSchedulerNode], _LoopShape]:
        """One scheduler node per leaf op, in emission order, and the loop tree.

        The checks are the ones ``loop_scheduler._build_loop_scheduler_node``
        makes on the patched path, with the same messages; that copy goes when
        the patched path is deleted.
        """
        shape = _LoopShape()
        flat: list[BaseSchedulerNode] = []
        for op in top_level(operations):
            if not isinstance(op, LoopNode):
                node = self.create_scheduler_node(op)
                flat.append(node)
                shape.top.append(node)
                continue
            hoisted: list[BaseSchedulerNode] = []
            leaves: list[BaseSchedulerNode] = []
            self._build_loop(op, op, shape, hoisted, leaves)
            written = {name for leaf in leaves for name in leaf.get_buffer_names()}
            for snode in hoisted:
                produced = {d.name for d in snode.read_writes.reads} & written
                if produced:
                    raise Unsupported(
                        f"{type(snode.node).__name__} {snode.get_name()} in counted "
                        f"loop {op.get_name()} reads {sorted(produced)}, which the "
                        "loop writes, so it cannot be placed before the loop"
                    )
            flat.extend(hoisted)
            flat.extend(leaves)
            shape.top.extend(hoisted)
            shape.top.append(op)
        return flat, shape

    def _build_loop(
        self,
        loop: LoopNode,
        outermost: LoopNode,
        shape: _LoopShape,
        hoisted: list[BaseSchedulerNode],
        leaves: list[BaseSchedulerNode],
    ) -> None:
        """Create ``loop``'s body nodes: leaves go to ``leaves`` (in body order,
        nested loops' included), no-ops and non-Spyre extern kernels to
        ``hoisted``. A Spyre extern kernel in a body is a pass bug: the IR places
        it before the loop."""
        start = len(leaves)
        children: list[BaseSchedulerNode | LoopNode] = []
        kernels: list[ir.Operation] = []
        for op in loop.body:
            if isinstance(op, LoopNode):
                self._build_loop(op, outermost, shape, hoisted, leaves)
                children.append(op)
                continue
            snode = self.create_scheduler_node(op)
            if isinstance(snode, ExternKernelSchedulerNode) and (
                runs_once_outside_loops(op)
            ):
                raise RuntimeError(
                    f"extern kernel {snode.get_name()} in the body of "
                    f"{loop.get_name()}: the IR places it before the loop"
                )
            if isinstance(snode, (NopKernelSchedulerNode, ExternKernelSchedulerNode)):
                hoisted.append(snode)
                continue
            children.append(snode)
            kernels.append(op)
            leaves.append(snode)
            shape.outermost[snode.get_name()] = outermost
        if not children:
            raise Unsupported(
                f"counted loop {loop.get_name()} whose body has no kernel"
            )
        _check_members(loop, kernels)
        shape.children[loop] = children
        shape.leaves[loop] = leaves[start:]

    def dead_node_elimination(self) -> None:
        """Remove what nothing live reads, treating each loop as one unit.

        Runs on the flat list, before the loops are grouped, in reverse program
        order. Outside loops it is upstream's rule: a node goes when it has no
        side effects (``has_spyre_side_effects``) and every user of every output
        is weak or removed, and an output with no live user is marked removed
        even when its node stays. A loop is atomic: it is live when a member has
        side effects or a member's output has a live user outside the loop, and
        a live loop keeps every member and every member's buffer (a body buffer
        nobody reads is dead compute, not wrong code). A dead loop goes whole.
        Weak dependencies on removed nodes are pruned afterwards, as upstream
        does. ``config.use_dce = False`` skips it, as it skips upstream's.
        """
        if not inductor_config.use_dce:
            return
        shape = self._loop_shape
        removed = V.graph.removed_operations

        def dead(user) -> bool:
            return user.is_weak or user.get_name() in removed

        kept: list[BaseSchedulerNode | LoopNode] = []
        for entry in reversed(shape.top):
            if isinstance(entry, LoopNode):
                members = shape.leaves[entry]
                inside = {m.get_name() for m in members}
                live = any(has_spyre_side_effects(m) for m in members) or any(
                    not dead(user) and user.get_name() not in inside
                    for m in members
                    for buf in m.get_outputs()
                    for user in buf.users
                )
                if live:
                    kept.append(entry)
                    continue
                self._remove(members)
                removed.update(loop.get_name() for loop in _loops_under(shape, entry))
                continue
            active = False
            for buf in entry.get_outputs():
                if all(dead(user) for user in buf.users):
                    V.graph.removed_buffers.add(buf.get_name())
                else:
                    active = True
            if active or has_spyre_side_effects(entry):
                kept.append(entry)
            else:
                self._remove([entry])
        shape.top = list(reversed(kept))
        self.nodes = [n for n in self.nodes if n.get_name() not in removed]
        for node in self.nodes:
            node.prune_weak_deps()

    def _remove(self, nodes: list[BaseSchedulerNode]) -> None:
        """Mark ``nodes`` and their buffers removed, and drop them from the users
        of what they read, as upstream's pass does."""
        for node in nodes:
            name = node.get_name()
            V.graph.removed_operations.add(name)
            V.graph.removed_buffers.update(node.get_buffer_names())
            for read in node.read_writes.reads:
                buf = self.name_to_buf.get(read.name)
                if buf is not None:
                    buf.users = [u for u in buf.users if u.node.get_name() != name]

    @staticmethod
    def _add_count_source_deps(shape: _LoopShape) -> None:
        """A loop whose trip count is read on the device reads its count buffer
        at entry, before any body op: file the buffer as a dependency of the
        loop's first leaf, so ``compute_dependencies`` orders and keeps its
        writer like any other read. Skipped when the loop writes the buffer."""
        for loop, leaves in shape.leaves.items():
            source = loop.count_source
            if source is None:
                continue
            if any(source.buffer in leaf.get_buffer_names() for leaf in leaves):
                continue
            V.graph.additional_star_deps[leaves[0].get_name()].add(source.buffer)

    def _group_loops(self, shape: _LoopShape) -> list[BaseSchedulerNode]:
        """Each top-level ``LoopNode`` as one ``LoopSchedulerNode``, nested loops
        nested, built bottom-up from the tree; every member's name maps to the
        outermost loop node, as a fused group's members do."""

        def build(loop: LoopNode) -> LoopSchedulerNode:
            kids = [
                build(child) if isinstance(child, LoopNode) else child
                for child in shape.children[loop]
            ]
            return LoopSchedulerNode.from_dependent_children(self, kids, loop)

        top: list[BaseSchedulerNode] = []
        for entry in shape.top:
            if not isinstance(entry, LoopNode):
                top.append(entry)
                continue
            group = build(entry)
            self.name_to_fused_node[group.get_name()] = group
            for inner in _descendants(group):
                self.name_to_fused_node[inner.get_name()] = group
            top.append(group)
        return top

    def _init_codegen_state(self) -> None:
        """Every attribute upstream code generation and the wrapper read.

        Spyre has no CUDA streams or memory pools: their tables stay empty, and
        the lookups (``get_buf_stream``, ``get_buf_mempool``) default for a name
        they do not hold.
        """
        V.graph.scheduler = self
        self._tiling_memory_cache: dict[tuple[Any, ...], Any] = {}
        self.backends: dict[torch.device, BaseScheduling] = {}
        self.post_grad_graph_id = next(scheduler_module._post_grad_graph_counter)
        self._graph_partition_counter = itertools.count()
        self.completed_operations = OrderedSet()
        self.available_buffer_names = OrderedSet(
            [
                *V.graph.graph_inputs.keys(),
                *V.graph.constants.keys(),
                *V.graph.torchbind_constants.keys(),
            ]
        )
        self.previous_node = None
        self.current_node = None
        self.default_device_context = None
        self.mutation_real_name: dict[str, str] = {}
        self.mutation_renames: dict[str, str] = {}
        self.node_to_mempool: dict[BaseSchedulerNode, tuple[int, int] | None] = {}
        self.buff_to_mempool: dict[str, tuple[int, int] | None] = {}
        self._mempool_nodes = False
        self.node_to_stream: dict[BaseSchedulerNode, int] = {}
        self.buff_to_stream: dict[str, int] = {}
        self._multi_stream_nodes = False
        self.stream_idx_to_user_obj_idx: dict[int, int] = {}
        self.user_obj_idx_to_stream_idx: dict[int, int] = {}
        self.buffer_names_to_free = OrderedSet()
        self.origin_to_index: dict[torch.fx.Node, int] = {}
        self._current_stream_ctx = None
        # Unlike V.graph.removed_buffers: an op removed whose buffer is still
        # needed. Read by SuperDSCScheduling._live_nodes and by codegen.
        self.removed_ops = OrderedSet()


def _loops_under(shape: _LoopShape, loop: LoopNode) -> list[LoopNode]:
    """``loop`` and every loop nested in it."""
    out = [loop]
    for child in shape.children[loop]:
        if isinstance(child, LoopNode):
            out.extend(_loops_under(shape, child))
    return out


def _set_order_fields(nodes: list) -> None:
    """Give every node the fields ``compute_ancestors`` and
    ``compute_input_distances`` would set, which SpyreScheduler does not call:
    ``init_group_node`` reads them on every member when ``spyre_fuse_nodes``
    builds a ``FusedSchedulerNode``. Nothing else reads them here."""
    for index, node in enumerate(nodes):
        node.min_order = node.max_order = index
        node.min_input_distance = node.max_input_distance = 0


def has_spyre_side_effects(node: BaseSchedulerNode) -> bool:
    """Whether ``node`` must run although nothing reads what it writes.

    Upstream's own rule, plus two Spyre conventions the stock pass cannot see
    (formerly a patch of ``SchedulerNode.has_side_effects`` in patches.py):

    - ``_coarse_tile_force_live``: a coarse-tile copy-out whose updated value is
      read by the NEXT outer-tile trip's copy-in, a read the single-pass IR does
      not show (``wsr/coarse_tile._lower_reduction``);
    - a ``ComputedBuffer`` with a ``MutationLayoutSHOULDREMOVE`` layout writes
      into a pre-existing buffer (``copy_forced``'s destination, for example), so
      no reader names its output.
    """
    op = getattr(node, "node", None)
    if getattr(op, "_coarse_tile_force_live", False):
        return True
    if isinstance(op, ir.ComputedBuffer) and isinstance(
        op.layout, ir.MutationLayoutSHOULDREMOVE
    ):
        return True
    return node.has_side_effects()


def warn_if_unsupported_release() -> None:
    """Warn, once per release, when torch is outside the releases the build
    pipeline was checked against. The build proceeds (decided 2026-12-31)."""
    if loop_scheduler.loop_scheduler_supported():
        return
    supported = ", ".join(
        f"{major}.{minor}" for major, minor in loop_scheduler.SUPPORTED_RELEASES
    )
    warn_once(
        logger,
        f"unsupported torch {torch.__version__}",
        "SpyreScheduler was checked against torch %s.x, not %s: building anyway. "
        "Run the SpyreScheduler tests and diff UPSTREAM_SURFACE before relying "
        "on it.",
        supported,
        torch.__version__,
    )


def graph_has_spyre_op(operations) -> bool:
    """Whether any leaf operation (inside loops too) runs on the Spyre device."""
    for op in all_ops(operations):
        device = op.get_device()
        if device is not None and device.type == DEVICE_NAME:
            return True
    return False


def build_scheduler(graph) -> Scheduler:
    """The scheduler for ``graph``, as ``GraphLowering._update_scheduler`` builds
    it: ``SpyreScheduler`` for a graph with a Spyre op, the stock ``Scheduler``
    otherwise (a CPU graph compiled inside a Spyre compile keeps Inductor's own
    pipeline, fusion included)."""
    operations = graph.operations
    spyre = graph_has_spyre_op(operations)
    if not spyre and has_loop_nodes(top_level(operations)):
        raise RuntimeError(
            "a graph with no Spyre op holds a LoopNode: only Spyre lowerings make "
            "loops, and the stock scheduler cannot take one"
        )
    cls = SpyreScheduler if spyre else Scheduler
    with inductor_config.patch("triton.store_cubin", False):
        graph.scheduler = cls(operations)
    return graph.scheduler
