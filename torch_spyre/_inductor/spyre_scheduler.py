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
2. One scheduler node per leaf operation, in emission order.
3. Upstream bookkeeping: zero-dim CPU inputs, ``prune_deps``, donated buffers,
   the name tables, the traced order of collectives.
4. ``compute_dependencies`` (upstream) on the flat list.
5. Order fields on every node (``init_group_node`` reads them when
   ``spyre_fuse_nodes`` builds a bundle).
6. ``compute_last_usage`` (upstream).

Design: ``docs/superpowers/specs/2026-12-31-spyre-scheduler-subclass-design.md``
(local) and ``docs/source/compiler/inductor_frontend.md``.
"""

from __future__ import annotations

import itertools
from typing import Any

import torch
from torch._inductor import comms, ir
from torch._inductor import scheduler as scheduler_module
from torch._inductor.scheduler import BaseScheduling, BaseSchedulerNode, Scheduler
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from .loop_node import top_level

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
)


class SpyreScheduler(Scheduler):
    """Inductor's scheduler with Spyre's build pipeline (see the module docstring).

    Code generation is inherited unchanged.
    """

    def _init(self, nodes: list[ir.Operation]) -> None:
        self._init_codegen_state()
        self.nodes = [self.create_scheduler_node(op) for op in top_level(nodes)]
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
        self.compute_dependencies()
        _set_order_fields(self.nodes)
        self.num_orig_nodes = len(self.nodes)
        self.compute_last_usage()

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


def _set_order_fields(nodes: list) -> None:
    """Give every node the fields ``compute_ancestors`` and
    ``compute_input_distances`` would set, which SpyreScheduler does not call:
    ``init_group_node`` reads them on every member when ``spyre_fuse_nodes``
    builds a ``FusedSchedulerNode``. Nothing else reads them here."""
    for index, node in enumerate(nodes):
        node.min_order = node.max_order = index
        node.min_input_distance = node.max_input_distance = 0
