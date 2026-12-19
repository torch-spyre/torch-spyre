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

"""Work-division tests.

Sibling imports (decode_matmul_sweep, utils_inductor) require tests/inductor on
sys.path, as configured by the OOT runner. For direct runs from the repository
root, include tests/inductor in PYTHONPATH.
"""

import dataclasses
import functools
import itertools
import math
import operator
import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from typing import Any, NamedTuple
from unittest.mock import MagicMock, patch

import pytest
import sympy
import torch
from decode_matmul_sweep import SHAPES as DECODE_SHAPES
from decode_matmul_sweep import SWEEP as DECODE_SWEEP
from sympy import Symbol
from torch._inductor.dependencies import MemoryDep, StarDep, WeakDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    FixedLayout,
    FlexibleLayout,
    InputBuffer,
    Loops,
    MutationLayoutSHOULDREMOVE,
    Pointwise,
    Reduction,
    ReinterpretView,
    Scan,
    StorageBox,
    TensorBox,
)
from torch._inductor.utils import fresh_cache, sympy_index_symbol
from torch._inductor.virtualized import V
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.utils._sympy.functions import FloorDiv, ModularIndexing
from torch.utils._ordered_set import OrderedSet
from utils_inductor import mock_op_split_space
from sog_boxes import box, edge, graph_of

from torch_spyre._C import (
    DataFormats,
    ElementArrangement,
    SpyreTensorLayout,
    get_device_dtype,
)
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor import pass_utils as pass_utils_module
from torch_spyre._inductor import passes
from torch_spyre._inductor.optimizer import hardware as hardware_module
from torch_spyre._inductor import work_division as work_division_module
from torch_spyre._inductor.loop_carries import apply_loop_carries
from torch_spyre._inductor.constants import (
    AVGPOOL2D_OP,
    BATCH_MATMUL_FP8_OP,
    BATCH_MATMUL_OP,
    CONV2D_FWD_OP,
    DEPTHWISE_CONV2D_OP,
    POOL_OPS,
    TOPK_OPS,
)
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.loop_node import LoopMember
from torch_spyre._inductor.loop_node import LoopCarryRecord
from torch_spyre._inductor.pass_utils import copy_op_metadata, device_coordinates
from torch_spyre._inductor.pass_utils import PerCoreView, SchedNodeArg, op_read_writes
from torch_spyre._inductor.optimizer import apply_plan as apply_plan_module
from torch_spyre._inductor.optimizer.builder import Builder
from torch_spyre._inductor.scratchpad import allocator as allocator_module
from torch_spyre._inductor.scratchpad import boundary_clones as boundary_clones_module
from torch_spyre._inductor.scratchpad import coarse_tiling as coarse_tiling_module
from torch_spyre._inductor.scratchpad import lx_relayout
from torch_spyre._inductor.scratchpad.allocator import (
    CoOptimizingAllocator,
    ScratchpadAllocator,
)
from torch_spyre._inductor.scratchpad.graph_editor import GraphEditor
from torch_spyre._inductor.optimizer.solver.firstfit_bestfit_solver import (
    FirstFitLayoutSolver,
)
from torch_spyre._inductor.optimizer.solver.ilp_solver_ortools import CpSatLayoutSolver
from torch_spyre._inductor.optimizer.solver.plan_solver import CoreDivisionLayoutSolver
from torch_spyre._inductor.loop_facts import JOINT_TILING_AND_DIVISION_ATTR
from torch_spyre._inductor.optimizer import rules as rules_module
from torch_spyre._inductor.optimizer.division_frame import (
    ConstraintResult,
    DivisionFrame,
)
from torch_spyre._inductor.optimizer.rules import (
    constraints_for_op,
    overlapping_coordinate_extents,
)
from torch_spyre._inductor.optimizer.flags import Restriction
from torch_spyre._inductor.optimizer.hardware import SPYRE_V1, OpFactory
from torch_spyre._inductor.optimizer.nodes import (
    COMPUTE_KINDS,
    CoarseTileLocal,
    ComputeNode,
    coarse_tile_local_of,
    KeepByIndexNode,
    MatmulNode,
    OpaqueNode,
    PointwiseNode,
    ReductionNode,
    ScanNode,
    TopKNode,
    WindowedReductionNode,
)
from torch_spyre._inductor.optimizer.steps import Restickify
from torch_spyre._inductor.optimizer.tiling import (
    CoreDivisionAndTiling,
    TileAxis,
    TileSpec,
)
from torch_spyre._inductor.scratchpad.utils import (
    is_empty_tiled_layout,
)
from torch_spyre._inductor.work_division import (
    _HBM_BW_GBS,
    TensorDep,
    WorkDivisionContext,
    _cost_model_divide_op,
    _cost_model_matmul_planner,
    _decode_weight_delivery_us,
    _default_split,
    _in_decode_delivery_scope,
    _matmul_hbm_us,
    _matmul_multicast_penalty,
    _matmul_split_cost,
    _pool_batch_first_planner,
    _work_distribution_op,
    adjust_it_space_for_padding,
    adjust_it_space_for_sticks,
    apply_splits,
    defer_work_division,
    deferred_work_division,
    enumerate_work_division_candidates,
    multi_dim_iteration_space_split,
    Axis,
    CoreDivision,
    op_axes,
    op_core_division,
    span_floors,
    work_division_context_for_op,
    work_division_splits_are_legal,
)
from torch_spyre._inductor.op_spec import IndirectAccess
from torch_spyre._inductor.padding import (
    _pad_iteration_space,
    carry_input_padding,
)
from torch_spyre._inductor.loop_node import flat_view
from torch_spyre._inductor.wsr.enumerate_tilings import (
    TilingSpace,
    build_tiling_space,
    enumerate_tile_options,
)


# A solver class for allocator tests that never solve: never built, only asked
# for its capabilities. Answers the joint minimum -- it chooses core divisions
# and nothing else.
class _UnbuiltJointSolver(CoreDivisionLayoutSolver):
    @classmethod
    def decides_lx_relayouts(cls) -> bool:
        return False

    @classmethod
    def generates_divisions(cls) -> bool:
        return False

    @classmethod
    def chooses_tilings(cls) -> bool:
        return False

    @classmethod
    def tilings_from_menu(cls) -> bool:
        return False

    @classmethod
    def ranks_auto_tilings_by_cost(cls) -> bool:
        return False

    def plan_layout_and_core_divisions(self, cost_expr=None):
        raise AssertionError("this solver is never built")


_UNBUILT_SOLVER = _UnbuiltJointSolver


def _isym(name):
    """Symbol with the (integer, positive) assumptions real Inductor loop
    vars carry -- required for sympy's floor-division to simplify a stick
    coordinate down to a bare symbol instead of leaving it as floor(var)."""
    return Symbol(name, integer=True, positive=True)


def _fixed_tiled_layout(shape, dtype=torch.float16, element_arrangement=None):
    """Build the same kind of physical layout used by real Spyre lowering."""
    size = list(shape)
    stride = [int(s) for s in FlexibleLayout.contiguous_strides(size)]
    within_stick_dim = len(size) - 1
    dim_order = [i for i in range(len(size)) if i != within_stick_dim]
    dim_order.append(within_stick_dim)
    device_layout = SpyreTensorLayout(size, stride, dtype, dim_order)
    if element_arrangement is not None:
        device_layout = device_layout.with_element_arrangement(element_arrangement)
    return FixedTiledLayout(torch.device("spyre:0"), dtype, size, stride, device_layout)


def _tensor_dep(name, shape, symbols, element_arrangement=None, dtype=torch.float16):
    """Build a real TensorDep for a contiguous access over ``symbols``."""
    layout = _fixed_tiled_layout(
        shape, dtype=dtype, element_arrangement=element_arrangement
    )
    index = sympy.Integer(0)
    for sym, stride in zip(symbols, layout.stride):
        index += sym * int(stride)
    dep = MemoryDep(name, index, tuple(symbols), tuple(shape))
    return TensorDep(dep=dep, layout=layout)


def _computed_buffer(shape, name="buf0", reduction_type=None, reduction_ranges=()):
    if reduction_type is not None:
        data = MagicMock(spec=Reduction)
        data.reduction_type = reduction_type
        data.reduction_ranges = list(reduction_ranges)
    else:
        data = MagicMock(spec=Pointwise)
    data.ranges = list(shape)
    layout = _fixed_tiled_layout(shape)
    op = ComputedBuffer(name=name, layout=layout, data=data)
    op.operation_name = name
    return op


def _residency_graph(producer, output_names=()):
    """A producer and a full-width pointwise reader for residency gate tests."""
    reader = _computed_buffer(producer.layout.size, name="reader")
    operations = [producer, reader]
    buffers = {op.get_name(): op for op in operations}
    return SimpleNamespace(
        operations=operations,
        get_buffer=buffers.__getitem__,
        get_output_names=lambda: list(output_names),
    )


class TestLoopCarryLxEligibility(unittest.TestCase):
    def setUp(self):
        self.allocator = ScratchpadAllocator(FirstFitLayoutSolver, 2**20)

    def test_shared_residency_facts_are_lazy_and_local_to_one_check(self):
        from torch_spyre._inductor.scratchpad.allocator import _BufferResidencyChecks

        op = _computed_buffer((64, 64), name="buf")
        self.allocator._decides_lx_relayouts = True
        checks = _BufferResidencyChecks(
            allocator=self.allocator,
            graph=_residency_graph(op),
            name="buf",
            uses=[0, 1],
            span=(0, 1),
            op=op,
            mutated_buffers={"buf"},
            graph_output_names={"buf"},
            reinterpret_output_names=set(),
            ncores={"buf": 32},
            ncores_reasons={},
            division_is_fixed=False,
            buf_user_deps={},
            drain_plans=(),
            tileable=False,
            served_reads=1,
        )
        with (
            allocator_module.config.patch(lx_planner_relayout=True, ktir_emitter=False),
            patch.object(
                allocator_module, "clone_at_graph_boundaries", return_value=True
            ) as clone,
            patch.object(
                allocator_module, "prefix_lx_gather_source", return_value=True
            ) as prefix,
            patch.object(
                allocator_module, "buffer_not_read_in_full", return_value=False
            ),
        ):
            clone.assert_not_called()
            prefix.assert_not_called()
            # These consumers can request their facts before the other rules.
            self.assertEqual(
                checks.mutated_output(), "graph output mutated after production"
            )
            self.assertTrue(checks.prefix_gather())
            self.assertIsNone(checks.reinterpret_output())
            self.assertIsNone(checks.partial_read())
            clone.assert_called_once_with()
            prefix.assert_called_once_with(checks.graph, "buf", [0, 1])
            fresh = dataclasses.replace(checks)
            self.assertEqual(
                fresh.mutated_output(), "graph output mutated after production"
            )
            self.assertTrue(fresh.prefix_gather())
            self.assertEqual(clone.call_count, 2)
            self.assertEqual(prefix.call_count, 2)

    def test_solver_relayout_off_offers_no_prefix_gather(self):
        """``lx_solver_relayout=0`` keeps a solver from relayouting at all: a
        prefix-gather source whose division the solver chooses gets no gather
        either, so its consumers' differing views spill to HBM."""
        from torch_spyre._inductor.scratchpad.allocator import _BufferResidencyChecks

        op = _computed_buffer((64, 64), name="buf")
        self.allocator._decides_lx_relayouts = True
        for enabled in (True, False):
            checks = _BufferResidencyChecks(
                allocator=self.allocator,
                graph=_residency_graph(op),
                name="buf",
                uses=[0, 1],
                span=(0, 1),
                op=op,
                mutated_buffers=set(),
                graph_output_names=set(),
                reinterpret_output_names=set(),
                ncores={"buf": 32},
                ncores_reasons={},
                division_is_fixed=False,
                buf_user_deps={},
                drain_plans=(),
                tileable=False,
                served_reads=1,
            )
            with (
                self.subTest(lx_solver_relayout=enabled),
                allocator_module.config.patch(
                    lx_planner_relayout=True,
                    lx_solver_relayout=enabled,
                    ktir_emitter=False,
                ),
                patch.object(
                    allocator_module, "prefix_lx_gather_source", return_value=True
                ),
            ):
                self.assertEqual(checks.prefix_gather(), enabled)

    def test_buffer_residency_adapter_rejection_strings(self):
        from torch_spyre._inductor.scratchpad.residency_rules import (
            BUFFER_RESIDENCY_RULES,
        )

        cases = (
            ("op_allowed", None, "op not allowed"),
            ("sized", None, "unsized (no device layout)"),
            ("advancing", "_is_tiled_advancing", "tiled (advancing)"),
            (
                "extern",
                "_extern_kernel_in_live_range",
                "extern kernel user or live across extern kernel",
            ),
            (
                "multi_output_extern",
                "_multi_output_extern_kernel_in_live_range",
                "live across multi-output extern kernel",
            ),
            (
                "collective",
                "_collective_accesses_buffer",
                "read by a collective",
            ),
            (
                "indirect",
                "_is_index_or_indirectly_accessed",
                "index tensor or indirectly accessed",
            ),
            ("reinterpret_output", None, "graph output is a ReinterpretView"),
            ("partial_read", "buffer_not_read_in_full", "partial/offset read"),
            ("core_division", None, "core div mismatch: reader"),
            ("untiled", None, "graph output (no clone)"),
            ("untiled", None, "no consumer reads it from LX"),
            ("back_gap", "_would_produce_lx_back_gap", "lx back gap"),
        )
        for rule, predicate, expected in cases:
            with self.subTest(rule=rule, expected=expected), ExitStack() as stack:
                if rule not in ("core_division", "untiled"):
                    metadata = next(r for r in BUFFER_RESIDENCY_RULES if r.name == rule)
                    self.assertEqual(expected, metadata.reason)
                op = _computed_buffer((64, 64), name="buf")
                common = {
                    "graph": _residency_graph(op),
                    "name": "buf",
                    "uses": [0, 1],
                    "served_reads": 1,
                    "span": (0, 1),
                    "op": op,
                    "mutated_buffers": set(),
                    "graph_output_names": set(),
                    "reinterpret_output_names": set(),
                    "ncores": {"buf": 32},
                    "ncores_reasons": {},
                    "division_is_fixed": True,
                    "buf_user_deps": {},
                }
                stack.enter_context(
                    allocator_module.config.patch(
                        lx_planner_relayout=False,
                        enable_lx_context_switching=rule
                        in ("multi_output_extern", "collective"),
                    )
                )
                for name in (
                    "is_empty_tiled_layout",
                    "_is_tiled_advancing",
                    "_is_read_advancing_anywhere",
                    "_extern_kernel_in_live_range",
                    "_multi_output_extern_kernel_in_live_range",
                    "_collective_accesses_buffer",
                    "buffer_not_read_in_full",
                    "_would_produce_lx_back_gap",
                ):
                    stack.enter_context(
                        patch.object(allocator_module, name, return_value=False)
                    )
                for name, value in (
                    ("_op_output_good_for_lx_reuse", True),
                    ("_is_index_or_indirectly_accessed", False),
                    ("_restickify_barrier", None),
                ):
                    stack.enter_context(
                        patch.object(self.allocator, name, return_value=value)
                    )
                stack.enter_context(
                    patch.object(
                        allocator_module, "clone_at_graph_boundaries", return_value=True
                    )
                )
                self.assertIsNone(self.allocator._buffer_residency_reason(**common))
                late = stack.enter_context(
                    patch.object(
                        allocator_module,
                        "_would_produce_lx_back_gap",
                        return_value=True,
                    )
                )
                if rule == "op_allowed":
                    stack.enter_context(
                        patch.object(
                            self.allocator,
                            "_op_output_good_for_lx_reuse",
                            return_value=False,
                        )
                    )
                elif rule == "core_division":
                    common["ncores"]["buf"] = -1
                    common["ncores_reasons"]["buf"] = "reader"
                elif rule == "untiled":
                    if expected == "graph output (no clone)":
                        common["graph_output_names"].add("buf")
                        stack.enter_context(
                            patch.object(
                                allocator_module,
                                "clone_at_graph_boundaries",
                                return_value=False,
                            )
                        )
                    else:
                        common["uses"] = [0]
                        common["served_reads"] = 0
                elif rule == "sized":
                    op.layout = FixedLayout(
                        torch.device("cpu"), torch.float16, [64, 64]
                    )
                elif rule == "reinterpret_output":
                    common["graph_output_names"].add("buf")
                    common["reinterpret_output_names"].add("buf")
                elif predicate != "_would_produce_lx_back_gap":
                    owner = (
                        self.allocator
                        if predicate == "_is_index_or_indirectly_accessed"
                        else allocator_module
                    )
                    stack.enter_context(
                        patch.object(owner, predicate, return_value=True)
                    )
                self.assertEqual(
                    self.allocator._buffer_residency_reason(**common), expected
                )
                if rule != "back_gap":
                    late.assert_not_called()

    def test_a_collective_input_stays_in_hbm_under_lx_context_switching(self):
        """torch-spyre#6563: the wrapper calls the collective on its operand's HBM
        storage, so an LX plan for that operand leaves the name unallocated."""
        from torch_spyre._inductor.ir import AllReduceKernel, WaitKernel

        op = _computed_buffer((64, 64), name="buf")
        graph = _residency_graph(op)
        common = {
            "graph": graph,
            "name": "buf",
            "uses": [0, 1],
            "served_reads": 1,
            "op": op,
            "span": (0, 1),
            "mutated_buffers": set(),
            "graph_output_names": set(),
            "reinterpret_output_names": set(),
            "ncores": {"buf": 32},
            "ncores_reasons": {},
            "division_is_fixed": False,
            "buf_user_deps": {},
        }
        for cls in (AllReduceKernel, WaitKernel):
            with self.subTest(reader=cls.__name__):
                graph.operations[1] = MagicMock(spec=cls)
                self.assertTrue(
                    boundary_clones_module._collective_accesses_buffer(graph, [0, 1])
                )
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(
                    allocator_module, "clone_at_graph_boundaries", return_value=True
                )
            )
            for name in (
                "_is_tiled_advancing",
                "_is_read_advancing_anywhere",
                "buffer_not_read_in_full",
                "_would_produce_lx_back_gap",
            ):
                stack.enter_context(
                    patch.object(allocator_module, name, return_value=False)
                )
            for name, value in (
                ("_op_output_good_for_lx_reuse", True),
                ("_is_index_or_indirectly_accessed", False),
                ("_restickify_barrier", None),
            ):
                stack.enter_context(
                    patch.object(self.allocator, name, return_value=value)
                )
            reason = self.allocator._buffer_residency_reason
            with allocator_module.config.patch(enable_lx_context_switching=True):
                self.assertEqual(reason(**common), "read by a collective")
                # A validated drain plan repoints the collective at an HBM copy.
                self.assertIsNone(reason(**common, drain_plans={"buf"}))
            with allocator_module.config.patch(enable_lx_context_switching=False):
                # The extern guard covers it when the flag is off.
                self.assertEqual(
                    reason(**common),
                    "extern kernel user or live across extern kernel",
                )

    @staticmethod
    def _tagged_carry(name="carry"):
        op = _computed_buffer((64, 64), name=name)
        op._loop_carry_record = LoopCarryRecord(
            storage_name=name,
            update_name="carry_update",
        )
        return op

    def test_loop_carry_bypasses_output_profitability_denylist(self):
        op = self._tagged_carry()
        with patch.object(self.allocator, "_get_op_name", return_value="convolution"):
            self.assertTrue(self.allocator._op_output_good_for_lx_reuse(op))

            op._loop_carry_record = LoopCarryRecord(
                storage_name="some_other_buffer",
                update_name="carry_update",
            )
            self.assertFalse(self.allocator._op_output_good_for_lx_reuse(op))

    def test_only_joint_solver_accepts_tagged_loop_carry_mutation_target(self):
        ordinary = _computed_buffer((64, 64), name="carry")
        graph = _residency_graph(ordinary)
        common = {
            "graph": graph,
            "name": "carry",
            "uses": [0, 1],
            "served_reads": 1,
            "span": (0, 1),
            "mutated_buffers": {"carry"},
            "graph_output_names": set(),
            "reinterpret_output_names": set(),
            "ncores": {},
            "ncores_reasons": {},
            "division_is_fixed": False,
            "buf_user_deps": {},
        }
        self.assertEqual(
            self.allocator._buffer_residency_reason(op=ordinary, **common),
            "mutation target",
        )

        carry = self._tagged_carry()
        common["graph"] = _residency_graph(carry)
        with (
            patch.object(allocator_module, "_is_tiled_advancing", return_value=False),
            patch.object(
                allocator_module, "_is_read_advancing_anywhere", return_value=False
            ),
            patch.object(
                allocator_module,
                "_multi_output_extern_kernel_in_live_range",
                return_value=False,
            ),
            patch.object(
                allocator_module, "buffer_not_read_in_full", return_value=False
            ),
            patch.object(
                allocator_module, "_would_produce_lx_back_gap", return_value=False
            ),
            patch.object(self.allocator, "_restickify_barrier", return_value=None),
            patch.object(
                self.allocator, "_is_index_or_indirectly_accessed", return_value=False
            ),
        ):
            self.assertIsNone(
                self.allocator._buffer_residency_reason(op=carry, **common)
            )
            common["division_is_fixed"] = True
            self.assertEqual(
                self.allocator._buffer_residency_reason(op=carry, **common),
                "mutation target",
            )

    def test_mutated_graph_output_clears_only_with_validated_drain_plan(self):
        """The graph-output-mutation refusal is lifted only by a validated plan.

        This is the exact guard that pins a returned ``for_each_tile``
        accumulator to HBM today (refusal reason "graph output mutated
        after production").  A ``drain_plans`` entry clears it; the plan is
        never produced on the fixed-division (placement) path, and the
        pre-existing mutation-target refusal above it is untouched.
        """
        carry = self._tagged_carry()
        graph = _residency_graph(carry, output_names=("carry",))
        common = {
            "graph": graph,
            "name": "carry",
            "uses": [0, 1],
            "served_reads": 1,
            "span": (0, 1),
            "mutated_buffers": {"carry"},
            "graph_output_names": {"carry"},
            "reinterpret_output_names": set(),
            "ncores": {},
            "ncores_reasons": {},
            "division_is_fixed": False,
            "buf_user_deps": {},
        }
        with (
            patch.object(allocator_module, "_is_tiled_advancing", return_value=False),
            patch.object(
                allocator_module, "_is_read_advancing_anywhere", return_value=False
            ),
            patch.object(
                allocator_module,
                "_multi_output_extern_kernel_in_live_range",
                return_value=False,
            ),
            patch.object(
                allocator_module, "buffer_not_read_in_full", return_value=False
            ),
            patch.object(
                allocator_module, "_would_produce_lx_back_gap", return_value=False
            ),
            patch.object(self.allocator, "_restickify_barrier", return_value=None),
            patch.object(
                self.allocator, "_is_index_or_indirectly_accessed", return_value=False
            ),
        ):
            # No plan: today's refusal stands.
            self.assertEqual(
                self.allocator._buffer_residency_reason(op=carry, **common),
                "graph output mutated after production",
            )
            # A validated plan clears exactly this branch.
            self.assertIsNone(
                self.allocator._buffer_residency_reason(
                    op=carry, drain_plans={"carry"}, **common
                )
            )
            # The placement path never receives plans, but even if one leaked,
            # the earlier mutation-target refusal still fires first.
            common["division_is_fixed"] = True
            self.assertEqual(
                self.allocator._buffer_residency_reason(
                    op=carry, drain_plans={"carry"}, **common
                ),
                "mutation target",
            )


class TestRestickifyBarrierDeferredOnJointPath(unittest.TestCase):
    """Issue #4655: the restickify barrier tests one committed division

    (``op.iteration_space_ownership``) that reflects whatever a prior pass
    happened to leave on the op, not any division the joint solver could
    actually pick. On the joint path (``division_is_fixed=False``) that
    committed division may disagree with a perfectly compatible candidate the
    solver's own ``division_pairs``/``constrain_residency`` gate would
    later select, permanently barring a buffer the solver would otherwise
    place. The fixed-division (placement) path has no such downstream gate,
    so it must still apply the barrier up front.
    """

    def setUp(self):
        self.allocator = CoOptimizingAllocator(_UNBUILT_SOLVER, 2**20)
        self.op = _computed_buffer((64, 64), name="buf")
        self.common = {
            "graph": _residency_graph(self.op),
            "name": "buf",
            "uses": [0, 1],
            "served_reads": 1,
            "span": (0, 1),
            "op": self.op,
            "mutated_buffers": set(),
            "graph_output_names": set(),
            "reinterpret_output_names": set(),
            "ncores": {},
            "ncores_reasons": {},
            "buf_user_deps": {},
        }

    def test_joint_path_does_not_consult_the_barrier(self):
        with (
            patch.object(
                self.allocator, "_op_output_good_for_lx_reuse", return_value=True
            ),
            patch.object(allocator_module, "is_empty_tiled_layout", return_value=False),
            patch.object(allocator_module, "_is_tiled_advancing", return_value=False),
            patch.object(
                allocator_module, "_is_read_advancing_anywhere", return_value=False
            ),
            patch.object(
                allocator_module,
                "_multi_output_extern_kernel_in_live_range",
                return_value=False,
            ),
            patch.object(
                self.allocator, "_is_index_or_indirectly_accessed", return_value=False
            ),
            patch.object(
                allocator_module, "buffer_not_read_in_full", return_value=False
            ),
            patch.object(
                allocator_module, "_would_produce_lx_back_gap", return_value=False
            ),
            patch.object(
                self.allocator,
                "_restickify_barrier",
                return_value="read by restickify (local-read proof failed)",
            ) as barrier,
        ):
            self.assertIsNone(
                self.allocator._buffer_residency_reason(
                    division_is_fixed=False, **self.common
                )
            )
            barrier.assert_not_called()

            self.assertEqual(
                self.allocator._buffer_residency_reason(
                    division_is_fixed=True, **self.common
                ),
                "read by restickify (local-read proof failed)",
            )
            barrier.assert_called_once()


class TestEmptyLxEligibility(unittest.TestCase):
    def test_empty_tensors_are_rejected_before_lx_sizing(self):
        """A valid empty tensor clears no eligibility path.

        Native stickification preserves zero outer extents. A zero physical
        extent on a logically nonempty tensor (a one-stick FP16 tensor
        quantized to FP8 rescales to zero FP8 sticks) is not an empty tensor.
        """

        empty = _fixed_tiled_layout((0, 64))
        nonempty = _fixed_tiled_layout((64, 64))
        zero_extent = _fixed_tiled_layout((64, 64))
        _ds = [1, 0, 64]
        zero_extent.device_layout = SpyreTensorLayout(
            _ds,
            [64, 64, 1],
            DataFormats.SEN169_FP16,
            {(i,): _ds[i] for i in range(len(_ds))},
            ElementArrangement.STANDARD,
        )
        self.assertEqual(
            [
                is_empty_tiled_layout(layout)
                for layout in (empty, nonempty, zero_extent)
            ],
            [True, False, False],
        )

        graph = SimpleNamespace(
            try_get_buffer=lambda _name: SimpleNamespace(layout=empty)
        )
        allocator = ScratchpadAllocator(FirstFitLayoutSolver, 2**20)
        with patch.object(
            allocator_module, "clone_at_graph_boundaries", return_value=True
        ):
            reason = allocator._input_residency_reason(
                graph,
                "value",
                [0, 1],
                served_reads=1,
                partial_lx_reads=frozenset(),
                span=(0, 1),
                mutated_buffers=set(),
                division_is_fixed=False,
            )
        self.assertEqual(reason, "empty tensor")
        with patch.object(allocator, "_op_output_good_for_lx_reuse", return_value=True):
            reason = allocator._buffer_residency_reason(
                graph,
                "value",
                [0, 1],
                SimpleNamespace(layout=empty),
                span=(0, 1),
                mutated_buffers=set(),
                graph_output_names=set(),
                reinterpret_output_names=set(),
                ncores={},
                ncores_reasons={},
                division_is_fixed=False,
                buf_user_deps={},
                served_reads=1,
            )
        self.assertEqual(reason, "empty tensor")


class TestMutatedInputLxEligibility(unittest.TestCase):
    def test_input_written_in_place_is_not_cloned(self):
        """Both planners refuse to clone a graph input the graph writes in place."""
        allocator = ScratchpadAllocator(FirstFitLayoutSolver, 2**20)
        nonempty = SimpleNamespace(
            try_get_buffer=lambda _name: SimpleNamespace(
                layout=_fixed_tiled_layout((64, 64))
            )
        )
        empty = SimpleNamespace(
            try_get_buffer=lambda _name: SimpleNamespace(
                layout=_fixed_tiled_layout((0, 64))
            )
        )
        with patch.object(
            allocator_module, "clone_at_graph_boundaries", return_value=True
        ):
            for division_is_fixed in (False, True):
                with self.subTest(division_is_fixed=division_is_fixed):
                    self.assertEqual(
                        allocator._input_residency_reason(
                            nonempty,
                            "value",
                            [0, 1],
                            served_reads=1,
                            partial_lx_reads=frozenset(),
                            span=(0, 1),
                            mutated_buffers={"value"},
                            division_is_fixed=division_is_fixed,
                        ),
                        "mutation target",
                    )
            # Writing a different buffer does not refuse this input.
            self.assertEqual(
                allocator._input_residency_reason(
                    empty,
                    "value",
                    [0, 1],
                    served_reads=1,
                    partial_lx_reads=frozenset(),
                    span=(0, 1),
                    mutated_buffers={"other"},
                    division_is_fixed=False,
                ),
                "empty tensor",
            )


class TestServedReadsGate(unittest.TestCase):
    """The count gate reads the reads residency serves, not the flat uses: one
    flat use inside a loop can be served on every trip (issue #6905)."""

    _GATE = "no consumer reads it from LX"

    def test_an_input_read_every_trip_passes_the_count_gate(self):
        allocator = ScratchpadAllocator(FirstFitLayoutSolver, 2**20)
        graph = SimpleNamespace(
            try_get_buffer=lambda _name: SimpleNamespace(
                layout=_fixed_tiled_layout((64, 64))
            )
        )

        def reason(served_reads):
            return allocator._input_residency_reason(
                graph,
                "value",
                [0],  # one flat use: the reader inside the loop
                served_reads=served_reads,
                partial_lx_reads=frozenset(),
                span=(0, 1),
                mutated_buffers=set(),
                division_is_fixed=False,
            )

        # The check after the count gate answers, so the count gate passed.
        with (
            patch.object(
                allocator_module, "clone_at_graph_boundaries", return_value=True
            ),
            patch.object(
                allocator, "_is_index_or_indirectly_accessed", return_value=True
            ),
        ):
            self.assertEqual(reason(3), "index tensor or indirectly accessed")
            self.assertEqual(reason(0), self._GATE)

    def test_a_partial_lx_read_refuses_only_what_the_served_count_admits(self):
        """``partial_lx_reads`` (the judge's rule, until #7370) refuses an input
        only when the served count admits it and the flat count would not, so
        every input the flat count already admitted is judged as on main."""
        allocator = ScratchpadAllocator(FirstFitLayoutSolver, 2**20)
        graph = SimpleNamespace(
            try_get_buffer=lambda _name: SimpleNamespace(
                layout=_fixed_tiled_layout((64, 64))
            )
        )

        def reason(uses, served_reads):
            return allocator._input_residency_reason(
                graph,
                "value",
                uses,
                served_reads=served_reads,
                partial_lx_reads={"value"},
                span=(0, 1),
                mutated_buffers=set(),
                division_is_fixed=False,
            )

        # The check after the partial-read check answers, so it passed.
        after = "read after in-place mutation"
        with (
            patch.object(
                allocator_module, "clone_at_graph_boundaries", return_value=True
            ),
            patch.object(
                allocator, "_is_index_or_indirectly_accessed", return_value=False
            ),
            patch.object(
                allocator_module, "_extern_kernel_in_live_range", return_value=False
            ),
            patch.object(
                allocator_module.GraphEditor,
                "all_uses_are_rewritable",
                return_value=True,
            ),
            patch.object(
                allocator_module, "buffer_not_read_in_full", return_value=False
            ),
            patch.object(allocator_module, "_read_after_mutation", return_value=True),
        ):
            # One flat use, read on 4 trips: admitted by the served count only.
            self.assertEqual(reason([0], 3), "partial/offset read")
            # Two flat uses: the flat count already admits it.
            self.assertEqual(reason([0, 1], 1), after)
            self.assertEqual(reason([0, 1], 5), after)

    def test_an_intermediate_read_every_trip_passes_the_untiled_bar(self):
        allocator = ScratchpadAllocator(FirstFitLayoutSolver, 2**20)
        bar = allocator._untiled_residency_bar
        self.assertIsNone(bar("buf", served_reads=3, graph_output_names=set()))
        self.assertEqual(
            bar("buf", served_reads=0, graph_output_names=set()), self._GATE
        )


@dataclasses.dataclass(kw_only=True)
class _OpFrame(DivisionFrame):
    """A frame with the op it judges, which the tests pass around together."""

    op: Any


def _constraints(ctx):
    """Every rule of ``ctx.op``'s class in ``ctx``, merged."""
    return constraints_for_op(ctx.op, ctx)


def _make_context(
    op,
    output_td,
    input_tds=(),
    it_space=None,
    it_space_adjusted=None,
    stick_vars=None,
    reduction_vars=(),
    committed_splits=None,
):
    it_space = it_space or {}
    return _OpFrame(
        op=op,
        it_space=it_space,
        it_space_adjusted=it_space_adjusted
        if it_space_adjusted is not None
        else it_space,
        output_td=output_td,
        input_tds=list(input_tds),
        stick_vars=stick_vars or {},
        reduction_vars=list(reduction_vars),
        committed_splits=committed_splits or {},
    )


class TestPlainReductionKSplitDomains(unittest.TestCase):
    def test_single_axis_reductions_are_not_pinned(self):
        """All single-axis plain reductions are unconstrained regardless of type."""
        m, k = _isym("m"), _isym("k")
        output = _tensor_dep("plain_reduce", (128,), (m,))
        for kind in ("sum", "max", "min", "mean", "prod", "exx2"):
            with self.subTest(kind=kind):
                op = _computed_buffer((128,), name="plain_reduce", reduction_type=kind)
                result = _constraints(_make_context(op, output, reduction_vars=(k,)))
                self.assertNotIn(k, result.allowed_splits)

    def test_structured_reductions_keep_their_own_combine_rules(self):
        m, k = _isym("m"), _isym("k")
        output = _tensor_dep("structured_reduce", (128,), (m,))
        for kind in (BATCH_MATMUL_OP, "topkvalue", "topkindex", CONV2D_FWD_OP):
            with self.subTest(kind=kind):
                op = _computed_buffer(
                    (128,), name="structured_reduce", reduction_type=kind
                )
                self.assertNotIsInstance(rules_module.node_for_op(op), ReductionNode)
                result = _rule_result(
                    Restriction.MULTI_AXIS_REDUCTION_UNSPLIT,
                    _make_context(op, output, reduction_vars=(k, _isym("r"))),
                )
                self.assertEqual(result.allowed_splits, {})

    def test_multi_axis_plain_reductions_always_pinned(self):
        """With 2+ reduction vars, all plain reductions are pinned regardless of type."""
        m, k, r = (_isym(name) for name in ("m", "k", "r"))
        output = _tensor_dep("plain_reduce", (128,), (m,))
        for kind in ("sum", "max", "min", "mean", "prod", "exx2"):
            with self.subTest(kind=kind):
                op = _computed_buffer((128,), name="plain_reduce", reduction_type=kind)
                context = _make_context(op, output, reduction_vars=(k, r))
                result = _constraints(context)
                self.assertEqual(
                    result.allowed_splits,
                    {k: frozenset({1}), r: frozenset({1})},
                )
                # A committed span split must be rejected, not used to
                # silently re-enable an unsafe partial reduction.
                context.committed_splits = {k: 2}
                with self.assertRaisesRegex(Unsupported, "memory-span"):
                    _constraints(context)

    def test_ring_reduction_splits_only_its_shard_dim(self):
        m, k, r = (_isym(name) for name in ("m", "k", "r"))
        op = _computed_buffer((128,), name="ring_reduce", reduction_type="sum")
        op.shard_ring_reduction = True
        op.shard_pinned_splits = {k: 4}
        result = _rule_result(
            Restriction.MULTI_AXIS_REDUCTION_UNSPLIT,
            _make_context(
                op, _tensor_dep("ring_reduce", (128,), (m,)), reduction_vars=(k, r)
            ),
        )
        self.assertEqual(result.allowed_splits, {r: frozenset({1})})


class TestAlignedOwnershipSplitDomains(unittest.TestCase):
    def _context(self, source_shape, source_index):
        rows, cols = _isym("d0"), _isym("d1")
        op = _computed_buffer((6, 128), name="repeat")
        output_td = _tensor_dep("repeat", (6, 128), (rows, cols))
        source = TensorDep(
            dep=MemoryDep("x", source_index(rows, cols), (rows, cols), (6, 128)),
            layout=_fixed_tiled_layout(source_shape),
        )
        ctx = _make_context(
            op,
            output_td,
            [source],
            it_space={rows: 6, cols: 128},
            it_space_adjusted={rows: 6, cols: 2},
            stick_vars={cols: 64},
        )
        return ctx, rows

    def test_repeat_rows_split_only_into_whole_blocks(self):
        # x.repeat(3, 2) over x of shape (2, 64): a 2-way row split would give
        # core 0 output rows {0, 2, 4} after alignment.
        ctx, rows = self._context(
            (2, 64),
            lambda d0, d1: 64 * ModularIndexing(d0, 1, 2) + ModularIndexing(d1, 1, 64),
        )
        result = _rule_result(Restriction.ALIGNED_OWNERSHIP, ctx)
        self.assertEqual(result.allowed_splits[rows], frozenset({1, 3, 6}))
        self.assertFalse(result.blocked)

    def test_every_kernel_and_a_pinned_restickify_carry_the_rule(self):
        """The old function judged every op the pass divides."""
        flag = Restriction.ALIGNED_OWNERSHIP
        for kind in (ComputeNode, *COMPUTE_KINDS, Restickify):
            self.assertIn(flag, kind.RESTRICTIONS)
        self.assertNotIn(flag, OpaqueNode.RESTRICTIONS)

    def test_affine_read_leaves_rows_unconstrained(self):
        ctx, rows = self._context((6, 128), lambda d0, d1: 128 * d0 + d1)
        result = _rule_result(Restriction.ALIGNED_OWNERSHIP, ctx)
        self.assertNotIn(rows, result.allowed_splits)

    def test_reduced_loop_splits_one_aligned_segment_at_most(self):
        # x.reshape(16, 128).sum(0) over x of shape (4, 4, 128): the reduced
        # loop reads x at r // 4 and Mod(r, 4), so alignment cuts it into two
        # segments of extent 4, each a reduction dim of the kernel. The backend
        # splits one reduction dim at most (issue #6938).
        r, cols = _isym("r"), _isym("d0")
        source = TensorDep(
            dep=MemoryDep("x", 128 * r + cols, (r, cols), (16, 128)),
            layout=_fixed_tiled_layout((4, 4, 128)),
        )
        ctx = _make_context(
            _computed_buffer((128,), name="sum", reduction_type="sum"),
            _tensor_dep("sum", (128,), (cols,)),
            [source],
            it_space={cols: 128, r: 16},
            it_space_adjusted={cols: 2, r: 16},
            stick_vars={cols: 64},
            reduction_vars=[r],
        )
        self.assertEqual(
            _rule_result(Restriction.ALIGNED_OWNERSHIP, ctx).allowed_splits[r],
            frozenset({1, 2, 4}),
        )
        # A loop the output ranges over is no reduction dim: every split that
        # keeps whole blocks stays legal.
        ctx.op = _computed_buffer((16, 128), name="pointwise")
        ctx.output_td = _tensor_dep("pointwise", (16, 128), (r, cols))
        ctx.reduction_vars = []
        self.assertEqual(
            _rule_result(Restriction.ALIGNED_OWNERSHIP, ctx).allowed_splits[r],
            frozenset({1, 2, 4, 8, 16}),
        )


class TestOverlappingWindowSplitDomains(unittest.TestCase):
    """Issue #5347: an unfold-style read sweeps overlapping rows of one device dim."""

    def test_unfold_window_is_capped_at_its_device_dim(self):
        # x.unfold(d, 4, 2): row 2*w + k, k's device dim holds 2 of its 4 values.
        w, k = _isym("w"), _isym("k")
        self.assertEqual(
            overlapping_coordinate_extents(2 * w + k, {w: 7, k: 4}), {k: (2, w)}
        )

    def test_slice_offset_does_not_hide_overlap(self):
        w, k = _isym("w"), _isym("k")
        self.assertEqual(
            overlapping_coordinate_extents(1 + 2 * w + k, {w: 7, k: 4}),
            {k: (2, w)},
        )

    def test_equal_steps_cap_the_shorter_window_axis(self):
        # x.unfold(0, 3, 1): row w + k; normalize_coordinates orders k (range 3)
        # inside w (range 8) and gives it a size-1 device dim.
        w, k = _isym("w"), _isym("k")
        self.assertEqual(
            overlapping_coordinate_extents(w + k, {w: 8, k: 3}), {k: (1, w)}
        )

    def test_non_overlapping_terms_are_free(self):
        w, k = _isym("w"), _isym("k")
        # unfold(size=2, step=2): windows tile the dim exactly.
        self.assertEqual(overlapping_coordinate_extents(2 * w + k, {w: 8, k: 2}), {})
        # A size-1 window variable cannot overlap.
        self.assertEqual(overlapping_coordinate_extents(2 * w + k, {w: 8, k: 1}), {})
        self.assertEqual(overlapping_coordinate_extents(w, {w: 8}), {})

    def test_only_the_overlapping_term_is_capped(self):
        a, b, c = _isym("a"), _isym("b"), _isym("c")
        self.assertEqual(
            overlapping_coordinate_extents(6 * a + 2 * b + c, {a: 2, b: 3, c: 4}),
            {c: (2, b)},
        )

    def test_unanalysable_coordinates_are_skipped(self):
        w, k = _isym("w"), _isym("k")
        self.assertEqual(
            overlapping_coordinate_extents(sympy.floor(w / 2) + k, {w: 8, k: 4}), {}
        )
        # Strides that do not nest (3 is not a multiple of 2).
        self.assertEqual(
            overlapping_coordinate_extents(3 * w + 2 * k, {w: 4, k: 4}), {}
        )

    def _unfold_sum_context(self):
        # sum(x.unfold(1, 4, 2), dim=0) over x of shape (8, 16, 6): the read
        # index 12*w + j + 6*k + 96*b puts 2*w + k on x's row dim.
        w, j, k, b = (_isym(n) for n in ("w", "j", "k", "b"))
        op = _computed_buffer((7, 6, 4), name="buf0", reduction_type="sum")
        output_td = _tensor_dep("buf0", (7, 6, 4), (w, j, k))
        source = TensorDep(
            dep=MemoryDep("x", 12 * w + j + 6 * k + 96 * b, (w, j, k, b), (7, 6, 4, 8)),
            layout=_fixed_tiled_layout((8, 16, 6)),
        )
        ctx = _make_context(
            op,
            output_td,
            [source],
            it_space={w: 7, j: 6, k: 4, b: 8},
            reduction_vars=[b],
        )
        return ctx, k

    def test_unfold_read_domains(self):
        ctx, k = self._unfold_sum_context()
        result = _rule_result(Restriction.OVERLAPPING_WINDOW, ctx)
        self.assertEqual(result.allowed_splits, {k: frozenset({2, 4})})
        self.assertFalse(result.blocked)

    def test_sliced_unfold_read_domains(self):
        ctx, k = self._unfold_sum_context()
        ctx.input_tds[0].device_coords = [
            coord + 1 if k in coord.free_symbols else coord
            for coord in ctx.input_tds[0].device_coords
        ]
        self.assertEqual(
            _rule_result(Restriction.OVERLAPPING_WINDOW, ctx).allowed_splits[k],
            frozenset({2, 4}),
        )

    def test_structured_reduction_still_constrains_ordinary_coordinates(self):
        ctx, k = self._unfold_sum_context()
        ctx.op.data.reduction_type = next(iter(TOPK_OPS))
        self.assertEqual(
            _rule_result(Restriction.OVERLAPPING_WINDOW, ctx).allowed_splits[k],
            frozenset({2, 4}),
        )

    def test_pool_and_conv_windows_carry_no_overlap_rule(self):
        """SuperDSC reads their windows through its own fields."""
        ctx, _ = self._unfold_sum_context()
        for reduction_type in (*POOL_OPS, CONV2D_FWD_OP, DEPTHWISE_CONV2D_OP):
            ctx.op.data.reduction_type = reduction_type
            self.assertIsInstance(
                rules_module.node_for_op(ctx.op), WindowedReductionNode
            )
            self.assertEqual(
                _rule_result(Restriction.OVERLAPPING_WINDOW, ctx), ConstraintResult()
            )
        self.assertIn(Restriction.OVERLAPPING_WINDOW, Restickify.RESTRICTIONS)

    def test_symbolic_inner_window_is_rejected(self):
        ctx, k = self._unfold_sum_context()
        ctx.it_space[k] = sympy.Symbol("window_size", integer=True, positive=True)
        with self.assertRaisesRegex(Unsupported, "symbolic overlapping read"):
            _rule_result(Restriction.OVERLAPPING_WINDOW, ctx)

    def test_symbolic_outer_window_keeps_concrete_inner_constraint(self):
        ctx, k = self._unfold_sum_context()
        w = next(v for v in ctx.it_space if str(v) == "w")
        ctx.it_space[w] = sympy.Symbol("num_windows", integer=True, positive=True)
        self.assertEqual(
            _rule_result(Restriction.OVERLAPPING_WINDOW, ctx).allowed_splits[k],
            frozenset({2, 4}),
        )

    def test_collected_with_the_other_constraints(self):
        ctx, k = self._unfold_sum_context()
        result = _constraints(ctx)
        self.assertEqual(result.allowed_splits[k], frozenset({2, 4}))

    def test_reduced_window_pins_the_outer_window_index(self):
        # sum(x.unfold(1, 4, 2), dim=-1): k is reduced, so rather than being
        # split it may stay whole on a core that sees a single window w.
        b, w, j, k = (_isym(n) for n in ("b", "w", "j", "k"))
        op = _computed_buffer((8, 7, 6), name="buf0", reduction_type="sum")
        output_td = _tensor_dep("buf0", (8, 7, 6), (b, w, j))
        source = TensorDep(
            dep=MemoryDep("x", 96 * b + 12 * w + j + 6 * k, (b, w, j, k), (8, 7, 6, 4)),
            layout=_fixed_tiled_layout((8, 16, 6)),
        )
        ctx = _make_context(
            op,
            output_td,
            [source],
            it_space={b: 8, w: 7, j: 6, k: 4},
            reduction_vars=[k],
        )
        domains = _rule_result(Restriction.OVERLAPPING_WINDOW, ctx).allowed_splits
        self.assertEqual(domains[k], frozenset({1, 2, 4}))
        self.assertEqual(domains[w], frozenset({7}))
        # The physical layout places b after the row axis in device_coords,
        # but its stride is larger (96 versus 6), so it must be pinned.
        self.assertEqual(domains[b], frozenset({8}))
        self.assertNotIn(j, domains)

        # The same larger-stride role may be folded into the row coordinate.
        source.device_coords = [16 * b + 2 * w + k, sympy.S.Zero, sympy.S.Zero, j]
        folded_domains = _rule_result(
            Restriction.OVERLAPPING_WINDOW, ctx
        ).allowed_splits
        self.assertEqual(folded_domains[b], frozenset({8}))

    def test_reduced_equal_stride_window_does_not_pin_reduction_var(self):
        # x.unfold(0, 3, 1): w + k has equal coefficients, but k's shorter
        # range puts it inside w. Pin w without pinning k itself.
        w, j, k = (_isym(n) for n in ("w", "j", "k"))
        op = _computed_buffer((8, 6), name="buf0", reduction_type="sum")
        output_td = _tensor_dep("buf0", (8, 6), (w, j))
        source = TensorDep(
            dep=MemoryDep("x", 6 * (w + k) + j, (w, j, k), (8, 6, 3)),
            layout=_fixed_tiled_layout((10, 6)),
        )
        ctx = _make_context(
            op,
            output_td,
            [source],
            it_space={w: 8, j: 6, k: 3},
            reduction_vars=[k],
        )
        domains = _rule_result(Restriction.OVERLAPPING_WINDOW, ctx).allowed_splits
        self.assertEqual(domains[k], frozenset({1, 3}))
        self.assertEqual(domains[w], frozenset({8}))
        # Single-axis K-splits are now supported for plain reductions, so
        # both the whole-window and split-K choices remain legal.
        collected = _constraints(ctx).allowed_splits
        self.assertEqual(collected[k], frozenset({1, 3}))
        self.assertEqual(collected[w], frozenset({8}))

    def test_contiguous_read_is_unconstrained(self):
        rows, cols = _isym("d0"), _isym("d1")
        op = _computed_buffer((6, 128))
        output_td = _tensor_dep("buf0", (6, 128), (rows, cols))
        source = _tensor_dep("x", (6, 128), (rows, cols))
        ctx = _make_context(op, output_td, [source], it_space={rows: 6, cols: 128})
        self.assertEqual(
            _rule_result(Restriction.OVERLAPPING_WINDOW, ctx), ConstraintResult()
        )


class TestDirectReadSourceStickSplitDomains(unittest.TestCase):
    def test_only_whole_stick_partitions_are_legal(self):
        head, feature, key = (_isym(name) for name in ("head", "feature", "key"))
        op = _computed_buffer((2, 128, 64), name="direct_read_candidate")
        op.loop_member = LoopMember(
            loop_group_id=(0,),
            loop_count=[sympy.Integer(3)],
            loop_tiled_dims=[[]],
        )
        output_td = _tensor_dep("output", (2, 128, 64), (head, feature, key))

        for feature_extent, expected in (
            (128, frozenset({1, 2})),
            (192, frozenset({1, 3})),
            (96, frozenset({1})),
        ):
            with self.subTest(feature_extent=feature_extent):
                source_layout = _fixed_tiled_layout((2, 8192, feature_extent))
                source_dep = MemoryDep(
                    "source",
                    8192 * feature_extent * head + feature + feature_extent * key,
                    (head, feature, key),
                    (2, feature_extent, 64),
                )
                ctx = _make_context(
                    op,
                    output_td,
                    it_space={head: 2, feature: feature_extent, key: 64},
                )
                with patch(
                    "torch_spyre._inductor.optimizer.nodes.direct_read_source_dep",
                    return_value=(source_dep, source_layout),
                ):
                    result = _rule_result(Restriction.DIRECT_READ_SOURCE_STICKS, ctx)

                self.assertEqual(result.allowed_splits, {feature: expected})

    def test_short_loop_does_not_force_source_compatible_division(self):
        head, feature, key = (_isym(name) for name in ("head", "feature", "key"))
        op = _computed_buffer((2, 128, 64), name="short_direct_read_candidate")
        op.loop_member = LoopMember(
            loop_group_id=(0,),
            loop_count=[sympy.Integer(2)],
            loop_tiled_dims=[[]],
        )
        output_td = _tensor_dep("output", (2, 128, 64), (head, feature, key))
        source_layout = _fixed_tiled_layout((2, 128, 128))
        source_dep = MemoryDep(
            "source",
            128 * 128 * head + feature + 128 * key,
            (head, feature, key),
            (2, 128, 64),
        )
        ctx = _make_context(
            op,
            output_td,
            it_space={head: 2, feature: 128, key: 64},
        )
        with patch(
            "torch_spyre._inductor.optimizer.nodes.direct_read_source_dep",
            return_value=(source_dep, source_layout),
        ) as recover:
            result = _rule_result(Restriction.DIRECT_READ_SOURCE_STICKS, ctx)

        # The record is looked up only once the trip count passes.
        recover.assert_not_called()

        self.assertEqual(result, ConstraintResult())

    def test_a_restickify_gets_its_direct_read_from_the_ir(self):
        """insert_restickify can give a restickify a read-copy record, so the
        step carries the rule and the factory sets its ``direct_read``."""
        self.assertIn(Restriction.DIRECT_READ_SOURCE_STICKS, Restickify.RESTRICTIONS)
        op = _computed_buffer((64,), name="restickify_copy")
        op.loop_member = LoopMember(
            loop_group_id=(0,), loop_count=[sympy.Integer(4)], loop_tiled_dims=[[]]
        )
        found = (MagicMock(), MagicMock())
        with (
            patch.object(OpFactory, "box_class", return_value=Restickify),
            patch(
                "torch_spyre._inductor.optimizer.nodes.direct_read_source_dep",
                return_value=found,
            ),
        ):
            step = OpFactory(SPYRE_V1).make(op)
        self.assertIsInstance(step, Restickify)
        self.assertIs(step.direct_read, found)


class TestMultiDimIterationSpaceSplit(unittest.TestCase):
    def _reduction_split_vars(self, splits, output_dims):
        return {k for k, v in splits.items() if v > 1 and k not in output_dims}

    def test_output_dims_absorb_all_cores(self):
        o0, o1, r0 = Symbol("o0"), Symbol("o1"), Symbol("r0")
        splits = multi_dim_iteration_space_split(
            {o0: 16, o1: 16, r0: 8}, 32, [o0, o1], [r0]
        )
        self.assertLessEqual(len(self._reduction_split_vars(splits, [o0, o1])), 1)
        self.assertEqual(splits[o0] * splits[o1] * splits[r0], 32)

    def test_at_most_one_reduction_dim_split_when_output_dims_small(self):
        # output dims can absorb only 4 cores; 32 total with committed r0=2
        # leaves 4 cores for remaining reduction dims.
        # work_distribution_pass suppresses reduction_dims when a committed split
        # already covers a reduction var, so reduction_dims=[] is passed here.
        o0, r0, r1 = Symbol("o0"), Symbol("r0"), Symbol("r1")
        splits = multi_dim_iteration_space_split(
            {o0: 4, r0: 8, r1: 8},
            32,
            [o0],
            [],  # suppressed: r0 already committed, r1 must not also be split
            min_splits={r0: 2},
        )
        reduction_split = self._reduction_split_vars(splits, [o0])
        self.assertLessEqual(
            len(reduction_split),
            1,
            f"Expected at most 1 reduction dim split, got {reduction_split}",
        )

    def test_no_reduction_dims_uses_greedy_on_all_dims(self):
        o0, o1 = Symbol("o0"), Symbol("o1")
        splits = multi_dim_iteration_space_split({o0: 8, o1: 8}, 32, [o0, o1], [])
        self.assertEqual(splits[o0] * splits[o1], 32)

    def test_single_reduction_dim_split_when_output_exhausted(self):
        o0, r0 = Symbol("o0"), Symbol("r0")
        splits = multi_dim_iteration_space_split({o0: 4, r0: 8}, 32, [o0], [r0])
        self.assertEqual(splits[o0], 4)
        self.assertEqual(splits[r0], 8)

    def test_uses_legal_factor_per_dimension(self):
        o0, o1 = Symbol("o0"), Symbol("o1")
        splits = multi_dim_iteration_space_split(
            {o0: 16, o1: 16},
            32,
            [o0, o1],
            [],
            allowed_splits={o0: frozenset({1, 4}), o1: frozenset({1, 2})},
        )
        self.assertEqual(splits, {o0: 4, o1: 2})

    def test_mandatory_legal_factor_can_grow(self):
        o0, o1 = Symbol("o0"), Symbol("o1")
        splits = multi_dim_iteration_space_split(
            {o0: 16, o1: 16},
            32,
            [o0, o1],
            [],
            allowed_splits={o0: frozenset({4, 8}), o1: frozenset({1, 2})},
        )
        self.assertEqual(splits[o0], 8)

    def test_span_floor_can_use_a_larger_nonmultiple_factor(self):
        o0 = Symbol("o0")
        splits = multi_dim_iteration_space_split(
            {o0: 6},
            3,
            [o0],
            [],
            min_splits={o0: 2},
            allowed_splits={o0: frozenset({1, 2, 3, 6})},
        )
        self.assertEqual(splits[o0], 3)

    def test_rejects_two_mandatory_reduction_splits(self):
        r0, r1 = Symbol("r0"), Symbol("r1")
        with self.assertRaisesRegex(Unsupported, "at most one split reduction"):
            multi_dim_iteration_space_split(
                {r0: 8, r1: 8},
                32,
                [],
                [r0, r1],
                allowed_splits={r0: frozenset({2}), r1: frozenset({2})},
            )


def _with_padded_dim(td, sym, extent, valid_elements=None):
    """Return ``td`` with the device dim it reads ``sym`` through grown to ``extent``.

    The padding is device-only, as on a padded graph input: host size, strides
    and ``valid_elements`` are unchanged, unless ``valid_elements`` is specified.
    """
    k = td.device_coords.index(sym)
    stl = td.layout.device_layout
    device_size = list(stl.device_size)
    device_size[k] = extent
    padded = SpyreTensorLayout(
        device_size,
        stl.stride_map,
        stl.device_dtype,
        stl.valid_elements if valid_elements is None else valid_elements,
    )
    layout = FixedTiledLayout(
        td.layout.device, td.layout.dtype, td.layout.size, td.layout.stride, padded
    )
    return TensorDep(dep=td.dep, layout=layout)


class TestAdjustItSpaceForPadding(unittest.TestCase):
    """``adjust_it_space_for_padding`` grows a non-stick output var to the padded
    device extent only when every dep that reads it agrees on that extent."""

    def setUp(self):
        self.rows, self.cols = _isym("d0"), _isym("d1")
        self.it_space = {self.rows: sympy.Integer(7), self.cols: sympy.Integer(64)}

    def _dep(self, name, padded_rows=None):
        """A ``[7, 64]`` access over (rows, cols), its row dim padded if asked."""
        td = _tensor_dep(name, (7, 64), (self.rows, self.cols))
        if padded_rows is None:
            return td
        return _with_padded_dim(td, self.rows, padded_rows)

    def test_padded_input_and_output_grow_rows(self):
        result = adjust_it_space_for_padding(
            self.it_space, [self._dep("x", 8)], self._dep("out", 8)
        )
        self.assertEqual(result, {self.rows: 8, self.cols: 64})
        # A copy: the caller's iteration space is untouched.
        self.assertEqual(self.it_space[self.rows], 7)

    def test_other_vars_keep_extent_and_order(self):
        # k stands in for a reduction var: in it_space, in no output coordinate.
        k = _isym("d2")
        it_space = {self.rows: sympy.Integer(7), k: sympy.Integer(32)}
        it_space[self.cols] = sympy.Integer(64)
        result = adjust_it_space_for_padding(
            it_space, [self._dep("x", 8)], self._dep("out", 8)
        )
        self.assertEqual(list(result), [self.rows, k, self.cols])
        self.assertEqual(result[k], 32)
        self.assertEqual(result[self.cols], 64)

    def test_unpadded_output_keeps_rows(self):
        # Iterating to 8 would write past the output's allocation.
        result = adjust_it_space_for_padding(
            self.it_space, [self._dep("x", 8)], self._dep("out")
        )
        self.assertEqual(result, self.it_space)

    def test_disagreeing_padding_keeps_rows(self):
        result = adjust_it_space_for_padding(
            self.it_space, [self._dep("x", 8)], self._dep("out", 16)
        )
        self.assertEqual(result, self.it_space)

    def test_broadcast_input_does_not_constrain(self):
        bias = _tensor_dep("bias", (64,), (self.cols,))
        result = adjust_it_space_for_padding(
            self.it_space,
            [self._dep("x", 8), bias],
            self._dep("out", 8),
        )
        self.assertEqual(result[self.rows], 8)

    def test_compound_access_after_padded_dep_keeps_rows(self):
        # x[1:8] read from a [9, 64] buffer: rows appears as ``rows + 1``. It
        # comes after a padded identity dep, which had already fixed p = 8.
        shifted = TensorDep(
            dep=MemoryDep(
                "src",
                64 * (self.rows + 1) + self.cols,
                (self.rows, self.cols),
                (7, 64),
            ),
            layout=_fixed_tiled_layout((9, 64)),
        )
        result = adjust_it_space_for_padding(
            self.it_space,
            [self._dep("x", 8), shifted],
            self._dep("out", 8),
        )
        self.assertEqual(result, self.it_space)

    def test_var_in_a_stick_coordinate_keeps_extent(self):
        # out[c, r] = x[r, c]: c is a padded non-stick dim of the output (64 ->
        # 72) but x's stick dim, so iterating past 64 would leave x's sticks.
        c, r = self.cols, self.rows
        out = _with_padded_dim(_tensor_dep("out", (64, 7), (c, r)), c, 72)
        x = TensorDep(
            dep=MemoryDep("x", 64 * r + c, (c, r), (64, 7)),
            layout=_fixed_tiled_layout((7, 64)),
        )
        it_space = {c: sympy.Integer(64), r: sympy.Integer(7)}
        self.assertEqual(
            adjust_it_space_for_padding(it_space, [x], out),
            it_space,
        )

    def test_symbolic_extent_keeps_extent(self):
        s0 = _isym("s0")
        it_space = {self.rows: s0, self.cols: sympy.Integer(64)}
        result = adjust_it_space_for_padding(
            it_space, [self._dep("x", 8)], self._dep("out", 8)
        )
        self.assertEqual(result, it_space)

    def test_plain_int_extents(self):
        # Some callers build iteration spaces with Python ints, not sympy.
        it_space = {self.rows: 7, self.cols: 64}
        grown = adjust_it_space_for_padding(
            it_space, [self._dep("x", 8)], self._dep("out", 8)
        )
        self.assertEqual(grown, {self.rows: 8, self.cols: 64})
        kept = adjust_it_space_for_padding(
            it_space, [self._dep("x", 8)], self._dep("out")
        )
        self.assertEqual(kept, it_space)

    def test_live_slice_output_keeps_rows(self):
        # An op outputting into a slice of a bigger, live, buffer should not
        # grow padding: that would overwrite the rest of the buffer.
        out_dep = _tensor_dep("out", (8, 64), (self.rows, self.cols))
        in_dep = self._dep("x", 8)
        result = adjust_it_space_for_padding(self.it_space, [in_dep], out_dep)
        self.assertEqual(result[self.rows], 7)

    def test_unknown_valid_elements_keeps_rows(self):
        # If valid_elements is empty, we cannot distinguish the case of
        # test_live_slice_output_keeps_rows from the case of
        # test_padded_input_and_output_grow_rows, so we should not grow.
        out_dep = _with_padded_dim(
            _tensor_dep("out", (7, 64), (self.rows, self.cols)), self.rows, 8, {}
        )
        in_dep = self._dep("x", 8)
        result = adjust_it_space_for_padding(self.it_space, [in_dep], out_dep)
        self.assertEqual(result[self.rows], 7)


class TestPadIterationSpaceIndirect(unittest.TestCase):
    """``_pad_iteration_space`` never pads an op with indirect access: iterating
    into an index tensor's padding would use garbage as indices.

    Both forms are covered: work division sees an ``IndirectAccess`` call in a
    coordinate, while codegen, before that substitution, sees the raw indirect
    symbol, which is not an iteration var. Accesses are given as
    ``(device_coords, device_size)`` pairs, as codegen passes them.
    """

    def setUp(self):
        self.rows, self.cols = _isym("d0"), _isym("d1")
        self.it_space = {self.rows: sympy.Integer(7), self.cols: sympy.Integer(64)}
        # The output reads rows as a whole coordinate, padded 7 -> 8, so rows
        # would grow if nothing else blocked it.
        self.output = ([sympy.Integer(0), self.rows, self.cols], [1, 8, 64])
        self.output_valid_elements = {(0, 2): 64, (1,): 7}

    def _pad(self, gather_row_coord):
        """Pad for ``out[rows, cols] = x[gather_row_coord, cols]``, ``x`` being
        a 100-row source table."""
        source = ([sympy.Integer(0), gather_row_coord, self.cols], [1, 100, 64])
        return _pad_iteration_space(
            self.it_space,
            self.output[0],
            self.output_valid_elements,
            [source, self.output],
        )

    def test_direct_source_lets_rows_grow(self):
        # The control: with a direct read of x, rows grows to the padded 8.
        self.assertEqual(self._pad(sympy.Integer(3))[self.rows], 8)

    def test_indirect_access_keeps_rows(self):
        gathered = IndirectAccess(sympy.Symbol("idx"))
        self.assertEqual(self._pad(gathered), self.it_space)

    def test_raw_indirect_symbol_keeps_rows(self):
        self.assertEqual(self._pad(sympy.Symbol("tmp0")), self.it_space)


class TestCarryInputPadding(unittest.TestCase):
    """``carry_input_padding`` grows a fresh output STL's non-stick dim to the
    padded extent its reads agree on, so that ``pad_iteration_space`` can then
    grow the op (#741 stage 1 item 1).

    The op is a sum over ``k`` of ``x[rows, k, cols]`` into ``out[rows, cols]``,
    ``rows`` 7 and ``x``'s rows padded to 8 unless a test says otherwise. No op
    is passed unless a test says otherwise, which skips the checks on the op.
    """

    def setUp(self):
        self.rows, self.k, self.cols = _isym("d0"), _isym("d1"), _isym("d2")
        self.out = _tensor_dep("out", (7, 64), (self.rows, self.cols))

    def _x(self, padded_rows=8):
        x = _tensor_dep("x", (7, 3, 64), (self.rows, self.k, self.cols))
        return x if padded_rows is None else _with_padded_dim(x, self.rows, padded_rows)

    def _carry(self, reads, out=None, op=None):
        out = self.out if out is None else out
        return carry_input_padding(
            op,
            out.layout.device_layout,
            out.dep,
            [(r.layout.device_layout, r.dep) for r in reads],
        )

    def test_padded_input_pads_the_output(self):
        carried = self._carry([self._x()])
        # Device dims are [sticks, rows, 64]: only the rows grow, and
        # valid_elements keeps the 7 real ones.
        self.assertEqual(list(carried.device_size), [1, 8, 64])
        self.assertEqual(dict(carried.valid_elements), {(0, 2): 64, (1,): 7})
        fresh = self.out.layout.device_layout
        self.assertEqual(list(carried.stride_map), list(fresh.stride_map))

    def test_the_carried_output_lets_the_op_grow(self):
        """The point of carrying: ``_pad_iteration_space`` grows the rows over
        the input and the carried output, as it does not over the fresh one."""
        x = self._x()
        it_space = {
            self.rows: sympy.Integer(7),
            self.k: sympy.Integer(3),
            self.cols: sympy.Integer(64),
        }

        def pad(out_stl):
            out_coords = device_coordinates(out_stl, self.out.dep)
            accesses = [
                (x.device_coords, list(x.layout.device_layout.device_size)),
                (out_coords, list(out_stl.device_size)),
            ]
            return _pad_iteration_space(
                it_space, out_coords, out_stl.valid_elements, accesses
            )

        self.assertEqual(pad(self.out.layout.device_layout), it_space)
        self.assertEqual(pad(self._carry([x]))[self.rows], 8)

    def test_unpadded_input_leaves_the_output(self):
        fresh = self.out.layout.device_layout
        self.assertIs(self._carry([self._x(None)]), fresh)

    def test_candidates_that_disagree_leave_the_output(self):
        # One candidate of x is padded, the other not: the solver may pick
        # either, so the output cannot assume the padding.
        fresh = self.out.layout.device_layout
        self.assertIs(self._carry([self._x(), self._x(None)]), fresh)
        self.assertIs(self._carry([self._x(8), self._x(16)]), fresh)

    def test_a_slice_of_live_rows_leaves_the_output(self):
        # x's 8 device rows are all live; the op reads the first 7. Row 7 is
        # not padding, so there is nothing to carry (CD13's ``t[:61] * 2``).
        live = {(0,): 3, (1, 3): 64, (2,): 8}
        x = _with_padded_dim(self._x(None), self.rows, 8, valid_elements=live)
        self.assertIs(self._carry([x]), self.out.layout.device_layout)

    def test_broadcast_operand_does_not_constrain(self):
        bias = _tensor_dep("bias", (64,), (self.cols,))
        carried = self._carry([self._x(), bias])
        self.assertEqual(list(carried.device_size), [1, 8, 64])

    def test_a_var_no_read_mentions_is_not_grown(self):
        bias = _tensor_dep("bias", (64,), (self.cols,))
        fresh = self.out.layout.device_layout
        self.assertIs(self._carry([bias]), fresh)

    def test_an_already_padded_output_is_left_alone(self):
        # Its device extent is not the host extent: it is padded already, or
        # holds a slice of a larger buffer.
        out = _with_padded_dim(self.out, self.rows, 16)
        self.assertIs(self._carry([self._x()], out), out.layout.device_layout)

    def test_a_var_on_the_output_stick_is_not_grown(self):
        # out[cols, rows] = x[rows, cols]: rows is the output's stick dim.
        x = _with_padded_dim(
            _tensor_dep("x", (7, 64), (self.rows, self.cols)), self.rows, 8
        )
        out = _tensor_dep("out", (64, 7), (self.cols, self.rows))
        self.assertIs(self._carry([x], out), out.layout.device_layout)

    def test_a_transposed_read_pads_the_output(self):
        # out[cols, rows] = x[rows, cols], the output's stick on cols as x's is:
        # device dims [sticks, rows, 64], rows a non-stick dim of both.
        x = _with_padded_dim(
            _tensor_dep("x", (7, 64), (self.rows, self.cols)), self.rows, 8
        )
        stl = SpyreTensorLayout([64, 7], [7, 1], torch.float16, [1, 0])
        dep = MemoryDep(
            "out", 7 * self.cols + self.rows, (self.cols, self.rows), (64, 7)
        )
        carried = carry_input_padding(None, stl, dep, [(x.layout.device_layout, x.dep)])
        self.assertEqual(list(carried.device_size), [1, 8, 64])
        self.assertEqual(dict(carried.valid_elements), {(0, 2): 64, (1,): 7})

    def test_an_indirect_read_leaves_the_output(self):
        # out[rows, cols] = x[idx[rows], cols]: the gather's source coordinate
        # is not an iteration var, as for _pad_iteration_space.
        idx = _isym("tmp0")
        source = TensorDep(
            dep=MemoryDep("src", 64 * idx + self.cols, (self.rows, self.cols), (7, 64)),
            layout=_fixed_tiled_layout((100, 64)),
        )
        fresh = self.out.layout.device_layout
        self.assertIs(self._carry([self._x(), source]), fresh)

    def _operand(self, name, padded_rows):
        """``name[rows, cols]``, its rows padded to ``padded_rows``."""
        td = _tensor_dep(name, (7, 64), (self.rows, self.cols))
        return _with_padded_dim(td, self.rows, padded_rows)

    def test_two_padded_operands_that_agree_pad_the_output(self):
        # out[rows, cols] = x[rows, cols] + y[rows, cols], both padded to 8.
        carried = self._carry([self._operand("x", 8), self._operand("y", 8)])
        self.assertEqual(list(carried.device_size), [1, 8, 64])
        self.assertEqual(dict(carried.valid_elements), {(0, 2): 64, (1,): 7})

    def test_two_padded_operands_that_disagree_leave_the_output(self):
        reads = [self._operand("x", 8), self._operand("y", 16)]
        self.assertIs(self._carry(reads), self.out.layout.device_layout)

    def _op(self):
        return _computed_buffer((7, 64), name="out")

    def test_an_op_outside_any_loop_pads_the_output(self):
        carried = self._carry([self._x()], op=self._op())
        self.assertEqual(list(carried.device_size), [1, 8, 64])

    def test_an_op_in_a_loop_leaves_the_output(self):
        # pad_iteration_space keeps a looped op at its valid extent, so a padded
        # output would hold rows the op never writes.
        op = self._op()
        op.loop_member = LoopMember(
            loop_group_id=(0,),
            loop_count=[2],
            loop_tiled_dims=[[]],
            loop_tiled_reduction_dims=[[]],
        )
        fresh = self.out.layout.device_layout
        self.assertIs(self._carry([self._x()], op=op), fresh)

    def test_a_mutation_leaves_the_output(self):
        # Every op that writes a buffer in place commits the same layout, and
        # each sees different reads, so none of them carries.
        op = self._op()
        op.layout = MagicMock(spec=MutationLayoutSHOULDREMOVE)
        fresh = self.out.layout.device_layout
        self.assertIs(self._carry([self._x()], op=op), fresh)

    def test_a_loop_carry_storage_leaves_the_output(self):
        # The loop body writes the storage in place, at the storage's layout, and
        # does not grow inside the loop.
        op = self._op()
        op._loop_carry_record = LoopCarryRecord(storage_name="out", update_name="upd")
        fresh = self.out.layout.device_layout
        self.assertIs(self._carry([self._x()], op=op), fresh)


class TestWorkDivisionContextPadding(unittest.TestCase):
    """``work_division_context_for_op`` offers splits of the padded extent, but
    a tiled frame keeps its per-tile extents.

    Only the inputs the context is derived from are patched; padding, the stick
    adjustment and the factor domains run for real.
    """

    def setUp(self):
        self.rows, self.cols = _isym("d0"), _isym("d1")
        self.op = _computed_buffer((7, 64), name="out")

    def _context(self, output_padded_rows, tiling=None, frame_it_space=None):
        """The context for ``out = f(x)`` over ``[7, 64]``, ``x`` padded to 8
        rows and ``out`` padded to ``output_padded_rows`` (``None``: unpadded).
        """
        x = _with_padded_dim(
            _tensor_dep("x", (7, 64), (self.rows, self.cols)), self.rows, 8
        )
        out = _tensor_dep("out", (7, 64), (self.rows, self.cols))
        if output_padded_rows is not None:
            out = _with_padded_dim(out, self.rows, output_padded_rows)
        rw = MagicMock(writes=[out.dep], reads=[x.dep])
        with ExitStack() as stack:
            for target, value in [
                ("iteration_space_from_op", {self.rows: 7, self.cols: 64}),
                ("collect_tensor_deps", ([x], out)),
                ("op_read_writes", rw),
                ("get_mem_deps_from_rw", []),
                ("constraints_for_op", ConstraintResult()),
            ]:
                stack.enter_context(
                    patch(
                        f"torch_spyre._inductor.work_division.{target}",
                        return_value=value,
                    )
                )
            if frame_it_space is not None:
                stack.enter_context(
                    patch(
                        "torch_spyre._inductor.wsr.tile_prediction.predict_frame",
                        return_value=MagicMock(iter_space=frame_it_space),
                    )
                )
            return work_division_context_for_op(self.op, 8, tiling)

    def test_padded_rows_split_the_padded_extent(self):
        ctx = self._context(output_padded_rows=8)
        self.assertEqual(ctx.it_space[self.rows], 8)
        self.assertEqual(ctx.factor_domain(self.rows), [1, 2, 4, 8])
        self.assertTrue(ctx.is_legal({self.rows: 4}))

    def test_unpadded_output_splits_the_host_extent(self):
        ctx = self._context(output_padded_rows=None)
        self.assertEqual(ctx.it_space[self.rows], 7)
        self.assertEqual(ctx.factor_domain(self.rows), [1, 7])

    def test_a_tiled_frame_is_not_padded(self):
        # Four tiles over the rows: each tile has 2 rows, which is far below
        # the padded device extent of 8 but must not grow to it.
        tiling = TileSpec((TileAxis(host_dim=0, count=4),))
        ctx = self._context(
            output_padded_rows=8,
            tiling=tiling,
            frame_it_space={self.rows: 2, self.cols: 64},
        )
        self.assertEqual(ctx.it_space[self.rows], 2)
        self.assertEqual(ctx.factor_domain(self.rows), [1, 2])


@instantiate_parametrized_tests
class TestMatMulCostModelUsesPadding(unittest.TestCase):
    @parametrize(
        "rows,padded_rows,cols",
        [
            (24, 32, 128),
            (40, 64, 128),
            (12, 16, 256),
        ],
    )
    def test_m_split_divides_padded_extent(self, rows, padded_rows, cols) -> None:
        """The matmul cost model splits M over its padded extent.

        x and z are padded on M; iteration_space_from_op returns the host M on
        purpose, as it does for a real padded input. The cost model must then
        pick an M split that divides the padded M and use every core, instead of
        a split of the host M that align_tensors_pure shrinks later.
        """
        K = 64
        cores = 32
        m, n, k = (_isym("m"), _isym("n"), _isym("k"))
        op = _computed_buffer(
            (rows, cols),
            name="z",
            reduction_type=BATCH_MATMUL_OP,
            reduction_ranges=(K,),
        )
        x = _tensor_dep("x", (rows, K), (m, k))
        w = _tensor_dep("w", (K, cols), (k, n))
        z = _tensor_dep("z", (rows, cols), (m, n))

        x = _with_padded_dim(x, m, padded_rows)
        z = _with_padded_dim(z, m, padded_rows)

        rw = MagicMock(writes=[z.dep], reads=[x.dep, w.dep])
        with ExitStack() as stack:
            for target, value in [
                ("iteration_space_from_op", {m: rows, n: cols, k: K}),
                ("collect_tensor_deps", ([x, w], z)),
                ("op_read_writes", rw),
                ("get_mem_deps_from_rw", []),
                ("_apply_input_layout_overrides", []),
                ("constraints_for_op", ConstraintResult()),
                ("work_division_transport_indexes", None),
            ]:
                stack.enter_context(
                    patch(
                        f"torch_spyre._inductor.work_division.{target}",
                        return_value=value,
                    )
                )

            committed = {}
            stack.enter_context(
                patch(
                    "torch_spyre._inductor.work_division.apply_splits",
                    side_effect=lambda o, s: committed.update(s.by_symbol()),
                )
            )
            took = _cost_model_divide_op(op, cores)

        self.assertTrue(took, "the cost model should re-split this matmul")
        self.assertEqual(padded_rows % committed.get(m, 1), 0, f"split {committed}")
        self.assertEqual(math.prod(committed.values()), cores, f"split {committed}")


class TestWorkDivisionCandidates(unittest.TestCase):
    def test_candidates_respect_span_floor(self):
        x = _isym("x")
        op = _computed_buffer((8,), name="span_floor")
        output_td = _tensor_dep("span_floor", (8,), (x,))
        with (
            patch(
                "torch_spyre._inductor.work_division.must_split_vars",
                return_value={x: 2},
            ),
            patch(
                "torch_spyre._inductor.work_division.iteration_space_from_op",
                return_value={x: 8},
            ),
            patch(
                "torch_spyre._inductor.work_division.collect_tensor_deps",
                return_value=([], output_td),
            ),
            patch(
                "torch_spyre._inductor.work_division.op_read_writes",
                return_value=MagicMock(writes=[output_td.dep], reads=[]),
            ),
            patch(
                "torch_spyre._inductor.work_division.get_mem_deps_from_rw",
                return_value=[],
            ),
            patch(
                "torch_spyre._inductor.work_division.adjust_it_space_for_sticks",
                return_value=({x: 8}, {}),
            ),
            patch(
                "torch_spyre._inductor.work_division.constraints_for_op",
                return_value=ConstraintResult(allowed_splits={x: frozenset({1, 2, 4})}),
            ),
        ):
            candidates = enumerate_work_division_candidates(op, 8)
        self.assertEqual(candidates, [{x: 2}, {x: 4}])

    def test_candidates_respect_legal_split_domain(self):
        x = _isym("x")
        op = _computed_buffer((8,), name="candidate_domain")
        output_td = _tensor_dep("candidate_domain", (8,), (x,))
        with (
            patch(
                "torch_spyre._inductor.work_division.iteration_space_from_op",
                return_value={x: 8},
            ),
            patch(
                "torch_spyre._inductor.work_division.collect_tensor_deps",
                return_value=([], output_td),
            ),
            patch(
                "torch_spyre._inductor.work_division.op_read_writes",
                return_value=MagicMock(writes=[output_td.dep], reads=[]),
            ),
            patch(
                "torch_spyre._inductor.work_division.get_mem_deps_from_rw",
                return_value=[],
            ),
            patch(
                "torch_spyre._inductor.work_division.adjust_it_space_for_sticks",
                return_value=({x: 8}, {}),
            ),
            patch(
                "torch_spyre._inductor.work_division.constraints_for_op",
                return_value=ConstraintResult(allowed_splits={x: frozenset({1, 2})}),
            ),
        ):
            candidates = enumerate_work_division_candidates(op, 8)
        self.assertEqual(candidates, [{x: 1}, {x: 2}])


class _Probe(NamedTuple):
    """One externally supplied split and the verdict each entry point owes it.

    ``committed`` is :func:`work_division_splits_are_legal` -- the op's own
    constraints plus its span floors, asked of a split that is
    already committed. ``proposed`` is :meth:`WorkDivisionContext.is_legal`,
    which adds the case's core budget and the span limit cap. They
    differ exactly where those two extra rules bite.
    """

    splits: dict
    committed: bool
    proposed: bool


def _by_name(splits):
    """A split keyed by symbol name. sympy symbols are unorderable, so a raw
    symbol-keyed dict makes ``assertEqual``'s diff machinery raise instead of
    printing what differs."""
    return {v.name: factor for v, factor in splits.items()}


class _CandidateCase:
    """One (op, patched context) scenario and the answers it must produce.

    ``candidates`` is the whole enumeration, in ``axes`` order; each entry in
    ``probes`` is a :class:`_Probe`, a split supplied from outside the
    enumeration. Both are literals, so a rule change fails here and is re-read
    rather than re-derived.
    """

    def __init__(
        self,
        name,
        op,
        it_space,
        output_td,
        max_cores,
        axes,
        candidates,
        probes,
        input_tds=(),
        it_space_adjusted=None,
        stick_vars=None,
        constraints=None,
        span_floors=None,
    ):
        self.name = name
        self.op = op
        self.it_space = it_space
        self.output_td = output_td
        self.max_cores = max_cores
        self.axes = tuple(axes)
        self.candidates = list(candidates)
        self.probes = list(probes)
        self.input_tds = list(input_tds)
        self.it_space_adjusted = (
            it_space if it_space_adjusted is None else it_space_adjusted
        )
        self.stick_vars = stick_vars or {}
        self.constraints = constraints or ConstraintResult()
        self.span_floors = span_floors or {}

    def patches(self):
        """Patch the module inputs a work-division context is derived from."""
        rw = MagicMock(
            writes=[self.output_td.dep], reads=[td.dep for td in self.input_tds]
        )
        stack = ExitStack()
        for target, kwargs in [
            ("iteration_space_from_op", {"return_value": self.it_space}),
            (
                "collect_tensor_deps",
                {"return_value": (self.input_tds, self.output_td)},
            ),
            ("op_read_writes", {"return_value": rw}),
            ("get_mem_deps_from_rw", {"return_value": []}),
            (
                "adjust_it_space_for_sticks",
                {"return_value": (self.it_space_adjusted, self.stick_vars)},
            ),
            (
                "constraints_for_op",
                {"return_value": self.constraints},
            ),
            ("must_split_vars", {"return_value": self.span_floors}),
        ]:
            stack.enter_context(
                patch(
                    f"torch_spyre._inductor.work_division.{target}",
                    **kwargs,
                )
            )
        return stack


def _candidate_cases():
    """A corpus exercising every branch a candidate is judged by: the three
    factor bases, the core budget, the span cap, the span floor, the
    reduction-count rule, blocked dims and hard domains."""
    x, y, m, k0, k1 = (_isym(n) for n in ("x", "y", "m", "k0", "k1"))

    red_out = _tensor_dep("reduction_out", (8,), (m,))
    red_in = _tensor_dep("reduction_in", (8, 4, 4), (m, k0, k1))

    blocked_out = _tensor_dep("blocked_out", (8, 16), (x, y))
    stick_out = _tensor_dep("stick_out", (4096, 65536), (x, y))

    return [
        _CandidateCase(
            name="span_floor",
            op=_computed_buffer((8,), name="span_floor"),
            it_space={x: 8},
            output_td=_tensor_dep("span_floor", (8,), (x,)),
            constraints=ConstraintResult(allowed_splits={x: frozenset({1, 2, 4})}),
            span_floors={x: 2},
            max_cores=8,
            axes=(x,),
            # The floor of 2 removes the unsplit candidate; 8 is outside the
            # allowed domain.
            candidates=[{x: 2}, {x: 4}],
            probes=[
                _Probe(
                    {x: 1}, committed=False, proposed=False
                ),  # below the committed floor of 2
                # Omits the floored axis, so no factor is checked against a
                # domain and only the floor itself can reject.
                _Probe({}, committed=False, proposed=False),
                _Probe({x: 2}, committed=True, proposed=True),
                _Probe({x: 4}, committed=True, proposed=True),
                _Probe(
                    {x: 8}, committed=False, proposed=False
                ),  # outside the allowed domain
            ],
        ),
        _CandidateCase(
            name="two_dims",
            op=_computed_buffer((8, 16), name="two_dims"),
            it_space={x: 8, y: 16},
            output_td=_tensor_dep("two_dims", (8, 16), (x, y)),
            max_cores=32,
            axes=(x, y),
            # The full cross product minus the corner where the product of the
            # factors exceeds 32 cores.
            candidates=[
                {x: 1, y: 1},
                {x: 1, y: 2},
                {x: 1, y: 4},
                {x: 1, y: 8},
                {x: 1, y: 16},
                {x: 2, y: 1},
                {x: 2, y: 2},
                {x: 2, y: 4},
                {x: 2, y: 8},
                {x: 2, y: 16},
                {x: 4, y: 1},
                {x: 4, y: 2},
                {x: 4, y: 4},
                {x: 4, y: 8},
                {x: 8, y: 1},
                {x: 8, y: 2},
                {x: 8, y: 4},
            ],
            # Splits are validated without a core budget, so the 128-core
            # {8, 16} is legal even though it is not an enumerated candidate.
            probes=[
                _Probe({x: 1, y: 1}, committed=True, proposed=True),
                _Probe({x: 4, y: 4}, committed=True, proposed=True),
                _Probe(
                    {x: 8, y: 16}, committed=True, proposed=False
                ),  # 128 cores: over budget, still committable
            ],
        ),
        _CandidateCase(
            name="two_reductions",
            op=_computed_buffer((8,), name="reduction_out"),
            it_space={m: 8, k0: 4, k1: 4},
            output_td=red_out,
            input_tds=[red_in],
            max_cores=32,
            axes=(m, k0, k1),
            # At most one of k0/k1 is ever split, so the (k0, k1) plane keeps
            # only its two axes and not their product.
            candidates=[
                {m: 1, k0: 1, k1: 1},
                {m: 1, k0: 1, k1: 2},
                {m: 1, k0: 1, k1: 4},
                {m: 1, k0: 2, k1: 1},
                {m: 1, k0: 4, k1: 1},
                {m: 2, k0: 1, k1: 1},
                {m: 4, k0: 1, k1: 1},
                {m: 8, k0: 1, k1: 1},
            ],
            probes=[
                _Probe({m: 2, k0: 1, k1: 1}, committed=True, proposed=True),
                _Probe({m: 1, k0: 4, k1: 1}, committed=True, proposed=True),
                _Probe(
                    {m: 1, k0: 2, k1: 2}, committed=False, proposed=False
                ),  # two split reduction dims
            ],
        ),
        _CandidateCase(
            name="blocked_dim",
            op=_computed_buffer((8, 16), name="blocked_out"),
            it_space={x: 8, y: 16},
            output_td=blocked_out,
            constraints=ConstraintResult(
                blocked={y}, allowed_splits={x: frozenset({1, 2, 8})}
            ),
            max_cores=32,
            axes=(x, y),
            # y is blocked, so it stays at 1 throughout; x is held to its
            # allowed domain.
            candidates=[{x: 1, y: 1}, {x: 2, y: 1}, {x: 8, y: 1}],
            probes=[
                _Probe({x: 2, y: 1}, committed=True, proposed=True),
                _Probe(
                    {x: 2, y: 2}, committed=False, proposed=False
                ),  # splits a blocked dim
                _Probe(
                    {x: 4, y: 1}, committed=False, proposed=False
                ),  # outside x's allowed domain
            ],
        ),
        _CandidateCase(
            name="stick_basis_and_span_cap",
            op=_computed_buffer((4096, 65536), name="stick_out"),
            it_space={x: 4096, y: 65536},
            it_space_adjusted={x: 4096, y: 1024},
            stick_vars={y: 64},
            output_td=stick_out,
            max_cores=32,
            axes=(x, y),
            # y unsplit would leave a per-core span over the span limit, so
            # every candidate splits it at least twice.
            candidates=[
                {x: 1, y: 2},
                {x: 1, y: 4},
                {x: 1, y: 8},
                {x: 1, y: 16},
                {x: 1, y: 32},
                {x: 2, y: 2},
                {x: 2, y: 4},
                {x: 2, y: 8},
                {x: 2, y: 16},
                {x: 4, y: 2},
                {x: 4, y: 4},
                {x: 4, y: 8},
                {x: 8, y: 2},
                {x: 8, y: 4},
                {x: 16, y: 2},
            ],
            # The span cap is not one of an op's own constraints, so a
            # committed {x: 1, y: 1} stays legal despite being excluded above.
            probes=[
                _Probe(
                    {x: 1, y: 1}, committed=True, proposed=False
                ),  # over the span cap, still committable
                _Probe({x: 4, y: 1}, committed=True, proposed=False),  # likewise
                _Probe({x: 8, y: 4}, committed=True, proposed=True),
            ],
        ),
    ]


class TestWorkDivisionContextAnswers(unittest.TestCase):
    """What the candidate seam answers, pinned to literals: the enumeration a
    core budget yields, the verdict an already-committed split gets, and the
    context's agreement with both."""

    def test_candidate_lists_are_the_expected_enumeration(self):
        rejected = []
        for case in _candidate_cases():
            with self.subTest(case.name):
                with case.patches():
                    actual = enumerate_work_division_candidates(case.op, case.max_cores)
                    ctx = work_division_context_for_op(case.op, case.max_cores)
                    domains = [ctx.factor_domain(v) for v in case.axes]
                self.assertEqual(
                    [_by_name(c) for c in actual],
                    [_by_name(c) for c in case.candidates],
                )
                self.assertTrue(
                    case.candidates, "case would prove nothing: no candidates"
                )
                rejected.append(
                    len(case.candidates) < math.prod(len(d) for d in domains)
                )
        # At least one case must exercise the whole-split predicate rather than
        # riding on the per-axis domains alone.
        self.assertTrue(any(rejected))

    def test_legality_verdicts_are_the_expected_verdicts(self):
        """Both entry points, on splits supplied from outside the enumeration:
        ``is_legal`` is asked directly, so a rule it forgets cannot hide behind
        candidates pre-filtered through :meth:`factor_domain`."""
        seen = set()
        for case in _candidate_cases():
            with self.subTest(case.name):
                for probe in case.probes:
                    with case.patches():
                        committed = work_division_splits_are_legal(
                            case.op, probe.splits
                        )
                        proposed = work_division_context_for_op(
                            case.op, case.max_cores
                        ).is_legal(probe.splits)
                    self.assertEqual(
                        (committed, proposed),
                        (probe.committed, probe.proposed),
                        _by_name(probe.splits),
                    )
                    seen.add((probe.committed, probe.proposed))
        # Agreeing everywhere, or agreeing with each other everywhere, would
        # prove nothing about the rules or about the difference between them.
        self.assertEqual(
            seen, {(True, True), (False, False), (True, False)}, sorted(seen)
        )

    def test_is_legal_rejects_splits_no_factor_domain_would_produce(self):
        """``is_legal`` asked about malformed splits, which only a caller that
        proposes rather than enumerates can supply. ``two_dims`` has no hard
        allowed-split domains, so the op's own domains constrain nothing here
        and the axis's factor domain is the only thing that can reject."""
        case = next(c for c in _candidate_cases() if c.name == "two_dims")
        x, y = case.axes
        foreign = _isym("not_an_axis")
        with case.patches():
            ctx = work_division_context_for_op(case.op, case.max_cores)
            self.assertEqual(ctx.constraints.allowed_splits, {})
            for splits, legal, why in [
                ({x: 4, y: 4}, True, "divisors of both axes"),
                ({x: 4}, True, "an omitted axis is unsplit, not illegal"),
                ({x: 3, y: 1}, False, "3 does not divide 8"),
                ({x: 0, y: 1}, False, "zero would divide by zero downstream"),
                ({x: -2, y: 1}, False, "negative factor"),
                ({foreign: 2}, False, "axis of no iteration space"),
            ]:
                with self.subTest(why):
                    self.assertEqual(ctx.is_legal(splits), legal, _by_name(splits))

    def test_is_legal_representability_uses_real_extents_not_adjusted_ones(self):
        """The representability sub-check uses ``transport_it_space``: the
        op's real, un-tiled extents, not ``it_space_adjusted``. The latter is
        the per-tile frame under non-trivial tiling and can make a real axis
        look size 1. Commit-time gates use the un-tiled op too, so admitting a
        candidate here would create a fail-closed inconsistency at commit.
        """
        i0, i1 = _isym("i0"), _isym("i1")
        write_index = 8 * i0 + 8 * i1  # i0, i1 share coeff 8
        op = _computed_buffer((8, 8), name="divergent_extents")
        ctx = WorkDivisionContext(
            op=op,
            max_cores=32,
            it_space={i0: 8, i1: 8},
            it_space_adjusted={i0: 8, i1: 1},  # i1 looks trivial only here
            stick_vars={i1: 64},
            tensor_deps=[],
            reduction_vars=[],
            constraints=ConstraintResult(),
            span_min_splits={},
            write_index=write_index,
            read_index=write_index,
            transport_it_space={i0: 8, i1: 8},
        )
        self.assertFalse(
            ctx.representable_by_index_coeff({i0: 4, i1: 1}),
            "i1's transport extent (8) must be used, not its tile-adjusted extent (1)",
        )

    def test_context_answers_match_the_enumeration(self):
        """The seam itself: the context's axis order is the one a candidate is
        keyed by, and every enumerated candidate is one the context calls legal
        and whose factors come from its own per-axis domains."""
        for case in _candidate_cases():
            with self.subTest(case.name), case.patches():
                ctx = work_division_context_for_op(case.op, case.max_cores)
                candidates = enumerate_work_division_candidates(case.op, case.max_cores)
                self.assertEqual(ctx.axes, list(case.axes))
                domains = {v: ctx.factor_domain(v) for v in ctx.axes}
                self.assertTrue(all(ctx.is_legal(c) for c in candidates))
                self.assertTrue(
                    all(
                        split in domains[v]
                        for c in candidates
                        for v, split in c.items()
                    )
                )


class TestMatmulRowOrderSplitDomains(unittest.TestCase):
    def test_flattened_staggered_rows_allow_backend_reordering(self):
        from torch_spyre._inductor.constants import BATCH_MATMUL_OP

        rows, n, k = (_isym(name) for name in ("rows", "n", "k"))
        op = _computed_buffer(
            (8, 64), reduction_type=BATCH_MATMUL_OP, reduction_ranges=(64,)
        )
        lhs = TensorDep(
            MemoryDep("lhs", 64 * rows + k, (rows, k), (8, 64)),
            _fixed_tiled_layout(
                (2, 4, 64), element_arrangement=ElementArrangement.FP32_TO_DL16
            ),
        )
        rhs = _tensor_dep("rhs", (64, 64), (n, k))
        output = _tensor_dep("out", (8, 64), (rows, n))
        ctx = _make_context(
            op,
            output,
            [lhs, rhs],
            it_space={rows: 8, n: 64, k: 64},
            it_space_adjusted={rows: 8, n: 1, k: 1},
            stick_vars={n: 64, k: 64},
            reduction_vars=[k],
        )
        self.assertEqual(
            _rule_result(Restriction.ALIGNED_OWNERSHIP, ctx).allowed_splits[rows],
            frozenset({1, 2, 4, 8}),
        )
        # Matching physical row order must not ban a one-core matmul.
        ctx.output_td = TensorDep(
            MemoryDep("out", 64 * rows + n, (rows, n), (8, 64)),
            _fixed_tiled_layout((2, 4, 64)),
        )
        self.assertEqual(
            _rule_result(Restriction.ALIGNED_OWNERSHIP, ctx).allowed_splits[rows],
            frozenset({1, 2, 4, 8}),
        )
        ctx.output_td = output
        # Non-matmuls retain the same contiguous-ownership split domain.
        ctx.op = _computed_buffer((8, 64))
        self.assertEqual(
            _rule_result(Restriction.ALIGNED_OWNERSHIP, ctx).allowed_splits[rows],
            frozenset({1, 2, 4, 8}),
        )
        # One row segment remains unrestricted, including a one-core matmul.
        ctx.op = op
        ctx.input_tds[0] = _tensor_dep(
            "lhs",
            (8, 64),
            (rows, k),
            element_arrangement=ElementArrangement.FP32_TO_DL16,
        )
        self.assertNotIn(
            rows, _rule_result(Restriction.ALIGNED_OWNERSHIP, ctx).allowed_splits
        )


class TestWorkDivisionSplitLegality(unittest.TestCase):
    def test_cpu_computed_buffer_is_not_constrained(self):
        op = _computed_buffer((8,), name="cpu_buf")
        op.layout = FixedLayout("cpu", torch.float16, [8], [1])
        self.assertTrue(work_division_splits_are_legal(op, {}))

    def test_symbol_keyed_splits_obey_allowed_domain(self):
        x = _isym("x")
        op = _computed_buffer((8,), name="domain")
        output_td = _tensor_dep("domain", (8,), (x,))
        rw = MagicMock(writes=[output_td.dep], reads=[])
        with (
            patch(
                "torch_spyre._inductor.work_division.iteration_space_from_op",
                return_value={x: 8},
            ),
            patch(
                "torch_spyre._inductor.work_division.op_read_writes", return_value=rw
            ),
            patch(
                "torch_spyre._inductor.work_division.get_mem_deps_from_rw",
                return_value=[],
            ),
            patch(
                "torch_spyre._inductor.work_division.collect_tensor_deps",
                return_value=([], output_td),
            ),
            patch(
                "torch_spyre._inductor.work_division.adjust_it_space_for_sticks",
                return_value=({x: 8}, {}),
            ),
            patch(
                "torch_spyre._inductor.work_division.constraints_for_op",
                return_value=ConstraintResult(allowed_splits={x: frozenset({2})}),
            ),
        ):
            self.assertTrue(work_division_splits_are_legal(op, {x: 2}))
            self.assertFalse(work_division_splits_are_legal(op, {x: 1}))

    def test_rejects_two_split_reduction_axes(self):
        o, r0, r1 = (_isym(name) for name in ("o", "r0", "r1"))
        op = _computed_buffer((8,), name="two_reductions")
        output_td = _tensor_dep("two_reductions", (8,), (o,))
        rw = MagicMock(writes=[output_td.dep], reads=[])
        with (
            patch(
                "torch_spyre._inductor.work_division.iteration_space_from_op",
                return_value={o: 8, r0: 8, r1: 8},
            ),
            patch(
                "torch_spyre._inductor.work_division.op_read_writes", return_value=rw
            ),
            patch(
                "torch_spyre._inductor.work_division.get_mem_deps_from_rw",
                return_value=[],
            ),
            patch(
                "torch_spyre._inductor.work_division.collect_tensor_deps",
                return_value=([], output_td),
            ),
            patch(
                "torch_spyre._inductor.work_division.adjust_it_space_for_sticks",
                return_value=({o: 8, r0: 8, r1: 8}, {}),
            ),
            patch(
                "torch_spyre._inductor.work_division.constraints_for_op",
                return_value=ConstraintResult(),
            ),
        ):
            self.assertFalse(work_division_splits_are_legal(op, {r0: 2, r1: 2}))

    def test_uses_input_layout_override_for_qfp8wt_constraint(self):
        b, m, n = _isym("b"), _isym("m"), _isym("n")
        op = _computed_buffer((4, 8, 128), name="override_output")
        output_dep = MemoryDep(
            "override_output", b * 1024 + m * 128 + n, (b, m, n), (4, 8, 128)
        )
        kernel_dep = MemoryDep(
            "override_kernel", b * 1024 + n * 8 + m, (b, n, m), (4, 128, 8)
        )
        raw_args = [
            SchedNodeArg(
                MemoryDep(
                    "override_input", b * 1024 + m * 128 + n, (b, m, n), (4, 8, 128)
                ),
                _fixed_tiled_layout((4, 8, 128)),
            ),
            SchedNodeArg(kernel_dep, _fixed_tiled_layout((4, 128, 8))),
        ]
        override_layout = _fixed_tiled_layout(
            (4, 128, 8), element_arrangement=ElementArrangement.QFP8WT
        )
        constrained_var = next(
            iter(TensorDep(kernel_dep, override_layout).device_coords[-2].free_symbols)
        )
        op._input_layout_overrides = {"override_kernel": override_layout}
        rw = MagicMock(writes=[output_dep], reads=[raw_args[0].dep, kernel_dep])

        with (
            patch(
                "torch_spyre._inductor.work_division.iteration_space_from_op",
                return_value={b: 4, m: 8, n: 128},
            ),
            patch(
                "torch_spyre._inductor.work_division.op_read_writes", return_value=rw
            ),
            patch(
                "torch_spyre._inductor.work_division.get_mem_deps_from_rw",
                return_value=raw_args,
            ),
            patch(
                "torch_spyre._inductor.work_division.adjust_it_space_for_sticks",
                return_value=({b: 4, m: 8, n: 128}, {}),
            ),
        ):
            self.assertFalse(work_division_splits_are_legal(op, {constrained_var: 2}))
            del op._input_layout_overrides
            self.assertTrue(work_division_splits_are_legal(op, {constrained_var: 2}))


class TestKeepByIndexConstraints(unittest.TestCase):
    # A keep_by_index node's ``write_index_syms`` is derived where it is made.
    _RW_TARGET = "torch_spyre._inductor.optimizer.nodes.op_read_writes"

    def test_k_is_minimally_split_and_search_axis_is_unsplit(self):
        batch, search, k = (_isym(name) for name in ("batch", "search", "k"))
        op = _computed_buffer(
            (8, 64), name="keep_by_index", reduction_type="keepbyindex"
        )
        output_td = _tensor_dep("keep_by_index", (8, 64), (batch, search))
        ctx = _make_context(
            op,
            output_td,
            input_tds=[
                _tensor_dep("values", (8, 64), (batch, search)),
                _tensor_dep("indices", (8, 8), (batch, k)),
            ],
            it_space={batch: 8, search: 64, k: 8},
            reduction_vars=(k,),
        )
        rw = MagicMock(writes=[output_td.dep])

        with patch(self._RW_TARGET, return_value=rw):
            self.assertIs(type(rules_module.node_for_op(op)), KeepByIndexNode)
            k_result = _rule_result(Restriction.KEEP_BY_INDEX_K_SPLIT, ctx)
            search_result = _rule_result(Restriction.KEEP_BY_INDEX_SEARCH_UNSPLIT, ctx)

        self.assertEqual(k_result.allowed_splits, {k: frozenset({2})})
        self.assertEqual(search_result.allowed_splits, {search: frozenset({1})})

    def test_k_with_no_legal_split_raises_as_before(self):
        search, k = _isym("search"), _isym("k")
        op = _computed_buffer((64,), name="keep_by_index", reduction_type="keepbyindex")
        output_td = _tensor_dep("keep_by_index", (64,), (search,))
        ctx = _make_context(
            op,
            output_td,
            input_tds=[
                _tensor_dep("values", (64,), (search,)),
                _tensor_dep("indices", (37,), (k,)),
            ],
            it_space={search: 64, k: 37},
            reduction_vars=(k,),
        )
        with (
            patch(self._RW_TARGET, return_value=MagicMock(writes=[output_td.dep])),
            self.assertRaisesRegex(
                Unsupported, r"keep_by_index\(k=37\): no divisor within"
            ),
        ):
            _rule_result(Restriction.KEEP_BY_INDEX_K_SPLIT, ctx)

    def test_an_op_that_writes_nothing_has_no_k_rule(self):
        node = KeepByIndexNode(name="keep_by_index", size=0, uses=[])
        ctx = _make_context(
            _computed_buffer((64,), name="keep_by_index", reduction_type="keepbyindex"),
            _tensor_dep("keep_by_index", (64,), (_isym("search"),)),
        )
        result = rules_module.splits_while_stuck(
            node, Restriction.KEEP_BY_INDEX_K_SPLIT, ctx
        )[1]
        self.assertEqual(result.allowed_splits, {})

    def test_only_one_search_axis_is_pinned_when_indices_broadcast_batch(self):
        batch, search, k = (_isym(name) for name in ("batch", "search", "k"))
        op = _computed_buffer(
            (8, 64), name="keep_by_index", reduction_type="keepbyindex"
        )
        output_td = _tensor_dep("keep_by_index", (8, 64), (batch, search))
        ctx = _make_context(
            op,
            output_td,
            input_tds=[
                _tensor_dep("values", (8, 64), (batch, search)),
                _tensor_dep("indices", (8,), (k,)),
            ],
            it_space={batch: 8, search: 64, k: 8},
            reduction_vars=(k,),
        )
        rw = MagicMock(writes=[output_td.dep])

        with patch(self._RW_TARGET, return_value=rw):
            result = _rule_result(Restriction.KEEP_BY_INDEX_SEARCH_UNSPLIT, ctx)

        self.assertEqual(result.allowed_splits, {batch: frozenset({1})})


class TestKeepByIndexSearchAdjacentUnsplit(unittest.TestCase):
    """A multi-stick search axis blocks the output dim laid out just outside it."""

    def _blocked(self, search_extent, stick_vars):
        batch, search, k = (_isym(name) for name in ("batch", "search", "k"))
        op = _computed_buffer(
            (8, search_extent), name="keep_adjacent", reduction_type="keepbyindex"
        )
        output_td = _tensor_dep("keep_adjacent", (8, search_extent), (batch, search))
        ctx = _make_context(
            op,
            output_td,
            input_tds=[
                _tensor_dep("values", (8, search_extent), (batch, search)),
                _tensor_dep("indices", (8, 8), (batch, k)),
            ],
            it_space={batch: 8, search: search_extent, k: 8},
            stick_vars={search: v for v in stick_vars},
            reduction_vars=(k,),
        )
        rw = MagicMock(writes=[output_td.dep])
        with patch(TestKeepByIndexConstraints._RW_TARGET, return_value=rw):
            result = _rule_result(Restriction.KEEP_BY_INDEX_ADJACENT_UNSPLIT, ctx)
        return batch, result.blocked

    def test_the_dim_enclosing_a_multi_stick_search_axis_is_blocked(self):
        batch, blocked = self._blocked(256, [64])
        self.assertEqual(blocked, {batch})

    def test_a_single_stick_search_axis_blocks_nothing(self):
        _, blocked = self._blocked(64, [64])
        self.assertEqual(blocked, set())

    def test_a_search_axis_that_is_no_stick_dim_blocks_conservatively(self):
        batch, blocked = self._blocked(256, [])
        self.assertEqual(blocked, {batch})

    def test_a_plain_reduction_does_not_carry_the_rule(self):
        m, k = _isym("m"), _isym("k")
        op = _computed_buffer((8,), name="plain", reduction_type="sum")
        ctx = _make_context(
            op,
            _tensor_dep("plain", (8,), (m,)),
            input_tds=[
                _tensor_dep("a", (8, 256), (m, k)),
                _tensor_dep("b", (8, 8), (m, k)),
            ],
            it_space={m: 8, k: 256},
            reduction_vars=(k,),
        )
        result = _rule_result(Restriction.KEEP_BY_INDEX_ADJACENT_UNSPLIT, ctx)
        self.assertEqual(result.blocked, set())


class TestCostModelConstraints(unittest.TestCase):
    def test_restricted_batch_dim_stays_unsplit(self):
        batch, m, n, k = (_isym(name) for name in ("batch", "m", "n", "k"))
        op = _computed_buffer(
            (4, 64, 256),
            name="matmul_out",
            reduction_type="batchmatmul",
            reduction_ranges=(128,),
        )
        output_td = _tensor_dep("matmul_out", (4, 64, 256), (batch, m, n))
        input_tds = [
            _tensor_dep("lhs", (4, 64, 128), (batch, m, k)),
            _tensor_dep("rhs", (4, 128, 256), (batch, k, n)),
        ]
        it_space = {batch: 4, m: 64, n: 4, k: 2}

        def prefer_batch_split(batch_axis, *_args, **_kwargs):
            return 0 if batch_axis[1] > 1 else 1

        with patch(
            "torch_spyre._inductor.work_division._matmul_split_cost",
            side_effect=prefer_batch_split,
        ):
            unrestricted = _cost_model_matmul_planner(
                op,
                {sym: 1 for sym in it_space},
                it_space,
                output_td,
                {n: 64, k: 64},
                {},
                32,
                input_tds,
                set(),
                {},
            )
            restricted = _cost_model_matmul_planner(
                op,
                {sym: 1 for sym in it_space},
                it_space,
                output_td,
                {n: 64, k: 64},
                {},
                32,
                input_tds,
                {batch},
                {},
            )

        self.assertGreater(unrestricted[batch], 1)
        self.assertEqual(restricted[batch], 1)

    def test_fp8_cost_model_uses_correct_elems_per_stick(self):
        """#4466: N_e/K_e must come from the FP8 operand's stick (128
        elems/stick), not the FP16 output's (64) -- else they're halved."""
        m, n, k = (_isym(name) for name in ("m", "n", "k"))
        op = _computed_buffer(
            (8, 12800),
            name="scaled_mm_out",
            reduction_type=BATCH_MATMUL_FP8_OP,
            reduction_ranges=(4096,),
        )
        output_td = _tensor_dep("scaled_mm_out", (8, 12800), (m, n))
        input_tds = [
            _tensor_dep(
                "act",
                (8, 4096),
                (m, k),
                element_arrangement=ElementArrangement.QFP8CH,
                dtype=torch.float8_e4m3fn,
            ),
            _tensor_dep(
                "weight",
                (4096, 12800),
                (k, n),
                element_arrangement=ElementArrangement.QFP8WT,
                dtype=torch.float8_e4m3fn,
            ),
        ]
        it_space = {m: 8, n: 12800, k: 4096}
        it_space_adjusted, stick_vars = adjust_it_space_for_sticks(
            it_space, input_tds + [output_td]
        )

        captured = {}

        def capture_axes(_b_axis, _m_axis, n_axis, k_axis, *_args, **_kwargs):
            captured["N_e"] = n_axis[0]
            captured["K_e"] = k_axis[0]
            return 1.0

        with patch(
            "torch_spyre._inductor.work_division._matmul_split_cost",
            side_effect=capture_axes,
        ):
            _cost_model_matmul_planner(
                op,
                {sym: 1 for sym in it_space_adjusted},
                it_space_adjusted,
                output_td,
                stick_vars,
                {},
                32,
                input_tds,
                set(),
                {},
            )

        self.assertEqual(captured["N_e"], 12800)
        self.assertEqual(captured["K_e"], 4096)

    def test_fp8_matmul_split_cost_uses_correct_byte_width(self):
        """#4465: activation/weight bytes must come from their own FP8
        elems_per_stick (1 byte/elem), not the flat fp16 _DTYPE_BYTES (2)."""
        m, n, k = (_isym(name) for name in ("m", "n", "k"))
        op = _computed_buffer(
            (8, 12800),
            name="scaled_mm_out",
            reduction_type=BATCH_MATMUL_FP8_OP,
            reduction_ranges=(4096,),
        )
        output_td = _tensor_dep("scaled_mm_out", (8, 12800), (m, n))
        input_tds = [
            _tensor_dep(
                "act",
                (8, 4096),
                (m, k),
                element_arrangement=ElementArrangement.QFP8CH,
                dtype=torch.float8_e4m3fn,
            ),
            _tensor_dep(
                "weight",
                (4096, 12800),
                (k, n),
                element_arrangement=ElementArrangement.QFP8WT,
                dtype=torch.float8_e4m3fn,
            ),
        ]
        it_space_adjusted = {m: 8, n: 100, k: 32}

        captured = {}

        def capture_bytes(_b_axis, _m_axis, _n_axis, _k_axis, *_args, **kwargs):
            captured["operand_bytes"] = kwargs.get("operand_bytes")
            captured["output_bytes"] = kwargs.get("output_bytes")
            return 1.0

        with patch(
            "torch_spyre._inductor.work_division._matmul_split_cost",
            side_effect=capture_bytes,
        ):
            _cost_model_matmul_planner(
                op,
                {sym: 1 for sym in it_space_adjusted},
                it_space_adjusted,
                output_td,
                {n: 128},
                {},
                32,
                input_tds,
                set(),
                {},
            )

        # Layer 1: planner must derive+pass these; reverted -> None != 1.0/2.0.
        self.assertEqual(captured["operand_bytes"], 1.0)
        self.assertEqual(captured["output_bytes"], 2.0)

        # Layer 2: old no-kwargs callers (e.g. cost_model.py) keep the flat default.
        # M = 64 stays outside the small-M decode scope, where an fp16 weight's
        # HBM time is the measured delivery (_decode_weight_delivery_us) instead.
        B, M, K, N = 1, 8, 4096, 12800
        sm, sn, sk = 4, 8, 1  # fanout_split=max(sm,sn)=8 keeps cohort_penalty == 1.0
        M_FLAT = 64
        legacy_cost_with_hbm = _matmul_split_cost(
            (B, 1),
            (M_FLAT, sm),
            (N, sn),
            (K, sk),
            32,
            shared_weight=True,
        )
        legacy_cost_without_hbm = _matmul_split_cost(
            (B, 1),
            (M_FLAT, sm),
            (N, sn),
            (K, sk),
            32,
            shared_weight=True,
            include_hbm=False,
        )
        legacy_bytes_total = (
            (legacy_cost_with_hbm - legacy_cost_without_hbm) * _HBM_BW_GBS * 1000
        )
        self.assertAlmostEqual(legacy_bytes_total, 107_020_288, delta=1.0)

        # Layer 3: the real (unmocked) function, given correct fp8 byte widths,
        # must itself compute the correct bytes_total.
        shared_cost_with_hbm = _matmul_split_cost(
            (B, 1),
            (M, sm),
            (N, sn),
            (K, sk),
            32,
            shared_weight=True,
            operand_bytes=1.0,
            output_bytes=2.0,
        )
        shared_cost_without_hbm = _matmul_split_cost(
            (B, 1),
            (M, sm),
            (N, sn),
            (K, sk),
            32,
            shared_weight=True,
            include_hbm=False,
            operand_bytes=1.0,
            output_bytes=2.0,
        )
        shared_bytes_total = (
            (shared_cost_with_hbm - shared_cost_without_hbm) * _HBM_BW_GBS * 1000
        )
        self.assertAlmostEqual(shared_bytes_total, 52_666_368, delta=1.0)

        # Separate-batched-weight branch (weight_batches=B, not 1): B=2,
        # M=8, K=4096, N=12800. fanout_split = n (shared_weight=False), so
        # n=8 again keeps cohort_penalty == 1.0.
        B2, M2, K2, N2 = 2, 8, 4096, 12800
        m2, n2, k2 = 1, 8, 1
        separate_cost_with_hbm = _matmul_split_cost(
            (B2, 1),
            (M2, m2),
            (N2, n2),
            (K2, k2),
            32,
            shared_weight=False,
            operand_bytes=1.0,
            output_bytes=2.0,
        )
        separate_cost_without_hbm = _matmul_split_cost(
            (B2, 1),
            (M2, m2),
            (N2, n2),
            (K2, k2),
            32,
            shared_weight=False,
            include_hbm=False,
            operand_bytes=1.0,
            output_bytes=2.0,
        )
        separate_bytes_total = (
            (separate_cost_with_hbm - separate_cost_without_hbm) * _HBM_BW_GBS * 1000
        )
        # weight_batches=B2=2 (not shared): (B2*M2*K2 + B2*K2*N2)*1 + B2*M2*N2*2
        self.assertAlmostEqual(separate_bytes_total, 105_332_736, delta=1.0)


def _rule_result(flag, ctx):
    """What rule ``flag`` answers for ``ctx.op``'s graph object in ``ctx``."""
    return rules_module.splits_while_stuck(rules_module.node_for_op(ctx.op), flag, ctx)[
        1
    ]


class TestCoordinateMaskBlockedVars(unittest.TestCase):
    """PADDED_REDUCTION_UNSPLIT only reads reduction_vars/stick_vars/it_space,
    so output_td/op are irrelevant here and stand in with a placeholder."""

    _PLACEHOLDER_OP = _computed_buffer((128,), name="placeholder_buf")
    _PLACEHOLDER_TD = _tensor_dep("placeholder_buf", (128,), (_isym("_placeholder"),))

    def _blocked(self, it_space, stick_vars, reduction_vars):
        ctx = _make_context(
            self._PLACEHOLDER_OP,
            self._PLACEHOLDER_TD,
            it_space=it_space,
            stick_vars=stick_vars,
            reduction_vars=reduction_vars,
        )
        return _rule_result(Restriction.PADDED_REDUCTION_UNSPLIT, ctx).blocked

    def test_padded_stick_aligned_reduction_dim_is_blocked(self):
        r0 = _isym("r0")
        self.assertEqual(self._blocked({r0: 10}, {r0: 64}, [r0]), {r0})

    def test_stick_aligned_reduction_dim_is_not_blocked(self):
        r0 = _isym("r0")
        self.assertEqual(self._blocked({r0: 128}, {r0: 64}, [r0]), set())

    def test_non_stick_var_is_not_blocked(self):
        r0 = _isym("r0")
        self.assertEqual(self._blocked({r0: 10}, {}, [r0]), set())

    def test_every_kernel_class_carries_the_rule(self):
        """The old function judged every op the pass divides, a pre-inserted
        restickify included; an op with no kernel carries no rule."""
        flag = Restriction.PADDED_REDUCTION_UNSPLIT
        factory = OpFactory(SPYRE_V1)
        node = factory.make(self._PLACEHOLDER_OP)
        self.assertIs(type(node), PointwiseNode)
        for flag in (flag, Restriction.QFP8WT_UNSPLIT):
            self.assertIn(flag, ComputeNode.RESTRICTIONS)
            self.assertIn(flag, Restickify.RESTRICTIONS)
            self.assertNotIn(flag, OpaqueNode.RESTRICTIONS)

    def test_conflict_names_the_rule_as_before(self):
        """The error a conflict raises names the rule as the old function did."""
        r0 = _isym("r0")
        ctx = _make_context(
            self._PLACEHOLDER_OP,
            self._PLACEHOLDER_TD,
            it_space={r0: 10},
            stick_vars={r0: 64},
            reduction_vars=[r0],
            committed_splits={r0: 2},
        )
        with self.assertRaisesRegex(
            Unsupported, r"blocked dim.*\(coordinate_mask_blocked_vars\)"
        ):
            _constraints(ctx)


class TestConvSpatialBlockedVars(unittest.TestCase):
    # A windowed node's strided spatial vars are derived where it is made.
    _PATCH_TARGET = "torch_spyre._inductor.optimizer.nodes.op_read_writes"
    _PLACEHOLDER_TD = _tensor_dep("conv_placeholder", (128,), (_isym("_conv"),))

    def _context(self, stride):
        mb, out, i, j = (_isym(name) for name in ("mb", "out", "i", "j"))
        op = _computed_buffer(
            (2, 3, 8, 16), name="strided_conv", reduction_type=CONV2D_FWD_OP
        )
        op.data.op_info = {
            "conv_params": {"stride_i": stride[0], "stride_j": stride[1]}
        }
        return (
            _make_context(
                op,
                self._PLACEHOLDER_TD,
                it_space={mb: 2, out: 3, i: 8, j: 16},
            ),
            i,
            j,
        )

    def _blocked(self, ctx, i, j):
        """Run the constraint against the (mb, out, i, j) output write ranges."""
        rw = MagicMock()
        # Inductor stores ranges in OrderedSet, which does not support slices.
        rw.writes = [MagicMock(ranges=(_isym("mb"), _isym("out"), i, j))]
        with patch(self._PATCH_TARGET, return_value=rw):
            return _rule_result(Restriction.STRIDED_SPATIAL_UNSPLIT, ctx).blocked

    def test_blocks_spatial_dims_for_strided_conv(self):
        ctx, i, j = self._context((2, 1))
        self.assertEqual(self._blocked(ctx, i, j), {i, j})

    def test_allows_spatial_dims_for_unstrided_conv(self):
        # An unstrided conv splits spatially per-core, so nothing is blocked --
        # including a collapsed (kernel-extent-1) axis, whose split is correct
        # (see conv_spatial_blocked_vars).
        ctx, i, j = self._context((1, 1))
        self.assertEqual(self._blocked(ctx, i, j), set())

    def test_split_allowed_by_config_reads_no_write(self):
        # With spatial splits allowed the rule returns before it reads the
        # write, so a write it could not read raises nothing, as before.
        ctx, _, _ = self._context((2, 1))
        with (
            patch(self._PATCH_TARGET, side_effect=AssertionError("read")),
            patch.object(rules_module.config, "disable_conv2d_spatial_split", False),
        ):
            result = _rule_result(Restriction.STRIDED_SPATIAL_UNSPLIT, ctx)
        self.assertEqual(result.blocked, set())

    def test_span_commit_conflicting_with_spatial_block_raises_unsupported(self):
        ctx, i, j = self._context((2, 1))
        ctx.committed_splits = {i: 2}
        rw = MagicMock()
        rw.writes = [MagicMock(ranges=(_isym("mb"), _isym("out"), i, j))]
        with (
            patch(self._PATCH_TARGET, return_value=rw),
            self.assertRaisesRegex(Unsupported, "blocked dim"),
        ):
            _constraints(ctx)

    def test_blocked_spatial_dims_are_not_distributed(self):
        mb, out, i, j = (_isym(name) for name in ("mb", "out", "i", "j"))
        output_td = _tensor_dep("conv_out", (2, 32, 32, 32), (mb, out, i, j))
        splits, output_dims, _ = _default_split(
            _computed_buffer((2, 32, 32, 32), name="conv_out"),
            {mb: 2, out: 32, i: 32, j: 32},
            output_td,
            {},
            32,
            {i, j},
            {},
        )
        self.assertNotIn(i, output_dims)
        self.assertNotIn(j, output_dims)
        self.assertEqual(splits[i], 1)
        self.assertEqual(splits[j], 1)


class TestPoolBatchFirstPlanner(unittest.TestCase):
    """_pool_batch_first_planner post-mutates the default split of a pool."""

    _PATCH_TARGET = "torch_spyre._inductor.work_division.op_read_writes"

    def _plan(self, shape, splits, output_dims, reduction_type=AVGPOOL2D_OP):
        mb, out, i, j = (_isym(name) for name in ("mb", "out", "i", "j"))
        dims = {"mb": mb, "out": out, "i": i, "j": j}
        op = _computed_buffer(
            shape, name="pool", reduction_type=reduction_type, reduction_ranges=(8, 8)
        )
        write = MagicMock(spec=MemoryDep)
        write.ranges = {mb: shape[0], out: shape[1], i: shape[2], j: shape[3]}
        rw = MagicMock()
        rw.writes = [write]
        it_space = {mb: shape[0], out: shape[1], i: shape[2], j: shape[3]}
        splits = {dims[k]: v for k, v in splits.items()}
        output_dims = [dims[k] for k in output_dims]
        with patch(self._PATCH_TARGET, return_value=rw):
            got_splits, got_dims = _pool_batch_first_planner(
                op, splits, output_dims, [], it_space, {}, 32, {}
            )
        return got_splits, got_dims, dims

    def test_batch_moves_first_when_it_uses_as_many_cores(self):
        # 8x64x128x128 k8s8: output 16x16. The default spent the cores on rows
        # (i 16 x mb 2); batch-first keeps one image per core.
        splits, dims, d = self._plan(
            (8, 64, 16, 16), {"i": 16, "mb": 2}, ["i", "j", "mb"]
        )
        self.assertIs(dims[0], d["mb"])
        self.assertEqual(splits[d["mb"]], 8)
        self.assertEqual(math.prod(splits.values()), 32)

    def test_batch_already_first_is_unchanged(self):
        default = {"mb": 8, "i": 4}
        splits, dims, d = self._plan((8, 64, 16, 16), default, ["mb", "i", "j"])
        self.assertEqual(dims, [d["mb"], d["i"], d["j"]])
        self.assertEqual(splits, {d["mb"]: 8, d["i"]: 4})

    def test_batch_of_one_is_unchanged(self):
        splits, dims, d = self._plan(
            (1, 64, 16, 16), {"i": 16, "j": 2}, ["i", "j", "mb"]
        )
        self.assertEqual(dims, [d["i"], d["j"], d["mb"]])
        self.assertEqual(splits, {d["i"]: 16, d["j"]: 2})

    def test_unconcretizable_batch_is_unchanged(self):
        with patch(
            "torch_spyre._inductor.work_division.concretize_expr",
            side_effect=TypeError("dynamic"),
        ):
            splits, dims, d = self._plan(
                (8, 64, 16, 16), {"i": 16, "mb": 2}, ["i", "j", "mb"]
            )
        self.assertEqual(dims, [d["i"], d["j"], d["mb"]])
        self.assertEqual(splits, {d["i"]: 16, d["mb"]: 2})

    def test_non_pool_is_unchanged(self):
        splits, dims, d = self._plan(
            (8, 64, 16, 16),
            {"i": 16, "mb": 2},
            ["i", "j", "mb"],
            reduction_type=BATCH_MATMUL_OP,
        )
        self.assertEqual(dims, [d["i"], d["j"], d["mb"]])
        self.assertEqual(splits, {d["i"]: 16, d["mb"]: 2})


class TestPaddedPoolSpatialBlockedVars(unittest.TestCase):
    """padded_pool_spatial_blocked_vars keeps padded output spatial dims whole,
    and fails closed when it cannot tell which write vars those are."""

    _PATCH_TARGET = "torch_spyre._inductor.optimizer.nodes.op_read_writes"
    _PLACEHOLDER_TD = _tensor_dep("pool_placeholder", (128,), (_isym("_pool"),))

    def _run(self, shape, pads, write_vars=None, writes=None):
        mb, out, i, j = (_isym(name) for name in ("mb", "out", "i", "j"))
        op = _computed_buffer(
            shape, name="pool", reduction_type=AVGPOOL2D_OP, reduction_ranges=(4, 4)
        )
        op.data.get_size.return_value = list(shape)
        op.data.op_info = {"pool_params": {"pad_h": pads[0], "pad_w": pads[1]}}
        if writes is None:
            write = MagicMock(spec=MemoryDep)
            names = dict(zip(("mb", "out", "i", "j"), (mb, out, i, j)))
            write.ranges = {
                names[n]: size
                for n, size in zip(("mb", "out", "i", "j"), shape)
                if write_vars is None and size > 1 or write_vars and n in write_vars
            }
            writes = [write]
        rw = MagicMock()
        rw.writes = writes
        ctx = _make_context(
            op, self._PLACEHOLDER_TD, it_space={mb: shape[0], out: shape[1]}
        )
        with patch(self._PATCH_TARGET, return_value=rw):
            return _rule_result(Restriction.PADDED_POOL_SPATIAL, ctx), i, j

    def test_blocks_only_padded_axes(self):
        result, i, j = self._run((2, 64, 8, 8), (1, 0))
        self.assertEqual(result.blocked, {i})
        result, i, j = self._run((2, 64, 8, 8), (1, 1))
        self.assertEqual(result.blocked, {i, j})

    def test_unpadded_pool_is_unconstrained(self):
        result, _, _ = self._run((2, 64, 8, 8), (0, 0))
        self.assertEqual(result.blocked, set())

    def test_backend_split_support_keeps_more_outputs_than_the_pad(self):
        with patch.object(rules_module.config, "pool_padded_spatial_split", True):
            result, i, _ = self._run((2, 64, 8, 8), (2, 0))
        self.assertEqual(result.blocked, set())
        self.assertEqual(result.allowed_splits, {i: frozenset({1, 2})})

    def test_size_one_padded_axis_has_nothing_to_block(self):
        # H_out == 1 squeezes its var out; only W is blocked.
        result, i, j = self._run((2, 64, 1, 8), (1, 1))
        self.assertEqual(result.blocked, {j})

    def test_non_memorydep_write_fails_closed(self):
        with self.assertRaisesRegex(Unsupported, "cannot identify"):
            self._run((2, 64, 8, 8), (1, 1), writes=[MagicMock()])

    def test_var_count_mismatch_fails_closed(self):
        with self.assertRaisesRegex(Unsupported, "cannot identify"):
            self._run((2, 64, 8, 8), (1, 1), write_vars=("mb", "out", "i"))

    def test_symbolic_size_fails_closed(self):
        with (
            patch(
                "torch_spyre._inductor.optimizer.nodes.concretize_expr",
                side_effect=TypeError("dynamic"),
            ),
            self.assertRaisesRegex(Unsupported, "symbolic output size"),
        ):
            self._run((2, 64, 8, 8), (1, 1))


class TestPaddedConvSpatialBlockedVars(unittest.TestCase):
    """padded_conv_spatial_blocked_vars keeps a padded depthwise conv's channel
    and padded spatial dims whole, and fails closed when it cannot tell which
    write vars those are."""

    _PATCH_TARGET = "torch_spyre._inductor.optimizer.nodes.op_read_writes"
    _PLACEHOLDER_TD = _tensor_dep("conv_placeholder", (128,), (_isym("_conv"),))
    _NAMES = ("mb", "out", "i", "j")

    def _run(self, shape, pads, write_vars=None, writes=None, op=DEPTHWISE_CONV2D_OP):
        # A rank-3 (conv1d) output is [N, C, W_out]: its last var is the width.
        names = self._NAMES if len(shape) == 4 else ("mb", "out", "j")
        syms = {n: _isym(n) for n in names}
        conv = _computed_buffer(
            shape, name="dwconv", reduction_type=op, reduction_ranges=(3, 3)
        )
        conv.data.get_size.return_value = list(shape)
        conv.data.op_info = {"conv_params": {"pad_i": pads[0], "pad_j": pads[1]}}
        if writes is None:
            write = MagicMock(spec=MemoryDep)
            if write_vars is None:
                write_vars = [n for n, size in zip(names, shape) if size > 1]
            write.ranges = {syms[n]: dict(zip(names, shape))[n] for n in write_vars}
            writes = [write]
        rw = MagicMock()
        rw.writes = writes
        ctx = _make_context(conv, self._PLACEHOLDER_TD, it_space={})
        with patch(self._PATCH_TARGET, return_value=rw):
            return _rule_result(Restriction.PADDED_CONV_SPATIAL, ctx), syms

    def test_conv2d_blocks_channel_and_padded_axes(self):
        result, s = self._run((2, 128, 8, 8), (1, 1))
        self.assertEqual(result.blocked, {s["out"], s["i"], s["j"]})
        result, s = self._run((2, 128, 8, 8), (0, 1))
        self.assertEqual(result.blocked, {s["out"], s["j"]})

    def test_conv1d_blocks_channel_and_width(self):
        result, s = self._run((1, 128, 128), (0, 1))
        self.assertEqual(result.blocked, {s["out"], s["j"]})

    def test_unpadded_conv_is_unconstrained(self):
        result, _ = self._run((2, 128, 8, 8), (0, 0))
        self.assertEqual(result.blocked, set())

    def test_non_depthwise_op_is_unconstrained(self):
        result, _ = self._run((2, 128, 8, 8), (1, 1), op=CONV2D_FWD_OP)
        self.assertEqual(result.blocked, set())

    def test_size_one_dims_have_nothing_to_block(self):
        # One channel and H_out == 1 squeeze their vars out; only W is blocked.
        result, s = self._run((2, 1, 1, 8), (1, 1))
        self.assertEqual(result.blocked, {s["j"]})

    def test_non_memorydep_write_fails_closed(self):
        with self.assertRaisesRegex(Unsupported, "cannot identify"):
            self._run((2, 128, 8, 8), (1, 1), writes=[MagicMock()])

    def test_var_count_mismatch_fails_closed(self):
        with self.assertRaisesRegex(Unsupported, "cannot identify"):
            self._run((2, 128, 8, 8), (1, 1), write_vars=("mb", "out", "i"))

    def test_symbolic_size_fails_closed(self):
        with (
            patch(
                "torch_spyre._inductor.optimizer.nodes.concretize_expr",
                side_effect=TypeError("dynamic"),
            ),
            self.assertRaisesRegex(Unsupported, "symbolic output size"),
        ):
            self._run((2, 128, 8, 8), (1, 1))


class TestFinalMappingConstraints(unittest.TestCase):
    _PLACEHOLDER_TD = _tensor_dep("mapping_placeholder", (128,), (_isym("_mapping"),))

    def test_pool_window_dims_are_unsplit(self):
        ki, kj = (_isym(name) for name in ("ki", "kj"))
        op = _computed_buffer(
            (8,),
            name="pool",
            reduction_type=AVGPOOL2D_OP,
            reduction_ranges=(3, 3),
        )
        self.assertIs(type(rules_module.node_for_op(op)), WindowedReductionNode)
        result = _rule_result(
            Restriction.REDUCTION_WINDOW_UNSPLIT,
            _make_context(
                op,
                self._PLACEHOLDER_TD,
                reduction_vars=[ki, kj],
            ),
        )

        self.assertEqual(result.blocked, {ki, kj})

    def test_conv_only_blocks_nontrivial_kernel_dims(self):
        channel, ki, _kj = (_isym(name) for name in ("channel", "ki", "kj"))
        op = _computed_buffer(
            (8,),
            name="conv",
            reduction_type=CONV2D_FWD_OP,
            reduction_ranges=(64, 3, 1),
        )
        op.data.op_info = {"conv_params": {"kernel_h": 3, "kernel_w": 1}}
        result = _rule_result(
            Restriction.REDUCTION_WINDOW_UNSPLIT,
            _make_context(
                op,
                self._PLACEHOLDER_TD,
                reduction_vars=[channel, ki],
            ),
        )

        self.assertEqual(result.blocked, {ki})

    def test_conv_spatial_and_window_blocks_compose(self):
        mb, out, i, j, channel, ki = (
            _isym(name) for name in ("mb", "out", "i", "j", "channel", "ki")
        )
        op = _computed_buffer(
            (2, 3, 8, 16),
            name="strided_windowed_conv",
            reduction_type=CONV2D_FWD_OP,
            reduction_ranges=(64, 3),
        )
        op.data.op_info = {
            "conv_params": {
                "stride_i": 2,
                "stride_j": 1,
                "kernel_h": 3,
                "kernel_w": 1,
            }
        }
        ctx = _make_context(
            op,
            self._PLACEHOLDER_TD,
            it_space={mb: 2, out: 3, i: 8, j: 16, channel: 64, ki: 3},
            reduction_vars=[channel, ki],
        )
        rw = MagicMock()
        rw.writes = [MagicMock(ranges=(mb, out, i, j))]

        with patch(TestConvSpatialBlockedVars._PATCH_TARGET, return_value=rw):
            result = _constraints(ctx)

        self.assertEqual(result.blocked, {i, j, ki})

    def test_window_block_conflicting_with_span_commit_raises_unsupported(self):
        ki, kj = (_isym(name) for name in ("ki", "kj"))
        op = _computed_buffer(
            (8,),
            name="pool_with_forced_window_split",
            reduction_type=AVGPOOL2D_OP,
            reduction_ranges=(3, 3),
        )
        ctx = _make_context(
            op,
            self._PLACEHOLDER_TD,
            reduction_vars=[ki, kj],
            committed_splits={ki: 2},
        )

        with self.assertRaisesRegex(Unsupported, "reduction_window_blocked_vars"):
            _constraints(ctx)

    def test_unaligned_restickify_stick_dim_is_unsplit(self):
        old_stick, new_stick = (_isym(name) for name in ("old_stick", "new_stick"))
        op = _computed_buffer((96,), name="restickify")
        input_td = MagicMock()
        input_td.device_coords = [
            sympy.floor(old_stick / 64),
            sympy.Mod(old_stick, 64),
        ]
        output_td = MagicMock()
        output_td.device_coords = [
            sympy.floor(new_stick / 64),
            sympy.Mod(new_stick, 64),
        ]
        self.assertIs(type(rules_module.node_for_op(op)), PointwiseNode)
        result = _rule_result(
            Restriction.RESTICKIFY_PADDING_UNSPLIT,
            _make_context(
                op,
                output_td,
                input_tds=[input_td],
                it_space={old_stick: 96, new_stick: 128},
                stick_vars={old_stick: 64, new_stick: 64},
            ),
        )

        self.assertEqual(result.blocked, {old_stick})

    def test_a_pinned_restickify_and_no_reduction_carry_the_padding_rule(self):
        """The old function judged every ir.Pointwise op, which a pre-inserted
        restickify is; a reduction or a scan never reached it."""
        flag = Restriction.RESTICKIFY_PADDING_UNSPLIT
        self.assertIn(flag, Restickify.RESTRICTIONS)
        self.assertIn(flag, PointwiseNode.RESTRICTIONS)
        for kind in (ScanNode, ReductionNode, MatmulNode, WindowedReductionNode):
            self.assertNotIn(flag, kind.RESTRICTIONS)


class TestDepthwiseConvWindowBlocked(unittest.TestCase):
    """End-to-end: a depthwise conv's kernel window must stay unsplit.

    SuperDSC rejects a ki/kj split for every conv, and the scheduler transport
    cannot even carry one to it: the depthwise input read indexes the output
    position (window offsets live in conv_params), so a window split has no
    read coefficient and is dropped. The work-division guard is what keeps the
    solver from pricing a plan that cannot run.
    """

    _X_SHAPE = (1, 64, 32, 32)
    _W_SHAPE = (64, 1, 3, 3)

    @staticmethod
    def _conv(x, w):
        return torch.conv2d(x, w, None, stride=(1, 1), groups=x.shape[1])

    def _inputs(self):
        """CPU inputs and their device copies, both with channel as the stick."""
        fp16 = get_device_dtype(torch.float16)
        x = torch.randn(self._X_SHAPE, dtype=torch.float16)
        w = torch.randn(self._W_SHAPE, dtype=torch.float16)
        x_dev = x.to(
            device_layout=SpyreTensorLayout(
                [32, 32, 1, 1, 64],
                [32, 1, 0, 65536, 1024],
                fp16,
                {(0,): 32, (1,): 32, (4,): 64},
            )
        )
        w_dev = w.to(
            device_layout=SpyreTensorLayout(
                [3, 3, 1, 1, 64],
                [1, 3, 0, 9, 9],
                fp16,
                {(0,): 3, (1,): 3, (4,): 64},
            )
        )
        return x, w, x_dev, w_dev

    _WINDOW = Restriction.REDUCTION_WINDOW_UNSPLIT

    def _compile_depthwise(self):
        """Compile and run the depthwise conv, recording each (ctx, result,
        kernel window) of the kernel-window rule on it. Returns the device
        output, the CPU reference, and the records."""
        captured = []
        real_window = rules_module.SPLIT_RULES[self._WINDOW]

        def window(node, ctx):
            result = real_window(node, ctx)
            if node.reduction_type == DEPTHWISE_CONV2D_OP:
                captured.append((ctx, result, self._kernel_window(node, ctx)))
            return result

        x, w, x_dev, w_dev = self._inputs()
        torch._dynamo.reset()
        with (
            fresh_cache(),
            patch.dict(rules_module.SPLIT_RULES, {self._WINDOW: window}),
        ):
            out = torch.compile(self._conv)(x_dev, w_dev).cpu()
        self.assertTrue(captured, "depthwise conv never reached work division")
        return out, self._conv(x, w), captured

    @staticmethod
    def _kernel_window(node, ctx):
        """The vars only the weight read indexes: the kernel window, read off
        the op of ``node`` in the graph being compiled."""
        op = V.graph.get_buffer(node.name)
        write_vars = op_read_writes(op).writes
        write_syms = set().union(*(d.index.free_symbols for d in write_vars))
        read_syms = set().union(
            *(d.index.free_symbols for d in op_read_writes(op).reads)
        )
        return {v for v in read_syms - write_syms if v in ctx.it_space}

    def test_blocks_exactly_the_kernel_window(self):
        out, ref, captured = self._compile_depthwise()
        for ctx, result, window in captured:
            self.assertEqual(sorted(int(ctx.it_space[v]) for v in window), [3, 3])
            self.assertEqual(result.blocked, window)
            # The channel stick dim sits first in reduction_vars (the output
            # stick is excluded from its coordinate vars) but is not reduced
            # over; a positional reduction_vars[:2] would block it and kh,
            # leaving kw free.
            channel = ctx.reduction_vars[0]
            self.assertNotIn(channel, window)
            self.assertNotIn(channel, result.blocked)
        torch.testing.assert_close(out, ref, atol=0.1, rtol=0.1)

    def test_unblocked_window_split_is_rejected_before_codegen(self):
        """What the guard prevents: permit (and force) a kh split, and the
        committed plan cannot be carried to codegen -- compilation now raises
        rather than silently dropping the split and running on fewer cores."""
        from torch._inductor.exc import InductorError

        forced = {}
        real_window = rules_module.SPLIT_RULES[self._WINDOW]

        def force_kh_split(node, ctx):
            if node.reduction_type != DEPTHWISE_CONV2D_OP:
                return real_window(node, ctx)
            kh = min(self._kernel_window(node, ctx), key=str)
            forced["kh"] = kh
            return ConstraintResult(allowed_splits={kh: frozenset({3})})

        _, _, x_dev, w_dev = self._inputs()
        torch._dynamo.reset()
        with (
            fresh_cache(),
            patch.dict(rules_module.SPLIT_RULES, {self._WINDOW: force_kh_split}),
            pytest.raises(
                InductorError,
                match="cannot be represented by the scheduler's "
                "coefficient-keyed transport",
            ),
        ):
            torch.compile(self._conv)(x_dev, w_dev).cpu()
        # The guard that forced the split ran, so this is the hazard the
        # finalize hard failure is defending against, not a vacuous pass.
        self.assertIn("kh", forced)


class TestApplySplitsRepresentabilityGate(unittest.TestCase):
    """apply_splits() is the gate the default greedy distributor, the
    cost-model matmul re-pricer, and user hints all commit a split through.
    Unlike WorkDivisionContext.is_legal / _apply_user_hint,
    the default distributor and the cost-model re-pricer never ask those
    checks (see TestDepthwiseConvWindowBlocked for the real-compile
    instance), so apply_splits must itself reject a split the scheduler's
    coefficient-keyed transport cannot carry losslessly, before ever
    committing it."""

    class _Op:
        """Lightweight stand-in: a real MemoryDep write/read pair, no real
        Inductor IR lowering needed. Mirrors
        test_it_space_splits.py::test_scheduler_transport_raises_on_collision's
        Op, extended with a Pointwise ``data`` so iteration_space_from_op (used
        by both apply_splits and commit_iteration_space_ownership) resolves on
        the real, unpatched code path."""

        def __init__(self, write_index, symbols, sizes):
            self.data = MagicMock(spec=Pointwise)
            write = MemoryDep("op_under_test", write_index, symbols, sizes)
            self._rw = type("ReadWrites", (), {"writes": [write], "reads": []})()

        def get_name(self):
            return "op_under_test"

        def get_read_writes(self):
            return self._rw

    def test_two_split_axes_sharing_a_coefficient_are_rejected(self):
        i0, i1 = _isym("i0"), _isym("i1")
        op = self._Op(8 * i0 + 8 * i1, (i0, i1), (8, 8))
        with self.assertRaisesRegex(
            Unsupported,
            "cannot be represented by the scheduler's coefficient-keyed transport",
        ):
            apply_splits(op, op_core_division(op, {i0: 2, i1: 4}))
        self.assertFalse(hasattr(op, "iteration_space_ownership"))

    def test_split_axis_colliding_with_an_unsplit_axis_is_rejected(self):
        """i1 is left unsplit (factor 1) in this candidate but has real
        extent (8, not 1): the decoder cannot distinguish it from i0's split
        by coefficient alone, so this must be rejected just as a split-split
        collision would be, not silently miscommitted."""
        i0, i1, i2 = _isym("i0"), _isym("i1"), _isym("i2")
        op = self._Op(8 * i0 + 8 * i1 + i2, (i0, i1, i2), (8, 8, 64))
        with self.assertRaisesRegex(
            Unsupported,
            "cannot be represented by the scheduler's coefficient-keyed transport",
        ):
            apply_splits(op, op_core_division(op, {i0: 4, i1: 1, i2: 1}))
        self.assertFalse(hasattr(op, "iteration_space_ownership"))

    def test_split_colliding_only_with_a_size1_axis_still_commits(self):
        """i1 is genuinely size-1 here (not merely unsplit): the decoder
        skips it unconditionally regardless of coefficient, so sharing i0's
        coefficient is not a real hazard and this split must still commit."""
        i0, i1, i2 = _isym("i0"), _isym("i1"), _isym("i2")
        op = self._Op(8 * i0 + 8 * i1 + i2, (i0, i1, i2), (8, 1, 64))
        apply_splits(op, op_core_division(op, {i0: 4, i1: 1, i2: 1}))
        self.assertEqual(
            op.iteration_space_ownership.work_slices, {i0: 4, i1: 1, i2: 1}
        )

    def test_representable_split_still_commits(self):
        i0, i1 = _isym("i0"), _isym("i1")
        op = self._Op(64 * i0 + i1, (i0, i1), (8, 64))
        apply_splits(op, op_core_division(op, {i0: 4, i1: 1}))
        self.assertEqual(op.iteration_space_ownership.work_slices, {i0: 4, i1: 1})


class TestOpCoreDivision(unittest.TestCase):
    """The split the work-division pass commits is a CoreDivision over the op's axes."""

    def test_a_split_over_axes_keeps_the_factors_above_one_in_axis_order(self):
        rows = Axis(sympy.Symbol("d0"), sympy.Integer(64))
        cols = Axis(sympy.Symbol("d1"), sympy.Integer(128))
        depth = Axis(sympy.Symbol("d2"), sympy.Integer(32), reduction=True)
        factors = {
            depth.symbol: 2,
            cols.symbol: 1,
            rows.symbol: 4,
            sympy.Symbol("x"): 1,
        }
        split = CoreDivision.over((rows, cols, depth), factors)
        self.assertEqual(split, CoreDivision(((rows, 4), (depth, 2))))
        self.assertEqual(split.by_symbol(), {rows.symbol: 4, depth.symbol: 2})
        self.assertEqual(CoreDivision.over((rows,), {}), CoreDivision())

    def test_a_factor_on_a_symbol_that_is_not_an_axis_is_rejected(self):
        rows = Axis(sympy.Symbol("d0"), sympy.Integer(64))
        with self.assertRaisesRegex(ValueError, r"unknown axes: \['x'\]"):
            CoreDivision.over((rows,), {sympy.Symbol("x"): 8})

    class _Reduction:
        """A reduction stand-in: the write ranges over i0, the read over i0 and r0."""

        def __init__(self):
            i0, r0 = _isym("i0"), _isym("r0")
            self.data = MagicMock(spec=Reduction)
            write = MemoryDep("op_under_test", 64 * i0, (i0,), (8,))
            read = MemoryDep("input", 64 * i0 + r0, (i0, r0), (8, 64))
            self._rw = type("ReadWrites", (), {"writes": [write], "reads": [read]})()

        def get_name(self):
            return "op_under_test"

        def get_read_writes(self):
            return self._rw

    def test_a_reduction_axis_is_one_absent_from_the_write_index(self):
        i0, r0 = _isym("i0"), _isym("r0")
        self.assertEqual(
            op_axes(self._Reduction()),
            (Axis(i0, sympy.Integer(8)), Axis(r0, sympy.Integer(64), reduction=True)),
        )

    def test_the_committed_ownership_reads_the_split(self):
        i0, r0 = _isym("i0"), _isym("r0")
        op = self._Reduction()
        apply_splits(op, op_core_division(op, {i0: 2, r0: 4}))
        self.assertEqual(op.iteration_space_ownership.work_slices, {i0: 2, r0: 4})


class TestQfp8wtConstraints(unittest.TestCase):
    def test_output_second_stick_coord_restricted_for_qfp8wt_output(self):
        b, m, n = _isym("b"), _isym("m"), _isym("n")
        op = _computed_buffer((4, 8, 128), name="qfp8_out")
        output_td = _tensor_dep(
            "qfp8_out",
            (4, 8, 128),
            (b, m, n),
            element_arrangement=ElementArrangement.QFP8WT,
        )
        ctx = _make_context(op, output_td, it_space={b: 4, m: 8, n: 128})
        result = _rule_result(Restriction.QFP8WT_UNSPLIT, ctx)
        restricted_vars = set(output_td.device_coords[-2].free_symbols)
        self.assertTrue(restricted_vars)
        for v in restricted_vars:
            self.assertEqual(result.allowed_splits[v], frozenset({1}))

    def test_all_dims_restricted_for_batched_qfp8wt_output(self):
        b, h, k, n = _isym("b"), _isym("h"), _isym("k"), _isym("n")
        op = _computed_buffer((2, 12, 128, 128), name="qfp8_out_4d")
        output_td = _tensor_dep(
            "qfp8_out_4d",
            (2, 12, 128, 128),
            (b, h, k, n),
            element_arrangement=ElementArrangement.QFP8WT,
        )
        ctx = _make_context(op, output_td, it_space={b: 2, h: 12, k: 128, n: 128})
        result = _rule_result(Restriction.QFP8WT_UNSPLIT, ctx)
        # A QFP8WT tensor with batch dims is not split along any dim.
        self.assertEqual(
            result.allowed_splits,
            {v: frozenset({1}) for v in (b, h, k, n)},
        )

    def test_standard_output_yields_no_pins(self):
        b, m, n = _isym("b"), _isym("m"), _isym("n")
        op = _computed_buffer((4, 8, 128), name="std_out")
        output_td = _tensor_dep("std_out", (4, 8, 128), (b, m, n))
        ctx = _make_context(op, output_td, it_space={b: 4, m: 8, n: 128})
        result = _rule_result(Restriction.QFP8WT_UNSPLIT, ctx)
        self.assertEqual(result.allowed_splits, {})

    def test_matmul_k_restricted_for_batchmatmulfp8_with_qfp8wt_kernel(self):
        from torch_spyre._inductor.constants import BATCH_MATMUL_FP8_OP

        b, m, n, k = _isym("b"), _isym("m"), _isym("n"), _isym("k")
        op = _computed_buffer(
            (4, 8, 128),
            name="mm_out",
            reduction_type=BATCH_MATMUL_FP8_OP,
            reduction_ranges=(64,),
        )
        output_td = _tensor_dep("mm_out", (4, 8, 128), (b, m, n))
        kernel_td = _tensor_dep(
            "kernel",
            (4, 128, 64),
            (b, n, k),
            element_arrangement=ElementArrangement.QFP8WT,
        )
        ctx = _make_context(
            op,
            output_td,
            input_tds=[
                _tensor_dep("act", (4, 8, 64), (b, m, k)),
                kernel_td,
            ],
            it_space={b: 4, m: 8, n: 128, k: 64},
            reduction_vars=[k],
        )
        self.assertIsInstance(rules_module.node_for_op(op), MatmulNode)
        result = _rule_result(Restriction.ENCODED_K_UNSPLIT, ctx)
        self.assertEqual(result.allowed_splits, {k: frozenset({1})})

    def test_matmul_k_unrestricted_for_plain_batchmatmul(self):
        from torch_spyre._inductor.constants import BATCH_MATMUL_OP

        b, m, n, k = _isym("b"), _isym("m"), _isym("n"), _isym("k")
        op = _computed_buffer(
            (4, 8, 128),
            name="mm_out2",
            reduction_type=BATCH_MATMUL_OP,
            reduction_ranges=(64,),
        )
        output_td = _tensor_dep("mm_out2", (4, 8, 128), (b, m, n))
        ctx = _make_context(
            op,
            output_td,
            input_tds=[
                _tensor_dep("act2", (4, 8, 64), (b, m, k)),
                _tensor_dep("kernel2", (4, 128, 64), (b, n, k)),
            ],
            it_space={b: 4, m: 8, n: 128, k: 64},
            reduction_vars=[k],
        )
        result = _rule_result(Restriction.ENCODED_K_UNSPLIT, ctx)
        self.assertEqual(result.allowed_splits, {})

    def test_matmul_k_unrestricted_for_a_non_matmul_with_a_qfp8wt_port(self):
        """Only the matmul class carries the rule: a reduction of another kind
        keeps its K splittable with a QFP8WT operand, as before."""
        b, m, k = _isym("b"), _isym("m"), _isym("k")
        op = _computed_buffer(
            (4, 8), name="sum_out", reduction_type="sum", reduction_ranges=(64,)
        )
        ctx = _make_context(
            op,
            _tensor_dep("sum_out", (4, 8), (b, m)),
            input_tds=[
                _tensor_dep(
                    "qin",
                    (4, 8, 64),
                    (b, m, k),
                    element_arrangement=ElementArrangement.QFP8WT,
                )
            ],
            it_space={b: 4, m: 8, k: 64},
            reduction_vars=[k],
        )
        self.assertIs(type(rules_module.node_for_op(op)), ReductionNode)
        result = _rule_result(Restriction.ENCODED_K_UNSPLIT, ctx)
        self.assertEqual(result.allowed_splits, {})


class TestConstraintsForOp(unittest.TestCase):
    _PLACEHOLDER_OP = _computed_buffer((128,), name="constraint_placeholder_buf")
    _PLACEHOLDER_TD = _tensor_dep(
        "constraint_placeholder_buf", (128,), (_isym("_placeholder"),)
    )

    def _collect(self, results, **context_kwargs):
        rules = (
            Restriction.PADDED_REDUCTION_UNSPLIT,
            Restriction.STRIDED_SPATIAL_UNSPLIT,
            Restriction.QFP8WT_UNSPLIT,
            Restriction.ENCODED_K_UNSPLIT,
            Restriction.INDIRECT_ACCESS,
        )
        with ExitStack() as stack:
            # The placeholder is a pointwise op: let its class carry the rules
            # this test stands in for, and no other.
            every = functools.reduce(operator.or_, rules)
            stack.enter_context(patch.object(PointwiseNode, "RESTRICTIONS", every))
            for rule, result in zip(rules, results):
                stack.enter_context(
                    patch.dict(
                        rules_module.SPLIT_RULES,
                        {rule: lambda _node, _frame, result=result: result},
                    )
                )
            return _constraints(
                _make_context(
                    self._PLACEHOLDER_OP, self._PLACEHOLDER_TD, **context_kwargs
                )
            )

    def test_blocked_var_with_committed_split_raises_unsupported(self):
        r0 = _isym("r0")
        with self.assertRaisesRegex(Unsupported, "blocked dim"):
            self._collect(
                (
                    ConstraintResult(blocked={r0}),
                    ConstraintResult(),
                    ConstraintResult(),
                    ConstraintResult(),
                    ConstraintResult(),
                ),
                committed_splits={r0: 2},
            )

    def test_intersects_legal_split_domains(self):
        r0 = _isym("r0")
        result = self._collect(
            (
                ConstraintResult(allowed_splits={r0: frozenset({1, 2, 4})}),
                ConstraintResult(allowed_splits={r0: frozenset({2, 4, 8})}),
                ConstraintResult(),
                ConstraintResult(),
                ConstraintResult(),
            )
        )
        self.assertEqual(result.allowed_splits, {r0: frozenset({2, 4})})

    def test_empty_legal_split_domain_intersection_raises_unsupported(self):
        r0 = _isym("r0")
        with self.assertRaisesRegex(Unsupported, "conflicting legal split domains"):
            self._collect(
                (
                    ConstraintResult(allowed_splits={r0: frozenset({2})}),
                    ConstraintResult(allowed_splits={r0: frozenset({1})}),
                    ConstraintResult(),
                    ConstraintResult(),
                    ConstraintResult(),
                )
            )

    def test_qfp8wt_k_pin_conflicting_with_span_split_raises_unsupported(self):
        k = _isym("k")
        with self.assertRaisesRegex(Unsupported, "hardware memory-span limit"):
            self._collect(
                (
                    ConstraintResult(),
                    ConstraintResult(),
                    ConstraintResult(),
                    ConstraintResult(allowed_splits={k: frozenset({1})}),
                    ConstraintResult(),
                ),
                committed_splits={k: 2},
            )

    def test_indirect_pin_conflicting_with_span_split_raises_unsupported(self):
        i0 = _isym("i0")
        with self.assertRaisesRegex(Unsupported, "hardware memory-span limit"):
            self._collect(
                (
                    ConstraintResult(),
                    ConstraintResult(),
                    ConstraintResult(),
                    ConstraintResult(),
                    ConstraintResult(allowed_splits={i0: frozenset({1})}),
                ),
                committed_splits={i0: 2},
            )

    def test_combines_non_conflicting_rules(self):
        r0, r1, r2, r3 = (_isym(f"r{i}") for i in range(4))
        result = self._collect(
            (
                ConstraintResult(blocked={r0}, allowed_splits={r2: frozenset({1})}),
                ConstraintResult(blocked={r1}, allowed_splits={r3: frozenset({2})}),
                ConstraintResult(blocked={r1}),
                ConstraintResult(allowed_splits={r2: frozenset({1})}),
                ConstraintResult(),
            )
        )
        self.assertEqual(result.blocked, {r0, r1})
        self.assertEqual(
            result.allowed_splits, {r2: frozenset({1}), r3: frozenset({2})}
        )


class TestSpanFloors(unittest.TestCase):
    _PATCH_TARGET = "torch_spyre._inductor.work_division"

    @contextmanager
    def _context_inputs(self, op, it_space, output_td, constraints, floors):
        """Patch what ``span_floors`` derives the op's context from, with the
        span search itself (``must_split_vars``) answering ``floors``."""
        with (
            patch(
                f"{self._PATCH_TARGET}.iteration_space_from_op",
                return_value=it_space,
            ),
            patch(
                f"{self._PATCH_TARGET}.collect_tensor_deps",
                return_value=([], output_td),
            ),
            patch(
                f"{self._PATCH_TARGET}.op_read_writes",
                return_value=MagicMock(writes=[output_td.dep], reads=[]),
            ),
            patch(f"{self._PATCH_TARGET}.get_mem_deps_from_rw", return_value=[]),
            patch(
                f"{self._PATCH_TARGET}.adjust_it_space_for_sticks",
                return_value=(it_space, {}),
            ),
            patch(
                f"{self._PATCH_TARGET}.must_split_vars", return_value=floors
            ) as must_split,
            patch(
                f"{self._PATCH_TARGET}.constraints_for_op",
                return_value=constraints,
            ) as collect,
        ):
            yield must_split, collect

    def test_span_search_excludes_blocked_dimensions(self):
        o, r0, r1 = (_isym(name) for name in ("o", "r0", "r1"))
        op = _computed_buffer((8,), name="indirect_reduction")
        output_td = _tensor_dep("indirect_reduction", (8,), (o,))
        with self._context_inputs(
            op,
            {o: 8, r0: 8, r1: 8},
            output_td,
            ConstraintResult(blocked={r0, r1}),
            floors={},
        ) as (must_split, _):
            self.assertEqual(span_floors(op), {})
        self.assertEqual(must_split.call_args.args[-1], {r0, r1})

    def test_floors_are_checked_against_the_constraints(self):
        """The floors the search finds go back through the constraints as
        committed splits, which is what rejects a floor a hard domain forbids."""
        x = _isym("x")
        op = _computed_buffer((8,), name="floored")
        output_td = _tensor_dep("floored", (8,), (x,))
        with self._context_inputs(
            op, {x: 8}, output_td, ConstraintResult(), floors={x: 2}
        ) as (_, collect):
            self.assertEqual(span_floors(op), {x: 2})
        committed = [call.args[1].committed_splits for call in collect.call_args_list]
        self.assertEqual(committed, [{}, {x: 2}])

    def test_floors_on_two_reduction_dims_raise(self):
        o, r0, r1 = (_isym(name) for name in ("o", "r0", "r1"))
        op = _computed_buffer((8,), name="two_reduction_floors")
        output_td = _tensor_dep("two_reduction_floors", (8,), (o,))
        with (
            self._context_inputs(
                op,
                {o: 8, r0: 8, r1: 8},
                output_td,
                ConstraintResult(),
                floors={r0: 2, r1: 2},
            ),
            self.assertRaisesRegex(Unsupported, "at most 1"),
        ):
            span_floors(op)

    def test_infeasible_floors_fail_the_same_with_and_without_the_solve(self):
        """Infeasible floors raise wherever they are first computed, with one
        message. Without the solve that is work distribution. With division
        left to the solve, the op's menu raises first; the solve then falls
        back to the split work distribution would commit, which raises again."""
        o, r0, r1 = (_isym(name) for name in ("o", "r0", "r1"))
        op = _computed_buffer((8,), name="infeasible_floors")
        output_td = _tensor_dep("infeasible_floors", (8,), (o,))
        graph = MagicMock(operations=[op])
        allocator = CoOptimizingAllocator(_UNBUILT_SOLVER, size=1)
        with self._context_inputs(
            op,
            {o: 8, r0: 8, r1: 8},
            output_td,
            ConstraintResult(),
            floors={r0: 2, r1: 2},
        ):
            with self.assertRaisesRegex(Unsupported, "at most 1") as no_solve:
                _work_distribution_op(op, max_cores=32)
            defer_work_division(graph)
            with self.assertRaises(Unsupported) as solve:
                allocator._enumerate_core_divisions(op, 32, graph)
        self.assertEqual(str(solve.exception), str(no_solve.exception))
        # Raised by the fallback, not by the menu alone: dividing the deferred
        # op took it off the deferred set.
        self.assertEqual(deferred_work_division(graph), set())

    def test_ops_that_are_not_divided_have_no_floors(self):
        """No context is built for them, so nothing about them is asked."""
        cpu_op = _computed_buffer((8,), name="cpu_buf")
        cpu_op.layout = FixedLayout("cpu", torch.float16, [8], [1])
        other_data = _computed_buffer((8,), name="other_data")
        other_data.data = MagicMock()
        with patch(
            f"{self._PATCH_TARGET}.work_division_context_for_op",
            side_effect=AssertionError("context built"),
        ):
            for op in (MagicMock(), cpu_op, other_data):
                self.assertEqual(span_floors(op), {})


def _physical_view(*splits):
    """A real :class:`PerCoreView` whose cores own contiguous slices in
    row-major order of ``splits`` (device-dim index, split factor)."""

    core_id = sympy.Symbol("core_id")
    num_cores = math.prod(split for _, split in splits)
    slots = []
    stride = num_cores
    for dim, split in splits:
        stride //= split
        slots.append((dim, sympy.Mod(sympy.floor(core_id / stride), split)))
    return PerCoreView(tuple(splits), tuple(slots), num_cores=num_cores)


class TestResidencyEdgeMatching(unittest.TestCase):
    """The compatibility seam: the pairs :class:`ResidencyEdge` admits for a
    corpus of policy cases, and the pairwise :meth:`ResidencyEdge.compatible`
    a generator would call agreeing with the table it replaces."""

    def setUp(self):
        x, y = _isym("x"), _isym("y")
        self.view_a = _physical_view((0, 4))
        self.view_b = _physical_view((0, 2))
        self.view_wide = _physical_view((0, 2), (1, 2))

        def _div(splits, reduction=None):
            output = dict(splits)
            reduction = dict(reduction or {})
            return CoreDivisionAndTiling(
                splits={**output, **reduction}, reduction_syms=frozenset(reduction)
            )

        # Consumer: a 4-core slicing, a 2-core one, an 8-core one that slices
        # the buffer the same way as the first (the stale-LX case), and a
        # 4-core one slicing two device dims -- the only consumer the wide
        # parent candidate can pair with.
        self.consumer_divs = [
            _div({x: 4}),
            _div({x: 2}),
            _div({x: 8}),
            _div({x: 2, y: 2}),
        ]
        self.consumer_views = [
            self.view_a,
            self.view_b,
            self.view_a,
            self.view_wide,
        ]
        # Every parent offers the same two candidates; what differs is the
        # policy each one trips.
        self.parent_divs = [_div({x: 4}), _div({x: 2})]

        self.parents = {
            # Plain match, plus the cores_used guard on consumer index 2.
            "plain": ([self.view_a, self.view_b], [False, False], [True, True], False),
            # A partial-reduction write can't host a readable residency.
            "partial": ([self.view_a, self.view_b], [True, False], [True, True], False),
            # An unrepresentable slicing is never pinned on.
            "unrepr": (
                [self.view_a, self.view_b],
                [False, False],
                [False, True],
                False,
            ),
            # A matmul split across two device dims uses the same complete
            # ownership comparison as every other producer.
            "matmul": (
                [self.view_wide, self.view_b],
                [False, False],
                [True, True],
                True,
            ),
        }
        self.op_by_name = {
            name: self._op(name) for name in list(self.parents) + ["spilled", "clone"]
        }
        self.consumer_op = self._op("consumer")
        self.divisions = {
            name: self.parent_divs for name in list(self.parents) + ["spilled", "clone"]
        }
        self.divisions["matmul"] = [self.consumer_divs[3], self.parent_divs[1]]
        self.residency = dict.fromkeys(self.op_by_name, None)
        self.residency["spilled"] = "no room"
        self.parent_names = list(self.parents) + ["spilled", "clone", "not_a_buffer"]
        self.rw = {
            self.consumer_op: MagicMock(
                reads=[
                    MemoryDep(name, x, (x,), (8,))
                    for name in list(self.parents) + ["spilled", "clone"]
                ],
                writes=[MemoryDep("consumer", x, (x,), (8,))],
            ),
            **{
                op: MagicMock(
                    writes=[MemoryDep(name, x, (x,), (8,))],
                    reads=[MemoryDep("src", x, (x,), (8,))],
                )
                for name, op in self.op_by_name.items()
            },
        }
        # Expanding a clone's input does not make its finished output partial.
        # Check input ownership separately from this output-consumer edge.
        self.rw[self.op_by_name["clone"]] = MagicMock(
            writes=[MemoryDep("clone", 16 * x + y, (x, y), (8, 16))],
            reads=[MemoryDep("src", x, (x,), (8,))],
        )

    @staticmethod
    def _op(name):
        op = MagicMock(spec=ComputedBuffer)
        op.data = MagicMock(spec=Reduction if name == "matmul" else Pointwise)
        if name == "matmul":
            op.data.reduction_type = BATCH_MATMUL_OP
        op.get_name.return_value = name
        return op

    def _view_for_div(self, op, dep, buf_name, division, prep_cache):
        name = op.get_name()
        if name == "consumer":
            index = [cd.splits for cd in self.consumer_divs].index(division.splits)
            return (self.consumer_views[index], False, True)
        views, partial, repr_ok, _matmul = self.parents.get(
            name, ([self.view_a, self.view_b], [False, False], [True, True], False)
        )
        index = [cd.splits for cd in self.divisions[name]].index(division.splits)
        return (views[index], partial[index], repr_ok[index])

    def _patches(self):
        # ``op_read_writes`` is called from both modules -- the allocator reads
        # the consumer's, the edge its producer's -- so each name is patched
        # wherever it is bound.
        stack = ExitStack()
        # This ownership-policy fixture supplies views, not physical read geometry.
        stack.enter_context(
            patch.object(
                work_division_module.ResidencyEdge,
                "_has_partial_read",
                return_value=False,
            )
        )
        for target, kwargs in [
            ("_view_for_div", {"side_effect": self._view_for_div}),
            ("op_read_writes", {"side_effect": lambda op: self.rw[op]}),
            (
                "op_short_name",
                {
                    "side_effect": lambda op: (
                        "clone" if op.get_name() == "clone" else "pointwise"
                    )
                },
            ),
            (
                "_is_matmul_op",
                {"side_effect": lambda op: op.get_name() == "matmul"},
            ),
        ]:
            for module in (
                allocator_module,
                boundary_clones_module,
                work_division_module,
            ):
                if hasattr(module, target):
                    stack.enter_context(patch.object(module, target, **kwargs))
        return stack

    def _table(self, allocator):
        edges = allocator._parent_residency_edges(
            self.consumer_op, self.parent_names, self.op_by_name, {}, self.residency
        )
        return allocator._cd_parent_matches(edges, self.consumer_divs, self.divisions)

    def test_match_table_is_the_expected_pairs(self):
        allocator = CoOptimizingAllocator(_UNBUILT_SOLVER, size=1)
        with self._patches():
            actual = self._table(allocator)
        # A rejected producer ("spilled") gets no entry. The wide matmul
        # matches only the same two-axis consumer. Consumer
        # index 2 slices the buffer like index 0 but on 8 cores, so the
        # cores_used guard drops it everywhere.
        self.assertEqual(
            actual,
            {
                "plain": [(0, 0), (1, 1)],
                "partial": [(1, 1)],
                "unrepr": [(1, 1)],
                "matmul": [(0, 3), (1, 1)],
                "clone": [(0, 0), (1, 1)],
            },
        )

    def test_multi_axis_matmul_requires_a_representable_finished_write(self):
        allocator = CoOptimizingAllocator(_UNBUILT_SOLVER, size=1)
        for partial, representable in ((True, True), (False, False)):
            with self.subTest(partial=partial, representable=representable):
                self.parents["matmul"] = (
                    [self.view_wide, self.view_b],
                    [partial, False],
                    [representable, True],
                    True,
                )
                with self._patches():
                    self.assertEqual(self._table(allocator)["matmul"], [(1, 1)])

    def test_a_producer_read_twice_pairs_only_where_both_reads_match(self):
        # The consumer reads "plain" a second time through another index, and
        # that read slices it differently: under consumer index 0 it owns the
        # buffer on two device dims, and under index 3 the way the first read
        # does under index 0. A pair has to be true of both reads, which
        # leaves (1, 1): (0, 0) holds for the first read alone and (0, 3) for
        # the second alone.
        y = _isym("y")
        second = MemoryDep("plain", y, (y,), (8,))
        self.rw[self.consumer_op].reads.append(second)
        second_views = [self.view_wide, self.view_b, self.view_a, self.view_a]

        def view_for_div(op, dep, buf_name, division, prep_cache):
            if dep == second:
                index = [cd.splits for cd in self.consumer_divs].index(division.splits)
                return (second_views[index], False, True)
            return self._view_for_div(op, dep, buf_name, division, prep_cache)

        allocator = CoOptimizingAllocator(_UNBUILT_SOLVER, size=1)
        with (
            self._patches(),
            patch.object(
                work_division_module, "_view_for_div", side_effect=view_for_div
            ),
        ):
            pairs = self._table(allocator).get("plain", [])
        self.assertLessEqual(
            set(pairs), {(1, 1)}, "a pair must hold for every read of the producer"
        )

    def test_loop_carry_update_is_a_storage_ownership_edge(self):
        allocator = CoOptimizingAllocator(_UNBUILT_SOLVER, size=1)
        storage_op = self.op_by_name["plain"]
        record = LoopCarryRecord(
            storage_name=storage_op.get_name(),
            update_name=self.consumer_op.get_name(),
        )
        storage_op._loop_carry_record = record
        self.consumer_op._loop_carry_record = record

        with self._patches():
            edge = allocator._loop_carry_update_edge(
                self.consumer_op,
                self.op_by_name.get,
                {},
            )
            self.assertIsNotNone(edge)
            self.assertEqual(edge.buf_name, storage_op.get_name())
            self.assertEqual(
                [dep.name for dep in edge.read_deps], [storage_op.get_name()]
            )
            self.assertEqual(
                edge.match_pairs(self.parent_divs, self.consumer_divs),
                [(0, 0), (1, 1)],
            )

    def _carry_update(self):
        """Make ``plain`` a loop carry updated by a new op ``update``."""
        x = _isym("x")
        storage_op = self.op_by_name["plain"]
        update_op = self._op("update")
        record = LoopCarryRecord(storage_name="plain", update_name="update")
        storage_op._loop_carry_record = record
        update_op._loop_carry_record = record
        self.op_by_name["update"] = update_op
        self.divisions["update"] = self.parent_divs
        self.rw[update_op] = MagicMock(
            writes=[MemoryDep("update", x, (x,), (8,))],
            reads=[MemoryDep("plain", x, (x,), (8,))],
        )
        return update_op

    def test_reading_a_loop_carry_update_is_an_edge_on_its_storage(self):
        # The update writes through the carry's storage, so a later read of the
        # update's name reads the storage's LX bytes: it needs the storage's
        # ownership, although the update itself is never an LX buffer.
        allocator = CoOptimizingAllocator(_UNBUILT_SOLVER, size=1)
        update_op = self._carry_update()
        x = _isym("x")
        self.rw[self.consumer_op].reads.append(MemoryDep("update", x, (x,), (8,)))

        with self._patches():
            carry_edges = {
                "update": allocator._loop_carry_update_edge(
                    update_op, self.op_by_name.get, {}
                )
            }
            edges = allocator._loop_carry_read_edges(self.consumer_op, carry_edges, {})
            self.assertEqual(set(edges), {"plain"})
            edge = edges["plain"]
            self.assertIs(edge.consumer_op, self.consumer_op)
            self.assertEqual([dep.name for dep in edge.read_deps], ["plain"])
            self.assertEqual(
                edge.match_pairs(self.parent_divs, self.consumer_divs),
                [(0, 0), (1, 1)],
            )
            # The update's own write is the carry edge, not a read edge.
            self.assertEqual(
                allocator._loop_carry_read_edges(update_op, carry_edges, {}), {}
            )

    @staticmethod
    def _rw(reads, writes):
        x = _isym("x")
        return SimpleNamespace(
            reads=OrderedSet(MemoryDep(n, x, (x,), (8,)) for n in reads),
            writes=OrderedSet(MemoryDep(n, x, (x,), (8,)) for n in writes),
        )

    def _drained_carry_graph(self, after_loop, outputs):
        """A small graph around one drained ``for_each_tile`` carry.

        ``plain`` is filled before the loop and updated in place by
        ``update``.  Inside the loop, ``consumer`` reads the update's name, so
        it reads the storage's bytes.  ``after_loop`` runs after the loop and
        ``outputs`` are the graph outputs.
        """
        from torch._inductor.ir import MutationLayoutSHOULDREMOVE

        storage_op = self.op_by_name["plain"]
        update_op = self._carry_update()
        reader_op = self.consumer_op
        ops = [storage_op, update_op, reader_op, *after_loop]
        for op in ops:
            op.name = op.get_name()
            op.layout = _fixed_tiled_layout((8, 64))
        op_by_name = {op.name: op for op in ops}
        graph = MagicMock()
        graph.operations = ops
        graph.graph_input_names = []
        graph.graph_outputs = list(outputs)
        graph.get_output_names.return_value = [op.get_name() for op in outputs]
        graph.get_buffer.side_effect = op_by_name.get
        graph.try_get_buffer.side_effect = op_by_name.get
        # The drain's FX clone reads the storage's own FX node.
        graph.graph = torch.fx.Graph()
        storage_op.origins = OrderedSet([graph.graph.placeholder("plain")])

        # One counted loop holds the update and the reader. The update writes
        # through the storage.
        loop = LoopMember(
            loop_group_id=(0,), loop_count=[sympy.Integer(4)], loop_tiled_dims=[[]]
        )
        update_op.loop_member = loop
        reader_op.loop_member = loop
        record = LoopCarryRecord(
            storage_name="plain",
            update_name="update",
            loop_origin=SimpleNamespace(graph=graph.graph),
        )
        storage_op._loop_carry_record = record
        update_op._loop_carry_record = record
        update_op.layout = MagicMock(spec=MutationLayoutSHOULDREMOVE)
        update_op.layout.target = storage_op
        self.rw.update(
            {
                storage_op: self._rw([], ["plain"]),
                update_op: self._rw(["plain"], ["update"]),
                reader_op: self._rw(["update"], ["consumer"]),
            }
        )
        return graph, ops

    def _plan_solve_push(self, graph, divisions, mem_usage, residency):
        """Run the real drain validator, buffer build, CP-SAT solve and push.

        Returns ``(plans, built, solved, editor_cls)``, with buffers by name.
        """
        allocator = CoOptimizingAllocator(CpSatLayoutSolver, size=4096)
        with ExitStack() as stack:
            stack.enter_context(self._patches())
            for target, kwargs in (
                ("utils.op_read_writes", {"side_effect": lambda op: self.rw[op]}),
                ("allocator.clone_at_graph_boundaries", {"return_value": True}),
                ("boundary_clones.clone_at_graph_boundaries", {"return_value": True}),
                ("allocator.mem_usage_by_buf", {"return_value": mem_usage}),
            ):
                stack.enter_context(
                    patch(f"torch_spyre._inductor.scratchpad.{target}", **kwargs)
                )
            stack.enter_context(
                patch.object(apply_plan_module, "materialize_lx_relayouts")
            )
            # The builder reads them through its own imports.
            for target, kwargs in (
                ("clone_at_graph_boundaries", {"return_value": True}),
                ("mem_usage_by_buf", {"return_value": mem_usage}),
            ):
                stack.enter_context(
                    patch(f"torch_spyre._inductor.optimizer.builder.{target}", **kwargs)
                )
            # The program reads each op's accesses through its own import.
            stack.enter_context(
                patch(
                    "torch_spyre._inductor.loop_queries.op_read_writes",
                    side_effect=lambda op: self.rw[op],
                )
            )
            stack.enter_context(
                patch.object(
                    allocator,
                    "_residency_by_buf",
                    side_effect=lambda *a, **k: residency,
                )
            )
            stack.enter_context(
                patch.object(
                    allocator, "_cd_parent_relayouts", side_effect=lambda *a, **k: {}
                )
            )
            stack.enter_context(patch.object(apply_plan_module, "_set_one_allocation"))
            editor_cls = stack.enter_context(
                patch.object(apply_plan_module, "GraphEditor")
            )
            stack.enter_context(
                patch.object(allocator_module, "GraphEditor", editor_cls)
            )
            # The validator asks the real editor which accesses it rewrites.
            editor_cls.collective_operand_name.side_effect = (
                GraphEditor.collective_operand_name
            )
            editor_cls.is_repointable_access.side_effect = (
                GraphEditor.is_repointable_access
            )

            program = LoopProgram(graph)
            plans = boundary_clones_module.validated_drain_plans(
                graph, division_is_fixed=False, program=program
            )
            allocator._validated_drain_plans = plans
            built = Builder(SPYRE_V1).build_pass(
                graph,
                program=program,
                planner=allocator,
                in_place={},
                division_map=allocator_module._DivisionMap(divisions, set()),
            )
            solver = allocator.layout_planning(built)
            solved = {b.name: b for b in solver.plan_layout()}
            # commit_divisions would record the committed ownership here.
            for op in graph.operations:
                op.iteration_space_ownership = object()
            apply_plan_module._push_allocation(built, graph, [])
        return plans, {b.name: b for b in built.boxes}, solved, editor_cls

    def test_carry_read_gate_decides_whether_the_post_loop_drain_is_emitted(self):
        """A drained carry under the carry-read gate: resident only if readers agree.

        The carry of :meth:`_drained_carry_graph` is returned from the graph,
        and ``tail`` runs after the loop. The post-loop drain plan makes this
        mutated graph output eligible for LX, which is exactly when the read
        edge of ``consumer`` starts to matter. The real drain validator, buffer
        build, CP-SAT solve and push run on it:

        * the reader can slice the storage the way the storage is owned: the
          storage is resident, stays live to the graph exit, and the push emits
          one drain clone after the loop's last member;
        * every reader division slices it another way (same core count, other
          axes, as in #4990): the edge admits no pair, the solver keeps the
          storage in HBM, and the push emits nothing.
        """
        try:
            from ortools.sat.python import cp_model  # noqa: F401
        except ImportError:
            self.skipTest("the joint path needs the CP-SAT solver (ortools)")

        tail_op = self._op("tail")
        storage_op = self.op_by_name["plain"]
        graph, ops = self._drained_carry_graph([tail_op], [storage_op])
        self.rw[tail_op] = self._rw([], ["tail"])
        mem_usage = {
            "plain": {"size": 256, "op_inputs": []},
            # A mutation alias is unsized, as mem_usage_by_buf reports it.
            "update": {"size": -1, "op_inputs": ["plain"]},
            "consumer": {"size": 256, "op_inputs": ["update"]},
            "tail": {"size": 256, "op_inputs": []},
        }
        # The verdicts _residency_by_buf gives these ops: the plan clears the
        # storage's "graph output mutated after production" refusal
        # (TestLoopCarryLxEligibility covers that branch); the update is a
        # mutation alias, never an LX buffer itself.
        residency = {
            "plain": None,
            "update": "op not allowed",
            "consumer": None,
            "tail": None,
        }

        def run(reader_divs):
            divisions = {
                "plain": self.parent_divs,
                "update": self.parent_divs,
                "consumer": reader_divs,
                "tail": self.parent_divs[:1],
            }
            plans, built, solved, editor_cls = self._plan_solve_push(
                graph, divisions, mem_usage, residency
            )
            self.assertEqual(set(plans), {"plain"})
            self.assertIs(plans["plain"].anchor_op, self.consumer_op)
            self.assertIsNone(plans["plain"].collective)
            return plans["plain"], built, solved, editor_cls

        with self.subTest("reader splits like the storage"):
            plan, built, solved, editor_cls = run(self.consumer_divs[:2])
            storage = solved["plain"]
            self.assertIsNotNone(storage.address)
            editor = editor_cls.return_value
            editor.push_allocation_with_clone.assert_called_once_with(
                storage_op,
                [],
                input=False,
                private=True,
                after_fx=plan.loop_origin,
                lower_anchor=plan.anchor_op,
            )
            drain = editor.push_allocation_with_clone.return_value
            editor.change_graph_output.assert_called_once_with(storage_op, drain)
            # Why: the reader's edge on the storage admits the identical
            # slicings, and the solver committed one of them.
            (matches,) = [
                edge.division_pairs
                for edge in built["consumer"].parents()
                if edge.parent.name == "plain"
            ]
            self.assertEqual(matches, ((0, 0), (1, 1)))
            self.assertIn(
                (storage.chosen_division, solved["consumer"].chosen_division), matches
            )
            # The drain plan keeps the storage live to the graph exit (4 ops),
            # past the loop's end (3) that the counted-loop rule alone gives.
            self.assertEqual(built["plain"].end_time, len(ops))

        with self.subTest("reader splits the storage differently"):
            plan, built, solved, editor_cls = run([self.consumer_divs[3]])
            self.assertIsNone(solved["plain"].address)
            editor = editor_cls.return_value
            editor.push_allocation_with_clone.assert_not_called()
            editor.change_graph_output.assert_not_called()
            # Why: the reader's edge on the storage exists but admits no pair.
            (matches,) = [
                edge.division_pairs
                for edge in built["consumer"].parents()
                if edge.parent.name == "plain"
            ]
            self.assertEqual(matches, ())

    def test_post_loop_all_reduce_reads_a_drain_of_the_resident_carry(self):
        """A carry reduced in place after its loop stays in LX.

        The all_reduce's whole-buffer read has no residency edge, so as a
        parent of the all_reduce the carry admits no division pair, which
        forces it -- and every in-loop update -- into HBM.  The plan gives the
        all_reduce a post-loop drain to work on instead.  Its result lives in
        its operand, so the wait and the later reader (``tail``) move to the
        drain with it: the carry is no longer their parent, the carry is
        resident, the push repoints all three at the drain, and the carry's
        lifetime still ends at its last access rather than the graph exit
        (``out`` runs after it).
        """
        try:
            from ortools.sat.python import cp_model  # noqa: F401
        except ImportError:
            self.skipTest("the joint path needs the CP-SAT solver (ortools)")
        from torch._inductor.ir import Pointwise, StorageBox, TensorBox

        from torch_spyre._inductor.ir import AllReduceKernel, WaitKernel

        storage_op = self.op_by_name["plain"]
        all_reduce = MagicMock(spec=AllReduceKernel)
        all_reduce.get_name.return_value = "all_reduce"
        all_reduce.inputs = [TensorBox(StorageBox(storage_op))]
        wait = MagicMock(spec=WaitKernel)
        wait.get_name.return_value = "wait"
        wait.inputs = [TensorBox(StorageBox(storage_op))]
        tail_op = self._op("tail")
        tail_op.data = MagicMock(spec=Pointwise)
        out_op = self._op("out")
        graph, ops = self._drained_carry_graph(
            [all_reduce, wait, tail_op, out_op], [out_op]
        )
        # Extern kernels read and write whole buffers.
        for kernel in (all_reduce, wait):
            self.rw[kernel] = SimpleNamespace(
                reads=OrderedSet([StarDep("plain")]),
                writes=OrderedSet([StarDep(kernel.get_name())]),
            )
        self.rw[tail_op] = self._rw(["plain"], ["tail"])
        self.rw[out_op] = self._rw(["tail"], ["out"])
        mem_usage = {
            "plain": {"size": 256, "op_inputs": []},
            "update": {"size": -1, "op_inputs": ["plain"]},
            "consumer": {"size": 256, "op_inputs": ["update"]},
            # An in-place extern kernel's NoneLayout output is unsized.
            "all_reduce": {"size": -1, "op_inputs": ["plain"]},
            "wait": {"size": -1, "op_inputs": ["plain"]},
            "tail": {"size": 256, "op_inputs": ["plain"]},
            "out": {"size": 256, "op_inputs": ["tail"]},
        }
        residency = {
            "plain": None,
            "update": "op not allowed",
            "consumer": None,
            "all_reduce": "op not allowed",
            "wait": "op not allowed",
            "tail": None,
            "out": None,
        }
        divisions = {
            "plain": self.parent_divs,
            "update": self.parent_divs,
            "consumer": self.consumer_divs[:2],
            "all_reduce": [CoreDivisionAndTiling(splits={})],
            "wait": [CoreDivisionAndTiling(splits={})],
            "tail": self.parent_divs[:1],
            "out": self.parent_divs[:1],
        }
        # The view fixture looks up the readers' own divisions.
        self.divisions.update(tail=divisions["tail"], out=divisions["out"])

        def run(with_plan):
            real_plans = boundary_clones_module.validated_drain_plans
            plans_fn = real_plans if with_plan else (lambda *a, **k: {})
            with patch.object(
                boundary_clones_module, "validated_drain_plans", plans_fn
            ):
                return self._plan_solve_push(graph, divisions, mem_usage, residency)

        with self.subTest("the collective and its followers are drained"):
            plans, built, solved, editor_cls = run(with_plan=True)
            self.assertEqual(set(plans), {"plain"})
            plan = plans["plain"]
            self.assertIs(plan.collective, all_reduce)
            self.assertEqual(plan.post_loop_accesses, (all_reduce, wait, tail_op))
            self.assertIsNotNone(solved["plain"].address)
            for name in ("all_reduce", "wait", "tail"):
                read = [edge.parent.name for edge in built[name].parents()]
                self.assertNotIn("plain", read)
            # Live to its last access (tail), not to the graph exit.
            self.assertEqual(built["plain"].end_time, ops.index(tail_op) + 1)
            self.assertLess(built["plain"].end_time, len(ops))
            editor = editor_cls.return_value
            editor.push_allocation_with_clone.assert_called_once_with(
                storage_op,
                [],
                input=False,
                private=True,
                after_fx=plan.loop_origin,
                lower_anchor=plan.anchor_op,
            )
            drain = editor.push_allocation_with_clone.return_value
            editor.replace_post_loop_accesses.assert_called_once_with(
                (all_reduce, wait, tail_op), "plain", drain
            )
            editor.change_graph_output.assert_not_called()

        with self.subTest("without a plan the all_reduce edge keeps it in HBM"):
            _plans, built, solved, editor_cls = run(with_plan=False)
            self.assertIsNone(solved["plain"].address)
            pairs = {
                edge.parent.name: edge.division_pairs
                for edge in built["all_reduce"].parents()
            }
            self.assertIn("plain", pairs)
            self.assertIsNone(pairs["plain"])
            editor_cls.return_value.replace_post_loop_accesses.assert_not_called()

    def test_a_returned_carry_reduced_in_place_drains_with_its_collective(self):
        """``return wait(all_reduce_(acc))`` returns the carry itself.

        An output clone alone would copy the carry before the in-place
        collective reduces it, so the plan must take the collective's path and
        repoint it and its wait at the drain.  A post-loop mutator the push
        cannot repoint declines the plan instead.
        """
        from torch._inductor.ir import ExternKernel, StorageBox, TensorBox

        from torch_spyre._inductor.ir import AllReduceKernel, WaitKernel

        storage_op = self.op_by_name["plain"]

        def in_place(cls, name):
            op = MagicMock(spec=cls)
            op.get_name.return_value = name
            op.inputs = [TensorBox(StorageBox(storage_op))]
            op.mutation_outputs = [
                SimpleNamespace(get_mutation_names=lambda: ["plain"])
            ]
            self.rw[op] = SimpleNamespace(
                reads=OrderedSet([StarDep("plain")]),
                writes=OrderedSet([StarDep(name)]),
            )
            return op

        def plans_for(after_loop):
            graph, _ops = self._drained_carry_graph(after_loop, [storage_op])
            with (
                self._patches(),
                patch.object(
                    boundary_clones_module,
                    "clone_at_graph_boundaries",
                    return_value=True,
                ),
            ):
                return boundary_clones_module.validated_drain_plans(
                    graph,
                    division_is_fixed=False,
                    program=LoopProgram(graph),
                )

        with self.subTest("the collective and its wait follow the drain"):
            all_reduce = in_place(AllReduceKernel, "all_reduce")
            wait = in_place(WaitKernel, "wait")
            plans = plans_for([all_reduce, wait])
            self.assertEqual(set(plans), {"plain"})
            self.assertIs(plans["plain"].collective, all_reduce)
            self.assertEqual(plans["plain"].post_loop_accesses, (all_reduce, wait))

        with self.subTest("a mutator the push cannot repoint declines"):
            all_reduce = in_place(AllReduceKernel, "all_reduce")
            opaque = in_place(ExternKernel, "opaque")
            self.assertEqual(plans_for([all_reduce, opaque]), {})

    @staticmethod
    def _compatible(edge, parent_div, consumer_div):
        """Per-pair reimplementation of what ``match_pairs`` computes in
        batch, exercised against the same splits-dict API."""
        if edge._cores_used(parent_div) != edge._cores_used(consumer_div):
            return False
        parent_view = edge.parent_view(parent_div)
        if parent_view is None:
            return False
        consumer_view = edge.consumer_view(consumer_div)
        return consumer_view is not None and parent_view.same_partition(consumer_view)

    def test_compatible_agrees_with_the_table(self):
        allocator = CoOptimizingAllocator(_UNBUILT_SOLVER, size=1)
        with self._patches():
            table = self._table(allocator)
            for parent, pairs in table.items():
                edge = work_division_module.build_residency_edge(
                    parent,
                    self.op_by_name[parent],
                    self.consumer_op,
                    self.rw[self.consumer_op].reads,
                    self.residency[parent],
                    {},
                )
                for i, parent_div in enumerate(self.divisions[parent]):
                    for j, consumer_div in enumerate(self.consumer_divs):
                        self.assertEqual(
                            self._compatible(edge, parent_div, consumer_div),
                            (i, j) in pairs,
                            f"{parent} ({i}, {j})",
                        )

    def test_expanding_clone_cannot_read_an_unreplicated_lx_input(self):
        producer = self.op_by_name["plain"]
        clone = self.op_by_name["clone"]
        self.divisions["clone"] = [self.consumer_divs[2]]
        read = self.rw[clone].reads[0].rename({"src": "plain"})
        with self._patches():
            edge = allocator_module.build_residency_edge(
                "plain", producer, clone, [read], None, {}
            )
            self.assertIsNotNone(edge)
            # Four owners cannot directly serve eight consumer cores.
            self.assertEqual(
                edge.match_pairs([self.parent_divs[0]], [self.consumer_divs[2]]),
                [],
            )

    def test_excluded_edges_have_no_edge_object(self):
        with self._patches():
            for parent, reason in [
                ("spilled", "residency"),
            ]:
                self.assertIsNone(
                    work_division_module.build_residency_edge(
                        parent,
                        self.op_by_name[parent],
                        self.consumer_op,
                        self.rw[self.consumer_op].reads,
                        self.residency[parent],
                        {},
                    ),
                    reason,
                )

    def test_residency_edge_requires_coordinate_dependencies(self):
        producer = self.op_by_name["plain"]
        memory = self.rw[producer].writes[0]
        for dependency in (StarDep("plain"), WeakDep("plain", "consumer")):
            for reads in ([dependency], [dependency, memory]):
                for writes in ([dependency], [dependency, memory]):
                    with self.subTest(reads=reads, writes=writes):
                        with (
                            self._patches(),
                            patch.object(self.rw[producer], "writes", writes),
                        ):
                            edge = allocator_module.build_residency_edge(
                                "plain", producer, self.consumer_op, reads, None, {}
                            )
                        if memory in reads and memory in writes:
                            self.assertEqual(edge.read_deps, (memory,))
                            self.assertIs(edge.write_dep, memory)
                        else:
                            self.assertIsNone(edge)

    def test_no_consumer_op_matches_nothing(self):
        allocator = CoOptimizingAllocator(_UNBUILT_SOLVER, size=1)
        with self._patches():
            edges = allocator._parent_residency_edges(None, [], {}, {}, self.residency)
            self.assertEqual(allocator._cd_parent_matches(edges, [], {}), {})


class TestCarryWriterEdges(unittest.TestCase):
    """Writers of a loop carry besides its update, on real IR.

    An ``all_reduce_`` of the loop result leaves a copy-back that writes the
    carry's storage after the loop. It must own the storage as the storage's
    producer does, or the storage stays in HBM.
    """

    SHAPE = (8, 128)

    def setUp(self):
        self.graph = GraphLowering(torch.fx.symbolic_trace(lambda: None))
        handler = V.set_graph_handler(self.graph)
        handler.__enter__()
        self.addCleanup(handler.__exit__, None, None, None)
        self.graph.operations = []
        for name in ("x", "reduced"):
            buf = InputBuffer(name=name, layout=_fixed_tiled_layout(self.SHAPE))
            self.graph.name_to_buffer[name] = buf
            self.graph.graph_inputs[name] = TensorBox(StorageBox(buf))
        storage = self._op("storage", ["x"])
        self.update = self._op("upd", ["storage", "x"])
        record = LoopCarryRecord("storage", "upd", None)
        storage._loop_carry_record = record
        self.update._loop_carry_record = record
        self.graph.graph_outputs = [TensorBox(StorageBox(self.update))]
        self.allocator = CoOptimizingAllocator(_UNBUILT_SOLVER, size=1)
        self.residency = {"storage": None}

    def _op(self, name, reads, size=SHAPE, body=Pointwise):
        def inner_fn(index):
            offset = index[0] * size[1] + index[1]
            value = V.ops.load(reads[0], offset)
            for read in reads[1:]:
                value = V.ops.add(value, V.ops.load(read, offset))
            return value

        op = ComputedBuffer(
            name=name,
            layout=_fixed_tiled_layout(size),
            data=body(
                device=torch.device("spyre:0"),
                dtype=torch.float16,
                inner_fn=inner_fn,
                ranges=list(size),
            ),
        )
        op.operation_name = name
        self.graph.name_to_buffer[name] = op
        self.graph.name_to_op[name] = op
        self.graph.operations.append(op)
        return op

    def _copy_back(self, name, size=SHAPE, offset=0, body=Pointwise):
        """The splice's copy of the reduced value into the loop result."""
        op = self._op(name, ["reduced"], size, body)
        target = self.update
        if offset or tuple(size) != self.SHAPE:
            target = ReinterpretView(
                data=self.update,
                layout=FixedLayout(
                    torch.device("spyre:0"),
                    torch.float16,
                    list(size),
                    FlexibleLayout.contiguous_strides(list(size)),
                    offset,
                ),
            )
        op.layout = MutationLayoutSHOULDREMOVE(target)
        return op

    def _carry_edges(self):
        """The carry edges ``Builder.build`` would build."""
        apply_loop_carries(self.graph)
        op_by_name = {op.get_name(): op for op in self.graph.operations}
        update_edge = self.allocator._loop_carry_update_edge(
            op_by_name["upd"], op_by_name.get, {}, graph=self.graph
        )
        edges = {"upd": update_edge}
        self.writers = self.allocator._add_carry_writer_edges(
            self.graph, op_by_name, {}, self.residency, edges
        )
        return edges

    def _storage_box(self):
        """The storage's box as the builder makes it: carrying the writers
        the carry edges kept."""
        return box(
            "storage",
            2048,
            [0, 1],
            carry_writers=tuple(self.writers.get("storage", ())),
        )

    def _divisions(self):
        rows, sticks = sorted(
            next(iter(op_read_writes(self.graph.get_buffer("storage")).writes)).ranges,
            key=str,
        )
        return [
            CoreDivisionAndTiling(),
            CoreDivisionAndTiling(splits={rows: 4}),
            CoreDivisionAndTiling(splits={sticks: 2}),
            CoreDivisionAndTiling(splits={rows: 2}),
        ]

    def test_copy_back_owns_the_storage_like_its_producer(self):
        copy_back = self._copy_back("copy_back")
        edge = self._carry_edges()["copy_back"]
        self.assertEqual(edge.buf_name, "storage")
        self.assertIs(edge.consumer_op, copy_back)
        divisions = self._divisions()
        self.assertEqual(
            edge.match_pairs(divisions[:3], divisions),
            [(0, 0), (1, 1), (2, 2)],
        )
        self.assertIsNone(self.residency["storage"])

    def test_copy_back_into_an_offset_slice_admits_no_division(self):
        """It writes only part of the storage, and the edge cannot prove a
        partial write lands on the cores owning those rows, so the storage
        cannot be resident."""
        self._copy_back("copy_back", size=(4, 128), offset=512)
        edge = self._carry_edges()["copy_back"]
        self.assertEqual(edge.buf_name, "storage")
        divisions = self._divisions()
        self.assertEqual(edge.match_pairs(divisions, divisions), [])

    def test_spill_warning_names_every_writer_once(self):
        self._copy_back("copy_back")
        self._copy_back("copy_back_2")
        self._carry_edges()
        self.assertEqual(self.writers, {"storage": ["copy_back", "copy_back_2"]})
        storage = self._storage_box()
        with self.assertLogs(apply_plan_module.logger, "WARNING") as logs:
            apply_plan_module._warn_spilled_carries(graph_of([storage], 4096))
        self.assertEqual(len(logs.output), 1)
        self.assertIn("copy_back, copy_back_2", logs.output[0])
        storage.address = 0
        with self.assertNoLogs(apply_plan_module.logger, "WARNING"):
            apply_plan_module._warn_spilled_carries(graph_of([storage], 4096))

    def test_writer_without_an_edge_keeps_the_storage_in_hbm_and_warns_once(self):
        """A ``Loops`` body records no write, so the second copy-back has no
        edge. The storage leaves the solve with every edge on it, including
        the first copy-back's."""
        self._copy_back("copy_back")
        self._copy_back("no_write", body=Loops)
        with self.assertLogs(allocator_module.logger, "WARNING") as logs:
            edges = self._carry_edges()
        self.assertEqual(len(logs.output), 1)
        self.assertIn("no_write has no ownership edge", logs.output[0])
        self.assertEqual(edges, {})
        self.assertEqual(
            self.residency["storage"], "loop carry writer ownership unavailable"
        )
        with self.assertNoLogs(apply_plan_module.logger, "WARNING"):
            apply_plan_module._warn_spilled_carries(
                graph_of([self._storage_box()], 4096)
            )

    def _relayout_sources_asked(self):
        """The parents that the relayout enumeration hands to the edge gate
        for a reader of the carry after the loop."""
        reader = self._op("reader", ["storage"])
        self._carry_edges()
        carry_writers = self.writers
        asked = []
        with (
            patch.object(self.allocator, "_decides_lx_relayouts", True),
            allocator_module.config.patch(lx_solver_relayout=True, ktir_emitter=False),
            patch.object(
                allocator_module,
                "solver_relayout_edge_context",
                lambda graph, producer, *args, **kwargs: asked.append(
                    producer.get_name()
                ),
            ),
        ):
            relayouts = self.allocator._cd_parent_relayouts(
                self.graph,
                reader,
                [CoreDivisionAndTiling()],
                ["storage"],
                {"storage": [CoreDivisionAndTiling()]},
                {op.get_name(): op for op in self.graph.operations},
                {},
                self.residency,
                carry_writers=carry_writers,
                pair_costs={},
                view_groups={},
                program=LoopProgram(self.graph),
            )
        self.assertEqual(relayouts, {})
        self.assertIsNone(self.residency["storage"])
        return asked

    def test_a_carry_that_only_its_loop_writes_is_a_relayout_source(self):
        self.assertEqual(self._relayout_sources_asked(), ["storage"])

    def test_a_carry_written_after_its_loop_is_no_relayout_source(self):
        """One copy serves every reader of its view, so a reader after the
        copy-back could get the values from before it."""
        self._copy_back("copy_back")
        self.assertEqual(self._relayout_sources_asked(), [])
        self.assertEqual(self.writers, {"storage": ["copy_back"]})


class TestCloneDivisionMatching(unittest.TestCase):
    """The clone-in seam: the pairs a graph input's synthesized menu admits.

    The sibling of :class:`TestResidencyEdgeMatching` for the one edge with no
    producer: a clone's view *is* its consumer's, so nothing compares two views
    here and the broadcast check in ``_clone_divisions_and_matches`` is the
    only thing standing between a broadcast read and a plan ``apply_plan`` can
    only reject.
    """

    def setUp(self):
        x, y = _isym("x"), _isym("y")
        # One consumer, three candidates. The middle one splits ``y``, an axis
        # the input does not carry, so the split contracts out of the view and
        # all four cores read the whole buffer.
        self.consumer_divs = [
            CoreDivisionAndTiling(splits={x: 4}),
            CoreDivisionAndTiling(splits={y: 4}),
            CoreDivisionAndTiling(splits={x: 2}),
        ]
        self.views = [
            _physical_view((0, 4)),
            PerCoreView(work_slice_dims=(), core_to_slot=(), num_cores=4),
            _physical_view((0, 2)),
        ]
        self.consumer = MagicMock(spec=ComputedBuffer)
        self.consumer.get_name.return_value = "consumer"
        self.rw = MagicMock(
            reads=[MemoryDep("inp", x, (x,), (8,))],
            writes=[MemoryDep("consumer", x, (x,), (8,))],
        )

    def _view_for_div(self, op, dep, buf_name, division, prep_cache):
        index = [cd.splits for cd in self.consumer_divs].index(division.splits)
        return (self.views[index], False, True)

    def _menu(self, **menu_kwargs):
        allocator = CoOptimizingAllocator(_UNBUILT_SOLVER, size=1)
        with ExitStack() as stack:
            for target, kwargs in [
                ("_view_for_div", {"side_effect": self._view_for_div}),
                ("op_read_writes", {"return_value": self.rw}),
            ]:
                stack.enter_context(
                    patch(
                        f"torch_spyre._inductor.scratchpad.allocator.{target}",
                        **kwargs,
                    )
                )
            return allocator._clone_divisions_and_matches(
                "inp",
                [self.consumer],
                {"consumer": self.consumer_divs},
                {},
                **menu_kwargs,
            )

    def test_broadcast_read_reaches_neither_the_menu_nor_the_table(self):
        divs, matches = self._menu()
        self.assertEqual(
            [cd.splits for cd in divs], [{_isym("x"): split} for split in (4, 2)]
        )
        self.assertEqual(matches, {"consumer": [(0, 0), (1, 2)]})

    def test_view_the_clone_cannot_own_reaches_neither_the_menu_nor_the_table(self):
        """The clone writes each view through its own loop, not the consumer's.
        A view it cannot own there is offered to no consumer (issue #7013)."""
        asked = []

        def clone_view_failure(view):
            asked.append(view)
            return "proof limit" if view == self.views[0] else None

        divs, matches = self._menu(clone_view_failure=clone_view_failure)
        self.assertEqual([cd.splits for cd in divs], [{_isym("x"): 2}])
        self.assertEqual(matches, {"consumer": [(0, 2)]})
        # The broadcast view is dropped before the clone is asked about it.
        self.assertEqual(asked, [self.views[0], self.views[2]])

    def test_no_view_the_clone_can_own_leaves_an_empty_menu(self):
        divs, matches = self._menu(clone_view_failure=lambda view: "proof limit")
        self.assertEqual(divs, [])
        self.assertEqual(matches, {"consumer": []})


class TestCoOptimizingAllocator(unittest.TestCase):
    def test_deferred_direct_read_restickify_keeps_committed_division(self):
        head, sequence = _isym("head"), _isym("sequence")
        op = _computed_buffer((2, 128, 1024), name="direct_read_restickify")
        op._read_copy_elision_record = MagicMock()
        graph = MagicMock(operations=[op])
        allocator = CoOptimizingAllocator(_UNBUILT_SOLVER, size=1)
        fixed = CoreDivisionAndTiling(splits={head: 2, sequence: 16})

        with (
            patch(
                "torch_spyre._inductor.scratchpad.allocator."
                "ops_in_offset_mutation_component",
                return_value=set(),
            ),
            patch(
                "torch_spyre._inductor.scratchpad.allocator._fused_layout_group_ops",
                return_value={},
            ),
            patch(
                "torch_spyre._inductor.scratchpad.allocator."
                "_find_distinct_matmul_splits",
                return_value=((), ()),
            ),
            patch(
                "torch_spyre._inductor.scratchpad.allocator.is_restickify_op",
                return_value=True,
            ),
            patch(
                "torch_spyre._inductor.scratchpad.allocator._fixed_core_division",
                return_value=fixed,
            ),
            patch(
                "torch_spyre._inductor.scratchpad.allocator._split_option_is_legal",
                return_value=True,
            ),
            patch.object(allocator, "_enumerate_core_divisions") as enumerate_divs,
        ):
            divisions = allocator._division_map(
                graph, program=LoopProgram(graph)
            ).divisions

        self.assertEqual(divisions[op.name], [fixed])
        enumerate_divs.assert_not_called()

    def test_fixed_transport_collision_reports_failed_domain(self):
        i0, i1 = _isym("i0"), _isym("i1")
        op = _computed_buffer((8, 8), name="fixed_transport_collision")
        splits = {i0: 4, i1: 1}
        ctx = WorkDivisionContext(
            op=op,
            max_cores=32,
            it_space={i0: 8, i1: 8},
            it_space_adjusted={i0: 8, i1: 8},
            stick_vars={},
            tensor_deps=[],
            reduction_vars=[],
            constraints=ConstraintResult(),
            span_min_splits={},
            write_index=8 * i0 + 8 * i1,
            read_index=8 * i0 + 8 * i1,
            transport_it_space={i0: 8, i1: 8},
        )
        with (
            patch.object(
                work_division_module, "work_division_context_for_op", return_value=ctx
            ),
            patch.object(
                allocator_module, "work_division_context_for_op", return_value=ctx
            ),
        ):
            with self.assertRaises(Unsupported) as caught:
                allocator_module._legal_fixed_division(
                    op, [CoreDivisionAndTiling(splits=splits)], "pinned"
                )
            message = str(caught.exception)
            self.assertIn("fixed split {i0: 4, i1: 1} violates hard domain", message)
            self.assertIn("fails scheduler coefficient-keyed transport", message)
            self.assertNotIn("fails ;", message)
            self.assertNotIn("op constraints", message)
            self.assertNotIn("span floors", message)

            op.iteration_space_ownership = MagicMock()
            with (
                patch.object(
                    apply_plan_module,
                    "planned_splits",
                    return_value=({op.name: splits}, []),
                ),
                self.assertRaises(Unsupported) as caught,
            ):
                apply_plan_module.commit_divisions(
                    graph_of([], 0), MagicMock(operations=[op])
                )
            message = str(caught.exception)
            self.assertIn("chosen split {i0: 4, i1: 1} violates hard domain", message)
            self.assertIn("fails scheduler coefficient-keyed transport", message)
            self.assertNotIn("fails ;", message)
            self.assertNotIn("op constraints", message)
            self.assertNotIn("span floors", message)

    def test_pruned_candidates_and_commit_reject_illegal_division(self):
        batch, m = _isym("batch"), _isym("m")
        op = _computed_buffer((4, 64), name="constrained_out")
        graph = MagicMock(operations=[op])
        allocator = CoOptimizingAllocator(_UNBUILT_SOLVER, size=1, prune=True)
        safe = {batch: 1, m: 8}
        unsafe = {batch: 4, m: 8}
        rw = MagicMock(
            writes=[MemoryDep(op.name, 64 * batch + m, (batch, m), (4, 64))],
            reads=[],
        )

        with (
            patch(
                "torch_spyre._inductor.scratchpad.allocator."
                "ops_in_offset_mutation_component",
                return_value=set(),
            ),
            patch(
                "torch_spyre._inductor.scratchpad.allocator."
                "_find_distinct_matmul_splits",
                return_value=((), ()),
            ),
            patch(
                "torch_spyre._inductor.scratchpad.allocator._enum_split_options",
                return_value=[safe, unsafe],
            ),
            patch(
                "torch_spyre._inductor.scratchpad.allocator.op_read_writes",
                return_value=rw,
            ),
            # ``_core_division`` reads the write dep from ``work_division``.
            patch.object(work_division_module, "op_read_writes", return_value=rw),
            patch(
                "torch_spyre._inductor.scratchpad.allocator._split_fits_sticks",
                return_value=True,
            ),
            patch(
                "torch_spyre._inductor.scratchpad.allocator._split_option_is_legal",
                side_effect=lambda _op, splits: splits == safe,
            ) as is_legal,
        ):
            division_map = allocator._division_map(graph, program=LoopProgram(graph))
            divisions = division_map.divisions[op.name]

        self.assertEqual(divisions, [CoreDivisionAndTiling(splits={m: 8})])
        self.assertEqual(is_legal.call_args_list[0].args[1], safe)
        self.assertEqual(is_legal.call_args_list[1].args[1], unsafe)

        op.iteration_space_ownership = MagicMock()
        allocation = [
            box(
                name=op.name,
                size=128,
                uses=[0],
                core_divisions=[CoreDivisionAndTiling(splits={batch: 4})],
                chosen_division=0,
            )
        ]
        ctx = MagicMock(span_min_splits={batch: 8})
        ctx.obeys_op_constraints.return_value = True
        ctx.meets_span_floors.return_value = False
        with (
            patch(
                "torch_spyre._inductor.scratchpad.allocator._split_option_is_legal",
                return_value=False,
            ),
            patch.object(
                allocator_module, "work_division_context_for_op", return_value=ctx
            ),
            self.assertRaises(Unsupported) as caught,
        ):
            apply_plan_module.commit_divisions(graph_of(allocation, 0), graph)
        message = str(caught.exception)
        self.assertIn("chosen split {batch: 4} violates hard domain", message)
        self.assertIn("fails span floors {batch: 8}", message)
        self.assertNotIn("op constraints", message)
        label = allocation[0].core_divisions[0].label
        self.assertIn(f"division {label}, tiling untiled", message)

    def test_pruned_candidates_exclude_unrepresentable_transport_collision(self):
        i0, i1, i2 = (_isym(name) for name in ("i0", "i1", "i2"))
        op = _computed_buffer((8, 8, 64), name="transport_collision")
        graph = MagicMock(operations=[op])
        allocator = CoOptimizingAllocator(_UNBUILT_SOLVER, size=1, prune=True)
        representable = {i0: 1, i1: 1, i2: 4}
        unrepresentable = {i0: 4, i1: 1, i2: 1}
        it_space = {i0: 8, i1: 8, i2: 64}
        rw = MagicMock(
            writes=[
                MemoryDep(
                    op.name,
                    8 * i0 + 8 * i1 + i2,
                    (i0, i1, i2),
                    (8, 8, 64),
                )
            ],
            reads=[],
        )
        output_td = _tensor_dep(op.name, (8, 8, 64), (i0, i1, i2))

        with (
            patch(
                "torch_spyre._inductor.scratchpad.allocator."
                "ops_in_offset_mutation_component",
                return_value=set(),
            ),
            patch(
                "torch_spyre._inductor.scratchpad.allocator."
                "_find_distinct_matmul_splits",
                return_value=((), ()),
            ),
            patch(
                "torch_spyre._inductor.scratchpad.allocator._enum_split_options",
                return_value=[representable, unrepresentable],
            ),
            patch(
                "torch_spyre._inductor.scratchpad.allocator.op_read_writes",
                return_value=rw,
            ),
            patch.object(work_division_module, "op_read_writes", return_value=rw),
            patch.object(
                work_division_module, "iteration_space_from_op", return_value=it_space
            ),
            patch.object(work_division_module, "get_mem_deps_from_rw", return_value=[]),
            patch.object(
                work_division_module,
                "collect_tensor_deps",
                return_value=([], output_td),
            ),
            patch.object(
                work_division_module,
                "adjust_it_space_for_sticks",
                return_value=(it_space, {}),
            ),
            patch.object(
                work_division_module,
                "constraints_for_op",
                return_value=ConstraintResult(),
            ),
            patch.object(work_division_module, "_compute_span_floors", return_value={}),
            patch(
                "torch_spyre._inductor.scratchpad.allocator._split_fits_sticks",
                return_value=True,
            ),
        ):
            division_map = allocator._division_map(graph, program=LoopProgram(graph))

        self.assertEqual(
            division_map.divisions[op.name],
            [CoreDivisionAndTiling(splits={i2: 4})],
        )

    def test_a_division_the_tiled_graph_cannot_state_is_unsupported(self):
        # The tilings are applied by then, so a SolveError would send the
        # first-fit fallback onto a graph the solve rewrote.
        violation = "buf0: the division d0:4 splits a dim its tile no longer iterates"
        with (
            patch.object(
                apply_plan_module, "planned_splits", return_value=({}, [violation])
            ),
            self.assertRaisesRegex(Unsupported, violation),
        ):
            apply_plan_module.commit_divisions(
                graph_of([], 0), MagicMock(operations=[])
            )

    def test_no_enumerable_candidates_keeps_legal_fixed_division(self):
        op = MagicMock(spec=ComputedBuffer)
        op.name = "empty_candidates"
        op.data = MagicMock(spec=Pointwise)
        rw = MagicMock()
        rw.writes = [MagicMock(index=0)]
        rw.reads = []
        allocator = CoOptimizingAllocator(_UNBUILT_SOLVER, size=1)

        fixed = CoreDivisionAndTiling(splits={1: 2})
        with (
            patch(
                "torch_spyre._inductor.scratchpad.allocator.op_read_writes",
                return_value=rw,
            ),
            patch(
                "torch_spyre._inductor.scratchpad.allocator._fixed_core_division",
                return_value=fixed,
            ),
            patch(
                "torch_spyre._inductor.scratchpad.allocator."
                "enumerate_work_division_candidates",
                return_value=[],
            ),
            patch(
                "torch_spyre._inductor.scratchpad.allocator._split_option_is_legal",
                return_value=True,
            ),
        ):
            # Not an enumeration, so a solver may not generate divisions for
            # this op: the committed one is all it is allowed.
            self.assertEqual(
                allocator._enumerate_core_divisions(op, max_cores=32),
                ([fixed], False),
            )

    def test_over_budget_candidate_menu_is_rejected(self):
        """An over-budget division must not reach the menu. Nothing downstream
        catches one: both engines pin an op's split symbols to a single enumerated
        candidate, and ``_matmul_split_cost``'s budget guard no-ops on symbolic
        splits, so an over-budget candidate is scored NEGATIVE and a minimizing
        solve prefers it (issue #4387). The prune path is the one that could admit
        one -- ``_legal_split_options`` tests stick validity and hard domains, never
        a core budget -- so it is the one exercised here.
        """
        batch, m = _isym("batch"), _isym("m")
        op = _computed_buffer((4, 64), name="over_budget_out")
        graph = MagicMock(operations=[op])
        allocator = CoOptimizingAllocator(_UNBUILT_SOLVER, size=1, prune=True)
        over_budget = {batch: 4, m: 16}  # 64 cores against a 32-core budget
        rw = MagicMock(
            writes=[MemoryDep(op.name, 64 * batch + m, (batch, m), (4, 64))],
            reads=[],
        )

        with (
            patch.object(allocator_module.config, "sencores", 32),
            patch(
                "torch_spyre._inductor.scratchpad.allocator."
                "ops_in_offset_mutation_component",
                return_value=set(),
            ),
            patch(
                "torch_spyre._inductor.scratchpad.allocator."
                "_find_distinct_matmul_splits",
                return_value=((), ()),
            ),
            patch(
                "torch_spyre._inductor.scratchpad.allocator._enum_split_options",
                return_value=[over_budget],
            ),
            patch(
                "torch_spyre._inductor.scratchpad.allocator.op_read_writes",
                return_value=rw,
            ),
            # ``_core_division`` reads the write dep from ``work_division``.
            patch.object(work_division_module, "op_read_writes", return_value=rw),
            patch(
                "torch_spyre._inductor.scratchpad.allocator._split_fits_sticks",
                return_value=True,
            ),
            patch(
                "torch_spyre._inductor.scratchpad.allocator._split_option_is_legal",
                return_value=True,
            ),
            self.assertRaisesRegex(
                AssertionError, r"over_budget_out: .*over the 32-core budget"
            ),
        ):
            allocator._division_map(graph, program=LoopProgram(graph))

    def test_a_tiling_the_applied_graph_outgrew_is_refused(self):
        """A tiled buffer's applied footprint must fit the one it was placed at."""
        spec = TileSpec((TileAxis(0, 4),))
        buf = box(
            name="buf0",
            size=1024,
            uses=[0, 1],
            first_use_is_read=False,
            residency_reason=None,
            core_divisions=[CoreDivisionAndTiling(tiling=spec)],
            chosen_division=0,
        )
        graph = graph_of([buf], 0)
        lowering = SimpleNamespace(
            get_buffer=lambda name: SimpleNamespace(
                layout=SimpleNamespace(device_layout=object())
            )
        )
        # Priced at 1024 bytes over 1 core x 4 tiles = 256; a smaller applied
        # footprint fits the interval.
        for applied in (256, 128):
            with patch.object(
                apply_plan_module, "get_device_size_in_bytes", return_value=applied
            ):
                apply_plan_module.check_priced_footprints(graph, lowering)
        # The graph kept the full extent: the address is spaced for a quarter of
        # what will be written there.
        with (
            patch.object(
                apply_plan_module, "get_device_size_in_bytes", return_value=1024
            ),
            self.assertRaises(Unsupported) as caught,
        ):
            apply_plan_module.check_priced_footprints(graph, lowering)
        self.assertIn("buf0", str(caught.exception))


class TestDeferredWorkDivision(unittest.TestCase):
    """Work division left to the co-optimizing LX solve (``defer_work_division``)."""

    def test_solve_decides_work_division_matches_select_allocator(self):
        """The predicate holds exactly where ``select_allocator`` builds a
        ``CoOptimizingAllocator`` that chooses every split itself, and never
        when LX planning is off or the config is refused."""
        from torch_spyre._inductor.optimizer.solver import ilp_solver_ortools

        # Forcing ortools absent covers the cpsat fallback on every host; the
        # present case runs only where ortools is installed.
        ortools_states = (
            (False, True) if ilp_solver_ortools.cp_model is not None else (False,)
        )
        solvers = ("bestfit", "firstfit", "simulated_annealing", "cpsat")
        cases = itertools.product(
            (True, False),
            (True, False),
            # "bogus" is unknown: select_allocator's ValueError to raise.
            (*solvers, "bogus"),
            ortools_states,
        )
        for lx_planning, co_optimizing, solver, ortools in cases:
            with (
                self.subTest(
                    lx_planning=lx_planning,
                    co_optimizing=co_optimizing,
                    solver=solver,
                    ortools=ortools,
                ),
                allocator_module.config.patch(
                    lx_planning=lx_planning,
                    co_optimizing_lx_planning=co_optimizing,
                    layout_solver=solver,
                    _cpsat_warn_on_cost_expr=False,
                ),
                ExitStack() as stack,
            ):
                if not ortools:
                    stack.enter_context(
                        patch.object(ilp_solver_ortools, "cp_model", None)
                    )
                try:
                    allocator = allocator_module.select_allocator()
                except ValueError:
                    # Refused: the compile fails and nothing is planned.
                    allocator = None
                expected = (
                    lx_planning
                    and isinstance(allocator, CoOptimizingAllocator)
                    and not allocator.prune
                )
                self.assertEqual(
                    allocator_module.solve_decides_work_division(), expected
                )

    def test_pinned_op_keeps_the_pass_split(self):
        """An op the allocator pins ends with the split ``_distribute_work``
        commits up front, though with work division deferred only the pin
        divides it.

        Reading a slice at a constant offset (``s`` below, the graph of
        ``test_sliced_intermediate_is_correct``) pins the reader as an "offset
        slice read". The graph is compiled with work division deferred and
        with it committed up front, and every pinned op must end with the same
        split. A split above one on a sliced read shows the deferred op was
        divided at all, not left at its span floor.
        """
        try:
            from ortools.sat.python import cp_model  # noqa: F401
        except ImportError:
            self.skipTest("work division is deferred to the CP-SAT solver (ortools)")

        def fn(x):
            t = torch.exp(x)
            s = t[:, :, 32:96]
            return s.clone() + s

        x = torch.rand((128, 192, 256), dtype=torch.float16).to("spyre")

        def compile_and_capture(defer: bool):
            """Each pin's reason, the ops a pin divided, and every op's final
            split, by op name."""
            pins: dict[str, str] = {}
            divided_by_pin: set[str] = set()
            splits: dict[str, dict[str, int]] = {}
            real_legal_fixed = allocator_module._legal_fixed_division
            real_divide = allocator_module.divide_deferred_op
            real_finalize = passes.finalize_work_division_for_scheduler

            def legal_fixed(op, fixed, reason):
                pins[op.get_name()] = reason
                return real_legal_fixed(op, fixed, reason)

            def divide(graph, op):
                if op.get_name() in work_division_module.deferred_work_division(graph):
                    divided_by_pin.add(op.get_name())
                real_divide(graph, op)

            def finalize(graph):
                for op in flat_view(graph.operations):
                    ownership = getattr(op, "iteration_space_ownership", None)
                    if ownership is not None:
                        splits[op.get_name()] = {
                            str(symbol): factor
                            for symbol, factor in ownership.work_slices.items()
                        }
                real_finalize(graph)

            torch._dynamo.reset()
            with ExitStack() as stack:
                stack.enter_context(fresh_cache())
                stack.enter_context(
                    torch._inductor.config.patch(force_disable_caches=True)
                )
                stack.enter_context(
                    patch.object(allocator_module, "_legal_fixed_division", legal_fixed)
                )
                stack.enter_context(
                    patch.object(allocator_module, "divide_deferred_op", divide)
                )
                stack.enter_context(
                    patch.object(
                        passes,
                        "finalize_work_division_for_scheduler",
                        finalize,
                    )
                )
                if not defer:
                    stack.enter_context(
                        patch.object(
                            passes,
                            "solve_decides_work_division",
                            return_value=False,
                        )
                    )
                torch.compile(fn)(x).cpu()
            return pins, divided_by_pin, splits

        self.addCleanup(torch._dynamo.reset)
        with allocator_module.config.patch(
            lx_planning=True,
            co_optimizing_lx_planning=True,
            layout_solver="cpsat",
            sencores=32,
            _cpsat_warn_on_cost_expr=False,
        ):
            self.assertTrue(allocator_module.solve_decides_work_division())
            pins, divided_by_pin, deferred = compile_and_capture(defer=True)
            upfront_pins, upfront_divided, upfront = compile_and_capture(defer=False)

        sliced = {
            name for name, reason in pins.items() if reason == "offset slice read"
        }
        self.assertTrue(sliced, f"no op was pinned as an offset slice read: {pins}")
        self.assertEqual(pins, upfront_pins)
        # Up front, the passes divided every op before the allocator ran.
        self.assertEqual(upfront_divided, set())
        self.assertLessEqual(sliced, divided_by_pin)
        for name in sorted(pins):
            with self.subTest(op=name, reason=pins[name]):
                self.assertEqual(deferred.get(name), upfront.get(name))
        self.assertTrue(
            any(factor > 1 for name in sliced for factor in deferred[name].values()),
            "every sliced read runs on one core, so its split cannot tell the "
            f"pass's split from none: {[deferred[name] for name in sorted(sliced)]}",
        )


class _SqueezingPostStickify:
    """Stands in for ``tile_groups``: divides each grouped op's
    ranges by ``tiling``, which is the part of the apply that renumbers its
    iteration symbols."""

    def __init__(self, tiling):
        self.tiling = tiling

    def __call__(self, graph, groups, group_idx_offset):
        from torch_spyre._inductor.wsr.coarse_tile import _divide_ranges

        for group_ops, _levels in groups:
            for op in group_ops:
                for level in self.tiling.axes:
                    _divide_ranges(op, sympy.Integer(level.count), [level.host_dim])


class _ReplacingPostStickify(_SqueezingPostStickify):
    """Also swaps each op for a new object, as the apply does for an op it
    redirects to a companion's full buffer (``replace_computed_buffer_body``)."""

    def __call__(self, graph, groups, group_idx_offset):
        from torch_spyre._inductor.pass_utils import replace_computed_buffer_body

        super().__call__(graph, groups, group_idx_offset)
        for op in list(graph.operations):
            replace_computed_buffer_body(
                op, op.data, graph.operations, pass_name="test"
            )


class _RefusingPostStickify(_SqueezingPostStickify):
    def __call__(self, graph, groups, group_idx_offset):
        raise Unsupported("coarse tiling: tiled cannot take this tiling")


class TestTiledSplitsAfterAUnitTile(unittest.TestCase):
    """A tile that shrinks a dim to extent 1 drops that dim's loop symbol and
    renumbers every later one. The splits the solve chose, keyed by the
    pre-apply symbols, must still commit on the axes they were chosen for."""

    @contextmanager
    def _applied(
        self,
        sizes,
        tiling,
        splits_by_position,
        post_stickify=_SqueezingPostStickify,
    ):
        from torch._inductor.sizevars import SizeVarAllocator
        from torch._inductor.virtualized import V, ops

        from torch_spyre._inductor.pass_utils import iteration_space_from_op
        from torch_spyre._inductor.scratchpad import coarse_tiling

        strides = [math.prod(sizes[i + 1 :]) for i in range(len(sizes))]

        def inner_fn(index):
            return ops.load("x", sum(s * i for s, i in zip(strides, index)))

        with V.set_graph_handler(
            SimpleNamespace(sizevars=SizeVarAllocator(), name_to_buffer={})
        ):
            op = ComputedBuffer(
                name="tiled",
                layout=FixedLayout(torch.device("cpu"), torch.float16, sizes),
                data=Pointwise(
                    device=torch.device("cpu"),
                    dtype=torch.float16,
                    inner_fn=inner_fn,
                    ranges=[sympy.Integer(s) for s in sizes],
                ),
            )
            op.operation_name = op.name
            op.iteration_space_ownership = None
            before = list(iteration_space_from_op(op))
            graph = MagicMock(operations=[op], get_buffer={op.name: op}.__getitem__)
            allocation = [
                box(
                    name=op.name,
                    size=2 * math.prod(sizes),
                    uses=[0],
                    core_divisions=[
                        CoreDivisionAndTiling(
                            splits={
                                before[p]: f for p, f in splits_by_position.items()
                            },
                            tiling=tiling,
                        )
                    ],
                    chosen_division=0,
                )
            ]
            with (
                patch.object(coarse_tiling, "tile_groups", post_stickify(tiling)),
                patch.object(
                    apply_plan_module, "commit_iteration_space_ownership"
                ) as commit,
            ):
                coarse_tiling.apply_chosen_tilings(graph, allocation)
                yield SimpleNamespace(
                    graph=graph, allocation=allocation, op=op, commit=commit
                )

    @staticmethod
    def _by_extent(op, splits):
        from torch_spyre._inductor.pass_utils import iteration_space_from_op

        extents = iteration_space_from_op(op)
        return {int(extents[sym]): factor for sym, factor in splits.items()}

    def _committed(self, applied):
        apply_plan_module.commit_divisions(
            graph_of(applied.allocation, 0), applied.graph
        )
        return {
            c.args[0].get_name(): self._by_extent(c.args[0], c.args[1])
            for c in applied.commit.call_args_list
        }

    def test_splits_follow_their_axes_past_a_squeezed_dim(self):
        with self._applied(
            [4, 64, 256, 128],
            TileSpec((TileAxis(host_dim=0, count=4),)),
            {1: 16, 2: 2},
        ) as applied:
            # Positionally re-read, these would land 16 on the 256 axis and 2
            # on the 128 stick axis.
            self.assertEqual(self._committed(applied), {"tiled": {64: 16, 256: 2}})

    def test_a_split_on_the_only_other_axis_survives(self):
        with self._applied(
            [32, 1024], TileSpec((TileAxis(host_dim=0, count=32),)), {1: 4}
        ) as applied:
            self.assertEqual(self._committed(applied), {"tiled": {1024: 4}})

    def test_the_live_op_is_marked_as_jointly_tiled(self):
        with self._applied(
            [32, 1024],
            TileSpec((TileAxis(host_dim=0, count=32),)),
            {1: 4},
            post_stickify=_ReplacingPostStickify,
        ) as applied:
            (live,) = applied.graph.operations
            self.assertIsNot(live, applied.op)
            self.assertTrue(getattr(live, JOINT_TILING_AND_DIVISION_ATTR, False))

    def test_a_refusal_names_the_chosen_tilings(self):
        tiling = TileSpec((TileAxis(host_dim=0, count=32),))
        with (
            self.assertRaises(Unsupported) as caught,
            self._applied(
                [32, 1024], tiling, {1: 4}, post_stickify=_RefusingPostStickify
            ),
        ):
            pass
        self.assertEqual(
            caught.exception.__notes__,
            [f"auto_coarse_tiling chose: tiled={tiling.label}"],
        )

    @staticmethod
    def _minted(name, sizes, source):
        """A copy op the apply would mint, over ``sizes``, reading ``source``."""
        from torch._inductor.virtualized import ops

        strides = [math.prod(sizes[i + 1 :]) for i in range(len(sizes))]
        copy = ComputedBuffer(
            name=name,
            layout=FixedLayout(torch.device("cpu"), torch.float16, sizes),
            data=Pointwise(
                device=torch.device("cpu"),
                dtype=torch.float16,
                inner_fn=lambda index: ops.load(
                    source, sum(s * i for s, i in zip(strides, index))
                ),
                ranges=[sympy.Integer(s) for s in sizes],
            ),
        )
        copy.operation_name = copy.name
        setattr(copy, JOINT_TILING_AND_DIVISION_ATTR, True)
        return copy

    def test_the_copy_out_takes_its_tiled_ops_splits(self):
        with self._applied(
            [4, 64, 256, 128],
            TileSpec((TileAxis(host_dim=0, count=4),)),
            {1: 16, 2: 2},
        ) as applied:
            copy = self._minted("coarse_tile_copy_tiled", [1, 64, 256, 128], "tiled")
            applied.graph.operations.append(copy)
            self.assertEqual(
                self._committed(applied)["coarse_tile_copy_tiled"], {64: 16, 256: 2}
            )


class TestFp8MatmulConsumerAlignment(unittest.TestCase):
    """#4752: an fp8 matmul's consumer adopts the matmul's view if no relayout can."""

    def setUp(self):
        self.m, self.n = _isym("m"), _isym("n")
        self.allocator = CoOptimizingAllocator(MagicMock(), size=1)

    def test_consumer_map(self):
        """Only direct readers of an fp8 matmul are aligned; operand producers
        keep their pin."""
        # mm, mm2: fp8 matmuls; total: sum; feeds also feeds mm2, so stays pinned.
        spec = "q-mm mm-mul mul-mul2 mm-feeds feeds-mm2 mm2-out q-total total-after"
        edges = [e.split("-") for e in spec.split()]
        kinds = {"mm": BATCH_MATMUL_FP8_OP, "mm2": BATCH_MATMUL_FP8_OP, "total": "sum"}
        names = dict.fromkeys(["q"] + [c for _, c in edges])
        ops = [_computed_buffer((1, 256), k, kinds.get(k), (128,)) for k in names]

        def rw(op, n=self.n):
            dep = [MemoryDep(p, n, (n,), (256,)) for p, c in edges if c == op.name]
            return MagicMock(writes=[MemoryDep(op.name, n, (n,), (256,))], reads=dep)

        with patch.multiple(allocator_module, op_read_writes=rw):
            seeds = allocator_module._fp8_matmul_consumer_seeds(
                MagicMock(operations=ops)
            )
            # No fp8 matmul, nothing to align.
            plain = [op for op in ops if op.name in ("q", "total", "after")]
            no_seeds = allocator_module._fp8_matmul_consumer_seeds(
                MagicMock(operations=plain)
            )
        found = {k: [s.name for s in v] for k, v in seeds.items()}
        self.assertEqual(found, {"mul": ["mm"], "out": ["mm2"]})
        self.assertEqual(no_seeds, {})

    def _align(
        self, seed_splits, fixed_splits, menu, n_seeds, consumer_reads_seed=True
    ):
        """Align consumer ``mul`` of ``n_seeds`` fp8 matmuls; ``{n: 7}`` is illegal."""
        m, n = self.m, self.n
        mm = [
            _computed_buffer((4, 4096), f"mm{i}", BATCH_MATMUL_FP8_OP, (128,))
            for i in range(n_seeds)
        ]
        out = MemoryDep("mm0", 4096 * m + n, (m, n), (4, 4096))
        rw = {
            "mm0": MagicMock(writes=[out], reads=[]),
            "mul": MagicMock(writes=[], reads=[out] if consumer_reads_seed else []),
        }
        fixed = {"mm0": seed_splits, "mul": fixed_splits}

        def view(op, dep, buf_name, division, prep_cache):
            splits = division.splits
            dims = [(0, splits.get(m, 1)), (1, splits.get(n, 1))]
            return (_physical_view(*[d for d in dims if d[1] > 1]), False, True)

        with (
            patch.object(allocator_module.config, "sencores", 32),
            patch.multiple(
                allocator_module,
                op_read_writes=lambda op: rw[op.name],
                _fixed_core_division=lambda op: CoreDivisionAndTiling(fixed[op.name]),
                _split_option_is_legal=lambda _, splits: splits != {n: 7},
            ),
            # The edge (build_residency_edge, match_pairs) is in work_division.
            patch.multiple(
                work_division_module,
                _view_for_div=view,
                op_read_writes=lambda op: rw[op.name],
            ),
            patch.object(
                self.allocator,
                "_enumerate_core_divisions",
                return_value=([CoreDivisionAndTiling(s) for s in menu], True),
            ),
        ):
            consumer = _computed_buffer((4, 4096), "mul")
            got = self.allocator._seed_aligned_division(consumer, mm, (), (), 32, {})
        return None if got is None else got.splits

    def test_alignment_rule(self):
        """Re-divide the consumer only if the views differ and no relayout can
        bridge the core counts."""
        m, n = self.m, self.n
        menu = [{n: 32}, {n: 28}, {n: 16}, {n: 14}, {n: 7}, {}]
        cases = {  # name: (matmul splits, consumer splits, menu, fp8 seeds, expected)
            "28->32, 32 % 28 != 0: align": ({n: 28}, {n: 32}, menu, 1, {n: 28}),
            "14->28, not every core: align": ({n: 14}, {n: 28}, menu, 1, {n: 14}),
            "single-core matmul: align": ({}, {n: 2}, menu, 1, {}),
            "views already match": ({n: 14}, {n: 14}, menu, 1, None),
            "16->32 broadcast bridges": ({n: 16}, {n: 32}, menu, 1, None),
            "equal cores, other view": ({m: 4, n: 8}, {n: 32}, menu, 1, None),
            "no matching candidate": ({n: 14}, {n: 28}, menu[:2], 1, None),
            "only match is illegal": ({n: 7}, {n: 28}, menu, 1, None),
            "two fp8 matmuls": ({n: 28}, {n: 32}, menu, 2, None),
        }
        for name, (seed, fixed, menu_, n_seeds, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(self._align(seed, fixed, menu_, n_seeds), expected)
        with self.subTest("consumer does not read the matmul output: no edge"):
            self.assertIsNone(self._align({n: 28}, {n: 32}, menu, 1, False))

    def test_division_map_aligns_only_fp8_group_consumers(self):
        """Only fp8-group consumers are offered alignment; ops pinned for another
        reason keep their pin."""
        ops = {k: _computed_buffer((1, 4096), k) for k in ("mm", "mul", "mul2", "kbi")}
        fixed, aligned = (
            CoreDivisionAndTiling({self.n: 32}),
            CoreDivisionAndTiling({self.n: 28}),
        )
        group = dict.fromkeys(("mm", "mul", "mul2"), "fp8 matmul layout group")
        group["kbi"] = "keep_by_index layout group"  # reads mm too, keeps its pin
        with (
            patch.multiple(
                allocator_module,
                ops_in_offset_mutation_component=lambda graph: set(),
                _find_distinct_matmul_splits=lambda ops: ((), ()),
                _fused_layout_group_ops=lambda graph, seeds: group,
                _fp8_matmul_consumer_seeds=lambda g: {
                    name: [ops["mm"]] for name in ("mul", "mul2", "kbi")
                },
                _fixed_core_division=lambda op: fixed,
                _split_option_is_legal=lambda op, splits: True,
            ),
            patch.object(  # mul aligns; mul2 finds nothing and keeps its own
                self.allocator,
                "_seed_aligned_division",
                side_effect=lambda op, *_: aligned if op.name == "mul" else None,
            ) as align,
        ):
            graph = MagicMock(operations=list(ops.values()))
            division_map = self.allocator._division_map(
                graph, program=LoopProgram(graph)
            )
        self.assertEqual(
            division_map.divisions,
            {"mm": [fixed], "mul": [aligned], "mul2": [fixed], "kbi": [fixed]},
        )
        # All pinned, so no solver may generate other divisions for them.
        self.assertEqual(division_map.enumerated, set())
        self.assertEqual(
            [c.args[0].name for c in align.call_args_list], ["mul", "mul2"]
        )


class TestFp8MatmulConsumerAlignmentOnDevice(unittest.TestCase):
    def test_small_m1_matmul_output_stays_in_lx(self):
        """M=1 K=128 N=1792: matmul on 14 cores, consumer on 28, no relayout bridges
        them; the consumer must align to 14 and the output stay in LX."""
        torch.manual_seed(0)
        a = (torch.randn(1, 128) * 0.5).half()
        b = (torch.randn(128, 1792) * 0.5).half()
        bias = (torch.randn(1792) * 0.1).half()
        s = torch.tensor([0.1], dtype=torch.float16)  # scale_a == scale_b
        dev = torch.device("spyre")

        def scaled_mm(qa, qb, sa, sb, bias):
            return torch.ops.aten._scaled_mm(
                qa, qb, scale_a=sa, scale_b=sb, bias=bias, out_dtype=torch.float16
            )

        plan = allocator_module.CoOptimizingAllocator.plan_allocation
        planned = []

        def plan_and_record(allocator, graph, **kwargs):
            plan(allocator, graph, **kwargs)
            seeds = allocator_module._fp8_matmul_consumer_seeds(graph)
            planned.extend(
                "lx" in mm.get_layout().allocation for (mm,) in seeds.values()
            )

        torch._dynamo.reset()
        lx = {
            "lx_planning": True,
            "co_optimizing_lx_planning": True,
            "layout_solver": "cpsat",
        }
        with fresh_cache(), allocator_module.config.patch(sencores=32, **lx):
            qa = torch.compile(
                lambda x, s: torch.ops.spyre.quantize_fp8_with_scale(x, s)
            )(a.to(dev), s.to(dev))
            qb = torch.compile(
                lambda x, s: torch.ops.spyre.quantize_weight_fp8_with_scale(x, s)
            )(b.to(dev), s.to(dev))
            with (
                patch(
                    "torch_spyre._inductor.scheduler.demote_lx_relayout_group",
                    wraps=lx_relayout.demote_lx_relayout_group,
                ) as demote,
                patch.object(
                    allocator_module.CoOptimizingAllocator,
                    "plan_allocation",
                    plan_and_record,
                ),
            ):
                out = torch.compile(scaled_mm)(
                    qa, qb, s.to(dev), s.to(dev), bias.to(dev)
                )
        self.assertEqual(planned, [True])  # one consumer; its fp8 matmul output in LX
        demote.assert_not_called()

        def q(x):
            return (x / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()

        ref = (q(a) @ q(b)) * (s.float() * s.float()) + bias.float()
        # |ref| <= ~10; measured max abs err 0.26 (fp16 output rounding alone: 0.004).
        # It passes via rtol: atol + rtol * |ref| allows ~0.65 where |ref| = 5.45.
        torch.testing.assert_close(out.cpu().float(), ref, atol=0.1, rtol=0.1)


class TestTopKConstraints(unittest.TestCase):
    def test_topk_exposes_all_per_core_legal_k_splits(self):
        k, search = _isym("k"), _isym("search")
        op = _computed_buffer(
            (8, 16),
            reduction_type="topkvalue",
            reduction_ranges=(search,),
        )
        input_td = _tensor_dep("input", (16,), (search,))
        output_td = _tensor_dep("output", (8,), (k,))
        ctx = _make_context(
            op,
            output_td,
            input_tds=[input_td],
            it_space={k: 8, search: 16},
            reduction_vars=[search],
        )
        self.assertIs(type(rules_module.node_for_op(op)), TopKNode)
        result = _rule_result(Restriction.TOPK_SPLITS, ctx)
        self.assertEqual(result.allowed_splits[search], frozenset({1}))
        self.assertEqual(result.allowed_splits[k], frozenset({2, 4, 8}))

    def test_topk_with_no_legal_k_split_raises_as_before(self):
        k, search = _isym("k"), _isym("search")
        op = _computed_buffer(
            (37, 16),
            reduction_type="topkindex",
            reduction_ranges=(search,),
        )
        ctx = _make_context(
            op,
            _tensor_dep("output", (37,), (k,)),
            input_tds=[_tensor_dep("input", (16,), (search,))],
            it_space={k: 37, search: 16},
            reduction_vars=[search],
        )
        with self.assertRaisesRegex(Unsupported, r"topk\(k=37\): no divisor within"):
            _rule_result(Restriction.TOPK_SPLITS, ctx)

    def test_other_reductions_carry_no_topk_rule(self):
        search = _isym("search")
        op = _computed_buffer((8, 16), reduction_type="sum", reduction_ranges=(search,))
        node = rules_module.node_for_op(op)
        self.assertIs(type(node), ReductionNode)
        self.assertNotIn(Restriction.TOPK_SPLITS, type(node).RESTRICTIONS)
        self.assertIn(Restriction.TOPK_SPLITS, TopKNode.RESTRICTIONS)

    def test_default_planner_uses_largest_allowed_k_split(self):
        k, search = _isym("k"), _isym("search")
        splits = multi_dim_iteration_space_split(
            {k: 8, search: 16},
            32,
            [k],
            [search],
            allowed_splits={search: frozenset({1}), k: frozenset({2, 4, 8})},
        )
        self.assertEqual(splits[k], 8)
        self.assertEqual(splits[search], 1)


class TestScanAxisUnsplit(unittest.TestCase):
    """SCAN_AXIS_UNSPLIT keeps the dim a scan runs along on one core."""

    def _split(self, scan_var, it_space):
        node = ScanNode(name="scan_out", size=0, uses=[], scan_var=scan_var)
        ctx = _make_context(
            _computed_buffer((4, 8), name="scan_out"),
            _tensor_dep("scan_out", (4, 8), tuple(it_space)),
            it_space=it_space,
        )
        return rules_module.splits_while_stuck(
            node, Restriction.SCAN_AXIS_UNSPLIT, ctx
        )[1]

    def test_a_scan_op_makes_a_scan_node_naming_its_dim(self):
        scanned = _isym("scanned")
        op = _computed_buffer((4, 8), name="scan_out")
        op.data = MagicMock(spec=Scan)
        with patch(
            "torch_spyre._inductor.optimizer.nodes.find_scan_var",
            return_value=scanned,
        ):
            node = rules_module.node_for_op(op)
        self.assertIs(type(node), ScanNode)
        self.assertEqual(node.scan_var, scanned)

    def test_the_scanned_dim_is_pinned_to_one(self):
        rows, scanned = _isym("rows"), _isym("scanned")
        result = self._split(scanned, {rows: 4, scanned: 8})
        self.assertEqual(result.allowed_splits, {scanned: frozenset({1})})

    def test_a_scan_symbol_outside_the_iteration_space_is_unsupported(self):
        rows = _isym("rows")
        with self.assertRaisesRegex(
            Unsupported,
            r": scan_out \(scan\): scan symbol scanned is not in the iteration space",
        ):
            self._split(_isym("scanned"), {rows: 4})

    def test_a_scan_that_could_not_name_its_dim_raises_when_the_rule_runs(self):
        error = Unsupported("scan_out: scan with 2 scan dims")
        with self.assertRaises(Unsupported) as raised:
            self._split(error, {_isym("rows"): 4})
        self.assertIs(raised.exception, error)


class TestIndirectAccessSplitDomains(unittest.TestCase):
    # A compute node's ``indirect_unsplit`` is derived where the node is made.
    _PATCH_TARGET = (
        "torch_spyre._inductor.optimizer.nodes.indirect_forbidden_split_syms"
    )

    _PLACEHOLDER_OP = _computed_buffer((128,), name="indirect_placeholder_buf")
    _PLACEHOLDER_TD = _tensor_dep(
        "indirect_placeholder_buf", (128,), (_isym("_placeholder"),)
    )

    def test_restricts_only_indirect_forbidden_dims(self):
        data_dim, partial_entry = _isym("data_dim"), _isym("partial_entry")
        ctx = _make_context(
            self._PLACEHOLDER_OP,
            self._PLACEHOLDER_TD,
            it_space_adjusted={data_dim: 4, partial_entry: 8, _isym("entry"): 16},
        )
        with patch(self._PATCH_TARGET, return_value={data_dim, partial_entry}):
            result = _rule_result(Restriction.INDIRECT_ACCESS, ctx)
        self.assertEqual(
            result.allowed_splits,
            {data_dim: frozenset({1}), partial_entry: frozenset({1})},
        )

    def test_rule_raises_what_deriving_the_field_raised(self):
        """Making the node never raises; the rule raises in its slot, as the old
        function did when it asked the op."""
        ctx = _make_context(self._PLACEHOLDER_OP, self._PLACEHOLDER_TD)
        error = Unsupported("no index layout")
        with patch(self._PATCH_TARGET, side_effect=error):
            node = rules_module.node_for_op(ctx.op)
        self.assertIs(node.indirect_unsplit, error)
        with self.assertRaises(Unsupported) as raised:
            rules_module.splits_while_stuck(node, Restriction.INDIRECT_ACCESS, ctx)
        self.assertIs(raised.exception, error)

    def test_restickify_carries_no_indirect_rule(self):
        """A restickify is a plain copy: it never reads through an index."""
        self.assertIn(Restriction.INDIRECT_ACCESS, ComputeNode.RESTRICTIONS)
        self.assertNotIn(Restriction.INDIRECT_ACCESS, Restickify.RESTRICTIONS)

    def test_non_indirect_op_yields_no_domains(self):
        ctx = _make_context(self._PLACEHOLDER_OP, self._PLACEHOLDER_TD)
        with patch(self._PATCH_TARGET, return_value=set()):
            result = _rule_result(Restriction.INDIRECT_ACCESS, ctx)
        self.assertEqual(result.allowed_splits, {})


class TestDecodeWeightDelivery(unittest.TestCase):
    """Weight delivery for small-M decode matmuls, against the measured sweep.

    A decode projection streams its shared weight; how fast depends on how the
    split shares it. ``m`` cores splitting M read the same slice, the ``n * k``
    distinct slices stream in parallel, and a K split contends on the columns it
    shares. The flat 8-core cohort threshold priced M8 x N4 like M4 x N8 on
    gate_up (1626 vs 1357 us measured), and 16-core unshared splits at full bus
    (2470 vs ~1430 us). ``decode_matmul_sweep`` is the measured record.
    """

    @staticmethod
    def _weight_bytes(shape):
        K, N = DECODE_SHAPES[shape]
        return K * N * 2

    @staticmethod
    def _split_cost(shape, M, m, n, k):
        K, N = DECODE_SHAPES[shape]
        return _matmul_split_cost(
            (1, 1), (M, m), (N, n), (K, k), 32, shared_weight=True
        )

    def test_delivery_tracks_the_sweep(self):
        errors = sorted(
            abs(
                _decode_weight_delivery_us(self._weight_bytes(s), m * n * k, m, k) / us
                - 1
            )
            for (s, _M), rows in DECODE_SWEEP.items()
            for m, n, k, us in rows
        )
        self.assertLess(errors[len(errors) // 2], 0.05)  # median
        self.assertLess(errors[int(0.9 * len(errors))], 0.20)  # p90

    def test_sharing_by_eight_is_slower_than_by_four_on_gate_up(self):
        w = self._weight_bytes("gate_up")
        self.assertAlmostEqual(
            _decode_weight_delivery_us(w, 32, 4, 1), 1357, delta=0.05 * 1357
        )
        self.assertAlmostEqual(
            _decode_weight_delivery_us(w, 32, 8, 1), 1626, delta=0.10 * 1626
        )
        self.assertLess(
            self._split_cost("gate_up", 8, 4, 8, 1),
            self._split_cost("gate_up", 8, 8, 4, 1),
        )

    def test_unshared_splits_are_limited_by_their_reading_cores(self):
        w = self._weight_bytes("gate_up")
        on_16 = _decode_weight_delivery_us(w, 16, 1, 1)
        self.assertAlmostEqual(on_16, 2470, delta=0.08 * 2470)
        self.assertLess(_decode_weight_delivery_us(w, 32, 1, 1), 0.65 * on_16)

    def test_outside_the_measured_scope_the_estimate_is_unchanged(self):
        K, N = DECODE_SHAPES["gate_up"]
        m, n, k = 1, 8, 4
        for M, shared_weight, B in [
            (1, True, 1),
            (64, True, 1),
            (8, False, 1),
            (8, True, 4),
        ]:
            with self.subTest(M=M, shared_weight=shared_weight, B=B):
                self.assertFalse(_in_decode_delivery_scope(B, M, shared_weight))
                # The shipped cohort formula, restated: bytes at the peak times
                # the penalty.
                weights = 1 if shared_weight else B
                legacy = (
                    ((B * M * K + weights * K * N) * 2 + B * M * N * 2)
                    / (_HBM_BW_GBS * 1000)
                    * _matmul_multicast_penalty(max(m, n) if shared_weight else n)
                )
                self.assertAlmostEqual(
                    _matmul_hbm_us((B, 1), (M, m), (N, n), (K, k), shared_weight),
                    legacy,
                )

    def test_the_planner_picks_a_split_within_five_percent_of_the_best(self):
        for (shape, M), rows in sorted(DECODE_SWEEP.items()):
            with self.subTest(shape=shape, M=M):
                best = min(us for *_, us in rows)
                costs = {
                    (m, n, k): self._split_cost(shape, M, m, n, k)
                    for m, n, k, _ in rows
                }
                lowest = min(costs.values())
                # The planner may return any split it cannot tell from its optimum.
                tied = [
                    us for m, n, k, us in rows if costs[(m, n, k)] <= lowest * 1.005
                ]
                self.assertLessEqual(max(tied), best * 1.05)


def _division_key(division):
    """A division as comparable literals -- symbols are unorderable."""
    return (
        tuple(sorted(_by_name(division.output_splits).items())),
        tuple(sorted(_by_name(division.reduction_splits).items())),
    )


@contextmanager
def _space_for(case):
    """The generated split space for one candidate case, under its patches."""
    with case.patches():
        yield work_division_module.build_op_split_space(case.op, case.max_cores)


class TestOpSplitSpace(unittest.TestCase):
    """The generation seam: a space that admits exactly what the enumeration
    carries, and a move alphabet over it."""

    def test_space_admits_exactly_the_enumerated_candidates(self):
        """Generation changes when a candidate is materialized, not which
        candidates exist -- so the space and the menu have to agree, over the
        corpus that exercises every rule a candidate is judged by."""
        narrowed = []
        for case in _candidate_cases():
            with self.subTest(case.name):
                with _space_for(case) as space:
                    admitted = [
                        splits
                        for combo in itertools.product(
                            *(space.factor_domains[axis] for axis in space.axes)
                        )
                        if space.admits(splits := dict(zip(space.axes, combo)))
                    ]
                    whole_product = math.prod(
                        len(space.factor_domains[axis]) for axis in space.axes
                    )
                self.assertEqual(
                    [_by_name(s) for s in admitted],
                    [_by_name(c) for c in case.candidates],
                )
                narrowed.append(len(admitted) < whole_product)
        # At least one case must be narrowed by the whole-split rules rather
        # than by the per-axis domains alone.
        self.assertTrue(any(narrowed))

    def test_space_division_agrees_with_the_classifier(self):
        """:meth:`OpSplitSpace.division` derives the output/reduction roles once
        instead of per candidate; it owes the same answer as the classifier the
        menu is built with."""
        reductions = 0
        for case in _candidate_cases():
            with self.subTest(case.name), _space_for(case) as space:
                for splits in case.candidates:
                    expected = work_division_module._core_division(case.op, splits)
                    actual = space.division(splits)
                    self.assertEqual(_division_key(actual), _division_key(expected))
                    reductions += bool(expected.reduction_splits)
        self.assertGreater(reductions, 0, "no case splits a reduction axis")

    def test_op_axes_agree_with_the_classifier(self):
        """:func:`op_axes`, the space and the classifier name the same reduction
        axes, over the same corpus."""
        reductions = 0
        for case in _candidate_cases():
            with self.subTest(case.name), _space_for(case) as space:
                axes = op_axes(case.op)
                self.assertEqual([a.symbol for a in axes], list(case.it_space))
                marked = {a.symbol for a in axes if a.reduction}
                expected = work_division_module._core_division(
                    case.op, {a.symbol: 2 for a in axes}
                ).reduction_syms
                self.assertEqual(marked, expected)
                self.assertEqual(marked, set(space.axes) - space.output_axes)
                reductions += len(marked)
        self.assertGreater(reductions, 0, "no case has a reduction axis")

    def test_neighbours_are_the_one_axis_moves_inside_the_space(self):
        local = []
        for case in _candidate_cases():
            with self.subTest(case.name), _space_for(case) as space:
                for splits in case.candidates:
                    expected = {
                        _division_key(space.division(other))
                        for other in case.candidates
                        if sum(other[axis] != splits[axis] for axis in space.axes) == 1
                    }
                    actual = {
                        _division_key(division)
                        for division in space.neighbours(space.division(splits))
                    }
                    self.assertEqual(actual, expected, _by_name(splits))
                    local.append(len(expected) < len(case.candidates) - 1)
        # A move alphabet that reached every candidate from every candidate
        # would not be a local one, and the test would say nothing.
        self.assertTrue(any(local))

    def test_no_space_where_the_menu_would_carry_one_candidate(self):
        """The ops generation has nothing to offer are exactly the ops
        ``_enumerate_core_divisions`` leaves at their committed division."""
        not_a_buffer = MagicMock()
        other_data = MagicMock(spec=ComputedBuffer)
        other_data.data = MagicMock()
        for op in (not_a_buffer, other_data):
            self.assertIsNone(work_division_module.build_op_split_space(op, 32))
        case = next(c for c in _candidate_cases() if c.name == "two_dims")
        with patch.object(
            work_division_module,
            "work_division_context_for_op",
            side_effect=Unsupported("no iteration space"),
        ):
            self.assertIsNone(
                work_division_module.build_op_split_space(case.op, case.max_cores)
            )

    def test_nonlinear_write_symbol_is_an_output_axis_everywhere(self):
        """A symbol that appears in the write index only under ``FloorDiv`` or
        ``ModularIndexing`` has coefficient 0 there but is still an output axis.
        The space, the classifier, the scheduler encoder and its validator must
        all say so; the validator then rejects a split on it, since the
        coefficient transport has no key to carry it by."""
        s0, s1 = _isym("s0"), _isym("s1")
        read_index = 64 * s0 + s1
        for write_index in (
            FloorDiv(s0, 64) * 64 + s1,
            ModularIndexing(s0, 1, 64) * 64 + s1,
        ):
            with self.subTest(write_index=str(write_index)):
                self.assertEqual(write_index.coeff(s0), 0)
                op = _computed_buffer((128, 64), name="nonlinear_write")
                write = MemoryDep("nonlinear_write", write_index, (s0, s1), (128, 64))
                read = MemoryDep("nonlinear_read", read_index, (s0, s1), (128, 64))
                rw = SimpleNamespace(writes=[write], reads=[read])
                context = MagicMock()
                context.axes = [s0, s1]
                context.factor_domain.side_effect = lambda axis: [1, 2]
                splits = {s0: 2, s1: 1}
                with (
                    patch.object(
                        work_division_module, "op_read_writes", return_value=rw
                    ),
                    patch.object(
                        work_division_module,
                        "work_division_context_for_op",
                        return_value=context,
                    ),
                ):
                    space = work_division_module.build_op_split_space(op, 32)
                    expected = work_division_module._core_division(op, splits)
                self.assertEqual(space.output_axes, frozenset({s0, s1}))
                self.assertEqual(space.division(splits).reduction_syms, frozenset())
                self.assertEqual(expected.reduction_syms, frozenset())
                self.assertEqual(
                    pass_utils_module.splits_by_index_coeff(
                        splits, write_index, read_index
                    ),
                    ({}, {}),
                )
                self.assertEqual(
                    pass_utils_module.unrepresentable_splits_by_index_coeff(
                        splits, {s0: 128, s1: 64}, write_index, read_index
                    ),
                    ["output:s0=absent"],
                )


_SPEC_ON_DIM_0 = TileSpec((TileAxis(host_dim=0, count=2),))
_SPEC_ON_DIM_1 = TileSpec((TileAxis(host_dim=1, count=2),))


class TestOpSplitSpacePerTileFrame(unittest.TestCase):
    """A tiled division is judged in its per-tile frame. #4768's end-to-end
    shape: fp16 ``(1, 8195, 256, 64)`` on 4 cores overflows the span limit
    at every untiled split -- the span is measured on dim 1, and no factor of
    8195 = 5 * 11 * 149 fits 4 cores -- while dim 1 tiled 5 ways fits."""

    def test_a_tiling_admits_splits_the_untiled_op_cannot_take(self):
        shape = (1, 8195, 256, 64)
        op = _computed_buffer(shape)
        syms = [Symbol(f"d{i}", integer=True, nonnegative=True) for i in range(4)]
        index = sum(sym * stride for sym, stride in zip(syms, op.layout.stride))
        write = MemoryDep("buf0", index, tuple(syms), shape)
        op.get_read_writes = MagicMock(
            return_value=SimpleNamespace(reads=set(), writes={write})
        )
        space = work_division_module.build_op_split_space(
            op, 4, tiling=TilingSpace(max_dims=1, output_counts={1: [5]})
        )
        by_5 = TileSpec((TileAxis(host_dim=1, count=5),))

        def admitted(tiling):
            domains = [space.factor_domain(axis, tiling) for axis in space.axes]
            return [
                list(factors)
                for factors in itertools.product(*domains)
                if space.admits(dict(zip(space.axes, factors)), tiling)
            ]

        self.assertEqual(admitted(TileSpec()), [])
        self.assertEqual(admitted(by_5), [[1, 1, 1, 1], [1, 1, 2, 1], [1, 1, 4, 1]])


class TestOpSplitSpaceTiling(unittest.TestCase):
    """The tiling half of the space: a coarse tiling and a core division are
    one candidate, and the tiling narrows what the division may be."""

    def setUp(self):
        self.x, self.y = _isym("x"), _isym("y")
        # Host dim 0 has extent 8 -- four divisors untiled, fewer per tile.
        self.op = _computed_buffer((8, 128), name="tiled")
        self.case = _CandidateCase(
            name="tiling",
            op=self.op,
            it_space={self.x: 8, self.y: 128},
            output_td=_tensor_dep("tiled", (8, 128), (self.x, self.y)),
            max_cores=32,
            axes=(self.x, self.y),
            candidates=[],
            probes=[],
        )
        # The write dep the enumerator resolves the stick dim through.
        self.op.get_read_writes = MagicMock(
            return_value=SimpleNamespace(reads=set(), writes={self.case.output_td.dep})
        )
        self.tiling = TilingSpace(max_dims=2, output_counts={0: [2, 4]})

    @contextmanager
    def _space(self, tiling, coords=None):
        coords = [self.x, self.y] if coords is None else coords
        with (
            self.case.patches(),
            patch.object(work_division_module, "op_out_coords", return_value=coords),
            patch.object(coarse_tiling_module, "op_out_coords", return_value=coords),
            patch.object(
                coarse_tiling_module,
                "iteration_space_from_op",
                return_value=self.case.it_space,
            ),
        ):
            yield work_division_module.build_op_split_space(
                self.op, self.case.max_cores, tiling=tiling
            )

    def test_the_tiling_half_agrees_with_the_enumeration(self):
        """The seam ``test_space_admits_exactly_the_enumerated_candidates``
        pins for the split half: what the list carries, the space admits."""
        options = enumerate_tile_options(self.op, max_options=1000)
        self.assertGreater(len(options), 1)  # non-vacuity
        with self._space(build_tiling_space(self.op)) as space:
            for spec in options:
                self.assertTrue(space.admits_tiling(spec), spec.label)

    def test_a_dim_the_coords_do_not_resolve_is_not_offered(self):
        """``tile_counts`` could not narrow the axis such a dim cuts."""
        with self._space(self.tiling, coords=[sympy.Integer(0), self.y]) as space:
            self.assertTrue(space.tiling.is_empty)
            self.assertFalse(space.admits_tiling(_SPEC_ON_DIM_0))

    def test_a_tile_level_narrows_the_axis_it_cuts(self):
        """The ragged half: coarse tiling emits equal tiles, so a core split of
        a tiled axis has to divide the *per-tile* extent."""
        tiled = TileSpec((TileAxis(host_dim=0, count=4),))
        with self._space(self.tiling) as space:
            self.assertEqual(space.factor_domain(self.x), [1, 2, 4, 8])
            self.assertEqual(space.factor_domain(self.x, tiled), [1, 2])
            # The untouched axis keeps its whole domain.
            self.assertEqual(
                space.factor_domain(self.y, tiled), space.factor_domain(self.y)
            )
            self.assertTrue(space.admits({self.x: 4, self.y: 1}))
            self.assertFalse(space.admits({self.x: 4, self.y: 1}, tiled))
            self.assertTrue(space.admits({self.x: 2, self.y: 1}, tiled))

    def test_a_tiling_the_op_cannot_take_is_refused_with_its_splits(self):
        with self._space(self.tiling) as space:
            self.assertFalse(space.admits({self.x: 1, self.y: 1}, _SPEC_ON_DIM_1))
            self.assertFalse(space.admits_tiling(_SPEC_ON_DIM_1))

    def test_a_tiling_with_no_per_tile_context_is_refused_and_says_why(self):
        by_2 = TileSpec((TileAxis(host_dim=0, count=2),))
        by_4 = TileSpec((TileAxis(host_dim=0, count=4),))
        with self._space(self.tiling) as space:
            self.assertTrue(space.admits_tiling(by_2))  # non-vacuity
            with (
                patch.object(
                    work_division_module,
                    "work_division_context_for_op",
                    side_effect=Unsupported("no frame"),
                ),
                self.assertLogs(work_division_module.logger, level="DEBUG") as logs,
            ):
                self.assertFalse(space.admits_tiling(by_4))
        self.assertIn(f"dropping tiling {by_4} on tiled: ", logs.output[0])
        self.assertIn("no frame", logs.output[0])

    def test_a_step_moves_one_axis_or_one_level_but_never_both(self):
        untiled = TileSpec()
        with self._space(self.tiling) as space:
            seed = space.division({self.x: 2, self.y: 1})
            moves = space.neighbours(seed)
            for division in moves:
                changed_tiling = division.tiling != untiled
                changed_splits = division.output_splits != seed.output_splits
                self.assertNotEqual(changed_tiling, changed_splits, division.label)
            # Both kinds are offered, and a tiling step keeps the splits.
            self.assertIn(
                (2, TileSpec((TileAxis(host_dim=0, count=2),))),
                [(d.output_splits.get(self.x, 1), d.tiling) for d in moves],
            )
            self.assertIn(4, [d.output_splits.get(self.x, 1) for d in moves])

    def test_the_split_steps_at_a_tiling_stay_inside_its_narrower_domain(self):
        tiled = TileSpec((TileAxis(host_dim=0, count=4),))
        with self._space(self.tiling) as space:
            at_tiling = space.neighbours(space.division({self.x: 1}, tiled))
            for division in at_tiling:
                if division.tiling == tiled:
                    self.assertIn(division.output_splits.get(self.x, 1), (1, 2))

    def test_without_a_tiling_space_nothing_is_tiled_and_nothing_is_offered(self):
        """What every engine but the SA co-optimizer gets: the answers are
        the ones a space that never knew about tilings gave."""
        with self._space(None) as space:
            self.assertFalse(space.admits_tiling(_SPEC_ON_DIM_0))
            self.assertFalse(space.admits({self.x: 1}, _SPEC_ON_DIM_0))
            self.assertEqual(space.tiling_options(TileSpec()), [])
            seed = space.division({self.x: 2, self.y: 1})
            self.assertTrue(all(d.tiling.is_untiled for d in space.neighbours(seed)))


class TestAxisByHostDim(unittest.TestCase):
    """``TileAxis.host_dim`` indexes ``op_out_coords``, and the axis a level
    cuts is read off it by the lowering's own resolver."""

    def setUp(self):
        self.d0, self.d1, self.d2 = _isym("d0"), _isym("d1"), _isym("d2")

    def _mapping(self, coords, axes):
        with (
            patch.object(work_division_module, "op_out_coords", return_value=coords),
            patch.object(coarse_tiling_module, "op_out_coords", return_value=coords),
            patch.object(
                coarse_tiling_module,
                "iteration_space_from_op",
                return_value=dict.fromkeys(axes, 1),
            ),
        ):
            return work_division_module._axis_by_host_dim(MagicMock(), axes)

    def test_a_size_1_dim_shifts_the_frame(self):
        # No symbol is minted for a size-1 dim, so host 1 is the axis ``d0``
        # cuts; a positional frame would map it to ``d1``.
        axes = [self.d0, self.d1, self.d2]
        self.assertEqual(
            self._mapping([sympy.Integer(0), self.d0, self.d1, self.d2], axes),
            {1: self.d0, 2: self.d1, 3: self.d2},
        )

    def test_only_a_single_known_axis_resolves(self):
        other = _isym("other")
        self.assertEqual(
            self._mapping([self.d0 * 8 + self.d1, other, self.d2], [self.d0, self.d2]),
            {2: self.d2},
        )


class TestResidencyEdgeInversion(unittest.TestCase):
    """Propagating a division across an edge by *constructing* the other end's
    division instead of scanning its menu for a compatible entry."""

    def setUp(self):
        self.x, self.y, self.k = _isym("x"), _isym("y"), _isym("k")
        self.r, self.c = _isym("r"), _isym("c")
        shape = (8, 128)  # 128 fp16 elements = 2 sticks, so both dims can split
        self.producer = _computed_buffer(shape, name="p")
        self.consumer = _computed_buffer(shape, name="cons")
        layout = _fixed_tiled_layout(shape)
        self.write_dep = MemoryDep("p", 128 * self.x + self.y, (self.x, self.y), shape)
        self.read_dep = MemoryDep("p", 128 * self.r + self.c, (self.r, self.c), shape)
        consumer_write = MemoryDep(
            "cons", 128 * self.r + self.c, (self.r, self.c), shape
        )
        # The producer carries a reduction axis its buffer does not see; the
        # consumer names its two axes differently. Both are what makes the
        # inverse a real inverse rather than a rename.
        self.iter_spaces = {
            "p": {self.x: 8, self.y: 128, self.k: 4},
            "cons": {self.r: 8, self.c: 128},
        }
        self.read_writes = {
            "p": MagicMock(writes=[self.write_dep], reads=[]),
            "cons": MagicMock(writes=[consumer_write], reads=[self.read_dep]),
        }
        self.graph = SimpleNamespace(
            _repeat_info={}, get_buffer=lambda name: SimpleNamespace(layout=layout)
        )
        self.parent_space = mock_op_split_space(
            {self.x: [1, 2, 4, 8], self.y: [1, 2], self.k: [1, 2, 4]},
            {self.x, self.y},
            op=self.producer,
        )
        self.consumer_space = mock_op_split_space(
            {self.r: [1, 2, 4, 8], self.c: [1, 2]},
            {self.r, self.c},
            op=self.consumer,
        )

    def _tiled_consumer_space(self, counts):
        return mock_op_split_space(
            {self.r: [1, 2, 4, 8], self.c: [1, 2]},
            {self.r, self.c},
            op=self.consumer,
            tiling=TilingSpace(max_dims=2, output_counts=counts),
        )

    def test_the_tiling_crosses_the_edge_where_the_far_side_can_take_it(self):
        """What forms a tiling group at all: the run of ops the residency
        relation reaches has to agree on one ``TileSpec``, so the inverse
        carries it rather than re-deciding on each side."""
        tiled = TileSpec((TileAxis(host_dim=0, count=2),))
        consumer_space = self._tiled_consumer_space({0: [2]})
        with self._geometry():
            division = self._edge().consumer_division_for(
                CoreDivisionAndTiling({self.x: 4}, tiling=tiled), consumer_space
            )
        self.assertIsNotNone(division)
        self.assertEqual(division.tiling, tiled)
        self.assertEqual(_by_name(division.output_splits), {"r": 4})

    def test_a_tiling_the_far_side_refuses_costs_the_level_not_the_edge(self):
        """Losing a tiling level is a worse plan; losing the edge is a worse
        state. So the untiled inverse is taken, and the edge survives."""
        tiled = TileSpec((TileAxis(host_dim=0, count=2),))
        consumer_space = self._tiled_consumer_space({0: [4]})  # 2 is not offered
        self.assertFalse(consumer_space.admits_tiling(tiled))  # non-vacuity
        with self._geometry():
            division = self._edge().consumer_division_for(
                CoreDivisionAndTiling({self.x: 4}, tiling=tiled), consumer_space
            )
        self.assertIsNotNone(division)
        self.assertTrue(division.tiling.is_untiled)
        self.assertEqual(_by_name(division.output_splits), {"r": 4})

    def _edge(self):
        return work_division_module.ResidencyEdge(
            buf_name="p",
            parent_op=self.producer,
            consumer_op=self.consumer,
            write_dep=self.write_dep,
            read_deps=(self.read_dep,),
            prep_cache={},
        )

    def _geometry(self):
        stack = ExitStack()
        stack.enter_context(pass_utils_module.V.set_graph_handler(self.graph))
        stack.enter_context(
            patch.object(
                pass_utils_module,
                "iteration_space_from_op",
                side_effect=lambda op: self.iter_spaces[op.get_name()],
            )
        )
        for module in (pass_utils_module, work_division_module):
            stack.enter_context(
                patch.object(
                    module,
                    "op_read_writes",
                    side_effect=lambda op: self.read_writes[op.get_name()],
                )
            )
        return stack

    def test_inverse_builds_the_other_end_of_the_edge(self):
        cases = [
            (CoreDivisionAndTiling({self.x: 4}), {"r": 4}),
            (CoreDivisionAndTiling({self.x: 4, self.y: 2}), {"r": 4, "c": 2}),
            (CoreDivisionAndTiling(), {}),
        ]
        with self._geometry():
            edge = self._edge()
            for parent_division, expected in cases:
                consumer_division = edge.consumer_division_for(
                    parent_division, self.consumer_space
                )
                self.assertIsNotNone(consumer_division, parent_division.label)
                self.assertEqual(_by_name(consumer_division.output_splits), expected)
                self.assertTrue(
                    edge.compatible(parent_division.splits, consumer_division.splits)
                )
                # And back: the mirror recovers the division it came from.
                self.assertEqual(
                    _division_key(
                        edge.parent_division_for(consumer_division, self.parent_space)
                    ),
                    _division_key(parent_division),
                )

    def test_a_partial_reduction_producer_hosts_nothing(self):
        """The write side's policy filters, which the geometry is blind to: a
        reduction-split producer leaves partial sums, so there is no division
        the consumer could read from LX."""
        with self._geometry():
            self.assertIsNone(
                self._edge().consumer_division_for(
                    CoreDivisionAndTiling(
                        splits={self.x: 4, self.k: 2},
                        reduction_syms=frozenset({self.k}),
                    ),
                    self.consumer_space,
                )
            )

    def test_compatibility_compares_partitions_not_records(self):
        """A view is a record of a slicing, and two records can describe one
        slicing -- so the edge asks ``same_partition``, not ``==``. Here the
        consumer's view is restated with its dims in the other order, which
        ``==`` calls a mismatch and the buffer's geometry does not."""
        parent_division = CoreDivisionAndTiling({self.x: 4, self.y: 2})
        consumer_division = CoreDivisionAndTiling({self.r: 4, self.c: 2})
        with self._geometry():
            edge = self._edge()
            view = edge.consumer_view(consumer_division)
            self.assertEqual(len(view.work_slice_dims), 2)
            restated = dataclasses.replace(
                view,
                work_slice_dims=view.work_slice_dims[::-1],
                core_to_slot=view.core_to_slot[::-1],
            )
            self.assertNotEqual(restated, view)
            with patch.object(
                work_division_module.ResidencyEdge,
                "consumer_view",
                return_value=restated,
            ):
                self.assertTrue(
                    edge.compatible(parent_division.splits, consumer_division.splits)
                )
                self.assertEqual(
                    edge.match_pairs([parent_division], [consumer_division]),
                    [(0, 0)],
                )

    def test_the_write_side_policy_rides_along_inside_the_inversion(self):
        """The producer's filters are geometry-blind, so they go in ``accept``
        rather than on the answer: a partial-reduction solution then backtracks
        to the next geometric one (``invert_per_core_view`` pins that a
        rejected candidate backtracks) instead of losing the edge outright --
        which ``_ViewRelation`` would memoize for the whole solve."""
        captured: list = []
        real = work_division_module.invert_per_core_view

        def spy(prep, target, domains, **kwargs):
            captured.append(kwargs["accept"])
            return real(prep, target, domains, **kwargs)

        with (
            self._geometry(),
            patch.object(work_division_module, "invert_per_core_view", spy),
        ):
            edge = self._edge()
            edge.parent_division_for(
                CoreDivisionAndTiling({self.r: 4}), self.parent_space
            )
            up = captured.pop()
            edge.consumer_division_for(
                CoreDivisionAndTiling({self.x: 4}), self.consumer_space
            )
            down = captured.pop()
            self.assertTrue(up({self.x: 4, self.y: 1, self.k: 1}))
            self.assertFalse(up({self.x: 4, self.y: 1, self.k: 2}))
            # The consumer's side holds a candidate to every read of the
            # buffer; with one read, that is only representability.
            self.assertTrue(down({self.r: 4, self.c: 2}))

    def test_an_illegal_candidate_loses_the_edge_rather_than_being_taken(self):
        """``admits`` rides along inside the inversion, so the only division
        that reproduces the geometry being illegal means no edge -- not an
        illegal division."""
        space = self.consumer_space
        space.context.is_legal.side_effect = lambda splits, tile_counts=None: (
            splits[self.r] != 4
        )
        with self._geometry():
            edge = self._edge()
            self.assertIsNone(
                edge.consumer_division_for(CoreDivisionAndTiling({self.x: 4}), space)
            )
            self.assertIsNotNone(
                edge.consumer_division_for(CoreDivisionAndTiling({self.x: 2}), space)
            )

    def test_a_tiled_pair_split_apart_on_its_tiled_axis_shares_no_residency(self):
        """Nothing makes a tiling group agree on how cores split its tiled axis:
        the SA co-optimizer's residency gate prices a disagreement as a buffer
        kept out of LX, and is the only thing that does. Both ends carry the
        same tiling, so only the splits tell the pairs apart."""
        from torch_spyre._inductor.optimizer.solver.sa_cooptimizer import (
            SaCoOptimizingSolver,
        )

        tiled = TileSpec((TileAxis(host_dim=0, count=2),))
        parent_space = mock_op_split_space(
            {self.x: [1, 2, 4, 8], self.y: [1, 2], self.k: [1, 2, 4]},
            {self.x, self.y},
            op=self.producer,
            tiling=TilingSpace(max_dims=2, output_counts={0: [2]}),
        )
        cases = [
            ({self.x: 4}, {self.r: 4}, True),
            # Four cores on both ends, the tiled axis split 4 against 2.
            ({self.x: 4}, {self.r: 2, self.c: 2}, False),
            ({self.x: 2}, {self.r: 4}, False),
        ]
        with self._geometry():
            parent = box(
                name="p",
                size=1024,
                uses=[0, 1],
                core_divisions=[CoreDivisionAndTiling()],
            )
            parent.division_space = parent_space
            consumer = box(
                name="cons",
                size=1024,
                uses=[1, 2],
                core_divisions=[CoreDivisionAndTiling()],
            )
            edge(parent, consumer, residency=self._edge())
            consumer.division_space = self._tiled_consumer_space({0: [2]})
            solver = SaCoOptimizingSolver(graph_of([parent, consumer], 1 << 30))
            solver._precompute_topology()
            parent_source, consumer_source = solver._sources
            for parent_splits, consumer_splits, resident in cases:
                solver.chosen = [
                    parent_source.config_for(
                        CoreDivisionAndTiling(parent_splits, tiling=tiled)
                    ),
                    consumer_source.config_for(
                        CoreDivisionAndTiling(consumer_splits, tiling=tiled)
                    ),
                ]
                self.assertEqual(
                    solver._eligible(0),
                    resident,
                    f"{_by_name(parent_splits)} -> {_by_name(consumer_splits)}",
                )


class _TwoReadEdge(NamedTuple):
    """A producer/consumer edge whose consumer reads the buffer twice."""

    shape: tuple[int, ...]
    write_index: sympy.Expr
    read_indices: tuple[sympy.Expr, sympy.Expr]
    parent_domains: dict
    consumer_domains: dict
    consumer_output_axes: frozenset


class TestMultiReadEdgeInversion(unittest.TestCase):
    """Generation agrees with the pair table on an edge whose consumer reads the
    buffer more than once: for every producer division, ``consumer_division_for``
    finds a partner exactly when ``match_pairs`` finds one in the consumer's
    whole space."""

    def _sweep(self, case: _TwoReadEdge) -> set[str]:
        """Check every producer division; return the labels of those that pair."""
        parent_syms = list(case.parent_domains)
        consumer_syms = list(case.consumer_domains)
        sizes = dict(zip(parent_syms, case.shape))
        producer = _computed_buffer(case.shape, name="p")
        consumer = _computed_buffer(case.shape, name="cons")
        write_dep = MemoryDep("p", case.write_index, tuple(parent_syms), case.shape)
        consumer_sizes = {sym: max(case.consumer_domains[sym]) for sym in consumer_syms}
        read_deps = tuple(
            MemoryDep("p", index, tuple(consumer_syms), tuple(consumer_sizes.values()))
            for index in case.read_indices
        )
        iter_spaces = {"p": sizes, "cons": consumer_sizes}
        read_writes = {
            "p": MagicMock(writes=[write_dep], reads=[]),
            # Only which axes the consumer's write sees matters here.
            "cons": MagicMock(
                writes=[
                    MemoryDep("cons", sympy.Add(*case.consumer_output_axes), (), ())
                ],
                reads=list(read_deps),
            ),
        }
        layout = _fixed_tiled_layout(case.shape)
        graph = SimpleNamespace(
            _repeat_info={}, get_buffer=lambda name: SimpleNamespace(layout=layout)
        )
        parent_space = mock_op_split_space(
            case.parent_domains, parent_syms, op=producer
        )
        consumer_space = mock_op_split_space(
            case.consumer_domains, case.consumer_output_axes, op=consumer
        )

        def divisions(space):
            domains = space.factor_domains
            return [
                space.division(dict(zip(domains, factors)))
                for factors in itertools.product(*domains.values())
            ]

        with ExitStack() as stack:
            stack.enter_context(pass_utils_module.V.set_graph_handler(graph))
            # This inverse-ownership sweep does not build a subrange proof graph.
            stack.enter_context(
                patch.object(
                    work_division_module.ResidencyEdge,
                    "_has_partial_read",
                    return_value=False,
                )
            )
            stack.enter_context(
                patch.object(
                    pass_utils_module,
                    "iteration_space_from_op",
                    side_effect=lambda op: iter_spaces[op.get_name()],
                )
            )
            for module in (pass_utils_module, work_division_module):
                stack.enter_context(
                    patch.object(
                        module,
                        "op_read_writes",
                        side_effect=lambda op: read_writes[op.get_name()],
                    )
                )
            edge = work_division_module.ResidencyEdge(
                buf_name="p",
                parent_op=producer,
                consumer_op=consumer,
                write_dep=write_dep,
                read_deps=read_deps,
                prep_cache={},
            )
            consumers = divisions(consumer_space)
            paired_labels = set()
            for parent in divisions(parent_space):
                with self.subTest(parent=parent.label):
                    paired = bool(edge.match_pairs([parent], consumers))
                    if paired:
                        paired_labels.add(parent.label)
                    generated = edge.consumer_division_for(parent, consumer_space)
                    self.assertEqual(generated is not None, paired)
                    if generated is not None:
                        self.assertEqual(
                            edge.match_pairs([parent], [generated]), [(0, 0)]
                        )
        return paired_labels

    def test_a_windowed_read_beside_a_plain_one(self):
        """``sum_r a[x0 + r, x1] * a[x0, x1]``: ``r0_0`` and ``x0`` both walk
        rows of the first read, and ``r0_0`` sorts first. Splitting it
        reproduces the first read's slicing but leaves the second unsliced, so
        the inversion has to go on to ``x0``."""
        x, y = _isym("x"), _isym("y")
        r, x0, x1 = _isym("r0_0"), _isym("x0"), _isym("x1")
        paired = self._sweep(
            _TwoReadEdge(
                shape=(8, 128),
                write_index=128 * x + y,
                read_indices=(128 * (x0 + r) + x1, 128 * x0 + x1),
                parent_domains={x: [1, 2, 4, 8], y: [1, 2]},
                consumer_domains={r: [1, 2], x0: [1, 2, 4, 8], x1: [1, 2]},
                consumer_output_axes=frozenset({x0, x1}),
            )
        )
        # Every producer division pairs, through ``x0``.
        self.assertEqual(
            paired,
            {"whole", "sy/2"}
            | {f"sx/{n}" for n in (2, 4, 8)}
            | {f"sx/{n},sy/2" for n in (2, 4, 8)},
        )

    def test_a_transposed_read_beside_a_plain_one(self):
        """``a + a.permute(1, 0, 2)``: only a split of the dim both reads walk
        alike has a partner."""
        x, y, z = _isym("x"), _isym("y"), _isym("z")
        i, j, k = _isym("i"), _isym("j"), _isym("k")
        paired = self._sweep(
            _TwoReadEdge(
                shape=(4, 4, 128),
                write_index=512 * x + 128 * y + z,
                read_indices=(512 * i + 128 * j + k, 512 * j + 128 * i + k),
                parent_domains={x: [1, 2, 4], y: [1, 2, 4], z: [1, 2]},
                consumer_domains={i: [1, 2, 4], j: [1, 2, 4], k: [1, 2]},
                consumer_output_axes=frozenset({i, j, k}),
            )
        )
        self.assertEqual(paired, {"whole", "sz/2"})

    def test_a_gram_matrix_reads_both_ways(self):
        """``x @ x.T``: each read misses the other's row axis entirely."""
        x, y = _isym("x"), _isym("y")
        m, n, k = _isym("m"), _isym("n"), _isym("k")
        paired = self._sweep(
            _TwoReadEdge(
                shape=(8, 128),
                write_index=128 * x + y,
                read_indices=(128 * m + k, 128 * n + k),
                parent_domains={x: [1, 2, 4, 8], y: [1, 2]},
                consumer_domains={m: [1, 2, 4, 8], n: [1, 2, 4, 8], k: [1, 2]},
                consumer_output_axes=frozenset({m, n}),
            )
        )
        self.assertEqual(paired, {"whole", "sy/2"})


class TestJointTilingAndDivisionExemption(unittest.TestCase):
    """The coarse-tile-local rule pins a coarse-tile-local dim's
    core split to 1 because ``work_distribution`` divides each op
    independently. A solver that chose the tiling and the division together
    is not in that position -- the same ground the user-hint exemption stands on
    -- so it is exempt, and only it."""

    def _tiled_op(self, marked):
        op = MagicMock()
        op.get_name.return_value = "buf0"
        # One level, as LoopMember always has: group id, count and the
        # tiled-dim lists are the same length.
        op.loop_member = SimpleNamespace(
            loop_group_id=(0,),
            loop_count=[8],
            loop_tiled_dims=[[0]],
            loop_tiled_reduction_dims=[[]],
        )
        op.data = SimpleNamespace(ranges=[sympy.Integer(8)])
        op.dim_hints = []
        setattr(op, JOINT_TILING_AND_DIVISION_ATTR, marked)
        return op

    def _pins(self, op, node=None):
        ctx = _make_context(
            op,
            output_td=MagicMock(),
            it_space={sympy_index_symbol("d0"): sympy.Integer(8)},
        )
        if node is None:
            node = ComputeNode(
                name="buf0", size=0, uses=[], coarse_tile_local=coarse_tile_local_of(op)
            )
        return rules_module.splits_while_stuck(
            node, Restriction.COARSE_TILE_LOCAL_UNSPLIT, ctx
        )[1].allowed_splits

    def test_an_unmarked_tiled_op_is_pinned_to_one(self):
        pins = self._pins(self._tiled_op(marked=False))
        self.assertEqual({str(k): sorted(v) for k, v in pins.items()}, {"d0": [1]})

    def test_a_jointly_chosen_op_is_exempt(self):
        self.assertEqual(self._pins(self._tiled_op(marked=True)), {})

    def test_every_kernel_and_a_restickify_carry_the_rule(self):
        for cls in (ComputeNode, *COMPUTE_KINDS, Restickify):
            with self.subTest(cls=cls.__name__):
                self.assertIn(Restriction.COARSE_TILE_LOCAL_UNSPLIT, cls.RESTRICTIONS)

    def test_a_hinted_dim_is_left_to_the_hint(self):
        d0 = sympy_index_symbol("d0")
        local = CoarseTileLocal(
            tiled=((d0, sympy.Integer(8)),),
            hinted_dims=("rows",),
            loop_var_dims={d0: ["rows"]},
        )
        node = Restickify(name="buf0", size=0, uses=[], coarse_tile_local=local)
        self.assertEqual(self._pins(MagicMock(), node), {})

    def test_a_restickify_gets_its_tiled_dims_from_the_ir(self):
        op = _computed_buffer((64,), name="restickify_copy")
        found = CoarseTileLocal(tiled=(), hinted_dims=(), loop_var_dims={})
        with (
            patch.object(OpFactory, "box_class", return_value=Restickify),
            patch(
                "torch_spyre._inductor.optimizer.nodes.coarse_tile_local_of",
                return_value=found,
            ),
        ):
            step = OpFactory(SPYRE_V1).make(op)
        self.assertIsInstance(step, Restickify)
        self.assertIs(step.coarse_tile_local, found)

    def test_the_marker_survives_an_op_rebuild(self):
        rebuilt = SimpleNamespace()
        copy_op_metadata(self._tiled_op(marked=True), rebuilt)
        self.assertTrue(getattr(rebuilt, JOINT_TILING_AND_DIVISION_ATTR, False))


class TestResidencyRuleRegistry(unittest.TestCase):
    def test_allocator_residency_registry_preserves_guard_order(self):
        from torch_spyre._inductor.scratchpad.residency_rules import (
            BUFFER_RESIDENCY_RULES,
            buffer_residency_reason,
        )

        for failure_index, failing in enumerate(BUFFER_RESIDENCY_RULES):
            visited = []
            checks = SimpleNamespace()
            for rule in BUFFER_RESIDENCY_RULES:

                def check(rule=rule, visited=visited, failing=failing):
                    visited.append(rule.name)
                    return rule.reason if rule is failing else None

                setattr(checks, rule.name, check)
            checks.loop_carry = lambda: False
            checks.drain = lambda: False
            checks.prefix_gather = lambda: False
            checks.local_subrange = lambda: False
            with self.subTest(rule=failing.name):
                self.assertEqual(buffer_residency_reason(checks), failing.reason)
                self.assertEqual(
                    visited,
                    [r.name for r in BUFFER_RESIDENCY_RULES[: failure_index + 1]],
                )

    def test_registry_exception_keeps_later_guards(self):
        from torch_spyre._inductor.scratchpad.residency_rules import (
            BUFFER_RESIDENCY_RULES,
            buffer_residency_reason,
        )

        checks = SimpleNamespace(
            **{rule.name: (lambda: None) for rule in BUFFER_RESIDENCY_RULES}
        )
        checks.mutation = lambda: "mutation target"
        checks.loop_carry = lambda: True
        checks.advancing = lambda: "tiled (advancing)"
        self.assertEqual(buffer_residency_reason(checks), "tiled (advancing)")
        checks.mutation = lambda: None
        checks.advancing = lambda: None
        checks.partial_read = lambda: "partial/offset read"
        checks.prefix_gather = lambda: True
        checks.core_division = lambda: "core div mismatch: reader"
        self.assertEqual(buffer_residency_reason(checks), "core div mismatch: reader")
        checks.prefix_gather = lambda: False
        checks.local_subrange = lambda: False
        self.assertEqual(buffer_residency_reason(checks), "partial/offset read")
        checks.local_subrange = lambda: True
        self.assertEqual(buffer_residency_reason(checks), "core div mismatch: reader")
        checks.local_subrange = lambda: False
        checks.mutated_output = lambda: "graph output mutated after production"
        checks.drain = lambda: True
        self.assertEqual(buffer_residency_reason(checks), "partial/offset read")
        checks.drain = lambda: False
        self.assertEqual(
            buffer_residency_reason(checks), "graph output mutated after production"
        )

    def test_registry_documentation_matches_runtime_rules(self):
        from pathlib import Path

        from torch_spyre._inductor.scratchpad.residency_rules import (
            BUFFER_RESIDENCY_RULES,
            residency_rules_markdown,
        )

        path = Path(__file__).resolve().parents[2] / (
            "docs/source/compiler/scratchpad_planning.md"
        )
        body = (
            path.read_text()
            .split("<!-- BEGIN GENERATED BUFFER RESIDENCY RULES -->\n", 1)[1]
            .split("<!-- END GENERATED BUFFER RESIDENCY RULES -->", 1)[0]
        )
        self.assertEqual(body, residency_rules_markdown())
        self.assertIn("| Why |", body)
        self.assertTrue(all(rule.why.strip() for rule in BUFFER_RESIDENCY_RULES))

    def test_transfer_certificate_references_resolve(self):
        import ast
        from pathlib import Path
        from pkgutil import resolve_name

        from torch_spyre._inductor.scratchpad.residency_rules import (
            TRANSFER_CERTIFICATES,
            transfer_certificates_markdown,
        )

        root = Path(__file__).resolve().parents[2]
        path = root / "docs/source/compiler/scratchpad_planning.md"
        body = path.read_text()
        self.assertEqual(
            body.split("<!-- BEGIN GENERATED TRANSFER CERTIFICATES -->\n", 1)[1].split(
                "<!-- END GENERATED TRANSFER CERTIFICATES -->", 1
            )[0],
            transfer_certificates_markdown(),
        )
        self.assertEqual(
            len({row.name for row in TRANSFER_CERTIFICATES}), len(TRANSFER_CERTIFICATES)
        )
        for row in TRANSFER_CERTIFICATES:
            self.assertTrue(callable(resolve_name(row.certificate)))
            for test in row.predicate_tests + row.integration_tests:
                filename, name = test.split("::")
                tree = ast.parse((root / "tests/inductor" / filename).read_text())
                self.assertIn(
                    name, {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
                )


def _host_tiled_layout(size, stride, dim_order=None):
    """The default device layout of a host tensor, built as the compiler builds it."""
    order = list(range(len(size))) if dim_order is None else dim_order
    stl = SpyreTensorLayout(list(size), list(stride), torch.float16, order)
    return FixedTiledLayout(
        torch.device("spyre:0"), torch.float16, list(size), list(stride), stl
    )


def _with_gap_dim(layout, outermost=True):
    """``layout`` with a size-1 restickify's gap dim: just outside the stick dim,
    where the padding pass places it, or outermost, where every core sweeps the
    whole operand."""
    from torch_spyre._inductor import padding

    if outermost:
        stl = layout.device_layout
        grown = SpyreTensorLayout(
            [stl.elems_per_stick(), *stl.device_size],
            [0, *stl.stride_map],
            stl.device_dtype,
            pass_utils_module.insert_dim_valid_elements(stl, 0, 1),
            stl.element_arrangement,
        )
        return FixedTiledLayout(
            layout.device, layout.dtype, list(layout.size), list(layout.stride), grown
        )

    class _Buf:
        def __init__(self, layout):
            self.layout = layout

        def get_layout(self):
            return self.layout

    buf = _Buf(layout)
    padding._pad_elided_dim(buf)
    return buf.layout


class TestRestickifyWholeStickSpan(unittest.TestCase):
    """The per-core span counts a restickify's paired dim in whole sticks.

    Modelled on ``x[2, 20, C].transpose(1, 2).clone()``: the new stick dim, 20
    wide, sits outermost on the input, padded to 64.  The restickify walks all
    64 slices, so the span counts 64 of them, not the 20 the index reaches.
    """

    A, S, C = 2, 20, 1310720

    def _restickify_tds(self):
        from torch_spyre._inductor import padding

        A, S, C = self.A, self.S, self.C
        d0, d1, d2 = _isym("d0"), _isym("d1"), _isym("d2")
        # The input's 20-wide dim is outermost, [20, C / 64, A, 64], and the
        # padding pass grows it to a whole stick.
        in_layout = padding._pad_device_dim(
            _host_tiled_layout([A, S, C], [S * C, C, 1]), 0, 64
        )
        out_layout = _host_tiled_layout([A, C, S], [S * C, S, 1])
        sizes = (A, C, S)
        src = TensorDep(
            MemoryDep("buf_x", S * C * d0 + C * d2 + d1, (d0, d1, d2), sizes),
            in_layout,
        )
        dst = TensorDep(
            MemoryDep("buf_y", S * C * d0 + S * d1 + d2, (d0, d1, d2), sizes),
            out_layout,
        )
        op = _computed_buffer([A, C, S], name="buf_y")
        work_division_module._mark_restickify_sweep_dim(op, [src], dst)
        it_space = {d0: sympy.Integer(A), d1: sympy.Integer(C), d2: sympy.Integer(S)}
        return src, dst, it_space, d1

    def test_other_operand_stick_vars_are_marked(self):
        src, dst, _, d1 = self._restickify_tds()
        self.assertEqual(src.whole_stick_vars, {_isym("d2")})
        self.assertEqual(dst.whole_stick_vars, {d1})

    def test_padded_paired_dim_counts_all_its_slices(self):
        src, _, it_space, d1 = self._restickify_tds()
        padded_input = 64 * (self.C // 64) * self.A * 64 * 2
        for split in (1, 32):
            self.assertEqual(
                work_division_module.get_per_core_span(src, {d1: split}, it_space),
                padded_input,
            )

    def test_padded_paired_dim_over_the_limit_raises(self):
        src, dst, it_space, d1 = self._restickify_tds()
        with self.assertRaisesRegex(Unsupported, "per-core tensor span 320.000 MB"):
            work_division_module.raise_if_per_core_overflow(
                [src, dst], it_space, {d1: 32}, "buf_y"
            )


class TestRestickifySweepSpan(unittest.TestCase):
    """The per-core span counts a size-1 restickify's sweep over its gap dim.

    Modelled on ``x.sum(-1) + y`` (#6083): ``y`` (``[R]``) is restickified into
    the sum's sparse layout.  With an outermost size-64 gap dim on its padded
    copy, ``[64, R / 64, 64]``, every core sweeps the gap dim whatever the split.
    """

    def _restickify_tds(self, rows, intact_layout=None):
        d0 = _isym("d0")
        if intact_layout is None:
            intact_layout = _with_gap_dim(_host_tiled_layout([rows], [1]))
        spyre = torch.device("spyre:0")
        sparse_stl = pass_utils_module.sparse_stl_from_host(
            FixedLayout(spyre, torch.float16, [rows], [1])
        )
        sparse_layout = FixedTiledLayout(spyre, torch.float16, [rows], [1], sparse_stl)
        intact = TensorDep(MemoryDep("buf_y", d0, (d0,), (rows,)), intact_layout)
        elided = TensorDep(MemoryDep("buf_r", d0, (d0,), (rows,)), sparse_layout)
        op = _computed_buffer([rows], name="buf_r")
        work_division_module._mark_restickify_sweep_dim(op, [intact], elided)
        return intact, elided, {d0: sympy.Integer(rows)}, d0

    def test_sweep_dim_marked_on_intact_operand(self):
        intact, elided, _, _ = self._restickify_tds(4096)
        self.assertEqual(intact.sweep_dim, 0)
        self.assertIsNone(elided.sweep_dim)

    def test_span_is_the_whole_sweep_whatever_the_split(self):
        rows = 2**21 + 2048
        intact, _, it_space, d0 = self._restickify_tds(rows)
        sweep = 64 * (rows // 64) * 64 * 2
        for split in (1, 32):
            self.assertEqual(
                work_division_module.get_per_core_span(intact, {d0: split}, it_space),
                sweep,
            )
        self.assertGreater(sweep, SPYRE_V1.span_limit)

    def test_overflowing_sweep_raises(self):
        rows = 2**21 + 2048
        intact, elided, it_space, d0 = self._restickify_tds(rows)
        with self.assertRaisesRegex(Unsupported, "sweep over gap dim 0"):
            work_division_module.raise_if_per_core_overflow(
                [intact, elided], it_space, {d0: 32}, "buf_r"
            )

    def test_sweep_at_the_limit_passes(self):
        intact, elided, it_space, d0 = self._restickify_tds(2**21)
        work_division_module.raise_if_per_core_overflow(
            [intact, elided], it_space, {d0: 32}, "buf_r"
        )

    def test_the_limit_is_the_target_cards(self):
        """The same division is refused on a card with a lower span limit."""
        intact, elided, it_space, d0 = self._restickify_tds(2**21)
        card = dataclasses.replace(SPYRE_V1, span_limit=SPYRE_V1.span_limit // 2)
        with (
            patch.object(hardware_module, "target_hardware", lambda: card),
            self.assertRaisesRegex(Unsupported, "hardware limit of 128.00 MB"),
        ):
            work_division_module.raise_if_per_core_overflow(
                [intact, elided], it_space, {d0: 32}, "buf_r"
            )

    def test_unfixable_sweep_commits_no_split(self):
        # Every split leaves the sweep at its full size, so no split helps and
        # the search keeps the op on one core rather than spreading it for nothing.
        intact, elided, it_space, d0 = self._restickify_tds(2**21 + 2048)
        splits = work_division_module.must_split_vars(
            [intact],
            it_space,
            {d0: sympy.Integer((2**21 + 2048) // 64)},
            {d0: 64},
            32,
            {},
        )
        self.assertTrue(all(s == 1 for s in splits.values()), splits)

    def test_inner_gap_dim_sweep_shrinks_with_the_split(self):
        # The gap dim just outside the stick dim is swept one stick apart, inside
        # each core's share of the split dim: 32 cores cut the span 32 ways.
        rows = 2**21 + 2048
        intact_layout = _with_gap_dim(_host_tiled_layout([rows], [1]), outermost=False)
        intact, _, it_space, d0 = self._restickify_tds(rows, intact_layout)
        self.assertEqual(intact.sweep_dim, 1)
        whole = 64 * (rows // 64) * 64 * 2
        span = work_division_module.get_per_core_span
        self.assertEqual(span(intact, {d0: 1}, it_space), whole)
        self.assertEqual(span(intact, {d0: 32}, it_space), whole // 32)
        self.assertLessEqual(whole // 32, SPYRE_V1.span_limit)

    def test_size64_dim_holding_data_is_not_a_sweep_dim(self):
        # The gap dim holds no data (stride map 0). An outermost size-64 dim with
        # a real stride, here host [64, R] read at row 0, is an ordinary dim.
        rows = 4096
        real = SpyreTensorLayout(
            [64, rows // 64, 64],
            [rows, 64, 1],
            DataFormats.SEN169_FP16,
            {(0,): 64, (1, 2): rows},
        )
        intact_layout = FixedTiledLayout(
            torch.device("spyre:0"), torch.float16, [64, rows], [rows, 1], real
        )
        intact, _, _, _ = self._restickify_tds(rows, intact_layout)
        self.assertIsNone(intact.sweep_dim)

    def test_non_restickify_op_has_no_sweep_dim(self):
        # A copy whose stick stays on the same host dim is an identity, even when
        # the destination happens to have an outermost size-64 coordinate-0 dim.
        d0 = _isym("d0")
        rows = 4096
        layout = _with_gap_dim(_host_tiled_layout([rows], [1]))
        src = TensorDep(MemoryDep("buf_a", d0, (d0,), (rows,)), layout)
        dst = TensorDep(MemoryDep("buf_b", d0, (d0,), (rows,)), layout)
        op = _computed_buffer([rows], name="buf_b")
        work_division_module._mark_restickify_sweep_dim(op, [src], dst)
        self.assertIsNone(src.sweep_dim)
        self.assertIsNone(dst.sweep_dim)


class TestSymbolicMinMax(unittest.TestCase):
    """``work_division.max``/``min`` behave like the builtins for every argument
    form, including a single generator (issue #6536)."""

    def test_generator_matches_builtin(self):
        for fn, builtin in (
            (work_division_module.max, max),
            (work_division_module.min, min),
        ):
            with self.subTest(fn=fn.__name__):
                self.assertEqual(fn(x for x in [3, 7, 5]), builtin([3, 7, 5]))
                self.assertEqual(
                    fn((x for x in [3, 7, 5]), default=0), builtin([3, 7, 5])
                )
                self.assertEqual(
                    fn((x for x in [3, 7, 5]), key=lambda v: -v),
                    builtin([3, 7, 5], key=lambda v: -v),
                )

    def test_empty_generator_uses_default(self):
        self.assertEqual(work_division_module.max((x for x in []), default=-1), -1)
        with self.assertRaises(ValueError):
            work_division_module.max(x for x in [])

    def test_symbolic_generator(self):
        s = Symbol("s", positive=True, integer=True)
        self.assertEqual(
            work_division_module.max(x for x in [s, 2 * s]),
            sympy.Max(s, 2 * s),
        )
