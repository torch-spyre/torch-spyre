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

"""Tests for layout solvers"""

import itertools
import json
import math
import os
import subprocess
import sys
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import pytest
import sympy
import torch
from unittest import TestCase, mock

from torch_spyre._inductor import config
from torch_spyre._inductor.scratchpad.allocator import (
    CoOptimizingAllocator,
    ScratchpadAllocator,
    _lx_planning_size,
)
from torch_spyre._inductor.loop_node import LoopMember
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.scratchpad.plan_solver import (
    BufferType,
    CoreDivisionLayoutSolver,
    MemoryPlanSolver,
    CoreDivision,
    CoreDivisionBuffer,
    LifetimeBoundBuffer,
    TileAxis,
    TileSpec,
    solved_bindings,
)
from torch_spyre._inductor.scratchpad.greedy_solver import GreedyLayoutSolver
from torch_spyre._inductor.scratchpad.exhaustive_search import ExhaustiveSearchSolver
from utils_inductor import cached_randn, compare_with_cpu

try:
    from ortools.sat.python import cp_model  # noqa: F401

    from torch_spyre._inductor.scratchpad.cpsat_expr_printer import (
        _CORE_INV_SCALE,
        _MAX_PRODUCT_BOUND,
        _SympyExprToCpSat,
        _simplify_eq_conjunction,
    )
    from torch_spyre._inductor.scratchpad.ilp_solver_ortools import (
        CpSatLayoutSolver,
        _PlacementUnit,
    )

    _HAS_ORTOOLS = True
except ImportError:
    # Bound so class bodies below can reference it; Python evaluates a class body
    # before skipUnless can suppress the class.
    CpSatLayoutSolver = None  # type: ignore[assignment,misc]
    _SympyExprToCpSat = None  # type: ignore[assignment,misc]
    _HAS_ORTOOLS = False
    CpSatLayoutSolver = None  # type: ignore[assignment,misc]

from torch_spyre._inductor.scratchpad.firstfit_bestfit_solver import (
    BestFitLayoutSolver,
    FirstFitLayoutSolver,
    _check_in_place_relationships,
    _topological_sort,
)
from torch_spyre._inductor.scratchpad.simulated_annealing import (
    SimulatedAnnealingLayoutSolver,
)
from torch_spyre._inductor.scratchpad.sa_cooptimizer import SaCoOptimizingSolver

LARGE_SIZE = 512
SMALL_SIZE = 10
ALIGNMENT = 128


def _signature_key(cd: CoreDivision):
    """Per-core slicing signature, or ``None`` for a reduction-split division
    (a ``None`` never compares equal, so partial-reduction divisions never
    match). Only used within one operation's symbol namespace."""
    return (
        tuple(sorted(cd.output_splits.items(), key=lambda item: str(item[0])))
        if not cd.reduction_splits
        else None
    )


class TestCoreDivision(TestCase):
    def test_symbol_keys_are_sortable_for_signature_and_label(self):
        x, y, rx, ry = sympy.symbols("x y rx ry")
        division = CoreDivision(
            splits={y: 2, x: 4, ry: 8, rx: 16}, reduction_syms=frozenset({rx, ry})
        )

        self.assertEqual(
            division.label,
            "sx/4,sy/2 ~srx/16,~sry/8",
        )
        self.assertIsNone(_signature_key(division))
        self.assertEqual(
            _signature_key(CoreDivision(splits={y: 2, x: 4})),
            ((x, 4), (y, 2)),
        )


class TestExhaustiveSearchResidency(TestCase):
    def test_mismatched_consumer_spills_the_producer(self):
        """A consumer mismatch makes its input unsafe in LX, not its output."""

        producer = CoreDivisionBuffer(
            "producer", 128, [0, 1], core_divisions=[CoreDivision()]
        )
        consumer = CoreDivisionBuffer(
            "consumer",
            128,
            [1, 2],
            core_divisions=[CoreDivision()],
            parents=["producer"],
            cd_parent_matches={"producer": []},
        )
        sink = CoreDivisionBuffer(
            "sink",
            128,
            [2, 3],
            core_divisions=[CoreDivision()],
            parents=["consumer"],
            cd_parent_matches={"consumer": [(0, 0)]},
            residency_reason="no consumer reads it from LX",
        )

        solver = ExhaustiveSearchSolver.wrapping(GreedyLayoutSolver)(
            [producer, consumer, sink], size=512, alignment=1
        )
        result = {
            buffer.name: buffer for buffer in solver.plan_layout_and_core_divisions()
        }

        self.assertIsNone(result["producer"].address)
        self.assertIsNotNone(result["consumer"].address)
        self.assertEqual(result["producer"].spill_reason, "core div mismatch")

    @staticmethod
    def _four_output_cores():
        return CoreDivision(splits={sympy.Symbol("output"): 4})

    @staticmethod
    def _solve(buffers, lx_size):
        solver = ExhaustiveSearchSolver.wrapping(GreedyLayoutSolver)(
            buffers, size=lx_size, alignment=1
        )
        return {b.name: b for b in solver.plan_layout_and_core_divisions()}

    def test_tiled_candidates_are_rejected(self):
        """A tile-sized reservation is unsafe without matching graph tiling."""
        buffer = CoreDivisionBuffer(
            "buffer",
            1024,
            [0, 1],
            core_divisions=[
                CoreDivision(),
                CoreDivision(tiling=TileSpec((TileAxis(host_dim=0, count=4),))),
            ],
        )
        with self.assertRaisesRegex(ValueError, "requires untiled candidates"):
            self._solve([buffer], lx_size=256)

    def test_in_place_reuse_compares_per_core_sizes(self):
        """In-place reuse compares the bytes that one core holds of each buffer."""
        # In each case, the child starts at the last use of the parent. At that
        # tick, both buffers are live.
        with self.subTest("partitioned parent, whole child"):
            parent = CoreDivisionBuffer(
                "parent", 1024, [0, 1], core_divisions=[self._four_output_cores()]
            )
            child = CoreDivisionBuffer(
                "child",
                512,
                [1, 2],
                core_divisions=[CoreDivision()],
                in_place_parents=["parent"],
            )
            # Each core holds 256 bytes of the parent. The 512-byte child
            # cannot reuse that slot; both fit side by side in 768 bytes.
            result = self._solve([parent, child], lx_size=768)
            self.assertEqual(result["parent"].address, 0)
            self.assertEqual(result["child"].address, 256)

        with self.subTest("whole parent, partitioned child"):
            parent = CoreDivisionBuffer(
                "parent", 512, [0, 1], core_divisions=[CoreDivision()]
            )
            child = CoreDivisionBuffer(
                "child",
                1024,
                [1, 2],
                core_divisions=[self._four_output_cores()],
                in_place_parents=["parent"],
            )
            # Each core holds 256 bytes of the child, which fits in the
            # parent's 512-byte slot. LX is full, so the child must reuse it.
            result = self._solve([parent, child], lx_size=512)
            self.assertEqual(result["parent"].address, 0)
            self.assertEqual(result["child"].address, 0)


class TestAllocatorSpillReasons(TestCase):
    """The allocator reports spill reasons from the solved buffers alone."""

    def _solve(self, *extra):
        barred = LifetimeBoundBuffer(
            "barred", 64, [0, 1], residency_reason="op not allowed"
        )
        first = LifetimeBoundBuffer("first", 128, [0, 2])
        return GreedyLayoutSolver([barred, first, *extra], 128, 1).plan_layout()

    def test_placement_allocator(self):
        # "late" is live while "first" fills the scratchpad.
        allocation = self._solve(LifetimeBoundBuffer("late", 128, [1, 2]))
        graph = types.SimpleNamespace(operations=[])
        reasons = ScratchpadAllocator(GreedyLayoutSolver, 128)._get_spill_reasons(
            graph, allocation
        )
        self.assertEqual(set(reasons), {"barred", "late"})
        self.assertEqual(reasons["barred"], "op not allowed")
        self.assertIn("no room on scratchpad", reasons["late"])

    def test_joint_allocator_reports_only_what_the_solver_said(self):
        allocation = self._solve(LifetimeBoundBuffer("late", 128, [1, 2]))
        graph = types.SimpleNamespace(operations=[])
        reasons = CoOptimizingAllocator(GreedyLayoutSolver, 128)._get_spill_reasons(
            graph, allocation
        )
        self.assertEqual(reasons, {"barred": "op not allowed"})


class TestLxPlanningContract(TestCase):
    def test_matches_deeptools_frontend_reservation(self):
        # Deeptools removes 64 KiB for program/debug data before applying the
        # frontend/backend partition, then rounds the frontend reservation up to
        # its 128-byte allocation granularity.
        cases = ((0.0, 2_031_616), (0.2, 1_625_344), (1.0, 0))
        for fraction, expected in cases:
            with self.subTest(fraction=fraction):
                with config.patch({"dxp_lx_frac_avail": fraction}):
                    self.assertEqual(_lx_planning_size(), expected)

    def test_rejects_invalid_backend_fraction(self):
        for fraction in (-0.01, 1.01, float("nan")):
            with self.subTest(fraction=fraction):
                with config.patch({"dxp_lx_frac_avail": fraction}):
                    with self.assertRaisesRegex(
                        ValueError, "DXP_LX_FRAC_AVAIL must be >=0 and <=1"
                    ):
                        _lx_planning_size()


def _executions(op):
    """The same-group relayout cost multiplier ``_cd_parent_relayouts`` asks the
    program for, on a one-op program (the op's pending levels)."""
    return LoopProgram([op], input_names=()).executions_estimate(op)


class TestRelayoutTripMultiplier(TestCase):
    """The same-group relayout cost multiplier, ``LoopProgram.executions_estimate``
    (cyang49's PR #5057 review -- a same-group candidate's price must scale
    by how often the parent runs, not price one tile's worth as if it ran
    once).
    """

    @staticmethod
    def _tiled(loop_count):
        return LoopMember(
            loop_group_id=(0,) * len(loop_count),
            loop_count=loop_count,
            loop_tiled_dims=[[] for _ in loop_count],
            loop_tiled_reduction_dims=[[] for _ in loop_count],
        )

    def test_untiled_op_is_one_trip(self):
        op = types.SimpleNamespace(loop_member=None)
        self.assertEqual(_executions(op), 1)

    def test_single_level_concrete_count(self):
        op = types.SimpleNamespace(loop_member=self._tiled([4]))
        self.assertEqual(_executions(op), 4)

    def test_nested_levels_multiply(self):
        op = types.SimpleNamespace(loop_member=self._tiled([2, 4]))
        self.assertEqual(_executions(op), 8)

    _UNRESOLVED = mock.patch(
        "torch_spyre._inductor.pass_utils.concretize_expr",
        side_effect=RuntimeError("unresolvable"),
    )

    def test_symbolic_trip_count_falls_back_to_one_instead_of_crashing(self):
        """A symbolic count that concretize_expr cannot resolve is priced as
        one trip, not propagated as a symbol into RelayoutCandidate.cost_ns
        (a float consumed by min()/round() in the solver)."""
        n = sympy.Symbol("n", positive=True, integer=True)
        op = types.SimpleNamespace(loop_member=self._tiled([n]))
        with self._UNRESOLVED:
            self.assertEqual(_executions(op), 1)

    def test_unresolved_trip_count_warns_once(self):
        """Falling back to one trip logs a warning, once per exception type."""
        from torch_spyre._inductor import logging_utils, pass_utils

        n = sympy.Symbol("n", positive=True, integer=True)
        with (
            self._UNRESOLVED,
            mock.patch.object(logging_utils, "_warned_once", set()),
            mock.patch.object(pass_utils.logger, "warning") as warning,
        ):
            self.assertEqual(pass_utils.trip_count_estimate(n), 1)
            self.assertEqual(pass_utils.trip_count_estimate(n // 8), 1)
        warning.assert_called_once()
        self.assertIn("priced as 1 trip", warning.call_args.args[0])

    def test_symbolic_level_does_not_suppress_a_concrete_sibling_level(self):
        n = sympy.Symbol("n", positive=True, integer=True)
        op = types.SimpleNamespace(loop_member=self._tiled([n, 4]))
        with self._UNRESOLVED:
            self.assertEqual(_executions(op), 4)

    def test_unbacked_trip_count_is_one_trip(self):
        """An unbacked count is one trip, not the unbacked-symint fallback hint
        that concretize_expr would return."""
        u = sympy.Symbol("u0", positive=True, integer=True)
        op = types.SimpleNamespace(loop_member=self._tiled([u // 8, 4]))
        with mock.patch(
            "torch_spyre._inductor.pass_utils.concretize_expr", return_value=1024
        ) as concretize:
            self.assertEqual(_executions(op), 4)
        concretize.assert_not_called()

    def test_symbolic_trip_count_resolves_through_concretize_expr(self):
        """A symbolic count that concretize_expr resolves (the declared maximum
        or the hint) is priced at that value, not as one trip."""
        n = sympy.Symbol("n", positive=True, integer=True)
        op = types.SimpleNamespace(loop_member=self._tiled([n // 8, 2]))
        with mock.patch(
            "torch_spyre._inductor.pass_utils.concretize_expr", return_value=32
        ):
            self.assertEqual(_executions(op), 64)

    def test_cost_features_loop_trip_resolves_a_symbolic_count(self):
        """cost_features prices a symbolic loop with the same resolved count."""
        from torch_spyre._inductor.cost_features import _loop_features

        n = sympy.Symbol("n", positive=True, integer=True)
        op = types.SimpleNamespace(loop_member=self._tiled([n // 8]))
        with mock.patch(
            "torch_spyre._inductor.pass_utils.concretize_expr", return_value=32
        ):
            self.assertEqual(_loop_features(op, None)[0], 32)


def _relayout_candidate_costs(place_parent_in_body):
    """The real ``_cd_parent_relayouts`` on one parent/consumer edge, with every
    geometry gate stubbed to admit one candidate whose pair cost is 10 ns. The
    parent has no loop membership; it is placed in a 4-trip body or at top level.
    """
    from torch_spyre._inductor.loop_node import LoopNode
    from torch_spyre._inductor.scratchpad import allocator as allocator_module

    def op(name):
        return types.SimpleNamespace(
            get_name=lambda: name,
            name=name,
            layout=types.SimpleNamespace(
                device_layout=types.SimpleNamespace(device_size=[8, 64])
            ),
            get_dtype=lambda: torch.float16,
        )

    from torch_spyre._inductor.pass_utils import PerCoreView

    core = sympy.Symbol("core_id")
    # The measured configuration's two 8-core views (test_solver_relayout_candidates).
    source = PerCoreView(
        ((0, 2), (2, 4)),
        ((0, sympy.floor(core / 4)), (2, sympy.Mod(core, 4))),
        num_cores=8,
    )
    destination = PerCoreView(
        ((0, 4), (2, 2)),
        ((0, sympy.floor(core / 2)), (2, sympy.Mod(core, 2))),
        num_cores=8,
    )

    parent, consumer = op("parent"), op("consumer")
    tree = (
        [LoopNode("loop", [parent, consumer], induction=None, trip_count=4)]
        if place_parent_in_body
        else [parent, LoopNode("loop", [consumer], induction=None, trip_count=4)]
    )
    program = LoopProgram(tree, input_names=())
    division = CoreDivision(splits={sympy.Symbol("m"): 8})
    allocator = CoOptimizingAllocator(GreedyLayoutSolver, size=2**20)
    allocator._decides_lx_relayouts = True
    patches = {
        "solver_relayout_edge_context": lambda *a, **kw: (None,) * 6,
        "prefix_lx_contraction_axis": lambda *a: None,
        "local_lx_subrange_geometry": lambda *a: None,
        "work_division_from_view": lambda *a: object(),
        "core_domain_rejection": lambda *a: None,
        "grouped_gather_rejection": lambda *a: None,
        "_unsupported_relayout_transition_reason": lambda *a: None,
        "partition_footprint": lambda *a: 64,
        "solver_relayout_pair_cost": lambda *a, **k: 10.0,
    }
    views = iter([[(source, False, True)], [(destination, False, True)]])
    with (
        config.patch(
            {
                "lx_solver_relayout": True,
                "ktir_emitter": False,
                "lx_solver_relayout_groups_per_edge": 0,
            }
        ),
        mock.patch.multiple(allocator_module, **patches),
        mock.patch.object(
            allocator, "_views_for_divs", side_effect=lambda *a: next(views)
        ),
    ):
        relayouts = allocator._cd_parent_relayouts(
            None,
            consumer,
            [division],
            ["parent"],
            {"parent": [division]},
            {"parent": parent},
            {},
            {"parent": None},
            carry_writers={},
            pair_costs={},
            view_groups={},
            program=program,
        )
    return [candidate.cost_ns for candidate in relayouts["parent"]]


def test_relayout_copy_cost_scales_by_a_non_member_parent_s_executions():
    """A parent placed in a 4-trip body runs every trip, member or not, so its
    candidate's copy is paid 4 times; at top level it runs once."""
    assert _relayout_candidate_costs(place_parent_in_body=True) == [40.0]
    assert _relayout_candidate_costs(place_parent_in_body=False) == [10.0]


class TestTripCountEstimate(TestCase):
    """A concrete trip count converts with ``int()`` and is at least 1."""

    def test_concrete_counts(self):
        from torch_spyre._inductor.pass_utils import trip_count_estimate

        for count, expected in [(5, 5), (5.0, 5), (sympy.Integer(5), 5)]:
            with self.subTest(count=count):
                self.assertEqual(trip_count_estimate(count), expected)
                self.assertIs(type(trip_count_estimate(count)), int)

    def test_zero_and_negative_counts_are_one_trip(self):
        from torch_spyre._inductor.pass_utils import trip_count_estimate

        for count in [0, -3, 0.0, sympy.Integer(0), sympy.Integer(-3)]:
            with self.subTest(count=count):
                self.assertEqual(trip_count_estimate(count), 1)


class TestDrainLifetimeBoundary(TestCase):
    """The post-loop drain storage must stay live to the graph exit.

    All solver intervals are on pre-insertion operation indices with a
    half-open ``[start, end)`` convention.  The drain reads the storage after
    the whole counted loop, so the storage's end is extended to
    ``N = len(graph.operations)``; the failing boundary case is exactly a
    buffer whose start equals the loop's textual end (``s_B = loop_end + 1``):
    against the un-extended ``end = uses[-1] + 1`` it does not overlap and
    could legally take the same address, clobbering the value.  These tests
    pin the half-open arithmetic and the extension's effect.
    """

    def test_extended_end_excludes_the_loop_end_boundary_sharer(self):
        # Storage fill at tick 0, tagged update read/write at tick 5
        # (loop_end = 5, so N = 7 with the post-loop drain op's slot).
        storage = LifetimeBoundBuffer("carry", 100, [0, 5], lifetime_end_override=7)
        self.assertEqual(storage.end_time, 7)
        sharer = LifetimeBoundBuffer("sharer", 100, [6])
        self.assertTrue(
            storage.overlaps_in_time(sharer),
            "end=7 must overlap a buffer born at the loop's textual end",
        )

    def test_unextended_end_would_allow_the_boundary_sharer(self):
        """Un-extended, the same pair shares: this is the bug the plan fix closes."""
        storage = LifetimeBoundBuffer("carry", 100, [0, 5])
        self.assertEqual(storage.end_time, 6)
        sharer = LifetimeBoundBuffer("sharer", 100, [6])
        self.assertFalse(storage.overlaps_in_time(sharer))

    def test_override_extending_beyond_nominal_end_is_kept(self):
        storage = LifetimeBoundBuffer("carry", 100, [0, 9], lifetime_end_override=12)
        self.assertEqual(storage.end_time, 12)

    def test_override_below_nominal_end_is_rejected(self):
        # The extension helper takes a max(), so it can never build this; the
        # constructor is the backstop for any other caller.
        with self.assertRaises(AssertionError):
            LifetimeBoundBuffer("bad", 100, [0, 9], lifetime_end_override=9)


def _two_gap_buffers():
    """Buffers that leave two free gaps for x in a 120-byte scratchpad.

    Processing order by ascending lifetime: b_mid(2), b_left(4), b_right(5), x(5).
    b_right and x tie on lifetime; stable sort keeps b_right first.

    Placements: b_mid@0, b_left@40, b_right@70.
    b_mid lives [2,4) and x lives [4,9) — they do not overlap, so b_mid's
    address range (0,40) is not subtracted from x's gaps. After removing
    b_left(40,70) and b_right(70,100), x sees two gaps:
      (0,40)   waste = 30
      (100,120) waste = 10
    FirstFit picks (0,40) → addr=0; BestFit picks (100,120) → addr=100.
    """
    return [
        LifetimeBoundBuffer("b_mid", 40, [2, 3]),
        LifetimeBoundBuffer("b_left", 30, [1, 4]),
        LifetimeBoundBuffer("b_right", 30, [3, 7]),
        LifetimeBoundBuffer("x", 10, [4, 8]),
    ]


def _divs():
    # Two valid loop divisions: split output stride-256 axis four ways
    # (per-core footprint = total / 4), or keep the buffer whole.
    return [
        CoreDivision(splits={256: 4}),
        CoreDivision(),
    ]


def _whole():
    # A single whole-buffer division: per-core footprint == total size, so
    # no split can relieve capacity pressure and in-place reuse is actually
    # exercised (a /N split would shrink every footprint enough that the
    # merge -- a no-overlap relaxation used only when needed to fit -- would
    # never fire).
    return [CoreDivision()]


def _lifetimes_overlap(a, b) -> bool:
    return a.start_time < b.end_time and b.start_time < a.end_time


def _addr_overlap(a, b) -> bool:
    return a.address < b.address + b.size and b.address < a.address + a.size


def _in_place_descendants(buffers) -> dict[str, set[str]]:
    """name -> every name reachable by following in-place edges downward.

    A slot can be handed down a chain (``a -> b -> c``), and every solver
    supports that, so legality has to be judged transitively: ``a`` and ``c``
    sharing one base is the chain working as intended, not an overlap. Siblings
    are deliberately *not* related here -- two children of one parent are in the
    same component but neither inherits from the other, so they may not share.
    """
    children: dict[str, list[str]] = {}
    for b in buffers:
        for parent in b.in_place_parents:
            children.setdefault(parent, []).append(b.name)

    descendants: dict[str, set[str]] = {}

    def walk(name: str) -> set[str]:
        if name in descendants:
            return descendants[name]
        descendants[name] = set()  # placeholder, so a malformed cycle terminates
        reached: set[str] = set()
        for child in children.get(name, ()):
            reached.add(child)
            reached |= walk(child)
        descendants[name] = reached
        return reached

    for b in buffers:
        walk(b.name)
    return descendants


def _assert_legal_layout(test, result, size, alignment):
    """Assert the layout is *physically* legal, whatever the solver's policy.

    Every placed buffer is aligned and inside capacity, and no two buffers live
    at a common tick may share an address. An in-place chain is exempt only at
    *equal* addresses -- that one shared base is the whole point of the handoff
    tick. A child that failed exact reuse and landed part-way into its parent, a
    second child taking a slot already handed off, or a third buffer given the
    parent's footprint above the child's, is corrupted data rather than a
    heuristic choice, so each is checked like any other pair.

    Which buffers reside is a policy question each solver answers differently;
    this is the part none of them may get wrong, so it is asserted on every
    layout every suite produces rather than per test.
    """
    placed = [b for b in result if b.address is not None]
    for b in placed:
        test.assertEqual(b.address % alignment, 0, f"{b.name} misaligned")
        test.assertLessEqual(b.address + b.size, size, f"{b.name} exceeds capacity")
    descendants = _in_place_descendants(result)
    for i, a in enumerate(placed):
        for c in placed[i + 1 :]:
            if not _lifetimes_overlap(a, c):
                continue
            inherits = c.name in descendants[a.name] or a.name in descendants[c.name]
            if inherits and a.address == c.address:
                continue  # sanctioned handoff: same base, down one chain
            test.assertFalse(
                _addr_overlap(a, c),
                f"{a.name}[{a.address},{a.address + a.size}) and "
                f"{c.name}[{c.address},{c.address + c.size}) overlap in memory "
                f"while both live at tick {max(a.start_time, c.start_time)}"
                + (" (in-place chain, differing bases)" if inherits else ""),
            )


class BaseLayoutSolverTests:
    solver_class: type[MemoryPlanSolver] = None  # type: ignore[assignment]

    def make_buffer(self, name, size, uses, **kwargs):
        """Build the buffer flavour the solver under test consumes.

        The placement-only solvers (greedy/first-fit/best-fit) read only the
        fields on :class:`LifetimeBoundBuffer`, so the base suite constructs
        those. :class:`JointDivisionSolverTests` overrides this to emit
        :class:`CoreDivisionBuffer`s carrying whole-buffer divisions, since the
        joint solver requires enumerated core divisions on every buffer.
        """
        return LifetimeBoundBuffer(name, size, uses, **kwargs)

    def solve(self, buffers, size=LARGE_SIZE, alignment=1):
        self.last_solver = self.solver_class(buffers, size, alignment)
        result = self.last_solver.plan_layout()
        # Checked here, not in check_result: several tests call solve() directly
        # and assert addresses themselves, and legality holds for those too.
        _assert_legal_layout(self, result, size, alignment)
        return result

    def check_result(self, result, expected_addresses, size, alignment):
        """Assert the solved layout matches the heuristic-solver expectation.

        :class:`JointDivisionSolverTests` overrides this: the joint solver is a
        satisfiability search, so it returns a *valid* packing rather than the
        specific addresses a gap heuristic picks, and it may evict a different
        buffer when capacity forces a spill. There the check is an invariant
        (no live overlap, within capacity, aligned) plus "places at least as
        many buffers as the heuristic", which holds because the solver minimises
        HBM transfers.
        """
        result_addresses = [p.address for p in result]
        if isinstance(expected_addresses, set):
            self.assertIn(tuple(result_addresses), expected_addresses)
        else:
            self.assertEqual(result_addresses, expected_addresses)

    def verify_layout(
        self,
        buffers: list[LifetimeBoundBuffer],
        expected_addresses: set[tuple[int | None]] | list[int | None],
        size=SMALL_SIZE,
        alignment=1,
    ):
        result = self.solve(buffers, size, alignment)
        self.check_result(result, expected_addresses, size, alignment)

    # -- the declarative-exclusion contract, run against every solver --------
    #
    # The allocator hands over *every* buffer, barred ones included, so that
    # in-place parents always resolve and the joint solver can still match
    # slicing across a barred buffer. Honouring the verdict is therefore each
    # solver's responsibility, not the allocator's, and placing a barred buffer
    # is a correctness bug rather than a heuristic choice.

    def test_barred_buffer_is_never_placed(self):
        # The allocator's declared verdict (here the restickify cross-frame
        # barrier) keeps the buffer out of LX, and the solver reports it back
        # verbatim so the allocator can explain the spill. An unbarred buffer of
        # the same shape still resides, proving the bar did the work.
        reason = "read by restickify (cross-frame barrier)"
        barred = self.make_buffer("barred", 40, [0, 1], residency_reason=reason)
        free = self.make_buffer("free", 40, [0, 1])
        result = {b.name: b for b in self.solve([barred, free])}

        self.assertIsNone(result["barred"].address)
        self.assertIsNotNone(result["free"].address)
        self.assertEqual(result["barred"].spill_reason, reason)
        self.assertIsNone(result["free"].spill_reason)

    def test_barred_in_place_parent_does_not_orphan_its_child(self):
        # A barred parent leaves a dangling in_place_parents name once it is
        # partitioned out. The child must still be placed (on its own slot,
        # since there is none to inherit) rather than crashing the solver.
        parent = self.make_buffer(
            "parent", 40, [0, 1], residency_reason="mutation target"
        )
        child = self.make_buffer("child", 40, [1, 2], in_place_parents=["parent"])
        result = {b.name: b for b in self.solve([parent, child])}

        self.assertIsNone(result["parent"].address)
        self.assertIsNotNone(result["child"].address)

    # -- the in-place handoff contract, run against every solver -------------
    #
    # A child may take over its parent's slot, but only at the parent's exact
    # base, and only the low `child.size` bytes of it. The parent is still live
    # for the handoff tick and the bytes above the child still hold parent data
    # read on that tick, so that remainder belongs to nobody else until the
    # parent's lifetime ends.

    def test_write_only_in_place_parent_is_rejected(self):
        # Whether the pair is expressible at all, before any question of where
        # it lands. A computed parent whose only use is its write has nothing to
        # hand over, so every solver must reject it rather than place the child
        # over data nothing consumes.
        #
        # The two solver families check this at different points -- the gap-based
        # and ILP solvers in ``_check_in_place_relationships``, the
        # permutation-based ones (which simulated annealing drives) in
        # ``_compute_inplace_partners`` -- and they share no base class, so
        # running one case against all of them is what pins the coverage.
        # Matched on the message: ``solve`` also checks layout legality, and a
        # bare ``assertRaises`` would accept that unrelated failure as a pass.
        parent = self.make_buffer("parent", 40, [0])
        child = self.make_buffer("child", 40, [0, 2], in_place_parents=["parent"])
        with self.assertRaisesRegex(ValueError, "computed buffer that is never read"):
            self.solve([parent, child], size=120)

    def test_single_use_in_place_parent_allowed_for_an_input(self):
        # The same shape is legal when the parent is a graph input: every use of
        # one is a read, so the single use is a genuine read before the handoff.
        # The contrast shows the rejection above keys on the missing read rather
        # than on ``len(uses) == 1``. Only that it solves is asserted -- an input
        # parent has no producer write to save and its one read is the clone-in,
        # so a cost-driven solver may legitimately decline to place it.
        parent = self.make_buffer("parent", 40, [0], first_use_is_read=True)
        child = self.make_buffer("child", 40, [0, 2], in_place_parents=["parent"])
        self.solve([parent, child], size=120)

    def test_live_parent_footprint_not_reused_at_handoff(self):
        # `child` takes over the low 5 bytes of a 40-byte parent at tick 1, the
        # parent's read. `stranger` enters at that handoff tick, so it may not be
        # handed any of the remaining 35 -- and `child` itself may not sit
        # part-way into the parent. `_assert_legal_layout` in solve() is the real
        # assertion; the checks below name the specific pair for a readable
        # failure.
        parent = self.make_buffer("parent", 40, [0, 1])
        child = self.make_buffer("child", 5, [1, 3], in_place_parents=["parent"])
        stranger = self.make_buffer("stranger", 20, [1, 2])
        result = {b.name: b for b in self.solve([parent, child, stranger], size=120)}

        p = result["parent"]
        if p.address is None:
            self.skipTest("parent spilled; nothing to protect")
        for name in ("child", "stranger"):
            b = result[name]
            if b.address is None or not _lifetimes_overlap(p, b):
                continue
            if name == "child" and b.address == p.address:
                continue  # sanctioned exact reuse
            self.assertFalse(
                _addr_overlap(p, b),
                f"{name}[{b.address},{b.address + b.size}) lands inside live "
                f"parent[{p.address},{p.address + p.size}) at the handoff tick",
            )

    def test_second_child_does_not_take_a_handed_off_slot(self):
        # Two children declare the same parent. A slot is handed off once, so at
        # most one of them may inherit the parent's base -- whichever the solver's
        # ordering prefers. The other has to be placed on its own: those bytes now
        # belong to the first child, and the rest still belongs to the parent for
        # the handoff tick.
        parent = self.make_buffer("parent", 40, [0, 1])
        first = self.make_buffer("first", 20, [1, 3], in_place_parents=["parent"])
        second = self.make_buffer("second", 5, [1], in_place_parents=["parent"])
        result = {b.name: b for b in self.solve([parent, first, second], size=120)}

        placed = [b for b in result.values() if b.address is not None]
        self.assertEqual(len(placed), 3, "all three fit in 120 bytes")
        inheritors = [
            name
            for name in ("first", "second")
            if result[name].address == result["parent"].address
        ]
        self.assertLessEqual(
            len(inheritors),
            1,
            f"{inheritors} all sit at the parent's base; the slot is handed off once",
        )

    def test_in_place_merge_stays_within_capacity(self):
        # Tight capacity (three alignment units) around a single in-place pair.
        # The pair legally shares one base, but everything stacked around it must
        # still end below capacity: a solver -- or a post-pass that slides merged
        # units down -- has to spill rather than hand out an address that runs
        # past the limit.
        buffers = [
            self.make_buffer("stacked", 20, [0, 2]),
            self.make_buffer("late", 5, [6]),
            self.make_buffer("parent", 20, [0, 1]),
            self.make_buffer("child", 5, [1, 2, 5, 6], in_place_parents=["parent"]),
        ]
        for b in self.solve(buffers, size=30, alignment=10):
            if b.address is not None:
                self.assertLessEqual(
                    b.address + b.size,
                    30,
                    f"{b.name}[{b.address},{b.address + b.size}) runs past the "
                    f"30-byte scratchpad",
                )

    def test_simple_layout(self):
        # Three non-overlapping buffers fill memory sequentially.
        buffers = [
            self.make_buffer("buffer0", 3, [0, 1]),
            self.make_buffer("buffer1", 3, [0, 1]),
            self.make_buffer("buffer2", 4, [0, 1]),
        ]
        self.verify_layout(buffers, [0, 3, 6])

    def test_simple_layout_below_alignment(self):
        # Buffers smaller than the alignment boundary are evicted (address=None).
        buffers = [
            self.make_buffer("buffer0", 3, [0, 1]),
            self.make_buffer("buffer1", 3, [0, 1]),
            self.make_buffer("buffer2", 4, [0, 1]),
        ]
        self.verify_layout(
            buffers, {(0, None, None), (None, None, 0)}, alignment=ALIGNMENT
        )

    def test_alignment_enforced(self):
        # Each buffer is placed at the next alignment boundary.
        buffers = [
            self.make_buffer("buffer0", 3, [0, 1]),
            self.make_buffer("buffer1", 3, [0, 1]),
            self.make_buffer("buffer2", 4, [0, 1]),
        ]
        self.verify_layout(buffers, [0, 128, 256], LARGE_SIZE, ALIGNMENT)

    def test_simple_eviction_layout(self):
        # buffer1 is evicted because it won't fit; buffer2 reuses buffer0's space.
        buffers = [
            self.make_buffer("buffer0", 7, [0, 1]),
            self.make_buffer("buffer1", 4, [0, 1]),
            self.make_buffer("buffer2", 3, [0, 1]),
        ]
        self.verify_layout(buffers, [0, None, 7])

    def test_realloc(self):
        # buffer1's lifetime starts after buffer0 ends, so it reuses address 0.
        buffers = [
            self.make_buffer("buffer0", 10, [0, 1]),
            self.make_buffer("buffer1", 3, [2]),
        ]
        self.verify_layout(buffers, [0, 0])

    def test_realloc_between(self):
        # buffer3's lifetime begins after buffer1 ends, so it reclaims buffer1's slot.
        buffers = [
            self.make_buffer("buffer0", 3, [0, 3]),
            self.make_buffer("buffer1", 3, [1, 2]),
            self.make_buffer("buffer2", 3, [2, 3]),
            self.make_buffer("buffer3", 3, [3]),
        ]
        self.verify_layout(buffers, {(0, 3, 6, 3), (6, 0, 3, 0)})

    def test_realloc_between_with_alignment(self):
        # Same reuse pattern as test_realloc_between, but with alignment padding applied.
        buffers = [
            self.make_buffer("buffer0", 200, [0, 3]),
            self.make_buffer("buffer1", 100, [1, 2]),
            self.make_buffer("buffer2", 100, [2, 3]),
            self.make_buffer("buffer3", 100, [3]),
        ]
        if self.solver_class == GreedyLayoutSolver:
            self.verify_layout(buffers, [0, 256, 384, 256], LARGE_SIZE, ALIGNMENT)
        else:
            # Other solvers are smarter than greedy
            self.verify_layout(buffers, [256, 0, 128, 0], LARGE_SIZE, ALIGNMENT)

    def test_inplace_allocation(self):
        # Test that adding inplace options allows for more efficient peak usage
        buffers = [
            self.make_buffer("buffer0", LARGE_SIZE, [0, 3]),
            self.make_buffer("buffer1", LARGE_SIZE, [3], in_place_parents=["buffer0"]),
        ]
        self.verify_layout(buffers, [0, 0], LARGE_SIZE + 1, ALIGNMENT)

    def test_without_inplace_allocation(self):
        # Test that buffer gets evicted without in_place
        buffers = [
            self.make_buffer("buffer0", LARGE_SIZE, [0, 3]),
            self.make_buffer("buffer1", LARGE_SIZE, [3]),
        ]
        self.verify_layout(buffers, {(0, None), (None, 0)}, LARGE_SIZE, ALIGNMENT)

    def test_multiple_evictions_do_not_corrupt_allocation(self):
        # buffer0 fills the entire scratchpad; buffer1 and buffer2 are evicted.
        # buffer3 starts after buffer0 ends and should reclaim address 0.
        buffers = [
            self.make_buffer("buffer0", SMALL_SIZE, [0, 1]),
            self.make_buffer("buffer1", SMALL_SIZE, [0, 1]),
            self.make_buffer("buffer2", SMALL_SIZE, [0, 1]),
            self.make_buffer("buffer3", SMALL_SIZE, [2]),
        ]
        self.verify_layout(buffers, [0, None, None, 0])

    def test_first_buffer_exceeds_limit_is_evicted(self):
        # A buffer whose size exceeds the scratchpad limit must be evicted even
        # when no other allocation is live (usage is empty, so address 0 would
        # otherwise be returned without the limit guard).
        buffers = [
            self.make_buffer("buffer0", SMALL_SIZE + 1, [0, 1]),
        ]
        self.verify_layout(buffers, [None], size=SMALL_SIZE)

    def test_empty_returns_empty_list(self):
        self.assertEqual(self.solve([]), [])

    def test_single_buffer_placed_at_zero(self):
        self.verify_layout([self.make_buffer("a", 10, [0, 4])], [0])

    def test_single_buffer_evicted_when_too_large(self):
        self.verify_layout([self.make_buffer("a", 11, [0, 4])], [None], size=10)

    def test_non_overlapping_lifetimes_reuse_address(self):
        # b1 ends at time 5 (exclusive); b2 starts at time 5 — they never coexist.
        self.verify_layout(
            [
                self.make_buffer("b1", 20, [0, 4]),
                self.make_buffer("b2", 20, [5, 9]),
            ],
            [0, 0],
            size=LARGE_SIZE,
        )

    def test_concurrent_buffers_packed_input_order(self):
        # Equal lifetimes: stable sort preserves input order, so a(10)@0, b(20)@10, c(30)@30.
        self.verify_layout(
            [
                self.make_buffer("a", 10, [0, 3]),
                self.make_buffer("b", 20, [0, 3]),
                self.make_buffer("c", 30, [0, 3]),
            ],
            [0, 10, 30],
            size=60,
        )

    def test_largest_buffer_evicted_when_full(self):
        # a(10)@0 and b(20)@10 consume 30 bytes; c(30) needs 30 but only 20 remain → evicted.
        self.verify_layout(
            [
                self.make_buffer("a", 10, [0, 3]),
                self.make_buffer("b", 20, [0, 3]),
                self.make_buffer("c", 30, [0, 3]),
            ],
            {(0, 10, None), (None, 0, 20)},
            size=50,
        )

    def test_alignment_pads_between_buffers(self):
        # Two same-size concurrent buffers; the second is placed at the next
        # alignment boundary after the first.
        self.verify_layout(
            [
                self.make_buffer("a", 10, [0, 3]),
                self.make_buffer("b", 10, [0, 3]),
            ],
            [0, 128],
            alignment=128,
            size=LARGE_SIZE,
        )

    def test_alignment_can_cause_eviction(self):
        # a(13)@0 leaves a gap starting at 13; rounding up to alignment=10 gives
        # addr=20, but 20+12=32 > limit=30, so b is evicted.
        self.verify_layout(
            [
                self.make_buffer("a", 13, [0, 4]),
                self.make_buffer("b", 12, [0, 4]),
            ],
            [0, None],
            size=30,
            alignment=10,
        )

    def test_child_reuses_parent_address(self):
        # P.end_time==5 (uses[-1]+1); C.start_time==4 (uses[0]); 5==4+1, so in-place is valid.
        # Without in-place, P's [0,20) would be subtracted and C would land at 20.
        self.verify_layout(
            [
                self.make_buffer("P", 20, [0, 4]),
                self.make_buffer("C", 15, [4, 8], in_place_parents=["P"]),
            ],
            [0, 0],
            size=LARGE_SIZE,
        )

    def test_child_falls_back_when_parent_evicted(self):
        # P is too large to fit; C declared as in-place child of P.
        # P gets evicted (address=None), so C also cannot in-place and
        # must fall back to normal placement (placed independently, no overlap
        # conflict with evicted P).
        self.verify_layout(
            [
                self.make_buffer("P", 200, [0, 4]),
                self.make_buffer("C", 15, [4, 8], in_place_parents=["P"]),
            ],
            [None, 0],
            size=100,
        )

    def test_rejects_wrong_end_time(self):
        p = LifetimeBoundBuffer("P", 20, [0, 4])
        c = LifetimeBoundBuffer(
            "C", 15, [3, 8], in_place_parents=["P"]
        )  # uses[0]=3, need P.uses[-1]+1==4
        with self.assertRaises(ValueError):
            _check_in_place_relationships([p, c])

    def test_rejects_oversized_child(self):
        p = LifetimeBoundBuffer("P", 10, [0, 4])
        c = LifetimeBoundBuffer(
            "C", 15, [4, 8], in_place_parents=["P"]
        )  # child larger than parent
        with self.assertRaises(ValueError):
            _check_in_place_relationships([p, c])

    def test_rejects_write_only_computed_parent(self):
        # P's single use is its write, so it is never read: C would take over
        # storage holding data nothing consumes, and the two would come alive on
        # the same tick. P.end_time == C.start_time + 1 still holds, so only the
        # read-count invariant rejects this.
        p = LifetimeBoundBuffer("P", 20, [3])
        c = LifetimeBoundBuffer("C", 15, [3, 8], in_place_parents=["P"])
        self.assertEqual(p.end_time, c.start_time + 1)
        with self.assertRaises(ValueError):
            _check_in_place_relationships([p, c])

    def test_allows_single_use_input_parent(self):
        # A graph input's single use is a read, so handing its storage over is
        # legitimate; first_use_is_read is what distinguishes it from the
        # computed buffer above.
        p = LifetimeBoundBuffer("P", 20, [3], first_use_is_read=True)
        c = LifetimeBoundBuffer("C", 15, [3, 8], in_place_parents=["P"])
        _check_in_place_relationships([p, c])

    def test_uses_must_be_strictly_increasing(self):
        # One distinct index per accessing op. A repeat would describe a buffer
        # written and read by the same operation, i.e. with a single live tick,
        # and would make read_count overstate the reads.
        with self.assertRaises(AssertionError):
            LifetimeBoundBuffer("P", 20, [3, 3])
        with self.assertRaises(AssertionError):
            LifetimeBoundBuffer("P", 20, [4, 3])
        LifetimeBoundBuffer("P", 20, [3, 4])  # fine
        LifetimeBoundBuffer("P", 20, [3])  # fine
        # Empty is allowed: buffers may be registered before their uses are
        # known and filled in afterwards.
        LifetimeBoundBuffer("P", 20, [])

    def test_read_count_counts_every_use_of_a_read_first_buffer(self):
        # A computed buffer's first use is its producing write, so only the later
        # uses are reads. A graph input (first_use_is_read) is read at every use,
        # including the first -- that read is the clone-in, which is still a read
        # of the buffer even though pinning cannot save it (the cost models
        # discount it themselves; see CpSat's ``spill_cost``).
        self.assertEqual(LifetimeBoundBuffer("C", 20, [3, 5, 8]).read_count, 2)
        self.assertEqual(LifetimeBoundBuffer("C", 20, [3]).read_count, 0)
        inp = LifetimeBoundBuffer("I", 20, [3, 5, 8], first_use_is_read=True)
        self.assertEqual(inp.read_count, 3)
        single = LifetimeBoundBuffer("I", 20, [3], first_use_is_read=True)
        self.assertEqual(single.read_count, 1)
        # Empty uses is a transient registration state, not a negative count.
        self.assertEqual(LifetimeBoundBuffer("E", 20, []).read_count, 0)
        self.assertEqual(
            LifetimeBoundBuffer("E", 20, [], first_use_is_read=True).read_count, 0
        )

    def test_repeated_index_cannot_pass_as_a_read(self):
        # The in-place rule tests for a use strictly after the first rather than
        # relying on read_count, so a buffer whose uses were mutated into a
        # repeat after construction still cannot be an in-place parent.
        #
        # The mutation rewrites uses[0] only, leaving end_time untouched, so the
        # handoff geometry still lines up afterwards. That is what makes the read
        # rule the assertion under test: end_time == uses[-1] + 1, so a mutation
        # that moved the tail would trip the abutment check first and this would
        # pass without ever reaching the rule it is named for. Matched on the
        # message for the same reason.
        p = LifetimeBoundBuffer("P", 20, [2, 3])
        c = LifetimeBoundBuffer("C", 15, [3, 8], in_place_parents=["P"])
        _check_in_place_relationships([p, c])  # baseline: accepted
        p.uses = [3, 3]  # bypasses __post_init__
        self.assertEqual(p.end_time, c.start_time + 1)  # geometry still holds
        self.assertEqual(p.read_count, 1)  # read_count is fooled...
        with self.assertRaisesRegex(  # ...the invariant is not
            ValueError, "computed buffer that is never read"
        ):
            _check_in_place_relationships([p, c])


_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

_DETERMINISM_SNIPPET_TEMPLATE = """
import json
from torch_spyre._inductor.scratchpad.plan_solver import LifetimeBoundBuffer
from {solver_module} import {solver_class}
def b(n, s, st, en, ipp=None):
    uses = [st] if en - 1 == st else [st, en - 1]
    return LifetimeBoundBuffer(name=n, size=s, uses=uses, in_place_parents=ipp or [])
# c has two in-place parents at distinct addresses, both in-place candidates for
# its gap -> _build_gaps' iteration order decides in_place_parents[0].
bufs = [b("pA", 100, 0, 3), b("pB", 80, 1, 3), b("c", 50, 2, 5, ["pA", "pB"])]
{solver_class}(bufs, 10_000, 1).plan_layout()
print("RESULT " + json.dumps({{x.name: x.address for x in bufs}}))
"""


_DETERMINISM_HASHSEEDS = range(5)


def _run_determinism_snippet(hashseed, solver_class_name, solver_module):
    env = dict(
        os.environ,
        PYTHONHASHSEED=str(hashseed),
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
    )
    snippet = _DETERMINISM_SNIPPET_TEMPLATE.format(
        solver_class=solver_class_name, solver_module=solver_module
    )
    p = subprocess.run(
        [sys.executable, "-c", snippet],
        capture_output=True,
        text=True,
        env=env,
        cwd=_REPO_ROOT,
        timeout=120,
    )
    assert p.returncode == 0, p.stderr
    line = next(ln for ln in p.stdout.splitlines() if ln.startswith("RESULT "))
    return json.loads(line[len("RESULT ") :])


def _run_determinism_snippets(solver_class_name, solver_module):
    """Run the snippet once per hash seed, all subprocesses concurrently.

    Each subprocess pays ~6s importing torch and the Inductor stack (the
    snippet imports ``torch_spyre._inductor``, whose ``__init__`` pulls in
    ``torch._inductor.graph``), so running them sequentially costs that import
    once per seed. The work is entirely inside ``subprocess.run``, so threads
    release the GIL and wall time collapses to roughly a single import.
    Returns the results in seed order.
    """
    with ThreadPoolExecutor(max_workers=len(_DETERMINISM_HASHSEEDS)) as pool:
        return list(
            pool.map(
                lambda seed: _run_determinism_snippet(
                    seed, solver_class_name, solver_module
                ),
                _DETERMINISM_HASHSEEDS,
            )
        )


class ScoreOrderingTests:
    """Tests for the priority-score ordering in FirstFit/BestFit, plus a
    cross-process determinism check for in-place parent selection.

    Buffers are placed in ascending order of ``(span - discount) / len(uses)``
    (lower = placed first), where ``discount`` is 0.25 per in-place
    relationship. These tests isolate the two terms the old
    shortest-lifetime-first heuristic ignored: ``len(uses)`` and the in-place
    discount, plus a regression check that in-place parent selection does not
    depend on ``PYTHONHASHSEED``. They do not apply to the Greedy solver,
    whose time-stepped plan_layout does not score buffers and does not share
    the ``_build_gaps``/in-place-parent-selection logic being guarded here.
    """

    def test_higher_use_count_placed_first(self):
        # Two buffers with the same span (5) fully overlap and contend for the
        # single slot that fits one of them. Score is span / len(uses), so the
        # buffer with more uses scores lower and is placed first, winning the
        # slot — regardless of input order. The old span-only tiebreak would
        # tie (both span 5) and keep input order, pinning `few` instead.
        many = LifetimeBoundBuffer("many", 10, [0, 1, 2, 3, 4])  # 5 / 5 = 1.0
        few = LifetimeBoundBuffer("few", 10, [0, 4])  # 5 / 2 = 2.5
        # `few` first in input order, to prove ordering is by score not input.
        result = self.solve([few, many], size=10)
        by_name = {b.name: b.address for b in result}
        self.assertEqual(by_name["many"], 0)
        self.assertIsNone(by_name["few"])

    def test_inplace_discount_raises_priority(self):
        # `plain` and `parent` have identical span (5) and use count (2), so
        # their base scores tie at 2.5. `parent` is an in-place parent of
        # `child`, earning a 0.25 discount → score (5 - 0.25) / 2 = 2.375 <
        # 2.5, so it is placed first and wins the single contested slot. The
        # old heuristic would tie and keep input order, pinning `plain`.
        plain = LifetimeBoundBuffer("plain", 10, [0, 4])  # 5 / 2 = 2.5
        parent = LifetimeBoundBuffer("parent", 10, [0, 4])  # (5 - 0.25) / 2
        child = LifetimeBoundBuffer("child", 10, [4, 8], in_place_parents=["parent"])
        # `plain` first in input order; without the discount the tie would
        # keep input order and pin `plain`.
        result = self.solve([plain, parent, child], size=10)
        by_name = {b.name: b.address for b in result}
        self.assertEqual(by_name["parent"], 0)
        self.assertEqual(by_name["child"], 0)  # child reuses parent's slot
        self.assertIsNone(by_name["plain"])

    def test_failed_inplace_reuse_does_not_overlap_live_parent(self):
        parent = LifetimeBoundBuffer("parent", 20, [0, 4])
        blocker = LifetimeBoundBuffer("blocker", 5, [5, 8])
        child = LifetimeBoundBuffer("child", 10, [4, 8], in_place_parents=["parent"])

        result = self.solve([parent, blocker, child], size=30)
        by_name = {buffer.name: buffer.address for buffer in result}

        self.assertEqual(by_name["parent"], 0)
        self.assertEqual(by_name["blocker"], 0)
        self.assertEqual(by_name["child"], 20)

    def test_write_first_buffer_placed_before_read_only(self):
        # Identical span (5) and use count (2). `writer`'s first use is a write
        # (first_use_is_read=False), so pinning it also saves the more expensive
        # first write to HBM; its use count is inflated by 0.5, giving score
        # 5 / 2.5 = 2.0 vs `reader`'s 5 / 2.0 = 2.5. `writer` is placed first and
        # wins the single contested slot. Without the write bonus the scores tie
        # and input order would pin `reader`.
        reader = LifetimeBoundBuffer("reader", 10, [0, 4], first_use_is_read=True)
        writer = LifetimeBoundBuffer("writer", 10, [0, 4], first_use_is_read=False)
        # `reader` first in input order, to prove ordering is by score not input.
        result = self.solve([reader, writer], size=10)
        by_name = {b.name: b.address for b in result}
        self.assertEqual(by_name["writer"], 0)
        self.assertIsNone(by_name["reader"])

    def test_inplace_parent_choice_is_hashseed_independent(self):
        """Placement must not depend on PYTHONHASHSEED (set-iteration order)."""
        results = _run_determinism_snippets(
            self.solver_class.__name__, self.solver_class.__module__
        )
        base = results[0]
        for hashseed, result in zip(_DETERMINISM_HASHSEEDS, results):
            self.assertEqual(result, base, f"PYTHONHASHSEED={hashseed}")


class TestFirstFitLayoutSolver(ScoreOrderingTests, BaseLayoutSolverTests, TestCase):
    solver_class = FirstFitLayoutSolver

    def test_picks_first_gap_not_tightest(self):
        result = self.solver_class(_two_gap_buffers(), 120, 1).plan_layout()
        x_addr = next(b.address for b in result if b.name == "x")
        self.assertEqual(x_addr, 0)


class TestBestFitLayoutSolver(ScoreOrderingTests, BaseLayoutSolverTests, TestCase):
    solver_class = BestFitLayoutSolver

    def test_picks_tightest_gap(self):
        result = self.solver_class(_two_gap_buffers(), 120, 1).plan_layout()
        x_addr = next(b.address for b in result if b.name == "x")
        self.assertEqual(x_addr, 100)


def _assert_legal_packing(test, result, expected_addresses, size, alignment):
    """Assert a CP-SAT layout is *valid* rather than address-for-address equal to
    the gap heuristics' answer.

    The solver is a satisfiability search, so it returns some legal packing, not
    the specific addresses first-fit/best-fit pick. Shared by both CP-SAT entry
    points: the joint suite and the placement-only suite check the same
    invariants (aligned, within capacity, no overlap between live buffers) plus
    "places at least as many buffers as the heuristic", which holds because the
    solver minimises HBM traffic.
    """
    placed = [b for b in result if b.address is not None]
    # Aligned, within capacity, and no address shared between buffers live at a
    # common tick -- in-place pairs included, which are legal only at the single
    # shared base they were merged at.
    _assert_legal_layout(test, result, size, alignment)
    # Below one alignment unit of capacity the solver's unit model rounds to
    # zero and can't represent any placement, so the count comparison does not
    # apply.
    if size // alignment >= 1:
        expected = (
            next(iter(expected_addresses))
            if isinstance(expected_addresses, set)
            else expected_addresses
        )
        min_placed = sum(1 for a in expected if a is not None)
        test.assertGreaterEqual(len(placed), min_placed)


class JointDivisionSolverTests(BaseLayoutSolverTests):
    """Shared tests for a joint core-division solver: it picks each buffer's
    division from its candidate list while keeping producer/consumer slicing
    consistent. This is a mixin (no ``TestCase`` base, so it is not collected on
    its own); concrete subclasses set ``solver_class``.

    It also inherits ``BaseLayoutSolverTests``. Those shared tests model flat
    placement (every live buffer gets an address), which the joint solver's
    LX-residency model does not: a buffer resides only if a consumer reads it
    from scratchpad, and the solver returns *a* valid packing rather than the
    specific addresses a gap heuristic picks. The overrides below bridge the
    gap -- ``make_buffer`` emits division-carrying buffers, ``solve`` attaches a
    synthetic sink so the base buffers are residency-eligible, and
    ``check_result`` validates the packing is legal and at least as full as the
    heuristic rather than asserting exact addresses.
    """

    # Narrower than the base suite's: these tests drive the joint entry point.
    solver_class: type[CoreDivisionLayoutSolver] = None  # type: ignore[assignment]

    def make_buffer(self, name, size, uses, **kwargs):
        # The joint solver requires every buffer to carry at least one core
        # division; the base suite's buffers are undivided, so attach the
        # whole-buffer division. Any in-place / producer edges a base test
        # declares need matching pairs so the slicing gate permits the
        # merge/residency (whole <-> whole is the (0, 0) pair).
        edges = set(kwargs.get("in_place_parents", [])) | set(kwargs.get("parents", []))
        matches = {p: [(0, 0)] for p in edges}
        matches.update(kwargs.pop("cd_parent_matches", {}))
        return CoreDivisionBuffer(
            name,
            size,
            uses,
            core_divisions=_whole(),
            cd_parent_matches=matches,
            **kwargs,
        )

    def solve(self, buffers, size=LARGE_SIZE, alignment=1):
        # The base buffers carry no consumer edges, so under the residency gate
        # the solver would force-spill every one of them. Attach a single
        # synthetic sink that consumes them all, making each residency-eligible.
        # The sink has no consumer of its own, so it is always spilled and
        # occupies nothing; strip it from the returned layout.
        if not buffers:
            return []
        if size // alignment < 1:
            # Below one alignment unit the solver's unit-scaled capacity rounds to
            # zero and the solver can't represent any placement; the layout is
            # trivially all-spilled, so return the buffers unplaced directly.
            return buffers
        names = [b.name for b in buffers]
        last = max(max(b.uses) for b in buffers)
        sink = CoreDivisionBuffer(
            "__sink__",
            1,
            [last + 1],
            core_divisions=_whole(),
            parents=names,
            cd_parent_matches={n: [(0, 0)] for n in names},
        )
        self.last_solver = self.solver_class(buffers + [sink], size, alignment)
        result = self.last_solver.plan_layout_and_core_divisions()
        result = [b for b in result if b.name != "__sink__"]
        _assert_legal_layout(self, result, size, alignment)
        return result

    def check_result(self, result, expected_addresses, size, alignment):
        _assert_legal_packing(self, result, expected_addresses, size, alignment)

    def test_layout_with_inplace(self):
        # A producer->consumer chain (A->B->...->TERMINAL) gives every buffer a
        # consumer edge so it may reside; whole-only divisions keep footprint ==
        # size so capacity pressure forces the in-place merge to fire. P reuses
        # its in-place parent G's storage. The chain tail TERMINAL is
        # consumer-less and is correctly force-spilled by the no-consumer
        # residency gate, so it is the one buffer left without an address.
        # parents / cd_parent_matches are set by the chain loop below, so only
        # the fields that differ from the defaults are passed here: every buffer
        # carries the whole-only division, and P declares its in-place parents.
        buffers = [
            CoreDivisionBuffer("A", 60, [0, 2], core_divisions=_whole()),
            CoreDivisionBuffer("B", 30, [1, 4], core_divisions=_whole()),
            CoreDivisionBuffer("C", 30, [2, 13], core_divisions=_whole()),
            CoreDivisionBuffer("D", 30, [3, 4], core_divisions=_whole()),
            CoreDivisionBuffer("E", 30, [4, 5], core_divisions=_whole()),
            CoreDivisionBuffer("F", 60, [5, 6], core_divisions=_whole()),
            CoreDivisionBuffer("G", 30, [6, 15], core_divisions=_whole()),
            CoreDivisionBuffer("H", 30, [7, 8], core_divisions=_whole()),
            CoreDivisionBuffer("I", 30, [8, 9], core_divisions=_whole()),
            CoreDivisionBuffer("J", 15, [9, 16], core_divisions=_whole()),
            CoreDivisionBuffer("K", 15, [10, 12], core_divisions=_whole()),
            CoreDivisionBuffer("L", 15, [11, 12], core_divisions=_whole()),
            CoreDivisionBuffer("M", 15, [12, 13], core_divisions=_whole()),
            CoreDivisionBuffer("N", 30, [13, 15], core_divisions=_whole()),
            CoreDivisionBuffer("O", 45, [14, 15], core_divisions=_whole()),
            CoreDivisionBuffer(
                "P",
                30,
                [15, 16],
                in_place_parents=["G", "N"],
                core_divisions=_whole(),
            ),
            CoreDivisionBuffer("Q", 75, [16, 17], core_divisions=_whole()),
            # Consumer-less tail: the allocator declares its non-residency
            # ("no consumer reads it from LX") up front, exactly as it would for
            # any buffer nothing reads from LX, and the solver honours it.
            CoreDivisionBuffer(
                "TERMINAL",
                75,
                [17, 18],
                core_divisions=_whole(),
                residency_reason="no consumer reads it from LX",
            ),
        ]
        for i in range(1, len(buffers)):
            buffers[i].cd_parent_matches = {buffers[i - 1].name: [(0, 0)]}
            buffers[i].parents = [buffers[i - 1].name]
        buffers_by_name = {b.name: b for b in buffers}
        # The in-place merge gate matches on cd_parent_matches, not on the linear
        # parents chain, so P's in-place parents G/N need explicit pairs too.
        buffers_by_name["P"].cd_parent_matches.update({"G": [(0, 0)], "N": [(0, 0)]})

        results = self.solver_class(
            buffers, size=120, alignment=1
        ).plan_layout_and_core_divisions()
        results_by_name = {b.name: b for b in results}
        # Every buffer is placed except the consumer-less chain tail TERMINAL.
        self.assertTrue(all(b.address is not None for b in results[:-1]))
        self.assertIsNone(results_by_name["TERMINAL"].address)
        # P reuses its in-place parent G's storage.
        self.assertEqual(results_by_name["P"].address, results_by_name["G"].address)

    def test_unset_core_divisions_raises(self):
        # The solver no longer has a placement-only fallback for unset divisions:
        # every buffer must carry at least one enumerated core division (the real
        # allocator always supplies at least the whole-buffer division), so an
        # undivided buffer is a usage error caught up front.
        plain = [
            CoreDivisionBuffer("x", 60, [0, 1]),
            CoreDivisionBuffer("y", 60, [1, 2]),
        ]
        with self.assertRaises(AssertionError):
            self.solver_class(
                plain, size=120, alignment=1
            ).plan_layout_and_core_divisions()

    def test_picks_matching_division_to_fit(self):
        # Producer P (total 400) feeds consumer C (total 400); both overlap in
        # time so the whole (partition 1) division can't fit in 256. The only
        # feasible plan splits both /4 (per-core 100 each) AND picks the same
        # slicing signature so the shared buffer is locality-clean.
        P = CoreDivisionBuffer("P", 400, [0, 1], core_divisions=_divs())
        C = CoreDivisionBuffer(
            "C",
            400,
            [1, 3],
            core_divisions=_divs(),
            parents=["P"],
            cd_parent_matches={"P": [(0, 0), (1, 1)]},
        )
        # Give C a downstream consumer so it isn't force-spilled by no_consumer.
        D = CoreDivisionBuffer(
            "D",
            100,
            [3, 4],
            core_divisions=_divs(),
            parents=["C"],
            cd_parent_matches={"C": [(0, 0), (1, 1)]},
        )
        result = {
            b.name: b
            for b in self.solver_class(
                [P, C, D], size=256, alignment=1
            ).plan_layout_and_core_divisions()
        }

        self.assertIsNotNone(result["P"].address)
        self.assertIsNotNone(result["C"].address)
        # P resident => its division matches a consumer (C); both chose the /4
        # clean split, so their signatures agree.
        p_cd = result["P"].core_divisions[result["P"].chosen_division]
        c_cd = result["C"].core_divisions[result["C"].chosen_division]
        self.assertEqual(_signature_key(p_cd), _signature_key(c_cd))
        self.assertEqual(p_cd.output_partition, 4)

    def test_no_consumer_division_buffer_is_spilled(self):
        # "Nothing reads this from LX" is a graph fact, so the allocator decides
        # it (read_count == 0 -> residency_reason) rather than the solver
        # re-deriving it from the absence of consumer edges. The solver's job is
        # to honour that verdict and report it back.
        leaf = CoreDivisionBuffer(
            "leaf",
            40,
            [0, 1],
            core_divisions=_divs(),
            residency_reason="no consumer reads it from LX",
        )
        solver = self.solver_class([leaf], size=256, alignment=1)
        result = solver.plan_layout_and_core_divisions()
        self.assertIsNone(result[0].address)
        self.assertEqual(result[0].spill_reason, "no consumer reads it from LX")

    def test_oversized_min_footprint_is_spilled(self):
        # Even the smallest candidate footprint (total/4 = 250) exceeds the
        # tiny capacity, so the buffer is force-spilled.
        P = CoreDivisionBuffer("P", 1000, [0, 1], core_divisions=_divs())
        C = CoreDivisionBuffer(
            "C",
            1000,
            [1, 2],
            core_divisions=_divs(),
            parents=["P"],
        )
        result = {
            b.name: b
            for b in self.solver_class(
                [P, C], size=200, alignment=1
            ).plan_layout_and_core_divisions()
        }
        self.assertIsNone(result["P"].address)


@unittest.skipUnless(_HAS_ORTOOLS, "ortools not installed")
class TestCpSatJointDivision(JointDivisionSolverTests, TestCase):
    """The OR-Tools CP-SAT joint core-division + LX placement solver. Runs the
    shared ``JointDivisionSolverTests`` (legal packing, residency under the
    slicing gate, in-place reuse) via ``self.solver_class``.

    The cases below target CP-SAT-specific encoding details: in-place reuse is
    modelled by *shortening the parent's lifetime* by the handoff tick under a
    global ``AddNoOverlap2D``, so they pin down chain-sharing and the degenerate
    single-use (zero-width) parent."""

    solver_class = CpSatLayoutSolver

    def test_symbolic_reciprocal_core_count_selects_the_faster_candidate(self):
        buf = CoreDivisionBuffer(
            "reduction_out",
            128,
            [0, 1],
            core_divisions=[
                CoreDivision(splits={"b": 1, "h": 4, "q": 2}),
                CoreDivision(splits={"b": 2, "h": 4, "q": 4}),
            ],
            residency_reason="no consumer reads it from LX",
        )
        cost = sympy.Integer(32_000) / buf.sym_cores
        (result,) = self.solver_class(
            [buf], size=1 << 20, alignment=1
        ).plan_layout_and_core_divisions(cost)

        self.assertEqual(result.chosen_division, 1)
        self.assertEqual(float(cost.xreplace(solved_bindings([result]))), 1000.0)

    def test_solve_runs_without_the_variable_shaving_subsolvers(self):
        from ortools.sat.python import cp_model

        ignored = []
        solve = cp_model.CpSolver.Solve

        def record_and_solve(solver, model, *args, **kwargs):
            ignored.append(list(solver.parameters.ignore_subsolvers))
            return solve(solver, model, *args, **kwargs)

        buf = CoreDivisionBuffer("out", 100, [0, 1], core_divisions=_whole())
        with mock.patch.object(cp_model.CpSolver, "Solve", record_and_solve):
            self.solver_class(
                [buf], size=1 << 20, alignment=1
            ).plan_layout_and_core_divisions()

        self.assertTrue(ignored)
        for names in ignored:
            self.assertEqual(
                set(names),
                {
                    "variables_shaving",
                    "variables_shaving_no_lp",
                    "variables_shaving_max_lp",
                },
            )

    def test_inplace_chain_shares_single_slot(self):
        # A 3-level in-place chain gp -> p -> c (each parent.end_time ==
        # child.start_time + 1) with whole-only divisions and capacity for just
        # one 100-byte buffer. gp & p are live together, as are p & c, so
        # without reuse the peak is 200 and something spills. The only feasible
        # full-residency plan merges the whole chain onto one shared slot --
        # exactly what the lifetime-shortening encoding must allow. A sink keeps
        # the tail residency-eligible.
        gp = CoreDivisionBuffer("gp", 100, [0, 1], core_divisions=_whole())
        p = CoreDivisionBuffer(
            "p", 100, [1, 2], core_divisions=_whole(), in_place_parents=["gp"]
        )
        c = CoreDivisionBuffer(
            "c", 100, [2, 3], core_divisions=_whole(), in_place_parents=["p"]
        )
        sink = CoreDivisionBuffer("__sink__", 1, [4], core_divisions=_whole())
        chain = [gp, p, c, sink]
        for i in range(1, len(chain)):
            chain[i].parents = [chain[i - 1].name]
            chain[i].cd_parent_matches = {chain[i - 1].name: [(0, 0)]}
        res = {
            b.name: b
            for b in self.solver_class(
                chain, size=150, alignment=1
            ).plan_layout_and_core_divisions()
        }
        # The whole chain resides, sharing one address (the sink spills: no
        # consumer of its own).
        for n in ("gp", "p", "c"):
            self.assertIsNotNone(res[n].address, f"{n} should reside")
        self.assertEqual(res["gp"].address, res["p"].address)
        self.assertEqual(res["p"].address, res["c"].address)

    def test_single_use_parent_inplace_zero_width(self):
        # Degenerate case: the parent has a single use (uses=[0]), so its only
        # live tick IS the handoff. Shortening it by that tick yields a
        # zero-width time interval, which the 2D propagator ignores -- the child
        # still holds the shared slot. The merge must fire (capacity fits only
        # one 100-byte buffer) and the child must reuse the parent's address.
        #
        # ``gp`` has to be an input clone (``first_use_is_read``) rather than a
        # computed buffer: a computed buffer's lone use is its write, so it is
        # never read and cannot hand storage over at all -- forbidden by
        # ``_check_in_place_relationships``. A clone read exactly once is the
        # real shape of a single-use in-place parent. The flag does reach
        # ``spill_cost`` -- it is read there unconditionally -- but cancels: it
        # raises ``read_count`` by one and is discounted by one, so the cost is
        # 100 with it or without it. (``boundary`` decides only ``is_intermediate``,
        # and ``CoreDivisionBuffer`` tracks that independently of the flag.) So
        # the flag leaves the zero-width interval under test.
        gp = CoreDivisionBuffer(
            "gp", 100, [0], first_use_is_read=True, core_divisions=_whole()
        )  # end_time=1
        c = CoreDivisionBuffer(
            "c",
            100,
            [0, 1],
            core_divisions=_whole(),
            in_place_parents=["gp"],
            parents=["gp"],
            cd_parent_matches={"gp": [(0, 0)]},
        )
        sink = CoreDivisionBuffer(
            "__sink__",
            1,
            [2],
            core_divisions=_whole(),
            parents=["c"],
            cd_parent_matches={"c": [(0, 0)]},
        )
        res = {
            b.name: b
            for b in self.solver_class(
                [gp, c, sink], size=150, alignment=1
            ).plan_layout_and_core_divisions()
        }
        self.assertIsNotNone(res["gp"].address, "single-use parent should reside")
        self.assertIsNotNone(res["c"].address, "child should reside")
        self.assertEqual(res["gp"].address, res["c"].address)

    def test_spill_reasons_recorded(self):
        # The solver records a per-buffer drop cause for every spilled buffer so
        # the allocator can report why each landed in HBM. The two sources are
        # covered: `leaf` and `C` carry the allocator's declared verdict (nothing
        # reads them from LX), while `big` is spilled by the solver's own
        # capacity check -- its smallest per-core footprint (1000/4) exceeds the
        # 200 B limit.
        leaf = CoreDivisionBuffer(
            "leaf",
            40,
            [0, 1],
            core_divisions=_whole(),
            residency_reason="no consumer reads it from LX",
        )
        big = CoreDivisionBuffer(
            "big", 1000, [0, 1], core_divisions=[CoreDivision(splits={256: 4})]
        )
        C = CoreDivisionBuffer(
            "C",
            100,
            [1, 2],
            core_divisions=[CoreDivision(splits={256: 4})],
            parents=["big"],
            residency_reason="no consumer reads it from LX",
        )
        solver = self.solver_class([leaf, big, C], size=200, alignment=1)
        result = {b.name: b for b in solver.plan_layout_and_core_divisions()}

        # All three spill; each carries its reason.
        self.assertIsNone(result["big"].address)
        self.assertIn("capacity", result["big"].spill_reason)
        self.assertIn("no consumer", result["leaf"].spill_reason)
        # A resident buffer gets no spill reason.
        for buf in result.values():
            self.assertEqual(buf.address is None, buf.spill_reason is not None)

    def test_balance_prefers_balanced_division(self):
        # verify the solver prefers the balanced core split
        unbalanced = CoreDivision(splits={256: 4})  # 4 cores, cost 16
        balanced = CoreDivision(splits={256: 2, 128: 2})  # 4 cores, cost 8
        self.assertEqual(unbalanced.cores_used, balanced.cores_used)
        a = CoreDivisionBuffer(
            "a",
            400,
            [0, 1],
            core_divisions=[unbalanced, balanced],
            residency_reason="no consumer reads it from LX",
        )
        b = CoreDivisionBuffer(
            "b",
            400,
            [0, 1],
            core_divisions=[balanced, unbalanced],
            residency_reason="no consumer reads it from LX",
        )
        result = {
            buf.name: buf
            for buf in self.solver_class(
                [a, b], size=256, alignment=1
            ).plan_layout_and_core_divisions()
        }
        for name in ("a", "b"):
            chosen = result[name].core_divisions[result[name].chosen_division]
            self.assertEqual(
                chosen.output_splits,
                balanced.output_splits,
                f"{name}: balance step should pick the balanced two-axis division",
            )

    def _chosen_tiling(self, buffers, name):
        result = {
            buf.name: buf
            for buf in self.solver_class(
                buffers, size=1 << 20, alignment=1
            ).plan_layout_and_core_divisions()
        }
        return result[name].core_divisions[result[name].chosen_division].tiling

    def test_cut_stage_joins_the_op_between_producer_and_consumer(self):
        # Op order a, b, c; c reads a and b. a and c can only be tiled, b may
        # go either way. Loop groups are consecutive runs, so an untiled b
        # splits a from c and copies a out: two cuts (a, and c before the
        # sink) against one when b joins the run. Nothing else separates the
        # two plans -- all resident, one core each -- and the tile-count stage
        # alone would pick the untiled b.
        spec = TileSpec((TileAxis(host_dim=0, count=2),))
        tiled, untiled = CoreDivision(tiling=spec), CoreDivision()
        a = CoreDivisionBuffer("a", 128, [0, 2], core_divisions=[tiled])
        b = CoreDivisionBuffer("b", 128, [1, 2], core_divisions=[untiled, tiled])
        c = CoreDivisionBuffer(
            "c",
            128,
            [2, 3],
            core_divisions=[tiled],
            parents=["a", "b"],
            cd_parent_matches={"a": [(0, 0)], "b": [(0, 0), (1, 0)]},
        )
        sink = CoreDivisionBuffer(
            "__sink__",
            1,
            [3],
            core_divisions=_whole(),
            parents=["c"],
            cd_parent_matches={"c": [(0, 0)]},
        )
        self.assertEqual(self._chosen_tiling([a, b, c, sink], "b"), spec)

    def test_cut_stage_counts_a_tiled_graph_output(self):
        # A graph output is copied out of its loop even when its only consumer
        # shares the nest, so tiling it costs a cut. Here that tiling is also
        # the more parallel division, which the parallelism stage would take
        # if the cut went uncounted.
        spec = TileSpec((TileAxis(host_dim=0, count=2),))
        parallel = CoreDivision(splits={sympy.Symbol("x"): 2}, tiling=spec)
        out = CoreDivisionBuffer(
            "out",
            128,
            [0, 1],
            core_divisions=[CoreDivision(), parallel],
            boundary=BufferType.Output,
        )
        consumer = CoreDivisionBuffer(
            "consumer",
            128,
            [1, 2],
            core_divisions=[CoreDivision(tiling=spec)],
            parents=["out"],
            cd_parent_matches={"out": [(0, 0), (1, 0)]},
        )
        sink = CoreDivisionBuffer(
            "__sink__",
            1,
            [2],
            core_divisions=_whole(),
            parents=["consumer"],
            cd_parent_matches={"consumer": [(0, 0)]},
        )
        self.assertTrue(
            self._chosen_tiling([out, consumer, sink], "out").is_untiled,
        )

    def test_cut_stage_splits_a_pair_the_table_does_not_match(self):
        # b reads a, and both tilings run the same nest (d0:2), so adjacent
        # they would share it -- but the table has no (tiled a, tiled b) pair:
        # b walks a different dim of a's buffer. Sharing the nest would read
        # the wrong tile, so b must stay untiled even though tiling it is the
        # more parallel division. Every buffer is barred from LX so residency
        # cannot make the choice instead.
        spec = TileSpec((TileAxis(host_dim=0, count=2),))
        barred = "keep residency out of the choice"
        a = CoreDivisionBuffer(
            "a",
            128,
            [0, 1],
            core_divisions=[CoreDivision(tiling=spec)],
            residency_reason=barred,
        )
        b = CoreDivisionBuffer(
            "b",
            128,
            [1, 2],
            core_divisions=[
                CoreDivision(),
                CoreDivision(splits={sympy.Symbol("x"): 2}, tiling=spec),
            ],
            parents=["a"],
            cd_parent_matches={"a": [(0, 0)]},
            residency_reason=barred,
        )
        sink = CoreDivisionBuffer(
            "__sink__",
            1,
            [2],
            core_divisions=_whole(),
            parents=["b"],
            cd_parent_matches={"b": [(0, 0), (1, 0)]},
        )
        self.assertTrue(self._chosen_tiling([a, b, sink], "b").is_untiled)

    def test_cut_stage_splits_a_pair_an_untileable_op_sits_between(self):
        # Op order a, b, c; c reads a, and the table matches their tilings.
        # But b can only be untiled, and loop groups are consecutive runs, so
        # b splits a from c whatever they choose: a tiled is copied out for c
        # to read. That is two cuts (a, and c before the sink) against one for
        # an untiled a. a's tiled candidate also carries a two-core split,
        # which the parallelism stage would take if a and c counted as one nest.
        spec = TileSpec((TileAxis(host_dim=0, count=2),))
        barred = "keep residency out of the choice"
        a = CoreDivisionBuffer(
            "a",
            128,
            [0, 2],
            core_divisions=[
                CoreDivision(),
                CoreDivision(splits={sympy.Symbol("x"): 2}, tiling=spec),
            ],
            residency_reason=barred,
        )
        b = CoreDivisionBuffer(
            "b", 128, [1, 2], core_divisions=_whole(), residency_reason=barred
        )
        c = CoreDivisionBuffer(
            "c",
            128,
            [2, 3],
            core_divisions=[CoreDivision(tiling=spec)],
            parents=["a", "b"],
            cd_parent_matches={"a": [(0, 0), (1, 0)], "b": [(0, 0)]},
            residency_reason=barred,
        )
        sink = CoreDivisionBuffer(
            "__sink__",
            1,
            [3],
            core_divisions=_whole(),
            parents=["c"],
            cd_parent_matches={"c": [(0, 0)]},
        )
        self.assertTrue(self._chosen_tiling([a, b, c, sink], "a").is_untiled)

    def test_cut_stage_joins_a_matched_pair_with_different_specs(self):
        # a -> b -> c, all running a two-tile nest. b's d1:2 is the tiling the
        # table matches with a's d0:2 and c's d0:2 (b reads a transposed), so
        # the three share one nest with a single cut, at c. Keying the nest on
        # spec equality instead would split b off and cost a cut at a as well.
        d0 = TileSpec((TileAxis(host_dim=0, count=2),))
        d1 = TileSpec((TileAxis(host_dim=1, count=2),))
        barred = "keep residency out of the choice"
        a = CoreDivisionBuffer(
            "a",
            128,
            [0, 1],
            core_divisions=[CoreDivision(tiling=d0)],
            residency_reason=barred,
        )
        b = CoreDivisionBuffer(
            "b",
            128,
            [1, 2],
            core_divisions=[CoreDivision(), CoreDivision(tiling=d1)],
            parents=["a"],
            cd_parent_matches={"a": [(0, 1)]},
            residency_reason=barred,
        )
        c = CoreDivisionBuffer(
            "c",
            128,
            [2, 3],
            core_divisions=[CoreDivision(tiling=d0)],
            parents=["b"],
            cd_parent_matches={"b": [(1, 0)]},
            residency_reason=barred,
        )
        sink = CoreDivisionBuffer(
            "__sink__",
            1,
            [3],
            core_divisions=_whole(),
            parents=["c"],
            cd_parent_matches={"c": [(0, 0)]},
        )
        self.assertEqual(self._chosen_tiling([a, b, c, sink], "b"), d1)

    def _plan(self, buffers, size):
        return {
            buf.name: buf
            for buf in self.solver_class(
                buffers, size=size, alignment=1
            ).plan_layout_and_core_divisions()
        }

    @staticmethod
    def _sink(parent):
        return CoreDivisionBuffer(
            "__sink__",
            1,
            [99],
            core_divisions=_whole(),
            parents=[parent],
            cd_parent_matches={parent: [(0, 0)]},
        )

    def test_a_cut_tile_resides_though_its_reader_is_outside_the_nest(self):
        # p can only be tiled and its reader c only untiled, so c reads p's
        # copied-out full buffer from HBM and asks nothing of the tile. The
        # table has no pair for the edge, which once held p out of LX; the
        # tile is read by its copy op and resides.
        spec = TileSpec((TileAxis(host_dim=0, count=2),))
        p = CoreDivisionBuffer(
            "p", 128, [0, 1], core_divisions=[CoreDivision(tiling=spec)]
        )
        c = CoreDivisionBuffer("c", 128, [1, 2], core_divisions=_whole(), parents=["p"])
        res = self._plan([p, c, self._sink("c")], size=1 << 20)
        self.assertIsNotNone(res["p"].address)

    def test_a_cut_tile_takes_the_space_it_resides_in(self):
        # q is alive across p's write. p's tile (64) and q (64) do not both fit
        # in 100, and keeping the tile saves more traffic than keeping q: a
        # spilled tile is written to HBM and read back by its copy. With p
        # held out of LX, as it once was at a cut, q would have resided.
        spec = TileSpec((TileAxis(host_dim=0, count=2),))
        q = CoreDivisionBuffer("q", 64, [0, 2], core_divisions=_whole())
        p = CoreDivisionBuffer(
            "p", 128, [1, 2], core_divisions=[CoreDivision(tiling=spec)]
        )
        r = CoreDivisionBuffer(
            "r",
            1,
            [2, 3],
            core_divisions=_whole(),
            parents=["q", "p"],
            cd_parent_matches={"q": [(0, 0)]},
        )
        res = self._plan([q, p, r, self._sink("r")], size=100)
        self.assertIsNotNone(res["p"].address)
        self.assertIsNone(res["q"].address)

    def test_a_cut_tile_resides_only_as_its_copy_can_read_it(self):
        # p is a cut, so its copy op is the tile's reader. The copy walks p's
        # output and has no reduction axis: it reads the tile from LX only
        # where each core holds a slice of that output. Splitting the
        # reduction axis as well uses twice the cores, and the solve once took
        # that division for a tile it had placed in LX, which the tiled graph
        # then spilled, as no division of the copy could read it.
        spec = TileSpec((TileAxis(host_dim=0, count=2),))
        out, red = sympy.Symbol("d0"), sympy.Symbol("d1")
        p = CoreDivisionBuffer(
            "p",
            128,
            [0, 1],
            core_divisions=[
                CoreDivision(splits={out: 2}, tiling=spec),
                CoreDivision(
                    splits={out: 2, red: 2},
                    reduction_syms=frozenset({red}),
                    tiling=spec,
                ),
            ],
        )
        c = CoreDivisionBuffer("c", 128, [1, 2], core_divisions=_whole(), parents=["p"])
        res = self._plan([p, c, self._sink("c")], size=1 << 20)
        self.assertIsNotNone(res["p"].address)
        self.assertEqual(res["p"].chosen_division, 0)

    def test_a_buffer_read_by_a_nest_lives_until_the_nest_ends(self):
        # w is untiled and read by b, the first op of the nest b, c. Every
        # iteration of the nest reads w again, so it stays alive through c and
        # c's copy. Untiled lifetimes end w at b, and then w + b (80) and
        # b + c (80) both fit in 100; held to the end of the nest, w + b + c
        # (120) do not, and w is the cheapest of the three to spill.
        spec = TileSpec((TileAxis(host_dim=0, count=2),))
        tiled = [CoreDivision(tiling=spec)]
        w = CoreDivisionBuffer("w", 40, [0, 1], core_divisions=_whole())
        b = CoreDivisionBuffer(
            "b",
            80,
            [1, 2],
            core_divisions=tiled,
            parents=["w"],
            cd_parent_matches={"w": [(0, 0)]},
        )
        c = CoreDivisionBuffer(
            "c",
            80,
            [2, 3],
            core_divisions=tiled,
            parents=["b"],
            cd_parent_matches={"b": [(0, 0)]},
        )
        res = self._plan([w, b, c, self._sink("c")], size=100)
        self.assertIsNone(res["w"].address)
        self.assertIsNotNone(res["b"].address)
        self.assertIsNotNone(res["c"].address)

    def test_a_cut_copies_out_the_padding_of_an_uneven_tiling(self):
        # p is tiled 5 or 6 ways over 12 rows, and its reader c is untiled, so
        # p is cut either way. 5 tiles of 3 pad the full buffer to 15 rows
        # (#741), and the copy moves all of them, resident or spilled; 6 tiles
        # of 2 pad nothing. Priced at the unpadded size, the two tie on
        # traffic and the tile-count tiebreak takes 5.
        for capacity in (1 << 20, 1):
            with self.subTest(resident=capacity > 1):
                p = CoreDivisionBuffer(
                    "p",
                    1200,
                    [0, 1],
                    core_divisions=[
                        CoreDivision(tiling=TileSpec((TileAxis(0, count),)))
                        for count in (5, 6)
                    ],
                )
                p.padded_extents = {0: (12, 12)}
                c = CoreDivisionBuffer(
                    "c", 1200, [1, 2], core_divisions=_whole(), parents=["p"]
                )
                res = self._plan([p, c, self._sink("c")], size=capacity)
                self.assertEqual((res["p"].address is not None), capacity > 1)
                tiling = res["p"].core_divisions[res["p"].chosen_division].tiling
                self.assertEqual(tiling.count_for((0, False)), 6)

    def test_a_graph_output_cut_copies_out_the_padding_of_an_uneven_tiling(self):
        # As above, for a graph output: spill_cost drops its write-out as
        # unavoidable, but only the unpadded part is. 5 tiles of 3 write a
        # 15-row buffer where 6 tiles of 2 write 12 rows, resident or spilled,
        # and SA charges that through the extractor's padded write. Without
        # the padding priced here, the two tie and 5 wins the tile-count
        # tiebreak.
        for capacity in (1 << 20, 1):
            with self.subTest(resident=capacity > 1):
                p = CoreDivisionBuffer(
                    "p",
                    1200,
                    [0, 1],
                    core_divisions=[
                        CoreDivision(tiling=TileSpec((TileAxis(0, count),)))
                        for count in (5, 6)
                    ],
                    boundary=BufferType.Output,
                    untiled_bar="no consumer reads it from LX",
                )
                p.padded_extents = {0: (12, 12)}
                res = self._plan([p], size=capacity)
                self.assertEqual((res["p"].address is not None), capacity > 1)
                tiling = res["p"].core_divisions[res["p"].chosen_division].tiling
                self.assertEqual(tiling.count_for((0, False)), 6)

    def test_a_tiled_graph_output_resides_as_a_tile(self):
        # Nothing reads a graph output from LX while it is untiled. Tiled, its
        # copy op does, so the bar holds only for the untiled candidate.
        spec = TileSpec((TileAxis(host_dim=0, count=2),))
        reason = "no consumer reads it from LX"
        tiled_out = CoreDivisionBuffer(
            "tiled_out",
            128,
            [0],
            core_divisions=[CoreDivision(tiling=spec)],
            boundary=BufferType.Output,
            untiled_bar=reason,
        )
        untiled_out = CoreDivisionBuffer(
            "untiled_out",
            128,
            [1],
            core_divisions=_whole(),
            boundary=BufferType.Output,
            untiled_bar=reason,
        )
        res = self._plan([tiled_out, untiled_out], size=1 << 20)
        self.assertIsNotNone(res["tiled_out"].address)
        self.assertIsNone(res["untiled_out"].address)
        self.assertEqual(res["untiled_out"].spill_reason, reason)

    def test_an_untiled_bar_is_absolute_for_a_solver_without_tilings(self):
        buf = CoreDivisionBuffer(
            "out", 128, [0], untiled_bar="no consumer reads it from LX"
        )
        solver = GreedyLayoutSolver([buf], size=1 << 20)
        self.assertEqual(solver.excluded(buf), "no consumer reads it from LX")

    def test_a_cut_is_charged_the_traffic_of_its_copy(self):
        # Untiled, p (128) does not fit in 100 and spills: one write and c's
        # read. Tiled, its tile fits -- but c is outside the nest, so the copy
        # still writes p to HBM and c still reads it from there. Tiling saves
        # nothing, and with no charge for the copy it would look free.
        spec = TileSpec((TileAxis(host_dim=0, count=2),))
        p = CoreDivisionBuffer(
            "p",
            128,
            [0, 1],
            core_divisions=[CoreDivision(), CoreDivision(tiling=spec)],
        )
        c = CoreDivisionBuffer(
            "c",
            1,
            [1, 2],
            core_divisions=_whole(),
            parents=["p"],
            cd_parent_matches={"p": [(0, 0)]},
        )
        res = self._plan([p, c, self._sink("c")], size=100)
        chosen = res["p"].core_divisions[res["p"].chosen_division]
        self.assertTrue(chosen.tiling.is_untiled)

    def test_tiling_is_chosen_when_it_keeps_a_chain_resident(self):
        # Untiled, neither p nor c (128 each) fits in 100. Tiled into one nest,
        # p's tile hands its slot to c's in place and both reside; only c's
        # copy and the sink's read reach HBM.
        spec = TileSpec((TileAxis(host_dim=0, count=2),))
        either = [CoreDivision(), CoreDivision(tiling=spec)]
        p = CoreDivisionBuffer("p", 128, [0, 1], core_divisions=list(either))
        c = CoreDivisionBuffer(
            "c",
            128,
            [1, 2],
            core_divisions=list(either),
            parents=["p"],
            cd_parent_matches={"p": [(0, 0), (1, 1)]},
            in_place_parents=["p"],
        )
        res = self._plan([p, c, self._sink("c")], size=100)
        for name in ("p", "c"):
            chosen = res[name].core_divisions[res[name].chosen_division]
            self.assertEqual(chosen.tiling, spec, name)
            self.assertIsNotNone(res[name].address, name)
        self.assertEqual(res["p"].address, res["c"].address)

    def test_a_skip_connection_is_cut_where_an_untiled_op_splits_the_run(self):
        # Op order a, b, c: b reads a, and c reads a and b. a and c can only be
        # tiled and b only untiled, so b splits the run although a feeds c
        # directly. a is then a cut: b and c both read its full copy from HBM,
        # and its tile is free once the copy has drained it. LX holds one tile
        # (64), so a's and c's both reside only because a's does not wait for
        # c, its last reader in op order.
        spec = TileSpec((TileAxis(host_dim=0, count=2),))
        a = CoreDivisionBuffer(
            "a", 128, [0, 1, 2], core_divisions=[CoreDivision(tiling=spec)]
        )
        b = CoreDivisionBuffer(
            "b",
            128,
            [1, 2],
            core_divisions=_whole(),
            parents=["a"],
            residency_reason="keep b out of the choice",
        )
        c = CoreDivisionBuffer(
            "c",
            128,
            [2, 3],
            core_divisions=[CoreDivision(tiling=spec)],
            parents=["a", "b"],
            cd_parent_matches={"a": [(0, 0)]},
        )
        res = self._plan([a, b, c, self._sink("c")], size=64)
        self.assertIsNotNone(res["a"].address)
        self.assertIsNotNone(res["c"].address)

    def test_reciprocal_cost_expr_with_all_core_counts_positive(self):
        # Regression for a ``MODEL_INVALID`` failure ("The domain of the
        # divisor cannot contain 0"): a reciprocal-of-cores cost term (as the
        # matmul pt_eff formula produces) is lowered to an ``AddDivisionEquality``
        # whose divisor is ``t.cores`` -- CP-SAT rejects that divisor's domain
        # if it can be 0, even when every actual candidate uses at least one
        # core.
        #
        # Mirrors a real [512,4096] @ [4096,4096] matmul with two 32-core
        # candidates that split differently across 3 vs 2 axes: {b=4, m=8} (2
        # symbols) and {b=4, m=4, k=2} (3 symbols, reduction-split). The union
        # of split keys across candidates is what puts 3 symbols on the
        # buffer's ``sym_cores`` product, matching the reported repro.
        buf = CoreDivisionBuffer(
            "mm_out",
            128,
            [0, 1],
            core_divisions=[
                CoreDivision(splits={"b": 4, "m": 8}),
                CoreDivision(
                    splits={"b": 4, "m": 4, "k": 2}, reduction_syms=frozenset({"k"})
                ),
            ],
        )
        self.assertEqual(buf.core_divisions[0].cores_used, 32)
        self.assertEqual(buf.core_divisions[1].cores_used, 32)

        cost_expr = 1 / buf.sym_cores
        result = {
            b.name: b
            for b in self.solver_class(
                [buf], size=1 << 20, alignment=1
            ).plan_layout_and_core_divisions(cost_expr)
        }
        self.assertIsNotNone(result["mm_out"].chosen_division)


@unittest.skipUnless(_HAS_ORTOOLS, "division gate tests need ortools")
class TestCpSatDivisionGate(TestCase):
    def test_gate_preserves_exact_allowed_assignments(self):
        from torch_spyre._inductor.scratchpad.ilp_solver_ortools import _gate_divisions

        class Solutions(cp_model.CpSolverSolutionCallback):
            def __init__(self, variables):
                super().__init__()
                self.variables = variables
                self.values = set()

            def on_solution_callback(self):
                self.values.add(tuple(self.value(v) for v in self.variables))

        pairs = [(0, 0), (0, 2), (1, 1), (1, 1)]
        for compatible, shared, fixed, negated in (
            ([], False, False, False),
            (pairs, False, False, False),
            (pairs, False, False, True),
            (pairs, True, False, False),
            (pairs, False, True, False),
            ([(0, 0)], True, True, False),
        ):
            with self.subTest(
                compatible=compatible, shared=shared, fixed=fixed, negated=negated
            ):
                model = cp_model.CpModel()
                source = model.new_int_var(0, 0 if fixed else 1, "source")
                dest = source if shared else model.new_int_var(0, 2, "dest")
                enabled = model.new_bool_var("enabled")
                gate = enabled.Not() if negated else enabled
                _gate_divisions(model, compatible, source, dest, gate)
                self.assertEqual(len(model.proto.variables), 2 if shared else 3)
                solver = cp_model.CpSolver()
                solver.parameters.num_search_workers = 1
                solver.parameters.enumerate_all_solutions = True
                solutions = Solutions([source, dest, enabled])
                self.assertEqual(solver.solve(model, solutions), cp_model.OPTIMAL)
                expected = {
                    (i, j, flag)
                    for i, j, flag in itertools.product(
                        range(1 if fixed else 2), range(3), range(2)
                    )
                    if (not shared or i == j)
                    and ((not flag if not negated else flag) or (i, j) in compatible)
                }
                self.assertEqual(solutions.values, expected)


@unittest.skipUnless(_HAS_ORTOOLS, "cpsat printer tests need ortools")
class TestSympyExprToCpSatPrinter(TestCase):
    """Direct unit tests for ``_SympyExprToCpSat``'s Piecewise/relational-
    condition lowering (``_print_Piecewise``, ``_print_condition``,
    ``_print_And``/``_print_Or``, ``_print_Relational``) and its interval-
    multiplication fallback for products of 3+ CP-SAT int vars
    (``_print_multiply``). Both paths are otherwise only exercised
    incidentally through ``_matmul_split_cost``'s own two ``piecewise()``
    call sites (which only ever build >=/<= conditions and 2-var products)."""

    @staticmethod
    def _optimize(expr, var_domains, maximize):
        model = cp_model.CpModel()
        sym_map = {
            name: model.new_int_var(lo, hi, name)
            for name, (lo, hi) in var_domains.items()
        }
        cp_expr = _SympyExprToCpSat(model, dict(sym_map), {}).convert(expr)
        if maximize:
            model.maximize(cp_expr)
        else:
            model.minimize(cp_expr)
        solver = cp_model.CpSolver()
        status = solver.Solve(model)
        assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE), solver.StatusName(
            status
        )
        return solver, sym_map

    def test_piecewise_relational_lowering(self):
        # x <= 5 picks the identity branch (max 5 over [0, 10]); x > 5 picks
        # 2*x (max 20 at x=10), so the piecewise max over [0, 10] is 20.
        x = sympy.Symbol("x", integer=True)
        expr = sympy.Piecewise((x, x <= 5), (2 * x, True))
        solver, sym_map = self._optimize(expr, {"x": (0, 10)}, maximize=True)
        self.assertEqual(solver.ObjectiveValue(), 20)
        self.assertEqual(solver.Value(sym_map["x"]), 10)

    def test_quarter_power_matches_float_and_rational_exponent(self):
        # split**0.25 and split**Rational(1, 4) get the same x^(1/4)
        # approximation, within its documented 4.5% on [1, 32]; a symbolic
        # exponent is left alone.
        printer = _SympyExprToCpSat(cp_model.CpModel(), {}, {})
        split = sympy.Symbol("split_x", integer=True, positive=True)
        for exp in (0.25, sympy.Rational(1, 4)):
            with self.subTest(exp=exp):
                approx = printer._inv_log_sym(split**exp)
                self.assertIsInstance(approx, sympy.Piecewise)
                for v in (1, 2, 5, 8, 16, 32):
                    self.assertAlmostEqual(
                        float(approx.xreplace({split: v})),
                        v**0.25,
                        delta=0.045 * v**0.25,
                    )
        n = sympy.Symbol("n")
        self.assertEqual(printer._inv_log_sym(split**n), split**n)

    def test_negated_and_unnamed_boolean_products_preserve_every_assignment(self):
        model = cp_model.CpModel()
        a, b = [model.new_bool_var("") for _ in range(2)]
        value = model.new_int_var(-2, 3, "value")
        printer = _SympyExprToCpSat(model, {}, {})
        multiply = printer._print_multiply_two
        cost = (
            multiply(a.Not(), value)
            + 3 * multiply(b, value)
            + 2 * multiply(a, b.Not())
            + multiply(model.new_constant(0), value)
            + multiply(model.new_constant(1), value)
        )
        model.minimize(cost)
        for av, bv, x in itertools.product((0, 1), (0, 1), range(-2, 4)):
            with self.subTest(a=av, b=bv, value=x):
                fixed = model.clone()
                for var, chosen in ((a, av), (b, bv), (value, x)):
                    fixed.add(var == chosen)
                solver = cp_model.CpSolver()
                solver.parameters.num_search_workers = 1
                self.assertEqual(solver.solve(fixed), cp_model.OPTIMAL)
                self.assertEqual(
                    solver.objective_value,
                    (1 - av) * x + 3 * bv * x + 2 * av * (1 - bv) + x,
                )

    def test_a_repeated_condition_reuses_its_literal(self):
        x, y = sympy.symbols("x y", integer=True)
        model = cp_model.CpModel()
        sym_map = {
            "x": model.new_int_var(0, 10, "x"),
            "y": model.new_int_var(0, 10, "y"),
        }
        printer = _SympyExprToCpSat(model, sym_map, {})
        for cond in (x >= 3, sympy.And(x >= 3, y <= 4), sympy.Or(x <= 1, y >= 7)):
            lit = printer._print_condition(cond)
            num_vars = len(model.proto.variables)
            num_constraints = len(model.proto.constraints)
            self.assertIs(printer._print_condition(cond), lit)
            self.assertEqual(len(model.proto.variables), num_vars)
            self.assertEqual(len(model.proto.constraints), num_constraints)

    def test_condition_literals_are_not_shared_between_printers(self):
        x = sympy.Symbol("x", integer=True)
        model = cp_model.CpModel()
        sym_map = {"x": model.new_int_var(0, 10, "x")}
        first = _SympyExprToCpSat(model, sym_map, {})._print_condition(x >= 3)
        second = _SympyExprToCpSat(model, sym_map, {})._print_condition(x >= 3)
        self.assertIsNot(first, second)

    def test_a_condition_repeated_across_piecewises_lowers_correctly(self):
        x = sympy.Symbol("x", integer=True)
        expr = sympy.Piecewise((1, x >= 3), (5, True)) + sympy.Piecewise(
            (2 * x, x >= 3), (0, True)
        )
        for value in range(6):
            solver, _ = self._optimize(expr, {"x": (value, value)}, maximize=True)
            expected = 1 + 2 * value if value >= 3 else 5
            self.assertEqual(solver.ObjectiveValue(), expected)

    def test_repeated_piecewise_guards_preserve_every_assignment(self):
        # Different prices share overlapping guards. The first matching branch
        # must win, and repeated terms must not duplicate the guard encoding.
        x, y = sympy.symbols("x y", integer=True)
        expressions = [
            sympy.Piecewise(
                (k * x + y, sympy.And(x >= 1, y <= 1)),
                (x - k * y, sympy.Or(x >= 2, y <= 0)),
                (k + x * y, True),
            )
            for k in range(1, 17)
        ]
        model = cp_model.CpModel()
        variables = {name: model.new_int_var(-1, 3, name) for name in ("x", "y")}
        printer = _SympyExprToCpSat(model, variables, {})
        costs = [printer.convert(expr) for expr in expressions]
        guards = [
            v
            for v in model.proto.variables
            if v.name.startswith(("cond_", "and_", "or_"))
        ]
        self.assertLessEqual(len(guards), 12)
        model.minimize(sum(costs))
        for a, b in itertools.product(range(-1, 4), repeat=2):
            with self.subTest(x=a, y=b):
                fixed = model.clone()
                fixed.add(variables["x"] == a)
                fixed.add(variables["y"] == b)
                solver = cp_model.CpSolver()
                solver.parameters.num_search_workers = 1
                self.assertEqual(solver.solve(fixed), cp_model.OPTIMAL)
                expected = sum(expr.xreplace({x: a, y: b}) for expr in expressions)
                self.assertAlmostEqual(solver.objective_value, float(expected))

    def test_repeated_constant_conditions_do_not_create_decisions(self):
        x, y = sympy.symbols("x y", integer=True)
        model = cp_model.CpModel()
        variable = model.new_int_var(-2, 2, "y")
        printer = _SympyExprToCpSat(model, {"x": 2, "y": variable}, {})
        expressions = [
            sympy.Piecewise((k * y, x < k), (y - k, True)) for k in range(1, 17)
        ]
        model.minimize(sum(printer.convert(expr) for expr in expressions))
        self.assertFalse(any(v.name.startswith("cond_") for v in model.proto.variables))
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        self.assertEqual(solver.solve(model), cp_model.OPTIMAL)
        expected = min(
            sum(expr.xreplace({x: 2, y: value}) for expr in expressions)
            for value in range(-2, 3)
        )
        self.assertAlmostEqual(solver.objective_value, float(expected))

    def test_division_tables_preserve_costs_for_every_assignment(self):
        # Two selectors and a free residency flag exercise single-menu tables,
        # coupled costs, and predicates that become constant over a whole menu.
        x, y, z, resident = sympy.symbols(
            "split_x split_y split_z resident", integer=True
        )
        # This cost is zero for every division candidate. Multiplying the
        # table-folded zero by residency produces a CP-SAT LinearExpr constant;
        # Min/Max must still accept it and preserve the runtime-cost objective.
        zero_cost = sympy.Piecewise((0, x <= 8), (x, True)) * (1 - resident)
        expressions = [
            sympy.Min(z - 2, zero_cost),
            sympy.Max(z - 2, zero_cost),
            1e-6 * x**2 * y + sympy.Min(0.125 * x * y, 3.25),
            1000 * y / x + 0.25 * sympy.log(x, 2),
            x * y * z * (1 - resident),
            # The single-menu table fits, but multiplying its wide integer
            # by z does not. The original factored terms still fit the bound.
            sympy.Piecewise((80_000_000 * x, x <= 2), (80_000_000 * x + 1, True)) * z,
            sympy.Piecewise(
                (0.25 * x * y, sympy.And(x >= 2, y >= 2)),
                (1e-6 * x**2, sympy.Or(x <= 1, y <= 1)),
                (3, True),
            )
            * (1 - resident),
            sympy.Piecewise(
                (x * resident, sympy.And(x > 0, y > 0, evaluate=False)),
                (y, True),
            ),
        ]
        model = cp_model.CpModel()
        selectors = [
            model.new_int_var(0, n - 1, f"div_{i}") for i, n in enumerate((4, 2))
        ]
        wrappers = [types.SimpleNamespace(division=var) for var in selectors]
        sym_map = {"resident": model.new_bool_var("resident")}
        buffer_map = {}
        for name, owner, raw in (
            ("split_x", 0, [1, 2, 4, 8]),
            ("split_y", 0, [8, 2, 4, 1]),
            ("split_z", 1, [1, 3]),
        ):
            var = model.new_int_var(min(raw), max(raw), name)
            model.add_element(selectors[owner], raw, var)
            sym_map[name] = var
            buffer_map[name] = wrappers[owner], raw
        printer = _SympyExprToCpSat(model, dict(sym_map), buffer_map)
        conventional = _SympyExprToCpSat(model, dict(sym_map), buffer_map)
        with mock.patch.object(conventional, "_division_table", return_value=None):
            expected = [conventional.convert(expr) for expr in expressions]
        actual = [printer.convert(expr) for expr in expressions]
        self.assertTrue(printer._untabled_expr_cache)
        self.assertTrue(
            any(v.name.startswith("division_cost_") for v in model.proto.variables)
        )
        self.assertIsNone(printer._division_table(x * z))
        for i, j, flag in itertools.product(range(4), range(2), (0, 1)):
            with self.subTest(division=i, other=j, resident=flag):
                fixed = model.clone()
                for var, value in zip((*selectors, sym_map["resident"]), (i, j, flag)):
                    fixed.add(var == value)
                solver = cp_model.CpSolver()
                solver.parameters.num_search_workers = 1
                self.assertEqual(solver.solve(fixed), cp_model.OPTIMAL)
                for new, old in zip(actual, expected):
                    self.assertAlmostEqual(
                        solver.float_value(new), solver.float_value(old), places=7
                    )

    def test_candidate_domains_without_selectors_remain_independent(self):
        # These menus calibrate reciprocal scales, but do not identify a
        # shared division. Their different lengths must not be broadcast or
        # mistaken for scalar constants by the table optimization.
        x, y = sympy.symbols("split_x split_y", integer=True, positive=True)
        menus = {"split_x": [1, 2, 4], "split_y": [1, 3]}
        model = cp_model.CpModel()
        variables = {
            name: model.new_int_var_from_domain(cp_model.Domain.FromValues(raw), name)
            for name, raw in menus.items()
        }
        printer = _SympyExprToCpSat(
            model, variables, {name: (None, raw) for name, raw in menus.items()}
        )
        expression = 120 * y / x + sympy.Piecewise(
            (20 * x, sympy.And(x >= 2, y >= 3)), (1, True)
        )
        model.minimize(printer.convert(expression))
        for a, b in itertools.product(menus["split_x"], menus["split_y"]):
            with self.subTest(x=a, y=b):
                fixed = model.clone()
                fixed.add(variables["split_x"] == a)
                fixed.add(variables["split_y"] == b)
                solver = cp_model.CpSolver()
                solver.parameters.num_search_workers = 1
                self.assertEqual(solver.solve(fixed), cp_model.OPTIMAL)
                self.assertAlmostEqual(
                    solver.objective_value, float(expression.xreplace({x: a, y: b}))
                )

    def test_division_table_reuses_affine_values_and_falls_back_for_range(self):
        x = sympy.Symbol("split_x", integer=True)
        model = cp_model.CpModel()
        division = model.new_int_var(0, 2, "division")
        wrapper = types.SimpleNamespace(division=division)
        var = model.new_int_var(1, 5, "split_x")
        model.add_element(division, [1, 3, 5], var)
        printer = _SympyExprToCpSat(
            model, {"split_x": var}, {"split_x": (wrapper, [1, 3, 5])}
        )
        printer.convert(x**2)
        count = len(model.proto.variables)
        printer.convert(0.25 * x**2 + 1.5)
        self.assertEqual(len(model.proto.variables), count)
        # The exact integer table would exceed the product bound. Preserve the
        # original affine expression instead of inventing a rounding scale.
        wide = [1, 2, _MAX_PRODUCT_BOUND + 3]
        printer = _SympyExprToCpSat(
            model, {"split_x": var}, {"split_x": (wrapper, wide)}
        )
        self.assertIsNone(printer._division_table(1e-6 * x))
        self.assertEqual(len(model.proto.variables), count)

    def test_shared_load_penalty_lowers_for_product_degrees(self):
        from torch_spyre._inductor.work_division import _matmul_multicast_penalty

        x, y, resident = sympy.symbols("x y resident", integer=True)
        expression = (
            8192 / 150 * (_matmul_multicast_penalty(x * y) - 1) * (1 - resident)
        )
        for a, b, lx in ((2, 4, 0), (3, 4, 0), (4, 8, 0), (4, 8, 1)):
            solver, _ = self._optimize(
                expression, {"x": (a, a), "y": (b, b), "resident": (lx, lx)}, False
            )
            expected = 8192 / 150 * (_matmul_multicast_penalty(a * b) - 1) * (1 - lx)
            self.assertAlmostEqual(solver.ObjectiveValue(), expected, places=5)

    def test_piecewise_and_or_condition_lowering(self):
        # Exercises _print_And and _print_Or as Piecewise conditions.
        x, y = sympy.symbols("x y", integer=True)
        expr = sympy.Piecewise(
            (1, sympy.And(x >= 3, y >= 3)),
            (2, sympy.Or(x <= 1, y <= 1)),
            (0, True),
        )
        solver, _ = self._optimize(expr, {"x": (0, 5), "y": (0, 5)}, maximize=True)
        self.assertEqual(solver.ObjectiveValue(), 2)

    def test_piecewise_ne_condition_lowering(self):
        # An Eq-conditioned Piecewise branch: sympy.Not(Eq(x, 2)) normalizes to
        # Ne(x, 2) (rel_op "!="), which _print_Relational looks up in
        # _operator_map. Regression for the latent != gap flagged in PR #4202
        # review: every current piecewise() call site only builds >=/<=
        # conditions, so this path is otherwise untested.
        x = sympy.Symbol("x", integer=True)
        expr = sympy.Piecewise((10, sympy.Eq(x, 2)), (x, True))
        solver, sym_map = self._optimize(expr, {"x": (0, 5)}, maximize=True)
        self.assertEqual(solver.ObjectiveValue(), 10)
        self.assertEqual(solver.Value(sym_map["x"]), 2)

    def test_simplify_eq_conjunction(self):
        x, y = sympy.symbols("x y", integer=True)
        cases = [
            (sympy.And(sympy.Eq(x, 2), sympy.Ne(x, 4)), sympy.Eq(x, 2)),
            (sympy.And(sympy.Eq(x, 2), sympy.Ne(x, 2)), sympy.false),
            (sympy.And(sympy.Eq(x, 2), sympy.Eq(x, 4)), sympy.false),
            (
                sympy.And(sympy.Eq(x, 2), sympy.Ne(y, 4), sympy.Ne(x, 3)),
                sympy.And(sympy.Eq(x, 2), sympy.Ne(y, 4)),
            ),
            (sympy.And(sympy.Ne(x, 2), sympy.Ne(x, 4)), None),
            (sympy.And(x >= 2, y <= 4), None),
            (sympy.Eq(x, 2), None),
        ]
        for expr, expected in cases:
            with self.subTest(expr=expr):
                result = _simplify_eq_conjunction(expr)
                self.assertEqual(result, expr if expected is None else expected)

    def test_piecewise_eq_chain_lowers_each_branch_to_its_own_literal(self):
        # Every branch after the first is Eq(x, c) and Ne's of earlier
        # constants, which simplify to Eq(x, c) alone: no AND literal is
        # needed until the default branch.
        x = sympy.Symbol("x", integer=True)
        expr = sympy.Piecewise(
            (10, sympy.Eq(x, 0)),
            (20, sympy.Eq(x, 1)),
            (30, sympy.Eq(x, 2)),
            (x, True),
        )
        for value in range(5):
            solver, _ = self._optimize(expr, {"x": (value, value)}, maximize=True)
            expected = {0: 10, 1: 20, 2: 30}.get(value, value)
            self.assertEqual(solver.ObjectiveValue(), expected)
        model = cp_model.CpModel()
        sym_map = {"x": model.new_int_var(0, 4, "x")}
        _SympyExprToCpSat(model, sym_map, {})._print(expr)
        names = [v.name for v in model.proto.variables]
        self.assertEqual(sum(n.startswith("and_") for n in names), 1, names)
        self.assertFalse(any(n.startswith("piecewise_") for n in names), names)

    def test_piecewise_drops_a_branch_that_cannot_hold(self):
        x = sympy.Symbol("x", integer=True)
        # Built unevaluated so sympy keeps the shadowed second branch.
        expr = sympy.Piecewise(
            (10, sympy.Eq(x, 2)), (20, sympy.Eq(x, 2)), (x, True), evaluate=False
        )
        model = cp_model.CpModel()
        sym_map = {"x": model.new_int_var(0, 4, "x")}
        cp_expr = _SympyExprToCpSat(model, sym_map, {})._print(expr)
        self.assertNotIn("20", str(cp_expr))
        for value in range(5):
            model = cp_model.CpModel()
            sym_map = {"x": model.new_int_var(value, value, "x")}
            model.maximize(_SympyExprToCpSat(model, sym_map, {})._print(expr))
            solver = cp_model.CpSolver()
            self.assertEqual(solver.Solve(model), cp_model.OPTIMAL)
            self.assertEqual(solver.ObjectiveValue(), 10 if value == 2 else value)

    def test_conditional_cost_keeps_small_coefficients(self):
        x, enabled = sympy.symbols("x enabled", integer=True, nonnegative=True)
        # Rounding a small coefficient to zero erases a large total cost.
        expression = sympy.Piecewise((1e-6 * x**2, sympy.Eq(enabled, 1)), (0, True))
        for flag in (0, 1):
            solver, _ = self._optimize(
                expression, {"x": (10000, 10000), "enabled": (flag, flag)}, False
            )
            self.assertAlmostEqual(solver.ObjectiveValue(), 100.0 * flag, places=6)
        solver, _ = self._optimize(
            expression + sympy.Min(0.5 * x, 3.25),
            {"x": (10000, 10000), "enabled": (1, 1)},
            False,
        )
        self.assertAlmostEqual(solver.ObjectiveValue(), 103.25, places=6)
        solver, variables = self._optimize(
            expression + 50 * (1 - enabled),
            {"x": (10000, 10000), "enabled": (0, 1)},
            False,
        )
        self.assertEqual(solver.Value(variables["enabled"]), 0)
        self.assertAlmostEqual(solver.ObjectiveValue(), 50.0, places=6)

    def test_unreplicated_choice_in_a_product_of_splits(self):
        from torch_spyre._inductor.cost_model import ArgTraffic, OpFeatures, predict_ops

        b, m = sympy.symbols("b m", integer=True, positive=True)

        def price(replication):
            return predict_ops(
                [
                    OpFeatures(
                        "bmm",
                        True,
                        64,
                        8,
                        2,
                        [
                            ArgTraffic(
                                "buf0", "input", False, 4096, replication=replication
                            ),
                            ArgTraffic("buf1", "output", False, 64),
                        ],
                        is_matmul=True,
                    )
                ]
            )

        expression = price(b * m)
        for batch, rows in ((1, 1), (1, 2), (2, 1)):
            solver, _ = self._optimize(
                expression, {"b": (batch, batch), "m": (rows, rows)}, False
            )
            self.assertAlmostEqual(
                solver.ObjectiveValue(), price(batch * rows), delta=1
            )

    def test_conditional_minmax_operands_still_lower(self):
        x, enabled = sympy.symbols("x enabled", integer=True, nonnegative=True)
        conditional = sympy.Piecewise((0.5 * x, sympy.Eq(enabled, 1)), (1.5 * x, True))
        for operation in (sympy.Min, sympy.Max):
            expression = operation(1 + sympy.Min(conditional, 3.25), 7)
            for flag in (0, 1):
                solver, _ = self._optimize(
                    expression, {"x": (4, 4), "enabled": (flag, flag)}, False
                )
                self.assertAlmostEqual(
                    solver.ObjectiveValue(),
                    float(expression.xreplace({x: 4, enabled: flag})),
                    places=6,
                )

    @staticmethod
    def _brute_force_product_bounds(domains):
        best_min = best_max = None
        for combo in itertools.product(*(range(lo, hi + 1) for lo, hi in domains)):
            p = math.prod(combo)
            best_min = p if best_min is None else min(best_min, p)
            best_max = p if best_max is None else max(best_max, p)
        return best_min, best_max

    def _check_multiply(self, domains, names):
        expr = sympy.Mul(*[sympy.Symbol(n, integer=True) for n in names])
        var_domains = dict(zip(names, domains))
        solver_max, _ = self._optimize(expr, var_domains, maximize=True)
        solver_min, _ = self._optimize(expr, var_domains, maximize=False)
        expected_min, expected_max = self._brute_force_product_bounds(domains)
        self.assertEqual(solver_max.ObjectiveValue(), expected_max)
        self.assertEqual(solver_min.ObjectiveValue(), expected_min)

    def test_multiply_three_int_vars_all_positive(self):
        self._check_multiply([(1, 3), (2, 4), (1, 2)], ["x", "y", "z"])

    def test_multiply_three_int_vars_mixed_sign(self):
        # Negative bounds exercise the sign handling in the pairwise interval
        # folding (each step's [lb, ub] must consider all four lb*a/lb*b/ub*a/
        # ub*b candidates, not just the positive-bound corners).
        self._check_multiply([(-3, 2), (-2, 4), (1, 3)], ["x", "y", "z"])

    def test_multiply_four_int_vars_mixed_sign(self):
        self._check_multiply([(-2, 3), (1, 4), (-1, 2), (2, 3)], ["x", "y", "z", "w"])

    def test_multiply_refuses_product_past_bound(self):
        # A product whose interval bound passes _MAX_PRODUCT_BOUND needs more
        # dynamic range than the model carries. Lowering raises instead of
        # rescaling factors, which could round a small one such as d to 0.
        # _minimize_cost_expr turns the ValueError into its fallback policy.
        for domains in (
            {"a": (1, 2**20), "b": (1, 2**20), "d": (1, 32)},
            {"a": (1, 2**30), "d": (1, 32)},
            {"a": (-(2**20), 2**20), "b": (1, 2**20), "d": (1, 32)},
        ):
            with self.subTest(domains=domains):
                expr = sympy.Mul(*[sympy.Symbol(n, integer=True) for n in domains])
                with self.assertRaisesRegex(ValueError, "CP-SAT bound"):
                    self._optimize(expr, domains, maximize=True)

    def test_multiply_at_bound_lowers_exactly(self):
        # The bound itself is inclusive: 2**15 * 2**15 lowers unscaled.
        a, b = sympy.symbols("a b", integer=True)
        solver, _ = self._optimize(
            a * b, {"a": (1, 2**15), "b": (1, 2**15)}, maximize=True
        )
        self.assertEqual(solver.ObjectiveValue(), _MAX_PRODUCT_BOUND)

    def _pinned_split_cost(self, expr, menus, candidate, full_product=False):
        # One buffer whose split symbols take ``menus[name][i]`` under candidate
        # division i, wired the way ``_minimize_cost_expr`` wires a real buffer,
        # with the division pinned. Returns the objective and the model.
        model = cp_model.CpModel()
        n = len(next(iter(menus.values())))
        division = model.new_int_var(0, n - 1, "div")
        model.add(division == candidate)
        buf = types.SimpleNamespace(division=division)
        columns = dict(menus)
        if full_product:
            # The product over ALL of a buffer's splits is its core count.
            columns["_product_" + "_".join(sorted(menus))] = [
                math.prod(splits) for splits in zip(*menus.values())
            ]
        sym_map, buffer_map = {}, {}
        for name, raw in columns.items():
            sym_map[name] = model.new_int_var(min(raw), max(raw), name)
            model.add_element(division, raw, sym_map[name])
            buffer_map[name] = (buf, raw)
        model.minimize(_SympyExprToCpSat(model, sym_map, buffer_map).convert(expr))
        solver = cp_model.CpSolver()
        status = solver.Solve(model)
        self.assertEqual(status, cp_model.OPTIMAL, solver.StatusName(status))
        return solver.ObjectiveValue(), model

    @staticmethod
    def _domain_of(model, name):
        (var,) = [v for v in model.proto.variables if v.name == name]
        return min(var.domain), max(var.domain)

    def test_inverse_scale_is_lcm_of_candidate_splits(self):
        # Each inv_ variable is scaled by the LCM of its own candidates -- 8
        # for a power-of-two menu, 6 for one with a 3 in it -- so its domain
        # needs only log2(LCM) bits and every candidate's value is exact, even
        # though the two factors of the product carry different scales.
        a, b, k = sympy.symbols("split_a split_b split_k", integer=True, positive=True)
        menus = {
            "split_a": [1, 2, 4, 8],
            "split_b": [1, 3, 6, 2],
            "split_k": [2, 1, 1, 4],
        }
        for i in range(4):
            got, model = self._pinned_split_cost(1000 * k / (a * b), menus, i)
            k_i, a_i, b_i = (menus[n][i] for n in ("split_k", "split_a", "split_b"))
            exact = 1000 * k_i / (a_i * b_i)
            self.assertAlmostEqual(got, exact, delta=1e-6 * exact)
        self.assertEqual(self._domain_of(model, "inv_split_a"), (1, 8))
        self.assertEqual(self._domain_of(model, "inv_split_b"), (1, 6))

    def test_inverse_scale_keeps_magnitude_through_full_product(self):
        # Three or more inverses covering every split of a buffer collapse into
        # one inverse of its core count, scaled by the LCM of the core counts;
        # the coefficient must trade the factors' scales for that one.
        a, b, c = sympy.symbols("split_a split_b split_c", integer=True, positive=True)
        menus = {
            "split_a": [1, 2, 4, 1],
            "split_b": [1, 3, 1, 2],
            "split_c": [1, 1, 2, 3],
        }
        for i in range(4):
            got, model = self._pinned_split_cost(
                1000 / (a * b * c), menus, i, full_product=True
            )
            cores = menus["split_a"][i] * menus["split_b"][i] * menus["split_c"][i]
            self.assertAlmostEqual(got, 1000 / cores, delta=1e-6 * 1000 / cores)
        # Core counts [1, 6, 8, 6] -> LCM 24, values 24 // cores.
        name = "inv__product_split_a_split_b_split_c"
        self.assertEqual(self._domain_of(model, name), (3, 24))

    def test_inverse_scale_falls_back_past_cap(self):
        # 7 * 11 * 13 = 1001 fits under the cap and stays exact. 7 * 11 * 17 =
        # 1309 does not, so the fallback covers 7 and 17 and rounds 11, taking
        # 5 * 7 * 17 = 595 over the narrower 7 * 17 = 119 because the wider
        # scale leaves 11 a smaller remainder.
        a = sympy.Symbol("split_a", integer=True, positive=True)
        under_cap_values = [1, 7, 11, 13]
        lcm_scale = 7 * 11 * 13
        _, model = self._pinned_split_cost(1 / a, {"split_a": under_cap_values}, 0)
        self.assertEqual(
            self._domain_of(model, "inv_split_a"), (lcm_scale // 13, lcm_scale)
        )

        over_cap_values = [1, 7, 11, 17]
        fallback_scale = 5 * 7 * 17
        numerator = 1000
        pinned = over_cap_values.index(7)
        got, model = self._pinned_split_cost(
            numerator / a, {"split_a": over_cap_values}, pinned
        )
        self.assertEqual(
            self._domain_of(model, "inv_split_a"),
            (fallback_scale // 17, fallback_scale),
        )
        # 7 divides the fallback scale, so the pinned division is priced exactly.
        self.assertAlmostEqual(got, numerator / 7)

    @staticmethod
    def _lin_max_operand_sizes(model):
        return [
            len(e.vars)
            for c in model.proto.constraints
            if c.has_lin_max()
            for e in c.lin_max.exprs
        ]

    def test_minmax_multi_term_operands_get_their_own_var(self):
        # The cost model's alpha * min(R, W) turnaround term compares two
        # weighted sums of residency literals. Presolve reasons about a lin_max
        # operand through its exact domain -- for such a sum the set of its
        # subset sums, exponential in its distinct coefficients (4 s of
        # PresolveToFixPoint on a Granite 4.0 decode block). Every
        # multi-variable operand must reach lin_max as a single variable, and
        # the optimum must not move.
        lits = sympy.symbols("b0:6", integer=True, nonnegative=True)
        reads = 3 * (1 - lits[0]) + 5 * (1 - lits[1]) + 7 * lits[2] + 2 * lits[3]
        writes = 4 * lits[0] + 6 * (1 - lits[3]) + 11 * lits[4] + 9 * (1 - lits[5])
        for minmax, maximize in ((sympy.Min, True), (sympy.Max, False)):
            expr = minmax(reads, writes)
            model = cp_model.CpModel()
            sym_map = {x.name: model.new_int_var(0, 1, x.name) for x in lits}
            cp_expr = _SympyExprToCpSat(model, dict(sym_map), {}).convert(expr)
            sizes = self._lin_max_operand_sizes(model)
            self.assertTrue(sizes)
            self.assertLessEqual(max(sizes), 1, sizes)
            if maximize:
                model.maximize(cp_expr)
            else:
                model.minimize(cp_expr)
            solver = cp_model.CpSolver()
            self.assertEqual(solver.Solve(model), cp_model.OPTIMAL)
            values = [
                int(expr.xreplace(dict(zip(lits, bits))))
                for bits in itertools.product((0, 1), repeat=len(lits))
            ]
            best = max(values) if maximize else min(values)
            self.assertEqual(solver.ObjectiveValue(), best)

    def test_minmax_single_variable_operands_are_not_wrapped(self):
        # A constant or a single affine variable is already cheap for lin_max;
        # only multi-variable sums get a variable of their own.
        x, y = sympy.symbols("x y", integer=True)
        model = cp_model.CpModel()
        sym_map = {n: model.new_int_var(0, 9, n) for n in ("x", "y")}
        _SympyExprToCpSat(model, dict(sym_map), {}).convert(sympy.Min(x, 2 * y + 1))
        self.assertFalse(
            any(v.name.startswith("minmax_arg_") for v in model.proto.variables)
        )


@unittest.skipUnless(_HAS_ORTOOLS, "cpsat placement unit tests need ortools")
class TestCpSatPlacementOnly(BaseLayoutSolverTests, TestCase):
    """CP-SAT driven through ``plan_layout`` on plain ``LifetimeBoundBuffer``s.

    This is the placement-only contract: the core division is already fixed
    upstream, so the footprint is just ``size`` and the division-dependent parts
    of the model drop out. Unlike the joint path there is no *slicing* gate --
    a buffer needs no consumer edge to reside -- so the base suite's buffers
    need no synthetic sink; the allocator's ``residency_reason`` bars still
    apply on both paths. ``make_buffer`` is inherited from
    :class:`BaseLayoutSolverTests`, so every shared test below runs against
    plain buffers; only ``check_result`` is relaxed, because CP-SAT returns a
    valid packing rather than the gap heuristics' exact addresses.
    """

    solver_class = CpSatLayoutSolver

    def solve(self, buffers, size=LARGE_SIZE, alignment=1):
        if not buffers:
            return []
        if size // alignment < 1:
            # Below one alignment unit the unit-scaled capacity rounds to zero
            # and the solver cannot represent any placement.
            return buffers
        self.last_solver = self.solver_class(buffers, size, alignment)
        result = self.last_solver.plan_layout()
        _assert_legal_layout(self, result, size, alignment)
        return result

    def check_result(self, result, expected_addresses, size, alignment):
        _assert_legal_packing(self, result, expected_addresses, size, alignment)

    def test_consumerless_buffer_still_resides(self):
        # The joint path force-spills a buffer no one reads from LX (the slicing
        # gate needs a consumer to match against). Placement-only has no such
        # gate, so the same buffer resides. This is the behavioural difference
        # between the two entry points.
        solver = self.solver_class([LifetimeBoundBuffer("solo", 40, [0, 1])], 256, 1)
        (buf,) = solver.plan_layout()
        self.assertIsNotNone(buf.address)
        self.assertIsNone(buf.spill_reason)

    def test_spilled_buffer_records_reason(self):
        # A buffer larger than capacity is pinned out up front and carries the
        # capacity cause; the one that fits resides with no reason.
        small = LifetimeBoundBuffer("small", 40, [0, 1])
        huge = LifetimeBoundBuffer("huge", 4000, [0, 1])
        solver = self.solver_class([small, huge], 256, 1)
        result = {b.name: b for b in solver.plan_layout()}
        self.assertIsNone(result["huge"].address)
        self.assertIn("capacity", result["huge"].spill_reason)
        self.assertIsNotNone(result["small"].address)
        self.assertIsNone(result["small"].spill_reason)

    def test_allocator_residency_reason_is_honoured(self):
        # The allocator's hard bars (e.g. the restickify cross-frame barrier)
        # ride on the buffer itself, so the placement-only path force-spills the
        # buffer up front and surfaces the allocator's reason verbatim -- the
        # same treatment the joint path gives it.
        barred = LifetimeBoundBuffer(
            "barred",
            40,
            [0, 1],
            residency_reason="read by restickify (cross-frame barrier)",
        )
        free = LifetimeBoundBuffer("free", 40, [0, 1])
        solver = self.solver_class([barred, free], 256, 1)
        result = {b.name: b for b in solver.plan_layout()}
        self.assertIsNone(result["barred"].address)
        self.assertEqual(
            result["barred"].spill_reason, "read by restickify (cross-frame barrier)"
        )
        self.assertIsNotNone(result["free"].address)

    def test_inplace_child_shares_parent_address(self):
        # In-place reuse is a placement-model feature (the merge relaxation of
        # no-overlap), not a division feature, so it must still fire when there
        # is no division to choose. Capacity fits only one of the two.
        parent = LifetimeBoundBuffer("parent", 100, [0, 1])
        child = LifetimeBoundBuffer("child", 100, [1, 2], in_place_parents=["parent"])
        result = {b.name: b for b in self.solve([parent, child], size=150)}
        self.assertIsNotNone(result["parent"].address)
        self.assertEqual(result["parent"].address, result["child"].address)

    def test_core_division_buffer_without_divisions_is_placement_only(self):
        # ``_wrap`` dispatches on *having candidate divisions*, not on the class:
        # a CoreDivisionBuffer with an empty candidate list has nothing to
        # choose, so plan_layout treats it as placement-only instead of
        # tripping the joint path's enumeration assert.
        (buf,) = self.solve([CoreDivisionBuffer("x", 40, [0, 1])], size=256)
        self.assertIsNotNone(buf.address)


@unittest.skipUnless(_HAS_ORTOOLS, "cpsat placement unit tests need ortools")
class SolveStatsTest(TestCase):
    """``CpSatLayoutSolver.last_solve_stats``: what the solve cost and returned.

    Nothing else in the pipeline records this, and the cost-expression dump
    reports it as the provenance of the plan it describes -- so a reader can
    tell an OPTIMAL plan from one that hit a time limit, and a plan the
    objective chose from one the fallback did.
    """

    @staticmethod
    def _bufs():
        return [
            CoreDivisionBuffer("b0", 128, [0, 2], core_divisions=[CoreDivision()]),
            CoreDivisionBuffer("b1", 128, [1, 3], core_divisions=[CoreDivision()]),
        ]

    def test_nothing_is_recorded_before_a_solve(self):
        """Empty, so a reader distinguishes "not recorded" from "no solve"."""
        self.assertEqual(CpSatLayoutSolver(self._bufs(), 1 << 20).last_solve_stats, {})

    def test_an_objective_solve_is_recorded_as_one(self):
        solver = CpSatLayoutSolver(self._bufs(), 1 << 20)
        solver.plan_layout_and_core_divisions(4000 * (1 - solver.buffers[0].sym_is_lx))
        stats = solver.last_solve_stats
        self.assertEqual(stats["status"], "OPTIMAL")
        self.assertTrue(stats["objective_used"])
        self.assertGreater(stats["variables"], 0)
        self.assertGreater(stats["constraints"], 0)

    def test_the_fallback_passes_record_too(self):
        """``_run`` solves in its own occupancy passes when no objective status
        comes back. Recording only the objective solve would leave those plans
        described by an earlier call's numbers."""
        solver = CpSatLayoutSolver(self._bufs(), 1 << 20)
        solver.plan_layout_and_core_divisions()
        stats = solver.last_solve_stats
        self.assertEqual(stats["status"], "OPTIMAL")
        self.assertFalse(stats["objective_used"], "no objective was minimized")

    def test_an_unlowerable_objective_is_not_reported_as_used(self):
        """The fallback records over the NOT_LINEARIZABLE entry, because it is
        the solve that produced the plan -- but the flag must not claim the
        objective chose it."""
        solver = CpSatLayoutSolver(self._bufs(), 1 << 20)
        unlowerable = sympy.Function("NoSuchNode")(solver.buffers[0].sym_is_lx)
        with config.patch({"_cpsat_warn_on_cost_expr": True}):
            solver.plan_layout_and_core_divisions(unlowerable)
        self.assertFalse(solver.last_solve_stats["objective_used"])


@unittest.skipUnless(_HAS_ORTOOLS, "cpsat placement unit tests need ortools")
class UniquenessCheckTest(TestCase):
    """The tie probe that follows a priced solve: a second plan at the optimum's
    cost is reported with a warning, and the probe never replaces the plan.
    """

    _LOGGER = "torch_spyre._inductor.scratchpad.ilp_solver_ortools"

    def setUp(self):
        # The probe is off by default (SPYRE_ENABLE_UNIQUENESS_CHECK).
        self.enterContext(config.patch({"enable_uniqueness_check": True}))

    @staticmethod
    def _solver(size=1 << 20):
        return CpSatLayoutSolver(
            [
                CoreDivisionBuffer("b0", 128, [0, 2], core_divisions=[CoreDivision()]),
                CoreDivisionBuffer("b1", 128, [1, 3], core_divisions=[CoreDivision()]),
            ],
            size,
        )

    @staticmethod
    def _spill_cost(buffers):
        return sum(4000 * (1 - b.sym_is_lx) for b in buffers)

    def test_an_unpriced_residency_is_reported_as_a_tie(self):
        """Only ``b0`` is priced, so ``b1`` resident or spilled costs the same."""
        solver = self._solver()
        with self.assertLogs(self._LOGGER, level="WARNING") as logs:
            solver.plan_layout_and_core_divisions(self._spill_cost(solver.buffers[:1]))
        self.assertTrue(
            any("cannot prove uniqueness" in line for line in logs.output),
            logs.output,
        )

    def test_a_fully_priced_plan_is_not_reported(self):
        """Every other plan spills a priced buffer, so the runner-up is dearer.

        The probe solves for that runner-up, and a plan extracted from
        it would spill a buffer here despite the probe returning OPTIMAL."""
        solver = self._solver()
        with self.assertNoLogs(self._LOGGER, level="WARNING"):
            plan = solver.plan_layout_and_core_divisions(
                self._spill_cost(solver.buffers)
            )
        self.assertTrue(all(b.address is not None for b in plan))

    def test_a_plan_with_no_alternative_is_not_reported(self):
        """Neither buffer fits, force the probe the report INFEASIBLE."""
        solver = self._solver(size=64)
        with self.assertNoLogs(self._LOGGER, level="WARNING"):
            plan = solver.plan_layout_and_core_divisions(
                self._spill_cost(solver.buffers)
            )
        self.assertTrue(all(b.address is None for b in plan))


@unittest.skipUnless(_HAS_ORTOOLS, "cpsat canonical plan tests need ortools")
class CanonicalPlanTest(TestCase):
    """The stage that follows a proven optimum and picks one plan among the
    equally good ones, so that the same graph always compiles to the same plan
    (#6724).

    A multi-worker solve returns whichever tied plan a worker reaches first.
    The tests stand in for that race by pinning the first solve to a chosen
    tied plan.
    """

    _LOGGER = "torch_spyre._inductor.scratchpad.ilp_solver_ortools"

    @staticmethod
    def _tied_buffers():
        """Two buffers, each free to split either of two dims in two: the same
        core count and the same balance cost, so no stage but the last ranks
        the four plans."""

        def divisions():
            return [CoreDivision(splits={"h": 2}), CoreDivision(splits={"w": 2})]

        return [
            CoreDivisionBuffer(
                name,
                400,
                [0, 1],
                core_divisions=divisions(),
                residency_reason="no consumer reads it from LX",
            )
            for name in ("a", "b")
        ]

    @staticmethod
    def _cost(buffers):
        return sympy.Integer(1000) / buffers[0].sym_cores

    def _plan(self, steer, priced):
        """The divisions chosen when the first solve is steered to ``steer``
        (division index per buffer name)."""
        buffers = self._tied_buffers()
        solver = CpSatLayoutSolver(buffers, size=1 << 20, alignment=1)
        solve = cp_model.CpSolver.Solve
        calls = []

        def steered(cp_solver, model, *args, **kwargs):
            calls.append(model)
            if len(calls) > 1:
                return solve(cp_solver, model, *args, **kwargs)
            for index, var in enumerate(model.proto.variables):
                name = var.name.removeprefix("div_")
                if var.name.startswith("div_") and name in steer:
                    model.add_hint(
                        model.get_int_var_from_proto_index(index), steer[name]
                    )
            # Only for this solve: the stage copies the solver's parameters.
            cp_solver.parameters.fix_variables_to_their_hinted_value = True
            try:
                return solve(cp_solver, model, *args, **kwargs)
            finally:
                cp_solver.parameters.fix_variables_to_their_hinted_value = False

        with mock.patch.object(cp_model.CpSolver, "Solve", steered):
            plan = solver.plan_layout_and_core_divisions(
                self._cost(buffers) if priced else None
            )
        return {b.name: b.chosen_division for b in plan}, solver

    def test_without_the_stage_the_plan_follows_the_first_solve(self):
        """The control: the steering reaches the plan, so the tests below
        would catch a stage that did nothing."""
        with config.patch(cpsat_canonical_plan=False):
            first, _ = self._plan({"a": 0, "b": 0}, priced=True)
            second, _ = self._plan({"a": 1, "b": 1}, priced=True)
        self.assertEqual(first, {"a": 0, "b": 0})
        self.assertEqual(second, {"a": 1, "b": 1})

    def test_tied_plans_resolve_to_one(self):
        for priced in (True, False):
            with self.subTest(priced=priced):
                plans = [
                    self._plan({"a": i, "b": j}, priced)[0]
                    for i in (0, 1)
                    for j in (0, 1)
                ]
                self.assertEqual(plans, [plans[0]] * 4)

    def test_the_stage_is_recorded_beside_the_solve_it_follows(self):
        _, solver = self._plan({"a": 0, "b": 0}, priced=True)
        stats = solver.last_solve_stats
        self.assertEqual(stats["status"], "OPTIMAL")
        self.assertTrue(stats["objective_used"])
        self.assertEqual(stats["canonical"]["status"], "OPTIMAL")
        self.assertLess(stats["canonical"]["tie_slack"], 0.01)

    def test_the_stage_never_gives_up_cost(self):
        """The priced cost is held before anything the stage prefers: the
        dearer division here is the more balanced one."""
        fast = CoreDivision(splits={"h": 4})
        slow = CoreDivision(splits={"h": 1})
        buf = CoreDivisionBuffer(
            "a",
            400,
            [0, 1],
            core_divisions=[slow, fast],
            residency_reason="no consumer reads it from LX",
        )
        (plan,) = CpSatLayoutSolver(
            [buf], size=1 << 20, alignment=1
        ).plan_layout_and_core_divisions(sympy.Integer(1000) / buf.sym_cores)
        self.assertEqual(plan.chosen_division, 1)

    def test_cores_then_balance_rank_before_the_fixed_weights(self):
        """An unpriced choice goes to the most cores, then the most balanced
        split, as in the fallback objective."""
        narrow = CoreDivision(splits={"h": 2})
        lopsided = CoreDivision(splits={"h": 4})
        balanced = CoreDivision(splits={"h": 2, "w": 2})
        buf = CoreDivisionBuffer(
            "a",
            400,
            [0, 1],
            core_divisions=[narrow, lopsided, balanced],
            residency_reason="no consumer reads it from LX",
        )
        priced = CoreDivisionBuffer("b", 128, [0, 1], core_divisions=[CoreDivision()])
        solver = CpSatLayoutSolver([buf, priced], size=1 << 20, alignment=1)
        plan = solver.plan_layout_and_core_divisions(4000 * (1 - priced.sym_is_lx))
        self.assertEqual({b.name: b.chosen_division for b in plan}["a"], 2)

    def _plan_with_second_solve(self, second):
        """Plan the tied buffers with the stage's solve replaced by ``second``
        (given the real solve and its arguments)."""
        buffers = self._tied_buffers()
        solver = CpSatLayoutSolver(buffers, size=1 << 20, alignment=1)
        solve = cp_model.CpSolver.Solve
        calls = []

        def patched(cp_solver, model, *args, **kwargs):
            calls.append(model)
            if len(calls) == 2:
                return second(solve, cp_solver, model)
            return solve(cp_solver, model, *args, **kwargs)

        with mock.patch.object(cp_model.CpSolver, "Solve", patched):
            plan = solver.plan_layout_and_core_divisions(self._cost(buffers))
        self.assertEqual(len(calls), 2)
        return plan, solver

    def test_an_unproven_stage_keeps_an_optimal_plan(self):
        """A stage that runs out of time returns a plan of the same cost and
        says the plan may differ next time."""

        def feasible(solve, cp_solver, model):
            solve(cp_solver, model)
            return cp_model.FEASIBLE

        with self.assertLogs(self._LOGGER, level="INFO") as logs:
            plan, solver = self._plan_with_second_solve(feasible)
        self.assertTrue(any("canonical stage ended" in line for line in logs.output))
        self.assertTrue(all(b.chosen_division in (0, 1) for b in plan))
        self.assertEqual(solver.last_solve_stats["canonical"]["status"], "FEASIBLE")

    def test_a_stage_with_no_plan_keeps_the_first(self):
        def unknown(solve, cp_solver, model):
            solve(cp_solver, model)
            return cp_model.UNKNOWN

        plan, _ = self._plan_with_second_solve(unknown)
        self.assertTrue(all(b.chosen_division in (0, 1) for b in plan))

    def test_the_stage_has_its_own_budget(self):
        """Its budget is the canonical one, never above the solve's."""
        for canonical, solve_limit, expected in ((2.0, 60.0, 2.0), (5.0, 3.0, 3.0)):
            with self.subTest(canonical=canonical, solve_limit=solve_limit):
                buffers = self._tied_buffers()
                solve = cp_model.CpSolver.Solve
                limits = []

                def record(cp_solver, model, *args, **kwargs):
                    limits.append(cp_solver.parameters.max_time_in_seconds)
                    return solve(cp_solver, model, *args, **kwargs)

                with (
                    config.patch(
                        cpsat_canonical_time_limit_seconds=canonical,
                        cpsat_time_limit_seconds=solve_limit,
                    ),
                    mock.patch.object(cp_model.CpSolver, "Solve", record),
                ):
                    solver = CpSatLayoutSolver(buffers, size=1 << 20, alignment=1)
                    solver.plan_layout_and_core_divisions(self._cost(buffers))
                self.assertEqual(limits, [solve_limit, expected])

    def test_a_time_limited_solve_skips_the_stage(self):
        """Only a proven optimum has a set of ties to choose from."""
        buffers = self._tied_buffers()
        solver = CpSatLayoutSolver(buffers, size=1 << 20, alignment=1)
        solve = cp_model.CpSolver.Solve
        calls = []

        def feasible(cp_solver, model, *args, **kwargs):
            calls.append(model)
            solve(cp_solver, model, *args, **kwargs)
            return cp_model.FEASIBLE

        with mock.patch.object(cp_model.CpSolver, "Solve", feasible):
            solver.plan_layout_and_core_divisions(self._cost(buffers))
        self.assertEqual(len(calls), 1)
        self.assertNotIn("canonical", solver.last_solve_stats)


@unittest.skipUnless(_HAS_ORTOOLS, "cpsat canonical plan tests need ortools")
class ObjectiveLockTest(TestCase):
    """``CpSatLayoutSolver._lock_objective``: the constraint that keeps a later
    stage among the plans tied with the optimum it follows."""

    @staticmethod
    def _model():
        model = cp_model.CpModel()
        x = model.new_int_var(0, 5, "x")
        y = model.new_int_var(0, 5, "y")
        model.add(x + y >= 4)
        return model, x, y

    def _lock_then_minimize(self, model, objective):
        solver = cp_model.CpSolver()
        self.assertEqual(solver.Solve(model), cp_model.OPTIMAL)
        slack = CpSatLayoutSolver._lock_objective(model, solver)
        self.assertIsNotNone(slack)
        model.minimize(objective)
        after = cp_model.CpSolver()
        self.assertEqual(after.Solve(model), cp_model.OPTIMAL)
        return after

    def test_an_integer_objective_is_held_exactly(self):
        model, x, y = self._model()
        model.minimize(x + y)
        after = self._lock_then_minimize(model, -x)
        self.assertEqual((after.Value(x), after.Value(y)), (4, 0))

    def test_the_slack_reported_is_what_the_lock_admits(self):
        model, x, y = self._model()
        model.minimize(x + y)
        solver = cp_model.CpSolver()
        solver.Solve(model)
        self.assertEqual(CpSatLayoutSolver._lock_objective(model, solver), 0.0)

        model, x, y = self._model()
        model.minimize(1.5 * x + 1.5 * y)
        solver = cp_model.CpSolver()
        solver.Solve(model)
        slack = CpSatLayoutSolver._lock_objective(model, solver)
        # Halves scale exactly, so only the tie slack is left.
        self.assertAlmostEqual(slack, 1e-3, delta=1e-6)

    def test_a_fixed_variable_costs_the_lock_no_precision(self):
        """A constant term is the same in every plan, so its size must not
        coarsen the copy the lock is written in."""
        model, x, y = self._model()
        fixed = model.new_int_var(10**9, 10**9, "fixed")
        model.minimize(fixed * (1 / 3) + 1.5 * x + 1.5 * y)
        solver = cp_model.CpSolver()
        solver.Solve(model)
        slack = CpSatLayoutSolver._lock_objective(model, solver)
        self.assertAlmostEqual(slack, 1e-3, delta=1e-6)

    def test_an_integer_maximum_is_held(self):
        model, x, y = self._model()
        model.maximize(x + y)
        after = self._lock_then_minimize(model, x)
        self.assertEqual((after.Value(x), after.Value(y)), (5, 5))

    def test_a_float_objective_is_held(self):
        model, x, y = self._model()
        model.minimize(1.5 * x + 1.5 * y)
        after = self._lock_then_minimize(model, -x)
        self.assertEqual((after.Value(x), after.Value(y)), (4, 0))

    def test_a_float_maximum_is_held(self):
        model, x, y = self._model()
        model.maximize(0.25 * x - 0.5 * y)
        after = self._lock_then_minimize(model, -y)
        self.assertEqual((after.Value(x), after.Value(y)), (5, 0))

    def test_a_float_lock_separates_costs_a_nanosecond_apart(self):
        """The slack that admits ties is far below a priced difference, even
        beside a cost of a second."""
        model = cp_model.CpModel()
        pick = model.new_bool_var("pick")
        big = model.new_int_var(1, 1, "big")
        model.minimize(1e9 * big + 1.0 * pick)
        after = self._lock_then_minimize(model, -pick)
        self.assertEqual(after.Value(pick), 0)

    def test_a_float_lock_admits_equal_costs_that_round_apart(self):
        """Thirds do not scale to integers exactly; every plan of equal cost
        must still pass the lock."""
        model = cp_model.CpModel()
        a = model.new_int_var(0, 3, "a")
        b = model.new_int_var(0, 3, "b")
        model.add(a + b == 3)
        model.minimize(a * (1 / 3) + b * (1 / 3))
        after = self._lock_then_minimize(model, -a)
        self.assertEqual(after.Value(a), 3)
        model.minimize(a)
        again = cp_model.CpSolver()
        self.assertEqual(again.Solve(model), cp_model.OPTIMAL)
        self.assertEqual(again.Value(a), 0)

    def test_a_model_with_no_objective_is_left_alone(self):
        model, _, _ = self._model()
        solver = cp_model.CpSolver()
        solver.Solve(model)
        before = len(model.proto.constraints)
        self.assertEqual(CpSatLayoutSolver._lock_objective(model, solver), 0.0)
        self.assertEqual(len(model.proto.constraints), before)

    def test_an_objective_too_large_to_scale_is_refused(self):
        model, x, y = self._model()
        solver = cp_model.CpSolver()
        solver.Solve(model)
        model.minimize(1e308 * x + 1e308 * y)
        before = len(model.proto.constraints)
        self.assertIsNone(CpSatLayoutSolver._lock_objective(model, solver))
        self.assertEqual(len(model.proto.constraints), before)


@unittest.skipUnless(_HAS_ORTOOLS, "cpsat canonical plan tests need ortools")
class CanonicalAddressTest(TestCase):
    """LX addresses follow from the plan, not from where the solver happened
    to put each buffer."""

    @staticmethod
    def _plan_order(unit):
        return (unit.start_time, unit.end_time, min(unit.members))

    @staticmethod
    def _solver_order(unit):
        return (unit.original_offset, unit.start_time)

    @staticmethod
    def _units(offsets):
        spans = {"a": (1, 0, 2), "b": (1, 1, 5), "c": (2, 2, 6)}
        return [
            _PlacementUnit([name], size, start, end, offsets[name])
            for name, (size, start, end) in spans.items()
        ]

    def test_plan_order_ignores_the_solver_offsets(self):
        packings = [
            CpSatLayoutSolver._justify(self._units(offsets), 8, self._plan_order)
            for offsets in (
                {"a": 0, "b": 2, "c": 0},
                {"a": 7, "b": 0, "c": 3},
                {"a": 3, "b": 6, "c": 1},
            )
        ]
        self.assertEqual(packings, [{"a": 0, "b": 1, "c": 2}] * 3)

    def test_plan_order_can_fail_where_the_solver_order_fits(self):
        """First fit by start time strands ``c`` above ``b``; the solver's own
        stacking is the fallback."""
        offsets = {"a": 0, "b": 2, "c": 0}
        self.assertIsNone(
            CpSatLayoutSolver._justify(self._units(offsets), 3, self._plan_order)
        )
        self.assertEqual(
            CpSatLayoutSolver._justify(self._units(offsets), 3, self._solver_order),
            offsets,
        )

    def test_a_tight_scratchpad_still_gets_a_legal_layout(self):
        """The same three buffers through the whole solver, in a scratchpad
        only the solver's stacking fits."""
        buffers = [
            LifetimeBoundBuffer("a", 1, [0, 1]),
            LifetimeBoundBuffer("b", 1, [1, 4]),
            LifetimeBoundBuffer("c", 2, [2, 5]),
        ]
        plan = CpSatLayoutSolver(buffers, 3, alignment=1).plan_layout()
        _assert_legal_layout(self, plan, 3, 1)
        self.assertTrue(all(b.address is not None for b in plan))


class TestCpSatUnallocatedReads(TestCase):
    """Device-free coverage of the CP-SAT objective/residency gate for the
    placement-only path.

    A caller may hand the solver single-fixed-division buffers (the
    placement-only path: each buffer's only ``CoreDivision`` is the division the
    upstream passes already committed, so the solver cannot re-divide -- it only
    places) and record reads by consumers outside the candidate set
    (filtered-out ops, graph outputs) as ``unallocated_reads``. These check that
    such a read is enough to pin a buffer that has no candidate children, that a
    truly-unread buffer is still forced out, that an ordinary parent edge pins,
    and -- when each edge's match is derived from the two ops' fixed divisions
    -- that an edge whose divisions disagree (empty ``cd_parent_matches``) does
    *not* pin the producer. All without a Spyre device.
    """

    def _mk(self, name, uses, parents=(), matches=None, barred=False):
        """A single-fixed-division ``CoreDivisionBuffer``. ``matches`` overrides
        the per-parent match pairs; by default every parent edge is compatible
        (``[(0, 0)]``), matching a producer/consumer whose fixed divisions slice
        the buffer identically.
        """
        if matches is None:
            matches = {p: [(0, 0)] for p in parents}
        return CoreDivisionBuffer(
            name,
            128,
            list(uses),
            first_use_is_read=False,
            core_divisions=[CoreDivision()],
            parents=list(parents),
            cd_parent_matches=matches,
            residency_reason="no consumer reads it from LX" if barred else None,
        )

    def _pinned(self, bufs):
        out = CpSatLayoutSolver(bufs, 1 << 20).plan_layout_and_core_divisions()
        return {b.name for b in out if b.address is not None}

    def test_only_non_candidate_reads_is_pinned(self):
        """A buffer read solely by a non-candidate consumer (no children) is
        pinned on the strength of that read: the allocator counted it in
        ``read_count`` and so did not bar the buffer."""
        self.assertIn("b0", self._pinned([self._mk("b0", [0, 1])]))

    def test_no_reads_is_not_pinned(self):
        """A buffer nothing reads from LX is barred by the allocator and the
        solver honours that, leaving it in HBM."""
        self.assertNotIn("b0", self._pinned([self._mk("b0", [0, 1], barred=True)]))

    def test_candidate_parent_edge_still_pins(self):
        """The ordinary producer->consumer edge still pins the producer."""
        pinned = self._pinned(
            [self._mk("b0", [0, 1]), self._mk("b1", [1, 2], parents=["b0"])]
        )
        self.assertIn("b0", pinned)

    def test_mismatched_fixed_divisions_do_not_pin(self):
        """When the producer and consumer fixed divisions slice the shared buffer
        differently, the caller records an *empty* match for that edge.
        The producer then has no compatible child and no unallocated
        read, so the solver declines to pin it (it falls back to HBM) even though
        the consumer still lists it as a parent."""
        pinned = self._pinned(
            [
                self._mk("b0", [0, 1]),
                self._mk("b1", [1, 2], parents=["b0"], matches={"b0": []}),
            ]
        )
        self.assertNotIn("b0", pinned)


class TestGreedyLayoutSolver(BaseLayoutSolverTests, TestCase):
    solver_class = GreedyLayoutSolver


class TestSimulatedAnnealingLayoutSolver(
    ScoreOrderingTests, BaseLayoutSolverTests, TestCase
):
    solver_class = SimulatedAnnealingLayoutSolver

    def test_largest_buffer_evicted_when_full(self):
        # unlike other solvers, simulated annealing finds the optimal solution
        self.verify_layout(
            [
                LifetimeBoundBuffer("a", 10, [0, 3]),
                LifetimeBoundBuffer("b", 20, [0, 3]),
                LifetimeBoundBuffer("c", 30, [0, 3]),
            ],
            [None, 0, 20],
            size=50,
        )


class TestTopologicalSort(TestCase):
    """Tests for the Kahn's-algorithm sort that orders in-place chains.

    These call the module-level helper directly with arbitrary lifetimes/sizes;
    the in-place invariants enforced elsewhere (parent.end_time ==
    child.start_time + 1, child.size <= parent.size) are not required here,
    since _topological_sort only consumes in_place_parents for edges.
    """

    @staticmethod
    def _names(buffers, f):
        return [b.name for b in _topological_sort(buffers, f)]

    def test_multi_level_chain_orders_parents_before_children(self):
        # A 3-level in-place chain gp -> p -> c. Each level has exactly one
        # ready node at a time, so topology alone fixes the order regardless of
        # the tie-break key or input order.
        gp = LifetimeBoundBuffer("gp", 100, [0, 1])
        p = LifetimeBoundBuffer("p", 100, [2, 3], in_place_parents=["gp"])
        c = LifetimeBoundBuffer("c", 100, [4, 5], in_place_parents=["p"])
        # Pass the inputs out of order to prove the result is driven by the
        # in-place edges, not the input order.
        self.assertEqual(self._names([c, p, gp], lambda b: 0), ["gp", "p", "c"])

    def test_tie_break_key_applied_below_the_root_frontier(self):
        # Regression test for the bug where the `f` tie-break was applied only
        # to the initial (root) frontier; nodes unlocked deeper in the sort
        # fell back to a hardcoded lifetime key.
        #
        # Chain root -> mid -> {a, b}. After root and mid are popped, a and b
        # become ready at the SAME step (third level), so their relative order
        # is decided purely by the tie-break key.
        #
        # f sorts ascending by size, so the smaller buffer `a` must come first.
        # `a` deliberately has the LONGER lifetime, so the old lifetime-keyed
        # tie-break would (incorrectly) emit `b` before `a`.
        root = LifetimeBoundBuffer("root", 100, [0])
        mid = LifetimeBoundBuffer("mid", 100, [1], in_place_parents=["root"])
        a = LifetimeBoundBuffer(
            "a", 1, [2, 101], in_place_parents=["mid"]
        )  # size 1, lifetime 100
        b = LifetimeBoundBuffer(
            "b", 100, [2], in_place_parents=["mid"]
        )  # size 100, lifetime 1

        self.assertEqual(
            self._names([root, mid, a, b], lambda buf: buf.size),
            ["root", "mid", "a", "b"],
        )

        # Reversing the key flips a and b, confirming the key — not lifetime or
        # input order — drives the deep tie-break.
        self.assertEqual(
            self._names([root, mid, a, b], lambda buf: -buf.size),
            ["root", "mid", "b", "a"],
        )


@pytest.mark.skipif(
    not _HAS_ORTOOLS, reason="default cpsat layout_solver needs ortools"
)
class TestPerCoreViewFrameMismatch:
    """Regression coverage for #3084's per-core view frame-consistency fix
    in pass_utils.py (writer/reader of the same buffer compared in
    inconsistent logical-vs-tiled frames). Exercises current behavior."""

    def setup_method(self):
        torch.manual_seed(0xAFFE)

    def test_matmul_k_split_output_feeds_second_op_multicore(self):
        m, k, n = 64, 128, 64

        def matmul_then_scale(a, b, scale):
            mm = torch.matmul(a, b)
            return mm * scale + mm

        a = cached_randn((m, k))
        b = cached_randn((k, n), differentiation=1)
        scale = cached_randn((1,), differentiation=2)

        with config.patch(
            {"lx_planning": True, "allow_all_ops_in_lx_planning": True, "sencores": 8}
        ):
            compare_with_cpu(matmul_then_scale, a, b, scale)

    def test_batched_matmul_k_split_feeds_reduction(self):
        b, m, k, n = 2, 32, 64, 32

        def bmm_then_reduce(x, y):
            mm = torch.matmul(x, y)
            return mm.sum(dim=-1) + mm.sum(dim=-2).sum(dim=-1, keepdim=True)

        x = cached_randn((b, m, k))
        y = cached_randn((b, k, n), differentiation=1)

        with config.patch(
            {"lx_planning": True, "allow_all_ops_in_lx_planning": True, "sencores": 8}
        ):
            compare_with_cpu(bmm_then_reduce, x, y)


@pytest.mark.skipif(
    not _HAS_ORTOOLS, reason="default cpsat layout_solver needs ortools"
)
class TestPerCoreViewFrameMismatchExtended:
    """Extends TestPerCoreViewFrameMismatch with a wider sencores sweep,
    including sencores=1 to cover _per_core_view_on_buf's single-core
    path."""

    def setup_method(self):
        torch.manual_seed(0xAFFE)

    @pytest.mark.parametrize(
        "m,k,n,sencores",
        [
            (64, 128, 64, 1),
            (64, 128, 64, 4),
            (64, 128, 64, 8),
            (128, 256, 128, 8),
            (32, 64, 32, 4),
            (128, 128, 128, 16),
        ],
    )
    def test_matmul_k_split_feeds_pointwise_consumer(self, m, k, n, sencores):
        def matmul_then_scale(a, b, scale):
            mm = torch.matmul(a, b)
            return mm * scale + mm

        a = cached_randn((m, k))
        b = cached_randn((k, n), differentiation=1)
        scale = cached_randn((1,), differentiation=2)

        with config.patch(
            {
                "lx_planning": True,
                "allow_all_ops_in_lx_planning": True,
                "sencores": sencores,
            }
        ):
            compare_with_cpu(matmul_then_scale, a, b, scale)

    @pytest.mark.parametrize(
        "b,m,k,n,sencores",
        [
            (2, 32, 64, 32, 1),
            (2, 32, 64, 32, 4),
            (2, 32, 64, 32, 8),
            (4, 16, 32, 16, 4),
        ],
    )
    def test_batched_matmul_k_split_feeds_reduction(self, b, m, k, n, sencores):
        def bmm_then_reduce(x, y):
            mm = torch.matmul(x, y)
            return mm.sum(dim=-1) + mm.sum(dim=-2).sum(dim=-1, keepdim=True)

        x = cached_randn((b, m, k))
        y = cached_randn((b, k, n), differentiation=1)

        with config.patch(
            {
                "lx_planning": True,
                "allow_all_ops_in_lx_planning": True,
                "sencores": sencores,
            }
        ):
            compare_with_cpu(bmm_then_reduce, x, y)

    @pytest.mark.parametrize(
        "m,k,n,sencores",
        [(64, 64, 64, 1), (64, 64, 64, 4), (64, 64, 64, 8)],
    )
    def test_matmul_output_feeds_second_matmul(self, m, k, n, sencores):
        a = cached_randn((m, k))
        b = cached_randn((k, n), differentiation=1)
        c = cached_randn((n, m), differentiation=2)

        def chained_matmul(x, y, z):
            mid = torch.matmul(x, y)
            return torch.matmul(mid, z) + mid.sum()

        with config.patch(
            {
                "lx_planning": True,
                "allow_all_ops_in_lx_planning": True,
                "sencores": sencores,
            }
        ):
            compare_with_cpu(chained_matmul, a, b, c)


@unittest.skipUnless(_HAS_ORTOOLS, "cpsat inv-scale tests need ortools")
class TestInvScale(TestCase):
    """``_SympyExprToCpSat._inv_scale`` picks the fixed-point scale of an
    ``inv_<split>`` variable. Its only consumer, ``_print_Symbol``, derives the
    variable's domain from ``[scale // v for v in raw]`` and constrains it with
    a truncating ``add_division_equality``, so a scale that is too small for the
    candidate values does not fail — it silently flattens the reciprocal term in
    the objective. These tests pin what the choice guarantees: every power-of-two
    division stays exact, no reciprocal collapses onto 0, whatever the scale
    does not divide it still rounds to within a few percent, and among scales
    that tie on both counts the narrowest wins, since these feed products
    bounded by ``_MAX_PRODUCT_BOUND``."""

    # Candidate divisions come from each axis's divisors (capped at the core
    # count), so a buffer's values are divisor-closed sets and their products,
    # with one entry per enumerated division — hence the repeats.
    EXACT = {
        "powers of two": [1, 2, 4, 8, 16, 32],
        "divisors of 24": [1, 2, 3, 4, 6, 8, 12, 24],
        "repeated": [1, 2, 2, 4, 4, 4, 8],
    }
    FALLBACK = {
        "divisors of 32, 9 and 7": [1, 2, 4, 8, 16, 32, 3, 9, 7],
        "their 3D grid": [
            a * b * c
            for a in (1, 2, 4, 8, 16, 32)
            for b in (1, 3, 9)
            for c in (1, 7)
            if a * b * c <= 32
        ],
        "every factor to 32": list(range(1, 33)),
        "coprime tail": [8, 3, 5, 7, 11, 13],
        # Nothing to anchor on: no power of two past 1, and no two of these
        # fit under the cap together with the third.
        "odd primes": [1, 3, 19, 29],
    }

    # The cap bounds this: a value v rounds to (scale % v) / scale, and v is at
    # most the core count, so a scale near _CORE_INV_SCALE cannot be far off.
    MAX_ERROR = Fraction(1, 25)

    @staticmethod
    def _scale(raw):
        conv = _SympyExprToCpSat(cp_model.CpModel(), {}, {"s": (None, list(raw))})
        return conv._inv_scale("s")

    @staticmethod
    def _max_error(raw, scale):
        """Worst relative error of the fixed-point reciprocal ``scale // v``."""
        return max(Fraction(scale % v, scale) for v in set(raw))

    def test_no_values_falls_back_to_the_constant(self):
        conv = _SympyExprToCpSat(cp_model.CpModel(), {}, {"empty": (None, ())})
        self.assertEqual(conv._inv_scale("empty"), _CORE_INV_SCALE)
        self.assertEqual(conv._inv_scale("absent"), _CORE_INV_SCALE)
        self.assertEqual(self._scale([1, 0, 4]), _CORE_INV_SCALE)

    def test_exact_lcm_when_it_fits(self):
        for label, raw in self.EXACT.items():
            with self.subTest(label):
                scale = self._scale(raw)
                self.assertEqual(scale, math.lcm(*raw))
                self.assertFalse([v for v in raw if scale % v])

    def test_fallback_keeps_every_reciprocal_nonzero(self):
        # min(values) == 0 would let the solver treat a division as free.
        for label, raw in self.FALLBACK.items():
            with self.subTest(label):
                scale = self._scale(raw)
                self.assertGreater(math.lcm(*raw), _CORE_INV_SCALE)
                self.assertLessEqual(scale, _CORE_INV_SCALE)
                self.assertGreaterEqual(min(scale // v for v in raw), 1)

    def test_powers_of_two_stay_exact(self):
        # Anchoring on the largest power of two present keeps every smaller one
        # exact too, on both paths.
        for label, raw in {**self.EXACT, **self.FALLBACK}.items():
            with self.subTest(label):
                scale = self._scale(raw)
                pow2 = [v for v in set(raw) if not v & (v - 1)]
                self.assertFalse([v for v in pow2 if scale % v])

    def test_fallback_rounds_what_it_cannot_divide(self):
        for label, raw in self.FALLBACK.items():
            with self.subTest(label):
                self.assertLessEqual(
                    self._max_error(raw, self._scale(raw)), self.MAX_ERROR
                )

    def test_fallback_covers_candidates_before_it_rounds_well(self):
        # 840 = 8 * 3 * 5 * 7 divides all but 11 and 13. 1008 rounds every
        # value to within 1/144 -- a better worst case than 840's 1/105 -- but
        # divides only 8 and 7, so the count decides first and 840 wins.
        raw = self.FALLBACK["coprime tail"]
        scale = self._scale(raw)
        self.assertEqual(scale, 840)
        self.assertEqual([v for v in raw if scale % v], [11, 13])
        self.assertLess(self._max_error(raw, 1008), self._max_error(raw, scale))

    def test_fallback_takes_the_narrowest_of_the_equally_good(self):
        # 288 = 32 * 9 divides every candidate but 7, which no multiple of 32
        # under the cap reaches. 864 divides the same values and rounds 7 to
        # the same 1/288, so both keys tie and the narrower scale wins: these
        # multiply into products capped at _MAX_PRODUCT_BOUND.
        raw = self.FALLBACK["divisors of 32, 9 and 7"]
        scale = self._scale(raw)
        self.assertEqual(scale, 288)
        self.assertEqual([v for v in raw if scale % v], [7])
        self.assertEqual([v for v in raw if 864 % v], [7])
        self.assertEqual(self._max_error(raw, 864), self._max_error(raw, 288))

    def test_tile_counts_past_the_core_count_keep_every_reciprocal(self):
        # A tile count is any divisor of its axis, so it can pass the core
        # count a _CORE_INV_SCALE-sized cap was sized for. 2048 used to trip
        # the power-of-two assert; 1536 alone used to floor 1024 // v to 0.
        for label, raw in {
            "exact power of two": [1, 2048],
            "power of two with a coprime": [1, 2048, 3, 7],
            "no power of two past 1": [1, 1536],
        }.items():
            with self.subTest(label):
                scale = self._scale(raw)
                self.assertGreaterEqual(min(scale // v for v in raw), 1)
                self.assertFalse([v for v in raw if not v & (v - 1) and scale % v])
                self.assertLessEqual(self._max_error(raw, scale), self.MAX_ERROR)


class TestObjectiveCostParams(TestCase):
    """Every solver's objective drops the tile-height derates."""

    def test_the_objective_neutralizes_the_derates(self):
        from torch_spyre._inductor.cost_model import CostParams, coarse_underfill_eff
        from torch_spyre._inductor.scratchpad.allocator import _COST_PARAMS

        # A symbolic tile height leaves no fractional power behind.
        is_lx, split = sympy.symbols("is_lx_buf0 split_buf0_d0", positive=True)
        rpc = (256 * (1 - is_lx) + 1024 * is_lx) / split
        eff = sympy.sympify(coarse_underfill_eff(rpc, 512, _COST_PARAMS))
        self.assertFalse(eff.free_symbols)
        self.assertEqual(float(eff), 1.0)
        self.assertLess(coarse_underfill_eff(2.0, 512, CostParams()), 1)


def _core_ladder(name, start):
    """A buffer no residency can help, offered 1 to 32 cores on one axis."""
    return CoreDivisionBuffer(
        name,
        64,
        [start, start + 1],
        core_divisions=[CoreDivision()]
        + [CoreDivision(splits={1: cores}) for cores in (2, 4, 8, 16, 32)],
        residency_reason="no consumer reads it from LX",
    )


def _cores_used(planned, prefix=""):
    return [
        b.core_divisions[b.chosen_division].cores_used
        for b in planned
        if b.name.startswith(prefix)
    ]


@unittest.skipUnless(_HAS_ORTOOLS, "needs ortools")
@mock.patch.object(config, "sencores", 32)
class TestIdleCoreTiebreak(TestCase):
    """Plans the cost model prices equally go to the one with more cores, in
    both co-optimizing engines (issues #6330 and #6753)."""

    SOLVERS = (CpSatLayoutSolver, SaCoOptimizingSolver)

    @staticmethod
    def _plan(solver_class, buffers, priced):
        cost_expr = priced + CoOptimizingAllocator._idle_core_tiebreak(buffers)
        return solver_class(
            buffers, size=LARGE_SIZE, alignment=1
        ).plan_layout_and_core_divisions(cost_expr)

    def test_equally_priced_divisions_go_to_the_most_cores(self):
        """A price that ignores the core count left the choice to chance."""
        for solver_class in self.SOLVERS:
            with self.subTest(solver=solver_class.__name__):
                buffer = _core_ladder("tied", 0)
                planned = self._plan(
                    solver_class, [buffer], 5000 * (1 - buffer.sym_is_lx)
                )
                self.assertEqual(_cores_used(planned), [32])

    def test_a_priced_difference_outweighs_the_tiebreak(self):
        """The term only orders ties: 5 ns in favour of one core still wins."""
        for solver_class in self.SOLVERS:
            with self.subTest(solver=solver_class.__name__):
                buffer = _core_ladder("priced", 0)
                planned = self._plan(solver_class, [buffer], 5 * buffer.sym_cores)
                self.assertEqual(_cores_used(planned), [1])

    def test_ties_are_broken_beside_terms_orders_of_magnitude_larger(self):
        """Six ops priced in tens of microseconds per core beside five the
        price ignores: the first set the scale of the search, the tie-break of
        the rest is under a nanosecond."""
        for solver_class in self.SOLVERS:
            with self.subTest(solver=solver_class.__name__):
                priced = [_core_ladder(f"priced{i}", i) for i in range(6)]
                tied = [_core_ladder(f"tied{i}", i + 6) for i in range(5)]
                planned = self._plan(
                    solver_class,
                    [*priced, *tied],
                    sum(50_000 * b.sym_cores for b in priced),
                )
                self.assertEqual(_cores_used(planned, "priced"), [1] * 6)
                self.assertEqual(_cores_used(planned, "tied"), [32] * 5)


def _uneven_menu(name, counts=(1, 2, 3), extent=10):
    """A buffer offered tilings of ``counts`` on an output range of ``extent``
    whose device extent is the same. By default 3 is uneven, so its tiles of 4
    run the op over 12, 2 past the device extent (#741 stage 2)."""
    buffer = CoreDivisionBuffer(
        name,
        64,
        [0, 1],
        core_divisions=[
            CoreDivision(
                tiling=TileSpec((TileAxis(host_dim=0, count=count),))
                if count > 1
                else TileSpec()
            )
            for count in counts
        ],
        residency_reason="no consumer reads it from LX",
    )
    buffer.padded_extents = {0: (extent, extent)}
    return buffer


def _chosen_count(buffer):
    tiling = buffer.core_divisions[buffer.chosen_division].tiling
    return tiling.count_for((0, False))


@unittest.skipUnless(_HAS_ORTOOLS, "needs ortools")
class TestPaddingSymbol(TestCase):
    """CP-SAT binds a buffer's padding symbol to how far the chosen tiling runs
    the op past the device extent, so a price on padding steers the choice. (The
    SA co-optimizer takes tilings from a division space, never from a menu; its
    binding is tested in ``test_sa_cooptimizer.py``.)"""

    def _plan(self, buffers, cost_expr):
        return CpSatLayoutSolver(
            buffers, size=LARGE_SIZE, alignment=1
        ).plan_layout_and_core_divisions(cost_expr)

    def test_padding_is_bound_per_division(self):
        """More tiles earn 100 each; the padding costs ``weight`` a unit. Count
        3 wins under a weight below 50 and loses to 2 above it, which holds
        only if the solve binds its padding to 2 (and 2's to 0)."""
        buffer = _uneven_menu("u")
        (padding,) = buffer.sym_paddings.values()
        self.assertEqual(padding.name, "padding_u_o0")
        self.assertEqual(
            [buffer.padding(0, cd.tiling) for cd in buffer.core_divisions], [0, 0, 2]
        )
        for weight, expected in ((45, 3), (55, 2)):
            with self.subTest(weight=weight):
                buffer = _uneven_menu("u")
                (padding,) = buffer.sym_paddings.values()
                (count,) = buffer.sym_tile_counts.values()
                (chosen,) = self._plan([buffer], weight * padding - 100 * count)
                self.assertEqual(_chosen_count(chosen), expected)

    def test_a_one_entry_menu_binds_its_padding_as_a_constant(self):
        """A buffer with one division binds its padding as a constant (2 for 3
        tiles over 10). A second buffer's count is priced by it: ``count * (60 *
        padding - 100)`` keeps 1 tile only if the padding is above 5/3, and
        ``count * (100 - 40 * padding)`` only if it is below 5/2."""
        for name, price in (
            ("above", lambda p: 60 * p - 100),
            ("below", lambda p: 100 - 40 * p),
        ):
            with self.subTest(name):
                fixed = _uneven_menu("fixed", counts=(3,))
                free = _uneven_menu("free", counts=(1, 2))
                (padding,) = fixed.sym_paddings.values()
                (count,) = free.sym_tile_counts.values()
                planned = self._plan([fixed, free], count * price(padding))
                chosen = {b.name: _chosen_count(b) for b in planned}
                self.assertEqual(chosen, {"fixed": 3, "free": 1})

    def test_a_price_on_padding_steers_away_from_an_uneven_count(self):
        """More tiles pay 1000 / count, so 3 beats 2 by 167 without the
        padding term, and loses to it by 33 with it."""
        for priced, expected in ((False, 3), (True, 2)):
            with self.subTest(priced=priced):
                buffer = _uneven_menu("u")
                (padding,) = buffer.sym_paddings.values()
                (count,) = buffer.sym_tile_counts.values()
                work = 1000 + 100 * padding if priced else 1000
                (chosen,) = self._plan([buffer], work + 1000 / count)
                self.assertEqual(_chosen_count(chosen), expected)

    def test_the_padding_of_a_long_dim_stays_within_the_cpsat_bound(self):
        """The cost model scales an output's traffic by ``1 + padding /
        extent``, and an LX output's traffic divides by the tile count, so the
        printer multiplies the padding by the count's inverse. Over a range of
        600000 the padded extent itself would pass CP-SAT's 2**30 product bound,
        and the solve would drop its objective; the padding, below the count,
        does not."""
        from torch_spyre._inductor.cost_model import (
            ArgTraffic,
            CostParams,
            OpFeatures,
            predict_ops,
        )

        extent, cols = 600_000, 64
        buffer = CoreDivisionBuffer(
            "long",
            extent * cols * 2,
            [0, 1],
            core_divisions=[
                CoreDivision(
                    splits={0: split},
                    tiling=TileSpec((TileAxis(host_dim=0, count=count),))
                    if count > 1
                    else TileSpec(),
                )
                for split in (1, 2, 4, 8, 16, 32)
                for count in (1, 3, 7, 13, 31, 61)
            ],
            residency_reason="no consumer reads it from LX",
        )
        buffer.padded_extents = {0: (extent, extent)}
        (padding,) = buffer.sym_paddings.values()
        (count,) = buffer.sym_tile_counts.values()
        (split,) = buffer.sym_core_divs.values()
        lx = buffer.sym_is_lx
        out_pad = 1 + padding / extent
        elems = extent * cols
        op = OpFeatures(
            name="mul_long",
            is_reduction=False,
            out_elems=elems,
            out_pad=out_pad,
            cores=split,
            dtype_bytes=2,
            compute_op="mul:int32",
            args=[
                ArgTraffic(
                    "long",
                    "output",
                    lx,
                    (elems * (1 - lx) + elems / count * lx) * out_pad,
                ),
                ArgTraffic("in0", "input", False, elems),
            ],
            tiles_output_dim=sympy.Gt(count, 1),
            loop_trip=count,
        )
        solver = CpSatLayoutSolver([buffer], size=1 << 30, alignment=1)
        with config.patch({"_cpsat_warn_on_cost_expr": False}):
            solver.plan_layout_and_core_divisions(predict_ops([op], CostParams()))
        self.assertTrue(solver.last_solve_stats["objective_used"])
        self.assertEqual(solver.last_solve_stats["status"], "OPTIMAL")


if __name__ == "__main__":
    import unittest

    unittest.main()
