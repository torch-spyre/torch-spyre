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

"""Validation for the end-to-end SA co-optimization engine.

The two gates the engine must pass:

* **determinism** -- two runs on identical input give bit-for-bit identical
  ``chosen_division`` + ``address``; and
* **>= baseline on the shared scorer** -- the returned state never scores worse
  than the seed (index-0 divisions + FirstFit ``pi``), the seed-from-baseline +
  keep-best guarantee.

Plus the engine's output contract: every buffer gets a ``chosen_division`` and an
``address`` (``None`` == spilled), with a ``spill_reason`` on the
misses. Runs over the real-shaped captured graphs at several capacities, so
residency pressure (spills / eligibility toggles) is actually exercised.
"""

import contextlib
import copy
import errno
import json
import math
import ctypes
import multiprocessing
import os
import pickle
import random as rnd
import signal
import subprocess
import sys
import unittest
import warnings
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock
from unittest import TestCase

import sympy

from torch_spyre._inductor import config as ts_config
from torch_spyre._inductor import logging_utils
from torch_spyre._inductor.scratchpad import allocator as allocator_module
from torch_spyre._inductor.optimizer import sa_family as sa_module
from torch_spyre._inductor.scratchpad import utils
from torch_spyre._inductor.optimizer.sa_family import (
    _MAX_STEPS,
    DivisionConfig,
    SaCoOptimizingSolver,
    _canonical_key,
    _GeneratedDivisions,
    _MenuDivisions,
    _TableRelation,
    _ViewRelation,
    _one_axis_apart,
    _step_budget,
    _table_relation,
)
from torch_spyre._C import NativePermutationLayoutSolver
from torch_spyre._inductor.wsr.enumerate_tilings import TilingSpace

from cooptimization_capture_loader import load_captures
from torch_spyre._inductor.scratchpad.plan_solver import (
    BufferType,
    CoreDivisionAndTiling,
    CoreDivisionBuffer,
    RelayoutCharge,
    cost_expr_record,
)
from torch_spyre._inductor.cost_model import CostParams
from torch_spyre._inductor.optimizer.cost import idle_core_tiebreak
from torch_spyre._inductor.optimizer.tiling import TileAxis, TileSpec
from torch_spyre._inductor.optimizer.family_buffers import write_decisions
from synthetic_cooptimization_graphs import synthetic_graphs
from utils_inductor import (
    ir_computed_buffer,
    ir_input_loader,
    mock_op_split_space,
    patch_row_major_out_coords,
)


def _seed_footprint(buffers):
    """Total per-core footprint of the seed (index-0) divisions -- the scale used
    to pick exercise capacities."""
    return sum(
        math.ceil(b.size / b.core_divisions[0].output_partition) for b in buffers
    )


def _capacities(buffers):
    """A spread of scratchpad capacities: unbounded, roomy, and two tight ones
    that force spills / eligibility pressure."""
    tot = _seed_footprint(buffers)
    return [1 << 30, tot, max(1, tot // 2), max(1, tot // 4)]


def _all_cases():
    """The captured real corpus (softmax/mlp/swiglu/sdpa)."""
    for case, graphs in load_captures().items():
        for gi, g in enumerate(graphs):
            yield case, gi, g.buffers


def _synthetic_cases():
    """Hand-built structural fixtures (long/short chains, wide join, multi-region,
    K-split, pins, big-n). They carry no ground-truth ``solved`` reference, so they
    exercise only the *shape-invariant* guarantees below. See
    ``synthetic_cooptimization_graphs``."""
    for case, graphs in synthetic_graphs().items():
        for gi, g in enumerate(graphs):
            yield case, gi, g.buffers


# Large (25-100 buffer) real captures, kept OUT of CI: they are slow (~2s/solve at
# n~79). Opt in with ``SA_COOPT_LARGE_CAPTURES=1``.
_LARGE_CAPTURES_ENV = "SA_COOPT_LARGE_CAPTURES"
_LARGE_CAPTURES_PATH = os.path.join(
    os.path.dirname(__file__), "cooptimization_captures_large.json"
)


def _large_captures_enabled() -> bool:
    return os.environ.get(_LARGE_CAPTURES_ENV) == "1"


def _large_cases():
    """The env-gated large graphs (empty unless opted in)."""
    if not _large_captures_enabled():
        return
    for case, graphs in load_captures(_LARGE_CAPTURES_PATH).items():
        for gi, g in enumerate(graphs):
            yield case, gi, g.buffers


def _all_cases_incl_synthetic():
    """Real captures + synthetic fixtures (+ the large graphs when opted in): the
    fan-out for shape-invariant tests (output contract, >= baseline, determinism,
    region flood) that must hold for *any* valid graph."""
    yield from _all_cases()
    yield from _synthetic_cases()
    yield from _large_cases()


def _primed(buffers, capacity):
    """A solver primed to the seed state (seed configs, FirstFit ``pi``): the
    prefix of ``plan_layout_and_core_divisions`` up to the first restart's
    anneal, through the solver's own ``_prepare`` and ``_begin_restart`` so it
    cannot drift from them, so a unit test can drive the move / snapshot
    machinery -- or read the seed score -- directly.
    """
    solver = SaCoOptimizingSolver(buffers, capacity, 128)
    solver._load(solver.encode(None))
    solver._prepare()
    solver._begin_restart(0)
    return solver


def _write_back(solver):
    """Commit the state a primed solver holds to its buffers, as a solve does."""
    write_decisions(solver._solution(), solver._bufs)


def _baseline_score(buffers, capacity):
    """The seed state's score -- the value ``best_score`` must never exceed."""
    return _primed(copy.deepcopy(buffers), capacity)._score()


def _geometry_violations(buffers, capacity, alignment):
    """Every way a solved layout can be geometrically wrong, as a list of
    human-readable strings (empty == the layout is realizable).

    Derived from the returned buffers alone -- lifetimes off ``uses`` and
    ``lifetime``, per-core footprints off ``size`` and the chosen
    division's ``output_partition`` -- so it shares no code with the packer
    whose output it judges. That is the point:
    ``test_probe_walk_leaves_the_packer_consistent`` compares the incremental
    packer against a from-scratch rebuild, which catches bookkeeping drift but
    puts the same geometry rules on both sides, so a systematic placement bug
    would sit in both and go unseen.

    The properties, on the resident (addressed) buffers:

    * each address is a multiple of ``alignment`` (one Spyre stick);
    * each buffer fits entirely below ``capacity``;
    * two buffers alive at a common tick never share a byte -- with the one
      legitimate exception of an in-place pair, where the child takes over the
      parent's storage at the handoff tick and so must sit at *exactly* the
      parent's address.
    """
    resident = [b for b in buffers if b.address is not None]
    bad = []
    footprint = {}
    for b in resident:
        part = b.core_divisions[b.chosen_division].output_partition
        footprint[b.name] = max(0, -(-b.size // part))
        if b.address % alignment:
            bad.append(f"{b.name}: address {b.address} is not {alignment}-aligned")
        if b.address + footprint[b.name] > capacity:
            bad.append(
                f"{b.name}: [{b.address}, {b.address + footprint[b.name]}) crosses "
                f"the capacity {capacity}"
            )
    # A buffer with no uses is alive at no tick, so it can overlap nothing; the
    # alignment and capacity checks above still covered it.
    live = [b for b in resident if b.uses]

    def start(b):
        return min(b.uses[0], b.lifetime[0] if b.lifetime else b.uses[0])

    def end(b):
        return max(b.uses[-1] + 1, b.lifetime[1] if b.lifetime else 0)

    for i, bi in enumerate(live):
        for bj in live[i + 1 :]:
            # Lifetimes are the half-open [start, end), re-derived here rather
            # than taken from the buffer's own properties; both widen to a
            # counted loop's bounds when the buffer carries a lifetime.
            if not (start(bi) < end(bj) and start(bj) < end(bi)):
                continue
            lo_i, hi_i = bi.address, bi.address + footprint[bi.name]
            lo_j, hi_j = bj.address, bj.address + footprint[bj.name]
            if hi_i <= lo_j or hi_j <= lo_i:
                continue
            in_place = bj.name in bi.in_place_parents or bi.name in bj.in_place_parents
            if in_place and lo_i == lo_j:
                continue
            bad.append(
                f"{bi.name} [{lo_i}, {hi_i}) and {bj.name} [{lo_j}, {hi_j}) are "
                f"alive together and share bytes"
            )
    return bad


class OutputContractTest(TestCase):
    def test_every_buffer_gets_division_and_address(self):
        for case, gi, buffers in _all_cases_incl_synthetic():
            for cap in _capacities(buffers):
                bufs = copy.deepcopy(buffers)
                solver = SaCoOptimizingSolver(bufs, cap, 128)
                out = solver.plan_layout_and_core_divisions()
                tag = f"{case}[{gi}] cap={cap}"
                self.assertEqual(len(out), len(bufs), tag)
                for b in out:
                    self.assertIsNotNone(b.chosen_division, f"{tag} {b.name}")
                    self.assertTrue(0 <= b.chosen_division < len(b.core_divisions), tag)
                    # A spilled buffer (no address) must carry a spill reason;
                    # a resident one must not.
                    if b.address is None:
                        self.assertIsNotNone(b.spill_reason, f"{tag} {b.name}")
                    else:
                        self.assertIsNone(b.spill_reason, tag)

    def test_empty_graph(self):
        solver = SaCoOptimizingSolver([], 1024, 128)
        self.assertEqual(solver.plan_layout_and_core_divisions(), [])


class GeometricValidityTest(TestCase):
    """The returned layout is physically realizable: stick-aligned, inside the
    capacity, and free of overlap between buffers that are alive together.

    The output contract above says every buffer got *an* address; this says the
    addresses describe a placement the hardware could actually take. See
    :func:`_geometry_violations` for why this cannot be delegated to a rebuild-
    and-compare check.
    """

    @staticmethod
    def _placed(name, size, uses, address, in_place_parents=()):
        """A buffer already carrying a solved division and address, for the
        checks that hand the validator a layout instead of solving one."""
        buf = CoreDivisionBuffer(
            name=name,
            size=size,
            uses=list(uses),
            first_use_is_read=False,
            in_place_parents=list(in_place_parents),
            # The trivial division, so the per-core footprint is ``size``.
            core_divisions=[CoreDivisionAndTiling()],
            boundary=BufferType.Intermediate,
        )
        buf.chosen_division = 0
        buf.address = address
        return buf

    def test_returned_layout_is_geometrically_valid(self):
        co_live = 0
        for case, gi, buffers in _all_cases_incl_synthetic():
            for cap in _capacities(buffers):
                bufs = copy.deepcopy(buffers)
                solver = SaCoOptimizingSolver(bufs, cap, 128)
                out = solver.plan_layout_and_core_divisions()
                self.assertEqual(
                    _geometry_violations(out, cap, 128), [], f"{case}[{gi}] cap={cap}"
                )
                resident = [b for b in out if b.address is not None]
                co_live += sum(
                    1
                    for i, a in enumerate(resident)
                    for b in resident[i + 1 :]
                    if a.overlaps_in_time(b)
                )
        # Non-overlap is vacuous on a corpus that never holds two buffers at
        # once, so pin that the fan-out really did exercise it.
        self.assertGreater(co_live, 0, "no two resident buffers were ever co-live")

    def test_validator_names_each_way_a_layout_can_be_wrong(self):
        """A validator nothing can fail proves nothing: break one property at a
        time on a hand-placed layout and confirm each is caught on its own."""
        cap = 1024
        a = self._placed("a", 256, (0, 4), 0)
        b = self._placed("b", 256, (1, 5), 256)
        self.assertEqual(_geometry_violations([a, b], cap, 128), [])

        b.address = 128  # aligned and in capacity, but overlaps a's [0, 256)
        self.assertEqual(len(_geometry_violations([a, b], cap, 128)), 1)

        b.address = 300  # clear of a, but not a multiple of 128
        self.assertEqual(len(_geometry_violations([a, b], cap, 128)), 1)

        b.address = 896  # aligned and clear of a, but [896, 1152) exceeds 1024
        self.assertEqual(len(_geometry_violations([a, b], cap, 128)), 1)

    def test_extended_lifetime_end_keeps_buffers_apart(self):
        """A buffer a counted loop keeps alive past its last use (the loop body
        re-runs) must not donate its bytes to one that starts after that use."""
        a = self._placed("a", 512, (0, 1), None)
        a.lifetime = (0, 4)
        b = self._placed("b", 512, (2, 3), None)
        out = SaCoOptimizingSolver([a, b], 1024, 128).plan_layout_and_core_divisions()
        self.assertTrue(all(buf.address is not None for buf in out))
        self.assertEqual(_geometry_violations(out, 1024, 128), [])

    def test_in_place_child_may_share_the_parent_address(self):
        """The one legitimate way two co-live buffers share bytes: the child
        takes the parent's storage at the handoff tick. It has to land on
        *exactly* the parent's address -- anywhere else is a real overlap."""
        parent = self._placed("p", 256, (0, 2), 0)
        child = self._placed("c", 128, (2, 3), 0, in_place_parents=["p"])
        self.assertEqual(_geometry_violations([parent, child], 1024, 128), [])

        child.address = 128  # inside the parent, but not its slot
        self.assertEqual(len(_geometry_violations([parent, child], 1024, 128)), 1)


class BaselineGuaranteeTest(TestCase):
    """The returned state never scores worse than the seed (lower is better)."""

    def test_never_worse_than_baseline(self):
        for case, gi, buffers in _all_cases_incl_synthetic():
            for cap in _capacities(buffers):
                solver = SaCoOptimizingSolver(copy.deepcopy(buffers), cap, 128)
                solver.plan_layout_and_core_divisions()
                self.assertLessEqual(
                    solver.best_score,
                    _baseline_score(buffers, cap),
                    f"{case}[{gi}] cap={cap}",
                )

    def test_best_score_describes_the_state_written_back(self):
        """``best_score`` is published beside the state ``_solution`` reads, so
        re-scoring the solver's own live state must reproduce it exactly. This is
        what an aliased best-seen snapshot would break: the engine would report a
        score for a layout it had since overwritten."""
        for case, gi, buffers in _all_cases_incl_synthetic():
            for cap in _capacities(buffers):
                solver = SaCoOptimizingSolver(copy.deepcopy(buffers), cap, 128)
                solver.plan_layout_and_core_divisions()
                self.assertEqual(
                    solver._score(), solver.best_score, f"{case}[{gi}] cap={cap}"
                )

    @ts_config.patch(sa_coopt_restarts=3)
    def test_never_worse_than_baseline_with_restarts(self):
        """Every restart starts from the seed state, so the best of them is no
        worse than it either -- and the winner installed is the state scored."""
        for case, gi, buffers in _all_cases_incl_synthetic():
            for cap in _capacities(buffers):
                tag = f"{case}[{gi}] cap={cap}"
                solver = SaCoOptimizingSolver(copy.deepcopy(buffers), cap, 128)
                solver.plan_layout_and_core_divisions()
                self.assertLessEqual(
                    solver.best_score, _baseline_score(buffers, cap), tag
                )
                self.assertEqual(solver._score(), solver.best_score, tag)


class SeedPermutationTest(TestCase):
    """``pi`` is *ordered* over the buffers that can ever be resident.

    A fixed pin can never be resident for any ``(pi, W)``, so it must not occupy a
    prefix slot and displace an eligible buffer. It keeps its index -- ``pi`` stays
    a permutation of all ``n`` -- but sorts after everything the seed placed.
    """

    def test_pins_sort_after_every_placed_buffer(self):
        checked = 0
        for case, gi, buffers in _all_cases_incl_synthetic():
            bufs = copy.deepcopy(buffers)
            if not any(b.residency_reason is not None for b in bufs):
                continue
            for cap in _capacities(bufs):
                solver = _primed(copy.deepcopy(bufs), cap)
                pi = list(solver.packer.permutation)
                addrs = solver.packer.addresses
                pos = {idx: p for p, idx in enumerate(pi)}
                placed = [i for i in range(len(bufs)) if addrs[i] is not None]
                pinned = [
                    i
                    for i, b in enumerate(solver._bufs)
                    if b.residency_reason is not None
                ]
                if not placed or not pinned:
                    continue
                checked += 1
                tag = f"{case}[{gi}] cap={cap}"
                self.assertLess(
                    max(pos[i] for i in placed),
                    min(pos[i] for i in pinned),
                    f"{tag}: a pinned buffer sits before a placed one in pi",
                )
        self.assertGreater(checked, 0, "no pinned graph exercised")

    def test_pi_remains_a_permutation_of_every_buffer(self):
        """Pins are re-ordered, never dropped: the packer's ``eligible`` mask is
        index-aligned with the buffer list, so ``pi`` must keep all ``n`` slots."""
        for case, gi, buffers in _all_cases_incl_synthetic():
            for cap in _capacities(buffers):
                solver = _primed(copy.deepcopy(buffers), cap)
                pi = list(solver.packer.permutation)
                self.assertEqual(
                    sorted(pi), list(range(len(buffers))), f"{case}[{gi}] cap={cap}"
                )

    def test_pins_are_never_placed_by_the_seed(self):
        for case, gi, buffers in _all_cases_incl_synthetic():
            for cap in _capacities(buffers):
                solver = _primed(copy.deepcopy(buffers), cap)
                for i, b in enumerate(solver._bufs):
                    if b.residency_reason is not None:
                        self.assertIsNone(
                            solver.packer.addresses[i],
                            f"{case}[{gi}] cap={cap} {b.name}: pinned but placed",
                        )


class UnsizedBufferTest(TestCase):
    """An unsized buffer (the ``mem_usage`` ``-1`` sentinel) is always a fixed pin.

    ``_per_core_size`` clamps ``-1`` to a ``0`` footprint, which passes the
    capacity gate -- so an unsized buffer that ever reached the search would be
    placed occupying no space and the buffer above it would land on the same
    address. What prevents that is a coupling across ``utils.mem_usage_by_buf``,
    ``op_output_good_for_lx_reuse`` and ``_eligible``'s pin gate,
    which no single file states. ``_assert_unsized_buffers_are_pinned`` states
    it; these pin that it holds on the corpus and that it actually bites.
    """

    @staticmethod
    def _graph(residency_reason):
        """A sized buffer alongside an unsized one, co-live, with the pin state
        under test carried by the unsized buffer."""

        def buf(name, size, reason):
            return CoreDivisionBuffer(
                name=name,
                size=size,
                uses=[0, 1],
                first_use_is_read=False,
                residency_reason=reason,
                core_divisions=[CoreDivisionAndTiling()],
                boundary=BufferType.Intermediate,
            )

        return [buf("sized", 256, None), buf("unsized", -1, residency_reason)]

    def test_corpus_holds_the_invariant(self):
        unsized = 0
        for case, gi, buffers in _all_cases_incl_synthetic():
            for b in buffers:
                if b.size < 0:
                    unsized += 1
                    self.assertIsNotNone(
                        b.residency_reason, f"{case}[{gi}] {b.name}: unsized, unpinned"
                    )
        # The corpus has to actually carry the sentinel, or this proves nothing.
        self.assertGreater(unsized, 0, "no unsized buffer in the corpus")

    def test_unsized_and_unpinned_is_rejected(self):
        solver = SaCoOptimizingSolver(self._graph(None), 1024, 128)
        with self.assertRaisesRegex(AssertionError, "unsized"):
            solver.plan_layout_and_core_divisions()

    def test_unsized_but_pinned_solves_and_spills(self):
        solver = SaCoOptimizingSolver(self._graph("op not allowed"), 1024, 128)
        out = {b.name: b for b in solver.plan_layout_and_core_divisions()}
        # The pin is spilled under its own reason, and never occupies a slot the
        # sized buffer would then be stacked on top of.
        self.assertIsNone(out["unsized"].address)
        self.assertEqual(out["unsized"].spill_reason, "op not allowed")
        self.assertEqual(out["sized"].address, 0)


class DeterminismTest(TestCase):
    """Two runs on identical input are bit-for-bit identical."""

    def _run(self, buffers, cap):
        solver = SaCoOptimizingSolver(copy.deepcopy(buffers), cap, 128)
        out = solver.plan_layout_and_core_divisions()
        return (
            [b.chosen_division for b in out],
            [b.address for b in out],
            solver.best_score,
            [b.spill_reason for b in out],
        )

    def test_repeated_solves_are_bit_identical(self):
        for case, gi, buffers in _all_cases_incl_synthetic():
            for cap in _capacities(buffers):
                self.assertEqual(
                    self._run(buffers, cap),
                    self._run(buffers, cap),
                    f"{case}[{gi}] cap={cap}",
                )


class GoldenSolveTest(TestCase):
    """Two synthetic solves pinned to recorded results.

    The determinism tests check only that the code agrees with itself; this
    catches a change in what the search returns. Re-record it when a change to
    the search is deliberate."""

    # (case, capacity as a fraction of the seed footprint) ->
    # (chosen_division per buffer, address per buffer, best_score)
    _GOLDEN = {
        ("multi_region", 4): (
            [2, 2, 2, 2, 2, 2, 2, 2, 2],
            [0, 16384, None, 32768, 0, None, 32768, 0, 16384],
            1280000,
        ),
        ("k_split_consumers", 2): (
            [0, 0, 1, 0, 0],
            [None, 0, 65536, 98304, 0],
            640000,
        ),
    }

    def test_solves_match_the_recorded_results(self):
        graphs = synthetic_graphs()
        for (case, fraction), expected in self._GOLDEN.items():
            buffers = copy.deepcopy(graphs[case][0].buffers)
            cap = _seed_footprint(buffers) // fraction
            solver = SaCoOptimizingSolver(buffers, cap, 128)
            out = solver.plan_layout_and_core_divisions()
            self.assertEqual(
                (
                    [b.chosen_division for b in out],
                    [b.address for b in out],
                    solver.best_score,
                ),
                expected,
                f"{case} cap=1/{fraction}",
            )


def _synth_cost_expr(buffers):
    """A deterministic cost expression over every buffer's residency symbol and
    every split symbol, with distinct integer coefficients. Under it the seeds
    disagree on far more graphs than under the memory-only objective, where
    most graphs have one optimum that every seed reaches."""
    expr = 0
    for i, b in enumerate(buffers):
        expr += (7 * i + 11) * 1000 * (1 - b.sym_is_lx)
        for j, sym in enumerate(b.sym_core_divs.values()):
            expr += (3 * j + 5) * 100 * sym
    return expr


def _solved_view(solver, out):
    """Everything a solve writes back, plus its score."""
    return (
        solver.best_score,
        [
            (
                b.name,
                b.chosen_division,
                b.address,
                b.spill_reason,
                len(b.core_divisions),
            )
            for b in out
        ],
    )


def _solve_cost(buffers, cap):
    """Solve a copy of ``buffers`` under :func:`_synth_cost_expr`; returns the
    solver and :func:`_solved_view`."""
    solver = SaCoOptimizingSolver(copy.deepcopy(buffers), cap, 128)
    out = solver.plan_layout_and_core_divisions(_synth_cost_expr(solver._bufs))
    return solver, _solved_view(solver, out)


class MultiStartDecompositionTest(TestCase):
    """Restart k of a multi-start solve is exactly a one-restart solve with
    ``_SEED = k``, and the solve keeps the lowest ``(score, seed)``.

    This is the invariant the restarts rest on. It fails if restoring the seed
    state leaks one restart's state into the next, if a memo cache the restarts
    share returns a value that depends on which restart filled it, or if a
    restart other than the winner writes anything back."""

    _N = 3

    def test_restarts_decompose_into_single_seed_solves(self):
        compared = moved = 0
        for case, gi, buffers in _all_cases_incl_synthetic():
            for cap in _capacities(buffers):
                tag = f"{case}[{gi}] cap={cap}"
                singles = []
                for seed in range(self._N):
                    with (
                        mock.patch.object(sa_module, "_SEED", seed),
                        ts_config.patch(sa_coopt_restarts=1),
                    ):
                        singles.append((_solve_cost(buffers, cap)[1], seed))
                expected, expected_seed = min(singles, key=lambda s: (s[0][0], s[1]))
                with ts_config.patch(sa_coopt_restarts=self._N):
                    solver, got = _solve_cost(buffers, cap)
                self.assertEqual(got, expected, tag)
                self.assertEqual(
                    solver.last_solve_stats["winner_seed"], expected_seed, tag
                )
                self.assertEqual(
                    sorted(
                        (r["seed"], r["score_ns"])
                        for r in solver.last_solve_stats["restarts"]
                    ),
                    [(seed, sa_module._fixed_to_ns(view[0])) for view, seed in singles],
                    tag,
                )
                compared += 1
                moved += expected_seed != 0
        # Vacuous unless some graph's winner is not the base seed.
        self.assertGreater(compared, 0)
        self.assertGreater(moved, 0, "no graph where a later seed won")


class MultiStartTieBreakTest(TestCase):
    """Equal scores go to the lowest seed, whatever order the restarts come
    back in."""

    def test_ties_go_to_the_lowest_seed(self):
        checked = 0
        for case, gi, buffers in _all_cases_incl_synthetic():
            # Unbounded capacity under the memory-only objective: every
            # eligible buffer is resident, so every restart scores the same.
            single = SaCoOptimizingSolver(copy.deepcopy(buffers), 1 << 30, 128)
            want = _solved_view(single, single.plan_layout_and_core_divisions())

            solver = SaCoOptimizingSolver(copy.deepcopy(buffers), 1 << 30, 128)
            in_order = solver._solve_restarts
            with (
                ts_config.patch(sa_coopt_restarts=3),
                mock.patch.object(
                    solver,
                    "_solve_restarts",
                    lambda seeds: in_order(seeds)[::-1],
                ),
            ):
                got = _solved_view(solver, solver.plan_layout_and_core_divisions())
            tag = f"{case}[{gi}]"
            scores = {r["score_ns"] for r in solver.last_solve_stats["restarts"]}
            self.assertEqual(len(scores), 1, f"{tag}: the restarts do not tie")
            self.assertEqual(
                solver.last_solve_stats["winner_seed"], sa_module._SEED, tag
            )
            self.assertEqual(got, want, tag)
            checked += 1
        self.assertGreater(checked, 0)


class MultiStartStatsTest(TestCase):
    """``last_solve_stats`` describes every restart, winner first."""

    @ts_config.patch(sa_coopt_restarts=3)
    def test_stats_rank_every_restart(self):
        for case, gi, buffers in _all_cases_incl_synthetic():
            for cap in _capacities(buffers):
                tag = f"{case}[{gi}] cap={cap}"
                solver, _ = _solve_cost(buffers, cap)
                stats = solver.last_solve_stats
                ranked = [(r["score_ns"], r["seed"]) for r in stats["restarts"]]
                self.assertEqual(len(ranked), 3, tag)
                self.assertEqual(ranked, sorted(ranked), tag)
                self.assertEqual(
                    sorted(seed for _, seed in ranked),
                    [sa_module._SEED + k for k in range(3)],
                    tag,
                )
                self.assertEqual(stats["restarts"][0]["score_ns"], solver.score_ns())
                self.assertEqual(stats["winner_seed"], ranked[0][1], tag)
                budget = _step_budget(solver._n_decisions())
                self.assertEqual(stats["steps_per_restart"], budget, tag)
                self.assertTrue(
                    all(0 <= r["steps"] <= budget for r in stats["restarts"]), tag
                )
                self.assertEqual(
                    stats["workers"], SaCoOptimizingSolver._pool_size(3), tag
                )
                self.assertEqual(stats["failed_workers"], 0, tag)
                self.assertGreaterEqual(stats["wall_s"], 0.0, tag)

    def test_an_empty_solve_records_nothing(self):
        solver = SaCoOptimizingSolver([], 1024, 128)
        self.assertEqual(solver.plan_layout_and_core_divisions(), [])
        self.assertEqual(solver.last_solve_stats, {})


class SearchConfigValidationTest(TestCase):
    """The two search knobs must be at least 1, and are checked when the
    solver runs, so a ``config.patch`` value is checked too."""

    def test_non_positive_knobs_are_rejected(self):
        buffers = _chain()
        for knob in ("sa_coopt_restarts", "sa_coopt_steps_per_buffer"):
            for value in (0, -1):
                with (
                    self.subTest(knob=knob, value=value),
                    ts_config.patch({knob: value}),
                    self.assertRaisesRegex(ValueError, knob),
                ):
                    SaCoOptimizingSolver(
                        copy.deepcopy(buffers), 1 << 30, 128
                    ).plan_layout_and_core_divisions()


def _named_graph(case):
    """The first graph of ``case``, captured or synthetic."""
    captures = load_captures()
    graphs = captures[case] if case in captures else synthetic_graphs()[case]
    return graphs[0].buffers


def _without_pool(stats):
    """``last_solve_stats`` less what depends on where and how fast it ran."""
    return {k: v for k, v in stats.items() if k not in ("workers", "wall_s")}


def _solve_pooled(buffers, cap, **knobs):
    """:func:`_solve_cost` with four restarts over two CPUs, so each forked
    child runs two seeds; ``knobs`` overrides any of the three settings."""
    settings = {"sa_coopt_restarts": 4, "num_cpus": 2, **knobs}
    with ts_config.patch(settings):
        return _solve_cost(buffers, cap)


@contextlib.contextmanager
def _forks_reaped(test):
    """Record the pids of the children the solver forks, and check on the way
    out that every one of them was reaped. Checked per pid, not with
    ``waitpid(-1)``, so a child some other test left running does not count.
    A child the solver left behind is killed and reaped here before the test
    fails, so a hung one cannot outlive the test run (and keep its output
    pipe open)."""
    pids = []
    real_fork = os.fork

    def fork():
        pid = real_fork()
        if pid:
            pids.append(pid)
        return pid

    with mock.patch.object(os, "fork", fork):
        yield pids
    left = []
    for pid in pids:
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            continue  # reaped by the solver
        left.append(pid)
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
        with contextlib.suppress(ChildProcessError):
            os.waitpid(pid, 0)
    test.assertEqual(left, [], "children not reaped")


def _no_cgroup_quota(real_open):
    """``open`` as if the cgroup set no CPU quota."""

    def fake_open(path, *args, **kwargs):
        if path == "/sys/fs/cgroup/cpu.max":
            raise FileNotFoundError(path)
        return real_open(path, *args, **kwargs)

    return fake_open


def _open_fds():
    """This process's open file descriptors."""
    return sorted(int(fd) for fd in os.listdir(f"/proc/{os.getpid()}/fd"))


def _fresh_warn_once():
    """The fallback warns once per process; forget that it already did."""
    return mock.patch.object(logging_utils, "_warned_once", set())


@unittest.skipUnless(hasattr(os, "fork"), "parallel restarts need os.fork")
class ParallelRestartsTest(TestCase):
    """With ``sa_coopt_parallel`` the restarts run in forked children, and the
    solve writes back exactly what the same restarts write back in sequence:
    the restart-k invariant makes a restart's result independent of the
    process it runs in. A child that fails costs only time."""

    def _sdpa(self):
        """One graph under pressure, and its sequential solve."""
        buffers = _named_graph("sdpa")
        cap = _capacities(buffers)[2]
        _, want = _solve_pooled(buffers, cap, sa_coopt_parallel=False)
        return buffers, cap, want

    def test_parallel_equals_sequential(self):
        for case in ("sdpa", "big_chain", "multi_region"):
            buffers = _named_graph(case)
            for cap in _capacities(buffers):
                tag = f"{case} cap={cap}"
                seq, want = _solve_pooled(buffers, cap, sa_coopt_parallel=False)
                with _forks_reaped(self) as pids:
                    par, got = _solve_pooled(buffers, cap, sa_coopt_parallel=True)
                self.assertEqual(got, want, tag)
                self.assertEqual(
                    _without_pool(par.last_solve_stats),
                    _without_pool(seq.last_solve_stats),
                    tag,
                )
                self.assertEqual(seq.last_solve_stats["workers"], 1, tag)
                self.assertEqual(par.last_solve_stats["workers"], 2, tag)
                self.assertEqual(par.last_solve_stats["failed_workers"], 0, tag)
                self.assertEqual(len(pids), 2, tag)

    def test_a_tie_goes_to_the_lowest_seed(self):
        """At unbounded capacity under the memory-only objective every
        restart scores the same. The lowest seed wins however the children's
        results come back (here in reverse), and the state written back is
        the one rebuilt from that seed's child."""
        for case in ("sdpa", "big_chain", "multi_region"):
            buffers = _named_graph(case)
            single = SaCoOptimizingSolver(copy.deepcopy(buffers), 1 << 30, 128)
            want = _solved_view(single, single.plan_layout_and_core_divisions())

            solver = SaCoOptimizingSolver(copy.deepcopy(buffers), 1 << 30, 128)
            forked, install = solver._fork_restarts, solver._install
            installed = []

            def install_recording(result, install=install, installed=installed):
                installed.append(result)
                install(result)

            with (
                ts_config.patch(
                    sa_coopt_restarts=4, sa_coopt_parallel=True, num_cpus=2
                ),
                mock.patch.object(
                    solver,
                    "_fork_restarts",
                    lambda seeds, workers, forked=forked: forked(seeds, workers)[::-1],
                ),
                mock.patch.object(solver, "_install", install_recording),
                _forks_reaped(self) as pids,
            ):
                got = _solved_view(solver, solver.plan_layout_and_core_divisions())
            stats = solver.last_solve_stats
            scores = {r["score_ns"] for r in stats["restarts"]}
            self.assertEqual(len(scores), 1, f"{case}: the restarts do not tie")
            self.assertEqual(len(pids), 2, case)
            self.assertEqual(stats["workers"], 2, case)
            self.assertEqual(stats["winner_seed"], sa_module._SEED, case)
            [winner] = installed
            self.assertIsInstance(winner, sa_module._ChildResult, case)
            self.assertEqual(winner.seed, sa_module._SEED, case)
            self.assertEqual(got, want, case)

    def test_a_child_holds_no_other_childs_pipe(self):
        """Each child closes the read ends of the pipes forked before its
        own. One left open would keep an earlier child's write from failing
        once the parent is gone, which is how that child stops where
        ``PR_SET_PDEATHSIG`` does not exist. A child that finds one open
        exits non-zero here, which the stats count as a failed worker."""
        buffers, cap, want = self._sdpa()
        read_ends = []
        real_pipe = os.pipe
        real_main = SaCoOptimizingSolver._child_main

        def pipe():
            read_end, write_end = real_pipe()
            read_ends.append(read_end)
            return read_end, write_end

        def child_main(solver, seeds, fd, parent):
            # Checked before the child opens anything that could reuse an fd.
            for read_end in read_ends:
                with contextlib.suppress(OSError):
                    os.fstat(read_end)
                    os._exit(1)
            real_main(solver, seeds, fd, parent)

        with (
            mock.patch.object(os, "pipe", pipe),
            mock.patch.object(SaCoOptimizingSolver, "_child_main", child_main),
            _forks_reaped(self) as pids,
        ):
            solver, got = _solve_pooled(
                buffers, cap, sa_coopt_parallel=True, num_cpus=4
            )
        self.assertEqual(len(pids), 4)
        self.assertEqual(solver.last_solve_stats["workers"], 4)
        self.assertEqual(solver.last_solve_stats["failed_workers"], 0)
        self.assertEqual(got, want)

    def test_runs_inside_a_daemon_process(self):
        """``multiprocessing`` will not start children from a daemonic
        process, which is where vLLM's tensor-parallel workers compile; a
        plain fork still does."""
        buffers, cap, want = self._sdpa()
        ctx = multiprocessing.get_context("fork")
        queue = ctx.Queue()

        def solve_and_report():
            try:
                solver, got = _solve_pooled(buffers, cap, sa_coopt_parallel=True)
                stats = solver.last_solve_stats
                queue.put((got, stats["workers"], stats["failed_workers"]))
            except BaseException as e:
                queue.put(repr(e))
                raise

        # The test process may run threads; the daemon runs only the solve.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            proc = ctx.Process(target=solve_and_report, daemon=True)
            proc.start()
        try:
            reported = queue.get(timeout=300)
        finally:
            proc.join(timeout=60)
            if proc.is_alive():
                proc.kill()
                proc.join()
        self.assertEqual(reported, (want, 2, 0))
        self.assertEqual(proc.exitcode, 0)

    def _assert_falls_back(self, failed, *patches, timed_out=0):
        """Under ``patches``, ``failed`` of the two children fail, ``timed_out``
        of them past their deadline, their seeds run again in this process,
        the result is the sequential one, and the solve warns."""
        buffers, cap, want = self._sdpa()
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            stack.enter_context(_fresh_warn_once())
            logs = stack.enter_context(self.assertLogs(sa_module.logger, "WARNING"))
            pids = stack.enter_context(_forks_reaped(self))
            solver, got = _solve_pooled(buffers, cap, sa_coopt_parallel=True)
        self.assertEqual(got, want)
        self.assertEqual(solver.last_solve_stats["workers"], 2)
        self.assertEqual(solver.last_solve_stats["failed_workers"], failed)
        self.assertEqual(len(logs.output), 1)
        self.assertIn(
            f"{failed} of 2 forked restart worker(s) failed, {timed_out} of them "
            "past their deadline",
            logs.output[0],
        )
        return pids

    @staticmethod
    def _first_child_ends(end):
        """Patch the first child (the one that runs ``_SEED``) to send a
        complete, valid result and then call ``end`` instead of exiting 0;
        the other child runs as usual. Only the child's wait status can then
        tell the parent that it failed."""
        real_main = SaCoOptimizingSolver._child_main

        def child_main(solver, seeds, fd, parent):
            if seeds[0] != sa_module._SEED:
                real_main(solver, seeds, fd, parent)
            results = [solver._child_result(solver._run_restart(s)) for s in seeds]
            sa_module._write_all(fd, pickle.dumps(results))
            end()
            os._exit(0)  # not reached

        return mock.patch.object(SaCoOptimizingSolver, "_child_main", child_main)

    def test_a_child_that_exits_non_zero_falls_back(self):
        """A non-zero exit fails the child even after a valid payload."""
        pids = self._assert_falls_back(1, self._first_child_ends(lambda: os._exit(1)))
        self.assertEqual(len(pids), 2)

    def test_a_child_killed_by_a_signal_falls_back(self):
        """A child killed by a signal fails even after a valid payload."""
        self._assert_falls_back(
            1,
            self._first_child_ends(lambda: os.kill(os.getpid(), signal.SIGKILL)),
        )

    @staticmethod
    def _children_hang(which):
        """Patch the children whose first seed is in ``which`` to hang
        without writing anything; the others run as usual."""
        real_main = SaCoOptimizingSolver._child_main

        def child_main(solver, seeds, fd, parent):
            if seeds[0] in which:
                while True:
                    signal.pause()
            real_main(solver, seeds, fd, parent)

        return mock.patch.object(SaCoOptimizingSolver, "_child_main", child_main)

    def test_a_straggler_is_killed_and_its_seeds_rerun(self):
        """Once one child finishes, a child still running well past the time
        that one took is killed, long before the absolute deadline."""
        self._assert_falls_back(
            1,
            self._children_hang({sa_module._SEED}),
            # Killed as soon as the other child finishes.
            mock.patch.object(sa_module, "_STRAGGLER_FACTOR", 0.0),
            mock.patch.object(sa_module, "_STRAGGLER_FLOOR_S", 0.0),
            ts_config.patch(sa_coopt_parallel_timeout_seconds=3600),
            timed_out=1,
        )

    def test_children_that_all_hang_are_killed_at_the_deadline(self):
        """With no child finishing, no straggler deadline is set:
        ``sa_coopt_parallel_timeout_seconds`` ends them."""
        self._assert_falls_back(
            2,
            self._children_hang({sa_module._SEED, sa_module._SEED + 1}),
            ts_config.patch(sa_coopt_parallel_timeout_seconds=1),
            timed_out=2,
        )

    def test_a_non_positive_timeout_sets_no_deadline(self):
        """A timeout of 0 disables the limit; it is not a deadline at the
        start, which would kill every child at once. The selector is first
        asked to wait without a timeout."""
        buffers, cap, want = self._sdpa()
        real_select = sa_module.selectors.DefaultSelector.select
        timeouts = []

        def select(selector, timeout=None):
            timeouts.append(timeout)
            return real_select(selector, timeout)

        with (
            mock.patch.object(sa_module.selectors.DefaultSelector, "select", select),
            ts_config.patch(sa_coopt_parallel_timeout_seconds=0),
            _forks_reaped(self),
        ):
            solver, got = _solve_pooled(buffers, cap, sa_coopt_parallel=True)
        self.assertEqual(got, want)
        self.assertEqual(solver.last_solve_stats["failed_workers"], 0)
        self.assertIsNone(timeouts[0])

    def test_an_interrupt_kills_and_reaps_every_child(self):
        """A ``KeyboardInterrupt`` while the children run leaves none of them
        running or unreaped, and no pipe open."""
        buffers, cap, _ = self._sdpa()

        def collect(solver, shares, pids, fds, sent, started):
            self.assertEqual(len(pids), 2)
            raise KeyboardInterrupt

        fds_before = _open_fds()
        with (
            self._children_hang({sa_module._SEED, sa_module._SEED + 1}),
            mock.patch.object(SaCoOptimizingSolver, "_collect", collect),
            _forks_reaped(self) as pids,
            self.assertRaises(KeyboardInterrupt),
        ):
            _solve_pooled(buffers, cap, sa_coopt_parallel=True)
        self.assertEqual(len(pids), 2)
        self.assertEqual(_open_fds(), fds_before)

    def test_an_interrupt_right_after_the_fork_still_reaps_the_child(self):
        """A ``SIGINT`` that arrives as ``os.fork`` returns in the parent is
        held back until the child's pid is recorded, so the interrupt that
        follows still kills and reaps it. Without that, the
        ``KeyboardInterrupt`` would leave ``os.fork`` before the pid was
        stored, and the child would run on, unreaped."""
        buffers, cap, _ = self._sdpa()

        def interrupted_fork(fork):
            def fork_then_interrupt():
                pid = fork()
                if pid:
                    os.kill(os.getpid(), signal.SIGINT)
                return pid

            return fork_then_interrupt

        previous = signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            with (
                self._children_hang({sa_module._SEED, sa_module._SEED + 1}),
                _forks_reaped(self) as pids,
                mock.patch.object(os, "fork", interrupted_fork(os.fork)),
                self.assertRaises(KeyboardInterrupt),
            ):
                _solve_pooled(buffers, cap, sa_coopt_parallel=True)
        finally:
            signal.signal(signal.SIGINT, previous)
        self.assertEqual(len(pids), 1)

    def test_a_refused_fork_falls_back(self):
        refused = OSError(errno.EAGAIN, "Resource temporarily unavailable")
        pids = self._assert_falls_back(
            2, mock.patch.object(os, "fork", side_effect=refused)
        )
        self.assertEqual(pids, [])

    def test_a_truncated_payload_falls_back(self):
        real_write = sa_module._write_all
        self._assert_falls_back(
            2,
            mock.patch.object(
                sa_module,
                "_write_all",
                lambda fd, data: real_write(fd, data[: len(data) // 2]),
            ),
        )

    def test_children_the_kernel_reaps_still_count(self):
        """With ``SIGCHLD`` ignored, as some servers set it, the kernel reaps
        the children and ``waitpid`` cannot report their status: what they
        sent decides."""
        buffers, cap, want = self._sdpa()
        previous = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
        try:
            solver, got = _solve_pooled(buffers, cap, sa_coopt_parallel=True)
        finally:
            signal.signal(signal.SIGCHLD, previous)
        self.assertEqual(got, want)
        self.assertEqual(solver.last_solve_stats["workers"], 2)
        self.assertEqual(solver.last_solve_stats["failed_workers"], 0)

    def test_runs_in_sequence_when_it_should(self):
        buffers = _named_graph("sdpa")
        cap = _capacities(buffers)[2]
        for knobs in (
            {"sa_coopt_parallel": False},
            {"num_cpus": 1},
            {"sa_coopt_restarts": 1},
        ):
            with (
                self.subTest(**knobs),
                mock.patch.object(os, "fork", side_effect=AssertionError) as fork,
            ):
                solver, _ = _solve_pooled(
                    buffers, cap, **{"sa_coopt_parallel": True, **knobs}
                )
                fork.assert_not_called()
                self.assertEqual(solver.last_solve_stats["workers"], 1)

    def test_the_pool_takes_this_ranks_share_of_the_cpus(self):
        """Every tensor-parallel rank on the host solves at once, so with no
        ``num_cpus`` set a rank forks for its share of the CPUs only."""
        with (
            mock.patch.object(os, "sched_getaffinity", return_value=set(range(8))),
            mock.patch.object(os, "cpu_count", return_value=8),
            mock.patch.dict(sys.modules, {"psutil": None}),  # no physical count
            mock.patch("builtins.open", side_effect=_no_cgroup_quota(open)),
            mock.patch.dict(os.environ, {"LOCAL_WORLD_SIZE": "4"}),
            ts_config.patch(num_cpus=None, sa_coopt_parallel=True),
        ):
            self.assertEqual(SaCoOptimizingSolver._pool_size(8), 2)

    def test_an_error_in_a_restart_raises_in_the_parent(self):
        """The child that hits it fails; the parent runs its seeds again and
        raises the error itself, with its own type and traceback."""
        buffers = _named_graph("sdpa")
        cap = _capacities(buffers)[2]
        real_run = SaCoOptimizingSolver._run_restart

        def run_restart(solver, seed):
            if seed == sa_module._SEED + 1:
                raise ValueError("restart seed 1 is broken")
            return real_run(solver, seed)

        with (
            _forks_reaped(self) as pids,
            mock.patch.object(SaCoOptimizingSolver, "_run_restart", run_restart),
            self.assertRaisesRegex(ValueError, "restart seed 1 is broken"),
        ):
            _solve_pooled(buffers, cap, sa_coopt_parallel=True)
        self.assertEqual(len(pids), 2)

    def _solve_with_child_results(self, perturb):
        """Solve with every child result passed through ``perturb``."""
        buffers = _named_graph("sdpa")
        cap = _capacities(buffers)[2]
        real = SaCoOptimizingSolver._child_result

        def child_result(solver, result):
            return perturb(real(solver, result))

        with (
            _forks_reaped(self),
            mock.patch.object(SaCoOptimizingSolver, "_child_result", child_result),
        ):
            _solve_pooled(buffers, cap, sa_coopt_parallel=True)

    def test_a_rebuild_that_scores_differently_raises(self):
        with self.assertRaisesRegex(RuntimeError, "differs from the one it scored"):
            self._solve_with_child_results(lambda r: replace(r, score=r.score + 1))

    def test_a_rebuild_that_places_differently_raises(self):
        def drop_a_resident_buffer(r):
            moved = list(r.addresses)
            i = next(i for i, a in enumerate(moved) if a is not None)
            moved[i] = None
            return replace(r, addresses=tuple(moved))

        with self.assertRaisesRegex(RuntimeError, "differs from the one it scored"):
            self._solve_with_child_results(drop_a_resident_buffer)

    def test_the_tracked_eligibility_is_installed_as_sent(self):
        """The parent does not recount the eligibility a child tracked, so the
        write-back's recount still checks it: a count that drifted in the
        child fails the solve."""
        with self.assertRaisesRegex(RuntimeError, "tracked eligibility drifted"):
            self._solve_with_child_results(
                lambda r: replace(r, n_eligible=r.n_eligible + 1)
            )

    def test_a_flipped_eligibility_bit_raises(self):
        """A mask that disagrees with the divisions fails the solve: the
        packer rebuilt with it places differently, or the recount catches it."""

        def flip(r):
            mask = bytearray(r.eligible_mask)
            mask[0] ^= 1
            return replace(r, eligible_mask=bytes(mask))

        with self.assertRaisesRegex(RuntimeError, "differs from the one it scored"):
            self._solve_with_child_results(flip)


class DeferredSignalsTest(TestCase):
    """``_DeferredSignals`` holds back Python-level handlers and runs them on
    release, in order, from the ``since``-th signal on."""

    def setUp(self):
        self.seen = []
        previous = signal.signal(signal.SIGUSR1, lambda n, f: self.seen.append(n))
        self.addCleanup(signal.signal, signal.SIGUSR1, previous)

    def test_a_signal_runs_its_handler_on_release(self):
        with sa_module._DeferredSignals() as deferred:
            os.kill(os.getpid(), signal.SIGUSR1)
            self.assertEqual(self.seen, [])
            self.assertEqual(deferred.caught, 1)
        self.assertEqual(self.seen, [signal.SIGUSR1])
        os.kill(os.getpid(), signal.SIGUSR1)  # the handler is back
        self.assertEqual(self.seen, [signal.SIGUSR1] * 2)

    def test_release_since_skips_the_earlier_signals(self):
        deferred = sa_module._DeferredSignals()
        with deferred:
            os.kill(os.getpid(), signal.SIGUSR1)
            deferred.release(since=deferred.caught)
            self.assertEqual(self.seen, [])
        self.assertEqual(self.seen, [])  # released once, nothing left to run

    def test_a_raising_handler_raises_on_release(self):
        previous = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, previous)
        reached = False
        with self.assertRaises(KeyboardInterrupt):
            with sa_module._DeferredSignals():
                os.kill(os.getpid(), signal.SIGINT)
                reached = True
        self.assertTrue(reached)
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)


@unittest.skipUnless(
    sys.platform.startswith("linux") and hasattr(os, "fork"), "Linux prctl"
)
class DieWithParentTest(TestCase):
    def test_the_child_gets_sigkill_as_its_parent_death_signal(self):
        """``prctl`` is called through ctypes as the variadic function it is,
        and sets ``SIGKILL`` as the death signal; read back with
        ``PR_GET_PDEATHSIG``."""
        read_fd, write_fd = os.pipe()
        parent = os.getpid()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            pid = os.fork()
        if pid == 0:
            code = 1
            try:
                sa_module._die_with_parent(parent)
                prctl = ctypes.CDLL(None).prctl
                prctl.argtypes = [ctypes.c_int]
                got = ctypes.c_int(-1)
                pr_get_pdeathsig = 2  # <linux/prctl.h>
                prctl(pr_get_pdeathsig, ctypes.byref(got))
                os.write(write_fd, str(got.value).encode())
                code = 0
            finally:
                os._exit(code)
        os.close(write_fd)
        try:
            got = os.read(read_fd, 64)
        finally:
            os.close(read_fd)
            _, status = os.waitpid(pid, 0)
        self.assertEqual(os.waitstatus_to_exitcode(status), 0)
        self.assertEqual(int(got), int(signal.SIGKILL))


class ImprovementSmokeTest(TestCase):
    """At a tight capacity the search should usually *improve* on the seed for at
    least one captured graph -- evidence the moves actually do something, beyond
    the (trivially satisfied) >=-baseline guarantee. Not asserted per-graph (a
    graph whose seed is already optimal legitimately ties)."""

    def test_some_graph_improves_under_pressure(self):
        improved = False
        for case, gi, buffers in _all_cases():
            tot = _seed_footprint(buffers)
            for cap in (max(1, tot // 2), max(1, tot // 4)):
                solver = SaCoOptimizingSolver(copy.deepcopy(buffers), cap, 128)
                solver.plan_layout_and_core_divisions()
                if solver.best_score < _baseline_score(buffers, cap):
                    improved = True
        self.assertTrue(improved, "SA never improved on the seed on any graph")


def _div(partition):
    """A core division with the given output partition (1 == trivial/whole)."""
    return CoreDivisionAndTiling(splits=({1: partition} if partition > 1 else {}))


def _cdbuf(name, parents, matches, size=1024, uses=(0, 1), divisions=None):
    """A minimal buffer with the given parent-compatibility pairs and menu, by
    default a 3-entry one (index 0 trivial, 1 split-2, 2 split-4). ``size`` /
    ``uses`` are overridable for the fixtures that need layout pressure (the
    flood tests do not care)."""
    return CoreDivisionBuffer(
        name=name,
        size=size,
        uses=list(uses),
        first_use_is_read=False,
        in_place_parents=[],
        residency_reason=None,
        core_divisions=list(
            [_div(1), _div(2), _div(4)] if divisions is None else divisions
        ),
        parents=parents,
        cd_parent_matches=matches,
        boundary=BufferType.Intermediate,
    )


def _flood(buffers, anchor_name, index):
    """Run ``_flood_region`` on a hand-built graph from the anchor's menu entry
    ``index``; return name -> the flooded config's menu index."""
    solver = SaCoOptimizingSolver(buffers, 1 << 30, 128)
    solver._load(solver.encode(None))
    solver._precompute_topology()
    anchor = solver._name_to_idx[anchor_name]
    result = solver._flood_region(anchor, solver._sources[anchor].configs[index])
    return {buffers[i].name: config.menu_index for i, config in result.items()}


class FloodRegionTest(TestCase):
    """The cd_parent_matches flood, on controlled synthetic graphs."""

    def test_chain_propagates_full_region(self):
        # A -> B -> C, every edge compatible at index 1: the split propagates end
        # to end.
        bufs = [
            _cdbuf("A", [], {}),
            _cdbuf("B", ["A"], {"A": [(1, 1)]}),
            _cdbuf("C", ["B"], {"B": [(1, 1)]}),
        ]
        self.assertEqual(_flood(bufs, "A", 1), {"A": 1, "B": 1, "C": 1})

    def test_deterministic_tie_break_picks_smallest(self):
        # A's index 1 is compatible with both B-1 and B-2; the flood takes the
        # smallest, independent of pair list order.
        bufs = [
            _cdbuf("A", [], {}),
            _cdbuf("B", ["A"], {"A": [(1, 2), (1, 1)]}),
        ]
        self.assertEqual(_flood(bufs, "A", 1)["B"], 1)

    def test_boundary_stops_flood(self):
        # The A->B edge carries no compatible pair for A's tiling 1 (only for 2),
        # so B is outside the region -- a boundary emerges for free.
        bufs = [
            _cdbuf("A", [], {}),
            _cdbuf("B", ["A"], {"A": [(2, 1)]}),
        ]
        self.assertEqual(_flood(bufs, "A", 1), {"A": 1})

    def test_upward_flood_reaches_parents(self):
        # Anchor the child; the flood must also go up the inverse relation.
        bufs = [
            _cdbuf("A", [], {}),
            _cdbuf("B", ["A"], {"A": [(1, 1)]}),
        ]
        self.assertEqual(_flood(bufs, "B", 1), {"A": 1, "B": 1})

    def test_join_accepts_internal_seam(self):
        # Diamond A->{B,C}->D with B,C forced to different indices. D is reachable
        # from both but assigned once (first-wins by frontier index: from B);
        # the C->D edge becomes an accepted internal seam, and the flood never
        # fails.
        bufs = [
            _cdbuf("A", [], {}),
            _cdbuf("B", ["A"], {"A": [(1, 1)]}),
            _cdbuf("C", ["A"], {"A": [(1, 2)]}),
            _cdbuf("D", ["B", "C"], {"B": [(1, 1)], "C": [(2, 2)]}),
        ]
        self.assertEqual(_flood(bufs, "A", 1), {"A": 1, "B": 1, "C": 2, "D": 1})


class RegionRecolorTest(TestCase):
    """Region-recolor on the real corpus: the flood spans genuine multi-op regions,
    and applying one is a coordinated division change the packer keeps up with."""

    def test_corpus_holds_multi_op_regions(self):
        # Floods every legal anchor/config on every graph rather than hoping the
        # search proposes one, so this is deterministic and independent of the
        # move weights. A corpus of singleton regions would make recolor pointless
        # and the bidirectional flood untested.
        largest = 0
        anchored = 0
        for case, gi, buffers in _all_cases_incl_synthetic():
            solver = _primed(copy.deepcopy(buffers), _seed_footprint(buffers))
            for anchor in solver._anchor_candidates:
                anchored += 1
                for config in solver._sources[anchor].splitting:
                    largest = max(largest, len(solver._flood_region(anchor, config)))
        self.assertGreater(anchored, 0, "no graph offered a splittable anchor")
        self.assertGreater(largest, 1, "every region was a singleton")

    def test_recolor_recolors_the_whole_region_coherently(self):
        # After a recolor, every op the flood reached carries the flooded config
        # and the placement the packer holds for it reflects that division's
        # footprint
        # -- i.e. the resize ripple in ``_apply_assignment`` reached everything
        # ``_flood_region`` assigned, not just the anchor.
        resized = 0
        for case, gi, buffers in _all_cases():
            cap = max(1, _seed_footprint(buffers) // 2)
            solver = _primed(copy.deepcopy(buffers), cap)
            for anchor in solver._anchor_candidates:
                config = solver._sources[anchor].splitting[0]
                assignment = solver._flood_region(anchor, config)
                solver._apply_assignment(assignment)
                addresses = solver.packer.addresses
                tag = f"{case}[{gi}] anchor={anchor}"
                for op, flooded in assignment.items():
                    self.assertEqual(solver.chosen[op], flooded, tag)
                    if addresses[op] is None:
                        continue  # spilled: the packer holds no extent to check
                    resized += 1
                    self.assertEqual(
                        solver.packer.top_or_inf(op) - addresses[op],
                        solver._per_core_size(op, flooded),
                        f"{tag}: packer footprint stale for op {op}",
                    )
        self.assertGreater(resized, 0, "no recolored op stayed resident")


def _chain(n=8):
    """A ``B0 -> ... -> B{n-1}`` chain, every edge compatible index-for-index, with
    varied sizes and staggered lifetimes -- so layout moves genuinely shift
    addresses and packer quality (equal-sized buffers sharing one lifetime are
    permutation-insensitive, which would make the assertions below vacuous)."""
    bufs = []
    for i in range(n):
        parents = [f"B{i - 1}"] if i else []
        matches = {f"B{i - 1}": [(0, 0), (1, 1), (2, 2)]} if i else {}
        bufs.append(
            _cdbuf(f"B{i}", parents, matches, size=1024 * (1 + i % 4), uses=[i, i + 3])
        )
    return bufs


def _chain_caps(buffers):
    """Roomy plus two spill-forcing capacities for a hand-built fixture."""
    tot = sum(b.size for b in buffers)
    return [tot, max(1, tot // 2), max(1, tot // 3)]


def _live_state(solver):
    """The observable joint state: layout addresses, packer quality, divisions,
    the eligible count and mask ``W`` implies, and the relayout copies switched
    on and eligible (tracked, so a restore must rewind them)."""
    return (
        list(solver.packer.addresses),
        solver.packer.quality(),
        # Key *and* menu position: configs compare by key alone, so a restore
        # that put back a duplicate-key config at another menu position would
        # otherwise pass -- and duplicated menu entries are real.
        [(c.key, c.menu_index) for c in solver.chosen],
        solver._n_eligible,
        bytes(solver._eligible_mask),
        sorted(solver._relayout_on),
        sorted(solver._eligible_copies),
    )


class SnapshotRestoreTest(TestCase):
    """``_adopt`` transfers ownership of a snapshot: it is the hot rejection path,
    where the snapshot was taken this iteration and dies with it, so a second O(n)
    packer copy would be pure overhead. What it must still do is restore the joint
    state exactly."""

    def _mutate(self, solver):
        """A division change (resize + eligibility ripple) plus a reinsertion --
        between them they move addresses, quality and ``chosen``."""
        solver._atomic_flip(2, solver._sources[2].configs[2])
        solver.packer.rotate(0, 5)

    def test_adopt_round_trips_state(self):
        for cap in _chain_caps(_chain()):
            solver = _primed(_chain(), cap)
            before = _live_state(solver)
            snap = solver._snapshot()
            self._mutate(solver)
            self.assertNotEqual(_live_state(solver), before, f"cap={cap}")
            solver._adopt(snap)  # snap is dead after this, by contract
            self.assertEqual(_live_state(solver), before, f"cap={cap}")


class IdentityAssignmentTest(TestCase):
    """An assignment that gives every op the division it holds changes nothing, so
    it is applied without re-deriving the eligibility of the ops it names."""

    def _spy_on_eligibility(self, solver):
        asked = []
        eligibility = solver._eligibility
        solver._eligibility = lambda indices: (
            asked.append(list(indices)) or eligibility(indices)
        )
        return asked

    def test_reassigning_each_op_its_own_division_leaves_the_state_alone(self):
        for cap in _chain_caps(_chain()):
            solver = _primed(_chain(), cap)
            before = _live_state(solver)
            asked = self._spy_on_eligibility(solver)
            assignment = dict(enumerate(solver.chosen))
            seams = solver._apply_assignment(assignment, buy_seams=True)
            self.assertEqual(seams, set(), f"cap={cap}")
            self.assertEqual(_live_state(solver), before, f"cap={cap}")
            self.assertEqual(asked, [], f"cap={cap}")

    def test_a_changed_division_is_still_applied(self):
        for cap in _chain_caps(_chain()):
            solver = _primed(_chain(), cap)
            before = _live_state(solver)
            asked = self._spy_on_eligibility(solver)
            assignment = dict(enumerate(solver.chosen))
            assignment[2] = solver._sources[2].configs[2]
            solver._apply_assignment(assignment)
            self.assertNotEqual(_live_state(solver), before, f"cap={cap}")
            self.assertTrue(asked, f"cap={cap}")


class StepBudgetTest(TestCase):
    """``min(100 n, 50000)``. The literals pin the tuned constants: a retune
    has to update them here."""

    def test_no_buffers_get_no_steps(self):
        self.assertEqual(_step_budget(0), 0)

    def test_rate_applies_below_the_ceiling(self):
        self.assertEqual(_step_budget(1), 100)
        # The largest captured graph: the ceiling is inert across the corpus.
        self.assertEqual(_step_budget(79), 7_900)

    def test_ceiling_caps_large_graphs(self):
        self.assertEqual(_step_budget(500), 50_000)
        self.assertEqual(_step_budget(501), 50_000)

    @ts_config.patch(sa_coopt_steps_per_buffer=300)
    def test_rate_comes_from_config(self):
        self.assertEqual(_step_budget(1), 300)
        self.assertEqual(_step_budget(166), 49_800)
        self.assertEqual(_step_budget(167), 50_000)

    def test_clamp_is_logged(self):
        with self.assertLogs(sa_module.logger, "DEBUG") as logs:
            _step_budget(501)
        self.assertIn("clamped to 50000", "\n".join(logs.output))

    def test_ceiling_is_higher_than_the_layout_only_annealer(self):
        """The joint engine searches divisions too, so it wants a larger budget
        at the same buffer count (and must not silently inherit the smaller one).
        """
        from torch_spyre._inductor.scratchpad.cooling_schedules import (
            SelfCalibratingReheatingSchedule,
        )

        self.assertGreater(_MAX_STEPS, SelfCalibratingReheatingSchedule().max_steps)


def _n_eligible_recomputed(solver):
    """``_n_eligible`` from scratch -- the ground truth the incrementally tracked
    count is judged against."""
    return sum(solver._eligible(i) for i in range(len(solver._bufs)))


def _unsplittable_chain(n=4):
    """A chain whose buffers offer *no* alternative division (single-entry menus,
    trivial partition): no flip and no recolor anchor, so reorder is the only move
    the engine could ever propose."""
    bufs = []
    for i in range(n):
        parents = [f"B{i - 1}"] if i else []
        matches = {f"B{i - 1}": [(0, 0)]} if i else {}
        b = _cdbuf(f"B{i}", parents, matches, uses=[i, i + 3])
        b.core_divisions = [_div(1)]
        bufs.append(b)
    return bufs


class AllEligibleResidentTest(TestCase):
    """Once every eligible buffer is resident, ``pi`` has nothing left to win --
    it only decides *which* eligible buffers make LX -- so reorder is withdrawn
    from the proposal weights and a structural move's burst stops."""

    def test_gate_agrees_with_the_per_buffer_truth(self):
        # The O(1) count-vs-count test against the per-buffer definition it
        # stands in for, over roomy and spill-forcing capacities alike.
        for buffers in (_chain(), _chain(12)):
            for cap in [1 << 30] + _chain_caps(buffers):
                solver = _primed(buffers, cap)
                spilled = [
                    i
                    for i in range(len(buffers))
                    if solver._eligible(i) and solver.packer.addresses[i] is None
                ]
                self.assertEqual(
                    solver._all_eligible_resident(), not spilled, f"cap={cap}"
                )

    def test_reorder_is_withdrawn_only_when_all_eligible_are_resident(self):
        for cap in [1 << 30] + _chain_caps(_chain()):
            solver = _primed(_chain(), cap)
            self.assertEqual(
                "reorder" in solver._applicable_moves(),
                not solver._all_eligible_resident(),
                f"cap={cap}",
            )
            # The structural moves are unaffected by residency.
            self.assertIn("flip", solver._applicable_moves(), f"cap={cap}")
            self.assertIn("recolor", solver._applicable_moves(), f"cap={cap}")

    def test_burst_stops_at_the_first_all_resident_iteration(self):
        # A roomy capacity leaves the seed fully resident, so the burst returns
        # having drawn nothing and touched nothing; a tight one has it rotating.
        # The RNG state is the witness: the packer's methods are read-only on the
        # native build, so a rotate counter cannot be installed.
        tight = _chain_caps(_chain())[-1]
        for cap, expect_rotations in ((1 << 30, False), (tight, True)):
            solver = _primed(_chain(), cap)
            rng_before = solver._rng.getstate()
            perm_before = list(solver.packer.permutation)
            solver._burst()
            self.assertEqual(
                solver._rng.getstate() != rng_before, expect_rotations, f"cap={cap}"
            )
            if not expect_rotations:
                self.assertEqual(list(solver.packer.permutation), perm_before)

    def test_tracked_eligible_count_survives_a_move_storm(self):
        # Flips and recolors ripple eligibility over a buffer and its parents;
        # the tracked count differences that set, so it must still match a full
        # recompute after any sequence of them.
        for cap in _chain_caps(_chain(12)):
            solver = _primed(_chain(12), cap)
            self.assertEqual(solver._n_eligible, _n_eligible_recomputed(solver))
            for _ in range(50):
                if solver._rng.random() < 0.5:
                    idx = solver._rng.choice(solver._flippable_ops)
                    configs = solver._sources[idx].configs
                    solver._atomic_flip(
                        idx, configs[solver._rng.randrange(len(configs))]
                    )
                else:
                    solver._recolor()
                self.assertEqual(
                    solver._n_eligible, _n_eligible_recomputed(solver), f"cap={cap}"
                )

    def test_a_flip_that_shrinks_a_footprint_into_capacity_raises_the_count(self):
        # B7 is 4096 bytes and does not fit a 2048-byte scratchpad undivided, so
        # it is ineligible at menu index 0 and eligible at index 1 (partition 2).
        # It ends the chain, so no child edge can gate it, and its parent B6 is
        # already out on size (3072 > 2048) either way -- the count moves by
        # exactly the one buffer.
        solver = _primed(_chain(), 2048)
        idx = solver._name_to_idx["B7"]
        self.assertFalse(solver._eligible(idx))
        before = solver._n_eligible
        snap = solver._snapshot()
        solver._atomic_flip(idx, solver._sources[idx].configs[1])
        self.assertTrue(solver._eligible(idx))
        self.assertFalse(solver._eligible(solver._name_to_idx["B6"]))
        self.assertEqual(solver._n_eligible, before + 1)
        self.assertEqual(solver._n_eligible, _n_eligible_recomputed(solver))
        solver._adopt(snap)
        self.assertEqual(solver._n_eligible, before)

    def test_a_graph_with_no_move_left_returns_the_seed(self):
        # Single-entry menus and a roomy capacity: reorder is withdrawn and
        # neither structural move applies, so the cool never starts.
        buffers = _unsplittable_chain()
        solver = _primed(buffers, 1 << 30)
        self.assertEqual(solver._applicable_moves(), [])
        self.assertEqual(solver._choose_move(), "none")

        solver = SaCoOptimizingSolver(copy.deepcopy(buffers), 1 << 30, 128)
        out = solver.plan_layout_and_core_divisions()
        self.assertEqual(solver.best_score, _baseline_score(buffers, 1 << 30))
        self.assertTrue(all(b.address is not None for b in out))

    def test_the_cool_stops_at_the_first_step_with_no_applicable_move(self):
        # Nothing can change the state once no move applies, so the remaining
        # budget is abandoned rather than spent on no-ops.
        solver = _primed(_chain(), _chain_caps(_chain())[-1])
        solver._calibrate_temperature = lambda: 1.0  # type: ignore[method-assign]
        moves = ["flip", "recolor", "none", "flip"]
        solver._choose_move = lambda: moves.pop(0)  # type: ignore[method-assign]
        stepped = []
        real_step = solver._step
        solver._step = lambda name, t, cur: (  # type: ignore[method-assign]
            stepped.append(name),
            real_step(name, t, cur),
        )[1]
        solver._anneal()
        self.assertEqual(stepped, ["flip", "recolor"])
        self.assertEqual(moves, ["flip"])  # the budget's tail went unused


# Snippet run in a subprocess to solve one graph (captured *or* synthetic, chosen
# by CASE) and print its result; used by the cross-process determinism test below.
_SOLVE_SNIPPET = """
import copy, json, math, sys
# Runs as `python -c` with cwd=<repo root>, so this file's own directory is not
# on sys.path the way it is for the test module itself.  Add it explicitly so the
# helpers import by the same bare name used at module level.
sys.path.insert(0, {helper_dir!r})
from cooptimization_capture_loader import load_captures
from synthetic_cooptimization_graphs import synthetic_graphs
from torch_spyre._inductor.optimizer.sa_family import SaCoOptimizingSolver
case = {case!r}
src = load_captures() if case in load_captures() else synthetic_graphs()
g = src[case][0]
cap = max(1, sum(math.ceil(b.size / b.core_divisions[0].output_partition)
                 for b in g.buffers) // 2)
s = SaCoOptimizingSolver(copy.deepcopy(g.buffers), cap, 128)
out = s.plan_layout_and_core_divisions()
print("RESULT " + json.dumps({{
    "chosen": [b.chosen_division for b in out],
    "addr": [b.address for b in out],
    "best": s.best_score,
    "restarts": s.last_solve_stats["restarts"],
    "workers": s.last_solve_stats["workers"],
}}))
"""

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# Where the helper modules live, for the subprocess snippet above.
_HELPER_DIR = os.path.dirname(os.path.abspath(__file__))


def _solve_with_hashseed(hs, case="sdpa", restarts=1, parallel=False):
    """Solve ``case`` in a subprocess with ``PYTHONHASHSEED=hs`` and
    ``restarts`` restarts, set through the environment variables; with
    ``parallel``, on one forked worker per restart."""
    env = dict(
        os.environ,
        PYTHONHASHSEED=str(hs),
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        SPYRE_SA_COOPT_RESTARTS=str(restarts),
        SPYRE_SA_COOPT_PARALLEL="1" if parallel else "0",
    )
    if parallel:
        env["SPYRE_NUM_CPUS"] = str(restarts)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _SOLVE_SNIPPET.format(case=case, helper_dir=_HELPER_DIR),
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=_REPO_ROOT,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT "))
    return json.loads(line[len("RESULT ") :])


class CrossProcessDeterminismTest(TestCase):
    """The CI determinism test done right: solve twice in *separate processes*
    under different ``PYTHONHASHSEED`` values. In-process determinism tests share
    one hash seed and so cannot catch set-iteration-order bugs -- this one can (it
    caught the FirstFit seed nondeterminism)."""

    # ``sdpa`` is the richest captured graph (pins + reductions); ``big_chain`` is
    # the largest synthetic one (many regions / n~48), so between them they stress
    # the most set-ordered decisions (flood order, candidate lists, best-seen ties).
    def test_pythonhashseed_independent(self):
        for case in ("sdpa", "big_chain"):
            base = _solve_with_hashseed(0, case)
            for hs in (1, 2):
                self.assertEqual(
                    _solve_with_hashseed(hs, case), base, f"{case} PYTHONHASHSEED={hs}"
                )

    def test_pythonhashseed_independent_with_restarts(self):
        """The same with three restarts: the winner, and every restart's score,
        are independent of the hash seed too."""
        for case in ("sdpa", "big_chain"):
            base = _solve_with_hashseed(0, case, restarts=3)
            self.assertEqual(len(base["restarts"]), 3, case)
            for hs in (1, 2):
                self.assertEqual(
                    _solve_with_hashseed(hs, case, restarts=3),
                    base,
                    f"{case} PYTHONHASHSEED={hs} restarts=3",
                )

    @unittest.skipUnless(hasattr(os, "fork"), "parallel restarts need os.fork")
    def test_pythonhashseed_independent_with_parallel_restarts(self):
        """The same with the three restarts in forked children: the result
        is the sequential one under every hash seed."""
        for case in ("sdpa", "big_chain"):
            base = _solve_with_hashseed(0, case, restarts=3)
            self.assertEqual(base.pop("workers"), 1, case)
            for hs in (0, 1, 2):
                got = _solve_with_hashseed(hs, case, restarts=3, parallel=True)
                tag = f"{case} PYTHONHASHSEED={hs} restarts=3 parallel"
                self.assertEqual(got.pop("workers"), 3, tag)
                self.assertEqual(got, base, tag)


@unittest.skipUnless(
    _large_captures_enabled(),
    f"large-capture experiments; set {_LARGE_CAPTURES_ENV}=1 to run",
)
class LargeCaptureTest(TestCase):
    """Opt-in (non-CI) coverage over the large 25-100 buffer captures: the engine
    must stay correct on big ``n``. Run with ``SA_COOPT_LARGE_CAPTURES=1``."""

    def test_large_graphs_valid_and_deterministic(self):
        for case, gi, buffers in _large_cases():
            cap = max(1, _seed_footprint(buffers) // 2)

            def run():
                s = SaCoOptimizingSolver(copy.deepcopy(buffers), cap, 128)
                out = s.plan_layout_and_core_divisions()
                return (
                    [b.chosen_division for b in out],
                    [b.address for b in out],
                    s.best_score,
                )

            tag = f"{case}[{gi}]"
            a, b = run(), run()
            self.assertEqual(a, b, f"{tag} nondeterministic")
            s = SaCoOptimizingSolver(copy.deepcopy(buffers), cap, 128)
            out = s.plan_layout_and_core_divisions()
            self.assertLessEqual(s.best_score, _baseline_score(buffers, cap), tag)
            self.assertEqual(_geometry_violations(out, cap, 128), [], tag)


def _score_after_rotate(s, i, j):
    """The objective reached by rotating position ``i`` to ``j``, leaving ``s``
    exactly as it was found."""
    snap = s._snapshot()
    s.packer.rotate(i, j)
    value = s._score()
    s._adopt(snap)  # a fresh snapshot is taken per call, so this transfer is safe
    return value


class ReorderSweepTest(TestCase):
    """The layout-only annealer's best-first reinsertion move, ported to the joint
    objective."""

    def test_probe_walk_leaves_the_packer_consistent(self):
        """The sweep walks the *live* packer and restores from the step snapshot,
        so a bookkeeping slip would show up as incremental state that disagrees
        with a packer rebuilt from scratch on the same permutation."""
        for case, gi, buffers in _all_cases():
            cap = max(1, _seed_footprint(buffers) // 2)
            s = _primed(copy.deepcopy(buffers), cap)
            if len(s._bufs) < 2:
                continue
            cur = s._score()
            for step in range(40):
                cur = s._step_reorder(1000.0, cur)
                tag = f"{case}[{gi}] step={step}"
                # The returned running score must be the state's real score.
                self.assertEqual(cur, s._score(), tag)
                # And the incrementally-maintained placement must match a
                # from-scratch rebuild on the permutation it ended up with.
                sizes = [s._per_core_size(i, s.chosen[i]) for i in range(len(s._bufs))]
                fresh = NativePermutationLayoutSolver(
                    s._lifetime_buffers(sizes),
                    list(s.packer.permutation),
                    s.limit,
                    s.alignment,
                    [s._eligible(i) for i in range(len(s._bufs))],
                )
                self.assertEqual(list(fresh.addresses), list(s.packer.addresses), tag)
                self.assertEqual(fresh.quality(), s.packer.quality(), tag)

    def test_cold_sweep_takes_a_non_worsening_position_when_one_exists(self):
        """At a temperature that accepts nothing uphill, the sweep must accept some
        reinsertion whenever one does not worsen the score, and must leave the
        score untouched when every reachable position is uphill.

        Note it need not land on the *best* position: candidates are ranked by the
        packer's ``quality()`` proxy and the first to clear the Metropolis test
        wins, so a merely-equal position can beat the optimum to it.
        """
        for case, gi, buffers in _all_cases():
            cap = max(1, _seed_footprint(buffers) // 2)
            s = _primed(copy.deepcopy(buffers), cap)
            n = len(s._bufs)
            if n < 2:
                continue
            cur = s._score()
            for step in range(25):
                perm = s.packer.permutation
                allocated = [s.packer.is_fully_allocated(perm[k]) for k in range(n)]
                # Replay the source pick against a clone of the RNG so the brute
                # force below targets the same buffer the step will lift.
                probe_rng = copy.deepcopy(s._rng)
                saved, s._rng = s._rng, probe_rng
                i = s._choose_reinsertion_source(allocated)
                s._rng = saved
                upper = s._sweep_upper_bound(i, allocated)
                brute = [
                    _score_after_rotate(s, i, j) for j in range(upper + 1) if j != i
                ]
                before = cur
                cur = s._step_reorder(1e-12, cur)
                tag = f"{case}[{gi}] step={step} i={i}"
                if brute and min(brute) <= before:
                    self.assertLessEqual(cur, before, tag)
                else:
                    self.assertEqual(cur, before, tag)

    def test_monotonicity_bound_hides_no_better_position(self):
        """The sweep inherits the layout-only annealer's bound: an unallocated
        buffer is only probed up to the last allocated position + 1. Check on real
        graphs that nothing past the bound would have scored better."""
        for case, gi, buffers in _all_cases():
            cap = max(1, _seed_footprint(buffers) // 2)
            s = _primed(copy.deepcopy(buffers), cap)
            n = len(s._bufs)
            if n < 2:
                continue
            cur = s._score()
            for step in range(25):
                perm = s.packer.permutation
                allocated = [s.packer.is_fully_allocated(perm[k]) for k in range(n)]
                for i in range(n):
                    upper = s._sweep_upper_bound(i, allocated)
                    if upper >= n - 1:
                        continue  # unbounded; nothing was skipped
                    inside = min(
                        (
                            _score_after_rotate(s, i, j)
                            for j in range(upper + 1)
                            if j != i
                        ),
                        default=cur,
                    )
                    for j in range(upper + 1, n):
                        self.assertGreaterEqual(
                            _score_after_rotate(s, i, j),
                            inside,
                            f"{case}[{gi}] step={step} i={i} j={j} beat the bound",
                        )
                cur = s._step_reorder(1000.0, cur)


class ForeignParentTest(TestCase):
    """``parents`` naming buffers the solver does not own.

    ``_build_cd_bound_buffers`` assigns ``parents = info["op_inputs"]`` without
    intersecting the solver's buffer set, so graph inputs, constants and extern
    outputs land there on a real compile. This used to assert, which made the
    joint path unusable on 10 of the 11 corpus graphs.
    """

    def test_unowned_parent_is_skipped_not_asserted(self):
        bufs = [
            _cdbuf("A", [], {}),
            _cdbuf("B", ["A", "arg0_1"], {"A": [(1, 1)], "arg0_1": [(1, 1)]}),
        ]
        solver = SaCoOptimizingSolver(bufs, 1 << 30, 128)
        solver._load(solver.encode(None))
        solver._precompute_topology()
        # The owned edge survives; the unowned one leaves no trace behind.
        self.assertEqual(solver._parents_idx[1], {0})
        self.assertEqual(solver._children_idx[0], [1])
        self.assertEqual(set(solver._relations), {(0, 1)})

    def test_graph_with_only_unowned_parents_still_solves(self):
        bufs = [
            _cdbuf("A", ["arg0_1"], {"arg0_1": [(1, 1)]}),
            _cdbuf("B", ["arg1_1"], {"arg1_1": [(2, 2)]}),
        ]
        solver = SaCoOptimizingSolver(bufs, 1 << 30, 128)
        out = solver.plan_layout_and_core_divisions()
        self.assertEqual(len(out), 2)
        self.assertTrue(all(b.chosen_division is not None for b in out))


class MemoryOnlyFallbackTest(TestCase):
    """With no ``cost_expr`` -- built by the caller from a live ``V.graph``,
    see ``CoOptimizingAllocator._solve`` -- the engine falls back to the
    memory-only spill-traffic objective.

    That is the path the whole capture-driven suite above runs on, so it has to be
    the memory-only formula exactly rather than an approximation of it.
    """

    def test_no_cost_expr_means_no_score_fn(self):
        buffers = [_cdbuf("A", [], {}), _cdbuf("B", ["A"], {"A": [(1, 1)]})]
        solver = SaCoOptimizingSolver(buffers, 1 << 30, 128)
        solver.plan_layout_and_core_divisions()
        self.assertIsNone(solver._score_fn)

    def test_fallback_scores_spilled_traffic_over_the_hbm_bandwidth(self):
        # Re-derives the objective from the returned layout, sharing nothing with
        # ``_score`` but the two constants: the differential spill cost of every
        # buffer that missed LX, converted by the HBM bandwidth.
        for case, gi, buffers in _all_cases():
            for cap in _capacities(buffers):
                solver = SaCoOptimizingSolver(copy.deepcopy(buffers), cap, 128)
                out = solver.plan_layout_and_core_divisions()
                traffic = 0
                for b in out:
                    if b.address is not None:
                        continue
                    reads = b.read_count - (1 if b.first_use_is_read else 0)
                    intermediate = b.boundary == BufferType.Intermediate
                    traffic += (reads + (1 if intermediate else 0)) * max(0, b.size)
                self.assertEqual(
                    solver.best_score,
                    utils.to_fixed_us(traffic / utils.hbm_bytes_per_us()),
                    f"{case}[{gi}] cap={cap}",
                )


class CostExprScoringTest(TestCase):
    """``plan_layout_and_core_divisions(cost_expr)`` compiles the caller's
    symbolic cost expression into the per-step scorer (see
    ``SaCoOptimizingSolver._build_score_fn``). ``cost_expr`` is built the same
    way ``CoOptimizingAllocator._solve`` builds it: a sympy expression over
    THESE buffers' own ``sym_is_lx``/``sym_core_divs`` -- so these tests build
    small ones by hand rather than needing a live Inductor graph.
    """

    def test_residency_symbol_drives_the_score(self):
        buffers = [_cdbuf("A", [], {}), _cdbuf("B", ["A"], {"A": [(0, 0)]})]
        solver = SaCoOptimizingSolver(buffers, 1 << 30, 128)
        cost_expr = 1000 * (1 - buffers[1].sym_is_lx)
        solver.plan_layout_and_core_divisions(cost_expr)
        self.assertIsNotNone(solver._score_fn)
        self.assertEqual(
            solver._score_fn(solver.chosen, frozenset()), utils.to_fixed_us(1.0)
        )
        self.assertEqual(solver._score_fn(solver.chosen, frozenset({"B"})), 0)

    def test_core_division_symbol_drives_the_score(self):
        # _div(1)/_div(2)/_div(4) (see _cdbuf) -> sym_cores 1/2/4 at menu index 0/1/2.
        buffers = [_cdbuf("A", [], {})]
        solver = SaCoOptimizingSolver(buffers, 1 << 30, 128)
        cost_expr = buffers[0].sym_cores * 10
        solver.plan_layout_and_core_divisions(cost_expr)
        configs = solver._sources[0].configs
        self.assertEqual(
            solver._score_fn([configs[0]], frozenset()), utils.to_fixed_us(10 / 1000)
        )
        self.assertEqual(
            solver._score_fn([configs[2]], frozenset()), utils.to_fixed_us(40 / 1000)
        )

    def test_tile_count_symbol_drives_the_score(self):
        # A tiled menu candidate declares the buffer's tile-count symbol, and
        # the score binds it from the chosen config's own tiling: ``chosen``
        # holds configs, not menu positions.
        tiled = CoreDivisionAndTiling(
            splits={0: 2}, tiling=TileSpec((TileAxis(host_dim=0, count=4),))
        )
        buffers = [
            _cdbuf("A", [], {}, divisions=[CoreDivisionAndTiling(splits={0: 2}), tiled])
        ]
        solver = SaCoOptimizingSolver(buffers, 1 << 30, 128)
        (sym,) = buffers[0].sym_tile_counts.values()
        solver.plan_layout_and_core_divisions(sym * 10)
        configs = solver._sources[0].configs
        self.assertEqual(
            solver._score_fn([configs[0]], frozenset()), utils.to_fixed_us(10 / 1000)
        )
        self.assertEqual(
            solver._score_fn([configs[1]], frozenset()), utils.to_fixed_us(40 / 1000)
        )

    def test_residency_and_multiple_core_division_symbols_combine(self):
        # A single cost_expr mixing sym_is_lx with more than one sym_core_divs
        # entry (two output-split keys and one reduction-split key) at once --
        # the two tests above each isolate one symbol kind.
        buf = CoreDivisionBuffer(
            name="A",
            size=1024,
            uses=[0, 1],
            first_use_is_read=False,
            in_place_parents=[],
            residency_reason=None,
            core_divisions=[
                CoreDivisionAndTiling(splits={0: 1, 1: 1}),
                CoreDivisionAndTiling(
                    splits={0: 2, 1: 1, 2: 1}, reduction_syms=frozenset({2})
                ),
                CoreDivisionAndTiling(
                    splits={0: 4, 1: 2, 2: 2}, reduction_syms=frozenset({2})
                ),
            ],
            parents=[],
            cd_parent_matches={},
            boundary=BufferType.Intermediate,
        )
        solver = SaCoOptimizingSolver([buf], 1 << 30, 128)
        syms = buf.sym_core_divs
        self.assertEqual(set(syms), {0, 1, 2})
        cost_expr = (
            syms[0] * 10 + syms[1] * 100 + syms[2] * 1000 + 5000 * (1 - buf.sym_is_lx)
        )
        solver.plan_layout_and_core_divisions(cost_expr)
        split_4x2 = [solver._sources[0].configs[2]]
        self.assertEqual(
            solver._score_fn(split_4x2, frozenset()),
            utils.to_fixed_us((4 * 10 + 2 * 100 + 2 * 1000 + 5000) / 1000),
        )
        self.assertEqual(
            solver._score_fn(split_4x2, frozenset({"A"})),
            utils.to_fixed_us((4 * 10 + 2 * 100 + 2 * 1000) / 1000),
        )

    def test_the_tile_count_symbol_drives_the_score(self):
        # The tiling half of the two tests above: a chosen ``TileSpec`` reaches
        # the scorer through the per-axis symbol its buffer declares, and an
        # axis no level cuts values at 1 rather than dropping out.
        buf = _cdbuf("A", [], {})
        buf.division_space = _two_axis_space(tiling=_tiling_space({0: [2, 4], 1: [2]}))
        solver = SaCoOptimizingSolver([buf], 1 << 30, 128)
        syms = buf.sym_tile_counts
        # One per dim the space offers a level on, not one per axis: an axis
        # nothing can tile carries no decision to price.
        self.assertEqual(set(syms), {(0, False), (1, False)})
        cost_expr = syms[0, False] * 10 + syms[1, False] * 100
        solver.plan_layout_and_core_divisions(cost_expr)
        self.assertIsNotNone(solver._score_fn)
        untiled = _config(CoreDivisionAndTiling(splits={_AXIS_0: 2}))
        tiled = _config(CoreDivisionAndTiling(splits={_AXIS_0: 2}, tiling=_TILE_4))
        self.assertEqual(
            solver._score_fn([untiled], frozenset()),
            utils.to_fixed_us((10 + 100) / 1000),
        )
        self.assertEqual(
            solver._score_fn([tiled], frozenset()),
            utils.to_fixed_us((4 * 10 + 100) / 1000),
        )

    def test_the_division_symbol_binds_a_generated_choice_to_its_menu_position(
        self,
    ):
        # A table term over candidates (the relayout price) is indexed by menu
        # position. A generated config carries no ``menu_index``, so it must be
        # resolved by choice; one the menu does not carry (here, any tiled one)
        # has no position and must read as unpriced, never as some entry.
        buf = _cdbuf("A", [], {}, divisions=_TWO_AXIS_MENU)
        buf.division_space = _two_axis_space(tiling=_tiling_space())
        prices = [1000 * (position + 1) for position in range(len(_TWO_AXIS_MENU))]
        cost_expr = RelayoutCharge(1, buf.sym_division, *prices)
        solver = SaCoOptimizingSolver([buf], 1 << 30, 128)
        solver.plan_layout_and_core_divisions(cost_expr)
        self.assertIsNotNone(solver._score_fn)
        source = solver._sources[0]
        on_menu = source.config_for(_axis_div(d0=4, d1=2))
        self.assertIsNone(on_menu.menu_index)
        position = [d.label for d in _TWO_AXIS_MENU].index(on_menu.division.label)
        self.assertEqual(
            solver._score_fn([on_menu], frozenset()),
            utils.to_fixed_us(prices[position] / 1000),
        )
        tiled = source.config_for(
            CoreDivisionAndTiling(splits=dict(on_menu.splits), tiling=_TILE_4)
        )
        self.assertEqual(solver._score_fn([tiled], frozenset()), 0)

    def test_the_padding_symbol_drives_the_score(self):
        # An uneven count runs the last tile into padding (#741 stage 2): the
        # buffer's padding symbol binds to count * ceil(extent / count) less the
        # device extent under the chosen config's tiling, and to 0 where the
        # count divides the range or the axis is untiled.
        buf = _cdbuf("A", [], {})
        buf.division_space = _two_axis_space(tiling=_tiling_space({0: [2, 3]}))
        buf.padded_extents = {0: (10, 10)}
        solver = SaCoOptimizingSolver([buf], 1 << 30, 128)
        (sym,) = buf.sym_paddings.values()
        solver.plan_layout_and_core_divisions(sym * 10)
        self.assertIsNotNone(solver._score_fn)
        expected = {TileSpec(): 0, _tile(2): 0, _tile(3): 2}
        for tiling, extent in expected.items():
            with self.subTest(tiling=tiling):
                config = _config(
                    CoreDivisionAndTiling(splits={_AXIS_0: 2}, tiling=tiling)
                )
                self.assertEqual(
                    solver._score_fn([config], frozenset()),
                    utils.to_fixed_us(extent * 10 / 1000),
                )

    def test_a_space_without_tilings_declares_no_tile_symbol(self):
        # Every engine but this one, and this one with auto_coarse_tiling off.
        plain = _cdbuf("A", [], {})
        self.assertEqual(plain.sym_tile_counts, {})
        plain.division_space = _two_axis_space()
        self.assertEqual(plain.sym_tile_counts, {})

    def test_unrecognized_free_symbol_falls_back_to_memory_only(self):
        # A dynamic-shape symbol (or anything else the allocator's build could
        # have left in) that isn't one of these buffers' own symbols must not
        # be silently ignored or crash -- it disqualifies the whole expression.
        buffers = [_cdbuf("A", [], {})]
        solver = SaCoOptimizingSolver(buffers, 1 << 30, 128)
        cost_expr = sympy.Symbol("mystery_shape_var")
        solver.plan_layout_and_core_divisions(cost_expr)
        self.assertIsNone(solver._score_fn)


def _config(division, menu_index=0):
    """A config for ``division``, built the way the engine builds one."""
    return DivisionConfig(division, menu_index)


class CanonicalKeyTest(TestCase):
    """The key is a config's identity: hashable, order-free, and total over the
    three things that make a division a different choice (output splits,
    reduction splits, tiling). Everything downstream that dedups or memoizes a
    *generated* config leans on that."""

    def test_key_ignores_dict_order(self):
        a = CoreDivisionAndTiling(splits={0: 2, 1: 4})
        b = CoreDivisionAndTiling(splits={1: 4, 0: 2})
        self.assertEqual(_canonical_key(a), _canonical_key(b))
        self.assertEqual(_config(a), _config(b, menu_index=3))

    def test_the_key_is_derived_not_supplied(self):
        # The constructor takes no key, so a config's key cannot disagree with
        # the config it identifies -- what dedup and memoization rest on.
        division = CoreDivisionAndTiling(
            splits={0: 4, 1: 2}, reduction_syms=frozenset([1])
        )
        self.assertEqual(DivisionConfig(division, 0).key, _canonical_key(division))

    def test_each_way_a_division_can_differ_changes_the_key(self):
        base = CoreDivisionAndTiling(splits={0: 2})
        others = {
            "output factor": CoreDivisionAndTiling(splits={0: 4}),
            "output axis": CoreDivisionAndTiling(splits={1: 2}),
            "extra output axis": CoreDivisionAndTiling(splits={0: 2, 1: 2}),
            "reduction split": CoreDivisionAndTiling(
                splits={0: 2, 1: 2}, reduction_syms=frozenset([1])
            ),
            "tiling": CoreDivisionAndTiling(
                splits={0: 2}, tiling=TileSpec((TileAxis(host_dim=0, count=4),))
            ),
        }
        for what, other in others.items():
            self.assertNotEqual(_canonical_key(base), _canonical_key(other), what)
            self.assertNotEqual(_config(base), _config(other), what)

    def test_equality_is_the_key_not_the_menu_position(self):
        # A generated config with no menu behind it must still compare equal to
        # the menu entry making the same choice -- that is what lets a generator
        # replace an enumerator without every consumer noticing.
        division = CoreDivisionAndTiling(splits={0: 2})
        self.assertEqual(_config(division, menu_index=0), _config(division, 7))
        self.assertEqual(hash(_config(division, 0)), hash(_config(division, 7)))
        self.assertNotEqual(_config(division), object())


class ConfigStateTest(TestCase):
    """``chosen[i]`` holds a config whose ``menu_index`` has to keep agreeing
    with the menu the allocator will re-index."""

    def test_state_holds_configs_that_carry_their_menu_entry(self):
        for case, gi, buffers in _all_cases_incl_synthetic():
            solver = _primed(copy.deepcopy(buffers), _seed_footprint(buffers))
            for i, (config, buf) in enumerate(zip(solver.chosen, solver._bufs)):
                self.assertIs(
                    config.division,
                    buf.core_divisions[config.menu_index],
                    f"{case}[{gi}] buffer {i}",
                )

    def test_seed_is_the_first_candidate(self):
        for case, gi, buffers in _all_cases_incl_synthetic():
            solver = _primed(copy.deepcopy(buffers), _seed_footprint(buffers))
            self.assertEqual(
                [config.menu_index for config in solver.chosen],
                [0] * len(buffers),
                f"{case}[{gi}]",
            )

    def test_write_back_reports_the_position_of_the_config_it_ended_on(self):
        # The allocator re-indexes ``core_divisions`` with ``chosen_division``
        # (``allocator.py``), so the written index has to name the division the
        # engine actually settled on -- not merely be in range.
        for case, gi, buffers in _all_cases():
            solver = SaCoOptimizingSolver(
                copy.deepcopy(buffers), max(1, _seed_footprint(buffers) // 2), 128
            )
            solved = solver.plan_layout_and_core_divisions()
            for buf, config in zip(solved, solver.chosen):
                self.assertIs(
                    buf.core_divisions[buf.chosen_division],
                    config.division,
                    f"{case}[{gi}] {buf.name}",
                )

    def test_a_repeated_split_map_stays_a_menu_entry_of_its_own(self):
        # A menu that carries one split map twice is a clone's: its entries are
        # synthesized one per consumer, out of that consumer's own iteration
        # symbols, and deduplicated by physical partition -- and Inductor's
        # symbols are positional, so two consumers indexing the buffer
        # differently can commit the same map. Both entries are choices.
        buf = _cdbuf("A", [], {})
        buf.core_divisions = [_div(1), _div(2), _div(2)]
        solver = SaCoOptimizingSolver([buf], 1 << 30, 128)
        solver._load(solver.encode(None))
        solver._precompute_topology()
        configs = solver._sources[0].configs
        self.assertEqual([config.menu_index for config in configs], [0, 1, 2])
        self.assertEqual(len({config.key for config in configs}), 3)
        # The split map is still the identity of the position that owns it, so a
        # generated config, which is keyed by one, meets the entry it names.
        self.assertEqual(configs[1].key, _canonical_key(configs[1].division))
        self.assertEqual(solver._known_menu_position(0, configs[2]), 2)


def _axis_div(**factors):
    """A division over the two named axes ``d0`` / ``d1``, factor 1 dropped."""
    axes = {"d0": _AXIS_0, "d1": _AXIS_1}
    return CoreDivisionAndTiling(
        splits={axes[name]: f for name, f in factors.items() if f > 1}
    )


_AXIS_0 = sympy.Symbol("d0", integer=True, positive=True)
_AXIS_1 = sympy.Symbol("d1", integer=True, positive=True)
# The cross product over two axes, as an enumeration would emit it.
_TWO_AXIS_MENU = [
    _axis_div(d0=first, d1=second) for first in (1, 2, 4) for second in (1, 2)
]


def _two_axis_space(legal=None, tiling=None):
    return mock_op_split_space(
        {_AXIS_0: [1, 2, 4], _AXIS_1: [1, 2]},
        {_AXIS_0, _AXIS_1},
        legal=legal,
        tiling=tiling,
    )


def _tiling_space(output_counts=None):
    """A tiling space over stated per-dim counts. Which counts are *legal* is
    ``TilingSpace``'s business and is tested in ``test_enumerate_tilings.py``;
    here they only have to be some counts."""
    return TilingSpace(
        max_dims=2,
        output_counts={0: [2, 4]} if output_counts is None else output_counts,
    )


class DivisionSourceTest(TestCase):
    """Where a buffer's candidate divisions come from, and what one move
    reaches: the two sources have to answer alike, since which one a buffer
    gets is the allocator's choice and not the search's."""

    def test_both_sources_offer_the_same_one_axis_moves(self):
        menu = _primed(
            [_cdbuf("A", [], {}, divisions=_TWO_AXIS_MENU)], 1 << 30
        )._sources[0]
        generated = _GeneratedDivisions(_two_axis_space(), menu.seed())
        for config in menu.configs:
            self.assertEqual(
                {c.key for c in generated.neighbours(config)},
                {c.key for c in menu.neighbours(config)},
                config.division.label,
            )
        # Non-vacuity: a move alphabet reaching the whole menu from anywhere
        # would not be a one-axis one.
        self.assertLess(len(menu.neighbours(menu.seed())), len(_TWO_AXIS_MENU) - 1)

    def test_one_axis_apart_counts_the_dropped_factor_of_one(self):
        # ``{d0: 2}`` and ``{d0: 2, d1: 2}`` differ in one axis even though one
        # map has an entry the other has not.
        self.assertTrue(_one_axis_apart(_axis_div(d0=2), _axis_div(d0=2, d1=2)))
        self.assertTrue(_one_axis_apart(_axis_div(), _axis_div(d1=2)))
        self.assertFalse(_one_axis_apart(_axis_div(d0=2), _axis_div(d0=4, d1=2)))
        self.assertFalse(_one_axis_apart(_axis_div(d0=2), _axis_div(d0=2)))

    def test_a_source_with_nothing_to_offer_is_filtered_out_statically(self):
        pinned = _cdbuf("A", [], {}, divisions=[_axis_div()])
        solver = _primed(
            [pinned, _cdbuf("B", [], {}, divisions=_TWO_AXIS_MENU)], 1 << 30
        )
        self.assertEqual(solver._flippable(), [1])
        self.assertEqual(solver._anchor_candidates, [1])
        # And the generated side agrees: a single-factor domain cannot move.
        frozen = _GeneratedDivisions(
            mock_op_split_space({_AXIS_0: [1]}, {_AXIS_0}), solver._sources[0].seed()
        )
        self.assertFalse(frozen.can_move())
        self.assertFalse(frozen.can_split())
        self.assertTrue(
            _GeneratedDivisions(
                _two_axis_space(), solver._sources[1].seed()
            ).can_split()
        )

    def test_a_recolor_anchor_splits_and_reaches_past_one_axis(self):
        """Recolor is the long-range move: its anchor is drawn from the whole
        space, not from the one-axis neighbours a flip takes."""
        menu = _primed(
            [_cdbuf("A", [], {}, divisions=_TWO_AXIS_MENU)], 1 << 30
        )._sources[0]
        generated = _GeneratedDivisions(_two_axis_space(), menu.seed())
        rng = rnd.Random(0)
        for source in (menu, generated):
            drawn = [source.anchor(source.seed(), rng) for _ in range(60)]
            labels = {c.division.label for c in drawn if c is not None}
            self.assertNotIn(_axis_div().label, labels, "an anchor never unsplits")
            # Both scales are reachable from the unsplit seed: one axis-step,
            # and a division two axis-steps away that no flip could reach.
            self.assertIn(_axis_div(d0=2).label, labels)
            self.assertIn(_axis_div(d0=4, d1=2).label, labels)
        # A generated draw that comes out unsplit is a no-op step, not an
        # unsplitting anchor.
        self.assertTrue(
            any(generated.anchor(generated.seed(), rng) is None for _ in range(60))
        )
        # An op with no splitting division to draw offers no anchor.
        frozen = _primed([_cdbuf("A", [], {}, divisions=[_axis_div()])], 1 << 30)
        self.assertIsNone(frozen._sources[0].anchor(frozen.chosen[0], rng))


_TILE_2 = TileSpec((TileAxis(host_dim=0, count=2),))
_TILE_4 = TileSpec((TileAxis(host_dim=0, count=4),))


def _tile(count):
    """One output level of ``count`` tiles on host dim 0."""
    return TileSpec((TileAxis(host_dim=0, count=count),))


class TilingBoundaryResidencyTest(TestCase):
    """``SaCoOptimizingSolver._read_across_a_tiling_boundary``."""

    def _pair(self, parent_tiling=TileSpec(), child_tiling=TileSpec()):
        parent = _cdbuf("P", [], {}, divisions=_TWO_AXIS_MENU)
        child = _cdbuf("C", ["P"], {"P": [(0, 0)]}, divisions=_TWO_AXIS_MENU)
        for buf in (parent, child):
            buf.division_space = _two_axis_space(tiling=_tiling_space())
        solver = _primed([parent, child], 1 << 30)
        solver.chosen[0] = _config(CoreDivisionAndTiling(tiling=parent_tiling))
        solver.chosen[1] = _config(CoreDivisionAndTiling(tiling=child_tiling))
        return solver

    def test_an_untiled_producer_read_by_a_tiled_consumer_is_refused(self):
        solver = self._pair(child_tiling=_TILE_2)
        self.assertTrue(solver._read_across_a_tiling_boundary(0, solver.chosen[0]))
        self.assertFalse(solver._eligible(0))

    def test_an_untiled_pair_is_untouched(self):
        solver = self._pair()
        self.assertFalse(solver._read_across_a_tiling_boundary(0, solver.chosen[0]))
        self.assertTrue(solver._eligible(0))

    def test_a_tiled_producer_keeps_its_residency(self):
        for child_tiling in (_TILE_2, _TILE_4, TileSpec()):
            solver = self._pair(parent_tiling=_TILE_2, child_tiling=child_tiling)
            self.assertFalse(
                solver._read_across_a_tiling_boundary(0, solver.chosen[0]),
                child_tiling.label,
            )

    def test_the_consumer_side_is_not_refused(self):
        # The gate is about being *read* across the boundary, not about reading
        # across it: the tiled consumer's own output is per-tile scratch.
        solver = self._pair(child_tiling=_TILE_2)
        self.assertFalse(solver._read_across_a_tiling_boundary(1, solver.chosen[1]))


def _menu_seed():
    """The seed config a menu source hands over -- unsplit and untiled, which
    is where every search starts."""
    return (
        _primed([_cdbuf("A", [], {}, divisions=_TWO_AXIS_MENU)], 1 << 30)
        ._sources[0]
        .seed()
    )


class TilingInTheConfigTest(TestCase):
    """A coarse tiling is part of the division the search moves on: it changes
    the footprint the packer sees, it is a move of its own, and a search
    handed no tiling space behaves exactly as one that never had the field."""

    def test_a_tiling_shrinks_the_per_core_footprint(self):
        """The whole payoff channel. Every tiling-sensitive term in the cost
        model is a derate bounded by 1.0, so a tiling can only pay by bringing
        this under the capacity gate and being repaid in freed traffic."""
        buf = _cdbuf("A", [], {}, divisions=_TWO_AXIS_MENU)  # size 1024
        solver = _primed([buf], 1 << 30)
        space = _two_axis_space(tiling=_tiling_space())
        source = _GeneratedDivisions(space, solver._sources[0].seed())
        untiled = source.config_for(space.division({_AXIS_0: 2}))
        tiled = source.config_for(space.division({_AXIS_0: 2}, _TILE_4))
        self.assertEqual(solver._per_core_size(0, untiled), 512)
        self.assertEqual(solver._per_core_size(0, tiled), 128)
        # And the two are different *choices*, not one division seen twice.
        self.assertNotEqual(untiled, tiled)

    def test_an_uneven_tiling_takes_its_footprint_from_the_tile_size(self):
        """An uneven count's tiles are ``ceil(extent / count)`` long (#741
        stage 2), so ``size / count`` would understate the footprint: the
        packer sees the predicted tile (``tile_sizes``) over the partition."""
        buf = _cdbuf("A", [], {}, divisions=_TWO_AXIS_MENU)  # size 1024
        buf.tile_sizes = {_tile(3): 400}
        solver = _primed([buf], 1 << 30)
        space = _two_axis_space(tiling=_tiling_space({0: [3]}))
        source = _GeneratedDivisions(space, solver._sources[0].seed())
        tiled = source.config_for(space.division({_AXIS_0: 2}, _tile(3)))
        self.assertEqual(solver._per_core_size(0, tiled), 200)

    def test_the_flip_alphabet_gains_the_tile_levels(self):
        space = _two_axis_space(tiling=_tiling_space())
        source = _GeneratedDivisions(space, _menu_seed())
        seed = source.config_for(space.division({_AXIS_0: 2}))
        moves = source.neighbours(seed)
        self.assertEqual(
            {config.tiling for config in moves}, {TileSpec(), _TILE_2, _TILE_4}
        )

    def test_no_tiling_space_offers_no_tiling_and_draws_no_randomness(self):
        """The gate, from inside: handed no tiling space, the search has to
        run the trajectory it ran before the field existed -- same moves, same
        draws. That is what every engine but the SA co-optimizer sees."""
        plain = _GeneratedDivisions(_two_axis_space(), _menu_seed())
        seed = plain.config_for(_axis_div(d0=2))
        left, right = rnd.Random(0), rnd.Random(0)
        for _ in range(20):
            plain.anchor(seed, left)
            # One shuffle of the axes, one draw per axis, and nothing else.
            domains = [[1, 2, 4], [1, 2]]
            right.shuffle(domains)
            for domain in domains:
                right.choice(domain)
        self.assertEqual(left.random(), right.random())

    def test_a_recolor_anchor_draws_a_tiling_and_can_leave_it_untiled(self):
        """Long-range in the tiling dimension too, and undividing has to stay
        reachable or a region can never be untiled again."""
        space = _two_axis_space(tiling=_tiling_space())
        source = _GeneratedDivisions(space, _menu_seed())
        rng = rnd.Random(0)
        seed = source.config_for(_axis_div(d0=2))
        drawn = {
            anchor.tiling
            for _ in range(80)
            if (anchor := source.anchor(seed, rng)) is not None
        }
        self.assertEqual(drawn, {TileSpec(), _TILE_2, _TILE_4})

    def test_an_anchor_keeps_no_tiling_whose_splits_are_illegal_untiled(self):
        """Splits legal under a tiling need not be legal untiled: where the
        drawn tiling takes not even all-ones and the incoming splits are legal
        only under their own tiling, there is no anchor."""
        space = _two_axis_space(tiling=_tiling_space())
        source = _GeneratedDivisions(space, _menu_seed())
        tiled = source.config_for(space.division({_AXIS_0: 2}, _TILE_2))
        with (
            mock.patch.object(
                space, "admits", side_effect=lambda splits, tiling: tiling == _TILE_2
            ),
            mock.patch.object(source, "_draw_tiling", return_value=_TILE_4),
        ):
            self.assertIsNone(source.anchor(tiled, rnd.Random(0)))

    def test_an_anchor_draws_from_the_tilings_own_domain(self):
        """A tiling's per-tile frame computes its own span floors, so its
        domain can hold a factor below the untiled floor. The anchor redraws
        from the kept tiling's domain, or that split is never proposed."""
        # Untiled, axis 0 has a span floor of 4; the tiling lowers it to 2.
        space = mock_op_split_space(
            {_AXIS_0: [4], _AXIS_1: [1, 2]},
            {_AXIS_0, _AXIS_1},
            tiling=_tiling_space(),
        )
        untiled = space.context
        tiled = mock.MagicMock()
        tiled.axes = untiled.axes
        tiled.is_legal.side_effect = lambda splits: True
        tiled.factor_domain.side_effect = {_AXIS_0: [2, 4], _AXIS_1: [1, 2]}.get
        space._context = lambda tiling: untiled if tiling.is_untiled else tiled
        source = _GeneratedDivisions(space, _menu_seed())
        seed = source.config_for(space.division({_AXIS_0: 4}))
        rng = rnd.Random(0)
        with mock.patch.object(source, "_draw_tiling", return_value=_TILE_2):
            anchors = [source.anchor(seed, rng) for _ in range(40)]
        self.assertNotIn(None, anchors)
        self.assertEqual({anchor.division.tiling for anchor in anchors}, {_TILE_2})
        # 2 lies below the untiled floor and is only in the tiled domain.
        self.assertEqual(
            {anchor.division.splits.get(_AXIS_0, 1) for anchor in anchors}, {2, 4}
        )


class GeneratedWriteBackTest(TestCase):
    """A generated division carries no menu position, so the write-back is
    where it is given one -- the allocator's contract, unchanged."""

    def test_a_generated_choice_the_menu_carries_resolves_to_its_position(self):
        buf = _cdbuf("A", [], {}, divisions=_TWO_AXIS_MENU)
        buf.division_space = _two_axis_space()
        solver = _primed([buf], 1 << 30)
        source = solver._sources[0]
        self.assertIsInstance(source, _GeneratedDivisions)
        config = source.config_for(_axis_div(d0=4, d1=2))
        self.assertIsNone(config.menu_index)
        solver.chosen = [config]
        _write_back(solver)
        self.assertEqual(len(buf.core_divisions), len(_TWO_AXIS_MENU))
        self.assertEqual(
            buf.core_divisions[buf.chosen_division].label,
            _axis_div(d0=4, d1=2).label,
        )

    def test_a_tiled_division_is_appended_and_not_deduped_against_its_twin(self):
        """Stage 3's common path, not a corner case: ``_canonical_key`` carries
        the tiling and no enumerated entry carries one, so *every* tiled config
        takes the append branch -- including one whose splits the menu already
        has."""
        buf = _cdbuf("A", [], {}, divisions=_TWO_AXIS_MENU)
        buf.division_space = _two_axis_space(tiling=_tiling_space())
        solver = _primed([buf], 1 << 30)
        twin = _axis_div(d0=4, d1=2)
        self.assertIn(twin.label, [d.label for d in _TWO_AXIS_MENU])
        tiled = CoreDivisionAndTiling(splits=dict(twin.splits), tiling=_TILE_4)
        solver.chosen = [solver._sources[0].config_for(tiled)]
        _write_back(solver)
        self.assertEqual(len(buf.core_divisions), len(_TWO_AXIS_MENU) + 1)
        self.assertEqual(buf.chosen_division, len(_TWO_AXIS_MENU))
        chosen = buf.core_divisions[buf.chosen_division]
        self.assertEqual(chosen.tiling, _TILE_4)
        self.assertEqual(chosen.output_splits, twin.output_splits)

    def test_a_division_the_menu_does_not_carry_is_registered(self):
        # What a truncated menu leaves.
        buf = _cdbuf("A", [], {}, divisions=[_axis_div(), _axis_div(d0=2)])
        buf.division_space = _two_axis_space()
        solver = _primed([buf], 1 << 30)
        config = solver._sources[0].config_for(_axis_div(d0=4, d1=2))
        solver.chosen = [config]
        _write_back(solver)
        self.assertEqual(buf.chosen_division, 2)
        self.assertEqual(buf.core_divisions[2].label, _axis_div(d0=4, d1=2).label)


class EdgeRelationTest(TestCase):
    """The edge relation the residency gate and the recolor flood ask."""

    @staticmethod
    def _pair_graph(matches, spaces=False, edge=None):
        parent = _cdbuf("P", [], {}, divisions=_TWO_AXIS_MENU)
        child = _cdbuf("C", ["P"], {"P": matches}, divisions=_TWO_AXIS_MENU)
        if spaces:
            parent.division_space = _two_axis_space()
            child.division_space = _two_axis_space()
        if edge is not None:
            child.residency_edges = {"P": edge}
        return _primed([parent, child], 1 << 30)

    def test_a_pair_does_not_spread_across_a_repeated_split_map(self):
        # Two menu entries carrying one split map are two entries -- a clone's
        # are synthesized per consumer, so a shared map is not a shared slicing.
        # The projection is onto keys and keeps no position, so it has to keep
        # the two apart: a pair naming the later entry must leave the earlier
        # one incompatible, which is the physical check the pair stands for.
        divisions = [_axis_div(), _axis_div(d0=2), _axis_div(d0=2)]
        parent = _cdbuf("P", [], {}, divisions=divisions)
        child = _cdbuf("C", ["P"], {"P": [(2, 2)]}, divisions=divisions)
        solver = _primed([parent, child], 1 << 30)
        relation = solver._relations[(0, 1)]
        parent_configs = solver._sources[0].configs
        self.assertEqual(len(parent_configs), 3, "the repeated entries merged")
        checked, unchecked = parent_configs[2], parent_configs[1]
        child_checked = solver._sources[1].configs[2]
        self.assertNotEqual(checked, unchecked)
        self.assertTrue(relation.compatible(checked, child_checked))
        self.assertFalse(relation.compatible(unchecked, child_checked))
        self.assertEqual(relation.child_for(checked), child_checked)
        self.assertIsNone(relation.child_for(unchecked))

    def test_the_table_serves_a_generated_config(self):
        """The reason a graph where only some ops generate is not a mixture of
        two answers: a generated division is one the enumeration would have
        carried, so the table knows its key."""
        solver = self._pair_graph([(1, 1)])
        relation = solver._relations[(0, 1)]
        generated = _GeneratedDivisions(
            _two_axis_space(), solver._sources[0].seed()
        ).config_for(_TWO_AXIS_MENU[1])
        self.assertIsNone(generated.menu_index)
        self.assertTrue(relation.compatible(generated, solver._sources[1].configs[1]))

    def test_the_table_relation_reads_only_untiled_entries(self):
        """A CP-SAT menu carries tiled entries too. The table answers for a
        tiled config through its untiled twin, so a pair naming a tiled entry
        is not projected: it would vouch for the twin."""
        tiled = _config(
            CoreDivisionAndTiling({_AXIS_0: 2}, tiling=_TILE_2), menu_index=1
        )
        parent = _MenuDivisions([_config(_axis_div(), menu_index=0), tiled], {})
        child = _MenuDivisions(
            [
                _config(_axis_div(), menu_index=0),
                _config(_axis_div(d0=2), menu_index=1),
            ],
            {},
        )
        relation = _table_relation([(0, 0), (1, 1)], parent, child)
        self.assertTrue(relation.compatible(parent.configs[0], child.configs[0]))
        self.assertFalse(relation.compatible(tiled, child.configs[1]))
        self.assertIsNone(relation.child_for(tiled))

    def test_the_view_relation_is_taken_only_where_both_ends_generate(self):
        edge = mock.MagicMock()
        self.assertIsInstance(
            self._pair_graph([], spaces=True, edge=edge)._relations[(0, 1)],
            _ViewRelation,
        )
        for kwargs in ({"spaces": True}, {"edge": edge}, {}):
            self.assertIsInstance(
                self._pair_graph([], **kwargs)._relations[(0, 1)],
                _TableRelation,
            )

    def test_the_view_relation_asks_the_edge_once_per_choice(self):
        parent_source = _GeneratedDivisions(
            _two_axis_space(), _config(_axis_div(), menu_index=0)
        )
        child_source = _GeneratedDivisions(
            _two_axis_space(), _config(_axis_div(), menu_index=0)
        )
        edge = mock.MagicMock()
        edge.consumer_division_for.return_value = _axis_div(d0=2)
        edge.parent_division_for.return_value = None
        edge.compatible.return_value = True
        relation = _ViewRelation(edge, parent_source, child_source)
        parent = parent_source.config_for(_axis_div(d0=2))
        for _ in range(3):
            child = relation.child_for(parent)
            self.assertTrue(relation.compatible(parent, child))
            self.assertIsNone(relation.parent_for(parent))
        self.assertEqual(child.division.label, _axis_div(d0=2).label)
        self.assertIsNone(child.menu_index)
        self.assertEqual(edge.consumer_division_for.call_count, 1)
        self.assertEqual(edge.parent_division_for.call_count, 1)
        self.assertEqual(edge.compatible.call_count, 1)

    def test_the_table_answers_a_tiled_config_as_it_answers_its_untiled_twin(self):
        """A per-core view is a function of the splits alone, so a tiling
        cannot change an edge's verdict -- and every table entry is untiled,
        so the table has to be asked on the split half or it would silently
        gate every tiled config out of LX."""
        solver = self._pair_graph([(1, 1)])
        relation = solver._relations[(0, 1)]
        space = _two_axis_space(tiling=_tiling_space())
        source = _GeneratedDivisions(space, solver._sources[0].seed())
        # Menu position 1 on both sides -- the pair the table carries.
        untiled = source.config_for(space.division({_AXIS_1: 2}))
        tiled = source.config_for(space.division({_AXIS_1: 2}, _TILE_4))
        child = solver._sources[1].configs[1]
        self.assertTrue(relation.compatible(untiled, child))
        self.assertTrue(relation.compatible(tiled, child))
        # What it cannot do is carry the tiling: the far side is a menu entry.
        self.assertTrue(relation.child_for(tiled).tiling.is_untiled)

    def test_the_view_relation_carries_the_tiling_across_the_edge(self):
        """``child_for`` passes the edge's division through, tiling included."""
        space = _two_axis_space(tiling=_tiling_space())
        parent_source = _GeneratedDivisions(space, _config(_axis_div(), menu_index=0))
        child_source = _GeneratedDivisions(space, _config(_axis_div(), menu_index=0))
        edge = mock.MagicMock()
        edge.consumer_division_for.side_effect = (
            lambda division, _space: CoreDivisionAndTiling(
                splits=dict(division.splits),
                reduction_syms=division.reduction_syms,
                tiling=division.tiling,
            )
        )
        relation = _ViewRelation(edge, parent_source, child_source)
        parent = parent_source.config_for(space.division({_AXIS_0: 2}, _TILE_4))
        self.assertEqual(relation.child_for(parent).tiling, _TILE_4)


class MoveAlphabetTest(TestCase):
    """A flip proposes one axis's factor, one step."""

    def test_a_flip_lands_on_a_one_axis_neighbour(self):
        solver = _primed(
            [
                _cdbuf("A", [], {}, divisions=_TWO_AXIS_MENU),
                _cdbuf("B", [], {}, divisions=_TWO_AXIS_MENU),
            ],
            1 << 30,
        )
        seen = set()
        for _ in range(40):
            before = list(solver.chosen)
            solver._execute_move("flip")
            moved = [i for i in range(2) if solver.chosen[i].key != before[i].key]
            self.assertLessEqual(len(moved), 1)
            for i in moved:
                self.assertTrue(
                    _one_axis_apart(solver.chosen[i].division, before[i].division),
                    f"{before[i].division.label} -> {solver.chosen[i].division.label}",
                )
                seen.add(solver.chosen[i].key)
        self.assertGreater(len(seen), 1, "no flip changed a division")

    def test_a_flip_with_no_neighbour_left_is_a_no_op(self):
        # Legal only at the extremes, so the seed has no one-axis move at all:
        # the move is skipped rather than made illegal or forced.
        buf = _cdbuf("A", [], {}, divisions=_TWO_AXIS_MENU)
        buf.division_space = _two_axis_space(
            legal=lambda splits: splits[_AXIS_0] * splits[_AXIS_1] in (1, 8)
        )
        solver = _primed([buf], 1 << 30)
        self.assertEqual(solver._flippable_ops, [0])
        self.assertEqual(solver._sources[0].neighbours(solver.chosen[0]), [])
        before = list(solver.chosen)
        solver._execute_move("flip")
        self.assertEqual(solver.chosen, before)


class TestCoarseTilingIsGatedOnTheFlag(TestCase):
    """Only the annealer may choose a coarse tiling, and only with
    ``auto_coarse_tiling`` on."""

    @staticmethod
    def _allocator(layout_planning):
        return allocator_module.CoOptimizingAllocator(
            layout_planning=layout_planning, size=1
        )

    def test_only_the_annealer_is_offered_them_and_only_with_the_flag_on(self):
        """Only a search that generates divisions can carry a ``TileSpec``:
        CP-SAT chooses tilings too, but off the menu."""
        from torch_spyre._inductor.optimizer.ortools_family import (
            OrToolsFamily,
        )

        for flag in (False, True):
            with (
                self.subTest(auto_coarse_tiling=flag),
                mock.patch.object(ts_config, "auto_coarse_tiling", flag),
            ):
                self.assertEqual(
                    self._allocator(SaCoOptimizingSolver)._solver_chooses_tilings,
                    flag,
                )
                self.assertFalse(self._allocator(OrToolsFamily)._solver_chooses_tilings)


def _run_buffer(name, position, space=None):
    """A two-axis buffer that sits at a stated operation position, so it can be
    part of a coarse-tiling run."""
    buf = _cdbuf(name, [], {}, divisions=_TWO_AXIS_MENU)
    buf.uses = [position, position + 1]
    buf.op_position = position
    buf.division_space = space
    return buf


def _run_solver(names, untiled=(), parents=None):
    """A primed solver over ``names`` at consecutive operation positions, each
    with a tiling space unless named in ``untiled``; ``parents`` maps a name to
    the producers it reads. A ``None`` name leaves its position to an operation
    with no buffer."""
    bufs = []
    for position, name in enumerate(names):
        if name is None:
            continue
        buf = _run_buffer(
            name,
            position,
            _two_axis_space(tiling=None if name in untiled else _tiling_space()),
        )
        buf.parents = list((parents or {}).get(name, ()))
        bufs.append(buf)
    return _primed(bufs, 1 << 30)


def _tiled(solver, idx, tiling=_TILE_4):
    """Buffer ``idx``'s current splits under ``tiling``."""
    return solver._sources[idx].retiled(solver.chosen[idx], tiling)


class ContiguousTilingRunTest(TestCase):
    """A tiling group is a contiguous run of the operation list, because that is
    what ``derive_tiling_groups`` forms and what ``_validate_contiguous``
    demands. Both structural moves write their tilings as contiguous stretches
    of runs."""

    def test_a_run_is_the_maximal_stretch_agreeing_on_the_tiling(self):
        solver = _run_solver("ABC")
        self.assertEqual(solver._run_bounds(0), (0, 2))  # all untiled: one run
        solver.chosen[1] = _tiled(solver, 1)
        self.assertEqual(solver._run_bounds(1), (1, 1))
        self.assertEqual(solver._run_bounds(0), (0, 0))
        self.assertEqual(solver._run_bounds(2), (2, 2))
        solver.chosen[0] = _tiled(solver, 0)
        self.assertEqual(solver._run_bounds(0), (0, 1))

    def test_an_operation_with_no_buffer_breaks_a_run(self):
        # Position 1 belongs to an operation the solver does not own -- nothing
        # can carry a tiling to it, so it is untiled and the run stops there.
        solver = _run_solver(["A", None, "C"])
        solver.chosen[0] = _tiled(solver, 0)
        solver.chosen[1] = _tiled(solver, 1)
        self.assertEqual(solver._run_bounds(0), (0, 0))
        self.assertEqual(solver._run_bounds(2), (2, 2))

    def test_the_trim_strips_a_tiling_the_anchors_run_does_not_reach(self):
        solver = _run_solver("ABC")
        # What a flood over the residency relation can produce: A and C tiled,
        # B (between them) left alone: two groups at apply time.
        assignment = {0: _tiled(solver, 0), 2: _tiled(solver, 2)}
        trimmed = solver._trim_tilings_to_anchor_run(0, assignment)
        self.assertEqual(trimmed[0].tiling, _TILE_4)
        self.assertTrue(trimmed[2].tiling.is_untiled)
        # The splits are the flood's business and are left exactly as they were.
        self.assertEqual(trimmed[2].splits, assignment[2].splits)

    def test_a_buffer_with_no_operation_position_may_hold_no_tiling(self):
        # An input clone, or any buffer built without operation order: it is in
        # no run, so nothing can establish that a group containing it is
        # contiguous, and declining is the safe direction.
        buf = _cdbuf("A", [], {}, divisions=_TWO_AXIS_MENU)
        buf.division_space = _two_axis_space(tiling=_tiling_space())
        solver = _primed([buf], 1 << 30)
        self.assertIsNone(solver._position_of[0])
        assignment = {0: _tiled(solver, 0)}
        self.assertTrue(
            solver._trim_tilings_to_anchor_run(0, assignment)[0].tiling.is_untiled
        )

    def test_a_boundary_flip_respecs_one_whole_side_of_the_run(self):
        solver = _run_solver("ABCD")
        solver._retile_boundary(1, _tiled(solver, 1))
        tiled = [i for i in range(4) if not solver.chosen[i].tiling.is_untiled]
        # Whichever side was drawn, it is a contiguous stretch containing the
        # drawn op and reaching one end of its run -- A..H or H..Z.
        self.assertIn(tiled, ([0, 1], [1, 2, 3]))

    def test_a_boundary_flip_truncates_at_an_op_that_refuses_the_tiling(self):
        # C has no tiling space, so it can take no tiling at all. The walk stops
        # there rather than skipping it (which would break contiguity) or
        # abandoning the move (which would make long runs immovable).
        solver = _run_solver("ABCD", untiled="C")
        self.assertIsNone(_tiled(solver, 2))
        with mock.patch.object(solver._rng, "random", return_value=0.0):  # forward
            solver._retile_boundary(0, _tiled(solver, 0))
        tiled = [i for i in range(4) if not solver.chosen[i].tiling.is_untiled]
        self.assertEqual(tiled, [0, 1])

    def test_a_search_with_no_tiling_space_never_takes_the_boundary_arm(self):
        solver = _run_solver("ABCD", untiled="ABCD")
        with mock.patch.object(solver, "_retile_boundary") as boundary:
            for _ in range(200):
                solver._execute_move("flip")
        boundary.assert_not_called()


def _attention_ops():
    """``KT = K^T``, ``S = Q @ KT``, ``V``, ``O = S @ V`` as IR, in that order,
    under the caller's graph handler: tiling host dim 0 of all four, ``S``
    reduces over ``KT``'s tiled dim and ``O`` over ``V``'s."""
    from torch._inductor.virtualized import ops

    buf, load_input = ir_computed_buffer, ir_input_loader
    load_q, load_k = load_input("q", [8, 16]), load_input("k", [8, 16])
    load_kt, kt = buf("KT", [16, 8], lambda i: load_k([i[1], i[0]]))
    load_s, s = buf(
        "S",
        [8, 8],
        lambda i, r: ops.mul(load_q([i[0], r[0]]), load_kt([r[0], i[1]])),
        reduction_ranges=[16],
    )
    load_v, v = buf("V", [8, 16], load_input("v_in", [8, 16]))
    _, o = buf(
        "O",
        [8, 16],
        lambda i, r: ops.mul(load_s([i[0], r[0]]), load_v([r[0], i[1]])),
        reduction_ranges=[8],
    )
    return [kt, s, v, o]


def _permuted_stretch_ops():
    """``P``, ``C = P`` permuted, ``D = C + P`` permuted, as IR under the
    caller's graph handler: tiling host dim 0, ``C`` misreads ``P`` and ``D``
    reads ``C`` as written but misreads ``P``."""
    from torch._inductor.virtualized import ops

    buf = ir_computed_buffer
    load_p, p = buf("P", [4, 8, 128], ir_input_loader("in0", [4, 8, 128]))
    load_c, c = buf("C", [8, 4, 128], lambda i: load_p([i[1], i[0], i[2]]))
    _, d = buf(
        "D",
        [8, 4, 128],
        lambda i: ops.add(load_c(i), load_p([i[1], i[0], i[2]])),
    )
    return [p, c, d]


class ApplyGroupAgreementTest(TestCase):
    """The SA's runs are the groups ``derive_tiling_groups`` forms, including
    where a reader walks a run member's tiled host dim differently than that
    member writes it -- the attention chain's ``S = Q @ K^T`` and ``O = S @ V``
    both reduce over what the positional spec tiles upstream."""

    def setUp(self):
        from torch import fx
        from torch._inductor.graph import GraphLowering
        from torch._inductor.virtualized import V

        self.enterContext(
            V.set_graph_handler(GraphLowering(fx.symbolic_trace(lambda: None)))
        )
        self.enterContext(patch_row_major_out_coords())

    def _solver(self, operations):
        from torch_spyre._inductor.scratchpad.allocator import CoOptimizingAllocator

        from torch._inductor.virtualized import V

        op_by_name = {op.get_name(): op for op in operations}
        bufs = []
        for at, op in enumerate(operations):
            buf = _run_buffer(
                op.get_name(), at, _two_axis_space(tiling=_tiling_space())
            )
            buf.tile_reads = CoOptimizingAllocator._tile_reads(V.graph, op, op_by_name)
            buf.parents = sorted(buf.tile_reads)
            bufs.append(buf)
        solver = _primed(bufs, 1 << 30)
        for idx in range(len(bufs)):
            solver.chosen[idx] = _config(
                CoreDivisionAndTiling({_AXIS_0: 2}, tiling=_TILE_2)
            )
        return solver

    def _assert_runs_are_the_applied_groups(self, operations, expected):
        from torch_spyre._inductor.scratchpad.coarse_tiling import (
            derive_tiling_groups,
        )

        solver = self._solver(operations)
        from torch._inductor.virtualized import V

        groups = derive_tiling_groups(
            SimpleNamespace(operations=operations, get_buffer=V.graph.get_buffer),
            {op.get_name(): _TILE_2 for op in operations},
        )
        position = {op.get_name(): at for at, op in enumerate(operations)}
        applied = {
            position[op.get_name()]: (
                position[ops[0].get_name()],
                position[ops[-1].get_name()],
            )
            for ops, _spec in groups
            for op in ops
        }
        self.assertEqual(sorted(set(applied.values())), expected)
        self.assertEqual(
            {p: solver._run_bounds(p) for p in range(len(operations))}, applied
        )

    def test_the_runs_are_the_applied_groups(self):
        self._assert_runs_are_the_applied_groups(
            _attention_ops(), [(0, 0), (1, 2), (3, 3)]
        )

    def test_a_misread_of_an_earlier_group_of_the_stretch_breaks_the_run(self):
        # D reads C as written but P, in C's stretch, permuted.
        self._assert_runs_are_the_applied_groups(
            _permuted_stretch_ops(), [(0, 0), (1, 1), (2, 2)]
        )

    def test_the_trim_strips_a_tiling_carried_across_a_misaligned_read(self):
        solver = self._solver(_attention_ops())
        assignment = {i: solver.chosen[i] for i in range(4)}
        trimmed = solver._trim_tilings_to_anchor_run(1, assignment)
        self.assertEqual(
            [trimmed[i].tiling.is_untiled for i in range(4)],
            [True, False, False, True],
        )

    def test_a_boundary_flip_stops_at_a_misaligned_read(self):
        tiled = _config(CoreDivisionAndTiling({_AXIS_0: 2}, tiling=_TILE_2))
        for position, draw, expected in (
            (1, 0.0, [False, True, True, False]),  # forward: O misreads V
            (3, 0.9, [False, False, False, True]),  # back: likewise
        ):
            solver = self._solver(_attention_ops())
            for idx in range(4):
                solver.chosen[idx] = _config(CoreDivisionAndTiling({_AXIS_0: 2}))
            with mock.patch.object(solver._rng, "random", return_value=draw):
                solver._retile_boundary(position, tiled)
            self.assertEqual(
                [not solver.chosen[i].tiling.is_untiled for i in range(4)], expected
            )

    def test_the_view_relation_carries_no_tiling_across_a_misaligned_read(self):
        space = _two_axis_space(tiling=_tiling_space())
        parent_source = _GeneratedDivisions(space, _config(_axis_div(), menu_index=0))
        child_source = _GeneratedDivisions(space, _config(_axis_div(), menu_index=0))
        edge = mock.MagicMock()
        edge.consumer_division_for.side_effect = lambda division, _space: division
        edge.parent_division_for.side_effect = lambda division, _space: division
        relation = _ViewRelation(
            edge,
            parent_source,
            child_source,
            lambda spec: all(axis.host_dim == 1 for axis in spec.axes),
        )
        tiled = parent_source.config_for(space.division({_AXIS_0: 2}, _TILE_4))
        self.assertTrue(relation.child_for(tiled).tiling.is_untiled)
        self.assertTrue(relation.parent_for(tiled).tiling.is_untiled)
        self.assertEqual(relation.child_for(tiled).division.output_splits, {_AXIS_0: 2})

    def test_the_edge_relation_takes_the_readers_alignment(self):
        parent = _run_buffer("P", 0, _two_axis_space(tiling=_tiling_space()))
        child = _run_buffer("C", 1, _two_axis_space(tiling=_tiling_space()))
        child.parents = ["P"]
        child.residency_edges = {"P": mock.MagicMock()}
        reads = mock.MagicMock()
        reads.aligned.side_effect = lambda parent_spec, child_spec: all(
            axis.host_dim == 1 for axis in child_spec.axes
        )
        child.tile_reads = {"P": reads}
        relation = _primed([parent, child], 1 << 30)._relations[(0, 1)]
        self.assertFalse(relation.carries(_TILE_2))
        self.assertTrue(relation.carries(TileSpec((TileAxis(host_dim=1, count=2),))))

    def test_the_companions_are_the_applied_groups(self):
        # [KT] [S, V] [O]: KT escapes to S, S and V to O; each pays the copy's
        # write and one full-extent read while resident. One run would pay 0.
        solver = self._solver(_attention_ops())
        self.assertEqual(solver._companion_bytes({0, 1, 2, 3}), 3 * 2 * 1024)


class CompanionBufferPricingTest(TestCase):
    """A tiling shrinks what a buffer holds, not what it moves. For an op whose
    output leaves its tiling group the apply allocates a full-extent companion,
    drains one tile into it per iteration and repoints the outside consumers at
    it -- none of which is in features extracted from the untiled graph. Priced
    honestly, tiling pays for an op whose consumers stay inside its own run and
    costs a full HBM round trip for one that is not resident."""

    SIZE = 1024  # ``_cdbuf``'s

    def test_an_untiled_state_prices_no_companions(self):
        solver = _run_solver("AB", parents={"B": ["A"]})
        self.assertEqual(solver._companion_bytes({0, 1}), 0)

    def test_a_search_with_no_tiling_space_prices_no_companions(self):
        solver = _run_solver("AB", parents={"B": ["A"]}, untiled="AB")
        self.assertEqual(solver._companion_bytes({0, 1}), 0)

    def test_a_consumer_inside_the_run_costs_nothing(self):
        # Nothing escapes, so the apply keeps the buffer as loop-internal
        # scratch and allocates no companion -- the shape the recolor flood
        # exists to build, and the only one where tiling is free.
        solver = _run_solver("AB", parents={"B": ["A"]})
        for idx in (0, 1):
            solver.chosen[idx] = _tiled(solver, idx)
        self.assertEqual(solver._run_bounds(0), (0, 1))
        self.assertEqual(solver._companion_bytes({0, 1}), 0)

    def test_the_search_tiles_a_run_its_output_stays_inside(self):
        # A feeds B and nothing else. Untiled, no per-core footprint fits beside
        # the other (8192 / 8 cores = 1024 > 512), so both spill; tiled 4 ways
        # in one run, both fit and A's output never leaves the run. The search
        # has to find that on its own, and the objective has to let it pay.
        # The seeded search depends on _SEED, _MOVE_WEIGHTS and the step budget.
        # It finds the tiling on seeds 0-19 under several weight mixes with 200
        # or more steps (it gets 200 per restart, over 8 restarts), but on only
        # 13 of 20 seeds with 80, so a retune that cuts a two-buffer budget may
        # need to touch this test.
        bufs = [self._sized_run_buffer("A", 0), self._sized_run_buffer("B", 1)]
        bufs[1].parents = ["A"]
        bufs[1].residency_edges = {"A": self._identity_edge()}
        solver = SaCoOptimizingSolver(bufs, 512, 128)
        with self.assertLogs(sa_module.logger, level="DEBUG") as logs:
            solver.plan_layout_and_core_divisions()
        self.assertEqual([config.tiling for config in solver.chosen], [_TILE_4] * 2)
        self.assertEqual(solver._run_bounds(0), (0, 1))
        self.assertTrue(all(buf.address is not None for buf in bufs))
        self.assertEqual(solver.best_score, 0)
        self.assertIn(
            f"tiled A, B at {_TILE_4.label}; companion HBM traffic 0 bytes",
            "\n".join(logs.output),
        )

    def test_a_search_that_keeps_no_tiling_says_so(self):
        # Everything fits untiled, so no tiling pays.
        solver = _run_solver("AB", parents={"B": ["A"]})
        with self.assertLogs(sa_module.logger, level="DEBUG") as logs:
            solver.plan_layout_and_core_divisions()
        output = "\n".join(logs.output)
        self.assertIn("kept no coarse tiling; 2 buffer(s) could tile", output)
        self.assertIn("left untiled, though each could tile: A, B", output)

    @staticmethod
    def _sized_run_buffer(name, position):
        buf = _run_buffer(name, position, _two_axis_space(tiling=_tiling_space()))
        buf.size = 8192
        return buf

    @staticmethod
    def _identity_edge():
        """A residency edge whose consumer reads the producer's view as written,
        so the two ends agree exactly when their splits do."""
        edge = mock.MagicMock()
        edge.compatible.side_effect = lambda parent, child: parent == child
        edge.consumer_division_for.side_effect = lambda division, _space: division
        edge.parent_division_for.side_effect = lambda division, _space: division
        return edge

    def test_a_resident_buffer_pays_the_copy_out_and_its_outside_readers(self):
        # A tiled, B and C untiled and reading it: A's run is itself alone, so
        # both readers take the full buffer from HBM, and residency of the
        # per-tile scratch no longer serves them.
        solver = _run_solver("ABC", parents={"B": ["A"], "C": ["A"]})
        solver.chosen[0] = _tiled(solver, 0)
        self.assertEqual(solver._run_bounds(0), (0, 0))
        self.assertEqual(
            solver._companion_bytes({0}),
            3 * self.SIZE,  # the copy's write + two full-extent reads
        )

    def test_a_spilled_buffer_pays_the_scratch_round_trip_instead(self):
        # Not resident, the per-tile scratch is itself in HBM: the copy reads it
        # back and writes the full buffer, and the readers were already charged.
        # Independent of how many readers there are.
        solver = _run_solver("ABC", parents={"B": ["A"], "C": ["A"]})
        solver.chosen[0] = _tiled(solver, 0)
        self.assertEqual(solver._companion_bytes(set()), 2 * self.SIZE)

    def test_an_uneven_tiling_copies_out_its_padding(self):
        # 4 tiles of 3 over a range of 10 pad the full buffer to 12 rows (#741),
        # and the copy moves all of them; each outside reader reads only its own
        # 10.
        padded = math.ceil(self.SIZE * 12 / 10)
        for resident, expected in (
            ({0}, padded + 2 * self.SIZE),
            (set(), 2 * padded),
        ):
            with self.subTest(resident=bool(resident)):
                solver = _run_solver("ABC", parents={"B": ["A"], "C": ["A"]})
                solver._nodes[0].padded_extents = {0: (10, 10)}
                solver.chosen[0] = _tiled(solver, 0)
                self.assertEqual(solver._companion_bytes(resident), expected)

    def test_a_resident_tiled_graph_output_pays_nothing(self):
        # The copy's write IS the externally visible write, which the model
        # charges whether or not the buffer is resident (#4271), so it replaces
        # a write already counted rather than adding one.
        solver = _run_solver("A")
        solver._nodes[0].boundary = BufferType.Output
        solver.chosen[0] = _tiled(solver, 0)
        self.assertEqual(solver._companion_bytes({0}), 0)

    def test_a_consumer_with_no_operation_position_counts_as_outside(self):
        # Nothing can carry a tiling to a buffer in no run, so a group
        # containing it is not known to be contiguous; charging is the safe
        # direction, matching what ``_trim_tilings_to_anchor_run`` refuses.
        solver = _run_solver("AB", parents={"B": ["A"]})
        solver._nodes[1].op_position = None
        solver._precompute_topology()
        solver.chosen = solver._seed_configs()
        solver.chosen[0] = _tiled(solver, 0)
        self.assertEqual(solver._companion_bytes({0}), 2 * self.SIZE)

    def test_the_score_carries_the_companion_traffic(self):
        solver = _run_solver("AB", parents={"B": ["A"]})
        before = solver._score()
        with mock.patch.object(solver, "_companion_bytes", return_value=4096):
            after = solver._score()
        self.assertEqual(
            after - before, utils.to_fixed_us(4096 / solver._hbm_bytes_per_us)
        )


class CostDumpScoreTest(TestCase):
    """The cost dump's ``score_ns`` is what the search minimized: ``cost_expr``
    plus the terms :meth:`SaCoOptimizingSolver._score` adds outside it."""

    def _solved(self):
        # A tiled alone with two untiled readers, so its output escapes.
        bufs = [_run_buffer("A", 0, _two_axis_space(tiling=_tiling_space()))]
        for position, name in ((1, "B"), (2, "C")):
            bufs.append(_run_buffer(name, position, _two_axis_space()))
            bufs[-1].parents = ["A"]
        cost_expr = 1e6 / bufs[0].sym_tile_counts[0, False]
        solver = SaCoOptimizingSolver(bufs, 1 << 30, 128)
        result = solver.plan_layout_and_core_divisions(cost_expr)
        return solver, cost_expr, result

    def _record(self, solver, cost_expr, result):
        return cost_expr_record(
            cost_expr,
            [],
            result,
            off_expression_ns=solver.off_expression_ns(),
            score_ns=solver.score_ns(),
        )

    def _assert_score(self, record, solver):
        self.assertAlmostEqual(record["score_ns"], solver.best_score / 1000, places=2)
        self.assertAlmostEqual(
            record["score_ns"],
            record["objective_ns"] + sum(record["off_expression_ns"].values()),
            places=2,
        )

    def test_score_ns_is_the_best_score_with_a_companion(self):
        solver, cost_expr, result = self._solved()
        record = self._record(solver, cost_expr, result)
        self.assertGreater(record["off_expression_ns"]["companions"], 0)
        self.assertNotAlmostEqual(
            record["objective_ns"], solver.best_score / 1000, places=2
        )
        self._assert_score(record, solver)


class TestQuench(TestCase):
    """The greedy descent after the cool: it settles differences far below the
    cool's final temperature, which the cool accepts in either direction."""

    @staticmethod
    def _graph():
        """Five ops offered 1 to 32 cores, priced only by the allocator's
        idle-core tie-break: under a nanosecond per op."""
        buffers = [
            CoreDivisionBuffer(
                f"tied{i}",
                64,
                [i, i + 1],
                core_divisions=[CoreDivisionAndTiling()]
                + [
                    CoreDivisionAndTiling(splits={1: cores})
                    for cores in (2, 4, 8, 16, 32)
                ],
                residency_reason="no consumer reads it from LX",
            )
            for i in range(5)
        ]
        return buffers, idle_core_tiebreak(buffers, CostParams())

    def _plan_without_the_cool(self, *, quench):
        """The plan with every cooling step refused, so the search state is
        still the seed when the cool ends."""
        buffers, cost_expr = self._graph()
        patches = [
            mock.patch.object(ts_config, "sencores", 32),
            mock.patch.object(
                SaCoOptimizingSolver, "_step", lambda self, *_: self._score()
            ),
        ]
        if not quench:
            patches.append(
                mock.patch.object(
                    SaCoOptimizingSolver, "_quench", lambda self, _: self._score()
                )
            )
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            planned = SaCoOptimizingSolver(
                buffers, size=512, alignment=1
            ).plan_layout_and_core_divisions(cost_expr)
        return [b.core_divisions[b.chosen_division].cores_used for b in planned]

    def test_it_climbs_to_the_most_cores_one_flip_at_a_time(self):
        """From a seed of one core everywhere, 32 cores is five flips away for
        each op, each lowering the score by less than a nanosecond."""
        self.assertEqual(self._plan_without_the_cool(quench=False), [1] * 5)
        self.assertEqual(self._plan_without_the_cool(quench=True), [32] * 5)

    def test_it_stops_at_its_budget(self):
        buffers, cost_expr = self._graph()
        with mock.patch.object(ts_config, "sencores", 32):
            solver = SaCoOptimizingSolver(buffers, size=512, alignment=1)
            solver.plan_layout_and_core_divisions(cost_expr)
            flips = []
            with mock.patch.object(
                SaCoOptimizingSolver,
                "_flip_to",
                lambda self, idx, config: flips.append(idx),
            ):
                solver._quench(7)
        self.assertEqual(len(flips), 7)
