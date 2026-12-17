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

"""Tests for the cooling schedules."""

import math
from unittest import TestCase

from torch_spyre._inductor.scratchpad.plan_solver import (
    LifetimeBoundBuffer,
)
from torch_spyre._inductor.scratchpad.cooling_schedules import (
    SelfCalibratingReheatingSchedule,
    ExponentialCoolingSchedule,
    default_initial_temperature,
    peak_memory_load,
)


def _peak600_buffers():
    """Two buffers live at the same time: peak load 600, so a schedule that has
    not yet seen a move scale seeds its temperature at 600 / 300 = 2.0."""
    return [
        LifetimeBoundBuffer("a", 300, [0, 1]),
        LifetimeBoundBuffer("b", 300, [0, 1]),
    ]


class CoolingScheduleTests(TestCase):
    def test_exponential_schedule_sequence(self):
        # alpha = (1/8) ** (1/3) = 0.5; cools once per epoch (at i=2, 4).
        s = ExponentialCoolingSchedule(
            t_initial=8.0, t_final=1.0, steps_per_epoch=2, epochs=4
        )
        traj = [s.reset()]
        t = traj[0]
        while t is not None:
            t = s.update(True, 0.0)  # ignores acceptance and move scale
            traj.append(t)
        self.assertEqual(traj, [8.0, 8.0, 4.0, 4.0, 2.0, 2.0, 1.0, 1.0, None])

    def test_reheating_schedule_trajectory(self):
        # accept_hi=e^-1, accept_lo=e^-4 -> A=1, B=4, so delta=2 and sqrt(A*B)=2.
        # Seed temperature is 2.0 (peak load 600 / 300). The first move_scale=8
        # snaps center to 8/2=4, giving band top 8 and cooling by alpha=0.5 per
        # step. Four cycles of length 2 over 8 steps: cool 8->4, reheat to 8, ...
        s = SelfCalibratingReheatingSchedule(
            total_steps=8, cycles=4, accept_hi=math.exp(-1), accept_lo=math.exp(-4)
        )
        s.set_buffers(_peak600_buffers())
        temps = [s.reset()]
        t = temps[0]
        while t is not None:
            t = s.update(True, 8.0)
            if t is not None:
                temps.append(t)
        expected = [2.0, 4.0, 8.0, 4.0, 8.0, 4.0, 8.0, 4.0]
        self.assertEqual(len(temps), len(expected))
        for got, want in zip(temps, expected):
            self.assertAlmostEqual(got, want)

    def test_reheating_center_snaps_to_move_scale_not_seed(self):
        # A huge peak-load seed governs only the first step: once real move
        # scales arrive, center snaps to d / sqrt(A*B), independent of the seed.
        s = SelfCalibratingReheatingSchedule(
            total_steps=8, cycles=4, accept_hi=math.exp(-1), accept_lo=math.exp(-4)
        )
        s.set_buffers([LifetimeBoundBuffer("big", 300_000, [0, 1])])  # seed 1000
        first = s.reset()
        self.assertAlmostEqual(first, 1000.0)  # the (huge) peak-load seed
        # snap_after == 1: the first sample sets center = 8/2 = 4, and at step 1
        # of a length-2 cycle the temperature equals center.
        self.assertAlmostEqual(s.update(True, 8.0), 4.0)

    def test_reheating_center_tracks_within_cycle(self):
        # center is recomputed from d_hat every step (not only at cycle
        # boundaries), so within one long cycle it follows a change in the move
        # scale at the EMA rate beta = horizons_per_cycle / cycle_len. Here
        # total_steps=10, cycles=1 -> cycle_len=10; horizons_per_cycle=5 ->
        # beta=0.5; snap_after = min(10 // 4, 20) = 2.
        s = SelfCalibratingReheatingSchedule(
            total_steps=10,
            cycles=1,
            horizons_per_cycle=5,
            accept_hi=math.exp(-1),  # A=1, B=4 -> sqrt(A*B)=2
            accept_lo=math.exp(-4),
        )
        s.set_buffers(_peak600_buffers())
        s.reset()
        s.update(True, 10.0)  # first sample: not yet snapped, center at seed
        s.update(True, 10.0)  # second sample -> snap: d_hat=10, center=10/2=5
        self.assertAlmostEqual(s._center, 5.0)
        # Move scale drops to 2; d_hat EMA-decays 10 -> 6 -> 4 -> 3 -> 2.5 at
        # beta=0.5, and center = d_hat / 2 tracks it every step (not frozen for
        # the rest of the cycle).
        for want in (3.0, 2.0, 1.5, 1.25):
            s.update(True, 2.0)
            self.assertAlmostEqual(s._center, want)

    def test_reheating_no_snap_when_no_move_changes_quality(self):
        # move_scale always 0 (degenerate instance): center never snaps off the
        # peak-load seed, but the band still reheats and the budget is honored.
        s = SelfCalibratingReheatingSchedule(
            total_steps=4, cycles=2, accept_hi=math.exp(-1), accept_lo=math.exp(-4)
        )
        s.set_buffers(_peak600_buffers())  # seed 2.0, delta 2, alpha 0.5
        temps = [s.reset()]
        t = temps[0]
        while t is not None:
            t = s.update(False, 0.0)
            if t is not None:
                temps.append(t)
        expected = [2.0, 1.0, 2.0, 1.0]  # cool 2->1, reheat to 2, repeat
        self.assertEqual(len(temps), len(expected))
        for got, want in zip(temps, expected):
            self.assertAlmostEqual(got, want)

    def test_reheating_adaptive_budget(self):
        def n_buffers(n):
            return [LifetimeBoundBuffer(f"b{i}", 1, [0]) for i in range(n)]

        # n=100 (the random-buffer example size): 30*n = 3000, under the 5000 cap.
        s = SelfCalibratingReheatingSchedule(cycles=4)
        s.set_buffers(n_buffers(100))
        self.assertEqual(s.total_steps, 3000)
        self.assertLessEqual(s.total_steps, 5000)  # the explicit budget ceiling
        # Large n is capped; tiny n hits the floor.
        capped = SelfCalibratingReheatingSchedule()
        capped.set_buffers(n_buffers(1000))
        self.assertEqual(capped.total_steps, 5000)
        floored = SelfCalibratingReheatingSchedule()
        floored.set_buffers(n_buffers(5))
        self.assertEqual(floored.total_steps, 500)
        # Explicit budget wins.
        ex = SelfCalibratingReheatingSchedule(total_steps=42)
        ex.set_buffers(n_buffers(100))
        self.assertEqual(ex.total_steps, 42)

    def test_reheating_emits_exactly_total_steps(self):
        # Cycle boundaries and the remainder-absorbing last cycle must still emit
        # exactly total_steps temperatures, across a range of budget/cycle mixes.
        for total_steps, cycles in [(20, 4), (17, 4), (7, 3), (5, 1), (10, 10), (3, 4)]:
            s = SelfCalibratingReheatingSchedule(total_steps=total_steps, cycles=cycles)
            s.set_buffers(_peak600_buffers())
            count = 0
            t = s.reset()
            while t is not None:
                count += 1
                t = s.update(True, 5.0)
            self.assertEqual(count, total_steps, (total_steps, cycles))

    def test_reheating_reset_without_buffers_errors(self):
        s = SelfCalibratingReheatingSchedule(total_steps=10)
        with self.assertRaises(ValueError):
            s.reset()  # set_buffers() never called

    def test_peak_memory_load(self):
        # a:[0,2) b:[1,3) c:[2,4); peak live set is {b,c} at tick 2 = 50.
        buffers = [
            LifetimeBoundBuffer("a", 10, [0, 1]),
            LifetimeBoundBuffer("b", 20, [1, 2]),
            LifetimeBoundBuffer("c", 30, [2, 3]),
        ]
        self.assertEqual(peak_memory_load(buffers), 50)
        self.assertAlmostEqual(default_initial_temperature(buffers), 50 / 300.0)
