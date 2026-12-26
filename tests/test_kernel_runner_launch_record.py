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

"""The per-launch profiler record in SpyreSDSCKernelRunner.run.

The ``launch_jobplan:<kernel>`` record is opened only while a profiler is
recording (``torch.autograd.profiler._is_profiler_enabled``), as Inductor's own
launcher does. Without a profiler the record costs about 4 us per launch for a
span nobody keeps.

No device: the runner is built without provenance, the job plan is seeded, and
``launch_jobplan`` is patched.
"""

import unittest
from unittest import mock

import torch
import torch.autograd.profiler as autograd_profiler

from torch_spyre._inductor.codegen.compute_ops import SymbolKind
from torch_spyre.execution.kernel_runner import SpyreSDSCKernelRunner

KERNEL = "sdsc_test_kernel_0"
EVENT = f"launch_jobplan:{KERNEL}"
_LAUNCH = "torch_spyre.execution.kernel_runner.launch_jobplan"
_RECORD = "torch.profiler.record_function"


def _runner(symbol_kinds=None):
    runner = SpyreSDSCKernelRunner(KERNEL, "/nonexistent", symbol_kinds=symbol_kinds)
    runner._jobplan = "fake_jobplan"  # skip the lazy prepare_kernel / _lazy_init
    return runner


class TestLaunchRecordGate(unittest.TestCase):
    def test_no_record_without_a_profiler(self):
        self.assertFalse(autograd_profiler._is_profiler_enabled)
        x = torch.zeros(1)
        with mock.patch(_LAUNCH) as launch, mock.patch(_RECORD) as rf:
            _runner().run(x)
        rf.assert_not_called()
        launch.assert_called_once_with("fake_jobplan", (x,))

    def test_record_while_flag_set(self):
        x = torch.zeros(1)
        with (
            mock.patch(_LAUNCH) as launch,
            mock.patch(_RECORD) as rf,
            mock.patch.object(autograd_profiler, "_is_profiler_enabled", True),
        ):
            _runner().run(x)
        rf.assert_called_once_with(EVENT)
        launch.assert_called_once_with("fake_jobplan", (x,))

    def test_span_in_a_cpu_profiler_trace(self):
        with mock.patch(_LAUNCH):
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
            ) as prof:
                _runner().run(torch.zeros(1))
        self.assertIn(EVENT, {e.name for e in prof.events()})

    def test_no_span_after_the_profiler_exits(self):
        runner = _runner()
        with mock.patch(_LAUNCH):
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
            ):
                pass
            self.assertFalse(autograd_profiler._is_profiler_enabled)
            with mock.patch(_RECORD) as rf:
                runner.run(torch.zeros(1))
        rf.assert_not_called()

    def test_renamed_flag_keeps_recording(self):
        # Mirrors test_timing_recorder.py's renamed-flag test, with the
        # opposite default: a launch record is part of every Spyre profile.
        orig = autograd_profiler._is_profiler_enabled
        del autograd_profiler._is_profiler_enabled
        try:
            with mock.patch(_LAUNCH), mock.patch(_RECORD) as rf:
                _runner().run(torch.zeros(1))
        finally:
            autograd_profiler._is_profiler_enabled = orig
        rf.assert_called_once_with(EVENT)

    def test_symbolic_payload_passed_in_both_branches(self):
        runner = _runner([SymbolKind.kernel(0)])
        self.assertIsNotNone(runner._symbolic_args)
        x = torch.zeros(1)
        for flag in (False, True):
            with (
                self.subTest(profiling=flag),
                mock.patch(_LAUNCH) as launch,
                mock.patch(_RECORD) as rf,
                mock.patch.object(autograd_profiler, "_is_profiler_enabled", flag),
            ):
                runner.run(x)
            self.assertEqual(rf.call_count, int(flag))
            launch.assert_called_once()
            jobplan, args, payload = launch.call_args.args
            self.assertEqual((jobplan, args), ("fake_jobplan", (x,)))
            self.assertIs(payload, runner._symbolic_args)


if __name__ == "__main__":
    unittest.main()
