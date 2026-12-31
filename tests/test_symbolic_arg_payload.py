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

"""SymbolicArgPayload: the runner's SymbolicArg list, bound once.

SpyreSDSCKernelRunner builds its payload once and binds it into an immutable
C++ object, so a launch passes it by reference instead of pybind converting a
Python list to a std::vector<SymbolicArg> on every call.

No device: these tests build no Spyre tensors and launch nothing. They need a
built ``_C``; the runner's job plan is seeded and ``launch_jobplan`` patched.
"""

import collections.abc
import unittest
from unittest import mock

import regex
import torch

from torch_spyre._C import (
    SymbolicArg,
    SymbolicArgKind,
    SymbolicArgPayload,
    launch_jobplan,
)
from torch_spyre._inductor.codegen.compute_ops import SymbolKind
from torch_spyre.execution.kernel_runner import SpyreSDSCKernelRunner

_LAUNCH = "torch_spyre.execution.kernel_runner.launch_jobplan"
_PREPARE = "torch_spyre.execution.kernel_runner.prepare_kernel"
_FIELDS = (
    "kind",
    "tensor_id",
    "dim_index",
    "value",
    "num_shards",
    "granularity",
    "max_value",
    "outermost_loop",
)


def _fields(arg):
    return tuple(getattr(arg, f) for f in _FIELDS)


def _dim(tensor_id=0, dim_index=0, granularity=64, max_value=512, outermost=True):
    return SymbolicArg(
        kind=SymbolicArgKind.kDimension,
        tensor_id=tensor_id,
        dim_index=dim_index,
        granularity=granularity,
        max_value=max_value,
        outermost_loop=outermost,
    )


def _addr(tensor_id):
    return SymbolicArg(kind=SymbolicArgKind.kAddress, tensor_id=tensor_id)


def _mixed():
    return [
        _addr(0),
        _dim(tensor_id=1, dim_index=1, granularity=32, max_value=256),
        SymbolicArg(
            kind=SymbolicArgKind.kShardAddress,
            tensor_id=2,
            dim_index=3,
            value=4096,
            num_shards=4,
        ),
        _addr(1),
    ]


def _runner(symbol_kinds=None):
    runner = SpyreSDSCKernelRunner("test", "/nonexistent", symbol_kinds=symbol_kinds)
    runner._jobplan = "fake_jobplan"  # skip the lazy prepare_kernel / _lazy_init
    return runner


class TestSymbolicArgPayload(unittest.TestCase):
    def test_round_trip_preserves_order_and_fields(self):
        payload = _mixed()
        bound = SymbolicArgPayload(payload)
        self.assertEqual([_fields(a) for a in bound], [_fields(a) for a in payload])

    def test_len_and_truthiness(self):
        self.assertEqual(len(SymbolicArgPayload(_mixed())), 4)
        self.assertEqual(len(SymbolicArgPayload([])), 0)
        self.assertFalse(SymbolicArgPayload([]))
        self.assertTrue(SymbolicArgPayload([_addr(0)]))

    def test_iteration_yields_copies(self):
        bound = SymbolicArgPayload([_addr(3)])
        first = next(iter(bound))
        first.tensor_id = 99
        self.assertEqual(list(bound)[0].tensor_id, 3)

    def test_payload_is_not_a_sequence(self):
        # With __getitem__ pybind's list caster would accept the payload too,
        # and the list overload could convert it element by element.
        bound = SymbolicArgPayload([_addr(0)])
        self.assertFalse(hasattr(bound, "__getitem__"))
        self.assertNotIsInstance(bound, collections.abc.Sequence)

    def test_payload_overload_is_registered_first(self):
        # pybind tries overloads in registration order and lists their
        # signatures in that order. Match the signatures themselves
        # ("launch_jobplan(...) -> ..."), not pybind's "1. " / "2. " numbering,
        # so a change in how pybind formats the docstring doesn't break this.
        signatures = regex.findall(
            r"^\s*(?:\d+\.\s*)?launch_jobplan\(([^\n]*)\)\s*->",
            launch_jobplan.__doc__ or "",
            flags=regex.MULTILINE,
        )
        with_payload_arg = [s for s in signatures if "symbolic_args" in s]
        self.assertEqual(len(with_payload_arg), 2, launch_jobplan.__doc__)
        self.assertIn("SymbolicArgPayload", with_payload_arg[0])
        self.assertNotIn("SymbolicArgPayload", with_payload_arg[1])

    def test_repr_reports_the_loop_slot(self):
        usable = SymbolicArgPayload([_addr(0), _addr(1), _dim(), _addr(2)])
        self.assertIn("loop_slot=2", repr(usable))
        self.assertIn("slots=4", repr(usable))
        for payload in (
            [_addr(0), _dim(), _dim(dim_index=1)],  # two dimensions
            [_addr(0), _dim(outermost=False)],  # unmarked
            [_addr(0), _dim(granularity=-1)],  # no contract
            [_addr(0), _dim(max_value=-1)],
            [_addr(0), _dim(tensor_id=-1)],
            [_addr(0), _dim(granularity=64, max_value=32)],  # max / G == 0
            [_addr(0), _addr(1)],  # no dimension
        ):
            with self.subTest(payload=payload):
                self.assertNotIn("loop_slot", repr(SymbolicArgPayload(payload)))


class TestRunnerBindsThePayloadOnce(unittest.TestCase):
    def test_runner_binds_once_and_launches_with_it(self):
        runner = _runner([SymbolKind.kernel(0), SymbolKind.kernel(1)])
        x = torch.zeros(1)
        with mock.patch(_LAUNCH) as launch:
            runner.run(x)
            runner.run(x)
        self.assertEqual(launch.call_count, 2)
        for call in launch.call_args_list:
            jobplan, args, payload = call.args
            self.assertEqual(jobplan, "fake_jobplan")
            self.assertEqual(args, (x,))
            self.assertIsInstance(payload, SymbolicArgPayload)
            self.assertIs(payload, runner._bound_symbolic_args)
        self.assertEqual(
            [_fields(a) for a in runner._bound_symbolic_args],
            [_fields(a) for a in runner._symbolic_args],
        )
        self.assertIsInstance(runner._symbolic_args, list)

    def test_runner_without_symbols_passes_two_args(self):
        runner = _runner()
        self.assertIsNone(runner._bound_symbolic_args)
        x = torch.zeros(1)
        with mock.patch(_LAUNCH) as launch:
            runner.run(x)
        launch.assert_called_once_with("fake_jobplan", (x,))

    def test_construction_does_not_touch_the_jobplan(self):
        with mock.patch(_PREPARE, side_effect=AssertionError("prepare_kernel")):
            runner = SpyreSDSCKernelRunner(
                "test",
                "/nonexistent",
                symbol_kinds=[SymbolKind.kernel(0), SymbolKind.kernel(1)],
            )
        self.assertIsNotNone(runner._bound_symbolic_args)
        self.assertIsNone(runner._jobplan)


if __name__ == "__main__":
    unittest.main()
