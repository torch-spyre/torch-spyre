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

"""Tests for launching simple compiled ops through JobPlan execution."""

import faulthandler
import json
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from typing import Tuple
from unittest.mock import patch

import pytest
import torch
import torch._dynamo
from test_prepare_kernel import TestPrepareKernel as tpk
from torch.testing._internal.common_utils import TestCase

import torch_spyre


@contextmanager
def _deadlock_deadline(seconds=120):
    """Bound C++ waits too: Python thread joins cannot time out a held GIL."""
    faulthandler.dump_traceback_later(seconds, exit=True)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


def _run_compiled_op(op_name: str) -> None:
    """
    Compile an op with SpyreCode and run it on Spyre, comparing to CPU.

    Uses a fresh dynamo compile cache each call to ensure the kernel runner is
    re-instantiated. Runs in-process (no subprocess) so the Spyre VFIO device
    opened by the test session is reused rather than triggering a second
    exclusive open from a child process.
    """
    torch._dynamo.reset()

    op_fn = getattr(torch, op_name)

    torch.manual_seed(42)
    inputs: Tuple[torch.Tensor, ...]
    if op_name == "abs":
        inputs = (torch.randn(64, dtype=torch.float16),)
    elif op_name == "mul":
        inputs = (
            torch.randn(64, dtype=torch.float16),
            torch.randn(64, dtype=torch.float16),
        )
    else:
        raise ValueError(f"Unknown op: {op_name}")

    cpu_result = op_fn(*inputs)

    compiled_fn = torch.compile(op_fn, backend="inductor")
    spyre_inputs = tuple(inp.to("spyre") for inp in inputs)
    spyre_result = compiled_fn(*spyre_inputs).cpu()

    torch.testing.assert_close(
        spyre_result, cpu_result, atol=0.1, rtol=0.1, equal_nan=True
    )


class TestLaunchJobPlan(TestCase):
    """Test suite for JobPlan-backed compiled op execution."""

    def test_abs_matches_cpu(self):
        _run_compiled_op("abs")

    def test_mul_matches_cpu(self):
        _run_compiled_op("mul")

    def test_program_corrections_on_repeated_launches(self):
        """Corrections survive queued launches; VF uploads travel with compute."""
        torch._dynamo.reset()
        torch.manual_seed(42)

        def fn(x, y):
            return torch.softmax(x * y + x, dim=-1)

        compiled = torch.compile(fn, backend="inductor")
        inputs = [
            (
                torch.randn(64, 128, dtype=torch.float16),
                torch.randn(64, 128, dtype=torch.float16),
            )
            for _ in range(3)
        ]
        device_inputs = [tuple(t.to("spyre") for t in pair) for pair in inputs]
        compiled(*device_inputs[0])
        torch.spyre.synchronize()

        # Exclude compilation and input uploads so H2D scopes here would be
        # standalone program-correction uploads. Keep multiple launches live
        # to exercise ownership of each launch's correction buffers.
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            outputs = [compiled(*pair) for pair in device_inputs]
            torch.spyre.synchronize()

        for output, pair in zip(outputs, inputs):
            torch.testing.assert_close(output.cpu(), fn(*pair), atol=0.01, rtol=0.1)

        names = {event.name for event in prof.events()}
        self.assertIn("launch::HostCompute", names)
        self.assertIn("launch::Compute", names)
        if os.environ.get("FLEX_DEVICE") == "VF":
            self.assertNotIn("launch::H2D", names)
        elif os.environ.get("FLEX_DEVICE") == "PF":
            self.assertIn("launch::H2D", names)

    def test_concurrent_launches_share_correction_arena(self):
        """Use explicit streams and a simultaneous start for cached launches.

        Run in separate processes with SPYRE_HAZARD_TRACKER=0 and =1: the
        setting is latched at runtime initialization. The former shares one
        stream; the latter uses different device streams on the same device.
        Flex's controlled-completion tests separately guarantee lease overlap.
        """
        with _deadlock_deadline(600):
            self._run_concurrent_launches()

    @pytest.mark.skipif(
        os.environ.get("SPYRE_CORRECTION_ARENA_DEPTH") != "1",
        reason="requires SPYRE_CORRECTION_ARENA_DEPTH=1 at process startup",
    )
    def test_concurrent_launches_with_depth_one_arena(self):
        """Exercise cached launches with a depth-1 arena configured at startup."""
        with _deadlock_deadline(600):
            self._run_concurrent_launches(require_depth_one=True)

    def _run_concurrent_launches(self, require_depth_one=False):
        torch._dynamo.reset()
        torch.manual_seed(42)

        def fn(x, y):
            return torch.softmax(x * y + x, dim=-1)

        compiled = torch.compile(fn, backend="inductor")
        inputs = [
            (
                torch.randn(64, 128, dtype=torch.float16),
                torch.randn(64, 128, dtype=torch.float16),
            )
            for _ in range(8)
        ]
        device_inputs = [tuple(t.to("spyre") for t in pair) for pair in inputs]
        compiled(*device_inputs[0])  # compile on the main thread
        torch.spyre.synchronize()
        if require_depth_one and torch_spyre._C._correction_arena_usage()[2] != 1:
            self.skipTest("requires an effective pooled correction arena depth of 1")

        results = [None] * len(device_inputs)
        errors = []
        tracking = torch_spyre._C.get_hazard_tracker_enabled()
        shared_stream = torch.Stream("spyre")
        streams = [
            torch.Stream("spyre") if tracking else shared_stream
            for _ in device_inputs
        ]
        start = threading.Barrier(len(device_inputs) + 1, timeout=30)

        def run(index):
            try:
                with streams[index]:
                    start.wait()
                    results[index] = compiled(*device_inputs[index])
            except Exception as e:  # noqa: BLE001 - surfaced by the assertion below
                errors.append(e)

        threads = [
            threading.Thread(target=run, args=(i,)) for i in range(len(device_inputs))
        ]
        for t in threads:
            t.daemon = True

        # Intercept the exact alias used by KernelRunner, while still calling
        # the real C++ binding. Every worker must use the warmed cached plans.
        from torch_spyre.execution import kernel_runner

        original_launch = kernel_runner.launch_jobplan
        callers = {}

        def record_launch(plan, *args):
            callers.setdefault(id(plan), set()).add(threading.get_ident())
            return original_launch(plan, *args)

        with patch.object(kernel_runner, "launch_jobplan", side_effect=record_launch):
            compiled(*device_inputs[0])
            torch.spyre.synchronize()
            warmed_plans = set(callers)
            self.assertTrue(warmed_plans, "compiled workload did not launch a JobPlan")
            callers.clear()
            for t in threads:
                t.start()
            start.wait()
            deadline = time.monotonic() + 120
            for t in threads:
                t.join(max(0, deadline - time.monotonic()))
            self.assertFalse(any(t.is_alive() for t in threads), "launch threads hung")
        self.assertEqual(set(callers), warmed_plans)
        for thread_ids in callers.values():
            self.assertEqual(len(thread_ids), len(threads))
        torch.spyre.synchronize()

        self.assertEqual(errors, [])
        for output, pair in zip(results, inputs):
            torch.testing.assert_close(output.cpu(), fn(*pair), atol=0.01, rtol=0.1)

    def test_invalid_hcm_metadata_raises_during_launch(self):
        """Synchronous HostCompute failures propagate from launch_jobplan."""
        with tempfile.TemporaryDirectory() as tmpdir:
            job_exec_plan = [
                {
                    "command": "ComputeOnHost",
                    "properties": {
                        "ohandle": "output_buffer",
                        "size": "1024",
                        "ishape": ["0"],
                        "ihandle": "",
                        "hcm": {
                            "vdci": {},
                            "senConstants": [],
                        },
                    },
                },
                {
                    "command": "DataTransfer",
                    "properties": {
                        "dirn": "false",
                        "host_handle": "output_buffer",
                        "dev_ptr": "120259084288",
                        "size": "1024",
                    },
                },
                {
                    "command": "ComputeOnDevice",
                    "properties": {"job_bin_ptr": "120259084288"},
                },
            ]
            test_pk = tpk()
            spyrecode_dir = test_pk.create_mock_spyrecode(
                tmpdir, job_exec_plan=job_exec_plan
            )
            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)
            stream = torch.Stream("spyre")

            with stream:
                with pytest.raises(RuntimeError, match="Expect one DCI"):
                    torch_spyre._C.launch_jobplan(job_plan, [])

    @staticmethod
    def _payload_hcm(payload: bytes) -> dict:
        """Minimal valid HCM whose host compute output is exactly `payload`.

        A single SYMBOL_SUBSTITUTE dci (int8 src/dst, host-to-sen, no symbols)
        copies senConstants[0] verbatim into the output buffer. output_shape_ is
        in int8 elements and must be a multiple of 8. senConstants[1] is the
        empty trailer required by processComputeOnHostCommand.
        """
        return {
            "vdci": {
                "dsName_": "payload",
                "isMarker_": 0,
                "data_conversion_info_group_": [
                    {
                        "key": [],
                        "dci": {
                            "dsName_": "payload",
                            "isHostToSen_": 1,
                            "dataformat_src_": 8,
                            "dataformat_dst_": 8,
                            "dcOpName_": 6,
                            "pre_expand_dcsi_": [],
                            "pre_input_shape_": [],
                            "dcsi_": [],
                            "input_shape_": [],
                            "output_shape_": [len(payload)],
                            "post_slice_dcsi_": [],
                            "post_output_shape_": [],
                            "input_dimwise_ea_": [],
                            "output_dimwise_ea_": [],
                            "useSpi_": 0,
                            "usePca_": 0,
                            "usePadVal_": 0,
                            "inputPadVal_": 0,
                            "useWli_": 0,
                            "dmdi_": {"perTensorInfo": []},
                            "ssi_": {
                                "value_and_locs_": [],
                                "inputSym_": [],
                                "unSubstitutedFlitStartOffset_": 0,
                            },
                        },
                    }
                ],
                "group_tags_": [],
                "inputSym_": [],
                "dciIdxSym_": [],
                "variableDefs_": [],
            },
            "senConstants": [{"senconst_": payload.hex()}, {"senconst_": ""}],
        }

    def test_host_compute_produces_nonzero_payload(self):
        """A valid zero-symbol HCM runs through flex and emits its payload.

        prepare_kernel rejects a HostCompute+H2D-only plan (the validator
        requires a following Compute, see test_prepare_host_compute_sequence)
        and executing a Compute from a mock SpyreCode faults the device, so
        this drives the same flex host-compute path as
        JobPlanStepHostCompute::construct through the _host_compute_bytes seam.
        The payload is non-zero so a no-op producer cannot pass.
        """
        payload = b"\xab" * 16
        correction_size = 128
        out = torch_spyre._C._host_compute_bytes(
            json.dumps(self._payload_hcm(payload)), correction_size
        )
        self.assertEqual(len(out), correction_size)
        self.assertEqual(out[: len(payload)], payload)
        self.assertEqual(
            out[len(payload) :], b"\x00" * (correction_size - len(payload))
        )

    def test_host_compute_invalid_hcm_raises(self):
        """An HCM with no DCI is rejected by the host compute path."""
        with self.assertRaisesRegex(RuntimeError, "Expect one DCI"):
            torch_spyre._C._host_compute_bytes(
                json.dumps({"vdci": {}, "senConstants": []}), 128
            )

    @pytest.mark.skipif(
        os.environ.get("SPYRE_CORRECTION_ARENA_DEPTH") != "1",
        reason="requires SPYRE_CORRECTION_ARENA_DEPTH=1 at process startup",
    )
    def test_host_reader_releases_gil_while_waiting_for_arena(self):
        """Python can release the slot that a C++ host reader is waiting for."""
        payload = b"\x53" * 16
        hcm = json.dumps(self._payload_hcm(payload))
        # Initialize the runtime with the process's configured arena depth.
        torch_spyre._C._host_compute_bytes(hcm, 128)
        torch.spyre.synchronize()
        reader_stream = torch.Stream("spyre")
        with reader_stream, _deadlock_deadline(30):
            held = None
            reader = None
            result = []
            errors = []
            try:
                _, _, capacity = torch_spyre._C._correction_arena_usage()
                if capacity != 1:
                    self.skipTest("requires an effective pooled correction arena depth of 1")
                held = torch_spyre._C._reserve_corrections_for_test([1024])
                self.assertEqual(torch_spyre._C._correction_arena_usage(), (1, 0, 1))

                def read():
                    try:
                        with reader_stream:
                            result.append(torch_spyre._C._host_compute_bytes(hcm, 128))
                    except Exception as error:  # noqa: BLE001
                        errors.append(error)

                reader = threading.Thread(target=read)
                reader.start()
                deadline = time.monotonic() + 5
                while torch_spyre._C._correction_arena_usage()[1] != 1:
                    self.assertLess(time.monotonic(), deadline, "reader never waited")
                    time.sleep(0.001)
                self.assertTrue(reader.is_alive())
                self.assertEqual(result, [])
                # Reaching here while the reader is blocked proves GIL progress.
                held = None
                reader.join(timeout=5)
                self.assertFalse(reader.is_alive())
                self.assertEqual(errors, [])
                self.assertEqual(result, [payload + b"\x00" * 112])
                self.assertEqual(torch_spyre._C._correction_arena_usage()[:2], (0, 0))
            finally:
                held = None
                if reader is not None:
                    reader.join(timeout=5)
                torch.spyre.synchronize()


def _build_d2h_jobplan(tmpdir: str, dev_ptr: int, size_bytes: int):
    """Build a JobPlan with a single D2H DataTransfer step from dev_ptr.

    prepare_kernel resolves a D2H whose dev_ptr is in a tensor segment into
    JobPlanStepD2H whose device address is looked up from the launch args at
    launch time.  This lets us drive that deferred path with mock SpyreCode
    instead of relying on a particular backend-compiler output.
    """
    spyrecode_dir = os.path.join(tmpdir, "spyreCodeDir")
    os.makedirs(spyrecode_dir, exist_ok=True)

    spyrecode_json = {
        "JobPreparationPlan": [
            {
                "command": "Allocate",
                "properties": {"static_size": "1024", "dynamic_size": "0"},
            },
            {
                "command": "InitTransfer",
                "properties": {
                    "init_bin_file": "init_binary.bin",
                    "dev_ptr": "120259084288",
                    "size": "1024",
                },
            },
        ],
        "JobExecPlan": [
            {
                "command": "DataTransfer",
                "properties": {
                    "dirn": "true",  # D2H
                    "host_handle": "d2h_output",
                    "dev_ptr": str(dev_ptr),
                    "size": str(size_bytes),
                },
            },
        ],
    }
    with open(os.path.join(spyrecode_dir, "spyrecode.json"), "w") as f:
        json.dump(spyrecode_json, f)
    with open(os.path.join(spyrecode_dir, "init_binary.bin"), "wb") as f:
        f.write(b"\x00" * 1024)

    return torch_spyre._C.prepare_kernel(spyrecode_dir)  # type: ignore[attr-defined]


class TestD2HFromTensorSegment(TestCase):
    """Drive the D2H path via prepare_kernel +
    launch_jobplan with mock SpyreCode.
    """

    @pytest.fixture(autouse=True)
    def _prepare_with_symbolic_args(self):
        torch.zeros(1, device="spyre")
        old_val = os.environ.get("BUNDLE_SYMBOLIC_ARGS")
        os.environ["BUNDLE_SYMBOLIC_ARGS"] = "0"
        try:
            yield
        finally:
            if old_val is None:
                os.environ.pop("BUNDLE_SYMBOLIC_ARGS", None)
            else:
                os.environ["BUNDLE_SYMBOLIC_ARGS"] = old_val

    def test_tensor_segment_d2h_out_of_range(self):
        """Reject a D2H tensor segment with no corresponding launch argument."""
        with tempfile.TemporaryDirectory() as tmpdir:
            job_plan = _build_d2h_jobplan(tmpdir, 34359738368, 128)
            assert job_plan.get_step_type(0) == "D2H"

            inp = torch.zeros(128, dtype=torch.float16, device="spyre")
            out = torch.zeros(128, dtype=torch.float16, device="spyre")
            with pytest.raises(
                RuntimeError, match="D2H tensor-segment lookup out of range"
            ):
                torch_spyre._C.launch_jobplan(job_plan, [inp, out])

    def test_tensor_segment_d2h(self):
        """D2H from tensor segment zero completes before its buffers are freed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            job_plan = _build_d2h_jobplan(tmpdir, 0, 128)
            assert job_plan.get_step_type(0) == "D2H"

            inp = torch.zeros(128, dtype=torch.float16, device="spyre")
            out = torch.zeros(128, dtype=torch.float16, device="spyre")
            try:
                torch_spyre._C.launch_jobplan(job_plan, [inp, out])
            finally:
                # The plan owns the host destination; launch_jobplan is asynchronous.
                # Drain while the plan and tensors are still alive, even on failure.
                torch.spyre.synchronize()

    def test_tensor_segment_d2h_out_of_bounds(self):
        """Reject a D2H range extending beyond the tensor allocation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            job_plan = _build_d2h_jobplan(tmpdir, 256, 128)
            assert job_plan.get_step_type(0) == "D2H"

            inp = torch.zeros(128, dtype=torch.float16, device="spyre")
            out = torch.zeros(128, dtype=torch.float16, device="spyre")
            with pytest.raises(RuntimeError, match="D2H transfer out of bounds"):
                torch_spyre._C.launch_jobplan(job_plan, [inp, out])


class TestSymbolicArg(TestCase):
    """Unit tests for the SymbolicArg typed payload."""

    def test_kdimension_entry_is_no_longer_refused(self):
        """A kDimension entry traverses Python, pybind, LaunchContext, construct.

        It used to assert construct() raised "kDimension is not yet
        implemented". That slot is implemented now, so the thing left to pin is
        that the refusal is gone.

        Deliberately not asserting what happens instead. The mock's artifact
        declares no symbol inputs, so the backend currently reports a count
        mismatch, and that is a property of the fixture rather than of the
        carrier path. Asserting it would make this test fail again the day the
        fixture or the backend message changes. Either outcome is fine here: the
        call succeeding is correct, and so is it failing for an environment
        reason. Only the old refusal is a regression.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = tpk().create_mock_spyrecode(
                tmpdir, exec_command="ComputeOnHost"
            )
            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            t = torch.zeros(64, dtype=torch.float16, device="spyre")
            payload = [
                torch_spyre._C.SymbolicArg(
                    kind=torch_spyre._C.SymbolicArgKind.kDimension,
                    tensor_id=0,
                    dim_index=0,
                )
            ]

            stream = torch.Stream("spyre")
            with stream:
                try:
                    torch_spyre._C.launch_jobplan(job_plan, [t], symbolic_args=payload)
                except RuntimeError as exc:
                    self.assertNotIn("kDimension is not yet implemented", str(exc))

    def test_symbolic_arg_attributes_and_repr_roundtrip(self):
        """SymbolicArg fields and repr survive pybind construction.

        No hardware required — pure Python boundary check.
        """
        addr_arg = torch_spyre._C.SymbolicArg(
            kind=torch_spyre._C.SymbolicArgKind.kAddress,
            tensor_id=1,
        )
        self.assertEqual(addr_arg.kind, torch_spyre._C.SymbolicArgKind.kAddress)
        self.assertEqual(addr_arg.tensor_id, 1)
        self.assertEqual(addr_arg.dim_index, -1)
        self.assertEqual(addr_arg.value, -1)

        dim_arg = torch_spyre._C.SymbolicArg(
            kind=torch_spyre._C.SymbolicArgKind.kDimension,
            tensor_id=0,
            dim_index=2,
            value=48,
        )
        self.assertEqual(dim_arg.kind, torch_spyre._C.SymbolicArgKind.kDimension)
        self.assertEqual(dim_arg.tensor_id, 0)
        self.assertEqual(dim_arg.dim_index, 2)
        self.assertEqual(dim_arg.value, 48)

        r = repr(addr_arg)
        self.assertIn("tensor_id=1", r)
        self.assertIn("dim_index=-1", r)

    def test_tensor_id_out_of_range_raises(self):
        """A payload entry whose tensor_id exceeds the tensor list length
        raises a loud bounds-check error rather than silently reading OOB.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = tpk().create_mock_spyrecode(
                tmpdir, exec_command="ComputeOnHost"
            )
            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            t = torch.zeros(64, dtype=torch.float16, device="spyre")
            # tensor list has 1 entry (index 0); tensor_id=5 is out of range
            payload = [
                torch_spyre._C.SymbolicArg(
                    kind=torch_spyre._C.SymbolicArgKind.kAddress,
                    tensor_id=5,
                )
            ]

            stream = torch.Stream("spyre")
            with stream:
                with pytest.raises(
                    RuntimeError, match="symbolic_args tensor_id out of range"
                ):
                    torch_spyre._C.launch_jobplan(job_plan, [t], symbolic_args=payload)

    def test_kaddress_ordering_forward_and_reversed_differ(self):
        """Forward and reversed payloads over two tensors produce different
        resolved vectors, each matching the expected per-slot address.

        Uses _resolve_symbolic_args, which calls
        JobPlanStepHostCompute::resolveSymbolicArgs -- the same function used
        by the typed-payload resolution path at launch time -- so the result is
        identical to what would be passed to deeptools.
        """
        t0 = torch.zeros(64, dtype=torch.float16, device="spyre")
        t1 = torch.zeros(64, dtype=torch.float16, device="spyre")

        kAddr = torch_spyre._C.SymbolicArgKind.kAddress

        # Ground-truth address for each tensor: resolve each alone at slot 0
        # so the result is independent of ordering.
        addr_t0 = torch_spyre._C._resolve_symbolic_args(
            [t0], [torch_spyre._C.SymbolicArg(kind=kAddr, tensor_id=0)]
        )[0]
        addr_t1 = torch_spyre._C._resolve_symbolic_args(
            [t1], [torch_spyre._C.SymbolicArg(kind=kAddr, tensor_id=0)]
        )[0]

        # Tensors must be at distinct addresses -- if they coincidentally share
        # one the reversed payload would produce the same vector and the
        # ordering assertion would be meaningless.
        self.assertNotEqual(
            addr_t0,
            addr_t1,
            "t0 and t1 share a device address; ordering test would be meaningless",
        )

        payload_fwd = [
            torch_spyre._C.SymbolicArg(kind=kAddr, tensor_id=0),
            torch_spyre._C.SymbolicArg(kind=kAddr, tensor_id=1),
        ]
        payload_rev = [
            torch_spyre._C.SymbolicArg(kind=kAddr, tensor_id=1),
            torch_spyre._C.SymbolicArg(kind=kAddr, tensor_id=0),
        ]

        resolved_fwd = torch_spyre._C._resolve_symbolic_args([t0, t1], payload_fwd)
        resolved_rev = torch_spyre._C._resolve_symbolic_args([t0, t1], payload_rev)

        # The two vectors must differ.
        self.assertNotEqual(
            resolved_fwd,
            resolved_rev,
            "Forward and reversed payloads produced identical resolved vectors",
        )

        # Forward: slot 0 -> t0, slot 1 -> t1.
        self.assertEqual(
            resolved_fwd[0], addr_t0, "slot 0 of forward payload must be addr_t0"
        )
        self.assertEqual(
            resolved_fwd[1], addr_t1, "slot 1 of forward payload must be addr_t1"
        )

        # Reversed: slot 0 -> t1, slot 1 -> t0.
        self.assertEqual(
            resolved_rev[0], addr_t1, "slot 0 of reversed payload must be addr_t1"
        )
        self.assertEqual(
            resolved_rev[1], addr_t0, "slot 1 of reversed payload must be addr_t0"
        )

    def test_a_kdimension_slot_resolves_to_the_logical_size(self):
        """A kDimension slot resolves to that tensor's logical size on the dim.

        Read through _resolve_symbolic_args, so this is the value the launch
        path binds rather than a hand-built one. Logical is the load-bearing
        word: under a max-strided reservation the allocation is larger than the
        logical extent, and a trip count built from the allocated extent would
        run the maximum number of iterations on every call while still looking
        correct.

        The three dims are deliberately different sizes, so reading the wrong
        one shows up as a wrong number rather than as a coincidence.
        """
        t = torch.zeros(2, 3, 64, dtype=torch.float16, device="spyre")
        kdim = torch_spyre._C.SymbolicArgKind.kDimension

        for dim, expected in enumerate(t.shape):
            resolved = torch_spyre._C._resolve_symbolic_args(
                [t],
                [torch_spyre._C.SymbolicArg(kind=kdim, tensor_id=0, dim_index=dim)],
            )
            self.assertEqual(resolved, [expected], f"dim_index={dim}")

    def test_address_and_dimension_slots_resolve_in_one_payload(self):
        """One payload carrying both kinds resolves each in its own slot.

        The resolved vector holds two kinds of value, so anything that assumes
        a single kind fails here rather than at a launch.
        """
        t = torch.zeros(2, 3, 64, dtype=torch.float16, device="spyre")
        kaddr = torch_spyre._C.SymbolicArgKind.kAddress
        kdim = torch_spyre._C.SymbolicArgKind.kDimension

        addr = torch_spyre._C._resolve_symbolic_args(
            [t], [torch_spyre._C.SymbolicArg(kind=kaddr, tensor_id=0)]
        )[0]

        resolved = torch_spyre._C._resolve_symbolic_args(
            [t],
            [
                torch_spyre._C.SymbolicArg(kind=kdim, tensor_id=0, dim_index=1),
                torch_spyre._C.SymbolicArg(kind=kaddr, tensor_id=0),
                torch_spyre._C.SymbolicArg(kind=kdim, tensor_id=0, dim_index=2),
            ],
        )
        self.assertEqual(resolved, [3, addr, 64])

    def test_a_dim_index_out_of_range_is_refused(self):
        """The refusal names the slot, the index and the rank it was given."""
        t = torch.zeros(2, 3, 64, dtype=torch.float16, device="spyre")
        kdim = torch_spyre._C.SymbolicArgKind.kDimension

        with pytest.raises(RuntimeError, match="dim_index 3 is out of range"):
            torch_spyre._C._resolve_symbolic_args(
                [t],
                [torch_spyre._C.SymbolicArg(kind=kdim, tensor_id=0, dim_index=3)],
            )

    def test_a_size_inside_the_declared_contract_resolves(self):
        """With the contract on the slot, a size that is a positive multiple of
        the granularity and at most the maximum resolves as before."""
        kdim = torch_spyre._C.SymbolicArgKind.kDimension
        t = torch.zeros(128, 64, dtype=torch.float16, device="spyre")

        resolved = torch_spyre._C._resolve_symbolic_args(
            [t],
            [
                torch_spyre._C.SymbolicArg(
                    kind=kdim, tensor_id=0, dim_index=0, granularity=64, max_value=512
                )
            ],
        )
        self.assertEqual(resolved, [128])

    def test_a_size_outside_the_declared_contract_is_refused(self):
        """The backstop at the launch. The in-trace range checks and the
        declaring transfer enforce the contract first; a path that reaches the
        launch without them fails here, loudly, instead of running a trip count
        the bundle was not built for. Zero rows matters on its own: the backend
        clamps the trip count only from above, so a divisibility check alone
        would let an empty tensor run one tile."""
        kdim = torch_spyre._C.SymbolicArgKind.kDimension

        for rows in (0, 65, 520):
            # empty, not zeros: the device cannot fill a zero-row tensor, and the
            # values are never read here.
            t = torch.empty((rows, 64), dtype=torch.float16, device="spyre")
            with pytest.raises(RuntimeError, match="outside the declared contract"):
                torch_spyre._C._resolve_symbolic_args(
                    [t],
                    [
                        torch_spyre._C.SymbolicArg(
                            kind=kdim,
                            tensor_id=0,
                            dim_index=0,
                            granularity=64,
                            max_value=512,
                        )
                    ],
                )

    def test_a_slot_without_a_contract_is_not_checked(self):
        """A hand-built descriptor with the defaults carries no contract, and
        then any size resolves, which is what the tests above rely on."""
        kdim = torch_spyre._C.SymbolicArgKind.kDimension
        t = torch.zeros(65, 64, dtype=torch.float16, device="spyre")

        resolved = torch_spyre._C._resolve_symbolic_args(
            [t], [torch_spyre._C.SymbolicArg(kind=kdim, tensor_id=0, dim_index=0)]
        )
        self.assertEqual(resolved, [65])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
