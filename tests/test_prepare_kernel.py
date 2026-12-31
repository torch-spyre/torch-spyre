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

"""Tests for PrepareKernel Python bindings and JobPlan verification."""

import base64
import copy
import hashlib
import json
import os
import tempfile
import uuid

import pytest
import torch
import torch_spyre


@pytest.fixture(scope="module")
def initialize_runtime():
    """Initialize Spyre runtime before running tests."""
    # Initialize torch with spyre device to start runtime
    torch.zeros(1, device="spyre")
    yield
    # Runtime cleanup happens automatically


@pytest.fixture
def registry_key(request):
    """Derive a reproducible canonical key from the current test node."""
    digest = hashlib.sha256(request.node.nodeid.encode("utf-8")).digest()[:10]
    return base64.b32encode(digest).decode("ascii").lower()


def _registry_event_name(key):
    return f"spyre_kernel_v1_registry_test_{key}"


def test_kernel_provenance_registry_insert_and_duplicate(registry_key):
    event_name = _registry_event_name(registry_key)
    before = torch_spyre._C.kernel_provenance_registry_stats()

    assert torch_spyre._C.register_kernel_provenance(event_name, ["11", "12"])
    after_insert = torch_spyre._C.kernel_provenance_registry_stats()
    assert after_insert["entries"] == before["entries"] + 1

    assert torch_spyre._C.register_kernel_provenance(event_name, ["11", "12"])
    after_duplicate = torch_spyre._C.kernel_provenance_registry_stats()
    assert after_duplicate["entries"] == after_insert["entries"]
    assert after_duplicate["conflicts"] == after_insert["conflicts"]
    before_lookup = torch_spyre._C.kernel_provenance_registry_stats()
    assert torch_spyre._C.lookup_kernel_provenance(registry_key) == ["11", "12"]
    after_lookup = torch_spyre._C.kernel_provenance_registry_stats()
    assert after_lookup["hits"] == before_lookup["hits"] + 1


def test_kernel_provenance_registry_rejects_conflict_without_overwrite(registry_key):
    event_name = _registry_event_name(registry_key)
    assert torch_spyre._C.register_kernel_provenance(event_name, ["21"])
    before = torch_spyre._C.kernel_provenance_registry_stats()

    assert not torch_spyre._C.register_kernel_provenance(event_name, ["22"])

    after = torch_spyre._C.kernel_provenance_registry_stats()
    assert after["entries"] == before["entries"]
    assert after["conflicts"] == before["conflicts"] + 1
    assert torch_spyre._C.lookup_kernel_provenance(registry_key) == ["21"]


def test_kernel_provenance_registry_miss_and_unparseable_name(registry_key):
    before = torch_spyre._C.kernel_provenance_registry_stats()
    assert torch_spyre._C.lookup_kernel_provenance(registry_key) is None
    after_miss = torch_spyre._C.kernel_provenance_registry_stats()
    assert after_miss["misses"] == before["misses"] + 1

    assert not torch_spyre._C.register_kernel_provenance("not_an_event", ["31"])
    after_invalid = torch_spyre._C.kernel_provenance_registry_stats()
    assert after_invalid["entries"] == after_miss["entries"]
    assert after_invalid["conflicts"] == after_miss["conflicts"]


@pytest.mark.usefixtures("initialize_runtime")
class TestPrepareKernel:
    """Test suite for PrepareKernel and JobPlan bindings."""

    def create_mock_spyrecode(
        self,
        tmpdir,
        exec_command="ComputeOnDevice",
        exec_properties=None,
        job_exec_plan=None,
        static_size="1024",
        dynamic_size="0",
    ):
        """Create a mock SpyreCode directory structure for testing.

        Args:
            tmpdir: Temporary directory path
            exec_command: Command type for JobExecPlan (default: "ComputeOnDevice")
            exec_properties: Properties dict for the exec command (default: auto-generated)
            job_exec_plan: Full JobExecPlan to use verbatim (default: auto-generated)
            static_size: Allocate 'static_size' property -- the segment-7 program
                allocation made once during PrepareKernel
            dynamic_size: Allocate 'dynamic_size' property -- the segment-6 region
                allocated per launch ("0" means the job has no dynamic region)

        Returns:
            Path to the SpyreCode directory
        """
        spyrecode_dir = os.path.join(tmpdir, "spyreCodeDir")
        os.makedirs(spyrecode_dir, exist_ok=True)

        # Auto-generate properties if not provided
        if job_exec_plan is None:
            if exec_properties is None:
                if exec_command == "ComputeOnDevice":
                    exec_properties = {"job_bin_ptr": "120259084288"}
                elif exec_command == "ComputeOnHost":
                    exec_properties = {
                        "ohandle": "output_buffer",
                        "size": "1024",
                        "ishape": ["64", "16"],
                        "ihandle": "",
                        "hcm": {"vdci": {}, "senConstants": []},
                    }

            # Build JobExecPlan
            job_exec_plan = [{"command": exec_command, "properties": exec_properties}]

            # If ComputeOnHost, add required H2D and Compute steps
            if exec_command == "ComputeOnHost":
                # Add H2D transfer (transfers output_buffer to device)
                job_exec_plan.append(
                    {
                        "command": "DataTransfer",
                        "properties": {
                            "dirn": "false",
                            "host_handle": "output_buffer",
                            "dev_ptr": "120259084288",
                            "size": "1024",
                        },
                    }
                )
                # Add Compute step
                job_exec_plan.append(
                    {
                        "command": "ComputeOnDevice",
                        "properties": {"job_bin_ptr": "120259084288"},
                    }
                )
        else:
            job_exec_plan = copy.deepcopy(job_exec_plan)

        # Create a minimal spyrecode.json
        spyrecode_json = {
            "JobPreparationPlan": [
                {
                    "command": "Allocate",
                    "properties": {
                        "static_size": static_size,
                        "dynamic_size": dynamic_size,
                    },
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
            "JobExecPlan": job_exec_plan,
        }

        # Write spyrecode.json
        with open(os.path.join(spyrecode_dir, "spyrecode.json"), "w") as f:
            json.dump(spyrecode_json, f, indent=2)

        # Create a dummy binary file
        with open(os.path.join(spyrecode_dir, "init_binary.bin"), "wb") as f:
            f.write(b"\x00" * 1024)

        return spyrecode_dir

    def test_prepare_kernel_basic(self):
        """Test basic PrepareKernel functionality."""
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(tmpdir)

            # Call prepare_kernel
            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            # Verify JobPlan was created
            assert job_plan is not None
            assert isinstance(job_plan, torch_spyre._C.JobPlan)

    def test_job_plan_num_steps(self):
        """Test JobPlan.num_steps() method."""
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(tmpdir)
            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            # Should have 1 step (ComputeOnDevice)
            assert job_plan.num_steps() == 1

    def test_job_plan_allocation_size(self):
        """Test JobPlan.job_allocation_size() method."""
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(tmpdir)
            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            # Should match the allocated static size (1024 bytes)
            assert job_plan.job_allocation_size() == 1024

    def test_job_plan_dynamic_size_defaults_to_zero(self):
        """A job with no dynamic region reports dynamic_size() == 0.

        0 is what makes SpyreStream::launch() skip the per-launch segment-6
        allocation entirely, so this is the "no dynamic region" contract and not
        just an uninitialized default.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(tmpdir, dynamic_size="0")
            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            assert job_plan.dynamic_size() == 0

    def test_job_plan_static_and_dynamic_sizes_are_independent(self):
        """static_size and dynamic_size are parsed into separate fields.

        Uses two distinct values so a swapped assignment in executeAllocate --
        which would leave both accessors "working" under equal sizes -- fails
        here instead of silently sizing segment 6 from the segment-7 number.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, static_size="1024", dynamic_size="2048"
            )
            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            assert job_plan.job_allocation_size() == 1024
            assert job_plan.dynamic_size() == 2048

    def test_job_plan_repr_reports_dynamic_size(self):
        """__repr__ surfaces dynamic_size alongside the static allocation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, static_size="1024", dynamic_size="2048"
            )
            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            r = repr(job_plan)
            assert "dynamic_size=2048" in r
            assert "job_allocation_size=1024" in r

    def test_allocate_missing_static_size(self):
        """Allocate without 'static_size' is rejected by name.

        The property is required with no fallback to the pre-segment-6 'size'
        key, so a producer that still emits 'size' must fail loudly rather than
        allocate 0 bytes on segment 7.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self._write_spyrecode_with_allocate_props(
                tmpdir, {"size": "1024", "dynamic_size": "0"}
            )

            with pytest.raises(
                RuntimeError,
                match="Allocate command missing 'static_size' property",
            ):
                torch_spyre._C.prepare_kernel(spyrecode_dir)

    def test_stoull_allocate_negative_dynamic_size(self):
        """A negative 'dynamic_size' is rejected by its own safe_stoull call.

        static_size is left valid so the failure is attributable to the
        dynamic_size parse: the two sizes go through separate safe_stoull calls
        with separate error labels.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self._write_spyrecode_with_allocate_props(
                tmpdir, {"static_size": "1024", "dynamic_size": "-8"}
            )

            with pytest.raises(
                RuntimeError,
                match=(
                    "Invalid Allocate dynamic size value '-8': "
                    "negative value not allowed for unsigned integer"
                ),
            ):
                torch_spyre._C.prepare_kernel(spyrecode_dir)

    def test_allocate_missing_dynamic_size(self):
        """Allocate without 'dynamic_size' is rejected by name.

        dynamic_size is mandatory rather than defaulted, so a producer emitting
        only static_size is a real failure mode worth pinning.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self._write_spyrecode_with_allocate_props(
                tmpdir, {"static_size": "1024"}
            )

            with pytest.raises(
                RuntimeError,
                match="Allocate command missing 'dynamic_size' property",
            ):
                torch_spyre._C.prepare_kernel(spyrecode_dir)

    def _write_spyrecode_with_allocate_props(self, tmpdir, allocate_props):
        """Write mock SpyreCode whose Allocate carries exactly allocate_props.

        create_mock_spyrecode always emits both size keys, so it cannot express
        an Allocate with a property missing; this writes the JSON directly.
        """
        spyrecode_dir = os.path.join(tmpdir, "spyreCodeDir")
        os.makedirs(spyrecode_dir, exist_ok=True)

        spyrecode_json = {
            "JobPreparationPlan": [
                {"command": "Allocate", "properties": allocate_props},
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
                    "command": "ComputeOnDevice",
                    "properties": {"job_bin_ptr": "120259084288"},
                }
            ],
        }

        with open(os.path.join(spyrecode_dir, "spyrecode.json"), "w") as f:
            json.dump(spyrecode_json, f, indent=2)
        with open(os.path.join(spyrecode_dir, "init_binary.bin"), "wb") as f:
            f.write(b"\x00" * 1024)

        return spyrecode_dir

    def test_job_plan_step_type(self):
        """Test JobPlan.get_step_type() method."""
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(tmpdir)
            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            # First step should be ComputeSpecialize
            assert job_plan.get_step_type(0) == "Compute"

    def test_profiler_event_name_overrides_spyrecode_name_and_adds_step_suffix(self):
        """Compiler provenance name identifies every device-compute step."""
        profiler_event_name = "spyre_kernel_v1_fused_mm_" + "a" * 16
        job_exec_plan = [
            {
                "command": "ComputeOnDevice",
                "properties": {
                    "job_bin_ptr": "120259084288",
                    "name": "legacy_name",
                },
            },
            {
                "command": "ComputeOnDevice",
                "properties": {"job_bin_ptr": "120259084288"},
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, job_exec_plan=job_exec_plan
            )

            job_plan = torch_spyre._C.prepare_kernel(
                spyrecode_dir,
                profiler_event_name=profiler_event_name,
            )

            assert job_plan.get_step_name(0) == f"{profiler_event_name}#0"
            assert job_plan.get_step_name(1) == f"{profiler_event_name}#1"

    def test_profiler_event_name_accepts_exact_aiupti_limit(self):
        """The finalized name may fill the AIUPTI buffer through byte 127."""
        suffix = "#0"
        profiler_event_name = "p" * (
            torch_spyre._C.AIUPTI_ACTIVITY_NAME_MAX_BYTES - len(suffix)
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(tmpdir)

            job_plan = torch_spyre._C.prepare_kernel(
                spyrecode_dir,
                profiler_event_name=profiler_event_name,
            )

            assert job_plan.get_step_name(0) == profiler_event_name + suffix

    def test_profiler_event_name_rejects_final_name_over_aiupti_limit(self):
        """The C++ boundary checks the name after adding the step suffix."""
        suffix = "#0"
        profiler_event_name = "p" * (
            torch_spyre._C.AIUPTI_ACTIVITY_NAME_MAX_BYTES - len(suffix) + 1
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(tmpdir)

            with pytest.raises(
                RuntimeError,
                match="profiler-visible compute name exceeds AIUPTI limit",
            ):
                torch_spyre._C.prepare_kernel(
                    spyrecode_dir,
                    profiler_event_name=profiler_event_name,
                )

    def test_spyrecode_compute_name_is_preserved_without_profiler_event_name(self):
        """Existing named SpyreCode plans retain their current behavior."""
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir,
                exec_properties={
                    "job_bin_ptr": "120259084288",
                    "name": "legacy_name",
                },
            )

            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            assert job_plan.get_step_name(0) == "legacy_name"

    def test_overlong_spyrecode_compute_name_remains_backend_controlled(self):
        """A backend label over the provenance limit must not fail preparation."""
        backend_name = "b" * (torch_spyre._C.AIUPTI_ACTIVITY_NAME_MAX_BYTES + 1)
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir,
                exec_properties={
                    "job_bin_ptr": "120259084288",
                    "name": backend_name,
                },
            )

            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            assert job_plan.get_step_name(0) == backend_name

    def test_overlong_directory_compute_name_fallback_does_not_fail(self):
        """Graceful provenance fallback must not make preparation fatal."""
        prefix = "k" * torch_spyre._C.AIUPTI_ACTIVITY_NAME_MAX_BYTES
        with tempfile.TemporaryDirectory(prefix=prefix) as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(tmpdir)

            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            expected = os.path.join(
                os.path.basename(tmpdir),
                "bundle.mlir#0",
            )
            assert len(expected) > torch_spyre._C.AIUPTI_ACTIVITY_NAME_MAX_BYTES
            assert job_plan.get_step_name(0) == expected

    def test_directory_compute_name_fallback_is_preserved(self):
        """Older unnamed plans retain the directory-derived fallback."""
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(tmpdir)

            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            expected = os.path.join(
                os.path.basename(tmpdir),
                "bundle.mlir#0",
            )
            assert job_plan.get_step_name(0) == expected

    def test_prepare_kernel_invalid_directory(self):
        """Test PrepareKernel with invalid directory."""
        with pytest.raises(RuntimeError, match="SpyreCode directory does not exist"):
            torch_spyre._C.prepare_kernel("/nonexistent/directory")

    def test_prepare_kernel_missing_json(self):
        """Test PrepareKernel with missing spyrecode.json."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create directory but no spyrecode.json
            with pytest.raises(RuntimeError, match="spyrecode.json not found"):
                torch_spyre._C.prepare_kernel(tmpdir)

    def test_job_plan_step_index_out_of_range(self):
        """Test JobPlan methods with out-of-range index."""
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(tmpdir)
            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            # Should raise error for out-of-range index
            with pytest.raises(RuntimeError, match="Step index out of range"):
                job_plan.get_step_type(999)

    @pytest.mark.parametrize("num_corrections", [1, 2, 3])
    @pytest.mark.parametrize(
        "following_step", ["ComputeOnDevice", "DataTransfer", None]
    )
    def test_prepare_host_compute_sequence(self, num_corrections, following_step):
        """Multiple correction blobs must prepare before the device compute."""
        job_exec_plan = []
        for i in range(num_corrections):
            job_exec_plan.extend(
                [
                    {
                        "command": "ComputeOnHost",
                        "properties": {
                            "ohandle": f"correction{i}",
                            "size": "256",
                            "ishape": ["0"],
                            "ihandle": "",
                            "hcm": {"vdci": {}, "senConstants": []},
                        },
                    },
                    {
                        "command": "DataTransfer",
                        "properties": {
                            "dirn": "false",
                            "host_handle": f"correction{i}",
                            "dev_ptr": str(120259084288 + i * 256),
                            "size": "256",
                        },
                    },
                ]
            )

        if following_step == "ComputeOnDevice":
            job_exec_plan.append(
                {
                    "command": "ComputeOnDevice",
                    "properties": {"job_bin_ptr": "120259084288"},
                }
            )
        elif following_step == "DataTransfer":
            job_exec_plan.append(
                {
                    "command": "DataTransfer",
                    "properties": {
                        "dirn": "true",
                        "host_handle": "result",
                        "dev_ptr": "120259084288",
                        "size": "256",
                    },
                }
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, job_exec_plan=job_exec_plan
            )
            if following_step != "ComputeOnDevice":
                error = (
                    "Incomplete step sequence"
                    if following_step is None
                    else f"Step ordering violation at step {num_corrections}:"
                )
                with pytest.raises(RuntimeError, match=error):
                    torch_spyre._C.prepare_kernel(spyrecode_dir)
                return

            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)
            assert job_plan.num_steps() == num_corrections + 1
            assert [job_plan.get_step_type(i) for i in range(job_plan.num_steps())] == [
                "HostCompute"
            ] * num_corrections + ["Compute"]
            assert [
                job_plan.get_step_stream_role(i) for i in range(job_plan.num_steps())
            ] == ["Prep"] * num_corrections + ["Dev"]
            assert all(
                job_plan.get_step_pipeline_barrier(i)
                for i in range(job_plan.num_steps())
            )

    def test_prepare_emits_bare_split_triple(self):
        """prepare emits the bare split triple, independent of the flag.

        PrepareKernel emits the plain [HostCompute, H2D, Compute] triple with
        NO cross-stream event steps, carrying its by-type roles [Prep, Prep,
        Dev] -- so the launch router splits it across S_prep/S_dev while flex
        inserts the cross-stream RAW/WAR edges dynamically at enqueue. There is
        no plan rewrite and no event-step emission (3 steps, never 7).

        SPYRE_HAZARD_TRACKER only affects launch-time routing (whether the
        S_prep/S_dev split engages), never the prepared plan's shape, so this
        holds regardless of the flag.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, exec_command="ComputeOnHost"
            )
            # Must NOT raise: prepare emits the plain triple unconditionally
            # (the static-edge block and its region-count TORCH_CHECK are
            # gone), so nothing here depends on the program-region count.
            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            # Verify it has 2 steps (HostCompute-with-H2D merged, Compute)
            # The adjacent DataTransfer H2D is collapsed into the HostCompute step
            # by translateComputeOnHostWithH2D
            assert job_plan.num_steps() == 2
            assert [job_plan.get_step_type(i) for i in range(2)] == [
                "HostCompute",
                "Compute",
            ]
            # Roles are assigned by step type in the ctors, so the bare triple
            # already carries the split roles -- the split is real.
            assert [job_plan.get_step_stream_role(i) for i in range(2)] == [
                "Prep",
                "Dev",
            ]
            # pipeline_barrier stays True on EVERY step of the bare split:
            # overlap comes only from the S_prep/S_dev split + flex's dynamic
            # cross-stream events, never from relaxing a barrier.
            assert [job_plan.get_step_pipeline_barrier(i) for i in range(2)] == [
                True,
                True,
            ]

    def test_compute_on_host_missing_ohandle(self):
        """Test that missing ohandle field raises RuntimeError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            properties = {
                "size": "1024",
                "ishape": ["64", "16"],
                "ihandle": "",
                "hcm": {"vdci": {}, "senConstants": []},
            }
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, exec_command="ComputeOnHost", exec_properties=properties
            )

            with pytest.raises(
                RuntimeError, match="ComputeOnHost command missing 'ohandle' property"
            ):
                torch_spyre._C.prepare_kernel(spyrecode_dir)

    def test_compute_on_host_missing_size(self):
        """Test that missing size field raises RuntimeError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            properties = {
                "ohandle": "output_buffer",
                "ishape": ["64", "16"],
                "ihandle": "",
                "hcm": {"vdci": {}, "senConstants": []},
            }
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, exec_command="ComputeOnHost", exec_properties=properties
            )

            with pytest.raises(
                RuntimeError, match="ComputeOnHost command missing 'size' property"
            ):
                torch_spyre._C.prepare_kernel(spyrecode_dir)

    def test_compute_on_host_missing_ishape(self):
        """Test that missing ishape field raises RuntimeError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            properties = {
                "ohandle": "output_buffer",
                "size": "1024",
                "ihandle": "",
                "hcm": {"vdci": {}, "senConstants": []},
            }
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, exec_command="ComputeOnHost", exec_properties=properties
            )

            with pytest.raises(
                RuntimeError, match="ComputeOnHost command missing 'ishape' property"
            ):
                torch_spyre._C.prepare_kernel(spyrecode_dir)

    def test_compute_on_host_missing_ihandle(self):
        """Test that missing ihandle field raises RuntimeError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            properties = {
                "ohandle": "output_buffer",
                "size": "1024",
                "ishape": ["64", "16"],
                "hcm": {"vdci": {}, "senConstants": []},
            }
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, exec_command="ComputeOnHost", exec_properties=properties
            )

            with pytest.raises(
                RuntimeError, match="ComputeOnHost command missing 'ihandle' property"
            ):
                torch_spyre._C.prepare_kernel(spyrecode_dir)

    def test_compute_on_host_missing_hcm(self):
        """Test that missing hcm field raises RuntimeError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            properties = {
                "ohandle": "output_buffer",
                "size": "1024",
                "ishape": ["64", "16"],
                "ihandle": "",
            }
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, exec_command="ComputeOnHost", exec_properties=properties
            )

            with pytest.raises(
                RuntimeError, match="ComputeOnHost command missing 'hcm' property"
            ):
                torch_spyre._C.prepare_kernel(spyrecode_dir)

    def test_compute_on_host_malformed_hcm_string(self):
        """Test that malformed hcm (string instead of object) raises error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            properties = {
                "ohandle": "output_buffer",
                "size": "1024",
                "ishape": ["64", "16"],
                "ihandle": "",
                "hcm": "invalid_hcm_string",
            }
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, exec_command="ComputeOnHost", exec_properties=properties
            )

            # Should raise RuntimeError (exact message depends on JSON/import failure)
            with pytest.raises(RuntimeError):
                torch_spyre._C.prepare_kernel(spyrecode_dir)

    def test_compute_on_host_malformed_ishape_non_array(self):
        """Test that malformed ishape (non-array) raises RuntimeError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            properties = {
                "ohandle": "output_buffer",
                "size": "1024",
                "ishape": "64",
                "ihandle": "",
                "hcm": {"vdci": {}, "senConstants": []},
            }
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, exec_command="ComputeOnHost", exec_properties=properties
            )

            with pytest.raises(
                RuntimeError, match="ComputeOnHost 'ishape' must be an array"
            ):
                torch_spyre._C.prepare_kernel(spyrecode_dir)

    def test_compute_on_host_malformed_ishape_elements(self):
        """Test that malformed ishape elements (non-string) raises RuntimeError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            properties = {
                "ohandle": "output_buffer",
                "size": "1024",
                "ishape": [64, 16],
                "ihandle": "",
                "hcm": {"vdci": {}, "senConstants": []},
            }
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, exec_command="ComputeOnHost", exec_properties=properties
            )

            with pytest.raises(
                RuntimeError, match="ComputeOnHost 'ishape' elements must be strings"
            ):
                torch_spyre._C.prepare_kernel(spyrecode_dir)

    def test_compute_on_host_invalid_ihandle(self):
        """Test that invalid ihandle (non-existent buffer) raises RuntimeError.

        Verifies that when ihandle references a buffer name that was never
        created, a RuntimeError is raised with the buffer name in the error
        message.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            properties = {
                "ohandle": "output_buffer",
                "size": "1024",
                "ishape": ["64", "16"],
                "ihandle": "nonexistent_buffer",  # References a buffer that doesn't exist
                "hcm": {"vdci": {}, "senConstants": []},
            }
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, exec_command="ComputeOnHost", exec_properties=properties
            )

            with pytest.raises(
                RuntimeError,
                match="ihandle 'nonexistent_buffer' not found in pinned buffer map",
            ):
                torch_spyre._C.prepare_kernel(spyrecode_dir)

    def test_invalid_hcm_metadata_raises_runtime_error(self):
        """Invalid HCM metadata should raise a clean RuntimeError during prepare_kernel."""
        with tempfile.TemporaryDirectory() as tmpdir:
            properties = {
                "ohandle": "output_buffer",
                "size": "1024",
                "ishape": ["64", "16"],
                "ihandle": "",
                "hcm": {"vdci": "invalid", "senConstants": []},
            }
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, exec_command="ComputeOnHost", exec_properties=properties
            )

            with pytest.raises(
                RuntimeError,
                match="Failed to parse SpyreCode command: .*vdci field",
            ):
                torch_spyre._C.prepare_kernel(spyrecode_dir)

    def test_stoull_allocate_negative_size(self):
        """Test that negative static_size in Allocate command is rejected.

        dynamic_size is left valid so the failure is attributable to the
        static_size parse alone. Both sizes are validated before either is
        used
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            job_exec_plan = [
                {
                    "command": "ComputeOnDevice",
                    "properties": {"job_bin_ptr": "120259084288"},
                }
            ]

            spyrecode_dir = os.path.join(tmpdir, "spyreCodeDir")
            os.makedirs(spyrecode_dir, exist_ok=True)

            spyrecode_json = {
                "JobPreparationPlan": [
                    {
                        "command": "Allocate",
                        "properties": {
                            "static_size": "-1024",
                            "dynamic_size": "0",
                        },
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
                "JobExecPlan": job_exec_plan,
            }

            with open(os.path.join(spyrecode_dir, "spyrecode.json"), "w") as f:
                json.dump(spyrecode_json, f, indent=2)

            with open(os.path.join(spyrecode_dir, "init_binary.bin"), "wb") as f:
                f.write(b"\x00" * 1024)

            with pytest.raises(
                RuntimeError,
                match="negative value not allowed for unsigned integer",
            ):
                torch_spyre._C.prepare_kernel(spyrecode_dir)

    def test_stoull_allocate_negative_size_with_leading_whitespace(self):
        """Test that negative static_size with leading whitespace is rejected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            job_exec_plan = [
                {
                    "command": "ComputeOnDevice",
                    "properties": {"job_bin_ptr": "120259084288"},
                }
            ]

            spyrecode_dir = os.path.join(tmpdir, "spyreCodeDir")
            os.makedirs(spyrecode_dir, exist_ok=True)

            spyrecode_json = {
                "JobPreparationPlan": [
                    {
                        "command": "Allocate",
                        "properties": {
                            "static_size": "  -512",
                            "dynamic_size": "0",
                        },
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
                "JobExecPlan": job_exec_plan,
            }

            with open(os.path.join(spyrecode_dir, "spyrecode.json"), "w") as f:
                json.dump(spyrecode_json, f, indent=2)

            with open(os.path.join(spyrecode_dir, "init_binary.bin"), "wb") as f:
                f.write(b"\x00" * 1024)

            with pytest.raises(
                RuntimeError,
                match="negative value not allowed for unsigned integer",
            ):
                torch_spyre._C.prepare_kernel(spyrecode_dir)

    @staticmethod
    def _prepare_with_symbolic_args(spyrecode_dir, symbolic_args):
        """Run prepare_kernel with BUNDLE_SYMBOLIC_ARGS set, then restore it."""
        old_val = os.environ.get("BUNDLE_SYMBOLIC_ARGS")
        try:
            os.environ["BUNDLE_SYMBOLIC_ARGS"] = "1" if symbolic_args else "0"
            return torch_spyre._C.prepare_kernel(spyrecode_dir)
        finally:
            if old_val is None:
                os.environ.pop("BUNDLE_SYMBOLIC_ARGS", None)
            else:
                os.environ["BUNDLE_SYMBOLIC_ARGS"] = old_val

    def test_d2h_tensor_segment(self):
        """D2H from a tensor segment builds a (deferred) D2H step when
        addresses are bound (BUNDLE_SYMBOLIC_ARGS != "1")."""
        with tempfile.TemporaryDirectory() as tmpdir:
            properties = {
                "dirn": "true",
                "host_handle": "d2h_output",
                "dev_ptr": "0",
                "size": "1024",
            }
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, exec_command="DataTransfer", exec_properties=properties
            )

            job_plan = self._prepare_with_symbolic_args(
                spyrecode_dir, symbolic_args=False
            )

            assert job_plan.num_steps() == 1
            assert job_plan.get_step_type(0) == "D2H"

    def test_d2h_tensor_segment_symbolic(self):
        """D2H from a tensor segment is rejected under symbolic args: the
        transfer must go through the program segment in that mode."""
        with tempfile.TemporaryDirectory() as tmpdir:
            properties = {
                "dirn": "true",
                "host_handle": "d2h_output",
                "dev_ptr": "0",
                "size": "1024",
            }
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, exec_command="DataTransfer", exec_properties=properties
            )

            with pytest.raises(
                RuntimeError, match="D2H dev_ptr must be in program segment"
            ):
                self._prepare_with_symbolic_args(spyrecode_dir, symbolic_args=True)

    def test_pipeline_barrier_dma_steps_default_true(self):
        """H2D and D2H steps must carry pipeline_barrier=True by default."""
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, exec_command="ComputeOnHost"
            )
            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            # After merge: HostCompute(0) → Compute(1); no standalone H2D step.
            assert job_plan.num_steps() == 2
            assert job_plan.get_step_type(0) == "HostCompute"
            assert job_plan.get_step_type(1) == "Compute"
            assert job_plan.get_step_pipeline_barrier(0) is True, (
                "HostCompute (merged) must must carry pipeline_barrier=True by default"
            )
            assert job_plan.get_step_pipeline_barrier(1) is True, (
                "Compute step must carry pipeline_barrier=True by default"
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            # D2H: standalone DataTransfer with dirn="true"
            job_exec_plan = [
                {
                    "command": "DataTransfer",
                    "properties": {
                        "dirn": "true",
                        "host_handle": "output_buffer",
                        "dev_ptr": "120259084288",
                        "size": "1024",
                    },
                }
            ]
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, job_exec_plan=job_exec_plan
            )
            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            assert job_plan.get_step_type(0) == "D2H"
            assert job_plan.get_step_pipeline_barrier(0) is True, (
                "D2H step must carry pipeline_barrier=True by default"
            )

    def test_pipeline_barrier_correction_sequence(self):
        """Every step of the correction triple keeps barrier=True.

        The two-stream PoC preserves STRICT per-stream FIFO for ALL ops,
        including HostCompute: overlap comes from the S_prep/S_dev stream split
        plus flex's dynamic cross-stream RAW/WAR edges, NOT from relaxing any
        op's pipeline_barrier. So no step in the correction triple
        ([HostCompute, H2D, Compute]) may opt out of the barrier -- in
        particular HostCompute must NOT carry the old barrier=False.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, exec_command="ComputeOnHost"
            )
            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            # After the HC+H2D merge: HostCompute(0) → Compute(1)
            # The adjacent DataTransfer H2D is collapsed into the HostCompute step.
            assert job_plan.num_steps() == 2
            assert job_plan.get_step_type(0) == "HostCompute"
            assert job_plan.get_step_type(1) == "Compute"

            assert job_plan.get_step_pipeline_barrier(0) is True, (
                "HostCompute step must carry pipeline_barrier=True: it is a "
                "consumer of the correction H2D's seg-7 write (RAW hazard); "
                "Compute must wait for H2D. Inert."
            )
            assert job_plan.get_step_pipeline_barrier(1) is True, (
                "Compute step must carry pipeline_barrier=True: it is a "
                "consumer of the correction H2D's seg-7 write (RAW hazard); "
                "Compute must wait for H2D. Inert."
            )

    def test_pipeline_barrier_pure_compute_true(self):
        """A standalone ComputeOnDevice step must carry pipeline_barrier=True."""
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(tmpdir)
            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            assert job_plan.num_steps() == 1
            assert job_plan.get_step_type(0) == "Compute"
            assert job_plan.get_step_pipeline_barrier(0) is True, (
                "Compute step must carry pipeline_barrier=True: consumer of "
                "DMA'd inputs (RAW hazard). Inert."
            )

    def test_get_step_pipeline_barrier_out_of_range(self):
        """get_step_pipeline_barrier must raise for an out-of-range index."""
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(tmpdir)
            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)

            with pytest.raises(RuntimeError, match="Step index out of range"):
                job_plan.get_step_pipeline_barrier(999)

    def test_dev_only_plan_has_all_dev_roles(self):
        """A pure ComputeOnDevice plan assigns Dev role to every step.

        Guards that the two-stream role assignment never bleeds into legacy
        single-stream plans: every step of a plain ComputeOnDevice plan must
        carry role=Dev, never Prep.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir, exec_command="ComputeOnDevice"
            )
            job_plan = torch_spyre._C.prepare_kernel(spyrecode_dir)
            n = job_plan.num_steps()
            assert n >= 1
            roles = [job_plan.get_step_stream_role(i) for i in range(n)]
            assert all(r == "Dev" for r in roles), (
                f"Expected all Dev roles for a pure Compute plan, got {roles}"
            )

    def test_sdsc_bundle_dir_prefix_registered_via_provenance_profiler_event_name(self):
        """prepare_kernel with profiler_event_name registers the prefix under that name."""
        profiler_event_name = "spyre_kernel_v1_fused_mm_" + "a" * 16
        sdsc_bundle_dir_prefix = uuid.uuid4().hex[:8]
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(tmpdir)
            torch_spyre._C.prepare_kernel(
                spyrecode_dir,
                profiler_event_name=profiler_event_name,
                sdsc_bundle_dir_prefix=sdsc_bundle_dir_prefix,
            )
        assert (
            torch_spyre._C.lookup_bundle_dir_prefix(profiler_event_name)
            == sdsc_bundle_dir_prefix
        )

    def test_sdsc_bundle_dir_prefix_registered_without_provenance_profiler_event_name(
        self,
    ):
        """Without a profiler_event_name (no provenance key), the prefix is still
        registered under the directory-derived name_base and can be looked up.

        This is the critical case: kernels compiled without a kernel-provenance
        descriptor have no profiler_event_name, so the activity handler must still be
        able to emit sdsc_bundle_dir_prefix by falling back to the directory
        path as the registry key.
        """
        sdsc_bundle_dir_prefix = uuid.uuid4().hex[:8]
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(tmpdir)
            # No profiler_event_name — no provenance key is generated.
            torch_spyre._C.prepare_kernel(
                spyrecode_dir,
                sdsc_bundle_dir_prefix=sdsc_bundle_dir_prefix,
            )
            # The name_base used by JobPlanBuilder mirrors the directory fallback
            # in translateComputeOnDevice: <sdsc_dir>/bundle.mlir
            sdsc_dir = os.path.basename(tmpdir)
            expected_name_base = os.path.join(sdsc_dir, "bundle.mlir")
            assert (
                torch_spyre._C.lookup_bundle_dir_prefix(expected_name_base)
                == sdsc_bundle_dir_prefix
            )

    def test_sdsc_bundle_dir_prefix_registered_under_truncated_activity_name(self):
        """AIUPTI truncates activity names to AIUPTI_ACTIVITY_NAME_MAX_BYTES so
        the prefix must be registered under the truncated name base which is
        what the profiler activity handler looks up."""
        sdsc_bundle_dir_prefix = uuid.uuid4().hex[:8]
        long_prefix = "k" * torch_spyre._C.AIUPTI_ACTIVITY_NAME_MAX_BYTES
        with tempfile.TemporaryDirectory(prefix=long_prefix) as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(tmpdir)
            torch_spyre._C.prepare_kernel(
                spyrecode_dir,
                sdsc_bundle_dir_prefix=sdsc_bundle_dir_prefix,
            )
            full_name = os.path.join(os.path.basename(tmpdir), "bundle.mlir#0")
            assert len(full_name) > torch_spyre._C.AIUPTI_ACTIVITY_NAME_MAX_BYTES
            truncated = full_name[: torch_spyre._C.AIUPTI_ACTIVITY_NAME_MAX_BYTES]
            name_base = torch_spyre._C.activity_name_base(truncated)
            assert (
                torch_spyre._C.lookup_bundle_dir_prefix(name_base)
                == sdsc_bundle_dir_prefix
            )

    def test_sdsc_bundle_dir_prefix_registered_under_backend_command_name(self):
        """Without a profiler_event_name, the name in the ComputeOnDevice command
        becomes the activity name if present for which the prefix gets registerd.
        The prefix does not get registered under the fallback directory name."""
        sdsc_bundle_dir_prefix = uuid.uuid4().hex[:8]
        backend_name = f"backend_kernel_{uuid.uuid4().hex}"
        with tempfile.TemporaryDirectory() as tmpdir:
            spyrecode_dir = self.create_mock_spyrecode(
                tmpdir,
                job_exec_plan=[
                    {
                        "command": "ComputeOnDevice",
                        "properties": {
                            "job_bin_ptr": "120259084288",
                            "name": backend_name,
                        },
                    }
                ],
            )
            torch_spyre._C.prepare_kernel(
                spyrecode_dir,
                sdsc_bundle_dir_prefix=sdsc_bundle_dir_prefix,
            )
            fallback_name_base = os.path.join(os.path.basename(tmpdir), "bundle.mlir")
            assert (
                torch_spyre._C.lookup_bundle_dir_prefix(backend_name)
                == sdsc_bundle_dir_prefix
            )
            assert torch_spyre._C.lookup_bundle_dir_prefix(fallback_name_base) is None


@pytest.mark.parametrize(
    ("profiler_event_name", "expected_activity_name_base"),
    [
        (
            "spyre_kernel_v1_fused_add_aaaaaaaaaaaaaaaa",
            "spyre_kernel_v1_fused_add_aaaaaaaaaaaaaaaa",
        ),
        (
            "spyre_kernel_v1_fused_mm_aaaaaaaaaaaaaaaa#17",
            "spyre_kernel_v1_fused_mm_aaaaaaaaaaaaaaaa",
        ),
        (
            "spyre_kernel_v1_fused_bmm_expand_silu_aaaaaaaaaaaaaaaa#step",
            "spyre_kernel_v1_fused_bmm_expand_silu_aaaaaaaaaaaaaaaa#step",
        ),
        (
            "spyre_kernel_v1_fused_scaled_dot_product_fused_attention_overrideable_aaaaaaaaaaaaaaaa#",
            "spyre_kernel_v1_fused_scaled_dot_product_fused_attention_overrideable_aaaaaaaaaaaaaaaa",
        ),
        (
            "deadbeef_sdsc_fused_linear/bundle.mlir#2",
            "deadbeef_sdsc_fused_linear/bundle.mlir",
        ),
    ],
)
def test_activity_name_base(profiler_event_name, expected_activity_name_base):
    assert (
        torch_spyre._C.activity_name_base(profiler_event_name)
        == expected_activity_name_base
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
