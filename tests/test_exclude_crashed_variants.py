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


"""Tests for tools/exclude_crashed_variants: log parsing, naming, planning, config
edits and the PR description.

No Spyre device, torch or network needed: the configs are small fixtures written
to a temporary directory, and git and gh are faked where the tool calls them.

Run: python -m pytest tests/test_exclude_crashed_variants.py
"""

import atexit
import shutil
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import yaml

# The tool is a set of scripts, not a package: import its modules from their folder.
sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "tools" / "exclude_crashed_variants")
)
import crash_configs  # noqa: E402
import crash_edits  # noqa: E402
import crash_logs  # noqa: E402
import crash_naming  # noqa: E402
import crash_plan  # noqa: E402
import crash_pr  # noqa: E402

# Real lines from torch-spyre issue #7141 (Jenkins console, xdist).
ISSUE_LOG = """\
[2026-12-09T13:50:29.643Z] test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_torch_fallback__refs_view_as_complex_spyre_float16 Fatal Python error: Segmentation fault
[2026-12-09T13:50:29.643Z]   File "/app/.venv/lib64/python3.12/site-packages/torch/_inductor/compile_worker/timer.py", line 42 in check
[2026-12-09T13:50:29.647Z] [gw1] node down: Not properly terminated
[2026-12-09T13:52:10.846Z] [gw1] [ 65%] FAILED [0.0000s] test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_torch_fallback__refs_view_as_complex_spyre_float16
[2026-12-09T13:52:10.846Z] replacing crashed worker gw1
[2026-12-09T13:52:11.001Z] [gw2] [ 66%] FAILED [1.2000s] test_ops__oot_wrapper.py::TestCommonSPYRE::test_out_spyre_float32
FAILED test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_executor__refs_view_as_complex_executor_aten_spyre_float16 - worker 'gw3' crashed while running 'test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_executor__refs_view_as_complex_executor_aten_spyre_float16'
"""

ISSUE_TABLE = """\
test_ops__oot_wrapper.TestCommonSPYRE.test_python_ref_executor__refs_view_as_complex_executor_aten_spyre_float16 | ✅ also fails on s390x (worker gw1) | ✅
test_torch__oot_wrapper.TestTorchDeviceTypeSPYRE.test_lazy_clone_view_materialize_spyre_uint8 | ✅ (worker gw1) | not failing
test_reductions__oot_wrapper.TestReductionsSPYRE.test_dim_reduction_less_than_64_spyre | ✅ (worker gw0) | not failing
"""

# Same layout as torch-spyre's tests/configs/upstream_tests_beta/test_ops.yaml
# Real pytest-xdist output (pytest 9, xdist 3.9, Jenkins timestamps) from a run in
# which three test variants crash the worker (SIGSEGV, SIGABRT), others fail,
# error at setup or XPASS, and the rest pass. Only the result and crash lines of
# the console are kept: they are the lines the parser reads, and the excerpts
# parse exactly as the whole console did. The colored run keeps pytest's color
# codes and its truncated short-summary ids ("TestCommonSPY...").
XDIST_CRASH_LOG = """\
[2026-12-23T11:17:01.000Z] [gw1] [ 20%] PASSED test_ops__oot_wrapper.py::TestCommonSPYRE::test_dtypes_add_spyre
[2026-12-23T11:17:01.000Z] test_ops__oot_wrapper.py::TestCommonSPYRE::test_dtypes_bitwise_and_spyre Fatal Python error: Segmentation fault
[2026-12-23T11:17:02.000Z] [gw1] node down: Not properly terminated
[2026-12-23T11:17:02.000Z] [gw1] [ 40%] FAILED test_ops__oot_wrapper.py::TestCommonSPYRE::test_dtypes_bitwise_and_spyre
[2026-12-23T11:17:02.000Z] replacing crashed worker gw1
[2026-12-23T11:17:02.000Z] [gw0] [ 60%] FAILED test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_executor__refs_abs_executor_aten_spyre_float16
[2026-12-23T11:17:02.000Z] test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_executor__refs_view_as_complex_executor_aten_spyre_float16 Fatal Python error: Aborted
[2026-12-23T11:17:03.000Z] [gw0] node down: Not properly terminated
[2026-12-23T11:17:03.000Z] [gw0] [ 80%] FAILED test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_executor__refs_view_as_complex_executor_aten_spyre_float16
[2026-12-23T11:17:03.000Z] replacing crashed worker gw0
[2026-12-23T11:17:03.000Z] test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_errors__refs_amax_spyre Fatal Python error: Aborted
[2026-12-23T11:17:04.000Z] [gw2] node down: Not properly terminated
[2026-12-23T11:17:04.000Z] [gw2] [100%] FAILED test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_errors__refs_amax_spyre
[2026-12-23T11:17:04.000Z] replacing crashed worker gw2
[2026-12-23T11:17:04.000Z] worker 'gw1' crashed while running 'test_ops__oot_wrapper.py::TestCommonSPYRE::test_dtypes_bitwise_and_spyre'
[2026-12-23T11:17:04.000Z] worker 'gw0' crashed while running 'test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_executor__refs_view_as_complex_executor_aten_spyre_float16'
[2026-12-23T11:17:04.000Z] worker 'gw2' crashed while running 'test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_errors__refs_amax_spyre'
[2026-12-23T11:17:04.000Z] =========================== short test summary info ============================
[2026-12-23T11:17:04.000Z] FAILED test_ops__oot_wrapper.py::TestCommonSPYRE::test_dtypes_bitwise_and_spyre
[2026-12-23T11:17:04.000Z] FAILED test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_executor__refs_abs_executor_aten_spyre_float16
[2026-12-23T11:17:04.000Z] FAILED test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_executor__refs_view_as_complex_executor_aten_spyre_float16
[2026-12-23T11:17:04.000Z] FAILED test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_errors__refs_amax_spyre
"""

XDIST_CRASH_AND_FAILURES_COLOR_LOG = """\
[2026-12-23T12:36:34.000Z] [gw0]\x1b[36m [ 12%] \x1b[0m\x1b[32mPASSED\x1b[0m test_ops__oot_wrapper.py::TestCommonSPYRE::test_dtypes_add_spyre
[2026-12-23T12:36:34.000Z] test_ops__oot_wrapper.py::TestCommonSPYRE::test_dtypes_bitwise_and_spyre Fatal Python error: Segmentation fault
[2026-12-23T12:36:35.000Z] [gw0] node down: Not properly terminated
[2026-12-23T12:36:35.000Z] [gw0]\x1b[36m [ 25%] \x1b[0m\x1b[31mFAILED\x1b[0m test_ops__oot_wrapper.py::TestCommonSPYRE::test_dtypes_bitwise_and_spyre
[2026-12-23T12:36:35.000Z] replacing crashed worker gw0
[2026-12-23T12:36:35.000Z] [gw1]\x1b[36m [ 37%] \x1b[0m\x1b[31mFAILED\x1b[0m test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_executor__refs_abs_executor_aten_spyre_float16
[2026-12-23T12:36:35.000Z] test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_executor__refs_view_as_complex_executor_aten_spyre_float16 Fatal Python error: Aborted
[2026-12-23T12:36:36.000Z] [gw1] node down: Not properly terminated
[2026-12-23T12:36:36.000Z] [gw1]\x1b[36m [ 50%] \x1b[0m\x1b[31mFAILED\x1b[0m test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_executor__refs_view_as_complex_executor_aten_spyre_float16
[2026-12-23T12:36:36.000Z] replacing crashed worker gw1
[2026-12-23T12:36:36.000Z] [gw2]\x1b[36m [ 62%] \x1b[0m\x1b[31mERROR\x1b[0m test_ops__oot_wrapper.py::TestCommonSPYRE::test_errors_spyre
[2026-12-23T12:36:36.000Z] [gw2]\x1b[36m [ 75%] \x1b[0m\x1b[31mFAILED\x1b[0m test_ops__oot_wrapper.py::TestCommonSPYRE::test_out_spyre_float32
[2026-12-23T12:36:36.000Z] test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_errors__refs_amax_spyre Fatal Python error: Aborted
[2026-12-23T12:36:38.000Z] [gw2] node down: Not properly terminated
[2026-12-23T12:36:38.000Z] [gw2]\x1b[36m [ 87%] \x1b[0m\x1b[31mFAILED\x1b[0m test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_errors__refs_amax_spyre
[2026-12-23T12:36:38.000Z] replacing crashed worker gw2
[2026-12-23T12:36:38.000Z] [gw3]\x1b[36m [100%] \x1b[0m\x1b[31mFAILED\x1b[0m test_ops__oot_wrapper.py::TestCommonSPYRE::test_compare_cpu_spyre
[2026-12-23T12:36:38.000Z] ==================================== ERRORS ====================================
[2026-12-23T12:36:38.000Z] \x1b[31m\x1b[1m_____________ ERROR at setup of TestCommonSPYRE.test_errors_spyre ______________\x1b[0m
[2026-12-23T12:36:38.000Z] worker 'gw0' crashed while running 'test_ops__oot_wrapper.py::TestCommonSPYRE::test_dtypes_bitwise_and_spyre'
[2026-12-23T12:36:38.000Z] worker 'gw1' crashed while running 'test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_executor__refs_view_as_complex_executor_aten_spyre_float16'
[2026-12-23T12:36:38.000Z] [XPASS(strict)] expected to fail
[2026-12-23T12:36:38.000Z] worker 'gw2' crashed while running 'test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_errors__refs_amax_spyre'
[2026-12-23T12:36:38.000Z] \x1b[36m\x1b[1m=========================== short test summary info ============================\x1b[0m
[2026-12-23T12:36:38.000Z] \x1b[31mFAILED\x1b[0m test_ops__oot_wrapper.py::\x1b[1mTestCommonSPYRE::test_dtypes_bitwise_and_spyre\x1b[0m - worker 'gw0' crashed while running 'test_ops__oot_wrapper.py::TestCommonSPY...
[2026-12-23T12:36:38.000Z] \x1b[31mFAILED\x1b[0m test_ops__oot_wrapper.py::\x1b[1mTestCommonSPYRE::test_python_ref_executor__refs_abs_executor_aten_spyre_float16\x1b[0m - NotImplementedError: aten::abs.out not registered for Spyre
[2026-12-23T12:36:38.000Z] \x1b[31mFAILED\x1b[0m test_ops__oot_wrapper.py::\x1b[1mTestCommonSPYRE::test_python_ref_executor__refs_view_as_complex_executor_aten_spyre_float16\x1b[0m - worker 'gw1' crashed while running 'test_ops__oot_wrapper.py::TestCommonSPY...
[2026-12-23T12:36:38.000Z] \x1b[31mFAILED\x1b[0m test_ops__oot_wrapper.py::\x1b[1mTestCommonSPYRE::test_out_spyre_float32\x1b[0m - [XPASS(strict)] expected to fail
[2026-12-23T12:36:38.000Z] \x1b[31mFAILED\x1b[0m test_ops__oot_wrapper.py::\x1b[1mTestCommonSPYRE::test_python_ref_errors__refs_amax_spyre\x1b[0m - worker 'gw2' crashed while running 'test_ops__oot_wrapper.py::TestCommonSPY...
[2026-12-23T12:36:38.000Z] \x1b[31mFAILED\x1b[0m test_ops__oot_wrapper.py::\x1b[1mTestCommonSPYRE::test_compare_cpu_spyre\x1b[0m - AssertionError: values differ from CPU
[2026-12-23T12:36:38.000Z] \x1b[31mERROR\x1b[0m test_ops__oot_wrapper.py::\x1b[1mTestCommonSPYRE::test_errors_spyre\x1b[0m - RuntimeError: fixture setup failed: device not initialised
"""

# Real CI output pasted in torch-spyre issue #3653, unchanged.
ISSUE_3653_LOG = """\
_________ tests/inductor/test_inductor_ops_lx_planning__oot_wrapper.py _________
[gw0] linux -- Python 3.12.13 /home/senuser/torch-spyre/.venv/bin/python3
worker 'gw0' crashed while running 'tests/inductor/test_inductor_ops_lx_planning__oot_wrapper.py::LxPlanningTwoOpPointwiseAdditionTestPRIVATEUSE1::test_round_trip_to_dtype_add_float32_to_float16_4x32_lx_planning_pointwise_spyre'
_________ tests/inductor/test_inductor_ops_lx_planning__oot_wrapper.py _________
[gw1] linux -- Python 3.12.13 /home/senuser/torch-spyre/.venv/bin/python3
worker 'gw1' crashed while running 'tests/inductor/test_inductor_ops_lx_planning__oot_wrapper.py::LxPlanningTwoOpReductionTestPRIVATEUSE1::test_round_trip_to_dtype_add_float32_to_float16_4x32_lx_planning_reduction_spyre'
_________ tests/inductor/test_inductor_ops_lx_planning__oot_wrapper.py _________
[gw2] linux -- Python 3.12.13 /home/senuser/torch-spyre/.venv/bin/python3
worker 'gw2' crashed while running 'tests/inductor/test_inductor_ops_lx_planning__oot_wrapper.py::LxPlanningTwoOpPointwiseAdditionTestPRIVATEUSE1::test_round_trip_to_dtype_copy_float32_to_float16_4x32_lx_planning_pointwise_spyre'
_________ tests/inductor/test_inductor_ops_lx_planning__oot_wrapper.py _________
[gw3] linux -- Python 3.12.13 /home/senuser/torch-spyre/.venv/bin/python3
worker 'gw3' crashed while running 'tests/inductor/test_inductor_ops_lx_planning__oot_wrapper.py::LxPlanningTwoOpReductionTestPRIVATEUSE1::test_round_trip_to_dtype_copy_float32_to_float16_4x32_lx_planning_reduction_spyre'
=========================== short test summary info ============================
FAILED test_inductor_ops_lx_planning__oot_wrapper.py::LxPlanningTwoOpPointwiseAdditionTestPRIVATEUSE1::test_round_trip_to_dtype_add_float32_to_float16_4x32_lx_planning_pointwise_spyre
FAILED test_inductor_ops_lx_planning__oot_wrapper.py::LxPlanningTwoOpReductionTestPRIVATEUSE1::test_round_trip_to_dtype_add_float32_to_float16_4x32_lx_planning_reduction_spyre
FAILED test_inductor_ops_lx_planning__oot_wrapper.py::LxPlanningTwoOpPointwiseAdditionTestPRIVATEUSE1::test_round_trip_to_dtype_copy_float32_to_float16_4x32_lx_planning_pointwise_spyre
FAILED test_inductor_ops_lx_planning__oot_wrapper.py::LxPlanningTwoOpReductionTestPRIVATEUSE1::test_round_trip_to_dtype_copy_float32_to_float16_4x32_lx_planning_reduction_spyre
====== 4 failed, 300 passed, 202 xfailed, 2 xpassed in 775.05s (0:12:55) =======`
"""

TEST_OPS = textwrap.dedent("""\
    test_suite_config:
      labels: [trunk]

      files:
        - path: ${TORCH_ROOT}/test/test_ops.py
          unlisted_test_mode: skip
          tests:
            # These tests exercise sparse operations and Python reference errors.
            - names:
                - TestCommon::test_errors_sparse
                - TestCommon::test_python_ref_errors
              mode: xfail
            # - names:
            #     - TestCommon::test_python_ref_executor
            #   mode: mandatory_success
            - names:
                - TestCommon::test_out_requires_grad_error
                - TestCommon::test_errors
                - TestCommon::test_compare_cpu
                - TestCommon::test_python_ref_executor
              mode: xfail  # xfail: NotImplementedError, torch._inductor.exc.InductorError
            # These tests exercise a wide range of operations and dtypes.
            - names:
                - TestCommon::test_python_ref_torch_fallback # excludes not working
              mode: mandatory_success
              edits:
                dtypes:
                  exclude:
                    - name: float64
            - names:
                - TestCommon::test_dup
                - TestCommon::test_dup
              mode: xfail
    """)

TEST_TORCH = textwrap.dedent("""\
    test_suite_config:
      labels: [trunk]
      files:
        - path: ${TORCH_ROOT}/test/test_torch.py
          unlisted_test_mode: xfail
          tests:
            - names:
                - TestTorchDeviceType::test_lazy_clone
              mode: mandatory_success
    """)

TEST_REDUCTIONS = textwrap.dedent("""\
    test_suite_config:
      files:
        - path: ${TORCH_ROOT}/test/test_reductions.py
          unlisted_test_mode: skip
          tests:
            - names:
                - TestReductions::test_dim_reduction_less_than_64
              mode: xfail
    """)

CONSTANTS = textwrap.dedent("""\
    import torch
    from typing import Dict
    DTYPE_STR_MAP: Dict[str, torch.dtype] = {
        "float16": torch.float16, "float32": torch.float32, "float64": torch.float64,
        "bfloat16": torch.bfloat16, "int64": torch.int64, "uint8": torch.uint8,
        "bool": torch.bool, "float8_e4m3fn": torch.float8_e4m3fn,
    }
    """)


_TMP_DIRS: list[Path] = []


@atexit.register
def _remove_tmp_dirs():
    for d in _TMP_DIRS:
        shutil.rmtree(d, ignore_errors=True)


def tmp_dir():
    """A temporary directory, removed when the test run ends."""
    d = Path(tempfile.mkdtemp(prefix="test_exclude_crashed_variants_"))
    _TMP_DIRS.append(d)
    return d


def make_root(files):
    root = tmp_dir()
    (root / "tests" / "oot_framework").mkdir(parents=True)
    (root / "tests" / "oot_framework" / "oot_test_constants.py").write_text(CONSTANTS)
    cfg = root / "tests" / "configs" / "upstream_tests_beta"
    cfg.mkdir(parents=True)
    for name, text in files.items():
        (cfg / name).write_text(text)
    return root


def crash(node, signal="SIGABRT", sources=("list",)):
    c = crash_logs.Crash(node, signal)
    c.sources.update(sources)
    return {node: c}


class Parsing(unittest.TestCase):
    def test_issue_log(self):
        crashes = crash_logs.parse_log(ISSUE_LOG, "power")
        self.assertEqual(
            sorted(crashes),
            [
                "test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_executor__refs_view_as_complex_executor_aten_spyre_float16",
                "test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_torch_fallback__refs_view_as_complex_spyre_float16",
            ],
        )
        seg = crashes[
            "test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_torch_fallback__refs_view_as_complex_spyre_float16"
        ]
        self.assertEqual(seg.signal, "SIGSEGV")
        self.assertEqual(seg.workers, {"gw1"})

    def test_ordinary_failure_is_not_a_crash(self):
        crashes = crash_logs.parse_log(ISSUE_LOG, "power")
        self.assertNotIn(
            "test_ops__oot_wrapper.py::TestCommonSPYRE::test_out_spyre_float32", crashes
        )

    def test_issue_table(self):
        crashes = crash_logs.parse_list(ISSUE_TABLE, "issue")
        self.assertIn(
            "test_torch__oot_wrapper.py::TestTorchDeviceTypeSPYRE::test_lazy_clone_view_materialize_spyre_uint8",
            crashes,
        )
        self.assertEqual(len(crashes), 3)

    def test_labels(self):
        self.assertEqual(
            crash_logs.labelled("s390x=/tmp/log.txt"), ("s390x", "/tmp/log.txt")
        )
        self.assertEqual(
            crash_logs.labelled("https://jenkins/job/x/12/"),
            ("12", "https://jenkins/job/x/12/"),
        )


class RealXdistOutput(unittest.TestCase):
    """Real pytest-xdist output: three variants crash the worker, others fail."""

    EXPECT = {
        "test_dtypes_bitwise_and_spyre": "SIGSEGV",
        "test_python_ref_executor__refs_view_as_complex_executor_aten_spyre_float16": "SIGABRT",
        "test_python_ref_errors__refs_amax_spyre": "SIGABRT",
    }

    def parse(self, text):
        return {
            n.split("::")[-1]: c for n, c in crash_logs.parse_log(text, "power").items()
        }

    def test_plain(self):
        got = self.parse(XDIST_CRASH_LOG)
        self.assertEqual({n: c.signal for n, c in got.items()}, self.EXPECT)

    def test_color_codes_and_truncated_summary(self):
        got = self.parse(XDIST_CRASH_AND_FAILURES_COLOR_LOG)
        self.assertEqual({n: c.signal for n, c in got.items()}, self.EXPECT)
        self.assertTrue(all("\x1b" not in e for c in got.values() for e in c.evidence))

    def test_real_ci_excerpt_from_issue_3653(self):
        """Real CI output pasted in torch-spyre issue #3653: ids with and without
        the tests/inductor/ prefix, PRIVATEUSE1 class names, and a short summary
        that reports the crashed tests as FAILED. Four crashes, nothing else."""
        text = ISSUE_3653_LOG
        got = crash_logs.parse_log(text, "ci", failures=True)
        self.assertEqual(len(got), 4)
        self.assertTrue(all(c.kind == "crash" for c in got.values()))
        self.assertTrue(
            all(
                n.startswith("test_inductor_ops_lx_planning__oot_wrapper.py::")
                for n in got
            )
        )
        stems = {crash_naming.split_node(n)[:2] for n in got}
        self.assertEqual(
            stems,
            {
                (
                    "test_inductor_ops_lx_planning",
                    "LxPlanningTwoOpPointwiseAdditionTest",
                ),
                ("test_inductor_ops_lx_planning", "LxPlanningTwoOpReductionTest"),
            },
        )

    def test_github_actions_prefix(self):
        """GitHub Actions job logs prefix every line with job, step and time."""
        pre = "upstream-tests / Torch\tUNKNOWN STEP\t2026-12-23T11:13:53.2984417Z "
        text = (
            pre
            + "test_ops__oot_wrapper.py::TestCommonSPYRE::test_dtypes_bitwise_and_spyre Fatal Python error: Aborted\n"
            + pre
            + "[gw1] node down: Not properly terminated\n"
            + pre
            + "[gw1] [ 40%] FAILED test_ops__oot_wrapper.py::TestCommonSPYRE::test_dtypes_bitwise_and_spyre\n"
            + pre
            + "FAILED test_torch__oot_wrapper.py::TestTorchDeviceTypeSPYRE::test_is_signed_spyre - RuntimeError: Byte\n"
            + pre
            + '\x1b[36;1mecho "=== Attempt 1 FAILED (exit=${TEST_EXIT}) ==="\x1b[0m\n'
        )
        got = {
            n.split("::")[-1]: c
            for n, c in crash_logs.parse_log(text, "ci", failures=True).items()
        }
        self.assertEqual(
            {n: (c.kind, c.signal) for n, c in got.items()},
            {
                "test_dtypes_bitwise_and_spyre": ("crash", "SIGABRT"),
                "test_is_signed_spyre": ("failed", ""),
            },
        )
        self.assertEqual(got["test_is_signed_spyre"].message, "RuntimeError: Byte")


class Failures(unittest.TestCase):
    """--failures: tests that fail or error without crashing (the real xdist
    output above, and plan rules on the fixture configs)."""

    def test_real_log_kinds(self):
        text = XDIST_CRASH_AND_FAILURES_COLOR_LOG
        only_crashes = crash_logs.parse_log(text, "power")
        self.assertEqual(sorted(c.kind for c in only_crashes.values()), ["crash"] * 3)
        got = {
            n.split("::")[-1]: c
            for n, c in crash_logs.parse_log(text, "power", failures=True).items()
        }
        self.assertEqual(
            {n: c.kind for n, c in got.items()},
            {
                "test_dtypes_bitwise_and_spyre": "crash",
                "test_python_ref_executor__refs_view_as_complex_executor_aten_spyre_float16": "crash",
                "test_python_ref_errors__refs_amax_spyre": "crash",
                "test_python_ref_executor__refs_abs_executor_aten_spyre_float16": "failed",
                "test_compare_cpu_spyre": "failed",
                "test_errors_spyre": "error",
                "test_out_spyre_float32": "xpass",
            },
        )
        self.assertTrue(
            got["test_compare_cpu_spyre"].message.startswith(
                "AssertionError: values differ"
            )
        )
        self.assertTrue(
            got["test_errors_spyre"].message.startswith(
                "RuntimeError: fixture setup failed"
            )
        )

    def test_crash_on_one_platform_and_failure_on_another(self):
        """The crash decides the kind, but both platforms must be kept: the
        exclude has to cover s390x too, where the same test failed."""
        node = "test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_torch_fallback__refs_abs_spyre_float32"
        crashes = crash_logs.parse_log(
            f"worker 'gw0' crashed while running '{node}'\n", "ppc64le", failures=True
        )
        crashes = crash_logs.parse_log(
            f"FAILED {node} - AssertionError: values differ\n",
            "s390x",
            crashes,
            failures=True,
        )
        self.assertEqual(crashes[node].kind, "crash")
        self.assertEqual(crashes[node].sources, {"ppc64le", "s390x"})
        root = make_root({"test_ops.yaml": TEST_OPS})
        actions, manual, _ = crash_plan.plan(crashes, root)
        self.assertEqual(manual, [])
        self.assertEqual(
            [(a.platforms, list(a.items["ops"])) for a in actions],
            [(("platform__ppc64le", "platform__s390x"), ["_refs_abs"])],
        )

    def failure(
        self,
        node,
        kind="failed",
        msg="NotImplementedError: aten::x not registered",
        sources=("power",),
    ):
        c = crash_logs.Crash(node, "", kind, msg)
        c.sources.update(sources)
        return {node: c}

    def apply(self, root, actions):
        for a in actions:
            p = root / a.config
            before = p.read_text()
            after = crash_edits.apply_action(before, a)
            self.assertEqual(crash_edits.verify(before, after, [a]), [])
            p.write_text(after)
        return (root / actions[0].config).read_text()

    def test_failing_variant_of_a_mandatory_test_is_excluded(self):
        root = make_root({"test_ops.yaml": TEST_OPS})
        node = "test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_torch_fallback__refs_abs_spyre_float32"
        actions, manual, done = crash_plan.plan(self.failure(node), root, issue="1")
        self.assertEqual(manual, [])
        self.assertEqual(
            [(a.how, a.platforms, a.items, a.new_mode) for a in actions],
            [
                (
                    "sibling",
                    ("platform__ppc64le",),
                    {
                        "ops": {
                            "_refs_abs": "skip: float32 fails in CI on ppc64le: "
                            "NotImplementedError: aten::x not registered (#1)"
                        }
                    },
                    None,
                )
            ],
        )
        self.apply(root, actions)

    def test_failing_test_without_variant_is_xfailed(self):
        root = make_root({"test_torch.yaml": TEST_TORCH})
        node = "test_torch__oot_wrapper.py::TestTorchDeviceTypeSPYRE::test_lazy_clone_spyre"
        actions, manual, done = crash_plan.plan(
            self.failure(node, msg="AssertionError: x"), root
        )
        self.assertEqual(
            [(a.how, a.new_mode, a.mode_note) for a in actions],
            [("sibling", "xfail", "xfail: fails in CI on ppc64le: AssertionError: x")],
        )
        after = self.apply(root, actions)
        es = [
            g
            for g in yaml.safe_load(after)["test_suite_config"]["files"][0]["tests"]
            if "TestTorchDeviceType::test_lazy_clone" in g["names"]
        ]
        self.assertEqual(
            sorted((tuple(g.get("tags", [])), g["mode"]) for g in es),
            [((), "mandatory_success"), (("platform__ppc64le",), "xfail")],
        )

    def test_setup_error_is_xfailed(self):
        """pytest's xfail absorbs setup errors, so xfail (not skip) keeps the test running."""
        root = make_root({"test_torch.yaml": TEST_TORCH})
        node = "test_torch__oot_wrapper.py::TestTorchDeviceTypeSPYRE::test_lazy_clone_spyre"
        actions, _, _ = crash_plan.plan(
            self.failure(node, kind="error", msg="RuntimeError: setup"), root
        )
        self.assertEqual(
            [(a.new_mode, a.mode_note) for a in actions],
            [("xfail", "xfail: errors in CI on ppc64le: RuntimeError: setup")],
        )

    def test_failure_of_an_xfail_test_without_variant_is_manual(self):
        root = make_root({"test_ops.yaml": TEST_OPS})
        node = "test_ops__oot_wrapper.py::TestCommonSPYRE::test_compare_cpu_spyre"
        actions, manual, done = crash_plan.plan(self.failure(node), root)
        self.assertEqual((actions, done), ([], []))
        self.assertIn("is xfail but reported failed", manual[0][1])

    def test_failure_of_an_xfail_test_is_manual(self):
        root = make_root({"test_ops.yaml": TEST_OPS})
        node = "test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_executor__refs_abs_executor_aten_spyre_float16"
        actions, manual, _ = crash_plan.plan(self.failure(node), root)
        self.assertEqual(actions, [])
        self.assertIn("is xfail but reported failed", manual[0][1])

    def test_device_fault_on_an_xfail_test_keeps_its_reason(self):
        """A machine fault is reported as one, not as "is xfail but reported failed"."""
        root = make_root({"test_ops.yaml": TEST_OPS})
        node = "test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_executor__refs_abs_executor_aten_spyre_float16"
        actions, manual, _ = crash_plan.plan(
            self.failure(
                node,
                kind="error",
                msg='RuntimeError: {"Device":"/dev/vfio/3","RAS":"A runtime error"}',
            ),
            root,
        )
        self.assertEqual(actions, [])
        self.assertIn("device/runtime fault", manual[0][1])
        self.assertNotIn("but reported", manual[0][1])

    def test_entry_without_a_mode_is_mandatory_success(self):
        """`mode:` is optional (the framework defaults it to mandatory_success):
        a failing variant of such an entry is excluded, not sent to a person."""
        text = textwrap.dedent("""\
            test_suite_config:
              files:
                - path: ${TORCH_ROOT}/test/test_torch.py
                  unlisted_test_mode: skip
                  tests:
                    - names:
                        - TestTorchDeviceType::test_lazy_clone
            """)
        root = make_root({"test_torch.yaml": text})
        node = "test_torch__oot_wrapper.py::TestTorchDeviceTypeSPYRE::test_lazy_clone_spyre_float32"
        actions, manual, _ = crash_plan.plan(self.failure(node), root)
        self.assertEqual(manual, [])
        self.assertEqual(
            [(a.how, a.mode, list(a.items["dtypes"])) for a in actions],
            [("sibling", "mandatory_success", ["float32"])],
        )
        after = self.apply(root, actions)
        es = yaml.safe_load(after)["test_suite_config"]["files"][0]["tests"]
        self.assertEqual(
            es,
            [
                {"names": ["TestTorchDeviceType::test_lazy_clone"]},
                {
                    "names": ["TestTorchDeviceType::test_lazy_clone"],
                    "tags": ["platform__ppc64le"],
                    "edits": {"dtypes": {"exclude": [{"name": "float32"}]}},
                },
            ],
        )

    def test_strict_xpass_is_manual(self):
        root = make_root({"test_ops.yaml": TEST_OPS})
        node = "test_ops__oot_wrapper.py::TestCommonSPYRE::test_errors_spyre"
        actions, manual, _ = crash_plan.plan(
            self.failure(node, kind="xpass", msg="[XPASS(strict)]"), root
        )
        self.assertEqual(actions, [])
        self.assertIn("strict xfail that now passes", manual[0][1])

    def test_xfail_keeps_crash_excludes(self):
        """On Power the test fails as a whole and one op crashes: xfail the test
        there and still exclude the crashing op (xfail can't absorb a crash)."""
        root = make_root({"test_torch.yaml": TEST_TORCH})
        crash_node = "test_torch__oot_wrapper.py::TestTorchDeviceTypeSPYRE::test_lazy_clone_add_spyre_float32"
        c = crash_logs.Crash(crash_node, "SIGABRT")
        c.sources.add("power")
        crashes = {
            **self.failure(
                "test_torch__oot_wrapper.py::TestTorchDeviceTypeSPYRE::test_lazy_clone_spyre"
            ),
            crash_node: c,
        }
        actions, manual, _ = crash_plan.plan(crashes, root)
        self.assertEqual(manual, [])
        self.assertEqual(
            [(a.how, a.new_mode, list(a.items.get("ops", {}))) for a in actions],
            [("sibling", "xfail", ["add"])],
        )
        self.apply(root, actions)


class JenkinsFormats(unittest.TestCase):
    """Formats and situations seen in the real torch-spyre Jenkins builds."""

    def test_summary_with_duration_and_tags(self):
        text = (
            "[2026-12-22T22:13:28.647Z] FAILED [0.0019s] test_torch__oot_wrapper.py::TestTorchDeviceTypeSPYRE::test_addcdiv_spyre_float64 - RuntimeError: Spyre backend does not support dtype Double\n"
            "[2026-12-22T22:13:28.647Z] [gw0] [  6%] FAILED [TAGS = platform__s390x testtype__trunk] test_ops__oot_wrapper.py::TestCommonSPYRE::test_out_spyre_float32\n"
            "[2026-12-22T22:13:28.647Z] ERROR test_padding__oot_wrapper.py\n"
            "[2026-12-22T22:13:28.647Z] ERROR    torch._inductor.memory:memory.py:1058 Memory planning validation failed\n"
        )
        got = {
            n.split("::")[-1]: c
            for n, c in crash_logs.parse_log(text, "ppc64le", failures=True).items()
        }
        self.assertEqual(
            sorted(got), ["test_addcdiv_spyre_float64", "test_out_spyre_float32"]
        )
        self.assertEqual(
            got["test_addcdiv_spyre_float64"].message,
            "RuntimeError: Spyre backend does not support dtype Double",
        )

    def test_device_fault_and_mass_failures_are_not_excluded(self):
        crashes = {}
        for i in range(25):  # one message for many tests (cut at different lengths)
            n = f"test_ops__oot_wrapper.py::TestCommonSPYRE::test_t{i}_add_spyre_float32"
            crashes[n] = crash_logs.Crash(
                n,
                "",
                "failed",
                "RuntimeError: Spyre backend does not support dtype Double for host transfers"[
                    : 60 + i % 7
                ],
            )
        ras = "test_ops__oot_wrapper.py::TestCommonSPYRE::test_r_add_spyre_float32"
        crashes[ras] = crash_logs.Crash(
            ras,
            "",
            "error",
            'RuntimeError: {"Device":"/dev/vfio/3","RAS":"A runtime error"}',
        )
        sys_ = crash_logs.systemic_failures(crashes)
        self.assertEqual(len(sys_), 26)
        self.assertIn("device/runtime fault", sys_[ras])

    def same_message_failures(self, n):
        """n mandatory_success variants failing with one message."""
        crashes = {}
        for i in range(n):
            node = f"test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_torch_fallback__refs_op{i}_spyre_float32"
            crashes[node] = crash_logs.Crash(
                node, "", "failed", "RuntimeError: device busy", sources={"power"}
            )
        return crashes

    def test_systemic_threshold(self):
        """One message in SYSTEMIC_COUNT (20) tests points at the run; 19 don't."""
        self.assertEqual(crash_logs.SYSTEMIC_COUNT, 20)
        self.assertEqual(
            crash_logs.systemic_failures(self.same_message_failures(19)), {}
        )
        self.assertEqual(
            len(crash_logs.systemic_failures(self.same_message_failures(20))), 20
        )

    def test_one_message_in_many_tests_is_not_excluded(self):
        """Through plan(): at the threshold every failure goes to a person with
        the run as the reason; below it, each failing variant is excluded."""
        root = make_root({"test_ops.yaml": TEST_OPS})
        actions, manual, done = crash_plan.plan(self.same_message_failures(20), root)
        self.assertEqual((actions, done), ([], []))
        self.assertEqual(len(manual), 20)
        self.assertTrue(
            all("check the run, not the config" in why for _, why in manual)
        )
        actions, manual, _ = crash_plan.plan(self.same_message_failures(19), root)
        self.assertEqual(manual, [])
        self.assertEqual([len(a.items["ops"]) for a in actions], [19])

    def test_failing_in_every_dtype_it_runs_becomes_xfail(self):
        """Seen on Jenkins (TestAsArray::test_copy_list on s390x): a test failing in
        every dtype its config runs is xfailed there, not excluded dtype by dtype."""
        text = textwrap.dedent("""\
            test_suite_config:
              files:
                - path: ${TORCH_ROOT}/test/test_torch.py
                  unlisted_test_mode: skip
                  tests:
                    - names:
                        - TestTorchDeviceType::test_lazy_clone
                      mode: mandatory_success
              global:
                supported_dtypes:
                  - name: float16
                  - name: float32
            """)
        root = make_root({"test_torch.yaml": text})
        crashes = {}
        for dt in ("float16", "float32"):
            n = f"test_torch__oot_wrapper.py::TestTorchDeviceTypeSPYRE::test_lazy_clone_spyre_{dt}"
            crashes[n] = crash_logs.Crash(
                n, "", "failed", "AssertionError: not raised", sources={"s390x"}
            )
        actions, manual, done = crash_plan.plan(crashes, root)
        self.assertEqual(
            [(a.how, a.platforms, a.new_mode, a.items) for a in actions],
            [("sibling", ("platform__s390x",), "xfail", {})],
        )
        # only one dtype fails: a dtype exclude, as before
        actions, _, _ = crash_plan.plan(dict(list(crashes.items())[:1]), root)
        self.assertEqual(
            [(a.new_mode, a.items) for a in actions],
            [
                (
                    None,
                    {
                        "dtypes": {
                            "float16": "skip: fails in CI on s390x: AssertionError: not raised"
                        }
                    },
                )
            ],
        )

    def test_device_fault_in_a_listed_test_is_not_excluded(self):
        root = make_root({"test_torch.yaml": TEST_TORCH})
        n = "test_torch__oot_wrapper.py::TestTorchDeviceTypeSPYRE::test_lazy_clone_spyre_float32"
        c = crash_logs.Crash(
            n,
            "",
            "error",
            'RuntimeError: {"Device":"/dev/vfio/3","RAS":"A runtime error"}',
            sources={"power"},
        )
        actions, manual, done = crash_plan.plan({n: c}, root)
        self.assertEqual(actions, [])
        self.assertIn("device/runtime fault", manual[0][1])

    def test_variant_the_config_does_not_run(self):
        """main's test_torch.yaml supports bfloat16/bool/float16/float32/int64:
        a float64 (or uint8) crash or failure needs no exclude there."""
        text = textwrap.dedent("""\
            test_suite_config:
              labels: [trunk]
              files:
                - path: ${TORCH_ROOT}/test/test_torch.py
                  unlisted_test_mode: xfail
                  tests:
                    - names:
                        - TestTorchDeviceType::test_lazy_clone
                      mode: mandatory_success
              global:
                supported_dtypes:
                  - name: float16
                  - name: float32
            """)
        root = make_root({"test_torch.yaml": text})

        def mk(dt, kind="crash"):
            node = f"test_torch__oot_wrapper.py::TestTorchDeviceTypeSPYRE::test_lazy_clone_spyre_{dt}"
            return {
                node: crash_logs.Crash(
                    node,
                    "SIGSEGV" if kind == "crash" else "",
                    kind,
                    "" if kind == "crash" else "x",
                    sources={"power"},
                )
            }

        for dt in ("float64", "uint8"):
            actions, manual, done = crash_plan.plan(mk(dt), root)
            self.assertEqual((actions, manual), ([], []), dt)
            self.assertIn("not in its supported dtypes", done[0][1])
        actions, manual, done = crash_plan.plan(mk("float16"), root)
        self.assertEqual(
            [(a.platforms, a.items) for a in actions],
            [
                (
                    ("platform__ppc64le",),
                    {
                        "dtypes": {
                            "float16": "skip: SIGSEGV crashes the CI worker on ppc64le"
                        }
                    },
                )
            ],
        )
        actions, _, done = crash_plan.plan(mk("float64", "failed"), root)
        self.assertEqual(actions, [])


class Naming(unittest.TestCase):
    """Same results as torch-spyre's oot framework helpers."""

    DT = [
        "float8_e4m3fn",
        "bfloat16",
        "float16",
        "float32",
        "float64",
        "uint8",
        "int64",
        "bool",
    ]

    def test_op_and_dtype(self):
        m = "test_python_ref_executor__refs_view_as_complex_executor_aten_spyre_float16"
        self.assertEqual(
            crash_naming.extract_op(m, "test_python_ref_executor"),
            "_refs_view_as_complex_executor_aten",
        )
        self.assertEqual(crash_naming.extract_dtype(m, self.DT), "float16")

    def test_op_without_dtype(self):
        self.assertEqual(
            crash_naming.extract_op(
                "test_python_ref_errors__refs_amax_spyre", "test_python_ref_errors"
            ),
            "_refs_amax",
        )

    def test_dtype_only(self):
        m = "test_lazy_clone_view_materialize_spyre_uint8"
        self.assertIsNone(
            crash_naming.extract_op(m, "test_lazy_clone_view_materialize")
        )
        self.assertEqual(crash_naming.extract_dtype(m, self.DT), "uint8")

    def test_no_variant(self):
        m = "test_dim_reduction_less_than_64_spyre"
        self.assertIsNone(crash_naming.extract_op(m, "test_dim_reduction_less_than_64"))
        self.assertIsNone(crash_naming.extract_dtype(m, self.DT))

    def test_longest_base(self):
        self.assertEqual(
            crash_naming.base_test(
                "test_python_ref_executor__x_spyre",
                ["test_python_ref", "test_python_ref_executor"],
            ),
            "test_python_ref_executor",
        )

    def test_dtypes_read_from_constants(self):
        """The fixture's 8 dtypes, longest first: the fallback list (which has
        complex128 and more) would not pass."""
        names = crash_naming.dtype_names(make_root({}))
        self.assertNotIn("complex128", names)
        self.assertEqual(
            names,
            [
                "float8_e4m3fn",
                "bfloat16",
                "float16",
                "float32",
                "float64",
                "int64",
                "uint8",
                "bool",
            ],
        )

    def test_dtypes_fallback(self):
        """Without oot_test_constants.py: the fallback list, longest first, so
        float8_e4m3fnuz is matched before float8_e4m3fn."""
        root = make_root({})
        (root / "tests" / "oot_framework" / "oot_test_constants.py").unlink()
        names = crash_naming.dtype_names(root)
        self.assertEqual(names[:2], ["float8_e4m3fnuz", "float8_e5m2fnuz"])
        self.assertEqual(names, sorted(names, key=len, reverse=True))
        self.assertEqual(
            crash_naming.extract_dtype("test_x_spyre_float8_e4m3fnuz", names),
            "float8_e4m3fnuz",
        )


class Edits(unittest.TestCase):
    def run_plan(self, files, node, signal="SIGABRT", issue="7141", sources=("list",)):
        root = make_root(files)
        actions, manual, done = crash_plan.plan(
            crash(node, signal, sources), root, issue=issue
        )
        return root, actions, manual

    def edit(self, root, actions):
        out = {}
        for a in actions:
            p = root / a.config
            before = p.read_text()
            after = crash_edits.apply_action(before, a)
            self.assertEqual(crash_edits.verify(before, after, [a]), [])
            self.assertEqual(yaml.safe_load(after) is not None, True)
            p.write_text(after)
            out[a.config.name] = after
        return out

    def test_pr_7416(self):
        """A shared xfail group: the test moves to its own group, keeps xfail
        and gets the op exclude (torch-spyre PR #7416)."""
        node = "test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_executor__refs_view_as_complex_executor_aten_spyre_float16"
        root, actions, manual = self.run_plan({"test_ops.yaml": TEST_OPS}, node)
        self.assertEqual(manual, [])
        self.assertEqual(
            [
                (a.name, {k: list(v) for k, v in a.items.items()}, a.mode, a.how)
                for a in actions
            ],
            [
                (
                    "TestCommon::test_python_ref_executor",
                    {"ops": ["_refs_view_as_complex_executor_aten"]},
                    "xfail",
                    "edit",
                )
            ],
        )
        after = self.edit(root, actions)["test_ops.yaml"]
        self.assertIn(
            textwrap.indent(
                textwrap.dedent("""\
            - names:
                - TestCommon::test_out_requires_grad_error
                - TestCommon::test_errors
                - TestCommon::test_compare_cpu
              mode: xfail  # xfail: NotImplementedError, torch._inductor.exc.InductorError
            - names:
                - TestCommon::test_python_ref_executor
              mode: xfail  # xfail: NotImplementedError, torch._inductor.exc.InductorError
              edits:
                ops:
                  exclude:
                    - name: _refs_view_as_complex_executor_aten  # skip: float16 SIGABRT crashes the CI worker (#7141)
            # These tests exercise a wide range of operations and dtypes.
            """),
                " " * 8,
            ),
            after,
        )
        # the commented-out group is untouched
        self.assertIn("#     - TestCommon::test_python_ref_executor", after)

    def test_existing_edits_get_an_ops_block(self):
        node = "test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_torch_fallback__refs_view_as_complex_spyre_float16"
        root, actions, manual = self.run_plan(
            {"test_ops.yaml": TEST_OPS}, node, "SIGSEGV"
        )
        after = self.edit(root, actions)["test_ops.yaml"]
        y = yaml.safe_load(after)["test_suite_config"]["files"][0]["tests"]
        g = next(
            g for g in y if "TestCommon::test_python_ref_torch_fallback" in g["names"]
        )
        self.assertEqual(
            g["edits"],
            {
                "dtypes": {"exclude": [{"name": "float64"}]},
                "ops": {"exclude": [{"name": "_refs_view_as_complex"}]},
            },
        )
        self.assertIn(
            "- TestCommon::test_python_ref_torch_fallback # excludes not working", after
        )

    def test_second_exclude_appends(self):
        root = make_root({"test_ops.yaml": TEST_OPS})
        node = "test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_torch_fallback__refs_view_as_complex_spyre_float16"
        actions, _, _ = crash_plan.plan(crash(node), root)
        self.edit(root, actions)
        node2 = "test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_torch_fallback__refs_amax_spyre_float32"
        actions, manual, done = crash_plan.plan(crash(node2), root)
        after = self.edit(root, actions)["test_ops.yaml"]
        y = yaml.safe_load(after)["test_suite_config"]["files"][0]["tests"]
        g = next(
            g for g in y if "TestCommon::test_python_ref_torch_fallback" in g["names"]
        )
        self.assertEqual(
            [i["name"] for i in g["edits"]["ops"]["exclude"]],
            ["_refs_view_as_complex", "_refs_amax"],
        )

    def test_already_excluded(self):
        root = make_root({"test_ops.yaml": TEST_OPS})
        node = "test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_torch_fallback__refs_view_as_complex_spyre_float16"
        actions, _, _ = crash_plan.plan(crash(node), root)
        self.edit(root, actions)
        actions, manual, done = crash_plan.plan(crash(node), root)
        self.assertEqual((actions, manual), ([], []))
        self.assertIn("already excluded", done[0][1])

    def test_dtype_only_variant_of_unlisted_test(self):
        """Unlisted test in a config that runs unlisted tests: new group, same mode."""
        node = "test_torch__oot_wrapper.py::TestTorchDeviceTypeSPYRE::test_lazy_clone_view_materialize_spyre_uint8"
        root = make_root({"test_torch.yaml": TEST_TORCH})
        # the configs don't list the test; its name comes from the pytorch source
        src = tmp_dir()
        (src / "test").mkdir()
        (src / "test" / "test_torch.py").write_text(
            "class TestTorchDeviceType:\n    def test_lazy_clone_view_materialize(self): pass\n"
        )
        actions, manual, done = crash_plan.plan(crash(node), root, pytorch_root=src)
        self.assertEqual(
            [
                (a.name, {k: list(v) for k, v in a.items.items()}, a.mode, a.how)
                for a in actions
            ],
            [
                (
                    "TestTorchDeviceType::test_lazy_clone_view_materialize",
                    {"dtypes": ["uint8"]},
                    "xfail",
                    "new",
                )
            ],
        )
        after = self.edit(root, actions)["test_torch.yaml"]
        y = yaml.safe_load(after)["test_suite_config"]["files"][0]["tests"]
        self.assertEqual(
            y[-1],
            {
                "names": ["TestTorchDeviceType::test_lazy_clone_view_materialize"],
                "mode": "xfail",
                "edits": {"dtypes": {"exclude": [{"name": "uint8"}]}},
            },
        )

    def test_no_variant_everywhere_skips_the_test(self):
        """No op/dtype to exclude, crash from an unlabelled source: the test's own
        entry becomes skip, with the reason."""
        node = "test_reductions__oot_wrapper.py::TestReductionsSPYRE::test_dim_reduction_less_than_64_spyre"
        root, actions, manual = self.run_plan(
            {"test_reductions.yaml": TEST_REDUCTIONS}, node, "SIGSEGV"
        )
        self.assertEqual(manual, [])
        self.assertEqual(
            [(a.how, a.platforms, a.new_mode == "skip", a.items) for a in actions],
            [("edit", (), True, {})],
        )
        after = self.edit(root, actions)["test_reductions.yaml"]
        g = yaml.safe_load(after)["test_suite_config"]["files"][0]["tests"][0]
        self.assertEqual(
            g,
            {
                "names": ["TestReductions::test_dim_reduction_less_than_64"],
                "mode": "skip",
            },
        )
        self.assertIn(
            "mode: skip  # skip: SIGSEGV crashes the CI worker (#7141)", after
        )

    def test_no_variant_in_a_shared_group_moves_out(self):
        """Skipping one test of a shared group must not skip the others."""
        node = "test_ops__oot_wrapper.py::TestCommonSPYRE::test_compare_cpu_spyre"
        root, actions, manual = self.run_plan({"test_ops.yaml": TEST_OPS}, node)
        after = self.edit(root, actions)["test_ops.yaml"]
        tests = yaml.safe_load(after)["test_suite_config"]["files"][0]["tests"]
        shared = next(g for g in tests if "TestCommon::test_errors" in g["names"])
        own = next(g for g in tests if g["names"] == ["TestCommon::test_compare_cpu"])
        self.assertEqual(shared["mode"], "xfail")
        self.assertNotIn("TestCommon::test_compare_cpu", shared["names"])
        self.assertEqual(own["mode"], "skip")

    def test_duplicate_is_manual(self):
        node = "test_ops__oot_wrapper.py::TestCommonSPYRE::test_dup_add_spyre_float16"
        _, actions, manual = self.run_plan({"test_ops.yaml": TEST_OPS}, node)
        self.assertEqual(actions, [])
        self.assertIn("listed twice", manual[0][1])

    def test_unnamed_test_is_manual(self):
        """Not in the config and no pytorch source to name it from."""
        node = "test_ops__oot_wrapper.py::TestCommonSPYRE::test_not_listed_add_spyre_float16"
        _, actions, manual = self.run_plan({"test_ops.yaml": TEST_OPS}, node)
        self.assertEqual(actions, [])
        self.assertIn("cannot tell which test", manual[0][1])

    def test_unlisted_and_skipped_is_manual(self):
        """Named from the pytorch source, but unlisted in a config whose
        unlisted_test_mode is skip: it doesn't run there, so nothing to edit."""
        node = "test_ops__oot_wrapper.py::TestCommonSPYRE::test_not_listed_add_spyre_float16"
        root = make_root({"test_ops.yaml": TEST_OPS})
        src = tmp_dir()
        (src / "test").mkdir()
        (src / "test" / "test_ops.py").write_text(
            "class TestCommon:\n    def test_not_listed(self): pass\n"
        )
        actions, manual, done = crash_plan.plan(crash(node), root, pytorch_root=src)
        self.assertEqual((actions, done), ([], []))
        self.assertIn(
            "TestCommon::test_not_listed is not listed and its config skips "
            "unlisted tests",
            manual[0][1],
        )

    def test_unlisted_mode_defaults_to_xfail(self):
        """A files block without unlisted_test_mode runs unlisted tests as
        xfail, as the framework does (FileEntry.unlisted_test_mode)."""
        text = textwrap.dedent("""\
            test_suite_config:
              files:
                - path: ${TORCH_ROOT}/test/test_torch.py
                  tests:
                    - names:
                        - TestTorchDeviceType::test_lazy_clone
                      mode: mandatory_success
            """)
        root = make_root({"test_torch.yaml": text})
        (block,) = crash_configs.config_blocks(root)
        self.assertEqual(block.unlisted, "xfail")
        self.assertEqual(crash_edits.entry_map(text, 0)[1], "xfail")

    def keys_of(self, after, name, tagged):
        tests = yaml.safe_load(after)["test_suite_config"]["files"][0]["tests"]
        (g,) = [
            t for t in tests if name in t["names"] and bool(t.get("tags")) == tagged
        ]
        return list(g)

    def test_keys_keep_the_repo_order(self):
        """Written entries use the repo's key order: names, mode, tags, edits."""
        order = ["names", "mode", "tags", "edits"]
        # a platform copy of an entry that already has edits
        node = "test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_torch_fallback__refs_abs_spyre_float32"
        root, actions, _ = self.run_plan(
            {"test_ops.yaml": TEST_OPS}, node, sources=("power",)
        )
        after = self.edit(root, actions)["test_ops.yaml"]
        name = "TestCommon::test_python_ref_torch_fallback"
        self.assertEqual(self.keys_of(after, name, tagged=True), order)
        # a new entry for an unlisted test, on one platform
        node = "test_torch__oot_wrapper.py::TestTorchDeviceTypeSPYRE::test_lazy_clone_view_materialize_spyre_uint8"
        root = make_root({"test_torch.yaml": TEST_TORCH})
        src = tmp_dir()
        (src / "test").mkdir()
        (src / "test" / "test_torch.py").write_text(
            "class TestTorchDeviceType:\n    def test_lazy_clone_view_materialize(self): pass\n"
        )
        actions, _, _ = crash_plan.plan(
            crash(node, sources=("power",)), root, pytorch_root=src
        )
        after = self.edit(root, actions)["test_torch.yaml"]
        name = "TestTorchDeviceType::test_lazy_clone_view_materialize"
        self.assertEqual(self.keys_of(after, name, tagged=True), order)
        # an exclude for a tagged entry that has no edits yet goes after its tags
        text = TEST_TORCH + textwrap.indent(
            textwrap.dedent("""\
                - names:
                    - TestTorchDeviceType::test_lazy_clone
                  mode: xfail
                  tags:
                    - platform__ppc64le
            """),
            " " * 8,
        )
        node = "test_torch__oot_wrapper.py::TestTorchDeviceTypeSPYRE::test_lazy_clone_spyre_float32"
        root, actions, _ = self.run_plan(
            {"test_torch.yaml": text}, node, sources=("power",)
        )
        self.assertEqual([a.how for a in actions], ["edit"])
        after = self.edit(root, actions)["test_torch.yaml"]
        self.assertEqual(
            self.keys_of(after, "TestTorchDeviceType::test_lazy_clone", tagged=True),
            order,
        )

    def test_verify_catches_a_wrong_edit(self):
        node = "test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_executor__refs_view_as_complex_executor_aten_spyre_float16"
        root, actions, _ = self.run_plan({"test_ops.yaml": TEST_OPS}, node)
        before = (root / actions[0].config).read_text()
        wrong = before.replace(
            "mode: xfail  # xfail: NotImplementedError",
            "mode: skip  # xfail: NotImplementedError",
        )
        self.assertTrue(crash_edits.verify(before, wrong, actions))


class Platforms(unittest.TestCase):
    EXEC = (
        "test_ops__oot_wrapper.py::TestCommonSPYRE::"
        "test_python_ref_executor__refs_view_as_complex_executor_aten_spyre_float16"
    )

    def apply(self, root, actions):
        for a in actions:
            p = root / a.config
            before = p.read_text()
            after = crash_edits.apply_action(before, a)
            self.assertEqual(crash_edits.verify(before, after, [a]), [])
            p.write_text(after)
        return (root / actions[0].config).read_text() if actions else None

    def entries(self, text, name):
        tests = yaml.safe_load(text)["test_suite_config"]["files"][0]["tests"]
        return [g for g in tests if name in g["names"]]

    def test_arch_labels(self):
        self.assertEqual(crash_logs.arch_of("power"), "ppc64le")
        self.assertEqual(crash_logs.arch_of("power-build-123"), "ppc64le")
        self.assertEqual(crash_logs.arch_of("s390x"), "s390x")
        self.assertEqual(crash_logs.arch_of("x86_64"), "x86_64")
        self.assertIsNone(crash_logs.arch_of("issue_7141.md"))

    def test_power_only_crash_adds_a_tagged_sibling(self):
        """Seen only on Power: the test keeps its shared untagged group (other
        platforms unchanged) and gets a platform__ppc64le entry with the exclude."""
        root = make_root({"test_ops.yaml": TEST_OPS})
        actions, manual, done = crash_plan.plan(
            crash(self.EXEC, sources=("power",)), root, issue="7141"
        )
        self.assertEqual(manual, [])
        self.assertEqual(
            [(a.how, a.platforms) for a in actions],
            [("sibling", ("platform__ppc64le",))],
        )
        after = self.apply(root, actions)
        es = self.entries(after, "TestCommon::test_python_ref_executor")
        self.assertEqual(len(es), 2)
        untagged = next(e for e in es if "tags" not in e)
        tagged = next(e for e in es if "tags" in e)
        self.assertEqual(len(untagged["names"]), 4)  # the shared group is unchanged
        self.assertNotIn("edits", untagged)
        self.assertEqual(
            tagged,
            {
                "names": ["TestCommon::test_python_ref_executor"],
                "mode": "xfail",
                "tags": ["platform__ppc64le"],
                "edits": {
                    "ops": {
                        "exclude": [{"name": "_refs_view_as_complex_executor_aten"}]
                    }
                },
            },
        )
        self.assertIn("crashes the CI worker on ppc64le (#7141)", after)

    def test_tagged_copy_keeps_existing_edits(self):
        node = (
            "test_ops__oot_wrapper.py::TestCommonSPYRE::"
            "test_python_ref_torch_fallback__refs_view_as_complex_spyre_float16"
        )
        root = make_root({"test_ops.yaml": TEST_OPS})
        actions, _, _ = crash_plan.plan(crash(node, sources=("s390x",)), root)
        after = self.apply(root, actions)
        tagged = next(
            e
            for e in self.entries(after, "TestCommon::test_python_ref_torch_fallback")
            if "tags" in e
        )
        self.assertEqual(
            tagged["edits"],
            {
                "dtypes": {"exclude": [{"name": "float64"}]},
                "ops": {"exclude": [{"name": "_refs_view_as_complex"}]},
            },
        )
        self.assertEqual(tagged["mode"], "mandatory_success")

    def test_two_platforms(self):
        root = make_root({"test_ops.yaml": TEST_OPS})
        actions, _, _ = crash_plan.plan(
            crash(self.EXEC, sources=("power", "s390x")), root
        )
        self.assertEqual(actions[0].platforms, ("platform__ppc64le", "platform__s390x"))
        after = self.apply(root, actions)
        tagged = next(
            e
            for e in self.entries(after, "TestCommon::test_python_ref_executor")
            if "tags" in e
        )
        self.assertEqual(tagged["tags"], ["platform__ppc64le", "platform__s390x"])

    def test_second_power_crash_reuses_the_tagged_entry(self):
        root = make_root({"test_ops.yaml": TEST_OPS})
        self.apply(root, crash_plan.plan(crash(self.EXEC, sources=("power",)), root)[0])
        other = self.EXEC.replace(
            "_refs_view_as_complex_executor_aten", "_refs_amax_executor_aten"
        )
        actions, manual, done = crash_plan.plan(crash(other, sources=("power",)), root)
        self.assertEqual([a.how for a in actions], ["edit"])
        after = self.apply(root, actions)
        es = self.entries(after, "TestCommon::test_python_ref_executor")
        self.assertEqual(len(es), 2)
        tagged = next(e for e in es if "tags" in e)
        self.assertEqual(
            [i["name"] for i in tagged["edits"]["ops"]["exclude"]],
            ["_refs_view_as_complex_executor_aten", "_refs_amax_executor_aten"],
        )
        # the same crash again is already excluded
        actions, manual, done = crash_plan.plan(
            crash(self.EXEC, sources=("power",)), root
        )
        self.assertEqual((actions, manual), ([], []))
        self.assertIn("already excluded", done[0][1])

    def test_overlapping_platform_entry_is_manual(self):
        """The test already has a ppc64le+s390x entry and now crashes on ppc64le
        only: a ppc64le entry would overlap it, so a human decides."""
        root = make_root({"test_ops.yaml": TEST_OPS})
        self.apply(
            root, crash_plan.plan(crash(self.EXEC, sources=("power", "s390x")), root)[0]
        )
        other = self.EXEC.replace(
            "_refs_view_as_complex_executor_aten", "_refs_amax_executor_aten"
        )
        actions, manual, done = crash_plan.plan(crash(other, sources=("power",)), root)
        self.assertEqual(actions, [])
        self.assertIn("crash differently", manual[0][1])

    def test_disjoint_platform_entry_is_fine(self):
        """An existing s390x entry doesn't overlap a new ppc64le one."""
        root = make_root({"test_ops.yaml": TEST_OPS})
        self.apply(root, crash_plan.plan(crash(self.EXEC, sources=("s390x",)), root)[0])
        other = self.EXEC.replace(
            "_refs_view_as_complex_executor_aten", "_refs_amax_executor_aten"
        )
        actions, manual, done = crash_plan.plan(crash(other, sources=("power",)), root)
        self.assertEqual(manual, [])
        self.assertEqual(
            [(a.how, a.platforms) for a in actions],
            [("sibling", ("platform__ppc64le",))],
        )
        after = self.apply(root, actions)
        tags = sorted(
            tuple(e.get("tags", []))
            for e in self.entries(after, "TestCommon::test_python_ref_executor")
        )
        self.assertEqual(tags, [(), ("platform__ppc64le",), ("platform__s390x",)])

    def test_pr_7416_case_from_issue_7141(self):
        """float16 crashes on Power and s390x, float32 only on Power; both are the
        same op exclude, so one entry for both platforms."""
        root = make_root({"test_ops.yaml": TEST_OPS})
        f32 = self.EXEC.replace("_spyre_float16", "_spyre_float32")
        crashes = {
            **crash(self.EXEC, sources=("power", "s390x")),
            **crash(f32, sources=("power",)),
        }
        actions, manual, done = crash_plan.plan(crashes, root, issue="7141")
        self.assertEqual(manual, [])
        self.assertEqual(
            [(a.platforms, a.items) for a in actions],
            [
                (
                    ("platform__ppc64le", "platform__s390x"),
                    {
                        "ops": {
                            "_refs_view_as_complex_executor_aten": "skip: float16, float32 SIGABRT crashes the CI worker on ppc64le, s390x (#7141)"
                        }
                    },
                )
            ],
        )
        self.apply(root, actions)

    def test_variants_on_different_platforms_get_one_entry_each(self):
        """amax crashes on Power, view_as_complex on s390x: one entry per platform,
        each with its own exclude, so the tagged entries don't overlap."""
        root = make_root({"test_ops.yaml": TEST_OPS})
        other = self.EXEC.replace(
            "_refs_view_as_complex_executor_aten", "_refs_amax_executor_aten"
        )
        crashes = {
            **crash(self.EXEC, sources=("s390x",)),
            **crash(other, sources=("power",)),
        }
        actions, manual, done = crash_plan.plan(crashes, root)
        self.assertEqual(manual, [])
        self.assertEqual(
            sorted((a.platforms, tuple(a.items["ops"])) for a in actions),
            [
                (("platform__ppc64le",), ("_refs_amax_executor_aten",)),
                (("platform__s390x",), ("_refs_view_as_complex_executor_aten",)),
            ],
        )
        after = self.apply(root, actions)
        es = self.entries(after, "TestCommon::test_python_ref_executor")
        self.assertEqual(len(es), 3)

    def test_everywhere_crash_takes_the_tests_other_excludes_along(self):
        root = make_root({"test_ops.yaml": TEST_OPS})
        other = self.EXEC.replace(
            "_refs_view_as_complex_executor_aten", "_refs_amax_executor_aten"
        )
        crashes = {
            **crash(self.EXEC, sources=("list",)),
            **crash(other, sources=("power",)),
        }
        actions, _, _ = crash_plan.plan(crashes, root)
        self.assertEqual(
            [(a.how, a.platforms, sorted(a.items["ops"])) for a in actions],
            [
                (
                    "edit",
                    (),
                    ["_refs_amax_executor_aten", "_refs_view_as_complex_executor_aten"],
                )
            ],
        )

    def test_rerun_with_separate_platform_entries_is_done(self):
        """The fork run: Power crashes first, then s390x, then both together.
        The combined run must see the variant excluded on each platform (in two
        separate entries) and change nothing."""
        root = make_root({"test_ops.yaml": TEST_OPS})
        self.apply(root, crash_plan.plan(crash(self.EXEC, sources=("power",)), root)[0])
        self.apply(root, crash_plan.plan(crash(self.EXEC, sources=("s390x",)), root)[0])
        actions, manual, done = crash_plan.plan(
            crash(self.EXEC, sources=("power", "s390x")), root
        )
        self.assertEqual((actions, manual), ([], []))
        self.assertIn("already excluded", done[0][1])

    def test_new_platform_next_to_an_existing_entry(self):
        """A ppc64le entry exists; the variant now also crashes on s390x: only
        the s390x part is new, as its own entry; the ppc64le entry is untouched."""
        root = make_root({"test_ops.yaml": TEST_OPS})
        self.apply(root, crash_plan.plan(crash(self.EXEC, sources=("power",)), root)[0])
        actions, manual, done = crash_plan.plan(
            crash(self.EXEC, sources=("power", "s390x")), root
        )
        self.assertEqual(manual, [])
        self.assertEqual(
            [(a.how, a.platforms) for a in actions], [("sibling", ("platform__s390x",))]
        )
        after = self.apply(root, actions)
        tags = sorted(
            tuple(e.get("tags", []))
            for e in self.entries(after, "TestCommon::test_python_ref_executor")
        )
        self.assertEqual(tags, [(), ("platform__ppc64le",), ("platform__s390x",)])

    def test_existing_entry_gets_the_new_exclude(self):
        """A ppc64le entry exists and another op of the test crashes on ppc64le:
        it goes into that entry."""
        root = make_root({"test_ops.yaml": TEST_OPS})
        self.apply(root, crash_plan.plan(crash(self.EXEC, sources=("power",)), root)[0])
        other = self.EXEC.replace(
            "_refs_view_as_complex_executor_aten", "_refs_amax_executor_aten"
        )
        crashes = {
            **crash(self.EXEC, sources=("power",)),
            **crash(other, sources=("power",)),
        }
        actions, manual, done = crash_plan.plan(crashes, root)
        self.assertEqual(
            [(a.how, a.platforms, list(a.items["ops"])) for a in actions],
            [("edit", ("platform__ppc64le",), ["_refs_amax_executor_aten"])],
        )
        self.assertEqual(len(done), 1)

    def test_no_variant_on_one_platform_skips_only_there(self):
        """Crash on Power with no variant: a platform__ppc64le copy of the entry
        with mode skip; the untagged entry (other platforms) stays xfail."""
        node = "test_reductions__oot_wrapper.py::TestReductionsSPYRE::test_dim_reduction_less_than_64_spyre"
        root = make_root({"test_reductions.yaml": TEST_REDUCTIONS})
        actions, manual, done = crash_plan.plan(
            crash(node, sources=("power",)), root, issue="7141"
        )
        self.assertEqual(
            [(a.how, a.platforms) for a in actions],
            [("sibling", ("platform__ppc64le",))],
        )
        after = self.apply(root, actions)
        es = self.entries(after, "TestReductions::test_dim_reduction_less_than_64")
        self.assertEqual(
            sorted((tuple(e.get("tags", [])), e["mode"]) for e in es),
            [((), "xfail"), (("platform__ppc64le",), "skip")],
        )
        self.assertIn(
            "mode: skip  # skip: SIGABRT crashes the CI worker on ppc64le (#7141)",
            after,
        )
        # a re-run is done, not a new edit
        actions, manual, done = crash_plan.plan(crash(node, sources=("power",)), root)
        self.assertEqual((actions, manual), ([], []))
        self.assertIn("already skip", done[0][1])

    def test_skip_covers_variant_excludes_on_the_same_platform(self):
        """On Power the whole test crashes and one op crashes too: the skip is
        enough there; the op exclude is not written separately."""
        root = make_root({"test_ops.yaml": TEST_OPS})
        whole = (
            "test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_executor_spyre"
        )
        crashes = {
            **crash(whole, sources=("power",)),
            **crash(self.EXEC, sources=("power",)),
        }
        actions, manual, done = crash_plan.plan(crashes, root)
        self.assertEqual(manual, [])
        self.assertEqual(
            [(a.how, a.platforms, a.new_mode == "skip", a.items) for a in actions],
            [("sibling", ("platform__ppc64le",), True, {})],
        )
        self.apply(root, actions)

    def test_all_platforms_flag(self):
        root = make_root({"test_ops.yaml": TEST_OPS})
        actions, _, _ = crash_plan.plan(
            crash(self.EXEC, sources=("power",)), root, all_platforms=True
        )
        self.assertEqual([(a.how, a.platforms) for a in actions], [("edit", ())])

    def test_unlisted_test_on_one_platform(self):
        node = "test_torch__oot_wrapper.py::TestTorchDeviceTypeSPYRE::test_lazy_clone_view_materialize_spyre_uint8"
        root = make_root({"test_torch.yaml": TEST_TORCH})
        src = tmp_dir()
        (src / "test").mkdir()
        (src / "test" / "test_torch.py").write_text(
            "class TestTorchDeviceType:\n    def test_lazy_clone_view_materialize(self): pass\n"
        )
        actions, _, _ = crash_plan.plan(
            crash(node, sources=("power",)), root, pytorch_root=src
        )
        after = self.apply(root, actions)
        tests = yaml.safe_load(after)["test_suite_config"]["files"][0]["tests"]
        self.assertEqual(
            tests[-1],
            {
                "names": ["TestTorchDeviceType::test_lazy_clone_view_materialize"],
                "mode": "xfail",
                "tags": ["platform__ppc64le"],
                "edits": {"dtypes": {"exclude": [{"name": "uint8"}]}},
            },
        )


class Layouts(unittest.TestCase):
    """Config layouts found in torch-spyre's configs (stress test on main)."""

    def run_one(self, text, node, sources=("list",)):
        root = make_root({"x.yaml": text})
        actions, manual, done = crash_plan.plan(crash(node, sources=sources), root)
        self.assertEqual(manual, [])
        p = root / actions[0].config
        before = p.read_text()
        after = before
        for a in actions:
            after = crash_edits.apply_action(after, a)
        self.assertEqual(crash_edits.verify(before, after, actions), [])
        return yaml.safe_load(after)["test_suite_config"]["files"]

    def test_inline_names_list(self):
        text = textwrap.dedent("""\
            test_suite_config:
              files:
                - path: ${TORCH_ROOT}/test/test_x.py
                  unlisted_test_mode: skip
                  tests:
                    - names: [TestX::test_a, TestX::test_b]
                      mode: xfail
            """)
        files = self.run_one(
            text, "test_x__oot_wrapper.py::TestXSPYRE::test_a_add_spyre_float32"
        )
        tests = files[0]["tests"]
        self.assertEqual(tests[0], {"names": ["TestX::test_b"], "mode": "xfail"})
        self.assertEqual(tests[1]["names"], ["TestX::test_a"])
        self.assertEqual(tests[1]["edits"], {"ops": {"exclude": [{"name": "add"}]}})

    def test_comment_after_names(self):
        text = textwrap.dedent("""\
            test_suite_config:
              files:
                - path: ${TORCH_ROOT}/test/test_x.py
                  unlisted_test_mode: skip
                  tests:
                    - names: # these pass
                        - TestX::test_a
                      mode: mandatory_success
            """)
        files = self.run_one(
            text,
            "test_x__oot_wrapper.py::TestXSPYRE::test_a_add_spyre_float32",
            sources=("power",),
        )
        tags = sorted(tuple(g.get("tags", [])) for g in files[0]["tests"])
        self.assertEqual(tags, [(), ("platform__ppc64le",)])

    def test_block_without_tests_list(self):
        """Second files block has only unlisted_test_mode: a tests list is added."""
        text = textwrap.dedent("""\
            test_suite_config:
              files:
                - path: ${TORCH_ROOT}/test/test_y.py
                  unlisted_test_mode: mandatory_success
                - path: ${TORCH_ROOT}/test/test_x.py
                  unlisted_test_mode: mandatory_success
              global:
                supported_dtypes:
                  - name: float16
                  - name: float32
            """)
        src = tmp_dir()
        (src / "test").mkdir()
        (src / "test" / "test_x.py").write_text(
            "class TestX:\n    def test_a(self): pass\n"
        )
        root = make_root({"x.yaml": text})
        node = "test_x__oot_wrapper.py::TestXSPYRE::test_a_spyre_float32"
        actions, manual, _ = crash_plan.plan(crash(node), root, pytorch_root=src)
        before = (root / actions[0].config).read_text()
        after = crash_edits.apply_action(before, actions[0])
        self.assertEqual(crash_edits.verify(before, after, actions), [])
        y = yaml.safe_load(after)["test_suite_config"]
        self.assertEqual(
            y["files"][1]["tests"],
            [
                {
                    "names": ["TestX::test_a"],
                    "mode": "mandatory_success",
                    "edits": {"dtypes": {"exclude": [{"name": "float32"}]}},
                }
            ],
        )
        self.assertNotIn("tests", y["files"][0])
        self.assertEqual(
            y["global"],
            {"supported_dtypes": [{"name": "float16"}, {"name": "float32"}]},
        )


class OpenPr(unittest.TestCase):
    """Reusing the open crash-exclude PR instead of opening a new one."""

    def fake_gh(self, prs):
        import json
        import subprocess

        def run(cmd, **kw):
            self.assertEqual(cmd[:3], ["gh", "pr", "list"])
            return subprocess.CompletedProcess(cmd, 0, json.dumps(prs), "")

        return run

    def pr(self, n, branch="ci-crash-excludes", owner="crash-bot", base="main"):
        return {
            "number": n,
            "url": f"https://github.com/x/y/pull/{n}",
            "body": "old body",
            "headRefName": branch,
            "baseRefName": base,
            "headRepositoryOwner": {"login": owner},
        }

    def test_finds_the_bots_open_pr(self):
        prs = [
            self.pr(1, owner="someone-else"),
            self.pr(2, branch="other"),
            self.pr(3, base="release/2.14"),
            self.pr(4),
        ]
        found = crash_pr.find_open_pr(
            "torch-spyre/torch-spyre",
            "ci-crash-excludes",
            "crash-bot",
            "main",
            run=self.fake_gh(prs),
        )
        self.assertEqual(found["number"], 4)

    def test_no_open_pr(self):
        self.assertIsNone(
            crash_pr.find_open_pr(
                "r",
                "ci-crash-excludes",
                "crash-bot",
                "main",
                run=self.fake_gh([self.pr(1, owner="x")]),
            )
        )

    def action(self):
        a = crash_plan.Action(
            Path("tests/configs/upstream_tests_beta/test_ops.yaml"),
            0,
            "TestCommon::test_python_ref_errors",
            {"ops": {"_refs_amax": "n"}},
            "xfail",
            "sibling",
            ("platform__ppc64le",),
        )
        c = crash_logs.Crash(
            "test_ops__oot_wrapper.py::TestCommonSPYRE::test_python_ref_errors__refs_amax_spyre",
            "SIGABRT",
        )
        c.sources.add("power")
        c.evidence.append("[gw0] node down: Not properly terminated")
        a.crashes = [c]
        return a

    def test_update_appends_to_the_old_body(self):
        body = crash_pr.pr_update(
            "old body", [self.action()], [], {"power"}, "2026-12-23 10:00"
        )
        self.assertTrue(body.startswith("old body"))
        self.assertIn("#### Added 2026-12-23 10:00", body)
        self.assertIn(
            "| `test_ops.yaml` | `TestCommon::test_python_ref_errors` | op `_refs_amax` | ppc64le |",
            body,
        )
        self.assertIn("node down", body)

    def test_update_stays_under_githubs_limit(self):
        body = crash_pr.pr_update("x" * 59990, [self.action()], [], {"power"}, "now")
        self.assertLessEqual(len(body), crash_pr.BODY_LIMIT)
        body = crash_pr.pr_update("x" * 70000, [self.action()], [], {"power"}, "now")
        self.assertLessEqual(len(body), crash_pr.BODY_LIMIT)

    def test_update_drops_the_evidence_before_the_table(self):
        """Over the limit with the evidence but not without it: the table row
        stays, the <details> evidence goes, and nothing is cut mid-text."""
        a = self.action()
        full = crash_pr.pr_update("", [a], [], {"power"}, "now")
        table_only = full[: full.index("\n<details>")]
        evidence = len(full) - len(table_only)
        self.assertGreater(evidence, 20)
        # old body + table fits; old body + table + evidence doesn't
        old = "x" * (crash_pr.BODY_LIMIT - len(table_only) - evidence // 2)
        body = crash_pr.pr_update(old, [a], [], {"power"}, "now")
        self.assertLessEqual(len(body), crash_pr.BODY_LIMIT)
        self.assertIn(
            "| `test_ops.yaml` | `TestCommon::test_python_ref_errors` | op `_refs_amax` |",
            body,
        )
        self.assertNotIn("<details>", body)
        self.assertNotIn("truncated", body)

    def test_new_pr_body(self):
        body = crash_pr.pr_body([self.action()], [], {"power"}, "7141")
        self.assertIn("Partially fixes #7141", body)
        self.assertIn("Later crashes and failures are added to this PR", body)


if __name__ == "__main__":
    unittest.main()
