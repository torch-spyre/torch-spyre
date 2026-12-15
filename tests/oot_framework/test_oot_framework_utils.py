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

"""Unit tests for OOT framework utilities.

Covers:
  - _filter_entries_by_platform  (platform-tag override logic, #3902)
  - _platform_excluded           (exclude__plat_<arch> entry-level gate)
  - _extract_op_name_from_method (OpDTypes.none / no-dtype-suffix path, #3444)
  - _select_case_by_op_index     (per-case expectation lookup, #6937)
  - OpsNamedItem mode/reason/raises (per-case expectation, #6937)
  - merge_yaml_configs           (per-file suite_global threading, #7039/#7040)
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import List
from unittest.mock import patch

import pytest
import torch
import yaml

from oot_framework.oot_test_config_models import OpsNamedItem
from oot_framework.oot_test_config_models import InputTensorSpec
from oot_framework.oot_test_config_models import FileEntry
from oot_framework.oot_test_config_models import GlobalConfig
from oot_framework.oot_test_parsing import load_yaml_config
from oot_framework.oot_test_utilities import (
    _extract_op_name_from_method,
    _filter_entries_by_platform,
    _platform_excluded,
    _select_case_by_op_index,
    effective_suite_global,
    merge_yaml_configs,
)


def _entry(tags: List[str]) -> SimpleNamespace:
    """Minimal YAML-entry stub with a tags attribute."""
    return SimpleNamespace(tags=tags)


# ---------------------------------------------------------------------------
# _filter_entries_by_platform
# ---------------------------------------------------------------------------


class TestFilterEntriesByPlatform:
    def test_matching_arch_tagged_entry_wins(self):
        """On s390x a platform__s390x entry takes precedence over the untagged one."""
        untagged = _entry([])
        tagged = _entry(["platform__s390x", "platform__ppc64le"])
        with patch("oot_framework.oot_test_utilities._OOT_PLATFORM_ARCH", "s390x"):
            result = _filter_entries_by_platform([untagged, tagged])
        assert result == [tagged]

    def test_non_matching_arch_falls_back_to_untagged(self):
        """On x86_64 the s390x-tagged entry is dropped and the untagged one is returned."""
        untagged = _entry([])
        tagged = _entry(["platform__s390x", "platform__ppc64le"])
        with patch("oot_framework.oot_test_utilities._OOT_PLATFORM_ARCH", "x86_64"):
            result = _filter_entries_by_platform([untagged, tagged])
        assert result == [untagged]

    def test_no_platform_tags_returns_all_entries(self):
        """Entries with no platform__ tag are returned unchanged on any arch."""
        entry_a = _entry([])
        entry_b = _entry(["testtype__regression"])
        with patch("oot_framework.oot_test_utilities._OOT_PLATFORM_ARCH", "x86_64"):
            result = _filter_entries_by_platform([entry_a, entry_b])
        assert result == [entry_a, entry_b]

    def test_only_tagged_non_matching_returns_empty(self):
        """When only a non-matching platform-tagged entry exists the result is empty."""
        tagged = _entry(["platform__s390x"])
        with patch("oot_framework.oot_test_utilities._OOT_PLATFORM_ARCH", "x86_64"):
            result = _filter_entries_by_platform([tagged])
        assert result == []


# ---------------------------------------------------------------------------
# _platform_excluded
# ---------------------------------------------------------------------------


class TestPlatformExcluded:
    def test_tagged_entry_excluded_on_matching_arch(self):
        """An exclude__plat_ppc64le entry is excluded on ppc64le."""
        entry = _entry(["model__Qwen2.5-7B-Instruct", "exclude__plat_ppc64le"])
        with patch("oot_framework.oot_test_utilities._OOT_PLATFORM_ARCH", "ppc64le"):
            assert _platform_excluded(entry) is True

    def test_tagged_entry_runs_on_other_arch(self):
        """The same entry is not excluded on x86_64 or s390x."""
        entry = _entry(["model__Qwen2.5-7B-Instruct", "exclude__plat_ppc64le"])
        with patch("oot_framework.oot_test_utilities._OOT_PLATFORM_ARCH", "x86_64"):
            assert _platform_excluded(entry) is False
        with patch("oot_framework.oot_test_utilities._OOT_PLATFORM_ARCH", "s390x"):
            assert _platform_excluded(entry) is False

    def test_untagged_entry_never_excluded(self):
        """An entry sharing the same file but without the tag is unaffected."""
        entry = _entry(["model__Meta-Llama-3.1-8B-Instruct"])
        with patch("oot_framework.oot_test_utilities._OOT_PLATFORM_ARCH", "ppc64le"):
            assert _platform_excluded(entry) is False


# ---------------------------------------------------------------------------
# _extract_op_name_from_method
# ---------------------------------------------------------------------------


class TestExtractOpNameFromMethod:
    def test_opdtypes_none_no_dtype_suffix(self):
        """OpDTypes.none names end with _<device> only — new path added for #3444.

        Exact example from the reviewer:
          ("test_dtypes_bitwise_and_spyre", "test_dtypes", "spyre") -> "bitwise_and"
        """
        assert (
            _extract_op_name_from_method(
                "test_dtypes_bitwise_and_spyre", "test_dtypes", "spyre"
            )
            == "bitwise_and"
        )

    def test_normal_path_with_dtype_suffix(self):
        """Normal names with _<device>_<dtype> return the op name (regression guard)."""
        assert (
            _extract_op_name_from_method(
                "test_dtypes_add_spyre_float16", "test_dtypes", "spyre"
            )
            == "add"
        )

    def test_wrong_base_name_returns_none(self):
        """A method name not starting with base_test_name returns None."""
        assert (
            _extract_op_name_from_method(
                "test_other_add_spyre_float16", "test_dtypes", "spyre"
            )
            is None
        )

    def test_remainder_equals_device_type_returns_none(self):
        """remainder == oot_device_type guard prevents an empty op name being returned."""
        # "test_dtypes_spyre" -> remainder = "spyre" == oot_device_type -> None
        assert (
            _extract_op_name_from_method("test_dtypes_spyre", "test_dtypes", "spyre")
            is None
        )


# ---------------------------------------------------------------------------
# _select_case_by_op_index
# ---------------------------------------------------------------------------


class TestSelectCaseByOpIndex:
    """The lookup that gives one model-ops variant its own expectation (#6937)."""

    def _with_cases(self, cases: dict):
        module = types.ModuleType("models.test_model_ops_v2")
        setattr(module, "model_ops_case_by_unique_name", cases)
        return patch.dict(sys.modules, {"models.test_model_ops_v2": module})

    def test_variant_resolves_to_its_case(self):
        case = OpsNamedItem(name="torch.add")
        with self._with_cases({"torch_add__12345678": case}):
            got = _select_case_by_op_index(
                "test_model_ops_db_torch_add__12345678_spyre_bfloat16"
            )
        assert got is case

    def test_op_name_holding_underscores_resolves(self):
        """torch._C._log_api_usage_once flattens to a name full of underscores."""
        case = OpsNamedItem(name="torch._C._log_api_usage_once")
        unique = "torch__C__log_api_usage_once__83720521"
        with self._with_cases({unique: case}):
            got = _select_case_by_op_index(f"test_model_ops_db_{unique}_spyre_float16")
        assert got is case

    def test_unlisted_variant_and_other_tests_resolve_to_none(self):
        with self._with_cases({}):
            assert (
                _select_case_by_op_index(
                    "test_model_ops_db_torch_add__12345678_spyre_bfloat16"
                )
                is None
            )
            assert _select_case_by_op_index("test_dtypes_add_spyre_float16") is None


# ---------------------------------------------------------------------------
# OpsNamedItem per-case expectation
# ---------------------------------------------------------------------------


class TestCaseExpectation:
    """mode/reason/raises on one ops.include item (#6937)."""

    _INPUTS = {"args": [{"tensor": {"shape": [2, 64], "dtype": "torch.float16"}}]}

    def test_mode_defaults_to_inheriting_the_entry(self):
        item = OpsNamedItem(name="torch.add")
        assert item.mode is None and item.reason is None
        assert item.resolved_raises() is None

    def test_raises_resolves_builtin_and_dotted_names(self):
        builtin = OpsNamedItem(
            name="torch.sort",
            mode="xfail_strict",
            reason="why (#1)",
            raises="TypeError",
        )
        assert builtin.resolved_raises() is TypeError
        dotted = OpsNamedItem(
            name="torch.sort",
            mode="xfail_strict",
            reason="why (#1)",
            raises="torch._inductor.exc.InductorError",
        )
        from torch._inductor.exc import InductorError

        assert dotted.resolved_raises() is InductorError

    def test_xfail_without_a_reason_is_rejected(self):
        for mode in ("xfail", "xfail_strict"):
            with pytest.raises(ValueError, match="needs a reason"):
                OpsNamedItem(name="torch.add", mode=mode)

    def test_reason_without_a_mode_is_rejected(self):
        with pytest.raises(ValueError, match="only apply to a case that sets mode"):
            OpsNamedItem(name="torch.add", reason="why (#1)")

    def test_unknown_mode_is_rejected(self):
        with pytest.raises(ValueError, match="Invalid mode"):
            OpsNamedItem(name="torch.add", mode="xfail_nonstrict")

    def test_unresolvable_raises_is_rejected(self):
        with pytest.raises(ValueError, match="expected an exception name"):
            OpsNamedItem(
                name="torch.add",
                mode="xfail_strict",
                reason="why (#1)",
                raises="no-such",
            )
        item = OpsNamedItem(
            name="torch.add",
            mode="xfail_strict",
            reason="why (#1)",
            raises="torch.nonexistent.Thing",
        )
        with pytest.raises(ValueError, match="importable exception"):
            item.resolved_raises()

    def test_not_an_exception_type_is_rejected(self):
        item = OpsNamedItem(
            name="torch.add", mode="xfail_strict", reason="why (#1)", raises="torch.add"
        )
        with pytest.raises(ValueError, match="not an exception type"):
            item.resolved_raises()

    def test_expectation_does_not_change_the_signature(self):
        """A case keeps its test name when an expectation is added or removed.

        test_model_ops_v2._signature_digest names a case after
        sample_inputs_func, so mode/reason/raises must stay out of that dump —
        otherwise annotating a known failure would rename it and point the
        expectation at a case that does not exist.
        """
        plain = OpsNamedItem(name="torch.add", sample_inputs_func=self._INPUTS)
        annotated = OpsNamedItem(
            name="torch.add",
            mode="xfail_strict",
            reason="wrong values (#1)",
            raises="AssertionError",
            sample_inputs_func=self._INPUTS,
        )
        dump = {"mode": "json", "exclude_unset": True}
        assert annotated.sample_inputs_func.model_dump(
            **dump
        ) == plain.sample_inputs_func.model_dump(**dump)


# ---------------------------------------------------------------------------
# InputTensorSpec with init: "randperm" validation
# ---------------------------------------------------------------------------


class TestRandpermInitValidation:
    def test_missing_high_raises(self):
        """init: randperm requires init_args.high."""
        with pytest.raises(ValueError, match="init_args.high is required"):
            InputTensorSpec(shape=[5], dtype="int64", init="randperm")

    def test_non_int_bounds_raises(self):
        """init: randperm requires integer bounds."""
        with pytest.raises(ValueError, match="randperm requires integer bounds"):
            InputTensorSpec(
                shape=[5], dtype="int64", init="randperm", init_args={"high": 5.5}
            )

    def test_low_gte_high_raises(self):
        """init: randperm requires low < high."""
        with pytest.raises(ValueError, match="randperm requires low < high"):
            InputTensorSpec(
                shape=[5],
                dtype="int64",
                init="randperm",
                init_args={"low": 10, "high": 5},
            )

    def test_numel_gt_range_raises(self):
        """init: randperm requires numel <= high - low."""
        with pytest.raises(ValueError, match="randperm requires needed elements"):
            InputTensorSpec(
                shape=[10], dtype="int64", init="randperm", init_args={"high": 5}
            )

    def test_strided_backing_size_gt_range_raises(self):
        """init: randperm requires strided needed elements <= high - low."""
        with pytest.raises(ValueError, match="randperm requires needed elements"):
            InputTensorSpec(
                shape=[4],
                stride=[2],
                dtype="int64",
                init="randperm",
                init_args={"high": 5},
            )


# ---------------------------------------------------------------------------
# merge_yaml_configs per-file suite_global threading (#7039 / #7040)
# ---------------------------------------------------------------------------

_BETA_LIKE_CONFIG = """
test_suite_config:
  labels: [trunk]
  global:
    supported_dtypes:
      - name: float16
      - name: float32
  files:
    - path: {beta_file}
      unlisted_test_mode: skip
      tests:
        - names:
            - TestBeta::test_foo
          mode: mandatory_success
"""

_MODEL_OPS_LIKE_CONFIG = """
test_suite_config:
  labels: [trunk]
  global:
    supported_dtypes:
      - name: float16
      - name: float64
      - name: complex64
  files:
    - path: {model_ops_file}
      unlisted_test_mode: skip
      tests:
        - names:
            - TestModelOps::test_bar
          mode: mandatory_success
"""


def _merged_doc(merged_path):
    """Load the merged YAML back through load_yaml_config -> OOTTestConfig."""
    config = load_yaml_config(merged_path)
    raw = yaml.safe_load(Path(merged_path).read_text())
    return config, raw


class TestMergeSuiteGlobal:
    def test_each_file_carries_its_own_suite_global(self, tmp_path):
        """A merged run must not let one suite's dtypes widen another's (#7039)."""
        beta = tmp_path / "test_beta.py"
        model_ops = tmp_path / "test_model_ops.py"
        cfg_a = tmp_path / "beta.yaml"
        cfg_b = tmp_path / "model_ops.yaml"
        cfg_a.write_text(_BETA_LIKE_CONFIG.format(beta_file=beta))
        cfg_b.write_text(_MODEL_OPS_LIKE_CONFIG.format(model_ops_file=model_ops))

        merged = merge_yaml_configs([cfg_a, cfg_b], output_dir=tmp_path)
        try:
            config, raw = _merged_doc(merged)
            by_path = {fe.path: fe for fe in config.files}
            # The beta file keeps its own two dtypes, not the merged union...
            assert by_path[str(beta)].suite_global is not None
            assert by_path[str(beta)].suite_global.resolved_supported_dtypes() == {
                torch.float16,
                torch.float32,
            }
            # ...and the model-ops file keeps its own three.
            assert by_path[str(model_ops)].suite_global.resolved_supported_dtypes() == {
                torch.float16,
                torch.float64,
                torch.complex64,
            }
            # The merged top-level global is still the union (fallback for
            # files whose source config declared no global).
            union_names = {
                item["name"]
                for item in raw["test_suite_config"]["global"]["supported_dtypes"]
            }
            assert union_names == {"float16", "float32", "float64", "complex64"}
        finally:
            os.remove(merged)

    def test_file_from_globalless_config_falls_back_to_merged_union(self, tmp_path):
        """A file whose source config has no global runs under the merged union."""
        beta = tmp_path / "test_beta.py"
        plain = tmp_path / "test_plain.py"
        cfg_a = tmp_path / "beta.yaml"
        cfg_b = tmp_path / "plain.yaml"
        cfg_a.write_text(_BETA_LIKE_CONFIG.format(beta_file=beta))
        cfg_b.write_text(
            f"""
test_suite_config:
  labels: [trunk]
  files:
    - path: {plain}
      unlisted_test_mode: skip
"""
        )

        merged = merge_yaml_configs([cfg_a, cfg_b], output_dir=tmp_path)
        try:
            config, _ = _merged_doc(merged)
            by_path = {fe.path: fe for fe in config.files}
            # No suite_global threaded -> None -> load falls back to the
            # merged top-level global (single-config behaviour preserved).
            assert by_path[str(plain)].suite_global is None
            assert by_path[str(beta)].suite_global is not None
        finally:
            os.remove(merged)

    def test_same_path_conflicting_globals_keep_first_and_warn(self, tmp_path, capsys):
        """Two configs claiming one path: the first config's global wins."""
        shared = tmp_path / "test_shared.py"
        cfg_a = tmp_path / "a.yaml"
        cfg_b = tmp_path / "b.yaml"
        cfg_a.write_text(_BETA_LIKE_CONFIG.format(beta_file=shared))
        cfg_b.write_text(_MODEL_OPS_LIKE_CONFIG.format(model_ops_file=shared))

        merged = merge_yaml_configs([cfg_a, cfg_b], output_dir=tmp_path)
        try:
            config, _ = _merged_doc(merged)
            assert len(config.files) == 1
            # First config's narrower dtype set survives the merge.
            assert config.files[0].suite_global.resolved_supported_dtypes() == {
                torch.float16,
                torch.float32,
            }
            err = capsys.readouterr().err
            assert "conflicting suite_global" in err
        finally:
            os.remove(merged)

    def test_single_config_copy_has_no_suite_global(self, tmp_path):
        """The single-config path copies the YAML verbatim -- no threading."""
        beta = tmp_path / "test_beta.py"
        cfg_a = tmp_path / "beta.yaml"
        cfg_a.write_text(_BETA_LIKE_CONFIG.format(beta_file=beta))

        merged = merge_yaml_configs([cfg_a], output_dir=tmp_path)
        try:
            config, raw = _merged_doc(merged)
            assert config.files[0].suite_global is None
            entry = raw["test_suite_config"]["files"][0]
            assert "suite_global" not in entry
        finally:
            os.remove(merged)


class TestEffectiveSuiteGlobal:
    def test_file_entry_suite_global_wins_over_merged_union(self):
        """A file with its own suite_global never runs under the wider union."""
        own = GlobalConfig(supported_dtypes=[{"name": "float16"}])
        merged = GlobalConfig(
            supported_dtypes=[{"name": "float16"}, {"name": "complex64"}]
        )
        fe = FileEntry(path="/tmp/x.py", suite_global=own)
        # The beta file keeps its own dtype set even in a merged run.
        assert effective_suite_global(fe, merged) is own
        assert effective_suite_global(fe, merged).resolved_supported_dtypes() == {
            torch.float16
        }

    def test_globalless_file_falls_back_to_merged_union(self):
        """A file whose source config declared no global uses the merged union."""
        merged = GlobalConfig(
            supported_dtypes=[{"name": "float16"}, {"name": "complex64"}]
        )
        fe = FileEntry(path="/tmp/x.py")  # single-config run: no suite_global
        assert fe.suite_global is None
        # Falls back to the top-level global -- also the single-config path.
        assert effective_suite_global(fe, merged) is merged
