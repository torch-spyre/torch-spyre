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

"""Unit tests for OOT framework utilities changed in PR #4588.

Covers:
  - _filter_entries_by_platform  (platform-tag override logic, #3902)
  - _platform_excluded           (exclude__plat_<arch> entry-level gate)
  - _extract_op_name_from_method (OpDTypes.none / no-dtype-suffix path, #3444)
  - _select_case_by_op_index     (per-case expectation lookup, #6937)
  - OpsNamedItem mode/reason/raises (per-case expectation, #6937)
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from typing import List
from unittest.mock import patch

import pytest

from oot_framework.oot_test_config_models import OpsNamedItem
from oot_framework.oot_test_utilities import (
    _extract_op_name_from_method,
    _filter_entries_by_platform,
    _platform_excluded,
    _select_case_by_op_index,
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
# InputTensorSpec with init: "randperm"
# ---------------------------------------------------------------------------


class TestRandpermInitValidation:
    def test_missing_high_raises(self):
        """init: randperm requires init_args.high."""
        import pytest
        from oot_framework.oot_test_config_models import InputTensorSpec

        with pytest.raises(ValueError, match="init_args.high is required"):
            InputTensorSpec(shape=[5], dtype="int64", init="randperm")

    def test_non_int_bounds_raises(self):
        """init: randperm requires integer bounds."""
        import pytest
        from oot_framework.oot_test_config_models import InputTensorSpec

        with pytest.raises(ValueError, match="randperm requires integer bounds"):
            InputTensorSpec(
                shape=[5], dtype="int64", init="randperm", init_args={"high": 5.5}
            )

    def test_low_gte_high_raises(self):
        """init: randperm requires low < high."""
        import pytest
        from oot_framework.oot_test_config_models import InputTensorSpec

        with pytest.raises(ValueError, match="randperm requires low < high"):
            InputTensorSpec(
                shape=[5],
                dtype="int64",
                init="randperm",
                init_args={"low": 10, "high": 5},
            )

    def test_numel_gt_range_raises(self):
        """init: randperm requires numel <= high - low."""
        import pytest
        from oot_framework.oot_test_config_models import InputTensorSpec

        with pytest.raises(ValueError, match="randperm requires needed elements"):
            InputTensorSpec(
                shape=[10], dtype="int64", init="randperm", init_args={"high": 5}
            )

    def test_strided_backing_size_gt_range_raises(self):
        """init: randperm requires strided needed elements <= high - low."""
        import pytest
        from oot_framework.oot_test_config_models import InputTensorSpec

        with pytest.raises(ValueError, match="randperm requires needed elements"):
            InputTensorSpec(
                shape=[4],
                stride=[2],
                dtype="int64",
                init="randperm",
                init_args={"high": 5},
            )


class TestRandpermInitBuild:
    def test_distinct_values_and_reproducibility(self):
        """init: randperm produces distinct elements within [low, high) and is seed-reproducible."""
        import torch
        from oot_framework.oot_test_config_models import InputTensorSpec

        with patch.object(torch.random, "_seed_custom_device", return_value=None):
            spec = InputTensorSpec(
                shape=[512],
                dtype="int64",
                init="randperm",
                init_args={"high": 197632},
            )
            t1 = spec.build(seed=123)
            t2 = spec.build(seed=123)
            t3 = spec.build(seed=456)

            assert t1.shape == torch.Size([512])
            assert t1.dtype == torch.int64
            assert len(torch.unique(t1)) == 512
            assert torch.equal(t1, t2)
            assert not torch.equal(t1, t3)
            assert t1.min().item() >= 0
            assert t1.max().item() < 197632

    def test_int32_and_nonzero_low(self):
        """init: randperm supports int32 and non-zero low bounds."""
        import torch
        from oot_framework.oot_test_config_models import InputTensorSpec

        with patch.object(torch.random, "_seed_custom_device", return_value=None):
            spec_i32 = InputTensorSpec(
                shape=[10],
                dtype="int32",
                init="randperm",
                init_args={"low": 50, "high": 100},
            )
            t_i32 = spec_i32.build(seed=789)

            assert t_i32.dtype == torch.int32
            assert len(torch.unique(t_i32)) == 10
            assert t_i32.min().item() >= 50
            assert t_i32.max().item() < 100

    def test_strided_tensor_build(self):
        """init: randperm supports strided tensors when backing buffer fits."""
        import torch
        from oot_framework.oot_test_config_models import InputTensorSpec

        with patch.object(torch.random, "_seed_custom_device", return_value=None):
            spec_strided = InputTensorSpec(
                shape=[4],
                stride=[2],
                dtype="int64",
                init="randperm",
                init_args={"high": 20},
            )
            t_strided = spec_strided.build(seed=101)

            assert t_strided.shape == torch.Size([4])
            assert t_strided.stride() == (2,)
            assert len(torch.unique(t_strided)) == 4
