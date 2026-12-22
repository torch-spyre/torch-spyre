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

"""The ingest and benchmarks/tools/run_kernel_case.py must name a model record the same way.

run_kernel_case.py keeps a copy of results.py's naming rule (it cannot import the ingest). A
drift between the two splits one model into two series. benchmarks/tests/test_case_runner.py has
a parity test too, but it sits behind importorskip("clickhouse_connect"); this one has no such
guard, so it runs everywhere the ingest tests run.
"""

import importlib.util
from pathlib import Path

import pytest

from spyre_clickhouse_ingest import results, sendnn

_RUNNER = (
    Path(__file__).resolve().parents[3] / "benchmarks" / "tools" / "run_kernel_case.py"
)


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("run_kernel_case_parity", _RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_CASES = [
    # hf-adapters names carry the model
    ("granite_granite-3.3-2b-instruct_bs4_pl128_x", {}, "granite-3.3-2b-instruct"),
    ("granite_granite-4.0-1b-base_bs1_pl512_x", {}, "granite-4.0-1b-base"),
    # a model name that has an underscore of its own, or does not start with "granite"
    ("granite_granite-4.0_h-tiny_bs1_pl512_x", {}, "granite-4.0_h-tiny"),
    ("granite_tiny-random_bs1_x", {}, "tiny-random"),
    # the FMS run's names carry no model: the only names that get the legacy one
    ("granite_bs4_pl128_x", {}, "granite-8b-fms"),
    ("granite_bs1_pl512_prefill_only_full_model", {}, "granite-8b-fms"),
    # an explicit tag always wins
    ("granite_bs4_pl128_x", {"model": "org/explicit"}, "org/explicit"),
    ("granite_tiny-random_bs1_x", {"model": "org/explicit"}, "org/explicit"),
    ("anything", {"model": "gpt2"}, "gpt2"),
    # a granite_ name that names no model and is not the FMS shape is not guessed
    ("granite_x", {}, "granite_x"),
]


@pytest.mark.parametrize("op, tags, expected", _CASES)
def test_model_name_is_the_same_in_the_ingest_and_the_runner(
    runner, op, tags, expected
):
    assert results._model_operation_name(op, tags) == expected
    assert runner.model_name(tags, op) == expected
    assert runner.is_model(tags, op) == results._is_model_record(op, tags)


@pytest.mark.parametrize(
    "op", ["granite_granite-4.0_h-tiny_bs1_pl512_x", "granite_tiny-random_bs1_x"]
)
def test_only_the_fms_shape_gets_the_legacy_name(runner, op):
    """Ashok's two repros: a different model must never be labelled granite-8b-fms."""
    assert results._model_operation_name(op, {}) != results.LEGACY_GRANITE_MODEL
    assert runner.model_name({}, op) != runner.LEGACY_GRANITE_MODEL


def test_the_legacy_name_is_one_value_everywhere(runner):
    assert (
        results.LEGACY_GRANITE_MODEL
        == sendnn.LEGACY_GRANITE_MODEL
        == runner.LEGACY_GRANITE_MODEL
        == "granite-8b-fms"
    )
