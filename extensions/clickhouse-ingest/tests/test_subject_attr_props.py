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

"""`results --subject-attr` records which commit each component was at, as run props.

The engine writes these itself only on a `bench` bundle, which carries its Results; a run ingested
as measurements -- the perf XML, or a vLLM/benchmarks bundle -- has no Result, so without the flag
its rows name the artifact and nothing that rode on it.
"""

from argparse import ArgumentTypeError, Namespace

import pytest
from spyre_clickhouse_ingest import results

TS = "a" * 40
HF = "c" * 40


def args(pairs):
    return Namespace(subject_attr=pairs, purpose="", model_list_json="")


def test_the_attrs_become_run_props_under_the_keys_the_engine_uses():
    got = results._run_level_props(
        args([("subject.dep.torch-spyre", TS), ("subject.lineage", "main")])
    )
    assert got == {"subject.dep.torch-spyre": TS, "subject.lineage": "main"}


def test_the_props_are_sorted_and_an_empty_value_is_dropped():
    """An unpinned component must not be recorded at an empty version."""
    got = results._subject_attr_props(
        args([("subject.dep.hf-adapters", HF), ("subject.dep.torch-spyre", "")])
    )
    assert got == {"subject.dep.hf-adapters": HF}
    assert results._subject_attr_props(args([])) == {}
    assert results._subject_attr_props(Namespace()) == {}


def test_a_key_outside_the_subject_root_is_refused_not_silently_dropped():
    """The root is the class; a key outside it belongs to another class and the store keeps none."""
    for bad in ("run.purpose=nightly", "dep.torch-spyre=" + TS, "subject=x"):
        with pytest.raises(ArgumentTypeError):
            results._attr_pair(bad)
    for bad in ("subject.dep.torch-spyre", "=" + TS):
        with pytest.raises(ArgumentTypeError):
            results._attr_pair(bad)


def test_a_pair_is_trimmed_so_a_dispatched_value_needs_no_cleaning():
    assert results._attr_pair(" subject.lineage = main ") == ("subject.lineage", "main")


def test_the_attrs_ride_beside_the_purpose_rather_than_replacing_it():
    """Both are run-level flag props: a bench row names why it ran and what ran in it."""
    got = results._run_level_props(
        Namespace(
            subject_attr=[("subject.lineage", "main")],
            purpose="nightly",
            model_list_json="",
        )
    )
    assert got == {"run.purpose": "nightly", "subject.lineage": "main"}


def test_the_attrs_survive_the_bundle_kinds_writer_filter():
    """Reaching args is not reaching the rows: write_vllm and write_generic compose row_props from
    this filter, which passed the cadence and dropped every subject key beside it."""
    from spyre_clickhouse_ingest.writer import run_level_bundle_props

    props = {
        "subject.dep.torch-spyre": TS,
        "subject.dep.hf-adapters": HF,
        "subject.lineage": "main",
        "run.purpose": "nightly",
        "source": "bundle",
    }
    assert run_level_bundle_props(props) == {
        "subject.dep.torch-spyre": TS,
        "subject.dep.hf-adapters": HF,
        "subject.lineage": "main",
        "run.purpose": "nightly",
    }
