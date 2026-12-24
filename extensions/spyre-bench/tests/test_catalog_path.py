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

"""spyre-bench catalogs: the Datasets, Models and Environments a packaged catalog declares, and the CLI.

A description is optional in the catalogs and most Models have none, so the listings report an empty one
rather than inventing text; saying so is the caller's job.
"""

import contextlib
import io
import json
from pathlib import Path

import pytest

from spyre_bench import catalog_path


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = catalog_path.main(list(argv))
    return code, out.getvalue(), err.getvalue()


def test_the_packaged_datasets_are_listed_in_authored_order():
    got = catalog_path.datasets()
    assert [d["name"] for d in got][:3] == ["trace-cics", "trace-aiops", "trace-db2"]
    assert {"gsm8k", "mmlu"} <= {d["name"] for d in got}
    assert got[0] == {"name": "trace-cics", "role": "trace",
                      "description": "recorded CICS router prompts, replayed in recorded order"}  # fmt: skip


def test_a_catalog_with_no_datasets_file_offers_none(tmp_path, monkeypatch):
    (tmp_path / "plain").mkdir()
    (tmp_path / "plain" / "models.yaml").write_text("apiVersion: bench/v1alpha1\nkind: Model\nmetadata: {name: m}\n")
    monkeypatch.setattr(catalog_path, "ROOT", tmp_path)
    assert catalog_path.datasets("plain") == []


def test_json_prints_the_name_description_and_role():
    code, out, _ = run_cli("--datasets", "--json")
    assert code == 0
    (first, *_) = json.loads(out)["datasets"]
    assert set(first) == {"name", "description", "role"}


def test_plain_datasets_prints_one_name_per_line():
    code, out, _ = run_cli("--datasets")
    assert code == 0
    assert out.splitlines()[:2] == ["trace-cics", "trace-aiops"]


def test_datasets_defaults_to_the_llm_catalog():
    code, out, _ = run_cli("--datasets", "llm")
    assert code == 0 and "trace-cics" in out


def test_json_without_datasets_is_a_usage_error():
    code, _, err = run_cli("--json")
    assert code == 2 and "--json applies to --datasets" in err


def test_an_unknown_catalog_is_a_usage_error():
    code, _, err = run_cli("--datasets", "nope")
    assert code == 2 and "no packaged catalog 'nope'" in err


def test_path_still_prints_the_catalog_directory():
    code, out, _ = run_cli("--path", "llm")
    assert code == 0 and Path(out.strip()).is_dir()


def test_the_packaged_models_are_listed_with_what_the_catalog_states_about_them():
    got = catalog_path.models()
    assert got[0] == {"name": "micro-g3.3-8b-instruct-1b", "description": "the small decoder the smoke cases use",
                      "family": "granite", "architecture": "decoder-only"}  # fmt: skip
    assert {"granite-3.3-8b-instruct", "granite-4.1-8b", "llama-3.1-8b-instruct"} <= {m["name"] for m in got}


def test_a_model_without_a_description_reports_an_empty_one():
    """Most packaged Models have none. An empty string is the honest answer; the caller says so in words."""
    by_name = {m["name"]: m for m in catalog_path.models()}
    assert by_name["granite-3.3-8b-instruct"]["description"] == ""
    assert sum(1 for m in catalog_path.models() if not m["description"]) > 1, "several Models have no description"


def test_a_model_that_states_no_family_or_architecture_reports_them_empty():
    by_name = {m["name"]: m for m in catalog_path.models()}
    assert by_name["phi-4"] == {"name": "phi-4", "description": "", "family": "", "architecture": ""}


def test_the_packaged_environments_are_listed_with_their_card_count():
    got = catalog_path.environments()
    assert got == [
        {"name": "spyre-1card", "description": "one Spyre card", "cards": 1, "device_class": "spyre/pf"},
        {
            "name": "spyre-2card",
            "description": "two Spyre cards, for a tensor-parallel-2 case",
            "cards": 2,
            "device_class": "spyre/pf",
        },
        {
            "name": "spyre-4card",
            "description": "four Spyre cards, for a tensor-parallel-4 case",
            "cards": 4,
            "device_class": "spyre/pf",
        },
    ]


def test_an_environment_without_a_device_request_has_a_null_card_count(tmp_path, monkeypatch):
    """`cards: None` says the Environment states none; a zero would read as "it asked for no cards"."""
    (tmp_path / "bare").mkdir()
    (tmp_path / "bare" / "environments.yaml").write_text(
        "apiVersion: bench/v1alpha1\nkind: Environment\nmetadata: {name: nowhere}\nspec: {}\n"
    )
    monkeypatch.setattr(catalog_path, "ROOT", tmp_path)
    assert catalog_path.environments("bare") == [
        {"name": "nowhere", "description": "", "cards": None, "device_class": ""}
    ]


def test_a_catalog_with_no_models_or_environments_file_offers_none(tmp_path, monkeypatch):
    (tmp_path / "plain").mkdir()
    (tmp_path / "plain" / "datasets.yaml").write_text(
        "apiVersion: bench/v1alpha1\nkind: Dataset\nmetadata: {name: d}\n"
    )
    monkeypatch.setattr(catalog_path, "ROOT", tmp_path)
    assert catalog_path.models("plain") == []
    assert catalog_path.environments("plain") == []


def test_a_document_without_a_name_is_skipped_rather_than_listed_blank(tmp_path, monkeypatch):
    (tmp_path / "odd").mkdir()
    (tmp_path / "odd" / "models.yaml").write_text(
        "apiVersion: bench/v1alpha1\nkind: Model\nmetadata: {description: no name}\n"
        "---\napiVersion: bench/v1alpha1\nkind: Model\nmetadata: {name: real}\n"
        "---\napiVersion: bench/v1alpha1\nkind: Asset\nmetadata: {name: not-a-model}\n"
    )
    monkeypatch.setattr(catalog_path, "ROOT", tmp_path)
    assert [m["name"] for m in catalog_path.models("odd")] == ["real"], "unnamed docs and other kinds are left out"


def test_each_listing_flag_prints_its_own_key_in_json():
    for flag, key in (("--datasets", "datasets"), ("--models", "models"), ("--environments", "environments")):
        code, out, _ = run_cli(flag, "--json")
        assert code == 0, flag
        doc = json.loads(out)
        assert set(doc) == {key}, flag
        assert all({"name", "description"} <= set(row) for row in doc[key]), flag


def test_each_listing_flag_prints_one_name_per_line_without_json():
    code, out, _ = run_cli("--environments")
    assert code == 0 and out.splitlines() == ["spyre-1card", "spyre-2card", "spyre-4card"]


def test_the_listing_flags_are_mutually_exclusive():
    """argparse rejects the pair itself, so this one exits rather than returning a code."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), pytest.raises(SystemExit) as exit_:
        catalog_path.main(["--models", "--datasets"])
    assert exit_.value.code == 2 and "not allowed with argument" in err.getvalue()


def test_json_without_a_listing_flag_names_every_flag_it_applies_to():
    code, _, err = run_cli("--json")
    assert code == 2 and "--json applies to --datasets, --models, --environments" in err


def test_an_unknown_catalog_is_a_usage_error_for_every_listing():
    for flag in ("--datasets", "--models", "--environments"):
        code, _, err = run_cli(flag, "nope")
        assert code == 2 and "no packaged catalog 'nope'" in err, flag


def test_the_verb_is_registered():
    from spyre_bench.cli import VERBS

    assert VERBS["catalogs"][0] == "spyre_bench.catalog_path"
