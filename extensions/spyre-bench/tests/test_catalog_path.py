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

"""spyre-bench catalogs --datasets: the Dataset defaults a packaged catalog declares, and the CLI."""

import contextlib
import io
import json
from pathlib import Path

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
