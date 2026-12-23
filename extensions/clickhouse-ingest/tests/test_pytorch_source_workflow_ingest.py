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

"""Every `uv run` of the dispatch ingest script must install the clickhouse-ingest library."""

from pathlib import Path
import regex as re

WORKFLOW = (
    Path(__file__).resolve().parents[3]
    / ".github/workflows/build_test_pytorch_source.yaml"
)


def test_uv_run_of_ingest_script_installs_the_library():
    text = WORKFLOW.read_text()
    runs = re.findall(r"uv run((?:[^\n]*\\\n)*[^\n]*)ingest_pytorch_dispatch\.py", text)
    assert runs, "no uv run of ingest_pytorch_dispatch.py found"
    for cmd in runs:
        assert "extensions/clickhouse-ingest" in cmd, cmd


def test_each_job_checks_the_library_before_its_first_report_step():
    text = WORKFLOW.read_text()
    jobs = re.split(r"\n  (?=[a-z_-]+:\n    name:)", text)
    checked = [j for j in jobs if "ingest_pytorch_dispatch.py" in j]
    assert len(checked) == 2
    for job in checked:
        check = job.index("Check ingest library resolves")
        assert (
            "--with ./torch-spyre/extensions/clickhouse-ingest"
            in job[check : check + 400]
        )
        first_report = re.search(r"- name: ['\"]?Report", job).start()
        assert check < first_report
