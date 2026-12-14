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

"""spyre-bench list --cases: every case a catalog expands to.
python -m pytest -q -p no:cacheprovider tests/test_list_cases.py
"""

import contextlib
import io
import json
import unittest
from pathlib import Path

from spyre_bench import engine
from spyre_bench.cli import main as cli_main

X = Path(__file__).resolve().parent.parent / "examples"
CENTRAL = str(X / "central")


def run(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = cli_main(["list", *args])
        except SystemExit as stop:
            rc = stop.code
    return rc, out.getvalue(), err.getvalue()


class ListCasesTest(unittest.TestCase):
    def test_prints_the_catalogs_case_names_in_catalog_order(self):
        cat = engine.Catalog([str(X / "kernel-demo")], [], [CENTRAL], [])
        rc, out, _ = run("--cases", "--catalog", str(X / "kernel-demo"), "--central", CENTRAL)
        self.assertEqual(rc, 0)
        self.assertEqual(out.split(), [c["name"] for c in cat.cases])

    def test_json_carries_the_component_and_each_cases_type(self):
        rc, out, _ = run("--cases", "--catalog", str(X / "quality-demo"), "--central", CENTRAL, "--json")
        doc = json.loads(out)
        self.assertEqual(rc, 0)
        self.assertTrue(doc["component"])
        self.assertEqual(set(doc["cases"][0]), {"name", "type", "benchmark", "suite"})

    def test_type_keeps_only_that_type_and_an_absent_type_is_an_error(self):
        rc, out, _ = run(
            "--cases", "--catalog", str(X / "quality-demo"), "--central", CENTRAL, "--type", "quality", "--json"
        )
        self.assertEqual(rc, 0)
        self.assertEqual({c["type"] for c in json.loads(out)["cases"]}, {"quality"})
        rc, _, err = run("--cases", "--catalog", str(X / "kernel-demo"), "--central", CENTRAL, "--type", "quality")
        self.assertEqual(rc, 2)
        self.assertIn("declares no quality case", err)

    def test_a_catalog_with_errors_is_refused_and_lists_nothing(self):
        # no --central: the Environments the demo's cases name are not declared anywhere
        rc, out, err = run("--cases", "--catalog", str(X / "kernel-demo"))
        self.assertEqual(rc, 2)
        self.assertEqual(out, "")
        self.assertIn("no Environment of that name", err)

    def test_it_needs_to_be_told_what_to_list_and_where(self):
        self.assertEqual(run("--catalog", str(X / "kernel-demo"))[0], 2)
        self.assertEqual(run("--cases")[0], 2)


if __name__ == "__main__":
    unittest.main()
