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
# The example that mirrors a real producer: Selections, and ingest-mode identity, so its cases
# carry the `disc` a report row is matched against. Its Environments are the shared ones.
PERF = str(X / "real-perf-suite")
SHARED = str(Path(__file__).resolve().parent.parent / "spyre_bench" / "catalogs" / "llm")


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
        self.assertEqual(set(doc["cases"][0]), {"name", "type", "benchmark", "suite", "disc"})

    def test_a_case_that_derives_no_ingest_id_carries_no_disc(self):
        # Only `identity: {mode: ingest}` says which report rows are a case's; an engine-id case
        # has none, and must say so rather than offer keys that match nothing.
        rc, out, _ = run("--cases", "--catalog", str(X / "kernel-demo"), "--central", CENTRAL, "--json")
        self.assertEqual(rc, 0)
        self.assertEqual({c["disc"] for c in json.loads(out)["cases"]}, {None})


class SelectionTest(unittest.TestCase):
    """`--selection`: the same cases a plan of that selection would hold, with their report keys."""

    def perf(self, *args):
        return run("--cases", "--catalog", PERF, "--central", SHARED, *args)

    def test_a_named_selection_resolves_to_the_cases_a_plan_would_run(self):
        # 19 is ops-core's own count in the nightly table of docs/dev/12 (test_docs_examples.REAL).
        rc, out, _ = self.perf("--selection", "ops-core", "--json")
        self.assertEqual(rc, 0)
        self.assertEqual(len(json.loads(out)["cases"]), 19)
        rc, out, _ = self.perf("--selection", "smoke", "--json")
        self.assertEqual(rc, 0)
        self.assertEqual([c["name"] for c in json.loads(out)["cases"]], ["matmul_prefill-n4096"])

    def test_a_comma_list_of_case_names_is_a_selection_too(self):
        rc, out, _ = self.perf("--selection", "softmax_prefill,matmul_decode-n1024", "--json")
        self.assertEqual(rc, 0)
        self.assertEqual(
            sorted(c["name"] for c in json.loads(out)["cases"]), ["matmul_decode-n1024", "softmax_prefill"]
        )

    def test_the_disc_names_the_report_rows_of_each_case(self):
        rc, out, _ = self.perf("--selection", "matmul_prefill-n4096", "--json")
        self.assertEqual(rc, 0)
        (case,) = json.loads(out)["cases"]
        self.assertEqual(
            case["disc"],
            {
                "operation_name": "matmul",
                "record_type": "op",
                "config_name": "",
                "input_shapes": "[[1, 512, 4096], [4096, 4096]]",
                "run_mode": "op_benchmark",
            },
        )

    def test_it_lists_exactly_what_a_plan_of_the_same_selection_holds(self):
        """The invariant the second stack rests on: both halves measure the same named cases.

        Structurally true today -- `plan` and `list` call one `engine.resolve_selection` -- and this
        is what fails if anyone forks that back into two copies.
        """
        cat = engine.Catalog([PERF], [], [SHARED], [])
        self.assertEqual(cat.errors, [])
        leg = {"arch": "x86_64", "devices": {"spyre/pf": 1}, "nodes": 1}
        for name in ("smoke", "ops-sanity", "ops-core", "ops-extended"):
            with self.subTest(selection=name):
                rc, out, err = self.perf("--selection", name, "--json")
                self.assertEqual(rc, 0, err)
                listed = sorted(c["name"] for c in json.loads(out)["cases"])
                planned = sorted(
                    r["name"]
                    for r in engine.plan(cat, {"purpose": "nightly", "selection": {"cases": [name]}}, leg)["cases"]
                )
                self.assertEqual(listed, planned)

    def test_an_unknown_selection_is_an_error_and_lists_nothing(self):
        rc, out, err = self.perf("--selection", "no-such-thing")
        self.assertEqual(rc, 2)
        self.assertEqual(out, "")
        self.assertIn("unknown case or selection", err)

    def test_a_selection_of_another_type_resolves_to_no_case(self):
        rc, _, err = self.perf("--selection", "ops-core", "--type", "quality")
        self.assertEqual(rc, 2)
        self.assertIn("resolves to no case", err)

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
