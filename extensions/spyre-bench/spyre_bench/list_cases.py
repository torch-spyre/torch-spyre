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

"""spyre-bench list --cases: the cases a catalog declares, without building a plan.

    spyre-bench list --cases --catalog benchmarks [--central DIR] [--type perf|quality] [--json]
    spyre-bench list --cases --catalog benchmarks --selection ops-core --json

Prints one case name per line, or with --json {"component", "cases": [{"name", "type", "benchmark", "suite", "disc"}]}.
It reads the same catalog `plan` does, so it needs no request, stored results or cards. Exit 2 when the catalog has
errors or declares no case of the asked type.

`--selection` narrows to what one Selection (or a comma list of case names) resolves to, through the same
`engine.resolve_selection` a plan uses, so the two can never disagree about what a name means. `disc` is the
ingest derivation's discriminators, which is how a row of a producer's report is attributed back to a case --
what lets the sendnn leg measure the same named cases on the old stack.
"""

import argparse
import json
import sys

from spyre_bench import engine

# The discriminators a perf report's rows carry, in the order the derivation hashes them.
# `tensor_parallel` is the vLLM profile's own, and it is how a second stack knows whether a case
# fits the cards its replica holds. Additive: the comprehension below keeps only the keys a case
# actually has, so an op or a granite case still carries exactly what it carried before.
DISC_KEYS = ("record_type", "config_name", "input_shapes", "run_mode", "tensor_parallel")


def case_disc(cat, c):
    """The ingest discriminators that identify this case's rows, or None when it derives no ingest id."""
    inputs = cat.ingest_inputs(c)
    if inputs is None:
        return None
    disc = inputs["disc"]
    return {"operation_name": inputs["name"], **{k: disc[k] for k in DISC_KEYS if k in disc}}


def case_rows(cat, type_=None, cases=None):
    """One row per case, in catalog order, optionally of one measurement type or one selection's cases."""
    keep = None if cases is None else {c["name"] for c in cases}
    return [
        {
            "name": c["name"],
            "type": c["type"],
            "benchmark": c["benchmark"],
            "suite": c.get("suite"),
            "disc": case_disc(cat, c),
        }
        for c in cat.cases
        if (not type_ or c["type"] == type_) and (keep is None or c["name"] in keep)
    ]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="spyre-bench list", description=__doc__.splitlines()[0])
    ap.add_argument("--cases", action="store_true", help="list the cases the catalog expands to")
    ap.add_argument("--catalog", help="definitions directory (BENCH_DIR)")
    ap.add_argument("--pack", action="append", default=[])
    ap.add_argument("--central", action="append", default=[])
    ap.add_argument("--suite-dir", action="append", default=[], help="extra benchmark bundle directory")
    ap.add_argument("--type", dest="type_", help="only cases of this measurement type (perf, quality)")
    ap.add_argument("--selection", help="only the cases this Selection, or comma list of case names, resolves to")
    ap.add_argument(
        "--json", action="store_true", help="name, type, benchmark, suite and ingest discriminators of each case"
    )
    a = ap.parse_args(argv)
    if not a.cases:
        ap.error("say what to list: --cases")
    if not a.catalog:
        ap.error("--catalog is required")
    cat = engine.Catalog([a.catalog], a.pack, a.central, a.suite_dir)
    if cat.errors:
        print("\n".join(cat.errors), file=sys.stderr)
        return 2
    chosen = None
    if a.selection:
        sel = {"cases": [n for n in (s.strip() for s in a.selection.split(",")) if n]}
        if a.type_:
            sel["type"] = a.type_
        try:
            chosen, _ = engine.resolve_selection(cat, sel)
        except engine.PlanError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    rows = case_rows(cat, a.type_, chosen)
    if not rows:
        if a.selection:
            print(f"error: selection {a.selection!r} resolves to no case", file=sys.stderr)
            return 2
        kind = f"{a.type_} " if a.type_ else ""
        print(f"error: the catalog declares no {kind}case", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps({"component": cat.component, "cases": rows}, indent=1))
    else:
        print("\n".join(r["name"] for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
