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

Prints one case name per line, or with --json {"component", "cases": [{"name", "type", "benchmark", "suite"}]}. It reads
the same catalog `plan` does, so it needs no request, stored results or cards. Exit 2 when the catalog has errors or
declares no case of the asked type.
"""

import argparse
import json
import sys

from spyre_bench import engine


def case_rows(cat, type_=None):
    """One row per case of the catalog, in catalog order, optionally of one measurement type."""
    return [
        {"name": c["name"], "type": c["type"], "benchmark": c["benchmark"], "suite": c.get("suite")}
        for c in cat.cases
        if not type_ or c["type"] == type_
    ]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="spyre-bench list", description=__doc__.splitlines()[0])
    ap.add_argument("--cases", action="store_true", help="list the cases the catalog expands to")
    ap.add_argument("--catalog", help="definitions directory (BENCH_DIR)")
    ap.add_argument("--pack", action="append", default=[])
    ap.add_argument("--central", action="append", default=[])
    ap.add_argument("--suite-dir", action="append", default=[], help="extra benchmark bundle directory")
    ap.add_argument("--type", dest="type_", help="only cases of this measurement type (perf, quality)")
    ap.add_argument(
        "--json", action="store_true", help="name, type, benchmark and suite of each case, and the component"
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
    rows = case_rows(cat, a.type_)
    if not rows:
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
