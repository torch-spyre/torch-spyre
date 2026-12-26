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

"""spyre-bench command line: validate, explain, ids, list, plan, run, upload, resolve-results, ondemand, verdict, accept, reference, invalidate, analyze, dataset, catalogs, suites, mk, query, gen-schemas."""

import sys

VERBS = {
    "plan": ("spyre_bench.plan", "expand a request into cases and mark each run, reuse or skip (plan.json)"),
    "list": ("spyre_bench.list_cases", "list what a catalog declares: every case it expands to, with its type"),
    "run": ("spyre_bench.run", "execute a plan's cases, write results, optionally ingest and verify rows landed"),
    "upload": (
        "spyre_bench.upload",
        "seal a results directory and send it to the results inbox (dry run unless --apply)",
    ),
    "convert-vllm": (
        "spyre_bench.convert_vllm",
        "convert native `vllm bench {latency,throughput,serve}` JSON into a benchmarks results file",
    ),
    "resolve-results": (
        "spyre_bench.resolve_results",
        "resolve a bench/v1alpha1 BenchmarkResults envelope into a benchmarks results file",
    ),
    "ondemand": (
        "spyre_bench.ondemand",
        "parse a PR comment, authorize it, render the plan preview (on-demand PR runs)",
    ),
    "verdict": ("spyre_bench.verdict", "print the stored verdict of a run or artifact (advisory)"),
    "accept": ("spyre_bench.accept", "propose a stored run as the new accepted baseline (anchor) of its series"),
    "reference": (
        "spyre_bench.reference",
        "create, validate, seal, submit and compare reference data (approval is UI-only in v1)",
    ),
    "validate": ("spyre_bench.validate", "validate catalogs against the core schemas, packs and cross-resource rules"),
    "explain": ("spyre_bench.explain", "show a case with every reference resolved, its identity and its plan record"),
    "ids": ("spyre_bench.ids", "print the stored benchmark_id of each case, or its derivation inputs (--inputs)"),
    "invalidate": (
        "spyre_bench.invalidate",
        "preview, record, restore and list invalidations of stored results (incident handling)",
    ),
    "analyze": ("spyre_bench.analysis", "evaluate an Analysis (derive, compare) over stored Results"),
    "dataset": (
        "spyre_bench.dataset_add",
        "add, list and check datasets: store staging plus Dataset/Asset definitions",
    ),
    "catalogs": ("spyre_bench.catalog_path", "the shared catalogs this package ships, and where to find them"),
    "suites": ("spyre_bench.suite_path", "the benchmark bundles this package ships, for Project.spec.adopts"),
    "mk": ("spyre_bench.mk_path", "the Make fragment this package ships, for a repo to -include"),
    "query": ("spyre_bench.query", "read stored results: overview, suites, one benchmark's series, compare"),
    "gen-schemas": ("spyre_bench.gen_schemas", "regenerate (or --check) the core JSON Schemas"),
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in VERBS:
        out = sys.stdout if not argv or argv[0] in ("-h", "--help") else sys.stderr
        print("usage: spyre-bench VERB [args]\n", file=out)
        for verb, (_, doc) in VERBS.items():
            print(f"  {verb:<12} {doc}", file=out)
        return 0 if out is sys.stdout else 2
    import importlib

    try:
        return importlib.import_module(VERBS[argv[0]][0]).main(argv[1:])
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            return 2
        return e.code if isinstance(e.code, int) else 0
    except (FileNotFoundError, NotADirectoryError) as e:
        print(f"error: {e.filename or e}: no such file or directory", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
