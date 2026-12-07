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

"""`spyre-bench suites`: the benchmark bundles this package ships, and where they are installed.

A bundle holds the Suites and Benchmarks several products measure the same way: the shapes, the
loads, the metric sets. What stays with a product is how to invoke them, so a repository names a
bundle in `Project.spec.adopts` and supplies one `run` and `identity` block per suite instead of a
tree of Benchmark files. A bundle of your own is a directory passed with `--suite-dir`.
"""

import argparse

from spyre_bench import engine
from spyre_bench.cliutil import run_main


def execute(a):
    if a.path:
        print(engine.suite_dir(a.path) or _unknown(a.path))
        return 0 if engine.suite_dir(a.path) else 2
    names = engine.available_suites()
    if not names:
        print("this install ships no benchmark bundles")
        return 0
    for name in names:
        print(f"{name}\t{engine.SUITES_ROOT / name}")
    return 0


def _unknown(name):
    have = ", ".join(engine.available_suites()) or "none"
    raise SystemExit(f"no packaged bundle {name!r} (ships: {have})")


def parser():
    ap = argparse.ArgumentParser(prog="spyre-bench suites", description=__doc__)
    ap.add_argument("--path", metavar="NAME", help="print just this bundle's directory")
    return ap


def main(argv=None):
    return run_main(execute, parser(), argv)


if __name__ == "__main__":
    raise SystemExit(main())
