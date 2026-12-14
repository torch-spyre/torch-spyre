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

"""`spyre-bench mk`: the Make fragment this package ships, and where it is installed.

The bench-* targets that only wrap the CLI are the same in every product, so they travel with the
engine instead of being copied per repository. A repository includes the printed path and adds only
its own per-case runners:

    -include $(shell $(BENCH) mk --path 2>/dev/null)

`-include` rather than `include`, so a checkout without the engine installed loses the bench targets
instead of failing to parse at all.
"""

import argparse
from pathlib import Path

from spyre_bench.cliutil import UsageError, run_main

ROOT = Path(__file__).resolve().parent / "mk"


def available():
    return sorted(p.name for p in ROOT.glob("*.mk")) if ROOT.is_dir() else []


def path_of(name):
    f = ROOT / name
    if not f.is_file():
        raise UsageError(f"no packaged fragment {name!r} (have: {', '.join(available()) or 'none'})")
    return f


def execute(a):
    if a.path:
        print(path_of("bench.mk" if a.path is True else a.path))
        return 0
    names = available()
    if not names:
        print("this install ships no Make fragments")
        return 0
    for name in names:
        print(f"{name}\t{ROOT / name}")
    return 0


def parser():
    ap = argparse.ArgumentParser(prog="spyre-bench mk", description=__doc__)
    ap.add_argument(
        "--path",
        nargs="?",
        const=True,
        metavar="NAME",
        help="print the fragment's path, for `-include` (default bench.mk)",
    )
    return ap


def main(argv=None):
    return run_main(execute, parser(), argv)


if __name__ == "__main__":
    raise SystemExit(main())
