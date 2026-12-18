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

"""`spyre-bench catalogs`: the shared catalogs this package ships, and where they are installed.

A product catalog has to resolve every reference it makes or it does not validate at all, so the
nouns several products share (the recorded traces, the models, the card-count Environments) travel
with the engine instead of with one product. A caller passes the printed directory as `--central`,
where it composes with a deployment's own central catalog rather than replacing it.

`--datasets` lists the Dataset names a packaged catalog declares (the defaults a converter or an
upload form offers); `--path` still prints the directory.
"""

import argparse
import json
from pathlib import Path

import yaml

from spyre_bench.cliutil import UsageError, run_main

ROOT = Path(__file__).resolve().parent / "catalogs"
DATASETS_FILE = "datasets.yaml"
DATASETS_CATALOG = "llm"


def available():
    return sorted(p.name for p in ROOT.iterdir() if p.is_dir() and any(p.glob("*.yaml"))) if ROOT.is_dir() else []


def path_of(name):
    directory = ROOT / name
    if not directory.is_dir() or not any(directory.glob("*.yaml")):
        raise UsageError(f"no packaged catalog {name!r} (have: {', '.join(available()) or 'none'})")
    return directory


def datasets(catalog=None):
    """[{name, description, role}] the packaged catalog declares, in authored order; [] when it ships
    none. Read from <catalog>/datasets.yaml, the file `spyre-bench dataset add` writes."""
    path = path_of(catalog or DATASETS_CATALOG) / DATASETS_FILE
    try:
        docs = list(yaml.safe_load_all(path.read_text()))
    except OSError:  # a catalog with no datasets is not an error: it just offers no defaults
        return []
    out = []
    for doc in docs:
        if not isinstance(doc, dict) or doc.get("kind") != "Dataset":
            continue
        meta, spec = doc.get("metadata"), doc.get("spec")
        name = meta.get("name") if isinstance(meta, dict) else None
        if not isinstance(name, str) or not name.strip():
            continue
        out.append(
            {
                "name": name.strip(),
                "description": str(meta.get("description") or ""),
                "role": str((spec or {}).get("role") or "") if isinstance(spec, dict) else "",
            }
        )
    return out


def execute(a):
    if a.json and a.datasets is None:
        raise UsageError("--json applies to --datasets")
    if a.datasets is not None:
        rows = datasets(a.datasets)
        if a.json:
            print(json.dumps({"datasets": rows}, indent=1))
        else:
            for row in rows:
                print(row["name"])
        return 0
    if a.path:
        print(path_of(a.path))
        return 0
    names = available()
    if not names:
        print("this install ships no shared catalogs")
        return 0
    for name in names:
        print(f"{name}\t{ROOT / name}")
    return 0


def parser():
    ap = argparse.ArgumentParser(prog="spyre-bench catalogs", description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--path", metavar="NAME", help="print just this catalog's directory, for --central")
    group.add_argument("--datasets", nargs="?", const=DATASETS_CATALOG, metavar="NAME",
                       help=f"list the Dataset names a packaged catalog declares (default: {DATASETS_CATALOG})")  # fmt: skip
    ap.add_argument("--json", action="store_true", help="with --datasets: name, description and role of each")  # fmt: skip
    return ap


def main(argv=None):
    return run_main(execute, parser(), argv)


if __name__ == "__main__":
    raise SystemExit(main())
