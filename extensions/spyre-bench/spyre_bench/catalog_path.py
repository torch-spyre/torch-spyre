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

`--datasets`, `--models` and `--environments` list what a packaged catalog declares of each (the
defaults a converter, an upload form or a dashboard offers); `--path` still prints the directory.

Assets and Stores are deliberately not listable: they are the byte provenance behind these nouns
(which revision, which bucket), not a menu anyone picks from.
"""

import argparse
import json
from pathlib import Path

import yaml

from spyre_bench.cliutil import UsageError, run_main

ROOT = Path(__file__).resolve().parent / "catalogs"
DATASETS_FILE = "datasets.yaml"
DATASETS_CATALOG = "llm"
MODELS_FILE = "models.yaml"
ENVIRONMENTS_FILE = "environments.yaml"


def available():
    return sorted(p.name for p in ROOT.iterdir() if p.is_dir() and any(p.glob("*.yaml"))) if ROOT.is_dir() else []


def path_of(name):
    directory = ROOT / name
    if not directory.is_dir() or not any(directory.glob("*.yaml")):
        raise UsageError(f"no packaged catalog {name!r} (have: {', '.join(available()) or 'none'})")
    return directory


def _text(value):
    """A scalar as a plain string; anything absent or structured reads as empty, never as "None"."""
    return str(value).strip() if isinstance(value, (str, int, float)) else ""


def _declared(catalog, filename, kind):
    """(metadata, spec) of every `kind` document in <catalog>/<filename>, in authored order.

    A document without a usable metadata.name is skipped: it names nothing a caller could pick.
    A catalog that ships no such file is not an error -- it just declares none of that noun.
    """
    try:
        docs = list(yaml.safe_load_all((path_of(catalog) / filename).read_text()))
    except OSError:
        return []
    out = []
    for doc in docs:
        if not isinstance(doc, dict) or doc.get("kind") != kind:
            continue
        meta = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else None
        name = _text(meta.get("name")) if meta else ""
        if not name:
            continue
        out.append((meta, doc.get("spec") if isinstance(doc.get("spec"), dict) else {}))
    return out


def _row(meta, extra):
    """The two fields every listing carries, plus the kind's own. `description` is often unset in the
    packaged catalogs, and is reported as empty rather than invented: the caller says so in its words."""
    return {"name": _text(meta.get("name")), "description": _text(meta.get("description")), **extra}


def datasets(catalog=None):
    """[{name, description, role}] the packaged catalog declares, in authored order; [] when it ships
    none. Read from <catalog>/datasets.yaml, the file `spyre-bench dataset add` writes."""
    return [
        _row(meta, {"role": _text(spec.get("role"))})
        for meta, spec in _declared(catalog or DATASETS_CATALOG, DATASETS_FILE, "Dataset")
    ]


def models(catalog=None):
    """[{name, description, family, architecture}] the packaged catalog declares, in authored order.

    The weights live in an Asset the Model refers to, so `family` and `architecture` are all this file
    states about the model itself; both are optional and read as empty when unset.
    """
    return [
        _row(meta, {"family": _text(spec.get("family")), "architecture": _text(spec.get("architecture"))})
        for meta, spec in _declared(catalog or DATASETS_CATALOG, MODELS_FILE, "Model")
    ]


def _cards(spec):
    """How many devices the Environment requests, from its first request; None when it states none."""
    devices = spec.get("devices") if isinstance(spec.get("devices"), dict) else {}
    requests = devices.get("requests") if isinstance(devices.get("requests"), list) else []
    first = next((r for r in requests if isinstance(r, dict)), {})
    count = first.get("count")
    return (count if isinstance(count, int) and not isinstance(count, bool) else None), _text(first.get("device_class"))


def environments(catalog=None):
    """[{name, description, cards, device_class}] the packaged catalog declares, in authored order.

    An Environment is a request rather than a place, so the card count is the whole of it. A deployment's
    own `ci-*` Environments come from its central catalog, so this listing is deliberately partial.
    """
    out = []
    for meta, spec in _declared(catalog or DATASETS_CATALOG, ENVIRONMENTS_FILE, "Environment"):
        cards, device_class = _cards(spec)
        out.append(_row(meta, {"cards": cards, "device_class": device_class}))
    return out


# What `--datasets`, `--models` and `--environments` each read, so execute() stays one branch.
LISTINGS = {"datasets": datasets, "models": models, "environments": environments}


def _asked(a):
    """(noun, catalog) of the listing the flags ask for, or (None, None) for none of them."""
    for noun in LISTINGS:
        catalog = getattr(a, noun)
        if catalog is not None:
            return noun, catalog
    return None, None


def execute(a):
    noun, catalog = _asked(a)
    if a.json and noun is None:
        raise UsageError(f"--json applies to {', '.join('--' + n for n in LISTINGS)}")
    if noun is not None:
        rows = LISTINGS[noun](catalog)
        if a.json:
            print(json.dumps({noun: rows}, indent=1))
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
    group.add_argument("--models", nargs="?", const=DATASETS_CATALOG, metavar="NAME",
                       help=f"list the Model names a packaged catalog declares (default: {DATASETS_CATALOG})")  # fmt: skip
    group.add_argument("--environments", nargs="?", const=DATASETS_CATALOG, metavar="NAME",
                       help=f"list the Environment names a packaged catalog declares (default: {DATASETS_CATALOG})")  # fmt: skip
    ap.add_argument("--json", action="store_true",
                    help="with a listing flag: every field of each entry, as one JSON object")  # fmt: skip
    return ap


def main(argv=None):
    return run_main(execute, parser(), argv)


if __name__ == "__main__":
    raise SystemExit(main())
