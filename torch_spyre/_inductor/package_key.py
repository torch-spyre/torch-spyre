# Copyright 2025-2026 The Torch-Spyre Authors.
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

"""A cache key covering the whole installed ``torch_spyre`` package.

Modelled on ``torch_key()`` in ``torch/_inductor/codecache.py``, which hashes
``torch.__version__`` and the name and contents of every module in the
``torch`` package so that any edit to torch's source invalidates Inductor's
caches. Upstream cannot see an out-of-tree backend's source; its hook is
``CustomGraphPass.uuid()``, and ``_uuid`` in ``passes.py`` folds this key in so
that an edit to a lowering, the codegen, or ``_C`` recompiles too, not just an
edit to a pass (#5149).
"""

import functools
import hashlib
import importlib.abc
import pkgutil
from collections.abc import Iterator
from importlib.metadata import PackageNotFoundError, version as _dist_version
from pathlib import Path
from typing import cast

# Bump if the hashing scheme itself changes, so old keys cannot collide with
# new ones: the tag is the first thing hashed.
_KEY_FORMAT = b"torch_spyre_key_v1"


def _torch_spyre_version() -> str:
    """The package version, or a stand-in when it cannot be determined.

    ``torch_spyre/_version.py`` is written at build time by setuptools_scm, so
    it is absent in a plain source checkout; ``importlib.metadata`` covers an
    installed distribution; ``0.0.0`` covers the rest. A constant stand-in is
    fine because the per-module hashes below are what catch source edits -- the
    version exists for two wheels built from different trees.
    """
    try:
        from torch_spyre import _version

        return _version.__version__
    except (ImportError, AttributeError):
        pass
    try:
        return _dist_version("torch_spyre")
    except PackageNotFoundError:
        return "0.0.0"


def _module_bytes(path: str) -> bytes:
    """Read one module file. A seam for tests: monkeypatch to simulate an edit.

    Raises if the file vanished between the walk and the read: a compile that
    cannot state its key should fail loudly rather than reuse a cache entry of
    unknown vintage.
    """
    return Path(path).read_bytes()


def _module_files(package_paths: list[str], prefix: str) -> Iterator[tuple[str, str]]:
    """Yield ``(module_name, file_path)`` for every module under ``package_paths``.

    Walks with ``pkgutil.iter_modules``, recursing into subpackages without
    importing them (``find_spec`` on the listing's own finder yields the
    subpackage's search locations). Extension modules (``_C*.so``) are listed
    like any other module, with their spec origin pointing at the ``.so``, so
    their bytes are hashed too. Directories without ``__init__.py`` -- ``csrc``,
    test fixtures -- are skipped by ``pkgutil`` and never reach the key.
    """
    stack: list[tuple[list[str], str]] = [(list(package_paths), prefix)]
    while stack:
        paths, prefix_here = stack.pop()
        for info in pkgutil.iter_modules(paths, prefix_here):
            # typeshed types module_finder as a MetaPathFinder (find_spec takes
            # a path argument); at runtime it is the directory's FileFinder, a
            # PathEntryFinder, whose find_spec takes the module name alone.
            finder = cast(importlib.abc.PathEntryFinder, info.module_finder)
            spec = finder.find_spec(info.name)
            if spec is None:  # pragma: no cover - listed but unresolvable
                continue
            if spec.origin is not None:
                yield info.name, spec.origin
            if info.ispkg and spec.submodule_search_locations:
                stack.append((list(spec.submodule_search_locations), info.name + "."))


@functools.cache
def torch_spyre_key() -> str:
    """A digest of the installed ``torch_spyre`` package: its version, its own
    ``__init__``, and the name and contents of every module under it.

    Hashes the installed files (not a git checkout), so wheel and editable
    installs behave the same. Deterministic across processes and
    ``PYTHONHASHSEED`` values: modules are sorted by name and hashed with
    ``sha256``, never the builtin ``hash()``. Memoized per process, so the walk
    and the reads run once, only when a compile first asks for the key.

    Deliberately no exclusions for report-only files: over-invalidating after
    an edit costs one recompile, while a stale hit runs old compiled code
    without saying so -- the trade-off upstream's ``torch_key()`` makes too. If
    an exclusion is ever truly needed, add it as an explicit deny-list entry
    with a comment, so new files stay hashed by default.
    """
    import torch_spyre

    digest = hashlib.sha256()
    digest.update(_KEY_FORMAT)
    digest.update(b"\0")
    digest.update(_torch_spyre_version().encode())
    digest.update(b"\0")

    # The package's own __init__ is not yielded by the walk (which lists the
    # modules *under* the package), so hash it directly.
    digest.update(torch_spyre.__name__.encode())
    digest.update(b"\0")
    init_file = getattr(torch_spyre, "__file__", None)
    if init_file is not None:
        data = _module_bytes(init_file)
        digest.update(str(len(data)).encode())
        digest.update(b"\0")
        digest.update(data)

    # A dict dedups a module reached through two search locations, and sorting
    # by name makes the hash independent of directory order.
    modules = dict(_module_files(torch_spyre.__path__, f"{torch_spyre.__name__}."))
    for name in sorted(modules):
        digest.update(name.encode())
        digest.update(b"\0")
        data = _module_bytes(modules[name])
        digest.update(str(len(data)).encode())
        digest.update(b"\0")
        digest.update(data)

    return digest.hexdigest()
