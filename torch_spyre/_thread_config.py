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

"""Config values that torch-spyre sets for every thread of the process."""

import copy
from types import ModuleType


def set_for_all_threads(config_module: ModuleType, names: tuple[str, ...]) -> None:
    """Make this thread's values of ``names`` the defaults of every thread.

    torch keeps a config value set by assignment in a ``ContextVar`` ("User overrides
    are thread-local", ``torch/utils/_config_module.py``), so a thread other than the
    one that set it reads the entry's default. This sets that default too, so threads
    started later read the same value. A thread that assigns its own value still
    keeps it to itself. Names must not be aliases (``cache_size_limit``): pass the
    entry they point to (``recompile_limit``).

    The defaults are internal to torch. An entry without them is left as it is, so
    its value stays per thread as before.
    """
    entries = getattr(config_module, "_config", None)
    if not isinstance(entries, dict):
        return
    for name in names:
        entry = entries.get(name)
        if entry is None or getattr(entry, "alias", None) is not None:
            continue
        if not hasattr(entry, "default"):
            continue
        entry.default = copy.deepcopy(getattr(config_module, name))
