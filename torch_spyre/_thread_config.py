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
    """Make this thread's values of ``names`` every thread's defaults.

    torch keeps an assigned config value per thread (a ``ContextVar``), so other
    threads read the entry's default. A thread that read a dict entry before this
    call keeps the copy it got then. Raises for an unknown name or an alias.
    """
    for name in names:
        entry = config_module._config[name]
        if entry.alias is not None:
            raise ValueError(f"{name} is an alias of {entry.alias}")
        # TODO(pytorch/pytorch#209750): `_ConfigEntry.default` is torch-private.
        entry.default = copy.deepcopy(getattr(config_module, name))
