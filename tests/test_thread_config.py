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

"""The config values torch-spyre sets when it loads reach every thread, not only
the one that loaded it."""

import threading

import torch
import torch._dynamo.config as dynamo_config
import torch._inductor.config as inductor_config

import torch_spyre  # noqa: F401  (sets the values)
from torch_spyre._thread_config import set_for_all_threads


def _on_a_new_thread(fn):
    out = {}
    t = threading.Thread(target=lambda: out.update(value=fn()))
    t.start()
    t.join()
    return out["value"]


def _values():
    return (
        dynamo_config.cache_size_limit,
        dynamo_config.accumulated_cache_size_limit,
        dict(inductor_config.unsafe_marked_cacheable_functions),
    )


def test_a_new_thread_reads_the_values_torch_spyre_sets():
    assert dynamo_config.cache_size_limit == 1024
    assert dynamo_config.accumulated_cache_size_limit == 1024
    assert _on_a_new_thread(_values) == _values()


def test_a_new_thread_has_the_same_inductor_config_hash():
    # The FX graph cache key includes this hash, so a compile on a worker thread
    # finds the entries the main thread wrote.
    assert _on_a_new_thread(inductor_config.get_hash) == inductor_config.get_hash()


def test_a_threads_own_assignment_stays_on_that_thread():
    def assign():
        dynamo_config.recompile_limit = 7
        return dynamo_config.recompile_limit

    assert _on_a_new_thread(assign) == 7
    assert dynamo_config.recompile_limit == 1024
    assert _on_a_new_thread(lambda: dynamo_config.recompile_limit) == 1024


def test_a_dict_default_is_a_copy():
    entry = inductor_config._config["unsafe_marked_cacheable_functions"]
    before = entry.default
    try:
        with inductor_config.patch(unsafe_marked_cacheable_functions={"a": "1"}):
            set_for_all_threads(inductor_config, ("unsafe_marked_cacheable_functions",))
            inductor_config.unsafe_marked_cacheable_functions["b"] = "2"
            assert _on_a_new_thread(
                lambda: dict(inductor_config.unsafe_marked_cacheable_functions)
            ) == {"a": "1"}
    finally:
        entry.default = before


def test_an_alias_or_a_missing_entry_is_left_alone():
    entry = dynamo_config._config["cache_size_limit"]
    before = entry.default
    set_for_all_threads(dynamo_config, ("cache_size_limit", "no_such_entry"))
    assert entry.alias is not None
    assert entry.default is before
    assert "no_such_entry" not in dynamo_config._config


def test_a_module_without_config_entries_is_left_alone():
    set_for_all_threads(torch, ("float16",))
    assert torch.float16 is not None
