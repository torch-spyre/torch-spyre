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

import logging
from types import SimpleNamespace

from torch_spyre._inductor.scratchpad.allocator import (
    no_lx_plan_message,
    plan_nothing,
    work_div_hinted_op_names,
)
from torch_spyre._inductor.work_division import _DEFERRED_WORK_DIVISION


def operation(name, work_div=None):
    custom = {"_hint_0": {"work_div": work_div}} if work_div else {}
    origin = SimpleNamespace(meta={"custom": custom})
    return SimpleNamespace(get_name=lambda: name, origins=[origin])


def lowering(*ops, deferred=()):
    graph = SimpleNamespace(operations=list(ops))
    setattr(graph, _DEFERRED_WORK_DIVISION, set(deferred))
    return graph


def test_only_the_ops_with_a_work_div_hint_are_named_in_program_order():
    graph = lowering(
        operation("buf0", {"d0": 2}), operation("buf1"), operation("buf2", {"d1": 4})
    )
    assert work_div_hinted_op_names(graph) == ["buf0", "buf2"]


def test_the_message_names_the_reason_and_every_hinted_op():
    graph = lowering(operation("buf0", {"d0": 2}), operation("buf1"))
    message = no_lx_plan_message("CP-SAT returned INFEASIBLE", graph)
    assert "CP-SAT returned INFEASIBLE" in message
    assert "buf0" in message
    assert "buf1" not in message


def test_the_message_without_hints_names_no_op():
    message = no_lx_plan_message("out of time", lowering(operation("buf0")))
    assert "out of time" in message
    assert "hints" not in message


def test_plan_nothing_warns_with_the_reason_and_the_hinted_ops(caplog):
    graph = lowering(operation("buf0", {"d0": 2}))
    with caplog.at_level(logging.WARNING):
        plan_nothing(graph, "out of time")
    assert [r.levelno for r in caplog.records] == [logging.WARNING]
    message = caplog.records[0].getMessage()
    assert "out of time" in message
    assert "buf0" in message


def test_plan_nothing_with_nothing_deferred_leaves_every_op_alone():
    ops = [operation("buf0", {"d0": 2}), operation("buf1")]
    graph = lowering(*ops)
    plan_nothing(graph, "out of time")
    assert graph.operations == ops
    assert getattr(graph, _DEFERRED_WORK_DIVISION) == set()
