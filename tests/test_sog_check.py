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
"""The check of a decided optimization graph, and the temporary read-back of today's
plan onto it. No device and no compile: graphs are small hand-built chains."""

import dataclasses

import pytest
import sympy
import torch
from sympy import Mod
from torch._inductor.ir import FlexibleLayout

from torch_spyre._C import SpyreTensorLayout
from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivisionAndTiling,
    CoreDivisionBuffer,
)
from torch_spyre._inductor.optimizer.check import (
    ALWAYS,
    Violation,
    check_decisions,
)
from torch_spyre._inductor.optimizer.flags import Optimization
from torch_spyre._inductor.optimizer.graph import (
    InPort,
    OutPort,
    SpyreOptimizationGraph,
)
from torch_spyre._inductor.work_division import Axis, CoreDivision
from torch_spyre._inductor.optimizer.hardware import SPYRE_V1
from torch_spyre._inductor.optimizer.nodes import PointwiseNode
from torch_spyre._inductor.optimizer.read_back_allocation import (
    read_back_allocation,
)
from torch_spyre._inductor.optimizer.steps import Restickify

SPYRE = torch.device("spyre", 0)
HARDWARE = dataclasses.replace(SPYRE_V1, cores=4)
ROWS = Axis(sympy.Symbol("d0"), sympy.Integer(8))
REDUCED = Axis(sympy.Symbol("d1"), sympy.Integer(8), reduction=True)
OTHER_REDUCED = Axis(sympy.Symbol("d2"), sympy.Integer(8), reduction=True)


def tiled_layout(shape, stick_dim_order=None):
    stride = [int(s) for s in FlexibleLayout.contiguous_strides(shape)]
    order = list(range(len(shape))) if stick_dim_order is None else stick_dim_order
    device_layout = SpyreTensorLayout(list(shape), stride, torch.float16, order)
    return FixedTiledLayout(SPYRE, torch.float16, list(shape), stride, device_layout)


def per_core_view(split):
    return PerCoreView(
        ((0, split),), ((0, Mod(sympy.Symbol("core_id"), split)),), split
    )


def chain(count=3, **fields):
    """``count`` pointwise nodes where node i reads node i-1, none placed yet."""
    graph = SpyreOptimizationGraph()
    nodes = []
    for i in range(count):
        ports = (
            InPort(name="in0", operand=0, index=sympy.Symbol("i"), source=f"n{i - 1}"),
        )
        node = PointwiseNode(
            name=f"n{i}",
            layout=tiled_layout([4, 128]),
            axes=(ROWS, REDUCED),
            out=OutPort(),
            inputs=ports if i else (),
            **fields,
        )
        nodes.append(graph.add(node))
        if i:
            graph.connect(nodes[i - 1].out, ports[0])
    return graph, nodes


def rules(violations):
    return sorted(v.rule for v in violations)


def test_a_graph_that_decides_nothing_reports_nothing():
    graph, _ = chain()
    assert check_decisions(graph, HARDWARE) == []


def test_a_plan_that_keeps_every_rule_reports_nothing():
    graph, (a, b, c) = chain()
    for node in (a, b, c):
        node.core_division = CoreDivision(((ROWS, 2),))
        node.split_domain = {ROWS: (1, 2, 4), REDUCED: (1,)}
    assert check_decisions(graph, HARDWARE) == []


def test_always_names_one_function_per_always_on_rule():
    assert [f.__name__.lstrip("_") for f in ALWAYS] == [
        "split_in_domain",
        "core_budget",
        "restickify_where_stick_differs",
    ]


def test_split_in_domain_rejects_a_factor_outside_the_axis_domain():
    graph, (a, _, _) = chain()
    a.split_domain = {ROWS: (1, 2, 4)}
    a.core_division = CoreDivision(((ROWS, 4),))
    assert check_decisions(graph, HARDWARE) == []
    a.core_division = CoreDivision(((ROWS, 3),))
    (violation,) = check_decisions(graph, HARDWARE)
    assert (violation.rule, violation.subject) == ("split_in_domain", "n0")


def test_split_in_domain_rejects_an_unsplit_axis_whose_domain_has_a_floor():
    graph, (a, _, _) = chain()
    a.split_domain = {ROWS: (2, 4)}
    a.core_division = CoreDivision()
    assert rules(check_decisions(graph, HARDWARE)) == ["split_in_domain"]


def test_split_in_domain_judges_a_restickify_step_too():
    graph, (a, b, _) = chain()
    step = Restickify(
        name="r",
        pinned=True,
        axes=(ROWS,),
        core_division=CoreDivision(((ROWS, 3),)),
        split_domain={ROWS: (1, 2)},
    )
    graph.add_pinned_step(step)
    b.in_ports()[0].edge.steps.append(step)
    assert [(v.rule, v.subject) for v in check_decisions(graph, HARDWARE)] == [
        ("split_in_domain", "r")
    ]


def test_core_budget_rejects_more_cores_than_the_card_has():
    graph, (a, _, _) = chain()
    a.core_division = CoreDivision(((ROWS, 4),))
    assert check_decisions(graph, HARDWARE) == []
    a.core_division = CoreDivision(((ROWS, 4), (REDUCED, 2)))
    assert [(v.rule, v.subject) for v in check_decisions(graph, HARDWARE)] == [
        ("core_budget", "n0")
    ]


def restickified():
    graph, (a, b, _) = chain()
    step = Restickify(
        name="r",
        pinned=True,
        read_stick_axis=REDUCED,
        write_stick_axis=ROWS,
    )
    graph.add_pinned_step(step)
    b.in_ports()[0].edge.steps.append(step)
    return graph, a, b, step


def test_restickify_where_stick_differs_accepts_a_changed_stick():
    graph, *_ = restickified()
    assert check_decisions(graph, HARDWARE) == []


def test_restickify_where_stick_differs_rejects_the_same_stick():
    graph, a, b, step = restickified()
    step.read_stick_axis = ROWS
    assert [(v.rule, v.subject) for v in check_decisions(graph, HARDWARE)] == [
        ("restickify_where_stick_differs", "r")
    ]


def test_restickify_where_stick_differs_leaves_an_unknown_stick_alone():
    graph, a, b, step = restickified()
    step.write_stick_axis = None
    assert check_decisions(graph, HARDWARE) == []


def test_one_reduction_split_allows_a_single_reduction_axis_split():
    graph, (a, _, _) = chain()
    a.core_division = CoreDivision(((REDUCED, 2),))
    assert check_decisions(graph, HARDWARE) == []
    a.core_division = CoreDivision(((REDUCED, 2), (OTHER_REDUCED, 2)))
    assert [(v.rule, v.subject) for v in check_decisions(graph, HARDWARE)] == [
        ("ONE_REDUCTION_SPLIT", "n0")
    ]
    off = dataclasses.replace(HARDWARE, rules=None)
    assert check_decisions(graph, off) == []


@pytest.mark.parametrize(
    ("axis", "use"),
    [
        (
            Optimization.CORE_SPLIT,
            lambda g, a, b: setattr(a, "core_division", CoreDivision(((ROWS, 2),))),
        ),
    ],
    ids=lambda value: getattr(value, "name", ""),
)
def test_a_card_without_an_optimization_rejects_a_plan_that_uses_it(axis, use):
    graph, (a, b, _) = chain()
    use(graph, a, b)
    off = dataclasses.replace(HARDWARE, optimizations=~axis)
    violations = check_decisions(graph, off)
    assert axis.name in {v.rule.removeprefix("optimization:") for v in violations}
    assert not any(
        v.rule.startswith("optimization:") for v in check_decisions(graph, HARDWARE)
    )


def test_a_violation_names_its_rule_subject_and_detail():
    violation = Violation("rule", "n0", "why")
    assert (violation.rule, violation.subject, violation.detail) == (
        "rule",
        "n0",
        "why",
    )


def test_read_back_gives_a_node_the_chosen_division():
    graph, (a, _, _) = chain()
    division = CoreDivisionAndTiling(
        {ROWS.symbol: 2, REDUCED.symbol: 2}, frozenset({REDUCED.symbol})
    )
    buffer = CoreDivisionBuffer(
        "n0",
        1000,
        [0, 1],
        address=128,
        lx_view=per_core_view(2),
        core_divisions=[CoreDivisionAndTiling(), division],
        chosen_division=1,
    )
    read_back_allocation(graph, [buffer])
    assert a.core_division == CoreDivision(((ROWS, 2), (REDUCED, 2)))
