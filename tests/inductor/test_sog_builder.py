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

"""The optimization-graph builder on real compiles.

Each test compiles the smallest program that shows one thing the builder reads off
the ``GraphLowering``, and looks at the graph ``Builder.build`` made for it. The graph
is captured by wrapping ``Builder.build``, so the compile runs as in production.
"""

import dataclasses

import pytest
import torch
from torch._inductor import config as inductor_config

from torch_spyre._inductor import config as ts_config
from torch_spyre._inductor.scratchpad import allocator as allocator_module
from torch_spyre._inductor.loop_node import all_ops
from torch_spyre._inductor.optimizer.builder import Builder
from torch_spyre._inductor.optimizer.nodes import (
    ComputeNode,
    PointwiseNode,
)
from torch_spyre._inductor.optimizer import hardware as hardware_module
from torch_spyre._inductor.optimizer.read_back_allocation import (
    read_back_allocation,
)
from torch_spyre._inductor.work_division import (
    _core_division,
    deferred_work_division,
)

from utils_inductor import DEVICE

HALF = torch.float16


@dataclasses.dataclass
class Build:
    """What one compile handed the builder, and the lowering as it stood around it."""

    graph: object
    lowering: object
    before: tuple
    after: tuple
    deferred: frozenset
    deferred_after: frozenset

    def node(self, node_class):
        (found,) = [n for n in self.graph.nodes if type(n) is node_class]
        return found


def snapshot(lowering):
    """What a build must leave alone: each op's name, class, layout and ownership."""
    return tuple(
        (
            op.get_name(),
            type(op).__name__,
            str(op.maybe_get_layout()),
            str(getattr(op, "iteration_space_ownership", None)),
        )
        for op in all_ops(lowering.operations)
    )


@pytest.fixture
def builds(monkeypatch):
    recorded = []
    build = Builder.build

    def recording_build(self, lowering, **kwargs):
        before = snapshot(lowering)
        deferred = frozenset(deferred_work_division(lowering))
        graph = build(self, lowering, **kwargs)
        recorded.append(
            Build(
                graph,
                lowering,
                before,
                snapshot(lowering),
                deferred,
                frozenset(deferred_work_division(lowering)),
            )
        )
        return graph

    monkeypatch.setattr(Builder, "build", recording_build)
    # The plan is not read onto the graph, so each test sees what the builder made.
    monkeypatch.setattr(allocator_module, "read_back_allocation", lambda *args: None)
    return recorded


def compile_and_build(builds, fn, *args, **config):
    """Compile ``fn`` on the device and return the build of the compile's last graph."""
    torch._dynamo.reset()
    builds.clear()
    device_args = [a.to(DEVICE) for a in args]
    with inductor_config.patch(fx_graph_cache=False), ts_config.patch(**config):
        torch.compile(fn, fullgraph=True)(*device_args)
    assert builds, "the compile never reached the builder"
    return builds[-1]


def rand(*shape):
    return torch.randn(*shape, dtype=HALF)


def test_a_pointwise_chain_is_inputs_first_then_the_ops_in_program_order(builds):
    build = compile_and_build(
        builds, lambda a, b: (a + b) * a, rand(64, 128), rand(64, 128)
    )
    assert [type(n).__name__ for n in build.graph.nodes] == [
        "InputNode",
        "InputNode",
        "PointwiseNode",
        "PointwiseNode",
    ]
    names = [node.name for node in build.graph.nodes]
    assert names[:2] == list(build.lowering.graph_input_names)


@pytest.mark.parametrize(
    "fn, shapes, reduces",
    [
        (lambda a, b: a @ b, [(64, 128), (128, 256)], True),
        (lambda a: a.sum(0), [(64, 128)], True),
        (lambda a: a.sum(-1), [(64, 128)], True),
        (lambda a, b: a + b, [(64, 128), (64, 128)], False),
    ],
    ids=["matmul", "sum_outer", "sum_stick", "pointwise"],
)
def test_a_reduction_axis_is_the_one_the_solver_calls_a_reduction(
    builds, fn, shapes, reduces
):
    """``op_axes`` and the solver's ``_core_division`` name the same axes."""
    build = compile_and_build(builds, fn, *(rand(*shape) for shape in shapes))
    ops = {op.get_name(): op for op in all_ops(build.lowering.operations)}
    found = False
    for node in build.graph.nodes:
        if not isinstance(node, ComputeNode):
            continue
        marked = {axis.symbol for axis in node.axes if axis.reduction}
        division = _core_division(ops[node.name], {a.symbol: 2 for a in node.axes})
        assert marked == division.reduction_syms
        found = found or bool(marked)
    assert found == reduces


def test_work_division_is_pinned_when_committed_and_open_when_deferred(builds):
    solved = compile_and_build(builds, lambda a, b: a + b, rand(64, 128), rand(64, 128))
    assert solved.deferred
    (node,) = [n for n in solved.graph.nodes if isinstance(n, PointwiseNode)]
    assert node.core_division is None
    committed = compile_and_build(
        builds,
        lambda a, b: a + b,
        rand(64, 128),
        rand(64, 128),
        co_optimizing_lx_planning=False,
        sencores=4,
    )
    assert not committed.deferred
    (node,) = [n for n in committed.graph.nodes if isinstance(n, PointwiseNode)]
    assert node.core_division is not None
    assert 1 <= node.core_division.cores_used <= 4


def test_a_committed_core_division_is_one_of_the_factors_its_domain_allows(builds):
    build = compile_and_build(
        builds,
        lambda a, b: (a + a, a @ b.t()),
        rand(64, 128),
        rand(128, 128),
        co_optimizing_lx_planning=False,
        sencores=4,
    )
    computed = [n for n in build.graph.nodes if isinstance(n, ComputeNode)]
    assert computed
    for node in computed:
        assert node.core_division is not None and node.split_domain
        for axis, factors in node.split_domain.items():
            assert node.core_division.factor(axis) in factors


def test_a_build_leaves_the_lowering_as_it_found_it(builds):
    build = compile_and_build(
        builds, lambda a, b: (a + b.t(), a @ b), rand(128, 128), rand(128, 128)
    )
    assert build.before == build.after
    assert build.deferred == build.deferred_after


def test_an_op_no_node_class_matches_is_opaque_and_reported(
    builds, monkeypatch, lx_plan_reports
):
    monkeypatch.setitem(
        hardware_module.NODE_CLASSES,
        "spyre_v1",
        tuple(c for c in hardware_module.SHARED_NODE_CLASSES if c is not PointwiseNode),
    )
    # Let the plan reach the report: the fixture above stubs the read back.
    monkeypatch.setattr(allocator_module, "read_back_allocation", read_back_allocation)
    build = compile_and_build(builds, lambda a, b: a + b, rand(64, 128), rand(64, 128))
    assert [type(n).__name__ for n in build.graph.nodes][-1] == "OpaqueNode"
    assert "unmatched_op" in {v.rule for v in lx_plan_reports}
    lx_plan_reports.clear()
