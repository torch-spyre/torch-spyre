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

"""The division menus the builder reads for the solve, and their conversion to the
solver's lists. No device and no compile: ops are hand-built stand-ins."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import sympy
from torch._inductor.dependencies import MemoryDep
from torch._inductor.ir import ComputedBuffer

from torch_spyre._inductor import config, work_division
from torch_spyre._inductor.read_copy_elision import ReadCopyElisionRecord
from torch_spyre._inductor.scratchpad.plan_solver import CoreDivisionAndTiling
from torch_spyre._inductor.optimizer import division_menus
from torch_spyre._inductor.optimizer.division_inputs import (
    core_division,
    division_map,
    menus_by_name,
    pending_pin_menus,
)
from torch_spyre._inductor.optimizer.division_menus import (
    DivisionMenus,
    DivisionPins,
    division_option,
)
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.solve_facts import DivisionMenu
from torch_spyre._inductor.optimizer.steps import Restickify

ROW, COLUMN = sympy.Symbol("d0"), sympy.Symbol("d1")


def _menus() -> DivisionMenus:
    return DivisionMenus(tilings_from_menu=False)


def _stand_in_op(name: str = "buf0") -> SimpleNamespace:
    return SimpleNamespace(name=name, get_name=lambda: name)


def _computed_stand_in(name: str = "buf0") -> MagicMock:
    op = MagicMock(spec=ComputedBuffer)
    op.name = name
    op.get_name.return_value = name
    return op


def _reason(op, *, offset=(), groups=None, allow=False, **guards: bool):
    answers: dict[str, object] = {
        "is_cpu_host_buffer": False,
        "_is_windowed_pool": False,
        "_is_indirect_access_op": False,
        "_reads_offset_slice": False,
        "is_restickify_op": False,
        "has_resolved_work_div_hint": False,
        **guards,
    }
    answers["ops_in_offset_mutation_component"] = set(offset)
    answers["_fused_layout_group_ops"] = groups or {}
    with ExitStack() as stack:
        for name, answer in answers.items():
            stack.enter_context(patch.object(division_menus, name, return_value=answer))
        return DivisionPins(MagicMock(), allow_deferred_read_candidates=allow).reason(
            op
        )


def test_the_pin_ladder_names_the_first_guard_that_applies():
    op = _computed_stand_in()
    op._read_copy_elision_record = MagicMock()
    ladder = [
        ("cpu/host buffer", {"is_cpu_host_buffer": True}),
        ("offset mutation forward closure", {"offset": ["buf0"]}),
        ("windowed pool", {"_is_windowed_pool": True}),
        (
            "keep_by_index layout group",
            {"groups": {"buf0": "keep_by_index layout group"}},
        ),
        ("indirect access entry split", {"_is_indirect_access_op": True}),
        ("offset slice read", {"_reads_offset_slice": True}),
        ("deferred direct graph-input read", {"is_restickify_op": True}),
        ("user work_div hint", {"has_resolved_work_div_hint": True}),
    ]
    for position, (expected, _) in enumerate(ladder):
        applying = {}
        for _, guard in ladder[position:]:
            applying.update(guard)
        assert _reason(op, **applying) == expected
    assert _reason(op) is None


def test_a_deferred_read_restickify_is_pinned_unless_the_solve_may_price_it():
    op = _computed_stand_in()
    op._read_copy_elision_record = MagicMock(spec=ReadCopyElisionRecord)
    assert _reason(op, is_restickify_op=True) == "deferred direct graph-input read"
    with config.patch(read_copy_elision=True):
        assert _reason(op, is_restickify_op=True, allow=True) is None
    with config.patch(read_copy_elision=False):
        assert (
            _reason(op, is_restickify_op=True, allow=True)
            == "deferred direct graph-input read"
        )


def test_the_pinned_division_of_a_deferred_op_is_read_without_committing_it():
    op = _stand_in_op()
    graph = SimpleNamespace()
    setattr(graph, work_division._DEFERRED_WORK_DIVISION, {op.name})
    committed = []

    def commit(divided):
        committed.append(divided)
        divided.iteration_space_ownership = SimpleNamespace(work_slices={ROW: 4})

    rw = MagicMock(writes=[MemoryDep(op.name, ROW, (ROW,), (8,))], reads=[])
    menus = _menus()
    with (
        patch.object(work_division, "_commit_default_division", commit),
        patch.object(work_division, "op_read_writes", return_value=rw),
    ):
        first = menus._upstream_core_division(graph, op)
        again = menus._upstream_core_division(graph, op)

    assert first == CoreDivisionAndTiling(splits={ROW: 4})
    assert again == first
    assert len(committed) == 1 and committed[0] is not op
    assert getattr(op, "iteration_space_ownership", None) is None
    assert work_division.deferred_work_division(graph) == {op.name}


def test_an_op_that_was_not_deferred_is_read_as_it_stands():
    op = _stand_in_op()
    op.iteration_space_ownership = SimpleNamespace(work_slices={ROW: 2})
    rw = MagicMock(writes=[MemoryDep(op.name, ROW, (ROW,), (8,))], reads=[])
    with patch.object(work_division, "op_read_writes", return_value=rw):
        division = _menus()._upstream_core_division(SimpleNamespace(), op)
    assert division == CoreDivisionAndTiling(splits={ROW: 2})


def _pending_restickify_menu(menu, pin, *, legal=True):
    """The menu built for one restickify the solve may later pin: its enumerated
    ``menu``, with ``pin`` as its committed division."""
    op = _computed_stand_in("restickify0")
    op._read_copy_elision_record = MagicMock(spec=ReadCopyElisionRecord)
    graph = SimpleNamespace(operations=[op])
    menus = _menus()
    answers = {
        "is_restickify_op": True,
        "ops_in_offset_mutation_component": set(),
        "_fused_layout_group_ops": {},
        "_fp8_matmul_consumer_seeds": {},
        "_fixed_core_division": pin,
        "_split_option_is_legal": legal,
        "hard_domain_violation": "illegal",
        "is_cpu_host_buffer": False,
        "_is_windowed_pool": False,
        "_is_indirect_access_op": False,
        "_reads_offset_slice": False,
        "has_resolved_work_div_hint": False,
    }
    with ExitStack() as stack:
        for name, answer in answers.items():
            stack.enter_context(patch.object(division_menus, name, return_value=answer))
        stack.enter_context(
            patch.object(menus, "_enumerate_core_divisions", return_value=(menu, True))
        )
        with config.patch(read_copy_elision=True, ignore_work_division_hints=False):
            return menus.build(
                graph, program=MagicMock(), allow_deferred_read_candidates=True
            )[op.name]


def test_a_pending_restickify_menu_ends_with_its_pin():
    menu = [
        CoreDivisionAndTiling(splits={ROW: 4}),
        CoreDivisionAndTiling(splits={ROW: 2, COLUMN: 2}),
    ]
    pin = CoreDivisionAndTiling(splits={COLUMN: 8})
    built = _pending_restickify_menu(menu, pin)
    assert built.options == tuple(division_option(d) for d in [*menu, pin])
    assert built.pin_index == 2
    assert built.pin_reason is None and built.is_complete
    assert built.pin_violation is None
    assert built.candidates == built.options[:2]


def test_a_restickify_whose_menu_is_its_pin_has_nothing_pending():
    pin = CoreDivisionAndTiling(splits={COLUMN: 8})
    built = _pending_restickify_menu([CoreDivisionAndTiling(splits={COLUMN: 8})], pin)
    assert built.pin_index is None
    assert built.options == (division_option(pin),)


def test_an_illegal_pin_keeps_the_message_it_would_raise():
    menu = [CoreDivisionAndTiling(splits={ROW: 4})]
    built = _pending_restickify_menu(
        menu, CoreDivisionAndTiling(splits={COLUMN: 8}), legal=False
    )
    assert built.pin_violation == "illegal"


def test_the_solver_divisions_are_the_menu_without_its_pin():
    pending = DivisionMenu(
        options=tuple(
            division_option(CoreDivisionAndTiling(splits=s))
            for s in ({ROW: 4}, {COLUMN: 2, ROW: 2}, {COLUMN: 8})
        ),
        pin_index=2,
        is_complete=True,
    )
    pinned = DivisionMenu(
        options=(division_option(CoreDivisionAndTiling(splits={ROW: 2})),),
        pin_reason="windowed pool",
    )
    graph = SpyreOptimizationGraph()
    for name, menu in (("restickify0", pending), ("buf1", pinned)):
        graph.add_pinned_step(
            Restickify(name=name, pinned=True, position=0, division_menu=menu)
        )
    graph.add_pinned_step(Restickify(name="bare", pinned=True, position=0))

    mapped = division_map(menus_by_name(graph))
    divisions, enumerated = mapped.divisions, mapped.enumerated

    assert list(divisions) == ["restickify0", "buf1"]
    assert divisions["restickify0"] == [
        CoreDivisionAndTiling(splits={ROW: 4}),
        CoreDivisionAndTiling(splits={COLUMN: 2, ROW: 2}),
    ]
    assert list(divisions["restickify0"][1].splits) == [COLUMN, ROW]
    assert enumerated == {"restickify0"}
    assert list(pending_pin_menus(graph)) == ["restickify0"]
    assert core_division(pending.options[2]) == CoreDivisionAndTiling(
        splits={COLUMN: 8}
    )


def test_pin_all_leaves_every_op_the_division_work_division_committed():
    """With every division pinned, the menu of an op that could be enumerated is
    its committed division alone, and nothing is enumerated."""
    op = _computed_stand_in("buf0")
    graph = SimpleNamespace(operations=[op])
    menus = DivisionMenus(tilings_from_menu=False, pin_all=True)
    committed = CoreDivisionAndTiling(splits={ROW: 4})
    answers = {
        "is_restickify_op": False,
        "ops_in_offset_mutation_component": set(),
        "_fused_layout_group_ops": {},
        "_fp8_matmul_consumer_seeds": {},
        "is_cpu_host_buffer": False,
        "_is_windowed_pool": False,
        "_is_indirect_access_op": False,
        "_reads_offset_slice": False,
        "has_resolved_work_div_hint": False,
        "_legal_fixed_division": [committed],
    }
    with ExitStack() as stack:
        for name, answer in answers.items():
            stack.enter_context(patch.object(division_menus, name, return_value=answer))
        stack.enter_context(
            patch.object(menus, "_upstream_core_division", return_value=committed)
        )
        stack.enter_context(patch.object(menus, "_committed_op", return_value=op))
        enumerate_divisions = stack.enter_context(
            patch.object(menus, "_enumerate_core_divisions")
        )
        built = menus.build(graph, program=MagicMock())[op.name]
    enumerate_divisions.assert_not_called()
    assert built.options == (division_option(committed),)
    assert built.pin_reason == "divisions pinned"
