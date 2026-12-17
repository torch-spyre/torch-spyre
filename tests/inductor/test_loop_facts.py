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

"""Tests for the read-only loop-fact accessors in ``loop_facts``."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import sympy
import torch
from torch._inductor.ir import ExternKernel

from torch_spyre._inductor.cost_model_pass import _loop_group_id as cost_gid
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.loop_facts import (
    LoopVariablePairingError,
    access_advance,
    access_transfers,
    counted_loop_path,
    enclosing_loops,
    loop_depth,
    loop_variables,
    repeating_levels,
    shared_loop_depth,
)
from torch_spyre._inductor.loop_node import LoopMember
from torch_spyre._inductor.propagate_hints import DimHint


def _info(gid, counts, tiled=None, tiled_red=None):
    n = len(counts) if hasattr(counts, "__len__") else 0
    return LoopMember(
        loop_group_id=gid,
        loop_count=counts,
        loop_tiled_dims=tiled if tiled is not None else [[] for _ in range(n)],
        loop_tiled_reduction_dims=(
            tiled_red if tiled_red is not None else [[] for _ in range(n)]
        ),
    )


def _op(info=None):
    return SimpleNamespace(loop_member=info) if info is not None else SimpleNamespace()


def _extern(info, device="spyre"):
    op = MagicMock(spec=ExternKernel)
    op.is_no_op.return_value = False
    op.get_device.return_value = torch.device(device)
    op.loop_member = info
    return op


def test_flat_op():
    op = _op(_info((0,), [4], [[1]], [[]]))
    (lvl,) = enclosing_loops(op)
    assert lvl.trip_count == 4
    assert lvl.group_path == (0,)
    assert lvl.tiled_dims == (1,)
    assert lvl.tiled_reduction_dims == ()
    assert lvl.induction is None
    assert loop_depth(op) == 1


def test_nested_op():
    op = _op(_info((0, 1), [2, 8], [[0], [1]], [[], [0]]))
    outer, inner = enclosing_loops(op)
    assert (outer.group_path, outer.trip_count) == ((0,), 2)
    assert (inner.group_path, inner.trip_count) == ((0, 1), 8)
    assert inner.tiled_reduction_dims == (0,)
    assert loop_depth(op) == 2


def test_no_loop():
    assert enclosing_loops(_op()) == ()
    assert loop_depth(_op()) == 0
    assert counted_loop_path(_op()) == ()


def test_malformed_group_id():
    op = _op(_info(3, [4]))
    assert enclosing_loops(op) == ()
    assert counted_loop_path(op) == ()


def test_extern_excluded_by_default():
    op = _extern(_info((0,), [4]))
    assert counted_loop_path(op) == ()
    assert counted_loop_path(op, include_extern=True) == (0,)


def test_an_extern_on_another_device_sits_in_its_loop():
    """A CPU extern kernel is no different from any op: ``runs_once_outside_loops``
    is Spyre's rule, so ``counted_loop_path`` reports its loop."""
    op = _extern(_info((0,), [4]), device="cpu")
    assert counted_loop_path(op) == (0,)
    assert len(enclosing_loops(op)) == 1


def test_a_spyre_extern_no_op_sits_in_its_loop():
    op = _extern(_info((0,), [4]))
    op.is_no_op.return_value = True
    assert counted_loop_path(op) == (0,)


def test_shared_loop_depth_of_a_graph_input_is_zero():
    """A source with no ``loop_member`` (a graph input) shares no loop."""
    assert shared_loop_depth(_op(), _op(_info((0,), [4]))) == 0
    assert shared_loop_depth(_op(_info((0,), [4])), _op()) == 0


def test_loop_variables_are_the_hints_with_a_range_outermost_first():
    """An ordinary iteration-symbol hint (no ``loop_var_range``) is not a loop
    variable; the loop variables keep their order."""
    u0, u1, d0 = sympy.symbols("u0 u1 d0", integer=True)

    def hint(var, trips):
        return DimHint(
            dim_names=[],
            split_count=1,
            loop_var=var,
            is_reduction=False,
            loop_var_range=trips,
        )

    op = SimpleNamespace(dim_hints=[hint(u0, 4), hint(d0, None), hint(u1, 8)])
    assert loop_variables(op) == (u0, u1)
    assert loop_variables(SimpleNamespace()) == ()


def test_default_tiled_reduction_dims_is_still_a_loop():
    # Like test_restickify_cost_model: loop_tiled_reduction_dims left empty.
    op = _op(LoopMember((0,), [32], [[]]))
    (lvl,) = enclosing_loops(op)
    assert lvl.trip_count == 32
    assert lvl.tiled_dims == () and lvl.tiled_reduction_dims == ()
    assert len(enclosing_loops(op)) == len(counted_loop_path(op)) == 1


def test_short_loop_count_is_malformed():
    assert enclosing_loops(_op(_info((0, 1), [4], [[0]], [[]]))) == ()


def test_agrees_with_existing_readers():
    ops = [
        _op(),
        _op(_info((0,), [4], [[1]], [[]])),
        _op(_info((0, 1), [2, 8], [[0], [1]], [[], [0]])),
        _op(_info((3, 0, 2), [2, 3, 4], [[0], [], [1]], [[], [], []])),
        _op(LoopMember((0,), [32], [[]])),
    ]
    for op in ops:
        path = counted_loop_path(op)
        levels = enclosing_loops(op)
        assert len(levels) == len(path)
        gid = cost_gid(op) or ()
        assert [lvl.group_path for lvl in levels] == [
            gid[: i + 1] for i in range(len(gid))
        ]
        if levels:
            info = op.loop_member
            assert [lvl.trip_count for lvl in levels] == list(info.loop_count)
            assert [lvl.tiled_dims for lvl in levels] == [
                tuple(d) for d in info.loop_tiled_dims
            ] + [()] * (len(levels) - len(info.loop_tiled_dims))


class TestBroadcastBatchVars:
    """``pass_utils.broadcast_batch_vars`` reads the tiled dims through the
    accessors.

    It is kept on purpose, and so is this test. ``find_matmul_generated_var``
    calls it when given ``op`` (``propagate_layouts`` and ``read_copy_elision``
    both pass it) as a second line of defence for when
    ``coarse_tile._check_matmul_broadcast_batch_tiling``, which rejects its input
    first, is loosened or bypassed. No compiled test reaches it (265 matmul,
    attention and loop tests never called it), so it is pinned here on stand-in
    deps: a ``SimpleNamespace`` index cannot tell a real ``MemoryDep`` from a stub.
    """

    @staticmethod
    def _op(loop_member):
        return SimpleNamespace(
            loop_member=loop_member,
            data=SimpleNamespace(ranges=[sympy.Integer(8), sympy.Integer(16)]),
        )

    @staticmethod
    def _info(tiled):
        return LoopMember(
            loop_group_id=(0,),
            loop_count=[2],
            loop_tiled_dims=[tiled],
            loop_tiled_reduction_dims=[[]],
        )

    @staticmethod
    def _deps(x_vars):
        d0, d1 = sympy.symbols("d0 d1")
        out = SimpleNamespace(var_names=[d0, d1], index=d0 * 16 + d1)
        x = SimpleNamespace(index=sum(x_vars, sympy.Integer(0)))
        return x, out, d0, d1

    def test_a_tiled_dim_x_is_broadcast_over_is_returned(self):
        from torch_spyre._inductor.pass_utils import broadcast_batch_vars

        d0, d1 = sympy.symbols("d0 d1")
        x, out, _, _ = self._deps([d1])  # x has no d0: broadcast over dim 0
        assert broadcast_batch_vars(self._op(self._info([0])), x, out) == {d0}

    def test_a_tiled_dim_x_also_carries_is_not_returned(self):
        from torch_spyre._inductor.pass_utils import broadcast_batch_vars

        d0, d1 = sympy.symbols("d0 d1")
        x, out, _, _ = self._deps([d0, d1])
        assert broadcast_batch_vars(self._op(self._info([0])), x, out) == set()

    def test_an_untiled_op_returns_nothing(self):
        from torch_spyre._inductor.pass_utils import broadcast_batch_vars

        x, out, _, _ = self._deps([sympy.Symbol("d1")])
        assert broadcast_batch_vars(self._op(self._info([])), x, out) == set()
        assert broadcast_batch_vars(self._op(None), x, out) == set()


# ------------------------------------------------------------ access_transfers

_u0, _u1, _d0, _d1, _s70 = sympy.symbols("u0 u1 d0 d1 s70", integer=True)


def _hint(var, trip):
    return SimpleNamespace(loop_var=var, loop_var_range=trip)


def _looped_op(counts, hints, tiled=None):
    op = _op(_info(tuple(range(len(counts))), counts, tiled))
    op.dim_hints = hints
    return op


def _dep(index):
    return SimpleNamespace(index=index)


def test_an_access_of_an_op_in_no_loop_is_transferred_once():
    assert access_transfers(_op(), _dep(_d0)) == 1


def test_an_access_that_advances_with_the_loop_is_transferred_once():
    op = _looped_op([4], [_hint(_u0, 4)])
    assert access_transfers(op, _dep(_d0 + 64 * _u0)) == 1


def test_a_per_tile_buffer_is_transferred_every_trip_though_it_carries_a_tiled_dim():
    """The loop tiles dim 1, but the op's ranges are one tile: its own symbol
    spans that tile, and only the loop variable moves the address. A body
    temporary without ``u0`` is the same addresses every trip."""
    op = _looped_op([4], [_hint(_u0, 4)], tiled=[[1]])
    assert access_transfers(op, _dep(4096 * _d0 + 64 * _d1)) == 4


def test_nested_levels_multiply_only_where_the_access_does_not_advance():
    op = _looped_op([2, 4], [_hint(_u0, 2), _hint(_u1, 4)])
    assert access_transfers(op, _dep(_d0 + 64 * _u0)) == 4
    assert access_transfers(op, _dep(_d0 + 64 * _u1)) == 2
    assert access_transfers(op, _dep(_d0 + 64 * _u0 + 8 * _u1)) == 1
    assert access_transfers(op, _dep(_d0)) == 8


def test_a_symbolic_trip_count_pairs_its_variable_and_stays_exact():
    op = _looped_op([_s70], [_hint(_u0, _s70)])
    assert access_transfers(op, _dep(_d0 + 32 * _u0)) == 1
    assert access_transfers(op, _dep(_d0)) == _s70


def test_the_advance_of_an_access_is_one_step_per_level():
    op = _looped_op([2, 4], [_hint(_u0, 2), _hint(_u1, 4)])
    assert access_advance(op, _dep(_d0 + 64 * _u0)) == (64, 0)
    assert access_advance(_op(), _dep(_d0)) == ()


def test_a_non_affine_use_of_the_loop_variable_is_refused():
    from torch.utils._sympy.functions import FloorDiv

    op = _looped_op([8], [_hint(_u0, 8)])
    with pytest.raises(Unsupported, match="non-affinely"):
        access_transfers(op, _dep(4096 * FloorDiv(_u0, 2)))


def test_loop_variables_that_cannot_be_paired_raise_the_pairing_error():
    op = _looped_op([4, 4], [_hint(_u0, 4)])
    with pytest.raises(LoopVariablePairingError, match="2 loop level"):
        access_transfers(op, _dep(8 * _u0 + _d0))


def test_the_repeating_levels_are_those_at_which_the_access_does_not_advance():
    op = _looped_op([2, 4], [_hint(_u0, 2), _hint(_u1, 4)])
    outer, inner = enclosing_loops(op)
    advances = access_advance(op, _dep(8 * _u1 + _d0))
    assert repeating_levels(op, advances) == (outer,)
    assert repeating_levels(op, access_advance(op, _dep(_d0))) == (outer, inner)
