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

"""Where the copy-back of a slice mutation lands, relative to a loop (stage 8.3/8.5).

An op inserted at ``index(anchor) + k`` of a flat list lands before whatever follows the
anchor, in the list that holds THAT op. When the anchor is the last op of a loop body the
follower is outside the loop, so the op lands outside it: the bug #6101 fixed in
``reorder_nonstick_dims_mutation`` (a scatter's copy-back ran once, after the loop,
while carrying the loop's ``loop_group_id``). ``OpsView`` no longer edits at all (its
mutators raise), so a pass names the anchor with ``insert_after`` / ``move_after``.

* ``insert_restickify._bracket_mutation`` (the copy-back after a graph-input slice
  mutation) places both copies next to the mutation, in the list that holds it. No
  compiled graph reaches it with a loop member today (a ``for_each_tile`` body cannot
  mutate a graph input: Dynamo refuses input mutation in a higher-order op, and a carry
  initialised from a graph input is copied to an internal buffer, which takes a branch
  that inserts nothing), so its placement is pinned here on a real tree.
* The allocator's clone placement (``GraphEditor._place_clone``) is pinned in
  ``test_graph_editor_placement.py``.
* ``lx_context_switching``'s restore is not changed. Its target is an extern kernel,
  and a body whose extern kernel reads a value the loop writes is refused at node
  build. One that reads only a loop-invariant value is moved before the loop by node
  build (#6704), so the bracket never sees an extern kernel in a body (#6217);
  ``test_loop_invariant_extern_kernel_in_a_for_each_tile_body`` in
  ``test_lx_extern_kernel_clobber.py`` pins that on device.
"""

from types import SimpleNamespace
from unittest import mock

import sympy
import torch

from torch_spyre.constants import DEVICE_NAME
from torch_spyre._inductor import insert_restickify
from torch_spyre._inductor.insert_restickify import _bracket_mutation
from torch_spyre._inductor.loop_node import LoopNode, OpsView


class _Op:
    def __init__(self, name):
        self.name = name

    def get_name(self):
        return self.name

    def __repr__(self):
        return self.name

    def __eq__(self, other):
        return self is other

    def __hash__(self):
        return id(self)


def _tree(body_names=("first", "second", "last")):
    body = [_Op(n) for n in body_names]
    node = LoopNode("loop", body, induction=sympy.Symbol("u0"), trip_count=4)
    before, after = _Op("before_loop"), _Op("after_loop")
    graph = SimpleNamespace(operations=[before, node, after])
    return graph, node, body, before, after


def _where(graph, node, op):
    if op in node.body:
        return "inside the loop"
    if op in graph.operations:
        return "top level"
    return "nowhere"


class TestBracketMutation:
    """``insert_restickify._bracket_mutation``: buf_tmp before the mutation op, the
    copy-back after it, each in the list that holds the mutation."""

    def _run(self, graph, mutation):
        tmp, copyback = _Op("buf_tmp"), _Op("buf_copyback")
        # _create_restickify_node appends both at the end of the operations
        graph.operations.extend([tmp, copyback])
        _bracket_mutation(OpsView(graph.operations), mutation, tmp, copyback)
        return tmp, copyback

    def test_a_mutation_that_is_the_last_op_of_a_loop_body_keeps_both_inside(self):
        graph, node, body, *_ = _tree()
        tmp, copyback = self._run(graph, body[-1])
        assert _where(graph, node, tmp) == "inside the loop"
        assert _where(graph, node, copyback) == "inside the loop"
        assert node.body[-3:] == [tmp, body[-1], copyback]

    def test_a_mutation_in_the_middle_of_a_body_keeps_both_inside_and_in_order(self):
        graph, node, body, *_ = _tree()
        tmp, copyback = self._run(graph, body[1])
        assert [o.get_name() for o in node.body] == [
            "first",
            "buf_tmp",
            "second",
            "buf_copyback",
            "last",
        ]

    def test_a_mutation_outside_any_loop_is_bracketed_at_the_top_level(self):
        graph, node, body, before, after = _tree()
        tmp, copyback = self._run(graph, after)
        assert graph.operations == [before, node, tmp, after, copyback]

    def test_a_flat_list_is_bracketed_too(self):
        mutation = _Op("mutation")
        operations = [_Op("a"), mutation, _Op("b")]
        tmp, copyback = _Op("buf_tmp"), _Op("buf_copyback")
        operations.extend([tmp, copyback])
        _bracket_mutation(operations, mutation, tmp, copyback)
        assert [o.get_name() for o in operations] == [
            "a",
            "buf_tmp",
            "mutation",
            "buf_copyback",
            "b",
        ]


class TestTheProductionPath:
    """``insert_post_mutation_restickify`` on a compiled graph: a slice write at a
    half-stick offset into a graph input, outside any loop (the only path that reaches
    it today). It must go through ``_bracket_mutation`` and give the right values."""

    def test_a_half_stick_slice_write_into_a_graph_input_is_bracketed_and_right(self):
        rows, cols, width, start = 128, 128, 64, 32

        def write(x, y):
            x[:, start : start + width] = y
            return x

        torch.manual_seed(0)
        x = torch.zeros(rows, cols, dtype=torch.float16)
        y = torch.randn(rows, width, dtype=torch.float16)
        expected = x.clone()
        expected[:, start : start + width] = y

        torch._dynamo.reset()
        device_x = x.to(DEVICE_NAME).clone()
        with (
            mock.patch.object(
                insert_restickify,
                "_bracket_mutation",
                wraps=insert_restickify._bracket_mutation,
            ) as bracket,
            # a compile served from the FX graph cache never runs the pass
            torch._inductor.config.patch(force_disable_caches=True),
        ):
            torch.compile(write, backend="inductor", fullgraph=True)(
                device_x, y.to(DEVICE_NAME)
            )

        assert bracket.call_count == 1, "the graph did not take the graph-input branch"
        torch.testing.assert_close(
            device_x.cpu().float(), expected.float(), atol=2e-3, rtol=0
        )
