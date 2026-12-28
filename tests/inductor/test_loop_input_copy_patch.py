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

"""CPU checks of the patch that leaves a read-only loop input uncopied (#7198).

``_share_read_only_loop_inputs`` in ``torch_spyre/_inductor/patches.py`` wraps
``WhileLoop._clone_aliased_inputs`` for a Spyre compile. These tests need no
device. They check which carried inputs keep upstream's copy, that the wrapper
is gone after the compile, and that upstream still carries ``scan``'s ``xs``
and still copies by buffer, which is the only reason the patch exists.
"""

import hashlib
import inspect
import types
import unittest
from unittest import mock

import torch
from torch._inductor import ir
from torch._inductor.fx_passes import post_grad
from torch._inductor.virtualized import V

from torch_spyre._inductor.patches import (
    _read_only_carries,
    _share_read_only_loop_inputs,
)

# sha256 of inspect.getsource(torch._inductor.ir.WhileLoop._clone_aliased_inputs)
# for the torch this wrapper was checked against (2.13.0 and 2.14.1). A torch
# bump that changes the upstream function changes this, so the wrapper is
# reviewed before it ships.
UPSTREAM_SOURCE_SHA256 = (
    "8d6abc6b05c5792e4ec8092f07c758526739bca12be5fb8773df299598ace935"
)


def _lowering(
    carried: int, unchanged: set[int], target=torch.ops.higher_order.while_loop
):
    """A stand-in GraphLowering sitting on a `target` node whose second argument
    is a body that returns the carries in `unchanged` as they came in and
    replaces the rest."""
    graph = torch.fx.Graph()
    placeholders = [graph.placeholder(f"carry{i}") for i in range(carried)]
    graph.output(
        tuple(
            p if i in unchanged else graph.call_function(torch.neg, (p,))
            for i, p in enumerate(placeholders)
        )
    )
    body = torch.fx.GraphModule(torch.nn.Module(), graph)
    node = types.SimpleNamespace(
        target=target,
        args=(None, types.SimpleNamespace(target="body_graph_0"), (), ()),
    )
    return types.SimpleNamespace(
        current_node=node, module=types.SimpleNamespace(body_graph_0=body)
    )


def _layout(offset=0):
    return types.SimpleNamespace(size=(4, 64), stride=(64, 1), offset=offset)


def _buffer():
    """A realized loop input that is a whole buffer."""
    return types.SimpleNamespace(get_layout=_layout)


def _view_of(buffer, offset):
    """A realized loop input that is a view of `buffer` starting at `offset`."""
    view = mock.Mock(spec=ir.ReinterpretView)
    view.unwrap_view.return_value = buffer
    view.get_layout.return_value = _layout(offset)
    return view


def _clone(carried_inputs, unchanged, target=torch.ops.higher_order.while_loop):
    """What the wrapped upstream function returns, with a copy shown as a tuple."""
    with (
        V.set_graph_handler(_lowering(len(carried_inputs), unchanged, target)),
        mock.patch.object(
            ir.ExternKernel, "copy_input", side_effect=lambda x: ("copy", x)
        ),
        _share_read_only_loop_inputs(),
    ):
        return ir.WhileLoop._clone_aliased_inputs(carried_inputs)


class TestReadOnlyLoopInputsAreNotCopied(unittest.TestCase):
    def test_the_unchanged_carries_are_read_from_the_body_graph(self):
        with V.set_graph_handler(_lowering(4, {1, 3})):
            self.assertEqual(_read_only_carries(4), {1, 3})
            self.assertEqual(_read_only_carries(2), {1})

    def test_a_loop_that_stacks_its_outputs_is_read_the_same_way(self):
        stacking = torch.ops.higher_order.while_loop_stack_output
        with V.set_graph_handler(_lowering(4, {1, 3}, stacking)):
            self.assertEqual(_read_only_carries(4), {1, 3})

    def test_a_node_that_is_not_a_while_loop_has_no_read_only_carry(self):
        """Its second argument is not a loop body, whatever it looks like."""
        with V.set_graph_handler(_lowering(4, {1, 3}, torch.ops.higher_order.cond)):
            self.assertEqual(_read_only_carries(4), set())

    def test_a_node_that_is_not_a_while_loop_keeps_upstreams_copies(self):
        buffer = _buffer()
        carried = [_view_of(buffer, 0), _view_of(buffer, 64)]

        result = _clone(carried, unchanged={0, 1}, target=torch.ops.higher_order.cond)

        self.assertIs(result[0], carried[0])
        self.assertEqual(result[1], ("copy", carried[1]))

    def test_different_views_of_one_buffer_are_not_copied(self):
        """Two halves, or the q, k and v chunks, of one tensor."""
        counter, buffer = _buffer(), _buffer()
        carried = [counter, *(_view_of(buffer, 64 * k) for k in range(3))]

        result = _clone(carried, unchanged={1, 2, 3})

        self.assertEqual(len(result), len(carried))
        for got, sent in zip(result, carried):
            self.assertIs(got, sent)

    def test_the_same_view_twice_keeps_its_copy(self):
        """One body op must not read one position through two tile markers."""
        buffer = _buffer()
        first, twin = _view_of(buffer, 64), _view_of(buffer, 64)

        result = _clone([buffer, buffer, first, twin], unchanged={0, 1, 2, 3})

        self.assertIs(result[0], buffer)
        self.assertEqual(result[1], ("copy", buffer))
        self.assertIs(result[2], first)
        self.assertEqual(result[3], ("copy", twin))

    def test_a_buffer_with_a_replaced_carry_keeps_upstreams_copies(self):
        """An init that is a view of the operand: the loop replaces that carry."""
        buffer = _buffer()
        init, operand = _view_of(buffer, 0), _view_of(buffer, 64)

        result = _clone([init, operand], unchanged={1})

        self.assertIs(result[0], init)
        self.assertEqual(result[1], ("copy", operand))

    def test_each_buffer_is_decided_on_its_own(self):
        read_only, with_a_carry = _buffer(), _buffer()
        carried = [
            _view_of(read_only, 0),
            _view_of(read_only, 64),
            _view_of(with_a_carry, 0),
            _view_of(with_a_carry, 64),
        ]

        result = _clone(carried, unchanged={0, 1, 3})

        self.assertIs(result[1], carried[1])
        self.assertEqual(result[3], ("copy", carried[3]))

    def test_without_a_read_only_carry_upstream_decides(self):
        buffer = _buffer()

        result = _clone([buffer, buffer], unchanged=set())

        self.assertIs(result[0], buffer)
        self.assertEqual(result[1], ("copy", buffer))

    def test_the_wrapper_is_gone_after_the_compile(self):
        upstream = ir.WhileLoop._clone_aliased_inputs
        with _share_read_only_loop_inputs():
            self.assertIsNot(ir.WhileLoop._clone_aliased_inputs, upstream)
        self.assertIs(ir.WhileLoop._clone_aliased_inputs, upstream)


class TestUpstreamStillNeedsThePatch(unittest.TestCase):
    def test_upstream_copy_rule_is_unchanged(self):
        source = inspect.getsource(ir.WhileLoop._clone_aliased_inputs)
        self.assertEqual(
            hashlib.sha256(source.encode()).hexdigest(),
            UPSTREAM_SOURCE_SHA256,
            "WhileLoop._clone_aliased_inputs changed upstream: review "
            "_share_read_only_loop_inputs against it",
        )

    def test_scan_still_carries_its_xs_unchanged(self):
        """Once scan passes its xs as additional inputs the patch can go."""
        source = inspect.getsource(post_grad.decompose_scan_to_while_loop)
        self.assertIn("while_loop_operands = (loop_idx, ys_outs, init, xs)", source)
        self.assertIn("return loop_idx + 1, *ys_outs, *next_carry, *xs", source)


if __name__ == "__main__":
    unittest.main()
