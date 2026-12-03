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

import unittest
from types import SimpleNamespace

import torch

from torch_spyre._inductor.temp_passes import (
    _unflatten_bmm_batch_dims,
    materialize_expanded_reduction_inputs,
)


class TestUnflattenBmmBatchDims(unittest.TestCase):
    @staticmethod
    def _make_graph(
        lhs_orig_shape,
        rhs_orig_shape,
        lhs_flat_shape,
        rhs_flat_shape,
        bmm_shape,
        output_shape,
    ):
        graph = torch.fx.Graph()

        def placeholder(name, shape):
            node = graph.placeholder(name)
            node.meta["val"] = torch.empty(shape, device="meta")
            return node

        def call(target, args, shape):
            node = graph.call_function(target, args=args)
            node.meta["val"] = torch.empty(shape, device="meta")
            return node

        lhs_orig = placeholder("lhs", lhs_orig_shape)
        rhs_orig = placeholder("rhs", rhs_orig_shape)
        lhs_reshape = call(
            torch.ops.aten.reshape.default,
            (lhs_orig, list(lhs_flat_shape)),
            lhs_flat_shape,
        )
        rhs_reshape = call(
            torch.ops.aten.reshape.default,
            (rhs_orig, list(rhs_flat_shape)),
            rhs_flat_shape,
        )
        bmm = call(
            torch.ops.aten.bmm.default,
            (lhs_reshape, rhs_reshape),
            bmm_shape,
        )
        output_view = call(
            torch.ops.aten.reshape.default,
            (bmm, list(output_shape)),
            output_shape,
        )
        graph.output(output_view)
        return graph, lhs_reshape, rhs_reshape, bmm

    @staticmethod
    def _run_rewrite(graph, lhs_reshape, rhs_reshape, bmm):
        _unflatten_bmm_batch_dims(
            SimpleNamespace(nodes=[bmm]), lhs_reshape, rhs_reshape
        )
        graph.lint()

    @staticmethod
    def _targets(graph):
        return [node.target for node in graph.nodes if node.op == "call_function"]

    def test_rewrites_only_exact_four_dimensional_matmul_sandwich(self):
        graph, lhs, rhs, bmm = self._make_graph(
            (2, 3, 5, 7),
            (2, 3, 7, 11),
            (6, 5, 7),
            (6, 7, 11),
            (6, 5, 11),
            (2, 3, 5, 11),
        )

        self._run_rewrite(graph, lhs, rhs, bmm)

        targets = self._targets(graph)
        self.assertIn(torch.ops.spyre.batched_matmul.default, targets)
        self.assertNotIn(torch.ops.aten.bmm.default, targets)

    def test_rewrites_exact_sdpa_prefill_and_unit_query_shapes(self):
        for query_length in (64, 1):
            for contraction, columns in ((128, 64), (64, 128)):
                with self.subTest(
                    query_length=query_length,
                    contraction=contraction,
                    columns=columns,
                ):
                    graph, lhs, rhs, bmm = self._make_graph(
                        (1, 32, query_length, contraction),
                        (1, 32, contraction, columns),
                        (32, query_length, contraction),
                        (32, contraction, columns),
                        (32, query_length, columns),
                        (1, 32, query_length, columns),
                    )

                    self._run_rewrite(graph, lhs, rhs, bmm)

                    targets = self._targets(graph)
                    self.assertIn(torch.ops.spyre.batched_matmul.default, targets)
                    self.assertNotIn(torch.ops.aten.bmm.default, targets)

    def test_rejects_same_numel_but_different_batch_prefixes(self):
        graph, lhs, rhs, bmm = self._make_graph(
            (2, 3, 5, 7),
            (1, 6, 7, 11),
            (6, 5, 7),
            (6, 7, 11),
            (6, 5, 11),
            (2, 3, 5, 11),
        )

        self._run_rewrite(graph, lhs, rhs, bmm)

        self.assertIn(torch.ops.aten.bmm.default, self._targets(graph))

    def test_rejects_flattened_operand_not_derived_from_restored_shape(self):
        graph, lhs, rhs, bmm = self._make_graph(
            (2, 3, 5, 7),
            (2, 3, 7, 11),
            (6, 5, 7),
            (6, 11, 7),
            (6, 5, 11),
            (2, 3, 5, 11),
        )

        self._run_rewrite(graph, lhs, rhs, bmm)

        self.assertIn(torch.ops.aten.bmm.default, self._targets(graph))

    def test_rejects_output_view_that_does_not_restore_matmul_axes(self):
        graph, lhs, rhs, bmm = self._make_graph(
            (2, 3, 5, 7),
            (2, 3, 7, 11),
            (6, 5, 7),
            (6, 7, 11),
            (6, 5, 11),
            (2, 3, 11, 5),
        )

        self._run_rewrite(graph, lhs, rhs, bmm)

        self.assertIn(torch.ops.aten.bmm.default, self._targets(graph))

    def test_does_not_create_rank_unsupported_native_bmm(self):
        graph, lhs, rhs, bmm = self._make_graph(
            (2, 3, 4, 5, 7),
            (2, 3, 4, 7, 11),
            (24, 5, 7),
            (24, 7, 11),
            (24, 5, 11),
            (2, 3, 4, 5, 11),
        )

        self._run_rewrite(graph, lhs, rhs, bmm)

        self.assertIn(torch.ops.aten.bmm.default, self._targets(graph))


class TestMaterializeExpandedReductionInputs(unittest.TestCase):
    """Unit tests for materialize_expanded_reduction_inputs.

    Uses lightweight torch.fx.Graph construction (no device required) so the
    tests run in the standard CPU-only CI environment.  The pass must:
      - insert aten.clone before a reduction whose *reduced* axis has stride 0,
      - leave a stretched axis that is not reduced alone,
      - leave a reduction whose input is fully contiguous unchanged, and
      - call graph.lint() so any graph corruption is caught immediately.
    """

    aten = torch.ops.aten

    @staticmethod
    def _make_node(graph, target, args, strides):
        """Add a call_function node and populate meta["val"] with the given strides."""
        node = graph.call_function(target, args=args)
        shape = tuple(max(1, s) for s in strides)  # shape ≥ 1 on every dim
        node.meta["val"] = torch.empty_strided(shape, strides, device="meta")
        return node

    def _graph_with_sum_on(self, strides):
        """Return (graph, placeholder, sum_node) for aten.sum.dim_IntList.

        Uses shape (4, 32) regardless of strides so that a zero-stride dimension
        (broadcast) is not trivially contiguous.  For example, strides=(1, 0)
        with shape (4, 32) models a [4, 32] expand of a [4, 1] tensor — PyTorch
        correctly reports this as non-contiguous and .contiguous() returns a
        freshly-strided (32, 1) tensor.  By contrast, shape (1, 1) with the same
        strides is considered contiguous (size-1 dims are always contiguous),
        which would make the meta["val"] check trivially pass with the wrong
        strides.
        """
        shape = (4, 32)
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = torch.empty_strided(shape, strides, device="meta")
        s = self._make_node(graph, self.aten.sum.dim_IntList, (x, [-1]), (1,))
        graph.output(s)
        return graph, x, s

    def _targets(self, graph):
        return [n.target for n in graph.nodes if n.op == "call_function"]

    # ── broadcast (zero-stride) input ────────────────────────────────────────

    def test_inserts_clone_before_sum_on_zero_stride_input(self):
        """A reduction over a stride-0 axis (sum(-1) of a (4, 32) expand) must get a clone."""
        # (4, 32) broadcast along dim -1.
        graph, x, s = self._graph_with_sum_on(strides=(1, 0))

        materialize_expanded_reduction_inputs(graph)

        targets = self._targets(graph)
        self.assertIn(self.aten.clone.default, targets)
        # The clone must appear immediately before the sum.
        clone_idx = targets.index(self.aten.clone.default)
        sum_idx = targets.index(self.aten.sum.dim_IntList)
        self.assertLess(clone_idx, sum_idx)

    def test_clone_input_is_redirected_to_reduction(self):
        """After the pass, the reduction's first arg must be the clone node."""
        graph, x, s = self._graph_with_sum_on(strides=(1, 0))

        materialize_expanded_reduction_inputs(graph)

        clone_node = next(
            n
            for n in graph.nodes
            if n.op == "call_function" and n.target == self.aten.clone.default
        )
        sum_node = next(
            n
            for n in graph.nodes
            if n.op == "call_function" and n.target == self.aten.sum.dim_IntList
        )
        self.assertIs(sum_node.args[0], clone_node)

    def test_clone_has_contiguous_meta_val(self):
        """The clone node's meta['val'] must have contiguous (non-zero) strides."""
        graph, x, s = self._graph_with_sum_on(strides=(1, 0))

        materialize_expanded_reduction_inputs(graph)

        clone_node = next(
            n
            for n in graph.nodes
            if n.op == "call_function" and n.target == self.aten.clone.default
        )
        cloned_val = clone_node.meta["val"]
        self.assertTrue(
            all(st > 0 for st in cloned_val.stride()),
            f"expected all strides > 0, got {cloned_val.stride()}",
        )

    # ── contiguous (non-broadcast) input — pass must be a no-op ─────────────

    def test_no_clone_inserted_for_contiguous_input(self):
        """A reduction on a fully contiguous tensor must not be modified."""
        graph, x, s = self._graph_with_sum_on(strides=(32, 1))  # contiguous [4, 32]

        materialize_expanded_reduction_inputs(graph)

        self.assertNotIn(self.aten.clone.default, self._targets(graph))
        # The reduction's first arg must still be the original placeholder.
        sum_node = next(
            n
            for n in graph.nodes
            if n.op == "call_function" and n.target == self.aten.sum.dim_IntList
        )
        self.assertIs(sum_node.args[0], x)

    # ── graph.lint() is called — well-formedness is enforced ─────────────────

    def test_graph_is_well_formed_after_pass(self):
        """graph.lint() must not raise for either the broadcast or contiguous case."""
        for strides, label in [((1, 0), "broadcast"), ((32, 1), "contiguous")]:
            with self.subTest(strides=strides, label=label):
                graph, _, _ = self._graph_with_sum_on(strides=strides)
                # Raises if graph is malformed — the pass calls graph.lint() itself,
                # but we call it again here to confirm the final state is valid.
                try:
                    materialize_expanded_reduction_inputs(graph)
                    graph.lint()
                except Exception as exc:
                    self.fail(f"graph.lint() raised for {label} input: {exc}")

    # ── mean.default (no-dim overload) ───────────────────────────────────────

    def test_inserts_clone_before_mean_default_on_zero_stride_input(self):
        """aten.mean.default (no-dim) is in _REDUCTION_OPS and must be handled."""
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = torch.empty_strided((16, 32), (1, 0), device="meta")
        m = graph.call_function(self.aten.mean.default, args=(x,))
        m.meta["val"] = torch.empty((), device="meta")
        graph.output(m)

        materialize_expanded_reduction_inputs(graph)

        targets = self._targets(graph)
        self.assertIn(self.aten.clone.default, targets)
        clone_idx = targets.index(self.aten.clone.default)
        mean_idx = targets.index(self.aten.mean.default)
        self.assertLess(clone_idx, mean_idx)

    # ── only a *reduced* zero-stride axis needs a physical buffer ────────────

    def _clones_for(self, target, shape, strides, *extra_args, kwargs=None):
        """Run the pass on ``target(x, *extra_args)``; return True if it cloned."""
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = torch.empty_strided(shape, strides, device="meta")
        r = graph.call_function(target, args=(x, *extra_args), kwargs=kwargs or {})
        graph.output(r)

        materialize_expanded_reduction_inputs(graph)

        return self.aten.clone.default in self._targets(graph)

    def test_no_clone_when_only_a_non_reduced_axis_is_stretched(self):
        """[16, 1, 32] -> (16, 8, 32): axis 1 is stretched, but sum(-1) skips it."""
        for dim in ([-1], [2], [0]):
            with self.subTest(dim=dim):
                self.assertFalse(
                    self._clones_for(
                        self.aten.sum.dim_IntList, (16, 8, 32), (32, 0, 1), dim
                    )
                )

    def test_clone_when_a_reduced_axis_is_stretched(self):
        """Same input, but the stretched axis 1 is among the reduced ones."""
        for dim in ([1], [-2], [1, 2], [0, 1], [0, 1, 2]):
            with self.subTest(dim=dim):
                self.assertTrue(
                    self._clones_for(
                        self.aten.sum.dim_IntList, (16, 8, 32), (32, 0, 1), dim
                    )
                )

    def test_negative_dims_are_wrapped(self):
        """dim=-2 on a 3-D input is axis 1."""
        self.assertTrue(
            self._clones_for(self.aten.sum.dim_IntList, (16, 8, 32), (32, 0, 1), [-2])
        )
        self.assertFalse(
            self._clones_for(self.aten.sum.dim_IntList, (16, 8, 32), (32, 0, 1), [-3])
        )

    def test_no_dim_reductions_reduce_every_axis(self):
        """sum/mean/amax/amin with no dim reduce all axes, so any stride 0 counts."""
        for target in (
            self.aten.sum.default,
            self.aten.mean.default,
            self.aten.amax.default,
            self.aten.amin.default,
        ):
            with self.subTest(target=target):
                self.assertTrue(self._clones_for(target, (16, 8, 32), (32, 0, 1)))
                self.assertFalse(self._clones_for(target, (16, 8, 32), (256, 32, 1)))

    def test_amax_with_empty_dim_list_reduces_every_axis(self):
        """An empty dim list means 'reduce everything' for amax/amin."""
        self.assertTrue(
            self._clones_for(self.aten.amax.default, (16, 8, 32), (32, 0, 1), [])
        )

    def test_amax_with_explicit_dim(self):
        self.assertFalse(
            self._clones_for(self.aten.amax.default, (16, 8, 32), (32, 0, 1), [-1])
        )
        self.assertTrue(
            self._clones_for(self.aten.amax.default, (16, 8, 32), (32, 0, 1), [1])
        )

    def test_mean_dim_and_prod_dim_int(self):
        """mean.dim takes a list, prod.dim_int takes a single int."""
        self.assertFalse(
            self._clones_for(self.aten.mean.dim, (16, 8, 32), (32, 0, 1), [-1])
        )
        self.assertTrue(
            self._clones_for(self.aten.mean.dim, (16, 8, 32), (32, 0, 1), [1])
        )
        self.assertFalse(
            self._clones_for(self.aten.prod.dim_int, (16, 8, 32), (32, 0, 1), -1)
        )
        self.assertTrue(
            self._clones_for(self.aten.prod.dim_int, (16, 8, 32), (32, 0, 1), 1)
        )

    def test_dim_passed_as_keyword(self):
        self.assertFalse(
            self._clones_for(
                self.aten.sum.dim_IntList,
                (16, 8, 32),
                (32, 0, 1),
                kwargs={"dim": [-1]},
            )
        )
        self.assertTrue(
            self._clones_for(
                self.aten.sum.dim_IntList,
                (16, 8, 32),
                (32, 0, 1),
                kwargs={"dim": [1]},
            )
        )


if __name__ == "__main__":
    unittest.main()
