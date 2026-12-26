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
    tests run in the standard CPU-only CI environment.  For a reduction whose
    *reduced* axis has stride 0 the pass must:
      - rewrite ``sum`` / ``mean`` / ``amax`` / ``amin`` to reduce over the
        source of the broadcast (a ``select`` view, plus a ``mul.Scalar`` by the
        broadcast extent for ``sum``), without cloning the expanded tensor,
      - fall back to ``aten.clone`` for anything else (``prod``, integer input),
      - leave a stretched axis that is not reduced alone,
      - leave a reduction whose input is fully contiguous unchanged, and
      - call graph.lint() so any graph corruption is caught immediately.
    """

    aten = torch.ops.aten

    def _graph_for(self, target, shape, strides, *extra_args, kwargs=None, dtype=None):
        """Return (graph, placeholder, reduction node) for ``target(x, *extra_args)``."""
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = torch.empty_strided(
            shape, strides, dtype=dtype or torch.float32, device="meta"
        )
        r = graph.call_function(target, args=(x, *extra_args), kwargs=kwargs or {})
        r.meta["val"] = target(x.meta["val"], *extra_args, **(kwargs or {}))
        graph.output(r)
        return graph, x, r

    def _targets(self, graph):
        return [n.target for n in graph.nodes if n.op == "call_function"]

    def _run(self, target, shape, strides, *extra_args, kwargs=None, dtype=None):
        graph, x, r = self._graph_for(
            target, shape, strides, *extra_args, kwargs=kwargs, dtype=dtype
        )
        materialize_expanded_reduction_inputs(graph)
        return graph, self._targets(graph)

    # ── rewrite: no copy of the expanded tensor ──────────────────────────────

    def test_sum_over_broadcast_axis_is_rewritten_not_cloned(self):
        """sum(-1) of a (4, 32) expand: select the source column, sum nothing, scale."""
        graph, targets = self._run(self.aten.sum.dim_IntList, (4, 32), (1, 0), [-1])
        self.assertNotIn(self.aten.clone.default, targets)
        self.assertNotIn(self.aten.sum.dim_IntList, targets)
        self.assertIn(self.aten.select.int, targets)
        self.assertIn(self.aten.mul.Scalar, targets)

    def test_scale_is_the_broadcast_extent(self):
        graph, _ = self._run(self.aten.sum.dim_IntList, (4, 32), (1, 0), [-1])
        mul = next(
            n
            for n in graph.nodes
            if n.op == "call_function" and n.target == self.aten.mul.Scalar
        )
        self.assertEqual(mul.args[1], 32)

    def test_scale_is_the_product_of_the_broadcast_extents(self):
        """Two stretched reduced axes: N is the product of both extents."""
        graph, targets = self._run(
            self.aten.sum.dim_IntList, (16, 8, 32), (1, 0, 0), [1, 2]
        )
        mul = next(
            n
            for n in graph.nodes
            if n.op == "call_function" and n.target == self.aten.mul.Scalar
        )
        self.assertEqual(mul.args[1], 8 * 32)
        self.assertNotIn(self.aten.clone.default, targets)

    def test_mean_amax_amin_drop_the_broadcast_axis_without_scaling(self):
        """Replication does not change mean / amax / amin: no multiply."""
        for target, extra in (
            (self.aten.mean.dim, ([1, 2],)),
            (self.aten.amax.default, ([1, 2],)),
            (self.aten.amin.default, ([1, 2],)),
        ):
            with self.subTest(target=target):
                _, targets = self._run(target, (16, 8, 32), (32, 0, 1), *extra)
                self.assertNotIn(self.aten.clone.default, targets)
                self.assertNotIn(self.aten.mul.Scalar, targets)
                self.assertIn(target, targets)

    def test_no_dim_reductions_rewrite_a_stretched_input(self):
        for target in (
            self.aten.sum.default,
            self.aten.mean.default,
            self.aten.amax.default,
            self.aten.amin.default,
        ):
            with self.subTest(target=target):
                _, targets = self._run(target, (16, 8, 32), (32, 0, 1))
                self.assertNotIn(self.aten.clone.default, targets)
                self.assertIn(self.aten.select.int, targets)

    def test_rewrite_keeps_the_output_shape_and_dtype(self):
        for kwargs_keepdim in (False, True):
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                with self.subTest(keepdim=kwargs_keepdim, dtype=dtype):
                    graph, x, r = self._graph_for(
                        self.aten.sum.dim_IntList,
                        (16, 8, 32),
                        (32, 0, 1),
                        [1],
                        kwargs_keepdim,
                        dtype=dtype,
                    )
                    expected = r.meta["val"]
                    materialize_expanded_reduction_inputs(graph)
                    out = graph.output_node().args[0]
                    self.assertEqual(out.meta["val"].shape, expected.shape)
                    self.assertEqual(out.meta["val"].dtype, expected.dtype)

    def test_rewritten_graph_matches_eager_on_cpu(self):
        """Execute the rewritten graph on CPU and compare with the reduction."""
        torch.manual_seed(0)
        cases = [
            (self.aten.sum.dim_IntList, [-1], False),
            (self.aten.sum.dim_IntList, [1], True),
            (self.aten.sum.dim_IntList, [0, 1], False),
            (self.aten.sum.dim_IntList, [0, 1, 2], True),
            (self.aten.mean.dim, [1], False),
            (self.aten.mean.dim, [0, 1, 2], True),
            (self.aten.amax.default, [1, 2], False),
            (self.aten.amin.default, [0, 1], True),
        ]
        for target, dim, keepdim in cases:
            with self.subTest(target=target, dim=dim, keepdim=keepdim):
                # (16, 8, 32) expanded from (16, 1, 1): axes 1 and 2 stretched.
                src = torch.randn(16, 1, 1)
                x = src.expand(16, 8, 32)
                extra = (dim, keepdim) if keepdim else (dim,)
                graph, _, r = self._graph_for(
                    target, tuple(x.shape), tuple(x.stride()), *extra
                )
                materialize_expanded_reduction_inputs(graph)
                got = torch.fx.GraphModule(torch.nn.Module(), graph)(x)
                torch.testing.assert_close(got, target(x, *extra), rtol=1e-5, atol=1e-5)

    def test_scalar_expand_matches_eager_on_cpu(self):
        """0-D source: every axis is stretched, nothing remains to reduce."""
        x = torch.tensor(1.25).expand(7, 9)
        for target in (self.aten.sum.default, self.aten.mean.default):
            with self.subTest(target=target):
                graph, _, _ = self._graph_for(target, tuple(x.shape), tuple(x.stride()))
                materialize_expanded_reduction_inputs(graph)
                got = torch.fx.GraphModule(torch.nn.Module(), graph)(x)
                torch.testing.assert_close(got, target(x))

    # ── fallback to the clone ────────────────────────────────────────────────

    def test_prod_falls_back_to_a_clone(self):
        graph, targets = self._run(self.aten.prod.dim_int, (16, 8, 32), (32, 0, 1), 1)
        self.assertIn(self.aten.clone.default, targets)
        self.assertLess(
            targets.index(self.aten.clone.default),
            targets.index(self.aten.prod.dim_int),
        )

    def test_integer_sum_falls_back_to_a_clone(self):
        """Integer sums promote to int64; the rewrite leaves them to the clone."""
        _, targets = self._run(
            self.aten.sum.dim_IntList, (4, 32), (1, 0), [-1], dtype=torch.int32
        )
        self.assertIn(self.aten.clone.default, targets)
        self.assertNotIn(self.aten.select.int, targets)

    def test_explicit_dtype_falls_back_to_a_clone(self):
        _, targets = self._run(
            self.aten.sum.dim_IntList,
            (4, 32),
            (1, 0),
            [-1],
            kwargs={"dtype": torch.float32},
            dtype=torch.float16,
        )
        self.assertIn(self.aten.clone.default, targets)

    def test_clone_is_redirected_to_the_reduction_and_is_contiguous(self):
        graph, _, _ = self._graph_for(self.aten.prod.dim_int, (4, 32), (1, 0), 1)
        materialize_expanded_reduction_inputs(graph)
        clone = next(
            n
            for n in graph.nodes
            if n.op == "call_function" and n.target == self.aten.clone.default
        )
        prod = next(
            n
            for n in graph.nodes
            if n.op == "call_function" and n.target == self.aten.prod.dim_int
        )
        self.assertIs(prod.args[0], clone)
        self.assertTrue(all(st > 0 for st in clone.meta["val"].stride()))

    # ── nothing to do ────────────────────────────────────────────────────────

    def test_contiguous_input_is_untouched(self):
        graph, x, r = self._graph_for(self.aten.sum.dim_IntList, (4, 32), (32, 1), [-1])
        materialize_expanded_reduction_inputs(graph)
        self.assertEqual(self._targets(graph), [self.aten.sum.dim_IntList])
        self.assertIs(r.args[0], x)

    def test_nothing_is_done_when_only_a_non_reduced_axis_is_stretched(self):
        """[16, 1, 32] -> (16, 8, 32): axis 1 is stretched, but sum(-1) skips it."""
        for dim in ([-1], [2], [0]):
            with self.subTest(dim=dim):
                _, targets = self._run(
                    self.aten.sum.dim_IntList, (16, 8, 32), (32, 0, 1), dim
                )
                self.assertEqual(targets, [self.aten.sum.dim_IntList])

    def test_a_stretched_reduced_axis_is_handled(self):
        """Same input, but the stretched axis 1 is among the reduced ones."""
        for dim in ([1], [-2], [1, 2], [0, 1], [0, 1, 2]):
            with self.subTest(dim=dim):
                _, targets = self._run(
                    self.aten.sum.dim_IntList, (16, 8, 32), (32, 0, 1), dim
                )
                self.assertNotEqual(targets, [self.aten.sum.dim_IntList])

    def test_negative_dims_are_wrapped(self):
        """dim=-2 on a 3-D input is axis 1; dim=-3 is axis 0."""
        _, hit = self._run(self.aten.sum.dim_IntList, (16, 8, 32), (32, 0, 1), [-2])
        _, miss = self._run(self.aten.sum.dim_IntList, (16, 8, 32), (32, 0, 1), [-3])
        self.assertNotEqual(hit, [self.aten.sum.dim_IntList])
        self.assertEqual(miss, [self.aten.sum.dim_IntList])

    def test_empty_dim_list_reduces_every_axis(self):
        _, targets = self._run(self.aten.amax.default, (16, 8, 32), (32, 0, 1), [])
        self.assertNotEqual(targets, [self.aten.amax.default])

    def test_dim_passed_as_keyword(self):
        _, miss = self._run(
            self.aten.sum.dim_IntList, (16, 8, 32), (32, 0, 1), kwargs={"dim": [-1]}
        )
        _, hit = self._run(
            self.aten.sum.dim_IntList, (16, 8, 32), (32, 0, 1), kwargs={"dim": [1]}
        )
        self.assertEqual(miss, [self.aten.sum.dim_IntList])
        self.assertNotEqual(hit, [self.aten.sum.dim_IntList])

    # ── graph.lint() is called — well-formedness is enforced ─────────────────

    def test_graph_is_well_formed_after_pass(self):
        for target, shape, strides, extra in (
            (self.aten.sum.dim_IntList, (4, 32), (1, 0), ([-1],)),
            (self.aten.sum.dim_IntList, (4, 32), (32, 1), ([-1],)),
            (self.aten.prod.dim_int, (4, 32), (1, 0), (1,)),
        ):
            with self.subTest(target=target, strides=strides):
                graph, _, _ = self._graph_for(target, shape, strides, *extra)
                materialize_expanded_reduction_inputs(graph)
                graph.lint()


if __name__ == "__main__":
    unittest.main()
