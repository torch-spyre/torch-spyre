# Copyright 2025 The Torch-Spyre Authors.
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

"""Consolidated gather-style indirect-access tests (one file per op family).

Each scenario compiles once and makes all relevant assertions in one place
(classification, op-spec structure, detection, SDSC fields), instead of
spreading the same kernel across detection/op_spec/sdsc stage files.
Slice by stage with the optional check(...) parameters.

Every gather scenario now carries through to SDSC generation: check() (and the
capture-based tests via bundle_jsons_from_captured) validate the indirect-access
encoding of the produced bundle, not just that op specs were generated.

Every gather scenario is generated once per SENCORES value (1, 2, 4, 8, 16, 32)
by register_multicore_variants, so the same checks also exercise the multicore
work-division planner. See MULTICORE_SENCORES in indirect_access_common.

There is one test per scenario -- no separate e2e variants. Each scenario
validates the capture path and then runs the kernel on the real backend,
asserting the result matches the CPU reference. Scenarios route
their compile through _stage_and_e2e (stage check + e2e run); capture-based
tests call run_e2e directly after their own assertions. The three structural
tests (sdsc_fields, sdsc_handoff, python_bundle_generation) stay capture-only.

The scenario body lives in _GatherScenarios and moves its value/source tensor
via self.to_spyre (plain `.to("spyre")` layout, no explicit layout pin). The
relayout pass must rotate the indexed dim outermost for multi-stick sources,
proving the pass works independently.

"""

import os
import sys
from unittest.mock import patch

import pytest
import torch
from torch._dynamo.utils import counters
from torch._inductor.exc import InductorError
from torch._inductor.utils import fresh_cache, run_and_get_code

sys.path.insert(0, os.path.dirname(__file__))
from indirect_access_common import (  # noqa: E402
    DIRECT_OP_SPEC,
    GATHER_OP_SPEC,
    register_multicore_variants,
    bundle_jsons_from_captured,
    capture_op_specs,
    capture_sdsc_calls,
    flatten_op_specs,
    generate_sdsc_jsons,
    indirect_access_target_names,
    iter_schedule_tree_nodes,
    iter_sdsc_op_bodies,
    op_spec_has_indirect_access,
    op_spec_has_indirect_input,
    op_spec_has_indirect_output,
    run_e2e,
    plain_to_spyre,
)

from torch_spyre._C import (  # noqa: E402
    DataFormats,
    SpyreTensorLayout,
    get_device_dtype,
    get_elem_in_stick,
)
from torch_spyre._inductor.constants import IDENTITY_OP, RESTICKIFY_OP  # noqa: E402
from torch_spyre._inductor.op_spec import find_unimplemented  # noqa: E402
from torch_spyre._inductor.work_division_constraints import ConstraintResult  # noqa: E402
from utils_inductor import expects_raise, mock_backend_compiler


class _GatherScenarios:
    """torch gather-family ops: one compile + all-stage checks per scenario.

    A plain mixin (not a TestCase, so it is not collected on its own). The
    concrete, collectable classes ``TestGather_cores{1,2,4,8,16,32}`` are
    generated at the bottom of the module by ``register_multicore_variants``,
    each pinned to its SENCORES value via ``@config.patch``.
    """

    to_spyre = staticmethod(plain_to_spyre)

    def _xi(self, P=32, two_d=False, dtype=torch.int32, M=128, N=256, Q=192):
        """Named (x[M,N], idx) gather operands. two_d means idx[P,Q]."""
        x = self.to_spyre(torch.rand(M, N, dtype=torch.float16))
        shape = (P, Q) if two_d else (P,)
        i = torch.randint(0, M, shape, dtype=dtype).to("spyre")
        self.name_dims(x, {"M": M, "N": N})
        self.name_dims(i, {"P": P, "Q": Q} if two_d else {"P": P})
        return x, i

    def _xi3d(self, P=32, dtype=torch.int32, A=64, B=8, C=64):
        """Named (x[A,B,C], idx[P]) gather operands: 3-D value, 1-D index."""
        x = self.to_spyre(torch.rand(A, B, C, dtype=torch.float16))
        i = torch.randint(0, A, (P,), dtype=dtype).to("spyre")
        self.name_dims(x, {"A": A, "B": B, "C": C})
        self.name_dims(i, {"P": P})
        return x, i

    def _xi4d(self, P=32, dtype=torch.int32, A=8, B=4, C=8, D=64):
        """Named (x[A,B,C,D], idx[P]) gather operands: 4-D value, 1-D index."""
        x = self.to_spyre(torch.rand(A, B, C, D, dtype=torch.float16))
        i = torch.randint(0, A, (P,), dtype=dtype).to("spyre")
        self.name_dims(x, {"A": A, "B": B, "C": C, "D": D})
        self.name_dims(i, {"P": P})
        return x, i

    # -- core x[i].exp(): op-spec structure + detection (one compile) ------
    def test_gather_with_exp(self):
        """x[i].exp(): GATHER op spec with IndirectAccess on an input, a named
        index arg matching the IndirectAccess target, one output, a well-formed
        iteration space and TensorArg metadata, and the index is detected."""
        x, i = self._xi(P=3, two_d=True)
        # Stage check and the detailed op-spec assertions run before the e2e at
        # the end, so a structural regression is reported as itself rather than
        # as an e2e failure.
        r = self.check(
            lambda x, i: x[i].exp(),
            x,
            i,
            expect=GATHER_OP_SPEC,
            op="exp",
            detected=True,
        )
        op_specs = r.op_specs
        self.assertTrue(any(op_spec_has_indirect_input(s) for s in op_specs))
        self.assertFalse(any(op_spec_has_indirect_output(s) for s in op_specs))

        named = [
            a for s in op_specs for a in s.args if a.is_input and a.name is not None
        ]
        self.assertTrue(named, "no named index arg found")
        targets = indirect_access_target_names(op_specs)
        self.assertTrue(any(a.name in targets for a in named))
        for a in named:
            self.assertIsInstance(a.name, str)
            self.assertTrue(a.name)
        self.assertTrue(
            any(a.is_input and a.name is None for s in op_specs for a in s.args),
            "expected a value (non-index) input arg",
        )
        for s in op_specs:
            self.assertEqual(len([a for a in s.args if not a.is_input]), 1)
            self.assertGreaterEqual(len([a for a in s.args if a.is_input]), 1)
            self.assertTrue(s.iteration_space)
            for _rng, work in s.iteration_space.values():
                self.assertGreaterEqual(int(work), 1)
            for a in s.args:
                self.assertIsInstance(a.device_dtype, DataFormats)
                self.assertTrue(a.device_size, "device_size should be non-empty")
                self.assertEqual(len(a.device_coordinates), len(a.device_size))
        run_e2e(self, lambda x, i: x[i].exp(), x, i)

    def test_gather_bare_index(self):
        """x[i] (no unary) produces an identity/restickify copy op.
        Arg ordering is: index first, value, then output."""
        x, i = self._xi(P=3, two_d=True)
        with capture_op_specs() as captured:
            torch.compile(lambda x, i: x[i])(x, i)
        op_specs = self.assert_reaches_op_spec(captured)
        gather_specs = [
            s
            for s in op_specs
            if s.op in (IDENTITY_OP, RESTICKIFY_OP) and op_spec_has_indirect_input(s)
        ]
        self.assertTrue(
            gather_specs,
            f"expected an indirect copy op ({IDENTITY_OP}/{RESTICKIFY_OP}); "
            f"got ops={[s.op for s in op_specs]}",
        )
        spec = gather_specs[0]
        self.assertIsNotNone(spec.args[0].name, "first arg should be the named index")
        self.assertTrue(spec.args[0].is_input, "index arg should be an input")
        self.assertFalse(spec.args[-1].is_input, "last arg should be the output")
        self.assertEqual(len([a for a in spec.args if not a.is_input]), 1)
        self.assert_indirect_source_indexed_dim_outermost(op_specs)
        # Carry the same scenario through to SDSC and validate the indirect
        # encoding of the copy op (not just that op specs were produced).
        self.assert_indirect_sdsc_fields(bundle_jsons_from_captured(captured), "gather")
        run_e2e(self, lambda x, i: x[i], x, i)

    def test_gather_supported_unaries(self):
        """A gather fused with each supported unary keeps the gather signature.
        The op name may differ if a unary decomposes, so we check the signature.
        """
        M, N, P = 128, 256, 32
        unaries = {
            "abs": torch.abs,
            "neg": torch.neg,
            "exp": torch.exp,
            "tanh": torch.tanh,
            "sqrt": torch.sqrt,
            "sigmoid": torch.sigmoid,
            "relu": torch.relu,
        }
        # Validate every unary's stage encoding first (all subtests run), then
        # run one representative end-to-end. They share the same gather
        # structure, and an e2e failure would stop the loop before the later
        # unaries are checked.
        for label, fn in unaries.items():
            with self.subTest(unary=label):
                torch._dynamo.reset()
                x = self.to_spyre(torch.rand(M, N, dtype=torch.float16))
                idx = torch.randint(0, M, (P,), dtype=torch.int32).to("spyre")
                self.name_dims(x, {"M": M, "N": N})
                self.name_dims(idx, {"P": P})
                with capture_op_specs() as captured:
                    torch.compile(lambda x, i, _fn=fn: _fn(x[i]))(x, idx)
                op_specs = self.assert_reaches_op_spec(captured)
                self.assertTrue(
                    any(op_spec_has_indirect_input(s) for s in op_specs),
                    f"{label}: gather signature lost",
                )
                self.assertNotIn(
                    IDENTITY_OP,
                    [s.op for s in op_specs if op_spec_has_indirect_input(s)],
                    f"{label}: gather not fused into the unary",
                )
                self.assert_indirect_source_indexed_dim_outermost(op_specs)
                # Each supported unary must also lower to a well-formed
                # indirect-access SDSC bundle, not just an op spec.
                self.assert_indirect_sdsc_fields(
                    bundle_jsons_from_captured(captured), "gather"
                )
        torch._dynamo.reset()
        x = self.to_spyre(torch.rand(M, N, dtype=torch.float16))
        idx = torch.randint(0, M, (P,), dtype=torch.int32).to("spyre")
        self.name_dims(x, {"M": M, "N": N})
        self.name_dims(idx, {"P": P})
        run_e2e(self, lambda x, i: torch.exp(x[i]), x, idx)

    def test_gather_chained_unaries(self):
        """x[i].exp().tanh(): both unaries stay on Spyre, gather keeps its indirect access."""
        x, i = self._xi(P=32)
        with capture_op_specs() as captured:
            torch.compile(lambda x, i: x[i].exp().tanh())(x, i)
        op_specs = self.assert_reaches_op_spec(captured)
        ops = [s.op for s in op_specs]
        self.assertIn("exp", ops)
        self.assertIn("tanh", ops)
        self.assert_gather_fused_into(op_specs, "exp")
        self.assertTrue(any(op_spec_has_indirect_input(s) for s in op_specs))
        self.assert_indirect_source_indexed_dim_outermost(op_specs)
        # The fused chain must still emit a valid indirect-access SDSC bundle.
        self.assert_indirect_sdsc_fields(bundle_jsons_from_captured(captured), "gather")
        run_e2e(self, lambda x, i: x[i].exp().tanh(), x, i)

    # -- classification of torch gather ops -------------------------------
    def test_advanced_indexing(self):
        x, i = self._xi(P=32)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_advanced_indexing_int64_index(self):
        x, i = self._xi(P=32, dtype=torch.int64)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_advanced_indexing_single_row(self):
        x, i = self._xi(P=1)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_embedding_lookup(self):
        """LLM embedding lookup: table[token_ids] with vocab-scale shapes and int64 ids."""
        V, D, B, S = 32000, 512, 2, 128
        table = self.to_spyre(torch.rand(V, D, dtype=torch.float16))
        token_ids = torch.randint(0, V, (B, S), dtype=torch.int64).to("spyre")
        self.name_dims(table, {"V": V, "D": D})
        self.name_dims(token_ids, {"B": B, "S": S})
        self._stage_and_e2e(lambda t, i: t[i], table, token_ids, expect=GATHER_OP_SPEC)

    def test_embedding_lookup_1d_index(self):
        """1-D-index counterpart of test_embedding_lookup (which uses a 2-D
        index): table[ids] with vocab-scale shapes and 1-D int64 ids."""
        V, D, P = 32000, 512, 32
        table = self.to_spyre(torch.rand(V, D, dtype=torch.float16))
        ids = torch.randint(0, V, (P,), dtype=torch.int64).to("spyre")
        self.name_dims(table, {"V": V, "D": D})
        self.name_dims(ids, {"P": P})
        self._stage_and_e2e(lambda t, i: t[i], table, ids, expect=GATHER_OP_SPEC)

    def test_embedding_2d_index_stick_size_1(self):
        V, E, B = 4096, 1024, 2
        weight = self.to_spyre(torch.rand(V, E, dtype=torch.float16))
        idx = torch.randint(0, V, (B, 1), dtype=torch.int32).to("spyre")
        self.name_dims(weight, {"V": V, "E": E})
        self.name_dims(idx, {"B": B, "one": 1})
        self._stage_and_e2e(
            lambda w, i: torch.embedding(w, i), weight, idx, expect=GATHER_OP_SPEC
        )

    def test_embedding_2d_index_dim_size_1(self):
        V, E, B = 4096, 1024, 1
        weight = self.to_spyre(torch.rand(V, E, dtype=torch.float16))
        idx = torch.randint(0, V, (B, 1), dtype=torch.int32).to("spyre")
        self.name_dims(weight, {"V": V, "E": E})
        self.name_dims(idx, {"B": B, "one": 1})
        self._stage_and_e2e(
            lambda w, i: torch.embedding(w, i), weight, idx, expect=GATHER_OP_SPEC
        )

    def test_advanced_indexing_with_tanh(self):
        x, i = self._xi(P=32)
        self._stage_and_e2e(
            lambda x, i: x[i].tanh(), x, i, expect=GATHER_OP_SPEC, op="tanh"
        )

    def test_advanced_indexing_with_abs(self):
        x, i = self._xi(P=32)
        self._stage_and_e2e(
            lambda x, i: x[i].abs(), x, i, expect=GATHER_OP_SPEC, op="abs"
        )

    def test_advanced_indexing_with_exp(self):
        """1-D-index counterpart of test_gather_with_exp (which uses a 2-D index)."""
        x, i = self._xi(P=32)
        self._stage_and_e2e(
            lambda x, i: x[i].exp(), x, i, expect=GATHER_OP_SPEC, op="exp"
        )

    def test_index_select(self):
        x, i = self._xi(P=32)  # source [128, 256] -> 4 sticks per row
        self._stage_and_e2e(
            lambda x, i: torch.index_select(x, 0, i), x, i, expect=GATHER_OP_SPEC
        )

    def test_index_select_with_exp(self):
        x, i = self._xi(P=32)
        self._stage_and_e2e(
            lambda x, i: torch.index_select(x, 0, i).exp(),
            x,
            i,
            expect=GATHER_OP_SPEC,
            op="exp",
        )

    def test_index_select_larger_index(self):
        x, i = self._xi(P=96)
        self._stage_and_e2e(
            lambda x, i: torch.index_select(x, 0, i), x, i, expect=GATHER_OP_SPEC
        )

    def _index_select_by_row(self, row, Q, computed=False):
        """index_select by one row of a [3, Q] index (M-RoPE's T/H/W positions).

        Past one int64 index stick (Q > 32) the default layout puts the row dim
        between the index sticks, so the index is laid out with its rows
        outermost: a graph input by a relayout copy, a computed index by a
        relabel. The computed index is i + 1, as inductor folds i + 0 away.
        """
        M = 4096
        x = self.to_spyre(torch.rand(M, 64, dtype=torch.float16))
        # Below M - 1, so that i + 1 is still a row of x.
        i = torch.randint(0, M - 1, (3, Q), dtype=torch.int64).to("spyre")
        self.name_dims(x, {"M": M, "N": 64})
        self.name_dims(i, {"P": 3, "Q": Q})

        def kernel(x, i):
            return torch.index_select(x, 0, (i + 1)[row] if computed else i[row])

        self._stage_and_e2e(kernel, x, i, expect=GATHER_OP_SPEC)

    def test_index_select_by_row_of_2d_index(self):
        self._index_select_by_row(1, Q=64)

    def test_index_select_by_first_row_of_2d_index(self):
        self._index_select_by_row(0, Q=64)

    def test_index_select_by_last_row_of_2d_index(self):
        self._index_select_by_row(2, Q=64)

    def test_index_select_by_row_of_2d_index_non_stick_aligned(self):
        self._index_select_by_row(1, Q=40)

    def test_index_select_by_row_of_computed_2d_index(self):
        self._index_select_by_row(1, Q=64, computed=True)

    def test_index_select_by_row_of_2d_index_48_entries(self):
        """Q=48 faulted the card on an older main while 40 and 56 passed."""
        self._index_select_by_row(1, Q=48)

    def test_index_select_by_row_of_int32_slot_table(self):
        """torch-spyre#3851: a page's slots, row 0 of an [8, 64] int32 table,
        gathered from a source whose rows span two sticks."""
        src = self.to_spyre(torch.rand(512, 8, 128, dtype=torch.float16))
        table = torch.randint(0, 512, (8, 64), dtype=torch.int32).to("spyre")
        self.name_dims(src, {"A": 512, "B": 8, "C": 128})
        self.name_dims(table, {"P": 8, "Q": 64})
        self._stage_and_e2e(
            lambda s, t: s.index_select(0, t[0]), src, table, expect=GATHER_OP_SPEC
        )

    @pytest.mark.skip(
        reason=(
            "backend compiler SIGABRT: std::fmod(dsDim, size) == 0 in "
            "GatherIndexConversion.cpp — torch.gather with a 2-D index "
            "tensor is not yet supported by the backend"
        )
    )
    def test_torch_gather(self):
        """torch.gather(x, 0, index) with a same-rank [M,K] index tensor.

        Indices address dim 0, so they must be < M (not < N) -- otherwise the
        CPU reference itself raises out-of-bounds once the kernel actually runs.
        """
        M, N, K = 128, 256, 64
        x = self.to_spyre(torch.rand(M, N, dtype=torch.float16))
        index = torch.randint(0, M, (M, K), dtype=torch.int64).to("spyre")
        self.name_dims(x, {"M": M, "N": N})
        self.name_dims(index, {"M": M, "K": K})
        self._stage_and_e2e(
            lambda x, index: torch.gather(x, 0, index), x, index, expect=GATHER_OP_SPEC
        )

    def test_embedding(self):
        """torch.embedding(weight, idx) currently falls back to CPU."""
        V, E, P = 256, 128, 32
        weight = self.to_spyre(torch.rand(V, E, dtype=torch.float16))
        idx = torch.randint(0, V, (P,), dtype=torch.int32).to("spyre")
        self.name_dims(weight, {"V": V, "E": E})
        self.name_dims(idx, {"P": P})
        self._stage_and_e2e(
            lambda w, i: torch.embedding(w, i), weight, idx, expect=GATHER_OP_SPEC
        )

    # -- additional real gather scenarios ---------------------------------
    def test_gather_3d_data(self):
        """x[i] where x is 3-D [A,B,C] -- gather rows of higher-rank data."""
        A, B, C, P = 64, 8, 64, 16
        x = self.to_spyre(torch.rand(A, B, C, dtype=torch.float16))
        idx = torch.randint(0, A, (P,), dtype=torch.int32).to("spyre")
        self.name_dims(x, {"A": A, "B": B, "C": C})
        self.name_dims(idx, {"P": P})
        self._stage_and_e2e(lambda x, i: x[i], x, idx, expect=GATHER_OP_SPEC)

    # -- 3-D value tensor + 1-D index: mirror the 2-D scenarios above ------
    def test_advanced_indexing_3d_int64_index(self):
        x, i = self._xi3d(P=32, dtype=torch.int64)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_advanced_indexing_3d_single_row(self):
        x, i = self._xi3d(P=1)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_advanced_indexing_3d_with_tanh(self):
        x, i = self._xi3d(P=32)
        self._stage_and_e2e(
            lambda x, i: x[i].tanh(), x, i, expect=GATHER_OP_SPEC, op="tanh"
        )

    def test_advanced_indexing_3d_with_abs(self):
        x, i = self._xi3d(P=32)
        self._stage_and_e2e(
            lambda x, i: x[i].abs(), x, i, expect=GATHER_OP_SPEC, op="abs"
        )

    def test_gather_3d_with_exp(self):
        x, i = self._xi3d(P=32)
        self._stage_and_e2e(
            lambda x, i: x[i].exp(), x, i, expect=GATHER_OP_SPEC, op="exp"
        )

    def test_index_select_3d(self):
        x, i = self._xi3d(P=32)  # source [64, 8, 64] -> row B*C = 512 = 8 sticks
        self._stage_and_e2e(
            lambda x, i: torch.index_select(x, 0, i), x, i, expect=GATHER_OP_SPEC
        )

    def test_index_select_3d_with_exp(self):
        x, i = self._xi3d(P=32)
        self._stage_and_e2e(
            lambda x, i: torch.index_select(x, 0, i).exp(),
            x,
            i,
            expect=GATHER_OP_SPEC,
            op="exp",
        )

    def test_index_select_3d_larger_index(self):
        x, i = self._xi3d(P=96)
        self._stage_and_e2e(
            lambda x, i: torch.index_select(x, 0, i), x, i, expect=GATHER_OP_SPEC
        )

    def test_gather_3d_then_scalar_mul(self):
        x, i = self._xi3d(P=32)
        self._stage_and_e2e(
            lambda x, i: x[i] * 2.0, x, i, expect=GATHER_OP_SPEC, op="mul"
        )

    def test_gather_3d_then_scalar_add(self):
        x, i = self._xi3d(P=32)
        self._stage_and_e2e(
            lambda x, i: x[i] + 1.0, x, i, expect=GATHER_OP_SPEC, op="add"
        )

    def test_gather_3d_chained_unaries(self):
        x, i = self._xi3d(P=32)
        self._stage_and_e2e(
            lambda x, i: x[i].exp().tanh(), x, i, expect=GATHER_OP_SPEC, op="exp"
        )

    def test_gather_3d_then_sum_reduction(self):
        """x[i].sum(dim=1) -- reduction over a gathered 3-D tensor's B dim."""
        x, i = self._xi3d(P=32)
        self._stage_and_e2e(lambda x, i: x[i].sum(dim=1), x, i, expect=GATHER_OP_SPEC)

    def test_gather_3d_two_indices_added(self):
        """x[i] + x[j] -- two independent 3-D gathers feeding a binary op."""
        A = 64
        x, i = self._xi3d(P=32, A=A)
        j = torch.randint(0, A, (32,), dtype=torch.int32).to("spyre")
        self.name_dims(j, {"P": 32})
        self._stage_and_e2e(lambda x, i, j: x[i] + x[j], x, i, j, expect=GATHER_OP_SPEC)
        self._assert_one_gather_fused_into_add(lambda x, i, j: x[i] + x[j], x, i, j)

    def _assert_one_gather_fused_into_add(self, kernel, *dev_args):
        """Two gathers feed an add: exactly one is fused into it, the other is
        a separate indirect identity copy (at most one indirect access per op)."""
        indirect = self.indirect_ops(kernel, *dev_args)
        self.assertEqual(sorted(indirect), sorted(["add", IDENTITY_OP]), indirect)

    def test_gather_used_twice_in_one_op(self):
        """g = x[i]; g * g -- one gather feeding both operands of a binary op
        must not be inlined twice (two indirect accesses in one op)."""
        x, i = self._xi(P=32)

        def kernel(x, i):
            g = x[i]
            return g * g

        self._stage_and_e2e(kernel, x, i, expect=GATHER_OP_SPEC)

    def test_gather_fused_into_reduction_over_data_dim(self):
        """x[i].sum(dim=1) reduces a data axis: the gather is fused into the
        reduction (one indirect `sum` op spec, no indirect identity copy)."""
        x, i = self._xi(P=32)
        self.check(lambda x, i: x[i].sum(dim=1), x, i, expect=GATHER_OP_SPEC, op="sum")

    def test_gather_not_fused_into_reduction_over_index_dim(self):
        """x[i].sum(dim=0) reduces the index axis. The backend cannot chunk an
        axis that is both indexed and reduced, so the gather stays a separate
        indirect identity copy."""
        x, i = self._xi(P=32)
        indirect = self.indirect_ops(lambda x, i: x[i].sum(dim=0), x, i)
        self.assertEqual(indirect, [IDENTITY_OP], indirect)

    def test_gather_two_value_tensors_added(self):
        """x[i] + y[j] -- two distinct value tensors: one gather is fused into
        the add, the other is materialized first."""
        M, N, P = 128, 256, 32
        x = self.to_spyre(torch.rand(M, N, dtype=torch.float16))
        y = self.to_spyre(torch.rand(M, N, dtype=torch.float16))
        i = torch.randint(0, M, (P,), dtype=torch.int32).to("spyre")
        j = torch.randint(0, M, (P,), dtype=torch.int32).to("spyre")
        self.name_dims(x, {"M": M, "N": N})
        self.name_dims(y, {"M": M, "N": N})
        self.name_dims(i, {"P": P})
        self.name_dims(j, {"P": P})
        kernel = lambda x, y, i, j: x[i] + y[j]  # noqa: E731
        self._stage_and_e2e(kernel, x, y, i, j, expect=GATHER_OP_SPEC)
        self._assert_one_gather_fused_into_add(kernel, x, y, i, j)

    def test_gather_fused_into_matmul_lhs_e2e(self):
        """x[i] @ w with the gather fused into the batchmatmul op spec. Runs the
        real backend and compares against CPU (reproduces the dbo-opt
        "no suitable dimension mapping" failure)."""
        x, i = self._xi(P=32)
        w = self.to_spyre(torch.rand(256, 64, dtype=torch.float16))
        self.name_dims(w, {"N": 256, "Q": 64})
        run_e2e(self, lambda x, i, w: x[i] @ w, x, i, w)

    def test_paged_kv(self):
        """Paged KV-cache gather: keys[slot_idxs] with 3D cache and 2D int64 slot index."""
        cache, H, Dh, B, Lk = 32768, 8, 128, 2, 256
        keys = self.to_spyre(torch.rand(cache, H, Dh, dtype=torch.float16))
        slot_idxs = torch.randint(0, cache, (B, Lk), dtype=torch.int64).to("spyre")
        self.name_dims(keys, {"cache": cache, "H": H, "Dh": Dh})
        self.name_dims(slot_idxs, {"B": B, "Lk": Lk})
        # Source row is H*Dh = 1024 elems = 16 sticks, so the indexed dim must be
        # relaid out to outermost or the gather reads only the first stick --
        # check() asserts that (assert_indirect_source_indexed_dim_outermost).
        self._stage_and_e2e(lambda k, i: k[i], keys, slot_idxs, expect=GATHER_OP_SPEC)

    def test_gather_dim1_broadcast_index(self):
        """logits.gather(1, pos.view(-1, 1, 1).expand(-1, 1, V)) -- #4840.

        Decode-step last-token extraction, logits[b, pos[b], :]. Inductor drops
        the expanded (stride-0) index dims, so the value is read at
        x[b, IndirectAccess(pos[b]), v]: the batch dim b drives the index load
        and also addresses the value directly.
        """
        B, T, V = 12, 4, 512
        x = self.to_spyre(torch.rand(B, T, V, dtype=torch.float16))
        pos = torch.randint(0, T, (B,), dtype=torch.int64).to("spyre")
        self.name_dims(x, {"B": B, "T": T, "V": V})
        self.name_dims(pos, {"B": B})

        def kernel(x, pos):
            idx = pos.view(-1, 1, 1).expand(-1, 1, x.shape[-1])
            return x.gather(1, idx).squeeze(1)

        self._stage_and_e2e(kernel, x, pos, expect=GATHER_OP_SPEC)

    def test_gather_dim0_broadcast_index(self):
        """x.gather(0, idx.expand(P, N)) with idx[P, 1] -- whole rows, no prefix."""
        M, N, P = 64, 256, 8
        x = self.to_spyre(torch.rand(M, N, dtype=torch.float16))
        idx = torch.randint(0, M, (P, 1), dtype=torch.int64).to("spyre")
        self.name_dims(x, {"M": M, "N": N})

        def kernel(x, idx):
            return x.gather(0, idx.expand(-1, x.shape[-1]))

        self._stage_and_e2e(kernel, x, idx, expect=GATHER_OP_SPEC)

    def test_gather_multistick_source_indexed_dim_outermost(self):
        """Gather whose source rows span several sticks: the source relayout must
        put the indexed dim outermost in the OpSpec device coordinates.

        cols=256 is 4 sticks per row, so this exercises the multi-stick striding
        that a 1-stick source cannot. Without the relayout the indexed dim sits
        behind the stick-count dim and the gather reads only the first stick of
        each row. check() asserts the indexed dim landed outermost.
        """
        x = self.to_spyre(torch.rand(20, 256, dtype=torch.float16))
        i = torch.tensor([0, 12, 3, 15, 7], dtype=torch.int32).to("spyre")
        self.name_dims(x, {"rows": 20, "cols": 256})
        self.name_dims(i, {"P": 5})
        self.check(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_gather_singlestick_source_indexed_dim_outermost(self):
        """Control for the multi-stick case: a source whose row is exactly one
        stick (cols=64). The indexed dim is already outermost, so the relayout is
        a no-op -- this asserts the pass does not disturb the common single-stick
        gather (the shape test_gather_1d covers) while still landing the indexed
        dim outermost (check() asserts it).
        """
        x = self.to_spyre(torch.rand(20, 64, dtype=torch.float16))
        i = torch.tensor([0, 12, 3, 15, 7], dtype=torch.int32).to("spyre")
        self.name_dims(x, {"rows": 20, "cols": 64})
        self.name_dims(i, {"P": 5})
        self.check(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_gather_after_reshape(self):
        """x.reshape(12, 256)[i] -- gather on a reshaped tensor."""
        x = self.to_spyre(torch.rand(3, 1024, dtype=torch.float16))
        i = torch.tensor((1, 2), dtype=torch.int32).to("spyre")
        self.name_dims(x, {"rows": 3, "cols": 1024})
        self.name_dims(i, {"P": 2})
        self._stage_and_e2e(
            lambda x, i: x.reshape(12, 256)[i], x, i, expect=GATHER_OP_SPEC
        )

    def test_gather_after_reshape_1d(self):
        """t.reshape(16, 256)[idx] -- gather on a 1D tensor reshaped to 2D (page table)."""
        t = self.to_spyre(torch.arange(4096, dtype=torch.float16))
        idx = torch.tensor((7, 3), dtype=torch.int32).to("spyre")
        self.name_dims(t, {"N": 4096})
        self.name_dims(idx, {"P": 2})
        self._stage_and_e2e(
            lambda t, i: t.reshape(16, 256)[i], t, idx, expect=GATHER_OP_SPEC
        )

    def test_gather_then_scalar_mul(self):
        """x[i] * 2.0 -- gather fused with a scalar binary op."""
        x, i = self._xi(P=32)
        self._stage_and_e2e(
            lambda x, i: x[i] * 2.0, x, i, expect=GATHER_OP_SPEC, op="mul"
        )

    def test_gather_then_scalar_add(self):
        """x[i] + 1.0 -- gather fused with a scalar add."""
        x, i = self._xi(P=32)
        self._stage_and_e2e(
            lambda x, i: x[i] + 1.0, x, i, expect=GATHER_OP_SPEC, op="add"
        )

    def test_gather_two_indices_added(self):
        """x[i] + x[j] -- two independent gathers feeding a binary op."""
        M, N, P = 128, 256, 32
        x = self.to_spyre(torch.rand(M, N, dtype=torch.float16))
        i = torch.randint(0, M, (P,), dtype=torch.int32).to("spyre")
        j = torch.randint(0, M, (P,), dtype=torch.int32).to("spyre")
        self.name_dims(x, {"M": M, "N": N})
        self.name_dims(i, {"P": P})
        self.name_dims(j, {"P": P})
        self._stage_and_e2e(lambda x, i, j: x[i] + x[j], x, i, j, expect=GATHER_OP_SPEC)
        self._assert_one_gather_fused_into_add(lambda x, i, j: x[i] + x[j], x, i, j)

    def test_gather_then_sum_reduction(self):
        """x[i].sum(dim=1) -- a reduction over gathered rows."""
        x, i = self._xi(P=32)
        self._stage_and_e2e(lambda x, i: x[i].sum(dim=1), x, i, expect=GATHER_OP_SPEC)

    def test_gather_after_producer_exp_2d(self):
        """x.exp()[i] -- 2D gather with producer layout rewrite."""
        M, N, P = 128, 256, 32
        x = self.to_spyre(torch.rand(M, N, dtype=torch.float16))
        i = torch.randint(0, M, (P,), dtype=torch.int32).to("spyre")
        self.name_dims(x, {"M": M, "N": N})
        self.name_dims(i, {"P": P})
        self._stage_and_e2e(
            lambda x, i: x.exp()[i], x, i, expect=GATHER_OP_SPEC, op="exp"
        )

    def test_gather_after_producer_exp_3d(self):
        """x.exp()[i] -- 3D gather with producer layout rewrite."""
        M, N, K, P = 64, 128, 64, 16
        x = self.to_spyre(torch.rand(M, N, K, dtype=torch.float16))
        i = torch.randint(0, M, (P,), dtype=torch.int32).to("spyre")
        self.name_dims(x, {"M": M, "N": N, "K": K})
        self.name_dims(i, {"P": P})
        self._stage_and_e2e(
            lambda x, i: x.exp()[i], x, i, expect=GATHER_OP_SPEC, op="exp"
        )

    def test_gather_after_producer_exp_4d(self):
        """x.exp()[i] -- 4D gather with producer layout rewrite."""
        M, N, K, L, P = 128, 4, 4, 64, 8
        x = self.to_spyre(torch.rand(M, N, K, L, dtype=torch.float16))
        i = torch.randint(0, M, (P,), dtype=torch.int32).to("spyre")
        self.name_dims(x, {"M": M, "N": N, "K": K, "L": L})
        self.name_dims(i, {"P": P})
        self._stage_and_e2e(
            lambda x, i: x.exp()[i], x, i, expect=GATHER_OP_SPEC, op="exp"
        )

    def test_gather_after_producer_exp_2d_index(self):
        """x.exp()[i] -- 2D value tensor with 2D index tensor."""
        M, N, P, Q = 128, 256, 16, 16
        x = self.to_spyre(torch.rand(M, N, dtype=torch.float16))
        i = torch.randint(0, M, (P, Q), dtype=torch.int32).to("spyre")
        self.name_dims(x, {"M": M, "N": N})
        self.name_dims(i, {"P": P, "Q": Q})
        self._stage_and_e2e(
            lambda x, i: x.exp()[i], x, i, expect=GATHER_OP_SPEC, op="exp"
        )

    def test_gather_after_complex_producer_ops(self):
        """x.abs().neg().exp()[i] -- gather with multiple producer ops fused."""
        M, N, P = 128, 256, 32
        x = self.to_spyre(torch.rand(M, N, dtype=torch.float16))
        i = torch.randint(0, M, (P,), dtype=torch.int32).to("spyre")
        self.name_dims(x, {"M": M, "N": N})
        self.name_dims(i, {"P": P})
        self._stage_and_e2e(
            lambda x, i: x.abs().neg().exp()[i], x, i, expect=GATHER_OP_SPEC, op="exp"
        )

    def test_gather_feeding_producer_of_gather_keeps_one_indirect_per_op(self):
        """x[j].exp()[i] -- two gathers around one pointwise op: one gather is
        fused with the exp, the other is a separate indirect identity copy."""
        M, N, P = 128, 256, 32
        x = self.to_spyre(torch.rand(M, N, dtype=torch.float16))
        i = torch.randint(0, P, (P,), dtype=torch.int32).to("spyre")
        j = torch.randint(0, M, (P,), dtype=torch.int32).to("spyre")
        self.name_dims(x, {"M": M, "N": N})
        self.name_dims(i, {"P": P})
        self.name_dims(j, {"P": P})
        kernel = lambda x, i, j: x[j].exp()[i]  # noqa: E731
        self._stage_and_e2e(kernel, x, i, j, expect=GATHER_OP_SPEC)
        indirect = self.indirect_ops(kernel, x, i, j)
        self.assertEqual(sorted(indirect), sorted(["exp", IDENTITY_OP]), indirect)

    def test_functional_embedding(self):
        """torch.nn.functional.embedding(idx, weight) -- like torch.embedding."""
        V, E, P = 256, 128, 32
        weight = self.to_spyre(torch.rand(V, E, dtype=torch.float16))
        idx = torch.randint(0, V, (P,), dtype=torch.int32).to("spyre")
        self.name_dims(weight, {"V": V, "E": E})
        self.name_dims(idx, {"P": P})
        self._stage_and_e2e(
            lambda i, w: torch.nn.functional.embedding(i, w),
            idx,
            weight,
            expect=GATHER_OP_SPEC,
        )

    # -- P=1 gather: comprehensive shape and rank coverage ----------------
    # Verify that a single-element index (P=1) compiles and produces correct
    # results across 2-D, 3-D, and 4-D value tensors with stick-aligned,
    # non-stick-aligned, small, and large shapes.

    # 2-D value tensor, P=1
    def test_single_idx_2d_stick_aligned(self):
        """P=1, 2-D value [64, 64] — both dims stick-aligned (1 stick per row)."""
        x, i = self._xi(P=1, M=64, N=64)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_single_idx_2d_non_stick_aligned(self):
        """P=1, 2-D value [67, 100] — non-stick-aligned row width."""
        x, i = self._xi(P=1, M=67, N=100)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_single_idx_2d_multistick_row(self):
        """P=1, 2-D value [128, 512] — 8 sticks per row."""
        x, i = self._xi(P=1, M=128, N=512)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_single_idx_2d_small(self):
        """P=1, 2-D value [8, 64] — small table, 1 stick per row."""
        x, i = self._xi(P=1, M=8, N=64)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_single_idx_2d_int64_index(self):
        """P=1, 2-D value, int64 index."""
        x, i = self._xi(P=1, dtype=torch.int64)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_single_idx_2d_with_exp(self):
        """P=1, 2-D value, fused exp."""
        x, i = self._xi(P=1)
        self._stage_and_e2e(
            lambda x, i: x[i].exp(), x, i, expect=GATHER_OP_SPEC, op="exp"
        )

    def test_single_idx_2d_with_tanh(self):
        """P=1, 2-D value, fused tanh."""
        x, i = self._xi(P=1)
        self._stage_and_e2e(
            lambda x, i: x[i].tanh(), x, i, expect=GATHER_OP_SPEC, op="tanh"
        )

    def test_single_idx_2d_embedding(self):
        """P=1, torch.embedding — single token lookup."""
        V, E = 256, 128
        weight = self.to_spyre(torch.rand(V, E, dtype=torch.float16))
        idx = torch.randint(0, V, (1,), dtype=torch.int32).to("spyre")
        self.name_dims(weight, {"V": V, "E": E})
        self.name_dims(idx, {"P": 1})
        self._stage_and_e2e(
            lambda w, i: torch.embedding(w, i), weight, idx, expect=GATHER_OP_SPEC
        )

    def test_single_idx_2d_index_select(self):
        """P=1, torch.index_select, 2-D value."""
        x, i = self._xi(P=1)
        self._stage_and_e2e(
            lambda x, i: torch.index_select(x, 0, i), x, i, expect=GATHER_OP_SPEC
        )

    # 3-D value tensor, P=1
    def test_single_idx_3d_stick_aligned(self):
        """P=1, 3-D value [32, 4, 128] — C stick-aligned (2 sticks per row)."""
        x, i = self._xi3d(P=1, A=32, B=4, C=128)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_single_idx_3d_non_stick_aligned(self):
        """P=1, 3-D value [32, 4, 100] — C not stick-aligned."""
        x, i = self._xi3d(P=1, A=32, B=4, C=100)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_single_idx_3d_small(self):
        """P=1, 3-D value [8, 2, 64] — small A and B, single-stick C."""
        x, i = self._xi3d(P=1, A=8, B=2, C=64)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_single_idx_3d_large(self):
        """P=1, 3-D value [64, 16, 256] — large, 4 sticks per C."""
        x, i = self._xi3d(P=1, A=64, B=16, C=256)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_single_idx_3d_non_power_of_two(self):
        """P=1, 3-D value [48, 6, 96] — non-power-of-two dims."""
        x, i = self._xi3d(P=1, A=48, B=6, C=96)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_single_idx_3d_int64_index(self):
        """P=1, 3-D value, int64 index."""
        x, i = self._xi3d(P=1, dtype=torch.int64)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_single_idx_3d_with_exp(self):
        """P=1, 3-D value, fused exp."""
        x, i = self._xi3d(P=1)
        self._stage_and_e2e(
            lambda x, i: x[i].exp(), x, i, expect=GATHER_OP_SPEC, op="exp"
        )

    def test_single_idx_3d_with_tanh(self):
        """P=1, 3-D value, fused tanh."""
        x, i = self._xi3d(P=1)
        self._stage_and_e2e(
            lambda x, i: x[i].tanh(), x, i, expect=GATHER_OP_SPEC, op="tanh"
        )

    def test_single_idx_3d_index_select(self):
        """P=1, torch.index_select, 3-D value."""
        x, i = self._xi3d(P=1)
        self._stage_and_e2e(
            lambda x, i: torch.index_select(x, 0, i), x, i, expect=GATHER_OP_SPEC
        )

    def test_single_idx_3d_chained_unary(self):
        """P=1, 3-D value, chained exp+tanh fused after gather."""
        x, i = self._xi3d(P=1)
        self._stage_and_e2e(lambda x, i: x[i].exp().tanh(), x, i, expect=GATHER_OP_SPEC)

    def test_single_idx_3d_scalar_add(self):
        """P=1, 3-D value, scalar add fused after gather."""
        x, i = self._xi3d(P=1)
        self._stage_and_e2e(
            lambda x, i: x[i] + 1.0, x, i, expect=GATHER_OP_SPEC, op="add"
        )

    # 4-D value tensor, P=1
    def test_single_idx_4d_stick_aligned(self):
        """P=1, 4-D value [8, 4, 8, 64] — D stick-aligned (1 stick per row)."""
        x, i = self._xi4d(P=1, A=8, B=4, C=8, D=64)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_single_idx_4d_non_stick_aligned(self):
        """P=1, 4-D value [8, 4, 8, 100] — D not stick-aligned."""
        x, i = self._xi4d(P=1, A=8, B=4, C=8, D=100)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_single_idx_4d_multistick_row(self):
        """P=1, 4-D value [8, 4, 4, 128] — D spans 2 sticks per row."""
        x, i = self._xi4d(P=1, A=8, B=4, C=4, D=128)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_single_idx_4d_small(self):
        """P=1, 4-D value [4, 2, 2, 64] — small inner dims."""
        x, i = self._xi4d(P=1, A=4, B=2, C=2, D=64)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_single_idx_4d_int64_index(self):
        """P=1, 4-D value, int64 index."""
        x, i = self._xi4d(P=1, dtype=torch.int64)
        self._stage_and_e2e(lambda x, i: x[i], x, i, expect=GATHER_OP_SPEC)

    def test_single_idx_4d_with_exp(self):
        """P=1, 4-D value, fused exp."""
        x, i = self._xi4d(P=1)
        self._stage_and_e2e(
            lambda x, i: x[i].exp(), x, i, expect=GATHER_OP_SPEC, op="exp"
        )

    def test_single_idx_4d_with_tanh(self):
        """P=1, 4-D value, fused tanh."""
        x, i = self._xi4d(P=1)
        self._stage_and_e2e(
            lambda x, i: x[i].tanh(), x, i, expect=GATHER_OP_SPEC, op="tanh"
        )

    def test_single_idx_4d_index_select(self):
        """P=1, torch.index_select, 4-D value."""
        x, i = self._xi4d(P=1)
        self._stage_and_e2e(
            lambda x, i: torch.index_select(x, 0, i), x, i, expect=GATHER_OP_SPEC
        )

    def test_single_idx_4d_scalar_mul(self):
        """P=1, 4-D value, scalar multiply fused after gather."""
        x, i = self._xi4d(P=1)
        self._stage_and_e2e(
            lambda x, i: x[i] * 2.0, x, i, expect=GATHER_OP_SPEC, op="mul"
        )

    # P=1 embedding API variants
    def test_single_idx_embedding_large_vocab(self):
        """P=1, torch.embedding, large vocab (V=4096) with a multi-stick embedding dim."""
        V, E = 4096, 512
        weight = self.to_spyre(torch.rand(V, E, dtype=torch.float16))
        idx = torch.randint(0, V, (1,), dtype=torch.int32).to("spyre")
        self.name_dims(weight, {"V": V, "E": E})
        self.name_dims(idx, {"P": 1})
        self._stage_and_e2e(
            lambda w, i: torch.embedding(w, i), weight, idx, expect=GATHER_OP_SPEC
        )

    def test_single_idx_embedding_non_aligned_dim(self):
        """P=1, torch.embedding, embedding dim not stick-aligned (E=100)."""
        V, E = 256, 100
        weight = self.to_spyre(torch.rand(V, E, dtype=torch.float16))
        idx = torch.randint(0, V, (1,), dtype=torch.int32).to("spyre")
        self.name_dims(weight, {"V": V, "E": E})
        self.name_dims(idx, {"P": 1})
        self._stage_and_e2e(
            lambda w, i: torch.embedding(w, i), weight, idx, expect=GATHER_OP_SPEC
        )

    def test_single_idx_embedding_int64(self):
        """P=1, torch.embedding, int64 index — typical token id dtype."""
        V, E = 256, 128
        weight = self.to_spyre(torch.rand(V, E, dtype=torch.float16))
        idx = torch.randint(0, V, (1,), dtype=torch.int64).to("spyre")
        self.name_dims(weight, {"V": V, "E": E})
        self.name_dims(idx, {"P": 1})
        self._stage_and_e2e(
            lambda w, i: torch.embedding(w, i), weight, idx, expect=GATHER_OP_SPEC
        )

    def test_single_idx_functional_embedding(self):
        """P=1, torch.nn.functional.embedding — single token."""
        V, E = 256, 128
        weight = self.to_spyre(torch.rand(V, E, dtype=torch.float16))
        idx = torch.randint(0, V, (1,), dtype=torch.int32).to("spyre")
        self.name_dims(weight, {"V": V, "E": E})
        self.name_dims(idx, {"P": 1})
        self._stage_and_e2e(
            lambda i, w: torch.nn.functional.embedding(i, w),
            idx,
            weight,
            expect=GATHER_OP_SPEC,
        )

    # -- negative / control scenarios -------------------------------------
    def test_direct_access_control(self):
        """x.exp() (no indexing): direct op spec, no IndirectAccess, no named
        index arg, and not flagged by detection."""
        M, N = 128, 256
        x = self.to_spyre(torch.rand(M, N, dtype=torch.float16))
        self.name_dims(x, {"M": M, "N": N})
        # x.exp() is a supported direct op, not an indirect gather.
        r = self._stage_and_e2e(
            lambda x: x.exp(),
            x,
            expect=DIRECT_OP_SPEC,
            op="exp",
            detected=False,
        )
        self.assertFalse(any(op_spec_has_indirect_access(s) for s in r.op_specs))
        self.assertFalse(
            any(a.name is not None for s in r.op_specs for a in s.args),
            "direct access should have no named index arg",
        )

    def test_unsupported_unary_after_gather_falls_back_to_cpu(self):
        """x[i].sin(): sin has no Spyre lowering so it falls back to CPU.
        The gather still compiles (GATHER_OP_SPEC) and 'sin' is not a Spyre op.
        The Spyre-side gather must still lower to a valid indirect SDSC bundle."""
        x, i = self._xi(P=32)
        with capture_op_specs() as captured:
            torch.compile(lambda x, i: x[i].sin())(x, i)
        op_specs = flatten_op_specs(captured)
        self.assertTrue(any(op_spec_has_indirect_input(s) for s in op_specs))
        self.assertNotIn("sin", [s.op for s in op_specs])
        self.assert_indirect_source_indexed_dim_outermost(op_specs)
        self.assert_indirect_sdsc_fields(bundle_jsons_from_captured(captured), "gather")
        run_e2e(self, lambda x, i: x[i].sin(), x, i)

    # -- SDSC generation field checks (one compile, all fields) -----------
    def _gen_sdsc(self):
        x, i = self._xi(P=3, two_d=True)
        return generate_sdsc_jsons(lambda x, i: x[i].exp(), x, i)

    def test_gather_sdsc_fields(self):
        """Real SDSC generation for x[i].exp(): checks structure, indirect encoding,
        index-tensor HBM-only, wordLength, dsName, node fields, and cross-links.
        """
        jsons = self._gen_sdsc()
        self.assertTrue(jsons, "no SDSC JSON files generated")
        for fname, top in jsons.items():
            self.assertTrue(fname.endswith(".json"))
            self.assertEqual(len(top), 1, "expected one top-level operation key")
            self.assertRegex(next(iter(top)), r"^\d+_.+")

        index_nodes, value_nodes = [], []
        for opfunc, body in iter_sdsc_op_bodies(jsons):
            for field in (
                "N_",
                "scheduleTree_",
                "labeledDs_",
                "computeOp_",
                "numCoresUsed_",
            ):
                self.assertIn(field, body, f"{opfunc} missing field: {field}")
            self.assertEqual(len(body["labeledDs_"]), len(body["scheduleTree_"]))
            self.assertGreaterEqual(body["numCoresUsed_"], 1)
            self.assertLessEqual(body["numCoresUsed_"], 32)
            cop = body["computeOp_"][0]
            self.assertTrue(cop["opFuncName"])
            self.assertIsInstance(cop["inputLabeledDs"], list)
            self.assertTrue(cop["outputLabeledDs"], "output label missing")

            idx_ldsidx = {
                node["ldsIdx_"]
                for node in body["scheduleTree_"]
                if node.get("indirectAllocType_") == "index_tensor"
            }
            for lds in body["labeledDs_"]:
                for key in (
                    "ldsIdx_",
                    "dsName_",
                    "dsType_",
                    "dataFormat_",
                    "wordLength",
                    "memOrg_",
                ):
                    self.assertIn(key, lds)
                self.assertIsInstance(lds["dsName_"], str)
                self.assertIsInstance(lds["dataFormat_"], str)
                self.assertEqual(lds["dsName_"], f"Tensor{lds['ldsIdx_']}")
                if lds["ldsIdx_"] in idx_ldsidx:
                    self.assertIn("hbm", lds["memOrg_"])
                    self.assertNotIn("lx", lds["memOrg_"], "index must be HBM only")
                    self.assertEqual(
                        lds["wordLength"], 4, "index int32 -> wordLength 4"
                    )
                else:
                    self.assertEqual(lds["wordLength"], 2, "value fp16 -> wordLength 2")

            index_nodes += [
                n
                for n in body["scheduleTree_"]
                if n.get("indirectAllocType_") == "index_tensor"
            ]
            value_nodes += [
                n
                for n in body["scheduleTree_"]
                if n.get("indirectAllocType_") == "value_tensor"
            ]

        for node in iter_schedule_tree_nodes(jsons):
            self.assertEqual(node["nodeType_"], "allocate")
            self.assertTrue(node["name_"].startswith("allocate-Tensor"))
            self.assertIn(node["component_"], ("hbm", "lx"))
            self.assertIn(
                node["indirectAllocType_"],
                ("index_tensor", "value_tensor", "no_indirection"),
            )

        self.assertTrue(index_nodes, "no index_tensor nodes found")
        self.assertTrue(value_nodes, "no value_tensor nodes found")
        for n in index_nodes:
            self.assertEqual(n.get("indexTensorType_"), "index")
            self.assertIn("relatedIndirectAccessAlloc_", n)
            related = n.get("relatedIndirectAccessAlloc_")
            if related is not None:
                self.assertRegex(related, r"^allocate-Tensor\d+_hbm$")

    # -- SDSC handoff -----------------------------------------------------
    def test_gather_sdsc_handoff(self):
        """sdsc is invoked with an 'sdsc'-named kernel and a non-empty, fully
        implemented spec list carrying a real OpSpec."""
        x, i = self._xi(P=3, two_d=True)
        with capture_sdsc_calls() as calls:
            torch.compile(lambda x, i: x[i].exp())(x, i)

        self.assertTrue(calls, "sdsc was never called")
        for kernel_name, specs in calls:
            self.assertIsInstance(kernel_name, str)
            self.assertTrue(kernel_name, "kernel name is empty")
            self.assertTrue(specs, "spec list is empty")
            self.assertIsNone(
                find_unimplemented(specs),
                "supported gather should not contain an UnimplementedOp",
            )
        self.assertTrue(
            any("sdsc" in name.lower() for name, _ in calls),
            f"expected an 'sdsc'-named kernel; got {[n for n, _ in calls]}",
        )
        all_specs = flatten_op_specs([[s for _, specs in calls for s in specs]])
        self.assertTrue(all_specs)

    def test_python_bundle_generation_succeeds(self):
        """Real generate_bundle runs end-to-end with the backend mocked.

        All hardware/toolchain touchpoints are stubbed so no device is needed:
        subprocess.run (the backend-compiler step that produces
        spyreCodeDir), launch_jobplan (device execution), and
        prepare_kernel (reads spyreCodeDir; only invoked when DUMP_SPYRE_CODE is
        set). Stubbing prepare_kernel + launch_jobplan exercises the
        DUMP_SPYRE_CODE=1 code path harmlessly, so the test passes whether or not
        a developer has DUMP_SPYRE_CODE exported.
        """
        # Mock targets to disable actual kernel execution on device.
        # launch_jobplan and prepare_kernel are only used on the DUMP_SPYRE_CODE
        # path; stubbing them keeps this test hermetic whether or not a developer
        # has DUMP_SPYRE_CODE exported.
        kr = "torch_spyre.execution.kernel_runner"
        x, i = self._xi(P=3, two_d=True)
        with (
            mock_backend_compiler(),
            patch(f"{kr}.launch_jobplan"),
            patch(f"{kr}.prepare_kernel"),
        ):
            result = torch.compile(lambda x, i: x[i].exp())(x, i)
        self.assertIsNotNone(result, "gather compile returned nothing")

    def test_gather_multiple_indices_same_kernel(self):
        """Test x[i] + y[i] - multiple gathers with same index in one kernel.

        Verifies that when multiple gather operations use the same index tensor
        in the same kernel, each operation correctly gets only the index tensors
        it needs, not all indirect tensors in the kernel (regression test for
        kernel-level indirect_vars carryover bug).
        """
        x, i = self._xi(P=3, two_d=True, dtype=torch.int64)
        y = torch.randn_like(x)

        def kernel(x, y, i):
            return x[i] + y[i]

        self._stage_and_e2e(kernel, x, y, i, expect=GATHER_OP_SPEC)

    def test_gather_different_indices_same_kernel(self):
        """Test x[i] + y[j] - multiple gathers with different indices in one kernel.

        Verifies that when multiple gather operations use different index tensors
        in the same kernel, each operation gets the correct index tensor without
        cross-contamination from other gathers.
        """
        x, i = self._xi(P=3, two_d=True, dtype=torch.int64, M=128, N=256)
        y, j = self._xi(P=3, two_d=True, dtype=torch.int64, M=100, N=256)

        def kernel(x, y, i, j):
            return x[i] + y[j]

        self._stage_and_e2e(kernel, x, y, i, j, expect=GATHER_OP_SPEC)


# Op-behaviour scenarios run once at the default 32 cores. They classify / lower
# / run each op and do not depend on the core count, so sweeping all ~90 of them
# across every SENCORES value added little coverage for a 7x test-count blowup.
register_multicore_variants(_GatherScenarios, "TestGather", globals(), counts=(32,))


class _GatherMulticoreScenarios:
    """Gather scenarios whose BEHAVIOUR depends on the core count -- swept across
    SENCORES, unlike the op-behaviour scenarios above (which run once at 32). The
    work-division split-map tests assert core_split at each count; the cross-core
    test checks shared-table correctness under a real multi-core split; and
    test_moe changes its shape by core count. See MULTICORE_SENCORES."""

    to_spyre = staticmethod(plain_to_spyre)

    def test_moe(self):
        """MoE expert selection: expert_w[expert_ids] with 3D weights and 2D int64 index."""
        from torch_spyre._inductor import config

        E, D, B, S = 8, 512, 2, 128
        # 512 MB unsplit output overflows the 256 MB single-core span; shrink it
        # only for SENCORES=1 and 2, where the output cannot be split across cores.
        # TODO : Set one large size for all cores when span reduction is handled.
        F = 2048 if config.sencores >= 3 else 512
        expert_w = self.to_spyre(torch.rand(E, D, F, dtype=torch.float16))
        expert_ids = torch.randint(0, E, (B, S), dtype=torch.int64).to("spyre")
        self.name_dims(expert_w, {"E": E, "D": D, "F": F})
        self.name_dims(expert_ids, {"B": B, "S": S})
        self._stage_and_e2e(
            lambda w, i: w[i], expert_w, expert_ids, expect=GATHER_OP_SPEC
        )

    def test_embedding_large_vocab_table_no_span_overflow(self):
        """Vocab-scale table (V=262144, E=2816, ~1.4 GB): would overflow the
        256 MB span limit if the indirectly-accessed vocab dim was used in full.
        full, but that dim is never actually resident per-core."""
        V, E = 262144, 2816
        eps = get_elem_in_stick(torch.float16)
        stick_count = (E + eps - 1) // eps
        stl = SpyreTensorLayout(
            device_size=[V, stick_count, eps],
            stride_map=[E, eps, 1],
            device_dtype=get_device_dtype(torch.float16),
            valid_elements={(0,): V, (1, 2): E},
        )
        table = torch.rand(V, E, dtype=torch.float16).to("spyre", device_layout=stl)
        token_ids = torch.randint(0, V, (2, 128), dtype=torch.int64).to("spyre")
        self.name_dims(table, {"V": V, "E": E})
        self.name_dims(token_ids, {"B": 2, "S": 128})
        self._stage_and_e2e(lambda t, i: t[i], table, token_ids, expect=GATHER_OP_SPEC)

    # -- Work-division scenarios -----------------------------------------
    # Swept across SENCORES, so each TestGatherMulticore_cores{N} variant
    # checks the split map that N produces. The invariant for out = x[i]: the
    # planner must split the index dim (c0) and never the value-table data dim
    # (c1 = K) -- splitting K makes every core read address 0 of the shared
    # table, silently returning wrong results. Shapes are chosen so the planner
    # *would* prefer K (its largest output-coordinate dim) if the guard were
    # absent. An index of fewer sticks than cores is laid out one entry per stick
    # first, so c0 splits per entry; a longer one splits in whole sticks, and a
    # partial last stick stays unsplit, since the last core would read the index's
    # padding lanes as rows (expected_gather_entry_split). c1 always stays unsplit.
    #
    # After the work-division check each scenario runs through the shared
    # _stage_and_e2e path (fresh inputs, since run_and_get_code has already
    # executed the split-map compile) -- the same capture-path stage checks +
    # e2e leg every other gather scenario uses -- so the selected mapping is
    # exercised end-to-end. (Skipped at sencores=1 -- nothing to divide.)

    @staticmethod
    def _gather_fn(table, idx):
        return table[idx]

    def test_work_division_index_split_full(self):
        """Index dim has 32 sticks (Q=1024): it would split a full 32 ways, but
        the indirect uint32 address cap (INDIRECT_ACCESS_MAX_CORES) holds it to
        16-way at SENCORES=32 while K=64 stays unsplit -- verifying the split map
        and that the cap keeps a full-scale index off the 32-way path the backend
        rejects (a per-core address past 4 GB overflows uint32)."""

        def make():
            x = torch.rand(128, 64, 1024, dtype=torch.float16).to("spyre")
            i = (torch.arange(1024) % 128).int().to("spyre")
            return x, i

        fn = self._gather_fn
        _, source_codes = run_and_get_code(torch.compile(fn, dynamic=False), *make())
        self.assert_gather_entry_split(source_codes[0], index_size=1024, data_size=64)
        self._stage_and_e2e(fn, *make(), expect=GATHER_OP_SPEC)

    def test_work_division_index_split_capped(self):
        """Index dim has only 8 sticks (Q=256): up to 8 cores it splits in whole
        sticks; with more cores the index is spread one entry per stick and splits
        per entry. It must never spill onto the forbidden K dim."""

        def make():
            x = torch.rand(128, 64, 256, dtype=torch.float16).to("spyre")
            i = (torch.arange(256) % 128).int().to("spyre")
            return x, i

        fn = self._gather_fn
        _, source_codes = run_and_get_code(torch.compile(fn, dynamic=False), *make())
        self.assert_gather_entry_split(source_codes[0], index_size=256, data_size=64)
        self._stage_and_e2e(fn, *make(), expect=GATHER_OP_SPEC)

    def test_work_division_one_stick_index_splits_per_entry(self):
        """A one-stick index (Q=32) is spread one entry per stick, so the gather
        splits per entry instead of running on one core. A gather inside a loop that
        cannot be divided cannot keep its output in LX either, so this decides
        whether a loop re-reads it from HBM on every trip."""

        def make():
            x = torch.rand(128, 64, 256, dtype=torch.float16).to("spyre")
            i = (torch.arange(32) * 7 % 128).int().to("spyre")
            return x, i

        fn = self._gather_fn
        _, source_codes = run_and_get_code(torch.compile(fn, dynamic=False), *make())
        self.assert_gather_entry_split(source_codes[0], index_size=32, data_size=64)
        self._stage_and_e2e(fn, *make(), expect=GATHER_OP_SPEC)

    def test_work_division_prime_index_is_not_spread(self):
        """A prime entry count (Q=37) has no divisor but 1 within any core count, so
        spreading its index would add no core: the index gets no relayout copy, and
        the partial-stick entry dim stays on one core."""
        from torch_spyre._inductor import enforce_indirect_access_layout as eial

        def make():
            x = torch.rand(128, 64, 256, dtype=torch.float16).to("spyre")
            i = (torch.arange(37) * 7 % 128).int().to("spyre")
            return x, i

        fn = self._gather_fn
        with patch.object(
            eial, "_insert_relayout_copy", wraps=eial._insert_relayout_copy
        ) as relayout:
            _, source_codes = run_and_get_code(
                torch.compile(fn, dynamic=False), *make()
            )
        # The value table may be relaid out too; only the index is int32.
        index_copies = [
            c.args[2].get_name()
            for c in relayout.call_args_list
            if c.args[2].get_dtype() == torch.int32
        ]
        self.assertEqual(index_copies, [], "the 37-entry index must not be spread")
        self.assert_entry_dim_unsplit(source_codes[0], index_size=37, data_size=64)
        self._stage_and_e2e(fn, *make(), expect=GATHER_OP_SPEC)

    def test_work_division_unaligned_data_dim(self):
        """An unaligned value-table data dim (K=48, not divisible by any core
        count) stays unsplit at every SENCORES."""

        def make():
            x = torch.rand(128, 48, 256, dtype=torch.float16).to("spyre")
            i = (torch.arange(256) % 128).int().to("spyre")
            return x, i

        fn = self._gather_fn
        _, source_codes = run_and_get_code(torch.compile(fn, dynamic=False), *make())
        self.assert_gather_entry_split(source_codes[0], index_size=256, data_size=48)
        self._stage_and_e2e(fn, *make(), expect=GATHER_OP_SPEC)

    # -- stick-aligned vs partial-last-stick index-entry counts -----------
    # The index-entry dim is the index tensor's stick dim, so an aligned count
    # can split in whole 32-entry sticks. A partial last stick is padded during
    # restickify and must stay unsplit. SuperDSC historically forced that split
    # to one only after wrapper emission; the planning constraint now makes the
    # wrapper and the executed mapping agree.

    def test_work_division_index_split_aligned_six_sticks(self):
        """Stick-aligned index with exactly 6 sticks (P=192): a non-power-of-two
        stick count, so up to 6 cores the split is the largest divisor of 6 that
        fits the core count -- 6 at SENCORES=6, 3 at 4 cores, 2 at 2 -- exercising
        the SENCORES=6 case; with more cores the index is spread and splits per
        entry. Complements the 8- and 32-stick aligned cases.
        """

        def make():
            x = torch.rand(128, 64, 256, dtype=torch.float16).to("spyre")
            i = (torch.arange(192) % 128).int().to("spyre")
            return x, i

        fn = self._gather_fn
        _, source_codes = run_and_get_code(torch.compile(fn, dynamic=False), *make())
        self.assert_gather_entry_split(source_codes[0], index_size=192, data_size=64)
        self._stage_and_e2e(fn, *make(), expect=GATHER_OP_SPEC)

    def test_work_division_index_split_partial_stick(self):
        """Non-stick-aligned index (P=40 = one full stick + a partial second): at
        two cores the entry dim stays on one core; with more, the index is spread
        one entry per stick, so the entry dim splits per entry and no core reads a
        padding lane. The e2e leg checks the result under that split."""

        def make():
            x = torch.rand(128, 64, 256, dtype=torch.float16).to("spyre")
            i = (torch.arange(40) % 128).int().to("spyre")
            return x, i

        fn = self._gather_fn
        _, source_codes = run_and_get_code(torch.compile(fn, dynamic=False), *make())
        self.assert_gather_entry_split(source_codes[0], index_size=40, data_size=64)
        self._stage_and_e2e(fn, *make(), expect=GATHER_OP_SPEC)

    def test_work_division_index_split_partial_stick_mid(self):
        """A larger partial-stick index (P=250, 8 sticks) stays unsplit up to 8
        cores and is spread, splitting per entry, beyond."""

        def make():
            x = torch.rand(128, 64, 256, dtype=torch.float16).to("spyre")
            i = (torch.arange(250) % 128).int().to("spyre")
            return x, i

        fn = self._gather_fn
        _, source_codes = run_and_get_code(torch.compile(fn, dynamic=False), *make())
        self.assert_gather_entry_split(source_codes[0], index_size=250, data_size=64)
        self._stage_and_e2e(fn, *make(), expect=GATHER_OP_SPEC)

    def test_work_division_index_split_partial_stick_full(self):
        """A full-scale partial-stick index (P=1000, 32 sticks) is never spread at
        up to 32 cores, so it stays unsplit."""

        def make():
            x = torch.rand(128, 64, 256, dtype=torch.float16).to("spyre")
            i = (torch.arange(1000) % 128).int().to("spyre")
            return x, i

        fn = self._gather_fn
        _, source_codes = run_and_get_code(torch.compile(fn, dynamic=False), *make())
        self.assert_gather_entry_split(source_codes[0], index_size=1000, data_size=64)
        self._stage_and_e2e(fn, *make(), expect=GATHER_OP_SPEC)

    def test_work_division_partial_stick_unsplit_by_indirect_rule(self):
        """The indirect-access rule alone keeps a partial-stick entry dim unsplit.

        The planner sees a gather's only direct input, the index, whose stick dim
        differs from the output's, so the restickify-padding rule also blocks the
        dim. With that rule disabled the entry dim must still stay on one core. The
        index is not spread here, which would leave no partial stick to guard.
        """

        def make():
            x = torch.rand(128, 64, 256, dtype=torch.float16).to("spyre")
            i = (torch.arange(40) % 128).int().to("spyre")
            return x, i

        no_restickify_rule = patch(
            "torch_spyre._inductor.work_division_constraints."
            "restickify_padding_blocked_vars",
            return_value=ConstraintResult(),
        )
        no_spread = patch(
            "torch_spyre._inductor.enforce_indirect_access_layout."
            "_spread_small_gather_index",
            side_effect=lambda graph, op: op,
        )
        with no_restickify_rule, no_spread:
            _, source_codes = run_and_get_code(
                torch.compile(self._gather_fn, dynamic=False), *make()
            )
        self.assert_entry_dim_unsplit(source_codes[0], index_size=40, data_size=64)

    # -- index padding: lanes past the index length are never dereferenced --
    def _gather_with_index_padding(self, dtype, pad):
        """A partial-stick index whose padding lanes hold ``pad`` gathers exactly.

        The index is the first 67 entries of a 96-entry device tensor, so its
        third stick holds 29 padding lanes set to ``pad``. A gather that iterated
        the whole last index stick would take them as table rows and, for an
        invalid row, fault the card. The table values are exact in DLFloat16,
        so the result is compared exactly.
        """
        n, cols = 67, 64
        table = (torch.arange(n * cols) % 251).to(dtype).reshape(n, cols)
        logical = torch.arange(n - 1, -1, -1, dtype=torch.int32)
        padded = torch.cat([logical, torch.full((96 - n,), pad, dtype=torch.int32)])
        fn = torch.compile(lambda t, i: torch.index_select(t, 0, i[:n]), dynamic=False)
        got = fn(table.to("spyre"), padded.to("spyre")).cpu()
        torch.testing.assert_close(got, table[logical.long()], atol=0, rtol=0)

    def test_gather_index_padding_negative_fp16(self):
        self._gather_with_index_padding(torch.float16, -1)

    def test_gather_index_padding_past_table_fp16(self):
        self._gather_with_index_padding(torch.float16, 1000)

    def test_gather_index_padding_negative_fp32(self):
        self._gather_with_index_padding(torch.float32, -1)

    def test_gather_index_padding_past_table_fp32(self):
        self._gather_with_index_padding(torch.float32, 1000)

    # -- partial-stick gather output: same layout as a fresh tensor --------
    def _gather_feeds_graph_compiled_on_fresh_tensor(self, entries):
        """A partial-stick gather output reuses a graph compiled on a fresh tensor.

        The consumer is compiled first on a fresh tensor of the output's shape,
        as a decoder block is during warmup. The Dynamo layout guard compares
        whole device layouts, so a gather output padded past its entry count
        recompiles the consumer. The table is two sticks wide, so an output whose
        layout does not describe its allocation reads the second stick column
        from the wrong addresses.
        """
        cols = 128
        table = torch.rand(300, cols, dtype=torch.float16).to("spyre")
        rows = torch.randint(0, 300, (entries,), dtype=torch.int32)
        expected = table.cpu()[rows.long()]
        gather = torch.compile(lambda t, i: torch.index_select(t, 0, i), dynamic=False)
        consumer = torch.compile(lambda hidden: hidden * 2.0, dynamic=False)
        with fresh_cache():
            gathered = gather(table, rows.to("spyre"))
            consumer(torch.zeros(entries, cols, dtype=torch.float16).to("spyre"))
            counters.clear()
            doubled = consumer(gathered)
        self.assertEqual(
            counters["stats"]["unique_graphs"],
            0,
            "the consumer recompiled for the gather output's layout",
        )
        torch.testing.assert_close(gathered.cpu(), expected, atol=0, rtol=0)
        torch.testing.assert_close(doubled.cpu(), expected * 2.0, atol=0, rtol=0)

    def test_gather_one_partial_stick_feeds_graph_compiled_on_fresh_tensor(self):
        """P=4: a single partial index stick, as in a small decode bucket."""
        self._gather_feeds_graph_compiled_on_fresh_tensor(4)

    def test_gather_partial_last_stick_feeds_graph_compiled_on_fresh_tensor(self):
        """P=40: one full index stick plus a partial second."""
        self._gather_feeds_graph_compiled_on_fresh_tensor(40)

    # -- shared value table: cross-core read correctness ------------------
    def test_gather_cross_core_shared_value(self):
        """Every output row gathers a value row in a DIFFERENT core's work slice,
        and must still be correct -- the value table is shared, not partitioned.

        The table is row-identifying (weight[r, :] == r, exact in fp16 for
        r < 2048), and the index maps output row i -> value row (i + V/2) % V:
        always a half-table hop, so under any multi-core split the fetched row
        belongs to another core's slice. The gather must match the CPU reference
        exactly -- if the shared value tensor's per-core base
        ever drifted with the work-division slice, a core would read a shifted
        row and diverge. Runs at 32 cores, where the indirect uint32 address cap
        holds the split to 16-way (still cross-core: a V/2 hop lands 8 cores
        away), exercising the shared-table property at a real multicore split.
        """
        V, E = 1024, 128
        weight = self.to_spyre(
            torch.arange(V, dtype=torch.float16).unsqueeze(1).repeat(1, E)
        )
        idx = ((torch.arange(V) + V // 2) % V).to(torch.int32).to("spyre")
        self.name_dims(weight, {"V": V, "E": E})
        self.name_dims(idx, {"P": V})
        self._stage_and_e2e(
            lambda w, i: torch.embedding(w, i),
            weight,
            idx,
            expect=GATHER_OP_SPEC,
        )


# Scenarios whose BEHAVIOUR varies with the core count -- the work-division
# split-map tests, the cross-core correctness test, and test_moe (core-dependent
# shape) -- are swept across all SENCORES values.
register_multicore_variants(_GatherMulticoreScenarios, "TestGatherMulticore", globals())


# ---------------------------------------------------------------------------
# Registered through register_multicore_variants with a single count (32,) — so
# it is a runtime-generated TestCase like the TestGather_cores* classes rather
# than a literal class def. Pinned to sencores=32 because that is the only count
# that exercises all 32 partial-stick buckets
# ---------------------------------------------------------------------------
class _EmbeddingAllIndexBucketsScenario:
    """torch.embedding over every partial-stick index-stick count at sencores=32.

    The index is int32 (32 entries/stick), so ceil(N/32) is the number of index
    sticks. For each count s:
      N = s*32 - offset  (offset ∈ [1,31] seeded from s)
      → N is non-stick-aligned, so the entry dim stays on one core
      → classified as GATHER_OP_SPEC, then validated end-to-end on the backend.
    """

    _A = 30000  # TODO : Increase the size when span reduction is handled.
    _STICK = 4096

    @staticmethod
    def _embedding_fn(weight, input_ids):
        return torch.embedding(weight, input_ids)

    def _make(self, N):
        weight = torch.rand(self._A, self._STICK, dtype=torch.float16).to("spyre")
        input_ids = (torch.arange(N) % self._A).int().to("spyre")
        return weight, input_ids

    @staticmethod
    def _n_for_index_sticks(sticks: int) -> int:
        """Non-stick-aligned N spanning `sticks` index sticks: N = sticks*32 - offset."""
        rng = torch.Generator()
        rng.manual_seed(sticks)
        offset = int(torch.randint(1, 32, (1,), generator=rng).item())
        return sticks * 32 - offset

    def _run_for_index_sticks(self, sticks: int):
        N = self._n_for_index_sticks(sticks)
        torch._dynamo.reset()
        self._stage_and_e2e(self._embedding_fn, *self._make(N), expect=GATHER_OP_SPEC)


def _make_index_sticks_test(sticks: int):
    """One test method for a single partial-stick index-stick (== core) count."""

    def test(self):
        self._run_for_index_sticks(sticks)

    test.__name__ = test.__qualname__ = f"test_gather_{sticks:02d}_index_sticks"
    test.__doc__ = (
        f"Classify + e2e torch.embedding across {sticks} partial index stick(s)."
    )
    return test


# Generate one collectible test method per index-stick count on the scenario
# mixin BEFORE register_multicore_variants mixes it into the concrete TestCase,
# so each stick count is an independent test rather than one serial 32-iteration
# loop.
for _sticks in range(1, 33):
    _sticks_test = _make_index_sticks_test(_sticks)
    setattr(_EmbeddingAllIndexBucketsScenario, _sticks_test.__name__, _sticks_test)
del _sticks, _sticks_test


register_multicore_variants(
    _EmbeddingAllIndexBucketsScenario,
    "TestEmbeddingAllIndexBuckets",
    globals(),
    counts=(32,),
)


# ---------------------------------------------------------------------------
# 1-D value table. Registered separately from the main gather scenarios because
# these assert exact values (expect_close=True) rather than allowing the
# known-gap xfail, and two core counts are enough to cover the work division.
# ---------------------------------------------------------------------------
class _Gather1DTableScenario:
    """x[i] where x is a 1-D table, on its own and feeding other ops.

    A 1-D table has only its stick dimension to be indexed on, so the value
    tensor is re-tiled to one entry per stick. That leaves the gather output
    with one element per stick, which an ordinary operand does not match, so a
    fused op needs the operand restickified to agree.

    A bare gather is a pure copy and must match CPU exactly. Anything doing
    arithmetic rounds, so those use the default float tolerance.
    """

    to_spyre = staticmethod(plain_to_spyre)

    # --- table lengths ----------------------------------------------------

    # Lengths either side of a stick boundary (64 elements at float16). The
    # device extent rounds up to whole sticks, so these catch an entry count
    # taken from the device dims rather than from the table.
    LENGTHS = (2, 63, 64, 65, 100, 127, 128, 129, 192, 256)

    # Larger tables, where the stick-per-entry cost starts to show.
    LARGE_LENGTHS = (1000, 4096, 65536)

    # --- operand shapes against a [24, 8] result --------------------------

    # [24, 8] needs no broadcast. The rest each drop a dim the result has, so
    # the operand's target layout has to collapse that dim rather than copy it.
    OPERAND_SHAPES = ((24, 8), (24, 1), (1, 8), (8,), (1, 1))

    # --- helpers ----------------------------------------------------------

    def _table(self, entries):
        # arange is exact in float16 to 2048, so each entry equals its own
        # index and a wrong address shows up as an obviously wrong number.
        if entries <= 2048:
            return self.to_spyre(torch.arange(entries, dtype=torch.float16))
        return self.to_spyre(torch.rand(entries, dtype=torch.float16))

    def _index(self, entries=128, shape=(24, 8)):
        return torch.randint(0, entries, shape, dtype=torch.int32).to("spyre")

    def _operand(self, shape):
        # Away from zero so a division stays well conditioned.
        return self.to_spyre(torch.rand(*shape, dtype=torch.float16) + 0.5)

    def _run(self, x, i):
        run_e2e(self, lambda x, i: x[i], x, i, expect_close=True, atol=0, rtol=0)

    def _run_fused(self, fn, *args):
        run_e2e(self, fn, *args, expect_close=True)

    # --- the gather on its own --------------------------------------------

    def test_gather_1d_table(self):
        """A per-expert scale table indexed by top-k ids."""
        self._run(self._table(128), self._index())

    def test_gather_1d_table_across_stick_boundaries(self):
        """Indices either side of a stick edge."""
        i = torch.tensor([0, 1, 63, 64, 65, 127], dtype=torch.int32).to("spyre")
        self._run(self._table(128), i)

    def test_gather_1d_table_more_reads_than_entries(self):
        """192 tokens picking 8 experts each: 1536 reads from 128 entries."""
        self._run(self._table(128), self._index(shape=(192, 8)))

    def test_gather_1d_table_every_read_the_same_entry(self):
        """Every read on entry 99, in the partly used last stick."""
        i = torch.full((24, 8), 99, dtype=torch.int32).to("spyre")
        self._run(self._table(100), i)

    def test_gather_1d_table_bfloat16(self):
        """bfloat16, the dtype the reported model uses."""
        for entries in (63, 100, 128, 192, 256):
            with self.subTest(entries=entries):
                x = self.to_spyre(torch.arange(entries, dtype=torch.bfloat16))
                i = torch.arange(entries, dtype=torch.int32).to("spyre")
                self._run(x, i)

    def test_gather_1d_table_int64_index(self):
        """An int64 index, which is what ordinary PyTorch produces."""
        i = torch.arange(128, dtype=torch.int64).to("spyre")
        self._run(self._table(128), i)

    # --- table lengths ----------------------------------------------------

    def test_gather_1d_table_lengths_read_exhaustively(self):
        """Every entry read once, at each length."""
        for entries in self.LENGTHS:
            with self.subTest(entries=entries):
                i = torch.arange(entries, dtype=torch.int32).to("spyre")
                self._run(self._table(entries), i)

    def test_gather_1d_table_lengths_read_randomly(self):
        """The same lengths plus larger ones, read by a short random index."""
        for entries in self.LENGTHS + self.LARGE_LENGTHS:
            with self.subTest(entries=entries):
                i = torch.randint(0, entries, (24, 8), dtype=torch.int32)
                self._run(self._table(entries), i.to("spyre"))

    # --- arithmetic on the gathered values --------------------------------

    def test_gather_1d_table_times_tensor(self):
        """The model expression: weights * scale[index]."""
        self._run_fused(
            lambda x, i, w: x[i] * w,
            self._table(128),
            self._index(),
            self._operand((24, 8)),
        )

    def test_gather_1d_table_plus_tensor(self):
        self._run_fused(
            lambda x, i, w: x[i] + w,
            self._table(128),
            self._index(),
            self._operand((24, 8)),
        )

    def test_gather_1d_table_divided_by_tensor(self):
        self._run_fused(
            lambda x, i, w: x[i] / w,
            self._table(128),
            self._index(),
            self._operand((24, 8)),
        )

    def test_gather_1d_table_maximum_with_tensor(self):
        """A binary op that is not plain arithmetic."""
        self._run_fused(
            lambda x, i, w: torch.maximum(x[i], w),
            self._table(128),
            self._index(),
            self._operand((24, 8)),
        )

    def test_gather_1d_table_operand_first(self):
        """The gather on the right-hand side of the op."""
        self._run_fused(
            lambda x, i, w: w * x[i],
            self._table(128),
            self._index(),
            self._operand((24, 8)),
        )

    def test_gather_1d_table_chained_ops(self):
        """Several operations over the gathered values."""
        self._run_fused(
            lambda x, i, w, v: (x[i] + w) * v * 2.0,
            self._table(128),
            self._index(),
            self._operand((24, 8)),
            self._operand((24, 8)),
        )

    def test_gather_1d_table_two_tables(self):
        """Two 1-D gathers feeding the same op."""
        y = self.to_spyre(torch.arange(128, dtype=torch.float16) * 0.5)
        self._run_fused(
            lambda x, i, y, j: x[i] * y[j],
            self._table(128),
            self._index(),
            y,
            self._index(),
        )

    def test_gather_1d_table_unary(self):
        """A unary on the gathered values.

        The table is scaled down because exp of an index-valued table overflows
        float16 long before it says anything about the layout.
        """
        small = self.to_spyre(torch.arange(128, dtype=torch.float16) / 64.0)
        self._run_fused(lambda x, i: x[i].exp(), small, self._index())

    # --- operands that broadcast ------------------------------------------

    def test_gather_1d_table_operand_shapes(self):
        """Every operand shape that broadcasts into a [24, 8] result."""
        for shape in self.OPERAND_SHAPES:
            with self.subTest(operand=shape):
                self._run_fused(
                    lambda x, i, w: x[i] * w,
                    self._table(128),
                    self._index(),
                    self._operand(shape),
                )

    def test_gather_1d_table_operand_shapes_other_result(self):
        """The same sharing patterns against a differently shaped result."""
        for shape in ((12, 4), (12, 1), (1, 4), (4,)):
            with self.subTest(operand=shape):
                self._run_fused(
                    lambda x, i, w: x[i] * w,
                    self._table(128),
                    self._index(shape=(12, 4)),
                    self._operand(shape),
                )

    def test_gather_1d_table_operand_shapes_1d_result(self):
        """A one-dimensional result, so there is a single dim to share over."""
        for shape in ((192,), (1,)):
            with self.subTest(operand=shape):
                self._run_fused(
                    lambda x, i, w: x[i] * w,
                    self._table(128),
                    self._index(shape=(192,)),
                    self._operand(shape),
                )

    def test_gather_1d_table_zero_dim_operand(self):
        """A 0-d tensor operand, which shares over every dim at once."""
        self._run_fused(
            lambda x, i, w: x[i] * w,
            self._table(128),
            self._index(),
            self.to_spyre(torch.tensor(2.5, dtype=torch.float16)),
        )

    def test_gather_1d_table_scalar(self):
        """A plain Python scalar, which brings no layout of its own."""
        self._run_fused(lambda x, i: x[i] * 2.0, self._table(128), self._index())

    # --- reductions over the gathered values ------------------------------

    def test_gather_1d_table_summed_over_experts(self):
        self._run_fused(lambda x, i: x[i].sum(dim=1), self._table(128), self._index())

    def test_gather_1d_table_summed_over_tokens(self):
        self._run_fused(lambda x, i: x[i].sum(dim=0), self._table(128), self._index())

    def test_gather_1d_table_max_over_tokens(self):
        self._run_fused(lambda x, i: x[i].amax(dim=0), self._table(128), self._index())

    def test_gather_1d_table_mean_keepdim(self):
        """A reduction that keeps the reduced dim as size 1."""
        self._run_fused(
            lambda x, i: x[i].mean(dim=1, keepdim=True),
            self._table(128),
            self._index(),
        )

    def test_gather_1d_table_fused_then_reduced(self):
        """Multiply and then reduce, as a router does."""
        self._run_fused(
            lambda x, i, w: (x[i] * w).sum(dim=1),
            self._table(128),
            self._index(),
            self._operand((24, 8)),
        )


register_multicore_variants(
    _Gather1DTableScenario,
    "TestGather1DTable",
    globals(),
    counts=(1, 32),
)


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.int32, torch.int64], ids=lambda d: str(d)[6:]
)
def test_gather_stick_indexed_32bit(dtype):
    """A 1-D 32-bit gather indexes along the stick dim (#4360). The table is
    re-tiled to one entry per stick, so it reads back exactly."""
    torch._dynamo.reset()
    x = torch.arange(64).to(dtype)
    idx = torch.tensor([3, 17, 40, 5], dtype=torch.int32)
    out = torch.compile(lambda x, i: x[i])(x.to("spyre"), idx.to("spyre"))
    torch.testing.assert_close(out.cpu(), x[idx], atol=0, rtol=0)


# ---------------------------------------------------------------------------
# Per-core span of a large gather
#
# Work division cannot split a gather's data dims, so past the 256 MB
# per-core span the op runs as a loop over blocks of the table's rows.
# A gather is a pure copy, so every case below requires an exact match.
# ---------------------------------------------------------------------------

_MOE_DOWN_PROJ = (32, 2880, 2880)  # gpt-oss-20b, 15.8 MB per expert
_MOE_GATE_UP = (32, 2880, 5760)  # gpt-oss-20b, 31.6 MB per expert
# 8 MB per entry, so 32 entries land exactly on the 256 MB span limit and the
# sweep below crosses it without allocating a production-sized table.
_SPAN_SWEEP_TABLE = (8, 2048, 2048)


def _assert_gather_matches_cpu(table_shape, idx_shape, dtype=torch.bfloat16):
    """Compile ``table[idx]`` and require the identical bit pattern back."""
    torch._dynamo.reset()
    table = torch.randn(*table_shape, dtype=dtype)
    idx = torch.randint(0, table_shape[0], idx_shape, dtype=torch.int64)
    out = torch.compile(lambda t, i: t[i], dynamic=False)(
        table.to("spyre"), idx.to("spyre")
    )
    torch.testing.assert_close(out.cpu(), table[idx], atol=0, rtol=0)


@pytest.mark.parametrize("experts", [4, 44], ids=lambda n: f"{n}experts")
def test_moe_gather_down_proj_model_sizes(experts):
    """``down_proj[expert_ids]`` at a shipping model's size.

    Decode selects 4 experts, 63 MB, which fits outright. An 11-token top-4
    prefill selects 44, and 44 x 15.8 MB admits no legal core split: one index
    stick of entries is 32 rows, already 506 MB.
    """
    _assert_gather_matches_cpu(_MOE_DOWN_PROJ, (experts,))


@pytest.mark.parametrize("experts", [4, 44], ids=lambda n: f"{n}experts")
def test_moe_gather_gate_up_proj_model_sizes(experts):
    """``gate_up_proj[expert_ids]``, the wider half of the same MoE layer."""
    _assert_gather_matches_cpu(_MOE_GATE_UP, (experts,))


@pytest.mark.parametrize("entries", [1, 2, 16, 31, 32, 33, 48, 63, 64])
def test_gather_span_entry_count_sweep(entries):
    """Entry counts either side of the span limit, on one table.

    At 8 MB per entry the limit falls at exactly 32 entries, so this covers
    outputs that fit outright (1 to 32), the boundary itself, and outputs that
    only run once the data dim is tiled (33 to 64) -- including 33 and 63,
    which are not a whole number of index sticks, so no core split is legal.
    """
    _assert_gather_matches_cpu(_SPAN_SWEEP_TABLE, (entries,))


@pytest.mark.parametrize(
    "idx_shape", [(4, 4), (11, 4), (8, 8)], ids=lambda s: f"{s[0]}x{s[1]}"
)
def test_gather_span_two_dim_index(idx_shape):
    """A ``[tokens, top_k]`` index, the shape MoE routing actually produces.

    A 2-D index gives the output two entry dims instead of one, so the same
    span question is asked on a different coordinate geometry.
    """
    _assert_gather_matches_cpu(_SPAN_SWEEP_TABLE, idx_shape)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gather_span_dtypes(dtype):
    """The span limit is a byte count, so a tiled gather must hold for either
    2-byte dtype.

    The reference is the table as the device holds it, not the host tensor: an
    fp16 table loses mantissa bits on the transfer, which happens before the
    gather. Against the device's own values the gather is exact for both.
    """
    torch._dynamo.reset()
    table = torch.randn(*_SPAN_SWEEP_TABLE, dtype=dtype)
    idx = torch.randint(0, _SPAN_SWEEP_TABLE[0], (48,), dtype=torch.int64)
    on_device = table.to("spyre")
    expected = on_device.cpu()[idx]
    out = torch.compile(lambda t, i: t[i], dynamic=False)(on_device, idx.to("spyre"))
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


@expects_raise
def test_gather_span_unfactorable_data_dim_is_rejected():
    """A data dim with no useful divisor cannot be tiled, and says so.

    Tiling and work division both need an exact divisor of the overflowing dim.
    2879 is prime, so neither has one and the compile reports the span error
    instead of emitting a tile that still overflows. Tiling the other data
    dim does not rescue it either: the collector buffer keeps 2879 outermost.
    """
    torch._dynamo.reset()
    table = torch.randn(8, 2879, 2880, dtype=torch.bfloat16)
    idx = torch.randint(0, 8, (44,), dtype=torch.int64)
    with pytest.raises(InductorError, match="per-core tensor span"):
        torch.compile(lambda t, i: t[i], dynamic=False)(
            table.to("spyre"), idx.to("spyre")
        )


# ---------------------------------------------------------------------------
# F.embedding on a large vocab table
#
# A vocab table runs only because nn.Embedding uploads it in the gather's own
# layout, so the span follows the sequence length rather than the vocab size.
# Moved as a plain tensor it keeps the default tiling and has to be re-copied,
# a relayout no core split fits -- the last test here.
# ---------------------------------------------------------------------------

# vocab, hidden, prefill seq_len, model -- five shipping models' tables.
_VOCAB_TABLES = [
    (262144, 2816, 34, "gemma-4-26B"),
    (201088, 2880, 11, "gpt-oss-20b"),
    (131072, 5120, 14, "Ministral-3-14B"),
    (131072, 5120, 855, "Mistral-Small-3.2-24B"),
    (152064, 3584, 39, "Qwen2.5-7B"),
]

_EMBEDDING_CASES = [
    (vocab, hidden, seq_len, f"{model}-{phase}")
    for vocab, hidden, prefill, model in _VOCAB_TABLES
    for seq_len, phase in ((1, "decode"), (prefill, "prefill"))
]


@pytest.mark.parametrize(
    "vocab,hidden,seq_len",
    [case[:3] for case in _EMBEDDING_CASES],
    ids=[case[3] for case in _EMBEDDING_CASES],
)
def test_embedding_vocab_table_model_sizes(vocab, hidden, seq_len):
    """nn.Embedding at each shipping table size, decode and prefill."""
    torch._dynamo.reset()
    emb = torch.nn.Embedding(vocab, hidden, dtype=torch.bfloat16)
    ids = torch.randint(0, vocab, (1, seq_len), dtype=torch.int64)
    # nn.Module.to() moves in place, so take the reference before moving.
    expected = emb(ids)
    emb.to("spyre")
    out = torch.compile(lambda m, i: m(i), dynamic=False)(emb, ids.to("spyre"))
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("seq_len", [1, 34], ids=["decode", "prefill"])
def test_embedding_plain_tensor_table(seq_len):
    """F.embedding on a vocab table moved as a plain tensor.

    The table arrives in the default layout, so a relayout copy of all 1.38 GB
    is inserted ahead of the gather. No core split fits that copy, so it runs
    as sequential trips over blocks of the table. Uploading in gather layout
    (the test above) skips it; this pins that the slow route is still correct.
    """
    torch._dynamo.reset()
    vocab, hidden = 262144, 2816
    weight = torch.randn(vocab, hidden, dtype=torch.bfloat16)
    ids = torch.randint(0, vocab, (1, seq_len), dtype=torch.int64)
    expected = torch.nn.functional.embedding(ids, weight)
    out = torch.compile(torch.nn.functional.embedding, dynamic=False)(
        ids.to("spyre"), weight.to("spyre")
    )
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    run_tests()
