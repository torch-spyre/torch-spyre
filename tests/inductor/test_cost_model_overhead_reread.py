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

"""Fixed per-kernel overhead and matmul operand re-reads at the shared bandwidth.

Both come from prof_sim's per-kernel measurements (``CostParams`` documents the
source). The overhead is a fixed cost per bundle, added outside the compute/memory
overlap and keyed by the bundle's kind. With ``mm_operand_reread_shared_bw`` every
replica of a matmul operand -- broadcast (a projection weight) or not (a bmm operand)
-- is a plain HBM read at the shared rate, replacing the per-core replica ceiling and
the broadcast multicast penalty.
"""

import dataclasses

import pytest
import sympy

from torch_spyre._inductor.cost_model import (
    ArgTraffic,
    CostParams,
    OpFeatures,
    _kernel_kind,
    _operand_reread_bytes,
    _peak_mem_ns,
    _replicated_operand_reads,
    _shared_operand_read_excess,
    explain,
    kernel_overhead_ns,
    predict_ops,
)

ELEMS = 4096
BYTES = ELEMS * 2
OUT = 64  # tiny output: min(R, W) stays W, so turnaround is the same across variants


def _in(name, replication=1, *, broadcast=False, resident=False, boundary=False):
    return ArgTraffic(
        name=name,
        role="input",
        is_lx=resident,
        elems=ELEMS,
        broadcast=broadcast,
        is_boundary=boundary,
        replication=replication,
    )


def _out():
    return ArgTraffic("buf9", "output", False, OUT)


def _matmul(*inputs, cores=32, name="bmm"):
    return OpFeatures(
        name=name,
        is_reduction=True,
        out_elems=OUT,
        cores=cores,
        dtype_bytes=2,
        args=[_out(), *inputs],
        is_matmul=True,
    )


def _pointwise():
    return OpFeatures(
        name="add",
        is_reduction=False,
        out_elems=ELEMS,
        cores=32,
        dtype_bytes=2,
        args=[_in("buf0"), _in("buf1"), ArgTraffic("buf2", "output", False, ELEMS)],
    )


def _restickify():
    return OpFeatures(
        name="transpose",
        is_reduction=False,
        out_elems=ELEMS,
        cores=32,
        dtype_bytes=2,
        args=[_in("buf3"), ArgTraffic("buf4", "output", True, ELEMS)],
        hbm_pattern="restickify",
    )


NO_OVERHEAD = dataclasses.replace(CostParams(), kernel_overhead=False)


# ------------------------------------------------------------------- overhead


def test_the_new_terms_are_on_by_default():
    p = CostParams()
    assert p.kernel_overhead and p.mm_operand_reread_shared_bw


@pytest.mark.parametrize(
    "ops, kind",
    [
        ([_pointwise()], "pointwise"),
        ([_matmul(_in("x"), _in("w", 4, broadcast=True))], "linear"),
        ([_matmul(_in("q"), _in("k", 4))], "bmm_pv"),
        ([_restickify(), _matmul(_in("q"), _in("buf4", 4))], "bmm_qk"),
    ],
)
def test_the_bundle_kind_selects_its_measured_overhead(ops, kind):
    p = CostParams()
    assert _kernel_kind(ops) == kind
    expected = {
        "pointwise": p.kernel_overhead_pointwise_ns,
        "linear": p.kernel_overhead_linear_ns,
        "bmm_qk": p.kernel_overhead_bmm_qk_ns,
        "bmm_pv": p.kernel_overhead_bmm_pv_ns,
    }[kind]
    assert kernel_overhead_ns(ops, p) == expected
    # added once per kernel, outside the overlap: exactly the measured value
    assert predict_ops(ops, p) - predict_ops(ops, NO_OVERHEAD) == pytest.approx(
        expected
    )


def test_a_reduction_bundle_takes_the_unmeasured_floor():
    op = dataclasses.replace(_pointwise(), is_reduction=True, name="sum")
    p = CostParams()
    assert _kernel_kind([op]) == "other"
    assert kernel_overhead_ns([op], p) == p.kernel_overhead_other_ns


def test_the_overhead_is_charged_once_per_bundle_not_per_op():
    p = CostParams()
    pair = [_pointwise(), dataclasses.replace(_pointwise(), name="mul")]
    assert kernel_overhead_ns(pair, p) == p.kernel_overhead_pointwise_ns


def test_the_overhead_sits_outside_the_compute_memory_overlap():
    # A compute-bound matmul: memory is fully hidden behind compute, and the overhead
    # still adds in full (it is not absorbed by max(compute, memory)).
    op = dataclasses.replace(
        _matmul(_in("x"), _in("w", broadcast=True)),
        matmul_macs=10**9,
        matmul_rows_per_core=64,
    )
    p = CostParams()
    added = predict_ops([op], p) - predict_ops([op], NO_OVERHEAD)
    assert added == pytest.approx(p.kernel_overhead_linear_ns)


def test_disabling_the_overhead_removes_it():
    assert kernel_overhead_ns([_pointwise()], NO_OVERHEAD) == 0.0
    assert kernel_overhead_ns([], CostParams()) == 0.0


# ---------------------------------------------------------- operand re-reads


def _mem_only(p):
    """Isolate the memory term: no overhead, so predict_ops == the HBM roofline."""
    return dataclasses.replace(p, kernel_overhead=False)


def test_a_shared_weight_is_reread_by_every_row_slice():
    # prof_sim: R = x + W * row_slices. A projection weight W (broadcast) under an
    # M split of 4 is read 4 times, each a plain read at the shared rate.
    p = _mem_only(CostParams())
    op = _matmul(_in("x"), _in("w", 4, broadcast=True))
    assert _operand_reread_bytes([op]) == 3 * BYTES
    expected = _peak_mem_ns(BYTES + 4 * BYTES, OUT * 2, p)
    assert predict_ops([op], p) == pytest.approx(expected)


def test_a_bmm_operand_is_reread_at_the_shared_rate_not_the_per_core_ceiling():
    p = _mem_only(CostParams())
    op = _matmul(_in("q"), _in("k", 8))
    # non-broadcast replicas are already counted by hbm_elems: nothing extra to add
    assert _operand_reread_bytes([op]) == 0
    expected = _peak_mem_ns(BYTES + 8 * BYTES, OUT * 2, p)
    assert predict_ops([op], p) == pytest.approx(expected)


def test_both_operands_are_reread_when_both_dims_are_split():
    # M split 4 re-reads B (the weight), N split 2 re-reads A: every operand of every
    # matmul kind follows the same rule.
    p = _mem_only(CostParams())
    op = _matmul(_in("x", 2), _in("w", 4, broadcast=True))
    expected = _peak_mem_ns(2 * BYTES + 4 * BYTES, OUT * 2, p)
    assert predict_ops([op], p) == pytest.approx(expected)


def test_the_shared_rule_replaces_the_per_core_and_multicast_prices():
    on = _mem_only(CostParams())
    off = dataclasses.replace(on, mm_operand_reread_shared_bw=False)
    bmm = _matmul(_in("q"), _in("k", 8))
    linear = _matmul(_in("x"), _in("w", 16, broadcast=True))
    # off: the previous model, term for term
    rep_bytes, rep_ns = _replicated_operand_reads([bmm], off)
    assert predict_ops([bmm], off) == pytest.approx(
        _peak_mem_ns(9 * BYTES - rep_bytes, OUT * 2, off) + rep_ns
    )
    shared = _shared_operand_read_excess([linear], off)
    assert shared > 0
    assert predict_ops([linear], off) == pytest.approx(
        _peak_mem_ns(2 * BYTES, OUT * 2, off) + shared
    )
    # on: neither alternative price is charged
    assert predict_ops([bmm], on) == pytest.approx(_peak_mem_ns(9 * BYTES, OUT * 2, on))
    assert predict_ops([linear], on) == pytest.approx(
        _peak_mem_ns(17 * BYTES, OUT * 2, on)
    )


def test_unreplicated_and_resident_operands_add_no_rereads():
    assert _operand_reread_bytes([_matmul(_in("x"), _in("w", broadcast=True))]) == 0
    resident = _in("w", 4, broadcast=True, resident=True)
    assert _operand_reread_bytes([_matmul(_in("x"), resident)]) == 0
    # pointwise broadcasts are loaded once (rung-G): the rule is matmul-only
    pw = dataclasses.replace(_pointwise(), args=[_in("b", 4, broadcast=True)])
    assert _operand_reread_bytes([pw]) == 0


def test_a_boundary_weight_read_by_several_ops_is_reread_once_at_its_largest_split():
    w2 = _in("arg0_1", 2, broadcast=True, boundary=True)
    w4 = _in("arg0_1", 4, broadcast=True, boundary=True)
    ops = [_matmul(_in("x"), w2), _matmul(_in("y"), w4)]
    assert _operand_reread_bytes(ops) == 3 * BYTES


def test_the_reread_stays_linear_in_symbolic_split_and_residency():
    split, is_lx = sympy.symbols("split is_lx")
    w = ArgTraffic("w", "input", is_lx, ELEMS, broadcast=True, replication=split)
    expr = _operand_reread_bytes([_matmul(_in("x"), w)])
    assert sympy.simplify(expr - BYTES * (split - 1) * (1 - is_lx)) == 0
    p = _mem_only(CostParams())
    sym_t = predict_ops([_matmul(_in("x"), w)], p)
    at = sympy.lambdify([split, is_lx], sym_t, modules="math")
    for s in (1, 2, 8):
        for lx in (0, 1):
            concrete = ArgTraffic(
                "w", "input", bool(lx), ELEMS, broadcast=True, replication=s
            )
            assert at(s, lx) == pytest.approx(
                float(predict_ops([_matmul(_in("x"), concrete)], p)), rel=1e-9
            )


def _decode_projection(m, n, rows=8, k_dim=512, n_dim=1024):
    """A small-M decode projection x[rows, K] @ W[K, N] whose shared fp16 weight is
    split m ways by M (re-read by each row slice) and n ways by N."""
    w_elems = k_dim * n_dim
    return OpFeatures(
        name="mm",
        is_reduction=True,
        out_elems=rows * n_dim,
        cores=m * n,
        dtype_bytes=2,
        args=[
            ArgTraffic("buf0", "input", False, rows * k_dim, replication=n),
            ArgTraffic("w", "input", False, w_elems, broadcast=m > 1, replication=m),
            ArgTraffic("buf1", "output", False, rows * n_dim),
        ],
        is_matmul=True,
        matmul_macs=rows * k_dim * n_dim,
        matmul_a_bytes=2 * rows * k_dim,
        matmul_b_bytes=2 * w_elems,
        matmul_rows_per_core=rows / m,
        matmul_cols_per_core=n_dim / n,
        matmul_m_split=m,
        matmul_n_split=n,
    )


def test_a_decode_weight_keeps_its_measured_delivery_price_by_default():
    # Its sharing across row slices is what _decode_weight_delivery_excess measured;
    # the generic re-read yields to it, as the multicast penalty does.
    op = _decode_projection(4, 8)
    p = CostParams()
    assert not p.mm_operand_reread_includes_decode_weight
    assert _operand_reread_bytes([op], p) == 0
    w_bytes = 2 * 512 * 1024
    literal = dataclasses.replace(p, mm_operand_reread_includes_decode_weight=True)
    assert _operand_reread_bytes([op], literal) == 3 * w_bytes
    # the same weight outside the decode rows (prefill) is re-read under the rule
    prefill = _decode_projection(4, 8, rows=256)
    assert _operand_reread_bytes([prefill], p) == 3 * w_bytes


def test_explain_reports_the_overhead_and_the_rereads():
    text = explain([_matmul(_in("x"), _in("w", 4, broadcast=True))], CostParams())
    assert "overhead = linear fixed per-kernel cost" in text
    assert "operand re-reads" in text
    assert "overhead = pointwise" in explain([_pointwise()], CostParams())
