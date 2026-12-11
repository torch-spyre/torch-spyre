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

"""Graph-boundary traffic in the cost model (issue #4271).

Pinning a graph input or a graph output into LX does not remove its HBM transfer: the
scratchpad planner pins it by inserting a CLONE, which still performs that one load (or
store). Before this was modelled, the objective freed every load of a resident input and
charged nobody for the clone-in -- a credit that was 65% of the predicted cost on
softmax, and steered the anneal into plans 5-6% worse on flash.

The clone-in is its own read-only pass: a resident input's readers are served from LX,
and the clone's one load is priced separately, outside the readers' bundle turnaround.

No Spyre device or backend compiler is required; features are built directly.
"""

import dataclasses
import itertools
import logging
from types import SimpleNamespace

import pytest
import sympy

import torch_spyre._inductor.cost_features as dcm
from torch_spyre._inductor import cost_model, logging_utils
from torch_spyre._inductor.cost_model import (
    ArgTraffic,
    CostParams,
    OpFeatures,
    _clone_in_bytes,
    _fused_hbm_bytes,
    charge_boundary_reads_once,
)

ELEMS, DTYPE = 1024, 2
BYTES = ELEMS * DTYPE


@pytest.mark.parametrize("shared_weight", [False, True])
@pytest.mark.parametrize("k_split", [1, 2])
def test_matmul_time_does_not_charge_unused_available_cores(shared_weight, k_split):
    from torch_spyre._inductor.work_division import (
        _matmul_execution_cost,
        _matmul_split_cost,
    )

    axes = ((16, 8), (64, 1), (128, 1), (256, k_split))
    used = 8 * k_split
    options = dict(shared_weight=shared_weight, include_hbm=False)
    estimate = _matmul_execution_cost(*axes, used, **options)
    assert estimate > 0
    assert _matmul_execution_cost(*axes, 32, **options) == pytest.approx(estimate)
    split = sympy.Symbol("k_split", integer=True, positive=True)
    symbolic = _matmul_execution_cost(*axes[:3], (256, split), 32, **options)
    assert float(symbolic.xreplace({split: k_split})) == pytest.approx(estimate)
    assert _matmul_split_cost(*axes, 32, **options) > _matmul_split_cost(
        *axes, used, **options
    )


@pytest.mark.parametrize("shared_weight", [False, True])
def test_split_sum_matmul_prices_one_corelet(shared_weight):
    from torch_spyre._inductor import work_division as wd

    split = sympy.Symbol("k_split", integer=True, positive=True)
    axes = ((2, 2), (128, 2), (256, 2), (1024, split))
    price = wd._matmul_execution_cost(
        *axes, 32, shared_weight=shared_weight, include_hbm=False
    )
    coefficient = (
        wd._PSUM_PER_CORE_ELEM_US if shared_weight else wd._BMM_PSUM_PER_CORE_ELEM_US
    )
    for k in (1, 2, 4):
        compute = (2 * 128 * 256 * 1024) / (8 * k) / wd._PEAK_MACS_US_CORE
        expected = compute * (2 if k > 1 else 1) + (k - 1) * 8192 * coefficient
        assert float(price.xreplace({split: k})) == pytest.approx(expected)
        assert wd._matmul_execution_cost(
            *axes[:3], (1024, k), 32, shared_weight=shared_weight, include_hbm=False
        ) == pytest.approx(expected)


def test_joint_matmul_price_follows_standalone_preferences_but_not_batch_split(
    monkeypatch,
):
    """CP-SAT prices a matmul with the standalone chooser's preferences (issue
    #5799), except the batch-split one, which ``_matmul_batch_split_ns`` charges."""
    from torch_spyre._inductor import work_division as wd

    monkeypatch.setattr(cost_model.config, "sencores", 32)
    op = OpFeatures(
        name="bmm",
        is_reduction=True,
        dtype_bytes=2,
        args=[],
        is_matmul=True,
        out_elems=16 * 64 * 128,
        cores=16,
        matmul_macs=16 * 64 * 128 * 256,
        matmul_rows_per_core=64,
        matmul_cols_per_core=128,
        matmul_a_bytes=64 * 256 * 2,
        matmul_b_bytes=256 * 128 * 2,
    )
    params = cost_model.CostParams(use_bundled_cost_model=False)
    *axes, shared_weight = cost_model._matmul_axes_for_split_cost(op)
    assert (axes, shared_weight) == (
        [(16, 16), (64, 1), (128, 1), (256, 1)],
        False,
    )
    execution = wd._matmul_execution_cost(*axes, 32, include_hbm=False)
    preference = wd._matmul_split_preference_us(*axes, 32, include_batch_split=False)
    assert 0 < preference < wd._matmul_split_preference_us(*axes, 32)
    assert wd._matmul_split_cost(
        *axes, 32, include_hbm=False
    ) - wd._matmul_split_preference_us(*axes, 32) == pytest.approx(execution)
    assert cost_model._matmul_ns_upstream([op], params) == pytest.approx(
        1000.0 * (execution + preference)
        + cost_model._matmul_batch_split_ns([op], params)
    )

    before = cost_model.predict_ops([op], params)
    monkeypatch.setattr(
        wd, "_BMM_BATCH_SPLIT_PENALTY_US", wd._BMM_BATCH_SPLIT_PENALTY_US * 2
    )
    assert cost_model.predict_ops([op], params) == pytest.approx(before)
    for name in (
        "_CORE_UNDERUSE_PENALTY_US",
        "_M_TILE_UNDERFILL_PENALTY_US",
        "_M_LANE_UNDERUSE_PENALTY_US",
        "_WIDE_N_TILE_PENALTY_US",
        "_LARGE_M_TILE_SHAPE_PENALTY_US",
        "_SHARED_DOWN_N_SPLIT_PENALTY_US",
    ):
        monkeypatch.setattr(wd, name, getattr(wd, name) * 2)
    assert cost_model.predict_ops([op], params) > before


def _matmul_op(B, M, N, K, b, m, n, k, *, cores=None, broadcast_weight=False):
    """A matmul ``[B, M, K] @ [B, K, N]`` record at split ``(b, m, n, k)``."""
    return OpFeatures(
        name="mm",
        is_reduction=True,
        dtype_bytes=2,
        args=[ArgTraffic("arg1", "input", False, K * N, broadcast=broadcast_weight)],
        is_matmul=True,
        out_elems=B * M * N,
        cores=b * m * n * k if cores is None else cores,
        reduction_cores=k,
        matmul_macs=B * M * N * K,
        matmul_rows_per_core=M // m,
        matmul_cols_per_core=N // n,
        matmul_m_split=m,
        matmul_n_split=n,
        matmul_a_bytes=M * K * 2,
        matmul_b_bytes=K * N * 2,
    )


# Review of #6120: one shape and split per preference term, chosen so that term is
# nonzero. (constant, (B, M, N, K), (b, m, n, k), shared weight)
_ACTIVE_PREFERENCE_CASES = [
    # 1024 rows want 16 M lanes; m = 1 gives up 4 log2 steps.
    ("_M_LANE_UNDERUSE_PENALTY_US", (1, 1024, 1024, 64), (1, 1, 32, 1), True),
    # 8 rows per core, under the 16-row target; M = 64 is outside decode scope.
    ("_M_TILE_UNDERFILL_PENALTY_US", (1, 64, 1024, 64), (1, 8, 4, 1), True),
    # 4096-wide N tile, 3 log2 steps over 512.
    ("_WIDE_N_TILE_PENALTY_US", (1, 512, 4096, 64), (1, 32, 1, 1), True),
    # True BMM with K >> N and a split N (value-matmul geometry).
    ("_LARGE_M_TILE_SHAPE_PENALTY_US", (16, 64, 64, 512), (16, 1, 2, 1), False),
    # Shared down projection (K >> N) with a split N.
    ("_SHARED_DOWN_N_SPLIT_PENALTY_US", (1, 512, 1024, 4096), (1, 8, 4, 1), True),
    # 8 of 32 cores.
    ("_CORE_UNDERUSE_PENALTY_US", (1, 512, 512, 64), (1, 8, 1, 1), True),
]


@pytest.mark.parametrize(
    "name, shape, split, shared",
    _ACTIVE_PREFERENCE_CASES,
    ids=[case[0] for case in _ACTIVE_PREFERENCE_CASES],
)
def test_each_active_preference_term_reaches_the_joint_price(
    monkeypatch, name, shape, split, shared
):
    """Doubling a preference constant on a shape where its term is nonzero raises
    the CP-SAT price by exactly that term, once per invocation."""
    from torch_spyre._inductor import work_division as wd

    monkeypatch.setattr(cost_model.config, "sencores", 32)
    op = _matmul_op(*shape, *split)
    *axes, shared_weight = cost_model._matmul_axes_for_split_cost(op)
    assert axes == [(s, p) for s, p in zip(shape, split)]
    assert shared_weight is shared
    params = CostParams(use_bundled_cost_model=False)

    def preference():
        return wd._matmul_split_preference_us(
            *axes, 32, shared_weight=shared, include_batch_split=False
        )

    before_pref, before = preference(), cost_model._matmul_ns_upstream([op], params)
    monkeypatch.setattr(wd, name, getattr(wd, name) * 2)
    term = preference() - before_pref
    assert term > 0
    after = cost_model._matmul_ns_upstream([op], params)
    assert after - before == pytest.approx(1000.0 * term)


def test_decode_scope_drops_the_m_tile_underfill_preference(monkeypatch):
    """Review of #6120: in decode scope (a shared weight over 2..32 rows) the
    measured weight delivery already charges short M tiles, so the M-tile underfill
    preference is not added to the CP-SAT price. Outside it, it is."""
    from torch_spyre._inductor import work_division as wd

    monkeypatch.setattr(cost_model.config, "sencores", 32)
    params = CostParams(use_bundled_cost_model=False)
    decode = _matmul_op(1, 8, 4096, 4096, 1, 8, 4, 1)
    prefill = _matmul_op(1, 64, 4096, 4096, 1, 8, 4, 1)
    before = [cost_model._matmul_ns_upstream([op], params) for op in (decode, prefill)]
    monkeypatch.setattr(
        wd, "_M_TILE_UNDERFILL_PENALTY_US", wd._M_TILE_UNDERFILL_PENALTY_US * 2
    )
    after = [cost_model._matmul_ns_upstream([op], params) for op in (decode, prefill)]
    assert after[0] == pytest.approx(before[0])
    assert after[1] > before[1]


@pytest.mark.parametrize(
    "shape, split",
    [
        ((8, 6400, 4096), (4, 4, 2)),
        ((8, 2048, 64), (1, 32, 1)),
        ((8, 2048, 64), (2, 16, 1)),
        ((8, 2048, 64), (4, 8, 1)),
        ((8, 2048, 64), (8, 4, 1)),
    ],
)
def test_preferences_price_a_known_sympy_extent_like_the_int(shape, split):
    """``shape`` is ``(M, N, K)``. Review of #6120 (B1): the CP-SAT path rebuilds
    ``M`` as ``sympy.Integer``. The decode-scope guard rejected every ``sympy.Basic``, so the same short-row
    shared FP16 candidate cost up to 90 us more than its int form, and the
    ``[8, 64] @ [64, 2048]`` candidates ranked in reverse. A known number is now
    tested like the int; an extent with free symbols gets a ``Piecewise`` that
    agrees with both branches once substituted."""
    from torch_spyre._inductor import work_division as wd

    M, N, K = shape
    m, n, k = split
    assert wd._in_decode_delivery_scope(1, sympy.Integer(M), True)
    assert wd._in_decode_delivery_scope(sympy.Integer(1), M, True)
    sym_M = sympy.Symbol("M", integer=True, positive=True)
    sym_scope = wd._in_decode_delivery_scope(1, sym_M, True)
    assert isinstance(sym_scope, sympy.Basic)
    assert sym_scope.subs(sym_M, M) == sympy.true
    assert sym_scope.subs(sym_M, 64) == sympy.false

    def price(M_, m_, n_, k_):
        return wd._matmul_split_preference_us(
            (1, 1), (M_, m_), (N, n_), (K, k_), 32, shared_weight=True
        )

    numeric = price(M, m, n, k)
    assert price(sympy.Integer(M), m, n, k) == pytest.approx(numeric)
    sm, sn, sk = (
        sympy.Symbol(name, integer=True, positive=True) for name in ("m", "n", "k")
    )
    symbolic = price(sympy.Integer(M), sm, sn, sk)
    assert isinstance(symbolic, sympy.Basic)
    assert float(symbolic.subs({sm: m, sn: n, sk: k})) == pytest.approx(numeric)
    symbolic_M = price(sym_M, m, n, k)
    assert isinstance(symbolic_M, sympy.Basic)
    assert float(symbolic_M.subs(sym_M, M)) == pytest.approx(numeric)
    assert float(symbolic_M.subs(sym_M, 64)) == pytest.approx(price(64, m, n, k))


def test_fused_reduction_compute_uses_work_per_active_core():
    small = ArgTraffic("small", "input", True, 1024)
    large = ArgTraffic("large", "input", True, 6144, loop_factor=2)
    output = ArgTraffic("out", "output", True, 64)
    reductions = [
        OpFeatures("amax", True, 64, 8, 2, [small, output]),
        OpFeatures("sum", True, 64, 8, 2, [large, output]),
        # Matmul has a different compute model and must not set this floor.
        OpFeatures("bmm", True, 1 << 20, 1, 2, [], is_matmul=True),
    ]

    expected = (6144 * 2) / 8 / CostParams().fused_reduction_elems_per_core_ns
    assert cost_model._fused_reduction_compute_ns(
        reductions, CostParams()
    ) == pytest.approx(expected)


def test_fused_reduction_compute_keeps_core_count_symbolic():
    heads, rows = sympy.symbols("split_heads split_rows", integer=True, positive=True)
    op = OpFeatures(
        "sum",
        True,
        64,
        heads * rows,
        2,
        [ArgTraffic("input", "input", True, 12_288)],
    )

    compute = cost_model._fused_reduction_compute_ns([op], CostParams())

    assert compute.free_symbols == {heads, rows}
    assert float(compute.xreplace({heads: 4, rows: 8})) == pytest.approx(256)


def test_fused_reduction_compute_skips_independent_boundary_reductions():
    boundary = ArgTraffic("arg0_1", "input", False, 6144, is_boundary=True)
    output = ArgTraffic("out", "output", False, 64, is_boundary=True)
    reductions = [
        OpFeatures("amax", True, 64, 8, 2, [boundary, output]),
        OpFeatures("amin", True, 64, 8, 2, [boundary, output]),
    ]

    assert cost_model._fused_reduction_compute_ns(reductions, CostParams()) == 0.0


def test_fused_reduction_compute_keeps_spill_cost_visible():
    params = CostParams(overlap_gamma=0.46)

    def prediction(is_lx):
        intermediate = ArgTraffic("buf0", "input", is_lx, 12_288, is_boundary=False)
        output = ArgTraffic("buf1", "output", False, 64, is_boundary=True)
        reduction = OpFeatures("sum", True, 64, 8, 2, [intermediate, output])
        pointwise = OpFeatures("exp", False, 12_288, 8, 2, [intermediate])
        return cost_model.predict_ops([pointwise, reduction], params)

    assert prediction(False) > prediction(True)


def test_standalone_reduction_keeps_its_calibrated_bandwidth_model():
    op = OpFeatures(
        "amax",
        True,
        64,
        1,
        2,
        [
            ArgTraffic("input", "input", False, 6144),
            ArgTraffic("out", "output", False, 64),
        ],
    )

    assert cost_model.predict_ops(
        [op], CostParams(fused_reduction_elems_per_core_ns=1e-6)
    ) == pytest.approx(
        cost_model.predict_ops([op], CostParams(fused_reduction_elems_per_core_ns=1e6))
    )


def test_isinf_is_symbolic_aware():
    from torch_spyre._inductor.work_division import isinf

    m = sympy.Symbol("output_split_m", integer=True, positive=True)
    for infinite in (float("inf"), -float("inf"), sympy.oo, -sympy.oo, sympy.zoo):
        assert isinf(infinite), infinite
    for finite in (0, 1.5, sympy.Integer(3), m, 2 / m, sympy.Max(1, m)):
        assert not isinf(finite), finite
    # Undecidable is not infinite: a symbolic cost's finiteness rests on the
    # enumerated candidate menu, not on this test.
    assert not isinf(sympy.Piecewise((sympy.oo, m > 32), (m, True)))


def test_matmul_split_cost_over_symbolic_splits_matches_concrete_in_budget():
    from torch_spyre._inductor import work_division as wd

    m, n, k = (
        sympy.Symbol(name, integer=True, positive=True)
        for name in ("output_split_m", "output_split_n", "reduction_split_k")
    )
    B, M, N, K = 1, 1024, 1024, 64
    symbolic = wd._matmul_split_cost((B, 1), (M, m), (N, n), (K, k), 32)
    assert isinstance(symbolic, sympy.Basic)
    assert not wd.isinf(symbolic)
    for m_split, n_split, k_split in ((4, 4, 2), (1, 8, 1), (2, 2, 2)):
        concrete = wd._matmul_split_cost(
            (B, 1), (M, m_split), (N, n_split), (K, k_split), 32
        )
        assert not wd.isinf(concrete)
        point = {m: m_split, n: n_split, k: k_split}
        assert float(symbolic.xreplace(point)) == pytest.approx(concrete)


def _issue_4387_matmul(cores, m_split, n_split, k_split):
    """``[1, 1024, 64] @ [1, 64, 1024]`` from issue #4387, at the given split."""
    return OpFeatures(
        name="mm",
        is_reduction=True,
        dtype_bytes=2,
        args=[],
        is_matmul=True,
        out_elems=1024 * 1024,
        cores=cores,
        reduction_cores=k_split,
        matmul_macs=1024 * 1024 * 64,
        matmul_rows_per_core=1024 // m_split,
        matmul_cols_per_core=1024 // n_split,
        matmul_m_split=m_split,
        matmul_n_split=n_split,
        matmul_a_bytes=1024 * 64 * 2,
        matmul_b_bytes=64 * 1024 * 2,
    )


@cost_model.config.patch(sencores=32)
def test_upstream_matmul_price_rejects_an_over_budget_split():
    params = cost_model.CostParams(use_bundled_cost_model=False)
    priced = cost_model._matmul_ns_upstream([_issue_4387_matmul(32, 4, 4, 2)], params)
    assert priced > 0
    with pytest.raises(RuntimeError, match="infeasible core split"):
        cost_model._matmul_ns_upstream([_issue_4387_matmul(64, 4, 8, 2)], params)


@pytest.mark.parametrize("infinity", [float("inf"), sympy.oo, sympy.zoo])
@cost_model.config.patch(sencores=32)
def test_upstream_matmul_price_rejects_a_symbolic_infinity(monkeypatch, infinity):
    monkeypatch.setattr(
        cost_model, "_matmul_execution_cost", lambda *args, **kwargs: infinity
    )
    params = cost_model.CostParams(use_bundled_cost_model=False)
    with pytest.raises(RuntimeError, match="infeasible core split"):
        cost_model._matmul_ns_upstream([_issue_4387_matmul(32, 4, 4, 2)], params)


def _reader(name, out, *, input_name="arg0_1", resident=(), resident_expr=None):
    """A pointwise op reading the graph input ``input_name`` and writing ``out``.

    ``resident_expr`` puts the input's residency under a solver decision variable
    instead of a bool, so a test can inspect the objective's slope.
    """
    in_is_lx = resident_expr if resident_expr is not None else input_name in resident
    return OpFeatures(
        name=name,
        is_reduction=False,
        out_elems=ELEMS,
        cores=1,
        dtype_bytes=DTYPE,
        args=[
            ArgTraffic(
                name=out,
                role="output",
                is_lx=out in resident,
                elems=ELEMS,
                is_boundary=False,
            ),
            ArgTraffic(
                name=input_name,
                role="input",
                is_lx=in_is_lx,
                elems=ELEMS,
                is_boundary=True,
            ),
        ],
    )


def _writer(out, *, is_boundary, resident=False):
    """An op whose only traffic is its own write."""
    return OpFeatures(
        name="producer",
        is_reduction=False,
        out_elems=ELEMS,
        cores=1,
        dtype_bytes=DTYPE,
        args=[
            ArgTraffic(
                name=out,
                role="output",
                is_lx=resident,
                elems=ELEMS,
                is_boundary=is_boundary,
            )
        ],
    )


def _loads(bundles):
    """(reader bytes, clone-in bytes) per bundle after the once-rule."""
    return [
        (_fused_hbm_bytes(b)[0], _clone_in_bytes(b))
        for b in charge_boundary_reads_once(bundles)
    ]


def _read_bytes(bundles):
    """Every HBM byte loaded for inputs: the readers' own and the clones'."""
    return sum(r + c for r, c in _loads(bundles))


# --------------------------------------------------------------- input side


def test_a_resident_graph_inputs_load_moves_from_its_readers_to_the_clone():
    # All readers in ONE bundle: the clone-in performs the single load the bundle
    # would have performed itself, so residency saves no BYTES -- they only move from
    # the readers, now served from LX, to the clone.
    hbm = [[_reader("C", "buf1"), _reader("D", "buf2")]]
    lx = [
        [
            _reader("C", "buf1", resident={"arg0_1"}),
            _reader("D", "buf2", resident={"arg0_1"}),
        ]
    ]
    assert _read_bytes(lx) == _read_bytes(hbm) == BYTES
    assert _loads(hbm) == [(BYTES, 0)]
    assert _loads(lx) == [(0, BYTES)]


def test_the_clone_in_saves_the_turnaround_its_readers_no_longer_pay():
    # The same bytes are not the same time. The clone is its own read-only pass, so
    # its load is priced alone; the readers' bundle keeps only its writes and pays no
    # read/write turnaround. Measured on device (x*2 + x*3, x = 16 MiB): 417 us
    # without the clone, 222 us with it -- one read plus one write at the peak rate.
    p = CostParams()
    hbm = [_reader("C", "buf1"), _reader("D", "buf2")]
    lx = [
        _reader("C", "buf1", resident={"arg0_1"}),
        _reader("D", "buf2", resident={"arg0_1"}),
    ]
    # Each reader writes BYTES to HBM, so min(R, W) is the one load of the input.
    saved = p.rw_turnaround_ns_per_byte * BYTES
    assert cost_model.predict_ops(hbm, p) - cost_model.predict_ops(
        lx, p
    ) == pytest.approx(saved)


def test_the_clone_in_load_is_charged_once_across_bundles():
    # Readers in TWO bundles: without residency each bundle loads the input; with
    # residency ONE clone loads it and every reader is served from LX. The saving is
    # exactly one load -- not two (the bug) and not zero (charging every bundle would
    # be the opposite error).
    hbm = [[_reader("C", "buf1")], [_reader("D", "buf2")]]
    lx = [
        [_reader("C", "buf1", resident={"arg0_1"})],
        [_reader("D", "buf2", resident={"arg0_1"})],
    ]
    assert _read_bytes(hbm) - _read_bytes(lx) == BYTES
    assert _loads(lx) == [(0, BYTES), (0, 0)]


def test_charging_the_clone_in_once_does_not_disturb_a_non_resident_input():
    # The rewrite only redistributes the clone-in charge; an input in HBM is loaded
    # by every bundle that reads it either way, and there is no clone.
    bundles = [[_reader("C", "buf1")], [_reader("D", "buf2")]]
    assert _loads(bundles) == [(BYTES, 0), (BYTES, 0)]


def test_a_later_bundle_with_several_readers_still_loads_the_input_once():
    # The regression the once-rule is easy to write wrong: clearing the boundary STAMP
    # (rather than only the charge) would also clear the key ``_fused_hbm_bytes``
    # de-duplicates external reads on, so a fused kernel reading the input in three ops
    # would be charged three loads instead of one. Bundle 2 is the softmax shape --
    # ``amax`` and ``sub`` reading the same input in one kernel.
    bundles = [
        [_reader("C", "buf1")],
        [_reader("D", "buf2"), _reader("E", "buf3"), _reader("F", "buf4")],
    ]
    assert [_fused_hbm_bytes(b)[0] for b in charge_boundary_reads_once(bundles)] == [
        BYTES,
        BYTES,
    ]


def test_residency_frees_every_reader_and_charges_one_clone_in():
    # Same shape, resident: every reader in both bundles is served from LX, and the
    # one clone-in lands in bundle 1 however many readers bundle 1 has.
    resident = {"arg0_1"}
    bundles = [
        [
            _reader("C", "buf1", resident=resident),
            _reader("G", "buf5", resident=resident),
        ],
        [
            _reader("D", "buf2", resident=resident),
            _reader("E", "buf3", resident=resident),
        ],
    ]
    assert _loads(bundles) == [(0, BYTES), (0, 0)]


def test_readers_and_clone_in_stay_linear_in_symbolic_residency():
    # The slope, not just the constant, has to be right: an over-counted later bundle
    # over-rewards pinning the input by (readers - 1)x in the solver's objective.
    is_lx = sympy.Symbol("is_lx")
    bundles = [
        [_reader("C", "buf1", resident_expr=is_lx)],
        [
            _reader("D", "buf2", resident_expr=is_lx),
            _reader("E", "buf3", resident_expr=is_lx),
        ],
    ]
    expected = [(BYTES - BYTES * is_lx, BYTES * is_lx), (BYTES - BYTES * is_lx, 0)]
    for (reader, clone), (want_reader, want_clone) in zip(_loads(bundles), expected):
        assert sympy.simplify(reader - want_reader) == 0
        assert sympy.simplify(clone - want_clone) == 0


def test_the_once_rule_is_idempotent():
    # ``is_boundary`` survives the rewrite, so the second pass recomputes the same
    # "already seen" set and changes nothing.
    bundles = [
        [_reader("C", "buf1", resident={"arg0_1"})],
        [
            _reader("D", "buf2", resident={"arg0_1"}),
            _reader("E", "buf3", resident={"arg0_1"}),
        ],
    ]
    once = charge_boundary_reads_once(bundles)
    assert _loads(once) == _loads(bundles)


# --------------------------------------------------------------- output side


def test_a_resident_graph_output_write_is_still_charged():
    # Mirror image (#4261): the planner gives the LX address to the buffer and makes
    # a clone the graph output, so the write-out still happens.
    assert _writer("buf9", is_boundary=True, resident=True).write_bytes() == BYTES


def test_a_resident_intermediate_is_still_free():
    # The guard against over-charging: only BOUNDARY traffic survives residency.
    assert _writer("buf9", is_boundary=False, resident=True).write_bytes() == 0
    interior = OpFeatures(
        name="reader",
        is_reduction=False,
        out_elems=ELEMS,
        cores=1,
        dtype_bytes=DTYPE,
        args=[
            ArgTraffic("buf2", "output", False, ELEMS, is_boundary=False),
            ArgTraffic("buf1", "input", True, ELEMS, is_boundary=False),
        ],
    )
    assert interior.read_bytes() == 0


# --------------------------------------------------------------- plumbing


def test_predict_by_bundle_applies_the_once_rule(monkeypatch):
    """The graph-level rule has to be reached through the real entry point."""
    bundles = [
        [_reader("C", "buf1", resident={"arg0_1"})],
        [_reader("D", "buf2", resident={"arg0_1"})],
    ]
    monkeypatch.setattr(
        cost_model, "group_features_by_bundle", lambda ops, feats: bundles
    )
    charged_once = sum(
        cost_model.predict_ops(b) for b in charge_boundary_reads_once(bundles)
    )
    charged_twice = sum(cost_model.predict_ops(b) for b in bundles)
    assert cost_model.predict_by_bundle([], {}) == pytest.approx(charged_once)
    assert charged_once < charged_twice


def test_a_boundary_reads_bytes_are_conserved_under_symbolic_residency():
    """The solver objective must stay linear in ``sym_is_lx``: residency moves a
    boundary read's bytes between the reader and the clone without changing their sum,
    so the variable's weight comes from where they are priced, not from how many."""
    sym = sympy.Symbol("is_lx_arg0", integer=True)
    boundary = ArgTraffic("arg0_1", "input", sym, ELEMS, is_boundary=True)
    interior = ArgTraffic("buf1", "input", sym, ELEMS, is_boundary=False)
    assert sym in sympy.sympify(boundary.hbm_elems()).free_symbols
    assert sympy.simplify(boundary.hbm_elems() + boundary.clone_in_elems()) == ELEMS
    assert sym in sympy.sympify(interior.hbm_elems()).free_symbols
    assert interior.clone_in_elems() == 0


def test_a_legacy_record_falls_back_to_the_arg_naming_convention():
    """Records captured before the field existed keep the name heuristic
    ``_fused_hbm_bytes`` already used to de-duplicate external reads."""
    op = _reader("C", "buf1", resident={"arg0_1"})
    d = cost_model.op_to_dict(op)
    for a in d["args"]:
        a.pop("is_boundary")
    back = cost_model.op_from_dict(d)
    assert [a.is_graph_boundary for a in back.args] == [False, True]
    assert (back.read_bytes(), back.clone_in_bytes()) == (0, BYTES)


def test_an_explicit_stamp_survives_the_round_trip():
    op = _reader("C", "buf1", resident={"arg0_1"})
    # An arg named like a graph input but stamped interior must NOT be charged: the
    # stamp is the answer, the name only the fallback.
    op.args[1].is_boundary = False
    back = cost_model.op_from_dict(cost_model.op_to_dict(op))
    assert back.args[1].is_boundary is False
    assert (back.read_bytes(), back.clone_in_bytes()) == (0, 0)


# --------------------------------------------------------------- stamping


class _FakeMutationLayout:
    """Stands in for ``MutationLayoutSHOULDREMOVE``: it answers for the buffer it
    writes into, and carries no ``device_layout`` / ``allocation`` of its own --
    both live on ``real_layout()``, the target's layout."""

    def __init__(self, target, real=None):
        self._target = target
        self._real = real

    def get_buffer(self):
        return SimpleNamespace(get_name=lambda: self._target)

    def real_layout(self):
        return self._real


def _op(name, layout):
    return SimpleNamespace(name=name, get_name=lambda: name, get_layout=lambda: layout)


def test_writes_graph_output_follows_the_mutation_target(monkeypatch):
    """A ``MutationLayoutSHOULDREMOVE`` op writes into ANOTHER buffer, and it is that
    target the graph returns -- ``x.add_(1); return x`` has op ``buf2`` writing
    ``arg0_1``. Keyed on the op's own name, the write would go uncharged."""
    monkeypatch.setattr(dcm, "MutationLayoutSHOULDREMOVE", _FakeMutationLayout)
    outputs = {"arg0_1"}
    assert dcm._writes_graph_output(_op("buf2", _FakeMutationLayout("arg0_1")), outputs)
    assert not dcm._writes_graph_output(
        _op("buf2", _FakeMutationLayout("buf1")), outputs
    )


def test_a_returned_input_has_no_output_side_write_to_charge():
    """``return x.t(), x*2`` puts ``arg0_1`` in BOTH name sets, but no op writes it --
    it reaches the model only as a read. The op that merely READS it must not be
    charged for a write it does not perform."""
    outputs = {"arg0_1", "buf0"}
    assert dcm._writes_graph_output(_op("buf0", object()), outputs)  # its own write
    assert not dcm._writes_graph_output(_op("buf1", object()), outputs)


def test_an_unreadable_op_is_unknown_not_authoritatively_interior(caplog):
    """An op the stamp cannot be computed for yields ``None``, and says so.

    ``False`` here is authoritative "interior write", and the output side has no
    naming-convention fallback to recover from a wrong one -- residency would free a
    store the graph boundary still performs, silently reinstating #4271. The only
    remaining signal is the log line, so both are pinned."""

    def _raises():
        raise RuntimeError("layout is gone")

    op = SimpleNamespace(
        name="buf_unreadable", get_name=lambda: "buf7", get_layout=_raises
    )
    with caplog.at_level(logging.WARNING, logger="spyre.inductor.cost_model"):
        assert dcm._writes_graph_output(op, {"arg0_1"}) is None
    assert "buf_unreadable" in caplog.text


def test_boundary_names_are_unavailable_without_a_graph():
    """The extractor also runs from offline tooling; a missing ``V.graph`` must leave
    args unstamped rather than raise."""
    assert dcm._graph_boundary_names() is None


def test_no_graph_leaves_args_unstamped_rather_than_stamping_them_false():
    """``None`` and ``False`` are NOT interchangeable here. ``False`` is authoritative,
    so it would suppress the naming-convention fallback -- and with it the external-read
    de-duplication in ``_fused_hbm_bytes``, which keys on the same predicate."""
    unstamped = ArgTraffic(
        name="arg0_1", role="input", is_lx=False, elems=ELEMS, is_boundary=None
    )
    stamped_false = ArgTraffic(
        name="arg0_1", role="input", is_lx=False, elems=ELEMS, is_boundary=False
    )
    assert unstamped.is_graph_boundary
    assert not stamped_false.is_graph_boundary


# ------------------------------------------------- stamping, through the extractor


class _StubGraph:
    """Minimal stand-in for ``GraphLowering``. ``extract_op_features`` asks a graph for
    the two boundary name sets and for buffers it may not resolve; everything else it
    reaches for is on the op."""

    def __init__(self, inputs, outputs):
        self.graph_input_names = list(inputs)
        self._outputs = list(outputs)

    def get_output_names(self):
        return list(self._outputs)

    def get_buffer(self, name):
        return None


def _extractable_op(name, reads):
    """An op the real extractor can walk: one HBM write and one read per name."""
    layout = SimpleNamespace(allocation=None, device_layout=None)
    return SimpleNamespace(
        name=name,
        data=None,
        get_name=lambda: name,
        get_operation_name=lambda: f"op_{name}",
        get_layout=lambda: layout,
        get_dtype=lambda: SimpleNamespace(itemsize=2),
        get_size=lambda: [64],
        get_read_writes=lambda: SimpleNamespace(
            reads=[SimpleNamespace(name=r, index=None) for r in reads],
            writes=[],
        ),
    )


@pytest.mark.parametrize("execution_cores", [16, 32])
def test_relayout_price_does_not_replace_execution_cores(monkeypatch, execution_cores):
    from dataclasses import replace

    import torch
    from torch._inductor.dependencies import MemoryDep
    from torch._inductor.ir import Pointwise
    from torch._inductor.virtualized import V, ops

    price = OpFeatures(
        name="lx_relayout",
        is_reduction=False,
        out_elems=64,
        cores=16,
        dtype_bytes=2,
        args=[],
        is_lx_relayout=True,
        relayout_cores=16,
        relayout_run_elems=8,
        relayout_split=8,
    )
    monkeypatch.setattr(dcm, "_relayout_features", lambda *_: price)
    op = _extractable_op("buf1", ["buf0"])
    row = sympy.Symbol("row", integer=True)
    op.data = Pointwise(
        device=torch.device("cpu"),
        dtype=torch.float16,
        inner_fn=lambda index: ops.load("buf0", index[0]),
        ranges=[64],
    )
    op.get_read_writes = lambda: SimpleNamespace(
        reads=[MemoryDep("buf0", row, (row,), (64,))],
        writes=[MemoryDep("buf1", row, (row,), (64,))],
    )
    graph = _StubGraph(inputs=[], outputs=[])
    graph.get_buffer = lambda name: _extractable_op(name, [])
    with V.set_graph_handler(graph):
        feature = dcm.extract_op_features(
            op, {row: execution_cores}, is_lx={"buf0": True, "buf1": True}
        )

    assert feature.cores == execution_cores
    assert feature.relayout_cores == 16
    assert feature.read_bytes() == feature.write_bytes() == 0
    params = CostParams()
    legacy = replace(feature, cores=16, relayout_cores=0)
    assert cost_model.relayout_ns(feature, params) == cost_model.relayout_ns(
        legacy, params
    )
    assert cost_model.predict_ops([feature], params) == cost_model.predict_ops(
        [legacy], params
    )


@pytest.mark.parametrize(
    "source_cores,destination_cores", [(16, 32), (32, 16), (32, 32)]
)
def test_relayout_features_keep_the_smaller_price_domain(
    monkeypatch, source_cores, destination_cores
):
    monkeypatch.setattr(dcm, "governing_run_split", lambda *_: (64, 8))
    feature = dcm.relayout_cost_features(
        object(),
        object(),
        source_cores,
        [512, 4096],
        512 * 4096,
        2,
        destination_num_cores=destination_cores,
    )
    assert feature.cores == source_cores
    assert feature.relayout_cores == min(source_cores, destination_cores)


def _stamps(op, graph):
    """{(role, name): is_boundary} as the real extractor stamps them under ``graph``."""
    from torch._inductor.virtualized import V

    with V.set_graph_handler(graph):
        feats = dcm.extract_op_features(op)
    return {(a.role, a.name): a.is_boundary for a in feats.args}


def test_extractor_reads_residency_from_is_lx(monkeypatch):
    from torch._inductor.virtualized import V
    from torch_spyre._inductor.scratchpad.plan_solver import CoreDivisionBuffer

    row, other, cores = sympy.symbols("row other cores", integer=True)
    output = CoreDivisionBuffer("buf1", 128, [0])
    source = CoreDivisionBuffer("buf0", 128, [0])
    is_lx = {output.name: output.sym_is_lx, source.name: source.sym_is_lx}
    op = _extractable_op("buf1", ["buf0", "outside"])
    rw = op.get_read_writes()
    rw.writes.append(SimpleNamespace(index=row))
    op.get_read_writes = lambda: rw
    monkeypatch.setattr(dcm, "iteration_space_from_op", lambda _: {row: 64})
    graph = _StubGraph(inputs=[], outputs=[])
    graph.get_buffer = lambda name: _extractable_op(name, [])
    # Store geometry is covered separately; this checks the buffer-data wiring.
    monkeypatch.setattr(dcm, "_indirect_write_elems", lambda *_: 32)
    with V.set_graph_handler(graph):
        feature = dcm.extract_op_features(op, {row: cores}, is_lx=is_lx)
    residency = {a.name: a.is_lx for a in feature.args}
    assert residency == {
        "op_buf1": output.sym_is_lx,
        "buf0": source.sym_is_lx,
        "outside": False,
    }
    assert feature.cores == cores


@pytest.mark.parametrize("is_graph_output", [True, False])
def test_a_tiled_graph_outputs_write_is_priced_in_full(monkeypatch, is_graph_output):
    """A graph output is written to HBM in full, one tile per trip, even when its
    tile is in LX. Its write once counted one tile only there, so more tiles always
    looked cheaper and the solve picked the most it could. An LX tile that does not
    leave the graph has no HBM write, and its ``elems`` is one tile."""
    from torch._inductor.virtualized import V

    row, tiles = sympy.symbols("row tiles", integer=True, positive=True)
    is_lx = sympy.Symbol("is_lx_buf1", integer=True, nonnegative=True)
    op = _extractable_op("buf1", ["arg0_1"])
    rw = op.get_read_writes()
    rw.writes.append(SimpleNamespace(index=row))
    op.get_read_writes = lambda: rw
    monkeypatch.setattr(dcm, "iteration_space_from_op", lambda _: {row: 64})
    monkeypatch.setattr(dcm, "_indirect_write_elems", lambda *_: None)
    graph = _StubGraph(
        inputs=["arg0_1"], outputs=["buf1"] if is_graph_output else ["buf9"]
    )
    with V.set_graph_handler(graph):
        feature = dcm.extract_op_features(
            op, {row: 1}, is_lx={"buf1": is_lx}, sym_tiling={row: tiles}
        )
    (output,) = [arg for arg in feature.args if arg.role == "output"]
    assert output.is_boundary is is_graph_output

    def at(expr, lx, count):
        return sympy.sympify(expr).subs({is_lx: lx, tiles: count})

    for count in (1, 2, 64):
        assert at(output.hbm_elems(), 0, count) == 64
        assert at(output.hbm_elems(), 1, count) == (64 if is_graph_output else 0)
        assert at(output.elems, 1, count) == (64 if is_graph_output else 64 // count)


def test_extractor_scales_the_output_by_the_padding_an_uneven_tiling_computes(
    monkeypatch,
):
    """An uneven candidate tiling runs its last tile into padding (#741 stage
    2): ``sym_padding`` scales the output's traffic and sets ``out_pad``, which
    the pointwise compute term reads, and leaves the reads alone, since a
    source the op advances through already holds the padded extent."""
    from torch._inductor.virtualized import V

    row = sympy.Symbol("row", integer=True)
    tile = sympy.Symbol("tile_buf1_o0", integer=True, positive=True)
    pad = sympy.Symbol("padding_buf1_o0", integer=True, nonnegative=True)
    is_lx = sympy.Symbol("is_lx_buf1", integer=True, nonnegative=True)
    op = _extractable_op("buf1", ["buf0"])
    rw = op.get_read_writes()
    rw.writes.append(SimpleNamespace(index=row))
    op.get_read_writes = lambda: rw
    monkeypatch.setattr(dcm, "iteration_space_from_op", lambda _: {row: 64})
    monkeypatch.setattr(dcm, "_indirect_write_elems", lambda *_: None)
    graph = _StubGraph(inputs=[], outputs=[])
    graph.get_buffer = lambda name: _extractable_op(name, [])

    def extract(**kwargs):
        with V.set_graph_handler(graph):
            return dcm.extract_op_features(
                op, {row: 1}, is_lx={"buf1": is_lx}, sym_tiling={row: tile}, **kwargs
            )

    def elems(feature):
        return {a.name: a.elems for a in feature.args}

    plain = extract()
    padded = extract(sym_padding={row: 1 + pad / 64})
    assert plain.out_pad == 1
    assert padded.out_pad == 1 + pad / 64
    assert elems(plain)["op_buf1"].free_symbols == {is_lx, tile}
    assert (
        sympy.simplify(
            elems(padded)["op_buf1"] - elems(plain)["op_buf1"] * (1 + pad / 64)
        )
        == 0
    )
    assert elems(padded)["buf0"] == elems(plain)["buf0"]


@pytest.mark.parametrize("placement", [None, {"buf0": True, "buf1": False}])
def test_extractor_without_buffers_keeps_committed_or_explicit_placement(placement):
    from torch._inductor.virtualized import V

    op = _extractable_op("buf1", ["buf0"])
    op.get_layout().allocation = {"lx": 0}
    graph = _StubGraph(inputs=[], outputs=[])
    graph.get_buffer = lambda name: _extractable_op(name, [])
    with V.set_graph_handler(graph):
        feature = dcm.extract_op_features(op, is_lx=placement)
    assert {a.name: a.is_lx for a in feature.args} == (
        {"op_buf1": True, "buf0": False}
        if placement is None
        else {"op_buf1": False, "buf0": True}
    )


def test_the_extractor_stamps_reads_of_graph_inputs():
    """Covers the wiring itself: without this, the stamping line could be deleted and
    every other test in this file would still pass."""
    graph = _StubGraph(inputs=["arg0_1"], outputs=["buf9"])
    stamps = _stamps(_extractable_op("buf1", ["arg0_1", "buf0"]), graph)
    assert stamps[("input", "arg0_1")] is True
    assert stamps[("input", "buf0")] is False


def _transport_flags(
    monkeypatch, used_ops, *, reduction_type=None, geometry=(128, 4096)
):
    """(transport_compute_read, transport_read_run_bytes) the real extractor stamps on an
    op whose body uses ``used_ops``. The source-run geometry has its own tests; it is
    stubbed so this pins only how the extractor decides the flag."""
    from torch._inductor.virtualized import V

    op = _extractable_op("buf1", ["buf0"])
    op.data = SimpleNamespace(
        reduction_type=reduction_type,
        inner_fn_opcount=lambda: SimpleNamespace(used_ops=set(used_ops)),
    )
    monkeypatch.setattr(dcm, "_transport_read_geometry", lambda *_: geometry)
    with V.set_graph_handler(_StubGraph(inputs=[], outputs=[])):
        feats = dcm.extract_op_features(op)
    return feats.transport_compute_read, feats.transport_read_run_bytes


def test_the_extractor_flags_an_arithmetic_read_and_not_a_copy_or_reduction(
    monkeypatch,
):
    """Covers the wiring itself: the pricing tests build ``OpFeatures`` by hand, so
    without this the extractor could stop setting ``transport_compute_read`` and every
    other test would still pass."""
    assert _transport_flags(monkeypatch, {"load", "tanh"}) == (True, 128)
    assert _transport_flags(monkeypatch, {"load"}) == (False, 128)
    # A reduction is not a one-input arithmetic read: it is never transport-priced.
    assert _transport_flags(monkeypatch, {"load", "add"}, reduction_type="sum") == (
        False,
        None,
    )
    # No proven source run, nothing to price.
    assert _transport_flags(monkeypatch, {"load", "tanh"}, geometry=(None, None)) == (
        False,
        None,
    )


def test_the_extractor_stamps_the_write_of_a_graph_output():
    graph = _StubGraph(inputs=["arg0_1"], outputs=["buf1"])
    assert _stamps(_extractable_op("buf1", ["arg0_1"]), graph)[("output", "op_buf1")]
    graph = _StubGraph(inputs=["arg0_1"], outputs=["buf9"])
    assert not _stamps(_extractable_op("buf1", ["arg0_1"]), graph)[
        ("output", "op_buf1")
    ]


def test_the_extractor_leaves_an_unreadable_write_unstamped(monkeypatch):
    """Through the real extractor: a mutation layout whose target cannot be resolved
    (the shape of failure that keeps ``op.get_layout()`` itself usable) must reach
    ``ArgTraffic`` as ``None``, not ``False``."""

    class _BrokenMutationLayout:
        allocation = None
        device_layout = None

        def get_buffer(self):
            raise RuntimeError("target buffer is gone")

    op = _extractable_op("buf_broken_target", ["arg0_1"])
    op.get_layout = lambda: _BrokenMutationLayout()
    graph = _StubGraph(inputs=["arg0_1"], outputs=["buf9"])
    monkeypatch.setattr(dcm, "MutationLayoutSHOULDREMOVE", _BrokenMutationLayout)
    assert _stamps(op, graph)[("output", "op_buf_broken_target")] is None


def test_a_buffer_that_is_both_input_and_output_is_stamped_per_role():
    """``x.add_(1); return x``: the read of ``arg0_1`` and the write that returns it are
    two distinct transfers, and resolving the stamp per (arg, role) is what keeps them
    from colliding."""
    graph = _StubGraph(inputs=["arg0_1"], outputs=["arg0_1", "buf1"])
    stamps = _stamps(_extractable_op("buf1", ["arg0_1"]), graph)
    assert stamps[("input", "arg0_1")] is True
    assert stamps[("output", "op_buf1")] is True


def test_the_per_arg_io_breakdown_sums_to_its_own_total():
    """``LAST_IO`` feeds ``profile_ops.py``, whose printed lines ``parse_sweep_logs.py``
    reads back. Its per-arg ``hbm_counted`` must use the same accounting as the total it
    is printed beside -- a resident boundary arg is the case where the two can diverge."""
    from torch_spyre._inductor import dump_cost_model as reports

    feats = [_reader("C", "buf1", resident={"arg0_1"})]
    reports._record_last_io(feats)
    counted = sum(a["hbm_counted"] for o in reports.LAST_IO["ops"] for a in o["args"])
    # The clone-in load of the resident input, plus the write of the HBM output.
    assert counted == reports.LAST_IO["hbm_bytes"] == 2 * BYTES


def _indirect_store(cores=1, is_lx=False, **kwargs):
    return OpFeatures(
        name="store",
        is_reduction=False,
        out_elems=65536,
        cores=cores,
        dtype_bytes=2,
        is_indirect_store=True,
        args=[ArgTraffic("cache", "output", is_lx, 65536, is_boundary=False)],
        **kwargs,
    )


def test_store_core_rate_and_saturation():
    params = CostParams()
    assert params.store_gbps_per_core == 30.0
    for cores in (1, 2, 4, 5, 8, 16, 32):
        store = _indirect_store(cores)
        expected = store.write_bytes() * (
            1 / min(params.bw_peak_gbps, cores * 30) - 1 / params.bw_peak_gbps
        )
        assert cost_model._store_core_excess_ns([store], params) == pytest.approx(
            expected
        )
    assert cost_model._store_core_excess_ns([_indirect_store(5)], params) == 0
    assert (
        cost_model._store_core_excess_ns(
            [_indirect_store()], CostParams(store_gbps_per_core=0)
        )
        == 0
    )


def test_store_rate_does_not_change_other_ops():
    store = _indirect_store()
    store.is_indirect_store = False
    for reduction in (False, True):
        store.is_reduction = reduction
        assert cost_model.predict_ops([store]) == cost_model.predict_ops(
            [store], CostParams(store_gbps_per_core=0)
        )
    store.is_matmul = store.is_indirect_store = True
    assert cost_model._store_core_excess_ns([store], CostParams()) == 0


def test_store_symbolic_cost_matches_concrete():
    params = CostParams()
    cores_symbol = sympy.symbols("cores", integer=True)
    feature = _indirect_store(cores_symbol)
    expression = cost_model._store_core_excess_ns([feature], params)
    for cores in (1, 2, 4, 5, 8, 16, 32):
        expected = cost_model._store_core_excess_ns([_indirect_store(cores)], params)
        assert float(expression.xreplace({cores_symbol: cores})) == pytest.approx(
            expected
        )


def test_store_cost_composes_with_bundle_and_is_reported(monkeypatch):
    store = _indirect_store()
    # Store and reduction may coexist in a bundle; only the store is adjusted.
    reduction = _writer("buf9", is_boundary=False, resident=True)
    reduction.is_reduction = True
    bundles = [[store, reduction]]
    monkeypatch.setattr(cost_model, "group_features_by_bundle", lambda *_: bundles)
    before = cost_model.predict_by_bundle([], {}, CostParams(store_gbps_per_core=0))
    after = cost_model.predict_by_bundle([], {}, CostParams())
    extra = cost_model._store_core_excess_ns([store], CostParams())
    assert after - before == pytest.approx(extra)
    assert f"indirect-store core limit: +{extra / 1000:.2f} us" in cost_model.explain(
        [store]
    )


# ------------------------------------------- a topk over a non-stick dim (#6753)


def _outer_reduction(name, cores=1):
    """``[8, 128, 1024]`` fp16 reduced over dim 1, as ``torch.topk(x, 1, dim=1)``."""
    return OpFeatures(
        name=name,
        is_reduction=True,
        out_elems=8 * 1024,
        cores=cores,
        dtype_bytes=2,
        hbm_pattern="reduce_outer",
        args=[
            ArgTraffic("buf0", "output", False, 8 * 1024, is_boundary=True),
            ArgTraffic("arg0_1", "input", False, 8 * 128 * 1024, is_boundary=True),
        ],
    )


@pytest.mark.parametrize("name", ["topkvalue", "topkindex"])
def test_outer_topk_rate_steps_up_with_the_cores(name):
    params = CostParams()
    assert params.bw_topk_outer_gbps == {1: 6.6, 2: 12.5, 32: 30.0}
    rates = {1: 6.6, 2: 12.5, 3: 12.5, 4: 12.5, 8: 12.5, 16: 12.5, 31: 12.5, 32: 30.0}
    for cores, rate in rates.items():
        op = _outer_reduction(name, cores)
        assert cost_model.predict_ops([op], params) == pytest.approx(
            (op.read_bytes() + op.write_bytes()) / rate
        )


def test_outer_topk_never_gets_slower_with_more_cores():
    """The flat rate made every split a tie, and the short-burst charge then
    made the fastest ones look slower (#6753)."""
    prices = [
        cost_model.predict_ops([_outer_reduction("topkvalue", cores)])
        for cores in (1, 2, 4, 8, 16, 32)
    ]
    assert prices == sorted(prices, reverse=True)
    assert prices[0] > prices[1] > prices[-1]


def test_outer_topk_symbolic_cost_matches_concrete():
    cores_symbol = sympy.symbols("cores", integer=True, positive=True)
    expression = cost_model.predict_ops([_outer_reduction("topkvalue", cores_symbol)])
    assert expression.free_symbols == {cores_symbol}
    for cores in (1, 2, 3, 4, 8, 16, 31, 32):
        expected = cost_model.predict_ops([_outer_reduction("topkvalue", cores)])
        assert float(expression.xreplace({cores_symbol: cores})) == pytest.approx(
            expected
        )


def test_the_topk_rate_leaves_other_outer_reductions_on_the_flat_rate():
    params = CostParams()
    cores_symbol = sympy.symbols("cores", integer=True, positive=True)
    for cores in (1, 8, 32, cores_symbol):
        op = _outer_reduction("sum", cores)
        assert cost_model.predict_ops([op], params) == pytest.approx(
            (op.read_bytes() + op.write_bytes()) / params.bw_reduce_outer_gbps
        )


def test_an_empty_topk_table_restores_the_flat_rate():
    params = CostParams(bw_topk_outer_gbps={})
    cores_symbol = sympy.symbols("cores", integer=True, positive=True)
    for cores in (1, 32, cores_symbol):
        op = _outer_reduction("topkvalue", cores)
        assert cost_model.predict_ops([op], params) == pytest.approx(
            (op.read_bytes() + op.write_bytes()) / params.bw_reduce_outer_gbps
        )


def test_a_topk_that_is_not_an_outer_reduction_keeps_its_model():
    op = _outer_reduction("topkvalue", 8)
    op.hbm_pattern = ""
    assert cost_model.predict_ops([op]) == cost_model.predict_ops(
        [op], CostParams(bw_topk_outer_gbps={})
    )


# ------------------------------------------- sizing and placing a mutating write


def test_the_wrapper_answers_neither_question_itself():
    """What makes the fake above faithful, and the defect silent: the real class
    defines neither attribute and no ``__getattr__`` to synthesize one, so reading
    them off it returns ``None`` rather than raising."""
    from torch._inductor.ir import MutationLayoutSHOULDREMOVE

    assert not hasattr(MutationLayoutSHOULDREMOVE, "device_layout")
    assert not hasattr(MutationLayoutSHOULDREMOVE, "allocation")
    assert not hasattr(MutationLayoutSHOULDREMOVE, "__getattr__")


def test_device_dims_come_from_the_mutation_target(monkeypatch):
    monkeypatch.setattr(dcm, "MutationLayoutSHOULDREMOVE", _FakeMutationLayout)
    target = SimpleNamespace(device_layout=SimpleNamespace(device_size=[4, 128]))
    assert dcm._device_dims(_FakeMutationLayout("buf1", target)) == [4, 128]


def test_residency_comes_from_the_mutation_target(monkeypatch):
    """The planner stamps ``allocation`` on the target's ``FixedTiledLayout``, never
    on the wrapper -- so a write into a resident target is HBM traffic unless the
    wrapper is resolved."""
    monkeypatch.setattr(dcm, "MutationLayoutSHOULDREMOVE", _FakeMutationLayout)
    resident = SimpleNamespace(allocation={"lx": 0})
    assert dcm._mem_of_layout(_FakeMutationLayout("buf1", resident)) == "lx"
    assert dcm._mem_of_layout(_FakeMutationLayout("buf1", SimpleNamespace())) == "hbm"


def test_the_extractor_sizes_and_places_a_mutating_write_by_its_target(monkeypatch):
    """End to end, on the shape where the two errors bite: a target whose last dim is
    stick-unaligned (100 fp16 -> 128) and LX-resident. Off the wrapper the write is
    100 elements of HBM; off the target it is 128 elements of LX."""
    monkeypatch.setattr(dcm, "MutationLayoutSHOULDREMOVE", _FakeMutationLayout)
    target = SimpleNamespace(
        device_layout=SimpleNamespace(device_size=[128]), allocation={"lx": 0}
    )
    op = _extractable_op("buf1", ["arg0_1"])
    op.get_size = lambda: [100]
    op.get_layout = lambda: _FakeMutationLayout("arg0_1", target)

    from torch._inductor.virtualized import V

    with V.set_graph_handler(_StubGraph(inputs=["arg0_1"], outputs=["buf9"])):
        feats = dcm.extract_op_features(op)

    write = next(a for a in feats.args if a.role == "output")
    assert (write.elems, write.dims, write.logical) == (128, [128], [100])
    assert write.is_lx is True


def test_an_unresolvable_target_falls_back_rather_than_raising(monkeypatch, caplog):
    """Both helpers are best-effort: an op whose target buffer cannot be reached keeps
    the pre-existing logical-dims / HBM answer instead of breaking extraction (the
    extractor-level case is pinned by the unreadable-write test above). Degraded
    numbers are indistinguishable downstream from correct ones, so the log line is
    the only signal that they are degraded -- as on the graph-output side."""

    class _BrokenTarget(_FakeMutationLayout):
        target = SimpleNamespace(name="buf_gone")

        def real_layout(self):
            raise RuntimeError("target buffer is gone")

    monkeypatch.setattr(dcm, "MutationLayoutSHOULDREMOVE", _BrokenTarget)
    logging_utils._warned_once.discard((dcm.logger.name, "mutation-target:buf_gone"))
    with caplog.at_level(logging.WARNING, logger="spyre.inductor.cost_model"):
        assert dcm._device_dims(_BrokenTarget("buf1")) is None
        assert dcm._mem_of_layout(_BrokenTarget("buf1")) == "hbm"
    assert "buf_gone" in caplog.text
    # Keyed on the target, so the second helper's identical failure stays quiet.
    assert len(caplog.records) == 1


# ------------------------------------------- effective bandwidth under residency


def _bw_arg(name, role, logical, *, broadcast=False):
    elems = 1
    for size in logical:
        elems *= size
    return ArgTraffic(
        name=name,
        role=role,
        is_lx=False,
        elems=elems,
        broadcast=broadcast,
        dims=list(logical),
        logical=list(logical),
        is_boundary=False,
    )


def _bw_op(name, args, **kwargs):
    out = next(a for a in args if a.role == "output")
    return OpFeatures(
        name=name,
        is_reduction=False,
        out_elems=out.elems,
        cores=32,
        dtype_bytes=DTYPE,
        args=args,
        **kwargs,
    )


def _restickify():
    return [
        _bw_op(
            "clone",
            [_bw_arg("x", "input", [512, 256]), _bw_arg("y", "output", [256, 512])],
            hbm_pattern="restickify",
        )
    ]


def _row_broadcast():
    return [
        _bw_op(
            "add",
            [
                _bw_arg("x", "input", [256, 512]),
                _bw_arg("b", "input", [1, 512], broadcast=True),
                _bw_arg("y", "output", [256, 512]),
            ],
        )
    ]


def _cat1():
    return [
        _bw_op(
            "cat",
            [_bw_arg("x", "input", [256, 512]), _bw_arg("y", "output", [256, 4, 512])],
        )
    ]


def _broadcast_then_pointwise():
    # The broadcast op's override replaces the whole bundle's model, so whether it
    # applies decides between the per-op and the fused bundle-level pricing.
    return _row_broadcast() + [
        _bw_op(
            "mul",
            [
                _bw_arg("y", "input", [256, 512]),
                _bw_arg("z", "input", [256, 512]),
                _bw_arg("w", "output", [256, 512]),
            ],
        )
    ]


@pytest.mark.parametrize(
    "bundle", [_restickify, _row_broadcast, _cat1, _broadcast_then_pointwise]
)
def test_effective_bandwidth_under_symbolic_residency_matches_every_placement(bundle):
    """An undecided residency must price exactly what the decided one does.

    The per-op bandwidth overrides (a restickify's, a broadcast operand's, a stick-plane
    transport's) once gave up on any symbolic ``is_lx`` and fell back to the peak-rate
    model, so the solver's objective priced these ops differently from the concrete
    model. Some overrides only apply while particular args are in HBM, so every 0/1
    placement is checked, not just one."""
    _check_every_placement(bundle())


def _check_every_placement(ops):
    params = CostParams()
    names = list(dict.fromkeys(a.name for op in ops for a in op.args))
    symbols = {
        n: sympy.Symbol(f"is_lx_{n}", integer=True, nonnegative=True) for n in names
    }

    def placed(residency):
        return [
            dataclasses.replace(
                op,
                args=[dataclasses.replace(a, is_lx=residency[a.name]) for a in op.args],
            )
            for op in ops
        ]

    symbolic = sympy.sympify(cost_model.predict_ops(placed(symbols), params=params))
    assert symbolic.free_symbols, "residency should stay a decision in the price"
    for bits in itertools.product((False, True), repeat=len(names)):
        residency = dict(zip(names, bits))
        concrete = cost_model.predict_ops(placed(residency), params=params)
        value = float(symbolic.subs({symbols[n]: int(v) for n, v in residency.items()}))
        assert value == pytest.approx(concrete, rel=1e-12), residency


# --------------------------------------- compute-bound pointwise ops (#6330)


def _pointwise(compute_op, cores=1, lx=True, dtype_bytes=4):
    """One pointwise op on ``[8, 131072]``, its operand and result in LX or HBM."""
    elems = 8 * 131072
    return OpFeatures(
        name="mul",
        is_reduction=False,
        out_elems=elems,
        cores=cores,
        dtype_bytes=dtype_bytes,
        compute_op=compute_op,
        args=[
            ArgTraffic("buf1", "output", lx, elems),
            ArgTraffic("buf0", "input", lx, elems),
        ],
    )


def test_the_measured_pointwise_rates():
    assert CostParams().pointwise_core_ns_per_elem == {
        "mul:int32": 1.87,
        "add:int32": 0.43,
        "truediv:float16": 0.44,
    }


@pytest.mark.parametrize("compute_op", ["mul:int32", "add:int32", "truediv:float16"])
def test_an_lx_resident_pointwise_op_costs_its_per_core_work(compute_op):
    """With every operand in LX the memory terms are zero, and the op was free
    on any number of cores (#6330)."""
    params = CostParams()
    rate = params.pointwise_core_ns_per_elem[compute_op]
    for cores in (1, 2, 4, 8, 16, 32):
        op = _pointwise(compute_op, cores)
        assert cost_model.predict_ops([op], params) == pytest.approx(
            op.out_elems * rate / cores
        )


def test_pointwise_compute_overlaps_the_memory_time():
    """The kernel takes the longer of its compute and its memory time."""
    params = CostParams()
    for cores in (1, 2, 4, 8, 16, 32):
        memory = cost_model.predict_ops([_pointwise("", cores, lx=False)], params)
        compute = 8 * 131072 * 1.87 / cores
        assert cost_model.predict_ops(
            [_pointwise("mul:int32", cores, lx=False)], params
        ) == pytest.approx(max(memory, compute))
    assert compute < memory  # memory-bound at 32 cores, as measured


def test_pointwise_compute_of_a_bundle_adds_up():
    params = CostParams()
    ops = [_pointwise("mul:int32", 4), _pointwise("add:int32", 8)]
    assert cost_model.predict_ops(ops, params) == pytest.approx(
        8 * 131072 * (1.87 / 4 + 0.43 / 8)
    )


def test_pointwise_compute_symbolic_cost_matches_concrete():
    cores_symbol = sympy.symbols("cores", integer=True, positive=True)
    for lx in (True, False):
        expression = cost_model.predict_ops(
            [_pointwise("mul:int32", cores_symbol, lx=lx)]
        )
        assert expression.free_symbols == {cores_symbol}
        for cores in (1, 2, 3, 8, 32):
            expected = cost_model.predict_ops([_pointwise("mul:int32", cores, lx=lx)])
            assert float(expression.xreplace({cores_symbol: cores})) == pytest.approx(
                expected
            )


@pytest.mark.parametrize("compute_op", ["", "mul:float16", "exp:float16"])
def test_an_unlisted_pointwise_op_has_no_compute_term(compute_op):
    for lx in (True, False):
        for cores in (1, 32):
            assert cost_model.predict_ops(
                [_pointwise(compute_op, cores, lx=lx)]
            ) == cost_model.predict_ops([_pointwise("", cores, lx=lx)])


def test_pointwise_compute_counts_the_padding_an_uneven_tile_computes():
    """An uneven tiling runs the last tile into padding (#741 stage 2): the op
    computes ``out_pad`` times its output, symbolically during the solve."""
    params = CostParams()
    pad = sympy.Symbol("padding_buf1_o0", integer=True, nonnegative=True)
    op = _pointwise("mul:int32", 4)
    plain = cost_model.predict_ops([op], params)
    op.out_pad = 1 + pad / 10
    expression = cost_model.predict_ops([op], params)
    assert expression.free_symbols == {pad}
    assert float(expression.xreplace({pad: 0})) == pytest.approx(plain)
    assert float(expression.xreplace({pad: 2})) == pytest.approx(plain * 1.2)


def test_an_empty_pointwise_table_disables_the_term():
    params = CostParams(pointwise_core_ns_per_elem={})
    assert cost_model.predict_ops([_pointwise("mul:int32", 1)], params) == 0


def _lowered(used_ops, dtype="torch.int32"):
    return SimpleNamespace(
        data=SimpleNamespace(
            inner_fn_opcount=lambda: SimpleNamespace(used_ops=set(used_ops))
        ),
        get_dtype=lambda: dtype,
    )


@pytest.mark.parametrize(
    "used_ops, dtype, expected",
    [
        ({"load", "mul"}, "torch.int32", "mul:int32"),
        ({"load", "truediv"}, "torch.float16", "truediv:float16"),
        ({"mul"}, "torch.int32", "mul:int32"),
        ({"load"}, "torch.int32", ""),  # a plain copy
        ({"load", "mul", "add"}, "torch.int32", ""),  # a fused body
    ],
)
def test_compute_op_names_a_single_op_pointwise_body(used_ops, dtype, expected):
    assert dcm._compute_op(_lowered(used_ops, dtype), False) == expected


def test_compute_op_is_empty_for_a_reduction_a_matmul_or_an_op_without_a_body():
    assert dcm._compute_op(_lowered({"load", "mul"}), True) == ""
    assert dcm._compute_op(SimpleNamespace(), False) == ""
