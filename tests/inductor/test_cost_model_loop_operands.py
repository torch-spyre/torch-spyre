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

"""Pricing of operands a loop reads again on every iteration.

Forced core divisions of an SDPA K/V scan (B2/B4 x H16, D64) ranked by measured
time against the co-optimizer's objective agreed on 17 of 48 pairs. Two terms
were inverted: a K/V block replicated by a query split was charged per core,
although those splits measured fastest, and an online-softmax carry left in HBM
was charged at the peak rate, although keeping it resident halved the time.
"""

import dataclasses

import pytest
import sympy
import torch
import torch.nn.functional as F

import torch_spyre  # noqa: F401
import torch_spyre._inductor.decompositions as decompositions
from torch_spyre._inductor import config
from torch_spyre._inductor import cost_model_pass as cmp
from torch_spyre._inductor.cost_model import (
    ArgTraffic,
    CostParams,
    OpFeatures,
    _eff_bw_cases,
    _fused_hbm_bytes,
    _loop_repeated_read_excess_ns,
    _loop_reread_base_bytes,
    _loop_reread_bytes,
    _read_burst_excess_ns,
    _replicated_operand_reads,
    explain,
    predict_ops,
)

ELEMS = 4096
TRIPS = 8


def _carry_reader(*, resident, broadcast=False, loop_factor=TRIPS, matmul=False):
    carry = ArgTraffic(
        name="buf16",
        role="input",
        is_lx=resident,
        elems=ELEMS,
        broadcast=broadcast,
        loop_factor=loop_factor,
    )
    out = ArgTraffic(
        name="buf21", role="output", is_lx=True, elems=ELEMS, loop_factor=TRIPS
    )
    return OpFeatures(
        name="mul",
        is_reduction=False,
        out_elems=ELEMS,
        cores=32,
        dtype_bytes=2,
        args=[out, carry],
        is_matmul=matmul,
        loop_trip=TRIPS,
    )


def test_an_hbm_carry_pays_the_repeated_pass_rate():
    p = CostParams()
    per_byte = 1 / p.loop_reread_gbps - 1 / p.bw_peak_gbps
    excess = _loop_repeated_read_excess_ns([_carry_reader(resident=False)], p)
    assert excess == ELEMS * (TRIPS - 1) * 2 * per_byte


def test_resident_broadcast_single_pass_and_matmul_operands_pay_nothing():
    p = CostParams()
    for op in (
        _carry_reader(resident=True),
        _carry_reader(resident=False, broadcast=True),
        _carry_reader(resident=False, loop_factor=1),
        _carry_reader(resident=False, matmul=True),
    ):
        assert _loop_repeated_read_excess_ns([op], p) == 0


def test_the_excess_is_linear_in_symbolic_residency_and_can_be_disabled():
    is_lx = sympy.Symbol("is_lx_buf16", integer=True)
    p = CostParams()
    excess = _loop_repeated_read_excess_ns([_carry_reader(resident=is_lx)], p)
    spilled = _loop_repeated_read_excess_ns([_carry_reader(resident=False)], p)
    assert sympy.simplify(excess - spilled * (1 - is_lx)) == 0
    off = dataclasses.replace(p, loop_reread_gbps=0.0)
    assert _loop_repeated_read_excess_ns([_carry_reader(resident=False)], off) == 0


def test_the_excess_follows_a_candidate_tile_count():
    # The co-optimizer prices a tileable op with its undecided tile count, so an
    # invariant input's loop factor is a tile-count symbol.
    tiles = sympy.Symbol("tile_buf21_o0", integer=True, positive=True)
    p = CostParams()
    excess = _loop_repeated_read_excess_ns(
        [_carry_reader(resident=False, loop_factor=tiles)], p
    )
    assert excess.xreplace({tiles: 1}) == 0
    assert excess.xreplace({tiles: TRIPS}) == _loop_repeated_read_excess_ns(
        [_carry_reader(resident=False)], p
    )


def test_predict_and_explain_include_the_excess():
    p = CostParams()
    spilled, resident = _carry_reader(resident=False), _carry_reader(resident=True)
    gap = predict_ops([spilled], p) - predict_ops([resident], p)
    assert gap >= _loop_repeated_read_excess_ns([spilled], p)
    assert "loop-repeated reads" in explain([spilled], p)


def test_extractor_shares_a_loop_repeated_replicated_matmul_operand(monkeypatch):
    """A multi-block SDPA scan: the QK^T and P@V bmms run once per K/V block, and
    a split of their query rows replicates the K/V operand. Every such operand is
    stamped as one shared load; replicated operands outside a loop keep their
    per-core price (``test_cost_model_replication``)."""
    captured: dict = {}
    real = cmp.extract_op_features

    def spy(op, program=None):
        feats = real(op, program=program)
        captured[op.get_name()] = feats
        return feats

    monkeypatch.setattr(cmp, "extract_op_features", spy)
    select = decompositions._select_sdpa_tiling

    def four_blocks(**kwargs):
        c = select(**kwargs)
        return dataclasses.replace(
            c,
            strategy="work_divided_tiled",
            num_batch_tiles=1,
            num_head_tiles=1,
            num_group_tiles=1,
            num_q_tiles=1,
            q_tile_size=kwargs["max_seqlen_q"],
            num_kv_blocks=4,
            kv_block_size=kwargs["max_seqlen_kv"] // 4,
            kv_blocks_per_loop_group=4,
        )

    monkeypatch.setattr(decompositions, "_select_sdpa_tiling", four_blocks)
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, 256, 64, dtype=torch.float16) for _ in range(3))
    torch._inductor.codecache.FxGraphCache.clear()
    torch._dynamo.reset()
    with config.patch({"lx_planning": False, "cost_model": "1"}):
        out = torch.compile(F.scaled_dot_product_attention, dynamic=False)(
            q.to("spyre"), k.to("spyre"), v.to("spyre")
        )
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
    assert torch.allclose(out.cpu().float(), ref, rtol=2e-2, atol=2e-2)

    looped = [
        a
        for f in captured.values()
        if f.is_matmul
        for a in f.args
        if a.role == "input" and a.loop_factor > 1 and a.replication != 1
    ]
    assert looped, {n: f.is_matmul for n, f in captured.items()}
    assert all(a.broadcast for a in looped), [(a.name, a.replication) for a in looped]


# ------------------------------------------------------------ burst pricing


def _streamed(run_bytes, *, resident=False):
    arg = ArgTraffic(
        name="buf0",
        role="input",
        is_lx=resident,
        elems=ELEMS * 64,
        read_run_bytes=run_bytes,
    )
    out = ArgTraffic(name="buf1", role="output", is_lx=True, elems=ELEMS * 64)
    return OpFeatures(
        name="add",
        is_reduction=False,
        out_elems=ELEMS * 64,
        cores=32,
        dtype_bytes=2,
        args=[out, arg],
    )


def test_short_bursts_cost_requests_and_32_stick_bursts_do_not():
    p = CostParams()
    stick = p.transport_dma_word_bytes
    full = _read_burst_excess_ns([_streamed(32 * stick)], p)
    one = _read_burst_excess_ns([_streamed(stick)], p)
    assert full == 0
    assert one > 0
    # A longer run never costs more requests.
    costs = [_read_burst_excess_ns([_streamed(n * stick)], p) for n in (1, 2, 4, 8, 32)]
    assert costs == sorted(costs, reverse=True)


def test_resident_or_unproven_reads_pay_no_burst_excess():
    p = CostParams()
    stick = p.transport_dma_word_bytes
    assert _read_burst_excess_ns([_streamed(stick, resident=True)], p) == 0
    assert _read_burst_excess_ns([_streamed(None)], p) == 0


def test_burst_excess_follows_a_symbolic_split():
    split = sympy.Symbol("split_buf0_d0", integer=True, positive=True)
    p = CostParams()
    stick = p.transport_dma_word_bytes
    expr = _read_burst_excess_ns([_streamed(64 * stick / split)], p)
    assert float(expr.xreplace({split: 32})) > float(expr.xreplace({split: 1}))


@pytest.mark.parametrize("broadcast", [False, True])
def test_burst_price_agrees_before_and_after_replication_is_chosen(broadcast):
    replication, split = sympy.symbols(
        "split_bmm_m split_bmm_n", integer=True, positive=True
    )
    resident = sympy.Symbol("is_lx_buf0", integer=True)
    p = CostParams()
    op = _streamed(8 * p.transport_dma_word_bytes / split, resident=resident)
    arg = dataclasses.replace(
        op.args[1], replication=replication, broadcast=broadcast, loop_factor=TRIPS
    )
    op = dataclasses.replace(op, args=[op.args[0], arg])
    expr = sympy.sympify(_read_burst_excess_ns([op], p))
    for replicas in (1, 2, 8):
        for divisor in (1, 8, 16):
            for is_lx in (False, True):
                concrete_arg = dataclasses.replace(
                    arg,
                    replication=replicas,
                    read_run_bytes=8 * p.transport_dma_word_bytes / divisor,
                    is_lx=is_lx,
                )
                concrete = dataclasses.replace(op, args=[op.args[0], concrete_arg])
                expected = float(_read_burst_excess_ns([concrete], p))
                actual = float(
                    expr.xreplace(
                        {replication: replicas, split: divisor, resident: int(is_lx)}
                    )
                )
                assert actual == pytest.approx(expected)
                if is_lx or (not broadcast and replicas > 1):
                    assert expected == 0
                elif divisor >= 8:
                    assert expected > 0


def test_cpsat_keeps_the_burst_price_when_replication_resolves_to_one():
    cp_model = pytest.importorskip("ortools.sat.python.cp_model")
    from torch_spyre._inductor.scratchpad.cpsat_expr_printer import _SympyExprToCpSat

    replication, split = sympy.symbols(
        "split_bmm_m split_bmm_n", integer=True, positive=True
    )
    resident = sympy.Symbol("is_lx_buf0", integer=True)
    p = CostParams()
    op = _streamed(8 * p.transport_dma_word_bytes / split, resident=resident)
    arg = dataclasses.replace(op.args[1], replication=replication)
    op = dataclasses.replace(op, args=[op.args[0], arg])
    expr = sympy.sympify(_read_burst_excess_ns([op], p))
    model = cp_model.CpModel()
    variables = {
        replication.name: model.new_int_var(1, 2, replication.name),
        split.name: model.new_int_var(1, 8, split.name),
        resident.name: model.new_bool_var(resident.name),
    }
    model.minimize(_SympyExprToCpSat(model, variables, {}).convert(expr))
    solver = cp_model.CpSolver()
    for replicas, divisor, is_lx in ((1, 1, 0), (1, 8, 0), (2, 8, 0), (1, 8, 1)):
        fixed = model.clone()
        for symbol, value in (
            (replication, replicas),
            (split, divisor),
            (resident, is_lx),
        ):
            fixed.add(variables[symbol.name] == value)
        concrete_arg = dataclasses.replace(
            arg,
            replication=replicas,
            read_run_bytes=8 * p.transport_dma_word_bytes / divisor,
            is_lx=bool(is_lx),
        )
        concrete = dataclasses.replace(op, args=[op.args[0], concrete_arg])
        expected = float(_read_burst_excess_ns([concrete], p))
        assert solver.solve(fixed) == cp_model.OPTIMAL
        assert solver.objective_value == pytest.approx(expected, abs=1)


# ------------------------------------------------- stick-plane run geometry


def test_stick_plane_geometry_measures_the_source_burst():
    from torch_spyre._inductor import cost_features as dcm

    b, h, s, d = sympy.symbols("b h s d", integer=True, nonnegative=True)
    # Granite's interleaved query [B, S, H, D] as the device stores it:
    # [H, S, D/64 planes, B, 64 lanes].
    coords = [h, s, sympy.floor(d / 64), b, sympy.Mod(d, 64)]
    dims = [32, 512, 2, 2, 64]
    space = {b: 2, h: 32, s: 512, d: 128}

    def run(slices):
        return dcm._contiguous_device_run(
            coords, dims, space, slices, stick_planes=True
        )

    assert run({}) == 2 * 32 * 512 * 128
    assert run({h: 16}) == 2 * 2 * 512 * 128
    # B sits inside the stick plane, so splitting it leaves one-stick bursts.
    assert run({b: 2}) == 64
    # The transport term keeps its default: no stick-plane walk.
    assert dcm._contiguous_device_run(coords, dims, space, {}) is None


# ---------------------------------------------------- batched matmul splits


def _bmm(monkeypatch, batch, batch_split, m_extent, m_split, loop_trip=8):
    from torch_spyre._inductor import cost_model as cm

    op = OpFeatures(
        name="bmm",
        is_reduction=True,
        out_elems=ELEMS,
        cores=32,
        dtype_bytes=2,
        args=[],
        is_matmul=True,
        loop_trip=loop_trip,
    )
    monkeypatch.setattr(
        cm,
        "_matmul_axes_for_split_cost",
        lambda o: (
            (batch, batch_split),
            (m_extent, m_split),
            (512, 1),
            (128, 1),
            True,
        ),
    )
    return cm, op


def test_batch_split_charges_the_m_split_it_gives_up(monkeypatch):
    p = CostParams()
    rate = p.mm_batch_split_ns_per_step
    # 1024 rows allow an 8-way M split at 128 rows per core; batch 4 x M 2
    # forgoes two steps of M.
    cm, op = _bmm(monkeypatch, 16, 4, 1024, 2)
    assert cm._matmul_batch_split_ns([op], p) == rate * 8 * 2
    # All 8 useful M ways taken: the batch split gives nothing up.
    cm, op = _bmm(monkeypatch, 16, 4, 1024, 8)
    assert cm._matmul_batch_split_ns([op], p) == 0
    # No batch split, nothing to charge however little M is split.
    cm, op = _bmm(monkeypatch, 16, 1, 1024, 1)
    assert cm._matmul_batch_split_ns([op], p) == 0


def test_short_m_caps_the_charge_at_the_row_bound(monkeypatch):
    p = CostParams()
    # 256 rows: only a 2-way M split keeps 128 rows, so an 8-way batch split
    # forgoes one step, not three.
    cm, op = _bmm(monkeypatch, 16, 8, 256, 1)
    assert cm._matmul_batch_split_ns([op], p) == p.mm_batch_split_ns_per_step * 8
    # Lq 128: no M split is worth taking, so a head split costs nothing.
    cm, op = _bmm(monkeypatch, 16, 8, 128, 1)
    assert cm._matmul_batch_split_ns([op], p) == 0


def test_unbatched_or_disabled_batch_split_costs_nothing(monkeypatch):
    cm, op = _bmm(monkeypatch, 1, 1, 1024, 1)
    assert cm._matmul_batch_split_ns([op], CostParams()) == 0
    cm, op = _bmm(monkeypatch, 16, 8, 1024, 1)
    off = dataclasses.replace(CostParams(), mm_batch_split_ns_per_step=0.0)
    assert cm._matmul_batch_split_ns([op], off) == 0


def test_batch_split_cost_scales_with_a_candidate_tile_count(monkeypatch):
    # The co-optimizer prices a tileable op with its undecided tile count.
    tiles = sympy.Symbol("tiles", integer=True, positive=True)
    p = CostParams()
    cm, op = _bmm(monkeypatch, 16, 4, 1024, 2, loop_trip=tiles)
    assert (
        cm._matmul_batch_split_ns([op], p) == p.mm_batch_split_ns_per_step * tiles * 2
    )


def test_batch_split_cost_follows_symbolic_splits(monkeypatch):
    s0, s1, sm = sympy.symbols(
        "split_bmm_d0 split_bmm_d1 split_bmm_d2", integer=True, positive=True
    )
    cm, op = _bmm(monkeypatch, 16, s0 * s1, 1024, sm)
    expr = cm._matmul_batch_split_ns([op], CostParams())
    rate = CostParams().mm_batch_split_ns_per_step

    def at(b0, b1, m):
        return float(expr.xreplace({s0: b0, s1: b1, sm: m}))

    assert at(1, 1, 32) == pytest.approx(0, abs=1e-6)
    assert at(4, 2, 2) == pytest.approx(rate * 8 * 2)
    assert at(2, 1, 8) == pytest.approx(0, abs=1e-6)


def test_batch_split_latency_changes_the_cost_and_is_explained():
    # Equal work on 32 cores: 16 batch x 2 M versus 4 batch x 8 M. Keep HBM
    # traffic out of this example so the compute-side correction is visible.
    def bmm(m_split):
        return OpFeatures(
            name="bmm",
            is_reduction=True,
            is_matmul=True,
            out_elems=16 * 1024 * 128,
            cores=32,
            dtype_bytes=2,
            args=[],
            matmul_macs=8 * 16 * 1024 * 128 * 512,
            matmul_rows_per_core=1024 / m_split,
            matmul_cols_per_core=128,
            matmul_a_bytes=1024 * 512 * 2,
            matmul_b_bytes=512 * 128 * 2,
            matmul_m_split=m_split,
            loop_trip=8,
        )

    p = CostParams(use_bundled_cost_model=False)
    disabled = dataclasses.replace(p, mm_batch_split_ns_per_step=0)
    batch, rows = bmm(2), bmm(8)
    assert predict_ops([batch], disabled) == pytest.approx(
        predict_ops([rows], disabled)
    )
    assert predict_ops([batch], p) > predict_ops([rows], p)
    assert "batched-matmul batch splits: +64.00 us" in explain([batch], p)
    assert "batched-matmul batch splits" not in explain([rows], p)
    assert "batched-matmul batch splits" not in explain([batch], disabled)
    assert "batched-matmul batch splits" not in explain(
        [batch], dataclasses.replace(p, use_bundled_cost_model=True)
    )


def test_co_optimizer_prices_batch_splits_of_an_sdpa_scan(monkeypatch, tmp_path):
    """The co-optimizing solve lowers the log2 batch-split term and still
    produces a correct four-block scan."""
    import json

    select = decompositions._select_sdpa_tiling

    def four_blocks(**kwargs):
        c = select(**kwargs)
        return dataclasses.replace(
            c,
            strategy="work_divided_tiled",
            num_batch_tiles=1,
            num_head_tiles=1,
            num_group_tiles=1,
            num_q_tiles=1,
            q_tile_size=kwargs["max_seqlen_q"],
            num_kv_blocks=4,
            kv_block_size=kwargs["max_seqlen_kv"] // 4,
            kv_blocks_per_loop_group=4,
        )

    monkeypatch.setattr(decompositions, "_select_sdpa_tiling", four_blocks)
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, 256, 64, dtype=torch.float16) for _ in range(3))
    dump = tmp_path / "cost.jsonl"
    torch._inductor.codecache.FxGraphCache.clear()
    torch._dynamo.reset()
    with config.patch({"dump_cost_expr_file": str(dump)}):
        out = torch.compile(F.scaled_dot_product_attention, dynamic=False)(
            q.to("spyre"), k.to("spyre"), v.to("spyre")
        )
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
    assert torch.allclose(out.cpu().float(), ref, rtol=2e-2, atol=2e-2)
    records = [json.loads(line) for line in dump.read_text().splitlines()]
    assert records and all(r["solve"]["status"] == "OPTIMAL" for r in records)
    assert any("log" in b["expr"] for r in records for b in r["bundles"])


# A coarse-tiled matmul whose M loop re-enters the same weight on every trip:
# A advances with the loop (loop_factor 1), B is loop-invariant (loop_factor L).
# Only B's loop_factor differs between the looped and single-pass variants, so any
# difference in predicted time is the price of B's repeats.
_MM_M, _MM_K, _MM_N, _MM_CORES = 8192, 4096, 1024, 32


def _row_tiled_matmul(weight_loop_factor):
    a = ArgTraffic(name="arg0_1", role="input", is_lx=False, elems=_MM_M * _MM_K)
    b = ArgTraffic(
        name="arg1_1",
        role="input",
        is_lx=False,
        elems=_MM_K * _MM_N,
        loop_factor=weight_loop_factor,
    )
    out = ArgTraffic(name="buf0", role="output", is_lx=False, elems=_MM_M * _MM_N)
    return OpFeatures(
        name="mm",
        is_reduction=False,
        out_elems=_MM_M * _MM_N,
        cores=_MM_CORES,
        dtype_bytes=2,
        args=[out, a, b],
        loop_trip=TRIPS,
        tiles_output_dim=True,
        tile_rows_per_core=_MM_M / TRIPS,
        is_matmul=True,
        matmul_macs=_MM_M * _MM_N * _MM_K,
        matmul_rows_per_core=_MM_M / TRIPS,
        matmul_cols_per_core=_MM_N / _MM_CORES,
        matmul_a_bytes=_MM_M * _MM_K * 2 // TRIPS,
        matmul_b_bytes=_MM_K * _MM_N * 2,
        matmul_n_split=_MM_CORES,
    )


def _repeat_bytes():
    return _MM_K * _MM_N * 2 * (TRIPS - 1)


def test_report_charges_a_loop_invariant_matmul_operand_once():
    """The repeats sit in R (loop_factor) and in the separate re-read term; the
    report must charge them once, at the fitted ``loop_reread_scale`` rate."""
    looped, single = _row_tiled_matmul(TRIPS), _row_tiled_matmul(1)
    # R holds every pass; the separate term counts the same repeat bytes.
    r_looped, _ = _fused_hbm_bytes([looped])
    r_single, _ = _fused_hbm_bytes([single])
    assert r_looped - r_single == _repeat_bytes()
    assert _loop_reread_bytes([looped]) == _repeat_bytes()

    # No compute overlap, so the difference is the memory charge for the repeats.
    p = CostParams(overlap_gamma=0.0)
    extra = predict_ops([looped], p) - predict_ops([single], p)
    once = p.loop_reread_scale * _repeat_bytes() / p.mm_bw_read_gbps
    assert extra == pytest.approx(once, rel=1e-6)


def test_planner_params_keep_the_repeats_in_the_base_read():
    """The allocator disables the separate term; its repeats stay in R at the
    peak rate, exactly as before the report fix."""
    from torch_spyre._inductor.scratchpad.allocator import _COST_PARAMS

    looped, single = _row_tiled_matmul(TRIPS), _row_tiled_matmul(1)
    assert _COST_PARAMS.loop_reread_scale == 0.0
    assert _loop_reread_base_bytes([looped], _COST_PARAMS) == 0

    p = dataclasses.replace(_COST_PARAMS, overlap_gamma=0.0)
    extra = predict_ops([looped], p) - predict_ops([single], p)
    assert extra == pytest.approx(_repeat_bytes() / p.bw_peak_gbps, rel=1e-6)


def test_explain_shows_the_loop_reread_outside_r():
    p = CostParams()
    looped = _row_tiled_matmul(TRIPS)
    r_looped, _ = _fused_hbm_bytes([looped])
    text = explain([looped], p)
    assert f"R={r_looped - _repeat_bytes()}B (read)" in text
    assert "loop_reread = " in text
    assert "loop_reread = " not in explain([_row_tiled_matmul(1)], p)


def _bundle_sharing_the_weight(weight_loop_factor, weight_name="arg1_1"):
    """Two row-tiled matmuls of one fused bundle reading the SAME weight (each with
    its own activation and output)."""
    first, second = (
        _row_tiled_matmul(weight_loop_factor),
        _row_tiled_matmul(weight_loop_factor),
    )
    second = dataclasses.replace(
        second,
        name="mm_2",
        args=[
            dataclasses.replace(second.args[0], name="buf1"),
            dataclasses.replace(second.args[1], name="arg2_1"),
            second.args[2],
        ],
    )
    for op in (first, second):
        op.args[2].name = weight_name
    return [first, second]


def test_a_weight_shared_by_a_bundle_repeats_once():
    """A graph input read by two ops of a fused bundle is one load
    (``_fused_hbm_bytes`` keeps its largest use), so its repeats are counted once.
    Summed per reader, they took more out of R than the weight puts in."""
    looped, single = _bundle_sharing_the_weight(TRIPS), _bundle_sharing_the_weight(1)
    r_looped, _ = _fused_hbm_bytes(looped)
    r_single, _ = _fused_hbm_bytes(single)
    assert r_looped - r_single == _repeat_bytes()
    assert _loop_reread_bytes(looped) == _repeat_bytes()

    p = CostParams(overlap_gamma=0.0)
    assert r_looped - _loop_reread_base_bytes(looped, p) == r_single
    extra = predict_ops(looped, p) - predict_ops(single, p)
    once = p.loop_reread_scale * _repeat_bytes() / p.mm_bw_read_gbps
    assert extra == pytest.approx(once, rel=1e-6)


def test_an_internal_buffer_read_by_two_ops_repeats_per_read():
    """``_fused_hbm_bytes`` does not de-duplicate internal buffers, so each read's
    repeats are in R and come out per read."""
    looped = _bundle_sharing_the_weight(TRIPS, weight_name="buf7")
    single = _bundle_sharing_the_weight(1, weight_name="buf7")
    r_looped, _ = _fused_hbm_bytes(looped)
    r_single, _ = _fused_hbm_bytes(single)
    assert r_looped - r_single == 2 * _repeat_bytes()
    assert _loop_reread_bytes(looped) == 2 * _repeat_bytes()
    assert r_looped - _loop_reread_base_bytes(looped, CostParams()) == r_single


def test_a_resident_weight_has_no_repeats_to_take_out_of_r():
    """An LX-resident weight is not in R, so nothing is subtracted for it --
    concretely or as a residency decision variable."""
    resident = _row_tiled_matmul(TRIPS)
    resident.args[2].is_lx = True
    assert _loop_reread_base_bytes([resident], CostParams()) == 0

    x = sympy.Symbol("x_lx")
    symbolic = _row_tiled_matmul(TRIPS)
    symbolic.args[2].is_lx = x
    base = _loop_reread_base_bytes([symbolic], CostParams())
    assert sympy.expand(base - _repeat_bytes() * (1 - x)) == 0


def test_a_shared_weight_under_symbolic_residency_stays_one_load():
    looped = _bundle_sharing_the_weight(TRIPS)
    x = sympy.Symbol("x_lx")
    for op in looped:
        op.args[2].is_lx = x
    extra = sympy.sympify(_loop_reread_bytes(looped))
    for value in (0, 1):
        assert extra.subs(x, value) == _repeat_bytes() * (1 - value)


def test_unbundled_explain_prints_the_r_predict_ops_prices():
    """The non-bundled matmul explain takes replica loads and the loop repeats out
    of R, as ``predict_ops`` does, and prints each beside it."""
    p = CostParams(use_bundled_cost_model=False)
    looped = _row_tiled_matmul(TRIPS)
    looped.args[1].replication = 4
    rep_bytes, _ = _replicated_operand_reads([looped], p)
    assert rep_bytes > 0
    r_looped, _ = _fused_hbm_bytes([looped])
    text = explain([looped], p)
    assert f"R={r_looped - rep_bytes - _repeat_bytes()}B (read)" in text
    assert "replicated operand reads = " in text
    assert "loop_reread = " in text


def _bias_add():
    """A pointwise add of a broadcast bias to the matmul's output: its broadcast
    operand sends the bundle down the per-op effective-bandwidth path."""
    rows, cols = _MM_M, _MM_N
    return OpFeatures(
        name="add",
        is_reduction=False,
        out_elems=rows * cols,
        cores=_MM_CORES,
        dtype_bytes=2,
        args=[
            ArgTraffic(name="buf5", role="output", is_lx=False, elems=rows * cols),
            ArgTraffic(name="buf0", role="input", is_lx=False, elems=rows * cols),
            ArgTraffic(
                name="arg9_1", role="input", is_lx=False, elems=cols, broadcast=True
            ),
        ],
    )


def test_the_per_op_bandwidth_path_charges_the_repeats_once():
    looped = [_row_tiled_matmul(TRIPS), _bias_add()]
    single = [_row_tiled_matmul(1), _bias_add()]
    p = CostParams(overlap_gamma=0.0)
    assert any(bw for o in looped for bw, _ in _eff_bw_cases(o, p))
    extra = predict_ops(looped, p) - predict_ops(single, p)
    once = p.loop_reread_scale * _repeat_bytes() / p.mm_bw_read_gbps
    assert extra == pytest.approx(once, rel=1e-6)


def test_a_replica_weight_has_no_repeats_to_take_out_of_r():
    """Every load of a per-core replica operand, repeats included, already leaves R
    for ``_replicated_operand_reads``; subtracting its repeats again took the
    activation's bytes out of R."""
    p = CostParams(overlap_gamma=0.0)
    op = _row_tiled_matmul(TRIPS)
    op.args[2].replication = 4
    assert _loop_reread_bytes([op]) == 0
    r, _ = _fused_hbm_bytes([op])
    rep_bytes, _ = _replicated_operand_reads([op], p)
    activation = op.args[1].elems * op.dtype_bytes
    assert r - rep_bytes - _loop_reread_base_bytes([op], p) == activation

    split = sympy.Symbol("split", positive=True, integer=True)
    op.args[2].replication = split
    repeats = sympy.sympify(_loop_reread_bytes([op]))
    assert repeats.subs(split, 1) == _repeat_bytes()
    assert repeats.subs(split, 4) == 0


def test_a_shared_weight_repeats_from_the_use_r_keeps():
    """Two readers of one weight: R keeps the larger use (here the second reader's
    16 replica loads), so the repeats come from that use -- none -- and not from the
    first reader's loop."""
    p = CostParams(overlap_gamma=0.0)
    ops = _bundle_sharing_the_weight(TRIPS)
    second = ops[1]
    second.args[2] = dataclasses.replace(second.args[2], loop_factor=1, replication=16)
    second.tiles_output_dim = False
    r, _ = _fused_hbm_bytes(ops)
    rep_bytes, _ = _replicated_operand_reads(ops, p)
    activations = sum(o.args[1].elems * o.dtype_bytes for o in ops)
    assert _loop_reread_bytes(ops) == 0
    assert r - rep_bytes - _loop_reread_base_bytes(ops, p) == activations


def test_a_shared_weight_follows_the_symbolic_max_r_keeps():
    """When the solver decides which reader's use is larger, ``_fused_hbm_bytes``
    keeps a ``sympy.Max``; the repeats follow the same choice."""
    tiles = sympy.Symbol("tiles", positive=True, integer=True)
    ops = _bundle_sharing_the_weight(TRIPS)
    ops[1].args[2] = dataclasses.replace(ops[1].args[2], loop_factor=tiles)
    ops[1].tiles_output_dim = False  # this reader re-reads nothing invariant
    repeats = sympy.sympify(_loop_reread_bytes(ops))
    assert repeats.subs(tiles, 2) == _repeat_bytes()  # the looped reader is larger
    assert repeats.subs(tiles, 16) == 0  # the other reader's use is kept


def test_explain_prints_whole_bytes_for_extracted_sizes():
    """Extracted sizes are sympy Integers; R must still print as whole bytes."""
    op = _row_tiled_matmul(TRIPS)
    op.args = [dataclasses.replace(a, elems=sympy.Integer(a.elems)) for a in op.args]
    r, _ = _fused_hbm_bytes([op])
    base = _loop_reread_base_bytes([op], CostParams())
    assert isinstance(base, int)
    assert f"R={int(r) - _repeat_bytes()}B (read)" in explain([op], CostParams())
