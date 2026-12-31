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
    _priced_reads,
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


def test_burst_price_uses_the_hbm_extent_under_a_candidate_tiling():
    resident = sympy.Symbol("is_lx_buf0", integer=True, nonnegative=True)
    tiles = sympy.Symbol("tile_buf0_d0", integer=True, positive=True)
    p = CostParams()
    op = _streamed(p.transport_dma_word_bytes, resident=resident)
    arg = op.args[1]
    full_elems = arg.elems
    arg.elems = full_elems * (1 - resident) + full_elems / tiles * resident
    arg.loop_factor = tiles
    expr = sympy.sympify(_read_burst_excess_ns([op], p))
    assert float(expr.subs({resident: 0, tiles: 1})) > 0
    for count in (1, 4):
        for is_lx in (False, True):
            concrete_arg = dataclasses.replace(
                arg,
                is_lx=is_lx,
                elems=full_elems // count if is_lx else full_elems,
                loop_factor=count,
            )
            concrete = dataclasses.replace(op, args=[op.args[0], concrete_arg])
            expected = float(_read_burst_excess_ns([concrete], p))
            actual = float(expr.subs({resident: int(is_lx), tiles: count}))
            assert actual == pytest.approx(expected)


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
    from torch_spyre._inductor.scratchpad.cpsat_table_lowering import (
        COST_SCALE,
        lower_cost_with_tables,
    )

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
    model.minimize(lower_cost_with_tables(model, variables, {}, expr, cap=8192))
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
        assert solver.objective_value / COST_SCALE == pytest.approx(expected, abs=1)


def test_cpsat_lowers_a_burst_price_over_the_op_divisions_exactly():
    """CP-SAT lowers a symbolic burst price over the op's candidate
    divisions, and the objective equals the concrete price for every
    division and residency."""
    cp_model = pytest.importorskip("ortools.sat.python.cp_model")
    from torch_spyre._inductor.scratchpad.cpsat_table_lowering import (
        COST_SCALE,
        lower_cost_with_tables,
    )
    from torch_spyre._inductor.scratchpad.ilp_solver_ortools import (
        _CoreDivisionBufferWithCpVars,
    )
    from torch_spyre._inductor.scratchpad.plan_solver import (
        CoreDivisionBuffer,
    )
    from torch_spyre._inductor.optimizer.work_division import CoreDivisionAndTiling

    d0, d1 = sympy.symbols("d0 d1")
    shapes = ((1, 1), (2, 1), (8, 1), (1, 8), (8, 4), (32, 1))
    buffer = CoreDivisionBuffer(
        "buf1",
        ELEMS,
        [0, 1],
        core_divisions=[
            CoreDivisionAndTiling.create(splits={d0: a, d1: b}) for a, b in shapes
        ],
    )
    model = cp_model.CpModel()
    wrapper = _CoreDivisionBufferWithCpVars(
        buffer=buffer, model=model, capacity_units=ELEMS
    )
    split = buffer.sym_core_divs
    resident = sympy.Symbol("is_lx_buf0", integer=True, nonnegative=True)
    p = CostParams()
    op = dataclasses.replace(
        _streamed(64 * p.transport_dma_word_bytes / split[d0], resident=resident),
        cores=split[d0] * split[d1],
    )
    expr = sympy.sympify(TRIPS * _read_burst_excess_ns([op], p))
    assert expr.free_symbols

    is_lx = model.new_bool_var(resident.name)
    sym_map = {resident.name: is_lx}
    buffer_map = {}
    for key, symbol in split.items():
        sym_map[symbol.name] = wrapper.cp_core_divs[key]
        buffer_map[symbol.name] = (wrapper, wrapper.cp_core_divs_raw[key])
    model.minimize(lower_cost_with_tables(model, sym_map, buffer_map, expr, cap=8192))

    solver = cp_model.CpSolver()
    for index, (a, b) in enumerate(shapes):
        for lx in (0, 1):
            fixed = model.clone()
            fixed.add(wrapper.division == index)
            fixed.add(is_lx == lx)
            expected = float(
                expr.xreplace({split[d0]: a, split[d1]: b, resident: sympy.Integer(lx)})
            )
            assert solver.solve(fixed) == cp_model.OPTIMAL
            assert solver.objective_value / COST_SCALE == pytest.approx(
                expected, abs=1e-2
            )
            if lx:
                assert expected == 0
    # The table is not flat: the 32-way split's one-stick run pays requests.
    assert float(expr.xreplace({split[d0]: 32, split[d1]: 1, resident: 0})) > 0


def test_uncalibrated_core_counts_take_the_next_lower_burst_rate():
    """A 12- or 24-core division is priced like 8 or 16 cores, not for free."""
    p = CostParams()
    stick = p.transport_dma_word_bytes

    def at(cores):
        return _read_burst_excess_ns(
            [dataclasses.replace(_streamed(stick), cores=cores)], p
        )

    assert at(12) == at(8) > 0
    assert at(24) == at(16) > 0
    assert at(3) == at(2) > 0
    split = sympy.Symbol("split_buf1_d0", integer=True, positive=True)
    expr = sympy.sympify(
        _read_burst_excess_ns([dataclasses.replace(_streamed(stick), cores=split)], p)
    )
    for cores in (3, 6, 12, 24, 32):
        assert float(expr.xreplace({split: cores})) == pytest.approx(float(at(cores)))


def test_a_one_burst_read_stays_on_one_core():
    """``2 * t`` on 448 fp16 elements (test_padding_matrix CD10): one core reads
    its 896 bytes in one burst, seven cores in seven one-stick requests. The
    burst price makes one core the cheaper plan, as on device (1.82 us against
    1.89 us); without it the two tie on compute and bytes and the idle-core
    tiebreak picks seven."""
    p = CostParams()
    stick = p.transport_dma_word_bytes
    elems = 448

    def double(cores):
        arg = ArgTraffic(
            name="buf0",
            role="input",
            is_lx=False,
            elems=elems,
            read_run_bytes=elems * 2 // cores,
        )
        out = ArgTraffic(name="buf1", role="output", is_lx=False, elems=elems)
        return OpFeatures(
            name="mul",
            is_reduction=False,
            out_elems=elems,
            cores=cores,
            dtype_bytes=2,
            args=[out, arg],
        )

    assert double(7).args[1].read_run_bytes == stick
    assert predict_ops([double(7)], p) > predict_ops([double(1)], p)
    unpriced = dataclasses.replace(p, transport_dma_ns_per_request={})
    assert predict_ops([double(7)], unpriced) == pytest.approx(
        predict_ops([double(1)], unpriced)
    )


def _decode_pv(cores, replication, *, reuse=2, loop_factor=1, run=256):
    """A decode GQA P@V: the value cache, reused by ``reuse`` query rows, read
    as ``run``-byte rows of one head (a cache-position-first cache)."""
    v = ArgTraffic(
        name="arg10_1",
        role="input",
        is_lx=False,
        elems=ELEMS * 128,
        broadcast=True,
        replication=replication,
        loop_factor=loop_factor,
        batch_run_bytes=run,
    )
    out = ArgTraffic(name="buf42", role="output", is_lx=True, elems=ELEMS)
    return OpFeatures(
        name="bmm",
        is_reduction=False,
        out_elems=ELEMS,
        cores=cores,
        dtype_bytes=2,
        args=[out, v],
        is_matmul=True,
        matmul_macs=reuse * ELEMS * 128,
    )


def _stream_ns(p, per_core, run, ns_per_request):
    return per_core / p.mm_stream_gbps_per_core + per_core / run * ns_per_request


def test_few_cores_stream_a_reused_matmul_operand_at_their_own_rate():
    from torch_spyre._inductor.cost_model import _reused_operand_stream_excess_ns

    p = CostParams()
    nbytes = ELEMS * 128 * 2
    peak = nbytes / p.bw_peak_gbps
    unicast, multicast = (
        p.mm_stream_unicast_ns_per_request,
        p.mm_stream_multicast_ns_per_request,
    )
    one = _reused_operand_stream_excess_ns([_decode_pv(1, 1)], p)
    assert one == pytest.approx(_stream_ns(p, nbytes, 256, unicast) - peak)
    # A split of the query rows multicasts each core's slice: every request
    # pays the broadcast's longer turnaround.
    shared = _reused_operand_stream_excess_ns([_decode_pv(2, 2)], p)
    assert shared == pytest.approx(_stream_ns(p, nbytes, 256, multicast) - peak)
    assert shared > 2 * one
    # Enough cores, a resident operand or a looped read cost nothing extra.
    assert _reused_operand_stream_excess_ns([_decode_pv(32, 1)], p) == 0
    resident = _decode_pv(1, 1)
    resident.args[1].is_lx = True
    assert _reused_operand_stream_excess_ns([resident], p) == 0
    assert _reused_operand_stream_excess_ns([_decode_pv(1, 1, loop_factor=4)], p) == 0
    # Neither is an operand fed to one multiply-accumulate per element.
    assert _reused_operand_stream_excess_ns([_decode_pv(1, 1, reuse=1)], p) == 0
    assert "reused matmul operand streaming" in explain([_decode_pv(2, 2)], p)


@pytest.mark.parametrize("symbolic_residency", [False, True])
def test_reused_stream_price_matches_a_candidate_tile_count(symbolic_residency):
    from torch_spyre._inductor.cost_model import _reused_operand_stream_excess_ns

    tiles = sympy.Symbol("tile_buf42_d0", integer=True, positive=True)
    resident = sympy.Symbol("is_lx_arg10_1", integer=True, nonnegative=True)
    p = CostParams()
    op = _decode_pv(2, 2)
    op.loop_trip = tiles
    op.tiles_output_dim = tiles > 1
    arg = op.args[1]
    full_elems = arg.elems
    if symbolic_residency:
        arg.is_lx = resident
        arg.elems = full_elems * (1 - resident) + full_elems / tiles * resident
    expr = sympy.sympify(_reused_operand_stream_excess_ns([op], p))
    for count in (1, 4):
        for is_lx in (False, True) if symbolic_residency else (False,):
            concrete_arg = dataclasses.replace(
                arg,
                is_lx=is_lx,
                elems=full_elems // count if is_lx else full_elems,
            )
            concrete = dataclasses.replace(
                op,
                loop_trip=count,
                tiles_output_dim=count > 1,
                args=[op.args[0], concrete_arg],
            )
            expected = float(_reused_operand_stream_excess_ns([concrete], p))
            assert (expected > 0) == (count == 1 and not is_lx)
            actual = float(expr.subs({tiles: count, resident: int(is_lx)}))
            assert actual == pytest.approx(expected)


def test_long_runs_stream_a_reused_operand_at_the_byte_rate():
    """A head-first value cache, or a GEMM weight, is read in full bursts: a
    fraction of the per-row request cost, whatever the reuse."""
    from torch_spyre._inductor.cost_model import _reused_operand_stream_excess_ns

    p = CostParams()
    burst = p.transport_dma_word_bytes * p.transport_dma_max_burst_words
    rows = _reused_operand_stream_excess_ns([_decode_pv(2, 2)], p)
    full = _reused_operand_stream_excess_ns([_decode_pv(2, 2, run=1 << 17)], p)
    nbytes = ELEMS * 128 * 2
    expected = _stream_ns(p, nbytes, burst, p.mm_stream_multicast_ns_per_request)
    assert full == pytest.approx(expected - nbytes / p.bw_peak_gbps)
    assert 0 < full < rows / 3
    # An unproven run counts as a full burst; prefill-sized reuse is priced too.
    unproven = _reused_operand_stream_excess_ns([_decode_pv(2, 2, run=None)], p)
    assert unproven == pytest.approx(full)
    prefill = _reused_operand_stream_excess_ns(
        [_decode_pv(2, 2, run=1 << 17, reuse=64)], p
    )
    assert prefill == pytest.approx(full)
    # Past decode reuse a short run is priced as full bursts: prefill
    # attention's K/V rows measured no slower for it.
    rows_prefill = _reused_operand_stream_excess_ns([_decode_pv(2, 2, reuse=64)], p)
    assert rows_prefill == pytest.approx(full)
    assert _reused_operand_stream_excess_ns([_decode_pv(2, 2, reuse=8)], p) == (
        pytest.approx(rows)
    )


def _gemm(m_split, n_split, *, rows=64, k=768, n=768):
    """x[rows, k] @ w[k, n] on an M x N split: the weight is replicated by the
    M split, the activation by the N split, both one broadcast load."""
    cores = m_split * n_split
    x = ArgTraffic(
        name="buf30",
        role="input",
        is_lx=True,
        elems=rows * k,
        broadcast=True,
        replication=n_split,
        read_run_bytes=rows * k * 2 // m_split,
    )
    w = ArgTraffic(
        name="arg5_1",
        role="input",
        is_lx=False,
        elems=k * n,
        broadcast=True,
        replication=m_split,
        read_run_bytes=k * n * 2 // n_split,
        is_boundary=True,
    )
    out = ArgTraffic(name="buf14", role="output", is_lx=True, elems=rows * n)
    return OpFeatures(
        name="mm",
        is_reduction=False,
        out_elems=rows * n,
        cores=cores,
        dtype_bytes=2,
        args=[out, x, w],
        is_matmul=True,
        matmul_macs=rows * k * n,
        matmul_m_split=m_split,
        matmul_n_split=n_split,
    )


def test_an_m_only_split_pays_for_every_core_streaming_the_whole_weight():
    """granite-embedding-125m's attention output projection, [64, 768] @
    [768, 768]: an 8-way M split measured 25.0 us, the 8 x 4 split 12.6 us.
    Each M-split core streams the whole 1.2 MB weight through the multicast;
    the 32-core split streams a quarter of it, under the bus charge."""
    from torch_spyre._inductor.cost_model import _reused_operand_stream_excess_ns

    p = CostParams()
    m_only = _reused_operand_stream_excess_ns([_gemm(8, 1)], p)
    both = _reused_operand_stream_excess_ns([_gemm(8, 4)], p)
    assert m_only == pytest.approx(
        _stream_ns(p, 768 * 768 * 2, 4096, p.mm_stream_multicast_ns_per_request)
        - 768 * 768 * 2 / p.bw_peak_gbps
    )
    assert m_only > 10_000
    assert both == 0
    assert predict_ops([_gemm(8, 1)], p) > predict_ops([_gemm(8, 4)], p) + 10_000
    # Past the cohort limit the multicast penalty already charges part of it.
    wide = _reused_operand_stream_excess_ns([_gemm(16, 1)], p)
    assert 0 < wide < m_only


def _shared_gemm_readers(splits, boundary, residents, runs):
    ops = []
    for i, (split, resident, run) in enumerate(zip(splits, residents, runs)):
        op = _gemm(split, 1)
        op.name = f"matmul{i}"
        op.args[0].name = f"out{i}"
        op.args[1].name = f"activation{i}"
        weight = op.args[2]
        weight.is_boundary = boundary
        weight.is_lx = resident
        weight.read_run_bytes = run
        ops.append(op)
    return ops


def _combined_stream_charge(ops, p):
    from torch_spyre._inductor.cost_model import (
        _reused_operand_stream_excess_ns,
        _shared_operand_read_excess,
    )

    return (
        _shared_operand_read_excess(ops, p)
        + _read_burst_excess_ns(ops, p)
        + _reused_operand_stream_excess_ns(ops, p)
    )


def _owned_expected(readers, prices, boundary, p):
    """The combined charge of ``readers`` of one weight, from each one's own
    price: internal reads add; a boundary input pays every reader's burst and,
    once, the largest of what each reader pays beyond its burst."""
    if not boundary:
        return sum(prices)
    bursts = [float(_read_burst_excess_ns([op], p)) for op in readers]
    return sum(bursts) + max(price - b for price, b in zip(prices, bursts))


@pytest.mark.parametrize("boundary", [False, True])
@pytest.mark.parametrize("splits", [(8, 8), (8, 16), (16, 8), (16, 16)])
@pytest.mark.parametrize("runs", [(None, None), (128, 256), (256, 128)])
def test_stream_composes_shared_input_charges_before_ownership(boundary, splits, runs):
    from itertools import product

    p = CostParams()
    residents = sympy.symbols(
        "is_lx_reader0 is_lx_reader1", integer=True, nonnegative=True
    )
    ops = _shared_gemm_readers(splits, boundary, residents, runs)
    expr = sympy.sympify(_combined_stream_charge(ops, p))
    for residency in product((0, 1), repeat=2):
        concrete = _shared_gemm_readers(splits, boundary, residency, runs)
        prices = [float(_combined_stream_charge([op], p)) for op in concrete]
        expected = _owned_expected(concrete, prices, boundary, p)
        for readers in (concrete, list(reversed(concrete))):
            assert float(_combined_stream_charge(readers, p)) == pytest.approx(expected)
        assert float(expr.subs(dict(zip(residents, residency)))) == pytest.approx(
            expected, abs=1e-8
        )
        if runs == (None, None) and residency == (0, 0):
            # Both complete reader prices equal 13.217 us, even though only
            # the 16-way reader pays the 5.362 us sharing charge.
            nbytes = 768 * 768 * 2
            whole = _stream_ns(p, nbytes, 4096, p.mm_stream_multicast_ns_per_request)
            whole -= nbytes / p.bw_peak_gbps
            assert prices == pytest.approx([whole, whole])
        if runs != (None, None) and residency == (0, 0):
            assert prices[0] != prices[1]


@pytest.mark.parametrize("boundary", [False, True])
def test_stream_composition_includes_a_reader_without_stream_pricing(boundary):
    p = CostParams()
    ops = _shared_gemm_readers((8, 16), boundary, (False, False), (None, 128))
    # The second reader keeps its short-burst charge, but no matmul stream
    # estimate. It still owns the same boundary load as the first reader.
    ops[1].is_matmul = False
    prices = [float(_combined_stream_charge([op], p)) for op in ops]
    assert prices[1] > prices[0] > 0
    expected = _owned_expected(ops, prices, boundary, p)
    assert float(_combined_stream_charge(ops, p)) == pytest.approx(expected)
    unrelated = _shared_gemm_readers((16,), True, (False,), (128,))[0]
    unrelated.args[2].name = "other_weight"
    unrelated.is_matmul = False
    expected += float(_combined_stream_charge([unrelated], p))
    assert float(_combined_stream_charge([*ops, unrelated], p)) == pytest.approx(
        expected
    )


@pytest.mark.parametrize("boundary", [False, True])
@pytest.mark.parametrize("runs", [(None, None), (128, 256)])
def test_cpsat_composes_shared_stream_splits_and_residency(boundary, runs):
    from itertools import product

    cp_model = pytest.importorskip("ortools.sat.python.cp_model")
    from torch_spyre._inductor.scratchpad.cpsat_table_lowering import (
        COST_SCALE,
        lower_cost_with_tables,
    )
    from torch_spyre._inductor.scratchpad.ilp_solver_ortools import (
        _CoreDivisionBufferWithCpVars,
    )
    from torch_spyre._inductor.scratchpad.plan_solver import (
        CoreDivisionBuffer,
    )
    from torch_spyre._inductor.optimizer.work_division import CoreDivisionAndTiling

    p = CostParams()
    model = cp_model.CpModel()
    d0 = sympy.Symbol("d0")
    residents = sympy.symbols(
        "is_lx_reader0 is_lx_reader1", integer=True, nonnegative=True
    )
    sym_map = {r.name: model.new_bool_var(r.name) for r in residents}
    buffer_map, wrappers, splits = {}, [], []
    for i in range(2):
        buffer = CoreDivisionBuffer(
            f"reader{i}",
            ELEMS,
            [0, 1],
            core_divisions=[
                CoreDivisionAndTiling.create(splits={d0: n}) for n in (8, 16)
            ],
        )
        wrapper = _CoreDivisionBufferWithCpVars(
            buffer=buffer, model=model, capacity_units=ELEMS
        )
        split = buffer.sym_core_divs[d0]
        sym_map[split.name] = wrapper.cp_core_divs[d0]
        buffer_map[split.name] = (wrapper, wrapper.cp_core_divs_raw[d0])
        wrappers.append(wrapper)
        splits.append(split)
    expr = sympy.sympify(
        _combined_stream_charge(
            _shared_gemm_readers(splits, boundary, residents, runs), p
        )
    )
    model.minimize(lower_cost_with_tables(model, sym_map, buffer_map, expr, cap=8192))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    for indices in product((0, 1), repeat=2):
        for residency in product((0, 1), repeat=2):
            fixed = model.clone()
            for wrapper, index, resident, lx in zip(
                wrappers, indices, residents, residency
            ):
                fixed.add(wrapper.division == index)
                fixed.add(sym_map[resident.name] == lx)
            concrete = _shared_gemm_readers(
                [8 if i == 0 else 16 for i in indices], boundary, residency, runs
            )
            prices = [float(_combined_stream_charge([op], p)) for op in concrete]
            expected = _owned_expected(concrete, prices, boundary, p)
            assert solver.solve(fixed) == cp_model.OPTIMAL
            assert solver.objective_value / COST_SCALE == pytest.approx(
                expected, abs=1e-2
            )


def test_reused_operand_stream_price_is_symbolic_in_the_split():
    from torch_spyre._inductor.cost_model import _reused_operand_stream_excess_ns

    heads, rows = sympy.symbols("split_buf42_d0 split_buf42_d1", integer=True)
    p = CostParams()
    for run in (256, 1 << 17):
        expr = sympy.sympify(
            _reused_operand_stream_excess_ns(
                [_decode_pv(heads * rows, rows, run=run)], p
            )
        )
        assert expr.free_symbols
        for h, r in ((1, 1), (1, 2), (4, 1), (4, 2), (8, 2), (1, 16)):
            concrete = _reused_operand_stream_excess_ns(
                [_decode_pv(h * r, r, run=run)], p
            )
            actual = float(expr.xreplace({heads: h, rows: r}))
            assert actual == pytest.approx(float(concrete))


def test_the_stream_price_subtracts_the_burst_excess_it_overlaps():
    """A head split shortens the read run, which the short-burst term already
    charges; the stream term adds only what is left beyond it."""
    from torch_spyre._inductor.cost_model import _reused_operand_stream_excess_ns

    p = CostParams()
    op = _decode_pv(1, 1)
    op.args[1].read_run_bytes = 256
    bursts = _read_burst_excess_ns([op], p)
    assert bursts > 0
    alone = _reused_operand_stream_excess_ns([_decode_pv(1, 1)], p)
    assert _reused_operand_stream_excess_ns([op], p) == pytest.approx(
        max(0.0, alone - bursts)
    )


def test_cpsat_lowers_the_reused_stream_price_over_the_op_divisions_exactly():
    cp_model = pytest.importorskip("ortools.sat.python.cp_model")
    from torch_spyre._inductor.cost_model import _reused_operand_stream_excess_ns
    from torch_spyre._inductor.scratchpad.cpsat_table_lowering import (
        COST_SCALE,
        lower_cost_with_tables,
    )
    from torch_spyre._inductor.scratchpad.ilp_solver_ortools import (
        _CoreDivisionBufferWithCpVars,
    )
    from torch_spyre._inductor.scratchpad.plan_solver import (
        CoreDivisionBuffer,
    )
    from torch_spyre._inductor.optimizer.work_division import CoreDivisionAndTiling

    d0, d1 = sympy.symbols("d0 d1")
    shapes = ((1, 1), (2, 1), (8, 1), (1, 8), (8, 4), (32, 1))
    buffer = CoreDivisionBuffer(
        "buf42",
        ELEMS,
        [0, 1],
        core_divisions=[
            CoreDivisionAndTiling.create(splits={d0: a, d1: b}) for a, b in shapes
        ],
    )
    model = cp_model.CpModel()
    wrapper = _CoreDivisionBufferWithCpVars(
        buffer=buffer, model=model, capacity_units=ELEMS
    )
    split = buffer.sym_core_divs
    resident = sympy.Symbol("is_lx_arg10_1", integer=True, nonnegative=True)
    p = CostParams()
    op = _decode_pv(split[d0] * split[d1], split[d0])
    op.args[1].is_lx = resident
    op.args[1].read_run_bytes = 2048 / split[d1]
    expr = sympy.sympify(_reused_operand_stream_excess_ns([op], p))
    assert expr.free_symbols

    is_lx = model.new_bool_var(resident.name)
    sym_map = {resident.name: is_lx}
    buffer_map = {}
    for key, symbol in split.items():
        sym_map[symbol.name] = wrapper.cp_core_divs[key]
        buffer_map[symbol.name] = (wrapper, wrapper.cp_core_divs_raw[key])
    model.minimize(lower_cost_with_tables(model, sym_map, buffer_map, expr, cap=8192))

    solver = cp_model.CpSolver()
    for index, (a, b) in enumerate(shapes):
        for lx in (0, 1):
            fixed = model.clone()
            fixed.add(wrapper.division == index)
            fixed.add(is_lx == lx)
            expected = float(
                expr.xreplace({split[d0]: a, split[d1]: b, resident: sympy.Integer(lx)})
            )
            assert solver.solve(fixed) == cp_model.OPTIMAL
            assert solver.objective_value / COST_SCALE == pytest.approx(
                expected, abs=1e-2
            )
    assert float(expr.xreplace({split[d0]: 2, split[d1]: 1, resident: 0})) > 0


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


def test_a_batched_operand_runs_one_batch_element_at_a_time(monkeypatch):
    """A cache-position-first value cache [S, H, D] is one contiguous run over
    every head, but a batched matmul loads one head's [S, D] block at a time:
    rows of D elements."""
    from types import SimpleNamespace

    from torch_spyre._inductor import cost_features as dcm

    b, h, m, s, d = sympy.symbols("b h m s d", integer=True, nonnegative=True)
    coords = [s, h, sympy.floor(d / 64), b, sympy.Mod(d, 64)]
    dims = [512, 8, 2, 1, 64]
    space = {b: 1, h: 8, m: 2, s: 512, d: 128}

    def run(slices):
        return dcm._contiguous_device_run(
            coords, dims, space, slices, stick_planes=True
        )

    assert run({}) == 512 * 8 * 128
    assert run({h: 8}) == 128

    def dep(index):
        return SimpleNamespace(index=index)

    write = dep(h * 256 + m * 128 + d)
    p_read, v_read = dep(h * 1024 + m * 512 + s), dep(s * 1024 + h * 128 + d)
    op = SimpleNamespace()
    bmm = SimpleNamespace(reads=[p_read, v_read], writes=[write])
    assert dcm._batch_symbols(op, bmm, space) == {h}
    # A plain matmul, or a 3d-2d projection whose weight has no batch dim.
    mm = SimpleNamespace(reads=[dep(m * 512 + s), dep(s * 128 + d)], writes=[write])
    assert dcm._batch_symbols(op, mm, space) == set()

    # Unknown reads (e.g. StarDep) must not leave a partial operand pair
    # that proves a batch dimension. Exercise both two and three reads.
    from torch._inductor.dependencies import StarDep
    from torch._inductor.virtualized import V
    from unittest.mock import Mock

    unknown = StarDep("unknown")
    for reads in ([p_read, unknown], [p_read, v_read, unknown]):
        assert (
            dcm._batch_symbols(op, SimpleNamespace(reads=reads, writes=[write]), space)
            == set()
        )

    # The extraction shares the expensive trace/coordinate work and preserves
    # the independently calculated full-cache and per-head run lengths above.
    v_read.name = "values"
    layout = SimpleNamespace(device_size=dims)
    buffer = SimpleNamespace(
        get_layout=lambda: SimpleNamespace(device_layout=layout),
        get_dtype=lambda: torch.float16,
    )
    op.get_read_writes = Mock(return_value=bmm)
    coordinates = Mock(return_value=coords)
    monkeypatch.setattr(dcm, "iteration_space_from_op", lambda _: space)
    monkeypatch.setattr(dcm, "_work_slices", lambda *args: {})
    monkeypatch.setattr(dcm, "_read_device_coordinates", coordinates)
    with V.set_graph_handler(SimpleNamespace(get_buffer=lambda _: buffer)):
        assert dcm._read_runs_bytes(op, v_read, include_batch=True) == (
            2 * 512 * 8 * 128,
            2 * 128,
        )
    op.get_read_writes.assert_called_once_with()
    coordinates.assert_called_once()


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


_PASS = _MM_K * _MM_N * 2  # one pass over the weight


def _shared_weight_bundle(weight=None, tiles=True, name="arg1_1"):
    """Two row-tiled matmuls of one fused bundle reading the same weight ``name``;
    ``weight`` overrides the second reader's weight arg, ``tiles`` its output tiling."""
    first, second = _row_tiled_matmul(TRIPS), _row_tiled_matmul(TRIPS)
    second = dataclasses.replace(
        second,
        name="mm_2",
        tiles_output_dim=tiles,
        args=[
            dataclasses.replace(second.args[0], name="buf1"),
            dataclasses.replace(second.args[1], name="arg2_1"),
            dataclasses.replace(second.args[2], **(weight or {})),
        ],
    )
    for op in (first, second):
        op.args[2].name = name
    return [first, second]


@pytest.mark.parametrize(
    "weight, tiles, name, repeats, weight_left, per_op_repeats, per_op_weight_left",
    [
        # One load: R keeps one reader's 8 passes, its 7 repeats come out once.
        # The per-op path reads the weight per reader: 1 base pass + 7 repeats each.
        (None, True, "arg1_1", TRIPS - 1, 1, 2 * (TRIPS - 1), 2),
        # An internal buffer is summed per read, as in `_fused_hbm_bytes`.
        (None, True, "buf7", 2 * (TRIPS - 1), 2, 2 * (TRIPS - 1), 2),
        # R keeps the second reader's 16 replica loads; no repeats are left.
        # Per op, the looped reader keeps 1 base pass + its own 7; the replica
        # reader's loads are all replica loads.
        ({"loop_factor": 1, "replication": 16}, False, "arg1_1", 0, 0, TRIPS - 1, 1),
        # R keeps the looped use (8 passes) and 4 of them leave as the other
        # reader's replica loads: the repeats are capped at the 4 left.
        ({"loop_factor": 1, "replication": 4}, False, "arg1_1", 4, 0, TRIPS - 1, 1),
    ],
    ids=["both-looped", "internal-buffer", "replica-use-kept", "looped-use-kept"],
)
def test_r_loses_only_what_it_holds_for_a_shared_weight(
    weight, tiles, name, repeats, weight_left, per_op_repeats, per_op_weight_left
):
    ops = _shared_weight_bundle(weight, tiles, name)
    single = [
        dataclasses.replace(
            o, args=[dataclasses.replace(a, loop_factor=1) for a in o.args]
        )
        for o in ops
    ]
    p = CostParams(overlap_gamma=0.0)
    r, _ = _fused_hbm_bytes(ops)
    rep_bytes, _ = _replicated_operand_reads(ops, p)
    activations = sum(o.args[1].elems * o.dtype_bytes for o in ops)
    assert _loop_reread_bytes(ops) == repeats * _PASS
    left = r - rep_bytes - _loop_reread_base_bytes(ops, p)
    assert left == activations + weight_left * _PASS
    # Absolute bytes on each path: base read + repeats is the path's whole read less
    # replica loads. The bundle path reads a shared graph input once; the per-op path
    # (a broadcast bias selects it) reads it per reader and charges each reader the
    # repeats subtracted from its own read.
    assert _priced_reads(ops, p) == ("bundle", left, repeats * _PASS)
    assert left + repeats * _PASS == r - rep_bytes
    bias = _bias_add()
    per_op = ops + [bias]
    path, base, loop = _priced_reads(per_op, p)
    assert path == "per-op"
    assert base == activations + bias.read_bytes() + per_op_weight_left * _PASS
    assert loop == per_op_repeats * _PASS
    # explain, on both matmul branches, reports the bytes the selected path prices:
    # the bundle R is labelled as such, the per-op line gives the priced bytes, and
    # the formula and the loop_reread line use the per-op repeats.
    for bundled in (True, False):
        text = explain(per_op, dataclasses.replace(p, use_bundled_cost_model=bundled))
        assert "(read, bundle view)" in text
        assert f"priced on the per-op effective-BW path: R={base}B (read)" in text
        assert f"loop_reread bytes={loop}B" in text
        assert f"loop_reread = {p.loop_reread_scale:g}*{loop}B/" in text
        if bundled:
            assert "+ loop_reread --" in text
    # Each path's fitted charge is exactly its repeats, once.
    for bias, n in (([], repeats), ([_bias_add()], per_op_repeats)):
        cost = predict_ops(ops + bias, p) - predict_ops(single + bias, p)
        once = p.loop_reread_scale * n * _PASS / p.mm_bw_read_gbps
        assert cost == pytest.approx(once, rel=1e-6, abs=1e-6)


def test_equal_uses_keep_the_repeats_in_either_order():
    """Both readers move 8 passes; only the output-tiled one has repeats."""
    ops = _shared_weight_bundle(None, tiles=False)
    assert _loop_reread_bytes(ops) == _loop_reread_bytes(ops[::-1]) == _repeat_bytes()


def _shared_weight_with(lf1, lf2, lx1, lx2, rep2=1):
    """The shared-weight bundle with each reader's weight loop count and residency
    (and the second reader's replica split) set, symbolic or numeric."""
    ops = _shared_weight_bundle({"loop_factor": lf2, "is_lx": lx2, "replication": rep2})
    ops[0].args[2] = dataclasses.replace(ops[0].args[2], loop_factor=lf1, is_lx=lx1)
    return ops


def _numeric(v, sub):
    return int(sympy.sympify(v).subs(sub)) if isinstance(v, sympy.Basic) else v


def test_symbolic_repeats_match_the_numeric_construction():
    """Independent loop counts, residencies and replica splits: building symbolically
    and substituting gives the numeric construction's repeat bytes, and nothing
    compares undecided symbolic values."""
    import itertools

    t1, t2 = sympy.symbols("t1 t2", positive=True, integer=True)
    x, y = sympy.Symbol("x_lx"), sympy.Symbol("y_lx")
    s = sympy.Symbol("split", positive=True, integer=True)
    grid = {t1: (1, 2, 8), t2: (1, 2, 8), x: (0, 1), y: (0, 1), s: (1, 4)}
    for case in (
        (t1, t2, False, False, 1),
        (8, 8, x, y, 1),
        (t1, t2, x, y, 1),
        (t1, 1, False, False, s),
    ):
        expr = sympy.sympify(_loop_reread_bytes(_shared_weight_with(*case)))
        free = sorted(expr.free_symbols, key=str)
        for vals in itertools.product(*(grid[v] for v in free)):
            sub = dict(zip(free, vals))
            numeric = _shared_weight_with(*(_numeric(v, sub) for v in case))
            assert expr.subs(sub) == _loop_reread_bytes(numeric), (case, sub)


def test_symbolic_predictions_match_the_numeric_construction():
    """predict_ops itself, on the bundle path, the per-op path and a per-op override
    that depends on an undecided residency, under report and planner params: building
    with independent loop counts and residencies and then substituting gives the
    numeric construction's prediction."""
    import itertools

    from torch_spyre._inductor.scratchpad.allocator import _COST_PARAMS

    t1, t2 = sympy.symbols("t1 t2", positive=True, integer=True)
    x, y, z = sympy.Symbol("x_lx"), sympy.Symbol("y_lx"), sympy.Symbol("z_lx")
    grid = {t1: (1, 8), t2: (1, 8), x: (0, 1), y: (0, 1), z: (0, 1)}
    params = (CostParams(overlap_gamma=0.0), CostParams(), _COST_PARAMS)
    # The residency-dependent override really is conditional.
    assert any(
        bw and cond not in (sympy.true, sympy.false)
        for bw, cond in _eff_bw_cases(_bias_add(z), params[0])
    )
    for case in ((t1, t2, False, False), (8, 8, x, y), (t1, 8, x, False)):
        for bias_lx in (None, False, z):
            extra = [] if bias_lx is None else [_bias_add(bias_lx)]
            exprs = [
                sympy.sympify(predict_ops(_shared_weight_with(*case) + extra, q))
                for q in params
            ]
            free = sorted(set().union(*(e.free_symbols for e in exprs)), key=str)
            for vals in itertools.product(*(grid[v] for v in free)):
                sub = dict(zip(free, vals))
                extra_n = (
                    [] if bias_lx is None else [_bias_add(_numeric(bias_lx, sub) == 1)]
                )
                ops = _shared_weight_with(*(_numeric(v, sub) for v in case)) + extra_n
                for e, q in zip(exprs, params):
                    assert float(e.subs(sub)) == pytest.approx(
                        predict_ops(ops, q), rel=1e-9
                    ), (case, sub, q.loop_reread_scale, q.overlap_gamma)


def test_planner_params_do_not_evaluate_the_reread_term(monkeypatch):
    """At loop_reread_scale == 0 nothing is moved out of R, so the fitted term is
    skipped, not evaluated and multiplied by zero."""
    from torch_spyre._inductor import cost_model
    from torch_spyre._inductor.scratchpad.allocator import _COST_PARAMS

    for bundle in (
        [_row_tiled_matmul(TRIPS)],
        [_row_tiled_matmul(TRIPS), _bias_add()],
        _shared_weight_bundle(None),
    ):
        expected = predict_ops(bundle, _COST_PARAMS)

        def refuse(ops):
            raise AssertionError("evaluated at scale 0")

        with monkeypatch.context() as m:
            m.setattr(cost_model, "_loop_reread_bytes", refuse)
            assert predict_ops(bundle, _COST_PARAMS) == expected


def test_a_shared_weight_follows_the_symbolic_max_r_keeps():
    """When the solver decides which reader's use is larger, ``_fused_hbm_bytes``
    keeps a ``sympy.Max``; the repeats follow the same choice."""
    tiles = sympy.Symbol("tiles", positive=True, integer=True)
    ops = _shared_weight_bundle({"loop_factor": tiles}, tiles=False)
    repeats = sympy.sympify(_loop_reread_bytes(ops))
    assert repeats.subs(tiles, 2) == _repeat_bytes()  # the looped reader is larger
    assert repeats.subs(tiles, 16) == 0  # the other reader's use is kept


def test_a_resident_or_replica_weight_has_no_repeats():
    """A resident weight is not in R, and a per-core replica's loads (repeats
    included) are priced as replica reads, so neither has repeats left in R --
    concretely or under a solver symbol."""
    resident, replica = _row_tiled_matmul(TRIPS), _row_tiled_matmul(TRIPS)
    resident.args[2].is_lx = True
    replica.args[2].replication = 4
    assert _loop_reread_bytes([resident]) == 0
    assert _loop_reread_bytes([replica]) == 0

    x = sympy.Symbol("x_lx")
    split = sympy.Symbol("split", positive=True, integer=True)
    resident.args[2].is_lx = x
    replica.args[2].replication = split
    assert sympy.expand(_loop_reread_bytes([resident]) - _repeat_bytes() * (1 - x)) == 0
    repeats = sympy.sympify(_loop_reread_bytes([replica]))
    assert repeats.subs(split, 1) == _repeat_bytes()
    assert repeats.subs(split, 4) == 0


def _bias_add(is_lx=False):
    """A pointwise add of a broadcast bias to the matmul's output: its broadcast
    operand sends the bundle down the per-op effective-bandwidth path (only when the
    full input is in HBM, if ``is_lx`` is a residency decision)."""
    rows, cols = _MM_M, _MM_N
    return OpFeatures(
        name="add",
        is_reduction=False,
        out_elems=rows * cols,
        cores=_MM_CORES,
        dtype_bytes=2,
        args=[
            ArgTraffic(name="buf5", role="output", is_lx=False, elems=rows * cols),
            ArgTraffic(name="buf0", role="input", is_lx=is_lx, elems=rows * cols),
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


@pytest.mark.parametrize("bundled", [True, False])
def test_explain_prints_the_r_predict_ops_prices(bundled):
    """Both matmul explain paths print R without replica loads or loop repeats, as
    ``predict_ops`` prices it, in whole bytes for extracted (sympy Integer) sizes."""
    p = CostParams(use_bundled_cost_model=bundled)
    op = _row_tiled_matmul(TRIPS)
    op.args = [dataclasses.replace(a, elems=sympy.Integer(a.elems)) for a in op.args]
    op.args[1].replication = 4
    r, _ = _fused_hbm_bytes([op])
    rep_bytes, _ = _replicated_operand_reads([op], p)
    text = explain([op], p)
    assert f"R={int(r - rep_bytes) - _repeat_bytes()}B (read)" in text
    assert "replicated operand reads = " in text
    assert "loop_reread = " in text
