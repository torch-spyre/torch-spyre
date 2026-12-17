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

"""Physical source runs, DMA request costs and solver decisions for DL16 swaps."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import sympy
import torch
from torch._inductor.dependencies import MemoryDep
from torch._inductor.virtualized import V
from torch_spyre._C import DataFormats, SpyreTensorLayout
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor import cost_model as cm
from torch_spyre._inductor import cost_features as dcm
from torch_spyre._inductor.optimizer import cd_buffers as cd_buffers_module
from torch_spyre._inductor.optimizer.cost_inputs import pricing_operations


B, X, N = sympy.symbols("b x n", integer=True, nonnegative=True)


def run_bytes(sb, sx, *, b=8, x=128, n=1024):
    return 2 * dcm._contiguous_device_run(
        [N, B, sympy.floor(X / 64), sympy.Mod(X, 64)],
        [33280, b, x // 64, 64],
        {B: b, X: x, N: n},
        {B: sb, X: sx, N: 1},
    )


def restickify(sb=8, sx=1, *, b=8, x=128, n=1024, trips=1):
    elems = b * x * n
    return cm.OpFeatures(
        name="transpose",
        is_reduction=False,
        out_elems=elems,
        cores=sb * sx,
        dtype_bytes=2,
        loop_trip=trips,
        hbm_pattern="restickify",
        transport_read_run_bytes=run_bytes(sb, sx, b=b, x=x, n=n),
        transport_tile_elems=elems,
        args=[
            cm.ArgTraffic("input", "input", False, elems, loop_factor=trips),
            cm.ArgTraffic("output", "output", False, elems, loop_factor=trips),
        ],
    )


@pytest.mark.parametrize(
    "sb,sx,expected",
    [(8, 1, 256), (8, 2, 128), (4, 1, 512), (4, 2, 128), (2, 1, 1024), (1, 1, 2097152)],
)
def test_source_run_matches_measured_dma_burst(sb, sx, expected):
    assert run_bytes(sb, sx) == expected


@pytest.mark.parametrize("stick_planes", [False, True])
def test_a_memoized_device_run_matches_an_uncached_one(monkeypatch, stick_planes):
    """The division-independent axes are memoized; every run, the first and
    the repeated ones, must still be what an uncached derivation returns."""
    access = (
        [N, B, sympy.floor(X / 64), sympy.Mod(X, 64)],
        [33280, 8, 2, 64],
        {B: 8, X: 128, N: 1024},
    )
    divisions = [{B: sb, X: sx, N: 1} for sb in (1, 2, 4, 8) for sx in (1, 2)]

    def runs():
        return [
            dcm._contiguous_device_run(*access, d, stick_planes=stick_planes)
            for d in divisions
        ]

    dcm._device_run_axes.cache_clear()
    memoized = runs() + runs()
    monkeypatch.setattr(dcm, "_device_run_axes", dcm._device_run_axes.__wrapped__)
    assert memoized == runs() + runs()


def test_an_access_is_derived_once_however_many_divisions_ask():
    dcm._device_run_axes.cache_clear()
    run_bytes(8, 1)
    run_bytes(4, 2)
    run_bytes(2, 1)
    info = dcm._device_run_axes.cache_info()
    assert (info.misses, info.hits) == (1, 2)


def test_device_coordinates_are_memoized_on_the_op(monkeypatch):
    """A read's device coordinates are derived once per op, and again whenever
    what they depend on changes on the same op: the read buffer's device layout, or a loop variable
    that loop lowering declares on the op."""
    calls = []

    def counted(src, read, indirect_sizes, *, op):
        calls.append((src, read))
        return [sympy.Integer(len(calls))]

    monkeypatch.setattr(dcm, "device_coordinates", counted)
    op = SimpleNamespace(dim_hints=[])
    layout = SpyreTensorLayout([8, 128], torch.float16)
    first = dcm._read_device_coordinates(layout, "read", op)
    first.append("edited")  # a caller's edit must not reach the memo
    assert dcm._read_device_coordinates(layout, "read", op) == [1]
    same = SpyreTensorLayout([8, 128], torch.float16)
    assert dcm._read_device_coordinates(same, "read", op) == [1]
    assert len(calls) == 1

    other = SpyreTensorLayout([16, 128], torch.float16)
    assert dcm._read_device_coordinates(other, "read", op) == [2]
    u0 = sympy.Symbol("u0", integer=True)
    op.dim_hints = [SimpleNamespace(loop_var=u0, loop_var_range=4)]
    assert dcm._read_device_coordinates(layout, "read", op) == [3]
    assert dcm._read_device_coordinates(layout, "read", SimpleNamespace()) == [4]
    assert len(calls) == 4


def test_memoized_device_coordinates_match_a_fresh_derivation():
    """The memo key must hold every input ``device_coordinates`` reads; if it
    missed one, a hit would return a stale answer. Check each hit, and each
    change the key exists for, against the real, uncached function."""
    d0, d1 = sympy.symbols("d0 d1", integer=True, nonnegative=True)
    u0 = sympy.Symbol("u0", integer=True)
    read = MemoryDep("buf0", 128 * d0 + d1 + 1024 * u0, (d0, d1), (8, 128))
    layout = SpyreTensorLayout([32, 128], torch.float16)
    restickified = SpyreTensorLayout([32, 128], [128, 1], torch.float16, [1, 0])
    op = SimpleNamespace(dim_hints=[])

    def check(src):
        cached = dcm._read_device_coordinates(src, read, op)
        assert cached == dcm.device_coordinates(src, read, None, op=op)
        return cached

    first = check(layout)
    assert check(layout) == first  # a hit
    # What loop lowering does: declare the splice trip counter on the op.
    op.dim_hints = [SimpleNamespace(loop_var=u0, loop_var_range=4)]
    check(layout)
    # What a stick pass does: replace the read buffer's device layout.
    assert check(restickified) != first
    assert check(layout) == first


def test_reads_follow_the_shared_memo(monkeypatch):
    """Feature extraction reads an op's dependencies through ``op_read_writes``
    for every caller, the post-pass report included. An in-place edit of an op's reads therefore reaches it only once
    the edit calls ``invalidate_op_read_writes``, as the memo's contract says."""
    from torch_spyre._inductor.pass_utils import invalidate_op_read_writes

    class Op:
        def __init__(self):
            self.read = "first"

        def get_read_writes(self):
            dep = SimpleNamespace(index=self.read)
            return SimpleNamespace(reads=[dep], writes=[dep])

    monkeypatch.setattr(dcm, "iteration_space_from_op", lambda op: {})
    monkeypatch.setattr(
        dcm, "_work_slices", lambda op, write, read, space, slices: {"read": read}
    )
    op = Op()
    assert dcm._resolved_work_slices(op) == {"read": "first"}
    op.read = "rewritten"
    assert dcm._resolved_work_slices(op) == {"read": "first"}
    invalidate_op_read_writes(op)
    assert dcm._resolved_work_slices(op) == {"read": "rewritten"}


def test_geometry_keeps_symbolic_splits_and_physical_gaps():
    sb, sx = sympy.symbols("sb sx", integer=True, positive=True)
    expr = run_bytes(sb, sx)
    for b in (1, 2, 4, 8):
        for x in (1, 2):
            assert expr.xreplace({sb: b, sx: x}) == run_bytes(b, x)
    # Padding in X prevents coalescing across B, even though B is unsplit.
    assert (
        dcm._contiguous_device_run(
            [N, B, X], [1024, 8, 256], {N: 1024, B: 8, X: 128}, {}
        )
        == 128
    )
    # A genuine non-affine stick transpose cannot be called a contiguous read.
    assert (
        dcm._contiguous_device_run(
            [sympy.floor(X / 64), N, sympy.Mod(X, 64)],
            [2, 1024, 64],
            {X: 128, N: 1024},
            {},
        )
        is None
    )


@pytest.mark.parametrize(
    "sb,sx,observed_us",
    [
        (1, 1, 54.03),
        (2, 1, 39.14),
        (4, 1, 51.03),
        (8, 1, 81.21),
        (2, 2, 142.94),
        (4, 2, 142.56),
        (8, 2, 142.03),
    ],
)
def test_independent_device_measurements(sb, sx, observed_us):
    op = restickify(sb, sx)
    p = cm.CostParams()
    predicted = 2 * op.transport_tile_elems * 2 / p.bw_restickify_gbps
    predicted += cm._transport_dma_excess_ns([op], p)
    assert float(predicted / 1000) == pytest.approx(observed_us, rel=0.12)


@pytest.mark.parametrize("n,trips", [(512, 1), (512, 128), (1024, 32), (2048, 128)])
def test_tile_size_and_repetition_scale_work_not_applicability(n, trips):
    p = cm.CostParams()
    anchor = cm._transport_dma_excess_ns([restickify(8, 2)], p)
    value = cm._transport_dma_excess_ns([restickify(8, 2, n=n, trips=trips)], p)
    assert float(value) == pytest.approx(float(anchor) * n / 1024 * trips)


def test_wider_stick_axis_changes_the_ranking_without_size_lookup():
    p = cm.CostParams()
    # Same payload, wider X: 8x4 has 32 request streams, unlike the 16 of 8x2.
    op = restickify(8, 4, x=256, n=512)
    baseline = 2 * op.transport_tile_elems * 2 / p.bw_restickify_gbps
    estimate = baseline + cm._transport_dma_excess_ns([op], p)
    assert float(estimate / 1000) == pytest.approx(76.81, rel=0.12)
    assert cm.predict_ops([restickify(4, 1)]) < cm.predict_ops([restickify(8, 1)])
    assert cm.predict_ops([restickify(8, 1)]) < cm.predict_ops([restickify(4, 2)])


def test_residency_dtype_and_unknown_geometry():
    p = cm.CostParams()
    op = restickify(8, 2)
    for candidate in (
        replace(op, dtype_bytes=4),
        replace(op, transport_read_run_bytes=None),
        replace(op, transport_tile_elems=None),
        replace(op, transport_read_run_bytes=0),
        replace(op, transport_tile_elems=0),
        replace(op, cores=3),
    ):
        assert not cm.transport_dma_cost_available(candidate, p)
        assert cm._transport_dma_excess_ns([candidate], p) == 0
    args = [replace(op.args[0], is_lx=True), op.args[1]]
    assert cm._transport_dma_excess_ns([replace(op, args=args)], p) == 0
    is_lx = sympy.Symbol("is_lx", integer=True)
    symbolic = replace(op, args=[replace(op.args[0], is_lx=is_lx), op.args[1]])
    expr = cm._transport_dma_excess_ns([symbolic], p)
    assert expr.xreplace({is_lx: 1}) == 0
    assert expr.xreplace({is_lx: 0}) == cm._transport_dma_excess_ns([op], p)
    assert (
        cm._transport_dma_excess_ns([op], replace(p, transport_dma_ns_per_request={}))
        == 0
    )


def _activation(cores, run, elems=512 * 704, trips=128):
    """A one-input, one-output arithmetic op reading ``run`` contiguous bytes per core."""
    return cm.OpFeatures(
        name="gelu",
        is_reduction=False,
        out_elems=elems,
        cores=cores,
        dtype_bytes=2,
        loop_trip=trips,
        transport_read_run_bytes=run,
        transport_tile_elems=elems,
        transport_compute_read=True,
        args=[
            cm.ArgTraffic("in", "input", False, elems, loop_factor=trips),
            cm.ArgTraffic("out", "output", True, elems, loop_factor=trips),
        ],
    )


def test_compute_read_prices_a_stick_split_at_an_uncalibrated_count():
    """An activation over [512 rows, 11 stick planes] reads HBM once.

    Eight row-slices read 90 KB runs; splitting the stick axis 11 ways (2 x 11 = 22
    cores) shrinks the run to one 128 B stick. Both choices used to cost the same:
    the law skipped arithmetic ops, and 22 is not a calibrated copy count.
    """
    p = cm.CostParams()
    elems, trips = 512 * 704, 128
    rows8, sticks22 = _activation(8, 90112), _activation(22, 128)
    assert cm.transport_dma_cost_available(sticks22, p)
    assert cm._transport_dma_excess_ns([rows8], p) == 0
    payload = elems * 2
    per_trip = (payload / 128) * p.transport_dma_ns_per_request[16]
    per_trip -= payload / p.bw_peak_gbps
    assert float(cm._transport_dma_excess_ns([sticks22], p)) == pytest.approx(
        per_trip * trips
    )
    # A plain copy never runs at an uncalibrated count, so it stays unpriced there.
    copy = replace(sticks22, transport_compute_read=False)
    assert not cm.transport_dma_cost_available(copy, p)
    assert cm._transport_dma_excess_ns([copy], p) == 0
    # The solver sees the same choice through the symbolic core count.
    cores = sympy.Symbol("cores", integer=True, positive=True)
    expr = cm._transport_dma_excess_ns([replace(sticks22, cores=cores)], p)
    assert float(expr.xreplace({cores: 22})) == pytest.approx(per_trip * trips)
    assert expr.xreplace({cores: 16}) == expr.xreplace({cores: 22})
    assert 0 < expr.xreplace({cores: 32}) < expr.xreplace({cores: 22})


@pytest.mark.parametrize("cores", [16, 22])
def test_arithmetic_transport_replaces_the_general_read_burst_charge(cores):
    """The request estimate has one owner after enabling arithmetic transport."""
    p = cm.CostParams()
    op = _activation(cores, 128)
    op = replace(op, args=[replace(op.args[0], read_run_bytes=128), op.args[1]])
    payload = op.transport_tile_elems * op.dtype_bytes
    expected = op.loop_trip * (
        payload / 128 * p.transport_dma_ns_per_request[16] - payload / p.bw_peak_gbps
    )
    assert cm._transport_dma_excess_ns([op], p) == pytest.approx(expected)
    assert cm._read_burst_excess_ns([op], p) == 0

    # Without transport geometry, the general burst path prices the same read
    # by the same law: 22 cores take the 16-core rate there too (an
    # uncalibrated count priced at zero was the cheapest short-burst read).
    general = replace(op, transport_read_run_bytes=None, transport_tile_elems=None)
    assert cm._transport_dma_excess_ns([general], p) == 0
    assert cm._read_burst_excess_ns([general], p) == pytest.approx(expected)


def test_a_mixed_bundle_prices_only_the_arithmetic_read_at_an_uncalibrated_count():
    """One bundle holding a plain copy, an arithmetic op and a matmul. At 22 cores the
    copy is unpriced (no copy was calibrated there) and the matmul has no source-run
    geometry, so only the arithmetic op contributes; at a calibrated count the copy
    is priced too and the bundle is the sum of its members."""
    p = cm.CostParams()
    gelu = _activation(22, 128)
    copy = replace(gelu, name="copy", transport_compute_read=False)
    matmul = replace(
        gelu,
        name="mm",
        is_matmul=True,
        transport_read_run_bytes=None,
        transport_tile_elems=None,
        transport_compute_read=False,
    )
    alone = cm._transport_dma_excess_ns([gelu], p)
    assert alone > 0
    assert cm._transport_dma_excess_ns([copy, gelu, matmul], p) == alone
    gelu16, copy16 = replace(gelu, cores=16), replace(copy, cores=16)
    both = cm._transport_dma_excess_ns([copy16, gelu16, matmul], p)
    assert both == cm._transport_dma_excess_ns(
        [copy16], p
    ) + cm._transport_dma_excess_ns([gelu16], p)
    assert cm._transport_dma_excess_ns([copy16], p) > 0


def test_staging_copy_keeps_the_source_request_cost():
    p = cm.CostParams()
    direct = replace(restickify(8, 2), hbm_pattern="")
    staging = replace(
        direct, args=[direct.args[0], replace(direct.args[1], is_lx=True)]
    )
    consumer = replace(
        restickify(8, 2), args=[replace(direct.args[0], is_lx=True), direct.args[1]]
    )
    expected = cm._transport_dma_excess_ns([direct], p)
    assert expected > 0
    assert cm._transport_dma_excess_ns([staging, consumer], p) == expected
    is_lx = sympy.Symbol("output_is_lx", integer=True)
    symbolic = replace(
        direct, args=[direct.args[0], replace(direct.args[1], is_lx=is_lx)]
    )
    expr = sympy.sympify(cm._transport_dma_excess_ns([symbolic], p))
    assert expr.xreplace({is_lx: 0}) == expected
    assert expr.xreplace({is_lx: 1}) == expected


@pytest.mark.parametrize(
    "sb,sx,observed_us", [(4, 1, 49.11), (8, 1, 82.32), (4, 2, 153.81), (8, 2, 155.28)]
)
def test_copy_only_control(sb, sx, observed_us):
    # Compare the split-dependent increment: the pre-existing balanced-copy
    # bandwidth/turnaround estimate is not recalibrated by this change.
    op = replace(restickify(sb, sx), hbm_pattern="")
    anchor = replace(restickify(2, 1), hbm_pattern="")
    predicted_delta = cm.predict_ops([op]) - cm.predict_ops([anchor])
    assert float(predicted_delta / 1000) == pytest.approx(observed_us - 34.30, rel=0.15)


def test_long_contiguous_read_has_no_request_surcharge():
    op = replace(restickify(), transport_read_run_bytes=32768)
    assert cm.transport_dma_cost_available(op, cm.CostParams())
    assert cm._transport_dma_excess_ns([op], cm.CostParams()) == 0


def test_request_excess_is_not_spill_derated(monkeypatch):
    op = restickify(8, 2, trips=128)
    p = cm.CostParams()
    disabled = replace(p, transport_dma_ns_per_request={})
    extra = float(cm._transport_dma_excess_ns([op], p))
    monkeypatch.setattr(cm, "_lx_spill_bw_derate", lambda *args: 0.5)
    assert float(
        cm.predict_ops([op], p) - cm.predict_ops([op], disabled)
    ) == pytest.approx(extra)


def test_invalid_or_element_strided_geometry_is_unknown():
    assert dcm._contiguous_device_run([X], [128], {X: 0}, {}) is None
    assert dcm._contiguous_device_run([2 * X], [256], {X: 128}, {}) is None


def test_serialization_defaults_and_roundtrip():
    record = cm.op_to_dict(restickify())
    assert cm.op_from_dict(record) == restickify()
    record.pop("transport_read_run_bytes")
    record.pop("transport_tile_elems")
    assert cm._transport_dma_excess_ns([cm.op_from_dict(record)], cm.CostParams()) == 0


@pytest.mark.parametrize("n,trips", [(1024, 1), (1024, 128), (16384, 1)])
def test_symbolic_cpsat_picks_measured_fast_division(n, trips):
    cp_model = pytest.importorskip("ortools.sat.python.cp_model")
    from torch_spyre._inductor.scratchpad.cpsat_table_lowering import (
        COST_SCALE,
        lower_cost_with_tables,
    )

    sb, sx = sympy.symbols("split_b split_x", integer=True, positive=True)
    expr = sympy.sympify(cm.predict_ops([restickify(sb, sx, n=n, trips=trips)]))
    choices = [(8, 1), (8, 2), (4, 1), (4, 2), (2, 1), (1, 1)]
    model = cp_model.CpModel()
    division = model.new_int_var(0, len(choices) - 1, "division")
    variables = {}
    tables = {}
    for i, symbol in enumerate((sb, sx)):
        values = [c[i] for c in choices]
        variable = model.new_int_var_from_domain(
            cp_model.Domain.FromValues(values), symbol.name
        )
        model.add_element(division, values, variable)
        variables[symbol.name] = variable
        tables[symbol.name] = (SimpleNamespace(division=division), values)
    model.minimize(lower_cost_with_tables(model, variables, tables, expr, cap=8192))
    solver = cp_model.CpSolver()
    assert solver.solve(model) == cp_model.OPTIMAL
    assert choices[solver.value(division)] == (2, 1)
    for i, (b, x) in enumerate(choices):
        expected = float(cm.predict_ops([restickify(b, x, n=n, trips=trips)]))
        assert float(expr.xreplace({sb: b, sx: x})) == pytest.approx(expected)
        fixed = model.clone()
        fixed.add(division == i)
        assert solver.solve(fixed) == cp_model.OPTIMAL
        assert solver.objective_value / COST_SCALE == pytest.approx(expected, abs=0.1)


def test_real_layout_extraction_uses_device_order_and_invocation_extent(monkeypatch):
    _src_ds = [33280, 8, 2, 64]
    src = SpyreTensorLayout(
        device_size=_src_ds,
        stride_map=[1024, 128, 64, 1],
        device_dtype=DataFormats.SEN169_FP16,
        valid_elements={(0,): 33280, (1,): 8, (2, 3): 128},
    )
    _dst_ds = [8, 16, 128, 64]
    dst = SpyreTensorLayout(
        device_size=_dst_ds,
        stride_map=[131072, 64, 1024, 1],
        device_dtype=DataFormats.SEN169_FP16,
        valid_elements={(0,): 8, (1, 3): 1024, (2,): 128},
    )
    read = MemoryDep("input", N * 1024 + B * 128 + X, (B, X, N), (8, 128, 1024))
    write = MemoryDep("output", B * 131072 + X * 1024 + N, (B, X, N), (8, 128, 1024))
    op = SimpleNamespace(
        get_read_writes=lambda: SimpleNamespace(reads=[read], writes=[write]),
        get_layout=lambda: SimpleNamespace(device_layout=dst),
        get_dtype=lambda: torch.float16,
    )
    graph = SimpleNamespace(
        get_buffer=lambda _: SimpleNamespace(
            get_layout=lambda: SimpleNamespace(device_layout=src)
        )
    )
    monkeypatch.setattr(
        dcm, "iteration_space_from_op", lambda _: {B: 8, X: 128, N: 1024}
    )
    with V.set_graph_handler(graph):
        assert dcm._transport_read_geometry(op, {B: 8, X: 2, N: 1}) == (128, 1048576)
        assert dcm._transport_read_geometry(op) == (None, None)


@pytest.fixture
def staged_transport_graph(monkeypatch):
    from torch import fx
    from torch._inductor.graph import GraphLowering
    from torch._inductor.ir import ComputedBuffer, InputBuffer, Pointwise
    from torch._inductor.virtualized import ops
    from torch_spyre._inductor.ir import FixedTiledLayout
    from torch_spyre._inductor.loop_node import LoopMember
    from torch_spyre._inductor.read_copy_elision import ReadCopyElisionRecord
    from torch_spyre._inductor.pass_utils import commit_iteration_space_ownership
    from torch_spyre._inductor.propagate_hints import DimHint

    from torch_spyre._inductor import read_copy_elision as rce

    u0 = sympy.Symbol("u0", integer=True, nonnegative=True)

    # TODO(#6509): the proof's local bound (``_affine_bounds``) does not tolerate a loop
    # variable in the index, so on a real looped graph, where the direct read
    # carries its loop term (stage 7.2b), it declines ("source element range is
    # not statically provable") even though the advance bound is right. This
    # fixture models the intended behaviour: the local bound is the index at
    # loop trip zero.
    local_bounds = rce._affine_bounds

    def loop_aware_bounds(dep):
        index = dep.index.xreplace({u0: sympy.S.Zero})
        return local_bounds(MemoryDep(dep.name, index, dep.var_names, dep.size))

    monkeypatch.setattr(rce, "_affine_bounds", loop_aware_bounds)
    original_affine_bounds = local_bounds
    graph = GraphLowering(fx.symbolic_trace(lambda: None))
    device = torch.device("spyre")

    def layout(shape, strides, device_size, stride_map, valid_elements):
        return FixedTiledLayout(
            device,
            torch.float16,
            list(map(sympy.Integer, shape)),
            list(map(sympy.Integer, strides)),
            SpyreTensorLayout(
                device_size=device_size,
                stride_map=stride_map,
                device_dtype=DataFormats.SEN169_FP16,
                valid_elements=valid_elements,
            ),
        )

    with V.set_graph_handler(graph):
        source = InputBuffer(
            name="input",
            layout=layout(
                [32768, 8, 128],
                [1024, 128, 1],
                [32768, 8, 2, 64],
                [1024, 128, 64, 1],
                {(0,): 32768, (1,): 8, (2, 3): 128},
            ),
        )
        stage = ComputedBuffer(
            name="stage",
            layout=layout(
                [1024, 8, 128],
                [1024, 128, 1],
                [8, 2, 1024, 64],
                [128, 64, 1024, 1],
                {(0,): 8, (1, 3): 128, (2,): 1024},
            ),
            data=Pointwise(
                device=device,
                dtype=torch.float16,
                inner_fn=lambda i: ops.load(
                    "input", 1024 * i[0] + 128 * i[1] + i[2] + 1048576 * u0
                ),
                ranges=list(map(sympy.Integer, [1024, 8, 128])),
            ),
        )
        consumer = ComputedBuffer(
            name="consumer",
            layout=layout(
                [8, 128, 1024],
                [131072, 1024, 1],
                [8, 16, 128, 64],
                [131072, 64, 1024, 1],
                {(0,): 8, (1, 3): 1024, (2,): 128},
            ),
            data=Pointwise(
                device=device,
                dtype=torch.float16,
                inner_fn=lambda i: ops.load("stage", 1024 * i[2] + 128 * i[0] + i[1]),
                ranges=list(map(sympy.Integer, [8, 128, 1024])),
            ),
        )
        for op in (source, stage, consumer):
            graph.name_to_buffer[op.get_name()] = op
        graph.graph_inputs = {"input": source}
        graph.graph_input_names = ["input"]
        graph.graph_outputs = []
        graph.operations = [stage, consumer]
        for op in (stage, consumer):
            op.operation_name = op.get_name()
            commit_iteration_space_ownership(op, {})
        # The loop walks the source 1024 rows (1048576 elements) per trip; the
        # staged copy carries the term in its read of the input, the consumer
        # reads the copy at a fixed address.
        hint = DimHint(
            dim_names=[],
            split_count=1,
            loop_var=u0,
            is_reduction=False,
            loop_var_range=sympy.Integer(32),
        )
        for op in (stage, consumer):
            op.dim_hints = [hint]
        stage.loop_member = LoopMember((0,), [sympy.Integer(32)], [[]])
        consumer.loop_member = LoopMember((0,), [sympy.Integer(32)], [[]])
        consumer._read_copy_elision_record = ReadCopyElisionRecord(
            consumer_name="consumer",
            copy_name="stage",
            source_name="input",
            direct_inner_fn=lambda i: ops.load(
                "input", 1024 * i[2] + 128 * i[0] + i[1] + 1048576 * u0
            ),
        )
        graph.original_affine_bounds = original_affine_bounds
        yield graph, stage, consumer


def test_a_looped_direct_read_is_declined_while_the_local_bound_ignores_the_loop_term(
    staged_transport_graph, monkeypatch
):
    """Pins today's behaviour (#6509): with the production ``_affine_bounds`` the
    direct read of a looped consumer, which carries its loop term in the index, is
    declined, although its advance bound is right. The fixture patches the local bound
    so the other tests can reach the pricing; fixing #6509 turns this test into the
    positive one."""
    from torch_spyre._inductor import read_copy_elision as rce

    graph, stage, consumer = staged_transport_graph
    monkeypatch.setattr(rce, "_affine_bounds", graph.original_affine_bounds)
    direct, reason = rce._prove_matmul_direct_read(
        consumer, stage, consumer._read_copy_elision_record
    )
    assert direct is None
    assert reason == "source element range is not statically provable"


def test_proven_direct_read_is_priced_with_consumer_splits(staged_transport_graph):
    from torch_spyre._inductor.read_copy_elision import project_transport_read_copies
    from torch_spyre._inductor.pass_utils import iteration_space_from_op

    graph, stage, consumer = staged_transport_graph
    b, x, n = iteration_space_from_op(consumer)
    splits = [
        {b: sb, x: sx, n: 1} for sb, sx in [(1, 1), (2, 1), (4, 1), (8, 1), (8, 2)]
    ]
    original_ownership = consumer.iteration_space_ownership
    original_body = consumer.data
    priced = project_transport_read_copies(graph, {"consumer": splits})
    assert len(priced) == 1
    assert priced[0] is not consumer
    assert graph.operations == [stage, consumer]
    assert consumer.iteration_space_ownership is original_ownership
    assert consumer.data is original_body
    assert next(iter(consumer.get_read_writes().reads)).name == "stage"
    assert next(iter(priced[0].get_read_writes().reads)).name == "input"
    for split in splits:
        feats = dcm.extract_op_features(priced[0], split)
        assert feats.transport_tile_elems == 1048576
        assert feats.transport_read_run_bytes == run_bytes(split[b], split[x])
    sb, sx = sympy.symbols("sb sx", positive=True, integer=True)
    feats = dcm.extract_op_features(priced[0], {b: sb, x: sx, n: 1})
    cost = cm._transport_dma_excess_ns([feats], cm.CostParams())
    assert float(cost.xreplace({sb: 2, sx: 1})) < float(cost.xreplace({sb: 8, sx: 2}))


@pytest.mark.parametrize(
    "failure",
    [
        "one_candidate",
        "disabled",
        "shared",
        "graph_output",
        "source_placement",
        "relayout",
    ],
)
def test_projection_declines_without_a_universal_proof(
    staged_transport_graph, monkeypatch, failure
):
    from torch_spyre._inductor import config, read_copy_elision as rce
    from torch_spyre._inductor.pass_utils import iteration_space_from_op

    graph, stage, consumer = staged_transport_graph
    b, x, n = iteration_space_from_op(consumer)
    splits = [{b: 2, x: 1, n: 1}, {b: 8, x: 2, n: 1}]
    divisions = {"consumer": splits}
    relayout_sources = ()
    proof = rce._prove_matmul_direct_read
    overrides = {"read_copy_elision": False} if failure == "disabled" else {}
    with config.patch(**overrides):
        if failure == "one_candidate":

            def prove(op, *args):
                if op.iteration_space_ownership.work_slices[x] == 2:
                    return None, "unsupported candidate"
                return proof(op, *args)

            monkeypatch.setattr(rce, "_prove_matmul_direct_read", prove)
        elif failure == "disabled":
            pass  # read_copy_elision=False, patched above
        elif failure == "source_placement":
            divisions["input"] = [{}]
        elif failure == "relayout":
            relayout_sources = ("stage",)
        elif failure == "graph_output":
            graph.graph_outputs = [stage]
        else:
            monkeypatch.setattr(
                rce, "_copy_readers", lambda *args: [consumer, consumer]
            )
        assert rce.project_transport_read_copies(
            graph, divisions, relayout_sources=relayout_sources
        ) == [
            stage,
            consumer,
        ]


def _prepared(settings, graph, program):
    """The solve's buffers for ``graph``, built as ``plan_allocation`` builds them:
    the optimization graph first, then the buffers read from it. Returns the
    buffers, the optimization graph and the card."""
    from torch_spyre._inductor.optimizer.cd_buffers import prepare_buffers
    from torch_spyre._inductor.scratchpad import allocator as am

    optimization_graph, hardware = am.build_optimization_graph(
        graph, settings, program=program
    )
    buffers, _ = prepare_buffers(
        optimization_graph,
        graph,
        program=program,
        size=settings.size,
        layout_planning=settings.layout_planning,
        cost_params=am._COST_PARAMS,
    )
    return buffers, optimization_graph, hardware


def _solved(settings, graph, program, prepared):
    """The solve over what ``_prepared`` returned."""
    from torch_spyre._inductor.scratchpad import allocator as am

    buffers, optimization_graph, hardware = prepared
    return am.solve_allocation(
        am.build_solver(settings, hardware, buffers),
        graph,
        optimization_graph,
        hardware,
        program=program,
        settings=settings,
    )


def test_real_allocator_keeps_proven_priced_direct_read_candidates(
    staged_transport_graph,
):
    from torch_spyre._inductor import config
    from torch_spyre._inductor.pass_utils import (
        commit_iteration_space_ownership,
        iteration_space_from_op,
    )
    from torch_spyre._inductor.scratchpad.allocator import (
        AllocatorSettings,
        division_menus,
    )
    from torch_spyre._inductor.optimizer.ortools_family import OrToolsFamily

    graph, stage, consumer = staged_transport_graph
    b, x, n = iteration_space_from_op(consumer)
    committed = {b: 8, x: 2, n: 1}
    commit_iteration_space_ownership(consumer, committed)
    original_body = consumer.data
    original_ownership = consumer.iteration_space_ownership
    allocator = AllocatorSettings(OrToolsFamily, size=2**20)
    ordinary, _ = division_menus(allocator)._enumerate_core_divisions(
        consumer, config.sencores
    )
    assert len(ordinary) > 1
    # No hand-built menu: go through the same candidate, clone and relayout
    # construction as the real joint solve.
    program = LoopProgram(graph.operations, input_names=())
    prepared = _prepared(allocator, graph, program)
    buffers = prepared[0]
    actual = next(buf for buf in buffers if buf.name == consumer.name)
    assert actual.core_divisions == ordinary
    result = _solved(allocator, graph, program, prepared)
    selected = next(buf for buf in result if buf.name == consumer.name)
    chosen = selected.core_divisions[selected.chosen_division]
    direct = pricing_operations(graph, buffers)[0]
    costs = [
        cm._transport_dma_excess_ns(
            [dcm.extract_op_features(direct, splits)], cm.CostParams()
        )
        for splits in (chosen.splits, committed)
    ]
    assert float(costs[0]) < float(costs[1])
    assert consumer.data is original_body
    assert consumer.iteration_space_ownership is original_ownership
    assert graph.operations == [stage, consumer]


def test_a_projected_direct_read_is_priced_with_its_consumer_s_executions(
    staged_transport_graph, monkeypatch
):
    """The pricing view swaps a stand-in for the consumer
    (``project_transport_read_copies``). The program holds only the consumer, so
    both allocator sites that price the stand-in (the direct-read gate and the
    objective) ask the program about the consumer: 32 trips, not a ``KeyError``."""
    from torch_spyre._inductor import config, cost_features
    from torch_spyre._inductor.pass_utils import (
        commit_iteration_space_ownership,
        iteration_space_from_op,
    )
    from torch_spyre._inductor.scratchpad.allocator import (
        AllocatorSettings,
    )
    from torch_spyre._inductor.optimizer.ortools_family import OrToolsFamily

    graph, stage, consumer = staged_transport_graph
    b, x, n = iteration_space_from_op(consumer)
    commit_iteration_space_ownership(consumer, {b: 8, x: 2, n: 1})
    program = LoopProgram(graph.operations, input_names=())
    assert program.executions_estimate(consumer) == 32
    priced = []
    real = cost_features.extract_op_features

    def spy(op, *args, **kwargs):
        features = real(op, *args, **kwargs)
        if op.get_name() == consumer.get_name():
            priced.append((op is consumer, kwargs.get("stands_in_for"), features))
        return features

    monkeypatch.setattr(cost_features, "extract_op_features", spy)
    allocator = AllocatorSettings(OrToolsFamily, size=2**20)
    with config.patch({"_cpsat_warn_on_cost_expr": False}):
        _solved(allocator, graph, program, _prepared(allocator, graph, program))
    stand_ins = [entry for entry in priced if not entry[0]]
    assert stand_ins, "no projected direct read was priced"
    for _is_consumer, stands_in_for, features in stand_ins:
        assert stands_in_for is consumer
        assert features.loop_trip == 32


@pytest.mark.parametrize(
    "failure",
    [
        "disabled_pricing",
        "core_budget",
        "unsupported_core_count",
        "unknown_geometry",
        "one_candidate",
        "graph_output",
        "shared_reader",
        "disabled_elision",
        "hint",
        "source_clone",
        "relayout",
    ],
)
def test_real_allocator_pins_unproved_or_unpriced_direct_reads(
    staged_transport_graph, monkeypatch, failure
):
    from torch._inductor.ir import ComputedBuffer
    from torch_spyre._inductor import config, read_copy_elision as rce
    from torch_spyre._inductor.pass_utils import (
        commit_iteration_space_ownership,
        iteration_space_from_op,
    )
    from torch_spyre._inductor.optimizer import division_menus as dm
    from torch_spyre._inductor.scratchpad import allocator as am
    from torch_spyre._inductor.optimizer.ortools_family import OrToolsFamily

    graph, stage, consumer = staged_transport_graph
    b, x, n = iteration_space_from_op(consumer)
    commit_iteration_space_ownership(consumer, {b: 8, x: 2, n: 1})
    overrides = {
        "core_budget": {"sencores": 8},
        "disabled_elision": {"read_copy_elision": False},
        "hint": {"ignore_work_division_hints": False},
    }.get(failure, {})
    with config.patch(**overrides):
        if failure in ("disabled_pricing", "core_budget"):
            monkeypatch.setattr(
                am,
                "_COST_PARAMS",
                replace(am._COST_PARAMS, transport_dma_ns_per_request={}),
            )
        elif failure == "unsupported_core_count":
            rates = dict(am._COST_PARAMS.transport_dma_ns_per_request)
            del rates[2]
            monkeypatch.setattr(
                am,
                "_COST_PARAMS",
                replace(am._COST_PARAMS, transport_dma_ns_per_request=rates),
            )
        elif failure == "unknown_geometry":
            monkeypatch.setattr(
                dcm, "_transport_read_geometry", lambda *args: (None, None)
            )
        elif failure == "one_candidate":
            proof = rce._prove_matmul_direct_read

            def prove(op, *args):
                if op.iteration_space_ownership.work_slices.get(b, 1) == 2:
                    return None, "unsupported candidate"
                return proof(op, *args)

            monkeypatch.setattr(rce, "_prove_matmul_direct_read", prove)
        elif failure == "graph_output":
            graph.graph_outputs = [stage]
        elif failure == "shared_reader":
            other = ComputedBuffer(
                name="other", layout=consumer.layout, data=consumer.data
            )
            other.operation_name = "other"
            other.loop_member = consumer.loop_member
            commit_iteration_space_ownership(other, {b: 8, x: 2, n: 1})
            graph.operations.append(other)
            graph.name_to_buffer[other.name] = other
        elif failure == "disabled_elision":
            pass  # read_copy_elision=False, patched above
        elif failure == "hint":
            monkeypatch.setattr(
                dm, "has_resolved_work_div_hint", lambda op: op is consumer
            )
        allocator = am.AllocatorSettings(OrToolsFamily, size=2**20)
        if failure in ("source_clone", "relayout"):
            from torch_spyre._inductor.scratchpad.plan_solver import (
                CoreDivisionAndTiling,
                CoreDivisionBuffer,
                RelayoutCopyBuffer,
            )

            build = cd_buffers_module.build_cd_bound_buffers

            def with_allocation_choice(*args, **kwargs):
                buffers, carry = build(*args, **kwargs)
                # Inject only the allocation-dependent choice, not divisions or
                # the proof. Preparation must use the same context as pricing.
                if failure == "source_clone":
                    extra = CoreDivisionBuffer(
                        "input", 128, [0, 1], core_divisions=[CoreDivisionAndTiling()]
                    )
                else:
                    extra = RelayoutCopyBuffer(
                        "shuffle",
                        128,
                        [0, 1],
                        core_divisions=[CoreDivisionAndTiling()],
                        relayout_parent=stage.name,
                    )
                return [*buffers, extra], carry

            monkeypatch.setattr(
                cd_buffers_module, "build_cd_bound_buffers", with_allocation_choice
            )
        if failure == "core_budget":
            with pytest.raises(AssertionError, match="fixed direct-read division over"):
                _prepared(
                    allocator,
                    graph,
                    LoopProgram(graph.operations, input_names=()),
                )
            return
        buffers, _, _ = _prepared(
            allocator, graph, LoopProgram(graph.operations, input_names=())
        )
        actual = next(buf for buf in buffers if buf.name == consumer.name)
        assert actual.core_divisions == [dm._fixed_core_division(consumer)]
