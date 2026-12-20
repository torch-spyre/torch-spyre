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

"""split_glu_mm_into_weight_slices: mm(x, W) cut into two last-dim halves
becomes two mm(x, W[:, a:b]) (torch_spyre/_inductor/glu_split.py)."""

import operator
import sys

import pytest
import torch
import torch.nn.functional as F
from torch import fx

import torch_spyre  # noqa: F401  (loads torch_spyre._C)
from torch_spyre._inductor import config
from torch_spyre._inductor.glu_split import split_glu_mm_into_weight_slices
from torch_spyre._inductor.scratchpad.allocator import _lx_planning_size

aten = torch.ops.aten
HID, INTER = 4096, 12800


def _meta(*shape, dtype=torch.float16):
    return torch.empty(*shape, dtype=dtype, device="meta")


def _node(g, target, args, val):
    n = g.call_function(target, args=args)
    n.meta["val"] = val
    return n


def _ph(g, name, val):
    n = g.placeholder(name)
    n.meta["val"] = val
    return n


def _glu_graph(rows=512, n=2 * INTER, x3d=False, slice_args=None, weight=None):
    """x @ w, then silu(y[..., :d]) * y[..., d:], as post-grad FX.

    ``slice_args`` overrides the (dim, start, end) of the two slices.
    """
    g = fx.Graph()
    d = n // 2
    if x3d:
        x = _ph(g, "x", _meta(1, rows, HID))
        x2 = _node(g, aten.view.default, (x, [rows, HID]), _meta(rows, HID))
    else:
        x = x2 = _ph(g, "x", _meta(rows, HID))
    w = _ph(g, "w", _meta(HID, n))
    if weight is not None:
        w = weight(g, w)
    mm = _node(g, aten.mm.default, (x2, w), _meta(rows, n))
    src = mm
    lead = [rows]
    if x3d:
        src = _node(g, aten.view.default, (mm, [1, rows, n]), _meta(1, rows, n))
        lead = [1, rows]
    s0, s1 = slice_args or ((len(lead), 0, d), (len(lead), d, sys.maxsize))
    a = _node(g, aten.slice.Tensor, (src, *s0), _meta(*lead, d))
    b = _node(g, aten.slice.Tensor, (src, *s1), _meta(*lead, n - d))
    silu = _node(g, aten.silu.default, (a,), _meta(*lead, d))
    out = _node(g, aten.mul.Tensor, (silu, b), _meta(*lead, d))
    g.output((out,))
    return g


def _mms(g):
    return [
        n for n in g.nodes if n.op == "call_function" and n.target is aten.mm.default
    ]


def _ops(g):
    return [str(n.target) for n in g.nodes if n.op == "call_function"]


def _weight_slices(g):
    return sorted(
        tuple(m.args[1].args[1:])
        for m in _mms(g)
        if m.args[1].target is aten.slice.Tensor
    )


def _no_slice_of_mm(g):
    for n in g.nodes:
        if n.op == "call_function" and n.target is aten.slice.Tensor:
            src = n.args[0]
            if src.op == "call_function" and src.target in (
                aten.mm.default,
                aten.view.default,
            ):
                return False
    return True


def test_glu_split_rewrites_two_halves():
    g = _glu_graph()
    split_glu_mm_into_weight_slices(g)
    g.lint()
    mms = _mms(g)
    assert len(mms) == 2
    assert _weight_slices(g) == [(1, 0, INTER), (1, INTER, 2 * INTER)]
    assert all(m.args[1].args[0].op == "placeholder" for m in mms)
    assert all(tuple(m.meta["val"].shape) == (512, INTER) for m in mms)
    # The weight view keeps the input's strides (a column view, not a copy).
    assert all(tuple(m.args[1].meta["val"].stride()) == (2 * INTER, 1) for m in mms)
    assert _no_slice_of_mm(g)
    # silu reads the first half, mul's second operand is the second half.
    silu = next(n for n in g.nodes if n.target is aten.silu.default)
    mul = next(n for n in g.nodes if n.target is aten.mul.Tensor)
    assert silu.args[0].args[1].args[1:] == (1, 0, INTER)
    assert mul.args[1].args[1].args[1:] == (1, INTER, 2 * INTER)


def test_glu_split_end_sentinel_and_negative_dim():
    g = _glu_graph(slice_args=((-1, 0, INTER), (-1, INTER, 9223372036854775807)))
    split_glu_mm_into_weight_slices(g)
    g.lint()
    assert _weight_slices(g) == [(1, 0, INTER), (1, INTER, 2 * INTER)]
    assert _no_slice_of_mm(g)


def test_glu_split_3d_view():
    g = _glu_graph(x3d=True)
    split_glu_mm_into_weight_slices(g)
    g.lint()
    mms = _mms(g)
    assert len(mms) == 2
    assert _weight_slices(g) == [(1, 0, INTER), (1, INTER, 2 * INTER)]
    for m in mms:
        (u,) = m.users
        assert u.target is aten.view.default and list(u.args[1]) == [1, 512, INTER]
        assert tuple(u.meta["val"].shape) == (1, 512, INTER)
    # The old batch-restoring view of the fused output is gone.
    assert not any(
        n.target is aten.view.default and list(n.args[1]) == [1, 512, 2 * INTER]
        for n in g.nodes
        if n.op == "call_function"
    )
    assert _no_slice_of_mm(g)


def test_glu_split_chunk():
    g = fx.Graph()
    x = _ph(g, "x", _meta(512, HID))
    w = _ph(g, "w", _meta(HID, 2 * INTER))
    mm = _node(g, aten.mm.default, (x, w), _meta(512, 2 * INTER))
    sp = _node(g, aten.split_with_sizes.default, (mm, [INTER, INTER], -1), None)
    a = _node(g, operator.getitem, (sp, 0), _meta(512, INTER))
    b = _node(g, operator.getitem, (sp, 1), _meta(512, INTER))
    silu = _node(g, aten.silu.default, (a,), _meta(512, INTER))
    out = _node(g, aten.mul.Tensor, (silu, b), _meta(512, INTER))
    g.output((out,))
    split_glu_mm_into_weight_slices(g)
    g.lint()
    assert _weight_slices(g) == [(1, 0, INTER), (1, INTER, 2 * INTER)]
    assert "aten.split_with_sizes.default" not in _ops(g)
    assert "<built-in function getitem>" not in _ops(g)


def test_glu_split_skips_qkv():
    g = fx.Graph()
    x = _ph(g, "x", _meta(512, HID))
    w = _ph(g, "w", _meta(HID, 6144))
    mm = _node(g, aten.mm.default, (x, w), _meta(512, 6144))
    outs = []
    for s, e in ((0, 4096), (4096, 5120), (5120, 6144)):
        sl = _node(g, aten.slice.Tensor, (mm, 1, s, e), _meta(512, e - s))
        outs.append(_node(g, aten.mul.Tensor, (sl, 0.5), _meta(512, e - s)))
    g.output(tuple(outs))
    before = _ops(g)
    split_glu_mm_into_weight_slices(g)
    assert _ops(g) == before


def test_glu_split_skips_unaligned():
    g = fx.Graph()
    x = _ph(g, "x", _meta(512, HID))
    w = _ph(g, "w", _meta(HID, 96))
    mm = _node(g, aten.mm.default, (x, w), _meta(512, 96))
    a = _node(g, aten.slice.Tensor, (mm, 1, 0, 32), _meta(512, 32))
    b = _node(g, aten.slice.Tensor, (mm, 1, 32, 96), _meta(512, 64))
    g.output((a, b))
    before = _ops(g)
    split_glu_mm_into_weight_slices(g)
    assert _ops(g) == before


def test_glu_split_skips_computed_weight():
    def computed(g, w):
        return _node(g, aten.mul.Tensor, (w, 2), _meta(HID, 2 * INTER))

    g = _glu_graph(weight=computed)
    before = _ops(g)
    split_glu_mm_into_weight_slices(g)
    assert _ops(g) == before


def test_glu_split_skips_transposed_weight():
    # F.linear on an [N, K] weight lowers as mm(x, permute(w)): non-contiguous.
    g = fx.Graph()
    x = _ph(g, "x", _meta(512, HID))
    w0 = _ph(g, "w0", _meta(2 * INTER, HID))
    w = _node(
        g, aten.permute.default, (w0, [1, 0]), _meta(2 * INTER, HID).permute(1, 0)
    )
    mm = _node(g, aten.mm.default, (x, w), _meta(512, 2 * INTER))
    a = _node(g, aten.slice.Tensor, (mm, 1, 0, INTER), _meta(512, INTER))
    b = _node(g, aten.slice.Tensor, (mm, 1, INTER, 2 * INTER), _meta(512, INTER))
    g.output((_node(g, aten.mul.Tensor, (a, b), _meta(512, INTER)),))
    before = _ops(g)
    split_glu_mm_into_weight_slices(g)
    assert _ops(g) == before


def test_glu_split_skips_other_users():
    g = _glu_graph()
    mm = _mms(g)[0]
    out = next(n for n in g.nodes if n.op == "output")
    out.args = ((out.args[0][0], mm),)
    before = _ops(g)
    split_glu_mm_into_weight_slices(g)
    assert _ops(g) == before


def test_glu_split_lx_gate():
    with config.patch(split_glu_mm_lx_fraction=0.5):
        g = _glu_graph(rows=512)
        split_glu_mm_into_weight_slices(g)
        assert len(_mms(g)) == 2
        g = _glu_graph(rows=2048)
        split_glu_mm_into_weight_slices(g)
        assert len(_mms(g)) == 1
    with config.patch(split_glu_mm=False):
        g = _glu_graph(rows=512)
        split_glu_mm_into_weight_slices(g)
        assert len(_mms(g)) == 1


def test_glu_split_min_rows():
    with config.patch(split_glu_mm_min_rows=128):
        g = _glu_graph(rows=32)
        split_glu_mm_into_weight_slices(g)
        assert len(_mms(g)) == 1
        g = _glu_graph(rows=128)
        split_glu_mm_into_weight_slices(g)
        assert len(_mms(g)) == 2
    with config.patch(split_glu_mm_min_rows=0):
        g = _glu_graph(rows=8)
        split_glu_mm_into_weight_slices(g)
        assert len(_mms(g)) == 2


def test_glu_split_budget_value():
    budget = config.sencores * _lx_planning_size()
    print(f"aggregate LX planning budget: {budget} B")
    with config.patch(dxp_lx_frac_avail=0.2, sencores=32):
        budget = config.sencores * _lx_planning_size()
        assert budget == 32 * 1625344
        assert 512 * INTER * 2 <= 0.5 * budget < 1024 * INTER * 2


# --- device tests (need a Spyre card) -------------------------------------


def _glu(x, w):
    y = torch.matmul(x, w)
    d = y.shape[-1] // 2
    return F.silu(y[..., :d]) * y[..., d:]


def _gelu_glu(x, w):
    y = torch.matmul(x, w)
    d = y.shape[-1] // 2
    return F.gelu(y[..., :d], approximate="tanh") * y[..., d:]


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("act", [_glu, _gelu_glu], ids=["silu", "gelu_tanh"])
@pytest.mark.parametrize("rows", [128, 512, 1024, 2048])
def test_glu_split_numerics(rows, act):
    import torch._inductor.config as iconfig

    iconfig.force_disable_caches = True
    torch.compiler.reset()
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(rows, HID, generator=g) * 0.5).half()
    w = (torch.randn(HID, 2 * INTER, generator=g) / HID**0.5).half()
    ref = act(x.float(), w.float())
    out = torch.compile(act, dynamic=False)(x.to("spyre"), w.to("spyre")).cpu()
    torch.testing.assert_close(out.float(), ref, atol=0.02, rtol=0.02)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("x3d", [False, True], ids=["2d", "3d"])
def test_glu_split_graph_after_passes(x3d):
    from torch._dynamo.testing import InductorAndRecordGraphs, normalize_gm
    import torch._inductor.config as iconfig

    iconfig.force_disable_caches = True
    torch.compiler.reset()
    rows = 512
    x = torch.randn(rows, HID, dtype=torch.float16)
    if x3d:
        x = x.unsqueeze(0)
    w = torch.randn(HID, 2 * INTER, dtype=torch.float16) / HID**0.5
    backend = InductorAndRecordGraphs()
    torch.compile(_glu, backend=backend, dynamic=False)(x.to("spyre"), w.to("spyre"))
    gm = backend.inductor_graphs[0]
    text = normalize_gm(gm.print_readable(print_output=False))
    mm_like = (
        aten.mm.default,
        aten.bmm.default,
        torch.ops.spyre.batched_matmul.default,
    )
    mms = [n for n in gm.graph.nodes if n.op == "call_function" and n.target in mm_like]
    assert len(mms) == 2, text
    for n in gm.graph.nodes:
        if n.op == "call_function" and n.target is aten.slice.Tensor:
            assert n.args[0].target not in mm_like, text
