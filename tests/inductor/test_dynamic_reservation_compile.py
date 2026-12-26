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

"""A compiled function over a ``tensor.to("spyre", dynamic=...)`` tensor.

What the reservation guarantees: resizing within [min, max] keeps the
SpyreTensorLayout, so one compiled graph serves every size in the range.

What the compiler does with the declared dimension: a ``for_each_tile`` loop
over it is built at the declared maximum and runs for the size the launch reads,
so one kernel is right at every size. ``tests/inductor/test_symbolic_loop_e2e.py``
is the full statement of that, and the positive tests here repeat it with this
file's odd granularity.

What it refuses: a plain op whose own iteration space depends on the declared
dimension, outside any ``for_each_tile`` loop. Such a kernel has no loop to
carry the size, so it would be built for one size and silently wrong at every
other (#5937, how this file read before). It is refused at compile with a
message that names ``for_each_tile``. Tiling such an op automatically is later
work. A ``mark_dynamic(max=...)`` size with no declaration is refused the same
way: it has a finite maximum but nothing reserved and no loop to carry it.
"""

import os

import pytest
import torch
import torch.nn.functional as F
from torch._dynamo.exc import BackendCompilerFailed
from torch._dynamo.utils import counters
from torch._inductor.exc import InductorError
from torch._inductor.utils import fresh_cache, run_and_get_code

from utils_inductor import expects_raise

import torch_spyre  # noqa: F401
import torch_spyre._inductor.config as spyre_config
from torch_spyre._C import (
    get_device_dtype,
    get_reserved_dims,
    get_spyre_tensor_layout,
    SpyreTensorLayout,
)
from torch_spyre._inductor.wsr import for_each_tile
from torch_spyre.execution.kernel_cache import get_cache_root_dir

DEVICE = torch.device("spyre")
COLS = 1024
SPEC = {"min": 140, "max": 630, "granularity": 70}
TILE = SPEC["granularity"]
# The compile size first (the minimum), then the maximum, then sizes between.
SIZES = [140, 630, 280, 560, 210]

# fp16 results of ops on values in [0, 1), against an fp32 reference: one ulp
# is about 1e-3 near 1 and sum(dim=0) over 140 rows measured a relative error
# of 3e-3.
ATOL = 1e-2
RTOL = 2e-2


def _sum_dim0(a):
    return a.sum(dim=0)


PLAIN_CASES = {
    "gelu": F.gelu,
    "sum_dim0": _sum_dim0,
}


def tiled_gelu(a):
    """The same gelu, as one tile of TILE rows per trip of a for_each_tile loop."""
    rows = a.shape[0]
    torch._check(rows >= SPEC["min"])
    torch._check(rows <= SPEC["max"])
    torch._check(rows % TILE == 0)

    def body(_carry, tiles):
        (tile,) = tiles
        return None, F.gelu(tile)

    _carry, out = for_each_tile(body, (a,), dims=(0,), tile_size=TILE, out_dim=0)
    return out


def _kernel_cache_entries():
    root = get_cache_root_dir()
    return sum(os.path.isdir(os.path.join(root, d)) for d in os.listdir(root))


@pytest.fixture(autouse=True)
def _fresh_compile_state():
    torch._dynamo.reset()
    counters.clear()
    with fresh_cache(), spyre_config.patch({"spyre_kernel_cache": True}):
        yield


@pytest.mark.parametrize("case", sorted(PLAIN_CASES))
@expects_raise
def test_a_plain_op_over_the_declared_dim_is_refused(case):
    fn = PLAIN_CASES[case]
    x = torch.rand(SPEC["max"], COLS, dtype=torch.float16)
    y = x.to(DEVICE, dynamic={0: SPEC})
    y.resize_((SPEC["min"], COLS))

    with pytest.raises(InductorError, match="outside any for_each_tile loop"):
        torch.compile(fn)(y)


def _write_mid_stick(x, y):
    # A write that starts mid-stick: Inductor relayouts the mutated input x and
    # emits set_spyre_tensor_layout(x, alt_stl) after the copy-back
    # (emit_layout_restores), as in test_slice_stick_mutation_layout_update.
    z = x[..., 32:96].copy_(y)
    return y + z


# The x and y shapes. The mid-stick write relayouts x in both: in 2D the stick
# moves onto dim 0, in 3D onto dim 1.
MUTATED_INPUT_SHAPES = {
    "2d": ((560, 256), (560, 64)),
    "3d": ((140, 192, 256), (140, 192, 64)),
}

# How the declared tensor reaches the graph. Each keeps the reservation map but
# not Dynamo's mark_dynamic, so the compile is static and no declared-dim
# refusal applies: only the relayout refusal can stop it. "row_view" drops one
# granule of rows, so the view no longer matches the allocation and
# get_reserved_dims() reports None for it.
RESERVED_ALIASES = {
    "detach": lambda x: x.detach(),
    "row_view": lambda x: x[: x.size(0) - 70],
}


@pytest.mark.parametrize("alias", sorted(RESERVED_ALIASES))
@pytest.mark.parametrize("shape", sorted(MUTATED_INPUT_SHAPES))
@expects_raise
def test_a_relayout_of_a_reserved_input_is_refused_at_compile(shape, alias):
    """A graph that would relayout an input carrying a reservation is refused
    at compile.

    On a plain input the same graph emits set_spyre_tensor_layout. The wrapper
    runs that call after the kernel has written the input in the new layout, so
    the runtime check in set_spyre_tensor_layout (#6684) would raise too late,
    over bytes already in the new layout. This pins that propagate_layouts
    refuses first, so the input's data, layout and reservation are untouched.
    The runtime check stays a backstop, tested directly in
    test_set_layout_on_declared_tensor_is_refused.
    """
    x_shape, y_shape = MUTATED_INPUT_SHAPES[shape]
    spec = {"min": 70, "max": 630, "granularity": 70}

    plain_x = torch.rand(x_shape, dtype=torch.float16).to(DEVICE)
    plain_y = torch.rand(y_shape, dtype=torch.float16).to(DEVICE)
    compiled = torch.compile(_write_mid_stick, fullgraph=True)
    _, codes = run_and_get_code(compiled, plain_x, plain_y)
    assert any("set_spyre_tensor_layout(" in code for code in codes)

    torch._dynamo.reset()
    x = torch.rand(x_shape, dtype=torch.float16).to(DEVICE, dynamic={0: spec})
    x_in = RESERVED_ALIASES[alias](x)
    y = torch.rand((x_in.size(0), *y_shape[1:]), dtype=torch.float16).to(DEVICE)
    before = x.cpu()
    layout = str(get_spyre_tensor_layout(x))
    with pytest.raises(InductorError, match="carries a reservation"):
        torch.compile(_write_mid_stick, fullgraph=True)(x_in, y)
    assert str(get_spyre_tensor_layout(x)) == layout
    assert str(get_spyre_tensor_layout(x_in)) == layout
    assert get_reserved_dims(x) == {0: spec}
    torch.testing.assert_close(x.cpu(), before, rtol=0, atol=0)


@expects_raise
def test_an_fp32_matmul_over_the_declared_dim_is_refused():
    # TODO: an fp32 matmul over a declared M should become a for_each_tile loop
    # over M at the declared granularity; then this becomes a positive test.
    x = torch.rand(SPEC["max"], 128, dtype=torch.float32)
    w = torch.rand(128, 96, dtype=torch.float32)
    y = x.to(DEVICE, dynamic={0: SPEC})
    y.resize_((SPEC["min"], 128))

    # The decomposition refuses it while tracing, before Inductor lowers it.
    with pytest.raises(BackendCompilerFailed, match="fp32 matmul .*: a dynamic dim"):
        torch.compile(torch.mm)(y, w.to(DEVICE))


@pytest.mark.parametrize("case", sorted(PLAIN_CASES))
@expects_raise
def test_a_plain_op_over_a_mark_dynamic_max_dim_is_refused(case):
    # mark_dynamic(max=...) gives the size a finite maximum but reserves nothing
    # and declares nothing, so no for_each_tile loop can carry it. It is refused
    # at compile rather than emitted as an SDSC dimension symbol.
    fn = PLAIN_CASES[case]
    y = torch.rand(SPEC["min"], COLS, dtype=torch.float16).to(DEVICE)
    # min must divide max, or work division refuses the bounds before this check.
    torch._dynamo.mark_dynamic(y, 0, min=TILE, max=SPEC["max"])

    with pytest.raises(InductorError, match="but no declaration"):
        torch.compile(fn)(y)


def _matmul(a, b):
    return a @ b


# Activation shape, weight shape, and the activation dim that varies (M).
MATMUL_CASES = {
    "mm": ((SPEC["min"], 128), (128, 128), 0),
    "bmm": ((2, SPEC["min"], 128), (2, 128, 128), 1),
}


@pytest.mark.parametrize("case", sorted(MATMUL_CASES))
@expects_raise
def test_a_matmul_over_a_mark_dynamic_max_dim_is_refused(case):
    # The same refusal for a matmul, whose iteration space work division plans.
    a_shape, w_shape, dim = MATMUL_CASES[case]
    a = torch.rand(a_shape, dtype=torch.float16).to(DEVICE)
    w = torch.rand(w_shape, dtype=torch.float16).to(DEVICE)
    torch._dynamo.mark_dynamic(a, dim, min=TILE, max=SPEC["max"])

    with pytest.raises(InductorError, match="but no declaration"):
        torch.compile(_matmul)(a, w)


def _gelu_with_checked_max(a):
    torch._check(a.shape[0] <= SPEC["max"])
    return F.gelu(a)


@expects_raise
def test_a_plain_op_over_a_torch_check_max_dim_is_refused():
    # The maximum comes only from torch._check, not from mark_dynamic(max=...).
    y = torch.rand(SPEC["min"], COLS, dtype=torch.float16).to(DEVICE)
    torch._dynamo.mark_dynamic(y, 0)

    with pytest.raises(InductorError, match="but no declaration"):
        torch.compile(_gelu_with_checked_max)(y)


def test_a_loop_over_the_declared_dim_is_right_at_every_size():
    """One compiled fn over one reserved tensor resized through SIZES.

    The host tensor holds max rows, so after any in-place resize the first n
    device rows are x[:n], which is what the reference is computed from.
    """
    x = torch.rand(SPEC["max"], COLS, dtype=torch.float16)
    y = x.to(DEVICE, dynamic={0: SPEC})
    layout = str(get_spyre_tensor_layout(y))
    compiled = torch.compile(tiled_gelu, fullgraph=True)

    for n in SIZES:
        if y.size(0) != n:
            y.resize_((n, COLS))
        out = compiled(y).cpu().float()
        assert str(get_spyre_tensor_layout(y)) == layout, f"layout changed at {n} rows"
        torch.testing.assert_close(
            out, F.gelu(x[:n].float()), atol=ATOL, rtol=RTOL, msg=f"at {n} rows"
        )

    assert counters["stats"]["unique_graphs"] == 1
    assert _kernel_cache_entries() == 1


# A paged-attention chunk index: logical [C, E, 1] int32 as device [C, 1, E, 32],
# one page id per 128-byte stick, the reserved chunk count C whole at device dim 0.
# The consumer walks it one chunk per trip and gathers pages with the [E, 1] tile.
C_MAX, C_MIN, E = 16, 8, 32
PAGES, BLOCK, HEAD = 64, 64, 64
CHUNK_SPEC = {"min": C_MIN, "max": C_MAX, "granularity": 1}
CHUNK_SIZES = [C_MAX, C_MIN, 11, 13, C_MAX]


def _chunk_major_layout(num_chunks):
    return SpyreTensorLayout(
        [num_chunks, 1, E, 32],
        [E, 0, 1, 0],
        get_device_dtype(torch.int32),
        {(0,): num_chunks, (2,): E, (1, 3): 1},
    )


def gather_pages_and_sum(chunk_page_ids, pages):
    """One chunk of page ids per trip, the pages gathered and summed into the carry."""
    n = chunk_page_ids.shape[0]
    torch._check(n >= C_MIN)
    torch._check(n <= C_MAX)

    def body(carry, tiles):
        page_ids, pool = tiles
        page_ids = page_ids[0]  # [E, 1], the gather splits on it
        gathered = pool[page_ids].reshape(E, 1, BLOCK, HEAD)
        return carry + gathered.sum(dim=0, keepdim=True), None

    init = torch.zeros((1, 1, BLOCK, HEAD), dtype=pages.dtype, device=pages.device)
    carry, _ = for_each_tile(
        body, (chunk_page_ids, pages), dims=(0, None), tile_size=1, init=init
    )
    return carry


def test_a_declared_chunk_index_in_an_explicit_layout_gathers_right_at_every_size():
    """The consumer's shape of #6027: a chunk-major page index declared on its chunk axis.

    The layout is given at the maximum and carries the reserved dim at device dim 0.
    One compiled gather loop serves every chunk count, values against a CPU gather.
    fp16 accumulation of up to 16 * 32 pages of values in [0, 1) against an fp32
    reference: the sums reach the hundreds, so a relative check at 5e-2.
    """
    gen = torch.Generator().manual_seed(0)
    ids = torch.randint(0, PAGES, (C_MAX, E, 1), generator=gen, dtype=torch.int32)
    pages = torch.rand(PAGES, 1, BLOCK, HEAD, dtype=torch.float16)
    pages_dev = pages.to(DEVICE)
    ids_dev = ids.to(
        DEVICE, device_layout=_chunk_major_layout(C_MAX), dynamic={0: CHUNK_SPEC}
    )
    layout = str(get_spyre_tensor_layout(ids_dev))
    compiled = torch.compile(gather_pages_and_sum, fullgraph=True)

    for n in CHUNK_SIZES:
        if ids_dev.size(0) != n:
            ids_dev.resize_((n, E, 1))
        out = compiled(ids_dev, pages_dev).cpu().float()
        expected = torch.zeros((1, 1, BLOCK, HEAD), dtype=torch.float32)
        for c in range(n):
            picked = pages[ids[c, :, 0].long()].float().reshape(E, 1, BLOCK, HEAD)
            expected += picked.sum(dim=0, keepdim=True)
        assert str(get_spyre_tensor_layout(ids_dev)) == layout, f"layout changed at {n}"
        torch.testing.assert_close(
            out, expected, rtol=5e-2, atol=5e-1, msg=f"at {n} chunks"
        )

    assert counters["stats"]["unique_graphs"] == 1


def test_the_reserved_tail_is_never_read():
    # NaN above the logical rows, transferred at max then shrunk, so the
    # reserved space really holds NaN. A loop that ran past the logical size
    # would surface it.
    rows = SPEC["min"]
    x = torch.rand(SPEC["max"], COLS, dtype=torch.float16)
    x[rows:] = float("nan")
    y = x.to(DEVICE, dynamic={0: SPEC})
    y.resize_((rows, COLS))

    out = torch.compile(tiled_gelu, fullgraph=True)(y).cpu().float()

    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, F.gelu(x[:rows].float()), atol=ATOL, rtol=RTOL)


def test_a_loop_over_a_dim_declared_with_an_explicit_layout_is_right_at_every_size():
    """The declaration given together with device_layout= (#6027).

    The layout is the one the transfer would derive at the maximum, given
    explicitly, so this covers the plumbing: the compiler reads the layout and
    the contract off the tensor and builds the loop at the declared maximum,
    one graph and one kernel across SIZES, with the layout pinned throughout.
    """
    x = torch.rand(SPEC["max"], COLS, dtype=torch.float16)
    explicit = SpyreTensorLayout((SPEC["max"], COLS), torch.float16)
    y = x.to(DEVICE, dynamic={0: SPEC}, device_layout=explicit)
    layout = str(get_spyre_tensor_layout(y))
    assert layout == str(explicit)
    compiled = torch.compile(tiled_gelu, fullgraph=True)

    for n in SIZES:
        if y.size(0) != n:
            y.resize_((n, COLS))
        out = compiled(y).cpu().float()
        assert str(get_spyre_tensor_layout(y)) == layout, f"layout changed at {n} rows"
        torch.testing.assert_close(
            out, F.gelu(x[:n].float()), atol=ATOL, rtol=RTOL, msg=f"at {n} rows"
        )

    assert counters["stats"]["unique_graphs"] == 1
    assert _kernel_cache_entries() == 1


# #6745: torch.cat over declared tensors, then a for_each_tile loop over the
# result. The cat writes the second input starting at the first input's declared
# size, and a start position that depends on a declared size is refused (#6651).
# Two forms that keep each declared size inside a loop work.
CAT_DTYPE = torch.bfloat16
CAT_TILE = 38
CAT_MIN, CAT_MAX = 76, 608
CAT_FEATURES, CAT_OUT = 64, 48
CAT_SPEC = {"min": CAT_MIN, "max": CAT_MAX, "granularity": CAT_TILE}
CAT_COMBINED_SPEC = {
    "min": 2 * CAT_MIN,
    "max": 2 * CAT_MAX,
    "granularity": CAT_TILE,
}
# Rows of the first input; the second takes them in reverse order.
CAT_ROWS = (342, 608, 76, 152, 532, 266, 418)
# The issue's 7 pairs, plus the joined tensor's declared edges: 76 + 76 = 152
# rows (4 trips) and 608 + 608 = 1216 rows (32 trips).
CAT_EDGE_PAIRS = tuple(zip(CAT_ROWS, reversed(CAT_ROWS))) + (
    (CAT_MIN, CAT_MIN),
    (CAT_MAX, CAT_MAX),
)
# bf16 results against an fp32 reference: the measured max error is 0.016.
CAT_ATOL = CAT_RTOL = 1e-2


def tiled_matmul(x, w, lo, hi):
    """x @ w, one tile of CAT_TILE rows per trip of a for_each_tile loop."""
    torch._check(x.shape[0] >= lo)
    torch._check(x.shape[0] <= hi)
    torch._check(x.shape[0] % CAT_TILE == 0)

    def body(_carry, tiles):
        (tile,) = tiles
        return None, torch.matmul(tile, w)

    _carry, out = for_each_tile(body, (x,), dims=(0,), tile_size=CAT_TILE, out_dim=0)
    return out


def cat_then_loop(a1, a2, w):
    return tiled_matmul(torch.cat((a1, a2), dim=0), w, 2 * CAT_MIN, 2 * CAT_MAX)


def loop_over_combined(x, w):
    return tiled_matmul(x, w, 2 * CAT_MIN, 2 * CAT_MAX)


def one_loop_per_input(a1, a2, w):
    return (
        tiled_matmul(a1, w, CAT_MIN, CAT_MAX),
        tiled_matmul(a2, w, CAT_MIN, CAT_MAX),
    )


# Experiments C (both inputs declared) and D (only the first declared) of #6745.
# TODO(#6949): a start offset set by a declared size is refused today; when
# support lands, turn this into a positive test.
CAT_REFUSED_CASES = ("both_declared", "one_declared")


@pytest.mark.parametrize("case", CAT_REFUSED_CASES)
@expects_raise
def test_a_cat_over_declared_tensors_outside_a_loop_is_refused(case):
    a1 = torch.randn(CAT_MAX, CAT_FEATURES, dtype=CAT_DTYPE).to(
        DEVICE, dynamic={0: CAT_SPEC}
    )
    a2 = torch.randn(CAT_MAX, CAT_FEATURES, dtype=CAT_DTYPE)
    a2 = (
        a2.to(DEVICE, dynamic={0: CAT_SPEC})
        if case == "both_declared"
        else a2.to(DEVICE)
    )
    w = (torch.randn(CAT_FEATURES, CAT_OUT, dtype=CAT_DTYPE) * 0.125).to(DEVICE)
    compiled = torch.compile(cat_then_loop, fullgraph=True)

    # The second input's copy starts at 64 * (first input's declared rows).
    with pytest.raises(
        InductorError,
        match=r"start position computed from a declared size .* starts at 64\*s\d+",
    ):
        compiled(a1, a2, w)


def test_a_cat_on_the_host_with_the_combined_tensor_declared():
    """The first form that works: join on the host, declare the joined tensor.

    One loop over the combined rows, right at every size pair, one compile.
    """
    a1_cpu = torch.randn(CAT_MAX, CAT_FEATURES, dtype=CAT_DTYPE)
    a2_cpu = torch.randn(CAT_MAX, CAT_FEATURES, dtype=CAT_DTYPE)
    w_cpu = torch.randn(CAT_FEATURES, CAT_OUT, dtype=CAT_DTYPE) * 0.125
    w = w_cpu.to(DEVICE)
    compiled = torch.compile(loop_over_combined, fullgraph=True)

    kernels_after_first_call = None
    for r1, r2 in CAT_EDGE_PAIRS:
        host = torch.cat((a1_cpu[:r1], a2_cpu[:r2]), dim=0)
        x = host.to(DEVICE, dynamic={0: CAT_COMBINED_SPEC})
        out = compiled(x, w).cpu().float()
        if kernels_after_first_call is None:
            kernels_after_first_call = _kernel_cache_entries()
        torch.testing.assert_close(
            out,
            torch.matmul(host.float(), w_cpu.float()),
            atol=CAT_ATOL,
            rtol=CAT_RTOL,
            msg=f"rows ({r1}, {r2})",
        )

    entries = torch._dynamo.eval_frame._debug_get_cache_entry_list(
        loop_over_combined.__code__
    )
    assert len(entries) == 1
    # No kernel is compiled again for a new size.
    assert _kernel_cache_entries() == kernels_after_first_call


def test_one_loop_per_declared_input_with_the_outputs_joined_after():
    """The second form that works: a loop per declared input, no cat on the card.

    Each input is moved once at the maximum and resized in place through the
    size pairs, as the issue's reproducer does. The outputs are joined after
    .cpu(). Right at every size pair, one compile.
    """
    a1_cpu = torch.randn(CAT_MAX, CAT_FEATURES, dtype=CAT_DTYPE)
    a2_cpu = torch.randn(CAT_MAX, CAT_FEATURES, dtype=CAT_DTYPE)
    w_cpu = torch.randn(CAT_FEATURES, CAT_OUT, dtype=CAT_DTYPE) * 0.125
    a1 = a1_cpu.to(DEVICE, dynamic={0: CAT_SPEC})
    a2 = a2_cpu.to(DEVICE, dynamic={0: CAT_SPEC})
    w = w_cpu.to(DEVICE)
    compiled = torch.compile(one_loop_per_input, fullgraph=True)

    kernels_after_first_call = None
    for index, r1 in enumerate(CAT_ROWS):
        r2 = CAT_ROWS[-1 - index]
        a1.resize_((r1, CAT_FEATURES))
        a2.resize_((r2, CAT_FEATURES))
        out1, out2 = compiled(a1, a2, w)
        if kernels_after_first_call is None:
            kernels_after_first_call = _kernel_cache_entries()
        out = torch.cat((out1.cpu(), out2.cpu())).float()
        host = torch.cat((a1_cpu[:r1], a2_cpu[:r2]), dim=0)
        torch.testing.assert_close(
            out,
            torch.matmul(host.float(), w_cpu.float()),
            atol=CAT_ATOL,
            rtol=CAT_RTOL,
            msg=f"rows ({r1}, {r2})",
        )

    entries = torch._dynamo.eval_frame._debug_get_cache_entry_list(
        one_loop_per_input.__code__
    )
    assert len(entries) == 1
    # No kernel is compiled again for a new size.
    assert _kernel_cache_entries() == kernels_after_first_call
