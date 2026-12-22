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

"""Regression tests: a buffer must not stay resident in the LX scratchpad
across an opaque extern kernel call.

Background. The LX scratchpad is a fixed per-core resource shared by *every*
compiled Spyre program, and a resident buffer is handed from one kernel launch
to the next by its LX offset alone -- it is not threaded through the generated
wrapper as a tensor. An extern kernel (``FallbackKernel``, e.g. a
``torch.library.custom_op``) is opaque: its body may launch other compiled
programs, and those programs allocate the same LX offsets. So a buffer left
resident across such a call is silently overwritten and its consumer reads the
other program's data.

The graph shape that triggers it is an ordinary transformer residual:

    r = f(x)                 # written before the op, read after it,
    t = x @ w                # and never passed *to* the op
    o = opaque_custom_op(t)
    out = r + o

``r`` is fused into the producing kernel and left in LX; the consumer reads it
back after the opaque call. This is the shape behind the ``spyre-inference``
whole-model-compile corruption (``SPYRE_FORCE_COMPILE_ATTN=1`` with
``-cc.mode STOCK_TORCH_COMPILE``): attention is an opaque custom op, and
compiling the paged-attention kernel makes its body launch a nested program.

``_extern_kernel_in_live_range`` is the guard; :func:`test_extern_kernel_in_live_range`
is the deterministic signal that it still rejects the spanning case, and
:func:`test_nested_launch_does_not_clobber_residual` asserts the behaviour on
device.
"""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

import torch_spyre  # noqa: F401
from torch._inductor.ir import ExternKernel
from torch._inductor.utils import fresh_cache
from torch_spyre._inductor.ir import SpyreEmptyFallback
from torch_spyre._inductor.scratchpad import allocator as allocator_module
from torch_spyre._inductor.scratchpad.allocator import (
    ScratchpadAllocator,
    _extern_kernel_in_live_range,
)
from torch_spyre._inductor.scratchpad.firstfit_bestfit_solver import (
    FirstFitLayoutSolver,
)


DEVICE = "spyre"
DTYPE = torch.float16
N = 128
INNER_N = 64


class _FakeGraph:
    """Minimal stand-in exposing only what the guard reads."""

    def __init__(self, operations):
        self.operations = operations


def test_extern_kernel_in_live_range():
    """The guard must fire for a buffer merely *live across* an extern kernel.

    Being read/written by the extern kernel (index in ``uses``) was already
    rejected; spanning one without touching it is the case that silently
    corrupted results.
    """
    extern = Mock(spec=ExternKernel)
    plain = Mock()

    spanning = _FakeGraph([plain, extern, plain])
    assert _extern_kernel_in_live_range(spanning, (0, 2)), (
        "a buffer live across an extern kernel must be rejected"
    )
    assert _extern_kernel_in_live_range(spanning, (1, 1)), "extern kernel user"

    # Live range entirely before the extern kernel: LX residency is fine.
    assert not _extern_kernel_in_live_range(spanning, (0, 0))
    assert not _extern_kernel_in_live_range(_FakeGraph([plain, plain, plain]), (0, 2))
    assert not _extern_kernel_in_live_range(spanning, None)

    # spyre.empty is represented as an ExternKernel in the IR, but its codegen
    # only allocates storage. It launches no program and cannot clobber LX.
    empty = Mock(spec=SpyreEmptyFallback)
    allocation_only = _FakeGraph([plain, empty, plain])
    assert not _extern_kernel_in_live_range(allocation_only, (0, 2))


class _StubProgram:
    """Only ``live_interval``, the one query the residency checks make."""

    def __init__(self, intervals):
        self._intervals = intervals

    def live_interval(self, name):
        return self._intervals.get(name)


def test_extern_check_uses_the_live_interval():
    """The extern check spans the program's interval, not the flat uses.

    ``x`` is accessed only at slot 0, so its flat range misses the extern kernel
    at slot 1; a loop that reads ``x`` again on the next trip widens its interval
    over that kernel, and the check must see it.
    """
    producer = SimpleNamespace(
        name="x",
        layout=SimpleNamespace(device_layout=object()),
    )
    extern = Mock(spec=ExternKernel)
    extern.name = "extern"
    extern.layout = None
    plain = SimpleNamespace(name="plain", layout=None)
    graph = SimpleNamespace(
        operations=[producer, extern, plain],
        get_output_names=lambda: [],
        graph_outputs=[],
    )
    allocator = ScratchpadAllocator(FirstFitLayoutSolver, 2**20)
    with (
        allocator_module.config.patch(enable_lx_context_switching=False),
        patch.object(allocator, "_op_output_good_for_lx_reuse", return_value=True),
        patch.object(allocator_module, "is_empty_tiled_layout", return_value=False),
        patch.object(allocator_module, "_is_loop_carry_storage", return_value=False),
        patch.object(allocator_module, "_is_tiled_advancing", return_value=False),
        patch.object(
            allocator_module, "_is_read_advancing_anywhere", return_value=False
        ),
        patch.object(allocator_module, "_get_buffer_user_deps", return_value={}),
        # The next rule after the extern ones stops a check that clears them.
        patch.object(allocator, "_is_index_or_indirectly_accessed", return_value=True),
    ):

        def reason(interval):
            return allocator._residency_reasons(
                graph,
                ["x"],
                division_is_fixed=False,
                uses_by_buffer={"x": [0]},
                served_reads={"x": 0},
                program=_StubProgram({"x": interval}),
            )["x"]

        assert reason((0, 2)) == "extern kernel user or live across extern kernel"
        # The flat range, (0, 0), does not reach the extern kernel.
        assert reason((0, 0)) == "index tensor or indirectly accessed"


@pytest.mark.parametrize("layers", [1, 4])
def test_nested_launch_does_not_clobber_residual(layers):
    """Launching an unrelated compiled program inside an opaque custom op must
    not change the outer compiled program's result.

    The nested program's result is discarded, so the two runs must agree
    bit-for-bit. Before the fix they did not: the nested program's data landed
    in the LX scratchpad slot holding the outer graph's residual.
    """
    launch = False

    inner = torch.compile(lambda t: t * 2.0 + 1.0, dynamic=False)
    inner_arg = torch.ones(INNER_N, INNER_N, dtype=DTYPE, device=DEVICE)
    inner(inner_arg)  # compile + warm before the outer program ever runs

    @torch.library.custom_op("test_lx_clobber::opaque", mutates_args=())
    def opaque(x: torch.Tensor) -> torch.Tensor:
        if launch:
            inner(inner_arg)  # discarded; only the nested launch is under test
        return x.clone()

    @opaque.register_fake
    def _(x):
        return torch.empty_like(x)

    def model(x, ws):
        h = x
        for w in ws:
            r = h * 1.5 + 0.25  # live across the opaque op, not an argument
            t = h @ w
            o = torch.ops.test_lx_clobber.opaque(t)
            h = r + o
        return h

    torch.manual_seed(0)
    x = torch.randn(N, N, dtype=DTYPE).to(DEVICE)
    ws = [(torch.randn(N, N, dtype=DTYPE) / (N**0.5)).to(DEVICE) for _ in range(layers)]

    compiled = torch.compile(model, dynamic=False)
    without = compiled(x, ws).to("cpu").float()
    launch = True
    with_launch = compiled(x, ws).to("cpu").float()
    launch = False

    torch.testing.assert_close(with_launch, without, atol=0, rtol=0)


def test_loop_invariant_extern_kernel_in_a_for_each_tile_body():
    """An extern kernel in a ``for_each_tile`` body that reads only a
    loop-invariant value, between a body value's write and its read (#6217).

    The extern kernel runs once, before the loop, so the body value is never
    live across it. Before #6704 it stayed in the body; LX context switching
    bracketed it there and the loop scheduler failed with ``KeyError``. The
    opaque op launches a nested compiled program, so a body value left
    resident in LX across it would be clobbered and the two runs would differ.
    """
    from torch_spyre._inductor import config
    from torch_spyre._inductor.wsr.for_each_tile import for_each_tile

    launch = False
    calls = 0

    inner = torch.compile(lambda t: t * 2.0 + 1.0, dynamic=False)
    inner_arg = torch.ones(INNER_N, INNER_N, dtype=DTYPE, device=DEVICE)
    inner(inner_arg)  # compile + warm before the outer program ever runs

    @torch.library.custom_op("test_lx_clobber::opaque_invariant", mutates_args=())
    def opaque(x: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        if launch:
            inner(inner_arg)  # discarded; only the nested launch is under test
        return x.clone()

    @opaque.register_fake
    def _(x):
        return torch.empty_like(x)

    tile = 32

    def model(x, w):
        def body(carry, ops):
            (xt,) = ops
            r = xt * 1.5 + 0.25  # written before the opaque op, read after it
            o = torch.ops.test_lx_clobber.opaque_invariant(w)  # reads only w
            return carry, r + o[:tile]

        _, out = for_each_tile(body, (x,), dims=(0,), tile_size=tile, out_dim=0)
        return out

    torch.manual_seed(0)
    x = torch.randn(N, N, dtype=DTYPE).to(DEVICE)
    w = torch.randn(N, N, dtype=DTYPE).to(DEVICE)

    with config.patch(lx_planning=True):
        compiled = torch.compile(model, backend="inductor", fullgraph=True)
        compiled(x, w)  # compile; tracing uses the fake, not the op's body
        calls = 0
        without = compiled(x, w).to("cpu").float()
        # Once, before the loop, not once per tile (N // tile trips).
        assert calls == 1, f"opaque op ran {calls} times in one run"
        launch = True
        with_launch = compiled(x, w).to("cpu").float()
        launch = False

    torch.testing.assert_close(with_launch, without, atol=0, rtol=0)
    xc, wc = x.to("cpu").float(), w.to("cpu").float()
    expected = xc * 1.5 + 0.25 + wc[:tile].repeat(N // tile, 1)
    # Three fp16 roundings (mul, add, add) of values below 16 in magnitude, each
    # at most half an fp16 ulp there (2**-8): at most about 0.012 in total.
    torch.testing.assert_close(without, expected, atol=1.6e-2, rtol=0)


@pytest.mark.parametrize("view_marked_safe", [True, False])
def test_buffer_stays_in_lx_across_a_dtype_view(view_marked_safe):
    """A view between dtypes of different widths is ATen's metadata view, an extern
    kernel that launches nothing, so a buffer live across it keeps its LX residency.

    The shape is a sampling score: a scaled float32 row is live across the
    ``stateless_uniform`` cipher, whose views between int16 and int32 each end a
    bundle, then added to the uniform. Unmarked, the view is bracketed like any
    opaque kernel, which this checks happens, so the marked case shows the mark
    and not the shape removes the dumps. Both give the same values.
    """
    from torch_spyre._inductor import config
    from torch_spyre._inductor.scratchpad import lx_context_switching
    from torch_spyre.ops import stateless_rng_keys, stateless_uniform

    rows, cols = 64, 49152
    x = torch.randn(rows, cols)
    t = torch.linspace(0.5, 1.5, rows).unsqueeze(1)
    keys = stateless_rng_keys(list(range(rows)), [7] * rows).to(DEVICE)

    def fn(x, t, k):
        return x / t + stateless_uniform(k, x.shape[-1])

    torch._dynamo.reset()
    u = torch.compile(lambda k: stateless_uniform(k, cols), dynamic=False)(keys).cpu()
    view = torch.ops.aten.view.dtype
    # The mark is not in the cache key, so a cache hit would skip the LX pass. A
    # fresh cache, not force_disable_caches: CI's environment overrides that.
    with (
        fresh_cache(),
        config.patch(lx_planning=True),
        patch.object(view, "_spyre_lx_safe", view_marked_safe),
        patch.object(
            lx_context_switching,
            "_dump_buffers",
            wraps=lx_context_switching._dump_buffers,
        ) as dump,
    ):
        torch._dynamo.reset()
        got = torch.compile(fn, dynamic=False)(x.to(DEVICE), t.to(DEVICE), keys).cpu()

    assert dump.called != view_marked_safe
    torch.testing.assert_close(got, x / t + u, atol=1e-5, rtol=1e-5)
