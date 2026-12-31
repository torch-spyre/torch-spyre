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

"""Views between dtype widths inside a compiled graph.

A view between widths (int32 and int16, float32 and float16) changes no byte,
so it runs in the device graph as an alias of a whole contiguous buffer: its
input, or a copy of a view. Results match the CPU bit for bit (int16 adds as
``v + v`` there).
"""

import pytest
import torch
from torch._inductor.exc import InductorError
from torch._inductor.utils import run_and_get_code

from utils_inductor import expects_raise

DEVICE = "spyre"
I16, I32 = torch.int16, torch.int32
F16, F32 = torch.float16, torch.float32
SHAPE = (8, 256)
EAGER_VIEW = "_run_compiled_fallback(torch.ops.aten.view.dtype"


def _int32(seed):
    return (torch.arange(SHAPE[0] * SHAPE[1], dtype=I32).reshape(SHAPE) + seed) % 1000


def _add16(v, on_device):
    return torch.ops.spyre.addi16(v, v) if on_device else v + v


def _run(make, x, **compile_kwargs):
    """Compile ``make(True)`` on the device; return its result and eager views."""
    out, _, eager_views = _run_mutating(make, x, **compile_kwargs)
    return out, eager_views


def _run_mutating(make, x, **compile_kwargs):
    """Like ``_run``, also returning the device input after the call."""
    torch._dynamo.reset()
    fn = torch.compile(make(True), dynamic=False, **compile_kwargs)
    x = x.to(DEVICE)
    out, codes = run_and_get_code(fn, x)
    return out.cpu(), x.cpu(), sum(code.count(EAGER_VIEW) for code in codes)


def _float16():
    # Integers, which DLFloat16 holds exactly.
    return ((torch.arange(SHAPE[0] * SHAPE[1]) % 257) - 128).reshape(SHAPE).to(F16)


CASES = {
    "computed_base": lambda d: lambda y: (_add16((y + 1).view(I16), d).view(I32) + 1),
    "input_base": lambda d: lambda y: _add16(y.view(I16), d).view(I32) + 1,
    "base_read_after": lambda d: lambda y: (
        _add16((y + 1).view(I16), d).view(I32) + (y + 1)
    ),
}


class TestViewsBetweenWidths:
    @pytest.mark.parametrize("case", CASES)
    def test_alias_in_graph(self, case):
        x = _int32(3)
        got, eager_views = _run(CASES[case], x)
        assert torch.equal(got, CASES[case](False)(x))
        assert eager_views == 0

    @pytest.mark.parametrize(
        "make",
        [
            lambda d: lambda y: _add16(y[:, :128].view(I16), d).view(I32) + 1,
            lambda d: lambda y: _add16(y[2:6].view(I16), d).view(I32) + 1,
            lambda d: lambda y: _add16(y.reshape(16, 128).view(I16), d).view(I32) + 1,
            lambda d: lambda y: _add16(y.unsqueeze(0).view(I16), d).view(I32) + 1,
        ],
        ids=["col_slice", "row_slice", "reshape", "unsqueeze"],
    )
    def test_view_of_a_view_is_copied_first(self, make):
        # Not a whole buffer, so the view aliases a copy of it.
        x = _int32(5)
        got, eager_views = _run(make, x)
        assert torch.equal(got, make(False)(x))
        assert eager_views == 0

    @pytest.mark.parametrize(
        "make",
        [
            lambda d: lambda y: (_add16(y.view(I16), d).view(I32) + 1, y.add_(1))[0],
            lambda d: lambda y: (y.mul_(2), _add16(y.view(I16), d).view(I32) + 1)[1],
        ],
        ids=["read_then_write", "write_then_read"],
    )
    def test_view_of_an_input_written_in_place(self, make):
        # The alias reads nothing itself, so its readers must still be ordered
        # against the in-place write to the storage it shares.
        x = _int32(7)
        got, x_after, eager_views = _run_mutating(make, x)
        x_ref = x.clone()
        assert torch.equal(got, make(False)(x_ref))
        assert torch.equal(x_after, x_ref)
        assert eager_views == 0

    @pytest.mark.parametrize(
        "make, x",
        [
            (lambda d: lambda x: (x * 2).view(F32).view(F16) * 2, _float16),
            (
                lambda d: lambda x: (-x).view(F16).view(F32).abs(),
                lambda: _int32(1).to(F32),
            ),
        ],
        ids=["float16_to_float32_and_back", "float32_to_float16_and_back"],
    )
    def test_float_views_keep_the_bits(self, make, x):
        x = x()
        got, eager_views = _run(make, x)
        assert torch.equal(got, make(False)(x))
        assert eager_views == 0

    # TODO: alias inside a loop body; then compare it against the CPU instead.
    @expects_raise
    def test_view_in_a_for_each_tile_body_raises(self):
        from torch_spyre._inductor.wsr import for_each_tile

        def make(d):
            def fn(y):
                def body(_, tiles):
                    (t,) = tiles
                    return None, _add16(t.view(I16), d).view(I32) + 1

                return for_each_tile(body, (y,), dims=(0,), tile_size=2, out_dim=0)[1]

            return fn

        with pytest.raises(InductorError, match="in counted loop"):
            _run(make, _int32(2), fullgraph=True)

    # TODO: restickify the base so a view of a slice that starts mid-stick
    # can be aliased; then compare it against the CPU instead.
    @expects_raise
    def test_view_of_a_mid_stick_slice_raises(self):
        # The copy of the slice keeps its stick along rows, which no layout at
        # the new width can name. (With 8 rows the copy itself is refused.)
        def make(d):
            return lambda y: _add16(y[:, 8:136].view(I16), d).view(I32) + 1

        y = torch.arange(64 * 256, dtype=I32).reshape(64, 256) % 1000
        with pytest.raises(InductorError, match="has no counterpart at the new width"):
            _run(make, y)

    def test_sampling_draw_has_no_eager_view(self):
        # The draw views its keys, counters and words between widths;
        # test_rng.py checks its values against the host model.
        from torch_spyre.ops import stateless_rng_keys, stateless_uniform

        keys = stateless_rng_keys(list(range(8)), [7] * 8).to(DEVICE)
        torch._dynamo.reset()
        fn = torch.compile(lambda k: stateless_uniform(k, 256), dynamic=False)
        _, codes = run_and_get_code(fn, keys)
        assert sum(code.count(EAGER_VIEW) for code in codes) == 0
