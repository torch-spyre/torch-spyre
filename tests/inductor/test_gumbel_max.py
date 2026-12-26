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

"""Gumbel-max sampling on Spyre (torch_spyre.ops.gumbel_max).

The draw is checked against the same scores computed on the host from the
device's uniforms, and the row loop against the draw without it.
"""

import pytest
import torch

from torch_spyre.ops import _gumbel_max as gm
from torch_spyre.ops import gumbel_max, stateless_rng_keys, stateless_uniform

DEVICE = "spyre"


def _compile(fn):
    torch._dynamo.reset()
    return torch.compile(fn, dynamic=False, fullgraph=True)


def _inputs(rows, cols, seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(rows, cols, generator=g).to(torch.float16)
    temperature = torch.linspace(0.5, 1.5, rows).unsqueeze(1)
    keys = stateless_rng_keys(seeds=list(range(rows)), offsets=[seed] * rows)
    return logits, temperature, keys


def _draw(logits, temperature, keys, pad_mask=None, nan_first=True):
    def fn(logits, temperature, keys, pad_mask):
        return gumbel_max(logits, keys, temperature, pad_mask, nan_first=nan_first)

    pad = None if pad_mask is None else pad_mask.to(DEVICE)
    ids = _compile(fn)(logits.to(DEVICE), temperature.to(DEVICE), keys.to(DEVICE), pad)
    return ids.cpu()


def _host_scores(logits, temperature, keys, pad_mask=None):
    cols = logits.shape[-1]
    u = _compile(lambda k: stateless_uniform(k, cols))(keys.to(DEVICE)).cpu()
    scores = logits.float()
    if pad_mask is not None:
        scores = scores.masked_fill(pad_mask, float("-inf"))
    return scores / temperature - torch.log(-torch.log1p(-u))


def _assert_draws_a_maximum(ids, scores):
    # Device log and log1p round differently from the host's, so the device may
    # pick another column only when its host score ties the maximum.
    assert ids.dtype == torch.int64 and ids.shape == (scores.shape[0],)
    picked = scores.gather(1, ids.unsqueeze(1)).squeeze(1)
    best = scores.max(dim=1).values
    assert bool((picked >= best - 1e-3 * best.abs().clamp(min=1)).all())


class TestGumbelMax:
    @pytest.mark.parametrize("nan_first", [True, False])
    def test_draws_the_maximum_score(self, nan_first):
        logits, temperature, keys = _inputs(8, 4096)
        ids = _draw(logits, temperature, keys, nan_first=nan_first)
        _assert_draws_a_maximum(ids, _host_scores(logits, temperature, keys))

    def test_pad_columns_are_never_drawn(self):
        logits, temperature, keys = _inputs(8, 4096, seed=3)
        pad_mask = torch.zeros(4096, dtype=torch.bool)
        pad_mask[4000:] = True
        logits[:, 4000:] = 100.0
        ids = _draw(logits, temperature, keys, pad_mask)
        assert bool((ids < 4000).all())
        _assert_draws_a_maximum(ids, _host_scores(logits, temperature, keys, pad_mask))

    def test_flat_temperature_raises(self):
        logits, temperature, keys = _inputs(8, 4096)
        with pytest.raises(ValueError, match="temperature must be"):
            gumbel_max(logits, keys, temperature.reshape(8))

    @pytest.mark.parametrize("rows, cols, tile", [(32, 4096, 8), (32, 262_144, 16)])
    def test_row_loop_draws_the_same_ids(self, monkeypatch, rows, cols, tile):
        logits, temperature, keys = _inputs(rows, cols, seed=7)
        monkeypatch.setattr(gm, "tile_rows", lambda rows, cols: None)
        whole = _draw(logits, temperature, keys)
        monkeypatch.setattr(gm, "tile_rows", lambda rows, cols: tile)
        assert torch.equal(_draw(logits, temperature, keys), whole)


# The block each core count measured fastest, and None where the loop lost.
@pytest.mark.parametrize(
    "cores, rows, cols, tile",
    [
        (32, 64, 262_144, 16),
        (32, 32, 262_144, 16),
        (32, 64, 129_024, 32),
        (32, 16, 262_144, None),
        (32, 32, 129_024, None),
        (32, 64, 51_200, None),
        (32, 8, 262_144, None),
        (16, 64, 262_144, 8),
        (16, 32, 262_144, 8),
        (16, 16, 262_144, 8),
        (16, 64, 129_024, 16),
        (16, 32, 129_024, 16),
        (8, 64, 262_144, 4),
        (8, 8, 262_144, 4),
        (8, 16, 129_024, 8),
        (8, 4, 262_144, None),
    ],
)
def test_tile_rows(monkeypatch, cores, rows, cols, tile):
    from torch_spyre._inductor import config

    monkeypatch.setattr(config, "sencores", cores)
    assert gm.tile_rows(rows, cols) == tile
