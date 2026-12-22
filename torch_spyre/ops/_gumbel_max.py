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

"""Gumbel-max sampling on Spyre: one token id per row of logits.

``gumbel_max(logits, keys, temperature)`` draws ``argmax(logits / T + G)`` with
Gumbel noise ``G`` from ``stateless_uniform``, so a row's draw depends only on its
logits, temperature and key, as the uniforms do. It runs inside a graph
compiled with ``fullgraph=True`` on Spyre: the row loop needs the whole graph.

At large ``rows x cols`` the float32 scores and the noise do not fit in the
scratchpad together, and every pass over them goes through device memory. The
draw then runs as a loop over blocks of rows, so each block stays on chip. The
token ids are the same either way.
"""

import torch

from torch_spyre.ops._stateless_rng import stateless_uniform

# Measured on a temperature draw: below this many float32 score elements (32 MB)
# the loop gains nothing or costs a little; from it up, 12% at 32 x 262,144 and
# 44% at 64 x 262,144.
TILED_MIN_ELEMENTS = 8_000_000
TILE_ROWS = 16


def tile_rows(rows: int, cols: int) -> int | None:
    """Rows per loop trip for a ``[rows, cols]`` draw, or None to draw at once."""
    if rows * cols < TILED_MIN_ELEMENTS or rows % TILE_ROWS or rows < 2 * TILE_ROWS:
        return None
    return TILE_ROWS


def gumbel_max(
    logits: torch.Tensor,
    keys: torch.Tensor,
    temperature: torch.Tensor,
    pad_mask: torch.Tensor | None = None,
    *,
    nan_first: bool = True,
) -> torch.Tensor:
    """``[rows]`` int64 token ids drawn from ``softmax(logits / temperature)``.

    Args:
        logits: ``[rows, cols]`` on the device, any float dtype; the scores are
            computed in float32. A width that is a multiple of 2,048 is fastest.
        keys: ``stateless_rng_keys(...)`` for the rows, on the device. Draws in one
            step need distinct offsets or seeds (see ``stateless_uniform``).
        temperature: ``[rows, 1]`` float32, positive, moved to the device as
            ``[rows, 1]``. A ``[rows]`` tensor viewed as ``[rows, 1]`` on the device
            keeps its stick on the rows, which the row loop cannot split.
        pad_mask: optional bool ``[cols]``; True columns are never drawn.
        nan_first: as in ``torch.argmax``, a NaN score wins its row. False skips
            the passes that rank NaN first, for a caller whose scores cannot be
            NaN; a row with a NaN then gives an unspecified id.

    The noise is ``-log(-log1p(-u))`` (see ``stateless_uniform`` for why not
    ``-log(u)``).
    """
    rows, cols = logits.shape
    if tuple(temperature.shape) != (rows, 1):
        raise ValueError(
            f"temperature must be [rows, 1] = [{rows}, 1], got {list(temperature.shape)}"
        )
    uniform = stateless_uniform(keys, cols)

    def draw(logits, temperature, uniform):
        scores = logits
        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask, float("-inf"))
        scores = scores.float() / temperature
        scores = scores + -torch.log(-torch.log1p(-uniform))
        if nan_first:
            return torch.argmax(scores, dim=-1, keepdim=True)
        return torch.ops.spyre.argmax(scores, -1, True, torch.int64, False)

    tile = tile_rows(rows, cols)
    if tile is None:
        ids = draw(logits, temperature, uniform)
    else:
        # TODO: draw the uniform inside the loop too; its dtype views are
        # host-side views that a loop body cannot hold yet.
        from torch_spyre._inductor.wsr.for_each_tile import for_each_tile

        _, ids = for_each_tile(
            lambda _, tiles: (None, draw(*tiles)),
            (logits, temperature, uniform),
            dims=(0, 0, 0),
            tile_size=tile,
            out_dim=0,
        )
    return ids.reshape(rows)
