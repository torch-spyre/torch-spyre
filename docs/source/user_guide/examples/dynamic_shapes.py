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

"""One compiled graph for a tensor whose row count changes from call to call.

The row dimension is declared with ``to("spyre", dynamic=...)`` and walked with
a ``for_each_tile`` loop. See docs/source/user_guide/dynamic_shapes.md.
"""

import torch

import torch_spyre  # noqa: F401  registers the "spyre" device
from torch_spyre._inductor.wsr import for_each_tile

DEVICE = torch.device("spyre")
G, MIN, MAX, COLS = 64, 64, 512, 64  # rows per tile, the declared range, columns
SPEC = {"min": MIN, "max": MAX, "granularity": G}


def check_range(x):
    """The declared range, restated in the trace."""
    rows = x.shape[0]
    torch._check(rows >= MIN)
    torch._check(rows <= MAX)
    torch._check(rows % G == 0)


def tiled_gelu(x):
    """A map: every trip computes one tile of the output."""
    check_range(x)

    def body(_carry, tiles):
        (tile,) = tiles
        return None, torch.nn.functional.gelu(tile)

    _carry, out = for_each_tile(body, (x,), dims=(0,), tile_size=G, out_dim=0)
    return out


def mean_of_rows(x, count):
    """A carry: every trip adds its tile to a running sum.

    The row count is needed as a number here. The declared size cannot be used
    as a value in the graph, so it comes in as a small device tensor.
    """
    check_range(x)

    def body(acc, tiles):
        (tile,) = tiles
        return acc + tile.sum(dim=0, keepdim=True), None

    init = torch.zeros((1, COLS), dtype=x.dtype, device=x.device)
    acc, _ = for_each_tile(body, (x,), dims=(0,), tile_size=G, init=init)
    return acc / count


torch.manual_seed(0)
host = torch.randn(MAX, COLS, dtype=torch.float16)
gelu = torch.compile(tiled_gelu, fullgraph=True)
mean = torch.compile(mean_of_rows, fullgraph=True)

# A new declared tensor on every call: the first call compiles, the others
# reuse the same graph and the same device program.
for rows in (256, 128, 512, 64):
    y = host[:rows].to(DEVICE, dynamic={0: SPEC})
    count = torch.full((1, COLS), float(rows), dtype=torch.float16).to(DEVICE)

    out = gelu(y).cpu()
    torch.testing.assert_close(
        out.float(), torch.nn.functional.gelu(host[:rows].float()), atol=1e-2, rtol=1e-2
    )
    avg = mean(y, count).cpu()
    torch.testing.assert_close(
        avg.float(), host[:rows].float().mean(dim=0, keepdim=True), atol=2e-2, rtol=2e-2
    )
    print(f"{rows:4d} rows: gelu and mean match the CPU")

# One declared tensor resized in place works the same way.
y = host.to(DEVICE, dynamic={0: SPEC})
for rows in (320, 64, 512):
    y.resize_((rows, COLS))
    out = gelu(y).cpu()
    torch.testing.assert_close(
        out.float(), torch.nn.functional.gelu(host[:rows].float()), atol=1e-2, rtol=1e-2
    )
    print(f"{rows:4d} rows after resize_: gelu matches the CPU")


def compiled_once(fn):
    return len(torch._dynamo.eval_frame._debug_get_cache_entry_list(fn.__code__)) == 1


assert compiled_once(tiled_gelu) and compiled_once(mean_of_rows)
print("each function was compiled once")
