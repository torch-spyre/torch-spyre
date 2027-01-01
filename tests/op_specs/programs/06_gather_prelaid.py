# Copyright 2026 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.

"""Gather from a table that already has the layout the gather wants.

The indirectly indexed dimension (the rows) has to be the outermost device
dimension. A table sent with ``.to("spyre")`` gets the default layout, which puts
the sticks of a row outermost, so the compiler first copies it into the layout
the gather needs. Here the table is sent with that layout, so the gather reads it
as it is.

The defaults are one stick of entries (32) on one core, with the gather alone. A
core gathers whole sticks of the index, one or an even number of them, so
``GATHER_ENTRIES=64`` runs two sticks on one core.  The plan refuses a gather on
more than one core, so the program runs on one (``SENCORES=1``).

Environment:
    GATHER_ROWS     rows of the table (default 64)
    GATHER_ENTRIES  entries gathered, at most GATHER_ROWS (default 32)
    GATHER_OP       ``identity`` for the gather alone, or ``add`` for the gathered
                    rows plus a second tensor, an op of its own after the gather
                    (default identity); ``add`` runs with ``LX_PLANNING=0``,
                    because the gathered rows cannot stay in LX between the two
"""

import os

GATHER_OP = os.environ.get("GATHER_OP", "identity")
if GATHER_OP not in ("identity", "add"):
    raise SystemExit(f"GATHER_OP={GATHER_OP!r}: expected 'identity' or 'add'")
if GATHER_OP == "add":
    os.environ.setdefault("LX_PLANNING", "0")
# The plan refuses a gather on more than one core.
os.environ.setdefault("SENCORES", "1")

import torch  # noqa: E402

import torch_spyre  # noqa: E402, F401  -- registers the "spyre" device
from torch_spyre._C import DataFormats, SpyreTensorLayout  # noqa: E402

torch.manual_seed(0xAFFE)

ROWS = int(os.environ.get("GATHER_ROWS", "64"))
HIDDEN = 256
ENTRIES = int(os.environ.get("GATHER_ENTRIES", "32"))
STICK = 64  # fp16 elements per 128-byte stick

if ENTRIES > ROWS:
    raise SystemExit(
        f"GATHER_ENTRIES={ENTRIES} exceeds GATHER_ROWS={ROWS}: the index is a "
        "permutation of the rows, so it cannot hold more entries than rows"
    )

# Device dims: row, stick of the row, lane. The stride map is the host stride of each.
rows_outermost = SpyreTensorLayout(
    device_size=[ROWS, HIDDEN // STICK, STICK],
    stride_map=[HIDDEN, STICK, 1],
    device_dtype=DataFormats.SEN169_FP16,
    valid_elements={(0,): ROWS, (1, 2): HIDDEN},
)

# Integers below 1024 are exact in the device fp16 format, so the host result is an
# exact reference; the sum of two must stay below it as well.
LIMIT = 512 if GATHER_OP == "add" else 1024
table = torch.randint(0, LIMIT, (ROWS, HIDDEN)).to(torch.float16)
index = torch.randperm(ROWS)[:ENTRIES].to(torch.int32)
other = torch.randint(0, LIMIT, (ENTRIES, HIDDEN)).to(torch.float16)

torch.empty(0, dtype=torch.float16, device="spyre")  # runtime up before the layout
device_table = table.to("spyre", device_layout=rows_outermost)
if GATHER_OP == "add":
    expected = table[index.long()] + other
    got = torch.compile(lambda t, i, o: torch.index_select(t, 0, i) + o)(
        device_table, index.to("spyre"), other.to("spyre")
    ).cpu()
else:
    expected = table[index.long()]
    got = torch.compile(lambda t, i: torch.index_select(t, 0, i))(
        device_table, index.to("spyre")
    ).cpu()

print(f"max|got - expected| = {(got - expected).abs().max().item()}")
