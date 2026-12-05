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

"""Counter-based uniform random numbers on Spyre with Threefry-4x16-8.

``threefry_keys(seed, offset, device)`` runs on the host and builds the small
key tensors of one call; ``threefry_uniform(n, keys)`` runs inside a compiled
graph and returns ``n`` float32 uniforms in (0, 1]. The same ``(seed, offset)``
always gives the same numbers; distinct offsets give independent streams.

Each cipher instance encrypts a 64-bit counter of four 16-bit words with a
64-bit key. The device has no int16 producers (no int16 arange, fill or host
copy), so every tensor the caller sees is int32: the cipher words are int16
views of int32 tensors, two instances per 32-bit lane, and the uniform ops read
the output words back as int32 lanes. Per lane, the four output words give four
24-bit uniforms (low 24 bits of each lane) and a fifth from their top bytes.

Counter of instance ``2k + p`` (lane ``k``, ``p`` = low or high half):
``(half_p(k), half_p(swap16(k)), half_p(c2), half_p(c3))``, where ``swap16``
exchanges the 16-bit halves and ``c2``/``c3`` carry the call offset, with
``c2``'s halves differing so ``p`` is part of the counter.
"""

import math
from typing import Sequence

import torch

from torch_spyre._inductor import config
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.propagate_hints import spyre_hint

__all__ = ["threefry_keys", "threefry_uniform", "ROUNDS", "UNIFORMS_PER_LANE"]

ROUNDS = 8
UNIFORMS_PER_LANE = 5
# Lanes per stick: a call's lane count is padded to whole sticks.
LANES_PER_STICK = 32
# The lane index is held exactly in float32 to form swap16 without int32 shifts.
MAX_LANES = 1 << 24
MAX_OFFSET = 1 << 31

_SKEIN_PARITY_16 = 0x1BDA
_ROT16 = (
    (5, 13),
    (6, 10),
    (6, 14),
    (12, 2),
    (3, 10),
    (8, 6),
    (12, 5),
    (9, 10),
)
_INJECTIONS = ROUNDS // 4 + 1


def _signed32(u: int) -> int:
    u &= 0xFFFFFFFF
    return u - (1 << 32) if u >= (1 << 31) else u


def _lane(lo: int, hi: int) -> int:
    """The int32 lane whose int16 view is the word pair (lo, hi)."""
    return _signed32((lo & 0xFFFF) | ((hi & 0xFFFF) << 16))


def key_schedule(seed: int) -> list[int]:
    """The five 16-bit key words: the seed's four words and their parity word."""
    k = [(seed >> (16 * i)) & 0xFFFF for i in range(4)]
    return [*k, k[0] ^ k[1] ^ k[2] ^ k[3] ^ _SKEIN_PARITY_16]


def injection_words(seed: int) -> list[list[int]]:
    """Per key injection ``s``, the four 16-bit words added to the cipher state."""
    ks = key_schedule(seed)
    return [
        [ks[(s + w) % 5] + (s if w == 3 else 0) & 0xFFFF for w in range(4)]
        for s in range(_INJECTIONS)
    ]


def counter_offset_words(offset: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """(lo, hi) halves of counter words 2 and 3 for a call ``offset``."""
    if not 0 <= offset < MAX_OFFSET:
        raise ValueError(f"offset {offset} is outside [0, 2**31)")
    low15 = offset & 0x7FFF
    high16 = offset >> 15
    return (low15, low15 | 0x8000), (high16, high16)


def _rotl16(v: int, r: int) -> int:
    return ((v << r) | (v >> (16 - r))) & 0xFFFF


def threefry_keys(seed: int, offset: int, device) -> tuple[torch.Tensor, ...]:
    """The int32 key tensors of one call, each ``[1, 32]``: one stick of one value.

    Counter words 2 and 3 are the same in every lane, so their first injection and
    round-0 update run here, and every op in the graph has the full lane shape.
    Returned order: words 0, 1 of injection 0, words 2 and 3 after round 0, then
    words 0..3 of each later injection.
    """
    inj = injection_words(seed)
    halves = []
    for c2, c3 in zip(*counter_offset_words(offset)):
        x2 = (c2 + inj[0][2]) & 0xFFFF
        x3 = (c3 + inj[0][3]) & 0xFFFF
        x2 = (x2 + x3) & 0xFFFF
        x3 = _rotl16(x3, _ROT16[0][1]) ^ x2
        halves.append((x2, x3))
    (x2_lo, x3_lo), (x2_hi, x3_hi) = halves
    values = [
        _lane(inj[0][0], inj[0][0]),
        _lane(inj[0][1], inj[0][1]),
        _lane(x2_lo, x2_hi),
        _lane(x3_lo, x3_hi),
    ]
    values += [
        _lane(inj[s][w], inj[s][w]) for s in range(1, _INJECTIONS) for w in range(4)
    ]
    return tuple(
        torch.full((1, LANES_PER_STICK), v, dtype=torch.int32).to(device)
        for v in values
    )


def _words(lanes: torch.Tensor) -> torch.Tensor:
    """int32 lanes ``[R, 32]`` as int16 cipher words ``[R, 64]``, one stick per row.

    Inductor runs a view between dtypes of different widths as the eager
    ``aten.view.dtype`` (``_run_compiled_fallback`` in the generated code): a
    metadata view of the same device bytes, with no kernel and no host copy. Each
    one between kernels ends a bundle, so the views sit at the cipher's edges. The
    reshape to rows of one stick happens on the int32 side: a reshape of the
    view's result would be realized as a copy.
    """
    return lanes.view(torch.int16)


def _lanes(words: torch.Tensor) -> torch.Tensor:
    return words.view(torch.int32)


def lanes_for(n: int) -> int:
    """Lanes a call of ``n`` uniforms uses: whole sticks, and a row count that
    splits evenly over the cores."""
    lanes = -(-n // UNIFORMS_PER_LANE)
    unit = LANES_PER_STICK * config.sencores
    return -(-lanes // unit) * unit


def _row_hint(rows: int, inner: str):
    """Split ``[rows, ...]`` ops over the cores by rows (``lanes_for`` makes that even).

    Without it the planner's split follows how ``rows`` factors (as few as one core
    for the counter's conversions), so it is given as a hint.
    """
    return spyre_hint(
        named_dims=["_threefry_rows", inner],
        work_div={"_threefry_rows": math.gcd(rows, config.sencores)},
    )


def threefry_uniform(n: int, keys: Sequence[torch.Tensor]) -> torch.Tensor:
    """``n`` float32 uniforms in (0, 1] from the key tensors of ``threefry_keys``.

    Runs inside a compiled graph on Spyre. ``n`` is static.
    """
    lanes = lanes_for(n)
    if lanes > MAX_LANES:
        # TODO: lift the limit with int32 shifts on device (swap16 without float32).
        raise Unsupported(
            f"threefry_uniform: {n} uniforms need {lanes} lanes, more than {MAX_LANES}"
        )
    device = keys[0].device
    add, rotlxor = torch.ops.spyre.addi16, torch.ops.spyre.rotlxori16
    rows = [_words(t) for t in keys]
    rows_n = lanes // LANES_PER_STICK
    # One ramp, exact in float32, gives the lane index k and its high half.
    ramp = torch.arange(lanes, dtype=torch.float32, device=device)
    ramp = ramp.reshape(rows_n, LANES_PER_STICK)
    with _row_hint(rows_n, "_threefry_lanes"):
        # TODO: convert with spyre::to_int_floored once it is on main: the values
        # are non-negative, so the device conversion's floor needs no trunc, and
        # each conversion becomes one kernel instead of four.
        k = ramp.to(torch.int32)
        swapped = k * 65536 + (ramp * 2.0**-16).to(torch.int32)
    # Both views before the first cipher op, so no view falls between kernels.
    w0, w1 = _words(k), _words(swapped)
    with _row_hint(rows_n, "_threefry_words"):
        x0, x1 = add(w0, rows[0]), add(w1, rows[1])
        x2, x3 = rows[2], rows[3]  # after round 0 (threefry_keys)
        x0 = add(x0, x1)
        x1 = rotlxor(x1, x0, _ROT16[0][0])
        for d in range(1, ROUNDS):
            r0, r1 = _ROT16[d % 8]
            if d % 2 == 0:
                x0, x2 = add(x0, x1), add(x2, x3)
                x1, x3 = rotlxor(x1, x0, r0), rotlxor(x3, x2, r1)
            else:
                x0, x2 = add(x0, x3), add(x2, x1)
                x3, x1 = rotlxor(x3, x0, r0), rotlxor(x1, x2, r1)
            if (d + 1) % 4 == 0:
                s = (d + 1) // 4
                inj = rows[4 * s : 4 * s + 4]
                x0, x1, x2, x3 = (add(x, r) for x, r in zip((x0, x1, x2, x3), inj))
    w = [_lanes(x) for x in (x0, x1, x2, x3)]
    to24, top3 = torch.ops.spyre.i16_low24_to_fp32, torch.ops.spyre.i16_top3_to_fp32
    u = [to24(w[0]), to24(w[1]), to24(w[2]), to24(w[3]), top3(*w[:3])]
    # TODO: cat the 2-D rows directly once a host copy of a slice of a flattened
    # tensor reads every row (#6900); the result is such a slice, so it is cut
    # from a 1-D cat instead.
    return torch.cat([x.reshape(-1) for x in u])[:n]
