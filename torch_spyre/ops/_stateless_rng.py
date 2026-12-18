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

"""Stateless seeded uniform random numbers on Spyre, one stream per row.

``stateless_rng_keys(seeds, offsets)`` runs on the host and packs the key words
of each row into one int32 tensor; move it to the device with ``.to("spyre")``.
``stateless_uniform(keys, cols)`` runs inside a compiled graph and returns
``[len(seeds), cols]`` float32 uniforms in (0, 1). Element ``[r, j]`` depends only
on ``seeds[r]``, ``offsets[r]`` and ``j``: not on ``cols``, the row's position,
the batch size or the work division, so a request draws the same numbers in any
batch.
Distinct offsets give independent streams, so a sampler passes each request's
step as its offset. "Stateless" as in TensorFlow's ``stateless_uniform``: the
numbers are a pure function of what is passed, with no generator state.

The generator is Threefry-4x16-8 in counter mode: each cipher instance encrypts
a 64-bit counter of four 16-bit words with a 64-bit key, the seed. The device
has no int16 producers (no int16 arange, fill or host copy), so every tensor the
caller sees is int32 or float32. The cipher computes on the int16 view of
int32 tensors: each int32 element holds two 16-bit words, its low and high
halves, which belong to two cipher instances. The uniform ops read the four
output words back as int32 elements and make one uniform of each 32-bit word.

Counter of instance ``2k + p`` of a row (element ``k``, ``p`` = low or high half):
``(half_p(k), half_p(swap16(k)), half_p(c2), half_p(c3))``, where ``swap16``
exchanges the 16-bit halves and ``c2``/``c3`` carry the row's offset, with
``c2``'s halves differing so ``p`` is part of the counter.
"""

from typing import Sequence

import numpy as np
import torch

from torch_spyre._inductor.errors import Unsupported

__all__ = ["stateless_rng_keys", "stateless_uniform"]

ROUNDS = 8
UNIFORMS_PER_ELEMENT = 4
ELEMENTS_PER_STICK = 32
# A row's elements are padded to whole groups of this many sticks, a multiple of
# 32, so the sticks split evenly over 32 cores.
STICKS_PER_ROW_UNIT = 32
# The element index is held exactly in float32 to form swap16 without int32 shifts.
MAX_ELEMENTS = 1 << 24
MAX_COLS = UNIFORMS_PER_ELEMENT * MAX_ELEMENTS
MAX_OFFSET = 1 << 31
# The largest uniform; a word that rounds to 1.0 is clamped to it, so every
# uniform is in (0, 1).
UNIFORM_MAX = 1.0 - 2.0**-24

# The low 16 bits of Threefry-4x32's key-schedule parity, 0x1BD11BDA.
_SKEIN_PARITY_16 = 0x1BDA
# Threefry-4x16 has no published rotation constants: these are Random123's
# Threefry-4x32 ones (R_32x4) halved and rounded half to even.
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
# Four words per key injection; words 2 and 3 of the first carry the offset.
KEY_WORDS = 4 * _INJECTIONS
_M16 = 0xFFFF


def _rotl16(v: np.ndarray, r: int) -> np.ndarray:
    return ((v << r) | (v >> (16 - r))) & _M16


def _injection_words(seeds: np.ndarray) -> np.ndarray:
    """Per key injection ``s`` and word ``w``, the 16-bit word added to the state.

    ``seeds`` is uint64 ``[rows]``; the result is uint32 ``[_INJECTIONS, 4, rows]``.
    The key schedule is the seed's four 16-bit words and their parity word.
    """
    k = (seeds >> np.arange(0, 64, 16, dtype=np.uint64)[:, None]) & _M16
    ks = np.concatenate([k, (k[0] ^ k[1] ^ k[2] ^ k[3] ^ _SKEIN_PARITY_16)[None]])
    s = np.arange(_INJECTIONS)[:, None]
    w = np.arange(4)[None, :]
    words = ks[(s + w) % 5].astype(np.int64) + np.where(w == 3, s, 0)[..., None]
    return (words & _M16).astype(np.uint32)


def _round0_offset_words(
    offsets: np.ndarray, inj0: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Counter words 2 and 3 after the first key injection and round 0.

    ``offsets`` is uint32 ``[rows]`` and ``inj0`` the first injection's words. Each
    result is uint32 ``[2, rows]``: the (lo, hi) halves. ``c2``'s halves differ in
    bit 15, so the half is part of the counter.
    """
    low15, high16 = offsets & 0x7FFF, offsets >> 15
    c2 = np.stack([low15, low15 | 0x8000])
    c3 = np.stack([high16, high16])
    x2 = (c2 + inj0[2]) & _M16
    x3 = (c3 + inj0[3]) & _M16
    x2 = (x2 + x3) & _M16
    x3 = _rotl16(x3, _ROT16[0][1]) ^ x2
    return x2, x3


def stateless_rng_keys(seeds: Sequence[int], offsets: Sequence[int]) -> torch.Tensor:
    """The key tensor of one call: int32 ``[KEY_WORDS, len(seeds), 1, 32]`` on the host.

    Row ``r`` draws from ``seeds[r]`` (its low 64 bits) at ``offsets[r]`` in
    [0, 2**31). Each key word fills one stick per row. Move the result to the
    device with ``.to("spyre")`` and pass it to ``stateless_uniform``; as a graph
    input, a new seed or offset does not recompile.
    """
    if len(seeds) != len(offsets):
        raise ValueError(f"{len(seeds)} seeds but {len(offsets)} offsets")
    if len(seeds) == 0:
        raise ValueError("stateless_rng_keys needs at least one row")
    for offset in offsets:
        if not 0 <= offset < MAX_OFFSET:
            raise ValueError(f"offset {offset} is outside [0, 2**31)")
    rows = len(seeds)
    inj = _injection_words(np.array([int(s) & (2**64 - 1) for s in seeds], np.uint64))
    x2, x3 = _round0_offset_words(np.array(offsets, np.uint32), inj[0])
    # In the order the cipher reads them: words 0, 1 of injection 0, words 2 and
    # 3 after round 0, then words 0..3 of each later injection. Counter words 2
    # and 3 are the same in every element of a row, so their first injection and
    # round-0 update run here, and every op in the graph has the full element
    # shape. A key word is the same in both halves of an element.
    elements = (inj | (inj << 16)).reshape(KEY_WORDS, rows)
    elements[2] = x2[0] | (x2[1] << 16)
    elements[3] = x3[0] | (x3[1] << 16)
    return (
        torch.from_numpy(elements.view(np.int32))
        .reshape(KEY_WORDS, rows, 1, 1)
        .expand(KEY_WORDS, rows, 1, ELEMENTS_PER_STICK)
        .contiguous()
    )


def _row_elements(cols: int) -> int:
    """Elements per row for ``cols`` uniforms, padded to whole groups of sticks."""
    elements = -(-cols // UNIFORMS_PER_ELEMENT)
    unit = ELEMENTS_PER_STICK * STICKS_PER_ROW_UNIT
    return -(-elements // unit) * unit


def stateless_uniform(keys: torch.Tensor, cols: int) -> torch.Tensor:
    """``[rows, cols]`` float32 uniforms in (0, 1) from the device key tensor.

    ``keys`` is ``stateless_rng_keys(...)`` moved to the device. Runs inside a compiled
    graph on Spyre; ``cols`` is static. Each uniform is ``(w + 0.5) * 2**-32`` of
    a 32-bit cipher word ``w``, in float32. Below 2**-9 it is exact, so the small
    values that decide a Gumbel-max or exponential-race draw keep every bit of
    ``w`` (the smallest is about 1.2e-10). From 2**-9 up it is rounded, and may
    be one float32 step from the correctly rounded value. A word that rounds to
    1.0 (about the top 2**-25 of them) is clamped to the largest uniform,
    ``1 - 2**-24``, giving it about 2**-25 more weight than its neighbors; that
    matters to a threshold ``u <= p`` only for ``p`` above ``1 - 2**-24``.
    A narrower draw is a prefix of a wider one with the same keys, so separate
    draws in one step need separate offsets or seeds.

    For an exponential variate, as in Gumbel-max or the exponential race, use
    ``-torch.log1p(-u)``, not ``-torch.log(u)``. On the device, float32 ``log``
    near 1 is off by about 2**-24, so ``-torch.log(u)`` is 0 at the largest
    uniform and up to 2x off next to it, where its variate is smallest and wins.
    ``-torch.log1p(-u)`` is accurate to 1.4e-6 relative over every uniform value,
    and it puts the clamp's extra weight on the largest variate (about 16.6),
    which practically never wins, rather than on the smallest.

    The values for given keys and columns may change between releases, for
    example with a different generator.
    """
    if keys.dim() != 4 or keys.shape[0] != KEY_WORDS or keys.dtype != torch.int32:
        raise ValueError(
            f"keys must be stateless_rng_keys(...) on the device, got {keys.dtype} "
            f"{list(keys.shape)}"
        )
    if cols < 1:
        raise ValueError(f"cols must be positive, got {cols}")
    if cols > MAX_COLS:
        # TODO: lift the limit with an int32 element index exact past 2**24.
        raise Unsupported(f"stateless_uniform: at most {MAX_COLS} columns, got {cols}")
    elements = _row_elements(cols)
    rows = keys.shape[1]
    # Inductor runs a view between dtypes of different widths as the eager
    # ``aten.view.dtype``: a metadata view of the same device bytes, with no
    # kernel and no host copy. Each one between kernels ends a bundle, so the
    # views sit at the cipher's edges, and the keys are viewed once as a whole.
    words = keys.view(torch.int16)  # [KEY_WORDS, rows, 1, 64]
    key = [words[i] for i in range(KEY_WORDS)]
    w = _threefry(*_counter_words(elements, keys.device), key)
    u = _uniforms32(w)
    # Interleaved by stick, so a column's value does not depend on ``cols``: row
    # sticks ``4 * s`` to ``4 * s + 3`` hold the four uniforms of element stick
    # ``s``. Whole sticks keep each core's reads and writes in contiguous runs.
    sticks = elements // ELEMENTS_PER_STICK
    u = torch.cat([x.reshape(rows, sticks, 1, ELEMENTS_PER_STICK) for x in u], dim=2)
    u = u.reshape(rows, sticks * UNIFORMS_PER_ELEMENT * ELEMENTS_PER_STICK)
    return torch.clamp(u, max=UNIFORM_MAX)[:, :cols]


def _floor(x: torch.Tensor) -> torch.Tensor:
    """``floor`` of non-negative float32 values, as float32."""
    return torch.ops.spyre.to_int_floored(x, torch.int32).to(torch.float32)


def _uniforms32(w: list[torch.Tensor]) -> list[torch.Tensor]:
    """``(w + 0.5) * 2**-32`` of each int32 output word ``w``, as float32.

    Each word is split into its top byte and its low 24 bits, as exact integers
    in float32, and the two are summed at their weights. Words below 2**23 give
    exact values; for larger ones float32 rounds the sum.
    """
    # TODO: with int32 shifts and masks (torch-spyre#5852), take each word's
    # halves as ``(w >> 16) & 0xFFFF`` and ``w & 0xFFFF`` and sum
    # ``hi * 2**-16 + (lo + 0.5) * 2**-32``, which needs neither conversion op
    # nor the byte split below.
    to24, top3 = torch.ops.spyre.i16_low24_to_fp32, torch.ops.spyre.i16_top3_to_fp32
    low = [to24(x) * 2.0**24 - 1 for x in w]
    # top3 packs three words' top bytes into one 24-bit value, (t0, t1, t2).
    packed = top3(w[0], w[1], w[2]) * 2.0**24 - 1
    t0 = _floor(packed * 2.0**-16)
    rest = packed - t0 * 65536
    t1 = _floor(rest * 2.0**-8)
    t2 = rest - t1 * 256
    t3 = _floor((top3(w[3], w[3], w[3]) * 2.0**24 - 1) * 2.0**-16)
    tops = (t0, t1, t2, t3)
    return [t * 2.0**-8 + (lo + 0.5) * 2.0**-32 for t, lo in zip(tops, low)]


def _counter_words(elements: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Counter words 0 and 1 of every element, as int16 ``[1, sticks, 64]``.

    Element ``k`` holds ``k`` and ``swap16(k)``, so its low and high halves give
    the two instances' words.
    """
    # One ramp, exact in float32, gives the element index k and its high half. It
    # is the same for every row, so it is computed once and broadcast.
    ramp = torch.arange(elements, dtype=torch.float32, device=device)
    ramp = ramp.reshape(1, elements // ELEMENTS_PER_STICK, ELEMENTS_PER_STICK)
    # The values are non-negative, so the device conversion's floor is the trunc
    # of a cast, without the cast's extra kernels.
    to_int = torch.ops.spyre.to_int_floored
    k = to_int(ramp, torch.int32)
    swapped = k * 65536 + to_int(ramp * 2.0**-16, torch.int32)
    # Both views before the first cipher op, so no view falls between kernels.
    return k.view(torch.int16), swapped.view(torch.int16)


def _threefry(w0, w1, key) -> list[torch.Tensor]:
    """Threefry-4x16-8 over the counter words; the four output words as int32.

    ``key`` is the int16 view of each key word (``stateless_rng_keys``), whose
    counter words 2 and 3 have already had round 0.
    """
    add, rotlxor = torch.ops.spyre.addi16, torch.ops.spyre.rotlxori16
    x0, x1 = add(w0, key[0]), add(w1, key[1])
    x2, x3 = key[2], key[3]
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
            inj = key[4 * s : 4 * s + 4]
            x0, x1, x2, x3 = (add(x, r) for x, r in zip((x0, x1, x2, x3), inj))
    return [x.view(torch.int32) for x in (x0, x1, x2, x3)]
