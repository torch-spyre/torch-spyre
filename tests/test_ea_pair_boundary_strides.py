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
"""Host-side model of the EA pair-boundary staging-stride algebra.

A copy of a ``DL16_TO_FP32`` tensor whose valid width needs an ODD number of
sticks cannot talk to the host directly: the shuffle machinery only works on
the pair-aligned (padded) extent, so the copy runs through a staging buffer
in two steps (``torch_spyre/csrc/spyre_mem.cpp``, issues #6932 and #6648,
PR #6948):

* the *boundary* dcsi (``make_width_boundary_dcsi``) is the one step that
  touches the real host buffer: it walks the host view with the view's own
  strides (gapped, transposed, outer-gapped, ...) and the staging buffer
  with dense padded strides;
* the *main* dcsi never touches the host buffer: it walks the staging
  buffer, which deeptools allocates dense, with those same dense padded
  strides (a broadcast host dim keeps stride 0), and each device dim keeps
  its per-index step, remapped from host units to staging units by
  ``host_strides[k] / strides[i] * staging[i]``.

This file models that algebra in pure Python (no device, no compile) and
checks, for a family of shapes and host views, that (a) every walk stays
within the staging buffer bounds and (b) each host element maps to the
staging element at its dense padded position. The layout ports below span
the shape and view family of the hardware verification behind PR #6948
(issues #6932 and #6648). Two simplifications are deliberate: the main dcsi's remainder
splitting (which partitions the same walk into several DCIs) is modeled as
one dense walk, and the STANDARD<->staggered shuffle permutation itself is
not modeled (the fix does not change it, so it cannot distinguish old from
new code).

``test_pre_fix_rescale_algebra_violates_the_invariants`` models the OLD
algebra (upstream ``26e69c97``: the host view's strides rescaled onto the
staging walk, the boundary dcsi walking the host packed at the valid width)
and asserts it violates the same invariants on every gapped view -- the
regression canary: reverting the algebra to the old rescale makes these
tests fail.
"""

import itertools

import pytest

EPS = 32  # fp32 elements per stick
STICKS_PER_PAIR = 2


def contiguous_strides(sizes):
    """Dense row-major strides of ``sizes`` (PyTorch order)."""
    strides, acc = [], 1
    for s in reversed(sizes):
        strides.append(acc)
        acc *= s
    return list(reversed(strides))


def ceildiv(a, b):
    return -(-a // b)


def layout_init_dl16(sizes):
    """Port of SpyreTensorLayout::init for a dense DL16_TO_FP32 tensor.

    The stick-count device dim is padded to whole stick pairs (the port of
    torch_spyre/_inductor/padding.py). Returns (device_size, stride_map).
    """
    r = len(sizes)
    if r == 0:
        return [1, EPS], [0, 0]
    host_strides = contiguous_strides(sizes)
    stick_dim = r - 1

    def extent(h):
        if h == stick_dim:
            return ceildiv(ceildiv(sizes[h], EPS), STICKS_PER_PAIR) * (STICKS_PER_PAIR)
        return sizes[h]

    dsize = [0] * (r + 1)
    for i in range(1, r):
        dsize[i - 1] = extent(i)
    dsize[r - 1] = extent(0)
    dsize[r] = EPS
    smap = [0] * (r + 1)
    last = [-1] * r

    def update(h, d):
        if sizes[h] == 1:
            return
        smap[d] = host_strides[h] if last[h] == -1 else last[h]
        last[h] = min(smap[d] * dsize[d], host_strides[h] * sizes[h])

    update(stick_dim, r)
    for i in range(r - 1, -1, -1):
        update(i, r - 1 if i == 0 else i - 1)
    return dsize, smap


def get_dim_map(sizes, strides, dsize, smap):
    """Port of get_dim_map: the host dim each device dim is tiled from."""
    hr, dr = len(strides), len(smap)
    stick_idx = dr - 3 if dr > 2 else 0
    best = [0] * dr
    dmap = [-1] * dr
    for i in range(hr):
        if sizes[i] == 1 or strides[i] == 0:
            continue
        for j in range(dr):
            if dsize[j] == 1:
                continue
            if strides[i] > best[j] and strides[i] <= smap[j]:
                best[j] = strides[i]
                dmap[j] = i
    if dmap[stick_idx] != -1:
        dmap[stick_idx] = dmap[dr - 1]
    return dmap


def get_tile_map(sizes, strides, dsize, smap):
    """Port of get_tile_map: device dims each host dim is tiled into."""
    dmap = get_dim_map(sizes, strides, dsize, smap)
    hr, dr = len(strides), len(smap)
    pairs = [dict() for _ in range(hr)]
    if dmap[dr - 1] != -1:
        # std::map::insert semantics: an existing key is kept, so mirror
        # that with setdefault (the C++ inserts from device dim dr-2 down).
        pairs[dmap[dr - 1]].setdefault(-1, dr - 1)
    for i in range(dr - 2, -1, -1):
        if dmap[i] != -1:
            pairs[dmap[i]].setdefault(smap[i], i)
    return [[pairs[i][k] for k in sorted(pairs[i])] for i in range(hr)]


def to_host_stride_map(sizes, host_strides, dsize, smap):
    """Port of to_host_stride_map (issue 6326): stride map in host units."""
    dev_strides = contiguous_strides(sizes)
    tmap = get_tile_map(sizes, dev_strides, dsize, smap)
    dst = list(smap)
    for i in range(len(sizes)):
        for j in tmap[i]:
            if smap[j] <= 0:
                continue
            assert smap[j] % dev_strides[i] == 0, (smap[j], dev_strides[i])
            dst[j] = smap[j] // dev_strides[i] * host_strides[i]
    return dst


def walk(sizes, strides, offset=0):
    """All (index combo, offset) pairs of a strided walk, outermost first."""
    for combo in itertools.product(*[range(s) for s in reversed(sizes)]):
        yield combo, offset + sum(i * s for i, s in zip(combo, reversed(strides)))


def host_storage(sizes, strides):
    """Elements spanned by the view (1 + max offset over the full box)."""
    max_off = 0
    for combo in itertools.product(*[range(s) for s in sizes]):
        max_off = max(max_off, sum(i * s for i, s in zip(combo, strides)))
    return max_off + 1


class OldRejected(Exception):
    """The old rescale guard fired on a view the copy should support."""


class PairBoundaryModel:
    """The pair-boundary stride algebra of PR #6948, modeled in Python."""

    def __init__(self, sizes, strides, cpu_offset):
        self.sizes = list(sizes)
        self.strides = list(strides)
        self.cpu_offset = cpu_offset
        self.dense = contiguous_strides(self.sizes)
        self.dsize, self.smap_dev = layout_init_dl16(self.sizes)
        self.host_unit = (
            to_host_stride_map(self.sizes, self.strides, self.dsize, self.smap_dev)
            if self.strides != self.dense
            else list(self.smap_dev)
        )
        self.tmap = get_tile_map(self.sizes, self.strides, self.dsize, self.host_unit)
        self.device_rank = len(self.smap_dev)
        # The stick host dim: the host dim tiled into the innermost device
        # dim (the elements of a stick); its other tile counts the sticks.
        self.stick_dim = -1
        self.stick_count_dev_dim = -1
        for i, tiles in enumerate(self.tmap):
            if self.device_rank - 1 in tiles:
                self.stick_dim = i
                for tile in tiles:
                    if tile != self.device_rank - 1:
                        self.stick_count_dev_dim = tile
        self.valid = self.sizes[self.stick_dim]
        self.valid_sticks = ceildiv(self.valid, EPS)
        self.needed = self.valid_sticks % STICKS_PER_PAIR != 0
        if not self.needed:
            return
        # ea_shuffle: the allocation pads the odd stick count to a pair.
        self.padded = self.dsize[self.stick_count_dev_dim] * EPS
        assert self.padded == (self.valid_sticks + 1) * EPS
        # Staging strides (PyTorch order, one per host dim): dense over the
        # sizes with the stick dim widened to padded, broadcast dims 0.
        self.staging = [0] * len(self.sizes)
        acc = 1
        for i in reversed(range(len(self.sizes))):
            self.staging[i] = 0 if self.strides[i] == 0 else acc
            acc *= self.padded if i == self.stick_dim else self.sizes[i]
        self.capacity = acc
        # Boundary dcsi: host side = the view's real strides, staging side =
        # the dense padded strides, sizes = the host sizes at the valid width.
        self.boundary_sizes = [
            self.valid if i == self.stick_dim else s for i, s in enumerate(self.sizes)
        ]
        # Main dcsi staging walk: the host sizes with the stick dim widened
        # to the padded extent, walked with the staging strides from 0 (the
        # caller rebases the main dcsi_'s offset onto the staging buffer).
        self.main_sizes = [
            self.padded if i == self.stick_dim else s for i, s in enumerate(self.sizes)
        ]
        # Per-device-dim remap: host_strides[k] / strides[i] * staging[i].
        tile_host = {}
        for i, tiles in enumerate(self.tmap):
            for tile in tiles:
                tile_host[tile] = i
        self.remapped = {}
        for k in range(self.device_rank):
            if self.host_unit[k] <= 0 or self.dsize[k] == 1:
                continue
            i = tile_host.get(k, -1)
            if i < 0:
                continue
            assert self.strides[i] > 0, (k, i)
            assert self.host_unit[k] % self.strides[i] == 0, (
                "Cannot map the host stride ",
                self.host_unit[k],
                " of device dimension ",
                k,
            )
            self.remapped[k] = self.host_unit[k] // self.strides[i] * self.staging[i]

    def dense_padded_position(self, combo):
        """Staging position of a walk combo (innermost-first, as `walk` yields)."""
        pos, acc = 0, 1
        for i, idx in enumerate(combo):
            pos += idx * acc
            r = len(self.sizes) - 1 - i
            acc *= self.padded if r == self.stick_dim else self.sizes[r]
        return pos


def _cases():
    """The shape/view family: row gaps (incl. non-multiples), transposed,
    outer-gapped, column-strided, broadcast, rank-3, storage offsets."""
    cases = []

    def add(name, direction, offset, sizes, strides):
        cases.append((name, direction, offset, list(sizes), list(strides)))

    widths = [65, 68, 96, 129, 160, 193, 200, 224]
    kinds = ["packed", "2x", "3x", "+1", "+32", "+64"]
    for w in widths:
        for kind in kinds:
            s = {
                "packed": w,
                "2x": 2 * w,
                "3x": 3 * w,
                "+1": w + 1,
                "+32": w + 32,
                "+64": w + 64,
            }[kind]
            for r in [1, 2, 3, 5]:
                for d in ("h2d", "d2h"):
                    add(f"rowgap-w{w}-s{s}-r{r}-{d}", d, 0, [r, w], [s, 1])
    # Transposed 2-D views (the stick dim itself is strided).
    for s, w in (([1, 4], 96), ([1, 5], 68), ([2, 7], 96), ([1, 160], 96)):
        for d in ("h2d", "d2h"):
            add(f"transposed-s{s}-{d}", d, 0, [4, w], s)
    # Outer-dim gaps (rank 3, gaps in every outer dim, non-multiples).
    for name, w, strides in (
        ("outer3d-96", 96, [3 * 200, 200, 1]),
        ("outer3d-68", 68, [999, 100, 1]),
        ("outer3d-96-mixed", 96, [3 * 96, 96 + 3, 1]),
    ):
        for d in ("h2d", "d2h"):
            add(f"{name}-{d}", d, 0, [2, 3, w], strides)
    # Column-strided stick dim.
    for d in ("h2d", "d2h"):
        add(f"col-strided-{d}", d, 0, [4, 96], [1000, 2])
    # Size-1 dims with arbitrary strides.
    for d in ("h2d", "d2h"):
        add(f"size1-middle-{d}", d, 0, [4, 1, 96], [999, 777, 1])
        add(f"size1-outer-{d}", d, 0, [1, 4, 96], [777, 96, 1])
    # Pair-aligned host storage offsets (the boundary dcsi carries them).
    for d in ("h2d", "d2h"):
        add(f"offset64-packed-{d}", d, 64, [4, 68], [68, 1])
        add(f"offset64-gapped-{d}", d, 64, [4, 96], [192, 1])
        add(f"offset128-gapped3d-{d}", d, 128, [2, 3, 96], [3 * 160, 160, 1])
    # Rank-1 odd-stick tensors.
    for d in ("h2d", "d2h"):
        add(f"rank1-96-{d}", d, 0, [96], [1])
        add(f"rank1-68-{d}", d, 0, [68], [1])
    # Broadcast (expanded) sources, H2D only: PyTorch refuses D2H into an
    # expanded view.
    add("broadcast-outer", "h2d", 0, [4, 96], [0, 1])
    add("broadcast-outer-161", "h2d", 0, [4, 68], [0, 161])
    add("broadcast-middle-3d", "h2d", 0, [2, 3, 96], [3 * 96, 0, 1])
    return cases


CASES = _cases()
CASE_IDS = [c[0] for c in CASES]


@pytest.mark.parametrize("name,direction,offset,sizes,strides", CASES, ids=CASE_IDS)
def test_pair_boundary_stride_algebra(name, direction, offset, sizes, strides):
    """Every walk stays in bounds and each host element maps correctly."""
    model = PairBoundaryModel(sizes, strides, offset)
    # In every modeled family the stick dim is the innermost host dim (the
    # tensor's width), possibly strided or gapped itself.
    assert model.stick_dim == len(sizes) - 1, name
    if not model.needed:
        # Even stick count: no pair straddle, no boundary step at all.
        assert ceildiv(sizes[-1], EPS) % 2 == 0, name
        return
    storage = host_storage(sizes, strides) + offset
    broadcast = any(s == 0 for s in strides)

    # The staging strides are dense over the padded sizes, except that a
    # broadcast host dim keeps stride 0 (its staging positions alias on
    # purpose). Expected table computed here independently of the model.
    for i in range(len(sizes)):
        inner = 1
        for j in range(i + 1, len(sizes)):
            inner *= model.padded if j == model.stick_dim else sizes[j]
        expected = 0 if strides[i] == 0 else inner
        assert model.staging[i] == expected, (name, i)

    # (a) The main dcsi_'s staging walk stays inside the staging buffer
    # (the pre-fix D2H bug walked to 895 of a 512-element buffer) and,
    # without broadcast dims, covers it exactly once.
    main_positions = set()
    for _, pos in walk(model.main_sizes, model.staging):
        assert pos < model.capacity, (name, pos, model.capacity)
        main_positions.add(pos)
    if not broadcast:
        assert len(main_positions) == model.capacity, name

    # (b) The boundary dcsi maps each host element to the staging element
    # at its dense padded position, inside both buffers, injectively
    # except for broadcast dims (which alias on purpose).
    seen = set()
    for (combo, hoff), (_, eoff) in zip(
        walk(model.boundary_sizes, strides, offset),
        walk(model.boundary_sizes, model.staging),
    ):
        assert hoff < storage, (name, "host walk out of storage", hoff)
        assert eoff < model.capacity, (name, eoff)
        if not broadcast:
            assert eoff == model.dense_padded_position(combo), (name, combo)
            assert eoff not in seen, (name, "staging aliasing", eoff)
        seen.add(eoff)
        # The main dcsi_ must cover whatever the boundary touches.
        assert eoff in main_positions, (name, "boundary/main mismatch", eoff)

    # The remap is integral and, for a packed host, reproduces exactly the
    # strides the old rescale produced (the fix is a no-op for packed).
    if strides == model.dense:
        threshold = model.valid * strides[model.stick_dim]

        def rescale(s):
            return s if s < threshold else s // model.valid * model.padded

        for k, v in model.remapped.items():
            assert v == rescale(model.host_unit[k]), (name, k, v)


def test_even_stick_counts_take_no_boundary():
    """Whole stick pairs need no boundary step; nothing changes for them."""
    for w in (100, 128, 192):  # 4, 4 and 6 sticks: even
        assert not PairBoundaryModel([4, w], [2 * w, 1], 0).needed


def _stepped_gap(sizes, strides, dense):
    """True when a non-size-1 dim actually steps a non-dense stride."""
    return any(sizes[i] > 1 and strides[i] != dense[i] for i in range(len(sizes)))


@pytest.mark.parametrize("name,direction,offset,sizes,strides", CASES, ids=CASE_IDS)
def test_pre_fix_rescale_algebra_violates_the_invariants(
    name, direction, offset, sizes, strides
):
    """Regression canary: the old rescale algebra breaks these invariants.

    The pre-fix code (upstream 26e69c97) walked the staging buffer with the
    host view's strides rescaled by ``s / valid * padded`` and walked the
    host side of the boundary dcsi packed at the valid width. On every view
    that actually steps a gapped or strided dim, that violates at least one
    invariant checked above: a wrongly-rejected copy (a stride that is not
    a multiple of the width), a staging walk past the buffer (the 895/512
    DtException of #6932), a mis-walked staging buffer, or a mis-mapped
    host element. If this test fails, the algebra has regressed.
    """
    model = PairBoundaryModel(sizes, strides, offset)
    if not model.needed:
        pytest.skip("even stick count: no boundary path")
    dense = contiguous_strides(sizes)
    if not _stepped_gap(sizes, strides, dense):
        # Every gapped dim has size 1, so the old strides are never stepped
        # and the old algebra was accidentally correct here.
        pytest.skip("no stepped gapped dim")

    valid, padded = model.valid, model.padded
    threshold = valid * strides[model.stick_dim]

    def rescale(s):
        if s < threshold:
            return s
        if s % valid != 0:
            raise OldRejected(f"Cannot rescale host stride {s}")
        return s // valid * padded

    try:
        old_main = [rescale(s) for s in strides]
    except OldRejected:
        return  # violation: a view the copy should support was rejected

    # Old main walk: the host view's rescaled strides over the padded sizes.
    overran = False
    old_positions = set()
    for _, pos in walk(model.main_sizes, old_main):
        if pos >= model.capacity:
            overran = True
        old_positions.add(pos % model.capacity)
    if overran:
        return  # violation: staging-buffer overrun
    new_positions = {pos for _, pos in walk(model.main_sizes, model.staging)}
    if old_positions != new_positions:
        return  # violation: staging walk mis-mapped
    # Old boundary host side: packed at the valid width.
    for (combo, hoff), (_, real) in zip(
        walk(model.boundary_sizes, dense, offset),
        walk(model.boundary_sizes, strides, offset),
    ):
        if hoff != real:
            return  # violation: host element read/written at the wrong offset
    pytest.fail(f"old rescale algebra is indistinguishable on {name}")
