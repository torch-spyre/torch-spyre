# Copyright 2025 The Torch-Spyre Authors.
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

# mypy: allow-untyped-defs
"""Prototype frontend for `for_each_tile` (torch-spyre#3965, working-set reduction).

`for_each_tile` is `scan` with the tiling made explicit: ONE co-indexed loop level
that reduces every operand to a per-step tile -- a `narrow` view, a whole
invariant, or a gathered pool row -- threads an optional carry, and optionally
lays each step's result tile back into a full-size output along one axis.
"""

import contextlib
import enum
import math
import platform
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    from collections.abc import Sequence

import torch
import torch._prims_common as utils
from torch._higher_order_ops.scan import scan, scan_op
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from torch.fx.experimental.symbolic_shapes import (
    has_static_value,
    statically_known_true,
)
from torch._subclasses.fake_tensor import is_fake
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._pytree import (
    keystr,
    tree_flatten,
    tree_flatten_with_path,
    tree_leaves,
    tree_map,
    tree_map_with_path,
    tree_unflatten,
)

from ..errors import Unsupported
from ..logging_utils import get_inductor_logger

__all__ = ["Gather", "Slice", "for_each_tile"]

logger = get_inductor_logger("wsr.for_each_tile")


@dataclass(frozen=True)
class Gather:
    """Tile spec for a POOLED operand: step `i` sees `pool.index_select(axis, index[i])`.

    `index` is a contiguous 1-D integer tensor and its length corresponds to the
    loop's trip count.

    Used as `out_dim` with `out=`, a Gather writes instead of reads: step `i`
    writes its output tile into rows `index[i]` of the caller's destination, along
    `axis`. Here `index` may also be 2-D, `[trip count, rows]`, so that each step
    writes `rows` rows.
    """

    axis: int
    index: torch.Tensor


@dataclass(frozen=True)
class Slice:
    """Tile spec for a SLICED operand with its own extent, decoupled from `tile_size`.

    A plain `int` `dims` entry narrows the operand into `tile_size`-wide contiguous
    views, `tile_size` shared by every such entry in the same `for_each_tile()` call.
    `Slice(dim, extent)` is the same narrowing, but with its own `extent` -- for an
    operand that needs a different per-trip width than the rest, e.g. one row of a
    per-step scale/lookup table alongside operands tiled at a much larger `tile_size`.
    Trip count is still `shape[dim] // extent`, and must still agree with every other
    tiled operand's trip count.
    """

    dim: int
    extent: int


class Kind(enum.Enum):
    SLICE = "slice"
    GATHER = "gather"
    INVARIANT = "invariant"


@dataclass(frozen=True)
class TileSpec:
    """How one operand is reduced to its per-step tile.

    `kind` picks the reduction: SLICE narrows the operand, GATHER indexes a pool with
    `index`, INVARIANT passes it whole.

    `dim` is the tiled axis for SLICE and the pool axis for GATHER.

    `tile_size` is the tile's shape: a per-dimension vector of the operand's own rank,
    equal to the operand's shape except on the tiled axis. The notation is aimed to be
    similar to the one used in the sibling `tile.py`.
    Note: tiles are RANK-PRESERVING (`narrow`, not `select`).

    `num_tiles` is the operand's own tile count: `shape[dim] // tile_size[dim]` for
    SLICE, `len(index)` for GATHER, 1 for an INVARIANT operand, which is not tiled at
    all.

    `index` is the GATHER index table, `None` for the other kinds.
    """

    kind: Kind
    dim: int = 0
    tile_size: tuple[int, ...] = ()
    num_tiles: int = 1
    index: torch.Tensor | None = None

    @property
    def extent(self) -> int:
        """The tile's size along the tiled axis."""
        return self.tile_size[self.dim] if self.tile_size else 1


DimSpec = Union[int, None, Gather, Slice]  # noqa: UP007  # needs runtime presence


@dataclass(frozen=True)
class _OutSpec:
    """Where each step writes its output tiles when the caller passes `out=`.

    `leaves` are the caller's destination leaves in flattened order, and `dims` the
    canonical axis each one is written along: the axis the tiles are laid along for
    `out_dim=int`, or scattered along for `out_dim=Gather`. `index` is the Gather
    index table, `[n]` or `[n, rows]`, and `None` for `out_dim=int`.
    """

    leaves: tuple[torch.Tensor, ...]
    dims: tuple[int, ...]
    index: torch.Tensor | None = None


def _check_combine_graph(gm: torch.fx.GraphModule, name: str) -> None:
    """Validate the graph already traced by scan, without executing it again.

    Read-only operands may share storage. Writes through views, keyword ``out=``
    arguments and Tensor[] arguments must all be checked; the upstream helper
    only examines positional Tensor arguments. Check nested HOP bodies too.
    """

    def values(arg):
        return tree_leaves(torch.fx.node.map_arg(arg, lambda n: n.meta.get("val")))

    def storage(t):
        return StorageWeakRef(t._typed_storage())

    inputs = {
        storage(t)
        for n in gm.graph.find_nodes(op="placeholder")
        for t in values(n)
        if isinstance(t, torch.Tensor)
    }
    outputs = set()
    for node in gm.graph.nodes:
        if node.op == "get_attr":
            attr = gm
            for part in node.target.split("."):
                attr = getattr(attr, part)
            if isinstance(attr, torch.Tensor):
                # Real-mode captures are just as unsafe as FakeTensor captures.
                # Also reject literal tensor constants: the graph cannot tell
                # them apart from external tensors. Factories such as full/ones
                # emit operators instead and remain supported.
                raise Unsupported(
                    "for_each_tile() body closes over a tensor or creates a "
                    f"literal tensor constant ({name}.{node.target}); pass it "
                    "as an operand (dims=None), or use a tensor factory such as "
                    "torch.full instead of torch.tensor"
                )
            if isinstance(attr, torch.fx.GraphModule):
                _check_combine_graph(attr, f"{name}.{node.target}")
        elif node.op == "output":
            for t in values(node.args[0]):
                if not isinstance(t, torch.Tensor):
                    continue
                st = storage(t)
                if st in inputs or st in outputs:
                    raise Unsupported(
                        f"for_each_tile() body in {name} returns an input, a view "
                        "of one, or outputs sharing storage; return a clone instead"
                    )
                outputs.add(st)
        elif node.op == "call_function" and isinstance(
            node.target, torch._ops.OpOverload
        ):
            for i, arg in enumerate(node.target._schema.arguments):
                if not arg.is_write:
                    continue
                value = (
                    node.args[i] if i < len(node.args) else node.kwargs.get(arg.name)
                )
                if any(
                    isinstance(t, torch.Tensor) and storage(t) in inputs
                    for t in values(value)
                ):
                    raise Unsupported(
                        f"for_each_tile() body in {name} writes to an input in place "
                        f"through {node.target}; write to a new tensor instead"
                    )


def _scan_in_make_fx(combine_fn, init, xs, lifted, reverse):
    """Emit the ``scan`` HOP straight into the active make_fx trace.

    ``scan()`` called outside Dynamo re-enters ``torch.compile``. A
    ``for_each_tile`` reached from an AOT decomposition is exactly that case, and
    every nested level then costs a full Dynamo inline stack (~180 C-recursion
    levels each on CPython 3.12), on top of the outer compile's stack. CPython
    caps the C budget at 800 on s390x, so a GQA SDPA nest raises
    ``RecursionError`` there. Under make_fx, ``scan_op``'s proxy-mode rule traces
    ``combine_fn`` itself, at ~16 levels per nest level, so skip Dynamo.

    Unlike Dynamo, make_fx does not lift closures: a tensor ``combine_fn`` reads
    from an enclosing trace would be baked into the subgraph as a constant. Every
    operand read whole each step is therefore passed in ``lifted`` as an
    ``additional_input``, and ``_check_combine_graph`` rejects a body that still
    closes over a traced tensor.
    """
    leaves_init, spec_init = tree_flatten(init)
    leaves_xs, spec_xs = tree_flatten(xs)
    if reverse:
        leaves_xs = [x.flip(0) for x in leaves_xs]
    num_init, num_xs = len(leaves_init), len(leaves_xs)
    y_spec = []

    def flat_combine_fn(*args):
        carry = tree_unflatten(list(args[:num_init]), spec_init)
        sliced = tree_unflatten(list(args[num_init : num_init + num_xs]), spec_xs)
        next_carry, y = combine_fn(carry, sliced, args[num_init + num_xs :])
        carry_leaves, carry_spec = tree_flatten(next_carry)
        if carry_spec != spec_init:
            raise Unsupported(
                "for_each_tile() next_carry must have the same pytree structure "
                f"as init; got {carry_spec}, expected {spec_init}"
            )
        y_leaves, spec = tree_flatten(y)
        if any(not isinstance(t, torch.Tensor) for t in (*carry_leaves, *y_leaves)):
            raise Unsupported("for_each_tile() carry and output leaves must be Tensors")
        y_spec[:] = [spec]
        return [*carry_leaves, *y_leaves]

    tracer = get_proxy_mode().tracer
    flat_out = scan_op(flat_combine_fn, leaves_init, leaves_xs, tuple(lifted))
    # trace_scan has just appended this node; its first argument is the body graph.
    scan_node = next(n for n in reversed(tracer.graph.nodes) if n.target is scan_op)
    name = scan_node.args[0].target
    _check_combine_graph(getattr(tracer.root, name), name)

    final_carry = tree_unflatten(list(flat_out[:num_init]), spec_init)
    ys = list(flat_out[num_init:])
    if reverse:
        ys = [y.flip(0) for y in ys]
    return final_carry, tree_unflatten(ys, y_spec[0])


# CPython 3.12/3.13 C recursion cap on s390x (10000 on x86).
_S390X_CPYTHON_C_RECURSION_LIMIT = 800

# CPython 3.12/3.13 cap C recursion at 800 on s390x (10000 on x86). Outside Dynamo
# (eager, or an AOT decomposition inside an outer compile), `scan` re-enters
# `torch.compile` once, which inlines each nested level at ~180 C levels, so a deep nest
# exceeds 800 on s390x. Dynamo's C-recursion RAII resets the remaining budget to
# this value at each frame it compiles. Must be > 800. See torch-spyre#4973.
# Measured on s390x (py3.12): worst nest needs 1076, 1200 is the smallest passing
# value; 1800 = 1.5 x 1200.
_S390X_SCAN_C_RECURSION_LIMIT = 1800


def _scan_c_recursion_target(machine: str, py: tuple[int, int]) -> int | None:
    """Return the C-recursion budget for the nested `scan` compile.

    Args:
        machine: `platform.machine()` of the host.
        py: `(major, minor)` of the running interpreter.

    Returns:
        The budget to install, or None where it must stay untouched: off s390x it
        would lower the platform default (and warn), and outside 3.12/3.13 Dynamo's
        C-recursion RAII does not exist.
    """
    if machine != "s390x" or not (3, 12) <= py < (3, 14):
        return None
    return _S390X_SCAN_C_RECURSION_LIMIT


@contextlib.contextmanager
def _fresh_c_recursion_budget():
    """Give the nested `scan` compile its own C-recursion budget on s390x."""
    target = _scan_c_recursion_target(platform.machine(), sys.version_info[:2])
    if target is None:
        yield
        return
    previous = torch._dynamo.get_recursion_limit()  # -1 when unset
    if previous >= target:
        yield
        return
    # `c_recursion_limit` is a process-global C static: compiles running on other
    # threads see this value until it is restored.
    torch._dynamo.set_recursion_limit(target)
    try:
        yield
    finally:
        torch._dynamo.set_recursion_limit(previous)  # -1 restores "unset"


def _tile_size_vector(shape, dim: int, extent: int) -> tuple[int, ...]:
    """The operand's shape with the tiled axis narrowed to `extent`."""
    tile_size = list(shape)
    tile_size[dim] = extent
    return tuple(tile_size)


def _normalize_in_specs(operands, dims, tile_size: int) -> tuple[list[TileSpec], int]:
    """Resolve the per-operand specs and the loop's trip count."""
    if not isinstance(tile_size, int) or isinstance(tile_size, bool) or tile_size <= 0:
        raise ValueError(
            f"for_each_tile() tile_size must be a positive int, got {tile_size!r}"
        )
    if isinstance(dims, list):
        raise TypeError(
            f"for_each_tile() dims must be a tuple, got a list: dims={tuple(dims)!r}"
        )
    per_operand: Sequence[DimSpec] = (
        dims if isinstance(dims, tuple) else (dims,) * len(operands)
    )
    if len(per_operand) != len(operands):
        raise ValueError(
            f"for_each_tile() got {len(per_operand)} dims entries for "
            f"{len(operands)} operands"
        )

    specs: list[TileSpec] = []
    # Every tiled operand is walked by ONE counter, so they must all yield the same
    # number of tiles: x[3, 4] tiled by 2 on dim 1 goes with y[4, 5] tiled by 2 on
    # dim 0, and with a 2-page gather, but not with y[6, 5].
    num_tiles: int | None = None
    num_tiles_of: int | None = None
    # Whether any operand actually narrows by the shared `tile_size`: a plain `int`
    # dims entry does, but Slice carries its own extent and Gather always reads one
    # pool row, so both leave `tile_size` unread. Kind.SLICE alone can't tell these
    # apart -- a Slice entry produces it too -- so this is tracked separately.
    tile_size_used = False

    for k, (o, d) in enumerate(zip(operands, per_operand)):
        if not isinstance(o, torch.Tensor):
            raise ValueError(f"for_each_tile() operand {k} is not a Tensor: {type(o)}")
        if d is None:
            specs.append(TileSpec(Kind.INVARIANT, tile_size=tuple(o.shape)))
            continue
        if isinstance(d, Gather):
            idx = d.index
            if not isinstance(idx, torch.Tensor) or idx.ndim != 1:
                raise ValueError(
                    f"for_each_tile() Gather index for operand {k} must be a 1-D "
                    f"tensor, got {tuple(idx.shape) if isinstance(idx, torch.Tensor) else type(idx)}"
                )
            if idx.dtype not in (torch.int32, torch.int64):
                raise ValueError(
                    f"for_each_tile() Gather index for operand {k} must be int32 or "
                    f"int64, got {idx.dtype}"
                )
            # The frontend will not make the index tensor, e.g., a page table,
            # contiguous itself - it is the responsibility of the user.
            if not idx.is_contiguous():
                raise ValueError(
                    f"for_each_tile() Gather index for operand {k} must be contiguous, "
                    f"got strides {tuple(idx.stride())}; pass index.contiguous()"
                )
            axis = utils.canonicalize_dim(o.ndim, d.axis)
            spec = TileSpec(
                Kind.GATHER,
                axis,
                _tile_size_vector(o.shape, axis, 1),
                idx.shape[0],
                idx,
            )
        elif isinstance(d, int) and not isinstance(d, bool):
            tile_size_used = True
            axis = utils.canonicalize_dim(o.ndim, d)
            length = o.shape[axis]
            if length % tile_size != 0:
                raise ValueError(
                    f"for_each_tile() operand {k} has size {length} along dim {d}, "
                    f"which is not a multiple of tile_size={tile_size} (ragged tiles "
                    f"are not supported)"
                )
            # Also state it as a fact. The check above guards it, but recording
            # Mod(length, tile_size) in the shape env is what lets the
            # simplifier fold tile_size * (length // tile_size) back to length
            # when the length is symbolic. A SymInt passes isinstance(length,
            # int), so this must not be guarded by it.
            torch._check(length % tile_size == 0)
            spec = TileSpec(
                Kind.SLICE,
                axis,
                _tile_size_vector(o.shape, axis, tile_size),
                length // tile_size,
            )
        elif isinstance(d, Slice):
            bad_extent = (
                not isinstance(d.extent, int)
                or isinstance(d.extent, bool)
                or d.extent <= 0
            )
            if bad_extent:
                raise ValueError(
                    f"for_each_tile() Slice extent for operand {k} must be a "
                    f"positive int, got {d.extent!r}"
                )
            axis = utils.canonicalize_dim(o.ndim, d.dim)
            length = o.shape[axis]
            if length % d.extent != 0:
                raise ValueError(
                    f"for_each_tile() operand {k} has size {length} along dim "
                    f"{d.dim}, which is not a multiple of Slice extent={d.extent} "
                    f"(ragged tiles are not supported)"
                )
            # Same reasoning as the plain-int branch above: record it as a fact so
            # the simplifier can fold extent * (length // extent) back to length for
            # a symbolic length too.
            torch._check(length % d.extent == 0)
            spec = TileSpec(
                Kind.SLICE,
                axis,
                _tile_size_vector(o.shape, axis, d.extent),
                length // d.extent,
            )
        else:
            raise ValueError(
                f"for_each_tile() dims entry {k} must be an int, None, Gather or "
                f"Slice, got {d!r}"
            )

        if num_tiles is None:
            num_tiles, num_tiles_of = spec.num_tiles, k
        elif spec.num_tiles != num_tiles:
            raise ValueError(
                f"for_each_tile() operands must yield the same number of tiles: "
                f"operand {num_tiles_of} yields {num_tiles}, operand {k} yields "
                f"{spec.num_tiles}"
            )
        specs.append(spec)

    if num_tiles is None:
        raise ValueError(
            "for_each_tile() needs at least one sliced or gathered operand; a "
            "counter-only loop cannot be traced (see torch-spyre#3965, I1)"
        )
    # With no plain-int dims entry nothing reads tile_size: a gathered step takes one
    # pool row and a Slice entry carries its own extent, so the trip count comes from
    # the index table or the extent instead. Silently ignoring the argument would let
    # a wrong one look right.
    if tile_size != 1 and not tile_size_used:
        raise ValueError(
            f"for_each_tile() got tile_size={tile_size} but no operand has a plain "
            f"int dims entry; a gathered step takes one pool row and a Slice entry "
            f"carries its own extent, so neither reads tile_size and it must be 1"
        )
    return specs, num_tiles


def _normalize_out(out, out_dim, num_tiles) -> _OutSpec:
    """Validate the caller's destination before the loop is traced.

    Everything that does not depend on the body's tile is checked here, so that a
    mistake raises a plain error instead of failing inside the traced body.
    """
    leaves_with_path, _ = tree_flatten_with_path(out)
    if not leaves_with_path or any(
        not isinstance(t, torch.Tensor) for _, t in leaves_with_path
    ):
        raise ValueError(
            "for_each_tile() out must be a tensor or a non-empty pytree of tensors"
        )
    index = None
    if isinstance(out_dim, Gather):
        index = out_dim.index
        if not isinstance(index, torch.Tensor) or index.ndim not in (1, 2):
            shape = tuple(index.shape) if isinstance(index, torch.Tensor) else None
            raise ValueError(
                "for_each_tile() out_dim=Gather index must be a [trip count] or "
                f"[trip count, rows] tensor, got {shape or type(index)}"
            )
        if index.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                "for_each_tile() out_dim=Gather index must be int32 or int64, got "
                f"{index.dtype}"
            )
        if not index.is_contiguous():
            raise ValueError(
                "for_each_tile() out_dim=Gather index must be contiguous, got "
                f"strides {tuple(index.stride())}; pass index.contiguous()"
            )
        if index.shape[0] != num_tiles:
            raise ValueError(
                f"for_each_tile() out_dim=Gather index has {index.shape[0]} rows "
                f"for {num_tiles} tiles"
            )
        axis = out_dim.axis
    elif isinstance(out_dim, int) and not isinstance(out_dim, bool):
        axis = out_dim
    else:
        raise ValueError(
            "for_each_tile() out= needs out_dim=, an int axis the tiles are laid "
            f"along or a Gather(axis, index) to scatter them, got out_dim={out_dim!r}"
        )

    dims = []
    for path, leaf in leaves_with_path:
        try:
            dim = utils.canonicalize_dim(leaf.ndim, axis, wrap_scalar=False)
        except IndexError as exc:
            raise IndexError(
                f"for_each_tile() out_dim={out_dim} is invalid for out"
                f"{keystr(path)} of rank {leaf.ndim}: {exc}"
            ) from exc
        dims.append(dim)
    return _OutSpec(tuple(t for _, t in leaves_with_path), tuple(dims), index)


def _check_gather_rows(index: torch.Tensor, size: int, what: str) -> None:
    """Raise if an eager call's Gather index names a row outside `[0, size)`.

    A compiled Spyre kernel does not check indirect indices, so there such a row
    reads or writes out of bounds. An eager call checks here, on the host.
    """
    if index.numel() == 0 or is_fake(index):
        return
    rows = index.detach().cpu()
    bad = rows[(rows < 0) | (rows >= size)]
    if bad.numel():
        raise IndexError(
            f"for_each_tile() {what} names row {int(bad[0])}, outside the {size} "
            "rows along its axis"
        )


def _write_out_tiles(
    spec: _OutSpec, targets, y, step, dest_rows, num_tiles, reverse
) -> None:
    """Write one step's output tiles into the caller's destinations, in place.

    `targets` are the `out` leaves as the body sees them (lifted operands). With
    out_dim=Gather, `dest_rows` is this step's row of the index, the destination
    rows its tiles are written to. With out_dim=int it is `None`: step `i` writes a
    tile of extent `e` at `[i*e, (i+1)*e)` along the dim, so the leaf must be at
    least `num_tiles * e` long there, and anything past that is left alone. That
    is checked by the write itself (and on Spyre when the loop is lowered): a check
    here would make the body take the trip count as an input.

    Each write is one `index_copy_` on the target itself: through a `narrow` or
    `unflatten` of it, Inductor would copy the destination on every step. Nor may a
    tensor in the body have the trip count as a size: tracing the body checks each
    tensor's contiguity, which guards that size on != 1, and a trip count of 1 then
    compiles a second graph.
    """
    tiles = tree_leaves(y)
    if len(tiles) != len(targets):
        raise ValueError(
            f"for_each_tile() out has {len(targets)} leaves but the body returns "
            f"{len(tiles)} output tiles"
        )
    for k, (target, tile, dim) in enumerate(zip(targets, tiles, spec.dims)):
        if not isinstance(tile, torch.Tensor):
            raise ValueError(
                f"for_each_tile() output tile {k} is not a Tensor: {type(tile)}"
            )
        if tile.dtype != target.dtype:
            raise ValueError(
                f"for_each_tile() output tile {k} has dtype {tile.dtype} but out "
                f"leaf {k} has dtype {target.dtype}"
            )
        if dest_rows is None:
            extent = tile.shape[dim] if tile.ndim == target.ndim else 1
            # Under reverse=True step k visits tile n-1-k.
            first = (num_tiles - 1 - step if reverse else step) * extent
            pos = first.reshape(1) + torch.arange(extent, device=step.device)
        else:
            pos = dest_rows.reshape(-1)
        expected = _tile_size_vector(target.shape, dim, pos.shape[0])
        if tuple(tile.shape) != expected:
            raise ValueError(
                f"for_each_tile() output tile {k} has shape {tuple(tile.shape)}, but "
                f"out leaf {k} takes tiles of shape {expected}"
            )
        target.index_copy_(dim, pos, tile)


def _movedim(t: torch.Tensor, src: int, dst: int) -> torch.Tensor:
    """Mode the tile dimension to the right place.

    Moving the tiled axis is a pure stride permutation, i.e. a view, so it should
    never materialize any copies.
    """
    return t if src == dst else torch.movedim(t, src, dst)


def _xs_leaf(operand: torch.Tensor, spec: TileSpec) -> torch.Tensor:
    """The scan `xs` leaf for one operand: [num_tiles, ...], scanned along dim 0."""
    if spec.kind is Kind.GATHER:
        if spec.index is None:
            raise AssertionError("GATHER spec without an index table")
        return spec.index
    moved = _movedim(operand, spec.dim, 0)
    # Trim to a whole number of tiles, then split. Both are views, so nothing
    # copies, and for a concrete length the trim drops nothing.
    #
    # The trim is what keeps the extent a literal when the length is symbolic:
    # given S a view cannot prove (S // G) * G == S and re-derives the extent as
    # S // (S // G), which is 100 at S=100. Given G * (S // G) the trailing
    # factor cancels by gcd to the literal G.
    #
    # `torch.unflatten`, not `Tensor.unflatten`: the method has a Python body
    # (`return super().unflatten(...)`, torch/_tensor.py) that dynamo normally
    # never reaches. Under an active `torch.device` mode -- vLLM runs its model
    # inside one -- DeviceContext.__torch_function__ re-dispatches into that body
    # and dynamo cannot trace the `super()` call. The free function has no body.
    #
    # Traced, the trim is one aten.slice.Tensor over the whole length, so the FX
    # graph does differ. Inductor's slice lowering returns the input itself for
    # it (start 0, step 1, the size provably within the end), so no kernel or
    # view is emitted.
    tiles = spec.num_tiles
    trimmed = moved.narrow(0, 0, tiles * spec.extent)
    return torch.unflatten(trimmed, 0, (tiles, spec.extent))


def _same_xs_leaf(o: torch.Tensor, s: TileSpec, o2: torch.Tensor, s2: TileSpec) -> bool:
    """Whether two operands step through the same xs leaf.

    Gather operands step through their index table, whatever pool each reads.
    Sliced operands share a leaf when they are the same tensor, tiled along the
    same dim with the same extent. Two views of one tensor do not count: they are
    different leaves, even on one buffer.
    """
    if s.kind is Kind.GATHER or s2.kind is Kind.GATHER:
        return s.kind is s2.kind and s.index is s2.index
    return o is o2 and s.dim == s2.dim and s.extent == s2.extent


def _is_out_index_leaf(out_index: torch.Tensor, o: torch.Tensor, s: TileSpec) -> bool:
    """Whether an operand's xs leaf steps through `out_index`, one row per step."""
    if s.kind is Kind.GATHER:
        return s.index is out_index
    return o is out_index and s.dim == 0 and s.extent == 1


def _tile(operand: torch.Tensor, spec: TileSpec, sliced: torch.Tensor) -> torch.Tensor:
    """Turn scan's step slice of the xs leaf back into the operand's own layout."""
    if spec.kind is Kind.GATHER:
        tile = operand.index_select(spec.dim, sliced.reshape(1))
    else:
        tile = _movedim(sliced, 0, spec.dim)
    return torch.ops.spyre.tile_dim_marker(tile, spec.dim)


def _step_counter(like: torch.Tensor) -> torch.Tensor:
    """The int64 scalar `scan` carry both modes use when the caller supplies none."""
    return torch.zeros((), dtype=torch.int64, device=like.device)


# The most axes a fold copy may have. Spyre's identity op, which the copy lowers
# to, takes at most six dimensions; a seventh fails with "Not enough dimensions"
# (#6726).
_MAX_FOLD_COPY_RANK = 6


def _stacked_to_full(ys: torch.Tensor, dim: int) -> torch.Tensor:
    """Fold scan's leading step axis into the tiled output axis.

    `ys` is [num_tiles, *tile_size]; the result is `tile_size` with `dim` grown to
    `num_tiles * extent`. For dim == 0 this is a view, (4, 2, 6) -> (8, 6) on the same
    storage, since the flatten merges two contiguous leading axes. For dim != 0 the
    flatten crosses the moved axis, which strides cannot express, so it copies the whole
    output ((3, 8, 2) -> (8, 6)). Avoiding this copy requires destination-aware
    lowering that writes tile i into its final slice, separately for each output leaf.

    For dim == 0 this folds with `as_strided` rather than `flatten`. Both give
    the identical tensor, but on a symbolic leading extent `flatten` (and
    `reshape`, and `view`) walk the dims and add `Ne(count, 1)`, which splits the
    compiled artifact at a single tile. `as_strided` does not.

    That removes one source of the split, not the split itself: torch's own
    tensor-metadata extraction evaluates the same predicate eagerly further down,
    so a single-tile call still compiles separately.
    """
    # as_strided takes the strides on trust, so only take it when the leading
    # axes are PROVABLY contiguous. statically_known_true so the test itself
    # installs no guard. Otherwise flatten: slower to specialise, never wrong.
    # as_strided keeps the storage offset, and a fold that only merges the two
    # leading axes is an ordinary view, so eager and autograd see the same
    # tensor either way.
    if dim == 0:
        if statically_known_true(ys.stride(0) == ys.size(1) * ys.stride(1)):
            folded = (ys.size(0) * ys.size(1), *ys.shape[2:])
            return ys.as_strided(folded, ys.stride()[1:])
        # Eager only: a logger call while Dynamo traces is a graph break, which a
        # fullgraph compile turns into an error. A traced fold of scan's stacked
        # output always has provably contiguous leading axes, so the traced path
        # does not reach this branch for an output for_each_tile builds itself.
        if not torch.compiler.is_dynamo_compiling():
            logger.debug(
                "for_each_tile output fold: leading axes of shape %s, strides %s "
                "are not provably contiguous, folding with flatten",
                tuple(ys.shape),
                tuple(ys.stride()),
            )
    # The merge needs ys contiguous: only then are its reshapes views. scan's
    # stacked output always is; anything else keeps the plain spelling, since a
    # reshape would copy it at full rank before the merge could help.
    if ys.ndim <= _MAX_FOLD_COPY_RANK or not _provably_contiguous(ys):
        return _movedim(ys, 0, dim).flatten(dim, dim + 1)
    return _fold_copy_low_rank(ys, dim)


def _provably_contiguous(t: torch.Tensor) -> bool:
    """Whether ``t``'s strides are provably row-major, installing no guard.

    An axis of extent one never advances, so its stride is not checked.
    """
    expected = utils.make_contiguous_strides_for(t.shape)
    return all(
        statically_known_true(size == 1) or statically_known_true(st == ex)
        for size, st, ex in zip(t.shape, t.stride(), expected)
    )


def _fold_copy_low_rank(ys: torch.Tensor, dim: int) -> torch.Tensor:
    """``_stacked_to_full`` for a fold copy that would have too many axes.

    The fold moves only the step axis: the tile axes before ``dim`` keep their
    order and stay adjacent, and so do the ones after it. Each group is merged
    into one axis, the step axis moved next to ``dim`` and folded into it, and the
    groups split again, so the copy is written over at most five axes and the
    result is the same tensor. Codegen can split a merged group again where the
    stacked buffer's device layout keeps its axes apart (the #6726 copy comes out
    with six), which still fits. ``ys`` is contiguous (``_stacked_to_full``
    checks), so the merges and the split are views and the copy is the only
    kernel, as in the unmerged fold. The last axis (the stick axis) is never
    merged, so the copy needs no restickify.
    """
    steps, tile = ys.shape[0], ys.shape[1:]
    before, extent, after = tile[:dim], tile[dim], tile[dim + 1 :]
    inner = after[:-1]
    merged = [steps, _numel(before), extent]
    if after:
        if inner:
            merged.append(_numel(inner))
        merged.append(after[-1])
    folded = ys.reshape(merged).movedim(0, 1).flatten(1, 2)
    return folded.reshape(*before, steps * extent, *after)


def _numel(sizes) -> "int | torch.SymInt":
    total = 1
    for s in sizes:
        total = total * s
    return total


_ROWS_KEY_PREFIX = "for_each_tile rows of a tile of shape "


def _rows_key(shape) -> str:
    """The dict key a tile stacked as its rows travels under: its shape, spelled."""
    return _ROWS_KEY_PREFIX + "x".join(str(int(s)) for s in shape)


def _shape_of_rows_key(key: str) -> tuple[int, ...]:
    return tuple(int(s) for s in key[len(_ROWS_KEY_PREFIX) :].split("x"))


def _is_rows(v) -> bool:
    """Whether `v` is a tile stacked as its rows, as `_rows_key` wraps it."""
    return (
        isinstance(v, dict)
        and len(v) == 1
        and isinstance(next(iter(v)), str)
        and next(iter(v)).startswith(_ROWS_KEY_PREFIX)
    )


def _rows_to_tiles(rows: torch.Tensor, tile_shape: tuple[int, ...]) -> torch.Tensor:
    """Give tiles stacked as their contiguous rows their own shape back.

    `rows` is [num_tiles * R, C], each tile's elements in order, and `tile_shape`
    one tile's shape, whose elements number R * C. The result is
    [num_tiles * tile_shape[0], *tile_shape[1:]], the tiles stacked along dim 0.

    It folds with `as_strided` for the reason `_stacked_to_full` does: on a
    symbolic leading extent `reshape` and `view` add `Ne(count, 1)`. The strides
    are the contiguous ones of `tile_shape`, which hold because `rows` is
    contiguous, checked without installing a guard.

    The result is a view, so a second compiled function cannot loop over it yet
    (#7279), and a second loop over its tile axis in the same graph fails (#7284).
    """
    strides = [1] * len(tile_shape)
    for d in range(len(tile_shape) - 2, -1, -1):
        strides[d] = strides[d + 1] * tile_shape[d + 1]
    folded = (rows.size(0) // math.prod(tile_shape[1:-1]), *tile_shape[1:])
    if statically_known_true(rows.stride(0) == rows.size(1)) and statically_known_true(
        rows.stride(1) == 1
    ):
        return rows.as_strided(folded, strides)
    return rows.reshape(folded)


def _zero_tile_walk(init, out_dim, out):
    """``for_each_tile`` over a static count of zero tiles: no loop to run.

    Decided at trace time, so nothing reaches the device, whose loop always runs a
    first trip. The carry is a copy of ``init`` (a scan's carry never aliases its
    init), and an ``out=`` destination is returned as it is. Stacked output tiles
    (``out_dim`` without ``out``) have no tile to take a shape from, and are refused.
    """
    if out_dim is not None and out is None:
        raise ValueError(
            "for_each_tile() over zero tiles has no output tile to stack along "
            "out_dim; pass the destination as out= (returned unchanged), or carry "
            "the result through init="
        )
    carry = None if init is None else tree_map(torch.clone, init)
    return carry, out


def for_each_tile(
    body,
    operands,
    *,
    dims,
    tile_size: int,
    init=None,
    out_dim=None,
    out=None,
    reverse: bool = False,
    active_count=None,
):
    """Run `body` once per tile over a co-indexed tiling of `operands`.

    Args:
        body: ``(carry, tiles) -> (next_carry, out_tile)``. ``tiles`` arrives in
            operand order, each operand already reduced to its per-step tile.
            ``next_carry`` is ignored in map mode (``init=None``) and ``out_tile``
            in reduction mode (``out_dim=None``). Same restriction as ``scan``:
            the body may not alias input to output or output to output.
        operands: flat sequence of every input -- sliced, gathered and invariant.
        dims: per-operand tile spec as a tuple, or a single spec broadcast to all of
            them. ``int d`` slices the operand into ``tile_size``-wide contiguous views
            along ``d``, ``tile_size`` shared by every such entry; ``None`` passes it
            whole every step; ``Gather(axis, index)`` takes one pool row per step
            (see ``out`` for how its index values are checked);
            ``Slice(dim, extent)`` is the same contiguous slicing as ``int d``, but
            with its own ``extent`` instead of sharing ``tile_size`` -- for an operand
            that needs a different per-trip width than the rest, e.g. one row of a
            per-step scale/lookup table alongside operands tiled much wider.
        tile_size: the tile's size along each tiled axis for every plain ``int d`` dims
            entry. The loop's trip count is derived: ``shape[dim] // tile_size`` per
            such sliced operand, ``shape[dim] // extent`` per ``Slice``, ``len(index)``
            per gathered one. All of them must agree. A static count of zero runs no
            loop at all: the carry is a copy of ``init`` and ``out`` is left as it is
            (see ``_zero_tile_walk``). A count that is zero only at run time is not
            supported (see ``active_count``).
        init: carry init (tensor or pytree of tensors); ``None`` means no carry.
        out_dim: ``int d`` lays step ``i``'s tile at ``narrow(d, i*extent, extent)``
            of each returned output leaf, or of ``out``. Output tiles may be a
            tensor or a pytree of tensors. ``None`` means the body emits no tile.
            With ``out``, ``out_dim`` may also be ``Gather(axis, index)``: step
            ``i``'s tile is then written at the rows ``index[i]`` names along
            ``axis``, where ``index`` is ``[trip count]`` (one row per step) or
            ``[trip count, rows]`` (``rows`` rows per step). A row named more than
            once is written once per mention, in no defined order, so it is well
            defined only if every such write carries the same value.
        out: the caller's destination for the output tiles, a tensor or a pytree of
            tensors whose leaves match the body's output tiles in flattened order.
            Each step writes its tiles into it in place, so no stacked or folded
            output is materialized, and ``out`` itself is returned. Each leaf has
            the tile's shape except along ``out_dim``. For ``int d`` it is at least
            ``trip count * extent`` long, and anything past that is left alone; for
            ``Gather``, it must hold every row the index names.
            An eager call checks that, for this index and for an input
            ``Gather``'s, and raises ``IndexError``. A compiled graph does not on
            Spyre: there an out-of-range row reads or writes out of bounds, so
            check the index before uploading it. The leaves must not share storage
            with an operand or with each other. Requires grad mode to be disabled,
            and is not supported in a decomposition (see the tracing contract). On
            Spyre, ``out_dim=int`` does not support ``reverse``.
            ``None`` (the default) returns a new output tensor instead.
        reverse: visit tiles high to low. The output still lands in natural order.
        active_count: a device tensor whose first value (FP32, a whole number)
            is how many tiles actually run, read on the device right before the
            loop: on Spyre the loop stops after that many trips (at least one,
            at most the static trip count: the device loop runs its first trip
            before it tests the count, so a count of zero still runs one). The loop is still written for the
            static trip count, which is what runs on CPU, so trips past the
            count must be harmless there (a pad row read, a sink row written).
            Needs a static trip count and ``reverse=False``, and with ``out``,
            ``out_dim=Gather``: an int ``out_dim`` writes those trips' tiles into
            ``out`` on CPU, where Spyre leaves it alone. The count must be
            written on the device in the same kernel as the loop: a count passed
            straight from the host is a kernel input, which is not supported yet,
            so compute it with one device op (``active_count=cnt.abs()``).

    Returns:
        ``(final_carry, out)``, either of which is ``None`` for the unused mode.
        With ``out=``, the second element is the caller's ``out``.

    Tracing contract:
        In a decomposition (under make_fx, outside Dynamo), tensor dependencies
        must be explicit operands, using ``dims=None`` for invariants. Captured
        tensors, including module parameters and literal ``torch.tensor`` constants,
        are rejected; construct constants before the loop and pass them in, or use
        factories such as ``torch.full`` inside the body. Python scalar constants
        are specialized at trace time. Derive symbolic sizes from the body inputs.

        The carry must retain init's pytree structure and tensor metadata. Inputs
        to the scan may share storage but may not be written; outputs must not
        alias them or each other. Checks include views, keyword ``out=`` writes,
        tensor-list writes, and nested body graphs. Fresh local temporaries may be
        mutated. All used carry/output leaves must be tensors.

        The body must be a pure tensor computation. Arbitrary Python side effects
        (e.g. changing a counter, list or object attribute) are NOT checked or
        replayed per iteration by make_fx, and can silently change results. Use a
        tensor carry for evolving state, and tensor operations for runtime control
        flow. These graph checks also rely on operators declaring accurate schemas.

        ``out=`` is rejected in a decomposition. There the scan is emitted below
        functionalization, so its in-place write into ``out`` would be an
        undeclared side effect of the graph. Return the result instead, or carry
        the destination and update it with a functional ``index_copy``.
    """
    operands = tuple(operands)
    # A for_each_tile introduced by an AOT decomposition inherits the existing
    # FakeTensorMode instead of passing through Dynamo's scalar-capture setup.
    # Inductor's scan-to-while-loop pass calls item() on its scalar induction
    # variable while tracing, so permit scalar outputs on that mode. The mode is
    # local to the active compilation; direct user HOPs already get this setting
    # from fullgraph capture.
    if not torch.compiler.is_dynamo_compiling():
        fake_mode = torch._guards.detect_fake_mode(operands)
        if fake_mode is not None:
            fake_mode.allow_scalar_outputs = True
    specs, num_tiles = _normalize_in_specs(operands, dims, tile_size)
    if not isinstance(reverse, bool):
        raise TypeError("for_each_tile() reverse must be a bool")
    if active_count is not None:
        if not isinstance(active_count, torch.Tensor):
            raise TypeError("for_each_tile() active_count must be a tensor")
        if active_count.dtype != torch.float32:
            raise TypeError(
                "for_each_tile() active_count must be float32 (the device reads "
                f"one FP32 value), got {active_count.dtype}"
            )
        if active_count.device != operands[0].device:
            raise ValueError(
                "for_each_tile() active_count must be on the operands' device "
                f"({operands[0].device}), got {active_count.device}"
            )
        if any(
            o is active_count and s.kind is not Kind.INVARIANT
            for o, s in zip(operands, specs)
        ):
            raise ValueError(
                "for_each_tile() active_count is also an operand this loop tiles; "
                "the count must be read whole, not one tile per trip"
            )
        if reverse:
            raise ValueError(
                "for_each_tile() active_count runs the first tiles only, which "
                "reverse=True would not"
            )
        if (
            out is not None
            and isinstance(out_dim, int)
            and not isinstance(out_dim, bool)
        ):
            raise ValueError(
                "for_each_tile() active_count with out= and an int out_dim would "
                "write past the count on CPU; use out_dim=Gather with a sink row"
            )
        if not isinstance(num_tiles, int):
            raise ValueError(
                "for_each_tile() active_count needs a static trip count, got "
                f"{num_tiles}"
            )
    if init is not None and (
        not tree_leaves(init)
        or any(not isinstance(t, torch.Tensor) for t in tree_leaves(init))
    ):
        raise ValueError("for_each_tile() init must be a non-empty pytree of Tensors")

    if isinstance(out_dim, Gather) and out is None:
        raise ValueError(
            "for_each_tile() out_dim=Gather scatters the output tiles into a "
            "destination; pass that destination as out="
        )
    if init is None and out_dim is None:
        raise ValueError("for_each_tile() needs init= (reduction) or out_dim= (map)")

    in_decomposition = (
        not torch.compiler.is_dynamo_compiling() and get_proxy_mode() is not None
    )
    out_spec = None
    if out is not None:
        if in_decomposition:
            raise Unsupported(
                "for_each_tile(out=...) writes the caller's tensor in place, but a "
                "for_each_tile traced from a decomposition (under make_fx) bypasses "
                "functionalization, so the write would be an undeclared side effect; "
                "return the result instead, or carry the destination and update it "
                "with a functional index_copy"
            )
        if torch.is_grad_enabled():
            raise RuntimeError(
                "for_each_tile() out= writes the caller's tensor in place, which "
                "scan supports only with grad mode disabled; wrap the call in "
                "torch.no_grad() or torch.inference_mode()"
            )
        out_spec = _normalize_out(out, out_dim, num_tiles)

    if not torch.compiler.is_dynamo_compiling() and not in_decomposition:
        for k, (o, s) in enumerate(zip(operands, specs)):
            if s.kind is Kind.GATHER:
                _check_gather_rows(s.index, o.shape[s.dim], f"dims[{k}]=Gather index")
        if out_spec is not None and out_spec.index is not None:
            rows = min(t.shape[d] for t, d in zip(out_spec.leaves, out_spec.dims))
            _check_gather_rows(out_spec.index, rows, "out_dim=Gather index")

    # TODO(#6996): also run no trip for a count that is zero only at run time.
    if isinstance(num_tiles, int) and num_tiles == 0:
        return _zero_tile_walk(init, out_dim, out)

    map_mode = init is None
    out_index = out_spec.index if out_spec is not None else None
    if out_index is not None and not torch.compiler.is_dynamo_compiling():
        # Eager index_copy_ takes only int64; a traced graph keeps int32.
        out_index = out_index.to(torch.int64)
    if map_mode:
        # scan requires a carry, so map mode (aka using `for_each_tile` similar to `map`)
        # carries the tile counter instead.
        ref = next(o for o, s in zip(operands, specs) if s.kind is not Kind.INVARIANT)
        scan_init = _step_counter(ref)
        if out_spec is not None:
            # WORKAROUND (see below): with out= the body returns no per-step
            # output, which would leave the counter as the only flat output, so
            # carry a second scalar. It starts at one rather than zero so the two
            # initial values are not CSE'd into one buffer.
            scan_init = (
                scan_init,
                torch.ones((), dtype=torch.int64, device=ref.device),
            )
    else:
        scan_init = init

    # WORKAROUND: A `scan` whose TOTAL flat output is a single tensor does not lower: Inductor's
    # pattern matcher cannot tell a packed one-element return from a 1:1 replacement and
    # leaves the node's `getitem` users on the replacement value, so lowering hits
    # `<built-in function getitem> is not an OpOverload`.
    # A reduction level with one carry leaf and no per-step output is exactly that
    # shape, so it carries a step counter beside its accumulator to make the count two.
    # An extra CARRY leaf, not an extra `ys` leaf: the counter is a scalar the body
    # increments, whereas a padded per-step output costs a stacked buffer for the whole
    # trip count and an `aten.copy_` in the innermost body graph.
    # Fixed upstream by https://github.com/pytorch/pytorch/pull/197832 (torch 2.15):
    # TestSingleFlatOutputScanProbe in tests/inductor/test_for_each_tile.py XPASSes
    # then. Remove the counter where it only pads, and map mode's second scalar.
    #
    # With out= and an int out_dim, a reduction level carries the counter too: it is
    # the position step i writes its tile at.
    init_leaves = [] if map_mode else tree_leaves(init)
    emits_ys = out_dim is not None and out_spec is None
    writes_at_counter = out_spec is not None and out_spec.index is None
    count_mode = not map_mode and (
        writes_at_counter or (not emits_ys and len(init_leaves) == 1)
    )
    if count_mode:
        scan_init = (_step_counter(init_leaves[0]), init)

    leaf_ops = [(o, s) for o, s in zip(operands, specs) if s.kind is not Kind.INVARIANT]
    # The same tensor passed twice gives the loop two inputs on one buffer, and
    # torch then copies one of them in full before the loop: wasted work, and on
    # Spyre an error when the trip count is declared with dynamic=. So each xs leaf
    # goes to the loop once, and `xs_of[j]` is where leaf operand j finds its slices.
    unique_ops: list[tuple[torch.Tensor, TileSpec]] = []
    xs_of: list[int] = []
    for o, s in leaf_ops:
        seen = next(
            (k for k, (o2, s2) in enumerate(unique_ops) if _same_xs_leaf(o, s, o2, s2)),
            None,
        )
        if seen is None:
            seen = len(unique_ops)
            unique_ops.append((o, s))
        xs_of.append(seen)
    xs = tuple(_xs_leaf(o, s) for o, s in unique_ops)
    # For the same reason, if an operand already steps through the out index one
    # row per step, reuse its slices instead of passing the index to the loop again.
    out_index_leaf = None
    if out_index is not None:
        out_index_leaf = next(
            (
                xs_of[j]
                for j, (o, s) in enumerate(leaf_ops)
                if _is_out_index_leaf(out_index, o, s)
            ),
            None,
        )
        if out_index_leaf is None:
            out_index_leaf = len(xs)
            xs = (*xs, out_index)

    # Operands every step reads whole: invariants, and the pools Gather rows index.
    lifted_idx = [i for i, s in enumerate(specs) if s.kind is not Kind.SLICE]

    # Under a declared trip count, a stacked output tile whose leading axis is not
    # the tile's rows (a view such as unsqueeze(0) or reshape(-1, 512, 768), or a
    # head split) would stack along a new axis. Its device layout puts that axis
    # just above the stick, so it advances by less than one tile per trip, and the
    # bundle refuses a symbolic step it cannot divide (#6613). Such a tile is
    # stacked as its contiguous rows instead and given its shape back after the
    # loop, which is a view of the same storage. The body cannot record that shape
    # anywhere (scan refuses a side effect in its body), so the tile travels as a
    # one-entry dict whose key spells it (`_rows_key`).
    row_extents = {s.extent for s in specs if s.kind is Kind.SLICE}
    stacks_rows = (
        emits_ys
        and isinstance(out_dim, int)
        and not isinstance(out_dim, bool)
        and any(
            not has_static_value(o.shape[s.dim])
            for o, s in zip(operands, specs)
            if s.kind is Kind.SLICE
        )
    )

    # TODO(#7535): remove this path if the stacked output is laid out with the
    # tile axis outermost.
    def _as_rows(t):
        if (
            t.ndim < 3
            or utils.canonicalize_dim(t.ndim, out_dim, wrap_scalar=False) != 0
            # Compared by value only: a leading extent that equals a tile size by
            # coincidence keeps the old path and its refusal, never wrong values.
            or t.shape[0] in row_extents
            or not all(has_static_value(s) for s in t.shape)
        ):
            return t
        return {_rows_key(t.shape): t.contiguous().reshape(-1, t.shape[-1])}

    def combine_fn(carry, sliced, lifted):
        # In map mode, the step counter is the whole carry (with out=, its first
        # leaf).
        step = None
        if count_mode:
            step, carry = carry
        elif map_mode:
            pad = None
            if out_spec is not None:
                carry, pad = carry
            step, carry = carry, None
        whole = dict(zip(lifted_idx, lifted[: len(lifted_idx)]))
        # A sliced operand passed again gets the tile already made for its leaf, so
        # the body sees one tensor at both positions. A gathered one reads its own
        # pool, so it gets its own tile from the shared index row.
        made: dict[int, torch.Tensor] = {}
        leaf = iter(xs_of)
        tiles_list = []
        for i, (o, s) in enumerate(zip(operands, specs)):
            if s.kind is Kind.INVARIANT:
                tiles_list.append(whole[i])
                continue
            k = next(leaf)
            if s.kind is Kind.GATHER:
                tiles_list.append(_tile(whole[i], s, sliced[k]))
                continue
            if k not in made:
                made[k] = _tile(o, s, sliced[k])
            tiles_list.append(made[k])
        tiles = tuple(tiles_list)
        if active_count is not None:
            # The count is lifted last; the marker ties it to this loop.
            torch.ops.spyre.active_count_marker(lifted[-1], num_tiles)
        next_carry, y = body(carry, tiles)
        if out_spec is not None:
            out_leaves = lifted[
                len(lifted_idx) : len(lifted_idx) + len(out_spec.leaves)
            ]
            dest_rows = None if out_index_leaf is None else sliced[out_index_leaf]
            _write_out_tiles(
                out_spec, out_leaves, y, step, dest_rows, num_tiles, reverse
            )
        if map_mode:
            next_carry = step + 1 if pad is None else (step + 1, pad + 1)
        elif count_mode:
            next_carry = (step + 1, next_carry)
        # A body output that already looks like a stacked-rows marker would be
        # reshaped after the loop as if this module had made it. scan takes only
        # constant dict keys, so the marker cannot be a private key type; refuse
        # the collision instead.
        if emits_ys and any(_is_rows(v) for v in tree_leaves(y, is_leaf=_is_rows)):
            raise ValueError(
                "for_each_tile() body output has a one-entry dict whose key starts "
                f"with {_ROWS_KEY_PREFIX!r}; that key is reserved, use another one"
            )
        if stacks_rows:
            y = tree_map(_as_rows, y)
        return next_carry, (y if emits_ys else ())

    # The out= destinations come last, after the operands read whole.
    lifted = [operands[i] for i in lifted_idx]
    if out_spec is not None:
        lifted += out_spec.leaves
    if active_count is not None:
        lifted.append(active_count)
    if in_decomposition:
        # Reached from an AOT decomposition: trace the HOP without Dynamo.
        final_carry, ys = _scan_in_make_fx(combine_fn, scan_init, xs, lifted, reverse)
    else:
        # specialize_float: a Python float closed over by the body
        # is generalized to a SymFloat and scan_op's validate_subgraph_args_types
        # currently only accepts Tensor, int, SymInt.
        # Note: This is currently a shortcoming of `scan`,
        # but shouldn't be any concern for Spyre.
        with contextlib.ExitStack() as ctx:
            if not torch.compiler.is_dynamo_compiling():
                ctx.enter_context(torch._dynamo.config.patch(specialize_float=True))
                ctx.enter_context(_fresh_c_recursion_budget())
            final_carry, ys = scan(
                lambda carry, sliced: combine_fn(carry, sliced, lifted),
                scan_init,
                xs,
                dim=0,
                reverse=reverse,
            )

    if count_mode:
        _, final_carry = final_carry

    if out is not None:
        return (None if map_mode else final_carry), out
    if out_dim is None:
        return (None if map_mode else final_carry), None

    def stack_output(path, y):
        if _is_rows(y):
            ((key, rows),) = y.items()
            return _rows_to_tiles(_stacked_to_full(rows, 0), _shape_of_rows_key(key))
        rank = y.ndim - 1  # scan adds the leading step axis.
        try:
            dim = utils.canonicalize_dim(rank, out_dim, wrap_scalar=False)
        except IndexError as exc:
            raise IndexError(
                f"for_each_tile() out_dim={out_dim} is invalid for output"
                f"{keystr(path)} with tile rank {rank}: {exc}"
            ) from exc
        if dim != 0 and not has_static_value(y.shape[0]):
            raise NotImplementedError(
                f"for_each_tile() out_dim={out_dim} is not supported with a symbolic "
                "trip count; pass a destination as out=, which takes any out_dim, "
                "or return the tile with that axis first, use out_dim=0, and "
                "movedim the result after the loop"
            )
        return _stacked_to_full(y, dim)

    out = tree_map_with_path(stack_output, ys, is_leaf=_is_rows)
    return (None if map_mode else final_carry), out
