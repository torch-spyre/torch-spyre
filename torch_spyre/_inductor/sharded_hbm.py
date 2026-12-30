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

"""Non-unified kernels over sharded storage.

A sharded tensor (``torch.spyre.to_sharded``) keeps shard *c* in its own
device chunk, which belongs to core *c*. An op whose operands are sharded
compiles to a non-unified kernel: core *c* reads and writes only chunk *c*,
each through its own start address (``nonUnifiedAllocInHBM_``).

Two op kinds are admitted:

- pointwise ops whose sharded operands have the op's shape, or broadcast to
  it along non-shard dims (each core's shard broadcasts locally), or differ
  from it only by size-1 dims (an in-graph ``unsqueeze``/``squeeze`` of a
  non-shard dim), or are a box of a larger operand (an in-graph slice of
  non-shard dims in whole sticks, ``x[:, 64:128]``): the result is sharded
  on the op dim the operands' shard dim lands on.
  Such an op may also read *unsharded* operands, which act as read-only
  replicas: a scalar constant, or a plain unified graph input (a bias, or a
  full-size tensor), or one tagged ``Replicate()`` (``to_sharded``): the
  same single unified copy, so no shard table is involved. Every core reads
  it through the ordinary unified addressing. How operand placements combine
  is ``combine_placements``: sharded operands must still agree on one
  placement; two different placements need data movement between chunks and
  are rejected;
- shard-local reductions: a reduction over dims that do not include the
  shard dim. Each core reduces its own shard and writes its own output
  shard, so no data crosses shards. The result is sharded along the
  remapped shard dim (``s`` with ``keepdim``, else ``s`` minus the number of
  reduced dims before ``s``) and gets its own shard size. The matmul family
  may read two sharded operands and unsharded replicas (see
  ``_plan_shard_local_reduction``);
- row-parallel matmuls (#6175): both operands sharded on the contraction
  dim -- a matched contraction pair, keyed structurally (every sharded
  read's shard dim is its own contraction dim), so the two shard dims may
  differ numerically (x [M, K] Shard(1) with W [K, N] Shard(0)) or
  coincide (the nn.Linear form: the weight stored [N, K] Shard(1), read
  through its transpose -- admitted by the planner, but it fails later
  at the chunk-addressability gate because the in-graph transpose
  permutes the weight's layout; #7017). The contraction symbol is pinned to
  ``num_shards``, so core c computes a partial result from its own slices
  and the backend combines the partials across cores, as for split-K of
  an ordinary matmul; the result is an ordinary unsharded tensor, like a
  cross-shard reduction result.

The shard plan, not the work-division planner, sets the work split: this
pass pins it to ``num_shards`` on the shard dim before work division runs.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

import sympy
import torch
from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    MutationLayoutSHOULDREMOVE,
    Operation,
    Pointwise,
    Reduction,
    ReinterpretView,
)
from torch._inductor.virtualized import V
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols

from . import config
from .constants import BATCH_MATMUL_OP
from .errors import Unsupported
from .ir import SpyreConstantFallback
from .loop_node import all_ops
from .pass_utils import concretize_expr, declared_dims_in, op_read_writes
from .views import compute_coordinates
from .work_division import _STICK_BYTES
from torch_spyre.sharding import _require_exact_int, _require_int_list


def _concretize_size_expr(expr: object) -> int:
    """Concrete extent for one planning or codegen boundary.

    A dimension made symbolic by ``mark_dynamic`` or auto-dynamic (no declared
    range) resolves to this compile's hint, as layout propagation and SDSC
    codegen already resolve it; the Spyre layout guard in the compile guard
    (including the sharding key's shard byte size) recompiles every size, so a
    binary built for one size is never reused for another. Declared dynamic
    dimensions are rejected by the planner before reaching here. An unbacked
    symbol (data-dependent shape) has no compile-time size: ``concretize_expr``
    would silently resolve it to ``unbacked_symint_fallback`` (8192), so it
    fails closed here instead.
    """
    unbacked = free_unbacked_symbols(expr)
    if unbacked:
        raise Unsupported(
            f"non-unified kernels cannot resolve unbacked symbol(s) "
            f"{sorted(map(str, unbacked))} in {expr}; a non-shard dynamic "
            "dimension must be a backed size from mark_dynamic or auto-dynamic"
        )
    return concretize_expr(expr)


def _concrete_size(size: Sequence) -> list[int]:
    """Concrete extents for a planning or codegen boundary (see the helper)."""
    return [_concretize_size_expr(s) for s in size]


def _same_extent(a: object, b: object) -> bool:
    """Whether two extents (int or sympy expression) denote the same size.

    The same dynamic size symbol reaches the planner with different sympy
    assumptions from different sources (``op.get_size()``, a dependency range,
    a layout), so an undeclared symbol is compared at the value it resolves to
    (the compile's size hint) after direct symbolic equality. An unbacked
    symbol has no resolved size and raises (see ``_concretize_size_expr``).
    """
    a, b = sympy.sympify(a), sympy.sympify(b)
    if free_unbacked_symbols(a) or free_unbacked_symbols(b):
        raise Unsupported(
            f"non-unified kernels cannot compare extents depending on unbacked "
            f"symbol(s): {a} vs {b}"
        )
    if a == b:
        return True
    try:
        return _concretize_size_expr(a) == _concretize_size_expr(b)
    except (TypeError, ValueError):
        # Not a resolvable extent (no hint in this context): not equal.
        return False


@dataclasses.dataclass(frozen=True)
class ShardedPlacement:
    """Address-free sharding of one buffer: shard *c* lives in chunk *c*."""

    shard_dim: int
    num_shards: int
    shard_device_bytes: int


@dataclasses.dataclass(frozen=True)
class ReplicatedPlacement:
    """Address-free ``Replicate()`` tag of one buffer.

    ``copies`` is the number of device copies behind the tag. ``1`` is the
    only value the planner admits today: one unified copy that every core
    reads with ordinary unified addressing, so a replicated operand compiles
    exactly as a plain one. A per-core replica (one whole-tensor copy per
    core) is a different read path and is a different value here, so it
    cannot be mistaken for the single-copy path.
    """

    copies: int = 1


def placement_from_tensor(tensor: torch.Tensor) -> ShardedPlacement | None:
    """The sharding of a real (non-fake) Spyre tensor, or None if unsharded."""
    from torch_spyre import _C

    if not _C._spyre_is_sharded(tensor):
        return None
    info = _C._spyre_sharding_info(tensor)
    return ShardedPlacement(
        shard_dim=_require_exact_int("shard_dim", info["shard_dim"]),
        num_shards=_require_exact_int("num_shards", info["num_shards"]),
        shard_device_bytes=_require_exact_int(
            "shard_device_bytes", info["shard_device_bytes"]
        ),
    )


def replica_from_tensor(tensor: torch.Tensor) -> ReplicatedPlacement | None:
    """The ``Replicate()`` tag of a real Spyre tensor, or None if untagged."""
    from torch_spyre import _C

    if not _C._spyre_is_replicated(tensor):
        return None
    return ReplicatedPlacement()


def _graph_registry(graph: GraphLowering | None, attr: str) -> dict:
    graph = graph if graph is not None else V.graph
    registry = getattr(graph, attr, None)
    if registry is None:
        registry = {}
        setattr(graph, attr, registry)
    return registry


def graph_placements(graph: GraphLowering | None = None) -> dict[str, ShardedPlacement]:
    """Buffer name -> placement for the graph being compiled."""
    return _graph_registry(graph, "_spyre_sharded_placements")


def graph_replicas(
    graph: GraphLowering | None = None,
) -> dict[str, ReplicatedPlacement]:
    """Graph-input name -> ``Replicate()`` tag for the graph being compiled."""
    return _graph_registry(graph, "_spyre_replicated_placements")


def placement_of(name: str) -> ShardedPlacement | None:
    return graph_placements().get(name)


Placement = ShardedPlacement | ReplicatedPlacement | None


def combine_placements(
    name: str, operands: Sequence[Placement]
) -> ShardedPlacement | None:
    """Placement of an op's result from the placements of its operands.

    ``None`` stands for a plain unified tensor or a scalar. The rules:

    ===========================================  ==============================
    operands                                     result
    ===========================================  ==============================
    ``Shard(d)`` with the same ``Shard(d)``      ``Shard(d)``
    ``Shard(d)`` with ``Replicate()``/plain      ``Shard(d)``
    no sharded operand                           ``None`` (an ordinary unified
                                                 op; no sharded kernel)
    ``Shard(d1)`` with ``Shard(d2)``             rejected: needs data movement
    ``Shard(d)`` with a per-core replica         rejected: only the one-copy
                                                 replica read path exists
    ===========================================  ==============================
    """
    sharded = [op for op in operands if isinstance(op, ShardedPlacement)]
    if not sharded:
        return None
    first = sharded[0]
    # Agreement is on (shard dim, shard count): operands may have different
    # shapes (a reduction's inputs, a pointwise op's broadcast or unit-dim
    # operands), so their per-shard byte sizes legitimately differ. The byte
    # size of the result is not taken from here: both planners give the result
    # a placement of its own, sized from its own shape.
    if any(
        (p.shard_dim, p.num_shards) != (first.shard_dim, first.num_shards)
        for p in sharded
    ):
        raise Unsupported(
            f"{name}: non-unified kernels cannot combine operands sharded "
            f"differently ({_describe_placements(set(sharded))}); moving "
            "data between placements is not supported"
        )
    for op in operands:
        if isinstance(op, ReplicatedPlacement) and op.copies != 1:
            raise Unsupported(
                f"{name}: non-unified kernels read a Replicate() operand only "
                f"as one unified copy; got {op.copies} copies"
            )
    return first


def _local_layout(size: list[int], dtype: torch.dtype, placement: ShardedPlacement):
    from torch_spyre._C import SpyreTensorLayout

    local = _concrete_size(size)
    local[placement.shard_dim] //= placement.num_shards
    return SpyreTensorLayout(local, dtype)


def check_sharded_input(
    name: str, tensor: torch.Tensor, placement: ShardedPlacement, stl
) -> None:
    """A sharded graph input must be a base tensor in its own shard layout."""
    from torch_spyre import _C

    size = list(tensor.shape)
    ok = (
        tensor._base is None
        # A detached block view (x[:8].detach()) has no _base; only the
        # whole tensor has the shape the storage was allocated for.
        and size
        == _require_int_list(
            "global_shape", _C._spyre_sharding_info(tensor)["global_shape"]
        )
        and tensor.is_contiguous()
        and tensor.storage_offset() == 0
        and 0 <= placement.shard_dim < len(size)
        and size[placement.shard_dim] % placement.num_shards == 0
        and stl == _local_layout(size, tensor.dtype, placement)
    )
    if not ok:
        raise Unsupported(
            f"{name}: non-unified kernels need sharded inputs that are base "
            "tensors from to_sharded (no views, slices or reshapes)"
        )


def _shard_device_bytes(
    size: list[int], dtype: torch.dtype, shard_dim: int, num_shards: int
) -> int:
    """Device bytes of one shard of ``size``, as ``_spyre_empty_sharded``."""
    from torch_spyre._C import get_device_size_in_bytes

    return get_device_size_in_bytes(
        _local_layout(size, dtype, ShardedPlacement(shard_dim, num_shards, 0))
    )


def _split_start(start: int, size: list[int]) -> list[int]:
    """Per-dim starts of element ``start`` of a contiguous ``size``.

    The planner (``_box_pointwise_index``) and codegen
    (``shard_box_offset_bytes``) both split a box read's constant term this
    way, and must agree: the one admits a box, the other places it. Nothing
    is checked here; a start past the end carries into dim 0, where it is at
    least ``size[0]``, and each caller rejects that itself.
    """
    starts: list[int] = []
    rem = start
    for stride in [math.prod(size[d + 1 :]) for d in range(len(size))]:
        starts.append(rem // stride)
        rem %= stride
    return starts


def shard_box_offset_bytes(
    name: str,
    size: list[int],
    dtype: torch.dtype,
    placement: ShardedPlacement,
    index: sympy.Expr,
) -> int:
    """Device bytes from the start of a shard to the start of a box read of it.

    A box read of a sharded operand (``_box_pointwise_index``) has a constant
    term in its index: the box's start, in the global tensor's contiguous
    strides. Each core reads the box from its own chunk, which holds its
    shard in the default layout of the shard-local shape, so the offset is
    taken there: split the constant into per-dim starts with the global
    strides, recombine them with the shard's strides (the start on the
    shard dim is 0; the planner admits boxes on non-shard dims only), and
    map that element to device coordinates with ``compute_coordinates`` on
    the shard's layout, as ``alignment_coordinates`` does for ordinary
    tensors (it skips the stride-0, extent-1 device axes such layouts have
    for size-1 dims).

    Why not the offsets the ordinary path derives: a sharded arg's SDSC keeps
    the global layout (DeepTools walks each core's tile with the shard-local
    strides itself), so the constant terms of its device coordinates, which
    SDSC turns into ``offsets``, give the box's start in the global layout.
    A core's start address is the one thing given per core, so its offset
    into the chunk is computed here; codegen uses this value instead of
    ``offsets`` for non-unified args, so the start is counted once. The
    global offset is wrong whenever a sliced dim lies outside the shard dim
    in device order (measured: a ``[:, 64:]`` box of a Shard(0) ``[16, 256]``
    tensor starts 256 bytes into each 8-way shard, not the 2048 the global
    layout gives). Nor can the index itself be mapped on the shard's layout:
    its coefficients are global strides, which differ from the shard's on
    dims outside the shard dim (``[1:3]`` of a Shard(1) ``[4, 512]``: 1024
    bytes instead of 128).

    0 for a read without a constant term (every whole-operand read).
    """
    # Size symbols can appear in the index's coefficients (a dynamic non-shard
    # dim); only the iteration symbols' linear terms are removed to read the
    # start offset, so a start that depends on a size symbol stays symbolic and
    # is rejected, as does any non-affine term.
    size_names = {
        str(s) for n in size for s in getattr(sympy.sympify(n), "free_symbols", ())
    }
    loop_syms = [s for s in index.free_symbols if str(s) not in size_names]
    size = _concrete_size(size)
    const = sympy.expand(
        index - sum(index.coeff(sym) * sym for sym in sorted(loop_syms, key=str))
    )
    if not const.is_Integer or const.free_symbols:
        raise Unsupported(
            f"{name}: non-unified kernels need an affine read of sharded "
            f"storage; got {index}"
        )
    if const == 0:
        return 0
    starts = _split_start(int(const), size)
    if int(const) < 0 or any(st >= n for st, n in zip(starts, size)):
        raise Unsupported(
            f"{name}: read of sharded storage {size} starts outside it ({index})"
        )
    if starts[placement.shard_dim] != 0:
        raise Unsupported(
            f"{name}: read of sharded storage {size} starts at "
            f"{starts[placement.shard_dim]} on shard dim "
            f"{placement.shard_dim}; only boxes on non-shard dims are chunk-local"
        )
    stl = _local_layout(size, dtype, placement)
    local = list(size)
    local[placement.shard_dim] //= placement.num_shards
    local_strides = [math.prod(local[d + 1 :]) for d in range(len(local))]
    element = sum(st * ls for st, ls in zip(starts, local_strides))
    device_size = [int(n) for n in stl.device_size]
    coords = [
        int(c)
        for c in compute_coordinates(
            device_size, list(stl.stride_map), {}, sympy.Integer(element)
        )
    ]
    elems_per_stick = device_size[-1]
    if coords[-1] != 0:
        raise Unsupported(
            f"{name}: read of sharded storage {size} starts inside a stick ({index})"
        )
    elems = sum(c * math.prod(device_size[i + 1 :]) for i, c in enumerate(coords))
    # Exact only because coords[-1] == 0 (checked above): elems is whole sticks.
    return elems // elems_per_stick * _STICK_BYTES


def _check_core_match(placement: ShardedPlacement) -> None:
    """Non-unified kernels need one core per shard.

    The storage side is validated where the tensor is created:
    ``to_sharded`` checks the placement receipt in Python. This checks
    the compiler-side core count so the pinned work split has a core to pin
    to.
    """

    if placement.num_shards != config.sencores:
        raise Unsupported(
            "non-unified kernels need one core per shard: sharded operands have "
            f"{placement.num_shards} shards but "
            f"SENCORES={config.sencores}"
        )


# TODO(#7023): share one symbol finder with spyre_kernel._non_unified_shard_dim
# (and fold _reduced_input_dims and _plain_pointwise_index in) when the
# matmul work shapes it.


def _check_shard_layout(
    name: str, size: list[int], dtype: torch.dtype, placement: ShardedPlacement
) -> None:
    """Reject shardings whose shards are not whole device dims of whole sticks.

    Shard-local device strides may differ from the global ones: DeepTools
    gives each core its own start address and walks the core's tile with the
    shard-local layout (verified end-to-end for pointwise ops and for
    shard-local and cross-shard reductions, bit-exact on integer data). An
    earlier version of this check also required equal strides. That rule
    guarded against a DeepTools import bug, not against stride handling:
    before DeepTools e1733ab8ad ("Read all SDSC contract flags through one
    shared bool importer"), ``nonUnifiedAllocInHBM_`` emitted as a JSON
    bool was silently parsed as disabled (json11's int_value() of ``true``
    is 0), so non-unified HBM allocations were sized and addressed as
    unified -- the then-measured counterexamples (a second stick left
    unwritten) came from that. With the flag honored, and af3e583a4d
    sizing non-unified allocations from the per-core datastage, the
    counterexamples do not reproduce; the codegen guard's unified-model
    stride arithmetic (the other half of the old rule) was replaced by
    the shard-dim identity check in ``verify_non_unified_split``. What
    must still hold:

    - the shard keeps the global device layout's dim structure (a restickified
      or otherwise relaid shard is not chunk-addressable);
    - the shard boundary falls on whole sticks of the stick dim (a stick
      cannot be split between chunks -- a permanent limit);
    - exactly one device dim is divided, exactly num_shards ways (each core's
      chunk is the tensor cut on one dim).
    """
    from torch_spyre._C import SpyreTensorLayout

    size = _concrete_size(size)
    local_size = list(size)
    local_size[placement.shard_dim] //= placement.num_shards
    global_dev = list(SpyreTensorLayout(size, dtype).device_size)
    local_dev = list(SpyreTensorLayout(local_size, dtype).device_size)
    elems_per_stick = global_dev[-1]

    split = [i for i, (g, lo) in enumerate(zip(global_dev, local_dev)) if g != lo]
    ok = (
        len(global_dev) == len(local_dev)
        # The shard boundary falls on whole sticks of the stick dim.
        and (
            placement.shard_dim != len(size) - 1
            or local_size[-1] % elems_per_stick == 0
        )
        # Exactly one device dim is divided, exactly num_shards ways ...
        and len(split) == 1
        and global_dev[split[0]] == placement.num_shards * local_dev[split[0]]
    )
    if not ok:
        raise Unsupported(
            f"{name}: non-unified kernels need shards that are whole device "
            f"dims of whole sticks; got shape {size}, shard dim "
            f"{placement.shard_dim}, {placement.num_shards} shards (device "
            f"sizes {global_dev} vs shard {local_dev})"
        )


def _mutation_target(op: ComputedBuffer) -> str | None:
    layout = op.layout
    if not isinstance(layout, MutationLayoutSHOULDREMOVE):
        return None
    target = layout.target
    while isinstance(target, ReinterpretView):
        target = target.data
    return target.get_name() if hasattr(target, "get_name") else None


def verify_mixed_args(sdsc_spec, shard_kernel_args) -> None:
    """Codegen guard for a kernel that mixes sharded and ordinary tensors.

    Two shapes are admitted:

    - a cross-shard (ring) reduction reads sharded storage (non-unified, one
      start per core) and writes an ordinary tensor that the ring chain's end
      core fills;
    - a pointwise op, or a mixed-operand matmul (row-sharded mm with a
      plain weight #6177, column-parallel mm with a plain input #6176), writes
      a sharded output and may also read ordinary inputs (a scalar constant
      or a unified tensor, see ``plan_sharded_hbm``). Those are addressed as
      in any unified kernel, so only the output is constrained;
    - a ring reduction with a replicated operand (the MoE routing-matrix
      combine/dispatch): like the first shape, but it also reads ordinary
      (replicated) inputs, each core slicing the one unified copy by its
      work slice through the unified address model.

    A tensor kept in the bundle (HBM pool or LX) is unified storage, sharded
    or not, and is not an ordinary argument here.

    This is only a backstop: any ordinary input is accepted when the output is
    sharded, and every plain-output shape the planner admits still reads
    sharded storage or a sharded operand -- the ring reduction (gated by
    ``shard_ring_reduction`` in ``_plan_cross_shard_reduction``) and the
    row-parallel matmuls (``_plan_row_parallel_matmul``,
    ``_plan_row_parallel_with_replica``), which deliberately do NOT set that
    flag: it is only read by ``plain_reduction_k_split_domains``, which
    returns early for structured (matmul) reductions, so it would be inert
    there. A kernel with no sharded argument at all is not a shape any
    planner path produces, and is rejected here. The planner is the real
    gate; see ``_require_replica_source``, ``_require_replica_read`` and
    the reduction planner's unsharded-read checks.
    """
    # Ordinary inputs are addressing-safe in every admitted shape (one
    # unified copy, sliced per core by the work division), so with the
    # shapes above only "no sharded argument at all" is left to reject
    # here -- no planner path produces that shape (see the docstring), so
    # the blanket rejection stays a safe backstop rather than being
    # narrowed to permit, say, replica-only kernels.
    if not shard_kernel_args:
        raise Unsupported(
            "non-unified kernels need a sharded output, or sharded inputs and "
            "one ordinary output (a cross-shard ring reduction); other "
            "ordinary arguments may only be inputs"
        )


def verify_non_unified_split(sdsc_spec, shard_kernel_args) -> None:
    """Codegen guard: core c's work slice is shard c, and nothing else splits.

    The pass pins the split; this re-checks the committed division the SDSC
    is emitted from, so a later pass cannot silently re-divide a sharded op.
    The split dim may be a reduction dim (a ring reduction over the shard
    dim): the check is the same, core c's slice of it is shard c.
    """
    n = sdsc_spec.num_cores
    try:
        split_dims = {d: int(v) for d, v in sdsc_spec.work_slices.items() if int(v) > 1}
        core_slices = {
            (c, d): int(expr.xreplace({sympy.Symbol("core_id"): c}))
            for c in range(n)
            for d, expr in sdsc_spec.core_id_to_work_slice.items()
        }
    except (TypeError, ValueError) as error:
        raise Unsupported(
            f"non-unified kernel work split is not statically decidable: "
            f"{sdsc_spec.work_slices} on {n} cores"
        ) from error
    if len(split_dims) != 1 or next(iter(split_dims.values())) != n:
        raise Unsupported(
            "non-unified kernel work split must be exactly num_shards on the "
            f"shard dim; got {sdsc_spec.work_slices} on {n} cores"
        )
    (dim,) = split_dims
    for (c, d), got in core_slices.items():
        want = c if d == dim else 0
        if got != want:
            raise Unsupported(
                f"non-unified kernel maps core {c} to slice {got} of dim "
                f"{d}; it must own shard {c}"
            )
    # The split dim must be the shard dim. Non-unified args are NOT addressed
    # by the unified model (compute_ops.core_idx_to_slice_offset never runs for
    # them -- each core starts from its own symbolic shard address), so the
    # shard binding cannot be re-derived from the emitted strides: the earlier
    # version computed the slice-to-slice distance as strides[dim]/n and
    # required it to equal one shard, which holds only when the shard dim is
    # the innermost non-stick device dim (measured: (32,128) fp16 Shard(0)
    # splits mb 8 ways with strides[mb]=2048, one slice 512 bytes, one shard
    # 1024). Instead each sharded arg carries the shard dim's symbol
    # (TensorArg.non_unified_shard_dim, derived from the tensor's placement
    # against the iteration space the SDSC is emitted from), and the
    # committed split is checked against it directly. With exactly one dim
    # split n ways, core c on slice c, and that dim the shard dim, core c's
    # work slice is shard c's element set by construction -- the shard is the
    # tensor divided n ways on its shard dim, which the planner already
    # checked divides evenly.
    for tensor in shard_kernel_args:
        # Defence in depth: the arg must actually index
        # the split dim in the emitted SDSC, so a later tiling pass that
        # splits the shard dim into sub-dims fails closed here even if
        # the dim label survives the symbol comparison below.
        if tensor.scales.get(dim, 0) <= 0:
            raise Unsupported(
                f"non-unified kernel splits {dim}, which tensor arg "
                f"{tensor.arg_index} does not index"
            )
        shard_dim = tensor.non_unified_shard_dim
        if shard_dim is None:
            raise Unsupported(
                f"non-unified kernel splits {dim}, but tensor arg "
                f"{tensor.arg_index} records no shard dim (its producer was "
                "not admitted by the sharded planner)"
            )
        if shard_dim != dim:
            raise Unsupported(
                f"non-unified kernel splits {dim}, but tensor arg "
                f"{tensor.arg_index} is sharded on {shard_dim}"
            )


# Reductions whose value over one shard needs nothing from other shards when
# the shard dim is not reduced. ``mean`` divides by the reduced extent, which
# is the same on every core because the reduced dims are not split.
_SHARD_LOCAL_REDUCTIONS = ("sum", "mean", "max", "min")

# Two-read reductions: only the matmul family reads two sharded operands
# (a fused multiply-accumulate over the contraction dim). Everything else
# with several reads (fused epilogues over sharded intermediates) stays
# rejected until #6631 lands.
_MULTI_READ_REDUCTIONS = (BATCH_MATMUL_OP,)


def _reduced_input_dims(
    name: str,
    read: MemoryDep,
    write: MemoryDep,
    in_size: list[int],
    shared_iteration_space: bool,
) -> tuple[list[int], dict[int, sympy.Symbol], dict[int, sympy.Symbol]]:
    """Which input dims a reduction reduces, the kept dims' symbols, and
    every dim's symbol.

    The read index walks a contiguous input: input dim ``d`` is the symbol
    whose coefficient is ``stride(d)`` and whose range is ``in_size[d]``. A
    dim is reduced when its symbol does not appear in the write index.
    Returns the reduced dims, for each kept dim its symbol, and the full
    dim -> symbol map (the cross-shard planner needs the reduced dims'
    symbols too).

    ``read.ranges`` is the reduction's shared iteration space, so with
    several reads it also carries the other reads' symbols; the one-symbol-
    per-dim check then runs against the symbols this read's index actually
    walks. With no other read, it stays the strict form -- every loop
    symbol must be one of this input's dims -- so a loop symbol the read
    never walks (a reduced broadcast/expand dim) is rejected: it would
    never land in ``reduced``, and a cross-shard plan could send a
    multi-dim reduction to the ring, which the backend does not support.
    TODO(#7023): share one symbol finder with
    spyre_kernel._non_unified_shard_dim instead of per-call sites.
    """
    strides = [math.prod(in_size[d + 1 :]) for d in range(len(in_size))]
    dim_symbol: dict[int, sympy.Symbol] = {}
    for d, extent in enumerate(in_size):
        if extent == 1:
            continue
        matches = [
            sym
            for sym, rng in read.ranges.items()
            if _same_extent(read.index.coeff(sym), strides[d])
            and _same_extent(rng, extent)
        ]
        if len(matches) != 1:
            raise Unsupported(
                f"{name}: non-unified reductions need a plain read of a "
                f"contiguous sharded input; cannot find input dim {d} in "
                f"{read.index} (ranges {read.ranges})"
            )
        dim_symbol[d] = matches[0]
    walked = (
        set(read.index.free_symbols) if shared_iteration_space else set(read.ranges)
    )
    if len(set(dim_symbol.values())) != len(dim_symbol) or walked != set(
        dim_symbol.values()
    ):
        raise Unsupported(
            f"{name}: non-unified reductions need one iteration symbol per input "
            f"dim; got {read.index} (ranges {read.ranges})"
        )
    write_symbols = write.index.free_symbols
    reduced = [d for d, sym in dim_symbol.items() if sym not in write_symbols]
    kept = {d: sym for d, sym in dim_symbol.items() if sym in write_symbols}
    return reduced, kept, dim_symbol


def _check_mixed_matmul_output_rank(name: str, out_rank: int) -> None:
    """Gate the output rank of a mixed matmul (an unsharded operand).

    2-D through 4-D are the validated, tested range (see the parametrized
    tests in test_sharded_bmm.py); any other rank — below 2 or above 4 —
    is untested and unsupported, and fails closed here with a message
    that names the rank boundary. In practice Inductor flattens a
    higher-rank matmul's batch dims into a 3-D bmm before the planner,
    so the per-read dim analysis (``_reduced_input_dims``) rejects
    those first, with a less specific
    message; this gate is the explicit boundary for any path that
    presents a higher-rank output anyway.
    """
    if not 2 <= out_rank <= 4:
        raise Unsupported(
            f"{name}: non-unified matmuls with an unsharded operand are "
            "validated for 2-D through 4-D outputs only; other ranks are "
            f"untested and unsupported (got rank {out_rank})"
        )


def _check_mixed_matmul_output_dim(
    name: str, out_shard_dim: int, out_rank: int
) -> None:
    """Gate the output position of a mixed matmul's shard dim.

    The mixed matmul shapes are row-sharded (#6177, the input sharded on
    its row dim, the weight an unsharded replica read whole) and
    column-parallel (#6176, the weight sharded on the output-features dim,
    the input an unsharded replica read whole): the shard dim must be the
    output's first or last dim. A shard on any other output dim also
    passes the read-whole check -- the unsharded operand walks none of the
    split candidates -- but only those two are validated shapes for a
    matmul with an unsharded operand, so anything else fails closed here.
    """
    _check_mixed_matmul_output_rank(name, out_rank)
    if out_shard_dim not in (0, out_rank - 1):
        raise Unsupported(
            f"{name}: non-unified matmuls with an unsharded operand are "
            "supported with the shard dim on the output's first dim (a "
            "row-sharded input, #6177) or its last dim (a column-sharded "
            f"weight, #6176) only; this one shards output dim "
            f"{out_shard_dim}"
        )


def _mm_family(data: object) -> bool:
    """Whether a reduction node is the matmul family (two loaders over one
    contraction dim)."""
    return getattr(data, "reduction_type", None) in _MULTI_READ_REDUCTIONS


def _check_reduction_family(
    name: str, data: object, n_sharded_reads: int, unsharded_reads: list
) -> None:
    """Gate a reduction's op family against how many operands it reads.

    One sharded read and nothing else is the Phase-2 set
    (``sum``/``mean``/``max``/``min``). Anything more -- a second sharded
    read (batch-sharded bmm) or an unsharded read (row-sharded mm's plain
    weight #6177, column-parallel mm's plain input #6176) -- is the matmul
    family only. An unsharded operand of
    a single-operand reduction gets its own message naming the operand,
    not the generic family one.
    """
    kind = getattr(data, "reduction_type", type(data).__name__)
    if unsharded_reads and kind not in _MULTI_READ_REDUCTIONS:
        raise Unsupported(
            f"{name}: non-unified kernels admit an unsharded operand in "
            f"matmul reductions only; this {kind} reduction also reads "
            f"{unsharded_reads[0].name}"
        )
    allowed = (
        _SHARD_LOCAL_REDUCTIONS
        if n_sharded_reads == 1 and not unsharded_reads
        else _MULTI_READ_REDUCTIONS
    )
    if kind not in allowed:
        raise Unsupported(
            f"{name}: non-unified kernels support shard-local "
            f"{', '.join(allowed)} reductions over {n_sharded_reads} sharded "
            f"operand(s) only; got {kind}"
        )


def _plan_cross_shard_reduction(
    op: ComputedBuffer,
    name: str,
    in_size: list[int],
    reduced: list[int],
    dim_symbol: dict[int, sympy.Symbol],
    placement: ShardedPlacement,
) -> None:
    """Admit a reduction over the shard dim as one ring-combined program.

    The reduced shard dim is split across cores along the shard boundaries,
    so core c's work slice is input shard c. DeepTools' cross-core reduction
    then passes each core's partial over the ring, and the chain's end core
    writes the result, which is an ordinary (unsharded) tensor. Nothing is
    recorded for the output in the shard plan.

    Other reduced dims are fine as long as they stay local: the backend
    combines partials across cores for at most one split reduced dim, and
    ``plain_reduction_k_split_domains`` pins every reduction var except the
    pinned shard dim to split 1, so each core reduces them inside its own
    shard before the ring combine. That covers multi-dim reductions that
    include the shard dim (``x.sum((0, 1))`` on ``Shard(1)``) and full
    reductions (``x.sum()``), whose reduced set includes the stick dim --
    the output is unsharded, so no shard's device layout changes (unlike a
    shard-local reduction over the stick dim). The shard dim itself must not
    be the stick dim.
    """
    s = placement.shard_dim
    # mean is admitted: the ring templates divide once by the product of
    # ALL reduced extents -- the global reduced-element count, which
    # ``reduced`` may hold several of now that multi-dim and full
    # reductions reach the ring -- not by any one shard's local extent
    # (measured: the result matches CPU within fp16 rounding, closer than
    # the unsharded device mean). Shards are equal, so this is the global
    # mean.
    if s == len(in_size) - 1:
        raise Unsupported(
            f"{name}: cross-shard reductions over the stick dim are not supported"
        )
    _check_shard_layout(name, in_size, op.get_dtype(), placement)
    op.shard_pinned_splits = {dim_symbol[s]: placement.num_shards}
    op.shard_ring_reduction = True


def _plan_row_parallel_matmul(
    graph: GraphLowering,
    op: ComputedBuffer,
    name: str,
    reads: list[MemoryDep],
    placements: list[ShardedPlacement],
    write: MemoryDep,
) -> bool:
    """Admit a row-parallel matmul (#6175): both operands sharded on K.

    The matched-contraction pair rule is structural, not numeric: every
    sharded read's shard dim is its own contraction dim -- its only reduced
    dim -- and all of them walk the same iteration symbol. The two shard
    dims may then differ numerically (``x`` [M, K] ``Shard(1)`` with ``W``
    [K, N] ``Shard(0)``) or coincide (the ``nn.Linear`` form, ``x`` [M, K]
    ``Shard(1)`` with the weight stored [N, K] ``Shard(1)``, read through
    its transpose). Returns whether the rule held; a pair that does not
    match falls back to the ordinary shard-local path, whose placement
    agreement and messages govern.

    On a match, the contraction symbol is pinned to ``num_shards`` on the
    shard boundaries, so core c multiplies its own slice of each operand
    into a partial result; DeepTools combines the partials across cores --
    the same cross-core combine as split-K of an ordinary matmul and as a
    cross-shard reduction. The result is an ordinary (unsharded) tensor;
    nothing is recorded for the output in the shard plan.
    """
    if len(reads) != len(placements) or len(reads) < 2:
        return False
    n = placements[0].num_shards
    per_read = []
    contraction_syms: set[sympy.Symbol] = set()
    contraction_extents: set = set()
    for read, placement in zip(reads, placements):
        in_size = list(graph.get_buffer(read.name).get_size())
        s = placement.shard_dim
        reduced, _, dim_symbol = _reduced_input_dims(name, read, write, in_size, True)
        if reduced != [s]:
            return False
        contraction_syms.add(dim_symbol[s])
        contraction_extents.add(sympy.sympify(in_size[s]))
        per_read.append((read, in_size, placement))
    # Defense in depth on the extents, currently unreachable through the
    # symbols check: the symbol match requires each contraction symbol's
    # RANGE to equal its dim's extent, so one shared symbol already implies
    # equal extents; unequal extents produce two symbols and return False
    # above first.
    if len(contraction_syms) != 1 or len(contraction_extents) != 1:
        return False
    for read, in_size, placement in per_read:
        if graph.get_buffer(read.name).get_dtype() != op.get_dtype():
            raise Unsupported(
                f"{name}: non-unified kernels need operands and result of one "
                f"dtype; got {graph.get_buffer(read.name).get_dtype()} -> "
                f"{op.get_dtype()}"
            )
        if _concrete_size(in_size)[placement.shard_dim] % placement.num_shards:
            raise Unsupported(
                f"{name}: non-unified kernels need the shard dim to divide evenly"
            )
        # The stick-dim rule lives here: the contraction dim may be an
        # operand's innermost (stick) dim -- x's columns -- as long as the
        # shard boundary falls on whole sticks; _check_shard_layout rejects
        # a K whose per-core slice is not a whole number of sticks.
        _check_shard_layout(
            f"{name} (operand {read.name})", in_size, op.get_dtype(), placement
        )
    (contraction_sym,) = contraction_syms
    # No shard_ring_reduction flag here, unlike _plan_cross_shard_reduction:
    # it is only read by plain_reduction_k_split_domains, which returns
    # early for structured (matmul) reductions, so it would be inert.
    op.shard_pinned_splits = {contraction_sym: n}
    return True


def _plan_row_parallel_with_replica(
    graph: GraphLowering,
    op: ComputedBuffer,
    name: str,
    reads: list[MemoryDep],
    unsharded_reads: list[MemoryDep],
    per_read: list[tuple],
    placement: ShardedPlacement,
    s: int,
) -> bool:
    """Admit a row-parallel matmul whose other operand is a Replicate()d
    graph input. Returns False for a shape this rule does not cover (the
    caller then rejects it with its own message); the inner checks below
    raise directly for the shapes documented as failing closed.

    The MoE combine/dispatch formulation: a 0/1 routing matrix ``A``
    (Replicate()d, host-built) against an activation sharded on the
    contraction dim -- ``A @ y_e`` with ``y_e`` [F, d] Shard(0), the
    expert-major GEMM output whose shard dim IS the matmul's contraction
    dim. Each core multiplies its K slice of the sharded operand against
    its K slice of the routing matrix -- a slice of the ONE unified copy a
    replica is, read through ordinary unified addressing, so the
    "must not walk the shard dim" rule for plain unified operands does not
    apply (there are no per-core shard boundaries in a replica to misread)
    -- and the ring combines the partials, exactly like the both-sharded
    row-parallel shape (#6175). The result is ordinary.

    Fail-closed shape family, each with its own message:
    - exactly one sharded read and exactly one unsharded read;
    - the unsharded read's buffer carries the ``Replicate()`` tag (a plain
      unsharded operand keeps the row-parallel rejection: its layout must
      not be sliced per core);
    - the sharded read's only reduced dim is its shard dim (the
      contraction), like the matched-pair rule;
    - the replica's read walks the sharded side's contraction symbol (a
      matmul against anything else is not this shape).
    """
    if len(reads) != 1 or len(unsharded_reads) != 1:
        return False
    replica = unsharded_reads[0]
    if replica.name not in graph_replicas(graph):
        return False
    read, in_size, reduced, _, dim_symbol = per_read[0]
    if reduced != [s]:
        raise Unsupported(
            f"{name}: a replicated operand is admitted only opposite an "
            f"operand sharded on its contraction dim; {read.name} is sharded "
            f"on dim {s} while reducing dims {reduced}"
        )
    contraction_sym = dim_symbol.get(s)
    if contraction_sym is None:
        raise Unsupported(
            f"{name}: cannot find the contraction dim {s} of {read.name} in "
            f"its read index"
        )
    if contraction_sym not in replica.index.free_symbols:
        raise Unsupported(
            f"{name}: a replicated operand must contract against the sharded "
            f"operand's shard dim; {replica.name}'s read does not walk the "
            f"contraction symbol {contraction_sym}"
        )
    # The same stick rule the both-sharded row-parallel shape enforces: the
    # contraction dim may be an innermost dim only if the shard boundary
    # falls on whole sticks.
    _check_shard_layout(
        f"{name} (operand {read.name})", in_size, op.get_dtype(), placement
    )
    op.shard_pinned_splits = {contraction_sym: placement.num_shards}
    # No shard_ring_reduction flag, as in _plan_row_parallel_matmul:
    # plain_reduction_k_split_domains returns early for structured
    # (batchmatmul) reductions, so the flag would be inert here.
    return True


def _plan_shard_local_reduction(
    graph: GraphLowering,
    op: ComputedBuffer,
    reads: list[MemoryDep],
    unsharded_reads: list[MemoryDep],
    write: MemoryDep,
    placement: ShardedPlacement,
) -> ShardedPlacement | None:
    """Admit a reduction of sharded operands; return the result placement.

    One sharded read and nothing else is the Phase-2 case
    (``sum``/``mean``/``max``/``min`` of one sharded operand). More reads
    than that are the matmul family (#6174, #6176, #6177): a fused
    multiply-accumulate whose contraction symbol is shared by every read
    (torch-spyre lowers ``bmm``/``mm`` as one ``Reduction`` node with two
    loaders, not a matmul template). The extra reads are either sharded on
    the same dim with the same shard count (batch-sharded bmm), or
    unsharded read-only replicas (row-sharded mm's plain weight, or
    column-parallel mm's plain input: an
    unsharded graph input or scalar constant, per
    ``_require_replica_source``). An unsharded read must not walk the
    shard dim -- every core reads all of it through ordinary unified
    addressing while the pinned split divides only the row dim.

    If the shard dim is kept in every sharded read, each core reduces only
    its own shards, so the result is sharded along the shard dim's position
    in the output and each output shard is written by the core that read
    the matching input shards.

    If the shard dim is reduced, the reduction is cross-shard and is planned
    for the ring (``_plan_cross_shard_reduction``); the result is unsharded
    and None is returned. Only the single-read case is planned for the ring;
    a multi-read cross-shard reduction (e.g. summing a batch-sharded matmul
    result over the batch) stays rejected.
    """
    name = op.get_name()
    _check_reduction_family(name, op.data, len(reads), unsharded_reads)
    s = placement.shard_dim
    # Sizes stay symbolic for the stride/extent identification below and are
    # concretized only where a layout or byte count is built.
    out_size = list(op.get_size())
    # Per-read dim/symbol analysis over the shared iteration space: the write
    # index carries the kept symbols of every read, so each read's dims are
    # identified against it separately. TODO(#7023): share one symbol finder
    # with spyre_kernel._non_unified_shard_dim instead of per-call sites.
    per_read = []
    for read in reads:
        in_buf = graph.get_buffer(read.name)
        in_size = list(in_buf.get_size())
        if in_buf.get_dtype() != op.get_dtype():
            raise Unsupported(
                f"{name}: non-unified kernels need operands and result of one "
                f"dtype; got {in_buf.get_dtype()} -> {op.get_dtype()}"
            )
        if _concrete_size(in_size)[s] % placement.num_shards:
            raise Unsupported(
                f"{name}: non-unified kernels need the shard dim to divide evenly"
            )
        reduced, kept, dim_symbol = _reduced_input_dims(
            name, read, write, in_size, len(reads) + len(unsharded_reads) > 1
        )
        per_read.append((read, in_size, reduced, kept, dim_symbol))
    # The one-dtype rule covers the unsharded reads too: an unsharded weight
    # of another dtype is caught here (type promotion usually makes the op
    # dtype differ first, but a cast folded into a loader would not).
    for dep in unsharded_reads:
        buf = graph.get_buffer(dep.name)
        if buf is None:
            # Fail closed like the rest of the planner: a read without a
            # buffer has no dtype to compare (#6855; the replica-source
            # check should have rejected it already, so this is defense
            # in depth).
            raise Unsupported(
                f"{name}: non-unified reduction reads {dep.name}, which has "
                "no buffer to check the dtype of"
            )
        if buf.get_dtype() != op.get_dtype():
            raise Unsupported(
                f"{name}: non-unified kernels need operands and result of one "
                f"dtype; got {buf.get_dtype()} -> {op.get_dtype()}"
            )
    shard_extents = {sympy.sympify(in_size[s]) for _, in_size, _, _, _ in per_read}
    if len(shard_extents) != 1:
        raise Unsupported(
            f"{name}: non-unified kernels need every operand's shard dim to "
            f"have the same extent; got {sorted(map(str, shard_extents))}"
        )
    if any(s not in kept for _, _, _, kept, _ in per_read):
        if unsharded_reads and _mm_family(op.data):
            if _plan_row_parallel_with_replica(
                graph, op, name, reads, unsharded_reads, per_read, placement, s
            ):
                return None
            raise Unsupported(
                f"{name}: a matmul with an operand sharded on its contraction "
                f"dim needs the other operand sharded on the contraction dim "
                f"too (the row-parallel shape), or a Replicate()d operand "
                f"opposite it; {unsharded_reads[0].name} is unsharded, and an "
                "unsharded operand is admitted only opposite an input "
                "sharded on its leading dim"
            )
        if len(reads) > 1 or unsharded_reads:
            raise Unsupported(
                f"{name}: cross-shard reductions over several operands "
                "are not supported (only one sharded operand may be reduced "
                "across the ring)"
            )
        _, in_size, reduced, _, dim_symbol = per_read[0]
        _plan_cross_shard_reduction(op, name, in_size, reduced, dim_symbol, placement)
        return None
    if len(reads) == 1 and not unsharded_reads:
        _, in_size, reduced, _, _ = per_read[0]
        stick_dim = len(in_size) - 1
        if stick_dim in reduced:
            raise Unsupported(
                f"{name}: non-unified reductions over the stick dim are not "
                "supported (they change the device layout of each shard)"
            )
    # For bmm-on-B the contraction dim of one operand is that operand's stick
    # dim: the input shard's layout is untouched (inputs are only read), and
    # the output keeps its own full stick dim, so the output's default shard
    # layout check below is the load-bearing one.
    # The shard dim must be the SAME iteration symbol in every read, so the
    # one pinned split divides every operand's batch on the shard boundaries.
    shard_syms = {kept[s] for _, _, _, kept, _ in per_read}
    if len(shard_syms) != 1:
        raise Unsupported(
            f"{name}: non-unified reductions need every operand's shard dim to "
            f"be the same iteration symbol; got {sorted(map(str, shard_syms))}"
        )
    (shard_sym,) = shard_syms
    # An unsharded read (row-sharded mm's weight, or column-parallel
    # mm's input) is addressed as in any
    # unified kernel: the pinned split divides only the row dim, which the
    # read's index must not walk, so every core reads all of it. Its source
    # was already checked (graph input or scalar constant,
    # _require_replica_source in plan_sharded_hbm).
    for dep in unsharded_reads:
        if shard_sym in dep.index.free_symbols:
            # A REPLICATED operand may walk the shard dim in a matmul whose
            # shard dim is kept: a batch-sharded bmm with a Replicate()d
            # batched operand -- the MoE combine's bmm(A_b, y_e) with the
            # per-expert token masks [E, T, W] Replicate()d against the
            # batch-sharded y_e (test_moe_block_with_device_combine_
            # matches_cpu; traced with fresh caches: the combine's bmm
            # takes this branch, and its .sum(0) is the cross-shard ring
            # on top, not a substitute for it), and the standalone 3-D
            # dispatch form, a batched routing matrix [E, T, F] against
            # expert-major activations [E, F, d] Shard(0)
            # (test_batch_sharded_bmm_admits_a_replica_walking_the_shard_
            # dim). A replica is ONE unified copy, and each core reading
            # its own slice of it through the unified address model is
            # ordinary addressing -- there are no per-core shard
            # boundaries in it to misread, which is what this check
            # guards for plain unified operands. A plain operand keeps
            # the rejection.
            # (This check runs only with the shard dim KEPT in every read:
            # the reduced case returned or raised above, so the split
            # divides a batch dim here, not a contraction.)
            if not (_mm_family(op.data) and dep.name in graph_replicas(graph)):
                raise Unsupported(
                    f"{name}: non-unified reductions read an unsharded operand "
                    f"({dep.name}) only whole; its index walks the shard dim, so "
                    "cores would need different slices of it (a Replicate()d "
                    "operand of a matmul whose shard dim it walks is admitted)"
                )
        # Defense in depth (no known failing case): an indirect read's
        # index can carry symbols from outside the iteration space; the
        # pointwise path's replica check rejects those, so does this. Size
        # symbols appear in the index as stride coefficients when a
        # non-shard dim is dynamic, so they are not foreign symbols.
        size_names = {
            str(s)
            for rng in dep.ranges.values()
            for s in getattr(sympy.sympify(rng), "free_symbols", ())
        }
        replica_buf = graph.get_buffer(dep.name)
        if replica_buf is not None:
            size_names |= {
                str(s)
                for extent in replica_buf.get_size()
                for s in getattr(sympy.sympify(extent), "free_symbols", ())
            }
        foreign = [
            s
            for s in dep.index.free_symbols
            if s not in dep.ranges and str(s) not in size_names
        ]
        if foreign:
            raise Unsupported(
                f"{name}: non-unified reductions read an unsharded operand "
                f"({dep.name}) only through the kernel's own iteration "
                f"variables (no indirect reads; got {sorted(map(str, foreign))})"
            )
    _, in_size, reduced, _, _ = per_read[0]
    # Output position of the shard dim: kept dims appear in the write index
    # in input order, and keepdim inserts size-1 dims for reduced ones.
    out_strides = [math.prod(out_size[d + 1 :]) for d in range(len(out_size))]
    coeff = write.index.coeff(shard_sym)
    out_dims = [
        d
        for d, extent in enumerate(out_size)
        if _same_extent(out_strides[d], coeff) and _same_extent(extent, in_size[s])
    ]
    if len(out_dims) != 1:
        raise Unsupported(
            f"{name}: cannot find the shard dim of the reduction result in "
            f"{write.index} (output shape {out_size})"
        )
    out_shard_dim = out_dims[0]
    expected = s if len(out_size) == len(in_size) else s - sum(r < s for r in reduced)
    if out_shard_dim != expected:
        # TODO(#6998; 3-D inputs and transposed weights): the remap
        # assumes the output rank is the input rank minus the reduced
        # dims, so a read through a leading
        # batch dim (a [B, T, d] activation against a 2-D weight) or a
        # transpose (F.linear's [out, in] weight read through w.t()) lands
        # the shard dim at an unexpected output position and fails here.
        # Positive once the remap tracks a read's dim mapping through
        # those; the rejections are pinned by tests in test_sharded_bmm.py.
        raise Unsupported(
            f"{name}: reduction result puts shard dim {s} at {out_shard_dim}, "
            f"expected {expected}"
        )
    if unsharded_reads:
        # The mixed matmul shapes: row-sharded (#6177, the input sharded on
        # its row dim, the weight an unsharded replica read whole) and
        # column-parallel (#6176, the weight sharded on the output-features
        # dim, the input an unsharded replica read whole).
        _check_mixed_matmul_output_dim(name, out_shard_dim, len(out_size))
    out_placement = ShardedPlacement(
        shard_dim=out_shard_dim,
        num_shards=placement.num_shards,
        shard_device_bytes=_shard_device_bytes(
            out_size, op.get_dtype(), out_shard_dim, placement.num_shards
        ),
    )
    for read, in_size, _, _, _ in per_read:
        # The placement's shard dim and count agree with every sharded
        # read's (checked in plan_sharded_hbm); only the per-shard byte
        # size differs per shape, which this check does not read.
        _check_shard_layout(
            f"{name} (operand {read.name})", in_size, op.get_dtype(), placement
        )
    _check_shard_layout(name, out_size, op.get_dtype(), out_placement)
    op.shard_pinned_splits = {shard_sym: placement.num_shards}
    return out_placement


def _describe_placements(placements: set[ShardedPlacement]) -> str:
    return " and ".join(
        f"Shard({p.shard_dim}) over {p.num_shards} shards "
        f"({p.shard_device_bytes} B each)"
        for p in sorted(
            placements,
            key=lambda p: (p.shard_dim, p.num_shards, p.shard_device_bytes),
        )
    )


def _require_replica_source(graph: GraphLowering, name: str, dep: MemoryDep) -> None:
    """An unsharded operand of a sharded op -- a pointwise op's broadcast
    input, a row-sharded mm's weight (#6177), or a column-parallel mm's
    input (#6176) -- must be a read-only
    replica that exists before the kernel runs: a scalar constant or a graph
    input. Anything computed in the graph would be placed (LX, HBM pool) by
    planning passes that know nothing about the shard plan, so it fails closed.
    """
    if dep.name in graph.graph_inputs or isinstance(
        graph.try_get_buffer(dep.name), SpyreConstantFallback
    ):
        return
    raise Unsupported(
        f"{name}: non-unified kernels admit an unsharded operand only when it "
        f"is a scalar constant or a graph input; {dep.name} is computed in the "
        "graph (compute it outside the compiled function and pass it in)"
    )


def _require_replica_read(
    graph: GraphLowering,
    name: str,
    dep: MemoryDep,
    write: MemoryDep,
    size: list[int],
) -> None:
    """The unsharded operand must be the op's shape, or broadcast to it.

    The operand keeps ordinary unified addressing: with the split pinned to
    the shard dim, core c reads the part of it that matches its shard (the
    whole operand when it does not span the shard dim: a scalar, or a bias
    broadcast along it). That is the addressing every unified multi-core
    kernel already uses, and the pinned split is checked against the same
    work-division constraints as any other split.

    What is admitted: right-aligned dims equal to the op's or 1, and an index
    built from the write's own iteration variables. Indirect reads (an index
    with a variable the write does not have) fail closed; affine reads over
    the write's own variables use ordinary unified addressing. A permuted
    read of a graph input does not get here: layout propagation turns it into
    a restickify buffer, which ``_require_replica_source`` rejects as computed
    in the graph (test_permuted_unsharded_operand_fails_at_compile).
    """
    buf = graph.get_buffer(dep.name)
    shape = list(buf.get_size()) if buf is not None else None
    if (
        shape is None
        or len(shape) > len(size)
        or any(
            not _same_extent(got, 1) and not _same_extent(got, want)
            for got, want in zip(shape, size[len(size) - len(shape) :])
        )
        or not dep.index.free_symbols <= write.index.free_symbols
    ):
        raise Unsupported(
            f"{name}: non-unified kernels read an unsharded operand ({dep.name}, "
            f"shape {shape}) only as the op's shape {size} or broadcast to it "
            "(no indirect reads)"
        )


def _plain_pointwise_index(
    name: str,
    index: sympy.Expr,
    ranges: dict,
    size: list[int],
    what: str,
) -> dict[int, sympy.Symbol]:
    """Dim -> symbol map when ``index`` is the plain contiguous walk of ``size``.

    Each dim of ``size`` with extent > 1 is identified by the one symbol in
    ``ranges`` whose coefficient is the dim's stride and whose range is its
    extent (the same identification ``_reduced_input_dims`` does for
    reductions and ``spyre_kernel._non_unified_shard_dim`` does at codegen).
    The index is plain when it is exactly those symbols at those strides and
    nothing else; a flipped, permuted, padded or otherwise reindexed access
    fails closed here -- its coefficients are not the strides of a
    contiguous walk, or it carries symbols no dim claims.

    Broadcast dims (extent 1) contribute nothing to a plain walk: an index
    that walks one is not plain either, and a size-1 dim claims no symbol.
    """
    strides = [math.prod(size[d + 1 :]) for d in range(len(size))]
    dim_symbol: dict[int, sympy.Symbol] = {}
    for d, extent in enumerate(size):
        if _same_extent(extent, 1):
            continue
        matches = [
            sym
            for sym, rng in ranges.items()
            if _same_extent(index.coeff(sym), strides[d]) and _same_extent(rng, extent)
        ]
        if len(matches) != 1:
            raise Unsupported(
                f"{name}: non-unified kernels need a plain contiguous "
                f"{what}; cannot find dim {d} of size {size} in {index} "
                f"(ranges {ranges})"
            )
        dim_symbol[d] = matches[0]
    expected = sympy.Integer(0)
    for d, sym in dim_symbol.items():
        expected = expected + strides[d] * sym
    walked = sorted(set(index.free_symbols) & set(ranges), key=str)
    residual = sympy.expand(index - sum(index.coeff(sym) * sym for sym in walked))
    if (
        residual != 0
        or set(walked) != set(dim_symbol.values())
        or len(set(dim_symbol.values())) != len(dim_symbol)
        or not all(
            _same_extent(index.coeff(sym), strides[d]) for d, sym in dim_symbol.items()
        )
    ):
        raise Unsupported(
            f"{name}: non-unified kernels need the {what} of a pointwise op "
            f"to be the plain contiguous walk of its own shape {size}, not a "
            f"relayout or reindexing; got {index}, expected {expected}"
        )
    return dim_symbol


def _box_pointwise_index(
    name: str,
    index: sympy.Expr,
    ranges: dict,
    size: list[int],
    box: list[int],
    what: str,
) -> tuple[dict[int, sympy.Symbol], list[int]]:
    """Dim -> symbol map and per-dim starts when ``index`` walks a box of ``size``.

    The box has extent ``box[d]`` on dim ``d`` (at most ``size[d]``) and
    starts at some offset: the index is ``_plain_pointwise_index``'s walk,
    each dim of box extent > 1 identified by the one symbol whose
    coefficient is the dim's stride in ``size`` and whose range is the box's
    extent, plus a constant. The constant splits uniquely into per-dim
    starts (the strides are those of a contiguous ``size``); the box must
    lie inside ``size``. With ``box == size`` every start is 0 and this is
    exactly the plain walk; an in-graph slice ``x[:, a:b]`` is a box.
    """
    strides = [math.prod(size[d + 1 :]) for d in range(len(size))]
    dim_symbol: dict[int, sympy.Symbol] = {}
    for d, extent in enumerate(box):
        if _same_extent(extent, 1):
            continue
        matches = [
            sym
            for sym, rng in ranges.items()
            if _same_extent(index.coeff(sym), strides[d]) and _same_extent(rng, extent)
        ]
        if len(matches) != 1:
            raise Unsupported(
                f"{name}: non-unified kernels need a plain contiguous "
                f"{what}; cannot find dim {d} of size {size} (box {box}) in "
                f"{index} (ranges {ranges})"
            )
        dim_symbol[d] = matches[0]
    walk = sympy.Integer(0)
    for d, sym in dim_symbol.items():
        walk = walk + strides[d] * sym
    walked = sorted(set(index.free_symbols) & set(ranges), key=str)
    offset = sympy.expand(index - sum(index.coeff(sym) * sym for sym in walked))
    concrete_size = _concrete_size(size)
    starts: list[int] = []
    if offset.is_Integer and int(offset) >= 0:
        starts = _split_start(int(offset), concrete_size)
    if (
        not starts
        or set(walked) != set(dim_symbol.values())
        or len(set(dim_symbol.values())) != len(dim_symbol)
        or any(
            st + e > n for st, e, n in zip(starts, _concrete_size(box), concrete_size)
        )
    ):
        raise Unsupported(
            f"{name}: non-unified kernels need the {what} of a pointwise op "
            f"to be the plain contiguous walk of its own shape {size} or of a "
            f"box {box} inside it, not a relayout or reindexing; got {index}, "
            f"expected {walk} plus a constant offset into the box"
        )
    return dim_symbol, starts


def _require_whole_stick_box(
    name: str,
    operand: str,
    size: list[int],
    dtype: torch.dtype,
    box: list[int],
    starts: list[int],
) -> None:
    """A box cut on the stick dim (the last) must be whole sticks.

    Each core reads its box from its own chunk at a constant device offset
    (``shard_box_offset_bytes``), so the box must start on a stick and cover
    whole sticks; a box that cuts a stick would need each stick repacked.
    """
    from torch_spyre._C import SpyreTensorLayout

    last = len(size) - 1
    if _same_extent(box[last], size[last]):
        return
    size = _concrete_size(size)
    box = _concrete_size(box)
    elems_per_stick = SpyreTensorLayout(size, dtype).device_size[-1]
    if starts[last] % elems_per_stick or box[last] % elems_per_stick:
        raise Unsupported(
            f"{name}: non-unified kernels read a box of a sharded operand only "
            f"in whole sticks of its last dim; {operand} {size} is read at "
            f"[{starts[last]}, {starts[last] + box[last]}) of dim {last}, which "
            f"cuts its {elems_per_stick}-element sticks"
        )


def _pointwise_shard_dim(
    name: str,
    operand: str,
    in_size: list[int],
    size: list[int],
    shard_dim: int,
    dtype: torch.dtype,
) -> int:
    """The op dim that a sharded operand's shard dim lands on.

    Same rank: the same dim (the broadcast rules are
    ``_require_sharded_pointwise_read``'s). A different rank is admitted
    only when the operand and the op have the same shape once their size-1
    dims are dropped -- an ``unsqueeze`` or ``squeeze`` of a non-shard dim
    inside the compiled function -- and the two shapes' default device
    layouts address the same bytes. The operand's walk is then the op's
    walk with unit dims in between, so the shard dim is the same non-unit
    dim of both, and each core's output shard has its input shards' byte
    order.

    That holds for an interior size-1 dim. A leading one (``unsqueeze(0)``)
    or one after the stick dim (``unsqueeze(-1)``) changes the default
    layout's dim order, so each shard would need a relayout; it fails closed,
    like a broadcast along a missing dim.
    """
    if len(in_size) == len(size):
        return shard_dim
    in_dims = [d for d, extent in enumerate(in_size) if not _same_extent(extent, 1)]
    op_dims = [d for d, extent in enumerate(size) if not _same_extent(extent, 1)]
    if (
        shard_dim not in in_dims
        or not all(_same_extent(in_size[a], size[b]) for a, b in zip(in_dims, op_dims))
        or len(in_dims) != len(op_dims)
    ):
        raise Unsupported(
            f"{name}: non-unified kernels need every sharded operand to have "
            f"the op's shape or broadcast to it, or to differ from it only by "
            f"size-1 dims (operand {operand} has shape {in_size}, the op's is "
            f"{size})"
        )
    from torch_spyre._C import SpyreTensorLayout

    from .spyre_kernel import _layout_addresses_same_bytes

    if not _layout_addresses_same_bytes(
        SpyreTensorLayout(_concrete_size(in_size), dtype),
        SpyreTensorLayout(_concrete_size(size), dtype),
    ):
        raise Unsupported(
            f"{name}: non-unified kernels admit a size-1 dim view of a sharded "
            f"operand only inside its shape; {operand} {in_size} -> {size} "
            "changes the device layout (a leading size-1 dim, or one after the "
            "stick dim, reorders each shard)"
        )
    return op_dims[in_dims.index(shard_dim)]


def _op_dim_placements(
    graph: GraphLowering,
    name: str,
    size: list[int],
    reads: list[MemoryDep],
    operand_placements: list[Placement],
) -> list[Placement]:
    """A pointwise op's operand placements with their shard dims moved to op
    dims (``_pointwise_shard_dim``), so ``combine_placements`` compares
    operands of different ranks by where they land: a ``[4, 1, 8n, 128]``
    Shard(2) intermediate and an unsqueezed ``[4, 8n, 128]`` Shard(1) input
    agree. Same-rank operands are unchanged.
    """
    out: list[Placement] = []
    for dep, p in zip(reads, operand_placements):
        if isinstance(p, ShardedPlacement):
            buf = graph.get_buffer(dep.name)
            in_size = list(buf.get_size())
            p = dataclasses.replace(
                p,
                shard_dim=_pointwise_shard_dim(
                    name, dep.name, in_size, size, p.shard_dim, buf.get_dtype()
                ),
            )
        out.append(p)
    return out


def _require_sharded_pointwise_read(
    graph: GraphLowering,
    name: str,
    dep: MemoryDep,
    write: MemoryDep,
    size: list[int],
    placement: ShardedPlacement,
    shard_sym: sympy.Symbol,
    op_shard_dim: int | None = None,
) -> None:
    """A sharded pointwise operand: the op's shape, broadcast to it, or a box.

    What is admitted: an operand of the op's rank whose every dim equals
    the op's, is 1 (a broadcast), or is larger (a box: an in-graph slice
    ``x[:, a:b]``), with the 1s and the boxes on non-shard dims only and the
    shard dim's extent equal to the op's, read with a contiguous index of
    the box (``_box_pointwise_index``; for no box, the plain walk) whose
    shard-dim symbol is the write's own shard symbol. Each core's shard
    then broadcasts or is sliced locally -- core c's slice of the iteration
    space covers exactly its shard of the operand on the shard dim and the
    operand's own extent, or the box's, on every other dim, so no data
    crosses chunks. A box on the last dim must be whole sticks; codegen
    starts each core's read at the box's offset into its own chunk
    (``shard_box_offset_bytes``).

    What fails closed, each with its own message:

    - a 1 on the shard dim: every core would need all of the operand; that
      operand belongs in ``to_sharded(x, Replicate())`` (#6658), which is
      read as a replica, not in ``Shard``;
    - a box on the shard dim (a slice of it): core c's part of the box
      would come from other cores' chunks;
    - a box that cuts sticks of the last dim;
    - a read whose index is not the plain contiguous walk of the operand's
      own shape: a flipped, permuted or otherwise reindexed read can send a
      core outside its shard even though its symbols are the write's own;
    - a shard dim the pinned split does not walk (the unwalked-symbol shape
      class of the #6702 incident);
    - a shard layout that is not whole device dims of whole sticks (a
      ``[1, 64]`` Shard(1) operand's shard is a padded stick no device dim
      divides into, so it stays rejected here).

    An operand of another rank is admitted only when it differs from the
    op's shape by size-1 dims alone (``_pointwise_shard_dim``): an in-graph
    ``unsqueeze``/``squeeze`` of a non-shard dim. Its shard dim then lands
    on op dim ``op_shard_dim`` (the operand's own shard dim when the ranks
    are equal). A lower-rank operand that broadcasts along a missing dim of
    extent > 1 stays rejected; broadcast it explicitly with a size-1 dim.
    """
    buf = graph.get_buffer(dep.name)
    in_size = list(buf.get_size()) if buf is not None else None
    if in_size is None:
        raise Unsupported(
            f"{name}: non-unified kernels need every sharded operand to have "
            f"the op's shape or broadcast to it, or to be read as a box inside "
            f"its own shape (operand {dep.name} has no buffer; the op's shape "
            f"is {size})"
        )
    s = placement.shard_dim
    concrete_in = _concrete_size(in_size)
    concrete_size = _concrete_size(size)
    if len(in_size) != len(size):
        op_s = _pointwise_shard_dim(name, dep.name, in_size, size, s, buf.get_dtype())
        if op_shard_dim is not None and op_s != op_shard_dim:
            raise Unsupported(
                f"{name}: sharded operand {dep.name}'s shard dim {s} lands on "
                f"op dim {op_s}, but the op is sharded on {op_shard_dim}"
            )
    elif any(got != 1 and got < want for got, want in zip(concrete_in, concrete_size)):
        raise Unsupported(
            f"{name}: non-unified kernels need every sharded operand to have "
            f"the op's shape or broadcast to it, or to be read as a box inside "
            f"its own shape (operand {dep.name} has shape {in_size}, the op's "
            f"is {size})"
        )
    else:
        op_s = s
        if op_shard_dim is not None and op_shard_dim != s:
            raise Unsupported(
                f"{name}: sharded operand {dep.name} is sharded on dim {s}, "
                f"but the op is sharded on {op_shard_dim}"
            )
    if concrete_in[s] > concrete_size[op_s]:
        raise Unsupported(
            f"{name}: non-unified kernels read a box of a sharded operand only "
            f"on non-shard dims; {dep.name} {in_size} is read with extent "
            f"{size[op_s]} on shard dim {s}, which would move data between "
            "cores"
        )
    if not _same_extent(in_size[s], size[op_s]):
        # The checks above leave only extent 1 here.
        raise Unsupported(
            f"{name}: non-unified kernels do not broadcast a sharded operand "
            f"along the shard dim ({dep.name} has extent 1 on shard dim {s}; "
            "every core would need all of it; pass it as "
            "to_sharded(x, Replicate()) instead, which every core reads as "
            "a replica)"
        )
    what = f"read of sharded {dep.name}"
    if len(in_size) == len(size):
        box = [1 if _same_extent(got, 1) else want for got, want in zip(in_size, size)]
        dim_symbol, starts = _box_pointwise_index(
            name, dep.index, dep.ranges, in_size, box, what
        )
        _require_whole_stick_box(name, dep.name, in_size, buf.get_dtype(), box, starts)
    else:
        dim_symbol = _plain_pointwise_index(name, dep.index, dep.ranges, in_size, what)
    if not set(dim_symbol.values()) <= set(write.index.free_symbols):
        raise Unsupported(
            f"{name}: non-unified kernels need sharded operands read with "
            f"the write's own iteration symbols; {dep.name} reads "
            f"{dep.index} over {dep.ranges} but the write is {write.index}"
        )
    if dim_symbol.get(s) != shard_sym:
        raise Unsupported(
            f"{name}: non-unified kernels need every sharded operand's shard "
            f"dim walked by the pinned split; {dep.name} walks "
            f"{dim_symbol.get(s)} on dim {s} but the split is {shard_sym}"
        )
    _check_shard_layout(
        f"{name} (operand {dep.name})", in_size, buf.get_dtype(), placement
    )


def _reject_declared_dynamic_dims(
    name: str, graph: GraphLowering, op_size: Sequence, reads: Sequence[MemoryDep]
) -> None:
    """Reject a ``to("spyre", dynamic=...)`` declaration on a sharded op.

    A declared dimension is sized at its maximum and advanced only by a
    ``for_each_tile`` loop's runtime trip count; sharded storage has no
    per-shard reservation and non-unified kernels do not run inside such a
    loop, so the geometry would be built for the maximum while the shard
    holds the call's size. Keep it fail-closed.
    """
    declared: dict[str, tuple[int, int, int]] = {}
    for expr in op_size:
        declared.update(declared_dims_in(expr))
    for dep in reads:
        buf = graph.get_buffer(dep.name)
        if buf is not None:
            for expr in buf.get_size():
                declared.update(declared_dims_in(expr))
    if declared:
        raise Unsupported(
            f"{name}: non-unified kernels do not support a declared dynamic "
            f'range over {sorted(declared)} (tensor.to("spyre", dynamic=...)) '
            f"on sharded operands: a declared size is a for_each_tile trip "
            "count, and sharded storage is not reserved at a maximum. Keep the "
            "dimension undeclared so it recompiles per size, or compile with "
            "dynamic=False"
        )


def _reject_symbolic_shard_dim(
    name: str,
    graph: GraphLowering,
    placement: ShardedPlacement,
    reads: Sequence[MemoryDep],
    placements: dict[str, ShardedPlacement],
    op_size: Sequence | None,
) -> None:
    """Reject a symbolic extent on the shard dim (a non-shard dim is fine).

    A symbolic non-shard dim only changes the shard-local shape, so the
    planner concretizes it to the compile's size and the layout guard
    recompiles every size. A symbolic shard dim is the extent every core's
    chunk and the pinned work split divide, which would need to be a runtime
    argument to the backend; non-unified kernels do not pass one, so fail
    closed.

    ``op_size`` is the op's own shape for a pointwise op, whose placement's
    shard dim is already remapped to the op dim; reductions check the sharded
    reads' own dims.
    """

    def check(where: str, shape: Sequence, dim: int) -> None:
        if not 0 <= dim < len(shape):
            return
        extent = sympy.sympify(shape[dim])
        if extent.free_symbols:
            raise Unsupported(
                f"{name}: non-unified kernels need the shard dim to have a "
                f"static extent; {where} is sharded on dim {dim} with extent "
                f"{extent}. A symbolic shard extent needs the per-shard size "
                "as a runtime argument, which is not supported yet. Keep the "
                "dynamic dimension on a non-shard dim, or compile with "
                "dynamic=False"
            )

    if op_size is not None:
        check("the op", op_size, placement.shard_dim)
    for dep in reads:
        p = placements.get(dep.name)
        if p is None:
            continue
        buf = graph.get_buffer(dep.name)
        check(f"operand {dep.name}", buf.get_size(), p.shard_dim)


def plan_sharded_hbm(graph: GraphLowering) -> None:
    """Pin the work split of ops on sharded operands to their shard plan.

    Admits two kinds of op whose sharded reads all have one placement (no
    redistribution between placements):

    - pointwise ops that read each sharded operand element for element,
      broadcast to the op's shape, or read a box of it (an in-graph slice),
      along non-shard dims (see ``_require_sharded_pointwise_read``), or
      differ from it only by size-1 dims (``_pointwise_shard_dim``); the
      output is sharded on the op dim the operands' shard dim lands on.
      They may also read unsharded operands as read-only replicas (see
      ``_require_replica_source`` and ``_require_replica_read``): a scalar
      constant, or a graph input of the op's shape or broadcast to it;
    - shard-local reductions (see ``_plan_shard_local_reduction``) of sharded
      operands; the output gets the remapped placement. The matmul family
      may read several sharded operands (batch-sharded bmm) and unsharded
      replicas (row-sharded mm with a plain weight #6177, column-parallel
      mm with a plain input #6176); single-read
      reductions keep rejecting unsharded reads.

    The output is allocated sharded. The split is ``{shard_dim: num_shards}``;
    ``work_distribution`` commits it instead of choosing one, and LX planning
    keeps it fixed.
    """
    placements = graph_placements(graph)
    if not placements:
        return
    replicas = graph_replicas(graph)
    # Cross-shard reductions planned for the ring: they read sharded storage
    # but produce an ordinary (unsharded) result.
    ring_reductions: set[str] = set()
    for op in all_ops(graph.operations):
        if not isinstance(op, ComputedBuffer):
            continue
        target = _mutation_target(op)
        if target is not None and target in placements:
            raise Unsupported(
                f"{op.get_name()}: in-place writes into sharded tensors are not "
                "supported by non-unified kernels"
            )
        rw = op_read_writes(op)
        reads = [dep for dep in rw.reads if isinstance(dep, MemoryDep)]
        operand_placements: list[Placement] = [
            placements.get(d.name) or replicas.get(d.name) for d in reads
        ]
        if isinstance(op.data, Pointwise):
            # Compare sharded operands by the op dim they land on (an in-graph
            # unsqueeze moves it). Symbolic non-shard dims are resolved to the
            # compile's size by _pointwise_shard_dim's concrete boundaries.
            operand_placements = _op_dim_placements(
                graph,
                op.get_name(),
                list(op.get_size()),
                reads,
                operand_placements,
            )
        # A row-parallel matmul candidate (#6175): a matmul-family reduction
        # with several sharded reads of one shard count. Whether it IS
        # row-parallel -- every read sharded on its own contraction dim, a
        # matched contraction pair -- is structural, decided per read in
        # _plan_row_parallel_matmul; the shard dims may then differ
        # numerically or coincide (the nn.Linear form). A candidate that
        # does not match falls back to the ordinary shard-local path below,
        # whose placement agreement and messages govern.
        #
        # Host coverage note: the three wiring pieces around this branch --
        # the candidate detection here, the no-unsharded-reads guard below,
        # and the fallback to the ordinary path -- are exercised only by
        # the device tests in tests/sharding/ (test_sharded_bmm.py), which
        # the GHA sharding job skips; the host unit tests cover
        # _plan_row_parallel_matmul itself. A regression in the wiring
        # therefore surfaces in the EMUL runs, not the host-only CI jobs.
        sharded_placements = [
            p for p in operand_placements if isinstance(p, ShardedPlacement)
        ]
        row_parallel_candidate = (
            isinstance(op.data, Reduction)
            and _mm_family(op.data)
            and len(sharded_placements) > 1
            and len({p.num_shards for p in sharded_placements}) == 1
        )
        placement = (
            sharded_placements[0]
            if row_parallel_candidate
            else combine_placements(op.get_name(), operand_placements)
        )
        if placement is None:
            continue
        name = op.get_name()
        # An unsharded tensor mutated in place from a sharded value, such as
        # b.add_(x_sharded) with b a replica. Functionalization writes the
        # sharded result (an intermediate) back into b's storage through a
        # MutationLayout op that reads it. Replicas are read-only: writing
        # sharded data into one has no defined semantics yet, so fail closed.
        # TODO: positive once writes into replicas are designed (#5820).
        if target is not None:
            raise Unsupported(
                f"{name}: in-place writes of sharded data into an unsharded "
                f"tensor ({target}) are not supported by non-unified kernels"
            )
        is_reduction = isinstance(op.data, Reduction)
        if not isinstance(op.data, Pointwise) and not is_reduction:
            raise Unsupported(
                f"{name}: non-unified kernels support pointwise ops and "
                "shard-local reductions only"
            )
        _reject_declared_dynamic_dims(name, graph, op.get_size(), reads)
        _reject_symbolic_shard_dim(
            name,
            graph,
            placement,
            reads,
            placements,
            list(op.get_size()) if isinstance(op.data, Pointwise) else None,
        )
        unsharded = [dep for dep in reads if dep.name not in placements]
        # Unsharded reads (pointwise replicas, or a mixed matmul's plain
        # operand)
        # must exist before the kernel runs. Whether a reduction may carry
        # one is decided by the matmul-family gate in
        # _plan_shard_local_reduction; single-read reductions reject them
        # there with their own message.
        for dep in unsharded:
            _require_replica_source(graph, name, dep)
        if any(not isinstance(dep, MemoryDep) for dep in rw.reads):
            raise Unsupported(
                f"{name}: non-unified kernels need plain pointwise reads "
                "(no aliasing or external indexing)"
            )
        if not config.bundle_symbolic_args:
            # The compute step must bind no I/O addresses: every core's start
            # address is a bundle input_arg, so a launch-time-bound kernel
            # cannot express the per-core shard addresses.
            raise Unsupported(
                f"{name}: non-unified kernels need BUNDLE_SYMBOLIC_ARGS=1"
            )
        _check_core_match(placement)
        if is_reduction:
            write = next(iter(rw.writes))
            sharded_reads = [dep for dep in reads if dep.name in placements]
            if not sharded_reads or not isinstance(write, MemoryDep):
                raise Unsupported(
                    f"{name}: non-unified reductions need a plain write of a "
                    "plain buffer"
                )
            # An unsharded read keeps the row-parallel admission out: an
            # epilogue fused into the reduction (a bias) would be added to
            # every core's partial and summed n times by the combine, so it
            # fails closed here and the ordinary path's messages govern.
            if (
                row_parallel_candidate
                and not unsharded
                and _plan_row_parallel_matmul(
                    graph,
                    op,
                    name,
                    sharded_reads,
                    [placements[d.name] for d in sharded_reads],
                    write,
                )
            ):
                ring_reductions.add(name)
                continue
            if row_parallel_candidate:
                # Not a matched contraction pair: the ordinary path decides,
                # starting with the placement agreement its messages are
                # known for (differing shard dims cannot combine). It cannot
                # return None here -- at least two reads are sharded.
                placement = combine_placements(name, operand_placements)
                if placement is None:
                    raise Unsupported(
                        f"{name}: non-unified reductions need a sharded operand"
                    )
            out_placement = _plan_shard_local_reduction(
                graph, op, sharded_reads, unsharded, write, placement
            )
            if out_placement is not None:
                placements[name] = out_placement
            else:
                ring_reductions.add(name)
            continue
        sharded_reads = [dep for dep in reads if dep.name in placements]
        op_size = list(op.get_size())
        size = _concrete_size(op_size)
        # The op's shard dim: where the operands' shard dim lands, moved by
        # an in-graph unsqueeze/squeeze of a non-shard dim if there is one.
        # combine_placements already compared the operands in op dims.
        op_shard_dim = placement.shard_dim
        if len(size) == 0 or size[op_shard_dim] % placement.num_shards:
            raise Unsupported(
                f"{name}: non-unified kernels need the shard dim to divide evenly"
            )
        # The result's own placement: its shard dim, and the per-shard bytes
        # of its own shape (a broadcast or unit-dim operand's differ).
        out_placement = ShardedPlacement(
            shard_dim=op_shard_dim,
            num_shards=placement.num_shards,
            shard_device_bytes=_shard_device_bytes(
                size, op.get_dtype(), op_shard_dim, placement.num_shards
            ),
        )
        write = next(iter(rw.writes))
        if not isinstance(write, MemoryDep):
            raise Unsupported(
                f"{name}: non-unified pointwise kernels need a plain write of "
                "a plain buffer"
            )
        # The write must be the plain contiguous walk of the op's shape: a
        # relayout (a padded or transposed copy) is not chunk-addressable,
        # and the shard symbol the split is pinned to is identified from it.
        write_dims = _plain_pointwise_index(
            name, write.index, write.ranges, op_size, "write"
        )
        sym = write_dims.get(op_shard_dim)
        if sym is None:
            raise Unsupported(
                f"cannot find the iteration dim for shard dim "
                f"{op_shard_dim} in {write.index} (ranges {write.ranges})"
            )
        for dep in sharded_reads:
            _require_sharded_pointwise_read(
                graph,
                name,
                dep,
                write,
                op_size,
                placements[dep.name],
                sym,
                op_shard_dim,
            )
        dtypes = {graph.get_buffer(d.name).get_dtype() for d in reads}
        if dtypes != {op.get_dtype()}:
            raise Unsupported(
                f"{name}: non-unified kernels need operands and result of one "
                f"dtype; got {sorted(map(str, dtypes))} -> {op.get_dtype()}"
            )
        _check_shard_layout(name, size, op.get_dtype(), out_placement)
        for dep in unsharded:
            _require_replica_read(graph, name, dep, write, op_size)
        op.shard_pinned_splits = {sym: placement.num_shards}
        placements[name] = out_placement
    # Only pinned non-unified ops may read sharded storage. Any other
    # consumer (a fallback op, an unshaped buffer) would compile as a unified
    # kernel over sharded storage and fail only at launch, with an error that
    # names neither the op nor the sharding: reject it here instead.
    for op in all_ops(graph.operations):
        if op.get_name() in placements or op.get_name() in ring_reductions:
            continue
        rw = op_read_writes(op)
        if any(dep.name in placements for dep in rw.reads):
            raise Unsupported(
                f"{op.get_name()}: non-unified kernels support pointwise ops and "
                "shard-local reductions on sharded operands only (this consumer "
                "of sharded storage is not one)"
            )


def touches_sharded_storage(graph: GraphLowering, op: Operation) -> bool:
    """Whether ``op`` reads or writes a buffer in the graph's shard plan."""
    placements = graph_placements(graph)
    if not placements:
        return False
    rw = op_read_writes(op)
    names = {op.get_name(), *(dep.name for dep in (*rw.reads, *rw.writes))}
    return not names.isdisjoint(placements)
