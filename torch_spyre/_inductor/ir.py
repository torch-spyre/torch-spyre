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

import abc
from typing import Any, Callable, Mapping, Optional, Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    from .pass_utils import PerCoreView


from sympy import Expr
import torch
from torch._inductor.utils import ir_dataclass
from torch._inductor.dependencies import index_vars_no_squeeze
from torch._inductor.ir import (
    FixedLayout,
    IRNode,
    Reduction,
    ReductionHint,
    TensorBox,
)
from torch_spyre._C import SpyreTensorLayout, get_device_size_in_bytes

from torch._inductor.codegen.wrapper import (
    PythonWrapperCodegen,
)
from torch._inductor.virtualized import V
import sympy
from torch.utils._ordered_set import OrderedSet
import torch._inductor.ir as ir
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.logging_utils import get_inductor_logger

logger = get_inductor_logger("ir")


@ir_dataclass
class SpyreReduction(Reduction):
    """
    This class extends Reduction with an op_info to enable spyre-specific information
    to be passed from lowering to codegen for reduction operations.

    We believe this is needed because reduction operations do not go through the same
    virtualized ops API as pointwise operations do after lowering.
    TODO: validate this belief.
    """

    op_info: Any

    @classmethod
    def create(  # type: ignore[override]
        cls,
        device: torch.device,
        dst_dtype: torch.dtype,
        src_dtype: torch.dtype,
        inner_fn: Callable[..., Any],
        ranges: Sequence[Expr],
        reduction_ranges: Sequence[Expr],
        reduction_type,
        op_info=None,
        reduction_hint: ReductionHint = ReductionHint.DEFAULT,
        input_node: Optional[IRNode] = None,
    ) -> TensorBox:
        return TensorBox.create(
            SpyreReduction(
                device=device,
                dtype=dst_dtype,
                inner_fn=inner_fn,
                ranges=ranges,
                reduction_ranges=reduction_ranges,
                reduction_type=reduction_type,
                src_dtype=src_dtype,
                reduction_hint=reduction_hint,
                op_info=op_info,
            )
        )


class FixedTiledLayout(FixedLayout):
    """
    A Tensor layout for a tensor that is on a Spyre device.
    It augments FixedLayout (the "host" tensor layout) with
    the device tensor layout and the information needed to map between them.
    """

    def __init__(
        self,
        device: torch.device,
        dtype: torch.dtype,
        size: list[Expr],
        stride: list[Expr],
        device_layout: SpyreTensorLayout,
        offset: Expr = sympy.Integer(0),
    ) -> None:
        super().__init__(device, dtype, size, stride, offset)
        self.device_layout: SpyreTensorLayout = device_layout
        self.allocation: dict[str, Any] = {}
        self.lx_view: Optional["PerCoreView"] = None

    def unallocated_copy(self) -> "FixedTiledLayout":
        """Copy host/device geometry without allocation or per-core ownership."""
        return FixedTiledLayout(
            self.device,
            self.dtype,
            list(self.size),
            list(self.stride),
            self.device_layout,
            offset=self.offset,
        )

    def __str__(self) -> str:
        device_index_str = "" if self.device.index is None else f":{self.device.index}"
        return (
            f"{type(self).__name__}('{self.device.type}{device_index_str}', {self.dtype}, "
            f"size={self.size}, stride={self.stride}, device_layout={self.device_layout})"
        )

    __repr__ = __str__


def _resize_device_layout(
    orig_stl,
    old_host_size: list[int],
    new_host_size: list[int],
    stick_host_dim: int | None = None,
    old_host_stride: list[int] | None = None,
    new_host_stride: list[int] | None = None,
    non_stick_host_dims: Mapping[int, int] | None = None,
):
    """Derive a new SpyreTensorLayout for a host buffer shrunk by tiling.

    The buffer is the same physical allocation; coarse tiling narrows the
    per-tile iteration range, so ``device_size`` entries for non-stick dims
    shrink to the smaller per-tile extents.  Raises ``ValueError`` if any host
    dim grows: growing back is ambiguous where the tile has two host dims of
    extent 1.

    Padding (#6824): a device dim may be longer than its host dim, with
    ``valid_elements`` recording the real count. A shrunk dim gets the new host
    extent as both its device extent and its valid count, so its padding goes
    (the tile covers host elements only). A dim whose host extent does not
    change keeps its device extent, padding included.

    ``stride_map`` semantics: a value of ``0`` means "every access lands at
    host coordinate zero along this dimension; its stride is undefined."  This
    covers size-1 dims (broadcast collapsed to one element), broadcast dims
    with device_size > 1 (every device coordinate reads the same host element),
    and gap dims inserted by padding.  For non-contiguous (transposed / col-major)
    dims, the *physical* stride on device is invariant to resizing, so it is
    left unchanged.

    Device-dim classification (as produced by ``get_generic_stick_layout``):

    * **inner stick** (always ``j == ndev-1``) — ``device_size`` is always
      ``elems_per_stick``; left unchanged.  ``stride_map`` updated only if the
      stick host dim is contiguous.
    * **non-stick dim** — one device dim per non-stick host dim.  Taken from
      ``non_stick_host_dims`` when the caller knows it; otherwise matched to
      host dim ``p`` by size (the dim's valid count when ``valid_elements``
      records it on its own, else ``device_size[j]``, equal to
      ``old_host_size[p]``), with ``stride_map[j]`` used as a tiebreaker when
      two host dims share the same size.  ``device_size`` updated to
      ``new_host_size[p]`` if that differs from ``old_host_size[p]``.
      ``stride_map`` updated iff ``orig_sm[j] == old_hs[p]`` (contiguous).
    * **stick tile-count** — ``ceil(old_host_size[p*] / eps)`` device elements
      spanning the stick host dim ``p*``, or more when the stick dim is padded
      (the stick group's valid count then still equals ``old_host_size[p*]``).
      Updated to ``ceil(new_host_size[p*] / eps)`` if ``p*`` shrinks.  Same
      stride-update rule as non-stick.  Of size 1 when ``p*`` is at most one
      stick long, told from a singleton by its ``stride_map`` (never ``0``).
    * **singleton** (``device_size == 1, stride_map == 0``) — either a sparse
      placeholder (no corresponding host dim) or a non-stick dim tiled to
      extent 1.  Left as-is when there is no host dim to match; matched by
      size-1 to a host dim of size 1 when one exists.

    ``p*`` (the stick host dim) is identified by elimination: the unique host
    dim *not* matched as a non-stick dim.  When a reduction collapses the stick
    axis, all host dims are matched as non-stick and ``pstar`` is ``None``; in
    that case Passes 3 and 4 are skipped (tile-count and inner-stick entries are
    frozen at their collapsed values).

    ``stick_host_dim`` (optional): the authoritative stick host-dim index,
    supplied by callers that know it from named-dim identity.  When given, it is
    used directly as ``p*`` and is excluded from the non-stick candidate pool,
    which resolves same-size-dim collisions (transposed layouts where two host
    dims share a size, e.g. flash-attention QK^T with ``Sq == Skv`` — issue
    #3116) without relying on the ambiguous size-elimination + contiguous-stride
    tiebreak.  When ``None``, the stick host dim is found by elimination.

    ``non_stick_host_dims`` (optional): ``{device dim: host dim}`` for non-stick
    device dims whose host dim the caller knows from coordinate identity
    (``_non_stick_host_dims``). Those dims skip the size match, which a padded
    dim fails and two dims of equal size make ambiguous; their host dims are
    taken out of the other dims' candidates. The map is ignored as a whole
    when it is inconsistent with the layout: a device dim that is the inner
    stick or out of range, a host dim out of range, named twice, or equal to
    ``stick_host_dim``, or a device extent smaller than its host extent. That
    is the only extent check: a named dim whose device extent is larger than
    its host extent is taken as padding, whether or not ``valid_elements``
    records it, which holds for every layout ``SpyreTensorLayout`` builds.

    ``old_host_stride`` / ``new_host_stride`` (optional, given together): the
    buffer's own host strides before and after the resize.  The ``stride_map``
    entry of a non-stick device dim is the host stride of the host dim it
    walks, so the real strides name that host dim exactly.  Without them the
    contiguous strides of the two sizes stand in, and they name the wrong one
    for a buffer written in a permuted order: of two host dims of equal size
    the tiebreak then picks the other, and the resize shrinks the wrong device
    dim.

    Multi-pass algorithm:

    * **Pass 1**: take the dims ``non_stick_host_dims`` names, then match the
      other non-inner-stick device dims to host dims by size.
      Size-1 dims with ``stride_map == 0`` match only to host dims of size 1;
      other size-1 dims are tile-count.  Size > 1 dims match by valid count
      (or ``device_size``) ``== old_host_size[p]``, with stride as tiebreaker
      when sizes collide.  Unmatched dims are candidates for tile-count.
    * **Pass 1b**: fix tile-count / size collisions.  When
      ``ceil(old_host_size[p*] / eps) == old_host_size[q]`` for some non-stick
      dim ``q``, the tile-count dim and dim ``q`` have the same size and Pass 1
      may have provisionally claimed the tile-count dim as a non-stick dim.
      Pass 1b corrects this after ``p*`` is provisionally known: a provisional
      match is reclassified as tile-count when its stride also mismatches the
      expected contiguous non-stick stride.  Dims from ``non_stick_host_dims``
      are never reclassified.
    * **Pass 2**: update non-stick dims (``matched_host``).
    * **Pass 3**: validate and update tile-count dims (``unmatched_j``).
    * **Pass 4**: update inner stick (``j == ndev-1``).

    ``device_dtype`` and ``element_arrangement`` are copied verbatim from
    ``orig_stl``, preserving EXX2/QFP8/DL16 layouts.

    Raises ``RuntimeError`` if any non-stick device dim matches ambiguously, or
    if the stick host dim cannot be uniquely determined by elimination.
    """
    from torch._inductor.ir import FlexibleLayout

    if any(n > o for o, n in zip(old_host_size, new_host_size, strict=True)):
        raise ValueError(
            f"_resize_device_layout only shrinks, but was asked to resize "
            f"{old_host_size} to {new_host_size}"
        )

    orig_sm = list(orig_stl.stride_map)
    orig_ds = list(orig_stl.device_size)
    eps = orig_stl.elems_per_stick()
    ndev = len(orig_sm)
    ndim = len(old_host_size)

    # Trust a caller-provided stick_host_dim only when it is consistent with the
    # device tile-count structure: the stick host dim must have a corresponding
    # tile-count device dim of size ceil(size/eps).  Identity recovery can be
    # imperfect for permuted layouts (an ambiguous inner-stick coordinate match),
    # and a wrong label would otherwise *override* correct size-based inference
    # and break reconstruction.  When it does not validate, drop it and fall back.
    if stick_host_dim is not None:
        if not (0 <= stick_host_dim < ndim):
            stick_host_dim = None
        else:
            expected_tc = -(-int(old_host_size[stick_host_dim]) // eps)  # ceil
            if expected_tc not in orig_ds[:-1]:
                stick_host_dim = None

    # Validate the caller's coordinate identity the same way: a map that does
    # not fit the layout is dropped as a whole, falling back to inference.
    known: dict[int, int] = dict(non_stick_host_dims or {})
    if known and not (
        all(0 <= j < ndev - 1 for j in known)
        and all(0 <= p < ndim for p in known.values())
        and len(set(known.values())) == len(known)
        and stick_host_dim not in known.values()
        and all(orig_ds[j] >= old_host_size[p] for j, p in known.items())
    ):
        known = {}

    def _single_dim_count(j: int) -> int:
        """Dim ``j``'s valid count where it is recorded for ``j`` alone, else
        its device extent. Differs from the device extent only for a padded
        dim, whose count is its host extent."""
        return orig_stl.valid_elements.get((j,), orig_ds[j])

    assert (old_host_stride is None) == (new_host_stride is None)
    if old_host_stride is None or new_host_stride is None:
        old_host_stride = FlexibleLayout.contiguous_strides(old_host_size)
        new_host_stride = FlexibleLayout.contiguous_strides(new_host_size)
    old_hs = [int(s) for s in old_host_stride]
    new_hs = [int(s) for s in new_host_stride]

    new_ds = list(orig_ds)
    new_sm = list(orig_sm)

    # Pass 1: see docstring.
    matched_host = {}  # j → p (non-stick matches, provisional for size>1)
    unmatched_j = []  # device dims not matched → tile-count / placeholder

    # Host dims named by coordinate identity are never another dim's match.
    excluded = set(known.values())
    if stick_host_dim is not None:
        # The authoritative stick host dim is never a non-stick match.
        excluded.add(stick_host_dim)
    for j in range(ndev - 1):  # j == ndev-1 is always inner stick
        if j in known:
            matched_host[j] = known[j]
            continue
        dsz = orig_ds[j]
        if dsz == 1 and orig_sm[j] != 0:
            # A host dim of extent 1 always has stride_map 0: this is the
            # tile count of a stick host dim at most one stick long.
            unmatched_j.append(j)
        elif dsz == 1:
            size1_cands = [
                p for p in range(ndim) if old_host_size[p] == 1 and p not in excluded
            ]
            if len(size1_cands) == 1:
                matched_host[j] = size1_cands[0]
            # else: sparse placeholder with no host counterpart — skip silently.
        else:
            # A padded dim's device extent exceeds its host extent; its valid
            # count does not.
            count = _single_dim_count(j)
            # Removing the known stick host dim resolves same-size collisions
            # (e.g. flash-attn QK^T with Sq == Skv, issue #3116) without falling
            # back to the contiguous-stride tiebreak.
            size_cands = [
                p
                for p in range(ndim)
                if old_host_size[p] == count and p not in excluded
            ]
            if len(size_cands) == 1:
                # provisional; may be reclassified as tile-count in Pass 1b
                matched_host[j] = size_cands[0]
            elif len(size_cands) > 1:
                stride_cands = [p for p in size_cands if old_hs[p] == orig_sm[j]]
                if len(stride_cands) == 1:
                    matched_host[j] = stride_cands[0]
                else:
                    unmatched_j.append(j)
            else:
                unmatched_j.append(j)  # no size match → tile-count

    # Provisional pstar by elimination (before Pass 1b corrections).
    def _find_pstar(matched):
        matched_p = set(matched.values())
        unmatched_all = [p for p in range(ndim) if p not in matched_p]
        if not unmatched_all:
            return None, unmatched_all
        pstar_cands = [p for p in unmatched_all if old_host_size[p] > 1]
        if not pstar_cands:
            pstar_cands = unmatched_all
        if len(pstar_cands) != 1:
            return None, unmatched_all  # ambiguous
        return pstar_cands[0], unmatched_all

    pstar_provisional, _ = _find_pstar(matched_host)

    # Pass 1b: reclassify tile-count/size collisions; see docstring.
    if pstar_provisional is not None:
        expected_tc = -(-old_host_size[pstar_provisional] // eps)
        for j in list(matched_host):
            p = matched_host[j]
            if (
                j not in known
                and orig_ds[j] > 1
                and orig_sm[j] != old_hs[p]
                and orig_ds[j] == expected_tc
            ):
                del matched_host[j]
                unmatched_j.append(j)

    # Final pstar after Pass 1b corrections.
    matched_p = set(matched_host.values())
    unmatched_all = [p for p in range(ndim) if p not in matched_p]
    pstar: int | None
    if stick_host_dim is not None:
        # Authoritative stick host dim from named-dim identity — no inference by
        # elimination. It must not also have been matched as a non-stick dim.
        if stick_host_dim not in unmatched_all:
            raise RuntimeError(
                f"_resize_device_layout: caller-provided stick_host_dim="
                f"{stick_host_dim} was matched as a non-stick device dim "
                f"(matched_host={matched_host}) in {orig_stl!r} "
                f"(old_host_size={old_host_size}). Inconsistent dim identity."
            )
        pstar = stick_host_dim
    elif not unmatched_all:
        # Reduction output: stick dim eliminated, pstar=None.
        # unmatched_j must be empty — no device dims should be unclaimed.
        if unmatched_j:
            raise RuntimeError(
                f"_resize_device_layout: stick host dim is absent from "
                f"old_host_size={old_host_size} but device dims {unmatched_j} "
                f"could not be matched as non-stick dims in {orig_stl!r}. "
                f"This layout is not supported by the device-native reconstruction."
            )
        pstar = None
    else:
        pstar_cands = [p for p in unmatched_all if old_host_size[p] > 1]
        if not pstar_cands:
            pstar_cands = unmatched_all
        if len(pstar_cands) != 1:
            raise RuntimeError(
                f"_resize_device_layout: cannot uniquely identify the stick host dim "
                f"by elimination in {orig_stl!r} (old_host_size={old_host_size}); "
                f"unmatched host dims={unmatched_all} "
                f"(non-singleton candidates={pstar_cands}), "
                f"non-stick device dims={matched_host}. "
                f"This layout is not supported by the device-native reconstruction."
            )
        pstar = pstar_cands[0]

    # Pass 2: update non-stick dims.
    for j, p in matched_host.items():
        # A dim that keeps its host extent keeps its device extent, padding
        # included; a shrunk one is exactly as long as the tile.
        if new_host_size[p] != old_host_size[p]:
            new_ds[j] = new_host_size[p]
        if new_host_size[p] == 1:
            new_sm[j] = 0
        elif orig_sm[j] == old_hs[p]:
            new_sm[j] = new_hs[p]
        # else: non-contiguous stride; physical layout is invariant — leave unchanged.

    # Build new valid_elements: for dims matched to a host dim, update the count
    # to the new host size; dims not matched (inner stick, size-1 placeholders)
    # keep their existing valid count.
    new_ve: dict[tuple[int, ...], int] = {}
    for key, val in orig_stl.valid_elements.items():
        matched_dev = [d for d in key if d in matched_host]
        if matched_dev:
            new_ve[key] = new_host_size[matched_host[matched_dev[0]]]
        else:
            new_ve[key] = val

    if pstar is None:  # reduction output: tile-count / inner-stick entries frozen
        return SpyreTensorLayout(
            new_ds, new_sm, orig_stl.device_dtype, new_ve, orig_stl.element_arrangement
        )

    # Pass 3: update tile-count dims (unmatched_j — all must equal expected
    # tile-count, or be padded past it). Where a non-stick host dim Pass 1 left
    # unmatched has that size too, the dim may be that host dim's instead,
    # which resizing it as the tile count would leave at full size: only the
    # stride tells them apart.
    expected_tc = -(-old_host_size[pstar] // eps)  # ceil division
    inner = ndev - 1

    def _is_padded_tile_count(j: int) -> bool:
        """Whether dim ``j`` holds more sticks than the stick host dim needs,
        with the stick group's valid count saying the extra sticks are
        padding."""
        if orig_ds[j] <= expected_tc:
            return False
        stick_counts = [
            count
            for group, count in orig_stl.valid_elements.items()
            if j in group and inner in group
        ]
        return stick_counts == [old_host_size[pstar]]

    # A tile-count dim steps its host dim a stick at a time, or the whole dim
    # when that is shorter (as SpyreTensorLayout builds it).
    old_tc_scale = min(eps, old_host_size[pstar])
    new_tc_scale = min(eps, new_host_size[pstar])
    tc_stride = old_tc_scale * old_hs[pstar]
    for j in unmatched_j:
        ambiguous = any(
            p != pstar and p not in matched_p and old_host_size[p] == orig_ds[j]
            for p in range(ndim)
        )
        is_tile_count = orig_ds[j] == expected_tc or _is_padded_tile_count(j)
        if not is_tile_count or (ambiguous and orig_sm[j] != tc_stride):
            raise RuntimeError(
                f"_resize_device_layout: device dim {j} "
                f"(stride_map={orig_sm[j]}, device_size={orig_ds[j]}) was not "
                f"matched as a non-stick dim and is not the tile-count dim "
                f"(size {expected_tc}, stride_map {tc_stride}) of "
                f"stick host dim {pstar} "
                f"(old_host_size={old_host_size}) in {orig_stl!r}. "
                f"This layout is not supported by the device-native reconstruction."
            )
        # As for a non-stick dim: padding stays unless the stick dim shrinks.
        if new_host_size[pstar] != old_host_size[pstar]:
            new_ds[j] = -(-new_host_size[pstar] // eps)  # ceil division
        if new_host_size[pstar] == 1:
            new_sm[j] = 0
        elif orig_sm[j] == tc_stride:
            new_sm[j] = new_tc_scale * new_hs[pstar]
        # else: non-contiguous stick; physical stride invariant.

    # Pass 4: inner stick (j == ndev-1) — device_size is always eps, update stride only.
    j = ndev - 1
    if new_host_size[pstar] == 1:
        new_sm[j] = 0
    elif orig_sm[j] == old_hs[pstar]:
        new_sm[j] = new_hs[pstar]
    # else: non-contiguous stick; physical stride invariant.

    # Update the stick group's valid count to the new stick host dim size.
    for key in list(new_ve):
        if j in key:
            new_ve[key] = new_host_size[pstar]

    return SpyreTensorLayout(
        new_ds, new_sm, orig_stl.device_dtype, new_ve, orig_stl.element_arrangement
    )


def _register_shared_buffer(node: ir.ExternKernel) -> str:
    """Register the buffer of a node the runtime serves from a cache.

    The cached tensor is shared across forward passes, so its storage must
    never be written. Inductor would otherwise free the buffer after its last
    use and hand the storage to a later buffer (``allow_buffer_reuse``) or to a
    kernel's output (in-place updates); ``never_reuse_buffers`` refuses both.
    ``should_allocate() == False`` does not: it only stops Inductor from
    allocating this buffer.
    """
    name = V.graph.register_buffer(node)
    V.graph.never_reuse_buffers.add(name)
    return name


class SpyreConstantFallback(ir.ExternKernel):
    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        wrapper.generate_const_tensor_fallback(self)

    def should_allocate(self) -> bool:
        return False

    def get_mutation_names(self) -> Sequence[str]:
        return []

    def get_unbacked_symbol_defs(self) -> OrderedSet[sympy.Symbol]:
        return OrderedSet()

    def __init__(
        self, op_overload: torch._ops.OpOverload, value, dtype, device
    ) -> None:
        cpp_kernel_name = "aoti_torch_constant"
        layout = FixedLayout(device, dtype, [], [])
        super().__init__(
            None,
            layout,
            [],
            (value,),
            python_kernel_name="torch.ops.spyre.constant",
            cpp_kernel_name=cpp_kernel_name,
            op_overload=op_overload,
        )
        self.name = _register_shared_buffer(self)
        V.graph.register_operation(self)


class SpyreArangeFallback(ir.ExternKernel):
    """IR node for a cacheable coordinate: a ramp, or a mask's row coordinate.

    Emits ``spyre_arange_tensor``, which memoizes coordinates up to a bounded
    length across forward passes, so the construction cost is paid once per
    ``(dtype, device)`` and form rather than on every call.  ``column`` selects
    the form: ``False`` for the ``[length]`` ramp, ``True`` for the
    ``[length, 1]`` row coordinate.

    Shares ``SpyreConstantFallback``'s contract: the runtime returns a shared
    tensor, so ``should_allocate()`` is False, the node declares no mutation
    names, and its buffer is never offered for reuse
    (``_register_shared_buffer``).
    """

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        wrapper.generate_arange_tensor_fallback(self)

    def should_allocate(self) -> bool:
        return False

    def get_mutation_names(self) -> Sequence[str]:
        return []

    def get_unbacked_symbol_defs(self) -> OrderedSet[sympy.Symbol]:
        return OrderedSet()

    def __init__(
        self,
        op_overload: torch._ops.OpOverload,
        length,
        dtype,
        device,
        column: bool = False,
    ) -> None:
        # A coordinate is a real buffer produced outside any kernel, so it
        # carries its device layout from the start rather than acquiring one in
        # finalize_layouts: no propagation step would assign it one.  For the
        # ramp the ordinary contiguous stick layout is what makes the cached
        # tensor interchangeable with a freshly constructed one; for the column
        # the stick sits on the trailing extent-1 dim, which is what gives a
        # comparison against a ramp a feasible assignment.
        size = [length, 1] if column else [length]
        device_layout = SpyreTensorLayout(size, dtype)
        layout = FixedTiledLayout(
            device,
            dtype,
            [sympy.Integer(v) for v in size],
            [sympy.Integer(1)] * len(size),
            device_layout,
        )
        super().__init__(
            None,
            layout,
            [],
            (length, column),
            python_kernel_name="torch.ops.spyre.arange",
            cpp_kernel_name="aoti_torch_arange",
            op_overload=op_overload,
        )
        self.name = _register_shared_buffer(self)
        V.graph.register_operation(self)


class SpyreDtypeAlias(ir.NopKernel):
    """A view of a buffer's device bytes as a dtype of another width.

    ``x.view(dtype)`` between widths (int32 and int16, say) changes no byte, so
    it runs no kernel: the output names the storage of ``inputs[0]``, and the
    wrapper binds it with the eager ``aten.view.dtype``, a metadata-only view.
    As a ``NopKernel`` it is hoisted ahead of a SuperDSC bundle instead of
    ending one (see ``fusion._is_vetted_nop``).

    Contract: the base is a whole contiguous buffer, and the alias's device
    layout is the base's committed one at the new width (``dtype_alias_layout``);
    ``finalize_layouts`` raises Unsupported where there is none. Both buffers
    stay in plain HBM, since each kernel reaches them through its own wrapper
    tensor.
    """

    @classmethod
    def create(cls, base: ir.Buffer, dtype: torch.dtype) -> TensorBox:
        size = list(base.get_size())
        src_bytes = base.get_dtype().itemsize
        size[-1] = size[-1] * src_bytes // dtype.itemsize
        alias = cls(
            name=None,
            layout=FixedLayout(
                base.get_device(),
                dtype,
                size,
                ir.FlexibleLayout.contiguous_strides(size),
            ),
            inputs=[base],
        )
        alias.name = V.graph.register_buffer(alias)
        V.graph.register_operation(alias)
        # Either name's storage is the other's, so neither may be handed on.
        V.graph.never_reuse_buffers.update((alias.name, base.get_name()))
        _dtype_alias_names(V.graph).update((alias.name, base.get_name()))
        return TensorBox.create(alias)

    def base_name(self) -> str:
        return self.input_name(0)

    def should_allocate(self) -> bool:
        return True

    def get_inputs_that_alias_output(self) -> Sequence[str]:
        return [self.base_name()]

    def get_read_writes(self):
        # Like a concat buffer, the alias reads nothing: its readers depend on
        # the base's writer directly (register_dtype_alias_deps). A read here
        # would close a cycle through any bundle holding both.
        rw = super().get_read_writes()
        return type(rw)(reads=OrderedSet(), writes=rw.writes, index_exprs=OrderedSet())


def dtype_alias_layout(base_stl, src: torch.dtype, dst: torch.dtype):
    """The device layout of a dtype alias over a base laid out as ``base_stl``.

    The alias names the same bytes, so only the element width changes: the
    stick holds as many bytes, each host stride counts ``ratio`` times as many
    elements, and the valid count of the stick dim's group grows by ``ratio``.
    Returns None where that is not a layout: a stick not along the last host
    dim, an arrangement other than STANDARD, or counts that do not divide.
    """
    from torch_spyre._C import ElementArrangement, SpyreTensorLayout

    if base_stl.element_arrangement != ElementArrangement.STANDARD:
        return None
    sizes, strides = list(base_stl.device_size), list(base_stl.stride_map)
    if strides[-1] != 1:
        return None
    num, den = src.itemsize, dst.itemsize

    def scaled(n: int) -> int:
        if (n * num) % den:
            raise ValueError(n)
        return n * num // den

    stick = len(sizes) - 1
    try:
        new_strides = [s if s in (0, 1) else scaled(s) for s in strides[:-1]] + [1]
        new_sizes = sizes[:-1] + [scaled(sizes[-1])]
        valid = {
            tuple(dims): (scaled(n) if stick in dims else n)
            for dims, n in base_stl.valid_elements.items()
        }
    except ValueError:
        return None
    fmt = SpyreTensorLayout([new_sizes[-1]], dst).device_dtype
    return SpyreTensorLayout(new_sizes, new_strides, fmt, valid)


def committed_dtype_alias_layout(graph, alias: SpyreDtypeAlias):
    """The alias's device layout: its base's committed bytes at the alias's width."""
    base = graph.get_buffer(alias.base_name())
    base_layout = base.get_layout()
    stl = None
    if isinstance(base_layout, FixedTiledLayout):
        stl = dtype_alias_layout(
            base_layout.device_layout, base.get_dtype(), alias.get_dtype()
        )
    if stl is None:
        # TODO: restickify the base to a layout an alias can name instead.
        raise Unsupported(
            f"view of {base.get_name()} as {alias.get_dtype()}: its device layout "
            "has no counterpart at the new width"
        )
    return stl


def _dtype_alias_names(graph) -> set[str]:
    if not hasattr(graph, "_spyre_dtype_alias_names"):
        graph._spyre_dtype_alias_names = set()
    return graph._spyre_dtype_alias_names


def dtype_alias_names(graph) -> frozenset[str]:
    """Every SpyreDtypeAlias output and the base it views: plain HBM buffers.

    Recorded at lowering, so a name dead-code elimination removed may remain.
    """
    return frozenset(getattr(graph, "_spyre_dtype_alias_names", ()))


def register_dtype_alias_deps(graph) -> None:
    """Make every reader of a SpyreDtypeAlias depend on the alias's base.

    Also checks that each alias still names its base's bytes: passes after
    ``finalize_layouts`` may relayout a buffer, and an alias left on the old
    layout would read the base's bytes in the wrong order.
    """
    from .loop_node import all_ops

    aliases = [
        op for op in all_ops(graph.operations) if isinstance(op, SpyreDtypeAlias)
    ]
    if not aliases:
        return
    for alias in aliases:
        if alias.get_layout().device_layout != committed_dtype_alias_layout(
            graph, alias
        ):
            # TODO: re-derive the alias layout, or restickify for its readers,
            # once a pass is found to relayout a viewed base.
            raise Unsupported(
                f"view {alias.get_name()} of {alias.base_name()}: the base's device "
                "layout changed after finalize_layouts"
            )
    base_of = {alias.get_name(): alias.base_name() for alias in aliases}
    for op in all_ops(graph.operations):
        try:
            reads = {dep.name for dep in op.get_read_writes().reads}
        except NotImplementedError:
            reads = set(op.get_read_names())
        for name in reads & base_of.keys():
            graph.additional_star_deps[op.get_name()].add(base_of[name])


class SpyreEmptyFallback(ir.ExternKernel):
    """IR node for spyre.empty — emits spyre_empty_with_layout via make_buffer_allocation.

    should_allocate() returns True so the wrapper calls make_buffer_allocation.
    SpyrePythonWrapperCodegen.make_buffer_allocation emits
    spyre_empty_with_layout(size, stride, dtype, device_layout, device) when the
    layout is a FixedTiledLayout; the placeholder FixedLayout set at construction
    time must be replaced with a FixedTiledLayout before codegen runs.  This upgrade
    happens via finalize_layouts (the pre-stickify for_each_tile path) or
    lower_pad_sequence (post-stickify span-overflow path).  If the layout is never
    upgraded the wrapper falls back to the generic CPU allocator, which is incorrect
    on Spyre.
    codegen() is a no-op because the allocation IS the result — there is no
    separate kernel call.
    """

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        pass  # The allocation is the result; there is no kernel to emit.

    def should_allocate(self) -> bool:
        layout = self.get_layout()
        if isinstance(layout, FixedTiledLayout) and "hbm_pool" in layout.allocation:
            return False
        return True

    def get_mutation_names(self) -> Sequence[str]:
        return []

    def get_unbacked_symbol_defs(self) -> OrderedSet[sympy.Symbol]:
        return OrderedSet()

    def __init__(
        self,
        op_overload: torch._ops.OpOverload,
        size: list[Expr],
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        stride = ir.FlexibleLayout.contiguous_strides(size)
        layout = FixedLayout(device, dtype, size, stride)
        super().__init__(
            None,
            layout,
            [],
            (),
            op_overload=op_overload,
        )
        self.name = V.graph.register_buffer(self)
        V.graph.register_operation(self)


_DTYPE_TO_SCALAR_TYPE: dict[torch.dtype, int] = {
    torch.uint8: 0,
    torch.int8: 1,
    torch.int16: 2,
    torch.int32: 3,
    torch.int64: 4,
    torch.float16: 5,
    torch.float32: 6,
    torch.float64: 7,
    torch.bool: 11,
    torch.bfloat16: 15,
}


def _dtype_to_int(dtype: torch.dtype) -> int:
    """Convert a torch dtype to its c10::ScalarType integer code."""
    code = _DTYPE_TO_SCALAR_TYPE.get(dtype)
    if code is None:
        raise ValueError(f"Unsupported dtype for collective plan: {dtype}")
    return code


def _compute_device_num_elems(layout: "FixedLayout") -> int:
    """Count storage in the scalar-type units passed to the collective planner.

    A finalized device layout is required: logical numel can omit padding.
    """
    if not isinstance(layout, FixedTiledLayout):
        raise Unsupported("Collective input requires a finalized device layout")
    size_bytes = get_device_size_in_bytes(layout.device_layout)
    # The plan receives layout.dtype too. Device element count alone would
    # change byte coverage when host and device widths differ (e.g. int64).
    element_size = torch.tensor([], dtype=layout.dtype).element_size()
    return size_bytes // element_size


def _collective_input_layout(input_tensor: IRNode) -> FixedLayout:
    layout = input_tensor.get_layout()
    if not isinstance(layout, FixedTiledLayout):
        # ExternKernel inputs can retain a pre-scheduling buffer object after
        # the producer's device layout has been finalized. Use the allocation's
        # padded layout only when it describes this exact input geometry.
        producer = V.graph.try_get_buffer(input_tensor.get_name())
        if producer is not None:
            final_layout = producer.get_layout()
            if (
                isinstance(final_layout, FixedTiledLayout)
                and layout.size == final_layout.size
                and layout.stride == final_layout.stride
                and layout.offset == final_layout.offset
                and layout.dtype == final_layout.dtype
            ):
                return final_layout
        # A view cannot borrow its base allocation's size, and logical numel
        # cannot establish the view's padded size. Reject missing metadata
        # rather than silently submitting a truncated collective.
        raise Unsupported(
            "Collective input view requires a finalized device layout matching "
            "its size, stride, offset, and dtype"
        )
    return layout


def _emit_plan_once(wrapper: PythonWrapperCodegen, plan_line: str) -> None:
    """Emit *plan_line* into the wrapper header exactly once per wrapper instance.

    Each collective codegen method needs to write a plan call (e.g.
    ``allreduce_plan(...)``) into the module-level header so it runs once at
    graph load rather than on every forward pass.  ``wrapper._emitted_plans``
    (a set attached to the wrapper object) guards against emitting the same
    node's plan twice if its codegen runs again.  The line includes the plan
    variable, which is named after the node, so lines from different nodes
    never match.  Identical plans for different nodes (e.g. coalesced tensors of
    one shape) still share one plan: the ``*_plan`` ops look it up in the C++
    plan cache by kind, dtype and element count and return the same handle.

    Attaching state to the wrapper is fragile if Inductor ever reuses or clones
    wrapper objects, but it mirrors the existing pattern established by the
    broadcast/allgather/allreduce fallbacks.  Centralising the guard here means
    only this one place needs updating if the approach changes.
    """
    if not hasattr(wrapper, "_emitted_plans"):
        wrapper._emitted_plans = set()
    if plan_line not in wrapper._emitted_plans:
        wrapper.header.writeline(plan_line)
        wrapper._emitted_plans.add(plan_line)


class SpyreCollectiveKernel(ir._CollectiveKernel, metaclass=abc.ABCMeta):
    """Base IR node for Spyre collectives built on upstream ``_CollectiveKernel``.

    Nodes are created through the upstream factories, so the dependency model
    matches stock Inductor:

    * ``create_inplace`` (all_reduce): ``NoneLayout`` node plus a
      ``MutationOutput`` on each input; the lowering returns the input.
    * ``create_out_of_place`` (broadcast, all_gather, reduce_scatter): the
      node is the output buffer.

    ``op_overload`` is the ``_c10d_functional`` op, whose Meta impl drives
    ``process_kernel``; ``constant_args`` are its non-tensor args in schema
    order.  Codegen is Spyre-specific: a ``*_plan`` call emitted once in the
    wrapper header (runs at graph load) and a ``*_run`` call in the body.
    """

    plan_prefix: str = ""

    @abc.abstractmethod
    def _plan_call(self, num_elems: int, dtype_code: int) -> str:
        """The ``*_plan(...)`` expression emitted once in the wrapper header."""

    @abc.abstractmethod
    def _run_call(self, input_name: str, plan_var: str) -> str:
        """The ``*_run(...)`` expression emitted in the wrapper body."""

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        """Emit plan call in header (compile-time) and run call in body (runtime)."""
        input_tensor = self.inputs[0]
        input_name = input_tensor.codegen_reference()
        input_layout = _collective_input_layout(input_tensor)
        dtype_code = _dtype_to_int(input_layout.dtype)
        num_elems = _compute_device_num_elems(input_layout)

        plan_var = f"_{self.plan_prefix}_plan_{self.get_name()}"
        _emit_plan_once(
            wrapper, f"{plan_var} = {self._plan_call(num_elems, dtype_code)}"
        )

        run_call = self._run_call(input_name, plan_var)
        if isinstance(self.layout, ir.NoneLayout):
            # In-place: the result aliases the input, nothing to bind.
            wrapper.writeline(run_call)
        else:
            wrapper.writeline(f"{self.get_name()} = {run_call}")

        logger.debug(
            "Codegen %s plan+run: %s -> %s %s",
            self.plan_prefix,
            input_name,
            self.get_name(),
            self.constant_args,
        )


class BroadcastKernel(SpyreCollectiveKernel):
    """Out-of-place ``_c10d_functional.broadcast``.

    ``broadcast_run`` copies the input into a fresh output and broadcasts into
    it, so the output is this node's own buffer.
    """

    plan_prefix = "bcast"

    def _plan_call(self, num_elems: int, dtype_code: int) -> str:
        src_rank, group_name = self.constant_args
        return (
            f"torch.ops.spyre.broadcast_plan("
            f"{num_elems}, {dtype_code}, {src_rank}, '{group_name}')"
        )

    def _run_call(self, input_name: str, plan_var: str) -> str:
        src_rank, _ = self.constant_args
        return f"torch.ops.spyre.broadcast_run({input_name}, {plan_var}, {src_rank})"


class AllGatherKernel(SpyreCollectiveKernel):
    """Out-of-place ``_c10d_functional.all_gather_into_tensor``.

    Output tensor has shape[0] = input.shape[0] * group_size.
    """

    plan_prefix = "ag"

    def _plan_call(self, num_elems: int, dtype_code: int) -> str:
        group_size, group_name = self.constant_args
        return (
            f"torch.ops.spyre.allgather_plan("
            f"{num_elems}, {dtype_code}, {group_size}, '{group_name}')"
        )

    def _run_call(self, input_name: str, plan_var: str) -> str:
        group_size, _ = self.constant_args
        return f"torch.ops.spyre.allgather_run({input_name}, {plan_var}, {group_size})"


def _dim0_row_device_elems(layout: FixedLayout, what: str) -> int:
    """Device elements spanned by one dim-0 row, if rows are contiguous.

    spyre-comms splits the *flat* device buffer, so an all_to_all along dim 0
    is only correct when each dim-0 row is one contiguous run of device memory
    and rows are stored in order.  That holds for a 1-D tensor without padding,
    and for an N-D tensor whose outermost non-trivial device dim walks dim 0
    (untiled) with everything else inside it.  It does not hold for the default
    layout of e.g. ``(4, 128)`` fp16, ``device_size=[2, 4, 64]``, where the
    stick tiles of dim 1 are outside dim 0.
    """
    if not isinstance(layout, FixedTiledLayout):
        raise Unsupported(f"all_to_all {what} requires a finalized device layout")
    total = _compute_device_num_elems(layout)
    dim0 = int(layout.size[0])
    if dim0 == 0:
        raise Unsupported(f"all_to_all {what} must have a non-empty dim 0")
    if dim0 == 1:
        return total
    stl = layout.device_layout
    if len(layout.size) == 1:
        if total != dim0:
            raise Unsupported(
                f"all_to_all {what}: a 1-D tensor of {dim0} elements is padded "
                f"to {total} device elements; use a multiple of "
                f"{stl.elems_per_stick()} elements"
            )
        return 1
    stride0 = int(layout.stride[0])
    non_trivial = [i for i, s in enumerate(stl.device_size) if s > 1]
    d0 = non_trivial[0]
    rows_contiguous = (
        stl.stride_map[d0] == stride0
        and stl.device_size[d0] == dim0
        and all(
            stl.stride_map[i] == -1 or stl.stride_map[i] < stride0
            for i in non_trivial[1:]
        )
    )
    if not rows_contiguous:
        raise Unsupported(
            f"all_to_all {what}: dim-0 rows are not contiguous in device memory "
            f"(size={list(layout.size)}, device_size={stl.device_size}, "
            f"stride_map={stl.stride_map}); the last dims must fit in one stick "
            f"tile ({stl.elems_per_stick()} elements) or the tensor must be 1-D"
        )
    return total // dim0


def _dim0_rows_per_stick(layout: FixedLayout) -> int:
    """Rows that make up whole sticks; every dim-0 split must be a multiple of it.

    spyre-comms only splits on stick boundaries.  When ``_dim0_row_device_elems``
    accepts an N-D layout, the stick (innermost) device dim lies inside each
    row, so every row is already whole sticks and any split is aligned.  A 1-D
    row is one element, so a split must hold whole sticks of elements.  Counted
    in elements (``elems_per_stick``), not bytes, so it also holds for sub-byte
    device formats.
    """
    assert isinstance(layout, FixedTiledLayout)
    if len(layout.size) == 1 and int(layout.size[0]) > 1:
        return layout.device_layout.elems_per_stick()
    return 1


class AllToAllKernel(SpyreCollectiveKernel):
    """Out-of-place ``_c10d_functional.all_to_all_single``, even or uneven splits.

    Rank r's input is cut along dim 0 into ``input_split_sizes`` rows; slice j
    goes to rank j.  The output is the concatenation, by source rank, of the
    slices received, so its dim 0 is ``sum(output_split_sizes)``.
    ``constant_args`` is the c10d schema's non-tensor args with the two split
    lists flattened: ``(*output_split_sizes, *input_split_sizes, group_name)``.

    The plan takes the splits in device elements of the flat device buffer,
    which is only a correct dim-0 split when rows are contiguous on device
    (see ``_dim0_row_device_elems``); codegen rejects other layouts.
    """

    plan_prefix = "a2a"

    def _split_args(self) -> tuple[list[int], list[int], str]:
        *splits, group_name = self.constant_args
        half = len(splits) // 2
        return list(splits[:half]), list(splits[half:]), group_name

    def _plan_call(self, num_elems: int, dtype_code: int) -> str:
        output_splits, input_splits, group_name = self._split_args()
        in_layout = _collective_input_layout(self.inputs[0])
        in_row = _dim0_row_device_elems(in_layout, "input")
        out_row = _dim0_row_device_elems(self.get_layout(), "output")
        if in_row != out_row:
            raise Unsupported(
                "all_to_all: input and output rows span different device sizes "
                f"({in_row} vs {out_row} elements)"
            )
        for splits, layout in (
            (output_splits, self.get_layout()),
            (input_splits, in_layout),
        ):
            step = _dim0_rows_per_stick(layout)
            for s in splits:
                if s % step:
                    raise Unsupported(
                        f"all_to_all: a split of {s} elements does not end on a "
                        f"stick boundary; each split of a 1-D tensor must be a "
                        f"multiple of {step} elements (splits: "
                        f"output={output_splits}, input={input_splits})"
                    )
        out_elems = [s * in_row for s in output_splits]
        in_elems = [s * in_row for s in input_splits]
        return (
            f"torch.ops.spyre.alltoall_plan("
            f"{out_elems}, {in_elems}, {dtype_code}, '{group_name}')"
        )

    def _run_call(self, input_name: str, plan_var: str) -> str:
        output_splits, _, _ = self._split_args()
        return (
            f"torch.ops.spyre.alltoall_run("
            f"{input_name}, {plan_var}, {sum(output_splits)})"
        )


class ReduceScatterKernel(SpyreCollectiveKernel):
    """Out-of-place ``_c10d_functional.reduce_scatter_tensor``.

    The input is the ``(A, g, B)`` staging buffer built by the lowering
    (``_reduce_scatter``); the output is one rank's ``(A, B)`` chunk.
    spyre-comms hands rank ``r`` the ``r``-th contiguous ``1/g`` of the device
    buffer, which is ``chunk(0)[r]`` only when that buffer's default device
    layout has ``g`` outermost, as checked in ``codegen``.
    """

    plan_prefix = "rs"

    @classmethod
    def create_staged(
        cls,
        staged: IRNode,
        reduce_op: str,
        group_size: int,
        group_name: str,
        out_size: list[int],
    ) -> "ReduceScatterKernel":
        """Build the node for a staged ``(A, g, B)`` input with an ``(A, B)`` output.

        The upstream ``create_out_of_place`` derives the output from the
        ``reduce_scatter_tensor`` meta (``size(0) // g``), which does not hold
        for the staged shape.  Building the node directly is safe because the
        output is a plain fresh buffer: it aliases no input and mutates
        nothing, so there are no ``MutationOutput`` or alias annotations for
        the factory to set up.
        """
        layout = FixedLayout(
            staged.get_device(),
            staged.get_dtype(),
            [sympy.Integer(s) for s in out_size],
        )
        node = cls(
            layout,
            torch.ops._c10d_functional.reduce_scatter_tensor.default,
            [staged],
            [reduce_op, group_size, group_name],
            lambda *a: a,
        )
        node.outputs = [node]
        return node

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        _, group_size, _ = self.constant_args
        input_layout = _collective_input_layout(self.inputs[0])
        # Same condition as the run-time check in spyre_reducescatter_run_impl
        # (spyre_distributed.cpp); keep the two in sync.
        a_dim, g, b_dim = (int(s) for s in input_layout.size)
        expected = SpyreTensorLayout([a_dim, g, b_dim], input_layout.dtype)
        if (
            g != group_size
            or input_layout.device_layout != expected
            or expected.device_size[0] != group_size
        ):
            raise Unsupported(
                f"reduce_scatter: staged input must use the default device "
                f"layout with the group dim outermost ({expected}) so each "
                f"rank's chunk is one contiguous device slab; got "
                f"{input_layout.device_layout}"
            )
        super().codegen(wrapper)

    def _plan_call(self, num_elems: int, dtype_code: int) -> str:
        reduce_op, group_size, group_name = self.constant_args
        return (
            f"torch.ops.spyre.reducescatter_plan("
            f"{num_elems}, {dtype_code}, {group_size}, "
            f"'{reduce_op}', '{group_name}')"
        )

    def _run_call(self, input_name: str, plan_var: str) -> str:
        _, group_size, _ = self.constant_args
        return (
            f"torch.ops.spyre.reducescatter_run({input_name}, {plan_var}, {group_size})"
        )


class AllReduceKernel(SpyreCollectiveKernel):
    """In-place ``_c10d_functional.all_reduce_``.

    Created with ``create_inplace``; the functional ``all_reduce`` lowering
    clones its input first, as upstream does.
    """

    plan_prefix = "ar"

    def _plan_call(self, num_elems: int, dtype_code: int) -> str:
        reduce_op, group_name = self.constant_args
        return (
            f"torch.ops.spyre.allreduce_plan("
            f"{num_elems}, {dtype_code}, '{reduce_op}', '{group_name}')"
        )

    def _run_call(self, input_name: str, plan_var: str) -> str:
        return f"torch.ops.spyre.allreduce_run({input_name}, {plan_var})"


class WaitKernel(ir._WaitKernel):
    """``_c10d_functional.wait_tensor`` — blocks until the collective completes.

    Created with ``create_wait``: a ``NoneLayout`` node that mutates its input,
    so later readers of the collective's result are ordered after the wait.
    ``wait_work`` looks up the pending work by the tensor's storage, which is
    the tensor the run call produced (or mutated).
    """

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        input_name = self.inputs[0].codegen_reference()
        logger.debug("Codegen wait_work: %s", input_name)
        wrapper.writeline(f"torch.ops.spyre.wait_work({input_name})")


def _install_is_wait_patch() -> None:
    """Make upstream's ``is_wait`` recognise ``WaitKernel``.

    Upstream checks ``type(node) is ir._WaitKernel``, an exact match, so a
    subclass is invisible to the comm/compute overlap passes
    (``reorder_for_compute_comm_overlap``, ``sink_waits``, ...) while the
    matching collective is still found by the ``isinstance`` check in
    ``is_collective``.  ``comms`` and ``scheduler`` import ``is_wait`` by
    name, so each module's binding is replaced, not just ``utils``.

    This is a global side effect of importing this module. Checked against
    torch 2.13; re-check the exact-type test and the by-name imports when
    upgrading.
    """
    import torch._inductor.comms as comms
    import torch._inductor.scheduler as scheduler
    import torch._inductor.utils as utils

    upstream = utils.is_wait
    if getattr(upstream, "_spyre_patched", False):
        return

    def is_wait(node: Any) -> bool:
        return isinstance(node, WaitKernel) or upstream(node)

    is_wait._spyre_patched = True  # type: ignore[attr-defined]
    for mod in (utils, comms, scheduler):
        if getattr(mod, "is_wait", None) is upstream:
            mod.is_wait = is_wait


_install_is_wait_patch()


def get_copy_back_producer(x: IRNode) -> Optional[ir.Buffer]:
    """Find the temporary buffer of an in-place all_reduce that needs copy-back.

    ``AllReduceKernel`` has a ``NoneLayout``; the reduced data lives in the
    buffer it mutates, a copy of the original view.  The lowering tags that
    buffer with ``mutation_target`` (the original view) and
    ``copy_back_result``.  Follows actual alias edges (not the graph-wide name
    registry) because producer names may be rebound while these IR objects
    remain live consumers.
    """
    while isinstance(x, (ir.MutableBox, ir.BaseView)):
        x = x.data
    if isinstance(x, ir.Buffer) and getattr(x, "mutation_target", None) is not None:
        return x
    return None


def copy_back_view(waited: IRNode, producer: ir.Buffer, target: IRNode) -> IRNode:
    """Apply the waited view to the original target after full copy-back."""
    current = waited
    has_view = False
    while isinstance(current, (ir.MutableBox, ir.BaseView)):
        has_view |= isinstance(current, ir.BaseView)
        if current.get_dtype() != producer.get_dtype():
            raise Unsupported(
                "dtype-changing views of an in-place collective before its wait; "
                "wait on the full result before changing dtype"
            )
        current = current.data
    if not has_view:
        return target
    layout = producer.get_layout()
    if layout.offset != 0 or list(layout.stride) != list(
        ir.FlexibleLayout.contiguous_strides(layout.size)
    ):
        raise Unsupported(
            "a derived collective wait requires contiguous temporary storage"
        )
    (indices,), ranges = index_vars_no_squeeze(waited.get_size(), prefix="r")
    indexer = V.graph.sizevars.simplify_with_ranges(
        waited.make_indexer()(indices), ranges
    )
    waited_strides = V.graph.sizevars.stride_vars(indexer, indices)
    target_storage = target
    while isinstance(target_storage, (ir.MutableBox, ir.BaseView)):
        target_storage = target_storage.data
    target_offset = target.make_indexer()([sympy.S.Zero for _ in target.get_size()])
    if list(waited_strides) != list(layout.stride) and (
        target_offset != 0
        or sympy.prod(target_storage.get_size()) != sympy.prod(target.get_size())
    ):
        raise Unsupported(
            "stride-changing waits on an in-place collective target that "
            "covers only part of its allocation"
        )
    source_size = producer.get_size()
    unflatten = ir.View.dynamic_reshape_indexer(source_size, [sympy.prod(source_size)])
    coordinates = [
        V.graph.sizevars.simplify_with_ranges(coord, ranges)
        for coord in unflatten([indexer])
    ]

    def reindex(index):
        replacements = dict(zip(indices, index))
        return [coord.xreplace(replacements) for coord in coordinates]

    target_data = target.data if isinstance(target, TensorBox) else target
    return TensorBox(ir.GenericView.create(target_data, waited.get_size(), reindex))
