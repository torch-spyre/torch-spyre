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

"""The work-division rules a node class names with its ``RESTRICTIONS``.

``splits_while_stuck`` turns one flag into the split domains it forces on a node,
read from the node's fields and from a ``DivisionFrame``: the iteration space and
tensor deps the caller judges the node in. Every caller reads a rule here: the
enumerator, the passes that divide before planning, and ``check_decisions``.
"""

import dataclasses
import itertools
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

import sympy
from sympy import divisors
from torch._inductor.ir import ComputedBuffer

from torch_spyre._inductor import config
from torch_spyre._inductor.constants import (
    _MAX_K_PER_CORE,
    CONV2D_FWD_OP,
    DEPTHWISE_CONV2D_OP,
    POOL_OPS,
    TOPK_MAX_K_PER_CORE,
)
from torch_spyre._inductor.core_mapping import aligned_split_keeps_blocks
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.work_division_constraints import legal_topk_k_splits
from torch_spyre._inductor.pass_utils import (
    AlignmentAccess,
    build_operation_alignment_inputs,
    concretize_expr,
    device_coordinates,
    ordered_affine_coordinate_terms,
    overlapping_coordinate_extents,
    moves_coordinate,
    is_restickify_coords,
)
from torch_spyre._inductor.scratchpad.sog.flags import PortFact, Restriction
from torch_spyre._inductor.scratchpad.sog.graph import Axis, InPort, OutPort
from torch_spyre._inductor.scratchpad.sog.steps import Restickify
from torch_spyre._inductor.views import align_tensors_pure
from torch_spyre._inductor.scratchpad.sog.hardware import HARDWARE, OpFactory
from torch_spyre._inductor.scratchpad.sog.nodes import (
    ComputeNode,
    GatherNode,
    MatmulNode,
    PointwiseNode,
    ScanNode,
    ReductionNode,
    ScatterNode,
    TopKNode,
    WindowedReductionNode,
    restrictions,
)

if TYPE_CHECKING:
    from torch_spyre._inductor.work_division import OpIterationSpace, TensorDep


@dataclasses.dataclass
class ConstraintResult:
    """A rule's verdict on a node's iteration space.

    ``blocked`` dims must remain unsplit (composes by union across rules).
    ``allowed_splits`` maps each dim to its hard legal factors (composes by
    intersection).
    """

    blocked: set[sympy.Symbol] = dataclasses.field(default_factory=set)
    allowed_splits: dict[sympy.Symbol, frozenset[int]] = dataclasses.field(
        default_factory=dict
    )


@dataclasses.dataclass(kw_only=True)
class DivisionFrame:
    """The iteration space and tensor deps a node is judged in.

    ``it_space`` is element-valued (per tile when a tiling is given),
    ``it_space_adjusted`` counts stick vars in sticks, ``stick_vars`` maps each stick
    var to its elements per stick, and ``reduction_vars`` are the vars absent from the
    output's device coordinates. ``committed_splits`` are the span floors a rule must
    not contradict.
    """

    it_space: dict[sympy.Symbol, sympy.Expr]
    it_space_adjusted: dict[sympy.Symbol, sympy.Expr]
    output_td: "TensorDep"
    input_tds: "list[TensorDep]"
    stick_vars: dict[sympy.Symbol, int]
    reduction_vars: list[sympy.Symbol]
    committed_splits: dict[sympy.Symbol, int] = dataclasses.field(default_factory=dict)

    @classmethod
    def from_op_iteration_space(
        cls,
        oi_space: "OpIterationSpace",
        committed_splits: dict[sympy.Symbol, int] | None = None,
    ) -> "DivisionFrame":
        """The frame of ``oi_space``, whose extents (padded, or a tiled frame's)
        the rules then judge."""
        return cls(
            it_space=oi_space.it_space,
            it_space_adjusted=oi_space.it_space_adjusted,
            output_td=oi_space.output_td,
            input_tds=oi_space.input_tds,
            stick_vars=oi_space.stick_vars,
            reduction_vars=oi_space.reduction_vars,
            committed_splits=committed_splits or {},
        )


ENCODED_FACTS = PortFact.QFP8WT | PortFact.STAGGERED_EA

# What a rule applies to: a node, or the pinned step an op was already.
SplitHolder = ComputeNode | Restickify
SplitRule = Callable[[SplitHolder, DivisionFrame], ConstraintResult]


def _padded_reduction_unsplit(
    node: SplitHolder, frame: DivisionFrame
) -> ConstraintResult:
    """A reduction stick var whose element extent is not a whole number of sticks
    stays on one core: the backend cannot coordinate-mask a dim spread over cores
    (mirrors ``_get_coordinate_mask`` in codegen/superdsc.py). Padding is defined on
    element counts, so ``frame.it_space`` is the element-valued space."""
    return ConstraintResult(
        blocked={
            v
            for v in frame.reduction_vars
            if v in frame.stick_vars
            and concretize_expr(frame.it_space[v]) % frame.stick_vars[v] != 0
        }
    )


def _encoded_k_unsplit(node: SplitHolder, frame: DivisionFrame) -> ConstraintResult:
    """K stays unsplit when a port is QFP8WT or STAGGERED_EA. Splitting K would need
    partial-sum accumulation across cores, which the QFP8WT matmul kernel does not
    support; a staggered EA reorders elements within a stick along K, so a K-split
    hands each core a strided slice that the matmul's K-fast cohort accumulation
    mis-addresses."""
    assert isinstance(node, ComputeNode)
    ports = (*node.in_ports(), node.out)
    if not any(port.facts & ENCODED_FACTS for port in ports):
        return ConstraintResult()
    return ConstraintResult(
        allowed_splits={v: frozenset({1}) for v in frame.reduction_vars}
    )


def _qfp8wt_unsplittable_coords(td: "TensorDep") -> list[sympy.Expr]:
    """The batch dims are returned too. Splitting one gives wrong results on
    device: with a [2, 12, 128, 128] weight written by qfp8wt in 12 head slices
    and read by batchmatmulfp8 in 4, only the first head of each read slice is
    correct, while the same graph on one core is exact.

    TODO: this pin is a workaround. The fix is to adjust the strides to reflect
    the 2D stick layout, which is not currently represented in the tensor's
    device_size; that would make the per-core addressing correct and let the
    pin be dropped.
    """
    if len(td.layout.size) <= 2:
        return [td.device_coords[-2]]
    return list(td.device_coords)


def _reads_with_fact(node: ComputeNode, td: "TensorDep", fact: PortFact) -> bool:
    """Whether a port that reads ``td`` carries ``fact``."""
    return any(
        fact in port.facts
        for port in node.in_ports()
        if port.source == td.dep.name and port.index == td.dep.index
    )


def _qfp8wt_unsplit(node: SplitHolder, frame: DivisionFrame) -> ConstraintResult:
    """A QFP8WT tensor's second stick dimension and batch dims stay unsplit.

    QFP8WT uses a 2D stick layout (2x64 elements, 128 bytes); both stick dims must
    stay atomic 128-byte units, so any iteration var indexing the second stick
    coordinate of the matmul kernel tensor (the second input) or the output has the
    singleton legal domain ``{1}``. So does any var indexing one of the tensor's
    batch dims (see ``_qfp8wt_unsplittable_coords``).
    """
    assert isinstance(node, ComputeNode)
    pinned: list["TensorDep"] = []
    if len(frame.input_tds) > 1:
        kernel_td = frame.input_tds[1]
        if len(kernel_td.device_coords) > 1 and _reads_with_fact(
            node, kernel_td, PortFact.QFP8WT
        ):
            pinned.append(kernel_td)
    if len(frame.output_td.device_coords) > 1 and PortFact.QFP8WT in node.out.facts:
        pinned.append(frame.output_td)
    return ConstraintResult(
        allowed_splits={
            var: frozenset({1})
            for td in pinned
            for coord in _qfp8wt_unsplittable_coords(td)
            for var in coord.free_symbols
            if isinstance(var, sympy.Symbol)
        }
    )


def _indirect_access_unsplit(
    node: SplitHolder, frame: DivisionFrame
) -> ConstraintResult:
    """A gather value table and a scatter destination have one shared base on every
    core, so their data dims stay at split 1. So does the entry dim of a partial
    index stick. Other index-entry dims stay available for multicore work."""
    assert isinstance(node, (GatherNode, ScatterNode))
    unsplit: set[sympy.Symbol] = set()
    for syms in (node.shared_data_syms, node.partial_entry_syms):
        if isinstance(syms, Unsupported):
            raise syms
        unsplit |= syms
    return ConstraintResult(allowed_splits={s: frozenset({1}) for s in unsplit})


def _scan_axis_unsplit(node: SplitHolder, frame: DivisionFrame) -> ConstraintResult:
    """Keep the scanned dim of an ``ir.Scan`` whole on one core.

    A prefix scan carries state along its dim, and the backend does not combine
    partial scans across cores. The scan var is present in the output index, so
    it is not in ``frame.reduction_vars``; the node names it directly.
    """
    assert isinstance(node, ScanNode)
    syms = node.scan_syms
    if isinstance(syms, Unsupported):
        raise syms
    missing = [s for s in syms if s not in frame.it_space]
    if missing:
        raise Unsupported(
            f"{node.name} (scan): scan symbol {missing[0]} is not in the "
            f"iteration space {list(frame.it_space)}"
        )
    return ConstraintResult(allowed_splits={s: frozenset({1}) for s in syms})


def _topk_splits(node: SplitHolder, frame: DivisionFrame) -> ConstraintResult:
    """The search axes stay unsplit. The output K axis splits in every divisor that
    fits within ``SENCORES`` and leaves at most ``TOPK_MAX_K_PER_CORE`` results per
    core. Raises ``Unsupported`` when there is none."""
    assert isinstance(node, TopKNode)
    allowed_splits = {var: frozenset({1}) for var in frame.reduction_vars}
    if node.k is None:
        return ConstraintResult(allowed_splits=allowed_splits)
    k_size = concretize_expr(frame.it_space[node.k.symbol])
    legal_k_splits = legal_topk_k_splits(k_size)
    if not legal_k_splits:
        raise Unsupported(
            f"topk(k={k_size}): no divisor within {config.sencores} cores gives "
            f"k_per_core <= {TOPK_MAX_K_PER_CORE}."
        )
    allowed_splits[node.k.symbol] = legal_k_splits
    return ConstraintResult(allowed_splits=allowed_splits)


def _keep_by_index_axes(node: ComputeNode, frame: DivisionFrame) -> set[sympy.Symbol]:
    """The index-only K axes of a keep_by_index / mask_by_index op.

    The indices input is the one that introduces K, a symbol absent from the
    values/output index. This is structural rather than name-based: argument names
    are scheduler-generated and therefore not a stable identifier.
    """
    assert node.out.index is not None
    iteration_vars = set(frame.it_space)
    output_vars = {
        sym
        for sym in node.out.index.free_symbols
        if isinstance(sym, sympy.Symbol) and sym in iteration_vars
    }
    index_vars = set().union(
        *(
            {
                sym
                for sym in port.index.free_symbols
                if isinstance(sym, sympy.Symbol) and sym in iteration_vars
            }
            for port in node.in_ports()
            if port.index.free_symbols & (iteration_vars - output_vars)
        )
    )
    if not index_vars:
        index_vars = set(frame.reduction_vars)
    return index_vars - output_vars


def _keep_by_index_k_split(node: SplitHolder, frame: DivisionFrame) -> ConstraintResult:
    """Each index-only K axis takes the smallest split that leaves at most
    ``_MAX_K_PER_CORE`` results per core. Raises ``Unsupported`` when none fits."""
    assert isinstance(node, ComputeNode)
    allowed_splits = {}
    for axis in _keep_by_index_axes(node, frame):
        size = concretize_expr(frame.it_space[axis])
        legal = legal_topk_k_splits(size)
        if not legal:
            raise Unsupported(
                f"keep_by_index(k={size}): no divisor within {config.sencores} "
                f"cores gives k_per_core <= {_MAX_K_PER_CORE}."
            )
        allowed_splits[axis] = frozenset({min(legal)})
    return ConstraintResult(allowed_splits=allowed_splits)


def _keep_by_index_search_axis(frame: DivisionFrame) -> sympy.Symbol | None:
    """The iteration symbol of the keep/mask_by_index full-search output axis.

    The search axis is the simplest output device coordinate absent from the
    semantic indices operand. A broadcast indices input can omit unrelated
    output/batch axes, so select one simplest such coordinate rather than every
    absent symbol. Returns ``None`` when no such axis exists.
    """
    if len(frame.input_tds) < 2:
        return None
    index_coords = frame.input_tds[1].device_coords
    candidates = [
        coord
        for coord in frame.output_td.device_coords
        if coord.free_symbols and not any(coord.equals(index) for index in index_coords)
    ]
    if not candidates:
        return None
    search_coord = min(
        candidates, key=lambda coord: (len(coord.free_symbols), str(coord))
    )
    return next(
        (axis for axis in frame.it_space if axis in search_coord.free_symbols), None
    )


def _keep_by_index_search_unsplit(
    node: SplitHolder, frame: DivisionFrame
) -> ConstraintResult:
    """The keep_by_index full-search output axis stays whole on each core."""
    search_axis = _keep_by_index_search_axis(frame)
    return (
        ConstraintResult(allowed_splits={search_axis: frozenset({1})})
        if search_axis is not None
        else ConstraintResult()
    )


def _keep_by_index_adjacent_unsplit(
    node: SplitHolder, frame: DivisionFrame
) -> ConstraintResult:
    """Block the output dim that encloses a multi-stick keep_by_index search axis.

    keep_by_index masks each output search position by comparing its search
    coordinate against the K selected indices, and the datapath sweeps the whole
    search axis on each core as one unit. When the search axis is wider than one
    stick, splitting the output dim laid out immediately outside it -- the dim
    whose sweep the search axis is nested inside -- across cores corrupts that
    sweep: each core then compares only the first stick's worth of search
    positions, so kept values beyond the first stick come back as the fill value
    -- silently wrong (~1.5-2.4% of a 6x17x4x128 dim-3 keep_by_index) and a
    backend-compiler abort at some core counts. This is independent of
    co-optimization: the plain work-division pass hits it too whenever it happens
    to split that dim. The leading and other batch dims split correctly, so only
    the enclosing dim is blocked, and only when the search axis spans more than
    one stick (a single-stick search has no second stick to drop). Both split
    enumerators consume this.

    The enclosing dim is identified by stride rather than device-coordinate
    adjacency: it is the output-index symbol whose coefficient equals the search
    axis's coefficient times its extent (the dim one memory level out from
    search). This is stable across the stickified layout, where a multi-stick
    search axis itself decomposes into two device coordinates.
    """
    search_axis = _keep_by_index_search_axis(frame)
    if search_axis is None:
        return ConstraintResult()

    # A search axis no wider than one stick has no second stick to drop, so the
    # datapath sweep is split-safe -- leave those parallel. stick_vars maps each
    # stick dim to its elements-per-stick, so the entry must be looked up by the
    # search axis: an op can have several stick vars (one per operand stick dim,
    # two for a QFP8WT 2D stick) inserted in tensor-dep order, and reading an
    # arbitrary one compares this axis's extent against an unrelated operand's
    # stick width -- which fails *open* into the wrong-code path above whenever
    # that operand's stick is wider. When the search axis is not a stick dim at
    # all, "spans more than one stick" does not apply and we block conservatively.
    search_extent = concretize_expr(frame.it_space[search_axis])
    elems_per_stick = frame.stick_vars.get(search_axis)
    if elems_per_stick is not None and search_extent <= elems_per_stick:
        return ConstraintResult()

    write_index = frame.output_td.dep.index
    search_coeff = write_index.coeff(search_axis)
    if search_coeff == 0:
        return ConstraintResult()
    enclosing_coeff = search_coeff * search_extent
    blocked = {
        v
        for v in frame.it_space
        if v != search_axis and write_index.coeff(v) == enclosing_coeff
    }
    return ConstraintResult(blocked=blocked)


def _window_unsplit(node: SplitHolder, frame: DivisionFrame) -> ConstraintResult:
    """Pooling and convolution kernel windows stay local to each core."""
    assert isinstance(node, WindowedReductionNode)
    if node.reduction_type in POOL_OPS:
        window_dims = frame.reduction_vars
    elif node.reduction_type == CONV2D_FWD_OP:
        window_dims = (
            frame.reduction_vars[-node.kernel_dims :] if node.kernel_dims else []
        )
    elif node.reduction_type == DEPTHWISE_CONV2D_OP:
        # The kernel window is what depthwise reduces over: the reduction vars
        # absent from the output index. Position in ``reduction_vars`` cannot
        # select it -- the output's stick dim (channel) is listed there too,
        # ahead of kh/kw. SuperDSC rejects a ki/kj split for every conv, and
        # the scheduler transport cannot carry one (the input read indexes the
        # output position; window offsets live in conv_params), so an unblocked
        # window split would be scored here and silently dropped before codegen.
        write_vars = frame.output_td.dep.index.free_symbols
        window_dims = [v for v in frame.reduction_vars if v not in write_vars]
    else:
        return ConstraintResult()
    return ConstraintResult(blocked=set(window_dims))


def _strided_spatial_unsplit(
    node: SplitHolder, frame: DivisionFrame
) -> ConstraintResult:
    """Block output image dims for strided windows while the config forbids splitting
    them. Span-limit commitments win, handled by ``merge_constraint_results``."""
    assert isinstance(node, WindowedReductionNode)
    if not config.disable_conv2d_spatial_split:
        return ConstraintResult()
    return ConstraintResult(
        blocked={
            sym
            for sym in node.strided_spatial_syms
            if sym in frame.it_space and concretize_expr(frame.it_space[sym]) > 1
        }
    )


def _multi_axis_reduction_unsplit(
    node: SplitHolder, frame: DivisionFrame
) -> ConstraintResult:
    """A plain reduction over several axes splits none of them: the backend supports
    one split reduction dim, and combining partial results across cores for
    arbitrary plain reduction types is not validated. A single axis may split. A
    cross-shard reduction over the ring (sharded_hbm) splits exactly its pinned
    shard dim, which is a reduction var, and nothing else."""
    assert isinstance(node, ReductionNode)
    if node.ring_pinned_syms is not None:
        return ConstraintResult(
            allowed_splits={
                v: frozenset({1})
                for v in frame.reduction_vars
                if v not in node.ring_pinned_syms
            }
        )
    if len(frame.reduction_vars) > 1:
        return ConstraintResult(
            allowed_splits={v: frozenset({1}) for v in frame.reduction_vars}
        )
    return ConstraintResult()


def _restickify_padding_unsplit(
    node: SplitHolder, frame: DivisionFrame
) -> ConstraintResult:
    """The stick dim of an unaligned restickify stays on one core: a single-input
    pointwise copy that changes the stick, whose stick var's element extent is not a
    whole number of sticks."""
    if len(frame.input_tds) != 1 or not is_restickify_coords(
        frame.input_tds[0].device_coords, frame.output_td.device_coords
    ):
        return ConstraintResult()
    return ConstraintResult(
        blocked={
            dim
            for dim, stick_size in frame.stick_vars.items()
            if concretize_expr(frame.it_space[dim]) % stick_size
        }
    )


def _aligned_ownership(node: SplitHolder, frame: DivisionFrame) -> ConstraintResult:
    """Keep every core's share of a dimension one contiguous block in codegen.

    Tensor alignment cuts a loop dimension at each boundary an operand's
    coordinates put on it, and codegen distributes the dimension's split over
    the resulting segments outermost first (``distribute_aligned_split``). A
    split that does not line up with those segments lands on an inner one and
    interleaves the owners, while the scratchpad planner still assumes
    contiguous blocks. ``x.repeat(3, 2)`` with ``x`` of shape (2, 64) reads
    ``x`` at ``Mod(d0, 2)`` over ``d0 < 6``; a 2-way split of ``d0`` gives
    core 0 output rows {0, 2, 4}, so an LX-resident consumer on the same
    division reads the wrong rows (1 and 4). Admit only the factors
    ``aligned_split_keeps_blocks`` accepts.
    """
    tensor_deps = [*frame.input_tds, frame.output_td]
    accesses = [
        AlignmentAccess(td.layout.device_layout, td.dep.index) for td in tensor_deps
    ]
    try:
        alignment_inputs = build_operation_alignment_inputs(
            frame.it_space,
            accesses,
            {symbol: (extent, 1) for symbol, extent in frame.it_space.items()},
        )
        _, _, segments = align_tensors_pure(alignment_inputs)
    except Exception:
        # The alignment input is rebuilt ahead of codegen. Codegen reports its
        # own alignment failures; this rule only narrows splits it can prove bad.
        return ConstraintResult()

    allowed_splits: dict[sympy.Symbol, frozenset[int]] = {}
    for symbol, parts in segments.items():
        if len(parts) < 2 or symbol not in frame.it_space_adjusted:
            continue
        try:
            extent = concretize_expr(frame.it_space_adjusted[symbol])
        except Exception:
            continue
        bases = [int(basis) for _, basis in parts]
        if math.prod(bases) != extent:
            continue
        allowed_splits[symbol] = frozenset(
            factor
            for factor in divisors(extent)
            if aligned_split_keeps_blocks(factor, bases)
        )

    return ConstraintResult(allowed_splits=allowed_splits)


def _overlapping_window_unsplit(
    node: SplitHolder, frame: DivisionFrame
) -> ConstraintResult:
    """Split an overlapping (unfold-style) read so no core sweeps an overlap.

    See ``overlapping_coordinate_extents``. Either of two divisions makes the
    in-core addressing exact:

    - the overlapped (window) variable keeps at most its device-dimension size
      on each core (``x.unfold(0, 3, 1)``'s window variable is split three
      ways); SuperDSC then emits that dimension with a negative backGap so its
      layout extent is the physical one, and the per-core start address carries
      the overlap;
    - or, when the window variable is reduced (``unfold(...).sum(-1)``) and so
      cannot be split across cores, every core gets a single value of the
      overlapping outer variable and of every variable on a device dimension
      outside it, so the inflated outer strides are never applied.

    A core budget too small for the required split surfaces as an Unsupported
    domain conflict rather than a kernel that reads the wrong rows. Pooling and
    convolution reads realize their windows through dedicated SDSC fields and
    are left alone.
    """
    ranges = {
        v: int(concretize_expr(e))
        for v, e in frame.it_space.items()
        if not getattr(e, "free_symbols", None)
    }
    symbolic_vars = frame.it_space.keys() - ranges.keys()
    caps: dict[sympy.Symbol, int] = {}
    pinned: set[sympy.Symbol] = set()
    for td in frame.input_tds:
        coords = td.device_coords
        for axis, coordinate in enumerate(coords[:-1]):
            coord_terms = coordinate.as_coeff_Add()[1].as_coefficients_dict()
            coord_ranges = ranges
            if symbolic_vars & coordinate.free_symbols:
                # An inner symbolic extent can grow past its stride-ratio box
                # at runtime. A symbolic outer extent does not affect that
                # ratio, provided it is unambiguously the outermost term.
                terms = [
                    (int(coeff), term)
                    for term, coeff in coord_terms.items()
                    if isinstance(term, sympy.Symbol)
                    and term in frame.it_space
                    and coeff.is_Integer
                    and coeff > 0
                ]
                terms.sort(key=lambda term: term[0])
                loop_vars = coordinate.free_symbols & frame.it_space.keys()
                if len(loop_vars) > 1 and {var for _, var in terms} != loop_vars:
                    raise Unsupported(
                        f"{node.name}: symbolic read coordinate "
                        f"{coordinate} cannot be divided safely"
                    )
                if len(terms) > 1:
                    outer_step, outer_var = terms[-1]
                    if any(var in symbolic_vars for _, var in terms[:-1]) or (
                        outer_var in symbolic_vars and terms[-2][0] == outer_step
                    ):
                        raise Unsupported(
                            f"{node.name}: symbolic overlapping read "
                            f"coordinate {coordinate} cannot be divided safely"
                        )
                    if outer_var in symbolic_vars:
                        coord_ranges = {**ranges, outer_var: 2}
            ordered_terms = ordered_affine_coordinate_terms(coordinate, coord_ranges)
            overlaps = overlapping_coordinate_extents(coordinate, coord_ranges)
            for var, (size, outer) in overlaps.items():
                if var in frame.reduction_vars and outer in symbolic_vars:
                    raise Unsupported(
                        f"{node.name}: reduced overlapping read "
                        f"requires a concrete outer extent for {outer}"
                    )
                caps[var] = min(size, caps.get(var, size))
                if var in frame.reduction_vars:
                    pinned.add(outer)
                    # Pin only terms after this window in the same ordered
                    # coordinate. Equal coefficients can describe different
                    # nesting levels: for w + k, k's shorter range puts it
                    # inside w, so pinning by coefficient would also pin k.
                    assert ordered_terms is not None
                    ordered_vars = [term for _, _, term in ordered_terms]
                    pinned.update(
                        term
                        for term in ordered_vars[ordered_vars.index(var) + 1 :]
                        if term in ranges
                    )
                    # Device axes need not be listed in physical stride order:
                    # a permuted layout can place a higher-stride batch axis
                    # after the overlapping row axis. Compare stride_map.
                    strides = td.layout.device_layout.stride_map
                    pinned.update(
                        v
                        for other_axis, c in enumerate(coords[:-1])
                        if other_axis != axis and strides[other_axis] > strides[axis]
                        for v in c.free_symbols
                        if v in ranges and moves_coordinate(c, v, ranges[v])
                    )
    # Keep the per-core extent bound below in sync with the negative-backGap
    # guard in codegen.superdsc._create_sdsc_tensors.
    # A reduced window variable may also stay whole (split 1): its outer
    # variables are then pinned instead.
    allowed = {
        var: frozenset(
            s
            for s in divisors(ranges[var])
            if ranges[var] // s <= size or (s == 1 and var in frame.reduction_vars)
        )
        for var, size in caps.items()
    }
    for var in pinned:
        allowed[var] = allowed.get(var, frozenset({ranges[var]})) & {ranges[var]}
    return ConstraintResult(allowed_splits=allowed)


# A source-compatible division can use fewer cores than the staged path.  The
# saved copy executes once per enclosing loop trip, so only steer work division
# toward its direct form once there are enough executions to amortize that
# tradeoff.  The two-trip boundary is deliberately conservative: naturally
# compatible direct reads remain eligible, while this rule intervenes only to
# change an otherwise-selected division.
_MIN_SOURCE_AWARE_DIRECT_READ_TRIPS = 3


def _direct_read_source_unsplit(
    node: SplitHolder, frame: DivisionFrame
) -> ConstraintResult:
    """Keep a prospective direct HBM read on whole-stick core boundaries.

    Coarse tiling deliberately retains a staged copy through layout and work-
    division planning.  The staged layout can make an iteration dimension look
    freely splittable even when that same dimension is the physical stick of
    the original graph input.  Choosing such a split prevents the later,
    correctness-checked direct-read rewrite: a core cannot own four elements
    out of a 64-element stick.

    For the canonical ``(floor(v / eps), Mod(v, eps))`` representation, limit
    the saved direct-read candidate to factors that leave every core an
    integral number of complete sticks.  The post-allocation proof still checks
    full physical/logical ownership equivalence; this rule only keeps the work-
    division search from choosing a candidate that is known to be impossible.
    """
    assert isinstance(node, PointwiseNode)
    if node.loop_trips < _MIN_SOURCE_AWARE_DIRECT_READ_TRIPS:
        return ConstraintResult()
    if node.direct_read is None:
        return ConstraintResult()
    source_dep, source_layout = node.direct_read

    try:
        coordinates = device_coordinates(source_layout.device_layout, source_dep, None)
        eps = int(source_layout.device_layout.elems_per_stick())
    except Exception:
        return ConstraintResult()
    if not coordinates or eps <= 0:
        return ConstraintResult()

    stick_coord = sympy.expand(coordinates[-1])
    allowed_splits: dict[sympy.Symbol, frozenset[int]] = {}
    for symbol, extent_expr in frame.it_space.items():
        if sympy.simplify(stick_coord - sympy.Mod(symbol, eps)) != 0:
            continue
        try:
            extent = concretize_expr(extent_expr)
        except Exception:
            continue
        if extent < 1:
            continue
        allowed_splits[symbol] = frozenset(
            factor
            for factor in divisors(extent)
            if factor == 1 or (extent // factor) % eps == 0
        )

    return ConstraintResult(allowed_splits=allowed_splits)


def _coarse_tile_local_unsplit(
    node: SplitHolder, frame: DivisionFrame
) -> ConstraintResult:
    """Pin every coarse-tile-local dim's split to 1, on every op.

    A tiled dim's extent is already the per-tile size the loop nest chose, and
    ``allowed_splits`` values are core-partition counts. Splitting such a dim across
    cores lets two ops in one loop body disagree about which core owns which slice.
    Each op is divided independently, so without this pin an op's own search could
    split it. A dim carrying a user ``work_div`` hint stays unpinned: the hint's own
    validation applies it.
    """
    local = node.coarse_tile_local
    if local is None:
        return ConstraintResult()
    hinted: set[sympy.Symbol] = set()
    for name in local.hinted_dims:
        for sym in frame.it_space:
            if any(name in names for s, names in local.loop_var_dims if s == sym):
                hinted.add(sym)
                break
    allowed_splits: dict[sympy.Symbol, frozenset[int]] = {}
    for sym, extent in local.tiled:
        if sym not in frame.it_space or sym in hinted:
            continue
        assert concretize_expr(extent) == concretize_expr(frame.it_space[sym]), (
            f"{node.name}: tiled-dim extent {extent} for {sym} "
            f"disagrees with its iteration-space extent {frame.it_space[sym]}."
        )
        allowed_splits[sym] = frozenset({1})
    return ConstraintResult(allowed_splits=allowed_splits)


# In evaluation order; an error names the first rule that finds a conflict.
SPLIT_RULES: dict[Restriction, SplitRule] = {
    Restriction.PADDED_REDUCTION_UNSPLIT: _padded_reduction_unsplit,
    Restriction.ENCODED_K_UNSPLIT: _encoded_k_unsplit,
    Restriction.INDIRECT_ACCESS: _indirect_access_unsplit,
    Restriction.STRIDED_SPATIAL_UNSPLIT: _strided_spatial_unsplit,
    Restriction.WINDOW_UNSPLIT: _window_unsplit,
    Restriction.COARSE_TILE_LOCAL_UNSPLIT: _coarse_tile_local_unsplit,
    Restriction.ALIGNED_OWNERSHIP: _aligned_ownership,
    Restriction.DIRECT_READ_SOURCE_UNSPLIT: _direct_read_source_unsplit,
    Restriction.OVERLAPPING_WINDOW_UNSPLIT: _overlapping_window_unsplit,
    Restriction.MULTI_AXIS_REDUCTION_UNSPLIT: _multi_axis_reduction_unsplit,
    Restriction.RESTICKIFY_PADDING_UNSPLIT: _restickify_padding_unsplit,
    Restriction.SCAN_AXIS_UNSPLIT: _scan_axis_unsplit,
    Restriction.TOPK_SPLITS: _topk_splits,
    Restriction.KEEP_BY_INDEX_K_SPLIT: _keep_by_index_k_split,
    Restriction.KEEP_BY_INDEX_SEARCH_UNSPLIT: _keep_by_index_search_unsplit,
    Restriction.KEEP_BY_INDEX_ADJACENT_UNSPLIT: _keep_by_index_adjacent_unsplit,
}


def node_for_op(op: ComputedBuffer) -> ComputeNode:
    """The node that carries ``op``'s rules, for a caller with no graph."""
    return OpFactory(HARDWARE[config.hardware]).make_compute(op)


# The rules a port fact names. They hold on every card that has the fact, whatever
# the node's class, through each port that carries it.
FACT_RULES: dict[PortFact, SplitRule] = {
    PortFact.QFP8WT: _qfp8wt_unsplit,
}


def frame_from_node(node: SplitHolder) -> DivisionFrame | None:
    """The frame a node was built to be judged in, ``None`` for a node the
    work-division pass never divides."""
    if node.input_deps is None or node.output_dep is None:
        return None
    from torch_spyre._inductor.work_division import division_frame

    return division_frame(
        {axis.symbol: axis.extent for axis in node.axes},
        list(node.input_deps),
        node.output_dep,
    )


def splits_while_stuck(
    node: SplitHolder, flag: Restriction, frame: DivisionFrame | None = None
) -> ConstraintResult:
    """The split domains ``flag`` forces on ``node`` while its sticks are as they
    are. Empty when the node's class does not carry the flag. ``frame`` defaults to
    the one the node was built with. Raises ``Unsupported`` where the rule cannot
    divide the op at all."""
    rule = SPLIT_RULES.get(flag)
    if rule is None or flag not in restrictions(node):
        return ConstraintResult()
    return rule(node, _frame_or_default(node, frame))


@dataclasses.dataclass(frozen=True)
class StickTable:
    """The legal sticks of one node as allowed assignments. ``ports`` names the out
    port first, then the in ports; each row gives, per port, the axis that walks the
    port's stick dim, or ``None`` when no axis does (a broadcast or size-one stick).
    A row is one legal choice of every port's stick at once."""

    ports: tuple[str, ...]
    rows: frozenset[tuple[Axis | None, ...]]

    def allows(self, sticks: Sequence[frozenset[Axis]]) -> bool:
        """Whether the sticks a plan chose, one set of axes per port in ``ports``
        order, are one of the rows."""
        return any(
            all(
                (not walking) if cell is None else cell in walking
                for cell, walking in zip(row, sticks)
            )
            for row in self.rows
        )


def _pointwise_sticks(node: PointwiseNode) -> StickTable:
    """Every input that indexes the out stick axis sticks on it; one that does not
    (a broadcast over it) has no stick axis. A relayout copy moves the stick, so
    its sticks are any axes of its ports, and a QFP8WT output may read inputs with
    no stick axis."""
    if node.relayout:
        choices = [(*port.axis_map, None) for port in (node.out, *node.inputs)]
        return StickTable(
            ("out", *(port.name for port in node.inputs)),
            frozenset(itertools.product(*choices)),
        )
    rows = {
        (axis, *(axis if axis in port.axis_map else None for port in node.inputs))
        for axis in node.out.axis_map
    }
    rows.add((None, *(None for _ in node.inputs)))
    if PortFact.QFP8WT in node.out.facts:
        # The quantize that writes a QFP8WT weight builds its 2D stick from any
        # input, as for an N of size one, whose input has no stick axis.
        rows |= {(axis, *(None for _ in node.inputs)) for axis in node.out.axis_map}
    return StickTable(("out", *(port.name for port in node.inputs)), frozenset(rows))


def _matmul_sticks(node: MatmulNode) -> StickTable:
    """``x`` sticks on K, ``y`` and the output on N. With N of size one no axis walks
    N, so ``y`` and the output have no stick axis, except that a QFP8WT ``y`` keeps
    its own 2D stick, on K, as ``propagate_layouts`` gives it."""
    n = node.n if node.n in node.y.axis_map else None
    y = node.k if n is None and PortFact.QFP8WT in node.y.facts else n
    return StickTable(("out", "x", "y"), frozenset({(n, node.k, y)}))


STICK_RULES: dict[Restriction, Callable[[Any], StickTable]] = {
    Restriction.POINTWISE_STICKS: _pointwise_sticks,
    Restriction.MATMUL_STICKS: _matmul_sticks,
}


def stick_tables(node: ComputeNode, flag: Restriction) -> tuple[StickTable, ...]:
    """The tables of legal sticks ``flag`` gives ``node``. Empty when the node's
    class does not carry the flag."""
    rule = STICK_RULES.get(flag)
    if rule is None or flag not in restrictions(node):
        return ()
    return (rule(node),)


def splits_for_port_fact(
    node: SplitHolder, fact: PortFact, frame: DivisionFrame | None = None
) -> ConstraintResult:
    """The split domains the rule of ``fact`` forces on ``node``, empty when no port
    of the node carries the fact."""
    rule = FACT_RULES.get(fact)
    if rule is None or not any(fact in port.facts for port in _ports(node)):
        return ConstraintResult()
    return rule(node, _frame_or_default(node, frame))


def _ports(node: SplitHolder) -> tuple[InPort | OutPort, ...]:
    if isinstance(node, Restickify):
        return ()
    return (*node.in_ports(), node.out)


def _frame_or_default(node: SplitHolder, frame: DivisionFrame | None) -> DivisionFrame:
    if frame is not None:
        return frame
    default = frame_from_node(node)
    assert default is not None, f"{node.name} has no division frame"
    return default


def node_rules(node: SplitHolder) -> list[tuple[str, PortFact | Restriction]]:
    """Every rule that applies to ``node``, with its name: the flags of its class
    that carry a split rule, then the facts its ports carry that name one."""
    return [
        *((str(flag.name), flag) for flag in SPLIT_RULES if flag in restrictions(node)),
        *(
            (str(fact.name), fact)
            for fact in FACT_RULES
            if any(fact in port.facts for port in _ports(node))
        ),
    ]


def splits_by_rule(
    node: SplitHolder, rule: PortFact | Restriction, frame: DivisionFrame | None = None
) -> ConstraintResult:
    """The split domains one of ``node_rules`` forces."""
    if isinstance(rule, Restriction):
        return splits_while_stuck(node, rule, frame)
    return splits_for_port_fact(node, rule, frame)


def constraints_for_op(
    op: ComputedBuffer, frame: DivisionFrame, node: ComputeNode | None = None
) -> ConstraintResult:
    """The merge of every rule that applies to ``op``'s node against ``frame``,
    checked against the splits ``frame`` already commits. The node is made from
    ``op`` when the caller has none.

    Raises ``Unsupported`` if a blocked dimension or hard domain conflicts with a
    prior span-limit commitment, or intersections between domains are empty.
    """
    node = node if node is not None else node_for_op(op)
    return merge_constraint_results(
        op.get_name(), node_constraint_results(node, frame), frame.committed_splits
    )


def node_constraint_results(
    node: SplitHolder, frame: DivisionFrame
) -> Iterator[tuple[str, ConstraintResult]]:
    """Every rule that applies to ``node`` against ``frame``, each with its name."""
    for name, rule in node_rules(node):
        yield name, splits_by_rule(node, rule, frame)


def merge_constraint_results(
    op_name: str,
    results: Iterable[tuple[str, ConstraintResult]],
    committed_splits: dict[sympy.Symbol, int],
) -> ConstraintResult:
    """Union the blocked dims and intersect the allowed domains of ``results``.

    Raises ``Unsupported`` if a blocked dimension or hard domain conflicts with a
    prior span-limit commitment, or intersections between domains are empty.
    """
    blocked: set[sympy.Symbol] = set()
    allowed_splits: dict[sympy.Symbol, frozenset[int]] = {}
    for name, result in results:
        forced = {s for s in result.blocked if committed_splits.get(s, 1) > 1}
        if forced:
            raise Unsupported(
                f"{op_name}: blocked dim(s) "
                f"{sorted(str(s) for s in forced)} conflict with hardware "
                f"memory-span split(s) "
                f"{[(str(s), committed_splits[s]) for s in forced]} "
                f"({name})."
            )
        blocked |= result.blocked

        for sym, allowed in result.allowed_splits.items():
            allowed = frozenset(allowed)
            if not allowed:
                raise Unsupported(
                    f"{op_name}: empty legal split domain for {sym} ({name})."
                )
            if sym in allowed_splits:
                allowed &= allowed_splits[sym]
                if not allowed:
                    raise Unsupported(
                        f"{op_name}: conflicting legal split domains "
                        f"for {sym} ({name})."
                    )
            committed_split = committed_splits.get(sym)
            if committed_split is not None and committed_split not in allowed:
                raise Unsupported(
                    f"{op_name}: legal split domain for {sym} is "
                    f"{sorted(allowed)} ({name}), but hardware "
                    f"memory-span limit committed {committed_split}."
                )
            allowed_splits[sym] = allowed

    return ConstraintResult(blocked=blocked, allowed_splits=allowed_splits)
