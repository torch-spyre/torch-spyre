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


import math
from collections.abc import Collection, Mapping, Sequence
from sympy import Expr, Symbol
from typing import Any, Optional
from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ExternKernel,
    Operation,
    Pointwise,
)
from torch.utils._sympy.value_ranges import ValueRanges, bound_sympy


from torch_spyre._C import get_device_size_in_bytes
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.loop_facts import (
    counted_loop_path,
    is_looped,
    output_advances_anywhere,
    read_advances_anywhere,
)
from torch_spyre._inductor.loop_node import LoopCarryRecord
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.pass_utils import (
    PerCoreView,
    _per_core_view_on_buf,
    concretize_expr,
    op_read_writes,
    device_coordinates,
    read_writes_generation,
)
from torch._inductor.ir import MutationLayoutSHOULDREMOVE, ComputedBuffer
from torch_spyre._inductor.scratchpad.plan_solver import LifetimeBoundBuffer


def is_loop_carry_storage(op: Any) -> bool:
    """True only for storage explicitly created as a counted-loop carry."""

    record = getattr(op, "_loop_carry_record", None)
    return isinstance(record, LoopCarryRecord) and record.storage_name == op.get_name()


# Op outputs NOT eligible for LX-pinning; every other op is eligible by
# default. `convolution` is aten's direct-conv op name; it is listed because a
# stride-2 direct-lowered conv miscomputes (shuffled spatial elements) when its
# output is pinned to LX; see the direct-lowering codegen follow-up tracked
# from PR #3284. `avg_pool2d` is listed for an unrelated reason: a
# windowed pool's operand paged through LX aborts DeepTools L3 scheduling
# ("Expect valid lower and upper bound parameters"), because windowed padding
# and LX paging disagree on the per-core bounds.
OP_OUTPUT_NOT_GOOD_FOR_LX_REUSE = frozenset(
    {
        "convolution",
        "avg_pool2d",
    }
)


def round_up_to_alignment(arg: int, alignment: int) -> int:
    return ((arg + alignment - 1) // alignment) * alignment


def clone_at_graph_boundaries() -> bool:
    """True when clone ops are eligible for LX, enabling clone insertion at graph
    input/output boundaries so those buffers can also be LX-pinned.

    Gated by "clone" being absent from OP_OUTPUT_NOT_GOOD_FOR_LX_REUSE. It
    intentionally does NOT consult ``allow_all_ops_in_lx_planning``: that flag
    widens intermediate-output eligibility and is set broadly (e.g. the
    LX-planning op suite), so coupling it here would silently turn on the
    boundary clone path in contexts that don't intend to exercise it."""
    return "clone" not in OP_OUTPUT_NOT_GOOD_FOR_LX_REUSE


def calculate_liveness(graph: GraphLowering) -> dict[str, list[int]]:
    """Return a dict mapping each buffer name to the sorted list of operation indices
    at which that buffer is accessed (read or written).  Graph inputs are seeded with
    an empty list; unused inputs remain empty.

    Indices are *distinct*: one entry per accessing operation, not per access.
    ``rw.reads | rw.writes`` is a set of dependencies rather than of names, so an
    op that touches one buffer through two different index expressions -- e.g. the
    fused ``x[:, 0:512] + x[:, 512:1024]``, which reads ``arg0_1`` at
    ``1024*d0 + d1`` and at ``1024*d0 + d1 + 512`` -- contributes two deps naming
    it, and appending per dep would repeat that op's index.  A repeat is not
    meaningful here (``start_time``/``end_time`` bracket the list and cannot see
    it) and it inflates ``read_count``, so it is dropped.  This is what lets
    :class:`~torch_spyre._inductor.scratchpad.plan_solver.LifetimeBoundBuffer`
    require strictly increasing ``uses``, and makes ``read_count == 0`` mean
    exactly "written but never read" for a computed buffer.

    Note: previously, unused graph inputs did not appear in the returned dict at
    all.  Now they appear with an empty list, and ``_build_bound_buffers`` skips
    them on ``not uses``."""
    liveness: dict[str, list[int]] = {}
    for input_name in graph.graph_input_names:
        liveness[input_name] = []
    for i, op in enumerate(graph.operations):
        rw = op_read_writes(op)
        for mem_dep in rw.reads | rw.writes:
            buf_name = mem_dep.name
            uses = liveness.setdefault(buf_name, [])
            # Ops are walked in order, so only the tail can repeat i.
            if not uses or uses[-1] != i:
                uses.append(i)
    return liveness


def liveness(program: LoopProgram) -> dict[str, list[int]]:
    """:func:`calculate_liveness` of the program's graph, from the program.

    The same dict: every graph input first, seeded with ``[]``, then each buffer
    some op accesses, in order of first access, mapped to its sorted distinct
    slots.  ``program`` must be built from the graph, or with ``input_names=``
    (it needs the graph's input names).  Call
    ``program.check_current(graph, where=...)`` first where the graph may have
    been edited since the program was built."""
    uses: dict[str, list[int]] = {name: [] for name in program.input_names()}
    for name in program.accessed_buffers():
        uses[name] = program.uses(name)
    return uses


def loop_lifetime_overrides(
    program: LoopProgram,
) -> tuple[dict[str, int], dict[str, int]]:
    """Lifetime bounds past a buffer's flat uses, from ``program``'s loops.

    For each buffer some op accesses, ``live_interval`` widens its uses' range
    where a loop needs it: a value born outside a loop and read inside it stays
    alive through that loop (the back edge), a carry through its own loop, and a
    write that advances through the loop it advances in.  Returns
    ``(starts, ends)``: ``starts[name]`` is the interval's first slot where it is
    before the first use, and ``ends[name]`` one past its last slot (exclusive,
    like :func:`counted_loop_lifetime_overrides`) where it is after the last use.
    A buffer with no uses (a storage reached only through an in-place write) is
    skipped: it has no flat lifetime to extend.  Keys follow
    ``program.accessed_buffers()``.  Call ``program.check_current(graph, ...)``
    first where the graph may have changed since the program was built."""
    starts: dict[str, int] = {}
    ends: dict[str, int] = {}
    for name in program.accessed_buffers():
        uses = program.uses(name)
        interval = program.live_interval(name)
        if not uses or interval is None:
            continue
        lo, hi = interval
        if lo < uses[0]:
            starts[name] = lo
        if hi > uses[-1]:
            ends[name] = hi + 1
    return starts, ends


def counted_loop_entry(
    operations: list[Operation], op: Operation
) -> Optional[Operation]:
    """First operation of the outermost counted loop that ``op`` runs in.

    ``None`` when ``op`` is not a counted-loop member.  "First" is the first
    operation stamped with that loop's path; it sees only ``loop_member``
    stamps, not the body of a built ``LoopNode``.  :func:`loop_entry` is its
    execution-model replacement, and the one that agrees with the loop start
    :func:`loop_lifetime_overrides` reserves from.
    """
    outer = counted_loop_path(op)[:1]
    if not outer:
        return None
    return next((o for o in operations if counted_loop_path(o)[:1] == outer), None)


def loop_entry(program: LoopProgram, op: Operation) -> Optional[Operation]:
    """First operation of the outermost loop ``op`` runs in, per ``program``.

    The execution-model replacement for :func:`counted_loop_entry`: the loop
    is ``program.outermost(op)`` (a built ``LoopNode`` or a pending loop) and
    its first operation is the first slot of ``program.span``, which is the
    start :func:`loop_lifetime_overrides` uses, so a value placed immediately
    before the returned operation is inside the interval those overrides
    reserve for a value born outside the loop and read inside it.  ``None``
    when ``op`` runs in no loop.  Call ``program.check_current(graph, ...)``
    first where the graph may have changed since the program was built.
    """
    outer = program.outermost(op)
    if outer is None:
        return None
    span = program.span(outer)
    assert span is not None  # op runs in it, so the loop has a slot
    return program.ops()[span[0]]


def counted_loop_lifetime_overrides(
    graph: GraphLowering,
) -> tuple[dict[str, int], dict[str, int]]:
    """Return lifetime bounds for values reused by counted loops.

    The graph contains one textual copy of a loop body.  Ordinary liveness
    therefore sees only the first runtime iteration and may reuse a value's LX
    address later in that body, even though the next iteration reads it again.
    A value born outside a loop and read inside it must stay alive through that
    loop, including the backedge from its last textual read to its first read in
    the next iteration. Model it as live for the loop's full textual interval.
    This records that storage fact without adding fake reads to the flat uses
    (:func:`liveness`), while unrelated loop-local temporaries retain
    their ordinary per-iteration lifetimes.
    """

    group_path = counted_loop_path

    loop_start: dict[tuple[int, ...], int] = {}
    loop_end: dict[tuple[int, ...], int] = {}
    birth_group: dict[str, tuple[int, ...]] = {
        name: () for name in graph.graph_input_names
    }
    first_access: dict[str, int] = {}
    last_access: dict[str, int] = {}

    for index, op in enumerate(graph.operations):
        path = group_path(op)
        for depth in range(1, len(path) + 1):
            loop = path[:depth]
            loop_start.setdefault(loop, index)
            loop_end[loop] = index
        rw = op_read_writes(op)
        for dep in rw.writes:
            birth_group.setdefault(dep.name, path)
            first_access.setdefault(dep.name, index)
            last_access[dep.name] = index
        for dep in rw.reads:
            birth_group.setdefault(dep.name, ())
            first_access.setdefault(dep.name, index)
            last_access[dep.name] = index

    start_overrides: dict[str, int] = {}
    end_overrides: dict[str, int] = {}
    for index, op in enumerate(graph.operations):
        consumer_path = group_path(op)
        if not consumer_path:
            continue
        for dep in op_read_writes(op).reads:
            producer_path = birth_group.get(dep.name, ())
            common = 0
            while (
                common < len(producer_path)
                and common < len(consumer_path)
                and producer_path[common] == consumer_path[common]
            ):
                common += 1
            if common == len(consumer_path):
                continue
            enclosing_loop = consumer_path[: common + 1]
            start = loop_start[enclosing_loop]
            end = loop_end[enclosing_loop] + 1
            # Each bound is decided on its own, for every crossing value and not
            # only tagged carries. A loop-invariant read inside the body is also
            # read on every iteration, so a loop-local that dies before its first
            # in-loop read can share its address and clobber it across the
            # backedge; and gating the start on the end's condition skips it
            # entirely for a value that is also read after the loop.
            if start < first_access.get(dep.name, index):
                start_overrides[dep.name] = min(
                    start_overrides.get(dep.name, start), start
                )
            if end > last_access.get(dep.name, index) + 1:
                end_overrides[dep.name] = max(end_overrides.get(dep.name, 0), end)
    return start_overrides, end_overrides


def counted_loop_lifetime_end_overrides(graph: GraphLowering) -> dict[str, int]:
    """Compatibility wrapper returning only counted-loop lifetime ends."""

    return counted_loop_lifetime_overrides(graph)[1]


def mem_usage_by_buf(
    graph: GraphLowering,
    cache: Optional[dict] = None,
) -> dict:
    """
    Get a summary of memory usage of each operation.
    Includes detailed info of individual buf, e.g. mem_usage[<buf_name>],
    which has "size_per_core", "size", "core_div_mismatch", "op_inputs" fields
    NOTE:
    if a buf is not in core_div_mismatch => it has no users => graph output
    """
    # The mismatch reasons are surfaced by the residency path; here only the
    # per-buffer core count (with -1 marking a mismatch) drives mem_usage.
    num_cores_per_op, _, _ = get_ncores_for_buffers(graph, cache)
    mem_usage: dict = {}

    for op in graph.operations:
        buf_name = op.name
        buf = graph.get_buffer(buf_name)
        num_cores = num_cores_per_op.get(buf_name, -1)
        rw = op_read_writes(op)
        layout = buf.layout
        # Only ComputedBuffers backed by a real Spyre device layout
        # (FixedTiledLayout, which carries ``device_layout``) can be sized for
        # scratchpad/LX residency. Mutation aliases and plain host FixedLayout
        # buffers (e.g. fallback / CPU-roundtrip outputs) have no device_layout,
        # so they get the unsized sentinel below. Testing for FixedTiledLayout
        # here — rather than the broader ``isinstance(layout, FixedLayout)`` —
        # avoids excluding genuine device buffers, which subclass FixedLayout
        # and must be sized (see the ``layout.device_layout`` access below).
        if (
            isinstance(layout, MutationLayoutSHOULDREMOVE)
            or not isinstance(layout, FixedTiledLayout)
            or not isinstance(op, ComputedBuffer)
        ):
            mem_usage[buf_name] = {
                "size": -1,
                # Unsized sentinel (mirrors "size"); the core_div_mismatch flag
                # below carries validity, so no arithmetic on num_cores here.
                "size_per_core": -1,
                "core_div_mismatch": num_cores < 0,
                "op_inputs": [dep.name for dep in rw.reads],
            }
            continue
        dev_layout = layout.device_layout
        dev_size = get_device_size_in_bytes(dev_layout)
        mem_usage[buf_name] = {
            "size": dev_size,
            "size_per_core": dev_size // num_cores,
            "core_div_mismatch": num_cores < 0,
            "op_inputs": [dep.name for dep in rw.reads],
        }

    return mem_usage


def is_empty_tiled_layout(layout: object) -> bool:
    """A valid empty tensor needs no LX placement or input clone.

    Native stickification preserves zero outer extents. Do not confuse those
    with malformed negative extents, a missing stick axis, or a zero physical
    extent on a logically nonempty tensor: those still need strict validation.
    """
    if not isinstance(layout, FixedTiledLayout) or 0 not in layout.size:
        return False
    device_size = layout.device_layout.device_size
    return (
        bool(device_size)
        and device_size[-1] > 0
        and all(extent >= 0 for extent in device_size)
        and 0 in device_size[:-1]
    )


def storage_has_single_writer(
    graph: GraphLowering,
    producer: Operation,
    *,
    transferred_mutations: Sequence[Operation] = (),
) -> bool:
    """Prove fresh storage has no aliases or writers beyond its producer.

    Explicitly transferred mutations (a collective and its later accesses,
    moved onto a private drain) are exempted, including the alias an in-place
    collective declares on its operand. Ordinary gathered sources have no
    exemption. Inspect mutation/alias declarations as well as liveness
    dependencies.
    """
    return _single_writer_indexed(graph, producer, transferred_mutations)


# (id(graph) -> (op-list identity key, index, raisers, graph)); one graph at a
# time, so an old graph is never pinned.
_writer_index_cache: dict = {}


def _writer_index(graph: GraphLowering):
    """name -> [(op, strong)] for every op that mutates or aliases
    (``strong``) or writes ``name``, plus the ops whose declarations raise. Built in one pass
    over ``graph.operations`` and reused while that op list is unchanged (same
    ops, same order): the scan it replaces walked every op on every call, and
    scratchpad planning calls it per candidate (9k times on a 40-layer model)."""
    ops = graph.operations
    # Same ops in the same order, and no op's reads/writes changed in place
    # since (invalidate_op_read_writes bumps the generation).
    key = (read_writes_generation(), tuple(map(id, ops)))
    hit = _writer_index_cache.get(id(graph))
    if hit is not None and hit[0] == key:
        return hit[1], hit[2]
    index: dict[str, list] = {}
    raisers = []
    for op in ops:
        try:
            strong = set(op.get_mutation_names()) | set(
                op.get_inputs_that_alias_output()
            )
        except NotImplementedError:
            raisers.append((op, True))  # the scan returns False at this op
            continue
        for n in strong:
            index.setdefault(n, []).append((op, True))
        try:
            writes = {dep.name for dep in op_read_writes(op).writes}
        except NotImplementedError:
            # The scan only reads an op's writes when it is not the producer
            # (and the name is not already in its mutations/aliases).
            raisers.append((op, False))
            continue
        for n in writes - strong:
            index.setdefault(n, []).append((op, False))
    _writer_index_cache.clear()
    _writer_index_cache[id(graph)] = (key, index, raisers, graph)
    return index, raisers


def _single_writer_indexed(graph, producer, transferred_mutations) -> bool:
    index, raisers = _writer_index(graph)
    moved = {id(m) for m in transferred_mutations}
    name = producer.get_name()
    for op, always in raisers:
        if id(op) in moved:
            continue
        if always or op is not producer:
            return False
    for op, strong in index.get(name, ()):
        if id(op) in moved:
            continue
        if strong or op is not producer:
            return False
    return True


def _storage_has_single_writer_scan(
    graph: GraphLowering,
    producer: Operation,
    transferred_mutations: Sequence[Operation] = (),
) -> bool:
    """The full-graph scan ``_single_writer_indexed`` replaces; the reference
    its tests compare against."""
    name = producer.get_name()
    for op in graph.operations:
        if any(op is moved for moved in transferred_mutations):
            continue
        try:
            if (
                name in op.get_mutation_names()
                or name in op.get_inputs_that_alias_output()
                or (
                    op is not producer
                    and any(dep.name == name for dep in op_read_writes(op).writes)
                )
            ):
                return False
        except NotImplementedError:
            return False
    return True


def buffer_not_read_in_full(graph: GraphLowering, buf_name: str) -> bool:
    """True if any consumer reads less than the whole ``buf_name`` (a sliced,
    partial, or multi-offset read), or if the footprint can't be proven to
    cover the full buffer.

    An LX-pinned buffer is addressed by a single base (in SDSC codegen the
    ``start_address`` is ``layout.allocation["lx"]``); unlike the HBM path, a
    per-access slice offset is *not* folded into that base, and strided
    partial reads of a multi-dim buffer mis-address. Both failure modes read
    less than the full buffer per access:

    - multi-offset: ``x[:, 0:512] + x[:, 512:1024]`` — two half reads that
      both resolve to the LX base, yielding ``x0 + x0``;
    - partial slice: ``x[:, :, 0:64]`` — a sub-extent read that mis-addresses
      the 3D LX buffer.

    Only buffers every consumer reads in full (e.g. ``exp(x) + x``) are safe
    to LX-pin. We are deliberately conservative: an unprovable (symbolic)
    footprint is treated as unsafe, costing a missed optimization but never
    correctness.

    Why a guard and not a codegen fix: the root cause is that the SDSC LX
    address path (compute_ops._start_addr_data) uses only ``start_address``,
    dropping the per-access view offset that the HBM path folds in via
    ``core_idx_to_slice_offset``. It is a codegen gap, not a hardware limit.
    But folding ``sum(offsets)`` into the LX base only fixes part of it: the
    view offset interacts with per-core work-slicing (at multi-core the split
    changes which coordinate is constant vs per-core), so a correct fix must
    reconcile the view offset with the per-core LX work-slice geometry rather
    than add a single constant. Until that lands, the guard keeps such buffers
    in HBM (correct, just unpinned).
    """
    layout = getattr(graph.get_buffer(buf_name), "layout", None)
    # No layout, or a layout without a concrete size (e.g. MultiOutputLayout,
    # NoneLayout): we cannot prove a full read, so treat as unsafe to pin.
    size = getattr(layout, "size", None)
    if size is None:
        return True
    try:
        full = math.prod(int(concretize_expr(s)) for s in size)
    except (TypeError, ValueError):
        return True
    for op in graph.operations:
        for dep in op_read_writes(op).reads:
            if dep.name != buf_name:
                continue
            try:
                if int(dep.get_numel()) < full:
                    return True
            except (TypeError, ValueError, AttributeError):
                return True
    return False


def _is_tiled_advancing(op: Operation) -> bool:
    """True if ``op``'s output advances its address across a coarse-tile loop.

    LX addresses are never registered as ``affine.apply`` symbols in the SDSC
    JSON (see ``compute_ops.py``'s ``is_tiled_lx`` check), so a buffer that
    advances per loop iteration has no way to express its address change if
    pinned to LX. This derives the same answer ``is_tiled_lx`` derives, but
    earlier (at IR/allocation time) and directly from the write's index,
    letting the allocator exclude such buffers from LX candidacy up front
    instead of crashing at codegen time.

    Note this asks whether *this op's own write* advances (its index has a
    nonzero coefficient on a loop variable), not whether the op is tiled at
    all. A loop-internal buffer (e.g. drained by a copy op every iteration)
    can be tiled yet have its own write pinned at a fixed address; such a
    buffer is LX-eligible. A dim tiled down to per-tile extent 1 is squeezed out
    of the write's own dims but still moves the address, and the index shows it:
    missing it once let a mutation_write_back accumulator (e.g. flash attention's
    running max/denominator carry) reside in LX, where the advance later crashed.
    """
    layout = getattr(op, "layout", None)
    if not isinstance(layout, FixedTiledLayout):
        return False
    # The loop fact (False for an op in no loop) lives in loop_facts; the layout
    # gate above is an LX question and stays here.
    return output_advances_anywhere(op)


def _is_read_advancing_anywhere(
    name: str, buf_user_deps: dict[str, list[tuple[Operation, MemoryDep]]]
) -> bool:
    """True if some op reads buffer ``name`` via an advancing reference.

    ``_is_tiled_advancing`` only asks whether ``name``'s own *producing*
    write advances -- it says nothing about whether some other, unrelated
    op *reads* ``name`` via a reference that advances across that reader's
    own coarse-tile loop (e.g. a full HBM buffer with a fixed write, copied
    into a nested tile every outer iteration). ``SpyreKernel.
    _index_tile_advance`` derives a read reference's
    ``device_tile_advance_expr`` from the *consuming* op's own index, not
    from the producer's write -- so a reader can advance even when the
    producer's own write is fixed. ``compute_ops.py``'s ``is_tiled_lx``
    check applies to every ``TensorArg`` (read and write) at codegen time,
    so missing this at allocation time defers the same
    ``NotImplementedError`` to codegen instead of routing the buffer to
    HBM up front.

    For each reader op, each of ``name``'s ``MemoryDep`` reads is asked
    whether its index moves with one of the op's loop variables.
    """
    for reader_op, dep in buf_user_deps.get(name, []):
        if not is_looped(reader_op):
            continue
        # read_advances_anywhere is False when dep is not one of the reader's
        # MemoryDep reads (it is name's write on this op).
        read_deps = [
            d for d in op_read_writes(reader_op).reads if isinstance(d, MemoryDep)
        ]
        if read_advances_anywhere(reader_op, dep, reads=read_deps):
            return True
    return False


def dep_has_constant_offset(dep) -> bool:
    """True if ``dep`` accesses its buffer at a non-zero *constant* offset.

    A slice into a sub-region (e.g. ``x[:, 32:96]``) gives a ``MemoryDep``
    index like ``256*d0 + d1 + 32``, whose ``get_offset()`` -- every iteration
    variable set to 0 -- is ``32``.

    Coverage-aware: only a *constant* non-zero offset counts. Per-core /
    coarse-tile accesses carry their per-core shift as a symbol in the offset
    (``free_symbols`` non-empty), so those are NOT flagged -- avoiding the
    coarse-tile over-guard a flat-numel test would trigger. Deps with no usable
    index (``StarDep`` and friends) are likewise not flagged.
    """
    try:
        off = dep.get_offset()
    except (TypeError, ValueError, AttributeError):
        return False
    return off != 0 and not getattr(off, "free_symbols", frozenset())


def _writes_at_constant_offset(op: Operation) -> bool:
    """True if ``op`` writes any buffer at a non-zero constant offset -- a
    sliced in-place mutation into a sub-region (e.g. ``x[:, 32:96] = ...``).

    See :func:`dep_has_constant_offset` for what counts as such an offset.
    """
    return any(dep_has_constant_offset(dep) for dep in op_read_writes(op).writes)


def ops_in_offset_mutation_component(
    graph: GraphLowering,
) -> set[str]:
    """Pin the forward dependency closure of constant-offset mutation storage.

    Re-slicing an offset write or its downstream users can make its address
    arithmetic unschedulable or produce wrong results, including when all
    involved buffers are in HBM. ``cd_parent_matches`` only constrains LX
    residency, so adding mutation edges there cannot replace this guard.

    Follow reads from buffer to consumer, and MutationLayout links in both
    directions: an update and its target share storage. This also follows
    copy-backs and zero-offset writes reached through arbitrarily long reader
    chains. There is no hop limit. A reached writer brings its target and all
    of that target's readers into the closure, regardless of graph order.

    Do not follow ordinary reads backwards to their producers: the solver's
    residency gate already protects reads from independently re-sliced
    producers. In particular, padding an FFN input must not pin the upstream
    attention block (issue #4990). Downstream ops are conservatively pinned;
    this is a dependency boundary, not an exact address-dependence analysis.

    Symbolic coarse-tile offsets do not seed the walk; see
    :func:`_writes_at_constant_offset`.
    """
    seeds = [op.name for op in graph.operations if _writes_at_constant_offset(op)]
    if not seeds:
        return set()

    successors: dict[str, set[str]] = {}
    op_names = {op.name for op in graph.operations}
    for op in graph.operations:
        for dep in op_read_writes(op).reads:
            successors.setdefault(dep.name, set()).add(op.name)
        layout = getattr(op, "layout", None)
        if isinstance(layout, MutationLayoutSHOULDREMOVE):
            target = layout.target.get_name()
            successors.setdefault(op.name, set()).add(target)
            successors.setdefault(target, set()).add(op.name)

    reached: set[str] = set()
    stack = list(seeds)
    while stack:
        name = stack.pop()
        if name in reached:
            continue
        reached.add(name)
        stack.extend(successors.get(name, ()))
    return reached & op_names


def get_buffer_users(graph: GraphLowering) -> dict[str, list[Operation]]:
    buf_users_read_and_write: dict[str, list[Operation]] = {}
    for op in graph.operations:
        rw = op_read_writes(op)
        for dep in rw.reads | rw.writes:  # union of the OrderedSets
            buf = dep.name  # buffer name, i.e. a str
            buf_users_read_and_write[buf] = buf_users_read_and_write.get(buf, []) + [op]
    return buf_users_read_and_write


def _get_buffer_user_deps(
    graph: GraphLowering,
) -> dict[str, list[tuple[Operation, MemoryDep]]]:
    """Like get_buffer_users but pairs each op with the specific dep it uses.

    In-place ops (same op reads & writes the same buf) get two entries:
    one per dep. If their per-core views diverge — read at one index,
    write at another — the buffer is correctly rejected for LX, since
    that's a within-core data hazard, not just cross-op disagreement.
    """
    buf_user_deps: dict[str, list[tuple[Operation, MemoryDep]]] = {}
    for op in graph.operations:
        rw = op_read_writes(op)
        for dep in rw.reads | rw.writes:
            buf_user_deps.setdefault(dep.name, []).append((op, dep))
    return buf_user_deps


def _op_num_cores(op: Operation) -> int:
    """Cores implied by symbol-keyed ownership (defaults to one)."""
    ownership = getattr(op, "iteration_space_ownership", None)
    return ownership.physical_core_count if ownership is not None else 1


def get_ncores_for_buffers(
    graph: GraphLowering,
    cache: Optional[dict] = None,
    drained_readers: Optional[Mapping[str, Collection[str]]] = None,
) -> tuple[dict[str, int], dict[str, str], dict[str, PerCoreView]]:
    """
    Return ``(num_cores, mismatch_reasons, accepted_views)``, where ``num_cores`` maps each
    buffer name to the number of cores used by all the operations that use the
    buffer (``-1`` on a core-division mismatch) and ``mismatch_reasons`` maps
    each mismatched buffer name to a human-readable reason for the ``-1``, and
    ``accepted_views`` carries the exact physical view approved by the judge.

    Run before allocator post-optimization passes add dump/restore writes.

    Pass an optional `cache` dict to memoize `_per_core_view_on_buf`
    results across calls (e.g. across co-opt search leaves). Safe to
    share only within a single graph, since the cache key includes the
    op name and `dep` (which carries the buffer name).

    ``drained_readers`` maps a loop-carry storage to the post-loop accesses (a
    collective, its waits, later readers) that a validated drain plan will
    repoint at the post-loop drain.  The judge runs before that rewrite, so
    their uses are not the storage's.
    """
    from .lx_relayout import is_partial_lx_read, local_lx_subrange_certificate

    result: dict[str, int] = {}
    mismatch_reasons_cache: dict[str, str] = {}
    accepted_views: dict[str, PerCoreView] = {}
    buf_user_deps = _get_buffer_user_deps(graph)
    for buf_name, users in buf_user_deps.items():
        drained = (drained_readers or {}).get(buf_name)
        if drained:
            users = [(op, dep) for op, dep in users if op.get_name() not in drained]
        layout = getattr(graph.try_get_buffer(buf_name), "layout", None)
        if is_empty_tiled_layout(layout):
            # Reject before the unsplit whole-buffer view shortcut and before
            # positive-partition footprint measurement. The existing rejection
            # state also prevents publishing an LX view for an input clone.
            result[buf_name] = -1
            mismatch_reasons_cache[buf_name] = "empty tensor"
            continue
        # this dict includes graph input and output
        if any(isinstance(user, ExternKernel) for user, _ in users):
            # An opaque operation needs a materialized HBM tensor as its own
            # argument or result, even on one core. Dump/restore protects other
            # LX buffers merely live across that call; it does not change this
            # direct-operand contract.
            result[buf_name] = -1
            mismatch_reasons_cache[buf_name] = (
                f"FallbackKernel/ExternKernel user among {[u.get_name() for u, _ in users]}"
            )
            continue
        # _get_buffer_user_deps creates an entry only while appending its first
        # dependency, so every value in this dictionary is non-empty.
        # A K-split writer stores results only on the last reduction cores.
        # Ordinary LX placement cannot expose the unwritten buffers; explicit
        # completed-result copies select those writers in the relayout planner.
        ref_view = None
        ref_op_name = None
        mismatch_reason = None
        writer_cores = None
        for op, dep in users:
            view, flag, representable = _per_core_view_on_buf(op, dep, buf_name, cache)
            if not representable:
                mismatch_reason = (
                    f"ownership on '{op.get_name()}' cannot be represented "
                    "by the physical buffer layout"
                )
                break
            if ref_view is None:
                ref_view = view
                ref_op_name = op.get_name()
            op_rw = op_read_writes(op)
            if dep in op_rw.writes:
                # Size by the writer's core count (the writer sets per-core
                # footprint size/writer_cores; readers touch only their slice),
                # not max() over users. One writer per buffer (it's named after
                # its producing op; an in-place op recurs as a reader, not a
                # second writer). _op_num_cores folds in K-split factors, an
                # unfaithful output divisor — but a K-split sets `flag` and is
                # rejected below, so writer_cores divides only for output splits.
                writer_cores = _op_num_cores(op)
                if flag:
                    mismatch_reason = f"K-split writer '{op.get_name()}'"
                    break
            else:
                # Broadcast-read guard. `view` is how this consumer slices the
                # buffer; its core count is the product of the split factors.
                # When a consumer splits an iteration axis the buffer does not
                # have (e.g. a GEMM's free/N dim over a shared activation, or
                # its M dim over a shared weight), that split contracts out of
                # the view, so the view covers fewer cores than the op runs.
                # An LX (per-core scratchpad) buffer would then live on
                # view_cores cores but be read by op_cores; the cores without
                # a local copy read stale scratchpad -> wrong results. There is
                # no single-base LX broadcast, so treat it as a core-division
                # mismatch and keep the buffer in HBM (correct, just unpinned).
                # This is not writer-relative: it catches broadcast reads even
                # when the buffer has no in-graph writer (a graph input cloned
                # into LX) or when a producer's view happens to match the
                # broadcast footprint -- cases the partition-equivalence
                # check below cannot see.
                # work_slice_dims entries are (device-dim, split factor);
                # the per-dim core count is the split factor.
                view_cores = math.prod(f for _, f in view.work_slice_dims)
                if view_cores != _op_num_cores(op):
                    mismatch_reason = (
                        f"broadcast read on '{op.get_name()}': view covers "
                        f"{view_cores} cores but op runs {_op_num_cores(op)}"
                    )
                    break
            if ref_view is not None and not view.same_partition(ref_view):
                mismatch_reason = (
                    f"op '{ref_op_name}' ref {ref_view} != '{op.get_name()}' {view}"
                )
                break
        if mismatch_reason is None:
            producer = graph.try_get_buffer(buf_name)
            for op, dep in users:
                if dep in op_read_writes(op).reads and is_partial_lx_read(
                    producer, dep
                ):
                    if (
                        local_lx_subrange_certificate(
                            graph, producer, op, ref_view, ref_view
                        )
                        is None
                    ):
                        mismatch_reason = f"partial LX read on '{op.get_name()}'"
                        break
        if mismatch_reason is not None:
            num_cores = -1
            mismatch_reasons_cache[buf_name] = mismatch_reason
        else:
            # No writer (graph input, produced outside the graph): fall back
            # to the users' (matching) max count.
            num_cores = (
                writer_cores
                if writer_cores is not None
                else max(_op_num_cores(op) for op, _ in users)
            )
            assert ref_view is not None
            accepted_views[buf_name] = ref_view
        result[buf_name] = num_cores
    return result, mismatch_reasons_cache, accepted_views


def get_op_pointwise_inputs(op: Operation) -> list[str]:
    """Inputs whose every read addresses the pointwise output's storage index.

    Trace the ComputedBuffer, not Pointwise.inner_fn: the latter returns a
    value without emitting a store, so comparing against its stores is vacuous.
    Keep every read of each input; one transposed or offset read bars reuse even
    when another read of that same buffer matches the output.
    """
    if not isinstance(op, ComputedBuffer) or not isinstance(op.data, Pointwise):
        return []
    rw = op_read_writes(op)
    writes = [dep for dep in rw.writes if isinstance(dep, MemoryDep)]
    if len(writes) != 1:
        return []
    invalid = {
        dep.name
        for dep in rw.reads
        if not isinstance(dep, MemoryDep) or dep.index != writes[0].index
    }
    return [
        name
        for name in dict.fromkeys(dep.name for dep in rw.reads)
        if name not in invalid
    ]


def _padded_it_space(op: Operation) -> dict[Symbol, Expr]:
    """``op``'s padded iteration extents, or ``{}`` (keep ``dep.ranges``) for
    an op that is not divided by work division."""
    from torch_spyre._inductor.work_division import padded_iteration_space

    if not isinstance(op, ComputedBuffer):
        return {}
    try:
        return padded_iteration_space(op)
    except Unsupported:
        return {}


def _would_produce_lx_back_gap(
    graph: GraphLowering,
    buf_name: str,
    uses: list[int],
) -> bool:
    """Check if pinning a buffer to LX would produce a backGapCore_.

    A backGap fires when the in-core iteration and physical device extents
    differ, including the negative gap used for overlapping unfold reads.
    Generic LX gaps remain unsupported. The allocator may admit only a
    certified prefix-slice gather whose unsplit-K consumer uses a uniform
    outer tail gap, with a guaranteed disjoint full-buffer copy.

    The coverage is measured over the padded extents that codegen actually
    iterates over, so a padded dim that is fully iterated has no gap.
    """
    from .lx_relayout import local_lx_subrange_geometry

    buf = graph.get_buffer(buf_name)
    stl = buf.layout.device_layout
    device_size = stl.device_size

    for use_idx in uses:
        op = graph.operations[use_idx]
        padded = _padded_it_space(op)
        rw = op_read_writes(op)
        for dep in rw.reads | rw.writes:
            if dep.name != buf_name:
                continue
            if (
                dep in rw.reads
                and local_lx_subrange_geometry(graph, buf, op) is not None
            ):
                # Emission uses the proved compact input shape. Other readers
                # still undergo the ordinary back-gap test below.
                continue
            try:
                coords = device_coordinates(stl, dep, None)
            except Exception:
                continue
            ranges: dict[Symbol, Expr] = {
                sym: padded.get(sym, extent) for sym, extent in dep.ranges.items()
            }
            for d, coord_expr in enumerate(coords[:-1]):
                syms = coord_expr.free_symbols
                if not syms:
                    if device_size[d] > 1:
                        return True
                    continue
                if any(sym not in ranges for sym in syms):
                    continue
                # A device coordinate may be walked by several iteration symbols
                # (``2*d0 + floor(d2/64)``), so the covered extent is the
                # expression's upper bound over their ranges, not one symbol's
                # range. Picking one out of the ``free_symbols`` *set* also made
                # the verdict depend on PYTHONHASHSEED.
                covered = (
                    int(
                        bound_sympy(
                            coord_expr,
                            {sym: ValueRanges(0, int(ranges[sym]) - 1) for sym in syms},
                        ).upper
                    )
                    + 1
                )
                if device_size[d] > covered or (
                    device_size[d] < covered and coord_expr.as_coeff_Add()[1] in syms
                ):
                    return True
                # Normalization splits an affine coordinate such as 2*w + k
                # into nested axes. The original axis can be fully covered
                # while its inner k axis needs a negative backGap. Check that
                # overlap before allowing this buffer to reside in LX.
                from torch_spyre._inductor.work_division_constraints import (
                    overlapping_coordinate_extents,
                )

                if overlapping_coordinate_extents(
                    coord_expr, {sym: int(ranges[sym]) for sym in syms}
                ):
                    return True
    return False


def plot_buffers(buffers: list[LifetimeBoundBuffer], max_height: int):
    """Visualize a scratchpad allocation layout.

    Allocated buffers are shown in blue; buffers that exceed the capacity
    limit are shown in gray.  In-place parent/child pairs that share an
    address are highlighted: a dark overlay spans the combined lifetime and
    a green marker indicates the handoff tick.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    name_to_index = {b.name: i for i, b in enumerate(buffers)}

    fig, ax = plt.subplots()

    for buffer in buffers:
        addr = buffer.address
        if addr is None:
            continue
        color = "b" if addr + buffer.size <= max_height else "lightgray"
        rect = patches.Rectangle(
            xy=(buffer.start_time, addr),
            width=buffer.end_time - buffer.start_time,
            height=buffer.size,
            linewidth=0.3,
            edgecolor="r",
            facecolor=color,
            fill=True,
        )
        ax.add_patch(rect)

    for buffer in buffers:
        addr = buffer.address
        if addr is None:
            continue
        for p in buffer.in_place_parents:
            pj = name_to_index.get(p)
            if pj is None:
                continue
            parent = buffers[pj]
            if parent.address is None:
                continue
            if addr == parent.address:
                ax.add_patch(
                    patches.Rectangle(
                        xy=(parent.start_time, addr),
                        width=buffer.end_time - parent.start_time,
                        height=buffer.size,
                        linewidth=0.3,
                        edgecolor="r",
                        facecolor="k",
                        fill=True,
                        alpha=0.25,
                    )
                )
                ax.add_patch(
                    patches.Rectangle(
                        xy=(buffer.start_time, addr),
                        width=1,
                        height=buffer.size,
                        linewidth=0.3,
                        edgecolor="r",
                        facecolor="g",
                        fill=True,
                    )
                )

    max_time = max((b.end_time for b in buffers), default=0)
    ax.set_xlim(0, max_time)
    ax.set_ylim(0, max_height)
    return fig


def quality_plot(
    quality_logs: list[list[int]], temperature_logs: Optional[list[float]] = None
):
    """Plot quality (buffers allocated) over annealing steps.

    Each run is drawn as a thin blue line; their smoothed average is drawn
    in red.  When temperature data is available (typically recorded by
    a method from an annealing schedule), the first run's temperature schedule is
    overlaid on a log-scale right axis in green.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax1 = plt.subplots()
    for log in quality_logs:
        ax1.plot(log, "b", lw=1, alpha=0.1)

    if quality_logs:
        average = np.array(quality_logs).mean(axis=0)
        n_points = len(average)
        if n_points >= 20:
            n_smoothing = min(n_points // 10, 10)
            smoothed = np.convolve(average, np.ones(n_smoothing) / n_smoothing, "valid")
            ax1.plot(
                [x + n_smoothing / 2 for x in range(len(smoothed))],
                smoothed,
                "r",
                lw=3,
            )
        else:
            ax1.plot(average, "r", lw=3)

    if temperature_logs:
        ax2 = ax1.twinx()
        ax2.set_yscale("log")
        ax2.plot(temperature_logs, "g", lw=1)

    return fig


# Microseconds are the universal currency; every µs quantity is converted to an
# integer on this scale by exactly one rounding step, so accumulation is pure
# integer. 1e6 gives picosecond resolution -- ample for the smallest memory
# terms -- while Python's arbitrary-precision ints keep large sums exact.
US_FIXED_POINT_SCALE = 1_000_000


def to_fixed_us(us: float) -> int:
    """Map a non-negative microsecond quantity to the fixed-point integer scale
    with a single deterministic round-half-up step.

    Round-half-up on non-negative inputs is order-independent and platform-stable
    (no banker's rounding), which is what the determinism guarantee needs. An
    infinite cost (an infeasible split) is a caller error, flagged rather than
    silently mapped.
    """
    if not math.isfinite(us) or us < 0.0:
        raise ValueError(f"cost must be finite and non-negative, got {us!r}")
    return int(us * US_FIXED_POINT_SCALE + 0.5)


def hbm_bytes_per_us() -> float:
    """HBM bandwidth as bytes per microsecond, sourced from the native cost model
    (``_HBM_BW_GBS`` GB/s x 1000) so the memory objective and the cost model's
    own traffic term use the identical constant.

    Imported lazily so the fixed-point helper above stays importable without
    pulling in torch.
    """
    from torch_spyre._inductor import work_division  # noqa: PLC0415

    return float(work_division._HBM_BW_GBS) * 1000.0
