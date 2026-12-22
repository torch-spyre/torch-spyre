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

"""Generic, for_each_tile-independent bridge from a WhileLoop op to a
coarse-tile-shaped group of spliced ir.Operations.

Deliberately knows nothing about for_each_tile's own frontend contract
(Kind.SLICE/GATHER/INVARIANT, TileSpec, etc.) -- that classification lives in
wsr/for_each_tile_lowering.py, which is this module's only caller. Anything
here should stay reusable by a future, differently-shaped while_loop
producer.

Overall algorithm: ``splice_while_loop`` replaces a WhileLoop op with its
body subgraph's own ops spliced directly into the outer graph -- the loop
structure itself is discarded, with iteration folded into DimHints/levels by
the caller (wsr/for_each_tile_lowering.py). Splicing this single body copy
in once means every carry (one per position in ``while_op.carried_inputs``,
see ``CarryBinding``) needs its reads and writes rewired so this one copy
behaves like every trip at once. Three carry shapes exist, each rewired
differently:

  pass-through  the body never rewrites this carry (body_output IS the
                placeholder object). Its read is aliased straight to the
                real ``while_op.carried_inputs[i]`` object; nothing else is
                needed.
  accumulator   the body computes a new value each iteration, in place,
                read once at the end. Declared here and made in place by
                ``loop_carries.apply_loop_carries``, later in the
                pre-scheduling pipeline:

                  fill    the carry's own real initial buffer's pre-loop
                          producer seeds it
                  rewrite the single spliced copy of the body op that wrote
                          this carry (the update) is declared a
                          ``LoopCarryRecord`` here (via
                          ``_rewire_accumulator_output``); the pass then
                          makes it read and write that same real initial
                          buffer in place, standing in for every trip
                  drain   the buffer itself IS the final value after the
                          last trip; until the pass runs the loop result is
                          the update's own buffer, which the pass then
                          points at the storage

  stacking      each iteration writes a DIFFERENT SLICE of one larger
                result (e.g. ``scan``'s ``ys``). There is no intermediate
                per-iteration state to thread, so no scratch buffer is
                needed at all -- instead the destination buffer's own
                layout is folded from ``[trip_count, *tile]`` to the flat
                result shape via ``fold_stacked_carry_layout``, and the
                per-iteration write becomes an ordinary tile-advancing
                write into it.

See ``CarryBinding``'s own docstring for the accumulator/stacking split in
more detail, and ``splice_while_loop``'s docstring for how reads (two
distinct shapes: name-based ``ops.load`` calls vs. direct object references
held in ``.inputs``) and writes are actually redirected.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from ..errors import Unsupported
from ..logging_utils import get_inductor_logger
from ..loop_node import (
    LoopCarryRecord,
    all_ops,
    flat_view,
    insert_before,
    remove_buffer_op,
    remove_ops,
    replace_with_ops,
)

if TYPE_CHECKING:
    from torch._inductor import ir
    from torch._inductor.graph import GraphLowering

logger = get_inductor_logger("wsr.while_loop_bridge")


@dataclasses.dataclass(frozen=True)
class CarryBinding:
    """One WhileLoop carry: initial value, per-iteration scratch identity, final consumers.

    Attributes
    ----------
    carry_index:
        Position in ``while_op.carried_inputs`` / the body subgraph's
        ``graph_outputs`` -- carries are matched purely positionally on the
        raw IR (see ``ir.py``'s ``WhileLoop.create``, which asserts
        ``len(carried_inputs) == len(body_outputs)``).
    initial:
        ``while_op.carried_inputs[carry_index]`` -- the pre-loop value that
        seeds the carry's scratch buffer (the "fill" step).
    body_output:
        ``while_op.body_subgraph.graph.graph_outputs[carry_index]`` -- the
        body's own per-iteration result for this carry position (what the
        "rewrite" step redirects the body's write to, and what "drain"
        reads after the last iteration).
    scratch_name:
        Persistent buffer identity threaded through every iteration.
    stacking:
        Whether this carry is a STACKING carry rather than an ACCUMULATOR.
        The raw IR models the two identically -- both are just a position in
        ``carried_inputs``/``body_outputs`` -- but they need opposite
        treatment, and only the caller (which understands the producing
        frontend's contract) can tell them apart:

        - **Accumulator** (``stacking=False``, the default): the same
          logical value, same shape, updated in place every iteration and
          read once at the end. This is the pattern the existing
          fill/rewrite/drain ``scratch_name`` redirect is built for, and it
          is left completely untouched by the stacking machinery below.
        - **Stacking** (``stacking=True``): each iteration writes a
          DIFFERENT SLICE of one larger result -- ``scan``'s ``ys``
          accumulation, which upstream materializes as a
          ``[trip_count, *tile]`` buffer that the caller then folds back to
          ``[trip_count * tile[0], *tile[1:]]``. There is no intermediate
          per-iteration state to thread, so it needs no scratch buffer at
          all; what it needs instead is for its own destination buffer's
          layout to BE the folded shape, so the per-iteration write is an
          ordinary tile-advancing write into it. See
          ``fold_stacked_carry_layout``.
    """

    carry_index: int
    initial: Any
    body_output: Any
    scratch_name: str
    stacking: bool = False


def carry_bindings_for(
    while_op: "ir.WhileLoop",
    stacking_indices: "frozenset[int] | None" = None,
) -> list[CarryBinding]:
    """Build one CarryBinding per position in while_op.carried_inputs.

    ``stacking_indices`` names the carry positions the caller has classified
    as stacking rather than accumulator carries (see ``CarryBinding``'s
    ``stacking`` docstring); omitting it treats every carry as an
    accumulator, the pre-existing behaviour.
    """
    stacking_indices = stacking_indices or frozenset()
    carried_inputs = while_op.carried_inputs
    body_outputs = while_op.body_subgraph.graph.graph_outputs
    return [
        CarryBinding(
            carry_index=i,
            initial=initial,
            body_output=body_outputs[i],
            scratch_name=f"while_carry_{id(while_op)}_{i}",
            stacking=i in stacking_indices,
        )
        for i, initial in enumerate(carried_inputs)
    ]


def _body_fx_carry_is_passthrough(while_op: "ir.WhileLoop", carry_index: int) -> bool:
    """Return whether the original body returns this carry placeholder unchanged.

    ``WhileLoop.create`` applies ``require_exact_strides`` to every lowered IR
    body output after tracing the body FX graph.  For a scan ``xs`` carry that
    is semantically pass-through, that stride repair can introduce a copy and
    make the IR output's buffer name differ from the placeholder name.  The FX
    graph still retains the semantic identity: output ``i`` is placeholder
    ``i``.  Consult it so the copy is not mistaken for an accumulator update
    and rewritten in place onto a differently-ranked input view.
    """
    from torch.utils._pytree import tree_leaves

    body_graph = getattr(getattr(while_op, "body_subgraph", None), "graph", None)
    module = getattr(body_graph, "module", None)
    fx_graph = getattr(module, "graph", None)
    if fx_graph is None:
        logger.debug(
            "cannot inspect FX pass-through identity for carry %d: "
            "body_subgraph.graph.module.graph is unavailable",
            carry_index,
        )
        return False

    placeholders = [node for node in fx_graph.nodes if node.op == "placeholder"]
    output = next((node for node in fx_graph.nodes if node.op == "output"), None)
    if output is None or not output.args:
        return False

    outputs = tree_leaves(output.args[0])
    return (
        carry_index < len(placeholders)
        and carry_index < len(outputs)
        and outputs[carry_index] is placeholders[carry_index]
    )


def fold_stacked_carry_layout(node: Any, trip_count: Any) -> bool:
    """Collapse a stacking carry's buffer from [trip, *tile] to the folded shape.

    Upstream's ``scan`` lowering allocates a stacking carry (see
    ``CarryBinding.stacking``) as a genuinely rank-(n+1)
    ``[trip_count, *tile]`` "stack of tiles" buffer, and returns the real
    result as a ``ReinterpretView`` of it with the leading two axes merged --
    a pure view, since merging two contiguous leading axes is expressible in
    strides.

    This bridge's splice discards the loop structure and folds iteration
    into DimHints, so the per-iteration write becomes an ordinary
    tile-advancing write into one flat destination. That destination's own
    layout must therefore be the FOLDED shape: leaving the rank-(n+1)
    stacked layout in place is what produced the
    ``AssertionError: size=[8, 6], stride=[12, 6, 1]`` in
    ``coarse_tile.py``'s ``_allocate_full_buffer`` -- the write's planned
    full ranges are 2-D while the buffer it targets is still 3-D.

    Rewrites ``node``'s layout in place to
    ``[trip_count * tile[0], *tile[1:]]`` with the corresponding contiguous
    strides, and drops the matching leading axis from its ``data.ranges``
    when it has one. The two are the same storage with the same element
    order, so nothing about what the buffer holds changes -- only how many
    axes name it.

    Mutating in place (rather than substituting a fresh buffer object
    everywhere, as ``_substitute_direct_input_refs`` must do for a
    placeholder) is safe because a ``Layout`` object belongs to exactly one
    buffer: verified for this shape that the carry buffer, the body's own
    placeholder, and the graph output's ``ReinterpretView`` each hold a
    distinct ``FixedLayout`` instance. The graph output's view is unaffected
    -- it already describes the folded shape, so after this it is an exact
    identity view of the buffer instead of a reshape of it.

    Returns True if a fold was applied, False if the layout was not a
    foldable stacked shape (already folded, non-contiguous leading axes, or
    a symbolic trip count that does not match the leading extent). Declining
    is not an error: a caller that mis-classifies a carry as stacking simply
    gets the pre-existing behaviour rather than a corrupted layout.
    """
    import sympy
    from torch._inductor import ir
    from torch._inductor.ir import FixedLayout

    while isinstance(node, ir.MutableBox):
        node = node.data
    layout = getattr(node, "layout", None)
    if not isinstance(layout, FixedLayout):
        return False

    size = list(layout.size)
    stride = list(layout.stride)
    if len(size) < 2:
        return False
    # The stacked axis must be the leading one, with exactly the trip count
    # as its extent, and the fold must be a pure reshape: axis 0's stride has
    # to be exactly axis 1's extent times axis 1's stride, or the merged axis
    # cannot be described by a single stride. Skip that check when axis 1
    # has extent 1: a size-1 axis never advances, so its stride is moot for
    # addressing purposes and Spyre's own device-layout assignment leaves it
    # as a degenerate 0 rather than the "natural" contiguous value -- e.g. a
    # tile_size=1 inner for_each_tile's stacking carry folds [trip, 1, *rest]
    # with stride=[row_stride, 0, ...], which is still a pure reshape (the
    # merged axis's extent is trip_count * 1 == trip_count) even though
    # stride[0] != size[1] * stride[1] literally (row_stride != 1 * 0).
    if sympy.simplify(sympy.sympify(size[0]) - sympy.sympify(trip_count)) != 0:
        return False
    if size[1] != 1 and sympy.simplify(stride[0] - size[1] * stride[1]) != 0:
        return False

    new_size = [size[0] * size[1], *size[2:]]
    # When axis 1 has extent 1, stride[1] is the degenerate placeholder (see
    # above) rather than the real per-step stride -- the merged axis must
    # step by stride[0] (how far one trip moves) instead.
    new_stride = [stride[0] if size[1] == 1 else stride[1], *stride[2:]]
    node.layout = FixedLayout(
        layout.device, layout.dtype, new_size, new_stride, layout.offset
    )

    data: Any = getattr(node, "data", None)
    ranges = getattr(data, "ranges", None)
    if data is not None and ranges is not None and len(ranges) == len(size):
        # An `aten.empty_strided`-origin allocation has all-zero ranges (it
        # iterates over nothing); a real fill has the buffer's own extents.
        # Merging the two leading entries is correct either way, and keeps
        # data.ranges' rank in step with the layout's -- Inductor's
        # `indexer` asserts the two agree when it extracts this buffer's
        # own write MemoryDep.
        try:
            node.data = dataclasses.replace(
                data, ranges=[ranges[0] * ranges[1], *ranges[2:]]
            )
        except TypeError:
            # Not a dataclass with a `ranges` field we can rebuild; leave it
            # (and the layout fold above) rather than half-applying.
            node.layout = layout
            return False
    return True


def _transplant_buffer_registrations(
    graph: "GraphLowering",
    body_graph: "GraphLowering",
    body_ops: list["ir.Operation"],
) -> None:
    """Register body_ops' own output buffers into graph, not just body_graph.

    Every ComputedBuffer/Buffer an op produces self-registers into whichever
    GraphLowering instance is V.graph at construction time (see
    GraphLowering.register_buffer/register_operation) -- for a while_loop
    body that is the *inner* SubgraphLowering built for the body subgraph,
    never the outer graph this bridge splices ops into. SubgraphLowering
    does not delegate lookups to its .parent, so leaving this unpatched
    means every downstream V.graph.get_buffer(name)/get_operation(name) call
    against the spliced ops (e.g. coarse_tile.py's read-copy planning) fails
    with "Failed to find buffer/operation matching name ...".

    Only copies the entries this bridge and its callers are known to read
    (name_to_buffer/buffers/name_to_op/mutated_buffers) -- not a general graph
    merge. make_loader consults mutated_buffers: without it, a buffer written
    only through mutations (the output of a cat) reads as its placeholder
    body.
    """
    for op in body_ops:
        op_name = getattr(op, "get_operation_name", lambda: None)()
        if op_name is not None and op_name in body_graph.name_to_op:
            graph.name_to_op[op_name] = op
        for buf in op.get_outputs() if hasattr(op, "get_outputs") else ():
            buf_name = buf.get_name()
            if buf_name in body_graph.name_to_buffer:
                graph.name_to_buffer[buf_name] = buf
                if buf not in graph.buffers:
                    graph.buffers.append(buf)
            if buf_name in body_graph.mutated_buffers:
                graph.mutated_buffers.add(buf_name)


def _substitute_direct_input_refs(
    body_ops: list["ir.Operation"],
    ref_map: dict[str, Any],
) -> None:
    """Rewrite direct object references to a spliced-away placeholder.

    Ops without an `inner_fn` (DynamicScalar, ExternKernelOut, ...) hold
    their reads as direct Python object references in `.inputs`, not as
    named index-expression loads: DynamicScalar.inputs[0] is always the
    body's own iteration-carry placeholder object, and ExternKernelOut's
    per-tile operand input is either the placeholder object itself or a
    frozen ReinterpretView/mutable StorageBox wrapping it. Renaming a dict
    entry (as redirect_computed_buffer_reads does for inner_fn loads) does
    nothing for these -- the object reference itself must be replaced.

    A third read shape exists alongside the two documented above: a
    ComputedBuffer with a MutationLayoutSHOULDREMOVE layout holds its
    mutation target as a direct object reference on `op.layout.target`
    (set once in Layout.__init__ and never renamed) -- not in `.inputs`,
    not a named ops.load. E.g. a body-internal constant_pad_nd/copy pair
    can target the body's own per-tile-invariant operand placeholder (a
    map-mode carry), which after splicing is never registered in the outer
    graph's buffer namespace -- V.graph.get_buffer(target_name) in
    propagate_layouts.py's mutation-op handling then raises "Failed to find
    buffer matching name ...". Patch op.layout.target in place the same way
    as an `.inputs` entry (one level of StorageBox unwrapping included) so
    it resolves to the real outer-graph object splice_while_loop already
    computed, exactly as `.inputs` entries do.

    ref_map maps a placeholder buffer's own name to the real object it
    should resolve to (a carry's scratch buffer, or the real outer-graph
    value for a non-carry per-tile operand). Mutates each op's `.inputs`
    list in place (`ExternKernel.inputs` is an ordinary mutable list) and,
    for the one observed wrapped case (StorageBox, itself mutable) rewrites
    the wrapper's `.data` in place rather than fighting ReinterpretView's
    frozen dataclass -- ReinterpretView.data is looked up dynamically by
    every consumer, so the wrapped StorageBox's identity does not need to
    change, only what it points at.

    A fourth read shape exists for a NESTED for_each_tile: a nested
    `ir.WhileLoop` op (the inner loop, still an ordinary entry of `body_ops`
    until it is itself spliced on a later fixed-point pass) holds its own
    reads as direct object references on `.carried_inputs`/
    `.additional_inputs` -- separate list attributes from `.inputs`
    (`WhileLoop.__init__` assigns `self.carried_inputs = carried_inputs`
    directly, while `.inputs` is a distinct, repacked tensor-only list built
    by `ExternKernel.__init__` via `_split_by_sym_type`). Patching `.inputs`
    alone leaves `.carried_inputs`/`.additional_inputs` pointing at this
    (outer) body's own placeholder objects, which are never registered in
    the outer graph's buffer namespace once this splice completes -- so
    `carry_bindings_for`/`splice_while_loop`, run against the inner loop on
    the next fixed-point pass, would resolve a stale placeholder name and
    crash downstream (`Failed to find buffer matching name ...`), same as
    the `.inputs`/`.layout.target` shapes above. Patch both lists in place,
    same substitution rule as `.inputs`.

    Whole-object substitution (rebinding a list slot or `.layout.target`
    directly to the resolved replacement) is only correct when the node
    being replaced is a bare identity wrapper for the placeholder -- i.e. it
    contributes no reslicing/offset/layout information of its own beyond
    forwarding to the placeholder. `ReinterpretView` is NOT such a wrapper:
    `ReinterpretView.get_name()` delegates to `self.data.get_name()` (see
    ir.py), so `resolve()` happily resolves a `ReinterpretView` by the name
    of the placeholder it wraps -- but the `ReinterpretView` itself carries
    its own real `FixedLayout`/offset describing a *slice* of that
    placeholder (e.g. one per-iteration tile of an invariant operand).
    Substituting the whole `ReinterpretView` object away, as a naive
    `resolve(node) is not None` check would do, silently discards that
    slice/offset and hands consumers the placeholder's raw, untiled layout
    instead: a MutationLayoutSHOULDREMOVE target's real_layout() would then
    deliver the untiled buffer's layout while the mutation op's own store
    still computes indices against the tile's own small iteration domain --
    a well-formed but wrong-slice layout, which surfaces downstream as a
    stride/size mismatch wherever a consumer's `_fixed_indexer` was closed
    over the tile's own FixedLayout but the unwrap chain now bottoms out at
    the InputBuffer's untiled one instead. So: only replace whole-node when
    the node has no distinguishing layout of its own (a bare
    StorageBox/InputBuffer/TensorBox pass-through);
    for a ReinterpretView (or any node whose own `.data` is a StorageBox
    still pointing at the placeholder), unwrap one level and patch the
    inner StorageBox's `.data` in place instead, leaving the ReinterpretView
    node itself (and its own layout/offset) completely untouched.
    """
    from torch._inductor import ir

    def resolve(node):
        name = getattr(node, "get_name", lambda: None)()
        return ref_map.get(name)

    def substitute(node, setter):
        """Rewire one reference to node to the real object in ref_map.

        Returns True if a substitution was made. Only rebinds the whole
        node via `setter` when node is a bare pass-through wrapper (no
        layout/offset of its own to lose); a ReinterpretView (or anything
        else wrapping a StorageBox that itself resolves) is instead patched
        one level down, in place, preserving the outer node's identity and
        its own layout/offset.
        """
        base = getattr(node, "data", None)
        if isinstance(base, ir.StorageBox):
            inner_replacement = resolve(base.data)
            if inner_replacement is not None:
                # inner_replacement resolves from ref_map, whose values are
                # whatever object shape while_op.carried_inputs/inputs held
                # -- typically a TensorBox(StorageBox(...)) MutableBox, same
                # as any other real graph value -- but StorageBox.data must
                # hold the innermost real node (a Buffer/View/Loops), never
                # another MutableBox, or consumers that expect exactly one
                # level of box
                # (unwrap_views's own MutableBox arm recurses fine, but
                # make_indexer()/get_layout() chains built before this
                # point were not written expecting a double-boxed shape).
                # Unwrap down to the innermost non-MutableBox object, same
                # as MutationLayoutSHOULDREMOVE.get_buffer()'s own
                # unwrap_views helper does.
                while isinstance(inner_replacement, ir.MutableBox):
                    inner_replacement = inner_replacement.data
                base.data = inner_replacement
                return True
            return False
        replacement = resolve(node)
        if replacement is not None:
            setter(replacement)
            return True
        return False

    for op in body_ops:
        inputs = getattr(op, "inputs", None)
        if inputs:
            for i, inp in enumerate(inputs):
                substitute(inp, lambda r, i=i: inputs.__setitem__(i, r))

        if isinstance(op, ir.WhileLoop):
            for attr in ("carried_inputs", "additional_inputs"):
                nested_inputs = getattr(op, attr, None)
                if not nested_inputs:
                    continue
                for i, inp in enumerate(nested_inputs):
                    substitute(
                        inp, lambda r, lst=nested_inputs, i=i: lst.__setitem__(i, r)
                    )

        layout = getattr(op, "layout", None)
        if not isinstance(layout, ir.MutationLayoutSHOULDREMOVE):
            continue
        target = layout.target

        def _set_target(r, layout=layout):
            layout.target = r

        substitute(target, _set_target)


def _extra_readers_of_placeholder(
    placeholder_name: str,
    body_output_name: str,
    body_ops: list["ir.Operation"],
) -> list["ir.Operation"]:
    """Return every spliced op that executes AFTER body_output_name's own
    producer and still reads placeholder_name (the carry's OLD,
    pre-iteration value).

    ``_rewire_accumulator_output`` declares the carry, and ``apply_loop_carries``
    makes the carry's new value land in place in the carry's own initial
    buffer -- correct for PyTorch's ``while_loop``
    semantics (which give every iteration's body a copy-in/compute/copy-out
    view of each carry) only because the *read* side is also redirected to
    that same buffer (see splice_while_loop's ``name_map``). Once the
    producer's write has landed there, any OTHER op that still reads
    placeholder_name is asking for the OLD value but will actually observe
    the NEW one -- a write-after-read hazard invisible to ``split_k_fn``
    (whose ``acc + x @ y`` reads the carry exactly once, in the producer
    itself) but real for a body like online-softmax's ``correction =
    exp(m - m_new)``, which legitimately needs both m's old value and its
    freshly-computed new value in the same pass.

    The exemption is by EXECUTION ORDER, not by identity with the producer
    op alone: a multi-op producer chain (e.g. online-softmax's `l_new = l *
    correction + p.sum(...)`, where `buf12 = l * correction` reads l's
    placeholder and only the later `buf14 = buf12 + buf13` is
    body_output_name/the op _rewire_accumulator_output aliases in place)
    has earlier steps that read the placeholder before the in-place write
    has happened -- those reads are safe regardless of whether they are
    body_output_name's own op. Only ops that appear AFTER body_output_name
    in body_ops's topological order and still read placeholder_name are
    real hazards.

    Uses op.get_read_writes() rather than hand-parsing inner_fn/.inputs, so
    both read shapes (named ops.load calls and DynamicScalar/
    ExternKernelOut's direct object-reference inputs) surface uniformly
    regardless of op kind.

    get_read_writes() is not guaranteed to succeed for every Operation
    subclass that can appear in a spliced while-loop body -- e.g.
    ComputedBuffer's implementation traces inner_fn symbolically via
    extract_read_writes(), which can raise for reasons that are hard to
    enumerate exhaustively (unhandled ops, symbolic-shape edge cases). A
    failure here means this function cannot determine whether op reads
    placeholder_name, so treating it as "no read" would risk silently
    missing a real write-after-read hazard. Raise instead of guessing.
    """

    def _matches_body_output(op: "ir.Operation") -> bool:
        op_name = getattr(op, "get_operation_name", lambda: None)()
        buf_name = getattr(op, "get_name", lambda: None)()
        return body_output_name in (op_name, buf_name)

    body_output_idx = next(
        (i for i, op in enumerate(body_ops) if _matches_body_output(op)),
        None,
    )

    extra_readers = []
    for idx, op in enumerate(body_ops):
        if body_output_idx is not None and idx <= body_output_idx:
            # Runs at-or-before the in-place write lands; sees the old
            # value by construction of program order, including
            # body_output_name's own producer (expected to read the old
            # value once, to compute the new one from it).
            continue
        op_name = getattr(op, "get_operation_name", lambda: None)()
        try:
            rw = op.get_read_writes()
        except Exception as e:
            raise Unsupported(
                "_extra_readers_of_placeholder: get_read_writes() raised for"
                f" {op_name}, so the write-after-read hazard check for"
                f" placeholder {placeholder_name!r} cannot be completed: {e}"
            ) from e
        read_names = {getattr(d, "name", None) for d in rw.reads}
        if placeholder_name in read_names:
            extra_readers.append(op)
    return extra_readers


def _is_full_span_relayout(view_layout: Any, storage_layout: Any) -> bool:
    """Zero-offset, same-rank view that addresses a whole dense backing once.

    Requires, for BOTH the view and the backing storage: zero offset and
    non-overlapping dense strides (torch's existing
    ``_is_non_overlapping_and_dense_or_false`` -- no new stride logic), equal
    element counts, and equal rank. Equal numel + a dense view alone is
    insufficient: ``[2, 2]/[1, 1]`` overlaps, and a dense view over a holed
    backing (``storage [2, 2]/[3, 1]``, ``view [2, 2]/[2, 1]``) would read
    addresses the logical element copy never wrote. Under this proof a storage
    copy costs exactly the view's own size (no amplification) and re-applying
    the view preserves addressing. Symbolic or non-integer layout values are
    unprovable; malformed layouts raise rather than hiding a compiler defect.
    """
    import sympy
    from torch._prims_common import _is_non_overlapping_and_dense_or_false

    def _concrete(vals):
        """Python ints, or None for symbolic, non-integer or non-finite values."""
        out = []
        for v in vals:
            e = sympy.sympify(v)
            if e.free_symbols or e.is_integer is not True:
                return None
            out.append(int(e))
        return out

    if len(view_layout.size) != len(storage_layout.size):
        return False
    # Real Inductor layouts carry sympy.Integer; torch's density predicate
    # runs its comparisons through guard_or_false, which asserts a Python
    # bool and rejects sympy Boolean*. Concretize first.
    for layout in (view_layout, storage_layout):
        if _concrete([layout.offset]) != [0]:
            return False
        size = _concrete(layout.size)
        stride = _concrete(layout.stride)
        if size is None or stride is None:
            return False
        if not _is_non_overlapping_and_dense_or_false(size, stride):
            return False
    view_numel = _concrete([sympy.prod(view_layout.size)])
    storage_numel = _concrete([sympy.prod(storage_layout.size)])
    return view_numel is not None and view_numel == storage_numel


def _copy_source_and_view(source: Any) -> "tuple[Any, Any]":
    """Resolve what to copy and the view to re-apply over the copy.

    Returns ``(storage, view_layout_or_None)``. A plain buffer copies itself.
    A ``ReinterpretView`` passing ``_is_full_span_relayout`` copies its backing
    storage and re-applies the view. Any other view is refused with a precise
    ``Unsupported``: the previous "copy the view as-is" form builds an
    origins-less non-identity op that ``propagate_layouts``' #4458 guard
    rejects far downstream with a misleading message.
    """
    from torch._inductor import ir

    target = source
    while isinstance(target, (ir.MutableBox, ir.TensorBox, ir.StorageBox)):
        target = target.data
    if not isinstance(target, ir.ReinterpretView):
        if isinstance(target, ir.BaseView):
            # A lazy transform (PermuteView/SliceView) reports the BACKING
            # layout from get_layout(), so treating it as a backing identity
            # would silently drop the transform. Refuse precisely.
            raise Unsupported(
                "while_loop carry copy of a "
                f"{type(target).__name__} is not supported; only a "
                "ReinterpretView over a Buffer is"
            )
        return target, None

    view_layout = target.get_layout()
    storage = _storage_buffer(target)
    if not isinstance(storage, ir.Buffer):
        raise Unsupported(
            "while_loop carry copy: ReinterpretView backing is a "
            f"{type(storage).__name__}, not a Buffer"
        )
    if _is_full_span_relayout(view_layout, storage.layout):
        return storage, view_layout
    raise Unsupported(
        "while_loop carry copy of a view needs a zero-offset, dense, "
        "equal-numel, same-rank relayout of the backing storage; got view "
        f"size={list(view_layout.size)} stride={list(view_layout.stride)} "
        f"offset={view_layout.offset} over backing "
        f"size={list(storage.layout.size)} stride={list(storage.layout.stride)}"
    )


def _make_copying_buffer(graph: "GraphLowering", source: Any, name: str) -> Any:
    """Build and register an identity copy of the plain buffer ``source``.

    Shared by the in-loop WAR snapshot and the pre-loop carry-ownership copy
    (both resolve any view via ``_copy_source_and_view`` first); they differ
    only in where the result is inserted. The copy has **empty origins**: it
    has no FX producer, and ``compute_layouts`` dispatches on origins (a
    borrowed origin would make it lay out as the source's producer). The #4458
    identity-access branch accepts an origins-less identity copy by design.
    """
    from torch._inductor import ir
    from torch._inductor.ir import ComputedBuffer, FixedLayout, Pointwise

    layout = source.layout
    buf_layout = FixedLayout(
        layout.device,
        layout.dtype,
        list(layout.size),
        list(layout.stride),
    )
    data = Pointwise(
        device=layout.device,
        dtype=layout.dtype,
        inner_fn=source.make_loader(),
        ranges=list(layout.size),
    )
    buf = ComputedBuffer(name=name, layout=buf_layout, data=data)
    buf.operation_name = name
    buf.origins = ir.OrderedSet()

    # Built outside any SubgraphLowering context, so it never self-registered
    # (see _transplant_buffer_registrations) -- register it directly on the
    # outer graph so get_buffer/get_operation lookups succeed.
    graph.name_to_op[name] = buf
    graph.name_to_buffer[name] = buf
    if buf not in graph.buffers:
        graph.buffers.append(buf)
    return buf


def _snapshot_carry_placeholder(
    graph: "GraphLowering",
    placeholder_name: str,
    body_output_name: str,
    real_input: Any,
    extra_readers: list["ir.Operation"],
    body_ops: list["ir.Operation"],
) -> list["ir.Operation"]:
    """Preserve a WAR-hazardous carry's old value for its extra readers.

    Inserts a fresh ComputedBuffer that copies real_input's current
    (pre-iteration) contents, placed in body_ops immediately before the
    carry's own producer op, then redirects each op in extra_readers to
    read that snapshot instead of placeholder_name -- so they keep seeing
    the OLD value even after the producer's in-place write (installed by
    ``_rewire_accumulator_output``, which still runs unchanged) has
    overwritten real_input with the NEW one.

    This is the correctness-first fallback for the WAR hazard
    ``_extra_readers_of_placeholder`` detects: it always produces a working
    (if not maximally efficient) program by paying for one extra copy per
    hazardous carry per splice. A later pass could elide that copy whenever
    it can prove the snapshot is never actually needed (e.g. hoisting it
    out of a loop, or noticing the extra readers don't survive some other
    transform) -- deliberately deferred, not attempted here.

    Returns body_ops with the snapshot inserted; extra_readers' own
    ComputedBuffer objects are reconstructed in place within that list (via
    redirect_computed_buffer_reads) exactly as splice_while_loop's own
    global name_map rewrite does for every other redirected read.
    """
    from torch._inductor import ir
    from torch_spyre._inductor.pass_utils import redirect_computed_buffer_reads

    storage, view_layout = _copy_source_and_view(real_input)
    snapshot_name = graph.qualify_name(f"while_loop_carry_snapshot_{placeholder_name}")
    snapshot_buf = _make_copying_buffer(graph, storage, snapshot_name)
    snapshot_value = (
        ir.ReinterpretView(data=ir.StorageBox(snapshot_buf), layout=view_layout)
        if view_layout is not None
        else snapshot_buf
    )

    # The producer isn't always a ComputedBuffer -- e.g. online-softmax's
    # `p @ v_tile` term makes it a FallbackKernel/MultiOutput pair, with the
    # MultiOutput carrying body_output_name. Match by name, not type, so
    # the snapshot lands before whichever op shape actually produces it.
    # Check both get_operation_name() and get_name(), matching
    # _extra_readers_of_placeholder's own _matches_body_output -- callers
    # pass the same body_output_name to both functions, so a name that only
    # resolves via one of the two accessors must still be found here.
    producer_idx = next(
        i
        for i, op in enumerate(body_ops)
        if body_output_name
        in (
            getattr(op, "get_operation_name", lambda: None)(),
            getattr(op, "get_name", lambda: None)(),
        )
    )
    producer = body_ops[producer_idx]
    if isinstance(producer, ir.MultiOutput):
        parent = (getattr(producer, "inputs", None) or [None])[0]
        if isinstance(parent, ir.WhileLoop):
            # The output proxy follows execution of the nested loop. Take
            # the old carry's snapshot before that execution, not after it.
            producer_idx = body_ops.index(parent)
    body_ops = list(body_ops)
    body_ops.insert(producer_idx, snapshot_buf)

    local_map = {placeholder_name: snapshot_name}
    for reader in extra_readers:
        idx = body_ops.index(reader)
        if hasattr(reader, "data"):
            body_ops[idx] = redirect_computed_buffer_reads(
                reader,
                local_map,
                body_ops,
                pass_name="splice_while_loops",
                reason="preserve a WAR-hazardous carry's pre-iteration value",
            )
        else:
            _substitute_direct_input_refs([reader], {placeholder_name: snapshot_value})

    return body_ops


def _carry_real_input_is_private(
    graph: "GraphLowering",
    while_op: "ir.WhileLoop",
    real_input: Any,
    carry_index: int,
) -> bool:
    """Whether an accumulator may write its carry's initial STORAGE in place.

    Ownership is judged on the underlying storage, not the wrapper: the write
    side already names that storage (``_rewire_accumulator_output`` uses
    ``MutationLayoutSHOULDREMOVE(target).get_buffer()``), and a caller's
    permuted view of compiler scratch must stay zero-copy. ``_storage_buffer``
    is the side-effect-free twin of that unwrap (constructing a
    ``MutationLayoutSHOULDREMOVE`` here would call ``mark_buffer_mutated``).

    Guard is **positively** owned: the storage must be a compiler-created
    ``ComputedBuffer``, not a graph input or output, not in
    ``graph.never_reuse_buffers``, not alias another buffer, and have no other
    parent-graph reader. This loop may use the storage only through this
    carry's own slot -- another carried slot or an ``additional_inputs`` entry
    on the same storage makes it not private. Any reader whose
    ``get_read_writes`` cannot be read is treated as **unknown -> not private**.
    Anything not positively proven private returns False (caller copies).
    """
    from torch._inductor import ir

    storage = _storage_buffer(real_input)
    if not isinstance(storage, ir.ComputedBuffer):
        return False
    record = getattr(storage, "_loop_carry_record", None)
    if (
        isinstance(record, LoopCarryRecord)
        and record.update_name == storage.get_name()
        and not isinstance(storage.layout, ir.MutationLayoutSHOULDREMOVE)
    ):
        # An earlier loop's result (a chained carry), still in its pure form:
        # the update will write its carry's storage in place
        # (``loop_carries.apply_loop_carries``), so ownership is that
        # storage's, which the update itself reads.
        #
        # The update's own name is what the rest of the graph reads and what
        # a graph output holds (the result is repointed at the update until the
        # pass runs), so it must pass the same checks as the storage: judging
        # only the storage would let this loop overwrite a result that is
        # also returned or read elsewhere.
        update_name = storage.get_name()
        if update_name in graph.graph_inputs or update_name in set(
            graph.get_output_names()
        ):
            return False
        for out in getattr(graph, "graph_outputs", None) or []:
            if _storage_name(out) == update_name:
                return False
        for op in flat_view(graph.operations):
            if op is while_op:
                continue
            reads = _operation_reads_buffer(op, update_name)
            if reads is None or reads:
                return False
        storage = graph.get_buffer(record.storage_name)
        if not isinstance(storage, ir.ComputedBuffer):
            return False
    name = storage.get_name()

    if name in graph.graph_inputs:
        return False
    if name in set(graph.get_output_names()):
        return False
    if name in graph.never_reuse_buffers:
        return False

    try:
        if storage.get_inputs_that_alias_output() or storage.get_mutation_names():
            return False
    except NotImplementedError:
        return False  # alias status unknown -> copy

    # This loop may touch the storage only through this carry's own slot.
    for i, x in enumerate(getattr(while_op, "carried_inputs", None) or []):
        if i != carry_index and _storage_name(x) == name:
            return False
    for x in getattr(while_op, "additional_inputs", None) or []:
        if _storage_name(x) == name:
            return False

    # Graph outputs that alias this storage (directly or through a view) must
    # not be mutated in place.
    for out in getattr(graph, "graph_outputs", None) or []:
        if _storage_name(out) == name:
            return False

    for op in flat_view(graph.operations):
        if op is while_op:
            continue  # this loop's own slots were checked just above
        reads = _operation_reads_buffer(op, name)
        if reads is None or reads:  # unknown -> conservatively not private
            return False
    return True


def _storage_buffer(x: Any) -> Any:
    """Underlying Buffer under any view/box wrapper.

    Mirrors Inductor's own ``MutationLayoutSHOULDREMOVE.get_buffer`` unwrap:
    ``BaseView`` goes through ``unwrap_view()``, the boxes through ``.data``.
    Each step unwraps to a strictly lower wrapper, so the loop terminates at a
    ``Buffer`` with no fixed depth limit.
    """
    from torch._inductor import ir

    while True:
        if isinstance(x, ir.MutableBox):
            x = x.data
        elif isinstance(x, ir.BaseView):
            x = x.unwrap_view()
        elif isinstance(x, ir.TensorBox):
            x = x.data
        elif isinstance(x, ir.StorageBox):
            x = x.data
        else:
            break
    return x


def _storage_name(x: Any) -> "str | None":
    """Buffer name under any view/box wrapper, or None for a non-Buffer.

    ``ShapeAsConstantBuffer``/``NoneAsConstantBuffer`` subclass ``IRNode`` (not
    ``Buffer``) and inherit a ``get_name()`` that raises; a scalar
    ``additional_inputs`` entry must yield None here, not crash the loop scan.
    """
    from torch._inductor import ir

    buffer = _storage_buffer(x)
    return buffer.get_name() if isinstance(buffer, ir.Buffer) else None


def _operation_reads_buffer(op: Any, name: str) -> "bool | None":
    """Whether ``op`` reads buffer ``name``; None when it cannot be proven.

    Declared object inputs (``inputs``/``carried_inputs``) are checked first,
    so a SECOND WhileLoop sharing the same init is caught rather than skipped.
    When ``get_read_writes`` fails, a structural wrapper of some loop
    (``MultiOutput``/``WhileLoop``) is not a direct buffer reader, so it is
    provably-not-read; anything else unreadable is unknown (caller copies).
    """
    from torch._inductor import ir

    for attr in ("inputs", "carried_inputs"):
        val = getattr(op, attr, None)
        if not val:
            continue
        for x in val:
            if _storage_name(x) == name:
                return True

    try:
        for dep in op.get_read_writes().reads:
            if getattr(dep, "name", None) == name:
                return True
        return False
    except Exception:  # noqa: BLE001
        if isinstance(op, (ir.MultiOutput, ir.WhileLoop)):
            return False
        return None


def _materialize_carry_copy(
    graph: "GraphLowering",
    while_op: "ir.WhileLoop",
    real_input: Any,
    binding: CarryBinding,
) -> Any:
    """Insert one pre-loop copy of a caller-owned carry's initial value.

    ``_copy_source_and_view`` resolves a plain buffer (copied as-is) or a
    provable full-span view (its backing storage copied, the view re-applied
    over the copy). Placed in ``graph.operations`` immediately before the loop
    (once), so the accumulator's in-place write lands in a compiler-owned
    buffer and the caller's tensor is left untouched. Reads ``real_input``'s
    final pre-loop value; returns the copy, or the re-applied view over it.
    """
    from torch._inductor import ir

    storage, view_layout = _copy_source_and_view(real_input)
    copy_name = graph.qualify_name(f"while_loop_carry_copy_{binding.scratch_name}")
    copy_buf = _make_copying_buffer(graph, storage, copy_name)
    # Insertion point: the copy runs once, after the init's pre-loop producer
    # and before the loop -- unlike the in-body WAR snapshot that lands
    # immediately before the carry's producer op.
    insert_before(graph.operations, while_op, copy_buf)
    if view_layout is not None:
        return ir.ReinterpretView(data=ir.StorageBox(copy_buf), layout=view_layout)
    return copy_buf


def _validated_loop_origin(graph: "GraphLowering", while_op: "ir.WhileLoop") -> Any:
    """Return the exact FX ``while_loop`` HOP node for ``while_op``, or None.

    Called at the splice site, while the live ``ir.WhileLoop`` still exists
    (``splice_while_loop`` deletes it right after ``_rewire_accumulator_output``
    returns) and before its ``MultiOutput`` children are dropped.  The node is
    retained on :class:`~torch_spyre._inductor.loop_node.LoopCarryRecord` so the
    scratchpad allocator can anchor an output copy after the completed loop.

    Why ``origins[0]`` is the right node: Inductor's lowering enters
    ``IRNode.current_origins`` with ``OrderedSet([fx_node]) | gather_origins(args,
    kwargs)`` for the FX node being lowered, and every IR node created in that
    context copies those origins.  The while_loop HOP lowering creates the
    ``WhileLoop`` under exactly that context, so its first origin is the outer
    loop's FX node; body-subgraph nodes belong to a different FX graph and
    realized-input origins can only be appended after it.

    Fail-closed validation, in order: the first origin must exist and live in
    this lowering's own FX graph; its target must be one of the registered
    ``while_loop`` HOP overloads; and it must be the *only* graph-local origin
    carrying a while_loop target.  Any failure returns None and the allocator's
    post-loop materialization plan declines (today's HBM behavior).

    Intentional false negatives (documented, not bugs): a loop nested inside
    another construct, a loop inside an ``invoke_subgraph``, and a chained
    carry seeded from an earlier loop's result all fail the first-origin or
    uniqueness check and return None.  Never widen this to "any origin with a
    while_loop target": that is the route back to a foreign or earlier loop's
    node.
    """
    import torch

    origins = getattr(while_op, "origins", None)
    if not origins:
        return None
    try:
        first = next(iter(origins), None)
    except TypeError:
        # A non-iterable origins value (hand-built mocks) cannot prove the
        # identity; fail closed exactly like absent origins.
        return None
    fx_graph = getattr(graph, "graph", None)
    if first is None or fx_graph is None:
        return None
    if getattr(first, "graph", None) is not fx_graph:
        return None
    if getattr(first, "op", None) != "call_function":
        return None
    higher_order = getattr(torch.ops, "higher_order", None)
    targets = tuple(
        target
        for name in ("while_loop", "while_loop_stack_output")
        if (target := getattr(higher_order, name, None)) is not None
    )
    if not targets or getattr(first, "target", None) not in targets:
        return None
    graph_local = [
        node
        for node in origins
        if getattr(node, "graph", None) is fx_graph
        and getattr(node, "op", None) == "call_function"
        and getattr(node, "target", None) in targets
    ]
    if len(graph_local) != 1 or graph_local[0] is not first:
        return None
    return first


def _rewire_accumulator_output(
    graph: "GraphLowering",
    while_op: "ir.WhileLoop",
    binding: CarryBinding,
    body_ops: list["ir.Operation"],
    real_input: Any,
) -> list["ir.Operation"]:
    """Make an accumulator carry's body write land in the carry's own buffer.

    For a full-buffer accumulator this only DECLARES the carry: a
    ``LoopCarryRecord`` on the storage (``real_input``'s backing buffer, the
    carry's pre-loop initial value) and on the body op that produces
    ``binding.body_output`` (the update), with ``real_input`` itself recorded
    as ``storage_view`` when it is a view. The body stays pure, and any
    outside consumer of the loop's result for this carry position is
    repointed at the update. ``loop_carries.apply_loop_carries`` later makes
    the update an in-place write of the storage and sends its readers there.

    A partial scatter carry (``partial_update``) has no record: its write is
    made in place here, by swapping the update's layout for
    ``MutationLayoutSHOULDREMOVE(real_input)``, and outside consumers are
    repointed at the storage.

    The rest of this docstring explains why the write goes into the initial
    buffer. That reasoning holds for both cases: the scatter carry is in
    place from here on, and the declared carry is in place once
    ``apply_loop_carries`` has run.

    Why the initial buffer and not a fresh one: the accumulator's fill is
    already there. ``for_each_tile(..., init=torch.zeros(M, N))`` lowers to a
    real zeros-filling ``ComputedBuffer`` that runs before the loop, which is
    exactly the "fill" step an accumulator needs; reusing it avoids
    synthesizing a second fill (and a second buffer) that would then have to be
    kept consistent with it.

    The outside consumer is reached through the ``WhileLoop``'s
    ``MultiOutput`` child for this carry index -- the object
    ``graph.graph_outputs`` (or any downstream op) actually holds, since the
    ``WhileLoop`` itself has a ``MultiOutputLayout`` and is never read
    directly. ``splice_while_loop`` drops those children right after this
    runs, so anything still pointing at one would dangle: a
    ``graph_outputs`` entry naming a removed buffer produces a wrapper with
    an empty body and a ``NameError`` at runtime.

    Returns ``body_ops`` (possibly with the rewritten op substituted in
    place, preserving order).
    """
    from torch._inductor import ir

    from torch_spyre._inductor.pass_utils import (
        _repoint_direct_references,
        identity_load,
        redirect_computed_buffer_reads,
    )

    while_out = None
    while_out_name = None
    for child in flat_view(graph.operations):
        if not isinstance(child, ir.MultiOutput):
            continue
        if (getattr(child, "inputs", None) or [None])[0] is not while_op:
            continue
        # MultiOutput.indices is a list of (type, index) accessor steps; for
        # a WhileLoop's positional outputs it is a single tuple whose second
        # element is the carry index.
        indices: list[Any] = list(getattr(child, "indices", None) or ())
        if len(indices) == 1 and indices[0][1] == binding.carry_index:
            while_out = child
            while_out_name = child.get_name()
            break

    body_output_name = binding.body_output.get_name()
    producer = None
    for op in body_ops:
        if isinstance(op, ir.ComputedBuffer) and op.get_name() == body_output_name:
            producer = op
            break
    if producer is None:
        nested_output = next(
            (
                op
                for op in body_ops
                if isinstance(op, ir.MultiOutput)
                and op.get_name() == body_output_name
                and isinstance((getattr(op, "inputs", None) or [None])[0], ir.WhileLoop)
            ),
            None,
        )
        if nested_output is not None:
            # Preserve the outer update even when the inner carry uses a
            # private copy. Its read follows the nested output through the
            # inner splice; a shared-storage handoff is elided afterwards.
            copy_name = graph.qualify_name(
                f"while_loop_carry_forward_{binding.scratch_name}"
            )
            producer = _make_copying_buffer(graph, nested_output, copy_name)
            producer._nested_carry_forward = True
            body_ops = list(body_ops)
            body_ops.insert(body_ops.index(nested_output) + 1, producer)
        else:
            logger.debug(
                "_rewire_accumulator_output: no ComputedBuffer produces carry %d's "
                "body output %r; leaving the write untouched",
                binding.carry_index,
                body_output_name,
            )
            return body_ops

    partial_update = False
    updates = [
        op
        for op in body_ops
        if isinstance(op, ir.ComputedBuffer)
        and isinstance(op.layout, ir.MutationLayoutSHOULDREMOVE)
        and op.layout.get_buffer().get_name() == body_output_name
    ]
    if len(updates) == 1 and isinstance(updates[0].data, ir.Scatter):
        # A private carry needs no full clone before an index_copy scatter
        # when the clone preserves every address, size, stride and offset.
        # splice_while_loop snapshots later old-value readers first. Require
        # exclusive placeholder readership here too, so this local elision
        # never introduces an unprotected read-after-write.
        identity = identity_load(producer)
        body_graph = while_op.body_subgraph.graph
        placeholder_name = list(body_graph.graph_inputs)[binding.carry_index]
        placeholder_layout = body_graph.graph_inputs[placeholder_name].get_layout()
        clone_layout = producer.get_layout()
        update_layout = updates[0].layout.target.get_layout()
        if (
            identity is not None
            and identity[0] == placeholder_name
            and list(producer.data.ranges) == list(placeholder_layout.size)
            and clone_layout.size == placeholder_layout.size == update_layout.size
            and clone_layout.stride == placeholder_layout.stride == update_layout.stride
            and clone_layout.offset == placeholder_layout.offset == update_layout.offset
            and clone_layout.dtype == placeholder_layout.dtype == update_layout.dtype
            and identity[1] == placeholder_layout.make_indexer()(identity[2])
            and updates[0].layout.make_indexer()(identity[2]) == identity[1]
            and all(
                _operation_reads_buffer(op, placeholder_name) is False
                for op in body_ops
                if op is not producer
            )
        ):
            body_ops = [op for op in body_ops if op is not producer]
            producer = updates[0]
            partial_update = True

    target = real_input
    while isinstance(target, ir.MutableBox):
        target = target.data

    if not partial_update:
        # ``target`` may be a frozen ReinterpretView (for example, an SDPA
        # accumulator whose initial value is a view).  The carry contract
        # belongs to the mutable backing Buffer that the allocator sees in
        # graph.operations, not to that view; the view is recorded as what the
        # update writes through.
        storage = _storage_buffer(target)
        # A chained carry: ``target`` is an earlier loop's result, still in its
        # pure form (its own update, not yet in place). That update will be
        # written into its carry's storage, so this carry's storage is that
        # storage; naming the earlier update would also overwrite the record
        # that makes it an update.
        earlier = getattr(storage, "_loop_carry_record", None)
        if (
            isinstance(earlier, LoopCarryRecord)
            and earlier.update_name == storage.get_name()
            and not isinstance(storage.layout, ir.MutationLayoutSHOULDREMOVE)
        ):
            storage = graph.get_buffer(earlier.storage_name)
            target = storage
        record = LoopCarryRecord(
            storage_name=storage.get_name(),
            update_name=producer.get_name(),
            loop_origin=_validated_loop_origin(graph, while_op),
            storage_view=None if target is storage else target,
        )
        storage._loop_carry_record = record
        producer._loop_carry_record = record
        if while_out_name is not None:
            _repoint_refs_to_buffer(graph, while_out_name, producer)
            _repoint_direct_references(flat_view(graph.operations), while_out, producer)
        return body_ops

    mutation_layout = ir.MutationLayoutSHOULDREMOVE(target)
    producer.layout = mutation_layout
    storage_name = mutation_layout.get_buffer().get_name()

    # In-body readers must use carry storage: the former producer is now a
    # mutation operation without an independent allocation.
    body_ops = [
        redirect_computed_buffer_reads(
            op,
            {body_output_name: storage_name},
            body_ops,
            pass_name="splice_while_loops",
            reason="redirect in-body reads of an updated carry to its storage",
        )
        if isinstance(op, ir.ComputedBuffer)
        and (op is not producer or partial_update)
        and any(d.name == body_output_name for d in op.get_read_writes().reads)
        else op
        for op in body_ops
    ]
    _substitute_direct_input_refs(body_ops, {body_output_name: target})

    if while_out_name is not None:
        _repoint_refs_to_buffer(graph, while_out_name, target)
        # A copy-back into the loop result targets the MultiOutput by object; left
        # on the dropped node, DCE removes it and the collective feeding it.
        _repoint_direct_references(flat_view(graph.operations), while_out, target)
    return body_ops


def elide_forwarded_carry_copies(graph: GraphLowering) -> None:
    """Elide outer handoffs when the nested carry already writes its storage.

    Runs after every nested splice has resolved its output proxies. Copies
    into different storage remain outer-loop updates, once per outer trip.
    """
    from torch_spyre._inductor.pass_utils import (
        _repoint_direct_references,
        identity_load,
    )

    for op in list(flat_view(graph.operations)):
        if not getattr(op, "_nested_carry_forward", False):
            continue
        record = getattr(op, "_loop_carry_record", None)
        identity = identity_load(op)
        if not isinstance(record, LoopCarryRecord) or identity is None:
            continue
        source = graph.get_buffer(identity[0])
        source_record = getattr(source, "_loop_carry_record", None)
        if (
            not isinstance(source_record, LoopCarryRecord)
            or source_record.update_name != source.get_name()
            or source_record.storage_name != record.storage_name
        ):
            continue
        storage = graph.get_buffer(record.storage_name)
        target = record.storage_view if record.storage_view is not None else storage
        source_target = (
            source_record.storage_view
            if source_record.storage_view is not None
            else storage
        )
        layouts = (
            op.layout,
            source.layout,
            target.get_layout(),
            source_target.get_layout(),
        )
        if any(
            (layout.size, layout.stride, layout.offset, layout.dtype)
            != (op.layout.size, op.layout.stride, op.layout.offset, op.layout.dtype)
            for layout in layouts[1:]
        ):
            continue
        if identity[1] != source.layout.make_indexer()(identity[2]):
            continue
        _repoint_refs_to_buffer(graph, op.get_name(), source)
        _repoint_direct_references(flat_view(graph.operations), op, source)
        # The nested carry's update (``source``) takes over the forwarded copy's
        # ordering deps. Because ``source`` runs earlier than ``op``,
        # ``resolve_ordering_deps`` raises if a moved dep would make ``source``
        # depend on one of its own readers.
        remove_buffer_op(graph, op, taken_over_by=source)
        # Normally the inner declaration already owns this storage. Keep it
        # that way if a later forwarding declaration was the last writer.
        if getattr(storage, "_loop_carry_record", None) is record:
            storage._loop_carry_record = source_record


def _repoint_refs_to_buffer(
    graph: "GraphLowering",
    old_name: str,
    new_buf: Any,
    *,
    redirect_readers: bool = True,
) -> None:
    """Point graph outputs (and any op input) naming old_name at new_buf.

    Mirrors coarse_tile.py's ``_patch_graph_outputs``: a graph output is
    often a ``StorageBox``/``ReinterpretView`` wrapper rather than the buffer
    itself, and a ``ReinterpretView``'s own layout must be preserved (it
    describes a reshape of the result), so its ``.data`` is repointed in
    place rather than the whole node being replaced.

    A third read shape exists alongside graph outputs and ``.inputs``: an
    outside ``ComputedBuffer`` consumer (e.g. online-softmax's final
    ``acc / l``, computed from two carries' ``MultiOutput`` results) whose
    ``inner_fn`` issues ``ops.load(old_name, index)`` directly -- a closure
    over the name, not an object reference reachable via ``.inputs`` at all
    (same class of hazard as the in-body carry reads this bridge already
    redirects via ``redirect_computed_buffer_reads``/``NameSwapHandler``,
    per AGENTS.md's "wrap, never reconstruct" rule; see
    ``splice_while_loop``'s own ``name_map`` rewrite for the body-side
    counterpart of this same mechanism). Patch every such consumer still in
    ``graph.operations`` the same way, or its dependency on ``old_name``
    survives as a dangling ``graph.name_to_buffer`` lookup after
    ``splice_while_loop`` drops the ``MultiOutput``/``WhileLoop`` objects
    ``old_name`` and the while_loop itself named.

    ``redirect_readers=False`` skips that last step, for a caller that has
    already redirected every ``ComputedBuffer`` reader itself.
    """
    from torch._inductor import ir
    from torch_spyre._inductor.pass_utils import redirect_computed_buffer_reads

    new_tb = ir.TensorBox(ir.StorageBox(new_buf))

    outputs = getattr(graph, "graph_outputs", None) or []
    for i, out in enumerate(outputs):
        candidate = out
        last_view = None
        while isinstance(candidate, (ir.StorageBox, ir.ReinterpretView)):
            if isinstance(candidate, ir.ReinterpretView):
                last_view = candidate
            candidate = candidate.data
        if getattr(candidate, "get_name", lambda: None)() != old_name:
            continue
        if last_view is not None:
            object.__setattr__(last_view, "data", ir.StorageBox(new_buf))
        else:
            outputs[i] = new_tb

    new_name = new_buf.get_name()
    name_map = {old_name: new_name}
    # all_ops, not flat_view: apply_loop_carries calls this after splicing, and a
    # caller outside the pass runner hands over the plain nested list.
    for op in all_ops(graph.operations):
        inputs = getattr(op, "inputs", None)
        if inputs:
            for j, inp in enumerate(inputs):
                if getattr(inp, "get_name", lambda: None)() == old_name:
                    inputs[j] = new_tb
        # An in-place collective or wait (create_inplace / create_wait) also
        # names its operand on its MutationOutput buffers and alias_names,
        # which no .inputs rewrite reaches; left alone they name a buffer the
        # splice removes.
        mutated = False
        for mutation in getattr(op, "mutation_outputs", None) or ():
            if old_name in mutation.mutation_names:
                mutation.mutation_names = [
                    new_name if n == old_name else n for n in mutation.mutation_names
                ]
                mutated = True
        alias_names = getattr(op, "alias_names", None)
        if alias_names and old_name in alias_names:
            op.alias_names = [new_name if n == old_name else n for n in alias_names]
        if mutated:
            graph.mutated_buffers.add(new_name)
        if redirect_readers and isinstance(op, ir.ComputedBuffer):
            reads = {dep.name for dep in op.get_read_writes().reads}
            if old_name in reads:
                # Replaces op in graph.operations with the redirected buffer.
                redirect_computed_buffer_reads(
                    op,
                    name_map,
                    flat_view(graph.operations),
                    pass_name="splice_while_loops",
                    reason="redirect an outside consumer's carry read to "
                    "the carry's real accumulator buffer",
                )


def splice_while_loop(
    graph: "GraphLowering",
    while_op: "ir.WhileLoop",
    carries: list[CarryBinding],
    trip_count: Any = None,
) -> list["ir.Operation"]:
    """Replace while_op in graph.operations with its body subgraph's ops.

    A carry the caller marked ``stacking=True`` (see ``CarryBinding``) is
    handled entirely differently from the accumulator path described below:
    its destination buffer's layout is folded from ``[trip_count, *tile]``
    to the flat result shape via ``fold_stacked_carry_layout`` (which needs
    ``trip_count``; passing None disables the fold), and NO ``scratch_name``
    redirect is applied to it. There is no intermediate per-iteration state
    to thread for a stacking carry -- each iteration writes a different
    slice of the final buffer and nothing reads a previous iteration's
    slice back -- so the write stays pointed at the real buffer and becomes
    an ordinary tile-advancing write, driven by the DimHints the caller
    stamps. That also leaves the outside consumer of the loop's result
    (a ``ReinterpretView`` of the same buffer, already describing the folded
    shape) correct with no patching.

    Carry rewiring (fill/rewrite/drain) for an ACCUMULATOR carry: the body
    op that writes this carry's per-iteration value is DECLARED, via
    ``_rewire_accumulator_output``, as the update of a carry whose storage is
    the carry's own real initial buffer. ``apply_loop_carries`` (before layout
    propagation) then makes it write that buffer instead of the body
    subgraph's placeholder --

      fill    the initial buffer's own pre-loop producer (e.g. a zeros fill
              for split_k_fn's ``torch.zeros(M, N)`` init)
      rewrite this single spliced copy of the op reads the buffer and
              writes it back in place, standing in for every trip
      drain   the buffer itself IS the final value after the last trip, so
              outside consumers read it directly once the pass has run

    (see ``_rewire_accumulator_output``'s own comment for the full
    rationale, including why this replaced an earlier ``scratch_name``
    redirect that no buffer was ever materialized under).

    So the read side is handled per carry shape, distinguishing two cases by
    identity:

    - Pass-through carry: body_output IS the placeholder object itself
      (the body never rewrites this carry -- e.g. a per-tile xs leaf
      threaded through unmodified). Its read is aliased straight to the
      real while_op.carried_inputs[i] object, already live in the outer
      graph -- correct and available today, no scratch buffer needed.
    - Mutated carry: body_output is a different, real op-produced buffer
      (the body computes a new value each iteration -- e.g. an
      accumulator). Splicing the body in once (as this bridge does; the
      loop structure itself is discarded, with iteration folded into
      DimHints/levels by the caller) means this single copy of the body
      reads the carry's pre-loop initial value, exactly as the first real
      iteration would -- so its read is aliased to
      while_op.carried_inputs[i] too, same as the pass-through case. Only
      the *write* side (body_output) is redirected -- not to scratch_name,
      but to the carry's own real initial buffer, via
      _rewire_accumulator_output, per the fill/rewrite/drain mechanism
      described above.

    Two distinct read shapes exist in the body and both need rewiring:
    ComputedBuffer.inner_fn issues ops.load(name, index) calls (name-based
    -- handled by redirect_computed_buffer_reads/NameSwapHandler, per
    AGENTS.md's "wrap, never reconstruct" rule); DynamicScalar/
    ExternKernelOut hold direct Python object references to the
    placeholder buffer in `.inputs` (object-based -- handled by
    _substitute_direct_input_refs, since no name_map rename can reach a
    held object reference). A mutated-carry placeholder is read exclusively
    via inner_fn/ops.load; direct .inputs references only ever target
    pass-through carries, and a single carry can be read by both shapes at
    once (e.g. a counter carry read both by an inner_fn load and by a
    DynamicScalar's direct input) -- so both maps are populated for every
    carry regardless of shape, rather than assuming shape predicts read
    kind.

    Operand order: the body's placeholders are ``[*carried, *additional]``,
    the order _trace_while_loop traced the body in, and the counter is
    ``carried[0]``. ``while_op.inputs`` is that list with SymInt operands
    removed, so when it is shorter than the placeholders the operands are
    rebuilt from ``carried_inputs`` and ``additional_inputs``. A SymInt operand
    gets no read redirection, since it has no buffer. It is accepted only when
    the body's placeholder is the operand's own symbol, and refused otherwise.

    Returns the spliced body ops (graph.operations, still in topological
    order) so the caller can build a coarse-tile (ops, levels) group from
    them.
    """
    from torch_spyre._inductor.pass_utils import redirect_computed_buffer_reads

    body_ops = list(while_op.body_subgraph.graph.operations)
    body_graph_input_names = list(while_op.body_subgraph.graph.graph_inputs.keys())

    name_map: dict[str, str] = {}
    ref_map: dict[str, Any] = {}

    for binding in carries:
        placeholder_name = body_graph_input_names[binding.carry_index]
        real_input = while_op.carried_inputs[binding.carry_index]
        real_name = real_input.get_name()
        # Read side target; overridden below to a private copy when the
        # accumulator may not reuse the initial buffer in place.
        read_target = real_input

        if binding.stacking:
            # Stacking carry: fold its destination to the flat result shape
            # and leave the write pointed at it (no scratch redirect) -- see
            # this function's docstring. The read side still resolves to the
            # real buffer below, exactly as for a pass-through carry, since
            # the spliced body reads the same object it writes.
            #
            # A caller can mark a carry stacking (carry_bindings_for's
            # stacking_indices) independently of what trip_count it passes
            # here -- the two APIs don't couple them. Without trip_count the
            # fold can't even be attempted, so the destination is left in its
            # unfolded [trip, *tile] shape with no fold and no diagnostic:
            # any outside consumer expecting the flat shape silently reads
            # a wrong-shaped buffer. Raise instead of letting that happen.
            if trip_count is None:
                raise Unsupported(
                    f"stacking carry {binding.carry_index} ({real_name}) "
                    f"requires a trip_count to fold its layout; got None"
                )
            if not fold_stacked_carry_layout(real_input, trip_count):
                logger.debug(
                    "splice_while_loop: carry %d (%s) marked stacking but its "
                    "layout is not a foldable [trip, *tile] shape; leaving it "
                    "as-is",
                    binding.carry_index,
                    real_name,
                )
            name_map[placeholder_name] = real_name
            ref_map[placeholder_name] = real_input
            continue

        body_output_name = getattr(binding.body_output, "get_name", lambda: None)()
        is_passthrough = body_output_name == placeholder_name or (
            _body_fx_carry_is_passthrough(while_op, binding.carry_index)
        )
        if body_output_name is not None and not is_passthrough:
            # Real per-iteration rewrite of an ACCUMULATOR carry. Declare it
            # (_rewire_accumulator_output); apply_loop_carries then redirects
            # its write in place into the carry's own initial buffer, so the
            # single spliced body copy becomes the WSR accumulator shape the
            # rest of the pipeline already handles:
            #
            #   fill    the initial buffer's own pre-loop producer (a zeros
            #           fill for split_k_fn's `torch.zeros(M, N)` init)
            #   rewrite this op reads the buffer and writes it back in place,
            #           so trip i+1 sees trip i's value
            #   drain   the buffer itself IS the final value after the last
            #           trip, so outside consumers read it directly (see
            #           _rewire_accumulator_output's graph-output patching)
            #
            # scratch_name is retained on CarryBinding as the identity a
            # future multi-buffer carry scheme can build on, but is not
            # what the rewrite below targets -- the write goes straight
            # into the carry's own initial buffer instead.
            #
            # The in-place write below aliases this carry's new value onto
            # its own initial buffer -- correct for PyTorch's while_loop
            # semantics only as long as every OTHER read of this carry's
            # placeholder (its OLD, pre-iteration value) has already
            # happened, or is redirected to a snapshot taken before the
            # write. Detect the WAR hazard precisely (an extra reader of
            # placeholder_name, not of body_output_name -- see
            # _extra_readers_of_placeholder's docstring) and only pay for a
            # snapshot buffer when one is actually needed; the common case
            # (e.g. split_k_fn's `acc + x @ y`, which reads the carry
            # exactly once, in the producer itself) keeps today's single-
            # buffer in-place path with no extra copy.
            # In-place reuse of the initial buffer is legal only when that
            # buffer is private to this subgraph. Otherwise materialise ONE
            # pre-loop copy and write into it, leaving the caller's tensor
            # (a graph input) or any other surviving reader untouched. The
            # copy is built like _snapshot_carry_placeholder's copying
            # ComputedBuffer, but inserted before the loop, not per trip.
            if not _carry_real_input_is_private(
                graph, while_op, real_input, binding.carry_index
            ):
                read_target = _materialize_carry_copy(
                    graph, while_op, real_input, binding
                )
            extra_readers = _extra_readers_of_placeholder(
                placeholder_name, body_output_name, body_ops
            )
            if extra_readers:
                body_ops = _snapshot_carry_placeholder(
                    graph,
                    placeholder_name,
                    body_output_name,
                    read_target,
                    extra_readers,
                    body_ops,
                )
            body_ops = _rewire_accumulator_output(
                graph,
                while_op,
                binding,
                body_ops,
                read_target,
            )

        # Read side resolves to the real initial value, or to the private
        # pre-loop copy materialised above when in-place reuse of the initial
        # buffer is not provably safe (caller input / graph output /
        # never-reuse / aliased survivor). See _carry_real_input_is_private.
        name_map[placeholder_name] = read_target.get_name()
        ref_map[placeholder_name] = read_target

    # ``.inputs`` stays the default: it is what the rest of this pass patches.
    # It is not always positionally aligned with the body's placeholders, though,
    # because ``ExternKernel.__init__`` repacks ``[*carried, *additional]``
    # through ``_split_by_sym_type`` into a tensor-only ``.inputs``, so a SymInt
    # operand -- how a varying dimension arrives -- drops out of it while the
    # body graph still lists its placeholder.
    #
    # Fall back only when the lengths say an operand went missing:
    # ``.carried_inputs``/``.additional_inputs`` hold different objects, so
    # swapping unconditionally changes which buffer a concrete operand resolves
    # to. _trace_while_loop traced the body as fn(*carried, *additional), so that
    # concatenation is the placeholder order.
    operands = while_op.inputs
    if len(operands) < len(body_graph_input_names):
        operands = [
            *(while_op.carried_inputs or ()),
            *(while_op.additional_inputs or ()),
        ]
        if len(operands) < len(body_graph_input_names):
            raise AssertionError(
                f"while_loop body has {len(body_graph_input_names)} placeholders "
                f"but only {len(operands)} operands "
                f"(inputs={len(while_op.inputs)}, "
                f"carried={len(while_op.carried_inputs or ())}, "
                f"additional={len(while_op.additional_inputs or ())}). The body "
                f"graph and the operand list disagree, which this pass cannot "
                f"reconcile."
            )

    for i in range(len(carries), len(body_graph_input_names)):
        placeholder_name = body_graph_input_names[i]
        real_input = operands[i]

        # A SymInt operand is a shape expression, not a buffer, so there is
        # nothing for the read redirection to point at.
        #
        # Keyed on get_name() raising, because that is exactly the condition:
        # ShapeAsConstantBuffer subclasses IRNode rather than Buffer and inherits
        # a raising get_name(). Not hasattr, which is True for an attribute that
        # raises only when called, and not _storage_name, which insists on
        # reaching an ir.Buffer and so skips operands this pass needs.
        #
        # Skipping it is only safe because the body names the same symbol the
        # parent binds: its placeholder resolves to the operand's own
        # expression, so the spliced reads stay bound. If they differ, the body
        # reads a symbol nothing in the parent defines, which surfaces much
        # later as a KeyError or a silently wrong size. Refuse it here instead.
        try:
            real_name = real_input.get_name()
        except NotImplementedError:
            body_expr = while_op.body_subgraph.graph.graph_inputs.get(placeholder_name)
            operand_expr = getattr(real_input, "expr", None)
            if operand_expr is None or body_expr != operand_expr:
                raise Unsupported(
                    f"while_loop body placeholder {placeholder_name} is the SymInt "
                    f"{body_expr}, but the operand at its position is "
                    f"{operand_expr if operand_expr is not None else real_input!r}. "
                    "The spliced body would read a symbol the enclosing graph "
                    "does not bind."
                ) from None
            continue

        name_map[placeholder_name] = real_name
        ref_map[placeholder_name] = real_input

    if name_map:
        body_ops = [
            redirect_computed_buffer_reads(
                op,
                name_map,
                body_ops,
                pass_name="splice_while_loops",
                reason="redirect while_loop carry/tile reads to persistent scratch",
            )
            if hasattr(op, "data")
            else op
            for op in body_ops
        ]

    if ref_map:
        _substitute_direct_input_refs(body_ops, ref_map)

    _transplant_buffer_registrations(graph, while_op.body_subgraph.graph, body_ops)

    replace_with_ops(graph.operations, while_op, body_ops)

    # Remove this while_op's MultiOutput children -- they read while_op's own
    # (now-removed) buffer positionally. Any real outside consumer of a
    # mutated ACCUMULATOR carry was already patched, above in
    # _rewire_accumulator_output, to read the carry's real initial buffer
    # directly (via while_out_name/_repoint_refs_to_buffer), so it no longer
    # depends on this MultiOutput child by the time it is dropped here. A
    # stacking carry's outside consumer never depended on one in the first
    # place -- its ReinterpretView is already correct with no patching
    # needed (see this docstring's opening paragraph).
    #
    # Each such child is an ir.MultiOutput ExternKernel whose own
    # `.inputs[0] is while_op` -- that object identity is the real linkage;
    # no `_while_loop_parent` attribute exists anywhere on the real IR.
    # MutationOutput is a Buffer, not an Operation, and so can never appear
    # in graph.operations at all -- only MultiOutput needs handling here.
    # while_op itself is already out of the list, so it is never asked about.
    remove_ops(
        graph.operations,
        lambda op: while_op in (getattr(op, "inputs", None) or ()),
    )

    # The while_op's MutationOutputs declare its body's writes to inputs, e.g.
    # for_each_tile(out=...)'s destination. The spliced body op that does the
    # write now declares it itself, through its MutationLayoutSHOULDREMOVE
    # target, so drop the buffers that name the removed while_op as producer.
    dropped = {id(m) for m in getattr(while_op, "mutation_outputs", None) or ()}
    if dropped:
        graph.buffers[:] = [b for b in graph.buffers if id(b) not in dropped]
        for name in [n for n, b in graph.name_to_buffer.items() if id(b) in dropped]:
            del graph.name_to_buffer[name]

    return body_ops
