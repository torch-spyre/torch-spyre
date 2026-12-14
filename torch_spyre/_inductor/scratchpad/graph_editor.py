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

from collections.abc import Sequence
from typing import Any

import sympy
from torch.fx import Node
from torch.fx.graph import Graph
from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ops_handler import WrapperHandler
from torch_spyre._inductor.pass_utils import (
    PerCoreView,
    commit_iteration_space_ownership,
    commit_tensor_work_division,
    copy_op_metadata,
    device_coordinates,
    iteration_space_from_op,
    invalidate_op_read_writes,
    op_read_writes,
    register_operation_after_graph_edit,
    work_division_transport_indexes,
)
from torch._inductor.virtualized import V
from torch._inductor.ir import (
    ComputedBuffer,
    IRNode,
    TensorBox,
    StorageBox,
    ReinterpretView,
    Buffer,
    Operation,
    Pointwise,
    Reduction,
    Scan,
)
from torch._inductor.lowering import clone as clone_lowering, lowerings

from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.ir import AllReduceKernel, FixedTiledLayout, WaitKernel
from torch_spyre._inductor.loop_node import (
    all_ops,
    flat_view,
    move_after,
    move_before,
    top_level_entry,
)
from torch_spyre._inductor.op_spec import TensorWorkDivision
from torch_spyre._inductor.pass_utils import origin_in_graph, inner_fn_fields
from torch_spyre._inductor.work_division import divide_deferred_ops

# Stands in for the name an LX input clone gets when it is registered, so that
# its loop can be examined before the graph is edited.
_PREVIEW_CLONE_NAME = "lx_input_clone_preview"


def _first_user(graph: GraphLowering, users: Sequence[Operation]) -> Operation | None:
    """The first of ``users`` in the lowered order, whatever order they come in.

    This is program order, used as a decision order and not as execution
    (AGENTS.md, "Loop questions")."""
    operations = flat_view(graph.operations)
    return min(users, key=operations.index) if users else None


def _unregistered_clone(
    buffer: ComputedBuffer | TensorBox, metadata_source: Operation | IRNode | None
) -> ComputedBuffer:
    """A clone of ``buffer`` that the graph does not know about yet."""
    assert isinstance(metadata_source, ComputedBuffer)
    layout = buffer.layout
    assert isinstance(layout, FixedTiledLayout)
    clone = ComputedBuffer(
        name=None,
        layout=layout.unallocated_copy(),
        data=clone_lowering(buffer).data.data,  # type: ignore[union-attr]
    )
    copy_op_metadata(metadata_source, clone)
    return clone


def input_clone_ownership(
    clone: ComputedBuffer, lx_view: PerCoreView
) -> TensorWorkDivision:
    """The work division under which ``clone`` writes its LX copy as ``lx_view``.

    ``lx_view`` is accepted from the input's readers, each through its own loop.
    The clone loops over the input's own shape, so the same physical slices have
    to be owned through that loop too, and by a split the scheduler can carry.
    Raises ``ValueError`` or ``Unsupported`` when they are not.

    Clone loops mirror their source/consumer symbols before Scheduler. Input
    ownership therefore comes directly from the accepted physical view; never
    rebuild its core order from index coefficients.
    """
    from torch_spyre._inductor.scratchpad.lx_relayout import work_division_from_view
    from torch_spyre._inductor.work_division import padded_iteration_space

    rw = op_read_writes(clone)
    writes = [dep for dep in rw.writes if isinstance(dep, MemoryDep)]
    if len(writes) != 1:
        raise ValueError(
            f"LX input clone must have exactly one indexed tensor write, got {len(writes)}"
        )
    layout = clone.layout
    assert isinstance(layout, FixedTiledLayout)
    ownership = work_division_from_view(
        lx_view,
        layout.device_layout.device_size,
        device_coordinates(layout.device_layout, writes[0], None),
        padded_iteration_space(clone),
    )
    if ownership is None:
        raise ValueError("LX clone is missing its accepted physical ownership")
    work_division_transport_indexes(
        clone,
        rw,
        iteration_space_from_op(clone),
        ownership.work_slices,
        message_prefix="LX input clone:",
    )
    return ownership


def preview_input_clone(
    graph: GraphLowering, buffer: ComputedBuffer | TensorBox, users: Sequence[Operation]
) -> ComputedBuffer:
    """The clone ``push_allocation_with_clone`` would insert for graph input
    ``buffer`` read by ``users``, built without editing the graph."""
    clone = _unregistered_clone(buffer, _first_user(graph, users))
    clone.name = _PREVIEW_CLONE_NAME
    return clone


def input_clone_view_failure(clone: ComputedBuffer, lx_view: PerCoreView) -> str | None:
    """Why ``clone`` cannot write its LX copy as ``lx_view``, or ``None``.

    Asked while LX placement is still a choice, so that an input whose clone
    cannot own the view its readers accept stays in HBM.
    """
    try:
        input_clone_ownership(clone, lx_view)
    except (ValueError, Unsupported) as exc:
        return str(exc)
    return None


# In-place collectives whose codegen reads exactly one tensor operand,
# ``inputs[0]``, and only through ``codegen_reference``/``get_layout``.  The
# result lives in that operand (``create_inplace`` returns it), so the rewrite
# repoints the operand, the collective's ``MutationOutput``, its waits and every
# later reader together.  all_gather and broadcast are out of place and have no
# test reading a loop carry yet.
_REWRITABLE_COLLECTIVES = (AllReduceKernel,)


def _layout_mismatches(old_layout: Any, new_layout: Any) -> list[str]:
    """``field: operand=... replacement=...`` for each addressing field that
    differs between an operand's layout and its replacement's."""
    fields = {
        "dtype": lambda layout: layout.dtype,
        "size": lambda layout: list(layout.size),
        "stride": lambda layout: list(layout.stride),
        "offset": lambda layout: layout.offset,
        "device_layout": lambda layout: getattr(layout, "device_layout", None),
    }
    return [
        f"{field} operand={get(old_layout)} replacement={get(new_layout)}"
        for field, get in fields.items()
        if get(old_layout) != get(new_layout)
    ]


def unwrapped_buffer_name(node: Any) -> str | None:
    """The name of the buffer under ``node``'s wrappers, or None if unwrappable."""
    while not isinstance(node, Buffer):
        node = getattr(node, "data", None)
        if node is None:
            return None
    return node.get_name()


class GraphEditor:
    def __init__(self, lowering: GraphLowering):
        self.lowering = lowering
        self.fx_graph: Graph = lowering.graph  # type: ignore

        for aten_op, func in lowerings.items():
            if func == clone_lowering:
                self.clone_aten_op = aten_op
                break
        else:
            raise KeyError("could not find the clone lowering op")

    def _graph_output_name(self, buffer: TensorBox | StorageBox | Buffer) -> str:
        # graph_outputs can hold TensorBox, StorageBox, or Buffer depending on how
        # Inductor constructed the graph.
        while not isinstance(buffer, Buffer):
            buffer = buffer.data
        return buffer.name

    def _replace_matching_buffer(
        self,
        buffer: TensorBox | StorageBox | ReinterpretView | Buffer,
        old_name: str,
        i: int,
        new: ComputedBuffer | TensorBox,
    ) -> bool:
        """If `buffer`'s name matches `old_name`, then replace it with `new` and return True;
        otherwise, do nothing and return False.

        If `buffer` is a `TensorBox` (containing a `StorageBox`) or
        `StorageBox`, wrap `new` up in the same way. Preserve a
        `ReinterpretView` and replace only its underlying storage so that its
        shape, strides, and offset remain intact. If `new` is a `TensorBox`
        itself, it is assumed to be wrapped up in an appropriate way."""
        fs = []
        last_reinterpret_view = None
        while not isinstance(buffer, Buffer):
            if isinstance(buffer, TensorBox):
                fs.append(TensorBox)
            elif isinstance(buffer, ReinterpretView):
                # Keep a graph output's view metadata (shape, strides, and
                # offset) and replace only the storage it references.  A
                # trailing view commonly wraps SDPA outputs lowered from
                # non-contiguous inputs.
                last_reinterpret_view = buffer
            else:
                assert isinstance(buffer, StorageBox), (
                    f"unexpected buffer type {type(buffer)} while replacing '{old_name}' ({buffer})"
                )
                fs.append(StorageBox)
            buffer = buffer.data

        if buffer.name == old_name:
            if last_reinterpret_view is not None and not isinstance(new, TensorBox):
                object.__setattr__(last_reinterpret_view, "data", StorageBox(new))
            elif not isinstance(new, TensorBox):
                for f in fs[::-1]:
                    new = f(new)
                self.lowering.graph_outputs[i] = new
            else:
                self.lowering.graph_outputs[i] = new
            return True
        else:
            return False

    def commit_division(self, op: Operation, splits: dict[sympy.Symbol, int]) -> None:
        """Give ``op`` the work division ``splits``, in the default core order."""
        commit_iteration_space_ownership(op, splits)

    def divide_deferred_ops(self) -> None:
        """Divide the ops whose work division was left to the solve and no decision
        reached."""
        divide_deferred_ops(self.lowering)

    def set_allocation(
        self,
        buffer: TensorBox | ComputedBuffer,
        address: int,
        lx_view: PerCoreView | None,
    ) -> None:
        """Place the buffer in LX at ``address``, sliced across cores as
        ``lx_view``."""
        if lx_view is None:
            raise RuntimeError(
                f"LX placement for {buffer.get_name()} has no accepted physical "
                "ownership"
            )
        layout = buffer.get_layout()
        layout.allocation["lx"] = address
        layout.lx_view = lx_view

    def change_graph_output(
        self, old: ComputedBuffer | TensorBox, new: ComputedBuffer | TensorBox
    ) -> None:
        old_name = self._graph_output_name(old)
        for i, buffer in enumerate(self.lowering.graph_outputs):
            if self._replace_matching_buffer(buffer, old_name, i, new):
                return

        raise KeyError(f"could not find buffer {old_name} to replace as output")

    def push_allocation_with_clone(
        self,
        buffer: ComputedBuffer | TensorBox,
        buffer_users: list[Operation],
        *,
        input: bool,
        private: bool = False,
        lx_view: PerCoreView | None = None,
        after_fx: Node | None = None,
        lower_anchor: Operation | None = None,
        lower_before: Operation | None = None,
    ) -> ComputedBuffer:
        """Insert a clone; private clones rewire only ``buffer_users``.

        ``after_fx`` and ``lower_anchor`` relocate the clone to run after
        ``lower_anchor`` in the lowered operation order (and after ``after_fx``
        in the FX graph) instead of after the producer.  They exist for the
        post-loop drain of a resident loop carry, whose value only becomes
        final after the whole counted loop: the anchor may be any op of the
        loop, and the clone goes after the top-level entry that holds it (the
        whole loop), not after the pre-loop initializer.  Both default
        to ``None``, which keeps every existing caller byte-identical.

        ``lower_before`` is the mirror image for an input clone: it places the
        lowered clone immediately before ``lower_before`` (the entry of the
        counted loop its consumers run in) instead of before its first
        consumer, so a loop-invariant copy runs once rather than every trip.
        The FX node already sits right after the input placeholder, so only the
        lowered order moves.
        """
        assert lower_anchor is None or lower_before is None, (
            "a clone has one position: lower_anchor and lower_before exclude each other"
        )
        if input and lx_view is None:
            raise ValueError("an LX input clone requires its accepted physical view")
        if isinstance(buffer, TensorBox):
            buf_name = buffer.data.data.name  # type: ignore
        else:
            assert isinstance(buffer, ComputedBuffer), (
                f"unexpected buffer type {type(buffer)} ({buffer})"
            )
            buf_name = buffer.name
        assert isinstance(buf_name, str)
        # A buffer lowered inside an invoke_subgraph HOP inherits origins that
        # span BOTH the parent graph (the invoke_subgraph call / get_attr nodes)
        # and the subgraph's own compute node. inserting_after requires an anchor
        # in the current lowering graph, so select the graph-local origin rather
        # than list(origins)[0] (which may be a foreign parent-graph node and
        # asserts). See pass_utils.origin_in_graph for the same pattern.
        buf_fx = origin_in_graph(buffer.origins, self.fx_graph)
        assert buf_fx is not None, (
            f"no origin of {buf_name} lives in the current lowering graph; "
            f"origins={[getattr(n, 'name', n) for n in buffer.origins]}"
        )
        old_users = list(buf_fx.users.keys())
        if private:
            anchors = []
            for consumer in buffer_users:
                anchor = getattr(consumer, "origin_node", None) or origin_in_graph(
                    consumer.origins, self.fx_graph
                )
                assert anchor is not None, (
                    f"no origin of consumer {consumer.get_name()} lives in the "
                    "current lowering graph, so a private clone cannot be "
                    "rewired safely; origins="
                    f"{[getattr(n, 'name', n) for n in consumer.origins]}"
                )
                anchors.append(anchor)
            old_users = list(dict.fromkeys(anchors))
        if after_fx is not None:
            # Post-loop drain: place the FX clone after the whole-loop anchor
            # (the retained while_loop HOP node) while still reading only
            # ``buf_fx``, so the loop's carried input is untouched and no cycle
            # is possible.  The anchor must live in this lowering's graph; the
            # allocator's plan already re-checked that before committing.
            assert after_fx.graph is self.fx_graph, (
                f"FX drain anchor {after_fx} is not in the current lowering graph"
            )
        self.fx_graph.inserting_after(after_fx if after_fx is not None else buf_fx)
        new_fx_node = self.fx_graph.create_node(
            "call_function", self.clone_aten_op, (buf_fx,)
        )
        for user in old_users:
            user.replace_input_with(buf_fx, new_fx_node)
        self.lowering.orig_gm.recompile()

        # "First consumer" means first in the lowered order, not first in
        # ``buffer_users``: callers may pass consumers in any order (relayout
        # groups are name-sorted, so buf121 precedes buf59). A clone placed after
        # a consumer that reads it breaks the topological order the Scheduler
        # relies on.
        first_user = _first_user(self.lowering, buffer_users)
        # Input buffers have no loop metadata, so input clones inherit it from
        # their consumer. Output clones inherit it from their producer.
        metadata_source = first_user if input else buffer
        new_com_buf = _unregistered_clone(buffer, metadata_source)
        new_com_buf.data.origins.add(new_fx_node)
        new_com_buf.origins.add(new_fx_node)
        new_com_buf.origin_node = new_fx_node
        new_com_buf.name = self.lowering.register_buffer(new_com_buf)
        register_operation_after_graph_edit(self.lowering, new_com_buf)
        new_buf_name = new_com_buf.get_name()

        # Clone loops mirror their source/consumer symbols before Scheduler.
        # Input ownership therefore comes directly from the accepted physical
        # view; never rebuild its core order from index coefficients.
        metadata_owner = getattr(metadata_source, "iteration_space_ownership", None)
        if input:
            assert lx_view is not None
            commit_tensor_work_division(
                new_com_buf, input_clone_ownership(new_com_buf, lx_view)
            )
        else:
            clone_splits = {
                sym: metadata_owner.work_slices.get(sym, 1) if metadata_owner else 1
                for sym in iteration_space_from_op(new_com_buf)
            }
            # unallocated_copy preserves device layout and index coefficients,
            # so the producer's accepted splits stay representable on this clone.
            commit_iteration_space_ownership(new_com_buf, clone_splits)

        if input:
            source_users = []
            clone_users = []
            private_user_names = {user.get_name() for user in buffer_users}
            for node in self.lowering.name_to_users[buf_name]:
                while not isinstance(node, Buffer):
                    assert hasattr(node, "data"), (
                        f"unexpected node type {type(node)} ({node})"
                    )
                    node = node.data
                keep_source = node.name in [buf_name, new_buf_name] or (
                    private and node.name not in private_user_names
                )
                if keep_source:
                    source_users.append(node)
                else:
                    clone_users.append(node)
            self.lowering.name_to_users[buf_name] = source_users
            self.lowering.name_to_users[new_buf_name] = clone_users

            for consumer in buffer_users:
                if GraphEditor.is_rewritable_consumer(consumer):
                    self._replace_loop_input(consumer, buf_name, new_buf_name)
                else:
                    raise NotImplementedError(
                        f"unexpected buffer user type {type(consumer)} ({consumer})"
                    )

        self._place_clone(
            new_com_buf,
            buf_name,
            input=input,
            lower_anchor=lower_anchor,
            lower_before=lower_before,
            first_user=first_user,
        )
        return new_com_buf

    def _place_clone(
        self,
        new_com_buf: ComputedBuffer,
        buf_name: str,
        *,
        input: bool,
        lower_anchor: Operation | None,
        lower_before: Operation | None,
        first_user: Operation | None,
    ) -> None:
        """Put the freshly lowered clone (appended at the top level) in its place.

        * a drain (``lower_anchor``) runs once, after the whole loop that holds its
          anchor, so it goes right after the outermost loop entry of the anchor
          (the anchor itself when it is not in a loop);
        * a hoisted input clone (``lower_before``) runs once, before the loop its
          consumers run in. The allocator passes the loop's first op
          (``scratchpad.utils.loop_entry``), so the clone goes right before that
          outermost entry, outside the loop. When ``lower_before`` is not the
          entry's first op, the clone goes right before it, in the body; no caller
          does that today, and the branch is kept as a defensive fallback;
        * an output clone with no drain plan copies the buffer's final value and
          takes the writer's loop membership (``copy_op_metadata``), so it goes
          right after its last writer, in that writer's list (a member stays a
          member);
        * any other clone goes right before its first consumer, in that
          consumer's list: it runs every trip when the consumer is in a loop body.

        The anchors are Operation objects, not saved indexes: earlier clones in the
        same push only insert before or after existing entries, so the identity
        survives and a stale index cannot.
        """
        operations = flat_view(self.lowering.operations)
        if lower_anchor is None and not input:
            # An output clone copies the buffer's final value, so it runs right
            # after the last op that writes it: the producer, or a later
            # in-place mutation. ``buffer_users`` comes from get_buffer_users,
            # which lists writers as well as readers, so "before the first
            # user" would put the clone ahead of the producer it copies.
            move_after(operations, self._last_writer(buf_name), new_com_buf)
        elif lower_anchor is not None:
            move_after(
                operations, top_level_entry(operations, lower_anchor), new_com_buf
            )
        elif lower_before is not None:
            entry = top_level_entry(operations, lower_before)
            # Hoist out of the loop only from its first op; see the docstring.
            first_op = next(all_ops([entry]))
            move_before(
                operations,
                entry if first_op is lower_before else lower_before,
                new_com_buf,
            )
        else:
            assert first_user is not None, "a clone with no consumers needs an anchor"
            move_before(operations, first_user, new_com_buf)

    def _last_writer(self, buf_name: str) -> Operation:
        """The last op in the lowered order that writes ``buf_name``: its
        producer, or a later op that mutates it in place.

        The base ``Operation`` (and ``LoopNode``) has no
        ``get_mutation_names``; every leaf IR op does, and this pass sees leaf
        ops through ``OpsView``. The fallback keeps a node without it from
        failing here: it is then a writer only under its own name.
        """
        last = None
        for op in all_ops(self.lowering.operations):
            get_mutation_names = getattr(op, "get_mutation_names", None)
            mutated = get_mutation_names() if get_mutation_names else ()
            if op.get_name() == buf_name or buf_name in mutated:
                last = op
        assert last is not None, f"no op in the graph writes {buf_name}"
        return last

    def insert_clone_before_consumers(
        self,
        buffer: ComputedBuffer,
        consumers: list[ComputedBuffer],
        *,
        lx_view: PerCoreView,
    ) -> ComputedBuffer:
        return self.push_allocation_with_clone(
            buffer,
            consumers,
            input=True,
            private=True,
            lx_view=lx_view,
        )

    @staticmethod
    def all_uses_are_rewritable(graph: GraphLowering, uses: list[int]) -> bool:
        operations = flat_view(graph.operations)
        return all(GraphEditor.is_rewritable_consumer(operations[use]) for use in uses)

    @staticmethod
    def is_rewritable_consumer(op: Operation):
        """An op that wraps a Pointwise, Scan or Reduction.

        We encounter a FallbackKernel with some frequency, and that would be really useful to
        support as well. But the straightforward approach doesn't work, i.e.,

        def _swap_inputs_kernel_input(
            self, inputs_kernel: ir.InputsKernel, old_name: str, new_buffer: Buffer
        ):
            for i in range(len(inputs_kernel.inputs)):
                if inputs_kernel.input_name(i) == old_name:
                    inputs_kernel.inputs[i] = new_buffer
                    break

            inputs_kernel.get_free_symbol_uses.clear_cache(inputs_kernel)

        So instead we just allow ops that wrap a Pointwise, Scan or Reduction.  The
        exceptions are the rewritable collectives and their waits in
        :meth:`replace_post_loop_accesses`, where that swap is the complete
        rewrite because their codegen reads only ``inputs[0]``.
        """
        return hasattr(op, "data") and isinstance(op.data, Pointwise | Scan | Reduction)

    @staticmethod
    def _sole_operand_name(op: Operation) -> str | None:
        """The buffer ``op``'s one operand names through plain boxes, or ``None``.

        ``None`` when a ``ReinterpretView`` sits on the operand chain: the view
        would have to be rebuilt around the new storage, and the view object may
        be shared with another op, so such an op is not rewritten.
        """
        inputs = getattr(op, "inputs", None)
        if not inputs or len(inputs) != 1:
            return None
        node = inputs[0]
        while not isinstance(node, Buffer):
            if not isinstance(node, TensorBox | StorageBox):
                return None
            node = node.data
        return node.get_name()

    @staticmethod
    def collective_operand_name(op: Operation) -> str | None:
        """The buffer a rewritable collective's operand names, or ``None``."""
        if not isinstance(op, _REWRITABLE_COLLECTIVES):
            return None
        return GraphEditor._sole_operand_name(op)

    @staticmethod
    def is_repointable_access(op: Operation, name: str) -> bool:
        """Whether :meth:`replace_post_loop_accesses` can move ``op`` off ``name``.

        A rewritable collective or a wait on ``name``, or a Pointwise/Scan/Reduction
        loop (whose loads are renamed) that does not write ``name`` in place:
        renaming its loads would leave it reading ``new`` and writing ``name``.
        """
        if GraphEditor.collective_operand_name(op) == name:
            return True
        if isinstance(op, WaitKernel):
            return GraphEditor._sole_operand_name(op) == name
        return (
            GraphEditor.is_rewritable_consumer(op)
            and name not in op.get_mutation_names()
        )

    def replace_post_loop_accesses(
        self, accesses: Sequence[Operation], old_name: str, new: ComputedBuffer
    ) -> None:
        """Make every op in ``accesses`` read (and mutate) ``new`` for ``old_name``.

        ``accesses`` is every post-loop access of a drained carry: an in-place
        collective's result lives in its operand, so its waits and later readers
        must follow it onto ``new``.  Collectives and waits get their operand's
        ``TensorBox``/``StorageBox`` wrappers rebuilt around ``new`` rather than
        edited, so no IR object shared with another op changes, and their
        ``MutationOutput``/alias bookkeeping renamed.  Loops get their loads
        renamed.  ``new`` must be addressing-equivalent to ``old_name`` (same
        layout): the collective's plan is sized from the operand's layout.
        """
        for op in accesses:
            if not self.is_repointable_access(op, old_name):
                raise ValueError(
                    f"{op.get_name()} is not a repointable access of {old_name}"
                )
        new_name = new.get_name()
        for op in accesses:
            if self.is_rewritable_consumer(op):
                self._replace_loop_input(op, old_name, new_name)
            else:
                self._replace_sole_operand(op, old_name, new)

        op_names = {op.get_name() for op in accesses}
        kept: list[IRNode] = []
        moved: list[IRNode] = []
        for user in self.lowering.name_to_users.get(old_name, []):
            is_op = unwrapped_buffer_name(user) in op_names
            (moved if is_op else kept).append(user)
        self.lowering.name_to_users[old_name] = kept
        self.lowering.name_to_users[new_name].extend(moved)

    def _replace_sole_operand(
        self, op: Operation, old_name: str, new: ComputedBuffer
    ) -> None:
        """Repoint a collective's or wait's one operand at ``new``."""
        wrappers = []
        node = op.inputs[0]
        while not isinstance(node, Buffer):
            wrappers.append(type(node))
            node = node.data
        mismatches = _layout_mismatches(node.get_layout(), new.get_layout())
        if mismatches:
            message = (
                f"{new.get_name()} is not addressing-equivalent to {old_name}, "
                f"the operand of {op.get_name()}: {'; '.join(mismatches)}"
            )
            current = self.lowering.name_to_buffer.get(old_name)
            if current is not None and node is not current:
                message += (
                    f". The operand is not the buffer the graph holds as "
                    f"{old_name}; most likely a pass replaced {old_name} "
                    f"without repointing {op.get_name()}. To find which, rerun "
                    "with SPYRE_VALIDATE_EVERY_PASS=1, which names the pass "
                    "that left the old copy"
                )
            raise ValueError(message)
        replacement: IRNode = new
        for wrapper in reversed(wrappers):
            replacement = wrapper(replacement)
        op.inputs = [replacement]

        new_name = new.get_name()

        def rename(names: list[str]) -> list[str]:
            return [new_name if n == old_name else n for n in names]

        # create_inplace / create_wait record the mutation on separate
        # MutationOutput buffers and the kernel's alias_names, not on inputs.
        for mutation in getattr(op, "mutation_outputs", ()):
            mutation.mutation_names = rename(mutation.mutation_names)
        if hasattr(op, "alias_names"):
            op.alias_names = rename(op.alias_names)
        # ``old_name`` deliberately stays in ``mutated_buffers``: upstream only
        # reads the set to veto optimizations (inlining, constant folding), so
        # a stale entry is conservative, and the set cannot tell whether some
        # other op still mutates ``old_name``.
        if getattr(op, "mutation_outputs", None):
            self.lowering.mutated_buffers.add(new_name)
        invalidate_op_read_writes(op)
        op.get_free_symbol_uses.clear_cache(op)

    def _replace_loop_input(
        self, old_loop: Operation, old_name: str, new_name: str
    ) -> None:
        """Replace one buffer load in a pointwise, scan or reduction loop."""
        assert isinstance(old_loop.data, Pointwise | Scan | Reduction)
        new_loop = self._create_loop_hack_inner_fn(
            old_loop.data, name_map={old_name: new_name}
        )
        old_loop.data = new_loop
        # The dependency set changed; force the next query to retrace the loop.
        invalidate_op_read_writes(old_loop)

    class _NameSwapHandler(WrapperHandler):
        def __init__(self, inner, name_map: dict[str, str]):
            super().__init__(inner)
            self._name_map = name_map

        def load(self, name, index):
            return super().load(self._name_map.get(name, name), index)

    def _create_loop_hack_inner_fn(
        self,
        old_loop: Pointwise | Scan | Reduction,
        name_map: dict[str, str],
    ) -> Pointwise | Scan | Reduction:
        """Use ops_handler to swap the name of buffers"""

        def swap(fn):
            def new_fn(*args):
                # Pointwise has 1 pos arg index while Reduction has 2, i.e.
                # (index, rindex); Scan takes one full index.
                with V.set_ops_handler(self._NameSwapHandler(V.ops, name_map)):
                    return fn(*args)

            return new_fn

        kwargs = {k: getattr(old_loop, k) for k in old_loop.__dataclass_fields__.keys()}
        kwargs.update(inner_fn_fields(old_loop, swap(old_loop.inner_fn)))
        new_loop = old_loop.__class__(**kwargs)
        # Additional attr that are not included in dataclass_fields. NOTE it relies on a
        # special method to force reset attrs of a frozen dataclas, see ir.Loops.create()
        new_loop._post_init_setattr("origins", old_loop.origins)
        new_loop._post_init_setattr("origin_node", old_loop.origin_node)
        new_loop._post_init_setattr("traceback", old_loop.traceback)
        # .get_stack_traces() get info from "origins", no need to manually set anything
        # LoopBody will be created later when we call CompBuf.recompute()

        return new_loop
