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

"""The ops whose stick stays pinned when the solve chooses sticks: those a layout pass
decided around, so that moving the stick would leave the pass's work wrong. Each
function names what one pass touched; ``pinned_stick_ops`` is their union."""

from collections.abc import Sequence

from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    MutationLayoutSHOULDREMOVE,
    Operation,
    Scatter,
)
from torch._inductor.ir import ReinterpretView

from torch_spyre._C import ElementArrangement
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.loop_node import all_ops
from torch_spyre._inductor.padding import _restickify_input, is_restickify_op
from torch_spyre._inductor.pass_utils import indirect_info_from_op, op_read_writes
from torch_spyre._inductor.scratchpad.utils import is_loop_carry_storage


def _read_names(op: Operation) -> list[str]:
    return [dep.name for dep in op_read_writes(op).reads if isinstance(dep, MemoryDep)]


def _readers_of(ops: Sequence[Operation], names: set[str]) -> set[str]:
    return {op.get_name() for op in ops if names & set(_read_names(op))}


def touched_by_restickify(
    ops: Sequence[Operation], lowering: GraphLowering
) -> set[str]:
    """Each restickify op, the producer it reads and the ops that read it. The
    consumer's stick chose the restickify's target, the producer's stick its source,
    and the restickify padding pass grew exactly those two buffers."""
    found: set[str] = set()
    for op in ops:
        if not is_restickify_op(op, lowering):
            continue
        source = _restickify_input(op, lowering)[0].name
        found |= {op.get_name(), source}
        found |= _readers_of(ops, {op.get_name()})
    return found


def touched_by_ea_shuffle(ops: Sequence[Operation]) -> set[str]:
    """Each shuffle op, the buffer it copies and the ops that read it: the shuffle
    took its arrangement from the consumer's output and its layout from the source."""
    found: set[str] = set()
    for op in ops:
        if getattr(op, "ea_shuffle", False):
            found |= {op.get_name(), *_read_names(op)}
            found |= _readers_of(ops, {op.get_name()})
    return found


def _mutation_target_name(op: ComputedBuffer) -> str | None:
    target = (
        op.layout.target if isinstance(op.layout, MutationLayoutSHOULDREMOVE) else None
    )
    while isinstance(target, ReinterpretView):
        target = target.data
    return (
        target.get_name()
        if target is not None and hasattr(target, "get_name")
        else None
    )


def touched_by_indirect_access_layout(ops: Sequence[Operation]) -> set[str]:
    """Each gather or scatter, the index and value buffers whose layouts it requires,
    and a scatter's destination."""
    found: set[str] = set()
    for op in ops:
        if not isinstance(op, ComputedBuffer):
            continue
        required, _, _ = indirect_info_from_op(op)
        if not required and not isinstance(op.data, Scatter):
            continue
        found |= {op.get_name(), *required, *_read_names(op)}
        target = _mutation_target_name(op)
        if target is not None:
            found.add(target)
    return found


def _stick_elements(layout: FixedTiledLayout) -> int:
    return layout.device_layout.device_size[-1]


def touched_by_staggered_ea_padding(
    ops: Sequence[Operation], lowering: GraphLowering
) -> set[str]:
    """Each typecast the pass padded, and what it reads: an op that writes
    ``DL16_TO_FP32``, or one whose single input holds a different number of elements
    per stick than its output."""
    found: set[str] = set()
    for op in ops:
        layout = op.maybe_get_layout() if isinstance(op, ComputedBuffer) else None
        if not isinstance(layout, FixedTiledLayout):
            continue
        reads = [dep for dep in op_read_writes(op).reads if hasattr(dep, "name")]
        if layout.device_layout.element_arrangement == ElementArrangement.DL16_TO_FP32:
            found.add(op.get_name())
            found |= {dep.name for dep in reads}
            continue
        if len(reads) != 1:
            continue
        source = lowering.get_buffer(reads[0].name)
        source_layout = None if source is None else source.get_layout()
        if isinstance(source_layout, FixedTiledLayout) and _stick_elements(
            source_layout
        ) != _stick_elements(layout):
            found |= {op.get_name(), reads[0].name}
    return found


def coupled_by_mutation(ops: Sequence[Operation]) -> set[str]:
    """Each in-place write, its target and each loop-carry storage: layout
    propagation ties a mutation's layout to its target's."""
    found: set[str] = set()
    for op in ops:
        if is_loop_carry_storage(op):
            found.add(op.get_name())
        if isinstance(op, ComputedBuffer):
            target = _mutation_target_name(op)
            if target is not None:
                found |= {op.get_name(), target}
    return found


def pinned_stick_ops(lowering: GraphLowering) -> set[str]:
    """The buffers whose stick the solve keeps: what the restickify, EA shuffle,
    indirect-access and padding passes touched, what an in-place write couples, and
    the graph outputs, whose layouts the caller has already been told."""
    ops = list(all_ops(lowering.operations))
    return (
        touched_by_restickify(ops, lowering)
        | touched_by_ea_shuffle(ops)
        | touched_by_indirect_access_layout(ops)
        | touched_by_staggered_ea_padding(ops, lowering)
        | coupled_by_mutation(ops)
        | set(lowering.get_output_names())
    )
