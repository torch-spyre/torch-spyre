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

"""Give the operands of each bool op one device format.

Spyre has no native bool: a bool is stored in the format of whatever produced it,
fp16 (64 elements per stick) or fp32 (32 elements per stick). An op on two bools,
such as ``logical_and``, needs both in one format, but its operands share the
logical dtype ``torch.bool``, so type promotion inserts no conversion.

:func:`unify_bool_formats` inserts it. The common format is always fp32. The
accumulator of a ``for_each_tile`` loop is then widened where its storage is
initialized, once before the loop, and the loop body needs no conversion; narrowing
the result of each tile instead would run on every trip.

Runs once loop carries write in place, and before layout propagation rather than as
part of it. Propagation visits each op once, in order, so it has laid out a carry's
storage and everything that reads it before it reaches the update that decides the
storage's format; that takes the fixed point in :func:`_resolve_formats`. A widening
copy also changes the stick size, so it has to be in the graph when propagation
chooses layouts. The formats found here are a prediction: a bool whose format is not
known is left alone, and propagation rejects any mix that remains.
"""

from __future__ import annotations

import torch
from torch._inductor import ir, lowering
from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.virtualized import V

from torch_spyre._C import DataFormats, get_device_dtype

from .ir import FixedTiledLayout, SpyreConstantFallback
from .logging_utils import get_inductor_logger
from .loop_facts import is_looped
from .loop_node import all_ops, flat_view, is_loop_carry_storage, move_before
from .loop_node import top_level_entry
from .pass_utils import (
    drop_loop_terms,
    identity_load,
    indirect_info_from_op,
    op_read_writes,
    place_copy_in_consumer_loops,
    redirect_computed_buffer_reads,
)

logger = get_inductor_logger("bool_formats")

_PASS_NAME = "unify_bool_formats"
_FP16 = DataFormats.SEN169_FP16
_FP32 = DataFormats.IEEE_FP32


def _mutation_target(op: ir.Operation) -> str | None:
    layout = getattr(op, "layout", None)
    if isinstance(layout, ir.MutationLayoutSHOULDREMOVE):
        return layout.get_buffer().get_name()
    return None


def _value_reads(graph: GraphLowering, op: ir.ComputedBuffer) -> list[MemoryDep]:
    """``op``'s reads, without index operands and scalar constants."""
    index_names = indirect_info_from_op(op).layout_side.names
    return [
        dep
        for dep in op_read_writes(op).reads
        if isinstance(dep, MemoryDep)
        and dep.name not in index_names
        and not isinstance(graph.try_get_buffer(dep.name), SpyreConstantFallback)
    ]


def _dtype_of(graph: GraphLowering, name: str) -> torch.dtype | None:
    buf = graph.graph_inputs.get(name) or graph.try_get_buffer(name)
    return None if buf is None else buf.get_dtype()


def _is_bool_pointwise(graph: GraphLowering, op: ir.Operation) -> bool:
    """Whether ``op`` is a pointwise op from bools to a bool, with direct reads."""
    if not (
        isinstance(op, ir.ComputedBuffer)
        and type(op.data) is ir.Pointwise
        and op.get_dtype() == torch.bool
        and not indirect_info_from_op(op).layout_side.names
    ):
        return False
    reads = _value_reads(graph, op)
    return bool(reads) and all(_dtype_of(graph, r.name) == torch.bool for r in reads)


def _input_formats(graph: GraphLowering) -> dict[str, DataFormats]:
    """Formats of the bool graph inputs, from the tensors they were called with."""
    if getattr(graph, "parent", None) is not None:
        return {}
    formats = {}
    for name, value in zip(graph.graph_input_names, V.get_real_inputs()):
        if isinstance(value, torch.Tensor) and value.dtype == torch.bool:
            stl = value.device_tensor_layout()
            if stl is not None:
                formats[name] = stl.device_dtype
    return formats


def _produced_format(
    graph: GraphLowering, op: ir.Operation, formats: dict[str, DataFormats]
) -> DataFormats | None:
    """The format ``op`` stores its bool result in, or None if not known."""
    layout = getattr(op, "layout", None)
    if isinstance(layout, FixedTiledLayout):
        return layout.device_layout.device_dtype
    if isinstance(op, (ir.FallbackKernel, ir.MultiOutput)):
        # Filled by the host, which stores a bool in its default format.
        return get_device_dtype(torch.bool)
    if not isinstance(op, ir.ComputedBuffer):
        return None
    found = set()
    for dep in _value_reads(graph, op):
        dtype = _dtype_of(graph, dep.name)
        if dtype is None:
            return None
        found.add(
            formats.get(dep.name) if dtype == torch.bool else get_device_dtype(dtype)
        )
    if len(found) == 1:
        return found.pop()
    if found == {_FP16, _FP32} and _is_bool_pointwise(graph, op):
        return _FP32
    return None


def _resolve_formats(graph: GraphLowering) -> dict[str, DataFormats]:
    """The format of each bool buffer once mixed operands are widened.

    A loop carry's storage is read before the update that decides its format, so
    this repeats until nothing changes. A storage only ever goes from fp16 to fp32,
    so it ends.
    """
    inputs = _input_formats(graph)
    ops = list(all_ops(graph.operations))
    by_name = {op.get_name(): op for op in ops}
    widened: set[str] = set()
    while True:
        formats = dict(inputs)
        before = len(widened)
        for op in ops:
            layout = getattr(op, "layout", None)
            if getattr(layout, "dtype", None) != torch.bool:
                continue
            name = op.get_name()
            fmt = _FP32 if name in widened else _produced_format(graph, op, formats)
            target = _mutation_target(op)
            if target is None:
                if fmt is not None:
                    formats[name] = fmt
                continue
            storage = by_name.get(target)
            if (
                fmt == _FP32
                and formats.get(target) == _FP16
                and is_loop_carry_storage(storage)
                and _is_bool_pointwise(graph, storage)
            ):
                widened.add(target)
        if len(widened) == before:
            return formats


def _written_to_fp16(graph: GraphLowering, formats: dict[str, DataFormats]) -> set[str]:
    """Buffers whose value is stored in place, directly or through other bool ops,
    into a bool buffer that stays fp16.

    A mixed op must not be widened to fp32 for such a write: nothing converts the
    result back. Left mixed, it is rejected with Unsupported in layout propagation.
    """
    found: set[str] = set()
    for op in reversed(list(all_ops(graph.operations))):
        if not isinstance(op, ir.ComputedBuffer) or op.get_dtype() != torch.bool:
            continue
        target = _mutation_target(op)
        if target is not None:
            follow = formats.get(target) != _FP32
        else:
            follow = op.get_name() in found and _is_bool_pointwise(graph, op)
        if follow:
            found.update(dep.name for dep in _value_reads(graph, op))
    return found


def _widen(graph: GraphLowering, name: str, anchor: ir.Operation) -> str | None:
    """Insert an fp32 copy of bool buffer ``name`` before ``anchor``; return its name.

    None if the copy could not be read at the same indices as the buffer.
    """
    from .lowering import _ensure_synthetic_origin, to_dtype

    box = graph.graph_inputs.get(name)
    if box is None:
        box = ir.TensorBox(ir.StorageBox(graph.get_buffer(name)))
    src = box.data.data
    layout = src.get_layout()
    contiguous = ir.FlexibleLayout.contiguous_strides(layout.size)
    if layout.offset != 0 or list(layout.stride) != list(contiguous):
        return None
    result = to_dtype(box, torch.float32)
    origin = next(iter(getattr(src, "origins", None) or ()), None)
    _ensure_synthetic_origin(
        result,
        torch.ops.prims.convert_element_type.default,
        () if origin is None else (origin,),
    )
    result.realize()
    copy = result.data.data
    move_before(graph.operations, anchor, copy)
    return copy.get_name()


def _restore_order(graph: GraphLowering, name: str, anchor: ir.Operation) -> str:
    """Insert a copy of widened buffer ``name`` before ``anchor`` that layout
    propagation puts back in standard element order; return its name."""
    box = ir.TensorBox(ir.StorageBox(graph.get_buffer(name)))
    result = lowering.clone(box)
    result.realize()
    copy = result.data.data
    copy._bool_carry_widened = True
    move_before(graph.operations, anchor, copy)
    return copy.get_name()


def unify_bool_formats(graph: GraphLowering) -> None:
    """Widen the fp16 operands of each op that mixes fp16 and fp32 bools."""
    if not any(_is_bool_pointwise(graph, op) for op in all_ops(graph.operations)):
        return
    formats = _resolve_formats(graph)
    mutated = {_mutation_target(op) for op in all_ops(graph.operations)}
    written_to_fp16 = _written_to_fp16(graph, formats)
    shared: dict[str, str] = {}

    for op in list(all_ops(graph.operations)):
        if not _is_bool_pointwise(graph, op):
            continue
        target = _mutation_target(op)
        if formats.get(target or op.get_name()) != _FP32:
            continue
        if target is None and op.get_name() in written_to_fp16:
            continue
        reads = {dep.name: dep for dep in _value_reads(graph, op)}
        # A carry's storage must be in standard order, or the loop body would shuffle
        # it on every trip. A storage that only copies the initial value restores the
        # order itself. One that computes it cannot: its operands are restored first.
        is_storage = is_loop_carry_storage(op)
        computed_storage = is_storage and identity_load(op) is None
        if computed_storage and any(
            name in mutated or is_looped(graph.try_get_buffer(name))
            for name in reads
            if formats.get(name) == _FP16
        ):
            # Left fp16, so propagation rejects the update that mixes with it.
            continue
        name_map: dict[str, str] = {}
        terms = {}
        for name, dep in reads.items():
            if formats.get(name) != _FP16:
                continue
            # One copy made before any loop serves every reader, unless the buffer
            # is written in place or is itself computed in a loop.
            fixed = name not in mutated and not is_looped(graph.try_get_buffer(name))
            if fixed and name in shared:
                name_map[name] = shared[name]
                continue
            anchor = top_level_entry(graph.operations, op) if fixed else op
            copy_name = _widen(graph, name, anchor)
            if copy_name is None:
                continue
            name_map[name] = copy_name
            if fixed:
                shared[name] = copy_name
                continue
            term = place_copy_in_consumer_loops(
                graph.get_buffer(copy_name), name, op, dep
            )
            if term is not None:
                terms[name] = term
        if not name_map:
            continue
        drop_loop_terms(op, terms)
        if computed_storage:
            anchor = top_level_entry(graph.operations, op)
            name_map = {
                name: _restore_order(graph, copy_name, anchor)
                for name, copy_name in name_map.items()
            }
        elif is_storage:
            op._bool_carry_widened = True  # type: ignore[attr-defined]
        redirect_computed_buffer_reads(
            op,
            name_map,
            flat_view(graph.operations),
            pass_name=_PASS_NAME,
            reason="read bool operands in one device format",
        )
        logger.debug("%s: %s reads %s", _PASS_NAME, op.get_name(), name_map)
