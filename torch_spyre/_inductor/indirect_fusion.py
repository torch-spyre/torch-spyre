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

"""Indirect fusion: a gather into its consumer, and a producer into a gather.

Spyre realizes every op right after it is lowered (``has_large_inner_fn`` is
True), except the ops kept inlineable here: a gather, and a pointwise producer
whose only user is a gather. Inductor splices their ``inner_fn`` into the
consumer, so the consumer's op spec reads the value tensor through an
``IndirectAccess``. ``indirect_fusion_patches`` makes this happen; ``_run_node``
enforces these rules before each node is lowered:

* One indirect access per op. A pointwise op or reduction may inline one; any
  other op (a gather, a scatter, a matmul) may inline none.
* A dtype cast inlines none. A gather fused into a cast gives wrong values
  (``x[i].float()`` is off by about 1).
* A pointwise op with an operand broadcast along the output's trailing dim
  inlines none. That operand can only carry its stick on the gathered axis, and
  the gather has no buffer to restickify.
* A reduction over an index dim realizes the gather. The backend cannot chunk an
  axis that is both indexed and reduced.

A gather is recognized from the lowered IR (its indirect reads), not from op
names. The one exception is ``_feeds_a_gather``, which guesses from the FX graph
before the consumer is lowered; ``_run_node`` checks that guess afterwards.
"""

from contextlib import contextmanager
from unittest import mock

import torch
from torch._inductor import ir
from torch._inductor.dependencies import MemoryDep, extract_read_writes, is_indirect
from torch._inductor.graph import GraphLowering
from torch._inductor.virtualized import V

from .errors import Unsupported

# Dtype casts, by fx target: the spyre cast lowering is registered by target.
_DTYPE_CAST_TARGETS = frozenset(
    {"prims.convert_element_type.default", "aten._to_copy.default"}
)

# Matmul-family targets, by name: the spyre ops are registered after this module
# loads. They lower to a two-input reduction and may inline one gather.
_MATMUL_TARGETS = frozenset(
    {"aten.mm.default", "aten.bmm.default", "spyre.batched_matmul.default"}
)


def _inputs(node) -> list:
    """Input nodes of ``node``, once per use (``g * g`` lists ``g`` twice)."""
    found: list = []
    torch.fx.node.map_arg((node.args, node.kwargs), found.append)
    return found


def _tags(node) -> tuple:
    return node.target.tags if isinstance(node.target, torch._ops.OpOverload) else ()


def _is_reduction(node) -> bool:
    return torch.Tag.reduction in _tags(node)


def _is_pointwise_or_reduction(node) -> bool:
    tags = _tags(node)
    return torch.Tag.pointwise in tags or torch.Tag.reduction in tags


def _is_dtype_cast(node) -> bool:
    return str(node.target) in _DTYPE_CAST_TARGETS


def _is_matmul(node) -> bool:
    return str(node.target) in _MATMUL_TARGETS


def _is_integer(dtype: torch.dtype) -> bool:
    return not (dtype.is_floating_point or dtype.is_complex or dtype == torch.bool)


def _broadcasts_trailing_dim(node) -> bool:
    """Whether ``node`` is a pointwise op with an operand broadcast along the
    output's trailing dim (``g * s[:, None, None]``)."""
    out = node.meta.get("val")
    if not _is_pointwise_or_reduction(node) or not isinstance(out, torch.Tensor):
        return False
    if out.dim() == 0 or out.shape[-1] == 1:
        return False
    for a in _inputs(node):
        val = a.meta.get("val") if isinstance(a, torch.fx.Node) else None
        if (
            isinstance(val, torch.Tensor)
            and val.numel() > 1
            and val.dim() > 0
            and val.shape[-1] == 1
        ):
            return True
    return False


def _feeds_a_gather(node) -> bool:
    """Whether ``node``'s only use looks like a gather reading it as the value tensor.

    Such a use is not pointwise or a reduction, takes ``node`` as its first
    argument, once, does not mutate, and every other tensor it takes is an integer
    index. (Views, casts and matmuls have no integer tensor input; a scatter either
    mutates or takes a float values tensor.) ``_run_node`` checks the guess against
    the lowered IR.
    """
    # A cast fused into a gather reads the wrong values (see the module docstring).
    if len(node.users) != 1 or _is_dtype_cast(node):
        return False
    (user,) = node.users
    if (
        not isinstance(user.target, torch._ops.OpOverload)
        or user.target._schema.is_mutable
    ):
        return False
    if _is_pointwise_or_reduction(user) or not user.args or user.args[0] is not node:
        return False
    inputs = _inputs(user)
    if inputs.count(node) != 1:
        return False
    others = [
        a.meta["val"]
        for a in inputs
        if a is not node and isinstance(a.meta.get("val"), torch.Tensor)
    ]
    return bool(others) and all(_is_integer(t.dtype) for t in others)


def _dtype_differs(inp, n) -> bool:
    """Whether FX node ``inp`` and ``n`` produce tensors of different dtypes."""
    a = inp.meta.get("val") if isinstance(inp, torch.fx.Node) else None
    b = n.meta.get("val")
    return (
        isinstance(a, torch.Tensor)
        and isinstance(b, torch.Tensor)
        and a.dtype != b.dtype
    )


def _indirect_budget(n) -> int:
    """Indirect accesses node ``n`` may inline from its inputs."""
    if _is_dtype_cast(n):
        return 0
    if not _is_reduction(n) and _broadcasts_trailing_dim(n):
        return 0
    return int(_is_pointwise_or_reduction(n) or _is_matmul(n))


def _unrealized_pointwise(box, through_views: bool = True):
    """The inlineable ``Pointwise`` behind ``box``, or None if it was realized."""
    while isinstance(box, (ir.TensorBox, ir.BaseView)):
        if isinstance(box, ir.BaseView) and not through_views:
            return None
        box = box.data
    if isinstance(box, ir.StorageBox) and isinstance(box.data, ir.Pointwise):
        return box.data
    return None


def _indirect_reads(pw: ir.Pointwise):
    """Reads of ``pw`` (inlined producers included) and its loop variables."""
    with mock.patch.object(ir.FlexibleLayout, "allow_indexing", True):
        rw = extract_read_writes(pw.make_loader(), pw.get_size())
    return [d for d in rw.reads if isinstance(d, MemoryDep)], rw.range_vars


def _indirect_count(pw: ir.Pointwise) -> int:
    """Number of distinct indirect indices ``pw`` reads through."""
    reads, _ = _indirect_reads(pw)
    return len(
        {
            sym
            for dep in reads
            for sym in dep.index.free_symbols
            if is_indirect(sym.name)
        }
    )


def _indirect_loads(box) -> int:
    """Indirect accesses a consumer of ``box`` would inline (0 once realized)."""
    pw = _unrealized_pointwise(box)
    return 0 if pw is None else _indirect_count(pw)


def _reads_indirectly(box) -> bool:
    """Whether ``box`` is a pointwise op that performs an indirect access, whether
    or not it was realized."""
    while isinstance(box, (ir.TensorBox, ir.BaseView)):
        box = box.data
    data = box.data if isinstance(box, ir.StorageBox) else None
    if isinstance(data, ir.ComputedBuffer):
        data = data.data
    return isinstance(data, ir.Pointwise) and _indirect_count(data) > 0


def _is_gather(lowering: GraphLowering, pw: ir.Pointwise, node) -> bool:
    """Whether ``pw``, just built for ``node``, performs an indirect access beyond
    those inlined from its inputs, i.e. whether ``node`` is itself a gather."""
    inherited = sum(_indirect_loads(lowering.env.get(a)) for a in _inputs(node))
    return _indirect_count(pw) > inherited


def _reduces_index_dims(reduction, box) -> bool:
    """Whether ``reduction`` reduces an axis of the gather ``box`` that comes from
    its index tensor: a loop variable that the non-indirect reads (the index
    tensors) are indexed by. True whenever that cannot be told."""
    pw = _unrealized_pointwise(box, through_views=False)
    dims = reduction.args[1] if len(reduction.args) > 1 else None
    if isinstance(dims, int):
        dims = [dims]
    if pw is None or not isinstance(dims, (list, tuple)) or not dims:
        return True  # a full reduction touches every axis
    reads, loop_vars = _indirect_reads(pw)
    if not loop_vars:
        return True
    index_vars = {
        sym for dep in reads if not dep.is_indirect() for sym in dep.index.free_symbols
    }
    return any(loop_vars[d % len(loop_vars)] in index_vars for d in dims)


def _check_fused_producer(n, takes_producer: bool, result) -> None:
    """Raise if ``n`` was given an inlined producer but did not lower to a gather."""
    if takes_producer and not _reads_indirectly(result):
        raise Unsupported(
            f"{n.target} was given an inlined producer but is not a gather"
        )


@contextmanager
def indirect_fusion_patches():
    """Enable indirect fusion, with the rules above enforced."""
    old_run_node = GraphLowering.run_node

    def _has_large_inner_fn(self, threshold=None):
        node = V.get_current_node()
        keep = (
            isinstance(self, ir.Pointwise)
            and node is not None
            and (_is_gather(V.graph, self, node) or _feeds_a_gather(node))
        )
        return not keep

    def _run_node(self, n):
        budget = _indirect_budget(n)
        is_reduction = _is_reduction(n)
        takes_producer = False
        for inp in _inputs(n):
            box = self.env.get(inp)
            takes_producer |= _feeds_a_gather(inp) and (
                _unrealized_pointwise(box) is not None
            )
            loads = _indirect_loads(box)
            if not loads:
                continue
            # A gather whose consumer promotes its dtype is realized, so the cast
            # runs on the gathered values, not the table (cast-then-gather is wrong).
            promoted = _dtype_differs(inp, n)
            if (
                promoted
                or (is_reduction and _reduces_index_dims(n, box))
                or loads > budget
            ):
                box.realize()
            else:
                budget -= loads
        result = old_run_node(self, n)
        _check_fused_producer(n, takes_producer, result)
        return result

    with (
        mock.patch.object(ir.Loops, "has_large_inner_fn", _has_large_inner_fn),
        mock.patch.object(GraphLowering, "run_node", _run_node),
    ):
        yield
