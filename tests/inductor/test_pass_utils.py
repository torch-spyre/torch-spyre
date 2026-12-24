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

import dataclasses
import types

import pytest
import sympy
import torch
from torch._inductor.dependencies import (
    MemoryDep,
    StarDep,
    WeakDep,
    extract_read_writes,
)
from torch.utils._sympy.functions import FloorDiv, ModularIndexing
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import ComputedBuffer, FixedLayout, Pointwise, Scatter
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet
from torch_spyre._C import ElementArrangement, SpyreTensorLayout, get_device_dtype

import torch_spyre._inductor.pass_utils as pass_utils
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.op_spec import IndirectAccess
import torch_spyre._inductor.views as views
from torch_spyre._inductor.views import align_tensors
from torch_spyre._inductor.propagate_layouts import PropArg
from torch_spyre._inductor.patches import _unique_operation_names
from torch_spyre._inductor.pass_utils import (
    collapse_valid_elements,
    forward_valid_elements,
    prepend_dim_valid_elements,
    reorder_valid_elements,
    restickify_valid_elements,
)
from torch_spyre._inductor.propagate_layouts import _compact_broadcast_device_dims
from torch_spyre._inductor.wrapper import noop_simplify_loops_impl
from utils_inductor import DEVICE


@pytest.mark.parametrize("folded_axis", ["new", "old", None])
def test_restickify_does_not_discard_folded_cache_pages(folded_axis):
    from torch_spyre._C import DataFormats, SpyreTensorLayout
    from torch_spyre._inductor.propagate_layouts import PropArg

    page, token, head, feature = sympy.symbols(
        "page token head feature", integer=True, nonnegative=True
    )
    if folded_axis == "old":
        size = [64, 2, 20, 128]
        stride = [5120, 2560, 128, 1]
        stl = SpyreTensorLayout(
            [64, 2, 40, 64],
            [5120, 2560, 64, 1],
            DataFormats.SEN169_FP16,
            {(0,): 64, (1,): 2, (2, 3): 40 * 64},
        )
        host_coords = [token, head, page, feature]
        device_coords = [
            token,
            head,
            2 * page + sympy.floor(feature / 64),
            sympy.Mod(feature, 64),
        ]
        dep = MemoryDep(
            "x",
            5120 * token + 2560 * head + 128 * page + feature,
            (token, head, page, feature),
            (64, 2, 20, 128),
        )
    else:
        size = [20, 64, 2, 64]
        stride = [8192, 128, 64, 1]
        host_coords = [page, token, head, feature]
        dep = MemoryDep(
            "x",
            8192 * page + 128 * token + 64 * head + feature,
            (page, token, head, feature),
            (20, 64, 2, 64),
        )
        if folded_axis == "new":
            stl = SpyreTensorLayout(
                [1280, 2, 1, 64],
                [128, 64, 64, 1],
                DataFormats.SEN169_FP16,
                {(0,): 1280, (1,): 2, (2, 3): 1 * 64},
            )
            device_coords = [64 * page + token, head, sympy.S.Zero, feature]
        else:
            stl = SpyreTensorLayout(
                [20, 64, 2, 1, 64],
                [8192, 128, 64, 64, 1],
                DataFormats.SEN169_FP16,
                {(0,): 20, (1,): 64, (2,): 2, (3, 4): 64},
            )
            device_coords = [page, token, head, sympy.S.Zero, feature]
    host = FixedLayout(torch.device("cpu"), torch.float16, size, stride)
    arg = PropArg(dep, host, [stl])
    target = pass_utils.compute_restickify_target_layout(
        stl,
        host,
        sympy.Mod(token, 64),
        host_coords,
        device_coords,
        arg=arg,
    )
    if folded_axis is not None:
        assert target is None
    else:
        assert target is not None
        assert list(target.device_size) == [20, 64, 2, 1, 64]
        assert list(target.stride_map) == [8192, 1, 64, 8192, 128]


def test_scatter_index_discovery_follows_a_read_redirection():
    from torch._inductor.ir import Scatter

    def indexer(index):
        row, col = index
        row_index = V.ops.indirect_indexing(V.ops.load("z_rows", row), 192, check=False)
        col_index = V.ops.indirect_indexing(
            V.ops.load("a_columns", col), 128, check=False
        )
        return [row_index, col_index]

    scatter = ComputedBuffer(
        name="scatter",
        layout=FixedLayout(torch.device("cpu"), torch.float32, [192, 128], [128, 1]),
        data=Scatter(
            device=torch.device("cpu"),
            dtype=torch.float32,
            ranges=[32, 64],
            inner_fn=lambda index: V.ops.load("values", index[0] * 64 + index[1]),
            output_indexer=indexer,
        ),
    )
    scatter.operation_name = "scatter_op"
    graph = types.SimpleNamespace(
        sizevars=SizeVarAllocator(),
        name_to_buffer={"scatter": scatter},
        name_to_op={"scatter_op": scatter},
    )
    with V.set_graph_handler(graph):
        names = pass_utils.indirect_info_from_op(scatter).store.names
        assert names == {"z_rows", "a_columns"}
        scatter = pass_utils.redirect_computed_buffer_reads(
            scatter,
            {"z_rows": "new_rows", "a_columns": "new_columns"},
            [scatter],
            pass_name="test",
        )
        store = pass_utils.indirect_info_from_op(scatter).store
        symbols, sizes = store.symbols, store.sizes
    assert store.names == {"new_rows", "new_columns"}
    # The symbols keep index position order through the redirection.
    accesses = [s.access.base.name for s in symbols.values()]
    assert accesses == ["new_rows", "new_columns"]
    # Each symbol is sized by its own indirect_indexing() call.
    assert [sizes[sym] for sym in symbols] == [192, 128]


def _direct_values(index):
    return V.ops.load("values", index[0] * 64 + index[1])


def _synthetic_scatter(indexer, inner_fn=_direct_values):
    """A [192, 128] fp32 Scatter over [32, 64] values with ``indexer``."""
    scatter = ComputedBuffer(
        name="scatter",
        layout=FixedLayout(torch.device("cpu"), torch.float32, [192, 128], [128, 1]),
        data=Scatter(
            device=torch.device("cpu"),
            dtype=torch.float32,
            ranges=[32, 64],
            inner_fn=inner_fn,
            output_indexer=indexer,
        ),
    )
    scatter.operation_name = "scatter_op"
    graph = types.SimpleNamespace(
        sizevars=SizeVarAllocator(),
        name_to_buffer={"scatter": scatter},
        name_to_op={"scatter_op": scatter},
    )
    return scatter, graph


def test_scatter_store_subs_size_each_load_of_a_repeated_index_buffer():
    """Two indices loaded from one buffer are two symbols, each with its size.

    Dependency extraction dedupes the two identical reads of ``rows`` but
    keeps one symbol per indirect_indexing() call, so pairing has to follow
    the calls, not the deduped reads.
    """

    def indexer(index):
        row, _ = index
        first = V.ops.indirect_indexing(V.ops.load("rows", row), 192, check=False)
        second = V.ops.indirect_indexing(V.ops.load("rows", row), 128, check=False)
        return [first, second]

    scatter, graph = _synthetic_scatter(indexer)
    with V.set_graph_handler(graph):
        store = pass_utils.indirect_info_from_op(scatter).store
        symbols, sizes = store.symbols, store.sizes
    assert store.names == {"rows"}
    ordered = sorted(symbols, key=lambda sym: sym.name)
    assert [symbols[sym].access.base.name for sym in ordered] == ["rows", "rows"]
    assert [sizes[sym] for sym in ordered] == [192, 128]


def test_scatter_store_subs_keep_each_access_of_a_repeated_index_buffer():
    """Two loads of one buffer at different indices keep their own accesses.

    Both reads are deps of ``idx``; pairing by buffer name alone would give
    both symbols whichever access it kept.
    """

    def indexer(index):
        row, col = index
        first = V.ops.indirect_indexing(V.ops.load("idx", row), 192, check=False)
        second = V.ops.indirect_indexing(V.ops.load("idx", col + 100), 128)
        return [first, second]

    scatter, graph = _synthetic_scatter(indexer)
    with V.set_graph_handler(graph):
        store = pass_utils.indirect_info_from_op(scatter).store
        symbols, sizes = store.symbols, store.sizes
        reads = {d.index for d in pass_utils.op_read_writes(scatter).reads}
    ordered = sorted(symbols, key=lambda sym: sym.name)
    accesses = [symbols[sym].access.indices[0] for sym in ordered]
    assert [symbols[sym].access.base.name for sym in ordered] == ["idx", "idx"]
    assert len(set(accesses)) == 2 and set(accesses) <= reads
    assert [sizes[sym] for sym in ordered] == [192, 128]


def test_scatter_index_converted_by_to_dtype_is_still_its_load():
    """An index loader that casts the loaded value still names its access."""

    def indexer(index):
        row, col = index
        rows = V.ops.to_dtype(V.ops.load("rows", row), torch.int64)
        return [V.ops.indirect_indexing(rows, 192), col]

    scatter, graph = _synthetic_scatter(indexer)
    with V.set_graph_handler(graph):
        store = pass_utils.indirect_info_from_op(scatter).store
        symbols, sizes = store.symbols, store.sizes
    ((sym, indirect),) = symbols.items()
    assert indirect.access.base.name == "rows"
    assert sizes == {sym: 192}


def test_computed_scatter_index_is_sized_but_names_no_single_access():
    """``rows[r] + offsets[c]`` is not a load of ``rows``.

    The row still gets its size from its indirect_indexing() call, it has no
    exact access, its marker is a placeholder rather than one of the buffers,
    and both buffers are reported as index buffers.
    """

    def indexer(index):
        row, col = index
        value = V.ops.add(V.ops.load("rows", row), V.ops.load("offsets", col))
        return [V.ops.indirect_indexing(value, 192, check=False), col]

    scatter, graph = _synthetic_scatter(indexer)
    with V.set_graph_handler(graph):
        store = pass_utils.indirect_info_from_op(scatter).store
        symbols, sizes = store.symbols, store.sizes
        names, markers = store.names, store.markers
    ((sym, indirect),) = symbols.items()
    assert indirect.access is None
    assert sizes == {sym: 192}
    assert names == {"rows", "offsets"}
    assert markers == {sym: IndirectAccess(sympy.Symbol("scatter_idx_0"))}


def test_index_expr_scatter_index_is_sized_with_a_placeholder():
    """An index computed from the loop variables reads no buffer at all."""

    def indexer(index):
        row, col = index
        position = V.ops.index_expr(row, torch.int64)
        return [V.ops.indirect_indexing(position, 192, check=False), col]

    scatter, graph = _synthetic_scatter(indexer)
    with V.set_graph_handler(graph):
        store = pass_utils.indirect_info_from_op(scatter).store
        symbols, sizes, names = store.symbols, store.sizes, store.names
    ((sym, indirect),) = symbols.items()
    assert indirect.access is None
    assert sizes == {sym: 192}
    assert names == set()


def test_unpaired_scatter_is_refused_when_sizes_are_requested(monkeypatch):
    """Symbols that cannot be paired with the calls have no sizes.

    Reading the sizes raises instead of returning None, which a planner would
    read as "no row to size". Marker-only callers still see a scatter.
    """

    def indexer(index):
        row, col = index
        return [V.ops.indirect_indexing(V.ops.load("rows", row), 192), col]

    scatter, graph = _synthetic_scatter(indexer)
    monkeypatch.setattr(pass_utils, "_scatter_index_calls", lambda op: [])
    with V.set_graph_handler(graph):
        store = pass_utils.indirect_info_from_op(scatter).store
        with pytest.raises(Unsupported, match="cannot pair its index symbols"):
            store.sizes
        with pytest.raises(Unsupported, match="cannot pair its index symbols"):
            pass_utils.indirect_info_from_op(scatter).layout_side.sizes
    assert store.present
    ((sym, indirect),) = store.symbols.items()
    assert indirect.access is None
    assert store.markers == {sym: IndirectAccess(sympy.Symbol("scatter_idx_0"))}


def test_without_scatter_rows_zeroes_only_the_rows():
    """Restickify planning compares a scatter write with its rows at 0."""

    def indexer(index):
        row, col = index
        return [V.ops.indirect_indexing(V.ops.load("rows", row), 192), col]

    scatter, graph = _synthetic_scatter(indexer)
    with V.set_graph_handler(graph):
        (write,) = pass_utils.op_read_writes(scatter).writes
        rows = pass_utils.indirect_info_from_op(scatter).store.markers
    (row,) = rows
    assert row in write.index.free_symbols
    zeroed = pass_utils._without_scatter_rows(write, rows)
    assert zeroed.index == sympy.expand(write.index.subs(row, 0))
    assert row not in zeroed.index.free_symbols
    assert zeroed.name == write.name and zeroed.ranges == write.ranges
    assert pass_utils._without_scatter_rows(write, []) is write


def test_store_side_resolves_sizes_only_when_read(monkeypatch):
    """Marker-only callers never resolve a size, so they cannot hit its refusal."""

    def indexer(index):
        row, col = index
        return [V.ops.indirect_indexing(V.ops.load("rows", row), 192), col]

    def refuse(size):
        raise Unsupported(f"indirect index range {size}")

    scatter, graph = _synthetic_scatter(indexer)
    monkeypatch.setattr(pass_utils, "indirect_index_range", refuse)
    with V.set_graph_handler(graph):
        info = pass_utils.indirect_info_from_op(scatter)
        markers = info.store.markers
        assert list(info.markers) == list(markers)
        assert info.store.names == info.names == {"rows"}
        with pytest.raises(Unsupported, match="indirect index range"):
            info.store.sizes
    assert len(markers) == 1


def test_scatter_of_a_gather_keeps_each_side_apart(monkeypatch):
    """An op with an indirect read and an indirect write has two sides.

    Each side keeps its own symbol, index buffer and size; the info's names and
    markers combine them, and neither side resolves a size until it is read.
    """

    def gather(index):
        row, col = index
        entry = V.ops.indirect_indexing(V.ops.load("gidx", row), 96, check=False)
        return V.ops.load("table", entry * 64 + col)

    def indexer(index):
        row, col = index
        return [V.ops.indirect_indexing(V.ops.load("rows", row), 192), col]

    def refuse(size):
        raise Unsupported(f"indirect index range {size}")

    scatter, graph = _synthetic_scatter(indexer, inner_fn=gather)
    with V.set_graph_handler(graph):
        info = pass_utils.indirect_info_from_op(scatter)
        with monkeypatch.context() as m:
            m.setattr(pass_utils, "indirect_index_range", refuse)
            load, store = info.load, info.store
            markers = info.markers
            names = info.names
        load_sizes, store_sizes = load.sizes, store.sizes
    ((load_sym, gathered),) = load.symbols.items()
    ((store_sym, scattered),) = store.symbols.items()
    assert load_sym != store_sym
    assert (gathered.access.base.name, scattered.access.base.name) == ("gidx", "rows")
    assert (load.names, store.names, names) == ({"gidx"}, {"rows"}, {"gidx", "rows"})
    assert load_sizes == {load_sym: 96} and store_sizes == {store_sym: 192}
    assert markers == {
        load_sym: IndirectAccess(sympy.Symbol("gidx")),
        store_sym: IndirectAccess(sympy.Symbol("rows")),
    }
    assert info.layout_side is store


def test_store_subs_ignore_a_non_scatter_write():
    """A free symbol in a Pointwise write index is not a scatter row.

    The symbolic stride puts ``s0`` in the write index without making it a
    loop range, which is all the store builder's symbol test looks at.
    """
    stride = sympy.Symbol("s0", integer=True, positive=True)
    op = ComputedBuffer(
        name="pointwise",
        layout=FixedLayout(torch.device("cpu"), torch.float32, [8], [stride]),
        data=Pointwise(
            device=torch.device("cpu"),
            dtype=torch.float32,
            inner_fn=lambda index: V.ops.load("x", index[0]),
            ranges=[8],
        ),
    )
    op.operation_name = "pointwise_op"
    graph = types.SimpleNamespace(
        sizevars=SizeVarAllocator(),
        name_to_buffer={"pointwise": op},
        name_to_op={"pointwise_op": op},
    )
    with V.set_graph_handler(graph):
        (write,) = op.get_read_writes().writes
        assert stride in write.index.free_symbols
        store = pass_utils.indirect_info_from_op(op).store
        assert not store.present and not store.symbols and store.sizes is None


def _layout_state_marked_op():
    """A pointwise op carrying the per-op results of layout propagation."""
    op = ComputedBuffer(
        name="buf0",
        layout=FixedLayout(torch.device("cpu"), torch.float32, [64], [1]),
        data=Pointwise(
            device=torch.device("cpu"),
            dtype=torch.float32,
            inner_fn=lambda index: V.ops.load("src", index[0]),
            ranges=[64],
        ),
    )
    op.operation_name = "op0"
    op.layouts = ["layouts-sentinel"]
    op.restick_cost_fn = "cost-sentinel"
    op.committed_stl = "committed-sentinel"
    return op


def test_redirect_computed_buffer_reads_keeps_layout_state():
    """Rebuilding a reader after layout propagation must not drop its results.

    ``layouts``, ``restick_cost_fn`` and ``committed_stl`` are set by
    propagate_spyre_tensor_layouts / nonstick_dim_order.  A rebuild that loses
    them makes later passes fail (KeyError in optimize_restickify, FixedLayout
    without ``device_layout`` in insert_restickify).
    """
    op = _layout_state_marked_op()
    graph = types.SimpleNamespace(
        sizevars=SizeVarAllocator(),
        name_to_buffer={"buf0": op},
        name_to_op={"op0": op},
    )
    with V.set_graph_handler(graph):
        rebuilt = pass_utils.redirect_computed_buffer_reads(
            op, {"src": "other"}, [op], pass_name="test"
        )
    assert rebuilt is not op
    assert rebuilt.layouts == ["layouts-sentinel"]
    assert rebuilt.restick_cost_fn == "cost-sentinel"
    assert rebuilt.committed_stl == "committed-sentinel"


def test_copy_op_metadata_layout_state_is_opt_in():
    """A new op built from another op must not inherit the source's layouts."""
    from torch_spyre._inductor.pass_utils import copy_op_metadata

    src = _layout_state_marked_op()
    default = types.SimpleNamespace()
    copy_op_metadata(src, default)
    for attr in ("layouts", "restick_cost_fn", "committed_stl"):
        assert not hasattr(default, attr)
    opted = types.SimpleNamespace()
    copy_op_metadata(src, opted, layout_state=True)
    assert opted.layouts == ["layouts-sentinel"]
    assert opted.restick_cost_fn == "cost-sentinel"
    assert opted.committed_stl == "committed-sentinel"


@pytest.mark.parametrize("indexed_axis", [0, 1, 2])
@pytest.mark.parametrize("normalize", [False, True])
def test_scatter_iteration_space_preserves_indirect_axes(indexed_axis, normalize):
    """A scatter must visit all source rows even when its write hides an axis."""
    sizes = [4, 8, 16]

    def indexer(index):
        result = list(index)
        result[indexed_axis] = V.ops.indirect_indexing(
            V.ops.load("indices", index[indexed_axis]), 32, check=False
        )
        return result

    scatter = ComputedBuffer(
        name="scatter",
        layout=FixedLayout(torch.device("cpu"), torch.float32, [32, 32, 32]),
        data=Scatter(
            device=torch.device("cpu"),
            dtype=torch.float32,
            ranges=sizes,
            inner_fn=lambda index: V.ops.load(
                "values", index[0] * 128 + index[1] * 16 + index[2]
            ),
            output_indexer=indexer,
        ),
    )
    sizevars = SizeVarAllocator()
    sizevars._simplify_loops_impl = types.MethodType(noop_simplify_loops_impl, sizevars)
    with V.set_graph_handler(types.SimpleNamespace(sizevars=sizevars)):
        pre_schedule = pass_utils.iteration_space_from_op(scatter)
        rw = extract_read_writes(
            scatter.get_store_function(), sizes, normalize=normalize
        )
    rw.reads = OrderedSet(
        [StarDep("destination"), WeakDep("mutation", "buffer"), *rw.reads]
    )
    node = types.SimpleNamespace(node=scatter, read_writes=rw)
    scheduled = pass_utils.iteration_space(node)

    assert [(str(sym), size) for sym, size in pre_schedule.items()] == [
        (f"d{i}", size) for i, size in enumerate(sizes)
    ]
    prefix = "c" if normalize else "d"
    assert [(str(sym), size) for sym, size in scheduled.items()] == [
        (f"{prefix}{i}", size) for i, size in enumerate(sizes)
    ]
    if indexed_axis == 2:
        assert len(next(iter(rw.writes)).ranges) == 2


def test_scatter_iteration_space_without_memory_deps():
    from torch._inductor.dependencies import ReadWrites

    rw = ReadWrites(
        reads=OrderedSet([StarDep("destination")]),
        writes=OrderedSet([WeakDep("mutation", "buffer")]),
        index_exprs=OrderedSet(),
    )
    assert pass_utils._scatter_iteration_space(rw) == {}


def test_reduction_iteration_space_ignores_weak_dependencies(monkeypatch):
    """Mutation ordering edges describe no loop dimensions."""

    class FakeReduction:
        pass

    output_dim = sympy.Symbol("d0")
    reduction_dim = sympy.Symbol("r0")
    write = types.SimpleNamespace(ranges={output_dim: 4})
    read = MemoryDep(
        "input",
        output_dim * 8 + reduction_dim,
        (output_dim, reduction_dim),
        (4, 8),
    )
    node = types.SimpleNamespace(
        node=types.SimpleNamespace(data=FakeReduction()),
        read_writes=types.SimpleNamespace(
            writes=[write],
            reads=[WeakDep("mutation", "buffer"), read],
        ),
    )
    monkeypatch.setattr(pass_utils, "Reduction", FakeReduction)

    assert pass_utils.iteration_space(node) == {output_dim: 4, reduction_dim: 8}


def test_late_operation_registration_does_not_reuse_a_removed_slot():
    """Late graph edits must not derive names from the shortened op list."""

    old_ops = [types.SimpleNamespace(operation_name=f"op{i}") for i in range(4)]
    graph = types.SimpleNamespace(
        # Model a pass that removed op1 but retained its name registry entry.
        operations=[old_ops[0], old_ops[2], old_ops[3]],
        name_to_op={op.operation_name: op for op in old_ops},
        qualify_name=lambda name: name,
    )
    inserted = types.SimpleNamespace(operation_name=None)

    name = pass_utils.register_operation_after_graph_edit(graph, inserted)

    assert name == "op4"
    assert graph.operations[-1] is inserted
    assert graph.name_to_op["op3"] is old_ops[3]
    assert graph.name_to_op["op4"] is inserted


def test_lowering_during_a_spyre_compile_does_not_reuse_a_live_name():
    """A pass that lowers through ``run_node`` registers via upstream
    ``register_operation``, which would name the op ``op3`` here."""
    old_ops = [types.SimpleNamespace(operation_name=f"op{i}") for i in range(4)]
    graph = types.SimpleNamespace(
        operations=[old_ops[0], old_ops[2], old_ops[3]],
        name_to_op={op.operation_name: op for op in old_ops},
        qualify_name=lambda name: name,
    )
    upstream = GraphLowering.register_operation

    with _unique_operation_names():
        name = GraphLowering.register_operation(
            graph, types.SimpleNamespace(operation_name=None)
        )

    assert name == "op4"
    assert graph.name_to_op["op3"] is old_ops[3]
    assert GraphLowering.register_operation is upstream


def test_dedup_freed_name_is_not_reissued_during_spyre_compile():
    """A name freed by dedup_and_promote_constants must not be reissued.

    The sequence that triggers the bug:
    1. splice_while_loops shortens graph.operations (5 ops -> 3 ops).
       op3 and op4 are still live and still in name_to_op.
    2. _unique_operation_names is active for the whole compile.
    3. split_multi_ops registers a new op (gets op5); operations is now len 4.
    4. dedup_and_promote_constants removes one op from operations (len->3) and
       pops op3 from name_to_op entirely.
    5. _maybe_scratchpad_planning registers another op: len(operations)==3 so
       it tries op3 first, finds it not in name_to_op, and reissues it.
    """
    old_ops = [types.SimpleNamespace(operation_name=f"op{i}") for i in range(5)]
    graph = types.SimpleNamespace(
        # operations was shortened to 3 entries by splice_while_loops;
        # op3 and op4 are still live and in name_to_op.
        operations=[old_ops[0], old_ops[1], old_ops[2]],
        name_to_op={op.operation_name: op for op in old_ops},
        qualify_name=lambda name: name,
    )

    with _unique_operation_names():
        # Step 3: split_multi_ops registers a new op (op5); operations grows to 4.
        first = types.SimpleNamespace(operation_name=None)
        GraphLowering.register_operation(graph, first)
        assert first.operation_name == "op5"

        # Step 4: dedup removes one op from operations (back to 3) and pops op3.
        graph.operations.remove(old_ops[2])
        graph.name_to_op.pop("op3")

        # Step 5: scratchpad registers another op. len(operations)==3, so it
        # tries op3 first — which is no longer in name_to_op. Bug: reissues op3.
        inserted = types.SimpleNamespace(operation_name=None)
        name = GraphLowering.register_operation(graph, inserted)

    assert name == "op6", (
        f"expected op6 but got {name!r} (freed name 'op3' must not be reissued)"
    )


def test_replace_computed_buffer_body_preserves_body_origins():
    """A dataclass body rewrite must retain the FX provenance used by layouts."""

    def inner_fn(index):
        return index[0]

    old_data = Pointwise(
        device=torch.device("cpu"),
        dtype=torch.float32,
        inner_fn=inner_fn,
        ranges=[4],
    )
    old_origin = object()
    replacement_origin = object()
    old_data.origins.add(old_origin)
    new_data = dataclasses.replace(old_data, inner_fn=inner_fn)
    new_data.origins.add(replacement_origin)
    op = ComputedBuffer(
        name="buf0",
        layout=FixedLayout(torch.device("cpu"), torch.float32, [4], [1]),
        data=old_data,
    )
    op.operation_name = "op0"
    graph = types.SimpleNamespace(
        name_to_buffer={"buf0": op},
        name_to_op={"op0": op},
    )
    operations = [op]

    with V.set_graph_handler(graph):
        replacement = pass_utils.replace_computed_buffer_body(
            op,
            new_data,
            operations,
            pass_name="test",
        )

    assert set(replacement.data.origins) == {old_origin, replacement_origin}


def test_compute_restickify_target_layout_moves_to_existing_size1_dim():
    """Case (a): an existing size-1 host dim hosts the stick, no synthesis needed."""
    d1 = sympy.Symbol("d1")
    host_layout = FixedLayout(torch.device("spyre"), torch.float16, [1, 64], [64, 1])
    # Host coords: dim0 is the constant size-1 dim, dim1 varies with d1.
    ic = [sympy.S.Zero, d1]
    # Device layout with the stick currently on dim1 (idc[-1] == d1); the
    # outer dim's coordinate is the same constant as the host's size-1 dim.
    stl = SpyreTensorLayout([1, 64], [64, 1], torch.float16, [0, 1])
    idc = [sympy.S.Zero, d1]
    dep = MemoryDep("x", d1, (d1,), (64,))
    arg = PropArg(dep, host_layout, [stl])

    result = pass_utils.compute_restickify_target_layout(
        stl, host_layout, sympy.S.Zero, ic, idc, arg=arg
    )

    assert result is not None
    # The stick actually moved: the leading device dim goes from a size-1
    # placeholder (stl's old outer slot for the size-1 host dim) to the
    # elems-per-stick extent, reflecting the restickify onto that dim.
    assert stl.device_size[0] == 1
    assert result.device_size[0] == 64


def test_compute_restickify_target_layout_synthesizes_when_no_size1_dim_exists():
    """Case (b): no size-1 host dim exists, so the size-1 stick dim is synthetic."""
    d0, d1 = sympy.symbols("d0 d1", integer=True, nonnegative=True)
    dep = MemoryDep("x", d0 * 64 + d1, (d0, d1), (4, 64))
    host_layout = FixedLayout(torch.device("spyre"), torch.float16, [4, 64], [64, 1])
    stl = SpyreTensorLayout([4, 64], [64, 1], torch.float16, [0, 1])
    ic = pass_utils.host_coordinates(host_layout, dep, None)
    idc = pass_utils.device_coordinates(stl, dep, None)

    arg = PropArg(dep, host_layout, [stl])

    result = pass_utils.compute_restickify_target_layout(
        stl, host_layout, sympy.S.Zero, ic, idc, arg=arg
    )

    assert result is not None
    # One element per stick: the old stick's 64 elements become an outer dim
    # and the stick maps to no host stride.
    assert list(result.device_size) == [64, 4, 64]
    assert list(result.stride_map) == [1, 64, 0]


_FP16 = get_device_dtype(torch.float16)


def _stl(device_size, stride_map, valid_elements, ea=ElementArrangement.STANDARD):
    return SpyreTensorLayout(device_size, stride_map, _FP16, valid_elements, ea)


def test_forward_valid_elements_independent_groups():
    _ds = [8, 4, 64]
    stl = _stl(_ds, [256, 64, 1], {(0,): 8, (1, 2): 4})
    assert forward_valid_elements(stl) == {(0,): 8, (1, 2): 4}


def test_forward_valid_elements_padded_valid_count_unchanged():
    """Padded allocation (device_size[1]=512) does not affect stored valid count."""
    _ds = [1, 512, 64]
    stl = _stl(_ds, [2400, 1, 60], {(0,): 1, (1, 2): 40})
    assert forward_valid_elements(stl) == {(0,): 1, (1, 2): 40}


def test_reorder_valid_elements_swap_two_outer_dims():
    """new_order=[1,0,2]: group (1,2) moves to (0,2); group (0,) to (1,)."""
    _ds = [4, 8, 64]
    stl = _stl(_ds, [512, 64, 1], {(0,): 4, (1, 2): 8})
    assert reorder_valid_elements(stl, new_order=[1, 0, 2]) == {(1,): 4, (0, 2): 8}


def test_reorder_valid_elements_identity_permutation():
    _ds = [4, 8, 64]
    stl = _stl(_ds, [512, 64, 1], {(0,): 4, (1, 2): 8})
    assert reorder_valid_elements(stl, new_order=[0, 1, 2]) == {(0,): 4, (1, 2): 8}


def test_reorder_valid_elements_cyclic_rotation():
    """new_order=[1,2,0,3]: old dim 0→new 2, old 1→new 0, old dim (2,3)→new (1,3)."""
    _ds = [2, 3, 5, 64]
    stl = _stl(_ds, [960, 320, 64, 1], {(0,): 2, (1,): 3, (2, 3): 5})
    assert reorder_valid_elements(stl, new_order=[1, 2, 0, 3]) == {
        (2,): 2,
        (0,): 3,
        (1, 3): 5,
    }


def test_reorder_valid_elements_grouped_dims_remapped():
    """Multi-dim group (2,3): swap dims 0 and 1 → group stays (2,3), outer dims swap."""
    _ds = [2, 4, 3, 64]
    stl = _stl(_ds, [768, 192, 64, 1], {(0,): 2, (1,): 4, (2, 3): 3})
    assert reorder_valid_elements(stl, new_order=[1, 0, 2, 3]) == {
        (1,): 2,
        (0,): 4,
        (2, 3): 3,
    }


def test_prepend_dim_valid_elements_shifts_existing_indices():
    _ds = [4, 64]
    stl = _stl(_ds, [64, 1], {(0, 1): 4})
    assert prepend_dim_valid_elements(stl, new_dim_size=1) == {(0,): 1, (1, 2): 4}


def test_prepend_dim_valid_elements_grouped_dims_shift():
    """Multi-dim group (0,1) shifts to (1,2)."""
    _ds = [3, 64]
    stl = _stl(_ds, [64, 1], {(0, 1): 3})
    assert prepend_dim_valid_elements(stl, new_dim_size=1) == {(0,): 1, (1, 2): 3}


def test_prepend_dim_valid_elements_new_dim_size_eps():
    """Sparse expand: new outermost dim carries eps valid elements."""
    _ds = [4, 8, 64]
    stl = _stl(_ds, [512, 64, 1], {(0,): 4, (1, 2): 8})
    assert prepend_dim_valid_elements(stl, new_dim_size=2) == {
        (0,): 2,
        (1,): 4,
        (2, 3): 8,
    }


def test_prepend_dim_valid_elements_single_dim():
    _ds = [64]
    stl = _stl(_ds, [1], {(0,): 64})
    assert prepend_dim_valid_elements(stl, new_dim_size=1) == {(0,): 1, (1,): 64}


def test_restickify_valid_elements_basic_swap():
    """Stick moves from group (1,2) to group (0,): valid counts exchange."""
    _ds = [4, 8, 64]
    stl = _stl(_ds, [512, 64, 1], {(0,): 4, (1, 2): 8})
    result = restickify_valid_elements(
        stl,
        old_sd_outer_dim=1,
        old_sd_host_size=8,
        new_sd_outer_dim=0,
        new_sd_host_size=4,
    )
    assert result == {(0,): 8, (1, 2): 4}


def test_restickify_valid_elements_unrelated_dims_unchanged():
    """Dims not touching old/new stick groups are forwarded unchanged."""
    _ds = [2, 4, 8, 64]
    stl = _stl(_ds, [2048, 512, 64, 1], {(0,): 2, (1,): 4, (2, 3): 8})
    result = restickify_valid_elements(
        stl,
        old_sd_outer_dim=2,
        old_sd_host_size=8,
        new_sd_outer_dim=1,
        new_sd_host_size=4,
    )
    assert result == {(0,): 2, (1,): 8, (2, 3): 4}


def test_restickify_valid_elements_outermost_becomes_new_stick():
    """Stick moves to the outermost dim; the unrelated middle dim is unchanged."""
    _ds = [2, 4, 8, 64]
    stl = _stl(_ds, [2048, 512, 64, 1], {(0,): 2, (1,): 4, (2, 3): 8})
    result = restickify_valid_elements(
        stl,
        old_sd_outer_dim=2,
        old_sd_host_size=8,
        new_sd_outer_dim=0,
        new_sd_host_size=2,
    )
    assert result == {(0,): 8, (1,): 4, (2, 3): 2}


def test_restickify_valid_elements_preserves_all_keys():
    _ds = [3, 5, 7, 64]
    stl = _stl(_ds, [2240, 448, 64, 1], {(0,): 3, (1,): 5, (2, 3): 7})
    result = restickify_valid_elements(
        stl,
        old_sd_outer_dim=2,
        old_sd_host_size=7,
        new_sd_outer_dim=1,
        new_sd_host_size=5,
    )
    assert result == {(0,): 3, (1,): 7, (2, 3): 5}


def test_restickify_valid_elements_single_stick_fallback():
    """Single-stick fallback: size-1 outer dim must not steal the new stick count.

    src = SpyreTensorLayout([1, 32, 64], [2048, 64, 1], fp16, dim_order=[1, 0, 2])
    tgt = same with dim_order=[2, 0, 1]
    restickify_valid_elements(src, old_sd_outer_dim=0, old_sd_host_size=64,
                              new_sd_outer_dim=2, new_sd_host_size=32)
    must equal tgt.valid_elements, not give dim 0 a count of 32.
    """
    src = SpyreTensorLayout([1, 32, 64], [2048, 64, 1], torch.float16, [1, 0, 2])
    tgt = SpyreTensorLayout([1, 32, 64], [2048, 64, 1], torch.float16, [2, 0, 1])
    result = restickify_valid_elements(
        src,
        old_sd_outer_dim=0,
        old_sd_host_size=64,
        new_sd_outer_dim=2,
        new_sd_host_size=32,
    )
    assert result == tgt.valid_elements


def test_restickify_valid_elements_same_dim_returns_empty():
    """When old and new stick outer dims coincide, return an empty map."""
    stl = _stl([4, 8, 64], [512, 64, 1], {(0,): 4, (1, 2): 8})
    result = restickify_valid_elements(
        stl,
        old_sd_outer_dim=1,
        old_sd_host_size=8,
        new_sd_outer_dim=1,
        new_sd_host_size=8,
    )
    assert result == {}


def test_restickify_valid_elements_oracle_transpose():
    """Ordinary transpose matches postmath's oracle check.

    src = SpyreTensorLayout([2, 256, 128], [32768, 128, 1], fp16, dim_order=[0, 1, 2])
    tgt = same with dim_order=[0, 2, 1]
    restickify_valid_elements(src, 1, 128, 0, 256) == tgt.valid_elements
    """
    src = SpyreTensorLayout([2, 256, 128], [32768, 128, 1], torch.float16, [0, 1, 2])
    tgt = SpyreTensorLayout([2, 256, 128], [32768, 128, 1], torch.float16, [0, 2, 1])
    result = restickify_valid_elements(
        src,
        old_sd_outer_dim=1,
        old_sd_host_size=128,
        new_sd_outer_dim=0,
        new_sd_host_size=256,
    )
    assert result == tgt.valid_elements


def test_compact_broadcast_device_dims_caps_valid_elements():
    """Broadcast dim shrunk to size 1: its valid_elements count must be capped to 1.

    SpyreTensorLayout([8, 100], [0, 1], fp16, [0, 1]) has device_size=[2, 8, 64],
    stride_map=[64, 0, 1], valid_elements={(0, 2): 100, (1,): 8}.
    After compaction dim 1 is size 1, so its count must become 1, not 8.
    """
    stl = SpyreTensorLayout([8, 100], [0, 1], torch.float16, [0, 1])
    result = _compact_broadcast_device_dims(stl)
    assert result.device_size[1] == 1, "broadcast dim should be collapsed to 1"
    assert result.valid_elements[(1,)] == 1, (
        "collapsed broadcast dim count must be 1, not the original 8"
    )


def test_compact_broadcast_device_dims_no_broadcast_unchanged():
    """Non-broadcast STL: _compact_broadcast_device_dims returns it unchanged."""
    stl = SpyreTensorLayout([4, 8, 64], [512, 64, 1], torch.float16, [0, 1, 2])
    result = _compact_broadcast_device_dims(stl)
    assert result is stl, "no-broadcast STL should be returned as-is"


def test_collapse_valid_elements_basic():
    """Two dims collapse into one; renumbering shifts the stick group."""
    _ds = [2, 4, 8, 64]
    stl = _stl(_ds, [2048, 512, 64, 1], {(0,): 2, (1,): 4, (2, 3): 8})
    result = collapse_valid_elements(stl, outer_dims=[0, 1], keep=0)
    # old dims 0 and 1 merge into new dim 0 (size 2*4=8); old dims 2,3 → 1,2.
    assert result == {(0,): 2 * 4, (1, 2): 8}


def test_collapse_valid_elements_renumbers_stick_group():
    """Stick group indices shift down when intermediate dims are removed."""
    _ds = [2, 3, 5, 64]
    stl = _stl(_ds, [960, 320, 64, 1], {(0,): 2, (1,): 3, (2, 3): 5})
    result = collapse_valid_elements(stl, outer_dims=[0, 1], keep=0)
    # old dim 0 and 1 → new dim 0; old dim 2 → new dim 1; old stick 3 → new dim 2.
    assert result == {(0,): 2 * 3, (1, 2): 5}


def test_collapse_valid_elements_unrelated_dim_preserved():
    """A dim not in outer_dims but between them gets renumbered correctly."""
    _ds = [2, 5, 3, 8, 64]
    stl = _stl(
        _ds,
        [5 * 3 * 8 * 64, 3 * 8 * 64, 8 * 64, 64, 1],
        {(0,): 2, (1,): 5, (2,): 3, (3, 4): 8},
    )
    # Collapse dims 0 and 2 into dim 0 (keep=0); dim 1 and dims 3,4 renumber.
    result = collapse_valid_elements(stl, outer_dims=[0, 2], keep=0)
    # remove={2}; dims 0,2 merge → new (0,) val=6; (1,)→(1,); (3,4)→(2,3).
    assert result == {(0,): 2 * 3, (1,): 5, (2, 3): 8}


# Propagation through compiled ops: send tensors to device, compile the op,
# check that the output tensor's valid_elements match the input's.


def _to_spyre(t: torch.Tensor) -> torch.Tensor:
    return t.to(DEVICE)


def test_compiled_relu_output_valid_elements_match_input():
    """Compiled relu (stick-aligned input): output valid_elements == input."""
    x_dev = _to_spyre(torch.randn(40, 128, dtype=torch.float16))
    inp_ve = x_dev.device_tensor_layout().valid_elements

    out = torch.compile(torch.relu)(x_dev)

    assert out.device_tensor_layout().valid_elements == inp_ve


def test_compiled_relu_padded_output_valid_elements_match_input():
    """Compiled relu (non-stick-aligned: 60 < 64): output valid_elements == input."""
    # [40, 60]: last dim 60 is not a multiple of 64, so the stick is partially filled.
    x_dev = _to_spyre(torch.randn(40, 60, dtype=torch.float16))
    inp_ve = x_dev.device_tensor_layout().valid_elements

    out = torch.compile(torch.relu)(x_dev)

    assert out.device_tensor_layout().valid_elements == inp_ve


def test_compiled_add_output_valid_elements_match_input():
    """Compiled add (stick-aligned inputs): output valid_elements == input."""
    a_dev = _to_spyre(torch.randn(40, 128, dtype=torch.float16))
    b_dev = _to_spyre(torch.randn(40, 128, dtype=torch.float16))
    inp_ve = a_dev.device_tensor_layout().valid_elements

    out = torch.compile(torch.add)(a_dev, b_dev)

    assert out.device_tensor_layout().valid_elements == inp_ve


def test_compiled_add_padded_output_valid_elements_match_input():
    """Compiled add (non-stick-aligned: 60 < 64): output valid_elements == input."""
    a_dev = _to_spyre(torch.randn(40, 60, dtype=torch.float16))
    b_dev = _to_spyre(torch.randn(40, 60, dtype=torch.float16))
    inp_ve = a_dev.device_tensor_layout().valid_elements

    out = torch.compile(torch.add)(a_dev, b_dev)

    assert out.device_tensor_layout().valid_elements == inp_ve


def test_compiled_transpose_restickify_valid_elements():
    """Transpose moving the stick dim triggers restickify; output valid_elements
    must reflect the new stick host size.

    Input:  [2, 256, 128] fp16 — stick on H=128 (last host dim).
    After transpose(1, 2): [2, 128, 256] — stick now covers S=256.
    Output stick group valid count must be S=256, not H=128.
    """
    B, S, H = 2, 256, 128
    x_dev = _to_spyre(torch.randn(B, S, H, dtype=torch.float16))

    out = torch.compile(lambda x: x.transpose(1, 2).clone())(x_dev)

    out_stl = out.device_tensor_layout()
    stick_dim = len(out_stl.device_size) - 1
    stick_key = next(k for k in out_stl.valid_elements if stick_dim in k)
    assert out_stl.valid_elements[stick_key] == S


def test_compiled_transpose_restickify_padded_valid_elements():
    """Same as above with a non-stick-aligned S=60; stick group valid count must
    be 60, not the padded device size of 64.

    Input:  [2, 60, 128] fp16 — stick on H=128.
    After transpose(1, 2): [2, 128, 60] — stick now covers S=60.
    """
    B, S, H = 2, 60, 128
    x_dev = _to_spyre(torch.randn(B, S, H, dtype=torch.float16))

    out = torch.compile(lambda x: x.transpose(1, 2).clone())(x_dev)

    out_stl = out.device_tensor_layout()
    stick_dim = len(out_stl.device_size) - 1
    stick_key = next(k for k in out_stl.valid_elements if stick_dim in k)
    assert out_stl.valid_elements[stick_key] == S


def test_compute_size1_restickify_layout_indirect_access():
    """Indirect-access tensors (x[i]) must not return None from compute_size1_restickify_layout.

    The gather index ``tmp0`` is an indirect symbol — absent from dep.ranges —
    so the old matching_dim path returned None, breaking indirect-access ops.
    _host_size_stride_for_expr handles this via the is_indirect fast path.
    """
    tmp0 = sympy.Symbol("tmp0", nonnegative=True, integer=True)
    stick_size = 64

    # 1-D host tensor with 512 fp16 elements (8 sticks of 64).
    host_layout = FixedLayout(torch.device("spyre"), torch.float16, [512], [1])
    # dep.ranges is empty: tmp0 is an indirect symbol, not a loop variable.
    dep = MemoryDep("x", tmp0, (), ())
    # 512 elements as 8 sticks of 64: device [8, 64].
    stl = SpyreTensorLayout([512], torch.float16)
    # Host coordinate for the single dim is the indirect symbol itself.
    ic = [tmp0]
    # Device coords: outer = which stick, inner = position within stick.
    idc = [FloorDiv(tmp0, stick_size), ModularIndexing(tmp0, 1, stick_size)]
    arg = PropArg(dep, host_layout, [stl])

    result = pass_utils.compute_size1_restickify_layout(
        stl, host_layout, ic, idc, arg=arg
    )

    # Must not return None: the indirect symbol is a valid dimension, not broadcast.
    assert result is not None
    # The old stick's 512 host elements stay on dim 0 and the one-element stick
    # maps to no host stride.
    assert list(result.device_size) == [512, 64]
    assert list(result.stride_map) == [1, 0]


def test_stick_dims_is_last_dim_for_padded_2d_host_tensor():
    # The constructor pads a [4, 64] tensor to [1, 4, 64]: stick is the last dim.
    stl = SpyreTensorLayout([4, 64], torch.float16)
    assert list(stl.device_size) == [1, 4, 64]
    assert pass_utils.stick_dims(stl) == [2]


def test_stick_dims_for_host_qfp8wt_layout_is_single_stick():
    # The host-shape constructor does not expand QFP8WT: its device shape is a
    # single 128-element stick. The [2, 64] split is applied in spyre_mem.cpp.
    stl = SpyreTensorLayout(
        [256, 128], [128, 1], torch.float8_e4m3fn, [0, 1], ElementArrangement.QFP8WT
    )
    assert list(stl.device_size) == [1, 256, 128]
    assert pass_utils.stick_dims(stl) == [2]


def test_device_coordinates_returns_stick_coord_at_stick_dim():
    d0, d1 = sympy.symbols("d0 d1", integer=True, nonnegative=True)
    stl = SpyreTensorLayout([4, 64], [64, 1], torch.float16, [0, 1])
    dep = MemoryDep("x", d0 * 64 + d1, (d0, d1), (4, 64))
    coords = pass_utils.device_coordinates(stl, dep, None)
    assert coords[2] == d1


def test_device_coordinates_rejects_unsupported_stick_expr():
    d0, d1 = sympy.symbols("d0 d1", integer=True, nonnegative=True)
    stl = SpyreTensorLayout([4, 64], [64, 1], torch.float16, [0, 1])
    dep = MemoryDep("x", d0 * 64 + d1 * 2, (d0, d1), (4, 32))
    with pytest.raises(pass_utils.Unsupported, match="Unexpected stick expression"):
        pass_utils.device_coordinates(stl, dep, None)
    assert pass_utils.try_device_coordinates(stl, dep, None) is None


def test_stick_dims_ignores_size_one_dim_below_stick_size():
    # Device [2, 1, 32] fp16: dim 1 has size 1 and stride 32, which is below the
    # 64-element stick. Size-one dims are never sticks, so dim 1 is skipped; dims
    # 0 and 2 hold the full stick (2 * 32 = 64).
    stl = _stl([2, 1, 32], [32, 32, 1], {(0, 2): 64})
    assert pass_utils.stick_dims(stl) == [0, 2]


def _qfp8wt_layout(k, n):
    # Hand-built 2D-stick layout of a row-major [K, N] fp8 weight: device
    # [N/64, K/2, 64, 2]; the 64-wide dim walks N (stride 1), the 2-wide dim K
    # (stride N). The 2D stick is the last two device dims.
    return SpyreTensorLayout(
        [n // 64, k // 2, 64, 2],
        [64, 2 * n, 1, n],
        get_device_dtype(torch.float8_e4m3fn),
        {(0, 2): n, (1, 3): k},
        ElementArrangement.QFP8WT,
    )


def test_stick_dims_returns_both_dims_of_qfp8wt_stick():
    stl = _qfp8wt_layout(256, 128)
    assert list(stl.device_size) == [2, 128, 64, 2]
    assert stl.elems_per_stick() == 128
    assert pass_utils.stick_dims(stl) == [2, 3]


def test_device_coordinates_accepts_qfp8wt_two_dim_stick():
    # The QFP8WT stick spans two device dims, each driven by its own variable:
    # N -> the 64-wide dim (Mod(n, 64)), K -> the 2-wide dim (Mod(k, 2)).
    k, n = sympy.symbols("k n", integer=True, nonnegative=True)
    stl = _qfp8wt_layout(256, 128)
    dep = MemoryDep("x", k * 128 + n, (k, n), (256, 128))
    coords = pass_utils.device_coordinates(stl, dep, None)
    assert coords[2] == sympy.Mod(n, 64)
    assert coords[3] == sympy.Mod(k, 2)


def test_stick_dims_rejects_stride_not_dividing_eps():
    # Stride 12 on dim 0 does not divide the 64-element stick.
    stl = _stl([4, 3, 4], [12, 4, 1], {(0,): 4, (1,): 3, (2,): 4})
    with pytest.raises(pass_utils.Unsupported, match="does not divide"):
        pass_utils.stick_dims(stl)


def test_stick_dims_rejects_stick_not_covering_eps():
    # Device [2, 16] fp16: the stick dims hold 32 elements, not a full 64.
    stl = _stl([2, 16], [16, 1], {(0,): 2, (1,): 16})
    with pytest.raises(pass_utils.Unsupported, match="expected a full stick"):
        pass_utils.stick_dims(stl)


def test_device_coordinates_rejects_qfp8wt_wrong_modulus_on_two_wide_dim():
    # Index k*64 + n over [256, 128] gives the 2-wide dim floor(Mod(k, 4) / 2),
    # not Mod(k, 2), so the stick check rejects it.
    k, n = sympy.symbols("k n", integer=True, nonnegative=True)
    stl = _qfp8wt_layout(256, 128)
    dep = MemoryDep("x", k * 64 + n, (k, n), (256, 128))
    with pytest.raises(pass_utils.Unsupported, match="Unexpected stick expression"):
        pass_utils.device_coordinates(stl, dep, None)
    assert pass_utils.try_device_coordinates(stl, dep, None) is None


def test_device_coordinates_rejects_qfp8wt_scaled_coord_on_64_wide_dim():
    # Index k*128 + 2*n over [256, 64] gives the 64-wide dim 2*Mod(n, 32), not
    # Mod(n, 64), so the stick check rejects it.
    k, n = sympy.symbols("k n", integer=True, nonnegative=True)
    stl = _qfp8wt_layout(256, 128)
    dep = MemoryDep("x", k * 128 + 2 * n, (k, n), (256, 64))
    with pytest.raises(pass_utils.Unsupported, match="Unexpected stick expression"):
        pass_utils.device_coordinates(stl, dep, None)
    assert pass_utils.try_device_coordinates(stl, dep, None) is None


def test_device_coordinates_accepts_qfp8wt_non_square_stick():
    # K=512, N=256 expands to [256, 4, 2, 64]: the stick coordinates are
    # Mod(k, 2) and Mod(n, 64), and the outer coordinates are floor(k/2), floor(n/64).
    k, n = sympy.symbols("k n", integer=True, nonnegative=True)
    stl = _qfp8wt_layout(512, 256)
    assert list(stl.device_size) == [4, 256, 64, 2]
    dep = MemoryDep("x", k * 256 + n, (k, n), (512, 256))
    coords = pass_utils.device_coordinates(stl, dep, None)
    assert coords[0] == sympy.floor(n / 64)
    assert coords[1] == sympy.floor(k / 2)
    assert coords[2] == sympy.Mod(n, 64)
    assert coords[3] == sympy.Mod(k, 2)


def test_stick_dims_for_standard_layout_split_across_two_dims():
    # Device [4, 2, 32] with stride [64, 32, 1]: the 2 and 32 dims hold the
    # 64-element fp16 stick, while the outermost dim has size 4 and stride 64.
    stl = _stl([4, 2, 32], [64, 32, 1], {(0,): 4, (1, 2): 64})
    assert list(stl.device_size) == [4, 2, 32]
    assert stl.elems_per_stick() == 64
    assert pass_utils.stick_dims(stl) == [1, 2]


def test_device_coordinates_without_stick_check_skips_qfp8wt_rejection():
    # Same wrong-modulus index as the two-wide-dim case: with the check disabled
    # the coordinates are returned rather than raising.
    k, n = sympy.symbols("k n", integer=True, nonnegative=True)
    stl = _qfp8wt_layout(256, 128)
    dep = MemoryDep("x", k * 64 + n, (k, n), (256, 128))
    coords = pass_utils.device_coordinates(stl, dep, None, check_stick_expr=False)
    assert len(coords) == 4
    assert coords[3] == sympy.floor(sympy.Mod(k, 4) / 2)


def test_stick_dims_is_empty_when_no_dim_is_below_stick_size():
    # Device [1, 1] has no size > 1 dim, so there is no stick dimension.
    stl = _stl([1, 1], [-1, -1], {(0, 1): 1})
    assert pass_utils.stick_dims(stl) == []


def test_align_tensors_keeps_qfp8wt_two_dim_stick_unsplit():
    # QFP8WT weight [N/64, K/2, 64, 2]: the stick is the trailing dims [64, 2],
    # carrying Mod(n, 64) and Mod(k, 2). align_tensors must keep that run
    # unsplit and leave the device size and coordinates of the stick intact.
    k, n = sympy.symbols("k n")
    iteration_space = {k: (sympy.Integer(8), 1), n: (sympy.Integer(128), 1)}
    tensor = {
        "size": [
            sympy.Integer(2),
            sympy.Integer(4),
            sympy.Integer(64),
            sympy.Integer(2),
        ],
        "coordinates": [
            sympy.floor(n / 64),
            sympy.floor(k / 2),
            sympy.Mod(n, 64),
            sympy.Mod(k, 2),
        ],
        # fp8 stick: 128 bytes = 128 elements, i.e. [64, 2].
        "elems_per_stick": 128,
    }
    _, tensors, _ = align_tensors(iteration_space, [tensor])
    (aligned,) = tensors
    # The stick run is the last two device dims: size 64 then 2, unsplit.
    assert aligned["size"][-2:] == [64, 2]
    assert aligned["coordinates"][-2:] == [sympy.Mod(n, 64), sympy.Mod(k, 2)]


# ---------------------------------------------------------------------------
# stick_dims_from_size
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "device_size, elems_per_stick, expected",
    [
        ([1, 4, 64], 64, [2]),  # standard: one stick dim
        ([2, 128, 64, 2], 128, [2, 3]),  # QFP8WT: the [64, 2] stick
        ([2, 1, 32], 64, [0, 2]),  # a size-1 dim is never a stick dim
        ([64], 64, [0]),
    ],
)
def test_stick_dims_from_size_valid(device_size, elems_per_stick, expected):
    assert views.stick_dims_from_size(device_size, elems_per_stick) == expected


@pytest.mark.parametrize(
    "device_size",
    [
        [2, 16],  # 2 * 16 != 64: not a full stick
        [4, 3, 4],  # 3 * 4 * 4 != 64 and the strides do not divide 64
    ],
)
def test_validate_stick_dims_rejects_malformed(device_size):
    # One behavior: a malformed stick is rejected, never read as a single stick.
    with pytest.raises(pass_utils.Unsupported):
        views.validate_stick_dims(device_size, 64)


def test_stick_dims_from_size_all_size_one_has_no_stick_dim():
    assert views.stick_dims_from_size([1, 1], 64) == []


def test_stick_dims_from_size_empty():
    assert views.stick_dims_from_size([], 64) == []


# ---------------------------------------------------------------------------
# stick_compatible
# ---------------------------------------------------------------------------

_m, _n, _k = sympy.symbols("m n k", integer=True, nonnegative=True)
_ZERO = sympy.S.Zero


def _fp16_stl():
    # device [1, 4, 64]: one stick dim (the last)
    return SpyreTensorLayout([4, 64], [64, 1], torch.float16, [0, 1])


def test_stick_compatible_no_rule_only_counts_stick_vars():
    stl = _fp16_stl()
    # Two different stick vars across single-stick tensors exceed one variable.
    assert not pass_utils.stick_compatible(
        [[_ZERO, _m, _n], [_ZERO, _n, _m]], [stl, stl]
    )
    assert pass_utils.stick_compatible([[_ZERO, _m, _n], [_ZERO, _k, _n]], [stl, stl])


def test_stick_compatible_no_rule_stick_var_may_not_index_other_rows():
    # The original disjointness rule: tensor 1's stick var n
    # indexes tensor 0's rows, so the two cannot share a stick.
    stl = _fp16_stl()
    assert not pass_utils.stick_compatible(
        [[_ZERO, _n, _m], [_ZERO, _k, _n]], [stl, stl]
    )
    # A tensor's own stick variable never counts against it.
    assert pass_utils.stick_compatible([[_ZERO, _m, _n], [_ZERO, _m, _n]], [stl, stl])


def test_stick_compatible_allows_one_variable_per_stick_dim():
    # A two-dim stick [.., 64, 2] has two stick variables; together with a
    # single-stick tensor the count stays within the largest stick-dim count.
    fp16 = _fp16_stl()
    w_stl = _qfp8wt_layout(256, 128)
    assert pass_utils.stick_compatible(
        [[_ZERO, _m, _k], [_ZERO, _ZERO, _n, _k]], [fp16, w_stl]
    )
    # Three distinct stick variables exceed the two stick dims.
    assert not pass_utils.stick_compatible(
        [[_ZERO, _m, _k], [_ZERO, _ZERO, _n, _m]], [fp16, w_stl]
    )
    # The disjointness check still applies: k may not index x's rows.
    assert not pass_utils.stick_compatible(
        [[_ZERO, _k, _n], [_ZERO, _ZERO, _n, _k]], [fp16, w_stl]
    )


# --- Counted-loop trips that start mid-stick (#6898) ------------------------

_TRIP_D0, _TRIP_D1 = sympy.symbols("d0 d1", integer=True, nonnegative=True)
_TRIP_U0 = sympy.Symbol("u0", integer=True, nonnegative=True)


def _stacked_tile(tile, dtype):
    """The layout of one 1-D tile and the stacked write ``d0 + tile*u0``."""
    stl = SpyreTensorLayout([tile], dtype)
    dep = MemoryDep("buf", _TRIP_D0 + tile * _TRIP_U0, (_TRIP_D0,), (tile,))
    return stl, dep


@pytest.mark.parametrize(
    "tile, dtype, misaligned",
    [
        # Whole sticks: every trip starts on a stick boundary.
        (64, torch.float16, False),
        (128, torch.float16, False),
        (32, torch.float32, False),
        # One stick split evenly: no trip crosses a stick boundary. The tile's
        # layout is [1, 64] with stride 32 or 16 on its size-1 row.
        (32, torch.float16, False),
        (16, torch.float16, False),
        (16, torch.float32, False),
        # Neither: trips start mid-stick, the shapes of issue #6898.
        (96, torch.float16, True),
        (400, torch.float16, True),
        (80, torch.float32, True),
        # Narrower than a stick but not dividing it: the tile's layout is
        # [1, 64], its stick dim takes the whole advance, and 48 lands inside
        # a stick.
        (48, torch.float16, True),
    ],
)
def test_trip_advance_misaligned_stacked_tile(tile, dtype, misaligned):
    stl, dep = _stacked_tile(tile, dtype)
    expected = _TRIP_U0 if misaligned else None
    assert pass_utils.trip_advance_misaligned(stl, dep) == expected


def test_trip_advance_misaligned_skips_duplicate_size1_split():
    """A size-1 split that shares a walking dim's stride takes no step.

    Sixteen rows of six per trip advance 96 elements, a whole number of rows.
    The layout ``[1, 128, 64]`` with stride map ``[6, 6, 1]`` has a size-1 dim
    with the row stride; counting it as a whole stick would split the advance
    as 64 + 5 * 6 + 2 and place the trip mid-stick.
    """
    stl = SpyreTensorLayout([128, 6], [6, 1], torch.float16, [0, 1])
    assert list(stl.device_size) == [1, 128, 64]
    assert list(stl.stride_map) == [6, 6, 1]
    dep = MemoryDep(
        "x", 6 * _TRIP_D0 + _TRIP_D1 + 96 * _TRIP_U0, (_TRIP_D0, _TRIP_D1), (16, 6)
    )
    assert pass_utils.trip_advance_misaligned(stl, dep) is None


def test_trip_advance_misaligned_ignores_a_wide_size1_dim():
    """A size-1 dim never advances, however wide its recorded stride.

    The restickified rhs of a batched ``a @ b.T`` over a declared batch:
    ``[64, 1, 416, 64]`` with stride map ``[1, 4096, 3072, 64]``, whose size-1
    dim is wider than the batch dim. Twenty-six batches a trip are a whole
    number of batches; splitting 4096 off first would leave 32 elements inside
    a stick. Twenty-four rows along the stick dim do start mid-stick.
    """
    d2, d3 = sympy.symbols("d2 d3", integer=True, nonnegative=True)
    stl = SpyreTensorLayout(
        [64, 1, 416, 64],
        [1, 4096, 3072, 64],
        _FP16,
        {(0,): 64, (2,): 416, (1, 3): 48},
        ElementArrangement.STANDARD,
    )
    base = 3072 * _TRIP_D0 + 64 * d2 + d3
    batches = MemoryDep("w", base + 79872 * _TRIP_U0, (_TRIP_D0, d2, d3), (26, 48, 64))
    rows = MemoryDep("w", base + 1536 * _TRIP_U0, (_TRIP_D0, d2, d3), (26, 24, 64))
    assert pass_utils.trip_advance_misaligned(stl, batches) is None
    assert pass_utils.trip_advance_misaligned(stl, rows) == _TRIP_U0


def test_trip_advance_misaligned_relocated_stick_is_aligned():
    """Tiled along the stick dim, the trip starts mid-stick; with the stick
    moved to the other dim, which the trip leaves alone, it does not."""
    dep = MemoryDep(
        "x", 576 * _TRIP_D0 + _TRIP_D1 + 96 * _TRIP_U0, (_TRIP_D0, _TRIP_D1), (6, 96)
    )
    on_tiled = SpyreTensorLayout([6, 96], [576, 1], torch.float16, [0, 1])
    relocated = SpyreTensorLayout([6, 96], [576, 1], torch.float16, [1, 0])
    assert pass_utils.trip_advance_misaligned(on_tiled, dep) == _TRIP_U0
    assert pass_utils.trip_advance_misaligned(relocated, dep) is None


def test_trip_advance_misaligned_sparse_layout_is_aligned():
    """One stick per element: any element offset starts a stick."""
    host = FixedLayout(torch.device("cpu"), torch.float16, [576], [1])
    stl = pass_utils.sparse_stl_from_host(host)
    _, dep = _stacked_tile(96, torch.float16)
    assert pass_utils.trip_advance_misaligned(stl, dep) is None


def test_trip_advance_misaligned_leaves_other_accesses_alone():
    """No trip var, or a trip zero already at an offset (owned by the existing
    offset handling), is not judged."""
    stl = SpyreTensorLayout([96], torch.float16)
    plain = MemoryDep("x", _TRIP_D0 + 96, (_TRIP_D0,), (96,))
    offset = MemoryDep("x", _TRIP_D0 + 32 + 96 * _TRIP_U0, (_TRIP_D0,), (96,))
    assert pass_utils.trip_vars(plain) == []
    assert pass_utils.trip_advance_misaligned(stl, plain) is None
    assert pass_utils.trip_advance_misaligned(stl, offset) is None


def test_trip_advanced_index_pins_the_other_trip_vars():
    u1 = sympy.Symbol("u1", integer=True, nonnegative=True)
    index = _TRIP_D0 + 96 * _TRIP_U0 + 1024 * u1
    advanced = pass_utils.trip_advanced_index(index, _TRIP_U0, [_TRIP_U0, u1])
    assert advanced == _TRIP_D0 + 96


def test_device_coordinates_refuses_a_trip_that_starts_mid_stick():
    stl, dep = _stacked_tile(96, torch.float16)
    with pytest.raises(Unsupported, match="start mid-stick"):
        pass_utils.device_coordinates(stl, dep, None)
    coords = pass_utils.device_coordinates(stl, dep, None, check_trip_advance=False)
    assert coords[-1] == sympy.Mod(_TRIP_D0, 64)
