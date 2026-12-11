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

import functools
import textwrap
from typing import Optional

import sympy
import torch
from torch._inductor.codegen.wrapper import (
    BufferLike,
    PythonWrapperCodegen,
    SubgraphPythonWrapperCodegen,
)
from torch._inductor import config, ir
from torch._dynamo.utils import counters
from torch._inductor.ir import GraphPartitionSignature
from torch._inductor.virtualized import V
from torch._inductor.sizevars import SizeVarAllocator

from . import config as spyre_config
from .device_agnostic import DEVICE_VAR, HEADER_LINE, device_expr
from .errors import Unsupported
from .ir import FixedTiledLayout
from .reserved_dims_contract import output_reserved_dims
from .sharded_hbm import placement_of

# The wrapper header imports that the generated async_compile.sdsc(...) /
# .ktir(...) kernel definitions evaluate their OpSpec source text against.
SPYRE_WRAPPER_IMPORTS = """
                from torch_spyre._inductor.op_spec import wrapper_sympify as sympify
                from torch_spyre._inductor.op_spec import TensorArg, TensorWorkDivision, OpSpec, UnimplementedOp, LoopSpec, CountSource, spyre_constant_tensor, spyre_arange_tensor, IndirectAccess, DebugHandle, SourceLoc, ProvenanceTransform
                from torch_spyre.execution.async_compile import SpyreAsyncCompile
                from torch_spyre._C import DataFormats, ElementArrangement, SpyreTensorLayout, spyre_empty_with_layout, set_spyre_tensor_layout, _spyre_empty_sharded
                import subprocess
                from torch_spyre.ops.eager import _run_compiled_fallback
            """


@functools.lru_cache(maxsize=1)
def _wrapper_import_namespace() -> dict:
    namespace: dict = {}
    exec(textwrap.dedent(SPYRE_WRAPPER_IMPORTS), namespace)
    return namespace


def spec_eval_namespace() -> dict:
    """Return a namespace in which OpSpec source text emitted by
    ``SpyreKernel.codegen_kernel`` evaluates to the same objects as in the
    generated wrapper module (same names from SPYRE_WRAPPER_IMPORTS).

    The imports run once per process; each call returns a fresh copy, so a
    caller may add names to it."""
    return dict(_wrapper_import_namespace())


class _SpyreWrapperCodegenMixin(PythonWrapperCodegen):
    """Spyre wrapper-codegen behavior shared by the top-level graph wrapper and
    the invoke_subgraph wrapper.

    These overrides are about *how a Spyre buffer/op is emitted* (device-layout
    allocation, HBM-pool reuse/free, constant-tensor fallback). They are
    graph-role-agnostic, so both the parent graph and a nested_compile_region
    subgraph need them. Role-specific behavior (header emission, benchmark
    harness, launcher naming) is NOT here — it stays on the concrete wrapper
    classes, so a subgraph keeps the stock ``write_header = pass`` and does not
    double-emit imports.
    """

    def val_to_arg_str(self, s, type_=None):
        # An aten fallback's device= argument would otherwise render as repr(device).
        if isinstance(s, torch.device) and device_expr(s) == DEVICE_VAR:
            return DEVICE_VAR
        return super().val_to_arg_str(s, type_)

    def _patch_sizevars(self) -> None:
        # Spyre device layout is not fully visible to Inductor, so its loop
        # simplification would be wrong (see noop_simplify_loops_impl). Applied
        # per GraphLowering, so the subgraph's own sizevars is patched too.
        V.graph.sizevars._simplify_loops_impl = noop_simplify_loops_impl.__get__(
            V.graph.sizevars, SizeVarAllocator
        )

    def make_buffer_allocation(self, buffer: BufferLike):
        layout = buffer.get_layout()
        if not isinstance(layout, FixedTiledLayout):
            return super().make_buffer_allocation(buffer)

        name = buffer.get_name()
        codegen_shape_tuple = self.codegen_python_shape_tuple(tuple(layout.size))
        codegen_stride_tuple = self.codegen_python_shape_tuple(tuple(layout.stride))

        placement = placement_of(name)
        if placement is not None:
            # Output of a non-unified kernel: shard c lands in chunk c.
            return (
                f"{name} = _spyre_empty_sharded("
                f"list({codegen_shape_tuple}), {layout.dtype}, "
                f"{placement.shard_dim}, {placement.num_shards})"
            )

        out = (
            f"{name} = spyre_empty_with_layout("
            f"{codegen_shape_tuple}, "
            f"{codegen_stride_tuple}, "
            f"{layout.dtype}, "
            f"{layout.device_layout!r}, "
            f"device={device_expr(layout.device)}"
        )

        # Cross-kernel contract: a graph output that feeds another compiled
        # region carries its (min, max, granularity) so that region can read it.
        if name in V.graph.get_output_names():
            reserved = output_reserved_dims(V.graph, tuple(layout.size))
            if reserved:
                out += f", reserved_dims={reserved!r}"

        return out + ")"

    def generate_const_tensor_fallback(self, node):
        value = node.constant_args[0]
        dtype = node.layout.dtype
        device = device_expr(node.layout.device, quote='"')
        self.writeline(
            f"{node.get_name()} = spyre_constant_tensor({value}, {device}, {dtype})"
        )

    def generate_arange_tensor_fallback(self, node):
        length, column = node.constant_args
        dtype = node.layout.dtype
        device = device_expr(node.layout.device, quote='"')
        self.writeline(
            f"{node.get_name()} = spyre_arange_tensor({length}, "
            f"{device}, {dtype}, column={column})"
        )

    def _generate_extern_kernel_alloc_helper(self, extern_kernel, args):
        """Mark calls whose eager result is consumed inside this graph.

        Spyre eager kernels normally preserve their actual device layout at an
        eager boundary.  A ``FallbackKernel`` output, however, is assigned a
        canonical layout by Inductor before the runtime eager call occurs.  The
        marker lets the eager dispatcher normalize only this in-graph case.
        """
        if not isinstance(extern_kernel, ir.FallbackKernel):
            return super()._generate_extern_kernel_alloc_helper(extern_kernel, args)

        no_return = isinstance(extern_kernel.layout, ir.NoneLayout)
        output_name = extern_kernel.get_name()
        origin_node = extern_kernel.get_origin_node()
        kernel_name = extern_kernel.get_kernel_name()
        ending = self.ending
        if config.memory_planning and "view_as_complex" in kernel_name:
            ending = f".clone(){ending}"

        comma = ", " if args else ""
        call = f"_run_compiled_fallback({kernel_name}{comma}{', '.join(args)}){ending}"
        if no_return:
            self.writeline(f"{self.declare}{call}")
        else:
            self.writeline(f"{self.declare}{output_name} = {call}")
            if (
                self.supports_intermediate_hooks
                and config.generate_intermediate_hooks
                and origin_node is not None
            ):
                counters["inductor"]["intermediate_hooks"] += 1
                self.writeline(
                    f"run_intermediate_hooks({origin_node.name!r}, {output_name})"
                )

    def generate_fallback_kernel_with_runtime_lookup(
        self,
        buf_name,
        python_kernel_name,
        get_args,
        op_overload,
        raw_args,
        outputs,
    ) -> None:
        """Apply the same marker to runtime-looked-up fallback overloads."""
        args = list(get_args())
        comma = ", " if args else ""
        self.writeline(
            f"{buf_name} = _run_compiled_fallback("
            f"{python_kernel_name}{comma}{', '.join(args)})"
        )

    def _is_hbm_pool_buffer(self, buffer: BufferLike) -> bool:
        layout = buffer.get_layout()
        return isinstance(layout, FixedTiledLayout) and "hbm_pool" in layout.allocation

    def codegen_free_buffer(self, buffer: BufferLike) -> None:
        if not self._is_hbm_pool_buffer(buffer):
            super().codegen_free_buffer(buffer)

    def make_buffer_reuse(self, old: BufferLike, new: BufferLike, delete_old: bool):
        assert old.get_dtype() == new.get_dtype()
        old_name = old.get_name()
        new_name = new.get_name()
        del_line = ";"
        if old_name not in V.graph.get_output_names() and delete_old:
            del_line = f"; {self.make_buffer_free(old)}"

        new_offset = new.get_layout().offset or 0
        old_offset = old.get_layout().offset or 0
        if (
            old.get_size() == new.get_size()
            and old.get_stride() == new.get_stride()
            and old_offset == new_offset
        ):
            return self.codegen_exact_buffer_reuse(old_name, new_name, del_line)

        new_stl = new.get_layout().device_layout
        # reinterpret_tensor_with_layout's offset arg is added to old_name's
        # *current* runtime storage_offset (see spyre_views.cpp), not treated
        # as an absolute target. Passing old's offset directly double-counts
        # it; the delta to new's offset is what actually shifts to the right
        # place.
        offset_increment = new_offset - old_offset
        # Static-shape paths only: a symbolic offset would render a bare
        # sympy expression into the generated source below.
        if getattr(offset_increment, "free_symbols", None):
            raise Unsupported(
                f"symbolic storage_offset not supported in buffer-reuse codegen: "
                f"{offset_increment!r}"
            )
        reinterpret_view = f"reinterpret_tensor_with_layout({old_name}, {new.get_size()}, {new.get_stride()}, {offset_increment}, {new_stl!r})"
        return f"{self.declare}{new_name} = {reinterpret_view}{del_line}  {self.comment} reuse"

    def codegen_reinterpret_view(
        self, data, size, stride, offset, writeline, dtype=None
    ) -> str:
        """A view of a graph input that sits at a storage offset.

        Upstream gives every graph input a layout offset of 0, so a view's
        offset is relative to its input, and ``reinterpret_tensor`` adds it to
        the input's runtime ``storage_offset``.  Spyre keeps the input's real
        offset on its layout (``_preserve_spyre_input_storage_offsets``), so the
        view's offset is absolute; passed as is, the input's offset is counted
        twice.  A compiled ``t.t() * 1.0`` of ``x[:, 65:]``, whose ``* 1.0`` is
        removed, returned the transposed view at offset 130 instead of 65.
        Pass the difference instead, as ``make_buffer_reuse`` does.
        """
        base = data
        while isinstance(base, (ir.TensorBox, ir.StorageBox, ir.ReinterpretView)):
            base = base.data
        base_offset = (
            base.get_layout().offset
            if isinstance(base, ir.InputBuffer)
            and base.get_name() in V.graph.graph_inputs
            else 0
        )
        if not base_offset:
            return super().codegen_reinterpret_view(
                data, size, stride, offset, writeline, dtype
            )
        base_layout = base.get_layout()
        name = base.get_name()
        if (
            list(size) == list(base_layout.size)
            and list(stride) == list(base_layout.stride)
            and offset == base_offset
        ):
            expr = name
        else:
            expr = (
                f"reinterpret_tensor({name}, "
                f"{self.codegen_python_shape_tuple(size)}, "
                f"{self.codegen_python_shape_tuple(stride)}, "
                f"{self.codegen_sizevar(offset - base_offset)})"
            )
        if dtype is not None and dtype != base.get_dtype():
            return f"aten.view.dtype({expr}, {dtype})"
        return expr


class SpyrePythonWrapperCodegen(_SpyreWrapperCodegenMixin, PythonWrapperCodegen):
    def __init__(self):
        super().__init__()
        self._patch_sizevars()

    @staticmethod
    def create(
        is_subgraph: bool,
        subgraph_name: Optional[str],
        parent_wrapper: Optional[PythonWrapperCodegen],
        partition_signatures: Optional[GraphPartitionSignature] = None,
    ):
        if is_subgraph:
            assert subgraph_name is not None
            assert parent_wrapper is not None
            return SpyreSubgraphPythonWrapperCodegen(
                subgraph_name, parent_wrapper, partition_signatures
            )
        return SpyrePythonWrapperCodegen()

    def write_header(self) -> None:
        super().write_header()
        self.imports.splice(SPYRE_WRAPPER_IMPORTS, strip=True)
        self.header.writeline(
            "from torch_spyre._C import reinterpret_tensor as reinterpret_tensor"
        )
        self.header.writeline(
            "from torch_spyre._C import reinterpret_tensor_with_layout"
        )
        self.header.writeline("del async_compile")
        self.header.writeline("async_compile = SpyreAsyncCompile()")
        if spyre_config.device_agnostic_cache:
            self.header.writeline(HEADER_LINE)


class SpyreSubgraphPythonWrapperCodegen(
    _SpyreWrapperCodegenMixin, SubgraphPythonWrapperCodegen
):
    """Spyre wrapper for an invoke_subgraph body (e.g. a nested_compile_region
    decoder block reused across layers).

    Inherits the stock subgraph plumbing (launcher naming, empty ``write_header``
    so imports are not re-emitted, input/output signature handling) from
    ``SubgraphPythonWrapperCodegen`` and layers the Spyre buffer/op codegen on
    top via the mixin. Without this, subgraph codegen fell back to the stock
    wrapper and hit ``AttributeError`` the moment it emitted a Spyre buffer
    (e.g. a SpyreConstantFallback materialized by split_multi_ops).
    """

    def __init__(
        self,
        subgraph_name: str,
        parent_wrapper: PythonWrapperCodegen,
        partition_signatures: Optional[GraphPartitionSignature] = None,
    ):
        super().__init__(subgraph_name, parent_wrapper, partition_signatures)
        self._patch_sizevars()


def noop_simplify_loops_impl(
    self, index_vars: list[sympy.Symbol], sizes, index_formulas
):
    """
    This is a noop implementation of SizeVarAllocator._simplify_loops_impl.

    We do this because the memory layout of tensors on the Spyre device is not
    entirely visible to Inductor.  Therefore Inductor's understanding of which
    tensor dimensions are actually contiguous is not accurate.
    """
    return sizes, lambda x: x, lambda x: x
