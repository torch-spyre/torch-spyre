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


import dataclasses
import logging
import sympy
import torch
from ..logging_utils import get_inductor_logger
from torch._inductor.ir import (
    ComputedBuffer,
    FixedLayout,
    InputBuffer,
    Operation,
    Pointwise,
    Reduction,
    Scan,
    StorageBox,
    TensorBox,
)
from torch._inductor.dependencies import MemoryDep, is_indirect
from torch._inductor.graph import GraphLowering
from torch._inductor.virtualized import V
from ..errors import Unsupported
from ..pass_utils import (
    concretize_expr,
    find_reduction_var,
    host_coordinates,
    device_coordinates,
    indirect_info_from_op,
    loop_var_ranges_from_dim_hints,
    op_out_coords,
)
from ..ir import SpyreConstantFallback
from ..loop_node import all_ops, flat_view
from ..propagate_hints import get_op_hints
from torch_spyre._C import SpyreTensorLayout
from torch.utils.weak import WeakTensorKeyDictionary

logger = get_inductor_logger("wsr.propagate_named_dims")
hints_logger = get_inductor_logger("wsr.assign_dim_hints")


# Used for propagation of named dims if this pass runs.
# This pass does not run unless the driver program called name_tensor_dims.
_named_dims: dict[str, int] = {}
# Names are kept until reset(), which assign_dim_hints calls at the end of every
# compilation. A compilation runs the pass only when one of its own inputs is
# named (see _graph_has_named_inputs).
_named_tensor_dims = WeakTensorKeyDictionary()


def reset():
    _named_dims.clear()
    _named_tensor_dims.clear()


def declare_tensor_dim(name: str, size: int) -> None:
    """Declare a named tensor dimension and its size."""
    _named_dims[name] = size


def name_tensor_dims(tensor: torch.Tensor, named_dims: list[str]) -> torch.Tensor:
    """Annotate a tensor with its named dimensions: [name, ...]

    The next compilation that takes ``tensor`` as an input propagates the
    names; compilations of other tensors do not. Every compilation clears all
    names when it ends, so name the tensor again before each compilation that
    should use them.
    """
    _named_tensor_dims[tensor] = named_dims
    return tensor


def _get_buffer(dep):
    return V.graph.get_buffer(dep.name)


def _get_layout(dep) -> "FixedLayout | None":
    buf = _get_buffer(dep)
    if buf is not None and hasattr(buf, "get_layout"):
        return buf.get_layout()
    tb = V.graph.graph_inputs.get(dep.name)
    if (
        isinstance(tb, TensorBox)
        and isinstance(tb.data, StorageBox)
        and isinstance(tb.data.data, InputBuffer)
    ):
        return tb.data.data.layout
    return None


def _get_dim_prop_info(dep):
    buf = _get_buffer(dep)
    if buf is not None:
        dpi = getattr(buf, "_dim_prop_info", None)
        if dpi is not None:
            return dpi
    tb = V.graph.graph_inputs.get(dep.name)
    return getattr(tb, "_dim_prop_info", None) if tb is not None else None


def _lone_sym(coord: sympy.Expr) -> sympy.Symbol | None:
    syms = coord.free_symbols
    return next(iter(syms)) if len(syms) == 1 else None


def _untracked_name(context: str, sym, size: int) -> str:
    name = f"_untracked_{size}"
    _named_dims.setdefault(name, size)
    logger.debug(f"{context}: loop var {sym} has no named dim mapping -- using {name}")
    return name


def _input_range_for_symbol(inputs: list[MemoryDep], sym: sympy.Symbol) -> sympy.Expr:
    """Return ``sym``'s range from the input dependency that defines it."""
    for inp in inputs:
        if sym in inp.index.free_symbols and sym in inp.ranges:
            return inp.ranges[sym]
    raise Unsupported(f"reduction variable {sym} has no range in any input")


def _consume_names(remaining: list[str], layout_size: int) -> list[str]:
    """Return the prefix of remaining whose declared sizes multiply to layout_size."""
    product = 1
    for i, name in enumerate(remaining):
        if name not in _named_dims:
            raise KeyError(
                f"Named dim '{name}' used in name_tensor_dims but not declared -- "
                f"call declare_tensor_dim('{name}', size) before compiling"
            )
        product *= _named_dims[name]
        if product == layout_size:
            return remaining[: i + 1]
    logger.debug(
        f"_consume_names: no prefix of {remaining} multiplies to {layout_size}"
    )
    return []


def compute_input_named_dims(dep: MemoryDep, op=None, ind_sizes=None) -> dict:
    """Map loop vars to named dim names for a single input dep."""
    dpi = _get_dim_prop_info(dep)
    buf_named_dims = dpi.named_dims if dpi is not None else None
    if not buf_named_dims:
        if not dep.index.free_symbols:
            return {}
        context = f"{op.get_name()}/{dep.name}" if op is not None else dep.name
        return {
            sym: [_untracked_name(context, sym, int(size))]
            for sym, size in dep.ranges.items()
        }
    layout = _get_layout(dep)
    if layout is None:
        return {}
    coords = host_coordinates(layout, dep, ind_sizes)
    remaining = list(buf_named_dims)
    result: dict[sympy.Symbol, list[str]] = {}
    for i, coord in enumerate(coords):
        if not remaining:
            break
        dim_size = int(layout.size[i])
        if dim_size == 1:
            # Skip: size-1 dims are not annotated.  Broadcast dims (e.g. a [1,N]
            # buffer annotated ["M","N"]) silently become _untracked_ — we cannot
            # raise here without breaking legitimate unannotated size-1 dims.
            # See test_broadcast_expand_*
            continue
        names = _consume_names(remaining, dim_size)
        if not names:
            break
        remaining = remaining[len(names) :]
        # Loop vars for this layout dim: symbols in the coord that are also
        # loop variables of this dep (dep.ranges.keys()), sorted by coefficient
        # descending so the outermost (largest-stride) var comes first.
        loop_vars = sorted(
            coord.free_symbols & dep.ranges.keys(),
            key=lambda s: int(abs(coord.coeff(s))),
            reverse=True,
        )
        if len(loop_vars) == 1:
            # One loop var covers all fused names (e.g. a flat [A, B*D*E] read)
            result.setdefault(loop_vars[0], []).extend(names)
        elif len(loop_vars) == 0:
            # This layout dim is either fixed to a constant source slice, or
            # index-selected by a gather/scatter symbol (e.g. ``tmp0``).
            # Its name was consumed above to keep later dimensions aligned,
            # but there is no iteration variable to attach it to.
            if not coord.free_symbols:
                continue
            sym = _lone_sym(coord)
            if sym is not None and is_indirect(sym.name):
                continue
            raise Unsupported(
                f"{dep.name}: layout dim {i} (size {dim_size}) has no loop vars "
                f"and no indirect index symbol in coord {coord!r} for names {names}"
            )
        elif len(loop_vars) > len(names):
            # More loop vars than named dims: a reshape split this layout dim.
            if all(n.startswith("_untracked_") for n in names):
                # The split name is only an _untracked_ placeholder (no
                # meaningful name to preserve, e.g. a k/v projection output
                # reshaped into heads).  Assign fresh untracked names per loop
                # var rather than aborting the whole pass.
                for loop_var in loop_vars:
                    size = int(dep.ranges[loop_var])
                    result.setdefault(loop_var, []).append(
                        _untracked_name(dep.name, loop_var, size)
                    )
                continue
            # A real (meaningful) name was split — the caller must re-annotate
            # after the reshape; we cannot guess the split.
            raise Unsupported(
                f"{dep.name}: layout dim {i} has {len(loop_vars)} loop vars but only "
                f"{len(names)} name(s) {names} -- reshape split a named dim, "
                f"re-annotate after the reshape"
            )
        elif len(loop_vars) < len(names):
            # Fewer loop vars than names: a size-1 declared dim was fused into
            # this layout dim and zip would silently drop the trailing name(s).
            raise Unsupported(
                f"{dep.name}: layout dim {i} has {len(loop_vars)} loop var(s) "
                f"but {len(names)} name(s) {names} -- a declared size-1 name "
                f"may be fused here; omit size-1 names from the annotation"
            )
        else:
            # Multi-loop-var coord: match each loop var to one name by coefficient order
            for loop_var, name in zip(loop_vars, names):
                result.setdefault(loop_var, []).append(name)
    return result


def get_input_named_dims(inputs: list, op=None) -> dict:
    """
    Merge named dim mappings from all inputs into a single loop-var → names dict.
    Real names win over _untracked_ placeholders when both inputs cover the same sym.
    """
    loop_var_dims: dict[sympy.Symbol, list[str]] = {}
    ind_sizes = indirect_info_from_op(op).layout_side.sizes
    for inp in inputs:
        new = compute_input_named_dims(inp, op, ind_sizes=ind_sizes)
        for sym, names in new.items():
            if sym not in loop_var_dims or all(
                n.startswith("_untracked_") for n in loop_var_dims[sym]
            ):
                loop_var_dims[sym] = names
    return loop_var_dims


@dataclasses.dataclass
class _DimPropInfo:
    named_dims: list = dataclasses.field(default_factory=list)
    reduction_named_dims: list | None = None
    loop_var_dims: dict = dataclasses.field(default_factory=dict)


def _set_no_named_dims(op):
    op._dim_prop_info = _DimPropInfo()  # type: ignore[attr-defined]


def _compute_named_dims(op, inputs):
    loop_var_dims = get_input_named_dims(inputs, op)
    output_dep = next(iter(op.get_read_writes().writes))

    for sym in output_dep.ranges:
        if sym not in loop_var_dims:
            size = int(output_dep.ranges[sym])
            loop_var_dims[sym] = [_untracked_name(op.get_name(), sym, size)]
    # A WhileLoop-splice loop_var (e.g. u0, see for_each_tile_lowering.py's
    # _synthesize_dim_hints_for_group) is deliberately never an
    # output_dep.ranges key -- see loop_var_ranges_from_dim_hints's
    # docstring -- so the seed loop above never assigns it a placeholder.
    # If such a loop_var is also absent from every input's named dims (no
    # real name), the out_coords loop below would then do
    # loop_var_dims.get(sym, []) -> [] and silently contribute nothing,
    # leaving named_dims one entry short and causing a positional
    # off-by-one for every downstream named-dim consumer. Seed a
    # placeholder for it here too, sized from its own dim_hints range
    # rather than output_dep.ranges.
    for sym, size in loop_var_ranges_from_dim_hints(op).items():
        if sym not in loop_var_dims:
            # A for_each_tile walk over a declared dimension has a symbolic count.
            loop_var_dims[sym] = [
                _untracked_name(op.get_name(), sym, concretize_expr(size))
            ]
    out_coords = op_out_coords(op)

    named_dims = []
    for coord in out_coords:
        sym = _lone_sym(coord)
        if sym is None:
            continue
        names = loop_var_dims.get(sym, [])
        # Skip size-1 loop vars that carry only untracked placeholder names.
        # These arise when B=1: i0 (range 1) is absent from every input's
        # loop_var_dims (compute_input_named_dims skips size-1 layout dims),
        # so the fallback above assigns _untracked_1. Including it in
        # named_dims would prepend an extra entry that confuses _consume_names
        # in downstream ops (it would consume "B" into the wrong pair).
        # Omitting it keeps named_dims aligned with the non-unit layout dims,
        # matching the contract of compute_input_named_dims (size-1 → skip).
        if int(output_dep.ranges.get(sym, 0)) == 1 and all(
            n.startswith("_untracked_") for n in names
        ):
            continue
        named_dims.extend(names)
    reduction_named_dims = None
    if isinstance(op.data, Reduction):
        reduction_sym = find_reduction_var(inputs, output_dep)
        if reduction_sym not in loop_var_dims:
            size = int(_input_range_for_symbol(inputs, reduction_sym))
            loop_var_dims[reduction_sym] = [
                _untracked_name(op.get_name(), reduction_sym, size)
            ]
        reduction_named_dims = loop_var_dims[reduction_sym]
    op._dim_prop_info = _DimPropInfo(  # type: ignore[attr-defined]
        named_dims=named_dims,
        loop_var_dims=loop_var_dims,
        reduction_named_dims=reduction_named_dims,
    )


def _log_dep_debug(label: str, dep: MemoryDep, ind_sizes=None) -> None:
    buf = _get_buffer(dep)
    layout = (
        buf.get_layout() if buf is not None and hasattr(buf, "get_layout") else None
    )
    dpi = _get_dim_prop_info(dep)
    named_dims = dpi.named_dims if dpi is not None else []
    logger.debug(f"  {label} {dep.name}: named_dims={named_dims}")
    if layout is not None:
        logger.debug(
            f"    host_size={list(layout.size)}  host_stride={list(layout.stride)}"
        )
        logger.debug(f"    host_coordinates={host_coordinates(layout, dep, ind_sizes)}")
    stl = getattr(buf, "layout", None) if buf is not None else None
    if isinstance(stl, SpyreTensorLayout):
        logger.debug(f"    device_size={stl.device_size}  stride_map={stl.stride_map}")
        logger.debug(
            f"    device_coordinates={device_coordinates(stl, dep, ind_sizes)}"
        )
    logger.debug(f"    index={dep.index}  ranges={dict(dep.ranges)}")


def _log_op_inputs(op: ComputedBuffer) -> None:
    for dep in op.get_read_writes().reads:
        if isinstance(dep, MemoryDep):
            dpi = _get_dim_prop_info(dep)
            named_dims = dpi.named_dims if dpi is not None else "?"
            buf = _get_buffer(dep)
            host_size = (
                list(buf.get_layout().size)
                if buf is not None and hasattr(buf, "get_layout")
                else "?"
            )
            logger.info(
                f"    input {dep.name}: named_dims={named_dims}  host_size={host_size}"
                f"  index={dep.index}  ranges={dict(dep.ranges)}"
            )


def _log_op(op: Operation) -> None:
    origins: set = getattr(getattr(op, "data", op), "origins", set())
    aten_ops = [str(n.target) for n in origins if hasattr(n, "target")]
    dp = getattr(op, "_dim_prop_info", None)
    if dp is None or not dp.loop_var_dims:
        logger.info(
            f"  {op.get_operation_name()}: skipped"
            f" ({type(op).__name__} / {type(getattr(op, 'data', op)).__name__})"
            f"  aten={aten_ops}"
        )
        if isinstance(op, ComputedBuffer):
            _log_op_inputs(op)
            logger.info(
                f"    output: ({op.get_name()}) named_dims={dp.named_dims if dp else []}"
            )
        return
    is_reduction = isinstance(op.data, Reduction)
    reduction_type = getattr(op.data, "reduction_type", None)
    logger.info(
        f"  {op.get_operation_name()}"
        f" ({'reduction' if is_reduction else 'pointwise'})"
        f"  aten={aten_ops}  reduction_type={reduction_type}"
    )
    _log_op_inputs(op)
    logger.info("    loop vars:")
    rw = op.get_read_writes()
    ranges = {}
    for dep in list(rw.reads) + list(rw.writes):
        if isinstance(dep, MemoryDep):
            ranges.update({str(s): int(v) for s, v in dep.ranges.items()})
    for sym, names in dp.loop_var_dims.items():
        sym_range: int | str = ranges.get(str(sym), "?")
        declared = [f"{n}={_named_dims[n] if n in _named_dims else '?'}" for n in names]
        logger.info(
            f"      {sym}: range={sym_range}  named_dim(s)={names}  declared={declared}"
        )
    if is_reduction:
        logger.info(f"    reduction over: {dp.reduction_named_dims}")
    logger.info(f"    output: ({op.get_name()}) named_dims={dp.named_dims}")
    logger.info("")


def _propagate_named_dims_impl(graph: GraphLowering) -> None:
    operations = flat_view(graph.operations)
    if graph.graph_input_names:
        for name, real_input in zip(graph.graph_input_names, V.get_real_inputs()):
            if isinstance(real_input, torch.Tensor):
                tb = graph.graph_inputs[name]
                if (
                    not isinstance(tb, TensorBox)
                    or not isinstance(tb.data, StorageBox)
                    or not isinstance(tb.data.data, InputBuffer)
                ):
                    raise Unsupported(
                        f"graph input {name} is not a TensorBox(StorageBox(InputBuffer))"
                    )
                layout = tb.data.data.layout
                if not isinstance(layout, FixedLayout):
                    raise Unsupported(f"graph input {name} does not have a FixedLayout")
                tb._dim_prop_info = _DimPropInfo(  # type: ignore[attr-defined]
                    named_dims=_named_tensor_dims.get(real_input) or []
                )

    for op in operations:
        if op.is_no_op():
            _set_no_named_dims(op)
        elif isinstance(op, ComputedBuffer):
            hint = False
            for hint_dict in get_op_hints(op).values():
                if "named_dims" in hint_dict:
                    hint = True
                    named_dims = hint_dict["named_dims"]
                    break
            if hint:
                coords = op_out_coords(op)
                layout_size = op.get_layout().size
                # zip() below truncates to the shorter of named_dims/layout_size,
                # so a name-count mismatch would silently drop names (leaving them
                # unregistered) rather than fail loudly like the input path.  Warn
                # so a bad in-graph annotation is visible instead of a no-op.
                if len(named_dims) != len(layout_size):
                    logger.warning(
                        f"{op.get_operation_name()}: named_dims hint has "
                        f"{len(named_dims)} name(s) {named_dims} but output layout "
                        f"has {len(layout_size)} dim(s) {list(layout_size)}; "
                        f"extra entries are ignored"
                    )
                loop_var_dims: dict[sympy.Symbol, list[str]] = {}
                for i, (coord, dim_name) in enumerate(zip(coords, named_dims)):
                    # Register the size for every name (including size-1 dims) so
                    # downstream consumers resolve it: _consume_names raises
                    # KeyError for an undeclared name.  setdefault preserves the
                    # declare-once contract (a driver-side declare_tensor_dim or
                    # an earlier op naming the same dim wins).
                    _named_dims.setdefault(dim_name, int(layout_size[i]))
                    # A size-1 dim yields coord == 0 (sym is None): the name stays
                    # in named_dims for positional alignment and is declared
                    # above, but it has no loop var to tile (it is optimized
                    # away), so it is absent from loop_var_dims.
                    sym = _lone_sym(coord)
                    if sym is not None:
                        loop_var_dims[sym] = [dim_name]
                op._dim_prop_info = _DimPropInfo(  # type: ignore[attr-defined]
                    named_dims=named_dims,
                    loop_var_dims=loop_var_dims,
                )
                continue
            origins: set = getattr(op.data, "origins", set())
            aten_ops = [str(n.target) for n in origins if hasattr(n, "target")]
            reduction_type = getattr(op.data, "reduction_type", None)
            logger.debug(
                f"\n--- {op.get_operation_name()} ({type(op.data).__name__})"
                f" aten={aten_ops} reduction_type={reduction_type}"
            )
            rw = op.get_read_writes()
            inputs = [d for d in rw.reads if isinstance(d, MemoryDep)]
            if logger.isEnabledFor(logging.DEBUG):
                ind_sizes = indirect_info_from_op(op).layout_side.sizes
                for dep in inputs:
                    _log_dep_debug("input", dep, ind_sizes)
                for dep in rw.writes:
                    if isinstance(dep, MemoryDep):
                        _log_dep_debug("output", dep, ind_sizes)
            if isinstance(op.data, (Pointwise, Scan, Reduction)):
                _compute_named_dims(op, inputs)
            else:
                logger.warning(f"unhandled node type {type(op.data)}")
                _set_no_named_dims(op)
        elif isinstance(op, SpyreConstantFallback):
            _set_no_named_dims(op)
        else:
            logger.debug(f"unhandled operation type {type(op)}")
            _set_no_named_dims(op)

    if logger.isEnabledFor(logging.INFO):
        logger.info("DECLARED DIMS")
        for name, size in _named_dims.items():
            logger.info(f"  {name} = {size}")

        logger.info("INPUT TENSORS")
        for name in graph.graph_input_names:
            tb = graph.graph_inputs[name]
            if isinstance(tb, TensorBox):
                dp = getattr(tb, "_dim_prop_info", None)
                logger.info(f"  {name}: named_dims={dp.named_dims if dp else []}")

        logger.info("OPS")
        for op in operations:
            _log_op(op)


def _graph_has_named_dims_hint(graph: GraphLowering) -> bool:
    """True if any op carries a spyre_hint(named_dims=[...]) annotation."""
    return any(
        "named_dims" in hint_dict
        for op in all_ops(graph.operations)
        if isinstance(op, ComputedBuffer)
        for hint_dict in get_op_hints(op).values()
    )


def _graph_has_named_inputs(graph: GraphLowering) -> bool:
    """Whether a tensor passed to this compilation was named by name_tensor_dims()."""
    if not len(_named_tensor_dims):
        return False
    try:
        real_inputs = V.get_real_inputs()
        return any(
            isinstance(tensor, torch.Tensor) and tensor in _named_tensor_dims
            for _, tensor in zip(graph.graph_input_names, real_inputs)
        )
    except TypeError:  # no real inputs installed (NullHandler)
        return False


def propagate_named_dims(
    graph: GraphLowering,
) -> None:
    """Propagate named dims from annotated inputs through the op graph."""
    # Run when this compilation's own inputs were named with name_tensor_dims()
    # OR when the graph itself carries an in-graph named_dims hint. Both are
    # derived from this graph, so nothing armed for one compilation can make an
    # unrelated later one (say after a call served from the compile cache) run.
    if not (_graph_has_named_inputs(graph) or _graph_has_named_dims_hint(graph)):
        return
    try:
        _propagate_named_dims_impl(graph)
    except BaseException:
        # On the normal path _named_dims is left in place: assign_dim_hints runs
        # next and clears it in its own reset(). Only when
        # _propagate_named_dims_impl raises does the pipeline abort before
        # assign_dim_hints runs -- then the sizes self-registered by the
        # in-graph path (and any driver-declared dims) would leak into the next
        # compilation, so clear them here on the error path only.
        _named_dims.clear()
        raise


def validate_named_dims(graph: GraphLowering) -> None:
    """Assert expected_named_dims / expected_reduction_dims hints match propagation.

    Reads hint keys set by spyre_hint() and compares them against the
    _dim_prop_info written by propagate_named_dims().  Raises AssertionError
    immediately on the first mismatch.  Ops without assertion hints are skipped.
    Ops where _dim_prop_info is absent (propagation was skipped or the op is a
    no-op) are also silently skipped.
    """
    for op in all_ops(graph.operations):
        if not isinstance(op, ComputedBuffer):
            continue
        dp = getattr(op, "_dim_prop_info", None)
        if dp is None:
            continue
        for hint_dict in get_op_hints(op).values():
            if (
                "expected_named_dims" not in hint_dict
                and "expected_reduction_dims" not in hint_dict
            ):
                continue
            origins: set = getattr(op.data, "origins", set())
            aten_ops = [str(n.target) for n in origins if hasattr(n, "target")]
            logger.info(
                f"validate_named_dims: checking {op.get_name()} named_dims={dp.named_dims}"
            )
            if "expected_named_dims" in hint_dict:
                expected = hint_dict["expected_named_dims"]
                actual = dp.named_dims
                if actual != expected:
                    raise AssertionError(
                        f"validate_named_dims: {op.get_name()} {aten_ops}\n"
                        f"  expected_named_dims: {expected}\n"
                        f"  actual   named_dims: {actual}"
                    )
            if "expected_reduction_dims" in hint_dict:
                expected = hint_dict["expected_reduction_dims"]
                actual = dp.reduction_named_dims
                if actual != expected:
                    raise AssertionError(
                        f"validate_named_dims: {op.get_name()} {aten_ops}\n"
                        f"  expected_reduction_dims: {expected}\n"
                        f"  actual   reduction_dims: {actual}"
                    )


def _assign_dim_hints_impl(operations: list[Operation]) -> None:
    for op in operations:
        if not isinstance(op, ComputedBuffer):
            continue
        # Reconstructed buffers can copy optional metadata; recompute it here.
        if hasattr(op, "work_div_loop_info"):
            del op.work_div_loop_info  # type: ignore[attr-defined]
        dp = getattr(op, "_dim_prop_info", None)
        op_hints = get_op_hints(op) if dp and dp.loop_var_dims else {}

        # Keep only the hints for_each_tile's lowering already stamped on this op
        # (see for_each_tile_lowering.py's _synthesize_dim_hints_for_group and
        # _stamp_direct_loop_info; they are the ones with loop_var_range set).
        # splice_while_loops runs before this pass; without this preservation
        # the pass would wipe the loop_var/loop_var_range info those ops need
        # to compute their own output coordinates (see
        # op_out_coords/loop_var_ranges_from_dim_hints).
        existing = getattr(op, "dim_hints", None) or []
        op.dim_hints = [  # type: ignore[attr-defined]
            h for h in existing if h.loop_var_range is not None
        ]

        # A spyre_hint(work_div=...) scope: remember which dimension names each
        # loop variable carries so the work-division pass can resolve the hint.
        if any(hint_dict.get("work_div") for hint_dict in op_hints.values()):
            assert dp is not None  # op_hints is non-empty only when dp exists
            op.work_div_loop_info = {  # type: ignore[attr-defined]
                sym: list(names) for sym, names in dp.loop_var_dims.items()
            }

        # Clean up temp intermediates; only dim_hints and work_div_loop_info persist.
        if dp is not None:
            del op._dim_prop_info  # type: ignore[attr-defined]

    if hints_logger.isEnabledFor(logging.DEBUG):
        ops = [
            op
            for op in operations
            if isinstance(op, ComputedBuffer) and getattr(op, "dim_hints", None)
        ]
        if ops:
            hints_logger.debug("=== assign_dim_hints ===")
            for op in ops:
                rw = op.get_read_writes()
                all_ranges = {
                    s: int(v)
                    for dep in [*rw.reads, *rw.writes]
                    for s, v in dep.ranges.items()
                }
                hints_logger.debug(f"{op.get_operation_name()}:")
                for h in op.dim_hints:
                    r = all_ranges.get(h.loop_var, 0) if h.loop_var else 0
                    per_tile = r // h.split_count if r else "?"
                    reduction_tag = "  [reduction]" if h.is_reduction else ""
                    hints_logger.debug(
                        f"  {h.dim_names}  range={r}"
                        f"  split_count={h.split_count}  -> {per_tile} per tile"
                        f"  loop_var={h.loop_var}{reduction_tag}"
                    )


def assign_dim_hints(graph: GraphLowering) -> None:
    """Stamp the per-op results of named-dimension propagation.

    Reads ``spyre_hint(work_div=...)`` scopes (attached to FX nodes via
    meta["custom"]) and records, as ``op.work_div_loop_info``, which dimension
    names each loop variable of the hinted op carries.  The named loop variables
    come from propagate_named_dims(), which propagates name_tensor_dims()
    annotations through the op graph; that pass must run before this one.

    ``op.dim_hints`` keeps only the hints for_each_tile's lowering stamped
    (those with ``loop_var_range`` set).  Tiling is expressed with
    for_each_tile, not with a hint, so no hint scope adds to it.

    Deletes op._dim_prop_info when done; those fields are only needed here.
    """
    try:
        _assign_dim_hints_impl(flat_view(graph.operations))
    finally:
        reset()
