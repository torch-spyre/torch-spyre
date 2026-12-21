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


"""OpSpec validation — enforces invariants at each pipeline stage.

Call ``validate_op_specs(specs, stage=...)`` at stage boundaries to catch
invariant violations early with descriptive error messages.

Invariants checked:
- Structural: correct types, non-empty mandatory fields
- Consistency: device_coordinates symbols <= iteration_space keys
- Array: len(device_coordinates) == len(device_size) per TensorArg
- Op-specific: matmul arg counts, reduction flag consistency
- Indirect: an index tensor is read in STANDARD order
- Tiling: tiled_symbols entries <= iteration_space keys
- LoopSpec: non-empty body, positive count
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
import functools
import inspect
import math
import textwrap

import regex
from typing import NoReturn
import sympy

from . import config, constants
from .core_mapping import owner_slots, transfer_edges
from .dtype_ops import DtypeOpTable
from .logging_utils import get_inductor_logger
from .views import stick_dims_from_size
from .op_spec import (
    IndirectAccess,
    LoopSpec,
    OpSpec,
    TensorArg,
    UnimplementedOp,
    is_lx_relayout_identity,
)
from .padding import stick_reduction_reads_padding, write_group_elems

logger = get_inductor_logger("op_spec_validation")


@functools.lru_cache(maxsize=1)
def _pointwise_ops() -> frozenset[str]:
    """Op names produced by SpyreOpFuncs's static methods.

    Statically extracts the literal op-name argument from each method's
    ``return PointwiseOp("name", ...)`` statement(s), rather than calling the
    methods (which would require guessing each method's call signature,
    including varargs like ``layernormnorm`` and keyword args like
    ``softplus``). Methods whose op name is computed rather than a literal
    (e.g. ``to_dtype``, resolved via DtypeOpTable) contribute no literal and
    are correctly excluded -- those are dtype-cast ops, not pointwise ops.

    Imported and evaluated lazily (rather than at module load) because
    spyre_kernel imports validate_op_specs from this module, so resolving
    SpyreOpFuncs at op_spec_validation's own import time would be circular.
    """
    from .spyre_kernel import SpyreOpFuncs

    tree = ast.parse(textwrap.dedent(inspect.getsource(SpyreOpFuncs)))
    (class_node,) = tree.body
    names: set[str] = set()
    for node in ast.walk(class_node):
        if not isinstance(node, ast.Return) or node.value is None:
            continue
        call = node.value
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "PointwiseOp"
            and call.args
            and isinstance(call.args[0], ast.Constant)
            and isinstance(call.args[0].value, str)
        ):
            names.add(call.args[0].value)
    return frozenset(names)


# Known op names, derived by inspecting the modules that actually define
# them so this file cannot silently drift out of sync as ops are added.
MATMUL_OPS = constants.MATMUL_REDUCTION_OPS

REDUCTION_OPS = (
    constants.SINGLE_INPUT_REDUCTION_OPS
    | constants.TWO_INPUT_REDUCTION_OPS
    | constants.DEPTHWISE_CONV_REDUCTION_OPS
)

DTYPE_OPS = DtypeOpTable.op_names()

SPECIAL_OPS = (
    frozenset({constants.RESTICKIFY_OP, constants.SHUFFLE_OP}) | constants.SCAN_OPS
)

BINARY_OPS = frozenset(
    {
        "add",
        "addi32toi32",
        "sub",
        "mul",
        "muli32toi32",
        "bitwiseand",
        "bitwiseor",
        "bitwisexor",
        "realdiv",
        "maximum",
        "minimum",
        "equal",
        "notequal",
        "greaterthan",
        "greaterequal",
        "lesserthan",
        "lesserequal",
    }
)


@functools.lru_cache(maxsize=1)
def _all_known_ops() -> frozenset[str]:
    return MATMUL_OPS | REDUCTION_OPS | _pointwise_ops() | DTYPE_OPS | SPECIAL_OPS


def __getattr__(name: str):
    # POINTWISE_OPS/ALL_KNOWN_OPS are computed lazily (see _pointwise_ops) to
    # avoid a circular import with spyre_kernel, but are still exposed as
    # plain module attributes for callers/tests via PEP 562.
    if name == "POINTWISE_OPS":
        return _pointwise_ops()
    if name == "ALL_KNOWN_OPS":
        return _all_known_ops()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


NORM_OPS = frozenset({"exx2"})
TOPK_OPS = frozenset(constants.TOPK_OPS)
# Same stick rule as topk: the reduced dim (kept with size 1 in the output)
# and the reduction dim itself may not be in the stick.
COUNT_NON_ZERO_OPS = constants.COUNT_NON_ZERO_OPS

STICK_STAGE = "after_simplification"

VALID_ALLOCATION_KEYS = frozenset({"hbm", "lx", "hbm_pool"})


class OpSpecValidationError(ValueError):
    """Raised when an OpSpec invariant is violated."""

    def __init__(self, op_spec, invariant: str, detail: str, stage: str = ""):
        op_name = getattr(op_spec, "op", repr(op_spec))
        stage_prefix = f"[{stage}] " if stage else ""
        msg = (
            f"{stage_prefix}OpSpec validation failed for op={op_name!r}: "
            f"{invariant}. {detail}"
        )
        super().__init__(msg)
        self.op_spec = op_spec
        self.invariant = invariant


def _is_unimplemented_op(item: object) -> bool:
    """Duck-type check for UnimplementedOp variants.

    spyre_kernel.py defines a local UnimplementedOp(RValue) that also appears
    in op_spec lists. Importing it here would create a circular dependency, so
    we detect it structurally: has an ``op`` attribute and is named
    "UnimplementedOp".
    """
    return (
        type(item).__name__ == "UnimplementedOp"
        and hasattr(item, "op")
        and isinstance(item.op, str)
    )


def validate_op_specs(
    specs: list | Sequence,
    stage: str = "",
    loop_depth: int = 0,
) -> None:
    """Validate a list of OpSpec/LoopSpec/UnimplementedOp entries.

    Args:
        specs: The op spec list to validate (may contain nested LoopSpecs).
        stage: Human-readable label for the pipeline stage (for error messages).
        loop_depth: Current nesting depth (0 = top level, used for tiled_symbols
            depth checks).

    Raises:
        OpSpecValidationError: If any invariant is violated.
    """
    for item in specs:
        if isinstance(item, LoopSpec):
            _validate_loop_spec(item, stage, loop_depth)
        elif isinstance(item, OpSpec):
            _validate_op_spec(item, stage, loop_depth)
        elif isinstance(item, UnimplementedOp):
            pass  # placeholder op: nothing to validate
        elif _is_unimplemented_op(item):
            pass  # placeholder op: nothing to validate
        else:
            raise OpSpecValidationError(
                item,
                "unexpected type in spec list",
                f"Got {type(item).__name__}, expected OpSpec/LoopSpec/UnimplementedOp",
                stage,
            )


def check_staggered_stick_reduction(op_spec: OpSpec, stage: str) -> None:
    """A reduction over a staggered stick dim must read only its live lanes.

    A staggered arrangement interleaves runs of 4 elements within each write group
    of 64, and the backend masks one tail interval, so only an extent within 4 of a
    multiple of 64 leaves the padding at the end (``stick_reduction_reads_padding``).
    ``insert_ea_shuffle`` shuffles each operand that would read padding to STANDARD
    first, so this holds for every reduction it recognizes.

    ``simplify_op_spec`` calls this on every op, whatever ``SPYRE_VALIDATE_OP_SPECS``
    says, as a wrong result would be silent. ``validate_op_specs`` would be too late:
    by then ``_adjust_for_staggered_ea`` may have rounded a stick extent up to whole
    write groups, hiding a partial last group.
    """
    if not op_spec.is_reduction:
        return
    output_vars = set().union(
        *(coord.free_symbols for coord in op_spec.args[-1].device_coordinates)
    )
    for arg in op_spec.args[:-1]:
        stick_vars = arg.device_coordinates[-1].free_symbols
        if len(stick_vars) != 1:
            continue
        (stick_var,) = stick_vars
        if stick_var in output_vars or stick_var not in op_spec.iteration_space:
            continue
        extent = sympy.sympify(op_spec.iteration_space[stick_var][0])
        if extent.is_Integer and stick_reduction_reads_padding(
            arg.element_arrangement, arg.device_size[-1], int(extent)
        ):
            group_elems = write_group_elems(
                {arg.element_arrangement}, [arg.device_size[-1]]
            )
            raise OpSpecValidationError(
                op_spec,
                "a reduction over a staggered stick dim reads padding lanes",
                f"{op_spec.op} over a stick dim of {extent} elements of a "
                f"{arg.element_arrangement.name} input, which holds them in "
                f"groups of {group_elems}",
                stage,
            )


def _validate_loop_spec(loop: LoopSpec, stage: str, loop_depth: int) -> None:
    """Validate a LoopSpec and recurse into its body."""
    if not loop.body:
        raise OpSpecValidationError(
            loop,
            "LoopSpec has empty body",
            "A LoopSpec must contain at least one operation",
            stage,
        )

    # Only check concrete counts; symbolic counts are valid (resolved at runtime).
    if isinstance(loop.count, (int, sympy.Integer)):
        if int(loop.count) <= 0:
            raise OpSpecValidationError(
                loop,
                "LoopSpec count must be positive",
                f"Got count={loop.count}",
                stage,
            )

    validate_op_specs(loop.body, stage, loop_depth + 1)


def _validate_op_spec(op_spec: OpSpec, stage: str, loop_depth: int) -> None:
    """Validate a single OpSpec against all invariant categories."""
    # Specs with empty args or iteration_space are test stubs (used with mocked
    # compile_op_spec). Production code always has both populated. Skip
    # validation; they would fail trivially and will error at compile time.
    if not op_spec.args or not op_spec.iteration_space:
        return
    _check_mandatory_fields(op_spec, stage)
    _check_op_name(op_spec, stage)
    _check_iteration_space(op_spec, stage)
    _check_args(op_spec, stage)
    _check_symbol_consistency(op_spec, stage)
    _check_tiled_symbols(op_spec, stage, loop_depth)
    _check_stick_constraints(op_spec, stage)
    _check_index_arrangement(op_spec, stage)
    _check_completed_reduction_route(op_spec, stage)
    _check_op_specific_constraints(op_spec, stage)
    _check_scan_constraints(op_spec, stage)


def _check_completed_reduction_route(op_spec: OpSpec, stage: str) -> None:
    """Validate the completed-reduction route certified during planning."""

    producers = op_spec.completed_producer_cores
    positions = op_spec.completed_reduction_positions

    def reject(message: str, detail: str = "") -> NoReturn:
        raise OpSpecValidationError(op_spec, message, detail, stage)

    if not isinstance(producers, Sequence) or isinstance(producers, (str, bytes)):
        reject(
            "completed-reduction producers must name configured cores",
            f"Got completed_producer_cores={producers!r}",
        )
    if not isinstance(positions, Sequence) or isinstance(positions, (str, bytes)):
        reject(
            "completed-reduction copies must carry one reduction position "
            "per source core",
            f"Got completed_reduction_positions={positions!r}",
        )
    if not producers:
        if positions:
            reject(
                "completed-reduction sources must be the last core of each group",
                "Reduction positions are present but no source core holds a result",
            )
        return

    if not is_lx_relayout_identity(
        op_spec.op,
        op_spec.args,
        op_spec.op_info,
        completed_producer_cores=producers,
    ):
        reject(
            "completed-reduction routes require a certified LX identity copy",
            f"Got op={op_spec.op!r}, args={len(op_spec.args)}",
        )
    source_division = op_spec.args[0].work_division
    destination_division = op_spec.args[-1].work_division
    if source_division is None or destination_division is None:
        reject("completed-reduction routes require both tensor divisions")
    source_count = source_division.physical_core_count
    destination_count = destination_division.physical_core_count
    if not 0 < destination_count <= config.sencores or any(
        not isinstance(core, int)
        or isinstance(core, bool)
        or not 0 <= core < source_count <= config.sencores
        for core in producers
    ):
        reject("completed-reduction producers must name configured cores")
    sources = set(producers)
    if len(sources) != len(producers):
        reject("completed-reduction source cores must be unique")
    # Planning constructs these copies over one shared iteration domain; the
    # identity marker alone does not prove that. Intersect those
    # partitions just as the planner does; several writers supply disjoint pieces,
    # never partial sums that still need adding.
    try:
        source_rows = owner_slots(
            source_division.core_id_to_work_slice,
            source_division.work_slices,
            source_count,
        )
        destination_rows = owner_slots(
            destination_division.core_id_to_work_slice,
            destination_division.work_slices,
            destination_count,
        )
    except ValueError as error:
        reject("invalid completed-reduction ownership", str(error))
    groups: dict[tuple, list[int]] = {}
    for core, row in enumerate(source_rows):
        groups.setdefault(tuple(row.items()), []).append(core)
    # Each group of source cores shares one output slice and reduces it. The core
    # at the last position of its group holds the finished value, and only that
    # core is a producer.
    if len(positions) != source_count:
        reject(
            "completed-reduction copies must carry one reduction position "
            "per source core",
            f"Got {len(positions)} positions for {source_count} source cores",
        )
    if any(
        not isinstance(position, (int, sympy.Integer)) or isinstance(position, bool)
        for position in positions
    ):
        reject(
            "completed-reduction positions must be integers",
            "Reduction positions must be integers, not bools",
        )
    finishers = set()
    for group in groups.values():
        if sorted(positions[core] for core in group) != list(range(len(group))):
            reject("completed-reduction groups must hold each reduction position once")
        finishers.add(next(c for c in group if positions[c] == len(group) - 1))
    if len(groups) != math.prod(source_division.work_slices.values()):
        reject("completed-reduction sources must cover every output slice")
    if sources != finishers:
        reject("completed-reduction sources must be the last core of each group")
    edges = transfer_edges(
        source_division.work_slices,
        destination_division.work_slices,
        {core: source_rows[core] for core in sources},
        dict(enumerate(destination_rows)),
    )
    if {s for s, _ in edges} != sources or {d for _, d in edges} != set(
        range(destination_count)
    ):
        reject("completed-reduction routes must cover every producer and consumer")


def _check_mandatory_fields(op_spec: OpSpec, stage: str) -> None:
    """OS-1: All mandatory fields must be present and correctly typed."""
    if not isinstance(op_spec.op, str) or not op_spec.op:
        raise OpSpecValidationError(
            op_spec,
            "op must be a non-empty string",
            f"Got op={op_spec.op!r}",
            stage,
        )

    if not isinstance(op_spec.is_reduction, bool):
        raise OpSpecValidationError(
            op_spec,
            "is_reduction must be a bool",
            f"Got is_reduction={op_spec.is_reduction!r}",
            stage,
        )

    if not isinstance(op_spec.iteration_space, dict):
        raise OpSpecValidationError(
            op_spec,
            "iteration_space must be a dict",
            f"Got type={type(op_spec.iteration_space).__name__}",
            stage,
        )

    if not isinstance(op_spec.args, (list, tuple)):
        raise OpSpecValidationError(
            op_spec,
            "args must be a list or tuple",
            f"Got type={type(op_spec.args).__name__}",
            stage,
        )


def _check_op_name(op_spec: OpSpec, stage: str) -> None:
    """OS-2: Op name must be a known operation.

    A new op must be registered in one of the sets behind _all_known_ops()
    (see constants.py) so that it also gets the per-op checks below.
    """
    if op_spec.op not in _all_known_ops():
        raise OpSpecValidationError(
            op_spec,
            "unknown op name",
            f"Got op={op_spec.op!r}. Register new ops in the op sets in "
            "constants.py (or SpyreOpFuncs for pointwise ops) so they are "
            "known to op_spec_validation.",
            stage,
        )


def _check_iteration_space(op_spec: OpSpec, stage: str) -> None:
    """OS-3: iteration_space keys must be Symbols; values must be (Expr, int)."""
    for key, value in op_spec.iteration_space.items():
        if not isinstance(key, sympy.Symbol):
            raise OpSpecValidationError(
                op_spec,
                "iteration_space keys must be sympy.Symbol",
                f"Got key type={type(key).__name__}: {key!r}",
                stage,
            )

        if not isinstance(value, tuple) or len(value) != 2:
            raise OpSpecValidationError(
                op_spec,
                "iteration_space values must be 2-tuples (range_expr, work_division)",
                f"Got value={value!r} for key={key}",
                stage,
            )

        range_expr, work_div = value
        if not isinstance(range_expr, (sympy.Expr, int)):
            raise OpSpecValidationError(
                op_spec,
                "iteration_space range must be a sympy Expr or int",
                f"Got type={type(range_expr).__name__} for key={key}",
                stage,
            )

        if not isinstance(work_div, int) or work_div < 1:
            raise OpSpecValidationError(
                op_spec,
                "iteration_space work_division must be a positive int",
                f"Got work_division={work_div!r} for key={key}",
                stage,
            )


def _check_args(op_spec: OpSpec, stage: str) -> None:
    """OS-4: Each TensorArg must have consistent array sizes."""
    has_output = False
    for i, arg in enumerate(op_spec.args):
        if not isinstance(arg, TensorArg):
            raise OpSpecValidationError(
                op_spec,
                f"args[{i}] must be a TensorArg",
                f"Got type={type(arg).__name__}",
                stage,
            )

        if not arg.is_input:
            has_output = True

        if not isinstance(arg.device_size, list) or not arg.device_size:
            raise OpSpecValidationError(
                op_spec,
                f"args[{i}].device_size must be a non-empty list",
                f"Got device_size={arg.device_size!r}",
                stage,
            )

        for dim_idx, sz in enumerate(arg.device_size):
            if not isinstance(sz, (int, sympy.Integer)) or sz < 0:
                raise OpSpecValidationError(
                    op_spec,
                    f"args[{i}].device_size[{dim_idx}] must be a non-negative int",
                    f"Got {sz!r}",
                    stage,
                )

        if not isinstance(arg.device_coordinates, list):
            raise OpSpecValidationError(
                op_spec,
                f"args[{i}].device_coordinates must be a list",
                f"Got type={type(arg.device_coordinates).__name__}",
                stage,
            )

        if len(arg.device_coordinates) != len(arg.device_size):
            raise OpSpecValidationError(
                op_spec,
                f"args[{i}]: len(device_coordinates) must equal len(device_size)",
                f"Got {len(arg.device_coordinates)} coordinates "
                f"but {len(arg.device_size)} sizes",
                stage,
            )

        # arg_index is -1 until assigned during bundle preparation, so only
        # enforce non-negative at the final stage.  Pool-allocated args
        # (hbm_pool) and LX-allocated args retain arg_index=-1 permanently
        # because they are not kernel parameters — skip the check for those.
        if stage == "before_bundle_generation" and arg.arg_index < 0:
            if "hbm_pool" not in arg.allocation and "lx" not in arg.allocation:
                raise OpSpecValidationError(
                    op_spec,
                    f"args[{i}].arg_index must be a non-negative int",
                    f"Got arg_index={arg.arg_index!r}",
                    stage,
                )

        _check_allocation(op_spec, arg, i, stage)

    if not has_output:
        raise OpSpecValidationError(
            op_spec,
            "OpSpec must have at least one output TensorArg (is_input=False)",
            f"All {len(op_spec.args)} args are inputs",
            stage,
        )


def _check_allocation(op_spec: OpSpec, arg: TensorArg, idx: int, stage: str) -> None:
    """OS-4b: allocation must contain exactly one of hbm/lx/hbm_pool."""
    # Allocation is populated after op-spec creation: HBM addresses are assigned
    # in codegen_kernel (after the after_creation/after_simplification hooks),
    # LX addresses by the scratchpad allocator pass, and hbm_pool by
    # hbm_pool_planning.  Only enforce at the final stage.
    if stage != "before_bundle_generation":
        return
    if not isinstance(arg.allocation, dict):
        raise OpSpecValidationError(
            op_spec,
            f"args[{idx}].allocation must be a dict",
            f"Got type={type(arg.allocation).__name__}",
            stage,
        )
    keys = set(arg.allocation.keys()) & VALID_ALLOCATION_KEYS
    if len(keys) != 1:
        raise OpSpecValidationError(
            op_spec,
            f"args[{idx}].allocation must contain exactly one of hbm/lx/hbm_pool",
            f"Got keys={set(arg.allocation.keys())!r}",
            stage,
        )


def _check_symbol_consistency(op_spec: OpSpec, stage: str) -> None:
    """OS-5: Free symbols in device_coordinates must reference iteration_space keys."""
    it_space_syms = set(op_spec.iteration_space.keys())

    for i, arg in enumerate(op_spec.args):
        for coord_idx, coord in enumerate(arg.device_coordinates):
            if not isinstance(coord, sympy.Expr):
                continue
            if coord.has(IndirectAccess):
                continue
            free = coord.free_symbols
            invalid_syms = free - it_space_syms
            # Before simplification, indirect indexing symbols (indirect0,
            # indirect1, ...) are plain Symbols not yet wrapped in
            # IndirectAccess — allow them through.
            invalid_syms = {
                s for s in invalid_syms if not regex.fullmatch(r"indirect\d+", str(s))
            }
            if invalid_syms:
                raise OpSpecValidationError(
                    op_spec,
                    f"args[{i}].device_coordinates[{coord_idx}] references "
                    f"symbols not in iteration_space",
                    f"Invalid symbols: {invalid_syms}, "
                    f"iteration_space keys: {it_space_syms}",
                    stage,
                )


def _check_tiled_symbols(op_spec: OpSpec, stage: str, loop_depth: int) -> None:
    """OS-6: tiled_symbols entries must reference valid symbols.

    tiled_symbols is list[list[Symbol]] — per-loop-level, innermost first.
    Each symbol must be either an iteration_space key or a minted
    tile-advance symbol (appearing in some arg's device_tile_advance_expr).
    """
    it_space_syms = set(op_spec.iteration_space.keys())

    tile_advance_syms: set[sympy.Symbol] = set()
    for arg in op_spec.args:
        if arg.device_tile_advance_expr is not None:
            tile_advance_syms.update(
                s
                for s in arg.device_tile_advance_expr.free_symbols
                if isinstance(s, sympy.Symbol)
            )

    valid_tiled_syms = (
        it_space_syms | tile_advance_syms | set(op_spec.tiled_symbol_trip_counts.keys())
    )

    if not isinstance(op_spec.tiled_symbols, list):
        raise OpSpecValidationError(
            op_spec,
            "tiled_symbols must be a list",
            f"Got type={type(op_spec.tiled_symbols).__name__}",
            stage,
        )

    for level_idx, level_syms in enumerate(op_spec.tiled_symbols):
        if not isinstance(level_syms, list):
            raise OpSpecValidationError(
                op_spec,
                f"tiled_symbols[{level_idx}] must be a list of Symbols",
                f"Got type={type(level_syms).__name__}",
                stage,
            )
        for sym in level_syms:
            if not isinstance(sym, sympy.Symbol):
                raise OpSpecValidationError(
                    op_spec,
                    f"tiled_symbols[{level_idx}] must contain sympy.Symbol",
                    f"Got {type(sym).__name__}: {sym!r}",
                    stage,
                )
            if sym not in valid_tiled_syms:
                raise OpSpecValidationError(
                    op_spec,
                    f"tiled_symbols[{level_idx}] references symbol not in "
                    f"iteration_space or device_tile_advance_expr",
                    f"Symbol {sym} not in {valid_tiled_syms}",
                    stage,
                )

    if loop_depth > 0 and op_spec.tiled_symbols:
        if len(op_spec.tiled_symbols) != loop_depth:
            logger.debug(
                "OpSpec op=%r has %d tiled_symbols levels but is at "
                "loop_depth=%d (may be valid during construction)",
                op_spec.op,
                len(op_spec.tiled_symbols),
                loop_depth,
            )


def _arg_free_syms(arg: TensorArg) -> set[sympy.Symbol]:
    syms: set[sympy.Symbol] = set()
    for coord in arg.device_coordinates:
        if isinstance(coord, sympy.Expr):
            syms.update(coord.free_symbols)
    return syms


def _arg_stick_dim_count(arg: TensorArg) -> int:
    """Number of stick dims of ``arg`` (2 for a ``[.., 64, 2]`` stick, else 1).

    ``stick_dims_from_size`` only classifies dims and does not validate; a
    malformed stick run is rejected by ``validate_stick_dims``, which raises
    ``Unsupported``. An all-size-1 arg has none (0).
    """
    return len(
        stick_dims_from_size(arg.device_size, arg.device_dtype.elems_per_stick())
    )


def _max_stick_dims(op_spec: OpSpec) -> int:
    """Most stick dims any arg of the op has (2 for a multi-dim stick, else 1)."""
    counts = [_arg_stick_dim_count(a) for a in op_spec.args if a.device_coordinates]
    return max(counts, default=1)


def _arg_stick_syms(arg: TensorArg) -> set[sympy.Symbol]:
    """Stick variables of an arg: the variables of every stick dim.

    A multi-dim stick spans several device dims, so the variables of all of them
    count.
    """
    if not arg.device_coordinates:
        return set()
    dims = stick_dims_from_size(arg.device_size, arg.device_dtype.elems_per_stick())
    if len(dims) <= 1:
        # Single-stick args keep the original contract: the last coordinate.
        return arg.device_coordinates[-1].free_symbols
    return set().union(*(arg.device_coordinates[d].free_symbols for d in dims))


def _stick_coords_str(op_spec: OpSpec) -> str:
    """Stick coordinates of every arg, all stick dims of a multi-dim stick."""
    parts = []
    for arg in op_spec.args:
        if not arg.device_coordinates:
            continue
        dims = stick_dims_from_size(
            arg.device_size, arg.device_dtype.elems_per_stick()
        ) or [len(arg.device_coordinates) - 1]
        parts.append(
            "[" + ", ".join(str(arg.device_coordinates[d]) for d in dims) + "]"
            if len(dims) > 1
            else str(arg.device_coordinates[dims[0]])
        )
    return ", ".join(parts)


def _indirect_index_tensor_names(op_spec: OpSpec) -> set[str]:
    """Return names of index tensors referenced via IndirectAccess in any arg's coords.

    At after_simplification, indirect symbols have been replaced with
    IndirectAccess(tensor_name).  The index tensor is the arg whose name
    appears as the argument to IndirectAccess in another arg's coordinates.
    """
    names: set[str] = set()
    for arg in op_spec.args:
        for coord in arg.device_coordinates:
            if isinstance(coord, sympy.Expr):
                for node in sympy.preorder_traversal(coord):
                    if isinstance(node, IndirectAccess):
                        names.add(str(node.args[0]))
    return names


def _check_index_arrangement(op_spec: OpSpec, stage: str) -> None:
    """The index tensor of an indirect access must be in STANDARD order.

    A gather or scatter reads its index element by element as an address, so a
    staggered index gives each position another position's index.
    ``insert_ea_shuffle`` shuffles a staggered index to STANDARD first, so this
    holds for every index it sees.
    """
    if stage != STICK_STAGE:
        return
    index_tensor_names = _indirect_index_tensor_names(op_spec)
    for arg in op_spec.args:
        if (
            arg.name in index_tensor_names
            and arg.element_arrangement in constants.STAGGERED_EAS
        ):
            raise OpSpecValidationError(
                op_spec,
                "an indirect access reads a staggered index",
                f"index {arg.name} is {arg.element_arrangement.name}",
                stage,
            )


def _check_stick_constraints(op_spec: OpSpec, stage: str) -> None:
    """Verify stick constraints for all op classes.

    Only runs after IndirectAccess substitution (after_simplification and
    later) so that index tensors are identifiable and excluded.
    """
    if stage != STICK_STAGE:
        return

    op = op_spec.op

    if op in MATMUL_OPS:
        _check_stick_matmul(op_spec, stage)
    elif op in NORM_OPS:
        _check_stick_norm(op_spec, stage)
    elif op in TOPK_OPS or op in COUNT_NON_ZERO_OPS:
        _check_stick_topk(op_spec, stage)
    elif op in constants.SCAN_OPS:
        _check_stick_scan(op_spec, stage)
    elif op == constants.RESTICKIFY_OP:
        _check_stick_restickify(op_spec, stage)
    elif op in constants.CONV_OPS:
        # Convolution args stick on different dims by design (input on
        # in-channel, weight on its own dim, output on out-channel), so the
        # all-same rule below does not apply.
        # TODO: add a conv-specific stick check.
        return
    elif op in _pointwise_ops() | DTYPE_OPS | REDUCTION_OPS:
        # The POOL_OPS (avgpoolfwd/maxpoolfwd) are in REDUCTION_OPS but their
        # full constraint (window dims must not appear in the stick) is deferred
        # — _check_stick_all_same only catches the case where different args
        # have different sticks.
        _check_stick_all_same(op_spec, stage)


def _check_stick_all_same(op_spec: OpSpec, stage: str) -> None:
    """All non-index-tensor args must share the same stick symbol.

    Used for pointwise, dtype-cast, and non-topk/norm reduction ops.
    """
    index_tensor_names = _indirect_index_tensor_names(op_spec)
    stick_vars: set[sympy.Symbol] = set()
    for arg in op_spec.args:
        # Gather index args have arg.name set at creation (opspec_name= in
        # create_tensor_arg); args without a name are never index tensors.
        if arg.name is not None and arg.name in index_tensor_names:
            continue
        syms = _arg_stick_syms(arg)
        if not syms:
            continue
        if _arg_stick_dim_count(arg) > 1:
            # A multi-dim stick legitimately has one variable per dim.
            stick_vars |= syms
        else:
            # A single stick keeps the original contract: one variable per arg.
            stick_vars.add(min(syms, key=str))

    if len(stick_vars) > max(_max_stick_dims(op_spec), 1):
        coords_str = _stick_coords_str(op_spec)
        raise OpSpecValidationError(
            op_spec,
            "args have different stick loop variables",
            f"stick symbols={stick_vars!r}; stick coordinates: {coords_str}",
            stage,
        )


def _check_stick_restickify(op_spec: OpSpec, stage: str) -> None:
    """ReStickifyOpHBM: input and output must have different stick symbols."""
    stick_vars: set[sympy.Symbol] = set()
    for arg in op_spec.args:
        syms = _arg_stick_syms(arg)
        if syms:
            stick_vars.add(min(syms, key=str))

    if len(stick_vars) < 2:
        coords_str = _stick_coords_str(op_spec)
        raise OpSpecValidationError(
            op_spec,
            "ReStickifyOpHBM input and output must have different stick loop variables",
            f"stick symbols={stick_vars!r}; stick coordinates: {coords_str}",
            stage,
        )


def _check_stick_norm(op_spec: OpSpec, stage: str) -> None:
    """exx2: the input stick symbol must be the reduction (normalization) symbol.

    The reduction symbol is the free symbol present in input coords but absent
    from output coords.
    """
    input_syms: set[sympy.Symbol] = set()
    for arg in op_spec.args:
        if arg.is_input:
            input_syms.update(_arg_free_syms(arg))

    output_syms: set[sympy.Symbol] = set()
    for arg in op_spec.args:
        if not arg.is_input:
            output_syms.update(_arg_free_syms(arg))

    reduction_syms = input_syms - output_syms
    if not reduction_syms:
        return

    stick_syms: set[sympy.Symbol] = set()
    for arg in op_spec.args:
        if arg.is_input:
            stick_syms.update(_arg_stick_syms(arg))

    if not stick_syms & reduction_syms:
        raise OpSpecValidationError(
            op_spec,
            f"{op_spec.op} stick symbol must be the reduction (normalization) symbol",
            f"stick symbols={stick_syms!r}, reduction symbols={reduction_syms!r}",
            stage,
        )


def _check_stick_topk(op_spec: OpSpec, stage: str) -> None:
    """topkvalue/topkindex (and count_non_zero_*): reduction dim and k dim not in stick.

    For count_non_zero_* the kept size-1 output dim plays the role of k.

    reduction_sym = in input coords, absent from output coords.
    k_sym         = in output coords, absent from input coords (the kept-k axis).
    Any surviving dimension is allowed in the stick.
    """
    input_syms: set[sympy.Symbol] = set()
    for arg in op_spec.args:
        if arg.is_input:
            input_syms.update(_arg_free_syms(arg))

    output_syms: set[sympy.Symbol] = set()
    for arg in op_spec.args:
        if not arg.is_input:
            output_syms.update(_arg_free_syms(arg))

    forbidden_syms = (input_syms - output_syms) | (output_syms - input_syms)
    if not forbidden_syms:
        return

    stick_syms: set[sympy.Symbol] = set()
    for arg in op_spec.args:
        stick_syms.update(_arg_stick_syms(arg))

    bad_syms = stick_syms & forbidden_syms
    if bad_syms:
        reduction_syms = input_syms - output_syms
        k_syms = output_syms - input_syms
        parts = []
        if bad_syms & reduction_syms:
            parts.append(f"reduction symbols {bad_syms & reduction_syms!r}")
        if bad_syms & k_syms:
            parts.append(f"k symbols {bad_syms & k_syms!r}")
        raise OpSpecValidationError(
            op_spec,
            f"{op_spec.op} stick must not contain the reduction or k dimension",
            f"stick contains {' and '.join(parts)}; "
            f"stick symbols={stick_syms!r}, forbidden={forbidden_syms!r}",
            stage,
        )


def _scan_dim_sym(op_spec: OpSpec) -> sympy.Symbol:
    """The iteration symbol a scan op runs along, from op_info['scan_dim']."""
    name = op_spec.op_info.get("scan_dim")
    for sym in op_spec.iteration_space:
        if name is not None and sym.name == name:
            return sym
    raise OpSpecValidationError(
        op_spec,
        "scan op has no scan dim in its iteration space",
        f"op_info scan_dim={name!r}, iteration_space={list(op_spec.iteration_space)}",
        "after_simplification",
    )


def _check_scan_constraints(op_spec: OpSpec, stage: str) -> None:
    """Scan ops: the scanned dim is one iteration dim, and it is not split.

    A prefix scan carries state along its dim, so no core may hold a part of it.
    """
    if op_spec.op not in constants.SCAN_OPS:
        return
    scan_sym = _scan_dim_sym(op_spec)
    _, split = op_spec.iteration_space[scan_sym]
    if split != 1:
        raise OpSpecValidationError(
            op_spec,
            "scan dim must not be split across cores",
            f"scan dim {scan_sym} has split {split}",
            stage,
        )


def _check_stick_scan(op_spec: OpSpec, stage: str) -> None:
    """Scan ops: the scanned dim may not be part of any arg's stick."""
    scan_sym = _scan_dim_sym(op_spec)
    for arg in op_spec.args:
        if scan_sym in _arg_stick_syms(arg):
            raise OpSpecValidationError(
                op_spec,
                "scan dim must not be in the stick",
                f"arg {arg.arg_index} stick {_arg_stick_syms(arg)!r} contains "
                f"scan dim {scan_sym}",
                stage,
            )


def _check_stick_matmul(op_spec: OpSpec, stage: str) -> None:
    """batchmatmul/batchmatmulfp8: verify Input1/Input2/Output stick roles.

    Dimension roles identified by set arithmetic on coord free symbols:
      reduction_sym: in Input1 and Input2, absent from Output
      generated_sym: in Input2 and Output, absent from Input1

    Input2 (y) is the input whose symbols overlap with the output but not the
    other input. Returns early if the two inputs cannot be distinguished
    (symmetric arg symbols — degenerate case).

    When N=1, the generated_sym is constant-folded away; y and output have
    sparse stick layouts and the stick constraint is vacuously satisfied.

    Required stick (innermost coord free symbol):
      Input1: reduction_sym  (all dtypes — for FP8/INT8/INT4 multi-dim sticks
                               the innermost element is still reduction_sym)
      Input2: generated_sym  (all dtypes — innermost element is generated_sym)
                              OR sparse (when N=1)
      Output: generated_sym  (always DF16) OR sparse (when N=1)
    """
    inputs = [a for a in op_spec.args if a.is_input]
    outputs = [a for a in op_spec.args if not a.is_input]

    if len(inputs) < 2 or len(outputs) < 1:
        return

    # When N=1, the N symbol is constant-folded away. Both y and output have
    # sparse stick layouts (device_coordinates[-1] is 0). Skip validation.
    y_stick_coord = (
        inputs[1].device_coordinates[-1]
        if len(inputs[1].device_coordinates) > 0
        else None
    )
    out_stick_coord = (
        outputs[0].device_coordinates[-1]
        if len(outputs[0].device_coordinates) > 0
        else None
    )
    if y_stick_coord == 0 and out_stick_coord == 0:
        return

    out_syms: set[sympy.Symbol] = set()
    for arg in outputs:
        out_syms.update(_arg_free_syms(arg))

    a_syms = _arg_free_syms(inputs[0])
    b_syms = _arg_free_syms(inputs[1])

    gen_from_b = (b_syms & out_syms) - a_syms

    if gen_from_b:
        x_arg, y_arg = inputs[0], inputs[1]
        if len(gen_from_b) > 1:
            # Broadcast-batch case: x is broadcast over an extra dim, so multiple
            # candidates appear in gen_from_b.  The true generated sym is the one
            # on y's stick — layout propagation always puts N there.
            on_y_stick = gen_from_b & _arg_stick_syms(y_arg)
            if len(on_y_stick) == 1:
                gen_from_b = on_y_stick
        generated_sym = min(gen_from_b, key=str)
    else:
        # No generated_sym found — N=1 collapsed or symmetric. Vacuously valid.
        return

    reduction_syms = _arg_free_syms(x_arg) - out_syms
    # If reduction sym is missing (K=1 or constant-folded), skip.
    if not reduction_syms:
        return
    reduction_sym = min(reduction_syms, key=str)

    out_stick: set[sympy.Symbol] = set()
    for arg in outputs:
        out_stick.update(_arg_stick_syms(arg))

    # Only report a violation if the symbol exists in the op but lands in the
    # wrong slot.  If it's absent entirely (constant-folded unit dim), skip that
    # check — it can't be wrong if it isn't there.
    errors = []
    if reduction_sym not in _arg_stick_syms(x_arg):
        errors.append(
            f"Input1 stick must contain reduction_sym={reduction_sym!r}; "
            f"got {_arg_stick_syms(x_arg)!r}"
        )
    if generated_sym not in _arg_stick_syms(y_arg):
        errors.append(
            f"Input2 stick must contain generated_sym={generated_sym!r}; "
            f"got {_arg_stick_syms(y_arg)!r}"
        )
    if generated_sym not in out_stick:
        errors.append(
            f"Output stick must contain generated_sym={generated_sym!r}; "
            f"got {out_stick!r}"
        )

    if errors:
        raise OpSpecValidationError(
            op_spec,
            f"{op_spec.op} stick constraint violated",
            "; ".join(errors),
            stage,
        )


def _check_op_specific_constraints(op_spec: OpSpec, stage: str) -> None:
    """OS-7: Op-specific constraints on arg counts and is_reduction."""
    op = op_spec.op
    n_inputs = sum(1 for a in op_spec.args if a.is_input)
    n_outputs = sum(1 for a in op_spec.args if not a.is_input)

    if op in MATMUL_OPS:
        if n_inputs < 2:
            raise OpSpecValidationError(
                op_spec,
                "matmul ops require at least 2 input TensorArgs",
                f"Got {n_inputs} inputs",
                stage,
            )
        if n_outputs < 1:
            raise OpSpecValidationError(
                op_spec,
                "matmul ops require at least 1 output TensorArg",
                f"Got {n_outputs} outputs",
                stage,
            )
        if not op_spec.is_reduction:
            raise OpSpecValidationError(
                op_spec,
                "matmul ops must have is_reduction=True",
                f"Got is_reduction={op_spec.is_reduction}",
                stage,
            )

    if op in REDUCTION_OPS and not op_spec.is_reduction:
        raise OpSpecValidationError(
            op_spec,
            f"reduction op {op!r} must have is_reduction=True",
            f"Got is_reduction={op_spec.is_reduction}",
            stage,
        )

    if op in _pointwise_ops() and op_spec.is_reduction:
        raise OpSpecValidationError(
            op_spec,
            f"pointwise op {op!r} must have is_reduction=False",
            f"Got is_reduction={op_spec.is_reduction}",
            stage,
        )

    if op in BINARY_OPS and n_inputs < 2:
        raise OpSpecValidationError(
            op_spec,
            f"binary op {op!r} requires at least 2 input TensorArgs",
            f"Got {n_inputs} inputs",
            stage,
        )

    if op == "where3" and n_inputs < 3:
        raise OpSpecValidationError(
            op_spec,
            "where3 requires at least 3 input TensorArgs",
            f"Got {n_inputs} inputs",
            stage,
        )
