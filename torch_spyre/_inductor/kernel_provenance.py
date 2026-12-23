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

"""Stable provenance identity for finalized Spyre kernel bundles.

This module is independent of any profiler transport. It aggregates the
DebugHandles directly attached to finalized OpSpecs and fingerprints the full
OpSpec/LoopSpec tree. Profiler event-name encoding lives in ``profiler_event``;
the provenance sidecar and future structured profiler metadata can therefore
reuse this identity without depending on AIUPTI/Kineto string constraints.

A content hash, rather than a compile-local counter, keeps cache-replayed wrappers
joinable to their persisted sidecars. Version 1 uses an 80-bit digest prefix;
that is sufficient for a compile-scoped kernel population while leaving useful
event-name space for the human-readable ATen summary.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import math
from collections.abc import Iterator, Mapping, Sequence

import sympy

from torch_spyre._inductor.constants import MATMUL_REDUCTION_OPS
from torch_spyre._inductor.core_mapping import (
    core_mappings_equal,
    derive_core_mapping,
)
from torch_spyre._inductor.optimizer.work_division import (
    ExplicitAssignment,
    PartitionAssignment,
    RadixAssignment,
)
from torch_spyre._inductor.op_spec import (
    DebugHandle,
    LoopSpec,
    OpSpec,
    TensorArg,
)


# Bump this only when existing v1 identities would be reinterpreted, or when the
# key width changes. New optional fields may extend identity without a bump when
# they are omitted for all previously representable bundles.
_KERNEL_BUNDLE_KEY_DOMAIN = "spyre-kernel-bundle"
KERNEL_PROVENANCE_KEY_VERSION = 1
KERNEL_PROVENANCE_KEY_BASE32_WIDTH = 16
_KERNEL_PROVENANCE_KEY_ALPHABET = frozenset("abcdefghijklmnopqrstuvwxyz234567")

_SYMBOL_BOUNDS_TYPE = "dict[str, tuple[int, int]]"
_EXPECTED_OP_SPEC_SCHEMA = {
    "op": "str",
    "is_reduction": "bool",
    "iteration_space": "dict[Symbol, tuple[Expr, int]]",
    "args": "Sequence[TensorArg]",
    "op_info": "dict[str, Any]",
    "tiled_symbols": "list[list[Symbol]]",
    "core_id_to_work_slice": "dict[Symbol, Expr] | None",
    "tiled_symbol_trip_counts": "dict[Symbol, int]",
    "node_output_ranges": "tuple[Expr, ...] | None",
    "completed_producer_cores": "tuple[int, ...]",
    "completed_reduction_positions": "tuple[int, ...]",
    "debug_handle": "DebugHandle | None",
}
_EXPECTED_TENSOR_ARG_SCHEMA = {
    "is_input": "bool",
    "arg_index": "int",
    "device_dtype": "DataFormats",
    "device_size": "list[int]",
    "device_coordinates": "list[Expr]",
    "allocation": "dict[str, Any]",
    "name": "str | None",
    "device_tile_advance_expr": "Expr | None",
    "element_arrangement": "ElementArrangement",
    "work_division": "CoreAssignment | None",
    "kernel_local": "bool",
    "replicated_scalar": "bool",
    "non_unified_shard_bytes": "int",
    "non_unified_shard_dim": "Symbol | None",
    "non_unified_offset_bytes": "int",
    "stride_map": "list[int] | None",
    "mask_value": "float | None",
}
# A tensor's work division is one of the concrete core assignments. Its
# canonical form is the ``work_slices``, ``core_id_to_work_slice`` and
# ``num_cores`` it reads from these fields.
_EXPECTED_RADIX_ASSIGNMENT_SCHEMA = {
    "division": "CoreDivision",
    "order": "tuple[Symbol, ...]",
    "contiguous": "Symbol | None",
    "num_cores": "int | None",
}
_EXPECTED_PARTITION_ASSIGNMENT_SCHEMA = {
    "division": "CoreDivision",
    "order": "tuple[Symbol, ...]",
    "num_cores": "int | None",
}
_EXPECTED_EXPLICIT_ASSIGNMENT_SCHEMA = {
    "division": "CoreDivision",
    "slots": "tuple[tuple[Symbol, Expr], ...]",
    "num_cores": "int | None",
}
_EXPECTED_LOOP_SPEC_SCHEMA = {
    "count": "Expr",
    "body": "list[Any]",
    "count_symbol_bounds": _SYMBOL_BOUNDS_TYPE,
    "count_symbol_sources": _SYMBOL_BOUNDS_TYPE,
    "count_from_buffer": "CountSource | None",
    # Compile time only: always None in a finished kernel (codegen refuses
    # one that is not), so it never enters the bundle key.
    "pending_count_source": "tuple | None",
}


@dataclasses.dataclass(frozen=True)
class KernelProvenanceDescriptor:
    """Immutable identity and direct provenance links for one kernel bundle.

    ``key`` fingerprints the finalized OpSpec tree, including each OpSpec's
    directly attached DebugHandle ID. ``debug_handle_ids`` is the ordered,
    deduplicated set exposed to profiler consumers; recursive ``fused_from``
    lineage remains in the handle records. Because handle IDs derive from
    source metadata, IR names, and fused constituent IDs, key stability is
    scoped to equivalent recompiles in the same source/toolchain context, not
    source relocation.
    ``aten_ops`` contains sorted,
    deduplicated ATen names for human-readable consumers; it is not identity.
    """

    key: str
    debug_handle_ids: tuple[str, ...]
    aten_ops: tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            len(self.key) != KERNEL_PROVENANCE_KEY_BASE32_WIDTH
            or not set(self.key) <= _KERNEL_PROVENANCE_KEY_ALPHABET
        ):
            raise ValueError("kernel provenance key is not canonical lowercase base32")


def build_kernel_provenance_descriptor(
    specs: Sequence[OpSpec | LoopSpec],
) -> KernelProvenanceDescriptor:
    """Build the provenance identity for a finalized OpSpec tree.

    Nested ``LoopSpec`` bodies are traversed depth-first. Repeated IDs are
    deduplicated without sorting so the descriptor retains deterministic
    compiler emission order. A valid bundle always has an identity, even when
    no OpSpec carries a DebugHandle.
    """
    _validate_finalized_schema()
    handles = _deduplicate_handles(_iter_debug_handles(specs))
    handle_ids = tuple(str(handle.id) for handle in handles)
    key = _kernel_bundle_key(specs)
    return KernelProvenanceDescriptor(
        key=key,
        debug_handle_ids=handle_ids,
        aten_ops=_collect_aten_ops(handles),
    )


def _iter_debug_handles(
    specs: Sequence[OpSpec | LoopSpec],
) -> Iterator[DebugHandle]:
    for spec in specs:
        if isinstance(spec, OpSpec):
            if spec.debug_handle is not None:
                yield spec.debug_handle
        elif isinstance(spec, LoopSpec):
            yield from _iter_debug_handles(spec.body)
        else:
            raise TypeError(
                f"Unsupported finalized kernel spec: {type(spec).__qualname__}"
            )


def _deduplicate_handles(handles: Iterator[DebugHandle]) -> tuple[DebugHandle, ...]:
    # IDs hash structured source, ATen op, ordered IR chain, and ordered fused IDs.
    unique: list[DebugHandle] = []
    seen_ids: set[int] = set()
    for handle in handles:
        if handle.id not in seen_ids:
            unique.append(handle)
            seen_ids.add(handle.id)
    return tuple(unique)


def _collect_aten_ops(handles: tuple[DebugHandle, ...]) -> tuple[str, ...]:
    """Collect recursive ATen lineage once per stable handle ID."""
    names: set[str] = set()
    seen_ids: set[int] = set()

    def collect(handle: DebugHandle) -> None:
        if handle.id in seen_ids:
            return
        seen_ids.add(handle.id)
        if handle.aten_op is not None:
            names.add(handle.aten_op)
        for constituent in handle.fused_from:
            collect(constituent)

    for handle in handles:
        collect(handle)
    return tuple(sorted(names))


def _kernel_bundle_key(specs: Sequence[OpSpec | LoopSpec]) -> str:
    """Fingerprint the complete finalized OpSpec tree.

    The canonical payload contains execution-relevant OpSpec/LoopSpec structure
    and the directly attached handle ID at every OpSpec position. It excludes
    Python identities, temporary output paths, generated kernel counters, and
    runtime launch state. Changes that reinterpret existing canonical payloads
    require a visible format version bump.
    """
    payload = {
        "domain": _KERNEL_BUNDLE_KEY_DOMAIN,
        "version": KERNEL_PROVENANCE_KEY_VERSION,
        "specs": [_canonical_spec(spec) for spec in specs],
    }
    digest = hashlib.sha256(_canonical_json(payload).encode("ascii")).digest()
    encoded = base64.b32encode(digest).decode("ascii").rstrip("=").lower()
    return encoded[:KERNEL_PROVENANCE_KEY_BASE32_WIDTH]


def _validate_finalized_schema() -> None:
    """Reject finalized execution-schema drift omitted from the bundle key."""
    # DebugHandle is intentionally not guarded here. Its content-hashed ``id``
    # is the only handle field in bundle identity, so provenance metadata can
    # evolve without changing the finalized execution-schema format.
    schemas = (
        (OpSpec, _EXPECTED_OP_SPEC_SCHEMA),
        (TensorArg, _EXPECTED_TENSOR_ARG_SCHEMA),
        (RadixAssignment, _EXPECTED_RADIX_ASSIGNMENT_SCHEMA),
        (PartitionAssignment, _EXPECTED_PARTITION_ASSIGNMENT_SCHEMA),
        (ExplicitAssignment, _EXPECTED_EXPLICIT_ASSIGNMENT_SCHEMA),
        (LoopSpec, _EXPECTED_LOOP_SPEC_SCHEMA),
    )
    for schema, expected_schema in schemas:
        actual_schema = {field.name: field.type for field in dataclasses.fields(schema)}
        actual_fields = set(actual_schema)
        expected_fields = set(expected_schema)
        added = sorted(actual_fields - expected_fields)
        removed = sorted(expected_fields - actual_fields)
        changed = sorted(
            name
            for name in actual_fields & expected_fields
            if actual_schema[name] != expected_schema[name]
        )
        if not added and not removed and not changed:
            continue
        raise TypeError(
            f"{schema.__name__} schema changed; update kernel provenance "
            f"canonicalization (added={added}, removed={removed}, "
            f"changed={changed})"
        )


def _canonical_spec(spec: object) -> object:
    if isinstance(spec, OpSpec):
        result = {
            "kind": "op",
            "op": spec.op,
            "is_reduction": spec.is_reduction,
            # Iteration-space order determines generated loop dimensions.
            "iteration_space": [
                [
                    _canonical_value(symbol),
                    _canonical_value(extent),
                    _canonical_value(work_division),
                ]
                for symbol, (extent, work_division) in spec.iteration_space.items()
            ],
            "args": [_canonical_tensor_arg(arg) for arg in spec.args],
            "op_info": _canonical_value(spec.op_info),
            "tiled_symbols": [
                [_canonical_value(symbol) for symbol in level]
                for level in spec.tiled_symbols
            ],
            "tiled_symbol_trip_counts": _canonical_value(spec.tiled_symbol_trip_counts),
            "node_output_ranges": _canonical_value(spec.node_output_ranges),
            # Preserve position and multiplicity in the bundle fingerprint.
            # The descriptor separately deduplicates its consumer-facing list.
            "debug_handle_id": (
                str(spec.debug_handle.id) if spec.debug_handle is not None else None
            ),
        }
        # Preserve existing v1 identities when the explicit mapping is exactly
        # the mapping older codegen would have derived. Only a non-canonical
        # assignment adds information to the bundle identity.
        if spec.core_id_to_work_slice is not None and not _is_canonical_core_mapping(
            spec
        ):
            result["core_id_to_work_slice"] = _canonical_value(
                spec.core_id_to_work_slice
            )
        if spec.completed_producer_cores:
            result["completed_producer_cores"] = _canonical_value(
                spec.completed_producer_cores
            )
        if spec.completed_reduction_positions:
            result["completed_reduction_positions"] = _canonical_value(
                spec.completed_reduction_positions
            )
        return result
    if isinstance(spec, LoopSpec):
        result = {
            "kind": "loop",
            "count": _canonical_value(spec.count),
            "body": [_canonical_spec(child) for child in spec.body],
        }
        # Present only when there is something to carry, the same way
        # completed_producer_cores is handled above. A concrete loop has no
        # bounds, so its bundle key is unchanged by this field existing, which
        # matters because that key names every profiler event and a symbolic
        # feature should not rename them for kernels that are not symbolic. Two
        # loops that differ by having bounds still get different keys, so the
        # discriminating power is the same.
        if spec.count_symbol_bounds:
            result["count_symbol_bounds"] = _canonical_value(spec.count_symbol_bounds)
        if spec.count_symbol_sources:
            result["count_symbol_sources"] = _canonical_value(spec.count_symbol_sources)
        # Same rule: absent for a loop without one, so existing keys are kept.
        if spec.count_from_buffer is not None:
            result["count_from_buffer"] = _canonical_value(
                dataclasses.asdict(spec.count_from_buffer)
            )
        return result
    raise TypeError(f"Unsupported finalized kernel spec: {type(spec).__qualname__}")


def _is_canonical_core_mapping(spec: OpSpec) -> bool:
    dims = tuple(spec.iteration_space)
    splits = tuple(int(spec.iteration_space[dim][1]) for dim in dims)
    contiguous_dim = dims[-1] if dims and spec.op in MATMUL_REDUCTION_OPS else None
    expected = derive_core_mapping(
        dims,
        splits,
        math.prod(splits),
        contiguous_dim=contiguous_dim,
    )
    return core_mappings_equal(
        spec.core_id_to_work_slice or {}, expected, math.prod(splits)
    )


def _canonical_tensor_arg(arg: TensorArg) -> object:
    result = {
        "is_input": arg.is_input,
        "arg_index": arg.arg_index,
        "device_dtype": str(arg.device_dtype),
        "device_size": _canonical_value(arg.device_size),
        "device_coordinates": _canonical_value(arg.device_coordinates),
        "allocation": _canonical_value(arg.allocation),
        "name": arg.name,
        "device_tile_advance_expr": _canonical_value(arg.device_tile_advance_expr),
        "element_arrangement": arg.element_arrangement.name,
    }
    # Preserve existing v1 identities for ordinary tensors. Ownership changes
    # execution only when a relayout tensor carries an explicit override.
    if arg.work_division is not None:
        result["work_division"] = {
            "work_slices": _canonical_value(arg.work_division.work_slices),
            "core_id_to_work_slice": _canonical_value(
                arg.work_division.core_id_to_work_slice
            ),
            "num_cores": arg.work_division.num_cores,
        }
    # Emitted only when True, so buffers that never set it -- all of the SDSC path --
    # keep the exact key they had before this field existed.
    if arg.kernel_local:
        result["kernel_local"] = True
    # Same rule, same reason: only set on the KTIR path, so an SDSC identity is
    # unchanged.  It belongs in the identity at all because it changes what the
    # emitter reads out of the buffer -- one lane or the whole stick.
    if arg.replicated_scalar:
        result["replicated_scalar"] = True
    if arg.non_unified_shard_bytes:
        result["non_unified_shard_bytes"] = arg.non_unified_shard_bytes
    # Same rule as shard_bytes: sharded kernels only.  The shard dim changes
    # the emitted SDSC (which dim the split lands on), so it belongs in the
    # identity; ordinary tensors keep their exact pre-field key.
    if arg.non_unified_shard_dim is not None:
        result["non_unified_shard_dim"] = _canonical_value(arg.non_unified_shard_dim)
    # Same rule again: a box read of sharded storage only.  The offset is
    # baked into the bundle's start addresses, so two boxes of one tensor at
    # different offsets are different kernels.
    if arg.non_unified_offset_bytes:
        result["non_unified_offset_bytes"] = arg.non_unified_offset_bytes
    # stride_map is left out: it only guides binding the coordinates, so its
    # effect is already in device_coordinates.
    return result


def _canonical_value(value: object) -> object:
    """Convert finalized schema values to deterministic JSON primitives."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        # hex() preserves exact finite values and signed zero without depending
        # on JSON float formatting.
        return {"float": value.hex()}
    if isinstance(value, sympy.Basic):
        return {"sympy": sympy.srepr(value)}
    if isinstance(value, Mapping):
        items = [
            [_canonical_value(key), _canonical_value(item)]
            for key, item in value.items()
        ]
        items.sort(key=lambda pair: _canonical_json(pair[0]))
        return {"mapping": items}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_canonical_value(item) for item in value]
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    raise TypeError(
        "Unsupported value in finalized OpSpec bundle: "
        f"{type(value).__module__}.{type(value).__qualname__}"
    )


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
