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

"""Device-free tests for kernel provenance identity and event transport."""

import ctypes
import dataclasses
import os
import types
from unittest.mock import patch

import pytest

import torch  # noqa: F401
from sympy import Integer, Symbol, sympify
from torch._inductor.utils import IndentedBuffer

from torch_spyre._C import (
    DataFormats,
    ElementArrangement,
    extract_kernel_provenance_key as extract_kernel_provenance_key_cpp,
    SymbolicArgKind,
)
from torch_spyre._inductor.codegen.compute_ops import SymbolKind
from torch_spyre._inductor.op_spec import (
    CountSource,
    DebugHandle,
    IndirectAccess,
    LoopSpec,
    OpSpec,
    SourceLoc,
    TensorArg,
    TensorWorkDivision,
)
from torch_spyre._inductor.kernel_provenance import (
    build_kernel_provenance_descriptor,
    KernelProvenanceDescriptor,
    KERNEL_PROVENANCE_KEY_BASE32_WIDTH,
    KERNEL_PROVENANCE_KEY_VERSION,
)
from torch_spyre._inductor.profiler_event import (
    extract_kernel_provenance_key,
    format_kernel_provenance_event_name,
)
from torch_spyre._inductor.spyre_kernel import _codegen_op_spec_list
from torch_spyre.execution import async_compile
from torch_spyre.execution.async_compile import SpyreAsyncCompile
from torch_spyre.execution.kernel_runner import SpyreSDSCKernelRunner
from utils_inductor import mock_backend_compiler


def _handle(
    handle_id: int,
    *,
    aten_op: str | None = "aten.mm.default",
    source: SourceLoc | None = SourceLoc("/workspace/model.py", 117),
    fused_from: tuple[DebugHandle, ...] = (),
) -> DebugHandle:
    return DebugHandle(
        id=handle_id,
        source=source,
        aten_op=aten_op,
        ir_chain=(f"op{handle_id}",),
        fused_from=fused_from,
    )


def _op(
    handle: DebugHandle | None,
    *,
    op: str = "identity",
    iteration_space=None,
    args=(),
    op_info=None,
    tiled_symbols=None,
    tiled_symbol_trip_counts=None,
    node_output_ranges=None,
    completed_producer_cores=(),
    completed_reduction_positions=(),
) -> OpSpec:
    return OpSpec(
        op=op,
        is_reduction=False,
        iteration_space={} if iteration_space is None else iteration_space,
        args=list(args),
        op_info={} if op_info is None else op_info,
        tiled_symbols=[] if tiled_symbols is None else tiled_symbols,
        tiled_symbol_trip_counts=(
            {} if tiled_symbol_trip_counts is None else tiled_symbol_trip_counts
        ),
        node_output_ranges=node_output_ranges,
        completed_producer_cores=completed_producer_cores,
        completed_reduction_positions=completed_reduction_positions,
        debug_handle=handle,
    )


def _event_name(
    descriptor: KernelProvenanceDescriptor,
) -> str:
    return format_kernel_provenance_event_name(descriptor)


def _generated_wrapper_roundtrip(specs):
    """Serialize and reconstruct specs through the generated-wrapper seam."""

    def sympy_str(value):
        if isinstance(value, IndirectAccess):
            name_sym = value.args[0]
            return f"IndirectAccess('{name_sym}')"
        return "sympify('" + str(value) + "')"

    buf = IndentedBuffer()
    buf.writeline("[")
    with buf.indent():
        _codegen_op_spec_list(specs, buf, sympy_str)
    buf.writeline("]")
    namespace = {
        "DataFormats": DataFormats,
        "DebugHandle": DebugHandle,
        "ElementArrangement": ElementArrangement,
        "IndirectAccess": IndirectAccess,
        "LoopSpec": LoopSpec,
        "OpSpec": OpSpec,
        "SourceLoc": SourceLoc,
        "TensorArg": TensorArg,
        "sympify": sympify,
    }
    return eval(buf.getvalue(), namespace)  # noqa: S307


class TestKernelProvenanceDescriptor:
    def test_completed_reduction_route_changes_bundle_identity(self):
        ordinary = build_kernel_provenance_descriptor([_op(None)])
        routed = build_kernel_provenance_descriptor(
            [_op(None, completed_producer_cores=(3,))]
        )

        assert ordinary.key != routed.key

    def test_reduction_positions_change_bundle_identity(self):
        def key(positions):
            return build_kernel_provenance_descriptor(
                [
                    _op(
                        None,
                        completed_producer_cores=(1, 3),
                        completed_reduction_positions=positions,
                    )
                ]
            ).key

        assert key((0, 1, 0, 1)) != key((1, 0, 1, 0))

    def test_completed_reduction_route_survives_generated_wrapper(self):
        producers = (3, 7)
        positions = (0, 0, 0, 1, 0, 0, 0, 1)

        (result,) = _generated_wrapper_roundtrip(
            [
                _op(
                    None,
                    completed_producer_cores=producers,
                    completed_reduction_positions=positions,
                )
            ]
        )

        assert result.completed_producer_cores == producers
        assert result.completed_reduction_positions == positions

    def test_device_read_count_changes_bundle_identity(self):
        def key(source):
            loop = LoopSpec(
                count=Integer(4), body=[_op(None)], count_from_buffer=source
            )
            return build_kernel_provenance_descriptor([_op(None), loop]).key

        plain = key(None)
        at_0 = key(CountSource(pool_offset=0, max_value=4))
        at_128 = key(CountSource(pool_offset=128, max_value=4))

        assert len({plain, at_0, at_128}) == 3

    def test_device_read_count_strides_change_bundle_identity(self):
        def key(strides):
            source = CountSource(pool_offset=0, max_value=4, outer_strides=strides)
            loop = LoopSpec(
                count=Integer(4), body=[_op(None)], count_from_buffer=source
            )
            return build_kernel_provenance_descriptor([_op(None), loop]).key

        assert len({key(()), key((128,)), key((512, 128))}) == 3

    def test_builds_bundle_identity_without_handles(self):
        specs = [
            _op(None),
            LoopSpec(count=Integer(2), body=[_op(None)]),
        ]

        descriptor = build_kernel_provenance_descriptor(specs)

        assert descriptor.debug_handle_ids == ()
        assert descriptor.aten_ops == ()
        assert _event_name(descriptor) == (
            f"spyre_kernel_v{KERNEL_PROVENANCE_KEY_VERSION}_fused_unknown_{descriptor.key}"
        )

    def test_collects_nested_handles_in_order_and_deduplicates_ids(self):
        first = _handle(9)
        second = _handle(12, aten_op="aten.add.Tensor")
        specs = [
            _op(first),
            LoopSpec(
                count=Integer(4),
                body=[
                    _op(second),
                    LoopSpec(count=Integer(2), body=[_op(first)]),
                ],
            ),
        ]

        descriptor = build_kernel_provenance_descriptor(specs)

        assert descriptor is not None
        assert descriptor.debug_handle_ids == ("9", "12")
        assert descriptor.aten_ops == ("aten.add.Tensor", "aten.mm.default")
        assert extract_kernel_provenance_key(_event_name(descriptor)) == descriptor.key
        assert not hasattr(descriptor, "fusion_context")

    def test_is_deterministic_and_order_sensitive(self):
        first = _handle(9)
        second = _handle(12)
        forward = build_kernel_provenance_descriptor([_op(first), _op(second)])
        independently_reconstructed = build_kernel_provenance_descriptor(
            [_op(_handle(9)), _op(_handle(12))]
        )
        reverse = build_kernel_provenance_descriptor([_op(second), _op(first)])

        assert independently_reconstructed == forward
        assert forward.key == "3nn5uq6adb74jsx3"
        assert reverse.key != forward.key
        assert len(forward.key) == KERNEL_PROVENANCE_KEY_BASE32_WIDTH
        assert set(forward.key) <= set("abcdefghijklmnopqrstuvwxyz234567")

    def test_distinguishes_structures_with_the_same_handle_set(self):
        handle = _handle(9)
        flat = build_kernel_provenance_descriptor([_op(handle)])
        different_op = build_kernel_provenance_descriptor([_op(handle, op="add")])
        looped = build_kernel_provenance_descriptor(
            [LoopSpec(count=Integer(2), body=[_op(handle)])]
        )
        repeated_op = build_kernel_provenance_descriptor([_op(handle), _op(handle)])

        descriptors = (flat, different_op, looped, repeated_op)
        assert all(descriptor is not None for descriptor in descriptors)
        assert len({descriptor.key for descriptor in descriptors if descriptor}) == 4
        assert all(
            descriptor.debug_handle_ids == ("9",)
            for descriptor in descriptors
            if descriptor
        )

    def test_canonicalizes_real_tensor_args_and_unordered_metadata(self):
        handle = _handle(9)
        c0 = Symbol("c0")
        arg = TensorArg(
            is_input=True,
            arg_index=0,
            device_dtype=DataFormats.SEN169_FP16,
            device_size=[2, 64],
            device_coordinates=[Integer(0), c0],
            allocation={"hbm": 0},
            name="arg0",
        )
        first = _op(
            handle,
            iteration_space={c0: (Integer(128), 1)},
            args=(arg,),
            op_info={"constants": {"alpha": 1.0, "beta": Integer(2)}},
        )
        reordered_metadata = _op(
            handle,
            iteration_space={c0: (Integer(128), 1)},
            args=(arg,),
            op_info={"constants": {"beta": Integer(2), "alpha": 1.0}},
        )
        changed_shape = dataclasses.replace(
            first,
            args=[dataclasses.replace(arg, device_size=[4, 64])],
        )
        changed_arrangement = dataclasses.replace(
            first,
            args=[
                dataclasses.replace(arg, element_arrangement=ElementArrangement.EXX2)
            ],
        )
        owned_arg = dataclasses.replace(
            arg,
            work_division=TensorWorkDivision({c0: 2}, {c0: Symbol("core_id")}),
        )
        changed_owner = dataclasses.replace(first, args=[owned_arg])
        changed_owner_cores = dataclasses.replace(
            first,
            args=[
                dataclasses.replace(
                    arg,
                    work_division=TensorWorkDivision(
                        {c0: 2}, {c0: Symbol("core_id")}, num_cores=4
                    ),
                )
            ],
        )
        changed_core_mapping = dataclasses.replace(
            first, core_id_to_work_slice={c0: Integer(1)}
        )
        canonical_core_mapping = dataclasses.replace(
            first, core_id_to_work_slice={c0: Integer(0)}
        )

        first_descriptor = build_kernel_provenance_descriptor([first])
        reordered_descriptor = build_kernel_provenance_descriptor([reordered_metadata])
        changed_descriptor = build_kernel_provenance_descriptor([changed_shape])
        changed_arrangement_descriptor = build_kernel_provenance_descriptor(
            [changed_arrangement]
        )
        changed_owner_descriptor = build_kernel_provenance_descriptor([changed_owner])
        changed_owner_cores_descriptor = build_kernel_provenance_descriptor(
            [changed_owner_cores]
        )
        changed_core_mapping_descriptor = build_kernel_provenance_descriptor(
            [changed_core_mapping]
        )
        canonical_core_mapping_descriptor = build_kernel_provenance_descriptor(
            [canonical_core_mapping]
        )

        assert first_descriptor is not None
        assert reordered_descriptor is not None
        assert changed_descriptor is not None
        assert changed_arrangement_descriptor is not None
        assert changed_owner_descriptor is not None
        assert reordered_descriptor.key == first_descriptor.key
        assert changed_descriptor.key != first_descriptor.key
        assert changed_arrangement_descriptor.key != first_descriptor.key
        assert changed_owner_descriptor.key != first_descriptor.key
        assert changed_owner_cores_descriptor.key != changed_owner_descriptor.key
        assert changed_core_mapping_descriptor.key != first_descriptor.key
        assert canonical_core_mapping_descriptor.key == first_descriptor.key

    def test_pins_rich_canonical_bundle_key(self):
        c0 = Symbol("c0")
        index = Symbol("index")
        constituent = _handle(8, aten_op="aten.permute.default")
        handle = _handle(9, fused_from=(constituent,))
        arg = TensorArg(
            is_input=True,
            arg_index=0,
            device_dtype=DataFormats.SEN169_FP16,
            device_size=[2, 64],
            device_coordinates=[IndirectAccess(index), c0],
            allocation={"hbm_pool": {"offset": 4096}},
            element_arrangement=ElementArrangement.EXX2,
            name="arg0",
            device_tile_advance_expr=64 * c0,
        )
        spec = _op(
            handle,
            op="add",
            iteration_space={c0: (Integer(128), 2)},
            args=(arg,),
            op_info={
                "alpha": 1.5,
                "mask": b"\x00\xff",
                "expression": c0 + 1,
            },
            tiled_symbols=[[c0]],
            tiled_symbol_trip_counts={c0: 4},
            node_output_ranges=(Integer(1), Integer(2), c0, Integer(64)),
        )

        descriptor = build_kernel_provenance_descriptor(
            [LoopSpec(count=Integer(4), body=[spec])]
        )

        assert descriptor.debug_handle_ids == ("9",)
        assert descriptor.aten_ops == (
            "aten.mm.default",
            "aten.permute.default",
        )
        assert descriptor.key == "spw6vyuxztgfdllj"

    def test_generated_wrapper_roundtrip_reproduces_descriptor(self):
        constituent = _handle(8, aten_op="aten.permute.default")
        handle = _handle(9, fused_from=(constituent,))
        c0 = Symbol("c0")
        arg = TensorArg(
            is_input=True,
            arg_index=0,
            device_dtype=DataFormats.SEN169_FP16,
            device_size=[2, 64],
            device_coordinates=[Integer(0), c0],
            allocation={"hbm": 0},
            element_arrangement=ElementArrangement.DL16_TO_FP32,
            name="arg0",
        )
        specs = [
            LoopSpec(
                count=Integer(2),
                body=[
                    _op(
                        handle,
                        op="add",
                        iteration_space={c0: (Integer(128), 1)},
                        args=(arg,),
                        op_info={"constants": {"alpha": 1.0}},
                        tiled_symbols=[[c0]],
                        tiled_symbol_trip_counts={c0: 2},
                        node_output_ranges=(Integer(1), Integer(2), c0),
                    )
                ],
            )
        ]

        original = build_kernel_provenance_descriptor(specs)
        reconstructed = build_kernel_provenance_descriptor(
            _generated_wrapper_roundtrip(specs)
        )

        assert original is not None
        assert reconstructed == original

    @pytest.mark.parametrize(
        "changed_schema", [OpSpec, TensorArg, TensorWorkDivision, LoopSpec]
    )
    def test_rejects_finalized_schema_drift(self, changed_schema):
        real_fields = dataclasses.fields

        def fields_with_future_field(schema):
            fields = real_fields(schema)
            if schema is changed_schema:
                return (
                    *fields,
                    types.SimpleNamespace(name="future_field", type="object"),
                )
            return fields

        with (
            patch(
                "torch_spyre._inductor.kernel_provenance.dataclasses.fields",
                side_effect=fields_with_future_field,
            ),
            pytest.raises(
                TypeError,
                match=rf"{changed_schema.__name__} schema changed.*future_field",
            ),
        ):
            build_kernel_provenance_descriptor([_op(_handle(1))])

    @pytest.mark.parametrize(
        ("changed_schema", "field_name"),
        [
            (OpSpec, "iteration_space"),
            (TensorArg, "device_coordinates"),
            (TensorWorkDivision, "work_slices"),
            (LoopSpec, "body"),
        ],
    )
    def test_rejects_finalized_schema_type_drift(self, changed_schema, field_name):
        real_fields = dataclasses.fields

        def fields_with_changed_type(schema):
            fields = real_fields(schema)
            if schema is not changed_schema:
                return fields
            return tuple(
                types.SimpleNamespace(
                    name=field.name,
                    type="future_type" if field.name == field_name else field.type,
                )
                for field in fields
            )

        with (
            patch(
                "torch_spyre._inductor.kernel_provenance.dataclasses.fields",
                side_effect=fields_with_changed_type,
            ),
            pytest.raises(
                TypeError,
                match=rf"{changed_schema.__name__} schema changed.*{field_name}",
            ),
        ):
            build_kernel_provenance_descriptor([_op(_handle(1))])

    def test_descriptor_is_frozen(self):
        descriptor = build_kernel_provenance_descriptor([_op(_handle(1))])

        assert descriptor is not None
        with pytest.raises(dataclasses.FrozenInstanceError):
            descriptor.key = "a" * KERNEL_PROVENANCE_KEY_BASE32_WIDTH  # type: ignore[misc]


class TestKernelProvenanceEventName:
    def test_uses_aten_only_display_without_source_location(self):
        handle = _handle(
            42,
            source=SourceLoc("/private/workspace/model.py", 117),
        )

        descriptor = build_kernel_provenance_descriptor([_op(handle), _op(handle)])

        assert descriptor is not None
        assert (
            _event_name(descriptor)
            == f"spyre_kernel_v{KERNEL_PROVENANCE_KEY_VERSION}_fused_mm_{descriptor.key}"
        )
        assert "model" not in _event_name(descriptor)
        assert "117" not in _event_name(descriptor)

    def test_summarizes_conflicting_handles_without_choosing_a_primary(self):
        specs = [
            _op(_handle(1, source=SourceLoc("first.py", 10))),
            _op(
                _handle(
                    2,
                    aten_op="aten.add.Tensor",
                    source=SourceLoc("second.py", 20),
                )
            ),
        ]

        descriptor = build_kernel_provenance_descriptor(specs)

        assert descriptor is not None
        assert _event_name(descriptor) == (
            f"spyre_kernel_v{KERNEL_PROVENANCE_KEY_VERSION}_fused_add_mm_{descriptor.key}"
        )

    def test_uses_recursive_fused_constituents_for_display_only(self):
        constituent = _handle(1, source=SourceLoc("first.py", 10))
        fused = _handle(
            2,
            aten_op=None,
            source=None,
            fused_from=(constituent,),
        )

        descriptor = build_kernel_provenance_descriptor([_op(fused)])

        assert descriptor is not None
        assert descriptor.debug_handle_ids == ("2",)
        assert descriptor.aten_ops == ("aten.mm.default",)
        assert (
            _event_name(descriptor)
            == f"spyre_kernel_v{KERNEL_PROVENANCE_KEY_VERSION}_fused_mm_{descriptor.key}"
        )

    def test_uses_unknown_label_when_no_aten_name_exists(self):
        descriptor = build_kernel_provenance_descriptor(
            [_op(_handle(1, aten_op=None, source=None))]
        )

        assert descriptor is not None
        assert _event_name(descriptor) == (
            f"spyre_kernel_v{KERNEL_PROVENANCE_KEY_VERSION}_fused_unknown_{descriptor.key}"
        )

    def test_sanitizes_and_bounds_name_with_step_suffix_reservation(self):
        long_component = "α/" + "very-long-name." * 20
        handle = _handle(
            7,
            aten_op=f"aten.{long_component}.default",
            source=SourceLoc(f"/tmp/{long_component}.py", 123456),
        )

        descriptor = build_kernel_provenance_descriptor([_op(handle)])

        assert descriptor is not None
        assert _event_name(descriptor).isascii()
        # PR #2930 uses size_t for this JobPlan command index. Match the local
        # extension ABI instead of assuming that every target uses 64-bit size_t.
        size_t_bits = ctypes.sizeof(ctypes.c_size_t) * 8
        largest_step_suffix = f"#{(1 << size_t_bits) - 1}"
        final_name = f"{_event_name(descriptor)}{largest_step_suffix}"
        assert len(final_name.encode("ascii")) <= 127
        assert descriptor.key in final_name

    @pytest.mark.parametrize(
        "key",
        [
            "a" * (KERNEL_PROVENANCE_KEY_BASE32_WIDTH - 1),
            "a" * (KERNEL_PROVENANCE_KEY_BASE32_WIDTH + 1),
            "A" * KERNEL_PROVENANCE_KEY_BASE32_WIDTH,
            "1" * KERNEL_PROVENANCE_KEY_BASE32_WIDTH,
        ],
    )
    def test_rejects_noncanonical_descriptor_key(self, key):
        with pytest.raises(ValueError, match="not canonical lowercase base32"):
            KernelProvenanceDescriptor(key, (), ())

    def test_cpp_parser_literals_match_python_constants(self):
        """The C++ parser hardcodes these; see kernel_provenance_registry.cpp.

        A constant bump must update both sides in the same change.
        """
        assert KERNEL_PROVENANCE_KEY_VERSION == 1
        assert KERNEL_PROVENANCE_KEY_BASE32_WIDTH == 16

    @pytest.mark.parametrize(
        ("event_name", "expected"),
        [
            ("spyre_kernel_v1_fused_mm_aaaaaaaaaaaaaaaa", "a" * 16),
            ("spyre_kernel_v1_fused_mm_aaaaaaaaaaaaaaaa#17", "a" * 16),
            ("sdsc_mm_0", None),
            ("spyre_kernel_fused_mm_aaaaaaaaaaaaaaaa", None),
            ("spyre_kernel_v2_fused_mm_aaaaaaaaaaaaaaaa", None),
            ("spyre_kernel_v1_fused_mm_short", None),
            ("spyre_kernel_v1_fused_mm_aaaaaaaaaaaaaaa", None),
            ("spyre_kernel_v1_fused_mmaaaaaaaaaaaaaaaa", None),
            ("spyre_kernel_v1_fused_mm_aaaaaaaaaaaaaaaa#step", None),
            ("xspyre_kernel_v1_fused_mm_aaaaaaaaaaaaaaaa", None),
        ],
    )
    def test_python_and_cpp_key_parsers_share_contract(self, event_name, expected):
        assert extract_kernel_provenance_key(event_name) == expected
        assert extract_kernel_provenance_key_cpp(event_name) == expected


class TestKernelProvenancePropagation:
    def test_async_compile_builds_descriptor_from_finalized_specs(self):
        specs = [
            _op(_handle(9)),
            LoopSpec(count=Integer(2), body=[_op(_handle(12))]),
        ]
        runner = object()

        with (
            patch(
                "torch_spyre.execution.async_compile.get_output_dir",
                return_value="/tmp/kernel",
            ),
            patch("torch_spyre.execution.async_compile.generate_bundle"),
            mock_backend_compiler(),
            patch(
                "torch_spyre.execution.async_compile.SpyreSDSCKernelRunner",
                return_value=runner,
            ) as runner_type,
            # These specs carry no finalized core mapping, so the real cache
            # key cannot be computed; bypass the cache like the sibling test.
            patch(
                "torch_spyre.execution.async_compile.compute_specs_hash",
                return_value="deadbeef",
            ),
            patch(
                "torch_spyre.execution.async_compile.get_cached_kernel_dir",
                return_value=None,
            ),
            patch(
                "torch_spyre.execution.async_compile.allocate_compile_dir",
                return_value="/tmp/kernel",
            ),
            patch("torch_spyre.execution.async_compile.save_symbol_kinds"),
            patch(
                "torch_spyre.execution.async_compile.commit_compile_dir",
                return_value="/tmp/kernel",
            ),
        ):
            result = SpyreAsyncCompile().sdsc("sdsc_fused_mm_0", specs)

        assert result is runner
        descriptor = runner_type.call_args.kwargs["kernel_provenance"]
        assert descriptor.debug_handle_ids == ("9", "12")
        assert extract_kernel_provenance_key(_event_name(descriptor)) == descriptor.key

    def test_async_compile_keeps_execution_on_unknown_bundle_value(self):
        specs = [_op(_handle(9), op_info={"future_value": object()})]
        runner = object()

        with (
            patch(
                "torch_spyre.execution.async_compile.get_output_dir",
                return_value="/tmp/kernel",
            ),
            patch("torch_spyre.execution.async_compile.generate_bundle"),
            mock_backend_compiler(),
            patch(
                "torch_spyre.execution.async_compile.SpyreSDSCKernelRunner",
                return_value=runner,
            ) as runner_type,
            patch("torch_spyre.execution.async_compile.logger.warning") as warning,
            # Provide a stable cache key so compute_specs_hash succeeds without
            # a live compiler env (no LIB_VERSION_FILE, no finalized OpSpecs).
            # get_cached_kernel_dir returns None (miss) so the test exercises
            # the same compilation path it always did.
            patch(
                "torch_spyre.execution.async_compile.compute_specs_hash",
                return_value="deadbeef",
            ),
            patch(
                "torch_spyre.execution.async_compile.get_cached_kernel_dir",
                return_value=None,
            ),
            patch(
                "torch_spyre.execution.async_compile.allocate_compile_dir",
                return_value="/tmp/kernel",
            ),
            patch("torch_spyre.execution.async_compile.save_symbol_kinds"),
            patch(
                "torch_spyre.execution.async_compile.commit_compile_dir",
                return_value="/tmp/kernel",
            ),
        ):
            result = SpyreAsyncCompile().sdsc("sdsc_fused_mm_0", specs)

        assert result is runner
        assert runner_type.call_args.kwargs["kernel_provenance"] is None
        provenance_warnings = [
            c
            for c in warning.call_args_list
            if "continuing without kernel provenance" in c.args[0]
        ]
        assert len(provenance_warnings) == 1

    def test_async_compile_aggregates_provenance_failures(self):
        specs = [_op(_handle(9), op_info={"future_value": object()})]
        runner = object()
        compiler = SpyreAsyncCompile()

        with (
            patch(
                "torch_spyre.execution.async_compile.get_output_dir",
                return_value="/tmp/kernel",
            ),
            patch("torch_spyre.execution.async_compile.generate_bundle"),
            mock_backend_compiler(),
            patch(
                "torch_spyre.execution.async_compile.SpyreSDSCKernelRunner",
                return_value=runner,
            ),
            patch("torch_spyre.execution.async_compile.AsyncCompile.wait") as base_wait,
            patch("torch_spyre.execution.async_compile.logger.warning") as warning,
            # Provide a stable cache key so compute_specs_hash succeeds without
            # a live compiler env (no LIB_VERSION_FILE, no finalized OpSpecs).
            # get_cached_kernel_dir returns None (miss) so the test exercises
            # the same compilation path it always did.
            patch(
                "torch_spyre.execution.async_compile.compute_specs_hash",
                return_value="deadbeef",
            ),
            patch(
                "torch_spyre.execution.async_compile.get_cached_kernel_dir",
                return_value=None,
            ),
            patch(
                "torch_spyre.execution.async_compile.allocate_compile_dir",
                return_value="/tmp/kernel",
            ),
            patch("torch_spyre.execution.async_compile.save_symbol_kinds"),
            patch(
                "torch_spyre.execution.async_compile.commit_compile_dir",
                return_value="/tmp/kernel",
            ),
        ):
            assert compiler.sdsc("sdsc_fused_mm_0", specs) is runner
            assert compiler.sdsc("sdsc_fused_mm_1", specs) is runner
            compiler.wait({})

        base_wait.assert_called_once_with({})
        # Two provenance failures (one per sdsc call) + one aggregation summary.
        provenance_warnings = [
            c for c in warning.call_args_list if "provenance" in c.args[0]
        ]
        assert len(provenance_warnings) == 2
        assert provenance_warnings[0].kwargs["exc_info"] is True
        assert provenance_warnings[1].args == (
            "kernel provenance disabled for %d/%d compiled Spyre kernels",
            2,
            2,
        )
        assert compiler._provenance_attempt_count == 0
        assert compiler._provenance_failure_count == 0

    def test_runner_retains_descriptor_for_runtime_forwarding(self):
        descriptor = build_kernel_provenance_descriptor([_op(_handle(9))])
        assert descriptor is not None

        with (
            patch(
                "torch_spyre.execution.kernel_runner.register_kernel_provenance",
                return_value=True,
            ) as register_kernel_provenance,
            patch(
                "torch_spyre.execution.kernel_runner.prepare_kernel",
                return_value="jobplan",
            ) as prepare_kernel,
            patch("torch_spyre.execution.kernel_runner.torch.spyre._impl._lazy_init"),
        ):
            runner = SpyreSDSCKernelRunner(
                "sdsc_fused_mm_0",
                "/tmp/kernel",
                kernel_provenance=descriptor,
                sdsc_bundle_dir_prefix=None,
            )
            assert runner.jobplan == "jobplan"
        assert runner.kernel_provenance is descriptor
        assert runner.profiler_event_name == _event_name(descriptor)
        assert runner.jobplan == "jobplan"
        register_kernel_provenance.assert_called_once_with(
            _event_name(descriptor), list(descriptor.debug_handle_ids)
        )
        prepare_kernel.assert_called_once_with(
            "/tmp/kernel/spyreCodeDir",
            profiler_event_name=_event_name(descriptor),
            sdsc_bundle_dir_prefix="",
        )

    def test_runner_preserves_legacy_prepare_call_without_descriptor(self):
        with (
            patch(
                "torch_spyre.execution.kernel_runner.register_kernel_provenance"
            ) as register_kernel_provenance,
            patch(
                "torch_spyre.execution.kernel_runner.prepare_kernel",
                return_value="jobplan",
            ) as prepare_kernel,
            patch("torch_spyre.execution.kernel_runner.torch.spyre._impl._lazy_init"),
        ):
            runner = SpyreSDSCKernelRunner("sdsc_fused_mm_0", "/tmp/kernel")
            assert runner.jobplan == "jobplan"
        assert runner.kernel_provenance is None
        assert runner.profiler_event_name is None
        prepare_kernel.assert_called_once_with(
            "/tmp/kernel/spyreCodeDir",
            sdsc_bundle_dir_prefix="",
        )
        register_kernel_provenance.assert_not_called()


class TestSpyreSDSCKernelRunnerSymbolicArgs:
    """Unit tests for the _symbolic_args payload built at construction time.

    No device or C++ RuntimeContext required — construction does not call
    prepare_kernel.
    """

    def _make_runner(self, symbol_kinds):
        return SpyreSDSCKernelRunner(
            "test_kernel", "/tmp/kernel", symbol_kinds=symbol_kinds
        )

    def test_no_symbol_kinds_leaves_symbolic_args_none(self):
        """Without symbol_kinds, _symbolic_args must be None (no payload)."""
        runner = self._make_runner([])
        assert runner._symbolic_args is None

    def test_non_pool_symbol_kinds_map_arg_index_directly(self):
        """Non-pool symbol_kinds: tensor_id == sk.arg_index for each entry."""
        symbol_kinds = [SymbolKind.kernel(0), SymbolKind.kernel(2)]
        runner = self._make_runner(symbol_kinds)

        assert runner._symbolic_args is not None
        assert len(runner._symbolic_args) == 2
        assert runner._symbolic_args[0].kind == SymbolicArgKind.kAddress
        assert runner._symbolic_args[0].tensor_id == 0
        assert runner._symbolic_args[1].kind == SymbolicArgKind.kAddress
        assert runner._symbolic_args[1].tensor_id == 2

    def test_pool_first_symbol_kinds_offsets_kernel_tensor_ids(self):
        """Pool-first symbol_kinds: pool entry gets tensor_id=0; remaining
        entries get tensor_id=sk.arg_index+1 to account for the pool tensor
        that call_kernel prepends to args.
        """
        symbol_kinds = [SymbolKind.pool(), SymbolKind.kernel(0)]
        runner = self._make_runner(symbol_kinds)

        assert runner._symbolic_args is not None
        assert len(runner._symbolic_args) == 2
        # Pool slot → tensor_id=0 (the pool tensor prepended by call_kernel).
        assert runner._symbolic_args[0].kind == SymbolicArgKind.kAddress
        assert runner._symbolic_args[0].tensor_id == 0
        # Kernel tensor at arg_index=0 → tensor_id=1 (+1 for pool offset).
        assert runner._symbolic_args[1].kind == SymbolicArgKind.kAddress
        assert runner._symbolic_args[1].tensor_id == 1


class TestOutputDirNameLength:
    """Per-kernel path components must stay within NAME_MAX (regression).

    A deeply fused kernel (e.g. Gemma-4 MoE decode) produces a kernel name of
    >250 chars; left whole in the mkdtemp prefix it overflowed the 255-byte
    Linux limit on one path component and raised ``[Errno 36]`` ENAMETOOLONG.
    """

    def test_safe_kernel_name_short_passthrough(self):
        assert async_compile._safe_kernel_name("sdsc_fused_mm_0") == "sdsc_fused_mm_0"

    def test_safe_kernel_name_truncates_long(self):
        long_name = "sdsc_fused_" + "_".join(["view"] * 80)
        assert len(long_name) > async_compile._NAME_MAX
        safe = async_compile._safe_kernel_name(long_name)
        assert len(safe) == async_compile._KERNEL_NAME_BUDGET
        assert long_name.startswith(safe)

    def test_get_output_dir_bounds_long_kernel_name(self, tmp_path):
        long_name = "sdsc_fused_" + "_".join(["view"] * 80)
        with patch(
            "torch_spyre.execution.async_compile.cache_dir",
            return_value=str(tmp_path),
        ):
            out = async_compile.get_output_dir(long_name)
        try:
            assert len(os.path.basename(out).encode()) <= async_compile._NAME_MAX
        finally:
            os.rmdir(out)
