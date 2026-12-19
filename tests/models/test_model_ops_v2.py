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


import hashlib
import json
import logging
import os
import sys
import warnings
from typing import Any, Dict, List, Optional, Set

import pytest
import regex as re
import torch
import torch.nn as nn

from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    ops,
)
from torch.testing._internal.common_utils import TestCase
from torch.testing._internal.opinfo.core import OpInfo, SampleInput

from oot_framework.oot_test_config_models import (
    InputArgTensor,
    InputArgTensorList,
    OOTTestConfig,
    OpsNamedItem,
    TestEntry,
    tensor_spec_of,
)
from oot_framework.oot_test_constants import ENV_TEST_CONFIG
from oot_framework.oot_test_parsing import load_yaml_config, resolve_current_file
from oot_framework.oot_test_utilities import (
    print_test_tags_oot,
    record_properties,
    _format_input_args_shapes,
    _input_args_record,
    _RUNTIME_SHAPES,
    _RUNTIME_TAGS,
)
from model_ops_capability import capability_properties
from op_numerics import to_spyre_with_arrangement
from op_registry import OP_REGISTRY, OpAdapter
import shared_config
from torch_spyre.ops.fallbacks import FallbackWarning

# Logger setup
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG if os.environ.get("TORCH_SPYRE_DEBUG") else logging.INFO)

# ---------------------------------------------------------------------------
# ModelOpInfo
# ---------------------------------------------------------------------------


class ModelOpInfo(OpInfo):
    """OpInfo carrying per-op test data from edits.ops.include in the YAML config."""

    def __init__(
        self,
        name: str,
        op_name: str,
        *,
        dtypes,
        adapter: OpAdapter,
        ops_item: OpsNamedItem,
        test_entry: TestEntry,
        seed: Optional[int],
    ):
        super().__init__(
            name,
            aten_name=op_name,
            dtypes=dtypes,
            op=adapter.fn,
        )
        self.op_name: str = op_name
        self.adapter: OpAdapter = adapter
        self.ops_item: OpsNamedItem = ops_item  # inputs + description
        self.test_entry: TestEntry = test_entry  # seed, precision, tags
        self.op_tags: List[str] = ops_item.tags
        self.seed: Optional[int] = seed


# ---------------------------------------------------------------------------
# Build model_ops_db from config
# ---------------------------------------------------------------------------


def _signature_digest(op_name: str, ops_item: OpsNamedItem, salt: int = 0) -> str:
    """8 decimal digits naming an op's inputs, so a test keeps its name when the YAML
    around it changes. Decimal, as the `__<digits>` suffix is what the log parser strips."""
    inputs = ops_item.sample_inputs_func.model_dump(mode="json", exclude_unset=True)
    payload = json.dumps([op_name, inputs, salt], sort_keys=True, default=str)
    return f"{int(hashlib.sha1(payload.encode()).hexdigest(), 16) % 10**8:08d}"


def _build_model_ops_db() -> List[ModelOpInfo]:
    """One ModelOpInfo per edits.ops.include entry for TestSpyreModelOps::test_model_ops_db."""
    path = os.environ.get(ENV_TEST_CONFIG)
    if not path:
        return []

    try:
        config: OOTTestConfig = load_yaml_config(path)
        # seed is now read once from global config
        seed: Optional[int] = config.global_config.input_config.seed
        file_entry = resolve_current_file(config, path)
    except Exception as exc:
        import warnings

        warnings.warn(f"test_model_ops: failed to load config: {exc}")
        return []

    target = "TestSpyreModelOps::test_model_ops_db"
    matching_entries: List[TestEntry] = [
        entry for entry in file_entry.tests if target in entry.names
    ]

    if not matching_entries:
        return []

    db: List[ModelOpInfo] = []
    seen: Set[str] = set()

    for test_entry in matching_entries:
        for ops_item in test_entry.edits.ops.include:
            op_name = ops_item.name
            if op_name not in OP_REGISTRY:
                import warnings

                warnings.warn(
                    f"test_model_ops: {op_name!r} not in OP_REGISTRY — skipping"
                )
                continue

            # A repeated signature is salted rather than dropped: its TestEntry may differ.
            safe_op = op_name.replace(".", "_")
            salt = 0
            unique_name = f"{safe_op}__{_signature_digest(op_name, ops_item)}"
            while unique_name in seen:
                salt += 1
                unique_name = f"{safe_op}__{_signature_digest(op_name, ops_item, salt)}"
            seen.add(unique_name)

            # choose a representative dtype used as a part of test name
            args = ops_item.sample_inputs_func.args
            assert isinstance(args, list)
            if len(args) == 0:
                # use float16 as default
                dtypes = (torch.float16,)
            elif isinstance(args[0], InputArgTensor):
                # use dtype of a tensor at the first arg
                dtypes = (args[0].tensor.resolved_dtype(),)
            elif isinstance(args[0], InputArgTensorList):
                # use dtype of the first tensor in a tensor list at the first arg
                dtypes = (args[0].tensor_list[0].resolved_dtype(),)
            else:
                # use float16 as default
                dtypes = (torch.float16,)

            db.append(
                ModelOpInfo(
                    unique_name,
                    op_name,
                    dtypes=dtypes,
                    adapter=OP_REGISTRY[op_name],
                    ops_item=ops_item,
                    test_entry=test_entry,
                    seed=seed,
                )
            )
            model_ops_entry_by_unique_name[unique_name] = test_entry
            model_ops_case_by_unique_name[unique_name] = ops_item

    return db


model_ops_db: List[ModelOpInfo] = []
# unique_name (e.g. "torch_add__2") -> originating TestEntry. Used by the
# variant resolver in spyre_test_base_common; dtype heuristics alone can
# pick the wrong entry when merged YAML configs overlap in dtypes.
model_ops_entry_by_unique_name: Dict[str, TestEntry] = {}
# unique_name -> the ops.include item it was built from, so the framework can
# read this one case's mode/reason/raises rather than the whole entry's mode.
model_ops_case_by_unique_name: Dict[str, OpsNamedItem] = {}


def _init_model_ops_db() -> None:
    global model_ops_db
    if not model_ops_db and "pytest" in sys.modules:
        model_ops_db.extend(_build_model_ops_db())
        # Pre-populate _RUNTIME_SHAPES at collection time keyed by op.name
        # key when the test body never ran (runner killed mid-run, fresh-process
        # retry).  Mirrors how _oot_method_tags is stamped at collection time so
        # that [TAGS] always appears even on a second-attempt run.
        for op in model_ops_db:
            shapes_str = _format_input_args_shapes(op.ops_item.sample_inputs_func.args)
            if shapes_str:
                _RUNTIME_SHAPES[op.name] = shapes_str


_init_model_ops_db()


# ---------------------------------------------------------------------------
# Run helpers
# ---------------------------------------------------------------------------

_FACTORY_OPS: Set[str] = {
    "torch.tensor",
    "torch.zeros",
    "torch.ones",
    "torch.full",
    "torch.eye",
    "torch.arange",
    "torch.rand",
    "torch.randn",
    "torch.randint",
    "torch.empty",
}


def _normalize_out(out: Any) -> Any:
    if torch.is_tensor(out):
        return out
    if isinstance(out, (tuple, list)):
        return tuple(_normalize_out(x) for x in out)
    return out


def _to_device(x: Any, device: torch.device) -> Any:
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, (tuple, list)):
        return type(x)(_to_device(y, device) for y in x)
    return x


def _contains_tensor(x: Any) -> bool:
    if torch.is_tensor(x):
        return True
    if isinstance(x, (tuple, list)):
        return any(_contains_tensor(item) for item in x)
    return False


def _confirm_device(x: Any, expected: torch.device) -> bool:
    if torch.is_tensor(x):
        return str(expected) in str(x.device)
    if isinstance(x, (tuple, list)):
        return all(_confirm_device(item, expected) for item in x)
    return True


def _assert_same_metadata(
    ref: torch.Tensor,
    got: Any,
    *,
    case_name: str,
    description: Optional[str],
) -> None:
    """Compare tensor metadata only, ignoring the element values.

    Used for ops such as ``torch.empty_like`` whose output holds uninitialized
    memory: the values are non-deterministic by definition, so only
    shape/dtype/layout/stride are meaningful to check.
    """
    if not torch.is_tensor(got):
        raise AssertionError(
            f"{case_name} FAILED: output type does not match reference\n"
            f"type: expected {type(ref).__name__}, got {type(got).__name__}\n"
            f"location: {description}\n"
        )

    mismatches = []
    if tuple(got.shape) != tuple(ref.shape):
        mismatches.append(f"shape: expected {tuple(ref.shape)}, got {tuple(got.shape)}")
    if got.dtype != ref.dtype:
        mismatches.append(f"dtype: expected {ref.dtype}, got {got.dtype}")
    if got.layout != ref.layout:
        mismatches.append(f"layout: expected {ref.layout}, got {got.layout}")
    if got.stride() != ref.stride():
        mismatches.append(f"stride: expected {ref.stride()}, got {got.stride()}")

    if mismatches:
        details = "\n".join(mismatches)
        raise AssertionError(
            f"{case_name} FAILED: output metadata does not match reference\n"
            f"{details}\n"
            f"location: {description}\n"
        )


def _assert_close(
    tc: TestCase,
    ref: Any,
    got: Any,
    *,
    atol: float,
    rtol: float,
    case_name: str,
    description: Optional[str],
    metadata_only: bool = False,
) -> None:
    ref = _normalize_out(ref)
    got = _normalize_out(got)
    if torch.is_tensor(ref):
        if metadata_only:
            _assert_same_metadata(
                ref, got, case_name=case_name, description=description
            )
            return
        try:
            tc.assertEqual(got, ref, atol=atol, rtol=rtol)
        except AssertionError as e:
            raise AssertionError(
                f"{case_name} FAILED: output not close to reference\n{e}\n"
                f"shape={tuple(ref.shape)} dtype={ref.dtype}\n"
                f"location: {description}\n"
            ) from e
        return
    if isinstance(ref, tuple):
        assert isinstance(got, tuple) and len(got) == len(ref)
        for r, g in zip(ref, got):
            _assert_close(
                tc,
                r,
                g,
                atol=atol,
                rtol=rtol,
                case_name=case_name,
                description=description,
                metadata_only=metadata_only,
            )
        return
    if metadata_only:
        assert type(got) is type(ref)
        return
    assert got == ref


class _OpModule(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


def _run_op(fn, sample: SampleInput, device: torch.device, backend: str) -> Any:
    if not backend or device.type == "cpu":
        return fn(sample.input, *sample.args, **sample.kwargs)
    try:
        mod = _OpModule(fn).to(device)
        torch._dynamo.reset_code_caches()
        return torch.compile(mod, backend=backend)(
            sample.input, *sample.args, **sample.kwargs
        )
    except Exception:
        return fn(sample.input, *sample.args, **sample.kwargs)


def _is_cpu_output(op_name: str, test_sample: SampleInput) -> bool:
    if op_name == "torch.to":
        return str(test_sample.kwargs.get("device", "")) == "cpu" or (
            test_sample.args and str(test_sample.args[0]) == "cpu"
        )
    device_str = str(test_sample.kwargs.get("device", ""))
    return device_str == "cpu" or (device_str == "" and op_name in _FACTORY_OPS)


def _get_global_dtype_precision() -> dict:
    """Load global dtype precision map from YAML config."""
    path = os.environ.get(ENV_TEST_CONFIG)
    if not path:
        return {}
    try:
        config: OOTTestConfig = load_yaml_config(path)
        return config.global_config.resolved_supported_dtypes_precision()
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# TestSpyreModelOps
#
# OOTTestBase (spyre_test_base_common.py) already handles at instantiate_test:
#   - mode (xfail/skip/mandatory_success)
#   - tags : pytest marks
#   - unlisted_test_mode
#   - pytest -m marker expression
#
# This class owns only what the framework cannot: CLI filtering and op execution.
# ---------------------------------------------------------------------------

seen_case_keys: Set = set()


class TestSpyreModelOps(TestCase):
    def setUp(self):
        super().setUp()
        torch.manual_seed(0xAFFE)
        torch._dynamo.config.accumulated_recompile_limit = 4096

    @ops(model_ops_db)
    def test_model_ops_db(self, device: str, dtype: torch.dtype, op: ModelOpInfo):
        # Usage: call `print_test_tags()` from our framework to print tags assosiated per method
        print_test_tags_oot(
            self, op_tags=op.op_tags, input_args=op.ops_item.sample_inputs_func.args
        )
        pytestconfig = shared_config._PYTEST_CONFIG
        assert pytestconfig is not None, (
            "shared_config._PYTEST_CONFIG is None — "
            "make sure conftest.py sets it before tests run"
        )
        selected_models: Set[str] = set(pytestconfig.getoption("--model") or [])
        dedupe_enabled: bool = bool(pytestconfig.getoption("--dedupe", default=True))
        compile_backend: str = str(
            pytestconfig.getoption("--compile-backend") or "inductor"
        ).strip()
        allowed_test_names = pytestconfig.getoption("--test-name")
        device_replace_disabled: bool = bool(
            pytestconfig.getoption("--no-device-replace", default=False)
        )
        assert not device_replace_disabled, (
            "Tentatively, --no-device-replace option is disabled"
        )
        ignore_device_options: bool = bool(
            pytestconfig.getoption("--ignore-device-options", default=False)
        )

        method_name = self._testMethodName
        ops_item: OpsNamedItem = op.ops_item
        op_name: str = op.op_name
        adapter: OpAdapter = op.adapter

        # 1) Model filtering — match against tags (replaces old loadedCase.model)
        if selected_models and not selected_models.intersection(op.op_tags):
            pytest.skip(f"Filtered by --model at op level (op_tags={op.op_tags})")

        # 2) Test name filtering
        if allowed_test_names:
            if not any(n in method_name for n in allowed_test_names):
                pytest.skip("Filtered by --test-name")

        # 3) Cross-op dedupe
        if dedupe_enabled:
            global seen_case_keys
            dedup_key = (
                op_name,
                repr(ops_item.sample_inputs_func.args),
                repr(ops_item.sample_inputs_func.kwargs),
                dtype,  # variants with different runtime dtypes are distinct test cases
            )
            if dedup_key in seen_case_keys:
                pytest.skip(
                    "Duplicate signature already tested (--no-dedupe to disable)"
                )
            seen_case_keys.add(dedup_key)

        if not ops_item.sample_inputs_func.has_inputs():
            pytest.skip(f"No inputs specified for op {op_name!r}")

        # Only a test that got past the filters and dedupe above carries a verdict.
        capability = capability_properties(
            op_name,
            subject=next(
                (
                    t[len("model__") :]
                    for t in _RUNTIME_TAGS.get(method_name, op.op_tags)
                    if t.startswith("model__")
                ),
                "",
            ),
            variant=next(
                (t for t in reversed(op.op_tags) if t.startswith("torch.")), ""
            ),
            args=_input_args_record(ops_item.sample_inputs_func.args),
        )
        record_properties(self, capability)

        # Config values — sourced entirely from TestEntry / OpsNamedItem
        seed: Optional[int] = op.seed
        description: Optional[str] = ops_item.description
        test_device = torch.device(re.sub(r":\d+$", "", device))
        _global_precision_map = (
            shared_config._PYTEST_CONFIG and _get_global_dtype_precision()
        )
        _dtype_prec = (
            _global_precision_map.get(dtype) if _global_precision_map else None
        )
        atol: float = (
            _dtype_prec.atol if _dtype_prec and _dtype_prec.atol is not None else 5e-3
        )
        rtol: float = (
            _dtype_prec.rtol if _dtype_prec and _dtype_prec.rtol is not None else 5e-3
        )

        # Build CPU SampleInput — all construction delegated to spyre_test_config_models
        cpu_sample: SampleInput = ops_item.build_sample_input(
            seed=seed,
            test_device="cpu",
            SampleInput=SampleInput,
        )

        # `device` selects where the op runs, so it resolves to test_device.
        # Tensors stay CPU-built so both samples hold identical values and
        # _to_target_device keeps its layout-aware to_spyre() path.
        device_kwargs = ops_item.sample_inputs_func.resolved_kwargs(
            test_device=test_device,
            seed=seed,
            dtype=dtype,
        )
        device_arg_values = ops_item.sample_inputs_func.resolved_device_args(
            test_device=test_device,
            op_name=op_name,
        )

        def _to_target_device(x: Any, arg_spec: Optional[Any] = None) -> Any:
            if torch.is_tensor(x):
                # A tensor_list entry's spec is a bare InputTensorSpec; a
                # positional or kwarg tensor's is wrapped in an InputArgTensor.
                tensor_spec = tensor_spec_of(arg_spec)
                if tensor_spec is not None and tensor_spec.device_layout is not None:
                    logger.debug(
                        f"[LAYOUT] calling to_spyre() for shape={list(x.shape)}"
                    )
                    return tensor_spec.to_spyre(x)
                if (
                    not ignore_device_options
                    and tensor_spec is not None
                    and tensor_spec.device_options is not None
                ):
                    logger.debug(
                        f"[DEVICE_OPTIONS] {tensor_spec.device_options} "
                        f"for shape={list(x.shape)}"
                    )
                    return tensor_spec.to_spyre_with_device_options(x, test_device)
                logger.debug(f"[PLAIN]  plain .to(device) for shape={list(x.shape)}")
                return x.to(test_device)

            if isinstance(x, (list, tuple)):
                # Mirror SampleInput.transform()'s list/tuple recursion, but stay
                # layout-aware: an InputArgTensorList spec's tensor_list entries
                # line up positionally with a list OR tuple of tensors here.
                tensor_specs = getattr(arg_spec, "tensor_list", None)
                result = []
                for i, item in enumerate(x):
                    spec = (
                        tensor_specs[i]
                        if tensor_specs is not None and i < len(tensor_specs)
                        else None
                    )
                    result.append(_to_target_device(item, spec))
                if isinstance(x, tuple):
                    # type(x)(result) breaks for tuple subclasses whose ctor
                    # doesn't accept a single iterable -- namedtuples included
                    # (they need *result, or ._make(result)). Use _make when
                    # available; otherwise fall back to a plain tuple.
                    make = getattr(x, "_make", None)
                    return make(result) if make is not None else tuple(result)
                return type(x)(result)

            if isinstance(x, dict):
                # Mirror transform()'s dict recursion. Positional dict args have no
                # per-key layout spec today (kwargs already forbid tensor/layout
                # specs — see resolved_kwargs()'s NotImplementedError), so this is
                # plain-device-move only, but it at least stops CPU tensors from
                # silently surviving inside a dict.
                return {k: _to_target_device(v) for k, v in x.items()}

            return x

        # Build test_sample with per-tensor layout awareness. An op that needs a
        # specific element arrangement (e.g. QFP8WT for the _scaled_mm weight)
        # declares it on its adapter, as the YAML is traced from the model and
        # does not carry it. Likewise an op whose adapter rebuilds an input on
        # the device (e.g. re-quantizing the _scaled_mm activation) declares the
        # host dtype that input must be cast to first.
        arrangements = adapter.arg_arrangements or ()
        host_dtypes = adapter.arg_host_dtypes or ()
        test_args = []
        for i, (cpu_arg, spec_arg) in enumerate(
            zip(
                [cpu_sample.input] + list(cpu_sample.args),
                ops_item.sample_inputs_func.args,
            )
        ):
            arrangement = arrangements[i] if i < len(arrangements) else None
            host_dtype = host_dtypes[i] if i < len(host_dtypes) else None
            if host_dtype is not None and torch.is_tensor(cpu_arg):
                cpu_arg = cpu_arg.to(host_dtype)
            arg_tensor_spec = tensor_spec_of(spec_arg)
            if (
                arrangement is not None
                and not ignore_device_options
                and arg_tensor_spec is not None
                and arg_tensor_spec.device_options is not None
            ):
                raise ValueError(
                    f"arg {i} of {op_name} has both the adapter's arrangement "
                    f"{arrangement!r} and device_options "
                    f"{arg_tensor_spec.device_options!r}; the arrangement would win "
                    f"and the YAML's layout would not be tested"
                )
            if arrangement is not None and torch.is_tensor(cpu_arg):
                test_args.append(
                    to_spyre_with_arrangement(cpu_arg, arrangement, test_device)
                )
            else:
                test_args.append(_to_target_device(cpu_arg, spec_arg))

        # Tensor kwargs are taken from cpu_sample so both runs see identical
        # values; device_kwargs only contributes the device-resolved scalars.
        # Their specs make the move honor a kwarg's device_options.
        kwarg_specs = ops_item.sample_inputs_func.kwarg_tensor_specs()

        def _test_kwarg(k: str, v: Any) -> Any:
            cpu_v = cpu_sample.kwargs.get(k)
            if _contains_tensor(cpu_v):
                return _to_target_device(cpu_v, kwarg_specs.get(k))
            return _to_target_device(v)

        # torch.to names its destination positionally.
        for idx, dev_value in device_arg_values.items():
            if idx < len(test_args):
                test_args[idx] = dev_value

        if test_args:
            test_sample = SampleInput(
                test_args[0],
                args=tuple(test_args[1:]),
                # NOTE: a tensor kwarg is moved with its own spec (see
                # _test_kwarg), so its device_options is honored; a bare
                # device_layout dict is rejected by resolved_kwargs().
                kwargs={k: _test_kwarg(k, v) for k, v in device_kwargs.items()},
            )
        else:
            moved = cpu_sample.transform(lambda x: _to_target_device(x))
            test_sample = SampleInput(
                moved.input,
                args=moved.args,
                kwargs={k: _test_kwarg(k, v) for k, v in device_kwargs.items()},
            )

        # Adapter pre-hook (e.g. dropout sets training=False)
        if adapter.pre is not None:
            cpu_sample = adapter.pre(cpu_sample)
            test_sample = adapter.pre(test_sample)

        # Run. FallbackWarning is recorded per test ("always"), since it is filtered "once"
        # per process; every caught warning is re-issued so the summary is unchanged.
        fn = adapter.fn
        caught: List[warnings.WarningMessage] = []
        ran = False
        try:
            with torch.no_grad(), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", FallbackWarning)
                ref_fn = adapter.reference or fn
                ref_out = ref_fn(
                    cpu_sample.input, *cpu_sample.args, **cpu_sample.kwargs
                )
                test_out = _run_op(fn, test_sample, test_device, compile_backend)
                if adapter.is_inplace:
                    ref_out = cpu_sample.input
                    test_out = test_sample.input

            expected_device = (
                torch.device("cpu")
                if _is_cpu_output(op_name, test_sample)
                else test_device
            )
            assert _confirm_device(test_out, expected_device), (
                f"Output must be on {expected_device}"
            )

            if adapter.compare is not None:
                adapter.compare(
                    ref_out,
                    _to_device(test_out, torch.device("cpu")),
                    case_name=method_name,
                    description=description,
                )
            else:
                _assert_close(
                    self,
                    _to_device(ref_out, torch.device("cpu")),
                    _to_device(test_out, torch.device("cpu")),
                    atol=atol,
                    rtol=rtol,
                    case_name=method_name,
                    description=description,
                    metadata_only=adapter.uninitialized_output,
                )
            ran = True
        finally:
            fallbacks = set()
            for w in caught:
                # v1 model-ops: delete once the dashboard reads v2 capabilities
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
                m = re.match(r"(aten\.\S+) is falling back", str(w.message))
                if m and issubclass(w.category, FallbackWarning):
                    fallbacks.add(m.group(1))
            # Only an op that ran says where it ran; one that failed is a verdict on Spyre.
            if capability:
                record_properties(
                    self,
                    {
                        "capability.backend": "cpu" if ran and fallbacks else "spyre",
                        "capability.prop.fallback_ops": " ".join(sorted(fallbacks)),
                    },
                )
            torch._dynamo.reset()


instantiate_device_type_tests(TestSpyreModelOps, globals())
