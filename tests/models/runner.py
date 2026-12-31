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
import ast
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from torch.testing._internal.opinfo.core import (  # noqa: F401
    SampleInput,
)

from .op_registry import OP_REGISTRY

DTYPE_MAP = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "int64": torch.int64,
    "bool": torch.bool,
}


def parse_py_value(expr: str):
    """
    Safely parse a restricted Python literal expression used in YAML.
    Supports: tuples, None, Ellipsis, slice(None/ints), ints, floats, lists.
    Disallows function calls (except slice) and attribute access.
    """
    ALLOWED_NODES = {
        ast.Expression,
        ast.Constant,
        ast.Tuple,
        ast.List,
        ast.Name,
        ast.Call,
        ast.Load,
        ast.UnaryOp,
        ast.USub,
        ast.UAdd,
    }

    allowed_names = {
        "None": None,
        "Ellipsis": Ellipsis,
        "slice": slice,
        "inf": float("inf"),
        "-inf": float("-inf"),
        "nan": float("nan"),
    }
    node = ast.parse(expr, mode="eval")

    for n in ast.walk(node):
        if type(n) not in ALLOWED_NODES:
            raise ValueError(f"Node type {type(n).__name__} not allowed in py: {expr}")
        if isinstance(n, ast.Call):
            if not (isinstance(n.func, ast.Name) and n.func.id == "slice"):
                raise ValueError(f"Only slice(...) calls are allowed in py: {expr}")
        if isinstance(n, ast.Name) and n.id not in allowed_names:
            raise ValueError(f"Name {n.id} not allowed in py: {expr}")

    return eval(compile(node, "<py>", "eval"), {"__builtins__": {}}, allowed_names)


# ---------- tensor construction (deterministic) ----------
def _make_randperm(
    tconf: Dict[str, Any],
    shape: List[int],
    init_args: Dict[str, Any],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build an init: randperm tensor of distinct integers in [low, high).

    For ops where a repeated index makes the result nondeterministic
    (index_copy, index_put, put_, setitem, scatter). init_args:
      low:   inclusive lower bound (default 0)
      high:  exclusive upper bound, the size of the indirectly accessed dim
      numel: element count of this index tensor (optional; checked against
             shape)
      dim:   optional. Without it every element of the backing buffer gets
             its own value. With it, each slice along dim is an independent
             permutation of [low, high) cut to shape[dim] values (scatter's
             index has the input's rank and only needs distinct values within
             each such slice).

    stride and storage_offset are honored as in the v2 framework
    (InputTensorSpec.build): the values fill a flat backing buffer, and the
    tensor is an as_strided view of it. Without dim the buffer, padding
    included, must fit in high - low distinct values.
    """
    if "high" not in init_args:
        raise ValueError(
            "Invalid value (high for randperm): must be provided (via init_args)"
        )
    low = init_args.get("low", 0)
    high = init_args["high"]
    if not isinstance(low, int) or not isinstance(high, int):
        raise ValueError(
            f"Invalid value (low/high for randperm): integer bounds are required, "
            f"got low={low!r} high={high!r}"
        )
    if low >= high:
        raise ValueError(
            f"Invalid value (low/high for randperm): low < high is required, "
            f"got low={low} high={high}"
        )
    if dtype.is_floating_point or dtype.is_complex or dtype == torch.bool:
        raise ValueError(
            f"Invalid dtype for randperm: {dtype}; indices need an integer dtype"
        )
    numel = math.prod(shape)
    if "numel" in init_args and int(init_args["numel"]) != numel:
        raise ValueError(
            f"Invalid value (numel for randperm): {init_args['numel']} "
            f"does not match shape {shape} ({numel} elements)"
        )
    available = high - low
    contiguous = list(torch.empty(tuple(shape)).stride())
    stride = list(tconf["stride"]) if tconf.get("stride") is not None else contiguous
    offset = int(tconf.get("storage_offset", 0))
    needed = offset + (
        sum((s - 1) * st for s, st in zip(shape, stride)) + 1 if shape else 1
    )
    plain = stride == contiguous and offset == 0

    dim = init_args.get("dim")
    if dim is None:
        if needed > available:
            raise ValueError(
                f"Invalid shape for randperm: shape {shape} with stride {stride} "
                f"and storage_offset {offset} needs {needed} distinct values, "
                f"more than the {available} in [{low}, {high})"
            )
        backing = (torch.randperm(available, device="cpu")[:needed] + low).to(dtype)
        if plain:
            return backing.reshape(tuple(shape))
        return torch.as_strided(backing, tuple(shape), tuple(stride), offset)

    dim = int(dim)
    if not -len(shape) <= dim < len(shape):
        raise ValueError(
            f"Invalid value (dim for randperm): {dim} is out of range for shape {shape}"
        )
    dim %= len(shape)
    if shape[dim] > available:
        raise ValueError(
            f"Invalid shape for randperm: shape[{dim}] = {shape[dim]} exceeds the "
            f"{available} distinct values in [{low}, {high})"
        )
    # argsort of uniform noise gives one random permutation of [0, high - low)
    # per slice along dim; keep its first shape[dim] values.
    perm_shape = list(shape)
    perm_shape[dim] = available
    t = (
        (
            torch.rand(tuple(perm_shape), device="cpu")
            .argsort(dim=dim)
            .narrow(dim, 0, shape[dim])
            + low
        )
        .to(dtype)
        .contiguous()
    )
    if plain:
        return t
    backing = torch.zeros(needed, dtype=dtype)
    view = torch.as_strided(backing, tuple(shape), tuple(stride), offset)
    with torch.no_grad():
        # Fails for a self-overlapping stride, which could not hold distinct
        # values anyway.
        view.copy_(t)
    return view


def make_tensor_from_conf(
    tconf: Dict[str, Any], *, dtype: torch.dtype, seed: Optional[int]
) -> torch.Tensor:
    shape = list(tconf["shape"])
    init = tconf.get("init", "rand")
    init_args = dict(tconf.get("init_args", {}))

    with torch.random.fork_rng(devices=[]):
        assert (
            init == "rand"
            or init == "randint"
            or init == "randperm"
            or init == "xavier"
            or init == "cumsum_offsets"
        ), f"Unknown init: {init}"
        if seed is not None:
            torch.manual_seed(int(seed))
        if init == "rand":
            low = int(init_args.get("low", 0))
            high = int(init_args.get("high", 1))
            if low > high:
                raise ValueError(
                    "Invalid value (high for rand): must be larger than low"
                )
            t = torch.testing.make_tensor(
                tuple(shape), dtype=dtype, device="cpu", high=high, low=low
            )
        elif init == "randint":
            low = int(init_args.get("low", 0))
            high = int(init_args.get("high", -1))
            if high < 0:
                raise ValueError(
                    "Invalid value (high for randint): must be provided (via init_args) and must be positive"
                )
            t = torch.testing.make_tensor(
                tuple(shape), dtype=dtype, device="cpu", high=high, low=low
            )
        elif init == "randperm":
            t = _make_randperm(tconf, shape, init_args, dtype)
        elif init == "xavier":
            t = torch.nn.init.xavier_uniform_(
                torch.empty(tuple(shape), dtype=dtype, device="cpu")
            )
        elif init == "cumsum_offsets":
            # for torch._grouped_mm
            total = int(init_args.get("total", -1))
            if total < 0:
                raise ValueError(
                    "Invalid value (total for cumsum_offsets): must be provided (via init_args) and must be positive"
                )
            counts = torch.zeros(shape[0], dtype=dtype, device="cpu")
            counts.scatter_add_(
                0, torch.randint(0, shape[0], (total,)), torch.ones(total, dtype=dtype)
            )
            t = torch.cumsum(counts, dim=0, dtype=dtype)
            assert t[-1] == total
        else:
            raise ValueError(f"Unknown init: {init}")

    return t


def confirm_device(x: Any, expected_device: torch.device) -> bool:
    """
    Recursively verify that all tensors in x are on the expected device.

    This handles cases where operations return nested structures (tuples/lists)
    containing multiple tensors, ensuring all outputs are on the correct device
    before comparison. Non-tensor values (e.g. scalar) are considered valid on
    any device.
    """
    if torch.is_tensor(x):
        return str(expected_device) in str(x.device)
    if isinstance(x, (tuple, list)):
        return all(confirm_device(item, expected_device) for item in x)
    return True


def to_device(x: Any, device: torch.device) -> Any:
    """
    Recursively move all tensors in x to the specified device.

    This handles cases where operation inputs or outputs are nested structures
    (tuples/lists) containing multiple tensors. All tensors are moved to the
    target device while preserving the structure. Non-tensor values (e.g. scalar)
    pass through unchanged.
    """
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, (tuple, list)):
        return type(x)(to_device(y, device) for y in x)
    return x


# ---------- device_options: model-loader upload layouts ----------
# A tensor entry may carry ``device_options`` to be uploaded with the layout
# model.to("spyre") gives that kind of weight, so a weight-reading op is tested
# in its real layout:
#   indirect_access   -> _dma_to_spyre_indirect_access (2D nn.Embedding table)
#   dim_order_swapped -> _dma_to_spyre_dim_order_swapped (2D nn.Linear weight)
DEVICE_OPTIONS = ("indirect_access", "dim_order_swapped")


def _tensor_device_options(tconf: Dict[str, Any]) -> Optional[str]:
    """The validated ``device_options`` of one tensor entry, or None."""
    option = tconf.get("device_options")
    if option is None:
        return None
    if option not in DEVICE_OPTIONS:
        raise ValueError(
            f"Unknown device_options {option!r}. Valid values: {list(DEVICE_OPTIONS)}"
        )
    if len(tconf["shape"]) != 2:
        raise ValueError(
            f"device_options {option!r} requires a 2-D shape, got {tconf['shape']}"
        )
    # The loader's DMA helpers upload a contiguous copy, so a strided entry
    # would not be tested as written on the device.
    shape, stride = list(tconf["shape"]), tconf.get("stride")
    offset = tconf.get("storage_offset", 0)
    if offset != 0 or not _is_contiguous_stride(shape, stride):
        raise ValueError(
            f"device_options {option!r} uploads a contiguous tensor; stride "
            f"{stride} / storage_offset {offset} for shape {shape} would not be "
            f"tested on the device"
        )
    return option


def _is_contiguous_stride(shape: List[int], stride: Optional[List[int]]) -> bool:
    """True if ``stride`` is None or row-major contiguous for ``shape``."""
    if stride is None:
        return True
    expected = 1
    for size, step in reversed(list(zip(shape, stride))):
        if size != 1 and step != expected:
            return False
        expected *= size
    return True


def _entry_device_options(entry: Any) -> Any:
    """device_options of an input/kwmap entry: a str, a list for tensor_list."""
    if not isinstance(entry, dict):
        return None
    if "tensor" in entry:
        return _tensor_device_options(entry["tensor"])
    if "tensor_list" in entry:
        return [_tensor_device_options(t) for t in entry["tensor_list"]]
    return None


def input_device_options(
    case: Dict[str, Any],
) -> Tuple[List[Any], Dict[str, Any]]:
    """Per-input ``device_options`` of a case, laid out like make_SampleInput.

    Returns (positional, kwargs): positional[i] belongs to inputs[i] (input
    then args), kwargs[key] to kwmap[key]. Each is None, an option string, or
    a list of them for a tensor_list.
    """
    positional = [_entry_device_options(e) for e in case.get("inputs", [])]
    kwargs = {k: _entry_device_options(v) for k, v in case.get("kwmap", {}).items()}
    return positional, kwargs


def has_device_options(case: Dict[str, Any]) -> bool:
    def _set(o: Any) -> bool:
        return any(_set(x) for x in o) if isinstance(o, list) else o is not None

    positional, kwargs = input_device_options(case)
    return any(_set(o) for o in positional) or any(_set(o) for o in kwargs.values())


def to_spyre_with_device_options(
    t: torch.Tensor, device_options: str, device: torch.device
) -> torch.Tensor:
    """Upload ``t`` with the model loader's layout named by ``device_options``."""
    from torch_spyre.model_utils import (
        _dma_to_spyre_dim_order_swapped,
        _dma_to_spyre_indirect_access,
    )

    if device_options == "dim_order_swapped":
        return _dma_to_spyre_dim_order_swapped(t, device=device)
    if device_options != "indirect_access":
        # Callers validate with input_device_options; never guess a layout.
        raise ValueError(
            f"Unknown device_options {device_options!r}. "
            f"Valid values: {list(DEVICE_OPTIONS)}"
        )
    dst = _dma_to_spyre_indirect_access(t, device=device)
    if dst is None:
        # The loader falls back to the default layout here; a case that asks
        # for indirect_access must not silently test another layout.
        raise ValueError(
            f"device_options 'indirect_access' cannot lay out shape "
            f"{list(t.shape)} {t.dtype}: its hidden dim is not a multiple of the "
            f"Spyre stick size"
        )
    return dst


def to_test_device(x: Any, device: torch.device, device_options: Any = None) -> Any:
    """Move ``x`` to ``device`` like to_device, honoring ``device_options``.

    ``device_options`` is what input_device_options gives for this input: None,
    an option string for a tensor, or a list of them for a list of tensors.
    """
    if torch.is_tensor(x):
        if device_options is None:
            return x.to(device)
        return to_spyre_with_device_options(x, device_options, device)
    if isinstance(x, (tuple, list)):
        options = device_options if isinstance(device_options, list) else []
        return type(x)(
            to_test_device(y, device, options[i] if i < len(options) else None)
            for i, y in enumerate(x)
        )
    return x


def first_tensor_dtype(out: Any) -> Optional[torch.dtype]:
    """Return the dtype of the first tensor in an op output, or None if none."""
    if torch.is_tensor(out):
        return out.dtype
    if isinstance(out, (tuple, list)):
        for x in out:
            dt = first_tensor_dtype(x)
            if dt is not None:
                return dt
    return None


def _normalize_out(out: Any) -> Any:
    """
    Normalize operation output to a consistent format for comparison.

    Some torch operations return lists while others return tuples, even when
    semantically equivalent. This function converts all list outputs to tuples
    recursively, ensuring consistent comparison between reference (CPU) and
    test (device) outputs regardless of container type differences.
    """
    if torch.is_tensor(out):
        return out
    if isinstance(out, (tuple, list)):
        return tuple(_normalize_out(x) for x in out)
    return out


def _assert_same_metadata(
    ref_out: torch.Tensor,
    test_out: Any,
    *,
    case_name: str,
    description,
) -> None:
    """
    Compare tensor metadata only, ignoring the element values.

    Used for ops such as ``torch.empty_like`` whose output holds
    uninitialized memory: the values are non-deterministic by definition, so
    only shape/dtype/layout/stride are meaningful to check.
    """
    if not torch.is_tensor(test_out):
        raise AssertionError(
            f"{case_name} FAILED since output type does not match the "
            f"expected result\n"
            f"type: expected {type(ref_out).__name__}, "
            f"got {type(test_out).__name__}\n"
            f"location in a model: {description}\n"
        )

    mismatches = []
    if tuple(test_out.shape) != tuple(ref_out.shape):
        mismatches.append(
            f"shape: expected {tuple(ref_out.shape)}, got {tuple(test_out.shape)}"
        )
    if test_out.dtype != ref_out.dtype:
        mismatches.append(f"dtype: expected {ref_out.dtype}, got {test_out.dtype}")
    if test_out.layout != ref_out.layout:
        mismatches.append(f"layout: expected {ref_out.layout}, got {test_out.layout}")
    if test_out.stride() != ref_out.stride():
        mismatches.append(
            f"stride: expected {ref_out.stride()}, got {test_out.stride()}"
        )

    if mismatches:
        details = "\n".join(mismatches)
        raise AssertionError(
            f"{case_name} FAILED since output metadata does not match the "
            f"expected result\n"
            f"{details}\n"
            f"location in a model: {description}\n"
        )


def _assert_same(
    testCase,
    ref_out: Any,
    test_out: Any,
    *,
    rtol: float,
    atol: float,
    case_name: str,
    description,
    metadata_only: bool = False,
) -> None:
    ref_out = _normalize_out(ref_out)
    test_out = _normalize_out(test_out)

    if torch.is_tensor(ref_out):
        if metadata_only:
            _assert_same_metadata(
                ref_out,
                test_out,
                case_name=case_name,
                description=description,
            )
            return
        try:
            testCase.assertEqual(test_out, ref_out, atol=atol, rtol=rtol)
        except AssertionError as e:
            raise AssertionError(
                f"{case_name} FAILED since output is not close to an expected result\n"
                f"{e}\n"
                f"shape={tuple(ref_out.shape)} dtype={ref_out.dtype}\n"
                f"location in a model: {description}\n"
            ) from e
        return

    if isinstance(ref_out, tuple):
        assert isinstance(test_out, tuple) and len(test_out) == len(ref_out)
        for r, d in zip(ref_out, test_out):
            _assert_same(
                testCase,
                r,
                d,
                rtol=rtol,
                atol=atol,
                case_name=case_name,
                description=description,
                metadata_only=metadata_only,
            )
        return

    if metadata_only:
        assert type(test_out) is type(ref_out)
        return

    assert test_out == ref_out


# ---------- optional torch.compile path ----------
class _OpModule(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


def _maybe_compile_call(
    fn, sample, device: torch.device, compile_backend: Optional[str]
):
    if compile_backend is None or device.type == "cpu":
        return fn(sample.input, *sample.args, **sample.kwargs)
    mod = _OpModule(fn).to(device)
    torch._dynamo.reset_code_caches()  # kernel caching workaround
    compiled = torch.compile(mod, backend=compile_backend)
    return compiled(sample.input, *sample.args, **sample.kwargs)


def parse_dtype(spec) -> torch.dtype:
    # already a torch dtype?
    if isinstance(spec, torch.dtype):
        return spec

    if not isinstance(spec, str):
        raise TypeError(f"dtype must be str or torch.dtype, got {type(spec)}")

    s = spec.strip()

    # allow "torch.float16" (or "Torch.Float16" if you choose lower())
    if s.startswith("torch."):
        attr = s.split(".", 1)[1]
        dt = getattr(torch, attr, None)
        if isinstance(dt, torch.dtype):
            return dt
        raise ValueError(f"Unknown torch dtype: {spec}")

    # allow your aliases (optionally case-insensitive)
    key = s.lower()
    if key in DTYPE_MAP:
        return DTYPE_MAP[key]

    # optionally: allow bare torch attribute names beyond your whitelist
    # (e.g., "float64") if you want:
    dt = getattr(torch, s, None) or getattr(torch, key, None)
    if isinstance(dt, torch.dtype):
        return dt

    raise ValueError(
        f"Unsupported dtype: {spec!r}. Supported: {sorted(DTYPE_MAP)} and torch.<dtype>"
    )


# Seed offset for kwmap tensors, kept clear of the per-input seed range
# (seed + i * 1000) so kwmap and inputs never draw identical data.
KWMAP_SEED_OFFSET = 1_000_000


def make_SampleInput(
    case: Dict[str, Any], seed, dtype: torch.dtype, test_device: torch.device
) -> SampleInput:
    dtype_str = str(dtype)
    cpu_args = []
    for i, inp in enumerate(case.get("inputs", [])):
        # derive per-input seed so tensors differ deterministically
        inp_seed = None if seed is None else int(seed) + i * 1000

        if "tensor" in inp:
            tensor_conf = inp["tensor"]
            tensor_dtype = parse_dtype(tensor_conf.get("dtype", dtype_str))
            cpu_args.append(
                make_tensor_from_conf(tensor_conf, dtype=tensor_dtype, seed=inp_seed)
            )
        elif "tensor_list" in inp:
            lst = [
                make_tensor_from_conf(
                    t,
                    dtype=parse_dtype(t.get("dtype", dtype_str)),
                    seed=(None if seed is None else int(seed) + i * 1000 + j),
                )
                for j, t in enumerate(inp["tensor_list"])
            ]
            cpu_args.append(lst)
        elif "value" in inp:
            val = inp["value"]
            if isinstance(val, str):
                op_name = case.get("op")
                # For tensor.to(...), a string value is either a device
                # ("cuda:0") or a dtype ("torch.float32"). ast.literal_eval
                # cannot parse either, so resolve them explicitly.
                if op_name == "torch.to":
                    if val.startswith("torch.") and not val.startswith(
                        ("torch.cuda", "torch.cpu")
                    ):
                        val = parse_dtype(val)
                    elif test_device is not None and "cuda" in val:
                        val = test_device
                else:
                    try:
                        val = ast.literal_eval(val)
                    except (ValueError, SyntaxError):
                        pass
            cpu_args.append(val)  # python scalar or list, etc.
        elif "py" in inp:
            cpu_args.append(parse_py_value(inp["py"]))
        else:
            raise ValueError(f"Unknown input entry: {inp}")

    attrs: dict[Any, Any] = dict(case.get("attrs", {}))
    # kwmap tensors get seeds from a separate block so they never collide with
    # the per-input seeds derived above (seed + i * 1000).
    kwmap_seed_base = None if seed is None else int(seed) + KWMAP_SEED_OFFSET
    for k, (key, value) in enumerate(case.get("kwmap", {}).items()):
        kw_seed = None if kwmap_seed_base is None else kwmap_seed_base + k * 1000

        # A kwmap value may be a tensor spec using the same schema as an
        # "inputs" entry, e.g.
        #   kwmap:
        #     offs:
        #       tensor:
        #         shape: [1, 24]
        #         stride: [24, 1]
        #         dtype: torch.float32
        #         init: rand
        if isinstance(value, dict) and "tensor" in value:
            tensor_conf = value["tensor"]
            value = make_tensor_from_conf(
                tensor_conf,
                dtype=parse_dtype(tensor_conf.get("dtype", dtype_str)),
                seed=kw_seed,
            )
        elif isinstance(value, dict) and "tensor_list" in value:
            value = [
                make_tensor_from_conf(
                    t,
                    dtype=parse_dtype(t.get("dtype", dtype_str)),
                    seed=(None if kw_seed is None else kw_seed + j),
                )
                for j, t in enumerate(value["tensor_list"])
            ]
        elif key == "dtype":
            value = parse_dtype(value)
        else:
            if isinstance(value, str):
                try:
                    value = ast.literal_eval(value)
                except (ValueError, SyntaxError):
                    pass
            # if test target has (device="cuda:0"), replace "cuda:0" with test_device
            if test_device is not None and key == "device":
                if "cuda" in value:
                    value = test_device
        attrs[key] = value

    args = tuple(cpu_args[1:]) if len(cpu_args) > 1 else None
    sample_input = SampleInput(cpu_args[0], args=args, kwargs=attrs)

    return sample_input


# ---------- main entry ----------
def run_test(
    op,
    testCase,
    cpu_sample: SampleInput,
    test_sample: SampleInput,
    device: torch.device,
    compile_backend: str,
    tolerance: Callable[[Optional[torch.dtype]], Tuple[float, float]],
    description: str = "",
) -> None:
    """Run op on CPU and device and compare the results.

    tolerance maps the dtype of the reference output (None when the output
    holds no tensor) to the (rtol, atol) pair used for the comparison.
    """
    op_name = op.aten_name
    adapter = OP_REGISTRY[op_name]

    case_name = testCase._testMethodName

    if adapter.pre:
        cpu_sample = adapter.pre(cpu_sample)
        test_sample = adapter.pre(test_sample)

    # Run
    with torch.no_grad():
        ref_out = op(cpu_sample.input, *cpu_sample.args, **cpu_sample.kwargs)
        test_out = _maybe_compile_call(
            op,
            test_sample,
            device,
            compile_backend,
        )

        if adapter.is_inplace:
            # compare mutated arg0
            ref_out = cpu_sample.input
            test_out = test_sample.input

    ref_out_cpu = to_device(ref_out, torch.device("cpu"))
    rtol, atol = tolerance(first_tensor_dtype(ref_out_cpu))

    # Check if the operation specifies CPU device
    FACTORY_METHODS = {
        "torch.tensor",
        "torch.from_numpy",
        "torch.from_dlpack",
        "torch.arange",
        "torch.range",
        "torch.linspace",
        "torch.logspace",
        "torch.zeros",
        "torch.ones",
        "torch.full",
        "torch.eye",
        "torch.rand",
        "torch,randn",
        "torch.randint",
        "torch.randperm",
        "torch.normal",
        "torch.empty",
        "torch.empty_stride",
        "torch.sparse_coo_tensor",
        "torch.complex",
    }
    is_cpu_operation = False
    if op_name == "torch.to":
        # Check if device argument for torch.to is "cpu"
        if str(test_sample.kwargs.get("device", "")) == "cpu" or (
            test_sample.args
            and len(test_sample.args) > 0
            and str(test_sample.args[0]) == "cpu"
        ):
            is_cpu_operation = True
    else:
        device_str = str(test_sample.kwargs.get("device", ""))
        # default device for Pytorch factory method is "cpu"
        if device_str == "" and op_name in FACTORY_METHODS:
            is_cpu_operation = True
        # Check if device kwarg is "cpu"
        elif device_str == "cpu":
            is_cpu_operation = True

    # Check if the output tensor is on expected device
    if is_cpu_operation:
        assert confirm_device(test_out, torch.device("cpu")), (
            "result must be on cpu for explicit cpu operations"
        )
    else:
        assert confirm_device(test_out, device), "this result must be on spyre"

    test_out_cpu = to_device(test_out, torch.device("cpu"))
    _assert_same(
        testCase,
        ref_out_cpu,
        test_out_cpu,
        rtol=rtol,
        atol=atol,
        case_name=case_name,
        description=description,
        metadata_only=adapter.uninitialized_output,
    )
