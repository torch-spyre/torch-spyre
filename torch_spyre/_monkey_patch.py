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


from collections import namedtuple
from typing import TYPE_CHECKING, Dict, List, Optional, Union

from torch._dynamo.guards import GuardBuilder

from torch_spyre._runtime import ensure_runtime_initialized
from torch_spyre.constants import DEVICE_NAME

if TYPE_CHECKING:
    import torch

    from torch_spyre._C import SpyreTensorLayout


# Sentinel distinguishing "caller didn't pass target_dtype" (-> resolves to
# torch.float16, the Spyre DMA hardware requirement) from an explicit
# ``target_dtype=None`` (-> disable dtype coercion, keep the checkpoint's own
# dtype). Defined without importing torch at module scope, matching this
# file's lazy-import convention (torch is only guaranteed importable once
# this module's patch functions actually run).
_UNSET = object()

# How the safetensors hook lays out a 2D float8_e4m3fn Linear weight (see
# _spyre_tensor_from_safetensors): "default" keeps the checkpoint shape,
# "kernel" returns it transposed to [K, N] in the QFP8WT layout.
_FP8_WEIGHT_LAYOUTS = ("default", "kernel")

_DynamicSpec = namedtuple("_DynamicSpec", "dim min max granularity")

_DYNAMIC_SPEC_KEYS = frozenset({"min", "max", "granularity"})

_DYNAMIC_USAGE_HINT = (
    'x.to("spyre", dynamic={0: {"min": 32, "max": 576, "granularity": 16}})'
)


def _parse_dynamic_spec(dynamic, size) -> _DynamicSpec:
    """Validate a dynamic= declaration against a tensor's shape.

    tensor.to("spyre", dynamic={0: {"min": 32, "max": 576, "granularity":
    16}}): reserve the destination buffer at `max` along `dim` instead of
    the current (warmup) shape, so a later in-place resize up to `max`
    (via aten::resize_ / spyre_resize_) never reallocates and never
    changes the SpyreTensorLayout the recompile guard compares against.
    Scope for now: exactly one dim, and it must be dim 0 (the native
    allocator rejects any other) -- reserving other or several dims is a
    later layer. `granularity` is optional; omitting it means "no step
    restriction" (equivalent to granularity=1).

    A pure function of its arguments -- no device, no real tensor beyond
    its size -- so it can be unit-tested without hardware.
    """
    if not isinstance(dynamic, dict) or len(dynamic) != 1:
        raise ValueError(
            f"dynamic= currently supports exactly one dim, e.g. {_DYNAMIC_USAGE_HINT}"
        )

    ((dim, spec),) = dynamic.items()
    original_dim = dim  # for messages: report what the caller wrote, not
    # the canonicalized index, if canonicalizing still leaves it invalid.

    # bool is a subclass of int, so True would otherwise pass as dim=1.
    if not isinstance(dim, int) or isinstance(dim, bool):
        raise ValueError(f"dynamic={{...}}: dim={dim!r} must be an int")

    if not isinstance(spec, dict):
        raise ValueError(
            f"dynamic={{{original_dim}: ...}}: expected a dict with min, max and "
            f"optionally granularity, got {type(spec).__name__}"
        )

    unknown = set(spec) - _DYNAMIC_SPEC_KEYS
    if unknown:
        raise ValueError(
            f"dynamic={{{original_dim}: ...}}: unknown key(s) {sorted(unknown)}; "
            "expected min, max and optionally granularity"
        )
    if "max" not in spec:
        raise ValueError(f"dynamic={{{original_dim}: ...}} requires a 'max' entry")
    if "min" not in spec:
        raise ValueError(f"dynamic={{{original_dim}: ...}} requires a 'min' entry")

    if dim < 0:
        dim += len(size)

    dim_max = spec["max"]
    dim_min = spec["min"]
    granularity = spec.get("granularity", 1)
    if granularity is None:
        granularity = 1

    # Rules on the declaration itself: these must hold regardless of this
    # call's concrete size, because the declaration is a contract the
    # compiler and every later call will rely on, not just a fact about
    # today's tensor.
    # TODO(#6996): accept min=0 once the device loop can run zero trips.
    if isinstance(dim_min, int) and not isinstance(dim_min, bool) and dim_min == 0:
        raise ValueError(
            f"dynamic={{{dim}: ...}}: min=0 is not supported: a declared size must "
            "be at least 1 (a for_each_tile over it would still run one trip at "
            "size 0, because the device loop tests its count only after the first "
            "trip). To walk no tiles, pass a statically empty tensor: for_each_tile "
            "runs no loop over zero tiles."
        )
    for name, value in (
        ("min", dim_min),
        ("max", dim_max),
        ("granularity", granularity),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(
                f"dynamic={{{dim}: ...}}: {name}={value!r} must be a positive int"
            )
    # Local import: this file must stay importable before torch_spyre's
    # own submodules are guaranteed ready (see _UNSET above), and reading
    # the Inductor layer's config from the eager transfer path is itself
    # a deliberate dependency edge -- one validator shared with the
    # compiler's derived output contracts (reserved_dims_contract.py) beats
    # a duplicated, independently maintained copy of the same rules.
    from torch_spyre._inductor import config as inductor_config

    for violation in inductor_config.reservation_violations(
        dim_min, dim_max, granularity
    ):
        raise ValueError(f"dynamic={{{dim}: ...}}: {violation}")

    if not (0 <= dim < len(size)):
        raise ValueError(
            f"dynamic dim {original_dim} is out of range for tensor of shape "
            f"{tuple(size)}"
        )
    if not (dim_min <= size[dim] <= dim_max):
        raise ValueError(
            f"dynamic={{{dim}: ...}}: current size {size[dim]} at dim {dim} "
            f"is not within [min={dim_min}, max={dim_max}]"
        )
    if size[dim] % granularity != 0:
        raise ValueError(
            f"dynamic={{{dim}: ...}}: current size {size[dim]} at dim {dim} "
            f"is not a multiple of granularity={granularity}"
        )

    return _DynamicSpec(dim=dim, min=dim_min, max=dim_max, granularity=granularity)


def _parse_dynamic_to_args(self, args, kwargs):
    """Validate a ``.to(..., dynamic=...)`` call; return (dtype, non_blocking).

    dynamic= only makes sense for the initial host-to-device copy, so raise
    unless this is an eager CPU -> "spyre" transfer. The returned dtype is
    None when the caller didn't ask for a conversion. Parsed with torch's own
    ``.to()`` parser so dtype and non_blocking are honoured whether they are
    passed positionally or by keyword. A non-default memory_format is rejected.
    """
    import torch

    device, dtype, non_blocking, memory_format = torch._C._nn._parse_to(*args, **kwargs)
    message = (
        'dynamic= is only supported for CPU -> "spyre" transfers, e.g. '
        f"{_DYNAMIC_USAGE_HINT}"
    )
    if device is None or torch.device(device).type != DEVICE_NAME:
        raise ValueError(message)
    if self.device.type != "cpu":
        raise ValueError(message)
    # The buffer keeps the source's strides, so only the default memory
    # formats are meaningful here.
    if memory_format not in (None, torch.preserve_format, torch.contiguous_format):
        raise ValueError(
            f"dynamic= does not support memory_format={memory_format}; "
            "only the default memory format is supported"
        )
    return dtype, non_blocking


def _layout_to_non_blocking(args, kwargs) -> bool:
    """``non_blocking`` of a ``.to(..., device_layout=...)`` call.

    Parsed with torch's own ``.to()`` parser, as on the ``dynamic=`` path. That
    parser rejects ``copy``, which a host-to-device transfer satisfies either
    way, so a ``copy`` keyword is dropped first.
    """
    import torch

    kwargs = {key: value for key, value in kwargs.items() if key != "copy"}
    return torch._C._nn._parse_to(*args, **kwargs)[2]


def _layout_dst_stride(src, device_layout) -> tuple[int, ...]:
    """Host strides of the ``dst`` of ``src.to(device_layout=...)``.

    An expanded device ``src`` gets dense strides, as ``empty_like``, unless the
    layout stores the broadcast (a 0 in ``stride_map`` on a device dim of size
    > 1): then ``dst`` keeps the 0 strides so its host view matches the layout.
    A host ``src`` keeps its strides: the host-to-device copy reads it through
    them.
    """
    import torch

    stride = src.stride()
    if src.device.type == "cpu":
        return stride
    if not any(st == 0 and n > 1 for n, st in zip(src.size(), stride)):
        return stride
    layout = zip(device_layout.device_size, device_layout.stride_map)
    if any(st == 0 and n > 1 for n, st in layout):
        return stride
    return torch.empty_like(src, device="meta").stride()


def _reserve_and_copy(
    src, spec: _DynamicSpec, allocate, non_blocking: bool = False
) -> "torch.Tensor":
    """Allocate at the ceiling, copy the real data in, mark the dim dynamic.

    The shared body of the two reserved transfers. ``allocate(size, stride,
    dtype)`` is the native allocation: ``spyre_empty_reserved`` with the layout
    derived from the shape, or ``spyre_empty_reserved_with_layout`` with the
    layout given. Everything else is the same for both, so it lives here once.
    """
    import torch

    # This path calls the allocator directly via pybind11, bypassing the ATen
    # dispatcher path that ordinarily self-inits the runtime (via the H2D
    # stream pool inside spyre_copy_from -> getCurrentStream). On a fresh
    # process this can be the very first device op, so the runtime must be
    # brought up explicitly here first.
    ensure_runtime_initialized()

    # Local import, same lazy-import convention as the rest of this file
    # (see _UNSET above): torch_spyre._C is a native extension module and
    # this file must stay importable before it's guaranteed ready.
    from torch_spyre._C import copy_tensor

    dst = allocate(src.size(), src.stride(), src.dtype)
    copy_tensor(src, dst, non_blocking=non_blocking)

    # mark_dynamic must run eagerly, before any compile, so Dynamo treats
    # `dim` as symbolic from the first trace.
    #
    # Bare on purpose. min=/max= install a StrictMinMaxConstraint, and the
    # divisibility check for_each_tile records (torch._check(length %
    # tile_size == 0), wsr/for_each_tile.py) then raises
    # ConstraintViolationError, because not every value in the range is a
    # multiple. The declared range reaches the compiler through
    # get_reserved_dims instead: the Spyre compile_fx wrapper reads it once per
    # compile from the graph inputs and builds a for_each_tile loop's geometry
    # at the declared maximum, with the size bound at launch. The range checks
    # inside the trace are still written by the traced function.
    torch._dynamo.mark_dynamic(dst, spec.dim)
    return dst


def _transfer_reserved(
    src, spec: _DynamicSpec, non_blocking: bool = False
) -> "torch.Tensor":
    """Reserve at the ceiling with the layout derived from the shape."""
    from torch_spyre._C import spyre_empty_reserved

    def allocate(size, stride, dtype):
        return spyre_empty_reserved(
            size, stride, dtype, spec.dim, spec.min, spec.max, spec.granularity
        )

    return _reserve_and_copy(src, spec, allocate, non_blocking)


def _transfer_reserved_with_layout(
    src, spec: _DynamicSpec, device_layout, non_blocking: bool = False
):
    """``_transfer_reserved`` with the device layout given instead of derived.

    The layout describes the buffer at ``max``, so the reserved host dimension
    must occupy exactly one device dimension of it, whole (the one whose
    stride-map entry is the host stride of the reserved dimension), not the
    stick-elements dimension, with extent ``max``. The native allocation
    checks that before anything is allocated and raises a ``RuntimeError``
    naming the rule it broke.
    """
    from torch_spyre._C import spyre_empty_reserved_with_layout

    def allocate(size, stride, dtype):
        return spyre_empty_reserved_with_layout(
            size,
            stride,
            dtype,
            device_layout,
            spec.dim,
            spec.min,
            spec.max,
            spec.granularity,
        )

    return _reserve_and_copy(src, spec, allocate, non_blocking)


def _sharding_key(tensor) -> tuple | None:
    """Address-free sharding signature of a real Spyre tensor, else None.

    Part of guards and the FX graph cache key: a sharded input compiles to a
    non-unified kernel, so it must never reuse an unsharded kernel (or one
    with another sharding), and vice versa. A ``Replicate()``-tagged tensor
    has its own signature, so its placement is part of what a kernel was
    compiled for and a replicated tensor never shares an entry with a plain
    unified one.
    """
    import torch

    if (
        not isinstance(tensor, torch.Tensor)
        or getattr(tensor, "device", None) is None
        or tensor.device.type != DEVICE_NAME
        or isinstance(tensor, torch._subclasses.FakeTensor)
    ):
        return None
    from torch_spyre import _C

    if _C._spyre_is_replicated(tensor):
        # (kind, copies): one unified copy today; a per-core replica would be
        # a different copy count, hence a different key.
        return ("replicate", 1)
    if not _C._spyre_is_sharded(tensor):
        return None
    info = _C._spyre_sharding_info(tensor)
    return (info["shard_dim"], info["num_shards"], info["shard_device_bytes"])


def _patch_tensor_for_spyre():
    import torch

    if getattr(torch.Tensor, "_spyre_tensor_patched", False):
        return

    from torch._subclasses.functional_tensor import FunctionalTensor
    from torch.utils._device import _device_constructors

    _device_constructors()  # warm the cache with the original torch.empty

    orig_repr = torch.Tensor.__repr__
    orig_to = torch.Tensor.to
    orig_empty = torch.empty

    def spyre_aware_repr(self):
        dev = getattr(self, "device", None)
        if dev is not None and dev.type == DEVICE_NAME:
            try:
                s = orig_repr(self.to("cpu"))
            except Exception:
                # Fallback if .to("cpu") fails for some weird reason
                return (
                    f"SpyreTensor(shape={tuple(self.shape)}, "
                    f"dtype={self.dtype}, device={self.device})"
                )
            if "device=" in s:
                return s.replace("device='cpu'", f"device='{self.device}'")
            if s.endswith(")"):
                s = s[:-1] + f", device='{self.device}')"
            else:
                # Odd case: just append device info
                s = s + f" (device='{self.device}')"
            return s

        # Non-spyre tensors use normal behavior
        return orig_repr(self)

    def device_tensor_layout(self: torch.Tensor) -> Optional["SpyreTensorLayout"]:
        if self.device is not None and self.device.type == DEVICE_NAME:
            if isinstance(self, torch._subclasses.FakeTensor):
                return None  # catch FakeTensor BEFORE calling device_tensor_layout()
            from torch_spyre._C import get_spyre_tensor_layout

            return get_spyre_tensor_layout(self)
        else:
            return None

    def spyre_to(self, *args, device_layout=None, dynamic=None, **kwargs):
        if dynamic is not None:
            dtype, non_blocking = _parse_dynamic_to_args(self, args, kwargs)
            spec = _parse_dynamic_spec(dynamic, self.size())
            # Convert on the host first: the reserved buffer is allocated
            # and filled at the dtype the caller asked for.
            src = self if dtype is None or dtype == self.dtype else orig_to(self, dtype)
            if device_layout is not None:
                # The caller's layout describes the buffer at the declared
                # max; it is checked against the declaration, not derived.
                return _transfer_reserved_with_layout(
                    src, spec, device_layout, non_blocking
                )
            return _transfer_reserved(src, spec, non_blocking)
        if device_layout is None:
            # During Dynamo tracing this wrapper is an allow_in_graph leaf: keep
            # the operation device-local so Inductor sees and lowers the dtype
            # conversion. The host-staged path below is only for real eager
            # tensors; introducing CPU copies while tracing would put
            # DeviceCopy nodes into the compiled graph. A FunctionalTensor is
            # AOTAutograd tracing outside Dynamo: aot_compile runs the backend
            # after the Dynamo trace has ended, so is_compiling() is False there.
            # TODO(pytorch/pytorch#209410): drop the FunctionalTensor check once
            # aot_compile_fullgraph calls the backend under
            # _compile_session_context().
            if (
                torch.compiler.is_compiling()
                or isinstance(self, torch._subclasses.FakeTensor)
                or isinstance(self, FunctionalTensor)
                or torch._is_functional_tensor(self)
            ):
                return orig_to(self, *args, **kwargs)

            # Support D2H and H2D dtype casting via DCI (DataConversionInfo) in
            # spyre_mem.cpp. Same-device casting is routed through the standalone
            # compiled to_dtype_d2d path, whose lowering converts on device.
            # Unsupported conversion pairs are still accepted here: the compiled
            # lowering checks DtypeOpTable and uses to_dtype_cpu, preserving the
            # previous host-roundtrip fallback and warning.
            _device = kwargs.get("device", None)
            _dtype = kwargs.get("dtype", None)
            if args:
                first = args[0]
                if isinstance(first, torch.Tensor):
                    # ``self.to(other)`` adopts both properties from ``other``.
                    _device = first.device
                    _dtype = first.dtype
                elif isinstance(first, torch.dtype):
                    # ``self.to(dtype)`` keeps the current device.
                    _dtype = first
                elif isinstance(first, (str, torch.device)):
                    _device = first
                    if len(args) > 1 and isinstance(args[1], torch.dtype):
                        _dtype = args[1]

            target_device = self.device if _device is None else torch.device(_device)

            if (
                self.device.type == DEVICE_NAME
                and target_device.type == DEVICE_NAME
                and _dtype is not None
                and _dtype != self.dtype
            ):
                # device_layout is necessarily None in this branch (guarded at
                # function entry), so this dtype-only op drops no layout request.
                return torch.ops.spyre.to_dtype_d2d(self, _dtype, self.storage_offset())

            return orig_to(self, *args, **kwargs)
        else:
            # Check if copy kwarg is explicitly set
            copy = kwargs.get("copy")
            device = kwargs.get("device")

            # Determine dtype and device from the supported Tensor.to forms.
            dtype = None
            if len(args) > 0:
                # If args[0] is a dtype instance, use it
                if isinstance(args[0], torch.dtype):
                    dtype = args[0]
                # If args[0] is a Tensor, use its dtype
                elif isinstance(args[0], torch.Tensor):
                    dtype = args[0].dtype
                    device = args[0].device
                elif isinstance(args[0], (str, torch.device)):
                    device = args[0]
                    if len(args) > 1 and isinstance(args[1], torch.dtype):
                        dtype = args[1]

            # Check for dtype in kwargs
            if dtype is None and "dtype" in kwargs:
                dtype = kwargs["dtype"]

            # Check for tensor kwarg
            if dtype is None and "tensor" in kwargs:
                tensor_arg = kwargs["tensor"]
                if isinstance(tensor_arg, torch.Tensor):
                    dtype = tensor_arg.dtype

            # Fall back to self.dtype if no dtype was specified
            if dtype is None:
                dtype = self.dtype

            # The C++ allocator takes a real c10::Device so it can select the
            # correct Spyre allocator before creating storage.  Tensor.to also
            # accepts string destinations, so normalize that public form at
            # the Python boundary without losing an explicit device index.
            if device is not None:
                device = torch.device(device)

            # spyre_empty_with_layout is a direct pybind11 call that bypasses
            # the ATen dispatcher path (which self-inits the runtime via the
            # stream pool). On a fresh process this can be the very first Spyre
            # device op, so bring up the runtime explicitly first (issue #6129).
            ensure_runtime_initialized()

            from torch_spyre._C import spyre_empty_with_layout

            dst = spyre_empty_with_layout(
                self.size(),
                _layout_dst_stride(self, device_layout),
                dtype,
                device_layout,
                device=device,
            )

            if self.device.type == "cpu":
                from torch_spyre._C import copy_tensor

                copy_tensor(
                    self, dst, non_blocking=_layout_to_non_blocking(args, kwargs)
                )
                return dst
            else:  # device to device copy
                # If device_layout is the same as self and copy is not True, return self
                current_layout = device_tensor_layout(self)
                if (
                    not copy
                    and current_layout is not None
                    and current_layout == device_layout
                    and self.device == dst.device
                ):
                    return self
                else:
                    # Pass storage_offsets explicitly: a graph input's
                    # storage_offset is dropped by Inductor, so the lowering
                    # must re-introduce it in-graph (see copy_from_d2d in
                    # customops.py and lower_spyre_from_d2d).
                    torch.ops.spyre.copy_from_d2d(
                        self, dst, self.storage_offset(), dst.storage_offset()
                    )
                    return dst

    def spyre_empty(
        *args,
        size=None,
        device_layout=None,
        out=None,
        dtype=None,
        layout=torch.strided,
        device=None,
        requires_grad=False,
        pin_memory=False,
        memory_format=torch.contiguous_format,
    ):
        # torch.empty supports size as either a positional arg or keyword arg.
        # Normalise so downstream always receives it as positional.
        if size is not None:
            if args:
                raise TypeError(
                    "empty() received an invalid combination of arguments - got (tuple, size=tuple)"
                )
            args = (size,)

        if (
            device_layout is None
        ):  # use original implementation if no layout is provided
            kwargs = dict(
                out=out,
                dtype=dtype,
                layout=layout,
                requires_grad=requires_grad,
                pin_memory=pin_memory,
                memory_format=memory_format,
            )
            if device is not None:
                kwargs["device"] = device
            return orig_empty(*args, **kwargs)
        else:
            # layout_opt is omitted; c10::Layout has no pybind11 type caster,
            # so py_empty_with_layout drops that parameter and always uses
            # the default (Strided).
            # empty_with_layout is a direct pybind11 call that bypasses the
            # ATen dispatcher path (which self-inits the runtime via the
            # stream pool). On a fresh process this can be the very first Spyre
            # device op, so bring up the runtime explicitly first (issue #6129).
            ensure_runtime_initialized()

            from torch_spyre._C import empty_with_layout

            return empty_with_layout(
                *args, device_layout, dtype, device, pin_memory, memory_format
            )

    torch.Tensor.__repr__ = spyre_aware_repr
    torch.Tensor.device_tensor_layout = device_tensor_layout
    torch.Tensor._spyre_tensor_patched = True
    torch.Tensor.to = spyre_to
    # Dynamo cannot trace INTO the Python ``spyre_to``: it inlines the wrapper,
    # hits the C++ ``orig_to`` call, and graph-breaks — forcing the whole region
    # to run eager, where D2D dtype casts (e.g. fp16<->bf16) are wrong. Mark
    # ``.to`` allow_in_graph so Dynamo treats it as a leaf and traces its tensor
    # semantics (-> prims.convert_element_type) directly, keeping the region
    # compiled. (An ``is_compiling()`` guard inside spyre_to does NOT help — the
    # break fires on ``orig_to`` regardless of the branch taken.)
    #
    # Scope note: this is a process-global registration affecting every user of
    # ``torch.Tensor.to``, not just Spyre. That is acceptable here because
    # torch-spyre already monkey-patches ``torch.Tensor.to`` globally (line
    # above), so this backend already owns ``.to``'s behavior in-process;
    # marking it allow_in_graph only changes how Dynamo traces it (as a leaf),
    # which is harmless for cpu/other-backend tensors (spyre_to falls through to
    # ``orig_to`` semantics for them).
    torch._dynamo.allow_in_graph(torch.Tensor.to)
    torch.empty = spyre_empty
    # Same as torch.full below: torch.jit.script matches torch.empty by identity in
    # its builtin table, so scripting any function that calls it fails once patched.
    # Recheck on a PyTorch upgrade (torch.jit._builtins is private).
    torch.jit._builtins._register_builtin(spyre_empty, "aten::empty")
    # AOTAutogradCache finds a graph's call targets by import path; publish both
    # wrappers at module level so graphs that call them can be cached (see
    # torch_spyre._inductor._allow_tensor_wrapper_caching).
    for wrapper in (spyre_to, spyre_empty):
        wrapper.__qualname__ = wrapper.__name__
        globals()[wrapper.__name__] = wrapper

    orig_full = torch.full
    # The torch.full kwargs that torch.empty also takes.
    _FULL_EMPTY_KWARGS = {"dtype", "device", "layout", "requires_grad", "pin_memory"}
    # The torch.full kwargs that device_layout= handles or rejects by name; any other
    # one (``names=``, ...) would be dropped, so it is refused.
    _FULL_LAYOUT_KWARGS = _FULL_EMPTY_KWARGS | {"out"}

    def _full_dtype_from_tensor(fill_value):
        """The dtype torch.full gives a constant filled from a tensor: bool, int64,
        or the default float or complex dtype, whatever the tensor's own dtype."""
        from torch._prims_common import dtype_to_type, type_to_dtype

        return type_to_dtype(dtype_to_type(fill_value.dtype))

    def spyre_full(size, fill_value, *, device_layout=None, **kwargs):
        if device_layout is None:
            # While compiling, Dynamo rewrites torch.full(size, tensor) as empty +
            # fill_, so the tensor is not read with .item().  Its handler is looked up
            # by the torch.full that exists when Dynamo first builds its handler
            # table, which is after this patch, so it is keyed on this wrapper and
            # never matches.  Do the same rewrite here (as Dynamo does, a Parameter is
            # left alone).  This mirrors handle_full in torch/_dynamo/variables/torch.py
            # as of torch 2.14; recheck it on a PyTorch upgrade.
            if (
                isinstance(fill_value, torch.Tensor)
                and not isinstance(fill_value, torch.nn.Parameter)
                and torch.compiler.is_compiling()
                and kwargs.keys() <= _FULL_EMPTY_KWARGS
                and not kwargs.get("requires_grad")
            ):
                if kwargs.get("dtype") is None:
                    kwargs["dtype"] = _full_dtype_from_tensor(fill_value)
                return orig_empty(size, **kwargs).fill_(fill_value.detach())
            return orig_full(size, fill_value, **kwargs)
        from torch_spyre._C import SpyreTensorLayout

        if not isinstance(device_layout, SpyreTensorLayout):
            raise TypeError(
                "torch.full device_layout= must be a SpyreTensorLayout, "
                f"got {type(device_layout).__name__}"
            )
        if not isinstance(fill_value, (bool, int, float)):
            raise TypeError(
                "torch.full with device_layout= needs a Python bool, int or float "
                f"fill_value, got {type(fill_value).__name__}"
            )
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        unsupported = [k for k in kwargs if k not in _FULL_LAYOUT_KWARGS]
        unsupported += [
            k for k in ("out", "requires_grad", "pin_memory") if kwargs.get(k)
        ]
        if kwargs.get("layout", torch.strided) != torch.strided:
            unsupported.append("layout")
        if unsupported:
            raise TypeError(
                f"torch.full with device_layout= does not support {unsupported}"
            )
        device = kwargs.get("device")
        # Default to float16 (Spyre's default dtype) rather than inferring from
        # fill_value like real torch.full would: callers using device_layout= are
        # explicitly targeting Spyre and must pass dtype= if they want another one.
        # The dtype is checked in spyre::full_with_layout (FULL_LAYOUT_DTYPES).
        dtype = kwargs.get("dtype") or torch.float16
        # The layout is checked against size inside spyre::full_with_layout (and its
        # fake kernel), not here: Dynamo inlines this wrapper, and checking the size
        # here would specialize a dynamic size before the lowering can reject it.
        return torch.ops.spyre.full_with_layout(
            list(size),
            float(fill_value),
            torch.device(device if device is not None else "spyre"),
            dtype,
            device_layout,
        )

    # Unlike spyre_to, spyre_full is not allow_in_graph: Dynamo inlines it, so a graph
    # holds the torch.ops.spyre.full_with_layout call (the SpyreTensorLayout argument
    # is a constant opaque type, see customops._register_stl_as_constant) and no
    # wrapper that the AOTAutograd cache would need to know.
    # Dynamo inlines spyre_full only because its cached trace-rule map is built
    # before torch.full is patched here.  If that order flips, spyre_full would be
    # looked up as a leaf and land in the graph;
    # test_graph_with_full_layout_is_cached_without_the_wrapper_flag (in
    # tests/inductor/test_tensor_wrapper_cache_flag.py) checks the wrapper is gone.
    # Recheck on a PyTorch upgrade.
    torch.full = spyre_full
    # torch.jit.script resolves torch.full by identity against its builtin table, so
    # without this any scripted function calling torch.full fails once patched.
    # Recheck on a PyTorch upgrade (torch.jit._builtins is private).
    torch.jit._builtins._register_builtin(spyre_full, "aten::full")

    # ── Optimal weight loading (issue #1339) ──────────────
    # Patch dim_order=[1,0] transfer + nn.Module.to override (issue #1339).
    try:
        from torch_spyre.model_utils import patch_module_to_for_spyre

        patch_module_to_for_spyre()
    except Exception as e:  # pragma: no cover - defensive
        import warnings

        warnings.warn(f"Failed to install optimal weight layout patches: {e}")

    # ── SpyreTensorLayout Guard Extension ────────────
    # Extends TENSOR_MATCH to guard on SpyreTensorLayout
    # preventing wrong compiled graph reuse when layout
    # changes.
    # ─────────────────────────────────────────────────

    _original_TENSOR_MATCH = GuardBuilder.TENSOR_MATCH

    def _layout_guard_of(value):
        """The check of what TENSOR_MATCH does not compare, or None if there is none.

        The layout, storage offset (#3770), sharding (a sharded input compiles to a
        non-unified kernel) and dynamic= reservation (the layout only reflects max).
        None for a value that is not a Spyre tensor, or is a fake one, which has no
        layout. Raises, as device_tensor_layout() does, for a Spyre tensor without a
        SpyreTensorLayout.
        """
        if (
            not isinstance(value, torch.Tensor)
            or value.device.type != DEVICE_NAME
            or isinstance(value, torch._subclasses.FakeTensor)
        ):
            return None
        from torch_spyre._C import _spyre_layout_guard

        return _spyre_layout_guard(value)

    def _spyre_TENSOR_MATCH(self, guard, value=None):
        # run original TENSOR_MATCH
        _original_TENSOR_MATCH(self, guard, value=value)
        # get tensor value
        if value is None:
            value = self.get(guard)
        ## dereference WeakRef if needed
        if isinstance(value, torch.utils.weak.TensorWeakRef):
            value = value()

        layout_guard = _layout_guard_of(value)
        if layout_guard is None:
            return

        # On the same node as TENSOR_MATCH. A C++ callable rather than a lambda:
        # Dynamo checks it for every guarded Spyre tensor, weights included, on
        # every call of a compiled function.
        tensor_guard_manager = self.get_guard_manager(guard)
        tensor_guard_manager.add_lambda_guard(
            layout_guard,
            [f"SpyreTensorLayout({guard.name}) == {layout_guard!r}"],
            guard.user_stack,
        )

    # ── invoke_subgraph reuse support ────────────────────────────────────
    # Because we replace GuardBuilder.TENSOR_MATCH, guards it builds report
    # their type (via Guard.create_fn_name(), i.e. create_fn.__name__) as
    # "_spyre_TENSOR_MATCH" rather than "TENSOR_MATCH". torch's
    # invoke_subgraph subgraph-reuse path (torch._dynamo.variables.
    # invoke_subgraph) looks each guard's type up in GUARD_VALUE_DISPATCH to
    # re-evaluate it mid-trace; an unknown type there is a hard error
    # ("subgraph_reuse: unsupported guard type ..."). So any use of
    # torch.compiler.nested_compile_region would abort once this patch is
    # installed.
    #
    # Register a spec under our name that runs stock TENSOR_MATCH's metadata
    # check and then the same layout guard object the runtime guard above
    # adds, so the two cannot disagree on what a subgraph may be reused for.
    # Guarded behind availability so older torch without the reuse machinery
    # is unaffected.
    try:
        from torch._dynamo.guards import (
            GUARD_VALUE_DISPATCH,
            GuardCheckSpec,
            extract_tensor_metadata,
        )
    except ImportError:
        # torch predates invoke_subgraph reuse — nothing to register.
        pass
    else:

        def _spyre_tensor_reuse_metadata(guard, value):
            return extract_tensor_metadata(value), _layout_guard_of(value)

        def _spyre_tensor_reuse_eval(value, metadata):
            base_metadata, layout_guard = metadata
            return (
                isinstance(value, torch.Tensor)
                and extract_tensor_metadata(value) == base_metadata
                and (layout_guard is None or layout_guard(value))
            )

        _spyre_reuse_spec = GuardCheckSpec(
            get_metadata_fn=_spyre_tensor_reuse_metadata,
            eval_fn=_spyre_tensor_reuse_eval,
        )
        # Attach for the auto-dispatch scan, and register directly under the
        # name Guard.create_fn_name() produces for guards this builder makes.
        # GUARD_VALUE_DISPATCH is built once (at torch import, before this
        # patch runs), so a direct insert is required — the scan does not
        # re-run.
        _spyre_TENSOR_MATCH.guard_check_spec = _spyre_reuse_spec
        GUARD_VALUE_DISPATCH["_spyre_TENSOR_MATCH"] = _spyre_reuse_spec

    GuardBuilder.TENSOR_MATCH = _spyre_TENSOR_MATCH
    # ───────────────────FxGraph Cache Key Extension ───────────────────
    # Extends FxGraphHashDetails to include SpyreTensorLayout in the cache key
    # preventing incorrect disk cache hits across process boundaries.
    # ──────────────────────────────────────────────────────────────────────────
    _patch_fx_graph_hash()
    # ─────────────── invoke_subgraph subgraph decompositions ───────────────
    # Threads the Spyre decomposition table into the re-trace of every
    # nested_compile_region / invoke_subgraph subgraph body, so ops that must
    # be decomposed on Spyre (notably SDPA → online-softmax) are decomposed
    # inside the HOP body — not just in the top-level graph.
    # ──────────────────────────────────────────────────────────────────────────
    _patch_invoke_subgraph_decompositions()
    # ─────────────── scan input-to-input aliasing (#4893) ───────────────
    # Lets scan's body read loop inputs that share a storage, e.g. K and V split
    # from one fused QKV projection and captured whole by an outer for_each_tile.
    # ──────────────────────────────────────────────────────────────────────────
    _patch_scan_input_aliasing()
    # ──────── while_loop writes to additional inputs (pytorch#195393) ────────
    # Keeps a loop whose only effect is writing a captured tensor, such as
    # for_each_tile(out=...)'s destination, and orders later reads after it.
    # Remove in torch 2.15: https://github.com/pytorch/pytorch/pull/195393
    # ──────────────────────────────────────────────────────────────────────────
    _patch_while_loop_additional_input_mutation()

    # ── Safetensors Spyre-aware loading (monkey-patch) ──────────────────────
    # Monkey-patches the three public Python entry points to support
    # device="spyre". Unrelated to invoke_subgraph decompositions, so this is
    # called directly from here rather than from inside
    # _patch_invoke_subgraph_decompositions() (which also has its own early
    # return for idempotency, and would silently skip this call on any
    # re-entry after the first).
    # ──────────────────────────────────────────────────────────────────────
    try:
        _patch_safetensors_for_spyre()
    except Exception as e:  # pragma: no cover - safetensors may not be installed
        import warnings

        warnings.warn(f"Failed to install safetensors Spyre patches: {e}")


def _patch_fake_tensor_device_init():
    """Force ``FakeTensorMode.avoid_device_init`` to True for the Spyre backend.

    A workaround to let FakeTensors on Spyre really be Fake - ie not use the device.
    Without this patch, we observe device memcpy's during compilation
    where this is not expected/needed.

    TODO: Once upstream Pytorch issue: #203190 is resolved, this can be removed.
    """
    from torch._subclasses.fake_tensor import FakeTensorMode

    # using __dict__ to be resilient to changes in FakeTensorMode
    # such as the open PR: https://github.com/pytorch/pytorch/pull/202561
    current = FakeTensorMode.__dict__.get("avoid_device_init", None)

    if current is None:
        import warnings

        warnings.warn(
            "Failed to install patch to avoid device init under FakeTensor: real tensors used on Spyre for compilation!"
        )
        return

    def _spyre_avoid_device_init(self):
        return True

    FakeTensorMode.avoid_device_init = property(_spyre_avoid_device_init)


def _patch_invoke_subgraph_decompositions():
    """Thread the Spyre decomp table into invoke_subgraph subgraph re-traces.

    torch-spyre installs its decomposition table only on the patched top-level
    ``compile_fx``/``compile_fx_inner`` (see ``torch_spyre/_inductor``). But
    ``torch.compiler.nested_compile_region`` bodies (the ``invoke_subgraph``
    HOP) are RE-TRACED separately, via
    ``reenter_make_fx(subgraph, subgraph_decomp_table=_extract_nested_region_config(subgraph))``.
    ``_extract_nested_region_config`` reads
    ``gm.meta["nested_region_config"].decompositions`` which is ``None`` unless
    the user passed an explicit ``NestedCompileRegionOptions(decompositions=...)``.
    With ``None``, the subgraph body is re-traced with NO decomposition table —
    so e.g. ``aten.scaled_dot_product_attention`` survives in the subgraph and
    torch-spyre lowers it incorrectly (Blocker 6: correct when a single call is
    inlined by Inductor, wrong once ≥2 calls keep it as a shared HOP body).

    This patch wraps ``_extract_nested_region_config`` so that when it returns
    ``None`` (the region inherits its parent's decompositions) AND we are inside
    a Spyre ``compile_fx`` call, it returns ``get_spyre_decomp_table()`` instead.
    An explicit user-provided table is respected unchanged, and — because the
    gate is the ``in_spyre_compile()`` thread-local set by the patched
    ``compile_fx`` wrapper — a nested_compile_region compiled outside a Spyre
    compile (pure-CPU) is left alone.

    Why the thread-local (not device inspection): at HOP re-trace time the
    subgraph body is traced on fake tensors whose device is not ``spyre`` and
    whose weights are lifted as inputs, so scanning the subgraph GraphModule's
    tensor devices always reports "not Spyre" (B6DIAG3, device-proven). The
    reliable signal that this re-trace belongs to a Spyre compile is that a
    Spyre ``compile_fx`` is on the stack — which ``_wrapper`` records.

    Guarded behind availability so a torch without the invoke_subgraph reenter
    machinery is unaffected. Idempotent.
    """
    import sys

    mod = sys.modules.get("torch._higher_order_ops.invoke_subgraph")
    if mod is None:
        try:
            import torch._higher_order_ops.invoke_subgraph as mod  # noqa: F811
        except ImportError:
            # torch predates the invoke_subgraph reenter path — nothing to do.
            return

    original = getattr(mod, "_extract_nested_region_config", None)
    if original is None or getattr(original, "_spyre_decomp_patched", False):
        return

    def _spyre_extract_nested_region_config(fn):
        # Respect an explicit user-provided table; otherwise, if this HOP
        # re-trace is happening inside a Spyre compile, thread the Spyre decomp
        # table so ops that must be decomposed on Spyre (notably SDPA →
        # online-softmax) are decomposed inside the region body.
        table = original(fn)
        if table is not None:
            return table
        from torch_spyre._inductor import in_spyre_compile

        if not in_spyre_compile():
            return None
        from torch_spyre._inductor.decompositions import get_spyre_decomp_table

        return get_spyre_decomp_table()

    _spyre_extract_nested_region_config._spyre_decomp_patched = True
    mod._extract_nested_region_config = _spyre_extract_nested_region_config


def _patch_scan_input_aliasing() -> bool:
    """Let ``scan`` read loop inputs that share a storage (torch-spyre#4893).

    The SDPA decomposition's outer ``for_each_tile`` levels (query, GQA group) capture
    K and V whole, and with a fused QKV projection those are two views of one
    storage. torch 2.13's ``scan`` rejects two inputs on one storage, in Dynamo's HOP
    check and again in its functionalization, although it also rejects every input
    mutation, so such inputs are read-only. Both checks now accept input-input
    aliasing for ``scan``; Dynamo's still rejects it when an aliased input requires
    grad, and input-output and output-output aliasing stay rejected.

    torch 2.14 lets ``scan`` mutate captured inputs under ``no_grad``, so aliased
    inputs are no longer read-only by construction. Dynamo's check therefore also
    keeps rejecting an aliased pair when either input is mutated: functionalization
    treats the two as independent, and a write through one would not be seen
    through the other (upstream rejects the same case since pytorch/pytorch#199688).

    Carries need no extra check: neither stock Inductor nor torch-spyre's loop
    lowering (``_carry_real_input_is_private``) writes a carry's storage in place
    while anything else can read it.

    Applied process-wide, so CPU and CUDA scans in the same process are relaxed
    too. Only on torch 2.13 and 2.14, whose patched functions are identical; other
    versions are skipped with a warning. Returns whether the patch is active.
    Idempotent.

    TODO(#4893): remove with the first torch release that carries the upstream fix.
    """
    import contextvars
    import functools
    import sys

    import torch
    from torch.utils import _pytree as pytree

    release = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
    if release not in ((2, 13), (2, 14)):
        import warnings

        warnings.warn(
            f"scan input-aliasing patch not applied on torch {torch.__version__}; "
            "fused-QKV attention may fail to compile (torch-spyre#4893)."
        )
        return False

    import torch._dynamo.output_graph as output_graph
    import torch._dynamo.variables.higher_order_ops as hop_vars
    import torch._higher_order_ops.scan  # noqa: F401
    import torch._higher_order_ops.utils as hop_utils

    scan_op = sys.modules["torch._higher_order_ops.scan"].scan_op
    tracer_cls = output_graph.SubgraphTracer
    if getattr(tracer_cls.has_aliasing, "_spyre_scan_aliasing_patched", False):
        return True

    relaxed = contextvars.ContextVar("spyre_scan_input_aliasing", default=False)
    original_has_aliasing = tracer_cls.has_aliasing
    original_check = hop_vars.check_aliasing_and_input_mutation
    original_functionalize_check = hop_utils._check_alias_and_mutation

    def has_aliasing(self):
        """Torch's own check, or for scan a copy of it that skips input pairs."""
        if not relaxed.get():
            return original_has_aliasing(self)
        storages = hop_vars.get_tensor_storages
        example = hop_utils._collect_fake_inputs
        # A mutated input is only safe if nothing else views its storage:
        # functionalization treats subgraph inputs as independent, so a write
        # through one view would not be seen through another. torch 2.14 lets
        # scan mutate captured inputs under no_grad, so such a pair must still be
        # rejected (as upstream does since pytorch/pytorch#199688).
        mutated_idx = set(self.has_input_mutation().mutated_input_indices)
        mutated = {n for i, n in enumerate(self.graph.nodes) if i in mutated_idx}

        input_storages = {}
        for node in self.graph.nodes:
            if node.op != "placeholder":
                break
            value = example([node])[0]
            if not isinstance(value, torch.Tensor):
                continue
            for storage in storages(value):
                if storage in input_storages:
                    first = input_storages[storage]
                    if first in mutated or node in mutated:
                        msg = (
                            "Input-to-input aliasing with input mutation detected "
                            f"at nodes {first} and {node}: a write through one "
                            "would not be seen through the other"
                        )
                        return output_graph.AliasingInfo(True, msg)
                    if not (value.requires_grad or example([first])[0].requires_grad):
                        continue
                    msg = (
                        f"Input-to-input aliasing detected at nodes {first} and {node}"
                    )
                    return output_graph.AliasingInfo(True, msg)
                input_storages[storage] = node

        output_storages = {}
        out_nodes = self.graph.find_nodes(op="output")[0]
        for out_node in pytree.tree_leaves(out_nodes.args[0]):
            if not out_node:
                continue
            value = example([out_node])[0]
            if isinstance(value, list):
                raise AssertionError("example_value must not be a list")
            if not isinstance(value, torch.Tensor):
                continue
            for storage in storages(value):
                if storage in output_storages:
                    msg = (
                        "Output-to-output aliasing detected at nodes "
                        f"{output_storages[storage]} and {out_node}"
                    )
                    return output_graph.AliasingInfo(True, msg)
                output_storages[storage] = out_node

        shared = input_storages.keys() & output_storages.keys()
        if shared:
            aliased = ", ".join(
                f"{input_storages[s]} and {output_storages[s]}" for s in shared
            )
            msg = f"Input-to-output aliasing detected at nodes {aliased}"
            return output_graph.AliasingInfo(True, msg)
        return output_graph.AliasingInfo(False, "")

    @functools.wraps(original_check)
    def check_aliasing_and_input_mutation(
        subtracer, graph, supports_input_mutation, supports_aliasing, source_target
    ):
        token = relaxed.set(source_target is scan_op)
        try:
            return original_check(
                subtracer,
                graph,
                supports_input_mutation,
                supports_aliasing,
                source_target,
            )
        finally:
            relaxed.reset(token)

    @functools.wraps(original_functionalize_check)
    def _check_alias_and_mutation(graph_module, inputs_fake, name, pre_dispatch):
        # scan_functionalize is the only caller passing "scan".
        if name != "scan":
            return original_functionalize_check(
                graph_module, inputs_fake, name, pre_dispatch
            )
        result = hop_utils.potential_input_alias_or_mutation(
            graph_module, inputs_fake, pre_dispatch
        )
        # True: the analysis could not run (UnsupportedAliasMutationException).
        if result is True:
            raise RuntimeError(f"{name} might be aliasing the input or the output!")
        (_input_input, input_output, output_output), mutation = result
        if input_output or output_output:
            raise RuntimeError(f"{name} might be aliasing the input or the output!")
        if mutation:
            raise RuntimeError(f"{name} might be modifying the input!")

    has_aliasing._spyre_scan_aliasing_patched = True  # type: ignore[attr-defined]
    tracer_cls.has_aliasing = has_aliasing
    hop_vars.check_aliasing_and_input_mutation = check_aliasing_and_input_mutation
    hop_utils._check_alias_and_mutation = _check_alias_and_mutation
    return True


def _patch_while_loop_additional_input_mutation() -> bool:
    """Declare a while_loop's writes to its additional inputs (pytorch/pytorch#195393).

    torch 2.14's ``WhileLoop.create`` gives a ``MutationOutput`` only to a carried
    input the body writes. An additional input the body writes, such as the
    destination ``for_each_tile(out=...)`` passes through ``scan``'s input
    mutation, gets none. The scheduler then drops a loop whose outputs are unused,
    and does not order later reads of that input after the loop. Both silently
    give wrong results. This registers a ``MutationOutput`` for every additional
    input the body mutates, as torch 2.15 does.

    Only on torch 2.14: 2.13's scan cannot mutate its inputs, and 2.15 has the fix.
    Returns whether the patch is active. Idempotent.

    TODO: remove in torch 2.15, which ships the upstream fix,
    https://github.com/pytorch/pytorch/pull/195393. TestWhileLoopMutationBackportProbe
    in tests/inductor/test_for_each_tile.py XPASSes then.
    """
    import functools

    import torch

    release = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
    if release != (2, 14):
        return False

    from torch._higher_order_ops.utils import check_input_alias_and_mutation
    from torch._inductor import ir
    from torch._inductor.virtualized import V

    if getattr(ir.WhileLoop.create, "_spyre_additional_mutation_patched", False):
        return True
    original_create = ir.WhileLoop.create.__func__

    @functools.wraps(original_create)
    def create(cls, cond_fn, body_fn, carried_inputs, additional_inputs, *args, **kw):
        first_new_op = len(V.graph.operations)
        outputs = original_create(
            cls, cond_fn, body_fn, carried_inputs, additional_inputs, *args, **kw
        )
        loops = [
            op
            for op in V.graph.operations[first_new_op:]
            if isinstance(op, ir.WhileLoop)
        ]
        if len(loops) != 1:
            raise AssertionError(
                f"expected WhileLoop.create to register one WhileLoop, got {loops}"
            )
        (loop,) = loops
        if not loop.additional_inputs:
            return outputs
        fx_node = V.graph.current_node
        fake_inputs = [x.meta["val"] for x in (*fx_node.args[-2], *fx_node.args[-1])]
        mutated = check_input_alias_and_mutation(body_fn.graph.module, fake_inputs)[3]
        num_carried = len(loop.carried_inputs)
        for idx in sorted(set(mutated)):
            # 2.14 already registers a mutated carry.
            if idx >= num_carried:
                inp = loop.additional_inputs[idx - num_carried]
                loop.mutation_outputs.append(ir.MutationOutput(inp.layout, inp, loop))
        return outputs

    create._spyre_additional_mutation_patched = True  # type: ignore[attr-defined]
    ir.WhileLoop.create = classmethod(create)
    return True


# ── Safetensors hook + monkey-patch ──────────────────────────────────────────
#
# Hook signature:
#
#   hook(cpu_tensor: torch.Tensor, name: str, device) -> torch.Tensor
#
# Where:
#   cpu_tensor — tensor freshly loaded from disk, on CPU (may be a
#                memoryview-backed zero-copy view from mmap).
#   name       — tensor key in the safetensors file, e.g.
#                "model.layers.0.self_attn.q_proj.weight". Used to select the
#                optimal Spyre DMA layout.
#   device     — original device argument (str or torch.device). Passed
#                through for potential device-index handling ("spyre:1").
#
# Tensor-type heuristics from key names
# ──────────────────────────────────────
# In a flat safetensors dict we have no nn.Module to call isinstance() on, so
# we recover the tensor kind from its key name — a convention stable across
# virtually all HuggingFace and standard PyTorch checkpoints:
#
#   Embedding table  – 2D ``.weight`` tensor with an embedding module name as
#                      a dot-delimited key segment.
#                      Shape: [vocab_size, hidden_dim] or [max_pos, hidden_dim].
#                      → _dma_to_spyre_indirect_access (gather-optimal layout).
#                        Falls back to default if hidden_dim % eps != 0.
#
#   Linear weight    – 2D tensor whose key ends with ".weight" and is NOT
#                      classified as an embedding. Covers q/k/v/o projections,
#                      MLP up/gate/down, free lm_head, etc.
#                      → _dma_to_spyre_dim_order_swapped (dim_order=[1,0],
#                        matmul-optimal).
#
#   lm_head          – load_file / safe_open have no model context, so an
#                      lm_head is treated as a Linear weight. This is always
#                      correct, but may be sub-optimal when the model later ties
#                      it to an embedding table.
#
#   Everything else  – bias, layer-norm params, 1-D buffers, etc.
#                      → _dma_to_spyre_default (stickify last dim).
#
#   FP8 tensors      – 1-byte float codes (float8_e4m3fn) from a pre-quantized
#                      checkpoint. Never cast to target_dtype: DCI has no
#                      fp8 → fp16 conversion, and the codes mean nothing
#                      without their scale. They take the default layout,
#                      except a Linear weight read with
#                      fp8_weight_layout="kernel"
#                      → _dma_to_spyre_fp8_kernel (QFP8WT, returned as [K, N]).
# ─────────────────────────────────────────────────────────────────────────────

_EMBEDDING_MODULE_NAMES: tuple = (
    "embed",
    "embedding",
    "embeddings",
    "embed_tokens",
    "wte",  # GPT-2 word-token embeddings
    "wpe",  # GPT-2 word-position embeddings
    "tok_embed",
    "word_embed",
    "token_embed",
    "pos_embed",
    "patch_embed",
)


def _classify_safetensors_key(name: str, ndim: int) -> str:
    """Return ``'embedding'``, ``'linear'``, or ``'other'``.

    Pure name-convention + ndim heuristic; no model object required.
    """
    if ndim != 2:
        return "other"
    parts = name.lower().split(".")
    if parts[-1] != "weight":
        return "other"
    if any(part in _EMBEDDING_MODULE_NAMES for part in parts[:-1]):
        return "embedding"
    if len(parts) > 1:
        return "linear"
    return "other"


def _is_fp8_dtype(dtype: "torch.dtype") -> bool:
    """True for the 1-byte float dtypes (``float8_e4m3fn``, ``float8_e5m2``, ...)."""
    return dtype.is_floating_point and dtype.itemsize == 1


def _check_fp8_weight_layout(fp8_weight_layout: str) -> None:
    if fp8_weight_layout not in _FP8_WEIGHT_LAYOUTS:
        raise ValueError(
            f"fp8_weight_layout must be one of {_FP8_WEIGHT_LAYOUTS}, "
            f"got {fp8_weight_layout!r}"
        )


def _spyre_tensor_from_safetensors(
    cpu_tensor: "torch.Tensor",
    name: str,
    device,  # str | torch.device — honoured by forward-compat; index unused for now
    target_dtype=_UNSET,
    fp8_weight_layout: str = "default",
) -> "torch.Tensor":
    """Spyre device-transfer hook for safetensors.

    Receives a CPU tensor loaded from a safetensors file and returns a tensor
    on the Spyre device with the optimal layout for the tensor's role.

    Layout selection (mirrors ``_transfer_module`` in model_utils.py):
      - 2D embedding-named tensor  → indirect-access layout (gather-optimal).
        Falls back to default if ``hidden_dim % elems_per_stick != 0``.
      - 2D Linear weight           → ``dim_order=[1, 0]`` (matmul-optimal).
      - Everything else            → default Spyre layout (stickify last dim).
      - FP8 tensor (any role)      → default Spyre layout, FP8 kept; see below.

    ``target_dtype`` selects the on-device float dtype for floating-point
    tensors, threaded through to the ``_dma_to_spyre_*`` helpers in
    model_utils.py (same ``target_dtype`` parameter they already expose).
    Left unspecified, it resolves to ``torch.float16`` — the Spyre DMA
    hardware requirement. Pass ``target_dtype=None`` explicitly to disable
    coercion and keep the checkpoint's own dtype (e.g. for CPU-stub tests
    with no hardware DMA constraint). Non-floating-point tensors (e.g. int
    buffers) are never coerced, regardless of ``target_dtype``.

    FP8 tensors (``float8_e4m3fn`` and the other 1-byte floats) are never
    coerced either: they are the quantized codes of a pre-quantized
    checkpoint, which only mean something next to their scale, and DCI has
    no fp8 → fp16 conversion (it fails with "Unsupported DCI data format
    conversion"). Scales are ordinary float tensors and follow
    ``target_dtype``. An FP8 tensor takes the default layout, because the
    embedding and ``dim_order=[1, 0]`` layouts serve fp16 gathers and matmuls,
    which an FP8 weight does not feed.

    ``fp8_weight_layout="kernel"`` instead sends a 2D ``float8_e4m3fn``
    Linear weight, stored ``[N, K]`` (out, in), through
    ``_dma_to_spyre_fp8_kernel``: the result is ``[K, N]`` in the QFP8WT
    KERNEL layout that ``_scaled_mm`` reads, as
    ``load_model_to_spyre(use_fp8_weights=True)`` produces. Its shape is the
    transpose of the checkpoint's, so only a caller that expects ``[K, N]``
    should ask for it. ``K`` must be divisible by 2 and ``N`` by 64.
    """
    from torch_spyre.model_utils import (
        _dma_to_spyre_default,
        _dma_to_spyre_dim_order_swapped,
        _dma_to_spyre_fp8_kernel,
        _dma_to_spyre_indirect_access,
    )
    from torch_spyre._inductor.logging_utils import get_inductor_logger

    import torch

    logger = get_inductor_logger("model_utils")
    _check_fp8_weight_layout(fp8_weight_layout)

    if target_dtype is _UNSET:
        target_dtype = torch.float16

    is_fp8 = _is_fp8_dtype(cpu_tensor.dtype)
    # Only floating-point tensors are eligible for coercion — an int buffer
    # (e.g. position ids) must never be cast to a float dtype, nor FP8 codes.
    dma_target_dtype = (
        target_dtype if cpu_tensor.dtype.is_floating_point and not is_fp8 else None
    )

    # The mmap fast-path in safetensors gives us a memoryview-backed
    # frombuffer view. Make it contiguous before any Spyre DMA call.
    if not cpu_tensor.is_contiguous():
        cpu_tensor = cpu_tensor.contiguous()

    kind = _classify_safetensors_key(name, cpu_tensor.ndim)

    if is_fp8:
        if (
            fp8_weight_layout == "kernel"
            and kind == "linear"
            and cpu_tensor.dtype == torch.float8_e4m3fn
        ):
            n, k = cpu_tensor.shape
            if k % 2 != 0 or n % 64 != 0:
                raise ValueError(
                    f"safetensors: {name} shape [N, K]=[{n}, {k}] cannot take "
                    "the FP8 KERNEL (QFP8WT) layout: K must be divisible by 2 "
                    "and N by 64. Read it with fp8_weight_layout='default'."
                )
            logger.debug(
                "safetensors: %s shape=%s -> Spyre FP8 KERNEL layout (QFP8WT) "
                "[transposed to K,N]",
                name,
                list(cpu_tensor.shape),
            )
            # The QFP8WT DMA reads the host view's own strides, so the
            # transposed view needs no CPU copy.
            return _dma_to_spyre_fp8_kernel(cpu_tensor.t())
        logger.debug(
            "safetensors: %s shape=%s dtype=%s -> Spyre default layout (FP8 kept)",
            name,
            list(cpu_tensor.shape),
            cpu_tensor.dtype,
        )
        return _dma_to_spyre_default(cpu_tensor, target_dtype=None)

    if kind == "embedding":
        result = _dma_to_spyre_indirect_access(
            cpu_tensor, target_dtype=dma_target_dtype
        )
        if result is not None:
            logger.debug(
                "safetensors: %s shape=%s -> Spyre indirect-access (gather) layout",
                name,
                list(cpu_tensor.shape),
            )
            return result
        # _dma_to_spyre_indirect_access warned already; fall through to default.
        logger.debug(
            "safetensors: %s shape=%s -> Spyre default layout (embedding fallback)",
            name,
            list(cpu_tensor.shape),
        )
        return _dma_to_spyre_default(cpu_tensor, target_dtype=dma_target_dtype)

    if kind == "linear":
        logger.debug(
            "safetensors: %s shape=%s -> Spyre dim_order=[1, 0]",
            name,
            list(cpu_tensor.shape),
        )
        return _dma_to_spyre_dim_order_swapped(
            cpu_tensor, target_dtype=dma_target_dtype
        )

    # "other": bias, norms, 1-D buffers, etc.
    logger.debug(
        "safetensors: %s shape=%s -> Spyre default layout",
        name,
        list(cpu_tensor.shape),
    )
    return _dma_to_spyre_default(cpu_tensor, target_dtype=dma_target_dtype)


class _SpyreSafeOpen:
    """Context-manager wrapper around ``safetensors.safe_open`` for Spyre.

    Opened with ``device="cpu"`` internally; each ``get_tensor`` / ``get_tensors``
    / slice call transfers the result to Spyre via ``_spyre_tensor_from_safetensors``.

    All non-tensor methods (``keys``, ``metadata``, ``get_slice``,
    ``offset_keys``) are forwarded verbatim so callers that iterate keys or
    read metadata work without changes.

    ``get_slice`` returns a ``_SpyreSafeSlice`` wrapper that applies the hook
    on ``__getitem__``, matching the slice-dispatch behaviour of the Rust core.

    ``target_dtype`` (default: unset, which resolves to ``torch.float16`` —
    the Spyre DMA hardware requirement) is stored and threaded through to
    every tensor access. Pass ``target_dtype=None`` to disable coercion.

    The stored ``_target_dtype`` attribute may be ``_UNSET`` (the sentinel
    meaning "resolve to fp16 at DMA time") rather than an actual
    ``torch.dtype``.  Inspect ``_target_dtype is _UNSET`` rather than
    comparing it to a dtype in any code that reads this attribute.

    ``fp8_weight_layout`` (``"default"`` or ``"kernel"``) is threaded through
    the same way; ``"kernel"`` returns each 2D ``float8_e4m3fn`` Linear weight
    as ``[K, N]`` in the QFP8WT layout (see ``_spyre_tensor_from_safetensors``).
    """

    def __init__(
        self,
        filename,
        framework: str,
        backend: str = "mmap",
        target_dtype=_UNSET,
        fp8_weight_layout: str = "default",
    ):
        import safetensors as _st_mod

        # Checked before the file opens, so a bad value fails here, not per key.
        _check_fp8_weight_layout(fp8_weight_layout)
        # Open on CPU so the Rust core handles mmap / pread normally.
        self._handle = _st_mod._orig_safe_open(
            filename, framework=framework, device="cpu", backend=backend
        )
        self._target_dtype = target_dtype
        self._fp8_weight_layout = fp8_weight_layout

    def __enter__(self) -> "_SpyreSafeOpen":
        self._handle.__enter__()
        return self

    def __exit__(self, *args):
        return self._handle.__exit__(*args)

    # ── forwarded metadata ───────────────────────────────────────────────────

    def keys(self) -> List[str]:
        return self._handle.keys()

    def offset_keys(self) -> List[str]:
        """Return keys in file-offset order for sequential-read locality."""
        return self._handle.offset_keys()

    def metadata(self) -> Optional[Dict[str, str]]:
        return self._handle.metadata()

    # ── Spyre-aware tensor accessors ─────────────────────────────────────────

    def get_tensor(self, key: str) -> "torch.Tensor":
        """Load ``key`` on CPU then DMA to Spyre with the optimal layout."""
        cpu_tensor = self._handle.get_tensor(key)
        return _spyre_tensor_from_safetensors(
            cpu_tensor,
            key,
            DEVICE_NAME,
            target_dtype=self._target_dtype,
            fp8_weight_layout=self._fp8_weight_layout,
        )

    def get_tensors(self) -> Dict[str, "torch.Tensor"]:
        """Load all tensors and DMA each to Spyre with the optimal layout."""
        result: Dict[str, "torch.Tensor"] = {}
        for key in self._handle.offset_keys():
            result[key] = self.get_tensor(key)
        return result

    def get_slice(self, key: str) -> "_SpyreSafeSlice":
        """Return a ``_SpyreSafeSlice`` that applies the Spyre hook on indexing."""
        return _SpyreSafeSlice(
            self._handle.get_slice(key),
            key,
            target_dtype=self._target_dtype,
            fp8_weight_layout=self._fp8_weight_layout,
        )

    def __getattr__(self, name):
        """Forward methods added by future safetensors releases."""
        return getattr(self._handle, name)


class _SpyreSafeSlice:
    """Slice wrapper: applies ``_spyre_tensor_from_safetensors`` on ``__getitem__``.

    Gathers bytes on CPU first, then invokes the hook. This avoids the
    double-dispatch problem that would arise if we applied the hook inside
    the Rust slice path (Spyre → Spyre copy).
    """

    def __init__(
        self,
        cpu_slice,
        name: str,
        target_dtype=_UNSET,
        fp8_weight_layout: str = "default",
    ):
        self._cpu_slice = cpu_slice
        self._name = name
        self._target_dtype = target_dtype
        self._fp8_weight_layout = fp8_weight_layout

    def __getitem__(self, slices) -> "torch.Tensor":
        # The underlying CPU slice gives us a contiguous CPU tensor.
        cpu_tensor = self._cpu_slice[slices]
        return _spyre_tensor_from_safetensors(
            cpu_tensor,
            self._name,
            DEVICE_NAME,
            target_dtype=self._target_dtype,
            fp8_weight_layout=self._fp8_weight_layout,
        )


def _patch_safetensors_for_spyre() -> None:
    """Monkey-patch safetensors for Spyre-aware loading.

    Patches three public entry points so that ``device="spyre"`` transparently
    applies optimal Spyre DMA layout per tensor via
    ``_spyre_tensor_from_safetensors``:

    1. ``safetensors.safe_open(path, framework="pt", device="spyre")``
       Returns ``_SpyreSafeOpen`` (opens on CPU internally, dispatches each
       ``get_tensor`` / ``get_tensors`` / slice through the hook).

    2. ``safetensors.torch.load_file(filename, device="spyre")``
       Delegates to the patched ``safe_open`` so ``f.get_tensors()`` goes
       through the hook path.

    3. ``safetensors.torch.load_model(model, filename, device="spyre")``
       Loads the state dict directly to Spyre via the patched load_file, then
       assigns each tensor into the model with direct _parameters / _buffers
       replacement, avoiding the copy_() no-op that breaks meta-device models.

    All patches are idempotent (``_spyre_patched`` sentinel). Non-Spyre
    device paths fall through to the originals.

    """
    try:
        import safetensors as _st_mod
        import safetensors.torch as _st_torch
    except ImportError:
        return  # safetensors not installed

    # The ``backend`` kwarg (mmap vs. pread) on safe_open / load_file /
    # load_model was only added in safetensors 0.8.0. All three wrappers
    # below unconditionally forward ``backend=`` to the *original* function
    # on the non-Spyre pass-through path (e.g. device="cpu"), and Python does
    # not silently drop an unexpected keyword argument — on an older
    # safetensors this would raise TypeError for every caller, Spyre or not.
    # That would be a global regression just from importing torch_spyre with
    # safetensors < 0.8.0 installed, so refuse to install any of these
    # patches in that case rather than risk breaking unrelated CPU/GPU loads.
    def _parse_version(v: str) -> tuple:
        parts = []
        for p in str(v).split(".")[:3]:
            digits = ""
            for ch in p:
                if ch.isdigit():
                    digits += ch
                else:
                    break
            parts.append(int(digits) if digits else 0)
        while len(parts) < 3:
            parts.append(0)
        return tuple(parts)

    _installed_version = _parse_version(getattr(_st_mod, "__version__", "0"))
    if _installed_version < (0, 8, 0):
        import warnings

        warnings.warn(
            "torch_spyre's safetensors Spyre-aware loading requires "
            f"safetensors>=0.8.0 (found {getattr(_st_mod, '__version__', 'unknown')}); "
            "skipping the monkey-patch. device='spyre' loading via "
            "safe_open/load_file/load_model will not be available until "
            "safetensors is upgraded; non-Spyre loading is unaffected."
        )
        return

    # ── 1. Wrap safetensors.safe_open ────────────────────────────────────────
    # Stash the original Rust class under _orig_safe_open so _SpyreSafeOpen
    # can always reach it regardless of further patching.
    if not hasattr(_st_mod, "_orig_safe_open"):
        _st_mod._orig_safe_open = _st_mod.safe_open

    if not getattr(_st_mod.safe_open, "_spyre_patched", False):
        _orig = _st_mod._orig_safe_open

        class _SpyreSafeOpenDispatch:
            """Route ``device="spyre"`` to ``_SpyreSafeOpen``; pass everything else through."""

            _spyre_patched = True

            def __new__(
                cls,
                filename,
                framework: str,
                device=None,
                backend: str = "mmap",
                target_dtype=_UNSET,
                fp8_weight_layout: str = "default",
            ):
                if (
                    device is not None
                    and str(device).split(":")[0] == DEVICE_NAME
                    and framework == "pt"
                ):
                    return _SpyreSafeOpen(
                        filename,
                        framework=framework,
                        backend=backend,
                        target_dtype=target_dtype,
                        fp8_weight_layout=fp8_weight_layout,
                    )
                # Non-Spyre device: the original safe_open has no target_dtype
                # or fp8_weight_layout concept, so neither is forwarded.
                return _orig(
                    filename, framework=framework, device=device, backend=backend
                )

        _st_mod.safe_open = _SpyreSafeOpenDispatch
        # Also update the name imported by safetensors.torch so that
        # ``from safetensors.torch import safe_open`` resolves correctly.
        if hasattr(_st_torch, "safe_open"):
            _st_torch.safe_open = _SpyreSafeOpenDispatch

    # ── 2. Patch safetensors.torch.load_file ─────────────────────────────────
    if not getattr(_st_torch.load_file, "_spyre_patched", False):
        _unpatched_load_file = _st_torch.load_file

        def _spyre_load_file(
            filename,
            device: Union[str, int] = "cpu",
            *,
            backend: str = "mmap",
            target_dtype=_UNSET,
            fp8_weight_layout: str = "default",
        ) -> Dict[str, "torch.Tensor"]:
            if str(device).split(":")[0] != DEVICE_NAME:
                return _unpatched_load_file(filename, device=device, backend=backend)
            # Route through the patched safe_open so get_tensors() applies
            # the Spyre hook per tensor.
            with _st_mod.safe_open(
                filename,
                framework="pt",
                device=DEVICE_NAME,
                backend=backend,
                target_dtype=target_dtype,
                fp8_weight_layout=fp8_weight_layout,
            ) as f:
                return f.get_tensors()

        _spyre_load_file._spyre_patched = True  # type: ignore[attr-defined]
        _spyre_load_file._orig = _unpatched_load_file  # type: ignore[attr-defined]
        _st_torch.load_file = _spyre_load_file

    # ── 3. Patch safetensors.torch.load_model ────────────────────────────────
    # The key issue with meta-device models:
    #   model.load_state_dict(cpu_tensors) calls copy_() into each meta parameter,
    #   which is a no-op — the parameter stays on meta. A subsequent
    #   load_model_to_spyre() then tries to DMA from meta → Spyre and crashes.
    #
    # Correct flow:
    #   1. load_file(device="spyre") — each tensor is ALREADY on Spyre with
    #      the optimal layout via _spyre_tensor_from_safetensors.
    #   2. _assign_tensors_to_model() — directly replaces model._parameters[name]
    #      with the Spyre tensor; no copy_() involved, works on meta models.
    #   3. No load_model_to_spyre() needed — tensors are already on Spyre.
    if not getattr(_st_torch.load_model, "_spyre_patched", False):
        _orig_load_model = _st_torch.load_model

        def _spyre_load_model(
            model: "torch.nn.Module",
            filename,
            strict: bool = True,
            device: Union[str, int] = "cpu",
            *,
            assign: Optional[bool] = None,
            backend: str = "mmap",
            target_dtype=_UNSET,
        ):
            if str(device).split(":")[0] != DEVICE_NAME:
                return _orig_load_model(
                    model, filename, strict=strict, device=device, backend=backend
                )

            if target_dtype is not None and target_dtype is not _UNSET:
                from torch_spyre.model_utils import _validate_target_dtype

                _validate_target_dtype(target_dtype)

            # Load state dict directly to Spyre — each tensor gets the optimal
            # layout for its role (embedding/linear/other) via the hook.
            # Use _st_torch.load_file (our patched version) rather than the
            # local _spyre_load_file name, which may not be bound if block 2
            # was skipped due to idempotency.
            state_dict = _st_torch.load_file(
                filename, device=DEVICE_NAME, backend=backend, target_dtype=target_dtype
            )

            import torch.nn as nn
            from torch_spyre._inductor.logging_utils import get_inductor_logger

            logger = get_inductor_logger("model_utils")
            # Coercion is only "off" when the caller explicitly passed
            # target_dtype=None. If unspecified (_UNSET), the hook above
            # already resolved it to torch.float16 per-tensor — a dtype
            # mismatch against the model's own dtype is then expected and
            # intentional (the Spyre DMA hardware requirement), not an error.
            coercion_disabled = target_dtype is None

            # Group aliases before assignment. named_parameters() normally
            # deduplicates tied parameters; replacing only the first name would
            # silently sever the tie and leave the other alias unloaded.
            parameter_groups: Dict[int, List[tuple]] = {}
            for name, param in model.named_parameters(remove_duplicate=False):
                parameter_groups.setdefault(id(param), []).append((name, param))

            missing_keys: List[str] = []
            consumed_keys = set()
            for aliases in parameter_groups.values():
                checkpoint_names = [name for name, _ in aliases if name in state_dict]
                if not checkpoint_names:
                    missing_keys.append(aliases[0][0])
                    continue

                checkpoint_name = checkpoint_names[0]
                spyre_tensor = state_dict[checkpoint_name]
                param = aliases[0][1]
                if spyre_tensor.shape != param.shape:
                    raise RuntimeError(
                        f"size mismatch for {checkpoint_name}: copying a param with shape "
                        f"{spyre_tensor.shape} from checkpoint, the shape in "
                        f"current model is {param.shape}."
                    )
                if spyre_tensor.dtype != param.dtype:
                    if coercion_disabled:
                        raise RuntimeError(
                            f"dtype mismatch for {checkpoint_name}: checkpoint has "
                            f"{spyre_tensor.dtype}, model expects {param.dtype}."
                        )
                    # target_dtype coerced this tensor on the way in (e.g. the
                    # Spyre fp16 DMA requirement) — the model's post-load
                    # dtype for this param is now spyre_tensor.dtype by
                    # construction, since this is a Parameter replacement,
                    # not a copy_(). Not an error, but worth a trace.
                    logger.info(
                        "%s: model dtype %s coerced to %s on Spyre load "
                        "(target_dtype=%s)",
                        checkpoint_name,
                        param.dtype,
                        spyre_tensor.dtype,
                        target_dtype,
                    )

                replacement = nn.Parameter(
                    spyre_tensor, requires_grad=param.requires_grad
                )
                for name, _ in aliases:
                    parts = name.rsplit(".", 1)
                    parent = model.get_submodule(parts[0]) if len(parts) == 2 else model
                    parent._parameters[parts[-1]] = replacement
                consumed_keys.update(checkpoint_names)

            for name, buf in model.named_buffers(remove_duplicate=False):
                parts = name.rsplit(".", 1)
                parent = model.get_submodule(parts[0]) if len(parts) == 2 else model
                attr = parts[-1]
                # Non-persistent buffers (register_buffer(..., persistent=False)
                # -- e.g. HF rotary-embedding inv_freq, cached causal masks,
                # position ids) are intentionally excluded from
                # nn.Module.state_dict() and therefore never appear in a
                # checkpoint. Treating them as "missing" here would make
                # strict=True raise on ordinary HF models. Mirror
                # state_dict()'s own filtering instead of reporting them.
                if attr in getattr(parent, "_non_persistent_buffers_set", ()):
                    continue
                if name not in state_dict:
                    missing_keys.append(name)
                    continue
                spyre_tensor = state_dict[name]
                if spyre_tensor.shape != buf.shape:
                    raise RuntimeError(
                        f"size mismatch for {name}: copying a buffer with shape "
                        f"{spyre_tensor.shape} from checkpoint, the shape in "
                        f"current model is {buf.shape}."
                    )
                if spyre_tensor.dtype != buf.dtype:
                    if coercion_disabled:
                        raise RuntimeError(
                            f"dtype mismatch for {name}: checkpoint has "
                            f"{spyre_tensor.dtype}, model expects {buf.dtype}."
                        )
                    logger.info(
                        "%s: model dtype %s coerced to %s on Spyre load "
                        "(target_dtype=%s)",
                        name,
                        buf.dtype,
                        spyre_tensor.dtype,
                        target_dtype,
                    )
                parent._buffers[attr] = spyre_tensor
                consumed_keys.add(name)

            unexpected_keys = [name for name in state_dict if name not in consumed_keys]

            if strict and (missing_keys or unexpected_keys):
                missing_str = ", ".join(f'"{k}"' for k in missing_keys)
                unexpected_str = ", ".join(f'"{k}"' for k in unexpected_keys)
                error = (
                    f"Error(s) in loading state_dict for {model.__class__.__name__}:"
                )
                if missing_keys:
                    error += f"\n    Missing key(s) in state_dict: {missing_str}"
                if unexpected_keys:
                    error += f"\n    Unexpected key(s) in state_dict: {unexpected_str}"
                raise RuntimeError(error)

            return missing_keys, unexpected_keys

        _spyre_load_model._spyre_patched = True  # type: ignore[attr-defined]
        _st_torch.load_model = _spyre_load_model


def _reserved_dims_key(tensor):
    """An ordered, hashable form of a tensor's ``dynamic=`` reservation, or None.

    A declared dim's (min, max, granularity) is baked into whatever is compiled
    from the tensor (the stamp on its outputs, the kernels built from it), but
    the layout the cache and the guards already compare reflects only ``max``
    and the fake input carries only a symbol. Anything that decides whether a
    compiled result can be reused for this tensor has to compare this too.
    """
    from torch_spyre._C import get_reserved_dims

    reserved = get_reserved_dims(tensor)
    if not reserved:
        return None
    return tuple(
        (dim, spec["min"], spec["max"], spec["granularity"])
        for dim, spec in sorted(reserved.items())
    )


def _patch_fx_graph_hash():
    """
    Extends FxGraphHashDetails to include SpyreTensorLayout and each input's
    ``dynamic=`` reservation in the cache key.
    """
    import torch
    from torch._inductor.codecache import FxGraphHashDetails
    from torch._inductor.virtualized import V

    if getattr(FxGraphHashDetails, "_spyre_hash_patched", False):
        return

    original_init = FxGraphHashDetails.__init__

    def _spyre_init(self, gm, example_inputs, fx_kwargs, inputs_to_check):
        # run original first — populates all standard hash fields
        original_init(self, gm, example_inputs, fx_kwargs, inputs_to_check)

        # V.get_real_inputs() returns real Spyre tensors with SpyreTensorLayout
        # before they become FakeTensors (which have no layout by design)

        try:
            real_inputs = V.get_real_inputs()
        except RuntimeError:
            return

        # extract layout and offset from real tensors, fallback to example_inputs
        spyre_layouts = []
        spyre_offsets = []
        spyre_shardings = []
        spyre_reserved_dims = []
        # Use real_inputs only if it's a valid list/tuple, otherwise use example_inputs
        inputs_to_use = (
            real_inputs if isinstance(real_inputs, (list, tuple)) else example_inputs
        )

        for inp in inputs_to_use:
            if isinstance(inp, torch.Tensor):
                layout = inp.device_tensor_layout()
                offset = inp.storage_offset() if layout is not None else None
                spyre_layouts.append(layout)
                spyre_offsets.append(offset)
                spyre_shardings.append(_sharding_key(inp))
                spyre_reserved_dims.append(_reserved_dims_key(inp))
            else:
                spyre_layouts.append(None)
                spyre_offsets.append(None)
                spyre_shardings.append(None)
                spyre_reserved_dims.append(None)

        # Both fields are pickled into cache key to prevent reuse across offsets (#3770)
        self.spyre_layouts = spyre_layouts
        self.spyre_offsets = spyre_offsets
        # Sharded inputs compile to non-unified kernels (sharded_hbm.py).
        self.spyre_shardings = spyre_shardings
        # Two declarations that differ only in min or granularity have the same
        # layout, so without this they share one entry.
        self.spyre_reserved_dims = spyre_reserved_dims

    FxGraphHashDetails.__init__ = _spyre_init
    FxGraphHashDetails._spyre_hash_patched = True
