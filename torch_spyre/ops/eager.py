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

import torch
from torch.utils import _pytree as pytree
from torch_spyre._C import (
    fill_tensor,
    copy_tensor,
    get_elem_in_stick,
    SpyreTensorLayout,
)
import torch_spyre.ops.fallbacks  # noqa: F401
from .fallbacks import _get_op_overloads, warn_fallback
from .warning_types import HostStagedCopyWarning, RetileWarning
import warnings
import collections
import contextlib
import functools
import inspect
import operator
import threading


aten = torch.ops.aten


# Ops whose compiled kernel is running on this thread; see ``_guard_reentry``.
_in_flight = threading.local()


def _op_frame(op):
    """Wrap ``op`` in a plain function that owns its dynamo cache line.

    ``torch.compile`` on an ``OpOverload`` routes it through
    ``torch._dynamo.external_utils.wrap_inline``, whose ``inner`` is one
    module-level code object -- and dynamo caches per code object, so every
    compiled op would otherwise share a single cache and recompile budget.
    ``code.replace`` mints a distinct code object per op; the unchanged fields
    are deliberate (upstream does the same for
    ``config.debug_force_nested_calls``). CPython never interns code objects
    by content the way it does small ints/strings, so this doesn't rely on an
    accident of the current implementation -- and if that ever changed,
    upstream's own ``debug_force_nested_calls`` use of the identical trick
    would break the same way, not just this one.
    """

    def call_op(*args, **kwargs):
        return op(*args, **kwargs)

    call_op.__code__ = call_op.__code__.replace(
        co_varnames=call_op.__code__.co_varnames
    )
    # Distinct __qualname__ per op so dynamo's recompile-limit log messages
    # ("function: '<name>' ...") name the op that hit its budget, instead of
    # every op showing up as the same generic 'call_op'. str(), not .name():
    # a single-overload custom op (e.g. spyre.quantize_weight_fp8_with_scale)
    # resolves to an OpOverloadPacket, not an OpOverload, and
    # OpOverloadPacket has no .name() -- attribute access falls through to
    # __getattr__, which tries to resolve "name" as an overload and raises
    # AttributeError. __str__ is defined on both and needs no such dispatch.
    call_op.__qualname__ = f"_op_frame.<locals>.{op}"
    return call_op


@contextlib.contextmanager
def _guard_reentry(op):
    """Raise if ``op``'s compiled kernel re-dispatches to itself.

    Only reachable when dynamo runs the frame eagerly instead of tracing it, so
    the call loops back through this kernel. Unguarded it surfaces as an opaque
    ``RecursionError`` in whatever ran out of stack first.
    """
    active = getattr(_in_flight, "ops", None)
    if active is None:
        active = set()
        _in_flight.ops = active
    if op in active:
        raise RuntimeError(
            f"the compiled Spyre kernel for {op} re-entered itself: dynamo "
            "ran the op eagerly instead of tracing it, so it dispatched back "
            "into this kernel. Check the log for 'torch._dynamo hit "
            "config.accumulated_recompile_limit' and whether dynamo is "
            "disabled (TORCHDYNAMO_DISABLE)."
        )
    active.add(op)
    try:
        yield
    finally:
        active.discard(op)


# Attributes dynamo reads off a tensor to decide that a dim must be symbolic
# (``mark_dynamic``, ``maybe_mark_dynamic``, ``mark_unbacked``, and
# ``_dynamo_dynamic_range`` which carries the bounds for ``mark_dynamic``).
# Dynamo itself sets ``_dynamo_propagated_dynamic_indices`` on the outputs of
# a compiled graph with a dynamic dim, such as a for_each_tile output (#6729).
# These are private torch names: ``test_mark_attributes_are_all_known`` and
# ``test_compiled_output_marks_are_all_known`` fail if a torch upgrade adds or
# renames one. ``detach()`` drops every Python attribute of a tensor, not only
# these, so the twin is unmarked whatever the list holds; the list only decides
# which tensors get a twin.
_DYNAMO_DYNAMIC_MARKS = (
    "_dynamo_dynamic_indices",
    "_dynamo_dynamic_range",
    "_dynamo_weak_dynamic_indices",
    "_dynamo_unbacked_indices",
    "_dynamo_strict_unbacked_indices",
    "_dynamo_propagated_dynamic_indices",
)


def _has_dynamo_marks(t):
    # The marks are plain instance attributes, so one ``__dict__`` read replaces
    # five ``getattr`` calls; most tensors have an empty one.
    attrs = t.__dict__
    return bool(attrs) and any(attrs.get(name) for name in _DYNAMO_DYNAMIC_MARKS)


def _any_marked(values):
    """Whether any tensor in ``values`` carries a mark, looking inside lists,
    tuples and dicts, which is every container an op's arguments use. This runs
    on every eager op, so it avoids a pytree flatten; ``_strip_dynamo_marks``
    uses pytree and so sees a superset of what this finds.
    """
    for v in values:
        if isinstance(v, torch.Tensor):
            if _has_dynamo_marks(v):
                return True
        elif isinstance(v, (list, tuple)):
            if _any_marked(v):
                return True
        elif isinstance(v, dict):
            if _any_marked(v.values()):
                return True
    return False


def _strip_dynamo_marks(args, kwargs):
    """Replace every tensor carrying a dynamo dynamic-dim mark by a ``detach()``.

    The marks are plain Python attributes on one tensor object, and ``detach()``
    returns a new object that shares storage and layout but not those
    attributes. Returns ``(args, kwargs, pairs)`` where ``pairs`` is a list of
    ``(twin, original)``. ``_static_shape_call`` turns it into the
    ``id(twin) -> original`` map ``_remap_result`` expects, so an op that
    returns one of its arguments hands back the caller's own tensor. ``pairs``
    keeps the twins alive until the result has been remapped, so their ids
    cannot be reused in the meantime.
    """
    pairs = []

    def strip(a):
        if isinstance(a, torch.Tensor) and _has_dynamo_marks(a):
            twin = a.detach()
            pairs.append((twin, a))
            return twin
        return a

    return pytree.tree_map(strip, args), pytree.tree_map(strip, kwargs), pairs


def _metadata(t):
    return (tuple(t.shape), tuple(t.stride()), t.storage_offset())


def _static_shape_call(compiled, *, autograd_handled=True):
    """Wrap a ``dynamic=False`` compiled kernel so it never sees dynamic marks.

    A tensor declared with ``.to("spyre", dynamic=...)`` carries ``mark_dynamic``,
    a promise that its dim stays symbolic. ``dynamic=False`` kernels must
    specialise on the concrete size (a symbolic one is not yet correct, see
    #3826), and specialising a marked dim makes dynamo raise
    ``ConstraintViolationError`` (#6030). The promise is about the caller's
    ``torch.compile`` code, not about this internal kernel, so the kernel gets
    unmarked twins and the caller's tensors, marks intact, are returned.

    Stripping the marks, rather than telling dynamo to ignore a violated one
    (``allow_ignore_mark_dynamic``), is deliberate: that knob only silences the
    error, and a kernel that does not itself specialise the marked dim (``add``,
    ``gelu``) would still see a symbolic dim the Spyre lowering rejects.

    The twin shares storage, so a write to the data reaches the caller's tensor.
    A change to its metadata (size, strides, offset, e.g. an ``out=`` that the
    kernel resizes) would not, so that case raises instead of silently leaving
    the caller's tensor stale. The kernel has already written its data by then,
    as with any op that fails part-way.

    ``detach()`` also cuts autograd history. ``autograd_handled`` says whether
    an autograd kernel above this one has already recorded the op, which is the
    case for the ``compile_once`` kernels. ``_OPWrapper`` ops have no autograd
    kernel above them (they fall through, and ``torch.compile`` derives the
    gradient from the inputs), so a twin would silently return a result with no
    ``grad_fn``. With ``autograd_handled=False`` a marked tensor that requires
    grad raises instead.
    """

    @functools.wraps(compiled)
    def call(*args, **kwargs):
        # Common case, nothing marked: a cheap scan, no rebuild of the args.
        if not (_any_marked(args) or _any_marked(kwargs.values())):
            return compiled(*args, **kwargs)
        args, kwargs, pairs = _strip_dynamo_marks(args, kwargs)
        if (
            not autograd_handled
            and torch.is_grad_enabled()
            and any(original.requires_grad for _, original in pairs)
        ):
            raise RuntimeError(
                "A tensor marked dynamic (mark_dynamic, e.g. through "
                ".to('spyre', dynamic=...)) requires grad, and this eager op "
                "cannot track gradients through it. Run it under "
                "torch.no_grad() or on a tensor that is not marked."
            )
        result = compiled(*args, **kwargs)
        for twin, original in pairs:
            before, after = _metadata(original), _metadata(twin)
            if before != after:
                raise RuntimeError(
                    "A Spyre eager kernel changed the size, strides or offset of a "
                    "tensor marked dynamic (mark_dynamic, e.g. through "
                    ".to('spyre', dynamic=...)): "
                    f"(size, strides, offset) {before} -> {after}. The change "
                    "cannot be applied to the caller's tensor (the kernel's data "
                    "writes already have been); resize it with resize_() first."
                )
        return _remap_result(result, {id(t): o for t, o in pairs})

    return call


def _static_compile(fn, *, autograd_handled=True, **compile_kwargs):
    """``torch.compile(fn, dynamic=False)`` for an eager kernel, wrapped so it
    never sees dynamic marks (``_static_shape_call``). Use this for every
    static-shape compile on the eager path, so a new one cannot forget the strip.
    """
    return _static_shape_call(
        torch.compile(fn, dynamic=False, **compile_kwargs),
        autograd_handled=autograd_handled,
    )


# Decorator to keep track of compiled variant
def compile_once(op, **compile_kwargs):
    def decorator(fn):
        compiled = None

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            nonlocal compiled
            nonlocal op
            if compiled is None:
                if isinstance(op, str):
                    op = operator.attrgetter(op)(torch.ops)
                if compile_kwargs.get("dynamic") is False:
                    static_kwargs = {
                        k: v for k, v in compile_kwargs.items() if k != "dynamic"
                    }
                    compiled = _static_compile(_op_frame(op), **static_kwargs)
                else:
                    compiled = torch.compile(_op_frame(op), **compile_kwargs)
            with _guard_reentry(op):
                return fn(*args, compiled=compiled, **kwargs)

        # We remove the `compiled` arg from the signature to have
        # a clean signature.
        old_signature = inspect.signature(fn)
        params = dict(old_signature.parameters)
        params.pop("compiled", None)
        new_signature = old_signature.replace(parameters=params.values())
        wrapper.__signature__ = new_signature

        return wrapper

    return decorator


def maybe_wrap_dim(dim: int, ndims: int) -> int:
    if dim < 0:
        return dim + ndims
    return dim


def _materialize_offset_view(x):
    """Return an offset-0 copy of a Spyre tensor that carries a nonzero
    ``storage_offset``; pass everything else through unchanged.

    A standalone-compiled kernel drops its input's ``storage_offset`` (upstream
    Inductor's placeholder path reads sizes/strides only, and SpyreTensorLayout
    has no offset field), so it binds the storage BASE pointer and reads from
    element 0 regardless of the view's true offset — see ``_reoffset`` in
    ``torch_spyre/_inductor/lowering.py``. Only ``spyre::copy_from_d2d``
    re-injects the offset in-graph; every other compiled eager op would
    silently read the wrong data.

    ``clone()`` dispatches ``aten::clone`` -> ``aten::copy_`` ->
    ``spyre__copy_from``, which re-injects the offset through
    ``spyre::copy_from_d2d`` when the kernel can express it (a whole number of
    sticks) and otherwise stages the view through the host (see
    ``_d2d_offset_is_stick_aligned``), producing a correct offset-0 buffer
    either way. This is a no-op for the overwhelmingly common offset-0 case
    (fresh buffers, and slices that already forced a copy).

    ``List[Tensor]`` args (e.g. ``aten.cat``/``aten.stack``) are recursed into
    element-wise so an offset view nested in a list is materialized too;
    otherwise those ops would silently read element 0 of each nested view.
    """
    if isinstance(x, torch.Tensor):
        if x.device.type == "spyre" and x.storage_offset() != 0:
            return x.clone()
        return x
    if isinstance(x, (list, tuple)):
        return type(x)(_materialize_offset_view(e) for e in x)
    return x


# Compiled view rebuilders by (base shape, base dtype, view geometry).  Bounded
# like ``_layout_serves_view``: a workload with many shapes would otherwise keep
# one compiled function per geometry forever.
_VIEW_REBUILDER_CACHE_SIZE = 256
_view_rebuilders: collections.OrderedDict = collections.OrderedDict()


def _rebuild_view_on_device(x, dtype=None):
    """Copy the Spyre view ``x`` into a fresh tensor with the canonical layout,
    without leaving the device; with ``dtype``, the copy is converted to it.

    ``x.clone()``, ``copy_`` and ``contiguous()`` read the view through its base's
    layout, which is the read that fails, so they cannot be used.  Compiling
    ``base.as_strided(...)`` followed by a real pointwise op reads the BASE buffer,
    as the compiled path does.  ``-(-t)`` flips the sign twice: it is exact in any
    float format (``t * 2 * 0.5`` turns ``inf`` into ``nan`` on the device), and a
    plain copy such as ``+ 0`` or ``* 1.0`` is folded away and fails like
    ``clone()``.  ``bool`` has no ``neg``, so it uses ``logical_not`` twice.  The
    device has only ``add`` and ``mul`` on integers (``SPYRE_INT32_OPS``), so an
    integer view is multiplied by ``-1`` twice, which is exact in two's
    complement and, unlike ``* 1``, is not folded away.

    With ``dtype`` the copy is one conversion, ``base.as_strided(...).to(dtype)``,
    instead: a single read of the view, like ``neg``. A cast of a bool view uses
    it (``_materialize_cast_input``), because ``logical_not`` decomposes to
    ``eq(t, ne(t, t))``, which reads the view three times and combines it with an
    intermediate, and that is wrong for some views whose reshape cuts the stick dim
    (``(2, 320)`` viewed as ``(2, 8, 40)``).
    TODO(#7203): every other eager op on such a bool view still takes the
    ``logical_not`` rebuild and reads wrong values, as on main.

    One compiled function per geometry, each with its own code object so dynamo
    gives it its own cache line (see ``_op_frame``).
    """
    base = x._base
    size, stride, offset = tuple(x.shape), tuple(x.stride()), x.storage_offset()
    key = (tuple(base.shape), base.dtype, size, stride, offset, dtype)
    rebuild = _view_rebuilders.get(key)
    if rebuild is not None:
        _view_rebuilders.move_to_end(key)
    else:
        if dtype is not None:

            def view_copy(b):
                return b.as_strided(size, stride, offset).to(dtype)

        else:
            if x.dtype == torch.bool:
                twice = torch.logical_not
            elif not x.dtype.is_floating_point:

                def twice(t):
                    return t * -1

            else:
                twice = torch.neg

            def view_copy(b):
                return twice(twice(b.as_strided(size, stride, offset)))

        # Not a no-op: ``replace`` mints a distinct code object, so each geometry
        # gets its own dynamo cache line and recompile budget instead of sharing
        # one with every other ``view_copy`` closure (see ``_op_frame``). Keep it.
        view_copy.__code__ = view_copy.__code__.replace(
            co_varnames=view_copy.__code__.co_varnames
        )
        # ``base`` can be a tensor declared with ``.to("spyre", dynamic=...)``,
        # which carries ``mark_dynamic``; this kernel is ``dynamic=False`` (#6030).
        rebuild = _static_compile(view_copy)
        _view_rebuilders[key] = rebuild
        if len(_view_rebuilders) > _VIEW_REBUILDER_CACHE_SIZE:
            _view_rebuilders.popitem(last=False)
    return rebuild(base)


def _layout_serves_own_view(x) -> bool:
    """Whether ``x``'s device layout can express reads of ``x``'s own host view.

    A view shares its base's device layout.  ``x[8, 65].reshape(-1)`` or
    ``x[1, 2, 4, 8, 7].reshape(1, 8, 56)`` keep a layout whose stick coordinate
    for the new shape is ``Mod(Mod(c0, 65), 64)`` or ``Mod(d1, 7)``, which the
    compiler cannot represent, so every op reading the view fails.

    The answer depends only on the layout and the view's geometry, so it is
    cached on them: a view seen before costs one dict lookup, not a coordinate
    computation.
    """
    from torch_spyre._C import get_spyre_tensor_layout

    return _layout_serves_view(
        get_spyre_tensor_layout(x),
        tuple(x.shape),
        tuple(x.stride()),
    )


@functools.lru_cache(maxsize=4096)
def _layout_serves_view(stl, size, stride) -> bool:
    # Imported here: torch_spyre._inductor imports this module's package.
    import sympy

    from torch_spyre._inductor.errors import Unsupported
    from torch_spyre._inductor.pass_utils import _check_stick_expr_supported
    from torch_spyre._inductor.views import compute_coordinates

    syms = [
        sympy.Symbol(f"d{i}", integer=True, nonnegative=True) for i in range(len(size))
    ]
    ranges = {s: n for s, n in zip(syms, size) if n > 1}
    index = sum((s * st for s, st in zip(syms, stride) if s in ranges), sympy.S.Zero)
    try:
        coords = compute_coordinates(
            list(stl.device_size), list(stl.stride_map), ranges, index
        )
        _check_stick_expr_supported(coords[-1], stl.elems_per_stick())
    except Unsupported:
        return False
    return True


def _materialize_unservable_view(x):
    """Return a canonical-layout copy of a Spyre view whose inherited device
    layout cannot serve its own shape; pass everything else through unchanged.

    The eager op gets the view as a graph input with its base's layout, and the
    restickify that ``insert_restickify`` adds has to read the input through that
    same view, which ``device_coordinates`` rejects in ``insert_restickify_padding``.
    The compiled path restickifies the base buffer, so the copy is made the same
    way, on the device (``_rebuild_view_on_device``).

    Inside a compiled graph's fallback (``_in_compiled_fallback``) the copy goes
    through the host instead, as in ``_normalize_result_layout``: compiling again
    from there nests ``torch.compile`` inside the kernel being compiled. That costs
    a device-to-host and a host-to-device transfer, so it emits a
    ``FallbackWarning``.
    """
    if isinstance(x, torch.Tensor):
        if (
            x.device.type == "spyre"
            and x._base is not None
            and x.dim() > 0
            and not _layout_serves_own_view(x)
        ):
            if not _in_compiled_fallback():
                return _rebuild_view_on_device(x)
            warn_fallback("reading an unaligned view of a Spyre tensor")
            out = torch.zeros(x.shape, dtype=x.dtype, device=x.device)
            out.copy_(x.to("cpu"))
            return out
        return x
    if isinstance(x, (list, tuple)):
        return type(x)(_materialize_unservable_view(e) for e in x)
    return x


def _materialize_cast_input(x, dtype):
    """Prepare the input of an eager dtype conversion (``spyre::to_dtype_d2d``).

    The conversion bypasses ``_make_offset_safe_dispatch`` (its standalone kernel
    takes the view's storage offset explicitly), so a view whose layout cannot
    serve its own shape (a reshape that cuts the stick dim) reached the compiled
    conversion unprepared and was rejected (#6659). Such a view is now prepared as
    for every other eager op, in the same order (``prep_read``): one at a storage
    offset is cloned, and one at offset 0 is rebuilt on the device. Every other
    input, a servable view at an offset included, is passed through, as before.

    The rebuilt copy's layout is the one its compiled copy chose, which can put the
    stick on another dim: ``(2, 8, 40).reshape(2, 320)`` keeps it on the 2 rows. A
    conversion to a narrower stick (fp16 to fp32: 64 to 32 elements per stick)
    then gives a stick dim of at most one fp32 stick, which the read-back of the
    staggered DL16_TO_FP32 result rejects ("requires whole stick pairs"), as for a
    plain ``(4, 32).float()`` (#6685). Only then is the copy restickified to the
    canonical layout, where the stick is the last dim; when that is no wider, it
    would not help, and the copy is left alone.
    TODO(#6685): drop the restickify when such a stick pair can be read back.

    A bool view at offset 0 is rebuilt as float16 on the device, with one
    conversion (``_rebuild_view_on_device(x, dtype=torch.float16)``): the device
    holds a bool as float16 0 / 1, so the copy is exact, and the cast then takes
    the float16 path. Its ``logical_not`` rebuild is wrong for some such views
    (#7203).
    Inside a compiled graph's fallback the host copy is used instead, as before.
    """
    if not (
        isinstance(x, torch.Tensor)
        and x.device.type == "spyre"
        and x._base is not None
        and x.dim() > 0
        and not _layout_serves_own_view(x)
    ):
        return x
    out = _materialize_offset_view(x)
    if out is x and x.dtype == torch.bool and not _in_compiled_fallback():
        out = _rebuild_view_on_device(x, dtype=torch.float16)
    else:
        out = _materialize_unservable_view(out)
    return _restickify_for_narrower_stick(out, dtype)


def _restickify_for_narrower_stick(x, dtype):
    """``x`` in its canonical layout when converting it to ``dtype`` would leave
    its stick dim within a single stick of ``dtype``; otherwise ``x``."""
    stl = x.device_tensor_layout()
    if stl is None or x._base is not None:
        return x
    out_elems = get_elem_in_stick(dtype)
    if out_elems >= stl.elems_per_stick() or x.shape[-1] <= out_elems:
        return x  # the stick does not narrow, or the canonical one is no wider
    canonical = SpyreTensorLayout([int(s) for s in x.shape], x.dtype)
    if stl == canonical:
        return x
    stick_extent = next(
        (n for n, st in zip(x.shape, x.stride()) if n > 1 and st == stl.stride_map[-1]),
        None,
    )
    if stick_extent is None or stick_extent > out_elems:
        return x
    return x.to(x.device, device_layout=canonical)


def _d2d_offset_is_stick_aligned(offset: int, dtype: torch.dtype) -> bool:
    """Whether a d2d copy kernel can honor ``offset`` on a tensor of ``dtype``.

    The compiled ``spyre::copy_from_d2d`` re-injects a view's ``storage_offset``
    into the kernel coordinate, which the backend can only bake as a whole
    number of sticks; ``_validate_reoffset_supported`` in
    ``torch_spyre/_inductor/lowering.py`` rejects anything else. This is the
    same rule, evaluated up front so eager can choose a path that works instead
    of compiling one that will be rejected (issue #4329).
    """
    return offset % get_elem_in_stick(dtype) == 0


warnings.simplefilter("once", RetileWarning)


_compiled_fallback_state = threading.local()


def _run_compiled_fallback(op, *args, **kwargs):
    """Invoke an eager op on behalf of an Inductor ``FallbackKernel``.

    Direct eager calls are device-layout boundaries: their returned tensor
    carries its real ``SpyreTensorLayout``, and a later compiled graph reads
    that layout from the real graph input.  A fallback *inside* a compiled
    graph is different: layout propagation currently assigns its output the
    canonical, size-derived layout without observing the eager result.  Mark
    just those calls so ``_make_offset_safe_dispatch`` can make that assumed
    layout true without canonicalizing ordinary eager-boundary results.

    A depth rather than a boolean keeps nested composite fallbacks balanced.
    The state is thread-local because generated graph wrappers can run from
    independent application threads.
    """

    previous_depth = getattr(_compiled_fallback_state, "depth", 0)
    _compiled_fallback_state.depth = previous_depth + 1
    try:
        return op(*args, **kwargs)
    finally:
        _compiled_fallback_state.depth = previous_depth


def _in_compiled_fallback():
    return bool(getattr(_compiled_fallback_state, "depth", 0))


warnings.simplefilter("once", HostStagedCopyWarning)


def _normalize_result_layout(x):
    """Return a copy of a Spyre tensor whose device layout is the *canonical* one
    for its logical shape.

    ``propagate_layouts`` stamps a fallback's output with ``generic_layout(op)``,
    i.e. the size-only ``SpyreTensorLayout(size, dtype)``, and inserts no
    restickify to make that assumption true — so an eager kernel returning a
    differently-tiled buffer is read by the wrong tiling, silently. Rebuilding
    the result here makes the assumption hold.

    This helper is only called while a generated compiled graph is executing a
    fallback.  Direct eager results deliberately retain their real layout so a
    subsequent compilation can accept it at the graph boundary.

    Only whole buffers are considered. ``device_tensor_layout()`` describes the
    tensor's BASE allocation, not the view, so for any view it reports a layout
    for a different logical shape and would compare unequal no matter how the
    bytes are tiled — rebuilding on that basis corrupts a buffer that was
    already self-consistent (see ``TestPermutedEagerResultNotNormalized``).
    ``_base is None`` restricts us to freshly allocated kernel results, which is
    exactly the case the assumed layout is stamped on. Note also that
    ``dim_order`` is not reachable from Python (the binding exposes only
    ``device_size``/``stride_map``/``device_dtype``/``element_arrangement``), so
    comparing whole layouts is the only way to detect the mismatch.
    """

    if not isinstance(x, torch.Tensor) or x.device.type != "spyre":
        return x
    if x._base is not None or not x.is_contiguous():
        return x
    real = x.device_tensor_layout()
    if real is None:
        # No layout to compare (e.g. a FakeTensor under tracing): leave it alone
        # rather than force a copy on a tensor we cannot reason about.
        return x
    if real == SpyreTensorLayout([int(s) for s in x.shape], x.dtype):
        return x

    warnings.warn(
        f"re-tiling a {tuple(x.shape)} {x.dtype} eager result whose device "
        f"layout is not the one a compiled graph assumes for its shape",
        category=RetileWarning,
        stacklevel=2,
    )
    out = torch.zeros(x.shape, dtype=x.dtype, device=x.device)
    # The host round-trip reads the source by its own real layout and writes the
    # destination by the canonical one, which is the re-tiling we want.
    #
    # A device-to-device copy_ would re-tile without leaving the device, but it
    # routes through spyre::copy_from_d2d, i.e. a nested torch.compile from
    # inside the eager kernel we are already compiling. That nesting raises
    # InductorError from optimize_restickify.beam_global_min_cost and breaks
    # test_reduction_reads_correct_slice[2|32] (measured). Revisit once a
    # cross-layout D2D copy is available without re-entering the compiler — see
    # the same TODO at csrc/spyre_mem.cpp:759.
    out.copy_(x.to("cpu"))
    return out


def _write_arg_slots(op):
    """Positions and names of an op's mutated (write-aliased) arguments.

    Such arguments (e.g. ``out=`` of an out-variant, ``self`` of an in-place op)
    need read-modify-write handling rather than a plain read-side clone: the
    standalone-compiled kernel would write to the storage base (element 0)
    instead of the view's ``storage_offset``. ``alias_info.is_write`` identifies
    them from the schema.
    """
    positions: set[int] = set()
    names: set[str] = set()
    for i, arg in enumerate(op._schema.arguments):
        if arg.alias_info is not None and arg.alias_info.is_write:
            positions.add(i)
            names.add(arg.name)
    return positions, names


def _map_result(result, fn):
    """Apply ``fn`` to every tensor in an op's return value, rebuilding the
    containers around them.

    The two tuple subclasses a multi-output aten schema can return are rebuilt as
    themselves, and they need different calls: a namedtuple's ``__new__`` takes
    the fields positionally so it must go through ``_make``, while a structseq
    (``torch.return_types.*``) has no ``_make`` and its ``__new__`` takes the
    iterable directly. Anything else becomes a plain ``tuple``, since an
    arbitrary subclass's ``__init__`` need not accept either form.
    """
    if isinstance(result, torch.Tensor):
        return fn(result)
    if isinstance(result, tuple):
        mapped = [_map_result(r, fn) for r in result]
        cls = type(result)
        if hasattr(cls, "_make"):  # namedtuple
            return cls._make(mapped)
        if hasattr(cls, "n_fields"):  # structseq, e.g. torch.return_types.max
            return cls(mapped)
        return tuple(mapped)
    if isinstance(result, list):
        return [_map_result(r, fn) for r in result]
    return result


def _remap_result(result, lookup):
    """Swap substituted clones back to the caller's originals in a return value.

    ``lookup`` maps ``id(clone) -> original``. The compiled kernel echoes the
    write-arg object it was handed (verified: ``relu_``/``add.out`` return the
    same object), so an in-place/out op returns the clone we substituted;
    restore the caller's tensor identity so aliasing is preserved.
    """
    return _map_result(result, lambda t: lookup.get(id(t), t))


def _check_same_device(operands):
    """Raise if tensor ``(value, is_write)`` operands span more than one device,
    exempting a single non-write 0-dim CPU tensor (mirrors TensorIterator's ``allow_cpu_scalars_``
    unlike ``fallbacks._ensure_device``, which moves tensors instead of rejecting).

    Returns ``(mandatory_device, exempted_tensor)``: the device every
    non-exempt operand agreed on (``None`` if there were none), and the
    exempted CPU scalar tensor if one was found (``None`` otherwise) -- the
    caller must still materialize it onto ``mandatory_device`` before handing
    it to a standalone-compiled kernel, which cannot accept a raw CPU input.
    """
    mandatory_device = None
    exempted = None

    def visit(x, is_write):
        nonlocal mandatory_device, exempted
        if isinstance(x, torch.Tensor):
            if (
                not is_write
                and exempted is None
                and x.device.type == "cpu"
                and x.dim() == 0
            ):
                exempted = x
                return
            if mandatory_device is None:
                mandatory_device = x.device
            elif x.device != mandatory_device:
                raise RuntimeError(
                    "Expected all tensors to be on the same device, but "
                    f"found at least two devices, {mandatory_device} and "
                    f"{x.device}!"
                )
        elif isinstance(x, (list, tuple)):
            for e in x:
                visit(e, is_write)

    for value, is_write in operands:
        visit(value, is_write)

    return mandatory_device, exempted


def _replace_tensor(x, old, new):
    """Substitute ``old`` for ``new`` by identity, recursing into list/tuple."""
    if x is old:
        return new
    if isinstance(x, (list, tuple)):
        return type(x)(_replace_tensor(e, old, new) for e in x)
    return x


def _make_offset_safe_dispatch(op):
    """Build a dispatch wrapper that keeps nonzero-offset Spyre tensors correct
    across the standalone-compiled kernel.

    - Read (non-write) args: materialize a nonzero-offset view to a fresh
      offset-0 buffer (``_materialize_offset_view``) before the call.
    - Write (mutated) args: read-modify-write. Clone the offset view to an
      offset-0 buffer, run the kernel against the clone, then ``copy_`` the
      result back into the caller's view.
    - Results: rebuild any output whose device tiling is not the canonical one
      for its shape (``_normalize_result_layout``), since a compiled graph
      consuming this op as a fallback will assume the canonical tiling.

    Everything is a no-op for the common offset-0, canonical-layout case.
    """
    write_positions, write_names = _write_arg_slots(op)
    # In-place/out variants return the caller's own buffer; rebuilding it would
    # break the aliasing the schema promises, so leave their results alone.
    normalize_results = not (write_positions or write_names)

    def dispatch(*args, compiled=None, **kwargs):
        device, exempted = _check_same_device(
            [(a, i in write_positions) for i, a in enumerate(args)]
            + [(v, k in write_names) for k, v in kwargs.items()]
        )
        if exempted is not None:
            # The compiled kernel only accepts spyre-device inputs -- move the
            # exempted CPU scalar over rather than leaving it for Inductor,
            # which has no notion of a live CPU graph input.
            moved = exempted.to(device)
            args = tuple(_replace_tensor(a, exempted, moved) for a in args)
            kwargs = {k: _replace_tensor(v, exempted, moved) for k, v in kwargs.items()}
        write_back = []  # (clone, original) for each substituted write view

        def prep_write(x):
            if isinstance(x, torch.Tensor):
                if x.device.type == "spyre" and x.storage_offset() != 0:
                    local = x.clone()
                    write_back.append((local, x))
                    return local
                return x
            if isinstance(x, (list, tuple)):
                return type(x)(prep_write(e) for e in x)
            return x

        def prep_read(x):
            return _materialize_unservable_view(_materialize_offset_view(x))

        args = tuple(
            prep_write(a) if i in write_positions else prep_read(a)
            for i, a in enumerate(args)
        )
        kwargs = {
            k: (prep_write(v) if k in write_names else prep_read(v))
            for k, v in kwargs.items()
        }

        result = compiled(*args, **kwargs)

        if normalize_results and _in_compiled_fallback():
            result = _map_result(result, _normalize_result_layout)

        if write_back:
            for local, original in write_back:
                original.copy_(local)
            result = _remap_result(
                result, {id(local): original for local, original in write_back}
            )
        return result

    return dispatch


def _compile_kernel_overloads(ops):
    """Overloads of ``ops`` that get a standalone-compiled Spyre kernel."""
    for op in _get_op_overloads(ops):
        if "Tensor" not in str(op._schema):
            # there are some ops that do not take in Tensors
            # like aten.sum.int
            continue
        if "dtype" in op.name():
            # ops that change dtype are not supported yet
            continue
        yield op


def register_torch_compile_kernel(ops):
    for op in _compile_kernel_overloads(ops):
        dispatch = _make_offset_safe_dispatch(op)
        compiled_kernel = compile_once(op, dynamic=False)(dispatch)
        torch.library.register_kernel(op.name(), ["spyre"])(compiled_kernel)


# Single source of truth: every op that gets a standalone-compiled Spyre kernel.
# ``register_inplace_kernels`` derives the in-place registrations from this same
# list, so the two cannot drift apart (see its docstring).
COMPILED_OPS = [
    aten.mm,
    aten.silu.out,
    aten.mish.out,
    aten.abs,
    aten.add,
    aten.bitwise_and,
    aten.bitwise_left_shift,
    aten.bitwise_not,
    aten.bitwise_or,
    aten.bitwise_right_shift,
    aten.bitwise_xor,
    aten.__lshift__,
    aten.__rshift__,
    aten.logical_not,
    aten.bmm,
    aten.cat,
    aten.div,
    aten.floor_divide,
    aten.exp,
    aten.floor,
    aten.trunc,
    aten.index_select,
    aten.index_copy.out,
    aten.log,
    aten.log1p,
    aten.mean,
    aten.mul,
    aten.reciprocal,
    aten.neg,
    aten.relu,
    aten.rsqrt,
    aten.sigmoid,
    aten._softmax,
    aten.stack,
    aten.sum,
    aten.sqrt,
    aten.tanh,
    aten.sub,
    aten.addmm,
    aten.eq,
    aten.le,
    aten.ne.Tensor,
    aten.ne.Tensor_out,
    aten.ne.Scalar,
    aten.ne.Scalar_out,
    aten.ge,
    aten.gt,
    aten.lt,
    aten.amax,
    aten.amin,
    aten.maximum,
    aten.minimum,
    aten.pow,
    aten.linalg_vector_norm,
    aten.where.self,
    aten.where.self_out,
    aten.masked_fill,
    aten.clamp,
    aten.clamp_min,
    aten.clamp_max,
    aten.constant_pad_nd,
    aten._scaled_mm,
    aten.embedding.default,
    aten.any.default,
    aten.any.dim,
    aten.any.dims,
    aten.repeat,
]

register_torch_compile_kernel(COMPILED_OPS)


def _arg_signature(schema):
    """``(name, type, kwarg_only)`` per argument, alias annotations stripped.

    A safe functional/in-place pair differs *only* in the ``(a!)`` write-alias
    on ``self`` and the return alias, so these tuples must be equal.
    """
    return [(a.name, str(a.type), a.kwarg_only) for a in schema.arguments]


def _functional_sibling(inplace_op):
    """The functional overload matching ``inplace_op``, or ``None``.

    Requires the same overload name *and* a matching argument signature. The
    name alone is not enough: ``pow_.Scalar(Tensor self, Scalar exponent)`` and
    ``pow.Scalar(Scalar self, Tensor exponent)`` share an overload name with
    *swapped* operands, so a name-only pairing would build a kernel computing
    ``other ** self``. The signature check rejects that pair.

    Matching on signature alone would instead reach ``pow.Tensor_Scalar``, which
    is operand-correct, but the other functional overloads are not usable:
    ``pow.Scalar`` computes ``other ** self`` and ``pow.Tensor_Tensor`` raises
    "unimplemented operation pow" -- so the conservative name requirement stays.

    ``None`` means the pair is not a safe functional/in-place match and the
    caller must skip it.
    """
    if len(inplace_op._schema.returns) != 1:
        return None
    packet_name, _, overload = inplace_op.name().partition(".")
    functional_name = packet_name.split("::")[1][:-1]  # 'aten::mul_' -> 'mul'
    functional_packet = getattr(aten, functional_name, None)
    if functional_packet is None:
        return None
    overload = overload or "default"
    if overload not in functional_packet.overloads():
        return None
    functional_op = getattr(functional_packet, overload)
    if _arg_signature(functional_op._schema) != _arg_signature(inplace_op._schema):
        return None
    return functional_op


def _make_inplace_kernel(functional_op):
    """Build an in-place kernel as functional-compute + ``copy_`` back.

    The mutation must go through ``self.copy_`` (a runtime-addressed
    ``spyre::copy_from_d2d``) rather than a compiled in-place kernel, which
    bakes its write-destination address at trace time and can therefore write
    to a stale address, clobbering an unrelated live buffer.
    """

    def kernel(self, *args, **kwargs):
        # functional_op's schema has no write arg marking self as output, so check device write-status here first.
        _check_same_device(
            [(self, True)]
            + [(a, False) for a in args]
            + [(v, False) for v in kwargs.values()]
        )
        result = functional_op(self, *args, **kwargs)
        # PyTorch's in-place contract: the promoted result dtype must be
        # castable back to ``self``. ``copy_`` would happily downcast (int32
        # ``self`` silently truncating a float32 result), so check first and
        # raise the same error eager CPU/CUDA does. Shape is left to ``copy_``,
        # whose broadcast check already rejects a result wider than ``self``.
        if not torch.can_cast(result.dtype, self.dtype):
            raise RuntimeError(
                f"result type {result.dtype} can't be cast to the desired "
                f"output type {self.dtype}"
            )
        self.copy_(result)
        # Return ``self``, not the functional result: an in-place schema
        # declares ``Tensor(a!)``, so callers rely on getting back the very
        # tensor they passed in. Discarding the functional result here is
        # deliberate -- its values already landed in ``self`` via ``copy_``.
        return self

    return kernel


def register_inplace_kernels(ops):
    """Register the in-place sibling of every compiled op in ``ops``.

    Derived from ``COMPILED_OPS`` rather than a second hand-maintained list:
    any op whose functional form gets a compiled kernel also needs its
    ``foo_`` variant routed through ``copy_``, and deriving both from one list
    keeps them from drifting (``relu_`` was previously registered as a
    compiled in-place kernel, exactly the pattern this avoids).

    Pairs are accepted only when the in-place and functional signatures match
    modulo the write-alias, and only when the resolved functional overload
    actually got a compiled kernel above -- see :func:`_functional_sibling`.
    """
    compiled = {op.name() for op in _compile_kernel_overloads(ops)}
    base_names = {name.partition(".")[0].split("::")[1] for name in compiled}

    for base_name in sorted(base_names):
        inplace_packet = getattr(aten, base_name + "_", None)
        if inplace_packet is None:
            # e.g. no ``mm_`` for ``mm``
            continue
        for overload in inplace_packet.overloads():
            try:
                inplace_op = getattr(inplace_packet, overload)
            except RuntimeError:
                # schema-only entries such as ``add_.t`` have no dispatcher op
                continue
            sibling = _functional_sibling(inplace_op)
            if sibling is None or sibling.name() not in compiled:
                continue
            torch.library.register_kernel(inplace_op.name(), ["spyre"])(
                _make_inplace_kernel(sibling)
            )


register_inplace_kernels(COMPILED_OPS)

# ``register_inplace_kernels`` cannot derive ``floor_divide_.Tensor``: it pairs
# overloads by name, but the functional (Tensor, Tensor) overload is
# ``floor_divide.default``, not ``floor_divide.Tensor``. Register it explicitly
# so ``x //= tensor`` works (``floor_divide_.Scalar`` is derived normally).
torch.library.register_kernel("aten::floor_divide_.Tensor", ["spyre"])(
    _make_inplace_kernel(aten.floor_divide.default)
)

# fmod and remainder are not in COMPILED_OPS: their functional overloads run the
# Spyre decomposition eagerly (see ``register_spyre_decompositions``), so
# ``register_inplace_kernels`` does not derive their in-place siblings. Without
# these registrations ``x.fmod_(y)``, ``x.remainder_(y)`` and ``x %= y`` reach
# the ``{fmod,remainder}.Tensor_out`` composite, which has no Spyre kernel.
for _inplace_op in (
    aten.fmod_.Tensor,
    aten.fmod_.Scalar,
    aten.remainder_.Tensor,
    aten.remainder_.Scalar,
):
    _sibling = _functional_sibling(_inplace_op)
    assert _sibling is not None, f"{_inplace_op.name()} has no functional sibling"
    torch.library.register_kernel(_inplace_op.name(), ["spyre"])(
        _make_inplace_kernel(_sibling)
    )
del _inplace_op, _sibling
# ``masked_scatter`` reaches eager through its Spyre decomposition (see
# ``spyre_masked_scatter``), not ``COMPILED_OPS``, so ``register_inplace_kernels``
# does not pick up its in-place sibling. Without this, ``masked_scatter_`` has
# no Spyre kernel at all and fails at ATen lookup, even for the row-broadcast
# masks the functional op supports (issue #4437).
torch.library.register_kernel("aten::masked_scatter_", ["spyre"])(
    _make_inplace_kernel(aten.masked_scatter.default)
)


# cumsum's decomposition covers only aten.cumsum.default; out= and in-place
# (cumsum_ reaches cumsum.out) run it and copy_ the result, like
# _make_inplace_kernel.
@torch.library.register_kernel("aten::cumsum.out", ["spyre"])  # type:ignore
def spyre__cumsum_out(
    self: torch.Tensor,
    dim: int,
    *,
    dtype: torch.dtype | None = None,
    out: torch.Tensor,
) -> torch.Tensor:
    """Functional cumsum + ``copy_`` into ``out``.

    Without ``dtype`` the result takes ``out``'s dtype, as on CPU.
    """
    _check_same_device([(out, True), (self, False)])
    if dtype is not None and dtype != out.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {dtype}, but got {out.dtype} instead"
        )
    result = torch.cumsum(self, dim, dtype=out.dtype)
    if out.shape != result.shape:
        out.resize_(result.shape)
    out.copy_(result)
    return out


@torch.library.register_kernel("aten::cumsum_", ["spyre"])  # type:ignore
def spyre__cumsum_(
    self: torch.Tensor, dim: int, *, dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Functional cumsum in ``self``'s dtype + ``copy_`` back into ``self``."""
    if dtype is not None and dtype != self.dtype:
        raise RuntimeError(
            f"Bad in-place call: input tensor dtype {self.dtype} and output "
            f"tensor dtype {dtype} should match"
        )
    self.copy_(torch.cumsum(self, dim, dtype=self.dtype))
    return self


def _triangular_out(op, self: torch.Tensor, diagonal: int, out: torch.Tensor):
    """``op(self, diagonal, out=out)``; ``out`` may alias ``self``."""
    _check_same_device([(out, True), (self, False)])
    if out.dtype != self.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {self.dtype}, but got {out.dtype} "
            "instead"
        )
    return _copy_into_out(op(self, diagonal), out)


def _copy_into_out(result: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Resize ``out`` to ``result``'s shape, as aten's out= does, and copy it in."""
    if out.shape != result.shape:
        out.resize_(result.shape)
    out.copy_(result)
    return out


# The decompositions of arange, tril and triu cover the functional overloads;
# out= runs the functional op on device and copies into ``out``, in its dtype.
def _arange_out(start, end, step, out: torch.Tensor) -> torch.Tensor:
    """``arange(start, end, step, out=out)`` in ``out``'s dtype."""
    result = torch.arange(start, end, step, dtype=out.dtype, device=out.device)
    return _copy_into_out(result, out)


@torch.library.register_kernel("aten::arange.out", ["spyre"])  # type:ignore
def spyre__arange_out(end, *, out: torch.Tensor) -> torch.Tensor:
    return _arange_out(0, end, 1, out)


@torch.library.register_kernel("aten::arange.start_out", ["spyre"])  # type:ignore
def spyre__arange_start_out(start, end, step=1, *, out: torch.Tensor) -> torch.Tensor:
    return _arange_out(start, end, step, out)


@torch.library.register_kernel("aten::tril.out", ["spyre"])  # type:ignore
def spyre__tril_out(
    self: torch.Tensor, diagonal: int = 0, *, out: torch.Tensor
) -> torch.Tensor:
    """``tril(self, diagonal, out=out)``."""
    return _triangular_out(torch.tril, self, diagonal, out)


@torch.library.register_kernel("aten::triu.out", ["spyre"])  # type:ignore
def spyre__triu_out(
    self: torch.Tensor, diagonal: int = 0, *, out: torch.Tensor
) -> torch.Tensor:
    """``triu(self, diagonal, out=out)``."""
    return _triangular_out(torch.triu, self, diagonal, out)


@torch.library.register_kernel("aten::fill_.Scalar", ["spyre"])  # type:ignore
def spyre__fill_scalar(
    self: torch.Tensor, other: int | float | bool | complex
) -> torch.Tensor:
    if isinstance(other, complex):
        raise TypeError("spyre fill_ does not support complex fill values")
    fill_tensor(self, float(other))
    return self


@torch.library.register_kernel("aten::full", ["spyre"])  # type:ignore
def spyre_full(
    size: list | tuple,
    fill_value: int | float | bool | complex,
    *,
    dtype: torch.dtype | None = None,
    layout: torch.layout | None = None,
    device: torch.device | None = None,
    pin_memory: bool | None = None,
) -> torch.Tensor:
    assert layout in (torch.strided, None), f"doesn't support layout={layout}"
    assert not pin_memory, f"doesn't support pin_memory={pin_memory}"
    if isinstance(fill_value, complex):
        raise TypeError("spyre full does not support complex fill values")
    t = torch.empty(size, dtype=dtype, device=device)
    fill_tensor(t, float(fill_value))
    return t


@torch.library.register_kernel("aten::ones", ["spyre"])  # type:ignore
def spyre_ones(
    size: list | tuple,
    *,
    dtype: torch.dtype | None = None,
    layout: torch.layout | None = None,
    device: torch.device | None = None,
    pin_memory: bool | None = None,
) -> torch.Tensor:
    assert layout in (torch.strided, None), f"doesn't support layout={layout}"
    assert not pin_memory, f"doesn't support pin_memory={pin_memory}"
    t = torch.empty(size, dtype=dtype, device=device)
    fill_tensor(t, 1.0)
    return t


@torch.library.register_kernel("aten::normal_", ["spyre"])  # type:ignore
def spyre__normal_(self, mean=0.0, std=1.0, *, generator=None):
    # "normal_" generates a random tensor, thus copying
    # "self" back from SPYRE to CPU is not needed.
    # cpu_tmp = self.to("cpu")

    # Create a new tensor on cpu itself to avoid unnecessary data copy.
    cpu_tmp = torch.empty_like(self, device="cpu", memory_format=torch.preserve_format)
    cpu_tmp.normal_(mean, std, generator=generator)
    self.copy_(cpu_tmp)
    return self


# The generic clone, which every unsharded Spyre tensor still takes.
_CLONE_GENERIC = torch._C.DispatchKeySet(torch._C.DispatchKey.CompositeExplicitAutograd)


@compile_once(aten.clone.default, dynamic=False)
def _clone_sharded(x, compiled):
    return compiled(x)


@torch.library.register_kernel("aten::clone", ["spyre"])  # type:ignore
def spyre__clone(self: torch.Tensor, *, memory_format=None) -> torch.Tensor:
    """Clone a Spyre tensor; a sharded tensor's clone stays sharded (#5823).

    The generic clone (``empty_like`` + ``copy_``) gives an unsharded tensor,
    and its ``copy_`` is an in-place write that ``plan_sharded_hbm`` rejects for
    a sharded source. Compiled, the clone of a sharded input is an identity
    pointwise op whose result is the graph output, so ``plan_sharded_hbm``
    allocates it sharded with the input's placement. Box views and other
    non-whole views of sharded tensors fail closed there, as for any compiled
    op. Every other tensor takes the generic clone, unchanged.
    """
    from torch_spyre import _C

    if _C._spyre_is_sharded(self):
        if memory_format not in (
            None,
            torch.preserve_format,
            torch.contiguous_format,
        ):
            raise RuntimeError(
                "clone of a sharded Spyre tensor supports only "
                "memory_format=torch.preserve_format or torch.contiguous_format, "
                f"got {memory_format}"
            )
        return _clone_sharded(self)
    return torch.ops.aten.clone.default.redispatch(
        _CLONE_GENERIC, self, memory_format=memory_format
    )


@torch.library.register_kernel("aten::zero_", ["spyre"])  # type:ignore
def spyre__zero_(self: torch.Tensor) -> torch.Tensor:
    """Zero out the tensor in-place using device-side FillDMA."""
    fill_tensor(self, 0.0)
    return self


@torch.library.register_kernel("aten::uniform_", "spyre")  # type:ignore
def spyre__uniform_(self, from_=0.0, to=1.0, generator=None):
    # Create a new tensor on cpu
    cpu_tmp = torch.empty_like(self, device="cpu", memory_format=torch.preserve_format)

    # Fill the CPU tensor with uniform random values
    cpu_tmp.uniform_(from_, to, generator=generator)

    # Copy the CPU tensor back to the spyre device
    self.copy_(cpu_tmp)

    return self


@torch.library.register_kernel("aten::random_.from", ["spyre"])  # type:ignore
def spyre__random_from(self, from_=0, to=1, generator=None) -> torch.Tensor:
    # Create a new tensor on CPU.
    cpu_tmp = torch.empty_like(self, device="cpu", memory_format=torch.preserve_format)

    # Fill the CPU tensor with random values and copy to device.
    cpu_tmp.random_(from_, to, generator=generator)
    self.copy_(cpu_tmp)

    return self


def _row_index(self, indices):
    """The int32 Spyre row index for ``self[index]``, or raise for any other form.

    Only one 1-D integer index on dim 0 is supported (row selection, e.g. the
    sampled rows of a decoder's hidden states). The index is bounds-checked and
    its negative entries wrapped on the host, as eager CPU indexing does, so an
    index already on Spyre takes a D2H round trip, a host-side int32 cast and an
    H2D back.
    """
    # Invalid on every device, so raise what CPU raises, before the scope check.
    if any(
        i is not None
        and i.dtype not in (torch.int64, torch.int32, torch.uint8, torch.bool)
        for i in indices
    ):
        raise IndexError(
            "tensors used as indices must be long, int, byte or bool tensors"
        )
    if (
        len(indices) != 1
        or indices[0] is None
        or indices[0].dim() != 1
        or indices[0].dtype not in (torch.int32, torch.int64)
    ):
        raise NotImplementedError(
            "Spyre aten::index.Tensor supports only x[index] with a single 1-D "
            "int32/int64 index tensor on dim 0"
        )
    if self.dtype == torch.bool:
        # TODO(#7137): a gather cannot yet produce a bool result: its operands mix
        # the bool source's format with the int index's ("torch.bool result from
        # operands with device format(s)"). Only one-row broadcasts would work.
        raise NotImplementedError(
            "Spyre aten::index.Tensor does not support bool source tensors"
        )
    index = indices[0]
    if index.device.type != "cpu" and index.device != self.device:
        raise RuntimeError(
            "indices should be either on cpu or on the same device as the "
            f"indexed tensor ({self.device})"
        )
    if self.dim() == 0:
        raise IndexError("too many indices for tensor of dimension 0")
    index = index.cpu()
    rows = self.shape[0]
    if index.numel() and (index.min() < -rows or index.max() >= rows):
        raise IndexError(f"index out of range for dimension 0 with size {rows}")
    index = torch.where(index < 0, index + rows, index)
    # Spyre has no int64 index kernel.
    return index.to(torch.int32).to(self.device)


def _stick_runs_along_a_row(self):
    """Whether the device stick of ``self`` lies along a non-singleton dim past 0.

    Decided from the physical layout: the stride of a size-1 dim says nothing
    about it, so equal views can carry different strides there.
    """
    stick_stride = self.device_tensor_layout().stride_map[-1]
    return any(
        self.shape[d] > 1 and self.stride(d) == stick_stride
        for d in range(1, self.dim())
    )


@torch.library.register_kernel("aten::index.Tensor", ["spyre"])  # type:ignore
def spyre__index_tensor(self, indices):
    """``self[index]`` for a 1-D integer index, as an ``index_select`` on dim 0.

    ``index_select`` compiles once per index length and source shape and layout
    (``dynamic=False``), so a caller that sees many lengths should pad the index
    onto a fixed set of them.

    Eager only: the path choice reads the source's device layout, which a
    FakeTensor does not have.
    """
    index = _row_index(self, indices)
    if index.numel() == 0:
        return torch.empty((0, *self.shape[1:]), dtype=self.dtype, device=self.device)
    if self.shape[0] == 1 and _stick_runs_along_a_row(self):
        # Every in-range index of a one-row source is 0, so this is a broadcast.
        # index_select on a one-row source whose stick runs along the row lowers
        # to an op the backend can't schedule (identity for one index, stick
        # mismatch for more). When the stick runs across rows instead (e.g. a
        # transposed column), index_select works and the broadcast does not.
        return self.expand(index.numel(), *self.shape[1:]).clone()
    return torch.index_select(self, 0, index)


@torch.library.register_kernel("aten::_local_scalar_dense", "spyre")
def spyre__local_scalar_dense(self):
    return self.cpu().item()


def _is_fp32_held_index(t: torch.Tensor) -> bool:
    """``t`` is an fp32-held int32 index: see ``is_fp32_held_index``."""
    # Imported here: torch_spyre._inductor imports this module's package.
    from torch_spyre._inductor.constants import is_fp32_held_index

    return is_fp32_held_index(t.dtype, t.device_tensor_layout().device_dtype)


@torch.library.register_kernel("aten::_copy_from", ["spyre"])
def spyre__copy_from(self, dst, non_blocking=False):
    if self.numel() == 0:
        return dst

    # Check if views of same data
    if (
        self.data_ptr() == dst.data_ptr()
        and self.storage_offset() == dst.storage_offset()
        and self.stride() == dst.stride()
        and self.size() == dst.size()
        and self.dtype == dst.dtype
        and self.is_conj() == dst.is_conj()
        and self.is_neg() == dst.is_neg()
    ):
        return dst

    # TODO(issue): D2H ignores the source's element_arrangement and returns
    # PERMUTED data when the tensor has a staggered EA (e.g. DL16_TO_FP32).
    #
    # A stick-reordering typecast (dl16tofp32 / fp32todl16) leaves its result
    # with a staggered EA: the elements are correct on device and a following
    # compiled graph consumes them correctly (the EA is stamped on the live
    # tensor), but copy_tensor below reads the buffer as if it were STANDARD,
    # so the host gets a permutation of the right answer with no error raised.
    #
    # Reachable from plain add/mul on an fp16 x fp32 pair with a stick-dim
    # broadcaster, and from a bare x.float() returned directly -- which is why
    # device numerics must be checked as .cpu().float() and never .float().cpu().
    #
    # Fix: restickify (or apply the reverse conversion) when
    # self.device_tensor_layout().element_arrangement is not STANDARD before
    # calling copy_tensor. The information is already available at this point.
    if self.device.type == "spyre" and dst.device.type == "cpu":
        if dst.dtype == torch.int32 and _is_fp32_held_index(self):
            # An index held in fp32 on the device (host int32, as the result of
            # spyre::non_zero_pos_to_idx): the D2H conversion table has no
            # fp32 -> int32 pair, so read it as fp32 and cast on the host.
            # Remove this host copy once the backend supports the pair:
            # deeptools#5086
            # Always blocking, even for non_blocking=True: the cast below reads
            # tmp on the host at once, so the stream is synchronised here. Slow
            # in a hot loop: read such an index back once, not per step.
            tmp = torch.empty(dst.shape, dtype=torch.float32)
            copy_tensor(self, tmp, False)
            dst.copy_(tmp.to(torch.int32))
            return dst
        copy_tensor(self, dst, non_blocking)
        return dst
    if self.device.type == "cpu" and dst.device.type == "spyre":
        copy_tensor(self, dst, non_blocking)
        return dst
    elif self.device.type == "spyre" and self.device == dst.device:
        # copy_from_d2d requires torch.compile, which cannot run inside
        # no_dispatch() or 2.14's eager-on-nested-compile tracing regions
        # (e.g. during FakeTensorMode constant propagation). Use a CPU
        # roundtrip in those regions so the copy does not re-enter its kernel.
        #
        # Detecting "am I inside no_dispatch()" uses the private
        # ``torch._C._dispatch_tls_is_dispatch_key_excluded("Python")`` (no
        # public predicate exists — no_dispatch() excludes the Python dispatch
        # key). Revisit if upstream exposes a stable API; the alternative
        # (attempt copy_from_d2d and catch the re-entrancy failure) is worse.
        # Dynamo's private predicate covers the separate tracing flag added in
        # 2.14; the Python dispatch key can remain enabled in that region.
        from torch._dynamo.eval_frame import _is_eager_on_nested_compile

        if (
            torch._C._dispatch_tls_is_dispatch_key_excluded("Python")
            or _is_eager_on_nested_compile()
        ):
            cpu_tmp = self.to("cpu")
            copy_tensor(cpu_tmp, dst, non_blocking)
        elif (
            dst.dtype == torch.int32
            and _is_fp32_held_index(self)
            and not _is_fp32_held_index(dst)
        ):
            # An index held in fp32 on the device (host int32) copied into an
            # ordinary int32 tensor: the d2d kernel moves the bits without
            # converting, so they would be read back as int32 garbage. Convert on
            # the host (the D2D read above casts fp32 -> int32), as for a view at
            # an offset below. Remove with the host cast above: deeptools#5086.
            cpu_tmp = self.to("cpu")
            if (
                dst.storage_offset() == 0
                and dst.is_contiguous()
                and dst.shape == self.shape
            ):
                copy_tensor(cpu_tmp, dst, non_blocking)
            else:
                torch.ops.spyre.copy_from_d2d(
                    cpu_tmp.to(self.device), dst, 0, dst.storage_offset()
                )
        elif not _d2d_offset_is_stick_aligned(self.storage_offset(), self.dtype):
            # The d2d kernel cannot read from an offset inside a stick (e.g.
            # ``x[1]`` of a 1-D tensor, issue #4329), but the D2H DMA honors
            # any source offset. Stage the view through the host: straight
            # into ``dst`` when it is a plain contiguous buffer of the same
            # shape at its storage base (the H2D DMA writes host order and
            # ignores strides, offset and broadcasting, so anything else would
            # land silently wrong or be refused), otherwise via a fresh offset-0
            # device copy so the kernel path below handles ``dst``'s own offset,
            # strides and broadcast exactly as for an aligned source.
            #
            # Warned like RetileWarning: the copy is correct but costs two DMAs
            # instead of a kernel, and a deployment should be able to tell when
            # a hot path is paying for it. The "once" filter keys on the message
            # text, so the text names only the dtype (one warning per stick
            # width), not the offset (one per distinct slice would flood a loop
            # over, e.g., embedding-bag offsets).
            warnings.warn(
                f"staging d2d copies of {self.dtype} views through the host: a "
                f"storage_offset that is not a multiple of elems_per_stick="
                f"{get_elem_in_stick(self.dtype)} cannot be expressed by the d2d "
                "kernel; slice on a stick boundary to keep the copy on device",
                category=HostStagedCopyWarning,
                stacklevel=2,
            )
            cpu_tmp = self.to("cpu")
            if cpu_tmp.dtype != dst.dtype:
                # Convert on the host, so neither route below sees two dtypes:
                # the H2D DMA converts only some pairs (int32 -> float16 is
                # refused), and the d2d kernel leaves a mixed-dtype destination
                # unchanged (issue #5568).
                cpu_tmp = cpu_tmp.to(dst.dtype)
            if (
                dst.storage_offset() == 0
                and dst.is_contiguous()
                and dst.shape == self.shape
            ):
                copy_tensor(cpu_tmp, dst, non_blocking)
            else:
                torch.ops.spyre.copy_from_d2d(
                    cpu_tmp.to(self.device), dst, 0, dst.storage_offset()
                )
        else:
            # Pass storage_offsets explicitly: a graph input's storage_offset
            # is dropped by Inductor, so the lowering must re-introduce it
            # in-graph (see copy_from_d2d in customops.py and
            # lower_spyre_from_d2d).
            torch.ops.spyre.copy_from_d2d(
                self, dst, self.storage_offset(), dst.storage_offset()
            )
        return dst
    else:
        if non_blocking:
            warnings.warn(
                f"non_blocking is set to {non_blocking}", UserWarning, stacklevel=2
            )

        torch.ops.aten._copy_from.default(self, dst, non_blocking)
        return dst


@torch.library.register_kernel("aten::_to_copy", ["spyre"])
def spyre__to_copy(
    self,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    non_blocking=False,
    memory_format=None,
):
    """``aten::_to_copy`` for Spyre, so ``.float()``/``.half()``/``.bfloat16()``
    and ``.to(dtype)`` agree on the element arrangement.

    ``Tensor.to`` is patched in Python (``spyre_to``) and sends a same-device
    dtype change to the compiled ``spyre::to_dtype_d2d``, whose layout
    propagation stamps the conversion's staggered element arrangement
    (``DL16_TO_FP32`` / ``FP32_TO_DL16``) on the result. ``.float()`` and friends
    are C++ methods that never reach ``spyre_to``; they land here. The stock
    ``_to_copy`` allocates a fresh STANDARD buffer and ``copy_``s into it, which
    drops the arrangement the compiled path produces, so every later eager op
    sees STANDARD data where the compiled graph sees a staggered one (e.g. the
    trailing ``(normed * (1 + w.float())).to(fp16)`` of GemmaRMSNorm).

    Only a plain same-device dtype change is rerouted. Everything else keeps the
    stock behaviour: allocate with ``empty_like`` and ``copy_``.
    """
    target_device = self.device if device is None else torch.device(device)
    same_device_dtype_change = (
        dtype is not None
        and dtype != self.dtype
        and target_device.type == "spyre"
        and target_device.index in (None, self.device.index)
        and layout in (None, torch.strided)
        and not pin_memory
        and memory_format in (None, torch.preserve_format)
        and self.numel() != 0
        # Like the guard in ``spyre_to``: while tracing, the conversion must stay
        # a graph op that Inductor lowers, not a nested compiled call. It needs no
        # ``isinstance(self, FunctionalTensor)`` check: this PrivateUse1 kernel
        # only sees real Spyre tensors, since a FunctionalTensor unwraps and fake
        # mode handles the op first. For the same reason the FakeTensor and
        # functional tensor checks below are only defensive.
        and not torch.compiler.is_compiling()
        and not isinstance(self, torch._subclasses.FakeTensor)
        and not torch._is_functional_tensor(self)
    )
    if same_device_dtype_change:
        return torch.ops.spyre.to_dtype_d2d(self, dtype, self.storage_offset())

    result = torch.empty_like(
        self,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        memory_format=(
            torch.preserve_format if memory_format is None else memory_format
        ),
    )
    return result.copy_(self, non_blocking)


# INSERT_CODEGEN_HERE
