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

"""Producer for the launch spec that `spyre launch` consumes.

The compiler writes `launch_spec.json` into a compiled kernel's
`spyreCodeDir/`, so that folder -- the one the runtime loads -- also states
what it expects to be called with. The consumer is the spyre-cli extension
(`extensions/spyre-cli`), which reads it to build or validate the tensors a
launch needs. Schema and rationale: RFC 4755 (torch-spyre/RFCs#43).
"""

import dataclasses
import json
import os
from collections.abc import Sequence
from typing import Any, Optional

LAUNCH_SPEC_FILE = "launch_spec.json"
LAUNCH_SPEC_VERSION = 1

# this is not defined anywhere its just used by name which has a chance
# of diverging
# TODO: define a common SPYRECODE_DIR somewhere which compiler uses
SPYRECODE_DIR = "spyreCodeDir"


@dataclasses.dataclass
class LaunchArgLayout:
    device_size: list[int]
    stride_map: list[int]
    device_dtype: str
    element_arrangement: str
    # SpyreTensorLayout.valid_elements as [device dims, count] pairs, since JSON
    # cannot key on a tuple. Empty means unknown, which is what a spec written
    # before this field reads as.
    valid_elements: list = dataclasses.field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict) -> "LaunchArgLayout":
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    @classmethod
    def from_device_layout(cls, device_layout) -> "LaunchArgLayout":
        """Build from a ``SpyreTensorLayout``.

        The two enums are stored by name: a spec is read by a process that may
        not have our types, so it carries the spelling rather than the value.
        ``valid_elements`` is recorded because the only constructor that takes
        a ``device_size`` and ``stride_map`` requires it.
        """
        return cls(
            device_size=[int(d) for d in device_layout.device_size],
            stride_map=[int(s) for s in device_layout.stride_map],
            device_dtype=_enum_name(device_layout.device_dtype),
            element_arrangement=_enum_name(device_layout.element_arrangement),
            valid_elements=sorted(
                [[int(d) for d in dims], int(count)]
                for dims, count in dict(device_layout.valid_elements).items()
            ),
        )


@dataclasses.dataclass
class LaunchArg:
    """One positional argument of a compiled kernel.

    ``arg_index`` *is* the contract: binding is positional, which is why there
    is deliberately no per-argument name. ``shape`` and ``stride`` hold ints,
    or a symbol's name for a dimension only known at launch.

    ``stride`` and ``storage_offset`` are the HOST view the compiled graph used.
    A graph input or output can be non-contiguous (a transposed output, say), and
    a tensor rebuilt with contiguous strides reads back differently. ``stride``
    is None in a spec written before it was recorded, which means contiguous.
    """

    arg_index: int
    role: str
    shape: list[Any]
    dtype: str
    layout: Optional[LaunchArgLayout] = None
    stride: Optional[list[Any]] = None
    storage_offset: Any = 0

    @classmethod
    def from_dict(cls, raw: dict) -> "LaunchArg":
        layout = raw.get("layout")
        stride = raw.get("stride")
        return cls(
            arg_index=raw["arg_index"],
            role=raw["role"],
            shape=list(raw["shape"]),
            dtype=raw["dtype"],
            layout=LaunchArgLayout.from_dict(layout) if layout else None,
            stride=list(stride) if stride is not None else None,
            storage_offset=raw.get("storage_offset", 0),
        )

    def resolved_shape(self, bindings: Optional[dict] = None) -> list[int]:
        """This argument's extents, with symbols bound."""
        return resolve_shape(self.shape, bindings)

    def resolved_stride(self, bindings: Optional[dict] = None) -> Optional[list[int]]:
        """This argument's host strides, with symbols bound; None if unrecorded."""
        return None if self.stride is None else resolve_shape(self.stride, bindings)

    def resolved_storage_offset(self, bindings: Optional[dict] = None) -> int:
        """This argument's host storage offset, with symbols bound."""
        return resolve_shape([self.storage_offset], bindings)[0]


def _enum_name(value) -> str:
    # Peforms operation like DataFormats.SEN169_FP16 -> "SEN169_FP16
    return getattr(value, "name", None) or str(value).rsplit(".", 1)[-1]


@dataclasses.dataclass
class LaunchSpec:
    """One compiled folder's whole contract.

    ``pool_size`` is the size of the pool tensor the *caller* must pass, 0 when
    it passes none -- not the kernel's own pool extent, since a bundle can
    allocate scratch internally and so have a pool with no parameter for one.
    ``for_kernel`` takes the resolved value.

    ``provenance`` says what wrote the spec, as ``{"torch_spyre": <version>}``.
    A folder can be launched by a different build than the one that compiled it,
    and what a slot kind or layout name means can change between versions, so a
    reader warns when its own torch-spyre differs. It never refuses on it:
    ``version`` decides whether a spec can be read, and the layout check whether
    tensors fit.
    """

    kernel_name: str
    args: list[LaunchArg]
    pool_size: int = 0
    bundle_symbolic_args: bool = True
    emitter: Optional[str] = None
    symbol_kinds: list = dataclasses.field(default_factory=list)
    symbols: dict = dataclasses.field(default_factory=dict)
    provenance: dict = dataclasses.field(default_factory=dict)
    version: int = LAUNCH_SPEC_VERSION

    @classmethod
    def for_kernel(
        cls,
        kernel_name: str,
        args: Sequence[LaunchArg],
        *,
        caller_pool_size: int,
        bundle_symbolic_args: bool,
        emitter: Optional[str] = None,
        symbol_kinds: Optional[Sequence] = None,
        provenance: Optional[dict] = None,
    ) -> "LaunchSpec":
        """Build a spec, deriving the symbol table from ``args``.

        A dimension recorded as a name rather than an extent is symbolic and
        must be bound at launch, so each one gets an entry -- empty until the
        producer can supply a range. A dimension recorded as an expression is
        not a symbol and gets none: there is nothing a caller could bind it to.
        """
        args = list(args)
        return cls(
            kernel_name=kernel_name,
            args=args,
            pool_size=caller_pool_size,
            bundle_symbolic_args=bool(bundle_symbolic_args),
            emitter=emitter,
            symbol_kinds=list(symbol_kinds or []),
            symbols={
                dim: {}
                for arg in args
                for dim in [*arg.shape, *(arg.stride or [])]
                if isinstance(dim, str) and dim.isidentifier()
            },
            provenance=dict(provenance or {}),
        )

    @classmethod
    def from_dict(cls, raw: dict) -> "LaunchSpec":
        """Parse a spec read off disk into typed records.

        Unknown top-level keys are ignored so a newer minor spec still loads;
        a newer *major* is refused by ``load_launch_spec`` before this runs.

        A spec whose ``arg_index`` values are not exactly 0..n-1 is refused:
        binding is positional, so a missing or repeated index would put every
        later tensor in the wrong slot.
        """
        args = sorted(
            (LaunchArg.from_dict(a) for a in raw["args"]),
            key=lambda a: a.arg_index,
        )
        indices = [a.arg_index for a in args]
        if indices != list(range(len(args))):
            raise ValueError(
                f"launch spec for {raw.get('kernel_name')!r} does not describe "
                f"every argument: arg_index values are {indices}, expected "
                f"0..{len(args) - 1}"
            )
        return cls(
            kernel_name=raw["kernel_name"],
            args=args,
            pool_size=raw.get("pool_size", 0),
            bundle_symbolic_args=raw.get("bundle_symbolic_args", True),
            emitter=raw.get("emitter"),
            symbol_kinds=list(raw.get("symbol_kinds", [])),
            symbols=dict(raw.get("symbols", {})),
            provenance=dict(raw.get("provenance", {})),
            version=raw.get("version", LAUNCH_SPEC_VERSION),
        )

    @property
    def caller_passes_pool(self) -> bool:
        """Whether the launch must prepend a pool tensor ahead of ``args``."""
        return self.pool_size > 0

    @property
    def arg_offset(self) -> int:
        """Where ``args[0]`` sits among the tensors a launch passes."""
        return 1 if self.caller_passes_pool else 0

    def to_dict(self) -> dict:
        """The JSON object written to disk.

        A field carrying nothing is left out rather than written empty, so an
        older reader sees an absent key instead of a meaningless one.
        """
        out: dict[str, Any] = {
            "version": self.version,
            "kernel_name": self.kernel_name,
            "pool_size": self.pool_size,
            "bundle_symbolic_args": self.bundle_symbolic_args,
            "args": launch_args_to_dicts(self.args),
        }
        if self.emitter is not None:
            out["emitter"] = self.emitter
        if self.symbol_kinds:
            out["symbol_kinds"] = [dataclasses.asdict(sk) for sk in self.symbol_kinds]
        if self.symbols:
            out["symbols"] = self.symbols
        if self.provenance:
            out["provenance"] = self.provenance
        return out


class UnboundSymbol(Exception):
    """A shape names a symbol the caller did not bind."""


class UnresolvedExpression(Exception):
    """A dimension was recorded as an expression rather than a name or extent.

    The producer folds the expressions it can prove equal to a name; one that
    is left has no binding a caller could give, so it is refused rather than
    evaluated.
    """


def resolve_shape(shape: Sequence, bindings: Optional[dict] = None) -> list[int]:
    """``shape`` with any symbol replaced by its binding.

    Shared by everything that turns a recorded shape into extents -- the
    validator and whoever builds tensors -- so the two cannot disagree about
    what a symbolic dimension means. Raises rather than defaulting: an unbound
    symbol means the caller never said what size to launch at, and picking one
    silently is how a plausible-looking wrong shape gets built. A dimension
    recorded as an expression raises ``UnresolvedExpression``; binding the
    expression's text, as if it were a name, is not accepted.
    """
    bindings = bindings or {}
    out = []
    for dim in shape:
        if isinstance(dim, int):
            out.append(dim)
        elif not str(dim).isidentifier():
            raise UnresolvedExpression(str(dim))
        elif dim in bindings:
            out.append(int(bindings[dim]))
        else:
            raise UnboundSymbol(str(dim))
    return out


def launch_args_to_dicts(args: Sequence[LaunchArg]) -> list[dict]:
    """``LaunchArg`` records as the plain dicts the spec is written from.

    ``save_symbol_kinds`` crosses with ``dataclasses.asdict``.
    """
    return [dataclasses.asdict(a) for a in args]


def spec_path(code_dir: str) -> str:
    return os.path.join(code_dir, SPYRECODE_DIR, LAUNCH_SPEC_FILE)


def save_launch_spec(compile_dir: str, spec: dict) -> None:
    """Write the launch spec into ``compile_dir``'s ``spyreCodeDir/``.

    Creates that directory when it is absent. On the SDSC path this runs right
    after ``generate_bundle``, before the backend compiler has made it; on the
    KTIR path the compiler has already run and it exists. Either way the spec
    ends up in the same place, so a launcher looks in one spot whichever emitter
    produced the folder.

    Pre-creating the directory is safe: the backend compiler writes
    ``spyrecode.json`` and ``init_binary.bin`` into it and leaves anything else
    alone, and the caller's success check tests for ``spyrecode.json`` by name
    rather than for the directory, so it still catches a compiler that produced
    nothing.
    """
    path = spec_path(compile_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(spec, f, indent=2)


def load_launch_spec(code_dir: str) -> Optional[dict]:
    """Read ``code_dir``'s launch spec, or None when there is none.

    ``code_dir`` may be either the folder holding ``spyreCodeDir/`` -- what a
    runner is given -- or that directory itself, since the folder is meant to
    stand alone. Both are tried.
    """
    for path in (spec_path(code_dir), os.path.join(code_dir, LAUNCH_SPEC_FILE)):
        if os.path.isfile(path):
            break
    else:
        return None
    try:
        with open(path) as f:
            spec = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise RuntimeError(f"could not read launch spec at {path}: {e}") from e

    version = spec.get("version")
    if version is None:
        raise RuntimeError(f"launch spec at {path} has no 'version'")
    if version > LAUNCH_SPEC_VERSION:
        raise RuntimeError(
            f"launch spec at {path} is version {version}, newer than this build "
            f"understands ({LAUNCH_SPEC_VERSION}). Upgrade torch-spyre to launch "
            "this folder."
        )
    return spec
