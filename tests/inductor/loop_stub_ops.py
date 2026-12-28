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

"""Stub IR ops for the loop-query unit tests (CPU): ``_Op`` is a named op with
reads and writes, an optional ``loop_member`` and the ``dim_hints`` an advancing
write needs. Shared by the tests of ``LoopProgram``, ``ScheduledProgram``, the
HBM pool and the cost model."""

import sympy
import torch
from torch._inductor.dependencies import MemoryDep, ReadWrites
from torch.utils._ordered_set import OrderedSet

from torch_spyre._inductor.loop_node import LoopMember
from torch_spyre._inductor.propagate_hints import DimHint


_U = [sympy.Symbol(f"u{i}", integer=True, nonnegative=True) for i in range(3)]


def _dep(name):
    """``"x@512"`` is a second dep on ``x`` with a different index."""
    base, _, off = name.partition("@")
    return MemoryDep(base, sympy.Integer(int(off or 0)), (), ())


class _Op:
    """A stub op: a name, reads/writes and an optional ``loop_member``."""

    def __init__(
        self,
        name,
        gid=None,
        counts=None,
        reads=(),
        writes=None,
        advance=None,
        index=None,
        hints=None,
        strict=False,
        device="cpu",
        read_index=None,
    ):
        """``advance`` is the loop variable of each level that the write index
        moves with (``{level: step}``); the op then lists a ``DimHint`` per level.
        ``index`` replaces the write index, ``hints`` keeps only that many hints
        (a variable/depth mismatch), ``strict`` marks the loop-tiling lowering.
        ``read_index`` maps a ``reads`` entry to the index that read uses."""
        self._device = device
        self._name = name
        if gid is not None:
            self.loop_member = LoopMember(
                loop_group_id=tuple(gid),
                loop_count=list(counts),
                loop_tiled_dims=[[] for _ in gid],
                loop_tiled_reduction_dims=[[] for _ in gid],
                strict_loop_vars=strict,
            )
        self._reads = [
            MemoryDep(_dep(r).name, read_index[r], (), ())
            if read_index and r in read_index
            else _dep(r)
            for r in reads
        ]
        self._writes = [_dep(w) for w in (writes if writes is not None else [name])]
        if gid is not None:
            self.dim_hints = [
                DimHint(
                    dim_names=[f"d{i}"],
                    split_count=1,
                    loop_var=_U[i],
                    is_reduction=False,
                    loop_var_range=n,
                )
                for i, n in enumerate(counts)
            ][:hints]
            if advance:
                index = sum((_U[i] * step for i, step in advance.items()), start=0)
            if index is not None:
                first = self._writes[0]
                self._writes[0] = MemoryDep(first.name, index, (), ())

    def get_name(self):
        return self._name

    def get_operation_name(self):
        return self._name

    def get_device(self):
        return torch.device(self._device)

    def get_outputs(self):
        return [self]

    def get_read_writes(self):
        return ReadWrites(
            OrderedSet(self._reads), OrderedSet(self._writes), OrderedSet()
        )

    def __repr__(self):
        return f"_Op({self._name})"
