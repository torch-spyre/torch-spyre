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


"""GraphLowering invariant validation.

Call ``validate_graph(graph, pass_name=...)`` after a compiler pass to
catch consistency violations early. Gated by ``config.validate_graph_invariants``
(``SPYRE_VALIDATE_GRAPH=0`` disables the validator entirely).

Cost splits the checks in two, mirroring the operation-order checks in
``passes.py``:

- The structural checks (INV-1, 2, 3, 4, 6, 7, 10) walk dictionaries and
  lists only. They run after every pass, default-on.
- The read-set checks (INV-5, 8) re-extract every operation's dependencies
  (``get_read_writes()``, sympy index analysis), which is not cheap. They run
  once at the end of the pipeline, default-on, and after every pass only with
  ``config.validate_every_pass`` (``SPYRE_VALIDATE_EVERY_PASS=1``) — the same
  opt-in that governs ``check_operation_order``.

Invariants checked:

- INV-1: Buffer names in ``graph.buffers`` are unique.
- INV-2: Buffers are never removed from ``graph.buffers`` (append-only).
- INV-3: ``name_to_buffer`` is consistent with ``buffers`` and
  ``removed_buffers``. An entry whose name is in ``removed_buffers`` is
  tolerated on purpose: the removed-buffers convention (deadcode elimination,
  ``dedup_constants``, ``propagate_layouts``, ``hbm_pool_planning``,
  ``for_each_tile_lowering``) marks a buffer dead by naming it in
  ``removed_buffers`` while leaving its ``name_to_buffer`` entry in place, so
  such an entry is the graph's normal state, not corruption. What IS a
  violation: an entry whose buffer's name does not match its key, or a live
  buffer (not removed) missing from the dict.
- INV-4: ``name_to_op`` is consistent with ``operations``.
- INV-5: Operations only read from defined buffers (in ``name_to_buffer``,
  ``graph_inputs``, or ``constants``). Deep check.
- INV-6: Graph outputs reference valid buffers.
- INV-7: ``name_to_users`` keys reference defined or removed names.
- INV-8: No live operation reads from a removed buffer. Deep check.
- INV-10: Operation names in ``graph.operations`` are unique.

Planned future work:

- INV-9: Synthetic index bounds checking (validate that ops do not read
  past the end of a tensor).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

from torch._inductor.dependencies import MemoryDep, ReadWrites
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    NoneAsConstantBuffer,
    Operation,
    ShapeAsConstantBuffer,
)

from . import pass_counters
from .errors import InvalidGraphError
from .pass_counters import COUNTERS

logger = logging.getLogger(__name__)

# Private key under which ``pass_utils.op_read_writes`` memoizes an op's
# ``get_read_writes()`` result.
_READ_WRITES_MEMO_KEY = "_ts_cached_read_writes"


def _peek_read_writes(op: Operation) -> ReadWrites:
    """``op``'s read/write set, without filling the ``op_read_writes`` memo.

    Reuses a memoized result when one exists, else computes a fresh one and
    does not store it. The validator runs after every pass, including the
    passes before stickification that edit an op's dependencies in place
    without invalidating the memo (``apply_loop_carries`` repointing a
    collective's ``.inputs``), because the memo is not expected to be filled
    that early. Filling it here would leave those ops with a stale entry and
    change what later passes see, e.g. the LX planner missing a collective
    as an accessor of a loop carry and skipping its post-loop drain.
    """
    cached = getattr(op, "__dict__", {}).get(_READ_WRITES_MEMO_KEY)
    if cached is not None:
        return cached
    return op.get_read_writes()


def _leaf_operations(graph: GraphLowering) -> Iterable[Operation]:
    """Return the leaf operations of the graph, descending into ``LoopNode``s.

    After ``splice_while_loops`` calls ``collapse()``, ``graph.operations``
    contains ``LoopNode`` wrappers that are intentionally not registered in
    ``name_to_op``.  The validator must check the leaf ops inside them, not the
    nodes themselves.
    """
    from .loop_node import all_ops

    return all_ops(graph.operations)


class GraphValidationError(InvalidGraphError):
    """Raised when a GraphLowering invariant is violated.

    Subclasses :class:`~torch_spyre._inductor.errors.InvalidGraphError` so a
    caller can catch every graph-validation failure — the operation-order
    checks in ``passes.py`` raise the base type — as one type.
    """

    def __init__(
        self,
        invariant: str,
        detail: str,
        pass_name: str = "",
        *,
        violations: list[GraphValidationError] | None = None,
    ) -> None:
        prefix = f"[after {pass_name}] " if pass_name else ""
        msg = f"{prefix}GraphLowering validation failed: {invariant}. {detail}"
        super().__init__(msg)
        self.invariant = invariant
        self.detail = detail
        self.pass_name = pass_name
        self.violations: list[GraphValidationError] = violations or []


def _with_hint(error: GraphValidationError, hint: str) -> GraphValidationError:
    """Append ``hint`` to the error's message, for the caller that knows how
    to diagnose the failure (the final check names no pass, so its errors
    say which flag reruns the per-pass checks)."""
    if hint and error.args:
        error.args = (f"{error.args[0]}\n{hint}",)
    return error


def validate_graph(
    graph: GraphLowering,
    *,
    pass_name: str = "",
    prev_buffer_count: int | None = None,
    deep: bool = True,
    hint: str = "",
) -> None:
    """Validate GraphLowering invariants.

    Args:
        graph: The GraphLowering instance to validate.
        pass_name: Name of the pass that just ran (for error messages).
        prev_buffer_count: If provided, the length of ``graph.buffers``
            before the pass ran.  Used by INV-2 to verify that the buffer
            list is append-only.
        deep: Also run the read-set checks (INV-5, INV-8), which re-extract
            every operation's dependencies. Cheap to skip when the caller
            only wants the structural checks; see the module docstring for
            when the pass loop pays for the deep ones.
        hint: Appended to a raised error's message, for call sites whose
            errors name no pass.

    Raises:
        GraphValidationError: If any invariant is violated.
    """
    if not isinstance(graph, GraphLowering):
        return

    violations: list[GraphValidationError] = []
    violations.extend(_check_buffer_name_uniqueness(graph, pass_name))
    if prev_buffer_count is not None:
        violations.extend(
            _check_buffer_list_immutability(graph, prev_buffer_count, pass_name)
        )
    violations.extend(_check_name_to_buffer_consistency(graph, pass_name))
    violations.extend(_check_name_to_op_consistency(graph, pass_name))
    violations.extend(_check_operation_name_uniqueness(graph, pass_name))
    if deep:
        violations.extend(_check_reads_from_defined_buffers(graph, pass_name))
    violations.extend(_check_graph_outputs_valid(graph, pass_name))
    violations.extend(_check_name_to_users_consistency(graph, pass_name))

    if not violations:
        return

    if len(violations) == 1:
        raise _with_hint(violations[0], hint)

    suffix = f" after {pass_name}" if pass_name else ""
    n = len(violations)
    lines = [f"{n} invariant violations detected{suffix}:"]
    for i, v in enumerate(violations, 1):
        lines.append(f"  {i}. {v.invariant}: {v.detail}")
    raise _with_hint(
        GraphValidationError(
            invariant="multiple violations",
            detail="\n".join(lines),
            pass_name=pass_name,
            violations=violations,
        ),
        hint,
    )


# ------------------------------------------------------------------
# INV-1: Buffer name uniqueness
# ------------------------------------------------------------------


def _check_buffer_name_uniqueness(
    graph: GraphLowering, pass_name: str
) -> list[GraphValidationError]:
    violations: list[GraphValidationError] = []
    seen: dict[str, int] = {}
    for i, buf in enumerate(graph.buffers):
        name = buf.get_name()
        if name in seen:
            violations.append(
                GraphValidationError(
                    "INV-1: buffer names must be unique",
                    f"Buffer name {name!r} appears at indices "
                    f"{seen[name]} and {i} in graph.buffers",
                    pass_name,
                )
            )
        seen[name] = i
    return violations


# ------------------------------------------------------------------
# INV-2: Buffer list immutability (append-only)
# ------------------------------------------------------------------


def _check_buffer_list_immutability(
    graph: GraphLowering, prev_count: int, pass_name: str
) -> list[GraphValidationError]:
    violations: list[GraphValidationError] = []
    current_count = len(graph.buffers)
    if current_count < prev_count:
        violations.append(
            GraphValidationError(
                "INV-2: buffers removed from graph.buffers",
                f"graph.buffers had {prev_count} entries before "
                f"{pass_name} but now has {current_count}",
                pass_name,
            )
        )
    return violations


# ------------------------------------------------------------------
# INV-3: name_to_buffer consistency
# ------------------------------------------------------------------


def _check_name_to_buffer_consistency(
    graph: GraphLowering, pass_name: str
) -> list[GraphValidationError]:
    violations: list[GraphValidationError] = []
    removed = graph.removed_buffers

    # Forward check: every name_to_buffer entry must hold a buffer whose
    # get_name() matches the dict key.
    for name, buf in graph.name_to_buffer.items():
        buf_name = buf.get_name()
        if buf_name != name:
            violations.append(
                GraphValidationError(
                    "INV-3: name_to_buffer key does not match buffer name",
                    f"name_to_buffer[{name!r}] holds a buffer whose "
                    f"get_name() returns {buf_name!r}",
                    pass_name,
                )
            )
        if name in removed:
            # Tolerated on purpose: the removed-buffers convention marks a
            # buffer dead by naming it in removed_buffers while leaving its
            # name_to_buffer entry in place (see the module docstring). The
            # debug line is visibility, not a complaint.
            logger.debug(
                "INV-3: name_to_buffer retains entry for removed buffer %r "
                "(after %s) — expected under the removed-buffers convention",
                name,
                pass_name,
            )

    # Reverse check: every live buffer in graph.buffers must have an entry
    # in name_to_buffer.
    for buf in graph.buffers:
        name = buf.get_name()
        if name not in removed and name not in graph.name_to_buffer:
            violations.append(
                GraphValidationError(
                    "INV-3: name_to_buffer missing entry for live buffer",
                    f"Buffer {name!r} is in graph.buffers (not removed) "
                    f"but has no entry in name_to_buffer",
                    pass_name,
                )
            )

    return violations


# ------------------------------------------------------------------
# INV-4: name_to_op consistency
# ------------------------------------------------------------------


def _check_name_to_op_consistency(
    graph: GraphLowering, pass_name: str
) -> list[GraphValidationError]:
    violations: list[GraphValidationError] = []
    for op in _leaf_operations(graph):
        op_name = op.operation_name
        if op_name is None:
            violations.append(
                GraphValidationError(
                    "INV-4: operation has None operation_name",
                    f"Operation {op!r} in graph.operations has operation_name=None",
                    pass_name,
                )
            )
            continue

        if op_name not in graph.name_to_op:
            violations.append(
                GraphValidationError(
                    "INV-4: name_to_op missing entry for live operation",
                    f"Operation {op_name!r} is in graph.operations but "
                    f"has no entry in name_to_op",
                    pass_name,
                )
            )
        elif graph.name_to_op[op_name] is not op:
            violations.append(
                GraphValidationError(
                    "INV-4: name_to_op points to wrong object",
                    f"name_to_op[{op_name!r}] points to a different "
                    f"object than the operation in graph.operations",
                    pass_name,
                )
            )

    return violations


# ------------------------------------------------------------------
# INV-10: Operation name uniqueness
# ------------------------------------------------------------------


def _check_operation_name_uniqueness(
    graph: GraphLowering, pass_name: str
) -> list[GraphValidationError]:
    """Verify that no two operations in graph.operations share a name.

    INV-4 checks that name_to_op entries are correct, but name_to_op is a
    dict — when two ops share a name the second silently overwrites the
    first, so INV-4 sees only the survivor.  This check scans
    graph.operations directly and catches the duplicate that INV-4 misses.
    """
    violations: list[GraphValidationError] = []
    seen: dict[str, int] = {}
    for i, op in enumerate(_leaf_operations(graph)):
        op_name = op.operation_name
        if op_name is None:
            continue
        if op_name in seen:
            violations.append(
                GraphValidationError(
                    "INV-10: operation names must be unique",
                    f"Operation name {op_name!r} appears at indices "
                    f"{seen[op_name]} and {i} in graph.operations",
                    pass_name,
                )
            )
        seen[op_name] = i
    return violations


# ------------------------------------------------------------------
# INV-5 + INV-8: reads from defined / non-removed buffers
# ------------------------------------------------------------------


def _defined_names(graph: GraphLowering) -> set[str]:
    """Build the set of buffer names that an operation may legally read."""
    names = set(graph.name_to_buffer.keys())
    names |= set(graph.graph_inputs.keys())
    names |= set(graph.constants.keys())
    if hasattr(graph, "torchbind_constants"):
        names |= set(graph.torchbind_constants.keys())
    return names


def _check_reads_from_defined_buffers(
    graph: GraphLowering, pass_name: str
) -> list[GraphValidationError]:
    violations: list[GraphValidationError] = []
    defined = _defined_names(graph)
    removed = graph.removed_buffers
    # Operations whose read set could not be extracted, with the failure:
    # (label, exception). Reported below, not silently dropped.
    skipped: list[tuple[str, Exception]] = []

    # The extractions are the check's own work, not the enclosing pass's, so
    # counting is paused meanwhile (as ``_order_violation`` in passes.py does):
    # otherwise the check would be charged to the pass's counter deltas and
    # move the bounds in test_frontend_work_bounds.py.
    with pass_counters.paused():
        for op in _leaf_operations(graph):
            op_label = op.operation_name if op.operation_name is not None else repr(op)
            try:
                rw = _peek_read_writes(op)
            except Exception as e:
                skipped.append((op_label, e))
                continue
            for dep in rw.reads:
                if not isinstance(dep, MemoryDep):
                    continue
                name = dep.name
                if name in removed:
                    violations.append(
                        GraphValidationError(
                            "INV-8: live operation reads from removed buffer",
                            f"Operation {op_label!r} reads buffer "
                            f"{name!r} which is in removed_buffers",
                            pass_name,
                        )
                    )
                elif name not in defined:
                    violations.append(
                        GraphValidationError(
                            "INV-5: operation reads from undefined buffer",
                            f"Operation {op_label!r} reads buffer "
                            f"{name!r} which is not in name_to_buffer, "
                            f"graph_inputs, or constants",
                            pass_name,
                        )
                    )

    if skipped:
        # Bumped outside the pause above, or the paused counter would drop it.
        # A skip hides exactly the corruption this checker exists to find, so
        # it is counted (visible in timing records as a counter) and warned
        # about, never silently tolerated.
        COUNTERS.bump(pass_counters.VALIDATION_READ_WRITES_SKIPPED, len(skipped))
        first_label, first_error = skipped[0]
        logger.warning(
            "validate_graph: skipped the read/write check for %d operation(s) "
            "after %s (get_read_writes failed); first: %r: %s",
            len(skipped),
            pass_name,
            first_label,
            first_error,
        )

    return violations


# ------------------------------------------------------------------
# INV-6: graph outputs reference valid buffers
# ------------------------------------------------------------------


def _check_graph_outputs_valid(
    graph: GraphLowering, pass_name: str
) -> list[GraphValidationError]:
    if not hasattr(graph, "graph_outputs") or graph.graph_outputs is None:
        return []

    violations: list[GraphValidationError] = []
    defined = _defined_names(graph)

    for i, node in enumerate(graph.graph_outputs):
        if isinstance(node, (NoneAsConstantBuffer, ShapeAsConstantBuffer)):
            continue
        name = node.get_name()
        if name not in defined:
            violations.append(
                GraphValidationError(
                    "INV-6: graph output references undefined buffer",
                    f"graph_outputs[{i}] has name {name!r} which is "
                    f"not in name_to_buffer, graph_inputs, or constants",
                    pass_name,
                )
            )

    return violations


# ------------------------------------------------------------------
# INV-7: name_to_users consistency
# ------------------------------------------------------------------


def _check_name_to_users_consistency(
    graph: GraphLowering, pass_name: str
) -> list[GraphValidationError]:
    if not hasattr(graph, "name_to_users"):
        return []
    violations: list[GraphValidationError] = []
    defined = _defined_names(graph) | graph.removed_buffers
    for name in graph.name_to_users:
        if name not in defined:
            violations.append(
                GraphValidationError(
                    "INV-7: name_to_users references undefined name",
                    f"name_to_users contains {name!r} which is not in "
                    f"name_to_buffer, graph_inputs, constants, "
                    f"or removed_buffers",
                    pass_name,
                )
            )
    return violations
