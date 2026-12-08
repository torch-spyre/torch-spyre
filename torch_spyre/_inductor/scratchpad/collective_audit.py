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

"""When does an all-reduce's operand stop being the graph's buffer of that name?

spyre-inference#1942. The scratchpad allocator repoints an in-place all-reduce
at an HBM drain whose layout is copied from ``graph.get_buffer(name)``. If the
all-reduce's operand is a different object with that name (a stale copy left by
an earlier edit), the two layouts can differ and the drain is rejected.

:func:`checkpoint` records, read-only, what every all-reduce's operand resolves
to at a named point in compilation. :func:`report_lines` says at which point
the operand first stopped being the graph's buffer, and :func:`dump_graph`
writes the ops a reproducer needs. Nothing here changes the graph, and nothing
here raises: a diagnostic that fails records its own failure instead.
"""

import json
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any

from torch._inductor.graph import GraphLowering
from torch._inductor.ir import Buffer, Operation

from torch_spyre._inductor.ir import AllReduceKernel, WaitKernel
from torch_spyre._inductor.loop_node import all_ops

_ATTR = "_spyre_collective_audit"
# Entries are kept only when the operands' state changes, so this bounds the
# history of an unusually long graph rather than a normal one.
_HISTORY_LIMIT = 64


@dataclass
class _Audit:
    checkpoints: int = 0
    first_broken: str | None = None
    last_rows: list[str] = field(default_factory=list)
    history: list[str] = field(default_factory=list)


def origins_text(node: Any) -> str:
    """The FX node names an IR node came from, sorted."""
    origins = getattr(node, "origins", None) or ()
    return str(sorted(getattr(origin, "name", str(origin)) for origin in origins))


def layout_signature(layout: Any) -> str:
    """Every field the drain's addressing check compares, in one line."""
    size = getattr(layout, "size", None)
    stride = getattr(layout, "stride", None)
    return (
        f"dtype={getattr(layout, 'dtype', None)} "
        f"size={list(size) if size is not None else None} "
        f"stride={list(stride) if stride is not None else None} "
        f"offset={getattr(layout, 'offset', None)} "
        f"device_layout={getattr(layout, 'device_layout', None)}"
    )


def operand_buffer(op: Operation) -> Buffer | None:
    """The buffer under an all-reduce's one operand, or ``None`` for a view."""
    inputs = getattr(op, "inputs", None)
    node = inputs[0] if inputs else None
    while node is not None and not isinstance(node, Buffer):
        node = getattr(node, "data", None)
    return node


def is_scheduled(graph: GraphLowering, node: Any) -> bool:
    """Whether ``node`` itself (not just its name) is an op of the graph."""
    return any(op is node for op in all_ops(graph.operations))


def _rows(graph: GraphLowering) -> tuple[list[str], list[str]]:
    rows: list[str] = []
    broken: list[str] = []
    for op in all_ops(graph.operations):
        if not isinstance(op, AllReduceKernel):
            continue
        node = operand_buffer(op)
        if node is None:
            rows.append(f"{op.get_name()} reads a view")
            continue
        name = node.get_name()
        graph_buffer = graph.try_get_buffer(name)
        if graph_buffer is node:
            rows.append(
                f"{op.get_name()} -> {name}: the graph's buffer, "
                f"{layout_signature(node.get_layout())}"
            )
            continue
        row = (
            f"{op.get_name()} -> {name}: NOT the graph's buffer "
            f"(operand {layout_signature(node.get_layout())}, "
            f"origins {origins_text(node)}, scheduled {is_scheduled(graph, node)}; "
            f"graph's "
            + (
                "missing"
                if graph_buffer is None
                else f"{layout_signature(graph_buffer.get_layout())}, "
                f"origins {origins_text(graph_buffer)}"
            )
            + ")"
        )
        rows.append(row)
        broken.append(row)
    return rows, broken


def checkpoint(graph: GraphLowering, label: str) -> None:
    """Record what each all-reduce's operand resolves to at ``label``."""
    try:
        rows, broken = _rows(graph)
        if not rows and _ATTR not in graph.__dict__:
            return  # no all-reduce has been seen in this graph
        audit = graph.__dict__.setdefault(_ATTR, _Audit())
        audit.checkpoints += 1
        if rows != audit.last_rows:
            audit.history.append(f"{label}: {rows}")
            del audit.history[:-_HISTORY_LIMIT]
            audit.last_rows = rows
        if broken and audit.first_broken is None:
            audit.first_broken = f"{label}: {broken}"
    except Exception as exc:  # noqa: BLE001 - diagnostics must never raise
        try:
            audit = graph.__dict__.setdefault(_ATTR, _Audit())
            audit.history.append(
                f"{label}: <audit failed: {type(exc).__name__}: {exc}>"
            )
            del audit.history[:-_HISTORY_LIMIT]
        except Exception:  # noqa: BLE001
            pass


def report_lines(graph: Any) -> list[str]:
    """What the checkpoints saw, for the rejected drain's report."""
    audit = getattr(graph, "__dict__", {}).get(_ATTR)
    if audit is None:
        return ["collective operand audit: no checkpoint saw an all-reduce"]
    return [
        f"collective operand audit ({audit.checkpoints} checkpoints):",
        "  first broken at: "
        + (
            audit.first_broken
            or "not at any checkpoint (so after the last one: see the edit trail)"
        ),
        "  changes (oldest first):",
        *(f"    {entry}" for entry in audit.history),
    ]


def _operand_text(graph: Any, op: Operation) -> str | None:
    """A collective's or wait's operand: its name and whether it is the graph's."""
    if not isinstance(op, (AllReduceKernel, WaitKernel)):
        return None
    node = operand_buffer(op)
    if node is None:
        return "a view"
    name = node.get_name()
    return f"{name} (the graph's buffer: {graph.try_get_buffer(name) is node})"


def _op_record(graph: Any, op: Operation) -> dict[str, Any]:
    record: dict[str, Any] = {"name": None, "type": type(op).__name__}
    for key, build in (
        ("name", lambda: op.get_name()),
        ("layout", lambda: layout_signature(op.get_layout())),
        ("reads", lambda: sorted(op.get_read_names())),
        ("operand", lambda: _operand_text(graph, op)),
        ("origins", lambda: origins_text(op)),
    ):
        try:
            record[key] = build()
        except Exception as exc:  # noqa: BLE001 - diagnostics must never raise
            record[key] = f"<unavailable: {type(exc).__name__}>"
    return record


def dump_graph(graph: Any, stem: str, extra: dict[str, Any]) -> str:
    """Write every op (name, type, layout, reads, origins) to a JSON file.

    Returns the path, or why the file could not be written.
    """
    try:
        path = os.path.join(
            tempfile.gettempdir(), f"spyre_drain_reject_{os.getpid()}_{stem}.json"
        )
        payload = {
            **extra,
            "audit": report_lines(graph),
            "operations": [_op_record(graph, op) for op in all_ops(graph.operations)],
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=1, default=str)
        return path
    except Exception as exc:  # noqa: BLE001 - diagnostics must never raise
        return f"<not written: {type(exc).__name__}: {exc}>"
