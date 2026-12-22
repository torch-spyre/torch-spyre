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

"""What a solved graph cost, for a reader: the objective's symbols as the plan
fixes them, and the dump record of one solve (``config.dump_cost_expr_file``)."""

from collections.abc import Mapping, Sequence
from typing import Any

import sympy
from torch._inductor.graph import GraphLowering

from torch_spyre._inductor import config
from torch_spyre._inductor.dump_common import emit_json_line, origin_op_name
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.loop_node import flat_view
from torch_spyre._inductor.optimizer import cost
from torch_spyre._inductor.optimizer.cost import relayout_charge
from torch_spyre._inductor.optimizer.graph import GraphNode
from torch_spyre._inductor.optimizer.pricing import COST_PARAMS
from torch_spyre._inductor.optimizer.steps import Relayout
from torch_spyre._inductor.optimizer.symbols import Sym

logger = get_inductor_logger("optimizer.cost_record")


def solved_bindings(buffers: Sequence[GraphNode]) -> dict:
    """The objective's symbols as the solved plan fixes them: ``is_lx`` is 1
    for a placed buffer and 0 for a spilled one; a core-division buffer with a
    chosen division binds its ``division`` index and each per-axis split
    symbol to that division's split (1 for an axis it does not split), and
    each tile-count symbol to that division's tile count (1 for an axis it
    does not tile), and each padding symbol to that division's padding. The
    same reading the annealer applies to a candidate plan."""
    bindings: dict = {}
    for buf in buffers:
        bindings[Sym.is_lx(buf.name)] = 1 if buf.memory_block.address is not None else 0
        chosen = buf.chosen_division
        divisions = buf.core_divisions
        if chosen is None or not divisions or not 0 <= chosen < len(divisions):
            continue
        bindings[Sym.division(buf.name)] = chosen
        splits = divisions[chosen].splits
        for key, sym in Sym.core_divs(buf).items():
            bindings[sym] = splits.get(key, 1)
        tiling = divisions[chosen].tiling
        for key, sym in Sym.tile_counts(buf).items():
            bindings[sym] = tiling.count_for(key)
        for dim, sym in Sym.paddings(buf).items():
            bindings[sym] = buf.padding(dim, tiling)
    return bindings


def _evaluate(expr: sympy.Expr, bindings: dict) -> float | None:
    try:
        return float(sympy.sympify(expr).xreplace(bindings).evalf())
    except (TypeError, ValueError, AttributeError):
        return None


def cost_expr_record(
    cost_expr: sympy.Expr,
    bundle_terms: Sequence[tuple[list[str], sympy.Expr]],
    buffers: Sequence[GraphNode],
    params: object = None,
    off_expression_ns: Mapping[str, float] | None = None,
    score_ns: float | None = None,
    *,
    context: dict | None = None,
    core_tiebreak: sympy.Expr | None = None,
    tile_tiebreak: sympy.Expr | None = None,
) -> dict:
    """One dump record for a solved co-optimized graph: the objective's
    per-bundle terms and relayout charges as ``sympy.srepr`` strings (lossless,
    ``parse_expr`` restores them), the solved symbol bindings, and every term
    evaluated under them. ``buffers`` are the solver's returned buffers;
    ``buffers`` names (the graph's stores) are what a reader joins on.

    ``objective_ns`` is ``cost_expr`` alone. ``off_expression_ns`` is what the
    engine adds outside it for this plan (the family's ``off_expression_ns``),
    and ``score_ns`` the total the engine minimized (its ``score_ns``),
    ``objective_ns`` for an engine that minimizes ``cost_expr`` itself.

    ``divisions`` carries each buffer's candidate core counts, the one chosen,
    its producers, its residency ``reason`` when one kept it out of LX, and the
    division pairs the residency gate admitted on each incoming edge -- the
    alternatives a decision was made over, which the objective alone cannot
    show. ``priced_relayouts`` adds the alternatives per edge, the copies that
    were available and not taken, which ``relayout_terms`` (the ones that fired)
    cannot show.

    ``core_tiebreak`` is the allocator's idle-core term, already part of
    ``cost_expr``: not a latency, so it is recorded apart from the bundles, and
    ``objective_ns`` exceeds the bundle and relayout terms by its value.
    ``tile_tiebreak`` is its two tiling terms (extra tiles, then the tiling
    first on the menu), recorded the same way.

    ``context`` is whatever the caller knows and this function cannot see -- the
    environment the plan was made in, and how the solve went -- so a reader gets
    one self-describing record per solve rather than a set of numbers whose
    meaning depends on flags nobody wrote down. Its keys may not collide with
    the record's own."""
    import dataclasses

    bindings = solved_bindings(buffers)
    copies = [b for b in buffers if isinstance(b, Relayout)]
    bundles = [
        {
            "ops": list(names),
            "expr": sympy.srepr(sympy.sympify(term)),
            "value_ns": _evaluate(term, bindings),
        }
        for names, term in bundle_terms
    ]
    relayout_terms = [
        {
            "copy": copy.name,
            "source": copy.relayout_parent,
            "expr": sympy.srepr(relayout_charge(copy)),
            "value_ns": _evaluate(relayout_charge(copy), bindings),
            "resident": copy.memory_block.address is not None,
        }
        for copy in copies
    ]
    # The relayouts that were PRICED, as opposed to the ones that fired. A
    # candidate the solver did not take is an alternative it declined, and
    # without them a reader cannot tell "relayout was never on the table" from
    # "relayout was available and lost". Keyed by consumer, like ``divisions``,
    # and already bounded by ``lx_solver_relayout_groups_per_edge``.
    priced_relayouts: dict = {}
    for b in buffers:
        if isinstance(b, Relayout):
            continue  # excluded as from ``divisions``: a copy is not a consumer
        by_parent = {
            read.parent.name: [
                {
                    "source_division": c.source_division,
                    "consumer_division": c.consumer_division,
                    "group": c.group,
                    "cost_ns": c.cost_ns,
                }
                for c in read.relayouts
            ]
            for read in b.parents()
            if read.relayouts
        }
        if by_parent:
            priced_relayouts[b.name] = by_parent
    objective_ns = _evaluate(cost_expr, bindings)
    record = {
        "buffers": [b.name for b in buffers if not isinstance(b, Relayout)],
        # Buffer sizes in bytes: with the names, a key that tells kernels apart
        # even though every kernel numbers its buffers from buf0.
        "buffer_sizes": {
            b.name: b.memory_block.size for b in buffers if not isinstance(b, Relayout)
        },
        "params": dataclasses.asdict(params)
        if params is not None
        and dataclasses.is_dataclass(params)
        and not isinstance(params, type)
        else {},
        "bundles": bundles,
        "relayout_terms": relayout_terms,
        "core_tiebreak": None
        if core_tiebreak is None
        else {
            "expr": sympy.srepr(sympy.sympify(core_tiebreak)),
            "value_ns": _evaluate(core_tiebreak, bindings),
        },
        "tile_tiebreak": None
        if tile_tiebreak is None
        else {
            "expr": sympy.srepr(sympy.sympify(tile_tiebreak)),
            "value_ns": _evaluate(tile_tiebreak, bindings),
        },
        "priced_relayouts": priced_relayouts,
        # Reading why a division was chosen needs the alternatives it was
        # chosen over: per buffer the core count and split shape of every
        # candidate, the index the solver took, and the ``(parent, consumer)``
        # index pairs the residency gate admitted on each incoming edge. Pairs
        # are stored as INDICES into the two buffers' ``cores`` lists, so a
        # reader can render them as core counts without the record repeating
        # the divisions. Keyed by the CONSUMER, whose ``parents()`` edges carry
        # the ``division_pairs``. A parent with an EMPTY pair list
        # divides no way this buffer can read locally; a parent absent from
        # ``matches`` altogether was refused an edge outright, which is the
        # louder of the two signals (issue #4655 was of that kind). Relayout copies are excluded, as
        # they are from ``buffers``: a large graph has thousands of them and
        # each carries a single division.
        "divisions": {
            b.name: {
                "cores": [cd.cores_used for cd in b.core_divisions],
                "labels": [cd.label for cd in b.core_divisions],
                "chosen": b.chosen_division,
                "parents": [edge.parent.name for edge in b.parents()],
                # Why this buffer never reached the solver, in the allocator's
                # own words ("op not allowed", "partial/offset read"). None
                # means it DID reach the solver, and ``bindings`` says what the
                # solve then decided -- three outcomes a reader must not
                # conflate: excluded, weighed and declined, or resident.
                "reason": b.memory_block.residency_reason,
                "matches": {
                    edge.parent.name: [list(pair) for pair in edge.division_pairs]
                    for edge in b.parents()
                    if edge.division_pairs is not None
                },
            }
            for b in buffers
            if not isinstance(b, Relayout) and b.core_divisions
        },
        "bindings": {str(k): v for k, v in bindings.items()},
        "objective_ns": objective_ns,
        "off_expression_ns": dict(off_expression_ns or {}),
        "score_ns": objective_ns if score_ns is None else score_ns,
    }
    # Additive only: context describes the record, it does not get to redefine
    # it. Without this a caller key named `bundles` would replace the terms.
    clashes = set(context or ()) & set(record)
    assert not clashes, f"context may not override record keys: {sorted(clashes)}"
    record.update(context or {})
    # A term that would not evaluate under the solved bindings reads in the JSON
    # exactly like one deliberately left unpriced. The difference matters: the
    # second is normal, the first means the objective and the bindings have
    # drifted apart -- a cost-model change introducing a symbol no engine binds,
    # say. Say so once, where the CP-SAT path already logs "cannot linearize".
    unpriced = sum(
        1 for entry in (*bundles, *relayout_terms) if entry["value_ns"] is None
    )
    if unpriced or objective_ns is None:
        logger.warning(
            "cost dump: %d of %d terms did not evaluate under the solved "
            "bindings%s; objective and bindings may have drifted",
            unpriced,
            len(bundles) + len(relayout_terms),
            "" if objective_ns is not None else " (whole objective too)",
        )
    return record


def dump_solve(
    engine: Any, result: Sequence[GraphNode], lowering: GraphLowering
) -> None:
    """Append the record of ``engine``'s solve, which returned ``result``, to
    ``config.dump_cost_expr_file``: the objective as solved, with its terms, the
    chosen symbol values and the evaluated prices, for the summarize-sdsc skill."""
    # No graph identity: the kernel name and directory hash are
    # assigned at codegen, and `get_output_names()` is empty here. A
    # reader pairs records to kernels by position -- they are appended
    # in solve order -- so a counter would add only process-global state.
    #
    # Ops are named twice because the numeric cost dump names them
    # twice: `op_names` matches its block heading and is what a human
    # reads, `op_ids` matches its `output opN` line and is unique, so it
    # is the key that joins the two dumps.
    op_names, op_ids = {}, {}
    for op in flat_view(lowering.operations):
        # All three names or none: a half-written pair would leave the
        # two maps disagreeing about which ops exist.
        try:
            named = (op.get_name(), origin_op_name(op), op.get_operation_name())
        except Exception:  # pragma: no cover - naming is best-effort
            continue
        op_names[named[0]], op_ids[named[0]] = named[1], named[2]
    graph = engine.graph
    context = {
        "op_names": op_names,
        "op_ids": op_ids,
        "env": {
            # Per SOLVE, not per run: the head-major attention path
            # caps it for its own compile and leaves the rest at 32.
            "sencores": config.sencores,
            "lx_capacity": graph.capacity,
            "solver": type(engine).__name__,
            # The joint flow, named as the dump always named it.
            "allocator": "CoOptimizingAllocator",
        },
        "solve": dict(getattr(engine, "last_solve_stats", {}) or {}),
    }
    emit_json_line(
        config.dump_cost_expr_file,
        cost_expr_record(
            engine.cost_expr,
            cost.bundle_terms(graph),
            result,
            COST_PARAMS,
            engine.off_expression_ns(),
            engine.score_ns(),
            context=context,
            core_tiebreak=cost.core_tiebreak(graph),
            tile_tiebreak=cost.tile_tiebreak(graph),
        ),
    )
