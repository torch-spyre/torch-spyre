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


import abc
import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import sympy

from .logging_utils import get_inductor_logger

from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    InputBuffer,
    StorageBox,
    TensorBox,
)
from torch._inductor.virtualized import V
from torch_spyre._C import (
    ElementArrangement,
    SpyreTensorLayout,
    get_device_size_in_bytes,
)
from .constants import (
    RESTICKIFY_DEVICE_DTYPE_COST_WEIGHT,
    RESTICKIFY_SUPPORTED_DEVICE_DTYPES,
    STAGGERED_EAS,
)
from .loop_node import all_ops
from .pass_utils import (
    compute_restickify_needed,
    compute_size1_restickify_target,
    device_coordinates,
    host_coordinates,
)

INF = math.inf
# Added to a restickify of a staggered input that compute_restickify_needed
# refuses, so that the planner takes one only where every other plan is
# infeasible. Such a restickify needs a shuffle to STANDARD first, which the byte
# cost does not count, and a plan built around it can be slower than the one it
# displaces. The constant exceeds the byte cost of any whole graph, yet leaves
# those costs resolvable when two plans both pay it.
# TODO(#7231): price the shuffle instead, so the planner can weigh it.
STAGGERED_RESTICKIFY_COST = 1e15

logger = get_inductor_logger("optimize_restickify")


def _weighted_device_bytes(stl: "SpyreTensorLayout") -> float:
    """Device size of ``stl`` in bytes, weighted by its device dtype
    (RESTICKIFY_DEVICE_DTYPE_COST_WEIGHT)."""
    return float(
        get_device_size_in_bytes(stl)
        * RESTICKIFY_DEVICE_DTYPE_COST_WEIGHT[stl.device_dtype]
    )


class EdgeCostMap:
    """Lazy cost table mapping (in_stl, out_stl) -> restick cost for one op input.

    target_dep is the dep whose host layout drives the output target passed to
    compute_restickify_needed. Entries are computed on demand and cached.
    """

    def __init__(
        self,
        dep: "MemoryDep",
        in_layouts: list,
        target_dep: "MemoryDep",
        op,
        forbidden_stick_sym: "sympy.Symbol | None" = None,
    ):
        self.dep = dep
        self._op = op
        self._in_layouts = in_layouts
        self._target_dep = target_dep
        self._dep_layout = V.graph.get_buffer(dep.name).get_layout()
        self._forbidden_stick_sym = forbidden_stick_sym

        # _cost and _layout are parallel maps.
        # _cost stores the cost for a given in/target layout pair
        # _layout stores the target STL for the restickify, or None if no restickify is needed
        self._cost: defaultdict[SpyreTensorLayout, dict[SpyreTensorLayout, float]] = (
            defaultdict(dict)
        )
        self._layout: defaultdict[SpyreTensorLayout, dict[SpyreTensorLayout, Any]] = (
            defaultdict(dict)
        )

    # Sentinel stored in _layout when a restickify is needed but infeasible.
    # Distinct from None ("compatible, no restickify needed") so finalize_layouts
    # can raise instead of silently skipping.
    INFEASIBLE: "SpyreTensorLayout" = object()  # type: ignore[assignment]

    def _size1_target_pairs_with_synthetic_output(
        self,
        in_stl: "SpyreTensorLayout",
        tgt: "SpyreTensorLayout",
        target_stl: "SpyreTensorLayout",
    ) -> bool:
        """Whether restickify ``in_stl`` to ``tgt`` may feed an output laid out as ``target_stl``.

        A restickify target whose stick has no variable (a size-1 stick, one
        element per stick) is only valid for an op whose output stick is
        synthetic too, as topk's and prod's are when the stick var is reduced.
        Paired with an output whose stick is a real dim it compiles but reads the
        padded buffer in the wrong order: rows after the first (and, for a view,
        the first as well) return wrong data (#5850). ``_topk_layouts`` and
        ``_reduction_layouts`` never offer that pairing as a candidate, and this
        check keeps a later change to a candidate set or to the target
        construction from introducing it: such an edge is infeasible, not
        trusted.

        A size-1 target is built STANDARD. A restickify moves each element as if
        its stick were in STANDARD order, so a staggered ``in_stl`` (DL16_TO_FP32,
        e.g. an fp16 -> fp32 cast on device) is shuffled back to STANDARD first
        (``_mark_mismatched_ea``, ``restickify_requires_STANDARD``). The stagger
        is not dropped, so a staggered input is feasible here too (#5856).
        """
        tgt_stick = device_coordinates(tgt, self.dep, None)[-1]
        if tgt_stick.free_symbols:
            return True
        out_stick = device_coordinates(target_stl, self._target_dep, None)[-1]
        return not out_stick.free_symbols

    def _compute_and_cache_cost(
        self, in_stl: "SpyreTensorLayout", target_stl: "SpyreTensorLayout"
    ) -> None:
        """Populate _cost and _layout for (in_stl, target_stl).

        Cost is 0 if stick-compatible, the larger of the input and restickify-target
        device sizes in bytes, each weighted by its device dtype
        (RESTICKIFY_DEVICE_DTYPE_COST_WEIGHT; 32-bit formats cost 2x fp16 per byte)
        if restickifiable, plus STAGGERED_RESTICKIFY_COST for a staggered input
        compute_restickify_needed refuses,
        or INF if infeasible.
        _layout stores:
          None               — compatible, no restickify needed
          INFEASIBLE         — restickify needed but compute_restickify_target_layout returned None
          SpyreTensorLayout  — feasible restickify target layout
        """
        needed, tgt = compute_restickify_needed(
            in_stl, self._dep_layout, self.dep, target_stl, self._target_dep, self._op
        )
        # A restickify moves each element as if its stick were in STANDARD order,
        # so compute_restickify_needed refuses most staggered inputs. Such an input
        # can still be restickified: insert_ea_shuffle shuffles it back to STANDARD
        # first (restickify_requires_STANDARD), so the edge is planned as the
        # STANDARD layout of the same shape, at the last-resort cost.
        last_resort = (
            needed and tgt is None and in_stl.element_arrangement in STAGGERED_EAS
        )
        if last_resort:
            needed, tgt = compute_restickify_needed(
                in_stl.with_element_arrangement(ElementArrangement.STANDARD),
                self._dep_layout,
                self.dep,
                target_stl,
                self._target_dep,
                self._op,
            )
        if not needed and self._forbidden_stick_sym is not None:
            stick_expr = device_coordinates(in_stl, self.dep, None)[-1]
            if self._forbidden_stick_sym in stick_expr.free_symbols:
                # Input stick contains a forbidden symbol (e.g. topk reduction
                # var): invalid even though stick_compatible accepted it, because
                # the output stick is synthetic (zero) and carries no input var.
                # Restickify the input onto a size-1 dim to move the var off the
                # stick. tgt must either move the stick off the forbidden symbol
                # or stay None, which is INFEASIBLE below; a target whose stick
                # still carries the symbol is rejected rather than trusted.
                needed = True
                if in_stl.device_dtype in RESTICKIFY_SUPPORTED_DEVICE_DTYPES:
                    tgt = compute_size1_restickify_target(
                        in_stl, self._dep_layout, self.dep, self._op
                    )
                    if (
                        tgt is not None
                        and self._forbidden_stick_sym
                        in device_coordinates(tgt, self.dep, None)[-1].free_symbols
                    ):
                        tgt = None
        if (
            needed
            and tgt is not None
            and self._forbidden_stick_sym is not None
            and not self._size1_target_pairs_with_synthetic_output(
                in_stl, tgt, target_stl
            )
        ):
            tgt = None
        if not needed:
            cost = 0.0
            self._layout[in_stl][target_stl] = None
        elif tgt is None:
            cost = INF  # infeasible restickify
            self._layout[in_stl][target_stl] = EdgeCostMap.INFEASIBLE
        else:
            # A restickify reads the input and writes the target, so the larger of
            # the two bounds its cost: a padded target costs more than its input.
            cost = max(_weighted_device_bytes(in_stl), _weighted_device_bytes(tgt))
            if last_resort:
                cost += STAGGERED_RESTICKIFY_COST
            self._layout[in_stl][target_stl] = tgt
        self._cost[in_stl][target_stl] = cost

    def cost(
        self, in_stl: "SpyreTensorLayout", target_stl: "SpyreTensorLayout"
    ) -> float:
        """Return the restick cost for (in_stl, target_stl), computing it on first access."""
        if target_stl not in self._cost[in_stl]:
            self._compute_and_cache_cost(in_stl, target_stl)
        return self._cost[in_stl][target_stl]

    def layout(
        self, in_stl: "SpyreTensorLayout", target_stl: "SpyreTensorLayout"
    ) -> "SpyreTensorLayout | None":
        """Return target STL for restickifying in_stl to be compatible with target_stl.

        Returns:
          None               — compatible, no restickify needed
          INFEASIBLE         — restickify needed but infeasible (caller must handle)
          SpyreTensorLayout  — the target layout for the restickify op
        """
        if target_stl not in self._cost[in_stl]:
            self._compute_and_cache_cost(in_stl, target_stl)
        return self._layout[in_stl][target_stl]


class RestickNodeCost(abc.ABC):
    """Abstract base for per-op restick cost functions.

    Subclasses encode the stick-compatibility rules for a specific op type and
    compute the total restick cost given each input's committed layout and a
    candidate output layout key.
    """

    def __init__(self, edge_costs):
        self.edge_costs = edge_costs

    @abc.abstractmethod
    def cost(
        self, in_layouts: "dict[str, SpyreTensorLayout]", out_stl: "SpyreTensorLayout"
    ) -> float: ...

    @abc.abstractmethod
    def required_input_stls(
        self, out_stl: "SpyreTensorLayout"
    ) -> "list[tuple[EdgeCostMap, SpyreTensorLayout]]":
        """Return (edge_cost, required_input_stl) pairs for finalize_layouts to schedule restickifies."""
        ...

    @abc.abstractmethod
    def min_input_cost(
        self, dep_name: str, in_stl: "SpyreTensorLayout", out_stl: "SpyreTensorLayout"
    ) -> float:
        """Cost contribution from input dep_name (with in_stl) toward output candidate out_stl.

        Used by the backward DP, which knows one input's STL at a time but not the others.
        Returns INF if out_stl is infeasible — either this input can't be restickified,
        or some other input has no feasible STL for out_stl.
        """
        ...

    def first_blocking_edge(self, out_stl: "SpyreTensorLayout") -> "EdgeCostMap | None":
        """Return the first EdgeCostMap that has at least one input STL with infinite cost against out_stl.

        Only the first blocking edge is returned. For ops with multiple inputs, additional
        blocking edges are not reported.
        """
        for ec in self.edge_costs:
            if any(ec.cost(in_stl, out_stl) == INF for in_stl in ec._in_layouts):
                return ec
        return None


class AllSameNode(RestickNodeCost):
    """Cost node for ops that require all inputs and outputs to share the same stick layout.

    Accepts multiple output deps via out_deps (e.g. mutation ops where two ops
    write the same buffer). Restickify may only be inserted on input edges;
    co-output edges enforce layout equality but never trigger restickify insertion.
    """

    @classmethod
    def from_args(
        cls,
        args,
        out_layouts,
        out_deps,
        op,
        forbidden_stick_sym: "sympy.Symbol | None" = None,
    ):
        """Build an AllSameNode from input PropArgs and output dep(s).

        out_deps is either a single MemoryDep (normal ops) or a list whose first
        entry is the primary output dep and whose remaining entries are co-output
        MemoryDeps (e.g. the shared mutation buffer in copy_forced). Co-output deps
        must agree on the same layout but are not eligible for restickify insertion.

        forbidden_stick_sym: if set, any input whose stick expression contains this
        symbol is treated as incompatible regardless of stick_compatible() — the
        optimizer is forced to restickify or pick a different layout.
        """
        assert out_layouts, "AllSameNode.from_args: out_layouts is empty"
        if not isinstance(out_deps, list):
            out_deps = [out_deps]
        out_dep = out_deps[0]  # reference output dep for stick-compatibility checks
        co_output_deps = out_deps[1:]
        input_edge_costs = [
            EdgeCostMap(arg.dep, arg.layouts, out_dep, op, forbidden_stick_sym)
            for arg in args
        ]
        output_edge_costs = [
            EdgeCostMap(
                dep,
                # Always non-empty: SpyreEmptyFallback.layouts is set by the
                # SpyreEmptyFallback branch in propagate_layouts before any
                # mutation writer is processed (topo order guarantee). An empty
                # list here would cause min_input_cost to return INF for all
                # beam states with no useful error message.
                getattr(V.graph.get_buffer(dep.name), "layouts", []),
                out_dep,
                op,
            )
            for dep in co_output_deps
        ]
        return cls(input_edge_costs, output_edge_costs)

    def __init__(self, input_edge_costs: list, output_edge_costs: "list | None" = None):
        super().__init__(input_edge_costs + (output_edge_costs or []))
        self._input_edge_costs = input_edge_costs
        self._output_edge_costs = output_edge_costs or []

    def cost(
        self, in_layouts: "dict[str, SpyreTensorLayout]", out_stl: "SpyreTensorLayout"
    ) -> float:
        input_cost = sum(
            ec.cost(in_layouts[ec.dep.name], out_stl) for ec in self._input_edge_costs
        )
        if input_cost >= INF:
            return INF
        # Co-output edges: the shared buffer must have the exact same STL as this op's
        # output. Any mismatch means two mutation ops write the same buffer with different
        # layouts, which is always wrong — cost INF, not a restickify.
        for ec in self._output_edge_costs:
            lk = in_layouts.get(ec.dep.name)
            if lk is not None and lk != out_stl:
                return INF
        return input_cost

    def required_input_stls(self, out_stl):
        return [(ec, out_stl) for ec in self._input_edge_costs]

    def min_input_cost(self, dep_name, in_stl, out_stl):
        # next() takes the first match; if dep_name appears twice (x+x), both edges
        # are identical so the cost is the same either way.
        # Co-output deps are not in _input_edge_costs; the DP may call us with one
        # when it walks edge_costs, which includes co-output entries. Cost is 0: the
        # co-output layout constraint is enforced in cost(), not here.
        ec = next((e for e in self._input_edge_costs if e.dep.name == dep_name), None)
        if ec is None:
            return 0.0
        edge_c = ec.cost(in_stl, out_stl)
        if edge_c == INF:
            return INF
        other_ok = all(
            any(e.cost(other_c, out_stl) < INF for other_c in e._in_layouts)
            for e in self._input_edge_costs
            if e.dep.name != dep_name
        )
        return edge_c if other_ok else INF


class FixedInOutNode(RestickNodeCost):
    """Cost node for ops whose input and output stick compatibility is fixed by the op (eg, matmul)."""

    def __init__(
        self,
        edge_costs,
        required_out_stl: "SpyreTensorLayout",
        required_in_stls: "list[SpyreTensorLayout]",
        out_dep: "MemoryDep",
    ):
        super().__init__(edge_costs)
        self.required_out_stl = required_out_stl
        # Parallel to edge_costs by construction in from_args (both built from the
        # same zip over args/req_stls). strict=True in min_input_cost asserts this.
        self.required_in_stls = required_in_stls
        self._out_dep = out_dep
        self._out_host = V.graph.get_buffer(out_dep.name).get_layout()

    @classmethod
    def from_args(cls, args, out_stl, req_stls, op, out_dep):
        assert req_stls, "FixedInOutNode.from_args: req_stls is empty"
        edge_costs = [
            EdgeCostMap(arg.dep, arg.layouts, arg.dep, op)
            for arg, req in zip(args, req_stls)
        ]
        return cls(
            edge_costs,
            required_out_stl=out_stl,
            required_in_stls=req_stls,
            out_dep=out_dep,
        )

    def _out_stick_compatible(self, out_stl: "SpyreTensorLayout") -> bool:
        """True if out_stl is stick-compatible with required_out_stl."""
        if out_stl == self.required_out_stl:
            return True
        needed, _ = compute_restickify_needed(
            self.required_out_stl,
            self._out_host,
            self._out_dep,
            out_stl,
            self._out_dep,
            None,
        )
        return not needed

    def cost(
        self, in_layouts: "dict[str, SpyreTensorLayout]", out_stl: "SpyreTensorLayout"
    ) -> float:
        if not self._out_stick_compatible(out_stl):
            return INF
        return sum(
            ec.cost(in_layouts[ec.dep.name], rk)
            for ec, rk in zip(self.edge_costs, self.required_in_stls)
        )

    def required_input_stls(self, out_stl):
        return list(zip(self.edge_costs, self.required_in_stls))

    def min_input_cost(self, dep_name, in_stl, out_stl):
        if not self._out_stick_compatible(out_stl):
            return INF
        matching = [
            (ec, req)
            for ec, req in zip(self.edge_costs, self.required_in_stls, strict=True)
            if ec.dep.name == dep_name
        ]
        if not matching:
            return INF
        costs = [ec.cost(in_stl, req) for ec, req in matching]
        if any(c == INF for c in costs):
            return INF
        other_ok = all(
            any(e.cost(other_c, req) < INF for other_c in e._in_layouts)
            for e, req in zip(self.edge_costs, self.required_in_stls, strict=True)
            if e.dep.name != dep_name
        )
        return sum(costs) if other_ok else INF


class AnyInNode(RestickNodeCost):
    """Cost node for ops that accept any input layout and produce a fixed output layout.

    Eg, aten.clone.default: the clone become a restickify when sticks are incompatible
    so no restickify is ever needed before it.
    """

    @classmethod
    def from_args(cls):
        return cls(edge_costs=[])

    def cost(
        self, in_layouts: "dict[str, SpyreTensorLayout]", out_stl: "SpyreTensorLayout"
    ) -> float:
        return 0.0

    def required_input_stls(self, out_stl):
        return []

    def min_input_cost(self, dep_name, in_stl, out_stl):
        return 0.0


def _stick_incompatibility_reason(
    in_stick: "sympy.Expr",
    out_stick: "sympy.Expr",
) -> "str | None":
    """Return a human-readable reason why two tensors are stick-incompatible, or None."""
    in_zero = in_stick == sympy.S.Zero
    out_zero = out_stick == sympy.S.Zero
    if in_zero and not out_zero:
        return "No mechanism to gather elements from multiple sticks into single stick"
    if out_zero and not in_zero:
        return "No mechanism to scatter elements from one stick to multiple sticks"
    return None


def _fmt_buf(layout: Any, dep: "MemoryDep") -> str:
    h_coords = host_coordinates(layout, dep, None)
    return (
        f"size={list(layout.size)}  stride={list(layout.stride)}  h_coords={h_coords}"
    )


def _fmt_stl(d_coords: Any, stl: "SpyreTensorLayout") -> str:
    return (
        f"device_size={list(stl.device_size)}  stride_map={list(stl.stride_map)}"
        f"  dtype={stl.device_dtype}  d_coords={d_coords}"
    )


def _no_feasible_layout_error(op) -> NotImplementedError:
    """Build and return a NotImplementedError describing why no output layout was feasible."""
    node_type = type(getattr(op, "data", op)).__name__
    out_layout = op.get_layout()
    out_dep = next(iter(op.get_read_writes().writes))
    edge_costs = op.restick_cost_fn.edge_costs

    lines = [
        f"{op.get_name()} ({node_type}): no mechanism to resolve stick incompatibility",
        "  Inputs:",
        "",
    ]
    for ec in edge_costs:
        host_layout = V.graph.get_buffer(ec.dep.name).get_layout()
        lines.append(f"    {ec.dep.name}:  {_fmt_buf(host_layout, ec.dep)}")
        for j, stl in enumerate(ec._in_layouts):
            lines.append(
                f"      STL {j}:  {_fmt_stl(device_coordinates(stl, ec.dep, None), stl)}"
            )
        lines.append("")

    lines.append(f"  Output:  {_fmt_buf(out_layout, out_dep)}")
    for i, stl in enumerate(op.layouts):
        lines.append(
            f"    STL {i}:  {_fmt_stl(device_coordinates(stl, out_dep, None), stl)}"
        )

    analysis = []
    for i, candidate_stl in enumerate(op.layouts):
        blocking_ec = op.restick_cost_fn.first_blocking_edge(candidate_stl)
        if blocking_ec is None:
            analysis.append(f"    STL {i}: no blocking input identified")
        else:
            out_stick = device_coordinates(candidate_stl, out_dep, None)[-1]
            for j, in_stl in enumerate(blocking_ec._in_layouts):
                if blocking_ec.cost(in_stl, candidate_stl) == INF:
                    in_stick = device_coordinates(in_stl, blocking_ec.dep, None)[-1]
                    reason = _stick_incompatibility_reason(in_stick, out_stick)
                    reason_str = f": {reason}" if reason else ""
                    analysis.append(
                        f"    {blocking_ec.dep.name} STL {j} --> Out STL {i}{reason_str}"
                    )
    lines += ["", "  Problem:"]
    lines += analysis if analysis else ["    No automated triage available"]
    return NotImplementedError("\n".join(lines))


# Global Stick Optimizer
#
# The global optimizer is a simple forward-propagation algorithm that tracks a frontier of possible
# "states" and their corresponding cost. A state is a combination of concrete restickify decisions
# that have been made so far. The cost is a proxy for the runtime cost of executing those restickify
# decisions.
#
# The number of states can grow exponentially. To prevent this blow-up the number of states is bounded
# by a "beam width". When beam width is exceeded, the highest cost states are trimmed. Optimal cost is
# only achieved if the optimal state always remains in the beam.
#
# A*-style backward pass: before the forward beam runs, compute_future_min_cost does a backward DP
# over the op graph to estimate the minimum remaining cost achievable from each (op, candidate_stl)
# pair onward. The forward beam then trims by lower_bound = cost_so_far + future_min_cost instead of
# cost_so_far alone. This is admissible: the backward DP independently minimizes each downstream
# consumer's cost (treating other inputs optimistically), so it underestimates true remaining cost.
# States with a high future cost (e.g. buf30=cand1 which leads to INF at a join) are de-prioritized
# relative to states with low future cost, even if their cost_so_far is currently lower.
#
# Liveness merge: after expanding states for each op, states whose live buffer slots are identical
# are equivalent (their futures are identical). Only the lowest-lower_bound one is kept per live key.
# A slot is live if its last downstream consumer has not yet been committed.


@dataclass
class BeamState:
    """One hypothesis in the beam: a partial assignment of STLs to ops, with accumulated cost.

    assignments is a tuple parallel to a shared buf_names list — index i holds the
    chosen SpyreTensorLayout for buf_names[i], or None for passthrough ops.
    lower_bound = cost + future_min_cost for the last assigned op's candidate.
    """

    assignments: tuple  # tuple[SpyreTensorLayout | None, ...]
    cost: float
    lower_bound: float = 0.0


BEAM_WIDTH = 200
MAX_BEAM_STATES_LOGGED = 10


class Frontier:
    """Beam search frontier: shared buf_names index plus a list of BeamStates."""

    def __init__(self, K: int):
        self.K = K
        self.buf_names: list[str] = []  # parallel index for BeamState.assignments
        self._buf_idx: dict[str, int] = {}  # name -> index into buf_names
        self.states: list[BeamState] = [BeamState(assignments=(), cost=0.0)]

    def add_buf(self, name: str) -> None:
        self._buf_idx[name] = len(self.buf_names)
        self.buf_names.append(name)

    def input_stl(self, state: BeamState, name: str) -> "SpyreTensorLayout | None":
        """Return the hypothesized STL for an input buffer in this state."""
        idx = self._buf_idx[name]
        return state.assignments[idx]

    def best(self) -> BeamState:
        # At end of search, future costs are 0; use actual cost for final selection.
        return min(self.states, key=lambda s: s.cost)

    def trim(self) -> None:
        self.states.sort(key=lambda s: s.lower_bound)
        before = len(self.states)
        self.states = self.states[: self.K]
        if len(self.states) < before:
            logger.debug(
                "beam trimmed: %d -> %d states (beam_width=%d)",
                before,
                len(self.states),
                self.K,
            )


def _reorder_any_in_nodes(operations: list) -> list:
    """Move AnyInNode ops to just before their first consumer.

    AnyInNode ops (e.g. SpyreEmptyFallback) have no inputs and impose no
    upstream constraints. Committing their layout early causes speculative
    branching that persists until their consumer is reached — potentially
    across many beam steps, blowing up the state count. Moving them to just
    before their first consumer means the branch is immediately resolved by
    the consumer's cost function, eliminating the blowup.
    """
    # For each AnyInNode op, find the position of its first consumer.
    to_move: dict[int, int] = {}  # old_pos -> insert_before_pos
    for i, op in enumerate(operations):
        if not hasattr(op, "layouts"):
            continue
        if not isinstance(op.restick_cost_fn, AnyInNode):
            continue
        name = op.get_name()
        first_consumer_pos = None
        for j, other in enumerate(operations):
            if j <= i:
                continue
            if not hasattr(other, "layouts"):
                continue
            # NOTE: AnyInNode.edge_costs is always [], so an AnyInNode op can
            # never appear as a consumer here. In practice SpyreEmptyFallback
            # (the only current AnyInNode user) has no inputs and cannot consume
            # another SpyreEmptyFallback, so chained AnyInNode ops cannot occur.
            # If new AnyInNode users are added, generalize this into a dedicated
            # reorder pass that handles chained AnyInNode ops.
            # NOTE: This is O(k·n) where k is the number of AnyInNode ops.
            # Since SpyreEmptyFallback buffers are rare, this is effectively O(n).
            if any(ec.dep.name == name for ec in other.restick_cost_fn.edge_costs):
                first_consumer_pos = j
                break
        if first_consumer_pos is not None and first_consumer_pos > i + 1:
            to_move[i] = first_consumer_pos

    if not to_move:
        return operations

    # Build reordered list: skip moved ops in original positions, insert at target.
    moved_ops = {i: operations[i] for i in to_move}
    result = []
    for i, op in enumerate(operations):
        if i in to_move:
            continue
        # Insert any ops whose target position is here (i.e. just before this op).
        for old_pos, insert_before in sorted(to_move.items()):
            if insert_before == i:
                result.append(moved_ops[old_pos])
        result.append(op)
    return result


def compute_future_min_cost(
    operations: list,
) -> dict:
    """Backward DP: returns future_min_cost[op_name][stl] = admissible lower bound on
    remaining restickify cost from this op onward, if this op commits to stl.

    Processes ops in reverse topological order. For each op and each of its output
    candidates, sums over all downstream consumers the minimum edge cost achievable
    from that candidate to any of the consumer's output candidates (recursively).

    The bound is admissible (never overestimates) because each downstream consumer's
    cost is minimized independently — ignoring cross-consumer pairwise constraints.
    """
    downstream: dict[str, list] = defaultdict(list)
    downstream_seen: dict[str, set] = defaultdict(set)
    for op in operations:
        if not hasattr(op, "layouts"):
            continue
        for ec in op.restick_cost_fn.edge_costs:
            dep = ec.dep
            if op.get_name() not in downstream_seen[dep.name]:
                downstream[dep.name].append(op)
                downstream_seen[dep.name].add(op.get_name())

    future: dict[str, dict] = {}  # op_name -> {stl -> float}

    for op in reversed(operations):
        if not hasattr(op, "layouts"):
            continue
        name = op.get_name()
        future[name] = {}

        for candidate in op.layouts:
            total_future = 0.0
            for d_op in downstream.get(name, []):
                if not hasattr(d_op, "layouts"):
                    continue
                cost_fn = d_op.restick_cost_fn
                if not any(e.dep.name == name for e in cost_fn.edge_costs):
                    continue
                best = INF
                for d_cand in d_op.layouts:
                    edge_c = cost_fn.min_input_cost(name, candidate, d_cand)
                    if edge_c == INF:
                        continue
                    # d_op is always in future (reverse topo order); .get fallback is defensive.
                    tail = future.get(d_op.get_name(), {}).get(d_cand, 0.0)
                    best = min(best, edge_c + tail)
                # Cap INF at a large finite value so it de-prioritizes but doesn't hard-block.
                if best == INF:
                    best = 1e18  # large but finite: larger than any real cost, smaller than math.inf
                total_future += best

            future[name][candidate] = total_future

    return future


def _compute_last_use(operations: list, step_of: "dict[str, int]") -> "dict[str, int]":
    """Return last_use[op_name] = step of its last consumer. Graph outputs are absent;
    callers use .get(name, -1) so absent entries never satisfy > current_step."""
    # ``step_of`` is program order used as a decision order over layout choices,
    # not as execution: it is not a runtime lifetime (AGENTS.md, "Loop questions").
    last_use: dict[str, int] = {}
    for op in operations:
        if not hasattr(op, "layouts"):
            continue
        for ec in op.restick_cost_fn.edge_costs:
            if ec.dep.name in step_of:
                consumer_step = step_of[op.get_name()]
                if last_use.get(ec.dep.name, -1) < consumer_step:
                    last_use[ec.dep.name] = consumer_step
    return last_use


def beam_global_min_cost(operations: list) -> None:
    """Global beam search layout selection.

    Processes ops in topological order. For each op with a restick_cost_fn,
    expands every current state by branching over candidate output STLs and
    accumulating cost. After each op the beam is pruned to K best states
    sorted by lower_bound = cost_so_far + future_min_cost (A*-style).

    After expansion, states whose live assignments are identical are merged
    (keeping only the lowest lower_bound one). A slot is live if its last
    downstream consumer has not yet been committed.

    At the end, the best state's assignments are committed to the ops.
    """
    operations = _reorder_any_in_nodes(operations)
    # NOTE: compute_future_min_cost and _compute_last_use both iterate over
    # op.restick_cost_fn.edge_costs, which on AllSameNode includes co-output
    # EdgeCostMap entries (the SpyreEmptyFallback buffer dep). This means each
    # mutation writer appears as a "downstream consumer" of the fallback in the
    # future-cost and last-use maps. This is safe in practice: co-output edges
    # have zero cost when STLs match, and SpyreEmptyFallback has all valid STLs
    # as candidates, so the future-min-cost estimate is never pessimistic in a
    # way that causes incorrect pruning. Last-use liveness is also correct — the
    # fallback should stay live until its last writer.
    future_min_cost = compute_future_min_cost(operations)

    step_of: dict[str, int] = {}
    step_counter = 0
    for op in operations:
        if hasattr(op, "layouts"):
            step_of[op.get_name()] = step_counter
            step_counter += 1
    last_use = _compute_last_use(operations, step_of)

    frontier = Frontier(BEAM_WIDTH)
    # Commit graph inputs and seed into the frontier so input_stl() works uniformly for all deps.
    total_inp_future = 0.0
    for name in V.graph.graph_input_names:
        tb = V.graph.graph_inputs[name]
        if (
            isinstance(tb, TensorBox)
            and isinstance(tb.data, StorageBox)
            and isinstance(tb.data.data, InputBuffer)
            and hasattr(tb, "layouts")
        ):
            stl = next(iter(tb.layouts))
            tb.data.data.committed_stl = stl
            frontier.add_buf(name)
            total_inp_future += future_min_cost.get(name, {}).get(stl, 0.0)
            frontier.states = [
                BeamState(
                    assignments=state.assignments + (stl,),
                    cost=state.cost,
                    lower_bound=state.cost,
                )
                for state in frontier.states
            ]
    frontier.states = [
        BeamState(
            assignments=state.assignments,
            cost=state.cost,
            lower_bound=state.cost + total_inp_future,
        )
        for state in frontier.states
    ]

    max_states = 1
    merged_total = 0

    for op in operations:
        if not hasattr(op, "layouts"):
            continue

        current_step = step_of[op.get_name()]
        frontier.add_buf(op.get_name())

        assert hasattr(op, "restick_cost_fn"), (
            f"op {op.get_name()} has layouts but no restick_cost_fn"
        )
        cost_fn = op.restick_cost_fn
        deps = [ec.dep for ec in op.restick_cost_fn.edge_costs]

        op_future = future_min_cost.get(op.get_name(), {})
        next_states = []
        for state in frontier.states:
            in_layouts = {dep.name: frontier.input_stl(state, dep.name) for dep in deps}

            for candidate_stl in op.layouts:
                extra_cost = cost_fn.cost(in_layouts, candidate_stl)
                if extra_cost < INF:
                    new_cost = state.cost + extra_cost
                    lb = new_cost + op_future.get(candidate_stl, 0.0)
                    next_states.append(
                        BeamState(
                            assignments=state.assignments + (candidate_stl,),
                            cost=new_cost,
                            lower_bound=lb,
                        )
                    )

        # Liveness merge: keep only the lowest-lower_bound state per live-slot key.
        # Absent from last_use = graph output; treated as dead (cost already sunk).
        # Co-output slots written by this op are kept live in the key so that states
        # where those slots differ are not incorrectly merged: each expansion of this
        # op writes co_output[i] = committed_stl, and we must preserve those distinct
        # values across states until the beam can prune the dominated ones.
        live_indices = frozenset(
            i
            for i, name in enumerate(frontier.buf_names)
            if last_use.get(name, -1) > current_step
        )
        before_merge = len(next_states)
        canon: dict[tuple, BeamState] = {}
        for s in next_states:
            key = tuple(
                s.assignments[i] if i in live_indices else None
                for i in range(len(s.assignments))
            )
            if key not in canon or s.lower_bound < canon[key].lower_bound:
                canon[key] = s
        next_states = list(canon.values())
        merged = before_merge - len(next_states)
        merged_total += merged
        if merged > 0:
            logger.debug(
                "liveness merge after %s: %d -> %d states (%d merged, %d live slots / %d total)",
                op.get_name(),
                before_merge,
                len(next_states),
                merged,
                len(live_indices),
                len(frontier.buf_names),
            )

        frontier.states = next_states
        frontier.trim()
        if not frontier.states:
            raise _no_feasible_layout_error(op)
        max_states = max(max_states, len(frontier.states))
        if logger.isEnabledFor(logging.DEBUG):
            lines = [f"beam after {op.get_name()} [{len(frontier.states)} states]:"]
            for i, s in enumerate(frontier.states[:MAX_BEAM_STATES_LOGGED]):
                lines.append(f"  state {i} (cost={s.cost}):")
                for name, stl in zip(frontier.buf_names, s.assignments):
                    lines.append(f"    {name}: stride_map={list(stl.stride_map)}")
            extra = len(frontier.states) - MAX_BEAM_STATES_LOGGED
            if extra > 0:
                lines.append(f"    ... {extra} additional states not logged")
            logger.debug("\n".join(lines))

    logger.info(
        "beam search done: max states = %d, best cost = %s, total liveness-merged = %d",
        max_states,
        frontier.best().cost,
        merged_total,
    )

    # Commit the best state's assignments to all ops.
    best = frontier.best()
    for name, stl in zip(frontier.buf_names, best.assignments):
        op = V.graph.get_buffer(name)
        op.committed_stl = stl


def optimize_restickify_locations(graph: GraphLowering) -> None:
    """Select restickify locations for all ops, minimizing total restickify cost."""
    logger.info("optimizer: beam (global)")
    beam_global_min_cost(list(all_ops(graph.operations)))
