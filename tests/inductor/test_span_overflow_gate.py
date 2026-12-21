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

"""Compiled span-overflow graphs, as a gate for replacing the lowering (stage 7a.0).

Span-overflow coarse tiling (``ignore_span_overflow_hints=False``) is opt-in. The
planner tests in ``test_span_overflow_hint_analysis.py`` run on mocked ops, so no
test compiles a graph the pass actually tiles. The pass only fires when an op's
per-core span exceeds the card's ``span_limit`` (256 MB), which is why the real
fixtures were large; here the limit is lowered in every module that holds its
own copy of the constant, so the cases compile in seconds.

Each case records what the current lowering produces:

* the group structure the planner forms (ops per group, kind of each op, trip
  count of each level), which a replacement lowering must preserve;
* the ops the transform adds, by name pattern (``coarse_tile_copy_*``,
  ``..._fill_*``, ``..._combine_*``), which ``scratchpad.coarse_tiling`` and work
  division depend on (``apply_tilings`` sets ``JOINT_TILING_AND_DIVISION_ATTR`` on
  ops "not in before and with a loop_member");
* the result against an fp32 reference.

(A test that two compiles of one graph give the same generated text lived here, to
make a comparison against a new lowering trustworthy. The lowering was replaced and
that comparison is gone. The text it compared includes what the CP-SAT layout
solver chose, and a parallel search with a few workers does not always return the
same one of several equally good plans, so the test failed intermittently in CI.)

Cases outside what a replacement will support (more than one level, a chain the
planner cannot join) are pinned as rejections.

The limit for each case is set just under the largest tile-able tensor (half of
it): a smaller limit makes the planner ask for more tiling than it will do, and
it is rejected instead.
"""

import contextlib
import dataclasses
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock

import pytest
import regex as re
import sympy
import torch
from torch._inductor.exc import InductorError
from torch._inductor.utils import run_and_get_code

import torch_spyre  # noqa: F401  registers the "spyre" device
from torch_spyre._inductor import config
from torch_spyre._inductor import work_division
from torch_spyre._inductor.optimizer import hardware
from torch_spyre._inductor.optimizer import divisions as divisions_module
from torch_spyre._inductor.optimizer import optimizer as optimizer_module
from torch_spyre._inductor.optimizer import pins
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.optimizer.builder import Builder
from torch_spyre._inductor.optimizer.divisions import DivisionCandidates, DivisionMap
from torch_spyre._inductor.optimizer.graph import (
    Box,
    SpyreOptimizationGraph,
    TilingPin,
)
from torch_spyre._inductor.optimizer.hardware import SPYRE_V1
from torch_spyre._inductor.optimizer.solver import ilp_solver_ortools
from torch_spyre._inductor.scratchpad import coarse_tiling
from torch_spyre._inductor.scratchpad.coarse_tiling import MAX_SEARCH_TILE_DEPTH
from torch_spyre._inductor.optimizer.solver.errors import SolveError
from torch_spyre._inductor.optimizer.solver.greedy import first_fit
from torch_spyre._inductor.optimizer.solver.sa_cooptimizer import SAFamily
from torch_spyre._inductor.optimizer.solver.solver_type import (
    SolverType,
    configured_solver,
)
from torch_spyre._inductor.optimizer.tiling import (
    CoreDivisionAndTiling,
    TileAxis,
    TileSpec,
)
from torch_spyre._inductor.wsr import span_overflow_hint_analysis
from torch_spyre._inductor.wsr.coarse_tile import reject_nested_loops
from torch_spyre.constants import DEVICE_NAME
from torch_spyre._inductor.loop_node import flat_view

from utils_inductor import expects_raise

MB = 1024 * 1024


@contextlib.contextmanager
def span_limit(nbytes):
    """Compile for a card whose span limit is ``nbytes``. Every span check asks
    the target card."""
    card = dataclasses.replace(SPYRE_V1, span_limit=nbytes)
    with mock.patch.object(hardware, "target_hardware", lambda: card):
        yield


def _shaped(shape, seed):
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=generator) * 0.05).half()


@dataclasses.dataclass
class _Compiled:
    outputs: tuple
    groups: list  # [(ops in group, [data type of each], [trip counts])]
    added: list  # names of ops the transform added, in order
    code: str  # normalised generated code
    # Who applied each group: "pass" (passes.py, before the solve or in a
    # failed solve's fallback) or "solve" (apply_tilings, after the solve).
    paths: list
    # [(op name, why each candidate tiling was dropped)] for each op whose
    # menu came out empty, for the failure messages of the tests that check
    # who tiles a group.
    kept: list


_RUN_SPECIFIC = (
    (r"DebugHandle\(id=\d+", "DebugHandle(id=N"),
    (r"debug_handle=\d+", "debug_handle=N"),
    (r"while_carry_\d+_", "while_carry_N_"),
    (r"# AOT ID: \['\d+_", "# AOT ID: ['N_"),
    (r"ProvenanceTransform\([^)]*\)", ""),
    (r"/tmp/torchinductor_[^/\s'\"]+/[^'\"\s]*", "/tmp/PATH"),
)


def normalise(text):
    for pattern, replacement in _RUN_SPECIFIC:
        text = re.sub(pattern, replacement, text)
    return text


def compile_span_overflow(fn, args, limit_bytes, *, in_solve=True):
    """Compile ``fn`` with span-overflow on and the span limit lowered.

    The lowering is watched at ``coarse_tiling.tile_groups``, which both the
    planner's tilings and the solve's reach. A call inside ``apply_tilings`` is
    the solve's ("solve"); any other call applies the planner's tilings
    ("pass"): in the pass, or under CP-SAT for the groups the solve cannot take.
    Each op whose menu came out empty is recorded with why each candidate was
    dropped. ``in_solve=False`` keeps every group with the pass."""
    formed, added, paths, kept = [], [], [], []
    original = coarse_tiling.tile_groups
    solve_apply = coarse_tiling.apply_tilings
    in_solve_apply = [False]
    menu_of = coarse_tiling._span_overflow_menu

    def solve_applies(choices, graph):
        in_solve_apply[0] = True
        try:
            return solve_apply(choices, graph)
        finally:
            in_solve_apply[0] = False

    def record_kept(node, ctx):
        menu, refused = menu_of(node, ctx)
        if not menu:
            kept.append((node.name, refused))
        return menu, refused

    def spy(graph, groups, group_idx_offset=0):
        path = "solve" if in_solve_apply[0] else "pass"
        before = {op.get_operation_name() for op in flat_view(graph.operations)}
        formed.extend(
            (
                len(ops),
                [type(getattr(op, "data", op)).__name__ for op in ops],
                [int(count) for _, count in levels],
            )
            for ops, levels in groups
        )
        paths.extend(path for _ in groups)
        result = original(graph, groups=groups, group_idx_offset=group_idx_offset)
        added.extend(
            op.get_operation_name()
            for op in flat_view(graph.operations)
            if op.get_operation_name() not in before
        )
        return result

    # The one switch for who runs the planner: ``generate`` and the planning
    # after it ask it.
    in_pass = mock.patch.object(SolverType, "plans_span_overflow", False)
    torch._dynamo.reset()
    with (
        mock.patch.object(coarse_tiling, "tile_groups", spy),
        mock.patch.object(coarse_tiling, "apply_tilings", solve_applies),
        mock.patch.object(coarse_tiling, "_span_overflow_menu", record_kept),
        contextlib.nullcontext() if in_solve else in_pass,
        span_limit(limit_bytes),
        config.patch({"ignore_span_overflow_hints": False}),
        torch._inductor.config.patch(force_disable_caches=True),
    ):
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        out, code = run_and_get_code(compiled, *(a.to(DEVICE_NAME) for a in args))
    outputs = out if isinstance(out, tuple) else (out,)
    return _Compiled(
        tuple(o.cpu().float() for o in outputs),
        formed,
        added,
        normalise("\n".join(code)),
        paths,
        kept,
    )


def _relative_error(outputs, reference):
    reference = reference if isinstance(reference, tuple) else (reference,)
    return max(
        ((o - r).abs().max() / r.abs().max()).item()
        for o, r in zip(outputs, reference, strict=True)
    )


# name -> (function, input shapes, span limit, expected groups, expected added-op
# patterns). A group is (ops in it, [data type of each op], [trip count per level]).
CASES = {
    # The pointwise copy-out path: a tile is computed into a scratch buffer and a
    # coarse_tile_copy_* op writes it into the full output.
    "pointwise_copy_out": (
        lambda a, b: a + b,
        [(4096, 1024)] * 2,
        4 * MB,
        [(1, ["Pointwise"], [2])],
        ["op", r"coarse_tile_copy_"],
    ),
    # Two ops that tile the same way share one loop, each with its own copy-out.
    # They need not depend on each other, so a group is not always a chain.
    "pointwise_chain": (
        lambda a, b, c: (a + b) * c,
        [(4096, 1024)] * 3,
        4 * MB,
        [(2, ["Pointwise", "Pointwise"], [2])],
        ["op", r"coarse_tile_copy_"],
    ),
    "pointwise_independent_pair": (
        lambda a, b, c, d: (a + b, c * d),
        [(4096, 1024)] * 4,
        4 * MB,
        [(2, ["Pointwise", "Pointwise"], [2])],
        ["op", "op", r"coarse_tile_copy_", r"coarse_tile_copy_"],
    ),
    # In 2-D the planner tiles the stick dim, the outermost device dim of
    # (M, N). In 3-D it tiles M, which the solver's own tiling space offers
    # too, so this chain is a group of several ops the solve can take with
    # tilings other than the planner's (SOLVE_CASES).
    "pointwise_chain_3d": (
        lambda a, b, c: (a + b) * c,
        [(8, 2048, 256)] * 3,
        4 * MB,
        [(2, ["Pointwise", "Pointwise"], [2])],
        ["op", r"coarse_tile_copy_"],
    ),
    # A matmul tiled on an OUTPUT dim has no accumulator: like a pointwise op it
    # computes a tile into a scratch buffer and a coarse_tile_copy_* op writes it out.
    "matmul_output_tiled_m": (
        lambda a, b: a @ b,
        [(8192, 64), (64, 256)],
        2 * MB,
        [(1, ["Reduction"], [2])],
        ["op", r"coarse_tile_copy_"],
    ),
    "matmul_output_tiled_n": (
        lambda a, b: a @ b,
        [(256, 64), (64, 8192)],
        2 * MB,
        [(1, ["Reduction"], [2])],
        ["op", r"coarse_tile_copy_"],
    ),
    # Joined groups: only an output-range tile can join a producer or consumer.
    "matmul_pointwise_consumer": (
        lambda a, b: (a @ b) * 2.0,
        [(8192, 64), (64, 256)],
        2 * MB,
        [(2, ["Reduction", "Pointwise"], [2])],
        ["op", r"coarse_tile_copy_"],
    ),
    "matmul_add_second_input": (
        lambda a, b, c: (a @ b) + c,
        [(8192, 64), (64, 256), (8192, 256)],
        2 * MB,
        [(2, ["Reduction", "Pointwise"], [2])],
        ["op", r"coarse_tile_copy_"],
    ),
    "matmul_relu_consumer": (
        lambda a, b: torch.relu(a @ b),
        [(8192, 64), (64, 256)],
        2 * MB,
        [(2, ["Reduction", "Pointwise"], [2])],
        ["op", r"coarse_tile_copy_"],
    ),
    # The producer is smaller than the limit, so it is not tiled and not in the group.
    "matmul_pointwise_producer": (
        lambda a, b: (a * 2.0) @ b,
        [(8192, 64), (64, 256)],
        2 * MB,
        [(1, ["Reduction"], [2])],
        ["op", r"coarse_tile_copy_"],
    ),
    "bmm_output_tiled": (
        lambda a, b: torch.bmm(a, b),
        [(8, 2048, 64), (8, 64, 256)],
        4 * MB,
        [(1, ["Reduction"], [2])],
        ["op", r"coarse_tile_copy_"],
    ),
    # A matmul tiled on its REDUCTION dim has an accumulator (fill and combine) and
    # can never join a group: a K tile would break the loop-carried accumulation.
    "matmul_k_tiled": (
        lambda a, b: a @ b,
        [(2048, 2048), (2048, 256)],
        1 * MB,
        [(1, ["Reduction"], [8])],
        ["op", "op", r"_fill_", r"_combine_"],
    ),
}


def _matches(added, patterns):
    """``added`` names, in order, each matching its pattern; ``op`` means op<N>."""
    if len(added) != len(patterns):
        return False
    for name, pattern in zip(added, patterns, strict=True):
        if pattern == "op":
            if not re.fullmatch(r"op\d+", name):
                return False
        elif not re.search(pattern, name):
            return False
    return True


def case_inputs(case):
    """A case of ``CASES`` as ``compile_span_overflow`` takes it."""
    fn, shapes, limit, *_ = CASES[case]
    return fn, [_shaped(shape, seed) for seed, shape in enumerate(shapes)], limit


def _compile_and_check(case, **kwargs):
    """Compile a case, and check its groups, the ops added and the result."""
    fn, args, limit = case_inputs(case)
    *_, groups, patterns = CASES[case]
    compiled = compile_span_overflow(fn, args, limit, **kwargs)
    assert compiled.groups == groups, (compiled.groups, compiled.kept)
    assert _matches(compiled.added, patterns), (compiled.added, patterns)
    reference = fn(*[a.float() for a in args])
    # fp16 inputs scaled to 0.05 against an fp32 reference; the worst case here is
    # the K-tiled accumulation, about 4e-3. 2e-2 leaves headroom without hiding a
    # wrong tile or a NaN.
    assert _relative_error(compiled.outputs, reference) < 2e-2
    return compiled


def _seeded_ids(high, shape, seed):
    """Index values, seeded so the plan and the result do not vary by run."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, high, shape, generator=generator, dtype=torch.int64)


def test_a_gather_is_tiled_on_a_data_dim():
    """A gather no core split can place tiles on the table's data dim.

    44 entries is not a whole number of index sticks, so work division leaves the
    gather on one core and only a tile brings the span down. One level, and a
    ``coarse_tile_copy_*`` writes each trip into the full output.

    A gather is a pure copy, so the result is exact against the table as the
    device holds it; the host tensor differs by the fp16 transfer, which happens
    before the gather.
    """
    table = _shaped((8, 256, 256), 0)
    idx = _seeded_ids(8, (44,), 7)
    compiled = compile_span_overflow(lambda t, i: t[i], [table, idx], 2 * MB)

    assert compiled.groups == [(1, ["Pointwise"], [4])], compiled.groups
    assert _matches(compiled.added, ["op", r"coarse_tile_copy_"]), compiled.added
    expected = table.to(DEVICE_NAME).cpu().float()[idx]
    assert (compiled.outputs[0] == expected).all()


def test_an_embedding_over_a_plain_tensor_table_is_tiled():
    """The same, for the relayout copy a plain-tensor table needs.

    A gather reads the indexed dim outermost. A plain tensor arrives in the
    default layout, so a copy of the whole table is inserted ahead of the gather,
    and for a large table that copy is what overflows -- the gather itself is
    tiny. It tiles at one level like any other copy.
    """
    weight = _shaped((1024, 2816), 1)
    ids = _seeded_ids(1024, (1, 8), 9)
    compiled = compile_span_overflow(
        lambda i, w: torch.nn.functional.embedding(i, w), [ids, weight], 1 * MB
    )

    assert compiled.groups == [(1, ["Pointwise"], [8])], compiled.groups
    assert _matches(compiled.added, ["op", r"coarse_tile_copy_"]), compiled.added
    on_device = weight.to(DEVICE_NAME).cpu().float()
    assert (compiled.outputs[0] == torch.nn.functional.embedding(ids, on_device)).all()


# The cases whose groups the CP-SAT solve takes: all of them. Each menu holds the
# planner's tiling (the stick dim of a 2-D case, K for the K-tiled matmul) and the
# other tilings auto tiling offers that fit, such as those of M. The K-tiled matmul
# stays on K: its M tilings also need K split over 8 cores to keep ``a``'s span
# within the limit, and the solve's cost model charges that split more than the
# accumulator.
SOLVE_CASES = set(CASES)

_CPSAT = {
    "lx_planning": True,
    "co_optimizing_lx_planning": True,
    "layout_solver": "cpsat",
    # Raise, not warn, when the cost objective cannot be built or lowered. A
    # menu of several tilings is priced with symbolic tile counts, and the
    # fallback solve would still tile, so the test would pass without it.
    "_cpsat_warn_on_cost_expr": False,
}

needs_ortools = pytest.mark.skipif(
    ilp_solver_ortools.cp_model is None,
    reason="the CP-SAT solve, which takes span-overflow tilings, needs ortools",
)


@pytest.mark.parametrize(
    "in_solve", [False, pytest.param(True, marks=needs_ortools)], ids=["pass", "solve"]
)
@pytest.mark.parametrize("case", sorted(CASES))
def test_the_solve_takes_the_groups_it_can_and_builds_the_same_loops(case, in_solve):
    """The same groups, added ops and result whether the pass applies the
    planner's tilings or the solve picks its own. The solve may tile another dim,
    but the groups record trip counts, not dims. It takes the fewest tiles that
    fit, as the planner did: more tiles never cost less."""
    tiled_by = "solve" if in_solve and case in SOLVE_CASES else "pass"
    with config.patch(_CPSAT if in_solve else {}):
        compiled = _compile_and_check(case, in_solve=in_solve)
    assert compiled.paths == [tiled_by] * len(compiled.groups), (
        compiled.paths,
        compiled.kept,
    )


@needs_ortools
def test_a_failed_solve_applies_the_groups_left_to_it():
    """When the solve fails, the groups left to it are applied before the
    simulated annealing solve that replaces it, by the pass's own apply, so the
    compile still tiles them."""
    offered = []

    def fail(solver):
        offered.append(
            sorted(
                buf.name
                for buf in solver.buffers
                if any(
                    not cd.tiling.is_untiled
                    for cd in getattr(buf, "core_divisions", None) or ()
                )
            )
        )
        raise SolveError("failed by the test")

    with (
        config.patch(_CPSAT),
        mock.patch.object(
            ilp_solver_ortools.OrToolsFamily,
            "plan_layout_and_core_divisions",
            fail,
        ),
    ):
        compiled = _compile_and_check("pointwise_chain_3d")

    # The solve was offered the chain's two tiled ops, and failed.
    assert len(offered) == 1 and len(offered[0]) == 2, (offered, compiled.kept)
    assert compiled.paths == ["pass"], compiled.paths


@needs_ortools
def test_only_cpsat_with_ortools_takes_span_overflow_tilings():
    """Of the solver types config can ask for, only CP-SAT with ortools takes the
    menus, and only with span-overflow tiling and LX planning on, whether or not
    the graph has sharded placements."""
    on = {
        "ignore_span_overflow_hints": False,
        "lx_planning": True,
        "co_optimizing_lx_planning": True,
    }
    no_coopt = {"layout_solver": "cpsat", "co_optimizing_lx_planning": False}
    cases = [  # (config changes, ortools present, expected)
        ({"layout_solver": "cpsat"}, True, True),
        # Without ortools, cpsat degrades to first-fit placement, which takes
        # no menus. It cannot choose work divisions either, so asking it to
        # raises (below).
        (no_coopt, False, False),
        (no_coopt, True, False),
        ({"layout_solver": "simulated_annealing"}, True, False),
        ({"layout_solver": "cpsat", "ignore_span_overflow_hints": True}, True, False),
        ({"layout_solver": "cpsat", "lx_planning": False}, True, False),
    ]

    def decides():
        solver = configured_solver()
        return solver is not None and solver.plans_span_overflow

    for changes, with_ortools, expected in cases:
        cp_model = ilp_solver_ortools.cp_model if with_ortools else None
        with (
            config.patch({**on, **changes}),
            mock.patch.object(ilp_solver_ortools, "cp_model", cp_model),
        ):
            assert decides() == expected, changes
    with (
        config.patch({**on, "layout_solver": "cpsat"}),
        mock.patch.object(ilp_solver_ortools, "cp_model", None),
        pytest.raises(ValueError, match="no core-division-capable solver"),
    ):
        configured_solver()
    # A graph with sharded placements gets its menus from the same step: the
    # shard plan runs on the untiled graph, and the solve refuses a group on
    # sharded storage (``test_span_overflow_tiling_refuses_ops_on_sharded_storage``).
    sharded = SimpleNamespace(operations=[], _spyre_sharded_placements={"x": object()})
    with config.patch({**on, "layout_solver": "cpsat"}):
        solver = configured_solver()
        with (
            mock.patch.object(optimizer_module.Generate, "_run_impl"),
            mock.patch.object(
                optimizer_module.TilingMenus,
                "_run_impl",
                side_effect=RuntimeError("asked for menus"),
            ),
            pytest.raises(RuntimeError, match="asked for menus"),
        ):
            optimizer_module.optimize_for(sharded, SPYRE_V1, solver)


def _stand_in(name):
    reads = SimpleNamespace(reads=[])
    return SimpleNamespace(
        get_name=lambda: name,
        get_operation_name=lambda: name,
        get_read_writes=lambda: reads,
        is_no_op=lambda: True,
    )


def _pin_groups(sog, groups, *, solve=False):
    """Pin the planner tiling of each op of ``groups`` (``(ops, levels)``) on
    its node of ``sog``, as ``span_overflow_groups`` does, with the op's name as
    its hints; return the groups of nodes."""
    pinned = []
    for ops, levels in groups:
        for position, op in enumerate(ops):
            sog.node(op).pins.tiling = TilingPin(
                sog.tiling_groups, position, levels, [op.get_name()], solve=solve
            )
        sog.tiling_groups += 1
        pinned.append([sog.node(op) for op in ops])
    return pinned


def test_a_group_is_left_to_the_solve_only_whole():
    """A member with an empty menu keeps its whole group out of the solve: it is
    tiled with the planner's tilings. The other groups' ops get their menus."""
    spec = TileSpec((TileAxis(host_dim=0, count=2),))
    ops = [_stand_in(name) for name in ("buf0", "buf1", "buf2")]
    graph = SimpleNamespace(operations=ops)
    sog = pins.build_optimization_graph(graph)
    groups = _pin_groups(sog, [(ops[:2], [(10000, 2)]), (ops[2:], [(10001, 2)])])

    def menu(node, ctx):
        assert node.pins.tiling.dim_hints == [node.name]
        refused = ([], ["the op: inside a for_each_tile region"])
        return refused if node.name == "buf1" else ([spec], [])

    with mock.patch.multiple(
        coarse_tiling,
        span_overflow_groups=lambda sog: groups,
        _SolveTilingContext=lambda graph: None,
        _span_overflow_menu=menu,
    ):
        tilings = coarse_tiling.span_overflow_tilings(sog, graph)

    assert tilings.kept == groups[:1]
    assert tilings.left == groups[1:]
    assert tilings.menus == {"buf2": (spec,)}
    # The pins of the group left to the solve say so.
    assert [node.pins.tiling.solve for nodes in groups for node in nodes] == [
        False,
        False,
        True,
    ]


_D0, _D1 = (TileSpec((TileAxis(host_dim=dim, count=2),)) for dim in (0, 1))


def _menu_of(candidates, *, op_refusal=None, tiling_refusals=None):
    """``_span_overflow_menu`` on a stand-in op, with the planner's tiling ``_D0``,
    the given candidates and the given refusals. ``candidates`` may be a
    function, called in place of the generator."""
    tiling_refusals = tiling_refusals or {}
    generate = candidates if callable(candidates) else lambda *args: candidates
    with (
        mock.patch.object(
            coarse_tiling, "_planner_tiling", lambda op, hints: (_D0, None)
        ),
        mock.patch.object(coarse_tiling, "_span_overflow_candidates", generate),
        mock.patch.object(coarse_tiling, "_op_refusal", lambda op, ctx: op_refusal),
        mock.patch.object(
            coarse_tiling,
            "_tiling_refusal",
            lambda op, spec, ctx, *, planned: tiling_refusals.get(spec),
        ),
    ):
        node = Box("buf0", 0, [], op=_stand_in("buf0"))
        node.pins.tiling = TilingPin(0, 0, [], [])
        return coarse_tiling._span_overflow_menu(node, None)


def test_the_menu_keeps_each_candidate_the_solve_can_take():
    """Each candidate is checked on its own and the menu keeps their order. A
    refusal on the op drops every tiling, so it is checked before any candidate
    is generated."""
    space = {_D0: "the solver's tiling space does not admit it"}
    assert _menu_of([_D0, _D1], tiling_refusals=space) == (
        [_D1],
        ["d0:2: the solver's tiling space does not admit it"],
    )
    assert _menu_of([_D1, _D0]) == ([_D1, _D0], [])

    def generate(*args):
        raise AssertionError("candidates generated for an op the solve refuses")

    region = "inside a for_each_tile region"
    assert _menu_of(generate, op_refusal=region) == ([], [f"the op: {region}"])


_D0_BY_4 = TileSpec((TileAxis(host_dim=0, count=4),))
_D2 = TileSpec((TileAxis(host_dim=2, count=2),))
_K = TileSpec((TileAxis(host_dim=0, count=2, is_reduction=True),))


def _candidates(
    planned=_D0,
    *,
    untiled=False,
    fits=None,
    evaluable=True,
    options=None,
    k_tiles=False,
):
    """``_span_overflow_candidates`` on a stand-in op. Auto tiling's enumeration
    offers ``options`` (by default untiled, ``_D1``, ``_D0`` (the planner's),
    ``_D0_BY_4``, ``_D2`` and a K tile), or raises it. The span check says
    ``untiled`` for the untiled op and ``fits[spec]`` for a tiling (``None``,
    cannot evaluate, when missing). ``evaluable`` is whether the op's spans can
    be evaluated at all, and ``k_tiles`` whether the planner may tile the op's
    reduction range."""
    from torch_spyre._inductor.wsr import enumerate_tilings

    fits = fits or {}
    if options is None:
        options = [TileSpec(), _D1, _D0, _D0_BY_4, _D2, _K]

    def enumerate_options(op, *, max_dims, readers):
        assert max_dims == MAX_SEARCH_TILE_DEPTH
        if isinstance(options, Exception):
            raise options
        return options

    def within(op, spec, max_cores):
        assert spec != planned, "the planner's tiling is checked again"
        verdict = untiled if spec.is_untiled else fits.get(spec)
        return verdict is not False  # fails open, like _spec_within_read_distance

    with (
        mock.patch.object(
            enumerate_tilings, "enumerate_tile_options", enumerate_options
        ),
        mock.patch.object(divisions_module, "_spec_within_read_distance", within),
        mock.patch.object(
            divisions_module, "_op_read_span_is_evaluable", lambda op: evaluable
        ),
        mock.patch.object(
            span_overflow_hint_analysis,
            "_reduction_range_tiling_active",
            lambda op: k_tiles,
        ),
    ):
        return coarse_tiling._span_overflow_candidates(
            _stand_in("buf0"), planned, SimpleNamespace(readers={})
        )


def test_the_candidates_are_the_planners_tiling_then_every_other_that_fits():
    """The planner's tiling comes first, once, then the others in auto tiling's
    order. One that overflows (``_D0_BY_4``) is left out. One the check cannot
    evaluate (``_D2``) stays, as in auto tiling: every tiling still needs a legal
    core split per tile. Untiled is never a candidate, and a K tile is one only
    where the planner may tile the op's reduction range."""
    fits = {_D1: True, _D0_BY_4: False, _K: True}
    assert _candidates(fits=fits) == [_D0, _D1, _D2]
    assert _candidates(fits={**fits, _D2: False}) == [_D0, _D1]
    assert _candidates(fits=fits, k_tiles=True) == [_D0, _D1, _D2, _K]
    assert _candidates(fits={**fits, _K: False}, k_tiles=True) == [_D0, _D1, _D2]


def test_the_planners_tiling_stands_alone_where_the_check_cannot_rank_tilings():
    """That is when the untiled op is not shown to overflow (only a test that
    forces a plan does that), when the op's spans cannot be evaluated, and when
    the enumeration refuses the op. With no single axis in the planner's hints
    there is no candidate at all."""
    every = {spec: True for spec in (_D1, _D0_BY_4, _D2)}
    assert _candidates(untiled=True, fits=every) == [_D0]
    assert _candidates(untiled=None, fits=every) == [_D0]
    assert _candidates(evaluable=False, fits=every) == [_D0]
    assert _candidates(fits=every, options=Unsupported("refused")) == [_D0]
    assert _candidates(planned=None, fits=every) == []


def _refusal(spec, *, planned=_D0, admits=False, splits=({},)):
    """``_tiling_refusal`` of ``spec`` on a stand-in op whose axes all resolve
    to a loop. ``planned`` is the planner's tiling, ``admits`` whether the
    solver's tiling space admits ``spec``, and ``splits`` the core splits."""
    space = SimpleNamespace(admits=lambda candidate: admits)
    with (
        mock.patch.object(
            coarse_tiling,
            "try_resolve_tile_axis_loop_vars",
            lambda op, spec: ([], None),
        ),
        mock.patch.object(
            work_division,
            "enumerate_work_division_candidates",
            lambda op, max_cores, tiling: list(splits),
        ),
    ):
        return coarse_tiling._tiling_refusal(
            _stand_in("buf0"),
            spec,
            SimpleNamespace(tiling_space=lambda op: space),
            planned=planned,
        )


def test_the_planners_and_k_tilings_skip_the_solvers_tiling_space():
    """The pass applies the planner's tiling with the same lowering, so the solve
    may take it where its own tiling space would not offer it: the stick dim of a
    2-D op, say. The space holds no K tilings. Any other tiling must be in it,
    and every tiling needs a core split."""
    assert _refusal(_D1, planned=_D1) is None
    assert _refusal(_K) is None
    assert _refusal(_D1) == "the solver's tiling space does not admit it"
    assert _refusal(_D1, admits=True) is None
    assert _refusal(_K, splits=()) == "no legal core split per tile"


def test_tiling_with_the_planner_applies_its_pinned_tilings():
    """``apply_pinned_tilings`` tiles the lowering from the planner's pins, with
    the planner's hints set, once. A group left to the solve is tiled only once
    the solve failed. When it runs after work division was left to the solve,
    the ops the tiling adds are left to it too, as they would have been when
    the pass tiled before work division."""
    from torch._inductor.ir import ComputedBuffer, Pointwise

    added = MagicMock(spec=ComputedBuffer, data=MagicMock(spec=Pointwise))
    added.get_name.return_value = "coarse_tile_copy_buf2"
    a, b, c = _stand_in("buf1"), _stand_in("buf2"), _stand_in("buf3")
    graph = SimpleNamespace(operations=[a, b, c])
    sog = pins.build_optimization_graph(graph)
    pins.divide_later(sog, [sog.node(op) for op in (a, b, c)])
    levels, solve_levels = [(10001, 2)], [(10002, 2)]
    _pin_groups(sog, [([a, b], levels)])
    _pin_groups(sog, [([c], solve_levels)], solve=True)
    tiled = []

    def tile(graph, groups):
        tiled.append([(list(ops), levels) for ops, levels in groups])
        if added not in graph.operations:
            graph.operations.append(added)

    with mock.patch.object(coarse_tiling, "_tile_planner_groups", tile):
        coarse_tiling.apply_pinned_tilings(sog, graph)
        # Every pinned tiling not left to the solve is applied.
        coarse_tiling.apply_pinned_tilings(sog, graph)
        assert tiled == [[([a, b], levels)]]
        assert not hasattr(c, "dim_hints")
        coarse_tiling.apply_pinned_tilings(sog, graph, solve_failed=True)

    assert tiled == [[([a, b], levels)], [([c], solve_levels)]]
    assert (a.dim_hints, b.dim_hints, c.dim_hints) == (["buf1"], ["buf2"], ["buf3"])
    tilings = [sog.node(op).pins.tiling for op in (a, b, c)]
    assert [(t.group, t.position, t.applied) for t in tilings] == [
        (0, 0, True),
        (0, 1, True),
        (1, 0, True),
    ]
    left = {op.get_name() for op in graph.operations if sog.node(op).pins.divide_later}
    assert left == {"buf1", "buf2", "buf3", "coarse_tile_copy_buf2"}


def _reads(*names):
    return SimpleNamespace(
        reads=[SimpleNamespace(name=name) for name in names], writes=[]
    )


def test_a_k_tilings_combine_takes_the_split_of_the_op_it_drains():
    """A copy op reads only the op it drains, and a K tiling's combine also reads
    the accumulator, which the apply added too. Both take the drained op's output
    split. An added op that reads another planned op too takes none, whether the
    solve divided that op or not (``buf2``)."""
    from torch_spyre._inductor.optimizer.tiling import CoreDivisionAndTiling
    from torch_spyre._inductor.loop_facts import JOINT_TILING_AND_DIVISION_ATTR

    x, k = sympy.symbols("x k")
    divisions = {
        "buf0": CoreDivisionAndTiling(
            splits={x: 2, k: 2}, reduction_syms=frozenset({k})
        ),
        "buf1": CoreDivisionAndTiling(splits={x: 4}),
    }
    planned = [
        SimpleNamespace(name=name, core_divisions=[division], chosen_division=0)
        for name, division in divisions.items()
    ]
    planned.append(SimpleNamespace(name="buf2", chosen_division=None))
    reads = {
        "buf0": _reads(),
        "buf1": _reads("buf0"),
        "combine": _reads("buf0", "accum"),
        "copy": _reads("buf1"),
        "both": _reads("buf0", "buf1"),
        "undivided": _reads("buf0", "buf2"),
    }
    ops = [_stand_in(name) for name in reads]
    for op in ops[2:]:
        setattr(op, JOINT_TILING_AND_DIVISION_ATTR, True)
    with mock.patch.object(
        coarse_tiling, "op_read_writes", lambda op: reads[op.get_name()]
    ):
        splits, violations = coarse_tiling.planned_splits(
            SimpleNamespace(operations=ops), planned
        )

    assert violations == []
    assert splits == {
        "buf0": {x: 2, k: 2},
        "buf1": {x: 4},
        "combine": {x: 2},
        "copy": {x: 4},
    }


def test_a_k_tilings_fill_is_left_to_work_division():
    """The fill op runs before the loop, and nothing in the solve's plan divides
    it. The combine runs in the loop and takes a split from the plan."""
    from torch._inductor.ir import ComputedBuffer, Pointwise

    def added(name):
        op = MagicMock(spec=ComputedBuffer, data=MagicMock(spec=Pointwise))
        op.get_name.return_value = name
        return op

    graph = SimpleNamespace(operations=[_stand_in("buf0")])
    sog = pins.build_optimization_graph(graph)
    pins.divide_later(sog, [])
    new_ops = [added("coarse_tile_fill_buf0"), added("coarse_tile_combine_buf0")]

    def apply(choices, graph):
        graph.operations[:0] = new_ops

    with (
        mock.patch.object(
            coarse_tiling, "chosen_tilings", lambda graph, planned: {"buf0": _K}
        ),
        mock.patch.object(coarse_tiling, "apply_tilings", apply),
        mock.patch.object(
            coarse_tiling, "is_looped", lambda op: "combine" in op.get_name()
        ),
    ):
        assert coarse_tiling.apply_chosen_tilings(sog, graph)

    left = {op.get_name() for op in graph.operations if sog.node(op).pins.divide_later}
    assert left == {"coarse_tile_fill_buf0"}


_OPTIMIZER_STEPS = (
    "build_optimization_graph",
    "span_overflow_groups",
    "apply_pinned_tilings",
    "plan_sharded_hbm",
    "divide_later",
    "pin_work_divisions",
    "report_output_layouts",
)


@pytest.mark.parametrize(
    "solver, generated, planned_first",
    [
        (
            SolverType(family=ilp_solver_ortools.OrToolsFamily, divides_work=True),
            ["plan_sharded_hbm", "divide_later"],
            "tiling_menus",
        ),
        (
            SolverType(family=SAFamily, divides_work=True),
            [
                "span_overflow_groups",
                "apply_pinned_tilings",
                "plan_sharded_hbm",
                "divide_later",
            ],
            "build_options",
        ),
        (
            SolverType(placement=first_fit),
            [
                "span_overflow_groups",
                "apply_pinned_tilings",
                "plan_sharded_hbm",
                "pin_work_divisions",
            ],
            "build_options",
        ),
    ],
    ids=["cpsat", "annealer", "greedy"],
)
def test_the_optimizer_pins_what_the_solve_does_not_decide(
    solver, generated, planned_first
):
    """``Generate`` pins the tilings and the divisions unless the solve decides
    them. The planning after it starts with the menus of tilings where the solve
    picks from them, and with the solve's options where it does not."""
    calls = MagicMock()
    calls.build_optimization_graph.return_value = SimpleNamespace(nodes=[])
    stop = RuntimeError("the first step of the planning")
    calls.tiling_menus.side_effect = calls.build_options.side_effect = stop
    with (
        config.patch({"ignore_span_overflow_hints": False}),
        mock.patch.multiple(
            optimizer_module,
            configured_solver=lambda: solver,
            anchor_lx_relayout_ownership=mock.DEFAULT,
            **{name: getattr(calls, name) for name in _OPTIMIZER_STEPS},
        ),
        mock.patch.object(
            optimizer_module.TilingMenus, "_run_impl", calls.tiling_menus
        ),
        mock.patch.object(
            optimizer_module.BuildOptions, "_run_impl", calls.build_options
        ),
        pytest.raises(RuntimeError, match=str(stop)),
    ):
        optimizer_module.optimize(SimpleNamespace(operations=[]))
    assert [call[0] for call in calls.mock_calls] == [
        "build_optimization_graph",
        *generated,
        "report_output_layouts",
        planned_first,
    ]


def test_every_step_plans_on_the_graph_generate_returns():
    """``Generate`` returns the graph and ``optimize`` hands it to each step. It
    is not kept on the lowering."""
    lowering = SimpleNamespace(operations=[_stand_in("buf0")])
    handed = []

    def step(result=None):
        def run_impl(self, lowering, graph, *args):
            handed.append(graph)
            return result

        return run_impl

    solver = SolverType(family=ilp_solver_ortools.OrToolsFamily, divides_work=True)
    with (
        config.patch({"ignore_span_overflow_hints": False}),
        mock.patch.multiple(
            optimizer_module,
            configured_solver=lambda: solver,
            plan_sharded_hbm=lambda graph, lowering: handed.append(graph),
            report_output_layouts=lambda lowering: None,
        ),
        mock.patch.object(optimizer_module.TilingMenus, "_run_impl", step({})),
        mock.patch.object(optimizer_module.BuildOptions, "_run_impl", step()),
        mock.patch.object(optimizer_module.Decide, "_run_impl", step()),
        mock.patch.object(optimizer_module.ApplyPlan, "_run_impl", step()),
    ):
        optimizer_module.optimize(lowering)
    graph = handed[0]
    assert isinstance(graph, SpyreOptimizationGraph)
    assert [node.name for node in graph.nodes] == ["buf0"]
    assert len(handed) == 5 and all(each is graph for each in handed)
    assert not any(
        isinstance(value, SpyreOptimizationGraph) for value in vars(lowering).values()
    )


def test_span_overflow_tiling_refuses_ops_on_sharded_storage():
    """The shard plan pinned and checked these ops untiled, so a group with one
    is refused, and the error names it."""
    from torch_spyre._inductor import sharded_hbm

    ops = [_stand_in("buf0"), _stand_in("buf1")]
    graph = SimpleNamespace(operations=ops, _spyre_sharded_placements={"x": object()})
    sog = pins.build_optimization_graph(graph)
    groups = _pin_groups(sog, [(ops, [(10000, 2)])])
    reads = {"buf0": _reads("x"), "buf1": _reads("buf0")}
    with (
        mock.patch.object(coarse_tiling, "span_overflow_groups", lambda sog: groups),
        mock.patch.object(
            sharded_hbm, "op_read_writes", lambda op: reads[op.get_name()]
        ),
        pytest.raises(Unsupported, match="on sharded storage is not supported: buf0$"),
    ):
        coarse_tiling.span_overflow_tilings(sog, graph)


def test_the_solve_tiles_a_restickify_unless_its_direct_read_is_open():
    """The builder may pin a restickify with an open direct graph-input read
    untiled after its menu is fixed. Any other is tiled like a pointwise op."""
    from torch_spyre._inductor import padding

    ctx = SimpleNamespace(
        graph=None,
        pins=SimpleNamespace(reason=lambda op: None),
        region_ops=frozenset(),
    )
    plain, deferred = _stand_in("buf0"), _stand_in("buf1")
    deferred._read_copy_elision_record = object()
    with mock.patch.object(padding, "is_restickify_op", lambda op, graph: True):
        assert coarse_tiling._op_refusal(plain, ctx) is None
        assert coarse_tiling._op_refusal(deferred, ctx) == (
            "a restickify whose direct graph-input read is not decided yet"
        )


def _cpsat_solver():
    with config.patch(_CPSAT):
        return configured_solver()


@needs_ortools
def test_lx_planning_runs_the_span_overflow_steps_in_order():
    """Under CP-SAT the plan starts with ``TilingMenus``, which runs the
    span-overflow planner. It tiles the kept groups with the planner's tilings
    and passes the menus of the others on. If the solve fails, ``Replan`` tiles
    those groups too, then plans the graph with the simulated annealing solver.
    Without ``TilingMenus`` the solve gets no menus."""
    graph = SimpleNamespace(operations=[])
    sog = SimpleNamespace(under_constrained=False)
    solver = _cpsat_solver()
    tilings = coarse_tiling.SpanOverflowTilings(
        {"buf0": (_D0,)}, left=["left"], kept=["kept"]
    )

    def steps(*, planner_in_pass=False, error=None):
        calls = MagicMock()
        calls.solve.side_effect = error

        def build_options(self, lowering, graph, hardware, solver, menus):
            assert graph is sog
            annealing = solver.family is SAFamily
            record = calls.fallback if annealing else calls.solve
            record(lowering, solver.family, menus=menus)

        with (
            config.patch(_CPSAT),
            mock.patch.multiple(
                optimizer_module,
                span_overflow_tilings=lambda sog, g: tilings,
                apply_pinned_tilings=calls.tile,
                anchor_lx_relayout_ownership=mock.DEFAULT,
                apply_plan=mock.DEFAULT,
            ),
            mock.patch.object(optimizer_module.Generate, "_run_impl", return_value=sog),
            mock.patch.object(
                optimizer_module.BuildOptions, "_run_impl", build_options
            ),
            mock.patch.object(SolverType, "plans_span_overflow", not planner_in_pass),
        ):
            optimizer_module.optimize_for(graph, SPYRE_V1, solver)
        return calls.mock_calls

    def solve(menus):
        family = ilp_solver_ortools.OrToolsFamily
        return mock.call.solve(graph, family, menus=menus)

    tile_kept = mock.call.tile(sog, graph)
    tile_left = mock.call.tile(sog, graph, solve_failed=True)
    assert steps() == [tile_kept, solve(tilings.menus)]
    assert steps(error=SolveError("failed by the test")) == [
        tile_kept,
        solve(tilings.menus),
        tile_left,
        mock.call.fallback(graph, SAFamily, menus={}),
    ]
    assert steps(planner_in_pass=True) == [solve({})]


@needs_ortools
def test_plan_passes_the_menus_to_the_candidates_and_the_builder():
    """The menus reach ``division_map``, which builds the candidates, and the
    build pass, which sets each op's menu on its node for the cost to price."""
    calls, menus = MagicMock(), {"buf0": (_D0,)}
    calls.divide.return_value = DivisionMap({}, set())
    calls.build.side_effect = StopIteration
    with (
        mock.patch.multiple(
            optimizer_module,
            validated_drain_plans=MagicMock(),
        ),
        mock.patch.object(Builder, "build_pass", calls.build),
        mock.patch.object(DivisionCandidates, "division_map", calls.divide),
        pytest.raises(StopIteration),
    ):
        graph = SimpleNamespace(operations=[])
        # Work division is left to the solve, which builds the candidates.
        sog = pins.build_optimization_graph(graph)
        pins.divide_later(sog, [])
        optimizer_module.BuildOptions().run(
            graph, sog, SPYRE_V1, _cpsat_solver(), menus
        )
    assert calls.divide.call_args.kwargs["span_overflow_menus"] is menus
    assert calls.build.call_args.kwargs["menus"] is menus


@needs_ortools
def test_a_candidate_off_the_menu_fails_the_solve_instead_of_the_compile():
    """If ``division_map`` gives an op with a menu a candidate off that menu
    (here the op became pinned after the filter ran), it raises ``SolveError``.
    The fallback then tiles with the planner's tilings, so the compile goes on."""
    op = SimpleNamespace(name="buf0", get_name=lambda: "buf0")
    pins = MagicMock(**{"return_value.reason.return_value": "user work_div hint"})
    with (
        config.patch({"auto_coarse_tiling": False}),
        mock.patch.multiple(
            divisions_module,
            _DivisionPins=pins,
            _fp8_matmul_consumer_seeds=lambda graph: {},
            _upstream_core_division=lambda graph, op: CoreDivisionAndTiling({}),
            legal_fixed_division=lambda op, divs, reason: divs,
        ),
        pytest.raises(SolveError, match="buf0: candidates off its span-overflow menu"),
    ):
        graph = SimpleNamespace(operations=[op])
        DivisionCandidates(_cpsat_solver()).division_map(
            graph,
            program=LoopProgram(graph),
            span_overflow_menus={"buf0": (_D0,)},
        )


@pytest.mark.parametrize("auto", [False, True])
def test_an_op_with_a_menu_is_offered_its_menu(auto):
    """Whatever ``auto_coarse_tiling`` says, and with no untiled option: neither
    the untiled frame nor auto tiling's options are enumerated."""
    from torch._inductor.ir import ComputedBuffer, Pointwise

    op = MagicMock(spec=ComputedBuffer, data=MagicMock(spec=Pointwise))
    owner = MagicMock(spec=DivisionCandidates)
    enumerate_splits = MagicMock(return_value=[{}])
    with (
        config.patch({"auto_coarse_tiling": auto}),
        mock.patch.multiple(
            divisions_module,
            enumerate_work_division_candidates=enumerate_splits,
            _core_division=lambda op,
            splits,
            tiling,
            tile_splits: CoreDivisionAndTiling(splits, tiling=tiling),
        ),
        mock.patch.object(
            coarse_tiling,
            "try_resolve_tile_axis_loop_vars",
            lambda op, spec: (["d"] * len(spec.axes), None),
        ),
    ):
        divisions, _ = DivisionCandidates._enumerate_core_divisions(
            owner, op, 4, tiling_menu=(_D0, _D1)
        )
    assert [d.tiling for d in divisions] == [_D0, _D1]
    assert enumerate_splits.mock_calls == [
        mock.call(op, 4, tiling=tiling) for tiling in (_D0, _D1)
    ]
    owner._tiling_candidates.assert_not_called()


# The cases the planner already rejects, and why. A replacement keeps rejecting them.
REJECTED = {
    # A matmul too large for one level nests two (``[4, 4]``). The lowering builds
    # one standalone loop per group, so the group is refused (#6088).
    # TODO: when nested loops are supported these become positive tests of the
    # two-level group; at 8 MB it compiled before the rejection and matched fp32 to
    # 4e-3.
    **{
        f"matmul_needing_two_levels_at_{mb}mb": (
            lambda a, b: a @ b,
            [(4096, 4096)] * 2,
            mb * MB,
            r"nested loop tiling is not supported.*#6088",
        )
        for mb in (4, 8)
    },
    # The second matmul's tiled dim cannot be joined to its producer's group.
    "bmm_chain": (
        lambda a, b, c: torch.bmm(torch.bmm(a, b), c),
        [(4, 2048, 64), (4, 64, 256), (4, 256, 64)],
        512 * 1024,
        "it reads auto-tiled producer",
    ),
    # A pointwise op larger than the planner's one tile level can hold. The pass
    # does not tile it further, and the post-planning span check rejects what
    # remains. The solve also has every other tiling that fits, and compiles it
    # (REJECTED_BY_THE_PASS).
    "pointwise_needing_two_levels": (
        lambda a, b: a + b,
        [(4096, 4096)] * 2,
        4 * MB,
        "per-core tensor span",
    ),
}


# The cases only the pass rejects. It applies the planner's tilings alone; the
# solve compiles these (test_the_solve_compiles_the_op_the_pass_rejects).
REJECTED_BY_THE_PASS = {"pointwise_needing_two_levels"}


@pytest.mark.parametrize("case", sorted(REJECTED))
@expects_raise
def test_an_unsupported_graph_is_rejected(case):
    fn, shapes, limit, message = REJECTED[case]
    args = [_shaped(shape, seed) for seed, shape in enumerate(shapes)]
    in_solve = case not in REJECTED_BY_THE_PASS
    with pytest.raises(InductorError, match=message):
        compile_span_overflow(fn, args, limit, in_solve=in_solve)


@needs_ortools
@pytest.mark.parametrize("case", sorted(REJECTED_BY_THE_PASS))
def test_the_solve_compiles_the_op_the_pass_rejects(case):
    """The planner's tiling leaves a span over the limit, but the solve also has
    every other one-level tiling that fits. It tiles the op with one of them, in
    one loop, and the result is right.

    The trip count is not pinned: it is the fewest tiles of a tiling that fits,
    which depends on the device layouts."""
    fn, shapes, limit, _ = REJECTED[case]
    args = [_shaped(shape, seed) for seed, shape in enumerate(shapes)]
    with config.patch(_CPSAT):
        compiled = compile_span_overflow(fn, args, limit)
    assert compiled.paths == ["solve"], (compiled.paths, compiled.kept)
    assert len(compiled.groups) == 1, compiled.groups
    ops, kinds, counts = compiled.groups[0]
    assert (ops, kinds, len(counts)) == (1, ["Pointwise"], 1), compiled.groups
    assert counts[0] > 1, compiled.groups
    assert _matches(compiled.added, ["op", r"coarse_tile_copy_"]), compiled.added
    # The tolerance of _compile_and_check, for the same inputs.
    reference = fn(*[a.float() for a in args])
    assert _relative_error(compiled.outputs, reference) < 2e-2


def test_only_groups_of_one_level_are_accepted():
    """A nested group is refused even among flat ones, and the message names the
    caller and the group's ops."""
    a, b = _stand_in("buf0"), _stand_in("buf1")
    flat = ([a], [(0, 4)])
    for groups in ([], [flat], [flat, ([a], [(1, 2)])]):
        reject_nested_loops(groups, "x")
    with pytest.raises(
        Unsupported, match=r"my pass: nested loop tiling.*buf0, buf1.*#6088"
    ):
        reject_nested_loops([([a, b], [(0, 4), (1, 4)])], "my pass")
    with pytest.raises(Unsupported, match="3 levels over buf1"):
        reject_nested_loops([flat, ([b], [(1, 2), (2, 2), (3, 2)])], "x")


def test_the_allocator_asks_the_enumerator_for_one_level_only():
    """The SA co-optimizer raises rather than falls back when the apply refuses a
    tiling, so the search must not offer one the lowering will refuse (#6088).

    Runs the two real entry points of ``DivisionCandidates``, ``_tiling_candidates``
    (the menu) and ``division_space`` (the solver's tiling space), on a stand-in
    ``self`` whose solver takes both, with
    the enumerator mocked. Each must reach it, and pass that bound. The enumerator's
    own behaviour at ``max_dims=1`` is tested in
    ``test_enumerate_tilings.test_max_dims_one_gives_no_nested_specs``."""
    from types import SimpleNamespace

    from torch_spyre._inductor.optimizer.tiling import TileSpec
    from torch_spyre._inductor.wsr import enumerate_tilings

    op = SimpleNamespace(
        loop_member=None, get_operation_name=lambda: "buf0", get_name=lambda: "buf0"
    )
    candidates = SimpleNamespace(
        solver=SimpleNamespace(tilings_from_menu=True, chooses_tilings=True)
    )
    calls = MagicMock()
    calls.options.return_value = [TileSpec()]
    calls.space.return_value = None
    with (
        config.patch({"auto_coarse_tiling": True}),
        mock.patch.multiple(
            enumerate_tilings,
            enumerate_tile_options=calls.options,
            build_tiling_space=calls.space,
        ),
        mock.patch.object(divisions_module, "op_short_name", lambda o: "pointwise"),
    ):
        DivisionCandidates._tiling_candidates(candidates, op, 4)
        DivisionCandidates.division_space(candidates, op)

    assert MAX_SEARCH_TILE_DEPTH == 1
    assert calls.mock_calls == [
        mock.call.options(op, max_dims=1, readers=()),
        mock.call.space(op, max_dims=1, readers=()),
    ]


def test_no_third_enumerator_call_in_the_allocator_escapes_the_bound():
    """The test above covers the two known call sites. This is the structural
    backstop for a new one: every call to the enumerator in the optimizer package
    must pass ``max_dims=MAX_SEARCH_TILE_DEPTH``, and so must the two in
    ``coarse_tiling.py``: the one that builds the tiling space the span-overflow
    menus are checked against, and the one that generates their candidates.
    (``enumerate_tilings.py`` calls itself with the bound it was given, and
    these are its only other callers.)"""
    import ast

    def enumerator_calls(path):
        return [
            node
            for node in ast.walk(ast.parse(Path(path).read_text()))
            if isinstance(node, ast.Call)
            and getattr(node.func, "id", getattr(node.func, "attr", None))
            in ("enumerate_tile_options", "build_tiling_space")
        ]

    package = Path(optimizer_module.__file__).parent
    calls = [c for path in package.rglob("*.py") for c in enumerator_calls(path)]
    assert len(calls) == 2, [ast.unparse(c)[:60] for c in calls]
    menu_calls = enumerator_calls(coarse_tiling.__file__)
    assert len(menu_calls) == 2, [ast.unparse(c)[:60] for c in menu_calls]
    for call in calls + menu_calls:
        bound = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}.get("max_dims")
        assert bound == "MAX_SEARCH_TILE_DEPTH", ast.unparse(call)


@pytest.mark.parametrize("limit", [256 * 1024, 16 * 1024], ids=["256KB", "16KB"])
def test_a_nested_for_each_tile_loop_is_not_affected(limit):
    """for_each_tile builds its own nests and never reaches the rejection.

    ``span_overflow_groups`` skips an op that carries ``dim_hints``, which the
    ``for_each_tile`` lowering stamps, so no group forms over a loop body however
    low the limit goes (16 KB tempts it to tile everything: each tensor here is
    128 KB or less). The test checks that directly: no group formed, so there was
    nothing for ``reject_nested_loops`` to refuse, and the nest is intact and right.

    The 256 KB case is a control (nothing overflows). The 16 KB case is the one
    with power: with that skip removed the planner groups the loop body and the
    compile fails with "group (1,) would overwrite the existing loop_member of
    while_loop_body_graph_0_0_op5"."""
    from for_each_tile_fixtures import nested_split_m_then_k_fn

    x = _shaped((256, 256), 0)
    y = _shaped((256, 64), 1)
    compiled = compile_span_overflow(nested_split_m_then_k_fn, [x, y], limit)
    assert compiled.groups == [], compiled.groups
    assert _relative_error(compiled.outputs, x.float() @ y.float()) < 2e-2
    # still two nested loops: the nest the for_each_tile lowering built is intact
    assert compiled.code.count("LoopSpec(") >= 2, compiled.code.count("LoopSpec(")


def _forced_one_level(levels, make_input, view=lambda x: x):
    """Compile ``abs(view(x)) + 1`` with the span-overflow plan forced to ``levels``
    (over the view's shape).

    Reads the generated code directly: ``compare_with_cpu``'s ``source_check`` is
    never called (it compares ``device == "spyre"`` where ``device`` is a
    ``torch.device``, which is ``False``), so a check passed there asserts nothing.
    Returns ``(fraction of elements more than 0.05 from fp32, loop count, trip
    counts)``. A wrong layout puts whole tiles in the wrong place, so the
    max-normalised error of the other helpers is misleading here."""
    from test_span_overflow_hint_analysis import _forced_span_plan

    torch.manual_seed(0xAFFE)
    x = make_input()
    fn = lambda x: torch.abs(view(x)) + 1  # noqa: E731
    reference = fn(x.float())
    torch._dynamo.reset()
    with (
        mock.patch(
            "torch_spyre._inductor.wsr.coarse_tile_span_overflow."
            "plan_span_overflow_tile",
            _forced_span_plan(tuple(view(x).shape), levels),
        ),
        config.patch({"sencores": 4, "ignore_span_overflow_hints": False}),
        torch._inductor.config.patch(force_disable_caches=True),
    ):
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        out, code = run_and_get_code(compiled, x.to(DEVICE_NAME))
    source = "\n".join(code)
    counts = sorted({int(c) for c in re.findall(r"count=sympify\('(\d+)'\)", source)})
    wrong = ((out.cpu().float() - reference).abs() > 0.05).float().mean().item()
    return wrong, source.count("LoopSpec("), counts


_PERMUTE_SHAPE = (8, 8, 64, 512)


def _plain():
    return torch.randn(*_PERMUTE_SHAPE, dtype=torch.float16)


def _permuted():
    return torch.randn(*_PERMUTE_SHAPE, dtype=torch.float16).permute(1, 0, 2, 3)


@pytest.mark.parametrize(
    "make_input, dim, count",
    [(_plain, 0, 8), (_plain, 1, 8), (_permuted, 0, 4)],
    ids=["plain_8_dim0", "plain_8_dim1", "permuted_4_dim0"],
)
def test_a_forced_one_level_plan_of_a_buffer_is_right(make_input, dim, count):
    """Controls for ``test_span_overflow_loop_terms.py``'s
    ``test_a_permuted_buffer_tiled_eight_ways_uses_its_own_stride``: the forced plan
    is applied (one loop with the forced trip count, read from the generated code)
    and the result is right for a plain buffer at 8 tiles and for the permuted
    buffer at 4."""
    wrong, loops, counts = _forced_one_level([(dim, count)], make_input)
    assert (loops, counts) == (1, [count]), (loops, counts)
    assert wrong == 0.0, wrong
