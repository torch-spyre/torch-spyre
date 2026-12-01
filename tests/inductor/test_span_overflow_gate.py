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
per-core span exceeds ``MAX_SPAN_BYTES`` (256 MB), which is why the real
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
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock

import pytest
import regex as re
import torch
from torch._inductor.exc import InductorError
from torch._inductor.utils import run_and_get_code

import torch_spyre  # noqa: F401  registers the "spyre" device
from torch_spyre._inductor import config
from torch_spyre._inductor import nonstick_dim_order, work_division
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.scratchpad import allocator as allocator_module
from torch_spyre._inductor.scratchpad import coarse_tiling, ilp_solver_ortools
from torch_spyre._inductor.scratchpad.coarse_tiling import MAX_SEARCH_TILE_DEPTH
from torch_spyre._inductor.scratchpad.plan_solver import SolveError, TileAxis, TileSpec
from torch_spyre._inductor.wsr import span_overflow_hint_analysis
from torch_spyre._inductor.wsr.coarse_tile import reject_nested_loops
from torch_spyre.constants import DEVICE_NAME

from utils_inductor import expects_raise

MB = 1024 * 1024


@contextlib.contextmanager
def span_limit(nbytes):
    """Lower ``MAX_SPAN_BYTES`` in every module that imported its own copy."""
    with (
        mock.patch.object(span_overflow_hint_analysis, "MAX_SPAN_BYTES", nbytes),
        mock.patch.object(work_division, "MAX_SPAN_BYTES", nbytes),
        mock.patch.object(nonstick_dim_order, "MAX_SPAN_BYTES", nbytes),
    ):
        yield


def _shaped(shape, seed):
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=generator) * 0.05).half()


class _Compiled:
    def __init__(self, outputs, groups, added, code, paths, kept):
        self.outputs = outputs
        self.groups = groups  # [(ops in group, [data type of each], [trip counts])]
        self.added = added  # names of ops the transform added, in order
        self.code = code  # normalised generated code
        # Who applied each group: "pass" (passes.py, before the solve or in a
        # failed solve's fallback) or "solve" (apply_tilings, after the solve).
        self.paths = paths
        # [(op name, why each candidate tiling was dropped)] for each op whose
        # menu came out empty, for the failure messages of the tests that check
        # who tiles a group.
        self.kept = kept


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

    def record_kept(op, hints, ctx):
        menu, refused = menu_of(op, hints, ctx)
        if not menu:
            kept.append((op.get_name(), refused))
        return menu, refused

    def spy(graph, groups, group_idx_offset=0):
        path = "solve" if in_solve_apply[0] else "pass"
        before = {op.get_operation_name() for op in graph.operations}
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
            for op in graph.operations
            if op.get_operation_name() not in before
        )
        return result

    # The one switch for who runs the planner: the pass and LX planning ask it.
    in_pass = mock.patch.object(
        allocator_module, "allocator_plans_span_overflow", lambda allocator, g: False
    )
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
    # (M, N). In 3-D it tiles M, so this chain is the one group of several ops
    # the CP-SAT solve can take (SOLVE_CASES).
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


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_current_lowering_on_a_compiled_span_overflow_graph(case):
    fn, shapes, limit, groups, patterns = CASES[case]
    args = [_shaped(shape, seed) for seed, shape in enumerate(shapes)]
    compiled = compile_span_overflow(fn, args, limit)

    assert compiled.groups == groups, compiled.groups
    assert _matches(compiled.added, patterns), (compiled.added, patterns)
    reference = fn(*[a.float() for a in args])
    # fp16 inputs scaled to 0.05 against an fp32 reference; the worst case here is
    # the K-tiled accumulation, about 4e-3. 2e-2 leaves headroom without hiding a
    # wrong tile or a NaN.
    assert _relative_error(compiled.outputs, reference) < 2e-2


# The cases whose groups the CP-SAT solve takes; the pass applies the others'.
# The pass keeps a K tile and a tiling of the stick dim, which the solve cannot
# take. The planner tiles every 2-D case on its stick dim (dim 1, the outermost
# device dim of (M, N); see the steps in test_span_overflow_loop_terms.py), so
# only the 3-D cases, tiled on M, go to the solve. A case missing here that the
# solve takes fails the test below, which checks every case.
SOLVE_CASES = {"pointwise_chain_3d", "bmm_output_tiled"}

_CPSAT = {
    "lx_planning": True,
    "co_optimizing_lx_planning": True,
    "layout_solver": "cpsat",
}

needs_ortools = pytest.mark.skipif(
    ilp_solver_ortools.cp_model is None,
    reason="the CP-SAT solve, which takes span-overflow tilings, needs ortools",
)


@needs_ortools
@pytest.mark.parametrize("case", sorted(CASES))
def test_the_solve_takes_the_groups_it_can_and_builds_the_same_loops(case):
    """The same planner groups, the same ops added and the same result, whether
    the pass applies a group before the solve or the solve applies it after."""
    fn, shapes, limit, groups, patterns = CASES[case]
    args = [_shaped(shape, seed) for seed, shape in enumerate(shapes)]
    with config.patch(_CPSAT):
        solved = compile_span_overflow(fn, args, limit)
        passed = compile_span_overflow(fn, args, limit, in_solve=False)

    tiled_by = "solve" if case in SOLVE_CASES else "pass"
    assert passed.paths == ["pass"] * len(groups), passed.paths
    assert solved.paths == [tiled_by] * len(groups), (solved.paths, solved.kept)
    assert solved.groups == passed.groups == groups, (solved.groups, passed.groups)
    assert _matches(solved.added, patterns), (solved.added, patterns)
    reference = fn(*[a.float() for a in args])
    # As in test_the_current_lowering_on_a_compiled_span_overflow_graph.
    assert _relative_error(solved.outputs, reference) < 2e-2


@needs_ortools
def test_a_failed_solve_applies_the_groups_left_to_it():
    """When the solve fails, the groups left to it are applied before greedy
    placement, by the pass's own apply, so the compile still tiles them."""
    fn, shapes, limit, groups, patterns = CASES["pointwise_chain_3d"]
    args = [_shaped(shape, seed) for seed, shape in enumerate(shapes)]
    offered = []

    def fail(solver, cost_expr):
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
            ilp_solver_ortools.CpSatLayoutSolver,
            "plan_layout_and_core_divisions",
            fail,
        ),
    ):
        compiled = compile_span_overflow(fn, args, limit)

    # The solve was offered the chain's two tiled ops, and failed.
    assert len(offered) == 1 and len(offered[0]) == 2, (offered, compiled.kept)
    assert compiled.paths == ["pass"], compiled.paths
    assert compiled.groups == groups, compiled.groups
    assert _matches(compiled.added, patterns), (compiled.added, patterns)
    reference = fn(*[a.float() for a in args])
    assert _relative_error(compiled.outputs, reference) < 2e-2


@needs_ortools
def test_only_cpsat_with_ortools_takes_span_overflow_tilings():
    """The predicate asks ``select_allocator``, so this states the outcome
    independently: only CP-SAT with ortools takes the menus, only with
    span-overflow tiling and LX planning on, and only on a graph without sharded
    placements, which the shard plan must see tiled."""
    on = {"ignore_span_overflow_hints": False, "lx_planning": True}
    cases = [  # (config changes, ortools present, expected)
        ({"layout_solver": "cpsat"}, True, True),
        # Without ortools this builds the exhaustive search, which takes no menus.
        ({"layout_solver": "cpsat", "allow_exhaustive_search": True}, False, False),
        ({"layout_solver": "simulated_annealing"}, True, False),
        ({"layout_solver": "cpsat", "ignore_span_overflow_hints": True}, True, False),
        ({"layout_solver": "cpsat", "lx_planning": False}, True, False),
    ]
    decides = allocator_module.solve_decides_span_overflow_tiling
    for changes, with_ortools, expected in cases:
        cp_model = ilp_solver_ortools.cp_model if with_ortools else None
        with (
            config.patch({**on, **changes}),
            mock.patch.object(ilp_solver_ortools, "cp_model", cp_model),
        ):
            assert decides(SimpleNamespace()) == expected, changes
    sharded = SimpleNamespace(_spyre_sharded_placements={"x": object()})
    with config.patch({**on, "layout_solver": "cpsat"}):
        assert not decides(sharded)


def _stand_in(name):
    reads = SimpleNamespace(reads=[])
    return SimpleNamespace(
        get_name=lambda: name,
        get_operation_name=lambda: name,
        get_read_writes=lambda: reads,
    )


def test_a_group_is_left_to_the_solve_only_whole():
    """A member with an empty menu keeps its whole group out of the solve: it is
    tiled with the planner's tilings. The other groups' ops get their menus."""
    spec = TileSpec((TileAxis(host_dim=0, count=2),))
    ops = [_stand_in(name) for name in ("buf0", "buf1", "buf2")]
    groups = [(ops[:2], [(10000, 2)]), (ops[2:], [(10001, 2)])]
    hints = [(op, [object()]) for op in ops]

    def menu(op, hints, ctx):
        refused = ([], ["d0:2: a restickify"])
        return refused if op.get_name() == "buf1" else ([spec], [])

    with (
        mock.patch.object(
            coarse_tiling, "span_overflow_groups", lambda graph: (groups, hints)
        ),
        mock.patch.object(coarse_tiling, "_SolveTilingContext", lambda graph: None),
        mock.patch.object(coarse_tiling, "_span_overflow_menu", menu),
    ):
        tilings = coarse_tiling.span_overflow_tilings(SimpleNamespace(operations=ops))

    assert tilings.kept == groups[:1]
    assert tilings.left == groups[1:]
    assert tilings.menus == {"buf2": (spec,)}
    assert tilings.dim_hint_assignments == hints


_D0, _D1 = (TileSpec((TileAxis(host_dim=dim, count=2),)) for dim in (0, 1))


def _menu_of(candidates, *, op_refusal=None, tiling_refusals=None):
    """``_span_overflow_menu`` on a stand-in op, with the planner's tiling ``_D0``,
    the given candidates and the given refusals."""
    tiling_refusals = tiling_refusals or {}
    with (
        mock.patch.object(
            coarse_tiling, "_planner_tiling", lambda op, hints: (_D0, None)
        ),
        mock.patch.object(
            coarse_tiling,
            "_span_overflow_candidates",
            lambda op, planned: candidates,
        ),
        mock.patch.object(coarse_tiling, "_op_refusal", lambda op, ctx: op_refusal),
        mock.patch.object(
            coarse_tiling,
            "_tiling_refusal",
            lambda op, spec, ctx: tiling_refusals.get(spec),
        ),
    ):
        return coarse_tiling._span_overflow_menu(_stand_in("buf0"), [], None)


def test_the_menu_keeps_each_candidate_the_solve_can_take():
    """Each candidate is checked on its own and the menu keeps their order. A
    refusal on the op drops every candidate, whatever the tiling checks say."""
    stick = {_D0: "the stick dim"}
    assert _menu_of([_D0, _D1], tiling_refusals=stick) == (
        [_D1],
        ["d0:2: the stick dim"],
    )
    assert _menu_of([_D1, _D0]) == ([_D1, _D0], [])
    assert _menu_of([_D0, _D1], op_refusal="a restickify") == (
        [],
        ["d0:2: a restickify", "d1:2: a restickify"],
    )


def test_the_candidates_are_the_planners_tiling_alone():
    """The generator is a TODO: it offers the planner's tiling, or nothing when
    the planner's hints name no single axis."""
    op = _stand_in("buf0")
    assert coarse_tiling._span_overflow_candidates(op, _D0) == [_D0]
    assert coarse_tiling._span_overflow_candidates(op, None) == []


def test_a_k_tile_is_refused_before_anything_reads_the_op():
    """The solve builds no accumulator nest for a reduction-range tile."""
    k_tile = TileSpec((TileAxis(host_dim=0, count=8, is_reduction=True),))
    reason = coarse_tiling._tiling_refusal(None, k_tile, None)
    assert reason == "a reduction-range (K) tile"


def test_tiling_with_the_planner_defers_the_ops_it_adds():
    """``apply_planner_tilings`` tiles the groups with the planner's hints. When
    it runs after work division was deferred, the ops the tiling adds join the
    deferred set, as they would have when the pass tiled before work division.
    With no groups it does nothing."""
    from torch._inductor.ir import ComputedBuffer, Pointwise

    added = MagicMock(spec=ComputedBuffer, data=MagicMock(spec=Pointwise))
    added.get_name.return_value = "coarse_tile_copy_buf2"
    a, b = _stand_in("buf1"), _stand_in("buf2")
    graph = SimpleNamespace(operations=[a, b])
    setattr(graph, work_division._DEFERRED_WORK_DIVISION, {"buf1", "buf2"})
    group = ([a, b], [(10001, 2)])
    hints = [(a, ["buf1"]), (b, ["buf2"])]
    tiled = []

    def tile(graph, groups, hints):
        tiled.append((groups, hints))
        graph.operations.append(added)

    with mock.patch.object(coarse_tiling, "_tile_planner_groups", tile):
        coarse_tiling.apply_planner_tilings(graph, [group], hints)
        coarse_tiling.apply_planner_tilings(graph, [], hints)

    assert tiled == [([group], hints)]
    deferred = work_division.deferred_work_division(graph)
    assert deferred == {"buf1", "buf2", "coarse_tile_copy_buf2"}


_TILINGS = coarse_tiling.SpanOverflowTilings(
    menus={"buf0": (_D0,)},
    left=[("left",)],
    kept=[("kept",)],
    dim_hint_assignments=[("op", [])],
)


@contextlib.contextmanager
def _planning_steps(plans_span_overflow, *, solve_fails):
    """Stand in for every step of ``scratchpad_planning``, and yield the
    allocator and the list of the steps it runs, in order."""
    with config.patch(_CPSAT):
        allocator = allocator_module.select_allocator()
    steps = []

    def plan(graph, *, lx_relayout_plans, span_overflow_menus):
        steps.append(("solve", graph, span_overflow_menus))
        if solve_fails:
            raise SolveError("failed by the test")

    def tile(graph, groups, hints):
        steps.append(("tile", graph, groups, hints))

    with (
        mock.patch.object(
            allocator_module,
            "allocator_plans_span_overflow",
            lambda a, g: plans_span_overflow,
        ),
        mock.patch.object(
            allocator_module, "span_overflow_tilings", lambda g: _TILINGS
        ),
        mock.patch.object(allocator_module, "apply_planner_tilings", tile),
        mock.patch.object(allocator, "plan_allocation", plan),
        mock.patch.object(
            allocator_module,
            "divide_deferred_ops",
            lambda graph: steps.append(("divide", graph)),
        ),
        mock.patch.object(
            allocator_module.ScratchpadAllocator,
            "plan_allocation",
            lambda self, graph: steps.append(("greedy", graph)),
        ),
    ):
        yield allocator, steps


@needs_ortools
def test_lx_planning_tiles_what_the_solve_cannot_take_and_passes_the_menus():
    """Under CP-SAT ``scratchpad_planning`` runs the span-overflow planner. It
    tiles the kept groups with the planner's tilings, then passes the menus of
    the others to ``plan_allocation``. It stores nothing on the allocator."""
    graph = object()
    with _planning_steps(True, solve_fails=False) as (allocator, steps):
        before = dict(vars(allocator))
        allocator_module.scratchpad_planning(graph, allocator, lx_relayout_plans=[])
        assert vars(allocator) == before
    assert steps == [
        ("tile", graph, _TILINGS.kept, _TILINGS.dim_hint_assignments),
        ("solve", graph, _TILINGS.menus),
    ]

    # When the pass runs the planner, LX planning does not.
    with _planning_steps(False, solve_fails=False) as (allocator, steps):
        allocator_module.scratchpad_planning(graph, allocator, lx_relayout_plans=[])
    assert steps == [("solve", graph, {})]


@needs_ortools
def test_a_failed_solve_tiles_what_was_left_to_it_then_divides():
    """If the solve fails, the groups left to it are tiled with the planner's
    tilings, then the work division the solve left is done, then greedy
    placement runs."""
    graph = object()
    with _planning_steps(True, solve_fails=True) as (allocator, steps):
        allocator_module.scratchpad_planning(graph, allocator, lx_relayout_plans=[])

    hints = _TILINGS.dim_hint_assignments
    assert steps == [
        ("tile", graph, _TILINGS.kept, hints),
        ("solve", graph, _TILINGS.menus),
        ("tile", graph, _TILINGS.left, hints),
        ("divide", graph),
        ("greedy", graph),
    ]


@needs_ortools
def test_plan_allocation_passes_the_menus_to_the_candidates_and_the_solve():
    """The menus reach ``_division_map``, which builds the candidates, and
    ``_solve``, which prices them."""
    with config.patch(_CPSAT):
        allocator = allocator_module.select_allocator()
    menus = {"buf0": (_D0,)}
    division_map = allocator_module._DivisionMap({}, set())
    with (
        mock.patch.object(allocator_module, "validated_drain_plans", return_value={}),
        mock.patch.object(
            allocator, "_determine_in_place_division_invariant", return_value={}
        ),
        mock.patch.object(
            allocator, "_division_map", return_value=division_map
        ) as divide,
        mock.patch.object(allocator, "_build_cd_bound_buffers", return_value=[]),
        mock.patch.object(allocator, "_build_solver"),
        mock.patch.object(allocator, "_solve", side_effect=StopIteration) as solve,
        pytest.raises(StopIteration),
    ):
        allocator.plan_allocation(
            SimpleNamespace(operations=[]), span_overflow_menus=menus
        )
    assert divide.call_args.kwargs["span_overflow_menus"] is menus
    assert solve.call_args.kwargs["span_overflow_menus"] is menus


@needs_ortools
def test_a_candidate_off_the_menu_fails_the_solve_instead_of_the_compile():
    """If ``_division_map`` gives an op with a menu a candidate off that menu
    (here the op became pinned after the filter ran), it raises ``SolveError``.
    The fallback then tiles with the planner's tilings, so the compile goes on."""
    from torch_spyre._inductor.scratchpad.plan_solver import CoreDivision

    with config.patch(_CPSAT):
        allocator = allocator_module.select_allocator()
    op = SimpleNamespace(name="buf0", get_name=lambda: "buf0")
    pins = allocator_module._DivisionPins
    with (
        config.patch({"auto_coarse_tiling": False}),
        mock.patch.object(
            allocator_module, "_find_distinct_matmul_splits", return_value=((), ())
        ),
        mock.patch.object(
            allocator_module, "_fp8_matmul_consumer_seeds", lambda graph: {}
        ),
        mock.patch.object(pins, "__init__", lambda self, graph, **kwargs: None),
        mock.patch.object(pins, "reason", lambda self, op: "user work_div hint"),
        mock.patch.object(
            allocator_module, "_upstream_core_division", return_value=CoreDivision({})
        ),
        mock.patch.object(
            allocator_module, "_legal_fixed_division", lambda op, divs, reason: divs
        ),
        pytest.raises(SolveError, match="buf0: candidates off its span-overflow menu"),
    ):
        allocator._division_map(
            SimpleNamespace(operations=[op]),
            allow_deferred_read_candidates=True,
            span_overflow_menus={"buf0": (_D0,)},
        )


def test_an_op_with_a_menu_is_offered_its_menu():
    """Whatever ``auto_coarse_tiling`` says, and with no untiled option: neither
    the untiled frame nor auto tiling's options are enumerated."""
    from torch._inductor.ir import ComputedBuffer, Pointwise
    from torch_spyre._inductor.scratchpad.plan_solver import CoreDivision

    op = MagicMock(spec=ComputedBuffer, data=MagicMock(spec=Pointwise))
    owner = MagicMock(spec=allocator_module.CoOptimizingAllocator)
    enumerated = []

    def enumerate_splits(op, max_cores, tiling=None):
        enumerated.append(tiling)
        return [{}]

    with (
        mock.patch.object(
            allocator_module, "enumerate_work_division_candidates", enumerate_splits
        ),
        mock.patch.object(
            coarse_tiling,
            "try_resolve_tile_axis_loop_vars",
            lambda op, spec: (["d"] * len(spec.axes), None),
        ),
        mock.patch.object(
            allocator_module,
            "_core_division",
            lambda op, splits, tiling, tile_splits: CoreDivision(splits, tiling=tiling),
        ),
    ):
        for auto in (False, True):
            enumerated.clear()
            with config.patch({"auto_coarse_tiling": auto}):
                divisions, _ = (
                    allocator_module.CoOptimizingAllocator._enumerate_core_divisions(
                        owner, op, 4, tiling_menu=(_D0, _D1)
                    )
                )
            assert [d.tiling for d in divisions] == [_D0, _D1]
            assert enumerated == [_D0, _D1]
    owner._tiling_candidates.assert_not_called()


@expects_raise
def test_a_two_level_group_is_rejected():
    """A matmul too large for one level nests two (``[4, 4]``). The lowering builds
    one standalone loop per group, so the group is refused (#6088).

    TODO: when nested loops are supported this becomes a positive test of the
    two-level group; the case compiled before the rejection and matched fp32 to
    4e-3."""
    args = [_shaped((4096, 4096), seed) for seed in range(2)]
    with pytest.raises(
        InductorError, match=r"nested loop tiling is not supported.*#6088"
    ):
        compile_span_overflow(lambda a, b: a @ b, args, 8 * MB)


# The cases the planner already rejects, and why. A replacement keeps rejecting them.
REJECTED = {
    # The second matmul's tiled dim cannot be joined to its producer's group.
    "bmm_chain": (
        lambda a, b, c: torch.bmm(torch.bmm(a, b), c),
        [(4, 2048, 64), (4, 64, 256), (4, 256, 64)],
        512 * 1024,
        "it reads auto-tiled producer",
    ),
    # A pointwise op larger than one tile level can hold is not tiled further, and
    # the post-planning span check rejects what remains.
    "pointwise_needing_two_levels": (
        lambda a, b: a + b,
        [(4096, 4096)] * 2,
        4 * MB,
        "per-core tensor span",
    ),
}


@pytest.mark.parametrize("case", sorted(REJECTED))
@expects_raise
def test_an_unsupported_graph_is_rejected(case):
    fn, shapes, limit, message = REJECTED[case]
    args = [_shaped(shape, seed) for seed, shape in enumerate(shapes)]
    with pytest.raises(InductorError, match=message):
        compile_span_overflow(fn, args, limit)


class _NamedOp:
    def __init__(self, name):
        self._name = name

    def get_name(self):
        return self._name


def test_one_level_groups_are_accepted_and_the_check_does_nothing():
    ops = [_NamedOp("buf0")]
    reject_nested_loops([], "x")
    reject_nested_loops([(ops, [(0, 4)])], "x")
    reject_nested_loops([(ops, [(0, 4)]), (ops, [(1, 2)])], "x")


def test_a_group_with_two_levels_is_rejected_naming_the_caller_and_the_ops():
    ops = [_NamedOp("buf0"), _NamedOp("buf1")]
    with pytest.raises(
        Unsupported, match=r"my pass: nested loop tiling.*buf0, buf1.*#6088"
    ):
        reject_nested_loops([(ops, [(0, 4), (1, 4)])], "my pass")


def test_one_nested_group_among_flat_ones_is_still_found():
    flat = [_NamedOp("buf0")]
    nested = [_NamedOp("buf1")]
    with pytest.raises(Unsupported, match="3 levels over buf1"):
        reject_nested_loops([(flat, [(0, 2)]), (nested, [(1, 2), (2, 2), (3, 2)])], "x")


def test_the_allocator_asks_the_enumerator_for_one_level_only():
    """The SA co-optimizer raises rather than falls back when the apply refuses a
    tiling, so the search must not offer one the lowering will refuse (#6088).

    Calls the allocator's two real entry points, ``_tiling_candidates`` (the menu)
    and ``_division_space`` (the solver's tiling space), on a stand-in ``self``, with
    the enumerator mocked, and checks the ``max_dims`` each one passes. The
    enumerator's own behaviour at ``max_dims=1`` is tested in
    ``test_enumerate_tilings.test_max_dims_one_gives_no_nested_specs``."""
    from types import SimpleNamespace

    from torch_spyre._inductor.scratchpad.allocator import CoOptimizingAllocator
    from torch_spyre._inductor.scratchpad.plan_solver import TileSpec
    from torch_spyre._inductor.wsr import enumerate_tilings

    calls = []

    def fake_options(op, **kwargs):
        calls.append(("enumerate_tile_options", kwargs.get("max_dims")))
        return [TileSpec()]

    def fake_space(op, **kwargs):
        calls.append(("build_tiling_space", kwargs.get("max_dims")))
        return None

    op = SimpleNamespace(
        loop_member=None, get_operation_name=lambda: "buf0", get_name=lambda: "buf0"
    )
    allocator = SimpleNamespace(
        _tilings_from_menu=True,
        _prescribed_ops=(),
        _readers_by_name={},
        _get_op_name=lambda o: "pointwise",
        _solver_chooses_tilings=True,
    )
    with (
        config.patch({"auto_coarse_tiling": True}),
        mock.patch.object(enumerate_tilings, "enumerate_tile_options", fake_options),
        mock.patch.object(enumerate_tilings, "build_tiling_space", fake_space),
    ):
        CoOptimizingAllocator._tiling_candidates(allocator, op, 4)
        CoOptimizingAllocator._division_space(allocator, op)

    assert MAX_SEARCH_TILE_DEPTH == 1
    assert calls == [
        ("enumerate_tile_options", MAX_SEARCH_TILE_DEPTH),
        ("build_tiling_space", MAX_SEARCH_TILE_DEPTH),
    ], calls


def test_no_third_enumerator_call_in_the_allocator_escapes_the_bound():
    """The test above covers the two known call sites. This is the structural
    backstop for a new one: every call to the enumerator in ``allocator.py`` must
    pass ``max_dims=MAX_SEARCH_TILE_DEPTH``, and so must the one in
    ``coarse_tiling.py``, which builds the tiling space the span-overflow menus
    are checked against. (``enumerate_tilings.py`` calls itself with the bound it
    was given, and these two modules are its only other callers.)"""
    import ast
    import inspect

    from torch_spyre._inductor.scratchpad import allocator

    def enumerator_calls(module):
        return [
            node
            for node in ast.walk(ast.parse(inspect.getsource(module)))
            if isinstance(node, ast.Call)
            and getattr(node.func, "id", getattr(node.func, "attr", None))
            in ("enumerate_tile_options", "build_tiling_space")
        ]

    calls = enumerator_calls(allocator)
    assert len(calls) == 2, [ast.unparse(c)[:60] for c in calls]
    menu_calls = enumerator_calls(coarse_tiling)
    assert len(menu_calls) == 1, [ast.unparse(c)[:60] for c in menu_calls]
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


def _forced_one_level(shape, levels, make_input):
    """Compile ``abs(x) + 1`` with the span-overflow plan forced to ``levels``.

    Reads the generated code directly: ``compare_with_cpu``'s ``source_check`` is
    never called (it compares ``device == "spyre"`` where ``device`` is a
    ``torch.device``, which is ``False``), so a check passed there asserts nothing.
    Returns ``(fraction of elements more than 0.05 from fp32, loop count, trip
    counts)``. A wrong layout puts whole tiles in the wrong place, so the
    max-normalised error of the other helpers is misleading here."""
    from test_span_overflow_hint_analysis import _forced_span_plan

    torch.manual_seed(0xAFFE)
    x = make_input()
    reference = torch.abs(x.float()) + 1
    torch._dynamo.reset()
    with (
        mock.patch(
            "torch_spyre._inductor.wsr.coarse_tile_span_overflow."
            "plan_span_overflow_tile",
            _forced_span_plan(shape, levels),
        ),
        config.patch({"sencores": 4, "ignore_span_overflow_hints": False}),
        torch._inductor.config.patch(force_disable_caches=True),
    ):
        compiled = torch.compile(
            lambda x: torch.abs(x) + 1, backend="inductor", fullgraph=True
        )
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
    "make_input, levels, trips",
    [
        (_plain, [(0, 8)], [8]),
        (_plain, [(1, 8)], [8]),
        (_permuted, [(0, 4)], [4]),
    ],
    ids=["plain_8_dim0", "plain_8_dim1", "permuted_4_dim0"],
)
def test_a_forced_one_level_plan_of_a_buffer_is_right(make_input, levels, trips):
    """Controls for the permuted test below: the forced plan is applied (one loop
    with the forced trip count, read from the generated code) and the result is
    right for a plain buffer at 8 tiles and for the permuted buffer at 4."""
    wrong, loops, counts = _forced_one_level(_PERMUTE_SHAPE, levels, make_input)
    assert (loops, counts) == (1, trips), (loops, counts)
    assert wrong == 0.0, wrong


@pytest.mark.parametrize("dim", [0, 1])
def test_a_permuted_buffer_tiled_eight_ways_at_one_level_is_right(dim):
    """The stride coincidence of ``test_permuted_same_size_dims_tile_numeric``: the
    tile count equals the size of the two leading dims. Reached with one level when
    the plan is forced (the planner picks ``[4, 4]``, which is right and is that
    test, refused today because it nests).

    Host dim 0 of this buffer tiled 8 ways is squeezed to extent 1 in the copy-out.
    Its per-trip advance was taken as the product of the sizes to its right (262144,
    which is dim 1's stride), where the buffer's own stride is 32768, so tiles 1 to 7
    were written to the wrong place (#6093). It is now the buffer's stride."""
    wrong, loops, counts = _forced_one_level(_PERMUTE_SHAPE, [(dim, 8)], _permuted)
    assert (loops, counts) == (1, [8]), (loops, counts)
    assert wrong == 0.0, wrong
