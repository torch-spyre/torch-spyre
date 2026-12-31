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

import os
import unittest
from unittest.mock import MagicMock, patch
from unittest.mock import patch as mock_patch

import pytest
import regex as re
import torch
from sympy import Integer
from torch import fx
from torch._inductor.dependencies import MemoryDep, StarDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import ComputedBuffer, FlexibleLayout, Pointwise
from torch._inductor.scheduler import (
    ExternKernelSchedulerNode,
    FusedSchedulerNode,
    SchedulerNode,
)
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.utils import fresh_cache, run_and_get_code
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet
from loop_stub_ops import _Op
from utils_inductor import mock_backend_compiler

from torch_spyre._C import ElementArrangement, SpyreTensorLayout
from torch_spyre._inductor import config
from torch_spyre._inductor.hbm_pool_planning import Allocator, hbm_pool_planning
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.loop_node import (
    LoopCarryRecord,
    LoopCountSource,
    LoopNode,
)
from torch_spyre._inductor.scheduler import CountedLoopSchedulerNode
from torch_spyre.ops.fallbacks import register_fallback

# Paths to mock for disabling actual device kernel execution.
_LAUNCH_JOBPLAN = "torch_spyre.execution.kernel_runner.launch_jobplan"
_PREPARE_KERNEL = "torch_spyre.execution.kernel_runner.prepare_kernel"


def _standalone_alloc_lines(src: str, shape: str) -> list[str]:
    """Wrapper lines allocating a standalone tensor of host shape `shape`."""
    return [
        line
        for line in src.splitlines()
        if "spyre_empty_with_layout(" in line and f"({shape})" in line
    ]


def _unbound_dels(src: str) -> list[str]:
    """Names `del`-ed in the wrapper without a prior `name = ...` binding."""
    assigned: set[str] = set()
    unbound: list[str] = []
    for line in src.splitlines():
        stripped = line.strip()
        if m := re.match(r"(buf\d+)\s*=", stripped):
            assigned.add(m.group(1))
        for name in re.findall(r"\bdel (buf\d+)\b", stripped):
            if name not in assigned:
                unbound.append(name)
    return unbound


@torch.library.custom_op("spyre::test_host_copy", mutates_args=())
def _host_copy(x: torch.Tensor) -> torch.Tensor:
    """A copy that always runs on the host, splitting a compiled graph's bundles.

    The bundle-boundary tests need an op that falls back to the host. A real
    op on the fallback list leaves it once it gains a Spyre implementation, so
    these tests own one instead.
    """
    return x.clone()


@_host_copy.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


@register_fallback(["spyre::test_host_copy"])
def _host_copy_fallback(x, **kwargs):
    return x.clone()


class TestAllocator(unittest.TestCase):
    """Unit tests for Allocator.allocate's overflow-fallback behavior."""

    def test_allocate_within_budget_succeeds(self):
        allocator = Allocator(100)
        self.assertEqual(allocator.allocate(60), 0)

    def test_allocate_past_budget_returns_none(self):
        allocator = Allocator(100)
        self.assertIsNone(allocator.allocate(101))

    def test_failed_allocate_leaves_state_untouched(self):
        """A rejected allocate() must not advance pool_end, bump
        currently_allocated/peak_usage, or consume a free block -- the next
        allocate() call sees exactly the state it would have without the
        rejected call ever happening."""
        allocator = Allocator(100)
        first = allocator.allocate(50)
        self.assertEqual(first, 0)

        rejected = allocator.allocate(60)  # 50 + 60 > 100
        self.assertIsNone(rejected)

        # State is exactly as after the first allocate() alone: the next
        # real allocation continues from pool_end=50, not from some
        # partially-applied 110.
        second = allocator.allocate(40)
        self.assertEqual(second, 50)
        self.assertEqual(allocator.get_peak_usage(), 90)
        self.assertEqual(allocator.get_pool_end(), 90)

    def test_failed_allocate_does_not_consume_free_block(self):
        """A rejected allocate() that would have extended pool_end past the
        budget must leave an existing free block untouched for a later,
        smaller request."""
        allocator = Allocator(100)
        allocator.allocate(50)
        allocator.free(0, 50)  # pool_end stays 50; free: [(0, 50)]

        # allocate(60) finds no free block big enough (50 < 60), so it would
        # need to extend pool_end to 110 -- over the 100 budget. Rejected
        # without consuming the (0, 50) free block.
        rejected = allocator.allocate(60)
        self.assertIsNone(rejected)

        # The free block is still available and now fits.
        fits = allocator.allocate(50)
        self.assertEqual(fits, 0)

    def test_exact_boundary_allocation_succeeds(self):
        """An allocation that brings pool_end exactly to the segment size
        limit must succeed, not be rejected."""
        allocator = Allocator(100)
        offset = allocator.allocate(100)
        self.assertEqual(offset, 0)
        self.assertEqual(allocator.get_pool_end(), 100)

    def test_fragmentation_rejected_even_under_concurrent_usage_budget(self):
        """A free/reallocate sequence whose peak concurrent usage never
        exceeds the budget must still be rejected once it would push
        pool_end (the bump-pointer high-water mark) past the segment size
        -- concurrent usage alone is not the quantity generate_bundle's
        assert checks."""
        allocator = Allocator(100)
        first = allocator.allocate(40)
        second = allocator.allocate(40)
        allocator.free(first, 40)
        allocator.free(second, 40)  # currently_allocated back to 0

        # No free block of exactly 50 bytes exists ((0, 40) and (40, 40) are
        # both too small), so this would extend pool_end to 130 -- over
        # budget, even though concurrent usage would only be 50.
        rejected = allocator.allocate(50)
        self.assertIsNone(rejected)
        self.assertEqual(allocator.get_pool_end(), 80)


def _make_ftl_buffer(name, host_size=(64,), dim_order=(0,), dtype=torch.float16):
    """Real ComputedBuffer with a FixedTiledLayout, for pool-eligibility tests.

    Mirrors _make_ftl_op in test_coarse_tiling.py:1187, trimmed to what
    hbm_pool_planning needs (device_layout.device_size must be set for
    _compute_size_bytes to work).
    """
    strides = [int(s) for s in FlexibleLayout.contiguous_strides(list(host_size))]
    device_layout = SpyreTensorLayout(
        list(host_size),
        strides,
        dtype,
        list(dim_order),
        ElementArrangement.STANDARD,
    )
    layout = FixedTiledLayout(
        torch.device("cpu"),
        dtype,
        [Integer(s) for s in host_size],
        [Integer(s) for s in strides],
        device_layout,
    )
    pw = Pointwise(
        device=torch.device("cpu"),
        dtype=dtype,
        inner_fn=lambda index: Integer(1),
        ranges=[Integer(s) for s in host_size],
    )
    buf = ComputedBuffer(name=name, layout=layout, data=pw)
    V.graph.name_to_buffer[name] = buf
    return buf


def _make_ftl_buffer_aliased(name, alias_of, host_size=(64,), dim_order=(0,)):
    """Real ComputedBuffer whose FixedTiledLayout.allocation is the exact
    same dict object as `alias_of`'s -- reproduces the aliasing
    MutationLayoutSHOULDREMOVE (or copy-elision) produces when one op's
    write target is another buffer's storage under a different name.
    """
    buf = _make_ftl_buffer(name, host_size, dim_order)
    buf.get_layout().allocation = alias_of.get_layout().allocation
    return buf


def _make_snode_with_rw(name, writes, reads, node_type=SchedulerNode):
    """MagicMock SchedulerNode with real MemoryDep read_writes for the
    given buffer names, and get_nodes()/get_name() wired for
    _iter_all_nodes / bundle-name lookup.

    FusedSchedulerNode.__init__ -> init_group_node/refresh_group_node_
    dependencies walks several BaseSchedulerNode bookkeeping attributes
    (ancestors, unmet_dependencies, min/max_order, min/max_input_distance,
    outputs) that a bare ``MagicMock(spec=SchedulerNode)`` leaves
    unconfigured and which then raise AttributeError. These are normally
    populated by the real Scheduler during node construction; since these
    tests build bundles directly (bypassing the Scheduler), fill them in
    with the same empty/zero defaults BaseSchedulerNode.__init__ uses.
    """
    snode = MagicMock(spec=node_type)
    snode.get_name.return_value = name
    snode.get_nodes.return_value = [snode]
    snode.ancestors = OrderedSet()
    snode.unmet_dependencies = OrderedSet()
    snode.min_order = 0
    snode.max_order = 0
    snode.min_input_distance = 0
    snode.max_input_distance = 0
    snode.outputs = []
    snode.is_reduction.return_value = False
    snode.group = (torch.device("cpu"), ())
    snode.read_writes = MagicMock()
    snode.read_writes.writes = {MemoryDep(w, Integer(0), (), ()) for w in writes}
    snode.read_writes.reads = {MemoryDep(r, Integer(0), (), ()) for r in reads}
    # The IR op ScheduledProgram walks: the same accesses, no loop membership.
    snode.node = _Op(name, reads=list(reads), writes=list(writes))
    snode.mutation_renames = {}
    return snode


def _counted_loop(snodes, trip=4):
    """A CountedLoopSchedulerNode over ``snodes`` with the empty
    ``mutation_renames`` a real LoopSchedulerNode starts with (the bare
    constructor, which no production path uses, leaves it unset)."""
    loop = CountedLoopSchedulerNode(MagicMock(), list(snodes), Integer(trip))
    loop.mutation_renames = {}
    return loop


class TestHbmPoolPlanningPerBundle(unittest.TestCase):
    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        self._graph_ctx = V.set_graph_handler(GraphLowering(gm))
        self._graph_ctx.__enter__()
        # A bare GraphLowering() never runs lowering, so graph_outputs is
        # never set by __init__ (only assigned later, mid-lowering). Set it
        # explicitly so get_output_names()/get_output_names-based filters
        # below don't raise AttributeError.
        V.graph.graph_outputs = []

    def tearDown(self):
        self._graph_ctx.__exit__(None, None, None)

    def test_storage_bytes_and_collective_units(self):
        from torch_spyre._inductor.hbm_pool_planning import _compute_size_bytes
        from torch_spyre._inductor.ir import _compute_device_num_elems

        for dtype, expected in [
            (torch.float16, 256),
            (torch.float32, 384),
            (torch.float8_e4m3fn, 128),
            (torch.int64, 384),
            (torch.bool, 256),
            (torch.uint8, 384),
        ]:
            with self.subTest(dtype=dtype):
                layout = _make_ftl_buffer("sized", (65,), dtype=dtype).get_layout()
                self.assertEqual(_compute_size_bytes("sized"), expected)
                # The collective plan receives this host dtype with the count.
                self.assertEqual(
                    _compute_device_num_elems(layout)
                    * torch.empty((), dtype=dtype).element_size(),
                    expected,
                )

        with patch(
            "torch_spyre._inductor.hbm_pool_planning.get_device_size_in_bytes",
            return_value=129,
        ):
            self.assertEqual(_compute_size_bytes("sized"), 256)

    def test_buffer_local_to_one_bundle_is_pool_eligible(self):
        """A buffer written and read within the same bundle gets an
        hbm_pool allocation."""
        _make_ftl_buffer("buf0")
        writer = _make_snode_with_rw("writer", writes=["buf0"], reads=[])
        reader = _make_snode_with_rw("reader", writes=[], reads=["buf0"])
        bundle = FusedSchedulerNode(MagicMock(), [writer, reader])

        hbm_pool_planning([bundle])

        buf = V.graph.get_buffer("buf0")
        self.assertIn("hbm_pool", buf.get_layout().allocation)
        self.assertIn(bundle.get_name(), V.graph.hbm_pool_sizes)

    def test_buffer_crossing_bundles_is_not_pool_eligible(self):
        """A buffer written in bundle A and read in bundle B falls back
        to standalone HBM (no hbm_pool allocation)."""
        _make_ftl_buffer("buf0")
        writer = _make_snode_with_rw("writer", writes=["buf0"], reads=[])
        reader = _make_snode_with_rw("reader", writes=[], reads=["buf0"])
        bundle_a = FusedSchedulerNode(MagicMock(), [writer])
        bundle_b = FusedSchedulerNode(MagicMock(), [reader])

        hbm_pool_planning([bundle_a, bundle_b])

        buf = V.graph.get_buffer("buf0")
        self.assertNotIn("hbm_pool", buf.get_layout().allocation)

    def test_multi_bundle_graph_produces_multiple_pool_size_entries(self):
        """Two independent bundles, each with their own local-only
        intermediate, each get their own hbm_pool_sizes entry."""
        _make_ftl_buffer("buf0")
        _make_ftl_buffer("buf1")
        w0 = _make_snode_with_rw("w0", writes=["buf0"], reads=[])
        r0 = _make_snode_with_rw("r0", writes=[], reads=["buf0"])
        w1 = _make_snode_with_rw("w1", writes=["buf1"], reads=[])
        r1 = _make_snode_with_rw("r1", writes=[], reads=["buf1"])
        bundle_a = FusedSchedulerNode(MagicMock(), [w0, r0])
        bundle_b = FusedSchedulerNode(MagicMock(), [w1, r1])

        hbm_pool_planning([bundle_a, bundle_b])

        self.assertEqual(len(V.graph.hbm_pool_sizes), 2)
        self.assertIn(bundle_a.get_name(), V.graph.hbm_pool_sizes)
        self.assertIn(bundle_b.get_name(), V.graph.hbm_pool_sizes)

    def test_disabled_config_sets_empty_dict(self):
        from torch_spyre._inductor import config as cfg

        old = cfg.hbm_pool_planning
        cfg.hbm_pool_planning = False
        try:
            result = hbm_pool_planning([])
        finally:
            cfg.hbm_pool_planning = old
        self.assertEqual(V.graph.hbm_pool_sizes, {})
        self.assertEqual(result, [])

    def test_single_bundle_graph_offsets_match_pre_reorder_behavior(self):
        """A graph that fuses into exactly one bundle must get the same
        per-buffer hbm_pool offsets and total size that the old
        graph-global scheme would have produced for the same buffers --
        the per-bundle rewrite must not change single-bundle behavior.

        This pins down parity by computing the expected offsets directly
        from the same Allocator/_compute_size_bytes primitives the
        implementation itself uses, rather than hardcoding byte constants
        that would silently drift if _compute_size_bytes's stick-alignment
        changes for unrelated reasons.
        """
        from torch_spyre._inductor.constants import SEGMENT_SIZE
        from torch_spyre._inductor.hbm_pool_planning import (
            Allocator,
            _compute_size_bytes,
        )

        _make_ftl_buffer("buf0", host_size=(64,))
        _make_ftl_buffer("buf1", host_size=(128,))
        w0 = _make_snode_with_rw("w0", writes=["buf0"], reads=[])
        mid = _make_snode_with_rw("mid", writes=["buf1"], reads=["buf0"])
        r1 = _make_snode_with_rw("r1", writes=[], reads=["buf1"])
        bundle = FusedSchedulerNode(MagicMock(), [w0, mid, r1])

        hbm_pool_planning([bundle])

        expected_alloc = Allocator(SEGMENT_SIZE)
        # buf0's live range ends at "mid" (step 1), buf1's starts there --
        # sorted by (start, end, name) as in the real implementation,
        # buf0 allocates first.
        buf0_size = _compute_size_bytes("buf0")
        expected_offsets = {"buf0": expected_alloc.allocate(buf0_size)}
        expected_alloc.free(expected_offsets["buf0"], buf0_size)
        expected_offsets["buf1"] = expected_alloc.allocate(_compute_size_bytes("buf1"))
        expected_pool_size = expected_alloc.get_pool_end()

        buf0 = V.graph.get_buffer("buf0")
        buf1 = V.graph.get_buffer("buf1")
        self.assertEqual(
            buf0.get_layout().allocation["hbm_pool"], expected_offsets["buf0"]
        )
        self.assertEqual(
            buf1.get_layout().allocation["hbm_pool"], expected_offsets["buf1"]
        )
        self.assertEqual(V.graph.hbm_pool_sizes[bundle.get_name()], expected_pool_size)

    def test_counted_loop_accumulator_stays_live_across_the_loop(self):
        """A loop-carried accumulator stays live over the whole loop, so a
        per-trip scratch buffer written in the same body never takes its bytes.

        "init" writes "acc" before the loop; the body reads and rewrites "acc"
        (the accumulate step) and writes "other" (a scratch tile, fresh each
        trip); "final" reads only "other". The pool's lifetimes come from
        ScheduledProgram slot by slot, and "acc" is born outside the loop and
        accessed inside it, so the loop rules widen it over the loop's whole
        span: it overlaps "other", and the two get distinct offsets.
        """
        _make_ftl_buffer("acc")
        _make_ftl_buffer("other")

        init = _make_snode_with_rw("init", writes=["acc"], reads=[])
        acc_step = _make_snode_with_rw("acc_step", writes=["acc"], reads=["acc"])
        other_step = _make_snode_with_rw("other_step", writes=["other"], reads=[])
        loop = _counted_loop([acc_step, other_step])
        final = _make_snode_with_rw("final", writes=[], reads=["other"])
        bundle = FusedSchedulerNode(MagicMock(), [init, loop, final])

        hbm_pool_planning([bundle])

        acc_buf = V.graph.get_buffer("acc")
        other_buf = V.graph.get_buffer("other")
        self.assertIn("hbm_pool", acc_buf.get_layout().allocation)
        self.assertIn("hbm_pool", other_buf.get_layout().allocation)
        # "acc" (live throughout the loop) and "other" (written fresh on
        # every pass through the same loop) are simultaneously live, so
        # they must not share the same pool offset.
        self.assertNotEqual(
            acc_buf.get_layout().allocation["hbm_pool"],
            other_buf.get_layout().allocation["hbm_pool"],
        )

    def test_counted_loop_accumulator_stays_live_as_bare_top_level_bundle(self):
        """A loop that is its own bundle (``_make_fused`` returns a lone loop
        unwrapped) keeps its carried accumulator live over the whole loop.

        "acc" is made and updated only inside the loop, so nothing before the
        loop shows it crosses trips: the loop's carry record does, as a real
        LoopNode declares it and as LoopProgram reads it before scheduling. The
        pool trusts the carry record. "other" is written and read within a trip,
        so it is live only over those slots and must not take "acc"'s bytes.
        """
        _make_ftl_buffer("acc")
        _make_ftl_buffer("other")

        acc_step = _make_snode_with_rw("acc_step", writes=["acc"], reads=["acc"])
        other_step = _make_snode_with_rw("other_step", writes=["other"], reads=[])
        other_reader = _make_snode_with_rw("other_reader", writes=[], reads=["other"])
        loop = _counted_loop([acc_step, other_step, other_reader])
        loop.loop_node = LoopNode(
            "ir_loop",
            [],
            induction=None,
            trip_count=4,
            carries=(LoopCarryRecord(storage_name="acc", update_name="acc"),),
        )

        hbm_pool_planning([loop])

        acc_buf = V.graph.get_buffer("acc")
        other_buf = V.graph.get_buffer("other")
        self.assertIn("hbm_pool", acc_buf.get_layout().allocation)
        self.assertIn("hbm_pool", other_buf.get_layout().allocation)
        self.assertNotEqual(
            acc_buf.get_layout().allocation["hbm_pool"],
            other_buf.get_layout().allocation["hbm_pool"],
        )

    def test_buffer_written_in_two_bundles_with_inplace_rewrite_is_not_pool_eligible(
        self,
    ):
        """A buffer written once in bundle A (an initializer) and then
        read-and-rewritten in place in bundle B (an accumulate step, where
        mutation_renames makes the write dep name identical to the read dep
        name) must NOT be pool-eligible in either bundle.

        Regression test for buffer_writer_bundle[name] = bundle_name being a
        plain dict overwrite: bundle B's own read of "accum" is only visible
        within bundle B, so the old _is_cross_bundle reader check
        (readers - {writer}) sees writer == bundle_b, readers == {bundle_b},
        and wrongly treats "accum" as bundle-B-local -- even though bundle A
        also wrote it and needs a stable address for its own write.
        """
        _make_ftl_buffer("accum")
        init = _make_snode_with_rw("init", writes=["accum"], reads=[])
        accumulate = _make_snode_with_rw(
            "accumulate", writes=["accum"], reads=["accum"]
        )
        bundle_a = FusedSchedulerNode(MagicMock(), [init])
        bundle_b = FusedSchedulerNode(MagicMock(), [accumulate])

        hbm_pool_planning([bundle_a, bundle_b])

        buf = V.graph.get_buffer("accum")
        self.assertNotIn("hbm_pool", buf.get_layout().allocation)

    def test_buffer_written_in_two_bundles_with_only_same_bundle_reader_is_not_pool_eligible(
        self,
    ):
        """A buffer written in bundle A and written again in bundle B, where
        the only read anywhere is inside bundle B -- so buffer_reader_bundles
        alone would say "reader set == {writer}", i.e. not cross-bundle by
        the reader-only check -- must still be excluded because it has two
        distinct writer bundles. This isolates the multi-writer signal from
        the reader-based signal entirely: no read in bundle A at all.
        """
        _make_ftl_buffer("accum")
        write_a = _make_snode_with_rw("write_a", writes=["accum"], reads=[])
        write_b = _make_snode_with_rw("write_b", writes=["accum"], reads=[])
        read_b = _make_snode_with_rw("read_b", writes=[], reads=["accum"])
        bundle_a = FusedSchedulerNode(MagicMock(), [write_a])
        bundle_b = FusedSchedulerNode(MagicMock(), [write_b, read_b])

        hbm_pool_planning([bundle_a, bundle_b])

        buf = V.graph.get_buffer("accum")
        self.assertNotIn("hbm_pool", buf.get_layout().allocation)

    def test_aliased_buffer_across_bundles_is_not_pool_eligible(self):
        """A buffer allocated in bundle A (e.g. a `full()` accumulator) that
        is later mutated in bundle B under a *different* name -- because
        MutationLayoutSHOULDREMOVE/copy-elision makes the mutating op's
        FixedTiledLayout.allocation the same dict object as the original
        buffer's, not merely dependency-linked to it by name -- must not be
        pool-eligible in either bundle.

        Regression test for issue #3775: bundle B's own candidacy check for
        "alias" sees a normal, single-bundle-local write+read and pool-
        allocates it, silently mutating the shared allocation dict. That
        retroactively assigns "target" (bundle A, never itself a candidate)
        a stale/foreign offset that is out of bounds against bundle A's own
        pool size, since bundle A's allocator never accounted for it. The
        old _is_cross_bundle check is purely name-keyed and cannot see this:
        "target" and "alias" share no read/write dependency edge at all.
        """
        target = _make_ftl_buffer("target")
        write_target = _make_snode_with_rw("write_target", writes=["target"], reads=[])
        bundle_a = FusedSchedulerNode(MagicMock(), [write_target])

        _make_ftl_buffer_aliased("alias", alias_of=target)
        write_alias = _make_snode_with_rw("write_alias", writes=["alias"], reads=[])
        read_alias = _make_snode_with_rw("read_alias", writes=[], reads=["alias"])
        bundle_b = FusedSchedulerNode(MagicMock(), [write_alias, read_alias])

        hbm_pool_planning([bundle_a, bundle_b])

        target_buf = V.graph.get_buffer("target")
        alias_buf = V.graph.get_buffer("alias")
        self.assertNotIn("hbm_pool", target_buf.get_layout().allocation)
        self.assertNotIn("hbm_pool", alias_buf.get_layout().allocation)

    def test_alias_of_fallback_input_is_not_pool_eligible(self):
        """An alias cannot pool storage needed as a Python fallback input.

        for_each_tile rewires its body output to the initializer's storage.
        The rewritten output and initializer have different names but share
        one allocation dict. If the rewritten name is pooled while the
        initializer is passed directly to an ExternKernel (such as compiled
        all-reduce), wrapper code references an initializer tensor that was
        never allocated.
        """
        target = _make_ftl_buffer("target")
        _make_ftl_buffer_aliased("alias", alias_of=target)

        write_target = _make_snode_with_rw("write_target", writes=["target"], reads=[])
        write_alias = _make_snode_with_rw("write_alias", writes=["alias"], reads=[])
        read_alias = _make_snode_with_rw("read_alias", writes=[], reads=["alias"])

        fallback = _make_snode_with_rw(
            "fallback",
            writes=[],
            reads=["target"],
            node_type=ExternKernelSchedulerNode,
        )

        bundle = FusedSchedulerNode(
            MagicMock(), [write_target, write_alias, read_alias, fallback]
        )
        hbm_pool_planning([bundle])

        self.assertNotIn("hbm_pool", target.get_layout().allocation)

    def test_fallback_output_mutated_in_bundle_is_not_pool_eligible(self):
        """A compiled mutation must retain an opaque initializer's storage."""
        target = _make_ftl_buffer("target")
        initializer = _make_snode_with_rw(
            "initializer",
            writes=["target"],
            reads=[],
            node_type=ExternKernelSchedulerNode,
        )
        mutate = _make_snode_with_rw("mutate", writes=["target"], reads=[])
        consume = _make_snode_with_rw("consume", writes=[], reads=["target"])
        bundle = FusedSchedulerNode(MagicMock(), [mutate, consume])

        hbm_pool_planning([initializer, bundle])

        self.assertNotIn("hbm_pool", target.get_layout().allocation)

    def test_alias_of_fallback_output_is_not_pool_eligible(self):
        """Pooling a mutation alias must preserve its fallback initialization.

        A full() fallback initializes the untouched rows of an index_put
        destination. Pooling the mutation's shared allocation redirects its
        writes and consumers into uninitialized scratch memory instead.
        """
        target = _make_ftl_buffer("target")
        alias = _make_ftl_buffer_aliased("alias", alias_of=target)
        initializer = _make_snode_with_rw(
            "initializer",
            writes=["target"],
            reads=[],
            node_type=ExternKernelSchedulerNode,
        )
        mutate = _make_snode_with_rw("mutate", writes=["alias"], reads=[])
        consume = _make_snode_with_rw("consume", writes=[], reads=["alias"])
        bundle = FusedSchedulerNode(MagicMock(), [mutate, consume])

        hbm_pool_planning([initializer, bundle])

        self.assertNotIn("hbm_pool", target.get_layout().allocation)
        self.assertNotIn("hbm_pool", alias.get_layout().allocation)

    def test_aliased_buffer_within_same_bundle_shares_one_merged_live_range(self):
        """Regression test for issue #3980: two buffer *names* that share
        the exact same FixedTiledLayout.allocation dict object -- as
        enforce_indirect_access_layout.py's _insert_mutation_relayout_copy
        produces for a non-compliant scatter destination, via
        propagate_layouts.py's propagate_mutation_layouts resolving
        MutationLayoutSHOULDREMOVE.real_layout() to the *same* layout
        instance as its copy-in buffer's -- are truly one physical storage
        location. Pool-allocating them safely (rather than excluding them
        outright, which would regress coarse_tiling's pervasive use of
        mutation buffers) requires treating their live range as the union
        of both names' individual ranges, not each in isolation.

        Before the fix, "target" and "alias" (sharing one allocation dict)
        were each given their own live range from their own reads/writes
        and separately allocated -- two distinct offsets written into the
        one shared dict, the second clobbering the first. The fix merges
        alias-group members into one (min start, max end) range and
        allocates once per group.

        This test isolates the *merge* itself (not just the single-write
        aliasing, which would trivially "pass" even unfixed since both
        names share one dict): "target" is read late (read_target, step 3)
        while "alias" is written+read early (steps 1-2). "other" is written
        and read in between (step 2's write, step 2's read) -- overlapping
        alias's naive [1,2] range but *not* target's own naive [0,0] range.
        Only the merged [0,3] range correctly keeps "other" from reusing
        target/alias's block while target is still live.
        """
        target = _make_ftl_buffer("target", host_size=(64,))
        write_target = _make_snode_with_rw("write_target", writes=["target"], reads=[])

        _make_ftl_buffer_aliased("alias", alias_of=target, host_size=(64,))
        write_alias = _make_snode_with_rw("write_alias", writes=["alias"], reads=[])
        read_alias = _make_snode_with_rw("read_alias", writes=[], reads=["alias"])

        _make_ftl_buffer("other", host_size=(64,))
        write_other = _make_snode_with_rw("write_other", writes=["other"], reads=[])
        read_other = _make_snode_with_rw("read_other", writes=[], reads=["other"])

        read_target = _make_snode_with_rw("read_target", writes=[], reads=["target"])

        # Steps: 0=write_target, 1=write_alias, 2=[read_alias, write_other,
        # read_other] (fused into one timestep), 3=read_target.
        step2 = FusedSchedulerNode(MagicMock(), [read_alias, write_other, read_other])
        bundle = FusedSchedulerNode(
            MagicMock(), [write_target, write_alias, step2, read_target]
        )

        hbm_pool_planning([bundle])

        target_buf = V.graph.get_buffer("target")
        alias_buf = V.graph.get_buffer("alias")
        other_buf = V.graph.get_buffer("other")

        # Both aliased names are pool-eligible now (same-bundle aliasing no
        # longer bars pool allocation outright)...
        self.assertIn("hbm_pool", target_buf.get_layout().allocation)
        self.assertIn("hbm_pool", alias_buf.get_layout().allocation)
        self.assertIn("hbm_pool", other_buf.get_layout().allocation)
        # ...sharing the exact same offset, since they are one physical
        # storage location (same underlying allocation dict).
        self.assertEqual(
            target_buf.get_layout().allocation["hbm_pool"],
            alias_buf.get_layout().allocation["hbm_pool"],
        )
        # "other" must not reuse target/alias's block: with the naive
        # (unmerged) per-name ranges, alias's range [1, 2] would end before
        # other's start [2], wrongly freeing the block for reuse while
        # target (whose own real read is at step 3) still needs it.
        self.assertNotEqual(
            target_buf.get_layout().allocation["hbm_pool"],
            other_buf.get_layout().allocation["hbm_pool"],
        )

    def test_buffer_that_overflows_pool_falls_back_to_standalone_hbm(self):
        """When MAX_POOL_SIZE_BYTES is too small to hold every pool-eligible
        buffer, the ones that fit get an hbm_pool allocation and the
        overflow buffer(s) fall back to standalone HBM (no hbm_pool key)
        instead of raising.

        buf0 (128 bytes) and buf1 (256 bytes) have non-overlapping live
        ranges but the allocator restarts a fresh Allocator per bundle, so
        with MAX_POOL_SIZE_BYTES patched to 200 bytes, buf0 fits (128 <= 200) but
        buf1 does not (256 > 200): the very first allocation call already
        exceeds budget for buf1 regardless of live-range-driven reuse.
        """
        _make_ftl_buffer("buf0", host_size=(64,))
        _make_ftl_buffer("buf1", host_size=(128,))
        w0 = _make_snode_with_rw("w0", writes=["buf0"], reads=[])
        r0 = _make_snode_with_rw("r0", writes=[], reads=["buf0"])
        w1 = _make_snode_with_rw("w1", writes=["buf1"], reads=[])
        r1 = _make_snode_with_rw("r1", writes=[], reads=["buf1"])
        bundle = FusedSchedulerNode(MagicMock(), [w0, r0, w1, r1])

        with patch("torch_spyre._inductor.hbm_pool_planning.MAX_POOL_SIZE_BYTES", 200):
            hbm_pool_planning([bundle])

        buf0 = V.graph.get_buffer("buf0")
        buf1 = V.graph.get_buffer("buf1")
        self.assertIn("hbm_pool", buf0.get_layout().allocation)
        self.assertNotIn("hbm_pool", buf1.get_layout().allocation)
        # The bundle still gets a pool-size entry reflecting only what was
        # actually placed in the pool (buf0), not the buffer that overflowed.
        self.assertEqual(V.graph.hbm_pool_sizes[bundle.get_name()], 128)

    def test_all_buffers_overflow_pool_produces_zero_size_pool(self):
        """If MAX_POOL_SIZE_BYTES is too small for even the first buffer, every
        pool-eligible buffer in the bundle falls back to standalone HBM and
        the bundle's recorded pool extent is 0 -- no RuntimeError."""
        _make_ftl_buffer("buf0", host_size=(64,))
        writer = _make_snode_with_rw("writer", writes=["buf0"], reads=[])
        reader = _make_snode_with_rw("reader", writes=[], reads=["buf0"])
        bundle = FusedSchedulerNode(MagicMock(), [writer, reader])

        with patch("torch_spyre._inductor.hbm_pool_planning.MAX_POOL_SIZE_BYTES", 1):
            hbm_pool_planning([bundle])

        buf0 = V.graph.get_buffer("buf0")
        self.assertNotIn("hbm_pool", buf0.get_layout().allocation)
        self.assertEqual(V.graph.hbm_pool_sizes[bundle.get_name()], 0)

    def test_freed_space_is_reused_before_hitting_pool_budget(self):
        """A buffer that fits only because an earlier buffer's live range
        already ended (and its block was freed) must still get pool
        allocated -- the fallback path must not trigger for buffers that
        fit via reuse, only for genuine budget overflow."""
        _make_ftl_buffer("buf0", host_size=(64,))  # 128 bytes
        _make_ftl_buffer("buf1", host_size=(64,))  # 128 bytes
        w0 = _make_snode_with_rw("w0", writes=["buf0"], reads=[])
        r0 = _make_snode_with_rw("r0", writes=[], reads=["buf0"])
        w1 = _make_snode_with_rw("w1", writes=["buf1"], reads=[])
        r1 = _make_snode_with_rw("r1", writes=[], reads=["buf1"])
        # buf0's live range [0, 1] ends before buf1's starts at [2, 3], so
        # buf1 can reuse buf0's freed 128-byte block instead of needing a
        # fresh 128 bytes on top -- a pool budget of 128 is only enough for
        # one live buffer at a time, not both concurrently.
        bundle = FusedSchedulerNode(MagicMock(), [w0, r0, w1, r1])

        with patch("torch_spyre._inductor.hbm_pool_planning.MAX_POOL_SIZE_BYTES", 128):
            hbm_pool_planning([bundle])

        buf0 = V.graph.get_buffer("buf0")
        buf1 = V.graph.get_buffer("buf1")
        self.assertIn("hbm_pool", buf0.get_layout().allocation)
        self.assertIn("hbm_pool", buf1.get_layout().allocation)
        self.assertEqual(
            buf0.get_layout().allocation["hbm_pool"],
            buf1.get_layout().allocation["hbm_pool"],
        )

    def _offset(self, name):
        allocation = V.graph.get_buffer(name).get_layout().allocation
        self.assertIn("hbm_pool", allocation, f"{name} was not pooled")
        return allocation["hbm_pool"]

    def test_body_temporaries_share_an_offset(self):
        """Two temporaries used one after the other inside a loop body share
        pool bytes: each is live only over its own uses (slots 1-2 and 3-4),
        not over the whole loop."""
        for name in ("x", "a", "b"):
            _make_ftl_buffer(name)
        init = _make_snode_with_rw("init", writes=["x"], reads=[])
        w_a = _make_snode_with_rw("w_a", writes=["a"], reads=[])
        r_a = _make_snode_with_rw("r_a", writes=[], reads=["a"])
        w_b = _make_snode_with_rw("w_b", writes=["b"], reads=[])
        r_b = _make_snode_with_rw("r_b", writes=[], reads=["b", "x"])
        loop = _counted_loop([w_a, r_a, w_b, r_b])
        final = _make_snode_with_rw("final", writes=[], reads=["x"])
        bundle = FusedSchedulerNode(MagicMock(), [init, loop, final])

        hbm_pool_planning([bundle])

        self.assertEqual(self._offset("a"), self._offset("b"))
        self.assertNotEqual(self._offset("x"), self._offset("a"))

    def test_count_buffer_is_not_reused_while_the_loop_runs(self):
        """A loop's count buffer is read only by the loop node (a fake StarDep,
        as LoopSchedulerNode adds it), so it is live over the whole loop: the
        body temporaries reuse each other's bytes but never the count's."""
        for name in ("cnt", "t", "u"):
            _make_ftl_buffer(name)
        w_cnt = _make_snode_with_rw("w_cnt", writes=["cnt"], reads=[])
        w_t = _make_snode_with_rw("w_t", writes=["t"], reads=[])
        r_t = _make_snode_with_rw("r_t", writes=[], reads=["t"])
        w_u = _make_snode_with_rw("w_u", writes=["u"], reads=[])
        r_u = _make_snode_with_rw("r_u", writes=[], reads=["u"])
        loop = _counted_loop([w_t, r_t, w_u, r_u])
        loop.loop_node = LoopNode("ir_loop", [], induction=None, trip_count=4)
        loop.loop_node.count_source = LoopCountSource(
            buffer="cnt", index=Integer(0), max_value=4
        )
        loop.read_writes = loop.read_writes.with_read(StarDep("cnt"))
        bundle = FusedSchedulerNode(MagicMock(), [w_cnt, loop])

        hbm_pool_planning([bundle])

        self.assertEqual(self._offset("t"), self._offset("u"))
        self.assertNotIn(self._offset("cnt"), {self._offset("t"), self._offset("u")})

    def test_a_buffer_read_where_another_is_written_keeps_its_block(self):
        """One op that reads "a" and writes "b" needs both at once: a block is
        freed only after its last slot, so "b" cannot take "a"'s bytes."""
        _make_ftl_buffer("a")
        _make_ftl_buffer("b")
        w_a = _make_snode_with_rw("w_a", writes=["a"], reads=[])
        f = _make_snode_with_rw("f", writes=["b"], reads=["a"])
        r_b = _make_snode_with_rw("r_b", writes=[], reads=["b"])
        bundle = FusedSchedulerNode(MagicMock(), [w_a, f, r_b])

        hbm_pool_planning([bundle])

        self.assertNotEqual(self._offset("a"), self._offset("b"))

    def test_candidate_without_interval_lives_through_the_bundle(self):
        """A candidate the program has no interval for is live over every slot
        of the bundle, never dropped."""
        from torch_spyre._inductor.hbm_pool_planning import _bundle_live_ranges

        _make_ftl_buffer("a")
        nodes = [
            _make_snode_with_rw("w_a", writes=["a"], reads=[]),
            _make_snode_with_rw("mid", writes=[], reads=[]),
            _make_snode_with_rw("r_a", writes=[], reads=["a"]),
        ]
        with patch(
            "torch_spyre._inductor.scheduled_queries.ScheduledProgram."
            "storage_live_interval",
            return_value=None,
        ):
            ranges = _bundle_live_ranges(nodes, {"a"}, lambda name: None)
        self.assertEqual(ranges, {"a": (0, 2)})

    def _two_disjoint_candidates(self):
        """``a`` dies before ``b`` is written: they share bytes when the program
        answers."""
        _make_ftl_buffer("a")
        _make_ftl_buffer("b")
        return [
            _make_snode_with_rw("w_a", writes=["a"], reads=[]),
            _make_snode_with_rw("r_a", writes=["x"], reads=["a"]),
            _make_snode_with_rw("w_b", writes=["b"], reads=[]),
            _make_snode_with_rw("r_b", writes=["y"], reads=["b"]),
        ]

    def test_disjoint_candidates_get_disjoint_ranges(self):
        """The control for the fallback tests: with the program answering, ``a``
        and ``b`` are never live together."""
        from torch_spyre._inductor.hbm_pool_planning import _bundle_live_ranges

        ranges = _bundle_live_ranges(
            self._two_disjoint_candidates(), {"a", "b"}, lambda name: None
        )
        self.assertLess(ranges["a"][1], ranges["b"][0], ranges)

    def _broken_programs(self):
        """Bundles over which no program can be built, each with the error the
        real code raises, and where it raises it:

        - ``depth``: a body op records two loop levels but runs in one loop. The
          program is built; the engine raises at the first buffer query.
        - ``no-ir-op``: a scheduler node with no IR op. Construction raises.
        """
        nodes = self._two_disjoint_candidates()
        nodes[3].node = _Op("r_b", gid=(0, 0), counts=[4, 4], reads=["b"], writes=["y"])
        yield "depth", [_counted_loop(nodes)], "membership and its placement disagree"
        nodes = self._two_disjoint_candidates()
        nodes[1].node = None
        yield "no-ir-op", nodes, "has no IR op"

    def test_program_error_falls_back_to_no_reuse(self):
        """With the loop checks off (a model compile), a program that cannot be
        built leaves every candidate live at once: no reuse, and the compile
        goes on, with a warning that names the error."""
        from torch_spyre._inductor.hbm_pool_planning import _bundle_live_ranges

        for case, nodes, message in self._broken_programs():
            with (
                self.subTest(case=case),
                patch(
                    "torch_spyre._inductor.loop_checker.checking_enabled",
                    return_value=False,
                ),
                self.assertLogs(
                    "spyre.inductor.HBM_POOL_PLANNING", level="WARNING"
                ) as logs,
            ):
                ranges = _bundle_live_ranges(nodes, {"a", "b"}, lambda name: None)
                self.assertEqual(ranges["a"], ranges["b"])
                self.assertIn(message, "\n".join(logs.output))

    def test_program_error_raises_with_the_loop_checks_on(self):
        """Under the loop checks (pytest, ``TORCH_SPYRE_CHECK_LOOPS=1``) the
        program's error is raised, so a test still catches the compiler bug."""
        from torch_spyre._inductor.hbm_pool_planning import _bundle_live_ranges

        for case, nodes, message in self._broken_programs():
            with (
                self.subTest(case=case),
                patch(
                    "torch_spyre._inductor.loop_checker.checking_enabled",
                    return_value=True,
                ),
                self.assertRaisesRegex(RuntimeError, message),
            ):
                _bundle_live_ranges(nodes, {"a", "b"}, lambda name: None)


class TestHbmPoolPlanningE2E(InductorTestCase):
    """End-to-end compiled-path tests for hbm_pool threading into codegen."""

    @config.patch({"lx_planning": False})
    def test_index_put_gather_preserves_fallback_initialized_rows(self):
        """A partial indexed write retains the full() sentinel in other rows.

        Gathering the result makes the mutated destination an intermediate,
        unlike returning index_put directly, which already excludes it from
        pooling as a graph output. This is the RFC48 token-list failure without
        routing or nested loops. A one-dimensional index needs no 2-D extension.
        """

        def fn(index, values, read_ids):
            destination = torch.full(
                (512, 32), 512, dtype=values.dtype, device=values.device
            )
            packed = destination.index_put((index,), values)
            return packed.index_select(0, read_ids)

        index = torch.arange(64, dtype=torch.int64) * 3
        values = torch.arange(64, dtype=torch.int32)[:, None].expand(64, 32)
        read_ids = torch.arange(512, dtype=torch.int64)
        expected = fn(index, values, read_ids)
        actual = torch.compile(fn, fullgraph=True)(
            index.to("spyre"), values.contiguous().to("spyre"), read_ids.to("spyre")
        ).cpu()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @config.patch({"lx_planning": False})
    def test_bundle_pool_size_threaded_from_hbm_pool_sizes(self):
        """codegen_node must bind this bundle's own pool_size from
        V.graph.hbm_pool_sizes before printing its kernel, not a stale
        graph-global scalar. Pooling runs after the kernel is prepared, so
        the value is observed at the binding point.

        lx_planning is disabled here so the `a = x + y` intermediate isn't
        claimed by LX scratchpad planning first -- with LX planning on,
        `add`/`mul`/`sub` outputs are all LX-eligible by default (see
        OP_OUTPUT_NOT_GOOD_FOR_LX_REUSE in scratchpad/utils.py) and may win the
        scratchpad before hbm_pool_planning ever sees them, leaving every
        bundle's pool_size at 0 and proving nothing about the plumbing this
        test exists to check.
        """
        from torch_spyre._inductor.spyre_kernel import SpyreKernel

        seen_pool_sizes = []
        orig_codegen_kernel = SpyreKernel.codegen_kernel

        def _recording_codegen_kernel(self):
            seen_pool_sizes.append(self.pool_size)
            return orig_codegen_kernel(self)

        def fn(x, y):
            a = x + y
            b = a * 2
            return b - x

        x = torch.randn(64, 64, dtype=torch.float16, device="spyre")
        y = torch.randn(64, 64, dtype=torch.float16, device="spyre")

        with (
            mock_patch.object(SpyreKernel, "codegen_kernel", _recording_codegen_kernel),
            mock_patch(_LAUNCH_JOBPLAN),
            mock_patch(_PREPARE_KERNEL),
            mock_backend_compiler(),
        ):
            torch.compile(fn)(x, y)

        self.assertTrue(seen_pool_sizes)
        self.assertTrue(
            any(seen_pool_sizes),
            f"expected at least one bundle with a nonzero pool_size, got "
            f"{seen_pool_sizes}",
        )

    @config.patch({"lx_planning": False, "frontend_pool_allocation": False})
    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_pool_alloc_scoped_per_bundle_across_fallback_boundary(self):
        """A CPU-fallback op (spyre::test_host_copy) splits the graph into multiple
        bundles. With frontend_pool_allocation at its default (False), each
        bundle's pool (if any) is allocated inside that bundle's own
        generated MLIR via sdscbundle.device_mem_allocate -- there is no
        Python-side pool tensor, and no bundle's MLIR references another
        bundle's pool."""
        from torch_spyre.execution import async_compile as async_compile_mod

        def fn(t):
            a = torch.exp(t) * 2  # compiled bundle 1; `a` crosses the
            b = torch.ops.spyre.test_host_copy(a)  # host fallback: a bundle boundary
            c = torch.exp(b) * 2  # compiled bundle 2
            return c

        x = torch.randn(64, 64, dtype=torch.float16, device="spyre")

        # get_output_dir() mints a fresh random tempdir on every call (see
        # its uuid4()-based implementation), so it cannot be re-invoked from
        # the test to recover the directory sdsc() actually used to write
        # bundle.mlir. Wrap it to record kernel_name -> output_dir while
        # still delegating to the real implementation.
        real_get_output_dir = async_compile_mod.get_output_dir
        output_dirs_by_kernel = {}

        def _recording_get_output_dir(kernel_name, sdsc_bundle_dir_prefix=None):
            output_dir = real_get_output_dir(kernel_name, sdsc_bundle_dir_prefix)
            output_dirs_by_kernel[kernel_name] = output_dir
            return output_dir

        from torch_spyre.execution.kernel_runner import SpyreSDSCKernelRunner

        real_runner_cls = SpyreSDSCKernelRunner
        # fresh_cache() deletes its directory when the with-block exits, and a
        # kernel dir can be moved aside by a later commit under the same key, so
        # read each bundle while it exists rather than after the block.
        bundle_texts_by_kernel = {}

        def _recording_runner(kernel_name, code_dir, **kwargs):
            output_dirs_by_kernel.setdefault(kernel_name, code_dir)
            with open(os.path.join(code_dir, "bundle.mlir")) as f:
                bundle_texts_by_kernel[kernel_name] = f.read()
            return real_runner_cls(kernel_name, code_dir, **kwargs)

        # fresh_cache() so the compile always misses the kernel cache and the
        # fallback warning is guaranteed to fire.
        with (
            fresh_cache(),
            mock_patch(_LAUNCH_JOBPLAN),
            mock_patch(_PREPARE_KERNEL),
            mock_backend_compiler(),
            mock_patch.object(
                async_compile_mod, "get_output_dir", _recording_get_output_dir
            ),
            mock_patch.object(
                async_compile_mod,
                "SpyreSDSCKernelRunner",
                side_effect=_recording_runner,
            ),
            pytest.warns(UserWarning),
        ):
            _, source_codes = run_and_get_code(torch.compile(fn), x)
        src = source_codes[0]

        # No Python-side pool tensor of any kind remains in the wrapper.
        # Ordinary output buffers legitimately use spyre_empty_with_layout,
        # so distinguish pool allocs by their telltale uint8 dtype, same as
        # test_no_python_side_pool_tensor_allocated below.
        pool_alloc_lines = [
            line
            for line in src.splitlines()
            if "spyre_empty_with_layout" in line and "uint8" in line
        ]
        self.assertEqual(pool_alloc_lines, [])
        # Match the actual pool-variable assignment pattern
        # (call_kernel()'s pool_var_name = f"_pool_{name}"), not a bare
        # substring search -- this file's own path
        # (test_hbm_pool_planning.py) contains "_pool_" and would otherwise
        # false-positive via an embedded SourceLoc debug handle.
        self.assertIsNone(re.search(r"\b_pool_\w+\s*=", src))

        # Each kernel name mentioned in an async_compile.sdsc(...) call gets
        # its own bundle.mlir; any that uses a pool must self-allocate it via
        # device_mem_allocate, never via a %pool_base_addr parameter.
        kernel_names = re.findall(r"async_compile\.sdsc\('(\w+)'", src)
        self.assertTrue(kernel_names)
        saw_pool_allocate = False
        for kernel_name in kernel_names:
            self.assertIn(kernel_name, bundle_texts_by_kernel)
            bundle_text = bundle_texts_by_kernel[kernel_name]
            self.assertNotIn("%pool_base_addr", bundle_text)
            if "device_mem_allocate" in bundle_text:
                saw_pool_allocate = True
        self.assertTrue(
            saw_pool_allocate,
            f"expected at least one bundle to use device_mem_allocate, "
            f"kernels were {kernel_names}",
        )

    @config.patch({"lx_planning": False, "frontend_pool_allocation": False})
    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_no_python_side_pool_tensor_allocated(self):
        """With frontend_pool_allocation at its default (False), no bundle
        allocates a Python-side _pool_<name> tensor -- pool allocation is
        entirely inside the generated MLIR."""

        def fn(t):
            a = torch.exp(t) * 2
            b = torch.ops.spyre.test_host_copy(a)  # host fallback: a bundle boundary
            c = torch.exp(b) * 2
            return c

        x = torch.randn(64, 64, dtype=torch.float16, device="spyre")

        with (
            fresh_cache(),
            mock_patch(_LAUNCH_JOBPLAN),
            mock_patch(_PREPARE_KERNEL),
            mock_backend_compiler(),
            pytest.warns(UserWarning),
        ):
            _, source_codes = run_and_get_code(torch.compile(fn), x)
        src = source_codes[0]

        # No Python-side pool tensor allocation (uint8 SpyreTensorLayout) --
        # ordinary output buffers still legitimately use
        # spyre_empty_with_layout, so distinguish pool allocs by their
        # telltale uint8 dtype, same as
        # test_pool_alloc_scoped_per_bundle_across_fallback_boundary above.
        pool_alloc_lines = [
            line
            for line in src.splitlines()
            if "spyre_empty_with_layout" in line and "uint8" in line
        ]
        self.assertEqual(pool_alloc_lines, [])
        # Match the actual pool-variable assignment pattern
        # (call_kernel()'s pool_var_name = f"_pool_{name}"), not a bare
        # substring search -- this file's own path
        # (test_hbm_pool_planning.py) contains "_pool_" and would otherwise
        # false-positive via an embedded SourceLoc debug handle.
        self.assertIsNone(re.search(r"\b_pool_\w+\s*=", src))

    @config.patch({"lx_planning": False})
    def test_pool_size_kwarg_in_generated_sdsc_call(self):
        """define_kernel() must append pool_size=<N> to the generated
        async_compile.sdsc(...) call text for a kernel whose pool_size > 0,
        and pool_size=0 must never be emitted explicitly. See
        test_pool_size_kwarg_omitted_when_no_pool below for the omission
        case on a kernel with no pool usage at all."""

        def fn(x, y):
            a = x + y
            b = a * 2
            return b - x

        x = torch.randn(64, 64, dtype=torch.float16, device="spyre")
        y = torch.randn(64, 64, dtype=torch.float16, device="spyre")

        with (
            mock_patch(_LAUNCH_JOBPLAN),
            mock_patch(_PREPARE_KERNEL),
            mock_backend_compiler(),
        ):
            _, source_codes = run_and_get_code(torch.compile(fn), x, y)
        src = source_codes[0]

        self.assertIn("pool_size=", src)
        # Every async_compile.sdsc( call either has no pool_size kwarg, or a
        # positive one -- pool_size=0 must never be emitted explicitly.
        self.assertNotIn("pool_size=0", src)

    def _check_pool_size_kwarg_omitted(self) -> None:
        """A kernel with no pool usage gets no pool_size kwarg at all.

        With lx_planning enabled, the `a = x + y` intermediate is claimed by
        LX scratchpad planning before hbm_pool_planning ever sees it (see
        OP_OUTPUT_NOT_GOOD_FOR_LX_REUSE in scratchpad/utils.py), so this bundle
        has no pool-eligible buffer and define_kernel() must omit the
        pool_size kwarg entirely rather than emit pool_size=0.
        """

        def fn(x, y):
            a = x + y
            b = a * 2
            return b - x

        x = torch.randn(64, 64, dtype=torch.float16, device="spyre")
        y = torch.randn(64, 64, dtype=torch.float16, device="spyre")

        with (
            mock_patch(_LAUNCH_JOBPLAN),
            mock_patch(_PREPARE_KERNEL),
            mock_backend_compiler(),
        ):
            _, source_codes = run_and_get_code(torch.compile(fn), x, y)
        src = source_codes[0]

        self.assertIn("async_compile.sdsc(", src)
        self.assertNotIn("pool_size", src)

    @config.patch({"lx_planning": True})
    def test_pool_size_kwarg_omitted_when_no_pool(self):
        self._check_pool_size_kwarg_omitted()

    @config.patch({"lx_planning": True, "layout_solver": "simulated_annealing"})
    def test_pool_size_kwarg_omitted_when_no_pool_sa(self):
        """As above, with the simulated annealing solver placing `a` in LX."""
        self._check_pool_size_kwarg_omitted()

    @config.patch({"lx_planning": False})
    def test_alias_read_in_another_bundle_blocks_pool_eligibility(self):
        """A co-allocated sibling read by another bundle must keep the whole
        allocation off the pool.

        copy_forced's lowering builds a MutationLayoutSHOULDREMOVE buffer, so
        several names share one layout.allocation dict. Assigning a pool offset
        writes into that shared dict, relocating EVERY name on it -- including
        names that were never pool candidates and so were never passed to
        _is_cross_bundle. When such a sibling is read by another bundle, that
        bundle addresses it pool-relative while owning no pool, and
        generate_bundle asserts `pool_size=0 out of range ... for a bundle with
        a pool symbol present`.

        Three names on one allocation are required, which is why `acc` is
        written by TWO copy_forced calls: the zeros buffer and the first copy's
        result are written and read entirely inside the first bundle, so both
        are candidates; the second copy's result is read by the cat bundle, so
        it is correctly rejected -- and then dragged into the pool anyway by
        the two that were accepted. This mirrors sliding-window attention,
        where `output` is the dst of both the accumulator update and the final
        divide, and the per-block results are read by torch.cat.
        """

        def fn(x, y):
            outs = []
            for i in range(2):
                acc = torch.zeros_like(x)
                acc = torch.ops.spyre.copy_forced(x * (i + 1) + y, acc)
                acc = torch.ops.spyre.copy_forced(acc * 2, acc)
                outs.append(acc)
            return torch.cat(outs, dim=0)

        x = torch.randn(64, 64, dtype=torch.float16, device="spyre")
        y = torch.randn(64, 64, dtype=torch.float16, device="spyre")

        with (
            mock_patch(_LAUNCH_JOBPLAN),
            mock_patch(_PREPARE_KERNEL),
            mock_backend_compiler(),
        ):
            # Without the alias-read guard this raises InductorError from
            # generate_bundle's pool_size assertion.
            torch.compile(fn)(x, y)

    # A cat/pad output is an empty NopKernelSchedulerNode whose storage the copy
    # kernels write through MutationLayoutSHOULDREMOVE aliases sharing its
    # allocation dict. When hbm_pool_planning pools that dict, the nop's own
    # standalone spyre_empty_with_layout is dead and must not be emitted.

    @config.patch({"lx_planning": False})
    def test_pooled_cat_nop_not_allocated(self):
        def fn(a, b):
            z = torch.cat([a * 2, b + 1], dim=-1)  # read only inside the bundle
            return z + 1

        a = torch.randn(64, 128, dtype=torch.float16, device="spyre")
        b = torch.randn(64, 128, dtype=torch.float16, device="spyre")
        with (
            mock_patch(_LAUNCH_JOBPLAN),
            mock_patch(_PREPARE_KERNEL),
            mock_backend_compiler(),
        ):
            _, source_codes = run_and_get_code(torch.compile(fn), a, b)
        src = source_codes[0]
        # The cat storage is pooled (match the allocation marker, not a bare
        # "hbm_pool" substring: this file's own path appears in SourceLoc) ...
        self.assertIn("allocation={'hbm_pool'", src)
        self.assertRegex(src, r"pool_size=[1-9]\d*")
        # ... so only the graph output keeps a standalone (64, 256) tensor.
        self.assertEqual(len(_standalone_alloc_lines(src, "64, 256")), 1, src)
        self.assertEqual(_unbound_dels(src), [])

    @config.patch({"lx_planning": False})
    def test_pooled_pad_nop_not_allocated(self):
        def fn(a):
            return torch.nn.functional.pad(a * 2, (0, 64)) + 1

        a = torch.randn(64, 128, dtype=torch.float16, device="spyre")
        with (
            mock_patch(_LAUNCH_JOBPLAN),
            mock_patch(_PREPARE_KERNEL),
            mock_backend_compiler(),
        ):
            _, source_codes = run_and_get_code(torch.compile(fn), a)
        src = source_codes[0]
        self.assertIn("allocation={'hbm_pool'", src)
        self.assertRegex(src, r"pool_size=[1-9]\d*")
        self.assertEqual(len(_standalone_alloc_lines(src, "64, 192")), 1, src)
        self.assertEqual(_unbound_dels(src), [])

    @config.patch({"lx_planning": False})
    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_pooled_cat_nop_multi_bundle_no_dangling_del(self):
        """With a later bundle, the nop's free is not a trailing memory-planning
        line (those are popped), so it would be emitted as `del bufN`. It must be
        dropped together with the allocation."""

        def fn(a, b):
            z = torch.cat([a * 2, b + 1], dim=-1) + 1
            return torch.ops.spyre.test_host_copy(z) + 1  # a host fallback

        a = torch.randn(64, 128, dtype=torch.float16, device="spyre")
        b = torch.randn(64, 128, dtype=torch.float16, device="spyre")
        with (
            mock_patch(_LAUNCH_JOBPLAN),
            mock_patch(_PREPARE_KERNEL),
            mock_backend_compiler(),
        ):
            _, source_codes = run_and_get_code(torch.compile(fn), a, b)
        src = source_codes[0]
        self.assertGreaterEqual(src.count(".run("), 2, src)
        self.assertIn("allocation={'hbm_pool'", src)
        self.assertEqual(_unbound_dels(src), [])

    @config.patch({"lx_planning": False, "hbm_pool_planning": False})
    def test_unpooled_cat_nop_still_allocated(self):
        """Control: without pooling the nop IS the cat storage and must stay."""

        def fn(a, b):
            return torch.cat([a * 2, b + 1], dim=-1) + 1

        a = torch.randn(64, 128, dtype=torch.float16, device="spyre")
        b = torch.randn(64, 128, dtype=torch.float16, device="spyre")
        with (
            mock_patch(_LAUNCH_JOBPLAN),
            mock_patch(_PREPARE_KERNEL),
            mock_backend_compiler(),
        ):
            _, source_codes = run_and_get_code(torch.compile(fn), a, b)
        src = source_codes[0]
        self.assertNotIn("allocation={'hbm_pool'", src)
        self.assertEqual(len(_standalone_alloc_lines(src, "64, 256")), 2, src)


if __name__ == "__main__":
    unittest.main()
