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

"""Regression tests for LxContextSwitchingPass (scratchpad/lx_context_switching.py).

TestLxContextSwitching mirrors repro_lx_extern_clobber.py: an opaque custom
op with no native Spyre lowering (so Inductor emits a FallbackKernel) whose
eager body conditionally launches a *separate* compiled Spyre program. The
condition is a module-level global, not a Tensor argument, so the outer
program is traced/compiled exactly once and can never know at compile time
whether the nested launch will happen on a given call -- this is what makes
FallbackKernel dispatch opaque, and is the failure mode PR3683 and this pass
both address (from opposite ends: refuse residency vs. protect it).

The nested launch's own result is discarded; its only possible observable
effect is corrupting a buffer this graph still needs LX-resident at that
point. So correctness here means: the same compiled artifact, run once with
the nested launch suppressed and once with it firing, produces identical
output -- diff == 0, regardless of config.enable_lx_context_switching.

TestMarkLxSafe/TestIsCpuOnlyFallback cover the Layer-1 helpers directly and
need no compile or device.
"""

import contextlib
import unittest
from unittest import mock
from unittest.mock import patch

import torch

from torch._inductor import config as t_inductor_config

import torch_spyre  # noqa: F401
from torch_spyre._inductor import config as ts_inductor_config
from torch_spyre._inductor.scratchpad.lx_context_switching import (
    _is_cpu_only_fallback,
    mark_lx_safe,
)
from torch_spyre.ops.fallbacks import fallback_ops


@contextlib.contextmanager
def _pr3683_guard_disabled():
    """Force PR3683's blanket "never pin a buffer to LX across an extern
    kernel" guard off, independent of config.enable_lx_context_switching.

    Only for TestLxContextSwitching.test_neither_mechanism_reproduces_the_bug,
    to demonstrate the underlying failure mode when *neither* mechanism is
    active. Production code never runs with the guard forced off this way --
    the guard is otherwise only skipped via the config flag, which
    simultaneously turns LxContextSwitchingPass on (allocator.py's
    select_allocator()).

    The guard is patched where it is bound: in the allocator, which calls it in
    the residency checks, and in boundary_clones, whose input-clone hoist calls
    it.

    Imports the scratchpad modules lazily so importing this test module (and
    collecting TestMarkLxSafe/TestIsCpuOnlyFallback, which need neither
    allocator nor a device) doesn't require it to succeed.
    """
    from torch_spyre._inductor.scratchpad import allocator as ts_allocator
    from torch_spyre._inductor.scratchpad import boundary_clones

    with contextlib.ExitStack() as stack:
        for module in (ts_allocator, boundary_clones):
            stack.enter_context(
                patch.object(
                    module,
                    "_extern_kernel_in_live_range",
                    lambda graph, span, **_: False,
                )
            )
        yield


DEVICE = "spyre"
DTYPE = torch.float16


def _ns_has_op(ns: str, op: str) -> bool:
    return hasattr(getattr(torch.ops, ns, None), op)


# See module docstring. Use FRAGMENT + a re-registration guard so this module
# is safe to import more than once (the test harness re-imports test files
# under different module names during analysis + execution).
_LIB = torch.library.Library("test_lx_context_switching", "FRAGMENT")
_launch = False
_inner_fn = None
_inner_arg = None

if not _ns_has_op("test_lx_context_switching", "opaque_clone"):
    _LIB.define("opaque_clone(Tensor x) -> Tensor")

    def _opaque_clone_impl(x: torch.Tensor) -> torch.Tensor:
        if _launch:
            _inner_fn(_inner_arg)  # discarded; only the nested launch matters
        return x.clone()

    _LIB.impl(
        "opaque_clone", _opaque_clone_impl, dispatch_key="CompositeExplicitAutograd"
    )
    _LIB._register_fake("opaque_clone", lambda x: torch.empty_like(x))


def _model(x, ws, read_count=1):
    h = x
    for w in ws:
        r = h * 1.5 + 0.25  # live across the opaque op, at risk if LX-resident
        o = torch.ops.test_lx_context_switching.opaque_clone(h @ w)
        # read_count separate reads of r, not r*read_count -- liveness
        # (scratchpad/utils.py) counts distinct *operations* touching a buffer,
        # so folding read_count into one op (e.g. scaling r) would still count
        # as a single read; each += below is its own op in graph.operations,
        # straddling the opaque call same as the read_count=1 case.
        h = o
        for _ in range(read_count):
            h = h + r
    return h


class TestLxContextSwitching(unittest.TestCase):
    def setUp(self):
        global _launch
        _launch = False
        torch.manual_seed(0xC0FFEE)
        torch.compiler.reset()
        # This op/model pair is reused across every test method (and across
        # manual debugging runs), so the on-disk FxGraphCache can serve a
        # stale artifact compiled under a *different*
        # config.enable_lx_context_switching value -- that value isn't part
        # of upstream Inductor's own cache-key inputs. Matches
        # test_scratchpad_use.py's BaseTestScratchpadUsage.setUp.
        self._caches_disabled = t_inductor_config.patch("force_disable_caches", True)
        self._caches_disabled.__enter__()
        self._coopt_off = ts_inductor_config.patch({"co_optimizing_lx_planning": False})
        self._coopt_off.__enter__()

    def tearDown(self):
        global _launch
        _launch = False
        self._coopt_off.__exit__(None, None, None)
        self._caches_disabled.__exit__(None, None, None)
        torch.compiler.reset()

    def _run_launch_diff(self, layers: int, n: int, read_count: int = 1) -> float:
        global _launch, _inner_fn, _inner_arg

        _inner_fn = torch.compile(lambda t: t * 2.0 + 1.0, dynamic=False)
        # 256x256, not 64x64: the nested launch's own LX planning starts fresh
        # from address 0, independent of the outer graph's placement, so `r`
        # is only actually at risk if the nested launch's LX footprint is big
        # enough to reach r's offset. Empirically, 64x64 and 128x128 never
        # overlap it (this canary silently stopped reproducing after #5fdd1f08
        # made ExternKernel-adjacent buffers ineligible for LX elsewhere in
        # the graph, shifting r's offset); 256x256 reliably does.
        _inner_arg = torch.ones(256, 256, dtype=DTYPE, device=DEVICE)
        _launch = True
        _inner_fn(_inner_arg)  # compile + warm before the outer program runs
        _launch = False

        x = torch.randn(n, n, dtype=DTYPE, device=DEVICE)
        ws = [
            torch.randn(n, n, dtype=DTYPE, device=DEVICE) / (n**0.5)
            for _ in range(layers)
        ]

        compiled = torch.compile(_model, dynamic=False)
        without = compiled(x, ws, read_count).to("cpu").float()
        _launch = True
        with_launch = compiled(x, ws, read_count).to("cpu").float()
        _launch = False

        return (with_launch - without).abs().max().item()

    def test_neither_mechanism_reproduces_the_bug(self):
        """Baseline/canary, run first: with PR3683's guard forced off AND
        context switching off, nothing protects `r` across the opaque call --
        the nested launch's independent LX planning clobbers it, same as
        pre-PR3683. This is the failure mode both mechanisms exist to
        prevent; if this ever stops reproducing, suspect the test vehicle
        (op/model shape) has drifted, not that the bug is gone -- neither
        real mechanism is exercised in this configuration."""
        with (
            ts_inductor_config.patch({"enable_lx_context_switching": False}),
            _pr3683_guard_disabled(),
        ):
            diff = self._run_launch_diff(layers=1, n=128)
        self.assertGreater(diff, 0.0)

    def test_pr3683_guard_alone_is_correct(self):
        """PR3683's guard active, context switching off: refuses `r`
        residency on LX outright, so the opaque call has nothing to
        clobber."""
        with ts_inductor_config.patch({"enable_lx_context_switching": False}):
            diff = self._run_launch_diff(layers=1, n=128)
        self.assertEqual(diff, 0.0)

    def test_context_switching_alone_is_correct(self):
        """Default (on): PR3683's guard is skipped (see allocator.py's
        matching comments), so `r` can go LX-resident across the opaque
        call -- LxContextSwitchingPass brackets the call with dump/restore
        instead, protecting it directly."""
        with ts_inductor_config.patch({"enable_lx_context_switching": True}):
            diff = self._run_launch_diff(layers=1, n=128)
        self.assertEqual(diff, 0.0)

    def test_correct_at_higher_read_count(self):
        """Both mechanisms stay correct as read_count grows past the
        docs/benchmark table's read_count=1 -- only the *cost* story
        (dump/restore's fixed 2*size/BW vs. the guard's (1+read_count)*size/BW,
        scratchpad_planning.md's "LX context switching" section) is supposed
        to depend on read_count, not correctness. The canary (neither
        mechanism) is included for contrast: unprotected corruption grows
        with read_count too (each extra read of the clobbered buffer
        compounds into the output), which is expected and not itself a bug --
        see test_neither_mechanism_reproduces_the_bug for that mechanism on
        its own."""
        for read_count in (2, 4):
            with self.subTest(read_count=read_count):
                # _run_launch_diff doesn't reset dynamo/inductor state itself
                # (only setUp/tearDown do, once per test *method*) -- the
                # three separate test_*_is_correct methods each get that reset
                # for free between them, but three _run_launch_diff calls in
                # one method/subTest do not, so it is done explicitly here.
                # Skipping this makes the canary silently stop reproducing
                # (state left over from the guard/context-switching runs
                # above changes where `r` lands in LX).
                torch.compiler.reset()
                with ts_inductor_config.patch({"enable_lx_context_switching": False}):
                    guard_diff = self._run_launch_diff(
                        layers=1, n=128, read_count=read_count
                    )
                self.assertEqual(guard_diff, 0.0)

                torch.compiler.reset()
                with ts_inductor_config.patch({"enable_lx_context_switching": True}):
                    ctx_switch_diff = self._run_launch_diff(
                        layers=1, n=128, read_count=read_count
                    )
                self.assertEqual(ctx_switch_diff, 0.0)

                torch.compiler.reset()
                with (
                    ts_inductor_config.patch({"enable_lx_context_switching": False}),
                    _pr3683_guard_disabled(),
                ):
                    canary_diff = self._run_launch_diff(
                        layers=1, n=128, read_count=read_count
                    )
                self.assertGreater(canary_diff, 0.0)


class TestMarkLxSafe(unittest.TestCase):
    """No compile/device needed -- pure attribute/membership checks."""

    def test_mark_lx_safe_sets_attribute(self):
        op = torch.ops.aten.clone.default
        self.assertFalse(getattr(op, "_spyre_lx_safe", False))
        try:
            mark_lx_safe(op)
            self.assertTrue(op._spyre_lx_safe)
        finally:
            op._spyre_lx_safe = False


class TestCollectivesAreNotBracketed(unittest.TestCase):
    """Collectives and waits are never bracketed, even with LX-resident buffers
    live across them.

    They are ``_CollectiveKernel``s, so ``FallbackKernel``s, but their bodies run
    in spyre-comms and never launch a nested compile.  Bracketing them dumps and
    restores every straddling buffer around each all_reduce, which costs a TP
    decode step two extra kernels per collective.  Built with the upstream
    factories, as the lowerings build them; no compile or device needed.
    """

    def setUp(self):
        from contextlib import ExitStack

        from torch import fx
        from torch._inductor.graph import GraphLowering
        from torch._inductor.virtualized import V
        from torch._subclasses.fake_tensor import FakeTensorMode

        gm = fx.symbolic_trace(lambda: None)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(V.set_fake_mode(FakeTensorMode()))
        stack.enter_context(V.set_graph_handler(GraphLowering(gm)))
        # process_kernel reads the FX node being lowered (newer torch checks
        # its target); a lowering always has one, so provide the graph's own.
        stack.enter_context(V.set_current_node(next(iter(gm.graph.nodes))))

    def test_collectives_are_skipped(self):
        from torch._inductor.ir import FixedLayout, InputBuffer, StorageBox, TensorBox
        from torch._inductor.virtualized import V

        from torch_spyre._inductor.ir import (
            AllGatherKernel,
            AllReduceKernel,
            WaitKernel,
        )
        from torch_spyre._inductor.scratchpad import lx_context_switching as lcs

        def operand(name):
            buf = InputBuffer(
                name=name,
                layout=FixedLayout(torch.device("cpu"), DTYPE, [8, 64], [64, 1]),
            )
            V.graph.name_to_buffer[name] = buf
            V.graph.graph_inputs[name] = buf
            return TensorBox(StorageBox(buf))

        c10d = torch.ops._c10d_functional
        x = operand("x")
        AllReduceKernel.create_inplace(c10d.all_reduce_.default, x, "sum", "group0")
        WaitKernel.create_wait(c10d.wait_tensor.default, x)
        gathered = AllGatherKernel.create_out_of_place(
            c10d.all_gather_into_tensor.default, operand("y"), 2, "group0"
        )
        WaitKernel.create_wait(c10d.wait_tensor.default, TensorBox.create(gathered))
        kinds = {type(op) for op in V.graph.operations}
        self.assertTrue(
            {AllReduceKernel, AllGatherKernel, WaitKernel} <= kinds, "fixture drifted"
        )

        # Every op would otherwise be bracketed: one LX buffer straddles them all.
        at_risk = [mock.sentinel.lx_resident]
        with patch.object(lcs, "_at_risk_buffers", return_value=at_risk):
            self.assertEqual(lcs._select_bracket_targets(V.graph), [])


class TestBracketPlacement(unittest.TestCase):
    """The dump goes right before its target op and the restore right after it, in the
    list that holds the target (stage 8.1). Driven with stubs: no compile, no device.

    Placing by flat index put a restore after a body's LAST target op just past the
    body; naming the target puts it in the body, beside the target.
    """

    class _Layout:
        def unallocated_copy(self):
            return object()

    class _Buf:
        """Stands in for ComputedBuffer: the passes only name it, store it, and
        read a few attributes."""

        def __init__(self, name=None, layout=None, data=None):
            self.name = name
            self.layout = (
                layout if layout is not None else TestBracketPlacement._Layout()
            )
            self.origins = {mock.MagicMock()}
            self.data = mock.Mock(origins=set())

        def get_name(self):
            return self.name

        def get_operation_name(self):
            return self.name

        def __repr__(self):
            return f"_Buf({self.name})"

    def _run(self, real, call):
        """Run ``call(lcs, graph, editor, buf)`` with the buffer machinery stubbed.
        New ops are appended at the top level, as ``register_operation`` does."""
        from types import SimpleNamespace

        from torch_spyre._inductor.loop_node import OpsView
        from torch_spyre._inductor.scratchpad import lx_context_switching as lcs

        graph = SimpleNamespace(
            operations=OpsView(real), register_buffer=lambda b: b.get_name()
        )
        editor = SimpleNamespace(fx_graph=mock.MagicMock(), clone_aten_op=None)
        with (
            patch.object(lcs, "ComputedBuffer", self._Buf),
            patch.object(lcs, "FixedTiledLayout", self._Layout),
            patch.object(
                lcs,
                "clone_lowering",
                lambda b: SimpleNamespace(data=SimpleNamespace(data=object())),
            ),
            patch.object(lcs, "MutationLayoutSHOULDREMOVE", lambda b: object()),
            patch.object(lcs, "copy_op_metadata", lambda *a, **k: None),
            patch.object(
                lcs, "register_operation_after_graph_edit", lambda g, b: real.append(b)
            ),
        ):
            return call(lcs, graph, editor, self._Buf("buf"))

    @staticmethod
    def _node(body):
        from torch_spyre._inductor.loop_node import LoopNode

        return LoopNode("loop", body, induction=None, trip_count=4)

    def test_the_restore_stays_in_the_body_when_its_target_is_the_last_op(self):
        x, target, after = (self._Buf(n) for n in ("x", "target", "after"))
        node = self._node([x, target])
        real = [node, after]

        def call(lcs, graph, editor, buf):
            fx = mock.MagicMock()
            return lcs._restore_buffers(
                graph, editor, target, fx, [buf], {"buf": (fx, self._Buf("dump"))}
            )

        (restore,) = self._run(real, call)
        self.assertEqual(node.body, [x, target, restore])
        self.assertEqual(real, [node, after])

    def test_the_restore_follows_a_top_level_target(self):
        a, target, z = (self._Buf(n) for n in ("a", "target", "z"))
        real = [a, target, z]

        def call(lcs, graph, editor, buf):
            fx = mock.MagicMock()
            return lcs._restore_buffers(
                graph, editor, target, fx, [buf], {"buf": (fx, self._Buf("dump"))}
            )

        (restore,) = self._run(real, call)
        self.assertEqual(real, [a, target, restore, z])

    def test_the_dump_stays_in_the_body_when_its_target_is_the_first_op(self):
        target, y, before = (self._Buf(n) for n in ("target", "y", "before"))
        node = self._node([target, y])
        real = [before, node]

        def call(lcs, graph, editor, buf):
            return lcs._dump_buffers(graph, editor, target, mock.MagicMock(), [buf])

        dumped = self._run(real, call)
        (_fx, dump_buf) = dumped["buf"]
        self.assertEqual(node.body, [dump_buf, target, y])
        self.assertEqual(real, [before, node])


class TestAtRiskBuffers(unittest.TestCase):
    """Which LX-resident buffers straddle a fallback, as the program sees it: a
    buffer is at risk when its live interval holds a slot before the kernel and the
    kernel's own. Driven with stubs: no compile, no device.

    Only an extern kernel off Spyre may stay in a loop body (the loop checker's
    rule 7 keeps Spyre ones out), so that is the one case where the interval and
    the flat uses disagree.
    """

    class _Op:
        """A stub op: a name and the buffers it reads and writes."""

        def __init__(self, name, reads=(), writes=()):
            from torch._inductor.dependencies import ReadWrites, StarDep
            from torch.utils._ordered_set import OrderedSet

            self.name = name
            self.rw = ReadWrites(
                OrderedSet(StarDep(r) for r in reads),
                OrderedSet(StarDep(w) for w in writes),
                OrderedSet(),
            )

        def get_name(self):
            return self.name

        def get_operation_name(self):
            return self.name

        def __repr__(self):
            return f"_Op({self.name})"

    def _at_risk(self, ops, fk, inputs=()):
        """Names ``_at_risk_buffers`` returns at ``fk``'s slot, every buffer
        resident."""
        from types import SimpleNamespace

        from torch_spyre._inductor import loop_queries
        from torch_spyre._inductor.loop_node import OpsView
        from torch_spyre._inductor.loop_queries import LoopProgram
        from torch_spyre._inductor.scratchpad import lx_context_switching as lcs

        graph = SimpleNamespace(
            operations=OpsView(ops),
            graph_input_names=list(inputs),
            get_buffer=lambda name: name,
        )
        with (
            patch.object(loop_queries, "op_read_writes", lambda op: op.rw),
            patch.object(lcs, "_is_lx_resident", lambda graph, name: True),
        ):
            program = LoopProgram(graph)
            fk_idx = list(graph.operations).index(fk)
            return lcs._at_risk_buffers(graph, fk_idx, program)

    @staticmethod
    def _node(body):
        from torch_spyre._inductor.loop_node import LoopNode

        return LoopNode("loop", body, induction=None, trip_count=4)

    def test_a_buffer_read_in_the_body_before_a_fallback_in_the_body_is_at_risk(self):
        # b is born before the loop and read in the body before an off-Spyre
        # fallback in the same body, with no read after the loop: the next trip
        # reads b after the fallback, though b's flat uses end before it.
        w = self._Op("w", writes=["b"])
        reader = self._Op("reader", reads=["b"], writes=["r"])
        fk = self._Op("fk", writes=["fk"])
        ops = [w, self._node([reader, fk])]
        self.assertIn(
            "b",
            self._at_risk(ops, fk),
            "the next trip reads b after fk has run, so b straddles fk",
        )

    def test_a_buffer_last_read_in_a_loop_is_not_at_risk_at_a_fallback_after_it(self):
        # The loop ends before the fallback and nothing reads b after the loop,
        # so no later trip reads b after the fallback has run.
        w = self._Op("w", writes=["b"])
        reader = self._Op("reader", reads=["b"], writes=["r"])
        fk = self._Op("fk", writes=["fk"])
        ops = [w, self._node([reader, self._Op("k")]), fk]
        self.assertEqual(self._at_risk(ops, fk), [])

    def test_a_buffer_never_accessed_is_not_at_risk(self):
        # A graph input that no op names has no live interval. x, which does
        # straddle fk, shows the check still finds one.
        fk = self._Op("fk", writes=["fk"])
        ops = [self._Op("a", writes=["x"]), fk, self._Op("z", reads=["x"])]
        self.assertEqual(self._at_risk(ops, fk, inputs=["unused"]), ["x"])


class TestIsCpuOnlyFallback(unittest.TestCase):
    def test_matches_registered_fallback_ops(self):
        # Sampled from the registry instead of naming an op: entries graduate
        # out of fallback_ops as device support lands -- aten.sin / aten.cos
        # did, which is what broke the aten.sin.default this used to assert --
        # and any hardcoded name makes that a failure here rather than in the
        # suite that owns the op.  What is worth pinning is the wiring: this
        # helper reads the same list ops/fallbacks.py fills.
        self.assertTrue(fallback_ops, "ops/fallbacks.py registered no fallbacks")
        for op in fallback_ops:
            self.assertTrue(_is_cpu_only_fallback(op), f"{op} not seen as fallback")

    def test_rejects_non_fallback_ops(self):
        self.assertNotIn(torch.ops.aten.mm.default, fallback_ops)
        self.assertFalse(_is_cpu_only_fallback(torch.ops.aten.mm.default))


if __name__ == "__main__":
    unittest.main()
