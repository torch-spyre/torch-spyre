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

"""Checks of how ``enable_spyre_context`` disables the joint-graph softmax pass.

torch's ``joint_graph.pass_patterns`` is ``[patterns, <softmax pass>]``. Spyre
turns the second one (``mul_softmax_pattern`` / ``div_softmax_pattern``) off for
the length of a compile. The context can be entered twice for one compile:
``compile_fx`` calls the Spyre-wrapped global ``compile_fx`` again under
``config.patch`` when it gets ``config_patches`` (``torch.compile(options=...)``
or ``mode=``). The softmax pass must be removed by identity, so that the nested
entry keeps ``joint_graph.patterns``, the main pass.

The context tests need no device; the re-entry test compiles on Spyre.
"""

import unittest
from unittest import mock

import torch
from torch._inductor import graph as inductor_graph
from torch._inductor.fx_passes import joint_graph
from torch._inductor.ir import Loops

import torch_spyre  # noqa: F401  registers the "spyre" device
from torch_spyre._inductor import patches
from torch_spyre._inductor.patches import enable_spyre_context

DEVICE = torch.device("spyre")


def _spyre_available() -> bool:
    try:
        return torch.spyre.is_available()
    except Exception:
        return False


class TestJointGraphSoftmaxPassPatch(unittest.TestCase):
    def setUp(self):
        super().setUp()
        torch.manual_seed(0xAFFE)
        saved_passes = list(joint_graph.pass_patterns)
        saved_softmax = getattr(patches, "_joint_graph_softmax_pass", None)

        def restore():
            joint_graph.pass_patterns[:] = saved_passes
            patches._joint_graph_softmax_pass = saved_softmax

        self.addCleanup(restore)
        self.before = list(joint_graph.pass_patterns)

    def assert_same_passes(self, actual, expected):
        self.assertEqual(len(actual), len(expected), actual)
        for a, e in zip(actual, expected):
            self.assertIs(a, e)

    def test_context_drops_only_softmax_pass(self):
        self.assertEqual(len(self.before), 2)
        self.assertIs(self.before[0], joint_graph.patterns)
        with enable_spyre_context([]):
            self.assert_same_passes(joint_graph.pass_patterns, [joint_graph.patterns])
        self.assert_same_passes(joint_graph.pass_patterns, self.before)

    def test_nested_context_keeps_main_pass(self):
        """A second entry for the same compile must not remove the main pass."""
        with enable_spyre_context([]):
            with enable_spyre_context([]):
                self.assert_same_passes(
                    joint_graph.pass_patterns, [joint_graph.patterns]
                )
            self.assert_same_passes(joint_graph.pass_patterns, [joint_graph.patterns])
        self.assert_same_passes(joint_graph.pass_patterns, self.before)

    def test_unexpected_pass_layout_raises(self):
        """A torch release with another layout fails loudly, patching nothing."""
        patches._joint_graph_softmax_pass = None
        old_loop = Loops.has_large_inner_fn
        joint_graph.pass_patterns[:] = [joint_graph.patterns]
        with self.assertRaisesRegex(RuntimeError, "softmax pass"):
            with enable_spyre_context([]):
                pass
        self.assert_same_passes(joint_graph.pass_patterns, [joint_graph.patterns])
        self.assertIs(Loops.has_large_inner_fn, old_loop)

    @unittest.skipUnless(_spyre_available(), "needs a Spyre device")
    def test_reentry_with_options_keeps_main_pass(self):
        """torch.compile(options=...) lowers with the main pass still in place."""
        seen = []
        original_init = inductor_graph.GraphLowering.__init__

        def recording_init(graph_self, *args, **kwargs):
            seen.append(list(joint_graph.pass_patterns))
            return original_init(graph_self, *args, **kwargs)

        def fn(x, w):
            return torch.softmax(x @ w, dim=-1) * 2.0 + 1.0

        x = torch.randn(64, 128, dtype=torch.float16)
        w = torch.randn(128, 64, dtype=torch.float16)
        expected = fn(x, w)

        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        compiled = torch.compile(fn, options={"epilogue_fusion": False})
        with mock.patch.object(
            inductor_graph.GraphLowering, "__init__", recording_init
        ):
            actual = compiled(x.to(DEVICE), w.to(DEVICE)).cpu()

        self.assertTrue(seen, "GraphLowering was never built: no real compile")
        for passes in seen:
            self.assert_same_passes(passes, [joint_graph.patterns])
        self.assert_same_passes(joint_graph.pass_patterns, self.before)
        # fp16 matmul with K=128, then softmax: outputs lie in [1, 3]; the device
        # and the CPU reference differ by about 0.05 at most here.
        torch.testing.assert_close(actual, expected, atol=0.1, rtol=0.1)


if __name__ == "__main__":
    unittest.main()
