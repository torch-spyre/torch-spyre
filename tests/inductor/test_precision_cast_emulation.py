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

"""``torch._inductor.config.emulate_precision_casts`` on the Spyre device.

With the setting on, Inductor's pointwise lowering wraps each low-precision op
in ``ops.to_dtype(value, dtype, use_compute_types=False)`` followed by
``ops.to_dtype(value, dtype)``: a cast to the op's own dtype, with no
``src_dtype``. ``SpyreOpFuncs.to_dtype`` cannot lower a cast without a source
dtype, so every Spyre compile failed there.

The setting is not exotic: PyTorch's compiler bisector flips it as one of its
Inductor subsystems, so every bisection of a Spyre program hit the error.

The emulation has nothing to do on Spyre, whose kernels compute in the device
dtype (DL16, for float16 and bfloat16 alike), so the request is dropped before
lowering
(``TestDropPrecisionCastBarriers``, ``TestEmulatePrecisionCastsOnDevice``).
Accepting the cast in ``to_dtype`` would not be enough: a marked ``div``,
``where`` or ``softmax`` still fails to lower with the cast out of the way
(``Cannot resolve target for 'truediv'``).

Only ``TestEmulatePrecisionCastsOnDevice`` needs a card.
"""

import unittest

import torch
import torch._dynamo
import torch._inductor.config as inductor_config

import torch_spyre  # noqa: F401
from torch_spyre._inductor.precision_cast_barriers import (
    BARRIER_META_KEY,
    drop_precision_cast_barriers,
)

# NB: plain unittest, not torch.testing._internal.common_utils.run_tests, which
# seeds the Spyre device and would turn the CPU-only classes into device tests.


class TestDropPrecisionCastBarriers(unittest.TestCase):
    def _graph(self) -> torch.fx.Graph:
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        y = graph.call_function(torch.add, (x, x))
        z = graph.call_function(torch.relu, (y,))
        graph.output(z)
        return graph

    def test_marks_are_removed_from_every_node(self):
        graph = self._graph()
        for node in graph.nodes:
            node.meta[BARRIER_META_KEY] = True
        drop_precision_cast_barriers(graph)
        self.assertFalse(any(BARRIER_META_KEY in n.meta for n in graph.nodes))

    def test_other_meta_is_kept(self):
        graph = self._graph()
        for node in graph.nodes:
            node.meta[BARRIER_META_KEY] = True
            node.meta["val"] = node.name
        drop_precision_cast_barriers(graph)
        self.assertEqual(
            [n.meta for n in graph.nodes], [{"val": n.name} for n in graph.nodes]
        )

    def test_unmarked_graph_is_left_alone(self):
        graph = self._graph()
        drop_precision_cast_barriers(graph)
        self.assertEqual([n.meta for n in graph.nodes], [{}] * 4)

    def test_key_matches_the_one_upstream_writes(self):
        # The key is upstream's, not ours. If PyTorch renames it, the pass goes
        # quiet and the device tests below fail; this names the cause.
        import inspect

        import torch.fx.experimental.proxy_tensor as proxy_tensor

        self.assertIn(f'"{BARRIER_META_KEY}"', inspect.getsource(proxy_tensor))


def _chain(x, y):
    # Fuses into one kernel: the case where a CPU kernel's rounding differs
    # from eager's and the emulation would insert casts between the ops.
    return torch.relu(x + y * 2.0).sum(dim=-1)


def _pointwise_chain(x, y):
    return torch.relu(x + y * 2.0)


def _add(x, y):
    return torch.relu(x + y)


# Bound on a device result against the same expression in float32. The inputs
# are clamped to [-4, 4], so every value in ``_pointwise_chain`` and ``_add`` is
# below 16 in magnitude. DL16 values are at most 1/64 apart there, and the chain
# rounds four times (each input, the product, the sum). A bfloat16 result is
# rounded once more on the way back, to values at most 1/16 apart.
_ATOL = 1 / 16


class TestEmulatePrecisionCastsOnDevice(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(64, 128, dtype=torch.float16).clamp(-4, 4)
        self.y = torch.randn(64, 128, dtype=torch.float16).clamp(-4, 4)

    def tearDown(self):
        torch._dynamo.reset()

    def _run(self, fn, emulate: bool) -> torch.Tensor:
        torch._dynamo.reset()
        with inductor_config.patch(emulate_precision_casts=emulate):
            return torch.compile(fn)(self.x.to("spyre"), self.y.to("spyre")).cpu()

    def _assert_on_equals_off(self, fn):
        self.assertTrue(
            torch.equal(self._run(fn, emulate=True), self._run(fn, emulate=False))
        )

    def _assert_close_to_float32(self, out, fn):
        expected = fn(self.x.float(), self.y.float())
        torch.testing.assert_close(out.float(), expected, atol=_ATOL, rtol=0)

    def test_compiled_chain_matches_float32(self):
        out = self._run(_pointwise_chain, emulate=True)
        self._assert_close_to_float32(out, _pointwise_chain)

    def test_the_setting_does_not_change_the_result(self):
        # There is no wider compute dtype on Spyre, so there is nothing for the
        # emulation to change: on and off must be the same kernel.
        self._assert_on_equals_off(_chain)

    def test_ops_the_marks_broke_beyond_to_dtype(self):
        # With only ``to_dtype`` fixed these three still failed to lower while
        # their nodes carried the mark; dropping the marks is what fixes them.
        cases = {
            "div": lambda x, y: x / (y.abs() + 1.0),
            "where": lambda x, y: torch.where(x > 0, x, y),
            "softmax": lambda x, y: torch.softmax(x, -1),
        }
        for name, fn in cases.items():
            with self.subTest(op=name):
                self._assert_on_equals_off(fn)

    def test_explicit_casts_give_the_same_result(self):
        # The setting also changes how upstream treats explicit low-precision
        # casts, and neither change reads the marks. The lowering of a cast is
        # told not to use a compute dtype, which Spyre does not have. The
        # joint-graph pass that folds two casts into one keeps a pair whose
        # first cast loses precision ("lossy pair" below; the others fold or
        # stay whatever the setting is).
        cases = {
            "widen": lambda x, y: x.float() + y.float(),
            "narrow": lambda x, y: (x.float() * 3.0).half(),
            "round trip": lambda x, y: (x.float() * 3.0).half().float().sum(dim=-1),
            "mixed": lambda x, y: x.to(torch.float32) + y,
            "lossy pair": lambda x, y: (x.float() * 3.0).bfloat16().half(),
        }
        for name, fn in cases.items():
            with self.subTest(case=name):
                self._assert_on_equals_off(fn)

    def test_bfloat16_chain_compiles(self):
        self.x, self.y = self.x.to(torch.bfloat16), self.y.to(torch.bfloat16)
        self._assert_on_equals_off(_add)
        self._assert_close_to_float32(self._run(_add, emulate=True), _add)

    def _eager_add(self, emulate: bool) -> torch.Tensor:
        with inductor_config.patch(emulate_precision_casts=emulate):
            return _add(self.x.to("spyre"), self.y.to("spyre")).cpu()

    def test_eager_op_compiles(self):
        # A Spyre eager op is a compiled kernel too, and the setting is global.
        out = self._eager_add(emulate=True)
        self.assertTrue(torch.equal(out, self._eager_add(emulate=False)))
        self._assert_close_to_float32(out, _add)


if __name__ == "__main__":
    unittest.main()
