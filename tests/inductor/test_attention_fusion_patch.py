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

"""Host checks of the patch that turns attention fusion off for Spyre (#7185).

``_patch_attention_fusion`` in ``torch_spyre/_inductor/patches.py`` relies on how
torch registers and applies the ``_sfdp_pattern_*`` entries. These tests need no
device. They check that every entry is gated, that only a Spyre compile refuses
the match, and that the torch code the patch relies on has not changed.
"""

import hashlib
import inspect
import unittest
from unittest import mock

import torch
from torch._inductor import pattern_matcher
from torch._inductor.fx_passes import fuse_attention, joint_graph

import torch_spyre  # noqa: F401  registers the "spyre" device
from torch_spyre._inductor import patches

# sha256 of inspect.getsource() for the torch this patch was checked against. A
# torch bump that changes one of these fails here, so the patch is reviewed.
UPSTREAM_SOURCE_SHA256 = {
    fuse_attention._sfdp_init: (
        "ca900acbb1e1f398156df628c6bf59bd7d07894dbe85cb0aab011096c22e6849"
    ),
    joint_graph.lazy_init: (
        "0d2451027503be6e62bc8204eff9f8872dbc05adbe423a9e6016d8872010840a"
    ),
    pattern_matcher.gen_register_replacement: (
        "794753c625b5197b4570874f7d135e237c7af23d6ed588b17bed58b0c84a1b1e"
    ),
    pattern_matcher.PatternMatcherPass.apply: (
        "ce329981a7a373f8c78914d06f6692d7b105fe07a87ce5b3f13978a8b8495503"
    ),
}


def _attention_entries():
    return [
        entry
        for entries in joint_graph.patterns.patterns.values()
        for entry in entries
        if (getattr(entry, "pattern_name", None) or "").startswith("_sfdp_pattern_")
    ]


class TestAttentionFusionPatch(unittest.TestCase):
    def test_every_entry_is_gated_for_each_input_device(self):
        """lazy_init registers again for a new device: those are gated too."""
        for device in (torch.device("cpu"), torch.device("meta")):
            joint_graph.lazy_init(device)
            entries = _attention_entries()
            self.assertTrue(entries, "no _sfdp_pattern_ entry: review the patch")
            for entry in entries:
                self.assertTrue(
                    hasattr(entry.extra_check, "_spyre_gated"), entry.pattern_name
                )

    def test_only_a_spyre_compile_refuses_the_match(self):
        entry = mock.Mock(pattern_name="_sfdp_pattern_1", extra_check=lambda m: True)
        registered = mock.Mock(patterns={"key": [entry]})
        with mock.patch.object(joint_graph, "patterns", registered):
            patches._gate_attention_fusion()
        with mock.patch("torch_spyre._inductor.in_spyre_compile", return_value=True):
            self.assertFalse(entry.extra_check(None))
        with mock.patch("torch_spyre._inductor.in_spyre_compile", return_value=False):
            self.assertTrue(entry.extra_check(None))

    def test_upstream_is_unchanged(self):
        for fn, expected in UPSTREAM_SOURCE_SHA256.items():
            with self.subTest(fn=fn.__qualname__):
                actual = hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
                self.assertEqual(
                    actual,
                    expected,
                    "torch changed code that _patch_attention_fusion in patches.py "
                    "relies on: review the patch, then update the hash",
                )


if __name__ == "__main__":
    unittest.main()
