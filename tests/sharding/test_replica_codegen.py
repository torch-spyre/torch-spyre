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

"""Compile-path guards for per-core and per-HBM-group replicas (#7011).

A localized replica in a non-unified kernel gives every core its own start
address: the first byte of copy ``core_to_replica[c]``, resolved at launch
(``SymbolicArgKind::kReplicaAddress``). Each core reads the whole operand, so
the planner and the codegen guards admit it only as an input whose index
does not walk the shard dim. Pure-python tests (no device); the end-to-end
kernels are in test_sharded_add.py and test_sharded_bmm.py.
"""

from __future__ import annotations

import types

import pytest
import sympy

from torch_spyre._inductor import sharded_hbm
from torch_spyre._inductor.codegen.compute_ops import SymbolKind
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.sharded_hbm import (
    ReplicatedPlacement,
    verify_mixed_args,
    verify_non_unified_split,
)
from torch_spyre.sharding import ReplicaLocality

MB, OUT = sympy.Symbol("mb"), sympy.Symbol("out")
R_GROUP = ReplicatedPlacement(
    locality=ReplicaLocality.HBM_GROUP,
    copies=2,
    copy_device_bytes=256,
    core_to_replica=tuple(c % 2 for c in range(8)),
)


def expects_raise(test):
    """Tag a rejection test (see tests/inductor/utils_inductor.py)."""
    test._expects_raise = True
    return test


def _spec(args, num_cores=8):
    """An SDSCSpec splitting ``mb`` num_cores ways, core c -> slice c."""
    from torch_spyre._C import DataFormats
    from torch_spyre._inductor.codegen.superdsc import SDSCSpec

    core_id = sympy.Symbol("core_id")
    return SDSCSpec(
        opfunc="add",
        execution_unit="sfp",
        data_format=DataFormats.SEN169_FP16,
        num_inputs=len(args) - 1,
        iteration_space={MB: 32, OUT: 128},
        num_cores=num_cores,
        work_slices={MB: num_cores, OUT: 1},
        core_id_to_work_slice={
            MB: sympy.Mod(core_id, num_cores),
            OUT: sympy.Integer(0),
        },
        padding={},
        layouts={},
        args=args,
        constants={},
        coordinate_masking={},
    )


def _arg(arg_index, indexed, *, shard=False, replica=False, allocation=None):
    from torch_spyre._inductor.codegen.superdsc import SDSCArgs

    return SDSCArgs(
        layout="INPUT",
        dim_order=[],
        data_format=None,
        scales={d: 1 for d in indexed},
        strides={},
        offsets={},
        max_dim_sizes={},
        allocation=allocation or {},
        start_address=0,
        backGap={},
        arg_index=arg_index,
        non_unified_shard_bytes=1024 if shard else 0,
        non_unified_shard_dim=MB if shard else None,
        replica_copy_bytes=256 if replica else 0,
        replica_core_map=R_GROUP.core_to_replica if replica else None,
    )


def _sharded_plus_bias(bias_indexes=(OUT,)):
    """``x_shard + bias``: a sharded input, a replica bias, a sharded output."""
    x = _arg(0, (MB, OUT), shard=True)
    bias = _arg(1, bias_indexes, replica=True)
    out = _arg(2, (MB, OUT), shard=True)
    return _spec([x, bias, out]), [x, out], bias


def test_localized_replica_arg_is_non_unified_but_not_sharded():
    _, _, bias = _sharded_plus_bias()
    assert bias.localized_replica and bias.non_unified and not bias.sharded


def test_localized_replica_in_the_bundle_is_unified():
    bias = _arg(1, (OUT,), replica=True, allocation={"hbm_pool": 0})
    assert not bias.localized_replica and not bias.non_unified


def test_whole_read_of_a_localized_replica_passes_the_guards():
    spec, sharded, _ = _sharded_plus_bias()
    verify_mixed_args(spec, sharded)
    verify_non_unified_split(spec, sharded)


@expects_raise
def test_localized_replica_that_walks_the_split_fails_closed():
    spec, sharded, _ = _sharded_plus_bias(bias_indexes=(MB, OUT))
    with pytest.raises(Unsupported, match="each core must read the whole replica"):
        verify_non_unified_split(spec, sharded)


@expects_raise
def test_localized_replica_output_fails_closed():
    x = _arg(0, (MB, OUT), shard=True)
    out = _arg(1, (OUT,), replica=True)
    with pytest.raises(Unsupported, match="one is the output here"):
        verify_mixed_args(_spec([x, out]), [x])


@expects_raise
def test_localized_replicas_alone_are_not_a_non_unified_kernel():
    a = _arg(0, (OUT,), replica=True)
    out = _arg(1, (MB, OUT))
    with pytest.raises(Unsupported, match="need a sharded output"):
        verify_mixed_args(_spec([a, out]), [])


def test_replica_symbol_names_the_copy_and_its_expected_size():
    sk = SymbolKind.replica_kernel(
        arg_index=1, core_idx=5, replica_idx=1, num_copies=2, copy_bytes=256
    )
    assert sk.is_replica_kernel and not sk.is_shard_kernel
    assert (sk.arg_index, sk.core_idx, sk.replica_idx) == (1, 5, 1)
    assert (sk.split_count, sk.offset) == (2, 256)


def test_replica_symbol_launches_as_a_replica_address(monkeypatch):
    kernel_runner = pytest.importorskip("torch_spyre.execution.kernel_runner")
    monkeypatch.setattr(kernel_runner, "SymbolicArg", types.SimpleNamespace)
    monkeypatch.setattr(
        kernel_runner,
        "SymbolicArgKind",
        types.SimpleNamespace(kReplicaAddress="replica", kShardAddress="shard"),
    )
    sk = SymbolKind.replica_kernel(
        arg_index=1, core_idx=5, replica_idx=1, num_copies=2, copy_bytes=256
    )

    arg = kernel_runner._symbolic_arg(sk, arg_offset=3)

    assert (arg.kind, arg.tensor_id, arg.dim_index) == ("replica", 4, 1)
    assert (arg.value, arg.num_shards) == (256, 2)


def _dep(name, index):
    return types.SimpleNamespace(name=name, index=index)


@pytest.fixture
def bias_is_localized(monkeypatch):
    monkeypatch.setattr(
        sharded_hbm,
        "localized_replica_of",
        lambda name: R_GROUP if name == "bias" else None,
    )


def test_planner_admits_a_whole_read_of_a_localized_replica(bias_is_localized):
    sharded_hbm._require_whole_localized_read("buf0", _dep("bias", OUT), MB)


@expects_raise
def test_planner_rejects_a_localized_replica_read_by_shard(bias_is_localized):
    with pytest.raises(Unsupported, match=r"shard it with Shard\(d\) instead"):
        sharded_hbm._require_whole_localized_read(
            "buf0", _dep("bias", 128 * MB + OUT), MB
        )


def test_planner_leaves_unified_operands_to_the_other_checks(bias_is_localized):
    sharded_hbm._require_whole_localized_read("buf0", _dep("w", 128 * MB + OUT), MB)


def _replica_layout(shape):
    """A fake FixedTiledLayout of ``shape`` with the default device layout."""
    import torch

    from torch_spyre._C import SpyreTensorLayout

    default = SpyreTensorLayout(list(shape), torch.float16)
    return types.SimpleNamespace(
        size=list(shape), dtype=torch.float16, device_layout=default
    )


def _replica_of(shape, *, copy_bytes=None):
    """``R_GROUP`` sized for a replica copy of ``shape`` (or ``copy_bytes``)."""
    import torch

    from torch_spyre._C import SpyreTensorLayout, get_device_size_in_bytes

    whole = get_device_size_in_bytes(SpyreTensorLayout(list(shape), torch.float16))
    return ReplicatedPlacement(
        locality=R_GROUP.locality,
        copies=R_GROUP.copies,
        copy_device_bytes=whole if copy_bytes is None else copy_bytes,
        core_to_replica=R_GROUP.core_to_replica,
    )


@pytest.fixture
def spyre_kernel(monkeypatch):
    """``spyre_kernel`` with ``localized_replica_of`` returning ``replica``."""
    pytest.importorskip("torch_spyre._C")
    from torch_spyre._inductor import spyre_kernel as module

    def install(replica):
        monkeypatch.setattr(module, "localized_replica_of", lambda name: replica)
        return module

    return install


def test_whole_replica_read_is_admitted_by_the_layout_check(spyre_kernel):
    replica = _replica_of((2, 64))
    module = spyre_kernel(replica)

    got = module._localized_replica("bias", _replica_layout((2, 64)))

    assert got == (replica.copy_device_bytes, replica.core_to_replica)


@expects_raise
def test_a_view_of_a_localized_replica_fails_the_copy_size_check(spyre_kernel):
    """The layout of a view matches its own default layout, so only the copy
    size tells it apart from the whole tensor: pinned here directly because
    the layout planner rejects a view first in an end-to-end compile."""
    whole = _replica_of((64, 64))
    module = spyre_kernel(whole)

    with pytest.raises(Unsupported, match=r"read .* Replicate\(\) tensors whole"):
        module._localized_replica("bias", _replica_layout((1, 64)))


def test_a_name_that_is_not_a_localized_replica_is_left_alone(spyre_kernel):
    module = spyre_kernel(None)

    assert module._localized_replica("w", _replica_layout((2, 64))) == (0, None)
