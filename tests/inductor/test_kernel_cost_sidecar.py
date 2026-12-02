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

"""The per-kernel cost sidecar, compiled frontend-only on FakeTensors (no card)."""

import json
from unittest import mock

import pytest
import torch

from torch_spyre._inductor import (
    config,
    cost_model_pass,
    kernel_cost,
    passes,
    timing_recorder,
)
from torch_spyre._inductor.cost_model_pass import CostReport, GroupCost, OpCost


@pytest.fixture
def no_card(monkeypatch):
    """Stand in for the runtime so compile_fx runs on FakeTensors without a device."""
    import torch._inductor.fx_passes.fuse_attention as fuse_attention
    import torch_spyre
    import torch_spyre._C as _C
    from torch_spyre._C import SpyreTensorLayout

    torch_spyre._autoload()
    # FakeTensors never touch the card, so stand in for the runtime.
    monkeypatch.setattr(_C, "device_count", lambda: 1)
    monkeypatch.setattr(torch.spyre._impl, "_initialized", True)
    monkeypatch.setattr(
        torch.Tensor,
        "device_tensor_layout",
        lambda self: (
            SpyreTensorLayout(list(self.size()), self.dtype)
            if self.device.type == "spyre"
            else None
        ),
        raising=False,
    )
    monkeypatch.setattr(fuse_attention, "_sfdp_init", lambda *a, **k: None)
    timing_recorder.RECORDER._reset()
    # The dedup set is process-wide; a test must not inherit another's keys.
    kernel_cost._written.clear()
    yield
    timing_recorder.RECORDER._reset()
    kernel_cost._written.clear()


def _compile_mlp():
    from torch._inductor.compile_fx import compile_fx
    from torch._subclasses.fake_tensor import FakeTensorMode

    def model(x, w):
        return torch.nn.functional.gelu(x @ w) + 1.0

    with FakeTensorMode(allow_non_fake_inputs=True):
        inputs = [
            torch.empty(shape, dtype=torch.float16, device="spyre")
            for shape in ((64, 256), (256, 512))
        ]
    compile_fx(torch.fx.symbolic_trace(model), inputs)


def _compile(tmp_path, **overrides):
    patch = {"frontend_only": True, "kernel_cost_dir": str(tmp_path), **overrides}
    with config.patch(patch), torch._inductor.config.patch(force_disable_caches=True):
        _compile_mlp()


def _records(tmp_path):
    (path,) = tmp_path.glob("kernel_cost.*.jsonl")
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_sidecar_records_each_kernel_with_cost(no_card, tmp_path):
    _compile(tmp_path)
    records = _records(tmp_path)
    assert records
    for rec in records:
        assert len(rec["provenance_key"]) == 16
        cost = rec["cost"]
        assert cost["predicted_us"] > 0
        assert cost["hbm_read_bytes"] > 0 and cost["hbm_write_bytes"] > 0
        assert cost["cores"] >= 1
        assert cost["floor_inputs"]["bw_peak_gbps"] > 0
    assert any(r["cost"]["macs"] == 64 * 256 * 512 for r in records)
    assert any("mm" in "".join(r["aten_ops"]) for r in records)


def test_sidecar_is_off_by_default(no_card, tmp_path):
    with (
        config.patch({"frontend_only": True}),
        torch._inductor.config.patch(force_disable_caches=True),
    ):
        _compile_mlp()
    assert not list(tmp_path.iterdir())


def test_cost_model_report_is_not_printed_for_the_sidecar(no_card, tmp_path, capsys):
    """Pricing for the sidecar is silent; SPYRE_DUMP_COST alone prints the report."""
    _compile(tmp_path)
    assert "predicted total" not in capsys.readouterr().err


def test_each_kernel_is_recorded_once(no_card, tmp_path):
    """One line per provenance key: a re-entered compile must not double-count."""
    _compile(tmp_path)
    keys = [r["provenance_key"] for r in _records(tmp_path)]
    assert len(keys) == len(set(keys))


def test_a_kernel_with_no_priced_group_records_absence(no_card, tmp_path, monkeypatch):
    """No report (an FX-cache replay) means `cost: null`, never a fabricated zero."""
    monkeypatch.setattr(cost_model_pass, "build_report", lambda *a, **k: None)
    _compile(tmp_path)
    records = _records(tmp_path)
    assert records
    assert all(r["cost"] is None for r in records)
    assert all(r["reason"] == "no_report" for r in records)


def test_the_kernels_of_a_graph_never_exceed_its_predicted_total(no_card, tmp_path):
    """Every op is handed out once, so the kernels cannot sum above the report."""
    reports = []
    real_pass = cost_model_pass.cost_model_pass

    def record(graph):
        report = real_pass(graph)
        if report is not None:
            reports.append(report)
        return report

    with mock.patch.object(passes, "cost_model_pass", record):
        _compile(tmp_path)
    assert reports
    priced = [r["cost"]["predicted_us"] for r in _records(tmp_path) if r["cost"]]
    assert priced
    # <=, not ==: an op in no compiled kernel (a hoisted nop) is simply not claimed.
    assert sum(priced) <= sum(r.total_us for r in reports) + 1e-6


def test_records_carry_the_keys_the_ingest_joins_on(no_card, tmp_path):
    """torch-spyre#6548's roofline joins on these names; renaming one drops the join."""
    _compile(tmp_path)
    rec = _records(tmp_path)[0]
    assert rec["v"] == 2
    assert {"v", "provenance_key", "kernel", "aten_ops", "cost", "reason"} == set(rec)
    assert {
        "predicted_us",
        "hbm_read_bytes",
        "hbm_write_bytes",
        "lx_bytes",
        "macs",
        "cores",
        "ops",
        "buffers",
        "groups",
        "floor_inputs",
    } == set(rec["cost"])


# ------------------------------------------------- the group/kernel partition mismatch


@pytest.fixture
def one_group_two_ops():
    """A report whose single group holds two ops, one per Inductor buffer.

    The shape that over-attributes: a cost group is the kernel the backend was
    PREDICTED to fuse, and the backend can split it into more than one real kernel.
    """
    group = GroupCost(
        index=0,
        op_names=["mm", "relu"],
        loop_group_ids=[],
        loop_trip=1,
        predicted_us=10.0,
        ops=[
            OpCost(
                name="mm",
                loop_group_id=None,
                hbm_bytes=800,
                lx_bytes=64,
                predicted_us=8.0,
                buffer="buf0",
                hbm_read_bytes=500,
                hbm_write_bytes=300,
                macs=4096,
                cores=32,
            ),
            OpCost(
                name="relu",
                loop_group_id=None,
                hbm_bytes=200,
                lx_bytes=16,
                predicted_us=2.0,
                buffer="buf1",
                hbm_read_bytes=120,
                hbm_write_bytes=80,
                macs=0,
                cores=8,
            ),
        ],
        buffers=["buf0", "buf1"],
        hbm_read_bytes=620,
        hbm_write_bytes=380,
        macs=4096,
        cores=32,
    )
    report = CostReport(total_us=10.0, groups=[group])
    cost_model_pass._STATE.report = report
    yield report
    cost_model_pass._STATE.report = None


def test_a_group_split_across_kernels_is_not_double_counted(one_group_two_ops):
    """Each kernel gets the ops it holds. Group matching gave each the whole 10 us."""
    first, r1 = kernel_cost._cost({"buf0"})
    second, r2 = kernel_cost._cost({"buf1"})
    assert (first["predicted_us"], second["predicted_us"]) == (8.0, 2.0)
    assert first["predicted_us"] + second["predicted_us"] == 10.0
    assert (r1, r2) == ("ok", "ok")


def test_a_split_group_hands_out_its_bytes_and_macs_once(one_group_two_ops):
    """The roofline floors are read off these, so a double count derates a kernel."""
    first, _ = kernel_cost._cost({"buf0"})
    second, _ = kernel_cost._cost({"buf1"})
    group = one_group_two_ops.groups[0]
    for key, whole in (
        ("hbm_read_bytes", group.hbm_read_bytes),
        ("hbm_write_bytes", group.hbm_write_bytes),
    ):
        assert first[key] + second[key] == whole
        # Each strictly short of the whole, or the split is not actually happening.
        assert first[key] < whole and second[key] < whole
    # Only the mm has any, so they split as all-and-nothing rather than in halves.
    assert (first["macs"], second["macs"]) == (group.macs, 0)


def test_a_kernel_holding_the_whole_group_still_gets_the_whole_group(one_group_two_ops):
    """The fix must not shrink the aligned case, which is the common one."""
    cost, reason = kernel_cost._cost({"buf0", "buf1"})
    assert cost["predicted_us"] == 10.0
    assert cost["hbm_read_bytes"] == 620
    assert cost["hbm_write_bytes"] == 380
    assert cost["macs"] == 4096
    assert cost["cores"] == 32  # max over the ops, not a sum
    assert cost["groups"] == [0]
    assert reason == "ok"


def test_a_kernel_whose_buffers_went_unpriced_says_partial(one_group_two_ops):
    """Half-priced is not the same as fully priced; `ops`/`buffers` says how much."""
    cost, reason = kernel_cost._cost({"buf0", "buf_not_modelled"})
    assert reason == "partial"
    assert (cost["ops"], cost["buffers"]) == (1, 2)
    assert cost["predicted_us"] == 8.0


@pytest.mark.parametrize(
    "buffers, reason",
    [(set(), "no_buffers"), ({"buf_from_another_graph"}, "unmatched")],
)
def test_each_way_of_having_no_cost_is_named(one_group_two_ops, buffers, reason):
    """One null told a consumer nothing; v2 says which of the three it was."""
    assert kernel_cost._cost(buffers) == (None, reason)


def test_no_report_at_all_is_distinct_from_an_unmatched_one():
    cost_model_pass._STATE.report = None
    assert kernel_cost._cost({"buf0"}) == (None, "no_report")


def test_a_group_with_no_breakdown_is_named_rather_than_credited(one_group_two_ops):
    """_price can keep a price and lose the breakdown; its total would double count."""
    one_group_two_ops.groups[0].ops = []
    assert kernel_cost._cost({"buf0"}) == (None, "unattributed")


def test_a_report_does_not_outlive_the_graph_it_priced(no_card, tmp_path):
    """buf0 means something different in the next graph, so the report must not last.

    Without a per-graph reset, a graph replayed from the FX cache -- which runs no
    cost model pass -- prices its kernels off whichever report ran last.
    """
    _compile(tmp_path)
    assert cost_model_pass.LAST_REPORT is None
